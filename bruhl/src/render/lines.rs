use crate::Color;
use crate::Point;
use crate::{
    map::Map,
    render::{
        buffer::{DYNAMIC_BUFFER_GROWTH_FACTOR, GrowableBuffer},
        flat::{FLAT_RENDER_MAX_DEV, FlatChord, ProjectionParams, View},
        renderer::CameraFrame,
    },
    sphere::primitives::{arc_densify, dvec, spherical_distance},
};
use bytemuck::{Pod, Zeroable};
use glam::{DVec2, DVec3};
use std::ops::Range;

pub(crate) const SHADER_SOURCE: &str = concat!(include_str!("color.wgsl"), "\n", include_str!("lines.wgsl")); //color decoding prepended to this pass's own source

const RENDER_MAX_DEV: f64 = 5e-4; //max sagitta deviation when tessellating an arc for display
pub(crate) const OVERLAY_MAX_DEV_PX: f64 = 0.25; //how far a flat view's overlay arc may stray from its true curve, in physical pixels: overlays are tessellated afresh every frame, so for the zoom they are drawn at rather than the deepest one
const OVERLAY_MAX_SAGITTA: f64 = 1e-2; //a flat view's overlay arc's pieces are at most about 0.28 radians long, so the projected midpoint test can't miss a whole bend of a long arc; the map deviation decides the rest

pub(crate) const EDGE_STYLE: LineStyle = LineStyle::solid(Color::rgb(0.78, 0.84, 0.92), 1.0); //MapMode's default style for every border class
pub(crate) const HIDDEN: LineStyle = LineStyle::solid(Color::rgba(0.0, 0.0, 0.0, 0.0), 0.0); //an edge whose class is hidden: zero alpha, so the vertex shader collapses it
pub(crate) const RUN_GAP: u32 = 256; //hidden edge instances one draw may span to join two runs of shown ones: each spanned instance costs 6 vertex shader runs (12 on the flat map) collapsing it, each separate run a draw call

//how a line draws: color, width in logical pixels (see MapView::set_pixels_per_point), and an optional dash pattern. the width stays constant on screen at any zoom; joins and caps are round
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LineStyle {
    pub color: Color,
    pub width_px: f32,
    pub dash: Option<Dash>,
}

impl LineStyle {
    pub const fn solid(color: Color, width_px: f32) -> Self {
        Self { color, width_px, dash: None }
    }

    //whether a line with this style covers any pixel: zero alpha collapses its quad in the vertex shader, zero width scales its coverage to nothing
    pub(crate) fn shows(&self) -> bool {
        self.color.alpha() > 0.0 && self.width_px > 0.0
    }

    pub const fn dashed(color: Color, width_px: f32, dash: Dash) -> Self {
        Self {
            color,
            width_px,
            dash: Some(dash),
        }
    }
}

//a dash pattern in logical pixels, measured at the view center: the pattern follows the line's arc length on the sphere, so it keeps its phase while panning and stretches where the projection does (toward the Mercator poles, the globe's limb). the dash ends are square
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Dash {
    pub on_px: f32,
    pub off_px: f32,
}

//one great-circle arc overlay in world space; bruhl tessellates and projects it for the active view each frame
#[derive(Clone, Copy, Debug)]
pub struct OverlayArc {
    pub a: Point,
    pub b: Point,
    pub style: LineStyle,
}

//one line segment, expanded to a quad in the vertex shader. positions are unit vectors on the globe and map-plane points (z = 0) on the flat view; s0/s1 are the arc length along the whole line at each end, which the dash phase reads
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub(crate) struct LineInstance {
    pub a: [f32; 3],
    pub s0: f32,
    pub b: [f32; 3],
    pub s1: f32,
    pub color: [f32; 4],
    pub width_px: f32,
    pub dash_on_px: f32, //0 for a solid line
    pub dash_off_px: f32,
    pub anchor_x: f32, //flat view: the longitude the shader wraps the segment rigidly by (unused in the globe view)
}

impl LineInstance {
    fn new(a: [f32; 3], b: [f32; 3], s0: f64, s1: f64, anchor_x: f32, style: &LineStyle) -> Self {
        let mut inst = Self {
            a,
            s0: s0 as f32,
            b,
            s1: s1 as f32,
            anchor_x,
            ..Self::zeroed()
        };
        inst.set_style(style);
        inst
    }

    pub(crate) fn set_style(&mut self, style: &LineStyle) {
        self.color = style.color.to_array();
        self.width_px = style.width_px;
        (self.dash_on_px, self.dash_off_px) = style.dash.map_or((0.0, 0.0), |d| (d.on_px, d.off_px));
    }
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct Uniforms {
    view_proj: [[f32; 4]; 4],
    eye_dir: [f32; 3],
    horizon: f32,
    viewport: [f32; 2],
    center_lon: f32, //flat mode: camera center longitude; segments wrap to the period nearest it
    mode: u32,       //View::shader_mode()
    px_scale: f32,
    px_per_rad: f32,
    view_cap_cos: f32, //CameraFrame::view_cap's cosine, -1 for none
    view_cap: f32,
}

//shared GPU program for the line pass: the pipeline + its bind-group layout, reused by every view's LineLayer
pub(crate) struct LineProgram {
    pipeline: wgpu::RenderPipeline,
    bind_group_layout: wgpu::BindGroupLayout,
}

impl LineProgram {
    pub(crate) fn new(device: &wgpu::Device, target_format: wgpu::TextureFormat) -> Self {
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("lines.bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("lines.shader"),
            source: wgpu::ShaderSource::Wgsl(SHADER_SOURCE.into()),
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("lines.pl"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("lines.pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                compilation_options: super::target_options(target_format),
                buffers: &[wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<LineInstance>() as u64,
                    step_mode: wgpu::VertexStepMode::Instance,
                    attributes: &wgpu::vertex_attr_array![0 => Float32x4, 1 => Float32x4, 2 => Float32x4, 3 => Float32x4],
                }],
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                strip_index_format: None,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
                unclipped_depth: false,
                polygon_mode: wgpu::PolygonMode::Fill,
                conservative: false,
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                compilation_options: super::target_options(target_format),
                targets: &[Some(wgpu::ColorTargetState {
                    format: target_format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });
        Self { pipeline, bind_group_layout }
    }
}

//one view's line-pass state: its camera uniform + bind group plus the view-dependent line buffers: the graticule and the map's edges (retained, re-uploaded only on a change) and the per-frame overlay. the marker sets' path buffers live in the view's marker layers and draw through draw. lines are densified per projection, so each view holds its own tessellation
pub(crate) struct LineLayer {
    uniform_buffer: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    graticule_buffer: GrowableBuffer, //rebuilt when the view, its params or the graticule style change
    static_buffer: GrowableBuffer,    //all edges; edits-only, sized to an exact fit
    dynamic_buffer: GrowableBuffer,   //per-frame hover/ghost overlay; grows with DYNAMIC_BUFFER_GROWTH_FACTOR headroom
}

impl LineLayer {
    pub(crate) fn new(device: &wgpu::Device, program: &LineProgram) -> Self {
        let usage = wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST;
        let uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("lines.uniforms"),
            size: std::mem::size_of::<Uniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("lines.bind_group"),
            layout: &program.bind_group_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buffer.as_entire_binding(),
            }],
        });
        Self {
            uniform_buffer,
            bind_group,
            graticule_buffer: GrowableBuffer::new(device, usage, 1.0, "lines.graticule"),
            static_buffer: GrowableBuffer::new(device, usage, 1.0, "lines.static"),
            dynamic_buffer: GrowableBuffer::new(device, usage, DYNAMIC_BUFFER_GROWTH_FACTOR, "lines.dynamic"),
        }
    }

    //replace the graticule lines; returns their instance count
    pub(crate) fn upload_graticule(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, lines: &[LineInstance]) -> u32 {
        self.graticule_buffer.upload(device, queue, lines)
    }

    //replace the retained edge geometry. the owning MapView calls this when it re-tessellates or restyles every edge
    pub(crate) fn upload_static(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, lines: &[LineInstance]) {
        self.static_buffer.upload(device, queue, lines);
    }

    //overwrite the retained edge instances from start on, after a restyle of some edges
    pub(crate) fn write_static(&self, queue: &wgpu::Queue, start: usize, lines: &[LineInstance]) {
        self.static_buffer.write(queue, start, lines);
    }

    //write the camera uniforms and upload the ephemeral overlay; returns the ephemeral instance count to draw
    pub(crate) fn prepare(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, cam: &CameraFrame, ephemeral: &[LineInstance]) -> u32 {
        //flat line instances are map-plane points, all already on the map, so +Z against their z = 0 and a horizon of -1 keep every one visible
        let (eye_dir, horizon) = match cam.view {
            View::Globe => (cam.eye_dir.normalize(), cam.horizon),
            View::Flat(_) => (glam::Vec3::Z, -1.0),
        };
        let uniforms = Uniforms {
            view_proj: cam.view_proj.to_cols_array_2d(),
            eye_dir: eye_dir.into(),
            horizon,
            viewport: [cam.viewport.x.max(1.0), cam.viewport.y.max(1.0)],
            center_lon: cam.center_lon,
            mode: cam.view.shader_mode(),
            px_scale: cam.px_scale,
            px_per_rad: cam.px_per_rad,
            view_cap_cos: if cam.view_cap > 0.0 { cam.view_cap.cos() } else { -1.0 },
            view_cap: cam.view_cap,
        };
        queue.write_buffer(&self.uniform_buffer, 0, bytemuck::bytes_of(&uniforms));
        self.dynamic_buffer.upload(device, queue, ephemeral)
    }

    //the graticule from the instance count last uploaded, then the map's edges over the instance ranges given, which skip the runs of hidden ones
    pub(crate) fn paint_map(
        &self,
        render_pass: &mut wgpu::RenderPass<'static>,
        program: &LineProgram,
        view: View,
        graticule: u32,
        edges: &[Range<u32>],
    ) {
        self.draw(render_pass, program, view, &self.graticule_buffer, graticule);
        self.draw_runs(render_pass, program, view, &self.static_buffer, edges.iter().cloned());
    }

    pub(crate) fn paint_overlay(&self, render_pass: &mut wgpu::RenderPass<'static>, program: &LineProgram, view: View, count: u32) {
        self.draw(render_pass, program, view, &self.dynamic_buffer, count);
    }

    //draw count line instances from buffer under this view's camera
    pub(crate) fn draw(&self, render_pass: &mut wgpu::RenderPass<'static>, program: &LineProgram, view: View, buffer: &GrowableBuffer, count: u32) {
        self.draw_runs(render_pass, program, view, buffer, std::iter::once(0..count));
    }

    //draw one range of line instances from buffer under this view's camera
    pub(crate) fn draw_range(
        &self,
        render_pass: &mut wgpu::RenderPass<'static>,
        program: &LineProgram,
        view: View,
        buffer: &GrowableBuffer,
        range: Range<u32>,
    ) {
        self.draw_runs(render_pass, program, view, buffer, std::iter::once(range));
    }

    //one draw per instance range of buffer. a repeating flat view draws every instance twice, the copy one period over (see lines.wgsl)
    fn draw_runs(
        &self,
        render_pass: &mut wgpu::RenderPass<'static>,
        program: &LineProgram,
        view: View,
        buffer: &GrowableBuffer,
        runs: impl IntoIterator<Item = Range<u32>>,
    ) {
        let mut runs = runs.into_iter().filter(|r| !r.is_empty()).peekable();
        if runs.peek().is_none() {
            return;
        }
        let vertices = if view.repeats() { 0..12 } else { 0..6 };
        render_pass.set_pipeline(&program.pipeline);
        render_pass.set_bind_group(0, &self.bind_group, &[]);
        render_pass.set_vertex_buffer(0, buffer.buffer().slice(..));
        for run in runs {
            render_pass.draw(vertices.clone(), run);
        }
    }
}

fn unit_f32(p: DVec3) -> [f32; 3] {
    p.as_vec3().into()
}

//one map-plane segment; it wraps rigidly by its start longitude
fn flat_segment(seg: [DVec2; 2], s0: f64, s1: f64, style: &LineStyle) -> LineInstance {
    let [p, q] = seg.map(|m| [m.x as f32, m.y as f32, 0.0]);
    LineInstance::new(p, q, s0, s1, seg[0].x as f32, style)
}

//append a polyline already in the view's space: unit vectors on the globe, or map-plane points that never cross the seam on the flat view. s holds the arc length at each point
pub(crate) fn push_polyline(out: &mut Vec<LineInstance>, points: &[DVec3], s: &[f64], view: View, style: &LineStyle) {
    for (p, s) in points.windows(2).zip(s.windows(2)) {
        out.push(match view {
            View::Globe => LineInstance::new(unit_f32(p[0]), unit_f32(p[1]), s[0], s[1], 0.0, style),
            View::Flat(_) => flat_segment([p[0].truncate(), p[1].truncate()], s[0], s[1], style),
        });
    }
}

//densify a great-circle arc and append it to out: unit vectors for the globe view, map-plane positions (split at the antimeridian) for the flat view. the arc length runs from s_start at a, so a polyline's dash phase runs on across its points; returns the arc length at b. retained lines: on a flat view as finely as the deepest zoom needs, since they are kept across zooms
pub(crate) fn push_arc(
    out: &mut Vec<LineInstance>,
    a: DVec3,
    b: DVec3,
    s_start: f64,
    style: &LineStyle,
    view: View,
    params: ProjectionParams,
) -> f64 {
    push_arc_within(out, a, b, s_start, style, view, params, None)
}

//push_arc, or for an overlay (overlay_dev Some) a flat view's arc kept within that many map-plane units of its true curve, its pieces bounded by OVERLAY_MAX_SAGITTA rather than the retained lines' RENDER_MAX_DEV
#[allow(clippy::too_many_arguments)]
pub(crate) fn push_arc_within(
    out: &mut Vec<LineInstance>,
    a: DVec3,
    b: DVec3,
    s_start: f64,
    style: &LineStyle,
    view: View,
    params: ProjectionParams,
    overlay_dev: Option<f64>,
) -> f64 {
    let (flat_max_dev, max_sagitta) = overlay_dev.map_or((FLAT_RENDER_MAX_DEV, RENDER_MAX_DEV), |dev| (dev, OVERLAY_MAX_SAGITTA));
    let poly = match view {
        View::Globe => arc_densify(a, b, RENDER_MAX_DEV), //bound the 3D sagitta: well-behaved under perspective
        View::Flat(proj) => proj.densify_for_map(a, b, flat_max_dev, max_sagitta, params), //bound the deviation after projection so the polyline follows the curved projected arc near the poles
    };
    let mut s0 = s_start;
    for seg in poly.windows(2) {
        let s1 = s0 + spherical_distance(seg[0], seg[1]);
        match view {
            View::Globe => out.push(LineInstance::new(unit_f32(seg[0]), unit_f32(seg[1]), s0, s1, 0.0, style)),
            View::Flat(proj) => match proj.split_chord(seg[0], seg[1], params) {
                FlatChord::Off => {}
                FlatChord::One(c) => out.push(flat_segment(c, s0, s1, style)),
                FlatChord::Two(c0, c1) => {
                    //the seam point's arc length, by its share of the projected chord
                    let (l0, l1) = ((c0[1] - c0[0]).length(), (c1[1] - c1[0]).length());
                    let seam = if l0 + l1 > 0.0 { s0 + (s1 - s0) * l0 / (l0 + l1) } else { s0 };
                    out.push(flat_segment(c0, s0, seam, style));
                    out.push(flat_segment(c1, seam, s1, style));
                }
            },
        }
        s0 = s1;
    }
    s0
}

//densify every edge of a map into line instances, hidden until MapView styles them from its mode in a separate pass, so a restyle never re-tessellates. edge e's instances are starts[e]..starts[e + 1]. called by MapView only when the map/view/params changed
pub(crate) fn tessellate_arcs(map: &Map, view: View, params: ProjectionParams) -> (Vec<LineInstance>, Vec<u32>) {
    let vertices = map.vertices();
    let mut out = Vec::new();
    let mut starts = Vec::with_capacity(map.edges().len() + 1);
    for e in map.edges() {
        starts.push(out.len() as u32);
        push_arc(
            &mut out,
            dvec(vertices[e.v0.index()].pos),
            dvec(vertices[e.v1.index()].pos),
            0.0,
            &HIDDEN,
            view,
            params,
        );
    }
    starts.push(out.len() as u32);
    (out, starts)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sphere::primitives::to_point;
    use crate::{
        Projection,
        map::{Edge, MapBuilder, Vertex, VertexId},
        sphere::primitives::lat_lon_to_unit,
    };
    use std::f64::consts::PI;

    const STYLE: LineStyle = LineStyle::dashed(Color::rgb(1.0, 0.5, 0.25), 3.0, Dash { on_px: 4.0, off_px: 2.0 });

    //an edge crossing the antimeridian and one that doesn't
    fn two_edges() -> Map {
        let vertex = |lat: f64, lon: f64, tag| Vertex {
            pos: to_point(lat_lon_to_unit(lat, lon)),
            tag,
        };
        MapBuilder {
            vertices: vec![vertex(0.0, 3.1, 1), vertex(0.0, -3.1, 2), vertex(0.5, 0.0, 3), vertex(0.6, 0.0, 4)],
            edges: vec![
                Edge {
                    v0: VertexId(0),
                    v1: VertexId(1),
                    tag: 100,
                },
                Edge {
                    v0: VertexId(2),
                    v1: VertexId(3),
                    tag: 200,
                },
            ],
            areas: vec![],
            ..MapBuilder::default()
        }
        .build()
    }

    #[test]
    fn edge_ranges_cover_every_edge_contiguously_in_both_views() {
        let m = two_edges();
        for view in [View::Globe, View::Flat(Projection::Equirectangular)] {
            let (lines, starts) = tessellate_arcs(&m, view, ProjectionParams::default());
            assert_eq!(starts.len(), 3, "{view:?}: one range per edge, by EdgeId");
            assert_eq!(starts[0], 0);
            assert!(starts[0] < starts[1] && starts[1] < starts[2], "{view:?}: each edge has instances");
            assert_eq!(starts[2] as usize, lines.len());
            assert!(lines.iter().all(|l| l.color[3] == 0.0), "{view:?}: hidden until styled");
        }
    }

    //the dash phase must run on unbroken: each segment starts where the previous one ended, and the arc's total is its great-circle length
    #[test]
    fn arc_length_runs_continuously_along_an_arc() {
        let (a, b) = (lat_lon_to_unit(0.2, 3.0), lat_lon_to_unit(-0.1, -2.9));
        for view in [View::Globe, View::Flat(Projection::Equirectangular), View::Flat(Projection::Mercator)] {
            let mut out = Vec::new();
            push_arc(&mut out, a, b, 0.0, &STYLE, view, ProjectionParams::default());
            assert!(out.len() > 1, "{view:?}");
            assert_eq!(out[0].s0, 0.0, "{view:?}");
            for w in out.windows(2) {
                assert_eq!(w[0].s1, w[1].s0, "{view:?}: a segment starts where the previous one ended");
                assert!(w[1].s1 >= w[1].s0, "{view:?}");
            }
            let total = out.last().unwrap().s1 as f64;
            assert!((total - spherical_distance(a, b)).abs() < 1e-5, "{view:?}: {total}");
        }
    }

    //every segment of a seam-crossing arc stays on one side of the seam, so no quad can bridge the whole map; the two seam pieces meet at the same latitude
    #[test]
    fn flat_quads_never_bridge_the_antimeridian() {
        let (a, b) = (lat_lon_to_unit(0.3, PI - 0.05), lat_lon_to_unit(0.35, -(PI - 0.04)));
        for proj in [Projection::Equirectangular, Projection::Mercator] {
            let mut out = Vec::new();
            push_arc(&mut out, a, b, 0.0, &STYLE, View::Flat(proj), ProjectionParams::default());
            assert!(out.iter().all(|l| (l.a[0] - l.b[0]).abs() < 0.5), "{proj:?}: a segment spans the map");
            let seam = out
                .windows(2)
                .find(|w| w[0].b[0].abs() == PI as f32)
                .expect("the arc is split at the seam");
            assert_eq!(seam[0].b[0], -seam[1].a[0], "{proj:?}: the pieces sit on opposite edges");
            assert_eq!(seam[0].b[1], seam[1].a[1], "{proj:?}: at the same crossing y");
            for l in &out {
                assert_eq!(l.anchor_x, l.a[0], "{proj:?}: each piece wraps by its own start");
            }
        }
    }

    #[test]
    fn set_style_rewrites_color_width_and_dash() {
        let mut out = Vec::new();
        push_arc(
            &mut out,
            DVec3::X,
            lat_lon_to_unit(0.1, 0.0),
            0.0,
            &STYLE,
            View::Globe,
            ProjectionParams::default(),
        );
        let l = out[0];
        assert_eq!(
            (l.color, l.width_px, l.dash_on_px, l.dash_off_px),
            (STYLE.color.to_array(), 3.0, 4.0, 2.0)
        );
        let mut solid = l;
        solid.set_style(&LineStyle::solid(Color::rgb(0.0, 0.0, 1.0), 1.5));
        assert_eq!(
            (solid.width_px, solid.dash_on_px, solid.dash_off_px),
            (1.5, 0.0, 0.0),
            "solid clears the dash"
        );
        assert_eq!(
            (solid.a, solid.b, solid.s0, solid.s1),
            (l.a, l.b, l.s0, l.s1),
            "and leaves the geometry alone"
        );
    }
}
