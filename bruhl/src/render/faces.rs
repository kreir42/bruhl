use crate::{
    map::{AreaId, Map},
    render::{
        Projection, View,
        buffer::{GrowableBuffer, join_runs},
        globe::LIMB_VERTEX_COUNT,
        renderer::CameraFrame,
    },
};
use bytemuck::{Pod, Zeroable};
use std::{
    f64::consts::{FRAC_PI_2, PI},
    ops::Range,
};

pub(crate) const SHADER_SOURCE: &str = concat!(include_str!("projection.wgsl"), "\n", include_str!("faces.wgsl")); //shared projection math prepended to this pass's own source

//instance flags consumed by faces.wgsl; must match the GLOBE_FULL/FLAT_WIDE constants there
const GLOBE_FULL: u32 = 1; //cap too large (or whole-sphere face): use the full silhouette disk on the globe
const FLAT_WIDE: u32 = 2; //face spans over half the globe in longitude (around a pole, or whole-sphere): the flat proxy spans the map's width, between the face's latitudes
const CAP_FULL_RADIUS: f64 = 1.4; //cap angular radius beyond which the globe proxy falls back to the full silhouette disk
const RUN_GAP: u32 = 32; //transparent areas one draw may span to join two runs of visible ones: each spanned area costs a proxy collapsed in the vertex shader, each separate run a draw call
pub(crate) const DEFAULT_PATTERN_PERIOD_PX: f32 = 10.0;

//a pattern drawn over an area's fill in a second color, to mark territory that is occupied, contested or claimed while keeping its own color. every pattern lies in one coordinate system on the surface shared by every area, so the marks of neighboring areas run on across their borders: the stripes follow rhumb lines on a bearing of 45° (straight diagonals on the Mercator map; they spiral into the poles, where they fade to their mean color), spaced about MapMode::set_pattern_period apart on screen at any zoom
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Pattern {
    Stripes,     //"/": north-east to south-west, half the period wide
    BackStripes, //"\": north-west to south-east, half the period wide
    Crosshatch,  //both diagonals, a quarter of the period wide each
    Dots,        //dots half the period across, the period apart along both diagonals
}

impl Pattern {
    //the id faces.wgsl tells the patterns apart by; 0 is a plain fill
    fn shader_id(self) -> u32 {
        match self {
            Pattern::Stripes => 1,
            Pattern::BackStripes => 2,
            Pattern::Crosshatch => 3,
            Pattern::Dots => 4,
        }
    }
}

//an area's pattern and the color its marks draw in (rgba, over the area's own color, which may be transparent)
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AreaPattern {
    pub pattern: Pattern,
    pub color: [f32; 4],
}

impl AreaPattern {
    pub const fn new(pattern: Pattern, color: [f32; 4]) -> Self {
        Self { pattern, color }
    }
}

//one area's pattern, read beside its color at the area's instance index; matches the pattern attributes in faces.wgsl
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Pod, Zeroable)]
pub(crate) struct PatternInstance {
    color: [f32; 4],
    id: u32, //Pattern::shader_id, or 0 for none
}

impl From<Option<AreaPattern>> for PatternInstance {
    fn from(pattern: Option<AreaPattern>) -> Self {
        match pattern {
            Some(p) => Self {
                color: p.color,
                id: p.pattern.shader_id(),
            },
            None => Self::zeroed(),
        }
    }
}

impl PatternInstance {
    fn visible(&self) -> bool {
        self.id != 0 && self.color[3] > 0.0
    }
}

//narrow every area's fill geometry for the faces pass: the concatenated boundary ring vertices (xyz + filament flag), the (start, count) per cycle into them, and one FaceInstance per area, in AreaId order (proxy bounds + cycle range). view- and mode-independent: membership runs on unit-sphere points in both views and the color comes from each view's own buffer, so this is keyed only on the map
//each vertex's .w marks whether the directed edge leaving it is a filament edge (its reverse is also in the cycle: a spur woven into a real ring, or the bridge joining a hole to its outer ring). pip excludes those from its exterior-reference search, and the flag spares the shader an O(count) reverse-scan per edge per fragment, every frame
pub(crate) fn bake_faces(map: &Map) -> (Vec<[f32; 4]>, Vec<[u32; 2]>, Vec<FaceInstance>) {
    let (ring_points, ring_filament, ring_spans) = map.ring_buffers();
    let points = ring_points
        .iter()
        .zip(ring_filament)
        .map(|(p, &filament)| [p.x as f32, p.y as f32, p.z as f32, if filament { 1.0 } else { 0.0 }])
        .collect();
    let cycles = ring_spans.iter().map(|span| [span.start, span.end - span.start]).collect();
    let instances = (0..map.areas().len())
        .map(|a| {
            let b = map.area_bounds(AreaId(a as u32));
            let (mut flags, mut lat) = (0, [b.lat_min, b.lat_max]);
            if b.outer {
                flags |= GLOBE_FULL | FLAT_WIDE; //its interior is not bounded by the proxies of its boundary
                lat = [-FRAC_PI_2, FRAC_PI_2];
            }
            if b.cap_radius > CAP_FULL_RADIUS {
                flags |= GLOBE_FULL;
            }
            if b.lon_max - b.lon_min > PI {
                flags |= FLAT_WIDE;
            }
            let span = map.area_ring_span(a);
            let c = b.cap_center.as_vec3();
            FaceInstance {
                cap: [c.x, c.y, c.z, b.cap_radius as f32],
                bbox: [b.lon_min, b.lon_max, lat[0], lat[1]].map(|v| v as f32),
                cycle_start: span.start,
                cycle_count: span.end - span.start,
                flags,
                _pad: 0,
            }
        })
        .collect();
    (points, cycles, instances)
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct Uniforms {
    view_proj: [[f32; 4]; 4],
    inv_view_proj: [[f32; 4]; 4],
    eye: [f32; 3],         //camera world position
    reference_offset: f32, //exterior-reference nudge off a boundary edge, epsilon/4
    counts: [u32; 4],      //.0 = view mode (View::shader_mode); .1 = bitcast f32 center longitude (flat mode)
    params: [f32; 4], //.0 = flat-mode projection tunable (see projection.wgsl flat_half_height); .1 = pattern period in physical pixels; .2-.3 = viewport size in physical pixels
    proj_rot: [f32; 4], //the azimuthal map's rotation (see projection.wgsl)
}

//one area's proxy bounds + range into the shared cycles buffer, at instance index = its AreaId. its color arrives from the view's color buffer at the same instance index. matches the instance attributes in faces.wgsl
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub(crate) struct FaceInstance {
    pub cap: [f32; 4],  //.012 = cap center (unit vector), .3 = cap angular radius (globe proxy)
    pub bbox: [f32; 4], //lon_min, lon_max, lat_min, lat_max (flat proxy)
    pub cycle_start: u32,
    pub cycle_count: u32,
    pub flags: u32,
    _pad: u32,
}

//shared GPU program for the faces pass: the pipeline, the baked boundary geometry and one instance per area
pub(crate) struct FacesProgram {
    pipeline: wgpu::RenderPipeline,
    uniform_bgl: wgpu::BindGroupLayout,  //group 0: per-view camera uniform
    storage_bgl: wgpu::BindGroupLayout,  //group 1: shared boundary storage
    points_buffer: GrowableBuffer,       //all baked boundary vertices; edits-only, sized to an exact fit
    cycles_buffer: GrowableBuffer,       //all baked boundary cycles; edits-only, sized to an exact fit
    storage_bind_group: wgpu::BindGroup, //group 1, rebuilt when upload_geometry reallocates a storage buffer
    instance_buffer: GrowableBuffer,     //one FaceInstance per area, in AreaId order; edits-only, sized to an exact fit
    instance_count: u32,
}

//rebuild the shared group-1 bind group from the current storage buffers. called at construction and whenever upload_geometry may have reallocated a storage buffer (an overflow swaps the wgpu::Buffer, invalidating the old bind group)
fn make_storage_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    points: &GrowableBuffer,
    cycles: &GrowableBuffer,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("faces.storage_bind_group"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: points.buffer().as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: cycles.buffer().as_entire_binding(),
            },
        ],
    })
}

impl FacesProgram {
    pub(crate) fn new(device: &wgpu::Device, target_format: wgpu::TextureFormat) -> Self {
        //the proxy geometry is generated in the vertex shader; fs_main ray-casts the true sphere per fragment
        let points_buffer = GrowableBuffer::new(device, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST, 1.0, "faces.points");
        let cycles_buffer = GrowableBuffer::new(device, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST, 1.0, "faces.cycles");
        let uniform_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("faces.uniform_bgl"),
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
        let storage_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("faces.storage_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let storage_bind_group = make_storage_bind_group(device, &storage_bgl, &points_buffer, &cycles_buffer);

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("faces.shader"),
            source: wgpu::ShaderSource::Wgsl(SHADER_SOURCE.into()),
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("faces.pl"),
            bind_group_layouts: &[Some(&uniform_bgl), Some(&storage_bgl)],
            immediate_size: 0,
        });

        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("faces.pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[
                    wgpu::VertexBufferLayout {
                        array_stride: std::mem::size_of::<FaceInstance>() as u64,
                        step_mode: wgpu::VertexStepMode::Instance,
                        attributes: &wgpu::vertex_attr_array![0 => Float32x4, 1 => Float32x4, 2 => Uint32x4],
                    },
                    //the view's per-area color and pattern, read at the same instance index
                    wgpu::VertexBufferLayout {
                        array_stride: std::mem::size_of::<[f32; 4]>() as u64,
                        step_mode: wgpu::VertexStepMode::Instance,
                        attributes: &wgpu::vertex_attr_array![3 => Float32x4],
                    },
                    wgpu::VertexBufferLayout {
                        array_stride: std::mem::size_of::<PatternInstance>() as u64,
                        step_mode: wgpu::VertexStepMode::Instance,
                        attributes: &wgpu::vertex_attr_array![4 => Float32x4, 5 => Uint32],
                    },
                ],
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                strip_index_format: None,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None, //the proxy is a flat/chordal fan; nothing to cull
                unclipped_depth: false,
                polygon_mode: wgpu::PolygonMode::Fill,
                conservative: false,
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: target_format,
                    blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING), //so a pattern's antialiased edge over a transparent fill fades in its own color
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });

        Self {
            pipeline,
            uniform_bgl,
            storage_bgl,
            points_buffer,
            cycles_buffer,
            storage_bind_group,
            instance_buffer: GrowableBuffer::new(device, wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST, 1.0, "faces.instances"),
            instance_count: 0,
        }
    }

    //replace the baked face geometry and the per-area instances
    pub(crate) fn upload_geometry(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        points: &[[f32; 4]],
        cycles: &[[u32; 2]],
        instances: &[FaceInstance],
    ) {
        self.points_buffer.upload(device, queue, points);
        self.cycles_buffer.upload(device, queue, cycles);
        self.storage_bind_group = make_storage_bind_group(device, &self.storage_bgl, &self.points_buffer, &self.cycles_buffer);
        self.instance_count = self.instance_buffer.upload(device, queue, instances);
    }
}

//one view's faces-pass state: its camera uniform + group-0 bind group, plus one color and one pattern per area under the view's MapMode and the runs of areas worth drawing. the instances and the boundary storage they index live shared in the FacesProgram
pub(crate) struct FacesLayer {
    uniform_buffer: wgpu::Buffer,
    uniform_bind_group: wgpu::BindGroup,
    color_buffer: GrowableBuffer, //one RGBA per area, in AreaId order; replaced on a map or mode change, patched per changed range otherwise
    pattern_buffer: GrowableBuffer, //one PatternInstance per area, kept like the colors
    filled: Vec<bool>,            //per AreaId, whether its color has any alpha
    patterned: Vec<bool>,         //per AreaId, whether it has a pattern whose color has any alpha
    runs: Vec<Range<u32>>, //the instance ranges drawn: visible_runs over filled or patterned, rebuilt only when an area turns visible or transparent
    vertex_count: u32, //vertices per proxy in the last prepare's view: the globe's cap fan, the flat maps' quad and its copy a period on, the azimuthal map's quad
}

impl FacesLayer {
    pub(crate) fn new(device: &wgpu::Device, program: &FacesProgram) -> Self {
        let uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("faces.uniforms"),
            size: std::mem::size_of::<Uniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let uniform_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("faces.uniform_bind_group"),
            layout: &program.uniform_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buffer.as_entire_binding(),
            }],
        });
        let usage = wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST;
        Self {
            uniform_buffer,
            uniform_bind_group,
            color_buffer: GrowableBuffer::new(device, usage, 1.0, "faces.colors"),
            pattern_buffer: GrowableBuffer::new(device, usage, 1.0, "faces.patterns"),
            filled: Vec::new(),
            patterned: Vec::new(),
            runs: Vec::new(),
            vertex_count: LIMB_VERTEX_COUNT,
        }
    }

    //replace every area's color, sized to the map
    pub(crate) fn upload_colors(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, colors: &[[f32; 4]]) {
        self.color_buffer.upload(device, queue, colors);
        self.filled = colors.iter().map(|c| c[3] > 0.0).collect();
        self.rebuild_runs();
    }

    //overwrite the colors of the areas from start on
    pub(crate) fn write_colors(&mut self, queue: &wgpu::Queue, start: usize, colors: &[[f32; 4]]) {
        self.color_buffer.write(queue, start, colors);
        if update_flags(&mut self.filled[start..start + colors.len()], colors.iter().map(|c| c[3] > 0.0)) {
            self.rebuild_runs();
        }
    }

    //replace every area's pattern, sized to the map
    pub(crate) fn upload_patterns(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, patterns: &[PatternInstance]) {
        self.pattern_buffer.upload(device, queue, patterns);
        self.patterned = patterns.iter().map(PatternInstance::visible).collect();
        self.rebuild_runs();
    }

    //overwrite the patterns of the areas from start on
    pub(crate) fn write_patterns(&mut self, queue: &wgpu::Queue, start: usize, patterns: &[PatternInstance]) {
        self.pattern_buffer.write(queue, start, patterns);
        if update_flags(
            &mut self.patterned[start..start + patterns.len()],
            patterns.iter().map(PatternInstance::visible),
        ) {
            self.rebuild_runs();
        }
    }

    //an area draws when its fill or its pattern shows. a full sync uploads the colors before the patterns, so the two can differ in length in between
    fn rebuild_runs(&mut self) {
        let len = self.filled.len().max(self.patterned.len());
        let visible: Vec<bool> = (0..len)
            .map(|a| self.filled.get(a).copied().unwrap_or(false) || self.patterned.get(a).copied().unwrap_or(false))
            .collect();
        self.runs = visible_runs(&visible);
    }

    //write the per-frame camera uniform. reference_offset is the exterior-reference nudge off a boundary edge (epsilon/4), matching a Map::area_at pick given the same offset; pattern_period_px is the mode's, in logical pixels
    pub(crate) fn prepare(&mut self, queue: &wgpu::Queue, cam: &CameraFrame, reference_offset: f32, pattern_period_px: f32) {
        //the vertex shader degenerates every vertex past these, so drawing them would only cost vertex work
        self.vertex_count = match cam.view {
            View::Globe => LIMB_VERTEX_COUNT,
            View::Flat(Projection::AzimuthalEquidistant) => 6,
            View::Flat(_) => 12,
        };
        let uniforms = Uniforms {
            view_proj: cam.view_proj.to_cols_array_2d(),
            inv_view_proj: cam.inv_view_proj.to_cols_array_2d(),
            eye: cam.eye.into(),
            reference_offset,
            counts: [cam.view.shader_mode(), cam.center_lon.to_bits(), 0, 0],
            params: [cam.proj_param, pattern_period_px * cam.px_scale, cam.viewport.x, cam.viewport.y],
            proj_rot: cam.proj_rot,
        };
        queue.write_buffer(&self.uniform_buffer, 0, bytemuck::bytes_of(&uniforms));
    }

    //one draw per run of visible areas; instance index = AreaId throughout, so every vertex buffer is read at the area's own slot. the MapView draws only when its colors were sized for the map the program baked
    pub(crate) fn paint(&self, render_pass: &mut wgpu::RenderPass<'static>, program: &FacesProgram) {
        if self.runs.is_empty() {
            return;
        }
        render_pass.set_pipeline(&program.pipeline);
        render_pass.set_bind_group(0, &self.uniform_bind_group, &[]);
        render_pass.set_bind_group(1, &program.storage_bind_group, &[]);
        render_pass.set_vertex_buffer(0, program.instance_buffer.buffer().slice(..));
        render_pass.set_vertex_buffer(1, self.color_buffer.buffer().slice(..));
        render_pass.set_vertex_buffer(2, self.pattern_buffer.buffer().slice(..));
        for run in &self.runs {
            let run = run.start.min(program.instance_count)..run.end.min(program.instance_count);
            if !run.is_empty() {
                render_pass.draw(0..self.vertex_count, run);
            }
        }
    }
}

//overwrite flags with the new values, returning whether any of them changed
fn update_flags(flags: &mut [bool], new: impl Iterator<Item = bool>) -> bool {
    let mut flipped = false;
    for (seen, now) in flags.iter_mut().zip(new) {
        flipped |= *seen != now;
        *seen = now;
    }
    flipped
}

//the instance ranges covering every visible area, joining two runs across at most RUN_GAP transparent ones
fn visible_runs(visible: &[bool]) -> Vec<Range<u32>> {
    join_runs((0..visible.len() as u32).filter(|&a| visible[a as usize]).map(|a| a..a + 1), RUN_GAP)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        map::{Area, Edge, EdgeId, MapBuilder, Vertex, VertexId},
        sphere::primitives::{lat_lon_to_unit, point_in_spherical_polygon_eps},
    };
    use glam::DVec3;

    fn verts(positions: &[DVec3]) -> Vec<Vertex> {
        positions.iter().enumerate().map(|(i, &pos)| Vertex { pos, tag: i as u64 }).collect()
    }

    fn edge(v0: u32, v1: u32, tag: u64) -> Edge {
        Edge {
            v0: VertexId(v0),
            v1: VertexId(v1),
            tag,
        }
    }

    fn area(oriented: &[(u32, bool)], tag: u64) -> Area {
        Area {
            cycles: vec![oriented.iter().map(|&(e, r)| (EdgeId(e), r)).collect()],
            tag,
            id: None,
        }
    }

    fn build(positions: &[DVec3], edges: Vec<Edge>, areas: Vec<Area>) -> Map {
        MapBuilder {
            vertices: verts(positions),
            edges,
            areas,
        }
        .build()
    }

    #[test]
    fn pattern_ids_match_the_shader() {
        let names = [
            (Pattern::Stripes, "STRIPES"),
            (Pattern::BackStripes, "BACK_STRIPES"),
            (Pattern::Crosshatch, "CROSSHATCH"),
            (Pattern::Dots, "DOTS"),
        ];
        for (pattern, name) in names {
            let line = format!("const {name}: u32 = {}u;", pattern.shader_id());
            assert!(SHADER_SOURCE.contains(&line), "faces.wgsl lacks `{line}`");
        }
    }

    //an area is drawn for its pattern only when the pattern shows, so a transparent one leaves a transparent area out of every run
    #[test]
    fn a_pattern_shows_only_with_some_alpha() {
        assert!(!PatternInstance::from(None).visible());
        assert!(!PatternInstance::from(Some(AreaPattern::new(Pattern::Dots, [1.0, 1.0, 1.0, 0.0]))).visible());
        let shown = PatternInstance::from(Some(AreaPattern::new(Pattern::Crosshatch, [1.0, 0.0, 0.0, 0.5])));
        assert!(shown.visible());
        assert_eq!((shown.id, shown.color), (Pattern::Crosshatch.shader_id(), [1.0, 0.0, 0.0, 0.5]));
    }

    #[test]
    fn visible_runs_join_across_short_transparent_gaps() {
        let gap = RUN_GAP as usize;
        let mut visible = vec![false; 4 * gap];
        assert!(visible_runs(&visible).is_empty(), "nothing visible, nothing drawn");
        visible[1] = true;
        visible[2] = true;
        visible[3 + gap] = true; //exactly RUN_GAP transparent areas after the first run
        visible[5 + 2 * gap] = true; //one more than that
        assert_eq!(visible_runs(&visible), vec![1..4 + RUN_GAP, 5 + 2 * RUN_GAP..6 + 2 * RUN_GAP]);
    }

    #[test]
    fn expands_each_area_into_one_ring() {
        let a = lat_lon_to_unit(0.1, -0.1); //NW
        let b = lat_lon_to_unit(0.1, 0.1); //NE
        let c = lat_lon_to_unit(-0.1, 0.1); //SE
        let d = lat_lon_to_unit(-0.1, -0.1); //SW
        let edges = vec![edge(0, 2, 100), edge(0, 1, 101), edge(1, 2, 102), edge(0, 3, 103), edge(3, 2, 104)];
        let m = build(
            &[a, b, c, d],
            edges,
            vec![
                area(&[(0, false), (2, true), (1, true)], 1),
                area(&[(3, false), (4, false), (0, true)], 2),
            ],
        );
        let (points, cycles, meta) = bake_faces(&m);
        assert_eq!(meta.len(), 2, "two areas, two instances");
        let m1 = meta[0];
        assert_eq!(m1.cycle_count, 1, "triangle abc has one boundary cycle");
        let rng = cycles[m1.cycle_start as usize];
        assert_eq!(rng, [0, 3], "one cycle of three vertices starting at index 0");
        //the ring walks a->c->b (start vertex of each oriented edge a-c, c-b, b-a)
        let got: Vec<DVec3> = points[rng[0] as usize..(rng[0] + rng[1]) as usize]
            .iter()
            .map(|p| DVec3::new(p[0] as f64, p[1] as f64, p[2] as f64))
            .collect();
        for (g, want) in got.iter().zip([a, c, b]) {
            assert!((*g - want).length() < 1e-6, "ring vertex {g:?} != {want:?}");
        }
        //the two triangles bake into disjoint cycle ranges
        let m2 = meta[1];
        assert_ne!(m1.cycle_start, m2.cycle_start, "the two faces own distinct cycle ranges");
        //the cap center points outward toward the faces' shared region near (lat 0, lon 0) ~ +X
        assert!(DVec3::new(m1.cap[0] as f64, m1.cap[1] as f64, m1.cap[2] as f64).dot(DVec3::X) > 0.9);
        assert_eq!(m1.flags, 0, "a small face needs neither full-disk nor full-map fallback");
    }

    //the flat proxy bbox must enclose the curved boundary, not just the corner vertices: a northern lat/lon quad's top edge bows poleward, so the baked lat_max must exceed the corner latitude or the flat fill stops at the chord
    #[test]
    fn bbox_latitude_covers_the_arc_bulge() {
        let (lat0, lat1) = (25.0_f64.to_radians(), 55.0_f64.to_radians());
        let (lon0, lon1) = ((-25.0_f64).to_radians(), 25.0_f64.to_radians());
        //corners SW, SE, NE, NW wound interior-on-the-left, one cycle SW->SE->NE->NW
        let ring = [
            lat_lon_to_unit(lat0, lon0),
            lat_lon_to_unit(lat0, lon1),
            lat_lon_to_unit(lat1, lon1),
            lat_lon_to_unit(lat1, lon0),
        ];
        let edges = vec![edge(0, 1, 500), edge(1, 2, 501), edge(2, 3, 502), edge(3, 0, 503)];
        let m = build(&ring, edges, vec![area(&[(0, false), (1, false), (2, false), (3, false)], 1)]);
        let (_pts, _cyc, meta) = bake_faces(&m);
        let bbox_lat_max = meta[0].bbox[3] as f64;
        assert!(
            bbox_lat_max > lat1 + 1e-3,
            "lat_max {bbox_lat_max} must clear the corner latitude {lat1} to cover the north-bowing top edge"
        );
        //bottom edge bows north too, so its endpoints remain the southern extreme
        assert!((meta[0].bbox[2] as f64 - lat0).abs() < 1e-4, "lat_min stays at the southern corners");
        let crescent_lat = 0.5 * (lat1 + bbox_lat_max); //strictly between the corner and the arc peak
        let crescent = lat_lon_to_unit(crescent_lat, 0.5 * (lon0 + lon1));
        assert!(
            point_in_spherical_polygon_eps(crescent, &ring, 1e-4),
            "the crescent point is inside the face, so it must be filled"
        );
        assert!(
            crescent_lat > lat1,
            "the crescent sits above the corner latitude (outside a vertex-only bbox)"
        );
        assert!(
            crescent_lat <= bbox_lat_max,
            "the baked bbox now covers the crescent, so the proxy quad rasterizes it"
        );
    }

    #[test]
    fn flags_the_outer_face_for_a_full_screen_proxy() {
        //a single small triangle near +X splits the sphere into a small inside face and the large outside face
        let positions = [lat_lon_to_unit(0.1, -0.1), lat_lon_to_unit(0.1, 0.1), lat_lon_to_unit(-0.1, 0.0)];
        let edges = vec![edge(0, 1, 200), edge(1, 2, 201), edge(2, 0, 202)];
        let m = build(
            &positions,
            edges,
            vec![
                area(&[(0, false), (1, false), (2, false)], 1),
                area(&[(2, true), (1, true), (0, true)], 2),
            ],
        );
        let (_pts, _cyc, meta) = bake_faces(&m);
        //exactly the outer face (whichever orientation it is) reaches its own antipode, so only it falls back to the full-screen proxies
        let full = meta.iter().filter(|m| m.flags & (GLOBE_FULL | FLAT_WIDE) != 0).count();
        assert_eq!(full, 1, "exactly one face is the outer one");
    }

    //an area with no boundary is inside everywhere, so it fills both views
    #[test]
    fn flags_a_whole_sphere_area_for_both_full_screen_proxies() {
        let m = build(
            &[],
            vec![],
            vec![Area {
                cycles: vec![],
                tag: 7,
                id: None,
            }],
        );
        let (points, cycles, meta) = bake_faces(&m);
        assert!(points.is_empty() && cycles.is_empty());
        assert_eq!(meta[0].flags, GLOBE_FULL | FLAT_WIDE);
        assert_eq!(
            meta[0].bbox[2..],
            [-FRAC_PI_2 as f32, FRAC_PI_2 as f32],
            "its flat proxy spans the map's height"
        );
        assert_eq!(meta[0].cycle_count, 0);
    }

    //each filament edge (a spur woven into a real ring) has .w = 1.0, so faces.wgsl can skip it as an exterior-reference candidate without rescanning the ring per fragment. the real ring edges stay 0.0
    #[test]
    fn flags_filament_edges_in_the_w_lane() {
        let positions = [
            lat_lon_to_unit(0.1, -0.1),
            lat_lon_to_unit(0.1, 0.1),
            lat_lon_to_unit(-0.1, 0.0),
            lat_lon_to_unit(0.0, 0.5), //spur tip
        ];
        let edges = vec![edge(0, 1, 400), edge(1, 2, 401), edge(2, 0, 402), edge(0, 3, 403)];
        //the ring with the spur woven in at a: a->tip->a->b->c->a. the two spur edges (3,false)/(3,true) are filament edges
        let m = build(
            &positions,
            edges,
            vec![area(&[(3, false), (3, true), (0, false), (1, false), (2, false)], 1)],
        );
        let (points, cycles, _meta) = bake_faces(&m);
        let [start, count] = cycles[0];
        let flags: Vec<f32> = (0..count).map(|i| points[(start + i) as usize][3]).collect();
        //ring is a->tip->a->b->c (start vertex of each oriented edge); edges 0 (a->tip) and 1 (tip->a) are the spur, rest are real
        assert_eq!(flags, vec![1.0, 1.0, 0.0, 0.0, 0.0], "only the two spur edges are flagged");
    }
}
