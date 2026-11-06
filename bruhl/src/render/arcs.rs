use crate::{
    map::Map,
    render::{
        ColorSpan, PLACEHOLDER_COLOR,
        buffer::{DYNAMIC_BUFFER_GROWTH_FACTOR, GrowableBuffer},
        flat::{FLAT_RENDER_MAX_DEV, FlatChord, ProjectionParams, View},
        renderer::CameraFrame,
    },
    sphere::primitives::arc_densify,
};
use bytemuck::{Pod, Zeroable};
use glam::DVec3;

const RENDER_MAX_DEV: f64 = 5e-4; //max sagitta deviation when tessellating an arc for display

pub(crate) const EDGE_COLOR: [f32; 4] = [0.78, 0.84, 0.92, 1.0]; //MapMode's default edge colour

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct ArcVertex {
    pub pos: [f32; 3],
    pub color: [f32; 4],
    pub anchor_x: f32, //the longitude all vertices of one emitted segment share, so the shader wraps the segment rigidly to the camera (unused in globe view)
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct Uniforms {
    view_proj: [[f32; 4]; 4],
    eye_dir: [f32; 3],
    horizon: f32,
    center_lon: f32, //flat mode: camera center longitude; segments wrap to the period nearest it
    mode: u32,       //0 = globe, 1/2 = flat
    _pad: [f32; 2],
}

//shared GPU program for the arcs pass: the pipeline + its bind-group layout, reused by every view's ArcLayer
pub(crate) struct ArcProgram {
    pipeline: wgpu::RenderPipeline,
    bind_group_layout: wgpu::BindGroupLayout,
}

impl ArcProgram {
    pub(crate) fn new(device: &wgpu::Device, target_format: wgpu::TextureFormat) -> Self {
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("arcs.bgl"),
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
            label: Some("arcs.shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("arcs.wgsl").into()),
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("arcs.pl"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("arcs.pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<ArcVertex>() as u64,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x4, 2 => Float32],
                }],
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::LineList,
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
                compilation_options: Default::default(),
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

//one view's arcs-pass state: its camera uniform + bind group plus the view-dependent retained (static) and per-frame (dynamic) line buffers. arcs are densified per projection, so each view holds its own tessellation
pub(crate) struct ArcLayer {
    uniform_buffer: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    static_buffer: GrowableBuffer,  //all edges; edits-only, sized to an exact fit
    dynamic_buffer: GrowableBuffer, //per-frame hover/ghost overlay; grows with DYNAMIC_BUFFER_GROWTH_FACTOR headroom
}

impl ArcLayer {
    pub(crate) fn new(device: &wgpu::Device, program: &ArcProgram) -> Self {
        let static_buffer = GrowableBuffer::new(device, wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST, 1.0, "arcs.static");
        let dynamic_buffer = GrowableBuffer::new(
            device,
            wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            DYNAMIC_BUFFER_GROWTH_FACTOR,
            "arcs.dynamic",
        );
        let uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("arcs.uniforms"),
            size: std::mem::size_of::<Uniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("arcs.bind_group"),
            layout: &program.bind_group_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buffer.as_entire_binding(),
            }],
        });
        Self {
            uniform_buffer,
            bind_group,
            static_buffer,
            dynamic_buffer,
        }
    }

    //replace the retained edge geometry. the owning MapView calls this only when the map/view/params changed
    pub(crate) fn upload_static(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, verts: &[ArcVertex]) {
        self.static_buffer.upload(device, queue, verts);
    }

    //write the camera uniforms and upload the ephemeral overlay; returns the ephemeral vertex count to draw. the retained edges live in the MapView
    pub(crate) fn prepare(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, cam: &CameraFrame, ephemeral: &[ArcVertex]) -> u32 {
        let uniforms = Uniforms {
            view_proj: cam.view_proj.to_cols_array_2d(),
            eye_dir: cam.eye_dir.normalize().into(),
            horizon: cam.horizon,
            center_lon: cam.center_lon,
            mode: cam.view.shader_mode(),
            _pad: [0.0, 0.0],
        };
        queue.write_buffer(&self.uniform_buffer, 0, bytemuck::bytes_of(&uniforms));
        self.dynamic_buffer.upload(device, queue, ephemeral)
    }

    //actual drawing. static_count is the retained edge vertex count last uploaded. dynamic_count is this frame's ephemeral count from prepare
    pub(crate) fn paint(&self, render_pass: &mut wgpu::RenderPass<'static>, program: &ArcProgram, static_count: u32, dynamic_count: u32) {
        render_pass.set_pipeline(&program.pipeline);
        render_pass.set_bind_group(0, &self.bind_group, &[]);
        if static_count > 0 {
            render_pass.set_vertex_buffer(0, self.static_buffer.buffer().slice(..));
            render_pass.draw(0..static_count, 0..1);
        }
        if dynamic_count > 0 {
            render_pass.set_vertex_buffer(0, self.dynamic_buffer.buffer().slice(..));
            render_pass.draw(0..dynamic_count, 0..1);
        }
    }
}

//append one map-plane line segment once; both endpoints share anchor_x so the shader wraps the segment rigidly to the period nearest the camera
fn push_flat_segment(out: &mut Vec<ArcVertex>, seg: [glam::DVec2; 2], color: [f32; 4]) {
    let anchor_x = seg[0].x as f32;
    out.push(ArcVertex {
        pos: [seg[0].x as f32, seg[0].y as f32, 0.0],
        color,
        anchor_x,
    });
    out.push(ArcVertex {
        pos: [seg[1].x as f32, seg[1].y as f32, 0.0],
        color,
        anchor_x,
    });
}

//one great-circle arc overlay in world space; bruhl tessellates and projects it for the active view each frame
pub struct OverlayArc {
    pub a: DVec3,
    pub b: DVec3,
    pub color: [f32; 4],
}

//densify a great-circle arc and append it to out: unit vectors for the globe view, map-plane positions (split at the antimeridian) for the flat view
pub(crate) fn push_arc(out: &mut Vec<ArcVertex>, a: DVec3, b: DVec3, color: [f32; 4], view: View, params: ProjectionParams) {
    match view {
        View::Globe => {
            //bound the 3D sagitta: well-behaved under perspective
            let poly = arc_densify(a, b, RENDER_MAX_DEV);
            for seg in poly.windows(2) {
                //anchor_x is unused in the globe view (mode == 0)
                out.push(ArcVertex {
                    pos: [seg[0].x as f32, seg[0].y as f32, seg[0].z as f32],
                    color,
                    anchor_x: 0.0,
                });
                out.push(ArcVertex {
                    pos: [seg[1].x as f32, seg[1].y as f32, seg[1].z as f32],
                    color,
                    anchor_x: 0.0,
                });
            }
        }
        View::Flat(proj) => {
            //bound the deviation after projection so the polyline follows the curved projected arc near the poles
            let poly = proj.densify_for_map(a, b, FLAT_RENDER_MAX_DEV, RENDER_MAX_DEV, params);
            for seg in poly.windows(2) {
                match proj.split_chord(seg[0], seg[1], params) {
                    FlatChord::One(s) => push_flat_segment(out, s, color),
                    FlatChord::Two(s0, s1) => {
                        push_flat_segment(out, s0, color);
                        push_flat_segment(out, s1, color);
                    }
                }
            }
        }
    }
}

//densify every edge of a map into the GPU line-list (unit vectors on the globe, map-plane positions split at the antimeridian on the flat view). vertices carry a placeholder colour, bruhl fills it from its defaults + per-tag overrides in a separate pass, so a recolour never re-tessellates. the returned spans map each edge tag to its (start, len) range into the vertex list. called by MapView only when the map/view/params changed
pub(crate) fn tessellate_arcs(map: &Map, view: View, params: ProjectionParams) -> (Vec<ArcVertex>, Vec<ColorSpan>) {
    let vertices = map.vertices();
    let mut out = Vec::new();
    let mut spans = Vec::with_capacity(map.edges().len());
    for e in map.edges() {
        let start = out.len();
        push_arc(
            &mut out,
            vertices[e.v0.index()].pos,
            vertices[e.v1.index()].pos,
            PLACEHOLDER_COLOR,
            view,
            params,
        );
        spans.push((e.tag, start, out.len() - start));
    }
    (out, spans)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        Projection,
        map::{Edge, MapBuilder, Vertex, VertexId},
        sphere::primitives::lat_lon_to_unit,
    };

    //an edge crossing the antimeridian and one that doesn't
    fn two_edges() -> Map {
        let vertex = |lat: f64, lon: f64, tag| Vertex {
            pos: lat_lon_to_unit(lat, lon),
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
        }
        .build()
    }

    #[test]
    fn spans_cover_every_edge_contiguously_in_both_views() {
        let m = two_edges();
        for view in [View::Globe, View::Flat(Projection::Equirectangular)] {
            let (verts, spans) = tessellate_arcs(&m, view, ProjectionParams::default());
            assert_eq!(spans.iter().map(|s| s.0).collect::<Vec<_>>(), vec![100, 200], "one span per edge, by tag");
            assert_eq!(spans[0].1, 0);
            assert_eq!(spans[0].1 + spans[0].2, spans[1].1);
            assert_eq!(spans[1].1 + spans[1].2, verts.len());
            assert!(verts.iter().all(|v| v.color == PLACEHOLDER_COLOR));
        }
    }
}
