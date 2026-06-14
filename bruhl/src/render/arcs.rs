use crate::{
    render::flat::{FLAT_RENDER_MAX_DEV, FlatChord, ProjectionParams, View},
    sphere::primitives::arc_densify,
};
use bytemuck::{Pod, Zeroable};
use glam::{DVec3, Mat4, Vec3};

const RENDER_MAX_DEV: f64 = 5e-4; //max sagitta deviation when tessellating an arc for display

//edge styles (rgba). hover/ghost are drawn in the dynamic overlay on top of the static edges
pub(crate) const EDGE_COLOR: [f32; 4] = [0.78, 0.84, 0.92, 1.0];
pub const EDGE_HOVER_COLOR: [f32; 4] = [1.0, 0.86, 0.30, 1.0];
pub const GHOST_ARC_COLOR: [f32; 4] = [0.80, 0.90, 1.0, 0.55];
pub const GHOST_ARC_INVALID_COLOR: [f32; 4] = [1.0, 0.35, 0.35, 0.65]; //a click/release that the committer would refuse

//fixed capacities so buffers never reallocate
const STATIC_CAPACITY: u64 = 400_000; //all edges, updated on topology change
const DYNAMIC_CAPACITY: u64 = 50_000; //hover/ghosted edges, updated every frame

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

pub(crate) struct ArcRenderResources {
    pipeline: wgpu::RenderPipeline,
    uniform_buffer: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    static_buffer: wgpu::Buffer,
    dynamic_buffer: wgpu::Buffer,
}

impl ArcRenderResources {
    pub(crate) fn new(device: &wgpu::Device, target_format: wgpu::TextureFormat) -> Self {
        let static_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("arcs.static"),
            size: STATIC_CAPACITY * std::mem::size_of::<ArcVertex>() as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let dynamic_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("arcs.dynamic"),
            size: DYNAMIC_CAPACITY * std::mem::size_of::<ArcVertex>() as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("arcs.uniforms"),
            size: std::mem::size_of::<Uniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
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
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("arcs.bind_group"),
            layout: &bind_group_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buffer.as_entire_binding(),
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
        Self {
            pipeline,
            uniform_buffer,
            bind_group,
            static_buffer,
            dynamic_buffer,
        }
    }

    //replace the retained edge geometry. Map calls this only when the scene/view/params changed
    pub(crate) fn upload_static(&self, queue: &wgpu::Queue, verts: &[ArcVertex]) {
        upload(queue, &self.static_buffer, verts, STATIC_CAPACITY, "arcs.static");
    }
}

//per-frame draw of the edge geometry. the retained (static) edges live in Map; this carries only the per-frame uniforms and ephemeral overlay
pub struct ArcsFrame {
    pub view_proj: Mat4,
    pub eye_dir: Vec3,
    pub horizon: f32,
    pub center_lon: f32,           //flat mode only
    pub mode: u32,                 //View::shader_mode()
    pub ephemeral: Vec<ArcVertex>, //hover/ghost edges, rebuilt every frame
}

fn upload(queue: &wgpu::Queue, buffer: &wgpu::Buffer, data: &[ArcVertex], capacity: u64, what: &str) {
    let n = (data.len() as u64).min(capacity) as usize;
    if data.len() as u64 > capacity {
        tracing::warn!("{what}: {} arc vertices exceeds capacity {capacity}, truncating", data.len()); //TODO remove limits
    }
    if n > 0 {
        queue.write_buffer(buffer, 0, bytemuck::cast_slice(&data[..n]));
    }
}

impl ArcsFrame {
    pub(crate) fn prepare(&self, queue: &wgpu::Queue, res: &ArcRenderResources) {
        let uniforms = Uniforms {
            view_proj: self.view_proj.to_cols_array_2d(),
            eye_dir: self.eye_dir.normalize().into(),
            horizon: self.horizon,
            center_lon: self.center_lon,
            mode: self.mode,
            _pad: [0.0, 0.0],
        };
        queue.write_buffer(&res.uniform_buffer, 0, bytemuck::bytes_of(&uniforms));
        upload(queue, &res.dynamic_buffer, &self.ephemeral, DYNAMIC_CAPACITY, "arcs.dynamic");
    }

    //actual drawing. static_count is the retained edge vertex count Map last uploaded
    pub(crate) fn paint(&self, render_pass: &mut wgpu::RenderPass<'static>, res: &ArcRenderResources, static_count: u32) {
        render_pass.set_pipeline(&res.pipeline);
        render_pass.set_bind_group(0, &res.bind_group, &[]);
        let static_count = static_count.min(STATIC_CAPACITY as u32);
        if static_count > 0 {
            render_pass.set_vertex_buffer(0, res.static_buffer.slice(..));
            render_pass.draw(0..static_count, 0..1);
        }
        let dynamic_count = (self.ephemeral.len() as u64).min(DYNAMIC_CAPACITY) as u32;
        if dynamic_count > 0 {
            render_pass.set_vertex_buffer(0, res.dynamic_buffer.slice(..));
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

//densify a great-circle arc and append it to out: unit vectors for the globe view, map-plane positions (split at the antimeridian) for the flat view
pub fn push_arc(out: &mut Vec<ArcVertex>, a: DVec3, b: DVec3, color: [f32; 4], view: View, params: ProjectionParams) {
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
