use crate::{
    map::CameraFrame,
    render::flat::{ProjectionParams, View},
};
use bytemuck::{Pod, Zeroable};
use glam::DVec3;

//vertex rgbas and sizes. hover/ghost are drawn in the dynamic overlay
pub const VERTEX_COLOR: [f32; 4] = [0.92, 0.93, 0.97, 1.0];
pub const VERTEX_DERIVED_COLOR: [f32; 4] = [0.55, 0.85, 0.95, 1.0];
pub const VERTEX_HOVER_COLOR: [f32; 4] = [1.0, 0.86, 0.30, 1.0];
pub const GHOST_VERTEX_COLOR: [f32; 4] = [0.80, 0.90, 1.0, 0.65];
pub const GHOST_VERTEX_INVALID_COLOR: [f32; 4] = [1.0, 0.35, 0.35, 0.8]; //a click/release that the committer would refuse
pub const VERTEX_RADIUS: f32 = 5.0;
pub const VERTEX_HIGHLIGHT_RADIUS: f32 = 7.0;

const STATIC_CAPACITY: u64 = 200_000; //all vertices, updated on add/remove
const DYNAMIC_CAPACITY: u64 = 64; //hover/ghost, updated every frame

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct VertexInstance {
    pub center: [f32; 3],
    pub color: [f32; 4],
    pub radius: f32,
}

//one vertex-sprite overlay in world space; bruhl projects it for the active view each frame
pub struct OverlayPoint {
    pub pos: DVec3,
    pub color: [f32; 4],
    pub radius: f32,
}

//append the sprite for one vertex: a unit vector in the globe view, a single map-plane position in the flat view
pub(crate) fn push_instances(out: &mut Vec<VertexInstance>, center: DVec3, color: [f32; 4], radius: f32, view: View, params: ProjectionParams) {
    match view {
        View::Globe => out.push(VertexInstance {
            center: [center.x as f32, center.y as f32, center.z as f32],
            color,
            radius,
        }),
        View::Flat(proj) => {
            let m = proj.unit_to_map(center, params);
            out.push(VertexInstance {
                center: [m.x as f32, m.y as f32, 0.0],
                color,
                radius,
            });
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct Uniforms {
    view_proj: [[f32; 4]; 4],
    eye_dir: [f32; 3],
    horizon: f32,
    viewport: [f32; 2],
    center_lon: f32, //flat mode: the camera's center longitude; the shader wraps each sprite to the period nearest it
    mode: u32,       //View::shader_mode(): 0 = globe, 1 = equirectangular, 2 = Mercator
}

pub(crate) struct VertexRenderResources {
    pipeline: wgpu::RenderPipeline,
    uniform_buffer: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    static_buffer: wgpu::Buffer,
    dynamic_buffer: wgpu::Buffer,
}

impl VertexRenderResources {
    pub(crate) fn new(device: &wgpu::Device, target_format: wgpu::TextureFormat) -> Self {
        let static_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("vertices.static"),
            size: STATIC_CAPACITY * std::mem::size_of::<VertexInstance>() as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let dynamic_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("vertices.dynamic"),
            size: DYNAMIC_CAPACITY * std::mem::size_of::<VertexInstance>() as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("vertices.uniforms"),
            size: std::mem::size_of::<Uniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("vertices.bgl"),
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
            label: Some("vertices.bind_group"),
            layout: &bind_group_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buffer.as_entire_binding(),
            }],
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("vertices.shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("vertices.wgsl").into()),
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("vertices.pl"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("vertices.pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<VertexInstance>() as u64,
                    step_mode: wgpu::VertexStepMode::Instance,
                    attributes: &wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x4, 2 => Float32],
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

    //replace the retained vertex sprites. Map calls this only when the scene/view/params changed
    pub(crate) fn upload_static(&self, queue: &wgpu::Queue, instances: &[VertexInstance]) {
        upload(queue, &self.static_buffer, instances, STATIC_CAPACITY, "vertices.static");
    }
}

fn upload(queue: &wgpu::Queue, buffer: &wgpu::Buffer, data: &[VertexInstance], capacity: u64, what: &str) {
    let n = (data.len() as u64).min(capacity) as usize;
    if data.len() as u64 > capacity {
        tracing::warn!("{what}: {} vertex instances exceeds capacity {capacity}, truncating", data.len()); //TODO remove limits
    }
    if n > 0 {
        queue.write_buffer(buffer, 0, bytemuck::cast_slice(&data[..n]));
    }
}

impl VertexRenderResources {
    //write the camera uniforms and upload the ephemeral overlay. returns the ephemeral sprite count to draw. the retained sprites live in Map
    pub(crate) fn prepare(&self, queue: &wgpu::Queue, cam: &CameraFrame, ephemeral: &[VertexInstance]) -> u32 {
        let uniforms = Uniforms {
            view_proj: cam.view_proj.to_cols_array_2d(),
            eye_dir: cam.eye_dir.normalize().into(),
            horizon: cam.horizon,
            viewport: [cam.viewport.x.max(1.0), cam.viewport.y.max(1.0)],
            center_lon: cam.center_lon,
            mode: cam.view.shader_mode(),
        };
        queue.write_buffer(&self.uniform_buffer, 0, bytemuck::bytes_of(&uniforms));
        upload(queue, &self.dynamic_buffer, ephemeral, DYNAMIC_CAPACITY, "vertices.dynamic");
        (ephemeral.len() as u64).min(DYNAMIC_CAPACITY) as u32
    }

    //static_count is the retained sprite count Map last uploaded; dynamic_count is this frame's ephemeral count from prepare
    pub(crate) fn paint(&self, render_pass: &mut wgpu::RenderPass<'static>, static_count: u32, dynamic_count: u32) {
        render_pass.set_pipeline(&self.pipeline);
        render_pass.set_bind_group(0, &self.bind_group, &[]);
        let static_count = static_count.min(STATIC_CAPACITY as u32);
        if static_count > 0 {
            render_pass.set_vertex_buffer(0, self.static_buffer.slice(..));
            render_pass.draw(0..6, 0..static_count);
        }
        if dynamic_count > 0 {
            render_pass.set_vertex_buffer(0, self.dynamic_buffer.slice(..));
            render_pass.draw(0..6, 0..dynamic_count);
        }
    }
}
