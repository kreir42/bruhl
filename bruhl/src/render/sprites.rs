use crate::render::{
    buffer::{DYNAMIC_BUFFER_GROWTH_FACTOR, GrowableBuffer},
    flat::View,
    markers::MarkerStyle,
    renderer::CameraFrame,
};
use bytemuck::{Pod, Zeroable};
use glam::DVec3;

pub(crate) const SHADER_SOURCE: &str = concat!(include_str!("projection.wgsl"), "\n", include_str!("sprites.wgsl")); //shared projection math prepended to this pass's own source

//one disc sprite, expanded to a screen-space quad in the vertex shader. the position is the unit-sphere point in every view: the shader projects it, so the instance is view-independent and a moved marker rewrites only its own 32 bytes
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Pod, Zeroable)]
pub(crate) struct SpriteInstance {
    pub pos: [f32; 3],
    pub radius_px: f32,
    pub color: [f32; 4],
}

impl SpriteInstance {
    pub(crate) fn new(pos: DVec3, style: &MarkerStyle) -> Self {
        Self {
            pos: pos.as_vec3().into(),
            radius_px: style.radius_px,
            color: style.color,
        }
    }
}

//one sprite overlay in world space, drawn for one frame
#[derive(Clone, Copy, Debug)]
pub struct OverlayPoint {
    pub pos: DVec3,
    pub color: [f32; 4],
    pub radius_px: f32,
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
    px_scale: f32,   //physical pixels per logical pixel; radii arrive in logical pixels
    proj_param: f32, //ProjectionParams::shader_param for the flat views' forward projection
    _pad: [f32; 2],
}

//shared GPU program for the sprite pass (markers and overlay points): the pipeline + its bind-group layout, reused by every view's SpriteLayer
pub(crate) struct SpriteProgram {
    pipeline: wgpu::RenderPipeline,
    bind_group_layout: wgpu::BindGroupLayout,
}

impl SpriteProgram {
    pub(crate) fn new(device: &wgpu::Device, target_format: wgpu::TextureFormat) -> Self {
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("sprites.bgl"),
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
            label: Some("sprites.shader"),
            source: wgpu::ShaderSource::Wgsl(SHADER_SOURCE.into()),
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("sprites.pl"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("sprites.pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<SpriteInstance>() as u64,
                    step_mode: wgpu::VertexStepMode::Instance,
                    attributes: &wgpu::vertex_attr_array![0 => Float32x4, 1 => Float32x4],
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
        Self { pipeline, bind_group_layout }
    }
}

//one view's sprite-pass state: its camera uniform + bind group and the per-frame overlay sprites. the marker sets' sprite buffers live in the view's marker layers and draw through draw
pub(crate) struct SpriteLayer {
    uniform_buffer: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    overlay_buffer: GrowableBuffer, //per-frame hover/ghost overlay; grows with DYNAMIC_BUFFER_GROWTH_FACTOR headroom
}

impl SpriteLayer {
    pub(crate) fn new(device: &wgpu::Device, program: &SpriteProgram) -> Self {
        let overlay_buffer = GrowableBuffer::new(
            device,
            wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            DYNAMIC_BUFFER_GROWTH_FACTOR,
            "sprites.overlay",
        );
        let uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sprites.uniforms"),
            size: std::mem::size_of::<Uniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("sprites.bind_group"),
            layout: &program.bind_group_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buffer.as_entire_binding(),
            }],
        });
        Self {
            uniform_buffer,
            bind_group,
            overlay_buffer,
        }
    }

    //write the camera uniforms and upload the overlay. returns the overlay sprite count to draw
    pub(crate) fn prepare(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, cam: &CameraFrame, overlay: &[SpriteInstance]) -> u32 {
        let uniforms = Uniforms {
            view_proj: cam.view_proj.to_cols_array_2d(),
            eye_dir: cam.eye_dir.normalize().into(),
            horizon: cam.horizon,
            viewport: [cam.viewport.x.max(1.0), cam.viewport.y.max(1.0)],
            center_lon: cam.center_lon,
            mode: cam.view.shader_mode(),
            px_scale: cam.px_scale,
            proj_param: cam.proj_param,
            _pad: [0.0; 2],
        };
        queue.write_buffer(&self.uniform_buffer, 0, bytemuck::bytes_of(&uniforms));
        self.overlay_buffer.upload(device, queue, overlay)
    }

    pub(crate) fn paint_overlay(&self, render_pass: &mut wgpu::RenderPass<'static>, program: &SpriteProgram, view: View, count: u32) {
        self.draw(render_pass, program, view, &self.overlay_buffer, count);
    }

    //draw count sprite instances from buffer under this view's camera. the flat view draws every instance twice, the copy one period over (see sprites.wgsl)
    pub(crate) fn draw(&self, render_pass: &mut wgpu::RenderPass<'static>, program: &SpriteProgram, view: View, buffer: &GrowableBuffer, count: u32) {
        if count == 0 {
            return;
        }
        let vertices = match view {
            View::Globe => 0..6,
            View::Flat(_) => 0..12,
        };
        render_pass.set_pipeline(&program.pipeline);
        render_pass.set_bind_group(0, &self.bind_group, &[]);
        render_pass.set_vertex_buffer(0, buffer.buffer().slice(..));
        render_pass.draw(vertices, 0..count);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sphere::primitives::lat_lon_to_unit;

    #[test]
    fn an_instance_keeps_the_unit_position_and_the_style() {
        let p = lat_lon_to_unit(0.3, -1.2);
        let style = MarkerStyle {
            color: [0.1, 0.2, 0.3, 0.4],
            radius_px: 5.0,
        };
        let inst = SpriteInstance::new(p, &style);
        assert_eq!((inst.color, inst.radius_px), (style.color, 5.0));
        let c = inst.pos;
        assert!((DVec3::new(c[0] as f64, c[1] as f64, c[2] as f64) - p).length() < 1e-6);
        assert_eq!(std::mem::size_of::<SpriteInstance>(), 32);
    }
}
