use super::{Camera, View};
use bytemuck::{Pod, Zeroable};
use eframe::{egui, egui_wgpu, wgpu};
use egui_wgpu::{CallbackTrait, ScreenDescriptor};
use glam::{Mat4, Vec3};
use std::sync::Arc;

//the globe and faces passes share a fragment-generating proxy: a camera-facing fan disk sized to the sphere's silhouette. both fragment shaders ray-cast the analytic sphere, so the disk only decides which pixels run
pub const LIMB_SEGMENTS: u32 = 64; //fan resolution; must match SEGMENTS in globe.wgsl and faces.wgsl
pub const LIMB_SAFETY: f64 = 1.01; //disk enlargement so the fan's straight edges still cover the limb circle; must match SAFETY in the shaders
pub const LIMB_VERTEX_COUNT: u32 = LIMB_SEGMENTS * 3; //triangle-list fan: one triangle per segment

pub(crate) const SHADER_SOURCE: &str = concat!(include_str!("projection.wgsl"), "\n", include_str!("globe.wgsl")); //shared projection math (render/projection.wgsl) prepended to this pass's own source

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct Uniforms {
    view_proj: [[f32; 4]; 4],
    light_dir: [f32; 3],
    mode: u32,       //0 = 3D globe, 1 = equirectangular, 2 = Mercator
    eye: [f32; 3],   //camera world position
    center_lon: f32, //flat mode: 2D camera center longitude (the map quad follows the wrapped pan)
    proj_param: f32, //flat mode: projection tunable (see projection.wgsl flat_half_height)
    _pad: [f32; 3],  //pad to a 16-byte multiple, required for a uniform buffer
}

pub struct GlobeRenderResources {
    pipeline: wgpu::RenderPipeline,
    uniform_buffer: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
}

impl GlobeRenderResources {
    pub fn new(device: &wgpu::Device, target_format: wgpu::TextureFormat) -> Self {
        let uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("globe.uniforms"),
            size: std::mem::size_of::<Uniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        //make uniform buffer visible to both vertex and fragment stages
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("globe.bgl"),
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
            label: Some("globe.bind_group"),
            layout: &bind_group_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buffer.as_entire_binding(),
            }],
        });

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("globe.shader"),
            source: wgpu::ShaderSource::Wgsl(SHADER_SOURCE.into()),
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("globe.pl"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });

        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("globe.pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[], //positions are generated from the vertex index, no vertex buffer
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                strip_index_format: None,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None, //the proxy is a single flat disk: nothing to cull
                unclipped_depth: false,
                polygon_mode: wgpu::PolygonMode::Fill,
                conservative: false,
            },
            depth_stencil: None, //TODO? maybe needed later
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: target_format,
                    blend: None,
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
        }
    }
}

//per-frame, created in App::ui
pub struct GlobeRendererCallback {
    pub view_proj: Mat4,
    pub light_dir: Vec3,
    pub eye: Vec3, //camera world position
    pub view: View,
    pub center_lon: f32, //flat mode only
    pub proj_param: f32, //flat mode only (see projection.wgsl flat_half_height)
}

impl CallbackTrait for GlobeRendererCallback {
    //write view_proj and light_dir into the uniform buffer
    fn prepare(
        &self,
        _device: &wgpu::Device,
        queue: &wgpu::Queue,
        _screen_descriptor: &ScreenDescriptor,
        _egui_encoder: &mut wgpu::CommandEncoder,
        callback_resources: &mut egui_wgpu::CallbackResources,
    ) -> Vec<wgpu::CommandBuffer> {
        let Some(res) = callback_resources.get::<Arc<GlobeRenderResources>>() else {
            return Vec::new();
        };
        let uniforms = Uniforms {
            view_proj: self.view_proj.to_cols_array_2d(),
            light_dir: self.light_dir.normalize().into(),
            mode: self.view.shader_mode(),
            eye: self.eye.into(),
            center_lon: self.center_lon,
            proj_param: self.proj_param,
            _pad: [0.0; 3],
        };
        queue.write_buffer(&res.uniform_buffer, 0, bytemuck::bytes_of(&uniforms));
        Vec::new()
    }

    //actual drawing
    fn paint(&self, _info: egui::PaintCallbackInfo, render_pass: &mut wgpu::RenderPass<'static>, callback_resources: &egui_wgpu::CallbackResources) {
        let Some(res) = callback_resources.get::<Arc<GlobeRenderResources>>() else {
            return;
        };
        render_pass.set_pipeline(&res.pipeline);
        render_pass.set_bind_group(0, &res.bind_group, &[]);
        render_pass.draw(0..LIMB_VERTEX_COUNT, 0..1);
    }
}

pub fn default_light_dir(camera: &Camera) -> Vec3 {
    camera.eye_f32().normalize() //light comes from the direction of the camera
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    #[test]
    fn fan_edges_cover_the_limb_circle() {
        //the fan's straight rim edges chord across the limb circle, dipping inward to the polygon's apothem
        //enlarging the disk by LIMB_SAFETY must keep that apothem at or beyond the true limb (radius 1 in limb-plane units), or the sphere's silhouette would be clipped
        let apothem = LIMB_SAFETY * (PI / LIMB_SEGMENTS as f64).cos();
        assert!(apothem >= 1.0, "fan edges dip inside the limb: apothem {apothem}");
    }
}
