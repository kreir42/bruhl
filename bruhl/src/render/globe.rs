use super::Camera;
use crate::render::renderer::CameraFrame;
use bytemuck::{Pod, Zeroable};
use glam::Vec3;

//the globe, background and faces passes share a fragment-generating proxy: a camera-facing fan disk sized to the sphere's silhouette, in the limb plane. each fragment shader ray-casts the analytic sphere, so the disk only decides which pixels run. its vertices come from silhouette_vertex in projection.wgsl
pub(crate) const LIMB_SEGMENTS: u32 = 64; //fan resolution; mirrored in projection.wgsl
#[cfg(test)]
const LIMB_SAFETY: f64 = 1.01; //disk enlargement so the fan's straight edges still cover the limb circle; mirrored in projection.wgsl (only the tests read it on the Rust side)
pub(crate) const LIMB_VERTEX_COUNT: u32 = LIMB_SEGMENTS * 3; //triangle-list fan: one triangle per segment

pub(crate) const SHADER_SOURCE: &str = concat!(
    include_str!("projection.wgsl"),
    "\n",
    include_str!("color.wgsl"),
    "\n",
    include_str!("globe.wgsl")
); //shared projection math (render/projection.wgsl) and color decoding prepended to this pass's own source

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct Uniforms {
    view_proj: [[f32; 4]; 4],
    light_dir: [f32; 3],
    mode: u32,            //0 = 3D globe, 1 = equirectangular, 2 = Mercator, 3 = azimuthal equidistant
    eye: [f32; 3],        //camera world position
    center_lon: f32,      //flat mode: 2D camera center longitude (the map quad follows the wrapped pan)
    proj_param: f32,      //flat mode: projection tunable (see projection.wgsl flat_half_height)
    _pad: [f32; 3],       //pad to a 16-byte multiple, required for a uniform buffer
    base_color: [f32; 4], //the unlit globe/map surface color (rgb used; a ignored)
}

//shared GPU program for the globe pass: the pipeline + its bind-group layout, created once and reused by every view's GlobeLayer
pub(crate) struct GlobeProgram {
    pipeline: wgpu::RenderPipeline,
    bind_group_layout: wgpu::BindGroupLayout,
}

impl GlobeProgram {
    pub(crate) fn new(device: &wgpu::Device, target_format: wgpu::TextureFormat) -> Self {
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
                compilation_options: super::target_options(target_format),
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
                compilation_options: super::target_options(target_format),
                targets: &[Some(wgpu::ColorTargetState {
                    format: target_format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });

        Self { pipeline, bind_group_layout }
    }
}

//one view's globe-pass state: its own camera uniform buffer + bind group. created from the shared GlobeProgram, drawn with it
pub(crate) struct GlobeLayer {
    uniform_buffer: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
}

impl GlobeLayer {
    pub(crate) fn new(device: &wgpu::Device, program: &GlobeProgram) -> Self {
        let uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("globe.uniforms"),
            size: std::mem::size_of::<Uniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("globe.bind_group"),
            layout: &program.bind_group_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buffer.as_entire_binding(),
            }],
        });
        Self { uniform_buffer, bind_group }
    }

    //write the shared camera uniforms (view_proj, light_dir, eye, mode) plus the surface color into the buffer
    pub(crate) fn prepare(&self, queue: &wgpu::Queue, cam: &CameraFrame, base_color: [f32; 4]) {
        let uniforms = Uniforms {
            view_proj: cam.view_proj.to_cols_array_2d(),
            light_dir: cam.light_dir.into(),
            mode: cam.view.shader_mode(),
            eye: cam.eye.into(),
            center_lon: cam.center_lon,
            proj_param: cam.proj_param,
            _pad: [0.0; 3],
            base_color,
        };
        queue.write_buffer(&self.uniform_buffer, 0, bytemuck::bytes_of(&uniforms));
    }

    //actual drawing, using the shared program's pipeline
    pub(crate) fn paint(&self, render_pass: &mut wgpu::RenderPass<'static>, program: &GlobeProgram) {
        render_pass.set_pipeline(&program.pipeline);
        render_pass.set_bind_group(0, &self.bind_group, &[]);
        render_pass.draw(0..LIMB_VERTEX_COUNT, 0..1);
    }
}

pub(crate) fn default_light_dir(camera: &Camera) -> Vec3 {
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

    #[test]
    fn limb_constants_match_the_shader() {
        let src = include_str!("projection.wgsl");
        for line in [
            format!("const LIMB_SEGMENTS: u32 = {LIMB_SEGMENTS}u;"),
            format!("const LIMB_SAFETY: f32 = {LIMB_SAFETY};"),
        ] {
            assert!(src.contains(&line), "projection.wgsl lacks `{line}`");
        }
    }
}
