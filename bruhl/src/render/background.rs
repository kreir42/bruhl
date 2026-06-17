use super::globe::LIMB_VERTEX_COUNT;
use crate::map::CameraFrame;
use bytemuck::{Pod, Zeroable};
use std::sync::{Arc, Mutex};

pub(crate) const SHADER_SOURCE: &str = concat!(include_str!("projection.wgsl"), "\n", include_str!("background.wgsl")); //shared projection math prepended to this pass's own source

//a decoded RGBA8 reference image, ready to upload. shared (Arc) so the per-frame callback clones cheaply
pub struct DecodedImage {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>, //row-major, 4 bytes per pixel, tightly packed
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct Uniforms {
    view_proj: [[f32; 4]; 4],
    eye: [f32; 3],
    mode: u32, //0 = 3D globe, 1 = equirectangular, 2 = Mercator
    top_lat: f32,
    bottom_lat: f32,
    lon_offset: f32,
    center_lon: f32, //flat mode: 2D camera center longitude (the map quad follows the wrapped pan)
    image_mode: u32, //source image projection: 1 = equirectangular, 2 = Mercator
    proj_param: f32, //flat mode: view projection tunable (see projection.wgsl flat_half_height)
    _pad: [u32; 2],  //pad to a 16-byte multiple, required for a uniform buffer
}

//the texture currently on the GPU; Arc identity tracks whether re-upload is needed
struct TextureBundle {
    bind_group: wgpu::BindGroup,
    image: Arc<DecodedImage>, //pointer used for staleness check; also keeps texture alive via the bind group's view
    #[allow(dead_code)] //kept alive for the bind group's texture view
    texture: wgpu::Texture,
}

pub(crate) struct BackgroundRenderResources {
    pipeline: wgpu::RenderPipeline,
    bind_group_layout: wgpu::BindGroupLayout,
    uniform_buffer: wgpu::Buffer,
    sampler: wgpu::Sampler,
    image_format: wgpu::TextureFormat, //sRGB-aware iff the render target is, so the image reproduces 1:1
    current: Mutex<Option<TextureBundle>>,
}

impl BackgroundRenderResources {
    pub(crate) fn new(device: &wgpu::Device, target_format: wgpu::TextureFormat) -> Self {
        let uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("background.uniforms"),
            size: std::mem::size_of::<Uniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("background.bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("background.sampler"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("background.shader"),
            source: wgpu::ShaderSource::Wgsl(SHADER_SOURCE.into()),
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("background.pl"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("background.pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[], //positions generated from the vertex index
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
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING), //honor the reference image's alpha, compositing it over the globe drawn underneath
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });

        let image_format = if target_format.is_srgb() {
            wgpu::TextureFormat::Rgba8UnormSrgb
        } else {
            wgpu::TextureFormat::Rgba8Unorm
        };

        Self {
            pipeline,
            bind_group_layout,
            uniform_buffer,
            sampler,
            image_format,
            current: Mutex::new(None),
        }
    }

    fn upload(&self, device: &wgpu::Device, queue: &wgpu::Queue, image: Arc<DecodedImage>) -> TextureBundle {
        let size = wgpu::Extent3d {
            width: image.width,
            height: image.height,
            depth_or_array_layers: 1,
        };
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("background.texture"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: self.image_format,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        //queue.write_texture takes tightly-packed rows
        queue.write_texture(
            texture.as_image_copy(),
            &image.rgba,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(4 * image.width),
                rows_per_image: Some(image.height),
            },
            size,
        );
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("background.bind_group"),
            layout: &self.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.uniform_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
            ],
        });
        TextureBundle { bind_group, image, texture }
    }
}

//per-frame draw inputs. carries the decoded image every frame (cheap Arc clone). the texture is only re-uploaded when the Arc pointer changes the reference image and its placement. the camera uniforms come from the shared CameraFrame
pub struct BackgroundFrame {
    pub image: Arc<DecodedImage>,
    pub top_lat: f32,
    pub bottom_lat: f32,
    pub lon_offset: f32,
    pub image_mode: u32, //source image projection mode (View::Flat(proj).shader_mode())
}

impl BackgroundRenderResources {
    //needs the device because a changed image re-creates the GPU texture
    pub(crate) fn prepare(&self, device: &wgpu::Device, queue: &wgpu::Queue, cam: &CameraFrame, frame: &BackgroundFrame) {
        let uniforms = Uniforms {
            view_proj: cam.view_proj.to_cols_array_2d(),
            eye: cam.eye.into(),
            mode: cam.view.shader_mode(),
            top_lat: frame.top_lat,
            bottom_lat: frame.bottom_lat,
            lon_offset: frame.lon_offset,
            center_lon: cam.center_lon,
            image_mode: frame.image_mode,
            proj_param: cam.proj_param,
            _pad: [0; 2],
        };
        queue.write_buffer(&self.uniform_buffer, 0, bytemuck::bytes_of(&uniforms));

        let mut current = self.current.lock().unwrap();
        let stale = current.as_ref().is_none_or(|b| !Arc::ptr_eq(&b.image, &frame.image));
        if stale {
            *current = Some(self.upload(device, queue, frame.image.clone()));
        }
    }

    pub(crate) fn paint(&self, render_pass: &mut wgpu::RenderPass<'static>) {
        let current = self.current.lock().unwrap();
        let Some(bundle) = current.as_ref() else {
            return;
        };
        render_pass.set_pipeline(&self.pipeline);
        render_pass.set_bind_group(0, &bundle.bind_group, &[]);
        render_pass.draw(0..LIMB_VERTEX_COUNT, 0..1);
    }
}
