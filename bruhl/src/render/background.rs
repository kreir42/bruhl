use super::globe::LIMB_VERTEX_COUNT;
use crate::{
    map::{ImagePlacement, ImageProjection},
    render::renderer::CameraFrame,
};
use bytemuck::{Pod, Zeroable};
use std::{collections::HashMap, fmt, sync::Arc};

pub(crate) const SHADER_SOURCE: &str = concat!(include_str!("projection.wgsl"), "\n", include_str!("background.wgsl")); //shared projection math prepended to this pass's own source
pub(crate) const MIPMAP_SHADER_SOURCE: &str = include_str!("mipmap.wgsl");

//levels in a full mip chain down to 1×1
fn mip_level_count(width: u32, height: u32) -> u32 {
    u32::BITS - width.max(height).max(1).leading_zeros()
}

//a decoded RGBA8 image (a background image, or an icon for Bruhl::add_icon), ready to upload. a background is shared (Arc) so the per-frame callback clones cheaply
pub struct DecodedImage {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>, //row-major, 4 bytes per pixel, tightly packed
}

//why an image file didn't decode
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ImageError {
    TooLarge { width: u32, height: u32, max_side: u32 }, //over the GPU's texture size limit, found from the header before decoding
    Decode(String),                                      //not a PNG or JPEG, or a damaged one
}

impl fmt::Display for ImageError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ImageError::TooLarge { width, height, max_side } => write!(
                f,
                "the image is {width}×{height} px, over the GPU's texture limit of {max_side}×{max_side} px: downscale it"
            ),
            ImageError::Decode(e) => write!(f, "the image doesn't decode: {e}"),
        }
    }
}

impl std::error::Error for ImageError {}

impl DecodedImage {
    //a PNG or JPEG file's pixels. one wider or taller than max_side (Bruhl::max_texture_side) is refused from its header, before decoding allocates
    pub fn decode(data: &[u8], max_side: u32) -> Result<Self, ImageError> {
        let failed = |e: image::ImageError| ImageError::Decode(e.to_string());
        let reader = || image::ImageReader::new(std::io::Cursor::new(data)).with_guessed_format();
        let (width, height) = reader()
            .map_err(|e| ImageError::Decode(e.to_string()))?
            .into_dimensions()
            .map_err(failed)?;
        if width > max_side || height > max_side {
            return Err(ImageError::TooLarge { width, height, max_side });
        }
        let mut reader = reader().map_err(|e| ImageError::Decode(e.to_string()))?;
        reader.no_limits(); //the size is bounded above, and with it the allocation
        let rgba = reader.decode().map_err(failed)?.into_rgba8();
        Ok(Self {
            width,
            height,
            rgba: rgba.into_raw(),
        })
    }
}

//the texture format an RGBA8 image uploads as: sRGB-aware iff the render target is, so the image reproduces 1:1
pub(crate) fn image_format(target_format: wgpu::TextureFormat) -> wgpu::TextureFormat {
    if target_format.is_srgb() {
        wgpu::TextureFormat::Rgba8UnormSrgb
    } else {
        wgpu::TextureFormat::Rgba8Unorm
    }
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct Uniforms {
    view_proj: [[f32; 4]; 4],
    eye: [f32; 3],
    mode: u32, //0 = 3D globe, 1 = equirectangular, 2 = Mercator, 3 = azimuthal equidistant
    top_lat: f32,
    bottom_lat: f32,
    lon_offset: f32,
    center_lon: f32,    //flat mode: 2D camera center longitude (the map quad follows the wrapped pan)
    image_mode: u32,    //source image projection: 1 = equirectangular, 2 = Mercator
    proj_param: f32,    //flat mode: view projection tunable (see projection.wgsl flat_half_height)
    _pad: [u32; 2],     //aligns proj_rot to 16 bytes, as WGSL lays out a vec4
    proj_rot: [f32; 4], //the azimuthal map's rotation (see projection.wgsl)
}

//a texture currently on the GPU; Arc identity tracks whether re-upload is needed. shared across views (the image is view-independent), so it lives in the BackgroundProgram's pool keyed by background id
struct TextureBundle {
    bind_group: wgpu::BindGroup, //group 1: texture + sampler
    image: Arc<DecodedImage>,    //pointer used for staleness check; also keeps texture alive via the bind group's view
    #[allow(dead_code)] //kept alive for the bind group's texture view
    texture: wgpu::Texture,
}

//shared GPU program for the background pass: the pipeline, the sampler, and a pool of reference image textures keyed by background id, each with its group-1 bind group. a MapMode selects which id to draw; every view's BackgroundLayer draws it with its own camera uniform
pub(crate) struct BackgroundProgram {
    pipeline: wgpu::RenderPipeline,
    uniform_bgl: wgpu::BindGroupLayout, //group 0: per-view camera uniform
    tex_bgl: wgpu::BindGroupLayout,     //group 1: shared texture + sampler; also the mip blit's only group
    sampler: wgpu::Sampler,
    mip_pipeline: wgpu::RenderPipeline,   //draws each mip level from the one above it at upload
    image_format: wgpu::TextureFormat,    //sRGB-aware iff the render target is, so the image reproduces 1:1
    pool: HashMap<String, TextureBundle>, //background id -> uploaded texture; kept in sync with Bruhl's background pool
}

impl BackgroundProgram {
    pub(crate) fn new(device: &wgpu::Device, target_format: wgpu::TextureFormat) -> Self {
        let uniform_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("background.uniform_bgl"),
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

        let tex_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("background.tex_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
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
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("background.shader"),
            source: wgpu::ShaderSource::Wgsl(SHADER_SOURCE.into()),
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("background.pl"),
            bind_group_layouts: &[Some(&uniform_bgl), Some(&tex_bgl)],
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

        let mip_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("background.mip_shader"),
            source: wgpu::ShaderSource::Wgsl(MIPMAP_SHADER_SOURCE.into()),
        });
        let mip_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("background.mip_pl"),
            bind_group_layouts: &[Some(&tex_bgl)],
            immediate_size: 0,
        });
        let mip_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("background.mip_pipeline"),
            layout: Some(&mip_layout),
            vertex: wgpu::VertexState {
                module: &mip_shader,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &mip_shader,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: image_format(target_format),
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });

        Self {
            pipeline,
            uniform_bgl,
            tex_bgl,
            sampler,
            mip_pipeline,
            image_format: image_format(target_format),
            pool: HashMap::new(),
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
            mip_level_count: mip_level_count(image.width, image.height),
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: self.image_format,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::RENDER_ATTACHMENT,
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
        self.generate_mips(device, queue, &texture);
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let bind_group = self.tex_bind_group(device, &view);
        TextureBundle { bind_group, image, texture }
    }

    fn tex_bind_group(&self, device: &wgpu::Device, view: &wgpu::TextureView) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("background.tex_bind_group"),
            layout: &self.tex_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
            ],
        })
    }

    //fill levels 1.. of a texture whose level 0 is written, each from the one above. the queue runs the level-0 write first, as it was queued before this submit
    fn generate_mips(&self, device: &wgpu::Device, queue: &wgpu::Queue, texture: &wgpu::Texture) {
        let level_view = |level| {
            texture.create_view(&wgpu::TextureViewDescriptor {
                base_mip_level: level,
                mip_level_count: Some(1),
                ..Default::default()
            })
        };
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("background.mips"),
        });
        for level in 1..texture.mip_level_count() {
            let src = self.tex_bind_group(device, &level_view(level - 1));
            let dst = level_view(level);
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("background.mip_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &dst,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                ..Default::default()
            });
            pass.set_pipeline(&self.mip_pipeline);
            pass.set_bind_group(0, &src, &[]);
            pass.draw(0..3, 0..1);
        }
        queue.submit([encoder.finish()]);
    }

    //reconcile the GPU texture pool with Bruhl's background pool: upload ids that are new or whose image Arc changed, drop ids no longer present. called once per frame by the core before any view draws
    pub(crate) fn sync(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, pool: &HashMap<String, BackgroundFrame>) {
        self.pool.retain(|id, _| pool.contains_key(id));
        for (id, frame) in pool {
            let stale = self.pool.get(id).is_none_or(|b| !Arc::ptr_eq(&b.image, &frame.image));
            if stale {
                let bundle = self.upload(device, queue, frame.image.clone());
                self.pool.insert(id.clone(), bundle);
            }
        }
    }
}

//a pooled background image and its placement, independent of the view's projection. the texture is re-uploaded only when the Arc pointer changes. the camera uniforms come from the shared CameraFrame
pub struct BackgroundFrame {
    pub image: Arc<DecodedImage>,
    pub placement: ImagePlacement,
}

//one view's background-pass state: its camera uniform + the group-0 bind group. the shared texture lives in the BackgroundProgram
pub(crate) struct BackgroundLayer {
    uniform_buffer: wgpu::Buffer,
    uniform_bind_group: wgpu::BindGroup,
}

impl BackgroundLayer {
    pub(crate) fn new(device: &wgpu::Device, program: &BackgroundProgram) -> Self {
        let uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("background.uniforms"),
            size: std::mem::size_of::<Uniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let uniform_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("background.uniform_bind_group"),
            layout: &program.uniform_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buffer.as_entire_binding(),
            }],
        });
        Self {
            uniform_buffer,
            uniform_bind_group,
        }
    }

    //write this view's per-frame camera uniform
    pub(crate) fn prepare(&self, queue: &wgpu::Queue, cam: &CameraFrame, frame: &BackgroundFrame) {
        let ImagePlacement {
            projection,
            top_lat,
            bottom_lat,
            lon_offset,
        } = frame.placement;
        let top_lat = top_lat as f32;
        let uniforms = Uniforms {
            view_proj: cam.view_proj.to_cols_array_2d(),
            eye: cam.eye.into(),
            mode: cam.view.shader_mode(),
            top_lat,
            bottom_lat: (bottom_lat as f32).min(top_lat - 1e-4), //a band of no height would divide by zero in the shader
            lon_offset: lon_offset as f32,
            center_lon: cam.center_lon,
            image_mode: match projection {
                ImageProjection::Equirectangular => 1, //the view mode numbering
                ImageProjection::Mercator => 2,
            },
            proj_param: cam.proj_param,
            _pad: [0; 2],
            proj_rot: cam.proj_rot,
        };
        queue.write_buffer(&self.uniform_buffer, 0, bytemuck::bytes_of(&uniforms));
    }

    pub(crate) fn paint(&self, render_pass: &mut wgpu::RenderPass<'static>, program: &BackgroundProgram, id: &str) {
        let Some(bundle) = program.pool.get(id) else {
            return;
        };
        render_pass.set_pipeline(&program.pipeline);
        render_pass.set_bind_group(0, &self.uniform_bind_group, &[]);
        render_pass.set_bind_group(1, &bundle.bind_group, &[]);
        render_pass.draw(0..LIMB_VERTEX_COUNT, 0..1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn png(width: u32, height: u32) -> Vec<u8> {
        let mut png = Vec::new();
        image::RgbaImage::from_pixel(width, height, image::Rgba([10, 20, 30, 255]))
            .write_to(&mut std::io::Cursor::new(&mut png), image::ImageFormat::Png)
            .unwrap();
        png
    }

    #[test]
    fn decoding_checks_size_before_pixels() {
        let image = DecodedImage::decode(&png(6, 3), 6).unwrap();
        assert_eq!((image.width, image.height, &image.rgba[..4]), (6, 3, &[10, 20, 30, 255][..]));
        assert_eq!(
            DecodedImage::decode(&png(6, 3), 5).err(),
            Some(ImageError::TooLarge {
                width: 6,
                height: 3,
                max_side: 5
            })
        );
        let mut cut = png(6, 3);
        cut.truncate(cut.len() / 2);
        assert!(matches!(DecodedImage::decode(&cut, 64), Err(ImageError::Decode(_))));
        assert!(matches!(DecodedImage::decode(b"GIF89a", 64), Err(ImageError::Decode(_))));
    }
}
