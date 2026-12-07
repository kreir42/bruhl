use crate::Color;
use crate::Point;
use crate::render::{
    buffer::{DYNAMIC_BUFFER_GROWTH_FACTOR, GrowableBuffer},
    flat::View,
    icons::{AtlasTexture, IconAtlas},
    markers::{Marker, MarkerSize, Rotation},
    renderer::CameraFrame,
};
use crate::sphere::primitives::dvec;
use bytemuck::{Pod, Zeroable};
use glam::DVec3;
use std::ops::Range;

//the shared projection math and the sprite screen math prepended to this pass's own source
pub(crate) const SHADER_SOURCE: &str = concat!(
    include_str!("projection.wgsl"),
    "\n",
    include_str!("sprite_screen.wgsl"),
    "\n",
    include_str!("color.wgsl"),
    "\n",
    include_str!("sprites.wgsl")
);

//SpriteInstance::flags, mirrored in sprites.wgsl: bits 0-1 the rotation, bit 2 a surface size, bit 3 a decal (whose angle is always a bearing), bit 4 hidden by the view's placement
pub(crate) const ROTATION_BEARING: u32 = 1;
pub(crate) const ROTATION_SCREEN: u32 = 2;
pub(crate) const SIZE_SURFACE: u32 = 4;
pub(crate) const SIZE_DECAL: u32 = 8;
pub(crate) const HIDDEN: u32 = 16;
pub(crate) const DECAL_CELLS: u32 = 8; //a decal's quad is cut into this many cells each way, so it bends over the sphere; mirrored in sprites.wgsl

//one sprite, a disk or an icon, expanded to a screen-space quad in the vertex shader. the position is the unit-sphere point in every view: the shader projects it, turns it and sizes it, so the instance is view-independent and a moved or turned marker rewrites only its own 72 bytes
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Pod, Zeroable)]
pub(crate) struct SpriteInstance {
    pub pos: [f32; 3],
    pub radius: f32, //logical pixels, or radians on the surface under SIZE_SURFACE and SIZE_DECAL
    pub color: [f32; 4],
    pub secondary: [f32; 4],
    pub icon: [u16; 4], //the icon's atlas rect in texels (x, y, w, h); zero width draws a disk
    pub angle: f32,     //radians clockwise, from north under ROTATION_BEARING, from screen up under ROTATION_SCREEN
    pub flags: u32,
    pub clamp_px: [f32; 2], //under SIZE_SURFACE, the radius's bounds in logical pixels; under SIZE_DECAL, the least radius drawn first
}

impl SpriteInstance {
    //a marker's sprite; an icon the atlas no longer has draws as a disk
    pub(crate) fn new(marker: &Marker, atlas: &IconAtlas) -> Self {
        let style = &marker.style;
        let icon = style
            .icon
            .and_then(|id| atlas.rect(id))
            .map_or([0; 4], |r| [r.x, r.y, r.w, r.h].map(|v| v as u16));
        let (angle, rotation) = match marker.rotation {
            Rotation::ScreenUp => (0.0, 0),
            Rotation::Bearing(b) => (b as f32, ROTATION_BEARING),
            Rotation::Screen(a) => (a as f32, ROTATION_SCREEN),
        };
        let (radius, size, clamp_px) = match style.size {
            MarkerSize::Px(r) => (r, 0, [0.0; 2]),
            MarkerSize::Surface { radius_rad, min_px, max_px } => (radius_rad as f32, SIZE_SURFACE, [min_px, max_px]),
            MarkerSize::Decal { radius_rad, min_px } => (radius_rad as f32, SIZE_DECAL, [min_px, 0.0]),
        };
        let rotation = if size == SIZE_DECAL { 0 } else { rotation };
        Self {
            radius,
            secondary: style.secondary.to_array(),
            icon,
            angle,
            flags: rotation | size,
            clamp_px,
            ..Self::disk(dvec(marker.pos), style.color, 0.0)
        }
    }

    pub(crate) fn is_decal(&self) -> bool {
        self.flags & SIZE_DECAL != 0
    }

    pub(crate) fn disk(pos: DVec3, color: Color, radius_px: f32) -> Self {
        Self {
            pos: pos.as_vec3().into(),
            radius: radius_px,
            color: color.to_array(),
            secondary: [1.0; 4],
            icon: [0; 4],
            angle: 0.0,
            flags: 0,
            clamp_px: [0.0; 2],
        }
    }
}

//a run of a buffer's sprite instances drawn alike, all of one z: flat sprites, or decals, which take a grid of cells each
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct SpriteRun {
    pub(crate) instances: Range<u32>,
    pub(crate) decal: bool,
    pub(crate) z: i32,
}

//the runs of flat sprites and decals of each z in instances, in order, given each instance's z
pub(crate) fn sprite_runs(instances: &[SpriteInstance], zs: &[i32]) -> Vec<SpriteRun> {
    let mut runs: Vec<SpriteRun> = Vec::new();
    for (i, (inst, &z)) in instances.iter().zip(zs).enumerate() {
        let i = i as u32;
        match runs.last_mut() {
            Some(run) if run.decal == inst.is_decal() && run.z == z => run.instances.end = i + 1,
            _ => runs.push(SpriteRun {
                instances: i..i + 1,
                decal: inst.is_decal(),
                z,
            }),
        }
    }
    runs
}

//one sprite overlay in world space, drawn for one frame
#[derive(Clone, Copy, Debug)]
pub struct OverlayPoint {
    pub pos: Point,
    pub color: Color,
    pub radius_px: f32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct Uniforms {
    view_proj: [[f32; 4]; 4],
    eye_dir: [f32; 3],
    horizon: f32,
    viewport: [f32; 2],
    center_lon: f32,    //flat mode: the camera's center longitude; the shader wraps each sprite to the period nearest it
    mode: u32,          //View::shader_mode()
    px_scale: f32,      //physical pixels per logical pixel; radii arrive in logical pixels
    proj_param: f32,    //ProjectionParams::shader_param for the flat views' forward projection
    _pad: [f32; 2],     //aligns proj_rot to 16 bytes, as WGSL lays out a vec4
    proj_rot: [f32; 4], //the azimuthal map's rotation (see projection.wgsl)
}

//shared GPU program for the sprite pass (markers and overlay points): the pipeline, its bind-group layouts, and the icon atlas and mask textures (group 1), reused by every view's SpriteLayer. sprites blend premultiplied, so the atlas's linear filtering never darkens an icon's edge
pub(crate) struct SpriteProgram {
    pipeline: wgpu::RenderPipeline,
    bind_group_layout: wgpu::BindGroupLayout, //group 0: per-view camera uniform
    atlas_layout: wgpu::BindGroupLayout,      //group 1: the shared atlas texture + sampler + mask texture
    sampler: wgpu::Sampler,
    atlas: AtlasTexture,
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
        let atlas_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("sprites.atlas_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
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
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("sprites.atlas_sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("sprites.shader"),
            source: wgpu::ShaderSource::Wgsl(SHADER_SOURCE.into()),
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("sprites.pl"),
            bind_group_layouts: &[Some(&bind_group_layout), Some(&atlas_layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("sprites.pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                compilation_options: super::target_options(target_format),
                buffers: &[wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<SpriteInstance>() as u64,
                    step_mode: wgpu::VertexStepMode::Instance,
                    attributes: &wgpu::vertex_attr_array![
                        0 => Float32x4, 1 => Float32x4, 2 => Float32x4, 3 => Uint16x4, 4 => Float32, 5 => Uint32, 6 => Float32x2
                    ],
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
                    blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });
        let atlas = AtlasTexture::new(device, &atlas_layout, &sampler, target_format);
        Self {
            pipeline,
            bind_group_layout,
            atlas_layout,
            sampler,
            atlas,
        }
    }

    //the camera uniform's layout (group 0), which the text pass shares
    pub(crate) fn camera_layout(&self) -> &wgpu::BindGroupLayout {
        &self.bind_group_layout
    }

    //upload what the icon atlas gained since the last sync; called by Bruhl::prepare before any view draws
    pub(crate) fn sync_atlas(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, atlas: &mut IconAtlas) {
        self.atlas.sync(device, queue, &self.atlas_layout, &self.sampler, atlas);
    }
}

//one view's sprite-pass state: its camera uniform + bind group (shared with the text pass) and the per-frame overlay sprites. the marker sets' sprite buffers live in the view's marker layers and draw through draw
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
            proj_rot: cam.proj_rot,
        };
        queue.write_buffer(&self.uniform_buffer, 0, bytemuck::bytes_of(&uniforms));
        self.overlay_buffer.upload(device, queue, overlay)
    }

    //this view's camera uniform bind group, which the text pass binds too
    pub(crate) fn camera(&self) -> &wgpu::BindGroup {
        &self.bind_group
    }

    pub(crate) fn paint_overlay(&self, render_pass: &mut wgpu::RenderPass<'static>, program: &SpriteProgram, view: View, count: u32) {
        self.draw(
            render_pass,
            program,
            view,
            &self.overlay_buffer,
            &[SpriteRun {
                instances: 0..count,
                decal: false,
                z: 0,
            }],
        );
    }

    //draw the runs of sprite instances from buffer under this view's camera, in order: a flat sprite as one quad, a decal as its grid of cells. the flat view draws every instance twice, the copy one period over (see sprites.wgsl)
    pub(crate) fn draw(
        &self,
        render_pass: &mut wgpu::RenderPass<'static>,
        program: &SpriteProgram,
        view: View,
        buffer: &GrowableBuffer,
        runs: &[SpriteRun],
    ) {
        if runs.iter().all(|r| r.instances.is_empty()) {
            return;
        }
        let copies = if view.repeats() { 2 } else { 1 };
        render_pass.set_pipeline(&program.pipeline);
        render_pass.set_bind_group(0, &self.bind_group, &[]);
        render_pass.set_bind_group(1, &program.atlas.bind_group, &[]);
        render_pass.set_vertex_buffer(0, buffer.buffer().slice(..));
        for run in runs.iter().filter(|r| !r.instances.is_empty()) {
            let per_copy = if run.decal { DECAL_CELLS * DECAL_CELLS * 6 } else { 6 };
            render_pass.draw(0..per_copy * copies, run.instances.clone());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sphere::primitives::to_point;
    use crate::{
        render::{background::DecodedImage, markers::MarkerStyle},
        sphere::primitives::lat_lon_to_unit,
    };

    #[test]
    fn an_instance_keeps_the_unit_position_and_the_style() {
        let p = lat_lon_to_unit(0.3, -1.2);
        let style = MarkerStyle::disk(Color::rgba(0.1, 0.2, 0.3, 0.4), 5.0);
        let inst = SpriteInstance::new(&Marker::new(to_point(p), style), &IconAtlas::new(1024));
        assert_eq!((inst.color, inst.radius, inst.icon, inst.flags), (style.color.to_array(), 5.0, [0; 4], 0));
        assert_eq!(inst.secondary, [1.0; 4], "white by default");
        let c = inst.pos;
        assert!((DVec3::new(c[0] as f64, c[1] as f64, c[2] as f64) - p).length() < 1e-6);
        assert_eq!(std::mem::size_of::<SpriteInstance>(), 72);
    }

    //the rotation and the size mode ride in the flags, with their angle, radius and bounds beside them
    #[test]
    fn an_instance_carries_the_rotation_and_the_size_mode() {
        let style = MarkerStyle::disk(Color::WHITE, 0.0)
            .with_size(MarkerSize::Surface {
                radius_rad: 0.02,
                min_px: 3.0,
                max_px: 20.0,
            })
            .with_secondary(Color::rgba(0.5, 0.5, 0.5, 0.5));
        let marker = |rotation| Marker {
            rotation,
            ..Marker::new(to_point(DVec3::X), style)
        };
        let atlas = IconAtlas::new(1024);
        let inst = SpriteInstance::new(&marker(Rotation::Bearing(1.5)), &atlas);
        assert_eq!((inst.flags, inst.angle), (ROTATION_BEARING | SIZE_SURFACE, 1.5));
        assert_eq!((inst.radius, inst.clamp_px, inst.secondary), (0.02, [3.0, 20.0], [0.5; 4]));
        assert_eq!(
            SpriteInstance::new(&marker(Rotation::Screen(-0.5)), &atlas).flags,
            ROTATION_SCREEN | SIZE_SURFACE
        );
        assert_eq!(SpriteInstance::new(&marker(Rotation::ScreenUp), &atlas).flags, SIZE_SURFACE);
    }

    //a decal carries its radius in radians and its least size, its angle a bearing whatever its rotation (screen up reading as north up), and draws in runs apart from the flat sprites around it, as each z does
    #[test]
    fn a_decal_instance_reads_its_rotation_as_a_bearing() {
        let style = MarkerStyle::disk(Color::WHITE, 0.0).with_size(MarkerSize::Decal {
            radius_rad: 0.05,
            min_px: 2.0,
        });
        let atlas = IconAtlas::new(1024);
        let decal = |rotation| {
            SpriteInstance::new(
                &Marker {
                    rotation,
                    ..Marker::new(to_point(DVec3::X), style)
                },
                &atlas,
            )
        };
        let inst = decal(Rotation::Screen(0.7));
        assert_eq!((inst.flags, inst.angle, inst.radius, inst.clamp_px[0]), (SIZE_DECAL, 0.7, 0.05, 2.0));
        assert_eq!((decal(Rotation::ScreenUp).angle, decal(Rotation::Bearing(-1.0)).angle), (0.0, -1.0));
        let flat = SpriteInstance::disk(DVec3::X, Color::WHITE, 4.0);
        let runs = sprite_runs(&[flat, flat, inst, inst, flat, flat], &[0, 0, 0, 0, 0, 1]);
        let run = |instances, decal, z| SpriteRun { instances, decal, z };
        assert_eq!(
            runs,
            vec![run(0..2, false, 0), run(2..4, true, 0), run(4..5, false, 0), run(5..6, false, 1)],
            "a run per kind and z"
        );
        assert!(sprite_runs(&[], &[]).is_empty());
    }

    //the shader's copies of the flags and the grid match the Rust ones
    #[test]
    fn the_shader_mirrors_the_constants() {
        let src = include_str!("sprites.wgsl");
        for line in [
            format!("const ROTATION_BEARING: u32 = {ROTATION_BEARING}u;"),
            format!("const ROTATION_SCREEN: u32 = {ROTATION_SCREEN}u;"),
            format!("const SIZE_SURFACE: u32 = {SIZE_SURFACE}u;"),
            format!("const SIZE_DECAL: u32 = {SIZE_DECAL}u;"),
            format!("const HIDDEN: u32 = {HIDDEN}u;"),
            format!("const DECAL_CELLS: u32 = {DECAL_CELLS}u;"),
        ] {
            assert!(src.contains(&line), "sprites.wgsl lacks `{line}`");
        }
    }

    //an icon's sprite carries its atlas rect, and falls back to a disk once the icon is gone
    #[test]
    fn an_icon_instance_names_its_atlas_rect() {
        let mut atlas = IconAtlas::new(1024);
        let id = atlas
            .add(
                DecodedImage {
                    width: 6,
                    height: 3,
                    rgba: vec![0; 72],
                },
                None,
            )
            .unwrap();
        let marker = Marker::new(to_point(DVec3::X), MarkerStyle::icon(id, Color::WHITE, 8.0));
        let r = atlas.rect(id).unwrap();
        assert_eq!(SpriteInstance::new(&marker, &atlas).icon, [r.x as u16, r.y as u16, 6, 3]);
        atlas.remove(id);
        assert_eq!(SpriteInstance::new(&marker, &atlas).icon, [0; 4]);
    }
}
