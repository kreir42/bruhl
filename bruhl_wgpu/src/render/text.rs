use crate::render::{
    atlas::{atlas_texture, padded, write_slot},
    buffer::GrowableBuffer,
    flat::View,
    fonts::{GlyphAtlas, GlyphQuad},
};
use bytemuck::{Pod, Zeroable};
use std::ops::Range;

//the shared projection math and the sprite screen math prepended to this pass's own source
pub(crate) const SHADER_SOURCE: &str = concat!(
    include_str!("projection.wgsl"),
    "\n",
    include_str!("sprite_screen.wgsl"),
    "\n",
    include_str!("color.wgsl"),
    "\n",
    include_str!("text.wgsl")
);

//GlyphInstance::flags, mirrored in text.wgsl
pub(crate) const SIZE_FIT: u32 = 1;
pub(crate) const HIDDEN: u32 = 2;
pub(crate) const WARPED: u32 = 8; //the glyph is painted on the map: its quad laid out in the tangent plane at its anchor (x along its tangent) at size radians per em, shifted by its offset in em, cut into GLYPH_CELLS × GLYPH_CELLS cells and projected vertex by vertex
pub(crate) const GLYPH_CELLS: u32 = 4; //mirrored in text.wgsl
pub(crate) const TURNED: u32 = 4; //the glyph is centered on its anchor (shifted along and across itself by the offset) and turned to the screen direction of its tangent there, as the placement lays a curved or path label's glyphs along their line

//one glyph of one label, expanded to a quad around the label's projected anchor in the vertex shader: screen-aligned, or under TURNED turned to its tangent's direction on screen, or under WARPED painted on the map around its anchor. the instance is view-independent like a sprite's, so a label culled or shown rewrites only its own glyphs' flags
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Pod, Zeroable)]
pub(crate) struct GlyphInstance {
    pub anchor: [f32; 3],
    pub size: f32, //em: logical pixels, or under SIZE_FIT radians of surface, scaled at the anchor's smaller local scale, or under WARPED radians of surface
    pub min: [f32; 2], //the quad's lower-left corner, em, from the text box's center, y up
    pub extent: [f32; 2], //the quad's size, em
    pub offset: [f32; 2], //the label's shift off its anchor, logical pixels, y up; under WARPED em, along and across the tangent
    pub clamp_px: [f32; 2], //under SIZE_FIT, the em size's bounds in logical pixels
    pub color: [f32; 4],
    pub halo: [f32; 4],
    pub atlas: [u16; 4], //the glyph's field in the atlas, texels (x, y, w, h)
    pub halo_px: f32,    //logical pixels, or under WARPED em
    pub flags: u32,
    pub tangent: [f32; 3], //under TURNED, the unit tangent the glyph faces along; under WARPED, its plane's x axis
}

impl GlyphInstance {
    pub(crate) fn glyph(mut self, quad: &GlyphQuad) -> Self {
        let r = quad.rect;
        self.min = quad.min.into();
        self.extent = quad.size.into();
        self.atlas = [r.x, r.y, r.w, r.h].map(|v| v as u16);
        self
    }
}

//shared GPU program for the text pass: the pipelines (halos first, then fills, sharing the sprite pass's camera uniform in group 0) and the glyph atlas texture + sampler (group 1). glyphs blend premultiplied, like sprites
pub(crate) struct TextProgram {
    halo_pipeline: wgpu::RenderPipeline,
    pipeline: wgpu::RenderPipeline,
    atlas_layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    texture: GlyphTexture,
}

//the GPU copy of the glyph atlas and its bind group. a repack makes a new one rather than rewriting it: a view prepared before the repack this frame has its text laid out on the old one, whose bind group it holds (atlas_group) and still draws with
struct GlyphTexture {
    texture: wgpu::Texture,
    bind_group: wgpu::BindGroup,
    layout: u64, //the atlas layout the texture holds
}

impl TextProgram {
    pub(crate) fn new(device: &wgpu::Device, target_format: wgpu::TextureFormat, camera_layout: &wgpu::BindGroupLayout, atlas: &GlyphAtlas) -> Self {
        let atlas_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("text.atlas_bgl"),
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
            ],
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("text.sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("text.shader"),
            source: wgpu::ShaderSource::Wgsl(SHADER_SOURCE.into()),
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("text.pl"),
            bind_group_layouts: &[Some(camera_layout), Some(&atlas_layout)],
            immediate_size: 0,
        });
        let make_pipeline = |label, halo_pass: bool| {
            let constants: &[(&str, f64)] = match (target_format.is_srgb(), halo_pass) {
                (true, true) => &[("SRGB_TARGET", 1.0), ("HALO_PASS", 1.0)],
                (false, true) => &[("HALO_PASS", 1.0)],
                (true, false) => &[("SRGB_TARGET", 1.0)],
                (false, false) => &[],
            };
            let options = wgpu::PipelineCompilationOptions {
                constants,
                ..Default::default()
            };
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_main"),
                    compilation_options: options.clone(),
                    buffers: &[wgpu::VertexBufferLayout {
                        array_stride: std::mem::size_of::<GlyphInstance>() as u64,
                        step_mode: wgpu::VertexStepMode::Instance,
                        attributes: &wgpu::vertex_attr_array![
                            0 => Float32x4, 1 => Float32x4, 2 => Float32x4, 3 => Float32x4, 4 => Float32x4, 5 => Uint16x4, 6 => Float32, 7 => Uint32,
                            8 => Float32x3
                        ],
                    }],
                },
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    ..Default::default()
                },
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fs_main"),
                    compilation_options: options,
                    targets: &[Some(wgpu::ColorTargetState {
                        format: target_format,
                        blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                multiview_mask: None,
                cache: None,
            })
        };
        let halo_pipeline = make_pipeline("text.halo_pipeline", true);
        let pipeline = make_pipeline("text.pipeline", false);
        let texture = GlyphTexture::new(device, &atlas_layout, &sampler, atlas);
        Self {
            halo_pipeline,
            pipeline,
            atlas_layout,
            sampler,
            texture,
        }
    }

    //bring the texture up to the atlas: upload the glyphs placed since, or after a repack every glyph, into a new texture. called by Bruhl::prepare and by each view after it lays out text, so a glyph laid out mid-frame draws that frame
    pub(crate) fn sync_atlas(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, atlas: &mut GlyphAtlas) {
        let t = &mut self.texture;
        if t.layout != atlas.layout() {
            *t = GlyphTexture::new(device, &self.atlas_layout, &self.sampler, atlas);
            for (rect, field) in atlas.fields() {
                write_slot(queue, &t.texture, rect, &padded(field, rect.w, rect.h, 1), 1);
            }
        } else {
            for &key in &atlas.pending {
                if let Some((rect, field)) = atlas.field(key) {
                    write_slot(queue, &t.texture, rect, &padded(field, rect.w, rect.h, 1), 1);
                }
            }
        }
        atlas.pending.clear();
    }

    //the atlas texture as last synced, for a view to draw the text it laid out on it with, whatever repacks follow
    pub(crate) fn atlas_group(&self) -> wgpu::BindGroup {
        self.texture.bind_group.clone()
    }

    //draw the glyph instances in range from buffer under the camera bind group of a view's sprite layer and the atlas_group they were laid out on, all warped or all flat: a flat glyph is one quad, a warped one its grid of cells. the flat view draws every instance twice, the copy one period over
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn draw(
        &self,
        render_pass: &mut wgpu::RenderPass<'static>,
        camera: &wgpu::BindGroup,
        atlas: &wgpu::BindGroup,
        view: View,
        buffer: &GrowableBuffer,
        range: Range<u32>,
        warped: bool,
    ) {
        if range.is_empty() {
            return;
        }
        let per_copy = if warped { GLYPH_CELLS * GLYPH_CELLS * 6 } else { 6 };
        let copies = if view.repeats() { 2 } else { 1 };
        render_pass.set_bind_group(0, camera, &[]);
        render_pass.set_bind_group(1, atlas, &[]);
        render_pass.set_vertex_buffer(0, buffer.buffer().slice(..));
        for pipeline in [&self.halo_pipeline, &self.pipeline] {
            render_pass.set_pipeline(pipeline);
            render_pass.draw(0..per_copy * copies, range.clone());
        }
    }
}

impl GlyphTexture {
    //a zeroed texture for the atlas as laid out now, which reads as far outside every outline, so a glyph not uploaded yet draws nothing
    fn new(device: &wgpu::Device, layout: &wgpu::BindGroupLayout, sampler: &wgpu::Sampler, atlas: &GlyphAtlas) -> Self {
        let texture = atlas_texture(device, "text.glyphs", wgpu::TextureFormat::R8Unorm, atlas.side());
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("text.bind_group"),
            layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(sampler),
                },
            ],
        });
        Self {
            texture,
            bind_group,
            layout: atlas.layout(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::render::fonts::{SDF_EM, SDF_SPREAD};

    #[test]
    fn a_glyph_instance_is_108_bytes() {
        assert_eq!(std::mem::size_of::<GlyphInstance>(), 108);
    }

    //the shader's copies of the flags and the field's constants match the Rust ones
    #[test]
    fn the_shader_mirrors_the_constants() {
        let src = include_str!("text.wgsl");
        for line in [
            format!("const SIZE_FIT: u32 = {SIZE_FIT}u;"),
            format!("const HIDDEN: u32 = {HIDDEN}u;"),
            format!("const TURNED: u32 = {TURNED}u;"),
            format!("const WARPED: u32 = {WARPED}u;"),
            format!("const GLYPH_CELLS: u32 = {GLYPH_CELLS}u;"),
            format!("const SDF_EM: f32 = {SDF_EM:.1};"),
            format!("const SDF_SPREAD: f32 = {SDF_SPREAD:.1};"),
        ] {
            assert!(src.contains(&line), "text.wgsl lacks `{line}`");
        }
    }
}
