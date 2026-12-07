use crate::render::{
    atlas::{AtlasRect, PAD, ShelfPacker, atlas_texture, padded, repack, write_slot},
    background::{DecodedImage, image_format},
};
use slotmap::{SlotMap, new_key_type};

const INITIAL_SIDE: u32 = 256; //the atlas starts this many texels square and doubles its side when an icon does not fit
new_key_type! {
    //an icon's handle in a Bruhl's atlas. generational, so the id of a removed icon never names a later one
    pub struct IconId;
}

//add_icon's refusal: the icon does not fit even in an atlas of the device's largest texture size
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AtlasFull;

impl std::fmt::Display for AtlasFull {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("the icon does not fit in the atlas at the device's largest texture size")
    }
}

impl std::error::Error for AtlasFull {}

struct Icon {
    image: DecodedImage, //kept to re-upload on a repack
    mask: Vec<u8>, //one recolor weight per texel, row-major like the image; empty for an icon without a mask, whose slot in the mask texture is zeroed
    rect: AtlasRect,
}

//the CPU side of a Bruhl's icon atlas: every icon's pixels, its recolor mask and its place in the textures (the color atlas and the mask atlas share every rect). an icon placed in free space just queues its upload; one that does not fit repacks every live icon into the smallest square that holds them all (reclaiming removed icons' space), which moves icons and so re-uploads the whole texture. layout() stamps every change that moves or drops an icon, so the views rebuild the sprite instances that name icons by their rects
pub(crate) struct IconAtlas {
    icons: SlotMap<IconId, Icon>,
    packer: ShelfPacker,
    max_side: u32,
    layout: u64,          //bumped when an existing icon moves (a repack) or goes (a removal)
    epoch: u64,           //bumped on a repack: the texture must be rebuilt whole
    pending: Vec<IconId>, //placed in free space since the last upload
}

impl IconAtlas {
    pub(crate) fn new(max_side: u32) -> Self {
        let side = INITIAL_SIDE.min(max_side);
        Self {
            icons: SlotMap::with_key(),
            packer: ShelfPacker::new(side),
            max_side,
            layout: 0,
            epoch: 0,
            pending: Vec::new(),
        }
    }

    pub(crate) fn add(&mut self, image: DecodedImage, mask: Option<DecodedImage>) -> Result<IconId, AtlasFull> {
        assert!(image.width > 0 && image.height > 0, "Bruhl::add_icon: an empty image");
        assert_eq!(
            image.rgba.len(),
            4 * image.width as usize * image.height as usize,
            "Bruhl::add_icon: the pixels are not width × height RGBA8"
        );
        let mask = mask.map_or_else(Vec::new, |mask| {
            assert!(
                (mask.width, mask.height) == (image.width, image.height),
                "Bruhl::add_icon: the mask is not the icon's size"
            );
            assert_eq!(
                mask.rgba.len(),
                image.rgba.len(),
                "Bruhl::add_icon: the mask's pixels are not width × height RGBA8"
            );
            mask_weights(&mask)
        });
        if let Some(rect) = self.packer.place(image.width, image.height) {
            let id = self.icons.insert(Icon { image, mask, rect });
            self.pending.push(id);
            return Ok(id);
        }
        let ids: Vec<IconId> = self.icons.keys().collect();
        let mut sizes: Vec<(u32, u32)> = ids.iter().map(|&id| (self.icons[id].image.width, self.icons[id].image.height)).collect();
        sizes.push((image.width, image.height));
        let (packer, mut rects) = repack(&sizes, self.packer.side(), self.max_side).ok_or(AtlasFull)?;
        self.packer = packer;
        let new_rect = rects.pop();
        for (id, rect) in ids.into_iter().zip(rects) {
            self.icons[id].rect = rect;
        }
        let id = self.icons.insert(Icon {
            image,
            mask,
            rect: new_rect.expect("the new icon was packed"),
        });
        self.layout += 1;
        self.epoch += 1;
        self.pending.clear();
        Ok(id)
    }

    pub(crate) fn remove(&mut self, id: IconId) -> bool {
        let removed = self.icons.remove(id).is_some();
        if removed {
            self.layout += 1;
        }
        removed
    }

    pub(crate) fn rect(&self, id: IconId) -> Option<AtlasRect> {
        self.icons.get(id).map(|i| i.rect)
    }

    pub(crate) fn side(&self) -> u32 {
        self.packer.side()
    }

    pub(crate) fn layout(&self) -> u64 {
        self.layout
    }
}

//a mask image's recolor weight per texel: its red channel times its alpha, so a gray-scale mask and a white-on-transparent one both work
fn mask_weights(mask: &DecodedImage) -> Vec<u8> {
    mask.rgba
        .as_chunks::<4>()
        .0
        .iter()
        .map(|t| ((t[0] as u32 * t[3] as u32 + 127) / 255) as u8)
        .collect()
}

//the GPU side of the atlas, on the sprite program: the color texture every sprite samples its icon from (premultiplied, so linear filtering never bleeds a transparent texel's color into an edge), the R8 mask texture at the same rects, and the group-1 bind group that binds both. a repack that grows the atlas recreates all three
pub(crate) struct AtlasTexture {
    texture: wgpu::Texture,
    mask: wgpu::Texture,
    pub(crate) bind_group: wgpu::BindGroup,
    format: wgpu::TextureFormat,
    epoch: u64, //the atlas epoch the texture holds
}

impl AtlasTexture {
    pub(crate) fn new(device: &wgpu::Device, layout: &wgpu::BindGroupLayout, sampler: &wgpu::Sampler, target_format: wgpu::TextureFormat) -> Self {
        let format = image_format(target_format);
        let (texture, mask, bind_group) = create(
            device,
            layout,
            sampler,
            format,
            INITIAL_SIDE.min(device.limits().max_texture_dimension_2d),
        );
        Self {
            texture,
            mask,
            bind_group,
            format,
            epoch: 0,
        }
    }

    //bring the texture up to the atlas: upload the icons placed since, or after a repack recreate it at the atlas's size if that changed, and upload every icon
    pub(crate) fn sync(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        layout: &wgpu::BindGroupLayout,
        sampler: &wgpu::Sampler,
        atlas: &mut IconAtlas,
    ) {
        if self.epoch != atlas.epoch {
            if self.texture.width() != atlas.side() {
                (self.texture, self.mask, self.bind_group) = create(device, layout, sampler, self.format, atlas.side());
            }
            for icon in atlas.icons.values() {
                self.upload(queue, icon);
            }
            self.epoch = atlas.epoch;
        } else {
            for id in &atlas.pending {
                if let Some(icon) = atlas.icons.get(*id) {
                    self.upload(queue, icon);
                }
            }
        }
        atlas.pending.clear();
    }

    //write an icon, its mask and their padding into its slot in both textures
    fn upload(&self, queue: &wgpu::Queue, icon: &Icon) {
        let (w, h) = (icon.image.width, icon.image.height);
        let mut rgba = padded(&icon.image.rgba, w, h, 4);
        premultiply(&mut rgba, self.format.is_srgb());
        write_slot(queue, &self.texture, icon.rect, &rgba, 4);
        let mask = if icon.mask.is_empty() {
            vec![0; ((w + 2 * PAD) * (h + 2 * PAD)) as usize]
        } else {
            padded(&icon.mask, w, h, 1)
        };
        write_slot(queue, &self.mask, icon.rect, &mask, 1);
    }
}

fn create(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    sampler: &wgpu::Sampler,
    format: wgpu::TextureFormat,
    side: u32,
) -> (wgpu::Texture, wgpu::Texture, wgpu::BindGroup) {
    let (color, mask) = (
        atlas_texture(device, "icons.atlas", format, side),
        atlas_texture(device, "icons.mask", wgpu::TextureFormat::R8Unorm, side),
    );
    let color_view = color.create_view(&wgpu::TextureViewDescriptor::default());
    let mask_view = mask.create_view(&wgpu::TextureViewDescriptor::default());
    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("icons.bind_group"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&color_view),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::Sampler(sampler),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::TextureView(&mask_view),
            },
        ],
    });
    (color, mask, bind_group)
}

//straight-alpha RGBA8 texels to premultiplied ones. an sRGB texture is premultiplied in linear light and re-encoded, since its sampler decodes before it filters and so blends in linear light
fn premultiply(rgba: &mut [u8], srgb: bool) {
    for t in rgba.as_chunks_mut::<4>().0 {
        let a = t[3];
        if a == 255 {
            continue;
        }
        let alpha = a as f32 / 255.0;
        for c in &mut t[..3] {
            *c = if srgb {
                (srgb_encode(srgb_decode(*c as f32 / 255.0) * alpha) * 255.0).round() as u8
            } else {
                ((*c as u32 * a as u32 + 127) / 255) as u8
            };
        }
    }
}

fn srgb_decode(c: f32) -> f32 {
    if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
}

fn srgb_encode(c: f32) -> f32 {
    if c <= 0.0031308 { c * 12.92 } else { 1.055 * c.powf(1.0 / 2.4) - 0.055 }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn image(w: u32, h: u32) -> DecodedImage {
        DecodedImage {
            width: w,
            height: h,
            rgba: vec![255; 4 * (w * h) as usize],
        }
    }

    impl IconAtlas {
        //add an icon without a mask
        fn add_bare(&mut self, image: DecodedImage) -> Result<IconId, AtlasFull> {
            self.add(image, None)
        }
    }

    fn assert_disjoint_and_inside(atlas: &IconAtlas) {
        let rects: Vec<AtlasRect> = atlas.icons.values().map(|i| i.rect).collect();
        crate::render::atlas::tests::assert_disjoint_and_inside(&rects, atlas.side());
    }

    #[test]
    fn icons_pack_without_overlap_and_queue_their_upload() {
        let mut atlas = IconAtlas::new(4096);
        let ids: Vec<_> = (0..40).map(|i| atlas.add_bare(image(10 + i % 7 * 3, 8 + i % 5 * 4)).unwrap()).collect();
        assert_disjoint_and_inside(&atlas);
        assert_eq!(atlas.side(), INITIAL_SIDE, "they fit without growing");
        assert_eq!((atlas.layout(), atlas.epoch), (0, 0), "nothing moved");
        assert_eq!(atlas.pending, ids);
        assert_eq!(atlas.rect(ids[3]).map(|r| (r.w, r.h)), Some((19, 20)));
    }

    //an icon that does not fit repacks everything into a grown atlas, which moves icons, so the layout and the epoch both change
    #[test]
    fn a_full_atlas_grows_and_repacks() {
        let mut atlas = IconAtlas::new(4096);
        let first = atlas.add_bare(image(100, 100)).unwrap();
        for _ in 0..3 {
            atlas.add_bare(image(100, 100)).unwrap();
        }
        assert_eq!(atlas.side(), INITIAL_SIDE);
        let big = atlas.add_bare(image(300, 20)).unwrap();
        assert_eq!(atlas.side(), 512);
        assert_eq!((atlas.layout(), atlas.epoch), (1, 1));
        assert!(atlas.pending.is_empty(), "a repack uploads the whole texture instead");
        assert!(atlas.rect(first).is_some() && atlas.rect(big).is_some());
        assert_disjoint_and_inside(&atlas);
    }

    //a removed icon's space comes back at the next repack, at the same size; a removal moves the layout, so markers drawing it fall back to disks
    #[test]
    fn removals_free_their_space_at_the_next_repack() {
        let mut atlas = IconAtlas::new(4096);
        let ids: Vec<_> = (0..4).map(|_| atlas.add_bare(image(100, 100)).unwrap()).collect();
        assert!(atlas.remove(ids[0]) && !atlas.remove(ids[0]));
        assert_eq!(atlas.rect(ids[0]), None);
        assert_eq!(atlas.layout(), 1);
        atlas.add_bare(image(100, 100)).unwrap();
        assert_eq!(atlas.side(), INITIAL_SIDE, "the repack reused the freed space");
        assert_eq!(atlas.epoch, 1);
        assert_disjoint_and_inside(&atlas);
    }

    #[test]
    fn an_icon_past_the_largest_texture_is_refused_and_changes_nothing() {
        let mut atlas = IconAtlas::new(512);
        let kept = atlas.add_bare(image(200, 200)).unwrap();
        let rect = atlas.rect(kept);
        assert_eq!(atlas.add_bare(image(600, 10)), Err(AtlasFull));
        assert_eq!((atlas.side(), atlas.layout(), atlas.epoch, atlas.rect(kept)), (INITIAL_SIDE, 0, 0, rect));
        assert_eq!(atlas.icons.len(), 1);
    }

    #[test]
    fn a_mask_weighs_red_by_alpha_and_pads_like_the_image() {
        let mask = DecodedImage {
            width: 2,
            height: 1,
            rgba: vec![255, 0, 0, 255, 255, 255, 255, 128],
        };
        let weights = mask_weights(&mask);
        assert_eq!(weights, vec![255, 128]);
        assert_eq!(padded(&weights, 2, 1, 1), [255, 255, 128, 128].repeat(3));
        let mut atlas = IconAtlas::new(1024);
        let id = atlas.add(image(2, 1), Some(mask)).unwrap();
        assert_eq!(atlas.icons[id].mask, weights);
        let bare = atlas.add_bare(image(2, 1)).unwrap();
        assert!(atlas.icons[bare].mask.is_empty(), "no mask: its slot uploads zeros");
    }

    #[test]
    #[should_panic(expected = "the mask is not the icon's size")]
    fn a_mask_of_another_size_is_refused() {
        IconAtlas::new(1024).add(image(4, 4), Some(image(4, 2))).ok();
    }

    //premultiplying scales color by alpha, in linear light for an sRGB texture, and leaves opaque and fully transparent texels exact
    #[test]
    fn premultiplying_scales_color_by_alpha() {
        let texels = [200, 100, 0, 255, 255, 255, 255, 0, 255, 128, 0, 128];
        let mut unorm = texels;
        premultiply(&mut unorm, false);
        assert_eq!(unorm, [200, 100, 0, 255, 0, 0, 0, 0, 128, 64, 0, 128]);
        let mut srgb = texels;
        premultiply(&mut srgb, true);
        assert_eq!(&srgb[..8], &[200, 100, 0, 255, 0, 0, 0, 0]);
        let linear = |c: u8| srgb_decode(c as f32 / 255.0);
        let alpha = 128.0 / 255.0;
        assert!(
            (linear(srgb[8]) - alpha).abs() < 3e-3,
            "white at half alpha is half of linear white: {}",
            srgb[8]
        );
        assert!((linear(srgb[9]) - alpha * linear(128)).abs() < 3e-3);
        assert!(srgb[8] > 128, "not half of the encoded value");
        for v in 0..=255u8 {
            assert_eq!(
                (srgb_encode(srgb_decode(v as f32 / 255.0)) * 255.0).round() as u8,
                v,
                "the sRGB curve round-trips"
            );
        }
    }
}
