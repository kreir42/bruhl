use crate::render::background::{DecodedImage, image_format};
use slotmap::{SlotMap, new_key_type};

const INITIAL_SIDE: u32 = 256; //the atlas starts this many texels square and doubles its side when an icon does not fit
const PAD: u32 = 1; //texels around each icon, copied from its edge, so bilinear filtering at the icon's border never reads a neighbour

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

//an icon's texels in the atlas, padding excluded
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct AtlasRect {
    pub x: u32,
    pub y: u32,
    pub w: u32,
    pub h: u32,
}

//a shelf packer: rows of slots, each row as tall as the first slot placed in it, filled left to right. a freed slot is reclaimed only when the atlas repacks
struct ShelfPacker {
    side: u32,
    shelves: Vec<Shelf>,
}

struct Shelf {
    y: u32,
    height: u32,
    x: u32, //where the next slot starts
}

impl ShelfPacker {
    fn new(side: u32) -> Self {
        Self { side, shelves: Vec::new() }
    }

    //the top-left corner of a free w × h slot, if one is left. the shelf that wastes the least height takes it, unless it would waste more than the slot's own height and a new shelf still fits below
    fn insert(&mut self, w: u32, h: u32) -> Option<(u32, u32)> {
        if w > self.side {
            return None;
        }
        let best = self
            .shelves
            .iter()
            .enumerate()
            .filter(|(_, s)| s.height >= h && s.x + w <= self.side)
            .min_by_key(|(_, s)| s.height - h)
            .map(|(i, _)| i);
        let top = self.shelves.last().map_or(0, |s| s.y + s.height);
        let room_below = top + h <= self.side;
        if let Some(i) = best
            && (self.shelves[i].height - h <= h || !room_below)
        {
            let shelf = &mut self.shelves[i];
            let at = (shelf.x, shelf.y);
            shelf.x += w;
            Some(at)
        } else if room_below {
            self.shelves.push(Shelf { y: top, height: h, x: w });
            Some((0, top))
        } else {
            None
        }
    }

    //an icon's content rect in a free padded slot
    fn place(&mut self, w: u32, h: u32) -> Option<AtlasRect> {
        let (x, y) = self.insert(w + 2 * PAD, h + 2 * PAD)?;
        Some(AtlasRect {
            x: x + PAD,
            y: y + PAD,
            w,
            h,
        })
    }
}

struct Icon {
    image: DecodedImage, //kept to re-upload on a repack
    mask: Vec<u8>, //one recolour weight per texel, row-major like the image; empty for an icon without a mask, whose slot in the mask texture is zeroed
    rect: AtlasRect,
}

//the CPU side of a Bruhl's icon atlas: every icon's pixels, its recolour mask and its place in the textures (the colour atlas and the mask atlas share every rect). an icon placed in free space just queues its upload; one that does not fit repacks every live icon into the smallest square that holds them all (reclaiming removed icons' space), which moves icons and so re-uploads the whole texture. layout() stamps every change that moves or drops an icon, so the views rebuild the sprite instances that name icons by their rects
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
        let mut sizes: Vec<(Option<IconId>, u32, u32)> = self.icons.iter().map(|(id, i)| (Some(id), i.image.width, i.image.height)).collect();
        sizes.push((None, image.width, image.height));
        sizes.sort_by_key(|&(_, w, h)| std::cmp::Reverse((h, w))); //tallest first, so each shelf is filled by icons of about its height
        let mut side = self.packer.side;
        let (packer, rects) = loop {
            let mut packer = ShelfPacker::new(side);
            let rects: Option<Vec<_>> = sizes.iter().map(|&(id, w, h)| packer.place(w, h).map(|r| (id, r))).collect();
            if let Some(rects) = rects {
                break (packer, rects);
            }
            if side >= self.max_side {
                return Err(AtlasFull);
            }
            side = (side * 2).min(self.max_side);
        };
        self.packer = packer;
        let mut new_rect = None;
        for (id, rect) in rects {
            match id {
                Some(id) => self.icons[id].rect = rect,
                None => new_rect = Some(rect),
            }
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
        self.packer.side
    }

    pub(crate) fn layout(&self) -> u64 {
        self.layout
    }
}

//a mask image's recolour weight per texel: its red channel times its alpha, so a grey-scale mask and a white-on-transparent one both work
fn mask_weights(mask: &DecodedImage) -> Vec<u8> {
    mask.rgba
        .chunks_exact(4)
        .map(|t| ((t[0] as u32 * t[3] as u32 + 127) / 255) as u8)
        .collect()
}

//the GPU side of the atlas, on the sprite program: the colour texture every sprite samples its icon from (premultiplied, so linear filtering never bleeds a transparent texel's colour into an edge), the R8 mask texture at the same rects, and the group-1 bind group that binds both. a repack that grows the atlas recreates all three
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
    let texture = |label, format| {
        device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width: side,
                height: side,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        })
    };
    let (color, mask) = (texture("icons.atlas", format), texture("icons.mask", wgpu::TextureFormat::R8Unorm));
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

//write a padded slot's texels (bpp bytes each) around rect
fn write_slot(queue: &wgpu::Queue, texture: &wgpu::Texture, rect: AtlasRect, texels: &[u8], bpp: u32) {
    let (w, h) = (rect.w + 2 * PAD, rect.h + 2 * PAD);
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture,
            mip_level: 0,
            origin: wgpu::Origin3d {
                x: rect.x - PAD,
                y: rect.y - PAD,
                z: 0,
            },
            aspect: wgpu::TextureAspect::All,
        },
        texels,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(bpp * w),
            rows_per_image: Some(h),
        },
        wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
    );
}

//a width × height image of bpp-byte texels with PAD texels around it, each a copy of the nearest edge texel
fn padded(texels: &[u8], width: u32, height: u32, bpp: usize) -> Vec<u8> {
    let (w, h) = (width + 2 * PAD, height + 2 * PAD);
    let mut out = Vec::with_capacity(bpp * (w * h) as usize);
    for y in 0..h {
        let sy = y.saturating_sub(PAD).min(height - 1);
        for x in 0..w {
            let sx = x.saturating_sub(PAD).min(width - 1);
            let i = bpp * (sy * width + sx) as usize;
            out.extend_from_slice(&texels[i..i + bpp]);
        }
    }
    out
}

//straight-alpha RGBA8 texels to premultiplied ones. an sRGB texture is premultiplied in linear light and re-encoded, since its sampler decodes before it filters and so blends in linear light
fn premultiply(rgba: &mut [u8], srgb: bool) {
    for t in rgba.chunks_exact_mut(4) {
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

    fn padded_overlap(a: &AtlasRect, b: &AtlasRect) -> bool {
        let span = |r: &AtlasRect| (r.x - PAD, r.y - PAD, r.x + r.w + PAD, r.y + r.h + PAD);
        let (a, b) = (span(a), span(b));
        a.0 < b.2 && b.0 < a.2 && a.1 < b.3 && b.1 < a.3
    }

    fn assert_disjoint_and_inside(atlas: &IconAtlas) {
        let rects: Vec<AtlasRect> = atlas.icons.values().map(|i| i.rect).collect();
        for (i, a) in rects.iter().enumerate() {
            assert!(
                a.x >= PAD && a.y >= PAD && a.x + a.w + PAD <= atlas.side() && a.y + a.h + PAD <= atlas.side(),
                "{a:?}"
            );
            for b in &rects[..i] {
                assert!(!padded_overlap(a, b), "{a:?} overlaps {b:?}");
            }
        }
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

    //a removed icon's space comes back at the next repack, at the same size; a removal moves the layout, so markers drawing it fall back to discs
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
    fn padding_copies_the_edge_texels() {
        let img = DecodedImage {
            width: 2,
            height: 1,
            rgba: vec![1, 2, 3, 4, 5, 6, 7, 8],
        };
        let out = padded(&img.rgba, img.width, img.height, 4);
        assert_eq!(out.len(), 4 * 4 * 3);
        let row: Vec<u8> = vec![1, 2, 3, 4, 1, 2, 3, 4, 5, 6, 7, 8, 5, 6, 7, 8];
        assert_eq!(
            out,
            [row.clone(), row.clone(), row].concat(),
            "every row repeats the image's one row, edges doubled"
        );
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

    //premultiplying scales colour by alpha, in linear light for an sRGB texture, and leaves opaque and fully transparent texels exact
    #[test]
    fn premultiplying_scales_colour_by_alpha() {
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
