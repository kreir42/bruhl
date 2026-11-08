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
    rect: AtlasRect,
}

//the CPU side of a Bruhl's icon atlas: every icon's pixels and its place in the texture. an icon placed in free space just queues its upload; one that does not fit repacks every live icon into the smallest square that holds them all (reclaiming removed icons' space), which moves icons and so re-uploads the whole texture. layout() stamps every change that moves or drops an icon, so the views rebuild the sprite instances that name icons by their rects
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

    pub(crate) fn add(&mut self, image: DecodedImage) -> Result<IconId, AtlasFull> {
        assert!(image.width > 0 && image.height > 0, "Bruhl::add_icon: an empty image");
        assert_eq!(
            image.rgba.len(),
            4 * image.width as usize * image.height as usize,
            "Bruhl::add_icon: the pixels are not width × height RGBA8"
        );
        if let Some(rect) = self.packer.place(image.width, image.height) {
            let id = self.icons.insert(Icon { image, rect });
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

//the GPU side of the atlas, on the sprite program: the texture every sprite samples its icon from, with the group-1 bind group that binds it. a repack that grows the atlas recreates both
pub(crate) struct AtlasTexture {
    texture: wgpu::Texture,
    pub(crate) bind_group: wgpu::BindGroup,
    format: wgpu::TextureFormat,
    epoch: u64, //the atlas epoch the texture holds
}

impl AtlasTexture {
    pub(crate) fn new(device: &wgpu::Device, layout: &wgpu::BindGroupLayout, sampler: &wgpu::Sampler, target_format: wgpu::TextureFormat) -> Self {
        let format = image_format(target_format);
        let (texture, bind_group) = create(
            device,
            layout,
            sampler,
            format,
            INITIAL_SIDE.min(device.limits().max_texture_dimension_2d),
        );
        Self {
            texture,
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
                (self.texture, self.bind_group) = create(device, layout, sampler, self.format, atlas.side());
            }
            for icon in atlas.icons.values() {
                upload(queue, &self.texture, icon);
            }
            self.epoch = atlas.epoch;
        } else {
            for id in &atlas.pending {
                if let Some(icon) = atlas.icons.get(*id) {
                    upload(queue, &self.texture, icon);
                }
            }
        }
        atlas.pending.clear();
    }
}

fn create(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    sampler: &wgpu::Sampler,
    format: wgpu::TextureFormat,
    side: u32,
) -> (wgpu::Texture, wgpu::BindGroup) {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("icons.atlas"),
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
    });
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("icons.bind_group"),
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
    (texture, bind_group)
}

//write an icon and its padding into its slot
fn upload(queue: &wgpu::Queue, texture: &wgpu::Texture, icon: &Icon) {
    let (w, h) = (icon.rect.w + 2 * PAD, icon.rect.h + 2 * PAD);
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture,
            mip_level: 0,
            origin: wgpu::Origin3d {
                x: icon.rect.x - PAD,
                y: icon.rect.y - PAD,
                z: 0,
            },
            aspect: wgpu::TextureAspect::All,
        },
        &padded(&icon.image),
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(4 * w),
            rows_per_image: Some(h),
        },
        wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
    );
}

//the image with PAD texels around it, each a copy of the nearest edge texel
fn padded(image: &DecodedImage) -> Vec<u8> {
    let (w, h) = (image.width + 2 * PAD, image.height + 2 * PAD);
    let mut out = Vec::with_capacity(4 * (w * h) as usize);
    for y in 0..h {
        let sy = y.saturating_sub(PAD).min(image.height - 1);
        for x in 0..w {
            let sx = x.saturating_sub(PAD).min(image.width - 1);
            let i = 4 * (sy * image.width + sx) as usize;
            out.extend_from_slice(&image.rgba[i..i + 4]);
        }
    }
    out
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
        let ids: Vec<_> = (0..40).map(|i| atlas.add(image(10 + i % 7 * 3, 8 + i % 5 * 4)).unwrap()).collect();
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
        let first = atlas.add(image(100, 100)).unwrap();
        for _ in 0..3 {
            atlas.add(image(100, 100)).unwrap();
        }
        assert_eq!(atlas.side(), INITIAL_SIDE);
        let big = atlas.add(image(300, 20)).unwrap();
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
        let ids: Vec<_> = (0..4).map(|_| atlas.add(image(100, 100)).unwrap()).collect();
        assert!(atlas.remove(ids[0]) && !atlas.remove(ids[0]));
        assert_eq!(atlas.rect(ids[0]), None);
        assert_eq!(atlas.layout(), 1);
        atlas.add(image(100, 100)).unwrap();
        assert_eq!(atlas.side(), INITIAL_SIDE, "the repack reused the freed space");
        assert_eq!(atlas.epoch, 1);
        assert_disjoint_and_inside(&atlas);
    }

    #[test]
    fn an_icon_past_the_largest_texture_is_refused_and_changes_nothing() {
        let mut atlas = IconAtlas::new(512);
        let kept = atlas.add(image(200, 200)).unwrap();
        let rect = atlas.rect(kept);
        assert_eq!(atlas.add(image(600, 10)), Err(AtlasFull));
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
        let out = padded(&img);
        assert_eq!(out.len(), 4 * 4 * 3);
        let row: Vec<u8> = vec![1, 2, 3, 4, 1, 2, 3, 4, 5, 6, 7, 8, 5, 6, 7, 8];
        assert_eq!(
            out,
            [row.clone(), row.clone(), row].concat(),
            "every row repeats the image's one row, edges doubled"
        );
    }
}
