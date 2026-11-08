//the texture-atlas machinery shared by the icon atlas and the glyph atlas: a shelf packer, the repack into the smallest square that holds every image, edge-copied padding and the texture writes

pub(crate) const PAD: u32 = 1; //texels around each image, copied from its edge, so bilinear filtering at the image's border never reads a neighbour

//an image's texels in an atlas, padding excluded
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct AtlasRect {
    pub x: u32,
    pub y: u32,
    pub w: u32,
    pub h: u32,
}

//a shelf packer: rows of slots, each row as tall as the first slot placed in it, filled left to right. a freed slot is reclaimed only when the atlas repacks
pub(crate) struct ShelfPacker {
    side: u32,
    shelves: Vec<Shelf>,
}

struct Shelf {
    y: u32,
    height: u32,
    x: u32, //where the next slot starts
}

impl ShelfPacker {
    pub(crate) fn new(side: u32) -> Self {
        Self { side, shelves: Vec::new() }
    }

    pub(crate) fn side(&self) -> u32 {
        self.side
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

    //an image's content rect in a free padded slot
    pub(crate) fn place(&mut self, w: u32, h: u32) -> Option<AtlasRect> {
        let (x, y) = self.insert(w + 2 * PAD, h + 2 * PAD)?;
        Some(AtlasRect {
            x: x + PAD,
            y: y + PAD,
            w,
            h,
        })
    }
}

//pack images of these sizes, tallest first so each shelf is filled by images of about its height, into the smallest square from side up, doubling up to max_side. the rects come back in the order of sizes; None when they do not fit even at max_side
pub(crate) fn repack(sizes: &[(u32, u32)], side: u32, max_side: u32) -> Option<(ShelfPacker, Vec<AtlasRect>)> {
    let mut order: Vec<usize> = (0..sizes.len()).collect();
    order.sort_by_key(|&i| std::cmp::Reverse((sizes[i].1, sizes[i].0)));
    let mut side = side.min(max_side);
    loop {
        let mut packer = ShelfPacker::new(side);
        let mut rects = vec![AtlasRect { x: 0, y: 0, w: 0, h: 0 }; sizes.len()];
        if order
            .iter()
            .all(|&i| packer.place(sizes[i].0, sizes[i].1).map(|r| rects[i] = r).is_some())
        {
            return Some((packer, rects));
        }
        if side >= max_side {
            return None;
        }
        side = (side * 2).min(max_side);
    }
}

//a width × height image of bpp-byte texels with PAD texels around it, each a copy of the nearest edge texel
pub(crate) fn padded(texels: &[u8], width: u32, height: u32, bpp: usize) -> Vec<u8> {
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

//a square atlas texture to sample and to write slots into
pub(crate) fn atlas_texture(device: &wgpu::Device, label: &'static str, format: wgpu::TextureFormat, side: u32) -> wgpu::Texture {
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
}

//write a padded slot's texels (bpp bytes each) around rect
pub(crate) fn write_slot(queue: &wgpu::Queue, texture: &wgpu::Texture, rect: AtlasRect, texels: &[u8], bpp: u32) {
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

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    fn padded_overlap(a: &AtlasRect, b: &AtlasRect) -> bool {
        let span = |r: &AtlasRect| (r.x - PAD, r.y - PAD, r.x + r.w + PAD, r.y + r.h + PAD);
        let (a, b) = (span(a), span(b));
        a.0 < b.2 && b.0 < a.2 && a.1 < b.3 && b.1 < a.3
    }

    //every rect lies inside the atlas and no two padded rects overlap
    pub(crate) fn assert_disjoint_and_inside(rects: &[AtlasRect], side: u32) {
        for (i, a) in rects.iter().enumerate() {
            assert!(a.x >= PAD && a.y >= PAD && a.x + a.w + PAD <= side && a.y + a.h + PAD <= side, "{a:?}");
            for b in &rects[..i] {
                assert!(!padded_overlap(a, b), "{a:?} overlaps {b:?}");
            }
        }
    }

    #[test]
    fn a_repack_returns_the_rects_in_input_order_and_grows_as_needed() {
        let sizes = [(10, 4), (200, 100), (30, 120), (5, 5)];
        let (packer, rects) = repack(&sizes, 128, 4096).unwrap();
        assert_eq!(packer.side(), 256, "the 200-wide image needs a 256 atlas");
        for (r, &(w, h)) in rects.iter().zip(&sizes) {
            assert_eq!((r.w, r.h), (w, h));
        }
        assert_disjoint_and_inside(&rects, packer.side());
        assert!(repack(&[(300, 10)], 128, 256).is_none());
    }

    #[test]
    fn padding_copies_the_edge_texels() {
        let texels = [1, 2, 3, 4, 5, 6, 7, 8];
        let out = padded(&texels, 2, 1, 4);
        assert_eq!(out.len(), 4 * 4 * 3);
        let row: Vec<u8> = vec![1, 2, 3, 4, 1, 2, 3, 4, 5, 6, 7, 8, 5, 6, 7, 8];
        assert_eq!(
            out,
            [row.clone(), row.clone(), row].concat(),
            "every row repeats the image's one row, edges doubled"
        );
    }
}
