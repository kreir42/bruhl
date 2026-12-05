use crate::render::atlas::{AtlasRect, ShelfPacker, repack};
use ab_glyph::{Font as _, FontVec, GlyphId, OutlineCurve};
use glam::Vec2;
use slotmap::{SlotMap, new_key_type};
use std::collections::HashMap;

pub(crate) const SDF_EM: f32 = 32.0; //texels per em a glyph's distance field is generated at; every drawn size samples this one entry. mirrored in text.wgsl
pub(crate) const SDF_SPREAD: f32 = 8.0; //texels of distance the field encodes on each side of the outline, so a halo reaches at most SDF_SPREAD / SDF_EM em past it. mirrored in text.wgsl
const INITIAL_SIDE: u32 = 512; //the glyph atlas starts this many texels square and doubles its side when a glyph does not fit
const FLATTEN_TOLERANCE: f32 = 0.2; //texels a flattened outline curve may stray from the true curve

new_key_type! {
    //a font's handle on a Bruhl, from add_font
    pub struct FontId;
}

//add_font's refusal: the bytes are not a TrueType or OpenType font ab_glyph can read
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InvalidFont;

impl std::fmt::Display for InvalidFont {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("the bytes are not a readable TrueType or OpenType font")
    }
}

impl std::error::Error for InvalidFont {}

struct Font {
    font: FontVec,
    units_per_em: f32,
    ascent: f32,                             //em, above the baseline
    descent: f32,                            //em, negative below the baseline
    kern_lookups: Vec<u16>,                  //the GPOS lookups of the font's kern features
    ids: HashMap<char, GlyphId>,             //every char laid out so far
    kerns: HashMap<(GlyphId, GlyphId), f32>, //every adjacent pair laid out so far, em; a lookup walks the GPOS subtables, far dearer than the cache
}

//one cached glyph: its distance field's place in the atlas and its quad in em around the pen position on the baseline, y up. a glyph without an outline (a space), or whose field fits no atlas, has no quad
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct GlyphQuad {
    pub rect: AtlasRect,
    pub min: Vec2,
    pub size: Vec2,
}

struct CachedGlyph {
    advance: f32, //em
    quad: Option<GlyphQuad>,
    field: Vec<u8>, //rect.w × rect.h distance texels, kept to re-upload on a repack
}

//a laid-out line of text in em: one quad per drawn glyph, centered on the text box, which spans the advance width and the font's ascent to descent
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct TextLayout {
    pub glyphs: Vec<GlyphQuad>,
    pub chars: Vec<u32>, //per drawn glyph, the index of its char in the text
    pub size: Vec2,      //the text box, em
    pub char_count: u32,
}

//the CPU side of a Bruhl's fonts and glyph atlas: every font added, and one single-channel signed distance field per (font, glyph) laid out so far, at SDF_EM texels per em, so one entry serves every size a glyph is drawn at and a changed text only lays out cached glyphs. glyphs are placed by the shared shelf packer; one that does not fit repacks every glyph into a larger atlas, which moves glyphs, so layout() stamps it and the views rebuild their text. the GPU texture (render::text) uploads the glyphs placed since it last looked, or everything after a repack
pub(crate) struct GlyphAtlas {
    fonts: SlotMap<FontId, Font>,
    glyphs: HashMap<(FontId, GlyphId), CachedGlyph>,
    packer: ShelfPacker,
    max_side: u32,
    layout: u64,                                //bumped when a placed glyph moves (a repack)
    pub(crate) pending: Vec<(FontId, GlyphId)>, //placed in free space since the last upload
}

impl GlyphAtlas {
    pub(crate) fn new(max_side: u32) -> Self {
        Self {
            fonts: SlotMap::with_key(),
            glyphs: HashMap::new(),
            packer: ShelfPacker::new(INITIAL_SIDE.min(max_side)),
            max_side,
            layout: 0,
            pending: Vec::new(),
        }
    }

    pub(crate) fn add_font(&mut self, bytes: Vec<u8>) -> Result<FontId, InvalidFont> {
        let font = FontVec::try_from_vec(bytes).map_err(|_| InvalidFont)?;
        let units_per_em = font.units_per_em().filter(|&u| u > 0.0).ok_or(InvalidFont)?;
        let face = ttf_parser::Face::parse(font.as_slice(), 0).map_err(|_| InvalidFont)?;
        let mut kern_lookups: Vec<u16> = face
            .tables()
            .gpos
            .into_iter()
            .flat_map(|gpos| gpos.features.into_iter())
            .filter(|f| f.tag == ttf_parser::Tag::from_bytes(b"kern"))
            .flat_map(|f| f.lookup_indices.into_iter())
            .collect();
        kern_lookups.sort_unstable();
        kern_lookups.dedup();
        Ok(self.fonts.insert(Font {
            kern_lookups,
            ascent: font.ascent_unscaled() / units_per_em,
            descent: font.descent_unscaled() / units_per_em,
            font,
            units_per_em,
            ids: HashMap::new(),
            kerns: HashMap::new(),
        }))
    }

    pub(crate) fn side(&self) -> u32 {
        self.packer.side()
    }

    pub(crate) fn layout(&self) -> u64 {
        self.layout
    }

    //every placed glyph's rect and distance texels
    pub(crate) fn fields(&self) -> impl Iterator<Item = (AtlasRect, &[u8])> {
        self.glyphs.values().filter_map(|g| g.quad.map(|q| (q.rect, g.field.as_slice())))
    }

    pub(crate) fn field(&self, key: (FontId, GlyphId)) -> Option<(AtlasRect, &[u8])> {
        let g = self.glyphs.get(&key)?;
        g.quad.map(|q| (q.rect, g.field.as_slice()))
    }

    //lay text out on one line, left to right, one glyph per char with the font's pair kerning, generating the fields of glyphs not cached yet. empty for a font this atlas does not hold, and missing the glyphs that fit no atlas up to the device's largest texture
    pub(crate) fn lay_out(&mut self, font: FontId, text: &str) -> TextLayout {
        let Some(f) = self.fonts.get_mut(font) else {
            return TextLayout::default();
        };
        let (upem, ascent, descent) = (f.units_per_em, f.ascent, f.descent);
        let ids: Vec<GlyphId> = text.chars().map(|c| *f.ids.entry(c).or_insert_with(|| f.font.glyph_id(c))).collect();
        let mut face = None; //parsed only for a pair not cached yet
        let kerns: Vec<f32> = ids
            .windows(2)
            .map(|w| {
                *f.kerns.entry((w[0], w[1])).or_insert_with(|| {
                    let face = face.get_or_insert_with(|| ttf_parser::Face::parse(f.font.as_slice(), 0).ok());
                    kerning(&f.font, &f.kern_lookups, face.as_ref(), w[0], w[1]) / upem
                })
            })
            .collect();
        let (mut pen, mut placed, mut chars);
        //a glyph that repacks the atlas moves those placed before it, so the text starts again from cached glyphs; it ends since a placed glyph stays placed
        loop {
            let stamp = self.layout;
            (pen, placed, chars) = (0.0, Vec::new(), Vec::new());
            for (i, &id) in ids.iter().enumerate() {
                if i > 0 {
                    pen += kerns[i - 1];
                }
                let (advance, quad) = self.glyph(font, id);
                if let Some(quad) = quad {
                    placed.push((pen, quad));
                    chars.push(i as u32);
                }
                pen += advance;
            }
            if self.layout == stamp {
                break;
            }
        }
        let center = Vec2::new(pen * 0.5, (ascent + descent) * 0.5);
        TextLayout {
            glyphs: placed
                .into_iter()
                .map(|(pen, quad)| GlyphQuad {
                    min: quad.min + Vec2::new(pen, 0.0) - center,
                    ..quad
                })
                .collect(),
            chars,
            size: Vec2::new(pen, ascent - descent),
            char_count: ids.len() as u32,
        }
    }

    //a glyph's advance, em, and its quad, generating and placing its field on first use
    fn glyph(&mut self, font: FontId, id: GlyphId) -> (f32, Option<GlyphQuad>) {
        if let Some(g) = self.glyphs.get(&(font, id)) {
            return (g.advance, g.quad);
        }
        let f = &self.fonts[font];
        let advance = f.font.h_advance_unscaled(id) / f.units_per_em;
        let (quad, field) = match distance_field(f, id) {
            Some((min, w, h, field)) => {
                let rect = match self.packer.place(w, h) {
                    Some(rect) => {
                        self.pending.push((font, id));
                        Some(rect)
                    }
                    None => self.repack_with(w, h),
                };
                //a glyph that fits no atlas is cached without a quad like a space, since the atlas only fills up and so would refuse its field every time again
                match rect {
                    Some(rect) => (
                        Some(GlyphQuad {
                            rect,
                            min,
                            size: Vec2::new(w as f32, h as f32) / SDF_EM,
                        }),
                        field,
                    ),
                    None => (None, Vec::new()),
                }
            }
            None => (None, Vec::new()),
        };
        self.glyphs.insert((font, id), CachedGlyph { advance, quad, field });
        (advance, quad)
    }

    //repack every placed glyph and a new w × h one into the smallest atlas that holds them all, returning the new one's rect; None, changing nothing, when they fit no atlas up to the device's largest
    fn repack_with(&mut self, w: u32, h: u32) -> Option<AtlasRect> {
        let keys: Vec<(FontId, GlyphId)> = self.glyphs.iter().filter(|(_, g)| g.quad.is_some()).map(|(&k, _)| k).collect();
        let mut sizes: Vec<(u32, u32)> = keys
            .iter()
            .map(|k| self.glyphs[k].quad.map_or((0, 0), |q| (q.rect.w, q.rect.h)))
            .collect();
        sizes.push((w, h));
        let (packer, mut rects) = repack(&sizes, self.packer.side(), self.max_side)?;
        self.packer = packer;
        let rect = rects.pop();
        for (key, r) in keys.iter().zip(rects) {
            if let Some(quad) = &mut self.glyphs.get_mut(key).expect("a listed glyph").quad {
                quad.rect = r;
            }
        }
        self.layout += 1;
        self.pending.clear();
        rect
    }
}

//the advance adjustment between two glyphs in font units: from the font's GPOS kern feature (the first pair-positioning subtable of each kern lookup that holds the pair), else from its legacy kern table
fn kerning(font: &FontVec, kern_lookups: &[u16], face: Option<&ttf_parser::Face>, a: GlyphId, b: GlyphId) -> f32 {
    use ttf_parser::gpos::{PairAdjustment, PositioningSubtable};
    let gpos = face.and_then(|face| face.tables().gpos);
    let (first, second) = (ttf_parser::GlyphId(a.0), ttf_parser::GlyphId(b.0));
    let mut total = 0;
    let mut found = false;
    for lookup in gpos.iter().flat_map(|gpos| kern_lookups.iter().filter_map(|&i| gpos.lookups.get(i))) {
        for subtable in lookup.subtables.into_iter::<PositioningSubtable>() {
            let PositioningSubtable::Pair(pair) = subtable else { continue };
            let value = match pair {
                PairAdjustment::Format1 { coverage, sets } => coverage.get(first).and_then(|i| sets.get(i)).and_then(|set| set.get(second)),
                PairAdjustment::Format2 { coverage, classes, matrix } => coverage
                    .get(first)
                    .and_then(|_| matrix.get((classes.0.get(first), classes.1.get(second)))),
            };
            if let Some((record, _)) = value {
                total += record.x_advance as i32;
                found = true;
                break;
            }
        }
    }
    if found { total as f32 } else { font.kern_unscaled(a, b) }
}

//a glyph's signed distance field: the em position of its bottom-left corner, its texel size and its texels (row 0 at the top), each 0.5 + the distance to the outline in texels / (2 × SDF_SPREAD), positive inside, clamped to [0, 1]. None for a glyph without an outline
fn distance_field(font: &Font, id: GlyphId) -> Option<(Vec2, u32, u32, Vec<u8>)> {
    let outline = font.font.outline(id)?;
    let scale = SDF_EM / font.units_per_em; //font units to texels
    let to_texels = |p: ab_glyph::Point| Vec2::new(p.x, p.y) * scale;
    let mut segments = Vec::new();
    for curve in &outline.curves {
        match *curve {
            OutlineCurve::Line(a, b) => segments.push((to_texels(a), to_texels(b))),
            OutlineCurve::Quad(a, b, c) => flatten(&mut segments, [to_texels(a), to_texels(b), to_texels(b), to_texels(c)], true),
            OutlineCurve::Cubic(a, b, c, d) => flatten(&mut segments, [to_texels(a), to_texels(b), to_texels(c), to_texels(d)], false),
        }
    }
    let (b0, b1) = (outline.bounds.min, outline.bounds.max); //ab_glyph keeps the bounds' y flipped: min.y is the top
    let x0 = (b0.x.min(b1.x) * scale - SDF_SPREAD).floor();
    let x1 = (b0.x.max(b1.x) * scale + SDF_SPREAD).ceil();
    let y0 = (b0.y.min(b1.y) * scale - SDF_SPREAD).floor();
    let y1 = (b0.y.max(b1.y) * scale + SDF_SPREAD).ceil();
    let (w, h) = ((x1 - x0) as u32, (y1 - y0) as u32);
    //each texel's distance to the nearest segment within SDF_SPREAD of it: a texel farther from every segment clamps to 0 or 1 whatever its distance, so each segment measures only the texels in its bounding box grown by the spread
    let mut distance = vec![f32::INFINITY; (w * h) as usize];
    let texel = |v: Vec2| (v.x - x0 - 0.5, y1 - 0.5 - v.y); //(col, row) of the texel centered on v
    for &(a, b) in &segments {
        let (lo, hi) = (a.min(b) - SDF_SPREAD, a.max(b) + SDF_SPREAD);
        let ((c0, r1), (c1, r0)) = (texel(lo), texel(hi));
        let cols = (c0.ceil().max(0.0) as u32)..((c1.floor() + 1.0).clamp(0.0, w as f32) as u32);
        let rows = (r0.ceil().max(0.0) as u32)..((r1.floor() + 1.0).clamp(0.0, h as f32) as u32);
        for row in rows {
            for col in cols.clone() {
                let q = Vec2::new(x0 + col as f32 + 0.5, y1 - row as f32 - 0.5);
                let d = &mut distance[(row * w + col) as usize];
                *d = d.min(segment_distance(q, a, b));
            }
        }
    }
    let mut field = Vec::with_capacity((w * h) as usize);
    let mut crossings = Vec::new();
    for row in 0..h {
        let y = y1 - row as f32 - 0.5;
        row_crossings(y, &segments, &mut crossings);
        let mut crossed = crossings.iter().peekable();
        let mut winding: i32 = crossings.iter().map(|&(_, w)| w).sum();
        for col in 0..w {
            let x = x0 + col as f32 + 0.5;
            while let Some(&&(cx, cw)) = crossed.peek()
                && cx <= x
            {
                winding -= cw;
                crossed.next();
            }
            let d = distance[(row * w + col) as usize];
            let signed = if winding != 0 { d } else { -d };
            field.push(((0.5 + signed / (2.0 * SDF_SPREAD)).clamp(0.0, 1.0) * 255.0).round() as u8);
        }
    }
    Some((Vec2::new(x0, y0) / SDF_EM, w, h, field))
}

//a Bézier curve as line segments within FLATTEN_TOLERANCE of it: a quadratic (its control point given twice) or a cubic
fn flatten(out: &mut Vec<(Vec2, Vec2)>, [p0, p1, p2, p3]: [Vec2; 4], quadratic: bool) {
    let point = |t: f32| {
        let s = 1.0 - t;
        if quadratic {
            p0 * s * s + p1 * 2.0 * s * t + p3 * t * t
        } else {
            p0 * s * s * s + p1 * 3.0 * s * s * t + p2 * 3.0 * s * t * t + p3 * t * t * t
        }
    };
    //a polyline of n chords strays from the curve by at most its second difference's bound / (8 n²)
    let bend = if quadratic {
        2.0 * (p0 - 2.0 * p1 + p3).length()
    } else {
        6.0 * (p0 - 2.0 * p1 + p2).length().max((p1 - 2.0 * p2 + p3).length())
    };
    let n = ((bend / (8.0 * FLATTEN_TOLERANCE)).sqrt().ceil() as usize).clamp(1, 64);
    let mut prev = p0;
    for i in 1..=n {
        let next = point(i as f32 / n as f32);
        out.push((prev, next));
        prev = next;
    }
}

fn segment_distance(q: Vec2, a: Vec2, b: Vec2) -> f32 {
    let ab = b - a;
    let t = if ab.length_squared() > 0.0 {
        ((q - a).dot(ab) / ab.length_squared()).clamp(0.0, 1.0)
    } else {
        0.0
    };
    (q - (a + ab * t)).length()
}

//where the outline crosses the line at height y, sorted by x, each with its winding: +1 going up, -1 going down. a point's winding number, for TrueType's nonzero fill rule, is the sum over the crossings to its right
fn row_crossings(y: f32, segments: &[(Vec2, Vec2)], out: &mut Vec<(f32, i32)>) {
    out.clear();
    for &(a, b) in segments {
        let w = if a.y <= y && b.y > y {
            1
        } else if b.y <= y && a.y > y {
            -1
        } else {
            continue;
        };
        out.push((a.x + (b.x - a.x) * (y - a.y) / (b.y - a.y), w));
    }
    out.sort_unstable_by(|p, q| p.0.total_cmp(&q.0));
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::render::atlas::padded;

    pub(crate) fn atlas_with_font() -> (GlyphAtlas, FontId) {
        let mut atlas = GlyphAtlas::new(4096);
        let font = atlas.add_font(epaint_default_fonts::UBUNTU_LIGHT.to_vec()).expect("Ubuntu Light parses");
        (atlas, font)
    }

    //an atlas starting at side texels, so a few glyphs overflow it and repack
    pub(crate) fn small_atlas_with_font(side: u32) -> (GlyphAtlas, FontId) {
        let (mut atlas, font) = atlas_with_font();
        atlas.packer = ShelfPacker::new(side);
        (atlas, font)
    }

    #[test]
    fn junk_is_not_a_font() {
        assert_eq!(GlyphAtlas::new(1024).add_font(vec![0; 64]), Err(InvalidFont));
    }

    //the field is high inside the outline, low outside and about half on it
    #[test]
    fn a_glyph_field_is_signed_by_the_outline() {
        let (atlas, font) = atlas_with_font();
        let f = &atlas.fonts[font];
        let id = f.font.glyph_id('l');
        let (min, w, h, field) = distance_field(f, id).unwrap();
        let at = |col: u32, row: u32| field[(row * w + col) as usize];
        assert!(min.x < 0.1 && min.y < 0.0, "the quad starts below and left of the stem: {min:?}");
        assert_eq!(at(0, 0), 0, "a corner is far outside");
        let row = h / 2;
        let peak = (0..w).map(|c| at(c, row)).max().unwrap();
        assert!(peak > 132, "the stem's middle is inside: {peak}");
        let crossings = (1..w).filter(|&c| (at(c - 1, row) < 128) != (at(c, row) < 128)).count();
        assert_eq!(crossings, 2, "a row through the stem enters and leaves the outline once");
    }

    //the field matches its definition measured the slow way, every texel against every segment, for glyphs with curves, holes and several contours
    #[test]
    fn a_glyph_field_matches_the_brute_force_field() {
        let (atlas, font) = atlas_with_font();
        let f = &atlas.fonts[font];
        for c in ['a', 'B', '8', '%', 'ж', 'Ω', '@'] {
            let id = f.font.glyph_id(c);
            let (min, w, h, field) = distance_field(f, id).unwrap();
            let outline = f.font.outline(id).unwrap();
            let scale = SDF_EM / f.units_per_em;
            let to_texels = |p: ab_glyph::Point| Vec2::new(p.x, p.y) * scale;
            let mut segments = Vec::new();
            for curve in &outline.curves {
                match *curve {
                    OutlineCurve::Line(a, b) => segments.push((to_texels(a), to_texels(b))),
                    OutlineCurve::Quad(a, b, c) => flatten(&mut segments, [to_texels(a), to_texels(b), to_texels(b), to_texels(c)], true),
                    OutlineCurve::Cubic(a, b, c, d) => flatten(&mut segments, [to_texels(a), to_texels(b), to_texels(c), to_texels(d)], false),
                }
            }
            let (x0, y1) = (min.x * SDF_EM, min.y * SDF_EM + h as f32);
            for row in 0..h {
                for col in 0..w {
                    let q = Vec2::new(x0 + col as f32 + 0.5, y1 - row as f32 - 0.5);
                    let d = segments.iter().map(|&(a, b)| segment_distance(q, a, b)).fold(f32::INFINITY, f32::min);
                    let winding: i32 = segments
                        .iter()
                        .map(|&(a, b)| {
                            let side = (b - a).perp_dot(q - a);
                            if a.y <= q.y && b.y > q.y && side > 0.0 {
                                1
                            } else if b.y <= q.y && a.y > q.y && side < 0.0 {
                                -1
                            } else {
                                0
                            }
                        })
                        .sum();
                    let signed = if winding != 0 { d } else { -d };
                    let expected = ((0.5 + signed / (2.0 * SDF_SPREAD)).clamp(0.0, 1.0) * 255.0).round() as u8;
                    let got = field[(row * w + col) as usize];
                    assert!(got.abs_diff(expected) <= 1, "{c} at ({col}, {row}): {got} vs {expected}");
                }
            }
        }
    }

    //a glyph is generated once per font however often and at whatever size it is laid out, and a space adds advance but no quad
    #[test]
    fn glyphs_are_cached_per_font_and_glyph() {
        let (mut atlas, font) = atlas_with_font();
        let one = atlas.lay_out(font, "aa a");
        assert_eq!(one.glyphs.len(), 3);
        assert_eq!(atlas.pending.len(), 1, "one field for every 'a'");
        assert_eq!(one.glyphs[0].rect, one.glyphs[2].rect);
        let again = atlas.lay_out(font, "a");
        assert_eq!((atlas.pending.len(), again.glyphs[0].rect), (1, one.glyphs[0].rect));
        assert!(one.size.x > 3.0 * again.size.x, "the space advances the pen");
        assert!(
            atlas.lay_out(FontId::default(), "a").glyphs.is_empty(),
            "an unknown font lays out nothing"
        );
    }

    //the text box is centered on the anchor: as wide as the advances and as tall as the font's ascent to descent
    #[test]
    fn a_layout_is_centered_on_its_box() {
        let (mut atlas, font) = atlas_with_font();
        let layout = atlas.lay_out(font, "Hello");
        let f = &atlas.fonts[font];
        assert!((layout.size.y - (f.ascent - f.descent)).abs() < 1e-6);
        let left = layout.glyphs[0].min.x;
        let right = layout.glyphs.last().map(|g| g.min.x + g.size.x).unwrap();
        let spread = SDF_SPREAD / SDF_EM;
        assert!(
            (left + layout.size.x * 0.5).abs() < spread + 0.1,
            "the first glyph starts near the box's left edge: {left}"
        );
        assert!(
            (right - layout.size.x * 0.5).abs() < spread + 0.1,
            "the last ends near its right edge: {right}"
        );
    }

    //the test font keeps its kerning in GPOS, which the layout reads: a kerned pair sits closer than its advances, an unkerned one exactly at them
    #[test]
    fn gpos_kerning_pulls_pairs_together() {
        let (mut atlas, font) = atlas_with_font();
        assert!(!atlas.fonts[font].kern_lookups.is_empty(), "Ubuntu Light has a GPOS kern feature");
        let width = |atlas: &mut GlyphAtlas, text| atlas.lay_out(font, text).size.x;
        let apart = width(&mut atlas, "A") + width(&mut atlas, "V");
        let pair = width(&mut atlas, "AV");
        assert!(pair < apart - 0.02, "AV kerns: {pair} vs {apart}");
        let apart = width(&mut atlas, "l") + width(&mut atlas, "l");
        assert!((width(&mut atlas, "ll") - apart).abs() < 1e-6, "ll does not");
    }

    //Latin, Cyrillic and Greek all have glyphs in the test font, each placed in the atlas
    #[test]
    fn latin_cyrillic_and_greek_lay_out() {
        let (mut atlas, font) = atlas_with_font();
        for text in ["Paris", "Москва", "Αθήνα"] {
            assert_eq!(atlas.lay_out(font, text).glyphs.len(), text.chars().count(), "{text}");
        }
        let rects: Vec<AtlasRect> = atlas.fields().map(|(r, _)| r).collect();
        crate::render::atlas::tests::assert_disjoint_and_inside(&rects, atlas.side());
    }

    //glyphs that overflow the atlas repack it larger, which moves them, so the layout stamp changes, the text that overflowed is laid out under the new rects, and the pending uploads give way to a whole one
    #[test]
    fn a_full_glyph_atlas_grows_and_repacks() {
        let mut atlas = GlyphAtlas::new(4096);
        atlas.packer = ShelfPacker::new(64);
        let font = atlas.add_font(epaint_default_fonts::UBUNTU_LIGHT.to_vec()).unwrap();
        let text = "abcdefghijklmnopqrstuvwxyz";
        let layout = atlas.lay_out(font, text);
        assert_eq!(layout.glyphs.len(), 26);
        assert!(atlas.side() > 64 && atlas.layout() > 0);
        assert_eq!(layout, atlas.lay_out(font, text), "the text that repacked holds the rects after it");
        let rects: Vec<AtlasRect> = atlas.fields().map(|(r, _)| r).collect();
        crate::render::atlas::tests::assert_disjoint_and_inside(&rects, atlas.side());
        assert_eq!(atlas.lay_out(font, text), atlas.lay_out(font, text), "a repack is final");
        assert_eq!(atlas.lay_out(font, "z").glyphs[0].rect, atlas.lay_out(font, text).glyphs[25].rect);
    }

    //a glyph that fits no atlas lays out without a quad but keeps its advance, and is cached, so laying it out again makes no field and moves nothing
    #[test]
    fn a_glyph_that_fits_no_atlas_is_cached_without_a_quad() {
        let mut atlas = GlyphAtlas::new(8);
        let font = atlas.add_font(epaint_default_fonts::UBUNTU_LIGHT.to_vec()).unwrap();
        let layout = atlas.lay_out(font, "W");
        assert!(layout.glyphs.is_empty() && layout.size.x > 0.0);
        let id = atlas.fonts[font].font.glyph_id('W');
        assert!(atlas.glyphs.get(&(font, id)).is_some_and(|g| g.quad.is_none()));
        assert_eq!((atlas.side(), atlas.layout(), atlas.pending.len()), (8, 0, 0));
        assert_eq!(atlas.lay_out(font, "W"), layout);
    }

    //each drawn glyph knows its char's place in the text, which letter spacing counts gaps by; a space draws nothing but is counted
    #[test]
    fn glyphs_know_their_chars() {
        let (mut atlas, font) = atlas_with_font();
        let layout = atlas.lay_out(font, "ab c");
        assert_eq!((layout.chars, layout.char_count), (vec![0, 1, 3], 4));
    }

    #[test]
    fn padding_a_field_keeps_its_size() {
        let (mut atlas, font) = atlas_with_font();
        atlas.lay_out(font, "x");
        let (rect, field) = atlas.fields().next().unwrap();
        assert_eq!(padded(field, rect.w, rect.h, 1).len(), ((rect.w + 2) * (rect.h + 2)) as usize);
    }
}
