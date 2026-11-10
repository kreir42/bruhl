use crate::{
    map::{AreaAnchor, AreaId, Map},
    pick::Screen,
    render::{
        buffer::GrowableBuffer,
        fonts::{GlyphAtlas, SDF_EM, SDF_SPREAD},
        labels::{AreaLabel, Halo, Label, LabelId, LabelStyle, Labels, Sizing},
        marker_layer::Upload,
        renderer::MapMode,
        text::{GlyphInstance, HIDDEN, SIZE_FIT},
    },
};
use bytemuck::Zeroable;
use glam::{DVec2, Vec2};
use slotmap::SecondaryMap;
use std::{
    cmp::Reverse,
    collections::{HashMap, HashSet},
    ops::Range,
};

const RUN_GAP: usize = 16; //two runs of rewritten glyphs closer than this upload as one write, re-sending the unchanged ones between
const CELL_PX: f64 = 64.0; //the placement grid's cell, logical pixels

//one label's glyphs in a layer's buffer: capacity instances from start, the first len of them drawn, the rest zeroed, which draw nothing
#[derive(Clone, Copy, Debug)]
struct Slot {
    id: LabelId,
    start: u32,
    capacity: u32,
    len: u32,
    box_em: Vec2, //the text box, em
    visible: bool,
}

//a Labels set's glyphs for one view, every label's in order of addition, patched in place from what changed and from the view's placement each frame: the CPU side of one view's glyph buffer for one set
#[derive(Default)]
pub(crate) struct LabelGlyphs {
    seen: Option<u64>,         //the set's stamp at the last sync
    atlas_layout: Option<u64>, //the glyph atlas layout the glyphs' rects were taken from
    slots: Vec<Slot>,
    index: SecondaryMap<LabelId, u32>,
    instances: Vec<GlyphInstance>,
    whole: bool,       //the next upload sends every instance
    dirty: Vec<usize>, //slots whose glyphs the next upload rewrites
}

//one view's GPU realisation of one Labels set: its glyphs and the buffer they upload to once per frame
pub(crate) struct LabelLayer {
    pub(crate) id: u64, //the Labels set's id
    pub(crate) glyphs: LabelGlyphs,
    pub(crate) buffer: GrowableBuffer,
}

impl LabelLayer {
    pub(crate) fn new(device: &wgpu::Device, id: u64) -> Self {
        Self {
            id,
            glyphs: LabelGlyphs::default(),
            buffer: GrowableBuffer::new(device, wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST, 1.0, "labels.glyphs"),
        }
    }

    pub(crate) fn sync(&mut self, labels: &Labels, atlas: &mut GlyphAtlas) {
        debug_assert_eq!(labels.id(), self.id);
        self.glyphs.sync(labels, atlas);
    }

    //whether the glyphs were laid out against the atlas as it stands, so their rects name the right fields
    pub(crate) fn current(&self, atlas: &GlyphAtlas) -> bool {
        self.glyphs.atlas_layout == Some(atlas.layout())
    }

    //upload this frame's changes
    pub(crate) fn flush(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        match self.glyphs.take_upload() {
            Upload::Nothing => {}
            Upload::Whole => {
                self.buffer.upload(device, queue, &self.glyphs.instances);
            }
            Upload::Runs(runs) => {
                for run in runs {
                    self.buffer.write(queue, run.start, &self.glyphs.instances[run]);
                }
            }
        }
    }

    pub(crate) fn count(&self) -> u32 {
        self.glyphs.instances.len() as u32
    }
}

impl LabelGlyphs {
    //catch up on the set from the stamp last seen: an add or a removal, or a glyph atlas whose glyphs moved, lays every label out again, otherwise only the labels stamped since are rewritten, laid out again if their text or font changed. laying out may repack the atlas, which leaves every layer's rects stale: the view syncs its layers until the atlas holds still
    pub(crate) fn sync(&mut self, labels: &Labels, glyphs: &mut GlyphAtlas) {
        let incremental = self.seen.filter(|&s| self.atlas_layout == Some(glyphs.layout()) && labels.layout() <= s);
        match incremental {
            Some(seen) if labels.stamp() <= seen => {}
            Some(seen) => {
                if !self.patch(labels, glyphs, seen) {
                    self.rebuild(labels, glyphs);
                }
            }
            None => self.rebuild(labels, glyphs),
        }
        self.atlas_layout = Some(glyphs.layout());
        self.seen = Some(labels.stamp());
    }

    //rewrite the labels stamped since seen in place; false when a new text has more glyphs than its slot holds
    fn patch(&mut self, labels: &Labels, glyphs: &mut GlyphAtlas, seen: u64) -> bool {
        for s in labels.slots().filter(|s| s.stamp > seen) {
            let i = self.index[s.id] as usize;
            let slot = &mut self.slots[i];
            let range = slot.start as usize..(slot.start + slot.capacity) as usize;
            if s.shape > seen {
                let layout = glyphs.lay_out(s.label.style.font, &s.label.text);
                if layout.glyphs.len() > slot.capacity as usize {
                    return false;
                }
                let base = base_instance(s.label, s.sizing, layout.size, slot.visible);
                let instances = &mut self.instances[range];
                for (k, inst) in instances.iter_mut().enumerate() {
                    *inst = layout.glyphs.get(k).map_or(GlyphInstance::zeroed(), |q| base.glyph(q));
                }
                (slot.len, slot.box_em) = (layout.glyphs.len() as u32, layout.size);
            } else {
                let base = base_instance(s.label, s.sizing, slot.box_em, slot.visible);
                for inst in &mut self.instances[range.start..range.start + slot.len as usize] {
                    *inst = GlyphInstance {
                        min: inst.min,
                        extent: inst.extent,
                        atlas: inst.atlas,
                        ..base
                    };
                }
            }
            self.dirty.push(i);
        }
        true
    }

    //lay every label out again, in order of addition, each slot as long as its text; a label keeps whether the view placed it
    fn rebuild(&mut self, labels: &Labels, glyphs: &mut GlyphAtlas) {
        let mut shown: HashSet<LabelId> = self.slots.iter().filter(|s| s.visible).map(|s| s.id).collect();
        let mut order: Vec<_> = labels.slots().collect();
        order.sort_unstable_by_key(|s| s.seq);
        self.slots.clear();
        self.index.clear();
        self.instances.clear();
        for s in order {
            let layout = glyphs.lay_out(s.label.style.font, &s.label.text);
            let visible = shown.remove(&s.id);
            let base = base_instance(s.label, s.sizing, layout.size, visible);
            let start = self.instances.len() as u32;
            self.instances.extend(layout.glyphs.iter().map(|q| base.glyph(q)));
            let len = layout.glyphs.len() as u32;
            self.index.insert(s.id, self.slots.len() as u32);
            self.slots.push(Slot {
                id: s.id,
                start,
                capacity: len,
                len,
                box_em: layout.size,
                visible,
            });
        }
        self.whole = true;
        self.dirty.clear();
    }

    #[cfg(test)]
    fn visible(&self, id: LabelId) -> bool {
        self.slots[self.index[id] as usize].visible
    }

    fn set_visible(&mut self, i: usize, visible: bool) {
        let slot = &mut self.slots[i];
        if slot.visible == visible {
            return;
        }
        slot.visible = visible;
        for inst in &mut self.instances[slot.start as usize..(slot.start + slot.len) as usize] {
            inst.flags = if visible { inst.flags & !HIDDEN } else { inst.flags | HIDDEN };
        }
        self.dirty.push(i);
    }

    //what this frame's changes ask of the buffer: everything after a rebuild or when most of the set changed, else the rewritten labels' glyphs in merged runs
    fn take_upload(&mut self) -> Upload {
        let mut dirty = std::mem::take(&mut self.dirty);
        if std::mem::take(&mut self.whole) {
            return Upload::Whole;
        }
        if dirty.is_empty() {
            return Upload::Nothing;
        }
        dirty.sort_unstable();
        dirty.dedup();
        let ranges: Vec<Range<usize>> = dirty
            .iter()
            .map(|&i| self.slots[i].start as usize..(self.slots[i].start + self.slots[i].capacity) as usize)
            .collect();
        let runs = merge(&ranges);
        if runs.iter().map(|r| r.len()).sum::<usize>() * 2 > self.instances.len() {
            Upload::Whole
        } else {
            Upload::Runs(runs)
        }
    }
}

//sorted, disjoint ranges merged across gaps under RUN_GAP
fn merge(sorted: &[Range<usize>]) -> Vec<Range<usize>> {
    let mut out: Vec<Range<usize>> = Vec::new();
    for r in sorted {
        match out.last_mut() {
            Some(run) if r.start < run.end + RUN_GAP => run.end = run.end.max(r.end),
            _ => out.push(r.clone()),
        }
    }
    out
}

//a label's glyph instance with everything but the glyph itself
fn base_instance(label: &Label, sizing: Sizing, box_em: Vec2, visible: bool) -> GlyphInstance {
    let style = &label.style;
    let (size, flags, clamp_px) = match sizing {
        Sizing::Px => (style.size_px, 0, [0.0; 2]),
        Sizing::Fit {
            clearance, min_px, max_px, ..
        } => (fit_em_rad(clearance, box_em) as f32, SIZE_FIT, [min_px, max_px]),
    };
    let halo = style.halo.unwrap_or(Halo {
        color: [0.0; 4],
        width_px: 0.0,
    });
    GlyphInstance {
        anchor: label.anchor.as_vec3().into(),
        size,
        min: [0.0; 2],
        extent: [0.0; 2],
        offset: [label.offset_px[0], -label.offset_px[1]],
        clamp_px,
        color: style.color,
        halo: halo.color,
        atlas: [0; 4],
        halo_px: halo.width_px,
        flags: flags | if visible { 0 } else { HIDDEN },
    }
}

//radians of surface per em that make the text box's diagonal span the diameter of the clearance circle, so the whole box stays inside it
fn fit_em_rad(clearance: f64, box_em: Vec2) -> f64 {
    2.0 * clearance / (box_em.length() as f64).max(1e-6)
}

//where a label would draw in this view, as (left, top, right, bottom) logical pixels, or None where it is hidden: behind the globe or off the map, transparent, fitted outside its size bounds, or wholly off screen. max_fit_px_per_rad is the screen's, which hides a fitted label too small at any scale on it before it is projected
fn label_rect(screen: &Screen, max_fit_px_per_rad: f64, label: &Label, sizing: Sizing, box_em: Vec2, size: DVec2) -> Option<[f64; 4]> {
    let style = &label.style;
    if style.color[3] <= 0.0 && style.halo.is_none_or(|h| h.color[3] <= 0.0) {
        return None;
    }
    if let Sizing::Fit { clearance, min_px, .. } = sizing
        && fit_em_rad(clearance, box_em) * max_fit_px_per_rad < min_px as f64
    {
        return None;
    }
    let c = screen.project_on_map(label.anchor)? + DVec2::from(label.offset_px.map(|v| v as f64));
    let on_screen = |half: DVec2| c.x + half.x >= 0.0 && c.x - half.x <= size.x && c.y + half.y >= 0.0 && c.y - half.y <= size.y;
    //a label whose largest rect is off screen is hidden at any size, which spares finding its fitted size
    let max_px = match sizing {
        Sizing::Px => style.size_px,
        Sizing::Fit { max_px, .. } => max_px,
    };
    if !on_screen(box_em.as_dvec2() * max_px as f64 * 0.5 + style.halo.map_or(0.0, |h| h.width_px as f64)) {
        return None;
    }
    let em = match sizing {
        Sizing::Px => style.size_px as f64,
        Sizing::Fit {
            clearance,
            min_px,
            max_px,
            hide_above,
        } => {
            let (north, east) = screen.local_scales(label.anchor);
            let em = fit_em_rad(clearance, box_em) * north.min(east);
            if em < min_px as f64 || hide_above && em > max_px as f64 {
                return None;
            }
            em.min(max_px as f64)
        }
    };
    if em <= 0.0 {
        return None;
    }
    let halo = style.halo.map_or(0.0, |h| (h.width_px as f64).min(em * (SDF_SPREAD / SDF_EM) as f64));
    let half = box_em.as_dvec2() * em * 0.5 + halo;
    on_screen(half).then_some([c.x - half.x, c.y - half.y, c.x + half.x, c.y + half.y])
}

//a coarse grid over the view of the rects placed so far, so testing a label against them reads only the cells it covers
struct Grid {
    cols: usize,
    rows: usize,
    cells: Vec<Vec<usize>>,
    rects: Vec<[f64; 4]>,
}

impl Grid {
    fn new(size: DVec2) -> Self {
        let (cols, rows) = ((size.x / CELL_PX).ceil().max(1.0) as usize, (size.y / CELL_PX).ceil().max(1.0) as usize);
        Self {
            cols,
            rows,
            cells: vec![Vec::new(); cols * rows],
            rects: Vec::new(),
        }
    }

    //the columns and rows of the cells r covers
    fn span(&self, r: [f64; 4]) -> (Range<usize>, Range<usize>) {
        let col = |x: f64| ((x / CELL_PX).floor().max(0.0) as usize).min(self.cols - 1);
        let row = |y: f64| ((y / CELL_PX).floor().max(0.0) as usize).min(self.rows - 1);
        (col(r[0])..col(r[2]) + 1, row(r[1])..row(r[3]) + 1)
    }

    //place r unless it overlaps a rect already placed
    fn try_place(&mut self, r: [f64; 4]) -> bool {
        let (cols, rows) = self.span(r);
        for y in rows.clone() {
            for c in &self.cells[y * self.cols + cols.start..y * self.cols + cols.end] {
                for &k in c {
                    let o = &self.rects[k];
                    if r[0] < o[2] && o[0] < r[2] && r[1] < o[3] && o[1] < r[3] {
                        return false;
                    }
                }
            }
        }
        let k = self.rects.len();
        self.rects.push(r);
        for y in rows {
            for c in &mut self.cells[y * self.cols + cols.start..y * self.cols + cols.end] {
                c.push(k);
            }
        }
        true
    }
}

//one view's label placement for a frame, over every layer it draws with the set each one realises, in the order they were handed in: the labels that can show (see label_rect), placed greedily by priority, higher first, ties to the later layer and then to the earlier label added, each hidden if it would overlap one placed before it. size is the view's size in logical pixels
pub(crate) fn place(layers: &mut [(&mut LabelGlyphs, &Labels)], screen: &Screen, size: DVec2) {
    let max_fit_px_per_rad = screen.max_fit_px_per_rad();
    let mut candidates = Vec::new();
    for (l, (layer, labels)) in layers.iter().enumerate() {
        for (i, slot) in layer.slots.iter().enumerate() {
            if slot.len == 0 {
                continue;
            }
            let Some(s) = labels.slot(slot.id) else { continue };
            if let Some(rect) = label_rect(screen, max_fit_px_per_rad, s.label, s.sizing, slot.box_em, size) {
                candidates.push(((Reverse(s.label.priority), Reverse(l), s.seq), l, i, rect));
            }
        }
    }
    candidates.sort_unstable_by_key(|c| c.0);
    let mut shown: Vec<Vec<bool>> = layers.iter().map(|(layer, _)| vec![false; layer.slots.len()]).collect();
    let mut grid = Grid::new(size);
    for (_, l, i, rect) in candidates {
        shown[l][i] = grid.try_place(rect);
    }
    for ((layer, _), shown) in layers.iter_mut().zip(shown) {
        for (i, visible) in shown.into_iter().enumerate() {
            layer.set_visible(i, visible);
        }
    }
}

//which groups' membership changed since a view last classified its edges, so their labels' anchors are found again
pub(crate) enum GroupChanges {
    All,
    Some(Vec<u32>),
}

//one view's realisation of a mode's area and group labels: a private Labels set the view keeps in step with the mode, every label fitted around its anchor (an area's pole of inaccessibility, or a group's region anchor over its areas under the view's groups), which the view draws through a layer of its own
#[derive(Default)]
pub(crate) struct ModeLabels {
    pub(crate) store: Labels,
    areas: Vec<Option<LabelId>>,               //per AreaId, its label in the store
    groups: HashMap<u32, LabelId>,             //per labelled group with members, its label in the store
    anchors: HashMap<u32, Option<AreaAnchor>>, //per labelled group, its anchor under the current groups; None for a group with no areas
}

//what a view last took in of a mode's labels: each array's change stamp
#[derive(Clone, Copy, PartialEq)]
pub(crate) struct LabelsSeen {
    pub(crate) areas: u64,
    pub(crate) groups: u64,
}

impl ModeLabels {
    //catch up on the mode's labels: everything when seen is None (another mode or map), else the area labels written since, the group labels set or cleared since, and the labels of the groups whose membership changed. groups is the view's group per AreaId
    pub(crate) fn sync(&mut self, map: &Map, mode: &MapMode, seen: Option<LabelsSeen>, groups: &[u32], changed: GroupChanges) {
        let count = map.areas().len();
        let mut regroup: Vec<u32> = match (seen, changed) {
            (Some(_), GroupChanges::Some(changed)) => changed,
            _ => self.anchors.keys().copied().collect(),
        };
        let Some(seen) = seen else {
            self.store.clear();
            self.areas = vec![None; count];
            self.groups.clear();
            self.anchors.clear();
            for a in 0..count {
                self.sync_area(map, a, mode.area_label(a));
            }
            let labelled: Vec<u32> = mode.group_labels().map(|(g, ..)| g).collect();
            self.sync_groups(map, mode, &labelled, groups);
            return;
        };
        for run in mode.area_label_changes(seen.areas, count) {
            for a in run {
                self.sync_area(map, a, mode.area_label(a));
            }
        }
        if mode.group_labels_stamp() > seen.groups {
            let stale: Vec<u32> = self.groups.keys().copied().filter(|&g| mode.group_label(g).is_none()).collect();
            for g in stale {
                self.anchors.remove(&g);
                if let Some(id) = self.groups.remove(&g) {
                    self.store.remove(id);
                }
            }
            regroup.extend(mode.group_labels().filter(|&(_, _, stamp)| stamp > seen.groups).map(|(g, ..)| g));
        }
        regroup.sort_unstable();
        regroup.dedup();
        regroup.retain(|&g| mode.group_label(g).is_some());
        for g in &regroup {
            self.anchors.remove(g);
        }
        self.sync_groups(map, mode, &regroup, groups);
    }

    fn sync_area(&mut self, map: &Map, a: usize, label: Option<&AreaLabel>) {
        match (label, self.areas[a]) {
            (Some(label), id) => self.areas[a] = Some(upsert(&mut self.store, id, label, map.area_anchor(AreaId(a as u32)))),
            (None, Some(id)) => {
                self.store.remove(id);
                self.areas[a] = None;
            }
            (None, None) => {}
        }
    }

    //label these groups (each labelled on the mode) at their anchors, finding the anchors not cached in one pass over the groups
    fn sync_groups(&mut self, map: &Map, mode: &MapMode, labelled: &[u32], groups: &[u32]) {
        let missing: HashSet<u32> = labelled.iter().copied().filter(|g| !self.anchors.contains_key(g)).collect();
        if !missing.is_empty() {
            let mut members: HashMap<u32, Vec<AreaId>> = missing.iter().map(|&g| (g, Vec::new())).collect();
            for (a, g) in groups.iter().enumerate() {
                if let Some(m) = members.get_mut(g) {
                    m.push(AreaId(a as u32));
                }
            }
            for (g, areas) in members {
                self.anchors.insert(g, map.region_anchor(&areas));
            }
        }
        for &g in labelled {
            let Some(label) = mode.group_label(g) else { continue };
            match self.anchors[&g] {
                Some(anchor) => {
                    let id = upsert(&mut self.store, self.groups.get(&g).copied(), label, anchor);
                    self.groups.insert(g, id);
                }
                None => {
                    if let Some(id) = self.groups.remove(&g) {
                        self.store.remove(id);
                    }
                }
            }
        }
    }
}

//write an area label into the store at its anchor: in place over the label it had, else as a new one
fn upsert(store: &mut Labels, id: Option<LabelId>, label: &AreaLabel, anchor: AreaAnchor) -> LabelId {
    let s = &label.style;
    let style = LabelStyle {
        font: s.font,
        size_px: s.max_px,
        color: s.color,
        halo: s.halo,
    };
    let sizing = Sizing::Fit {
        clearance: anchor.clearance,
        min_px: s.min_px,
        max_px: s.max_px,
        hide_above: s.hide_above_max,
    };
    let Some(id) = id else {
        return store.add_sized(
            Label {
                priority: s.priority,
                ..Label::new(anchor.pos, label.text.clone(), style)
            },
            sizing,
        );
    };
    store.set_text(id, &label.text);
    store.set_style(id, style);
    store.set_anchor(id, anchor.pos);
    store.set_priority(id, s.priority);
    store.set_sizing(id, sizing);
    id
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        Projection, Viewport,
        map::{Area, Edge, EdgeId, MapBuilder, Vertex, VertexId},
        pick::Rect,
        render::{
            fonts::{FontId, tests::atlas_with_font},
            labels::AreaLabelStyle,
        },
        sphere::primitives::lat_lon_to_unit,
    };
    use glam::DVec3;

    const SIZE: DVec2 = DVec2::new(400.0, 300.0);

    fn screen(viewport: &Viewport) -> Screen {
        let rect = Rect {
            min: glam::Vec2::ZERO,
            size: SIZE.as_vec2(),
        };
        Screen::new(rect.size * 0.5, rect, viewport).unwrap()
    }

    fn centred(view: crate::View, span: f64) -> Viewport {
        let mut viewport = Viewport { view, ..Viewport::default() };
        viewport.set_anchor(0.0, 0.0, span);
        viewport.clamp(SIZE.x / SIZE.y);
        viewport
    }

    fn deg(lat: f64, lon: f64) -> DVec3 {
        lat_lon_to_unit(lat.to_radians(), lon.to_radians())
    }

    fn label(font: FontId, at: DVec3, text: &str, priority: i32) -> Label {
        Label {
            priority,
            ..Label::new(at, text, LabelStyle::new(font, 14.0, [1.0; 4]))
        }
    }

    //sync every set and place them all, as a view does
    fn place_all(sets: &[&Labels], glyphs: &mut [LabelGlyphs], atlas: &mut GlyphAtlas, viewport: &Viewport) {
        for (g, set) in glyphs.iter_mut().zip(sets) {
            g.sync(set, atlas);
        }
        let mut layers: Vec<(&mut LabelGlyphs, &Labels)> = glyphs.iter_mut().zip(sets.iter().copied()).collect();
        place(&mut layers, &screen(viewport), SIZE);
    }

    //of two overlapping labels the higher priority shows; on a tie the later set wins, then the earlier label in a set. labels apart all show
    #[test]
    fn placement_shows_the_higher_priority_of_overlapping_labels() {
        let (mut atlas, font) = atlas_with_font();
        let viewport = centred(crate::View::Globe, 1.0);
        let (mut a, mut b) = (Labels::new(), Labels::new());
        let low = a.add(label(font, deg(0.0, 0.0), "Lowtown", 1));
        let high = a.add(label(font, deg(0.0, 0.5), "Hightown", 5));
        let apart = a.add(label(font, deg(20.0, 0.0), "Faraway", 0));
        let first = b.add(label(font, deg(-10.0, 0.0), "First", 0));
        let second = b.add(label(font, deg(-10.0, 0.2), "Second", 0));
        let mut glyphs = [LabelGlyphs::default(), LabelGlyphs::default()];
        place_all(&[&a, &b], &mut glyphs, &mut atlas, &viewport);
        assert!(glyphs[0].visible(high) && !glyphs[0].visible(low) && glyphs[0].visible(apart));
        assert!(
            glyphs[1].visible(first) && !glyphs[1].visible(second),
            "the earlier label in a set wins a tie"
        );
        let mut c = Labels::new();
        let later = c.add(label(font, deg(-10.0, 0.1), "Later", 0));
        let mut glyphs = [LabelGlyphs::default(), LabelGlyphs::default()];
        place_all(&[&b, &c], &mut glyphs, &mut atlas, &viewport);
        assert!(glyphs[1].visible(later) && !glyphs[0].visible(first), "the later set wins a tie");
        a.set_priority(low, 9);
        let mut glyphs = [LabelGlyphs::default()];
        place_all(&[&a], &mut glyphs, &mut atlas, &viewport);
        assert!(
            glyphs[0].visible(low) && !glyphs[0].visible(high),
            "a new priority places on the next frame"
        );
    }

    //a label behind the globe or off screen is hidden (Screen::on_map also hides one past the Mercator map's edge)
    #[test]
    fn placement_hides_what_the_view_cannot_show() {
        let (mut atlas, font) = atlas_with_font();
        let mut set = Labels::new();
        let front = set.add(label(font, deg(0.0, 0.0), "Front", 0));
        let back = set.add(label(font, deg(0.0, 180.0), "Back", 0));
        let east = set.add(label(font, deg(0.0, 60.0), "East", 0));
        let mut glyphs = [LabelGlyphs::default()];
        place_all(&[&set], &mut glyphs, &mut atlas, &centred(crate::View::Globe, 3.0));
        assert!(glyphs[0].visible(front) && !glyphs[0].visible(back));
        place_all(
            &[&set],
            &mut glyphs,
            &mut atlas,
            &centred(crate::View::Flat(Projection::Equirectangular), 0.5),
        );
        assert!(
            glyphs[0].visible(front) && !glyphs[0].visible(east),
            "zoomed in, the east label is off screen"
        );
        assert_eq!(glyphs[0].take_upload(), Upload::Whole, "the first sync uploads everything");
    }

    //a new text rewrites the label's glyphs in place while it has no more than its slot holds, else lays the set out again; a move rewrites only that label's glyphs
    #[test]
    fn a_new_text_rewrites_in_place_while_it_fits() {
        let (mut atlas, font) = atlas_with_font();
        let mut set = Labels::new();
        for k in 0..3 {
            set.add(label(font, deg(10.0 * k as f64, 0.0), "Turn 100", 0)); //7 glyphs each: the space has none
        }
        let counter = set.add(label(font, deg(0.0, 0.0), "Turn 100", 0));
        let mut glyphs = LabelGlyphs::default();
        glyphs.sync(&set, &mut atlas);
        glyphs.take_upload();
        set.set_text(counter, "Turn 99");
        glyphs.sync(&set, &mut atlas);
        let slot = glyphs.slots[glyphs.index[counter] as usize];
        assert_eq!((slot.start, slot.len, slot.capacity), (21, 6, 7));
        assert_eq!(glyphs.instances[27], GlyphInstance::zeroed(), "the spare slot draws nothing");
        assert_eq!(glyphs.take_upload(), Upload::Runs(vec![Range { start: 21, end: 28 }]));
        set.set_text(counter, "Turn 1000");
        glyphs.sync(&set, &mut atlas);
        assert_eq!(glyphs.take_upload(), Upload::Whole);
        assert_eq!(glyphs.slots[3].capacity, 8);
        set.set_anchor(counter, deg(1.0, 0.0));
        glyphs.sync(&set, &mut atlas);
        assert_eq!(glyphs.take_upload(), Upload::Runs(vec![Range { start: 21, end: 29 }]));
        assert!(
            glyphs.instances[21..29]
                .iter()
                .all(|g| g.anchor == <[f32; 3]>::from(deg(1.0, 0.0).as_vec3()))
        );
        assert_eq!(glyphs.take_upload(), Upload::Nothing);
    }

    //a fitted label takes the size its clearance spans on screen, clamped to its maximum, and hides below its minimum or, if asked, above its maximum
    #[test]
    fn fitted_labels_follow_the_zoom_within_their_bounds() {
        let (mut atlas, font) = atlas_with_font();
        let layout = atlas.lay_out(font, "Atlantis");
        let fit = |min_px, max_px, hide_above| Sizing::Fit {
            clearance: 0.1,
            min_px,
            max_px,
            hide_above,
        };
        let viewport = centred(crate::View::Flat(Projection::Equirectangular), 1.0);
        let s = screen(&viewport);
        let (north, east) = s.local_scales(deg(0.0, 0.0));
        let em = fit_em_rad(0.1, layout.size) * north.min(east);
        let label = Label::new(deg(0.0, 0.0), "Atlantis", LabelStyle::new(font, 0.0, [1.0; 4]));
        let width = |sizing| label_rect(&s, s.max_fit_px_per_rad(), &label, sizing, layout.size, SIZE).map(|r| r[2] - r[0]);
        assert!((width(fit(1.0, 1e3, false)).unwrap() - em * layout.size.x as f64).abs() < 1e-6);
        assert!((width(fit(1.0, em as f32 / 2.0, false)).unwrap() - em * layout.size.x as f64 / 2.0).abs() < 1e-3);
        assert_eq!(width(fit(1.0, em as f32 / 2.0, true)), None);
        assert_eq!(width(fit(em as f32 * 2.0, 1e3, false)), None);
    }

    //two disjoint quads, the second larger, with no area around them
    fn two_quads() -> Map {
        let mut b = MapBuilder::default();
        for (q, (lon, half)) in [(-20.0, 4.0), (20.0, 8.0)].into_iter().enumerate() {
            let base = b.vertices.len() as u32;
            for (lat, dlon) in [(-half, -half), (-half, half), (half, half), (half, -half)] {
                b.vertices.push(Vertex {
                    pos: deg(lat, lon + dlon),
                    tag: b.vertices.len() as u64,
                });
            }
            let e = b.edges.len() as u32;
            for k in 0..4 {
                b.edges.push(Edge {
                    v0: VertexId(base + k),
                    v1: VertexId(base + (k + 1) % 4),
                    tag: b.edges.len() as u64,
                });
            }
            b.areas.push(Area {
                cycles: vec![(e..e + 4).map(|i| (EdgeId(i), false)).collect()],
                tag: q as u64,
            });
        }
        b.build()
    }

    //the mirror adds, rewrites and drops the mode's area and group labels, and a group's label moves to its new anchor once its areas change
    #[test]
    fn mode_labels_follow_the_mode_and_the_groups() {
        let (_, font) = atlas_with_font();
        let map = two_quads();
        let (a0, a1) = (AreaId(0), AreaId(1));
        let style = AreaLabelStyle::new(font, [1.0; 4], 6.0, 40.0);
        let mut mode = MapMode::new();
        mode.set_area_label(a0, Some(AreaLabel::new("West", style)));
        mode.set_group_label(7, Some(AreaLabel::new("Realm", style.with_priority(3))));
        let mut mirror = ModeLabels::default();
        let seen = |mode: &MapMode| LabelsSeen {
            areas: mode.area_labels_stamp(),
            groups: mode.group_labels_stamp(),
        };
        mirror.sync(&map, &mode, None, &[7, 0], GroupChanges::All);
        let realm = mirror.groups[&7];
        assert_eq!(mirror.store.len(), 2);
        assert_eq!(mirror.store.get(mirror.areas[0].unwrap()).unwrap().anchor, map.area_anchor(a0).pos);
        assert_eq!(
            mirror.store.get(realm).unwrap().anchor,
            map.area_anchor(a0).pos,
            "the group is area 0 alone"
        );
        assert_eq!(mirror.store.get(realm).unwrap().priority, 3);
        let s = seen(&mode);
        mirror.sync(&map, &mode, Some(s), &[7, 7], GroupChanges::Some(vec![0, 7]));
        assert_eq!(
            mirror.store.get(realm).unwrap().anchor,
            map.area_anchor(a1).pos,
            "the larger quad joined, deeper"
        );
        mode.set_group_label(7, Some(AreaLabel::new("Empire", style)));
        mode.set_area_label(a0, None);
        mode.set_area_label(a1, Some(AreaLabel::new("East", style)));
        mirror.sync(&map, &mode, Some(s), &[7, 7], GroupChanges::Some(vec![]));
        assert_eq!(mirror.store.get(realm).unwrap().text, "Empire", "rewritten in place");
        assert!(mirror.areas[0].is_none() && mirror.areas[1].is_some());
        let s = seen(&mode);
        mode.set_group_label(7, None);
        mirror.sync(&map, &mode, Some(s), &[7, 7], GroupChanges::Some(vec![]));
        assert!(mirror.groups.is_empty() && mirror.store.len() == 1);
        let s = seen(&mode);
        mode.set_group_label(8, Some(AreaLabel::new("Nowhere", style)));
        mirror.sync(&map, &mode, Some(s), &[7, 7], GroupChanges::Some(vec![]));
        assert!(mirror.groups.is_empty(), "a group without areas draws no label");
    }
}
