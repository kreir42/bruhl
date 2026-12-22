use crate::Color;
use crate::{
    map::{AreaId, Map},
    pick::Screen,
    render::{
        MapMode,
        buffer::{GrowableBuffer, join_runs},
        fonts::{GlyphAtlas, SDF_EM, SDF_SPREAD, TextLayout},
        label_trace::{
            Alternates, CURVE_SAMPLES, LINE_POINTS, LabelLine, Placement, Stretch, ViewRoom, WINDOWS, fit_box, fit_profile, may_show, place_name,
            place_on_sphere, segment_at, windowed,
        },
        labels::{
            AreaLabel, Collision, Halo, Label, LabelId, LabelPlace, LabelStyle, Labels, NamesShown, Sizing, SlotView, SurfaceFit, TextSize,
            nearest_on_path,
        },
        marker_layer::{SpriteOrder, Upload},
        markers::{MarkerId, MarkerRef, Markers},
        text::{GlyphInstance, HIDDEN, SIZE_FIT, TURNED, WARPED},
    },
    sphere::primitives::{arc_is_well_defined, dvec, dvecs, exp_map, local_east, polyline_cleaned, slerp, spherical_distance, to_point},
};
use bytemuck::Zeroable;
use glam::{DVec2, DVec3, Vec2};
use slotmap::SecondaryMap;
use std::{
    cmp::Reverse,
    collections::{BTreeMap, HashMap, HashSet},
    f64::consts::{FRAC_1_SQRT_2, FRAC_PI_2, PI, TAU},
    ops::Range,
    sync::Arc,
};
use web_time::Instant; //std's panics on wasm32

const RUN_GAP: usize = 16; //two runs of rewritten glyphs at most this many apart upload as one write, re-sending the unchanged ones between
const CELL_PX: f64 = 64.0; //the placement grid's cell, logical pixels
const PATH_STEP_RAD: f64 = 0.0087; //a path label's path is walked on screen in pieces no longer than this (about half a degree), so its glyphs sit on the arcs it draws
const MAX_PATH_PIECES: usize = 256; //per arc of the path
const PATH_THIN_PX: f64 = 2.0; //a flat path label walks its path thinned to points at least this far apart on screen (at the anchor's local scale), so a dense path costs what its text needs and not every point it was given; a dropped point lies within this of the line walked
const MAX_GLYPH_TURN: f64 = 0.4; //radians a path label's glyph may turn from the one before it: past about this, neighbors' corners meet on the inside of the bend
const PATH_SHIFTS: usize = 12; //places a path label tries either side of its own, half an em apart, when its own bends too sharply
const LAY_TRIES: usize = 4; //times a curved or path label's text is moved back (or a curved one's shrunk) to end within its line, each by what it last ran short
const LAY_MARGIN_PX: f64 = 0.01; //added to each such move, as the chords' cut across the bends changes a little with where the text lies
const REVEAL_MARGIN_PX: f64 = 3.0; //a label hidden last frame shows again only once its boxes clear the ones placed before it by this much
const REVEAL_SIZE: f32 = 1.1; //and only once a fitted or curved label is this many times its least size
const ANCHOR_SLACK: f64 = 1.1; //an area's anchor clearance is searched for to within a small share of its reach, so the true one is taken to be at most this much more
const KEEP_BELOW: f64 = 1.25; //a placed straight name keeps its place, hidden, until its room is this many times smaller than its text needs at its least size, so one dipping under that size comes back where it was
const CAP_SLACK: f64 = 1e-6; //radians past a name's cap a point is still looked up in its areas, far above the map's own probe offset
const SLIDE_BASE: usize = 128; //a fitted name's slides are its places from this index on, past any fallback place's
//how far a straight fitted name covered at its own place slides within its room's box, nearest and largest first, each tried along every SLIDE_DIRS: its em as a share of its own place's (no less than its least size), and its move as a share of the way to the circle's edge
const SLIDE_STEPS: [(f64, f64); 3] = [(1.0, 0.5), (1.0, 1.0), (0.8, 1.0)];
const SLIDE_DIRS: [DVec2; 9] = [
    DVec2::ZERO, //shrunk in place; unmoved at its own size it is its own place, so skipped
    DVec2::new(0.0, -1.0),
    DVec2::new(0.0, 1.0),
    DVec2::new(-1.0, 0.0),
    DVec2::new(1.0, 0.0),
    DVec2::new(-FRAC_1_SQRT_2, -FRAC_1_SQRT_2),
    DVec2::new(FRAC_1_SQRT_2, -FRAC_1_SQRT_2),
    DVec2::new(-FRAC_1_SQRT_2, FRAC_1_SQRT_2),
    DVec2::new(FRAC_1_SQRT_2, FRAC_1_SQRT_2),
];
const SLIDES: usize = SLIDE_STEPS.len() * SLIDE_DIRS.len();
const NORTHWARD_TURN: f64 = 0.26; //radians (15°): painted text along a line this close to a meridian reads northward rather than eastward
const SEARCH_EVERY: u64 = 4; //a placed name looks for a better place afresh once every this many moves of the view, the names taking turns, and otherwise only keeps its own place fitted to the view

//how a label's glyphs are placed: around its anchor on screen, or along its label line or its path, laid on screen by the placement every frame
#[derive(Clone, Copy, Debug, PartialEq)]
enum Kind {
    Point,
    Curved,
    Path,
}

//one label's glyphs in a layer's buffer: capacity instances from start, the first len of them drawn, the rest zeroed, which draw nothing
#[derive(Clone, Copy, Debug)]
struct Slot {
    id: LabelId,
    start: u32,
    capacity: u32,
    len: u32,
    box_em: Vec2, //the text box, em
    gaps: u32,    //between the text's chars, which a curved label's letter spacing widens
    visible: bool,
    candidate: u8, //which of its places (see candidates, or SLIDE_BASE on for a slide) the view last showed it at
    blocked: bool, //whether its own place would have shown there but for a label placed before it
    kind: Kind,
    warped: bool,
    z: i32,
}

//a path label's path cut into pieces of at most PATH_STEP_RAD, the arc length to each of their points, and the point nearest its anchor among them; with the path thinned at coarser steps for walking it zoomed out, finest first, each with at most half the points of the one before
struct PathPoints {
    points: Vec<DVec3>,
    lengths: Vec<f64>,
    anchor: usize,
    thinned: Vec<ThinnedPath>,
}

//a path thinned to points at least step radians apart, cut as PathPoints are, and its point nearest the anchor
struct ThinnedPath {
    step: f64,
    points: Vec<DVec3>,
    anchor: usize,
}

impl PathPoints {
    fn new(path: &[DVec3], anchor: DVec3) -> Self {
        let (points, at) = cut_path(path, anchor);
        let mut thinned = Vec::new();
        let spacing = path.windows(2).map(|w| spherical_distance(w[0], w[1])).sum::<f64>() / (path.len() - 1) as f64;
        let mut steps = vec![];
        let mut step = PATH_STEP_RAD;
        while step > spacing {
            steps.push(step);
            step *= 0.5;
        }
        let mut last = path.len();
        for &step in steps.iter().rev() {
            let thin = thin_path(path, step);
            let arcs = thin.windows(2).all(|w| arc_is_well_defined(w[0], w[1])); //a closed loop smaller than the step thins to its two ends, which coincide
            if arcs && thin.len() * 2 <= last {
                last = thin.len();
                let (points, anchor) = cut_path(&thin, anchor);
                thinned.push(ThinnedPath { step, points, anchor });
            }
        }
        Self {
            lengths: arc_lengths(&points),
            points,
            anchor: at,
            thinned,
        }
    }

    //the coarsest of the path's points whose step draws within PATH_THIN_PX at px_per_rad, and its anchor's index among them
    fn walked(&self, px_per_rad: f64) -> (&[DVec3], usize) {
        self.thinned
            .iter()
            .rev()
            .find(|t| t.step * px_per_rad <= PATH_THIN_PX)
            .map_or((&self.points, self.anchor), |t| (&t.points, t.anchor))
    }
}

//a path cut into pieces of at most PATH_STEP_RAD, with the point on it nearest anchor among them, and that point's index
fn cut_path(path: &[DVec3], anchor: DVec3) -> (Vec<DVec3>, usize) {
    let (nearest, foot) = nearest_on_path(path, anchor);
    let mut points = vec![path[0]];
    let mut at = 0;
    let cut = |points: &mut Vec<DVec3>, a: DVec3, b: DVec3| {
        let pieces = ((spherical_distance(a, b) / PATH_STEP_RAD).ceil() as usize).clamp(1, MAX_PATH_PIECES);
        points.extend((1..=pieces).map(|k| if k == pieces { b } else { slerp(a, b, k as f64 / pieces as f64) }));
    };
    for (i, w) in path.windows(2).enumerate() {
        if i == nearest {
            if spherical_distance(w[0], foot) > 1e-12 {
                cut(&mut points, w[0], foot);
            }
            at = points.len() - 1;
            if spherical_distance(foot, w[1]) > 1e-12 {
                cut(&mut points, foot, w[1]);
            }
        } else {
            cut(&mut points, w[0], w[1]);
        }
    }
    (points, at)
}

//a path's points at least step radians apart, its ends kept: each dropped point lies within step of the line through the ones kept
fn thin_path(path: &[DVec3], step: f64) -> Vec<DVec3> {
    let mut kept = vec![path[0]];
    for &p in &path[1..path.len() - 1] {
        if spherical_distance(*kept.last().unwrap(), p) >= step {
            kept.push(p);
        }
    }
    let last = path[path.len() - 1];
    if kept.len() > 1 && spherical_distance(*kept.last().unwrap(), last) < step {
        kept.pop();
    }
    kept.push(last);
    kept
}

//a Labels set's glyphs for one view, the warped labels' first, each run by z and then in order of addition, patched in place from what changed and from the view's placement each frame: the CPU side of one view's glyph buffer for one set
#[derive(Default)]
pub(crate) struct LabelGlyphs {
    seen: Option<u64>,         //the set's stamp at the last sync
    atlas_layout: Option<u64>, //the glyph atlas layout the glyphs' rects were taken from
    slots: Vec<Slot>,
    index: SecondaryMap<LabelId, u32>,
    instances: Vec<GlyphInstance>,
    middles: Vec<f32>, //per instance, the glyph's middle along its text, em from the text box's center
    chars: Vec<u32>,   //per instance, the index of the glyph's char in the text
    paths: SecondaryMap<LabelId, PathPoints>,
    runs: Vec<Run>, //the instances of each (warped, z) in turn, which draw in a call of their own, so the view can interleave every layer's by z
    whole: bool,    //the next upload sends every instance
    dirty: Vec<usize>, //slots whose glyphs the next upload rewrites
    pub(crate) shown: Vec<ShownLabel>, //the pickable labels the last placement showed, which the view's picks read
}

//a pickable label as the view's last placement showed it: its boxes on screen (left, top, right, bottom, logical pixels from the view's top left), its z, whether it is warped text, the marker it is attached to and its slot, which orders the labels of one z and kind as they draw
pub(crate) struct ShownLabel {
    pub(crate) id: LabelId,
    pub(crate) slot: usize,
    pub(crate) z: i32,
    pub(crate) warped: bool,
    pub(crate) attached: Option<MarkerRef>,
    pub(crate) boxes: Vec<[f64; 4]>,
}

impl LabelGlyphs {
    //the topmost label shown whose boxes cover p (logical pixels from the view's top left), keyed by its z, then flat text over warped, then its slot
    pub(crate) fn hit(&self, p: DVec2) -> Option<((i32, bool, usize), &ShownLabel)> {
        self.shown
            .iter()
            .filter(|l| l.boxes.iter().any(|b| b[0] <= p.x && p.x <= b[2] && b[1] <= p.y && p.y <= b[3]))
            .map(|l| ((l.z, !l.warped, l.slot), l))
            .max_by_key(|(key, _)| *key)
    }
}

//one run of a layer's instances: the warped or flat labels of one z
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Run {
    pub(crate) warped: bool,
    pub(crate) z: i32,
    pub(crate) range: Range<u32>,
}

//one view's GPU realization of one Labels set: its glyphs and the buffer they upload to once per frame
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

    //the warped or the flat glyphs' runs, by z
    pub(crate) fn runs(&self, warped: bool) -> impl Iterator<Item = &Run> {
        self.glyphs.runs.iter().filter(move |r| r.warped == warped)
    }
}

//a label laid out: its glyph instances with each one's middle and char index, its text box, the gaps between its chars and how it is placed
struct LaidOut {
    glyphs: Vec<(GlyphInstance, f32, u32)>,
    box_em: Vec2,
    gaps: u32,
    kind: Kind,
    warped: bool,
}

impl LabelGlyphs {
    //catch up on the set from the stamp last seen: an add or a removal, or a glyph atlas whose glyphs moved, lays every label out again, otherwise only the labels stamped since are rewritten, laid out again if their text or font changed or they are curved or follow a path. laying out may repack the atlas, which leaves every layer's rects stale, this one's too: it keeps the layout it began under, so the view syncs its layers until the atlas holds still
    pub(crate) fn sync(&mut self, labels: &Labels, glyphs: &mut GlyphAtlas) {
        let layout = glyphs.layout();
        let incremental = self.seen.filter(|&s| self.atlas_layout == Some(layout) && labels.layout() <= s);
        match incremental {
            Some(seen) if labels.stamp() <= seen => {}
            Some(seen) => {
                if !self.patch(labels, glyphs, seen) {
                    self.rebuild(labels, glyphs);
                }
            }
            None => self.rebuild(labels, glyphs),
        }
        self.atlas_layout = Some(layout);
        self.seen = Some(labels.stamp());
    }

    //rewrite the labels stamped since seen in place; false when a new text has more glyphs than its slot holds, or a label turns warped or flat or takes a new z, which moves it to another run
    fn patch(&mut self, labels: &Labels, glyphs: &mut GlyphAtlas, seen: u64) -> bool {
        for s in labels.slots().filter(|s| s.stamp > seen) {
            let i = self.index[s.id] as usize;
            let slot = &mut self.slots[i];
            if slot.warped != s.label.style.is_warped() || slot.z != s.label.z {
                return false;
            }
            let range = slot.start as usize..(slot.start + slot.capacity) as usize;
            if s.shape > seen || slot.kind != Kind::Point || s.label.path.is_some() || matches!(s.sizing, Sizing::Curve { .. }) {
                let laid = lay_out(&s, glyphs, slot.visible);
                if laid.glyphs.len() > slot.capacity as usize {
                    return false;
                }
                for (k, inst) in self.instances[range.clone()].iter_mut().enumerate() {
                    *inst = laid.glyphs.get(k).map_or(GlyphInstance::zeroed(), |g| g.0);
                }
                for (k, middle) in self.middles[range.clone()].iter_mut().enumerate() {
                    *middle = laid.glyphs.get(k).map_or(0.0, |g| g.1);
                }
                for (k, c) in self.chars[range].iter_mut().enumerate() {
                    *c = laid.glyphs.get(k).map_or(0, |g| g.2);
                }
                (slot.len, slot.box_em, slot.gaps, slot.kind) = (laid.glyphs.len() as u32, laid.box_em, laid.gaps, laid.kind);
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
            self.sync_path(&s);
            self.dirty.push(i);
        }
        true
    }

    //lay every label out again, the warped ones first, each run by z and then in order of addition, each slot as long as its text; a label keeps whether the view placed it, where, and whether it was blocked
    fn rebuild(&mut self, labels: &Labels, glyphs: &mut GlyphAtlas) {
        let mut placed: HashMap<LabelId, (bool, u8, bool)> = self.slots.iter().map(|s| (s.id, (s.visible, s.candidate, s.blocked))).collect();
        let mut order: Vec<_> = labels.slots().collect();
        order.sort_unstable_by_key(|s| (!s.label.style.is_warped(), s.label.z, s.seq));
        self.runs.clear();
        self.slots.clear();
        self.index.clear();
        self.instances.clear();
        self.middles.clear();
        self.chars.clear();
        self.paths.clear();
        for s in order {
            let (visible, candidate, blocked) = placed.remove(&s.id).unwrap_or_default();
            let laid = lay_out(&s, glyphs, visible);
            let start = self.instances.len() as u32;
            let len = laid.glyphs.len() as u32;
            match self.runs.last_mut() {
                Some(run) if run.warped == laid.warped && run.z == s.label.z => run.range.end += len,
                _ => self.runs.push(Run {
                    warped: laid.warped,
                    z: s.label.z,
                    range: start..start + len,
                }),
            }
            for (inst, middle, c) in laid.glyphs {
                self.instances.push(inst);
                self.middles.push(middle);
                self.chars.push(c);
            }
            self.index.insert(s.id, self.slots.len() as u32);
            self.slots.push(Slot {
                id: s.id,
                start,
                capacity: len,
                len,
                box_em: laid.box_em,
                gaps: laid.gaps,
                visible,
                candidate,
                blocked,
                kind: laid.kind,
                warped: laid.warped,
                z: s.label.z,
            });
            self.sync_path(&s);
        }
        self.whole = true;
        self.dirty.clear();
    }

    //a path label's path cut up for the walk on screen, its point nearest the anchor among the pieces, each point with no arc from the one before it left out. one left with a single point has nowhere to go and isn't placed
    fn sync_path(&mut self, s: &SlotView) {
        let path = s.label.path.as_deref().map(|path| polyline_cleaned(dvecs(path)));
        match path {
            Some(path) if path.len() >= 2 => {
                self.paths.insert(s.id, PathPoints::new(&path, dvec(s.label.anchor)));
            }
            _ => {
                self.paths.remove(s.id);
            }
        }
    }

    #[cfg(test)]
    fn visible(&self, id: LabelId) -> bool {
        self.slots[self.index[id] as usize].visible
    }

    //whether the last placement found the label's own place covered by a label placed before it
    pub(crate) fn blocked(&self, id: LabelId) -> bool {
        self.index.get(id).is_some_and(|&i| self.slots[i as usize].blocked)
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

    //move a curved or path label's glyphs to where the placement put them; rewrites them only if one moved
    fn set_line_glyphs(&mut self, i: usize, placed: &[LineGlyph]) {
        let slot = self.slots[i];
        let mut moved = false;
        for (inst, g) in self.instances[slot.start as usize..(slot.start + slot.len) as usize]
            .iter_mut()
            .zip(placed)
        {
            let (anchor, tangent) = (g.anchor.as_vec3().into(), g.tangent.as_vec3().into());
            if inst.anchor != anchor || inst.tangent != tangent || inst.offset != g.offset || inst.size != g.size {
                (inst.anchor, inst.tangent, inst.offset, inst.size) = (anchor, tangent, g.offset, g.size);
                moved = true;
            }
        }
        if moved {
            self.dirty.push(i);
        }
    }

    //move a point label's glyphs to the place the placement showed it at: its anchor (turning warped text to the east there), its shift off it and, fitted, its em fitted to the clearance there; rewrites them only if it moved
    fn set_point_glyphs(&mut self, i: usize, point: PointAt) {
        let slot = self.slots[i];
        let range = slot.start as usize..(slot.start + slot.len) as usize;
        let Some(first) = self.instances.get(slot.start as usize).filter(|_| slot.len > 0) else {
            return;
        };
        let size = point.fit.map_or(first.size, |(clearance, ..)| fit_em_rad(clearance, slot.box_em) as f32);
        let at: [f32; 3] = point.anchor.as_vec3().into();
        let offset = [point.shift.x as f32, -point.shift.y as f32];
        if self.instances[range.clone()]
            .iter()
            .all(|inst| inst.anchor == at && inst.size == size && inst.offset == offset)
        {
            return;
        }
        let tangent = if slot.warped {
            local_east(point.anchor).as_vec3().into()
        } else {
            [0.0; 3]
        };
        for inst in &mut self.instances[range] {
            (inst.anchor, inst.size, inst.tangent, inst.offset) = (at, size, tangent, offset);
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
        let ranges = dirty
            .iter()
            .map(|&i| self.slots[i].start as usize..(self.slots[i].start + self.slots[i].capacity) as usize);
        let runs = join_runs(ranges, RUN_GAP);
        if runs.iter().map(|r| r.len()).sum::<usize>() * 2 > self.instances.len() {
            Upload::Whole
        } else {
            Upload::Runs(runs)
        }
    }
}

//lay a label's text out and build its glyph instances: a curved or path label's each centered on its own middle, to be put on its line by the placement; any other's around its anchor
fn lay_out(s: &SlotView, atlas: &mut GlyphAtlas, visible: bool) -> LaidOut {
    let label = s.label;
    let layout = atlas.lay_out(label.style.font, &label.text);
    let gaps = layout.char_count.saturating_sub(1);
    let kind = match (label.path.is_some(), matches!(s.sizing, Sizing::Curve { .. })) {
        (true, _) => Kind::Path,
        (false, true) => Kind::Curved,
        (false, false) => Kind::Point,
    };
    let warped = label.style.is_warped();
    let base = if kind == Kind::Point {
        base_instance(label, s.sizing, layout.size, visible)
    } else {
        GlyphInstance {
            offset: [0.0; 2],
            flags: if warped { WARPED } else { TURNED } | if visible { 0 } else { HIDDEN },
            ..base_instance(label, &Sizing::Px, layout.size, visible)
        }
    };
    let TextLayout {
        glyphs: quads, chars, size, ..
    } = layout;
    LaidOut {
        glyphs: quads
            .iter()
            .zip(chars)
            .map(|(q, c)| {
                let middle = q.min.x + q.size.x * 0.5;
                let mut inst = base.glyph(q);
                if kind != Kind::Point {
                    inst.min[0] = -q.size.x * 0.5;
                }
                (inst, middle, c)
            })
            .collect(),
        box_em: size,
        gaps,
        kind,
        warped,
    }
}

//a fitted label's clearance and size bounds
fn fitting(sizing: &Sizing) -> Option<(f64, f32, f32, bool)> {
    match *sizing {
        Sizing::Fit {
            clearance,
            min_px,
            max_px,
            hide_above,
            ..
        } => Some((clearance, min_px, max_px, hide_above)),
        Sizing::Px | Sizing::Curve { .. } => None,
    }
}

//where a point label shows at one of its places: its anchor; its text box's center off the anchor on screen (x right, y down; logical pixels on flat text, em on warped text); and, for a fitted one, the clearance there with its size bounds
#[derive(Clone, Copy, Debug)]
struct PointAt {
    anchor: DVec3,
    shift: DVec2,
    fit: Option<(f64, f32, f32, bool)>,
}

//where a point label shows at one of its places (see candidates), anchor being where it shows (SlotView::anchor) and edge its marker's half extents there (SlotView::edge): a fitted one (an area's name) at anchor or an alternate, shifted by its offset; any other at its own place round anchor or a fallback (LabelPlace), its align read off its box (em) at its style's size
fn point_at(label: &Label, anchor: DVec3, sizing: &Sizing, box_em: Vec2, edge: DVec2, candidate: usize) -> PointAt {
    let offset = |offset: [f32; 2]| DVec2::from(offset.map(|v| v as f64));
    match (fitting(sizing), sizing) {
        (Some((clearance, min_px, max_px, hide_above)), Sizing::Fit { alternates, .. }) => {
            let (anchor, clearance) = candidate.checked_sub(1).map_or((anchor, clearance), |k| alternates[k]);
            PointAt {
                anchor,
                shift: offset(label.offset),
                fit: Some((clearance, min_px, max_px, hide_above)),
            }
        }
        _ => {
            let place = candidate
                .checked_sub(1)
                .map_or(LabelPlace::new(label.offset, label.align), |k| label.fallbacks[k]);
            let em = match label.style.size {
                TextSize::Px(px) => px as f64,
                TextSize::Warped { .. } => 1.0,
            };
            //an attached label's offset runs on from its marker's drawn edge: the reach, along it, of the ellipse inscribed in the marker's box (SlotView::edge)
            let dir = offset(place.offset).normalize_or_zero();
            let reach = if dir == DVec2::ZERO || edge.min_element() <= 0.0 {
                0.0
            } else {
                1.0 / (dir / edge).length()
            };
            PointAt {
                anchor,
                shift: offset(place.offset) + dir * reach - offset(place.align) * box_em.as_dvec2() * em * 0.5,
                fit: None,
            }
        }
    }
}

//how many places a label can show at, tried in turn by the placement (a warped label's only while the one before shows but is covered): a fitted point label's own and then its alternates (a flat one tries its slides, from SLIDE_BASE on, between the two; see place); any other point label its own place and then its fallbacks; a flat curved label's line, then its text fitted to each later one of the line's WINDOWS; a warped curved one's stretch, then its alternates (SurfaceFit); any other label its one
fn candidates(s: &SlotView, slot: &Slot) -> usize {
    match (slot.kind, s.sizing) {
        (Kind::Point, Sizing::Fit { alternates, .. }) => 1 + alternates.len(),
        (Kind::Point, _) => 1 + s.label.fallbacks.len(),
        (Kind::Curved, Sizing::Curve { surface: Some(fit), .. }) => 1 + fit.alternates.len(),
        (Kind::Curved, Sizing::Curve { surface: None, .. }) => WINDOWS.len(),
        _ => 1,
    }
}

//a flat label's em size in logical pixels; warped text has none
fn px_size(style: &LabelStyle) -> f32 {
    match style.size {
        TextSize::Px(px) => px,
        TextSize::Warped { .. } => 0.0,
    }
}

//a label's glyph instance with everything but the glyph itself. flat text is sized in pixels or fitted in the shader (SIZE_FIT); warped text in radians, a fitted one's found here, and laid out heading east from its anchor
fn base_instance(label: &Label, sizing: &Sizing, box_em: Vec2, visible: bool) -> GlyphInstance {
    let style = &label.style;
    let (size, flags, clamp_px) = match (style.size, fitting(sizing)) {
        (TextSize::Px(px), None) => (px, 0, [0.0; 2]),
        (TextSize::Px(_), Some((clearance, min_px, max_px, _))) => (fit_em_rad(clearance, box_em) as f32, SIZE_FIT, [min_px, max_px]),
        (TextSize::Warped { em_rad, .. }, None) => (em_rad as f32, WARPED, [0.0; 2]),
        (TextSize::Warped { .. }, Some((clearance, ..))) => (fit_em_rad(clearance, box_em) as f32, WARPED, [0.0; 2]),
    };
    let halo = style.halo.unwrap_or(Halo {
        color: Color::TRANSPARENT,
        width: 0.0,
    });
    let tangent = if flags == WARPED {
        local_east(dvec(label.anchor)).as_vec3().into()
    } else {
        [0.0; 3]
    };
    GlyphInstance {
        anchor: dvec(label.anchor).as_vec3().into(),
        size,
        min: [0.0; 2],
        extent: [0.0; 2],
        offset: {
            let shift = point_at(label, dvec(label.anchor), sizing, box_em, DVec2::ZERO, 0).shift;
            [shift.x as f32, -shift.y as f32]
        },
        clamp_px,
        color: style.color.to_array(),
        halo: halo.color.to_array(),
        atlas: [0; 4],
        halo_px: halo.width,
        flags: flags | if visible { 0 } else { HIDDEN },
        tangent,
    }
}

//radians of surface per em that make the text's fit_box twice the clearance high (a fitted name's clearance is the half height of the largest box of that shape in its room), so the whole box stays inside the room
fn fit_em_rad(clearance: f64, box_em: Vec2) -> f64 {
    2.0 * clearance / fit_box(box_em).y.max(1e-6)
}

//what a view needs to place a label this frame: its boxes on screen (left, top, right, bottom, logical pixels), and for a curved or path label where each glyph draws
struct Footprint {
    boxes: Vec<[f64; 4]>,
    glyphs: Vec<LineGlyph>,
}

//where one of a curved or path label's glyphs draws: its anchor, a point of its line; a tangent there that steps the way the glyph faces on screen; its shift off the anchor along and across the glyph (logical pixels, y up) to its place on its chord; and its em size, logical pixels
#[derive(Clone, Copy, Debug)]
struct LineGlyph {
    anchor: DVec3,
    tangent: DVec3,
    offset: [f32; 2],
    size: f32,
}

//where a label would draw in this view at one of its places (see candidates), or None where it is hidden there: behind the globe or off the map, transparent, fitted outside its size bounds (REVEAL_SIZE times its least for a place it is not shown at now), wholly off screen, or along a path too short on screen for it. a point label is one box, a curved or path label one per glyph; warped text one per glyph, each boxed as projected (warped_point, warped_curved, warped_path). max_fit_px_per_rad is the screen's, which hides a fitted label too small at any scale on it before it is projected
#[allow(clippy::too_many_arguments)]
fn footprint(
    screen: &Screen,
    max_fit_px_per_rad: f64,
    s: &SlotView,
    glyphs: &LabelGlyphs,
    slot: &Slot,
    size: DVec2,
    candidate: usize,
) -> Option<Footprint> {
    let style = &s.label.style;
    let reveal = if slot.visible && slot.candidate as usize == candidate {
        1.0
    } else {
        REVEAL_SIZE
    };
    if style.color.alpha() <= 0.0 && style.halo.is_none_or(|h| h.color.alpha() <= 0.0) {
        return None;
    }
    let range = slot.start as usize..(slot.start + slot.len) as usize;
    let text = LineText {
        instances: &glyphs.instances[range.clone()],
        middles: &glyphs.middles[range.clone()],
        chars: &glyphs.chars[range],
        box_em: slot.box_em,
        gaps: slot.gaps,
    };
    if slot.warped {
        let reveal_px = |min_px: f32| min_px * reveal;
        return match slot.kind {
            Kind::Point => warped_point(
                screen,
                s.label,
                point_at(s.label, s.anchor, s.sizing, slot.box_em, s.edge, candidate),
                &text,
                reveal_px,
            ),
            Kind::Curved => match s.sizing {
                Sizing::Curve {
                    line,
                    surface: Some(surface),
                    min_px,
                    max_px,
                    hide_above,
                } => {
                    let stretch = candidate.checked_sub(1).map_or(surface.stretch, |k| surface.alternates[k]);
                    warped_curved(
                        screen,
                        line,
                        (&surface.lengths, stretch),
                        (reveal_px(*min_px), *max_px, *hide_above),
                        s.label,
                        &text,
                    )
                }
                _ => None,
            },
            Kind::Path => {
                let path = glyphs.paths.get(s.id)?;
                warped_path(screen, path, s.label, &text, reveal_px)
            }
        }
        .and_then(|f| f.shown(size));
    }
    match slot.kind {
        Kind::Point => label_rect(
            screen,
            max_fit_px_per_rad,
            s.label,
            point_at(s.label, s.anchor, s.sizing, slot.box_em, s.edge, candidate),
            slot.box_em,
            size,
            reveal,
        )
        .map(|r| Footprint {
            boxes: vec![r],
            glyphs: Vec::new(),
        }),
        Kind::Curved => match s.sizing {
            Sizing::Curve {
                line,
                min_px,
                max_px,
                hide_above,
                ..
            } => curved_boxes(
                screen,
                line,
                WINDOWS[candidate],
                (*min_px * reveal, *max_px, *hide_above),
                s.label,
                &text,
                size,
            ),
            _ => None,
        },
        Kind::Path => {
            let path = glyphs.paths.get(s.id)?;
            path_boxes(screen, path, s.label, &text, size)
        }
    }
}

//a point label's rect at one of its places (see point_at), as footprint, a fitted one hidden below reveal times its least size
fn label_rect(
    screen: &Screen,
    max_fit_px_per_rad: f64,
    label: &Label,
    PointAt { anchor, shift, fit }: PointAt,
    box_em: Vec2,
    size: DVec2,
    reveal: f32,
) -> Option<[f64; 4]> {
    let style = &label.style;
    let fit = fit.map(|(clearance, min_px, max_px, hide_above)| (clearance, (min_px * reveal).min(max_px), max_px, hide_above));
    if let Some((clearance, min_px, ..)) = fit
        && fit_em_rad(clearance, box_em) * max_fit_px_per_rad < min_px as f64
    {
        return None;
    }
    let c = screen.project_on_map(anchor)? + shift;
    //a label whose largest rect is off screen is hidden at any size, which spares finding its fitted size
    let max_px = fit.map_or(px_size(style), |f| f.2);
    if !on_screen(c, box_em.as_dvec2() * max_px as f64 * 0.5 + halo_px(style, max_px as f64), size) {
        return None;
    }
    let em = match fit {
        None => px_size(style) as f64,
        Some((clearance, min_px, max_px, hide_above)) => fitted_em(screen, anchor, fit_em_rad(clearance, box_em), min_px, max_px, hide_above)?,
    };
    if em <= 0.0 {
        return None;
    }
    let text = box_em.as_dvec2() * em * 0.5;
    let half = text + halo_px(style, em);
    //an area's name is placed within the view, so one reaching past its edge was placed for an earlier view and waits to be placed again
    let shown = match fit {
        None => on_screen(c, half, size),
        Some(_) => within(c, text, size),
    };
    shown.then_some([c.x - half.x, c.y - half.y, c.x + half.x, c.y + half.y])
}

//a straight fitted label's own place as its slides see it: where its anchor draws (with the label's offset), its em size there and the half extents of its room's box on screen (the largest of its fit_box's shape there), logical pixels, and its least size
struct Slide {
    center: DVec2,
    em: f64,
    room: DVec2,
    min_px: f32,
}

impl Slide {
    //None for a label not fitted, off the map, or hidden past its size bounds (hide_above)
    fn new(screen: &Screen, label: &Label, anchor: DVec3, sizing: &Sizing, box_em: Vec2) -> Option<Self> {
        let (clearance, min_px, max_px, hide_above) = fitting(sizing)?;
        let center = screen.project_on_map(anchor)? + point_at(label, anchor, sizing, box_em, DVec2::ZERO, 0).shift;
        let (north, east) = screen.local_scales(anchor);
        let fit = fit_box(box_em);
        let room = DVec2::new(fit.x / fit.y, 1.0) * clearance * north.min(east);
        let em = fit_em_rad(clearance, box_em) * north.min(east);
        if hide_above && em > max_px as f64 {
            return None;
        }
        Some(Self {
            center,
            em: em.min(max_px as f64),
            room,
            min_px,
        })
    }

    //where slide j draws, its center and em size: its text box shrunk by its step but no smaller than reveal times its least size, then moved along its direction its step's share of the way until its fit_box meets the room's box's edge. None where the label is too small to show even unshrunk, or the slide is its own place or has no room to move a pixel
    fn at(&self, j: usize, box_em: Vec2, reveal: f32) -> Option<(DVec2, f64)> {
        let ((scale, share), dir) = (SLIDE_STEPS[j / SLIDE_DIRS.len()], SLIDE_DIRS[j % SLIDE_DIRS.len()]);
        let least = (self.min_px * reveal) as f64;
        let em = (self.em * scale).max(least);
        if self.em < least || em >= self.em && dir == DVec2::ZERO {
            return None;
        }
        //the farthest t with the fit_box's far side, half + t * |dir|, on the room's
        let slack = self.room - fit_box(box_em) * em * 0.5;
        let reach = |slack: f64, d: f64| if d.abs() > 1e-9 { slack / d.abs() } else { f64::INFINITY };
        let t = reach(slack.x, dir.x).min(reach(slack.y, dir.y)) * share;
        (dir == DVec2::ZERO || t >= 1.0).then(|| (self.center + dir * t, em))
    }

    //slide j's box, as label_rect's, None where it is not on screen whole
    fn footprint(&self, j: usize, style: &LabelStyle, box_em: Vec2, size: DVec2, reveal: f32) -> Option<Footprint> {
        let (c, em) = self.at(j, box_em, reveal)?;
        let text = box_em.as_dvec2() * em * 0.5;
        let half = text + halo_px(style, em);
        within(c, text, size).then(|| Footprint {
            boxes: vec![[c.x - half.x, c.y - half.y, c.x + half.x, c.y + half.y]],
            glyphs: Vec::new(),
        })
    }

    //slide j's place: its anchor on the sphere with the clearance there that fits the text to its em, or None where it draws off the map
    fn point(&self, screen: &Screen, own: PointAt, j: usize, box_em: Vec2, reveal: f32) -> Option<PointAt> {
        let (c, em) = self.at(j, box_em, reveal)?;
        let anchor = screen.surface_to_sphere(screen.screen_to_surface(c - own.shift))?;
        let (north, east) = screen.local_scales(anchor);
        let clearance = em * 0.5 * fit_box(box_em).y / north.min(east).max(1e-12);
        Some(PointAt {
            anchor,
            fit: own.fit.map(|(_, min_px, max_px, hide_above)| (clearance, min_px, max_px, hide_above)),
            ..own
        })
    }
}

//whether the box of these half extents around c reaches the screen
fn on_screen(c: DVec2, half: DVec2, size: DVec2) -> bool {
    c.x + half.x >= 0.0 && c.x - half.x <= size.x && c.y + half.y >= 0.0 && c.y - half.y <= size.y
}

//whether the box of these half extents around c lies on screen, to within a pixel
fn within(c: DVec2, half: DVec2, size: DVec2) -> bool {
    c.x - half.x >= -1.0 && c.x + half.x <= size.x + 1.0 && c.y - half.y >= -1.0 && c.y + half.y <= size.y + 1.0
}

//the halo's reach at this em size, capped at the field's spread as the shader caps it
fn halo_px(style: &LabelStyle, em: f64) -> f64 {
    style.halo.map_or(0.0, |h| (h.width as f64).min(em * (SDF_SPREAD / SDF_EM) as f64))
}

//a fitted em size in logical pixels at p, as text.wgsl finds it: radians per em at the smaller local scale, clamped to max_px, or None below min_px or, with hide_above, past max_px
fn fitted_em(screen: &Screen, p: DVec3, em_rad: f64, min_px: f32, max_px: f32, hide_above: bool) -> Option<f64> {
    let (north, east) = screen.local_scales(p);
    let em = em_rad * north.min(east);
    if em < min_px as f64 || hide_above && em > max_px as f64 {
        return None;
    }
    Some(em.min(max_px as f64))
}

//the box on screen of one glyph centered at c (logical pixels, y down) and turned to dir (y up): its ink's width (its quad less the field's padding) by the text's height, grown by the halo
fn glyph_box(c: DVec2, dir: DVec2, extent_em: f32, height_em: f32, em: f64, halo: f64) -> [f64; 4] {
    let w = ((extent_em - 2.0 * SDF_SPREAD / SDF_EM).max(0.0) as f64 * em * 0.5) + halo;
    let h = height_em as f64 * em * 0.5 + halo;
    let half = DVec2::new(dir.x.abs() * w + dir.y.abs() * h, dir.y.abs() * w + dir.x.abs() * h);
    [c.x - half.x, c.y - half.y, c.x + half.x, c.y + half.y]
}

//a curved or path label's text as its instances hold it: each glyph's middle (em from the text box's center, before any letter spacing) and the index of its char, the text box and the gaps between its chars
struct LineText<'a> {
    instances: &'a [GlyphInstance],
    middles: &'a [f32],
    chars: &'a [u32],
    box_em: Vec2,
    gaps: u32,
}

impl LineText<'_> {
    //the text spaced out by tracking em per gap, em from its left end: each glyph's middle, the bounds of the glyphs' shares of it (each from halfway to the glyph before to halfway to the one after, the first and last out to the text box's ends), and its width
    fn cells(&self, tracking: f64) -> (Vec<f64>, Vec<f64>, f64) {
        let width = self.box_em.x as f64 + self.gaps as f64 * tracking;
        let middles: Vec<f64> = self
            .middles
            .iter()
            .zip(self.chars)
            .map(|(&m, &c)| m as f64 + (c as f64 - self.gaps as f64 * 0.5) * tracking + width * 0.5)
            .collect();
        let mut bounds = Vec::with_capacity(middles.len() + 1);
        bounds.push(0.0);
        bounds.extend(middles.windows(2).map(|w| (w[0] + w[1]) * 0.5));
        bounds.push(width);
        (middles, bounds, width)
    }
}

//a curved label's glyph boxes and places this frame, laid along its line as drawn on screen, every glyph at one size: the room at each of the line's samples is its clearance across the line on screen (the clearance times the screen's scale across it there), held to the distance to the view's edge, nothing behind the globe or off the map, and none outside this one of its WINDOWS. the text is fitted to that room by fit_profile, in logical pixels up to max_px (or, with hide_above, any size, hidden past max_px), hidden below min_px; it reads left to right, so it runs backwards along a line heading left there, and is laid as a path label's is, hidden where a glyph would turn more than MAX_GLYPH_TURN
fn curved_boxes(
    screen: &Screen,
    line: &LabelLine,
    window: (f64, f64),
    (min_px, max_px, hide_above): (f32, f32, bool),
    label: &Label,
    text: &LineText,
    size: DVec2,
) -> Option<Footprint> {
    let n = LINE_POINTS;
    let mut points: Vec<LinePoint> = Vec::with_capacity(n);
    for &p in &line.points {
        let at = screen.surface_near(p, points.last().map(|q| q.at));
        points.push(LinePoint { at, p });
    }
    let mut lengths = Vec::with_capacity(n);
    lengths.push(0.0);
    for w in points.windows(2) {
        lengths.push(lengths.last().unwrap() + (w[1].at - w[0].at).length());
    }
    let at: Vec<f64> = (0..CURVE_SAMPLES).map(|i| lengths[2 * i]).collect();
    let room: Vec<f64> = (0..CURVE_SAMPLES)
        .map(|i| {
            let LinePoint { at, p } = points[2 * i];
            if screen.project_on_map(p).is_none() {
                return -1.0;
            }
            let q = screen.surface_to_screen(at);
            let edge = q.x.min(q.y).min(size.x - q.x).min(size.y - q.y);
            (line.clearance[i] * screen.step_px(p, line.across[i])).min(edge)
        })
        .collect();
    let room = if window == WINDOWS[0] { room } else { windowed(&room, window) };
    let max_em = if hide_above { f64::INFINITY } else { max_px as f64 };
    let mut stretch = fit_profile(&at, &room, text.box_em.as_dvec2(), text.gaps as usize, max_em)?;
    if stretch.em < min_px as f64 || stretch.em > max_px as f64 {
        return None;
    }
    let x_at = |d: f64| {
        let (k, t) = segment_at(&lengths, |&l| l, d);
        points[k].at.x + t * (points[k + 1].at.x - points[k].at.x)
    };
    if x_at(stretch.to) < x_at(stretch.from) {
        let total = lengths[n - 1];
        points.reverse();
        stretch = Stretch {
            from: total - stretch.to,
            to: total - stretch.from,
            ..stretch
        };
    }
    let line = ScreenLine::new(points, 0.0);
    let (middles, bounds, width) = text.cells(stretch.tracking);
    let from = stretch.middle() - width * stretch.em * 0.5;
    let (placed, em) = line.lay_fitted(from, &middles, &bounds, stretch.em, min_px as f64)?;
    line.footprint(screen, placed, label, text, em).shown(size)
}

//one point of a path label's walk on screen: how far along it, in logical pixels from the anchor, where (surface_point coordinates, y up) and which of the path's points
#[derive(Clone, Copy)]
struct Step {
    along: f64,
    at: DVec2,
    point: usize,
}

//a place on a ScreenLine: the segment from its kth point, and how far along that segment
#[derive(Clone, Copy)]
struct LinePos {
    k: usize,
    t: f64,
}

//glyphs laid along a line by ScreenLine::lay: each one's center on screen, the way it faces (y up) and its place on the line
type Laid = Vec<(DVec2, DVec2, LinePos)>;

//why ScreenLine::lay could not lay a text: it ran this many logical pixels past the line's end, as far as its glyphs' shares measure, or a glyph turned more than MAX_GLYPH_TURN from the one before
#[derive(Clone, Copy, Debug, PartialEq)]
enum Unlaid {
    End(f64),
    Turn,
}

//one point of a line glyphs are laid along: where it draws (surface_point coordinates, y up), and the point of the sphere it is
#[derive(Clone, Copy)]
struct LinePoint {
    at: DVec2,
    p: DVec3,
}

//a line on screen, in reading order, that a curved or path label's glyphs are laid along: its points, the line the glyphs' middles sit on (the points moved down off it, to the right of the way it reads) and the length along that to each point
struct ScreenLine {
    points: Vec<LinePoint>,
    line: Vec<DVec2>,
    lengths: Vec<f64>,
}

impl ScreenLine {
    //at least two points
    fn new(points: Vec<LinePoint>, down: f64) -> Self {
        let n = points.len();
        let line: Vec<DVec2> = (0..n)
            .map(|k| {
                let d = (points[(k + 1).min(n - 1)].at - points[k.saturating_sub(1)].at).normalize_or_zero();
                points[k].at + DVec2::new(d.y, -d.x) * down
            })
            .collect();
        let mut lengths = Vec::with_capacity(n);
        lengths.push(0.0);
        for w in line.windows(2) {
            lengths.push(lengths.last().unwrap() + (w[1] - w[0]).length());
        }
        Self { points, line, lengths }
    }

    fn total(&self) -> f64 {
        self.lengths[self.lengths.len() - 1]
    }

    fn length_at(&self, p: LinePos) -> f64 {
        self.lengths[p.k] + p.t * (self.lengths[p.k + 1] - self.lengths[p.k])
    }

    fn pos_at(&self, d: f64) -> LinePos {
        let (k, t) = segment_at(&self.lengths, |&l| l, d);
        LinePos { k, t }
    }

    fn point_at(&self, p: LinePos) -> DVec2 {
        self.line[p.k].lerp(self.line[p.k + 1], p.t)
    }

    //the first place on the line past from at a straight distance len from it, scanning on from from's segment
    fn reach_from(&self, from: LinePos, len: f64) -> Option<LinePos> {
        let origin = self.point_at(from);
        for k in from.k..self.line.len() - 1 {
            let (t0, b) = (if k == from.k { from.t } else { 0.0 }, self.line[k + 1]);
            if (b - origin).length() < len {
                continue;
            }
            let a = self.line[k].lerp(b, t0);
            let (d, e) = (b - a, a - origin);
            let dd = d.length_squared();
            if dd <= 0.0 {
                continue;
            }
            let ed = e.dot(d);
            let u = ((-ed + (ed * ed - dd * (e.length_squared() - len * len)).max(0.0).sqrt()) / dd).clamp(0.0, 1.0);
            return Some(LinePos { k, t: t0 + u * (1.0 - t0) });
        }
        None
    }

    //the glyphs laid from from along the line at em logical pixels per em, given their middles and the bounds of their shares (em from the text's left end, as LineText::cells): each spans a chord of the line as long as its share, from where the glyph before it ends, so neighbors meet on the line however it bends, its middle on the chord as on its share. each glyph's center on screen, the way it faces (y up) and its place on the line; or why it could not be laid
    fn lay(&self, from: f64, middles: &[f64], bounds: &[f64], em: f64) -> Result<Laid, Unlaid> {
        let mut pos = self.pos_at(from.max(0.0));
        let mut placed = Vec::with_capacity(middles.len());
        let mut prev_dir: Option<DVec2> = None;
        for (i, &m) in middles.iter().enumerate() {
            let share = (bounds[i + 1] - bounds[i]).max(0.0);
            let Some(next) = self.reach_from(pos, (share * em).max(1e-6)) else {
                let reach = (self.line[self.line.len() - 1] - self.point_at(pos)).length();
                return Err(Unlaid::End(share * em - reach + (bounds[middles.len()] - bounds[i + 1]) * em));
            };
            let (a, b) = (self.point_at(pos), self.point_at(next));
            let dir = (b - a).normalize_or(prev_dir.unwrap_or(DVec2::X));
            if prev_dir.is_some_and(|p| p.perp_dot(dir).atan2(p.dot(dir)).abs() > MAX_GLYPH_TURN) {
                return Err(Unlaid::Turn);
            }
            let frac = ((m - bounds[i]) / share.max(1e-9)).clamp(0.0, 1.0);
            let center = a.lerp(b, frac);
            let (la, lb) = (self.length_at(pos), self.length_at(next));
            placed.push((center, dir, self.pos_at(la + frac * (lb - la))));
            prev_dir = Some(dir);
            pos = next;
        }
        Ok(placed)
    }

    //the text laid as lay does from from, moved back by what it runs short past the line's end, or where it is longer than the whole line, from its start at the em that fits it: its glyphs' chords cut the line's bends, so a text as long as the stretch it was fitted to runs a little past that stretch's end. the glyphs and their em; None where a glyph turns too far or the text would shrink below min_em
    fn lay_fitted(&self, mut from: f64, middles: &[f64], bounds: &[f64], mut em: f64, min_em: f64) -> Option<(Laid, f64)> {
        for _ in 0..LAY_TRIES {
            match self.lay(from, middles, bounds, em) {
                Ok(placed) => return Some((placed, em)),
                Err(Unlaid::Turn) => return None,
                Err(Unlaid::End(short)) => {
                    let short = short.max(0.0) + LAY_MARGIN_PX;
                    if from >= short {
                        from -= short;
                    } else {
                        em *= self.total() / (self.total() - from + short);
                        from = 0.0;
                        if em < min_em {
                            return None;
                        }
                    }
                }
            }
        }
        None
    }

    //the boxes and places of glyphs laid by lay, at em logical pixels per em: each anchored at its place's point of the sphere, its tangent there turned to the way it faces, and shifted to its center
    fn footprint(&self, screen: &Screen, placed: Laid, label: &Label, text: &LineText, em: f64) -> Footprint {
        let halo = halo_px(&label.style, em);
        let mut footprint = Footprint {
            boxes: Vec::with_capacity(placed.len()),
            glyphs: Vec::with_capacity(placed.len()),
        };
        for (inst, (center, dir, pos)) in text.instances.iter().zip(placed) {
            let (a, b) = (self.points[pos.k], self.points[pos.k + 1]);
            let anchor = slerp(a.p, b.p, pos.t);
            let shift = center - screen.surface_near(anchor, Some(a.at));
            let tangent = screen.tangent_toward(anchor, dir).unwrap_or_else(|| {
                let chord = b.p - a.p;
                (chord - anchor * anchor.dot(chord)).normalize_or_zero()
            });
            footprint
                .boxes
                .push(glyph_box(screen.surface_to_screen(center), dir, inst.extent[0], text.box_em.y, em, halo));
            footprint.glyphs.push(LineGlyph {
                anchor,
                tangent,
                offset: [shift.dot(dir) as f32, shift.dot(dir.perp()) as f32],
                size: em as f32,
            });
        }
        footprint
    }
}

impl Footprint {
    //the footprint while any of its boxes reaches the screen
    fn shown(self, size: DVec2) -> Option<Self> {
        self.boxes
            .iter()
            .any(|b| {
                on_screen(
                    DVec2::new(b[0] + b[2], b[1] + b[3]) * 0.5,
                    DVec2::new(b[2] - b[0], b[3] - b[1]) * 0.5,
                    size,
                )
            })
            .then_some(self)
    }
}

//a path label's glyph boxes and places this frame, laid along the path on screen at the style's size. the walk runs both ways from the anchor over the path's visible points (thinned to PATH_THIN_PX on screen), far enough to hold the text even shifted to one side, and reads left to right, so it runs backwards along a path heading left; offset[1] moves the line the glyphs' middles sit on down off it. the text centers on the anchor moved offset[0] along, shifted back within the line if that leaves it short, and is laid by ScreenLine::lay_fitted at its own size (moved back where it runs a little past the line's end); where that fails on a glyph turning too far, the text tries places up to PATH_SHIFTS half ems either side along the line, nearest first, and hides if none is straight enough
fn path_boxes(screen: &Screen, path: &PathPoints, label: &Label, text: &LineText, size: DVec2) -> Option<Footprint> {
    let em = px_size(&label.style) as f64;
    let width = text.box_em.x as f64 * em;
    let along = label.offset[0] as f64;
    let shift = 0.5 * em;
    let reach = width + 2.0 * along.abs() + PATH_SHIFTS as f64 * shift;
    let (points, anchor) = path.walked(screen.local_px_per_rad(path.points[path.anchor]));
    screen.project_on_map(points[anchor])?;
    let start = Step {
        along: 0.0,
        at: screen.surface_near(points[anchor], None),
        point: anchor,
    };
    let mut walk = vec![start];
    for forward in [true, false] {
        let mut prev = start;
        let mut next = anchor;
        while prev.along.abs() < reach {
            next = match (forward, next) {
                (true, n) if n + 1 < points.len() => n + 1,
                (false, n) if n > 0 => n - 1,
                _ => break,
            };
            if screen.project_on_map(points[next]).is_none() {
                break;
            }
            let at = screen.surface_near(points[next], Some(prev.at));
            let step = (at - prev.at).length();
            prev = Step {
                along: prev.along + if forward { step } else { -step },
                at,
                point: next,
            };
            walk.push(prev);
        }
    }
    walk.sort_unstable_by(|a, b| a.along.total_cmp(&b.along).then(a.point.cmp(&b.point)));
    let (lo, hi) = (walk.first()?.along, walk.last()?.along);
    if walk.len() < 2 || hi - lo < width {
        return None;
    }
    //the walk at a distance along it on screen, and where along the walk that falls
    let walk_at = |d: f64| {
        let (k, t) = segment_at(&walk, |s| s.along, d);
        (walk[k].at.lerp(walk[k + 1].at, t), LinePos { k, t })
    };
    let middle = along.clamp(lo + width * 0.5, hi - width * 0.5);
    let backwards = walk_at(middle + width * 0.5).0.x < walk_at(middle - width * 0.5).0.x;
    let (_, mid_pos) = walk_at(middle);
    let n = walk.len();
    let mid_pos = if backwards {
        walk.reverse();
        LinePos {
            k: n - 2 - mid_pos.k,
            t: 1.0 - mid_pos.t,
        }
    } else {
        mid_pos
    };
    let line = ScreenLine::new(
        walk.iter()
            .map(|s| LinePoint {
                at: s.at,
                p: points[s.point],
            })
            .collect(),
        label.offset[1] as f64,
    );
    let (middles, bounds, _) = text.cells(0.0);
    let total = line.total();
    let preferred = (line.length_at(mid_pos) - width * 0.5).clamp(0.0, (total - width).max(0.0));
    let placed = (0..=2 * PATH_SHIFTS)
        .map(|j| preferred + shift * j.div_ceil(2) as f64 * if j % 2 == 1 { -1.0 } else { 1.0 })
        .filter(|&from| (0.0..=total - width).contains(&from))
        .find_map(|from| line.lay_fitted(from, &middles, &bounds, em, em))?
        .0;
    line.footprint(screen, placed, label, text, em).shown(size)
}

//a warped label's halo, em, capped at the field's spread as text.wgsl caps it
fn warped_halo(style: &LabelStyle) -> f64 {
    style.halo.map_or(0.0, |h| (h.width as f64).clamp(0.0, (SDF_SPREAD / SDF_EM) as f64))
}

//the box on screen round one warped glyph as text.wgsl draws it: its ink's width (its quad less the field's padding) by the text's height, both grown by the halo, laid out in the tangent plane at anchor (x along tangent, shifted by offset, em) at em_rad radians per em, sampled at its corners, edge middles and center, each walked onto the sphere and projected. only the samples on the drawn map count, so a glyph across the globe's limb or the Mercator map's edge is boxed up to it; None where no sample is on it
#[allow(clippy::too_many_arguments)]
fn warped_glyph_box(
    screen: &Screen,
    anchor: DVec3,
    tangent: DVec3,
    inst: &GlyphInstance,
    offset: DVec2,
    height_em: f32,
    em_rad: f64,
    halo_em: f64,
) -> Option<[f64; 4]> {
    let pad = (SDF_SPREAD / SDF_EM) as f64;
    let (x0, x1) = (inst.min[0] as f64 + pad - halo_em, (inst.min[0] + inst.extent[0]) as f64 - pad + halo_em);
    let half = height_em as f64 * 0.5 + halo_em;
    let start = screen.surface_near(anchor, None);
    let (mut lo, mut hi) = (DVec2::INFINITY, DVec2::NEG_INFINITY);
    for i in 0..3 {
        for j in 0..3 {
            let at = DVec2::new(x0 + (x1 - x0) * 0.5 * i as f64, half * (j as f64 - 1.0)) + offset;
            let p = exp_map(anchor, tangent, at * em_rad);
            if screen.project_on_map(p).is_none() {
                continue;
            }
            let q = screen.surface_to_screen(screen.surface_near(p, Some(start)));
            (lo, hi) = (lo.min(q), hi.max(q));
        }
    }
    (lo.x <= hi.x).then_some([lo.x, lo.y, hi.x, hi.y])
}

//a warped point label's glyph boxes this frame at one of its places (see point_at), each glyph boxed as drawn, none past a cap round the anchor holding the text that cannot show (label_trace::may_show), nor below its least size or (a warped name with hide_above_max) past its largest, its em measured at the larger local scale at its anchor. a name fitted to its area (Sizing::Fit) takes the em that makes its fit_box twice its clearance high, as a flat one does, but on the surface
fn warped_point(
    screen: &Screen,
    label: &Label,
    PointAt { anchor, shift, fit }: PointAt,
    text: &LineText,
    reveal_px: impl Fn(f32) -> f32,
) -> Option<Footprint> {
    let (em_rad, min_px, max_px) = match (label.style.size, fit) {
        (_, Some((clearance, min_px, max_px, hide_above))) => (fit_em_rad(clearance, text.box_em), min_px, hide_above.then_some(max_px)),
        (TextSize::Warped { em_rad, min_px }, None) => (em_rad, min_px, None),
        (TextSize::Px(_), None) => return None,
    };
    let halo = warped_halo(&label.style);
    let offset = DVec2::new(shift.x, -shift.y);
    let reach = ((text.box_em.as_dvec2() * 0.5 + halo).length() + offset.length()) * em_rad;
    if em_rad <= 0.0 || !may_show(screen, (anchor, reach), 0.0) {
        return None;
    }
    let em_px = em_rad * screen.local_px_per_rad(anchor);
    if em_px < reveal_px(min_px) as f64 || max_px.is_some_and(|m| em_px > m as f64) {
        return None;
    }
    let tangent = local_east(anchor);
    let boxes = text
        .instances
        .iter()
        .filter_map(|inst| warped_glyph_box(screen, anchor, tangent, inst, offset, text.box_em.y, em_rad, halo))
        .collect();
    Some(Footprint { boxes, glyphs: Vec::new() })
}

//the arc length along a polyline of the sphere to each of its points
fn arc_lengths(points: &[DVec3]) -> Vec<f64> {
    let mut lengths = Vec::with_capacity(points.len());
    lengths.push(0.0);
    for w in points.windows(2) {
        lengths.push(lengths.last().unwrap() + spherical_distance(w[0], w[1]));
    }
    lengths
}

//the point d radians along a polyline of the sphere with these arc lengths, held to its ends
fn point_along(points: &[DVec3], lengths: &[f64], d: f64) -> DVec3 {
    let (k, t) = segment_at(lengths, |&l| l, d);
    slerp(points[k], points[k + 1], t)
}

//whether text painted along the surface from first to last, through middle, should be laid the other way to read as a map's lettering: eastward, so its top (to the left of the way it reads) leans north, or along a line within NORTHWARD_TURN of a meridian, where its top would lean east or west, northward, from bottom to top
fn north_up_reversed(first: DVec3, middle: DVec3, last: DVec3) -> bool {
    let east = local_east(middle);
    let north = middle.cross(east);
    let (e, n) = ((last - first).dot(east), (last - first).dot(north));
    if e.abs() > n.abs() * NORTHWARD_TURN.tan() { e < 0.0 } else { n < 0.0 }
}

//a warped curved or path label's glyphs laid along a polyline of the sphere (its points and the arc length to each) from `from` radians along it, at em_rad radians per em, given their middles and the bounds of their shares (em from the text's left end, as LineText::cells; width em in all): each spans the great-circle chord between the points its share's ends fall on along the line, so neighbors meet on the line however it bends, its middle on the chord as on its share, and faces along it, shifted down_em off the line (to the right of the way it reads). the text is painted on the map, so it reads with its top toward north in every view, as a map's lettering does: where that would run it the other way, it is laid along the line reversed (north_up_reversed). the glyphs' boxes are as drawn (warped_glyph_box)
#[allow(clippy::too_many_arguments)]
fn lay_warped(
    screen: &Screen,
    points: &[DVec3],
    lengths: &[f64],
    from: f64,
    (middles, bounds, width): (&[f64], &[f64], f64),
    em_rad: f64,
    down_em: f64,
    label: &Label,
    text: &LineText,
) -> Footprint {
    let total = lengths[lengths.len() - 1];
    let len = width * em_rad;
    let backwards = north_up_reversed(
        point_along(points, lengths, from),
        point_along(points, lengths, from + len * 0.5),
        point_along(points, lengths, from + len),
    );
    let from = if backwards { total - from - len } else { from };
    let at = |d: f64| point_along(points, lengths, if backwards { total - d } else { d });
    let halo = warped_halo(&label.style);
    let offset = DVec2::new(0.0, -down_em);
    let mut footprint = Footprint {
        boxes: Vec::with_capacity(middles.len()),
        glyphs: Vec::with_capacity(middles.len()),
    };
    for (i, (inst, &m)) in text.instances.iter().zip(middles).enumerate() {
        let (a, b) = (from + bounds[i] * em_rad, from + bounds[i + 1] * em_rad);
        let (pa, pb) = (at(a), at(b));
        let share = bounds[i + 1] - bounds[i];
        let frac = if share > 0.0 { ((m - bounds[i]) / share).clamp(0.0, 1.0) } else { 0.5 };
        let (center, chord) = if spherical_distance(pa, pb) > 1e-12 {
            (slerp(pa, pb, frac), pb - pa)
        } else {
            let p = at(a + (m - bounds[i]) * em_rad);
            (p, at(a + 1e-6) - at(a - 1e-6))
        };
        let tangent = (chord - center * center.dot(chord)).try_normalize().unwrap_or_else(|| local_east(center));
        if let Some(b) = warped_glyph_box(screen, center, tangent, inst, offset, text.box_em.y, em_rad, halo) {
            footprint.boxes.push(b);
        }
        footprint.glyphs.push(LineGlyph {
            anchor: center,
            tangent,
            offset: [0.0, -down_em as f32],
            size: em_rad as f32,
        });
    }
    footprint
}

//a warped curved name's glyphs this frame, laid along its line on the surface (the arc length to each of its points given) by one of the stretches fitted to it once (SurfaceFit): its em and letter spacing, hidden below min_px or, with hide_above, past max_px at the larger local scale at the line's middle, and where the cap round the line holding the text cannot show
fn warped_curved(
    screen: &Screen,
    line: &LabelLine,
    (lengths, stretch): (&[f64; LINE_POINTS], Stretch),
    (min_px, max_px, hide_above): (f32, f32, bool),
    label: &Label,
    text: &LineText,
) -> Option<Footprint> {
    let total = lengths[LINE_POINTS - 1];
    if !may_show(screen, (line.middle(), total * 0.5 + stretch.em * text.box_em.y as f64), 0.0) {
        return None;
    }
    let em_px = stretch.em * screen.local_px_per_rad(line.middle());
    if em_px < min_px as f64 || hide_above && em_px > max_px as f64 {
        return None;
    }
    let (middles, bounds, width) = text.cells(stretch.tracking);
    let from = (stretch.middle() - width * stretch.em * 0.5).clamp(0.0, (total - width * stretch.em).max(0.0));
    Some(lay_warped(
        screen,
        &line.points,
        lengths,
        from,
        (&middles, &bounds, width),
        stretch.em,
        0.0,
        label,
        text,
    ))
}

//a warped path label's glyphs this frame, laid along its path on the surface at its em: centered on the path's point nearest its anchor moved offset[0] em along the path (held within it), offset[1] em down off it; hidden below its least size at the larger local scale at the anchor, where the path is shorter than the text, and where the cap round the anchor holding the text cannot show
fn warped_path(screen: &Screen, path: &PathPoints, label: &Label, text: &LineText, reveal_px: impl Fn(f32) -> f32) -> Option<Footprint> {
    let TextSize::Warped { em_rad, min_px } = label.style.size else {
        return None;
    };
    let points = &path.points;
    let anchor = points[path.anchor];
    let [along, down] = label.offset.map(|v| v as f64);
    let (box_em, width) = (text.box_em.as_dvec2(), text.box_em.x as f64 * em_rad);
    if em_rad <= 0.0 || !may_show(screen, (anchor, (box_em.x + box_em.y + along.abs() + down.abs()) * em_rad), 0.0) {
        return None;
    }
    if em_rad * screen.local_px_per_rad(anchor) < reveal_px(min_px) as f64 {
        return None;
    }
    let lengths = &path.lengths;
    let total = lengths[lengths.len() - 1];
    if total < width {
        return None;
    }
    let middle = (lengths[path.anchor] + along * em_rad).clamp(width * 0.5, total - width * 0.5);
    let (middles, bounds, w) = text.cells(0.0);
    Some(lay_warped(
        screen,
        points,
        lengths,
        middle - width * 0.5,
        (&middles, &bounds, w),
        em_rad,
        down,
        label,
        text,
    ))
}

//who placed a rect, for the exemption between a marker and the labels attached to it: the marker itself, or a label attached to that marker (None for one attached to none)
#[derive(Clone, Copy, PartialEq)]
enum Owner {
    Marker(MarkerRef),
    Label(Option<MarkerRef>),
}

impl Owner {
    //whether a rect this owner placed and one other placed may overlap: a marker and a label attached to it
    fn exempt(self, other: Owner) -> bool {
        match (self, other) {
            (Owner::Marker(m), Owner::Label(Some(a))) | (Owner::Label(Some(a)), Owner::Marker(m)) => m == a,
            _ => false,
        }
    }
}

//a coarse grid over the view of the rects placed so far on one z, each with its owner, so testing an item against them reads only the cells it covers
struct Grid {
    cols: usize,
    rows: usize,
    cells: Vec<Vec<usize>>,
    rects: Vec<([f64; 4], Owner)>,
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

    //the columns and rows of the cells r covers, empty where r lies wholly off the grid
    fn span(&self, r: [f64; 4]) -> (Range<usize>, Range<usize>) {
        if r[2] < 0.0 || r[0] >= self.cols as f64 * CELL_PX || r[3] < 0.0 || r[1] >= self.rows as f64 * CELL_PX {
            return (0..0, 0..0);
        }
        let col = |x: f64| ((x / CELL_PX).floor().max(0.0) as usize).min(self.cols - 1);
        let row = |y: f64| ((y / CELL_PX).floor().max(0.0) as usize).min(self.rows - 1);
        (col(r[0])..col(r[2]) + 1, row(r[1])..row(r[3]) + 1)
    }

    //whether r overlaps a rect placed that its owner is not exempt from
    fn overlaps(&self, r: [f64; 4], owner: Owner) -> bool {
        let (cols, rows) = self.span(r);
        rows.into_iter().any(|y| {
            self.cells[y * self.cols + cols.start..y * self.cols + cols.end]
                .iter()
                .flatten()
                .any(|&k| {
                    let (o, other) = &self.rects[k];
                    !owner.exempt(*other) && r[0] < o[2] && o[0] < r[2] && r[1] < o[3] && o[1] < r[3]
                })
        })
    }

    //whether none of rects, grown by margin, overlaps a rect placed that its owner is not exempt from
    fn fits(&self, rects: &[[f64; 4]], margin: f64, owner: Owner) -> bool {
        !rects
            .iter()
            .any(|&r| self.overlaps([r[0] - margin, r[1] - margin, r[2] + margin, r[3] + margin], owner))
    }

    fn insert(&mut self, rects: &[[f64; 4]], owner: Owner) {
        for &r in rects {
            let (cols, rows) = self.span(r);
            if cols.is_empty() || rows.is_empty() {
                continue;
            }
            let k = self.rects.len();
            self.rects.push((r, owner));
            for y in rows {
                for c in &mut self.cells[y * self.cols + cols.start..y * self.cols + cols.end] {
                    c.push(k);
                }
            }
        }
    }

    //place rects unless they overlap one placed before (see fits)
    #[cfg(test)]
    fn try_place(&mut self, rects: &[[f64; 4]], margin: f64, owner: Owner) -> bool {
        let fits = self.fits(rects, margin, owner);
        if fits {
            self.insert(rects, owner);
        }
        fits
    }
}

//whether a rect [left, top, right, bottom] (logical pixels) reaches the view
fn rect_on_screen(r: [f64; 4], size: DVec2) -> bool {
    r[2] >= 0.0 && r[0] <= size.x && r[3] >= 0.0 && r[1] <= size.y
}

//one item of a view's placement: the ith slot of a label layer, or the ith sprite of a marker layer (with its marker's id and screen box)
#[derive(Clone, Copy)]
enum Item {
    Label(usize, usize),
    Marker(usize, usize, MarkerId, [f64; 4]),
}

//the order the hiding items are placed in: higher priority first; ties to markers, then to the later set, then to the earlier added. a label attached to a hiding marker, whatever its collision, comes straight after it, as only then is it known whether the marker shows: those that don't hide first, then by its own set and order
type PlaceKey = (Reverse<i32>, u8, Reverse<usize>, u64, u8, Reverse<usize>, u64);

//one view's placement for a frame, over every label and marker layer it draws, in the order they were handed in (see Collision). an item outside its map scales is hidden first, a label attached to a hidden marker with it; then each z is placed on its own, in a grid made only for a z some hiding item takes: the blocking items' rects first, except those of labels attached to a hiding marker, which wait for it (so an item placed before that marker doesn't keep clear of them), then the hiding items by PlaceKey, each at the first of its places (candidates; a fitted point label also tries its slides, see Slide) where none of its rects overlaps one placed before it, else hidden. a label attached to a marker and that marker ignore each other's rects, and the label hides with the marker, anchored at its position when its set is handed in. a place other than last frame's is taken only once it clears the others by REVEAL_MARGIN_PX, so items don't flicker at the edge of an overlap. a hiding label whose own place is covered and that no slide clears is marked blocked, which asks an area's name for its fallback places (ModeLabels::place_names). a marker that draws nothing (Screen::marker_box) or lies off screen is left shown. size is the view's size in logical pixels
pub(crate) fn place(labels: &mut [(&mut LabelGlyphs, &Labels)], markers: &mut [(&mut SpriteOrder, &Markers)], screen: &Screen, size: DVec2) {
    let max_fit_px_per_rad = screen.max_fit_px_per_rad();
    let rad_per_px = screen.rad_per_px();
    for (layer, _) in labels.iter_mut() {
        layer.shown.clear();
    }
    let mut contested: HashSet<i32> = HashSet::new();
    let mut first: Vec<(i32, Item)> = Vec::new();
    let mut order: Vec<(PlaceKey, i32, Item, bool)> = Vec::new(); //with whether the item hides
    let mut hiding_markers: HashMap<MarkerRef, PlaceKey> = HashMap::new();
    let mut hidden_markers: HashSet<MarkerRef> = HashSet::new(); //the markers hidden this frame, by their scales or, hiding, covered
    let mut marker_boxes: HashMap<MarkerRef, Option<[f64; 4]>> = HashMap::new(); //the boxes the markers draw in this frame (Screen::marker_box), found once for the marker and the labels attached to it
    for (m, (sprites, set)) in markers.iter_mut().enumerate() {
        for (id, marker, (z, seq), _) in set.marker_slots() {
            let i = sprites.slot[id] as usize;
            if !marker.scales.contains(rad_per_px) {
                sprites.set_hidden(i, true);
                hidden_markers.insert(MarkerRef { set: set.id(), id });
                continue;
            }
            match marker.collision {
                Collision::Hide | Collision::Block => {
                    let Some(rect) = screen.marker_box(marker, sprites.instances[i].icon).filter(|&r| rect_on_screen(r, size)) else {
                        sprites.set_hidden(i, false);
                        continue;
                    };
                    let item = Item::Marker(m, i, id, rect);
                    if marker.collision == Collision::Hide {
                        contested.insert(z);
                        let key = (Reverse(marker.priority), 0, Reverse(m), seq, 0, Reverse(0), 0);
                        hiding_markers.insert(MarkerRef { set: set.id(), id }, key);
                        order.push((key, z, item, true));
                    } else {
                        sprites.set_hidden(i, false);
                        first.push((z, item));
                    }
                }
                Collision::Ignore => sprites.set_hidden(i, false),
            }
        }
    }
    for (l, (layer, set)) in labels.iter().enumerate() {
        for (i, slot) in layer.slots.iter().enumerate() {
            if slot.len == 0 {
                continue;
            }
            let Some(s) = set.slot(slot.id) else { continue };
            let (z, item) = (s.label.z, Item::Label(l, i));
            let hides = s.label.collision == Collision::Hide;
            if hides {
                contested.insert(z);
            }
            match s.label.attached.and_then(|a| hiding_markers.get(&a)) {
                Some(&(p, kind, set, seq, ..)) => order.push(((p, kind, set, seq, 1 + hides as u8, Reverse(l), s.seq), z, item, hides)),
                None if hides => order.push(((Reverse(s.label.priority), 1, Reverse(l), s.seq, 0, Reverse(0), 0), z, item, true)),
                None => first.push((z, item)),
            }
        }
    }
    order.sort_unstable_by_key(|c| c.0);
    let mut grids: HashMap<i32, Grid> = HashMap::new();
    let mut shown: Vec<Vec<Option<u8>>> = labels.iter().map(|(layer, _)| vec![None; layer.slots.len()]).collect();
    let ordered = first
        .into_iter()
        .map(|(z, item)| (z, item, false))
        .chain(order.into_iter().map(|(_, z, item, hides)| (z, item, hides)));
    for (z, item, hides) in ordered {
        let grid = if contested.contains(&z) {
            Some(grids.entry(z).or_insert_with(|| Grid::new(size)))
        } else {
            None
        };
        match item {
            Item::Marker(m, i, id, rect) => {
                let Some(grid) = grid else { continue };
                let (sprites, set) = &mut markers[m];
                let owner = Owner::Marker(MarkerRef { set: set.id(), id });
                marker_boxes.insert(MarkerRef { set: set.id(), id }, Some(rect));
                let margin = if sprites.is_hidden(i) { REVEAL_MARGIN_PX } else { 0.0 };
                let fits = !hides || grid.fits(&[rect], margin, owner);
                if fits {
                    grid.insert(&[rect], owner);
                } else {
                    hidden_markers.insert(MarkerRef { set: set.id(), id });
                }
                sprites.set_hidden(i, !fits);
            }
            Item::Label(l, i) => {
                let (layer, set) = &labels[l];
                let slot = layer.slots[i];
                let Some(s) = set.slot(slot.id) else { continue };
                //a label attached to a marker of a set this view draws shows at that marker, wherever it moves, its places measured from the marker's drawn edge
                let follows = s.label.attached.and_then(|a| {
                    let (sprites, set) = markers.iter().find(|(_, m)| m.id() == a.set)?;
                    let marker = set.get(a.id)?;
                    let rect = *marker_boxes
                        .entry(a)
                        .or_insert_with(|| screen.marker_box(marker, sprites.instances[*sprites.slot.get(a.id)? as usize].icon));
                    Some((marker, rect))
                });
                let s = match follows {
                    Some((marker, rect)) => {
                        let anchor = dvec(marker.pos);
                        let half = rect.map_or(DVec2::ZERO, |[l, t, r, b]| DVec2::new(r - l, b - t) * 0.5);
                        let edge = match s.label.style.size {
                            TextSize::Px(_) => half,
                            TextSize::Warped { em_rad, .. } => half / (em_rad * screen.local_px_per_rad(anchor)).max(1e-12),
                        };
                        SlotView { anchor, edge, ..s }
                    }
                    None => s,
                };
                let owner = Owner::Label(s.label.attached);
                let collision = s.label.collision;
                let mut blocked = false;
                //the place it shows at, its footprint there and, a point label's, its anchor and fitted clearance
                let mut placed = None;
                if !s.label.attached.is_some_and(|a| hidden_markers.contains(&a)) && s.label.scales.contains(rad_per_px) {
                    let slides = if hides && slot.kind == Kind::Point && !slot.warped && fitting(s.sizing).is_some() {
                        SLIDES
                    } else {
                        0
                    };
                    let mut own: Option<Option<Slide>> = None; //its own place as its slides see it, found at the first
                    for k in (0..1).chain(SLIDE_BASE..SLIDE_BASE + slides).chain(1..candidates(&s, &slot)) {
                        let here = slot.visible && slot.candidate as usize == k;
                        let reveal = if here { 1.0 } else { REVEAL_SIZE };
                        let slide = (k >= SLIDE_BASE)
                            .then(|| {
                                own.get_or_insert_with(|| Slide::new(screen, s.label, s.anchor, s.sizing, slot.box_em))
                                    .as_ref()
                            })
                            .flatten();
                        let found = match slide {
                            Some(b) => b.footprint(k - SLIDE_BASE, &s.label.style, slot.box_em, size, reveal),
                            None if k >= SLIDE_BASE => None,
                            None => footprint(screen, max_fit_px_per_rad, &s, layer, &slot, size, k),
                        };
                        //warped text is painted on the map, so where one of its places does not show (off the view, behind the globe, outside its size bounds) it is hidden there rather than moved to the next: only a label covering it moves it
                        let Some(found) = found else {
                            if slot.warped {
                                break;
                            }
                            continue;
                        };
                        let margin = if here { 0.0 } else { REVEAL_MARGIN_PX };
                        let fits = !hides || grid.as_ref().is_none_or(|g| g.fits(&found.boxes, margin, owner));
                        blocked |= k == 0 && !fits;
                        if !fits {
                            continue;
                        }
                        let point = match slide {
                            Some(b) => match b.point(
                                screen,
                                point_at(s.label, s.anchor, s.sizing, slot.box_em, s.edge, 0),
                                k - SLIDE_BASE,
                                slot.box_em,
                                reveal,
                            ) {
                                Some(point) => Some(point),
                                None => continue,
                            },
                            None => (slot.kind == Kind::Point).then(|| point_at(s.label, s.anchor, s.sizing, slot.box_em, s.edge, k)),
                        };
                        //a name slid clear of its cover needs no fallback places
                        blocked &= slide.is_none();
                        placed = Some((k, found, point));
                        break;
                    }
                }
                labels[l].0.slots[i].blocked = blocked;
                let Some((k, footprint, point)) = placed else { continue };
                if let Some(grid) = grid
                    && collision != Collision::Ignore
                {
                    grid.insert(&footprint.boxes, owner);
                }
                shown[l][i] = Some(k as u8);
                let layer = &mut labels[l].0;
                if !footprint.glyphs.is_empty() {
                    layer.set_line_glyphs(i, &footprint.glyphs);
                }
                if let Some(point) = point {
                    layer.set_point_glyphs(i, point);
                }
                if s.label.pickable {
                    layer.shown.push(ShownLabel {
                        id: slot.id,
                        slot: i,
                        z: slot.z,
                        warped: slot.warped,
                        attached: s.label.attached,
                        boxes: footprint.boxes,
                    });
                }
            }
        }
    }
    for ((layer, _), shown) in labels.iter_mut().zip(shown) {
        for (i, candidate) in shown.into_iter().enumerate() {
            layer.set_visible(i, candidate.is_some());
            if let Some(k) = candidate {
                layer.slots[i].candidate = k;
            }
        }
    }
}

//which groups' membership changed since a view last classified its edges, so their labels' anchors are found again
pub(crate) enum GroupChanges {
    All,
    Some(Vec<u32>),
}

//every group and bloc the mode labels
fn labeled_groups(mode: &MapMode) -> Vec<Named> {
    let groups = mode.group_labels().map(|(g, ..)| Named::Group(g));
    groups.chain(mode.bloc_labels().map(|(b, ..)| Named::Bloc(b))).collect()
}

impl Named {
    fn shown_in(self, shown: NamesShown) -> bool {
        match self {
            Named::Area(_) => shown.areas,
            Named::Group(_) => shown.groups,
            Named::Bloc(_) => shown.blocs,
        }
    }
}

//the mode's label for a group or a bloc
fn mode_label(mode: &MapMode, k: Named) -> Option<&AreaLabel> {
    match k {
        Named::Group(g) => mode.group_label(g),
        Named::Bloc(b) => mode.bloc_label(b).map(|(_, l)| l),
        Named::Area(_) => None,
    }
}

//a mode's labeled area, group or bloc, as a view keys its name
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum Named {
    Area(u32),
    Group(u32),
    Bloc(u32),
}

impl Named {
    //which of the view's moves this name looks for a better place at, out of SEARCH_EVERY: spread over the names so each move searches about as many
    fn turn(self) -> u64 {
        match self {
            Named::Area(a) => a as u64,
            Named::Group(g) => g as u64 * 7 + 3,
            Named::Bloc(b) => b as u64 * 7 + 5,
        }
    }
}

//one area's or group's name as a view keeps it: the mode's text and style, the areas it covers (sorted), their boundary, a cap (center, angular radius) and longitudes and latitudes (lon_lat_of) holding them, its label in the store while it shows somewhere, the view generation it was last placed at, whether its fallback places were found, and its text's box (em) once measured
struct Name {
    label: AreaLabel,
    members: Vec<AreaId>,
    boundary: Vec<(DVec3, DVec3)>,
    cap: (DVec3, f64),
    lon_lat: ((f64, f64), (f64, f64)),
    id: Option<LabelId>,
    placed: Option<u64>,
    fallbacks: bool, //whether its fallback places were found since it was last placed anew
    box_em: Option<Vec2>,
}

impl Name {
    //whether p lies in the name's areas, read off the map only within its cap (CAP_SLACK past it): one under a hemisphere holds its areas' arcs as well as their corners
    fn contains<'a>(&'a self, map: &'a Map) -> impl Fn(DVec3) -> bool + 'a {
        let (center, radius) = self.cap;
        let least_dot = if radius + CAP_SLACK < FRAC_PI_2 {
            (radius + CAP_SLACK).cos()
        } else {
            -1.0
        };
        move |p| p.dot(center) >= least_dot && map.region_contains(&self.members, p)
    }
}

//one view's realization of a mode's area, group and bloc labels: a private Labels set the view keeps in step with the mode, each name placed where its area (or its group's or bloc's areas, under the view's groups) lies on screen, which the view draws through a layer of its own. the view's generation counts its camera's moves; a name placed under an older one is placed again, a few each frame (see place_names), keeping its last place on the map until then
#[derive(Default)]
pub(crate) struct ModeLabels {
    pub(crate) store: Labels,
    names: BTreeMap<Named, Name>, //in key order, which place_names sorts by last
    generation: u64,
    shown: NamesShown, //the kinds of name the view draws; the others it doesn't keep
    reshown: bool,     //whether shown changed since the last sync, which then takes in everything
}

//what a view last took in of a mode's labels: each array's change stamp
#[derive(Clone, Copy, PartialEq)]
pub(crate) struct LabelsSeen {
    pub(crate) areas: u64,
    pub(crate) groups: u64,
}

impl ModeLabels {
    //the kinds of name the view draws: a change takes in the mode's labels whole at the next sync
    pub(crate) fn set_shown(&mut self, shown: NamesShown) {
        if shown != self.shown {
            self.shown = shown;
            self.reshown = true;
        }
    }

    //catch up on the mode's labels, of the kinds shown: everything when seen is None (another mode or map) or the kinds shown changed, else the area labels written since, the group and bloc labels set or cleared since, and the labels of the groups whose membership changed and of the blocs holding them. groups is the view's group per AreaId. a name whose text, style or areas changed is placed again
    pub(crate) fn sync(&mut self, map: &Map, mode: &MapMode, seen: Option<LabelsSeen>, groups: &[u32], changed: GroupChanges) {
        let count = map.area_count();
        let shown = self.shown;
        let Some(seen) = seen.filter(|_| !std::mem::take(&mut self.reshown)) else {
            self.store.clear();
            self.names.clear();
            for a in (0..count).filter(|_| shown.areas) {
                if let Some(label) = mode.area_label(a) {
                    self.set_name(map, Named::Area(a as u32), label, vec![AreaId(a as u32)]);
                }
            }
            let mut labeled = labeled_groups(mode);
            labeled.retain(|&k| k.shown_in(shown));
            self.sync_groups(map, mode, &labeled, groups);
            return;
        };
        let mut regroup: Vec<Named> = match changed {
            GroupChanges::Some(mut changed) => {
                changed.sort_unstable();
                let blocs = mode
                    .bloc_labels()
                    .filter(|(_, members, _)| members.iter().any(|g| changed.binary_search(g).is_ok()))
                    .map(|(b, ..)| Named::Bloc(b));
                let blocs: Vec<Named> = blocs.collect();
                changed.into_iter().map(Named::Group).chain(blocs).collect()
            }
            GroupChanges::All => labeled_groups(mode),
        };
        for run in mode.area_label_changes(seen.areas, count).into_iter().filter(|_| shown.areas) {
            for a in run {
                match mode.area_label(a) {
                    Some(label) => self.set_name(map, Named::Area(a as u32), label, vec![AreaId(a as u32)]),
                    None => self.drop_name(Named::Area(a as u32)),
                }
            }
        }
        if mode.group_labels_stamp() > seen.groups {
            let stale: Vec<Named> = self
                .names
                .keys()
                .copied()
                .filter(|&k| match k {
                    Named::Group(g) => mode.group_label(g).is_none(),
                    Named::Bloc(b) => mode.bloc_label(b).is_none(),
                    Named::Area(_) => false,
                })
                .collect();
            for k in stale {
                self.drop_name(k);
            }
            regroup.extend(
                mode.group_labels()
                    .filter(|&(_, _, stamp)| stamp > seen.groups)
                    .map(|(g, ..)| Named::Group(g)),
            );
            regroup.extend(
                mode.bloc_labels()
                    .filter(|&(_, _, stamp)| stamp > seen.groups)
                    .map(|(b, ..)| Named::Bloc(b)),
            );
        }
        regroup.sort_unstable();
        regroup.dedup();
        regroup.retain(|&k| k.shown_in(shown) && mode_label(mode, k).is_some());
        self.sync_groups(map, mode, &regroup, groups);
    }

    //name these groups and blocs (each labeled on the mode) over their areas, finding every one's areas in one pass over the groups; one without areas has no name
    fn sync_groups(&mut self, map: &Map, mode: &MapMode, labeled: &[Named], groups: &[u32]) {
        let mut members: Vec<Vec<AreaId>> = vec![Vec::new(); labeled.len()];
        let mut holders: HashMap<u32, Vec<usize>> = HashMap::new(); //per group, the names among labeled that cover it
        for (i, &k) in labeled.iter().enumerate() {
            match k {
                Named::Group(g) => holders.entry(g).or_default().push(i),
                Named::Bloc(b) => {
                    for &g in mode.bloc_label(b).map_or(&[][..], |(gs, _)| gs) {
                        holders.entry(g).or_default().push(i);
                    }
                }
                Named::Area(_) => {}
            }
        }
        for (a, g) in groups.iter().enumerate() {
            for &i in holders.get(g).map_or(&[][..], Vec::as_slice) {
                members[i].push(AreaId(a as u32)); //in AreaId order, so sorted
            }
        }
        for (&k, areas) in labeled.iter().zip(members) {
            match mode_label(mode, k) {
                Some(label) if !areas.is_empty() => self.set_name(map, k, label, areas),
                _ => self.drop_name(k),
            }
        }
    }

    //a name's label and areas as the mode has them now; a change to either places it again
    fn set_name(&mut self, map: &Map, key: Named, label: &AreaLabel, members: Vec<AreaId>) {
        match self.names.get_mut(&key) {
            Some(name) if name.members == members => {
                if name.label != *label {
                    name.label = label.clone();
                    name.placed = None;
                    name.fallbacks = false;
                    name.box_em = None;
                }
            }
            Some(name) => {
                name.boundary = map.region_boundary(&members);
                name.cap = cap_of(map, &members);
                name.lon_lat = lon_lat_of(map, &members);
                name.members = members;
                name.label = label.clone();
                name.placed = None;
                name.fallbacks = false;
                name.box_em = None;
            }
            None => {
                self.names.insert(
                    key,
                    Name {
                        label: label.clone(),
                        boundary: map.region_boundary(&members),
                        cap: cap_of(map, &members),
                        lon_lat: lon_lat_of(map, &members),
                        members,
                        id: None,
                        placed: None,
                        fallbacks: false,
                        box_em: None,
                    },
                );
            }
        }
    }

    fn drop_name(&mut self, key: Named) {
        if let Some(Name { id: Some(id), .. }) = self.names.remove(&key) {
            self.store.remove(id);
        }
    }

    //the view's camera or size changed: every name is placed again
    pub(crate) fn view_moved(&mut self) {
        self.generation += 1;
    }

    //place the names not placed since the view last moved (see label_trace::place_name), and those whose own place the view's last placement found blocked (see place) that have no fallback places yet, searched afresh with them: those never placed first, then by priority, then the longest unplaced, until deadline passes (at least one per call; None places them all). a name searched afresh finds its fallback places only while blocked, keeping the ones it had otherwise, so a name that shows where it is spends nothing on them. a name with no room on screen leaves the store, as does a straight name whose room is too small for its text box at its least size (fit_em_rad), which the view would hide anyway (one already placed only well below that, KEEP_BELOW); the box is measured in the atlas once per text. a warped name is fitted to its whole shape on the surface (label_trace::place_on_sphere), the same in every view, so it is placed once, when it is new or its text, style or areas change, and never again for a move of the view
    pub(crate) fn place_names(
        &mut self,
        map: &Map,
        atlas: &mut GlyphAtlas,
        screen: &Screen,
        size: DVec2,
        deadline: Option<Instant>,
        blocked: impl Fn(LabelId) -> bool,
    ) {
        let generation = self.generation;
        let view = ViewRoom::new(screen, size);
        let wants_fallbacks = |n: &Name| !n.label.style.warped && !n.fallbacks && n.id.is_some_and(&blocked);
        let store = &mut self.store;
        let mut due: Vec<_> = self
            .names
            .iter_mut()
            .filter(|(_, n)| (n.placed != Some(generation) && !(n.label.style.warped && n.placed.is_some())) || wants_fallbacks(n))
            .map(|(&k, n)| ((n.placed.is_some(), Reverse(n.label.style.priority), n.placed.unwrap_or(0), k), n))
            .collect();
        due.sort_by_key(|&((placed, priority, generation, _), _)| (placed, priority, generation)); //stable, so by key within each
        for (i, ((.., key), name)) in due.into_iter().enumerate() {
            if i > 0 && deadline.is_some_and(|d| Instant::now() >= d) {
                break;
            }
            let is_blocked = name.id.is_some_and(&blocked);
            let had: Option<Arc<[(DVec3, f64)]>> = match name.id.and_then(|id| store.slot(id)).map(|s| s.sizing) {
                Some(Sizing::Fit { alternates, .. }) if name.fallbacks && is_blocked => Some(alternates.clone()),
                _ => None,
            };
            let fallbacks = is_blocked.then(|| had.as_deref().unwrap_or(&[]));
            let search = (generation + key.turn()).is_multiple_of(SEARCH_EVERY) || wants_fallbacks(name);
            let members = &name.members;
            let style = &name.label.style;
            let box_em = *name.box_em.get_or_insert_with(|| atlas.lay_out(style.font, &name.label.text).size);
            if style.warped {
                let anchor = match members.as_slice() {
                    &[a] => Some(map.area_anchor(a)),
                    _ => map.region_anchor(members),
                };
                let placement = anchor.map(|a| place_on_sphere((dvec(a.pos), a.clearance), &name.boundary, name.contains(map), style.curved, box_em));
                //a curved name's text is fitted to its line here, once, as the line is; one whose line has no room for it leaves the store
                let placement = placement.and_then(|(placement, alternates)| match &placement {
                    Placement::Line(line) => {
                        let layout = atlas.lay_out(style.font, &name.label.text);
                        let fit = surface_fit(line, layout.size, layout.char_count.saturating_sub(1))?;
                        Some((placement, Some(Box::new(fit)), alternates))
                    }
                    Placement::Point { .. } => Some((placement, None, alternates)),
                });
                name.placed = Some(generation);
                match placement {
                    Some((placement, surface, alternates)) => {
                        name.id = Some(upsert(store, name.id, &name.label, placement, surface, Some(alternates)))
                    }
                    None => {
                        if let Some(id) = name.id.take() {
                            store.remove(id);
                        }
                    }
                }
                continue;
            }
            let previous = name.id.and_then(|id| store.slot(id)).and_then(|s| match s.sizing {
                Sizing::Fit { clearance, .. } if !style.curved => Some(Placement::Point {
                    anchor: dvec(s.label.anchor),
                    clearance: *clearance,
                }),
                Sizing::Curve { line, .. } if style.curved => Some(Placement::Line(Box::new(LabelLine::clone(line)))),
                _ => None,
            });
            //a curved name is fitted along its line, so only its least size bounds its room; a straight one's is the height of its fit_box at its least size, whose shorter side (across, logical pixels) any room holding it is as wide as at least
            let (least_px, across) = if style.curved {
                (style.min_px, style.min_px as f64)
            } else {
                let fit = fit_box(box_em);
                let least = style.min_px.min(style.max_px) as f64 * fit.y;
                let least = if name.id.is_some() { least / KEEP_BELOW } else { least };
                (least as f32, least * (fit.x / fit.y).min(1.0))
            };
            //a box on screen holds a circle across wide, and a circle on screen across wide inside an area holds a circle of the surface that many pixels across at the largest scale the area draws at, which the area's anchor clearance bounds
            let room_may_fit = || match members.as_slice() {
                &[a] => 2.0 * map.area_anchor(a).clearance * ANCHOR_SLACK * screen.max_px_per_rad_in_cap(name.cap.0, name.cap.1) >= across,
                _ => true,
            };
            let placement = view
                .as_ref()
                .filter(|_| screen.box_room_px(name.lon_lat) >= across && may_show(screen, name.cap, across as f32) && room_may_fit())
                .and_then(|view| {
                    place_name(
                        screen,
                        view,
                        &name.boundary,
                        name.contains(map),
                        style.curved,
                        least_px,
                        previous.map(|p| (p, search)),
                        fallbacks,
                        box_em,
                    )
                });
            name.placed = Some(generation);
            match placement {
                Some((placement, alternates)) => {
                    //a name placed anew drops the fallback places it had, found for its old text or areas
                    let alternates = alternates.or_else(|| (!name.fallbacks).then(Vec::new));
                    name.fallbacks |= fallbacks.is_some() && alternates.is_some();
                    name.id = Some(upsert(store, name.id, &name.label, placement, None, alternates))
                }
                None => {
                    if let Some(id) = name.id.take() {
                        store.remove(id);
                    }
                }
            }
        }
    }

    //the store's label for this name, while it shows
    #[cfg(test)]
    fn label_of(&self, key: Named) -> Option<LabelId> {
        self.names.get(&key)?.id
    }
}

//a cap holding these areas: round the middle of their caps, out to the farthest of them
fn cap_of(map: &Map, members: &[AreaId]) -> (DVec3, f64) {
    let caps: Vec<(DVec3, f64)> = members
        .iter()
        .map(|&a| map.area_bounds(a))
        .map(|b| (dvec(b.cap_center), b.cap_radius))
        .collect();
    let center = caps.iter().map(|c| c.0).sum::<DVec3>().try_normalize().unwrap_or(caps[0].0);
    let radius = caps.iter().map(|&(c, r)| spherical_distance(center, c) + r).fold(0.0, f64::max);
    if members.iter().any(|&a| map.area_bounds(a).outer) {
        return (center, PI); //an area reaching its own cap's antipode is held by no smaller cap
    }
    (center, radius.min(PI))
}

//the longitudes (lo to hi, radians, unwrapped) and latitudes holding these areas, as their AreaBounds do: each member's longitudes unwrapped to lie nearest the first's, and all of them where a member's may not hold its interior (it reaches its own cap's antipode, spans over a half turn or reaches a pole)
fn lon_lat_of(map: &Map, members: &[AreaId]) -> ((f64, f64), (f64, f64)) {
    let (mut lon, mut lat) = ((f64::INFINITY, f64::NEG_INFINITY), (f64::INFINITY, f64::NEG_INFINITY));
    let mut around = false;
    let mut first = None;
    for &a in members {
        let b = map.area_bounds(a);
        lat = (lat.0.min(b.lat_min), lat.1.max(b.lat_max));
        around |= b.outer || b.lon_max - b.lon_min > PI || b.lat_min <= -FRAC_PI_2 || b.lat_max >= FRAC_PI_2;
        let middle = 0.5 * (b.lon_min + b.lon_max);
        let shift = TAU * ((*first.get_or_insert(middle) - middle) / TAU).round();
        lon = (lon.0.min(b.lon_min + shift), lon.1.max(b.lon_max + shift));
    }
    if around || lon.1 - lon.0 >= TAU {
        lon = (f64::NEG_INFINITY, f64::INFINITY);
    }
    (lon, lat)
}

//a warped curved name's text, of this box (em) with gaps gaps between characters, fitted to its line on the surface, and as fallbacks to each later one of the line's WINDOWS, those that differ from the fits before them; None where the line has no room for it
fn surface_fit(line: &LabelLine, box_em: Vec2, gaps: u32) -> Option<SurfaceFit> {
    let lengths: [f64; LINE_POINTS] = arc_lengths(&line.points).try_into().unwrap();
    let at: [f64; CURVE_SAMPLES] = std::array::from_fn(|i| lengths[2 * i]);
    let fit = |room: &[f64]| fit_profile(&at, room, box_em.as_dvec2(), gaps as usize, f64::INFINITY);
    let stretch = fit(&line.clearance)?;
    let mut alternates: Vec<Stretch> = Vec::new();
    for &window in &WINDOWS[1..] {
        if let Some(s) = fit(&windowed(&line.clearance, window))
            && s != stretch
            && !alternates.contains(&s)
        {
            alternates.push(s);
        }
    }
    Some(SurfaceFit {
        lengths,
        stretch,
        alternates,
    })
}

//write an area label into the store where it was placed, at a point (with its fallback places, None keeping the ones the label had) or along a line (with a warped curved name's fit on the surface): in place over the label it had, else as a new one
fn upsert(
    store: &mut Labels,
    id: Option<LabelId>,
    label: &AreaLabel,
    placement: Placement,
    surface: Option<Box<SurfaceFit>>,
    alternates: Option<Alternates>,
) -> LabelId {
    let s = &label.style;
    //a name's size comes from its sizing, which fits it to its room; the style only says whether it is warped
    let size = if s.warped {
        TextSize::Warped {
            em_rad: 0.0,
            min_px: s.min_px,
        }
    } else {
        TextSize::Px(s.max_px)
    };
    let style = LabelStyle {
        font: s.font,
        size,
        color: s.color,
        halo: s.halo,
    };
    let alternates: Arc<[(DVec3, f64)]> = match alternates {
        Some(alternates) => alternates.into(),
        None => match id.and_then(|id| store.slot(id)).map(|s| s.sizing) {
            Some(Sizing::Fit { alternates, .. }) => alternates.clone(),
            _ => Arc::new([]),
        },
    };
    let (anchor, sizing) = match placement {
        Placement::Point { anchor, clearance } => (
            anchor,
            Sizing::Fit {
                clearance,
                min_px: s.min_px,
                max_px: s.max_px,
                hide_above: s.hide_above_max,
                alternates,
            },
        ),
        Placement::Line(line) => (
            line.middle(),
            Sizing::Curve {
                line: Arc::from(line),
                surface,
                min_px: s.min_px,
                max_px: s.max_px,
                hide_above: s.hide_above_max,
            },
        ),
    };
    let Some(id) = id else {
        return store.add_sized(
            Label {
                priority: s.priority,
                collision: s.collision,
                z: s.z,
                scales: s.scales,
                ..Label::new(to_point(anchor), label.text.clone(), style)
            },
            sizing,
        );
    };
    store.set_text(id, &label.text);
    store.set_style(id, style);
    store.set_anchor(id, to_point(anchor));
    store.set_priority(id, s.priority);
    store.set_collision(id, s.collision);
    store.set_scales(id, s.scales);
    store.set_z(id, s.z);
    store.set_sizing(id, sizing);
    id
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        FontId, Projection, ScaleRange, Viewport,
        map::{Area, Edge, EdgeId, MapBuilder, Vertex, VertexId},
        render::{
            fonts::tests::{atlas_with_font, small_atlas_with_font},
            labels::{AREA_NAME_Z, AreaLabelStyle, LABEL_Z, MARKER_Z},
        },
        sphere::primitives::lat_lon_to_unit,
        sphere::primitives::nearest_point_on_arc,
    };
    use crate::{
        map::{Rect, ScreenPos},
        pick::rect_size,
        sphere::primitives::{dvec, to_point, to_points},
    };
    use glam::DVec3;

    const SIZE: DVec2 = DVec2::new(400.0, 300.0);

    fn screen(viewport: &Viewport) -> Screen {
        let rect = Rect::new(ScreenPos::new(0.0, 0.0), SIZE.x as f32, SIZE.y as f32);
        Screen::new(rect_size(rect) * 0.5, rect, viewport).unwrap()
    }

    fn centered(view: crate::View, span: f64) -> Viewport {
        let mut viewport = Viewport { view, ..Viewport::default() };
        viewport.set_anchor(0.0, 0.0, span);
        viewport.clamp(SIZE.x / SIZE.y);
        viewport
    }

    fn deg(lat: f64, lon: f64) -> DVec3 {
        lat_lon_to_unit(lat.to_radians(), lon.to_radians())
    }

    //a dense path is walked thinned zoomed out and whole zoomed in, each thinning within its step of the path, through the anchor, with its ends kept
    #[test]
    fn a_dense_path_is_walked_thinned_to_the_zoom() {
        let path: Vec<DVec3> = (0..=2000).map(|k| deg(0.3 * (k as f64 * 0.05).sin(), -10.0 + 0.01 * k as f64)).collect();
        let anchor = deg(0.2, 0.0);
        let p = PathPoints::new(&path, anchor);
        assert!(!p.thinned.is_empty());
        let (whole, at) = p.walked(1e7);
        assert_eq!((whole.len(), at), (p.points.len(), p.anchor));
        let (coarse, at) = p.walked(PATH_THIN_PX / PATH_STEP_RAD);
        assert!(coarse.len() * 10 < whole.len(), "{} of {}", coarse.len(), whole.len());
        assert_eq!((coarse[0], coarse[coarse.len() - 1]), (path[0], path[2000]));
        let foot = nearest_on_path(&path, anchor).1;
        assert!(spherical_distance(coarse[at], foot) < PATH_STEP_RAD);
        for t in &p.thinned {
            for &q in &path {
                let off = t
                    .points
                    .windows(2)
                    .map(|w| spherical_distance(q, nearest_point_on_arc(q, w[0], w[1])))
                    .fold(f64::MAX, f64::min);
                assert!(off <= t.step * 1.001, "{off} past {}", t.step);
            }
        }
    }

    //a dense closed loop smaller than the coarsest steps thins to its two ends there, which coincide: those steps are left out, and the finer ones still thin it
    #[test]
    fn a_small_closed_loop_skips_the_steps_that_collapse_it() {
        let mut path: Vec<DVec3> = (0..400)
            .map(|k| {
                let (sin, cos) = (k as f64 / 400.0 * TAU).sin_cos();
                deg(0.1 * sin, 0.1 * cos)
            })
            .collect();
        path.push(path[0]);
        let p = PathPoints::new(&path, path[100]);
        assert!(!p.thinned.is_empty());
        for t in &p.thinned {
            assert!(t.step < PATH_STEP_RAD);
            assert!(t.points.windows(2).all(|w| arc_is_well_defined(w[0], w[1])));
        }
    }

    fn label(font: FontId, at: DVec3, text: &str, priority: i32) -> Label {
        Label {
            priority,
            ..Label::new(to_point(at), text, LabelStyle::new(font, 14.0, Color::WHITE))
        }
    }

    //sync every set and place them all, as a view does
    fn place_all(sets: &[&Labels], glyphs: &mut [LabelGlyphs], atlas: &mut GlyphAtlas, viewport: &Viewport) {
        for (g, set) in glyphs.iter_mut().zip(sets) {
            g.sync(set, atlas);
        }
        let mut layers: Vec<(&mut LabelGlyphs, &Labels)> = glyphs.iter_mut().zip(sets.iter().copied()).collect();
        place(&mut layers, &mut [], &screen(viewport), SIZE);
    }

    //of two overlapping labels the higher priority shows; on a tie the later set wins, then the earlier label in a set. labels apart all show
    #[test]
    fn placement_shows_the_higher_priority_of_overlapping_labels() {
        let (mut atlas, font) = atlas_with_font();
        let viewport = centered(crate::View::Globe, 1.0);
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

    //a repack of the glyph atlas while a set lays out moves the glyphs its earlier labels took their rects from, so the set lays out again and every glyph names the field the atlas holds
    #[test]
    fn a_repack_while_laying_out_lays_the_set_out_again() {
        let (mut atlas, font) = small_atlas_with_font(64);
        let mut set = Labels::new();
        for (k, text) in ["abcdefgh", "ijklmnop", "qrstuvwxyz"].into_iter().enumerate() {
            set.add(label(font, deg(10.0 * k as f64, 0.0), text, 0));
        }
        let mut glyphs = LabelGlyphs::default();
        loop {
            let before = atlas.layout();
            glyphs.sync(&set, &mut atlas);
            if atlas.layout() == before {
                break;
            }
        }
        assert!(atlas.layout() > 0, "the atlas repacked");
        for s in set.slots() {
            let slot = glyphs.slots[glyphs.index[s.id] as usize];
            let quads = atlas.lay_out(font, &s.label.text).glyphs;
            for (inst, q) in glyphs.instances[slot.start as usize..(slot.start + slot.len) as usize].iter().zip(&quads) {
                assert_eq!(inst.atlas, [q.rect.x, q.rect.y, q.rect.w, q.rect.h].map(|v| v as u16), "{}", s.label.text);
            }
        }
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
        place_all(&[&set], &mut glyphs, &mut atlas, &centered(crate::View::Globe, 3.0));
        assert!(glyphs[0].visible(front) && !glyphs[0].visible(back));
        place_all(
            &[&set],
            &mut glyphs,
            &mut atlas,
            &centered(crate::View::Flat(Projection::Equirectangular), 0.5),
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
        set.set_anchor(counter, to_point(deg(1.0, 0.0)));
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
            alternates: Arc::new([]),
        };
        let viewport = centered(crate::View::Flat(Projection::Equirectangular), 1.0);
        let s = screen(&viewport);
        let (north, east) = s.local_scales(deg(0.0, 0.0));
        let em = fit_em_rad(0.1, layout.size) * north.min(east);
        let label = Label::new(to_point(deg(0.0, 0.0)), "Atlantis", LabelStyle::new(font, 0.0, Color::WHITE));
        let width = |sizing: Sizing| {
            label_rect(
                &s,
                s.max_fit_px_per_rad(),
                &label,
                point_at(&label, dvec(label.anchor), &sizing, layout.size, DVec2::ZERO, 0),
                layout.size,
                SIZE,
                1.0,
            )
            .map(|r| r[2] - r[0])
        };
        assert!((width(fit(1.0, 1e3, false)).unwrap() - em * layout.size.x as f64).abs() < 1e-6);
        assert!((width(fit(1.0, em as f32 / 2.0, false)).unwrap() - em * layout.size.x as f64 / 2.0).abs() < 1e-3);
        assert_eq!(width(fit(1.0, em as f32 / 2.0, true)), None);
        assert_eq!(width(fit(em as f32 * 2.0, 1e3, false)), None);
    }

    //an area's name placed for an earlier view hides where it now reaches past the view's edge, while a point label shows while any of it is on screen
    #[test]
    fn a_stale_area_name_hides_past_the_view_edge() {
        let (mut atlas, font) = atlas_with_font();
        let layout = atlas.lay_out(font, "Atlantis");
        let s = screen(&centered(crate::View::Flat(Projection::Equirectangular), 1.0));
        let edge = s.screen_to_surface(DVec2::new(0.0, SIZE.y * 0.5));
        let at = |x: f64| s.surface_to_sphere(edge + DVec2::new(x, 0.0)).unwrap();
        let label = |x: f64| Label::new(to_point(at(x)), "Atlantis", LabelStyle::new(font, 20.0, Color::WHITE));
        let fit = Sizing::Fit {
            clearance: 0.2,
            min_px: 1.0,
            max_px: 20.0,
            hide_above: false,
            alternates: Arc::new([]),
        };
        let rect = |x: f64, sizing: &Sizing| {
            let label = label(x);
            label_rect(
                &s,
                s.max_fit_px_per_rad(),
                &label,
                point_at(&label, dvec(label.anchor), sizing, layout.size, DVec2::ZERO, 0),
                layout.size,
                SIZE,
                1.0,
            )
        };
        assert!(rect(100.0, &fit).is_some());
        assert!(rect(20.0, &fit).is_none(), "cut by the edge");
        assert!(rect(20.0, &Sizing::Px).is_some());
    }

    //a label hidden the frame before must clear the rects placed before it by its margin to show, one shown only not overlap them
    #[test]
    fn a_hidden_label_shows_again_only_clear_of_its_neighbors() {
        let mut grid = Grid::new(SIZE);
        assert!(grid.try_place(&[[10.0, 10.0, 50.0, 20.0]], 0.0, Owner::Label(None)));
        let near = [[52.0, 10.0, 90.0, 20.0]];
        assert!(!grid.try_place(&near, REVEAL_MARGIN_PX, Owner::Label(None)), "2 px off, hidden before");
        assert!(grid.try_place(&near, 0.0, Owner::Label(None)), "2 px off, shown before");
        assert!(
            grid.try_place(&[[10.0, 24.0, 50.0, 34.0]], REVEAL_MARGIN_PX, Owner::Label(None)),
            "4 px off, hidden before"
        );
    }

    //rects wholly outside the view never enter the grid's edge cells, and off-screen hiding markers are skipped by placement rather than piling into corners on a zoomed-in flat map
    #[test]
    fn off_screen_rects_and_markers_stay_out_of_the_grid() {
        let mut grid = Grid::new(SIZE);
        let far = [
            [-500.0, -500.0, -490.0, -490.0],
            [SIZE.x + 100.0, SIZE.y + 100.0, SIZE.x + 110.0, SIZE.y + 110.0],
        ];
        grid.insert(&far, Owner::Label(None));
        assert!(grid.rects.is_empty(), "off-screen rects must not be stored");
        assert!(grid.cells.iter().all(|c| c.is_empty()), "off-screen rects must not populate corner cells");
        assert!(grid.fits(&far, 0.0, Owner::Label(None)));

        let icons = crate::render::icons::IconAtlas::new(1024);
        let viewport = centered(crate::View::Flat(Projection::Equirectangular), 0.05);
        let s = screen(&viewport);
        let mut markers = Markers::new();
        let a = markers.add(crate::Marker {
            collision: Collision::Hide,
            ..crate::Marker::new(to_point(deg(40.0, 90.0)), crate::MarkerStyle::disk(Color::WHITE, 6.0))
        });
        let b = markers.add(crate::Marker {
            collision: Collision::Hide,
            ..crate::Marker::new(to_point(deg(40.0, 90.0)), crate::MarkerStyle::disk(Color::WHITE, 6.0))
        });
        let mut sprites = SpriteOrder::default();
        sprites.sync(&markers, None, &icons);
        place(&mut [], &mut [(&mut sprites, &markers)], &s, SIZE);
        assert!(!sprites.hidden(a) && !sprites.hidden(b), "off-screen hiding markers are left shown");
    }

    //two overlapping labels on one z hide one another, by priority, while on different z both show; a blocking label always shows and hides one under it, an ignoring one shows and hides none
    #[test]
    fn overlapping_labels_collide_only_on_one_z() {
        let (mut atlas, font) = atlas_with_font();
        let viewport = centered(crate::View::Globe, 1.0);
        let mut set = Labels::new();
        let high = set.add(label(font, deg(0.0, 0.0), "Hightown", 5));
        let low = set.add(label(font, deg(0.0, 0.5), "Lowtown", 1));
        let shown = |set: &Labels, atlas: &mut GlyphAtlas| {
            let mut glyphs = [LabelGlyphs::default()];
            place_all(&[set], &mut glyphs, atlas, &viewport);
            (glyphs[0].visible(high), glyphs[0].visible(low))
        };
        assert_eq!(shown(&set, &mut atlas), (true, false), "one z, by default");
        set.set_z(low, LABEL_Z + 1);
        assert_eq!(shown(&set, &mut atlas), (true, true), "apart on two z");
        set.set_z(low, LABEL_Z);
        for (high_c, low_c, shows) in [
            (Collision::Hide, Collision::Block, (false, true)),
            (Collision::Hide, Collision::Ignore, (true, true)),
            (Collision::Ignore, Collision::Hide, (true, true)),
            (Collision::Block, Collision::Block, (true, true)),
        ] {
            set.set_collision(high, high_c);
            set.set_collision(low, low_c);
            assert_eq!(shown(&set, &mut atlas), shows, "{high_c:?} over {low_c:?}");
        }
    }

    //markers take part in their z's placement: a label keeps clear of a blocking marker on its z, never of one on another z; a hiding marker is hidden where a label of higher priority covers it, and not picked; a label attached to a marker keeps clear of every other marker but its own, and hides while its marker, hiding, is hidden
    #[test]
    fn markers_take_part_in_their_zs_placement() {
        let (mut atlas, font) = atlas_with_font();
        let icons = crate::render::icons::IconAtlas::new(1024);
        let viewport = centered(crate::View::Flat(Projection::Equirectangular), 1.0);
        let s = screen(&viewport);
        let disk = crate::render::markers::MarkerStyle::disk(Color::WHITE, 10.0);
        let mut markers = Markers::new();
        let tower = markers.add(crate::render::markers::Marker::new(to_point(deg(0.0, 0.0)), disk));
        let mut names = Labels::new();
        let town = names.add(label(font, deg(0.0, 0.0), "Town", 0));
        let place_both = |names: &Labels, markers: &Markers, atlas: &mut GlyphAtlas, glyphs: &mut LabelGlyphs, sprites: &mut SpriteOrder| {
            glyphs.sync(names, atlas);
            sprites.sync(markers, None, &icons);
            place(&mut [(glyphs, names)], &mut [(sprites, markers)], &s, SIZE);
        };
        let (mut glyphs, mut sprites) = (LabelGlyphs::default(), SpriteOrder::default());
        place_both(&names, &markers, &mut atlas, &mut glyphs, &mut sprites);
        assert!(glyphs.visible(town) && !sprites.hidden(tower), "the label's z is not the marker's");
        names.set_z(town, MARKER_Z);
        place_both(&names, &markers, &mut atlas, &mut glyphs, &mut sprites);
        assert!(!glyphs.visible(town) && !sprites.hidden(tower), "kept clear of the blocking marker");
        names.set_attached(town, Some(MarkerRef::new(&markers, tower)));
        place_both(&names, &markers, &mut atlas, &mut glyphs, &mut sprites);
        assert!(glyphs.visible(town), "attached, so exempt from its own marker");
        let other = markers.add(crate::render::markers::Marker::new(to_point(deg(0.0, 1.0)), disk));
        place_both(&names, &markers, &mut atlas, &mut glyphs, &mut sprites);
        assert!(!glyphs.visible(town) && !sprites.hidden(other), "but not from another");
        markers.remove(other);
        markers.set_collision(tower, Collision::Hide);
        names.set_attached(town, None);
        names.set_priority(town, 5);
        place_both(&names, &markers, &mut atlas, &mut glyphs, &mut sprites);
        assert!(glyphs.visible(town) && sprites.hidden(tower), "the hiding marker gives way to the label");
        let map = Arc::new(two_quads());
        let at = s.project(deg(0.0, 0.0)).unwrap().as_vec2();
        let rect = Rect::new(ScreenPos::new(0.0, 0.0), SIZE.x as f32, SIZE.y as f32);
        let pick = |hidden: bool| {
            crate::pick::pick(
                at,
                rect,
                &viewport,
                &[&map],
                |_, _| true,
                |_, _| false,
                &[&markers],
                |_, _| hidden,
                |_, _| None,
                None,
                crate::PickOptions::default(),
            )
        };
        assert!(matches!(pick(false).map(|h| h.target), Some(crate::HitTarget::Marker { .. })));
        assert!(
            !matches!(pick(true).map(|h| h.target), Some(crate::HitTarget::Marker { .. })),
            "a hidden marker is not picked"
        );
        names.set_attached(town, Some(MarkerRef::new(&markers, tower)));
        names.set_priority(town, 0);
        markers.set_priority(tower, 9);
        names.add(Label {
            priority: 7,
            ..label(font, deg(0.0, 0.3), "Bigtown", 0)
        });
        names.set_z(town, MARKER_Z);
        let big = names.iter().find(|(_, l)| l.text == "Bigtown").unwrap().0;
        names.set_z(big, MARKER_Z);
        place_both(&names, &markers, &mut atlas, &mut glyphs, &mut sprites);
        assert!(
            !sprites.hidden(tower) && glyphs.visible(town),
            "the marker first, then its own label straight after it"
        );
        assert!(!glyphs.visible(big), "before the label of lower priority than the marker");
    }

    //a label attached to a hiding marker hides with it whatever its own collision, on the marker's z or another, and shows with it by that collision
    #[test]
    fn an_attached_label_hides_with_its_covered_marker_whatever_its_collision() {
        let (mut atlas, font) = atlas_with_font();
        let icons = crate::render::icons::IconAtlas::new(1024);
        let s = screen(&centered(crate::View::Flat(Projection::Equirectangular), 1.0));
        let disk = crate::render::markers::MarkerStyle::disk(Color::WHITE, 10.0);
        let mut markers = Markers::new();
        let tower = markers.add(crate::render::markers::Marker {
            collision: Collision::Hide,
            ..crate::render::markers::Marker::new(to_point(deg(0.0, 0.0)), disk)
        });
        let mut names = Labels::new();
        let town = names.add(Label {
            attached: Some(MarkerRef::new(&markers, tower)),
            ..label(font, deg(0.0, 0.0), "Town", 0)
        });
        let cover = names.add(Label {
            z: MARKER_Z,
            ..label(font, deg(0.0, 0.0), "Cover", 5)
        });
        let rival = names.add(label(font, deg(0.0, 0.0), "Rival", -5));
        for z in [MARKER_Z, LABEL_Z] {
            names.set_z(town, z);
            names.set_z(rival, z);
            for collision in [Collision::Hide, Collision::Block, Collision::Ignore] {
                names.set_collision(town, collision);
                for covered in [true, false] {
                    names.set_priority(cover, if covered { 5 } else { -9 });
                    let (mut glyphs, mut sprites) = (LabelGlyphs::default(), SpriteOrder::default());
                    glyphs.sync(&names, &mut atlas);
                    sprites.sync(&markers, None, &icons);
                    place(&mut [(&mut glyphs, &names)], &mut [(&mut sprites, &markers)], &s, SIZE);
                    assert_eq!(sprites.hidden(tower), covered);
                    assert_eq!(glyphs.visible(town), !covered, "{collision:?} on z {z}, covered: {covered}");
                    if !covered && z == LABEL_Z {
                        assert_eq!(glyphs.visible(rival), collision == Collision::Ignore, "clear of a {collision:?} label");
                    }
                }
            }
        }
    }

    //a shown pickable label is hit by its boxes, the later of two over one another winning, with the marker it is attached to; a hidden or unpickable one is not
    #[test]
    fn a_shown_label_is_hit_by_its_boxes() {
        let (mut atlas, font) = atlas_with_font();
        let viewport = centered(crate::View::Flat(Projection::Equirectangular), 1.0);
        let center = SIZE * 0.5;
        let mut names = Labels::new();
        let shown = names.add(label(font, deg(0.0, 0.0), "Town", 2));
        let covered = names.add(label(font, deg(0.0, 0.0), "Village", 1));
        let mut glyphs = [LabelGlyphs::default()];
        place_all(&[&names], &mut glyphs, &mut atlas, &viewport);
        assert!(glyphs[0].visible(shown) && !glyphs[0].visible(covered));
        let hit = |glyphs: &LabelGlyphs, p: DVec2| glyphs.hit(p).map(|(_, l)| (l.id, l.attached));
        assert_eq!(hit(&glyphs[0], center), Some((shown, None)), "not the hidden label added after it");
        assert_eq!(hit(&glyphs[0], center + DVec2::new(0.0, 40.0)), None, "below the text");
        let mut markers = Markers::new();
        let tower = markers.add(crate::render::markers::Marker::new(
            to_point(deg(0.0, 0.0)),
            crate::render::markers::MarkerStyle::disk(Color::WHITE, 4.0),
        ));
        let tower = Some(MarkerRef::new(&markers, tower));
        names.set_attached(shown, tower);
        names.set_pickable(covered, false);
        names.set_collision(covered, Collision::Ignore);
        place_all(&[&names], &mut glyphs, &mut atlas, &viewport);
        assert!(glyphs[0].visible(covered));
        assert_eq!(
            hit(&glyphs[0], center),
            Some((shown, tower)),
            "the unpickable label over it lets it be hit"
        );
        names.set_pickable(shown, false);
        place_all(&[&names], &mut glyphs, &mut atlas, &viewport);
        assert_eq!(hit(&glyphs[0], center), None);
    }

    //a label attached to a marker shows at the marker as it moves, its own anchor left where it was; detached, or in a view not handed the marker's set, it shows at its own anchor again
    #[test]
    fn an_attached_label_follows_its_marker() {
        let (mut atlas, font) = atlas_with_font();
        let icons = crate::render::icons::IconAtlas::new(1024);
        let viewport = centered(crate::View::Flat(Projection::Equirectangular), 1.0);
        let s = screen(&viewport);
        let disk = crate::render::markers::MarkerStyle::disk(Color::WHITE, 4.0);
        let mut markers = Markers::new();
        let army = markers.add(crate::render::markers::Marker::new(to_point(deg(0.0, 0.0)), disk));
        let mut names = Labels::new();
        let name = names.add(Label {
            attached: Some(MarkerRef::new(&markers, army)),
            ..label(font, deg(0.0, 0.0), "Grant", 0)
        });
        let (mut glyphs, mut sprites) = (LabelGlyphs::default(), SpriteOrder::default());
        let mut drawn_at = |names: &Labels, markers: Option<&Markers>| {
            glyphs.sync(names, &mut atlas);
            let mut sets = Vec::new();
            if let Some(markers) = markers {
                sprites.sync(markers, None, &icons);
                sets.push((&mut sprites, markers));
            }
            place(&mut [(&mut glyphs, names)], &mut sets, &s, SIZE);
            assert!(glyphs.visible(name));
            let slot = glyphs.slots[glyphs.index[name] as usize];
            let anchors: Vec<[f32; 3]> = glyphs.instances[slot.start as usize..(slot.start + slot.len) as usize]
                .iter()
                .map(|g| g.anchor)
                .collect();
            assert!(anchors.windows(2).all(|w| w[0] == w[1]), "every glyph at one anchor");
            glam::Vec3::from(anchors[0]).as_dvec3()
        };
        let near = |a: DVec3, b: DVec3| (a - b).length() < 1e-6;
        assert!(near(drawn_at(&names, Some(&markers)), deg(0.0, 0.0)));
        markers.set_pos(army, to_point(deg(3.0, 4.0)));
        assert!(near(drawn_at(&names, Some(&markers)), deg(3.0, 4.0)), "it follows the marker");
        assert_eq!(dvec(names.get(name).unwrap().anchor), deg(0.0, 0.0), "its own anchor is left as it was");
        assert!(
            near(drawn_at(&names, None), deg(0.0, 0.0)),
            "at its own anchor where the marker's set is not drawn"
        );
        names.set_attached(name, None);
        assert!(near(drawn_at(&names, Some(&markers)), deg(0.0, 0.0)), "and once detached");
    }

    //an attached label's places run on from its marker's drawn edge: a disk's radius along the place's offset, a decal's as the view draws it, nothing along a zero offset
    #[test]
    fn an_attached_label_clears_its_markers_drawn_size() {
        let (mut atlas, font) = atlas_with_font();
        let icons = crate::render::icons::IconAtlas::new(1024);
        let viewport = centered(crate::View::Flat(Projection::Equirectangular), 1.0);
        let s = screen(&viewport);
        let mut markers = Markers::new();
        let town = markers.add(crate::render::markers::Marker::new(
            to_point(deg(0.0, 0.0)),
            crate::render::markers::MarkerStyle::disk(Color::WHITE, 4.0),
        ));
        let mut names = Labels::new();
        let name = names.add(Label {
            attached: Some(MarkerRef::new(&markers, town)),
            ..label(font, deg(0.0, 0.0), "Town", 0)
        });
        let (mut glyphs, mut sprites) = (LabelGlyphs::default(), SpriteOrder::default());
        //the drawn offset of the label's glyphs, against the same label detached
        let mut shift = |names: &mut Labels, markers: &Markers, at_place: LabelPlace| {
            names.set_offset(name, at_place.offset);
            names.set_align(name, at_place.align);
            let mut at = |names: &Labels| {
                glyphs.sync(names, &mut atlas);
                sprites.sync(markers, None, &icons);
                place(&mut [(&mut glyphs, names)], &mut [(&mut sprites, markers)], &s, SIZE);
                let slot = glyphs.slots[glyphs.index[name] as usize];
                let o = glyphs.instances[slot.start as usize].offset;
                DVec2::new(o[0] as f64, -o[1] as f64)
            };
            let attached = at(names);
            names.set_attached(name, None);
            let own = at(names);
            names.set_attached(name, Some(MarkerRef::new(markers, town)));
            attached - own
        };
        let near = |a: DVec2, b: DVec2| (a - b).length() < 1e-3;
        let [corner, _, _, _, right, ..] = LabelPlace::around(3.0);
        assert!(
            near(shift(&mut names, &markers, right), DVec2::new(4.0, 0.0)),
            "a disk's radius to its right"
        );
        let d = 4.0 * std::f64::consts::FRAC_1_SQRT_2;
        assert!(near(shift(&mut names, &markers, corner), DVec2::new(d, -d)), "and along the diagonal");
        assert!(
            near(shift(&mut names, &markers, LabelPlace::default()), DVec2::ZERO),
            "centered on it, unmoved"
        );
        let decal = crate::render::markers::MarkerStyle::disk(Color::WHITE, 4.0).with_size(crate::render::markers::MarkerSize::decal(0.1));
        markers.set_style(town, decal);
        let [l, _, r, _] = s.marker_box(markers.get(town).unwrap(), [0; 4]).unwrap();
        let moved = shift(&mut names, &markers, right);
        assert!(
            moved.x > 10.0 && near(moved, DVec2::new((r - l) * 0.5, 0.0)),
            "a decal's drawn radius: {moved}"
        );
    }

    //a marker or label shows only within its map scales at the view's center (uniform across the view, not by local distance from the camera), a label attached to a marker hidden with it whatever the marker's collision, and a hidden marker is not picked; a mode's name carries its style's scales
    #[test]
    fn items_show_within_their_map_scales() {
        let (mut atlas, font) = atlas_with_font();
        let icons = crate::render::icons::IconAtlas::new(1024);
        let viewport = centered(crate::View::Flat(Projection::Equirectangular), 1.0);
        let s = screen(&viewport);
        let scale = s.rad_per_px(); //radians a logical pixel at the center
        let disk = crate::render::markers::MarkerStyle::disk(Color::WHITE, 4.0);
        let mut markers = Markers::new();
        let town = markers.add(crate::render::markers::Marker::new(to_point(deg(0.0, 0.0)), disk));
        let mut names = Labels::new();
        let name = names.add(Label {
            offset: [0.0, 20.0],
            attached: Some(MarkerRef::new(&markers, town)),
            ..label(font, deg(0.0, 0.0), "Town", 0)
        });
        let river = names.add(label(font, deg(10.0, 0.0), "River", 0));
        let (mut glyphs, mut sprites) = (LabelGlyphs::default(), SpriteOrder::default());
        let mut shown = |names: &Labels, markers: &Markers| {
            glyphs.sync(names, &mut atlas);
            sprites.sync(markers, None, &icons);
            place(&mut [(&mut glyphs, names)], &mut [(&mut sprites, markers)], &s, SIZE);
            (!sprites.hidden(town), glyphs.visible(name), glyphs.visible(river))
        };
        assert_eq!(shown(&names, &markers), (true, true, true));
        names.set_scales(river, ScaleRange::finer_than(scale * 0.5));
        assert_eq!(shown(&names, &markers), (true, true, false), "zoomed out past its scales");
        names.set_scales(river, ScaleRange::coarser_than(scale * 0.5));
        markers.set_scales(town, ScaleRange::coarser_than(scale * 2.0));
        assert_eq!(shown(&names, &markers), (false, false, true), "the attached label hides with its marker");
        markers.set_scales(town, ScaleRange::new(scale * 0.5, scale * 2.0));
        names.set_scales(name, ScaleRange::finer_than(scale * 0.5));
        assert_eq!(shown(&names, &markers), (true, false, true), "a label's own scales hide it alone");
        markers.set_scales(town, ScaleRange::finer_than(scale * 0.5));
        let map = Arc::new(two_quads());
        let rect = Rect::new(ScreenPos::new(0.0, 0.0), SIZE.x as f32, SIZE.y as f32);
        let at = s.project(deg(0.0, 0.0)).unwrap().as_vec2();
        shown(&names, &markers);
        let hit = crate::pick::pick(
            at,
            rect,
            &viewport,
            &[&map],
            |_, _| true,
            |_, _| false,
            &[&markers],
            |_, id| sprites.hidden(id),
            |_, _| None,
            None,
            crate::PickOptions::default(),
        );
        assert!(!matches!(hit.map(|h| h.target), Some(crate::HitTarget::Marker { .. })), "nor picked");
        let map = Arc::new(strip());
        let wide = centered(crate::View::Flat(Projection::Equirectangular), 1.0);
        for (curved, coarser) in [(false, false), (false, true), (true, false), (true, true)] {
            let style = AreaLabelStyle::new(font, Color::WHITE, 4.0, 400.0).warped();
            let style = if curved { style.curved() } else { style };
            let scales = if coarser {
                ScaleRange::coarser_than(scale * 0.5)
            } else {
                ScaleRange::finer_than(scale * 0.5)
            };
            let mut mode = MapMode::new(map.clone());
            mode.set_area_label(AreaId(0), Some(AreaLabel::new("Strip", style.with_scales(scales))));
            let mirror = mirrored(&map, &mode, &[0], &wide);
            let id = mirror.label_of(Named::Area(0)).expect("placed");
            assert_eq!(mirror.store.get(id).unwrap().scales, scales);
            let mut glyphs = LabelGlyphs::default();
            glyphs.sync(&mirror.store, &mut atlas);
            place(&mut [(&mut glyphs, &mirror.store)], &mut [], &screen(&wide), SIZE);
            assert_eq!(
                glyphs.visible(id),
                coarser,
                "a mode's name shows within its style's scales (curved: {curved})"
            );
        }
        //on the globe, items at the center and near the limb share the view's center scale instead of popping in around the camera center
        let globe = centered(crate::View::Globe, 1.5);
        let gs = screen(&globe);
        let gscale = gs.rad_per_px();
        let (center_pt, limb_pt) = (deg(0.0, 0.0), deg(0.0, 45.0));
        assert!(
            1.0 / gs.local_px_per_rad(limb_pt) > gscale * 1.1,
            "the limb's local scale is coarser than the center's"
        );
        let mut gmarkers = Markers::new();
        let at_center = gmarkers.add(crate::render::markers::Marker::new(to_point(center_pt), disk));
        let at_limb = gmarkers.add(crate::render::markers::Marker::new(to_point(limb_pt), disk));
        let mut gsprites = SpriteOrder::default();
        for (cutoff, expect) in [(gscale * 1.05, true), (gscale * 0.95, false)] {
            gmarkers.set_scales(at_center, ScaleRange::finer_than(cutoff));
            gmarkers.set_scales(at_limb, ScaleRange::finer_than(cutoff));
            gsprites.sync(&gmarkers, None, &icons);
            place(&mut [], &mut [(&mut gsprites, &gmarkers)], &gs, SIZE);
            assert_eq!(
                (!gsprites.hidden(at_center), !gsprites.hidden(at_limb)),
                (expect, expect),
                "center and limb markers show and hide together at cutoff {cutoff}"
            );
        }
    }

    //a set's glyphs run warped first, then by z, each run in order of addition; a new z moves a label to its run
    #[test]
    fn glyphs_run_by_z() {
        let (mut atlas, font) = atlas_with_font();
        let mut set = Labels::new();
        let at = deg(0.0, 0.0);
        let flat = LabelStyle::new(font, 14.0, Color::WHITE);
        let top = set.add(Label {
            z: 1,
            ..Label::new(to_point(at), "ab", flat)
        });
        let bottom = set.add(Label {
            z: -1,
            ..Label::new(to_point(at), "c", flat)
        });
        set.add(Label::new(to_point(at), "d", flat));
        set.add(Label {
            z: 5,
            ..Label::new(to_point(at), "ef", LabelStyle::warped(font, 0.01, Color::WHITE))
        });
        let mut glyphs = LabelGlyphs::default();
        glyphs.sync(&set, &mut atlas);
        let runs = |g: &LabelGlyphs| g.runs.iter().map(|r| (r.warped, r.z, r.range.clone())).collect::<Vec<_>>();
        assert_eq!(
            runs(&glyphs),
            [(true, 5, 0..2), (false, -1, 2..3), (false, 1, 3..5), (false, LABEL_Z, 5..6)]
        );
        assert_eq!(glyphs.slots[glyphs.index[bottom] as usize].start, 2);
        set.set_z(top, -1);
        set.set_z(bottom, 2);
        glyphs.sync(&set, &mut atlas);
        assert_eq!(
            runs(&glyphs),
            [(true, 5, 0..2), (false, -1, 2..4), (false, 2, 4..5), (false, LABEL_Z, 5..6)]
        );
        assert_eq!(
            glyphs.slots[glyphs.index[top] as usize].start, 2,
            "first in its new run, added before the others there"
        );
    }

    //a fitted name a label placed before it covers shows at its first alternate that is clear, its glyphs moved there and sized to its clearance there, and goes back to its own place once that is clear again
    #[test]
    fn a_covered_fitted_name_falls_back_to_an_alternate() {
        let (mut atlas, font) = atlas_with_font();
        let viewport = centered(crate::View::Flat(Projection::Equirectangular), 1.0);
        let (own, covered, clear) = (deg(0.0, 0.0), deg(0.0, 20.0), deg(0.0, -20.0));
        let mut names = Labels::new();
        let name = names.add_sized(
            Label::new(to_point(own), "Atlantis", LabelStyle::new(font, 30.0, Color::WHITE)),
            Sizing::Fit {
                clearance: 0.06,
                min_px: 4.0,
                max_px: 30.0,
                hide_above: false,
                alternates: Arc::new([(covered, 0.05), (clear, 0.04)]),
            },
        );
        let mut towns = Labels::new();
        let big = LabelStyle::new(font, 30.0, Color::WHITE);
        let blockers = [own, covered].map(|at| {
            towns.add(Label {
                priority: 9,
                ..Label::new(to_point(at), "Town", big)
            })
        });
        let mut glyphs = [LabelGlyphs::default(), LabelGlyphs::default()];
        let anchor = |g: &LabelGlyphs| {
            let slot = g.slots[g.index[name] as usize];
            (slot.candidate, DVec3::from(g.instances[slot.start as usize].anchor.map(|v| v as f64)))
        };
        place_all(&[&names, &towns], &mut glyphs, &mut atlas, &viewport);
        assert!(blockers.iter().all(|&id| glyphs[1].visible(id)));
        assert!(glyphs[0].visible(name), "falls back rather than hides");
        let (candidate, at) = anchor(&glyphs[0]);
        assert_eq!(candidate, 2);
        assert!(spherical_distance(at, clear) < 1e-6, "drawn at its clear alternate");
        let slot = glyphs[0].slots[0];
        assert!((glyphs[0].instances[slot.start as usize].size as f64 - fit_em_rad(0.04, slot.box_em)).abs() < 1e-6);
        for id in blockers {
            towns.remove(id);
        }
        place_all(&[&names, &towns], &mut glyphs, &mut atlas, &viewport);
        let (candidate, at) = anchor(&glyphs[0]);
        assert_eq!(candidate, 0);
        assert!(spherical_distance(at, own) < 1e-6, "back at its own place");
    }

    //a label's place round its anchor puts its box's aligned point at the anchor shifted by the offset, whatever its text's width: each of the eight places round a point keeps the gap between the point and the box
    #[test]
    fn a_place_aligns_the_box_and_the_places_around_keep_their_gap() {
        let (mut atlas, font) = atlas_with_font();
        let s = screen(&centered(crate::View::Flat(Projection::Equirectangular), 1.0));
        let c = s.project(deg(0.0, 0.0)).unwrap();
        for text in ["Io", "Constantinople"] {
            let box_em = atlas.lay_out(font, text).size;
            let rect = |place: LabelPlace| {
                let label = Label {
                    offset: place.offset,
                    align: place.align,
                    ..Label::new(to_point(deg(0.0, 0.0)), text, LabelStyle::new(font, 14.0, Color::WHITE))
                };
                label_rect(
                    &s,
                    s.max_fit_px_per_rad(),
                    &label,
                    point_at(&label, dvec(label.anchor), &Sizing::Px, box_em, DVec2::ZERO, 0),
                    box_em,
                    SIZE,
                    1.0,
                )
                .unwrap()
            };
            let r = rect(LabelPlace::new([10.0, 0.0], [-1.0, 0.0]));
            assert!(
                (r[0] - (c.x + 10.0)).abs() < 1e-4 && ((r[1] + r[3]) * 0.5 - c.y).abs() < 1e-4,
                "left edge at the offset: {text}"
            );
            let r = rect(LabelPlace::new([0.0, -6.0], [1.0, 1.0]));
            assert!(
                (r[2] - c.x).abs() < 1e-4 && (r[3] - (c.y - 6.0)).abs() < 1e-4,
                "lower right corner at the offset: {text}"
            );
            for place in LabelPlace::around(8.0) {
                let r = rect(place);
                let nearest = DVec2::new(c.x.clamp(r[0], r[2]), c.y.clamp(r[1], r[3]));
                assert!(
                    (nearest.distance(c) - 8.0).abs() < 1e-3,
                    "{place:?} keeps its gap: {}",
                    nearest.distance(c)
                );
            }
        }
    }

    //a point label covered at its own place shows at the first of its fallbacks clear of the label before it, drawn there, and returns once its own place clears
    #[test]
    fn a_covered_point_label_takes_its_first_clear_fallback() {
        let (mut atlas, font) = atlas_with_font();
        let viewport = centered(crate::View::Flat(Projection::Equirectangular), 1.0);
        let s = screen(&viewport);
        let style = LabelStyle::new(font, 12.0, Color::WHITE);
        let [right, below, left] = [
            LabelPlace::new([6.0, 0.0], [-1.0, 0.0]),
            LabelPlace::new([0.0, 6.0], [0.0, -1.0]),
            LabelPlace::new([-6.0, 0.0], [1.0, 0.0]),
        ];
        let mut cities = Labels::new();
        let city = cities.add(Label {
            offset: right.offset,
            align: right.align,
            fallbacks: Arc::new([below, left]),
            ..Label::new(to_point(deg(0.0, 0.0)), "Ur", style)
        });
        //a town over the city's right and below it, but not its left
        let mut towns = Labels::new();
        let cover = |at| Label {
            priority: 9,
            ..Label::new(to_point(at), "Town", style)
        };
        let c = s.project(deg(0.0, 0.0)).unwrap();
        let at = |d: DVec2| s.surface_to_sphere(s.screen_to_surface(c + d)).unwrap();
        let blockers = [towns.add(cover(at(DVec2::new(30.0, 0.0)))), towns.add(cover(at(DVec2::new(0.0, 18.0))))];
        let mut glyphs = [LabelGlyphs::default(), LabelGlyphs::default()];
        place_all(&[&cities, &towns], &mut glyphs, &mut atlas, &viewport);
        assert!(blockers.iter().all(|&b| glyphs[1].visible(b)) && glyphs[0].visible(city));
        let slot = glyphs[0].slots[0];
        assert_eq!(slot.candidate, 2, "at its left, the first clear fallback");
        let at = point_at(
            cities.get(city).unwrap(),
            dvec(cities.get(city).unwrap().anchor),
            &Sizing::Px,
            slot.box_em,
            DVec2::ZERO,
            2,
        );
        let inst = glyphs[0].instances[slot.start as usize];
        assert_eq!(inst.offset, [at.shift.x as f32, -at.shift.y as f32], "drawn there");
        let rect = label_rect(&s, s.max_fit_px_per_rad(), cities.get(city).unwrap(), at, slot.box_em, SIZE, 1.0).unwrap();
        assert!(rect[2] <= c.x - 6.0 + 1e-4, "left of its anchor");
        for b in blockers {
            towns.remove(b);
        }
        place_all(&[&cities, &towns], &mut glyphs, &mut atlas, &viewport);
        let slot = glyphs[0].slots[0];
        assert_eq!(slot.candidate, 0, "back at its own place");
        let own = point_at(
            cities.get(city).unwrap(),
            dvec(cities.get(city).unwrap().anchor),
            &Sizing::Px,
            slot.box_em,
            DVec2::ZERO,
            0,
        )
        .shift;
        assert_eq!(glyphs[0].instances[slot.start as usize].offset, [own.x as f32, -own.y as f32]);
    }

    //a fitted name "Atlantis" at the equator with this clearance (radians) and size bounds, and one fallback place far off; its slot's index in its layer is its id's
    fn atlantis(font: FontId, clearance: f64, max_px: f32) -> (Labels, LabelId) {
        let mut names = Labels::new();
        let name = names.add_sized(
            Label::new(to_point(deg(0.0, 0.0)), "Atlantis", LabelStyle::new(font, max_px, Color::WHITE)),
            Sizing::Fit {
                clearance,
                min_px: 4.0,
                max_px,
                hide_above: false,
                alternates: Arc::new([(deg(0.0, -20.0), clearance * 0.5)]),
            },
        );
        (names, name)
    }

    //where a shown fitted label draws: its anchor's place on screen, its box and its em size, logical pixels
    fn drawn_fit(s: &Screen, glyphs: &LabelGlyphs, label: &Label, id: LabelId) -> (DVec2, [f64; 4], f64) {
        let slot = glyphs.slots[glyphs.index[id] as usize];
        let inst = glyphs.instances[slot.start as usize];
        let at = DVec3::from(inst.anchor.map(|v| v as f64)).normalize();
        let [min_px, max_px] = inst.clamp_px;
        let em = fitted_em(s, at, inst.size as f64, min_px, max_px, false).unwrap();
        let clearance = em * 0.5 * fit_box(slot.box_em).y / {
            let (north, east) = s.local_scales(at);
            north.min(east)
        };
        let rect = label_rect(
            s,
            s.max_fit_px_per_rad(),
            label,
            PointAt {
                anchor: at,
                shift: DVec2::ZERO,
                fit: Some((clearance, 0.0, f32::MAX, false)),
            },
            slot.box_em,
            SIZE,
            1.0,
        )
        .unwrap();
        (s.project(at).unwrap(), rect, em)
    }

    fn overlap(a: [f64; 4], b: [f64; 4]) -> bool {
        a[0] < b[2] && b[0] < a[2] && a[1] < b[3] && b[1] < a[3]
    }

    //a fitted name clamped below the room it has, covered at its own place, slides within the room's box at its own size rather than falling back or hiding, and returns once clear
    #[test]
    fn a_covered_fitted_name_slides_within_its_room() {
        let (mut atlas, font) = atlas_with_font();
        let viewport = centered(crate::View::Flat(Projection::Equirectangular), 1.0);
        let s = screen(&viewport);
        let (names, name) = atlantis(font, 0.15, 12.0);
        let mut towns = Labels::new();
        let town = towns.add(Label {
            priority: 9,
            ..Label::new(to_point(deg(0.0, 0.0)), "T", LabelStyle::new(font, 10.0, Color::WHITE))
        });
        let mut glyphs = [LabelGlyphs::default(), LabelGlyphs::default()];
        place_all(&[&names, &towns], &mut glyphs, &mut atlas, &viewport);
        assert!(glyphs[1].visible(town) && glyphs[0].visible(name));
        assert!(glyphs[0].slots[0].candidate as usize >= SLIDE_BASE, "slid, not fallen back");
        let (c, rect, em) = drawn_fit(&s, &glyphs[0], names.get(name).unwrap(), name);
        let (own, scale) = (s.project(deg(0.0, 0.0)).unwrap(), s.local_scales(deg(0.0, 0.0)));
        assert!((em - 12.0).abs() < 1e-3, "at its own size: {em}");
        let fit = fit_box(glyphs[0].slots[0].box_em);
        let room = DVec2::new(fit.x / fit.y, 1.0) * 0.15 * scale.0.min(scale.1);
        assert!(c.distance(own) > 1.0, "moved");
        let corners = [(rect[0], rect[1]), (rect[2], rect[1]), (rect[0], rect[3]), (rect[2], rect[3])];
        assert!(
            corners.iter().all(|&(x, y)| (DVec2::new(x, y) - own).abs().cmple(room + 1e-6).all()),
            "its box within its room's"
        );
        let town_rect = label_rect(
            &s,
            s.max_fit_px_per_rad(),
            towns.get(town).unwrap(),
            point_at(
                towns.get(town).unwrap(),
                dvec(towns.get(town).unwrap().anchor),
                &Sizing::Px,
                glyphs[1].slots[0].box_em,
                DVec2::ZERO,
                0,
            ),
            glyphs[1].slots[0].box_em,
            SIZE,
            1.0,
        )
        .unwrap();
        assert!(!overlap(rect, town_rect), "clear of its cover");
        towns.remove(town);
        place_all(&[&names, &towns], &mut glyphs, &mut atlas, &viewport);
        assert_eq!(glyphs[0].slots[0].candidate, 0, "back at its own place");
    }

    //a fitted name that fills its room, a label placed before it just over its edge, shrinks clear of that label rather than falling back or hiding
    #[test]
    fn a_fitted_name_filling_its_room_shrinks_clear_of_its_cover() {
        let (mut atlas, font) = atlas_with_font();
        let viewport = centered(crate::View::Flat(Projection::Equirectangular), 1.0);
        let s = screen(&viewport);
        let (names, name) = atlantis(font, 0.03, 100.0);
        let mut glyphs = [LabelGlyphs::default(), LabelGlyphs::default()];
        place_all(&[&names], &mut glyphs[..1], &mut atlas, &viewport);
        let (_, own_rect, own_em) = drawn_fit(&s, &glyphs[0], names.get(name).unwrap(), name);
        assert!(own_em < 100.0, "fills its room: {own_em}");
        //a town whose left edge reaches a pixel into the name's right end
        let mut towns = Labels::new();
        let style = LabelStyle::new(font, 10.0, Color::WHITE);
        let half = atlas.lay_out(font, "T").size.x as f64 * 10.0 * 0.5;
        let at = s
            .surface_to_sphere(s.screen_to_surface(DVec2::new(own_rect[2] - 1.0 + half, 0.5 * (own_rect[1] + own_rect[3]))))
            .unwrap();
        let town = towns.add(Label {
            priority: 9,
            ..Label::new(to_point(at), "T", style)
        });
        place_all(&[&names, &towns], &mut glyphs, &mut atlas, &viewport);
        assert!(glyphs[1].visible(town) && glyphs[0].visible(name));
        assert!(
            glyphs[0].slots[0].candidate as usize >= SLIDE_BASE,
            "slid, not fallen back: {}",
            glyphs[0].slots[0].candidate
        );
        let (_, rect, em) = drawn_fit(&s, &glyphs[0], names.get(name).unwrap(), name);
        assert!(em < own_em * 0.99 && em >= 4.0, "smaller: {em} of {own_em}");
        let town_rect = label_rect(
            &s,
            s.max_fit_px_per_rad(),
            towns.get(town).unwrap(),
            point_at(
                towns.get(town).unwrap(),
                dvec(towns.get(town).unwrap().anchor),
                &Sizing::Px,
                glyphs[1].slots[0].box_em,
                DVec2::ZERO,
                0,
            ),
            glyphs[1].slots[0].box_em,
            SIZE,
            1.0,
        )
        .unwrap();
        assert!(!overlap(rect, town_rect), "clear of its cover");
    }

    //a curved name whose middle a label placed before it covers shows along a window of its line clear of that label, smaller, and keeps its place there while it fits
    #[test]
    fn a_curved_name_covered_in_its_middle_takes_a_window_of_its_line() {
        let (mut atlas, font) = atlas_with_font();
        let map = Arc::new(strip());
        let viewport = centered(crate::View::Flat(Projection::Equirectangular), 1.4);
        let s = screen(&viewport);
        let mut mode = MapMode::new(map.clone());
        mode.set_area_label(
            AreaId(0),
            Some(AreaLabel::new("Strip", AreaLabelStyle::new(font, Color::WHITE, 4.0, 400.0).curved())),
        );
        let mirror = mirrored(&map, &mode, &[0], &viewport);
        let mut towns = Labels::new();
        let town = towns.add(Label {
            priority: 9,
            z: AREA_NAME_Z,
            ..Label::new(to_point(deg(0.0, 0.0)), "T", LabelStyle::new(font, 40.0, Color::WHITE))
        });
        let mut glyphs = [LabelGlyphs::default(), LabelGlyphs::default()];
        let whole = {
            glyphs[0].sync(&mirror.store, &mut atlas);
            let slot = glyphs[0].slots[0];
            footprint(
                &s,
                s.max_fit_px_per_rad(),
                &mirror.store.slot(slot.id).unwrap(),
                &glyphs[0],
                &slot,
                SIZE,
                0,
            )
            .unwrap()
        };
        place_all(&[&mirror.store, &towns], &mut glyphs, &mut atlas, &viewport);
        let slot = glyphs[0].slots[0];
        assert!(glyphs[0].visible(slot.id) && glyphs[1].visible(town));
        assert!(slot.candidate > 0, "not along its whole line");
        let view = mirror.store.slot(slot.id).unwrap();
        let window = footprint(&s, s.max_fit_px_per_rad(), &view, &glyphs[0], &slot, SIZE, slot.candidate as usize).unwrap();
        let blocker = footprint_of(&towns, &mut glyphs[1], &mut atlas, town, &viewport).unwrap().boxes[0];
        let clear = |b: &[f64; 4]| b[2] <= blocker[0] || blocker[2] <= b[0] || b[3] <= blocker[1] || blocker[3] <= b[1];
        assert!(window.boxes.iter().all(clear), "clear of the town");
        assert!(bounds(&window).1.x < bounds(&whole).1.x, "shorter than along the whole line");
        place_all(&[&mirror.store, &towns], &mut glyphs, &mut atlas, &viewport);
        assert_eq!(glyphs[0].slots[0].candidate, slot.candidate, "stays put");
    }

    //a name carries its style's z and collision into the store, a straight one its fallback places once blocked (searched for them though the view has not moved) and a warped curved one its text fitted to the windows of its line, each a shorter stretch of it
    #[test]
    fn a_name_carries_its_z_collision_and_fallbacks() {
        let (_, font) = atlas_with_font();
        let map = Arc::new(strip());
        let viewport = centered(crate::View::Flat(Projection::Equirectangular), 1.4);
        let style = AreaLabelStyle::new(font, Color::WHITE, 4.0, 400.0)
            .with_z(-2)
            .with_collision(Collision::Block);
        for style in [style, style.curved().warped()] {
            let mut mode = MapMode::new(map.clone());
            mode.set_area_label(AreaId(0), Some(AreaLabel::new("Strip", style)));
            let mut mirror = mirrored(&map, &mode, &[0], &viewport);
            if !style.warped {
                let slot = mirror.store.slots().next().unwrap();
                assert!(
                    matches!(slot.sizing, Sizing::Fit { alternates, .. } if alternates.is_empty()),
                    "none until blocked"
                );
                mirror.place_names(&map, &mut atlas_with_font().0, &screen(&viewport), SIZE, None, |_| true);
            }
            let slot = mirror.store.slots().next().unwrap();
            assert_eq!((slot.label.z, slot.label.collision), (-2, Collision::Block));
            match slot.sizing {
                Sizing::Fit { alternates, .. } => assert!(!style.curved && !alternates.is_empty()),
                Sizing::Curve { surface: Some(fit), .. } => {
                    assert!(style.warped && !fit.alternates.is_empty());
                    let length = |s: &Stretch| s.to - s.from;
                    assert!(fit.alternates.iter().all(|a| length(a) < length(&fit.stretch)), "{fit:?}");
                }
                other => panic!("{other:?}"),
            }
        }
    }

    //a straight name a town covers is marked blocked, so on the next frame, the view still, it finds its fallback places and shows at one, clear of the town
    #[test]
    fn a_blocked_name_finds_its_fallbacks_on_the_next_frame() {
        let (mut atlas, font) = atlas_with_font();
        let map = Arc::new(strip());
        let viewport = centered(crate::View::Flat(Projection::Equirectangular), 1.4);
        let s = screen(&viewport);
        let mut mode = MapMode::new(map.clone());
        mode.set_area_label(
            AreaId(0),
            Some(AreaLabel::new("Strip", AreaLabelStyle::new(font, Color::WHITE, 4.0, 400.0))),
        );
        let mut mirror = ModeLabels::default();
        mirror.sync(&map, &mode, None, &[0], GroupChanges::All);
        let mut towns = Labels::new();
        let pole = map.area_anchor(AreaId(0)).pos;
        let town = towns.add(Label {
            priority: 9,
            z: AREA_NAME_Z,
            ..Label::new(pole, "T", LabelStyle::new(font, 30.0, Color::WHITE))
        });
        let mut glyphs = [LabelGlyphs::default(), LabelGlyphs::default()];
        let mut frame = |mirror: &mut ModeLabels, glyphs: &mut [LabelGlyphs; 2]| {
            let names = &glyphs[0];
            mirror.place_names(&map, &mut atlas_with_font().0, &s, SIZE, None, |id| names.blocked(id));
            place_all(&[&mirror.store, &towns], glyphs, &mut atlas, &viewport);
            mirror.label_of(Named::Area(0)).unwrap()
        };
        let name = frame(&mut mirror, &mut glyphs);
        assert!(!glyphs[0].visible(name) && glyphs[0].blocked(name) && glyphs[1].visible(town));
        let name = frame(&mut mirror, &mut glyphs);
        let slot = glyphs[0].slots[glyphs[0].index[name] as usize];
        assert!(glyphs[0].visible(name) && slot.candidate > 0, "shown at a fallback");
    }

    //two disjoint quads, the second larger, with no area around them
    fn two_quads() -> Map {
        let mut b = MapBuilder::default();
        for (q, (lon, half)) in [(-20.0, 4.0), (20.0, 8.0)].into_iter().enumerate() {
            let base = b.vertices.len() as u32;
            for (lat, dlon) in [(-half, -half), (-half, half), (half, half), (half, -half)] {
                b.vertices.push(Vertex {
                    pos: to_point(deg(lat, lon + dlon)),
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
                id: None,
            });
        }
        b.build()
    }

    //the mode's labels as a view of this viewport mirrors them, every name placed
    fn mirrored(map: &Map, mode: &MapMode, groups: &[u32], viewport: &Viewport) -> ModeLabels {
        let mut mirror = ModeLabels::default();
        mirror.sync(map, mode, None, groups, GroupChanges::All);
        mirror.place_names(map, &mut atlas_with_font().0, &screen(viewport), SIZE, None, |_| false);
        mirror
    }

    //the mirror adds, rewrites and drops the mode's area and group labels, each placed in its areas as they lie on screen, and a group's label moves once its areas change
    #[test]
    fn mode_labels_follow_the_mode_and_the_groups() {
        let (_, font) = atlas_with_font();
        let map = Arc::new(two_quads());
        let (a0, a1) = (AreaId(0), AreaId(1));
        let style = AreaLabelStyle::new(font, Color::WHITE, 6.0, 40.0);
        let mut mode = MapMode::new(map.clone());
        mode.set_area_label(a0, Some(AreaLabel::new("West", style)));
        mode.set_group_label(7, Some(AreaLabel::new("Realm", style.with_priority(3))));
        let s = screen(&centered(crate::View::Flat(Projection::Equirectangular), 1.4));
        let seen = |mode: &MapMode| LabelsSeen {
            areas: mode.area_labels_stamp(),
            groups: mode.group_labels_stamp(),
        };
        let mut mirror = ModeLabels::default();
        mirror.sync(&map, &mode, None, &[7, 0], GroupChanges::All);
        assert_eq!(mirror.store.len(), 0, "placed only once the view has looked");
        mirror.place_names(&map, &mut atlas_with_font().0, &s, SIZE, None, |_| false);
        let realm = mirror.label_of(Named::Group(7)).unwrap();
        let west = mirror.label_of(Named::Area(0)).unwrap();
        let in_area = |m: &ModeLabels, id: LabelId| map.area_at(m.store.get(id).unwrap().anchor, 1e-7);
        assert_eq!(in_area(&mirror, west), Some(a0));
        assert_eq!(in_area(&mirror, realm), Some(a0), "the group is area 0 alone");
        assert_eq!(mirror.store.get(realm).unwrap().priority, 3);
        let s0 = seen(&mode);
        mirror.sync(&map, &mode, Some(s0), &[7, 7], GroupChanges::Some(vec![0, 7]));
        mirror.place_names(&map, &mut atlas_with_font().0, &s, SIZE, None, |_| false);
        assert_eq!(in_area(&mirror, realm), Some(a1), "the larger quad joined, roomier");
        mode.set_group_label(7, Some(AreaLabel::new("Empire", style)));
        mode.set_area_label(a0, None);
        mode.set_area_label(a1, Some(AreaLabel::new("East", style)));
        mirror.sync(&map, &mode, Some(s0), &[7, 7], GroupChanges::Some(vec![]));
        mirror.place_names(&map, &mut atlas_with_font().0, &s, SIZE, None, |_| false);
        assert_eq!(mirror.label_of(Named::Group(7)), Some(realm));
        assert_eq!(mirror.store.get(realm).unwrap().text, "Empire", "rewritten in place");
        assert!(mirror.label_of(Named::Area(0)).is_none() && mirror.label_of(Named::Area(1)).is_some());
        let s1 = seen(&mode);
        mode.set_group_label(7, None);
        mirror.sync(&map, &mode, Some(s1), &[7, 7], GroupChanges::Some(vec![]));
        assert!(mirror.label_of(Named::Group(7)).is_none() && mirror.store.len() == 1);
        let s2 = seen(&mode);
        mode.set_group_label(8, Some(AreaLabel::new("Nowhere", style)));
        mirror.sync(&map, &mode, Some(s2), &[7, 7], GroupChanges::Some(vec![]));
        mirror.place_names(&map, &mut atlas_with_font().0, &s, SIZE, None, |_| false);
        assert!(mirror.label_of(Named::Group(8)).is_none(), "a group without areas draws no label");
    }

    //a bloc's name covers every area of its groups, numbered apart from the groups (bloc 1's turn searches on the first move, so it finds the roomier quad at once), follows their membership, and goes once its label is cleared or its groups hold no area
    #[test]
    fn bloc_labels_span_their_groups() {
        let (_, font) = atlas_with_font();
        let map = Arc::new(two_quads());
        let (a0, a1) = (AreaId(0), AreaId(1));
        let style = AreaLabelStyle::new(font, Color::WHITE, 6.0, 40.0);
        let mut mode = MapMode::new(map.clone());
        mode.set_bloc_label(1, &[1, 4, 1], Some(AreaLabel::new("Pact", style)));
        let stamp = mode.group_labels_stamp();
        mode.set_bloc_label(1, &[4, 1], Some(AreaLabel::new("Pact", style)));
        assert_eq!(mode.group_labels_stamp(), stamp, "the same groups in another order change nothing");
        mode.set_group_label(1, Some(AreaLabel::new("Realm", style)));
        let s = screen(&centered(crate::View::Flat(Projection::Equirectangular), 1.4));
        let seen = |mode: &MapMode| LabelsSeen {
            areas: mode.area_labels_stamp(),
            groups: mode.group_labels_stamp(),
        };
        let place = |mirror: &mut ModeLabels| mirror.place_names(&map, &mut atlas_with_font().0, &s, SIZE, None, |_| false);
        let in_area = |m: &ModeLabels, id: LabelId| map.area_at(m.store.get(id).unwrap().anchor, 1e-7);
        let mut mirror = ModeLabels::default();
        mirror.sync(&map, &mode, None, &[1, 5], GroupChanges::All);
        place(&mut mirror);
        assert_eq!(mirror.names[&Named::Bloc(1)].members, [a0]);
        assert!(
            mirror.label_of(Named::Group(1)).is_some() && mirror.label_of(Named::Bloc(1)).is_some(),
            "two names"
        );
        let s0 = seen(&mode);
        mirror.sync(&map, &mode, Some(s0), &[1, 4], GroupChanges::Some(vec![5, 4]));
        place(&mut mirror);
        assert_eq!(mirror.names[&Named::Bloc(1)].members, [a0, a1], "area 1 joined one of its groups");
        assert_eq!(
            in_area(&mirror, mirror.label_of(Named::Bloc(1)).unwrap()),
            Some(a1),
            "the larger quad, roomier"
        );
        mirror.sync(&map, &mode, Some(s0), &[5, 5], GroupChanges::Some(vec![1, 4, 5]));
        assert!(mirror.label_of(Named::Bloc(1)).is_none(), "its groups hold no area");
        mirror.sync(&map, &mode, Some(s0), &[4, 4], GroupChanges::Some(vec![4, 5]));
        place(&mut mirror);
        assert!(mirror.label_of(Named::Bloc(1)).is_some(), "back once they do");
        let s1 = seen(&mode);
        mode.set_bloc_label(1, &[], None);
        mirror.sync(&map, &mode, Some(s1), &[4, 4], GroupChanges::Some(vec![]));
        assert!(!mirror.names.contains_key(&Named::Bloc(1)) && mirror.store.is_empty());
    }

    #[test]
    fn a_view_keeps_only_the_kinds_of_name_it_shows() {
        let (_, font) = atlas_with_font();
        let map = Arc::new(two_quads());
        let style = AreaLabelStyle::new(font, Color::WHITE, 6.0, 40.0);
        let mut mode = MapMode::new(map.clone());
        mode.set_area_label(AreaId(0), Some(AreaLabel::new("Shire", style)));
        mode.set_group_label(1, Some(AreaLabel::new("Realm", style)));
        mode.set_bloc_label(1, &[1, 4], Some(AreaLabel::new("Pact", style)));
        let seen = |mode: &MapMode| LabelsSeen {
            areas: mode.area_labels_stamp(),
            groups: mode.group_labels_stamp(),
        };
        let keys = |m: &ModeLabels| m.names.keys().copied().collect::<Vec<_>>();
        let mut mirror = ModeLabels::default();
        mirror.set_shown(NamesShown {
            groups: false,
            ..NamesShown::ALL
        });
        mirror.sync(&map, &mode, None, &[1, 4], GroupChanges::All);
        assert_eq!(keys(&mirror), [Named::Area(0), Named::Bloc(1)]);
        let s0 = seen(&mode);
        mode.set_group_label(4, Some(AreaLabel::new("March", style)));
        mirror.sync(&map, &mode, Some(s0), &[1, 4], GroupChanges::All);
        assert_eq!(keys(&mirror), [Named::Area(0), Named::Bloc(1)], "a group label set since stays out");
        mirror.set_shown(NamesShown::ALL);
        mirror.sync(&map, &mode, Some(seen(&mode)), &[1, 4], GroupChanges::Some(vec![]));
        assert_eq!(
            keys(&mirror),
            [Named::Area(0), Named::Group(1), Named::Group(4), Named::Bloc(1)],
            "shown again, every one is taken in"
        );
        mirror.set_shown(NamesShown {
            areas: false,
            blocs: false,
            ..NamesShown::ALL
        });
        mirror.sync(&map, &mode, Some(seen(&mode)), &[1, 4], GroupChanges::Some(vec![]));
        assert_eq!(keys(&mirror), [Named::Group(1), Named::Group(4)]);
        mirror.set_shown(NamesShown::NONE);
        mirror.sync(&map, &mode, Some(seen(&mode)), &[1, 4], GroupChanges::Some(vec![]));
        assert!(mirror.names.is_empty() && mirror.store.is_empty());
    }

    //with a deadline already past, each call places one name, never-placed ones first by priority; once the view moves every name is placed again, the others keeping their place meanwhile
    #[test]
    fn names_are_placed_a_few_a_frame() {
        let (_, font) = atlas_with_font();
        let map = Arc::new(two_quads());
        let style = AreaLabelStyle::new(font, Color::WHITE, 6.0, 40.0);
        let mut mode = MapMode::new(map.clone());
        mode.set_area_label(AreaId(0), Some(AreaLabel::new("West", style)));
        mode.set_area_label(AreaId(1), Some(AreaLabel::new("East", style.with_priority(2))));
        let s = screen(&centered(crate::View::Flat(Projection::Equirectangular), 1.4));
        let mut mirror = ModeLabels::default();
        mirror.sync(&map, &mode, None, &[0, 1], GroupChanges::All);
        let past = Some(Instant::now());
        mirror.place_names(&map, &mut atlas_with_font().0, &s, SIZE, past, |_| false);
        assert!(
            mirror.label_of(Named::Area(1)).is_some() && mirror.label_of(Named::Area(0)).is_none(),
            "the higher priority first"
        );
        mirror.place_names(&map, &mut atlas_with_font().0, &s, SIZE, past, |_| false);
        let (west, east) = (mirror.label_of(Named::Area(0)).unwrap(), mirror.label_of(Named::Area(1)).unwrap());
        mirror.view_moved();
        let moved = screen(&centered(crate::View::Globe, 1.4));
        mirror.place_names(&map, &mut atlas_with_font().0, &moved, SIZE, past, |_| false);
        assert_eq!(mirror.names.values().filter(|n| n.placed == Some(mirror.generation)).count(), 1);
        assert_eq!(
            (mirror.label_of(Named::Area(0)), mirror.label_of(Named::Area(1))),
            (Some(west), Some(east)),
            "both still shown"
        );
        mirror.place_names(&map, &mut atlas_with_font().0, &moved, SIZE, past, |_| false);
        assert!(mirror.names.values().all(|n| n.placed == Some(mirror.generation)));
    }

    //a long, thin box
    fn strip() -> Map {
        let mut b = MapBuilder::default();
        for (lat, lon) in [(-3.0, -25.0), (-3.0, 25.0), (3.0, 25.0), (3.0, -25.0)] {
            b.vertices.push(Vertex {
                pos: to_point(deg(lat, lon)),
                tag: b.vertices.len() as u64,
            });
        }
        for k in 0..4 {
            b.edges.push(Edge {
                v0: VertexId(k),
                v1: VertexId((k + 1) % 4),
                tag: k as u64,
            });
        }
        b.areas.push(Area {
            cycles: vec![(0..4).map(|i| (EdgeId(i), false)).collect()],
            tag: 0,
            id: None,
        });
        b.build()
    }

    //the centers of a label's boxes, left to right as placed
    fn box_centers(f: &Footprint) -> Vec<DVec2> {
        f.boxes.iter().map(|b| DVec2::new(b[0] + b[2], b[1] + b[3]) * 0.5).collect()
    }

    //where a placed path label's glyphs draw (logical pixels, y down) and the way each faces (y up), as text.wgsl puts them: the anchor projected, then the offset along and across the way its tangent steps on screen
    fn drawn(glyphs: &LabelGlyphs, slot: &Slot, s: &Screen) -> Vec<(DVec2, DVec2)> {
        glyphs.instances[slot.start as usize..(slot.start + slot.len) as usize]
            .iter()
            .map(|g| {
                let anchor = DVec3::from(g.anchor.map(|v| v as f64)).normalize();
                let dir = s.step_dir(anchor, DVec3::from(g.tangent.map(|v| v as f64))).unwrap();
                let shift = dir * g.offset[0] as f64 + dir.perp() * g.offset[1] as f64;
                (s.project(anchor).unwrap() + DVec2::new(shift.x, -shift.y), dir)
            })
            .collect()
    }

    //the largest turn from one glyph's way to the next's, radians
    fn max_turn(drawn: &[(DVec2, DVec2)]) -> f64 {
        drawn
            .windows(2)
            .map(|w| w[0].1.perp_dot(w[1].1).atan2(w[0].1.dot(w[1].1)).abs())
            .fold(0.0, f64::max)
    }

    //a label's footprint in this view, synced and unplaced
    fn footprint_of(set: &Labels, glyphs: &mut LabelGlyphs, atlas: &mut GlyphAtlas, id: LabelId, viewport: &Viewport) -> Option<Footprint> {
        glyphs.sync(set, atlas);
        let s = screen(viewport);
        let slot = glyphs.slots[glyphs.index[id] as usize];
        footprint(&s, s.max_fit_px_per_rad(), &set.slot(id).unwrap(), glyphs, &slot, SIZE, 0)
    }

    //the box round all of a footprint's boxes, and its width and height
    fn bounds(f: &Footprint) -> ([f64; 4], DVec2) {
        let b = f
            .boxes
            .iter()
            .fold([f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY], |a, b| {
                [a[0].min(b[0]), a[1].min(b[1]), a[2].max(b[2]), a[3].max(b[3])]
            });
        (b, DVec2::new(b[2] - b[0], b[3] - b[1]))
    }

    //a warped label is boxed glyph by glyph as drawn: the size a flat label of its em on screen takes where the globe faces the eye, squeezed across toward the limb, stretched toward the Mercator pole, whole across the flat map's seam, and hidden below its least size; its glyphs sit in the layer's warped run, ahead of the flat ones
    #[test]
    fn a_warped_label_is_boxed_as_drawn() {
        let (mut atlas, font) = atlas_with_font();
        let em_rad = 0.04;
        let mut set = Labels::new();
        let warped = |at| Label::new(to_point(at), "HHHH", LabelStyle::warped(font, em_rad, Color::WHITE));
        let flat_first = set.add(label(font, deg(30.0, 30.0), "Flat", 0));
        let middle = set.add(warped(deg(0.0, 0.0)));
        let globe = centered(crate::View::Globe, 2.0);
        let s = screen(&globe);
        let horizon_lon = (0..=9000)
            .map(|k| k as f64 * 0.01)
            .take_while(|&lon| s.project(deg(0.0, lon)).is_some())
            .last()
            .unwrap();
        let toward_limb = set.add(warped(deg(0.0, horizon_lon - 15.0)));
        let limb = set.add(warped(deg(0.0, horizon_lon)));
        let north = set.add(warped(deg(60.0, 0.0)));
        let seam = set.add(warped(deg(0.0, 179.0)));
        let mut glyphs = LabelGlyphs::default();
        let f = footprint_of(&set, &mut glyphs, &mut atlas, middle, &globe).expect("shows");
        assert_eq!(f.boxes.len(), 4, "a box per glyph");
        assert_eq!(
            glyphs.runs.first(),
            Some(&Run {
                warped: true,
                z: LABEL_Z,
                range: 0..20
            }),
            "the warped labels' glyphs run first"
        );
        assert!(glyphs.instances[..20].iter().all(|g| g.flags & (WARPED | TURNED | SIZE_FIT) == WARPED));
        assert_eq!(glyphs.slots.last().unwrap().id, flat_first, "the flat label after them");
        let em_px = em_rad * screen(&globe).local_px_per_rad(deg(0.0, 0.0));
        let flat = set.add(Label::new(
            to_point(deg(0.0, 0.0)),
            "HHHH",
            LabelStyle::new(font, em_px as f32, Color::WHITE),
        ));
        let flat = footprint_of(&set, &mut glyphs, &mut atlas, flat, &globe).unwrap();
        let (_, size) = bounds(&f);
        let (_, flat_size) = bounds(&flat);
        assert!(
            (size - flat_size).abs().max_element() < 0.06 * flat_size.x,
            "{size:?} as a flat label's {flat_size:?}"
        );
        let (_, turned) = bounds(&footprint_of(&set, &mut glyphs, &mut atlas, toward_limb, &globe).unwrap());
        assert!(
            turned.x < 0.7 * size.x && turned.y > 0.8 * size.y,
            "foreshortened across: {turned:?} vs {size:?}"
        );
        let (b, _) = bounds(&footprint_of(&set, &mut glyphs, &mut atlas, limb, &globe).expect("its near side shows"));
        let horizon_x = (0..=900)
            .map(|k| deg(0.0, k as f64 * 0.1))
            .filter_map(|p| s.project(p))
            .map(|q| q.x)
            .fold(0.0, f64::max);
        assert!(b[2] <= horizon_x + 0.5, "cut at the horizon: {b:?} past {horizon_x}");
        let p = |x: f64| exp_map(deg(0.0, horizon_lon), local_east(deg(0.0, horizon_lon)), DVec2::new(x, 0.0));
        assert!(
            s.project(p(-2.0 * em_rad)).is_some() && s.project(p(2.0 * em_rad)).is_none(),
            "the label straddles the horizon"
        );
        let mercator = centered(crate::View::Flat(Projection::Mercator), 3.0);
        let (_, low) = bounds(&footprint_of(&set, &mut glyphs, &mut atlas, middle, &mercator).unwrap());
        let (_, high) = bounds(&footprint_of(&set, &mut glyphs, &mut atlas, north, &mercator).unwrap());
        assert!(
            (high.x / low.x - 2.0).abs() < 0.15 && (high.y / low.y - 2.0).abs() < 0.3,
            "twice as large at 60°: {high:?} vs {low:?}"
        );
        let mut over_seam = Viewport::flat(crate::Camera2D::default(), Projection::Equirectangular);
        over_seam.set_anchor(0.0, std::f64::consts::PI, 1.0);
        let f = footprint_of(&set, &mut glyphs, &mut atlas, seam, &over_seam).expect("shows across the seam");
        let (b, across) = bounds(&f);
        assert!(across.x < 0.25 * SIZE.x, "whole, not torn across the screen: {b:?}");
        assert!(
            b[0] < SIZE.x * 0.5 && b[2] > SIZE.x * 0.5,
            "it straddles the seam at the view's middle: {b:?}"
        );
        let style = LabelStyle::warped(font, em_rad, Color::WHITE);
        set.set_style(
            middle,
            LabelStyle {
                size: TextSize::Warped {
                    em_rad,
                    min_px: 2.0 * em_px as f32,
                },
                ..style
            },
        );
        assert!(
            footprint_of(&set, &mut glyphs, &mut atlas, middle, &globe).is_none(),
            "smaller than its least size"
        );
    }

    //painted text reads with its top toward north in every view, whichever way its path runs, or northward along a meridian: past the pole of a polar map it reads upside down on screen rather than turning over, and it is laid the same way on the surface in every view
    #[test]
    fn warped_text_is_north_up_in_every_view() {
        let (mut atlas, font) = atlas_with_font();
        let path: Vec<DVec3> = (0..=8).map(|k| deg(60.0, 150.0 + 5.0 * k as f64)).collect();
        let reversed: Vec<DVec3> = path.iter().rev().copied().collect();
        let style = LabelStyle::warped(font, 0.03, Color::WHITE);
        let mut set = Labels::new();
        let ahead = set.add(Label::along(to_points(&path).to_vec(), "Northward", style));
        let back = set.add(Label::along(to_points(&reversed).to_vec(), "Northward", style));
        let mut glyphs = LabelGlyphs::default();
        let mut facing = Viewport {
            view: crate::View::Globe,
            ..Viewport::default()
        };
        facing.set_anchor(60f64.to_radians(), 170f64.to_radians(), 1.5);
        let mut polar = Viewport::flat(crate::Camera2D::default(), Projection::AzimuthalEquidistant);
        polar.set_anchor(FRAC_PI_2, 0.0, 2.0); //lon 0 down, so the path, near lon 180, lies past the pole
        let mut laid = Vec::new();
        for viewport in [facing, polar] {
            for id in [ahead, back] {
                let g = footprint_of(&set, &mut glyphs, &mut atlas, id, &viewport).expect("shows").glyphs;
                assert!(g.iter().all(|g| g.anchor.cross(g.tangent).y > 0.0), "its top toward north");
                laid.push(g.iter().map(|g| g.anchor).collect::<Vec<_>>());
            }
        }
        let s = screen(&facing);
        assert!(
            s.project(laid[0][1]).unwrap().x > s.project(laid[0][0]).unwrap().x,
            "left to right where north is up"
        );
        let p = screen(&polar);
        assert!(
            p.project(laid[2][1]).unwrap().x < p.project(laid[2][0]).unwrap().x,
            "right to left past the pole"
        );
        let apart = laid
            .iter()
            .flat_map(|l| l.iter().zip(&laid[0]).map(|(a, b)| spherical_distance(*a, *b)))
            .fold(0.0, f64::max);
        assert!(apart < 1e-9, "the same on the surface whichever way and in whichever view: {apart}");
        let meridian: Vec<DVec3> = (0..=8).map(|k| deg(40.0 + 4.0 * k as f64, 170.0 + 0.5 * k as f64)).collect();
        let reversed: Vec<DVec3> = meridian.iter().rev().copied().collect();
        for path in [meridian, reversed] {
            let id = set.add(Label::along(to_points(&path).to_vec(), "Northward", style));
            for viewport in [facing, polar] {
                let g = footprint_of(&set, &mut glyphs, &mut atlas, id, &viewport).expect("shows").glyphs;
                assert!(g.windows(2).all(|w| w[1].anchor.y > w[0].anchor.y), "reads northward along a meridian");
            }
        }
    }

    //a warped path label lies along its path on the surface, its glyphs spaced by their advances in radians whatever the view, reading left to right on screen whichever way the path runs, down off it by its offset in em
    #[test]
    fn a_warped_path_label_lies_along_its_path() {
        let (mut atlas, font) = atlas_with_font();
        let em_rad = 0.03;
        let path: Vec<DVec3> = (0..=12).map(|k| deg(10.0 * (k as f64 * 0.5).sin(), -30.0 + 5.0 * k as f64)).collect();
        let reversed: Vec<DVec3> = path.iter().rev().copied().collect();
        let style = LabelStyle::warped(font, em_rad, Color::WHITE);
        let mut set = Labels::new();
        let ahead = set.add(Label::along(to_points(&path).to_vec(), "Riverrun", style));
        let back = set.add(Label::along(to_points(&reversed).to_vec(), "Riverrun", style));
        let down = set.add(Label {
            offset: [0.0, 1.0],
            ..Label::along(to_points(&path).to_vec(), "Riverrun", style)
        });
        let mut glyphs = LabelGlyphs::default();
        for viewport in [centered(crate::View::Globe, 1.5), centered(crate::View::Flat(Projection::Mercator), 1.5)] {
            let s = screen(&viewport);
            let laid = |id, glyphs: &mut LabelGlyphs, atlas: &mut GlyphAtlas| footprint_of(&set, glyphs, atlas, id, &viewport).expect("shows").glyphs;
            for id in [ahead, back] {
                let g = laid(id, &mut glyphs, &mut atlas);
                assert_eq!(g.len(), 8);
                for w in g.windows(2) {
                    let gap = spherical_distance(w[0].anchor, w[1].anchor);
                    assert!(gap > 0.3 * em_rad && gap < 1.0 * em_rad, "spaced by its advances: {gap}");
                    assert!(s.project(w[1].anchor).unwrap().x > s.project(w[0].anchor).unwrap().x, "left to right");
                }
                for x in &g {
                    let near = path
                        .windows(2)
                        .map(|w| spherical_distance(x.anchor, nearest_point_on_arc(x.anchor, w[0], w[1])))
                        .fold(f64::MAX, f64::min);
                    assert!(near < 0.05 * em_rad, "on the path: {near}");
                    assert_eq!((x.size, x.offset), (em_rad as f32, [0.0, 0.0]));
                }
            }
            let g = laid(down, &mut glyphs, &mut atlas);
            assert_eq!(g[0].offset, [0.0, -1.0], "an em down off the path");
        }
        let short = set.add(Label::along(to_points(&[deg(0.0, 0.0), deg(0.0, 1.0)]).to_vec(), "Riverrun", style));
        assert!(
            footprint_of(&set, &mut glyphs, &mut atlas, short, &centered(crate::View::Globe, 1.5)).is_none(),
            "a path shorter than its text"
        );
    }

    //a warped area name is fitted once to its whole area on the surface, at its pole or along a curved line through it: the same place and size whatever the view, kept as the view moves, and shown under its size bounds without clamping
    #[test]
    fn a_warped_area_name_is_fitted_once_on_the_surface() {
        let (mut atlas, font) = atlas_with_font();
        let map = Arc::new(strip());
        let style = AreaLabelStyle::new(font, Color::WHITE, 4.0, 400.0).warped();
        for curved in [false, true] {
            let style = if curved { style.curved() } else { style };
            let mut mode = MapMode::new(map.clone());
            mode.set_area_label(AreaId(0), Some(AreaLabel::new("Strip", style)));
            let near = centered(crate::View::Flat(Projection::Equirectangular), 0.3);
            let mut mirror = mirrored(&map, &mode, &[0], &near);
            let id = mirror.label_of(Named::Area(0)).expect("placed though the view shows a sliver of it");
            let before = (mirror.store.slot(id).unwrap().sizing.clone(), mirror.store.stamp());
            assert!(mirror.store.get(id).unwrap().style.is_warped());
            mirror.view_moved();
            let globe = centered(crate::View::Globe, 2.0);
            mirror.place_names(&map, &mut atlas_with_font().0, &screen(&globe), SIZE, None, |_| false);
            assert_eq!(
                (mirror.store.slot(id).unwrap().sizing.clone(), mirror.store.stamp()),
                before,
                "kept as the view moves"
            );
            match &before.0 {
                Sizing::Fit { clearance, .. } => {
                    assert!(!curved);
                    //the strip's edges are great circles through its corners at ±3°, which bulge to ±3.31° at its middle
                    assert!(
                        (clearance - 3.31f64.to_radians()).abs() < 0.1f64.to_radians(),
                        "the strip's half width: {clearance}"
                    );
                }
                Sizing::Curve { line, .. } => {
                    assert!(curved);
                    let length = arc_lengths(&line.points).last().copied().unwrap();
                    assert!(length > 30f64.to_radians(), "along the strip: {length}");
                    let middle = line.clearance[CURVE_SAMPLES / 2];
                    assert!(
                        (middle - 3.31f64.to_radians()).abs() < 0.5f64.to_radians(),
                        "its room in radians: {middle}"
                    );
                }
                Sizing::Px => panic!("an area name is fitted"),
            }
            let mut glyphs = LabelGlyphs::default();
            glyphs.sync(&mirror.store, &mut atlas);
            let slot = glyphs.slots[0];
            let s = screen(&globe);
            let f = footprint(&s, s.max_fit_px_per_rad(), &mirror.store.slot(id).unwrap(), &glyphs, &slot, SIZE, 0).expect("shows");
            let (_, size) = bounds(&f);
            assert!(size.y > 4.0, "not clamped to any pixel size: {size:?}");
        }
    }

    //a text as long as a bent line runs past its end by what its glyphs' chords cut across the bend, so it is moved back where the line leaves room before it, and shrunk to fit where it does not
    #[test]
    fn a_text_as_long_as_its_bent_line_still_lays_on_it() {
        let (radius, bend) = (300.0, 1.2);
        let line = ScreenLine::new(
            (0..LINE_POINTS)
                .map(|k| {
                    let a = bend * (k as f64 / (LINE_POINTS - 1) as f64 - 0.5);
                    LinePoint {
                        at: DVec2::new(a.sin(), a.cos()) * radius,
                        p: DVec3::Z,
                    }
                })
                .collect(),
            0.0,
        );
        let middles: Vec<f64> = (0..6).map(|i| i as f64 + 0.5).collect();
        let bounds: Vec<f64> = (0..=6).map(|i| i as f64).collect();
        let total = line.total();
        let Err(Unlaid::End(short)) = line.lay(0.0, &middles, &bounds, total / 6.0) else {
            panic!("the chords cut the bend, so the text runs past the end")
        };
        assert!(short > 0.0 && short < 2.0, "by a little: {short}");
        let (placed, em) = line.lay_fitted(0.0, &middles, &bounds, total / 6.0, 0.0).unwrap();
        assert!(placed.len() == 6 && em < total / 6.0 && em > total / 6.0 * 0.99, "shrunk a little: {em}");
        let em = (total - 20.0) / 6.0;
        assert!(line.lay(20.0, &middles, &bounds, em).is_err());
        let (placed, fitted) = line.lay_fitted(20.0, &middles, &bounds, em, 0.0).unwrap();
        assert!(placed.len() == 6 && fitted == em, "moved back, at its size");
        assert!(
            line.lay_fitted(0.0, &middles, &bounds, total / 6.0, total / 6.0).is_none(),
            "not below the least size"
        );
    }

    //a curved area label is laid along its area's line: spaced out along the strip, level, in reading order, and sized by the strip's height, as a straight one is, whose box fills the strip's height but not its length
    #[test]
    fn a_curved_area_label_spreads_along_its_area() {
        let (mut atlas, font) = atlas_with_font();
        let map = Arc::new(strip());
        let style = AreaLabelStyle::new(font, Color::WHITE, 4.0, 400.0);
        let viewport = centered(crate::View::Flat(Projection::Equirectangular), 1.4);
        let s = screen(&viewport);
        let shown = |style: AreaLabelStyle, atlas: &mut GlyphAtlas| {
            let mut mode = MapMode::new(map.clone());
            mode.set_area_label(AreaId(0), Some(AreaLabel::new("Strip", style)));
            let mirror = mirrored(&map, &mode, &[0], &viewport);
            let mut glyphs = LabelGlyphs::default();
            glyphs.sync(&mirror.store, atlas);
            let slot = glyphs.slots[0];
            let view = mirror.store.slot(slot.id).unwrap();
            let f = footprint(&s, s.max_fit_px_per_rad(), &view, &glyphs, &slot, SIZE, 0).expect("the label shows");
            (slot, glyphs, f)
        };
        let (slot, glyphs, curved) = shown(style.curved(), &mut atlas);
        assert_eq!(slot.kind, Kind::Curved);
        assert!(
            glyphs.instances[..slot.len as usize]
                .iter()
                .all(|g| g.flags & (TURNED | SIZE_FIT) == TURNED)
        );
        let centers = box_centers(&curved);
        assert!(centers.windows(2).all(|w| w[1].x > w[0].x), "reads left to right: {centers:?}");
        assert!(centers.iter().all(|c| (c.y - centers[0].y).abs() < 1.0), "level along the level strip");
        let spread = centers.last().unwrap().x - centers[0].x;
        let strip_px = 50f64.to_radians() * s.local_scales(deg(0.0, 0.0)).1;
        assert!(spread > strip_px * 0.5, "spread over the strip: {spread} of {strip_px}");
        let (.., straight) = shown(style, &mut atlas);
        let (height, straight) = (curved.boxes[0][3] - curved.boxes[0][1], straight.boxes[0]);
        assert!(
            (straight[3] - straight[1]) > 0.8 * height && straight[2] - straight[0] < spread * 0.8,
            "the straight name as tall, the curved one spread wider: {height} high, {spread} wide vs {straight:?}"
        );
    }

    //a name is flat in every view, one size along its line, placed in the room its area has on screen in that view: smaller where the globe turns the strip away toward the limb, gone behind it, and within the view where the strip runs off it, straight or curved
    #[test]
    fn an_area_label_fits_its_room_on_screen() {
        let (mut atlas, font) = atlas_with_font();
        let map = Arc::new(strip());
        let style = AreaLabelStyle::new(font, Color::WHITE, 4.0, 400.0);
        let mut fit = |style: AreaLabelStyle, view_kind: crate::View, lon: f64, span: f64| {
            let mut mode = MapMode::new(map.clone());
            mode.set_area_label(AreaId(0), Some(AreaLabel::new("Strip", style)));
            let mut viewport = Viewport {
                view: view_kind,
                ..Viewport::default()
            };
            viewport.set_anchor(0.0, lon.to_radians(), span);
            viewport.clamp(SIZE.x / SIZE.y);
            let mirror = mirrored(&map, &mode, &[0], &viewport);
            let mut glyphs = LabelGlyphs::default();
            glyphs.sync(&mirror.store, &mut atlas);
            let slot = *glyphs.slots.first()?;
            let view = mirror.store.slot(slot.id).unwrap();
            let s = screen(&viewport);
            let f = footprint(&s, s.max_fit_px_per_rad(), &view, &glyphs, &slot, SIZE, 0)?;
            let em = f.glyphs.first().map_or(f.boxes[0][3] - f.boxes[0][1], |g| g.size as f64);
            assert!(f.glyphs.iter().all(|g| g.size as f64 == em), "one size along the line");
            let centers = box_centers(&f);
            assert!(centers.windows(2).all(|w| w[1].x > w[0].x), "reads left to right: {centers:?}");
            assert!(
                f.boxes
                    .iter()
                    .all(|b| b[0] > -1.0 && b[2] < SIZE.x + 1.0 && b[1] > -1.0 && b[3] < SIZE.y + 1.0),
                "within the view: {:?}",
                f.boxes
            );
            Some(em)
        };
        let curved = style.curved();
        let front = fit(curved, crate::View::Globe, 0.0, 1.6).expect("the label shows facing the eye");
        let aside = fit(curved, crate::View::Globe, -50.0, 1.6).expect("the label shows turned away");
        assert!(aside < front * 0.9, "smaller turned toward the limb: {aside} vs {front}");
        assert!(fit(curved, crate::View::Globe, -150.0, 1.6).is_none(), "hidden behind the globe");
        let whole = fit(curved, crate::View::Flat(Projection::Equirectangular), 0.0, 1.4).unwrap();
        let cut = fit(curved, crate::View::Flat(Projection::Equirectangular), 20.0, 0.6).expect("the visible part holds it");
        assert!(cut > 0.0 && whole > 0.0);
        fit(style, crate::View::Flat(Projection::Equirectangular), 20.0, 0.3).expect("a straight name in the part on screen");
    }

    //letter spacing widens every gap between chars, spaces included, around the text's center
    #[test]
    fn letter_spacing_widens_the_gaps_between_chars() {
        let instances = [GlyphInstance::zeroed(); 3];
        let text = LineText {
            instances: &instances,
            middles: &[-1.0, -0.5, 1.0],
            chars: &[0, 1, 3],
            box_em: Vec2::new(3.0, 1.2),
            gaps: 3,
        };
        let (plain, bounds, width) = text.cells(0.0);
        assert_eq!((plain, bounds, width), (vec![0.5, 1.0, 2.5], vec![0.0, 0.75, 1.75, 3.0], 3.0));
        let (spaced, _, width) = text.cells(0.5);
        assert_eq!((spaced, width), (vec![0.5, 1.5, 4.0], 4.5));
    }

    //a path label's glyphs land on the path in reading order whichever way the path runs, centered on its anchor, and hide where the path on screen is shorter than the text
    #[test]
    fn a_path_label_follows_its_path_left_to_right() {
        let (mut atlas, font) = atlas_with_font();
        let eastward: Vec<DVec3> = (0..=8).map(|k| deg(5.0 * (k as f64 * 0.8).sin(), -20.0 + 5.0 * k as f64)).collect();
        let westward: Vec<DVec3> = eastward.iter().rev().copied().collect();
        let viewport = centered(crate::View::Flat(Projection::Mercator), 1.0);
        let s = screen(&viewport);
        for path in [eastward, westward] {
            let mut set = Labels::new();
            let id = set.add(Label::along(
                to_points(&path).to_vec(),
                "Riverrun",
                LabelStyle::new(font, 14.0, Color::WHITE),
            ));
            let mut glyphs = [LabelGlyphs::default()];
            place_all(&[&set], &mut glyphs, &mut atlas, &viewport);
            assert!(glyphs[0].visible(id));
            let slot = glyphs[0].slots[0];
            assert_eq!(slot.kind, Kind::Path);
            let placed: Vec<DVec3> = glyphs[0].instances[..slot.len as usize]
                .iter()
                .map(|g| DVec3::from(g.anchor.map(|v| v as f64)).normalize())
                .collect();
            for p in &placed {
                let off = path
                    .windows(2)
                    .map(|w| spherical_distance(*p, nearest_point_on_arc(*p, w[0], w[1])))
                    .fold(f64::INFINITY, f64::min);
                assert!(off < 1e-5, "on the path: {off}");
            }
            let at = drawn(&glyphs[0], &slot, &s);
            let xs: Vec<f64> = at.iter().map(|(c, _)| c.x).collect();
            assert!(xs.windows(2).all(|w| w[1] > w[0]), "reads left to right: {xs:?}");
            let mid = (xs[0] + xs[xs.len() - 1]) * 0.5;
            let anchor = s.project(dvec(set.get(id).unwrap().anchor)).unwrap().x;
            assert!((mid - anchor).abs() < 15.0, "centered on the anchor: {mid} vs {anchor}");
            let view = set.slot(id).unwrap();
            let f = footprint(&s, s.max_fit_px_per_rad(), &view, &glyphs[0], &slot, SIZE, 0).unwrap();
            assert_eq!(f.boxes.len(), slot.len as usize, "a box per glyph");
            for ((c, _), b) in at.iter().zip(box_centers(&f)) {
                assert!((*c - b).length() < 0.5, "drawn where placed: {c} vs {b}");
            }
        }
        let mut set = Labels::new();
        let short = set.add(Label::along(
            to_points(&[deg(0.0, 0.0), deg(0.0, 0.5)]).to_vec(),
            "Much too long a name",
            LabelStyle::new(font, 14.0, Color::WHITE),
        ));
        let mut glyphs = [LabelGlyphs::default()];
        place_all(&[&set], &mut glyphs, &mut atlas, &viewport);
        assert!(!glyphs[0].visible(short), "the path is too short on screen");
    }

    //near the path's end the text shifts back along it to fit, and a label offset along the path moves by that many pixels
    #[test]
    fn a_path_label_shifts_to_fit_and_by_its_offset() {
        let (mut atlas, font) = atlas_with_font();
        let path: Vec<DVec3> = (0..=10).map(|k| deg(0.0, 2.0 * k as f64)).collect();
        let viewport = centered(crate::View::Flat(Projection::Equirectangular), 0.6);
        let s = screen(&viewport);
        let mut center_x = |label: Label| {
            let mut set = Labels::new();
            let id = set.add(label);
            let mut glyphs = [LabelGlyphs::default()];
            place_all(&[&set], &mut glyphs, &mut atlas, &viewport);
            assert!(glyphs[0].visible(id));
            let at = drawn(&glyphs[0], &glyphs[0].slots[0], &s);
            (at[0].0.x + at[at.len() - 1].0.x) * 0.5
        };
        let style = LabelStyle::new(font, 14.0, Color::WHITE);
        let at_start = center_x(Label {
            anchor: to_point(deg(0.0, 0.0)),
            ..Label::along(to_points(&path).to_vec(), "Shore", style)
        });
        let start = s.project(deg(0.0, 0.0)).unwrap().x;
        assert!(at_start > start + 10.0, "shifted onto the path: {at_start} vs {start}");
        let plain = center_x(Label::along(to_points(&path).to_vec(), "Shore", style));
        let moved = center_x(Label {
            offset: [30.0, 0.0],
            ..Label::along(to_points(&path).to_vec(), "Shore", style)
        });
        assert!((moved - plain - 30.0).abs() < 2.0, "{moved} vs {plain}");
    }

    //a path label laid round a bend: each glyph a chord of the line, so neighbors keep their spacing on screen, turning gently, and down by offset[1] on the bend's outside
    #[test]
    fn a_path_label_keeps_its_spacing_round_a_bend() {
        let (mut atlas, font) = atlas_with_font();
        let bend = 30f64.to_radians();
        let mut path: Vec<DVec3> = (0..=8).map(|k| deg(0.0, -16.0 + 2.0 * k as f64)).collect();
        path.extend((1..=8).map(|k| deg(2.0 * k as f64 * bend.sin(), 2.0 * k as f64 * bend.cos())));
        let viewport = centered(crate::View::Flat(Projection::Equirectangular), 0.6);
        let s = screen(&viewport);
        let style = LabelStyle::new(font, 14.0, Color::WHITE);
        for down in [0.0, 6.0] {
            let mut set = Labels::new();
            let id = set.add(Label {
                anchor: to_point(deg(0.0, 0.0)),
                offset: [0.0, down],
                ..Label::along(to_points(&path).to_vec(), "Riverrun", style)
            });
            let mut glyphs = [LabelGlyphs::default()];
            place_all(&[&set], &mut glyphs, &mut atlas, &viewport);
            assert!(glyphs[0].visible(id));
            let slot = glyphs[0].slots[0];
            let at = drawn(&glyphs[0], &slot, &s);
            let middles = &glyphs[0].middles[..slot.len as usize];
            for (w, m) in at.windows(2).zip(middles.windows(2)) {
                let (gap, want) = ((w[1].0 - w[0].0).length(), (m[1] - m[0]) as f64 * 14.0);
                assert!((gap - want).abs() < want * 0.1, "spaced as the text: {gap} vs {want}");
            }
            assert!(max_turn(&at) <= MAX_GLYPH_TURN + 1e-6);
            let corner = s.project(deg(0.0, 0.0)).unwrap();
            assert!(at[0].0.x < corner.x && at[at.len() - 1].0.x > corner.x, "across the bend");
            let first = at[0].0.y - corner.y;
            assert!((first - down as f64).abs() < 1.0, "down off the line by its offset: {first} vs {down}");
        }
    }

    //a path label on a bent path barely longer than its text, anchored at its end: the glyphs' chords cut the bend, so the text laid flush with the end runs a little past it and is moved back, as no shift of half an em fits
    #[test]
    fn a_path_label_fits_a_bent_path_barely_longer_than_it() {
        let (mut atlas, font) = atlas_with_font();
        let viewport = centered(crate::View::Flat(Projection::Equirectangular), 0.6);
        let s = screen(&viewport);
        let style = LabelStyle::new(font, 14.0, Color::WHITE);
        let width = atlas.lay_out(font, "Riverrun").size.x as f64 * 14.0;
        let arc = |radius_deg: f64| -> Vec<DVec3> {
            (0..=40)
                .map(|k| {
                    let a = 1.0 * (k as f64 / 40.0 - 0.5);
                    deg(radius_deg * (1.0 - a.cos()), radius_deg * a.sin())
                })
                .collect()
        };
        let length = |path: &[DVec3]| {
            path.windows(2)
                .map(|w| (s.project(w[1]).unwrap() - s.project(w[0]).unwrap()).length())
                .sum::<f64>()
        };
        let path = arc((width + 1.0) / length(&arc(1.0)));
        let mut set = Labels::new();
        let id = set.add(Label {
            anchor: to_point(path[path.len() - 1]),
            ..Label::along(to_points(&path).to_vec(), "Riverrun", style)
        });
        let mut glyphs = [LabelGlyphs::default()];
        place_all(&[&set], &mut glyphs, &mut atlas, &viewport);
        assert!(
            glyphs[0].visible(id),
            "shown on a path {:.2} px longer than its text",
            length(&path) - width
        );
    }

    //a path label whose place on its path bends too sharply moves along the path to a straight stretch, and hides on a path that bends sharply everywhere
    #[test]
    fn a_path_label_moves_off_a_sharp_bend() {
        let (mut atlas, font) = atlas_with_font();
        let viewport = centered(crate::View::Flat(Projection::Equirectangular), 0.6);
        let s = screen(&viewport);
        let style = LabelStyle::new(font, 14.0, Color::WHITE);
        let mut corner: Vec<DVec3> = (0..=10).map(|k| deg(0.0, -20.0 + 2.0 * k as f64)).collect();
        corner.extend((1..=10).map(|k| deg(2.0 * k as f64, 0.0)));
        let zigzag: Vec<DVec3> = (0..=40).map(|k| deg(if k % 2 == 0 { 0.0 } else { 1.5 }, -20.0 + k as f64)).collect();
        let mut set = Labels::new();
        let bent = set.add(Label {
            anchor: to_point(deg(0.0, 0.0)),
            ..Label::along(to_points(&corner).to_vec(), "Riverrun", style)
        });
        let jagged = set.add(Label::along(to_points(&zigzag).to_vec(), "Riverrun", style));
        let mut glyphs = [LabelGlyphs::default()];
        place_all(&[&set], &mut glyphs, &mut atlas, &viewport);
        assert!(glyphs[0].visible(bent));
        let at = drawn(&glyphs[0], &glyphs[0].slots[0], &s);
        assert!(max_turn(&at) <= MAX_GLYPH_TURN + 1e-6);
        let level = at.iter().all(|(c, _)| (c.y - at[0].0.y).abs() < 1.0);
        let upright = at.iter().all(|(c, _)| (c.x - at[0].0.x).abs() < 1.0);
        assert!(level || upright, "on one leg: {at:?}");
        assert!(!glyphs[0].visible(jagged), "no stretch of the zigzag is straight enough");
    }

    //a deterministic hash of i into [0, 1)
    fn probe_hash(i: u64) -> f64 {
        let mut x = i.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xD1B5_4A32_D192_ED03;
        x ^= x >> 31;
        x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x ^= x >> 29;
        (x >> 11) as f64 / (1u64 << 53) as f64
    }

    fn probe_text(seed: u64, syllables: usize) -> String {
        const SYLLABLES: [&str; 16] = [
            "ka", "lor", "mi", "dan", "ve", "tor", "sa", "ril", "bo", "nen", "qu", "ash", "el", "gra", "phi", "ust",
        ];
        let mut s: String = (0..syllables)
            .map(|k| SYLLABLES[(probe_hash(seed * 7 + k as u64) * 16.0) as usize])
            .collect();
        s[..1].make_ascii_uppercase();
        s
    }

    //a grid of rows × cols provinces of step degrees from (lat0, lon0), their inner corners jittered, and each province's country: blocks of 3 × 3
    fn probe_provinces(rows: u32, cols: u32, step: f64, lat0: f64, lon0: f64) -> (Map, Vec<u32>) {
        let vertex_at = |r: u32, c: u32| VertexId(r * (cols + 1) + c);
        let eastward = |r: u32, c: u32| EdgeId(r * cols + c);
        let northward = |r: u32, c: u32| EdgeId((rows + 1) * cols + r * (cols + 1) + c);
        let mut b = MapBuilder::default();
        for r in 0..=rows {
            for c in 0..=cols {
                let inner = r > 0 && r < rows && c > 0 && c < cols;
                let i = (r * (cols + 1) + c) as u64;
                let j = |k: u64| if inner { (probe_hash(i * 2 + k) - 0.5) * step * 0.6 } else { 0.0 };
                b.vertices.push(Vertex {
                    pos: to_point(deg(lat0 + r as f64 * step + j(0), lon0 + c as f64 * step + j(1))),
                    tag: i,
                });
            }
        }
        for r in 0..=rows {
            for c in 0..cols {
                b.edges.push(Edge {
                    v0: vertex_at(r, c),
                    v1: vertex_at(r, c + 1),
                    tag: b.edges.len() as u64,
                });
            }
        }
        for r in 0..rows {
            for c in 0..=cols {
                b.edges.push(Edge {
                    v0: vertex_at(r, c),
                    v1: vertex_at(r + 1, c),
                    tag: b.edges.len() as u64,
                });
            }
        }
        let mut groups = Vec::new();
        for r in 0..rows {
            for c in 0..cols {
                b.areas.push(Area {
                    cycles: vec![vec![
                        (eastward(r, c), false),
                        (northward(r, c + 1), false),
                        (eastward(r + 1, c), true),
                        (northward(r, c), true),
                    ]],
                    tag: b.areas.len() as u64,
                    id: None,
                });
                groups.push((r / 3) * cols.div_ceil(3) + c / 3);
            }
        }
        (b.build(), groups)
    }

    //one name as a frame of the probe saw it: its glyphs' anchors and its em size, logical pixels
    #[derive(Clone)]
    struct ProbeSeen {
        anchors: Vec<DVec3>,
        em: f64,
    }

    //where a seen name draws in this view: the middle of its glyphs' anchors and, when it has several glyphs on a line, the direction from its first to its last (folded to point right)
    fn probe_pose(s: &Screen, seen: &ProbeSeen, curved: bool) -> Option<(DVec2, Option<DVec2>)> {
        let at: Vec<DVec2> = seen.anchors.iter().map(|&p| s.project_on_map(p)).collect::<Option<_>>()?;
        let center = at.iter().sum::<DVec2>() / at.len() as f64;
        let dir = (curved && at.len() > 1).then(|| {
            let d = (at[at.len() - 1] - at[0]).normalize_or_zero();
            if d.x < 0.0 { -d } else { d }
        });
        Some((center, dir))
    }

    #[derive(Default)]
    struct ProbeStats {
        shown: usize,
        jumps: usize,
        turns: usize,
        resizes: usize,
        blinks: usize,
        curved_jumps: usize,
        curved_resizes: usize,
        time: Vec<f64>,
    }

    //run the view's whole name pipeline (place_names, then the glyphs' placement) through a sequence of viewports, as a view does when its camera moves every frame, and count how names jump between frames: a move over 4 px on screen against the map (more toward the view's edges under a zoom), a turn over 5°, a size change over 5% beyond the zoom's own, and a blink (shown, hidden and shown again, or the reverse, within 8 frames, a label under a quarter opaque counting as hidden)
    fn probe_run(map: &Map, mode: &MapMode, groups: &[u32], size: DVec2, frames: &[Viewport]) -> ProbeStats {
        let (mut atlas, _) = atlas_with_font();
        let mut mirror = ModeLabels::default();
        mirror.sync(map, mode, None, groups, GroupChanges::All);
        let mut glyphs = LabelGlyphs::default();
        let mut stats = ProbeStats::default();
        let mut previous: HashMap<Named, ProbeSeen> = HashMap::new();
        let mut history: HashMap<Named, Vec<bool>> = HashMap::new();
        let rect = Rect::new(ScreenPos::new(0.0, 0.0), size.x as f32, size.y as f32);
        let mut last_scale: Option<f64> = None;
        for viewport in frames {
            let s = Screen::new(rect_size(rect) * 0.5, rect, viewport).unwrap();
            let started = Instant::now();
            mirror.view_moved();
            mirror.place_names(map, &mut atlas_with_font().0, &s, size, None, |id| glyphs.blocked(id));
            glyphs.sync(&mirror.store, &mut atlas);
            place(&mut [(&mut glyphs, &mirror.store)], &mut [], &s, size);
            stats.time.push(started.elapsed().as_secs_f64() * 1e3);
            let scale = s.max_fit_px_per_rad();
            let zoom = last_scale.map_or(1.0, |l| scale / l);
            last_scale = Some(scale);
            let mut now: HashMap<Named, ProbeSeen> = HashMap::new();
            for (&key, name) in &mirror.names {
                //shown, and at least a quarter as opaque as its style, so a label fading in or out where it shows or hides counts as hidden there
                let seen = name
                    .id
                    .and_then(|id| glyphs.index.get(id))
                    .map(|&i| glyphs.slots[i as usize])
                    .filter(|slot| {
                        let opacity = glyphs.instances[slot.start as usize].color[3] / name.label.style.color.alpha();
                        slot.visible && slot.len > 0 && opacity >= 0.25
                    });
                history.entry(key).or_default().push(seen.is_some());
                let Some(slot) = seen else { continue };
                let insts = &glyphs.instances[slot.start as usize..(slot.start + slot.len) as usize];
                let anchors: Vec<DVec3> = insts.iter().map(|g| glam::Vec3::from(g.anchor).as_dvec3()).collect();
                let em = match slot.kind {
                    Kind::Point => {
                        let (n, e) = s.local_scales(anchors[0]);
                        (insts[0].size as f64 * n.min(e)).clamp(insts[0].clamp_px[0] as f64, insts[0].clamp_px[1] as f64)
                    }
                    _ => insts.iter().map(|g| g.size as f64).sum::<f64>() / insts.len() as f64,
                };
                now.insert(key, ProbeSeen { anchors, em });
            }
            for (key, seen) in &now {
                stats.shown += 1;
                let curved = matches!(key, Named::Group(_));
                let Some(before) = previous.get(key) else { continue };
                let (Some((c1, d1)), Some((c0, d0))) = (probe_pose(&s, seen, curved), probe_pose(&s, before, curved)) else {
                    continue;
                };
                //a name kept clear of the view's edges moves with them, which a zoom sweeps over the map at its distance from the middle times the zoom's rate
                if (c1 - c0).length() > 4.0 + 2.0 * (c0 - size * 0.5).length() * (zoom - 1.0).abs() {
                    stats.jumps += 1;
                    stats.curved_jumps += curved as usize;
                }
                if let (Some(d0), Some(d1)) = (d0, d1)
                    && d0.angle_to(d1).abs().to_degrees() > 5.0
                {
                    stats.turns += 1;
                }
                if ((seen.em / before.em) / zoom).ln().abs() > 0.05f64.ln_1p() && (seen.em - before.em).abs() > 0.5 {
                    stats.resizes += 1;
                    stats.curved_resizes += curved as usize;
                }
            }
            previous = now;
        }
        for h in history.values() {
            let changes: Vec<usize> = (1..h.len()).filter(|&i| h[i] != h[i - 1]).collect();
            stats.blinks += changes.windows(2).filter(|w| w[1] - w[0] <= 8).count();
        }
        stats
    }

    //how much the mode's names jump about as the camera pans, zooms and wobbles by under a pixel, on the globe and the flat map, and how long their placement takes a frame. run with --release --ignored --nocapture
    #[test]
    #[ignore]
    fn probe_placement_jitter() {
        let (_, font) = atlas_with_font();
        let (map, groups) = probe_provinces(7, 10, 10.0, -35.0, -50.0);
        let map = Arc::new(map);
        let mut mode = MapMode::new(map.clone());
        let province = AreaLabelStyle::new(font, Color::WHITE, 9.0, 13.0).with_halo(Color::rgba(0.0, 0.0, 0.0, 0.5), 1.5);
        let country = AreaLabelStyle::new(font, Color::WHITE, 12.0, 44.0)
            .with_halo(Color::rgba(0.0, 0.0, 0.0, 0.7), 2.0)
            .with_priority(200)
            .curved();
        for a in 0..map.area_count() as u32 {
            mode.set_area_label(AreaId(a), Some(AreaLabel::new(probe_text(a as u64, 2 + a as usize % 2), province)));
        }
        for g in 0..=*groups.iter().max().unwrap() {
            mode.set_group_label(g, Some(AreaLabel::new(probe_text(1000 + g as u64, 3), country)));
        }
        let size = DVec2::new(800.0, 600.0);
        let at = |view: crate::View, lat: f64, lon: f64, span: f64| {
            let mut v = Viewport { view, ..Viewport::default() };
            v.set_anchor(lat.to_radians(), lon.to_radians(), span);
            v.clamp(size.x / size.y);
            v
        };
        let frames = 300;
        let mut total = ProbeStats::default();
        println!(
            "{:<14} {:>6} {:>12} {:>6} {:>12} {:>6} {:>8} {:>8}",
            "sweep", "shown", "jumps (crv)", "turns", "resizes (crv)", "blinks", "ms/frame", "max ms"
        );
        for (view, view_name) in [(crate::View::Globe, "globe"), (crate::View::Flat(Projection::Equirectangular), "flat")] {
            let sweeps: [(&str, Vec<Viewport>); 3] = [
                ("pan", (0..frames).map(|i| at(view, 5.0, -12.0 + 0.08 * i as f64, 1.0)).collect()),
                ("zoom", (0..frames).map(|i| at(view, 5.0, 8.0, 2.2 * 0.99f64.powi(i))).collect()),
                (
                    "wobble",
                    (0..frames)
                        .map(|i| at(view, 5.0, -4.0 + 0.01 * i as f64 + if i % 2 == 0 { 0.0 } else { 0.08 }, 0.8))
                        .collect(),
                ),
            ];
            for (sweep, viewports) in sweeps {
                let st = probe_run(&map, &mode, &groups, size, &viewports);
                let mean = st.time.iter().sum::<f64>() / st.time.len() as f64;
                let max = st.time.iter().copied().fold(0.0, f64::max);
                println!(
                    "{:<14} {:>6} {:>12} {:>6} {:>12} {:>6} {:>8.2} {:>8.2}",
                    format!("{view_name} {sweep}"),
                    st.shown,
                    format!("{} ({})", st.jumps, st.curved_jumps),
                    st.turns,
                    format!("{} ({})", st.resizes, st.curved_resizes),
                    st.blinks,
                    mean,
                    max
                );
                total.shown += st.shown;
                total.jumps += st.jumps;
                total.turns += st.turns;
                total.resizes += st.resizes;
                total.blinks += st.blinks;
                total.curved_jumps += st.curved_jumps;
                total.curved_resizes += st.curved_resizes;
                total.time.extend(st.time);
            }
        }
        let mean = total.time.iter().sum::<f64>() / total.time.len() as f64;
        println!(
            "{:<14} {:>6} {:>12} {:>6} {:>12} {:>6} {:>8.2}",
            "total",
            total.shown,
            format!("{} ({})", total.jumps, total.curved_jumps),
            total.turns,
            format!("{} ({})", total.resizes, total.curved_resizes),
            total.blinks,
            mean
        );
    }

    //a warped name is painted on the map: a label covering its own place moves it to a fallback place, but its own place leaving the view (behind the globe here) hides it, though a fallback place still shows
    #[test]
    fn a_warped_name_falls_back_only_when_covered() {
        let (mut atlas, font) = atlas_with_font();
        let map = Arc::new(strip());
        let mut mode = MapMode::new(map.clone());
        let style = AreaLabelStyle::new(font, Color::WHITE, 4.0, 400.0).curved().warped();
        mode.set_area_label(AreaId(0), Some(AreaLabel::new("Strip", style)));
        let facing = centered(crate::View::Globe, 2.0);
        let mirror = mirrored(&map, &mode, &[0], &facing);
        let mut towns = Labels::new();
        let town = towns.add(Label {
            priority: 9,
            z: AREA_NAME_Z,
            ..Label::new(to_point(deg(0.0, 0.0)), "T", LabelStyle::new(font, 20.0, Color::WHITE))
        });
        let mut glyphs = [LabelGlyphs::default(), LabelGlyphs::default()];
        place_all(&[&mirror.store, &towns], &mut glyphs, &mut atlas, &facing);
        let slot = glyphs[0].slots[0];
        assert!(glyphs[1].visible(town) && slot.blocked);
        assert!(glyphs[0].visible(slot.id) && slot.candidate > 0, "covered, so at a fallback place");
        towns.remove(town);
        let mut limb = Viewport {
            view: crate::View::Globe,
            ..Viewport::default()
        };
        limb.set_anchor(0.0, -90f64.to_radians(), 2.0);
        limb.clamp(SIZE.x / SIZE.y);
        let s = screen(&limb);
        let view = mirror.store.slot(slot.id).unwrap();
        let shows = |k: usize| footprint(&s, s.max_fit_px_per_rad(), &view, &glyphs[0], &glyphs[0].slots[0], SIZE, k).is_some();
        assert!(
            !shows(0) && (1..candidates(&view, &slot)).any(shows),
            "its own place behind the globe, a fallback place in sight"
        );
        place_all(&[&mirror.store, &towns], &mut glyphs, &mut atlas, &limb);
        assert!(!glyphs[0].visible(slot.id), "hidden with its own place");
    }
}
