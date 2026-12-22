use crate::{Color, Point};
use crate::{
    label_trace::{LINE_POINTS, LabelLine, Stretch},
    markers::MarkerRef,
    sphere::primitives::{dvec, dvecs, nearest_point_on_arc, polyline_cleaned, slerp, spherical_distance, to_point},
    style::{FontId, ScaleRange},
};
use glam::{DVec2, DVec3};
use slotmap::{SlotMap, new_key_type};
use std::sync::{
    Arc,
    atomic::{AtomicU64, Ordering},
};

static NEXT_LABELS_ID: AtomicU64 = AtomicU64::new(0); //hands each Labels set a process-unique id

new_key_type! {
    ///A label's handle in its Labels set, generational like MarkerId.
    pub struct LabelId;
}

///An outline round text, so it reads over any background. Its width is in logical pixels on flat text and in em on warped text, at most a quarter of the em (as far as the glyphs' distance field reaches).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Halo {
    pub color: Color,
    pub width: f32,
}

///How large a label's text draws.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum TextSize {
    ///Flat lettering: an em of this many logical pixels, upright on screen (or turned along a path label's path) at every zoom.
    Px(f32),
    ///Lettering painted on the map: an em of em_rad radians of surface, projected with the map, so it foreshortens toward the globe's limb, stretches toward the Mercator poles and grows as the view zooms in. Hidden while its em draws smaller than min_px logical pixels.
    Warped { em_rad: f64, min_px: f32 },
}

pub const WARPED_MIN_PX: f32 = 1.5; //LabelStyle::warped's and MarkerSize::decal's least size on screen: below about this, lettering is a smudge

///How a point or path label's text draws.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LabelStyle {
    ///From bruhl_wgpu's Bruhl::add_font.
    pub font: FontId,
    pub size: TextSize,
    pub color: Color,
    pub halo: Option<Halo>,
}

impl LabelStyle {
    ///Flat text, an em of size_px logical pixels.
    pub const fn new(font: FontId, size_px: f32, color: Color) -> Self {
        Self {
            font,
            size: TextSize::Px(size_px),
            color,
            halo: None,
        }
    }

    ///Warped text, an em of em_rad radians of surface, hidden below WARPED_MIN_PX.
    pub const fn warped(font: FontId, em_rad: f64, color: Color) -> Self {
        Self {
            size: TextSize::Warped {
                em_rad,
                min_px: WARPED_MIN_PX,
            },
            ..Self::new(font, 0.0, color)
        }
    }

    ///A halo width logical pixels wide, or width em on warped text.
    pub const fn with_halo(self, color: Color, width: f32) -> Self {
        Self {
            halo: Some(Halo { color, width }),
            ..self
        }
    }

    #[doc(hidden)]
    pub const fn is_warped(&self) -> bool {
        matches!(self.size, TextSize::Warped { .. })
    }
}

///The z a mode's area, group and bloc names take by default, under the markers and labels, so none of the three keeps clear of another (see Collision). The default z lie far apart, leaving room for others between them: a halo under its city, a capital over the other cities.
pub const AREA_NAME_Z: i32 = 0;
///The z markers and paths take by default.
pub const MARKER_Z: i32 = 100;
///The z point and path labels take by default.
pub const LABEL_Z: i32 = 200;

///How a label or a marker takes part in its view's placement. Each z is placed on its own: the items on one z keep clear of one another, those on different z never meet, and a higher z draws on top. An item hidden by its size or off the view's map stays hidden whatever its collision.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Collision {
    ///Shown only where it overlaps none placed before it on its z, which are placed by priority. A label's default.
    #[default]
    Hide,
    ///Always shown, and the Hide items on its z keep clear of it. A marker's default.
    Block,
    ///Always shown, and nothing keeps clear of it.
    Ignore,
}

///One place a point label can show at round its anchor: the point align of its text box put at the anchor shifted by offset, so a box beside a marker stays clear of it whatever its text's width.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct LabelPlace {
    ///X right, y down; logical pixels on flat text, em on warped text.
    pub offset: [f32; 2],
    ///X from -1 (the text box's left edge) to 1 (its right), y from -1 (its top) to 1 (its bottom); 0 is its middle.
    pub align: [f32; 2],
}

impl LabelPlace {
    pub const fn new(offset: [f32; 2], align: [f32; 2]) -> Self {
        Self { offset, align }
    }

    ///The eight places round a point, gap from it (for an attached label, from its marker's drawn edge) to the text box's nearest corner or edge, in the order maps conventionally prefer: corners before sides, right before left, above before below.
    pub fn around(gap: f32) -> [Self; 8] {
        let d = gap * std::f32::consts::FRAC_1_SQRT_2;
        [
            Self::new([d, -d], [-1.0, 1.0]),
            Self::new([d, d], [-1.0, -1.0]),
            Self::new([-d, -d], [1.0, 1.0]),
            Self::new([-d, d], [1.0, -1.0]),
            Self::new([gap, 0.0], [-1.0, 0.0]),
            Self::new([-gap, 0.0], [1.0, 0.0]),
            Self::new([0.0, -gap], [0.0, 1.0]),
            Self::new([0.0, gap], [0.0, -1.0]),
        ]
    }
}

///One retained label: one line of text, left to right, at a point or along a path.
///
///A point label (a city's name, a counter) shows at its place round its anchor (offset and align, see LabelPlace; centered on it by default), or where a label placed before it covers that, at the first of its fallbacks that is clear. Flat text stands upright on screen; warped text is laid out heading east from its anchor on the surface.
///
///A path label (a river's or a border's name, see Label::along) follows its path, a polyline of great-circle arcs as a Markers path draws, centered on the path's point nearest its anchor. Each glyph turns to the path under it, and the text reads left to right on screen whichever way the path runs; warped text reads with its top toward north, as a map's lettering does, and follows the path on the surface.
///
///Each view hides the labels outside their scales (ScaleRange), behind the globe, off the map or off screen, warped text below its least size and path labels whose path is shorter than their text round the anchor. It places the rest by priority (higher first; ties to the later set handed in, then to the earlier label added), hiding any that would overlap one already placed on its z (see Collision).
///
///A label attached to a marker and that marker never keep clear of each other, and the label hides while the marker is hidden, whatever its own collision. A label attached to a Hide marker is placed straight after that marker, so Hide items placed before the marker don't keep clear of it even if it blocks. In a view handed the marker's set, an attached point label shows round the marker in place of its anchor, following it as it moves, its offsets measured from the marker's drawn edge, so LabelPlace::around(gap) keeps gap pixels between the two.
///
///A higher z draws on top, across every marker and label set and the mode's names. Within one z the markers' paths draw first, then warped text, then the markers' sprites, then flat text; then the later set handed in (the mode's names first), then the later label added. MapView::pick hits a pickable label where its view last drew it, halo included, in that order against the markers. The mode's names are never hit.
#[derive(Clone, Debug, PartialEq)]
pub struct Label {
    ///Where a point label shows, or the point its path label's text centers nearest.
    pub anchor: Point,
    pub text: String,
    pub style: LabelStyle,
    ///A point label's shift from its anchor (see LabelPlace); a path label's along its path (x) and down from it (y).
    pub offset: [f32; 2],
    ///A point label's alignment on its anchor (see LabelPlace).
    pub align: [f32; 2],
    ///A point label's places to try in turn where its own is covered.
    pub fallbacks: Arc<[LabelPlace]>,
    ///Higher places first.
    pub priority: i32,
    pub collision: Collision,
    pub z: i32,
    pub scales: ScaleRange,
    ///The marker it shows round and hides with.
    pub attached: Option<MarkerRef>,
    ///Some for a path label.
    pub path: Option<Arc<[Point]>>,
    ///Whether MapView::pick can hit it; an unpickable one lets the pick fall through to what lies under it.
    pub pickable: bool,
    ///The app's own, which views draw nothing from.
    pub tag: u64,
}

impl Label {
    ///A pickable point label centered on its anchor, with no fallback places, at priority 0, hiding where it would overlap another, at LABEL_Z, at every scale, attached to no marker, with tag 0; set the rest with struct update syntax.
    pub fn new(anchor: Point, text: impl Into<String>, style: LabelStyle) -> Self {
        Self {
            anchor,
            text: text.into(),
            style,
            offset: [0.0; 2],
            align: [0.0; 2],
            fallbacks: Arc::new([]),
            priority: 0,
            collision: Collision::Hide,
            z: LABEL_Z,
            scales: ScaleRange::ALL,
            attached: None,
            path: None,
            pickable: true,
            tag: 0,
        }
    }

    ///A path label along at least two distinct points, its anchor halfway along it, otherwise as Label::new. The path may be as dense as the line it names: each view thins it to its zoom, and skips a point with no arc from the one before it (the same point, or the opposite one).
    pub fn along(path: impl Into<Arc<[Point]>>, text: impl Into<String>, style: LabelStyle) -> Self {
        let path = path.into();
        debug_assert!(path_is_valid(&path), "Label::along: the path needs two or more distinct points");
        Self {
            path: Some(path.clone()),
            ..Self::new(to_point(path_midpoint(&polyline_cleaned(dvecs(&path)))), text, style)
        }
    }
}

//the point halfway along a polyline of great-circle arcs, by arc length
pub fn path_midpoint(path: &[DVec3]) -> DVec3 {
    let total: f64 = path.windows(2).map(|w| spherical_distance(w[0], w[1])).sum();
    let mut left = total * 0.5;
    for w in path.windows(2) {
        let d = spherical_distance(w[0], w[1]);
        if left <= d && d > 0.0 {
            return slerp(w[0], w[1], left / d);
        }
        left -= d;
    }
    path.last().copied().unwrap_or(DVec3::X)
}

//where along a path its nearest point to p lies: the arc's index and the nearest point on it
pub fn nearest_on_path(path: &[DVec3], p: DVec3) -> (usize, DVec3) {
    path.windows(2)
        .enumerate()
        .map(|(i, w)| {
            let foot = nearest_point_on_arc(p, w[0], w[1]);
            (i, foot, spherical_distance(p, foot))
        })
        .min_by(|a, b| a.2.total_cmp(&b.2))
        .map_or((0, path.first().copied().unwrap_or(p)), |(i, foot, _)| (i, foot))
}

fn path_is_valid(path: &[Point]) -> bool {
    polyline_cleaned(dvecs(path)).len() >= 2
}

///How an area's, group's or bloc's name (MapMode::set_area_label and the rest) draws.
///
///A flat name (the default) is fitted to the room its area has on screen: each view writes it in the largest box of its text's shape that fits within the visible part of the area (or of the group's areas). A curved name is written along a line bent to the room's long axis instead, its letters spread along it, or across the largest circle that fits where no line does. It hides while it would draw smaller than min_px, and is clamped to max_px (or with hide_above_max hides past it, so a country's name gives way to its provinces' as the view zooms in).
///
///Where a label placed before it covers its place, a name falls back: a straight one slides within its box, then shrinks a little, then takes the next largest boxes in its room; a curved one takes the stretches of its line either side of the middle. A view fits names again as its camera moves or the areas change, all at once or, under MapView::set_name_budget, a few each frame.
///
///A warped name is lettering painted on the map: fitted once to the whole area on the surface and projected with the map, as warped point labels are (TextSize::Warped). It is never clamped, only hidden while its em draws smaller than min_px or, with hide_above_max, larger than max_px, and where its place leaves the view it hides rather than moves.
///
///The name then takes part in the view's placement with the point labels (see Label).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AreaLabelStyle {
    pub font: FontId,
    pub color: Color,
    pub halo: Option<Halo>,
    ///The least em it draws at, logical pixels.
    pub min_px: f32,
    ///The largest em it draws at, logical pixels.
    pub max_px: f32,
    ///Hide past max_px rather than clamp to it.
    pub hide_above_max: bool,
    pub priority: i32,
    pub collision: Collision,
    pub z: i32,
    pub scales: ScaleRange,
    ///Written along a line bent to its room.
    pub curved: bool,
    ///Painted on the map.
    pub warped: bool,
}

impl AreaLabelStyle {
    ///A flat, straight name with no halo, at priority 0, hiding where covered, at AREA_NAME_Z and every scale.
    pub const fn new(font: FontId, color: Color, min_px: f32, max_px: f32) -> Self {
        Self {
            font,
            color,
            halo: None,
            min_px,
            max_px,
            hide_above_max: false,
            priority: 0,
            collision: Collision::Hide,
            z: AREA_NAME_Z,
            scales: ScaleRange::ALL,
            curved: false,
            warped: false,
        }
    }

    ///A halo width logical pixels wide, or width em on a warped name.
    pub const fn with_halo(self, color: Color, width: f32) -> Self {
        Self {
            halo: Some(Halo { color, width }),
            ..self
        }
    }

    pub const fn with_priority(self, priority: i32) -> Self {
        Self { priority, ..self }
    }

    pub const fn with_collision(self, collision: Collision) -> Self {
        Self { collision, ..self }
    }

    pub const fn with_z(self, z: i32) -> Self {
        Self { z, ..self }
    }

    ///The map scales it shows at, besides its pixel bounds: to show a group's name in place of its members' as the view zooms out, say.
    pub const fn with_scales(self, scales: ScaleRange) -> Self {
        Self { scales, ..self }
    }

    pub const fn hiding_above_max(self) -> Self {
        Self {
            hide_above_max: true,
            ..self
        }
    }

    pub const fn curved(self) -> Self {
        Self { curved: true, ..self }
    }

    pub const fn warped(self) -> Self {
        Self { warped: true, ..self }
    }
}

///Which of a mode's names a view draws (MapView::set_names_shown), so a minimap can leave out the names its main view shows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NamesShown {
    pub areas: bool,
    pub groups: bool,
    pub blocs: bool,
}

impl NamesShown {
    pub const ALL: NamesShown = NamesShown {
        areas: true,
        groups: true,
        blocs: true,
    };
    pub const NONE: NamesShown = NamesShown {
        areas: false,
        groups: false,
        blocs: false,
    };
}

impl Default for NamesShown {
    fn default() -> Self {
        Self::ALL
    }
}

///An area's, group's or bloc's name.
#[derive(Clone, Debug, PartialEq)]
pub struct AreaLabel {
    pub text: String,
    pub style: AreaLabelStyle,
}

impl AreaLabel {
    pub fn new(text: impl Into<String>, style: AreaLabelStyle) -> Self {
        Self { text: text.into(), style }
    }
}

//how a label's em size is found: the style's pixels, or fitted to a clearance around its anchor (an area label: the half height of the largest box of its text's shape there, label_trace::fit_box), or along a label line (a curved area label). a fitted label's alternates are its fallback places, each an anchor and its clearance, tried in turn where the one before is covered
#[derive(Clone, Debug, PartialEq)]
pub enum Sizing {
    Px,
    Fit {
        clearance: f64, //radians
        min_px: f32,
        max_px: f32,
        hide_above: bool,
        alternates: Arc<[(DVec3, f64)]>,
    },
    Curve {
        line: Arc<LabelLine>,
        surface: Option<Box<SurfaceFit>>, //a warped name's, None for a flat one
        min_px: f32,
        max_px: f32,
        hide_above: bool,
    },
}

//a warped curved name's text fitted to its line on the surface, which is view-independent, so it is found once when the name is placed: the arc length to each of the line's points, the text's stretch along them (fit_profile), radians, and its fallback stretches, each fitted to a window of the line (label_trace::WINDOWS)
#[derive(Clone, Debug, PartialEq)]
pub struct SurfaceFit {
    pub lengths: [f64; LINE_POINTS],
    pub stretch: Stretch,
    pub alternates: Vec<Stretch>,
}

struct LabelSlot {
    label: Label,
    sizing: Sizing,
    seq: u64,   //order of addition, the tie-break under equal priority
    stamp: u64, //the set's stamp at this label's latest drawn change
    shape: u64, //the set's stamp when its text or font last changed, which lays it out again
}

//what the layer that draws a label reads of it
pub struct SlotView<'a> {
    pub id: LabelId,
    pub label: &'a Label,
    pub anchor: DVec3, //where it shows: its own anchor, or where a view places it, its marker's (see place)
    pub edge: DVec2, //where a view places it round its marker, the half extents of the box the marker draws in (logical pixels; em on warped text), its places' offsets measured from the ellipse inscribed in it; zero elsewhere
    pub sizing: &'a Sizing,
    pub seq: u64,
    pub stamp: u64,
    pub shape: u64,
}

///A set of retained point and path labels. It holds no GPU state, so an app can keep several, and each view draws the sets it is handed (city names on the main view, none on a minimap).
///
///Each view catches up on what changed since it last looked: a label moved, restyled or given new text rewrites only its own glyphs, from glyphs cached once per font for every size, while adding or removing a label re-uploads the set's. The setters ignore stale ids and unchanged values, so an app can push its whole state every tick.
pub struct Labels {
    id: u64,
    labels: SlotMap<LabelId, LabelSlot>,
    stamp: u64,  //the latest stamp handed out
    layout: u64, //the stamp of the latest add or remove
    next_seq: u64,
}

impl Default for Labels {
    fn default() -> Self {
        Self {
            id: NEXT_LABELS_ID.fetch_add(1, Ordering::Relaxed),
            labels: SlotMap::with_key(),
            stamp: 0,
            layout: 0,
            next_seq: 0,
        }
    }
}

impl Labels {
    pub fn new() -> Self {
        Self::default()
    }

    ///Process-unique; HitTarget::Label names the set by it.
    pub fn id(&self) -> u64 {
        self.id
    }

    pub fn add(&mut self, label: Label) -> LabelId {
        self.add_sized(label, Sizing::Px)
    }

    pub fn remove(&mut self, id: LabelId) -> Option<Label> {
        let slot = self.labels.remove(id)?;
        self.layout = self.bump();
        Some(slot.label)
    }

    pub fn get(&self, id: LabelId) -> Option<&Label> {
        self.labels.get(id).map(|slot| &slot.label)
    }

    pub fn set_anchor(&mut self, id: LabelId, anchor: Point) {
        self.update(id, |l| &mut l.anchor, anchor);
    }

    ///A counter that changes every tick stays cheap, as its glyphs are cached.
    pub fn set_text(&mut self, id: LabelId, text: &str) {
        if self.labels.get(id).is_some_and(|slot| slot.label.text != text) {
            self.update(id, |l| &mut l.text, text.to_owned());
            self.labels[id].shape = self.stamp;
        }
    }

    pub fn set_style(&mut self, id: LabelId, style: LabelStyle) {
        let font_changes = self.labels.get(id).is_some_and(|slot| slot.label.style.font != style.font);
        if self.update(id, |l| &mut l.style, style) && font_changes {
            self.labels[id].shape = self.stamp;
        }
    }

    pub fn set_offset(&mut self, id: LabelId, offset: [f32; 2]) {
        self.update(id, |l| &mut l.offset, offset);
    }

    pub fn set_align(&mut self, id: LabelId, align: [f32; 2]) {
        self.update(id, |l| &mut l.align, align);
    }

    pub fn set_fallbacks(&mut self, id: LabelId, fallbacks: Arc<[LabelPlace]>) {
        if let Some(slot) = self.labels.get_mut(id) {
            slot.label.fallbacks = fallbacks; //as the priority
        }
    }

    ///A label's path, making it a path label, or None to make it a point label at its anchor. A new path keeps the anchor, so the text sits at the new path's point nearest it.
    pub fn set_path(&mut self, id: LabelId, path: Option<Arc<[Point]>>) {
        debug_assert!(
            path.as_deref().is_none_or(path_is_valid),
            "Labels::set_path: the path needs two or more distinct points"
        );
        self.update(id, |l| &mut l.path, path);
    }

    pub fn set_priority(&mut self, id: LabelId, priority: i32) {
        if let Some(slot) = self.labels.get_mut(id) {
            slot.label.priority = priority; //placement reads the set itself every frame, so it stamps nothing
        }
    }

    pub fn set_collision(&mut self, id: LabelId, collision: Collision) {
        if let Some(slot) = self.labels.get_mut(id) {
            slot.label.collision = collision; //as the priority
        }
    }

    pub fn set_scales(&mut self, id: LabelId, scales: ScaleRange) {
        if let Some(slot) = self.labels.get_mut(id) {
            slot.label.scales = scales; //as the priority
        }
    }

    pub fn set_attached(&mut self, id: LabelId, attached: Option<MarkerRef>) {
        if let Some(slot) = self.labels.get_mut(id) {
            slot.label.attached = attached; //as the priority
        }
    }

    pub fn set_tag(&mut self, id: LabelId, tag: u64) {
        if let Some(slot) = self.labels.get_mut(id) {
            slot.label.tag = tag; //views draw nothing from the tag, so it stamps nothing
        }
    }

    pub fn set_pickable(&mut self, id: LabelId, pickable: bool) {
        if let Some(slot) = self.labels.get_mut(id) {
            slot.label.pickable = pickable; //placement reads the set itself every frame, so it stamps nothing
        }
    }

    pub fn set_z(&mut self, id: LabelId, z: i32) {
        self.update(id, |l| &mut l.z, z);
    }

    pub fn len(&self) -> usize {
        self.labels.len()
    }

    pub fn is_empty(&self) -> bool {
        self.labels.is_empty()
    }

    pub fn iter(&self) -> impl Iterator<Item = (LabelId, &Label)> {
        self.labels.iter().map(|(id, slot)| (id, &slot.label))
    }

    ///Remove every label; their ids all go stale.
    pub fn clear(&mut self) {
        if !self.labels.is_empty() {
            self.labels.clear();
            self.layout = self.bump();
        }
    }

    #[doc(hidden)]
    pub fn add_sized(&mut self, label: Label, sizing: Sizing) -> LabelId {
        debug_assert!(
            label.path.as_deref().is_none_or(path_is_valid),
            "Labels::add: the path needs two or more distinct points"
        );
        let stamp = self.bump();
        self.layout = stamp;
        let seq = self.next_seq;
        self.next_seq += 1;
        self.labels.insert(LabelSlot {
            label,
            sizing,
            seq,
            stamp,
            shape: stamp,
        })
    }

    //a new sizing stamps the label, but one curved line for another does not: a curved label's glyphs hold nothing of its line, which placement reads from the set every frame to lay them
    #[doc(hidden)]
    pub fn set_sizing(&mut self, id: LabelId, sizing: Sizing) {
        let Some(slot) = self.labels.get_mut(id) else { return };
        if slot.sizing == sizing {
            return;
        }
        let restamp = !matches!((&slot.sizing, &sizing), (Sizing::Curve { .. }, Sizing::Curve { .. }));
        slot.sizing = sizing;
        if restamp {
            let stamp = self.bump();
            self.labels[id].stamp = stamp;
        }
    }

    #[doc(hidden)]
    pub fn stamp(&self) -> u64 {
        self.stamp
    }

    #[doc(hidden)]
    pub fn layout(&self) -> u64 {
        self.layout
    }

    #[doc(hidden)]
    pub fn slot(&self, id: LabelId) -> Option<SlotView<'_>> {
        self.labels.get(id).map(|s| view(id, s))
    }

    #[doc(hidden)]
    pub fn slots(&self) -> impl Iterator<Item = SlotView<'_>> {
        self.labels.iter().map(|(id, s)| view(id, s))
    }

    fn bump(&mut self) -> u64 {
        self.stamp += 1;
        self.stamp
    }

    //stamps the label when the field takes a new value, and returns whether it did
    fn update<T: PartialEq>(&mut self, id: LabelId, field: impl FnOnce(&mut Label) -> &mut T, value: T) -> bool {
        let Some(slot) = self.labels.get_mut(id) else { return false };
        let field = field(&mut slot.label);
        if *field == value {
            return false;
        }
        *field = value;
        self.stamp += 1;
        slot.stamp = self.stamp;
        true
    }
}

fn view(id: LabelId, s: &LabelSlot) -> SlotView<'_> {
    SlotView {
        id,
        label: &s.label,
        anchor: dvec(s.label.anchor),
        edge: DVec2::ZERO,
        sizing: &s.sizing,
        seq: s.seq,
        stamp: s.stamp,
        shape: s.shape,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::label_trace::{CURVE_SAMPLES, LINE_POINTS};
    use crate::map::Point;

    fn style() -> LabelStyle {
        LabelStyle::new(FontId::default(), 12.0, Color::WHITE)
    }

    //a move or restyle stamps the label alone, a new text or font also marks it for a new layout, and the priority stamps nothing
    #[test]
    fn changes_stamp_the_label_and_text_its_shape() {
        let mut set = Labels::new();
        let id = set.add(Label::new(Point::from_lat_lon(0.0, 0.1), "Paris", style()));
        let other = set.add(Label::new(Point::from_lat_lon(0.0, 0.2), "Lyon", style()));
        let layout = set.layout();
        let stamp = set.stamp();
        set.set_text(id, "Paris");
        set.set_style(id, style());
        set.set_anchor(id, Point::from_lat_lon(0.0, 0.1));
        set.set_priority(id, 5);
        assert_eq!(set.stamp(), stamp, "unchanged writes and priorities stamp nothing");
        assert_eq!(set.get(id).unwrap().priority, 5);
        set.set_anchor(id, Point::from_lat_lon(0.1, 0.1));
        let slot = set.slot(id).unwrap();
        assert_eq!((slot.stamp, slot.shape < slot.stamp), (set.stamp(), true), "a move lays nothing out");
        set.set_text(id, "Paris 2");
        let slot = set.slot(id).unwrap();
        assert_eq!((slot.stamp, slot.shape), (set.stamp(), set.stamp()));
        set.set_style(other, LabelStyle::new(FontId::default(), 20.0, Color::WHITE));
        assert!(
            set.slot(other).unwrap().shape < set.stamp(),
            "a new size keeps the layout, which is in em"
        );
        assert_eq!(set.layout(), layout, "nothing was added or removed");
    }

    //a new fitted size stamps the label, which its glyphs hold, but one curved line for another does not, as placement lays a curved label's glyphs from its line every frame; a line in place of a fit stamps it, as it lays out anew
    #[test]
    fn a_new_line_for_a_curved_label_stamps_nothing() {
        let mut set = Labels::new();
        let fit = |clearance| Sizing::Fit {
            clearance,
            min_px: 6.0,
            max_px: 20.0,
            hide_above: false,
            alternates: Arc::new([]),
        };
        let curve = |room: f64| Sizing::Curve {
            line: Arc::new(LabelLine {
                points: [DVec3::X; LINE_POINTS],
                across: [DVec3::Y; CURVE_SAMPLES],
                clearance: [room; CURVE_SAMPLES],
            }),
            surface: None,
            min_px: 6.0,
            max_px: 20.0,
            hide_above: false,
        };
        let id = set.add_sized(Label::new(Point::from_lat_lon(0.0, 0.0), "Lowland", style()), fit(0.1));
        let stamp = set.stamp();
        set.set_sizing(id, fit(0.2));
        assert!(set.stamp() > stamp && set.slot(id).unwrap().stamp == set.stamp(), "a new fit");
        set.set_sizing(id, curve(0.1));
        let stamp = set.stamp();
        assert_eq!(set.slot(id).unwrap().stamp, stamp, "a line in place of a fit");
        set.set_sizing(id, curve(0.2));
        assert_eq!(set.stamp(), stamp, "a new line stamps nothing");
        assert!(
            matches!(set.slot(id).unwrap().sizing, Sizing::Curve { line, .. } if line.clearance[0] == 0.2),
            "yet takes its place"
        );
    }

    #[test]
    fn removals_and_clears_stale_ids_and_move_the_layout() {
        let mut set = Labels::new();
        let id = set.add(Label::new(Point::from_lat_lon(0.0, 0.0), "a", style()));
        assert_eq!(set.layout(), set.stamp());
        assert!(set.remove(id).is_some() && set.remove(id).is_none());
        assert_eq!(set.layout(), set.stamp());
        let stamp = set.stamp();
        set.set_text(id, "b");
        assert_eq!(set.stamp(), stamp, "a stale id changes nothing");
        set.add(Label::new(Point::from_lat_lon(0.0, 0.0), "c", style()));
        set.clear();
        assert!(set.is_empty());
        assert_eq!(set.layout(), set.stamp());
        assert_ne!(Labels::new().id(), set.id());
    }

    #[test]
    fn a_new_sizing_stamps_the_label() {
        let mut set = Labels::new();
        let fit = Sizing::Fit {
            clearance: 0.1,
            min_px: 8.0,
            max_px: 30.0,
            hide_above: false,
            alternates: Arc::new([]),
        };
        let id = set.add_sized(Label::new(Point::from_lat_lon(0.0, 0.0), "a", style()), fit.clone());
        let stamp = set.stamp();
        set.set_sizing(id, fit);
        assert_eq!(set.stamp(), stamp);
        set.set_sizing(id, Sizing::Px);
        assert_eq!(set.slot(id).unwrap().stamp, set.stamp());
    }
}
