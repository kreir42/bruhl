use crate::{Color, Point};
use crate::{
    label_trace::{LINE_POINTS, LabelLine, Stretch},
    markers::MarkerRef,
    sphere::primitives::{arc_is_well_defined, dvec, dvecs, nearest_point_on_arc, slerp, spherical_distance, to_point},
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
    //a label's handle in its Labels set, generational like MarkerId
    pub struct LabelId;
}

//an outline drawn around text from the same distance field, so the text reads over any background. its width is in logical pixels on text sized in pixels (TextSize::Px) and in em on warped text, so it scales with the lettering; either way it is capped at what the glyph atlas's field reaches, a quarter of the em
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Halo {
    pub color: Color,
    pub width: f32,
}

//how large a label's text draws. Px is flat lettering: an em of this many logical pixels, rigid and upright on screen (or turned along a path label's path) at every zoom. Warped is lettering painted on the map: its text laid out in surface distance, an em of em_rad radians, and projected with the map, so it foreshortens toward the globe's limb, stretches toward the Mercator poles and bends over the sphere, tiny when zoomed out and huge when zoomed in; it is hidden while its em draws smaller than min_px logical pixels (at the larger of the view's local scales at its anchor)
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum TextSize {
    Px(f32),
    Warped { em_rad: f64, min_px: f32 },
}

pub const WARPED_MIN_PX: f32 = 1.5; //LabelStyle::warped's and MarkerSize::decal's least size on screen: below about this, lettering is a smudge

//how a point or path label's text draws: its font (from Bruhl::add_font), its size, its color and an optional halo
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LabelStyle {
    pub font: FontId,
    pub size: TextSize,
    pub color: Color,
    pub halo: Option<Halo>,
}

impl LabelStyle {
    //flat text, an em of size_px logical pixels
    pub const fn new(font: FontId, size_px: f32, color: Color) -> Self {
        Self {
            font,
            size: TextSize::Px(size_px),
            color,
            halo: None,
        }
    }

    //warped text, an em of em_rad radians of surface, hidden below 1.5 logical pixels
    pub const fn warped(font: FontId, em_rad: f64, color: Color) -> Self {
        Self {
            size: TextSize::Warped {
                em_rad,
                min_px: WARPED_MIN_PX,
            },
            ..Self::new(font, 0.0, color)
        }
    }

    //width in logical pixels, or in em on warped text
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

//the z the mode's area and group names, markers and paths, and point and path labels each take by default, so names lie under the markers and labels over them, and none of the three keeps clear of another (see Collision). they lie far apart, leaving room for a z between them: a halo under its city, a capital over the other cities
pub const AREA_NAME_Z: i32 = 0;
pub const MARKER_Z: i32 = 100;
pub const LABEL_Z: i32 = 200;

//how a label or a marker takes part in its view's placement. every z is its own placement: the items on one z keep clear of one another, those on different z never meet, and a higher z draws on top. Hide (a label's default) shows only where it overlaps none placed before it on its z, which are placed by priority; Block (a marker's default) always shows, and the Hide items on its z keep clear of it; Ignore always shows, and nothing keeps clear of it. an item hidden by its size or off the view's map is hidden whatever its collision
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Collision {
    #[default]
    Hide,
    Block,
    Ignore,
}

//one place a point label can show at round its anchor: the point align of its text box (x from -1 its left edge to 1 its right, y from -1 its top to 1 its bottom, 0 its middle) put at the anchor shifted by offset (x right, y down; logical pixels on flat text, em on warped text). a box beside a marker so stays clear of it whatever its text's width
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct LabelPlace {
    pub offset: [f32; 2],
    pub align: [f32; 2],
}

impl LabelPlace {
    pub const fn new(offset: [f32; 2], align: [f32; 2]) -> Self {
        Self { offset, align }
    }

    //the eight places round a point, each with gap (as offset) between the point (an attached label's marker's drawn edge) and the text box's nearest corner or edge, in the order maps by convention prefer them: the corners before the sides, the right before the left and above before below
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

//one retained label: one line of text, left to right. a point label (a city's name, a counter) shows at its place round its anchor, offset and align (see LabelPlace; by default centered on it), or where a label placed before it covers that, at the first of its fallbacks that is clear, so a city's name can move round its marker; flat text upright on screen and warped text laid out heading east from its anchor on the surface. a path label (a river's, a route's or a border's name; Label::along) follows its path instead: a polyline of great-circle arcs between its points, as a Markers path draws, its text centered on the path's point nearest anchor, each glyph turned to the path's direction under it, reading left to right on screen whichever way the path runs (warped text: with its top toward north, as a map's lettering, so it is upside down on screen where north is down); offset then moves the text along the path and down from it (up for a negative y), and align and fallbacks are unused. flat text is laid along the path as it runs on screen, at the style's pixel size; warped text along the path on the surface, by distance, so it bends with the path in every view. each view draws the labels it is handed that fit: it hides those outside their map scales (see ScaleRange) at where they show, those whose anchor is behind the globe or off the map (warped text: whose every glyph is) and those off screen, warped text below its least size, a path label also where the path's run (on screen, or for warped text on the surface) around its anchor is shorter than its text, then places the rest greedily by priority (higher first; ties to the later set handed in, then to the earlier label added), hiding any that would overlap one already placed on its z (see Collision; a path label's or warped label's text tested glyph by glyph, each warped glyph by the box round its outline as projected). a label attached to a marker (MarkerRef) never keeps clear of that marker, nor it of the label, and hides while a hiding marker is hidden or any marker is outside its scales, placed straight after it; a point label attached shows round the marker's position in place of its anchor, following it as it moves, in a view handed the marker's set (elsewhere round its own anchor), and there its places' offsets are measured from the marker's drawn edge: each is lengthened along its direction by the reach of the ellipse inscribed in the box the marker draws in that frame (a disk's radius, a decal's as it grows with the zoom), so LabelPlace::around(gap) keeps gap pixels between the two. z also orders what draws on top, across every marker and label set and the mode's names: a higher z on top; within one z the markers' paths, then warped text (painted on the map), then the markers' sprites, then flat text; then the later set handed in (the mode's names first), then the later label added. MapView::pick hits a pickable label where any of the boxes its view last placed it by covers the cursor (its text box, or a curved or path label's or warped text's glyphs' boxes, halo included), in that draw order against the markers; the mode's names are never hit
#[derive(Clone, Debug, PartialEq)]
pub struct Label {
    pub anchor: Point,
    pub text: String,
    pub style: LabelStyle,
    pub offset: [f32; 2],
    pub align: [f32; 2],
    pub fallbacks: Arc<[LabelPlace]>, //a point label's; a path label has none
    pub priority: i32,
    pub collision: Collision,
    pub z: i32,
    pub scales: ScaleRange,
    pub attached: Option<MarkerRef>,
    pub path: Option<Arc<[Point]>>,
    pub pickable: bool, //whether MapView::pick can hit it where its view last showed it; an unpickable one lets the pick fall through to what lies under it
    pub tag: u64,       //the embedder's own, which views draw nothing from
}

impl Label {
    //a pickable point label centered on its anchor, with no fallback places, at priority 0, hiding where it would overlap another, at LABEL_Z, at every scale, attached to no marker, with tag 0; set the rest with struct update syntax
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

    //a path label along at least two points, its anchor halfway along it, as Label::new. the path may be as dense as the line it names: each view walks it thinned to what its text needs at the view's zoom
    pub fn along(path: impl Into<Arc<[Point]>>, text: impl Into<String>, style: LabelStyle) -> Self {
        let path = path.into();
        debug_assert!(
            path_is_valid(&path),
            "Label::along: the path needs two or more points joined by well-defined arcs"
        );
        Self {
            path: Some(path.clone()),
            ..Self::new(to_point(path_midpoint(dvecs(&path))), text, style)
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
    path.len() >= 2 && dvecs(path).windows(2).all(|w| arc_is_well_defined(w[0], w[1]))
}

//how an area or group label (MapMode::set_area_label / set_group_label / set_bloc_label) draws. a flat one (the default) is fitted to the room its area has on screen: each view finds where the area (or the group's areas) lies within it, nothing behind the globe or off the map, and writes the name in the largest box of its text's shape (with a little room at either end) that fits there, hidden below min_px and clamped to max_px, or with hide_above_max hidden past it, so a country's name gives way to its provinces' as the view zooms in. a curved label is written along a line bent to the room's long axis instead, as large as the room around the line holds it (hidden or clamped as above), its letters spaced out along the line's length and each turned to it, the text read left to right; where no line fits, it takes the largest circle that fits, its text's box's diagonal across it. a name has fallback places, taken in turn where a label placed before it covers its own: a straight one first slides within its box, at its own size where the box has room to spare and then a little smaller, and then takes the next largest boxes in its room, each clear of the ones before it; a curved one takes the stretches of its line either side of the middle, smaller. a view finds these again as its camera moves or the areas change, all in that frame or, under a name budget (MapView::set_name_budget), a few each frame, the rest keeping their last place on the map meanwhile. a warped label (AreaLabelStyle::warped) is lettering painted on the map instead: fitted once to the whole area on the surface (the largest box of its text's shape, east and north there, or a curved one's line along the area's long axis, traced on the sphere), the same in every view and cut off at the view's edge as the map is, and projected with the map like warped point labels (TextSize::Warped), a curved one reading with its top toward north whatever the view, its fallback places found once on the surface too and taken only where a label covers its own, so it hides rather than moves where its own place leaves the view; it is never clamped, only hidden while its em draws smaller than min_px or, with hide_above_max, larger than max_px. a label of this priority, collision, z and map scales (see ScaleRange; tested at where it shows, whatever its size there) then takes part in the view's placement with the point labels (see Label)
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AreaLabelStyle {
    pub font: FontId,
    pub color: Color,
    pub halo: Option<Halo>,
    pub min_px: f32,
    pub max_px: f32,
    pub hide_above_max: bool,
    pub priority: i32,
    pub collision: Collision,
    pub z: i32,
    pub scales: ScaleRange,
    pub curved: bool,
    pub warped: bool,
}

impl AreaLabelStyle {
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

    //width in logical pixels, or in em on a warped name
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

    //the map scales it shows at, besides its pixel bounds: a group's or a bloc's name over its members' as the view zooms out, say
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

//which of a mode's names a view draws (MapView::set_names_shown): its area labels, its group labels and its bloc labels. a minimap can leave out the names its main view shows, for one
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

//the text and style of an area's or a group's label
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

//a set of retained point and path labels, owned by the embedder like Markers: no GPU state, so several can be held and each view draws the sets it is handed (city names on the main view, none on a minimap). every drawn change stamps the label, so any number of views catch up on what changed since they last looked: a moved or restyled label rewrites its own glyphs, and a new text lays out only cached glyphs (a glyph's distance field is made once per font, for every size), rewriting the label's glyphs in place while it has no more glyphs than its first text had. adding or removing a label re-uploads each view's glyphs for the set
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

//every setter below is a no-op when the value is unchanged or the id is stale, so an embedder can re-push unchanged state every tick
impl Labels {
    pub fn new() -> Self {
        Self::default()
    }

    //process-unique; each view keeps one GPU buffer per set it is handed, keyed on this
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

    //a new text lays out again; a counter that changes every tick stays cheap, since its glyphs are cached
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

    //a label's path, making it a path label, or None to make it a point label at its anchor. a new path keeps the anchor, so the text sits at the new path's point nearest it
    pub fn set_path(&mut self, id: LabelId, path: Option<Arc<[Point]>>) {
        debug_assert!(
            path.as_deref().is_none_or(path_is_valid),
            "Labels::set_path: the path needs two or more points joined by well-defined arcs"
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

    //taken up by each view at its next prepare, as picking reads where the view last showed the label
    pub fn set_pickable(&mut self, id: LabelId, pickable: bool) {
        if let Some(slot) = self.labels.get_mut(id) {
            slot.label.pickable = pickable; //placement reads the set itself every frame, so it stamps nothing
        }
    }

    //a new z reorders the set's glyphs in each view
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

    //remove every label; their ids all go stale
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
            "Labels::add: the path needs two or more points joined by well-defined arcs"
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
