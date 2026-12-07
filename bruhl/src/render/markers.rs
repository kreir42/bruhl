use crate::Color;
use crate::{
    render::{
        flat::FLAT_RENDER_MAX_DEV,
        icons::IconId,
        labels::{Collision, MARKER_Z, WARPED_MIN_PX},
        lines::LineStyle,
    },
    sphere::primitives::{arc_is_well_defined, is_unit, local_east},
};
use glam::DVec3;
use slotmap::{SlotMap, new_key_type};
use std::sync::atomic::{AtomicU64, Ordering};

static NEXT_MARKERS_ID: AtomicU64 = AtomicU64::new(0); //hands each Markers set a process-unique id

new_key_type! {
    //a marker's handle in its Markers set. generational, so the id of a removed marker never names a later one
    pub struct MarkerId;
    //a path's handle in its Markers set, generational like MarkerId
    pub struct PathId;
}

//how big a marker draws: its radius, a disk's or half an icon's longer side. Px and Surface are flat: a disk or icon upright on screen (or turned by its Rotation), sized in logical pixels (see MapView::set_pixels_per_point). Decal lies on the map instead: a disk or icon painted on the surface and projected with it, foreshortening toward the globe's limb and stretching toward the Mercator poles, a unit counter or a city's footprint
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum MarkerSize {
    //a constant size on screen at any zoom, in every view
    Px(f32),
    //a disk of radius_rad on the surface, converted at the view's local scale around the marker, so it grows as the view zooms in and with the projection's stretch (larger toward the Mercator poles), clamped to [min_px, max_px]. the local scale is the larger of the north-south and east-west ones, so the marker covers its surface disk's projection. a min_px of 0 lets the marker shrink to nothing when zoomed out
    Surface { radius_rad: f64, min_px: f32, max_px: f32 },
    //a disk of radius_rad on the surface (an icon's longer side spanning its diameter), laid on the map and projected with it, never clamped: tiny when zoomed out, huge when zoomed in, hidden while it draws smaller than min_px logical pixels across its radius (at the larger of the view's local scales at the marker). its Rotation turns it on the surface: ScreenUp draws it north up and Screen(a) as Bearing(a), as a decal has no screen to be upright on. picked where the cursor's surface point lies within radius_rad of the marker (plus the pick's margin at the local scale), exact under any projection
    Decal { radius_rad: f64, min_px: f32 },
}

impl MarkerSize {
    //a decal of radius_rad, hidden below 1.5 logical pixels
    pub const fn decal(radius_rad: f64) -> Self {
        Self::Decal {
            radius_rad,
            min_px: WARPED_MIN_PX,
        }
    }
}

//how a marker draws: with an icon, the icon's image multiplied by mix(color, secondary, mask), the mask being the one added with the icon (zero without one), so a white color keeps the art and secondary recolors only the masked part; the icon's longer side spans the size's diameter, keeping its aspect. without an icon, or once its icon is removed, a disk of the size in color. icons are sampled bilinearly without mipmaps, so they look best added at about the size they draw at
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MarkerStyle {
    pub color: Color,
    pub secondary: Color,
    pub size: MarkerSize,
    pub icon: Option<IconId>,
}

impl MarkerStyle {
    pub const fn disk(color: Color, radius_px: f32) -> Self {
        Self {
            color,
            secondary: Color::WHITE,
            size: MarkerSize::Px(radius_px),
            icon: None,
        }
    }

    pub const fn icon(icon: IconId, color: Color, radius_px: f32) -> Self {
        Self {
            icon: Some(icon),
            ..Self::disk(color, radius_px)
        }
    }

    pub const fn with_size(self, size: MarkerSize) -> Self {
        Self { size, ..self }
    }

    pub const fn with_secondary(self, secondary: Color) -> Self {
        Self { secondary, ..self }
    }
}

//which way up an icon draws; a disk ignores it. a decal (MarkerSize::Decal), lying on the surface, reads ScreenUp as north up and Screen(a) as Bearing(a), and at a pole takes -Z (the prime meridian's east) as its right
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum Rotation {
    //the icon's top toward the top of the screen
    #[default]
    ScreenUp,
    //the icon's top along this bearing on the surface, in radians clockwise from local north, so a unit faces along its route in every view and projection. at a pole, where a bearing names no direction, it draws screen up
    Bearing(f32),
    //the icon's top this many radians clockwise from the top of the screen, for markers that read as screen furniture
    Screen(f32),
}

//one retained marker (a unit, a city): a unit-sphere position, its style, which way up its icon draws, its z (which placement it takes part in and its draw order across every marker and label set: higher on top, ties to the later set handed in, then in the order the markers were added; see Label), how it takes part in its z's placement and at what priority (see Collision: by default it always shows and the labels on its z keep clear of it; a hiding one is hidden, and not picked, where it would overlap one placed before it), whether MapView::pick can hit it (an unpickable one, e.g. a decorative halo, lets the pick fall through to what lies under it) and the embedder's own tag
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Marker {
    pub pos: DVec3,
    pub style: MarkerStyle,
    pub rotation: Rotation,
    pub z: i32,
    pub collision: Collision,
    pub priority: i32,
    pub pickable: bool,
    pub tag: u64,
}

impl Marker {
    //a pickable, screen-up marker at MARKER_Z that blocks and never hides, at priority 0, with tag 0; set the rest with struct update syntax
    pub fn new(pos: DVec3, style: MarkerStyle) -> Self {
        Self {
            pos,
            style,
            rotation: Rotation::ScreenUp,
            z: MARKER_Z,
            collision: Collision::Block,
            priority: 0,
            pickable: true,
            tag: 0,
        }
    }
}

//a marker named across sets: its set's id (Markers::id) and its id there, as a label attached to it holds it
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct MarkerRef {
    pub set: u64,
    pub id: MarkerId,
}

impl MarkerRef {
    pub fn new(set: &Markers, id: MarkerId) -> Self {
        Self { set: set.id(), id }
    }
}

struct MarkerSlot {
    marker: Marker,
    seq: u64,   //order of addition, the tie-break under equal z
    stamp: u64, //the set's stamp at this marker's latest change
}

struct PathSlot {
    points: Vec<DVec3>,
    style: LineStyle,
    z: i32,
    stamp: u64, //the set's stamp at this path's latest restyle
    shape: u64, //the set's stamp when its points were last set
}

//a set of retained markers and paths, owned by the embedder like a MapMode: no GPU state, so several can be held, and each view draws the sets it is handed (all units on the main view, one player's on a minimap). every change stamps the element with a fresh, increasing number, so any number of views catch up on what changed since they last looked: a moved, turned or restyled marker re-uploads one sprite instance, a restyled path rewrites its own line instances in place. adding or removing a marker or changing its z rebuilds each view's draw order for the set, and adding, removing or reshaping a path re-tessellates that path and re-uploads the set's paths
pub struct Markers {
    id: u64,
    markers: SlotMap<MarkerId, MarkerSlot>,
    paths: SlotMap<PathId, PathSlot>,
    stamp: u64,         //the latest stamp handed out
    marker_layout: u64, //the stamp of the latest marker add, remove or z change
    path_layout: u64,   //the stamp of the latest path add, remove or point change
    next_seq: u64,
}

impl Default for Markers {
    fn default() -> Self {
        Self {
            id: NEXT_MARKERS_ID.fetch_add(1, Ordering::Relaxed),
            markers: SlotMap::with_key(),
            paths: SlotMap::with_key(),
            stamp: 0,
            marker_layout: 0,
            path_layout: 0,
            next_seq: 0,
        }
    }
}

//every setter below is a no-op when the value is unchanged or the id is stale, so an embedder can re-push unchanged state every tick
impl Markers {
    pub fn new() -> Self {
        Self::default()
    }

    //process-unique; each view keeps one GPU buffer per set it is handed, keyed on this
    pub fn id(&self) -> u64 {
        self.id
    }

    pub fn add(&mut self, marker: Marker) -> MarkerId {
        debug_assert!(is_unit(marker.pos), "Markers::add: the position is not a unit vector");
        let stamp = self.bump();
        self.marker_layout = stamp;
        let seq = self.next_seq;
        self.next_seq += 1;
        self.markers.insert(MarkerSlot { marker, seq, stamp })
    }

    pub fn remove(&mut self, id: MarkerId) -> Option<Marker> {
        let slot = self.markers.remove(id)?;
        self.marker_layout = self.bump();
        Some(slot.marker)
    }

    pub fn get(&self, id: MarkerId) -> Option<&Marker> {
        self.markers.get(id).map(|slot| &slot.marker)
    }

    pub fn set_pos(&mut self, id: MarkerId, pos: DVec3) {
        debug_assert!(is_unit(pos), "Markers::set_pos: the position is not a unit vector");
        self.update(id, |m| m.pos = pos);
    }

    pub fn set_style(&mut self, id: MarkerId, style: MarkerStyle) {
        self.update(id, |m| m.style = style);
    }

    //turn a marker; like a move, it rewrites only that marker's instance, so turning every unit each tick stays cheap
    pub fn set_rotation(&mut self, id: MarkerId, rotation: Rotation) {
        self.update(id, |m| m.rotation = rotation);
    }

    pub fn set_z(&mut self, id: MarkerId, z: i32) {
        if self.markers.get(id).is_some_and(|slot| slot.marker.z != z) {
            self.update(id, |m| m.z = z);
            self.marker_layout = self.stamp;
        }
    }

    pub fn set_tag(&mut self, id: MarkerId, tag: u64) {
        if let Some(slot) = self.markers.get_mut(id) {
            slot.marker.tag = tag; //views draw nothing from the tag, so it stamps nothing
        }
    }

    pub fn set_pickable(&mut self, id: MarkerId, pickable: bool) {
        if let Some(slot) = self.markers.get_mut(id) {
            slot.marker.pickable = pickable; //picking reads the set itself, so it stamps nothing
        }
    }

    pub fn set_collision(&mut self, id: MarkerId, collision: Collision) {
        if let Some(slot) = self.markers.get_mut(id) {
            slot.marker.collision = collision; //placement reads the set itself every frame, so it stamps nothing
        }
    }

    pub fn set_priority(&mut self, id: MarkerId, priority: i32) {
        if let Some(slot) = self.markers.get_mut(id) {
            slot.marker.priority = priority; //as the collision
        }
    }

    pub fn len(&self) -> usize {
        self.markers.len()
    }

    pub fn is_empty(&self) -> bool {
        self.markers.is_empty()
    }

    pub fn iter(&self) -> impl Iterator<Item = (MarkerId, &Marker)> {
        self.markers.iter().map(|(id, slot)| (id, &slot.marker))
    }

    //remove every marker and path; their ids all go stale
    pub fn clear(&mut self) {
        if self.markers.is_empty() && self.paths.is_empty() {
            return;
        }
        self.markers.clear();
        self.paths.clear();
        let stamp = self.bump();
        (self.marker_layout, self.path_layout) = (stamp, stamp);
    }

    //a polyline of great-circle arcs through points (a route, a front line), drawn by the line pass in style at MARKER_Z (see set_path_z), under the sprites of its z. its dash pattern runs on unbroken across the points. fewer than two points draw nothing. a path takes no part in placement
    pub fn add_path(&mut self, points: Vec<DVec3>, style: LineStyle) -> PathId {
        debug_assert_path(&points);
        let stamp = self.bump();
        self.path_layout = stamp;
        self.paths.insert(PathSlot {
            points,
            style,
            z: MARKER_Z,
            stamp,
            shape: stamp,
        })
    }

    //a small circle of radius radians (in (0, PI)) round center, a missile's range or a blast's reach, as a closed path drawn and picked like any other: path_points reads its points back and set_path_points reshapes it. it takes as many points as keep its great-circle chords within a flat map's line tolerance of the true circle, so on every view it reads as a circle down to the deepest zoom: about 1000 for one a quarter of the globe across, a few hundred for one of 600 km
    pub fn add_circle(&mut self, center: DVec3, radius: f64, style: LineStyle) -> PathId {
        self.add_path(small_circle(center, radius, FLAT_RENDER_MAX_DEV), style)
    }

    //a path's draw order among every marker and label set's (see Marker); each view re-concatenates the set's paths
    pub fn set_path_z(&mut self, id: PathId, z: i32) {
        if self.paths.get(id).is_some_and(|slot| slot.z != z) {
            self.paths[id].z = z;
            self.path_layout = self.bump();
        }
    }

    pub fn remove_path(&mut self, id: PathId) -> bool {
        let removed = self.paths.remove(id).is_some();
        if removed {
            self.path_layout = self.bump();
        }
        removed
    }

    //replace a path's points; each view re-tessellates the path and re-uploads the set's paths
    pub fn set_path_points(&mut self, id: PathId, points: Vec<DVec3>) {
        debug_assert_path(&points);
        if self.paths.get(id).is_some_and(|slot| slot.points != points) {
            let stamp = self.bump();
            let slot = &mut self.paths[id];
            slot.points = points;
            slot.shape = stamp;
            self.path_layout = stamp;
        }
    }

    //restyle a path; each view rewrites only its instances
    pub fn set_path_style(&mut self, id: PathId, style: LineStyle) {
        if self.paths.get(id).is_some_and(|slot| slot.style != style) {
            let stamp = self.bump();
            let slot = &mut self.paths[id];
            slot.style = style;
            slot.stamp = stamp;
        }
    }

    pub fn path_points(&self, id: PathId) -> Option<&[DVec3]> {
        self.paths.get(id).map(|slot| slot.points.as_slice())
    }

    pub fn path_style(&self, id: PathId) -> Option<LineStyle> {
        self.paths.get(id).map(|slot| slot.style)
    }

    pub fn path_z(&self, id: PathId) -> Option<i32> {
        self.paths.get(id).map(|slot| slot.z)
    }

    pub fn path_count(&self) -> usize {
        self.paths.len()
    }

    pub fn paths(&self) -> impl Iterator<Item = PathId> + '_ {
        self.paths.keys()
    }

    pub(crate) fn stamp(&self) -> u64 {
        self.stamp
    }

    pub(crate) fn marker_layout(&self) -> u64 {
        self.marker_layout
    }

    pub(crate) fn path_layout(&self) -> u64 {
        self.path_layout
    }

    //every marker with its draw-order key (z, then order of addition) and the stamp of its latest change
    pub(crate) fn marker_slots(&self) -> impl Iterator<Item = (MarkerId, &Marker, (i32, u64), u64)> {
        self.markers.iter().map(|(id, s)| (id, &s.marker, (s.marker.z, s.seq), s.stamp))
    }

    //every path with its points, style, and the stamps of its latest restyle and of its points
    pub(crate) fn path_slots(&self) -> impl Iterator<Item = (PathId, &[DVec3], &LineStyle, u64, u64)> {
        self.paths.iter().map(|(id, s)| (id, s.points.as_slice(), &s.style, s.stamp, s.shape))
    }

    //every path's z
    pub(crate) fn path_zs(&self) -> impl Iterator<Item = (PathId, i32)> + '_ {
        self.paths.iter().map(|(id, s)| (id, s.z))
    }

    fn bump(&mut self) -> u64 {
        self.stamp += 1;
        self.stamp
    }

    fn update(&mut self, id: MarkerId, change: impl FnOnce(&mut Marker)) {
        let Some(slot) = self.markers.get(id) else { return };
        let mut marker = slot.marker;
        change(&mut marker);
        if marker != slot.marker {
            let stamp = self.bump();
            let slot = &mut self.markers[id];
            slot.marker = marker;
            slot.stamp = stamp;
        }
    }
}

//MIN_CIRCLE_POINTS to MAX_CIRCLE_POINTS points round the small circle, closed (its last point its first), as many as keep each great-circle chord within max_dev radians of the circle: a chord across a step of t radians bulges from it by about sin(radius) t² / 8
const MIN_CIRCLE_POINTS: usize = 16;
const MAX_CIRCLE_POINTS: usize = 4096;
fn small_circle(center: DVec3, radius: f64, max_dev: f64) -> Vec<DVec3> {
    debug_assert!(is_unit(center), "Markers: a circle's center is not a unit vector");
    debug_assert!(
        radius > 0.0 && radius < std::f64::consts::PI,
        "Markers: a circle's radius {radius} is not in (0, PI)"
    );
    let step = (8.0 * max_dev / radius.sin()).sqrt();
    let n = ((std::f64::consts::TAU / step).ceil() as usize).clamp(MIN_CIRCLE_POINTS, MAX_CIRCLE_POINTS);
    let east = local_east(center);
    let north = center.cross(east);
    (0..=n)
        .map(|k| {
            let a = (k % n) as f64 / n as f64 * std::f64::consts::TAU;
            (center * radius.cos() + (east * a.cos() + north * a.sin()) * radius.sin()).normalize()
        })
        .collect()
}

fn debug_assert_path(points: &[DVec3]) {
    debug_assert!(points.iter().all(|&p| is_unit(p)), "Markers: a path point is not a unit vector");
    debug_assert!(
        points.windows(2).all(|w| arc_is_well_defined(w[0], w[1])),
        "Markers: two consecutive path points are coincident or antipodal"
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sphere::primitives::{lat_lon_to_unit, spherical_distance};

    const STYLE: MarkerStyle = MarkerStyle::disk(Color::WHITE, 4.0);

    fn marker(lon: f64) -> Marker {
        Marker {
            tag: 7,
            ..Marker::new(lat_lon_to_unit(0.0, lon), STYLE)
        }
    }

    #[test]
    fn unchanged_writes_and_stale_ids_stamp_nothing() {
        let mut set = Markers::new();
        let id = set.add(marker(0.1));
        let stamp = set.stamp();
        set.set_pos(id, lat_lon_to_unit(0.0, 0.1));
        set.set_style(id, STYLE);
        set.set_rotation(id, Rotation::ScreenUp);
        set.set_z(id, MARKER_Z);
        set.set_path_z(PathId::default(), 3);
        set.set_tag(id, 9);
        set.set_pickable(id, false);
        assert_eq!(set.stamp(), stamp);
        assert_eq!(set.get(id).unwrap().tag, 9);
        assert!(!set.get(id).unwrap().pickable);
        set.remove(id);
        let stamp = set.stamp();
        set.set_pos(id, lat_lon_to_unit(0.0, 0.2));
        assert_eq!(set.stamp(), stamp, "a removed marker's id is stale");
        assert!(set.get(id).is_none());
    }

    //a move or restyle stamps the marker alone; an add, remove or z change moves the layout a view rebuilds its draw order on
    #[test]
    fn moves_stamp_the_marker_and_structure_stamps_the_layout() {
        let mut set = Markers::new();
        let a = set.add(marker(0.1));
        let b = set.add(marker(0.2));
        let layout = set.marker_layout();
        set.set_pos(b, lat_lon_to_unit(0.1, 0.2));
        set.set_rotation(b, Rotation::Bearing(1.0));
        assert_eq!(set.marker_layout(), layout, "a move or a turn keeps the draw order");
        let stamps: Vec<_> = set.marker_slots().map(|(id, _, _, stamp)| (id, stamp)).collect();
        assert!(stamps.contains(&(b, set.stamp())) && !stamps.contains(&(a, set.stamp())));
        set.set_z(a, 3);
        assert_eq!(set.marker_layout(), set.stamp());
        let key = set.marker_slots().find(|s| s.0 == a).unwrap().2;
        assert_eq!(key, (3, 0), "z first, then the order of addition");
    }

    //a circle's points lie on it and close it, each chord's middle strays from it no more than the tolerance, and a larger circle takes more points
    #[test]
    fn a_circle_keeps_to_its_radius() {
        let center = lat_lon_to_unit(0.9, -1.2);
        let mut counts = Vec::new();
        for radius in [1e-4, 0.01, 0.1, 1.0, 1.7, 3.0] {
            let mut set = Markers::new();
            let id = set.add_circle(center, radius, LineStyle::solid(Color::WHITE, 1.0));
            let points = set.path_points(id).unwrap();
            assert_eq!(points.first(), points.last());
            for w in points.windows(2) {
                assert!((spherical_distance(center, w[0]) - radius).abs() < 1e-12);
                let mid = (w[0] + w[1]).normalize();
                let dev = (spherical_distance(center, mid) - radius).abs();
                assert!(dev <= FLAT_RENDER_MAX_DEV * 1.01, "radius {radius}: a chord strays {dev}");
            }
            counts.push(points.len());
        }
        assert!(counts.windows(2).take(4).all(|w| w[0] <= w[1]), "{counts:?}");
        assert_eq!(counts[0], MIN_CIRCLE_POINTS + 1);
        assert!(counts.iter().all(|&n| n <= MAX_CIRCLE_POINTS + 1));
    }

    #[test]
    fn path_geometry_stamps_the_path_layout_and_a_restyle_the_path() {
        let mut set = Markers::new();
        let points = vec![lat_lon_to_unit(0.0, 0.0), lat_lon_to_unit(0.0, 0.3)];
        let path = set.add_path(points.clone(), LineStyle::solid(Color::WHITE, 2.0));
        let layout = set.path_layout();
        set.set_path_points(path, points);
        set.set_path_style(path, LineStyle::solid(Color::WHITE, 2.0));
        assert_eq!(set.stamp(), layout, "unchanged writes stamp nothing");
        set.set_path_style(path, LineStyle::solid(Color::WHITE, 3.0));
        assert_eq!(set.path_layout(), layout, "a restyle re-tessellates nothing");
        set.set_path_points(path, vec![lat_lon_to_unit(0.0, 0.0), lat_lon_to_unit(0.2, 0.3)]);
        assert_eq!(set.path_layout(), set.stamp());
        assert!(set.remove_path(path) && !set.remove_path(path));
        assert_eq!(set.path_count(), 0);
    }

    #[test]
    fn clear_stales_every_id() {
        let mut set = Markers::new();
        let id = set.add(marker(0.1));
        let path = set.add_path(vec![], LineStyle::solid(Color::WHITE, 2.0));
        set.clear();
        assert!(set.is_empty() && set.path_count() == 0);
        assert!(set.get(id).is_none() && set.path_style(path).is_none());
        assert_eq!((set.marker_layout(), set.path_layout()), (set.stamp(), set.stamp()));
        assert_ne!(Markers::new().id(), set.id(), "every set has its own id");
    }
}
