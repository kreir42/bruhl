use crate::{Color, Point};
use crate::{
    flat::FLAT_RENDER_MAX_DEV,
    labels::{Collision, MARKER_Z, WARPED_MIN_PX},
    sphere::primitives::{dvec, dvecs, local_east, to_point},
    style::{IconId, LineStyle, ScaleRange},
};
use glam::DVec3;
use slotmap::{SlotMap, new_key_type};
use std::sync::atomic::{AtomicU64, Ordering};

static NEXT_MARKERS_ID: AtomicU64 = AtomicU64::new(0); //hands each Markers set a process-unique id

new_key_type! {
    ///A marker's handle in its Markers set. Generational, so the id of a removed marker never names a later one.
    pub struct MarkerId;
    ///A path's handle in its Markers set, generational like MarkerId.
    pub struct PathId;
}

///How big a marker draws, as its radius: a disk's, or half an icon's longer side. Px and Surface draw flat, upright on screen or turned by the marker's Rotation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum MarkerSize {
    ///A constant size on screen, logical pixels.
    Px(f32),
    ///A disk of radius_rad on the surface, at the view's local scale round the marker (the larger of its north-south and east-west ones), clamped to [min_px, max_px] logical pixels: it grows as the view zooms in and toward the Mercator poles. A min_px of 0 lets it shrink to nothing.
    Surface { radius_rad: f64, min_px: f32, max_px: f32 },
    ///Painted on the map (a unit counter, a city's footprint): a disk of radius_rad on the surface projected with the map, so it foreshortens toward the globe's limb and stretches toward the Mercator poles. Never clamped, only hidden while its radius draws smaller than min_px logical pixels. Picked where the cursor's surface point lies within radius_rad of it.
    Decal { radius_rad: f64, min_px: f32 },
}

impl MarkerSize {
    ///A decal of radius_rad, hidden below WARPED_MIN_PX.
    pub const fn decal(radius_rad: f64) -> Self {
        Self::Decal {
            radius_rad,
            min_px: WARPED_MIN_PX,
        }
    }
}

///How a marker draws: an icon, or a disk without one (or once its icon is removed).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MarkerStyle {
    ///A disk's color, or what an icon's image is multiplied by outside its mask: white keeps the art.
    pub color: Color,
    ///What an icon's image is multiplied by inside its mask (Bruhl::add_icon's), to recolor only the masked part.
    pub secondary: Color,
    pub size: MarkerSize,
    ///Drawn with its longer side across the size's diameter. Icons are sampled without mipmaps, so they look best added at about the size they draw at.
    pub icon: Option<IconId>,
}

impl MarkerStyle {
    ///A disk radius_px logical pixels in radius.
    pub const fn disk(color: Color, radius_px: f32) -> Self {
        Self {
            color,
            secondary: Color::WHITE,
            size: MarkerSize::Px(radius_px),
            icon: None,
        }
    }

    ///An icon sized as a disk of radius_px logical pixels, multiplied by color.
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

///Which way up an icon draws; a disk ignores it. A decal (MarkerSize::Decal) has no screen to be upright on, so it reads ScreenUp as north up and Screen(a) as Bearing(a).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum Rotation {
    ///The icon's top toward the top of the screen.
    #[default]
    ScreenUp,
    ///The icon's top along this bearing on the surface, radians clockwise from local north, so a unit faces along its route in every view. Screen up at a pole, where a bearing names no direction.
    Bearing(f64),
    ///The icon's top this many radians clockwise from the screen's top.
    Screen(f64),
}

///One retained marker (a unit, a city).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Marker {
    pub pos: Point,
    pub style: MarkerStyle,
    ///Which way up its icon draws.
    pub rotation: Rotation,
    ///Its placement and draw order across every marker and label set (see Label): higher on top, ties to the later set handed in, then to the later marker added.
    pub z: i32,
    ///Block by default: always shown, with the labels on its z keeping clear of it. A Hide marker is hidden, and not picked, where it would overlap one placed before it.
    pub collision: Collision,
    ///Higher places first.
    pub priority: i32,
    pub scales: ScaleRange,
    ///Whether MapView::pick can hit it; an unpickable one (a decorative halo) lets the pick fall through to what lies under it.
    pub pickable: bool,
    ///The app's own, which views draw nothing from.
    pub tag: u64,
}

impl Marker {
    ///A pickable, screen-up marker at MARKER_Z that blocks, at priority 0 and every scale, with tag 0; set the rest with struct update syntax.
    pub fn new(pos: Point, style: MarkerStyle) -> Self {
        Self {
            pos,
            style,
            rotation: Rotation::ScreenUp,
            z: MARKER_Z,
            collision: Collision::Block,
            priority: 0,
            scales: ScaleRange::ALL,
            pickable: true,
            tag: 0,
        }
    }
}

///A marker named across sets, by its set's id (Markers::id) and its id there, as Label::attached holds it.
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
    points: Vec<Point>,
    style: LineStyle,
    z: i32,
    stamp: u64, //the set's stamp at this path's latest restyle
    shape: u64, //the set's stamp when its points were last set
}

///A set of retained markers and paths. It holds no GPU state, so an app can keep several, and each view draws the sets it is handed (all units on the main view, one player's on a minimap).
///
///Each view catches up on what changed since it last looked: a marker moved, turned or restyled re-uploads only its own sprite, and a path restyled rewrites only its own lines, so moving every unit each tick stays cheap. Adding or removing a marker or changing its z rebuilds the set's draw order in each view, and adding, removing or reshaping a path re-tessellates it and re-uploads the set's paths. The setters ignore stale ids and unchanged values, so an app can push its whole state every tick.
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

impl Markers {
    pub fn new() -> Self {
        Self::default()
    }

    ///Process-unique, naming the set in MarkerRef and pick hits.
    pub fn id(&self) -> u64 {
        self.id
    }

    pub fn add(&mut self, marker: Marker) -> MarkerId {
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

    pub fn set_pos(&mut self, id: MarkerId, pos: Point) {
        self.update(id, |m| m.pos = pos);
    }

    pub fn set_style(&mut self, id: MarkerId, style: MarkerStyle) {
        self.update(id, |m| m.style = style);
    }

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
            slot.marker.priority = priority; //as set_collision
        }
    }

    pub fn set_scales(&mut self, id: MarkerId, scales: ScaleRange) {
        if let Some(slot) = self.markers.get_mut(id) {
            slot.marker.scales = scales; //as set_collision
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

    ///Remove every marker and path; their ids all go stale.
    pub fn clear(&mut self) {
        if self.markers.is_empty() && self.paths.is_empty() {
            return;
        }
        self.markers.clear();
        self.paths.clear();
        let stamp = self.bump();
        (self.marker_layout, self.path_layout) = (stamp, stamp);
    }

    ///A polyline of great-circle arcs through points (a route, a front line), at MARKER_Z under the sprites of its z (see set_path_z), its dash running on unbroken across the points. Fewer than two points draw nothing, and two consecutive points with no arc between them (the same point, or opposite ones) leave a gap. A path takes no part in placement.
    pub fn add_path(&mut self, points: Vec<Point>, style: LineStyle) -> PathId {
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

    ///A small circle of radius radians (in (0, PI)) round center (a missile's range, a blast's reach), as a closed path. It takes as many points as keep it a circle down to the deepest zoom: about 1000 for one a quarter of the globe across, a few hundred for one of 600 km.
    pub fn add_circle(&mut self, center: Point, radius: f64, style: LineStyle) -> PathId {
        self.add_path(small_circle(dvec(center), radius, FLAT_RENDER_MAX_DEV), style)
    }

    ///A path's draw order among every marker and label set's (see Marker::z).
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

    pub fn set_path_points(&mut self, id: PathId, points: Vec<Point>) {
        if self.paths.get(id).is_some_and(|slot| slot.points != points) {
            let stamp = self.bump();
            let slot = &mut self.paths[id];
            slot.points = points;
            slot.shape = stamp;
            self.path_layout = stamp;
        }
    }

    pub fn set_path_style(&mut self, id: PathId, style: LineStyle) {
        if self.paths.get(id).is_some_and(|slot| slot.style != style) {
            let stamp = self.bump();
            let slot = &mut self.paths[id];
            slot.style = style;
            slot.stamp = stamp;
        }
    }

    pub fn path_points(&self, id: PathId) -> Option<&[Point]> {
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

    #[doc(hidden)]
    pub fn stamp(&self) -> u64 {
        self.stamp
    }

    #[doc(hidden)]
    pub fn marker_layout(&self) -> u64 {
        self.marker_layout
    }

    #[doc(hidden)]
    pub fn path_layout(&self) -> u64 {
        self.path_layout
    }

    //every marker with its draw-order key (z, then order of addition) and the stamp of its latest change
    #[doc(hidden)]
    pub fn marker_slots(&self) -> impl Iterator<Item = (MarkerId, &Marker, (i32, u64), u64)> {
        self.markers.iter().map(|(id, s)| (id, &s.marker, (s.marker.z, s.seq), s.stamp))
    }

    //every path with its points, style, and the stamps of its latest restyle and of its points
    #[doc(hidden)]
    pub fn path_slots(&self) -> impl Iterator<Item = (PathId, &[DVec3], &LineStyle, u64, u64)> {
        self.paths.iter().map(|(id, s)| (id, dvecs(&s.points), &s.style, s.stamp, s.shape))
    }

    //every path's z
    #[doc(hidden)]
    pub fn path_zs(&self) -> impl Iterator<Item = (PathId, i32)> + '_ {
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
fn small_circle(center: DVec3, radius: f64, max_dev: f64) -> Vec<Point> {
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
            to_point((center * radius.cos() + (east * a.cos() + north * a.sin()) * radius.sin()).normalize())
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::map::Point;

    const STYLE: MarkerStyle = MarkerStyle::disk(Color::WHITE, 4.0);

    fn marker(lon: f64) -> Marker {
        Marker {
            tag: 7,
            ..Marker::new(Point::from_lat_lon(0.0, lon), STYLE)
        }
    }

    #[test]
    fn unchanged_writes_and_stale_ids_stamp_nothing() {
        let mut set = Markers::new();
        let id = set.add(marker(0.1));
        let stamp = set.stamp();
        set.set_pos(id, Point::from_lat_lon(0.0, 0.1));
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
        set.set_pos(id, Point::from_lat_lon(0.0, 0.2));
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
        set.set_pos(b, Point::from_lat_lon(0.1, 0.2));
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
        let center = Point::from_lat_lon(0.9, -1.2);
        let mut counts = Vec::new();
        for radius in [1e-4, 0.01, 0.1, 1.0, 1.7, 3.0] {
            let mut set = Markers::new();
            let id = set.add_circle(center, radius, LineStyle::solid(Color::WHITE, 1.0));
            let points = set.path_points(id).unwrap();
            assert_eq!(points.first(), points.last());
            for w in points.windows(2) {
                assert!((center.distance(w[0]) - radius).abs() < 1e-12);
                let dev = (center.distance(w[0].slerp(w[1], 0.5)) - radius).abs();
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
        let points = vec![Point::from_lat_lon(0.0, 0.0), Point::from_lat_lon(0.0, 0.3)];
        let path = set.add_path(points.clone(), LineStyle::solid(Color::WHITE, 2.0));
        let layout = set.path_layout();
        set.set_path_points(path, points);
        set.set_path_style(path, LineStyle::solid(Color::WHITE, 2.0));
        assert_eq!(set.stamp(), layout, "unchanged writes stamp nothing");
        set.set_path_style(path, LineStyle::solid(Color::WHITE, 3.0));
        assert_eq!(set.path_layout(), layout, "a restyle re-tessellates nothing");
        set.set_path_points(path, vec![Point::from_lat_lon(0.0, 0.0), Point::from_lat_lon(0.2, 0.3)]);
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
