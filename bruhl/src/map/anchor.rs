use super::{AreaBounds, AreaId, Map, Rings, bounds::OUTER_PROBE_OFFSET};
use crate::sphere::primitives::{nearest_point_on_arc, spherical_distance};
use glam::{DVec2, DVec3};
use std::{
    cmp::Ordering,
    collections::{BinaryHeap, HashMap, HashSet, VecDeque},
    f64::consts::{PI, SQRT_2},
};

const PRECISION: f64 = 5e-3; //the search stops once no cell can beat the best clearance found by more than this fraction of the area's reach
const MAX_CELLS: usize = 2048; //and in any case after evaluating this many cells, so an area with a long boundary stays bounded

//where a label sits in an area or a group of areas: the point farthest from the boundary (its pole of inaccessibility) and that distance, radians, the radius of the largest circle around it that stays inside
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AreaAnchor {
    pub pos: DVec3,
    pub clearance: f64,
}

//one square cell of the search, in the azimuthal-equidistant plane around the area's centre: its centre (x, y), half its side, and the signed clearance of its centre (negative outside the area)
struct Cell {
    x: f64,
    y: f64,
    half: f64,
    d: f64,
}

impl Cell {
    //no point of the cell is farther inside than this: the plane-to-sphere map is 1-Lipschitz (its radial scale is 1, its tangential one sin ρ / ρ), so a point of the cell lies within half × √2 of the centre on the sphere too, and the signed clearance is 1-Lipschitz
    fn potential(&self) -> f64 {
        self.d + self.half * SQRT_2
    }
}

impl PartialEq for Cell {
    fn eq(&self, other: &Self) -> bool {
        self.potential() == other.potential()
    }
}

impl Eq for Cell {}

impl PartialOrd for Cell {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Cell {
    fn cmp(&self, other: &Self) -> Ordering {
        self.potential().total_cmp(&other.potential())
    }
}

//an area's pole of inaccessibility, by polylabel's search (Agafonkin, mapbox/polylabel) moved onto the sphere: square cells over the azimuthal-equidistant plane around the cap centre (or, for an outer area, its antipode), refined best potential first until none can beat the best clearance by more than PRECISION of the reach. an area without a boundary covers the sphere: its anchor is its cap centre with clearance π
pub(super) fn pole(rings: &Rings, a: usize, bounds: &AreaBounds) -> AreaAnchor {
    let area_rings = rings.of_area(a);
    if area_rings.is_empty() {
        return AreaAnchor {
            pos: bounds.cap_center,
            clearance: PI,
        };
    }
    let centre = if bounds.outer { -bounds.cap_center } else { bounds.cap_center };
    let reach = if bounds.outer { PI } else { bounds.cap_radius.min(PI) };
    let plane = Plane::new(centre);
    let at = |x: f64, y: f64| plane.to_sphere(DVec2::new(x, y));
    let sides: Vec<Side> = area_rings
        .clone()
        .flat_map(|ring| {
            let (points, filament) = (rings.ring_points(ring), rings.ring_filament(ring));
            (0..points.len()).map(move |i| Side::new(points[i], points[(i + 1) % points.len()], filament[i]))
        })
        .collect();
    //the distance to the nearest side, negative outside the area. when that side's nearest point lies inside its arc, the point is on the area's side of the side's great circle exactly when it is inside, as the shortest path to the boundary meets it square on; when it is an endpoint, on a filament or on a degenerate side, the rings' own test decides
    let signed_clearance = |p: DVec3| {
        let (mut d, mut across) = (f64::INFINITY, None);
        for side in &sides {
            let (ds, a) = side.distance(p);
            if ds < d {
                (d, across) = (ds, a);
            }
        }
        let inside = across.unwrap_or_else(|| area_rings.clone().all(|ring| rings.ring_contains(ring, p, OUTER_PROBE_OFFSET)));
        if inside { d } else { -d }
    };
    let cell = |x: f64, y: f64, half: f64| Cell {
        x,
        y,
        half,
        d: signed_clearance(at(x, y)),
    };
    let mut best = cell(0.0, 0.0, 0.0);
    let mut queue = BinaryHeap::new();
    let half = reach / 4.0;
    for i in 0..4 {
        for j in 0..4 {
            queue.push(cell((2 * i - 3) as f64 * half, (2 * j - 3) as f64 * half, half));
        }
    }
    let precision = (reach * PRECISION).max(1e-9);
    let mut evaluated = queue.len() + 1;
    while let Some(c) = queue.pop() {
        if c.d > best.d {
            best = Cell { half: 0.0, ..c };
        }
        if c.potential() - best.d <= precision || evaluated >= MAX_CELLS {
            break;
        }
        let half = c.half / 2.0;
        for (dx, dy) in [(-1.0, -1.0), (1.0, -1.0), (-1.0, 1.0), (1.0, 1.0)] {
            queue.push(cell(c.x + dx * half, c.y + dy * half, half));
        }
        evaluated += 4;
    }
    AreaAnchor {
        pos: at(best.x, best.y),
        clearance: best.d.max(0.0),
    }
}

//the azimuthal-equidistant plane around a point of the sphere: x east, y north, distances from the centre true
struct Plane {
    centre: DVec3,
    east: DVec3,
    north: DVec3,
}

impl Plane {
    fn new(centre: DVec3) -> Self {
        let east = DVec3::Y.cross(centre).try_normalize().unwrap_or(DVec3::NEG_Z);
        Self {
            centre,
            east,
            north: centre.cross(east),
        }
    }

    fn to_sphere(&self, q: DVec2) -> DVec3 {
        let rho = q.length();
        if rho < 1e-15 {
            return self.centre;
        }
        (self.centre * rho.cos() + (self.east * q.x + self.north * q.y) * (rho.sin() / rho)).normalize()
    }
}

//one directed side of an area's ring, its great circle's normal pointing into the area, and whether it is a filament, with the area on both sides
struct Side {
    u: DVec3,
    v: DVec3,
    normal: DVec3,
    n_hat: Option<DVec3>, //None for a side too short or too long to have a great circle
    filament: bool,
}

impl Side {
    fn new(u: DVec3, v: DVec3, filament: bool) -> Self {
        let normal = u.cross(v);
        let n_hat = (normal.length_squared() > f64::EPSILON * f64::EPSILON).then(|| normal.normalize());
        Self {
            u,
            v,
            normal,
            n_hat,
            filament,
        }
    }

    //the distance from p to the side's arc, as spherical_distance(p, nearest_point_on_arc(p, u, v)), and, when the nearest point lies inside the arc of a side with one area side, whether p is on the area's side
    fn distance(&self, p: DVec3) -> (f64, Option<bool>) {
        let eps_sq = f64::EPSILON * f64::EPSILON;
        if let Some(n_hat) = self.n_hat {
            let height = p.dot(n_hat);
            let in_plane = p - n_hat * height;
            if in_plane.length_squared() > eps_sq {
                let foot = in_plane.normalize();
                if self.normal.dot(self.u.cross(foot)) >= 0.0 && self.normal.dot(foot.cross(self.v)) >= 0.0 {
                    let across = (!self.filament && height != 0.0).then_some(height > 0.0);
                    return (spherical_distance(p, foot), across);
                }
                return (spherical_distance(p, self.u).min(spherical_distance(p, self.v)), None);
            }
        }
        (spherical_distance(p, self.u), None)
    }
}

impl Map {
    //an area's label anchor: its pole of inaccessibility and clearance, computed on first use and kept
    pub fn area_anchor(&self, a: AreaId) -> AreaAnchor {
        *self.anchors[a.index()].get_or_init(|| pole(&self.rings, a.index(), &self.bounds[a.index()]))
    }

    //the label anchor of a group of areas (a country of provinces): of its areas' own anchors, the one farthest from the group's boundary, i.e. from every edge of a member without a member on its other side, with that distance as its clearance. a group covering the sphere has clearance π. candidates are tried deepest in the group first (by steps across member borders from that boundary), and each stops measuring once it is no farther than the best so far. None for no areas
    pub fn region_anchor(&self, areas: &[AreaId]) -> Option<AreaAnchor> {
        let member: HashSet<AreaId> = areas.iter().copied().collect();
        let mut boundary = Vec::new();
        let mut depth: Vec<Option<u32>> = vec![None; areas.len()];
        let mut queue = VecDeque::new();
        for (i, &a) in areas.iter().enumerate() {
            for &(e, _) in self.areas[a.index()].cycles.iter().flatten() {
                let sides = self.sides[e.index()];
                if ![sides.left, sides.right].iter().all(|s| s.is_some_and(|s| member.contains(&s))) {
                    boundary.push(e);
                    if depth[i].is_none() {
                        depth[i] = Some(0);
                        queue.push_back(i);
                    }
                }
            }
        }
        boundary.sort_unstable();
        boundary.dedup();
        if boundary.is_empty() {
            let pos = areas
                .iter()
                .map(|&a| self.area_anchor(a))
                .max_by(|a, b| a.clearance.total_cmp(&b.clearance))?
                .pos;
            return Some(AreaAnchor { pos, clearance: PI });
        }
        let index: HashMap<AreaId, usize> = areas.iter().enumerate().map(|(i, &a)| (a, i)).collect();
        while let Some(i) = queue.pop_front() {
            let next = depth[i].map(|d| d + 1);
            for n in self.neighbors(areas[i]) {
                if let Some(&j) = index.get(n)
                    && depth[j].is_none()
                {
                    depth[j] = next;
                    queue.push_back(j);
                }
            }
        }
        let mut order: Vec<usize> = (0..areas.len()).collect();
        order.sort_by_key(|&i| std::cmp::Reverse(depth[i].unwrap_or(u32::MAX)));
        let mut best: Option<AreaAnchor> = None;
        for i in order {
            let p = self.area_anchor(areas[i]).pos;
            let floor = best.map_or(0.0, |b| b.clearance);
            let mut d = f64::INFINITY;
            for &e in &boundary {
                let edge = &self.edges[e.index()];
                let (u, v) = (self.vertices[edge.v0.index()].pos, self.vertices[edge.v1.index()].pos);
                d = d.min(spherical_distance(p, nearest_point_on_arc(p, u, v)));
                if d <= floor {
                    break;
                }
            }
            if d > floor || best.is_none() {
                best = Some(AreaAnchor { pos: p, clearance: d });
            }
        }
        best
    }

    //whether p lies in one of these areas (sorted)
    #[cfg(feature = "render")]
    pub(crate) fn region_contains(&self, members: &[AreaId], p: DVec3) -> bool {
        self.area_at(p, OUTER_PROBE_OFFSET).is_some_and(|a| members.binary_search(&a).is_ok())
    }

    //the boundary of a group of areas (sorted, without repeats): each edge of a member's cycle without a member on its other side, as an arc in the cycle's direction, the member on its left
    #[cfg(feature = "render")]
    pub(crate) fn region_boundary(&self, members: &[AreaId]) -> Vec<(DVec3, DVec3)> {
        let member = |a: Option<AreaId>| a.is_some_and(|a| members.binary_search(&a).is_ok());
        let mut arcs = Vec::new();
        for &a in members {
            for &(e, reversed) in self.areas[a.index()].cycles.iter().flatten() {
                let sides = self.sides[e.index()];
                if member(sides.left) && member(sides.right) {
                    continue;
                }
                let edge = &self.edges[e.index()];
                let (v0, v1) = (self.vertices[edge.v0.index()].pos, self.vertices[edge.v1.index()].pos);
                arcs.push(if reversed { (v1, v0) } else { (v0, v1) });
            }
        }
        arcs
    }
}
