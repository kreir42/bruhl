use super::Rings;
use crate::Point;
use crate::sphere::primitives::{arc_lat_extremes, spherical_distance};
use glam::DVec3;
use std::f64::consts::{FRAC_PI_2, PI, TAU};

pub(super) const OUTER_PROBE_OFFSET: f64 = 1e-7; //reference nudge for the outer-face test: far above f64 noise, and thinner than any feature a map can sensibly hold (0.6 m on Earth)

//an area's bounds, computed once at build. the cap covers its boundary, and so does the lon range while it is at most PI wide (a wider area is drawn over the whole period instead: FLAT_WIDE in faces.rs), and the interior stays inside them only when outer is false; the lat range covers the interior too
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::NoUninit, bytemuck::CheckedBitPattern)]
pub struct AreaBounds {
    pub cap_center: Point,
    pub cap_radius: f64, //angular radius, radians; PI where the boundary has no usable center
    pub lon_min: f64,
    pub lon_max: f64, //past PI when the box wraps through the antimeridian
    pub lat_min: f64,
    pub lat_max: f64,
    pub outer: bool, //the interior reaches the antipode of the cap center, or the area has no boundary at all
    pad: [u8; 7],    //spelled out, so the struct has no uninitialized bytes and a baked map can store it as bytes
}

//coordinate convention matches lat_lon_to_unit
pub(super) fn area_bounds(rings: &Rings, area: usize) -> AreaBounds {
    let area_rings = rings.of_area(area);
    let verts: Vec<DVec3> = area_rings.clone().flat_map(|ring| rings.ring_points(ring).iter().copied()).collect();
    if verts.is_empty() {
        return AreaBounds {
            cap_center: Point(DVec3::Z),
            cap_radius: PI,
            lon_min: 0.0,
            lon_max: 0.0,
            lat_min: 0.0,
            lat_max: 0.0,
            outer: true,
            pad: [0; 7],
        };
    }
    //cap: centroid direction, radius = furthest boundary vertex
    let sum: DVec3 = verts.iter().copied().sum();
    let (cap_center, cap_radius) = if sum.length() > 1e-9 {
        let center = sum.normalize();
        (center, verts.iter().map(|&v| spherical_distance(center, v)).fold(0.0, f64::max))
    } else {
        (DVec3::Z, PI)
    };
    //lat range: each boundary edge is a great-circle arc that bows toward the nearer pole, so the extreme latitude can lie between two vertices, not at them. take it over every arc, or the flat fill quad falls short of the curved boundary
    let (mut lat_min, mut lat_max) = (f64::INFINITY, f64::NEG_INFINITY);
    for ring in area_rings.clone() {
        let ring = rings.ring_points(ring);
        for i in 0..ring.len() {
            let (lo, hi) = arc_lat_extremes(ring[i], ring[(i + 1) % ring.len()]);
            lat_min = lat_min.min(lo);
            lat_max = lat_max.max(hi);
        }
    }
    //latitude has no extreme inside an area but at a pole, so past the boundary's range the interior reaches only a pole it holds
    let holds = |pole: DVec3| area_rings.clone().all(|ring| rings.ring_contains(ring, pole, OUTER_PROBE_OFFSET));
    if holds(DVec3::Y) {
        lat_max = FRAC_PI_2;
    }
    if holds(DVec3::NEG_Y) {
        lat_min = -FRAC_PI_2;
    }
    //lon range: the minimal covering arc is the complement of the largest gap between sorted longitudes
    let mut lons: Vec<f64> = verts.iter().map(|d| (-d.z).atan2(d.x)).collect();
    lons.sort_by(f64::total_cmp);
    let n = lons.len();
    let mut gap = TAU - (lons[n - 1] - lons[0]); //wrap gap across the antimeridian
    let mut gap_at = n - 1;
    for i in 0..n - 1 {
        let g = lons[i + 1] - lons[i];
        if g > gap {
            gap = g;
            gap_at = i;
        }
    }
    let (lon_min, lon_max) = if gap_at == n - 1 {
        (lons[0], lons[n - 1]) //covering arc is contiguous, no wrap
    } else {
        (lons[gap_at + 1], lons[gap_at] + TAU) //covering arc wraps through the antimeridian
    };
    //an area whose interior is the "outer" side is not contained by the cap of its boundary vertices. test the point farthest from the cap center: if the area reaches its own antipode, no sub-hemisphere cap bounds it
    let antipode = -cap_center;
    let outer = area_rings.clone().all(|ring| rings.ring_contains(ring, antipode, OUTER_PROBE_OFFSET));
    AreaBounds {
        cap_center: Point(cap_center),
        cap_radius,
        lon_min,
        lon_max,
        lat_min,
        lat_max,
        outer,
        pad: [0; 7],
    }
}
