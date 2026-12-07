use glam::DVec3;

//coordinate convention: unit sphere centered at origin
//+Y = north pole; (lat=0, lon=0) = +X; 90 deg west = +Z
//in the default orbit-camera view at yaw=pitch=0 and eye on +X, screen-right = world -Z: puts east on the right of the screen

const UNIT_TOL: f64 = 1e-9; //tolerance on |p|^2 - 1 for a vector to count as a point on the unit sphere; f64 normalization error is ~1e-16, so this only catches real misuse

//true if p is a unit vector, within UNIT_TOL. backs the debug_asserts at bruhl's public entry points
pub fn is_unit(p: DVec3) -> bool {
    (p.length_squared() - 1.0).abs() <= UNIT_TOL
}

//true if the shorter great-circle arc a->b is well-defined: its endpoints are neither coincident nor antipodal. the same |a x b| ~ 0 test the arc primitives guard on, so an arc that passes never takes their degenerate fallbacks
pub fn arc_is_well_defined(a: DVec3, b: DVec3) -> bool {
    a.cross(b).length_squared() > f64::EPSILON * f64::EPSILON
}

//a polyline's arcs, each pair of consecutive points but those with no well-defined arc between them (coincident or antipodal), which are skipped: a repeated point draws nothing, and a jump to the opposite point leaves a gap
pub fn polyline_arcs(points: &[DVec3]) -> impl Iterator<Item = [DVec3; 2]> + '_ {
    points.windows(2).map(|w| [w[0], w[1]]).filter(|&[a, b]| arc_is_well_defined(a, b))
}

//a polyline with each point that has no well-defined arc from the one kept before it dropped, so every consecutive pair is an arc
pub fn polyline_cleaned(points: &[DVec3]) -> Vec<DVec3> {
    let mut kept: Vec<DVec3> = Vec::with_capacity(points.len());
    for &p in points {
        if kept.last().is_none_or(|&last| arc_is_well_defined(last, p)) {
            kept.push(p);
        }
    }
    kept
}

//convert (latitude, longitude) in radians to a unit vector on the sphere
pub fn lat_lon_to_unit(lat_rad: f64, lon_rad: f64) -> DVec3 {
    let (sin_lat, cos_lat) = lat_rad.sin_cos();
    let (sin_lon, cos_lon) = lon_rad.sin_cos();
    DVec3::new(cos_lat * cos_lon, sin_lat, -cos_lat * sin_lon)
}

//inverse of lat_lon_to_unit, returns (lat, lon) in radians
//longitude at the poles is 0
pub fn unit_to_lat_lon(p: DVec3) -> (f64, f64) {
    debug_assert!(is_unit(p), "unit_to_lat_lon: {p:?} is not a unit vector");
    let lat = p.y.clamp(-1.0, 1.0).asin();
    let lon = (-p.z).atan2(p.x);
    (lat, lon)
}

//great-circle distance in radians
pub fn spherical_distance(a: DVec3, b: DVec3) -> f64 {
    debug_assert!(is_unit(a) && is_unit(b), "spherical_distance: {a:?} / {b:?} is not a unit vector");
    a.cross(b).length().atan2(a.dot(b))
}

//returns true if two points are antipodal
pub fn antipodal(a: DVec3, b: DVec3, eps: f64) -> bool {
    debug_assert!(is_unit(a) && is_unit(b), "antipodal: {a:?} / {b:?} is not a unit vector");
    a.dot(b) < -1.0 + eps
}

//Spherical Linear intERPolation: interpolate along the shorter great-circle arc a->b: t=0 -> a, t=1 -> b
//endpoints must not be antipodal; ~coincident endpoints fall back to a normalized linear blend
pub fn slerp(a: DVec3, b: DVec3, t: f64) -> DVec3 {
    debug_assert!(is_unit(a) && is_unit(b), "slerp: {a:?} / {b:?} is not a unit vector");
    debug_assert!(!antipodal(a, b, 1e-9), "slerp endpoints must not be antipodal");
    let l = spherical_distance(a, b);
    let s = l.sin();
    if s < 1e-9 {
        return (a + (b - a) * t).normalize();
    }
    (a * ((1.0 - t) * l).sin() + b * (t * l).sin()) / s
}

//the unit tangent pointing east at p (east is -Z at lon 0); at a pole, where east names no direction, -Z. mirrors local_east in sprite_screen.wgsl
pub fn local_east(p: DVec3) -> DVec3 {
    let e = DVec3::Y.cross(p);
    if e.length() < 1e-6 { DVec3::NEG_Z } else { e.normalize() }
}

//the exponential map at c: the unit point reached from c by walking |uv| radians along the great circle that leaves c in the direction uv of its tangent plane, whose x axis is the unit tangent x_axis and whose y axis is c × x_axis (north when x_axis is east). distances and directions from c are kept exactly, so a shape laid out in the plane in radians lands on the sphere as if painted there; the shaders mirror it as warp in sprite_screen.wgsl
pub fn exp_map(c: DVec3, x_axis: DVec3, uv: glam::DVec2) -> DVec3 {
    let d = uv.length();
    if d < 1e-15 {
        return c;
    }
    let dir = (x_axis * uv.x + c.cross(x_axis) * uv.y) / d;
    let (sin, cos) = d.sin_cos();
    (c * cos + dir * sin).normalize()
}

//exp_map's inverse: where the unit point p lies in c's tangent plane (x along x_axis, y along c × x_axis), in radians from c along the great circle to p, the same direction. the antipode of c, which every direction reaches, maps to (π, 0)
pub fn log_map(c: DVec3, x_axis: DVec3, p: DVec3) -> glam::DVec2 {
    let off = p - c * c.dot(p);
    let d = spherical_distance(c, p);
    match off.try_normalize() {
        Some(dir) => glam::DVec2::new(dir.dot(x_axis), dir.dot(c.cross(x_axis))) * d,
        None => glam::DVec2::new(d, 0.0),
    }
}

//compute the intersection of two shorter great-circle arcs, returns None if there's no unique crossing
pub fn arc_arc_intersect(a0: DVec3, a1: DVec3, b0: DVec3, b1: DVec3) -> Option<DVec3> {
    debug_assert!(
        [a0, a1, b0, b1].into_iter().all(is_unit),
        "arc_arc_intersect: an endpoint is not a unit vector"
    );
    //calculate |n| = sin(arc_length)
    let na = a0.cross(a1);
    let nb = b0.cross(b1);
    let eps_sq = f64::EPSILON * f64::EPSILON;
    if na.length_squared() <= eps_sq || nb.length_squared() <= eps_sq {
        //~0 means endpoints coincident or antipodal
        return None;
    }
    let i = na.cross(nb);
    if i.length_squared() <= eps_sq {
        //great circles coincide or are anti-parallel->no unique crossing point
        return None;
    }
    let i = i.normalize();
    //two antipodal candidates: whichever lies in both arc spans is the intersection
    if point_on_short_arc(i, a0, a1) && point_on_short_arc(i, b0, b1) {
        return Some(i);
    }
    let j = -i;
    if point_on_short_arc(j, a0, a1) && point_on_short_arc(j, b0, b1) {
        return Some(j);
    }
    None
}

//assuming p lies on the great circle defined by a0 and a1, returns true if it's on the shorter arc
//sign test around the great circle's normal: p is on the shorter arc iff it sits angularly at or ahead of a0 AND at or behind a1, both measured in the a0->a1 direction
fn point_on_short_arc(p: DVec3, a0: DVec3, a1: DVec3) -> bool {
    let n = a0.cross(a1);
    n.dot(a0.cross(p)) >= 0.0 && n.dot(p.cross(a1)) >= 0.0
}

//returns the nearest point of the shorter great-circle arc a0->a1 to point p
pub fn nearest_point_on_arc(p: DVec3, a0: DVec3, a1: DVec3) -> DVec3 {
    debug_assert!(
        is_unit(p) && is_unit(a0) && is_unit(a1),
        "nearest_point_on_arc: an input is not a unit vector"
    );
    debug_assert!(arc_is_well_defined(a0, a1), "nearest_point_on_arc: coincident or antipodal endpoints");
    let na = a0.cross(a1);
    let eps_sq = f64::EPSILON * f64::EPSILON;
    if na.length_squared() <= eps_sq {
        return a0; //arc ill-defined (endpoints coincident or antipodal): release builds fall back to an endpoint
    }
    let n_hat = na.normalize();
    //project p onto the plane of the great circle
    let p_in_plane = p - n_hat * p.dot(n_hat);
    if p_in_plane.length_squared() <= eps_sq {
        return a0; //p is a pole of the great circle, equidistant (PI/2) from every point on it
    }
    let p_proj = p_in_plane.normalize();
    if point_on_short_arc(p_proj, a0, a1) {
        p_proj
    } else if spherical_distance(p, a0) <= spherical_distance(p, a1) {
        a0
    } else {
        a1
    }
}

//returns true if p lies within angular distance eps of the shorter great-circle arc from a0 to a1
//for ~coincident endpoints, falls back to a distance test
//for antipodal endpoints the arc is undefined and behavior is unspecified
pub fn point_on_arc(p: DVec3, a0: DVec3, a1: DVec3, eps: f64) -> bool {
    debug_assert!(!antipodal(a0, a1, 1e-9), "point_on_arc: antipodal endpoints");
    if !arc_is_well_defined(a0, a1) {
        return spherical_distance(p, a0) < eps;
    }
    spherical_distance(p, nearest_point_on_arc(p, a0, a1)) < eps
}

//latitude extremes (radians, returned as (min, max)) reached along the shorter great-circle arc a->b, inclusive of its endpoints
pub fn arc_lat_extremes(a: DVec3, b: DVec3) -> (f64, f64) {
    debug_assert!(is_unit(a) && is_unit(b), "arc_lat_extremes: {a:?} / {b:?} is not a unit vector");
    debug_assert!(arc_is_well_defined(a, b), "arc_lat_extremes: coincident or antipodal endpoints");
    let lat = |y: f64| y.clamp(-1.0, 1.0).asin();
    let (mut lo, mut hi) = (lat(a.y).min(lat(b.y)), lat(a.y).max(lat(b.y)));
    let cross = a.cross(b);
    let cross_len = cross.length();
    if cross_len < 1e-12 {
        return (lo, hi); //endpoints coincident or antipodal: the arc is ill-defined, the endpoints are all release builds have
    }
    //p(t) = a*cos t + u*sin t traces the arc for t in [0, theta], u being the unit tangent at a pointing toward b
    let u = (cross / cross_len).cross(a);
    let theta = cross_len.atan2(a.dot(b)); //arc length in [0, PI]
    //p(t).y = a.y*cos t + u.y*sin t is stationary at t = atan2(u.y, a.y) + k*PI, of which only k = 0 and k = 1 can fall in [0, theta]; keep the stationary points lying on the arc
    let phi = u.y.atan2(a.y);
    for t in [phi, phi + std::f64::consts::PI] {
        if (0.0..=theta).contains(&t) {
            let l = lat(a.y * t.cos() + u.y * t.sin());
            lo = lo.min(l);
            hi = hi.max(l);
        }
    }
    (lo, hi)
}

//test if p lies strictly inside the spherical polygon defined by boundary, via parity ray-casting
//convention: boundary is a closed cycle, traversed with the polygon's interior on the LEFT, implicitly closed
//algorithm: pick an exterior reference r (a small offset to the RIGHT of an edge midpoint), cast the great-circle arc p->r, and count how many boundary edges it crosses; odd => p inside
//crossings use a half-open side rule: a vertex lying on the ray's great circle is assigned to the negative side, so a ray grazing a vertex is counted consistently, a transversal crossing once, a tangential touch twice
//the reference is chosen as the edge whose ray is most transverse to p (largest |p x r|), to avoid r being near-antipodal to p
//filament edges (a boundary cycle may run out along a dangling spur and back, traversing the spur in both directions) are never chosen as the reference: both sides of such an edge are interior, so its right-offset is not exterior. an edge is a filament edge iff its reverse also appears in the boundary
//the "on arc p->r" test uses a cross-product comparison rather than a dot/short-arc test, so it stays correct when p is near the antipode of r; TODO? remove given previous line?
//behavior is unspecified if p lies exactly on the boundary
//the offset must be large enough that f64 noise can't flip the side, yet smaller than the thinnest feature so it can't wrap to another part of the boundary
//f32 version in bruhl/src/render/faces.wgsl
pub fn point_in_spherical_polygon_eps(p: DVec3, boundary: &[DVec3], offset: f64) -> bool {
    debug_assert!(
        boundary.iter().copied().all(is_unit),
        "point_in_spherical_polygon_eps: a boundary vertex is not a unit vector"
    );
    let n = boundary.len();
    debug_assert!(
        n < 3 || (0..n).all(|i| arc_is_well_defined(boundary[i], boundary[(i + 1) % n])),
        "point_in_spherical_polygon_eps: a boundary edge has coincident or antipodal endpoints"
    );
    //directed edges, keyed on exact endpoint bits (spur endpoints share identical positions). use raw bits for comparison; TODO? ugly?
    type Bits = (u64, u64, u64);
    let bits = |v: DVec3| (v.x.to_bits(), v.y.to_bits(), v.z.to_bits());
    let directed: std::collections::HashSet<(Bits, Bits)> = (0..n).map(|i| (bits(boundary[i]), bits(boundary[(i + 1) % n]))).collect();
    point_in_ring(
        p,
        boundary,
        |i| directed.contains(&(bits(boundary[(i + 1) % n]), bits(boundary[i]))),
        offset,
    )
}

//the point_in_spherical_polygon_eps test with the filament classification supplied by the caller, so a caller that precomputed it (Map's baked rings) allocates nothing per query. is_filament(i) says whether the reverse of edge boundary[i] -> boundary[i + 1] also appears in the boundary
pub fn point_in_ring(p: DVec3, boundary: &[DVec3], is_filament: impl Fn(usize) -> bool, offset: f64) -> bool {
    debug_assert!(is_unit(p), "point_in_ring: {p:?} is not a unit vector");
    let n = boundary.len();
    if n < 3 {
        return false; //fewer than three vertices enclose no area: at most a filament out and back
    }
    let eps_sq = f64::EPSILON * f64::EPSILON;
    let (sin_delta, cos_delta) = offset.sin_cos(); //reference offset off the edge
    //pick the exterior reference r whose ray p->r is most transverse to p (largest |p x r|)
    let mut r_opt: Option<DVec3> = None;
    let mut best = eps_sq;
    for i in 0..n {
        let (a, b) = (boundary[i], boundary[(i + 1) % n]);
        if is_filament(i) {
            continue; //filament edge: its right side is interior, not exterior, so it cannot anchor the reference
        }
        let cross = a.cross(b);
        let mid = a + b;
        let (cross_sq, mid_sq) = (cross.length_squared(), mid.length_squared());
        if cross_sq <= eps_sq || mid_sq <= eps_sq {
            continue; //edge ill-defined (coincident or antipodal endpoints); TODO? debug_assert?
        }
        let candidate = mid / mid_sq.sqrt() * cos_delta - cross / cross_sq.sqrt() * sin_delta; //right-offset of the midpoint
        let transversality = p.cross(candidate).length_squared();
        if transversality > best {
            best = transversality;
            r_opt = Some(candidate);
        }
    }
    let Some(r) = r_opt else { return false }; //no usable edge, or p coincides with every reference or its antipode; TODO? debug_assert?
    //count crossings
    let n_ray = p.cross(r); //normal of the ray's great circle
    let mut crossings: u32 = 0;
    for i in 0..n {
        let (a, b) = (boundary[i], boundary[(i + 1) % n]);
        //half-open side rule: a vertex exactly on the ray's great circle counts as the negative side
        if (a.dot(n_ray) > 0.0) == (b.dot(n_ray) > 0.0) {
            continue;
        }
        let n_edge = a.cross(b);
        let i_raw = n_ray.cross(n_edge); //the two great circles meet at +-i_hat
        //relative degeneracy guard: |i_raw| = |n_ray|*|n_edge|*sin(angle between the two great circles), so it scales with the edge length. compare sin^2 of that angle against eps_sq rather than an absolute length, so a tiny feature's short edges aren't wrongly dropped (mirrors render/faces.wgsl)
        if i_raw.length_squared() <= eps_sq * n_ray.length_squared() * n_edge.length_squared() {
            continue; //edge degenerate or collinear with the ray
        }
        let i_hat = i_raw.normalize();
        let crossing = if i_hat.dot(a + b) >= 0.0 { i_hat } else { -i_hat };
        //count it only if it lies on the directed short arc p->r (cross-product test: robust when p, r near-antipodal)
        if p.cross(crossing).dot(n_ray) > 0.0 && crossing.cross(r).dot(n_ray) > 0.0 {
            crossings += 1;
        }
    }
    crossings % 2 == 1
}

//convenience wrapper using a fixed reference offset; the topology layer calls point_in_spherical_polygon_eps with a feature-size-derived offset instead
#[cfg(test)]
fn point_in_spherical_polygon(p: DVec3, boundary: &[DVec3]) -> bool {
    point_in_spherical_polygon_eps(p, boundary, 1e-3)
}

//bearing of great circle arc from v to neighbor, in radians, measured clockwise from local north, in range: (-PI, PI]; undefined at the poles
pub fn azimuth_at_vertex(v: DVec3, neighbor: DVec3) -> f64 {
    debug_assert!(
        is_unit(v) && is_unit(neighbor),
        "azimuth_at_vertex: {v:?} / {neighbor:?} is not a unit vector"
    );
    debug_assert!(arc_is_well_defined(v, neighbor), "azimuth_at_vertex: coincident or antipodal endpoints");
    let north_axis = DVec3::Y;
    let east_dir = north_axis.cross(v); //tangent at v in the increasing-longitude direction; |east_dir| = sqrt(1 - v.y^2)
    let north_dir = north_axis - v.y * v; //tangent at v in the increasing-latitude direction; same magnitude as east_dir
    let tangent = neighbor - neighbor.dot(v) * v; //projection of neighbor onto the tangent plane at v
    let t_east = tangent.dot(east_dir);
    let t_north = tangent.dot(north_dir);
    t_east.atan2(t_north)
}

//densify a shorter great-circle arc into a polyline whose every chord's deviation from the true arc is at most max_dev_rad
//deviation is measured as the 3D sagitta (see https://en.wikipedia.org/wiki/Sagitta_(geometry)) = 1 - cos(d/2) of the chord (treated as a small-angle radian)
//returns endpoints plus any interior vertices, in order
//the bisection stops at ARC_DENSIFY_MAX_DEPTH levels, so a tolerance too small to reach (or a release-build zero, negative or NaN one) yields at most 2^ARC_DENSIFY_MAX_DEPTH segments instead of exhausting the stack
pub fn arc_densify(a0: DVec3, a1: DVec3, max_dev_rad: f64) -> Vec<DVec3> {
    debug_assert!(is_unit(a0) && is_unit(a1), "arc_densify: {a0:?} / {a1:?} is not a unit vector");
    debug_assert!(max_dev_rad > 0.0, "arc_densify: max_dev_rad {max_dev_rad} is not positive");
    let mut out = vec![a0];
    densify_recurse(a0, a1, max_dev_rad, ARC_DENSIFY_MAX_DEPTH, &mut out);
    out.push(a1);
    out
}
const ARC_DENSIFY_MAX_DEPTH: u32 = 20; //a half-circle cut into 2^20 segments has a sagitta near 1e-12, below any useful tolerance
fn densify_recurse(a0: DVec3, a1: DVec3, max_dev_rad: f64, depth: u32, out: &mut Vec<DVec3>) {
    let sum = a0 + a1;
    let sum_len_sq = sum.length_squared();
    debug_assert!(
        sum_len_sq > 1e-20,
        "arc_densify: endpoints are antipodal or nearly so, midpoint not defined"
    );
    let d = spherical_distance(a0, a1);
    let sagitta = 1.0 - (d * 0.5).cos();
    if depth == 0 || sagitta <= max_dev_rad {
        return;
    }
    let mid = sum / sum_len_sq.sqrt();
    densify_recurse(a0, mid, max_dev_rad, depth - 1, out);
    out.push(mid);
    densify_recurse(mid, a1, max_dev_rad, depth - 1, out);
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::{FRAC_PI_2, FRAC_PI_4, PI};

    #[test]
    fn origin_round_trip() {
        let p = lat_lon_to_unit(0.0, 0.0);
        assert!((p - DVec3::new(1.0, 0.0, 0.0)).length() < 1e-12);
        let (lat, lon) = unit_to_lat_lon(p);
        assert!(lat.abs() < 1e-12);
        assert!(lon.abs() < 1e-12);
    }

    #[test]
    fn east_lies_in_minus_z() {
        let p = lat_lon_to_unit(0.0, FRAC_PI_2);
        assert!((p - DVec3::new(0.0, 0.0, -1.0)).length() < 1e-12);
        let (lat, lon) = unit_to_lat_lon(p);
        assert!(lat.abs() < 1e-12);
        assert!((lon - FRAC_PI_2).abs() < 1e-12);
    }

    #[test]
    fn west_lies_in_plus_z() {
        let p = lat_lon_to_unit(0.0, -FRAC_PI_2);
        assert!((p - DVec3::new(0.0, 0.0, 1.0)).length() < 1e-12);
        let (lat, lon) = unit_to_lat_lon(p);
        assert!(lat.abs() < 1e-12);
        assert!((lon + FRAC_PI_2).abs() < 1e-12);
    }

    //round-trip: poles, equator, arbitrary
    #[test]
    fn north_pole_round_trip() {
        let p = lat_lon_to_unit(FRAC_PI_2, 0.0);
        assert!((p - DVec3::new(0.0, 1.0, 0.0)).length() < 1e-12);
        let (lat, _lon) = unit_to_lat_lon(p);
        assert!((lat - FRAC_PI_2).abs() < 1e-12);
    }

    #[test]
    fn south_pole_round_trip() {
        let p = lat_lon_to_unit(-FRAC_PI_2, 0.7);
        assert!((p - DVec3::new(0.0, -1.0, 0.0)).length() < 1e-12);
        let (lat, _lon) = unit_to_lat_lon(p);
        assert!((lat + FRAC_PI_2).abs() < 1e-12);
    }

    #[test]
    fn equator_round_trips() {
        for lon in [
            -PI + 0.1,
            -3.0 * FRAC_PI_4,
            -FRAC_PI_2,
            -FRAC_PI_4,
            0.0,
            FRAC_PI_4,
            FRAC_PI_2,
            3.0 * FRAC_PI_4,
            PI - 0.1,
        ] {
            let p = lat_lon_to_unit(0.0, lon);
            assert!((p.length() - 1.0).abs() < 1e-12, "lon={lon}: not unit, length={}", p.length());
            assert!(p.y.abs() < 1e-12, "lon={lon}: y={}", p.y);
            let (lat, rlon) = unit_to_lat_lon(p);
            assert!(lat.abs() < 1e-12, "lon={lon}: recovered lat={lat}");
            assert!((rlon - lon).abs() < 1e-12, "lon={lon}: recovered lon={rlon}");
        }
    }

    #[test]
    fn arbitrary_points_round_trips() {
        for (lat, lon) in [
            (0.123, 0.456),
            (-0.789, 1.234),
            (FRAC_PI_4, -FRAC_PI_4),
            (1.0, -2.5),
            (-1.4, 3.0),
            (0.001, -0.001),
        ] {
            let p = lat_lon_to_unit(lat, lon);
            assert!((p.length() - 1.0).abs() < 1e-12, "(lat,lon)=({lat},{lon}): not unit");
            let (rlat, rlon) = unit_to_lat_lon(p);
            assert!((rlat - lat).abs() < 1e-12, "lat {lat} -> {rlat}");
            assert!((rlon - lon).abs() < 1e-12, "lon {lon} -> {rlon}");
        }
    }

    #[test]
    fn pole_y_overshoot_is_clamped() {
        let above = DVec3::new(0.0, 1.0 + 1e-15, 0.0);
        let (lat, _lon) = unit_to_lat_lon(above);
        assert!((lat - FRAC_PI_2).abs() < 1e-12);
        let below = DVec3::new(0.0, -1.0 - 1e-15, 0.0);
        let (lat, _lon) = unit_to_lat_lon(below);
        assert!((lat + FRAC_PI_2).abs() < 1e-12);
    }

    //spherical_distance
    #[test]
    fn distance_zero_for_identical() {
        let p = lat_lon_to_unit(0.3, 0.6);
        assert!(spherical_distance(p, p) < 1e-12);
    }

    #[test]
    fn distance_pi_for_antipodes() {
        let x = DVec3::new(1.0, 0.0, 0.0);
        let y = DVec3::new(0.0, 1.0, 0.0);
        let z = DVec3::new(0.0, 0.0, 1.0);
        assert!((spherical_distance(x, -x) - PI).abs() < 1e-12);
        assert!((spherical_distance(y, -y) - PI).abs() < 1e-12);
        assert!((spherical_distance(z, -z) - PI).abs() < 1e-12);
    }

    #[test]
    fn distance_half_pi_for_orthogonal() {
        let x = DVec3::new(1.0, 0.0, 0.0);
        let y = DVec3::new(0.0, 1.0, 0.0);
        let z = DVec3::new(0.0, 0.0, 1.0);
        assert!((spherical_distance(x, y) - FRAC_PI_2).abs() < 1e-12);
        assert!((spherical_distance(x, z) - FRAC_PI_2).abs() < 1e-12);
        assert!((spherical_distance(y, z) - FRAC_PI_2).abs() < 1e-12);
    }

    #[test]
    fn distance_symmetric() {
        let p = lat_lon_to_unit(0.3, 0.6);
        let q = lat_lon_to_unit(-0.5, 1.2);
        assert!((spherical_distance(p, q) - spherical_distance(q, p)).abs() < 1e-12);
    }

    #[test]
    fn distance_matches_constructed_angles() {
        let a = DVec3::new(1.0, 0.0, 0.0);
        for theta in [0.1, FRAC_PI_4, FRAC_PI_2, 1.5, PI - 0.1] {
            let b = DVec3::new(theta.cos(), theta.sin(), 0.0);
            assert!((spherical_distance(a, b) - theta).abs() < 1e-12, "theta={theta}");
        }
    }

    #[test]
    fn distance_precise_for_tiny_separation() {
        let theta = 1e-9_f64;
        let a = DVec3::new(1.0, 0.0, 0.0);
        let b = DVec3::new(theta.cos(), theta.sin(), 0.0);
        let d = spherical_distance(a, b);
        assert!((d - theta).abs() < 1e-15, "got {d}, expected {theta}");
    }

    #[test]
    fn distance_precise_near_pi() {
        let theta = PI - 1e-9;
        let a = DVec3::new(1.0, 0.0, 0.0);
        let b = DVec3::new(theta.cos(), theta.sin(), 0.0);
        let d = spherical_distance(a, b);
        assert!((d - theta).abs() < 1e-12, "got {d}, expected {theta}");
    }

    //antipodes
    #[test]
    fn antipodal_detects_exact_antipodes() {
        let x = DVec3::new(1.0, 0.0, 0.0);
        let y = DVec3::new(0.0, 1.0, 0.0);
        let z = DVec3::new(0.0, 0.0, 1.0);
        assert!(antipodal(x, -x, 1e-9));
        assert!(antipodal(y, -y, 1e-9));
        assert!(antipodal(z, -z, 1e-9));
    }

    #[test]
    fn antipodal_rejects_non_antipodal_pairs() {
        let x = DVec3::new(1.0, 0.0, 0.0);
        let y = DVec3::new(0.0, 1.0, 0.0);
        let z = DVec3::new(0.0, 0.0, 1.0);
        assert!(!antipodal(x, y, 1e-9));
        assert!(!antipodal(x, x, 1e-9));
        assert!(!antipodal(x, z, 1e-9));
    }

    #[test]
    fn antipodal_eps_threshold_in_dot_space() {
        //a known dot of -0.5
        let a = DVec3::new(1.0, 0.0, 0.0);
        let b = DVec3::new(-0.5, 0.75_f64.sqrt(), 0.0);
        assert!((a.dot(b) - (-0.5)).abs() < 1e-12);
        assert!(antipodal(a, b, 0.6));
        assert!(!antipodal(a, b, 0.4));
    }

    #[test]
    fn antipodal_near_antipode_threshold() {
        //a tiny angle theta shy of the true antipode of +X
        let theta = 1e-6_f64;
        let alpha = PI - theta;
        let a = DVec3::new(1.0, 0.0, 0.0);
        let b = DVec3::new(alpha.cos(), alpha.sin(), 0.0);
        let dot_plus_one = 1.0 + a.dot(b); //≈ θ²/2
        assert!(antipodal(a, b, dot_plus_one * 1.5));
        assert!(!antipodal(a, b, dot_plus_one * 0.5));
    }

    //slerp tests
    #[test]
    fn slerp_hits_endpoints_and_stays_on_arc() {
        let a = lat_lon_to_unit(0.2, -0.8);
        let b = lat_lon_to_unit(-0.5, 1.1);
        assert!((slerp(a, b, 0.0) - a).length() < 1e-12);
        assert!((slerp(a, b, 1.0) - b).length() < 1e-12);
        let l = spherical_distance(a, b);
        for i in 1..8 {
            let t = i as f64 / 8.0;
            let p = slerp(a, b, t);
            assert!((p.length() - 1.0).abs() < 1e-12, "slerp output must stay on the unit sphere");
            assert!((spherical_distance(a, p) - t * l).abs() < 1e-12, "t must be proportional to arc length");
            assert!(point_on_arc(p, a, b, 1e-9));
        }
    }
    #[test]
    fn slerp_near_coincident_endpoints_degrades_gracefully() {
        let a = lat_lon_to_unit(0.3, 0.4);
        let b = lat_lon_to_unit(0.3, 0.4 + 1e-12);
        let p = slerp(a, b, 0.5);
        assert!((p.length() - 1.0).abs() < 1e-12);
        assert!(spherical_distance(p, a) < 1e-11);
    }

    //arc_arc_intersect
    #[test]
    fn perpendicular_arcs_cross_at_expected_point() {
        //a small equatorial arc centered on (lat=0, lon=0)
        let a0 = lat_lon_to_unit(0.0, -0.3);
        let a1 = lat_lon_to_unit(0.0, 0.3);
        //a small prime-meridian arc centered on (lat=0, lon=0)
        let b0 = lat_lon_to_unit(-0.3, 0.0);
        let b1 = lat_lon_to_unit(0.3, 0.0);
        let p = arc_arc_intersect(a0, a1, b0, b1).expect("perpendicular arcs must cross");
        let expected = DVec3::new(1.0, 0.0, 0.0);
        assert!((p - expected).length() < 1e-12, "expected {expected:?}, got {p:?}");
    }

    #[test]
    fn perpendicular_arcs_pick_correct_antipodal_candidate() {
        //the great circles also cross at (-1,0,0), but neither arc spans that side
        let a0 = lat_lon_to_unit(0.0, -0.3);
        let a1 = lat_lon_to_unit(0.0, 0.3);
        let b0 = lat_lon_to_unit(-0.3, 0.0);
        let b1 = lat_lon_to_unit(0.3, 0.0);
        let p = arc_arc_intersect(a0, a1, b0, b1).unwrap();
        assert!(p.x > 0.0, "expected +X-side candidate, got {p:?}");
    }

    #[test]
    fn arcs_sharing_endpoint_return_that_endpoint() {
        //both arcs start at (1,0,0): a goes to +Y, b goes to north pole
        let shared = DVec3::new(1.0, 0.0, 0.0);
        let a1 = DVec3::new(0.0, 0.0, -1.0); //east on equator
        let b1 = DVec3::new(0.0, 1.0, 0.0); //north pole
        let p = arc_arc_intersect(shared, a1, shared, b1).expect("shared endpoint must register as intersection");
        assert!((p - shared).length() < 1e-12, "expected {shared:?}, got {p:?}");
    }

    #[test]
    fn antipodal_endpoints_in_first_arc_return_none() {
        let a0 = DVec3::new(1.0, 0.0, 0.0);
        let a1 = DVec3::new(-1.0, 0.0, 0.0);
        let b0 = lat_lon_to_unit(-0.3, 0.0);
        let b1 = lat_lon_to_unit(0.3, 0.0);
        assert!(arc_arc_intersect(a0, a1, b0, b1).is_none());
    }

    #[test]
    fn antipodal_endpoints_in_second_arc_return_none() {
        let a0 = lat_lon_to_unit(0.0, -0.3);
        let a1 = lat_lon_to_unit(0.0, 0.3);
        let b0 = DVec3::new(0.0, 1.0, 0.0);
        let b1 = DVec3::new(0.0, -1.0, 0.0);
        assert!(arc_arc_intersect(a0, a1, b0, b1).is_none());
    }

    #[test]
    fn coincident_great_circles_return_none() {
        //two non-overlapping equatorial arcs on the same great circle
        let a0 = lat_lon_to_unit(0.0, 0.1);
        let a1 = lat_lon_to_unit(0.0, 0.2);
        let b0 = lat_lon_to_unit(0.0, 1.0);
        let b1 = lat_lon_to_unit(0.0, 1.1);
        assert!(arc_arc_intersect(a0, a1, b0, b1).is_none());
    }

    #[test]
    fn great_circles_cross_outside_arc_span_returns_none() {
        //arc a is a tiny equatorial segment near lon=0; arc b is a tiny meridional segment at lon=1.0.
        //their great circles meet at (lat=0, lon=1.0), which is outside a's span.
        let a0 = lat_lon_to_unit(0.0, 0.1);
        let a1 = lat_lon_to_unit(0.0, 0.2);
        let b0 = lat_lon_to_unit(0.0, 1.0);
        let b1 = lat_lon_to_unit(0.5, 1.0);
        assert!(arc_arc_intersect(a0, a1, b0, b1).is_none());
    }

    #[test]
    fn arcs_in_different_hemispheres_return_none() {
        //two arcs whose great circles cross only at points neither arc spans
        let a0 = lat_lon_to_unit(0.5, 0.0);
        let a1 = lat_lon_to_unit(0.5, 0.5);
        let b0 = lat_lon_to_unit(-0.5, 2.0);
        let b1 = lat_lon_to_unit(-0.5, 2.5);
        assert!(arc_arc_intersect(a0, a1, b0, b1).is_none());
    }

    //point_on_arc
    #[test]
    fn point_on_arc_midpoint_inside() {
        let a0 = lat_lon_to_unit(0.0, -0.3);
        let a1 = lat_lon_to_unit(0.0, 0.3);
        let mid = lat_lon_to_unit(0.0, 0.0);
        assert!(point_on_arc(mid, a0, a1, 1e-9));
    }

    #[test]
    fn point_on_arc_endpoints_on_arc() {
        let a0 = lat_lon_to_unit(0.1, 0.2);
        let a1 = lat_lon_to_unit(-0.4, 0.5);
        assert!(point_on_arc(a0, a0, a1, 1e-9));
        assert!(point_on_arc(a1, a0, a1, 1e-9));
    }

    #[test]
    fn point_on_arc_perpendicular_offset_inside_eps() {
        //a small equatorial arc; p is just north of (1,0,0)
        let a0 = lat_lon_to_unit(0.0, -0.3);
        let a1 = lat_lon_to_unit(0.0, 0.3);
        let p = lat_lon_to_unit(1e-4, 0.0);
        assert!(point_on_arc(p, a0, a1, 1e-3));
        assert!(!point_on_arc(p, a0, a1, 1e-5));
    }

    #[test]
    fn point_on_arc_past_endpoint_within_eps_of_endpoint() {
        let a0 = lat_lon_to_unit(0.0, 0.0);
        let a1 = lat_lon_to_unit(0.0, 0.3);
        //p is slightly past a0 along the great circle (lon = -1e-4)
        let p = lat_lon_to_unit(0.0, -1e-4);
        assert!(point_on_arc(p, a0, a1, 1e-3));
        assert!(!point_on_arc(p, a0, a1, 1e-5));
    }

    #[test]
    fn point_on_arc_rejects_complement_of_long_arc() {
        let a0 = lat_lon_to_unit(0.0, 0.0);
        let a1 = lat_lon_to_unit(0.0, 2.6); //equatorial arc of length 2.6 rad
        let p = lat_lon_to_unit(0.01, -1.5); //just off the equator on the far side, well outside the short arc
        assert!(!point_on_arc(p, a0, a1, 0.2));
        //the nearest point of the short arc to p is the closer endpoint a0
        let got = nearest_point_on_arc(p, a0, a1);
        assert!((got - a0).length() < 1e-9, "expected clamp to endpoint {a0:?}, got {got:?}");
        //points near the short arc itself are still accepted
        let q = lat_lon_to_unit(0.01, 1.3);
        assert!(point_on_arc(q, a0, a1, 0.02));
    }

    #[test]
    fn nearest_point_on_arc_projects_interior_point() {
        //a small equatorial arc; a point just north of its midpoint projects back to the midpoint
        let a0 = lat_lon_to_unit(0.0, -0.3);
        let a1 = lat_lon_to_unit(0.0, 0.3);
        let p = lat_lon_to_unit(0.05, 0.0);
        let got = nearest_point_on_arc(p, a0, a1);
        let mid = lat_lon_to_unit(0.0, 0.0);
        assert!((got - mid).length() < 1e-9, "expected midpoint {mid:?}, got {got:?}");
        assert!((got.length() - 1.0).abs() < 1e-12, "result must be a unit vector");
    }

    #[test]
    fn nearest_point_on_arc_clamps_past_endpoint() {
        //a point beyond a1 along the great circle clamps to a1
        let a0 = lat_lon_to_unit(0.0, 0.0);
        let a1 = lat_lon_to_unit(0.0, 0.3);
        let p = lat_lon_to_unit(0.0, 0.5);
        let got = nearest_point_on_arc(p, a0, a1);
        assert!((got - a1).length() < 1e-9, "expected endpoint {a1:?}, got {got:?}");
    }

    #[test]
    fn point_on_arc_far_off_arc_is_false() {
        let a0 = lat_lon_to_unit(0.0, -0.3);
        let a1 = lat_lon_to_unit(0.0, 0.3);
        let p = lat_lon_to_unit(1.0, 0.0); //~57 deg north of the arc
        assert!(!point_on_arc(p, a0, a1, 0.01));
    }

    #[test]
    fn point_on_arc_pole_of_great_circle_is_far() {
        //arc on the equator; its pole is the north pole at distance PI/2
        let a0 = lat_lon_to_unit(0.0, -0.3);
        let a1 = lat_lon_to_unit(0.0, 0.3);
        let pole = DVec3::new(0.0, 1.0, 0.0);
        assert!(!point_on_arc(pole, a0, a1, 0.1));
        assert!(point_on_arc(pole, a0, a1, FRAC_PI_2 + 0.01)); //eps wider than PI/2
    }

    //arc_lat_extremes
    #[test]
    fn arc_lat_extremes_bows_toward_the_pole() {
        //two points at the same northern latitude: the shorter arc bows north, so its max latitude exceeds theirs while the min stays at the endpoints
        let lat0 = 55.0_f64.to_radians();
        let a = lat_lon_to_unit(lat0, (-25.0_f64).to_radians());
        let b = lat_lon_to_unit(lat0, 25.0_f64.to_radians());
        let (lo, hi) = arc_lat_extremes(a, b);
        assert!((lo - lat0).abs() < 1e-12, "min latitude sits at the endpoints");
        assert!(hi > lat0 + 1e-3, "max latitude bows poleward, above the endpoints");
        //the peak sits at the arc midpoint; verify against a direct sample there
        let mid = slerp(a, b, 0.5);
        assert!((hi - mid.y.asin()).abs() < 1e-9);
    }

    #[test]
    fn arc_lat_extremes_southern_arc_bows_south() {
        let lat0 = (-40.0_f64).to_radians();
        let a = lat_lon_to_unit(lat0, (-30.0_f64).to_radians());
        let b = lat_lon_to_unit(lat0, 30.0_f64.to_radians());
        let (lo, hi) = arc_lat_extremes(a, b);
        assert!((hi - lat0).abs() < 1e-12, "max latitude sits at the endpoints");
        assert!(lo < lat0 - 1e-3, "min latitude bows poleward (south), below the endpoints");
    }

    #[test]
    fn arc_lat_extremes_meridian_is_monotonic() {
        //a meridian arc (constant longitude) is monotonic in latitude: the extremes are exactly the endpoints
        let a = lat_lon_to_unit(0.2, 1.0);
        let b = lat_lon_to_unit(0.8, 1.0);
        let (lo, hi) = arc_lat_extremes(a, b);
        assert!((lo - 0.2).abs() < 1e-9 && (hi - 0.8).abs() < 1e-9);
    }

    //arc_densify
    #[test]
    fn arc_densify_short_arc_returns_endpoints_only() {
        let a0 = lat_lon_to_unit(0.0, 0.0);
        let a1 = lat_lon_to_unit(0.0, 0.01);
        let polyline = arc_densify(a0, a1, 1e-3);
        assert_eq!(polyline.len(), 2);
        assert!((polyline[0] - a0).length() < 1e-15);
        assert!((polyline[1] - a1).length() < 1e-15);
    }

    #[test]
    fn arc_densify_long_arc_subdivides() {
        let a0 = DVec3::new(1.0, 0.0, 0.0);
        let a1 = DVec3::new(0.0, 1.0, 0.0); //PI/2 arc
        let polyline = arc_densify(a0, a1, 1e-3);
        assert!(polyline.len() > 2, "expected subdivision, got {} points", polyline.len());
    }

    #[test]
    fn arc_densify_endpoints_preserved() {
        let a0 = lat_lon_to_unit(0.2, -1.0);
        let a1 = lat_lon_to_unit(-0.5, 1.5);
        let polyline = arc_densify(a0, a1, 1e-3);
        assert!((polyline[0] - a0).length() < 1e-15);
        assert!((polyline[polyline.len() - 1] - a1).length() < 1e-15);
    }

    #[test]
    fn arc_densify_each_segment_within_max_dev() {
        let a0 = DVec3::new(1.0, 0.0, 0.0);
        let a1 = DVec3::new(0.0, 1.0, 0.0);
        let max_dev = 1e-3;
        let polyline = arc_densify(a0, a1, max_dev);
        for w in polyline.windows(2) {
            let d = spherical_distance(w[0], w[1]);
            let sagitta = 1.0 - (d * 0.5).cos();
            assert!(sagitta <= max_dev, "segment sagitta {sagitta} exceeds {max_dev}");
        }
    }

    #[test]
    fn arc_densify_all_vertices_on_great_circle() {
        let a0 = lat_lon_to_unit(0.2, -1.0);
        let a1 = lat_lon_to_unit(-0.5, 1.5);
        let n_hat = a0.cross(a1).normalize();
        let polyline = arc_densify(a0, a1, 1e-3);
        for (idx, &p) in polyline.iter().enumerate() {
            assert!((p.length() - 1.0).abs() < 1e-12, "vertex {idx} not unit: {p:?}");
            assert!(p.dot(n_hat).abs() < 1e-12, "vertex {idx} off great circle: {p:?}");
        }
    }

    #[test]
    fn arc_densify_tighter_tolerance_yields_more_vertices() {
        let a0 = DVec3::new(1.0, 0.0, 0.0);
        let a1 = DVec3::new(0.0, 1.0, 0.0);
        let loose = arc_densify(a0, a1, 1e-2).len();
        let tight = arc_densify(a0, a1, 1e-5).len();
        assert!(tight > loose, "tighter tolerance should add vertices: loose={loose} tight={tight}");
    }

    #[test]
    fn arc_densify_unreachable_tolerance_stops_at_depth_cap() {
        let a0 = DVec3::new(1.0, 0.0, 0.0);
        let a1 = DVec3::new(0.0, 1.0, 0.0);
        let polyline = arc_densify(a0, a1, f64::MIN_POSITIVE);
        assert_eq!(polyline.len(), (1 << ARC_DENSIFY_MAX_DEPTH) + 1);
    }

    //point_in_spherical_polygon (pip)

    //helper: build a small CCW ring around (1,0,0), its interior a small island face at +X
    fn small_ring_ccw_at_plus_x() -> Vec<DVec3> {
        //N, W, S, E corners of a diamond; going N->W->S->E
        vec![
            lat_lon_to_unit(0.1, 0.0),  //N
            lat_lon_to_unit(0.0, -0.1), //W
            lat_lon_to_unit(-0.1, 0.0), //S
            lat_lon_to_unit(0.0, 0.1),  //E
        ]
    }
    //the same boundary edges traversed in reverse: a big face whose interior contains everything except the small ring
    fn small_ring_cw_at_plus_x() -> Vec<DVec3> {
        let mut v = small_ring_ccw_at_plus_x();
        v.reverse();
        v
    }

    #[test]
    fn pip_center_inside_small_ccw_ring() {
        let boundary = small_ring_ccw_at_plus_x();
        let center = DVec3::new(1.0, 0.0, 0.0);
        assert!(point_in_spherical_polygon(center, &boundary));
    }

    #[test]
    fn pip_far_points_outside_small_ccw_ring() {
        let boundary = small_ring_ccw_at_plus_x();
        let antipode = DVec3::new(-1.0, 0.0, 0.0);
        assert!(!point_in_spherical_polygon(antipode, &boundary));
        let north_pole = DVec3::new(0.0, 1.0, 0.0);
        assert!(!point_in_spherical_polygon(north_pole, &boundary));
        let south_pole = DVec3::new(0.0, -1.0, 0.0);
        assert!(!point_in_spherical_polygon(south_pole, &boundary));
    }

    #[test]
    fn pip_just_inside_boundary_is_inside() {
        let boundary = small_ring_ccw_at_plus_x();
        //pick an edge midpoint and step slightly to its left
        let a = boundary[0];
        let b = boundary[1];
        let mid = (a + b).normalize();
        let left = a.cross(b).normalize();
        let p = (mid * 1e-4_f64.cos() + left * 1e-4_f64.sin()).normalize();
        assert!(point_in_spherical_polygon(p, &boundary));
    }

    #[test]
    fn pip_just_outside_boundary_is_outside() {
        let boundary = small_ring_ccw_at_plus_x();
        let a = boundary[1];
        let b = boundary[2];
        let mid = (a + b).normalize();
        let left = a.cross(b).normalize();
        //step slightly to the RIGHT (= exterior side)
        let p = (mid * 1e-4_f64.cos() - left * 1e-4_f64.sin()).normalize();
        assert!(!point_in_spherical_polygon(p, &boundary));
    }

    //the big ocean/small island case: a boundary near the equator wraps a tiny "island" outside its interior, leaving the rest of the sphere (including both poles) inside
    #[test]
    fn pip_polygon_covering_most_of_sphere_includes_pole() {
        let boundary = small_ring_cw_at_plus_x();
        let north_pole = DVec3::new(0.0, 1.0, 0.0);
        let south_pole = DVec3::new(0.0, -1.0, 0.0);
        let antipode = DVec3::new(-1.0, 0.0, 0.0);
        assert!(
            point_in_spherical_polygon(north_pole, &boundary),
            "north pole should be inside the big-ocean polygon"
        );
        assert!(
            point_in_spherical_polygon(south_pole, &boundary),
            "south pole should be inside the big-ocean polygon"
        );
        assert!(
            point_in_spherical_polygon(antipode, &boundary),
            "antipode of +X should be inside the big-ocean polygon"
        );
        //the small island at +X is the EXTERIOR of this polygon
        let island = DVec3::new(1.0, 0.0, 0.0);
        assert!(
            !point_in_spherical_polygon(island, &boundary),
            "the small island should be outside the big-ocean polygon"
        );
    }

    #[test]
    fn pip_orientation_reversed_swaps_inside_outside() {
        //the same edges traversed two ways must agree exactly on which side each test point is on
        let ccw = small_ring_ccw_at_plus_x();
        let cw = small_ring_cw_at_plus_x();
        for &p in &[
            DVec3::new(1.0, 0.0, 0.0),
            DVec3::new(-1.0, 0.0, 0.0),
            DVec3::new(0.0, 1.0, 0.0),
            DVec3::new(0.0, -1.0, 0.0),
            lat_lon_to_unit(0.5, 0.5),
            lat_lon_to_unit(-0.05, 0.03),
        ] {
            assert_ne!(
                point_in_spherical_polygon(p, &ccw),
                point_in_spherical_polygon(p, &cw),
                "point {p:?} classified consistently for both orientations - one should be inside, the other outside"
            );
        }
    }

    #[test]
    fn pip_handles_non_convex_polygon() {
        //an L-shape near (1,0,0)
        let boundary = vec![
            lat_lon_to_unit(-0.2, -0.2), //SW outer
            lat_lon_to_unit(-0.2, 0.2),  //SE outer
            lat_lon_to_unit(0.05, 0.2),  //east side, half-height (start of notch)
            lat_lon_to_unit(0.05, 0.05), //inner corner of notch
            lat_lon_to_unit(0.2, 0.05),  //top of arm
            lat_lon_to_unit(0.2, -0.2),  //NW outer
        ];
        //inside the foot of the L
        assert!(point_in_spherical_polygon(lat_lon_to_unit(-0.1, 0.0), &boundary));
        //inside the arm of the L
        assert!(point_in_spherical_polygon(lat_lon_to_unit(0.1, -0.1), &boundary));
        //inside the notched-out area - exterior
        assert!(!point_in_spherical_polygon(lat_lon_to_unit(0.15, 0.15), &boundary));
        //far outside
        assert!(!point_in_spherical_polygon(DVec3::new(-1.0, 0.0, 0.0), &boundary));
    }

    #[test]
    fn pip_rejects_degenerate_boundary() {
        assert!(!point_in_spherical_polygon(DVec3::new(1.0, 0.0, 0.0), &[]));
        let one = vec![lat_lon_to_unit(0.0, 0.0)];
        assert!(!point_in_spherical_polygon(DVec3::new(1.0, 0.0, 0.0), &one));
        let two = vec![lat_lon_to_unit(0.0, 0.0), lat_lon_to_unit(0.1, 0.0)];
        assert!(!point_in_spherical_polygon(DVec3::new(1.0, 0.0, 0.0), &two));
    }

    #[test]
    fn pip_invariant_under_ring_rotation() {
        //the classification of a point must not depend on which vertex the ring starts at: full and incremental face detection walk cycles from different starting half-edges, yet must agree on the same configuration
        let l_shape = vec![
            lat_lon_to_unit(-0.2, -0.2),
            lat_lon_to_unit(-0.2, 0.2),
            lat_lon_to_unit(0.05, 0.2),
            lat_lon_to_unit(0.05, 0.05),
            lat_lon_to_unit(0.2, 0.05),
            lat_lon_to_unit(0.2, -0.2),
        ];
        //a many-vertex near-circular ring around +X
        let circle: Vec<DVec3> = (0..32)
            .map(|k| {
                let t = k as f64 * std::f64::consts::TAU / 32.0;
                lat_lon_to_unit(0.15 * t.cos(), 0.15 * t.sin())
            })
            .collect();
        let test_points = [
            DVec3::new(1.0, 0.0, 0.0),
            DVec3::new(-1.0, 0.0, 0.0),
            DVec3::new(0.0, 1.0, 0.0),
            DVec3::new(0.0, -1.0, 0.0),
            lat_lon_to_unit(0.1, -0.1),
            lat_lon_to_unit(0.15, 0.15),
            lat_lon_to_unit(-0.1, 0.0),
            lat_lon_to_unit(0.0, 0.05),
        ];
        for ring in [small_ring_ccw_at_plus_x(), small_ring_cw_at_plus_x(), l_shape, circle] {
            for &p in &test_points {
                let expected = point_in_spherical_polygon(p, &ring);
                for k in 1..ring.len() {
                    let rotated: Vec<DVec3> = (0..ring.len()).map(|i| ring[(i + k) % ring.len()]).collect();
                    assert_eq!(
                        point_in_spherical_polygon(p, &rotated),
                        expected,
                        "classification of {p:?} changed when the ring start was rotated by {k}"
                    );
                }
            }
        }
    }

    #[test]
    fn pip_inside_point_near_antipode_of_reference() {
        //the "big ocean" face: a small CW ring near +X whose interior is the rest of the sphere. every exterior reference sits near +X, so interior points near -X are near-antipodal to it
        let boundary = small_ring_cw_at_plus_x();
        for &p in &[
            DVec3::new(-1.0, 0.0, 0.0),
            lat_lon_to_unit(0.0, PI - 1e-6),
            lat_lon_to_unit(1e-5, PI),
            lat_lon_to_unit(-1e-5, -PI + 1e-6),
        ] {
            assert!(point_in_spherical_polygon(p, &boundary), "{p:?} should be inside the big-ocean polygon");
        }
    }

    //a boundary cycle may run out along a dangling spur and back (the spur edge appears in both directions)
    //such a ring must classify points exactly like the same ring without the spur: the spur encloses no area
    #[test]
    fn pip_ring_with_filament_spur_matches_plain_ring() {
        let plain = small_ring_ccw_at_plus_x();
        //insert a spur out to a far point and back, attached at the first vertex
        let spur_tip = lat_lon_to_unit(0.0, 1.2); //well outside the small ring, ~90 deg away from much of the sphere
        let mut spurred = vec![plain[0], spur_tip, plain[0]];
        spurred.extend_from_slice(&plain[1..]);
        for &p in &[
            DVec3::new(1.0, 0.0, 0.0),
            DVec3::new(-1.0, 0.0, 0.0),
            DVec3::new(0.0, 1.0, 0.0),
            DVec3::new(0.0, -1.0, 0.0),
            lat_lon_to_unit(0.0, 1.2),  //the spur tip's neighborhood
            lat_lon_to_unit(0.0, 1.57), //~90 deg east, in the old failure band
            lat_lon_to_unit(0.5, 0.5),
            lat_lon_to_unit(-0.05, 0.03),
        ] {
            assert_eq!(
                point_in_spherical_polygon(p, &spurred),
                point_in_spherical_polygon(p, &plain),
                "spur changed the classification of {p:?}"
            );
        }
    }

    //azimuth_at_vertex
    #[test]
    fn azimuth_north_is_zero() {
        let v = DVec3::new(1.0, 0.0, 0.0);
        let n = lat_lon_to_unit(0.01, 0.0);
        assert!(azimuth_at_vertex(v, n).abs() < 1e-12);
    }

    #[test]
    fn azimuth_east_is_half_pi() {
        let v = DVec3::new(1.0, 0.0, 0.0);
        let e = lat_lon_to_unit(0.0, 0.01);
        assert!((azimuth_at_vertex(v, e) - FRAC_PI_2).abs() < 1e-12);
    }

    #[test]
    fn azimuth_south_is_pi() {
        let v = DVec3::new(1.0, 0.0, 0.0);
        let s = lat_lon_to_unit(-0.01, 0.0);
        assert!((azimuth_at_vertex(v, s) - PI).abs() < 1e-12);
    }

    #[test]
    fn azimuth_west_is_neg_half_pi() {
        let v = DVec3::new(1.0, 0.0, 0.0);
        let w = lat_lon_to_unit(0.0, -0.01);
        assert!((azimuth_at_vertex(v, w) + FRAC_PI_2).abs() < 1e-12);
    }

    //helper: return point at angular distance delta from v along the geodesic with bearing (clockwise from north)
    fn neighbor_along_bearing(v: DVec3, bearing: f64, delta: f64) -> DVec3 {
        let north_axis = DVec3::new(0.0, 1.0, 0.0);
        let east_unit = north_axis.cross(v).normalize();
        let north_unit = (north_axis - v.y * v).normalize();
        let tangent = north_unit * bearing.cos() + east_unit * bearing.sin();
        v * delta.cos() + tangent * delta.sin()
    }

    #[test]
    fn azimuth_regular_polygon_matches_constructed_bearings() {
        //six neighbors placed exactly along geodesics with bearings 0, PI/3, ..., 5*PI/3 from (1,0,0)
        //azimuth_at_vertex should recover each bearing in range (-PI, PI]
        let v = DVec3::new(1.0, 0.0, 0.0);
        let delta = 0.01_f64;
        let mut neighbors: Vec<(f64, DVec3)> = (0..6)
            .map(|k| {
                let b = k as f64 * std::f64::consts::TAU / 6.0;
                (b, neighbor_along_bearing(v, b, delta))
            })
            .collect();
        for &(expected, n) in &neighbors {
            let measured = azimuth_at_vertex(v, n);
            let wrapped = if expected > PI { expected - std::f64::consts::TAU } else { expected };
            assert!(
                (wrapped - measured).abs() < 1e-12,
                "bearing {expected}: expected {wrapped}, got {measured}"
            );
        }
        //sorting by measured azimuth must preserve the cyclic order around v
        neighbors.sort_by(|a, b| azimuth_at_vertex(v, a.1).partial_cmp(&azimuth_at_vertex(v, b.1)).unwrap());
        for w in neighbors.windows(2) {
            let mut d = w[1].0 - w[0].0;
            while d < 0.0 {
                d += std::f64::consts::TAU;
            }
            while d >= std::f64::consts::TAU {
                d -= std::f64::consts::TAU;
            }
            assert!(
                (d - std::f64::consts::TAU / 6.0).abs() < 1e-12,
                "neighbors not in cyclic order after sorting by azimuth"
            );
        }
    }

    #[test]
    fn azimuth_consistent_at_arbitrary_vertex() {
        //at a non-pole vertex, the same bearing-based construction should round-trip exactly
        let v = lat_lon_to_unit(0.4, -1.2);
        for bearing in [0.0, FRAC_PI_4, FRAC_PI_2, 1.3, PI - 0.01, -FRAC_PI_2, -2.5] {
            let n = neighbor_along_bearing(v, bearing, 0.01);
            assert!((azimuth_at_vertex(v, n) - bearing).abs() < 1e-12, "bearing {bearing}");
        }
    }

    #[test]
    fn arc_densify_vertices_ordered_along_arc() {
        let a0 = DVec3::new(1.0, 0.0, 0.0);
        let a1 = DVec3::new(0.0, 1.0, 0.0);
        let polyline = arc_densify(a0, a1, 1e-3);
        //progress from a0 to a1: dot(v, a0) should decrease monotonically as we walk from a0 toward a1
        for w in polyline.windows(2) {
            assert!(w[0].dot(a0) > w[1].dot(a0), "out-of-order vertices: {:?} then {:?}", w[0], w[1]);
        }
    }

    #[test]
    fn point_on_arc_with_coincident_endpoints_is_a_distance_test() {
        let a = lat_lon_to_unit(0.2, 0.3);
        assert!(point_on_arc(lat_lon_to_unit(0.2, 0.3005), a, a, 1e-3));
        assert!(!point_on_arc(lat_lon_to_unit(0.2, 0.31), a, a, 1e-3));
    }

    //a repeated point and a jump to the opposite one: the arcs skip both pairs, the cleaned polyline drops both points
    #[test]
    fn polylines_skip_pairs_with_no_arc() {
        let (a, b, c) = (lat_lon_to_unit(0.0, 0.0), lat_lon_to_unit(0.0, 0.3), lat_lon_to_unit(0.3, 0.3));
        let points = [a, a, b, -b, c];
        assert_eq!(polyline_arcs(&points).collect::<Vec<_>>(), [[a, b], [-b, c]]);
        assert_eq!(polyline_cleaned(&points), [a, b, c]);
        assert_eq!(polyline_arcs(&[a]).count(), 0);
    }

    #[cfg(debug_assertions)]
    #[test]
    #[should_panic(expected = "not a unit vector")]
    fn spherical_distance_asserts_unit_inputs() {
        spherical_distance(DVec3::new(2.0, 0.0, 0.0), DVec3::Y);
    }

    #[cfg(debug_assertions)]
    #[test]
    #[should_panic(expected = "coincident or antipodal")]
    fn nearest_point_on_arc_asserts_a_well_defined_arc() {
        let a = lat_lon_to_unit(0.2, 0.3);
        nearest_point_on_arc(DVec3::X, a, a);
    }

    #[cfg(debug_assertions)]
    #[test]
    #[should_panic(expected = "antipodal")]
    fn point_on_arc_asserts_non_antipodal_endpoints() {
        point_on_arc(DVec3::Y, DVec3::X, -DVec3::X, 1e-3);
    }

    #[cfg(debug_assertions)]
    #[test]
    #[should_panic(expected = "coincident or antipodal")]
    fn pip_asserts_well_defined_boundary_edges() {
        let ring = [
            lat_lon_to_unit(0.0, 0.0),
            lat_lon_to_unit(0.0, 0.0),
            lat_lon_to_unit(0.1, 0.0),
            lat_lon_to_unit(0.0, 0.1),
        ];
        point_in_spherical_polygon(DVec3::X, &ring);
    }

    //exp_map keeps distance and direction from its center, east and north on the plane's axes, and log_map undoes it, also across a pole
    #[test]
    fn the_tangent_plane_maps_round_trip() {
        use glam::DVec2;
        for c in [lat_lon_to_unit(0.3, -1.2), lat_lon_to_unit(-1.4, 2.9), DVec3::Y] {
            let east = local_east(c);
            let north = c.cross(east);
            for uv in [DVec2::new(0.1, 0.0), DVec2::new(0.0, 0.2), DVec2::new(-0.7, 0.4), DVec2::new(1.9, -1.1)] {
                let p = exp_map(c, east, uv);
                assert!(is_unit(p));
                assert!((spherical_distance(c, p) - uv.length()).abs() < 1e-12, "{c:?} {uv:?}");
                assert!((log_map(c, east, p) - uv).length() < 1e-9, "{c:?} {uv:?}: {:?}", log_map(c, east, p));
            }
            let step = |t: DVec3, uv: DVec2| ((exp_map(c, east, uv) - c).normalize() - t).length();
            assert!(step(east, DVec2::new(1e-4, 0.0)) < 1e-3 && step(north, DVec2::new(0.0, 1e-4)) < 1e-3);
        }
        assert_eq!(exp_map(DVec3::X, DVec3::NEG_Z, DVec2::ZERO), DVec3::X);
        assert!((log_map(DVec3::X, DVec3::NEG_Z, DVec3::NEG_X) - DVec2::new(PI, 0.0)).length() < 1e-12);
        assert!(
            (lat_lon_to_unit(0.0, FRAC_PI_4).cross(local_east(lat_lon_to_unit(0.0, FRAC_PI_4)))).y > 0.99,
            "north is c × east"
        );
    }
}
