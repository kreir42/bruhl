use super::{AreaAnchor, AreaId, Map};
use crate::sphere::primitives::{slerp, spherical_distance};
use glam::{DVec2, DVec3};
use std::f64::consts::PI;

pub const CURVE_SAMPLES: usize = 33; //the clearance profile's samples along a label curve, evenly spaced from end to end
const DIRECTIONS: usize = 12; //candidate axes tried through the anchor, evenly spread over a half turn
const MAX_REACH: f64 = 1.25; //radians; a shape reaching farther from its anchor than this takes no curve, as the plane it is traced in strays too far from the sphere
const PIECES_PER_REACH: f64 = 48.0; //the outline's arcs are cut into pieces no longer than this fraction of the reach
const MAX_PIECES: usize = 64; //per edge
const MAX_STATIONS: usize = 64; //cross-sections marched each way along an axis
const MAX_GRID: usize = 64; //cells along each side of the grid an outline's segments are bucketed in
const NECK: f64 = 0.2; //the march stops where the shape narrows below this fraction of the anchor's clearance, so a curve does not wander through a thin neck into another lobe
const WIDE: f64 = 2.0; //and where a cross-section is wider than this many times the anchor's clearance, which no section across the shape can be: it runs along the shape, which has turned away from the axis
const MAX_SLOPE: f64 = 1.0; //and where the shape's middle runs steeper than this to the axis
const MAX_BEND: f64 = 1.2; //radians the curve may turn over its whole length
const OVERSHOOT: f64 = 1.15; //the profile runs this much past the marched span, so the fit sees where the shape ends
const HORIZONTAL_BIAS: f64 = 0.2; //a steep curve must fit text this much larger than a level one to be chosen, as level text reads easier
const NOMINAL_BOX: DVec2 = DVec2::new(5.0, 1.2); //the text box, em, candidate axes are compared by
const NOMINAL_GAPS: usize = 7;
const BAND: f64 = 0.9; //the share of the clearance on each side of the curve the text may fill
pub(crate) const BASE_TRACKING: f64 = 0.1; //em of extra letter spacing every curved label gets
pub(crate) const MAX_TRACKING: f64 = 1.5; //em; a short name in a long shape spreads its letters no farther apart than this, and centres instead

//a curve to write an area's or a group's name along: an arc of constant geodesic curvature (a small circle, or a great circle when the curvature is 0) through the shape along its long axis, bent to follow it. clearance profiles how far the shape's boundary is from the curve: one sample every 2 × half_length / (CURVE_SAMPLES - 1) radians of arc from -half_length to half_length, negative where the curve has left the shape
#[derive(Clone, Debug, PartialEq)]
pub struct LabelCurve {
    pub centre: DVec3,
    pub tangent: DVec3,                  //unit, at the centre
    pub curvature: f64,                  //geodesic curvature, per radian; positive bends to the left of the tangent
    pub half_length: f64,                //radians
    pub clearance: [f64; CURVE_SAMPLES], //radians
}

//where and how large a line of text sits on a label curve: the point and tangent its middle is at, the radians of surface per em, and the extra letter spacing, em per gap between characters
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct CurveFit {
    pub centre: DVec3,
    pub tangent: DVec3,
    pub em: f64,
    pub tracking: f64,
}

impl LabelCurve {
    //the point s radians of arc along the curve from its centre
    pub fn point(&self, s: f64) -> DVec3 {
        arc_point(self.centre, self.tangent, self.curvature, s)
    }

    //the unit tangent s radians of arc along the curve from its centre
    pub fn tangent_at(&self, s: f64) -> DVec3 {
        arc_tangent(self.centre, self.tangent, self.curvature, s)
    }

    //the arc length, from the centre, of each clearance sample
    pub fn sample_at(&self, i: usize) -> f64 {
        -self.half_length + 2.0 * self.half_length * i as f64 / (CURVE_SAMPLES - 1) as f64
    }

    //the largest text of this box (em: its advance width and line height) with gaps gaps between characters that the curve holds, by fit_profile over its clearance. None when the curve is nowhere inside its shape
    pub(crate) fn fit(&self, size: DVec2, gaps: usize) -> Option<CurveFit> {
        let at: [f64; CURVE_SAMPLES] = std::array::from_fn(|i| self.sample_at(i));
        let stretch = fit_profile(&at, &self.clearance, size, gaps, f64::INFINITY)?;
        let s = stretch.middle();
        Some(CurveFit {
            centre: self.point(s),
            tangent: self.tangent_at(s),
            em: stretch.em,
            tracking: stretch.tracking,
        })
    }
}

//where along a profiled line a text sits: the stretch it fills (from and to, in the profile's distances), its em size (in the same units) and its extra letter spacing, em per gap between characters
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Stretch {
    pub from: f64,
    pub to: f64,
    pub em: f64,
    pub tracking: f64,
}

impl Stretch {
    pub(crate) fn middle(&self) -> f64 {
        (self.from + self.to) * 0.5
    }
}

//the largest text of this box (em: its advance width and line height) with gaps gaps between characters that a line holds, given its room (the clearance on each side, negative off the shape) at ascending distances at along it: over the stretch where the text's height fits BAND of the room on each side and its width (each gap BASE_TRACKING em wide) fits the length, the largest size up to max_em, then the longest stretch near it, then the most central. the text is spaced out to fill that stretch, up to MAX_TRACKING per gap. None when the room is nowhere positive
pub(crate) fn fit_profile(at: &[f64], room: &[f64], size: DVec2, gaps: usize, max_em: f64) -> Option<Stretch> {
    let n = at.len().min(room.len());
    if n == 0 {
        return None;
    }
    let width = size.x + gaps as f64 * BASE_TRACKING;
    let mut stretches = Vec::new();
    for i in 0..n {
        let mut least = f64::INFINITY;
        for j in i..n {
            least = least.min(room[j]);
            if least <= 0.0 {
                break;
            }
            let em = (2.0 * least * BAND / size.y.max(1e-9)).min((at[j] - at[i]) / width.max(1e-9)).min(max_em);
            if em > 0.0 {
                stretches.push((i, j, em));
            }
        }
    }
    let largest = stretches.iter().map(|s| s.2).fold(0.0, f64::max);
    let usable = |&(i, j, em): &(usize, usize, f64)| (at[j] - at[i]).min(em * (size.x + gaps as f64 * MAX_TRACKING));
    let centre = (at[0] + at[n - 1]) * 0.5;
    let off_centre = |&(i, j, _): &(usize, usize, f64)| ((at[i] + at[j]) * 0.5 - centre).abs();
    let (i, j, em) = stretches
        .iter()
        .filter(|s| s.2 >= largest * 0.97)
        .max_by(|a, b| usable(a).total_cmp(&usable(b)).then(off_centre(b).total_cmp(&off_centre(a))))
        .copied()?;
    let tracking = if gaps == 0 {
        0.0
    } else {
        ((usable(&(i, j, em)) / em - size.x) / gaps as f64).clamp(BASE_TRACKING, MAX_TRACKING)
    };
    Some(Stretch {
        from: at[i],
        to: at[j],
        em,
        tracking,
    })
}

pub(crate) fn arc_point(c: DVec3, t: DVec3, k: f64, s: f64) -> DVec3 {
    let (sin_r, cos_r, axis) = arc_axis(c, t, k);
    let phi = s / sin_r;
    (c * phi.cos() + t * (sin_r * phi.sin()) + axis * (cos_r * (1.0 - phi.cos()))).normalize()
}

//the unit tangent s radians along that arc
pub(crate) fn arc_tangent(c: DVec3, t: DVec3, k: f64, s: f64) -> DVec3 {
    let (sin_r, cos_r, axis) = arc_axis(c, t, k);
    let phi = s / sin_r;
    (-c * phi.sin() + t * (sin_r * phi.cos()) + axis * (cos_r * phi.sin())).normalize()
}

fn arc_axis(c: DVec3, t: DVec3, k: f64) -> (f64, f64, DVec3) {
    let q = (1.0 + k * k).sqrt();
    let (sin_r, cos_r) = (1.0 / q, k / q);
    (sin_r, cos_r, c * cos_r + c.cross(t) * sin_r)
}

//the azimuthal-equidistant plane around a point of the sphere: x east, y north, distances from the centre true
pub(super) struct Plane {
    centre: DVec3,
    east: DVec3,
    north: DVec3,
}

impl Plane {
    pub(super) fn new(centre: DVec3) -> Self {
        let east = DVec3::Y.cross(centre).try_normalize().unwrap_or(DVec3::NEG_Z);
        Self {
            centre,
            east,
            north: centre.cross(east),
        }
    }

    pub(super) fn to_sphere(&self, q: DVec2) -> DVec3 {
        let rho = q.length();
        if rho < 1e-15 {
            return self.centre;
        }
        (self.centre * rho.cos() + (self.east * q.x + self.north * q.y) * (rho.sin() / rho)).normalize()
    }

    fn to_plane(&self, p: DVec3) -> DVec2 {
        let along = self.centre.dot(p);
        let off = p - self.centre * along;
        let s = off.length();
        if s < 1e-15 {
            return DVec2::ZERO;
        }
        DVec2::new(off.dot(self.east), off.dot(self.north)) * (s.atan2(along) / s)
    }
}

//a shape's boundary traced in a Plane: directed segments with the shape on their left, so the shape is where the winding number is positive. they are bucketed in a grid of square cells, each listing the segments whose bounds overlap it, about one segment per cell, so a point's winding and clearance read only the cells near it
struct Outline {
    segments: Vec<(DVec2, DVec2)>,
    min: DVec2,
    cell: f64,
    cols: usize,
    rows: usize,
    cells: Vec<Vec<u32>>, //row by row
}

impl Outline {
    fn new(segments: Vec<(DVec2, DVec2)>) -> Self {
        let (min, max) = segments.iter().fold((DVec2::INFINITY, DVec2::NEG_INFINITY), |(lo, hi), &(a, b)| {
            (lo.min(a).min(b), hi.max(a).max(b))
        });
        let (min, size) = if segments.is_empty() {
            (DVec2::ZERO, DVec2::ONE)
        } else {
            (min, (max - min).max(DVec2::splat(1e-12)))
        };
        let cell = (size.x * size.y / segments.len().max(1) as f64)
            .sqrt()
            .max(size.max_element() / MAX_GRID as f64);
        let cols = ((size.x / cell).ceil() as usize).clamp(1, MAX_GRID);
        let rows = ((size.y / cell).ceil() as usize).clamp(1, MAX_GRID);
        let mut outline = Self {
            segments,
            min,
            cell,
            cols,
            rows,
            cells: vec![Vec::new(); cols * rows],
        };
        for (i, &(a, b)) in outline.segments.iter().enumerate() {
            let ((c0, r0), (c1, r1)) = (outline.cell_of(a.min(b)), outline.cell_of(a.max(b)));
            for r in r0..=r1 {
                for c in c0..=c1 {
                    outline.cells[r * cols + c].push(i as u32);
                }
            }
        }
        outline
    }

    //the cell holding p, clamped into the grid
    fn cell_of(&self, p: DVec2) -> (usize, usize) {
        let q = ((p - self.min) / self.cell).floor();
        (
            q.x.clamp(0.0, (self.cols - 1) as f64) as usize,
            q.y.clamp(0.0, (self.rows - 1) as f64) as usize,
        )
    }

    //the winding number round p, from the segments crossing the level line through p to its right: each counted in the cell where it crosses, so once
    fn winding(&self, p: DVec2) -> i32 {
        let row = (p.y - self.min.y) / self.cell;
        if !(0.0..=self.rows as f64).contains(&row) {
            return 0;
        }
        let r = (row as usize).min(self.rows - 1);
        let (c0, _) = self.cell_of(p);
        let mut w = 0;
        for c in c0..self.cols {
            for &i in &self.cells[r * self.cols + c] {
                let (a, b) = self.segments[i as usize];
                let (up, down) = (a.y <= p.y && b.y > p.y, a.y > p.y && b.y <= p.y);
                if !(up || down) {
                    continue;
                }
                let x = (a.x + (p.y - a.y) / (b.y - a.y) * (b.x - a.x)).clamp(a.x.min(b.x), a.x.max(b.x));
                if self.cell_of(DVec2::new(x, p.y)).0 != c {
                    continue;
                }
                let left = (b - a).perp_dot(p - a);
                if up && left > 0.0 {
                    w += 1;
                } else if down && left < 0.0 {
                    w -= 1;
                }
            }
        }
        w
    }

    //the distance to the boundary, negative outside the shape: the grid is searched in rings of cells out from p's until no farther ring can hold a nearer segment; a point off the grid reads every segment
    fn signed_clearance(&self, p: DVec2) -> f64 {
        let distance = |&(a, b): &(DVec2, DVec2)| {
            let ab = b - a;
            let t = if ab.length_squared() > 0.0 {
                ((p - a).dot(ab) / ab.length_squared()).clamp(0.0, 1.0)
            } else {
                0.0
            };
            (p - (a + ab * t)).length()
        };
        let (pc, pr) = self.cell_of(p);
        let (pc, pr) = (pc as i64, pr as i64);
        let mut d = f64::INFINITY;
        for ring in 0..=self.cols.max(self.rows) as i64 {
            for r in (pr - ring).max(0)..=(pr + ring).min(self.rows as i64 - 1) {
                let step = if (r - pr).abs() == ring { 1 } else { 2 * ring.max(1) };
                let mut c = pc - ring;
                while c <= pc + ring {
                    if (0..self.cols as i64).contains(&c) {
                        for &i in &self.cells[r as usize * self.cols + c as usize] {
                            d = d.min(distance(&self.segments[i as usize]));
                        }
                    }
                    c += step;
                }
            }
            if d <= ring as f64 * self.cell {
                break;
            }
        }
        if self.winding(p) > 0 { d } else { -d }
    }

    //the stretches, as (from, to) along dir, where the line o + y × dir runs inside the shape, ascending, from the given segments, which hold every one crossing the line
    fn intervals(&self, segments: &[u32], o: DVec2, dir: DVec2, out: &mut Vec<(f64, f64)>) {
        let left = dir.perp();
        let mut crossings: Vec<(f64, i32)> = Vec::new();
        for &i in segments {
            let (a, b) = self.segments[i as usize];
            let (sa, sb) = ((a - o).dot(left), (b - o).dot(left));
            if (sa >= 0.0) == (sb >= 0.0) {
                continue;
            }
            let at = a + (b - a) * (sa / (sa - sb));
            crossings.push(((at - o).dot(dir), if sa >= 0.0 { 1 } else { -1 }));
        }
        crossings.sort_unstable_by(|p, q| p.0.total_cmp(&q.0));
        out.clear();
        let mut winding = 0;
        let mut start = 0.0;
        for (y, delta) in crossings {
            let was = winding > 0;
            winding += delta;
            match (was, winding > 0) {
                (false, true) => start = y,
                (true, false) => out.push((start, y)),
                _ => {}
            }
        }
    }
}

//one cross-section of the march: where along the axis, the middle of the shape across it there, and half the shape's width
#[derive(Clone, Copy, Debug)]
struct Station {
    x: f64,
    mid: f64,
    half: f64,
}

//the label curve of a group of areas (sorted, without repeats) around its anchor: for each of DIRECTIONS axes through the anchor, the shape's middle is marched out along cross-sections both ways (each following the stretch that overlaps the last, until the shape ends, narrows to a neck or turns away from the axis), a parabola is fitted through the middles weighted by width, and the small circle through three of its points, its bend held to MAX_BEND, is profiled for clearance; the axis whose curve fits a nominal name largest wins, a steep one only by HORIZONTAL_BIAS. all of it is traced in the azimuthal-equidistant plane around the anchor, where the boundary is the members' edges without a member on their other side. None for a group with an outer area or one reaching past MAX_REACH
pub(super) fn curve(map: &Map, members: &[AreaId], anchor: AreaAnchor) -> Option<LabelCurve> {
    if anchor.clearance <= 0.0 || members.is_empty() {
        return None;
    }
    if members.iter().any(|&a| map.area_bounds(a).outer) {
        return None;
    }
    let boundary = boundary(map, members);
    let reach = boundary
        .iter()
        .flat_map(|&(u, v)| [u, v])
        .map(|p| spherical_distance(anchor.pos, p))
        .fold(0.0, f64::max);
    if reach > MAX_REACH {
        return None;
    }
    let plane = Plane::new(anchor.pos);
    let outline = outline(&boundary, &plane, (reach / PIECES_PER_REACH).max(1e-6));
    let delta = (anchor.clearance * 0.5).max(reach / MAX_STATIONS as f64);
    let mut best: Option<(f64, LabelCurve)> = None;
    for k in 0..DIRECTIONS {
        let theta = PI * k as f64 / DIRECTIONS as f64;
        let axis = DVec2::new(theta.cos(), theta.sin());
        let stations = march(&outline, axis, delta, anchor.clearance, reach);
        let Some(curve) = arc_through(&plane, &outline, &stations, axis, delta) else {
            continue;
        };
        let Some(fit) = curve.fit(NOMINAL_BOX, NOMINAL_GAPS) else { continue };
        let north = DVec3::Y - fit.centre * fit.centre.y;
        let steep = north.try_normalize().map_or(0.0, |n| fit.tangent.dot(n).abs());
        let score = fit.em * (1.0 - HORIZONTAL_BIAS * steep);
        if best.as_ref().is_none_or(|(s, _)| score > *s) {
            best = Some((score, curve));
        }
    }
    best.map(|(_, curve)| curve)
}

//the members' boundary: each edge of a member's cycle without a member on its other side, as an arc in the cycle's direction (the member on its left)
fn boundary(map: &Map, members: &[AreaId]) -> Vec<(DVec3, DVec3)> {
    let member = |a: Option<AreaId>| a.is_some_and(|a| members.binary_search(&a).is_ok());
    let mut arcs = Vec::new();
    for &a in members {
        for &(e, reversed) in map.areas[a.index()].cycles.iter().flatten() {
            let sides = map.sides[e.index()];
            if member(sides.left) && member(sides.right) {
                continue;
            }
            let edge = &map.edges[e.index()];
            let (v0, v1) = (map.vertices[edge.v0.index()].pos, map.vertices[edge.v1.index()].pos);
            arcs.push(if reversed { (v1, v0) } else { (v0, v1) });
        }
    }
    arcs
}

//the boundary traced in the plane, each arc cut into pieces no longer than step
fn outline(boundary: &[(DVec3, DVec3)], plane: &Plane, step: f64) -> Outline {
    let mut segments = Vec::new();
    for &(u, v) in boundary {
        let pieces = ((spherical_distance(u, v) / step).ceil() as usize).clamp(1, MAX_PIECES);
        let mut prev = plane.to_plane(u);
        for i in 1..=pieces {
            let next = plane.to_plane(if i == pieces { v } else { slerp(u, v, i as f64 / pieces as f64) });
            segments.push((prev, next));
            prev = next;
        }
    }
    Outline::new(segments)
}

//the shape's middle along the axis through the plane's centre, one station every delta (each cross-section reading only the segments whose span along the axis reaches it, bucketed per station first): the cross-section through the centre takes the stretch nearest it, each later one the stretch overlapping its neighbour's the most, both ways until none does, the stretch is narrower than NECK or wider than WIDE times the clearance, the middle turns steeper than MAX_SLOPE, or the march passes reach. a centre section already too wide marches nowhere: the axis runs across the shape
fn march(outline: &Outline, axis: DVec2, delta: f64, clearance: f64, reach: f64) -> Vec<Station> {
    let (neck, wide) = (clearance * NECK, clearance * WIDE);
    let across = axis.perp();
    let n = MAX_STATIONS as i64;
    let mut sections: Vec<Vec<u32>> = vec![Vec::new(); 2 * MAX_STATIONS + 1];
    for (i, &(a, b)) in outline.segments.iter().enumerate() {
        let (u, v) = (a.dot(axis), b.dot(axis));
        let (lo, hi) = (((u.min(v) / delta).floor() as i64).max(-n), ((u.max(v) / delta).ceil() as i64).min(n));
        for k in lo..=hi {
            sections[(k + n) as usize].push(i as u32);
        }
    }
    let section = |k: i64| sections[(k + n) as usize].as_slice();
    let mut stretches = Vec::new();
    outline.intervals(section(0), DVec2::ZERO, across, &mut stretches);
    let Some(&first) = stretches.iter().min_by(|a, b| distance_to(a, 0.0).total_cmp(&distance_to(b, 0.0))) else {
        return Vec::new();
    };
    let station = |x: f64, (lo, hi): (f64, f64)| Station {
        x,
        mid: (lo + hi) * 0.5,
        half: (hi - lo) * 0.5,
    };
    let mut stations = vec![station(0.0, first)];
    if stations[0].half > wide {
        return stations;
    }
    for sign in [1.0, -1.0] {
        let mut prev = first;
        for i in 1..=MAX_STATIONS {
            let x = sign * i as f64 * delta;
            if x.abs() > reach {
                break;
            }
            outline.intervals(section(sign as i64 * i as i64), axis * x, across, &mut stretches);
            let overlap = |&(lo, hi): &(f64, f64)| hi.min(prev.1) - lo.max(prev.0);
            let Some(&next) = stretches
                .iter()
                .filter(|s| overlap(s) > 0.0)
                .max_by(|a, b| overlap(a).total_cmp(&overlap(b)))
            else {
                break;
            };
            let next_station = station(x, next);
            let slope = (next_station.mid - (prev.0 + prev.1) * 0.5).abs() / delta;
            if next_station.half < neck || next_station.half > wide || slope > MAX_SLOPE {
                break;
            }
            stations.push(next_station);
            prev = next;
        }
    }
    stations.sort_unstable_by(|a, b| a.x.total_cmp(&b.x));
    stations
}

fn distance_to(&(lo, hi): &(f64, f64), y: f64) -> f64 {
    if y < lo {
        lo - y
    } else if y > hi {
        y - hi
    } else {
        0.0
    }
}

//the label curve along the stations: the parabola y = a + b x + c x² across the axis fitted through their middles, weighted by their width squared, then the small circle through its points at both ends and the middle of the marched span, its bend held to MAX_BEND, profiled for clearance OVERSHOOT past the span
fn arc_through(plane: &Plane, outline: &Outline, stations: &[Station], axis: DVec2, delta: f64) -> Option<LabelCurve> {
    let (first, last) = (stations.first()?, stations.last()?);
    let (a, b, c) = fit_parabola(stations);
    let across = axis.perp();
    let at = |x: f64| plane.to_sphere(axis * x + across * (a + b * x + c * x * x));
    let (x0, x1) = (first.x, last.x);
    let xm = (x0 + x1) * 0.5;
    let (start, centre, end) = (at(x0), at(xm), at(x1));
    let normal = (centre - start).cross(end - centre);
    let (tangent, mut curvature) = match normal.try_normalize() {
        Some(n) if n.cross(centre).length() > 1e-12 => (n.cross(centre).normalize(), n.dot(centre) / n.cross(centre).length()),
        _ => {
            let ahead = plane.to_sphere(axis * (xm + delta) + across * (a + b * (xm + delta) + c * (xm + delta).powi(2)));
            ((ahead - centre * centre.dot(ahead)).try_normalize()?, 0.0)
        }
    };
    let half_length = spherical_distance(centre, start).max(spherical_distance(centre, end)) * OVERSHOOT + delta * 0.5;
    if curvature.abs() * 2.0 * half_length > MAX_BEND {
        curvature = curvature.signum() * MAX_BEND / (2.0 * half_length);
    }
    let mut curve = LabelCurve {
        centre,
        tangent,
        curvature,
        half_length,
        clearance: [0.0; CURVE_SAMPLES],
    };
    for i in 0..CURVE_SAMPLES {
        curve.clearance[i] = outline.signed_clearance(plane.to_plane(curve.point(curve.sample_at(i))));
    }
    Some(curve)
}

//(a, b, c) of the parabola y = a + b x + c x² nearest the stations' middles by least squares, each weighted by its width squared; a line through fewer than three stations, a level line through one
fn fit_parabola(stations: &[Station]) -> (f64, f64, f64) {
    let weight = |s: &Station| (s.half * s.half).max(1e-18);
    if stations.len() < 3 {
        let (w0, w1): (f64, f64) = (weight(&stations[0]), stations.get(1).map_or(0.0, weight));
        if stations.len() == 1 || (stations[1].x - stations[0].x).abs() < 1e-15 {
            return ((stations[0].mid * w0 + stations.get(1).map_or(0.0, |s| s.mid) * w1) / (w0 + w1), 0.0, 0.0);
        }
        let b = (stations[1].mid - stations[0].mid) / (stations[1].x - stations[0].x);
        return (stations[0].mid - b * stations[0].x, b, 0.0);
    }
    //the normal equations, scaled by the span so their entries stay near 1
    let scale = stations.iter().map(|s| s.x.abs()).fold(0.0, f64::max).max(1e-15);
    let mut m = [[0.0; 3]; 3];
    let mut r = [0.0; 3];
    for s in stations {
        let (w, x) = (weight(s), s.x / scale);
        let powers = [1.0, x, x * x];
        for i in 0..3 {
            for j in 0..3 {
                m[i][j] += w * powers[i] * powers[j];
            }
            r[i] += w * powers[i] * s.mid;
        }
    }
    let Some([a, b, c]) = solve3(m, r) else {
        let w: f64 = stations.iter().map(weight).sum();
        return (stations.iter().map(|s| s.mid * weight(s)).sum::<f64>() / w, 0.0, 0.0);
    };
    (a, b / scale, c / (scale * scale))
}

//m x = r by Cramer's rule; None when m is near singular
fn solve3(m: [[f64; 3]; 3], r: [f64; 3]) -> Option<[f64; 3]> {
    let det = |m: [[f64; 3]; 3]| {
        m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
            + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
    };
    let d = det(m);
    let size = m.iter().flatten().map(|v| v.abs()).fold(0.0, f64::max);
    if d.abs() <= 1e-12 * size * size * size {
        return None;
    }
    let mut out = [0.0; 3];
    for (k, o) in out.iter_mut().enumerate() {
        let mut mk = m;
        for i in 0..3 {
            mk[i][k] = r[i];
        }
        *o = det(mk) / d;
    }
    Some(out)
}

impl Map {
    //an area's label curve (see LabelCurve), computed on first use and kept; None for an outer area, one too large to trace, or one without room
    pub fn area_curve(&self, a: AreaId) -> Option<&LabelCurve> {
        self.curves[a.index()].get_or_init(|| curve(self, &[a], self.area_anchor(a))).as_ref()
    }

    //the label curve of a group of areas (a country of provinces) around its region anchor: traced along the group's outline, the edges of its areas without one of its areas on their other side. its march starts at the anchor and follows the shape continuously, so a group in several pieces takes a curve through the piece holding the anchor. None as for area_curve, and for no areas
    pub fn region_curve(&self, areas: &[AreaId]) -> Option<LabelCurve> {
        let anchor = self.region_anchor(areas)?;
        self.region_curve_at(areas, anchor)
    }

    //region_curve around an anchor already found
    pub(crate) fn region_curve_at(&self, areas: &[AreaId], anchor: AreaAnchor) -> Option<LabelCurve> {
        self.region_label_curve(Self::region_key(areas), anchor, |members| curve(self, members, anchor))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        map::{Area, Edge, EdgeId, MapBuilder, Vertex, VertexId},
        sphere::primitives::lat_lon_to_unit,
    };

    fn deg(lat: f64, lon: f64) -> DVec3 {
        lat_lon_to_unit(lat.to_radians(), lon.to_radians())
    }

    //one area per ring of (lat, lon) corners, each wound with its interior on the left
    fn map_of(rings: &[Vec<(f64, f64)>]) -> Map {
        let mut b = MapBuilder::default();
        for (q, ring) in rings.iter().enumerate() {
            let base = b.vertices.len() as u32;
            for &(lat, lon) in ring {
                b.vertices.push(Vertex {
                    pos: deg(lat, lon),
                    tag: b.vertices.len() as u64,
                });
            }
            let e = b.edges.len() as u32;
            let n = ring.len() as u32;
            for k in 0..n {
                b.edges.push(Edge {
                    v0: VertexId(base + k),
                    v1: VertexId(base + (k + 1) % n),
                    tag: b.edges.len() as u64,
                });
            }
            b.areas.push(Area {
                cycles: vec![(e..e + n).map(|i| (EdgeId(i), false)).collect()],
                tag: q as u64,
            });
        }
        b.build()
    }

    //a box from (lat0, lon0) to (lat1, lon1), counter-clockwise seen from outside
    fn boxed(lat0: f64, lat1: f64, lon0: f64, lon1: f64) -> Vec<(f64, f64)> {
        vec![(lat0, lon0), (lat0, lon1), (lat1, lon1), (lat1, lon0)]
    }

    //an arch: a band bent over the north, its feet down at the equator, thicker at the top than at its feet, as a list of corners around it
    fn arch() -> Vec<(f64, f64)> {
        let mut ring = Vec::new();
        for k in 0..=12 {
            let a = PI * k as f64 / 12.0;
            ring.push((30.0 * a.sin(), -36.0 * a.cos()));
        }
        for k in (0..=12).rev() {
            let a = PI * k as f64 / 12.0;
            ring.push((24.0 * a.sin(), -32.0 * a.cos()));
        }
        ring.reverse();
        ring
    }

    #[test]
    fn an_arc_with_no_curvature_is_a_great_circle() {
        let (c, t) = (DVec3::X, DVec3::NEG_Z);
        let p = arc_point(c, t, 0.0, 0.5);
        assert!((p - deg(0.0, 0.5f64.to_degrees())).length() < 1e-12);
        assert!((arc_tangent(c, t, 0.0, 0.5) - DVec3::new(-(0.5f64).sin(), 0.0, -(0.5f64).cos())).length() < 1e-12);
    }

    //a parallel heading east at latitude φ bends left, toward the pole, with geodesic curvature tan φ: the arc of that curvature runs along it
    #[test]
    fn an_arc_follows_a_parallel_of_its_curvature() {
        let lat: f64 = 0.6;
        let c = lat_lon_to_unit(lat, 0.0);
        let east = DVec3::Y.cross(c).normalize();
        for s in [-0.4, 0.2, 0.7] {
            let p = arc_point(c, east, lat.tan(), s);
            assert!((p.y - lat.sin()).abs() < 1e-12, "stays on the parallel at s = {s}: {p:?}");
            let t = arc_tangent(c, east, lat.tan(), s);
            assert!(t.dot(p).abs() < 1e-12 && t.y.abs() < 1e-12, "and heads along it");
        }
        let lon = (arc_point(c, east, lat.tan(), 0.3).z / -lat.cos()).asin();
        assert!((lon * lat.cos() - 0.3).abs() < 1e-9, "at unit speed");
    }

    //a long, thin box takes a level curve along its length, inside it, centred, its clearance about the box's half height where it is widest and gone past its ends
    #[test]
    fn a_long_box_takes_a_level_curve_along_it() {
        let map = map_of(&[boxed(-3.0, 3.0, -20.0, 20.0)]);
        let curve = map.area_curve(AreaId(0)).expect("a box has room");
        assert!(curve.tangent.z.abs() > 0.99, "east-west: {:?}", curve.tangent);
        assert!(curve.curvature.abs() < 0.05, "level: {}", curve.curvature);
        assert!(spherical_distance(curve.centre, deg(0.0, 0.0)) < 0.02, "centred: {:?}", curve.centre);
        assert!(curve.half_length > 18f64.to_radians(), "{}", curve.half_length.to_degrees());
        let mid = curve.clearance[CURVE_SAMPLES / 2];
        assert!((mid - 3f64.to_radians()).abs() < 0.2f64.to_radians(), "{}", mid.to_degrees());
        assert!(
            curve.clearance[0] < 0.0 && curve.clearance[CURVE_SAMPLES - 1] < 0.0,
            "the profile overshoots the ends"
        );
    }

    //a tall box reads up or down it, as no level curve fits text half as large
    #[test]
    fn a_tall_box_takes_a_steep_curve() {
        let map = map_of(&[boxed(-20.0, 20.0, -3.0, 3.0)]);
        let curve = map.area_curve(AreaId(0)).unwrap();
        assert!(curve.tangent.y.abs() > 0.99, "north-south: {:?}", curve.tangent);
    }

    //an arch over the north bends with it, down to its feet (to the right heading east, more than a parallel bends to the left), and stays inside it the whole way it is profiled positive
    #[test]
    fn an_arch_takes_a_bent_curve_inside_it() {
        let map = map_of(&[arch()]);
        let curve = map.area_curve(AreaId(0)).unwrap();
        let heading_east = curve.tangent.dot(DVec3::Y.cross(curve.centre).normalize());
        assert!(
            -curve.curvature * heading_east.signum() > 0.3,
            "bends down to its feet: {}",
            curve.curvature
        );
        let inside = (0..CURVE_SAMPLES).filter(|&i| curve.clearance[i] > 0.0).count();
        assert!(inside > CURVE_SAMPLES * 3 / 4, "{inside}");
        for i in (0..CURVE_SAMPLES).filter(|&i| curve.clearance[i] > 1e-3) {
            let p = curve.point(curve.sample_at(i));
            assert_eq!(map.area_at(p, 1e-7), Some(AreaId(0)), "sample {i} is inside the arch");
        }
    }

    //two boxes side by side make one long region, whose curve runs across their shared border; the outer area around a box has none
    #[test]
    fn a_region_curve_runs_across_its_members() {
        let map = map_of(&[boxed(-4.0, 4.0, -24.0, 0.0), boxed(-4.0, 4.0, 0.0, 24.0)]);
        let curve = map.region_curve(&[AreaId(1), AreaId(0)]).expect("the pair has room");
        assert!(curve.tangent.z.abs() > 0.99);
        let inside = (0..CURVE_SAMPLES).filter(|&i| curve.clearance[i] > 3f64.to_radians()).count();
        assert!(
            inside as f64 * 2.0 * curve.half_length / (CURVE_SAMPLES - 1) as f64 > 30f64.to_radians(),
            "{inside}"
        );
        assert!(map.area_curve(AreaId(0)).unwrap().half_length < curve.half_length * 0.7);
        let mut b = MapBuilder::default();
        for (lat, lon) in [(-5.0, -5.0), (-5.0, 5.0), (5.0, 5.0), (5.0, -5.0)] {
            b.vertices.push(Vertex {
                pos: deg(lat, lon),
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
        });
        b.areas.push(Area {
            cycles: vec![(0..4).rev().map(|i| (EdgeId(i), true)).collect()],
            tag: 1,
        });
        let map = b.build();
        assert!(map.area_curve(AreaId(0)).is_some());
        assert_eq!(map.area_curve(AreaId(1)), None, "the outer area is too large to trace");
    }

    //a group's anchor and curve are found once and remembered for any order of its areas, the curve with the anchor it was traced around
    #[test]
    fn a_region_is_traced_once_for_any_order_of_its_areas() {
        let map = map_of(&[boxed(-4.0, 4.0, -24.0, 0.0), boxed(-4.0, 4.0, 0.0, 24.0)]);
        let curve = map.region_curve(&[AreaId(1), AreaId(0)]).unwrap();
        assert_eq!(map.region_curve(&[AreaId(0), AreaId(1), AreaId(0)]), Some(curve.clone()));
        let regions = map.regions();
        assert_eq!(regions.len(), 1);
        let r = &regions[&vec![AreaId(0), AreaId(1)]];
        assert_eq!(
            (r.anchor, r.curve.clone()),
            (map.find_region_anchor(&[AreaId(0), AreaId(1)]), Some(Some(curve)))
        );
    }

    //an outline's grid gives every point the winding and clearance a scan over all its segments does, inside the shape, outside it and off the grid
    #[test]
    fn the_outline_grid_answers_as_every_segment_would() {
        let map = map_of(&[arch()]);
        let plane = Plane::new(deg(20.0, 0.0));
        let outline = outline(&boundary(&map, &[AreaId(0)]), &plane, 0.01);
        assert!(outline.cols > 4 && outline.rows > 4);
        let winding = |p: DVec2| {
            let mut w = 0;
            for &(a, b) in &outline.segments {
                let left = (b - a).perp_dot(p - a);
                if a.y <= p.y {
                    if b.y > p.y && left > 0.0 {
                        w += 1;
                    }
                } else if b.y <= p.y && left < 0.0 {
                    w -= 1;
                }
            }
            w
        };
        let distance = |p: DVec2| {
            outline
                .segments
                .iter()
                .map(|&(a, b)| {
                    let ab = b - a;
                    (p - (a + ab * ((p - a).dot(ab) / ab.length_squared()).clamp(0.0, 1.0))).length()
                })
                .fold(f64::INFINITY, f64::min)
        };
        let (mut inside, mut outside) = (0, 0);
        for i in -30..=30 {
            for j in -30..=30 {
                let p = DVec2::new(i as f64, j as f64) * 0.025 + DVec2::new(0.0013, 0.0007);
                let w = winding(p);
                assert_eq!(outline.winding(p), w, "winding at {p}");
                let d = if w > 0 { distance(p) } else { -distance(p) };
                assert!(
                    (outline.signed_clearance(p) - d).abs() < 1e-12,
                    "clearance at {p}: {} vs {d}",
                    outline.signed_clearance(p)
                );
                if w > 0 { inside += 1 } else { outside += 1 }
            }
        }
        assert!(inside > 100 && outside > 100, "{inside} inside, {outside} outside");
    }

    //a text fills the stretch of the curve where its height fits: a short name spreads out to MAX_TRACKING and centres, a long one tracks less; one taller than the shape anywhere fits smaller
    #[test]
    fn a_fit_fills_the_curve_up_to_its_tracking() {
        let map = map_of(&[boxed(-3.0, 3.0, -20.0, 20.0)]);
        let curve = map.area_curve(AreaId(0)).unwrap();
        let short = curve.fit(DVec2::new(1.5, 1.2), 2).unwrap();
        assert_eq!(short.tracking, MAX_TRACKING);
        let band = 2.0 * 3f64.to_radians() * BAND / 1.2;
        assert!((short.em - band).abs() < band * 0.05, "height-bound: {} vs {band}", short.em);
        assert!(spherical_distance(short.centre, deg(0.0, 0.0)) < 0.02, "centred");
        let long = curve.fit(DVec2::new(8.0, 1.2), 12).unwrap();
        assert!(long.tracking < short.tracking && long.tracking >= BASE_TRACKING);
        let width = 8.0 + 12.0 * long.tracking;
        assert!(width * long.em < 40f64.to_radians(), "fits the box's length");
        let huge = curve.fit(DVec2::new(60.0, 1.2), 0).unwrap();
        assert!(huge.em < short.em / 2.0, "length-bound");
    }
}
