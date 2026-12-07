//a grid over the sphere that keeps the faces pass's area lookup local. each cell lists the edges passing through it and has an anchor, a point whose area is known. a fragment starts from its cell's anchor's area and crosses from area to area at each edge the short arc from the anchor to it crosses. its cost so follows the edges near it, not the length of any area's boundary (a sea holding every coastline)
//the cells are a cube map's: each face of the cube, seen from the sphere's center (the gnomonic projection, which maps great circles to straight lines), cut into side x side squares. a cell is so bounded by great circles and convex, and the arc from its anchor to any point in it stays inside it, among the edges listed for it
//each edge is tested once per fragment, and crossings at a vertex are decided alike for every edge meeting there, so of the areas meeting anywhere exactly one holds a fragment
//faces.wgsl's grid_cell, edge_crossed and area_at mirror cube_cell, crossed and FillGrid::area_at here
use crate::{
    map::{EdgeId, Map},
    sphere::primitives::{dvec, nearest_point_on_arc, slerp, spherical_distance, to_point},
};
use glam::DVec3;
use std::collections::VecDeque;

pub(crate) const NO_AREA: u32 = u32::MAX; //an anchor in no area, or an edge with no area on a side
const CELLS_PER_EDGE: f64 = 1.0; //the grid has about this many cells per edge of the map where its edges lie, so a cell holds a few edges on average
const MAX_SIDE: u32 = 256; //cells along a cube face's side at most: 393k cells, 9 MB
const PAD: f64 = 1e-4; //slack in face coordinates (which span [-1, 1]) round each piece of an edge when listing the cells it passes, so a fragment whose f32 cell lookup lands a rounding off its cell still finds every edge near it
const ANCHOR_CLEARANCE: f64 = 1e-4; //radians an anchor keeps from every edge in its cell where it can, so f32 rounding can't put it on the other side of one
const DEGENERATE: f64 = 1e-14; //a side test this close to zero is too close to call when walking from anchor to anchor: that cell's anchor is looked up instead

//the grid as faces.wgsl reads it
#[derive(Debug, Default)]
pub(crate) struct FillGrid {
    pub side: u32,
    pub edges: Vec<[u32; 4]>, //two per edge: (v0 as f32 bits, left area), (v1 as f32 bits, right area), looking along v0->v1
    pub cells: Vec<[u32; 4]>, //two per cell: (first, count in cell_edges, the anchor's area, 0), (the anchor as f32 bits, 0)
    pub cell_edges: Vec<u32>, //per cell, ascending
}

//the axes a cube face's (u, v) run along, per axis it faces
const UV_AXES: [(usize, usize); 3] = [(1, 2), (2, 0), (0, 1)];

//the cube face p lies on: 2 * the axis of its largest coordinate (ties to the earlier axis) + 1 if that coordinate is negative
fn cube_face(p: DVec3) -> usize {
    let a = p.abs();
    let axis = if a.x >= a.y && a.x >= a.z {
        0
    } else if a.y >= a.z {
        1
    } else {
        2
    };
    2 * axis + usize::from(p[axis] < 0.0)
}

//p's coordinates on face f, each in [-1, 1] when p lies on it; p must be on f's side of the sphere
fn face_uv(p: DVec3, f: usize) -> (f64, f64) {
    let axis = f / 2;
    let d = if f.is_multiple_of(2) { p[axis] } else { -p[axis] };
    let (i, j) = UV_AXES[axis];
    (p[i] / d, p[j] / d)
}

//the unit point at (u, v) on face f
fn face_point(f: usize, u: f64, v: f64) -> DVec3 {
    let axis = f / 2;
    let (i, j) = UV_AXES[axis];
    let mut p = DVec3::ZERO;
    p[axis] = if f.is_multiple_of(2) { 1.0 } else { -1.0 };
    p[i] = u;
    p[j] = v;
    p.normalize()
}

//the row or column a face coordinate falls in
fn grid_step(t: f64, side: u32) -> u32 {
    (((t + 1.0) * 0.5 * side as f64).floor() as i64).clamp(0, side as i64 - 1) as u32
}

//the cell holding p, as faces.wgsl's grid_cell finds it
pub(crate) fn cube_cell(p: DVec3, side: u32) -> usize {
    let f = cube_face(p);
    let (u, v) = face_uv(p, f);
    cell_index(f, grid_step(v, side), grid_step(u, side), side)
}

fn cell_index(f: usize, row: u32, col: u32, side: u32) -> usize {
    (f * side as usize + row as usize) * side as usize + col as usize
}

#[cfg(test)]
//whether the short arc q->p crosses edge a-b, as faces.wgsl's edge_crossed decides it: q and p on opposite sides of the edge's great circle, its ends on opposite sides of the arc's (an end on it counting as the negative side, alike for every edge meeting there), and the two great circles meeting on both arcs rather than at the antipode
pub(crate) fn crossed(q: DVec3, p: DVec3, a: DVec3, b: DVec3) -> bool {
    let n_qp = q.cross(p - q);
    let n_ab = a.cross(b - a);
    if (p.dot(n_ab) > 0.0) == (q.dot(n_ab) > 0.0) || (a.dot(n_qp) > 0.0) == (b.dot(n_qp) > 0.0) {
        return false;
    }
    let x = n_qp.cross(n_ab);
    (x.dot(q + p) > 0.0) == (x.dot(a + b) > 0.0)
}

//cells along a cube face's side for map: about CELLS_PER_EDGE cells per edge over the part of the sphere its edges cover. at the side that would give spread out edges that many, the cells their midpoints fall in are counted against the cells edges spread at random would fill, and the side grows by the root of their ratio: a map whose edges crowd a small part of the sphere (a country's counties, under a sea round them) gets cells as small there as one whose edges cover the whole sphere
fn grid_side(map: &Map) -> u32 {
    let edge_count = map.edges().len();
    let uniform = (((edge_count as f64 * CELLS_PER_EDGE) / 6.0).sqrt().ceil() as u32).clamp(1, MAX_SIDE);
    let mut held = vec![false; 6 * (uniform * uniform) as usize];
    for edge in map.edges() {
        let mid = dvec(map.vertices()[edge.v0.index()].pos) + dvec(map.vertices()[edge.v1.index()].pos);
        if mid.length_squared() > 0.0 {
            held[cube_cell(mid.normalize(), uniform)] = true;
        }
    }
    let occupied = held.iter().filter(|&&h| h).count().max(1) as f64;
    let cells = held.len() as f64;
    let spread = cells * (1.0 - (-(edge_count as f64) / cells).exp()); //the cells edge_count edges at random places would fall in
    ((uniform as f64 * (spread / occupied).max(1.0).sqrt()).ceil() as u32).clamp(1, MAX_SIDE)
}

impl FillGrid {
    //the grid for map. offset is the probe nudge Map::area_at takes, for the few anchors looked up rather than walked to
    pub(crate) fn build(map: &Map, offset: f64) -> Self {
        let edge_count = map.edges().len();
        let side = grid_side(map);
        let pos = |e: EdgeId| {
            let edge = &map.edges()[e.index()];
            (dvec(map.vertices()[edge.v0.index()].pos), dvec(map.vertices()[edge.v1.index()].pos))
        };
        let sides: Vec<(u32, u32)> = (0..edge_count)
            .map(|e| {
                let s = map.edge_sides(EdgeId(e as u32));
                let id = |a: Option<crate::map::AreaId>| a.map_or(NO_AREA, |a| a.0);
                (id(s.left), id(s.right))
            })
            .collect();
        let edges = (0..edge_count)
            .flat_map(|e| {
                let (a, b) = pos(EdgeId(e as u32));
                let bits = |p: DVec3| p.as_vec3().to_array().map(f32::to_bits);
                let ([ax, ay, az], [bx, by, bz]) = (bits(a), bits(b));
                [[ax, ay, az, sides[e].0], [bx, by, bz, sides[e].1]]
            })
            .collect();
        //every (cell, edge) an edge passes, from pieces short enough that one near a face lies on it from both ends' view
        let step = 0.5 / side as f64; //radians, under half a cell's width anywhere on a face (about 0.94 / side at its corners)
        let margin = 2.0 * step + 1e-9; //how far under a point's largest coordinate the one of a face it may still touch lies, within one piece
        let mut pairs: Vec<(u32, u32)> = Vec::new();
        for e in 0..edge_count {
            let (a, b) = pos(EdgeId(e as u32));
            if (a - b).length_squared() == 0.0 {
                continue;
            }
            let pieces = (spherical_distance(a, b) / step).ceil().max(1.0) as usize;
            let mut from = a;
            for k in 1..=pieces {
                let to = if k == pieces { b } else { slerp(a, b, k as f64 / pieces as f64) };
                for f in 0..6_usize {
                    let (axis, sign) = (f / 2, if f.is_multiple_of(2) { 1.0 } else { -1.0 });
                    let near = |x: DVec3| sign * x[axis] >= x.abs().max_element() - margin;
                    if !(near(from) && near(to)) {
                        continue;
                    }
                    //the piece is a straight segment on the face's plane, so its padded box holds it
                    let ((u0, v0), (u1, v1)) = (face_uv(from, f), face_uv(to, f));
                    let (u_lo, u_hi) = (u0.min(u1) - PAD, u0.max(u1) + PAD);
                    let (v_lo, v_hi) = (v0.min(v1) - PAD, v0.max(v1) + PAD);
                    if u_hi < -1.0 || u_lo > 1.0 || v_hi < -1.0 || v_lo > 1.0 {
                        continue;
                    }
                    for row in grid_step(v_lo, side)..=grid_step(v_hi, side) {
                        for col in grid_step(u_lo, side)..=grid_step(u_hi, side) {
                            pairs.push((cell_index(f, row, col, side) as u32, e as u32));
                        }
                    }
                }
                from = to;
            }
        }
        pairs.sort_unstable();
        pairs.dedup();
        let cell_count = 6 * (side * side) as usize;
        let mut first = vec![0u32; cell_count + 1];
        for &(c, _) in &pairs {
            first[c as usize + 1] += 1;
        }
        for c in 0..cell_count {
            first[c + 1] += first[c];
        }
        let cell_edges: Vec<u32> = pairs.iter().map(|&(_, e)| e).collect();
        let listed = |c: usize| &cell_edges[first[c] as usize..first[c + 1] as usize];
        //anchors: the cell's center, or the point of a finer lattice in it farthest from its edges when the center is too close to one
        let anchors: Vec<DVec3> = (0..cell_count)
            .map(|c| {
                let (f, row, col) = (c / (side * side) as usize, (c / side as usize) % side as usize, c % side as usize);
                let at = |fu: f64, fv: f64| {
                    let cell = 2.0 / side as f64;
                    face_point(f, -1.0 + (col as f64 + fu) * cell, -1.0 + (row as f64 + fv) * cell)
                };
                let clearance = |q: DVec3| {
                    listed(c).iter().fold(f64::INFINITY, |m, &e| {
                        let (a, b) = pos(EdgeId(e));
                        m.min(spherical_distance(q, nearest_point_on_arc(q, a, b)))
                    })
                };
                let center = at(0.5, 0.5);
                if clearance(center) >= ANCHOR_CLEARANCE {
                    return center;
                }
                let lattice = (0..16).map(|k| at(0.125 + 0.25 * (k % 4) as f64, 0.125 + 0.25 * (k / 4) as f64));
                lattice
                    .chain([center])
                    .map(|q| (clearance(q), q))
                    .max_by(|x, y| x.0.total_cmp(&y.0))
                    .map(|(_, q)| q)
                    .unwrap_or(center)
            })
            .collect();
        //the anchors' areas: one looked up per cube face, the rest walked to from a neighbor across the edges between, both cells' lists holding every edge the arc between their anchors can cross
        let look_up = |q: DVec3| map.area_at(to_point(q), offset).map_or(NO_AREA, |a| a.0);
        let mut area = vec![None::<u32>; cell_count];
        for f in 0..6 {
            let seed = cell_index(f, side / 2, side / 2, side);
            area[seed] = Some(look_up(anchors[seed]));
            let mut queue = VecDeque::from([seed]);
            while let Some(c) = queue.pop_front() {
                let (row, col) = ((c / side as usize) % side as usize, c % side as usize);
                let from = area[c].expect("queued cells have their area");
                let neighbors = [
                    (row > 0).then(|| c - side as usize),
                    (row + 1 < side as usize).then(|| c + side as usize),
                    (col > 0).then(|| c - 1),
                    (col + 1 < side as usize).then(|| c + 1),
                ];
                for n in neighbors.into_iter().flatten() {
                    if area[n].is_some() {
                        continue;
                    }
                    let across = merged(listed(c), listed(n));
                    let walked = walk(anchors[c], anchors[n], from, across.iter().map(|&e| (pos(EdgeId(e)), sides[e as usize])));
                    area[n] = Some(walked.unwrap_or_else(|| look_up(anchors[n])));
                    queue.push_back(n);
                }
            }
        }
        let cells = (0..cell_count)
            .flat_map(|c| {
                let [x, y, z] = anchors[c].as_vec3().to_array().map(f32::to_bits);
                [[first[c], first[c + 1] - first[c], area[c].unwrap_or(NO_AREA), 0], [x, y, z, 0]]
            })
            .collect();
        Self {
            side,
            edges,
            cells,
            cell_edges,
        }
    }

    //the area a fragment at p is in, as faces.wgsl's area_at resolves it: the anchor's area XORed with both sides of each edge crossed on the way to p. that is the one area holding p by contains, as checked here: each area's id is XORed in once for the anchor and once per crossing of its boundary, so the ids of the areas holding p (an odd count) are all that's left, and of the areas met here exactly one must
    #[cfg(test)]
    pub(crate) fn area_at(&self, p: DVec3) -> Option<u32> {
        let c = cube_cell(p, self.side);
        let [start, count, anchor_area, _] = self.cells[2 * c];
        let q = point(self.cells[2 * c + 1]);
        let cell = &self.cell_edges[start as usize..(start + count) as usize];
        let mut area = anchor_area;
        for &e in cell {
            let (e0, e1) = (self.edges[2 * e as usize], self.edges[2 * e as usize + 1]);
            if e0[3] != e1[3] && crossed(q, p, point(e0), point(e1)) {
                area ^= e0[3] ^ e1[3];
            }
        }
        let met = cell
            .iter()
            .flat_map(|&e| [self.edges[2 * e as usize][3], self.edges[2 * e as usize + 1][3]]);
        let mut held: Vec<u32> = std::iter::once(anchor_area).chain(met).filter(|&a| self.contains(p, a)).collect();
        held.sort_unstable();
        held.dedup();
        assert_eq!(held, [area], "the areas holding {p:?}");
        (area != NO_AREA).then_some(area)
    }

    //whether p is in area: in it at its cell's anchor, flipped at each crossing of the area's boundary on the way to p, in f64
    #[cfg(test)]
    fn contains(&self, p: DVec3, area: u32) -> bool {
        let c = cube_cell(p, self.side);
        let [start, count, anchor_area, _] = self.cells[2 * c];
        let q = point(self.cells[2 * c + 1]);
        let mut inside = anchor_area == area;
        for &e in &self.cell_edges[start as usize..(start + count) as usize] {
            let (e0, e1) = (self.edges[2 * e as usize], self.edges[2 * e as usize + 1]);
            if (e0[3] == area) != (e1[3] == area) && crossed(q, p, point(e0), point(e1)) {
                inside = !inside;
            }
        }
        inside
    }
}

//a point stored as f32 bits, as faces.wgsl reads it
#[cfg(test)]
fn point(w: [u32; 4]) -> DVec3 {
    DVec3::new(f32::from_bits(w[0]) as f64, f32::from_bits(w[1]) as f64, f32::from_bits(w[2]) as f64)
}

//two ascending lists' union, ascending
fn merged(x: &[u32], y: &[u32]) -> Vec<u32> {
    let mut out: Vec<u32> = x.iter().chain(y).copied().collect();
    out.sort_unstable();
    out.dedup();
    out
}

//the area at to, walking the arc from from (in area start) across edges given as ((v0, v1), (left, right)). None where the walk can't be trusted: a crossing too close to call, two at one point, or an edge whose sides don't include the area the walk is in
fn walk(from: DVec3, to: DVec3, start: u32, edges: impl Iterator<Item = ((DVec3, DVec3), (u32, u32))>) -> Option<u32> {
    let n_s = from.cross(to);
    let mut hits: Vec<(f64, u32, u32)> = Vec::new();
    for ((a, b), (left, right)) in edges {
        if left == right {
            continue; //a spur or a bridge: its area on both sides
        }
        let n_e = a.cross(b);
        let (s_from, s_to, s_a, s_b) = (from.dot(n_e), to.dot(n_e), a.dot(n_s), b.dot(n_s));
        if (s_from > 0.0) == (s_to > 0.0) && s_from.abs() > DEGENERATE && s_to.abs() > DEGENERATE {
            continue;
        }
        if (s_a > 0.0) == (s_b > 0.0) && s_a.abs() > DEGENERATE && s_b.abs() > DEGENERATE {
            continue;
        }
        if [s_from, s_to, s_a, s_b].iter().any(|s| s.abs() <= DEGENERATE) {
            return None;
        }
        let x = n_s.cross(n_e);
        let x = if x.dot(from + to) < 0.0 { -x } else { x };
        if x.dot(a + b) <= 0.0 {
            continue; //the great circles meet at the arc's antipode
        }
        hits.push((spherical_distance(from, x.normalize()), left, right));
    }
    hits.sort_by(|x, y| x.0.total_cmp(&y.0));
    if hits.windows(2).any(|w| w[1].0 - w[0].0 <= DEGENERATE) {
        return None;
    }
    let mut area = start;
    for (_, left, right) in hits {
        area = if area == left {
            right
        } else if area == right {
            left
        } else {
            return None;
        };
    }
    Some(area)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sphere::primitives::{dvec, to_point};
    use crate::{
        map::{Area, AreaId, Edge, EdgeId, MapBuilder, Vertex, VertexId},
        sphere::primitives::lat_lon_to_unit,
    };

    //every cell's index round-trips through its own anchor, and the six faces tile the cube
    #[test]
    fn cells_hold_their_anchors() {
        let side = 5;
        for f in 0..6 {
            for row in 0..side {
                for col in 0..side {
                    let cell = 2.0 / side as f64;
                    let p = face_point(f, -1.0 + (col as f64 + 0.5) * cell, -1.0 + (row as f64 + 0.5) * cell);
                    assert_eq!(cube_cell(p, side), cell_index(f, row, col, side));
                }
            }
        }
    }

    //a band of rows x cols lat/lon squares between two latitudes (degrees), plus the two caps beyond it
    fn band_map(rows: usize, cols: usize, (south, north): (f64, f64)) -> Map {
        let lat = |r: usize| (south + (north - south) * r as f64 / rows as f64).to_radians();
        let lon = |c: usize| (-180.0 + 360.0 * c as f64 / cols as f64).to_radians();
        let mut vertices = Vec::new();
        for r in 0..=rows {
            for c in 0..cols {
                vertices.push(Vertex {
                    pos: to_point(lat_lon_to_unit(lat(r), lon(c))),
                    tag: vertices.len() as u64,
                });
            }
        }
        let v = |r: usize, c: usize| VertexId((r * cols + c % cols) as u32);
        let mut edges = Vec::new();
        let mut edge = |a: VertexId, b: VertexId| {
            edges.push(Edge {
                v0: a,
                v1: b,
                tag: edges.len() as u64,
            });
            EdgeId(edges.len() as u32 - 1)
        };
        //east-running edges per row of vertices, north-running per column per band
        let east: Vec<Vec<EdgeId>> = (0..=rows).map(|r| (0..cols).map(|c| edge(v(r, c), v(r, c + 1))).collect()).collect();
        let north: Vec<Vec<EdgeId>> = (0..rows).map(|r| (0..cols).map(|c| edge(v(r, c), v(r + 1, c))).collect()).collect();
        let mut areas = Vec::new();
        for r in 0..rows {
            for c in 0..cols {
                //counterclockwise seen from outside: east along the south side, north up the east side, west along the north, south down the west
                areas.push(Area {
                    cycles: vec![vec![
                        (east[r][c], false),
                        (north[r][(c + 1) % cols], false),
                        (east[r + 1][c], true),
                        (north[r][c], true),
                    ]],
                    tag: areas.len() as u64,
                    id: None,
                });
            }
        }
        areas.push(Area {
            cycles: vec![(0..cols).map(|c| (east[rows][c], false)).collect()],
            tag: areas.len() as u64,
            id: None,
        }); //the north cap, left of the top row's eastward edges
        areas.push(Area {
            cycles: vec![(0..cols).rev().map(|c| (east[0][c], true)).collect()],
            tag: areas.len() as u64,
            id: None,
        }); //the south cap
        MapBuilder {
            vertices,
            edges,
            areas,
            ..MapBuilder::default()
        }
        .build()
    }

    //a map whose edges spread over the sphere gets about a cell per edge, and one whose edges crowd a narrow band as many cells per edge within the band, up to MAX_SIDE
    #[test]
    fn crowded_edges_get_smaller_cells() {
        let side = |map: &Map| grid_side(map) as f64;
        let uniform = |map: &Map| ((map.edges().len() as f64 / 6.0).sqrt()).ceil();
        let spread = band_map(24, 48, (-75.0, 75.0));
        assert!(
            side(&spread) <= 1.3 * uniform(&spread),
            "{} cells a side against {}",
            side(&spread),
            uniform(&spread)
        );
        let crowded = band_map(6, 360, (30.0, 33.0)); //a degree square apart, in a band covering 2.6% of the sphere
        assert!(
            side(&crowded) >= 3.0 * uniform(&crowded),
            "{} cells a side against {}",
            side(&crowded),
            uniform(&crowded)
        );
        assert!(side(&crowded) <= MAX_SIDE as f64);
    }

    //a ring of lat/lon squares round the equator plus two polar caps: the grid's walked anchors and its per-fragment test agree with Map::area_at everywhere off the borders
    #[test]
    fn grid_membership_matches_area_at() {
        let map = band_map(6, 12, (-60.0, 60.0));
        let grid = FillGrid::build(&map, 1e-7);
        //every anchor's walked area is the one Map::area_at finds, and every edge is listed in each cell it passes
        let point = |w: [u32; 4]| DVec3::new(f32::from_bits(w[0]) as f64, f32::from_bits(w[1]) as f64, f32::from_bits(w[2]) as f64);
        for c in 0..grid.cells.len() / 2 {
            let q = point(grid.cells[2 * c + 1]).normalize();
            assert_eq!(
                grid.cells[2 * c][2],
                map.area_at(to_point(q), 1e-7).map_or(NO_AREA, |a| a.0),
                "cell {c}'s anchor"
            );
        }
        for (e, edge) in map.edges().iter().enumerate() {
            let (a, b) = (dvec(map.vertices()[edge.v0.index()].pos), dvec(map.vertices()[edge.v1.index()].pos));
            for k in 0..=100 {
                let [start, count, ..] = grid.cells[2 * cube_cell(slerp(a, b, k as f64 / 100.0), grid.side)];
                assert!(
                    grid.cell_edges[start as usize..(start + count) as usize].contains(&(e as u32)),
                    "edge {e}"
                );
            }
        }
        let mut rng = 0x9e37_79b9_7f4a_7c15_u64;
        let mut next = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            (rng >> 11) as f64 / (1u64 << 53) as f64
        };
        for _ in 0..20_000 {
            let p = lat_lon_to_unit((next() * 2.0 - 1.0).asin(), (next() * 2.0 - 1.0) * std::f64::consts::PI);
            let want = map.area_at(to_point(p), 1e-7).map(|a: AreaId| a.0);
            if map.nearest_edge(to_point(p), 1e-6).is_some() {
                continue; //on a border, where either side will do
            }
            assert_eq!(grid.area_at(p), want, "at {p:?}");
        }
    }
}
