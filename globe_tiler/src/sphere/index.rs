use crate::topo::graph::{EdgeId, Graph, VertexId};
use bruhl::sphere::primitives::{antipodal, nearest_point_on_arc, slerp, spherical_distance};
use glam::DVec3;
use kiddo::{KdTree, SquaredEuclidean};
use slotmap::{Key, KeyData};
use std::{
    collections::{HashMap, HashSet},
    f64::consts::PI,
};

//3D k-d tree over vertex positions, kept in sync with the graph's set of vertices
//euclidean distance on unit vectors is monotonic with angular distance, so nearest-neighbour and radius queries correspond to the spherical ones
#[derive(Clone, Debug, Default)]
pub struct VertexIndex {
    tree: KdTree<f64, 3>,
    positions: HashMap<VertexId, [f64; 3]>, //duplicated positions so removals don't need the caller to supply the position
}

//return the euclidean distance squared between two unit vectors separated by angle radians
fn chord_sq_for_angle(angle: f64) -> f64 {
    2.0 - 2.0 * angle.cos()
}

const TUBE_STEP_RAD: f64 = 0.2; //ball-center spacing when covering an arc with candidate queries (<= ~16 queries for the longest legal arc)
const QUERY_SAFETY_RAD: f64 = 1e-9; //query-radius inflation so chord-conversion rounding can't drop a boundary hit; callers refine candidates exactly; TODO? depend on general delta?

impl VertexIndex {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn len(&self) -> usize {
        self.positions.len()
    }

    pub fn is_empty(&self) -> bool {
        self.positions.is_empty()
    }

    pub fn clear(&mut self) {
        self.tree = KdTree::new();
        self.positions.clear();
    }

    //rebuild the index from scratch over every graph vertex (including derived ones created by an auto-split)
    pub fn rebuild(&mut self, graph: &Graph) {
        self.clear();
        for v in graph.vertices.keys() {
            self.insert(v, graph.vertex_position(v));
        }
    }

    //index a vertex at pos
    pub fn insert(&mut self, id: VertexId, pos: DVec3) {
        //TODO? debug_assert pos unit vector?
        let arr = [pos.x, pos.y, pos.z];
        debug_assert!(!self.positions.contains_key(&id), "vertex already indexed");
        self.tree.add(&arr, id.data().as_ffi());
        self.positions.insert(id, arr);
    }

    //drop a vertex from the index
    pub fn remove(&mut self, id: VertexId) {
        if let Some(arr) = self.positions.remove(&id) {
            self.tree.remove(&arr, id.data().as_ffi());
        }
    }

    //move an already-indexed vertex to a new position
    pub fn update(&mut self, id: VertexId, pos: DVec3) {
        self.remove(id);
        self.insert(id, pos);
    }

    //return nearest indexed vertex to p, with its angular distance in radians
    pub fn nearest(&self, p: DVec3) -> Option<(VertexId, f64)> {
        if self.tree.size() == 0 {
            return None;
        }
        let nn = self.tree.nearest_one::<SquaredEuclidean>(&[p.x, p.y, p.z]);
        let id = VertexId::from(KeyData::from_ffi(nn.item));
        Some((id, self.angular_to(p, id)))
    }

    //return all indexed vertices within radius_rad of p, paired with their angular distances, nearest first
    pub fn within_angular(&self, p: DVec3, radius_rad: f64) -> Vec<(VertexId, f64)> {
        if self.tree.size() == 0 {
            return Vec::new();
        }
        let chord_sq = chord_sq_for_angle(radius_rad.clamp(0.0, std::f64::consts::PI));
        self.tree
            .within::<SquaredEuclidean>(&[p.x, p.y, p.z], chord_sq)
            .into_iter()
            .map(|nn| {
                let id = VertexId::from(KeyData::from_ffi(nn.item));
                (id, self.angular_to(p, id))
            })
            .collect()
    }

    //return angular distance between p and id
    fn angular_to(&self, p: DVec3, id: VertexId) -> f64 {
        let arr = self.positions[&id];
        spherical_distance(p, DVec3::new(arr[0], arr[1], arr[2]))
    }

    //return a conservative superset of the indexed vertices within radius_rad of p, in no particular order
    pub fn candidates_in_cap(&self, p: DVec3, radius_rad: f64) -> Vec<VertexId> {
        if self.tree.size() == 0 {
            return Vec::new();
        }
        let chord_sq = chord_sq_for_angle((radius_rad + QUERY_SAFETY_RAD).clamp(0.0, PI));
        self.tree
            .within_unsorted::<SquaredEuclidean>(&[p.x, p.y, p.z], chord_sq)
            .into_iter()
            .map(|nn| VertexId::from(KeyData::from_ffi(nn.item)))
            .collect()
    }

    //return a conservative superset of the indexed vertices within radius_rad of the shorter arc a->b, deduplicated, in no particular order
    //the arc is covered with balls of radius step/2 + radius_rad spaced step apart, so any point within radius_rad of the arc is within some ball
    pub fn candidates_near_arc(&self, a: DVec3, b: DVec3, radius_rad: f64) -> Vec<VertexId> {
        if self.tree.size() == 0 {
            return Vec::new();
        }
        debug_assert!(!antipodal(a, b, 1e-9), "the arc between antipodal endpoints is undefined");
        let len = spherical_distance(a, b);
        let n = (len / TUBE_STEP_RAD).ceil().max(1.0) as usize;
        let step = len / n as f64;
        let chord_sq = chord_sq_for_angle((step * 0.5 + radius_rad + QUERY_SAFETY_RAD).min(PI));
        let mut seen: HashSet<u64> = HashSet::new();
        let mut out = Vec::new();
        for i in 0..n {
            let c = slerp(a, b, (i as f64 + 0.5) / n as f64);
            for nn in self.tree.within_unsorted::<SquaredEuclidean>(&[c.x, c.y, c.z], chord_sq) {
                if seen.insert(nn.item) {
                    out.push(VertexId::from(KeyData::from_ffi(nn.item)));
                }
            }
        }
        out
    }
}

const EDGE_LONG_ARC_RAD: f64 = 0.3; //arcs longer than this also index quarter points
const EDGE_QUERY_MARGIN_RAD: f64 = 0.2; //candidate-search radius beyond the snap radius

//k-d tree over edge sample points (midpoint, plus quarter points for long arcs), used to narrow edge picks to a few candidates that are then refined exactly against the arc
//kept in sync with the graph incrementally; each edge's sample points are remembered so a single edge can be removed without a rescan
#[derive(Default)]
pub struct EdgeIndex {
    tree: KdTree<f64, 3>,
    samples: HashMap<EdgeId, Vec<[f64; 3]>>,
}

impl EdgeIndex {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn len(&self) -> usize {
        self.samples.len()
    }

    pub fn is_empty(&self) -> bool {
        self.samples.is_empty()
    }

    pub fn clear(&mut self) {
        self.tree = KdTree::new();
        self.samples.clear();
    }

    //rebuild the index from scratch over every graph edge
    pub fn rebuild(&mut self, graph: &Graph) {
        self.clear();
        for e in graph.edges.keys() {
            self.insert(graph, e);
        }
    }

    //index edge e: its arc midpoint, plus quarter points for long arcs so a pick away from the midpoint still finds it
    pub fn insert(&mut self, graph: &Graph, e: EdgeId) {
        let (v0, v1) = graph.edge_vertices(e);
        let a = graph.vertex_position(v0);
        let b = graph.vertex_position(v1);
        let mid = (a + b).normalize();
        let mut pts = vec![[mid.x, mid.y, mid.z]];
        if spherical_distance(a, b) > EDGE_LONG_ARC_RAD {
            for q in [(a + mid).normalize(), (mid + b).normalize()] {
                pts.push([q.x, q.y, q.z]);
            }
        }
        debug_assert!(!self.samples.contains_key(&e), "edge already indexed");
        let ffi = e.data().as_ffi();
        for p in &pts {
            self.tree.add(p, ffi);
        }
        self.samples.insert(e, pts);
    }

    //drop an edge from the index
    pub fn remove(&mut self, e: EdgeId) {
        if let Some(pts) = self.samples.remove(&e) {
            let ffi = e.data().as_ffi();
            for p in &pts {
                self.tree.remove(p, ffi);
            }
        }
    }

    //return nearest edge to point within snap_radius radians, with the exact nearest point on its arc
    pub fn pick(&self, graph: &Graph, point: DVec3, snap_radius: f64) -> Option<(EdgeId, DVec3)> {
        if self.tree.size() == 0 {
            return None;
        }
        let chord_sq = chord_sq_for_angle((snap_radius + EDGE_QUERY_MARGIN_RAD).min(PI));
        let mut seen: HashSet<u64> = HashSet::new();
        let mut best: Option<(EdgeId, DVec3, f64)> = None;
        for nn in self.tree.within::<SquaredEuclidean>(&[point.x, point.y, point.z], chord_sq) {
            if !seen.insert(nn.item) {
                continue; //several samples may point at the same edge
            }
            let e = EdgeId::from(KeyData::from_ffi(nn.item));
            let Some((v0, v1)) = graph.edges.contains_key(e).then(|| graph.edge_vertices(e)) else {
                continue;
            };
            let np = nearest_point_on_arc(point, graph.vertex_position(v0), graph.vertex_position(v1));
            let d = spherical_distance(point, np);
            if d <= snap_radius && best.is_none_or(|(_, _, bd)| d < bd) {
                best = Some((e, np, d));
            }
        }
        best.map(|(e, np, _)| (e, np))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::topo::graph::Graph;
    use bruhl::sphere::primitives::lat_lon_to_unit;

    #[test]
    fn nearest_on_empty_index_is_none() {
        let index = VertexIndex::new();
        assert!(index.nearest(DVec3::X).is_none());
        assert!(index.within_angular(DVec3::X, 1.0).is_empty());
    }

    #[test]
    fn nearest_returns_closest_vertex() {
        let mut g = Graph::new();
        let mut index = VertexIndex::new();
        let here = g.add_vertex(lat_lon_to_unit(0.0, 0.0));
        let near = g.add_vertex(lat_lon_to_unit(0.01, 0.0));
        let far = g.add_vertex(lat_lon_to_unit(0.0, 1.0));
        for id in [here, near, far] {
            index.insert(id, g.vertex_position(id));
        }
        let query = lat_lon_to_unit(0.001, 0.0);
        let (id, dist) = index.nearest(query).unwrap();
        assert_eq!(id, here);
        assert!(dist < 0.01, "angular distance should be small, got {dist}");
    }

    #[test]
    fn within_radius_filters_by_angle_and_sorts() {
        let mut g = Graph::new();
        let mut index = VertexIndex::new();
        let a = g.add_vertex(lat_lon_to_unit(0.0, 0.0));
        let b = g.add_vertex(lat_lon_to_unit(0.05, 0.0)); //~0.05 rad away
        let c = g.add_vertex(lat_lon_to_unit(0.0, 0.5)); //~0.5 rad away
        for id in [a, b, c] {
            index.insert(id, g.vertex_position(id));
        }
        let hits = index.within_angular(lat_lon_to_unit(0.0, 0.0), 0.1);
        assert_eq!(hits.len(), 2, "only a and b are within 0.1 rad");
        assert_eq!(hits[0].0, a, "nearest first");
        assert_eq!(hits[1].0, b);
        assert!(hits.iter().all(|&(_, d)| d <= 0.1 + 1e-9));
    }

    #[test]
    fn removed_vertices_drop_out_of_queries() {
        let mut g = Graph::new();
        let mut index = VertexIndex::new();
        let a = g.add_vertex(lat_lon_to_unit(0.0, 0.0));
        let b = g.add_vertex(lat_lon_to_unit(0.01, 0.0));
        index.insert(a, g.vertex_position(a));
        index.insert(b, g.vertex_position(b));
        index.remove(a);
        let (id, _) = index.nearest(lat_lon_to_unit(0.0, 0.0)).unwrap();
        assert_eq!(id, b, "after removing a, b is nearest");
        assert_eq!(index.len(), 1);
    }

    #[test]
    fn edge_index_picks_short_arc_near_midpoint() {
        let mut g = Graph::new();
        let a = g.add_vertex(lat_lon_to_unit(0.0, -0.1));
        let b = g.add_vertex(lat_lon_to_unit(0.0, 0.1));
        let e = g.add_edge(a, b).unwrap();
        let mut index = EdgeIndex::new();
        index.rebuild(&g);
        //just north of the midpoint -> picks the edge, snapping to the midpoint
        let (got, np) = index.pick(&g, lat_lon_to_unit(0.01, 0.0), 0.05).unwrap();
        assert_eq!(got, e);
        assert!((np - lat_lon_to_unit(0.0, 0.0)).length() < 1e-6, "snaps onto the arc midpoint");
        //far away -> no pick
        assert!(index.pick(&g, lat_lon_to_unit(0.5, 0.0), 0.05).is_none());
    }

    #[test]
    fn edge_index_picks_long_arc_away_from_midpoint() {
        //a ~1.4 rad arc: a query near its three-quarter point must still find it (quarter-point sampling)
        let mut g = Graph::new();
        let a = g.add_vertex(lat_lon_to_unit(0.0, -0.7));
        let b = g.add_vertex(lat_lon_to_unit(0.0, 0.7));
        let e = g.add_edge(a, b).unwrap();
        let mut index = EdgeIndex::new();
        index.rebuild(&g);
        let near_three_quarter = lat_lon_to_unit(0.01, 0.35); //on the equatorial arc, between midpoint and b
        let (got, np) = index.pick(&g, near_three_quarter, 0.05).unwrap();
        assert_eq!(got, e);
        assert!(np.y.abs() < 1e-6, "snapped point lies on the equatorial arc");
    }

    #[test]
    fn edge_index_empty_graph_picks_nothing() {
        let g = Graph::new();
        let mut index = EdgeIndex::new();
        index.rebuild(&g);
        assert!(index.pick(&g, DVec3::X, 0.1).is_none());
    }

    //a deterministic linear congruential generator so we don't need to pull in an rng crate
    struct Lcg(u64);
    impl Lcg {
        fn next_u64(&mut self) -> u64 {
            //linear congruential step with the MMIX constants
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            self.0
        }
        fn unit_f64(&mut self) -> f64 {
            //keep the high 53 bits (the most well-distributed ones) and scale into [0, 1)
            (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
        }
    }

    //candidate queries must never miss a vertex the exact predicate accepts: assert superset against a brute-force scan over random arcs and caps
    #[test]
    fn candidate_queries_are_supersets_of_brute_force() {
        use bruhl::sphere::primitives::point_on_arc;
        let mut rng = Lcg(0xCAFE_F00D_BAAD_5EED);
        let mut g = Graph::new();
        let mut index = VertexIndex::new();
        let mut live: Vec<VertexId> = Vec::new();
        for _ in 0..600 {
            let lat = (rng.unit_f64() - 0.5) * std::f64::consts::PI;
            let lon = (rng.unit_f64() - 0.5) * 2.0 * std::f64::consts::PI;
            let id = g.add_vertex(lat_lon_to_unit(lat, lon));
            index.insert(id, g.vertex_position(id));
            live.push(id);
        }
        for _ in 0..200 {
            let rand_point = |rng: &mut Lcg| {
                lat_lon_to_unit(
                    (rng.unit_f64() - 0.5) * std::f64::consts::PI,
                    (rng.unit_f64() - 0.5) * 2.0 * std::f64::consts::PI,
                )
            };
            let a = rand_point(&mut rng);
            let radius = 0.001 + rng.unit_f64() * 0.2;
            //cap query: every vertex within radius of a must be among the candidates
            let cap: HashSet<VertexId> = index.candidates_in_cap(a, radius).into_iter().collect();
            for &v in &live {
                if spherical_distance(a, g.vertex_position(v)) <= radius {
                    assert!(cap.contains(&v), "cap candidates missed a vertex within the radius");
                }
            }
            //arc query: every vertex within radius of the arc a->b must be among the candidates (skip near-antipodal pairs, the arc is undefined)
            let b = rand_point(&mut rng);
            if bruhl::sphere::primitives::antipodal(a, b, 1e-6) {
                continue;
            }
            let tube: HashSet<VertexId> = index.candidates_near_arc(a, b, radius).into_iter().collect();
            for &v in &live {
                if point_on_arc(g.vertex_position(v), a, b, radius) {
                    assert!(tube.contains(&v), "arc candidates missed a vertex within the tube");
                }
            }
        }
    }

    //insert/remove vertices at random and assert the index agrees with a brute-force scan over the live set
    #[test]
    fn randomized_add_remove_stays_in_sync() {
        let mut rng = Lcg(0x1234_5678_9abc_def0); //fixed seed: a failure reproduces on rerun
        let mut g = Graph::new();
        let mut index = VertexIndex::new();
        let mut live: Vec<VertexId> = Vec::new(); //ground truth: the ids we expect the index to hold
        for _ in 0..4000 {
            //bias toward adding (0.6) so the live set grows over time; always add when empty so remove has a target
            let add = live.is_empty() || rng.unit_f64() < 0.6;
            if add {
                //a uniformly random lat/lon, covering the whole sphere
                let lat = (rng.unit_f64() - 0.5) * std::f64::consts::PI;
                let lon = (rng.unit_f64() - 0.5) * 2.0 * std::f64::consts::PI;
                let id = g.add_vertex(lat_lon_to_unit(lat, lon));
                index.insert(id, g.vertex_position(id));
                live.push(id);
            } else {
                //drop a random live vertex from both the graph and the index
                let i = (rng.next_u64() as usize) % live.len();
                let id = live.swap_remove(i);
                index.remove(id);
                g.remove_vertex(id).unwrap();
            }
            assert_eq!(index.len(), live.len()); //no entry leaked or double-counted
            //every 10% of steps, cross-check the nearest-neighbour answer against a brute-force scan
            if !live.is_empty() && rng.unit_f64() < 0.1 {
                let q = lat_lon_to_unit(
                    (rng.unit_f64() - 0.5) * std::f64::consts::PI,
                    (rng.unit_f64() - 0.5) * 2.0 * std::f64::consts::PI,
                );
                let (got_id, got_dist) = index.nearest(q).unwrap();
                //scan every live vertex and keep the closest
                let best = live
                    .iter()
                    .map(|&id| (id, spherical_distance(q, g.vertex_position(id))))
                    .min_by(|a, b| a.1.total_cmp(&b.1))
                    .unwrap();
                assert!(
                    (got_dist - best.1).abs() < 1e-9,
                    "nearest distance mismatch: index {got_dist}, brute force {}",
                    best.1
                );
                assert!(spherical_distance(q, g.vertex_position(got_id)) <= best.1 + 1e-9);
            }
        }
    }

    //drive the graph with random edits, applying its reported change set to an incremental EdgeIndex (exactly as the editor does), and assert that index always answers picks identically to a freshly rebuilt one over the live edges
    #[test]
    fn edge_index_incremental_matches_rebuild() {
        let mut rng = Lcg(0xED6E_1DEC_0FFE_E001);
        let mut g = Graph::new();
        //edits produce crossings without near-antipodal arcs
        for _ in 0..8 {
            let lat = (rng.unit_f64() - 0.5) * 1.0;
            let lon = (rng.unit_f64() - 0.5) * 1.0;
            g.add_vertex(lat_lon_to_unit(lat, lon));
        }
        let _ = g.take_change();
        let mut index = EdgeIndex::new();
        for step in 0..150 {
            let verts: Vec<_> = g.vertices.keys().collect();
            let edges: Vec<_> = g.edges.keys().collect();
            let roll = rng.unit_f64();
            if roll < 0.5 && verts.len() >= 2 {
                let a = verts[(rng.next_u64() as usize) % verts.len()];
                let b = verts[(rng.next_u64() as usize) % verts.len()];
                let _ = g.add_edge(a, b);
            } else if roll < 0.65 && !edges.is_empty() {
                let e = edges[(rng.next_u64() as usize) % edges.len()];
                let (v0, v1) = g.edge_vertices(e);
                let mid = (g.vertex_position(v0) + g.vertex_position(v1)).normalize();
                let _ = g.split_edge(e, mid);
            } else if !edges.is_empty() {
                let e = edges[(rng.next_u64() as usize) % edges.len()];
                g.remove_edge(e).unwrap();
            } else {
                continue;
            }
            //apply the change set incrementally, the same order the editor uses
            let change = g.take_change();
            for e in change.edges_removed {
                index.remove(e);
            }
            for e in change.edges_added {
                index.insert(&g, e);
            }
            //the incremental index must always hold exactly the live edge set
            let indexed: std::collections::HashSet<EdgeId> = index.samples.keys().copied().collect();
            let live: std::collections::HashSet<EdgeId> = g.edges.keys().collect();
            assert_eq!(indexed, live, "incremental edge index drifted from the live edge set");
            //periodically, confirm picks match a fresh rebuild at the same snapped distance
            if step % 5 == 0 {
                let mut fresh = EdgeIndex::new();
                fresh.rebuild(&g);
                for _ in 0..5 {
                    let q = lat_lon_to_unit((rng.unit_f64() - 0.5) * 1.2, (rng.unit_f64() - 0.5) * 1.2);
                    let di = index.pick(&g, q, 0.1).map(|(_, p)| spherical_distance(q, p));
                    let df = fresh.pick(&g, q, 0.1).map(|(_, p)| spherical_distance(q, p));
                    match (di, df) {
                        (Some(a), Some(b)) => assert!((a - b).abs() < 1e-9, "pick distance mismatch: incremental {a}, rebuilt {b}"),
                        (None, None) => {}
                        _ => panic!("incremental and rebuilt edge index disagree on whether anything is picked"),
                    }
                }
            }
        }
    }
}
