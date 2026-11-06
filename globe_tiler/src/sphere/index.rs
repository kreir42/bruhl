use crate::topo::graph::VertexId;
use bruhl::geo::{antipodal, slerp, spherical_distance};
use glam::DVec3;
use kiddo::{KdTree, SquaredEuclidean};
use slotmap::{Key, KeyData};
use std::{collections::HashSet, f64::consts::PI};

//3D k-d tree over vertex positions, kept in sync with the graph's set of vertices
//euclidean distance on unit vectors is monotonic with angular distance, so nearest-neighbour and radius queries correspond to the spherical ones
//the tree is the sole copy of positions: removals/moves take the as-indexed position from the caller (the graph reads it before mutating), and queries recover angular distance from the squared chord length kiddo returns
#[derive(Clone, Debug, Default)]
pub struct VertexIndex {
    tree: KdTree<f64, 3>,
}

//return the euclidean distance squared between two unit vectors separated by angle radians
fn chord_sq_for_angle(angle: f64) -> f64 {
    2.0 - 2.0 * angle.cos()
}

//invert chord_sq_for_angle: recover the angular distance (radians) from a squared chord length kiddo returns. the asin form stays precise for the small distances these queries deal in
fn angle_from_chord_sq(chord_sq: f64) -> f64 {
    2.0 * (chord_sq.max(0.0).sqrt() * 0.5).min(1.0).asin()
}

const TUBE_STEP_RAD: f64 = 0.2; //ball-center spacing when covering an arc with candidate queries (<= ~16 queries for the longest legal arc)
const QUERY_SAFETY_RAD: f64 = 1e-9; //query-radius inflation so chord-conversion rounding can't drop a boundary hit; callers refine candidates exactly; TODO? depend on general delta?

impl VertexIndex {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn len(&self) -> usize {
        self.tree.size() as usize
    }

    pub fn is_empty(&self) -> bool {
        self.tree.size() == 0
    }

    pub fn clear(&mut self) {
        self.tree = KdTree::new();
    }

    //index a vertex at pos
    pub fn insert(&mut self, id: VertexId, pos: DVec3) {
        //TODO? debug_assert pos unit vector?
        self.tree.add(&[pos.x, pos.y, pos.z], id.data().as_ffi());
    }

    //drop a vertex from the index. pos must be the position the vertex was indexed at: kiddo locates the node by position, so the caller (the graph) reads it before mutating. for a derived vertex this means before any anchor moves
    pub fn remove(&mut self, id: VertexId, pos: DVec3) {
        let removed = self.tree.remove(&[pos.x, pos.y, pos.z], id.data().as_ffi());
        debug_assert_eq!(
            removed, 1,
            "removal position did not match the indexed one (vertex moved without an index update?)"
        );
    }

    //move an already-indexed vertex from old_pos to new_pos
    pub fn update(&mut self, id: VertexId, old_pos: DVec3, new_pos: DVec3) {
        self.remove(id, old_pos);
        self.insert(id, new_pos);
    }

    //return nearest indexed vertex to p, with its angular distance in radians
    pub fn nearest(&self, p: DVec3) -> Option<(VertexId, f64)> {
        if self.tree.size() == 0 {
            return None;
        }
        let nn = self.tree.nearest_one::<SquaredEuclidean>(&[p.x, p.y, p.z]);
        let id = VertexId::from(KeyData::from_ffi(nn.item));
        Some((id, angle_from_chord_sq(nn.distance)))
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
                (id, angle_from_chord_sq(nn.distance))
            })
            .collect()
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::topo::graph::Graph;
    use bruhl::geo::lat_lon_to_unit;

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
        index.remove(a, g.vertex_position(a));
        let (id, _) = index.nearest(lat_lon_to_unit(0.0, 0.0)).unwrap();
        assert_eq!(id, b, "after removing a, b is nearest");
        assert_eq!(index.len(), 1);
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
        use bruhl::geo::point_on_arc;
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
            if bruhl::geo::antipodal(a, b, 1e-6) {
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
                index.remove(id, g.vertex_position(id)); //read the position before the graph drops the vertex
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
}
