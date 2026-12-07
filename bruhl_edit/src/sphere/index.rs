use crate::topo::graph::VertexId;
use bruhl::__private::geo::{antipodal, slerp, spherical_distance};
use glam::DVec3;
use kiddo::{ImmutableKdTree, SquaredEuclidean};
use slotmap::SecondaryMap;
use std::{collections::HashSet, f64::consts::PI, num::NonZero};

//3D k-d tree over vertex positions, kept in sync with the graph's set of vertices
//euclidean distance on unit vectors is monotonic with angular distance, so nearest-neighbor and radius queries correspond to the spherical ones
//the tree is immutable because kiddo's mutable tree panics when a full bucket shares one coordinate, which any lat/lon-aligned data does. edits since the last build sit beside it: stale marks the tree's outdated entries and recent lists the vertices queries scan directly, until enough edits accumulate to rebuild
#[derive(Clone, Debug)]
pub struct VertexIndex {
    positions: SecondaryMap<VertexId, DVec3>, //every indexed vertex
    tree: ImmutableKdTree<f64, 3>,
    tree_ids: Vec<VertexId>,  //per tree point, its vertex
    stale: HashSet<VertexId>, //vertices whose tree entry was removed or moved since the build
    recent: Vec<VertexId>,    //vertices inserted or moved since the build, absent from the tree or stale in it
}

//return the euclidean distance squared between two unit vectors separated by angle radians
fn chord_sq_for_angle(angle: f64) -> f64 {
    2.0 - 2.0 * angle.cos()
}

//invert chord_sq_for_angle: recover the angular distance (radians) from a squared chord length. the asin form stays precise for the small distances these queries deal in
fn angle_from_chord_sq(chord_sq: f64) -> f64 {
    2.0 * (chord_sq.max(0.0).sqrt() * 0.5).min(1.0).asin()
}

const TUBE_STEP_RAD: f64 = 0.2; //ball-center spacing when covering an arc with candidate queries (<= ~16 queries for the longest legal arc)
const QUERY_SAFETY_RAD: f64 = 1e-9; //query-radius inflation so chord-conversion rounding can't drop a boundary hit; callers refine candidates exactly; TODO? depend on general delta?
const MIN_REBUILD_EDITS: usize = 64; //small indexes rebuild this rarely, since the direct scan costs next to nothing at this length

impl Default for VertexIndex {
    fn default() -> Self {
        Self {
            positions: SecondaryMap::new(),
            tree: ImmutableKdTree::new_from_slice(&[]),
            tree_ids: Vec::new(),
            stale: HashSet::new(),
            recent: Vec::new(),
        }
    }
}

impl VertexIndex {
    pub fn new() -> Self {
        Self::default()
    }

    //build an index holding exactly these vertices
    pub fn from_entries(entries: impl IntoIterator<Item = (VertexId, DVec3)>) -> Self {
        let mut index = Self::default();
        index.positions.extend(entries);
        index.rebuild();
        index
    }

    pub fn len(&self) -> usize {
        self.positions.len()
    }

    pub fn is_empty(&self) -> bool {
        self.positions.is_empty()
    }

    //the position a vertex was indexed at
    pub fn position(&self, id: VertexId) -> Option<DVec3> {
        self.positions.get(id).copied()
    }

    fn rebuild(&mut self) {
        let points: Vec<[f64; 3]> = self.positions.values().map(|p| p.to_array()).collect();
        self.tree = ImmutableKdTree::new_from_slice(&points);
        self.tree_ids = self.positions.keys().collect();
        self.stale.clear();
        self.recent.clear();
    }

    //√n edits between O(n log n) rebuilds keeps both the amortized rebuild and the direct scan at about √n per operation
    fn rebuild_if_due(&mut self) {
        let edits = self.stale.len() + self.recent.len();
        if edits > MIN_REBUILD_EDITS.max(self.len().isqrt()) {
            self.rebuild();
        }
    }

    //index a vertex at pos
    pub fn insert(&mut self, id: VertexId, pos: DVec3) {
        //TODO? debug_assert pos unit vector?
        let previous = self.positions.insert(id, pos);
        debug_assert!(previous.is_none(), "vertex is already indexed");
        self.recent.push(id);
        self.rebuild_if_due();
    }

    //drop a vertex from the index. pos must be the position the vertex was indexed at, which catches a regular vertex that moved without an index update: the graph reads it before mutating
    pub fn remove(&mut self, id: VertexId, pos: DVec3) {
        let indexed = self.positions.remove(id);
        debug_assert_eq!(
            indexed,
            Some(pos),
            "removal position did not match the indexed one (vertex moved without an index update?)"
        );
        match self.recent.iter().position(|&r| r == id) {
            Some(i) => {
                self.recent.swap_remove(i);
            }
            None => {
                self.stale.insert(id);
            }
        }
        self.rebuild_if_due();
    }

    //move an already-indexed vertex from old_pos to new_pos
    pub fn update(&mut self, id: VertexId, old_pos: DVec3, new_pos: DVec3) {
        self.remove(id, old_pos);
        self.insert(id, new_pos);
    }

    //return nearest indexed vertex to p, with its angular distance in radians
    pub fn nearest(&self, p: DVec3) -> Option<(VertexId, f64)> {
        let closer = |a: &(VertexId, f64), b: &(VertexId, f64)| a.1.total_cmp(&b.1);
        //one more neighbor than there are stale entries guarantees a live one, if the tree holds any
        let k = NonZero::new(self.stale.len() + 1).unwrap();
        let in_tree = self
            .tree
            .nearest_n::<SquaredEuclidean>(&p.to_array(), k)
            .into_iter()
            .map(|nn| (self.tree_ids[nn.item as usize], nn.distance))
            .find(|(id, _)| !self.stale.contains(id));
        let in_recent = self.recent.iter().map(|&id| (id, self.positions[id].distance_squared(p))).min_by(closer);
        in_tree
            .into_iter()
            .chain(in_recent)
            .min_by(closer)
            .map(|(id, chord_sq)| (id, angle_from_chord_sq(chord_sq)))
    }

    //visit every indexed vertex within chord_sq of p, with its squared chord length
    fn for_each_within(&self, p: DVec3, chord_sq: f64, mut visit: impl FnMut(VertexId, f64)) {
        for nn in self.tree.within_unsorted::<SquaredEuclidean>(&p.to_array(), chord_sq) {
            let id = self.tree_ids[nn.item as usize];
            if !self.stale.contains(&id) {
                visit(id, nn.distance);
            }
        }
        for &id in &self.recent {
            let d = self.positions[id].distance_squared(p);
            if d <= chord_sq {
                visit(id, d);
            }
        }
    }

    //return all indexed vertices within radius_rad of p, paired with their angular distances, nearest first
    pub fn within_angular(&self, p: DVec3, radius_rad: f64) -> Vec<(VertexId, f64)> {
        let mut out = Vec::new();
        self.for_each_within(p, chord_sq_for_angle(radius_rad.clamp(0.0, PI)), |id, chord_sq| {
            out.push((id, angle_from_chord_sq(chord_sq)));
        });
        out.sort_by(|a, b| a.1.total_cmp(&b.1));
        out
    }

    //return a conservative superset of the indexed vertices within radius_rad of p, in no particular order
    pub fn candidates_in_cap(&self, p: DVec3, radius_rad: f64) -> Vec<VertexId> {
        let mut out = Vec::new();
        self.for_each_within(p, chord_sq_for_angle((radius_rad + QUERY_SAFETY_RAD).clamp(0.0, PI)), |id, _| {
            out.push(id)
        });
        out
    }

    //return a conservative superset of the indexed vertices within radius_rad of the shorter arc a->b, deduplicated, in no particular order
    //the arc is covered with balls of radius step/2 + radius_rad spaced step apart, so any point within radius_rad of the arc is within some ball
    pub fn candidates_near_arc(&self, a: DVec3, b: DVec3, radius_rad: f64) -> Vec<VertexId> {
        debug_assert!(!antipodal(a, b, 1e-9), "the arc between antipodal endpoints is undefined");
        let len = spherical_distance(a, b);
        let n = (len / TUBE_STEP_RAD).ceil().max(1.0) as usize;
        let step = len / n as f64;
        let chord_sq = chord_sq_for_angle((step * 0.5 + radius_rad + QUERY_SAFETY_RAD).min(PI));
        let mut seen: HashSet<VertexId> = HashSet::new();
        let mut out = Vec::new();
        for i in 0..n {
            self.for_each_within(slerp(a, b, (i as f64 + 0.5) / n as f64), chord_sq, |id, _| {
                if seen.insert(id) {
                    out.push(id);
                }
            });
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::topo::graph::Graph;
    use bruhl::__private::geo::lat_lon_to_unit;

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

    //a 5° lat/lon grid: each row shares one z, each pole collapses a whole row onto one point
    fn lat_lon_grid() -> Vec<DVec3> {
        let mut points = Vec::new();
        for lat in (-90..=90).step_by(5) {
            for lon in (-180..180).step_by(5) {
                points.push(lat_lon_to_unit((lat as f64).to_radians(), (lon as f64).to_radians()));
            }
        }
        points
    }

    #[test]
    fn graph_indexes_a_lat_lon_grid() {
        let mut g = Graph::new();
        let ids: Vec<VertexId> = lat_lon_grid().into_iter().map(|p| g.add_vertex(p)).collect();
        for &id in &ids {
            assert!(g.vertex_index().candidates_in_cap(g.vertex_position(id), 1e-9).contains(&id));
        }
        g.rebuild_vertex_index();
        assert_eq!(g.vertex_index().len(), ids.len());
        for &id in &ids {
            assert!(g.vertex_index().candidates_in_cap(g.vertex_position(id), 1e-9).contains(&id));
        }
    }

    #[test]
    fn coincident_vertices_are_all_indexed() {
        let mut g = Graph::new();
        let p = lat_lon_to_unit(0.3, 0.4);
        let ids: Vec<VertexId> = (0..500).map(|_| g.add_vertex(p)).collect();
        let hits: HashSet<VertexId> = g.vertex_index().candidates_in_cap(p, 1e-9).into_iter().collect();
        assert_eq!(hits, ids.iter().copied().collect());
    }

    //a bare index answers before its first rebuild, while the tree is still empty, and after every vertex in the tree has gone stale
    #[test]
    fn queries_cover_an_empty_tree_and_a_fully_stale_one() {
        let mut g = Graph::new();
        let (a, b) = (g.add_vertex(lat_lon_to_unit(0.0, 0.0)), g.add_vertex(lat_lon_to_unit(0.0, 0.1)));
        let mut index = VertexIndex::new();
        index.insert(a, g.vertex_position(a));
        assert_eq!(index.nearest(DVec3::Y).unwrap().0, a);

        let mut index = VertexIndex::from_entries([(a, g.vertex_position(a))]);
        index.remove(a, g.vertex_position(a));
        assert!(index.nearest(DVec3::X).is_none());
        assert!(index.within_angular(DVec3::X, 1.0).is_empty());
        index.insert(b, g.vertex_position(b));
        assert_eq!(index.nearest(DVec3::X).unwrap().0, b);
    }

    //insert, remove and move vertices over aligned positions, enough to cross many rebuilds, and assert every query agrees with a brute-force scan
    #[test]
    fn aligned_edits_match_brute_force_across_rebuilds() {
        let grid = lat_lon_grid();
        let mut rng = Lcg(0x0BAD_C0DE_F00D_D00D);
        let mut g = Graph::new();
        let mut index = VertexIndex::new();
        let mut live: Vec<(VertexId, DVec3)> = Vec::new();
        for _ in 0..6000 {
            let pos = grid[(rng.next_u64() >> 33) as usize % grid.len()];
            let roll = rng.unit_f64();
            if live.is_empty() || roll < 0.5 {
                let id = g.add_vertex(pos);
                index.insert(id, pos);
                live.push((id, pos));
            } else if roll < 0.7 {
                let (id, old) = live.swap_remove((rng.next_u64() >> 33) as usize % live.len());
                index.remove(id, old);
            } else {
                let i = (rng.next_u64() >> 33) as usize % live.len();
                index.update(live[i].0, live[i].1, pos);
                live[i].1 = pos;
            }
            assert_eq!(index.len(), live.len());
            if rng.unit_f64() < 0.1 && !live.is_empty() {
                let q = lat_lon_to_unit((rng.unit_f64() - 0.5) * PI, (rng.unit_f64() - 0.5) * 2.0 * PI);
                let radius = rng.unit_f64() * 0.5;
                let best = live.iter().map(|&(_, p)| spherical_distance(q, p)).min_by(f64::total_cmp).unwrap();
                let (_, got) = index.nearest(q).unwrap();
                assert!((got - best).abs() < 1e-9, "nearest {got} vs brute force {best}");
                let hits = index.within_angular(q, radius);
                assert!(hits.windows(2).all(|w| w[0].1 <= w[1].1), "within_angular must sort nearest first");
                let hits: HashSet<VertexId> = hits.into_iter().map(|(id, _)| id).collect();
                let cap: HashSet<VertexId> = index.candidates_in_cap(q, radius).into_iter().collect();
                for &(id, p) in &live {
                    let d = spherical_distance(q, p);
                    if (d - radius).abs() > 1e-9 {
                        assert_eq!(
                            hits.contains(&id),
                            d < radius,
                            "within_angular disagrees at distance {d}, radius {radius}"
                        );
                    }
                    if d < radius {
                        assert!(cap.contains(&id), "cap candidates missed a vertex within the radius");
                    }
                }
                let arc_end = lat_lon_to_unit((rng.unit_f64() - 0.5) * PI, (rng.unit_f64() - 0.5) * 2.0 * PI);
                if !antipodal(q, arc_end, 1e-6) {
                    let tube = index.candidates_near_arc(q, arc_end, radius);
                    assert_eq!(
                        tube.len(),
                        tube.iter().collect::<HashSet<_>>().len(),
                        "arc candidates must be deduplicated"
                    );
                    for &(id, p) in &live {
                        if bruhl::__private::geo::point_on_arc(p, q, arc_end, radius) {
                            assert!(tube.contains(&id), "arc candidates missed a vertex within the tube");
                        }
                    }
                }
            }
        }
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
        use bruhl::__private::geo::point_on_arc;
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
            if bruhl::__private::geo::antipodal(a, b, 1e-6) {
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
            //every 10% of steps, cross-check the nearest-neighbor answer against a brute-force scan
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
