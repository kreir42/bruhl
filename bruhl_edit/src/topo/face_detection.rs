use crate::topo::graph::{Face, FaceId, Graph, HalfEdgeId, VertexId};
use bruhl::__private::geo::{azimuth_at_vertex, point_in_ring, point_in_spherical_polygon_eps, spherical_distance};
use glam::DVec3;
use std::collections::{HashMap, HashSet};

impl Graph {
    //recompute next pointers and face assignment from scratch after a topology change
    //at each vertex the outgoing half-edges are ordered by azimuth, clockwise from north. for an incoming half-edge h ending at v, the next boundary half-edge is the outgoing half-edge at v immediately clockwise from twin(h), i.e. the next-greater azimuth, wrapping around. this keeps each face's interior on its left, matching the convention of point_in_spherical_polygon. an edgeless graph is the single whole-sphere face
    //a face may be bounded by several disjoint cycles. cycles are merged into faces by a containment signature: a representative point just inside each cycle is tested against every cycle's ring via point_in_spherical_polygon. the resulting membership vector is constant across a face and distinct between faces, so cycles sharing a signature bound the same face
    pub(crate) fn detect_faces(&mut self) {
        let all: HashSet<VertexId> = self.vertices.keys().collect();
        self.recompute_next_local(&all);
        self.faces.clear();
        if self.half_edges.is_empty() {
            self.faces.insert(Face {
                boundaries: Vec::new(),
                label: None,
            });
            return;
        }
        //enumerate the next-cycles. each is a candidate boundary component
        let cycles = self.distinct_cycles(self.half_edges.keys().collect::<Vec<_>>());
        //each group of cycles sharing a containment signature bounds one face
        for group in self.group_cycles_by_signature(&cycles) {
            let face = self.faces.insert(Face {
                boundaries: Vec::new(),
                label: None,
            });
            for i in group {
                self.faces[face].boundaries.push(cycles[i][0]);
                for &h in &cycles[i] {
                    self.half_edges[h].face = face;
                }
            }
        }
    }

    //group cycles by containment signature: a probe just inside each cycle is tested against every cycle's ring; the resulting membership vector is constant across a face and distinct between faces, so cycles sharing a signature bound the same face. returns groups of indices into cycles, in first-seen order
    //a signature is kept as the rings whose side the probe is on differs from their far side, which is equal exactly when the full vectors are. a probe outside a ring's cap is on its far side without walking the ring, so a map of many small cycles (a coastline's islands) costs about one cap test per pair of cycles rather than a walk of every ring per cycle
    pub(crate) fn group_cycles_by_signature(&self, cycles: &[Vec<HalfEdgeId>]) -> Vec<Vec<usize>> {
        let offset = self.probe_offset();
        let rings: Vec<ProbeRing> = cycles.iter().map(|c| ProbeRing::new(self, c, offset)).collect();
        let mut groups: Vec<Vec<usize>> = Vec::new();
        let mut by_signature: HashMap<Vec<u32>, usize> = HashMap::new();
        for (i, cycle) in cycles.iter().enumerate() {
            let probe = self.interior_probe(cycle[0]);
            let signature: Vec<u32> = (0..rings.len() as u32)
                .filter(|&j| rings[j as usize].differs_from_far(probe, offset))
                .collect();
            let g = *by_signature.entry(signature).or_insert_with(|| {
                groups.push(Vec::new());
                groups.len() - 1
            });
            groups[g].push(i);
        }
        groups
    }

    //walk the next-cycle starting at start, yielding its member half-edges in order
    pub fn cycle(&self, start: HalfEdgeId) -> impl Iterator<Item = HalfEdgeId> + '_ {
        std::iter::successors(Some(start), move |&h| Some(self.half_edges[h].next).filter(|&n| n != start))
    }

    //the member half-edges of the next-cycle starting at start, in order
    pub(crate) fn collect_cycle(&self, start: HalfEdgeId) -> Vec<HalfEdgeId> {
        self.cycle(start).collect()
    }

    //walk every distinct next-cycle reachable from seeds, in seed order, skipping dead or already-visited seeds. each cycle's members start at its seed
    pub(crate) fn distinct_cycles(&self, seeds: impl IntoIterator<Item = HalfEdgeId>) -> Vec<Vec<HalfEdgeId>> {
        let mut visited: HashSet<HalfEdgeId> = HashSet::new();
        let mut cycles: Vec<Vec<HalfEdgeId>> = Vec::new();
        for s in seeds {
            if !self.half_edges.contains_key(s) || visited.contains(&s) {
                continue;
            }
            let members = self.collect_cycle(s);
            visited.extend(&members);
            cycles.push(members);
        }
        cycles
    }

    //return the predecessor of h in its next-cycle: the half-edge whose next is h
    pub(crate) fn cycle_pred(&self, h: HalfEdgeId) -> HalfEdgeId {
        let mut p = self.half_edges[h].next;
        while self.half_edges[p].next != h {
            p = self.half_edges[p].next;
        }
        p
    }

    //assign face to every next-cycle reachable from seeds, walking each once, and set face.boundaries to one representative per distinct cycle. dead or duplicate seeds are skipped. this repairs the boundary list (and reassigns half-edge -> face) of the one or two faces a local edit touches, without re-walking the whole graph
    pub(crate) fn rebuild_boundaries(&mut self, face: FaceId, seeds: impl IntoIterator<Item = HalfEdgeId>) {
        let cycles = self.distinct_cycles(seeds);
        for cycle in &cycles {
            for &h in cycle {
                self.half_edges[h].face = face;
            }
        }
        self.faces[face].boundaries = cycles.into_iter().map(|c| c[0]).collect();
    }

    //recompute "next" only for the half-edges whose target is an affected vertex: next(h) is fixed by the azimuth ordering of the outgoing fan at target(h), which is the only thing an edit at "affected" can change. it runs before "next" is linked at those vertices, so it gathers their fans by scanning every half-edge
    pub(crate) fn recompute_next_local(&mut self, affected: &HashSet<VertexId>) {
        let mut fans: HashMap<VertexId, Vec<(f64, HalfEdgeId)>> = HashMap::new();
        for (id, he) in self.half_edges.iter() {
            if affected.contains(&he.origin) {
                let target = self.half_edges[he.twin].origin;
                let az = azimuth_at_vertex(self.vertex_position(he.origin), self.vertex_position(target));
                fans.entry(he.origin).or_default().push((az, id));
            }
        }
        //sort fans by azimuth
        for fan in fans.values_mut() {
            fan.sort_by(|a, b| a.0.total_cmp(&b.0));
        }
        for fan in fans.values() {
            let n = fan.len();
            for i in 0..n {
                //the half-edge arriving along twin(fan[i]) continues onto the outgoing half-edge next clockwise
                let twin = self.half_edges[fan[i].1].twin;
                self.half_edges[twin].next = fan[(i + 1) % n].1;
            }
        }
    }

    //return the ring of vertex positions of the cycle starting at start, in order
    pub(crate) fn cycle_ring(&self, start: HalfEdgeId) -> Vec<DVec3> {
        self.cycle(start).map(|h| self.vertex_position(self.half_edges[h].origin)).collect()
    }

    //return the boundary cycles of a face, one ring of vertex positions per cycle
    pub fn face_rings(&self, f: FaceId) -> Vec<Vec<DVec3>> {
        self.faces[f].boundaries.iter().map(|&start| self.cycle_ring(start)).collect()
    }

    //return the id of the face containing point p. each (area-enclosing) boundary cycle is oriented with its face's interior on the left, so p is in a face iff it lies inside every such cycle. faces partition the sphere, so exactly one matches (behavior is unspecified for p exactly on a boundary)
    pub fn face_at(&self, p: DVec3) -> FaceId {
        if self.half_edges.is_empty() {
            return self.faces.keys().next().expect("graph always has at least the whole-sphere face");
        }
        for (fid, face) in self.faces.iter() {
            if !face.boundaries.is_empty()
                && face
                    .boundaries
                    .iter()
                    .all(|&start| self.cycle_is_filament(start) || point_in_spherical_polygon_eps(p, &self.cycle_ring(start), self.probe_offset()))
            {
                return fid;
            }
        }
        panic!("face_at found no containing face; p may lie on a boundary");
    }

    //returns true if the boundary cycle starting at start is a filament: a dangling chain (or tree of edges) that encloses no area. such a cycle traverses each of its edges in both directions, so every member half-edge's twin is also a member
    fn cycle_is_filament(&self, start: HalfEdgeId) -> bool {
        let members: HashSet<HalfEdgeId> = self.cycle(start).collect();
        members.iter().all(|&h| members.contains(&self.half_edges[h].twin))
    }

    //a unit vector probe_offset to the left of half-edge h's arc, just inside the face h bounds. the offset is a quarter of the feature size, so it always lands inside the (>= epsilon wide) face
    pub(crate) fn interior_probe(&self, h: HalfEdgeId) -> DVec3 {
        //TODO? debug_assert h edgepoints are well-defined?
        let a = self.vertex_position(self.half_edges[h].origin);
        let b = self.vertex_position(self.half_edges[self.half_edges[h].twin].origin);
        let left_dir = a.cross(b).normalize(); //a x b points to the left of the directed arc a->b
        let mid = (a + b).normalize();
        let (sin_off, cos_off) = self.probe_offset().sin_cos();
        mid * cos_off + left_dir * sin_off
    }
}

//a cycle's ring prepared for many containment tests: its filament edges found once, and, when its vertices fit in a cap under a hemisphere, that cap. such a cap is convex, so it holds the ring's arcs, and every point outside it is on the ring's far side, the side its center's antipode is on
struct ProbeRing {
    points: Vec<DVec3>,
    filament: Vec<bool>,       //per edge from points[i]: its reverse is in the ring too
    cap: Option<(DVec3, f64)>, //center, and the least dot product with it of a point inside
    far: bool,                 //whether points outside the cap are inside the ring; false without a cap
}

impl ProbeRing {
    fn new(graph: &Graph, cycle: &[HalfEdgeId], offset: f64) -> Self {
        let members: HashSet<HalfEdgeId> = cycle.iter().copied().collect();
        let points: Vec<DVec3> = cycle.iter().map(|&h| graph.vertex_position(graph.half_edges[h].origin)).collect();
        let filament = cycle.iter().map(|&h| members.contains(&graph.half_edges[h].twin)).collect();
        let sum: DVec3 = points.iter().copied().sum();
        let cap = (sum.length() > 1e-9).then(|| sum.normalize()).and_then(|center| {
            let radius = points.iter().map(|&p| spherical_distance(center, p)).fold(0.0, f64::max) + offset; //padded, so rounding can't drop a point near the boundary
            (radius < std::f64::consts::FRAC_PI_2).then_some((center, radius.cos()))
        });
        let mut ring = Self {
            points,
            filament,
            cap: None,
            far: false,
        };
        if let Some((center, _)) = cap {
            ring.far = ring.walk(-center, offset);
            ring.cap = cap;
        }
        ring
    }

    fn walk(&self, p: DVec3, offset: f64) -> bool {
        point_in_ring(p, &self.points, |i| self.filament[i], offset)
    }

    //whether p's side of the ring differs from its far side
    fn differs_from_far(&self, p: DVec3, offset: f64) -> bool {
        match self.cap {
            Some((center, min_dot)) if p.dot(center) < min_dot => false,
            _ => self.walk(p, offset) != self.far,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::topo::graph::FaceId;
    use bruhl::__private::geo::lat_lon_to_unit;

    //a small triangle around the +X cap
    fn triangle() -> Graph {
        let mut g = Graph::new();
        let a = g.add_vertex(lat_lon_to_unit(0.1, 0.0));
        let b = g.add_vertex(lat_lon_to_unit(-0.05, -0.05));
        let c = g.add_vertex(lat_lon_to_unit(-0.05, 0.05));
        g.add_edge(a, b).unwrap();
        g.add_edge(b, c).unwrap();
        g.add_edge(c, a).unwrap();
        g
    }

    //add a small triangle of angular half-extent size centered on (clat, clon). the three edges close one cycle
    fn add_triangle(g: &mut Graph, clat: f64, clon: f64, size: f64) {
        let a = g.add_vertex(lat_lon_to_unit(clat + size, clon));
        let b = g.add_vertex(lat_lon_to_unit(clat - 0.5 * size, clon - 0.9 * size));
        let c = g.add_vertex(lat_lon_to_unit(clat - 0.5 * size, clon + 0.9 * size));
        g.add_edge(a, b).unwrap();
        g.add_edge(b, c).unwrap();
        g.add_edge(c, a).unwrap();
    }

    #[test]
    fn triangle_yields_two_faces() {
        let g = triangle();
        assert_eq!(g.half_edges.len(), 6);
        assert_eq!(g.face_count(), 2, "a triangle splits the sphere into an inside and an outside");
    }

    #[test]
    fn triangle_faces_are_labelable() {
        let mut g = triangle();
        let inside = g.add_label("inside");
        let outside = g.add_label("outside");
        let faces: Vec<FaceId> = g.faces.keys().collect();
        assert_eq!(faces.len(), 2);
        g.set_face_label(faces[0], Some(inside)).unwrap();
        g.set_face_label(faces[1], Some(outside)).unwrap();
        assert_eq!(g.faces[faces[0]].label, Some(inside));
        assert_eq!(g.faces[faces[1]].label, Some(outside));
    }

    #[test]
    fn half_edge_structure_is_consistent() {
        let g = triangle();
        for (id, he) in g.half_edges.iter() {
            assert_eq!(g.half_edges[he.twin].twin, id); //twin involution
            assert_eq!(g.half_edges[he.next].face, he.face); //next stays on the same face
            assert!(g.faces.contains_key(he.face)); //every half-edge belongs to a real face
        }
    }

    #[test]
    fn every_face_cycle_closes() {
        let g = triangle();
        for (fid, face) in g.faces.iter() {
            assert_eq!(face.boundaries.len(), 1, "a triangle's faces are each a single cycle");
            let start = face.boundaries[0];
            let mut h = start;
            let mut steps = 0;
            loop {
                assert_eq!(g.half_edges[h].face, fid);
                h = g.half_edges[h].next;
                steps += 1;
                assert!(steps <= g.half_edges.len(), "next-cycle did not close");
                if h == start {
                    break;
                }
            }
            assert_eq!(steps, 3); //each triangle face is a 3-cycle
        }
    }

    #[test]
    fn single_edge_is_one_face() {
        let mut g = Graph::new();
        let a = g.add_vertex(lat_lon_to_unit(0.0, 0.0));
        let b = g.add_vertex(lat_lon_to_unit(0.0, 0.1));
        g.add_edge(a, b).unwrap();
        assert_eq!(g.face_count(), 1);
        //the single face's boundary walks both half-edges and returns
        let start = g.faces.values().next().unwrap().boundaries[0];
        let mut h = start;
        let mut steps = 0;
        loop {
            h = g.half_edges[h].next;
            steps += 1;
            if h == start {
                break;
            }
        }
        assert_eq!(steps, 2);
    }

    #[test]
    fn open_path_of_two_edges_is_one_face() {
        //a-b-c with no closing edge: a dangling path, still one face
        let mut g = Graph::new();
        let a = g.add_vertex(lat_lon_to_unit(0.0, -0.1));
        let b = g.add_vertex(lat_lon_to_unit(0.0, 0.0));
        let c = g.add_vertex(lat_lon_to_unit(0.1, 0.1));
        g.add_edge(a, b).unwrap();
        g.add_edge(b, c).unwrap();
        assert_eq!(g.half_edges.len(), 4);
        assert_eq!(g.face_count(), 1);
    }

    #[test]
    fn removing_a_triangle_edge_remerges_to_one_face() {
        let mut g = Graph::new();
        let a = g.add_vertex(lat_lon_to_unit(0.1, 0.0));
        let b = g.add_vertex(lat_lon_to_unit(-0.05, -0.05));
        let c = g.add_vertex(lat_lon_to_unit(-0.05, 0.05));
        g.add_edge(a, b).unwrap();
        g.add_edge(b, c).unwrap();
        let closing = g.add_edge(c, a).unwrap();
        assert_eq!(g.face_count(), 2);
        g.remove_edge(closing).unwrap();
        assert_eq!(g.face_count(), 1, "reopening the triangle merges the two faces back into one");
    }

    #[test]
    fn nested_triangles_yield_a_face_with_a_hole() {
        //a big triangle with a small one strictly inside it
        let mut g = Graph::new();
        add_triangle(&mut g, 0.0, 0.0, 0.3);
        add_triangle(&mut g, 0.0, 0.0, 0.05);
        assert_eq!(g.half_edges.len(), 12);
        assert_eq!(
            g.face_count(),
            3,
            "two nested rings split the sphere into inner disk, annulus, and outer region"
        );
        //exactly one face is bounded by two cycles (the outer ring and the hole); the other two are bounded by single cycles
        let mut two_cycle_faces = 0;
        for face in g.faces.values() {
            assert!(matches!(face.boundaries.len(), 1 | 2), "a face here is bounded by one or two cycles");
            if face.boundaries.len() == 2 {
                two_cycle_faces += 1;
            }
        }
        assert_eq!(two_cycle_faces, 1, "the annulus is the single face bounded by two cycles");
    }

    #[test]
    fn disconnected_triangles_share_one_exterior_face() {
        //two triangles far apart (near +X and near -X): two interior facess plus the single shared exterior
        let mut g = Graph::new();
        add_triangle(&mut g, 0.0, 0.0, 0.1);
        add_triangle(&mut g, 0.0, std::f64::consts::PI, 0.1);
        assert_eq!(g.face_count(), 3, "two disconnected triangles share one exterior face");
        let mut two_cycle_faces = 0;
        for face in g.faces.values() {
            if face.boundaries.len() == 2 {
                two_cycle_faces += 1;
            }
        }
        assert_eq!(two_cycle_faces, 1, "the shared exterior is bounded by one cycle around each triangle");
    }

    #[test]
    fn face_at_picks_inside_and_exterior_of_a_triangle() {
        let g = triangle(); //small triangle around +X
        let inside = lat_lon_to_unit(0.0, 0.0); //center of the +X cap, inside the triangle
        let outside = DVec3::new(-1.0, 0.0, 0.0); //antipode, in the exterior face
        let f_in = g.face_at(inside);
        let f_out = g.face_at(outside);
        assert_ne!(f_in, f_out, "the cap interior and the antipode are in different faces");
        //the inside face is the 3-cycle bounded face; the exterior is the other one
        assert_eq!(g.faces[f_in].boundaries.len(), 1);
        assert_eq!(g.faces[f_out].boundaries.len(), 1);
    }

    #[test]
    fn face_at_distinguishes_disk_annulus_and_exterior_with_a_hole() {
        let mut g = Graph::new();
        add_triangle(&mut g, 0.0, 0.0, 0.3); //big ring
        add_triangle(&mut g, 0.0, 0.0, 0.05); //small ring strictly inside
        let disk = g.face_at(lat_lon_to_unit(0.0, 0.0)); //inside the small triangle
        let annulus = g.face_at(lat_lon_to_unit(0.1, 0.0)); //between the two rings
        let exterior = g.face_at(DVec3::new(-1.0, 0.0, 0.0)); //far outside both
        assert_ne!(disk, annulus);
        assert_ne!(annulus, exterior);
        assert_ne!(disk, exterior);
        assert_eq!(g.faces[annulus].boundaries.len(), 2, "the annulus is the face with a hole");
    }

    #[test]
    fn face_at_classifies_a_greater_than_hemisphere_face() {
        //one small triangle near +X. its exterior face covers most of the sphere, including both poles
        let mut g = Graph::new();
        add_triangle(&mut g, 0.0, 0.0, 0.1);
        let island = g.face_at(lat_lon_to_unit(0.0, 0.0)); //inside the small triangle
        let north = g.face_at(DVec3::new(0.0, 1.0, 0.0));
        let south = g.face_at(DVec3::new(0.0, -1.0, 0.0));
        let antipode = g.face_at(DVec3::new(-1.0, 0.0, 0.0));
        assert_eq!(north, south, "both poles lie in the same >hemisphere exterior face");
        assert_eq!(north, antipode);
        assert_ne!(island, north, "the island interior is a different face from its exterior");
    }

    #[test]
    fn merged_faces_keep_consistent_half_edge_pointers() {
        //every half-edge of a multi-cycle face must point at a live face, and next must stay within it
        let mut g = Graph::new();
        add_triangle(&mut g, 0.0, 0.0, 0.3);
        add_triangle(&mut g, 0.0, 0.0, 0.05);
        for (id, he) in g.half_edges.iter() {
            assert!(g.faces.contains_key(he.face));
            assert_eq!(g.half_edges[he.next].face, he.face, "next stays on the same face");
            assert_eq!(g.half_edges[he.twin].twin, id, "twin involution");
        }
        //each cycle listed in a face's boundaries actually belongs to that face
        for (fid, face) in g.faces.iter() {
            for &start in &face.boundaries {
                assert_eq!(g.half_edges[start].face, fid);
            }
        }
    }

    //a deterministic linear congruential generator so we don't need an rng crate
    struct Lcg(u64);
    impl Lcg {
        fn next_u64(&mut self) -> u64 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            self.0
        }
        fn unit_f64(&mut self) -> f64 {
            (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
        }
    }

    //return set of faces, each a set of HalfEdfeIds
    fn partition(g: &Graph) -> std::collections::BTreeSet<std::collections::BTreeSet<HalfEdgeId>> {
        let mut by_face: HashMap<FaceId, std::collections::BTreeSet<HalfEdgeId>> = HashMap::new();
        for (id, he) in g.half_edges.iter() {
            by_face.entry(he.face).or_default().insert(id);
        }
        by_face.into_values().collect()
    }

    //structural invariants the incremental update must preserve regardless of geometry
    fn assert_structurally_valid(g: &Graph) {
        for (id, he) in g.half_edges.iter() {
            assert!(g.faces.contains_key(he.face), "half-edge points at a removed face");
            assert_eq!(g.half_edges[he.next].face, he.face, "next leaves the face");
            assert_eq!(g.half_edges[he.twin].twin, id, "twin is not involutive");
        }
        let referenced: HashSet<FaceId> = g.half_edges.values().map(|he| he.face).collect();
        if g.half_edges.is_empty() {
            assert_eq!(g.face_count(), 1, "an edgeless graph is the single whole-sphere face");
        } else {
            assert_eq!(referenced.len(), g.face_count(), "a face was orphaned (left with no half-edges)");
        }
        for (fid, face) in g.faces.iter() {
            for &start in &face.boundaries {
                assert_eq!(g.half_edges[start].face, fid, "a boundary cycle does not belong to its face");
            }
        }
    }

    //helper: the incremental face grouping (which cycles share a face id) must equal a from-scratch detect_faces. groups each graph's next-cycles by face id, as a set of sets of cycles
    fn assert_partition_matches_full(g: &Graph) {
        type Grouping = std::collections::BTreeSet<std::collections::BTreeSet<Vec<HalfEdgeId>>>;
        fn grouping(g: &Graph) -> Grouping {
            let mut by_face: HashMap<FaceId, std::collections::BTreeSet<Vec<HalfEdgeId>>> = HashMap::new();
            let mut seen: HashSet<HalfEdgeId> = HashSet::new();
            for start in g.half_edges.keys() {
                if seen.contains(&start) {
                    continue;
                }
                let mut cyc = g.collect_cycle(start);
                for &h in &cyc {
                    seen.insert(h);
                }
                cyc.sort();
                by_face.entry(g.half_edges[start].face).or_default().insert(cyc);
            }
            by_face.into_values().collect()
        }
        let mut full = g.clone();
        full.detect_faces();
        assert_eq!(grouping(g), grouping(&full), "incremental face grouping drifted from a full recompute");
    }

    //test random edits over a cap-bounded pool
    #[test]
    fn incremental_faces_stay_structurally_valid_over_random_edits() {
        let mut rng = Lcg(0xDEAD_BEEF_1234_5678); //fixed seed: a failure reproduces on rerun
        let mut g = Graph::new();
        for _ in 0..7 {
            let lat = (rng.unit_f64() - 0.5) * 1.0;
            let lon = (rng.unit_f64() - 0.5) * 1.0;
            g.add_vertex(lat_lon_to_unit(lat, lon));
        }
        for _ in 0..200 {
            let verts: Vec<_> = g.vertices.keys().collect();
            let edges: Vec<_> = g.edges.keys().collect();
            let roll = rng.unit_f64();
            if roll < 0.5 && verts.len() >= 2 {
                let a = verts[(rng.next_u64() as usize) % verts.len()];
                let b = verts[(rng.next_u64() as usize) % verts.len()];
                let _ = g.add_edge(a, b);
            } else if roll < 0.7 && !edges.is_empty() {
                let e = edges[(rng.next_u64() as usize) % edges.len()];
                let (v0, v1) = g.edge_vertices(e);
                let mid = (g.vertex_position(v0) + g.vertex_position(v1)).normalize();
                let _ = g.split_edge(e, mid);
            } else if !edges.is_empty() {
                let e = edges[(rng.next_u64() as usize) % edges.len()];
                g.remove_edge(e).unwrap();
            }
            let _ = g.take_change();
            assert_structurally_valid(&g);
            assert_partition_matches_full(&g); //incremental face grouping must never drift from a from-scratch recompute
        }
    }

    //the incremental update must agree exactly with a detect_faces from scratch
    #[test]
    fn incremental_matches_full_recompute_on_curated_scenes() {
        fn check(g: &Graph, scene: &str) {
            let mut full = g.clone();
            full.detect_faces();
            assert_eq!(g.face_count(), full.face_count(), "face count diverged after {scene}");
            assert_eq!(partition(g), partition(&full), "partition diverged after {scene}");
        }
        let mut g = Graph::new();
        add_triangle(&mut g, 0.0, 0.0, 0.3); //a triangle: inside + outside
        check(&g, "outer triangle");
        //split one of the big triangle's edges at its midpoint (only big-triangle edges exist, so any is clean)
        let edge = g.edges.keys().next().unwrap();
        let (v0, v1) = g.edge_vertices(edge);
        let mid = (g.vertex_position(v0) + g.vertex_position(v1)).normalize();
        g.split_edge(edge, mid).unwrap();
        check(&g, "split edge");
        add_triangle(&mut g, 0.0, 0.0, 0.05); //a smaller one strictly inside: disk + annulus + exterior
        check(&g, "nested triangle (hole)");
        add_triangle(&mut g, 0.0, std::f64::consts::PI, 0.1); //a disconnected triangle near -X: shared exterior, two rings
        check(&g, "disconnected triangle");
        add_chain(&mut g, 0.5, 0.0, 3); //a dangling chain (filament) in the exterior
        check(&g, "dangling chain");
        //a chord clean through the big triangle at lat 0.15 crossing the two upper sides well away from any vertex and deriving two crossing vertices
        let l = g.add_vertex(lat_lon_to_unit(0.15, -0.5));
        let r = g.add_vertex(lat_lon_to_unit(0.15, 0.5));
        g.add_edge(l, r).unwrap();
        check(&g, "crossing chord");
    }

    //add a dangling chain v0-v1-...-vk along a meridian segment near (clat, clon)
    fn add_chain(g: &mut Graph, clat: f64, clon: f64, segments: usize) {
        let mut prev = g.add_vertex(lat_lon_to_unit(clat, clon));
        for i in 1..=segments {
            let next = g.add_vertex(lat_lon_to_unit(clat + 0.02 * i as f64, clon));
            g.add_edge(prev, next).unwrap();
            prev = next;
        }
    }

    #[test]
    fn face_at_picks_the_only_face_around_a_dangling_chain() {
        //a single dangling edge encloses no area: the whole sphere is one face, and every point picks it without panicking
        let mut g = Graph::new();
        add_chain(&mut g, 0.0, 0.0, 1);
        assert_eq!(g.face_count(), 1);
        let f1 = g.face_at(lat_lon_to_unit(0.5, 0.5));
        let f2 = g.face_at(DVec3::new(-1.0, 0.0, 0.0));
        assert_eq!(f1, f2, "a dangling edge leaves a single whole-sphere face");
    }

    #[test]
    fn face_at_picks_the_face_surrounding_a_dangling_chain_outside_a_triangle() {
        //a triangle near +X plus a disconnected chain in its exterior. the exterior face is bounded by the triangle's outer ring and the dangling filament; picking a point in that exterior must not panic
        let mut g = triangle();
        add_chain(&mut g, 0.5, 0.0, 1);
        assert_eq!(g.face_count(), 2);
        let inside = g.face_at(lat_lon_to_unit(0.0, 0.0));
        let exterior = g.face_at(DVec3::new(-1.0, 0.0, 0.0));
        assert_ne!(
            inside, exterior,
            "the cap interior and the chain-surrounding exterior are different faces"
        );
    }

    #[test]
    fn face_at_picks_a_triangle_interior_containing_a_dangling_chain() {
        //a disconnected chain strictly inside the triangle. the interior face is bounded by the inner ring and the filament; picking a point inside (off the chain) must not panic
        let mut g = triangle();
        let a = g.add_vertex(lat_lon_to_unit(-0.02, 0.0));
        let b = g.add_vertex(lat_lon_to_unit(0.02, 0.0));
        g.add_edge(a, b).unwrap();
        assert_eq!(g.face_count(), 2);
        let interior = g.face_at(lat_lon_to_unit(0.0, 0.02)); //inside the triangle, beside the chain
        let exterior = g.face_at(DVec3::new(-1.0, 0.0, 0.0));
        assert_ne!(interior, exterior);
    }

    #[test]
    fn face_at_handles_a_multi_edge_dangling_chain() {
        //a longer chain a-b-c-d in the exterior of a triangle; still a single zero-area filament cycle
        let mut g = triangle();
        add_chain(&mut g, 0.5, 0.0, 3);
        assert_eq!(g.face_count(), 2);
        let interior = g.face_at(lat_lon_to_unit(0.0, 0.0));
        let exterior = g.face_at(DVec3::new(-1.0, 0.0, 0.0));
        assert_ne!(interior, exterior);
    }

    //a filament whose spur shares a vertex with a real area-ring (here: a dangling edge running from inside a rectangle, out through its top edge, to a point outside) makes a single boundary cycle that mixes area edges and a spur traversed both ways. face_at and point_in_spherical_polygon must still partition the sphere: every point lies in exactly one face. (regression: the reference-point heuristic used to pick a spur edge, whose right side is interior, inverting parity in a band ~90 deg away and leaving those points in no face)
    #[test]
    fn face_at_partitions_with_a_filament_through_a_ring() {
        let mut g = Graph::new();
        //rectangle in the north hemisphere near +X
        let nw = g.add_vertex(lat_lon_to_unit(0.6, -0.1));
        let ne = g.add_vertex(lat_lon_to_unit(0.6, 0.1));
        let se = g.add_vertex(lat_lon_to_unit(0.4, 0.1));
        let sw = g.add_vertex(lat_lon_to_unit(0.4, -0.1));
        g.add_edge(nw, ne).unwrap();
        g.add_edge(ne, se).unwrap();
        g.add_edge(se, sw).unwrap();
        g.add_edge(sw, nw).unwrap();
        assert_eq!(g.face_count(), 2, "rectangle: inside + outside");
        //a dangling edge from inside the rectangle to outside (north), crossing the top edge nw-ne
        let inside = g.add_vertex(lat_lon_to_unit(0.5, 0.0));
        let outside = g.add_vertex(lat_lon_to_unit(0.7, 0.0));
        g.add_edge(inside, outside).unwrap();
        assert_eq!(g.face_count(), 2, "a spur through the boundary encloses no new area");
        //the incremental update must still agree with a from-scratch recompute
        let mut full = g.clone();
        full.detect_faces();
        assert_eq!(partition(&g), partition(&full), "partition diverged from full recompute");
        //every point of the sphere lies in exactly one face (no panics, no double counting)
        for i in 0..60 {
            for j in 0..120 {
                let lat = -1.5 + 3.0 * (i as f64) / 59.0;
                let lon = -std::f64::consts::PI + std::f64::consts::TAU * (j as f64) / 120.0;
                let p = lat_lon_to_unit(lat, lon);
                let containing = g
                    .faces
                    .iter()
                    .filter(|(_, face)| {
                        !face.boundaries.is_empty()
                            && face
                                .boundaries
                                .iter()
                                .all(|&s| g.cycle_is_filament(s) || point_in_spherical_polygon_eps(p, &g.cycle_ring(s), g.probe_offset()))
                    })
                    .count();
                assert_eq!(containing, 1, "point at lat={lat:.3} lon={lon:.3} lies in {containing} faces, expected 1");
            }
        }
    }

    #[test]
    fn face_at_handles_a_tree_of_dangling_edges() {
        //a star a-b, a-c, a-d, a-e in the exterior of a triangle: a tree of edges, one filament cycle
        let mut g = triangle();
        let a = g.add_vertex(lat_lon_to_unit(0.5, 0.0));
        let b = g.add_vertex(lat_lon_to_unit(0.55, 0.0));
        let c = g.add_vertex(lat_lon_to_unit(0.45, 0.0));
        let d = g.add_vertex(lat_lon_to_unit(0.5, 0.05));
        let e = g.add_vertex(lat_lon_to_unit(0.5, -0.05));
        g.add_edge(a, b).unwrap();
        g.add_edge(a, c).unwrap();
        g.add_edge(a, d).unwrap();
        g.add_edge(a, e).unwrap();
        assert_eq!(g.face_count(), 2);
        let interior = g.face_at(lat_lon_to_unit(0.0, 0.0));
        let exterior = g.face_at(DVec3::new(-1.0, 0.0, 0.0));
        assert_ne!(interior, exterior);
    }
}
