use crate::{
    sphere::primitives::{azimuth_at_vertex, point_in_spherical_polygon},
    topo::graph::{Face, FaceId, Graph, HalfEdgeId, VertexId},
};
use glam::DVec3;
use std::collections::{HashMap, HashSet};

const INTERIOR_OFFSET: f64 = 1e-3; //angular nudge off a boundary edge into the face on its left; matches the reference-point offset in point_in_spherical_polygon

impl Graph {
    //recompute next pointers and face assignment from scratch after a topology change
    //at each vertex the outgoing half-edges are ordered by azimuth, clockwise from north. for an incoming half-edge h ending at v, the next boundary half-edge is the outgoing half-edge at v immediately clockwise from twin(h), i.e. the next-greater azimuth, wrapping around. this keeps each face's interior on its left, matching the convention of point_in_spherical_polygon. an edgeless graph is the single whole-sphere face
    //a face may be bounded by several disjoint cycles. cycles are merged into faces by a containment signature: a representative point just inside each cycle is tested against every cycle's ring via point_in_spherical_polygon. the resulting membership vector is constant across a face and distinct between faces, so cycles sharing a signature bound the same face
    pub(crate) fn detect_faces(&mut self) {
        self.recompute_next();
        self.faces.clear();
        if self.half_edges.is_empty() {
            self.faces.insert(Face {
                boundaries: Vec::new(),
                label: None,
            });
            return;
        }
        //enumerate the next-cycles. each is a candidate boundary component
        let mut cycle_starts: Vec<HalfEdgeId> = Vec::new();
        let mut cycle_rings: Vec<Vec<DVec3>> = Vec::new();
        let mut cycle_members: Vec<Vec<HalfEdgeId>> = Vec::new();
        let mut visited: HashSet<HalfEdgeId> = HashSet::new();
        for start in self.half_edges.keys() {
            if visited.contains(&start) {
                continue;
            }
            let mut members = Vec::new();
            let mut ring = Vec::new();
            let mut h = start;
            loop {
                visited.insert(h);
                members.push(h);
                ring.push(self.vertex_position(self.half_edges[h].origin));
                h = self.half_edges[h].next;
                if h == start {
                    break;
                }
            }
            cycle_starts.push(start);
            cycle_rings.push(ring);
            cycle_members.push(members);
        }
        //choose a point just inside each cycle (to the left of its first edge). used to probe containment
        let reps: Vec<DVec3> = cycle_starts.iter().map(|&start| self.interior_point(start)).collect();
        //group cycles by their containment signature. cycles bounding the same face share a representative-membership vector
        let mut by_signature: HashMap<Vec<bool>, FaceId> = HashMap::new();
        for (i, &start) in cycle_starts.iter().enumerate() {
            let signature: Vec<bool> = cycle_rings.iter().map(|ring| point_in_spherical_polygon(reps[i], ring)).collect();
            let face = *by_signature.entry(signature).or_insert_with(|| {
                self.faces.insert(Face {
                    boundaries: Vec::new(),
                    label: None,
                })
            });
            self.faces[face].boundaries.push(start);
            for &h in &cycle_members[i] {
                self.half_edges[h].face = face;
            }
        }
    }

    //return the ring of vertex positions of the cycle starting at start, in order
    fn cycle_ring(&self, start: HalfEdgeId) -> Vec<DVec3> {
        let mut ring = Vec::new();
        let mut h = start;
        loop {
            ring.push(self.vertex_position(self.half_edges[h].origin));
            h = self.half_edges[h].next;
            if h == start {
                break;
            }
        }
        ring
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
                    .all(|&start| self.cycle_is_filament(start) || point_in_spherical_polygon(p, &self.cycle_ring(start)))
            {
                return fid;
            }
        }
        panic!("face_at found no containing face; p may lie on a boundary");
    }

    //returns true if the boundary cycle starting at start is a filament: a dangling chain (or tree of edges) that encloses no area. such a cycle traverses each of its edges in both directions, so every member half-edge's twin is also a member
    fn cycle_is_filament(&self, start: HalfEdgeId) -> bool {
        let mut members = HashSet::new();
        let mut h = start;
        loop {
            members.insert(h);
            h = self.half_edges[h].next;
            if h == start {
                break;
            }
        }
        members.iter().all(|&h| members.contains(&self.half_edges[h].twin))
    }

    //a unit vector INTERIOR_OFFSET to the left of half-edge h's arc, i.e. just inside the face h bounds
    fn interior_point(&self, h: HalfEdgeId) -> DVec3 {
        //TODO? debug_assert h edgepoints are well-defined?
        let a = self.vertex_position(self.half_edges[h].origin);
        let b = self.vertex_position(self.half_edges[self.half_edges[h].twin].origin);
        let left_dir = a.cross(b).normalize(); //a x b points to the left of the directed arc a->b
        let mid = (a + b).normalize();
        mid * INTERIOR_OFFSET.cos() + left_dir * INTERIOR_OFFSET.sin()
    }

    fn recompute_next(&mut self) {
        //cache positions up front so the azimuth pass borrows nothing from self
        let positions: HashMap<VertexId, DVec3> = self.vertices.keys().map(|v| (v, self.vertex_position(v))).collect();
        //outgoing half-edges per vertex, "fans", sorted by azimuth ascending
        let mut outgoing: HashMap<VertexId, Vec<(f64, HalfEdgeId)>> = HashMap::new();
        for (id, he) in self.half_edges.iter() {
            let target = self.half_edges[he.twin].origin;
            let az = azimuth_at_vertex(positions[&he.origin], positions[&target]);
            outgoing.entry(he.origin).or_default().push((az, id));
        }
        for fan in outgoing.values_mut() {
            fan.sort_by(|a, b| a.0.total_cmp(&b.0));
        }
        let mut next_of: HashMap<HalfEdgeId, HalfEdgeId> = HashMap::new();
        for (id, he) in self.half_edges.iter() {
            //the boundary continues from the target of h (origin of twin(h)) by turning to the outgoing half-edge immediately clockwise from twin(h)
            let twin = he.twin;
            let v = self.half_edges[twin].origin;
            let fan = &outgoing[&v];
            let idx = fan
                .iter()
                .position(|&(_, hid)| hid == twin)
                .expect("twin must be an outgoing half-edge of its origin");
            next_of.insert(id, fan[(idx + 1) % fan.len()].1);
        }
        for (id, next) in next_of {
            self.half_edges[id].next = next;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sphere::primitives::lat_lon_to_unit;
    use crate::topo::graph::FaceId;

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
