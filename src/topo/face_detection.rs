use crate::{
    sphere::primitives::azimuth_at_vertex,
    topo::graph::{Face, Graph, HalfEdgeId, VertexId},
};
use glam::DVec3;
use std::collections::{HashMap, HashSet};

impl Graph {
    //recompute next pointers and face assignment from scratch after a topology change
    //at each vertex the outgoing half-edges are ordered by azimuth, clockwise from north. for an incoming half-edge h ending at v, the next boundary half-edge is the outgoing half-edge at v immediately clockwise from twin(h), i.e. the next-greater azimuth, wrapping around. this keeps each face's interior on its left, matching the convention of point_in_spherical_polygon. each next-cycle is one face. an edgeless graph is the single whole-sphere face
    //current limitation: a face bounded by several disjoint cycles (a disconnected component, or a face with holes) is reported here as one face per cycle. Merging cycles into faces-with-holes is deferred to the containment work in M5.
    pub(crate) fn detect_faces(&mut self) {
        self.recompute_next();
        self.faces.clear();
        if self.half_edges.is_empty() {
            self.faces.insert(Face {
                boundary_he: None,
                label: None,
            });
            return;
        }
        let mut visited: HashSet<HalfEdgeId> = HashSet::new();
        let starts: Vec<HalfEdgeId> = self.half_edges.keys().collect();
        for start in starts {
            if visited.contains(&start) {
                continue;
            }
            let face = self.faces.insert(Face {
                boundary_he: Some(start),
                label: None,
            });
            let mut h = start;
            loop {
                visited.insert(h);
                self.half_edges[h].face = face;
                h = self.half_edges[h].next;
                if h == start {
                    break;
                }
            }
        }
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
            let start = face.boundary_he.expect("a triangle's faces have boundaries");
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
        let start = g.faces.values().next().unwrap().boundary_he.unwrap();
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
}
