//the graph as a bruhl MapBuilder, and back: one Area per face, its boundary cycles oriented straight from the half-edges, and a face's label as its area's id
use crate::topo::graph::{EdgeId, FaceId, Graph, VertexId};
use bruhl::{Area, Edge, MapBuilder, Vertex, is_valid_id};
use glam::DVec3;
use slotmap::Key;
use std::collections::HashMap;

//what a builder's tags and ids are for
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Purpose {
    View, //tags are the graph's ids, so a pick maps back to the graph; no ids, so a label change needs no new map
    File, //tags are dense indices; each face's label is its area's id where it is a valid one. derived vertices become plain points
}

pub fn to_builder(graph: &Graph, purpose: Purpose) -> MapBuilder {
    let tag = |i: usize, key: u64| if purpose == Purpose::File { i as u64 } else { key };
    //stable index for every vertex/edge, so cycles can reference them positionally
    let vertex_idx: HashMap<VertexId, u32> = graph.vertices.keys().enumerate().map(|(i, v)| (v, i as u32)).collect();
    let edge_idx: HashMap<EdgeId, u32> = graph.edges.keys().enumerate().map(|(i, e)| (e, i as u32)).collect();
    let vertices = graph
        .vertices
        .keys()
        .enumerate()
        .map(|(i, v)| Vertex {
            pos: graph.vertex_position(v).into(),
            tag: tag(i, v.data().as_ffi()),
        })
        .collect();
    let edges = graph
        .edges
        .keys()
        .enumerate()
        .map(|(i, e)| {
            let (v0, v1) = graph.edge_vertices(e);
            Edge {
                v0: bruhl::VertexId(vertex_idx[&v0]),
                v1: bruhl::VertexId(vertex_idx[&v1]),
                tag: tag(i, e.data().as_ffi()),
            }
        })
        .collect();
    //a half-edge equal to its edge's second stored half-edge runs against the Edge's v0->v1 sense, so it is reversed
    let areas = graph
        .faces
        .iter()
        .enumerate()
        .map(|(i, (f, face))| {
            let cycles = face
                .boundaries
                .iter()
                .map(|&start| {
                    graph
                        .cycle(start)
                        .map(|h| {
                            let e = graph.half_edges[h].edge;
                            (bruhl::EdgeId(edge_idx[&e]), graph.edges[e].half_edges[1] == h)
                        })
                        .collect()
                })
                .collect();
            let id = match purpose {
                Purpose::View => None,
                Purpose::File => face.label.map(|l| graph.labels[l].name.clone()).filter(|n| is_valid_id(n)),
            };
            Area {
                cycles,
                tag: tag(i, f.data().as_ffi()),
                id,
            }
        })
        .collect();
    MapBuilder {
        epsilon: graph.epsilon(),
        vertices,
        edges,
        areas,
    }
}

//a graph from a map's inputs in one pass (Graph::from_layout), under the map's minimum feature size, each area a face labeled with its id, with each area's face. derived vertices come back as plain points
pub fn from_builder(builder: &MapBuilder) -> Result<(Graph, Vec<FaceId>), String> {
    let positions: Vec<DVec3> = builder.vertices.iter().map(|v| v.pos.into()).collect();
    let edges: Vec<_> = builder.edges.iter().map(|e| (e.v0.index(), e.v1.index())).collect();
    let cycles: Vec<Vec<Vec<(usize, bool)>>> = builder
        .areas
        .iter()
        .map(|a| {
            a.cycles
                .iter()
                .map(|c| c.iter().map(|&(e, reversed)| (e.index(), reversed)).collect())
                .collect()
        })
        .collect();
    let faces = cycles.iter().zip(&builder.areas).map(|(c, a)| (c.as_slice(), a.id.as_deref()));
    Graph::from_layout(builder.epsilon, &positions, &edges, faces)
}

#[cfg(test)]
mod tests {
    use super::*;
    use bruhl::__private::geo::lat_lon_to_unit;

    //a square island with a lake, labeled "land", "lake" and "sea", through a file builder and back
    #[test]
    fn a_graph_survives_a_round_trip_through_a_file_builder() {
        let mut g = Graph::new();
        let ring = |g: &mut Graph, d: f64| {
            let vs: Vec<_> = [(d, -d), (-d, -d), (-d, d), (d, d)]
                .iter()
                .map(|&(lat, lon): &(f64, f64)| g.add_vertex(lat_lon_to_unit(lat.to_radians(), lon.to_radians())))
                .collect();
            for i in 0..4 {
                g.add_edge(vs[i], vs[(i + 1) % 4]).unwrap();
            }
        };
        ring(&mut g, 20.0);
        ring(&mut g, 5.0);
        for (lat, name) in [(10.0, "land"), (0.0, "lake"), (60.0, "sea")] {
            let f = g.face_at(lat_lon_to_unit(f64::to_radians(lat), 0.0));
            let l = g.add_label(name);
            g.set_face_label(f, Some(l)).unwrap();
        }
        let built = to_builder(&g, Purpose::File);
        assert_eq!(built.areas.len(), 3);
        assert!(built.areas.iter().enumerate().all(|(i, a)| a.tag == i as u64), "dense tags");
        let (back, faces) = from_builder(&built).unwrap();
        assert_eq!(back.epsilon(), g.epsilon(), "the map carries the graph's minimum feature size");
        assert_eq!(faces.len(), 3);
        assert!(
            faces
                .iter()
                .zip(&built.areas)
                .all(|(&f, a)| back.faces[f].label.map(|l| back.labels[l].name.as_str()) == a.id.as_deref())
        );
        assert_eq!((back.vertices.len(), back.edges.len(), back.faces.len()), (8, 8, 3));
        for (lat, name) in [(10.0, "land"), (0.0, "lake"), (60.0, "sea"), (-89.0, "sea")] {
            let f = back.face_at(lat_lon_to_unit(f64::to_radians(lat), 0.0));
            assert_eq!(back.faces[f].label.map(|l| back.labels[l].name.as_str()), Some(name), "lat {lat}");
        }
        let view = to_builder(&g, Purpose::View);
        assert!(view.areas.iter().all(|a| a.id.is_none()), "a view map carries no ids");
    }

    //areas that don't match their edges' layout (here both sides of a ring given to one area, and its inside named twice) are refused, not trusted
    #[test]
    fn a_layout_whose_faces_dont_follow_its_edges_is_refused() {
        let p = |lat: f64, lon: f64| lat_lon_to_unit(lat.to_radians(), lon.to_radians());
        let positions = [p(10.0, 0.0), p(-5.0, -8.0), p(-5.0, 8.0)];
        let edges = [(0, 1), (1, 2), (2, 0)];
        let inside = vec![vec![(0, false), (1, false), (2, false)]];
        let outside = vec![vec![(2, true), (1, true), (0, true)]];
        assert!(Graph::from_layout(1e-3, &positions, &edges, [(inside.as_slice(), Some("a")), (outside.as_slice(), None)]).is_ok());
        let err = Graph::from_layout(1e-3, &positions, &edges, [(inside.as_slice(), None), (inside.as_slice(), None)]).unwrap_err();
        assert!(err.contains("two faces on one side"), "{err}");
        let split = [vec![vec![(0, false), (1, false)]], vec![vec![(2, false)]]];
        let err = Graph::from_layout(1e-3, &positions, &edges, split.iter().map(|c| (c.as_slice(), None))).unwrap_err();
        assert!(err.contains("don't follow"), "{err}");
        let (only_inside, _) = Graph::from_layout(1e-3, &positions, &edges, [(inside.as_slice(), Some("a"))]).unwrap();
        assert_eq!(only_inside.faces.len(), 2, "the side no face names gets one of its own");
    }
}
