use crate::topo::graph::{EdgeId, Graph, VertexId, VertexKind};
use bruhl::{
    Point, PolyArea, ProjectionParams, Scene, TopoEdge, View,
    render::{
        arcs::{ArcVertex, EDGE_HOVER_COLOR, GHOST_ARC_COLOR, GHOST_ARC_INVALID_COLOR, push_arc},
        vertices::{
            GHOST_VERTEX_COLOR, GHOST_VERTEX_INVALID_COLOR, VERTEX_COLOR, VERTEX_DERIVED_COLOR, VERTEX_HIGHLIGHT_RADIUS, VERTEX_HOVER_COLOR,
            VERTEX_RADIUS, VertexInstance, push_instances,
        },
    },
};
use glam::DVec3;
use slotmap::Key;
use std::collections::HashMap;

//turn the DCEL into bruhl's runtime model: shared vertices + TopoEdges + one PolyArea per face, plus one Point per vertex. picking indexes the points and topo edges
//tags carry the graph ids so a picking query maps a hit back to the topology
pub fn project(graph: &Graph, scene: &mut Scene) {
    //stable index for every vertex/edge, so cycles can reference them positionally
    let vertex_idx: HashMap<VertexId, u32> = graph.vertices.keys().enumerate().map(|(i, v)| (v, i as u32)).collect();
    let edge_idx: HashMap<EdgeId, u32> = graph.edges.keys().enumerate().map(|(i, e)| (e, i as u32)).collect();
    let vertices: Vec<DVec3> = graph.vertices.keys().map(|v| graph.vertex_position(v)).collect();
    let topo_edges: Vec<TopoEdge> = graph
        .edges
        .keys()
        .map(|e| {
            let (v0, v1) = graph.edge_vertices(e);
            TopoEdge {
                v0: vertex_idx[&v0],
                v1: vertex_idx[&v1],
                tag: e.data().as_ffi(),
            }
        })
        .collect();
    //each face's boundary cycles, oriented straight from the half-edges (interior on the left). a half-edge equal to its edge's second stored half-edge runs against the TopoEdge's v0->v1 sense, so it is reversed
    let polyareas: Vec<PolyArea> = graph
        .faces
        .iter()
        .map(|(f, face)| {
            let cycles = face
                .boundaries
                .iter()
                .map(|&start| {
                    graph
                        .collect_cycle(start)
                        .into_iter()
                        .map(|h| {
                            let e = graph.half_edges[h].edge;
                            let reversed = graph.edges[e].half_edges[1] == h;
                            (edge_idx[&e], reversed)
                        })
                        .collect()
                })
                .collect();
            PolyArea {
                cycles,
                tag: f.data().as_ffi(),
            }
        })
        .collect();
    let points = graph
        .vertices
        .keys()
        .map(|v| {
            let color = match graph.vertices[v].kind {
                VertexKind::Regular(_) => VERTEX_COLOR,
                VertexKind::Derived { .. } => VERTEX_DERIVED_COLOR,
            };
            Point {
                pos: graph.vertex_position(v),
                color,
                radius: VERTEX_RADIUS,
                tag: v.data().as_ffi(),
            }
        })
        .collect();
    scene.set_topology(vertices, topo_edges, polyareas);
    scene.set_points(points);
}

pub mod arcs {
    use super::*;

    //return the transient overlay: the hovered edge highlighted plus the ghost arcs a click/release would create (one for the Add tool, one per former neighbor for the Move tool)
    pub fn build_overlay(
        graph: &Graph,
        hovered_edge: Option<EdgeId>,
        ghost_arcs: &[(DVec3, DVec3, bool)],
        view: View,
        params: ProjectionParams,
    ) -> Vec<ArcVertex> {
        let mut out = Vec::new();
        if let Some(e) = hovered_edge
            && graph.edges.contains_key(e)
        {
            let (v0, v1) = graph.edge_vertices(e);
            push_arc(
                &mut out,
                graph.vertex_position(v0),
                graph.vertex_position(v1),
                EDGE_HOVER_COLOR,
                view,
                params,
            );
        }
        for &(a, b, valid) in ghost_arcs {
            let color = if valid { GHOST_ARC_COLOR } else { GHOST_ARC_INVALID_COLOR };
            push_arc(&mut out, a, b, color, view, params);
        }
        out
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use bruhl::sphere::primitives::lat_lon_to_unit;

        #[test]
        fn overlay_carries_hover_and_ghost_colours() {
            let mut g = Graph::new();
            let a = g.add_vertex(lat_lon_to_unit(0.0, -0.1));
            let b = g.add_vertex(lat_lon_to_unit(0.0, 0.1));
            let e = g.add_edge(a, b).unwrap();
            let ghost = (lat_lon_to_unit(0.1, 0.0), lat_lon_to_unit(0.2, 0.0), true);
            let invalid = (lat_lon_to_unit(0.3, 0.0), lat_lon_to_unit(0.4, 0.0), false);
            let verts = build_overlay(&g, Some(e), &[ghost, invalid], View::Globe, ProjectionParams::default());
            assert!(verts.iter().any(|v| v.color == EDGE_HOVER_COLOR), "hovered edge present");
            assert!(verts.iter().any(|v| v.color == GHOST_ARC_COLOR), "valid ghost arc present");
            assert!(verts.iter().any(|v| v.color == GHOST_ARC_INVALID_COLOR), "refused ghost arc drawn red");
            //empty overlay when nothing is hovered and no preview
            assert!(build_overlay(&g, None, &[], View::Globe, ProjectionParams::default()).is_empty());
        }
    }
}

pub mod vertices {
    use super::*;

    //return the hovered vertex highlighted, plus the add/move tool ghost vertex
    pub fn build_overlay(
        graph: &Graph,
        hovered: Option<VertexId>,
        ghost_vertex: Option<(DVec3, bool)>,
        view: View,
        params: ProjectionParams,
    ) -> Vec<VertexInstance> {
        let mut out = Vec::new();
        if let Some(v) = hovered
            && graph.vertices.contains_key(v)
        {
            push_instances(
                &mut out,
                graph.vertex_position(v),
                VERTEX_HOVER_COLOR,
                VERTEX_HIGHLIGHT_RADIUS,
                view,
                params,
            );
        }
        if let Some((p, valid)) = ghost_vertex {
            let color = if valid { GHOST_VERTEX_COLOR } else { GHOST_VERTEX_INVALID_COLOR };
            push_instances(&mut out, p, color, VERTEX_RADIUS, view, params);
        }
        out
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use bruhl::sphere::primitives::lat_lon_to_unit;

        #[test]
        fn overlay_styles_hover_and_ghost_distinctly() {
            let mut g = Graph::new();
            let a = g.add_vertex(lat_lon_to_unit(0.0, 0.0));
            let overlay = build_overlay(
                &g,
                Some(a),
                Some((lat_lon_to_unit(0.1, 0.1), true)),
                View::Globe,
                ProjectionParams::default(),
            );
            assert_eq!(overlay.len(), 2);
            assert!(overlay.iter().any(|i| i.color == VERTEX_HOVER_COLOR));
            assert!(overlay.iter().any(|i| i.color == GHOST_VERTEX_COLOR));
            //a refused click draws the ghost vertex red
            let refused = build_overlay(
                &g,
                None,
                Some((lat_lon_to_unit(0.1, 0.1), false)),
                View::Globe,
                ProjectionParams::default(),
            );
            assert!(refused.iter().any(|i| i.color == GHOST_VERTEX_INVALID_COLOR));
            assert!(build_overlay(&g, None, None, View::Globe, ProjectionParams::default()).is_empty());
        }
    }
}

#[cfg(test)]
mod project_tests {
    use super::*;
    use bruhl::sphere::primitives::lat_lon_to_unit;

    #[test]
    fn project_bakes_one_topo_edge_per_edge_and_one_point_per_vertex_with_graph_tags() {
        let mut g = Graph::new();
        let a = g.add_vertex(lat_lon_to_unit(0.0, 0.0));
        let b = g.add_vertex(lat_lon_to_unit(0.1, 0.1));
        let e = g.add_edge(a, b).unwrap();
        let mut scene = Scene::new();
        project(&g, &mut scene);
        assert_eq!(scene.points().len(), 2);
        assert_eq!(scene.topo_edges().len(), 1, "borders bake into the topology, not independent edges");
        assert!(scene.edges().is_empty(), "no independent edges are emitted");
        assert!(scene.points().iter().all(|p| p.color == VERTEX_COLOR && p.radius == VERTEX_RADIUS));
        //the topo edge endpoints index real vertex positions, and tags round-trip the graph ids so a picking query maps a hit back to the topology
        let te = scene.topo_edges()[0];
        assert_eq!(te.tag, e.data().as_ffi());
        assert!(
            (scene.vertices()[te.v0 as usize] - g.vertex_position(a)).length() < 1e-9
                || (scene.vertices()[te.v0 as usize] - g.vertex_position(b)).length() < 1e-9
        );
        let mut tags: Vec<u64> = scene.points().iter().map(|p| p.tag).collect();
        tags.sort_unstable();
        let mut want = vec![a.data().as_ffi(), b.data().as_ffi()];
        want.sort_unstable();
        assert_eq!(tags, want);
    }

    #[test]
    fn project_bakes_a_closed_triangle_into_two_polyareas_the_picked_face_highlights() {
        let mut g = Graph::new();
        let a = g.add_vertex(lat_lon_to_unit(0.1, 0.0));
        let b = g.add_vertex(lat_lon_to_unit(-0.05, -0.05));
        let c = g.add_vertex(lat_lon_to_unit(-0.05, 0.05));
        g.add_edge(a, b).unwrap();
        g.add_edge(b, c).unwrap();
        g.add_edge(c, a).unwrap();
        let mut scene = Scene::new();
        project(&g, &mut scene);
        assert_eq!(scene.polyareas().len(), 2, "a closed triangle splits the sphere into inside and outside");
        //the baked PolyArea the editor would pick agrees with the DCEL face_at, and highlights through bruhl
        let inside = lat_lon_to_unit(0.0, 0.0);
        let fid = g.face_at(inside);
        let tag = fid.data().as_ffi();
        assert_eq!(
            scene.polyarea_at(inside, g.probe_offset()),
            Some(tag),
            "bruhl picks the same face the DCEL does"
        );
        let (points, cycles) = scene.face_highlight(tag).expect("the picked polyarea highlights");
        assert_eq!(cycles.len(), 1, "the interior face has one boundary cycle");
        assert_eq!(points.len(), 3, "of three vertices");
    }
}
