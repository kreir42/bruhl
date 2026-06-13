use crate::topo::graph::{EdgeId, FaceId, Graph, VertexId, VertexKind};
use bruhl::{
    Edge, Point, ProjectionParams, Scene, View,
    render::{
        arcs::{ArcVertex, EDGE_COLOR, EDGE_HOVER_COLOR, GHOST_ARC_COLOR, GHOST_ARC_INVALID_COLOR, push_arc},
        faces::{MAX_CYCLES, MAX_POINTS},
        vertices::{
            GHOST_VERTEX_COLOR, GHOST_VERTEX_INVALID_COLOR, VERTEX_COLOR, VERTEX_DERIVED_COLOR, VERTEX_HIGHLIGHT_RADIUS, VERTEX_HOVER_COLOR,
            VERTEX_RADIUS, VertexInstance, push_instances,
        },
    },
};
use glam::DVec3;
use slotmap::Key;

//project the graph's retained geometry into the bruhl scene: one edge per graph edge, one point per vertex
//view-independent (positions are unit vectors, bruhl bakes the flat map-space at tessellation time). the tag carries the graph id so a future picking query can map a hit back to the topology
pub fn project(graph: &Graph, scene: &mut Scene) {
    let edges = graph
        .edges
        .keys()
        .map(|e| {
            let (v0, v1) = graph.edge_vertices(e);
            Edge {
                a: graph.vertex_position(v0),
                b: graph.vertex_position(v1),
                color: EDGE_COLOR,
                tag: e.data().as_ffi(),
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
    scene.set_edges(edges);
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
    fn project_yields_one_edge_per_edge_and_one_point_per_vertex_with_graph_tags() {
        let mut g = Graph::new();
        let a = g.add_vertex(lat_lon_to_unit(0.0, 0.0));
        let b = g.add_vertex(lat_lon_to_unit(0.1, 0.1));
        let e = g.add_edge(a, b).unwrap();
        let mut scene = Scene::new();
        project(&g, &mut scene);
        assert_eq!(scene.points().len(), 2);
        assert_eq!(scene.edges().len(), 1);
        assert!(scene.points().iter().all(|p| p.color == VERTEX_COLOR && p.radius == VERTEX_RADIUS));
        assert!(scene.edges().iter().all(|edge| edge.color == EDGE_COLOR));
        //tags round-trip the graph ids so a future picking query can map a hit back to the topology
        assert_eq!(scene.edges()[0].tag, e.data().as_ffi());
        let mut tags: Vec<u64> = scene.points().iter().map(|p| p.tag).collect();
        tags.sort_unstable();
        let mut want = vec![a.data().as_ffi(), b.data().as_ffi()];
        want.sort_unstable();
        assert_eq!(tags, want);
    }
}

pub mod faces {
    use super::*;

    //flatten the selected face's boundary cycles into the (points, cycles) the shader consumes, plus whether a face is actually selected
    pub fn build_highlight(graph: &Graph, selected: Option<FaceId>) -> (Vec<[f32; 4]>, Vec<[u32; 2]>, bool) {
        let mut points: Vec<[f32; 4]> = Vec::new();
        let mut cycles: Vec<[u32; 2]> = Vec::new();
        let Some(f) = selected else {
            return (points, cycles, false);
        };
        if !graph.faces.contains_key(f) {
            return (points, cycles, false); //stale id after an edit (faces are regenerated by detect_faces); TODO? debug_assert?
        }
        for ring in graph.face_rings(f) {
            if cycles.len() >= MAX_CYCLES || points.len() + ring.len() > MAX_POINTS {
                tracing::warn!("face highlight exceeds buffer capacity ({MAX_CYCLES} cycles / {MAX_POINTS} points); truncating");
                break;
            }
            let start = points.len() as u32;
            for p in &ring {
                points.push([p.x as f32, p.y as f32, p.z as f32, 0.0]);
            }
            cycles.push([start, ring.len() as u32]);
        }
        (points, cycles, true)
    }
}
