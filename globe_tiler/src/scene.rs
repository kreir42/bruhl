use crate::topo::graph::{EdgeId, FaceId, Graph, VertexId, VertexKind};
use bruhl::{
    ProjectionParams, View,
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

pub mod arcs {
    use super::*;

    //return all edges of the graph, densified, in the default edge color
    pub fn build_static(graph: &Graph, view: View, params: ProjectionParams) -> Vec<ArcVertex> {
        let mut out = Vec::new();
        for e in graph.edges.keys() {
            let (v0, v1) = graph.edge_vertices(e);
            push_arc(&mut out, graph.vertex_position(v0), graph.vertex_position(v1), EDGE_COLOR, view, params);
        }
        out
    }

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
        use bruhl::Projection;
        use bruhl::sphere::primitives::lat_lon_to_unit;
        use std::f32::consts::PI;

        #[test]
        fn static_geometry_is_a_paired_line_list_in_edge_colour() {
            let mut g = Graph::new();
            let a = g.add_vertex(lat_lon_to_unit(0.0, 0.0));
            let b = g.add_vertex(lat_lon_to_unit(0.0, 1.0)); //a long arc, so it densifies past two points
            g.add_edge(a, b).unwrap();
            let verts = build_static(&g, View::Globe, ProjectionParams::default());
            assert!(verts.len() >= 2 && verts.len().is_multiple_of(2), "line list comes in segment pairs");
            assert!(verts.iter().all(|v| v.color == EDGE_COLOR));
            assert!(
                verts
                    .iter()
                    .all(|v| (v.pos[0].powi(2) + v.pos[1].powi(2) + v.pos[2].powi(2) - 1.0).abs() < 1e-4)
            );
        }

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

        #[test]
        fn flat_geometry_is_planar_and_split_at_the_seam() {
            let mut g = Graph::new();
            let a = g.add_vertex(lat_lon_to_unit(0.1, (PI - 0.2) as f64));
            let b = g.add_vertex(lat_lon_to_unit(0.1, -((PI - 0.2) as f64))); //short arc across the antimeridian
            g.add_edge(a, b).unwrap();
            let verts = build_static(&g, View::Flat(Projection::Equirectangular), ProjectionParams::default());
            assert!(verts.len().is_multiple_of(2), "line list comes in segment pairs, a single copy");
            assert!(verts.iter().all(|v| v.pos[2] == 0.0), "flat positions live in the z = 0 map plane");
            //a single stored copy lives in the primary [-PI, PI] longitude domain
            assert!(verts.iter().all(|v| v.pos[0].abs() <= PI + 1e-6));
            for seg in verts.chunks(2) {
                assert!(
                    (seg[0].pos[0] - seg[1].pos[0]).abs() < PI,
                    "no segment streaks across the map: {} -> {}",
                    seg[0].pos[0],
                    seg[1].pos[0]
                );
                assert_eq!(
                    seg[0].anchor_x, seg[1].anchor_x,
                    "both endpoints share an anchor so the shader wraps the segment rigidly"
                );
            }
        }
    }
}

pub mod vertices {
    use super::*;

    //one sprite per graph vertex (per wrap offset in the flat view)
    pub fn build_static(graph: &Graph, view: View, params: ProjectionParams) -> Vec<VertexInstance> {
        let mut out = Vec::new();
        for v in graph.vertices.keys() {
            let color = match graph.vertices[v].kind {
                VertexKind::Regular(_) => VERTEX_COLOR,
                VertexKind::Derived { .. } => VERTEX_DERIVED_COLOR,
            };
            push_instances(&mut out, graph.vertex_position(v), color, VERTEX_RADIUS, view, params);
        }
        out
    }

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
        use bruhl::Projection;
        use bruhl::sphere::primitives::lat_lon_to_unit;

        #[test]
        fn static_geometry_has_one_default_instance_per_vertex() {
            let mut g = Graph::new();
            let a = g.add_vertex(lat_lon_to_unit(0.0, 0.0));
            g.add_vertex(lat_lon_to_unit(0.1, 0.1));
            let instances = build_static(&g, View::Globe, ProjectionParams::default());
            assert_eq!(instances.len(), 2);
            assert!(instances.iter().all(|i| i.color == VERTEX_COLOR && i.radius == VERTEX_RADIUS));
            assert!(
                instances
                    .iter()
                    .any(|i| (DVec3::new(i.center[0] as f64, i.center[1] as f64, i.center[2] as f64) - g.vertex_position(a)).length() < 1e-4)
            );
        }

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

        #[test]
        fn flat_instances_sit_in_the_map_plane() {
            let mut g = Graph::new();
            g.add_vertex(lat_lon_to_unit(0.3, -1.2));
            let instances = build_static(&g, View::Flat(Projection::Equirectangular), ProjectionParams::default());
            assert_eq!(instances.len(), 1, "a single copy; the shader wraps it to the camera");
            let c = instances[0].center;
            assert!((c[0] - -1.2).abs() < 1e-5 && (c[1] - 0.3).abs() < 1e-6 && c[2] == 0.0);
        }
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
