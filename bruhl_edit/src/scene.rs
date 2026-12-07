use crate::{
    convert::{Purpose, to_builder},
    topo::graph::{EdgeId, Graph, VertexId, VertexKind},
};
use bruhl::{Color, Dash, LineStyle, Map, Marker, MarkerStyle, OverlayArc, OverlayPoint};
use glam::DVec3;

//editor styles (sRGB; widths and sprite radii in logical pixels). hover/ghost are drawn in the per-frame overlay on top of the static map
pub const EDGE_STYLE: LineStyle = LineStyle::solid(Color::rgb(0.78, 0.84, 0.92), 1.5);
pub const GRATICULE_STYLE: LineStyle = LineStyle::solid(Color::rgba(0.75, 0.88, 1.0, 0.35), 1.0);
const EDGE_HOVER_STYLE: LineStyle = LineStyle::solid(Color::rgb(1.0, 0.86, 0.30), 3.0);
const GHOST_ARC_STYLE: LineStyle = LineStyle::solid(Color::rgba(0.80, 0.90, 1.0, 0.55), 2.0);
const GHOST_ARC_INVALID_STYLE: LineStyle = LineStyle::dashed(Color::rgba(1.0, 0.35, 0.35, 0.8), 2.0, Dash { on_px: 6.0, off_px: 4.0 }); //a click/release that the committer would refuse
const VERTEX_COLOR: Color = Color::rgb(0.92, 0.93, 0.97);
const VERTEX_DERIVED_COLOR: Color = Color::rgb(0.55, 0.85, 0.95);
const VERTEX_HOVER_COLOR: Color = Color::rgb(1.0, 0.86, 0.30);
const GHOST_VERTEX_COLOR: Color = Color::rgba(0.80, 0.90, 1.0, 0.65);
const GHOST_VERTEX_INVALID_COLOR: Color = Color::rgba(1.0, 0.35, 0.35, 0.8); //a click/release that the committer would refuse
pub const VERTEX_RADIUS: f32 = 5.0;
const VERTEX_HIGHLIGHT_RADIUS: f32 = 7.0;

//the DCEL baked into bruhl's runtime model, plus the vertex markers drawn over it
pub struct Projected {
    pub map: Map,
    pub vertex_markers: Vec<Marker>, //one per map vertex, in VertexId order and tagged like it, derived vertices in their own color
}

//turn the DCEL into bruhl's runtime model: shared vertices + edges + one Area per face. tags carry the graph ids so a picking query maps a hit back to the topology
pub fn project(graph: &Graph) -> Projected {
    let builder = to_builder(graph, Purpose::View);
    let vertex_markers = builder
        .vertices
        .iter()
        .zip(graph.vertices.values())
        .map(|(v, vertex)| Marker {
            tag: v.tag,
            ..Marker::new(
                v.pos,
                MarkerStyle::disk(
                    if matches!(vertex.kind, VertexKind::Derived { .. }) {
                        VERTEX_DERIVED_COLOR
                    } else {
                        VERTEX_COLOR
                    },
                    VERTEX_RADIUS,
                ),
            )
        })
        .collect();
    Projected {
        map: builder.build(),
        vertex_markers,
    }
}

pub mod arcs {
    use super::*;

    //return the transient overlay: the hovered edge highlighted plus the ghost arcs a click/release would create. bruhl tessellates and projects these for the active view
    pub fn build_overlay(graph: &Graph, hovered_edge: Option<EdgeId>, ghost_arcs: &[(DVec3, DVec3, bool)]) -> Vec<OverlayArc> {
        let mut out = Vec::new();
        if let Some(e) = hovered_edge
            && graph.edges.contains_key(e)
        {
            let (v0, v1) = graph.edge_vertices(e);
            out.push(OverlayArc {
                a: graph.vertex_position(v0).into(),
                b: graph.vertex_position(v1).into(),
                style: EDGE_HOVER_STYLE,
            });
        }
        for &(a, b, valid) in ghost_arcs {
            let style = if valid { GHOST_ARC_STYLE } else { GHOST_ARC_INVALID_STYLE };
            out.push(OverlayArc {
                a: a.into(),
                b: b.into(),
                style,
            });
        }
        out
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use bruhl::__private::geo::lat_lon_to_unit;

        #[test]
        fn overlay_carries_hover_and_ghost_colors() {
            let mut g = Graph::new();
            let a = g.add_vertex(lat_lon_to_unit(0.0, -0.1));
            let b = g.add_vertex(lat_lon_to_unit(0.0, 0.1));
            let e = g.add_edge(a, b).unwrap();
            let ghost = (lat_lon_to_unit(0.1, 0.0), lat_lon_to_unit(0.2, 0.0), true);
            let invalid = (lat_lon_to_unit(0.3, 0.0), lat_lon_to_unit(0.4, 0.0), false);
            let verts = build_overlay(&g, Some(e), &[ghost, invalid]);
            assert!(verts.iter().any(|v| v.style == EDGE_HOVER_STYLE), "hovered edge present");
            assert!(verts.iter().any(|v| v.style == GHOST_ARC_STYLE), "valid ghost arc present");
            assert!(
                verts.iter().any(|v| v.style == GHOST_ARC_INVALID_STYLE),
                "refused ghost arc drawn red and dashed"
            );
            //empty overlay when nothing is hovered and no preview
            assert!(build_overlay(&g, None, &[]).is_empty());
        }
    }
}

pub mod vertices {
    use super::*;

    //return the hovered vertex highlighted, plus the add/move tool ghost vertex. bruhl projects these for the active view
    pub fn build_overlay(graph: &Graph, hovered: Option<VertexId>, ghost_vertex: Option<(DVec3, bool)>) -> Vec<OverlayPoint> {
        let mut out = Vec::new();
        if let Some(v) = hovered
            && graph.vertices.contains_key(v)
        {
            out.push(OverlayPoint {
                pos: graph.vertex_position(v).into(),
                color: VERTEX_HOVER_COLOR,
                radius_px: VERTEX_HIGHLIGHT_RADIUS,
            });
        }
        if let Some((p, valid)) = ghost_vertex {
            let color = if valid { GHOST_VERTEX_COLOR } else { GHOST_VERTEX_INVALID_COLOR };
            out.push(OverlayPoint {
                pos: p.into(),
                color,
                radius_px: VERTEX_RADIUS,
            });
        }
        out
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use bruhl::__private::geo::lat_lon_to_unit;

        #[test]
        fn overlay_styles_hover_and_ghost_distinctly() {
            let mut g = Graph::new();
            let a = g.add_vertex(lat_lon_to_unit(0.0, 0.0));
            let overlay = build_overlay(&g, Some(a), Some((lat_lon_to_unit(0.1, 0.1), true)));
            assert_eq!(overlay.len(), 2);
            assert!(overlay.iter().any(|i| i.color == VERTEX_HOVER_COLOR));
            assert!(overlay.iter().any(|i| i.color == GHOST_VERTEX_COLOR));
            //a refused click draws the ghost vertex red
            let refused = build_overlay(&g, None, Some((lat_lon_to_unit(0.1, 0.1), false)));
            assert!(refused.iter().any(|i| i.color == GHOST_VERTEX_INVALID_COLOR));
            assert!(build_overlay(&g, None, None).is_empty());
        }
    }
}

#[cfg(test)]
mod project_tests {
    use super::*;
    use bruhl::{__private::geo::lat_lon_to_unit, MarkerSize};
    use slotmap::Key;

    #[test]
    fn project_bakes_one_edge_per_edge_and_one_marker_per_vertex_with_graph_tags() {
        let mut g = Graph::new();
        let a = g.add_vertex(lat_lon_to_unit(0.0, 0.0));
        let b = g.add_vertex(lat_lon_to_unit(0.1, 0.1));
        let e = g.add_edge(a, b).unwrap();
        let projected = project(&g);
        let map = &projected.map;
        assert_eq!(map.vertices().len(), 2);
        assert_eq!(projected.vertex_markers.len(), 2);
        assert_eq!(map.edges().len(), 1);
        assert!(projected.vertex_markers.iter().all(|m| m.style.size == MarkerSize::Px(VERTEX_RADIUS)));
        assert!(
            projected.vertex_markers.iter().all(|m| m.style.color == VERTEX_COLOR),
            "two regular vertices in the regular color"
        );
        //the edge's endpoints index real vertex positions, and tags round-trip the graph ids so a picking query maps a hit back to the topology
        let edge = map.edges()[0];
        assert_eq!(edge.tag, e.data().as_ffi());
        assert_eq!(map.edge_by_tag(edge.tag), Some(bruhl::EdgeId(0)));
        let v0 = DVec3::from(map.vertices()[edge.v0.index()].pos);
        assert!((v0 - g.vertex_position(a)).length() < 1e-9 || (v0 - g.vertex_position(b)).length() < 1e-9);
        //marker i is the sprite of VertexId(i)
        for (marker, vertex) in projected.vertex_markers.iter().zip(map.vertices()) {
            assert_eq!((marker.pos, marker.tag), (vertex.pos, vertex.tag));
        }
        let mut tags: Vec<u64> = map.vertices().iter().map(|v| v.tag).collect();
        tags.sort_unstable();
        let mut want = vec![a.data().as_ffi(), b.data().as_ffi()];
        want.sort_unstable();
        assert_eq!(tags, want);
        assert!(map.vertex_by_tag(a.data().as_ffi()).is_some());
    }

    #[test]
    fn project_colors_only_derived_vertices() {
        let mut g = Graph::new();
        let a0 = g.add_vertex(lat_lon_to_unit(0.0, -0.2));
        let a1 = g.add_vertex(lat_lon_to_unit(0.0, 0.2));
        let b0 = g.add_vertex(lat_lon_to_unit(-0.2, 0.0));
        let b1 = g.add_vertex(lat_lon_to_unit(0.2, 0.0));
        g.add_edge(a0, a1).unwrap();
        g.add_edge(b0, b1).unwrap(); //crosses a0-a1, deriving a vertex
        let projected = project(&g);
        assert_eq!(projected.vertex_markers.len(), 5);
        let derived: Vec<usize> = (0..5)
            .filter(|&i| projected.vertex_markers[i].style.color == VERTEX_DERIVED_COLOR)
            .collect();
        assert_eq!(derived.len(), 1);
        let tag = projected.map.vertices()[derived[0]].tag;
        assert!(
            matches!(
                g.vertices[VertexId::from(slotmap::KeyData::from_ffi(tag))].kind,
                VertexKind::Derived { .. }
            ),
            "the color sits on the derived vertex's own marker"
        );
    }

    #[test]
    fn project_bakes_a_closed_triangle_into_two_areas_the_picked_face_fills() {
        let mut g = Graph::new();
        let a = g.add_vertex(lat_lon_to_unit(0.1, 0.0));
        let b = g.add_vertex(lat_lon_to_unit(-0.05, -0.05));
        let c = g.add_vertex(lat_lon_to_unit(-0.05, 0.05));
        g.add_edge(a, b).unwrap();
        g.add_edge(b, c).unwrap();
        g.add_edge(c, a).unwrap();
        let map = project(&g).map;
        assert_eq!(map.area_count(), 2, "a closed triangle splits the sphere into inside and outside");
        //the baked Area the editor would pick agrees with the DCEL face_at
        let inside = lat_lon_to_unit(0.0, 0.0);
        let tag = g.face_at(inside).data().as_ffi();
        let picked = map.area_at(inside.into(), g.probe_offset()).expect("the point is inside a face");
        assert_eq!(map.area_tag(picked), tag, "bruhl picks the same face the DCEL does");
    }
}
