use crate::{
    sphere::index::{EdgeIndex, VertexIndex},
    topo::graph::{EdgeId, Graph, VertexId},
};
use glam::DVec3;

pub const DEFAULT_SNAP_RADIUS_RAD: f64 = 0.0025; //default snap tolerance
pub const DEFAULT_SNAP_RADIUS_PX: f64 = 8.0; //pixel-based snap tolerance (egui points); the effective radius is max() of this (converted to radians) and the radian one

//what the cursor is snapped to on the sphere, with priority vertex > edge > empty
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SnapTarget {
    Vertex(VertexId),
    Edge { id: EdgeId, point: DVec3 }, //point is the nearest location on the arc (where a split would land)
    Empty(DVec3),
}

//return nearest indexed vertex within snap_radius of point
pub fn pick_vertex(index: &VertexIndex, point: DVec3, snap_radius: f64) -> Option<VertexId> {
    index.nearest(point).filter(|&(_, dist)| dist <= snap_radius).map(|(id, _)| id)
}

//return what the cursor at point snaps to, following the vertex > edge > empty priority
pub fn resolve_snap(graph: &Graph, edges: &EdgeIndex, point: DVec3, snap_radius: f64) -> SnapTarget {
    if let Some(v) = pick_vertex(graph.vertex_index(), point, snap_radius) {
        return SnapTarget::Vertex(v);
    }
    if let Some((id, on_arc)) = edges.pick(graph, point, snap_radius) {
        return SnapTarget::Edge { id, point: on_arc };
    }
    SnapTarget::Empty(point)
}

#[cfg(test)]
mod tests {
    use super::*;
    use bruhl::sphere::primitives::lat_lon_to_unit;

    //build a graph + synced edge index with a single edge a-b near +X
    fn graph_with_one_edge() -> (Graph, EdgeIndex, VertexId, VertexId, EdgeId) {
        let mut g = Graph::new();
        let a = g.add_vertex(lat_lon_to_unit(0.0, -0.1));
        let b = g.add_vertex(lat_lon_to_unit(0.0, 0.1));
        let e = g.add_edge(a, b).unwrap();
        let mut ei = EdgeIndex::new();
        ei.rebuild(&g);
        (g, ei, a, b, e)
    }

    #[test]
    fn pick_vertex_respects_radius() {
        let (g, _, a, _, _) = graph_with_one_edge();
        assert_eq!(pick_vertex(g.vertex_index(), lat_lon_to_unit(0.005, -0.1), 0.05), Some(a));
        assert_eq!(pick_vertex(g.vertex_index(), lat_lon_to_unit(0.5, -0.1), 0.05), None);
    }

    #[test]
    fn resolve_snap_follows_priority() {
        let (g, ei, a, _, e) = graph_with_one_edge();
        //right on a vertex -> vertex wins even though the edge is also near
        assert_eq!(resolve_snap(&g, &ei, lat_lon_to_unit(0.0, -0.1), 0.05), SnapTarget::Vertex(a));
        //near the edge midpoint but away from both vertices -> edge
        match resolve_snap(&g, &ei, lat_lon_to_unit(0.01, 0.0), 0.05) {
            SnapTarget::Edge { id, point } => {
                assert_eq!(id, e);
                assert!(point.y.abs() < 1e-6, "edge snap point lies on the arc");
            }
            other => panic!("expected edge snap, got {other:?}"),
        }
        //far from everything -> empty at the queried point
        let far = lat_lon_to_unit(0.8, 0.0);
        assert_eq!(resolve_snap(&g, &ei, far, 0.05), SnapTarget::Empty(far));
    }
}
