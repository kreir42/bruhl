use crate::topo::graph::{EdgeId, VertexId};
use glam::DVec3;

//what the cursor is snapped to on the sphere, with priority vertex > edge > empty. resolution lives on the Editor (Editor::resolve_snap), which queries bruhl's baked SceneIndex and applies the snap policy
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SnapTarget {
    Vertex(VertexId),
    Edge { id: EdgeId, point: DVec3 }, //point is the nearest location on the arc (where a split would land)
    Empty(DVec3),
}
