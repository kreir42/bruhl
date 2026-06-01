use crate::{
    input::SnapTarget,
    sphere::{
        index::{EdgeIndex, VertexIndex},
        primitives::antipodal,
    },
    topo::graph::{ANTIPODAL_EPS, EdgeId, FaceId, Graph, TopoError, VertexId},
};
use glam::DVec3;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Tool {
    #[default]
    Select,
    Add,
    Remove,
    Label, //TODO
}

impl Tool {
    pub fn name(self) -> &'static str {
        match self {
            Tool::Select => "Select",
            Tool::Add => "Add",
            Tool::Remove => "Remove",
            Tool::Label => "Label",
        }
    }
}

//what the add tool's live preview would draw this frame if the user left-clicks
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Preview {
    pub ghost_vertex: Option<DVec3>,       //the vertex a click would create (none when snapped to an existing vertex)
    pub ghost_arc: Option<(DVec3, DVec3)>, //the edge a click would create, from the previous vertex to the target
}

pub struct Editor {
    pub graph: Graph,
    pub vertex_index: VertexIndex,
    pub edge_index: EdgeIndex,
    pub tool: Tool,
    pub always_cascade: bool, //remove tool option: if true, never bridge a degree-2 vertex, always cascade
    pub selected: Option<VertexId>,
    pub selected_face: Option<FaceId>, //label tool: the face the user last picked
    add_prev: Option<VertexId>,        //add tool's previous vertex: None = first-placement, Some = chaining
    geometry_dirty: bool,              //set whenever the rendered geometry changed
}

impl Default for Editor {
    fn default() -> Self {
        Self::new()
    }
}

impl Editor {
    pub fn new() -> Self {
        let graph = Graph::new();
        let mut edge_index = EdgeIndex::new();
        edge_index.rebuild(&graph);
        Self {
            graph,
            vertex_index: VertexIndex::new(),
            edge_index,
            tool: Tool::Select,
            always_cascade: false,
            selected: None,
            selected_face: None,
            add_prev: None,
            geometry_dirty: true,
        }
    }

    pub fn add_previous(&self) -> Option<VertexId> {
        self.add_prev
    }

    //return and reset the dirty flag. true means the renderer should rebuild its static geometry buffers
    pub fn take_geometry_dirty(&mut self) -> bool {
        std::mem::take(&mut self.geometry_dirty)
    }

    //switch tools. leaving Add ends any in-progress chain
    pub fn set_tool(&mut self, tool: Tool) {
        if tool != Tool::Add {
            self.add_prev = None;
        }
        self.tool = tool;
    }

    //esc key: end an in-progress add chain without creating anything
    pub fn escape(&mut self) {
        self.add_prev = None;
    }

    //a left-click resolved to a snap target, dispatched by the active tool
    pub fn on_click(&mut self, snap: SnapTarget) {
        match self.tool {
            Tool::Add => self.add_click(snap),
            Tool::Remove => self.remove_click(snap),
            Tool::Select => {
                self.selected = match snap {
                    SnapTarget::Vertex(v) => Some(v),
                    _ => None,
                };
            }
            Tool::Label => self.label_click(snap),
        }
    }

    //label tool: pick the face under the cursor. snapping is disabled for this tool, so the target is the raw sphere point. the Vertex/Edge arms are defensive and use the snapped position
    fn label_click(&mut self, snap: SnapTarget) {
        let p = match snap {
            SnapTarget::Empty(p) => p,
            SnapTarget::Edge { point, .. } => point,
            SnapTarget::Vertex(v) => self.graph.vertex_position(v),
        };
        self.selected_face = Some(self.graph.face_at(p));
    }

    //state machine for add tool
    fn add_click(&mut self, snap: SnapTarget) {
        match self.add_prev {
            None => match snap {
                //first placement: whatever is clicked becomes the previous vertex
                SnapTarget::Empty(p) => self.add_prev = Some(self.place_vertex(p)),
                SnapTarget::Vertex(v) => self.add_prev = Some(v),
                SnapTarget::Edge { id, point } => {
                    if let Ok(v) = self.split_edge_at(id, point) {
                        self.add_prev = Some(v);
                    }
                }
            },
            Some(prev) => match snap {
                //chaining: connect the previous vertex to the click target
                SnapTarget::Empty(p) => {
                    let v = self.place_vertex(p);
                    match self.connect(prev, v) {
                        Ok(_) => self.add_prev = Some(v),         //continue the chain
                        Err(_) => self.remove_isolated_vertex(v), //antipodal/invalid: ignore the click
                    }
                }
                SnapTarget::Vertex(v) => {
                    if v == prev {
                        return; //coincident with the previous vertex, ignore
                    }
                    if self.connect(prev, v).is_ok() {
                        self.add_prev = None; //connected to an existing vertex: end the chain
                    }
                    //a refused connection (antipodal/multi-edge) leaves the chain unchanged
                }
                SnapTarget::Edge { id, point } => {
                    if let Ok(v) = self.split_edge_at(id, point) {
                        let _ = self.connect(prev, v);
                        self.add_prev = None; //end the chain on an edge click
                    }
                }
            },
        }
    }

    //remove tool: vertices delete their incident edges (optionally bridging); edges delete just themselves
    fn remove_click(&mut self, snap: SnapTarget) {
        match snap {
            SnapTarget::Vertex(v) => self.remove_vertex_click(v),
            SnapTarget::Edge { id, .. } => self.remove_edge_click(id),
            SnapTarget::Empty(_) => {} //nothing under the cursor
        }
    }

    //remove an edge but leave its endpoint vertices in place
    fn remove_edge_click(&mut self, e: EdgeId) {
        if self.graph.remove_edge(e).is_err() {
            return;
        }
        self.apply_change();
        self.selected_face = None; //face ids bordering the edit are regenerated
    }

    //remove a vertex: branch on its degree
    fn remove_vertex_click(&mut self, v: VertexId) {
        let degree = self.graph.vertex_degree(v);
        let incident = self.graph.incident_edges(v);
        if degree == 2 && !self.always_cascade {
            //bridge the neighbours; add_edge refuses antipodal pairs and multi-edges, falling back to plain removal
            let n0 = self.graph.edge_other_end(incident[0], v);
            let n1 = self.graph.edge_other_end(incident[1], v);
            let _ = self.graph.add_edge(n0, n1);
        }
        //remove edges
        for &e in &incident {
            let _ = self.graph.remove_edge(e);
        }
        //remove vertex
        let _ = self.graph.remove_vertex(v);
        if self.selected == Some(v) {
            self.selected = None;
        }
        if self.add_prev == Some(v) {
            self.add_prev = None;
        }
        self.apply_change(); //one batch covering the bridge, the removed edges, and the removed vertex
        self.selected_face = None; //face ids bordering the edit are regenerated
    }

    //the add tool preview for the current snap target, or None when not chaining
    pub fn preview(&self, snap: SnapTarget) -> Option<Preview> {
        if self.tool != Tool::Add {
            return None;
        }
        let prev = self.add_prev?;
        let prev_pos = self.graph.vertex_position(prev);
        let target_pos = match snap {
            SnapTarget::Empty(p) => p,
            SnapTarget::Edge { point, .. } => point,
            SnapTarget::Vertex(v) => self.graph.vertex_position(v),
        };
        let ghost_vertex = match snap {
            SnapTarget::Vertex(_) => None, //existing vertex. a click creates no new vertex
            _ => Some(target_pos),
        };
        let snapped_to_prev = matches!(snap, SnapTarget::Vertex(v) if v == prev);
        let ghost_arc = if snapped_to_prev || antipodal(prev_pos, target_pos, ANTIPODAL_EPS) {
            None
        } else {
            Some((prev_pos, target_pos))
        };
        Some(Preview { ghost_vertex, ghost_arc })
    }

    //drain the graph's pending change set and apply it to both spatial indices, marking geometry dirty if anything changed
    fn apply_change(&mut self) {
        let change = self.graph.take_change();
        if change.vertices_added.is_empty() && change.vertices_removed.is_empty() && change.edges_added.is_empty() && change.edges_removed.is_empty()
        {
            return;
        }
        for v in change.vertices_removed {
            self.vertex_index.remove(v);
        }
        for v in change.vertices_added {
            self.vertex_index.insert(v, self.graph.vertex_position(v));
        }
        for e in change.edges_removed {
            self.edge_index.remove(e);
        }
        for e in change.edges_added {
            self.edge_index.insert(&self.graph, e);
        }
        self.geometry_dirty = true;
    }

    fn place_vertex(&mut self, pos: DVec3) -> VertexId {
        let v = self.graph.add_vertex(pos);
        self.apply_change();
        v
    }

    fn remove_isolated_vertex(&mut self, v: VertexId) {
        let _ = self.graph.remove_vertex(v);
        self.apply_change();
    }

    fn connect(&mut self, a: VertexId, b: VertexId) -> Result<EdgeId, TopoError> {
        let e = self.graph.add_edge(a, b)?;
        self.apply_change(); //add_edge may have created derived vertices and split edges at crossings
        self.selected_face = None; //face ids bordering the edit are regenerated
        Ok(e)
    }

    fn split_edge_at(&mut self, e: EdgeId, pos: DVec3) -> Result<VertexId, TopoError> {
        let v = self.graph.split_edge(e, pos)?;
        self.apply_change();
        self.selected_face = None; //face ids bordering the edit are regenerated
        Ok(v)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{input::resolve_snap, sphere::primitives::lat_lon_to_unit};

    //helper: resolve a click at a sphere point through the editor's own indices
    fn snap_at(ed: &Editor, p: DVec3) -> SnapTarget {
        resolve_snap(&ed.graph, &ed.vertex_index, &ed.edge_index, p, 0.04)
    }

    #[test]
    fn add_tool_chains_vertices_into_a_polyline() {
        let mut ed = Editor::new();
        ed.set_tool(Tool::Add);
        let p0 = lat_lon_to_unit(0.0, 0.0);
        let p1 = lat_lon_to_unit(0.2, 0.0);
        let p2 = lat_lon_to_unit(0.2, 0.2);
        ed.on_click(snap_at(&ed, p0)); //first placement -> dangling vertex
        assert!(ed.add_previous().is_some());
        assert_eq!(ed.graph.vertices.len(), 1);
        ed.on_click(snap_at(&ed, p1)); //new vertex + edge
        ed.on_click(snap_at(&ed, p2)); //new vertex + edge
        assert_eq!(ed.graph.vertices.len(), 3);
        assert_eq!(ed.graph.edges.len(), 2);
        assert_eq!(ed.vertex_index.len(), 3);
    }

    #[test]
    fn add_tool_clicking_existing_vertex_ends_chain() {
        let mut ed = Editor::new();
        ed.set_tool(Tool::Add);
        let a = lat_lon_to_unit(0.0, 0.0);
        let b = lat_lon_to_unit(0.2, 0.0);
        let c = lat_lon_to_unit(0.1, 0.2);
        ed.on_click(snap_at(&ed, a)); //prev = a
        ed.on_click(snap_at(&ed, b)); //new b, edge a-b
        ed.on_click(snap_at(&ed, c)); //new c, edge b-c
        ed.on_click(snap_at(&ed, a)); //close the loop back onto the first vertex
        assert_eq!(ed.graph.vertices.len(), 3);
        assert_eq!(ed.graph.edges.len(), 3, "the closing edge c-a completes the triangle");
        assert!(ed.add_previous().is_none(), "clicking an existing vertex ends the chain");
    }

    #[test]
    fn add_tool_escape_ends_chain_without_creating() {
        let mut ed = Editor::new();
        ed.set_tool(Tool::Add);
        ed.on_click(snap_at(&ed, lat_lon_to_unit(0.0, 0.0)));
        ed.on_click(snap_at(&ed, lat_lon_to_unit(0.2, 0.0)));
        let edges_before = ed.graph.edges.len();
        ed.escape();
        assert!(ed.add_previous().is_none());
        ed.on_click(snap_at(&ed, lat_lon_to_unit(0.4, 0.0))); //first-placement again, no edge
        assert_eq!(ed.graph.edges.len(), edges_before, "no edge added after escape");
    }

    #[test]
    fn add_tool_antipodal_chain_click_is_ignored() {
        let mut ed = Editor::new();
        ed.set_tool(Tool::Add);
        ed.on_click(snap_at(&ed, lat_lon_to_unit(0.0, 0.0))); //prev at +X
        let prev = ed.add_previous();
        //click the antipode (empty space): edge is refused, vertex must not linger
        ed.on_click(snap_at(&ed, DVec3::new(-1.0, 0.0, 0.0)));
        assert_eq!(ed.graph.vertices.len(), 1, "the antipodal vertex was rolled back");
        assert_eq!(ed.graph.edges.len(), 0);
        assert_eq!(ed.vertex_index.len(), 1);
        assert_eq!(ed.add_previous(), prev, "still chaining from the same previous vertex");
    }

    #[test]
    fn add_tool_clicking_edge_splits_and_chains() {
        let mut ed = Editor::new();
        ed.set_tool(Tool::Add);
        //build a standalone edge a-b
        let a = lat_lon_to_unit(0.0, -0.2);
        let b = lat_lon_to_unit(0.0, 0.2);
        ed.on_click(snap_at(&ed, a));
        ed.on_click(snap_at(&ed, b));
        ed.escape(); //drop the chain; we have one edge a-b
        assert_eq!(ed.graph.edges.len(), 1);
        //first-placement click on the edge midpoint splits it
        ed.on_click(snap_at(&ed, lat_lon_to_unit(0.02, 0.0)));
        assert_eq!(ed.graph.edges.len(), 2, "edge split into two");
        assert_eq!(ed.graph.vertices.len(), 3);
        assert!(ed.add_previous().is_some(), "the split vertex becomes the previous vertex");
    }

    #[test]
    fn remove_tool_degree_two_bridges_neighbors() {
        //path a-b-c: removing b (degree 2) bridges a and c with one edge
        let mut ed = Editor::new();
        ed.set_tool(Tool::Add);
        let a = lat_lon_to_unit(0.0, -0.2);
        let b = lat_lon_to_unit(0.0, 0.0);
        let c = lat_lon_to_unit(0.0, 0.2);
        ed.on_click(snap_at(&ed, a));
        ed.on_click(snap_at(&ed, b));
        ed.on_click(snap_at(&ed, c));
        ed.escape();
        assert_eq!(ed.graph.edges.len(), 2);
        ed.set_tool(Tool::Remove);
        ed.on_click(snap_at(&ed, b));
        assert_eq!(ed.graph.vertices.len(), 2, "b removed");
        assert_eq!(ed.graph.edges.len(), 1, "a and c bridged by a single edge");
        assert_eq!(ed.vertex_index.len(), 2);
    }

    #[test]
    fn remove_tool_degree_two_with_always_cascade_drops_both_edges() {
        let mut ed = Editor::new();
        ed.set_tool(Tool::Add);
        let a = lat_lon_to_unit(0.0, -0.2);
        let b = lat_lon_to_unit(0.0, 0.0);
        let c = lat_lon_to_unit(0.0, 0.2);
        ed.on_click(snap_at(&ed, a));
        ed.on_click(snap_at(&ed, b));
        ed.on_click(snap_at(&ed, c));
        ed.escape();
        ed.always_cascade = true;
        ed.set_tool(Tool::Remove);
        ed.on_click(snap_at(&ed, b));
        assert_eq!(ed.graph.edges.len(), 0, "always-cascade removes both edges, no bridge");
        assert_eq!(ed.graph.vertices.len(), 2);
    }

    #[test]
    fn remove_tool_high_degree_cascades_all_incident_edges() {
        //a star: center connected to three arms; removing the center drops all three edges
        let mut ed = Editor::new();
        ed.set_tool(Tool::Add);
        let center = lat_lon_to_unit(0.0, 0.0);
        for arm in [lat_lon_to_unit(0.2, 0.0), lat_lon_to_unit(-0.2, 0.0), lat_lon_to_unit(0.0, 0.2)] {
            ed.on_click(snap_at(&ed, center));
            ed.on_click(snap_at(&ed, arm));
            ed.escape();
        }
        let center_id = ed.vertex_index.nearest(center).unwrap().0;
        assert_eq!(ed.graph.vertex_degree(center_id), 3);
        ed.set_tool(Tool::Remove);
        ed.on_click(SnapTarget::Vertex(center_id));
        assert_eq!(ed.graph.edges.len(), 0, "all incident edges cascaded");
        assert_eq!(ed.graph.vertices.len(), 3, "the three arm vertices remain (dangling)");
    }

    #[test]
    fn remove_tool_clicking_edge_removes_edge_but_keeps_endpoints() {
        //path a-b-c: clicking the a-b edge deletes only that edge, leaving both endpoints
        let mut ed = Editor::new();
        ed.set_tool(Tool::Add);
        let a = lat_lon_to_unit(0.0, -0.2);
        let b = lat_lon_to_unit(0.0, 0.0);
        let c = lat_lon_to_unit(0.0, 0.2);
        ed.on_click(snap_at(&ed, a));
        ed.on_click(snap_at(&ed, b));
        ed.on_click(snap_at(&ed, c));
        ed.escape();
        assert_eq!(ed.graph.edges.len(), 2);
        ed.set_tool(Tool::Remove);
        let snap = snap_at(&ed, lat_lon_to_unit(0.0, -0.1)); //midpoint of the a-b arc
        assert!(matches!(snap, SnapTarget::Edge { .. }), "the click resolves to the a-b edge");
        ed.on_click(snap);
        assert_eq!(ed.graph.edges.len(), 1, "only the clicked edge removed");
        assert_eq!(ed.graph.vertices.len(), 3, "endpoint vertices remain");
        assert_eq!(ed.vertex_index.len(), 3);
    }

    #[test]
    fn preview_only_while_chaining() {
        let mut ed = Editor::new();
        ed.set_tool(Tool::Add);
        let target = SnapTarget::Empty(lat_lon_to_unit(0.1, 0.1));
        assert!(ed.preview(target).is_none(), "no preview before the first placement");
        ed.on_click(snap_at(&ed, lat_lon_to_unit(0.0, 0.0)));
        let pv = ed.preview(target).expect("preview while chaining");
        assert!(pv.ghost_vertex.is_some());
        assert!(pv.ghost_arc.is_some());
    }

    #[test]
    fn preview_suppresses_arc_for_antipodal_target() {
        let mut ed = Editor::new();
        ed.set_tool(Tool::Add);
        ed.on_click(snap_at(&ed, lat_lon_to_unit(0.0, 0.0))); //prev at +X
        let pv = ed.preview(SnapTarget::Empty(DVec3::new(-1.0, 0.0, 0.0))).unwrap();
        assert!(pv.ghost_arc.is_none(), "no ghost arc to an antipodal target");
        assert!(pv.ghost_vertex.is_some());
    }
}
