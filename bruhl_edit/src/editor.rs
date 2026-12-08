use crate::{
    history::{DEFAULT_BUDGET, History},
    input::SnapTarget,
    scene::project,
    topo::graph::{ANTIPODAL_EPS, DEFAULT_EPSILON, EdgeId, FaceId, Graph, TopoError, VertexId},
};
use bruhl::{
    __private::geo::{antipodal, nearest_point_on_arc},
    AreaId, Color, Hit, HitTarget, Map, Marker, Markers,
};
use glam::DVec3;
use slotmap::{Key, KeyData};
use std::sync::Arc;

const FACE_HIGHLIGHT_COLOR: Color = Color::rgba(1.0, 0.9, 0.45, 0.28); //translucent tint the Label tool paints over the picked face

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Tool {
    #[default]
    Add,
    Remove,
    Move,
    Label, //TODO
    Place, //an app's points (bruhl_editor's places): the canvas reports clicks and drags on them, and the editor does nothing
}

impl Tool {
    pub fn name(self) -> &'static str {
        match self {
            Tool::Add => "Add",
            Tool::Remove => "Remove",
            Tool::Move => "Move",
            Tool::Label => "Label",
            Tool::Place => "Place",
        }
    }

    //whether the tool works on the vertices and edges, so the canvas shows the vertices
    pub fn edits_geometry(self) -> bool {
        matches!(self, Tool::Add | Tool::Remove | Tool::Move)
    }
}

//what the add tool's live preview would draw this frame if the user left-clicks
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Preview {
    pub ghost_vertex: Option<DVec3>,       //the vertex a click would create (none when snapped to an existing vertex)
    pub ghost_arc: Option<(DVec3, DVec3)>, //the edge a click would create, from the previous vertex to the target
    pub valid: bool,                       //false when a click would be refused
}

//what the move tool's live preview would draw this frame while a vertex is being dragged
#[derive(Clone, Debug, PartialEq)]
pub struct MovePreview {
    pub ghost_vertex: Option<DVec3>, //the vertex's prospective new position (none when snapping onto an existing vertex)
    pub ghost_arcs: Vec<(DVec3, DVec3, bool)>, //one ghost edge from the new position to each real former neighbor, with whether reconnecting it would be allowed
    pub vertex_valid: bool, //false when the destination or any neighbor edge is antipodal or would break the minimum feature size, which refuses the whole release
}

//the dragged vertex and the bits of topology a release will rebuild, captured once at drag start so the drag itself mutates nothing
#[derive(Clone, Debug)]
struct MoveDrag {
    vertex: VertexId,
    neighbors: Vec<VertexId>,     //real far endpoints of the vertex's edges, derived crossings walked through
    own_subedges: Vec<EdgeId>,    //every sub-edge along those real edges
    own_crossings: Vec<VertexId>, //derived crossings lying on those real edges
}

//app data that undo covers along with the graph, e.g. bruhl_editor's groups and colors. after_edit runs after each edit that changed the graph, in the same undo step, so the data can follow it (drop ids no face has any more)
pub trait EditData: Clone + Default {
    fn after_edit(&mut self, _graph: &Graph) {}
}

impl EditData for () {}

pub struct Editor<D: EditData = ()> {
    pub graph: Graph, //read it freely, but change it through the editor's methods, so every change is one undo step
    data: D,
    history: History<(Graph, D)>,
    state_id: u64, //names the current graph and data: a new edit takes a fresh one, undo and redo restore theirs, so an app compares it with the id it saved
    next_id: u64,
    changed: bool,          //set by whatever changes the graph during one step, which step() turns into an undo entry
    merge_key: Option<u64>, //the key of the edit_merging that made the last undo step, which the same key's next edits join
    pub tool: Tool,
    pub always_cascade: bool,          //remove tool option: if true, never bridge a degree-2 vertex, always cascade
    pub selected_face: Option<FaceId>, //label tool: the face the user last picked
    add_prev: Option<VertexId>,        //add tool's previous vertex: None = first-placement, Some = chaining
    move_drag: Option<MoveDrag>,       //move tool: Some only while a vertex drag is in progress
    geometry_dirty: bool,              //set whenever the geometry changed; drained by sync into the baked map
    map: Arc<Map>, //bruhl's baked runtime model, re-projected from the graph after every edit; cursor picking queries it. Arc so the editor and the resident Bruhl share one copy
    vertex_markers: Vec<Marker>, //the vertex sprites, re-derived with the map; the app refills its Markers set from them when the map changes
}

impl<D: EditData> Default for Editor<D> {
    fn default() -> Self {
        Self::with_data(Graph::with_epsilon(DEFAULT_EPSILON), D::default())
    }
}

impl Editor {
    pub fn new() -> Self {
        Self::with_epsilon(DEFAULT_EPSILON)
    }

    //construct an editor over a fresh map with a chosen minimum feature size
    pub fn with_epsilon(epsilon: f64) -> Self {
        Self::with_data(Graph::with_epsilon(epsilon), ())
    }

    //construct an editor over a graph loaded from a project file (io::load rebuilds the graph's own vertex index), resetting tool/selection state and baking the initial map
    pub fn from_project(graph: Graph) -> Self {
        Self::with_data(graph, ())
    }
}

impl<D: EditData> Editor<D> {
    //an editor over a graph and its app data, with no history: bake the initial map so picking and rendering work before the first edit
    pub fn with_data(graph: Graph, data: D) -> Self {
        let mut ed = Self {
            graph,
            data,
            history: History::new(DEFAULT_BUDGET),
            state_id: 0,
            next_id: 1,
            changed: false,
            merge_key: None,
            tool: Tool::Add,
            always_cascade: false,
            selected_face: None,
            add_prev: None,
            move_drag: None,
            geometry_dirty: true,
            map: Arc::new(Map::default()),
            vertex_markers: Vec::new(),
        };
        ed.sync();
        ed
    }

    pub fn add_previous(&self) -> Option<VertexId> {
        self.add_prev
    }

    pub fn data(&self) -> &D {
        &self.data
    }

    //names the current state; see state_id's field
    pub fn state_id(&self) -> u64 {
        self.state_id
    }

    //run one user action as one undo step: snapshot first, and keep the snapshot only if the action changed something
    fn step(&mut self, action: impl FnOnce(&mut Self)) {
        let before = (self.graph.clone(), self.data.clone());
        self.changed = false;
        action(self);
        if std::mem::take(&mut self.changed) {
            self.data.after_edit(&self.graph);
            self.history.push(before, self.state_id, self.graph.approx_bytes());
            self.new_state();
            self.merge_key = None;
        }
        self.sync();
    }

    fn new_state(&mut self) {
        self.state_id = self.next_id;
        self.next_id += 1;
    }

    //edit, but joining the undo step the previous edit made when that was an edit_merging with the same key: a color dragged through a hundred values is one step
    pub fn edit_merging(&mut self, key: u64, edit: impl FnOnce(&mut Graph, &mut D) -> bool) -> bool {
        if self.merge_key != Some(key) {
            let changed = self.edit(edit);
            if changed {
                self.merge_key = Some(key);
            }
            return changed;
        }
        let changed = edit(&mut self.graph, &mut self.data);
        if changed {
            self.apply_change();
            self.changed = false;
            self.data.after_edit(&self.graph);
            self.new_state();
            self.sync();
        }
        changed
    }

    //an app-level edit of the graph and data as one undo step, e.g. renaming an id across faces and groups. edit returns whether it changed anything; one that returns false must have left both as they were
    pub fn edit(&mut self, edit: impl FnOnce(&mut Graph, &mut D) -> bool) -> bool {
        let mut changed = false;
        self.step(|ed| {
            changed = edit(&mut ed.graph, &mut ed.data);
            ed.changed = changed;
            ed.apply_change();
        });
        changed
    }

    //swap in a whole new graph (e.g. a re-import) as one undo step, keeping the data, which after_edit then fits to it
    pub fn replace_graph(&mut self, graph: Graph) {
        self.step(|ed| {
            ed.graph = graph;
            ed.graph.take_change();
            ed.changed = true;
            ed.geometry_dirty = true;
            ed.end_gestures();
        });
    }

    //a fresh start: this graph and data, no history
    pub fn reset(&mut self, graph: Graph, data: D) {
        let tool = self.tool;
        *self = Self::with_data(graph, data);
        self.tool = tool;
    }

    pub fn can_undo(&self) -> bool {
        self.history.can_undo()
    }

    pub fn can_redo(&self) -> bool {
        self.history.can_redo()
    }

    pub fn undo(&mut self) -> bool {
        let current = (self.graph.clone(), self.data.clone());
        let bytes = self.graph.approx_bytes();
        let Some(((graph, data), id)) = self.history.undo(current, self.state_id, bytes) else {
            return false;
        };
        self.restore(graph, data, id);
        true
    }

    pub fn redo(&mut self) -> bool {
        let current = (self.graph.clone(), self.data.clone());
        let bytes = self.graph.approx_bytes();
        let Some(((graph, data), id)) = self.history.redo(current, self.state_id, bytes) else {
            return false;
        };
        self.restore(graph, data, id);
        true
    }

    fn restore(&mut self, graph: Graph, data: D, id: u64) {
        self.merge_key = None;
        self.graph = graph;
        self.data = data;
        self.state_id = id;
        self.geometry_dirty = true;
        self.end_gestures();
        self.sync();
    }

    //drop what points into a graph that just changed under the tools: a chain's last vertex, a drag, a selection whose face is gone
    fn end_gestures(&mut self) {
        self.add_prev = None;
        self.move_drag = None;
        if self.selected_face.is_some_and(|f| !self.graph.faces.contains_key(f)) {
            self.selected_face = None;
        }
    }

    //re-bake the graph into a new runtime map, if an edit changed the geometry. called at the end of every edit, so the map the renderer and cursor picking read is always current
    fn sync(&mut self) {
        if !std::mem::take(&mut self.geometry_dirty) {
            return;
        }
        let projected = project(&self.graph);
        self.map = Arc::new(projected.map);
        self.vertex_markers = projected.vertex_markers;
    }

    //the baked runtime map, cloned cheaply for the per-frame render callback
    pub fn map(&self) -> Arc<Map> {
        self.map.clone()
    }

    //the vertex sprites for the current map, one per map vertex
    pub fn vertex_markers(&self) -> &[Marker] {
        &self.vertex_markers
    }

    //resolve what the cursor at point snaps to, vertex > edge > empty, querying the baked map and mapping its ids back to graph ids through their tags. the snap *policy* (priority, the move-tool exclusions below) is the editor's; the geometry is bruhl's
    pub fn resolve_snap(&self, point: DVec3, snap_radius: f64) -> SnapTarget {
        if let Some(v) = self.snap_vertex(point, snap_radius) {
            return SnapTarget::Vertex(v);
        }
        if let Some((edge, on_arc)) = self.map.nearest_edge(point.into(), snap_radius) {
            return SnapTarget::Edge {
                id: EdgeId::from(KeyData::from_ffi(self.map.edge_tag(edge))),
                point: on_arc.into(),
            };
        }
        SnapTarget::Empty(point)
    }

    //nearest vertex within snap_radius of point, via the baked map
    fn snap_vertex(&self, point: DVec3, snap_radius: f64) -> Option<VertexId> {
        let (vertex, _) = self.map.nearest_vertex(point.into(), snap_radius)?;
        Some(VertexId::from(KeyData::from_ffi(self.map.vertex_tag(vertex))))
    }

    //switch tools. leaving Add ends any in-progress chain; leaving Move cancels any in-progress drag
    pub fn set_tool(&mut self, tool: Tool) {
        if tool != Tool::Add {
            self.add_prev = None;
        }
        if tool != Tool::Move {
            self.move_drag = None;
        }
        self.tool = tool;
    }

    //esc key: end an in-progress add chain or cancel an in-progress move, without creating anything
    pub fn escape(&mut self) {
        self.add_prev = None;
        self.move_drag = None;
    }

    //a left-click resolved to a snap target, dispatched by the active tool, then the map is re-baked if the edit changed the geometry. the Label tool picks with select_area instead
    pub fn on_click(&mut self, snap: SnapTarget) {
        self.step(|ed| match ed.tool {
            Tool::Add => ed.add_click(snap),
            Tool::Remove => ed.remove_click(snap),
            Tool::Move | Tool::Label | Tool::Place => {}
        });
    }

    //a MapView pick as a snap target, mapped back to graph ids through the tags: a sprite of vertices (each tagged like its vertex), or an edge at its nearest point to the cursor's surface point. None for any other hit
    pub fn snap_from_hit(&self, hit: Hit, vertices: &Markers) -> Option<SnapTarget> {
        match hit.target {
            HitTarget::Marker { id, .. } => Some(SnapTarget::Vertex(VertexId::from(KeyData::from_ffi(vertices.get(id)?.tag)))),
            HitTarget::Edge { id: e, .. } => {
                let edge = &self.map.edges()[e.index()];
                let (a, b) = (
                    self.map.vertices()[edge.v0.index()].pos.into(),
                    self.map.vertices()[edge.v1.index()].pos.into(),
                );
                Some(SnapTarget::Edge {
                    id: EdgeId::from(KeyData::from_ffi(self.map.edge_tag(e))),
                    point: nearest_point_on_arc(hit.point?.into(), a, b),
                })
            }
            HitTarget::Label { .. } | HitTarget::Path { .. } | HitTarget::Area { .. } => None,
        }
    }

    //label tool: select the face of the picked area of the current map, or none
    pub fn select_area(&mut self, area: Option<AreaId>) {
        self.selected_face = area.map(|area| self.area_face(area));
    }

    //the graph face an area of the current map was baked from
    pub fn area_face(&self, area: AreaId) -> FaceId {
        FaceId::from(KeyData::from_ffi(self.map.area_tag(area)))
    }

    //the area of the current map a face was baked into
    pub fn face_area(&self, face: FaceId) -> Option<AreaId> {
        self.map.area_by_tag(face.data().as_ffi())
    }

    //the area of the current map the Label tool tints, and its tint; None with no pick. every other area stays at the MapMode's transparent default
    pub fn tinted_area(&self) -> Option<(AreaId, Color)> {
        Some((self.face_area(self.selected_face?)?, FACE_HIGHLIGHT_COLOR))
    }

    //the selected face's label name, or None when no face is selected or the selected face is unlabeled
    pub fn selected_face_label(&self) -> Option<&str> {
        let lid = self.graph.faces.get(self.selected_face?)?.label?;
        Some(self.graph.labels[lid].name.as_str())
    }

    //set the selected face's label to name (trimmed). empty clears it; an existing label is renamed in place, otherwise a new one is created. no-op without a selected face
    pub fn set_selected_face_label(&mut self, name: &str) {
        let Some(f) = self.selected_face else { return };
        let name = name.trim();
        if self.selected_face_label().unwrap_or_default() == name {
            return;
        }
        self.step(|ed| {
            let existing = ed.graph.faces.get(f).and_then(|face| face.label);
            if name.is_empty() {
                let _ = ed.graph.set_face_label(f, None);
            } else if let Some(lid) = existing {
                ed.graph.labels[lid].name = name.to_owned();
            } else {
                let lid = ed.graph.add_label(name);
                let _ = ed.graph.set_face_label(f, Some(lid));
            }
            ed.changed = true;
        });
    }

    //state machine for add tool
    fn add_click(&mut self, snap: SnapTarget) {
        match self.add_prev {
            None => match snap {
                //first placement: whatever is clicked becomes the previous vertex
                SnapTarget::Empty(p) => {
                    if let Ok(v) = self.place_vertex(p) {
                        self.add_prev = Some(v);
                    }
                }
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
                    let Ok(v) = self.place_vertex(p) else {
                        return; //too close to an existing feature: the chain stays where it was
                    };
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
        self.selected_face = None; //the edit may have split or removed the selected face
    }

    //remove a vertex: branch on its degree
    fn remove_vertex_click(&mut self, v: VertexId) {
        //a refused bridge falls back to plain removal: the user asked for the vertex to go
        let bridged = self.graph.vertex_degree(v) == 2 && !self.always_cascade && self.bridge_and_remove_degree2(v);
        if !bridged {
            for e in self.graph.incident_edges(v) {
                let _ = self.graph.remove_edge(e);
            }
            let _ = self.graph.remove_vertex(v);
        }
        if self.add_prev == Some(v) {
            self.add_prev = None;
        }
        self.apply_change(); //one batch covering the bridge, the removed edges, and the removed vertex
        self.selected_face = None; //the edit may have split or removed the selected face
    }

    //replace a degree-2 vertex and its two edges with a single edge between its neighbors, returning whether it did; on false the vertex and its edges are untouched. a clean dissolve keeps both bordering faces' labels
    fn bridge_and_remove_degree2(&mut self, v: VertexId) -> bool {
        self.graph.try_dissolve_vertex(v) || self.graph.try_bridge_vertex(v)
    }

    //the add tool preview for the current snap target. before a chain starts, only a refused first placement on empty sphere has one: a red ghost vertex where the click would do nothing
    pub fn preview(&self, snap: SnapTarget) -> Option<Preview> {
        if self.tool != Tool::Add {
            return None;
        }
        let Some(prev) = self.add_prev else {
            return match snap {
                SnapTarget::Empty(p) if !self.graph.pos_clears_features(p, &[], &[]) => Some(Preview {
                    ghost_vertex: Some(p),
                    ghost_arc: None,
                    valid: false,
                }),
                _ => None,
            };
        };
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
        if snapped_to_prev {
            return Some(Preview {
                ghost_vertex,
                ghost_arc: None,
                valid: true,
            }); //coincident with the previous vertex: no-op
        }
        //an unsnapped (Ctrl) target can sit right on the previous vertex, e.g. the frame after a Ctrl+click placed it: no arc to draw, and the click is refused as too close
        if (target_pos - prev_pos).length() < 1e-9 || antipodal(prev_pos, target_pos, ANTIPODAL_EPS) {
            return Some(Preview {
                ghost_vertex,
                ghost_arc: None,
                valid: false,
            }); //undefined great-circle arc
        }
        //the click places a new vertex unless it lands on an existing one; the new edge's own endpoints are excluded from the feature-size tests
        let exclude_v: Vec<VertexId> = match snap {
            SnapTarget::Vertex(v) => vec![prev, v],
            _ => vec![prev],
        };
        //the arc test checks other vertices against the new edge, but not a new end vertex against other edges
        let end_clear = match snap {
            SnapTarget::Empty(p) => self.graph.pos_clears_features(p, &[], &[]),
            _ => true,
        };
        let valid = end_clear && self.graph.arc_feature_ok(prev_pos, target_pos, &exclude_v, &[]);
        Some(Preview {
            ghost_vertex,
            ghost_arc: Some((prev_pos, target_pos)),
            valid,
        })
    }

    //true while a move-tool vertex drag is in progress
    pub fn move_active(&self) -> bool {
        self.move_drag.is_some()
    }

    //begin dragging v: capture its real edges (walking through derived crossings)
    pub fn begin_move(&mut self, v: VertexId) {
        let (neighbors, own_subedges, own_crossings) = self.graph.real_edges_of(v);
        self.move_drag = Some(MoveDrag {
            vertex: v,
            neighbors,
            own_subedges,
            own_crossings,
        });
    }

    //resolve the release target for the dragged vertex. snapping excludes the vertex's own sub-edges and own crossings; snapping onto the vertex itself stays a no-op
    pub fn move_destination_snap(&self, point: DVec3, disable_snap: bool, snap_radius: f64) -> SnapTarget {
        if disable_snap {
            return SnapTarget::Empty(point);
        }
        let snap = self.resolve_snap(point, snap_radius);
        let Some(md) = &self.move_drag else { return snap };
        match snap {
            SnapTarget::Vertex(u) if md.own_crossings.contains(&u) => SnapTarget::Empty(point),
            SnapTarget::Edge { id, .. } if md.own_subedges.contains(&id) => SnapTarget::Empty(point),
            other => other,
        }
    }

    //the move-tool preview for the current destination snap: a ghost vertex at the new position and a ghost arc to each real former neighbor
    pub fn move_preview(&self, snap: SnapTarget) -> Option<MovePreview> {
        let md = self.move_drag.as_ref()?;
        let dest = match snap {
            SnapTarget::Empty(p) => p,
            SnapTarget::Edge { point, .. } => point,
            SnapTarget::Vertex(u) => self.graph.vertex_position(u),
        };
        let ghost_vertex = match snap {
            SnapTarget::Vertex(_) => None, //landing on an existing vertex creates no new vertex
            _ => Some(dest),
        };
        let mut ghost_arcs = Vec::new();
        //the dragged vertex and its crossings leave with the release, along with its sub-edges; a split target's own edge is the one feature a split point may touch
        let mut gone_v = md.own_crossings.clone();
        gone_v.push(md.vertex);
        let mut vertex_valid = match snap {
            SnapTarget::Empty(p) => self.graph.pos_clears_features(p, &gone_v, &md.own_subedges),
            SnapTarget::Edge { id, point } => {
                let exclude_e: Vec<EdgeId> = md.own_subedges.iter().copied().chain([id]).collect();
                self.graph.pos_clears_features(point, &gone_v, &exclude_e)
            }
            SnapTarget::Vertex(_) => true,
        };
        for &n in &md.neighbors {
            if !self.graph.vertices.contains_key(n) {
                continue;
            }
            let npos = self.graph.vertex_position(n);
            if (dest - npos).length() < 1e-9 {
                continue; //the destination snapped onto this neighbor: no edge to draw
            }
            if antipodal(dest, npos, ANTIPODAL_EPS) {
                vertex_valid = false; //undefined great-circle arc: undrawable, flag the move as refusing this edge
                continue;
            }
            //the dragged vertex's own edges and derived crossings are excluded, as are the new edge's own endpoints: the far neighbor and a merge target
            let mut exclude_v = gone_v.clone();
            exclude_v.push(n);
            if let SnapTarget::Vertex(u) = snap {
                exclude_v.push(u);
            }
            let ok = self.graph.arc_feature_ok(dest, npos, &exclude_v, &md.own_subedges);
            vertex_valid &= ok;
            ghost_arcs.push((dest, npos, ok));
        }
        Some(MovePreview {
            ghost_vertex,
            ghost_arcs,
            vertex_valid,
        })
    }

    //commit the drag on release, then re-bake the map
    pub fn commit_move(&mut self, snap: SnapTarget, snap_radius: f64) {
        self.step(|ed| ed.commit_move_impl(snap, snap_radius));
    }

    //apply the drag as a pure geometric move when nothing structural changes, else rebuild the vertex's edges at the destination. a refused rebuild leaves the graph as it was, then clears the drag state
    fn commit_move_impl(&mut self, snap: SnapTarget, snap_radius: f64) {
        let Some(md) = self.move_drag.take() else {
            return;
        };
        if matches!(snap, SnapTarget::Vertex(u) if u == md.vertex) {
            return; //dropped on itself: no-op
        }
        //fast path: dropping on empty sphere without changing any topology is a pure geometric move, so faces, FaceIds, labels, and the selection are all preserved
        if let SnapTarget::Empty(p) = snap
            && self.graph.try_move_vertex(md.vertex, p)
        {
            self.geometry_dirty = true;
            self.changed = true;
            return;
        }
        //a reconnect is only known to be refused once the edges it replaces are gone, and each step changes what the next one sees, so the rebuild runs against a checkpoint that a refusal restores whole, ids and labels included
        let checkpoint = self.graph.clone();
        if self.rebuild_moved_vertex(&md, snap, snap_radius).is_err() {
            self.graph = checkpoint;
            return;
        }
        self.apply_change();
        self.selected_face = None; //the edit may have split or removed the selected face
    }

    //detach the dragged vertex's real edges, collapse the crossings they leave behind, place/merge/split at the destination, and reconnect to the former real neighbors. an error leaves the graph partway through, for the caller to restore
    fn rebuild_moved_vertex(&mut self, md: &MoveDrag, snap: SnapTarget, snap_radius: f64) -> Result<(), TopoError> {
        //this composites one user move into several primitives (detach edges -> remove_vertex -> collapse crossings -> re-add -> reconnect), whose intermediate merges drop labels the net edit would keep. snapshot the labeled faces first and reattach the surviving ones afterward: a label carries over by structural half-edge identity, so a face merely reshaped by the move keeps it while one genuinely split or merged loses it
        let label_snapshot = self.graph.snapshot_face_labels();
        //detach the dragged vertex's real edges; remove_edge promotes the crossings to regular vertices
        for &e in &md.own_subedges {
            self.graph.remove_edge(e)?;
        }
        self.graph.remove_vertex(md.vertex)?;
        //collapse each crossing the move emptied out, so the edge it used to cross rejoins seamlessly. one whose bridge is refused stays on that edge as a plain vertex
        for &x in &md.own_crossings {
            if self.graph.vertices.contains_key(x) && self.graph.vertex_degree(x) == 2 {
                self.bridge_and_remove_degree2(x);
            }
        }
        let target = match snap {
            SnapTarget::Empty(p) => self.graph.try_add_vertex(p)?,
            SnapTarget::Vertex(u) => {
                if !self.graph.vertices.contains_key(u) {
                    return Err(TopoError::VertexNotFound);
                }
                self.graph.promote_vertex(u); //a derived target is promoted first
                u
            }
            //the collapse can replace the snapped edge, so the split re-picks it by position
            SnapTarget::Edge { point, .. } => match self.graph.pick_edge(point, snap_radius) {
                Some((e, on_arc)) => self.graph.split_edge(e, on_arc)?,
                None => self.graph.try_add_vertex(point)?, //the edge vanished in the collapse: just drop a vertex
            },
        };
        for &n in &md.neighbors {
            if n == target || !self.graph.vertices.contains_key(n) {
                continue;
            }
            //re-runs the crossing sweep. a multi-edge means the target already has this connection
            match self.graph.add_edge(target, n) {
                Ok(_) | Err(TopoError::MultiEdge) => {}
                Err(e) => return Err(e),
            }
        }
        self.graph.restore_face_labels(&label_snapshot); //carry labels onto the faces the rebuild reshaped rather than truly split/merged
        Ok(())
    }

    //drain the graph's pending change set, marking geometry dirty if anything changed (sync re-bakes the whole map, so no per-edge index bookkeeping is needed here). the graph keeps its own vertex index in sync internally
    fn apply_change(&mut self) {
        let change = self.graph.take_change();
        if change.vertices_added.is_empty() && change.vertices_removed.is_empty() && change.edges_added.is_empty() && change.edges_removed.is_empty()
        {
            return;
        }
        self.geometry_dirty = true;
        self.changed = true;
    }

    fn place_vertex(&mut self, pos: DVec3) -> Result<VertexId, TopoError> {
        let v = self.graph.try_add_vertex(pos)?;
        self.apply_change();
        Ok(v)
    }

    fn remove_isolated_vertex(&mut self, v: VertexId) {
        let _ = self.graph.remove_vertex(v);
        self.apply_change();
    }

    fn connect(&mut self, a: VertexId, b: VertexId) -> Result<EdgeId, TopoError> {
        let e = self.graph.add_edge(a, b)?;
        self.apply_change(); //add_edge may have created derived vertices and split edges at crossings
        self.selected_face = None; //the edit may have split or removed the selected face
        Ok(e)
    }

    fn split_edge_at(&mut self, e: EdgeId, pos: DVec3) -> Result<VertexId, TopoError> {
        let v = self.graph.split_edge(e, pos)?;
        self.apply_change();
        self.selected_face = None; //the edit may have split or removed the selected face
        Ok(v)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::topo::graph::VertexKind;
    use bruhl::__private::geo::lat_lon_to_unit;

    //helper: resolve a click at a sphere point through the editor's baked map (kept current by every edit)
    fn snap_at(ed: &Editor, p: DVec3) -> SnapTarget {
        ed.resolve_snap(p, 0.04)
    }

    //helper: count the derived vertices currently in the graph
    fn derived_count(ed: &Editor) -> usize {
        ed.graph
            .vertices
            .values()
            .filter(|v| matches!(v.kind, VertexKind::Derived { .. }))
            .count()
    }

    //helper: return the vertex ids incident to v across its edges, sorted
    fn neighbors_of(ed: &Editor, v: VertexId) -> Vec<VertexId> {
        let mut n: Vec<_> = ed.graph.incident_edges(v).iter().map(|&e| ed.graph.edge_other_end(e, v)).collect();
        n.sort_unstable();
        n
    }

    //a closed triangle drawn with the Add tool, one click per corner and a last one back on the first: four undo steps
    fn draw_triangle<D: EditData>(ed: &mut Editor<D>) {
        ed.set_tool(Tool::Add);
        let corners = [lat_lon_to_unit(0.1, 0.0), lat_lon_to_unit(-0.05, -0.08), lat_lon_to_unit(-0.05, 0.08)];
        for p in corners.into_iter().chain([corners[0]]) {
            let snap = ed.resolve_snap(p, 0.04);
            ed.on_click(snap);
        }
    }

    #[test]
    fn undo_takes_back_each_click_and_redo_brings_it_back() {
        let mut ed = Editor::new();
        let empty = ed.state_id();
        draw_triangle(&mut ed);
        assert_eq!((ed.graph.vertices.len(), ed.graph.edges.len(), ed.graph.face_count()), (3, 3, 2));
        let drawn = ed.state_id();
        assert!(ed.undo(), "the closing click");
        assert_eq!((ed.graph.edges.len(), ed.graph.face_count()), (2, 1));
        assert_eq!(ed.map().area_count(), 1, "the baked map follows an undo");
        assert_eq!(ed.add_previous(), None, "undo ends a chain");
        assert!(ed.redo());
        assert_eq!((ed.graph.edges.len(), ed.graph.face_count(), ed.state_id()), (3, 2, drawn));
        while ed.undo() {}
        assert_eq!(
            (ed.graph.vertices.len(), ed.state_id()),
            (0, empty),
            "back to the empty map, under its own id"
        );
        assert!(!ed.can_undo() && ed.can_redo());
    }

    #[test]
    fn clicks_that_change_nothing_leave_no_undo_step() {
        let mut ed = Editor::new();
        ed.set_tool(Tool::Remove);
        ed.on_click(SnapTarget::Empty(lat_lon_to_unit(0.0, 0.0)));
        ed.set_tool(Tool::Label);
        ed.select_area(Some(bruhl::AreaId(0)));
        ed.set_selected_face_label("");
        assert!(!ed.can_undo());
        ed.set_selected_face_label("ocean");
        ed.set_selected_face_label("ocean");
        assert!(ed.undo() && !ed.can_undo(), "one label step");
        assert_eq!(ed.selected_face_label(), None);
    }

    //app data rides along with the graph: undo restores both, and after_edit runs in the same step as the edit that called for it
    #[test]
    fn app_data_is_undone_with_the_graph() {
        #[derive(Clone, Default, PartialEq, Debug)]
        struct Counts {
            edits: u32,
            note: String,
        }
        impl EditData for Counts {
            fn after_edit(&mut self, _graph: &Graph) {
                self.edits += 1;
            }
        }
        let mut ed: Editor<Counts> = Editor::default();
        draw_triangle(&mut ed);
        assert_eq!(ed.data().edits, 4);
        assert!(ed.edit(|_, data| {
            data.note = "hello".into();
            true
        }));
        assert!(!ed.edit(|_, _| false), "an edit that changes nothing");
        assert_eq!(
            ed.data(),
            &Counts {
                edits: 5,
                note: "hello".into()
            }
        );
        for c in ["w", "wo", "wor", "world"] {
            ed.edit_merging(7, |_, data| {
                data.note = c.into();
                true
            });
        }
        assert_eq!(ed.data().note, "world");
        ed.undo();
        assert_eq!(
            ed.data(),
            &Counts {
                edits: 5,
                note: "hello".into()
            },
            "four merged edits are one step"
        );
        ed.undo();
        assert_eq!(
            ed.data(),
            &Counts {
                edits: 4,
                note: String::new()
            },
            "after_edit's count went back with the rest"
        );
        ed.undo();
        assert_eq!((ed.data().edits, ed.graph.edges.len()), (3, 2));
        ed.replace_graph(Graph::new());
        assert_eq!((ed.graph.vertices.len(), ed.data().edits, ed.can_redo()), (0, 4, false));
        ed.undo();
        assert_eq!(ed.graph.vertices.len(), 3);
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
        assert_eq!(ed.graph.vertex_index().len(), 3);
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
        assert_eq!(ed.graph.vertex_index().len(), 1);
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
        assert_eq!(ed.graph.vertex_index().len(), 2);
    }

    #[test]
    fn remove_tool_dissolving_a_square_corner_keeps_face_labels() {
        //draw a labeled square, then Remove a corner: the triangle's two faces keep their labels (clean dissolve)
        let mut ed = Editor::new();
        ed.set_tool(Tool::Add);
        let nw = lat_lon_to_unit(0.1, -0.1);
        let ne = lat_lon_to_unit(0.1, 0.1);
        let se = lat_lon_to_unit(-0.1, 0.1);
        let sw = lat_lon_to_unit(-0.1, -0.1);
        ed.on_click(snap_at(&ed, nw));
        ed.on_click(snap_at(&ed, ne));
        ed.on_click(snap_at(&ed, se));
        ed.on_click(snap_at(&ed, sw));
        ed.on_click(snap_at(&ed, nw)); //close the loop back to nw
        ed.escape();
        assert_eq!(ed.graph.face_count(), 2, "the square encloses an inside and outside");
        let inside_pt = lat_lon_to_unit(-0.04, -0.04); //inside, off the nw-se diagonal
        let inside = ed.graph.face_at(inside_pt);
        let outside = ed.graph.face_at(DVec3::new(-1.0, 0.0, 0.0));
        let li = ed.graph.add_label("inside");
        let lo = ed.graph.add_label("outside");
        ed.graph.set_face_label(inside, Some(li)).unwrap();
        ed.graph.set_face_label(outside, Some(lo)).unwrap();
        let ne_id = ed.graph.vertex_index().nearest(ne).unwrap().0;
        ed.set_tool(Tool::Remove);
        ed.on_click(SnapTarget::Vertex(ne_id));
        assert_eq!(ed.graph.face_count(), 2, "square -> triangle, still two faces");
        assert_eq!(ed.graph.face_at(inside_pt), inside, "the inside face id is preserved");
        assert_eq!(ed.graph.faces[inside].label, Some(li), "the inside face keeps its label");
        assert_eq!(ed.graph.faces[outside].label, Some(lo), "the outside face keeps its label");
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
        let center_id = ed.graph.vertex_index().nearest(center).unwrap().0;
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
        assert_eq!(ed.graph.vertex_index().len(), 3);
    }

    #[test]
    fn preview_while_chaining_but_not_for_a_valid_first_placement() {
        let mut ed = Editor::new();
        ed.set_tool(Tool::Add);
        let target = SnapTarget::Empty(lat_lon_to_unit(0.1, 0.1));
        assert!(ed.preview(target).is_none(), "no preview before an allowed first placement");
        ed.on_click(snap_at(&ed, lat_lon_to_unit(0.0, 0.0)));
        let pv = ed.preview(target).expect("preview while chaining");
        assert!(pv.ghost_vertex.is_some());
        assert!(pv.ghost_arc.is_some());
        assert!(pv.valid, "a roomy target is an allowed click");
    }

    #[test]
    fn preview_suppresses_arc_for_antipodal_target() {
        let mut ed = Editor::new();
        ed.set_tool(Tool::Add);
        ed.on_click(snap_at(&ed, lat_lon_to_unit(0.0, 0.0))); //prev at +X
        let pv = ed.preview(SnapTarget::Empty(DVec3::new(-1.0, 0.0, 0.0))).unwrap();
        assert!(pv.ghost_arc.is_none(), "no ghost arc to an antipodal target");
        assert!(pv.ghost_vertex.is_some());
        assert!(!pv.valid, "an antipodal click is refused: the ghost vertex is drawn red");
    }

    #[test]
    fn preview_flags_a_feature_too_small_edge_as_invalid() {
        let mut ed = Editor::with_epsilon(0.1);
        ed.set_tool(Tool::Add);
        ed.on_click(snap_at(&ed, lat_lon_to_unit(0.0, 0.0))); //prev at +X
        //a target past the snap radius but within the feature size: the arc is drawable, but a click would place a sub-epsilon edge the committer refuses
        let pv = ed.preview(SnapTarget::Empty(lat_lon_to_unit(0.0, 0.07))).unwrap();
        assert!(pv.ghost_arc.is_some(), "the arc is well-defined and drawable");
        assert!(pv.ghost_vertex.is_some());
        assert!(!pv.valid, "shorter than the minimum feature size: the ghost arc and vertex are drawn red");
    }

    #[test]
    fn preview_draws_no_arc_to_an_unsnapped_target_on_the_previous_vertex() {
        let mut ed = Editor::new();
        ed.set_tool(Tool::Add);
        let p = lat_lon_to_unit(0.1, 0.1);
        ed.on_click(SnapTarget::Empty(p)); //Ctrl+click: the cursor still sits on the vertex it just placed
        let pv = ed.preview(SnapTarget::Empty(p)).expect("preview while chaining");
        assert!(pv.ghost_arc.is_none(), "a zero-length arc is undrawable");
        assert!(!pv.valid, "a click there is refused as too close to the previous vertex");
    }

    //helper: an Add-tool editor holding an isolated vertex at (0.3,0) and an edge (0,-0.2)-(0,0.2), in radians (lat, lon)
    fn vertex_and_edge() -> Editor {
        let mut ed = Editor::new();
        ed.set_tool(Tool::Add);
        ed.on_click(SnapTarget::Empty(lat_lon_to_unit(0.3, 0.0)));
        ed.escape();
        ed.on_click(SnapTarget::Empty(lat_lon_to_unit(0.0, -0.2)));
        ed.on_click(SnapTarget::Empty(lat_lon_to_unit(0.0, 0.2)));
        ed.escape();
        assert_eq!((ed.graph.vertices.len(), ed.graph.edges.len()), (3, 1));
        ed
    }

    #[test]
    fn add_tool_refuses_a_first_placement_within_epsilon() {
        let mut ed = vertex_and_edge();
        let eps = ed.graph.epsilon();
        //unsnapped (Ctrl held) clicks half an epsilon from the isolated vertex and from the edge
        for p in [lat_lon_to_unit(0.3 + 0.5 * eps, 0.0), lat_lon_to_unit(0.5 * eps, 0.0)] {
            let pv = ed.preview(SnapTarget::Empty(p)).expect("a refused first placement is previewed");
            assert_eq!((pv.ghost_vertex, pv.ghost_arc, pv.valid), (Some(p), None, false));
            ed.on_click(SnapTarget::Empty(p));
            assert_eq!(ed.graph.vertices.len(), 3, "the placement was refused");
            assert!(ed.add_previous().is_none(), "no chain starts from a refused placement");
        }
    }

    #[test]
    fn add_tool_refuses_a_chain_end_within_epsilon_of_an_edge() {
        let mut ed = vertex_and_edge();
        let eps = ed.graph.epsilon();
        ed.on_click(SnapTarget::Empty(lat_lon_to_unit(-0.3, 0.05)));
        let prev = ed.add_previous();
        let end = SnapTarget::Empty(lat_lon_to_unit(-0.5 * eps, 0.05));
        assert!(!ed.preview(end).unwrap().valid, "the chain end's clearance shows red");
        ed.on_click(end);
        assert_eq!((ed.graph.vertices.len(), ed.graph.edges.len()), (4, 1), "nothing was added");
        assert_eq!(ed.add_previous(), prev, "the chain stays where it was");
    }

    //helper: build a path a-b-c via the Add tool and return the editor plus the three vertex ids
    fn path_abc() -> (Editor, VertexId, VertexId, VertexId) {
        let mut ed = Editor::new();
        ed.set_tool(Tool::Add);
        let a = lat_lon_to_unit(0.0, -0.2);
        let b = lat_lon_to_unit(0.0, 0.0);
        let c = lat_lon_to_unit(0.0, 0.2);
        ed.on_click(snap_at(&ed, a));
        ed.on_click(snap_at(&ed, b));
        ed.on_click(snap_at(&ed, c));
        ed.escape();
        let a_id = ed.graph.vertex_index().nearest(a).unwrap().0;
        let b_id = ed.graph.vertex_index().nearest(b).unwrap().0;
        let c_id = ed.graph.vertex_index().nearest(c).unwrap().0;
        (ed, a_id, b_id, c_id)
    }

    #[test]
    fn move_vertex_to_empty_keeps_edges_to_neighbors() {
        let (mut ed, a, b_id, c) = path_abc();
        ed.set_tool(Tool::Move);
        ed.begin_move(b_id);
        let dest = lat_lon_to_unit(0.3, 0.0);
        ed.commit_move(SnapTarget::Empty(dest), 0.04);
        assert_eq!(ed.graph.vertices.len(), 3);
        assert_eq!(ed.graph.edges.len(), 2);
        let moved = ed.graph.vertex_index().nearest(dest).unwrap().0;
        assert!((ed.graph.vertex_position(moved) - dest).length() < 1e-9, "vertex sits at the drop point");
        let mut expected = vec![a, c];
        expected.sort_unstable();
        assert_eq!(neighbors_of(&ed, moved), expected, "still joined to its former neighbors");
        assert!(!ed.move_active());
    }

    #[test]
    fn move_vertex_onto_existing_vertex_merges() {
        let mut ed = Editor::new();
        ed.set_tool(Tool::Add);
        let a = lat_lon_to_unit(0.0, -0.2);
        let b = lat_lon_to_unit(0.0, 0.0);
        ed.on_click(snap_at(&ed, a));
        ed.on_click(snap_at(&ed, b)); //edge a-b
        ed.escape();
        let c = lat_lon_to_unit(0.3, 0.3);
        ed.on_click(snap_at(&ed, c)); //isolated c
        ed.escape();
        let a_id = ed.graph.vertex_index().nearest(a).unwrap().0;
        let b_id = ed.graph.vertex_index().nearest(b).unwrap().0;
        let c_id = ed.graph.vertex_index().nearest(c).unwrap().0;
        ed.set_tool(Tool::Move);
        ed.begin_move(b_id);
        ed.commit_move(SnapTarget::Vertex(c_id), 0.04);
        assert_eq!(ed.graph.vertices.len(), 2, "b merged into c");
        assert_eq!(ed.graph.edges.len(), 1);
        assert!(!ed.graph.vertices.contains_key(b_id));
        assert_eq!(neighbors_of(&ed, c_id), vec![a_id], "c gained b's edge to a");
    }

    #[test]
    fn move_vertex_onto_edge_splits_and_connects() {
        let mut ed = Editor::new();
        ed.set_tool(Tool::Add);
        let p = lat_lon_to_unit(-0.2, 0.3); //target edge p-q
        let q = lat_lon_to_unit(0.2, 0.3);
        ed.on_click(snap_at(&ed, p));
        ed.on_click(snap_at(&ed, q));
        ed.escape();
        let a = lat_lon_to_unit(0.0, -0.3); //edge a-b to the west; b will be dragged
        let b = lat_lon_to_unit(0.0, -0.2);
        ed.on_click(snap_at(&ed, a));
        ed.on_click(snap_at(&ed, b));
        ed.escape();
        let a_id = ed.graph.vertex_index().nearest(a).unwrap().0;
        let b_id = ed.graph.vertex_index().nearest(b).unwrap().0;
        let p_id = ed.graph.vertex_index().nearest(p).unwrap().0;
        let q_id = ed.graph.vertex_index().nearest(q).unwrap().0;
        ed.set_tool(Tool::Move);
        ed.begin_move(b_id);
        let drop = lat_lon_to_unit(0.0, 0.3); //onto the p-q midpoint
        let snap = ed.move_destination_snap(drop, false, 0.04);
        assert!(matches!(snap, SnapTarget::Edge { .. }), "drop resolves to the p-q edge, got {snap:?}");
        ed.commit_move(snap, 0.04);
        assert_eq!(ed.graph.vertices.len(), 4, "b removed, the split vertex added");
        assert_eq!(ed.graph.edges.len(), 3, "p-q split in two, plus the edge to a");
        let m = ed.graph.vertex_index().nearest(drop).unwrap().0;
        let mut expected = vec![p_id, q_id, a_id];
        expected.sort_unstable();
        assert_eq!(neighbors_of(&ed, m), expected, "split vertex joins p, q and a");
    }

    #[test]
    fn move_that_makes_both_arms_cross_another_edge() {
        //moving v so both its arms sweep across p-q derives two crossings. the second crossing splits a sub-edge the first one just created. that sub-edge is added and removed in one change batch
        let mut ed = Editor::new();
        ed.set_tool(Tool::Add);
        let p = lat_lon_to_unit(0.2, -0.3);
        let q = lat_lon_to_unit(0.2, 0.3);
        ed.on_click(snap_at(&ed, p));
        ed.on_click(snap_at(&ed, q));
        ed.escape();
        let n0 = lat_lon_to_unit(0.0, -0.2);
        let v = lat_lon_to_unit(0.0, 0.0);
        let n1 = lat_lon_to_unit(0.0, 0.2);
        ed.on_click(snap_at(&ed, n0));
        ed.on_click(snap_at(&ed, v));
        ed.on_click(snap_at(&ed, n1));
        ed.escape();
        let v_id = ed.graph.vertex_index().nearest(v).unwrap().0;
        ed.set_tool(Tool::Move);
        ed.begin_move(v_id);
        let dest = lat_lon_to_unit(0.4, 0.0); //above p-q, so both arms cross it
        ed.commit_move(SnapTarget::Empty(dest), 0.04);
        assert_eq!(ed.graph.vertices.len(), 7, "p, q, n0, n1, moved target, and two crossings");
        assert_eq!(ed.graph.edges.len(), 7, "p-q split into three plus two arms split into two each");
        assert_eq!(ed.map().edges().len(), ed.graph.edges.len(), "the baked map matches the live edge set");
    }

    #[test]
    fn move_onto_self_is_a_noop() {
        let (mut ed, _a, b, _c) = path_abc();
        ed.set_tool(Tool::Move);
        ed.begin_move(b);
        ed.commit_move(SnapTarget::Vertex(b), 0.04);
        assert_eq!(ed.graph.vertices.len(), 3);
        assert_eq!(ed.graph.edges.len(), 2);
        assert!(ed.graph.vertices.contains_key(b), "dropping on itself changes nothing");
        assert!(!ed.move_active());
    }

    #[test]
    fn move_derived_vertex_promotes_and_keeps_its_edges() {
        let mut ed = Editor::new();
        ed.set_tool(Tool::Add);
        let a0 = lat_lon_to_unit(0.0, -0.2);
        let a1 = lat_lon_to_unit(0.0, 0.2);
        let b0 = lat_lon_to_unit(-0.2, 0.0);
        let b1 = lat_lon_to_unit(0.2, 0.0);
        ed.on_click(snap_at(&ed, a0));
        ed.on_click(snap_at(&ed, a1));
        ed.escape();
        ed.on_click(snap_at(&ed, b0));
        ed.on_click(snap_at(&ed, b1)); //crosses a0-a1, deriving a crossing
        ed.escape();
        assert_eq!(derived_count(&ed), 1);
        let x = ed
            .graph
            .vertices
            .keys()
            .find(|&v| matches!(ed.graph.vertices[v].kind, VertexKind::Derived { .. }))
            .unwrap();
        ed.set_tool(Tool::Move);
        ed.begin_move(x);
        let dest = lat_lon_to_unit(0.05, 0.05);
        ed.commit_move(SnapTarget::Empty(dest), 0.04);
        assert_eq!(derived_count(&ed), 0, "the dragged crossing is promoted on release");
        let moved = ed.graph.vertex_index().nearest(dest).unwrap().0;
        assert!(matches!(ed.graph.vertices[moved].kind, VertexKind::Regular(_)));
        assert_eq!(ed.graph.vertex_degree(moved), 4, "still joined to all four arms");
    }

    #[test]
    fn moving_an_anchor_connects_to_real_neighbor_and_collapses_the_crossing() {
        let mut ed = Editor::new();
        ed.set_tool(Tool::Add);
        let a = lat_lon_to_unit(0.0, -0.2); //equator segment a-b
        let b = lat_lon_to_unit(0.0, 0.2);
        let c = lat_lon_to_unit(-0.2, 0.0); //meridian segment c-d crossing a-b at +X
        let d = lat_lon_to_unit(0.2, 0.0);
        ed.on_click(snap_at(&ed, a));
        ed.on_click(snap_at(&ed, b));
        ed.escape();
        ed.on_click(snap_at(&ed, c));
        ed.on_click(snap_at(&ed, d));
        ed.escape();
        assert_eq!(derived_count(&ed), 1);
        assert_eq!(ed.graph.vertices.len(), 5);
        let a_id = ed.graph.vertex_index().nearest(a).unwrap().0;
        let b_id = ed.graph.vertex_index().nearest(b).unwrap().0;
        let c_id = ed.graph.vertex_index().nearest(c).unwrap().0;
        ed.set_tool(Tool::Move);
        ed.begin_move(a_id);
        let dest = lat_lon_to_unit(0.0, 0.1); //east of the meridian, so a-b no longer crosses c-d
        ed.commit_move(SnapTarget::Empty(dest), 0.04);
        assert_eq!(derived_count(&ed), 0, "the old crossing collapsed");
        assert_eq!(ed.graph.vertices.len(), 4, "the crossing vertex is gone");
        assert_eq!(ed.graph.edges.len(), 2, "moved a-b plus a single rejoined c-d");
        let moved = ed.graph.vertex_index().nearest(dest).unwrap().0;
        assert_eq!(neighbors_of(&ed, moved), vec![b_id], "connects straight to its real neighbor b");
        assert_eq!(ed.graph.vertex_degree(c_id), 1, "c rejoined directly to d");
    }

    //helper: click through a polyline with the Add tool, then end the chain
    fn draw_path(ed: &mut Editor, points: &[DVec3]) {
        ed.set_tool(Tool::Add);
        for &p in points {
            let snap = snap_at(ed, p);
            ed.on_click(snap);
        }
        ed.escape();
    }

    //the square's NE corner sits on an edge crossing the chain; dragging it empties that crossing, whose neighbors along the chain are the other crossing and the chain's far end. anchors differ with draw order, so both are covered
    #[test]
    fn move_collapsing_a_crossing_beside_another_keeps_the_crossed_edge() {
        let deg = |lat: f64, lon: f64| lat_lon_to_unit(lat.to_radians(), lon.to_radians());
        let square = [deg(20.0, -30.0), deg(20.0, 30.0), deg(-20.0, 30.0), deg(-20.0, -30.0), deg(20.0, -30.0)];
        let chain = [deg(0.0, -50.0), deg(0.0, 50.0)];
        for chain_first in [false, true] {
            let mut ed = Editor::new();
            if chain_first {
                draw_path(&mut ed, &chain);
                draw_path(&mut ed, &square);
            } else {
                draw_path(&mut ed, &square);
                draw_path(&mut ed, &chain);
            }
            assert_eq!((ed.graph.edges.len(), ed.graph.face_count()), (9, 3), "chain_first={chain_first}");
            let (above, below) = (deg(10.0, 0.0), deg(-10.0, 0.0));
            let (la, lb, lo) = (ed.graph.add_label("above"), ed.graph.add_label("below"), ed.graph.add_label("outside"));
            ed.graph.set_face_label(ed.graph.face_at(above), Some(la)).unwrap();
            ed.graph.set_face_label(ed.graph.face_at(below), Some(lb)).unwrap();
            ed.graph.set_face_label(ed.graph.face_at(-DVec3::X), Some(lo)).unwrap();
            let ne = ed.graph.vertex_index().nearest(deg(20.0, 30.0)).unwrap().0;
            ed.set_tool(Tool::Move);
            ed.begin_move(ne);
            ed.commit_move(SnapTarget::Empty(deg(30.0, 40.0)), 0.04);
            assert_eq!(
                ed.graph.vertices.len(),
                8,
                "chain_first={chain_first}: the old crossing went, a new one took its place"
            );
            assert_eq!(ed.graph.edges.len(), 9, "chain_first={chain_first}");
            assert_eq!(ed.graph.face_count(), 3, "chain_first={chain_first}: the chord still divides the square");
            assert_eq!(ed.map().edges().len(), 9, "chain_first={chain_first}: the baked map matches");
            for lon in [-40.0, 0.0, 45.0] {
                assert!(
                    ed.graph.pick_edge(deg(0.0, lon), 1e-6).is_some(),
                    "chain_first={chain_first}: the chain is intact at {lon}"
                );
            }
            assert_eq!(ed.graph.faces[ed.graph.face_at(above)].label, Some(la), "chain_first={chain_first}");
            assert_eq!(ed.graph.faces[ed.graph.face_at(below)].label, Some(lb), "chain_first={chain_first}");
            assert_eq!(ed.graph.faces[ed.graph.face_at(-DVec3::X)].label, Some(lo), "chain_first={chain_first}");
            if !chain_first {
                //the far crossing is anchored away from the emptied one, so it stays live: the chain is still one real edge
                assert_eq!(derived_count(&ed), 2);
                let west = ed.graph.vertex_index().nearest(chain[0]).unwrap().0;
                let east = ed.graph.vertex_index().nearest(chain[1]).unwrap().0;
                assert_eq!(ed.graph.real_edges_of(west).0, vec![east]);
            }
        }
    }

    #[test]
    fn move_keeps_an_emptied_crossing_whose_bridge_is_refused() {
        let mut ed = Editor::new();
        let c = lat_lon_to_unit(-0.2, 0.0);
        let d = lat_lon_to_unit(0.2, 0.0);
        let a = lat_lon_to_unit(0.0, -0.2);
        let b = lat_lon_to_unit(0.0, 0.2);
        draw_path(&mut ed, &[c, d]);
        draw_path(&mut ed, &[a, b]);
        //off the c-d arc by more than the snap radius and less than epsilon, so a bridge there breaks the minimum feature size
        ed.graph.add_vertex(lat_lon_to_unit(0.1, 0.75 * ed.graph.epsilon()));
        let a_id = ed.graph.vertex_index().nearest(a).unwrap().0;
        let x = ed.graph.vertex_index().nearest(lat_lon_to_unit(0.0, 0.0)).unwrap().0;
        ed.set_tool(Tool::Move);
        ed.begin_move(a_id);
        ed.commit_move(SnapTarget::Empty(lat_lon_to_unit(0.0, 0.1)), 0.04);
        assert!(ed.graph.vertices.contains_key(x), "the crossing stays as a plain vertex");
        assert_eq!(ed.graph.edges.len(), 3, "moved a-b plus both halves of c-d");
        assert_eq!(ed.graph.vertex_degree(x), 2);
        for lat in [-0.1, 0.1] {
            assert!(ed.graph.pick_edge(lat_lon_to_unit(lat, 0.0), 1e-6).is_some(), "c-d is intact at {lat}");
        }
    }

    #[test]
    fn remove_tool_straight_vertex_beside_a_crossing_keeps_the_edge() {
        let mut ed = Editor::new();
        let m = lat_lon_to_unit(0.0, 0.1);
        draw_path(&mut ed, &[m]);
        draw_path(&mut ed, &[lat_lon_to_unit(-0.2, -0.1), lat_lon_to_unit(0.2, -0.1)]);
        draw_path(&mut ed, &[lat_lon_to_unit(0.0, -0.3), lat_lon_to_unit(0.0, 0.3)]); //through m, and across the first edge
        assert_eq!(ed.graph.edges.len(), 5);
        assert_eq!(derived_count(&ed), 1);
        let m_id = ed.graph.vertex_index().nearest(m).unwrap().0;
        ed.set_tool(Tool::Remove);
        ed.on_click(SnapTarget::Vertex(m_id));
        assert!(!ed.graph.vertices.contains_key(m_id));
        assert_eq!(ed.graph.edges.len(), 4, "m's two edges became one");
        assert_eq!(derived_count(&ed), 1, "the crossing beside m is untouched");
        assert!(ed.graph.pick_edge(m, 1e-6).is_some(), "the edge still runs through where m was");
    }

    #[test]
    fn remove_tool_refused_bridge_falls_back_to_plain_removal() {
        let mut ed = Editor::new();
        let nw = lat_lon_to_unit(0.1, -0.1);
        let ne = lat_lon_to_unit(0.1, 0.1);
        let se = lat_lon_to_unit(-0.1, 0.1);
        draw_path(&mut ed, &[nw, ne, se, nw]); //nw-se already joins ne's two neighbors, so bridging would duplicate it
        let ne_id = ed.graph.vertex_index().nearest(ne).unwrap().0;
        ed.set_tool(Tool::Remove);
        ed.on_click(SnapTarget::Vertex(ne_id));
        assert!(!ed.graph.vertices.contains_key(ne_id));
        assert_eq!(ed.graph.edges.len(), 1, "only nw-se is left");
        assert_eq!(ed.graph.face_count(), 1);
    }

    #[test]
    fn escape_cancels_a_move() {
        let (mut ed, _a, b, _c) = path_abc();
        ed.set_tool(Tool::Move);
        ed.begin_move(b);
        assert!(ed.move_active());
        ed.escape();
        assert!(!ed.move_active());
        ed.commit_move(SnapTarget::Empty(lat_lon_to_unit(0.3, 0.0)), 0.04); //no drag in progress: no-op
        assert_eq!(ed.graph.vertices.len(), 3);
        assert_eq!(ed.graph.edges.len(), 2);
        assert!(ed.graph.vertices.contains_key(b), "the vertex stayed put");
    }

    #[test]
    fn move_reshaping_a_labeled_face_through_the_fallback_keeps_labels() {
        //a labeled triangle plus an exterior dangling spur. dragging a corner so a triangle edge sweeps over the spur forces the structural fallback (a new crossing appears), but the triangle stays a triangle: both faces are merely reshaped and must keep their labels
        let mut ed = Editor::new();
        ed.set_tool(Tool::Add);
        let a = lat_lon_to_unit(0.0, 0.0);
        let b = lat_lon_to_unit(0.0, 0.3);
        let c = lat_lon_to_unit(0.3, 0.15);
        ed.on_click(snap_at(&ed, a));
        ed.on_click(snap_at(&ed, b));
        ed.on_click(snap_at(&ed, c));
        ed.on_click(snap_at(&ed, a)); //close the triangle
        ed.escape();
        //an exterior spur south of edge a-b (inside is north, toward c)
        let d = lat_lon_to_unit(-0.05, 0.15);
        let e = lat_lon_to_unit(-0.25, 0.15);
        ed.on_click(snap_at(&ed, d));
        ed.on_click(snap_at(&ed, e));
        ed.escape();
        assert_eq!(ed.graph.face_count(), 2, "the triangle's inside and outside, the spur encloses nothing");
        let inside_pt = lat_lon_to_unit(0.12, 0.15);
        let inside = ed.graph.face_at(inside_pt);
        let outside = ed.graph.face_at(DVec3::new(-1.0, 0.0, 0.0));
        let li = ed.graph.add_label("inside");
        let lo = ed.graph.add_label("outside");
        ed.graph.set_face_label(inside, Some(li)).unwrap();
        ed.graph.set_face_label(outside, Some(lo)).unwrap();
        let a_id = ed.graph.vertex_index().nearest(a).unwrap().0;
        ed.set_tool(Tool::Move);
        ed.begin_move(a_id);
        let dest = lat_lon_to_unit(-0.15, 0.0); //sweep edge a-b south, past the spur endpoint d
        ed.commit_move(SnapTarget::Empty(dest), 0.04);
        assert_eq!(
            derived_count(&ed),
            1,
            "the swept edge now crosses the spur: a structural move that took the fallback"
        );
        assert_eq!(
            ed.graph.face_count(),
            2,
            "still inside + outside; the spur poked in as a filament, not a chord"
        );
        assert_eq!(
            ed.graph.faces[ed.graph.face_at(inside_pt)].label,
            Some(li),
            "the reshaped inside face kept its label"
        );
        assert_eq!(
            ed.graph.faces[ed.graph.face_at(DVec3::new(-1.0, 0.0, 0.0))].label,
            Some(lo),
            "the reshaped outside face kept its label"
        );
    }

    type GraphState = (Vec<(VertexId, DVec3)>, Vec<(EdgeId, VertexId, VertexId)>);

    //helper: every vertex position and edge endpoint pair, to compare a graph before and after a refused edit
    fn graph_state(ed: &Editor) -> GraphState {
        let vertices = ed.graph.vertices.keys().map(|v| (v, ed.graph.vertex_position(v))).collect();
        let edges = ed
            .graph
            .edges
            .keys()
            .map(|e| {
                let (a, b) = ed.graph.edge_vertices(e);
                (e, a, b)
            })
            .collect();
        (vertices, edges)
    }

    //helper: an editor in the Move tool over the given vertices (radians, lat/lon) and edges
    fn move_scene(points: &[(f64, f64)], edges: &[(usize, usize)]) -> (Editor, Vec<VertexId>) {
        let mut graph = Graph::new();
        let ids: Vec<VertexId> = points.iter().map(|&(lat, lon)| graph.add_vertex(lat_lon_to_unit(lat, lon))).collect();
        for &(a, b) in edges {
            graph.add_edge(ids[a], ids[b]).unwrap();
        }
        graph.take_change();
        let mut ed = Editor::from_project(graph);
        ed.set_tool(Tool::Move);
        (ed, ids)
    }

    #[test]
    fn refused_merge_reconnect_leaves_the_graph_untouched() {
        //the stray vertex sits 0.75 epsilon off the a-u arc: outside the snap radius, so no pass-through, but inside the minimum feature size
        let (mut ed, ids) = move_scene(&[(0.0, -0.2), (0.0, 0.0), (0.0, 0.3), (0.75 * DEFAULT_EPSILON, 0.1)], &[(0, 1)]);
        let before = graph_state(&ed);
        ed.begin_move(ids[1]);
        let snap = SnapTarget::Vertex(ids[2]);
        assert!(!ed.move_preview(snap).unwrap().vertex_valid, "the preview warns of the refusal");
        ed.commit_move(snap, 0.04);
        assert_eq!(graph_state(&ed), before, "a refused release changes nothing");
        assert!(!ed.move_active(), "the drag still ends");
    }

    #[test]
    fn drop_leaving_an_edge_within_epsilon_of_a_vertex_is_refused() {
        //the moved edge ends up 0.75 epsilon from the stray vertex: outside the snap radius, inside the minimum feature size
        let (mut ed, ids) = move_scene(&[(0.0, -0.2), (0.0, 0.0), (0.75 * DEFAULT_EPSILON, 0.1)], &[(0, 1)]);
        let before = graph_state(&ed);
        let snap = SnapTarget::Empty(lat_lon_to_unit(0.0, 0.3));
        ed.begin_move(ids[1]);
        assert!(!ed.move_preview(snap).unwrap().vertex_valid, "the preview warns of the refusal");
        ed.commit_move(snap, 0.04);
        assert_eq!(graph_state(&ed), before, "a refused release changes nothing");
    }

    #[test]
    fn drop_leaving_an_edge_within_snap_radius_of_a_vertex_routes_through_it() {
        let (mut ed, ids) = move_scene(&[(0.0, -0.2), (0.0, 0.0), (0.25 * DEFAULT_EPSILON, 0.1)], &[(0, 1)]);
        let snap = SnapTarget::Empty(lat_lon_to_unit(0.0, 0.3));
        ed.begin_move(ids[1]);
        assert!(ed.move_preview(snap).unwrap().vertex_valid, "a pass-through is allowed");
        ed.commit_move(snap, 0.04);
        assert_eq!(ed.graph.edges.len(), 2, "the edge is split at the stray vertex");
        assert_eq!(neighbors_of(&ed, ids[2]).len(), 2, "the stray vertex joins the edge");
        assert!(neighbors_of(&ed, ids[2]).contains(&ids[0]));
    }

    #[test]
    fn refused_arm_refuses_the_whole_move() {
        //dragging b onto u: the arc u-a is clear, while the equatorial arc u-c runs 0.75 epsilon from the stray vertex
        let (mut ed, ids) = move_scene(
            &[(0.4, 0.0), (0.2, 0.0), (0.0, -0.3), (0.75 * DEFAULT_EPSILON, 0.0), (0.0, 0.3)],
            &[(0, 1), (1, 2)],
        );
        let dest = ids[4];
        ed.begin_move(ids[1]);
        let preview = ed.move_preview(SnapTarget::Vertex(dest)).unwrap();
        let arcs: Vec<bool> = preview.ghost_arcs.iter().map(|a| a.2).collect();
        assert_eq!(arcs.iter().filter(|ok| **ok).count(), 1, "exactly one arm is refused, got {arcs:?}");
        let before = graph_state(&ed);
        ed.commit_move(SnapTarget::Vertex(dest), 0.04);
        assert_eq!(graph_state(&ed), before, "the allowed arm doesn't commit on its own");
    }

    #[test]
    fn refused_move_keeps_labels_ids_and_the_selection() {
        //the triangle's corner c is dragged onto the antipode of a, passing the fast path's antipodal refusal into the rebuild
        let (mut ed, ids) = move_scene(&[(0.0, 0.0), (0.2, 0.0), (0.1, 0.2)], &[(0, 1), (1, 2), (2, 0)]);
        let inside = ed.graph.face_at(lat_lon_to_unit(0.1, 0.05));
        let label = ed.graph.add_label("inside");
        ed.graph.set_face_label(inside, Some(label)).unwrap();
        ed.selected_face = Some(inside);
        let before = graph_state(&ed);
        ed.begin_move(ids[2]);
        ed.commit_move(SnapTarget::Empty(-lat_lon_to_unit(0.0, 0.0)), 0.04);
        assert_eq!(graph_state(&ed), before);
        assert_eq!(ed.selected_face, Some(inside), "the selection survives");
        assert_eq!(ed.graph.faces[inside].label, Some(label), "the face keeps its id and label");
    }

    #[test]
    fn drop_on_a_neighbors_antipode_keeps_the_edge() {
        let (mut ed, ids) = move_scene(&[(0.0, -0.2), (0.0, 0.0)], &[(0, 1)]);
        let before = graph_state(&ed);
        let dest = SnapTarget::Empty(-lat_lon_to_unit(0.0, -0.2));
        ed.begin_move(ids[1]);
        assert!(!ed.move_preview(dest).unwrap().vertex_valid);
        ed.commit_move(dest, 0.04);
        assert_eq!(graph_state(&ed), before);
    }

    #[test]
    fn clean_merge_previews_valid_and_commits() {
        let (mut ed, ids) = move_scene(&[(0.0, -0.2), (0.0, 0.0), (0.3, 0.3)], &[(0, 1)]);
        ed.begin_move(ids[1]);
        let snap = SnapTarget::Vertex(ids[2]);
        let preview = ed.move_preview(snap).unwrap();
        assert!(preview.vertex_valid, "a merge target is an endpoint of the new edge, not a stray feature");
        assert!(preview.ghost_arcs.iter().all(|a| a.2));
        ed.commit_move(snap, 0.04);
        assert_eq!(neighbors_of(&ed, ids[2]), vec![ids[0]]);
    }

    #[test]
    fn merging_with_an_existing_connection_is_not_a_refusal() {
        //the target already has the edge to a, so that reconnect is a multi-edge the merge simply keeps
        let (mut ed, ids) = move_scene(&[(0.0, -0.2), (0.0, 0.0), (0.3, 0.0)], &[(0, 1), (0, 2)]);
        ed.begin_move(ids[1]);
        ed.commit_move(SnapTarget::Vertex(ids[2]), 0.04);
        assert!(!ed.graph.vertices.contains_key(ids[1]), "b merged into c");
        assert_eq!(neighbors_of(&ed, ids[2]), vec![ids[0]]);
    }

    #[test]
    fn unsnapped_drop_inside_epsilon_is_refused() {
        let eps = DEFAULT_EPSILON;
        //an isolated vertex dropped beside another vertex, then beside an edge's interior: Ctrl-dragging bypasses the snap that would otherwise catch both
        let (mut ed, ids) = move_scene(&[(0.3, 0.0), (0.5, 0.5), (0.0, -0.2), (0.0, 0.2)], &[(2, 3)]);
        let before = graph_state(&ed);
        for dest in [lat_lon_to_unit(0.3 + 0.5 * eps, 0.0), lat_lon_to_unit(0.5 * eps, 0.0)] {
            ed.begin_move(ids[1]);
            let snap = SnapTarget::Empty(dest);
            assert!(!ed.move_preview(snap).unwrap().vertex_valid, "the preview warns of the refusal");
            ed.commit_move(snap, 0.04);
            assert_eq!(graph_state(&ed), before, "the drop keeps the minimum feature size");
        }
        //clear of everything the same vertex moves freely
        let free = lat_lon_to_unit(-0.4, 0.4);
        ed.begin_move(ids[1]);
        assert!(ed.move_preview(SnapTarget::Empty(free)).unwrap().vertex_valid);
        ed.commit_move(SnapTarget::Empty(free), 0.04);
        assert!((ed.graph.vertex_position(ids[1]) - free).length() < 1e-12);
    }

    #[test]
    fn dragging_off_its_own_edge_ignores_that_edge_for_clearance() {
        //the destination sits on the vertex's own edge, which the release replaces
        let (mut ed, ids) = move_scene(&[(0.0, -0.2), (0.0, 0.2)], &[(0, 1)]);
        let dest = SnapTarget::Empty(lat_lon_to_unit(0.0, 0.1));
        ed.begin_move(ids[1]);
        assert!(ed.move_preview(dest).unwrap().vertex_valid);
        ed.commit_move(dest, 0.04);
        assert_eq!(neighbors_of(&ed, ids[1]), vec![ids[0]]);
    }

    #[test]
    fn moving_an_anchor_detached_from_its_crossing_freezes_the_crossing() {
        //one drop leaves the anchors uncrossed, the other leaves them crossing elsewhere
        for dest in [(0.5, 0.0), (0.05, -0.3)] {
            let (mut ed, ids) = move_scene(
                &[(-0.2, -0.1), (0.2, -0.1), (-0.2, 0.1), (0.2, 0.1), (0.0, -0.3), (0.0, 0.3)],
                &[(0, 1), (2, 3), (4, 5)],
            );
            assert_eq!(derived_count(&ed), 2);
            let a = ids[4];
            ed.set_tool(Tool::Remove);
            ed.on_click(snap_at(&ed, lat_lon_to_unit(0.0, -0.2)));
            assert_eq!(ed.graph.vertex_degree(a), 0, "the end edge at a is gone");
            assert_eq!(derived_count(&ed), 1, "the near crossing was promoted");
            let far = ed
                .graph
                .vertices
                .keys()
                .find(|&v| matches!(ed.graph.vertices[v].kind, VertexKind::Derived { .. }))
                .unwrap();
            let far_pos = ed.graph.vertex_position(far);
            let edges_before = ed.graph.edges.len();

            ed.set_tool(Tool::Move);
            ed.begin_move(a);
            let dest = lat_lon_to_unit(dest.0, dest.1);
            ed.commit_move(SnapTarget::Empty(dest), 0.04);

            assert!((ed.graph.vertex_position(a) - dest).length() < 1e-12, "a moved");
            assert!(matches!(ed.graph.vertices[far].kind, VertexKind::Regular(_)), "the far crossing froze");
            assert_eq!(ed.graph.vertex_position(far), far_pos, "the far crossing stayed put");
            assert_eq!(ed.graph.edges.len(), edges_before);
        }
    }

    #[test]
    fn randomized_moves_keep_every_connection_or_change_nothing() {
        let mut state = 0x9E37_79B9_7F4A_7C15_u64;
        let mut rnd = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        let eps = 0.015;
        let (mut applied, mut refused) = (0, 0);
        for _ in 0..200 {
            let mut graph = Graph::with_epsilon(eps);
            let ids: Vec<VertexId> = (0..24)
                .map(|_| graph.add_vertex(lat_lon_to_unit((rnd() - 0.5) * 1.2, (rnd() - 0.5) * 1.2)))
                .collect();
            for _ in 0..24 {
                let _ = graph.add_edge(ids[(rnd() * 24.0) as usize], ids[(rnd() * 24.0) as usize]);
            }
            graph.take_change();
            let mut ed = Editor::from_project(graph);
            ed.set_tool(Tool::Move);
            for _ in 0..12 {
                let vertices: Vec<VertexId> = ed.graph.vertices.keys().collect();
                let v = vertices[(rnd() * vertices.len() as f64) as usize];
                if ed.graph.vertex_degree(v) == 0 {
                    continue;
                }
                ed.begin_move(v);
                let roll = rnd();
                let point = if roll < 0.5 {
                    lat_lon_to_unit((rnd() - 0.5) * 1.2, (rnd() - 0.5) * 1.2)
                } else if roll < 0.75 {
                    ed.graph.vertex_position(vertices[(rnd() * vertices.len() as f64) as usize])
                } else {
                    let edges: Vec<EdgeId> = ed.graph.edges.keys().collect();
                    let (a, b) = ed.graph.edge_vertices(edges[(rnd() * edges.len() as f64) as usize]);
                    let t = 0.2 + 0.6 * rnd();
                    (ed.graph.vertex_position(a) * t + ed.graph.vertex_position(b) * (1.0 - t)).normalize()
                };
                let snap = ed.move_destination_snap(point, false, 0.04);
                if matches!(snap, SnapTarget::Vertex(u) if u == v) {
                    ed.escape();
                    continue;
                }
                let dest = match snap {
                    SnapTarget::Empty(p) => p,
                    SnapTarget::Edge { point, .. } => point,
                    SnapTarget::Vertex(u) => ed.graph.vertex_position(u),
                };
                let neighbors = ed.move_drag.as_ref().unwrap().neighbors.clone();
                let before = graph_state(&ed);
                ed.commit_move(snap, 0.04);
                if graph_state(&ed) == before {
                    refused += 1;
                    continue;
                }
                applied += 1;
                //the move took effect, so an edge must run along the arc to each former neighbor. a pass-through vertex can bend it by up to half of epsilon
                for &n in &neighbors {
                    let npos = ed.graph.vertex_position(n);
                    if (dest - npos).length() < 1e-9 {
                        continue;
                    }
                    let mid = (dest + npos).normalize();
                    assert!(
                        ed.graph.pick_edge(mid, eps).is_some(),
                        "the connection from {dest:?} to {npos:?} was lost"
                    );
                }
            }
        }
        assert!(
            applied > 100 && refused > 100,
            "the scenes exercise both outcomes: {applied} applied, {refused} refused"
        );
    }

    #[test]
    fn label_tool_sets_renames_and_clears_a_face_label() {
        let mut ed = Editor::new();
        ed.set_tool(Tool::Add);
        let a = lat_lon_to_unit(0.0, 0.0);
        let b = lat_lon_to_unit(0.2, 0.0);
        let c = lat_lon_to_unit(0.1, 0.2);
        ed.on_click(snap_at(&ed, a));
        ed.on_click(snap_at(&ed, b));
        ed.on_click(snap_at(&ed, c));
        ed.on_click(snap_at(&ed, a)); //close the triangle, yielding an interior face
        ed.set_tool(Tool::Label);
        let inside = lat_lon_to_unit(0.1, 0.05);
        ed.select_area(ed.map().area_at(inside.into(), ed.graph.probe_offset())); //pick the interior face
        assert!(ed.selected_face.is_some());
        let (tinted, _) = ed.tinted_area().expect("the pick is tinted");
        assert_eq!(
            Some(tinted),
            ed.map().area_at(inside.into(), ed.graph.probe_offset()),
            "the tint lands on the picked area's AreaId"
        );
        assert_eq!(ed.selected_face_label(), None, "a fresh face is unlabeled");
        ed.set_selected_face_label("France");
        assert_eq!(ed.selected_face_label(), Some("France"));
        assert_eq!(ed.graph.labels.len(), 1);
        ed.set_selected_face_label("Spain"); //renames the existing label in place
        assert_eq!(ed.selected_face_label(), Some("Spain"));
        assert_eq!(ed.graph.labels.len(), 1, "rename reuses the label, it doesn't create a new one");
        ed.set_selected_face_label("   "); //trims to empty: clears the label
        assert_eq!(ed.selected_face_label(), None);
    }

    //a pick on a vertex sprite or an edge maps back to the graph's ids through the tags; other hits are no snap target
    #[test]
    fn picks_map_back_to_graph_ids() {
        let mut ed = Editor::new();
        ed.on_click(snap_at(&ed, lat_lon_to_unit(0.0, 0.0)));
        ed.on_click(snap_at(&ed, lat_lon_to_unit(0.0, 0.2)));
        let mut vertices = Markers::new();
        let ids: Vec<_> = ed.vertex_markers().iter().map(|&m| vertices.add(m)).collect();
        let at = |target| Hit {
            target,
            point: Some(lat_lon_to_unit(0.001, 0.1).into()),
        };
        for (i, &id) in ids.iter().enumerate() {
            let Some(SnapTarget::Vertex(v)) = ed.snap_from_hit(at(HitTarget::Marker { set: 0, id }), &vertices) else {
                panic!("a vertex sprite picks its vertex");
            };
            assert_eq!(ed.graph.vertex_position(v), ed.vertex_markers()[i].pos.into());
        }
        let Some(SnapTarget::Edge { id, point }) = ed.snap_from_hit(
            at(HitTarget::Edge {
                layer: 0,
                id: bruhl::EdgeId(0),
            }),
            &vertices,
        ) else {
            panic!("an edge pick snaps to the edge");
        };
        assert!(ed.graph.edges.contains_key(id));
        assert!((point - lat_lon_to_unit(0.0, 0.1)).length() < 1e-9, "at its nearest point to the cursor");
        assert_eq!(ed.snap_from_hit(at(HitTarget::Area { layer: 0, id: AreaId(0) }), &vertices), None);
    }

    #[test]
    fn label_tool_picks_the_whole_sphere_face_around_a_dangling_chain() {
        let mut ed = Editor::new();
        ed.set_tool(Tool::Add);
        ed.on_click(snap_at(&ed, lat_lon_to_unit(0.0, 0.0)));
        ed.on_click(snap_at(&ed, lat_lon_to_unit(0.2, 0.0)));
        assert_eq!(ed.graph.edges.len(), 1);
        ed.set_tool(Tool::Label);
        ed.select_area(ed.map().area_at(lat_lon_to_unit(-0.5, 1.0).into(), ed.graph.probe_offset()));
        assert_eq!(ed.selected_face, ed.graph.faces.keys().next(), "the sphere's only face is picked");
        assert!(ed.selected_face.is_some());
    }
}
