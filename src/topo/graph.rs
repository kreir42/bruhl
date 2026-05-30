use crate::sphere::primitives::{antipodal, arc_arc_intersect};
use glam::DVec3;
use slotmap::{SlotMap, new_key_type};

pub const ANTIPODAL_EPS: f64 = 1e-9; //two endpoints closer than this in dot-space are treated as antipodal, and the great-circle arc between them is undefined

new_key_type! {
    pub struct VertexId;
    pub struct HalfEdgeId;
    pub struct EdgeId;
    pub struct FaceId;
    pub struct LabelId;
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum VertexKind {
    Regular(DVec3),
    Derived { parents: [EdgeId; 2] }, //vertex derives its position from the intersection of two parent edges
}

#[derive(Debug, Clone)]
pub struct Vertex {
    pub kind: VertexKind,
    pub outgoing_he: Option<HalfEdgeId>, //any half-edge leaving this vertex
}

#[derive(Debug, Clone, Copy)]
pub struct HalfEdge {
    pub origin: VertexId,
    pub twin: HalfEdgeId,
    pub next: HalfEdgeId, //next half-edge around the face to this half-edge's left
    pub edge: EdgeId,
    pub face: FaceId, //the face to this half-edge's left
}

//an edge is a twin pair of half-edges plus per-edge metadata
#[derive(Debug, Clone)]
pub struct Edge {
    pub half_edges: [HalfEdgeId; 2],
    pub derived: Vec<VertexId>, //derived vertices whose positions depend on this edge
}

#[derive(Debug, Clone)]
pub struct Face {
    pub boundaries: Vec<HalfEdgeId>, //one half-edge per boundary cycle; empty for the whole-sphere face
    pub label: Option<LabelId>,
}

#[derive(Debug, Clone)]
pub struct Label {
    pub name: String,
    pub color: [f32; 3],
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum TopoError {
    #[error("vertex not found")]
    VertexNotFound,
    #[error("edge not found")]
    EdgeNotFound,
    #[error("face not found")]
    FaceNotFound,
    #[error("label not found")]
    LabelNotFound,
    #[error("self-loop edges are not allowed")]
    SelfLoop,
    #[error("an edge already exists between these vertices")]
    MultiEdge,
    #[error("antipodal edges are not allowed: the great-circle arc is undefined")]
    AntipodalEdge,
    #[error("cannot remove a vertex that still has incident edges")]
    VertexHasEdges,
}

//the half-edge graph (DCEL) over the sphere
#[derive(Debug, Clone)]
pub struct Graph {
    pub vertices: SlotMap<VertexId, Vertex>,
    pub half_edges: SlotMap<HalfEdgeId, HalfEdge>,
    pub edges: SlotMap<EdgeId, Edge>,
    pub faces: SlotMap<FaceId, Face>,
    pub labels: SlotMap<LabelId, Label>,
}

impl Default for Graph {
    fn default() -> Self {
        Self::new()
    }
}

impl Graph {
    //an empty graph whose only face is the whole sphere
    pub fn new() -> Self {
        let mut g = Graph {
            vertices: SlotMap::with_key(),
            half_edges: SlotMap::with_key(),
            edges: SlotMap::with_key(),
            faces: SlotMap::with_key(),
            labels: SlotMap::with_key(),
        };
        g.detect_faces();
        g
    }

    pub fn face_count(&self) -> usize {
        self.faces.len()
    }

    //return a vertex's unit-vector position; Derived vertices intersect their parent edges' arcs
    pub fn vertex_position(&self, v: VertexId) -> DVec3 {
        match self.vertices[v].kind {
            VertexKind::Regular(p) => p,
            VertexKind::Derived { parents } => {
                let (a0, a1) = self.edge_endpoints(parents[0]);
                let (b0, b1) = self.edge_endpoints(parents[1]);
                arc_arc_intersect(a0, a1, b0, b1).unwrap_or(DVec3::X) //None branch should be unreachable from here
            }
        }
    }

    //return an edge's endpoints
    fn edge_endpoints(&self, e: EdgeId) -> (DVec3, DVec3) {
        let h0 = self.edges[e].half_edges[0];
        let origin = self.half_edges[h0].origin;
        let target = self.half_edges[self.half_edges[h0].twin].origin;
        (self.vertex_position(origin), self.vertex_position(target))
    }

    //add an isolated regular vertex, faces are unchanged
    pub fn add_vertex(&mut self, pos: DVec3) -> VertexId {
        debug_assert!((pos.length() - 1.0).abs() < 1e-6, "vertex position must be a unit vector");
        self.vertices.insert(Vertex {
            kind: VertexKind::Regular(pos),
            outgoing_he: None,
        })
    }

    //remove an isolated vertex, refuses if any edge is still incident
    pub fn remove_vertex(&mut self, v: VertexId) -> Result<(), TopoError> {
        if !self.vertices.contains_key(v) {
            return Err(TopoError::VertexNotFound);
        }
        if self.half_edges.values().any(|he| he.origin == v) {
            return Err(TopoError::VertexHasEdges);
        }
        self.vertices.remove(v);
        Ok(())
    }

    //connect two distinct, non-antipodal vertices that aren't already connected. recomputes all faces
    pub fn add_edge(&mut self, a: VertexId, b: VertexId) -> Result<EdgeId, TopoError> {
        if !self.vertices.contains_key(a) || !self.vertices.contains_key(b) {
            return Err(TopoError::VertexNotFound);
        }
        if a == b {
            return Err(TopoError::SelfLoop);
        }
        if antipodal(self.vertex_position(a), self.vertex_position(b), ANTIPODAL_EPS) {
            return Err(TopoError::AntipodalEdge);
        }
        if self.half_edges.values().any(|he| he.origin == a && self.half_edges[he.twin].origin == b) {
            return Err(TopoError::MultiEdge);
        }
        let edge = self.edges.insert(Edge {
            half_edges: [HalfEdgeId::default(); 2],
            derived: Vec::new(),
        });
        let h_ab = self.half_edges.insert(HalfEdge {
            origin: a,
            twin: HalfEdgeId::default(),
            next: HalfEdgeId::default(),
            edge,
            face: FaceId::default(),
        });
        let h_ba = self.half_edges.insert(HalfEdge {
            origin: b,
            twin: h_ab,
            next: HalfEdgeId::default(),
            edge,
            face: FaceId::default(),
        });
        self.half_edges[h_ab].twin = h_ba;
        self.edges[edge].half_edges = [h_ab, h_ba];
        if self.vertices[a].outgoing_he.is_none() {
            self.vertices[a].outgoing_he = Some(h_ab);
        }
        if self.vertices[b].outgoing_he.is_none() {
            self.vertices[b].outgoing_he = Some(h_ba);
        }
        self.detect_faces();
        Ok(edge)
    }

    //remove an edge and its two half-edges. recomputes all faces
    pub fn remove_edge(&mut self, e: EdgeId) -> Result<(), TopoError> {
        let Some(edge) = self.edges.get(e) else {
            return Err(TopoError::EdgeNotFound);
        };
        let [h0, h1] = edge.half_edges;
        let v0 = self.half_edges[h0].origin;
        let v1 = self.half_edges[h1].origin;
        self.half_edges.remove(h0);
        self.half_edges.remove(h1);
        self.edges.remove(e);
        self.refresh_outgoing(v0);
        self.refresh_outgoing(v1);
        self.detect_faces();
        Ok(())
    }

    //repoint a vertex's outgoing_he at any surviving outgoing half-edge, or None if it became isolated
    fn refresh_outgoing(&mut self, v: VertexId) {
        let surviving = self.half_edges.iter().find(|(_, he)| he.origin == v).map(|(id, _)| id);
        if let Some(vertex) = self.vertices.get_mut(v) {
            vertex.outgoing_he = surviving;
        }
    }

    //register a label with an associated deterministic color
    pub fn add_label(&mut self, name: impl Into<String>) -> LabelId {
        let name = name.into();
        let color = auto_color(&name);
        self.labels.insert(Label { name, color })
    }

    //assign or clear a face's label
    pub fn set_face_label(&mut self, f: FaceId, label: Option<LabelId>) -> Result<(), TopoError> {
        if let Some(l) = label
            && !self.labels.contains_key(l)
        {
            return Err(TopoError::LabelNotFound);
        }
        let face = self.faces.get_mut(f).ok_or(TopoError::FaceNotFound)?;
        face.label = label;
        Ok(())
    }

    //return number of edges incident to a vertex
    pub fn vertex_degree(&self, v: VertexId) -> usize {
        self.half_edges.values().filter(|he| he.origin == v).count()
    }

    //return edges incident to a vertex, in arbitrary but deterministic order
    pub fn incident_edges(&self, v: VertexId) -> Vec<EdgeId> {
        let mut edges: Vec<EdgeId> = self.half_edges.values().filter(|he| he.origin == v).map(|he| he.edge).collect();
        edges.sort_unstable();
        edges
    }

    //return the two endpoint vertices of an edge
    pub fn edge_vertices(&self, e: EdgeId) -> (VertexId, VertexId) {
        let [h0, h1] = self.edges[e].half_edges;
        (self.half_edges[h0].origin, self.half_edges[h1].origin)
    }

    //return the neighbor of v across edge e
    pub fn edge_other_end(&self, e: EdgeId, v: VertexId) -> VertexId {
        let (a, b) = self.edge_vertices(e);
        if a == v { b } else { a }
    }

    //split edge e with a new regular vertex at pos (which should lie on the arc), returning the new vertex. topology is preserved
    pub fn split_edge(&mut self, e: EdgeId, pos: DVec3) -> Result<VertexId, TopoError> {
        if !self.edges.contains_key(e) {
            return Err(TopoError::EdgeNotFound);
        }
        let (v0, v1) = self.edge_vertices(e);
        self.remove_edge(e)?; //TODO unnecessarily recomputes topology, but only face edges need to be updated
        let mid = self.add_vertex(pos);
        //the split point lies on the short arc v0->v1, so each half is shorter than the original and well-defined
        self.add_edge(v0, mid)?; //TODO unnecessarily recomputes topology, but only face edges need to be updated
        self.add_edge(mid, v1)?; //TODO unnecessarily recomputes topology, but only face edges need to be updated
        Ok(mid)
    }
}

//deterministic RGB from a label name via FNV-1a hash into the hue wheel
fn auto_color(name: &str) -> [f32; 3] {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for byte in name.bytes() {
        h ^= byte as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hsv_to_rgb((h % 360) as f32, 0.55, 0.85)
}
fn hsv_to_rgb(hue_deg: f32, s: f32, v: f32) -> [f32; 3] {
    let c = v * s;
    let hp = (hue_deg / 60.0) % 6.0;
    let x = c * (1.0 - (hp % 2.0 - 1.0).abs());
    let (r, g, b) = match hp as i32 {
        0 => (c, x, 0.0),
        1 => (x, c, 0.0),
        2 => (0.0, c, x),
        3 => (0.0, x, c),
        4 => (x, 0.0, c),
        _ => (c, 0.0, x),
    };
    let m = v - c;
    [r + m, g + m, b + m]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sphere::primitives::lat_lon_to_unit;

    #[test]
    fn empty_graph_has_one_face() {
        let g = Graph::new();
        assert_eq!(g.face_count(), 1);
        assert_eq!(g.vertices.len(), 0);
        assert_eq!(g.half_edges.len(), 0);
        assert_eq!(g.edges.len(), 0);
    }

    #[test]
    fn isolated_vertices_do_not_split_the_sphere() {
        let mut g = Graph::new();
        g.add_vertex(lat_lon_to_unit(0.0, 0.0));
        g.add_vertex(lat_lon_to_unit(0.1, 0.1));
        assert_eq!(g.vertices.len(), 2);
        assert_eq!(g.face_count(), 1);
    }

    #[test]
    fn add_edge_creates_twin_pair_and_keeps_one_face() {
        let mut g = Graph::new();
        let a = g.add_vertex(lat_lon_to_unit(0.0, 0.0));
        let b = g.add_vertex(lat_lon_to_unit(0.0, 0.1));
        let e = g.add_edge(a, b).unwrap();
        assert_eq!(g.half_edges.len(), 2);
        assert_eq!(g.edges.len(), 1);
        //a lone edge is a dangling bridge: still one face
        assert_eq!(g.face_count(), 1);
        let [h0, h1] = g.edges[e].half_edges;
        assert_eq!(g.half_edges[h0].twin, h1);
        assert_eq!(g.half_edges[h1].twin, h0);
        assert_eq!(g.half_edges[h0].origin, a);
        assert_eq!(g.half_edges[h1].origin, b);
        assert_eq!(g.vertices[a].outgoing_he, Some(h0));
        assert_eq!(g.vertices[b].outgoing_he, Some(h1));
    }

    #[test]
    fn add_edge_refuses_self_loop() {
        let mut g = Graph::new();
        let a = g.add_vertex(lat_lon_to_unit(0.0, 0.0));
        assert_eq!(g.add_edge(a, a), Err(TopoError::SelfLoop));
    }

    #[test]
    fn add_edge_refuses_multi_edge() {
        let mut g = Graph::new();
        let a = g.add_vertex(lat_lon_to_unit(0.0, 0.0));
        let b = g.add_vertex(lat_lon_to_unit(0.0, 0.1));
        g.add_edge(a, b).unwrap();
        assert_eq!(g.add_edge(a, b), Err(TopoError::MultiEdge));
        //the reverse direction is the same edge and is also refused
        assert_eq!(g.add_edge(b, a), Err(TopoError::MultiEdge));
    }

    #[test]
    fn add_edge_refuses_antipodal_endpoints() {
        let mut g = Graph::new();
        let a = g.add_vertex(DVec3::new(1.0, 0.0, 0.0));
        let b = g.add_vertex(DVec3::new(-1.0, 0.0, 0.0));
        assert_eq!(g.add_edge(a, b), Err(TopoError::AntipodalEdge));
    }

    #[test]
    fn add_edge_refuses_missing_vertex() {
        let mut g = Graph::new();
        let a = g.add_vertex(lat_lon_to_unit(0.0, 0.0));
        let b = g.add_vertex(lat_lon_to_unit(0.0, 0.1));
        g.remove_vertex(b).unwrap();
        assert_eq!(g.add_edge(a, b), Err(TopoError::VertexNotFound));
    }

    #[test]
    fn remove_edge_restores_counts() {
        let mut g = Graph::new();
        let a = g.add_vertex(lat_lon_to_unit(0.0, 0.0));
        let b = g.add_vertex(lat_lon_to_unit(0.0, 0.1));
        let e = g.add_edge(a, b).unwrap();
        g.remove_edge(e).unwrap();
        assert_eq!(g.half_edges.len(), 0);
        assert_eq!(g.edges.len(), 0);
        assert_eq!(g.face_count(), 1);
        //both endpoints are isolated again
        assert_eq!(g.vertices[a].outgoing_he, None);
        assert_eq!(g.vertices[b].outgoing_he, None);
    }

    #[test]
    fn remove_edge_refuses_missing_edge() {
        let mut g = Graph::new();
        let a = g.add_vertex(lat_lon_to_unit(0.0, 0.0));
        let b = g.add_vertex(lat_lon_to_unit(0.0, 0.1));
        let e = g.add_edge(a, b).unwrap();
        g.remove_edge(e).unwrap();
        assert_eq!(g.remove_edge(e), Err(TopoError::EdgeNotFound));
    }

    #[test]
    fn remove_vertex_refuses_when_incident_edges_exist() {
        let mut g = Graph::new();
        let a = g.add_vertex(lat_lon_to_unit(0.0, 0.0));
        let b = g.add_vertex(lat_lon_to_unit(0.0, 0.1));
        g.add_edge(a, b).unwrap();
        assert_eq!(g.remove_vertex(a), Err(TopoError::VertexHasEdges));
        //the target endpoint is incident too
        assert_eq!(g.remove_vertex(b), Err(TopoError::VertexHasEdges));
    }

    #[test]
    fn remove_vertex_refuses_missing_vertex() {
        let mut g = Graph::new();
        let a = g.add_vertex(lat_lon_to_unit(0.0, 0.0));
        g.remove_vertex(a).unwrap();
        assert_eq!(g.remove_vertex(a), Err(TopoError::VertexNotFound));
    }

    #[test]
    fn vertex_degree_and_incident_edges_count_correctly() {
        let mut g = Graph::new();
        let c = g.add_vertex(lat_lon_to_unit(0.0, 0.0));
        let n = g.add_vertex(lat_lon_to_unit(0.1, 0.0));
        let s = g.add_vertex(lat_lon_to_unit(-0.1, 0.0));
        let e = g.add_vertex(lat_lon_to_unit(0.0, 0.1));
        assert_eq!(g.vertex_degree(c), 0);
        let e1 = g.add_edge(c, n).unwrap();
        g.add_edge(c, s).unwrap();
        g.add_edge(c, e).unwrap();
        assert_eq!(g.vertex_degree(c), 3);
        assert_eq!(g.vertex_degree(n), 1);
        assert_eq!(g.incident_edges(c).len(), 3);
        assert_eq!(g.edge_other_end(e1, c), n);
        assert_eq!(g.edge_other_end(e1, n), c);
    }

    #[test]
    fn split_edge_yields_two_collinear_edges() {
        let mut g = Graph::new();
        let a = g.add_vertex(lat_lon_to_unit(0.0, -0.2));
        let b = g.add_vertex(lat_lon_to_unit(0.0, 0.2));
        let e = g.add_edge(a, b).unwrap();
        let mid_pos = lat_lon_to_unit(0.0, 0.0);
        let mid = g.split_edge(e, mid_pos).unwrap();
        assert_eq!(g.edges.len(), 2, "one edge becomes two");
        assert_eq!(g.vertex_degree(mid), 2, "the split vertex joins both halves");
        assert_eq!(g.vertex_degree(a), 1);
        assert_eq!(g.vertex_degree(b), 1);
        assert!(matches!(g.vertices[mid].kind, VertexKind::Regular(_)));
        //the original edge id is gone
        assert!(!g.edges.contains_key(e));
    }

    #[test]
    fn split_edge_refuses_missing_edge() {
        let mut g = Graph::new();
        let a = g.add_vertex(lat_lon_to_unit(0.0, 0.0));
        let b = g.add_vertex(lat_lon_to_unit(0.0, 0.1));
        let e = g.add_edge(a, b).unwrap();
        g.remove_edge(e).unwrap();
        assert_eq!(g.split_edge(e, lat_lon_to_unit(0.0, 0.05)), Err(TopoError::EdgeNotFound));
    }

    #[test]
    fn auto_color_is_deterministic_and_distinct() {
        let c1 = auto_color("France");
        let c2 = auto_color("France");
        let c3 = auto_color("Spain");
        assert_eq!(c1, c2);
        assert_ne!(c1, c3);
        for ch in c1 {
            assert!((0.0..=1.0).contains(&ch));
        }
    }
}
