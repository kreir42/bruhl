use crate::sphere::index::VertexIndex;
use bruhl::geo::{antipodal, arc_arc_intersect, azimuth_at_vertex, nearest_point_on_arc, point_on_arc, spherical_distance};
use glam::DVec3;
use serde::{Deserialize, Serialize};
use slotmap::{SlotMap, new_key_type};
use std::collections::HashSet;

pub const ANTIPODAL_EPS: f64 = 1e-9; //two endpoints closer than this in dot-space are treated as antipodal, and the great-circle arc between them is undefined

//the smallest tolerance the geometry can represent reliably: below sqrt(machine eps) ~1.49e-8, products of O(1) unit-vector quantities in the predicates lose their last reliable bit. epsilon is clamped to this floor
pub const EPSILON_FLOOR: f64 = 1.4901161193847656e-8; //f64::EPSILON.sqrt(), as a const
//default minimum feature size for a new map. comfortably above the floor, and below the smallest feature the curated tests draw (~0.045 rad)
pub const DEFAULT_EPSILON: f64 = 1e-3;

new_key_type! {
    pub struct VertexId;
    pub struct HalfEdgeId;
    pub struct EdgeId;
    pub struct FaceId;
    pub struct LabelId;
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum VertexKind {
    Regular(DVec3),
    Derived { parents: [[VertexId; 2]; 2] }, //its position is the intersection of two great circles
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Vertex {
    pub kind: VertexKind,
    pub outgoing_he: Option<HalfEdgeId>, //any half-edge leaving this vertex
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct HalfEdge {
    pub origin: VertexId,
    pub twin: HalfEdgeId,
    pub next: HalfEdgeId, //next half-edge around the face to this half-edge's left
    pub edge: EdgeId,
    pub face: FaceId, //the face to this half-edge's left
}

//an edge is a twin pair of half-edges plus per-edge metadata
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Edge {
    pub half_edges: [HalfEdgeId; 2],
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Face {
    pub boundaries: Vec<HalfEdgeId>, //one half-edge per boundary cycle; empty for the whole-sphere face
    pub label: Option<LabelId>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Label {
    pub name: String,
}

//the vertices and edges a single mutation created or destroyed, so callers (e.g. the editor's spatial indices) can update incrementally instead of rebuilding. accumulated across one mutation and drained afterwards via take_change
#[derive(Debug, Default, Clone)]
pub struct TopoChange {
    pub vertices_added: Vec<VertexId>,
    pub vertices_removed: Vec<VertexId>,
    pub edges_added: Vec<EdgeId>,
    pub edges_removed: Vec<EdgeId>,
}

//a record of which half-edges bound each labeled face, captured before a composite edit so labels can be reattached structurally afterward
#[derive(Debug, Default, Clone)]
pub struct FaceLabelSnapshot {
    half_edges: HashSet<HalfEdgeId>,              //every half-edge that existed when the snapshot was taken
    labeled: Vec<(LabelId, HashSet<HalfEdgeId>)>, //per labeled face: its label and the set of half-edges bounding it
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
    #[error("edit would create a feature smaller than the map's minimum feature size")]
    FeatureTooSmall,
}

//the half-edge graph (DCEL) over the sphere
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Graph {
    pub vertices: SlotMap<VertexId, Vertex>,
    pub half_edges: SlotMap<HalfEdgeId, HalfEdge>,
    pub edges: SlotMap<EdgeId, Edge>,
    pub faces: SlotMap<FaceId, Face>,
    pub labels: SlotMap<LabelId, Label>,
    #[serde(skip)]
    pending: TopoChange, //adds/removes of the in-progress mutation; drained by take_change
    #[serde(skip)]
    vertex_index: VertexIndex, //spatial index over vertex positions, synced by every vertex mutation
    epsilon: f64, //minimum feature size for this map: the single tolerance every snap/clearance test derives from. fixed at construction
}

impl Default for Graph {
    fn default() -> Self {
        Self::new()
    }
}

//a point the arc a->b must stop at, ordered from a: an interior crossing of an existing edge, or an existing vertex the arc passes straight through
enum ArcStop {
    Crossing(EdgeId, DVec3),
    PassThrough(VertexId),
}

impl Graph {
    //an empty graph whose only face is the whole sphere, with the default minimum feature size
    pub fn new() -> Self {
        Self::with_epsilon(DEFAULT_EPSILON)
    }

    //an empty graph with a chosen minimum feature size, clamped to the numerical-precision floor. epsilon is fixed for the life of the graph
    pub fn with_epsilon(epsilon: f64) -> Self {
        let mut g = Graph {
            vertices: SlotMap::with_key(),
            half_edges: SlotMap::with_key(),
            edges: SlotMap::with_key(),
            faces: SlotMap::with_key(),
            labels: SlotMap::with_key(),
            pending: TopoChange::default(),
            vertex_index: VertexIndex::new(),
            epsilon: epsilon.max(EPSILON_FLOOR),
        };
        g.detect_faces();
        g
    }

    //the map's minimum feature size: no two distinct features (vertex-vertex, vertex-edge) may come closer than this
    pub fn epsilon(&self) -> f64 {
        self.epsilon
    }

    //snap/coincidence radius: half the feature size, so a query point is within it of at most one feature in an epsilon-valid graph
    pub(crate) fn snap_radius(&self) -> f64 {
        self.epsilon * 0.5
    }

    //probe nudge off a boundary edge for the containment tests (interior_probe, point_in_spherical_polygon): a quarter of the feature size, so it can never overshoot the thinnest legal feature
    pub fn probe_offset(&self) -> f64 {
        self.epsilon * 0.25
    }

    //roughly the heap a clone of the graph takes, for undo's budget: its tables, the faces' boundary lists and the labels, and about as much again per vertex for the spatial index
    pub fn approx_bytes(&self) -> usize {
        use std::mem::size_of;
        let boundaries: usize = self.faces.values().map(|f| f.boundaries.len()).sum();
        let names: usize = self.labels.values().map(|l| l.name.len()).sum();
        self.vertices.capacity() * (size_of::<Vertex>() + 48)
            + self.half_edges.capacity() * size_of::<HalfEdge>()
            + self.edges.capacity() * size_of::<Edge>()
            + self.faces.capacity() * size_of::<Face>()
            + boundaries * size_of::<HalfEdgeId>()
            + self.labels.capacity() * size_of::<Label>()
            + names
    }

    pub fn face_count(&self) -> usize {
        self.faces.len()
    }

    //read-only access to the graph-maintained spatial index over vertex positions
    pub fn vertex_index(&self) -> &VertexIndex {
        debug_assert_eq!(self.vertex_index.len(), self.vertices.len(), "vertex spatial index out of sync"); //assert that it covers exactly the live vertex set
        &self.vertex_index
    }

    //rebuild the vertex spatial index from scratch
    pub fn rebuild_vertex_index(&mut self) {
        self.vertex_index = VertexIndex::from_entries(self.vertices.keys().map(|v| (v, self.vertex_position(v))));
    }

    //return and clear the set of vertices/edges changed since the last call. an item created and destroyed within the same batch nets to nothing, so drop the dead keys from the added lists before handing them out
    pub fn take_change(&mut self) -> TopoChange {
        let mut change = std::mem::take(&mut self.pending);
        change.vertices_added.retain(|&v| self.vertices.contains_key(v));
        change.edges_added.retain(|&e| self.edges.contains_key(e));
        change
    }

    //return a vertex's unit-vector position. a derived vertex's is read from the vertex index, which stored it on insertion: its anchors stay put while it is derived, so the stored crossing is the one its anchors give now, and reading it saves recomputing every anchor's position recursively. a vertex not yet indexed, during its own insertion or before rebuild_vertex_index, is computed from its anchors
    pub fn vertex_position(&self, v: VertexId) -> DVec3 {
        match self.vertices[v].kind {
            VertexKind::Regular(p) => p,
            VertexKind::Derived { parents } => self.vertex_index.position(v).unwrap_or_else(|| self.anchor_crossing(parents)),
        }
    }

    //the crossing of a derived vertex's two anchor arcs
    fn anchor_crossing(&self, [[a0, a1], [b0, b1]]: [[VertexId; 2]; 2]) -> DVec3 {
        let crossing = arc_arc_intersect(
            self.vertex_position(a0),
            self.vertex_position(a1),
            self.vertex_position(b0),
            self.vertex_position(b1),
        );
        debug_assert!(crossing.is_some(), "derived vertex anchors no longer cross"); //try_move_vertex is the only edit that moves a vertex in place and it promotes the vertex's dependents first, so anchors keep the positions they crossed at
        crossing.unwrap_or(DVec3::ZERO) //arbitrary placeholder
    }

    //freeze a derived vertex into a regular one at its current position. no-op for a regular or missing vertex. returns whether anything changed
    pub fn promote_vertex(&mut self, v: VertexId) -> bool {
        if !matches!(self.vertices.get(v).map(|vt| vt.kind), Some(VertexKind::Derived { .. })) {
            return false;
        }
        let pos = self.vertex_position(v); //anchors are still live here, so the position is well-defined
        self.vertices[v].kind = VertexKind::Regular(pos);
        true
    }

    //promote every derived vertex anchored to v
    fn promote_dependents(&mut self, v: VertexId) {
        let dependents: Vec<VertexId> = self
            .vertices
            .iter()
            .filter(|(_, vt)| matches!(vt.kind, VertexKind::Derived { parents } if parents.iter().flatten().any(|&p| p == v)))
            .map(|(id, _)| id)
            .collect();
        for d in dependents {
            self.promote_vertex(d);
        }
    }

    //add an isolated regular vertex, faces are unchanged
    pub fn add_vertex(&mut self, pos: DVec3) -> VertexId {
        debug_assert!((pos.length() - 1.0).abs() < 1e-6, "vertex position must be a unit vector");
        let v = self.vertices.insert(Vertex {
            kind: VertexKind::Regular(pos),
            outgoing_he: None,
        });
        self.vertex_index.insert(v, pos);
        self.pending.vertices_added.push(v);
        v
    }

    //add an isolated regular vertex at pos, refusing a position that breaks the minimum feature size
    pub fn try_add_vertex(&mut self, pos: DVec3) -> Result<VertexId, TopoError> {
        if !self.pos_clears_features(pos, &[], &[]) {
            return Err(TopoError::FeatureTooSmall);
        }
        Ok(self.add_vertex(pos))
    }

    //remove an isolated vertex, refuses if any edge is still incident
    pub fn remove_vertex(&mut self, v: VertexId) -> Result<(), TopoError> {
        if !self.vertices.contains_key(v) {
            return Err(TopoError::VertexNotFound);
        }
        if self.vertices[v].outgoing_he.is_some() {
            return Err(TopoError::VertexHasEdges);
        }
        self.promote_dependents(v); //any derived vertex pinned by v must be frozen before v disappears
        let pos = self.vertex_position(v); //read the indexed position before v leaves the graph
        self.vertices.remove(v);
        self.vertex_index.remove(v, pos);
        self.pending.vertices_removed.push(v);
        Ok(())
    }

    //return the ordered stop list for an arc pa->pb, sorted by distance from pa. exclude_v/exclude_e keep the arc's own endpoints and edges out of the tests
    fn arc_stops(&self, pa: DVec3, pb: DVec3, exclude_v: &[VertexId], exclude_e: &[EdgeId]) -> Vec<(f64, ArcStop)> {
        let mut stops: Vec<(f64, ArcStop)> = Vec::new();
        for (e, xpos) in self.arc_crossing_candidates(pa, pb, exclude_v, exclude_e) {
            stops.push((spherical_distance(pa, xpos), ArcStop::Crossing(e, xpos)));
        }
        for (v, vpos) in self.arc_vertices_on_at(pa, pb, exclude_v) {
            stops.push((spherical_distance(pa, vpos), ArcStop::PassThrough(v)));
        }
        stops.sort_by(|l, r| l.0.total_cmp(&r.0));
        stops
    }

    //enforce minimum feature size for the arc pa->pb broken at "stops", non-mutating: V-V along each new sub-edge, V-V along each split edge, and V-E clearance of every off-path vertex. on_path is seeded from exclude_v (the arc's own endpoints); TODO enforce E-E clearance
    fn check_feature_size(&self, pa: DVec3, pb: DVec3, stops: &[(f64, ArcStop)], exclude_v: &[VertexId]) -> Result<(), TopoError> {
        let eps = self.epsilon;
        let mut on_path: HashSet<VertexId> = exclude_v.iter().copied().collect();
        let mut path: Vec<DVec3> = vec![pa];
        for (_, stop) in stops {
            match stop {
                ArcStop::Crossing(e, x) => {
                    let (c0, c1) = self.edge_vertices(*e);
                    //splitting e at x must not leave a sub-epsilon stub on e (V-V along the split edge)
                    if spherical_distance(*x, self.vertex_position(c0)) <= eps || spherical_distance(*x, self.vertex_position(c1)) <= eps {
                        return Err(TopoError::FeatureTooSmall);
                    }
                    path.push(*x);
                }
                ArcStop::PassThrough(v) => {
                    on_path.insert(*v);
                    path.push(self.vertex_position(*v));
                }
            }
        }
        path.push(pb);
        //each new sub-edge must be longer than epsilon (V-V along the path)
        if path.windows(2).any(|w| spherical_distance(w[0], w[1]) <= eps) {
            return Err(TopoError::FeatureTooSmall);
        }
        //every off-path vertex must clear each new sub-edge by more than epsilon (V-E)
        if path.windows(2).any(|w| self.any_vertex_on_arc_within_eps(w[0], w[1], &on_path)) {
            return Err(TopoError::FeatureTooSmall);
        }
        Ok(())
    }

    //return whether weaving an arc between positions pa and pb satisfies the map's minimum feature size. exclude_v/exclude_e name the arc's own endpoints and edges
    pub fn arc_feature_ok(&self, pa: DVec3, pb: DVec3, exclude_v: &[VertexId], exclude_e: &[EdgeId]) -> bool {
        let stops = self.arc_stops(pa, pb, exclude_v, exclude_e);
        self.check_feature_size(pa, pb, &stops, exclude_v).is_ok()
    }

    //connect two distinct, non-antipodal vertices that aren't already connected, creating any derived vertices and splitting edges as needed. each chain segment updates only the face it lands in. returns the first edge of the chain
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
        if self.edge_between(a, b).is_some() {
            return Err(TopoError::MultiEdge);
        }
        //list every point the arc a->b must stop at, ordered from a, then validate minimum feature size before mutating
        let pa = self.vertex_position(a);
        let pb = self.vertex_position(b);
        let stops = self.arc_stops(pa, pb, &[a, b], &[]);
        self.check_feature_size(pa, pb, &stops, &[a, b])?;
        //the great circle of the arc a->b is pinned by [a, b] for every derived vertex it creates
        let new_anchor = [a, b];
        let mut prev = a;
        let mut first: Option<EdgeId> = None;
        for (_, stop) in stops {
            let v = match stop {
                ArcStop::Crossing(e, xpos) => {
                    let (c0, c1) = self.edge_vertices(e); //capture the crossed edge's anchors before it is split
                    let x = self.vertices.insert(Vertex {
                        kind: VertexKind::Derived {
                            parents: [new_anchor, [c0, c1]],
                        },
                        outgoing_he: None,
                    });
                    self.vertex_index.insert(x, self.vertex_position(x));
                    self.pending.vertices_added.push(x);
                    debug_assert!(
                        (self.vertex_position(x) - xpos).length() < 1e-9,
                        "derived vertex position must reconstruct the swept crossing point"
                    );
                    self.split_edge_raw(e, x); //face-preserving: c0-c1 becomes c0-x-c1, both bordering faces intact
                    x
                }
                ArcStop::PassThrough(v) => v,
            };
            //the arc may run along an edge that already exists. reuse it rather than weave a duplicate
            let segment = self.edge_between(prev, v).unwrap_or_else(|| self.insert_edge(prev, v));
            first.get_or_insert(segment);
            prev = v;
        }
        let last = self.edge_between(prev, b).unwrap_or_else(|| self.insert_edge(prev, b));
        Ok(first.unwrap_or(last))
    }

    //return existing edges whose short arc crosses the short arc pa->pb at an interior point, paired with that point, in edge-storage order. an edge naming an exclude_v vertex or itself in exclude_e is skipped, as is a crossing landing within the snap radius of an endpoint; TODO brute-force algorithm over all edges
    fn arc_crossing_candidates<'a>(
        &'a self,
        pa: DVec3,
        pb: DVec3,
        exclude_v: &'a [VertexId],
        exclude_e: &'a [EdgeId],
    ) -> impl Iterator<Item = (EdgeId, DVec3)> + 'a {
        let r = self.snap_radius();
        self.edges.keys().filter_map(move |e| {
            if exclude_e.contains(&e) {
                return None;
            }
            let (v0, v1) = self.edge_vertices(e);
            if exclude_v.contains(&v0) || exclude_v.contains(&v1) {
                return None; //shares an endpoint: the arcs meet at that vertex, not at a crossing
            }
            let p0 = self.vertex_position(v0);
            let p1 = self.vertex_position(v1);
            let x = arc_arc_intersect(pa, pb, p0, p1)?;
            if [pa, pb, p0, p1].iter().any(|&p| spherical_distance(x, p) < r) {
                return None; //the crossing snaps to an endpoint: not an interior crossing
            }
            Some((e, x))
        })
    }

    //return true if the short arc pa->pb has at least one interior crossing, under the same exclusions as arc_crossing_candidates
    fn arc_has_crossing(&self, pa: DVec3, pb: DVec3, exclude_v: &[VertexId], exclude_e: &[EdgeId]) -> bool {
        self.arc_crossing_candidates(pa, pb, exclude_v, exclude_e).next().is_some()
    }

    //return the edge directly connecting a and b, if one exists
    fn edge_between(&self, a: VertexId, b: VertexId) -> Option<EdgeId> {
        self.outgoing(a)
            .find(|&h| self.half_edges[self.half_edges[h].twin].origin == b)
            .map(|h| self.half_edges[h].edge)
    }

    //return existing vertices lying within the snap radius of the interior of the short arc pa->pb, paired with their positions, in no particular order (arc_stops sorts them with the crossings). such a near-collinear vertex is folded in as a pass-through (the arc is snapped through it). exclude_v names the arc's own endpoints
    fn arc_vertices_on_at(&self, pa: DVec3, pb: DVec3, exclude_v: &[VertexId]) -> Vec<(VertexId, DVec3)> {
        let r = self.snap_radius();
        let mut hits: Vec<(VertexId, DVec3)> = Vec::new();
        for v in self.vertex_index().candidates_near_arc(pa, pb, r) {
            if exclude_v.contains(&v) {
                continue;
            }
            let p = self.vertex_position(v);
            if spherical_distance(p, pa) < r || spherical_distance(p, pb) < r {
                continue; //snaps to an endpoint: a shared vertex, not an interior pass-through
            }
            if point_on_arc(p, pa, pb, r) {
                hits.push((v, p));
            }
        }
        hits
    }

    //a graph from a crossing-free layout whose faces are known, in one pass, with the face made for each face given: vertices, edges as vertex index pairs, and per face its boundary cycles as (edge index, reversed: the face lies left of the edge's b->a side) with its label's name. loading a map this way is O(n log n) where add_edge would re-walk the graph per edge. no feature-size checks run. an edge side no face names gets a face by detect_faces' containment grouping; a layout whose faces don't follow its edges' next-cycles is refused
    pub fn from_layout<'a>(
        epsilon: f64,
        positions: &[DVec3],
        edges: &[(usize, usize)],
        faces: impl IntoIterator<Item = (&'a [Vec<(usize, bool)>], Option<&'a str>)>,
    ) -> Result<(Self, Vec<FaceId>), String> {
        use slotmap::Key;
        let mut g = Self::with_epsilon(epsilon);
        g.faces.clear(); //a new graph is one whole-sphere face; these faces replace it
        let vs: Vec<VertexId> = positions.iter().map(|&p| g.add_vertex(p)).collect();
        let es: Vec<EdgeId> = edges.iter().map(|&(a, b)| g.insert_edge_raw(vs[a], vs[b])).collect();
        let all: HashSet<VertexId> = g.vertices.keys().collect();
        g.recompute_next_local(&all);
        let mut labels: std::collections::HashMap<&str, LabelId> = std::collections::HashMap::new();
        let mut given = Vec::new();
        for (cycles, name) in faces {
            let label = name.map(|n| *labels.entry(n).or_insert_with(|| g.add_label(n)));
            let face = g.faces.insert(Face {
                boundaries: Vec::new(),
                label,
            });
            given.push(face);
            for cycle in cycles {
                let side = |&(e, reversed): &(usize, bool)| g.edges[es[e]].half_edges[reversed as usize];
                for directed in cycle {
                    let h = side(directed);
                    if !g.half_edges[h].face.is_null() {
                        return Err(format!("edge {} has two faces on one side", directed.0));
                    }
                    g.half_edges[h].face = face;
                }
                if let Some(first) = cycle.first() {
                    let h = side(first);
                    g.faces[face].boundaries.push(h);
                }
            }
        }
        let unnamed: Vec<HalfEdgeId> = g.half_edges.iter().filter(|(_, h)| h.face.is_null()).map(|(h, _)| h).collect();
        let cycles = g.distinct_cycles(unnamed);
        for group in g.group_cycles_by_signature(&cycles) {
            let face = g.faces.insert(Face {
                boundaries: Vec::new(),
                label: None,
            });
            for i in group {
                g.faces[face].boundaries.push(cycles[i][0]);
                for &h in &cycles[i] {
                    g.half_edges[h].face = face;
                }
            }
        }
        if g.faces.is_empty() {
            g.faces.insert(Face {
                boundaries: Vec::new(),
                label: None,
            }); //no edges and no faces given: the whole sphere
        }
        if let Some((_, he)) = g.half_edges.iter().find(|(_, he)| g.half_edges[he.next].face != he.face) {
            let e = es.iter().position(|&e| e == he.edge).unwrap_or(usize::MAX);
            return Err(format!("the faces don't follow the edges around edge {e}: a face's cycle leaves it"));
        }
        g.take_change();
        Ok((g, given))
    }

    //create the twin pair for an edge a-b without validation, crossing detection, or face recompute. caller guarantees a and b are distinct and not already connected, and that the short arc a->b is well-defined
    fn insert_edge_raw(&mut self, a: VertexId, b: VertexId) -> EdgeId {
        debug_assert!(a != b);
        //TODO debug_assert for other guarantees
        let edge = self.edges.insert(Edge {
            half_edges: [HalfEdgeId::default(); 2],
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
        self.pending.edges_added.push(edge);
        edge
    }

    //connect two existing vertices whose short arc crosses no edge. only the face f the arc lands in is touched: its boundary cycles are regrouped by containment signature, reusing f's id. if f stays one face it keeps its label; if it splits in two, f keeps one child and the other is a fresh face. every other face, including the one across f's boundary, is left alone with its label
    fn insert_edge(&mut self, u: VertexId, w: VertexId) -> EdgeId {
        let f = self.face_for_insert(u, w); //the face the segment lies in, before it is woven in
        let old_boundaries = self.faces[f].boundaries.clone();
        let edge = self.insert_edge_raw(u, w);
        let [h_uw, h_wu] = self.edges[edge].half_edges;
        self.recompute_next_local(&HashSet::from([u, w])); //relink "next" at both endpoints
        //gather f's cycles after the edit: every distinct next-cycle reachable from its surviving old reps plus the two new half-edges
        let cycles = self.distinct_cycles(old_boundaries.into_iter().chain([h_uw, h_wu]));
        //single-face guard: this regrouping assumes the new edge lies in one face. TODO enforce E-E clearance, then replace guard with debug_assert
        if cycles.iter().flatten().any(|&h| h != h_uw && h != h_wu && self.half_edges[h].face != f) {
            self.detect_faces();
            return edge;
        }
        //group f's cycles into faces by containment signature, sharing group_cycles_by_signature with detect_faces but scoped to f
        let groups = self.group_cycles_by_signature(&cycles);
        let split = groups.len() > 1; //a single edge divides one face into at most two
        for (gi, idxs) in groups.into_iter().enumerate() {
            let face = if gi == 0 {
                self.faces[f].boundaries.clear();
                if split {
                    self.faces[f].label = None; //a split un-labels every resulting face
                }
                f
            } else {
                self.faces.insert(Face {
                    boundaries: Vec::new(),
                    label: None,
                })
            };
            for i in idxs {
                self.faces[face].boundaries.push(cycles[i][0]);
                for &h in &cycles[i] {
                    self.half_edges[h].face = face;
                }
            }
        }
        edge
    }

    //return the face the arc u->w lies in, determined before inserting it: the face filling the angular wedge at u (or w) where the new edge sits, or, when both endpoints are isolated, the face containing the arc's midpoint
    fn face_for_insert(&self, u: VertexId, w: VertexId) -> FaceId {
        if let Some(f) = self.wedge_face(u, w) {
            return f;
        }
        if let Some(f) = self.wedge_face(w, u) {
            return f;
        }
        let mid = (self.vertex_position(u) + self.vertex_position(w)).normalize();
        self.face_at(mid)
    }

    //return the face occupying the angular sector at "at" into which an edge toward "toward" would be inserted, or None if "at" has no incident edges
    fn wedge_face(&self, at: VertexId, toward: VertexId) -> Option<FaceId> {
        let at_pos = self.vertex_position(at);
        let mut outs: Vec<(f64, HalfEdgeId)> = self
            .outgoing(at)
            .map(|h| {
                (
                    azimuth_at_vertex(at_pos, self.vertex_position(self.half_edges[self.half_edges[h].twin].origin)),
                    h,
                )
            })
            .collect();
        if outs.is_empty() {
            return None;
        }
        outs.sort_by(|l, r| l.0.total_cmp(&r.0));
        let bearing = azimuth_at_vertex(at_pos, self.vertex_position(toward));
        let next = outs.iter().find(|(az, _)| *az > bearing).map_or(outs[0].1, |&(_, id)| id);
        Some(self.half_edges[next].face)
    }

    //replace edge e (c0-c1) with the chain c0-mid, mid-c1, where mid already lies on e's arc. the two faces e bordered keep their FaceIds and labels, gaining mid on their boundary
    fn split_edge_raw(&mut self, e: EdgeId, mid: VertexId) {
        let (c0, c1) = self.edge_vertices(e);
        let [h0, h1] = self.edges[e].half_edges; //h0: c0->c1 on fl; h1: c1->c0 on fr
        let fl = self.half_edges[h0].face; //left
        let fr = self.half_edges[h1].face; //right
        self.half_edges.remove(h0);
        self.half_edges.remove(h1);
        self.edges.remove(e);
        self.pending.edges_removed.push(e);
        self.refresh_outgoing(c0);
        self.refresh_outgoing(c1);
        let ea = self.insert_edge_raw(c0, mid); //half_edges [ha0: c0->mid, ha1: mid->c0]
        let eb = self.insert_edge_raw(mid, c1); //half_edges [hb0: mid->c1, hb1: c1->mid]
        //the only fans that changed are at c0, c1, and the new mid; relink "next" there
        self.recompute_next_local(&HashSet::from([c0, c1, mid]));
        let [ha0, ha1] = self.edges[ea].half_edges;
        let [hb0, hb1] = self.edges[eb].half_edges;
        //the c0->mid->c1 side replaces h0 on fl; the c1->mid->c0 side replaces h1 on fr
        self.half_edges[ha0].face = fl;
        self.half_edges[hb0].face = fl;
        self.half_edges[hb1].face = fr;
        self.half_edges[ha1].face = fr;
        //a boundary cycle that started at the removed h0/h1 now starts at its replacement on the same side
        if let Some(slot) = self.faces[fl].boundaries.iter_mut().find(|s| **s == h0) {
            *slot = ha0;
        }
        if let Some(slot) = self.faces[fr].boundaries.iter_mut().find(|s| **s == h1) {
            *slot = hb1;
        }
    }

    //remove an edge and its two half-edges. if the edge separated two faces they merge into one (keeping one FaceId, but unlabeled); if both sides were the same face it keeps its label
    pub fn remove_edge(&mut self, e: EdgeId) -> Result<(), TopoError> {
        let Some(edge) = self.edges.get(e) else {
            return Err(TopoError::EdgeNotFound);
        };
        let [h0, h1] = edge.half_edges;
        let v0 = self.half_edges[h0].origin;
        let v1 = self.half_edges[h1].origin;
        let fa = self.half_edges[h0].face;
        let fb = self.half_edges[h1].face;
        //editing an edge at a crossing breaks that crossing: promote the derived endpoints so they survive as regular vertices
        self.promote_vertex(v0);
        self.promote_vertex(v1);
        //splice the two half-edges out of their cycles before deleting them
        let n0 = self.half_edges[h0].next;
        let n1 = self.half_edges[h1].next;
        let p0 = self.cycle_pred(h0);
        let p1 = self.cycle_pred(h1);
        self.half_edges[p0].next = n1;
        self.half_edges[p1].next = n0;
        self.half_edges.remove(h0);
        self.half_edges.remove(h1);
        self.edges.remove(e);
        self.pending.edges_removed.push(e);
        self.refresh_outgoing(v0);
        self.refresh_outgoing(v1);
        if self.half_edges.is_empty() {
            self.faces.clear();
            self.faces.insert(Face {
                boundaries: Vec::new(),
                label: None,
            });
            return Ok(());
        }
        if fa == fb {
            //spur/bridge of one face: the face stays (its cycle may have split in two), keep the label
            let seeds: Vec<HalfEdgeId> = self.faces[fa].boundaries.iter().copied().chain([n0, n1]).collect();
            self.rebuild_boundaries(fa, seeds);
        } else {
            //the edge separated two faces: merge fb into fa and clear the label
            let mut seeds: Vec<HalfEdgeId> = self.faces[fa].boundaries.clone();
            seeds.extend(self.faces[fb].boundaries.iter().copied());
            seeds.extend([n0, n1]);
            self.rebuild_boundaries(fa, seeds); //reassigns every reachable half-edge to fa
            self.faces.remove(fb);
            self.faces[fa].label = None;
        }
        Ok(())
    }

    //repoint a vertex's outgoing_he at any surviving outgoing half-edge, or None if it became isolated. it runs mid-edit, before "next" is relinked at v, so it scans every half-edge rather than walk the fan
    fn refresh_outgoing(&mut self, v: VertexId) {
        let surviving = self.half_edges.iter().find(|(_, he)| he.origin == v).map(|(id, _)| id);
        if let Some(vertex) = self.vertices.get_mut(v) {
            vertex.outgoing_he = surviving;
        }
    }

    //register a label
    pub fn add_label(&mut self, name: impl Into<String>) -> LabelId {
        self.labels.insert(Label { name: name.into() })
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

    //record, for every labeled face, the set of half-edges bounding it across all its boundary cycles, plus the set of all half-edges currently present. paired with restore_face_labels to carry labels through a composite edit whose intermediate merges the per-operation label tracking can't follow
    pub fn snapshot_face_labels(&self) -> FaceLabelSnapshot {
        let half_edges: HashSet<HalfEdgeId> = self.half_edges.keys().collect();
        let labeled = self
            .faces
            .values()
            .filter_map(|f| {
                let label = f.label?;
                let set: HashSet<HalfEdgeId> = f.boundaries.iter().flat_map(|&start| self.cycle(start)).collect();
                Some((label, set))
            })
            .collect();
        FaceLabelSnapshot { half_edges, labeled }
    }

    //reattach the snapshot's labels to the faces that still bound the same region. a region is identified by the set of its boundary half-edges that survived the edit: an old labeled face Fo maps to a current unlabeled face Fn iff Fn's surviving half-edges are exactly Fo's surviving half-edges. this keeps a label on a merely reshaped or subdivided face but drops it on a face that genuinely split or merged. each half-edge belongs to one face, so surviving-half-edge sets are disjoint across faces and at most one match exists
    pub fn restore_face_labels(&mut self, snap: &FaceLabelSnapshot) {
        //surviving half-edges of each old labeled face; an empty set can't identify a region, so skip it
        let survivors: Vec<(LabelId, HashSet<HalfEdgeId>)> = snap
            .labeled
            .iter()
            .filter_map(|(label, set)| {
                let surv: HashSet<HalfEdgeId> = set.iter().copied().filter(|&h| self.half_edges.contains_key(h)).collect();
                (!surv.is_empty()).then_some((*label, surv))
            })
            .collect();
        let unlabeled: Vec<FaceId> = self.faces.iter().filter(|(_, f)| f.label.is_none()).map(|(id, _)| id).collect();
        for fid in unlabeled {
            //the current face's half-edges that already existed when the snapshot was taken
            let pre: HashSet<HalfEdgeId> = self.faces[fid]
                .boundaries
                .iter()
                .flat_map(|&start| self.cycle(start))
                .filter(|h| snap.half_edges.contains(h))
                .collect();
            if pre.is_empty() {
                continue;
            }
            if let Some((label, _)) = survivors.iter().find(|(_, surv)| *surv == pre) {
                self.faces[fid].label = Some(*label);
            }
        }
    }

    //the half-edges leaving v, walking its fan from outgoing_he: twin(h).next is the half-edge after h around h's origin. it needs "next" linked at v, which holds between edits but not inside one before recompute_next_local relinks it
    pub(crate) fn outgoing(&self, v: VertexId) -> impl Iterator<Item = HalfEdgeId> + '_ {
        let start = self.vertices[v].outgoing_he;
        let mut current = start;
        std::iter::from_fn(move || {
            let h = current?;
            debug_assert_eq!(self.half_edges[h].origin, v, "fan walk left its vertex (\"next\" not linked at it?)");
            let after = self.half_edges[self.half_edges[h].twin].next;
            current = (Some(after) != start).then_some(after);
            Some(h)
        })
    }

    //return number of edges incident to a vertex
    pub fn vertex_degree(&self, v: VertexId) -> usize {
        self.outgoing(v).count()
    }

    //return edges incident to a vertex, in arbitrary but deterministic order
    pub fn incident_edges(&self, v: VertexId) -> Vec<EdgeId> {
        let mut edges: Vec<EdgeId> = self.outgoing(v).map(|h| self.half_edges[h].edge).collect();
        edges.sort_unstable();
        edges
    }

    //brute-force nearest edge within snap_radius of point, with the exact nearest point on its arc. used only mid-edit, where the baked map is stale (one query per commit). cursor picking goes through bruhl's Map; TODO
    pub fn pick_edge(&self, point: DVec3, snap_radius: f64) -> Option<(EdgeId, DVec3)> {
        let mut best: Option<(EdgeId, DVec3, f64)> = None;
        for e in self.edges.keys() {
            let (v0, v1) = self.edge_vertices(e);
            let np = nearest_point_on_arc(point, self.vertex_position(v0), self.vertex_position(v1));
            let d = spherical_distance(point, np);
            if d <= snap_radius && best.is_none_or(|(_, _, bd)| d < bd) {
                best = Some((e, np, d));
            }
        }
        best.map(|(e, np, _)| (e, np))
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

    //walk each real edge incident to v, passing straight through any derived crossing vertices, to its first regular endpoint. returns (real neighbors, every sub-edge traversed, the derived crossings passed through), each deduped
    pub fn real_edges_of(&self, v: VertexId) -> (Vec<VertexId>, Vec<EdgeId>, Vec<VertexId>) {
        let mut neighbors = Vec::new();
        let mut subedges = Vec::new();
        let mut crossings = Vec::new();
        for start in self.incident_edges(v) {
            let mut prev = v;
            let mut edge = start;
            for _ in 0..=self.edges.len() {
                subedges.push(edge);
                let w = self.edge_other_end(edge, prev);
                if matches!(self.vertices[w].kind, VertexKind::Regular(_)) {
                    neighbors.push(w);
                    break;
                }
                crossings.push(w);
                //continue along the same great circle: the outgoing edge whose bearing is most opposite
                let wpos = self.vertex_position(w);
                let target_az = azimuth_at_vertex(wpos, self.vertex_position(prev)) + std::f64::consts::PI;
                let mut best: Option<(EdgeId, f64)> = None;
                for e in self.incident_edges(w) {
                    if e == edge {
                        continue;
                    }
                    let az = azimuth_at_vertex(wpos, self.vertex_position(self.edge_other_end(e, w)));
                    let diff = azimuth_abs_diff(az, target_az);
                    if best.is_none_or(|(_, d)| diff < d) {
                        best = Some((e, diff));
                    }
                }
                prev = w;
                edge = best.expect("real_edges_of found a dead-end derived vertex").0;
            }
        }
        neighbors.sort_unstable();
        neighbors.dedup();
        subedges.sort_unstable();
        subedges.dedup();
        crossings.sort_unstable();
        crossings.dedup();
        (neighbors, subedges, crossings)
    }

    //attempt a topology-preserving geometric move of regular vertex v to pos, returning true (and moving it) only when nothing structural changes. otherwise, nothing is mutated and the caller must rebuild. it is a pure geometric move iff none of v's edges cross another or pass within epsilon of another vertex, pos lands on no other edge, no edge becomes antipodal, and the rotational order of edges is preserved at v and at each neighbor. faces, FaceIds, and labels are then untouched
    pub fn try_move_vertex(&mut self, v: VertexId, pos: DVec3) -> bool {
        //only a regular vertex can be freely moved; a derived vertex's position is pinned by its anchors
        if !matches!(self.vertices.get(v).map(|vt| vt.kind), Some(VertexKind::Regular(_))) {
            return false;
        }
        //return false if any edge incident to v passes through a derived crossing
        let (neighbors, _subedges, crossings) = self.real_edges_of(v);
        if !crossings.is_empty() {
            return false;
        }
        let old_pos = self.vertex_position(v);
        let incident = self.incident_edges(v);
        //no incident edge may become antipodal at the new position
        for &n in &neighbors {
            if antipodal(pos, self.vertex_position(n), ANTIPODAL_EPS) {
                return false;
            }
        }
        //pos must clear every other vertex and every non-incident edge by more than epsilon
        if !self.pos_clears_features(pos, &[v], &incident) {
            return false;
        }
        //no incident edge may cross another edge at the new position
        for &e in &incident {
            let n = self.edge_other_end(e, v);
            let np = self.vertex_position(n);
            if self.arc_has_crossing(pos, np, &[v, n], &[e]) {
                return false;
            }
            //every other vertex must clear the moved edge by more than epsilon. one inside the snap radius belongs on the edge as a pass-through, which only the rebuild can weave
            if self.any_vertex_on_arc_within_eps(pos, np, &HashSet::from([v, n])) {
                return false;
            }
        }
        //nothing may be swept over as v moves: a feature passing from one side of an incident edge to the other silently changes which face contains it, yet the fan-order and final-position checks above never see it. the region edge (v, n) sweeps as v travels old_pos->pos is the spherical triangle (old_pos, pos, n); reject the fast path if any feature lies inside it. neighbors are excluded because their relation to v is already governed by the fan-order checks below; TODO? not all features would change faces, exclude degree<3 vertices?
        let swept_excl: Vec<VertexId> = neighbors.iter().copied().chain([v]).collect();
        for &n in &neighbors {
            let np = self.vertex_position(n);
            if self.any_vertex_in_swept_triangle(old_pos, pos, np, &swept_excl) {
                return false;
            }
        }
        //an edge can thread a swept triangle with both endpoints outside it, touching neither the final edge nor a vertex. of the triangle's three sides, the original edge (old_pos->n) is crossing-free by an earlier guard and the final edge (pos->n) is covered by the crossing test above, so it suffices to test v's own path old_pos->pos. edges incident to v share the old_pos endpoint, so they cannot cross at an interior point
        if self.arc_has_crossing(old_pos, pos, &[v], &[]) {
            return false;
        }
        //the rotational order of edges must be preserved at v and at each neighbor, else faces rewire
        if !self.fan_order_preserved(v, v, old_pos, pos) {
            return false;
        }
        for &n in &neighbors {
            if !self.fan_order_preserved(n, v, old_pos, pos) {
                return false;
            }
        }
        //a crossing on v's edges took the early return, so any crossing still anchored on v lies off them, on what remains of an arc that an earlier edit cut short. the guards above took it as fixed, and its edges still cross there, so it freezes instead of following v
        self.promote_dependents(v);
        self.vertices[v].kind = VertexKind::Regular(pos);
        self.vertex_index.update(v, old_pos, pos);
        true
    }

    //return the cyclic order of at's outgoing half-edges by azimuth, using moved_pos for vertex "moved" (so the same vertex's old and new orders are comparable)
    fn fan_order(&self, at: VertexId, moved: VertexId, moved_pos: DVec3) -> Vec<HalfEdgeId> {
        let pos_of = |x: VertexId| if x == moved { moved_pos } else { self.vertex_position(x) };
        let at_pos = pos_of(at);
        let mut outs: Vec<(f64, HalfEdgeId)> = self
            .outgoing(at)
            .map(|h| (azimuth_at_vertex(at_pos, pos_of(self.half_edges[self.half_edges[h].twin].origin)), h))
            .collect();
        outs.sort_by(|l, r| l.0.total_cmp(&r.0));
        outs.into_iter().map(|(_, id)| id).collect()
    }

    //return true if the azimuth fan order at "at" is the same with vertex "moved" taken at new_pos as at old_pos (a change would rewire faces)
    fn fan_order_preserved(&self, at: VertexId, moved: VertexId, old_pos: DVec3, new_pos: DVec3) -> bool {
        cyclic_eq(&self.fan_order(at, moved, new_pos), &self.fan_order(at, moved, old_pos))
    }

    //return true if some vertex outside "exclude" lies within epsilon of the arc a->b (V-E min feature size, seen from the arc)
    fn any_vertex_on_arc_within_eps(&self, a: DVec3, b: DVec3, exclude: &HashSet<VertexId>) -> bool {
        let eps = self.epsilon;
        self.vertex_index()
            .candidates_near_arc(a, b, eps)
            .into_iter()
            .filter(|v| !exclude.contains(v))
            .any(|v| point_on_arc(self.vertex_position(v), a, b, eps))
    }

    //return true if pos lies within epsilon of any edge not in exclude_e (V-E min feature size, seen from the point)
    fn pos_within_eps_of_any_edge(&self, pos: DVec3, exclude_e: &[EdgeId]) -> bool {
        let eps = self.epsilon;
        self.edges.keys().filter(|e| !exclude_e.contains(e)).any(|e| {
            let (o0, o1) = self.edge_vertices(e);
            point_on_arc(pos, self.vertex_position(o0), self.vertex_position(o1), eps)
        })
    }

    //return whether a vertex at pos would satisfy the minimum feature size: more than epsilon from every vertex outside exclude_v (V-V) and every edge outside exclude_e (V-E)
    pub fn pos_clears_features(&self, pos: DVec3, exclude_v: &[VertexId], exclude_e: &[EdgeId]) -> bool {
        let eps = self.epsilon;
        let vertex_too_close = self
            .vertex_index()
            .candidates_in_cap(pos, eps)
            .into_iter()
            .any(|w| !exclude_v.contains(&w) && spherical_distance(pos, self.vertex_position(w)) <= eps);
        !vertex_too_close && !self.pos_within_eps_of_any_edge(pos, exclude_e)
    }

    //return true if some vertex outside "exclude" lies strictly inside the spherical triangle a-b-c (a feature swept over would silently change faces)
    fn any_vertex_in_swept_triangle(&self, a: DVec3, b: DVec3, c: DVec3, exclude: &[VertexId]) -> bool {
        let inside = |v: &VertexId| !exclude.contains(v) && point_strictly_in_spherical_triangle(self.vertex_position(*v), a, b, c);
        //narrow to the cap around the corner centroid: the triangle is contained in it while the corners stay within a quarter sphere of the centroid. a larger or degenerate-centroid triangle falls back to a full scan
        let m = a + b + c;
        if m.length_squared() > 1e-12 {
            let m = m.normalize();
            let r = spherical_distance(m, a).max(spherical_distance(m, b)).max(spherical_distance(m, c));
            if r < std::f64::consts::FRAC_PI_2 {
                return self.vertex_index().candidates_in_cap(m, r).iter().any(inside);
            }
        }
        self.vertices.keys().any(|v| inside(&v))
    }

    //split edge e with a new regular vertex at pos (which should lie on the arc), returning the new vertex. topology is preserved
    pub fn split_edge(&mut self, e: EdgeId, pos: DVec3) -> Result<VertexId, TopoError> {
        if !self.edges.contains_key(e) {
            return Err(TopoError::EdgeNotFound);
        }
        let (v0, v1) = self.edge_vertices(e);
        let eps = self.epsilon;
        //refuse a split that would leave a sub-epsilon stub on either side (V-V min feature size)
        if spherical_distance(pos, self.vertex_position(v0)) <= eps || spherical_distance(pos, self.vertex_position(v1)) <= eps {
            return Err(TopoError::FeatureTooSmall);
        }
        //the new vertex must clear every other edge by more than epsilon (V-E min feature size): splitting near where another edge passes would create a sub-epsilon sliver
        if self.pos_within_eps_of_any_edge(pos, &[e]) {
            return Err(TopoError::FeatureTooSmall);
        }
        //splitting at a crossing breaks it: promote the derived endpoints, matching remove_edge
        self.promote_vertex(v0);
        self.promote_vertex(v1);
        let mid = self.add_vertex(pos);
        //the split point lies on the short arc v0->v1, so each half is shorter than the original and well-defined. split_edge_raw keeps both bordering faces' labels
        self.split_edge_raw(e, mid);
        Ok(mid)
    }

    //attempt the inverse of split_edge_raw: dissolve a degree-2 regular vertex v, replacing its two edges v-n0, v-n1 with a single edge n0-n1 while keeping both bordering faces' FaceIds and labels. returns true (and mutates) only when the bridge is provably non-structural: nothing currently routed through v gets re-grouped, so the two faces are the same two regions with one fewer boundary vertex. otherwise nothing is mutated and the caller must fall back. this is the degree-2 analog of try_move_vertex
    pub fn try_dissolve_vertex(&mut self, v: VertexId) -> bool {
        //only a regular, exactly-degree-2 vertex can dissolve into a single bridging edge
        if !matches!(self.vertices.get(v).map(|vt| vt.kind), Some(VertexKind::Regular(_))) {
            return false;
        }
        let incident = self.incident_edges(v);
        if incident.len() != 2 {
            return false;
        }
        let (e0, e1) = (incident[0], incident[1]);
        let n0 = self.edge_other_end(e0, v);
        let n1 = self.edge_other_end(e1, v);
        let p_v = self.vertex_position(v);
        let p_n0 = self.vertex_position(n0);
        let p_n1 = self.vertex_position(n1);
        let eps = self.epsilon;
        //the bridge n0-n1 must be a well-defined, non-duplicate edge longer than the minimum feature size; //TODO? debug_assert instead?
        if n0 == n1 || antipodal(p_n0, p_n1, ANTIPODAL_EPS) || spherical_distance(p_n0, p_n1) < eps {
            return false;
        }
        if self.edge_between(n0, n1).is_some() {
            return false; //an edge n0-n1 already exists: dissolving would make a multi-edge
        }
        //the bridge must cross no other edge (v's own edges are e0 and e1, both excluded)
        if self.arc_has_crossing(p_n0, p_n1, &[n0, n1], &[e0, e1]) {
            return false;
        }
        //no other vertex may sit within epsilon of the bridge or inside the swept corner triangle n0-v-n1
        if self.any_vertex_on_arc_within_eps(p_n0, p_n1, &HashSet::from([v, n0, n1]))
            || self.any_vertex_in_swept_triangle(p_n0, p_v, p_n1, &[v, n0, n1])
        {
            return false;
        }
        //the azimuth fan order at each neighbor must be unchanged when its edge to v is rerouted to the other neighbor (the fan substitutes the new position for the half-edge that targets v)
        if !self.fan_order_preserved(n0, v, p_v, p_n1) || !self.fan_order_preserved(n1, v, p_v, p_n0) {
            return false;
        }
        //all guards passed: splice out v and merge its two edges into one, inheriting the two bordering faces
        //a corner's bridge leaves the great circle of a crossing at n0 or n1, which breaks that crossing as in remove_edge. a v on the arc n0-n1 leaves both intact
        if !point_on_arc(p_v, p_n0, p_n1, self.snap_radius()) {
            self.promote_vertex(n0);
            self.promote_vertex(n1);
        }
        let [e0h0, e0h1] = self.edges[e0].half_edges;
        let [e1h0, e1h1] = self.edges[e1].half_edges;
        let (h_v0, h_0v) = if self.half_edges[e0h0].origin == v { (e0h0, e0h1) } else { (e0h1, e0h0) };
        let (h_v1, h_1v) = if self.half_edges[e1h0].origin == v { (e1h0, e1h1) } else { (e1h1, e1h0) };
        //the n0->v->n1 traversal (h_0v then h_v1) bounds face fl; the n1->v->n0 traversal (h_1v then h_v0) bounds fr
        let fl = self.half_edges[h_0v].face;
        let fr = self.half_edges[h_1v].face;
        self.promote_dependents(v); //any derived vertex pinned by v must be frozen before v disappears
        for h in [h_v0, h_0v, h_v1, h_1v] {
            self.half_edges.remove(h);
        }
        self.edges.remove(e0);
        self.edges.remove(e1);
        self.pending.edges_removed.push(e0);
        self.pending.edges_removed.push(e1);
        self.refresh_outgoing(n0);
        self.refresh_outgoing(n1);
        let bridge = self.insert_edge_raw(n0, n1);
        let [g0, g1] = self.edges[bridge].half_edges; //g0: n0->n1 replaces h_0v,h_v1 on fl; g1: n1->n0 replaces h_1v,h_v0 on fr
        self.recompute_next_local(&HashSet::from([n0, n1]));
        self.half_edges[g0].face = fl;
        self.half_edges[g1].face = fr;
        //a boundary cycle that named a removed half-edge now starts at its replacement on the same side
        if let Some(slot) = self.faces[fl].boundaries.iter_mut().find(|s| **s == h_0v || **s == h_v1) {
            *slot = g0;
        }
        if let Some(slot) = self.faces[fr].boundaries.iter_mut().find(|s| **s == h_1v || **s == h_v0) {
            *slot = g1;
        }
        let pos = self.vertex_position(v); //read the indexed position before v leaves the graph
        self.vertices.remove(v);
        self.vertex_index.remove(v, pos);
        self.pending.vertices_removed.push(v);
        true
    }

    //replace a degree-2 vertex v and its two edges with a single bridge between its neighbors, the structural fallback when try_dissolve_vertex refuses: the bridge runs the crossing sweep like add_edge, and the faces v bordered merge and re-split, so they lose their labels. returns true (and mutates) only when the bridge is allowed; otherwise nothing is mutated. the bridge is validated and drawn with v and its edges out of the graph, because v can lie on the arc between its neighbors, where add_edge would route through v and reuse the edges being replaced
    pub fn try_bridge_vertex(&mut self, v: VertexId) -> bool {
        let incident = self.incident_edges(v);
        let &[e0, e1] = incident.as_slice() else {
            return false;
        };
        let n0 = self.edge_other_end(e0, v);
        let n1 = self.edge_other_end(e1, v);
        let p_n0 = self.vertex_position(n0);
        let p_n1 = self.vertex_position(n1);
        if antipodal(p_n0, p_n1, ANTIPODAL_EPS) || self.edge_between(n0, n1).is_some() || !self.arc_feature_ok(p_n0, p_n1, &[v, n0, n1], &incident) {
            return false;
        }
        for e in incident {
            let _ = self.remove_edge(e);
        }
        let _ = self.remove_vertex(v);
        let bridge = self.add_edge(n0, n1);
        debug_assert!(bridge.is_ok(), "the guards above must cover every add_edge refusal: {bridge:?}");
        true
    }
}

//returns true iff p lies strictly inside the spherical triangle a-b-c. false for a degenerate triangle, which encloses no area
fn point_strictly_in_spherical_triangle(p: DVec3, a: DVec3, b: DVec3, c: DVec3) -> bool {
    for (u, w, opp) in [(a, b, c), (b, c, a), (c, a, b)] {
        let n = u.cross(w);
        let dp = n.dot(p);
        let dopp = n.dot(opp);
        if dopp.abs() < 1e-12 || dp * dopp <= 0.0 {
            return false; //degenerate edge, or p on/beyond this edge's great circle relative to the interior
        }
    }
    true
}

//returns true if two equal-length sequences are the same up to cyclic rotation
fn cyclic_eq(a: &[HalfEdgeId], b: &[HalfEdgeId]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    if a.is_empty() {
        return true;
    }
    let Some(offset) = b.iter().position(|x| *x == a[0]) else {
        return false;
    };
    (0..a.len()).all(|i| a[i] == b[(offset + i) % b.len()])
}

//smallest absolute difference between two bearings in radians
fn azimuth_abs_diff(a: f64, b: f64) -> f64 {
    let d = (a - b).rem_euclid(std::f64::consts::TAU);
    d.min(std::f64::consts::TAU - d)
}

#[cfg(test)]
mod tests {
    use super::*;
    use bruhl::geo::lat_lon_to_unit;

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
    fn add_edge_snaps_a_near_vertex_crossing_to_a_pass_through() {
        //epsilon 0.01 -> snap radius 0.005. a new edge that crosses an existing edge within the snap radius of that edge's endpoint routes through the endpoint instead of deriving a crossing vertex
        let mut g = Graph::with_epsilon(0.01);
        let c0 = g.add_vertex(lat_lon_to_unit(0.0, 0.0));
        let c1 = g.add_vertex(lat_lon_to_unit(0.0, 0.2));
        g.add_edge(c0, c1).unwrap();
        let a = g.add_vertex(lat_lon_to_unit(-0.1, 0.001));
        let b = g.add_vertex(lat_lon_to_unit(0.1, 0.001)); //the arc a->b crosses c0-c1 about 0.001 rad from c0: inside the snap radius
        g.add_edge(a, b).unwrap();
        let derived = g.vertices.values().filter(|v| matches!(v.kind, VertexKind::Derived { .. })).count();
        assert_eq!(derived, 0, "the near-endpoint crossing should snap to c0, not derive a new vertex");
        assert!(
            g.edge_between(a, c0).is_some() && g.edge_between(c0, b).is_some(),
            "the arc should route a -> c0 -> b"
        );
    }

    #[test]
    fn add_edge_refuses_a_vertex_clearance_violation() {
        //epsilon 0.01: a vertex 0.007 rad off the new arc is too far to snap (>0.005) but too close to clear (<0.01), so the edge is refused
        let mut g = Graph::with_epsilon(0.01);
        let a = g.add_vertex(lat_lon_to_unit(0.0, -0.1));
        let b = g.add_vertex(lat_lon_to_unit(0.0, 0.1));
        g.add_vertex(lat_lon_to_unit(0.007, 0.0)); //isolated obstacle 0.007 rad from the equatorial arc a->b
        assert_eq!(g.add_edge(a, b), Err(TopoError::FeatureTooSmall));
        assert!(g.edges.is_empty(), "a refused edge leaves the graph unchanged");
    }

    #[test]
    fn arc_feature_ok_agrees_with_add_edge() {
        //same clearance scene as above: the predicate the live preview reads must match the committer's verdict, without mutating
        let mut g = Graph::with_epsilon(0.01);
        let a = g.add_vertex(lat_lon_to_unit(0.0, -0.1));
        let b = g.add_vertex(lat_lon_to_unit(0.0, 0.1));
        g.add_vertex(lat_lon_to_unit(0.007, 0.0)); //0.007 rad off the equatorial arc a->b: too close to clear
        let (pa, pb) = (g.vertex_position(a), g.vertex_position(b));
        assert!(!g.arc_feature_ok(pa, pb, &[a, b], &[]), "predicate agrees the edge is refused");
        assert!(g.edges.is_empty(), "the predicate did not mutate the graph");
        assert_eq!(g.add_edge(a, b), Err(TopoError::FeatureTooSmall), "and so does the committer");
        //the same arc without the obstacle is allowed by both
        let mut g2 = Graph::with_epsilon(0.01);
        let a2 = g2.add_vertex(lat_lon_to_unit(0.0, -0.1));
        let b2 = g2.add_vertex(lat_lon_to_unit(0.0, 0.1));
        assert!(g2.arc_feature_ok(g2.vertex_position(a2), g2.vertex_position(b2), &[a2, b2], &[]));
        assert!(g2.add_edge(a2, b2).is_ok(), "an unobstructed arc is accepted by both");
    }

    #[test]
    fn split_edge_refuses_near_an_endpoint() {
        let mut g = Graph::with_epsilon(0.01);
        let a = g.add_vertex(lat_lon_to_unit(0.0, 0.0));
        let b = g.add_vertex(lat_lon_to_unit(0.0, 0.2));
        let e = g.add_edge(a, b).unwrap();
        let pos = lat_lon_to_unit(0.0, 0.005); //0.005 rad from a, below epsilon
        assert_eq!(g.split_edge(e, pos), Err(TopoError::FeatureTooSmall));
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

    //count the derived vertices in a graph
    fn derived_count(g: &Graph) -> usize {
        g.vertices.values().filter(|v| matches!(v.kind, VertexKind::Derived { .. })).count()
    }

    #[test]
    fn crossing_edges_auto_split_into_a_derived_vertex() {
        //a short equatorial arc and a short meridional arc crossing at (1,0,0)
        let mut g = Graph::new();
        let a0 = g.add_vertex(lat_lon_to_unit(0.0, -0.2));
        let a1 = g.add_vertex(lat_lon_to_unit(0.0, 0.2));
        let b0 = g.add_vertex(lat_lon_to_unit(-0.2, 0.0));
        let b1 = g.add_vertex(lat_lon_to_unit(0.2, 0.0));
        g.add_edge(a0, a1).unwrap();
        g.add_edge(b0, b1).unwrap(); //crosses the first arc
        assert_eq!(derived_count(&g), 1, "one crossing derives one vertex");
        assert_eq!(g.vertices.len(), 5, "four regular endpoints plus the crossing");
        assert_eq!(g.edges.len(), 4, "both arcs split into two at the crossing");
        //the crossing sits where the two arcs meet
        let x = g
            .vertices
            .keys()
            .find(|&v| matches!(g.vertices[v].kind, VertexKind::Derived { .. }))
            .unwrap();
        assert!((g.vertex_position(x) - DVec3::new(1.0, 0.0, 0.0)).length() < 1e-9);
        //the crossing has degree 4 and the X-shape leaves a single face
        assert_eq!(g.vertex_degree(x), 4);
        assert_eq!(g.face_count(), 1);
    }

    #[test]
    fn crossing_vertex_is_woven_into_faces() {
        //a triangle plus a chord across it: the chord crosses two sides, deriving two vertices and splitting the interior
        let mut g = Graph::new();
        let a = g.add_vertex(lat_lon_to_unit(0.15, 0.0));
        let b = g.add_vertex(lat_lon_to_unit(-0.1, -0.15));
        let c = g.add_vertex(lat_lon_to_unit(-0.1, 0.15));
        g.add_edge(a, b).unwrap();
        g.add_edge(b, c).unwrap();
        g.add_edge(c, a).unwrap();
        assert_eq!(g.face_count(), 2);
        //a chord from outside-left to outside-right that slices through the triangle, crossing sides a-b and c-a
        let l = g.add_vertex(lat_lon_to_unit(0.05, -0.3));
        let r = g.add_vertex(lat_lon_to_unit(0.05, 0.3));
        g.add_edge(l, r).unwrap();
        assert_eq!(derived_count(&g), 2, "the chord crosses two triangle sides");
        assert_eq!(g.face_count(), 3, "the chord splits the triangle interior, adding one face");
    }

    //helper: build equatorial/meridional crossing, returning (graph, derived vertex, its four anchors a0,a1,b0,b1)
    fn crossing_graph() -> (Graph, VertexId, [VertexId; 4]) {
        let mut g = Graph::new();
        let a0 = g.add_vertex(lat_lon_to_unit(0.0, -0.2));
        let a1 = g.add_vertex(lat_lon_to_unit(0.0, 0.2));
        let b0 = g.add_vertex(lat_lon_to_unit(-0.2, 0.0));
        let b1 = g.add_vertex(lat_lon_to_unit(0.2, 0.0));
        g.add_edge(a0, a1).unwrap();
        g.add_edge(b0, b1).unwrap();
        let x = g
            .vertices
            .keys()
            .find(|&v| matches!(g.vertices[v].kind, VertexKind::Derived { .. }))
            .unwrap();
        (g, x, [a0, a1, b0, b1])
    }

    #[test]
    fn removing_a_sub_edge_promotes_the_crossing() {
        let (mut g, x, _) = crossing_graph();
        let xpos = g.vertex_position(x);
        //remove one of the four sub-edges incident to the crossing
        let sub = g.incident_edges(x)[0];
        g.remove_edge(sub).unwrap();
        assert!(
            matches!(g.vertices[x].kind, VertexKind::Regular(_)),
            "the crossing is frozen into a regular vertex"
        );
        assert!((g.vertex_position(x) - xpos).length() < 1e-12, "promotion keeps the position");
        assert_eq!(g.vertex_degree(x), 3, "one of the four sub-edges is gone");
    }

    #[test]
    fn removing_an_anchor_vertex_promotes_the_crossing() {
        let (mut g, x, anchors) = crossing_graph();
        let xpos = g.vertex_position(x);
        let a0 = anchors[0];
        //tear down a0 the way the Remove tool does: drop its incident edge, then the now-isolated vertex
        for e in g.incident_edges(a0) {
            g.remove_edge(e).unwrap();
        }
        g.remove_vertex(a0).unwrap();
        assert!(
            matches!(g.vertices[x].kind, VertexKind::Regular(_)),
            "the crossing was promoted, not left dangling"
        );
        assert!((g.vertex_position(x) - xpos).length() < 1e-12);
        //a full face recompute must not touch the removed key
        assert_eq!(g.face_count(), 1);
    }

    #[test]
    fn removing_a_non_adjacent_anchor_promotes_the_crossing() {
        //a chained crossing: both derived vertices are anchored to the new edge's far endpoints, one of which is not adjacent to them
        let mut g = Graph::new();
        //two short meridional arcs to be crossed
        let p0 = g.add_vertex(lat_lon_to_unit(-0.2, -0.1));
        let p1 = g.add_vertex(lat_lon_to_unit(0.2, -0.1));
        let q0 = g.add_vertex(lat_lon_to_unit(-0.2, 0.1));
        let q1 = g.add_vertex(lat_lon_to_unit(0.2, 0.1));
        g.add_edge(p0, p1).unwrap();
        g.add_edge(q0, q1).unwrap();
        //one equatorial arc crossing both, deriving two vertices both anchored to [l, r]
        let l = g.add_vertex(lat_lon_to_unit(0.0, -0.3));
        let r = g.add_vertex(lat_lon_to_unit(0.0, 0.3));
        g.add_edge(l, r).unwrap();
        assert_eq!(derived_count(&g), 2);
        //r is an anchor of both derived vertices but adjacent to only the one nearest to it
        for e in g.incident_edges(r) {
            g.remove_edge(e).unwrap();
        }
        g.remove_vertex(r).unwrap();
        assert_eq!(derived_count(&g), 0, "both crossings promoted; none left anchored to the removed vertex");
    }

    #[test]
    fn edges_sharing_an_endpoint_do_not_derive_a_vertex() {
        //two edges fanning out from a shared vertex meet only at that vertex, which is not a crossing
        let mut g = Graph::new();
        let center = g.add_vertex(lat_lon_to_unit(0.0, 0.0));
        let n = g.add_vertex(lat_lon_to_unit(0.2, 0.0));
        let e = g.add_vertex(lat_lon_to_unit(0.0, 0.2));
        g.add_edge(center, n).unwrap();
        g.add_edge(center, e).unwrap();
        assert_eq!(derived_count(&g), 0);
        assert_eq!(g.edges.len(), 2);
    }

    #[test]
    fn an_edge_drawn_through_an_existing_vertex_weaves_it_in() {
        //a new edge whose arc passes straight through an existing vertex must connect to that vertex, not silently overlap it
        let mut g = Graph::new();
        let m = g.add_vertex(lat_lon_to_unit(0.0, 0.0));
        let s = g.add_vertex(lat_lon_to_unit(0.2, 0.0)); //a spur north of m, so m is a real vertex with an incident edge
        g.add_edge(m, s).unwrap();
        let a = g.add_vertex(lat_lon_to_unit(0.0, -0.2));
        let b = g.add_vertex(lat_lon_to_unit(0.0, 0.2)); //a, m, b are collinear on the equator
        g.add_edge(a, b).unwrap();
        assert_eq!(derived_count(&g), 0, "a pass-through reuses the existing vertex, deriving nothing");
        assert_eq!(g.vertex_degree(m), 3, "m is woven into the new edge: the spur plus both halves");
        assert_eq!(g.edges.len(), 3, "the arc a-b is split into a-m and m-b");
    }

    #[test]
    fn redrawing_an_edge_over_an_existing_collinear_path_reuses_it() {
        //an edge whose arc runs along an existing a-m-b path must reuse both sub-edges, not weave duplicates over them
        let mut g = Graph::new();
        let a = g.add_vertex(lat_lon_to_unit(0.0, -0.2));
        let m = g.add_vertex(lat_lon_to_unit(0.0, 0.0));
        let b = g.add_vertex(lat_lon_to_unit(0.0, 0.2)); //a, m, b collinear on the equator
        let am = g.add_edge(a, m).unwrap();
        let mb = g.add_edge(m, b).unwrap();
        let first = g.add_edge(a, b).unwrap(); //redraw straight over the existing path
        assert_eq!(g.edges.len(), 2, "the redraw adds no edge: both segments already exist");
        assert_eq!(first, am, "add_edge returns the first existing sub-edge leaving a");
        assert!(g.edges.contains_key(mb), "the second sub-edge is untouched");
    }

    #[test]
    fn an_edge_through_a_vertex_preserves_an_unrelated_faces_label() {
        let mut g = Graph::new();
        //a labeled triangle well to the south, untouched by the northern edit
        let t0 = g.add_vertex(lat_lon_to_unit(-0.5, 0.0));
        let t1 = g.add_vertex(lat_lon_to_unit(-0.7, -0.1));
        let t2 = g.add_vertex(lat_lon_to_unit(-0.7, 0.1));
        g.add_edge(t0, t1).unwrap();
        g.add_edge(t1, t2).unwrap();
        g.add_edge(t2, t0).unwrap();
        let inside = g.face_at(lat_lon_to_unit(-0.63, 0.0));
        let lab = g.add_label("country");
        g.set_face_label(inside, Some(lab)).unwrap();
        //a T-junction up north: a spur, then an edge drawn straight through its base vertex
        let m = g.add_vertex(lat_lon_to_unit(0.0, 0.0));
        let spur = g.add_vertex(lat_lon_to_unit(0.2, 0.0));
        g.add_edge(m, spur).unwrap();
        let a = g.add_vertex(lat_lon_to_unit(0.0, -0.2));
        let b = g.add_vertex(lat_lon_to_unit(0.0, 0.2));
        g.add_edge(a, b).unwrap();
        assert!(g.faces.contains_key(inside), "the unrelated face keeps its id, not rebuilt from scratch");
        assert_eq!(g.faces[inside].label, Some(lab), "the unrelated labeled face keeps its label");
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
    fn real_edges_of_walks_through_a_crossing() {
        let (g, x, [a0, a1, b0, b1]) = crossing_graph();
        //from an arm endpoint, the real neighbor is the far end of its arc, the crossing walked through
        let (neighbors, subedges, crossings) = g.real_edges_of(a0);
        assert_eq!(neighbors, vec![a1]);
        assert_eq!(crossings, vec![x]);
        assert_eq!(subedges.len(), 2);
        //from the crossing itself, all four arms are real neighbors and nothing is walked through
        let (neighbors, subedges, crossings) = g.real_edges_of(x);
        let mut expected = vec![a0, a1, b0, b1];
        expected.sort_unstable();
        assert_eq!(neighbors, expected);
        assert!(crossings.is_empty());
        assert_eq!(subedges.len(), 4);
    }

    //helper: a small triangle around the +X cap, returning (graph, [a, b, c], closing edge c-a)
    fn triangle() -> (Graph, [VertexId; 3], EdgeId) {
        let mut g = Graph::new();
        let a = g.add_vertex(lat_lon_to_unit(0.1, 0.0));
        let b = g.add_vertex(lat_lon_to_unit(-0.05, -0.05));
        let c = g.add_vertex(lat_lon_to_unit(-0.05, 0.05));
        g.add_edge(a, b).unwrap();
        g.add_edge(b, c).unwrap();
        let closing = g.add_edge(c, a).unwrap();
        (g, [a, b, c], closing)
    }

    const CAP: DVec3 = DVec3::new(1.0, 0.0, 0.0); //inside the +X cap triangle
    const ANTIPODE: DVec3 = DVec3::new(-1.0, 0.0, 0.0); //in the exterior face

    #[test]
    fn splitting_an_edge_preserves_both_adjacent_face_labels() {
        let (mut g, _, closing) = triangle();
        let inside = g.face_at(CAP);
        let outside = g.face_at(ANTIPODE);
        let li = g.add_label("inside");
        let lo = g.add_label("outside");
        g.set_face_label(inside, Some(li)).unwrap();
        g.set_face_label(outside, Some(lo)).unwrap();
        let (v0, v1) = g.edge_vertices(closing);
        let mid = (g.vertex_position(v0) + g.vertex_position(v1)).normalize();
        g.split_edge(closing, mid).unwrap();
        assert_eq!(g.face_count(), 2, "an edge subdivision changes no face");
        //both faces keep their FaceId and label: a subdivision is structurally unchanged
        assert_eq!(g.face_at(CAP), inside, "the inside face keeps its id");
        assert_eq!(g.face_at(ANTIPODE), outside, "the outside face keeps its id");
        assert_eq!(g.faces[inside].label, Some(li));
        assert_eq!(g.faces[outside].label, Some(lo));
    }

    #[test]
    fn closing_a_loop_splits_a_face_and_unlabels_both_children() {
        //an open path a-b-c is one whole-sphere face; label it, then close it into a triangle
        let mut g = Graph::new();
        let a = g.add_vertex(lat_lon_to_unit(0.1, 0.0));
        let b = g.add_vertex(lat_lon_to_unit(-0.05, -0.05));
        let c = g.add_vertex(lat_lon_to_unit(-0.05, 0.05));
        g.add_edge(a, b).unwrap();
        g.add_edge(b, c).unwrap();
        assert_eq!(g.face_count(), 1);
        let whole = g.face_at(ANTIPODE);
        let lab = g.add_label("whole");
        g.set_face_label(whole, Some(lab)).unwrap();
        g.add_edge(c, a).unwrap();
        assert_eq!(g.face_count(), 2, "closing the loop splits the face in two");
        //a split un-labels every resulting face
        assert!(g.faces.values().all(|f| f.label.is_none()), "a split un-labels both children");
        //one child reuses the original FaceId for stability
        assert!(g.faces.contains_key(whole), "one child keeps the split face's id");
    }

    #[test]
    fn removing_a_border_merges_to_one_unlabeled_face_reusing_a_faceid() {
        let (mut g, _, closing) = triangle();
        assert_eq!(g.face_count(), 2);
        let inside = g.face_at(CAP);
        let outside = g.face_at(ANTIPODE);
        let lab = g.add_label("country");
        g.set_face_label(inside, Some(lab)).unwrap();
        g.remove_edge(closing).unwrap();
        assert_eq!(g.face_count(), 1, "reopening the triangle merges the two faces");
        let merged = g.face_at(CAP);
        assert_eq!(g.faces[merged].label, None, "a merge un-labels the result");
        //the surviving face reuses one of the two merged FaceIds
        assert!(g.faces.contains_key(inside) || g.faces.contains_key(outside));
    }

    #[test]
    fn an_edit_bordering_an_unchanged_face_keeps_its_label() {
        //an edit that touches a labeled face's vertex but doesn't restructure that face must keep its label
        let (mut g, [a, _, _], _) = triangle();
        let inside = g.face_at(CAP);
        let lab = g.add_label("inside");
        g.set_face_label(inside, Some(lab)).unwrap();
        //a dangling spur from triangle vertex a out into the exterior face; it borders "inside" at a but only restructures the exterior
        let outer = g.add_vertex(lat_lon_to_unit(0.4, 0.0));
        g.add_edge(a, outer).unwrap();
        assert_eq!(g.face_count(), 2, "a spur encloses no new area");
        assert_eq!(g.face_at(CAP), inside, "the bordering-but-unchanged face keeps its id");
        assert_eq!(g.faces[inside].label, Some(lab), "and keeps its label");
    }

    #[test]
    fn bridging_a_hole_to_its_outer_ring_keeps_the_face_and_its_label() {
        //a big triangle with a smaller one strictly inside
        let mut g = Graph::new();
        let o0 = g.add_vertex(lat_lon_to_unit(0.3, 0.0));
        let o1 = g.add_vertex(lat_lon_to_unit(-0.15, -0.27));
        let o2 = g.add_vertex(lat_lon_to_unit(-0.15, 0.27));
        g.add_edge(o0, o1).unwrap();
        g.add_edge(o1, o2).unwrap();
        g.add_edge(o2, o0).unwrap();
        let i0 = g.add_vertex(lat_lon_to_unit(0.06, 0.0));
        let i1 = g.add_vertex(lat_lon_to_unit(-0.03, -0.05));
        let i2 = g.add_vertex(lat_lon_to_unit(-0.03, 0.05));
        g.add_edge(i0, i1).unwrap();
        g.add_edge(i1, i2).unwrap();
        g.add_edge(i2, i0).unwrap();
        assert_eq!(g.face_count(), 3);
        let annulus_pt = lat_lon_to_unit(0.18, 0.0);
        let annulus = g.face_at(annulus_pt);
        assert_eq!(g.faces[annulus].boundaries.len(), 2, "the annulus has a hole");
        let lab = g.add_label("annulus");
        g.set_face_label(annulus, Some(lab)).unwrap();
        //bridge the outer ring to the inner ring across the annulus
        g.add_edge(o0, i0).unwrap();
        assert_eq!(g.face_count(), 3, "a bridge merges two boundary cycles of one face, adding no face");
        assert_eq!(g.face_at(annulus_pt), annulus, "the annulus keeps its id");
        assert_eq!(g.faces[annulus].label, Some(lab), "a bridge keeps the face's label");
    }

    #[test]
    fn try_move_vertex_preserves_labels_on_a_topology_neutral_nudge() {
        let (mut g, [a, _, _], _) = triangle();
        let inside = g.face_at(CAP);
        let lab = g.add_label("x");
        g.set_face_label(inside, Some(lab)).unwrap();
        let target = lat_lon_to_unit(0.13, 0.0); //a small nudge of vertex a
        assert!(g.try_move_vertex(a, target), "a topology-neutral nudge succeeds");
        assert!((g.vertex_position(a) - target).length() < 1e-12, "the vertex actually moved");
        assert_eq!(g.face_count(), 2);
        assert_eq!(g.face_at(CAP), inside, "the face keeps its id");
        assert_eq!(g.faces[inside].label, Some(lab), "a topology-preserving move keeps the label");
    }

    #[test]
    fn try_move_vertex_refuses_sweeping_an_edge_over_an_island() {
        //a square with a small isolated triangle strictly inside it. dragging a corner inward so an edge sweeps past the island would leave the island geometrically outside the quad while its cycle is still assigned to the inside face, corrupting the partition. the fast path must refuse so the caller rebuilds
        let (mut g, [_, ne, _, _]) = square();
        let i0 = g.add_vertex(lat_lon_to_unit(0.06, 0.06)); //near the ne corner, inside the square
        let i1 = g.add_vertex(lat_lon_to_unit(0.02, 0.06));
        let i2 = g.add_vertex(lat_lon_to_unit(0.06, 0.02));
        g.add_edge(i0, i1).unwrap();
        g.add_edge(i1, i2).unwrap();
        g.add_edge(i2, i0).unwrap();
        let before = g.vertex_position(ne);
        let target = lat_lon_to_unit(-0.04, -0.04); //pull ne deep inside, sweeping its edges over the island
        assert!(!g.try_move_vertex(ne, target), "sweeping an edge over the island is not topology-neutral");
        assert!((g.vertex_position(ne) - before).length() < 1e-12, "nothing was mutated");
    }

    #[test]
    fn try_move_vertex_refuses_flipping_a_triangle_across_its_base() {
        //triangle v-n0-n1 with v north of the n0-n1 base. dragging v south across the base flips the triangle inside-out: the next-pointers are unchanged (all three vertices are degree 2, so cyclic fan order can't detect the inversion) but each cycle's interior-on-left now encloses the opposite region. the path old_pos->pos crosses the base edge, which the swept-path edge test catches
        let mut g = Graph::new();
        let v = g.add_vertex(lat_lon_to_unit(0.2, 0.0));
        let n0 = g.add_vertex(lat_lon_to_unit(-0.1, -0.1));
        let n1 = g.add_vertex(lat_lon_to_unit(-0.1, 0.1));
        g.add_edge(v, n0).unwrap();
        g.add_edge(n0, n1).unwrap();
        g.add_edge(n1, v).unwrap();
        let target = lat_lon_to_unit(-0.3, 0.0); //south of the n0-n1 base
        assert!(
            !g.try_move_vertex(v, target),
            "flipping the triangle across its base is not topology-neutral"
        );
    }

    #[test]
    fn try_move_vertex_refuses_an_edge_passing_within_epsilon_of_a_vertex() {
        let eps = DEFAULT_EPSILON;
        //none of these strays is strictly inside a swept triangle: the first and third lie along a move with no swept area, the second is past the final edge, and the fourth is v's own neighbor, which the sweep test excludes
        let cases = [
            ("along the move", (0.0, -0.2), (0.75 * eps, 0.1), (0.0, 0.0), (0.0, 0.3), false),
            ("past the sweep", (-0.2, 0.0), (0.0, -0.75 * eps), (0.2, 0.1), (0.2, 0.0), false),
            ("inside the snap radius", (0.0, -0.2), (0.25 * eps, 0.1), (0.0, 0.0), (0.0, 0.3), false),
            ("v's other neighbor", (0.0, -0.2), (0.75 * eps, 0.1), (0.2, 0.1), (0.0, 0.3), true),
        ];
        for (name, n, stray, v, dest, connect_stray) in cases {
            let mut g = Graph::new();
            let n = g.add_vertex(lat_lon_to_unit(n.0, n.1));
            let stray = g.add_vertex(lat_lon_to_unit(stray.0, stray.1));
            let v = g.add_vertex(lat_lon_to_unit(v.0, v.1));
            g.add_edge(v, n).unwrap();
            if connect_stray {
                g.add_edge(v, stray).unwrap();
            }
            let before = g.vertex_position(v);
            assert!(!g.try_move_vertex(v, lat_lon_to_unit(dest.0, dest.1)), "{name}");
            assert!((g.vertex_position(v) - before).length() < 1e-12, "{name}: nothing was mutated");
        }
    }

    #[test]
    fn try_move_vertex_freezes_a_crossing_a_split_left_anchored_on_the_moved_vertex() {
        let mut g = Graph::new();
        let (c0, c1) = (g.add_vertex(lat_lon_to_unit(-0.2, -0.1)), g.add_vertex(lat_lon_to_unit(0.2, -0.1)));
        let (d0, d1) = (g.add_vertex(lat_lon_to_unit(-0.2, 0.1)), g.add_vertex(lat_lon_to_unit(0.2, 0.1)));
        g.add_edge(c0, c1).unwrap();
        g.add_edge(d0, d1).unwrap();
        let a = g.add_vertex(lat_lon_to_unit(0.0, -0.3));
        let b = g.add_vertex(lat_lon_to_unit(0.0, 0.3));
        g.add_edge(a, b).unwrap();
        assert_eq!(derived_count(&g), 2);
        //splitting the end sub-edge at b promotes only its crossing, so the crossing at lon -0.1 stays anchored on a-b while b no longer reaches it through a crossing
        let m = lat_lon_to_unit(0.0, 0.2);
        let (end, _) = g.pick_edge(m, 0.01).unwrap();
        g.split_edge(end, m).unwrap();
        assert_eq!(derived_count(&g), 1);
        let far = g
            .vertices
            .keys()
            .find(|&v| matches!(g.vertices[v].kind, VertexKind::Derived { .. }))
            .unwrap();
        let far_pos = g.vertex_position(far);

        let dest = lat_lon_to_unit(0.05, 0.3);
        assert!(g.try_move_vertex(b, dest));
        assert_eq!(g.vertex_position(b), dest);
        assert!(matches!(g.vertices[far].kind, VertexKind::Regular(_)));
        assert_eq!(g.vertex_position(far), far_pos, "the crossing stays where the edges still cross");
    }

    #[test]
    fn try_move_vertex_allows_an_edge_clearing_a_vertex_by_more_than_epsilon() {
        let mut g = Graph::new();
        let n = g.add_vertex(lat_lon_to_unit(0.0, -0.2));
        g.add_vertex(lat_lon_to_unit(2.0 * DEFAULT_EPSILON, 0.1));
        let v = g.add_vertex(lat_lon_to_unit(0.0, 0.0));
        g.add_edge(v, n).unwrap();
        assert!(g.try_move_vertex(v, lat_lon_to_unit(0.0, 0.3)));
    }

    //helper: a square around the +X cap, corners in order, returning (graph, [nw, ne, se, sw])
    fn square() -> (Graph, [VertexId; 4]) {
        let mut g = Graph::new();
        let nw = g.add_vertex(lat_lon_to_unit(0.1, -0.1));
        let ne = g.add_vertex(lat_lon_to_unit(0.1, 0.1));
        let se = g.add_vertex(lat_lon_to_unit(-0.1, 0.1));
        let sw = g.add_vertex(lat_lon_to_unit(-0.1, -0.1));
        g.add_edge(nw, ne).unwrap();
        g.add_edge(ne, se).unwrap();
        g.add_edge(se, sw).unwrap();
        g.add_edge(sw, nw).unwrap();
        (g, [nw, ne, se, sw])
    }

    //helper: a point well inside the square but off the nw-se diagonal, so face_at is unambiguous after a corner dissolve
    fn square_inside_point() -> DVec3 {
        lat_lon_to_unit(-0.04, -0.04)
    }

    #[test]
    fn dissolving_a_square_corner_keeps_both_face_labels() {
        //the headline case: deleting a degree-2 corner turns the square into a triangle without disturbing either face
        let (mut g, [_, ne, _, _]) = square();
        let inside = g.face_at(square_inside_point());
        let outside = g.face_at(ANTIPODE);
        let li = g.add_label("inside");
        let lo = g.add_label("outside");
        g.set_face_label(inside, Some(li)).unwrap();
        g.set_face_label(outside, Some(lo)).unwrap();
        assert!(g.try_dissolve_vertex(ne), "a square corner dissolves cleanly");
        assert_eq!(g.face_count(), 2, "square -> triangle is still inside + outside");
        assert!(!g.vertices.contains_key(ne), "the corner vertex is gone");
        assert_eq!(g.edges.len(), 3, "four sides became three");
        assert_eq!(g.face_at(square_inside_point()), inside, "the inside face keeps its id");
        assert_eq!(g.face_at(ANTIPODE), outside, "the outside face keeps its id");
        assert_eq!(g.faces[inside].label, Some(li));
        assert_eq!(g.faces[outside].label, Some(lo));
    }

    #[test]
    fn dissolving_a_subdivision_vertex_restores_the_edge_and_keeps_labels() {
        //dissolving the midpoint of a subdivided edge is the exact inverse of split_edge: labels survive both ways
        let (mut g, _, closing) = triangle();
        let inside = g.face_at(CAP);
        let outside = g.face_at(ANTIPODE);
        let li = g.add_label("in");
        let lo = g.add_label("out");
        g.set_face_label(inside, Some(li)).unwrap();
        g.set_face_label(outside, Some(lo)).unwrap();
        let (v0, v1) = g.edge_vertices(closing);
        let mid_pos = (g.vertex_position(v0) + g.vertex_position(v1)).normalize();
        let mid = g.split_edge(closing, mid_pos).unwrap();
        assert!(g.try_dissolve_vertex(mid), "a collinear subdivision vertex dissolves back");
        assert_eq!(g.face_count(), 2);
        assert_eq!(g.faces[inside].label, Some(li), "inside label survives the round trip");
        assert_eq!(g.faces[outside].label, Some(lo), "outside label survives the round trip");
    }

    #[test]
    fn dissolve_refuses_when_the_bridge_would_duplicate_an_edge() {
        let (mut g, [nw, ne, se, _]) = square();
        g.add_edge(nw, se).unwrap(); //the diagonal already connects ne's two neighbors
        let edges_before = g.edges.len();
        let faces_before = g.face_count();
        assert!(!g.try_dissolve_vertex(ne), "dissolving would duplicate the nw-se edge");
        assert_eq!(g.edges.len(), edges_before, "nothing was mutated");
        assert_eq!(g.face_count(), faces_before);
        assert!(g.vertices.contains_key(ne));
    }

    #[test]
    fn dissolve_refuses_when_a_feature_sits_in_the_swept_corner() {
        //a small isolated triangle in the ne corner: the nw-se cut would sweep it from the inside face to the outside
        let (mut g, [_, ne, _, _]) = square();
        let i0 = g.add_vertex(lat_lon_to_unit(0.07, 0.07));
        let i1 = g.add_vertex(lat_lon_to_unit(0.03, 0.07));
        let i2 = g.add_vertex(lat_lon_to_unit(0.07, 0.03));
        g.add_edge(i0, i1).unwrap();
        g.add_edge(i1, i2).unwrap();
        g.add_edge(i2, i0).unwrap();
        let edges_before = g.edges.len();
        let faces_before = g.face_count();
        assert!(!g.try_dissolve_vertex(ne), "the cut would move the island between faces");
        assert_eq!(g.edges.len(), edges_before, "nothing was mutated");
        assert_eq!(g.face_count(), faces_before);
        assert!(g.vertices.contains_key(ne));
    }

    #[test]
    fn restore_reattaches_labels_to_a_reshaped_face_after_a_merge_and_resplit() {
        //a border is removed (merging two labeled faces) then re-added (re-splitting). the per-op tracking unlabels both children; restore reattaches each label by its surviving half-edges
        let (mut g, [a, _, c], closing) = triangle();
        let inside = g.face_at(CAP);
        let outside = g.face_at(ANTIPODE);
        let li = g.add_label("inside");
        let lo = g.add_label("outside");
        g.set_face_label(inside, Some(li)).unwrap();
        g.set_face_label(outside, Some(lo)).unwrap();
        let snap = g.snapshot_face_labels();
        g.remove_edge(closing).unwrap(); //merge inside + outside into one unlabeled face
        assert_eq!(g.face_count(), 1);
        g.add_edge(c, a).unwrap(); //re-split; insert_edge unlabels both children
        assert_eq!(g.face_count(), 2);
        assert!(g.faces.values().all(|f| f.label.is_none()), "the round trip dropped both labels");
        g.restore_face_labels(&snap);
        assert_eq!(g.faces[g.face_at(CAP)].label, Some(li), "the reshaped inside face regains its label");
        assert_eq!(
            g.faces[g.face_at(ANTIPODE)].label,
            Some(lo),
            "the reshaped outside face regains its label"
        );
    }

    #[test]
    fn restore_drops_a_label_on_a_genuine_merge() {
        //a border removed for good merges two faces into one. restore must not pick one old label for the merged region
        let (mut g, _, closing) = triangle();
        let inside = g.face_at(CAP);
        let outside = g.face_at(ANTIPODE);
        let li = g.add_label("inside");
        let lo = g.add_label("outside");
        g.set_face_label(inside, Some(li)).unwrap();
        g.set_face_label(outside, Some(lo)).unwrap();
        let snap = g.snapshot_face_labels();
        g.remove_edge(closing).unwrap();
        assert_eq!(g.face_count(), 1);
        g.restore_face_labels(&snap);
        assert_eq!(g.faces[g.face_at(CAP)].label, None, "a genuinely merged face stays unlabeled");
    }

    #[test]
    fn restore_drops_labels_on_a_genuine_split() {
        //closing an open path splits one labeled face into two. restore must un-label both children, not carry the parent label into one
        let mut g = Graph::new();
        let a = g.add_vertex(lat_lon_to_unit(0.1, 0.0));
        let b = g.add_vertex(lat_lon_to_unit(-0.05, -0.05));
        let c = g.add_vertex(lat_lon_to_unit(-0.05, 0.05));
        g.add_edge(a, b).unwrap();
        g.add_edge(b, c).unwrap();
        let whole = g.face_at(ANTIPODE);
        let lab = g.add_label("whole");
        g.set_face_label(whole, Some(lab)).unwrap();
        let snap = g.snapshot_face_labels();
        g.add_edge(c, a).unwrap(); //close the loop: one face becomes two
        assert_eq!(g.face_count(), 2);
        g.restore_face_labels(&snap);
        assert!(g.faces.values().all(|f| f.label.is_none()), "neither child of a split inherits the label");
    }

    #[test]
    fn restore_keeps_an_unrelated_faces_label_through_a_neighboring_resplit() {
        //a third labeled region untouched by the merge/resplit must keep its label and not be reassigned. two stacked triangles sharing the a-b edge region: dissolve and rebuild near one, leaving the other intact
        let (mut g, [a, _, c], closing) = triangle();
        let inside = g.face_at(CAP);
        let li = g.add_label("inside");
        g.set_face_label(inside, Some(li)).unwrap();
        let snap = g.snapshot_face_labels();
        g.remove_edge(closing).unwrap();
        g.add_edge(c, a).unwrap();
        g.restore_face_labels(&snap);
        assert_eq!(g.faces[g.face_at(CAP)].label, Some(li));
        assert_eq!(
            g.faces[g.face_at(ANTIPODE)].label,
            None,
            "the never-labeled exterior is not assigned a label"
        );
    }

    #[test]
    fn dissolving_between_two_crossings_keeps_labels_and_both_crossings() {
        //m sits on the chord across the square, with a live crossing on either side of it
        let (mut g, _) = square();
        let m = g.add_vertex(lat_lon_to_unit(0.0, 0.05));
        let west = g.add_vertex(lat_lon_to_unit(0.0, -0.2));
        let east = g.add_vertex(lat_lon_to_unit(0.0, 0.2));
        g.add_edge(west, east).unwrap();
        assert_eq!(g.vertex_degree(m), 2);
        assert_eq!(derived_count(&g), 2);
        let (above, below) = (lat_lon_to_unit(0.05, 0.0), lat_lon_to_unit(-0.05, 0.0));
        let (f_above, f_below) = (g.face_at(above), g.face_at(below));
        let (la, lb) = (g.add_label("above"), g.add_label("below"));
        g.set_face_label(f_above, Some(la)).unwrap();
        g.set_face_label(f_below, Some(lb)).unwrap();
        assert!(g.try_dissolve_vertex(m), "the crossings beside m don't change which faces it borders");
        assert!(!g.vertices.contains_key(m));
        assert_eq!(derived_count(&g), 2, "the crossings stay live");
        assert_eq!(g.face_at(above), f_above);
        assert_eq!(g.face_at(below), f_below);
        assert_eq!(g.faces[f_above].label, Some(la));
        assert_eq!(g.faces[f_below].label, Some(lb));
        assert_eq!(g.real_edges_of(west).0, vec![east], "the chain is still one real edge");
    }

    #[test]
    fn dissolving_a_corner_beside_a_crossing_promotes_the_crossing() {
        //a-x-m-b is one real edge, crossed at x. cutting m-b and turning m into a corner leaves x anchored on a-b
        let mut g = Graph::new();
        let m = g.add_vertex(lat_lon_to_unit(0.0, 0.1));
        let a = g.add_vertex(lat_lon_to_unit(0.0, -0.3));
        let b = g.add_vertex(lat_lon_to_unit(0.0, 0.3));
        let p = g.add_vertex(lat_lon_to_unit(-0.2, -0.1));
        let q = g.add_vertex(lat_lon_to_unit(0.2, -0.1));
        g.add_edge(p, q).unwrap();
        g.add_edge(a, b).unwrap();
        let x = g.vertex_index().nearest(lat_lon_to_unit(0.0, -0.1)).unwrap().0;
        let m_b = g.edge_between(m, b).unwrap();
        g.remove_edge(m_b).unwrap();
        let corner_to = g.add_vertex(lat_lon_to_unit(0.3, 0.1));
        g.add_edge(m, corner_to).unwrap();
        assert!(matches!(g.vertices[x].kind, VertexKind::Derived { .. }));
        assert!(g.try_dissolve_vertex(m));
        assert!(
            matches!(g.vertices[x].kind, VertexKind::Regular(_)),
            "the bridge left a-b's great circle, so x no longer follows its anchors"
        );
        assert!(g.edge_between(x, corner_to).is_some());
    }

    #[test]
    fn bridging_a_vertex_on_its_neighbors_arc_draws_a_single_edge() {
        let mut g = Graph::new();
        let a = g.add_vertex(lat_lon_to_unit(0.0, -0.2));
        let b = g.add_vertex(lat_lon_to_unit(0.0, 0.2));
        let e = g.add_edge(a, b).unwrap();
        let m = g.split_edge(e, lat_lon_to_unit(0.0, 0.0)).unwrap();
        assert!(g.try_bridge_vertex(m));
        assert!(!g.vertices.contains_key(m));
        assert_eq!(g.edges.len(), 1);
        assert!(g.edge_between(a, b).is_some());
    }

    #[test]
    fn bridging_a_corner_weaves_a_crossing_into_the_bridge() {
        let mut g = Graph::new();
        let nw = g.add_vertex(lat_lon_to_unit(0.1, -0.1));
        let ne = g.add_vertex(lat_lon_to_unit(0.1, 0.1));
        let se = g.add_vertex(lat_lon_to_unit(-0.1, 0.1));
        g.add_edge(nw, ne).unwrap();
        g.add_edge(ne, se).unwrap();
        let s0 = g.add_vertex(lat_lon_to_unit(0.03, 0.03));
        let s1 = g.add_vertex(lat_lon_to_unit(-0.03, -0.03));
        g.add_edge(s0, s1).unwrap(); //straddles the nw-se diagonal
        assert!(!g.try_dissolve_vertex(ne), "the bridge crosses s0-s1");
        assert!(g.try_bridge_vertex(ne));
        assert!(!g.vertices.contains_key(ne));
        assert_eq!(derived_count(&g), 1);
        assert_eq!(g.edges.len(), 4, "both the bridge and s0-s1 split at the crossing");
    }

    #[test]
    fn a_refused_bridge_mutates_nothing() {
        let mut g = Graph::new();
        let a = g.add_vertex(lat_lon_to_unit(0.0, -0.2));
        let b = g.add_vertex(lat_lon_to_unit(0.0, 0.2));
        let e = g.add_edge(a, b).unwrap();
        let m = g.split_edge(e, lat_lon_to_unit(0.0, 0.0)).unwrap();
        //off the arc by more than the snap radius and less than epsilon, so a bridge there breaks the minimum feature size
        g.add_vertex(lat_lon_to_unit(0.75 * g.epsilon(), 0.1));
        assert!(!g.try_dissolve_vertex(m));
        assert!(!g.try_bridge_vertex(m), "the bridge passes too close to the stray vertex");
        assert!(g.vertices.contains_key(m));
        assert_eq!(g.edges.len(), 2);
        assert!(g.edge_between(a, m).is_some() && g.edge_between(m, b).is_some());

        let (mut g, [nw, ne, se, _]) = square();
        g.add_edge(nw, se).unwrap(); //already joins ne's two neighbors
        let edges_before = g.edges.len();
        assert!(!g.try_bridge_vertex(ne), "the bridge would duplicate nw-se");
        assert!(g.vertices.contains_key(ne));
        assert_eq!(g.edges.len(), edges_before);

        let (mut g, [_, ne, _, _]) = square();
        let outer = g.add_vertex(lat_lon_to_unit(0.4, 0.4));
        g.add_edge(ne, outer).unwrap();
        let edges_before = g.edges.len();
        assert!(!g.try_bridge_vertex(ne), "only a degree-2 vertex has one bridge");
        assert_eq!(g.edges.len(), edges_before);
    }

    #[test]
    fn dissolve_refuses_a_high_degree_vertex() {
        //only a degree-2 vertex can dissolve into a single bridge
        let (mut g, [_, ne, _, _]) = square();
        let outer = g.add_vertex(lat_lon_to_unit(0.4, 0.4));
        g.add_edge(ne, outer).unwrap(); //ne is now degree 3
        assert!(!g.try_dissolve_vertex(ne));
        assert!(g.vertices.contains_key(ne));
    }

    //a deterministic linear congruential generator so we don't need an rng crate
    struct Lcg(u64);
    impl Lcg {
        fn next_u64(&mut self) -> u64 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            self.0
        }
        fn unit_f64(&mut self) -> f64 {
            (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
        }
    }

    //the internal vertex index must track every mutation path: drive random edits through all of them and compare against a fresh rebuild
    #[test]
    fn vertex_index_stays_in_sync_through_random_edits() {
        let mut rng = Lcg(0x001D_EACC_E550_F00D);
        let mut g = Graph::new();
        for _ in 0..7 {
            let lat = (rng.unit_f64() - 0.5) * 1.0;
            let lon = (rng.unit_f64() - 0.5) * 1.0;
            g.add_vertex(lat_lon_to_unit(lat, lon));
        }
        for _ in 0..250 {
            let verts: Vec<_> = g.vertices.keys().collect();
            let edges: Vec<_> = g.edges.keys().collect();
            let roll = rng.unit_f64();
            if roll < 0.15 {
                g.add_vertex(lat_lon_to_unit((rng.unit_f64() - 0.5) * 1.0, (rng.unit_f64() - 0.5) * 1.0));
            } else if roll < 0.45 && verts.len() >= 2 {
                let a = verts[(rng.next_u64() as usize) % verts.len()];
                let b = verts[(rng.next_u64() as usize) % verts.len()];
                let _ = g.add_edge(a, b); //may derive crossing vertices
            } else if roll < 0.6 && !edges.is_empty() {
                let e = edges[(rng.next_u64() as usize) % edges.len()];
                let (v0, v1) = g.edge_vertices(e);
                let mid = (g.vertex_position(v0) + g.vertex_position(v1)).normalize();
                let _ = g.split_edge(e, mid);
            } else if roll < 0.7 && !verts.is_empty() {
                let v = verts[(rng.next_u64() as usize) % verts.len()];
                let pos = lat_lon_to_unit((rng.unit_f64() - 0.5) * 1.0, (rng.unit_f64() - 0.5) * 1.0);
                let _ = g.try_move_vertex(v, pos);
            } else if roll < 0.8 && !verts.is_empty() {
                let v = verts[(rng.next_u64() as usize) % verts.len()];
                if !g.try_dissolve_vertex(v) && !g.try_bridge_vertex(v) {
                    let _ = g.remove_vertex(v); //refuses unless isolated
                }
            } else if !edges.is_empty() {
                let e = edges[(rng.next_u64() as usize) % edges.len()];
                g.remove_edge(e).unwrap();
            }
            let _ = g.take_change();
            //the incremental index must hold exactly the live vertices, each at its current position
            assert_eq!(g.vertex_index().len(), g.vertices.len(), "vertex index drifted from the live vertex set");
            for v in g.vertices.keys() {
                let hits = g.vertex_index().candidates_in_cap(g.vertex_position(v), 1e-9);
                assert!(
                    hits.contains(&v),
                    "a live vertex is missing from the index or indexed at a stale position"
                );
            }
        }
    }

    //the index-narrowed arc scans must answer exactly like a brute-force scan over all vertices
    #[test]
    fn arc_vertex_scans_match_brute_force() {
        let mut rng = Lcg(0x0A5C_A4B1_A5ED_C0DE);
        let mut g = Graph::with_epsilon(0.02);
        for _ in 0..300 {
            let lat = (rng.unit_f64() - 0.5) * std::f64::consts::PI;
            let lon = (rng.unit_f64() - 0.5) * 2.0 * std::f64::consts::PI;
            g.add_vertex(lat_lon_to_unit(lat, lon));
        }
        let verts: Vec<_> = g.vertices.keys().collect();
        let r = g.snap_radius();
        let eps = g.epsilon();
        for _ in 0..150 {
            let pa = lat_lon_to_unit(
                (rng.unit_f64() - 0.5) * std::f64::consts::PI,
                (rng.unit_f64() - 0.5) * 2.0 * std::f64::consts::PI,
            );
            let pb = lat_lon_to_unit(
                (rng.unit_f64() - 0.5) * std::f64::consts::PI,
                (rng.unit_f64() - 0.5) * 2.0 * std::f64::consts::PI,
            );
            if antipodal(pa, pb, 1e-6) {
                continue;
            }
            let exclude = [verts[(rng.next_u64() as usize) % verts.len()]];
            //arc_vertices_on_at: same hits as a scan over every vertex, compared as sets
            let mut got = g.arc_vertices_on_at(pa, pb, &exclude);
            got.sort_by_key(|&(v, _)| v);
            let mut want: Vec<(VertexId, DVec3)> = g
                .vertices
                .keys()
                .filter(|v| !exclude.contains(v))
                .map(|v| (v, g.vertex_position(v)))
                .filter(|&(_, p)| spherical_distance(p, pa) >= r && spherical_distance(p, pb) >= r)
                .filter(|&(_, p)| point_on_arc(p, pa, pb, r))
                .collect();
            want.sort_by_key(|&(v, _)| v);
            assert_eq!(got, want, "arc_vertices_on_at diverged from a brute-force scan");
            //any_vertex_on_arc_within_eps: same verdict as a scan over every vertex
            let excl: HashSet<VertexId> = exclude.iter().copied().collect();
            let brute = g
                .vertices
                .keys()
                .filter(|v| !excl.contains(v))
                .any(|v| point_on_arc(g.vertex_position(v), pa, pb, eps));
            assert_eq!(g.any_vertex_on_arc_within_eps(pa, pb, &excl), brute);
        }
    }
}
