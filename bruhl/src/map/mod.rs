mod anchor;
mod area_index;
mod bounds;
mod file;
mod layers;
mod spatial;
#[cfg(test)]
mod tests;

use crate::sphere::primitives::{arc_is_well_defined, is_unit, point_in_ring, spherical_distance};
pub use anchor::AreaAnchor;
use area_index::AreaIndex;
pub use bounds::AreaBounds;
pub use file::{Encoding, MapData, MapError, MapFile, bruhl_header, is_current_bruhl};
use glam::DVec3;
pub use layers::{Group, GroupLayer, area_style, area_style_of};
use serde::{Deserialize, Serialize};
use spatial::SpatialIndex;
use std::{
    collections::{HashMap, HashSet},
    ops::Range,
    sync::{
        OnceLock,
        atomic::{AtomicU64, Ordering},
    },
};

static NEXT_MAP_ID: AtomicU64 = AtomicU64::new(0); //hands each Map a process-unique id

//dense element ids: indices in build order, so game state and cost tables can be plain Vecs indexed by id
macro_rules! dense_id {
    ($name:ident) => {
        #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
        pub struct $name(pub u32);

        impl $name {
            pub fn index(self) -> usize {
                self.0 as usize
            }
        }
    };
}
dense_id!(VertexId);
dense_id!(EdgeId);
dense_id!(AreaId);

//a topology vertex. tag is the embedder's own id for it
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct Vertex {
    pub pos: DVec3,
    pub tag: u64,
}

//a great-circle boundary edge between two vertices. tag is the embedder's own id for it
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct Edge {
    pub v0: VertexId,
    pub v1: VertexId,
    pub tag: u64,
}

//a connected region. each cycle is an oriented loop of (edge, reversed); reversed flips the edge's v0->v1 sense so the region's interior is on the left. cycles are unordered (no outer/hole split): a point is inside iff inside every cycle. tag is the embedder's own id for it. id is the game's stable name for what the area is a piece of: areas may share one (a province and its islands), and game data and display names are keyed by it
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Area {
    pub cycles: Vec<Vec<(EdgeId, bool)>>,
    pub tag: u64,
    #[serde(default)] //skipping None would misalign postcard, which isn't self-describing
    pub id: Option<String>, //always is_valid_id
}

//whether s can be an area id: non-empty ASCII letters, digits, '_' and '-', so it keys CSV, JSON, RON and code alike without quoting or escaping
pub fn is_valid_id(s: &str) -> bool {
    !s.is_empty() && s.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

//the areas on either side of an edge, looking along v0->v1. None where no cycle traverses the edge in that direction; the same area on both sides marks a spur or a bridge
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EdgeSides {
    pub left: Option<AreaId>,
    pub right: Option<AreaId>,
}

//what an edge separates, given a grouping of the areas (e.g. owner or country, one group standing for water)
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BorderClass {
    BetweenGroups, //two areas in different groups, e.g. a country border
    WithinGroup,   //two areas in the same group, e.g. a province border
    OneSided, //the same area on both sides (a spur, a dangling chain) or no area on a side (the edge of a map that leaves part of the sphere uncovered)
}

impl BorderClass {
    pub const ALL: [BorderClass; 3] = [BorderClass::BetweenGroups, BorderClass::WithinGroup, BorderClass::OneSided];
}

impl EdgeSides {
    //this edge's class when each area belongs to group(area)
    pub fn class(self, group: impl Fn(AreaId) -> u32) -> BorderClass {
        match (self.left, self.right) {
            (Some(a), Some(b)) if a != b => {
                if group(a) == group(b) {
                    BorderClass::WithinGroup
                } else {
                    BorderClass::BetweenGroups
                }
            }
            _ => BorderClass::OneSided,
        }
    }
}

#[derive(Debug)]
struct Border {
    edges: Vec<EdgeId>,
    length: f64, //summed arc length, radians
}

//every area's boundary as contiguous vertex rings, so a membership test walks a slice and the faces pass narrows them for the GPU as they stand
#[derive(Debug, Default)]
struct Rings {
    points: Vec<DVec3>,
    filament: Vec<bool>,    //parallel to points: whether the directed edge leaving that vertex has its reverse in the same ring
    spans: Vec<Range<u32>>, //per ring, its range in points
    area_spans: Vec<Range<u32>>, //per area, its range in spans
}

impl Rings {
    fn build(edges: &[Edge], vertices: &[Vertex], areas: &[Area]) -> Self {
        let mut rings = Self::default();
        for area in areas {
            let first_ring = rings.spans.len() as u32;
            for cycle in &area.cycles {
                let start = rings.points.len() as u32;
                let directed: HashSet<(EdgeId, bool)> = cycle.iter().copied().collect();
                for &(e, reversed) in cycle {
                    let edge = &edges[e.index()];
                    rings.points.push(vertices[(if reversed { edge.v1 } else { edge.v0 }).index()].pos);
                    rings.filament.push(directed.contains(&(e, !reversed)));
                }
                rings.spans.push(start..rings.points.len() as u32);
            }
            rings.area_spans.push(first_ring..rings.spans.len() as u32);
        }
        rings
    }

    fn of_area(&self, a: usize) -> Range<usize> {
        let span = &self.area_spans[a];
        span.start as usize..span.end as usize
    }

    fn ring_points(&self, ring: usize) -> &[DVec3] {
        let span = &self.spans[ring];
        &self.points[span.start as usize..span.end as usize]
    }

    fn ring_filament(&self, ring: usize) -> &[bool] {
        let span = &self.spans[ring];
        &self.filament[span.start as usize..span.end as usize]
    }

    fn ring_contains(&self, ring: usize, p: DVec3, offset: f64) -> bool {
        let filament = self.ring_filament(ring);
        point_in_ring(p, self.ring_points(ring), |i| filament[i], offset)
    }
}

//the inputs of a Map. every point is a unit vector and every edge has non-coincident, non-antipodal endpoints; tags are unique per element kind. an area's cycles are closed chains of edges with the interior on the left. validate checks all of it
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct MapBuilder {
    pub vertices: Vec<Vertex>,
    pub edges: Vec<Edge>,
    pub areas: Vec<Area>,
}

impl MapBuilder {
    //an invalid builder makes a wrong map rather than an error, so build checks only in debug builds: validate first what comes from outside, as from_bruhl does
    pub fn build(self) -> Map {
        if cfg!(debug_assertions)
            && let Err(e) = self.validate()
        {
            panic!("MapBuilder::build: {e}");
        }
        let MapBuilder { vertices, edges, mut areas } = self;
        //taken before whole-filament cycles are dropped: a dangling chain still has its area on both sides
        let sides = edge_sides(&edges, &areas);
        //whole-filament cycles (dangling chains) enclose no area. their edges still render, from the edge list
        for area in &mut areas {
            area.cycles.retain(|c| !cycle_is_filament(c));
        }
        let borders = borders(&vertices, &edges, &sides);
        let (neighbors, neighbor_spans) = neighbor_table(&borders, areas.len());
        let rings = Rings::build(&edges, &vertices, &areas);
        let bounds = (0..areas.len()).map(|a| bounds::area_bounds(&rings, a)).collect();
        let areas_len = areas.len();
        let mut area_ids: HashMap<String, Vec<AreaId>> = HashMap::new();
        for (a, area) in areas.iter().enumerate() {
            if let Some(id) = &area.id {
                area_ids.entry(id.clone()).or_default().push(AreaId(a as u32));
            }
        }
        Map {
            id: NEXT_MAP_ID.fetch_add(1, Ordering::Relaxed),
            vertex_tags: tag_table(vertices.iter().map(|v| v.tag), VertexId),
            edge_tags: tag_table(edges.iter().map(|e| e.tag), EdgeId),
            area_tags: tag_table(areas.iter().map(|a| a.tag), AreaId),
            area_ids,
            vertices,
            edges,
            areas,
            sides,
            borders,
            neighbors,
            neighbor_spans,
            rings,
            anchors: (0..areas_len).map(|_| OnceLock::new()).collect(),
            bounds,
            spatial: OnceLock::new(),
            area_index: OnceLock::new(),
        }
    }
}

fn tag_table<Id>(tags: impl Iterator<Item = u64>, id: impl Fn(u32) -> Id) -> HashMap<u64, Id> {
    tags.enumerate().map(|(i, tag)| (tag, id(i as u32))).collect()
}

impl MapBuilder {
    //check everything build relies on, naming the first element that breaks it
    pub fn validate(&self) -> Result<(), MapError> {
        let invalid = |msg: String| Err(MapError::Invalid(msg));
        if let Some(i) = self.vertices.iter().position(|v| !is_unit(v.pos)) {
            return invalid(format!("vertex {i} is not a unit vector"));
        }
        let vertex_count = self.vertices.len();
        for (i, e) in self.edges.iter().enumerate() {
            if e.v0.index() >= vertex_count || e.v1.index() >= vertex_count {
                return invalid(format!("edge {i} names a vertex past the {vertex_count} there are"));
            }
            if !arc_is_well_defined(self.vertices[e.v0.index()].pos, self.vertices[e.v1.index()].pos) {
                return invalid(format!("edge {i} has coincident or antipodal endpoints"));
            }
        }
        let mut traversed: HashMap<(EdgeId, bool), usize> = HashMap::new(); //each directed edge's area: one area per side of an edge
        for (a, area) in self.areas.iter().enumerate() {
            if let Some(id) = &area.id
                && !is_valid_id(id)
            {
                return invalid(format!("area {a}'s id {id:?} isn't non-empty ASCII letters, digits, '_' or '-'"));
            }
            for cycle in &area.cycles {
                if let Some(&(e, _)) = cycle.iter().find(|(e, _)| e.index() >= self.edges.len()) {
                    return invalid(format!("area {a} names edge {} past the {} there are", e.0, self.edges.len()));
                }
                if cycle.is_empty() || !cycle_is_closed(cycle, &self.edges) {
                    return invalid(format!("area {a} has a cycle that isn't a closed chain of edges"));
                }
                for &directed in cycle {
                    if let Some(&b) = traversed.get(&directed)
                        && b != a
                    {
                        return invalid(format!("areas {b} and {a} both run along edge {} in the same direction", directed.0.0));
                    }
                    traversed.insert(directed, a);
                }
            }
        }
        //an area bounded by nothing (dangling chains bound nothing) covers the whole sphere, leaving no room for another
        if self.areas.len() > 1
            && let Some(a) = self.areas.iter().position(|a| a.cycles.iter().all(|c| cycle_is_filament(c)))
        {
            return invalid(format!("area {a} has no enclosing cycle, so it must be the only area"));
        }
        fn unique(tags: impl Iterator<Item = u64>) -> bool {
            let mut seen = HashSet::new();
            tags.into_iter().all(|t| seen.insert(t))
        }
        for (kind, ok) in [
            ("vertex", unique(self.vertices.iter().map(|v| v.tag))),
            ("edge", unique(self.edges.iter().map(|e| e.tag))),
            ("area", unique(self.areas.iter().map(|a| a.tag))),
        ] {
            if !ok {
                return invalid(format!("two {kind}s share a tag"));
            }
        }
        Ok(())
    }
}

//each oriented edge must start where the previous one ended
fn cycle_is_closed(cycle: &[(EdgeId, bool)], edges: &[Edge]) -> bool {
    let ends = |&(e, reversed): &(EdgeId, bool)| {
        let edge = &edges[e.index()];
        if reversed { (edge.v1, edge.v0) } else { (edge.v0, edge.v1) }
    };
    (0..cycle.len()).all(|i| ends(&cycle[i]).1 == ends(&cycle[(i + 1) % cycle.len()]).0)
}

//a cycle that retraces itself (every oriented edge has its reverse also present) is a dangling filament: it encloses no area
fn cycle_is_filament(cycle: &[(EdgeId, bool)]) -> bool {
    let directed: HashSet<(EdgeId, bool)> = cycle.iter().copied().collect();
    cycle.iter().all(|&(e, reversed)| directed.contains(&(e, !reversed)))
}

fn edge_sides(edges: &[Edge], areas: &[Area]) -> Vec<EdgeSides> {
    let mut sides = vec![EdgeSides { left: None, right: None }; edges.len()];
    for (a, area) in areas.iter().enumerate() {
        let a = AreaId(a as u32);
        for &(e, reversed) in area.cycles.iter().flatten() {
            let s = &mut sides[e.index()];
            let slot = if reversed { &mut s.right } else { &mut s.left };
            *slot = Some(a);
        }
    }
    sides
}

//a border separates two distinct areas; an edge with the same area on both sides is interior, not a border. keyed on the sorted area pair
fn borders(vertices: &[Vertex], edges: &[Edge], sides: &[EdgeSides]) -> HashMap<(AreaId, AreaId), Border> {
    let mut borders: HashMap<(AreaId, AreaId), Border> = HashMap::new();
    for (i, side) in sides.iter().enumerate() {
        if let EdgeSides {
            left: Some(a),
            right: Some(b),
        } = *side
            && a != b
        {
            let e = &edges[i];
            let border = borders.entry(sorted_pair(a, b)).or_insert(Border {
                edges: Vec::new(),
                length: 0.0,
            });
            border.edges.push(EdgeId(i as u32));
            border.length += spherical_distance(vertices[e.v0.index()].pos, vertices[e.v1.index()].pos);
        }
    }
    borders
}

//each area's neighbors, ascending, in one flat list
fn neighbor_table(borders: &HashMap<(AreaId, AreaId), Border>, area_count: usize) -> (Vec<AreaId>, Vec<Range<u32>>) {
    let mut pairs: Vec<(AreaId, AreaId)> = borders.keys().flat_map(|&(a, b)| [(a, b), (b, a)]).collect();
    pairs.sort_unstable();
    let neighbors = pairs.iter().map(|&(_, b)| b).collect();
    let mut spans = Vec::with_capacity(area_count);
    let mut next = 0;
    for a in 0..area_count {
        let start = next;
        while next < pairs.len() && pairs[next].0.index() == a {
            next += 1;
        }
        spans.push(start as u32..next as u32);
    }
    (neighbors, spans)
}

fn sorted_pair(a: AreaId, b: AreaId) -> (AreaId, AreaId) {
    if a <= b { (a, b) } else { (b, a) }
}

//the static map: topology plus everything derived from it once, with no GPU state. immutable and shared as Arc<Map>; an edit builds a new one. game logic can use it headless
#[derive(Debug)]
pub struct Map {
    id: u64,
    vertices: Vec<Vertex>,
    edges: Vec<Edge>,
    areas: Vec<Area>,
    vertex_tags: HashMap<u64, VertexId>,
    edge_tags: HashMap<u64, EdgeId>,
    area_tags: HashMap<u64, AreaId>,
    area_ids: HashMap<String, Vec<AreaId>>, //per id, its areas ascending
    sides: Vec<EdgeSides>,
    borders: HashMap<(AreaId, AreaId), Border>,
    neighbors: Vec<AreaId>,
    neighbor_spans: Vec<Range<u32>>, //per area, its range in neighbors
    rings: Rings,
    bounds: Vec<AreaBounds>,
    anchors: Vec<OnceLock<AreaAnchor>>, //per area, computed on its first area_anchor query
    spatial: OnceLock<SpatialIndex>,    //built on the first nearest_* query
    area_index: OnceLock<AreaIndex>,    //built on the first area_at query
}

impl Default for Map {
    fn default() -> Self {
        MapBuilder::default().build()
    }
}

impl Map {
    //process-unique; a renderer keys what it baked from this map on it
    pub fn id(&self) -> u64 {
        self.id
    }

    pub fn vertices(&self) -> &[Vertex] {
        &self.vertices
    }

    pub fn edges(&self) -> &[Edge] {
        &self.edges
    }

    //whole-filament cycles are dropped at build, so a stored cycle always encloses area
    pub fn areas(&self) -> &[Area] {
        &self.areas
    }

    pub fn vertex_tag(&self, id: VertexId) -> u64 {
        self.vertices[id.index()].tag
    }

    pub fn edge_tag(&self, id: EdgeId) -> u64 {
        self.edges[id.index()].tag
    }

    pub fn area_tag(&self, id: AreaId) -> u64 {
        self.areas[id.index()].tag
    }

    pub fn vertex_by_tag(&self, tag: u64) -> Option<VertexId> {
        self.vertex_tags.get(&tag).copied()
    }

    pub fn edge_by_tag(&self, tag: u64) -> Option<EdgeId> {
        self.edge_tags.get(&tag).copied()
    }

    pub fn area_by_tag(&self, tag: u64) -> Option<AreaId> {
        self.area_tags.get(&tag).copied()
    }

    pub fn area_id(&self, a: AreaId) -> Option<&str> {
        self.areas[a.index()].id.as_deref()
    }

    //the areas with this id, ascending: the pieces of what it names. empty when no area has it
    pub fn areas_by_id(&self, id: &str) -> &[AreaId] {
        self.area_ids.get(id).map_or(&[], Vec::as_slice)
    }

    pub fn edge_sides(&self, id: EdgeId) -> EdgeSides {
        self.sides[id.index()]
    }

    //the areas sharing a border with a, ascending
    pub fn neighbors(&self, a: AreaId) -> &[AreaId] {
        let span = &self.neighbor_spans[a.index()];
        &self.neighbors[span.start as usize..span.end as usize]
    }

    //the shared border between two areas, ascending; empty if they are not adjacent. order-independent
    pub fn border_edges(&self, a: AreaId, b: AreaId) -> &[EdgeId] {
        self.borders.get(&sorted_pair(a, b)).map_or(&[], |border| &border.edges)
    }

    //total arc length (radians) of the shared border between two areas; 0.0 if not adjacent. order-independent
    pub fn border_length(&self, a: AreaId, b: AreaId) -> f64 {
        self.borders.get(&sorted_pair(a, b)).map_or(0.0, |border| border.length)
    }

    pub fn area_bounds(&self, a: AreaId) -> &AreaBounds {
        &self.bounds[a.index()]
    }

    //an area's boundary rings: the start vertex of each oriented edge of each cycle, in order
    pub fn area_rings(&self, a: AreaId) -> impl Iterator<Item = &[DVec3]> {
        self.rings.of_area(a.index()).map(|ring| self.rings.ring_points(ring))
    }

    //the area containing p, or None if p lies on a boundary or in no area. a point is inside iff inside every stored cycle, so an area with no stored cycles (an edgeless map, or only dangling chains) contains every point, including those on the chains. offset is the embedder's probe nudge off a boundary edge. allocates nothing once the index is built
    pub fn area_at(&self, p: DVec3, offset: f64) -> Option<AreaId> {
        debug_assert!(is_unit(p), "Map::area_at: {p:?} is not a unit vector");
        let index = self.area_index.get_or_init(|| AreaIndex::build(&self.bounds));
        let (near, unbounded) = index.candidates(p);
        //the lowest id wins, should a malformed map overlap two areas
        let hit = near.iter().copied().find(|&a| index.in_cap(a, p) && self.area_contains(a, p, offset));
        let before_hit = |&&a: &&AreaId| hit.is_none_or(|h| a < h);
        unbounded
            .iter()
            .take_while(before_hit)
            .copied()
            .find(|&a| self.area_contains(a, p, offset))
            .or(hit)
    }

    fn area_contains(&self, a: AreaId, p: DVec3, offset: f64) -> bool {
        self.rings.of_area(a.index()).all(|ring| self.rings.ring_contains(ring, p, offset))
    }

    //the nearest vertex within radius of p, as (id, angular distance)
    pub fn nearest_vertex(&self, p: DVec3, radius: f64) -> Option<(VertexId, f64)> {
        debug_assert!(is_unit(p), "Map::nearest_vertex: {p:?} is not a unit vector");
        self.spatial().nearest_vertex(&self.vertices, p, radius)
    }

    //the nearest edge within radius of p, as (id, exact nearest point on its arc)
    pub fn nearest_edge(&self, p: DVec3, radius: f64) -> Option<(EdgeId, DVec3)> {
        debug_assert!(is_unit(p), "Map::nearest_edge: {p:?} is not a unit vector");
        self.spatial().nearest_edge(p, radius)
    }

    //every edge within radius of p, once each, as (id, exact nearest point on its arc), in no order
    pub fn edges_within(&self, p: DVec3, radius: f64) -> Vec<(EdgeId, DVec3)> {
        debug_assert!(is_unit(p), "Map::edges_within: {p:?} is not a unit vector");
        let edges = self.spatial().edges_within(p, radius);
        edges.into_iter().map(|(id, on_arc, _)| (id, on_arc)).collect()
    }

    //the given edges as polylines through their vertices: each maximal chain of edges meeting two at a vertex, from end to end (or, closed, back to where it started, its first point repeated last), so a run of edges (a river, a border) can carry a label along it. chains start at the given edges' ends and junctions in the order the edges are given, and a repeated edge counts once
    pub fn edge_chains(&self, edges: &[EdgeId]) -> Vec<Vec<DVec3>> {
        let mut seen = HashSet::new();
        let order: Vec<EdgeId> = edges.iter().copied().filter(|&e| seen.insert(e)).collect();
        let mut incident: HashMap<VertexId, Vec<usize>> = HashMap::new();
        for (i, &e) in order.iter().enumerate() {
            let edge = &self.edges[e.index()];
            incident.entry(edge.v0).or_default().push(i);
            incident.entry(edge.v1).or_default().push(i);
        }
        let mut used = vec![false; order.len()];
        let mut chains = Vec::new();
        let walk = |start: VertexId, used: &mut Vec<bool>| {
            let mut points = vec![self.vertices[start.index()].pos];
            let mut at = start;
            while let Some(&i) = incident[&at].iter().find(|&&i| !used[i]) {
                used[i] = true;
                let edge = &self.edges[order[i].index()];
                at = if edge.v0 == at { edge.v1 } else { edge.v0 };
                points.push(self.vertices[at.index()].pos);
                if incident[&at].len() != 2 {
                    break;
                }
            }
            points
        };
        let ends: Vec<VertexId> = order
            .iter()
            .flat_map(|&e| [self.edges[e.index()].v0, self.edges[e.index()].v1])
            .filter(|v| incident[v].len() != 2)
            .collect();
        for v in ends {
            while incident[&v].iter().any(|&i| !used[i]) {
                chains.push(walk(v, &mut used));
            }
        }
        for i in 0..order.len() {
            if !used[i] {
                chains.push(walk(self.edges[order[i].index()].v0, &mut used));
            }
        }
        chains
    }

    fn spatial(&self) -> &SpatialIndex {
        self.spatial.get_or_init(|| SpatialIndex::build(&self.vertices, &self.edges))
    }

    //the rings as flat arrays for the faces pass: every ring vertex, its filament flag, and each ring's range
    #[cfg(feature = "render")]
    pub(crate) fn ring_buffers(&self) -> (&[DVec3], &[bool], &[Range<u32>]) {
        (&self.rings.points, &self.rings.filament, &self.rings.spans)
    }

    //an area's range in ring_buffers' ring list
    #[cfg(feature = "render")]
    pub(crate) fn area_ring_span(&self, a: usize) -> Range<u32> {
        self.rings.area_spans[a].clone()
    }
}
