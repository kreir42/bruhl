mod anchor;
mod area_index;
mod background;
mod blob;
mod bounds;
mod file;
mod layers;
mod places;
mod spatial;
#[cfg(test)]
mod tests;

use crate::sphere::primitives::{arc_is_well_defined, is_unit, point_in_ring, spherical_distance};
pub use anchor::AreaAnchor;
use area_index::AreaIndex;
pub use background::{Background, ImageBytes, ImagePlacement, ImageProjection, image_format};
pub use blob::Aligned;
use blob::{BlobReader, BlobWriter};
pub use bounds::AreaBounds;
use bytemuck::{Pod, Zeroable};
pub use file::{Encoding, MapData, MapError, MapFile, bruhl_header};
use glam::DVec3;
pub use layers::{Group, GroupLayer, area_group, area_groups, area_style_of, layer_over};
pub use places::{Place, PlaceKind};
use serde::{Deserialize, Serialize};
use spatial::SpatialIndex;
use std::{
    borrow::Cow,
    collections::{HashMap, HashSet},
    ops::Range,
    sync::{
        OnceLock,
        atomic::{AtomicU64, Ordering},
    },
};

static NEXT_MAP_ID: AtomicU64 = AtomicU64::new(0); //hands each Map a process-unique id

pub const DEFAULT_EPSILON: f64 = 1e-3; //radians (6.4 km on the Earth): a map's minimum feature size unless it names its own
pub const MIN_EPSILON: f64 = 1.4901161193847656e-8; //radians: f64::EPSILON.sqrt(), as a const; below it the sphere math can't tell features apart
pub const MAX_EPSILON: f64 = 0.1; //radians: a coarser minimum would leave no room for a map

//dense element ids: indices in build order, so game state and cost tables can be plain Vecs indexed by id
macro_rules! dense_id {
    ($name:ident) => {
        #[repr(transparent)]
        #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, Pod, Zeroable)]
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

//a topology vertex. tag is the embedder's own id for it. repr(C) like every type a Map stores, so a baked map can borrow its tables straight from bytes
#[repr(C)]
#[derive(Clone, Copy, Debug, Serialize, Deserialize, Pod, Zeroable)]
pub struct Vertex {
    pub pos: DVec3,
    pub tag: u64,
}

//a great-circle boundary edge between two vertices. tag is the embedder's own id for it
#[repr(C)]
#[derive(Clone, Copy, Debug, Serialize, Deserialize, Pod, Zeroable)]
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

//an edge as a cycle runs along it, packed in one u32: the edge's id, and in the top bit whether the cycle runs it against its v0->v1 sense. a map holds at most MAX_EDGES edges for it
#[repr(transparent)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Pod, Zeroable)]
pub(crate) struct DirectedEdge(u32);

pub(crate) const MAX_EDGES: usize = 1 << 31;

impl DirectedEdge {
    pub fn new(edge: EdgeId, reversed: bool) -> Self {
        debug_assert!(edge.index() < MAX_EDGES, "DirectedEdge::new: edge {} past MAX_EDGES", edge.0);
        Self(edge.0 | (reversed as u32) << 31)
    }

    pub fn edge(self) -> EdgeId {
        EdgeId(self.0 & !(1 << 31))
    }

    //whether the cycle runs the edge from v1 to v0
    pub fn reversed(self) -> bool {
        self.0 >> 31 != 0
    }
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

//one of a Map's tables: owned by a map built at run time, borrowed from the binary by a baked one
type Table<T> = Cow<'static, [T]>;

//the starts of variable-length runs in a flat array, plus its end: run i is offsets[i]..offsets[i + 1]. one table of runs (an area's cycles, a cycle's edges, an area's neighbors, a border's edges, an id's bytes) is a flat array and its Offsets, with nothing nested to allocate
#[derive(Debug)]
struct Offsets(Table<u32>);

impl Offsets {
    fn new() -> Self {
        Self(Cow::Owned(vec![0]))
    }

    //close the current run where the flat array now ends
    fn push(&mut self, end: usize) {
        self.0.to_mut().push(end as u32);
    }

    fn len(&self) -> usize {
        self.0.len() - 1
    }

    fn range(&self, i: usize) -> Range<usize> {
        self.0[i] as usize..self.0[i + 1] as usize
    }
}

//finds an element by its tag. nothing is stored when the tags are 0..n in order, as a .bruhl file's are (both tables empty); otherwise the tags sorted, with each one's index
#[derive(Debug)]
struct TagIndex {
    tags: Table<u64>,
    indices: Table<u32>, //parallel to tags
}

impl TagIndex {
    fn build<T>(items: &[T], tag: impl Fn(&T) -> u64) -> Self {
        if items.iter().enumerate().all(|(i, item)| tag(item) == i as u64) {
            return Self {
                tags: Cow::Borrowed(&[]),
                indices: Cow::Borrowed(&[]),
            };
        }
        let mut pairs: Vec<(u64, u32)> = items.iter().enumerate().map(|(i, item)| (tag(item), i as u32)).collect();
        pairs.sort_unstable();
        Self {
            tags: pairs.iter().map(|p| p.0).collect(),
            indices: pairs.iter().map(|p| p.1).collect(),
        }
    }

    //the index of the element with this tag, among count
    fn get(&self, tag: u64, count: usize) -> Option<u32> {
        if self.tags.is_empty() {
            return (tag < count as u64).then_some(tag as u32);
        }
        self.tags.binary_search(&tag).ok().map(|i| self.indices[i])
    }
}

//which directed edges the last marked cycle holds, kept across cycles so telling a cycle's filament edges allocates nothing
struct CycleMarks {
    marks: Vec<[u32; 2]>, //per edge and direction (forward, reversed), the last cycle that ran along it
    cycle: u32,
}

impl CycleMarks {
    fn new(edges: usize) -> Self {
        Self {
            marks: vec![[u32::MAX; 2]; edges],
            cycle: 0,
        }
    }

    //mark a cycle's directed edges, forgetting the previous cycle's
    fn mark(&mut self, cycle: &[(EdgeId, bool)]) {
        self.cycle += 1;
        for &(e, reversed) in cycle {
            self.marks[e.index()][reversed as usize] = self.cycle;
        }
    }

    //whether the marked cycle also runs along this directed edge's reverse: a filament edge
    fn is_filament(&self, (e, reversed): (EdgeId, bool)) -> bool {
        self.marks[e.index()][!reversed as usize] == self.cycle
    }

    //whether every edge of the marked cycle is a filament edge: it retraces itself, a dangling chain enclosing no area
    fn all_filament(&self, cycle: &[(EdgeId, bool)]) -> bool {
        cycle.iter().all(|&d| self.is_filament(d))
    }
}

//every area's boundary as contiguous vertex rings, so a membership test walks a slice and the faces pass narrows them for the GPU as they stand. a ring is a stored cycle: its points are the start vertices of the cycle's oriented edges, so points, filament and edges run in parallel
#[derive(Debug)]
struct Rings {
    points: Table<DVec3>,
    filament: Table<bool>,      //whether the directed edge leaving that point has its reverse in the same ring
    edges: Table<DirectedEdge>, //the edge leaving that point
    ring_offsets: Offsets,      //per ring, its run of points
    area_offsets: Offsets,      //per area, its run of rings
}

impl Rings {
    //every area's cycles but the whole-filament ones (dangling chains), which enclose no area. their edges still render, from the edge list
    fn build(edges: &[Edge], vertices: &[Vertex], areas: &[Area]) -> Self {
        let (mut points, mut filament, mut directed) = (Vec::new(), Vec::new(), Vec::new());
        let (mut ring_offsets, mut area_offsets) = (Offsets::new(), Offsets::new());
        let mut marks = CycleMarks::new(edges.len());
        for area in areas {
            for cycle in &area.cycles {
                marks.mark(cycle);
                if marks.all_filament(cycle) {
                    continue;
                }
                for &(e, reversed) in cycle {
                    let edge = &edges[e.index()];
                    points.push(vertices[(if reversed { edge.v1 } else { edge.v0 }).index()].pos);
                    filament.push(marks.is_filament((e, reversed)));
                    directed.push(DirectedEdge::new(e, reversed));
                }
                ring_offsets.push(points.len());
            }
            area_offsets.push(ring_offsets.len());
        }
        Self {
            points: points.into(),
            filament: filament.into(),
            edges: directed.into(),
            ring_offsets,
            area_offsets,
        }
    }

    //an area's rings, as ring indices
    fn of_area(&self, a: usize) -> Range<usize> {
        self.area_offsets.range(a)
    }

    fn ring_points(&self, ring: usize) -> &[DVec3] {
        &self.points[self.ring_offsets.range(ring)]
    }

    fn ring_filament(&self, ring: usize) -> &[bool] {
        &self.filament[self.ring_offsets.range(ring)]
    }

    fn ring_edges(&self, ring: usize) -> &[DirectedEdge] {
        &self.edges[self.ring_offsets.range(ring)]
    }

    fn ring_contains(&self, ring: usize, p: DVec3, offset: f64) -> bool {
        let filament = self.ring_filament(ring);
        point_in_ring(p, self.ring_points(ring), |i| filament[i], offset)
    }
}

//the inputs of a Map. every point is a unit vector and every edge has non-coincident, non-antipodal endpoints; tags are unique per element kind. an area's cycles are closed chains of edges with the interior on the left. validate checks all of it. epsilon is the map's minimum feature size, the one tolerance its editing, picking and drawing derive theirs from: no two features of the map should come closer
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MapBuilder {
    pub epsilon: f64, //radians, in MIN_EPSILON..=MAX_EPSILON
    pub vertices: Vec<Vertex>,
    pub edges: Vec<Edge>,
    pub areas: Vec<Area>,
}

impl Default for MapBuilder {
    fn default() -> Self {
        Self {
            epsilon: DEFAULT_EPSILON,
            vertices: Vec::new(),
            edges: Vec::new(),
            areas: Vec::new(),
        }
    }
}

const NO_AREA: u32 = u32::MAX; //an empty side in Map::sides

impl MapBuilder {
    //an invalid builder makes a wrong map rather than an error, so build checks only in debug builds: validate first what comes from outside, as from_bruhl does
    pub fn build(self) -> Map {
        if cfg!(debug_assertions)
            && let Err(e) = self.validate()
        {
            panic!("MapBuilder::build: {e}");
        }
        let MapBuilder {
            epsilon,
            vertices,
            edges,
            areas,
        } = self;
        //taken over every cycle, the whole-filament ones too: a dangling chain still has its area on both sides
        let sides = edge_sides(&edges, &areas);
        let rings = Rings::build(&edges, &vertices, &areas);
        let (border_pairs, border_offsets, border_edges, border_lengths) = borders(&vertices, &edges, &sides);
        let (neighbor_offsets, neighbors, neighbor_borders) = neighbor_table(&border_pairs, areas.len());
        let bounds = (0..areas.len()).map(|a| bounds::area_bounds(&rings, a)).collect();
        let (mut id_text, mut id_offsets) = (String::new(), Offsets::new());
        for area in &areas {
            id_text.push_str(area.id.as_deref().unwrap_or(""));
            id_offsets.push(id_text.len());
        }
        let id_of = |a: AreaId| &id_text[id_offsets.range(a.index())];
        let mut by_id: Vec<(u64, AreaId)> = (0..areas.len() as u32)
            .map(AreaId)
            .filter(|&a| !id_of(a).is_empty())
            .map(|a| (id_hash(id_of(a)), a))
            .collect();
        by_id.sort_by(|&(ha, a), &(hb, b)| ha.cmp(&hb).then_with(|| id_of(a).cmp(id_of(b))).then(a.cmp(&b)));
        let (id_hashes, by_id) = by_id.into_iter().unzip();
        let id_hashes: Vec<u64> = id_hashes;
        let by_id: Vec<AreaId> = by_id;
        Map {
            id: NEXT_MAP_ID.fetch_add(1, Ordering::Relaxed),
            epsilon,
            vertex_by_tag: TagIndex::build(&vertices, |v| v.tag),
            edge_by_tag: TagIndex::build(&edges, |e| e.tag),
            area_by_tag: TagIndex::build(&areas, |a| a.tag),
            area_tags: areas.iter().map(|a| a.tag).collect(),
            id_text: id_text.into(),
            id_offsets,
            id_hashes: id_hashes.into(),
            by_id: by_id.into(),
            vertices: vertices.into(),
            edges: edges.into(),
            sides: sides.into(),
            neighbor_offsets,
            neighbors: neighbors.into(),
            neighbor_borders: neighbor_borders.into(),
            border_offsets,
            border_edges: border_edges.into(),
            border_lengths: border_lengths.into(),
            rings,
            bounds: Cow::Owned(bounds),
            anchors: OnceLock::new(),
            spatial: OnceLock::new(),
            area_index: OnceLock::new(),
        }
    }
}

impl MapBuilder {
    //check everything build relies on, naming the first element that breaks it
    pub fn validate(&self) -> Result<(), MapError> {
        let invalid = |msg: String| Err(MapError::Invalid(msg));
        if !(MIN_EPSILON..=MAX_EPSILON).contains(&self.epsilon) {
            return invalid(format!(
                "minimum feature size {} rad, outside {MIN_EPSILON}..={MAX_EPSILON}",
                self.epsilon
            ));
        }
        if let Some(i) = self.vertices.iter().position(|v| !is_unit(v.pos)) {
            return invalid(format!("vertex {i} is not a unit vector"));
        }
        if self.edges.len() > MAX_EDGES {
            return invalid(format!("{} edges, past the {MAX_EDGES} a map holds", self.edges.len()));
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
        let mut traversed = vec![[NO_AREA; 2]; self.edges.len()]; //per edge and direction, the area running along it: one area per side of an edge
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
                for &(e, reversed) in cycle {
                    let side = &mut traversed[e.index()][reversed as usize];
                    if *side != NO_AREA && *side != a as u32 {
                        return invalid(format!("areas {} and {a} both run along edge {} in the same direction", *side, e.0));
                    }
                    *side = a as u32;
                }
            }
        }
        //an area bounded by nothing (dangling chains bound nothing) covers the whole sphere, leaving no room for another
        if self.areas.len() > 1 {
            let mut marks = CycleMarks::new(self.edges.len());
            let bounded_by_nothing = |area: &Area| {
                area.cycles.iter().all(|c| {
                    marks.mark(c);
                    marks.all_filament(c)
                })
            };
            if let Some(a) = self.areas.iter().position(bounded_by_nothing) {
                return invalid(format!("area {a} has no enclosing cycle, so it must be the only area"));
            }
        }
        fn unique(mut tags: Vec<u64>) -> bool {
            if tags.iter().enumerate().all(|(i, &t)| t == i as u64) {
                return true; //dense, as a .bruhl file's are
            }
            tags.sort_unstable();
            tags.windows(2).all(|w| w[0] != w[1])
        }
        for (kind, ok) in [
            ("vertex", unique(self.vertices.iter().map(|v| v.tag).collect())),
            ("edge", unique(self.edges.iter().map(|e| e.tag).collect())),
            ("area", unique(self.areas.iter().map(|a| a.tag).collect())),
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

//per edge, the areas on its (left, right), NO_AREA where none
fn edge_sides(edges: &[Edge], areas: &[Area]) -> Vec<[u32; 2]> {
    let mut sides = vec![[NO_AREA; 2]; edges.len()];
    for (a, area) in areas.iter().enumerate() {
        for &(e, reversed) in area.cycles.iter().flatten() {
            sides[e.index()][reversed as usize] = a as u32;
        }
    }
    sides
}

type Borders = (Vec<(AreaId, AreaId)>, Offsets, Vec<EdgeId>, Vec<f64>);

//a border separates two distinct areas; an edge with the same area on both sides is interior, not a border. borders come sorted by their area pair (lower id first), each with its edges ascending and its summed arc length in radians
fn borders(vertices: &[Vertex], edges: &[Edge], sides: &[[u32; 2]]) -> Borders {
    let mut by_pair: Vec<((AreaId, AreaId), EdgeId)> = sides
        .iter()
        .enumerate()
        .filter(|&(_, &[l, r])| l != NO_AREA && r != NO_AREA && l != r)
        .map(|(e, &[l, r])| (sorted_pair(AreaId(l), AreaId(r)), EdgeId(e as u32)))
        .collect();
    by_pair.sort_unstable();
    let (mut pairs, mut offsets, mut lengths) = (Vec::new(), Offsets::new(), Vec::new());
    let border_edges: Vec<EdgeId> = by_pair.iter().map(|&(_, e)| e).collect();
    for (i, &(pair, e)) in by_pair.iter().enumerate() {
        if pairs.last() != Some(&pair) {
            if i > 0 {
                offsets.push(i);
            }
            pairs.push(pair);
            lengths.push(0.0);
        }
        let edge = &edges[e.index()];
        *lengths.last_mut().unwrap() += spherical_distance(vertices[edge.v0.index()].pos, vertices[edge.v1.index()].pos);
    }
    if !by_pair.is_empty() {
        offsets.push(by_pair.len());
    }
    (pairs, offsets, border_edges, lengths)
}

//each area's neighbors, ascending, in one flat array, with the index of the border each shares with it
fn neighbor_table(border_pairs: &[(AreaId, AreaId)], area_count: usize) -> (Offsets, Vec<AreaId>, Vec<u32>) {
    let mut directed: Vec<(AreaId, AreaId, u32)> = border_pairs
        .iter()
        .enumerate()
        .flat_map(|(i, &(a, b))| [(a, b, i as u32), (b, a, i as u32)])
        .collect();
    directed.sort_unstable();
    let mut offsets = Offsets::new();
    let mut next = 0;
    for a in 0..area_count {
        while next < directed.len() && directed[next].0.index() == a {
            next += 1;
        }
        offsets.push(next);
    }
    (offsets, directed.iter().map(|d| d.1).collect(), directed.iter().map(|d| d.2).collect())
}

//an id's FNV-1a hash: fixed across runs and machines, unlike std's seeded hasher, so the table it orders could be built ahead of time
fn id_hash(id: &str) -> u64 {
    id.bytes()
        .fold(0xcbf2_9ce4_8422_2325, |h, b| (h ^ b as u64).wrapping_mul(0x0100_0000_01b3))
}

fn sorted_pair(a: AreaId, b: AreaId) -> (AreaId, AreaId) {
    if a <= b { (a, b) } else { (b, a) }
}

//the static map: topology plus everything derived from it once, with no GPU state. immutable and shared as Arc<Map>; an edit builds a new one. game logic can use it headless. every table is a flat array (runs of variable length through Offsets) and every lookup an index or a binary search, with nothing hashed
#[derive(Debug)]
pub struct Map {
    id: u64,
    epsilon: f64, //radians: the minimum feature size it was built with
    vertices: Table<Vertex>,
    edges: Table<Edge>,
    area_tags: Table<u64>, //per area
    vertex_by_tag: TagIndex,
    edge_by_tag: TagIndex,
    area_by_tag: TagIndex,
    id_text: Cow<'static, str>,   //every area's id, one after another
    id_offsets: Offsets,          //per area, its id's run of id_text: empty for none
    id_hashes: Table<u64>,        //parallel to by_id: its id's id_hash, so a lookup binary-searches integers and compares text only on a hash match
    by_id: Table<AreaId>,         //the areas with an id, sorted by (id_hash, id, area): an id's areas are one ascending run
    sides: Table<[u32; 2]>,       //per edge, the areas on its (left, right), NO_AREA where none
    neighbor_offsets: Offsets,    //per area, its run of neighbors
    neighbors: Table<AreaId>,     //ascending within each run
    neighbor_borders: Table<u32>, //parallel to neighbors: the border shared with that neighbor
    border_offsets: Offsets,      //per border, its run of border_edges
    border_edges: Table<EdgeId>,  //ascending within each run
    border_lengths: Table<f64>,   //per border, its summed arc length, radians
    rings: Rings,
    bounds: Table<AreaBounds>,
    anchors: OnceLock<Box<[OnceLock<AreaAnchor>]>>, //per area, computed on its first area_anchor query; the slots themselves on the first query of any
    spatial: OnceLock<SpatialIndex>,                //built on the first nearest_* query
    area_index: OnceLock<AreaIndex>,                //built on the first area_at query
}

impl Default for Map {
    fn default() -> Self {
        MapBuilder::default().build()
    }
}

//the run tables, written and read in one order
impl Map {
    fn put_tables<'a>(&'a self, w: &mut BlobWriter<'a>) {
        w.put(std::slice::from_ref(&self.epsilon));
        w.put(&self.vertices);
        w.put(&self.edges);
        w.put(&self.area_tags);
        for index in [&self.vertex_by_tag, &self.edge_by_tag, &self.area_by_tag] {
            w.put(&index.tags);
            w.put(&index.indices);
        }
        w.put_bytes(self.id_text.as_bytes());
        w.put(&self.id_offsets.0);
        w.put(&self.id_hashes);
        w.put(&self.by_id);
        w.put(&self.sides);
        w.put(&self.neighbor_offsets.0);
        w.put(&self.neighbors);
        w.put(&self.neighbor_borders);
        w.put(&self.border_offsets.0);
        w.put(&self.border_edges);
        w.put(&self.border_lengths);
        w.put(&self.rings.points);
        w.put(&self.rings.filament);
        w.put(&self.rings.edges);
        w.put(&self.rings.ring_offsets.0);
        w.put(&self.rings.area_offsets.0);
        w.put(&self.bounds);
    }

    //a map borrowing every table from a baked blob. besides the sizes checked here, a blob is trusted to hold what put_tables wrote: a damaged one can panic or answer wrongly, but not misbehave beyond that, as every table is plain data
    fn take_tables(r: &mut BlobReader) -> Result<Map, MapError> {
        let &[epsilon] = r.take::<f64>()? else {
            return Err(MapError::Parse("baked map: no minimum feature size".to_owned()));
        };
        let vertices: &[Vertex] = r.take()?;
        let edges: &[Edge] = r.take()?;
        let area_tags: &[u64] = r.take()?;
        let mut tag_index = || -> Result<TagIndex, MapError> {
            Ok(TagIndex {
                tags: Cow::Borrowed(r.take()?),
                indices: Cow::Borrowed(r.take()?),
            })
        };
        let (vertex_by_tag, edge_by_tag, area_by_tag) = (tag_index()?, tag_index()?, tag_index()?);
        let offsets = |r: &mut BlobReader| r.take().map(|o| Offsets(Cow::Borrowed(o)));
        let map = Map {
            id: NEXT_MAP_ID.fetch_add(1, Ordering::Relaxed),
            epsilon,
            vertices: Cow::Borrowed(vertices),
            edges: Cow::Borrowed(edges),
            area_tags: Cow::Borrowed(area_tags),
            vertex_by_tag,
            edge_by_tag,
            area_by_tag,
            id_text: Cow::Borrowed(r.take_str()?),
            id_offsets: offsets(r)?,
            id_hashes: Cow::Borrowed(r.take()?),
            by_id: Cow::Borrowed(r.take()?),
            sides: Cow::Borrowed(r.take()?),
            neighbor_offsets: offsets(r)?,
            neighbors: Cow::Borrowed(r.take()?),
            neighbor_borders: Cow::Borrowed(r.take()?),
            border_offsets: offsets(r)?,
            border_edges: Cow::Borrowed(r.take()?),
            border_lengths: Cow::Borrowed(r.take()?),
            rings: Rings {
                points: Cow::Borrowed(r.take()?),
                filament: Cow::Borrowed(r.take_checked()?),
                edges: Cow::Borrowed(r.take()?),
                ring_offsets: offsets(r)?,
                area_offsets: offsets(r)?,
            },
            bounds: Cow::Borrowed(r.take_checked()?),
            anchors: OnceLock::new(),
            spatial: OnceLock::new(),
            area_index: OnceLock::new(),
        };
        map.check_sizes()
            .map_err(|what| MapError::Parse(format!("baked map: {what} don't fit together")))?;
        Ok(map)
    }

    //whether the tables' lengths agree with each other, so every run a lookup slices is in range of its table
    fn check_sizes(&self) -> Result<(), &'static str> {
        let n = self.area_count();
        let runs = |o: &Offsets, count: usize, table: usize| o.0.len() == count + 1 && o.0[0] == 0 && o.0[count] as usize == table;
        let tags = |t: &TagIndex, count: usize| t.tags.len() == t.indices.len() && (t.tags.is_empty() || t.tags.len() == count);
        let rings = &self.rings;
        let ring_count = rings.ring_offsets.len();
        let checks = [
            (
                tags(&self.vertex_by_tag, self.vertices.len()) && tags(&self.edge_by_tag, self.edges.len()) && tags(&self.area_by_tag, n),
                "tag indexes",
            ),
            (
                runs(&self.id_offsets, n, self.id_text.len()) && self.id_hashes.len() == self.by_id.len() && self.by_id.len() <= n,
                "ids",
            ),
            (self.sides.len() == self.edges.len(), "edge sides"),
            (
                runs(&self.neighbor_offsets, n, self.neighbors.len()) && self.neighbor_borders.len() == self.neighbors.len(),
                "neighbors",
            ),
            (runs(&self.border_offsets, self.border_lengths.len(), self.border_edges.len()), "borders"),
            (runs(&rings.area_offsets, n, ring_count) && !rings.ring_offsets.0.is_empty(), "rings"),
            (
                runs(&rings.ring_offsets, ring_count, rings.points.len())
                    && rings.filament.len() == rings.points.len()
                    && rings.edges.len() == rings.points.len(),
                "ring points",
            ),
            (self.bounds.len() == n, "bounds"),
        ];
        match checks.iter().find(|(ok, _)| !ok) {
            Some((_, what)) => Err(what),
            None => Ok(()),
        }
    }
}

impl Map {
    //process-unique; a renderer keys what it baked from this map on it
    pub fn id(&self) -> u64 {
        self.id
    }

    //radians: the map's minimum feature size (MapBuilder::epsilon), which editing, picking and drawing it derive their tolerances from
    pub fn epsilon(&self) -> f64 {
        self.epsilon
    }

    pub fn vertices(&self) -> &[Vertex] {
        &self.vertices
    }

    pub fn edges(&self) -> &[Edge] {
        &self.edges
    }

    pub fn area_count(&self) -> usize {
        self.area_tags.len()
    }

    //an area's cycles, each an oriented loop of (edge, reversed) with the interior on the left, as Area::cycles. whole-filament cycles are dropped at build, so a stored cycle always encloses area
    pub fn area_cycles(&self, a: AreaId) -> impl ExactSizeIterator<Item = impl ExactSizeIterator<Item = (EdgeId, bool)> + Clone> {
        let directed = |ring| self.rings.ring_edges(ring).iter().map(|d| (d.edge(), d.reversed()));
        self.rings.of_area(a.index()).map(directed)
    }

    pub fn vertex_tag(&self, id: VertexId) -> u64 {
        self.vertices[id.index()].tag
    }

    pub fn edge_tag(&self, id: EdgeId) -> u64 {
        self.edges[id.index()].tag
    }

    pub fn area_tag(&self, id: AreaId) -> u64 {
        self.area_tags[id.index()]
    }

    pub fn vertex_by_tag(&self, tag: u64) -> Option<VertexId> {
        self.vertex_by_tag.get(tag, self.vertices.len()).map(VertexId)
    }

    pub fn edge_by_tag(&self, tag: u64) -> Option<EdgeId> {
        self.edge_by_tag.get(tag, self.edges.len()).map(EdgeId)
    }

    pub fn area_by_tag(&self, tag: u64) -> Option<AreaId> {
        self.area_by_tag.get(tag, self.area_count()).map(AreaId)
    }

    pub fn area_id(&self, a: AreaId) -> Option<&str> {
        Some(&self.id_text[self.id_offsets.range(a.index())]).filter(|id| !id.is_empty())
    }

    //the areas with this id, ascending: the pieces of what it names. empty when no area has it
    pub fn areas_by_id(&self, id: &str) -> &[AreaId] {
        let hash = id_hash(id);
        let start = self.id_hashes.partition_point(|&h| h < hash);
        let id_of = |a: AreaId| &self.id_text[self.id_offsets.range(a.index())];
        //within the run of this hash (one id but for a collision), skip the ids sorting before this one and take this one's areas
        let run = self.id_hashes[start..].iter().take_while(|&&h| h == hash).count();
        let ids = &self.by_id[start..start + run];
        let first = ids.partition_point(|&a| id_of(a) < id);
        let len = ids[first..].iter().take_while(|&&a| id_of(a) == id).count();
        &ids[first..first + len]
    }

    pub fn edge_sides(&self, id: EdgeId) -> EdgeSides {
        let side = |a: u32| (a != NO_AREA).then_some(AreaId(a));
        let [left, right] = self.sides[id.index()];
        EdgeSides {
            left: side(left),
            right: side(right),
        }
    }

    //the areas sharing a border with a, ascending
    pub fn neighbors(&self, a: AreaId) -> &[AreaId] {
        &self.neighbors[self.neighbor_offsets.range(a.index())]
    }

    //the border a and b share, if they are adjacent: b's place among a's neighbors names it
    fn border(&self, a: AreaId, b: AreaId) -> Option<usize> {
        if a.index() >= self.area_count() {
            return None;
        }
        let run = self.neighbor_offsets.range(a.index());
        let i = self.neighbors[run.clone()].binary_search(&b).ok()?;
        Some(self.neighbor_borders[run.start + i] as usize)
    }

    //the shared border between two areas, ascending; empty if they are not adjacent. order-independent
    pub fn border_edges(&self, a: AreaId, b: AreaId) -> &[EdgeId] {
        self.border(a, b).map_or(&[], |i| &self.border_edges[self.border_offsets.range(i)])
    }

    //total arc length (radians) of the shared border between two areas; 0.0 if not adjacent. order-independent
    pub fn border_length(&self, a: AreaId, b: AreaId) -> f64 {
        self.border(a, b).map_or(0.0, |i| self.border_lengths[i])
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
}
