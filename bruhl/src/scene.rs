use crate::{
    render::{
        arcs::{ArcVertex, push_arc},
        flat::{ProjectionParams, View},
        vertices::{VertexInstance, push_instances},
    },
    sphere::primitives::{
        arc_is_well_defined, arc_lat_extremes, is_unit, nearest_point_on_arc, point_in_spherical_polygon_eps, slerp, spherical_distance,
    },
};
use glam::DVec3;
use kiddo::{KdTree, SquaredEuclidean};
use std::{
    collections::{HashMap, HashSet},
    f64::consts::{PI, TAU},
};

const PLACEHOLDER_COLOR: [f32; 4] = [0.0, 0.0, 0.0, 0.0]; //placeholder written into tessellated geometry; each MapView overwrites it before upload, so it never reaches the GPU
const EDGE_QUERY_MARGIN_RAD: f64 = 0.2; //edge candidate search radius beyond the snap radius
const EDGE_SAMPLE_SPACING_RAD: f64 = 1.5 * EDGE_QUERY_MARGIN_RAD; //max arc length between an edge's index samples; under twice the margin, so every point on the arc is within the margin of a sample, with slack for rounding

//instance flags consumed by faces.wgsl; must match the GLOBE_FULL/FLAT_FULL constants there
const GLOBE_FULL: u32 = 1; //cap too large (or whole-sphere face): use the full silhouette disk on the globe
const FLAT_FULL: u32 = 2; //face wraps the antimeridian / a pole (or is whole-sphere): use the full map quad on the flat view
const CAP_FULL_RADIUS: f64 = 1.4; //cap angular radius beyond which the globe proxy falls back to the full silhouette disk

pub(crate) type ColorSpan = (u64, usize, usize); //(feature tag, start, len) into a tessellated vertex/instance list, so a MapView can recolour one feature's range without re-tessellating

//per-face render metadata baked from the topology, view-independent. the faces pass turns the non-transparent ones into instances. cycle_start/count index Scene::bake_faces's flat cycles list
#[derive(Clone, Copy, Debug)]
pub(crate) struct FaceMeta {
    pub tag: u64,
    pub cap_center: [f32; 3], //unit cap centre (globe proxy)
    pub cap_radius: f32,      //cap angular radius, radians
    pub bbox: [f32; 4],       //lon_min, lon_max, lat_min, lat_max (flat proxy)
    pub cycle_start: u32,
    pub cycle_count: u32,
    pub flags: u32,
}

#[derive(Clone, Copy, Debug)]
pub struct Point {
    pub pos: DVec3,
    pub radius: f32,
    pub tag: u64,
}

//a shared boundary edge of the baked static topology: endpoints are indices into Scene::vertices, tag is the embedder's edge id
#[derive(Clone, Copy, Debug)]
pub struct TopoEdge {
    pub v0: u32,
    pub v1: u32,
    pub tag: u64,
}

//a labeled region. each cycle is an oriented loop of (edge index, reversed) into Scene::topo_edges; reversed flips the edge's v0->v1 sense so the region's interior is on the left. cycles are unordered (no outer/hole split): a point is inside iff inside every cycle. tag is the embedder's polyarea id
#[derive(Clone, Debug)]
pub struct PolyArea {
    pub cycles: Vec<Vec<(u32, bool)>>,
    pub tag: u64,
}

#[derive(Clone, Default, Debug)]
struct BorderInfo {
    edge_tags: Vec<u64>,
    length: f64, //summed arc length, radians
}

//tables derived once from the topology on set_topology and queried thereafter: the shared border (by sorted polyarea-tag pair) and its length
#[derive(Clone, Default, Debug)]
struct Adjacency {
    border: HashMap<(u64, u64), BorderInfo>,
}

impl Adjacency {
    fn build(vertices: &[DVec3], edges: &[TopoEdge], polyareas: &[PolyArea]) -> Self {
        //which polyareas each edge bounds (a valid edge bounds exactly two; a filament bounds the same one twice)
        let mut incident: Vec<[Option<u64>; 2]> = vec![[None; 2]; edges.len()];
        for pa in polyareas {
            for cycle in &pa.cycles {
                for &(e, _reversed) in cycle {
                    let slot = &mut incident[e as usize];
                    if slot[0].is_none() {
                        slot[0] = Some(pa.tag);
                    } else if slot[1].is_none() {
                        slot[1] = Some(pa.tag);
                    } //a third incidence would be malformed topology; ignore it
                }
            }
        }
        let mut border: HashMap<(u64, u64), BorderInfo> = HashMap::new();
        for (i, inc) in incident.iter().enumerate() {
            //a border separates two distinct polyareas; a filament edge (same polyarea both sides) is interior, not a border
            if let [Some(a), Some(b)] = *inc
                && a != b
            {
                let e = &edges[i];
                let len = spherical_distance(vertices[e.v0 as usize], vertices[e.v1 as usize]);
                let bi = border.entry(if a <= b { (a, b) } else { (b, a) }).or_default();
                bi.edge_tags.push(e.tag);
                bi.length += len;
            }
        }
        Self { border }
    }
}

#[derive(Clone, Default, Debug)]
pub struct Scene {
    points: Vec<Point>,
    vertices: Vec<DVec3>,
    topo_edges: Vec<TopoEdge>,
    polyareas: Vec<PolyArea>,
    adjacency: Adjacency,
    revision: u64,
}

impl Scene {
    pub fn new() -> Self {
        Self::default()
    }

    //whole-replace: re-tessellation is whole-buffer, so there is no per-feature dirty tracking to maintain. each set bumps the revision each MapView watches
    pub fn set_points(&mut self, points: Vec<Point>) {
        debug_assert!(points.iter().all(|p| is_unit(p.pos)), "Scene::set_points: a point is not a unit vector");
        self.points = points;
        self.revision += 1;
    }

    //replace the baked static topology and rebuild its adjacency tables. whole-replace like the other setters (edits only), bumping the revision each MapView watches
    pub fn set_topology(&mut self, vertices: Vec<DVec3>, edges: Vec<TopoEdge>, mut polyareas: Vec<PolyArea>) {
        debug_assert!(
            vertices.iter().copied().all(is_unit),
            "Scene::set_topology: a vertex is not a unit vector"
        );
        debug_assert!(
            edges
                .iter()
                .all(|e| arc_is_well_defined(vertices[e.v0 as usize], vertices[e.v1 as usize])),
            "Scene::set_topology: an edge has coincident or antipodal endpoints"
        );
        //drop whole-filament cycles (dangling chains that enclose no area). their edges still render via topo_edges
        for pa in &mut polyareas {
            pa.cycles.retain(|c| !Self::cycle_is_filament(c));
        }
        self.adjacency = Adjacency::build(&vertices, &edges, &polyareas);
        self.vertices = vertices;
        self.topo_edges = edges;
        self.polyareas = polyareas;
        self.revision += 1;
    }

    //the shared border between two polyareas (by their embedder tags), as embedder edge tags; empty if they are not adjacent. order-independent
    pub fn border_edges(&self, a: u64, b: u64) -> &[u64] {
        self.adjacency
            .border
            .get(&if a <= b { (a, b) } else { (b, a) })
            .map_or(&[], |bi| &bi.edge_tags)
    }

    //total arc length (radians) of the shared border between two polyareas; 0.0 if not adjacent. order-independent
    pub fn border_length(&self, a: u64, b: u64) -> f64 {
        self.adjacency
            .border
            .get(&if a <= b { (a, b) } else { (b, a) })
            .map_or(0.0, |bi| bi.length)
    }

    pub fn revision(&self) -> u64 {
        self.revision
    }

    pub fn points(&self) -> &[Point] {
        &self.points
    }

    pub fn vertices(&self) -> &[DVec3] {
        &self.vertices
    }

    pub fn topo_edges(&self) -> &[TopoEdge] {
        &self.topo_edges
    }

    pub fn polyareas(&self) -> &[PolyArea] {
        &self.polyareas
    }

    //densify every baked topology border into the GPU line-list (unit vectors on the globe, map-plane positions split at the antimeridian on the flat view). vertices carry a placeholder colour, bruhl fills it from its defaults + per-tag overrides in a separate pass, so a recolour never re-tessellates. the returned spans map each edge tag to its (start, len) range into the vertex list. called by MapView only when the scene/view/params changed
    pub(crate) fn tessellate_arcs(&self, view: View, params: ProjectionParams) -> (Vec<ArcVertex>, Vec<ColorSpan>) {
        let mut out = Vec::new();
        let mut spans = Vec::with_capacity(self.topo_edges.len());
        for te in &self.topo_edges {
            let start = out.len();
            push_arc(
                &mut out,
                self.vertices[te.v0 as usize],
                self.vertices[te.v1 as usize],
                PLACEHOLDER_COLOR,
                view,
                params,
            );
            spans.push((te.tag, start, out.len() - start));
        }
        (out, spans)
    }

    //return the directed vertex ring of one polyarea cycle: the start vertex of each oriented edge, in order
    fn cycle_ring(&self, cycle: &[(u32, bool)]) -> Vec<DVec3> {
        cycle
            .iter()
            .map(|&(e, reversed)| {
                let te = &self.topo_edges[e as usize];
                self.vertices[(if reversed { te.v1 } else { te.v0 }) as usize]
            })
            .collect()
    }

    //return true if the cycle retraces itself (a dangling filament): every oriented edge has its reverse also present, so it encloses no area
    fn cycle_is_filament(cycle: &[(u32, bool)]) -> bool {
        cycle.iter().all(|&(e, r)| cycle.contains(&(e, !r)))
    }

    //bake every polyarea's fill geometry for the faces pass: the concatenated boundary ring vertices (xyz + filament flag), the (start, count) per cycle into them, and one FaceMeta per polyarea (proxy bounds + cycle range). view-independent: membership runs on unit-sphere points in both views, so this is keyed only on the scene revision. each MapView resolves each face's colour and skips the transparent ones before drawing
    //each vertex's .w marks whether the directed edge leaving it is a filament edge (its reverse is also in the cycle: a spur woven into a real ring, or the bridge joining a hole to its outer ring). pip excludes those from its exterior-reference search; precomputing the flag here once per geometry change spares the shader an O(count) reverse-scan per edge per fragment, every frame
    //offset is the embedder's probe nudge off a boundary edge (epsilon/4), used for the antipode containment test that flags an outer face
    pub(crate) fn bake_faces(&self, offset: f64) -> (Vec<[f32; 4]>, Vec<[u32; 2]>, Vec<FaceMeta>) {
        let mut points: Vec<[f32; 4]> = Vec::new();
        let mut cycles: Vec<[u32; 2]> = Vec::new();
        let mut meta: Vec<FaceMeta> = Vec::with_capacity(self.polyareas.len());
        for pa in &self.polyareas {
            let cycle_start = cycles.len() as u32;
            let mut rings: Vec<Vec<DVec3>> = Vec::new();
            for cycle in &pa.cycles {
                let start = points.len() as u32;
                let edge_set: HashSet<(u32, bool)> = cycle.iter().copied().collect();
                let ring = self.cycle_ring(cycle);
                for (i, p) in ring.iter().enumerate() {
                    let (e, reversed) = cycle[i];
                    let filament = edge_set.contains(&(e, !reversed));
                    points.push([p.x as f32, p.y as f32, p.z as f32, if filament { 1.0 } else { 0.0 }]);
                }
                cycles.push([start, ring.len() as u32]);
                rings.push(ring);
            }
            let cycle_count = cycles.len() as u32 - cycle_start;
            let (cap_center, cap_radius, bbox, mut flags) = face_bounds(&rings);
            if pa.cycles.is_empty() {
                flags |= GLOBE_FULL | FLAT_FULL; //whole-sphere polyarea: always inside, fill everywhere
            } else {
                //a face whose interior is the "outer" side is not contained by the cap/bbox of its boundary vertices. detect it by testing the point farthest from the cap centre: if the face reaches its own antipode, no sub-hemisphere proxy bounds it, so fall back to the full-screen proxies
                let antipode = -cap_center;
                let outer = rings.iter().all(|ring| point_in_spherical_polygon_eps(antipode, ring, offset));
                if outer {
                    flags |= GLOBE_FULL | FLAT_FULL;
                }
            }
            meta.push(FaceMeta {
                tag: pa.tag,
                cap_center: cap_center.as_vec3().to_array(),
                cap_radius: cap_radius as f32,
                bbox: bbox.map(|v| v as f32),
                cycle_start,
                cycle_count,
                flags,
            });
        }
        (points, cycles, meta)
    }

    //return the tag of the polyarea containing p, or None if p lies on a boundary. a point is inside iff inside every cycle (all stored cycles enclose area; filaments are dropped at set_topology). offset is the embedder's probe nudge off a boundary edge
    pub fn polyarea_at(&self, p: DVec3, offset: f64) -> Option<u64> {
        debug_assert!(is_unit(p), "Scene::polyarea_at: {p:?} is not a unit vector");
        if self.topo_edges.is_empty() {
            //an edgeless map is one whole-sphere polyarea
            return self.polyareas.first().map(|pa| pa.tag);
        }
        self.polyareas
            .iter()
            .find(|pa| !pa.cycles.is_empty() && pa.cycles.iter().all(|c| point_in_spherical_polygon_eps(p, &self.cycle_ring(c), offset)))
            .map(|pa| pa.tag)
    }

    //return one sprite instance per point (per wrap offset in the flat view), with a placeholder colour bruhl fills per-tag. the returned spans map each point tag to its (start, len) range into the instance list
    pub(crate) fn tessellate_points(&self, view: View, params: ProjectionParams) -> (Vec<VertexInstance>, Vec<ColorSpan>) {
        let mut out = Vec::new();
        let mut spans = Vec::with_capacity(self.points.len());
        for p in &self.points {
            let start = out.len();
            push_instances(&mut out, p.pos, PLACEHOLDER_COLOR, p.radius, view, params);
            spans.push((p.tag, start, out.len() - start));
        }
        (out, spans)
    }
}

//euclidean chord length squared between two unit vectors separated by angle radians; monotonic with angular distance, so kiddo's squared-euclidean queries correspond to spherical ones
fn chord_sq_for_angle(angle: f64) -> f64 {
    2.0 - 2.0 * angle.cos()
}

//derive a face's render proxy bounds (f64; bake_faces narrows them for the GPU) from its boundary cycles: the globe cap and the flat lon/lat bbox, plus flags for the cases the bounds can't capture, where the shader falls back to a full-screen proxy. coordinate convention matches lat_lon_to_unit. rings is one vertex ring per boundary cycle (consecutive vertices, wrapping, are great-circle arc edges)
fn face_bounds(rings: &[Vec<DVec3>]) -> (DVec3, f64, [f64; 4], u32) {
    let verts: Vec<DVec3> = rings.iter().flatten().copied().collect();
    if verts.is_empty() {
        return (DVec3::Z, 0.0, [0.0; 4], GLOBE_FULL | FLAT_FULL);
    }
    let mut flags = 0u32;
    //globe cap: centroid direction, radius = furthest boundary vertex
    let sum: DVec3 = verts.iter().copied().sum();
    let center = if sum.length() > 1e-9 {
        sum.normalize()
    } else {
        flags |= GLOBE_FULL;
        DVec3::Z
    };
    let cap_radius = verts.iter().map(|d| center.dot(*d).clamp(-1.0, 1.0).acos()).fold(0.0_f64, f64::max);
    if cap_radius > CAP_FULL_RADIUS {
        flags |= GLOBE_FULL;
    }
    //flat lat range: each boundary edge is a great-circle arc that bows toward the nearer pole, so the extreme latitude can lie between two vertices, not at them. take it over every arc, or the flat fill quad falls short of the curved boundary
    let (mut lat_min, mut lat_max) = (f64::INFINITY, f64::NEG_INFINITY);
    for ring in rings {
        let m = ring.len();
        for i in 0..m {
            let (lo, hi) = arc_lat_extremes(ring[i], ring[(i + 1) % m]);
            lat_min = lat_min.min(lo);
            lat_max = lat_max.max(hi);
        }
    }
    //flat lon range: the minimal covering arc is the complement of the largest gap between sorted longitudes
    let mut lons: Vec<f64> = verts.iter().map(|d| (-d.z).atan2(d.x)).collect();
    lons.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = lons.len();
    let mut gap = TAU - (lons[n - 1] - lons[0]); //wrap gap across the antimeridian
    let mut gap_at = n - 1;
    for i in 0..n - 1 {
        let g = lons[i + 1] - lons[i];
        if g > gap {
            gap = g;
            gap_at = i;
        }
    }
    let (lon_min, lon_max) = if gap_at == n - 1 {
        (lons[0], lons[n - 1]) //covering arc is contiguous, no wrap
    } else {
        (lons[gap_at + 1], lons[gap_at] + TAU) //covering arc wraps through the antimeridian
    };
    if lon_max - lon_min > PI {
        flags |= FLAT_FULL; //spans over half the globe in longitude (antimeridian/pole face): fill the whole map width/height
    }
    (center, cap_radius, [lon_min, lon_max, lat_min, lat_max], flags)
}

//k-d trees over a Scene's pickable features, keyed on the embedder's feature tags. rebuilt from a Scene whenever its revision changes (the embedder owns the rebuild). vertex picking runs over the Scene's points (which carry vertex tags); edge picking over the baked topology edges
//euclidean distance on unit vectors is monotonic with angular distance, so nearest-neighbour and radius queries correspond to the spherical ones (same construction as the former app-side sphere::index)
#[derive(Clone, Debug, Default)]
pub struct SceneIndex {
    vertices: KdTree<f64, 3>,
    vertex_pos: HashMap<u64, DVec3>, //tag -> position, so removals/refinement need no rescan
    edges: KdTree<f64, 3>,
    edge_geom: HashMap<u64, (DVec3, DVec3)>, //tag -> endpoints, for exact arc refinement
}

impl SceneIndex {
    //build the indices over a scene's points (vertex tags) and baked topology edges (edge tags)
    pub fn build(scene: &Scene) -> Self {
        let mut vertices = KdTree::new();
        let mut vertex_pos = HashMap::new();
        for p in &scene.points {
            vertices.add(&[p.pos.x, p.pos.y, p.pos.z], p.tag);
            vertex_pos.insert(p.tag, p.pos);
        }
        let mut edges = KdTree::new();
        let mut edge_geom = HashMap::new();
        for te in &scene.topo_edges {
            let a = scene.vertices[te.v0 as usize];
            let b = scene.vertices[te.v1 as usize];
            //one sample at the centre of each of n equal sub-arcs, so a query within snap_radius of any point on the arc is within snap_radius + EDGE_QUERY_MARGIN_RAD of a sample
            let n = (spherical_distance(a, b) / EDGE_SAMPLE_SPACING_RAD).ceil().max(1.0) as usize;
            for i in 0..n {
                let s = slerp(a, b, (i as f64 + 0.5) / n as f64);
                edges.add(&[s.x, s.y, s.z], te.tag);
            }
            edge_geom.insert(te.tag, (a, b));
        }
        Self {
            vertices,
            vertex_pos,
            edges,
            edge_geom,
        }
    }

    //return nearest indexed vertex within snap_radius of p, as (tag, angular distance)
    pub fn nearest_vertex(&self, p: DVec3, snap_radius: f64) -> Option<(u64, f64)> {
        debug_assert!(is_unit(p), "SceneIndex::nearest_vertex: {p:?} is not a unit vector");
        if self.vertices.size() == 0 {
            return None;
        }
        let nn = self.vertices.nearest_one::<SquaredEuclidean>(&[p.x, p.y, p.z]);
        let dist = spherical_distance(p, self.vertex_pos[&nn.item]);
        (dist <= snap_radius).then_some((nn.item, dist))
    }

    //return nearest indexed edge within snap_radius of p, as (tag, exact nearest point on its arc). narrows to candidates by a radius query, then refines each against the true arc
    pub fn nearest_edge(&self, p: DVec3, snap_radius: f64) -> Option<(u64, DVec3)> {
        debug_assert!(is_unit(p), "SceneIndex::nearest_edge: {p:?} is not a unit vector");
        if self.edges.size() == 0 {
            return None;
        }
        let chord_sq = chord_sq_for_angle((snap_radius + EDGE_QUERY_MARGIN_RAD).min(std::f64::consts::PI));
        let mut seen: HashSet<u64> = HashSet::new();
        let mut best: Option<(u64, DVec3, f64)> = None;
        for nn in self.edges.within::<SquaredEuclidean>(&[p.x, p.y, p.z], chord_sq) {
            if !seen.insert(nn.item) {
                continue; //several samples may point at the same edge
            }
            let (a, b) = self.edge_geom[&nn.item];
            let np = nearest_point_on_arc(p, a, b);
            let d = spherical_distance(p, np);
            if d <= snap_radius && best.is_none_or(|(_, _, bd)| d < bd) {
                best = Some((nn.item, np, d));
            }
        }
        best.map(|(tag, np, _)| (tag, np))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Projection, sphere::primitives::lat_lon_to_unit};

    const VERTEX_RADIUS: f32 = 5.0;

    #[test]
    fn set_points_bumps_the_revision() {
        let mut s = Scene::new();
        assert_eq!(s.revision(), 0);
        s.set_points(vec![Point {
            pos: lat_lon_to_unit(0.0, 0.0),
            radius: VERTEX_RADIUS,
            tag: 0,
        }]);
        assert_eq!(s.revision(), 1);
    }

    #[test]
    fn points_tessellate_to_one_instance_each_on_the_globe() {
        let mut s = Scene::new();
        let a = lat_lon_to_unit(0.0, 0.0);
        s.set_points(vec![
            Point {
                pos: a,
                radius: VERTEX_RADIUS,
                tag: 0,
            },
            Point {
                pos: lat_lon_to_unit(0.1, 0.1),
                radius: VERTEX_RADIUS,
                tag: 1,
            },
        ]);
        //the spans map each point tag to its single instance
        let (instances, spans) = s.tessellate_points(View::Globe, ProjectionParams::default());
        assert_eq!(instances.len(), 2);
        assert!(instances.iter().all(|i| i.radius == VERTEX_RADIUS));
        assert_eq!(spans, vec![(0, 0, 1), (1, 1, 1)]);
        assert!(
            instances
                .iter()
                .any(|i| (DVec3::new(i.center[0] as f64, i.center[1] as f64, i.center[2] as f64) - a).length() < 1e-4)
        );
    }

    //two triangles abc and acd sharing edge a-c (edge index 0). build the topology by hand and check the shared border resolves
    #[test]
    fn topology_border_queries_resolve_the_shared_edge() {
        let a = lat_lon_to_unit(0.0, 0.0);
        let b = lat_lon_to_unit(0.2, 0.0);
        let c = lat_lon_to_unit(0.0, 0.2);
        let d = lat_lon_to_unit(-0.2, 0.0);
        let vertices = vec![a, b, c, d]; //indices 0..4
        //edges, tagged 100.. : the shared edge a-c is index 0
        let edges = vec![
            TopoEdge { v0: 0, v1: 2, tag: 100 }, //a-c, the shared border
            TopoEdge { v0: 0, v1: 1, tag: 101 }, //a-b
            TopoEdge { v0: 1, v1: 2, tag: 102 }, //b-c
            TopoEdge { v0: 0, v1: 3, tag: 103 }, //a-d
            TopoEdge { v0: 3, v1: 2, tag: 104 }, //d-c
        ];
        //polyarea 1 (tag 1): triangle a-b-c, walking a->b->c->a, so the shared edge a-c is traversed c->a (reversed)
        let p1 = PolyArea {
            cycles: vec![vec![(1, false), (2, false), (0, true)]],
            tag: 1,
        };
        //polyarea 2 (tag 2): triangle a-c-d, walking a->c->d->a, so the shared edge a-c is traversed a->c (forward)
        let p2 = PolyArea {
            cycles: vec![vec![(0, false), (4, false), (3, true)]],
            tag: 2,
        };
        let mut s = Scene::new();
        let rev = s.revision();
        s.set_topology(vertices, edges, vec![p1, p2]);
        assert_eq!(s.revision(), rev + 1, "set_topology bumps the revision");

        assert_eq!(s.border_edges(1, 2), &[100], "the shared border is edge tag 100");
        assert_eq!(s.border_edges(2, 1), &[100], "border query is order-independent");
        assert!((s.border_length(1, 2) - spherical_distance(a, c)).abs() < 1e-12);
        //the other edges are interior to a single polyarea, never shared
        assert!(s.border_edges(1, 999).is_empty(), "non-adjacent pair yields no border");
        assert_eq!(s.border_length(1, 999), 0.0);
    }

    //a filament edge (a spur traversed both directions within one polyarea) is interior, not a border
    #[test]
    fn topology_filament_edge_is_not_a_border() {
        let a = lat_lon_to_unit(0.0, 0.0);
        let b = lat_lon_to_unit(0.1, 0.0);
        let vertices = vec![a, b];
        let edges = vec![TopoEdge { v0: 0, v1: 1, tag: 100 }];
        //one polyarea whose only cycle runs out along the spur and back: edge 0 forward then reversed
        let p = PolyArea {
            cycles: vec![vec![(0, false), (0, true)]],
            tag: 1,
        };
        let mut s = Scene::new();
        s.set_topology(vertices, edges, vec![p]);
        assert!(s.border_edges(1, 1).is_empty(), "a polyarea has no border with itself");
    }

    //set_topology drops a whole-filament cycle (a dangling chain that is its own boundary component) but keeps a real area cycle and an embedded-spur cycle (a spur woven into a real ring is one non-filament cycle)
    #[test]
    fn set_topology_strips_whole_filament_cycles_but_keeps_embedded_spurs() {
        let a = lat_lon_to_unit(0.1, -0.1);
        let b = lat_lon_to_unit(0.1, 0.1);
        let c = lat_lon_to_unit(-0.1, 0.0);
        let tip = lat_lon_to_unit(0.0, 0.5); //spur tip, well outside the triangle
        let vertices = vec![a, b, c, tip];
        let edges = vec![
            TopoEdge { v0: 0, v1: 1, tag: 300 }, //a-b
            TopoEdge { v0: 1, v1: 2, tag: 301 }, //b-c
            TopoEdge { v0: 2, v1: 0, tag: 302 }, //c-a
            TopoEdge { v0: 0, v1: 3, tag: 303 }, //a-tip, the spur
        ];
        //one polyarea with two cycles: a real ring with the spur woven in (a->tip->a->b->c->a), and a separate pure-filament cycle on the spur alone
        let pa = PolyArea {
            cycles: vec![
                vec![(3, false), (3, true), (0, false), (1, false), (2, false)], //embedded spur: a->tip->a->b->c->a, not a filament overall
                vec![(3, false), (3, true)],                                     //whole filament: the spur out and back
            ],
            tag: 1,
        };
        let mut s = Scene::new();
        s.set_topology(vertices, edges, vec![pa]);
        let stored = &s.polyareas()[0];
        assert_eq!(stored.cycles.len(), 1, "the pure-filament cycle is dropped, the spurred ring is kept");
        assert_eq!(stored.cycles[0].len(), 5, "the kept cycle is the embedded-spur ring, untouched");
    }

    #[test]
    fn flat_points_sit_in_the_map_plane() {
        let mut s = Scene::new();
        s.set_points(vec![Point {
            pos: lat_lon_to_unit(0.3, -1.2),
            radius: VERTEX_RADIUS,
            tag: 0,
        }]);
        let (instances, _spans) = s.tessellate_points(View::Flat(Projection::Equirectangular), ProjectionParams::default());
        assert_eq!(instances.len(), 1, "a single copy; the shader wraps it to the camera");
        let c = instances[0].center;
        assert!((c[0] - -1.2).abs() < 1e-5 && (c[1] - 0.3).abs() < 1e-6 && c[2] == 0.0);
    }

    //helper: a square (a=NW, b=NE, c=SE, d=SW) split by diagonal a-c into triangle abc (tag 1) and acd (tag 2). cycles are oriented interior-on-left (CCW seen from outside), so a point is inside a triangle iff inside its cycle
    fn two_triangles() -> (Scene, DVec3, DVec3, DVec3, DVec3) {
        let a = lat_lon_to_unit(0.1, -0.1); //NW
        let b = lat_lon_to_unit(0.1, 0.1); //NE
        let c = lat_lon_to_unit(-0.1, 0.1); //SE
        let d = lat_lon_to_unit(-0.1, -0.1); //SW
        let edges = vec![
            TopoEdge { v0: 0, v1: 2, tag: 100 }, //a-c, the shared diagonal border
            TopoEdge { v0: 0, v1: 1, tag: 101 }, //a-b
            TopoEdge { v0: 1, v1: 2, tag: 102 }, //b-c
            TopoEdge { v0: 0, v1: 3, tag: 103 }, //a-d
            TopoEdge { v0: 3, v1: 2, tag: 104 }, //d-c
        ];
        let p1 = PolyArea {
            cycles: vec![vec![(0, false), (2, true), (1, true)]], //a->c->b->a, interior (triangle abc) on the left
            tag: 1,
        };
        let p2 = PolyArea {
            cycles: vec![vec![(3, false), (4, false), (0, true)]], //a->d->c->a, interior (triangle acd) on the left
            tag: 2,
        };
        let mut s = Scene::new();
        s.set_topology(vec![a, b, c, d], edges, vec![p1, p2]);
        (s, a, b, c, d)
    }

    #[test]
    fn bake_faces_expands_each_polyarea_into_one_ring() {
        let (s, a, b, c, _) = two_triangles();
        let (points, cycles, meta) = s.bake_faces(1e-4);
        assert_eq!(meta.len(), 2, "two polyareas, two instances");
        let m1 = meta.iter().find(|m| m.tag == 1).expect("polyarea 1 baked");
        assert_eq!(m1.cycle_count, 1, "triangle abc has one boundary cycle");
        let rng = cycles[m1.cycle_start as usize];
        assert_eq!(rng, [0, 3], "one cycle of three vertices starting at index 0");
        //the ring walks a->c->b (start vertex of each oriented edge a-c, c-b, b-a)
        let got: Vec<DVec3> = points[rng[0] as usize..(rng[0] + rng[1]) as usize]
            .iter()
            .map(|p| DVec3::new(p[0] as f64, p[1] as f64, p[2] as f64))
            .collect();
        for (g, want) in got.iter().zip([a, c, b]) {
            assert!((*g - want).length() < 1e-6, "ring vertex {g:?} != {want:?}");
        }
        //the two triangles bake into disjoint cycle ranges
        let m2 = meta.iter().find(|m| m.tag == 2).expect("polyarea 2 baked");
        assert_ne!(m1.cycle_start, m2.cycle_start, "the two faces own distinct cycle ranges");
        //the cap centre points outward toward the faces' shared region near (lat 0, lon 0) ~ +X
        assert!(DVec3::new(m1.cap_center[0] as f64, m1.cap_center[1] as f64, m1.cap_center[2] as f64).dot(DVec3::X) > 0.9);
        assert_eq!(m1.flags, 0, "a small face needs neither full-disk nor full-map fallback");
    }

    //the flat proxy bbox must enclose the curved boundary, not just the corner vertices: a northern lat/lon quad's top edge bows poleward, so the baked lat_max must exceed the corner latitude or the flat fill stops at the chord
    #[test]
    fn bake_faces_bbox_latitude_covers_the_arc_bulge() {
        let (lat0, lat1) = (25.0_f64.to_radians(), 55.0_f64.to_radians());
        let (lon0, lon1) = ((-25.0_f64).to_radians(), 25.0_f64.to_radians());
        //corners SW, SE, NE, NW wound interior-on-the-left, one cycle SW->SE->NE->NW
        let vertices = vec![
            lat_lon_to_unit(lat0, lon0),
            lat_lon_to_unit(lat0, lon1),
            lat_lon_to_unit(lat1, lon1),
            lat_lon_to_unit(lat1, lon0),
        ];
        let edges = vec![
            TopoEdge { v0: 0, v1: 1, tag: 500 },
            TopoEdge { v0: 1, v1: 2, tag: 501 },
            TopoEdge { v0: 2, v1: 3, tag: 502 },
            TopoEdge { v0: 3, v1: 0, tag: 503 },
        ];
        let pa = PolyArea {
            cycles: vec![vec![(0, false), (1, false), (2, false), (3, false)]],
            tag: 1,
        };
        let mut s = Scene::new();
        s.set_topology(vertices, edges, vec![pa]);
        let offset = 1e-4;
        let (_pts, _cyc, meta) = s.bake_faces(offset);
        let bbox_lat_max = meta[0].bbox[3] as f64;
        assert!(
            bbox_lat_max > lat1 + 1e-3,
            "lat_max {bbox_lat_max} must clear the corner latitude {lat1} to cover the north-bowing top edge"
        );
        //bottom edge bows north too, so its endpoints remain the southern extreme
        assert!((meta[0].bbox[2] as f64 - lat0).abs() < 1e-4, "lat_min stays at the southern corners");
        let ring = vec![
            lat_lon_to_unit(lat0, lon0),
            lat_lon_to_unit(lat0, lon1),
            lat_lon_to_unit(lat1, lon1),
            lat_lon_to_unit(lat1, lon0),
        ];
        let crescent_lat = 0.5 * (lat1 + bbox_lat_max); //strictly between the corner and the arc peak
        let crescent = lat_lon_to_unit(crescent_lat, 0.5 * (lon0 + lon1));
        assert!(
            point_in_spherical_polygon_eps(crescent, &ring, offset),
            "the crescent point is inside the face, so it must be filled"
        );
        assert!(
            crescent_lat > lat1,
            "the crescent sits above the corner latitude (outside a vertex-only bbox)"
        );
        assert!(
            crescent_lat <= bbox_lat_max,
            "the baked bbox now covers the crescent, so the proxy quad rasterizes it"
        );
    }

    #[test]
    fn bake_faces_flags_the_outer_face_for_a_full_screen_proxy() {
        //a single small triangle near +X splits the sphere into a small inside face and the large outside face
        let a = lat_lon_to_unit(0.1, -0.1);
        let b = lat_lon_to_unit(0.1, 0.1);
        let c = lat_lon_to_unit(-0.1, 0.0);
        let edges = vec![
            TopoEdge { v0: 0, v1: 1, tag: 200 }, //a-b
            TopoEdge { v0: 1, v1: 2, tag: 201 }, //b-c
            TopoEdge { v0: 2, v1: 0, tag: 202 }, //c-a
        ];
        let inside = PolyArea {
            cycles: vec![vec![(0, false), (1, false), (2, false)]],
            tag: 1,
        };
        let outside = PolyArea {
            cycles: vec![vec![(2, true), (1, true), (0, true)]],
            tag: 2,
        };
        let mut s = Scene::new();
        s.set_topology(vec![a, b, c], edges, vec![inside, outside]);
        let (_pts, _cyc, meta) = s.bake_faces(1e-4);
        //exactly the outer face (whichever orientation it is) reaches its own antipode, so only it falls back to the full-screen proxies
        let full: Vec<u64> = meta.iter().filter(|m| m.flags & (GLOBE_FULL | FLAT_FULL) != 0).map(|m| m.tag).collect();
        assert_eq!(full.len(), 1, "exactly one face is the outer one");
    }

    //bake_faces marks each filament edge (a spur woven into a real ring) with .w = 1.0, so faces.wgsl can skip it as an exterior-reference candidate without rescanning the ring per fragment. the real ring edges stay 0.0
    #[test]
    fn bake_faces_flags_filament_edges_in_the_w_lane() {
        let a = lat_lon_to_unit(0.1, -0.1);
        let b = lat_lon_to_unit(0.1, 0.1);
        let c = lat_lon_to_unit(-0.1, 0.0);
        let tip = lat_lon_to_unit(0.0, 0.5); //spur tip
        let edges = vec![
            TopoEdge { v0: 0, v1: 1, tag: 400 }, //a-b
            TopoEdge { v0: 1, v1: 2, tag: 401 }, //b-c
            TopoEdge { v0: 2, v1: 0, tag: 402 }, //c-a
            TopoEdge { v0: 0, v1: 3, tag: 403 }, //a-tip, the spur
        ];
        //the ring with the spur woven in at a: a->tip->a->b->c->a. the two spur edges (3,false)/(3,true) are filament edges
        let pa = PolyArea {
            cycles: vec![vec![(3, false), (3, true), (0, false), (1, false), (2, false)]],
            tag: 1,
        };
        let mut s = Scene::new();
        s.set_topology(vec![a, b, c, tip], edges, vec![pa]);
        let (points, cycles, _meta) = s.bake_faces(1e-4);
        let [start, count] = cycles[0];
        let flags: Vec<f32> = (0..count).map(|i| points[(start + i) as usize][3]).collect();
        //ring is a->tip->a->b->c (start vertex of each oriented edge); edges 0 (a->tip) and 1 (tip->a) are the spur, rest are real
        assert_eq!(flags, vec![1.0, 1.0, 0.0, 0.0, 0.0], "only the two spur edges are flagged");
    }

    #[test]
    fn polyarea_at_picks_the_containing_triangle() {
        let (s, _, _, _, _) = two_triangles();
        let offset = 1e-4;
        //inside triangle abc, on the NE side of the a-c diagonal (lat > -lon)
        assert_eq!(s.polyarea_at(lat_lon_to_unit(0.05, 0.05), offset), Some(1));
        //inside triangle acd, on the SW side (lat < -lon)
        assert_eq!(s.polyarea_at(lat_lon_to_unit(-0.05, -0.05), offset), Some(2));
        //an edgeless scene is one whole-sphere polyarea
        let mut empty = Scene::new();
        empty.set_topology(vec![], vec![], vec![PolyArea { cycles: vec![], tag: 7 }]);
        assert_eq!(empty.polyarea_at(DVec3::X, offset), Some(7));
    }

    //helpers for the nested fixtures below: a lat/lon square (degrees, centred on lat 0 / lon 0 unless offset) appended as 4 vertices SW, SE, NE, NW and the 4 edges between them in that order, tagged edge_tag.. . returns the index of its first edge
    fn push_square(vertices: &mut Vec<DVec3>, edges: &mut Vec<TopoEdge>, half_deg: f64, center_lon_deg: f64, edge_tag: u64) -> u32 {
        let (h, c) = (half_deg.to_radians(), center_lon_deg.to_radians());
        let base = vertices.len() as u32;
        vertices.extend([
            lat_lon_to_unit(-h, c - h),
            lat_lon_to_unit(-h, c + h),
            lat_lon_to_unit(h, c + h),
            lat_lon_to_unit(h, c - h),
        ]);
        let e = edges.len() as u32;
        for k in 0..4 {
            edges.push(TopoEdge {
                v0: base + k,
                v1: base + (k + 1) % 4,
                tag: edge_tag + k as u64,
            });
        }
        e
    }

    //the square's cycle with its inside on the left (SW->SE->NE->NW)
    fn inside(e: u32) -> Vec<(u32, bool)> {
        (e..e + 4).map(|i| (i, false)).collect()
    }

    //the square's cycle with its outside on the left (reversed edges, NW->NE->SE->SW)
    fn outside(e: u32) -> Vec<(u32, bool)> {
        (e..e + 4).rev().map(|i| (i, true)).collect()
    }

    fn deg(lat: f64, lon: f64) -> DVec3 {
        lat_lon_to_unit(lat.to_radians(), lon.to_radians())
    }

    fn sorted(tags: &[u64]) -> Vec<u64> {
        let mut v = tags.to_vec();
        v.sort_unstable();
        v
    }

    fn ring_length(vertices: &[DVec3], edges: &[TopoEdge], e: u32) -> f64 {
        (e..e + 4)
            .map(|i| {
                let te = edges[i as usize];
                spherical_distance(vertices[te.v0 as usize], vertices[te.v1 as usize])
            })
            .sum()
    }

    //three nested squares (±20°, ±10°, ±4°) split the sphere into: the outer face (tag 10), a polyarea with a hole (11), the ring between the hole and an island (12, itself holed), and the island (13)
    fn nested_squares() -> (Scene, Vec<DVec3>, Vec<TopoEdge>, [u32; 3]) {
        let (mut vertices, mut edges) = (Vec::new(), Vec::new());
        let big = push_square(&mut vertices, &mut edges, 20.0, 0.0, 100);
        let hole = push_square(&mut vertices, &mut edges, 10.0, 0.0, 200);
        let island = push_square(&mut vertices, &mut edges, 4.0, 0.0, 300);
        let polyareas = vec![
            PolyArea {
                cycles: vec![outside(big)],
                tag: 10,
            },
            PolyArea {
                cycles: vec![inside(big), outside(hole)],
                tag: 11,
            },
            PolyArea {
                cycles: vec![inside(hole), outside(island)],
                tag: 12,
            },
            PolyArea {
                cycles: vec![inside(island)],
                tag: 13,
            },
        ];
        let mut s = Scene::new();
        s.set_topology(vertices.clone(), edges.clone(), polyareas);
        (s, vertices, edges, [big, hole, island])
    }

    #[test]
    fn polyarea_at_resolves_holes_islands_and_the_outer_face() {
        let (s, ..) = nested_squares();
        let offset = 1e-4;
        assert_eq!(s.polyarea_at(deg(0.0, 0.0), offset), Some(13), "the island");
        assert_eq!(s.polyarea_at(deg(7.0, 0.0), offset), Some(12), "between the hole's edge and the island");
        assert_eq!(s.polyarea_at(deg(-7.0, -7.0), offset), Some(12));
        assert_eq!(s.polyarea_at(deg(15.0, 0.0), offset), Some(11), "the holed polyarea, outside its hole");
        assert_eq!(s.polyarea_at(deg(-15.0, 15.0), offset), Some(11));
        assert_eq!(s.polyarea_at(deg(40.0, 0.0), offset), Some(10), "the outer face");
        assert_eq!(s.polyarea_at(deg(0.0, 180.0), offset), Some(10), "the outer face reaches the antipode");
        assert_eq!(s.polyarea_at(DVec3::Y, offset), Some(10), "and both poles");
        assert_eq!(s.polyarea_at(-DVec3::Y, offset), Some(10));
    }

    #[test]
    fn border_queries_follow_nesting() {
        let (s, vertices, edges, [big, hole, island]) = nested_squares();
        assert_eq!(
            sorted(s.border_edges(10, 11)),
            vec![100, 101, 102, 103],
            "outer face / holed polyarea share the big square"
        );
        assert_eq!(
            sorted(s.border_edges(11, 12)),
            vec![200, 201, 202, 203],
            "a hole's ring is a border with what fills it"
        );
        assert_eq!(
            sorted(s.border_edges(13, 12)),
            vec![300, 301, 302, 303],
            "an island borders the polyarea around it"
        );
        for (a, b, e) in [(10, 11, big), (11, 12, hole), (12, 13, island)] {
            let want = ring_length(&vertices, &edges, e);
            assert!((s.border_length(a, b) - want).abs() < 1e-12, "border {a}-{b} sums its edge lengths");
            assert_eq!(s.border_length(a, b), s.border_length(b, a), "order-independent");
        }
        //nested but not touching: no border
        for (a, b) in [(10, 12), (10, 13), (11, 13)] {
            assert!(s.border_edges(a, b).is_empty(), "{a} and {b} are not adjacent");
            assert_eq!(s.border_length(a, b), 0.0);
        }
    }

    //an outer face whose boundary is two disjoint islands: a point is in the sea iff outside both
    #[test]
    fn polyarea_at_resolves_an_outer_face_with_two_islands() {
        let (mut vertices, mut edges) = (Vec::new(), Vec::new());
        let west = push_square(&mut vertices, &mut edges, 5.0, -30.0, 100);
        let east = push_square(&mut vertices, &mut edges, 5.0, 30.0, 200);
        let polyareas = vec![
            PolyArea {
                cycles: vec![outside(west), outside(east)],
                tag: 1,
            },
            PolyArea {
                cycles: vec![inside(west)],
                tag: 2,
            },
            PolyArea {
                cycles: vec![inside(east)],
                tag: 3,
            },
        ];
        let mut s = Scene::new();
        s.set_topology(vertices.clone(), edges.clone(), polyareas);
        let offset = 1e-4;
        assert_eq!(s.polyarea_at(deg(0.0, -30.0), offset), Some(2));
        assert_eq!(s.polyarea_at(deg(0.0, 30.0), offset), Some(3));
        assert_eq!(s.polyarea_at(deg(0.0, 0.0), offset), Some(1), "between the islands");
        assert_eq!(s.polyarea_at(deg(0.0, 180.0), offset), Some(1));
        assert_eq!(sorted(s.border_edges(1, 2)), vec![100, 101, 102, 103]);
        assert_eq!(sorted(s.border_edges(1, 3)), vec![200, 201, 202, 203]);
        assert!(s.border_edges(2, 3).is_empty(), "the islands don't touch");
        assert!((s.border_length(1, 3) - ring_length(&vertices, &edges, east)).abs() < 1e-12);
    }

    //a ±10° square with a spur from its SW corner to (-2°, -2°), woven into the inside face's cycle. points beside and beyond the spur tip classify as for the plain square, and the spur (same polyarea both sides) is not a border
    #[test]
    fn polyarea_at_and_borders_ignore_an_embedded_spur() {
        let (mut vertices, mut edges) = (Vec::new(), Vec::new());
        let sq = push_square(&mut vertices, &mut edges, 10.0, 0.0, 100);
        vertices.push(deg(-2.0, -2.0));
        let spur = edges.len() as u32;
        edges.push(TopoEdge { v0: 0, v1: 4, tag: 900 });
        let mut spurred = vec![(spur, false), (spur, true)]; //out from SW to the tip and back, then round the square
        spurred.extend(inside(sq));
        let polyareas = vec![
            PolyArea {
                cycles: vec![spurred],
                tag: 1,
            },
            PolyArea {
                cycles: vec![outside(sq)],
                tag: 2,
            },
        ];
        let mut s = Scene::new();
        s.set_topology(vertices, edges, polyareas);
        let offset = 1e-4;
        for p in [
            deg(-6.0, -5.0),
            deg(-5.0, -6.0),
            deg(0.0, 0.0),
            deg(5.0, 5.0),
            deg(-9.0, 9.0),
            deg(9.0, -9.0),
        ] {
            assert_eq!(s.polyarea_at(p, offset), Some(1), "{p:?} is inside the spurred square");
        }
        assert_eq!(s.polyarea_at(deg(-15.0, -15.0), offset), Some(2), "past the spurred corner, outside");
        assert_eq!(s.polyarea_at(deg(0.0, 180.0), offset), Some(2));
        assert_eq!(
            sorted(s.border_edges(1, 2)),
            vec![100, 101, 102, 103],
            "the spur is not part of the border"
        );
        assert!(s.border_edges(1, 1).is_empty());
    }

    //a ±20° square with a ±10° hole, joined by a bridge edge from the outer SW corner to the hole's SW corner, so the annulus is one keyhole cycle traversing the bridge both ways
    #[test]
    fn polyarea_at_and_borders_handle_a_bridged_hole() {
        let (mut vertices, mut edges) = (Vec::new(), Vec::new());
        let outer = push_square(&mut vertices, &mut edges, 20.0, 0.0, 100);
        let hole = push_square(&mut vertices, &mut edges, 10.0, 0.0, 200);
        let bridge = edges.len() as u32;
        edges.push(TopoEdge { v0: 0, v1: 4, tag: 900 }); //outer SW -> hole SW
        //round the outer square from SW, across the bridge, round the hole clockwise from its SW, and back across the bridge
        let mut keyhole = inside(outer);
        keyhole.push((bridge, false));
        keyhole.extend(outside(hole));
        keyhole.push((bridge, true));
        let polyareas = vec![
            PolyArea {
                cycles: vec![keyhole],
                tag: 1,
            },
            PolyArea {
                cycles: vec![inside(hole)],
                tag: 2,
            },
            PolyArea {
                cycles: vec![outside(outer)],
                tag: 3,
            },
        ];
        let mut s = Scene::new();
        s.set_topology(vertices.clone(), edges.clone(), polyareas);
        assert_eq!(s.polyareas()[0].cycles.len(), 1, "the keyhole is kept as one cycle");
        let offset = 1e-4;
        //both sides of the bridge, and the far side of the annulus
        for p in [deg(-15.0, -13.0), deg(-13.0, -15.0), deg(15.0, 15.0), deg(0.0, 15.0)] {
            assert_eq!(s.polyarea_at(p, offset), Some(1), "{p:?} is in the annulus");
        }
        assert_eq!(s.polyarea_at(deg(0.0, 0.0), offset), Some(2), "the hole");
        assert_eq!(s.polyarea_at(deg(-5.0, -5.0), offset), Some(2), "the hole, toward the bridged corner");
        assert_eq!(s.polyarea_at(deg(40.0, 0.0), offset), Some(3), "outside");
        assert_eq!(
            sorted(s.border_edges(1, 2)),
            vec![200, 201, 202, 203],
            "the bridge is not part of the hole's border"
        );
        assert_eq!(sorted(s.border_edges(1, 3)), vec![100, 101, 102, 103]);
        assert!((s.border_length(1, 2) - ring_length(&vertices, &edges, hole)).abs() < 1e-12);
        assert!(s.border_edges(2, 3).is_empty());
    }

    //a border made of several edges (a ±10° square split into west/east halves by a two-edge chain through its centre) lists every shared edge and sums their lengths
    #[test]
    fn border_spanning_several_edges_sums_them() {
        let (sw, s_mid, se, ne, n_mid, nw, c) = (
            deg(-10.0, -10.0),
            deg(-10.0, 0.0),
            deg(-10.0, 10.0),
            deg(10.0, 10.0),
            deg(10.0, 0.0),
            deg(10.0, -10.0),
            deg(0.0, 0.0),
        );
        let vertices = vec![sw, s_mid, se, ne, n_mid, nw, c]; //0..7
        let e = |v0: u32, v1: u32, tag: u64| TopoEdge { v0, v1, tag };
        let edges = vec![
            e(0, 1, 100), //sw - s_mid
            e(1, 2, 101), //s_mid - se
            e(2, 3, 102), //se - ne
            e(3, 4, 103), //ne - n_mid
            e(4, 5, 104), //n_mid - nw
            e(5, 0, 105), //nw - sw
            e(1, 6, 200), //s_mid - c, the shared border's first edge
            e(6, 4, 201), //c - n_mid, its second
        ];
        let west = PolyArea {
            cycles: vec![vec![(0, false), (6, false), (7, false), (4, false), (5, false)]], //sw->s_mid->c->n_mid->nw->sw
            tag: 1,
        };
        let east = PolyArea {
            cycles: vec![vec![(1, false), (2, false), (3, false), (7, true), (6, true)]], //s_mid->se->ne->n_mid->c->s_mid
            tag: 2,
        };
        let outer = PolyArea {
            cycles: vec![(0..6).rev().map(|i| (i, true)).collect()],
            tag: 3,
        };
        let mut s = Scene::new();
        s.set_topology(vertices, edges, vec![west, east, outer]);
        let offset = 1e-4;
        assert_eq!(s.polyarea_at(deg(0.0, -5.0), offset), Some(1));
        assert_eq!(s.polyarea_at(deg(0.0, 5.0), offset), Some(2));
        assert_eq!(s.polyarea_at(deg(30.0, 0.0), offset), Some(3));
        assert_eq!(sorted(s.border_edges(1, 2)), vec![200, 201]);
        let want = spherical_distance(s_mid, c) + spherical_distance(c, n_mid);
        assert!((s.border_length(2, 1) - want).abs() < 1e-12);
        assert_eq!(sorted(s.border_edges(1, 3)), vec![100, 104, 105]);
        assert_eq!(sorted(s.border_edges(2, 3)), vec![101, 102, 103]);
    }

    #[test]
    fn scene_index_on_an_empty_scene_finds_nothing() {
        let idx = SceneIndex::build(&Scene::new());
        assert!(idx.nearest_vertex(DVec3::X, PI).is_none());
        assert!(idx.nearest_edge(DVec3::X, PI).is_none());
    }

    #[test]
    fn scene_index_nearest_vertex_takes_the_closest_and_respects_the_radius() {
        let mut s = Scene::new();
        let pts = [deg(0.0, 0.0), deg(0.0, 1.0), deg(1.0, 0.0)];
        s.set_points(
            pts.iter()
                .enumerate()
                .map(|(i, &pos)| Point {
                    pos,
                    radius: VERTEX_RADIUS,
                    tag: 50 + i as u64,
                })
                .collect(),
        );
        let idx = SceneIndex::build(&s);
        let q = deg(0.1, 0.7); //closest to lon 1°
        let (tag, d) = idx.nearest_vertex(q, 0.1).expect("within radius");
        assert_eq!(tag, 51);
        assert!((d - spherical_distance(q, pts[1])).abs() < 1e-15, "returns the exact angular distance");
        //radius is inclusive of the nearest distance, exclusive just below it
        assert!(idx.nearest_vertex(q, d).is_some());
        assert!(idx.nearest_vertex(q, d * 0.999).is_none());
    }

    #[test]
    fn scene_index_nearest_edge_takes_the_closest_and_clamps_to_endpoints() {
        let vertices = vec![deg(0.0, 0.0), deg(0.0, 2.0), deg(1.0, 0.0), deg(1.0, 2.0)];
        let edges = vec![
            TopoEdge { v0: 0, v1: 1, tag: 100 }, //along the equator
            TopoEdge { v0: 2, v1: 3, tag: 101 }, //1° north of it
        ];
        let mut s = Scene::new();
        s.set_topology(vertices.clone(), edges, vec![]);
        let idx = SceneIndex::build(&s);
        let r = 1.0_f64.to_radians();
        let (tag, _) = idx.nearest_edge(deg(0.3, 1.0), r).expect("within radius");
        assert_eq!(tag, 100, "0.3° from the equator edge, 0.7° from the other");
        let (tag, _) = idx.nearest_edge(deg(0.7, 1.0), r).expect("within radius");
        assert_eq!(tag, 101);
        //past the east end of the equator edge: the nearest point is the endpoint itself
        let (tag, np) = idx.nearest_edge(deg(0.0, 2.3), r).expect("within radius of the endpoint");
        assert_eq!(tag, 100);
        assert!(spherical_distance(np, vertices[1]) < 1e-12, "clamped to the arc's endpoint");
        assert!(idx.nearest_edge(deg(0.0, 3.5), r).is_none(), "too far past the endpoint");
    }

    //long arcs are sampled densely, so a query near the end of a long arc, far from its midpoint, still finds it
    #[test]
    fn scene_index_finds_a_long_edge_away_from_its_midpoint() {
        let (a, b) = (deg(0.0, 0.0), deg(0.0, 57.0)); //~1 rad
        let mut s = Scene::new();
        s.set_topology(vec![a, b], vec![TopoEdge { v0: 0, v1: 1, tag: 7 }], vec![]);
        let idx = SceneIndex::build(&s);
        let q = deg(0.5, 5.0); //~0.4 rad from the midpoint
        let (tag, np) = idx.nearest_edge(q, 0.02).expect("long edge found near its end");
        assert_eq!(tag, 7);
        assert!(spherical_distance(np, nearest_point_on_arc(q, a, b)) < 1e-12);
    }

    //a 120° edge had dead zones near its ends when only its midpoint and quarter points were indexed: a query just off the arc, 6° from an end, found nothing
    #[test]
    fn scene_index_finds_a_very_long_edge_near_its_ends() {
        let (a, b) = (deg(0.0, -60.0), deg(0.0, 60.0));
        let mut s = Scene::new();
        s.set_topology(vec![a, b], vec![TopoEdge { v0: 0, v1: 1, tag: 9 }], vec![]);
        let idx = SceneIndex::build(&s);
        let snap = 0.5_f64.to_radians();
        for q in [deg(0.2, 54.0), deg(-0.2, -54.0)] {
            let (tag, _) = idx.nearest_edge(q, snap).expect("found 6° from an end");
            assert_eq!(tag, 9);
        }
        //sweep the whole arc, including past both ends, just within the snap radius on either side
        for i in -20..=1220 {
            let lon = -61.0 + i as f64 * 0.1;
            for lat in [-0.49, 0.49] {
                let q = deg(lat, lon);
                let want = spherical_distance(q, nearest_point_on_arc(q, a, b)) <= snap;
                assert_eq!(idx.nearest_edge(q, snap).is_some(), want, "query at ({lat}°, {lon}°)");
            }
        }
    }

    #[cfg(debug_assertions)]
    #[test]
    #[should_panic(expected = "not a unit vector")]
    fn set_topology_asserts_unit_vertices() {
        Scene::new().set_topology(vec![DVec3::X * 2.0, DVec3::Y], vec![TopoEdge { v0: 0, v1: 1, tag: 0 }], vec![]);
    }

    #[cfg(debug_assertions)]
    #[test]
    #[should_panic(expected = "coincident or antipodal")]
    fn set_topology_asserts_well_defined_edges() {
        Scene::new().set_topology(vec![DVec3::X, -DVec3::X], vec![TopoEdge { v0: 0, v1: 1, tag: 0 }], vec![]);
    }

    #[cfg(debug_assertions)]
    #[test]
    #[should_panic(expected = "not a unit vector")]
    fn polyarea_at_asserts_a_unit_query() {
        let (s, ..) = two_triangles();
        s.polyarea_at(DVec3::new(1.0, 0.1, 0.0), 1e-4);
    }

    #[test]
    fn scene_index_picks_vertices_and_edges_by_tag() {
        let (mut s, a, _, c, _) = two_triangles();
        //points carry the vertex tags; the index picks vertices over them
        s.set_points(vec![
            Point {
                pos: a,
                radius: VERTEX_RADIUS,
                tag: 10,
            },
            Point {
                pos: c,
                radius: VERTEX_RADIUS,
                tag: 12,
            },
        ]);
        let idx = SceneIndex::build(&s);
        //nearest vertex to a point just off a is tag 10, within radius
        let (vtag, dist) = idx.nearest_vertex(lat_lon_to_unit(0.105, -0.1), 0.05).expect("vertex within radius");
        assert_eq!(vtag, 10);
        assert!(dist < 0.05);
        assert!(idx.nearest_vertex(lat_lon_to_unit(0.5, 0.5), 0.05).is_none(), "nothing within radius");
        //nearest edge near the midpoint of the shared a-c diagonal (through the origin) is tag 100, snapped onto the arc
        let q = lat_lon_to_unit(0.0, 0.0);
        let (etag, np) = idx.nearest_edge(q, 0.05).expect("edge within radius");
        assert_eq!(etag, 100);
        assert!(spherical_distance(np, nearest_point_on_arc(q, a, c)) < 1e-9);
    }
}
