use crate::{
    render::{
        ArcVertex, VertexInstance,
        arcs::{EDGE_COLOR, push_arc},
        faces::{MAX_CYCLES, MAX_POINTS},
        flat::{ProjectionParams, View},
        vertices::push_instances,
    },
    sphere::primitives::{nearest_point_on_arc, point_in_spherical_polygon_eps, spherical_distance},
};
use glam::DVec3;
use kiddo::{KdTree, SquaredEuclidean};
use std::collections::{HashMap, HashSet};

//flattened boundary of a face for the faces pass: ring vertices (xyz + pad) and (start, count) per cycle into them
pub type FaceHighlight = (Vec<[f32; 4]>, Vec<[u32; 2]>);

#[derive(Clone, Copy, Debug)]
pub struct Edge {
    pub a: DVec3,
    pub b: DVec3,
    pub color: [f32; 4],
    pub tag: u64,
}

#[derive(Clone, Copy, Debug)]
pub struct Point {
    pub pos: DVec3,
    pub color: [f32; 4],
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
    edges: Vec<Edge>,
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

    //whole-replace: re-tessellation is whole-buffer, so there is no per-feature dirty tracking to maintain. each set bumps the revision Map watches
    pub fn set_edges(&mut self, edges: Vec<Edge>) {
        self.edges = edges;
        self.revision += 1;
    }

    pub fn set_points(&mut self, points: Vec<Point>) {
        self.points = points;
        self.revision += 1;
    }

    //replace the baked static topology and rebuild its adjacency tables. whole-replace like the other setters (edits only), bumping the revision Map watches
    pub fn set_topology(&mut self, vertices: Vec<DVec3>, edges: Vec<TopoEdge>, polyareas: Vec<PolyArea>) {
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

    pub fn edges(&self) -> &[Edge] {
        &self.edges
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

    //densify every edge into the GPU line-list (unit vectors on the globe, map-plane positions split at the antimeridian on the flat view). called by Map only when the scene/view/params changed
    pub(crate) fn tessellate_arcs(&self, view: View, params: ProjectionParams) -> Vec<ArcVertex> {
        let mut out = Vec::new();
        for e in &self.edges {
            push_arc(&mut out, e.a, e.b, e.color, view, params);
        }
        //baked topology borders render through the same line list, in the shared edge colour
        for te in &self.topo_edges {
            push_arc(
                &mut out,
                self.vertices[te.v0 as usize],
                self.vertices[te.v1 as usize],
                EDGE_COLOR,
                view,
                params,
            );
        }
        out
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

    //flatten the polyarea's boundary cycles into the (points, cycles) the faces pass consumes, or None if no polyarea carries this tag. an area with no cycles (the whole-sphere polyarea) yields empty buffers but still resolves, so the caller highlights it
    pub fn face_highlight(&self, tag: u64) -> Option<FaceHighlight> {
        let pa = self.polyareas.iter().find(|p| p.tag == tag)?;
        let mut points: Vec<[f32; 4]> = Vec::new();
        let mut cycles: Vec<[u32; 2]> = Vec::new();
        for cycle in &pa.cycles {
            if cycles.len() >= MAX_CYCLES || points.len() + cycle.len() > MAX_POINTS {
                tracing::warn!("face highlight exceeds buffer capacity ({MAX_CYCLES} cycles / {MAX_POINTS} points); truncating");
                break;
            }
            let start = points.len() as u32;
            for p in self.cycle_ring(cycle) {
                points.push([p.x as f32, p.y as f32, p.z as f32, 0.0]);
            }
            cycles.push([start, cycle.len() as u32]);
        }
        Some((points, cycles))
    }

    //return the tag of the polyarea containing p, or None if p lies on a boundary. a point is inside iff inside every area-enclosing cycle, filaments skipped. offset is the embedder's probe nudge off a boundary edge
    pub fn polyarea_at(&self, p: DVec3, offset: f64) -> Option<u64> {
        if self.topo_edges.is_empty() {
            //an edgeless map is one whole-sphere polyarea
            return self.polyareas.first().map(|pa| pa.tag);
        }
        self.polyareas
            .iter()
            .find(|pa| {
                !pa.cycles.is_empty()
                    && pa
                        .cycles
                        .iter()
                        .all(|c| Self::cycle_is_filament(c) || point_in_spherical_polygon_eps(p, &self.cycle_ring(c), offset))
            })
            .map(|pa| pa.tag)
    }

    //one sprite instance per point (per wrap offset in the flat view)
    pub(crate) fn tessellate_points(&self, view: View, params: ProjectionParams) -> Vec<VertexInstance> {
        let mut out = Vec::new();
        for p in &self.points {
            push_instances(&mut out, p.pos, p.color, p.radius, view, params);
        }
        out
    }
}

//euclidean chord length squared between two unit vectors separated by angle radians; monotonic with angular distance, so kiddo's squared-euclidean queries correspond to spherical ones
fn chord_sq_for_angle(angle: f64) -> f64 {
    2.0 - 2.0 * angle.cos()
}

const EDGE_LONG_ARC_RAD: f64 = 0.3; //arcs longer than this also index quarter points
const EDGE_QUERY_MARGIN_RAD: f64 = 0.2; //edge candidate search radius beyond the snap radius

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
            let mid = (a + b).normalize();
            let mut pts = vec![mid];
            if spherical_distance(a, b) > EDGE_LONG_ARC_RAD {
                pts.push((a + mid).normalize());
                pts.push((mid + b).normalize());
            }
            for s in pts {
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
        if self.vertices.size() == 0 {
            return None;
        }
        let nn = self.vertices.nearest_one::<SquaredEuclidean>(&[p.x, p.y, p.z]);
        let dist = spherical_distance(p, self.vertex_pos[&nn.item]);
        (dist <= snap_radius).then_some((nn.item, dist))
    }

    //return nearest indexed edge within snap_radius of p, as (tag, exact nearest point on its arc). narrows to candidates by a radius query, then refines each against the true arc
    pub fn nearest_edge(&self, p: DVec3, snap_radius: f64) -> Option<(u64, DVec3)> {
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
    use crate::{
        Projection,
        render::{
            arcs::EDGE_COLOR,
            vertices::{VERTEX_COLOR, VERTEX_RADIUS},
        },
        sphere::primitives::lat_lon_to_unit,
    };
    use std::f32::consts::PI;

    fn edge(a: DVec3, b: DVec3) -> Edge {
        Edge {
            a,
            b,
            color: EDGE_COLOR,
            tag: 0,
        }
    }

    #[test]
    fn set_edges_and_points_bump_the_revision() {
        let mut s = Scene::new();
        assert_eq!(s.revision(), 0);
        s.set_edges(vec![edge(lat_lon_to_unit(0.0, 0.0), lat_lon_to_unit(0.0, 0.1))]);
        assert_eq!(s.revision(), 1);
        s.set_points(vec![Point {
            pos: lat_lon_to_unit(0.0, 0.0),
            color: VERTEX_COLOR,
            radius: VERTEX_RADIUS,
            tag: 0,
        }]);
        assert_eq!(s.revision(), 2);
    }

    #[test]
    fn arcs_tessellate_to_a_paired_line_list_in_edge_colour() {
        let mut s = Scene::new();
        s.set_edges(vec![edge(lat_lon_to_unit(0.0, 0.0), lat_lon_to_unit(0.0, 1.0))]); //a long arc, so it densifies past two points
        let verts = s.tessellate_arcs(View::Globe, ProjectionParams::default());
        assert!(verts.len() >= 2 && verts.len().is_multiple_of(2), "line list comes in segment pairs");
        assert!(verts.iter().all(|v| v.color == EDGE_COLOR));
        assert!(
            verts
                .iter()
                .all(|v| (v.pos[0].powi(2) + v.pos[1].powi(2) + v.pos[2].powi(2) - 1.0).abs() < 1e-4)
        );
    }

    #[test]
    fn flat_arcs_are_planar_and_split_at_the_seam() {
        let mut s = Scene::new();
        //short arc across the antimeridian
        s.set_edges(vec![edge(
            lat_lon_to_unit(0.1, (PI - 0.2) as f64),
            lat_lon_to_unit(0.1, -((PI - 0.2) as f64)),
        )]);
        let verts = s.tessellate_arcs(View::Flat(Projection::Equirectangular), ProjectionParams::default());
        assert!(verts.len().is_multiple_of(2), "line list comes in segment pairs, a single copy");
        assert!(verts.iter().all(|v| v.pos[2] == 0.0), "flat positions live in the z = 0 map plane");
        assert!(
            verts.iter().all(|v| v.pos[0].abs() <= PI + 1e-6),
            "a single stored copy lives in the primary domain"
        );
        for seg in verts.chunks(2) {
            assert!((seg[0].pos[0] - seg[1].pos[0]).abs() < PI, "no segment streaks across the map");
            assert_eq!(
                seg[0].anchor_x, seg[1].anchor_x,
                "both endpoints share an anchor so the shader wraps rigidly"
            );
        }
    }

    #[test]
    fn points_tessellate_to_one_instance_each_on_the_globe() {
        let mut s = Scene::new();
        let a = lat_lon_to_unit(0.0, 0.0);
        s.set_points(vec![
            Point {
                pos: a,
                color: VERTEX_COLOR,
                radius: VERTEX_RADIUS,
                tag: 0,
            },
            Point {
                pos: lat_lon_to_unit(0.1, 0.1),
                color: VERTEX_COLOR,
                radius: VERTEX_RADIUS,
                tag: 1,
            },
        ]);
        let instances = s.tessellate_points(View::Globe, ProjectionParams::default());
        assert_eq!(instances.len(), 2);
        assert!(instances.iter().all(|i| i.color == VERTEX_COLOR && i.radius == VERTEX_RADIUS));
        assert!(
            instances
                .iter()
                .any(|i| (DVec3::new(i.center[0] as f64, i.center[1] as f64, i.center[2] as f64) - a).length() < 1e-4)
        );
    }

    //two triangles abc and acd sharing edge a-c (edge index 0). polyarea L = {abc, the rest}? we keep it minimal: build the topology by hand and check the shared border resolves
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

    #[test]
    fn flat_points_sit_in_the_map_plane() {
        let mut s = Scene::new();
        s.set_points(vec![Point {
            pos: lat_lon_to_unit(0.3, -1.2),
            color: VERTEX_COLOR,
            radius: VERTEX_RADIUS,
            tag: 0,
        }]);
        let instances = s.tessellate_points(View::Flat(Projection::Equirectangular), ProjectionParams::default());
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
    fn face_highlight_expands_a_polyarea_into_one_ring() {
        let (s, a, b, c, _) = two_triangles();
        let (points, cycles) = s.face_highlight(1).expect("polyarea 1 exists");
        assert_eq!(cycles, vec![[0, 3]], "one cycle of three vertices starting at index 0");
        //the ring walks a->c->b (start vertex of each oriented edge a-c, c-b, b-a)
        let got: Vec<DVec3> = points.iter().map(|p| DVec3::new(p[0] as f64, p[1] as f64, p[2] as f64)).collect();
        for (g, want) in got.iter().zip([a, c, b]) {
            assert!((*g - want).length() < 1e-6, "ring vertex {g:?} != {want:?}");
        }
        assert!(s.face_highlight(999).is_none(), "an unknown tag highlights nothing");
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

    #[test]
    fn scene_index_picks_vertices_and_edges_by_tag() {
        let (mut s, a, _, c, _) = two_triangles();
        //points carry the vertex tags; the index picks vertices over them
        s.set_points(vec![
            Point {
                pos: a,
                color: VERTEX_COLOR,
                radius: VERTEX_RADIUS,
                tag: 10,
            },
            Point {
                pos: c,
                color: VERTEX_COLOR,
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
