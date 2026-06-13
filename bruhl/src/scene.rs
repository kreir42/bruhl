use crate::{
    render::{
        ArcVertex, VertexInstance,
        arcs::push_arc,
        flat::{ProjectionParams, View},
        vertices::push_instances,
    },
    sphere::primitives::spherical_distance,
};
use glam::DVec3;
use std::collections::HashMap;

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
        out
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
}
