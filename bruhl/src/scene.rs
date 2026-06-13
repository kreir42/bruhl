use crate::render::{
    ArcVertex, VertexInstance,
    arcs::push_arc,
    flat::{ProjectionParams, View},
    vertices::push_instances,
};
use glam::DVec3;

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

#[derive(Clone, Default, Debug)]
pub struct Scene {
    edges: Vec<Edge>,
    points: Vec<Point>,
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

    pub fn revision(&self) -> u64 {
        self.revision
    }

    pub fn edges(&self) -> &[Edge] {
        &self.edges
    }

    pub fn points(&self) -> &[Point] {
        &self.points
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
