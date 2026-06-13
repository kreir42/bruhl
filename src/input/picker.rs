use crate::{
    render::{Camera, Camera2D},
    sphere::{
        index::{EdgeIndex, VertexIndex},
        primitives::lat_lon_to_unit,
    },
    topo::graph::{EdgeId, Graph, VertexId},
};
use eframe::egui;
use glam::{DMat3, DVec3};

pub const DEFAULT_SNAP_RADIUS_RAD: f64 = 0.0025; //default snap tolerance
pub const DEFAULT_SNAP_RADIUS_PX: f64 = 8.0; //pixel-based snap tolerance (egui points); the effective radius is max() of this (converted to radians) and the radian one

#[derive(Clone, Copy, Debug)]
pub struct SphereHit {
    pub point: DVec3,
}

//what the cursor is snapped to on the sphere, with priority vertex > edge > empty
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SnapTarget {
    Vertex(VertexId),
    Edge { id: EdgeId, point: DVec3 }, //point is the nearest location on the arc (where a split would land)
    Empty(DVec3),
}

//return nearest indexed vertex within snap_radius of point
pub fn pick_vertex(index: &VertexIndex, point: DVec3, snap_radius: f64) -> Option<VertexId> {
    index.nearest(point).filter(|&(_, dist)| dist <= snap_radius).map(|(id, _)| id)
}

//return what the cursor at point snaps to, following the vertex > edge > empty priority
pub fn resolve_snap(graph: &Graph, edges: &EdgeIndex, point: DVec3, snap_radius: f64) -> SnapTarget {
    if let Some(v) = pick_vertex(graph.vertex_index(), point, snap_radius) {
        return SnapTarget::Vertex(v);
    }
    if let Some((id, on_arc)) = edges.pick(graph, point, snap_radius) {
        return SnapTarget::Edge { id, point: on_arc };
    }
    SnapTarget::Empty(point)
}

//the viewport's current view, so picking can invert whichever projection is active
pub enum ViewRef<'a> {
    Globe(&'a Camera),
    Flat(&'a Camera2D),
}

//map the cursor to a point on the unit sphere through the active view's projection
pub fn cursor_to_surface(cursor_in_rect: egui::Pos2, rect: egui::Rect, view: &ViewRef) -> Option<SphereHit> {
    match view {
        ViewRef::Globe(camera) => cursor_to_sphere(cursor_in_rect, rect, camera),
        ViewRef::Flat(camera) => cursor_to_map(cursor_in_rect, rect, camera),
    }
}

//invert the orthographic map window: cursor -> map (lon, y) -> (lon, lat) -> unit vector
//None above/below the map; longitude wraps, so any horizontal position is on the map
fn cursor_to_map(cursor_in_rect: egui::Pos2, rect: egui::Rect, camera: &Camera2D) -> Option<SphereHit> {
    let width = rect.width() as f64;
    let height = rect.height() as f64;
    if width <= 0.0 || height <= 0.0 {
        return None;
    }
    let aspect = width / height;
    let cx = (cursor_in_rect.x - rect.min.x) as f64; //0 == left
    let cy = (cursor_in_rect.y - rect.min.y) as f64; //0 == top
    let ndc_x = 2.0 * cx / width - 1.0; //[0, width] -> [-1, 1]
    let ndc_y = 1.0 - 2.0 * cy / height; //[0, height] -> [1, -1]
    let lon = camera.center_lon + ndc_x * camera.height * aspect / 2.0;
    let y = camera.center_y + ndc_y * camera.height / 2.0;
    if y.abs() > camera.projection.y_limit(camera.params) {
        return None;
    }
    Some(SphereHit {
        point: lat_lon_to_unit(camera.projection.y_to_lat(y, camera.params), lon),
    })
}

//construct a ray from the cursor and intersect it with the sphere
fn cursor_to_sphere(cursor_in_rect: egui::Pos2, rect: egui::Rect, camera: &Camera) -> Option<SphereHit> {
    let width = rect.width() as f64;
    let height = rect.height() as f64;
    if width <= 0.0 || height <= 0.0 {
        return None;
    }
    let aspect = width / height;
    //cursor position inside rectangle
    let cx = (cursor_in_rect.x - rect.min.x) as f64; //0 == left
    let cy = (cursor_in_rect.y - rect.min.y) as f64; //0 == top
    let ndc_x = 2.0 * cx / width - 1.0; //[0, width] -> [-1, 1]
    let ndc_y = 1.0 - 2.0 * cy / height; //[0, height] -> [1, -1]

    let h = (camera.fov_y_rad / 2.0).tan(); //view frustum half-height
    let dir_cam = DVec3::new(ndc_x * h * aspect, ndc_y * h, -1.0); //ray direction relative to the camera

    let view = camera.view(); //world -> camera transformation matrix
    let view_rot = DMat3::from_cols(view.x_axis.truncate(), view.y_axis.truncate(), view.z_axis.truncate()); //extract only the rotation
    let dir_world = view_rot.transpose() * dir_cam; //camera -> world; inversion == transposition for pure rotation
    let dir = dir_world.normalize();

    let origin = camera.eye(); //camera position (ray = origin + dir)

    //solve the second-degree polinomial we get by substituting the ray into the sphere: t^2 + 2b·t + c = 0
    let b = dir.dot(origin);
    let c = origin.dot(origin) - 1.0;
    let disc = b * b - c; //discriminant
    if disc < 0.0 {
        return None; //ray misses the sphere
    }
    let t = -b - disc.sqrt(); //minus to get the closest hit
    debug_assert!(
        t > 0.0,
        "Sphere is behind the camera: eye should be outside the unit sphere and aimed at the origin"
    );
    if t <= 0.0 {
        return None;
    }
    let point = (origin + dir * t).normalize(); //coordinates of intersection point
    Some(SphereHit { point })
}

//angular radius (radians on the sphere) subtended by a screen-space circle of "pixels" points around the cursor
//returns None when the cursor isn't over the sphere. samples the four axis-aligned offsets and takes the largest angular displacement
pub fn pixel_radius_to_rad(cursor_in_rect: egui::Pos2, rect: egui::Rect, view: &ViewRef, pixels: f64) -> Option<f64> {
    let center = cursor_to_surface(cursor_in_rect, rect, view)?.point;
    let mut max_ang = 0.0_f64;
    for (dx, dy) in [(pixels, 0.0), (-pixels, 0.0), (0.0, pixels), (0.0, -pixels)] {
        let offset = egui::pos2(cursor_in_rect.x + dx as f32, cursor_in_rect.y + dy as f32);
        if let Some(hit) = cursor_to_surface(offset, rect, view) {
            let ang = center.cross(hit.point).length().atan2(center.dot(hit.point)); //atan2 for precision near 0
            max_ang = max_ang.max(ang);
        }
    }
    (max_ang > 0.0).then_some(max_ang)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::render::flat::{Projection, ProjectionParams};
    use crate::sphere::primitives::lat_lon_to_unit;
    use std::f64::consts::PI;

    fn rect_100() -> egui::Rect {
        egui::Rect::from_min_size(egui::pos2(0.0, 0.0), egui::vec2(100.0, 100.0))
    }

    #[test]
    fn center_hits_front_pole() {
        let camera = Camera::default();
        let hit = cursor_to_surface(egui::pos2(50.0, 50.0), rect_100(), &ViewRef::Globe(&camera)).expect("center should hit");
        let expected = camera.eye().normalize();
        assert!((hit.point - expected).length() < 1e-9, "expected {expected:?}, got {:?}", hit.point);
    }

    #[test]
    fn pixel_radius_grows_when_zoomed_out() {
        let mut camera = Camera::default();
        let near = pixel_radius_to_rad(egui::pos2(50.0, 50.0), rect_100(), &ViewRef::Globe(&camera), 8.0).expect("center hits the sphere");
        camera.distance *= 1.6; //zoom out -> a pixel spans more of the sphere
        let far = pixel_radius_to_rad(egui::pos2(50.0, 50.0), rect_100(), &ViewRef::Globe(&camera), 8.0).expect("center hits the sphere");
        assert!(far > near, "zooming out should widen the pixel snap radius ({near} -> {far})");
        assert!(near > 0.0);
    }

    #[test]
    fn pixel_radius_off_globe_is_none() {
        let camera = Camera::default();
        assert!(pixel_radius_to_rad(egui::pos2(0.0, 0.0), rect_100(), &ViewRef::Globe(&camera), 8.0).is_none());
    }

    #[test]
    fn far_corner_misses() {
        let camera = Camera::default();
        assert!(cursor_to_surface(egui::pos2(0.0, 0.0), rect_100(), &ViewRef::Globe(&camera)).is_none());
        assert!(cursor_to_surface(egui::pos2(99.0, 99.0), rect_100(), &ViewRef::Globe(&camera)).is_none());
    }

    #[test]
    fn flat_center_hits_camera_center() {
        let camera = Camera2D {
            center_lon: 0.4,
            center_y: -0.2,
            height: 1.0,
            ..Camera2D::default()
        };
        let hit = cursor_to_surface(egui::pos2(50.0, 50.0), rect_100(), &ViewRef::Flat(&camera)).expect("center is on the map");
        let expected = lat_lon_to_unit(-0.2, 0.4);
        assert!((hit.point - expected).length() < 1e-9, "expected {expected:?}, got {:?}", hit.point);
    }

    #[test]
    fn mercator_center_inverts_to_latitude() {
        //in Mercator the camera's center_y is a projected coordinate, not a latitude
        let center_y = Projection::Mercator.lat_to_y(0.5, ProjectionParams::default());
        let camera = Camera2D {
            center_lon: 0.4,
            center_y,
            height: 0.2,
            projection: Projection::Mercator,
            params: ProjectionParams::default(),
        };
        let hit = cursor_to_surface(egui::pos2(50.0, 50.0), rect_100(), &ViewRef::Flat(&camera)).expect("center is on the map");
        let expected = lat_lon_to_unit(0.5, 0.4);
        assert!((hit.point - expected).length() < 1e-9, "expected {expected:?}, got {:?}", hit.point);
        //above the Mercator map edge there is no surface
        let off = Camera2D {
            center_y: Projection::Mercator.y_limit(ProjectionParams::default()) + 0.05,
            height: 0.01,
            ..camera
        };
        assert!(cursor_to_surface(egui::pos2(50.0, 50.0), rect_100(), &ViewRef::Flat(&off)).is_none());
    }

    #[test]
    fn flat_letterbox_is_off_globe() {
        //full map height in a square viewport: the window spans lat +-PI/2 exactly, lon +-PI/2 only
        let camera = Camera2D {
            height: PI,
            ..Camera2D::default()
        };
        //top edge maps to lat = PI/2: still on the map
        assert!(cursor_to_surface(egui::pos2(50.0, 0.0), rect_100(), &ViewRef::Flat(&camera)).is_some());
        //zoomed out past the map, the window's top-left corner lies outside it
        let zoomed_out = Camera2D {
            height: 4.0,
            ..Camera2D::default()
        };
        assert!(cursor_to_surface(egui::pos2(1.0, 1.0), rect_100(), &ViewRef::Flat(&zoomed_out)).is_none());
    }

    #[test]
    fn flat_picking_wraps_across_the_seam() {
        let camera = Camera2D {
            center_lon: PI, //the antimeridian in the middle of the window
            height: 1.0,
            ..Camera2D::default()
        };
        //three quarters across: ndc_x = 0.5 -> lon = PI + 0.25, i.e. wrapped to -PI + 0.25
        let hit = cursor_to_surface(egui::pos2(75.0, 50.0), rect_100(), &ViewRef::Flat(&camera)).expect("east of the seam is on the map");
        let expected = lat_lon_to_unit(0.0, -PI + 0.25);
        assert!((hit.point - expected).length() < 1e-9, "expected {expected:?}, got {:?}", hit.point);
    }

    #[test]
    fn flat_pixel_radius_grows_when_zoomed_out() {
        let near_cam = Camera2D {
            height: 0.5,
            ..Camera2D::default()
        };
        let far_cam = Camera2D {
            height: 2.0,
            ..Camera2D::default()
        };
        let near = pixel_radius_to_rad(egui::pos2(50.0, 50.0), rect_100(), &ViewRef::Flat(&near_cam), 8.0).expect("center is on the map");
        let far = pixel_radius_to_rad(egui::pos2(50.0, 50.0), rect_100(), &ViewRef::Flat(&far_cam), 8.0).expect("center is on the map");
        assert!(far > near, "zooming out should widen the pixel snap radius ({near} -> {far})");
        assert!(near > 0.0);
    }

    #[test]
    fn flat_pixel_radius_is_latitude_correct() {
        //near the pole a horizontal pixel offset spans a tiny true angle; the vertical offset must dominate
        let camera = Camera2D {
            center_y: 1.48, //~84.8 deg
            height: 0.2,
            ..Camera2D::default()
        };
        let view = ViewRef::Flat(&camera);
        let r = pixel_radius_to_rad(egui::pos2(50.0, 50.0), rect_100(), &view, 8.0).expect("center is on the map");
        //vertical displacement: 8 px of a 100 px viewport spanning 0.2 rad
        let vertical = 8.0 / 100.0 * 0.2;
        assert!(
            (r - vertical).abs() < 1e-6,
            "expected the vertical offset {vertical} to dominate, got {r}"
        );
    }

    //build a graph + synced edge index with a single edge a-b near +X
    fn graph_with_one_edge() -> (Graph, EdgeIndex, VertexId, VertexId, EdgeId) {
        let mut g = Graph::new();
        let a = g.add_vertex(lat_lon_to_unit(0.0, -0.1));
        let b = g.add_vertex(lat_lon_to_unit(0.0, 0.1));
        let e = g.add_edge(a, b).unwrap();
        let mut ei = EdgeIndex::new();
        ei.rebuild(&g);
        (g, ei, a, b, e)
    }

    #[test]
    fn pick_vertex_respects_radius() {
        let (g, _, a, _, _) = graph_with_one_edge();
        assert_eq!(pick_vertex(g.vertex_index(), lat_lon_to_unit(0.005, -0.1), 0.05), Some(a));
        assert_eq!(pick_vertex(g.vertex_index(), lat_lon_to_unit(0.5, -0.1), 0.05), None);
    }

    #[test]
    fn resolve_snap_follows_priority() {
        let (g, ei, a, _, e) = graph_with_one_edge();
        //right on a vertex -> vertex wins even though the edge is also near
        assert_eq!(resolve_snap(&g, &ei, lat_lon_to_unit(0.0, -0.1), 0.05), SnapTarget::Vertex(a));
        //near the edge midpoint but away from both vertices -> edge
        match resolve_snap(&g, &ei, lat_lon_to_unit(0.01, 0.0), 0.05) {
            SnapTarget::Edge { id, point } => {
                assert_eq!(id, e);
                assert!(point.y.abs() < 1e-6, "edge snap point lies on the arc");
            }
            other => panic!("expected edge snap, got {other:?}"),
        }
        //far from everything -> empty at the queried point
        let far = lat_lon_to_unit(0.8, 0.0);
        assert_eq!(resolve_snap(&g, &ei, far, 0.05), SnapTarget::Empty(far));
    }
}
