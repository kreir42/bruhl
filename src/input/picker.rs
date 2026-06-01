use crate::{
    render::Camera,
    sphere::index::{EdgeIndex, VertexIndex},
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
pub fn resolve_snap(graph: &Graph, vertices: &VertexIndex, edges: &EdgeIndex, point: DVec3, snap_radius: f64) -> SnapTarget {
    if let Some(v) = pick_vertex(vertices, point, snap_radius) {
        return SnapTarget::Vertex(v);
    }
    if let Some((id, on_arc)) = edges.pick(graph, point, snap_radius) {
        return SnapTarget::Edge { id, point: on_arc };
    }
    SnapTarget::Empty(point)
}

//construct a ray from the cursor and intersect it with the sphere
pub fn cursor_to_sphere(cursor_in_rect: egui::Pos2, rect: egui::Rect, camera: &Camera) -> Option<SphereHit> {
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
pub fn pixel_radius_to_rad(cursor_in_rect: egui::Pos2, rect: egui::Rect, camera: &Camera, pixels: f64) -> Option<f64> {
    let center = cursor_to_sphere(cursor_in_rect, rect, camera)?.point;
    let mut max_ang = 0.0_f64;
    for (dx, dy) in [(pixels, 0.0), (-pixels, 0.0), (0.0, pixels), (0.0, -pixels)] {
        let offset = egui::pos2(cursor_in_rect.x + dx as f32, cursor_in_rect.y + dy as f32);
        if let Some(hit) = cursor_to_sphere(offset, rect, camera) {
            let ang = center.cross(hit.point).length().atan2(center.dot(hit.point)); //atan2 for precision near 0
            max_ang = max_ang.max(ang);
        }
    }
    (max_ang > 0.0).then_some(max_ang)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sphere::primitives::lat_lon_to_unit;

    fn rect_100() -> egui::Rect {
        egui::Rect::from_min_size(egui::pos2(0.0, 0.0), egui::vec2(100.0, 100.0))
    }

    #[test]
    fn center_hits_front_pole() {
        let camera = Camera::default();
        let hit = cursor_to_sphere(egui::pos2(50.0, 50.0), rect_100(), &camera).expect("center should hit");
        let expected = camera.eye().normalize();
        assert!((hit.point - expected).length() < 1e-9, "expected {expected:?}, got {:?}", hit.point);
    }

    #[test]
    fn pixel_radius_grows_when_zoomed_out() {
        let mut camera = Camera::default();
        let near = pixel_radius_to_rad(egui::pos2(50.0, 50.0), rect_100(), &camera, 8.0).expect("center hits the sphere");
        camera.distance *= 1.6; //zoom out -> a pixel spans more of the sphere
        let far = pixel_radius_to_rad(egui::pos2(50.0, 50.0), rect_100(), &camera, 8.0).expect("center hits the sphere");
        assert!(far > near, "zooming out should widen the pixel snap radius ({near} -> {far})");
        assert!(near > 0.0);
    }

    #[test]
    fn pixel_radius_off_globe_is_none() {
        let camera = Camera::default();
        assert!(pixel_radius_to_rad(egui::pos2(0.0, 0.0), rect_100(), &camera, 8.0).is_none());
    }

    #[test]
    fn far_corner_misses() {
        let camera = Camera::default();
        assert!(cursor_to_sphere(egui::pos2(0.0, 0.0), rect_100(), &camera).is_none());
        assert!(cursor_to_sphere(egui::pos2(99.0, 99.0), rect_100(), &camera).is_none());
    }

    //build a graph + synced indices with a single edge a-b near +X
    fn graph_with_one_edge() -> (Graph, VertexIndex, EdgeIndex, VertexId, VertexId, EdgeId) {
        let mut g = Graph::new();
        let a = g.add_vertex(lat_lon_to_unit(0.0, -0.1));
        let b = g.add_vertex(lat_lon_to_unit(0.0, 0.1));
        let e = g.add_edge(a, b).unwrap();
        let mut vi = VertexIndex::new();
        vi.insert(a, g.vertex_position(a));
        vi.insert(b, g.vertex_position(b));
        let mut ei = EdgeIndex::new();
        ei.rebuild(&g);
        (g, vi, ei, a, b, e)
    }

    #[test]
    fn pick_vertex_respects_radius() {
        let (_, vi, _, a, _, _) = graph_with_one_edge();
        assert_eq!(pick_vertex(&vi, lat_lon_to_unit(0.005, -0.1), 0.05), Some(a));
        assert_eq!(pick_vertex(&vi, lat_lon_to_unit(0.5, -0.1), 0.05), None);
    }

    #[test]
    fn resolve_snap_follows_priority() {
        let (g, vi, ei, a, _, e) = graph_with_one_edge();
        //right on a vertex -> vertex wins even though the edge is also near
        assert_eq!(resolve_snap(&g, &vi, &ei, lat_lon_to_unit(0.0, -0.1), 0.05), SnapTarget::Vertex(a));
        //near the edge midpoint but away from both vertices -> edge
        match resolve_snap(&g, &vi, &ei, lat_lon_to_unit(0.01, 0.0), 0.05) {
            SnapTarget::Edge { id, point } => {
                assert_eq!(id, e);
                assert!(point.y.abs() < 1e-6, "edge snap point lies on the arc");
            }
            other => panic!("expected edge snap, got {other:?}"),
        }
        //far from everything -> empty at the queried point
        let far = lat_lon_to_unit(0.8, 0.0);
        assert_eq!(resolve_snap(&g, &vi, &ei, far, 0.05), SnapTarget::Empty(far));
    }
}
