use crate::render::Camera;
use eframe::egui;
use glam::{DMat3, DVec3};

#[derive(Clone, Copy, Debug)]
pub struct SphereHit {
    pub point: DVec3,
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

#[cfg(test)]
mod tests {
    use super::*;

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
    fn far_corner_misses() {
        let camera = Camera::default();
        assert!(cursor_to_sphere(egui::pos2(0.0, 0.0), rect_100(), &camera).is_none());
        assert!(cursor_to_sphere(egui::pos2(99.0, 99.0), rect_100(), &camera).is_none());
    }
}
