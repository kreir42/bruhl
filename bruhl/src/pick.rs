use crate::{
    render::{Camera, Camera2D, Projection, View, Viewport},
    sphere::primitives::lat_lon_to_unit,
};
use glam::{DMat3, DVec3, Vec2};

//a viewport rectangle in logical points
#[derive(Clone, Copy, Debug)]
pub struct Rect {
    pub min: Vec2,
    pub size: Vec2,
}

impl Rect {
    pub fn width(&self) -> f32 {
        self.size.x
    }
    pub fn height(&self) -> f32 {
        self.size.y
    }
}

#[derive(Clone, Copy, Debug)]
pub struct SphereHit {
    pub point: DVec3,
}

//map the cursor to a point on the unit sphere through the active view's projection
pub fn cursor_to_surface(cursor_in_rect: Vec2, rect: Rect, viewport: &Viewport) -> Option<SphereHit> {
    match viewport.view {
        View::Globe => cursor_to_sphere(cursor_in_rect, rect, &viewport.globe),
        View::Flat(proj) => cursor_to_map(cursor_in_rect, rect, &viewport.flat, proj),
    }
}

//invert the orthographic map window: cursor -> map (lon, y) -> (lon, lat) -> unit vector
//None above/below the map. longitude wraps, so any horizontal position is on the map
fn cursor_to_map(cursor_in_rect: Vec2, rect: Rect, camera: &Camera2D, proj: Projection) -> Option<SphereHit> {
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
    if y.abs() > proj.y_limit(camera.params) {
        return None;
    }
    Some(SphereHit {
        point: lat_lon_to_unit(proj.y_to_lat(y, camera.params), lon),
    })
}

//construct a ray from the cursor and intersect it with the sphere
fn cursor_to_sphere(cursor_in_rect: Vec2, rect: Rect, camera: &Camera) -> Option<SphereHit> {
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
pub fn pixel_radius_to_rad(cursor_in_rect: Vec2, rect: Rect, viewport: &Viewport, pixels: f64) -> Option<f64> {
    let center = cursor_to_surface(cursor_in_rect, rect, viewport)?.point;
    let mut max_ang = 0.0_f64;
    for (dx, dy) in [(pixels, 0.0), (-pixels, 0.0), (0.0, pixels), (0.0, -pixels)] {
        let offset = Vec2::new(cursor_in_rect.x + dx as f32, cursor_in_rect.y + dy as f32);
        if let Some(hit) = cursor_to_surface(offset, rect, viewport) {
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
    use crate::{Projection, ProjectionParams};
    use std::f64::consts::PI;

    fn rect_100() -> Rect {
        Rect {
            min: Vec2::ZERO,
            size: Vec2::new(100.0, 100.0),
        }
    }

    #[test]
    fn center_hits_front_pole() {
        let camera = Camera::default();
        let hit = cursor_to_surface(Vec2::new(50.0, 50.0), rect_100(), &Viewport::globe(camera)).expect("center should hit");
        let expected = camera.eye().normalize();
        assert!((hit.point - expected).length() < 1e-9, "expected {expected:?}, got {:?}", hit.point);
    }

    #[test]
    fn pixel_radius_grows_when_zoomed_out() {
        let mut camera = Camera::default();
        let near = pixel_radius_to_rad(Vec2::new(50.0, 50.0), rect_100(), &Viewport::globe(camera), 8.0).expect("center hits the sphere");
        camera.distance *= 1.6; //zoom out -> a pixel spans more of the sphere
        let far = pixel_radius_to_rad(Vec2::new(50.0, 50.0), rect_100(), &Viewport::globe(camera), 8.0).expect("center hits the sphere");
        assert!(far > near, "zooming out should widen the pixel snap radius ({near} -> {far})");
        assert!(near > 0.0);
    }

    #[test]
    fn pixel_radius_off_globe_is_none() {
        let camera = Camera::default();
        assert!(pixel_radius_to_rad(Vec2::new(0.0, 0.0), rect_100(), &Viewport::globe(camera), 8.0).is_none());
    }

    #[test]
    fn far_corner_misses() {
        let camera = Camera::default();
        assert!(cursor_to_surface(Vec2::new(0.0, 0.0), rect_100(), &Viewport::globe(camera)).is_none());
        assert!(cursor_to_surface(Vec2::new(99.0, 99.0), rect_100(), &Viewport::globe(camera)).is_none());
    }

    #[test]
    fn flat_center_hits_camera_center() {
        let camera = Camera2D {
            center_lon: 0.4,
            center_y: -0.2,
            height: 1.0,
            ..Camera2D::default()
        };
        let hit =
            cursor_to_surface(Vec2::new(50.0, 50.0), rect_100(), &Viewport::flat(camera, Projection::Equirectangular)).expect("center is on the map");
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
            params: ProjectionParams::default(),
        };
        let hit = cursor_to_surface(Vec2::new(50.0, 50.0), rect_100(), &Viewport::flat(camera, Projection::Mercator)).expect("center is on the map");
        let expected = lat_lon_to_unit(0.5, 0.4);
        assert!((hit.point - expected).length() < 1e-9, "expected {expected:?}, got {:?}", hit.point);
        //above the Mercator map edge there is no surface
        let off = Camera2D {
            center_y: Projection::Mercator.y_limit(ProjectionParams::default()) + 0.05,
            height: 0.01,
            ..camera
        };
        assert!(cursor_to_surface(Vec2::new(50.0, 50.0), rect_100(), &Viewport::flat(off, Projection::Mercator)).is_none());
    }

    #[test]
    fn flat_letterbox_is_off_globe() {
        //full map height in a square viewport: the window spans lat +-PI/2 exactly, lon +-PI/2 only
        let camera = Camera2D {
            height: PI,
            ..Camera2D::default()
        };
        //top edge maps to lat = PI/2: still on the map
        assert!(cursor_to_surface(Vec2::new(50.0, 0.0), rect_100(), &Viewport::flat(camera, Projection::Equirectangular)).is_some());
        //zoomed out past the map, the window's top-left corner lies outside it
        let zoomed_out = Camera2D {
            height: 4.0,
            ..Camera2D::default()
        };
        assert!(cursor_to_surface(Vec2::new(1.0, 1.0), rect_100(), &Viewport::flat(zoomed_out, Projection::Equirectangular)).is_none());
    }

    #[test]
    fn flat_picking_wraps_across_the_seam() {
        let camera = Camera2D {
            center_lon: PI, //the antimeridian in the middle of the window
            height: 1.0,
            ..Camera2D::default()
        };
        //three quarters across: ndc_x = 0.5 -> lon = PI + 0.25, i.e. wrapped to -PI + 0.25
        let hit = cursor_to_surface(Vec2::new(75.0, 50.0), rect_100(), &Viewport::flat(camera, Projection::Equirectangular))
            .expect("east of the seam is on the map");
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
        let near = pixel_radius_to_rad(
            Vec2::new(50.0, 50.0),
            rect_100(),
            &Viewport::flat(near_cam, Projection::Equirectangular),
            8.0,
        )
        .expect("center is on the map");
        let far = pixel_radius_to_rad(
            Vec2::new(50.0, 50.0),
            rect_100(),
            &Viewport::flat(far_cam, Projection::Equirectangular),
            8.0,
        )
        .expect("center is on the map");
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
        let view = Viewport::flat(camera, Projection::Equirectangular);
        let r = pixel_radius_to_rad(Vec2::new(50.0, 50.0), rect_100(), &view, 8.0).expect("center is on the map");
        //vertical displacement: 8 px of a 100 px viewport spanning 0.2 rad
        let vertical = 8.0 / 100.0 * 0.2;
        assert!(
            (r - vertical).abs() < 1e-6,
            "expected the vertical offset {vertical} to dominate, got {r}"
        );
    }
}
