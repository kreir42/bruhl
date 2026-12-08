use glam::dcamera::rh::{proj::directx, view};
use glam::{DMat4, DVec3, Mat4, Vec3};

///The deepest any view zooms, as the angular span it shows (radians; 6.4 km on the Earth). There a GPU unit vector's f32 rounding (6e-8) is under a tenth of a pixel at 1200 pixels tall.
pub const MIN_SPAN: f64 = 1e-3;
const DEEPEST_SPAN_EPSILONS: f64 = 25.0; //a map's deepest zoom shows this many of its minimum feature size top to bottom: its smallest features about 50 pixels across at 1200 pixels tall, enough to read and edit them

///The deepest zoom for a map of minimum feature size epsilon (radians, Map::epsilon), as Viewport::min_span takes it.
pub fn deepest_span(epsilon: f64) -> f64 {
    (DEEPEST_SPAN_EPSILONS * epsilon).max(MIN_SPAN)
}

pub const MAX_DISTANCE: f64 = 5.0;
pub const PITCH_LIMIT: f64 = std::f64::consts::FRAC_PI_2 - 0.01; //short of the poles, where the camera would flip

///The globe's orbit camera, looking at the sphere's center from outside it. At yaw 0 and pitch 0 the eye sits over (lat 0, lon 0), so the view's center is at lat = pitch, lon = -yaw.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Camera {
    ///Radians; a positive yaw turns the eye west, so the surface appears to turn east.
    pub yaw: f64,
    ///Radians; a positive pitch raises the eye north.
    pub pitch: f64,
    ///The eye's distance from the sphere's center, in sphere radii.
    pub distance: f64,
    ///Vertical field of view, radians.
    pub fov_y_rad: f64,
    ///Near clipping plane distance.
    pub near: f64,
    ///Far clipping plane distance.
    pub far: f64,
}

impl Default for Camera {
    fn default() -> Self {
        Self {
            yaw: 0.0,
            pitch: 0.0,
            distance: 3.0,
            fov_y_rad: 45.0_f64.to_radians(),
            near: 0.1, //projection() brings it closer when the eye is nearer the surface than twice this
            far: 7.0,  //past the sphere's far side from MAX_DISTANCE
        }
    }
}

//at yaw = 0, pitch = 0 the eye sits on +X; positive yaw turns it toward +Z (90° W), positive pitch toward +Y
impl Camera {
    //the eye's position
    #[doc(hidden)]
    pub fn eye(&self) -> DVec3 {
        let cp = self.pitch.cos();
        let sp = self.pitch.sin();
        let cy = self.yaw.cos();
        let sy = self.yaw.sin();
        DVec3::new(self.distance * cp * cy, self.distance * sp, self.distance * cp * sy)
    }

    //world -> camera space transformation matrix
    #[doc(hidden)]
    pub fn view(&self) -> DMat4 {
        view::look_at_mat4(self.eye(), DVec3::ZERO, DVec3::Y)
    }

    //camera -> clip space transformation matrix
    #[doc(hidden)]
    pub fn projection(&self, aspect: f64) -> DMat4 {
        //nothing is depth-tested, so the near plane only has to stay short of the surface, which at the deepest zoom is about a thousandth from the eye
        directx::perspective(self.fov_y_rad, aspect, self.near.min(0.5 * (self.distance - 1.0)), self.far)
    }

    //projection() * view() in f32, for the GPU
    #[doc(hidden)]
    pub fn view_proj_f32(&self, aspect: f64) -> Mat4 {
        let m = self.projection(aspect) * self.view();
        Mat4::from_cols_array(&m.to_cols_array().map(|v| v as f32))
    }

    //eye() in f32, for the GPU
    #[doc(hidden)]
    pub fn eye_f32(&self) -> Vec3 {
        self.eye().as_vec3()
    }

    //the sphere point under the screen center, as (lat, lon)
    #[doc(hidden)]
    pub fn center_lat_lon(&self) -> (f64, f64) {
        (self.pitch, -self.yaw)
    }

    //visible vertical span at the screen center, in radians of latitude (the shared zoom metric): the surface point sits at distance-1 from the eye, subtending 2*(distance-1)*tan(fov/2)
    #[doc(hidden)]
    pub fn angular_span(&self) -> f64 {
        2.0 * (self.distance - 1.0).max(0.0) * (self.fov_y_rad * 0.5).tan()
    }

    //center the screen on (lat, lon) at the given vertical span (radians of latitude); pitch is clamped to its orbit range and the span to MIN_SPAN and MAX_DISTANCE's
    #[doc(hidden)]
    pub fn set_anchor(&mut self, lat: f64, lon: f64, span: f64) {
        self.pitch = lat.clamp(-PITCH_LIMIT, PITCH_LIMIT);
        self.yaw = -lon;
        self.distance = self.distance_for(span.max(MIN_SPAN)).min(MAX_DISTANCE);
    }

    //the eye's distance from the sphere center that shows the span
    fn distance_for(&self, span: f64) -> f64 {
        1.0 + span / (2.0 * (self.fov_y_rad * 0.5).tan())
    }

    //keep the eye between the deepest zoom and MAX_DISTANCE, for a camera whose distance was set directly
    #[doc(hidden)]
    pub fn clamp(&mut self) {
        self.distance = self.distance.clamp(self.distance_for(MIN_SPAN), MAX_DISTANCE);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sphere::primitives::lat_lon_to_unit;
    use std::f64::consts::FRAC_PI_2;

    //center_lat_lon must be the lat/lon of the sphere point under the screen center, i.e. eye().normalize()
    #[test]
    fn center_lat_lon_matches_eye() {
        let cam = Camera {
            yaw: 0.7,
            pitch: -0.3,
            ..Camera::default()
        };
        let (lat, lon) = cam.center_lat_lon();
        let from_eye = cam.eye().normalize();
        let from_latlon = lat_lon_to_unit(lat, lon);
        assert!((from_eye - from_latlon).length() < 1e-12, "{from_eye:?} vs {from_latlon:?}");
    }

    #[test]
    fn default_span_matches_formula() {
        let cam = Camera::default();
        let expected = 2.0 * (cam.distance - 1.0) * (cam.fov_y_rad * 0.5).tan();
        assert!((cam.angular_span() - expected).abs() < 1e-15);
    }

    //set_anchor then read back round-trips when the values are within the orbit ranges
    #[test]
    fn anchor_round_trip_in_range() {
        let mut cam = Camera::default();
        let (lat, lon, span) = (0.4, -1.1, 1.0); //distance ~= 2.2, well inside [1.15, 5.0]
        cam.set_anchor(lat, lon, span);
        let (rlat, rlon) = cam.center_lat_lon();
        assert!((rlat - lat).abs() < 1e-12);
        assert!((rlon - lon).abs() < 1e-12);
        assert!((cam.angular_span() - span).abs() < 1e-12);
    }

    #[test]
    fn anchor_clamps_pitch_and_distance() {
        let mut cam = Camera::default();
        cam.set_anchor(FRAC_PI_2, 0.0, 100.0); //past the pole, absurd zoom-out
        assert!(cam.pitch <= PITCH_LIMIT && cam.pitch >= -PITCH_LIMIT);
        assert!(cam.distance <= MAX_DISTANCE);
        cam.set_anchor(0.0, 0.0, 1e-6); //absurd zoom-in
        assert!((cam.angular_span() - MIN_SPAN).abs() < 1e-12);
    }
}
