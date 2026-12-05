use glam::dcamera::rh::{proj::directx, view};
use glam::{DMat4, DVec3, Mat4, Vec3};

pub const MIN_DISTANCE: f64 = 1.15;
pub const MAX_DISTANCE: f64 = 5.0;
pub const PITCH_LIMIT: f64 = std::f64::consts::FRAC_PI_2 - 0.01; //to avoid gimbal flip

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Camera {
    pub yaw: f64,
    pub pitch: f64,
    pub distance: f64, //from the sphere center
    pub fov_y_rad: f64,
    pub near: f64, //near clipping plane distance
    pub far: f64,  //far clipping plane distance
}

impl Default for Camera {
    fn default() -> Self {
        Self {
            yaw: 0.0,
            pitch: 0.0,
            distance: 3.0,
            fov_y_rad: 45.0_f64.to_radians(),
            near: 0.1, //MIN_DISTANCE - 1.0 = 0.15
            far: 7.0,  //MAX_DISTANCE + 1.0 = 6.0
        }
    }
}

//at yaw = 0, pitch = 0 the eye sits on +X, so the initial view is centered on (lat = 0, lon = 0)
//positive yaw rotates the eye toward +Z=90 deg west, so the visible surface appears to rotate eastward
//positive pitch raises the eye toward +Y (above the equator)
impl Camera {
    //returns camera position with respect to the sphere
    pub(crate) fn eye(&self) -> DVec3 {
        let cp = self.pitch.cos();
        let sp = self.pitch.sin();
        let cy = self.yaw.cos();
        let sy = self.yaw.sin();
        DVec3::new(self.distance * cp * cy, self.distance * sp, self.distance * cp * sy)
    }

    //world -> camera space transformation matrix
    pub(crate) fn view(&self) -> DMat4 {
        view::look_at_mat4(self.eye(), DVec3::ZERO, DVec3::Y)
    }

    //camera -> clip space transformation matrix
    pub(crate) fn projection(&self, aspect: f64) -> DMat4 {
        directx::perspective(self.fov_y_rad, aspect, self.near, self.far)
    }

    //f32 version of view() for wgpu
    pub(crate) fn view_proj_f32(&self, aspect: f64) -> Mat4 {
        let m = self.projection(aspect) * self.view();
        Mat4::from_cols_array(&m.to_cols_array().map(|v| v as f32))
    }

    //f32 version of eye() for wgpu
    pub(crate) fn eye_f32(&self) -> Vec3 {
        self.eye().as_vec3()
    }

    //return the sphere point under the screen center, as (lat, lon): eye().normalize() inverted through the coordinate convention gives lat = pitch, lon = -yaw
    pub(crate) fn center_lat_lon(&self) -> (f64, f64) {
        (self.pitch, -self.yaw)
    }

    //visible vertical span at the screen center, in radians of latitude (the shared zoom metric): the surface point sits at distance-1 from the eye, subtending 2*(distance-1)*tan(fov/2)
    pub(crate) fn angular_span(&self) -> f64 {
        2.0 * (self.distance - 1.0).max(0.0) * (self.fov_y_rad * 0.5).tan()
    }

    //center the screen on (lat, lon) at the given vertical span (radians of latitude); pitch and distance are clamped to their orbit ranges
    pub(crate) fn set_anchor(&mut self, lat: f64, lon: f64, span: f64) {
        self.pitch = lat.clamp(-PITCH_LIMIT, PITCH_LIMIT);
        self.yaw = -lon;
        self.distance = (1.0 + span / (2.0 * (self.fov_y_rad * 0.5).tan())).clamp(MIN_DISTANCE, MAX_DISTANCE);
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
        assert!(cam.distance >= MIN_DISTANCE);
    }
}
