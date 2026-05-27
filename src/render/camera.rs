use glam::{DMat4, DVec3, Mat4, Vec3};

#[derive(Clone, Copy, Debug)]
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

//At yaw = 0, pitch = 0 the eye sits on +X, so the initial view is centered on (lat = 0, lon = 0).
//Positive yaw rotates the eye toward +Z=90 deg west, so the visible surface appears to rotate eastward.
//Positive `pitch` raises the eye toward `+Y` (above the equator).
impl Camera {
    //returns camera position with respect to the sphere
    pub fn eye(&self) -> DVec3 {
        let cp = self.pitch.cos();
        let sp = self.pitch.sin();
        let cy = self.yaw.cos();
        let sy = self.yaw.sin();
        DVec3::new(self.distance * cp * cy, self.distance * sp, self.distance * cp * sy)
    }

    //world -> camera space transformation matrix
    pub fn view(&self) -> DMat4 {
        DMat4::look_at_rh(self.eye(), DVec3::ZERO, DVec3::Y)
    }

    //camera -> clip space transformation matrix
    pub fn projection(&self, aspect: f64) -> DMat4 {
        DMat4::perspective_rh(self.fov_y_rad, aspect, self.near, self.far)
    }

    //f32 version of view() for wgpu
    pub fn view_proj_f32(&self, aspect: f64) -> Mat4 {
        let m = self.projection(aspect) * self.view();
        Mat4::from_cols_array(&m.to_cols_array().map(|v| v as f32))
    }

    //f32 version of eye() for wgpu
    pub fn eye_f32(&self) -> Vec3 {
        self.eye().as_vec3()
    }
}
