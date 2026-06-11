use crate::sphere::primitives::unit_to_lat_lon;
use glam::{DMat4, DVec2, DVec3, Mat4};
use std::f64::consts::{FRAC_PI_2, PI, TAU};

//flat map space convention: x = lon in [-PI, PI], y = lat in [-PI/2, PI/2], z = 0

pub const MIN_HEIGHT_2D: f64 = 0.01; //deepest zoom: visible vertical span in radians
pub const MAX_HEIGHT_2D: f64 = 4.0; //whole map visible with margin even at narrow aspects

//longitude offsets at which flat line/sprite geometry is duplicated, so a view window centered anywhere (the visible width is capped at one full period by Camera2D::clamp) always finds the wrapped copy; TODO avoid having to emit 3x vertices to GPU
pub const WRAP_OFFSETS: [f64; 3] = [-TAU, 0.0, TAU];

//which projection the central viewport uses
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum ViewProjection {
    #[default]
    Globe,
    Equirectangular,
    //TODO Mercator, others
}

//2D map camera: a pan center plus the visible vertical span
#[derive(Clone, Copy, Debug)]
pub struct Camera2D {
    pub center_lon: f64, //radians
    pub center_lat: f64, //radians
    pub height: f64,     //visible vertical span in radians
}

impl Default for Camera2D {
    fn default() -> Self {
        Self {
            center_lon: 0.0,
            center_lat: 0.0,
            height: PI, //the full latitude range fits; the whole map fits at aspect >= 2
        }
    }
}

impl Camera2D {
    //map space -> clip space: an orthographic window of "height" radians centered on (center_lon, center_lat)
    pub fn view_proj(&self, aspect: f64) -> DMat4 {
        let half_h = self.height / 2.0;
        let half_w = half_h * aspect;
        DMat4::orthographic_rh(
            self.center_lon - half_w,
            self.center_lon + half_w,
            self.center_lat - half_h,
            self.center_lat + half_h,
            -1.0,
            1.0,
        )
    }

    //f32 version of view_proj() for wgpu
    pub fn view_proj_f32(&self, aspect: f64) -> Mat4 {
        let m = self.view_proj(aspect);
        Mat4::from_cols_array(&m.to_cols_array().map(|v| v as f32))
    }

    //keep the pan center on the map and the zoom in range: latitude clamps, longitude wraps, and the visible width is capped at one full period so no feature can show up twice
    pub fn clamp(&mut self, aspect: f64) {
        self.center_lon = (self.center_lon + PI).rem_euclid(TAU) - PI;
        self.center_lat = self.center_lat.clamp(-FRAC_PI_2, FRAC_PI_2);
        let max_height = if aspect > 0.0 { MAX_HEIGHT_2D.min(TAU / aspect) } else { MAX_HEIGHT_2D };
        self.height = self.height.clamp(MIN_HEIGHT_2D, max_height.max(MIN_HEIGHT_2D));
    }
}

//unit vector -> map-plane position; poles get lon = 0 (convention)
pub fn unit_to_map(p: DVec3) -> DVec2 {
    let (lat, lon) = unit_to_lat_lon(p);
    DVec2::new(lon, lat)
}

//a densified chord projected to the map plane: one segment, or two when it crosses the antimeridian
pub enum FlatChord {
    One([DVec2; 2]),
    Two([DVec2; 2], [DVec2; 2]),
}

//project the short chord a->b to the map plane, splitting it at lon = +-PI when it crosses the antimeridian
//the crossing latitude comes from linearly interpolating the 3D chord to the z = 0, x < 0 half-plane; chords from arc_densify are <~0.07 rad, so the lerp error is below pixel size
pub fn split_chord(a: DVec3, b: DVec3) -> FlatChord {
    let ma = unit_to_map(a);
    let mb = unit_to_map(b);
    if (ma.x - mb.x).abs() <= PI {
        return FlatChord::One([ma, mb]);
    }
    //the seam (z = 0, x < 0) separates the endpoints: interpolate the chord to z = 0 for the crossing latitude
    let t = if (a.z - b.z).abs() > f64::EPSILON { a.z / (a.z - b.z) } else { 0.5 };
    let crossing = (a + (b - a) * t).normalize();
    let lat_c = unit_to_lat_lon(crossing).0;
    let seam_a = PI.copysign(ma.x); //the seam endpoint on a's side: +PI or -PI matching a's longitude sign
    FlatChord::Two([ma, DVec2::new(seam_a, lat_c)], [DVec2::new(-seam_a, lat_c), mb])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sphere::primitives::lat_lon_to_unit;
    use glam::DVec4;

    #[test]
    fn view_proj_maps_window_corners_to_ndc() {
        let cam = Camera2D::default();
        let aspect = 2.0;
        let m = cam.view_proj(aspect);
        //center -> NDC origin
        let c = m * DVec4::new(0.0, 0.0, 0.0, 1.0);
        assert!(c.x.abs() < 1e-12 && c.y.abs() < 1e-12);
        //window corner (+half_w, +half_h) -> NDC (1, 1)
        let corner = m * DVec4::new(PI, FRAC_PI_2, 0.0, 1.0);
        assert!((corner.x - 1.0).abs() < 1e-12 && (corner.y - 1.0).abs() < 1e-12);
        assert!(
            (corner.w - 1.0).abs() < 1e-12,
            "orthographic w must be 1 so pixel-sized sprites keep their size"
        );
    }

    #[test]
    fn clamp_bounds_center_and_height() {
        let mut cam = Camera2D {
            center_lon: 10.0,
            center_lat: -10.0,
            height: 100.0,
        };
        cam.clamp(1.0);
        //longitude wraps to the equivalent angle in [-PI, PI) instead of clamping
        assert!((cam.center_lon - (10.0 - 2.0 * TAU)).abs() < 1e-12, "10 rad wraps to {}", cam.center_lon);
        assert_eq!(cam.center_lat, -FRAC_PI_2);
        assert_eq!(cam.height, MAX_HEIGHT_2D); //at aspect 1, TAU/aspect > MAX_HEIGHT_2D
        cam.height = 0.0;
        cam.clamp(1.0);
        assert_eq!(cam.height, MIN_HEIGHT_2D);
    }

    //TODO: eventually remove this test and allow for wider zoom
    #[test]
    fn clamp_caps_visible_width_at_one_period() {
        let mut cam = Camera2D {
            height: MAX_HEIGHT_2D,
            ..Camera2D::default()
        };
        cam.clamp(4.0); //wide viewport: full MAX_HEIGHT_2D would show the map repeated
        assert!((cam.height - TAU / 4.0).abs() < 1e-12, "width capped at TAU: height {}", cam.height);
        assert!((cam.height * 4.0 - TAU).abs() < 1e-9);
    }

    #[test]
    fn chord_away_from_seam_is_one_segment() {
        let a = lat_lon_to_unit(0.1, -0.02);
        let b = lat_lon_to_unit(0.2, 0.03);
        match split_chord(a, b) {
            FlatChord::One([ma, mb]) => {
                assert!((ma.x - -0.02).abs() < 1e-12 && (ma.y - 0.1).abs() < 1e-12);
                assert!((mb.x - 0.03).abs() < 1e-12 && (mb.y - 0.2).abs() < 1e-12);
            }
            FlatChord::Two(..) => panic!("prime-meridian chord must not split"),
        }
    }

    #[test]
    fn seam_crossing_chord_splits_at_antimeridian() {
        let a = lat_lon_to_unit(0.3, PI - 0.02);
        let b = lat_lon_to_unit(0.32, -(PI - 0.03));
        match split_chord(a, b) {
            FlatChord::Two([sa0, sa1], [sb0, sb1]) => {
                //segments end/start exactly at the seam, on each endpoint's side
                assert_eq!(sa1.x, PI);
                assert_eq!(sb0.x, -PI);
                //both seam points share the crossing latitude, between the endpoint latitudes
                assert_eq!(sa1.y, sb0.y);
                assert!(sa1.y > 0.3 && sa1.y < 0.32);
                //no segment spans more than PI in longitude
                assert!((sa0.x - sa1.x).abs() < PI);
                assert!((sb0.x - sb1.x).abs() < PI);
            }
            FlatChord::One(_) => panic!("antimeridian chord must split"),
        }
    }

    #[test]
    fn pole_adjacent_chord_on_front_side_does_not_split() {
        let a = lat_lon_to_unit(FRAC_PI_2 - 1e-4, 0.01);
        let b = lat_lon_to_unit(FRAC_PI_2 - 1e-4, -0.01);
        assert!(matches!(split_chord(a, b), FlatChord::One(_)));
    }
}
