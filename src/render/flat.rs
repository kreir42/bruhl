use crate::sphere::primitives::unit_to_lat_lon;
use glam::{DMat4, DVec2, DVec3, Mat4};
use std::f64::consts::{FRAC_PI_2, PI, TAU};

//flat map space convention: x = lon in [-PI, PI], y = lat in [-PI/2, PI/2], z = 0

pub const MIN_HEIGHT_2D: f64 = 0.01; //deepest zoom: visible vertical span in radians
pub const MAX_HEIGHT_2D: f64 = 4.0; //equirectangular: whole map visible with margin even at narrow aspects

//Mercator clamps the poles (y->infinity) at a max latitude. y_max = PI gives a square [-PI, PI]^2 world, matching the equirectangular [-PI, PI] x [-PI/2, PI/2] convention; the whole map then fits at aspect <= 1 under the "cap visible width at one period" rule. MERCATOR_MAX_LAT ~= 85.05 deg.
pub const MERCATOR_Y_MAX: f64 = PI;

//longitude offsets at which flat line/sprite geometry is duplicated, so a view window centered anywhere (the visible width is capped at one full period by Camera2D::clamp) always finds the wrapped copy; TODO avoid having to emit 3x vertices to GPU
pub const WRAP_OFFSETS: [f64; 3] = [-TAU, 0.0, TAU];

//a 2D flat-map projection of the sphere; the projection math lives here as methods (mirrored by render/projection.wgsl on the GPU)
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Projection {
    #[default]
    Equirectangular,
    Mercator,
}

//which view the central viewport uses: the 3D globe or a flat map in some projection
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum View {
    #[default]
    Globe,
    Flat(Projection),
}

impl View {
    //the WGSL "mode" uniform consumed by projection.wgsl
    pub fn shader_mode(self) -> u32 {
        match self {
            View::Globe => 0,
            View::Flat(Projection::Equirectangular) => 1,
            View::Flat(Projection::Mercator) => 2,
        }
    }
}

//maximum latitude shown by the Mercator map (y = MERCATOR_Y_MAX); poles are at infinity
pub fn mercator_max_lat() -> f64 {
    MERCATOR_Y_MAX.sinh().atan()
}

impl Projection {
    //latitude -> flat map y. equirectangular is the identity; Mercator is asinh(tan(lat)) = ln(tan(PI/4 + lat/2))
    pub fn lat_to_y(self, lat: f64) -> f64 {
        match self {
            Projection::Mercator => lat.tan().asinh(),
            Projection::Equirectangular => lat,
        }
    }

    //flat map y -> latitude, the inverse of lat_to_y. Mercator uses the Gudermannian atan(sinh(y)), see https://en.wikipedia.org/wiki/Gudermannian_function
    pub fn y_to_lat(self, y: f64) -> f64 {
        match self {
            Projection::Mercator => y.sinh().atan(),
            Projection::Equirectangular => y,
        }
    }

    //the map's top/bottom edge in y
    pub fn y_limit(self) -> f64 {
        match self {
            Projection::Mercator => MERCATOR_Y_MAX,
            Projection::Equirectangular => FRAC_PI_2,
        }
    }

    //deepest zoom-out (largest visible vertical span)
    pub fn max_height(self) -> f64 {
        match self {
            Projection::Mercator => TAU, //the full square world is 2*PI tall
            Projection::Equirectangular => MAX_HEIGHT_2D,
        }
    }

    //unit vector -> map-plane position; poles get lon = 0 (convention)
    pub fn unit_to_map(self, p: DVec3) -> DVec2 {
        let (lat, lon) = unit_to_lat_lon(p);
        DVec2::new(lon, self.lat_to_y(lat))
    }

    //project the short chord a->b to the map plane, splitting it at lon = +-PI when it crosses the antimeridian
    //the crossing latitude comes from linearly interpolating the 3D chord to the z = 0, x < 0 half-plane; chords from arc_densify are <~0.07 rad, so the lerp error is below pixel size
    pub fn split_chord(self, a: DVec3, b: DVec3) -> FlatChord {
        let ma = self.unit_to_map(a);
        let mb = self.unit_to_map(b);
        if (ma.x - mb.x).abs() <= PI {
            return FlatChord::One([ma, mb]);
        }
        //the seam (z = 0, x < 0) separates the endpoints: interpolate the chord to z = 0 for the crossing latitude
        let t = if (a.z - b.z).abs() > f64::EPSILON { a.z / (a.z - b.z) } else { 0.5 };
        let crossing = (a + (b - a) * t).normalize();
        let y_c = self.lat_to_y(unit_to_lat_lon(crossing).0);
        let seam_a = PI.copysign(ma.x); //the seam endpoint on a's side: +PI or -PI matching a's longitude sign
        FlatChord::Two([ma, DVec2::new(seam_a, y_c)], [DVec2::new(-seam_a, y_c), mb])
    }
}

//2D map camera: a pan center plus the visible vertical span, all in flat map space (x = lon, y = lat_to_y(lat))
#[derive(Clone, Copy, Debug)]
pub struct Camera2D {
    pub center_lon: f64,        //radians
    pub center_y: f64,          //map y (== latitude in equirectangular); see lat_to_y
    pub height: f64,            //visible vertical span in map-y units
    pub projection: Projection, //which flat projection the y axis is expressed in
}

impl Default for Camera2D {
    fn default() -> Self {
        Self {
            center_lon: 0.0,
            center_y: 0.0,
            height: PI, //the full latitude range fits; the whole map fits at aspect >= 2
            projection: Projection::Equirectangular,
        }
    }
}

impl Camera2D {
    //map space -> clip space: an orthographic window of "height" map-y units centered on (center_lon, center_y)
    pub fn view_proj(&self, aspect: f64) -> DMat4 {
        let half_h = self.height / 2.0;
        let half_w = half_h * aspect;
        DMat4::orthographic_rh(
            self.center_lon - half_w,
            self.center_lon + half_w,
            self.center_y - half_h,
            self.center_y + half_h,
            -1.0,
            1.0,
        )
    }

    //f32 version of view_proj() for wgpu
    pub fn view_proj_f32(&self, aspect: f64) -> Mat4 {
        let m = self.view_proj(aspect);
        Mat4::from_cols_array(&m.to_cols_array().map(|v| v as f32))
    }

    //keep the pan center on the map and the zoom in range: the vertical center clamps to the projection's map edge, longitude wraps, and the visible width is capped at one full period so no feature can show up twice
    pub fn clamp(&mut self, aspect: f64) {
        self.center_lon = (self.center_lon + PI).rem_euclid(TAU) - PI;
        let y_limit = self.projection.y_limit();
        self.center_y = self.center_y.clamp(-y_limit, y_limit);
        let proj_max = self.projection.max_height();
        let max_height = if aspect > 0.0 { proj_max.min(TAU / aspect) } else { proj_max };
        self.height = self.height.clamp(MIN_HEIGHT_2D, max_height.max(MIN_HEIGHT_2D));
    }
}

//a densified chord projected to the map plane: one segment, or two when it crosses the antimeridian
pub enum FlatChord {
    One([DVec2; 2]),
    Two([DVec2; 2], [DVec2; 2]),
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
            center_y: -10.0,
            height: 100.0,
            ..Camera2D::default()
        };
        cam.clamp(1.0);
        //longitude wraps to the equivalent angle in [-PI, PI) instead of clamping
        assert!((cam.center_lon - (10.0 - 2.0 * TAU)).abs() < 1e-12, "10 rad wraps to {}", cam.center_lon);
        assert_eq!(cam.center_y, -FRAC_PI_2);
        assert_eq!(cam.height, MAX_HEIGHT_2D); //at aspect 1, TAU/aspect > MAX_HEIGHT_2D
        cam.height = 0.0;
        cam.clamp(1.0);
        assert_eq!(cam.height, MIN_HEIGHT_2D);
    }

    #[test]
    fn shader_mode_matches_wgsl_contract() {
        //projection.wgsl's "mode" mapping
        assert_eq!(View::Globe.shader_mode(), 0);
        assert_eq!(View::Flat(Projection::Equirectangular).shader_mode(), 1);
        assert_eq!(View::Flat(Projection::Mercator).shader_mode(), 2);
    }

    #[test]
    fn mercator_clamp_uses_taller_world() {
        let mut cam = Camera2D {
            center_y: -10.0,
            height: 100.0,
            projection: Projection::Mercator,
            ..Camera2D::default()
        };
        cam.clamp(1.0);
        assert_eq!(cam.center_y, -MERCATOR_Y_MAX); //the Mercator map edge, not PI/2
        //at aspect 1 the one-period cap (TAU) is the whole 2*PI-tall square world
        assert!((cam.height - TAU).abs() < 1e-12, "height capped at TAU: {}", cam.height);
    }

    #[test]
    fn lat_y_round_trip() {
        for proj in [Projection::Equirectangular, Projection::Mercator] {
            for &lat in &[-1.2_f64, -0.3, 0.0, 0.7, 1.3] {
                let y = proj.lat_to_y(lat);
                assert!((proj.y_to_lat(y) - lat).abs() < 1e-12, "round trip {proj:?} lat {lat}");
            }
        }
        //equirectangular is the identity; Mercator stretches toward the poles
        assert_eq!(Projection::Equirectangular.lat_to_y(0.5), 0.5);
        assert!(Projection::Mercator.lat_to_y(1.0) > 1.0);
        //the map edge maps to the chosen max latitude
        assert!((Projection::Mercator.lat_to_y(mercator_max_lat()) - MERCATOR_Y_MAX).abs() < 1e-9);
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
        match Projection::Equirectangular.split_chord(a, b) {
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
        match Projection::Equirectangular.split_chord(a, b) {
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
    fn mercator_seam_crossing_uses_projected_y() {
        let a = lat_lon_to_unit(0.6, PI - 0.02);
        let b = lat_lon_to_unit(0.62, -(PI - 0.03));
        match Projection::Mercator.split_chord(a, b) {
            FlatChord::Two([_, sa1], [sb0, _]) => {
                assert_eq!(sa1.x, PI);
                assert_eq!(sb0.x, -PI);
                //the seam y is the Mercator-projected crossing latitude (> the raw latitude near 0.6)
                assert_eq!(sa1.y, sb0.y);
                let lat_c = Projection::Mercator.y_to_lat(sa1.y);
                assert!(lat_c > 0.6 && lat_c < 0.62, "crossing latitude between the endpoints: {lat_c}");
                assert!(sa1.y > lat_c, "Mercator stretches the seam y above the raw latitude");
            }
            FlatChord::One(_) => panic!("antimeridian chord must split"),
        }
    }

    #[test]
    fn pole_adjacent_chord_on_front_side_does_not_split() {
        let a = lat_lon_to_unit(FRAC_PI_2 - 1e-4, 0.01);
        let b = lat_lon_to_unit(FRAC_PI_2 - 1e-4, -0.01);
        assert!(matches!(Projection::Equirectangular.split_chord(a, b), FlatChord::One(_)));
    }
}
