use crate::sphere::primitives::{spherical_distance, unit_to_lat_lon};
use glam::{DMat4, DVec2, DVec3, Mat4};
use serde::{Deserialize, Serialize};
use std::f64::consts::{FRAC_PI_2, PI, TAU};

//flat map space convention: x = lon in [-PI, PI], y = lat in [-PI/2, PI/2], z = 0

pub(crate) const MIN_HEIGHT_2D: f64 = 0.01; //deepest zoom: visible vertical span in radians
pub(crate) const MAX_HEIGHT_2D: f64 = 4.0; //equirectangular: whole map visible with margin even at narrow aspects

//Mercator clamps the poles (y->infinity) at a max latitude. y_max = PI gives a square [-PI, PI]^2 world, matching the equirectangular [-PI, PI] x [-PI/2, PI/2] convention; the whole map then fits at aspect <= 1 under the "cap visible width at one period" rule. MERCATOR_MAX_LAT ~= 85.05 deg.
pub(crate) const MERCATOR_Y_MAX: f64 = PI;

pub(crate) const WRAP_OFFSETS: [f64; 3] = [-TAU, 0.0, TAU]; //longitude offsets at which flat geometry is duplicated, so a view window centered anywhere (the visible width is capped at one full period by Camera2D::clamp) always finds the wrapped copy. used only by the graticule

pub(crate) const FLAT_RENDER_MAX_DEV: f64 = 5e-6; //max chord deviation, in map-plane units, when tessellating a flat-view arc (see Projection::densify_for_map); TODO derive from others
const FLAT_DENSIFY_MAX_DEPTH: u32 = 24; //cap the bisection depth so an arc through/near a pole can't recurse without bound

//a 2D flat-map projection of the sphere; the projection math lives here as methods (mirrored by render/projection.wgsl on the GPU). also the source-image projection in BackgroundConfig
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default, Serialize, Deserialize)]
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

//maximum latitude shown by the Mercator map (y = MERCATOR_Y_MAX) at the default setting. poles are at infinity
pub fn mercator_max_lat() -> f64 {
    MERCATOR_Y_MAX.sinh().atan()
}

//per-projection parameters the user can tune; held alongside the active projection so each projection keeps its own value across view switches
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ProjectionParams {
    pub mercator_max_lat: f64,      //latitude of the Mercator map's top/bottom edge in radians
    pub equirect_std_parallel: f64, //equirectangular standard parallel φ1, radians; 0 = Plate Carrée
}

impl Default for ProjectionParams {
    fn default() -> Self {
        Self {
            mercator_max_lat: mercator_max_lat(),
            equirect_std_parallel: 0.0,
        }
    }
}

impl ProjectionParams {
    //the Mercator map's edge in map-y: y = asinh(tan(max_lat)); the poles sit beyond it at infinity
    pub(crate) fn mercator_edge_y(self) -> f64 {
        self.mercator_max_lat.tan().asinh()
    }

    //equirectangular y-scale for the standard parallel φ1: map-y = lat / cos(φ1). keeps x = lon in [-PI, PI] while giving the 2cos(φ1):1 map shape
    pub(crate) fn equirect_scale(self) -> f64 {
        1.0 / self.equirect_std_parallel.cos()
    }

    //the scalar the analytic-sphere shaders read as proj_param (see projection.wgsl flat_half_height): Mercator map edge, or equirectangular y-scale
    pub(crate) fn shader_param(self, proj: Projection) -> f32 {
        match proj {
            Projection::Mercator => self.mercator_edge_y() as f32,
            Projection::Equirectangular => self.equirect_scale() as f32,
        }
    }
}

impl Projection {
    //latitude -> flat map y. equirectangular scales by the standard parallel; Mercator is asinh(tan(lat)) = ln(tan(PI/4 + lat/2))
    pub(crate) fn lat_to_y(self, lat: f64, params: ProjectionParams) -> f64 {
        match self {
            Projection::Mercator => lat.tan().asinh(),
            Projection::Equirectangular => lat * params.equirect_scale(),
        }
    }

    //flat map y -> latitude, the inverse of lat_to_y. Mercator uses the Gudermannian atan(sinh(y)), see https://en.wikipedia.org/wiki/Gudermannian_function
    pub(crate) fn y_to_lat(self, y: f64, params: ProjectionParams) -> f64 {
        match self {
            Projection::Mercator => y.sinh().atan(),
            Projection::Equirectangular => y / params.equirect_scale(),
        }
    }

    //return the local vertical map scale d(map-y)/d(lat) at the given latitude: the equirectangular y-scale, or sec(lat) for Mercator. used to convert between a flat "height" and a geographic vertical span
    pub(crate) fn map_y_per_lat(self, lat: f64, params: ProjectionParams) -> f64 {
        match self {
            Projection::Mercator => 1.0 / lat.cos(),
            Projection::Equirectangular => params.equirect_scale(),
        }
    }

    //the map's top/bottom edge in y
    pub(crate) fn y_limit(self, params: ProjectionParams) -> f64 {
        match self {
            Projection::Mercator => params.mercator_edge_y(),
            Projection::Equirectangular => FRAC_PI_2 * params.equirect_scale(),
        }
    }

    //deepest zoom-out (largest visible vertical span)
    pub(crate) fn max_height(self, params: ProjectionParams) -> f64 {
        match self {
            Projection::Mercator => 2.0 * params.mercator_edge_y(), //the full square world is twice the edge tall
            Projection::Equirectangular => MAX_HEIGHT_2D * params.equirect_scale(),
        }
    }

    //unit vector -> map-plane position; poles get lon = 0 (convention)
    pub(crate) fn unit_to_map(self, p: DVec3, params: ProjectionParams) -> DVec2 {
        let (lat, lon) = unit_to_lat_lon(p);
        DVec2::new(lon, self.lat_to_y(lat, params))
    }

    //project the short chord a->b to the map plane, splitting it at lon = +-PI when it crosses the antimeridian
    //the crossing latitude comes from linearly interpolating the 3D chord to the z = 0, x < 0 half-plane; chords from arc_densify are <~0.07 rad, so the lerp error is below pixel size
    pub(crate) fn split_chord(self, a: DVec3, b: DVec3, params: ProjectionParams) -> FlatChord {
        let ma = self.unit_to_map(a, params);
        let mb = self.unit_to_map(b, params);
        if (ma.x - mb.x).abs() <= PI {
            return FlatChord::One([ma, mb]);
        }
        //the seam (z = 0, x < 0) separates the endpoints: interpolate the chord to z = 0 for the crossing latitude
        let t = if (a.z - b.z).abs() > f64::EPSILON { a.z / (a.z - b.z) } else { 0.5 };
        let crossing = (a + (b - a) * t).normalize();
        let y_c = self.lat_to_y(unit_to_lat_lon(crossing).0, params);
        let seam_a = PI.copysign(ma.x); //the seam endpoint on a's side: +PI or -PI matching a's longitude sign
        FlatChord::Two([ma, DVec2::new(seam_a, y_c)], [DVec2::new(-seam_a, y_c), mb])
    }

    //densify the great-circle arc a->b for the flat map: returns ordered sphere points whose projected polyline stays within max_map_dev (map-plane units) of the true projected arc
    pub(crate) fn densify_for_map(self, a: DVec3, b: DVec3, max_map_dev: f64, max_sagitta: f64, params: ProjectionParams) -> Vec<DVec3> {
        let mut out = vec![a];
        self.densify_map_recurse(a, b, max_map_dev, max_sagitta, FLAT_DENSIFY_MAX_DEPTH, params, &mut out);
        out.push(b);
        out
    }

    #[allow(clippy::too_many_arguments)]
    fn densify_map_recurse(self, a: DVec3, b: DVec3, max_map_dev: f64, max_sagitta: f64, depth: u32, params: ProjectionParams, out: &mut Vec<DVec3>) {
        let ma = self.unit_to_map(a, params);
        let mut mb = self.unit_to_map(b, params);
        let mid = (a + b).normalize(); //slerp midpoint, same as arc_densify
        let mut m_mid = self.unit_to_map(mid, params);
        //unwrap longitude onto a's branch so a seam crossing doesn't read as a huge x deviation
        if (ma.x - mb.x).abs() > PI {
            mb.x -= TAU.copysign(mb.x - ma.x);
        }
        if (ma.x - m_mid.x).abs() > PI {
            m_mid.x -= TAU.copysign(m_mid.x - ma.x);
        }
        let map_dev = (m_mid - (ma + mb) * 0.5).length();
        let d = spherical_distance(a, b);
        let sagitta = 1.0 - (d * 0.5).cos();
        if depth == 0 || (map_dev <= max_map_dev && sagitta <= max_sagitta) {
            return;
        }
        self.densify_map_recurse(a, mid, max_map_dev, max_sagitta, depth - 1, params, out);
        out.push(mid);
        self.densify_map_recurse(mid, b, max_map_dev, max_sagitta, depth - 1, params, out);
    }
}

//2D map camera: a pan center plus the visible vertical span, all in flat map space (x = lon, y = lat_to_y(lat))
#[derive(Clone, Copy, Debug)]
pub struct Camera2D {
    pub center_lon: f64,          //radians
    pub center_y: f64,            //map y (== latitude in equirectangular); see lat_to_y
    pub height: f64,              //visible vertical span in map-y units
    pub projection: Projection,   //which flat projection the y axis is expressed in
    pub params: ProjectionParams, //per-projection tunables
}

impl Default for Camera2D {
    fn default() -> Self {
        Self {
            center_lon: 0.0,
            center_y: 0.0,
            height: PI, //the full latitude range fits; the whole map fits at aspect >= 2
            projection: Projection::Equirectangular,
            params: ProjectionParams::default(),
        }
    }
}

impl Camera2D {
    //map space -> clip space: an orthographic window of "height" map-y units centered on (center_lon, center_y)
    pub(crate) fn view_proj(&self, aspect: f64) -> DMat4 {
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
    pub(crate) fn view_proj_f32(&self, aspect: f64) -> Mat4 {
        let m = self.view_proj(aspect);
        Mat4::from_cols_array(&m.to_cols_array().map(|v| v as f32))
    }

    //return the sphere point under the screen center, as (lat, lon)
    pub fn center_lat_lon(&self) -> (f64, f64) {
        (self.projection.y_to_lat(self.center_y, self.params), self.center_lon)
    }

    //visible vertical span at the screen center, in radians of latitude (the shared zoom metric): height is in map-y units, divided by the local map-y-per-lat scale at the center
    pub fn angular_span(&self) -> f64 {
        let (lat, _) = self.center_lat_lon();
        self.height / self.projection.map_y_per_lat(lat, self.params)
    }

    //center the screen on (lat, lon) at the given vertical span (radians of latitude), expressed in the current projection
    pub fn set_anchor(&mut self, lat: f64, lon: f64, span: f64) {
        self.center_lon = lon;
        self.center_y = self.projection.lat_to_y(lat, self.params);
        self.height = span * self.projection.map_y_per_lat(lat, self.params);
    }

    //keep the pan center on the map and the zoom in range: the vertical center clamps to the projection's map edge, longitude wraps, and the visible width is capped at one full period so no feature can show up twice
    pub fn clamp(&mut self, aspect: f64) {
        self.center_lon = (self.center_lon + PI).rem_euclid(TAU) - PI;
        let y_limit = self.projection.y_limit(self.params);
        self.center_y = self.center_y.clamp(-y_limit, y_limit);
        let proj_max = self.projection.max_height(self.params);
        let max_height = if aspect > 0.0 { proj_max.min(TAU / aspect) } else { proj_max };
        self.height = self.height.clamp(MIN_HEIGHT_2D, max_height.max(MIN_HEIGHT_2D));
    }
}

//a densified chord projected to the map plane: one segment, or two when it crosses the antimeridian
pub(crate) enum FlatChord {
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
        //the Mercator map edge (default ~= MERCATOR_Y_MAX), not PI/2; the default edge is derived through a transcendental round-trip
        assert!(
            (cam.center_y + MERCATOR_Y_MAX).abs() < 1e-12,
            "clamped to the Mercator edge: {}",
            cam.center_y
        );
        //at aspect 1 the one-period cap (TAU) is the whole 2*PI-tall square world
        assert!((cam.height - TAU).abs() < 1e-12, "height capped at TAU: {}", cam.height);
    }

    #[test]
    fn lat_y_round_trip() {
        let p = ProjectionParams::default();
        for proj in [Projection::Equirectangular, Projection::Mercator] {
            for &lat in &[-1.2_f64, -0.3, 0.0, 0.7, 1.3] {
                let y = proj.lat_to_y(lat, p);
                assert!((proj.y_to_lat(y, p) - lat).abs() < 1e-12, "round trip {proj:?} lat {lat}");
            }
        }
        //equirectangular at the default (Plate Carrée) is the identity; Mercator stretches toward the poles
        assert_eq!(Projection::Equirectangular.lat_to_y(0.5, p), 0.5);
        assert!(Projection::Mercator.lat_to_y(1.0, p) > 1.0);
        //the map edge maps to the chosen max latitude
        assert!((Projection::Mercator.lat_to_y(mercator_max_lat(), p) - MERCATOR_Y_MAX).abs() < 1e-9);
    }

    #[test]
    fn equirect_standard_parallel_scales_y() {
        //standard parallel φ1 scales map-y by 1/cos(φ1); φ1 = 0 is Plate Carrée (identity)
        let phi1 = 60.0_f64.to_radians();
        let p = ProjectionParams {
            equirect_std_parallel: phi1,
            ..ProjectionParams::default()
        };
        let s = 1.0 / phi1.cos();
        assert!((s - 2.0).abs() < 1e-12, "1/cos(60°) = 2");
        assert!((Projection::Equirectangular.lat_to_y(0.5, p) - 0.5 * s).abs() < 1e-12);
        //round trip survives the scale
        let y = Projection::Equirectangular.lat_to_y(0.7, p);
        assert!((Projection::Equirectangular.y_to_lat(y, p) - 0.7).abs() < 1e-12);
        //Mercator ignores the equirectangular parameter
        assert_eq!(
            Projection::Mercator.lat_to_y(0.5, p),
            Projection::Mercator.lat_to_y(0.5, ProjectionParams::default())
        );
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
        match Projection::Equirectangular.split_chord(a, b, ProjectionParams::default()) {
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
        match Projection::Equirectangular.split_chord(a, b, ProjectionParams::default()) {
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
        match Projection::Mercator.split_chord(a, b, ProjectionParams::default()) {
            FlatChord::Two([_, sa1], [sb0, _]) => {
                assert_eq!(sa1.x, PI);
                assert_eq!(sb0.x, -PI);
                //the seam y is the Mercator-projected crossing latitude (> the raw latitude near 0.6)
                assert_eq!(sa1.y, sb0.y);
                let lat_c = Projection::Mercator.y_to_lat(sa1.y, ProjectionParams::default());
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
        assert!(matches!(
            Projection::Equirectangular.split_chord(a, b, ProjectionParams::default()),
            FlatChord::One(_)
        ));
    }

    //helper: largest map-plane deviation of the densified polyline from the true projected arc, sampled densely along the slerp arc. mirrors the unwrap logic so a seam crossing isn't read as deviation.
    fn max_projected_deviation(proj: Projection, poly: &[DVec3]) -> f64 {
        let dist_to_seg = |p: DVec2, a: DVec2, b: DVec2| {
            let ab = b - a;
            let t = if ab.length_squared() > 0.0 {
                ((p - a).dot(ab) / ab.length_squared()).clamp(0.0, 1.0)
            } else {
                0.0
            };
            (p - (a + ab * t)).length()
        };
        let params = ProjectionParams::default();
        let mut worst = 0.0_f64;
        for seg in poly.windows(2) {
            let ma = proj.unit_to_map(seg[0], params);
            let mut mb = proj.unit_to_map(seg[1], params);
            //bring both endpoints onto a shared longitude branch
            if (ma.x - mb.x).abs() > PI {
                mb.x -= TAU.copysign(mb.x - ma.x);
            }
            for k in 1..16 {
                let t = k as f64 / 16.0;
                let p = (seg[0] + (seg[1] - seg[0]) * t).normalize(); //slerp sample (normalized lerp is on the great circle)
                let mut mp = proj.unit_to_map(p, params);
                if (ma.x - mp.x).abs() > PI {
                    mp.x -= TAU.copysign(mp.x - ma.x);
                }
                worst = worst.max(dist_to_seg(mp, ma, mb));
            }
        }
        worst
    }

    #[test]
    fn polar_arc_densifies_within_tolerance() {
        //a short arc near the north pole, where the lat->y map curves most
        let a = lat_lon_to_unit(1.45, -0.2);
        let b = lat_lon_to_unit(1.45, 0.2);
        for proj in [Projection::Equirectangular, Projection::Mercator] {
            let poly = proj.densify_for_map(
                a,
                b,
                FLAT_RENDER_MAX_DEV,
                5e-4, //arcs::RENDER_MAX_DEV
                ProjectionParams::default(),
            );
            assert!(
                poly.len() > 2,
                "{proj:?}: a curving polar arc must add interior points, got {}",
                poly.len()
            );
            let dev = max_projected_deviation(proj, &poly);
            assert!(dev <= FLAT_RENDER_MAX_DEV * 1.5, "{proj:?}: projected deviation {dev} exceeds tolerance");
        }
    }

    #[test]
    fn equatorial_equirectangular_arc_stays_coarse() {
        //a long arc along the equator projects to a straight horizontal line, so it should barely subdivide
        let a = lat_lon_to_unit(0.0, -0.5);
        let b = lat_lon_to_unit(0.0, 0.5);
        let poly = Projection::Equirectangular.densify_for_map(
            a,
            b,
            FLAT_RENDER_MAX_DEV,
            5e-4, //arcs::RENDER_MAX_DEV
            ProjectionParams::default(),
        );
        //only the 3D-sagitta cap drives subdivision here, not projection curvature
        assert!(poly.len() < 40, "equatorial arc over-tessellated: {} points", poly.len());
    }

    #[test]
    fn seam_crossing_polar_arc_emits_only_short_segments() {
        let a = lat_lon_to_unit(1.4, PI - 0.05);
        let b = lat_lon_to_unit(1.4, -(PI - 0.05));
        let poly = Projection::Equirectangular.densify_for_map(
            a,
            b,
            FLAT_RENDER_MAX_DEV,
            5e-4, //arcs::RENDER_MAX_DEV
            ProjectionParams::default(),
        );
        for seg in poly.windows(2) {
            match Projection::Equirectangular.split_chord(seg[0], seg[1], ProjectionParams::default()) {
                FlatChord::One([p, q]) => assert!((p.x - q.x).abs() < PI, "segment streaks across the map"),
                FlatChord::Two([p0, p1], [q0, q1]) => {
                    assert!(
                        (p0.x - p1.x).abs() < PI && (q0.x - q1.x).abs() < PI,
                        "seam-split segment streaks across the map"
                    );
                }
            }
        }
    }

    #[test]
    fn anchor_round_trip_each_projection() {
        for proj in [Projection::Equirectangular, Projection::Mercator] {
            let mut cam = Camera2D {
                projection: proj,
                ..Camera2D::default()
            };
            let (lat, lon, span) = (0.6, -0.9, 0.3);
            cam.set_anchor(lat, lon, span);
            let (rlat, rlon) = cam.center_lat_lon();
            assert!((rlat - lat).abs() < 1e-12, "{proj:?} lat");
            assert!((rlon - lon).abs() < 1e-12, "{proj:?} lon");
            assert!((cam.angular_span() - span).abs() < 1e-12, "{proj:?} span");
        }
    }

    #[test]
    fn span_to_height_uses_projection_scale() {
        let span = 0.5;
        //at the equator both projections express a span as the same height (map-y == lat locally)
        for proj in [Projection::Equirectangular, Projection::Mercator] {
            let mut cam = Camera2D {
                projection: proj,
                ..Camera2D::default()
            };
            cam.set_anchor(0.0, 0.0, span);
            assert!((cam.height - span).abs() < 1e-12, "{proj:?} at equator");
        }
        //off the equator Mercator inflates the height by sec(lat); equirectangular does not
        let lat = 1.0;
        let mut merc = Camera2D {
            projection: Projection::Mercator,
            ..Camera2D::default()
        };
        merc.set_anchor(lat, 0.0, span);
        assert!((merc.height - span / lat.cos()).abs() < 1e-12);
        let mut equi = Camera2D::default();
        equi.set_anchor(lat, 0.0, span);
        assert!((equi.height - span).abs() < 1e-12);
    }

    //an anchor read from the globe camera, applied to each flat camera, reproduces the same center and zoom (and back)
    #[test]
    fn cross_camera_anchor_transfer() {
        use crate::render::camera::Camera;
        let globe = Camera {
            yaw: 0.5,
            pitch: 0.4,
            distance: 2.2,
            ..Camera::default()
        };
        let (glat, glon) = globe.center_lat_lon();
        let gspan = globe.angular_span();
        for proj in [Projection::Equirectangular, Projection::Mercator] {
            let mut flat = Camera2D {
                projection: proj,
                ..Camera2D::default()
            };
            flat.set_anchor(glat, glon, gspan);
            let (flat_lat, flat_lon) = flat.center_lat_lon();
            assert!((flat_lat - glat).abs() < 1e-12, "{proj:?} lat");
            assert!((flat_lon - glon).abs() < 1e-12, "{proj:?} lon");
            assert!((flat.angular_span() - gspan).abs() < 1e-12, "{proj:?} span");
            //and back onto the globe (within the in-range band)
            let mut back = Camera::default();
            back.set_anchor(flat_lat, flat_lon, flat.angular_span());
            let (blat, blon) = back.center_lat_lon();
            assert!((blat - glat).abs() < 1e-9 && (blon - glon).abs() < 1e-9);
            assert!((back.angular_span() - gspan).abs() < 1e-9);
        }
    }
}
