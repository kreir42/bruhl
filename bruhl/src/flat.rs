use crate::{
    camera::MIN_SPAN,
    sphere::primitives::{lat_lon_to_unit, spherical_distance, unit_to_lat_lon},
};
use glam::dcamera::rh::proj::directx;
use glam::{DMat3, DMat4, DQuat, DVec2, DVec3, Mat4};
use serde::{Deserialize, Serialize};
use std::f64::consts::{FRAC_PI_2, PI, TAU};

//flat map space convention: on the cylindrical maps (equirectangular, Mercator) x = lon in [-PI, PI], y = lat_to_y(lat), z = 0; on the azimuthal map x, y are the disk's plane, in radians of great-circle distance from its center at the origin

pub const MAX_HEIGHT_2D: f64 = 4.0; //equirectangular: whole map visible with margin even at narrow aspects

//Mercator clamps the poles (y->infinity) at a max latitude. y_max = PI gives a square [-PI, PI]^2 world, matching the equirectangular [-PI, PI] x [-PI/2, PI/2] convention; the whole map then fits at aspect <= 1 under the "cap visible width at one period" rule. MERCATOR_MAX_LAT ~= 85.05 deg.
pub const MERCATOR_Y_MAX: f64 = PI;

//the azimuthal map's deepest zoom-out shows its whole disk, this much wider than the disk on the window's shorter side
const AZIMUTHAL_ZOOM_OUT_MARGIN: f64 = 1.1;
//longest map-plane step, in radians, a chord of a densified arc takes on the azimuthal map; longer, its ends lie on opposite sides of the antipode, which the map spreads round the whole rim
const AZIMUTHAL_MAX_CHORD: f64 = 1.0;
const AZIMUTHAL_RIM_BISECTIONS: u32 = 48; //halvings locating where a chord leaves the azimuthal disk, well below f64 resolution at a chord's length

pub const FLAT_RENDER_MAX_DEV: f64 = 5e-6; //max chord deviation, in map-plane units, when tessellating a flat-view arc (see Projection::densify_for_map): a few pixels at the deepest zoom, which only long arcs (a graticule, a route) come near; TODO derive from others
const FLAT_DENSIFY_MAX_DEPTH: u32 = 24; //cap the bisection depth so an arc through/near a pole can't recurse without bound

//a 2D flat-map projection of the sphere; the projection math lives here as methods (mirrored by bruhl_wgpu's projection.wgsl on the GPU). also the source-image projection in BackgroundConfig
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum Projection {
    #[default]
    Equirectangular,
    Mercator,
    //azimuthal equidistant about any center, at any rotation (see ProjectionParams): a point's distance and direction from the center are true on the map. a view projection only: a background image's is an ImageProjection
    AzimuthalEquidistant,
}

//which view the central viewport uses: the 3D globe or a flat map in some projection
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum View {
    #[default]
    Globe,
    Flat(Projection),
}

impl View {
    //whether the view is a flat map repeating every turn of longitude, which the passes draw twice, the copy one period over (see lines.wgsl)
    #[doc(hidden)]
    pub fn repeats(self) -> bool {
        matches!(self, View::Flat(proj) if proj.repeats())
    }

    //the WGSL "mode" uniform consumed by projection.wgsl
    #[doc(hidden)]
    pub fn shader_mode(self) -> u32 {
        match self {
            View::Globe => 0,
            View::Flat(Projection::Equirectangular) => 1,
            View::Flat(Projection::Mercator) => 2,
            View::Flat(Projection::AzimuthalEquidistant) => 3,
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
    #[doc(hidden)]
    pub azimuthal_rotation: DQuat, //turns the sphere into the azimuthal map's frame: its center to +Z, the map's up to +Y and its right to +X; set through set_azimuthal_frame
    pub azimuthal_max_dist: f64, //the azimuthal map's radius, radians of great-circle distance from its center; PI shows the whole sphere
}

impl Default for ProjectionParams {
    fn default() -> Self {
        Self {
            mercator_max_lat: mercator_max_lat(),
            equirect_std_parallel: 0.0,
            azimuthal_rotation: azimuthal_rotation(0.0, 0.0, 0.0),
            azimuthal_max_dist: PI,
        }
    }
}

//the azimuthal map's rotation (ProjectionParams::azimuthal_rotation) centered on (lat, lon) with the compass bearing (radians clockwise from north) pointing up
pub fn azimuthal_rotation(lat: f64, lon: f64, bearing: f64) -> DQuat {
    let center = lat_lon_to_unit(lat, lon);
    let north = azimuthal_north(center);
    let east = north.cross(center);
    let up = north * bearing.cos() + east * bearing.sin();
    DQuat::from_mat3(&DMat3::from_cols(up.cross(center), up, center).transpose())
}

//the unit tangent pointing north at center. a pole has no north, so there the one leaving along the prime meridian's continuation stands in, as a polar map holds lon 0 down at the north pole and up at the south
fn azimuthal_north(center: DVec3) -> DVec3 {
    (DVec3::Y - center * center.y).try_normalize().unwrap_or(DVec3::X * -center.y.signum())
}

//the azimuthal equidistant map in its frame: the point l at great-circle distance rho from the center (+Z) lands rho from the origin, along l's own direction in the plane. the antipode, which every direction reaches, takes +x
fn azimuthal_forward(l: DVec3) -> DVec2 {
    let s = l.truncate().length();
    let rho = s.atan2(l.z);
    if s > 0.0 { l.truncate() * (rho / s) } else { DVec2::new(rho, 0.0) }
}

//azimuthal_forward's inverse: the frame's unit point drawn at the map point m
fn azimuthal_inverse(m: DVec2) -> DVec3 {
    let rho = m.length();
    if rho > 0.0 {
        (m * (rho.sin() / rho)).extend(rho.cos())
    } else {
        DVec3::Z
    }
}

//how far the azimuthal map stretches across a circle rho from its center (its scale along the circle; along the radius it is true): rho / sin(rho), unbounded at the antipode
pub fn azimuthal_stretch(rho: f64) -> f64 {
    if rho >= PI {
        f64::INFINITY
    } else if rho < 1e-6 {
        1.0
    } else {
        rho / rho.sin()
    }
}

impl ProjectionParams {
    //the Mercator map's edge in map-y: y = asinh(tan(max_lat)); the poles sit beyond it at infinity
    #[doc(hidden)]
    pub fn mercator_edge_y(self) -> f64 {
        self.mercator_max_lat.tan().asinh()
    }

    //equirectangular y-scale for the standard parallel φ1: map-y = lat / cos(φ1). keeps x = lon in [-PI, PI] while giving the 2cos(φ1):1 map shape
    #[doc(hidden)]
    pub fn equirect_scale(self) -> f64 {
        1.0 / self.equirect_std_parallel.cos()
    }

    //the scalar the analytic-sphere shaders read as proj_param (see projection.wgsl flat_half_height): Mercator map edge, equirectangular y-scale, or the azimuthal map's radius
    #[doc(hidden)]
    pub fn shader_param(self, proj: Projection) -> f32 {
        match proj {
            Projection::Mercator => self.mercator_edge_y() as f32,
            Projection::Equirectangular => self.equirect_scale() as f32,
            Projection::AzimuthalEquidistant => self.azimuthal_max_dist as f32,
        }
    }

    //the azimuthal rotation as the shaders read it (proj_rot): the quaternion's (x, y, z, w)
    #[doc(hidden)]
    pub fn shader_rotation(self) -> [f32; 4] {
        self.azimuthal_rotation.as_quat().to_array()
    }

    //the sphere point at the azimuthal map's center
    #[doc(hidden)]
    pub fn azimuthal_center(self) -> DVec3 {
        self.azimuthal_rotation.inverse() * DVec3::Z
    }

    //the azimuthal map's center and the compass bearing pointing up on it, as (lat, lon, bearing) in radians: azimuthal_rotation's inverse
    pub fn azimuthal_frame(self) -> (f64, f64, f64) {
        let to_sphere = self.azimuthal_rotation.inverse();
        let (center, up) = (to_sphere * DVec3::Z, to_sphere * DVec3::Y);
        let north = azimuthal_north(center);
        let (lat, lon) = unit_to_lat_lon(center);
        (lat, lon, up.dot(north.cross(center)).atan2(up.dot(north)))
    }

    //center the azimuthal map on (lat, lon) with the compass bearing pointing up
    pub fn set_azimuthal_frame(&mut self, lat: f64, lon: f64, bearing: f64) {
        self.azimuthal_rotation = azimuthal_rotation(lat, lon, bearing);
    }
}

impl Projection {
    //whether the map repeats every turn of longitude along x: the cylindrical maps do, the azimuthal map is one disk
    #[doc(hidden)]
    pub fn repeats(self) -> bool {
        self != Projection::AzimuthalEquidistant
    }

    //latitude -> flat map y. equirectangular scales by the standard parallel; Mercator is asinh(tan(lat)) = ln(tan(PI/4 + lat/2)). the cylindrical maps only
    #[doc(hidden)]
    pub fn lat_to_y(self, lat: f64, params: ProjectionParams) -> f64 {
        match self {
            Projection::Mercator => lat.tan().asinh(),
            Projection::Equirectangular => lat * params.equirect_scale(),
            Projection::AzimuthalEquidistant => unreachable!("the azimuthal map has no latitude axis"),
        }
    }

    //flat map y -> latitude, the inverse of lat_to_y. Mercator uses the Gudermannian atan(sinh(y)), see https://en.wikipedia.org/wiki/Gudermannian_function. the cylindrical maps only
    #[doc(hidden)]
    pub fn y_to_lat(self, y: f64, params: ProjectionParams) -> f64 {
        match self {
            Projection::Mercator => y.sinh().atan(),
            Projection::Equirectangular => y / params.equirect_scale(),
            Projection::AzimuthalEquidistant => unreachable!("the azimuthal map has no latitude axis"),
        }
    }

    //return the local vertical map scale d(map-y)/d(lat) at the given latitude: the equirectangular y-scale, or sec(lat) for Mercator. used to convert between a flat "height" and a geographic vertical span. the cylindrical maps only
    #[doc(hidden)]
    pub fn map_y_per_lat(self, lat: f64, params: ProjectionParams) -> f64 {
        match self {
            Projection::Mercator => 1.0 / lat.cos(),
            Projection::Equirectangular => params.equirect_scale(),
            Projection::AzimuthalEquidistant => unreachable!("the azimuthal map has no latitude axis"),
        }
    }

    //the map's top/bottom edge in y: the azimuthal disk's radius
    #[doc(hidden)]
    pub fn y_limit(self, params: ProjectionParams) -> f64 {
        match self {
            Projection::Mercator => params.mercator_edge_y(),
            Projection::Equirectangular => FRAC_PI_2 * params.equirect_scale(),
            Projection::AzimuthalEquidistant => params.azimuthal_max_dist,
        }
    }

    //deepest zoom-out (largest visible vertical span) at the window's aspect: the azimuthal disk fits whole, with a margin
    #[doc(hidden)]
    pub fn max_height(self, params: ProjectionParams, aspect: f64) -> f64 {
        match self {
            Projection::Mercator => 2.0 * params.mercator_edge_y(), //the full square world is twice the edge tall
            Projection::Equirectangular => MAX_HEIGHT_2D * params.equirect_scale(),
            Projection::AzimuthalEquidistant => {
                let disk = 2.0 * params.azimuthal_max_dist * AZIMUTHAL_ZOOM_OUT_MARGIN;
                if aspect > 0.0 && aspect < 1.0 { disk / aspect } else { disk }
            }
        }
    }

    //unit vector -> map-plane position; on the cylindrical maps poles get lon = 0 (convention)
    #[doc(hidden)]
    pub fn unit_to_map(self, p: DVec3, params: ProjectionParams) -> DVec2 {
        if self == Projection::AzimuthalEquidistant {
            return azimuthal_forward(params.azimuthal_rotation * p);
        }
        let (lat, lon) = unit_to_lat_lon(p);
        DVec2::new(lon, self.lat_to_y(lat, params))
    }

    //map-plane position -> the unit vector drawn there, on or off the map
    pub(crate) fn map_to_unit_unclipped(self, m: DVec2, params: ProjectionParams) -> DVec3 {
        match self {
            Projection::AzimuthalEquidistant => params.azimuthal_rotation.inverse() * azimuthal_inverse(m),
            _ => lat_lon_to_unit(self.y_to_lat(m.y, params), m.x),
        }
    }

    //whether the map-plane position m lies on the drawn map: within the cylindrical maps' band (longitude wraps, so any x is), or the azimuthal disk
    #[doc(hidden)]
    pub fn on_map(self, m: DVec2, params: ProjectionParams) -> bool {
        match self {
            Projection::AzimuthalEquidistant => m.length() <= params.azimuthal_max_dist,
            _ => m.y.abs() <= self.y_limit(params),
        }
    }

    //map-plane position -> the unit vector drawn there, or None off the map
    #[doc(hidden)]
    pub fn map_to_unit(self, m: DVec2, params: ProjectionParams) -> Option<DVec3> {
        self.on_map(m, params).then(|| self.map_to_unit_unclipped(m, params))
    }

    //a box (min, max corners) in the map plane holding the azimuthal image of the cap of this center and angular radius, cut to the disk's square: round the center's image, as far each way as the radius stretched by the most the map stretches over the cap (azimuthal_stretch at its farthest from the map's center), as no path within the cap is drawn longer than that; the whole square where the cap reaches the antipode
    #[doc(hidden)]
    pub fn azimuthal_cap_box(center: DVec3, radius: f64, params: ProjectionParams) -> (DVec2, DVec2) {
        let r = params.azimuthal_max_dist;
        let disk = (DVec2::splat(-r), DVec2::splat(r));
        let c = azimuthal_forward(params.azimuthal_rotation * center);
        let half = radius * azimuthal_stretch(c.length() + radius);
        if !half.is_finite() {
            return disk;
        }
        ((c - half).max(disk.0), (c + half).min(disk.1))
    }

    //project the short chord a->b to the map plane, splitting it at lon = +-PI when it crosses the antimeridian
    //the crossing latitude comes from linearly interpolating the 3D chord to the z = 0, x < 0 half-plane; chords from arc_densify are <~0.07 rad, so the lerp error is below pixel size
    //on the azimuthal map it is cut where it leaves the disk instead, or split where it passes the antipode with its ends on opposite sides of the rim. on the cylindrical maps it is cut at the map's top and bottom edges, where the map itself ends (Mercator's, short of the poles)
    #[doc(hidden)]
    pub fn split_chord(self, a: DVec3, b: DVec3, params: ProjectionParams) -> FlatChord {
        let ma = self.unit_to_map(a, params);
        let mb = self.unit_to_map(b, params);
        if self == Projection::AzimuthalEquidistant {
            return azimuthal_chord(a, b, ma, mb, params);
        }
        let limit = self.y_limit(params);
        match self.split_at_seam(a, b, ma, mb, params) {
            FlatChord::One(c) => clip_to_edges(c, limit).map_or(FlatChord::Off, FlatChord::One),
            FlatChord::Two(c0, c1) => match (clip_to_edges(c0, limit), clip_to_edges(c1, limit)) {
                (Some(c0), Some(c1)) => FlatChord::Two(c0, c1),
                (Some(c), None) | (None, Some(c)) => FlatChord::One(c),
                (None, None) => FlatChord::Off,
            },
            FlatChord::Off => FlatChord::Off,
        }
    }

    //a cylindrical map's chord, split where it crosses the antimeridian
    fn split_at_seam(self, a: DVec3, b: DVec3, ma: DVec2, mb: DVec2, params: ProjectionParams) -> FlatChord {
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
    #[doc(hidden)]
    pub fn densify_for_map(self, a: DVec3, b: DVec3, max_map_dev: f64, max_sagitta: f64, params: ProjectionParams) -> Vec<DVec3> {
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
        if self.repeats() && (ma.x - mb.x).abs() > PI {
            mb.x -= TAU.copysign(mb.x - ma.x);
        }
        if self.repeats() && (ma.x - m_mid.x).abs() > PI {
            m_mid.x -= TAU.copysign(m_mid.x - ma.x);
        }
        //an arc shorter than PI is lowest at an end, so one with both ends past the same edge of a cylindrical map lies wholly off it: split_chord drops it however it is cut. this keeps an arc over a Mercator pole, whose y runs to infinity there, from refining to the depth cap
        if self.repeats() && beyond_edge(ma.y, self.y_limit(params)) * beyond_edge(mb.y, self.y_limit(params)) > 0.0 {
            return;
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

//2D map camera: a pan center plus the visible vertical span, all in flat map space (x = lon, y = lat_to_y(lat)). the active projection is supplied per call by the owning Viewport (from its View), so the camera holds only the geometry, not which projection it is expressed in
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Camera2D {
    pub center_lon: f64,          //radians
    pub center_y: f64,            //map y (== latitude in equirectangular); see lat_to_y
    pub height: f64,              //visible vertical span in map-y units
    pub params: ProjectionParams, //per-projection tunables
}

impl Default for Camera2D {
    fn default() -> Self {
        Self {
            center_lon: 0.0,
            center_y: 0.0,
            height: PI, //the full latitude range fits; the whole map fits at aspect >= 2
            params: ProjectionParams::default(),
        }
    }
}

impl Camera2D {
    //map space -> clip space: an orthographic window of "height" map-y units centered on (center_lon, center_y)
    #[doc(hidden)]
    pub fn view_proj(&self, aspect: f64) -> DMat4 {
        let half_h = self.height / 2.0;
        let half_w = half_h * aspect;
        directx::orthographic(
            self.center_lon - half_w,
            self.center_lon + half_w,
            self.center_y - half_h,
            self.center_y + half_h,
            -1.0,
            1.0,
        )
    }

    //f32 version of view_proj() for wgpu
    #[doc(hidden)]
    pub fn view_proj_f32(&self, aspect: f64) -> Mat4 {
        let m = self.view_proj(aspect);
        Mat4::from_cols_array(&m.to_cols_array().map(|v| v as f32))
    }

    //return the sphere point under the screen center, as (lat, lon)
    #[doc(hidden)]
    pub fn center_lat_lon(&self, proj: Projection) -> (f64, f64) {
        match proj {
            Projection::AzimuthalEquidistant => unit_to_lat_lon(proj.map_to_unit_unclipped(DVec2::new(self.center_lon, self.center_y), self.params)),
            _ => (proj.y_to_lat(self.center_y, self.params), self.center_lon),
        }
    }

    //visible vertical span at the screen center, in radians of latitude (the shared zoom metric): height is in map-y units, divided by the local map-y-per-lat scale at the center. the azimuthal map is true to scale at its center
    #[doc(hidden)]
    pub fn angular_span(&self, proj: Projection) -> f64 {
        match proj {
            Projection::AzimuthalEquidistant => self.height,
            _ => {
                let (lat, _) = self.center_lat_lon(proj);
                self.height / proj.map_y_per_lat(lat, self.params)
            }
        }
    }

    //center the screen on (lat, lon) at the given vertical span (radians of latitude), expressed in the given projection. the azimuthal map is centered there instead, keeping the bearing it has up
    #[doc(hidden)]
    pub fn set_anchor(&mut self, proj: Projection, lat: f64, lon: f64, span: f64) {
        if proj == Projection::AzimuthalEquidistant {
            let (_, _, bearing) = self.params.azimuthal_frame();
            self.params.set_azimuthal_frame(lat, lon, bearing);
            (self.center_lon, self.center_y, self.height) = (0.0, 0.0, span);
            return;
        }
        self.center_lon = lon;
        self.center_y = proj.lat_to_y(lat, self.params);
        self.height = span * proj.map_y_per_lat(lat, self.params);
    }

    //keep the pan center on the map and the zoom in range: the vertical center clamps to the projection's map edge, longitude wraps, and the visible width is capped at one full period so no feature can show up twice. the azimuthal map pans by turning (roll_azimuthal), so its window stays on the disk's center
    #[doc(hidden)]
    pub fn clamp(&mut self, proj: Projection, aspect: f64) {
        let proj_max = proj.max_height(self.params, aspect);
        if proj.repeats() {
            self.center_lon = (self.center_lon + PI).rem_euclid(TAU) - PI;
            let y_limit = proj.y_limit(self.params);
            self.center_y = self.center_y.clamp(-y_limit, y_limit);
        } else {
            (self.center_lon, self.center_y) = (0.0, 0.0);
        }
        let max_height = if aspect > 0.0 && proj.repeats() {
            proj_max.min(TAU / aspect)
        } else {
            proj_max
        };
        let min_height = match proj {
            Projection::AzimuthalEquidistant => MIN_SPAN,
            _ => MIN_SPAN * proj.map_y_per_lat(proj.y_to_lat(self.center_y, self.params), self.params),
        };
        self.height = self.height.clamp(min_height, max_height.max(min_height));
    }

    //turn the azimuthal map as a trackball rolls, so the sphere point drawn at the map-plane point from is drawn at to. a point past the disk's rim stands at the rim
    #[doc(hidden)]
    pub fn roll_azimuthal(&mut self, from: DVec2, to: DVec2) {
        let r = self.params.azimuthal_max_dist;
        let frame_point = |m: DVec2| azimuthal_inverse(m.clamp_length_max(r));
        let turn = DQuat::from_rotation_arc(frame_point(from), frame_point(to));
        self.params.azimuthal_rotation = (turn * self.params.azimuthal_rotation).normalize();
    }
}

//a densified chord projected to the map plane: one segment, or two when it crosses the antimeridian or passes the azimuthal map's antipode, or none where it lies wholly off the azimuthal disk
pub enum FlatChord {
    Off,
    One([DVec2; 2]),
    Two([DVec2; 2], [DVec2; 2]),
}

//1 past a cylindrical map's top edge (y_limit), -1 past its bottom one, 0 on the map
fn beyond_edge(y: f64, y_limit: f64) -> f64 {
    if y > y_limit {
        1.0
    } else if y < -y_limit {
        -1.0
    } else {
        0.0
    }
}

//a cylindrical map's projected chord cut at its top and bottom edges, None where it lies wholly past one. cut along the straight chord, which a densified arc's chords follow closely; an end at infinity (a Mercator pole) is cut straight above or below the other
fn clip_to_edges(c: [DVec2; 2], y_limit: f64) -> Option<[DVec2; 2]> {
    let [mut p, mut q] = c;
    for edge in [y_limit, -y_limit] {
        let past = |m: DVec2| (m.y - edge) * edge.signum() > 0.0;
        match (past(p), past(q)) {
            (true, true) => return None,
            (false, false) => {}
            (p_past, _) => {
                let (outside, inside) = if p_past { (p, q) } else { (q, p) };
                let t = (edge - inside.y) / (outside.y - inside.y);
                let cut = if t.is_finite() {
                    DVec2::new(inside.x + (outside.x - inside.x) * t, edge)
                } else {
                    DVec2::new(inside.x, edge)
                };
                if p_past { p = cut } else { q = cut }
            }
        }
    }
    Some([p, q])
}

//Projection::split_chord on the azimuthal map, given the chord's ends a, b and their images ma, mb: the part on the disk, its end where the chord leaves it found by halving the chord, and moved onto the rim exactly; a chord whose images jump across the map passes the antipode, and is drawn from each end out to the rim
fn azimuthal_chord(a: DVec3, b: DVec3, ma: DVec2, mb: DVec2, params: ProjectionParams) -> FlatChord {
    let r = params.azimuthal_max_dist;
    let to_rim = |m: DVec2| m.normalize_or(DVec2::X) * r;
    match (ma.length() <= r, mb.length() <= r) {
        (false, false) => FlatChord::Off,
        (true, true) if (ma - mb).length() > AZIMUTHAL_MAX_CHORD => FlatChord::Two([ma, to_rim(ma)], [to_rim(mb), mb]),
        (true, true) => FlatChord::One([ma, mb]),
        (a_in, _) => {
            let (inside, outside, m_in) = if a_in { (a, b, ma) } else { (b, a, mb) };
            let cos_r = r.cos();
            let center = params.azimuthal_center();
            let (mut lo, mut hi) = (0.0, 1.0);
            for _ in 0..AZIMUTHAL_RIM_BISECTIONS {
                let mid = 0.5 * (lo + hi);
                if (inside + (outside - inside) * mid).normalize().dot(center) >= cos_r {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            let rim = Projection::AzimuthalEquidistant.unit_to_map((inside + (outside - inside) * lo).normalize(), params);
            let rim = rim.try_normalize().map_or(to_rim(m_in), |d| d * r);
            if a_in { FlatChord::One([ma, rim]) } else { FlatChord::One([rim, mb]) }
        }
    }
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
        cam.clamp(Projection::Equirectangular, 1.0);
        //longitude wraps to the equivalent angle in [-PI, PI) instead of clamping
        assert!((cam.center_lon - (10.0 - 2.0 * TAU)).abs() < 1e-12, "10 rad wraps to {}", cam.center_lon);
        assert_eq!(cam.center_y, -FRAC_PI_2);
        assert_eq!(cam.height, MAX_HEIGHT_2D); //at aspect 1, TAU/aspect > MAX_HEIGHT_2D
        cam.height = 0.0;
        cam.clamp(Projection::Equirectangular, 1.0);
        assert!((cam.angular_span(Projection::Equirectangular) - MIN_SPAN).abs() < 1e-12);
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
            ..Camera2D::default()
        };
        cam.clamp(Projection::Mercator, 1.0);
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
        cam.clamp(Projection::Equirectangular, 4.0); //wide viewport: full MAX_HEIGHT_2D would show the map repeated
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
            FlatChord::Two(..) | FlatChord::Off => panic!("prime-meridian chord must not split"),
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
            FlatChord::One(_) | FlatChord::Off => panic!("antimeridian chord must split"),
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
            FlatChord::One(_) | FlatChord::Off => panic!("antimeridian chord must split"),
        }
    }

    //Mercator stops short of the poles, and so do its lines: a chord across the edge is cut there, one past it dropped, and an arc over the pole refined only on the map
    #[test]
    fn mercator_lines_end_at_the_map_edge() {
        let params = ProjectionParams::default();
        let edge = params.mercator_edge_y();
        let edge_lat = params.mercator_max_lat;
        let inside = lat_lon_to_unit(edge_lat - 0.01, 0.3);
        let outside = lat_lon_to_unit(edge_lat + 0.01, 0.31);
        match Projection::Mercator.split_chord(inside, outside, params) {
            FlatChord::One([a, b]) => {
                assert!((a.y - Projection::Mercator.lat_to_y(edge_lat - 0.01, params)).abs() < 1e-12 && (b.y - edge).abs() < 1e-12)
            }
            _ => panic!("a chord across the edge is cut there"),
        }
        assert!(matches!(
            Projection::Mercator.split_chord(outside, lat_lon_to_unit(FRAC_PI_2, 0.0), params),
            FlatChord::Off
        ));
        let (a, b) = (lat_lon_to_unit(0.9, -1.7), lat_lon_to_unit(0.95, 1.4)); //about 3700 km either side of the north pole
        let poly = Projection::Mercator.densify_for_map(a, b, FLAT_RENDER_MAX_DEV, 5e-4, params);
        assert!(poly.len() < 2000, "refined past the edge: {} points", poly.len());
        let on_map = |p: DVec3| Projection::Mercator.unit_to_map(p, params).y.abs() <= edge;
        let worst = poly
            .windows(2)
            .filter(|w| on_map(w[0]) && on_map(w[1]))
            .map(|w| max_projected_deviation(Projection::Mercator, w))
            .fold(0.0, f64::max);
        assert!(worst <= FLAT_RENDER_MAX_DEV * 1.5, "on the map the arc keeps its tolerance: {worst}");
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
                FlatChord::Off => panic!("the cylindrical maps draw every chord"),
            }
        }
    }

    #[test]
    fn anchor_round_trip_each_projection() {
        for proj in [Projection::Equirectangular, Projection::Mercator] {
            let mut cam = Camera2D::default();
            let (lat, lon, span) = (0.6, -0.9, 0.3);
            cam.set_anchor(proj, lat, lon, span);
            let (rlat, rlon) = cam.center_lat_lon(proj);
            assert!((rlat - lat).abs() < 1e-12, "{proj:?} lat");
            assert!((rlon - lon).abs() < 1e-12, "{proj:?} lon");
            assert!((cam.angular_span(proj) - span).abs() < 1e-12, "{proj:?} span");
        }
    }

    #[test]
    fn span_to_height_uses_projection_scale() {
        let span = 0.5;
        //at the equator both projections express a span as the same height (map-y == lat locally)
        for proj in [Projection::Equirectangular, Projection::Mercator] {
            let mut cam = Camera2D::default();
            cam.set_anchor(proj, 0.0, 0.0, span);
            assert!((cam.height - span).abs() < 1e-12, "{proj:?} at equator");
        }
        //off the equator Mercator inflates the height by sec(lat); equirectangular does not
        let lat = 1.0_f64;
        let mut merc = Camera2D::default();
        merc.set_anchor(Projection::Mercator, lat, 0.0, span);
        assert!((merc.height - span / lat.cos()).abs() < 1e-12);
        let mut equi = Camera2D::default();
        equi.set_anchor(Projection::Equirectangular, lat, 0.0, span);
        assert!((equi.height - span).abs() < 1e-12);
    }

    //an anchor read from the globe camera, applied to each flat camera, reproduces the same center and zoom (and back)
    #[test]
    fn cross_camera_anchor_transfer() {
        use crate::camera::Camera;
        let globe = Camera {
            yaw: 0.5,
            pitch: 0.4,
            distance: 2.2,
            ..Camera::default()
        };
        let (glat, glon) = globe.center_lat_lon();
        let gspan = globe.angular_span();
        for proj in [Projection::Equirectangular, Projection::Mercator] {
            let mut flat = Camera2D::default();
            flat.set_anchor(proj, glat, glon, gspan);
            let (flat_lat, flat_lon) = flat.center_lat_lon(proj);
            assert!((flat_lat - glat).abs() < 1e-12, "{proj:?} lat");
            assert!((flat_lon - glon).abs() < 1e-12, "{proj:?} lon");
            assert!((flat.angular_span(proj) - gspan).abs() < 1e-12, "{proj:?} span");
            //and back onto the globe (within the in-range band)
            let mut back = Camera::default();
            back.set_anchor(flat_lat, flat_lon, flat.angular_span(proj));
            let (blat, blon) = back.center_lat_lon();
            assert!((blat - glat).abs() < 1e-9 && (blon - glon).abs() < 1e-9);
            assert!((back.angular_span() - gspan).abs() < 1e-9);
        }
    }

    fn azimuthal_params(lat: f64, lon: f64, bearing: f64, max_dist: f64) -> ProjectionParams {
        ProjectionParams {
            azimuthal_rotation: azimuthal_rotation(lat, lon, bearing),
            azimuthal_max_dist: max_dist,
            ..ProjectionParams::default()
        }
    }

    //a point's distance on the azimuthal map from its center is its great-circle distance, and the inverse takes it back
    #[test]
    fn azimuthal_keeps_distance_from_the_center_and_round_trips() {
        let proj = Projection::AzimuthalEquidistant;
        let params = azimuthal_params(0.7, -2.1, 0.4, PI);
        let center = params.azimuthal_center();
        assert!(proj.unit_to_map(center, params).length() < 1e-12);
        for lat in (-8..=8).map(|i| i as f64 * 0.19) {
            for lon in (-6..6).map(|i| i as f64 * 0.5 + 0.1) {
                let p = lat_lon_to_unit(lat, lon);
                let m = proj.unit_to_map(p, params);
                assert!((m.length() - spherical_distance(p, center)).abs() < 1e-12, "{p:?}");
                let back = proj.map_to_unit(m, params).expect("the whole sphere is on the disk");
                assert!((back - p).length() < 1e-12, "{p:?} came back as {back:?}");
            }
        }
        let cut = azimuthal_params(0.7, -2.1, 0.4, 1.0);
        assert!(proj.map_to_unit(DVec2::new(0.0, 1.01), cut).is_none(), "past the rim");
    }

    //north up at bearing 0, east up at bearing 90 degrees; the frame reads back what it was set to, and at a pole the prime meridian points down from the north pole and up from the south
    #[test]
    fn azimuthal_frame_round_trips_and_orients_the_map() {
        let proj = Projection::AzimuthalEquidistant;
        let up = azimuthal_params(0.3, 0.5, 0.0, PI);
        assert!(proj.unit_to_map(lat_lon_to_unit(0.4, 0.5), up).y > 0.0, "north is up");
        assert!(proj.unit_to_map(lat_lon_to_unit(0.3, 0.6), up).x > 0.0, "east is right");
        let east_up = azimuthal_params(0.3, 0.5, FRAC_PI_2, PI);
        let m = proj.unit_to_map(lat_lon_to_unit(0.3, 0.6), east_up);
        assert!(m.y > 0.0 && m.x.abs() < 0.05 * m.y, "east is up: {m:?}");
        for (lat, lon, bearing) in [(0.3, 0.5, 0.0), (-1.2, 3.0, -2.5), (0.0, -PI + 0.1, 1.0)] {
            let (rlat, rlon, rbearing) = azimuthal_params(lat, lon, bearing, PI).azimuthal_frame();
            assert!((rlat - lat).abs() < 1e-12 && (rlon - lon).abs() < 1e-12 && (rbearing - bearing).abs() < 1e-12);
        }
        let north_pole = azimuthal_params(FRAC_PI_2, 0.0, 0.0, PI);
        assert!(
            proj.unit_to_map(lat_lon_to_unit(1.0, 0.0), north_pole).y < 0.0,
            "lon 0 down from the north pole"
        );
        let south_pole = azimuthal_params(-FRAC_PI_2, 0.0, 0.0, PI);
        assert!(
            proj.unit_to_map(lat_lon_to_unit(-1.0, 0.0), south_pole).y > 0.0,
            "lon 0 up from the south pole"
        );
    }

    //rolling the azimuthal map moves the point under one map position under another
    #[test]
    fn roll_azimuthal_keeps_the_grabbed_point_under_the_cursor() {
        let proj = Projection::AzimuthalEquidistant;
        let mut cam = Camera2D {
            params: azimuthal_params(0.2, 0.3, 0.6, 2.5),
            ..Camera2D::default()
        };
        for (from, to) in [(DVec2::new(0.3, -0.2), DVec2::new(0.5, 0.1)), (DVec2::new(-1.0, 2.0), DVec2::ZERO)] {
            let grabbed = proj.map_to_unit(from, cam.params).unwrap();
            cam.roll_azimuthal(from, to);
            assert!((proj.unit_to_map(grabbed, cam.params) - to).length() < 1e-9);
        }
    }

    //a chord leaving the azimuthal disk ends on its rim, one wholly off it draws nothing, and one passing the antipode of a whole-sphere map runs from each end out to the rim
    #[test]
    fn azimuthal_chords_are_cut_to_the_disk() {
        let proj = Projection::AzimuthalEquidistant;
        let params = azimuthal_params(0.0, 0.0, 0.0, 1.0);
        let (inside, outside) = (lat_lon_to_unit(0.0, 0.99), lat_lon_to_unit(0.0, 1.01));
        match proj.split_chord(inside, outside, params) {
            FlatChord::One([a, b]) => {
                assert!((a.x - 0.99).abs() < 1e-12);
                assert!((b - DVec2::new(1.0, 0.0)).length() < 1e-9, "ends on the rim: {b:?}");
            }
            _ => panic!("one segment, cut at the rim"),
        }
        assert!(matches!(proj.split_chord(outside, lat_lon_to_unit(0.01, 1.02), params), FlatChord::Off));
        let whole = azimuthal_params(0.0, 0.0, 0.0, PI);
        let (a, b) = (lat_lon_to_unit(0.001, PI - 0.002), lat_lon_to_unit(0.001, -(PI - 0.002)));
        match proj.split_chord(a, b, whole) {
            FlatChord::Two([a0, a1], [b0, b1]) => {
                assert!((a1.length() - PI).abs() < 1e-12 && (b0.length() - PI).abs() < 1e-12, "out to the rim");
                assert!((a0 - a1).length() < 0.1 && (b0 - b1).length() < 0.1, "neither piece crosses the map");
            }
            _ => panic!("split at the antipode"),
        }
    }

    //every point of a cap lands in its azimuthal box
    #[test]
    fn azimuthal_cap_box_holds_the_cap() {
        use crate::sphere::primitives::{exp_map, local_east};
        let params = azimuthal_params(0.4, 1.0, 0.3, 2.8);
        for (lat, lon, radius) in [(0.4, 1.0, 0.2), (-0.5, 2.0, 0.6), (0.1, -1.5, 0.05), (-0.3, -2.0, 1.2)] {
            let center = lat_lon_to_unit(lat, lon);
            let (lo, hi) = Projection::azimuthal_cap_box(center, radius, params);
            let east = local_east(center);
            for k in 0..64 {
                for r in [0.25, 0.5, 1.0] {
                    let p = exp_map(center, east, DVec2::from_angle(k as f64 * TAU / 64.0) * radius * r);
                    let m = Projection::AzimuthalEquidistant.unit_to_map(p, params);
                    if m.length() <= params.azimuthal_max_dist {
                        assert!(
                            m.cmpge(lo - 1e-12).all() && m.cmple(hi + 1e-12).all(),
                            "cap ({lat}, {lon}, {radius}): {m:?} outside {lo:?}..{hi:?}"
                        );
                    }
                }
            }
        }
    }

    //the azimuthal camera stays on the disk's center, zooms out no further than the disk with its margin, and anchors by turning the map, keeping its bearing
    #[test]
    fn azimuthal_camera_anchors_by_turning_and_clamps_to_the_disk() {
        let proj = Projection::AzimuthalEquidistant;
        let mut cam = Camera2D {
            center_lon: 1.0,
            center_y: -0.5,
            height: 100.0,
            params: azimuthal_params(0.1, 0.2, 0.8, 2.0),
        };
        cam.clamp(proj, 0.5);
        assert_eq!((cam.center_lon, cam.center_y), (0.0, 0.0));
        assert!(
            (cam.height - 2.0 * 2.0 * AZIMUTHAL_ZOOM_OUT_MARGIN / 0.5).abs() < 1e-12,
            "a narrow window fits the disk's width: {}",
            cam.height
        );
        cam.set_anchor(proj, -0.6, 2.5, 0.4);
        let (lat, lon) = cam.center_lat_lon(proj);
        assert!((lat + 0.6).abs() < 1e-12 && (lon - 2.5).abs() < 1e-12);
        assert!((cam.angular_span(proj) - 0.4).abs() < 1e-12);
        assert!((cam.params.azimuthal_frame().2 - 0.8).abs() < 1e-12, "the bearing is kept");
    }
}
