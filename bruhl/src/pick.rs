use crate::{
    Camera, Camera2D, LabelId, LineStyle, Marker, MarkerId, MarkerRef, MarkerSize, Markers, PathId, Projection, ProjectionParams, Rotation, View,
    Viewport,
    flat::azimuthal_stretch,
    map::{AreaId, EdgeId, Map, Point, Rect, ScreenPos},
    sphere::primitives::{dvec, exp_map, local_east, nearest_point_on_arc, polyline_arcs, spherical_distance, to_point, unit_to_lat_lon},
};
use glam::{DMat3, DMat4, DVec2, DVec3, DVec4, Vec2};
use std::f64::consts::{FRAC_PI_2, PI, TAU};

const CANDIDATE_SLACK: f64 = 2.0; //widens the angular search radius around the cursor past pixel_radius_to_rad's, whose four axis samples undershoot a foreshortened circle tilted off the axes; candidates are then measured on screen
const TANGENT_STEP_RAD: f64 = 1e-6; //the step along an arc whose projection gives the arc's screen direction at a point
const SURFACE_STEP_RAD: f64 = 1e-3; //mirrors TANGENT_STEP in sprite_screen.wgsl, so a surface-sized marker is hit at the radius it draws at
const OUTLINE_SAMPLES: usize = 32; //points per side of the rect a view's outline is found along rays to
const DECAL_BOX_SAMPLES: usize = 8; //points round a decal's rim its box on screen is taken over

///What a pick looks for, and how close the cursor has to be. The default picks everything.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PickOptions {
    pub markers: bool,
    pub labels: bool,
    pub paths: bool,
    pub edges: bool,
    pub areas: bool,
    ///How far past a marker's drawn radius it is still hit, in logical pixels.
    pub marker_margin_px: f32,
    ///How far from a path's or edge's center line it is hit, in logical pixels: at least half the widest line's width hits every pixel a line draws.
    pub line_tolerance_px: f32,
}

impl Default for PickOptions {
    fn default() -> Self {
        Self {
            markers: true,
            labels: true,
            paths: true,
            edges: true,
            areas: true,
            marker_margin_px: 2.0,
            line_tolerance_px: 4.0,
        }
    }
}

///What a pick hit. Markers, paths and labels name their set by its id (Markers::id, Labels::id).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HitTarget {
    Marker {
        set: u64,
        id: MarkerId,
    },
    ///With the marker it was attached to (Label::attached) when its view last placed it.
    Label {
        set: u64,
        id: LabelId,
        attached: Option<MarkerRef>,
    },
    Path {
        set: u64,
        id: PathId,
    },
    ///An edge of the map of the view's layer of that index (ViewContent::layers).
    Edge {
        layer: usize,
        id: EdgeId,
    },
    ///As Edge.
    Area {
        layer: usize,
        id: AreaId,
    },
}

///What MapView::pick found under the cursor.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Hit {
    pub target: HitTarget,
    ///The surface point under the cursor; None only for a marker hit where its disk overhangs the globe's limb or the map's top or bottom edge.
    pub point: Option<Point>,
}

//the topmost label under the cursor, as the view's last placement showed it, which only the view that placed it can find: its z, whether it is warped text, and the hit. pick weighs it against the topmost marker by their draw order (see Label)
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LabelHit {
    pub z: i32,
    pub warped: bool,
    pub target: HitTarget,
}

//what lies under the cursor in this viewport, in priority order: the topmost of the view's label hit and the topmost marker, by draw order (a higher z, else a flat label over a marker over warped text); else the nearest path within line_tolerance_px, a later one winning a tie; else the nearest edge the view draws (edge_shown) within line_tolerance_px, of any of its layers' maps (maps, bottom to top), an upper layer's winning a tie; else the area under the cursor of the topmost layer that draws it (area_shown), or the bottom layer's when none does. a marker is hit where its drawn disk plus marker_margin_px covers the cursor (a decal's on the surface), skipping those the view's placement hides (hidden), unpickable, transparent or zero-sized ones and those behind the globe. paths are hit in the style the view draws them in (path_style), and paths and edges only with the cursor on the surface
#[allow(clippy::too_many_arguments)]
pub fn pick(
    cursor: Vec2,
    rect: Rect,
    viewport: &Viewport,
    maps: &[&Map],
    edge_shown: impl Fn(usize, EdgeId) -> bool,
    area_shown: impl Fn(usize, AreaId) -> bool,
    markers: &[&Markers],
    hidden: impl Fn(usize, MarkerId) -> bool,
    path_style: impl Fn(usize, PathId) -> Option<LineStyle>,
    label: Option<LabelHit>,
    options: PickOptions,
) -> Option<Hit> {
    let screen = Screen::new(cursor, rect, viewport)?;
    let point = surface_hit(cursor.as_dvec2(), rect, viewport);
    let hit = |target| {
        Some(Hit {
            target,
            point: point.map(to_point),
        })
    };
    let marker = options
        .markers
        .then(|| pick_marker(&screen, point, markers, &hidden, options.marker_margin_px as f64))
        .flatten();
    match (label.filter(|_| options.labels), marker) {
        (Some(l), Some((z, m))) => return hit(if l.z > z || (l.z == z && !l.warped) { l.target } else { m }),
        (Some(l), None) => return hit(l.target),
        (None, Some((_, m))) => return hit(m),
        (None, None) => {}
    }
    let p = point?;
    let tolerance = options.line_tolerance_px as f64;
    if (options.paths || options.edges)
        && tolerance > 0.0
        && let Some(reach) = pixel_radius_to_rad(screen_pos(cursor), rect, viewport, tolerance).map(|r| r * CANDIDATE_SLACK)
    {
        if options.paths
            && let Some(target) = pick_path(&screen, p, reach, tolerance, markers, &path_style)
        {
            return hit(target);
        }
        if options.edges
            && let Some(target) = pick_edge(&screen, p, reach, tolerance, maps, &edge_shown)
        {
            return hit(target);
        }
    }
    if options.areas {
        let areas: Vec<(usize, AreaId)> = areas_at(maps, to_point(p)).filter_map(|(l, a)| Some((l, a?))).collect();
        let (layer, id) = areas.iter().rev().find(|&&(l, a)| area_shown(l, a)).or(areas.first()).copied()?;
        return hit(HitTarget::Area { layer, id });
    }
    None
}

//each map's area at p, in order, with the map's index: nudged off a boundary edge by a quarter of its map's feature size, as the face pass is
pub fn areas_at<'a>(maps: &'a [&Map], p: Point) -> impl Iterator<Item = (usize, Option<AreaId>)> + 'a {
    maps.iter().enumerate().map(move |(l, map)| (l, map.area_at(p, map.epsilon() * 0.25)))
}

//point is the surface point under the cursor, which a decal is hit by
fn pick_marker(
    screen: &Screen,
    point: Option<DVec3>,
    markers: &[&Markers],
    hidden: &impl Fn(usize, MarkerId) -> bool,
    margin: f64,
) -> Option<(i32, HitTarget)> {
    let mut best: Option<((i32, usize, u64), HitTarget)> = None;
    for (set, markers) in markers.iter().enumerate() {
        for (id, marker, (z, seq), _) in markers.marker_slots() {
            let key = (z, set, seq);
            if !marker.pickable || marker.style.color.alpha() <= 0.0 || best.is_some_and(|(b, _)| key < b) || hidden(set, id) {
                continue;
            }
            let hit = match marker.style.size {
                MarkerSize::Decal { radius_rad, min_px } => {
                    point.is_some_and(|p| screen.decal_covers(dvec(marker.pos), radius_rad, min_px, p, margin))
                }
                _ => {
                    let radius = screen.marker_radius(marker);
                    let reach = radius + margin;
                    radius > 0.0
                        && screen
                            .project(dvec(marker.pos))
                            .is_some_and(|at| at.distance_squared(screen.cursor) <= reach * reach)
                }
            };
            if hit {
                best = Some((key, HitTarget::Marker { set: markers.id(), id }));
            }
        }
    }
    best.map(|((z, ..), target)| (z, target))
}

//p is the surface point under the cursor; reach bounds the angular distance a path within tolerance pixels can be from it
fn pick_path(
    screen: &Screen,
    p: DVec3,
    reach: f64,
    tolerance: f64,
    markers: &[&Markers],
    path_style: &impl Fn(usize, PathId) -> Option<LineStyle>,
) -> Option<HitTarget> {
    let mut best: Option<(f64, HitTarget)> = None;
    for (set, markers) in markers.iter().enumerate() {
        for (id, points, own, ..) in markers.path_slots() {
            if !path_style(set, id).unwrap_or(*own).shows() {
                continue;
            }
            for [a, b] in polyline_arcs(points) {
                let q = nearest_point_on_arc(p, a, b);
                if spherical_distance(p, q) > reach {
                    continue;
                }
                if let Some(d) = screen.arc_distance(q, a, b)
                    && d <= tolerance
                    && best.is_none_or(|(b, _)| d <= b)
                {
                    best = Some((d, HitTarget::Path { set: markers.id(), id }));
                }
            }
        }
    }
    best.map(|(_, target)| target)
}

//the nearest edge shown within tolerance of the maps', an upper map's winning a tie, then a lower id
fn pick_edge(screen: &Screen, p: DVec3, reach: f64, tolerance: f64, maps: &[&Map], edge_shown: &impl Fn(usize, EdgeId) -> bool) -> Option<HitTarget> {
    let mut best: Option<(f64, usize, EdgeId)> = None;
    for (layer, map) in maps.iter().enumerate().rev() {
        for (e, q) in map.edges_within(to_point(p), reach) {
            if !edge_shown(layer, e) {
                continue;
            }
            let edge = &map.edges()[e.index()];
            let (a, b) = (dvec(map.vertices()[edge.v0.index()].pos), dvec(map.vertices()[edge.v1.index()].pos));
            if let Some(d) = screen.arc_distance(dvec(q), a, b)
                && d <= tolerance
                && best.is_none_or(|(b, best_layer, best_e)| d < b || (d == b && layer == best_layer && e < best_e))
            {
                best = Some((d, layer, e));
            }
        }
    }
    best.map(|(_, layer, id)| HitTarget::Edge { layer, id })
}

//places sphere points on screen as the view's shaders do, in the cursor's logical points. the flat view draws everything once per period, so a point lands on its copy nearest the cursor
pub struct Screen {
    cursor: DVec2,
    proj: ScreenProjection,
    rect: Rect,
    viewport: Viewport,
    kind: SurfaceKind, //surface_kind and max_fit_px_per_rad, found once, as labels read them for every name
    max_fit_px_per_rad: f64,
}

//the drawn map as it lies in surface_point's plane: a disk centered on the origin holding the cap of sphere whose points p have dot(p, center) >= horizon (the globe's visible sphere about the point facing the eye, or the azimuthal map about its center), or the cylindrical flat map's band, |y| up to y_limit, repeating every period along x
#[derive(Clone, Copy, Debug)]
pub enum SurfaceKind {
    Disk { center: DVec3, horizon: f64, disk_radius: f64 },
    Flat { period: f64, y_limit: f64 },
}

enum ScreenProjection {
    Globe {
        view_proj: DMat4,
        eye_dir: DVec3,
        horizon: f64, //a unit point is in front of the horizon iff its dot with eye_dir is at least this, as in the shaders
        min: DVec2,
        size: DVec2,
    },
    Flat {
        proj: Projection,
        params: ProjectionParams,
        cursor_map: DVec2, //the map-plane point under the cursor, longitude unwrapped
        px_per_unit: f64,
    },
}

impl Screen {
    pub fn new(cursor: Vec2, rect: Rect, viewport: &Viewport) -> Option<Self> {
        if rect.width <= 0.0 || rect.height <= 0.0 {
            return None;
        }
        let viewport = &viewport.clamped((rect.width / rect.height) as f64);
        let proj = match viewport.view {
            View::Globe => {
                let camera = &viewport.globe;
                let eye = camera.eye();
                ScreenProjection::Globe {
                    view_proj: camera.projection((rect.width / rect.height) as f64) * camera.view(),
                    eye_dir: eye.normalize(),
                    horizon: 1.0 / eye.length().max(1.001),
                    min: vec2(rect.min).as_dvec2(),
                    size: rect_size(rect).as_dvec2(),
                }
            }
            View::Flat(proj) => ScreenProjection::Flat {
                proj,
                params: viewport.flat.params,
                cursor_map: cursor_map_point(cursor.as_dvec2(), rect, &viewport.flat)?,
                px_per_unit: rect.height as f64 / viewport.flat.height,
            },
        };
        let mut screen = Self {
            cursor: cursor.as_dvec2(),
            proj,
            rect,
            viewport: *viewport,
            kind: SurfaceKind::Flat { period: 0.0, y_limit: 0.0 },
            max_fit_px_per_rad: 0.0,
        };
        screen.kind = screen.find_surface_kind();
        screen.max_fit_px_per_rad = screen.find_max_fit_px_per_rad();
        Some(screen)
    }

    pub fn surface_kind(&self) -> SurfaceKind {
        self.kind
    }

    fn find_surface_kind(&self) -> SurfaceKind {
        match self.proj {
            ScreenProjection::Globe { eye_dir, horizon, .. } => {
                let limb = eye_dir * horizon + eye_dir.any_orthonormal_vector() * (1.0 - horizon * horizon).max(0.0).sqrt();
                SurfaceKind::Disk {
                    center: eye_dir,
                    horizon,
                    disk_radius: self.surface_point(limb, 0.0).length(),
                }
            }
            ScreenProjection::Flat {
                proj: Projection::AzimuthalEquidistant,
                params,
                px_per_unit,
                ..
            } => SurfaceKind::Disk {
                center: params.azimuthal_center(),
                horizon: params.azimuthal_max_dist.cos(),
                disk_radius: params.azimuthal_max_dist * px_per_unit,
            },
            ScreenProjection::Flat {
                proj, params, px_per_unit, ..
            } => SurfaceKind::Flat {
                period: TAU * px_per_unit,
                y_limit: proj.y_limit(params) * px_per_unit,
            },
        }
    }

    //logical pixels across that no circle drawn within the view's rect over the box of these longitudes (lo to hi, radians, unwrapped; infinite for all of them) and latitudes can exceed, on a cylindrical map: the box's drawn copy cut to the rect, its smaller side, none of it giving a negative one. across longitudes only while the box and the rect each span less than half the period, so the rect meets at most one copy; infinite on the globe and the azimuthal map
    pub fn box_room_px(&self, ((lon_lo, lon_hi), (lat_lo, lat_hi)): ((f64, f64), (f64, f64))) -> f64 {
        let ScreenProjection::Flat {
            proj, params, px_per_unit, ..
        } = self.proj
        else {
            return f64::INFINITY;
        };
        if proj == Projection::AzimuthalEquidistant {
            return f64::INFINITY;
        }
        let (a, b) = (
            self.screen_to_surface(vec2(self.rect.min).as_dvec2()),
            self.screen_to_surface(vec2(self.rect.max()).as_dvec2()),
        );
        let (min, max) = (a.min(b), a.max(b));
        let (lo, hi, period) = (lon_lo * px_per_unit, lon_hi * px_per_unit, TAU * px_per_unit);
        let wide = if hi - lo >= 0.5 * period || max.x - min.x >= 0.5 * period {
            f64::INFINITY
        } else {
            let shift = period * ((0.5 * (min.x + max.x - lo - hi)) / period).round();
            (hi + shift).min(max.x) - (lo + shift).max(min.x)
        };
        if wide <= 0.0 {
            return wide; //off to one side, its latitudes unprojected
        }
        let tall = (proj.lat_to_y(lat_hi, params) * px_per_unit).min(max.y) - (proj.lat_to_y(lat_lo, params) * px_per_unit).max(min.y);
        tall.min(wide)
    }

    //whether some of the cap of this center and angular radius may draw within the view's rect, false only where it surely lies wholly off it: on the globe, the ball holding the cap is wholly outside one of the view frustum's sides; on the azimuthal map, the cap lies wholly past the disk's rim, or the box holding its image (Projection::azimuthal_cap_box) misses the rect; on a cylindrical map, the cap's latitude band lies wholly above or below the rect, or its longitude span (all of them round a pole) misses every period's copy of the rect's
    pub fn cap_may_reach_rect(&self, center: DVec3, radius: f64) -> bool {
        match self.proj {
            ScreenProjection::Globe { view_proj, .. } => {
                let (ball, ball_radius) = if radius < FRAC_PI_2 {
                    (center * radius.cos(), radius.sin())
                } else {
                    (DVec3::ZERO, 1.0)
                };
                let (x, y, w) = (view_proj.row(0), view_proj.row(1), view_proj.row(3));
                [w + x, w - x, w + y, w - y].iter().all(|side| {
                    let normal = side.truncate();
                    normal.dot(ball) + side.w >= -ball_radius * normal.length()
                })
            }
            ScreenProjection::Flat {
                proj, params, px_per_unit, ..
            } => {
                let slack = 1.0 / px_per_unit; //a logical pixel
                let top_left = self.screen_to_surface(vec2(self.rect.min).as_dvec2()) / px_per_unit;
                let bottom_right = self.screen_to_surface(vec2(self.rect.max()).as_dvec2()) / px_per_unit;
                if proj == Projection::AzimuthalEquidistant {
                    if spherical_distance(center, params.azimuthal_center()) - radius > params.azimuthal_max_dist {
                        return false;
                    }
                    let (lo, hi) = Projection::azimuthal_cap_box(center, radius, params);
                    return lo.x <= bottom_right.x + slack
                        && hi.x >= top_left.x - slack
                        && lo.y <= top_left.y + slack
                        && hi.y >= bottom_right.y - slack;
                }
                let (lat, lon) = unit_to_lat_lon(center);
                let (south, north) = ((lat - radius).max(-FRAC_PI_2), (lat + radius).min(FRAC_PI_2));
                if proj.lat_to_y(north, params) < bottom_right.y - slack || proj.lat_to_y(south, params) > top_left.y + slack {
                    return false;
                }
                let half_rect = 0.5 * (bottom_right.x - top_left.x);
                if lat.abs() + radius >= FRAC_PI_2 || half_rect >= PI {
                    return true;
                }
                let half_cap = (radius.sin() / lat.cos()).min(1.0).asin();
                let dx = lon - 0.5 * (top_left.x + bottom_right.x);
                (dx - TAU * (dx / TAU).round()).abs() <= half_cap + half_rect + slack
            }
        }
    }

    //the surface_point position of the screen point s (the cursor's logical points, y down): surface_to_screen's inverse
    pub fn screen_to_surface(&self, s: DVec2) -> DVec2 {
        match self.proj {
            ScreenProjection::Globe { min, size, .. } => {
                let d = s - min - size * 0.5;
                DVec2::new(d.x, -d.y)
            }
            ScreenProjection::Flat { cursor_map, px_per_unit, .. } => DVec2::new(
                s.x - self.cursor.x + cursor_map.x * px_per_unit,
                cursor_map.y * px_per_unit - (s.y - self.cursor.y),
            ),
        }
    }

    //the unit point drawn at the surface_point position q, or None where q is off the drawn map
    pub fn surface_to_sphere(&self, q: DVec2) -> Option<DVec3> {
        surface_hit(self.surface_to_screen(q), self.rect, &self.viewport)
    }

    //where the unit point p draws, as project, or None where it is off the drawn map: behind the globe's horizon, past the cylindrical flat map's top or bottom edge, or past the azimuthal disk's rim
    pub fn project_on_map(&self, p: DVec3) -> Option<DVec2> {
        match self.proj {
            ScreenProjection::Globe { .. } => self.project(p),
            ScreenProjection::Flat { proj, params, .. } => {
                let m = proj.unit_to_map(p, params);
                proj.on_map(m, params).then(|| self.flat_point(m))
            }
        }
    }

    //where the unit point p draws, in the cursor's logical points, or None behind the globe
    pub fn project(&self, p: DVec3) -> Option<DVec2> {
        match self.proj {
            ScreenProjection::Globe {
                view_proj,
                eye_dir,
                horizon,
                min,
                size,
            } => {
                if p.dot(eye_dir) < horizon {
                    return None;
                }
                let clip = view_proj * DVec4::new(p.x, p.y, p.z, 1.0);
                if clip.w <= 0.0 {
                    return None;
                }
                let ndc = DVec2::new(clip.x, clip.y) / clip.w;
                Some(min + DVec2::new(ndc.x + 1.0, 1.0 - ndc.y) * 0.5 * size)
            }
            ScreenProjection::Flat { proj, params, .. } => Some(self.flat_point(proj.unit_to_map(p, params))),
        }
    }

    //where the flat map's point m draws, in the cursor's logical points: on a repeating map, the copy of it nearest the cursor
    fn flat_point(&self, m: DVec2) -> DVec2 {
        let ScreenProjection::Flat {
            proj,
            cursor_map,
            px_per_unit,
            ..
        } = self.proj
        else {
            unreachable!("flat_point on the globe")
        };
        let dx = m.x - cursor_map.x;
        let dx = if proj.repeats() { dx - TAU * (dx / TAU).round() } else { dx };
        self.cursor + DVec2::new(dx, cursor_map.y - m.y) * px_per_unit
    }

    //a flat marker's drawn radius in logical pixels, as sprites.wgsl sizes it
    fn marker_radius(&self, marker: &Marker) -> f64 {
        match marker.style.size {
            MarkerSize::Px(r) => r as f64,
            MarkerSize::Surface { radius_rad, min_px, max_px } => (radius_rad * self.local_px_per_rad(dvec(marker.pos)))
                .max(min_px as f64)
                .min(max_px as f64),
            MarkerSize::Decal { .. } => 0.0,
        }
    }

    //the box on screen (left, top, right, bottom; logical pixels, y down) a marker draws in, as sprites.wgsl draws it, given its icon's atlas rect (a zero width for a disk): a flat one's disk, or its icon at the icon's aspect where it stands upright (the circle's square where it turns), round its projection; a decal's disk on the surface, sampled at its center and round its rim and projected, only the samples on the drawn map counting. None where it draws nothing: transparent, of no size, behind the globe or off the map, or a decal under its least size
    pub fn marker_box(&self, marker: &Marker, icon: [u16; 4]) -> Option<[f64; 4]> {
        if marker.style.color.alpha() <= 0.0 {
            return None;
        }
        if let MarkerSize::Decal { radius_rad, min_px } = marker.style.size {
            if radius_rad <= 0.0 || radius_rad * self.local_px_per_rad(dvec(marker.pos)) < min_px as f64 {
                return None;
            }
            let east = local_east(dvec(marker.pos));
            let start = self.surface_near(dvec(marker.pos), None);
            let (mut lo, mut hi) = (DVec2::INFINITY, DVec2::NEG_INFINITY);
            for k in 0..=DECAL_BOX_SAMPLES {
                let p = if k == DECAL_BOX_SAMPLES {
                    dvec(marker.pos)
                } else {
                    exp_map(
                        dvec(marker.pos),
                        east,
                        DVec2::from_angle(TAU * k as f64 / DECAL_BOX_SAMPLES as f64) * radius_rad,
                    )
                };
                if self.project_on_map(p).is_none() {
                    continue;
                }
                let q = self.surface_to_screen(self.surface_near(p, Some(start)));
                (lo, hi) = (lo.min(q), hi.max(q));
            }
            return (lo.x <= hi.x).then_some([lo.x, lo.y, hi.x, hi.y]);
        }
        let radius = self.marker_radius(marker);
        let c = self.project(dvec(marker.pos)).filter(|_| radius > 0.0)?;
        let upright = matches!(marker.rotation, Rotation::ScreenUp);
        let extent = if icon[2] > 0 && upright {
            let size = DVec2::new(icon[2] as f64, icon[3] as f64);
            size / size.max_element()
        } else {
            DVec2::ONE
        };
        let half = extent * radius;
        Some([c.x - half.x, c.y - half.y, c.x + half.x, c.y + half.y])
    }

    //whether a decal of radius_rad at pos, drawn (sprites.wgsl hides it below min_px at the larger local scale there), covers the surface point p under the cursor: p within its radius on the surface, grown by margin pixels at that scale. the test runs on the sphere, the cursor inverted onto it rather than the decal projected, so it is exact however the projection stretches or cuts the decal
    fn decal_covers(&self, pos: DVec3, radius_rad: f64, min_px: f32, p: DVec3, margin: f64) -> bool {
        let px_per_rad = self.local_px_per_rad(pos);
        radius_rad > 0.0 && radius_rad * px_per_rad >= min_px as f64 && spherical_distance(pos, p) <= radius_rad + margin / px_per_rad.max(1e-9)
    }

    //radians of surface per logical pixel at the view's center (the zoom level): uniform across the view, as ScaleRange tests against
    pub fn rad_per_px(&self) -> f64 {
        self.viewport.angular_span() / self.rect.height as f64
    }

    //logical pixels per radian of surface around the unit point p: the larger of the north-south and east-west scales. mirrors local_px_per_rad in sprite_screen.wgsl, which works in physical pixels
    pub fn local_px_per_rad(&self, p: DVec3) -> f64 {
        let (north, east) = self.local_scales(p);
        north.max(east)
    }

    //logical pixels per radian of surface that the smaller of local_scales' two, which a fitted label sizes by, exceeds at no point of the drawn map, with a percent to spare for their finite differences: the globe's scales peak at the point facing the eye, the equirectangular map's north-south scale is the same everywhere, and the Mercator map's scales peak at its top and bottom edges. the azimuthal map scales by 1 along its radius and by azimuthal_stretch across it, growing to its rim; of two perpendicular directions' scales, whose squares sum to the two's, the smaller is at most their root mean square
    pub fn max_fit_px_per_rad(&self) -> f64 {
        self.max_fit_px_per_rad
    }

    fn find_max_fit_px_per_rad(&self) -> f64 {
        let bound = match self.proj {
            ScreenProjection::Globe { eye_dir, .. } => self.local_px_per_rad(eye_dir),
            ScreenProjection::Flat {
                proj: Projection::AzimuthalEquidistant,
                params,
                px_per_unit,
                ..
            } => px_per_unit * ((1.0 + azimuthal_stretch(params.azimuthal_max_dist).powi(2)) / 2.0).sqrt(),
            ScreenProjection::Flat {
                proj, params, px_per_unit, ..
            } => px_per_unit * proj.map_y_per_lat((params.mercator_max_lat + SURFACE_STEP_RAD).min(FRAC_PI_2), params),
        };
        bound * 1.01
    }

    //logical pixels per radian of surface that neither of local_scales' two exceeds anywhere in the cap of this center and angular radius, with a percent to spare: the globe's peak at the point facing the eye; the cylindrical maps' east-west scale grows with the secant of the latitude, so it peaks at the cap's point farthest from the equator (on the Mercator map, which scales north-south alike, no farther than its cut-off), over the equirectangular map's north-south scale; the azimuthal map's stretch peaks at the cap's point farthest from its center, no farther than its rim
    pub fn max_px_per_rad_in_cap(&self, center: DVec3, radius: f64) -> f64 {
        let bound = match self.proj {
            ScreenProjection::Globe { .. } => return self.max_fit_px_per_rad, //the same peak, with the same percent
            ScreenProjection::Flat {
                proj: Projection::AzimuthalEquidistant,
                params,
                px_per_unit,
                ..
            } => {
                let reach = (spherical_distance(center, params.azimuthal_center()) + radius).min(params.azimuthal_max_dist);
                px_per_unit * azimuthal_stretch(reach)
            }
            ScreenProjection::Flat {
                proj, params, px_per_unit, ..
            } => {
                let mut lat = (center.y.clamp(-1.0, 1.0).asin().abs() + radius).min(FRAC_PI_2);
                if proj == Projection::Mercator {
                    lat = lat.min((params.mercator_max_lat + SURFACE_STEP_RAD).min(FRAC_PI_2));
                }
                px_per_unit * (1.0 / lat.cos()).max(proj.map_y_per_lat(lat, params))
            }
        };
        bound * 1.01
    }

    //logical pixels per radian of surface around the unit point p, north-south and east-west. mirrors local_scales in sprite_screen.wgsl
    pub fn local_scales(&self, p: DVec3) -> (f64, f64) {
        let east = local_east(p);
        let north = p.cross(east);
        let (lon, at) = match self.proj {
            ScreenProjection::Globe { .. } => (0.0, self.surface_point(p, 0.0)),
            ScreenProjection::Flat {
                proj, params, px_per_unit, ..
            } => {
                let m = proj.unit_to_map(p, params);
                (m.x, m * px_per_unit)
            }
        };
        let step = |t: DVec3| (self.surface_point((p + t * SURFACE_STEP_RAD).normalize(), lon) - at).length();
        (step(north) / SURFACE_STEP_RAD, step(east) / SURFACE_STEP_RAD)
    }

    //where the unit point p draws, in logical pixels from an origin fixed for this screen (the map's origin in the flat views), on or behind the globe; in the repeating flat views its longitude is unwrapped to the period nearest near_lon. mirrors screen_point in sprite_screen.wgsl
    fn surface_point(&self, p: DVec3, near_lon: f64) -> DVec2 {
        match self.proj {
            ScreenProjection::Globe { view_proj, size, .. } => {
                let clip = view_proj * DVec4::new(p.x, p.y, p.z, 1.0);
                DVec2::new(clip.x, clip.y) / clip.w * 0.5 * size
            }
            ScreenProjection::Flat {
                proj, params, px_per_unit, ..
            } => {
                let m = proj.unit_to_map(p, params);
                let x = if proj.repeats() {
                    m.x - TAU * ((m.x - near_lon) / TAU).round()
                } else {
                    m.x
                };
                DVec2::new(x, m.y) * px_per_unit
            }
        }
    }

    //where the unit point p draws, as surface_point, continuing a walk along a line from the previous point's: in the flat view unwrapped to the period nearest it, or for the walk's first point to the copy nearest the cursor
    pub fn surface_near(&self, p: DVec3, prev: Option<DVec2>) -> DVec2 {
        let near_lon = match self.proj {
            ScreenProjection::Globe { .. } => 0.0,
            ScreenProjection::Flat { cursor_map, px_per_unit, .. } => prev.map_or(cursor_map.x, |q| q.x / px_per_unit),
        };
        self.surface_point(p, near_lon)
    }

    //a surface_point position in the cursor's logical points, y down, as project gives
    pub fn surface_to_screen(&self, q: DVec2) -> DVec2 {
        match self.proj {
            ScreenProjection::Globe { min, size, .. } => min + size * 0.5 + DVec2::new(q.x, -q.y),
            ScreenProjection::Flat { cursor_map, px_per_unit, .. } => {
                self.cursor + DVec2::new(q.x - cursor_map.x * px_per_unit, cursor_map.y * px_per_unit - q.y)
            }
        }
    }

    //the unit screen direction (y up) of the surface step from p along the unit tangent t, or None where it foreshortens to nothing. mirrors step_dir in sprite_screen.wgsl, which turns a glyph; tangent_toward inverts it. used by bruhl_wgpu's tests
    pub fn step_dir(&self, p: DVec3, t: DVec3) -> Option<DVec2> {
        let d = self.surface_step(p, t);
        (d.length() >= 1e-9).then(|| d.normalize())
    }

    //logical pixels on screen per radian of surface stepped from p along the unit tangent t
    pub fn step_px(&self, p: DVec3, t: DVec3) -> f64 {
        self.surface_step(p, t).length() / SURFACE_STEP_RAD
    }

    //the on-screen displacement (y up) of a SURFACE_STEP_RAD step from p along the unit tangent t
    fn surface_step(&self, p: DVec3, t: DVec3) -> DVec2 {
        let lon = match self.proj {
            ScreenProjection::Globe { .. } => 0.0,
            ScreenProjection::Flat { proj, params, .. } => proj.unit_to_map(p, params).x,
        };
        self.surface_point((p + t * SURFACE_STEP_RAD).normalize(), lon) - self.surface_point(p, lon)
    }

    //the unit tangent at p whose step_dir is the unit screen direction dir (y up), solving the local map from surface steps to screen steps, or None where it foreshortens to a line
    pub fn tangent_toward(&self, p: DVec3, dir: DVec2) -> Option<DVec3> {
        let east = local_east(p);
        let north = p.cross(east);
        let lon = match self.proj {
            ScreenProjection::Globe { .. } => 0.0,
            ScreenProjection::Flat { proj, params, .. } => proj.unit_to_map(p, params).x,
        };
        let at = self.surface_point(p, lon);
        let step = |t: DVec3| self.surface_point((p + t * SURFACE_STEP_RAD).normalize(), lon) - at;
        let (se, sn) = (step(east), step(north));
        let det = se.perp_dot(sn);
        if det.abs() < 1e-12 {
            return None;
        }
        (east * dir.perp_dot(sn) / det + north * se.perp_dot(dir) / det).try_normalize()
    }

    //the screen distance from the cursor to the arc a->b, given q, the arc's nearest point to the surface point under the cursor. the arc is taken as straight on screen around q, which holds within a pick tolerance
    fn arc_distance(&self, q: DVec3, a: DVec3, b: DVec3) -> Option<f64> {
        let at = self.project(q)?;
        let to_cursor = self.cursor - at;
        let point_distance = Some(to_cursor.length());
        if q == a || q == b {
            return point_distance; //past an end, the nearest point is the end itself
        }
        let Some(tangent) = a.cross(b).cross(q).try_normalize() else {
            return point_distance;
        };
        let Some(dir) = self
            .project((q + tangent * TANGENT_STEP_RAD).normalize())
            .and_then(|ahead| (ahead - at).try_normalize())
        else {
            return point_distance;
        };
        Some(dir.perp_dot(to_cursor).abs())
    }
}

//the screen types as glam's vectors, which the math here works in
pub fn vec2(p: ScreenPos) -> Vec2 {
    Vec2::new(p.x, p.y)
}

pub fn screen_pos(v: Vec2) -> ScreenPos {
    ScreenPos::new(v.x, v.y)
}

pub fn rect_size(rect: Rect) -> Vec2 {
    Vec2::new(rect.width, rect.height)
}

///The sphere point drawn under the cursor by viewport drawn in rect, or None off the globe or the map.
pub fn cursor_to_surface(cursor: ScreenPos, rect: Rect, viewport: &Viewport) -> Option<Point> {
    surface_hit(vec2(cursor).as_dvec2(), rect, viewport).map(to_point)
}

///Where viewport drawn in rect draws the sphere point p, in the cursor's logical pixels: cursor_to_surface's inverse. None behind the globe's horizon or off the flat map. A point outside rect is still returned, for the caller to clip; on a cylindrical map, which repeats in longitude, it is the copy nearest the rect's center.
pub fn surface_to_screen(p: Point, rect: Rect, viewport: &Viewport) -> Option<ScreenPos> {
    let screen = Screen::new(vec2(rect.center()), rect, viewport)?;
    screen.project_on_map(dvec(p)).map(|s| ScreenPos::new(s.x as f32, s.y as f32))
}

//cursor_to_surface on an f64 cursor, so a point that is already f64 keeps its precision. like drawing, it sees the viewport kept in range at the rect's aspect
pub fn surface_hit(cursor_in_rect: DVec2, rect: Rect, viewport: &Viewport) -> Option<DVec3> {
    if rect.width <= 0.0 || rect.height <= 0.0 {
        return None;
    }
    let viewport = &viewport.clamped((rect.width / rect.height) as f64);
    match viewport.view {
        View::Globe => cursor_to_sphere(cursor_in_rect, rect, &viewport.globe),
        View::Flat(proj) => cursor_to_map(cursor_in_rect, rect, &viewport.flat, proj),
    }
}

//invert the orthographic map window: cursor -> map-plane point -> unit vector
//None off the map: above/below the cylindrical maps (longitude wraps, so any horizontal position is on them), or past the azimuthal disk's rim
fn cursor_to_map(cursor_in_rect: DVec2, rect: Rect, camera: &Camera2D, proj: Projection) -> Option<DVec3> {
    let m = cursor_map_point(cursor_in_rect, rect, camera)?;
    proj.map_to_unit(m, camera.params)
}

//the map-plane point (lon, y on the cylindrical maps) under the cursor, on or off the map; None for an empty rect
pub fn cursor_map_point(cursor_in_rect: DVec2, rect: Rect, camera: &Camera2D) -> Option<DVec2> {
    let (ndc, aspect) = cursor_ndc(cursor_in_rect, rect)?;
    Some(DVec2::new(
        camera.center_lon + ndc.x * camera.height * aspect / 2.0,
        camera.center_y + ndc.y * camera.height / 2.0,
    ))
}

//the cursor in normalized device coordinates (x right, y up, both in [-1, 1] over the rect) and the rect's aspect ratio; None for an empty rect
fn cursor_ndc(cursor_in_rect: DVec2, rect: Rect) -> Option<(DVec2, f64)> {
    let width = rect.width as f64;
    let height = rect.height as f64;
    if width <= 0.0 || height <= 0.0 {
        return None;
    }
    let cx = cursor_in_rect.x - rect.min.x as f64; //0 == left
    let cy = cursor_in_rect.y - rect.min.y as f64; //0 == top
    let ndc = DVec2::new(2.0 * cx / width - 1.0, 1.0 - 2.0 * cy / height);
    Some((ndc, width / height))
}

//construct a ray from the cursor and intersect it with the sphere
fn cursor_to_sphere(cursor_in_rect: DVec2, rect: Rect, camera: &Camera) -> Option<DVec3> {
    let (ndc, aspect) = cursor_ndc(cursor_in_rect, rect)?;
    ndc_to_sphere(ndc, aspect, camera, false)
}

//the sphere point the ray through ndc first meets. with graze, a ray that misses by a rounding error, as one aimed at the limb may, takes its point nearest the sphere, the limb's point, instead of None
fn ndc_to_sphere(ndc: DVec2, aspect: f64, camera: &Camera, graze: bool) -> Option<DVec3> {
    let h = (camera.fov_y_rad / 2.0).tan(); //view frustum half-height
    let dir_cam = DVec3::new(ndc.x * h * aspect, ndc.y * h, -1.0); //ray direction relative to the camera

    let view = camera.view(); //world -> camera transformation matrix
    let view_rot = DMat3::from_cols(view.x_axis.truncate(), view.y_axis.truncate(), view.z_axis.truncate()); //extract only the rotation
    let dir_world = view_rot.transpose() * dir_cam; //camera -> world; inversion == transposition for pure rotation
    let dir = dir_world.normalize();

    let origin = camera.eye(); //camera position (ray = origin + dir)

    //solve the second-degree polinomial we get by substituting the ray into the sphere: t^2 + 2b·t + c = 0
    let b = dir.dot(origin);
    let c = origin.dot(origin) - 1.0;
    let mut disc = b * b - c; //discriminant
    if disc < 0.0 {
        if !graze {
            return None; //ray misses the sphere
        }
        disc = 0.0;
    }
    let t = -b - disc.sqrt(); //minus to get the closest hit
    debug_assert!(
        t > 0.0,
        "Sphere is behind the camera: eye should be outside the unit sphere and aimed at the origin"
    );
    if t <= 0.0 {
        return None;
    }
    Some((origin + dir * t).normalize()) //coordinates of intersection point
}

//the outline of what the viewport shows in rect, as a closed ring of sphere points (the first again last) going round the rect clockwise from its top left corner: along the ray from the rect's middle to each of OUTLINE_SAMPLES points per side of its border, the farthest point drawn on the map. so a globe whose limb fits inside the rect gives its limb, and a flat map's edge inside the rect is followed. empty for an empty rect, or a view whose middle is off the map. found in closed form, the globe's limb being a circle about the middle in the camera's tangent plane and the flat map's edge a line or circle in the map plane, both linear in the cursor
pub fn view_outline(rect: Rect, viewport: &Viewport) -> Vec<DVec3> {
    if rect.width <= 0.0 || rect.height <= 0.0 {
        return Vec::new();
    }
    let aspect = (rect.width / rect.height) as f64;
    let viewport = viewport.clamped(aspect);
    //the border's points in ndc (y up)
    let corners = [DVec2::new(-1.0, 1.0), DVec2::new(1.0, 1.0), DVec2::new(1.0, -1.0), DVec2::new(-1.0, -1.0)];
    let border = (0..=4 * OUTLINE_SAMPLES).map(|k| {
        let (side, t) = ((k / OUTLINE_SAMPLES) % 4, (k % OUTLINE_SAMPLES) as f64 / OUTLINE_SAMPLES as f64);
        corners[side].lerp(corners[(side + 1) % 4], t)
    });
    match viewport.view {
        View::Globe => {
            let camera = &viewport.globe;
            let h = (camera.fov_y_rad / 2.0).tan();
            let limb = 1.0 / (camera.distance * camera.distance - 1.0).sqrt(); //the limb's radius in the camera's tangent plane at unit depth, as dir_cam's x and y: tan of its half-angle asin(1/distance)
            border
                .filter_map(|ndc| {
                    let reach = (ndc * DVec2::new(h * aspect, h)).length();
                    ndc_to_sphere(ndc * (limb / reach).min(1.0), aspect, camera, true)
                })
                .collect()
        }
        View::Flat(proj) => {
            let (camera, params) = (&viewport.flat, viewport.flat.params);
            let center = DVec2::new(camera.center_lon, camera.center_y);
            if !proj.on_map(center, params) {
                return Vec::new();
            }
            let half = DVec2::new(camera.height * aspect / 2.0, camera.height / 2.0);
            border
                .map(|ndc| {
                    let d = ndc * half; //from the middle to the border, in the map plane
                    let m = center + d;
                    let reach = if proj.on_map(m, params) {
                        1.0
                    } else if proj == Projection::AzimuthalEquidistant {
                        //|center + s d| = the disk's radius, for the root past the middle (which is inside it)
                        let (a, b, c) = (
                            d.length_squared(),
                            center.dot(d),
                            center.length_squared() - params.azimuthal_max_dist.powi(2),
                        );
                        (-b + (b * b - a * c).max(0.0).sqrt()) / a
                    } else {
                        (proj.y_limit(params).copysign(d.y) - center.y) / d.y
                    };
                    proj.map_to_unit_unclipped(center + d * reach.clamp(0.0, 1.0), params)
                })
                .collect()
        }
    }
}

///The angular radius (radians) on the sphere of a circle of pixels logical pixels round the cursor, or None with the cursor off the globe or the map. The largest of the four axis-aligned offsets'.
pub fn pixel_radius_to_rad(cursor: ScreenPos, rect: Rect, viewport: &Viewport, pixels: f64) -> Option<f64> {
    let at = |dx: f64, dy: f64| surface_hit(DVec2::new((cursor.x + dx as f32) as f64, (cursor.y + dy as f32) as f64), rect, viewport);
    let center = at(0.0, 0.0)?;
    let mut max_ang = 0.0_f64;
    for (dx, dy) in [(pixels, 0.0), (-pixels, 0.0), (0.0, pixels), (0.0, -pixels)] {
        if let Some(hit) = at(dx, dy) {
            max_ang = max_ang.max(spherical_distance(center, hit));
        }
    }
    (max_ang > 0.0).then_some(max_ang)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        Area, Color, Edge, LABEL_Z, MARKER_Z, MapBuilder, MapMode, Marker, MarkerStyle, Vertex, VertexId, sphere::primitives::lat_lon_to_unit,
    };
    use crate::{
        map::{Rect, ScreenPos},
        pick::{screen_pos, vec2},
        sphere::primitives::{dvec, to_point, to_points},
    };
    use std::{f64::consts::PI, sync::Arc};

    fn rect_100() -> Rect {
        Rect::new(ScreenPos::new(0.0, 0.0), 100.0, 100.0)
    }

    #[test]
    fn center_hits_front_pole() {
        let camera = Camera::default();
        let hit = cursor_to_surface(screen_pos(Vec2::new(50.0, 50.0)), rect_100(), &Viewport::globe(camera)).expect("center should hit");
        let expected = camera.eye().normalize();
        assert!((dvec(hit) - expected).length() < 1e-9, "expected {expected:?}, got {:?}", dvec(hit));
    }

    #[test]
    fn pixel_radius_grows_when_zoomed_out() {
        let mut camera = Camera::default();
        let near = pixel_radius_to_rad(screen_pos(Vec2::new(50.0, 50.0)), rect_100(), &Viewport::globe(camera), 8.0).expect("center hits the sphere");
        camera.distance *= 1.6; //zoom out -> a pixel spans more of the sphere
        let far = pixel_radius_to_rad(screen_pos(Vec2::new(50.0, 50.0)), rect_100(), &Viewport::globe(camera), 8.0).expect("center hits the sphere");
        assert!(far > near, "zooming out should widen the pixel snap radius ({near} -> {far})");
        assert!(near > 0.0);
    }

    #[test]
    fn pixel_radius_off_globe_is_none() {
        let camera = Camera::default();
        assert!(pixel_radius_to_rad(screen_pos(Vec2::new(0.0, 0.0)), rect_100(), &Viewport::globe(camera), 8.0).is_none());
    }

    #[test]
    fn far_corner_misses() {
        let camera = Camera::default();
        assert!(cursor_to_surface(screen_pos(Vec2::new(0.0, 0.0)), rect_100(), &Viewport::globe(camera)).is_none());
        assert!(cursor_to_surface(screen_pos(Vec2::new(99.0, 99.0)), rect_100(), &Viewport::globe(camera)).is_none());
    }

    #[test]
    fn flat_center_hits_camera_center() {
        let camera = Camera2D {
            center_lon: 0.4,
            center_y: -0.2,
            height: 1.0,
            ..Camera2D::default()
        };
        let hit = cursor_to_surface(
            screen_pos(Vec2::new(50.0, 50.0)),
            rect_100(),
            &Viewport::flat(camera, Projection::Equirectangular),
        )
        .expect("center is on the map");
        let expected = lat_lon_to_unit(-0.2, 0.4);
        assert!((dvec(hit) - expected).length() < 1e-9, "expected {expected:?}, got {:?}", dvec(hit));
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
        let hit = cursor_to_surface(
            screen_pos(Vec2::new(50.0, 50.0)),
            rect_100(),
            &Viewport::flat(camera, Projection::Mercator),
        )
        .expect("center is on the map");
        let expected = lat_lon_to_unit(0.5, 0.4);
        assert!((dvec(hit) - expected).length() < 1e-9, "expected {expected:?}, got {:?}", dvec(hit));
        //above the Mercator map edge there is no surface
        let edge = Camera2D {
            center_y: Projection::Mercator.y_limit(ProjectionParams::default()),
            height: 0.01,
            ..camera
        };
        assert!(cursor_to_surface(screen_pos(Vec2::new(50.0, 10.0)), rect_100(), &Viewport::flat(edge, Projection::Mercator)).is_none());
    }

    #[test]
    fn flat_letterbox_is_off_globe() {
        //full map height in a square viewport: the window spans lat +-PI/2 exactly, lon +-PI/2 only
        let camera = Camera2D {
            height: PI,
            ..Camera2D::default()
        };
        //top edge maps to lat = PI/2: still on the map
        assert!(
            cursor_to_surface(
                screen_pos(Vec2::new(50.0, 0.0)),
                rect_100(),
                &Viewport::flat(camera, Projection::Equirectangular)
            )
            .is_some()
        );
        //zoomed out past the map, the window's top-left corner lies outside it
        let zoomed_out = Camera2D {
            height: 4.0,
            ..Camera2D::default()
        };
        assert!(
            cursor_to_surface(
                screen_pos(Vec2::new(1.0, 1.0)),
                rect_100(),
                &Viewport::flat(zoomed_out, Projection::Equirectangular)
            )
            .is_none()
        );
    }

    #[test]
    fn flat_picking_wraps_across_the_seam() {
        let camera = Camera2D {
            center_lon: PI, //the antimeridian in the middle of the window
            height: 1.0,
            ..Camera2D::default()
        };
        //three quarters across: ndc_x = 0.5 -> lon = PI + 0.25, i.e. wrapped to -PI + 0.25
        let hit = cursor_to_surface(
            screen_pos(Vec2::new(75.0, 50.0)),
            rect_100(),
            &Viewport::flat(camera, Projection::Equirectangular),
        )
        .expect("east of the seam is on the map");
        let expected = lat_lon_to_unit(0.0, -PI + 0.25);
        assert!((dvec(hit) - expected).length() < 1e-9, "expected {expected:?}, got {:?}", dvec(hit));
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
            screen_pos(Vec2::new(50.0, 50.0)),
            rect_100(),
            &Viewport::flat(near_cam, Projection::Equirectangular),
            8.0,
        )
        .expect("center is on the map");
        let far = pixel_radius_to_rad(
            screen_pos(Vec2::new(50.0, 50.0)),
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
        let r = pixel_radius_to_rad(screen_pos(Vec2::new(50.0, 50.0)), rect_100(), &view, 8.0).expect("center is on the map");
        //vertical displacement: 8 px of a 100 px viewport spanning 0.2 rad
        let vertical = 8.0 / 100.0 * 0.2;
        assert!(
            (r - vertical).abs() < 1e-6,
            "expected the vertical offset {vertical} to dominate, got {r}"
        );
    }

    const SIDE: f32 = 400.0;

    fn rect_400() -> Rect {
        Rect::new(ScreenPos::new(10.0, 20.0), SIDE, SIDE) //off the origin, so a rect-relative slip shows
    }

    fn deg(lat: f64, lon: f64) -> DVec3 {
        lat_lon_to_unit(lat.to_radians(), lon.to_radians())
    }

    fn style(radius_px: f32) -> MarkerStyle {
        MarkerStyle::disk(Color::WHITE, radius_px)
    }

    //the sphere cut in two along the equator: north is AreaId(0), south AreaId(1), and EdgeId(0) runs east from lon 0 to lon 120
    fn hemispheres() -> Map {
        hemispheres_turned(|p| p)
    }

    //hemispheres with every vertex moved by turn, a rotation
    fn hemispheres_turned(turn: impl Fn(DVec3) -> DVec3) -> Map {
        let vertices = [(0.0, 0), (120.0, 1), (-120.0, 2)]
            .map(|(lon, tag)| Vertex {
                pos: to_point(turn(deg(0.0, lon))),
                tag,
            })
            .to_vec();
        let edge = |v0, v1| Edge {
            v0: VertexId(v0),
            v1: VertexId(v1),
            tag: v0 as u64,
        };
        let north = vec![(EdgeId(0), false), (EdgeId(1), false), (EdgeId(2), false)];
        let south = vec![(EdgeId(2), true), (EdgeId(1), true), (EdgeId(0), true)];
        MapBuilder {
            vertices,
            edges: vec![edge(0, 1), edge(1, 2), edge(2, 0)],
            areas: vec![
                Area {
                    cycles: vec![north],
                    tag: 0,
                    id: None,
                },
                Area {
                    cycles: vec![south],
                    tag: 1,
                    id: None,
                },
            ],
            ..MapBuilder::default()
        }
        .build()
    }

    //where p draws in the viewport
    fn screen_of(p: DVec3, viewport: &Viewport) -> Vec2 {
        let rect = rect_400();
        let screen = Screen::new(vec2(rect.center()), rect, viewport).unwrap();
        screen.project(p).expect("in front of the globe").as_vec2()
    }

    fn pick_at(cursor: Vec2, viewport: &Viewport, map: &Map, mode: &MapMode, markers: &[&Markers]) -> Option<HitTarget> {
        let edge_shown = |e| mode.edge_shown(e);
        pick(
            cursor,
            rect_400(),
            viewport,
            &[map],
            |_, e| edge_shown(e),
            |_, _| false,
            markers,
            |_, _| false,
            |_, _| None,
            None,
            PickOptions::default(),
        )
        .map(|hit| hit.target)
    }

    //a label the view found under the cursor lies over a marker of a lower z, or of its z unless it is warped text, and else under it; with labels left out of the options, or no marker hit, the other is taken
    #[test]
    fn a_label_is_picked_over_a_marker_by_draw_order() {
        let (mode, view) = (MapMode::new(Arc::new(hemispheres())), Viewport::globe(Camera::default()));
        let map = mode.map();
        let mut set = Markers::new();
        let id = set.add(Marker::new(to_point(deg(20.0, 10.0)), MarkerStyle::disk(Color::WHITE, 6.0)));
        let marker = HitTarget::Marker { set: set.id(), id };
        let center = screen_of(deg(20.0, 10.0), &view);
        let pick_with = |label: Option<LabelHit>, markers: &[&Markers], options: PickOptions| {
            pick(
                center,
                rect_400(),
                &view,
                &[map],
                |_, e| mode.edge_shown(e),
                |_, _| false,
                markers,
                |_, _| false,
                |_, _| None,
                label,
                options,
            )
            .map(|h| h.target)
        };
        let label = HitTarget::Label {
            set: 7,
            id: LabelId::default(),
            attached: None,
        };
        let at = |z: i32, warped: bool| Some(LabelHit { z, warped, target: label });
        let all = PickOptions::default();
        assert_eq!(pick_with(at(MARKER_Z + 1, true), &[&set], all), Some(label));
        assert_eq!(
            pick_with(at(MARKER_Z, false), &[&set], all),
            Some(label),
            "flat text over a marker of its z"
        );
        assert_eq!(pick_with(at(MARKER_Z, true), &[&set], all), Some(marker), "warped text under it");
        assert_eq!(pick_with(at(MARKER_Z - 1, false), &[&set], all), Some(marker));
        assert_eq!(pick_with(at(MARKER_Z - 1, false), &[], all), Some(label), "no marker hit");
        let no_labels = PickOptions { labels: false, ..all };
        assert_eq!(
            pick_with(at(LABEL_Z, false), &[], no_labels),
            Some(HitTarget::Area { layer: 0, id: AreaId(0) })
        );
    }

    fn flat(center_lat: f64, center_lon: f64, height: f64, proj: Projection) -> Viewport {
        let params = ProjectionParams::default();
        Viewport::flat(
            Camera2D {
                center_lon,
                center_y: proj.lat_to_y(center_lat, params),
                height,
                params,
            },
            proj,
        )
    }

    //an azimuthal view centered on (lat, lon) degrees with the bearing (degrees) up, of the radius (radians) and height
    fn azimuthal(lat: f64, lon: f64, bearing: f64, max_dist: f64, height: f64) -> Viewport {
        let mut params = ProjectionParams {
            azimuthal_max_dist: max_dist,
            ..ProjectionParams::default()
        };
        params.set_azimuthal_frame(lat.to_radians(), lon.to_radians(), bearing.to_radians());
        Viewport::flat(
            Camera2D {
                height,
                params,
                ..Camera2D::default()
            },
            Projection::AzimuthalEquidistant,
        )
    }

    //the azimuthal view's middle is its center, a pixel's distance from the middle is its point's great-circle distance from the center, and past the rim nothing is hit
    #[test]
    fn the_azimuthal_cursor_measures_distance_from_its_center() {
        let view = azimuthal(48.0, 2.0, 30.0, 2.0, 4.0);
        let center = view.flat.params.azimuthal_center();
        let at = |x: f32, y: f32| cursor_to_surface(screen_pos(Vec2::new(x, y)), rect_100(), &view).map(dvec);
        assert!(spherical_distance(at(50.0, 50.0).unwrap(), center) < 1e-12);
        let units_per_px = 4.0 / 100.0;
        for (x, y) in [(70.0, 50.0), (50.0, 15.0), (30.0, 80.0)] {
            let px = (x as f64 - 50.0).hypot(y as f64 - 50.0);
            let d = spherical_distance(at(x, y).unwrap(), center);
            assert!((d - px * units_per_px).abs() < 1e-9, "({x}, {y}): {d}");
        }
        assert!(at(2.0, 2.0).is_none(), "the corner is past the rim");
    }

    //the CPU projection the pick measures with is the inverse of the cursor inversion, in every view, across the flat seam too
    #[test]
    fn the_screen_projection_inverts_cursor_to_surface() {
        let viewports = [
            Viewport::globe(Camera {
                yaw: 0.4,
                pitch: -0.3,
                ..Camera::default()
            }),
            flat(0.2, PI - 0.1, 1.5, Projection::Equirectangular),
            flat(0.6, -2.0, 0.8, Projection::Mercator),
            azimuthal(-30.0, 170.0, -60.0, PI, 1.5),
        ];
        for viewport in &viewports {
            let (lat, lon) = viewport.center_lat_lon();
            for (dlat, dlon) in [(0.0, 0.0), (0.2, 0.3), (-0.25, -0.4), (0.1, 0.5)] {
                let p = lat_lon_to_unit(lat + dlat, lon + dlon);
                let at = screen_of(p, viewport);
                let back = cursor_to_surface(screen_pos(at), rect_400(), viewport).map(dvec).expect("on the surface");
                assert!(spherical_distance(back, p) < 1e-5, "{:?}: {p:?} came back as {back:?}", viewport.view);
            }
        }
    }

    //surface_to_screen undoes cursor_to_surface in every view, and finds nothing behind the globe, past Mercator's edge or past the azimuthal rim
    #[test]
    fn surface_to_screen_inverts_cursor_to_surface() {
        let viewports = [
            Viewport::globe(Camera {
                yaw: 0.4,
                pitch: -0.3,
                ..Camera::default()
            }),
            flat(0.2, PI - 0.1, 1.5, Projection::Equirectangular),
            flat(0.6, -2.0, 0.8, Projection::Mercator),
            azimuthal(-30.0, 170.0, -60.0, PI, 1.5),
        ];
        for viewport in &viewports {
            for (x, y) in [(210.0, 220.0), (160.0, 280.0), (270.0, 180.0)] {
                let cursor = ScreenPos::new(x, y);
                let p = cursor_to_surface(cursor, rect_400(), viewport).expect("on the surface");
                let back = surface_to_screen(p, rect_400(), viewport).expect("drawn");
                assert!(
                    (vec2(back) - vec2(cursor)).length() < 1e-3,
                    "{:?}: {cursor:?} came back as {back:?}",
                    viewport.view
                );
            }
        }
        let (lat, lon) = viewports[0].center_lat_lon();
        let far_side = -lat_lon_to_unit(lat, lon);
        assert!(surface_to_screen(to_point(far_side), rect_400(), &viewports[0]).is_none());
        assert!(surface_to_screen(Point::from_lat_lon(89.5_f64.to_radians(), 0.0), rect_400(), &viewports[2]).is_none());
        let rim = azimuthal(0.0, 0.0, 0.0, 1.0, 3.0);
        assert!(surface_to_screen(Point::from_lat_lon(0.0, 0.5), rect_400(), &rim).is_some());
        assert!(surface_to_screen(Point::from_lat_lon(0.0, 1.5), rect_400(), &rim).is_none());
    }

    //a cap is reported off the azimuthal view only where none of it is drawn in the rect: every sampled point of the cap drawn within the rect has its cap reported as maybe reaching it
    #[test]
    fn azimuthal_caps_off_the_rect_draw_nothing_in_it() {
        let rect = rect_400();
        for view in [azimuthal(30.0, -20.0, 15.0, 2.0, 1.5), azimuthal(-60.0, 100.0, 0.0, PI, 6.5)] {
            let s = Screen::new(vec2(rect.center()), rect, &view).unwrap();
            let (lo, hi) = (vec2(rect.min).as_dvec2(), vec2(rect.max()).as_dvec2());
            let mut reported = 0;
            for clat in (-80..=80).step_by(20) {
                for clon in (-180..180).step_by(20) {
                    let (center, radius) = (deg(clat as f64, clon as f64), 0.3);
                    if s.cap_may_reach_rect(center, radius) {
                        reported += 1;
                        continue;
                    }
                    let east = local_east(center);
                    for k in 0..48 {
                        for r in [0.0, 0.5, 1.0] {
                            let p = exp_map(center, east, DVec2::from_angle(k as f64 * TAU / 48.0) * radius * r);
                            if let Some(q) = s.project_on_map(p) {
                                assert!(
                                    q.x < lo.x || q.y < lo.y || q.x > hi.x || q.y > hi.y,
                                    "{:?}: the cap at ({clat}, {clon}) draws at {q:?} in the rect",
                                    view.view
                                );
                            }
                        }
                    }
                }
            }
            assert!(reported > 0, "{:?}: some caps are on screen", view.view);
        }
    }

    #[test]
    fn markers_hit_within_their_pixel_radius_and_the_margin() {
        let (mode, view) = (MapMode::new(Arc::new(hemispheres())), Viewport::globe(Camera::default()));
        let map = mode.map().clone();
        let mut set = Markers::new();
        let pos = deg(10.0, 10.0);
        let id = set.add(Marker::new(to_point(pos), style(6.0)));
        let at = screen_of(pos, &view);
        let reach = 6.0 + PickOptions::default().marker_margin_px;
        let hit = pick_at(at + Vec2::new(reach - 0.5, 0.0), &view, &map, &mode, &[&set]);
        assert_eq!(hit, Some(HitTarget::Marker { set: set.id(), id }));
        let miss = pick_at(at + Vec2::new(reach + 0.5, 0.0), &view, &map, &mode, &[&set]);
        assert_eq!(
            miss,
            Some(HitTarget::Area { layer: 0, id: AreaId(0) }),
            "past the disk the pick falls through to the area"
        );
        let full = pick(
            at,
            rect_400(),
            &view,
            &[&map],
            |_, e| mode.edge_shown(e),
            |_, _| false,
            &[&set],
            |_, _| false,
            |_, _| None,
            None,
            PickOptions::default(),
        )
        .unwrap();
        assert!(
            spherical_distance(dvec(full.point.unwrap()), pos) < 1e-6,
            "the hit carries the surface point"
        );
    }

    //overlapping markers resolve by the draw order: a higher z, then a later set over an earlier one, then the order of addition; skipped markers let the pick fall through
    #[test]
    fn the_topmost_drawn_marker_wins() {
        let (mode, view) = (MapMode::new(Arc::new(hemispheres())), Viewport::globe(Camera::default()));
        let map = mode.map().clone();
        let pos = deg(10.0, 10.0);
        let at = screen_of(pos, &view);
        let mut lower = Markers::new();
        let raised = lower.add(Marker {
            z: MARKER_Z + 1,
            ..Marker::new(to_point(pos), style(6.0))
        });
        let first = lower.add(Marker::new(to_point(pos), style(6.0)));
        let later = lower.add(Marker::new(to_point(pos), style(6.0)));
        let mut upper = Markers::new();
        let sunk = upper.add(Marker {
            z: MARKER_Z - 5,
            ..Marker::new(to_point(pos), style(6.0))
        });
        assert_eq!(
            pick_at(at, &view, &map, &mode, &[&lower]),
            Some(HitTarget::Marker { set: lower.id(), id: raised })
        );
        assert_eq!(
            pick_at(at, &view, &map, &mode, &[&lower, &upper]),
            Some(HitTarget::Marker { set: lower.id(), id: raised }),
            "a higher z wins whatever its set"
        );
        upper.set_z(sunk, MARKER_Z + 1);
        assert_eq!(
            pick_at(at, &view, &map, &mode, &[&lower, &upper]),
            Some(HitTarget::Marker { set: upper.id(), id: sunk }),
            "the later set wins a tie"
        );
        lower.set_z(raised, MARKER_Z);
        assert_eq!(
            pick_at(at, &view, &map, &mode, &[&lower]),
            Some(HitTarget::Marker { set: lower.id(), id: later })
        );
        upper.set_pickable(sunk, false);
        lower.set_pickable(later, false);
        assert_eq!(
            pick_at(at, &view, &map, &mode, &[&lower, &upper]),
            Some(HitTarget::Marker { set: lower.id(), id: first })
        );
        for id in [raised, first] {
            lower.set_style(id, MarkerStyle::disk(Color::rgba(1.0, 1.0, 1.0, 0.0), 6.0));
        }
        assert_eq!(
            pick_at(at, &view, &map, &mode, &[&lower, &upper]),
            Some(HitTarget::Area { layer: 0, id: AreaId(0) }),
            "a transparent marker is not drawn"
        );
    }

    //a surface-sized marker is hit at the radius it draws at in this view, which zooming changes, within its pixel bounds
    #[test]
    fn surface_sized_markers_hit_at_their_drawn_radius() {
        let mode = MapMode::new(Arc::new(hemispheres()));
        let map = mode.map().clone();
        let mut set = Markers::new();
        let pos = deg(10.0, 10.0);
        let size = MarkerSize::Surface {
            radius_rad: 0.02,
            min_px: 4.0,
            max_px: 30.0,
        };
        let id = set.add(Marker::new(to_point(pos), style(0.0).with_size(size)));
        for span in [1.2, 0.6] {
            let view = flat(0.0, 0.0, span, Projection::Mercator);
            let rect = rect_400();
            let screen = Screen::new(vec2(rect.center()), rect, &view).unwrap();
            let radius = screen.marker_radius(set.get(id).unwrap());
            let expected = 0.02 * SIDE as f64 / span / 10f64.to_radians().cos(); //Mercator stretches by sec(lat)
            assert!((radius - expected).abs() < 1e-3 * expected, "span {span}: {radius} vs {expected}");
            let at = screen_of(pos, &view);
            let reach = (radius + PickOptions::default().marker_margin_px as f64) as f32;
            assert_eq!(
                pick_at(at + Vec2::new(reach - 0.5, 0.0), &view, &map, &mode, &[&set]),
                Some(HitTarget::Marker { set: set.id(), id })
            );
            assert_ne!(
                pick_at(at + Vec2::new(reach + 0.5, 0.0), &view, &map, &mode, &[&set]),
                Some(HitTarget::Marker { set: set.id(), id })
            );
        }
        let far = Viewport::globe(Camera {
            distance: crate::camera::MAX_DISTANCE,
            ..Camera::default()
        });
        let screen = Screen::new(Vec2::ZERO, rect_400(), &far).unwrap();
        assert_eq!(screen.marker_radius(set.get(id).unwrap()), 4.0, "zoomed out it stops at min_px");
    }

    //the local scale is the larger of the projection's two: isotropic sec(lat) on Mercator, the east-west sec(lat) or the north-south y-scale on equirectangular
    #[test]
    fn the_local_scale_follows_the_projection() {
        let rect = rect_400();
        let px_per_unit = SIDE as f64 / 0.5;
        for (lat, proj) in [
            (0.0, Projection::Mercator),
            (60.0, Projection::Mercator),
            (60.0, Projection::Equirectangular),
        ] {
            let view = flat(0.0, 0.0, 0.5, proj);
            let screen = Screen::new(vec2(rect.min), rect, &view).unwrap();
            let scale = screen.local_px_per_rad(deg(lat, 30.0));
            let expected = px_per_unit / lat.to_radians().cos();
            assert!((scale - expected).abs() < 1e-3 * expected, "{proj:?} at {lat}°: {scale} vs {expected}");
        }
        let globe = Viewport::globe(Camera::default());
        let screen = Screen::new(Vec2::ZERO, rect, &globe).unwrap();
        let center = cursor_to_surface(screen_pos(vec2(rect.center())), rect, &globe).map(dvec).unwrap();
        let one_px = pixel_radius_to_rad(screen_pos(vec2(rect.center())), rect, &globe, 1.0).unwrap();
        let scale = screen.local_px_per_rad(center);
        assert!(
            (scale * one_px - 1.0).abs() < 1e-2,
            "at the globe's center a pixel spans 1/scale radians: {scale} {one_px}"
        );
    }

    //a decal is hit where the cursor's surface point lies within its radius on the surface, however the view stretches or cuts it: in Mercator out to its edge, which reaches farther on screen toward the pole than toward the equator, and on the globe on the part of it still in front of the horizon though its center has gone behind; one drawn too small is not hit
    #[test]
    fn decals_are_hit_on_the_surface_as_drawn() {
        use crate::sphere::primitives::{exp_map, local_east};
        use glam::DVec2;
        let mode = MapMode::new(Arc::new(hemispheres()));
        let map = mode.map().clone();
        let radius = 0.05;
        let mut set = Markers::new();
        let pos = deg(60.0, 10.0);
        let id = set.add(Marker::new(to_point(pos), style(0.0).with_size(MarkerSize::decal(radius))));
        let hit = Some(HitTarget::Marker { set: set.id(), id });
        let mercator = flat(55.0, 10.0, 0.6, Projection::Mercator);
        let rect = rect_400();
        let screen = Screen::new(vec2(rect.center()), rect, &mercator).unwrap();
        let margin = PickOptions::default().marker_margin_px as f64 / screen.local_px_per_rad(pos);
        let at = |pos: DVec3, d: DVec2| exp_map(pos, local_east(pos), d);
        let mut reach_px = Vec::new();
        for dir in [DVec2::Y, -DVec2::Y, DVec2::X] {
            let inside = at(pos, dir * (radius + margin * 0.5));
            let outside = at(pos, dir * (radius + margin * 1.5));
            assert_eq!(pick_at(screen_of(inside, &mercator), &mercator, &map, &mode, &[&set]), hit, "{dir:?}");
            assert_ne!(pick_at(screen_of(outside, &mercator), &mercator, &map, &mode, &[&set]), hit, "{dir:?}");
            reach_px.push((screen_of(inside, &mercator) - screen_of(pos, &mercator)).length());
        }
        assert!(reach_px[0] > reach_px[1] * 1.05, "stretched toward the pole: {reach_px:?}");
        let globe = Viewport::globe(Camera::default());
        let screen = Screen::new(vec2(rect.center()), rect, &globe).unwrap();
        let horizon = (0..=9000)
            .map(|k| k as f64 * 0.01)
            .take_while(|&lon| screen.project(deg(0.0, lon)).is_some())
            .last()
            .unwrap();
        let behind = set.add(Marker::new(
            to_point(deg(0.0, horizon + 2.0)),
            style(0.0).with_size(MarkerSize::decal(4f64.to_radians())),
        ));
        let hit = Some(HitTarget::Marker { set: set.id(), id: behind });
        assert_eq!(
            pick_at(screen_of(deg(0.0, horizon - 1.0), &globe), &globe, &map, &mode, &[&set]),
            hit,
            "its part in front"
        );
        assert_ne!(
            pick_at(screen_of(deg(0.0, horizon - 3.0), &globe), &globe, &map, &mode, &[&set]),
            hit,
            "past its edge"
        );
        set.set_style(
            behind,
            style(0.0).with_size(MarkerSize::Decal {
                radius_rad: 4f64.to_radians(),
                min_px: 1e4,
            }),
        );
        assert_ne!(
            pick_at(screen_of(deg(0.0, horizon - 1.0), &globe), &globe, &map, &mode, &[&set]),
            hit,
            "drawn too small"
        );
    }

    #[test]
    fn a_marker_behind_the_globe_is_not_hit() {
        let (mode, view) = (MapMode::new(Arc::new(hemispheres())), Viewport::globe(Camera::default()));
        let map = mode.map().clone();
        let mut set = Markers::new();
        let front = deg(10.0, 10.0);
        set.add(Marker::new(to_point(-front), style(6.0))); //straight behind front, on the line of sight
        assert_eq!(
            pick_at(screen_of(front, &view), &view, &map, &mode, &[&set]),
            Some(HitTarget::Area { layer: 0, id: AreaId(0) })
        );
    }

    #[test]
    fn edges_hit_within_the_pixel_tolerance_unless_hidden() {
        let (mut mode, view) = (MapMode::new(Arc::new(hemispheres())), Viewport::globe(Camera::default()));
        let map = mode.map().clone();
        let on_edge = screen_of(deg(0.0, 20.0), &view);
        let tolerance = PickOptions::default().line_tolerance_px;
        let north = |px: f32| on_edge - Vec2::new(0.0, px);
        assert_eq!(
            pick_at(north(tolerance - 0.5), &view, &map, &mode, &[]),
            Some(HitTarget::Edge { layer: 0, id: EdgeId(0) })
        );
        assert_eq!(
            pick_at(north(tolerance + 0.5), &view, &map, &mode, &[]),
            Some(HitTarget::Area { layer: 0, id: AreaId(0) })
        );
        assert_eq!(
            pick_at(on_edge + Vec2::new(0.0, tolerance + 0.5), &view, &map, &mode, &[]),
            Some(HitTarget::Area { layer: 0, id: AreaId(1) })
        );
        let areas_only = PickOptions {
            edges: false,
            ..PickOptions::default()
        };
        let hit = pick(
            north(1.0),
            rect_400(),
            &view,
            &[&map],
            |_, e| mode.edge_shown(e),
            |_, _| false,
            &[],
            |_, _| false,
            |_, _| None,
            None,
            areas_only,
        )
        .map(|hit| hit.target);
        assert_eq!(hit, Some(HitTarget::Area { layer: 0, id: AreaId(0) }));
        for class in crate::BorderClass::ALL {
            mode.set_border_style(class, None);
        }
        assert_eq!(
            pick_at(north(1.0), &view, &map, &mode, &[]),
            Some(HitTarget::Area { layer: 0, id: AreaId(0) }),
            "a hidden edge is not hit"
        );
        mode.set_edge_style(EdgeId(0), Some(crate::LineStyle::solid(Color::WHITE, 2.0)));
        assert_eq!(
            pick_at(north(1.0), &view, &map, &mode, &[]),
            Some(HitTarget::Edge { layer: 0, id: EdgeId(0) }),
            "its own style shows it"
        );
    }

    #[test]
    fn a_path_wins_over_an_edge_under_it() {
        let (mode, view) = (MapMode::new(Arc::new(hemispheres())), Viewport::globe(Camera::default()));
        let map = mode.map().clone();
        let mut set = Markers::new();
        let route = set.add_path(
            to_points(&[deg(0.0, 10.0), deg(0.0, 30.0), deg(5.0, 40.0)]).to_vec(),
            crate::LineStyle::solid(Color::WHITE, 2.0),
        );
        let at = screen_of(deg(0.0, 20.0), &view);
        assert_eq!(
            pick_at(at, &view, &map, &mode, &[&set]),
            Some(HitTarget::Path { set: set.id(), id: route })
        );
        assert_eq!(
            pick_at(screen_of(deg(4.0, 38.0), &view), &view, &map, &mode, &[&set]),
            Some(HitTarget::Path { set: set.id(), id: route }),
            "its second leg"
        );
        set.set_path_style(route, crate::LineStyle::solid(Color::rgba(1.0, 1.0, 1.0, 0.0), 2.0));
        assert_eq!(
            pick_at(at, &view, &map, &mode, &[&set]),
            Some(HitTarget::Edge { layer: 0, id: EdgeId(0) }),
            "a transparent path is not drawn"
        );
    }

    //the flat view draws each marker once per period, so one stored just east of the seam is hit there with the antimeridian mid-window
    #[test]
    fn flat_picks_wrap_across_the_seam() {
        let mode = MapMode::new(Arc::new(hemispheres()));
        let map = mode.map().clone();
        let view = flat(0.0, PI, 1.0, Projection::Equirectangular);
        let mut set = Markers::new();
        let id = set.add(Marker::new(to_point(lat_lon_to_unit(0.1, -PI + 0.05)), style(4.0)));
        let px_per_rad = SIDE / 1.0;
        let center = vec2(rect_400().center());
        let at = center + Vec2::new(0.05 * px_per_rad, -0.1 * px_per_rad);
        assert_eq!(pick_at(at, &view, &map, &mode, &[&set]), Some(HitTarget::Marker { set: set.id(), id }));
    }

    //the tolerance holds on screen whatever the projection's distortion: at 80° north on an equirectangular map a pixel east spans a sixth of the arc a pixel north does
    #[test]
    fn the_line_tolerance_is_in_screen_pixels_under_distortion() {
        let vertices = vec![
            Vertex {
                pos: to_point(deg(70.0, 0.0)),
                tag: 0,
            },
            Vertex {
                pos: to_point(deg(85.0, 0.0)),
                tag: 1,
            },
        ];
        let map = MapBuilder {
            vertices,
            edges: vec![Edge {
                v0: VertexId(0),
                v1: VertexId(1),
                tag: 0,
            }],
            areas: vec![],
            ..MapBuilder::default()
        }
        .build();
        let mode = MapMode::new(Arc::new(map));
        let map = mode.map().clone();
        let view = flat(80f64.to_radians(), 0.0, 0.2, Projection::Equirectangular);
        let on_edge = screen_of(deg(80.0, 0.0), &view);
        let tolerance = PickOptions::default().line_tolerance_px;
        assert_eq!(
            pick_at(on_edge + Vec2::new(tolerance - 0.5, 0.0), &view, &map, &mode, &[]),
            Some(HitTarget::Edge { layer: 0, id: EdgeId(0) })
        );
        assert_eq!(pick_at(on_edge + Vec2::new(tolerance + 0.5, 0.0), &view, &map, &mode, &[]), None);
    }

    //no point of the drawn map, on the globe or either flat map zoomed in or out, has a smaller local scale above the bound
    #[test]
    fn local_scales_stay_under_the_screen_bound() {
        let rect = rect_400();
        let screen = |viewport: &Viewport| Screen::new(vec2(rect.center()), rect, viewport).unwrap();
        let mut viewports = vec![Viewport::globe(Camera::default())];
        for span in [crate::MIN_SPAN, 0.5, 10.0] {
            let mut camera = Camera::default();
            camera.set_anchor(0.7, 0.0, span);
            viewports.push(Viewport {
                min_span: crate::MIN_SPAN,
                ..Viewport::globe(camera)
            });
        }
        for proj in [Projection::Equirectangular, Projection::Mercator] {
            for height in [0.05, 1.0, 6.0] {
                viewports.push(flat(40.0, 10.0, height, proj));
            }
        }
        for max_dist in [1.0, 2.5, PI] {
            for height in [0.05, 1.0, 6.0] {
                viewports.push(azimuthal(40.0, 10.0, 25.0, max_dist, height));
            }
        }
        for viewport in &viewports {
            let s = screen(viewport);
            let bound = s.max_fit_px_per_rad();
            for lat in (-89..=89).step_by(2) {
                for lon in (-180..180).step_by(5) {
                    let p = deg(lat as f64, lon as f64);
                    if s.project_on_map(p).is_none() {
                        continue;
                    }
                    let (north, east) = s.local_scales(p);
                    assert!(
                        north.min(east) <= bound,
                        "{:?} at ({lat}, {lon}): {north}, {east} over {bound}",
                        viewport.view
                    );
                }
            }
        }
    }

    //no point of the drawn map in a cap, on the globe or either flat map zoomed in or out, has a larger local scale than the cap's bound
    #[test]
    fn local_scales_stay_under_the_cap_bound() {
        let rect = rect_400();
        let screen = |viewport: &Viewport| Screen::new(vec2(rect.center()), rect, viewport).unwrap();
        let mut viewports = vec![Viewport::globe(Camera::default())];
        for span in [crate::MIN_SPAN, 0.5, 10.0] {
            let mut camera = Camera::default();
            camera.set_anchor(0.7, 0.0, span);
            viewports.push(Viewport {
                min_span: crate::MIN_SPAN,
                ..Viewport::globe(camera)
            });
        }
        for proj in [Projection::Equirectangular, Projection::Mercator] {
            for height in [0.05, 1.0, 6.0] {
                viewports.push(flat(40.0, 10.0, height, proj));
            }
        }
        for max_dist in [1.0, 2.5, PI] {
            for height in [0.05, 1.0, 6.0] {
                viewports.push(azimuthal(40.0, 10.0, 25.0, max_dist, height));
            }
        }
        let radius = 0.2;
        for viewport in &viewports {
            let s = screen(viewport);
            for clat in (-80..=80).step_by(20) {
                for clon in (-180..180).step_by(30) {
                    let center = deg(clat as f64, clon as f64);
                    let bound = s.max_px_per_rad_in_cap(center, radius);
                    for lat in (-89..=89).step_by(2) {
                        for lon in (-180..180).step_by(3) {
                            let p = deg(lat as f64, lon as f64);
                            if spherical_distance(p, center) > radius || s.project_on_map(p).is_none() {
                                continue;
                            }
                            let (north, east) = s.local_scales(p);
                            assert!(
                                north.max(east) <= bound,
                                "{:?} at ({lat}, {lon}) in the cap at ({clat}, {clon}): {north}, {east} over {bound}",
                                viewport.view
                            );
                        }
                    }
                }
            }
        }
    }

    //the tangent found for a screen direction steps that way on screen, on the globe and both flat maps
    #[test]
    fn tangent_toward_inverts_step_dir() {
        let rect = rect_400();
        let screen = |viewport: &Viewport| Screen::new(vec2(rect.center()), rect, viewport).unwrap();
        let viewports = [
            Viewport::globe(Camera {
                pitch: 0.5,
                ..Camera::default()
            }),
            flat(20.0, 30.0, 2.0, Projection::Equirectangular),
            flat(20.0, 30.0, 2.0, Projection::Mercator),
            azimuthal(20.0, 30.0, 40.0, PI, 2.0),
        ];
        for viewport in &viewports {
            let s = screen(viewport);
            for (lat, lon) in [(10.0, 15.0), (45.0, 30.0), (-20.0, 40.0)] {
                let p = deg(lat, lon);
                for a in (0..12).map(|k| k as f64 * PI / 6.0) {
                    let dir = DVec2::new(a.cos(), a.sin());
                    let t = s.tangent_toward(p, dir).unwrap();
                    assert!(t.dot(p).abs() < 1e-9, "a tangent");
                    let got = s.step_dir(p, t).unwrap();
                    assert!((got - dir).length() < 5e-3, "{:?} at ({lat}, {lon}): {got} for {dir}", viewport.view);
                }
            }
        }
    }

    //a point is on the drawn map in front of the globe's horizon, and on a flat map within its top and bottom edges: past the Mercator edge it is off the map, wherever it projects. on the map, it draws where project puts it
    #[test]
    fn on_map_follows_the_horizon_and_the_map_edges() {
        let rect = rect_400();
        let screen = |viewport: &Viewport| Screen::new(vec2(rect.center()), rect, viewport).unwrap();
        let globe = screen(&Viewport::globe(Camera::default()));
        let front = Camera::default().eye().normalize();
        assert!(globe.project_on_map(front).is_some() && globe.project_on_map(-front).is_none());
        let mercator = screen(&flat(0.0, 0.0, 2.0, Projection::Mercator));
        assert_eq!(mercator.project_on_map(deg(80.0, 10.0)), mercator.project(deg(80.0, 10.0)));
        assert!(mercator.project_on_map(deg(87.0, 0.0)).is_none());
        let equirectangular = screen(&flat(0.0, 0.0, 2.0, Projection::Equirectangular));
        assert!(
            equirectangular.project_on_map(deg(89.9, 0.0)).is_some(),
            "the whole sphere is on an equirectangular map"
        );
    }

    //hemispheres turned a quarter about +X, its equator onto the meridian of lon 0 and 180: its area 0 the western half, its area 1 the eastern
    fn meridian_halves() -> Map {
        hemispheres_turned(|p| DVec3::new(p.x, -p.z, p.y))
    }

    //over two layers, an area is picked in the topmost layer drawing it, else in the bottom one, and an edge in whichever layer's is nearest, the upper one's on a tie; areas_at finds each layer's
    #[test]
    fn layers_pick_their_topmost_drawn_area_and_their_nearest_edge() {
        let view = Viewport::globe(Camera::default());
        let (lower, upper) = (hemispheres(), meridian_halves());
        let maps = [&lower, &upper];
        let at = |p: DVec3, area_shown: &dyn Fn(usize, AreaId) -> bool| {
            pick(
                screen_of(p, &view),
                rect_400(),
                &view,
                &maps,
                |_, _| true,
                area_shown,
                &[],
                |_, _| false,
                |_, _| None,
                None,
                PickOptions::default(),
            )
            .map(|hit| hit.target)
        };
        let inside = deg(20.0, 10.0); //north of the lower layer's equator, east of the upper layer's meridian
        let area = |layer, a| Some(HitTarget::Area { layer, id: AreaId(a) });
        assert_eq!(at(inside, &|_, _| false), area(0, 0), "neither drawn: the bottom layer's");
        assert_eq!(at(inside, &|l, _| l == 0), area(0, 0));
        assert_eq!(at(inside, &|_, _| true), area(1, 1), "the topmost drawn");
        assert_eq!(
            at(inside, &|l, a| l == 1 && a == AreaId(0)),
            area(0, 0),
            "the upper layer's other area is drawn, not this one"
        );
        let edge = |layer| Some(HitTarget::Edge { layer, id: EdgeId(0) });
        assert_eq!(at(deg(0.3, 20.0), &|_, _| true), edge(0), "the lower layer's equator");
        assert_eq!(at(deg(20.0, -0.3), &|_, _| true), edge(1), "the upper layer's meridian");
        assert_eq!(at(deg(0.0, 0.0), &|_, _| true), edge(1), "where they cross, the upper layer's");
        let found: Vec<_> = areas_at(&maps, to_point(inside)).collect();
        assert_eq!(found, [(0, Some(AreaId(0))), (1, Some(AreaId(1)))]);
    }
}
