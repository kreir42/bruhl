use crate::{
    Camera, Camera2D, Projection, View,
    camera::{PITCH_LIMIT, deepest_span},
    map::{DEFAULT_EPSILON, Point, Rect, ScreenPos},
    pick::{Screen, cursor_map_point, surface_hit, vec2, view_outline},
    sphere::primitives::to_point,
};
use glam::{DVec2, Vec2};

const GLOBE_DRAG_NEWTON_STEPS: usize = 4; //at most this many Newton steps fit a globe drag; one or two settle a frame's drag
const GLOBE_DRAG_STEP_RAD: f64 = 1e-6; //the yaw or pitch step a globe drag's derivatives are taken over

//the central viewport's camera state: the 3D orbit camera, the flat-map camera, and which view is active. one camera is live at a time, selected by "view"
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Viewport {
    pub globe: Camera,
    pub flat: Camera2D,
    pub view: View,
    pub min_span: f64, //the deepest either camera zooms, as the angular span it shows (radians, at least MIN_SPAN): deepest_span(map.epsilon()) for a map's, which the default is for DEFAULT_EPSILON
}

impl Default for Viewport {
    fn default() -> Self {
        Self {
            globe: Camera::default(),
            flat: Camera2D::default(),
            view: View::default(),
            min_span: deepest_span(DEFAULT_EPSILON),
        }
    }
}

impl Viewport {
    //a globe view over the given orbit camera
    pub fn globe(globe: Camera) -> Self {
        Self {
            globe,
            view: View::Globe,
            ..Self::default()
        }
    }

    //a flat view over the given map camera, in the given projection
    pub fn flat(flat: Camera2D, proj: Projection) -> Self {
        Self {
            view: View::Flat(proj),
            flat,
            ..Self::default()
        }
    }

    //the active camera's screen-center sphere point, as (lat, lon)
    pub fn center_lat_lon(&self) -> (f64, f64) {
        match self.view {
            View::Globe => self.globe.center_lat_lon(),
            View::Flat(proj) => self.flat.center_lat_lon(proj),
        }
    }

    //the active camera's visible vertical span, in radians of latitude (the shared zoom metric)
    pub fn angular_span(&self) -> f64 {
        match self.view {
            View::Globe => self.globe.angular_span(),
            View::Flat(proj) => self.flat.angular_span(proj),
        }
    }

    //center the active camera on (lat, lon) at the given vertical span (radians of latitude), no less than min_span
    pub fn set_anchor(&mut self, lat: f64, lon: f64, span: f64) {
        let span = span.max(self.min_span);
        match self.view {
            View::Globe => self.globe.set_anchor(lat, lon, span),
            View::Flat(proj) => self.flat.set_anchor(proj, lat, lon, span),
        }
    }

    //keep the active camera's zoom in range (no deeper than min_span), and the flat camera's pan center too, at the window's aspect (the projection comes from the active view). the gestures keep the stored camera in range, and drawing and picking use a copy clamped to their own rect (clamped), so an embedder never needs to call it, even after a resize
    #[doc(hidden)]
    pub fn clamp(&mut self, aspect: f64) {
        let clamp_camera = |viewport: &mut Self| match viewport.view {
            View::Globe => viewport.globe.clamp(),
            View::Flat(proj) => viewport.flat.clamp(proj, aspect),
        };
        clamp_camera(self);
        if self.angular_span() < self.min_span * (1.0 - 1e-9) {
            let (lat, lon) = self.center_lat_lon();
            self.set_anchor(lat, lon, self.min_span);
            clamp_camera(self);
        }
    }

    //this viewport kept in range at the aspect, as clamp
    #[doc(hidden)]
    pub fn clamped(&self, aspect: f64) -> Self {
        let mut viewport = *self;
        viewport.clamp(aspect);
        viewport
    }

    //move the map under the cursor: the sphere point drawn under the cursor position from is drawn under to afterwards (cursor positions as cursor_to_surface takes them, in rect). the cylindrical maps pan, wrapping in longitude, and the azimuthal map rolls like a trackball, so it turns too, both exactly; the globe orbits its north-up camera, the point following the cursor as closely as the orbit allows (it can't turn the globe about the view direction, nor tip past a pole); a drag starting off the map moves it as one starting at its middle would
    pub fn drag(&mut self, from: ScreenPos, to: ScreenPos, rect: Rect) {
        self.drag_px(vec2(from), vec2(to), rect);
    }

    fn drag_px(&mut self, from: Vec2, to: Vec2, rect: Rect) {
        let aspect = rect_aspect(rect);
        self.clamp(aspect);
        match self.view {
            View::Globe => self.drag_globe(from.as_dvec2(), to.as_dvec2(), rect),
            View::Flat(proj) => {
                let (Some(from), Some(to)) = (
                    cursor_map_point(from.as_dvec2(), rect, &self.flat),
                    cursor_map_point(to.as_dvec2(), rect, &self.flat),
                ) else {
                    return;
                };
                if proj == Projection::AzimuthalEquidistant {
                    self.flat.roll_azimuthal(from, to);
                } else {
                    self.flat.center_lon += from.x - to.x;
                    self.flat.center_y += from.y - to.y;
                }
            }
        }
        self.clamp(aspect);
    }

    //drag on the globe: a first step turning the camera by the drag's length at the surface's scale at the view's middle, then Newton steps on (yaw, pitch) bringing the grabbed point's projection to the cursor while they bring it closer
    fn drag_globe(&mut self, from: DVec2, to: DVec2, rect: Rect) {
        let rad_per_px = self.globe.angular_span() / rect.height as f64;
        let mut best = self.globe;
        best.yaw += (to.x - from.x) * rad_per_px;
        best.pitch = (best.pitch + (to.y - from.y) * rad_per_px).clamp(-PITCH_LIMIT, PITCH_LIMIT);
        if let Some(grabbed) = surface_hit(from, rect, self) {
            let miss = |globe: Camera| Some(Screen::new(to.as_vec2(), rect, &Viewport { globe, ..*self })?.project(grabbed)? - to); //this viewport's min_span, or its clamp would zoom the trial out
            let mut best_miss = miss(best);
            for _ in 0..GLOBE_DRAG_NEWTON_STEPS {
                let Some(m) = best_miss else { break };
                let nudge = |yaw: f64, pitch: f64| {
                    miss(Camera {
                        yaw: best.yaw + yaw,
                        pitch: best.pitch + pitch,
                        ..best
                    })
                    .map(|n| (n - m) / GLOBE_DRAG_STEP_RAD)
                };
                let (Some(d_yaw), Some(d_pitch)) = (nudge(GLOBE_DRAG_STEP_RAD, 0.0), nudge(0.0, GLOBE_DRAG_STEP_RAD)) else {
                    break;
                };
                let det = d_yaw.perp_dot(d_pitch);
                if det.abs() < 1e-12 {
                    break;
                }
                let trial = Camera {
                    yaw: best.yaw - m.perp_dot(d_pitch) / det,
                    pitch: (best.pitch - d_yaw.perp_dot(m) / det).clamp(-PITCH_LIMIT, PITCH_LIMIT),
                    ..best
                };
                match miss(trial) {
                    Some(t) if t.length() < m.length() => (best, best_miss) = (trial, Some(t)),
                    _ => break,
                }
            }
        }
        self.globe = best;
    }

    //zoom the view by factor, scaling its angular span (the shared zoom metric; above 1 zooms out), within its range. about the cursor position about the point drawn under it stays put, as a drag would hold it; without one, about the view's middle
    pub fn zoom(&mut self, factor: f64, about: Option<ScreenPos>, rect: Rect) {
        let aspect = rect_aspect(rect);
        self.clamp(aspect);
        let grabbed = about
            .map(vec2)
            .and_then(|cursor| Some((cursor, surface_hit(cursor.as_dvec2(), rect, self)?)));
        let (lat, lon) = self.center_lat_lon();
        self.set_anchor(lat, lon, self.angular_span() * factor);
        self.clamp(aspect);
        if let Some((cursor, point)) = grabbed
            && let Some(at) = Screen::new(cursor, rect, self).and_then(|screen| screen.project_on_map(point))
        {
            self.drag_px(at.as_vec2(), cursor, rect);
        }
    }

    //the outline of what this viewport shows drawn in rect, as a closed ring of sphere points (the first again last), clockwise round the rect from its top left corner, for tracing the view on another (a minimap's frame): the rect's border where the map reaches it, otherwise the globe's limb or the flat map's edge. empty for an empty rect
    pub fn outline(&self, rect: Rect) -> Vec<Point> {
        view_outline(rect, self).into_iter().map(to_point).collect()
    }

    //switch the active view, carrying the screen-center point and zoom across so both views frame the same place
    pub fn set_view(&mut self, view: View) {
        if view == self.view {
            return;
        }
        let (lat, lon) = self.center_lat_lon();
        let span = self.angular_span();
        self.view = view;
        self.set_anchor(lat, lon, span);
    }
}

//a rect's width over its height; 1 for an empty one
fn rect_aspect(rect: Rect) -> f64 {
    if rect.height > 0.0 { (rect.width / rect.height) as f64 } else { 1.0 }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pick::cursor_to_surface;
    use crate::{
        map::{Rect, ScreenPos},
        pick::{rect_size, screen_pos, vec2},
        sphere::primitives::dvec,
    };

    fn rect() -> Rect {
        Rect::new(ScreenPos::new(10.0, 20.0), 400.0, 300.0)
    }

    //a viewport of each view framing (lat, lon) at the span
    fn every_view(lat: f64, lon: f64, span: f64) -> Vec<Viewport> {
        [
            View::Globe,
            View::Flat(Projection::Equirectangular),
            View::Flat(Projection::Mercator),
            View::Flat(Projection::AzimuthalEquidistant),
        ]
        .into_iter()
        .map(|view| {
            let mut viewport = Viewport { view, ..Viewport::default() };
            viewport.set_anchor(lat, lon, span);
            viewport.clamp(rect_aspect(rect()));
            viewport
        })
        .collect()
    }

    //zooming in stops at the viewport's min_span in every view: a map's deepest_span, or MIN_SPAN for a map finer than that
    #[test]
    fn zooming_in_stops_at_the_min_span() {
        assert_eq!(deepest_span(1e-6), crate::MIN_SPAN);
        for min_span in [Viewport::default().min_span, deepest_span(1e-4), deepest_span(1e-6)] {
            for mut viewport in every_view(0.7, -1.3, 0.3) {
                viewport.min_span = min_span;
                for _ in 0..40 {
                    viewport.zoom(0.5, Some(screen_pos(vec2(rect().min) + rect_size(rect()) * 0.3)), rect());
                }
                let span = viewport.angular_span();
                assert!((span / min_span - 1.0).abs() < 1e-6, "{:?}: {span} for {min_span}", viewport.view);
            }
        }
    }

    //where the point p is drawn, in the rect's cursor positions
    fn drawn_at(viewport: &Viewport, p: glam::DVec3) -> Vec2 {
        Screen::new(Vec2::ZERO, rect(), viewport).unwrap().project_on_map(p).unwrap().as_vec2()
    }

    //the point under the drag's start ends under its end, in every view, across the flat maps' seam too; exactly but on the globe, whose north-up orbit holds it within a fraction of a pixel away from the poles
    #[test]
    fn drag_keeps_the_grabbed_point_under_the_cursor() {
        let drags = [
            (Vec2::new(200.0, 170.0), Vec2::new(260.0, 140.0)),
            (Vec2::new(120.0, 250.0), Vec2::new(90.0, 290.0)),
        ];
        for start in every_view(0.4, 3.0, 1.0) {
            for (from, to) in drags {
                let mut viewport = start;
                let grabbed = cursor_to_surface(screen_pos(from), rect(), &viewport).map(dvec).unwrap();
                viewport.drag(screen_pos(from), screen_pos(to), rect());
                let tolerance = if viewport.view == View::Globe { 0.05 } else { 1e-3 };
                let at = drawn_at(&viewport, grabbed);
                assert!(
                    (at - to).length() < tolerance,
                    "{:?}: grabbed at {from} lands at {at}, not {to}",
                    viewport.view
                );
            }
        }
    }

    //zooming scales the angular span by the factor, and about a cursor keeps the point under it there
    #[test]
    fn zoom_scales_the_span_and_holds_the_point_under_the_cursor() {
        let cursor = Vec2::new(300.0, 120.0);
        for start in every_view(-0.3, 1.0, 1.0) {
            let mut viewport = start;
            viewport.zoom(0.5, None, rect());
            assert!(
                (viewport.angular_span() - 0.5).abs() < 1e-9,
                "{:?}: {}",
                viewport.view,
                viewport.angular_span()
            );
            let mut viewport = start;
            let under = cursor_to_surface(screen_pos(cursor), rect(), &viewport).map(dvec).unwrap();
            viewport.zoom(0.7, Some(screen_pos(cursor)), rect());
            let tolerance = if viewport.view == View::Globe { 0.05 } else { 1e-3 };
            let at = drawn_at(&viewport, under);
            assert!((at - cursor).length() < tolerance, "{:?}: {at} drifted from {cursor}", viewport.view);
        }
    }

    //at the deepest zoom, and just above it, a drag still lands the grabbed point under the cursor and a zoom about the cursor (which may not change the span) keeps the point under it there
    #[test]
    fn gestures_hold_the_point_at_the_deepest_zoom() {
        let cursor = Vec2::new(300.0, 120.0);
        for min_span in [deepest_span(1e-4), crate::MIN_SPAN] {
            for above in [1.0, 1.3] {
                for mut start in every_view(0.71, -1.29, 1.0) {
                    start.min_span = min_span;
                    start.set_anchor(0.71, -1.29, min_span * above);
                    let tolerance = if start.view == View::Globe { 0.05 } else { 1e-3 };
                    for factor in [0.8, 1.25] {
                        let mut viewport = start;
                        let under = cursor_to_surface(screen_pos(cursor), rect(), &viewport).map(dvec).unwrap();
                        viewport.zoom(factor, Some(screen_pos(cursor)), rect());
                        let at = drawn_at(&viewport, under);
                        assert!(
                            (at - cursor).length() < tolerance,
                            "{:?} at {min_span}x{above}, zoom {factor}: {at} drifted from {cursor}",
                            viewport.view
                        );
                    }
                    let (from, to) = (Vec2::new(200.0, 170.0), Vec2::new(260.0, 140.0));
                    let mut viewport = start;
                    let grabbed = cursor_to_surface(screen_pos(from), rect(), &viewport).map(dvec).unwrap();
                    viewport.drag(screen_pos(from), screen_pos(to), rect());
                    let at = drawn_at(&viewport, grabbed);
                    assert!(
                        (at - to).length() < tolerance,
                        "{:?} at {min_span}x{above}: dragged to {at}, not {to}",
                        viewport.view
                    );
                }
            }
        }
    }

    //the outline matches what bisecting each ray from the rect's middle for the farthest point on the map finds, in every view: filling the rect, zoomed out past the globe's limb and the flat maps' edges, and near a pole
    #[test]
    fn the_outline_is_the_farthest_point_on_the_map_along_each_ray() {
        let rect = rect();
        let center = vec2(rect.center()).as_dvec2();
        let (min, max) = (vec2(rect.min).as_dvec2(), (vec2(rect.min) + rect_size(rect)).as_dvec2());
        let corners = [min, DVec2::new(max.x, min.y), max, DVec2::new(min.x, max.y)];
        for (lat, lon, span) in [(0.4, 3.0, 1.0), (0.2, 0.5, 10.0), (1.4, 0.0, 1.0)] {
            for viewport in every_view(lat, lon, span) {
                let outline = viewport.outline(rect);
                let mut off_border = 0; //rays that end at the limb or the map's edge
                assert_eq!(outline.len(), 4 * 32 + 1, "{:?}", viewport.view);
                for (k, p) in outline.iter().enumerate() {
                    let t = (k % 32) as f64 / 32.0;
                    let border = corners[(k / 32) % 4].lerp(corners[(k / 32 + 1) % 4], t);
                    let land = |s: f64| surface_hit(center.lerp(border, s), rect, &viewport);
                    let (mut lo, mut hi) = (0.0, 1.0);
                    if land(1.0).is_some() {
                        lo = 1.0;
                    } else {
                        off_border += 1;
                    }
                    for _ in 0..50 {
                        let mid = 0.5 * (lo + hi);
                        if land(mid).is_some() { lo = mid } else { hi = mid }
                    }
                    let expected = land(lo).unwrap();
                    let miss = dvec(*p).distance(expected);
                    assert!(miss < 1e-4, "{:?} at ({lat}, {lon}, {span}), point {k}: {miss} rad off", viewport.view);
                }
                let fills = viewport.view == View::Flat(Projection::Mercator); //its square world fills any rect wider than tall
                assert!(span < 10.0 || fills || off_border > 0, "{:?} zoomed out fills the rect", viewport.view);
            }
        }
    }

    //gestures keep the camera in range: zooming far out stops at each view's limit
    #[test]
    fn gestures_keep_the_camera_in_range() {
        for start in every_view(0.0, 0.0, 1.0) {
            let mut viewport = start;
            viewport.zoom(1e6, None, rect());
            assert_eq!(viewport, viewport.clamped(rect_aspect(rect())), "{:?}", viewport.view);
            assert!(viewport.angular_span() < 20.0, "{:?}: {}", viewport.view, viewport.angular_span());
        }
    }

    //a camera left out of range, as a window resize can leave it, is drawn and picked as its clamped self
    #[test]
    fn picking_sees_the_camera_in_range() {
        let mut wide = Viewport::flat(Camera2D::default(), Projection::Equirectangular);
        wide.flat.height = 50.0;
        wide.flat.center_y = 3.0;
        let clamped = wide.clamped(rect_aspect(rect()));
        for cursor in [Vec2::new(30.0, 40.0), Vec2::new(210.0, 170.0), Vec2::new(400.0, 300.0)] {
            let (a, b) = (
                cursor_to_surface(screen_pos(cursor), rect(), &wide),
                cursor_to_surface(screen_pos(cursor), rect(), &clamped),
            );
            assert_eq!(a.is_some(), b.is_some());
            if let (Some(a), Some(b)) = (a, b) {
                assert!(a.distance(b) < 1e-12);
            }
        }
    }
}
