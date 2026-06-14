use crate::render::{Camera, Camera2D, View};

//the central viewport's camera state: the 3D orbit camera, the flat-map camera, and which view is active. one camera is live at a time, selected by "view"
#[derive(Clone, Copy, Debug, Default)]
pub struct Viewport {
    pub globe: Camera,
    pub flat: Camera2D,
    pub view: View,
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

    //a flat view over the given map camera, in that camera's own projection
    pub fn flat(flat: Camera2D) -> Self {
        Self {
            view: View::Flat(flat.projection),
            flat,
            ..Self::default()
        }
    }

    //the active camera's screen-center sphere point, as (lat, lon)
    pub fn center_lat_lon(&self) -> (f64, f64) {
        match self.view {
            View::Globe => self.globe.center_lat_lon(),
            View::Flat(_) => self.flat.center_lat_lon(),
        }
    }

    //the active camera's visible vertical span, in radians of latitude (the shared zoom metric)
    pub fn angular_span(&self) -> f64 {
        match self.view {
            View::Globe => self.globe.angular_span(),
            View::Flat(_) => self.flat.angular_span(),
        }
    }

    //center the active camera on (lat, lon) at the given vertical span (radians of latitude)
    pub fn set_anchor(&mut self, lat: f64, lon: f64, span: f64) {
        match self.view {
            View::Globe => self.globe.set_anchor(lat, lon, span),
            View::Flat(_) => self.flat.set_anchor(lat, lon, span),
        }
    }

    //switch the active view, carrying the screen-center point and zoom across so both views frame the same place. switching to a flat view also re-points the flat camera at that view's projection
    pub fn set_view(&mut self, view: View) {
        if view == self.view {
            return;
        }
        let (lat, lon) = self.center_lat_lon();
        let span = self.angular_span();
        self.view = view;
        if let View::Flat(proj) = view {
            self.flat.projection = proj;
        }
        self.set_anchor(lat, lon, span);
    }
}
