mod camera;
mod flat;
mod label_trace;
mod labels;
mod markers;
mod mode;
mod pick;
mod style;
mod tracked;
mod viewport;

//the GPU-free model is the bruhl_map crate; bruhl names it through these two paths, where it lived before it moved
mod map {
    pub(crate) use bruhl_map::*;
}
mod sphere {
    pub(crate) mod primitives {
        pub(crate) use bruhl_map::__private::geo::*;
        #[cfg(test)]
        pub(crate) use bruhl_map::__private::to_points;
        pub(crate) use bruhl_map::__private::{dvec, dvecs, to_point}; //Point to and from the DVec3 the engine computes in
    }
}

pub use bruhl_macros::include_map;
pub use bruhl_map::{
    Area, AreaAnchor, AreaBounds, AreaId, Background, BorderClass, Color, DEFAULT_EPSILON, Edge, EdgeId, EdgeSides, Encoding, Group, GroupLayer,
    ImageBytes, ImagePlacement, ImageProjection, MAX_EPSILON, MIN_EPSILON, Map, MapBuilder, MapError, MapFile, Place, PlaceKind, Point, Rect,
    ScreenPos, Vertex, VertexId, is_valid_id,
};
pub use camera::{Camera, MIN_SPAN, deepest_span};
pub use flat::{Camera2D, Projection, ProjectionParams, View};
pub use labels::{
    AREA_NAME_Z, AreaLabel, AreaLabelStyle, Collision, Halo, LABEL_Z, Label, LabelId, LabelPlace, LabelStyle, Labels, MARKER_Z, NamesShown, TextSize,
};
pub use markers::{Marker, MarkerId, MarkerRef, MarkerSize, MarkerStyle, Markers, PathId, Rotation};
pub use mode::MapMode;
pub use pick::{Hit, HitTarget, PickOptions, cursor_to_surface, pixel_radius_to_rad, surface_to_screen};
pub use style::{AreaPattern, Dash, FontId, IconId, LineStyle, OverlayLine, OverlayPoint, Pattern, ScaleRange, ViewContent};
pub use viewport::Viewport;

//what include_map!'s expansion, bruhl's own editors and its renderer (bruhl_wgpu) reach into, and nothing else should: outside the semver promise, as serde's __private, so bruhl_wgpu pins bruhl to one minor version. bruhl_map's, then the renderer's view of bruhl's internals, module by module
#[doc(hidden)]
pub mod __private {
    pub use bruhl_map::__private::*;
    pub mod camera {
        pub use crate::camera::*;
    }
    pub mod flat {
        pub use crate::flat::*;
    }
    pub mod label_trace {
        pub use crate::label_trace::*;
    }
    pub mod labels {
        pub use crate::labels::*;
    }
    pub mod markers {
        pub use crate::markers::*;
    }
    pub mod pick {
        pub use crate::pick::*;
    }
    pub mod style {
        pub use crate::style::*;
    }
    pub mod tracked {
        pub use crate::tracked::*;
    }
}
