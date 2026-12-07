#[cfg(feature = "render")]
mod pick;
#[cfg(feature = "render")]
mod render;

//the GPU-free model is the bruhl_map crate; the renderer names it through these two paths, where it lived before it moved
#[cfg(feature = "render")]
mod map {
    pub(crate) use bruhl_map::*;
}
#[cfg(feature = "render")]
mod sphere {
    pub(crate) mod primitives {
        pub(crate) use bruhl_map::__private::geo::*;
        #[cfg(test)]
        pub(crate) use bruhl_map::__private::to_points;
        pub(crate) use bruhl_map::__private::{dvec, dvecs, to_point}; //Point to and from the DVec3 the engine computes in
    }
}

pub use bruhl_macros::include_map;
#[doc(hidden)] //bruhl_map's, for include_map!'s expansion and bruhl's own editors only: outside the semver promise, as serde's __private
pub use bruhl_map::__private;
pub use bruhl_map::{
    Area, AreaAnchor, AreaBounds, AreaId, Background, BorderClass, Color, DEFAULT_EPSILON, Edge, EdgeId, EdgeSides, Encoding, Group, GroupLayer,
    ImageBytes, ImagePlacement, ImageProjection, MAX_EPSILON, MIN_EPSILON, Map, MapBuilder, MapError, MapFile, Place, PlaceKind, Point, Rect,
    ScreenPos, Vertex, VertexId, is_valid_id,
};
#[cfg(feature = "render")]
pub use pick::{Hit, HitTarget, PickOptions, cursor_to_surface, pixel_radius_to_rad};
#[cfg(feature = "render")]
pub use render::{
    AREA_NAME_Z, AreaLabel, AreaLabelStyle, AreaPattern, AtlasFull, BackgroundFrame, Bruhl, Camera, Camera2D, Collision, Dash, DecodedImage, FontId,
    Halo, IconId, ImageError, InvalidFont, LABEL_Z, Label, LabelId, LabelPlace, LabelStyle, Labels, LineStyle, MARKER_Z, MIN_SPAN, MapMode, MapView,
    Marker, MarkerId, MarkerRef, MarkerSize, MarkerStyle, Markers, NamesShown, OverlayArc, OverlayPoint, Overlays, PathId, Pattern, Projection,
    ProjectionParams, Rotation, TextSize, View, Viewport, deepest_span,
};
