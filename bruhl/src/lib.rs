#[cfg(feature = "render")]
mod pick;
#[cfg(feature = "render")]
mod render;

//the GPU-free model is the bruhl_map crate; the renderer names it through these two paths, where it lived before it moved
mod map {
    pub(crate) use bruhl_map::*;
}
mod sphere {
    pub(crate) mod primitives {
        pub(crate) use bruhl_map::geo::*;
    }
}

pub use bruhl_macros::include_map;
pub use bruhl_map::geo;
pub use bruhl_map::{
    Aligned, Area, AreaAnchor, AreaBounds, AreaId, Background, BorderClass, DEFAULT_EPSILON, DirectedEdge, Edge, EdgeId, EdgeSides, Encoding, Group,
    GroupLayer, ImageBytes, ImagePlacement, ImageProjection, MAX_EDGES, MAX_EPSILON, MIN_EPSILON, Map, MapBuilder, MapData, MapError, MapFile, Place,
    PlaceKind, Vertex, VertexId, area_group, area_groups, area_style, area_style_of, bruhl_header, image_format, is_valid_id, layer_over,
};
#[cfg(feature = "render")]
pub use pick::{Hit, HitTarget, PickOptions, Rect, SphereHit, cursor_to_surface, pixel_radius_to_rad};
#[cfg(feature = "render")]
pub use render::{
    AREA_NAME_Z, AreaLabel, AreaLabelStyle, AreaPattern, AtlasFull, BackgroundFrame, Bruhl, Camera, Camera2D, Collision, Dash, DecodedImage, FontId,
    Halo, IconId, ImageError, InvalidFont, LABEL_Z, Label, LabelId, LabelPlace, LabelStyle, Labels, LineStyle, MARKER_Z, MAX_DISTANCE, MIN_SPAN,
    MapMode, MapView, Marker, MarkerId, MarkerRef, MarkerSize, MarkerStyle, Markers, NamesShown, OverlayArc, OverlayPoint, Overlays, PITCH_LIMIT,
    PathId, Pattern, Projection, ProjectionParams, Rotation, TextSize, View, Viewport, deepest_span, mercator_max_lat,
};
