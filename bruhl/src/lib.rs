mod map;
#[cfg(feature = "render")]
mod pick;
#[cfg(feature = "render")]
mod render;
mod sphere;

pub use map::{Area, AreaAnchor, AreaBounds, AreaId, BorderClass, Edge, EdgeId, EdgeSides, Map, MapBuilder, MapError, Vertex, VertexId, is_valid_id};
pub use map::{Encoding, Group, GroupLayer, MapData, MapFile, area_style, area_style_of, bruhl_header, is_current_bruhl};
#[cfg(feature = "render")]
pub use pick::{Hit, HitTarget, PickOptions, Rect, SphereHit, cursor_to_surface, pixel_radius_to_rad};
#[cfg(feature = "render")]
pub use render::{
    AREA_NAME_Z, AreaLabel, AreaLabelStyle, AreaPattern, AtlasFull, BackgroundFrame, Bruhl, Camera, Camera2D, Collision, Dash, DecodedImage, FontId,
    Halo, IconId, InvalidFont, LABEL_Z, Label, LabelId, LabelPlace, LabelStyle, Labels, LineStyle, MARKER_Z, MAX_DISTANCE, MIN_DISTANCE, MapMode,
    MapView, Marker, MarkerId, MarkerRef, MarkerSize, MarkerStyle, Markers, OverlayArc, OverlayPoint, Overlays, PITCH_LIMIT, PathId, Pattern,
    Projection, ProjectionParams, Rotation, TextSize, View, Viewport, mercator_max_lat,
};
pub use sphere::primitives as geo;
