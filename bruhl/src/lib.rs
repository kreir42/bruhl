mod map;
mod pick;
mod render;
mod scene;
mod sphere;

pub use map::{FrameData, Map};
pub use pick::{Rect, SphereHit, cursor_to_surface, pixel_radius_to_rad};
pub use render::{
    ArcVertex, BackgroundFrame, Camera, Camera2D, DecodedImage, FacesFrame, MAX_DISTANCE, MIN_DISTANCE, PITCH_LIMIT, Projection, ProjectionParams,
    VertexInstance, View, Viewport,
    arcs::{EDGE_HOVER_COLOR, GHOST_ARC_COLOR, GHOST_ARC_INVALID_COLOR, push_arc},
    mercator_max_lat,
    vertices::{
        GHOST_VERTEX_COLOR, GHOST_VERTEX_INVALID_COLOR, VERTEX_COLOR, VERTEX_DERIVED_COLOR, VERTEX_HIGHLIGHT_RADIUS, VERTEX_HOVER_COLOR,
        VERTEX_RADIUS, push_instances,
    },
};
pub use scene::{Point, PolyArea, Scene, SceneIndex, TopoEdge};
pub use sphere::primitives::{
    antipodal, arc_arc_intersect, arc_densify, azimuth_at_vertex, lat_lon_to_unit, nearest_point_on_arc, point_in_spherical_polygon_eps,
    point_on_arc, slerp, spherical_distance, unit_to_lat_lon,
};
