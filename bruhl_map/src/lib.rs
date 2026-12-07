//bruhl's GPU-free model: the Map (areas, shared edges, adjacency, bounds, spatial queries, label anchors, area ids), its .bruhl file, group layers, background images, and the sphere math as geo. bruhl re-exports all of it; use it alone for headless game logic or tools
mod map;
mod sphere;

pub use map::{
    Aligned, Area, AreaAnchor, AreaBounds, AreaId, Background, BorderClass, DEFAULT_EPSILON, DirectedEdge, Edge, EdgeId, EdgeSides, Encoding, Group,
    GroupLayer, ImageBytes, ImagePlacement, ImageProjection, MAX_EDGES, MAX_EPSILON, MIN_EPSILON, Map, MapBuilder, MapData, MapError, MapFile, Place,
    PlaceKind, Vertex, VertexId, area_group, area_groups, area_style, area_style_of, bruhl_header, image_format, is_valid_id, layer_over,
};
pub use sphere::primitives as geo;

#[doc(hidden)] //for include_map!: changes with any change to this crate's source, so a cached bake goes stale with it
pub const SOURCE_HASH: &str = env!("BRUHL_MAP_SOURCE_HASH");
