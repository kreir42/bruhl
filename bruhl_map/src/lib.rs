//bruhl's GPU-free model: the Map (areas, shared edges, adjacency, bounds, spatial queries, label anchors, area ids), its .bruhl file, group layers, background images, and the sphere math as geo. bruhl re-exports all of it; use it alone for headless game logic or tools
mod color;
mod map;
mod sphere;

pub use color::Color;

pub use map::{
    Area, AreaAnchor, AreaBounds, AreaId, Background, BorderClass, DEFAULT_EPSILON, Edge, EdgeId, EdgeSides, Encoding, Group, GroupLayer, ImageBytes,
    ImagePlacement, ImageProjection, MAX_EPSILON, MIN_EPSILON, Map, MapBuilder, MapError, MapFile, Place, PlaceKind, Vertex, VertexId, is_valid_id,
};
pub use sphere::primitives as geo;

//what include_map!'s expansion and bruhl's own tools (bruhl_editor, the map_scale example) reach into, and nothing else should: outside the semver promise, so any release may change or remove it, as serde's __private. bruhl re-exports it as bruhl::__private
#[doc(hidden)]
pub mod __private {
    pub use crate::map::Aligned; //include_map! embeds its blob in it
    //a .bruhl file's unbuilt body and its header, for an editor that loads and saves the file as it is
    pub use crate::map::{MapData, bruhl_header, image_format};
    //the group layers resolved over area ids an editor holds itself, since it renames ids without rebuilding the map
    pub use crate::map::{area_group, area_groups, area_style_of, layer_over};

    pub const SOURCE_HASH: &str = env!("BRUHL_MAP_SOURCE_HASH"); //changes with any change to this crate's source, so include_map!'s cached bakes go stale with it
}
