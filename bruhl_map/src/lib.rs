//!The GPU-free model of bruhl: the [`Map`] (areas, shared edges, adjacency, bounds, spatial queries, label anchors, area ids), its `.bruhl` file ([`MapFile`]) with its group layers, places and background images, and the types every position and color in bruhl's API is given as ([`Point`], [`ScreenPos`], [`Rect`], [`Color`]). The bruhl crate re-exports all of it; use this crate alone for headless game logic or tools.
//!
//!The `glam` feature adds `From` conversions between [`Point`] and [`ScreenPos`] and glam's `DVec3` and `Vec2`. They follow the glam version this crate uses inside, so a glam upgrade can break them in a minor release.

mod color;
mod map;
mod point;
mod screen;
mod sphere;

pub use color::Color;
pub use point::Point;
pub use screen::{Rect, ScreenPos};

pub use map::{
    Area, AreaAnchor, AreaBounds, AreaId, Background, BorderClass, DEFAULT_EPSILON, Edge, EdgeId, EdgeSides, Encoding, Group, GroupLayer, ImageBytes,
    ImagePlacement, ImageProjection, MAX_EPSILON, MIN_EPSILON, Map, MapBuilder, MapError, MapFile, Place, PlaceKind, Vertex, VertexId, is_valid_id,
};

//what include_map!'s expansion and bruhl's own tools (bruhl_editor, the map_scale example) reach into, and nothing else should: outside the semver promise, so any release may change or remove it, as serde's __private. bruhl re-exports it as bruhl::__private
#[doc(hidden)]
pub mod __private {
    pub use crate::map::Aligned; //include_map! embeds its blob in it
    //a .bruhl file's unbuilt body and its header, for an editor that loads and saves the file as it is
    pub use crate::map::{MapData, bruhl_header, image_format};
    //the group layers resolved over area ids an editor holds itself, since it renames ids without rebuilding the map
    pub use crate::map::{area_group, area_groups, area_style_of, layer_over};

    //the sphere math on glam's vectors, which bruhl and its tools compute in. apps have Point's methods
    pub use crate::sphere::primitives as geo;
    //exact conversions between Point and the glam vector inside it, for bruhl's renderer, whose own builds can't count on the glam feature. to_point takes a unit vector as it is
    pub fn dvec(p: crate::Point) -> glam::DVec3 {
        p.0
    }
    pub fn to_point(v: glam::DVec3) -> crate::Point {
        debug_assert!(geo::is_unit(v), "{v:?} is not a unit vector");
        crate::Point(v)
    }
    pub fn dvecs(points: &[crate::Point]) -> &[glam::DVec3] {
        bytemuck::cast_slice(points)
    }
    pub fn to_points(vectors: &[glam::DVec3]) -> &[crate::Point] {
        debug_assert!(vectors.iter().all(|&v| geo::is_unit(v)), "not every vector is a unit vector");
        bytemuck::cast_slice(vectors)
    }

    pub const SOURCE_HASH: &str = env!("BRUHL_MAP_SOURCE_HASH"); //changes with any change to this crate's source, so include_map!'s cached bakes go stale with it
}
