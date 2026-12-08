//!A map engine for interactable globes and flat world maps. This crate is its GPU-free half: it works headless and names no wgpu type, and bruhl_wgpu draws what it describes.
//!
//!# Maps
//!
//!A [`Map`] is the sphere cut into areas along great-circle edges. A `.bruhl` file holds one, with group layers over its area ids (countries, regions, climate zones) or over another layer's groups (alliances of countries), per-id colors ([`Color`]), places (points such as cities and silos, each with an id and a kind) and background images (PNG or JPEG, each with where it lies on the sphere). A `.bruhl` is binary (postcard) or text (RON, readable and diffable).
//!
//![`MapFile::from_bruhl`] loads one, and `bruhl::include_map!("world.bruhl")` embeds one in the binary ([`include_map!`]), validated and built at compile time, so a broken file fails the build and the first use borrows the built map with nothing to parse.
//!
//!# What to draw
//!
//!A [`MapMode`] holds a map and styles it, so views of different modes can draw different maps side by side ([`MapMode::set_file_style`] styles it by one of the file's layers in one call). [`Markers`] and [`Labels`] hold markers, paths and labels, and a [`Viewport`] is a camera on the globe or a flat [`Projection`]. The `MapView` of bruhl_wgpu draws a stack of modes, each over its own map ([`ModeLayer`]), with the marker and label sets it is handed ([`ViewContent`]).
//!
//!# Positions
//!
//!Positions on the sphere are [`Point`]s (unit vectors in f64, from [`Point::from_lat_lon`] in radians) and positions on screen [`ScreenPos`] and [`Rect`] (logical pixels), so the API names no math library's types. [`cursor_to_surface`] and [`pixel_radius_to_rad`] go from the screen to the sphere, and [`surface_to_screen`] from the sphere back to the screen, to pin an app's own widgets to a point. The `glam` feature adds `From` conversions to and from glam's `DVec3` and `Vec2`, which follow the glam version bruhl uses inside.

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

//bruhl_map, under the paths the engine's modules name it by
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
pub use style::{AreaPattern, Dash, FontId, IconId, LineStyle, ModeLayer, OverlayLine, OverlayPoint, Pattern, ScaleRange, ViewContent};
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
