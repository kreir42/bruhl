//!The renderer for bruhl, on raw wgpu: globe and flat projections, filled and patterned areas, styled borders, a graticule, background images, markers and paths, labels along curves and paths, and cursor picking ([`MapView::pick`]).
//!
//![`Bruhl`] holds the GPU state views share: pipelines, fonts, icons and background images ([`Bruhl::load_background`] decodes a `.bruhl` file's background for [`MapMode::set_background`](bruhl::MapMode::set_background) to draw by its id). Each [`MapView`] draws a stack of bruhl `MapMode`s, each over its own map and blended over the ones below (a political map under an ice sheet, say), with its markers and labels, under its own overrides of their areas', edges' and paths' styles ([`MapView::set_area_override`] and the rest: a hover highlight on one view only). Its pick names the layer of an area or edge it finds, and [`MapView::areas_at`] every layer's area at a point.
//!
//!What to draw, styles and ids included, is bruhl's, so an app builds it the same whatever wgpu it renders with. This crate is its own so that a wgpu major release (about every three months) is a release of bruhl_wgpu alone, not of bruhl. It reaches into bruhl's hidden internals, so each release takes one minor version of bruhl.
//!
//!`examples/winit_map.rs` is the least app drawing a map: a window, a mode, a view, a marker and a label.

mod render;

//bruhl's model and internals, under the paths the renderer's modules name them by
use bruhl::*;
mod map {
    pub(crate) use bruhl::*;
}
mod sphere {
    pub(crate) mod primitives {
        pub(crate) use bruhl::__private::geo::*;
        #[cfg(test)]
        pub(crate) use bruhl::__private::to_points;
        pub(crate) use bruhl::__private::{dvec, dvecs, to_point}; //Point to and from the DVec3 the renderer computes in
    }
}
mod pick {
    pub(crate) use bruhl::__private::pick::*;
}

pub use render::{AtlasFull, BackgroundFrame, Bruhl, DecodedImage, ImageError, InvalidFont, MapView};
