mod render;

//bruhl's model and internals, named through the paths the renderer used while it was part of bruhl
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
