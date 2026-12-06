//background images a .bruhl file carries for a game to draw under its map: each the original PNG or JPEG file, which bruhl's renderer decodes (Bruhl::load_background), and where it lies on the sphere
use base64::{Engine, engine::general_purpose::STANDARD};
use serde::{
    Deserialize, Deserializer, Serialize, Serializer,
    de::{self, SeqAccess, Visitor},
};
use std::{f64::consts::FRAC_PI_2, fmt, ops::Deref, sync::Arc};

//how an image's rows map to latitude. its columns are always longitude, evenly spaced around the whole circle
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum ImageProjection {
    #[default]
    Equirectangular, //rows evenly spaced in latitude
    Mercator, //rows evenly spaced in Mercator y, so neither edge may be a pole
}

//where an image lies on the sphere
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ImagePlacement {
    pub projection: ImageProjection,
    pub top_lat: f64,    //radians: the latitude of the image's top row
    pub bottom_lat: f64, //radians, below top_lat: the latitude of its bottom row
    pub lon_offset: f64, //radians: the longitude of its center column, positive turning it east
}

impl Default for ImagePlacement {
    //the whole globe, equirectangular, centered on longitude 0
    fn default() -> Self {
        Self {
            projection: ImageProjection::Equirectangular,
            top_lat: FRAC_PI_2,
            bottom_lat: -FRAC_PI_2,
            lon_offset: 0.0,
        }
    }
}

impl ImagePlacement {
    //what is wrong with it, if anything: latitudes must be finite, top above bottom, within the poles, and short of them for Mercator
    pub fn problem(&self) -> Option<String> {
        let ImagePlacement {
            projection,
            top_lat,
            bottom_lat,
            lon_offset,
        } = *self;
        let within = match projection {
            ImageProjection::Equirectangular => |lat: f64| lat.abs() <= FRAC_PI_2,
            ImageProjection::Mercator => |lat: f64| lat.abs() < FRAC_PI_2,
        };
        if !(top_lat.is_finite() && bottom_lat.is_finite() && lon_offset.is_finite()) {
            Some("a latitude or longitude that isn't a number".to_owned())
        } else if top_lat <= bottom_lat {
            Some(format!("its top latitude ({top_lat} rad) isn't above its bottom ({bottom_lat} rad)"))
        } else if !within(top_lat) || !within(bottom_lat) {
            Some(format!(
                "a latitude past the poles, or at one in Mercator ({bottom_lat} to {top_lat} rad)"
            ))
        } else {
            None
        }
    }
}

//a background image of a .bruhl file
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Background {
    pub id: String, //is_valid_id, unique among the file's backgrounds; MapMode::set_background names it
    pub placement: ImagePlacement,
    pub image: ImageBytes, //a PNG or JPEG file
}

//the image format of a file's bytes, by its signature: what a .bruhl file's backgrounds may be
pub fn image_format(bytes: &[u8]) -> Option<&'static str> {
    if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        Some("PNG")
    } else if bytes.starts_with(b"\xff\xd8\xff") {
        Some("JPEG")
    } else {
        None
    }
}

//an encoded image's bytes, never copied when cloned: borrowed from a baked map's blob, or shared, so an editor's undo snapshots of a file's backgrounds cost nothing
#[derive(Clone)]
pub enum ImageBytes {
    Baked(&'static [u8]),
    Shared(Arc<[u8]>),
}

impl Deref for ImageBytes {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        match self {
            ImageBytes::Baked(bytes) => bytes,
            ImageBytes::Shared(bytes) => bytes,
        }
    }
}

impl ImageBytes {
    //the very same bytes in memory, which a clone is and an equal copy isn't: how an editor follows one image through renames and undo
    pub fn same(&self, other: &ImageBytes) -> bool {
        std::ptr::eq(self.as_ptr(), other.as_ptr()) && self.len() == other.len()
    }
}

impl From<Vec<u8>> for ImageBytes {
    fn from(bytes: Vec<u8>) -> Self {
        ImageBytes::Shared(bytes.into())
    }
}

impl PartialEq for ImageBytes {
    fn eq(&self, other: &Self) -> bool {
        self.same(other) || **self == **other
    }
}

impl fmt::Debug for ImageBytes {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "ImageBytes({} bytes)", self.len()) //not megabytes of numbers
    }
}

//base64 in text (RON), where a byte array would be a number per byte; raw bytes in binary (postcard)
impl Serialize for ImageBytes {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        if s.is_human_readable() {
            s.serialize_str(&STANDARD.encode(&**self))
        } else {
            s.serialize_bytes(self)
        }
    }
}

impl<'de> Deserialize<'de> for ImageBytes {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct Bytes;
        impl<'de> Visitor<'de> for Bytes {
            type Value = Vec<u8>;
            fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
                f.write_str("an image file's bytes, or them in base64")
            }
            fn visit_str<E: de::Error>(self, text: &str) -> Result<Vec<u8>, E> {
                STANDARD.decode(text).map_err(E::custom)
            }
            fn visit_bytes<E: de::Error>(self, bytes: &[u8]) -> Result<Vec<u8>, E> {
                Ok(bytes.to_vec())
            }
            fn visit_byte_buf<E: de::Error>(self, bytes: Vec<u8>) -> Result<Vec<u8>, E> {
                Ok(bytes)
            }
            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Vec<u8>, A::Error> {
                let mut bytes = Vec::with_capacity(seq.size_hint().unwrap_or(0));
                while let Some(b) = seq.next_element()? {
                    bytes.push(b);
                }
                Ok(bytes)
            }
        }
        let bytes = if d.is_human_readable() {
            d.deserialize_str(Bytes)
        } else {
            d.deserialize_byte_buf(Bytes)
        }?;
        Ok(bytes.into())
    }
}
