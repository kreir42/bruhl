//the .bruhl file: a map, its group layers and per-id colors, under a header naming its encoding and version. binary (postcard) is compact and quick to load; text (RON) is readable and diffs well. both encode the same serde structs, so they can't drift apart. a game embeds one with include_map!, or loads its bytes with MapFile::from_bruhl
use super::{
    Map, MapBuilder, is_valid_id,
    layers::{Group, GroupLayer},
};
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, HashSet},
    fmt,
    sync::Arc,
};

const VERSION: u32 = 1; //bump when the content's shape changes incompatibly; other versions are rejected
const BINARY_MAGIC: &[u8; 8] = b"BRUHLMAP"; //then the version as a little-endian u32, then postcard
const TEXT_MAGIC: &[u8; 8] = b"//bruhl "; //then the version in decimal and a newline, then RON. a comment, so the rest stays plain RON

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Encoding {
    #[default]
    Binary,
    Text,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MapError {
    Parse(String),   //not a .bruhl file, or a damaged one
    Version(u32),    //a .bruhl file of a version this build doesn't read
    Invalid(String), //well-formed, but not a valid map: names the first thing wrong
}

impl fmt::Display for MapError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            MapError::Parse(e) => write!(f, "not a .bruhl file: {e}"),
            MapError::Version(v) => write!(f, ".bruhl file version {v}, this build reads version {VERSION}"),
            MapError::Invalid(e) => write!(f, "invalid map: {e}"),
        }
    }
}

impl std::error::Error for MapError {}

//a .bruhl file's encoding and version from its header, None without one. const so include_map! checks an embedded file at compile time
pub const fn bruhl_header(data: &[u8]) -> Option<(Encoding, u32, usize)> {
    const fn starts_with(data: &[u8], magic: &[u8; 8]) -> bool {
        if data.len() < magic.len() {
            return false;
        }
        let mut i = 0;
        while i < magic.len() {
            if data[i] != magic[i] {
                return false;
            }
            i += 1;
        }
        true
    }
    if starts_with(data, BINARY_MAGIC) {
        if data.len() < 12 {
            return None;
        }
        let version = u32::from_le_bytes([data[8], data[9], data[10], data[11]]);
        return Some((Encoding::Binary, version, 12));
    }
    if !starts_with(data, TEXT_MAGIC) {
        return None;
    }
    let (mut i, mut version) = (TEXT_MAGIC.len(), 0u32);
    while i < data.len() && data[i].is_ascii_digit() && i < TEXT_MAGIC.len() + 9 {
        version = version * 10 + (data[i] - b'0') as u32;
        i += 1;
    }
    if i == TEXT_MAGIC.len() || i >= data.len() || data[i] != b'\n' {
        return None;
    }
    Some((Encoding::Text, version, i + 1))
}

//whether data starts with the header of a .bruhl file this build reads; include_map!'s compile-time check
pub const fn is_current_bruhl(data: &[u8]) -> bool {
    matches!(bruhl_header(data), Some((_, VERSION, _)))
}

//what a .bruhl file holds, editable: the map's inputs, its group layers and the colors of single area ids
#[derive(Clone, Debug, Default)]
pub struct MapData {
    pub map: MapBuilder,
    pub layers: Vec<GroupLayer>,
    pub area_colors: BTreeMap<String, [f32; 4]>, //by area id; wins over the id's group color
}

//a loaded .bruhl file: the built map, and the layers and colors to style it with (see area_style)
#[derive(Clone, Debug)]
pub struct MapFile {
    pub map: Arc<Map>,
    pub layers: Vec<GroupLayer>,
    pub area_colors: BTreeMap<String, [f32; 4]>,
}

//the file's body. layers are a map from layer id to its groups, so the text puts one group per line
#[derive(Deserialize)]
struct Body {
    map: MapBuilder,
    #[serde(deserialize_with = "ordered_layers::deserialize")]
    layers: Vec<GroupLayer>,
    area_colors: BTreeMap<String, [f32; 4]>,
}

//Body's borrowing twin, so saving serializes in place
#[derive(Serialize)]
#[serde(rename = "Body")]
struct BodyRef<'a> {
    map: &'a MapBuilder,
    #[serde(serialize_with = "ordered_layers::serialize")]
    layers: &'a [GroupLayer],
    area_colors: &'a BTreeMap<String, [f32; 4]>,
}

//layers as a map from id to groups, kept in the user's order rather than sorted. a repeated id is kept, for validate to name
mod ordered_layers {
    use super::{Group, GroupLayer};
    use serde::{
        Deserializer, Serializer,
        de::{MapAccess, Visitor},
        ser::SerializeMap,
    };
    use std::fmt;

    pub fn serialize<S: Serializer>(layers: &&[GroupLayer], s: S) -> Result<S::Ok, S::Error> {
        let mut map = s.serialize_map(Some(layers.len()))?;
        for layer in layers.iter() {
            map.serialize_entry(&layer.id, &layer.groups)?;
        }
        map.end()
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Vec<GroupLayer>, D::Error> {
        struct Layers;
        impl<'de> Visitor<'de> for Layers {
            type Value = Vec<GroupLayer>;
            fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
                f.write_str("a map from layer id to its groups")
            }
            fn visit_map<A: MapAccess<'de>>(self, mut entries: A) -> Result<Self::Value, A::Error> {
                let mut layers = Vec::new();
                while let Some((id, groups)) = entries.next_entry::<String, Vec<Group>>()? {
                    layers.push(GroupLayer { id, groups });
                }
                Ok(layers)
            }
        }
        d.deserialize_map(Layers)
    }
}

impl MapData {
    //the file's bytes in either encoding. text puts one vertex, edge, area, group or color per line
    pub fn to_bruhl(&self, encoding: Encoding) -> Vec<u8> {
        let body = BodyRef {
            map: &self.map,
            layers: &self.layers,
            area_colors: &self.area_colors,
        };
        match encoding {
            Encoding::Binary => {
                let mut out = BINARY_MAGIC.to_vec();
                out.extend_from_slice(&VERSION.to_le_bytes());
                postcard::to_extend(&body, out).expect("a map always serializes")
            }
            Encoding::Text => {
                //the extensions let ids read as "sea" rather than Some("sea"), and dense ids as 7 rather than (7)
                let extensions = ron::extensions::Extensions::IMPLICIT_SOME | ron::extensions::Extensions::UNWRAP_NEWTYPES;
                let pretty = ron::ser::PrettyConfig::default().depth_limit(3).extensions(extensions);
                let ron = ron::ser::to_string_pretty(&body, pretty).expect("a map always serializes");
                format!("//bruhl {VERSION}\n{ron}\n").into_bytes()
            }
        }
    }

    //parse and validate a .bruhl file's bytes, in either encoding
    pub fn from_bruhl(data: &[u8]) -> Result<Self, MapError> {
        let Some((encoding, version, start)) = bruhl_header(data) else {
            return Err(MapError::Parse("no .bruhl header".to_owned()));
        };
        if version != VERSION {
            return Err(MapError::Version(version));
        }
        let parse = |e: String| MapError::Parse(e);
        let body: Body = match encoding {
            Encoding::Binary => postcard::from_bytes(&data[start..]).map_err(|e| parse(e.to_string()))?,
            Encoding::Text => {
                let text = std::str::from_utf8(&data[start..]).map_err(|e| parse(e.to_string()))?;
                ron::from_str(text).map_err(|e| parse(e.to_string()))?
            }
        };
        let data = MapData {
            map: body.map,
            layers: body.layers,
            area_colors: body.area_colors,
        };
        data.validate()?;
        Ok(data)
    }

    //the map's checks (MapBuilder::validate), then the layers' and colors': ids are valid and unique where they must be, every id named is some area's, an id is in at most one group per layer, and colors are finite and in 0..=1
    pub fn validate(&self) -> Result<(), MapError> {
        self.map.validate()?;
        let invalid = |msg: String| Err(MapError::Invalid(msg));
        let area_ids: HashSet<&str> = self.map.areas.iter().filter_map(|a| a.id.as_deref()).collect();
        let color_ok = |c: &[f32; 4]| c.iter().all(|v| (0.0..=1.0).contains(v));
        let mut layer_ids = HashSet::new();
        for layer in &self.layers {
            if !is_valid_id(&layer.id) || !layer_ids.insert(layer.id.as_str()) {
                return invalid(format!("layer id {:?} isn't a valid id, or is used twice", layer.id));
            }
            let (mut group_ids, mut grouped) = (HashSet::new(), HashSet::new());
            for group in &layer.groups {
                let named = format!("group {:?} of layer {:?}", group.id, layer.id);
                if !is_valid_id(&group.id) || !group_ids.insert(group.id.as_str()) {
                    return invalid(format!("{named}: not a valid id, or used twice in the layer"));
                }
                if !color_ok(&group.color) {
                    return invalid(format!("{named} has a color outside 0..=1"));
                }
                for id in &group.areas {
                    if !area_ids.contains(id.as_str()) {
                        return invalid(format!("{named} holds area id {id:?}, which no area has"));
                    }
                    if !grouped.insert(id.as_str()) {
                        return invalid(format!("{named} holds area id {id:?}, which another group of the layer holds too"));
                    }
                }
            }
        }
        for (id, color) in &self.area_colors {
            if !area_ids.contains(id.as_str()) {
                return invalid(format!("a color is set for area id {id:?}, which no area has"));
            }
            if !color_ok(color) {
                return invalid(format!("area id {id:?} has a color outside 0..=1"));
            }
        }
        Ok(())
    }

    pub fn build(self) -> MapFile {
        MapFile {
            map: Arc::new(self.map.build()),
            layers: self.layers,
            area_colors: self.area_colors,
        }
    }
}

impl MapFile {
    //a map from a .bruhl file's bytes, e.g. include_bytes!("world.bruhl"); include_map! does this once for an embedded file
    pub fn from_bruhl(data: &[u8]) -> Result<Self, MapError> {
        Ok(MapData::from_bruhl(data)?.build())
    }

    pub fn layer(&self, id: &str) -> Option<&GroupLayer> {
        self.layers.iter().find(|l| l.id == id)
    }

    //each area's fill and border group from a layer of this file (or none) and its per-id colors; see area_style
    pub fn area_style(&self, layer: Option<&str>) -> (Vec<[f32; 4]>, Vec<u32>) {
        super::layers::area_style(&self.map, layer.and_then(|l| self.layer(l)), &self.area_colors)
    }

    //write area_style into a mode: one call styles a mode the way the file says
    #[cfg(feature = "render")]
    pub fn style_mode(&self, mode: &mut crate::MapMode, layer: Option<&str>) {
        let (colors, groups) = self.area_style(layer);
        mode.set_area_colors(&colors);
        mode.set_area_groups(&groups);
    }
}

//embed a .bruhl file (binary or text) in the binary: `let world: &'static MapFile = bruhl::include_map!("world.bruhl");`. the path is relative to the calling file, as include_bytes!'s is. a file with no .bruhl header, or of another version, fails to compile; the rest is parsed, validated and built on first use, which panics on a damaged file
#[macro_export]
macro_rules! include_map {
    ($path:literal) => {{
        const DATA: &[u8] = include_bytes!($path);
        const _: () = assert!(
            $crate::is_current_bruhl(DATA),
            concat!("include_map!: ", $path, " isn't a .bruhl file of the version this bruhl reads")
        );
        static FILE: ::std::sync::LazyLock<$crate::MapFile> = ::std::sync::LazyLock::new(|| match $crate::MapFile::from_bruhl(DATA) {
            Ok(file) => file,
            Err(e) => panic!("include_map!({}): {e}", $path),
        });
        &*FILE
    }};
}
