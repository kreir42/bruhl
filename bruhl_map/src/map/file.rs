//the .bruhl file: a map, its group layers, per-id colors, places and background images, under a header naming its encoding and version. binary (postcard) is compact and quick to load; text (RON) is readable and diffs well. both encode the same serde structs, so they can't drift apart. a game embeds one with include_map! (baked at compile time: to_blob, from_blob), or loads its bytes with MapFile::from_bruhl
use super::{
    Map, MapBuilder,
    background::{Background, ImageBytes, ImagePlacement, image_format},
    blob::{BlobReader, BlobWriter},
    is_valid_id,
    layers::{Group, GroupLayer, layer_over},
    places::{Place, PlaceKind},
};
use crate::Color;
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, HashSet},
    f64::consts::{FRAC_PI_2, PI},
    fmt,
    sync::Arc,
};

const VERSION: u32 = 5; //bump when the content's shape changes incompatibly; other versions are rejected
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

//a .bruhl file's encoding and version from its header, and where the body starts; None without one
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

//what a .bruhl file holds, editable: the map's inputs, its group layers, the colors of single area ids, the places and the background images
#[derive(Clone, Debug, Default)]
pub struct MapData {
    pub map: MapBuilder,
    pub layers: Vec<GroupLayer>,
    pub area_colors: BTreeMap<String, Color>, //by area id; wins over the id's group color
    pub place_kinds: Vec<PlaceKind>,
    pub places: Vec<Place>,
    pub backgrounds: Vec<Background>,
}

//a loaded .bruhl file: the built map, the layers and colors to style it with (see area_style), the places on it, and the background images to draw under it (see Bruhl::load_background)
#[derive(Clone, Debug)]
pub struct MapFile {
    pub map: Arc<Map>,
    pub layers: Vec<GroupLayer>,
    pub area_colors: BTreeMap<String, Color>,
    pub place_kinds: Vec<PlaceKind>,
    pub places: Vec<Place>,
    pub backgrounds: Vec<Background>, //a baked file's images borrow from its blob
}

//the file's body. layers are a map from layer id to its groups, so the text puts one group per line, and the nested ones are named in over, from layer id to the layer it is over. place kinds are a map from id to color, and places a map from kind to its places, one per line
#[derive(Deserialize)]
struct Body {
    map: MapBuilder,
    #[serde(deserialize_with = "ordered_layers::deserialize")]
    layers: Vec<GroupLayer>,
    over: BTreeMap<String, String>,
    area_colors: BTreeMap<String, Color>,
    #[serde(deserialize_with = "ordered_layers::pairs")]
    place_kinds: Vec<(String, Color)>,
    #[serde(deserialize_with = "ordered_layers::pairs")]
    places: Vec<(String, Vec<PlaceAt>)>,
    backgrounds: Vec<Background>,
}

//Body's borrowing twin, so saving serializes in place
#[derive(Serialize)]
#[serde(rename = "Body")]
struct BodyRef<'a> {
    map: &'a MapBuilder,
    #[serde(serialize_with = "ordered_layers::serialize")]
    layers: &'a [GroupLayer],
    over: BTreeMap<&'a str, &'a str>,
    area_colors: &'a BTreeMap<String, Color>,
    #[serde(serialize_with = "as_map")]
    place_kinds: Vec<(&'a str, Color)>,
    #[serde(serialize_with = "as_map")]
    places: Vec<(&'a str, Vec<PlaceAt>)>,
    backgrounds: &'a [Background],
}

//a place under its kind in the file
#[derive(Serialize, Deserialize)]
struct PlaceAt {
    id: String,
    lat: f64,
    lon: f64,
}

//pairs as a map, in their order: entries keyed by id read better than a list of pairs. read back as a list of pairs (ordered_pairs), so a repeated id is kept for validate to name
fn as_map<S: serde::Serializer, K: Serialize, V: Serialize>(pairs: &[(K, V)], s: S) -> Result<S::Ok, S::Error> {
    s.collect_map(pairs.iter().map(|(k, v)| (k, v)))
}

//layers as a map from id to groups, kept in the user's order rather than sorted. a repeated id is kept, for validate to name
mod ordered_layers {
    use super::{Group, GroupLayer};
    use serde::{
        Deserialize, Deserializer, Serializer,
        de::{MapAccess, Visitor},
        ser::SerializeMap,
    };
    use std::{fmt, marker::PhantomData};

    pub fn serialize<S: Serializer>(layers: &&[GroupLayer], s: S) -> Result<S::Ok, S::Error> {
        let mut map = s.serialize_map(Some(layers.len()))?;
        for layer in layers.iter() {
            map.serialize_entry(&layer.id, &layer.groups)?;
        }
        map.end()
    }

    //a map's entries in their order
    pub fn pairs<'de, D: Deserializer<'de>, K: Deserialize<'de>, V: Deserialize<'de>>(d: D) -> Result<Vec<(K, V)>, D::Error> {
        struct Pairs<K, V>(PhantomData<(K, V)>);
        impl<'de, K: Deserialize<'de>, V: Deserialize<'de>> Visitor<'de> for Pairs<K, V> {
            type Value = Vec<(K, V)>;
            fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
                f.write_str("a map")
            }
            fn visit_map<A: MapAccess<'de>>(self, mut entries: A) -> Result<Self::Value, A::Error> {
                let mut pairs = Vec::new();
                while let Some(pair) = entries.next_entry()? {
                    pairs.push(pair);
                }
                Ok(pairs)
            }
        }
        d.deserialize_map(Pairs(PhantomData))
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
                    layers.push(GroupLayer { id, over: None, groups });
                }
                Ok(layers)
            }
        }
        d.deserialize_map(Layers)
    }
}

impl MapData {
    //the file's bytes in either encoding. text puts one vertex, edge, area, group, color, place kind or place per line, and a background's image in base64 on one line
    pub fn to_bruhl(&self, encoding: Encoding) -> Vec<u8> {
        let body = BodyRef {
            map: &self.map,
            layers: &self.layers,
            over: self.layers.iter().filter_map(|l| Some((l.id.as_str(), l.over.as_deref()?))).collect(),
            area_colors: &self.area_colors,
            place_kinds: self.place_kinds.iter().map(|k| (k.id.as_str(), k.color)).collect(),
            places: self
                .place_kinds
                .iter()
                .map(|k| {
                    let of_kind = self.places.iter().filter(|p| p.kind == k.id);
                    let at = of_kind.map(|p| PlaceAt {
                        id: p.id.clone(),
                        lat: p.lat,
                        lon: p.lon,
                    });
                    (k.id.as_str(), at.collect())
                })
                .filter(|(_, at): &(_, Vec<_>)| !at.is_empty())
                .collect(),
            backgrounds: &self.backgrounds,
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
        let Body {
            map,
            mut layers,
            over,
            area_colors,
            place_kinds,
            places,
            backgrounds,
        } = body;
        for (id, under) in over {
            let Some(layer) = layers.iter_mut().find(|l| l.id == id) else {
                return Err(MapError::Invalid(format!(
                    "layer {id:?} is said to be over {under:?}, but there is no layer {id:?}"
                )));
            };
            layer.over = Some(under);
        }
        let place_kinds = place_kinds.into_iter().map(|(id, color)| PlaceKind { id, color }).collect();
        let places = places
            .into_iter()
            .flat_map(|(kind, at)| {
                at.into_iter().map(move |PlaceAt { id, lat, lon }| Place {
                    id,
                    kind: kind.clone(),
                    lat,
                    lon,
                })
            })
            .collect();
        let data = MapData {
            map,
            layers,
            area_colors,
            place_kinds,
            places,
            backgrounds,
        };
        data.validate()?;
        Ok(data)
    }

    //the map's checks (MapBuilder::validate), then the layers', colors', places' and backgrounds': ids are valid and unique where they must be, a nested layer is over an earlier one, every id named is some area's (or in a nested layer some group's of the layer it is over), a member is in at most one group per layer, colors are finite and in 0..=1, a place is of a kind the file has and lies on the sphere, and a background is placed within the poles and looks like a PNG or JPEG (whether it decodes is only found when a game loads it)
    pub fn validate(&self) -> Result<(), MapError> {
        self.map.validate()?;
        let invalid = |msg: String| Err(MapError::Invalid(msg));
        let area_ids: HashSet<&str> = self.map.areas.iter().filter_map(|a| a.id.as_deref()).collect();
        let color_ok = |c: &Color| c.to_array().iter().all(|v| (0.0..=1.0).contains(v));
        let mut layer_ids = HashSet::new();
        for (l, layer) in self.layers.iter().enumerate() {
            if !is_valid_id(&layer.id) || !layer_ids.insert(layer.id.as_str()) {
                return invalid(format!("layer id {:?} isn't a valid id, or is used twice", layer.id));
            }
            let under_groups: HashSet<&str>;
            let members = match (&layer.over, layer_over(&self.layers, l)) {
                (None, _) => &area_ids,
                (Some(_), Some(under)) if under < l => {
                    under_groups = self.layers[under].groups.iter().map(|g| g.id.as_str()).collect();
                    &under_groups
                }
                (Some(under), _) => return invalid(format!("layer {:?} is over {under:?}, which isn't a layer before it", layer.id)),
            };
            let what = if layer.over.is_some() { "group" } else { "area" };
            let (mut group_ids, mut grouped) = (HashSet::new(), HashSet::new());
            for group in &layer.groups {
                let named = format!("group {:?} of layer {:?}", group.id, layer.id);
                if !is_valid_id(&group.id) || !group_ids.insert(group.id.as_str()) {
                    return invalid(format!("{named}: not a valid id, or used twice in the layer"));
                }
                if group.color.is_some_and(|c| !color_ok(&c)) {
                    return invalid(format!("{named} has a color outside 0..=1"));
                }
                for id in &group.members {
                    if !members.contains(id.as_str()) {
                        return invalid(format!("{named} holds {what} id {id:?}, which no {what} it can hold has"));
                    }
                    if !grouped.insert(id.as_str()) {
                        return invalid(format!("{named} holds {what} id {id:?}, which another group of the layer holds too"));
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
        let mut kind_ids = HashSet::new();
        for kind in &self.place_kinds {
            if !is_valid_id(&kind.id) || !kind_ids.insert(kind.id.as_str()) {
                return invalid(format!("place kind {:?}: not a valid id, or used twice", kind.id));
            }
            if !color_ok(&kind.color) {
                return invalid(format!("place kind {:?} has a color outside 0..=1", kind.id));
            }
        }
        let mut place_ids = HashSet::new();
        for place in &self.places {
            let named = format!("place {:?}", place.id);
            if !is_valid_id(&place.id) || !place_ids.insert(place.id.as_str()) {
                return invalid(format!("{named}: not a valid id, or used twice"));
            }
            if !kind_ids.contains(place.kind.as_str()) {
                return invalid(format!("{named} is of kind {:?}, which the file doesn't have", place.kind));
            }
            if !(place.lat.abs() <= FRAC_PI_2 && place.lon.abs() <= PI) {
                return invalid(format!(
                    "{named} lies past the poles or the antimeridian ({} rad, {} rad)",
                    place.lat, place.lon
                ));
            }
        }
        let mut background_ids = HashSet::new();
        for background in &self.backgrounds {
            let named = format!("background {:?}", background.id);
            if !is_valid_id(&background.id) || !background_ids.insert(background.id.as_str()) {
                return invalid(format!("{named}: not a valid id, or used twice"));
            }
            if let Some(problem) = background.placement.problem() {
                return invalid(format!("{named} has {problem}"));
            }
            if image_format(&background.image).is_none() {
                return invalid(format!("{named} is neither a PNG nor a JPEG file"));
            }
        }
        Ok(())
    }

    pub fn build(self) -> MapFile {
        MapFile {
            map: Arc::new(self.map.build()),
            layers: self.layers,
            area_colors: self.area_colors,
            place_kinds: self.place_kinds,
            places: self.places,
            backgrounds: self.backgrounds,
        }
    }
}

impl MapFile {
    //a map from a .bruhl file's bytes, e.g. include_bytes!("world.bruhl"); include_map! does this once for an embedded file
    pub fn from_bruhl(data: &[u8]) -> Result<Self, MapError> {
        Ok(MapData::from_bruhl(data)?.build())
    }

    //the file baked: its built map's tables as they lie in memory, then its layers, colors, places and background ids and placements (postcard), then each background's image. what include_map! embeds, read back with from_blob
    pub fn to_blob(&self) -> Vec<u8> {
        let placed: Vec<(&str, ImagePlacement)> = self.backgrounds.iter().map(|b| (b.id.as_str(), b.placement)).collect();
        let extras = (&self.layers, &self.area_colors, &self.place_kinds, &self.places, placed);
        let extras = postcard::to_stdvec(&extras).expect("layers always serialize");
        let mut w = BlobWriter::default();
        self.map.put_tables(&mut w);
        w.put_bytes(&extras);
        for background in &self.backgrounds {
            w.put_bytes(&background.image);
        }
        w.finish()
    }

    //a file from to_blob's bytes, its map and images borrowing them with nothing parsed or built: only the layers, colors, places and placements are decoded. data must be aligned as Aligned aligns it
    pub fn from_blob(data: &'static [u8]) -> Result<Self, MapError> {
        let mut r = BlobReader::new(data)?;
        let map = Map::take_tables(&mut r)?;
        let (layers, area_colors, place_kinds, places, placed): (_, _, _, _, Vec<(String, ImagePlacement)>) =
            postcard::from_bytes(r.take_raw()?).map_err(|e| MapError::Parse(format!("baked map's layers: {e}")))?;
        let backgrounds = placed
            .into_iter()
            .map(|(id, placement)| {
                Ok(Background {
                    id,
                    placement,
                    image: ImageBytes::Baked(r.take_raw()?),
                })
            })
            .collect::<Result<_, MapError>>()?;
        r.finish()?;
        Ok(Self {
            map: Arc::new(map),
            layers,
            area_colors,
            place_kinds,
            places,
            backgrounds,
        })
    }

    pub fn layer(&self, id: &str) -> Option<&GroupLayer> {
        self.layers.iter().find(|l| l.id == id)
    }

    //an area id's group in a layer, through the layers it is over (a province's alliance by its country)
    pub fn area_group(&self, layer: &str, area_id: &str) -> Option<&Group> {
        let l = self.layers.iter().position(|l| l.id == layer)?;
        Some(&self.layers[l].groups[super::layers::area_group(&self.layers, l, area_id)?])
    }

    //the border group number area_style gives a layer's group, for MapMode's set_group_label and set_area_group: its index in the layer + 1, as 0 is every area in none of the layer's groups. None if the file has no such layer or group
    pub fn group_number(&self, layer: &str, group_id: &str) -> Option<u32> {
        self.layer(layer)?
            .groups
            .iter()
            .position(|g| g.id == group_id)
            .map(super::layers::group_number)
    }

    pub fn place(&self, id: &str) -> Option<&Place> {
        self.places.iter().find(|p| p.id == id)
    }

    pub fn place_kind(&self, id: &str) -> Option<&PlaceKind> {
        self.place_kinds.iter().find(|k| k.id == id)
    }

    pub fn background(&self, id: &str) -> Option<&Background> {
        self.backgrounds.iter().find(|b| b.id == id)
    }

    //each area's fill and border group from a layer of this file (or none, through the layers it is over) and its per-id colors, as MapMode's set_area_colors and set_area_groups take them. an id's own color wins over its group's; an area with neither is transparent. a group's number is group_number's, and every area in no group shares group 0, MapMode's default
    pub fn area_style(&self, layer: Option<&str>) -> (Vec<Color>, Vec<u32>) {
        let layer = layer.and_then(|id| self.layers.iter().position(|l| l.id == id));
        super::layers::area_style(&self.map, &self.layers, layer, &self.area_colors)
    }
}
