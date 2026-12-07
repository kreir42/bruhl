//named points on the map, such as cities and missile silos, each of a kind. like areas they carry only an id and where they are: a game keys its own data (names, population) by the id, and finds the area a place lies in with Map::area_at
use crate::Color;
use crate::sphere::primitives::lat_lon_to_unit;
use glam::DVec3;
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct PlaceKind {
    pub id: String,   //is_valid_id, unique among the file's place kinds
    pub color: Color, //how an editor, or a game by default, draws its places
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Place {
    pub id: String,   //is_valid_id, unique among the file's places
    pub kind: String, //a PlaceKind's id
    pub lat: f64,     //radians
    pub lon: f64,     //radians, in [-π, π]
}

impl Place {
    //where it is on the unit sphere
    pub fn pos(&self) -> DVec3 {
        lat_lon_to_unit(self.lat, self.lon)
    }
}
