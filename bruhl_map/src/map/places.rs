use crate::Color;
use crate::Point;
use serde::{Deserialize, Serialize};

///A kind of place, such as a city or a missile silo.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct PlaceKind {
    ///A valid id (is_valid_id), unique among the file's place kinds.
    pub id: String,
    ///How an editor, or a game by default, draws its places.
    pub color: Color,
}

///A named point on the map, such as a city. Like an area it carries only an id and where it is: a game keys its own data (a name, a population) by the id.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Place {
    ///A valid id (is_valid_id), unique among the file's places.
    pub id: String,
    ///A PlaceKind's id.
    pub kind: String,
    ///Radians, north positive.
    pub lat: f64,
    ///Radians in -π..=π, east positive.
    pub lon: f64,
}

impl Place {
    ///Where it is on the unit sphere.
    pub fn pos(&self) -> Point {
        Point::from_lat_lon(self.lat, self.lon)
    }
}
