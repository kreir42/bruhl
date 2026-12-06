//groups of areas, such as countries: a layer partitions area ids into groups, and a map can carry any number of layers (country, region, culture...). membership is by area id, so all pieces of a province go together, and lives beside the Map, not in it, since a game changes it at runtime
use super::{AreaId, Map};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Group {
    pub id: String,         //is_valid_id, unique in its layer
    pub color: [f32; 4],    //its areas' fill, as MapMode takes it
    pub areas: Vec<String>, //the area ids in it; an id is in at most one group of a layer
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct GroupLayer {
    pub id: String, //is_valid_id, unique among the map's layers
    pub groups: Vec<Group>,
}

impl GroupLayer {
    //the index of the group holding an area id, if any
    pub fn group_of(&self, area_id: &str) -> Option<usize> {
        self.groups.iter().position(|g| g.areas.iter().any(|a| a == area_id))
    }

    //each grouped area id's group index
    pub fn group_index(&self) -> HashMap<&str, usize> {
        self.groups
            .iter()
            .enumerate()
            .flat_map(|(g, group)| group.areas.iter().map(move |a| (a.as_str(), g)))
            .collect()
    }
}

//per area of map, its id
fn area_ids(map: &Map) -> Vec<Option<&str>> {
    (0..map.areas().len()).map(|a| map.area_id(AreaId(a as u32))).collect()
}

//each area's fill and border group from a layer and per-id colors, as MapMode's set_area_colors and set_area_groups take them. an id's own color wins over its group's; an area with neither is transparent. group i is i + 1, and every area in no group shares group 0, MapMode's default, so the borders among them draw as within a group
pub fn area_style(map: &Map, layer: Option<&GroupLayer>, area_colors: &BTreeMap<String, [f32; 4]>) -> (Vec<[f32; 4]>, Vec<u32>) {
    area_style_of(&area_ids(map), layer, area_colors)
}

//area_style over the areas' ids given directly, for a map whose areas carry none (an editor's, which renames without rebuilding)
pub fn area_style_of(ids: &[Option<&str>], layer: Option<&GroupLayer>, area_colors: &BTreeMap<String, [f32; 4]>) -> (Vec<[f32; 4]>, Vec<u32>) {
    let index = layer.map(GroupLayer::group_index).unwrap_or_default();
    ids.iter()
        .map(|id| {
            let group = id.and_then(|id| index.get(id).copied());
            let own = id.and_then(|id| area_colors.get(id));
            let color = own.copied().or_else(|| Some(layer?.groups[group?].color)).unwrap_or([0.0; 4]);
            (color, group.map_or(0, |g| g as u32 + 1))
        })
        .unzip()
}
