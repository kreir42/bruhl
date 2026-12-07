//groups of areas, such as countries, and groups of those, such as alliances: a layer partitions area ids into groups, or, nested over an earlier layer, that layer's groups. a map can carry any number of layers (country, region, culture, alliance...). membership is by id, so all pieces of a province go together, and lives beside the Map, not in it, since a game changes it at runtime
use super::{AreaId, Map};
use crate::Color;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Group {
    pub id: String,           //is_valid_id, unique in its layer
    pub color: Option<Color>, //its areas' fill, as MapMode takes it; None leaves them unfilled, as an area id without its own color is
    pub members: Vec<String>, //area ids, or in a nested layer the group ids of the layer it is over; a member is in at most one group of a layer
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct GroupLayer {
    pub id: String,           //is_valid_id, unique among the map's layers
    pub over: Option<String>, //the earlier layer whose groups this one's groups hold (alliances over countries); None: they hold area ids
    pub groups: Vec<Group>,
}

impl GroupLayer {
    //the index of the group holding a member (an area id, or in a nested layer a group id of the layer it is over), if any
    pub fn group_of(&self, member: &str) -> Option<usize> {
        self.groups.iter().position(|g| g.members.iter().any(|m| m == member))
    }

    //each member's group index
    pub fn group_index(&self) -> HashMap<&str, usize> {
        self.groups
            .iter()
            .enumerate()
            .flat_map(|(g, group)| group.members.iter().map(move |m| (m.as_str(), g)))
            .collect()
    }
}

//the index of the layer a nested layer is over, if it is and that layer exists
pub fn layer_over(layers: &[GroupLayer], layer: usize) -> Option<usize> {
    let over = layers[layer].over.as_deref()?;
    layers.iter().position(|l| l.id == over)
}

//each area id's group index in layers[layer], through the layers it is over: an alliance layer's groups hold countries, whose groups hold area ids. an id whose chain breaks (no country, or a country in no alliance) is in none
pub fn area_groups(layers: &[GroupLayer], layer: usize) -> HashMap<&str, usize> {
    let own = layers[layer].group_index();
    match layer_over(layers, layer) {
        None if layers[layer].over.is_none() => own,
        None => HashMap::new(), //over a layer that isn't there: validate refuses it in a file
        Some(under) => {
            let names = &layers[under].groups;
            area_groups(layers, under)
                .into_iter()
                .filter_map(|(area, g)| Some((area, *own.get(names[g].id.as_str())?)))
                .collect()
        }
    }
}

//an area id's group index in layers[layer], through the layers it is over, as area_groups
pub fn area_group(layers: &[GroupLayer], layer: usize, area_id: &str) -> Option<usize> {
    match layer_over(layers, layer) {
        None if layers[layer].over.is_none() => layers[layer].group_of(area_id),
        None => None,
        Some(under) => {
            let g = area_group(layers, under, area_id)?;
            layers[layer].group_of(&layers[under].groups[g].id)
        }
    }
}

//the border group number of a layer's group index i: i + 1, as 0 is every area in none of the layer's groups (MapFile::group_number)
pub(crate) fn group_number(index: usize) -> u32 {
    index as u32 + 1
}

//per area of map, its id
fn area_ids(map: &Map) -> Vec<Option<&str>> {
    (0..map.area_count()).map(|a| map.area_id(AreaId(a as u32))).collect()
}

//each area's fill and border group from layers[layer] (through the layers it is over) and per-id colors, as MapMode's set_area_colors and set_area_groups take them. an id's own color wins over its group's; an area with neither is transparent. group i is group_number's i + 1, and every area in no group shares group 0, MapMode's default, so the borders among them draw as within a group
pub(crate) fn area_style(map: &Map, layers: &[GroupLayer], layer: Option<usize>, area_colors: &BTreeMap<String, Color>) -> (Vec<Color>, Vec<u32>) {
    area_style_of(&area_ids(map), layers, layer, area_colors)
}

//area_style over the areas' ids given directly, for a map whose areas carry none (an editor's, which renames without rebuilding)
pub fn area_style_of(
    ids: &[Option<&str>],
    layers: &[GroupLayer],
    layer: Option<usize>,
    area_colors: &BTreeMap<String, Color>,
) -> (Vec<Color>, Vec<u32>) {
    let index = layer.map(|l| area_groups(layers, l)).unwrap_or_default();
    ids.iter()
        .map(|id| {
            let group = id.and_then(|id| index.get(id).copied());
            let own = id.and_then(|id| area_colors.get(id));
            let color = own.copied().or_else(|| layers[layer?].groups[group?].color).unwrap_or(Color::TRANSPARENT);
            (color, group.map_or(0, group_number))
        })
        .unzip()
}
