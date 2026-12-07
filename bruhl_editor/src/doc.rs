//the map being edited: an Editor over its graph, whose faces' labels are the areas' ids, carrying the group layers, per-id colors, places and background images as undoable data. a .bruhl file is the graph baked into a map, with those
use crate::import::{Imported, slugify};
use anyhow::{Result, anyhow, bail};
use bruhl::{
    __private::{MapData, area_group, bruhl_header, image_format, layer_over},
    Background, Color, Encoding, Group, GroupLayer, ImagePlacement, Place, PlaceKind, is_valid_id,
};
use bruhl_edit::{
    convert::{Purpose, from_builder, to_builder},
    editor::{EditData, Editor},
    topo::graph::{FaceId, Graph, LabelId},
};
use std::{
    collections::{BTreeMap, BTreeSet, HashMap, HashSet},
    path::PathBuf,
};

//the group layers and per-id colors, keyed by area id (a nested layer by the group ids of the layer it is over), the places and their kinds, and the background images. every area id named is some face's: after_edit drops the ones an edit took off the map, in the same undo step. an image's bytes are shared, so an undo step doesn't copy them
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Styling {
    pub layers: Vec<GroupLayer>,
    pub area_colors: BTreeMap<String, Color>,
    pub place_kinds: Vec<PlaceKind>,
    pub places: Vec<Place>, //each of one of place_kinds
    pub backgrounds: Vec<Background>,
}

impl Styling {
    //the layers whose groups hold area ids, not other groups
    fn area_layers_mut(&mut self) -> impl Iterator<Item = &mut GroupLayer> {
        self.layers.iter_mut().filter(|l| l.over.is_none())
    }

    //every area id the styling names
    pub fn named_ids(&self) -> BTreeSet<&str> {
        let area_layers = self.layers.iter().filter(|l| l.over.is_none());
        let grouped = area_layers.flat_map(|l| &l.groups).flat_map(|g| &g.members);
        grouped.chain(self.area_colors.keys()).map(String::as_str).collect()
    }

    fn retain_ids(&mut self, keep: impl Fn(&str) -> bool) {
        for group in self.area_layers_mut().flat_map(|l| &mut l.groups) {
            group.members.retain(|a| keep(a));
        }
        self.area_colors.retain(|id, _| keep(id));
    }

    //old becomes new wherever it is named. where new is already grouped in a layer, or has its own color, that stays and old's goes
    fn rename_id(&mut self, old: &str, new: &str) {
        for layer in self.area_layers_mut() {
            rename_member(layer, old, new);
        }
        if let Some(color) = self.area_colors.remove(old) {
            self.area_colors.entry(new.to_owned()).or_insert(color);
        }
    }
}

//a member renamed in a layer's groups; where new is already grouped, that stays and old goes
fn rename_member(layer: &mut GroupLayer, old: &str, new: &str) {
    let has_new = layer.group_of(new).is_some();
    for group in &mut layer.groups {
        if has_new {
            group.members.retain(|m| m != old);
        } else if let Some(m) = group.members.iter_mut().find(|m| *m == old) {
            *m = new.to_owned();
        }
    }
}

//the undo-merging key of a dragged value: what is dragged, and which one of them
fn merge_key(what: u8, which: u64) -> u64 {
    (what as u64) << 56 | which & ((1 << 56) - 1)
}

impl EditData for Styling {
    fn after_edit(&mut self, graph: &Graph) {
        let ids = face_ids(graph);
        self.retain_ids(|id| ids.contains(id));
    }
}

//the ids some face has
fn face_ids(graph: &Graph) -> HashSet<&str> {
    graph.faces.values().filter_map(|f| Some(graph.labels[f.label?].name.as_str())).collect()
}

fn label_named(graph: &Graph, name: &str) -> Option<LabelId> {
    graph.labels.iter().find(|(_, l)| l.name == name).map(|(id, _)| id)
}

//base, or where taken says it is, base with the first free number: "relief", "relief-2"... a base already ending in -1 counts on from it: "city-1", "city-2"...
fn free_id(base: &str, taken: impl Fn(&str) -> bool) -> String {
    let stem = base.strip_suffix("-1").unwrap_or(base);
    (1..)
        .map(|n| if n == 1 { base.to_owned() } else { format!("{stem}-{n}") })
        .find(|id| !taken(id))
        .expect("some suffix is free")
}

fn check_id(what: &str, id: &str) -> Result<()> {
    if !is_valid_id(id) {
        bail!("{what} {id:?} isn't a valid id: use ASCII letters, digits, '_' and '-'");
    }
    Ok(())
}

pub struct Document {
    pub editor: Editor<Styling>,
    pub path: Option<PathBuf>,            //where it was opened from or last saved to
    pub encoding: Encoding,               //what Save writes: what it was opened as, or binary
    saved: Option<u64>,                   //the editor's state_id when last opened or saved; None until it is on disk
    pub notes: Vec<String>,               //what the import that made this document skipped or changed
    pub sources: HashMap<FaceId, String>, //each imported face's value in the import field, while the face lasts
    pub source_field: Option<String>,     //the field an import read; None for an opened .bruhl
}

impl Default for Document {
    fn default() -> Self {
        let editor = Editor::default();
        let saved = Some(editor.state_id()); //an empty map has nothing to lose
        Self {
            editor,
            path: None,
            encoding: Encoding::Binary,
            saved,
            notes: Vec::new(),
            sources: HashMap::new(),
            source_field: None,
        }
    }
}

impl Document {
    //a new document from an import: each area a face, labeled with its id
    pub fn from_import(imported: Imported, field: &str) -> Result<Self> {
        let (graph, faces) = from_builder(&imported.builder).map_err(|e| anyhow!("the imported map doesn't load into the editor: {e}"))?;
        let sources = faces.into_iter().zip(imported.sources).filter_map(|(f, v)| Some((f, v?))).collect();
        Ok(Self {
            editor: Editor::with_data(graph, Styling::default()),
            saved: None, //nothing on disk holds it yet
            notes: imported.notes,
            sources,
            source_field: Some(field.to_owned()),
            ..Self::default()
        })
    }

    //swap this map's geometry and ids for an import's, as one undo step, keeping the groups and colors of every id that is still on the map, and its minimum feature size. returns the ids that aren't, which lost their groups and colors
    pub fn reimport(&mut self, mut imported: Imported, field: &str) -> Result<Vec<String>> {
        imported.builder.epsilon = self.editor.graph.epsilon();
        let (graph, faces) = from_builder(&imported.builder).map_err(|e| anyhow!("the imported map doesn't load into the editor: {e}"))?;
        let kept = face_ids(&graph);
        let gone = self
            .editor
            .data()
            .named_ids()
            .into_iter()
            .filter(|id| !kept.contains(id))
            .map(str::to_owned)
            .collect();
        self.sources = faces.into_iter().zip(imported.sources).filter_map(|(f, v)| Some((f, v?))).collect();
        self.editor.replace_graph(graph);
        self.notes = imported.notes;
        self.source_field = Some(field.to_owned());
        Ok(gone)
    }

    //a document from a .bruhl file's bytes, in either encoding
    pub fn open(data: &[u8], path: PathBuf) -> Result<Self> {
        let encoding = bruhl_header(data).map_or(Encoding::Binary, |(e, _, _)| e);
        let file = MapData::from_bruhl(data)?;
        let (graph, _) = from_builder(&file.map).map_err(|e| anyhow!("the map doesn't load into the editor: {e}"))?;
        let editor = Editor::with_data(
            graph,
            Styling {
                layers: file.layers,
                area_colors: file.area_colors,
                place_kinds: file.place_kinds,
                places: file.places,
                backgrounds: file.backgrounds,
            },
        );
        Ok(Self {
            saved: Some(editor.state_id()),
            editor,
            path: Some(path),
            encoding,
            ..Self::default()
        })
    }

    //what Save writes, checked the way a game's load will check it
    pub fn to_bruhl(&self) -> Result<Vec<u8>> {
        let styling = self.editor.data();
        let data = MapData {
            map: to_builder(&self.editor.graph, Purpose::File),
            layers: styling.layers.clone(),
            area_colors: styling.area_colors.clone(),
            place_kinds: styling.place_kinds.clone(),
            places: styling.places.clone(),
            backgrounds: styling.backgrounds.clone(),
        };
        data.validate()?;
        Ok(data.to_bruhl(self.encoding))
    }

    pub fn mark_saved(&mut self, path: PathBuf) {
        self.path = Some(path);
        self.saved = Some(self.editor.state_id());
    }

    //changed since opened or saved, undo back to that state included
    pub fn dirty(&self) -> bool {
        self.saved != Some(self.editor.state_id())
    }

    pub fn styling(&self) -> &Styling {
        self.editor.data()
    }

    pub fn face_count(&self) -> usize {
        self.editor.graph.faces.len()
    }

    pub fn face_id(&self, face: FaceId) -> Option<&str> {
        let graph = &self.editor.graph;
        Some(graph.labels[graph.faces.get(face)?.label?].name.as_str())
    }

    //how many faces have this id: the pieces of what it names
    pub fn pieces(&self, id: &str) -> usize {
        let graph = &self.editor.graph;
        graph
            .faces
            .values()
            .filter(|f| f.label.is_some_and(|l| graph.labels[l].name == id))
            .count()
    }

    pub fn faces_without_id(&self) -> Vec<FaceId> {
        self.editor
            .graph
            .faces
            .iter()
            .filter(|(_, f)| f.label.is_none())
            .map(|(id, _)| id)
            .collect()
    }

    //give a face an id (trimmed; empty takes it away). whole applies it to every piece of the face's id instead, renaming it in the groups and colors too, so a typo is fixed once for all of them; an id other faces already have joins them
    pub fn set_id(&mut self, face: FaceId, id: &str, whole: bool) -> Result<()> {
        let id = id.trim();
        if !id.is_empty() {
            check_id("the id", id)?;
        }
        let new = (!id.is_empty()).then_some(id);
        let old = self.face_id(face).map(str::to_owned);
        if new == old.as_deref() {
            return Ok(());
        }
        self.editor.edit(|graph, styling| {
            let label = new.map(|n| label_named(graph, n).unwrap_or_else(|| graph.add_label(n)));
            let faces: Vec<FaceId> = match (&old, whole) {
                (Some(old), true) => graph
                    .faces
                    .iter()
                    .filter(|(_, f)| f.label.is_some_and(|l| graph.labels[l].name == *old))
                    .map(|(id, _)| id)
                    .collect(),
                _ => vec![face],
            };
            for f in faces {
                let _ = graph.set_face_label(f, label);
            }
            if let (Some(old), Some(new), true) = (&old, new, whole) {
                styling.rename_id(old, new);
            }
            true
        });
        Ok(())
    }

    //a styling edit as one undo step; edit returns whether it changed anything
    fn style(&mut self, edit: impl FnOnce(&mut Styling) -> bool) -> bool {
        self.editor.edit(|_, styling| edit(styling))
    }

    //a new layer, last, grouping area ids, or over another layer, grouping its groups (alliances over countries)
    pub fn add_layer(&mut self, id: &str, over: Option<usize>) -> Result<()> {
        let id = id.trim();
        check_id("the layer id", id)?;
        if self.styling().layers.iter().any(|l| l.id == id) {
            bail!("there is already a layer {id:?}");
        }
        let over = over.map(|l| self.styling().layers[l].id.clone());
        self.style(|s| {
            s.layers.push(GroupLayer {
                id: id.to_owned(),
                over,
                groups: Vec::new(),
            });
            true
        });
        Ok(())
    }

    //a layer's new id, which the layers over it follow
    pub fn rename_layer(&mut self, layer: usize, id: &str) -> Result<()> {
        let id = id.trim();
        check_id("the layer id", id)?;
        if self.styling().layers.iter().enumerate().any(|(i, l)| l.id == id && i != layer) {
            bail!("there is already a layer {id:?}");
        }
        self.style(|s| {
            let old = std::mem::replace(&mut s.layers[layer].id, id.to_owned());
            for over in s.layers.iter_mut().filter_map(|l| l.over.as_mut()).filter(|o| **o == old) {
                *over = id.to_owned();
            }
            old != id
        });
        Ok(())
    }

    //the layers nested over a layer
    pub fn layers_over(&self, layer: usize) -> Vec<usize> {
        let layers = &self.styling().layers;
        (0..layers.len()).filter(|&l| layer_over(layers, l) == Some(layer)).collect()
    }

    //remove a layer; refused while another is over it
    pub fn remove_layer(&mut self, layer: usize) -> Result<()> {
        if let Some(&over) = self.layers_over(layer).first() {
            let layers = &self.styling().layers;
            bail!("layer {:?} is over {:?}: delete it first", layers[over].id, layers[layer].id);
        }
        self.style(|s| {
            s.layers.remove(layer);
            true
        });
        Ok(())
    }

    //what a layer's groups hold for an area id: the id itself, or in a nested layer the area's group in the layer it is over (its country, for an alliance). None where that chain breaks
    pub fn member_for_area(&self, layer: usize, area_id: &str) -> Option<String> {
        let layers = &self.styling().layers;
        if layers[layer].over.is_none() {
            return Some(area_id.to_owned());
        }
        let under = layer_over(layers, layer)?;
        Some(layers[under].groups[area_group(layers, under, area_id)?].id.clone())
    }

    pub fn add_group(&mut self, layer: usize, id: &str, color: Option<Color>) -> Result<()> {
        let id = id.trim();
        check_id("the group id", id)?;
        if self.styling().layers[layer].groups.iter().any(|g| g.id == id) {
            bail!("layer {:?} already has a group {id:?}", self.styling().layers[layer].id);
        }
        self.style(|s| {
            s.layers[layer].groups.push(Group {
                id: id.to_owned(),
                color,
                members: Vec::new(),
            });
            true
        });
        Ok(())
    }

    pub fn rename_group(&mut self, layer: usize, group: usize, id: &str) -> Result<()> {
        let id = id.trim();
        check_id("the group id", id)?;
        let groups = &self.styling().layers[layer].groups;
        if groups.iter().enumerate().any(|(i, g)| g.id == id && i != group) {
            bail!("layer {:?} already has a group {id:?}", self.styling().layers[layer].id);
        }
        let over = self.layers_over(layer);
        self.style(|s| {
            let old = std::mem::replace(&mut s.layers[layer].groups[group].id, id.to_owned());
            for &l in &over {
                rename_member(&mut s.layers[l], &old, id);
            }
            old != id
        });
        Ok(())
    }

    //remove a group, and its membership in the layers over its layer
    pub fn remove_group(&mut self, layer: usize, group: usize) {
        let over = self.layers_over(layer);
        self.style(|s| {
            let gone = s.layers[layer].groups.remove(group).id;
            for &l in &over {
                for g in &mut s.layers[l].groups {
                    g.members.retain(|m| *m != gone);
                }
            }
            true
        });
    }

    //a group's color, or none; a drag through many colors is one undo step
    pub fn set_group_color(&mut self, layer: usize, group: usize, color: Option<Color>) {
        let key = merge_key(1, (layer as u64) << 28 | group as u64);
        self.editor
            .edit_merging(key, |_, s| std::mem::replace(&mut s.layers[layer].groups[group].color, color) != color);
    }

    //put an area in a group of a layer, or in none, by what the layer's groups hold for it (see member_for_area). an area without an id gets one in the same undo step, named for the group ("turkey-1", "turkey-2"...), so a group can hold parts nobody cared to name
    pub fn group_area(&mut self, layer: usize, face: FaceId, group: Option<usize>) -> Result<()> {
        let layers = &self.styling().layers;
        let unchained = || {
            let under = layer_over(layers, layer).map_or("", |u| layers[u].id.as_str());
            anyhow!("The area is in no {under} group, which this layer's groups hold: put it in one first")
        };
        if let Some(id) = self.face_id(face) {
            let member = self.member_for_area(layer, id).ok_or_else(unchained)?;
            self.assign(layer, &member, group);
            return Ok(());
        }
        let Some(group) = group else { return Ok(()) }; //without an id it is in no group already
        if layers[layer].over.is_some() {
            return Err(unchained());
        }
        let graph = &self.editor.graph;
        let id = free_id(&format!("{}-1", layers[layer].groups[group].id), |id| label_named(graph, id).is_some());
        self.editor.edit(|graph, styling| {
            let label = graph.add_label(&id);
            let _ = graph.set_face_label(face, Some(label));
            styling.layers[layer].groups[group].members.push(id.clone());
            true
        });
        Ok(())
    }

    //put a member (an area id, or in a nested layer a group id of the layer it is over; see member_for_area) in a group of a layer, leaving any other group of it, or in none
    pub fn assign(&mut self, layer: usize, member: &str, group: Option<usize>) {
        if self.styling().layers[layer].group_of(member) == group {
            return;
        }
        self.style(|s| {
            for g in &mut s.layers[layer].groups {
                g.members.retain(|m| m != member);
            }
            if let Some(g) = group {
                s.layers[layer].groups[g].members.push(member.to_owned());
            }
            true
        });
    }

    //an id's own color, which wins over its groups', or none; a drag through many colors is one undo step
    pub fn set_id_color(&mut self, id: &str, color: Option<Color>) {
        let key = merge_key(2, id.bytes().fold(0u64, |h, b| h.wrapping_mul(31).wrapping_add(b as u64)));
        self.editor.edit_merging(key, |_, s| match color {
            Some(c) => s.area_colors.insert(id.to_owned(), c) != Some(c),
            None => s.area_colors.remove(id).is_some(),
        });
    }

    pub fn add_place_kind(&mut self, id: &str, color: Color) -> Result<()> {
        let id = id.trim();
        check_id("the place kind id", id)?;
        if self.styling().place_kinds.iter().any(|k| k.id == id) {
            bail!("there is already a place kind {id:?}");
        }
        self.style(|s| {
            s.place_kinds.push(PlaceKind { id: id.to_owned(), color });
            true
        });
        Ok(())
    }

    //a place kind's new id, which its places follow
    pub fn rename_place_kind(&mut self, kind: usize, id: &str) -> Result<()> {
        let id = id.trim();
        check_id("the place kind id", id)?;
        if self.styling().place_kinds.iter().enumerate().any(|(i, k)| k.id == id && i != kind) {
            bail!("there is already a place kind {id:?}");
        }
        self.style(|s| {
            let old = std::mem::replace(&mut s.place_kinds[kind].id, id.to_owned());
            for place in s.places.iter_mut().filter(|p| p.kind == old) {
                place.kind = id.to_owned();
            }
            old != id
        });
        Ok(())
    }

    //remove a place kind and its places
    pub fn remove_place_kind(&mut self, kind: usize) {
        self.style(|s| {
            let gone = s.place_kinds.remove(kind).id;
            s.places.retain(|p| p.kind != gone);
            true
        });
    }

    //a place kind's color; a drag through many colors is one undo step
    pub fn set_place_kind_color(&mut self, kind: usize, color: Color) {
        let key = merge_key(4, kind as u64);
        self.editor
            .edit_merging(key, |_, s| std::mem::replace(&mut s.place_kinds[kind].color, color) != color);
    }

    //a new place of a kind at (lat, lon) radians, under an id made from the kind's that no other place has. returns its index
    pub fn add_place(&mut self, kind: usize, lat: f64, lon: f64) -> usize {
        let kind = self.styling().place_kinds[kind].id.clone();
        let id = free_id(&format!("{kind}-1"), |id| self.styling().places.iter().any(|p| p.id == id));
        self.style(|s| {
            s.places.push(Place { id, kind, lat, lon });
            true
        });
        self.styling().places.len() - 1
    }

    pub fn rename_place(&mut self, place: usize, id: &str) -> Result<()> {
        let id = id.trim();
        check_id("the place id", id)?;
        if self.styling().places.iter().enumerate().any(|(i, p)| p.id == id && i != place) {
            bail!("there is already a place {id:?}");
        }
        self.style(|s| std::mem::replace(&mut s.places[place].id, id.to_owned()) != id);
        Ok(())
    }

    pub fn set_place_kind(&mut self, place: usize, kind: usize) {
        let kind = self.styling().place_kinds[kind].id.clone();
        self.style(|s| std::mem::replace(&mut s.places[place].kind, kind.clone()) != kind);
    }

    //where a place is, (lat, lon) radians; one undo step per call, so a drag commits once on release
    pub fn move_place(&mut self, place: usize, lat: f64, lon: f64) {
        self.style(|s| {
            let p = &mut s.places[place];
            let moved = (p.lat, p.lon) != (lat, lon);
            (p.lat, p.lon) = (lat, lon);
            moved
        });
    }

    pub fn remove_place(&mut self, place: usize) {
        self.style(|s| {
            s.places.remove(place);
            true
        });
    }

    //a background from a PNG or JPEG file's bytes, covering the whole globe, under an id made from name (the file's stem) that no other background has. returns the id
    pub fn add_background(&mut self, image: Vec<u8>, name: &str) -> Result<String> {
        if image_format(&image).is_none() {
            bail!("a background must be a PNG or JPEG image");
        }
        let base = slugify(name).unwrap_or_else(|| "background".to_owned());
        let id = free_id(&base, |id| self.styling().backgrounds.iter().any(|b| b.id == id));
        self.style(|s| {
            s.backgrounds.push(Background {
                id: id.clone(),
                placement: ImagePlacement::default(),
                image: image.into(),
            });
            true
        });
        Ok(id)
    }

    pub fn rename_background(&mut self, background: usize, id: &str) -> Result<()> {
        let id = id.trim();
        check_id("the background id", id)?;
        if self.styling().backgrounds.iter().enumerate().any(|(i, b)| b.id == id && i != background) {
            bail!("there is already a background {id:?}");
        }
        self.style(|s| std::mem::replace(&mut s.backgrounds[background].id, id.to_owned()) != id);
        Ok(())
    }

    pub fn remove_background(&mut self, background: usize) {
        self.style(|s| {
            s.backgrounds.remove(background);
            true
        });
    }

    //where a background lies on the sphere; a slider dragged through many values is one undo step
    pub fn set_background_placement(&mut self, background: usize, placement: ImagePlacement) {
        let key = merge_key(3, background as u64);
        self.editor.edit_merging(key, |_, s| {
            std::mem::replace(&mut s.backgrounds[background].placement, placement) != placement
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::import::{ImportOptions, import};

    //two triangles labeled France and one labeled Spain, as globe_tiler exports them: France merged into one MultiPolygon
    const TOPOJSON: &str = r#"{"type":"Topology","objects":{"faces":{"type":"GeometryCollection","geometries":[
        {"type":"MultiPolygon","arcs":[[[0]],[[1]]],"properties":{"label":"France"}},
        {"type":"Polygon","arcs":[[2]],"properties":{"label":"Spain"}}]}},
        "arcs":[[[0,5],[-5,-3],[5,-3],[0,5]],[[57,5],[52,-3],[62,-3],[57,5]],[[0,45],[-5,37],[5,37],[0,45]]]}"#;

    fn doc() -> Document {
        let opts = ImportOptions::default();
        Document::from_import(import(TOPOJSON.as_bytes(), &opts).unwrap(), &opts.field).unwrap()
    }

    fn face_of(d: &Document, id: &str) -> FaceId {
        d.editor.graph.faces.iter().find(|(f, _)| d.face_id(*f) == Some(id)).unwrap().0
    }

    fn countries(d: &mut Document) {
        d.add_layer("country", None).unwrap();
        d.add_group(0, "fra", Some(Color::rgb(0.0, 0.0, 1.0))).unwrap();
        d.add_group(0, "esp", Some(Color::rgb(1.0, 0.0, 0.0))).unwrap();
        d.assign(0, "France", Some(0));
        d.assign(0, "Spain", Some(1));
    }

    #[test]
    fn whole_renames_every_piece_and_its_groups_and_otherwise_one_leaves() {
        let mut d = doc();
        countries(&mut d);
        assert_eq!(
            (d.pieces("France"), d.pieces("Spain"), d.faces_without_id().len()),
            (2, 1, 1),
            "the sea has no id"
        );
        d.set_id(face_of(&d, "France"), "paris", true).unwrap();
        assert_eq!(d.pieces("paris"), 2, "whole renames both pieces");
        assert_eq!(d.styling().layers[0].groups[0].members, ["paris"], "and the id in its group");
        let piece = face_of(&d, "paris");
        d.set_id(piece, "corsica", false).unwrap();
        assert_eq!((d.pieces("paris"), d.pieces("corsica")), (1, 1), "otherwise the piece leaves alone");
        d.set_id(piece, "Spain", false).unwrap();
        assert_eq!(d.pieces("Spain"), 2, "an id other faces have joins them");
        d.set_id(face_of(&d, "Spain"), "paris", true).unwrap();
        assert_eq!(d.pieces("paris"), 3);
        assert_eq!(
            (
                d.styling().layers[0].groups[0].members.as_slice(),
                d.styling().layers[0].groups[1].members.len()
            ),
            (["paris".to_owned()].as_slice(), 0),
            "merged into an id that has a group: it keeps its own"
        );
        d.set_id(face_of(&d, "paris"), " ", true).unwrap();
        assert_eq!(d.faces_without_id().len(), 4, "empty takes the id away, whole: from every piece");
        assert!(d.styling().named_ids().is_empty(), "and from the groups");
    }

    #[test]
    fn ids_and_styling_go_back_together_on_undo() {
        let mut d = doc();
        countries(&mut d);
        let before = d.styling().clone();
        d.set_id(face_of(&d, "France"), "", true).unwrap();
        assert!(d.styling().layers[0].groups[0].members.is_empty());
        d.editor.undo();
        assert_eq!((d.styling(), d.pieces("France")), (&before, 2));
        for c in [0.1, 0.2, 0.3] {
            d.set_group_color(0, 0, Some(Color::rgb(c, 0.0, 1.0)));
        }
        d.editor.undo();
        assert_eq!(d.styling(), &before, "a dragged color is one step");
        d.set_group_color(0, 0, None);
        assert_eq!(d.styling().layers[0].groups[0].color, None, "a group can go without a color");
        d.editor.undo();
        assert_eq!(d.styling(), &before);
    }

    #[test]
    fn invalid_or_taken_ids_are_refused_and_change_nothing() {
        let mut d = doc();
        countries(&mut d);
        let state = d.editor.state_id();
        assert!(d.set_id(face_of(&d, "France"), "Île-de-France", false).is_err());
        assert!(d.add_layer("country", None).is_err());
        assert!(d.add_layer("two words", None).is_err());
        assert!(d.add_group(0, "fra", Some(Color::TRANSPARENT)).is_err());
        assert!(d.rename_group(0, 1, "fra").is_err());
        assert_eq!(d.editor.state_id(), state);
    }

    #[test]
    fn a_saved_document_opens_as_it_was_in_both_encodings() {
        let mut d = doc();
        countries(&mut d);
        d.set_id_color("Spain", Some(Color::rgb(0.5, 0.5, 0.5)));
        assert!(d.dirty());
        for encoding in [Encoding::Binary, Encoding::Text] {
            d.encoding = encoding;
            let bytes = d.to_bruhl().unwrap();
            d.mark_saved(PathBuf::from("x.bruhl"));
            assert!(!d.dirty());
            let opened = Document::open(&bytes, PathBuf::from("x.bruhl")).unwrap();
            assert_eq!((opened.styling(), opened.encoding, opened.dirty()), (d.styling(), encoding, false));
            assert_eq!((opened.pieces("France"), opened.faces_without_id().len()), (2, 1));
            let file = bruhl::MapFile::from_bruhl(&bytes).unwrap();
            assert_eq!(file.map.areas_by_id("France").len(), 2, "bruhl reads the ids back, pieces and all");
            assert_eq!(
                file.area_style(Some("country"))
                    .0
                    .iter()
                    .filter(|c| **c == Color::rgb(0.0, 0.0, 1.0))
                    .count(),
                2
            );
        }
        d.set_id(face_of(&d, "Spain"), "esp", true).unwrap();
        d.editor.undo();
        assert!(!d.dirty(), "undo back to the saved state");
    }

    //backgrounds get free ids from their file names, a dragged placement is one undo step, and they are saved and opened again as they were, sharing their bytes with the undo steps rather than copying them
    #[test]
    fn backgrounds_are_added_placed_and_saved() {
        const PNG: &[u8] = b"\x89PNG\r\n\x1a\n...";
        let mut d = doc();
        assert!(d.add_background(b"GIF89a".to_vec(), "relief").is_err(), "neither PNG nor JPEG");
        assert_eq!(d.add_background(PNG.to_vec(), "Relief map").unwrap(), "relief_map");
        assert_eq!(d.add_background(PNG.to_vec(), "Relief map").unwrap(), "relief_map-2", "the id is free");
        assert_eq!(d.add_background(PNG.to_vec(), "日本").unwrap(), "ri_ben");
        assert_eq!(d.add_background(PNG.to_vec(), "").unwrap(), "background");
        assert!(d.rename_background(1, "relief_map").is_err());
        d.rename_background(1, "political").unwrap();
        let image = d.styling().backgrounds[1].image.clone();
        let before = d.styling().clone();
        for top in [1.0, 1.1, 1.2] {
            let placement = ImagePlacement {
                top_lat: top,
                ..ImagePlacement::default()
            };
            d.set_background_placement(1, placement);
        }
        assert_eq!(d.styling().backgrounds[1].placement.top_lat, 1.2);
        assert!(d.styling().backgrounds[1].image.same(&image), "an edit shares the image's bytes");
        d.editor.undo();
        assert_eq!(d.styling(), &before, "a dragged placement is one step");
        d.editor.redo();
        d.remove_background(2);
        for encoding in [Encoding::Binary, Encoding::Text] {
            d.encoding = encoding;
            let opened = Document::open(&d.to_bruhl().unwrap(), PathBuf::from("x.bruhl")).unwrap();
            assert_eq!(opened.styling().backgrounds, d.styling().backgrounds);
        }
        let ids: Vec<&str> = d.styling().backgrounds.iter().map(|b| b.id.as_str()).collect();
        assert_eq!(ids, ["relief_map", "political", "background"]);
    }

    //a re-import replaces the geometry and keeps the styling of the ids still there, naming the rest
    #[test]
    fn reimport_keeps_the_styling_of_ids_that_remain() {
        let mut d = doc();
        countries(&mut d);
        let without_spain = TOPOJSON.replace(r#""label":"Spain""#, r#""label":"Portugal""#);
        let gone = d
            .reimport(import(without_spain.as_bytes(), &ImportOptions::default()).unwrap(), "label")
            .unwrap();
        assert_eq!(gone, ["Spain"]);
        assert_eq!(d.styling().layers[0].groups[0].members, ["France"]);
        assert!(d.styling().layers[0].groups[1].members.is_empty());
        assert_eq!(d.pieces("Portugal"), 1);
        d.editor.undo();
        assert_eq!(
            (d.pieces("Spain"), d.styling().layers[0].groups[1].members.len()),
            (1, 1),
            "one undo step"
        );
    }

    //an import's minimum feature size is the new map's, kept through a save and a load, and an import into the map keeps the map's own
    #[test]
    fn a_map_keeps_the_minimum_feature_size_it_was_imported_with() {
        let opts = ImportOptions {
            epsilon: 2e-4,
            ..ImportOptions::default()
        };
        let mut d = Document::from_import(import(TOPOJSON.as_bytes(), &opts).unwrap(), &opts.field).unwrap();
        assert_eq!(d.editor.graph.epsilon(), 2e-4);
        let opened = Document::open(&d.to_bruhl().unwrap(), PathBuf::from("x.bruhl")).unwrap();
        assert_eq!(opened.editor.graph.epsilon(), 2e-4, "saved and loaded");
        d.reimport(import(TOPOJSON.as_bytes(), &ImportOptions::default()).unwrap(), "label")
            .unwrap();
        assert_eq!(d.editor.graph.epsilon(), 2e-4, "the map's own, not the import's default");
    }

    //an area without an id joins a group of an area layer under an id named for the group, counting on past the ids taken, in one undo step; a nested layer still wants the area in a group of the layer it is over
    #[test]
    fn an_area_without_an_id_joins_a_group_under_one_named_for_it() {
        let mut d = doc();
        countries(&mut d);
        d.add_layer("alliance", Some(0)).unwrap();
        d.add_group(1, "west", Some(Color::rgb(0.0, 0.0, 0.8))).unwrap();
        let [unnamed] = d.faces_without_id()[..] else {
            panic!("one face without an id")
        };
        assert!(
            d.group_area(1, unnamed, Some(0)).is_err(),
            "an alliance holds countries, and it is in none"
        );
        assert_eq!(d.face_id(unnamed), None, "so it stays without an id");
        d.set_id(face_of(&d, "Spain"), "fra-1", false).unwrap();
        d.group_area(0, unnamed, Some(0)).unwrap();
        assert_eq!(d.face_id(unnamed), Some("fra-2"), "fra-1 is taken");
        assert_eq!(d.styling().layers[0].groups[0].members, ["France", "fra-2"]);
        d.group_area(0, unnamed, Some(1)).unwrap();
        assert_eq!(d.face_id(unnamed), Some("fra-2"), "an id once given stays, as any other");
        assert_eq!(d.styling().layers[0].group_of("fra-2"), Some(1));
        d.editor.undo();
        d.editor.undo();
        assert_eq!(
            (d.face_id(unnamed), d.styling().layers[0].group_of("fra-2")),
            (None, None),
            "the id and the membership go back in one step"
        );
    }

    //an alliance layer over the countries: it holds country ids, which follow the countries' renames and removals, and its country layer can't go while it is there
    #[test]
    fn a_nested_layer_groups_groups_and_follows_them() {
        let mut d = doc();
        countries(&mut d);
        d.add_layer("alliance", Some(0)).unwrap();
        d.add_group(1, "west", Some(Color::rgb(0.0, 0.0, 0.8))).unwrap();
        assert_eq!(
            d.member_for_area(1, "France").as_deref(),
            Some("fra"),
            "an alliance holds the area's country"
        );
        assert_eq!(d.member_for_area(0, "France").as_deref(), Some("France"));
        d.assign(1, "fra", Some(0));
        d.assign(1, "esp", Some(0));
        d.rename_group(0, 0, "france").unwrap();
        assert_eq!(
            d.styling().layers[1].groups[0].members,
            ["france", "esp"],
            "a country's rename reaches its alliance"
        );
        d.remove_group(0, 1);
        assert_eq!(d.styling().layers[1].groups[0].members, ["france"], "and so does its removal");
        d.set_id(face_of(&d, "France"), "paris", true).unwrap();
        assert_eq!(
            (
                d.styling().layers[0].groups[0].members.as_slice(),
                d.styling().layers[1].groups[0].members.len()
            ),
            (["paris".to_owned()].as_slice(), 1),
            "an area id's rename reaches the countries but not the alliances, which hold none"
        );
        assert!(d.remove_layer(0).is_err(), "the alliances are over the countries");
        d.rename_layer(0, "nation").unwrap();
        assert_eq!(d.styling().layers[1].over.as_deref(), Some("nation"));
        let saved = Document::open(&d.to_bruhl().unwrap(), PathBuf::from("x.bruhl")).unwrap();
        assert_eq!(saved.styling().layers, d.styling().layers);
        let file = bruhl::MapFile::from_bruhl(&d.to_bruhl().unwrap()).unwrap();
        assert_eq!(file.area_group("alliance", "paris").map(|g| g.id.as_str()), Some("west"));
        d.remove_layer(1).unwrap();
        d.remove_layer(0).unwrap();
        assert!(d.styling().layers.is_empty());
    }

    //places get free ids from their kind's, follow its renames and go with it, move as one undo step, and are saved and opened again as they were
    #[test]
    fn places_are_added_moved_renamed_and_saved() {
        let mut d = doc();
        d.add_place_kind("city", Color::WHITE).unwrap();
        d.add_place_kind("silo", Color::rgb(1.0, 0.0, 0.0)).unwrap();
        assert!(d.add_place_kind("city", Color::WHITE).is_err());
        assert_eq!(d.add_place(0, 0.1, 0.2), 0);
        d.add_place(0, 0.3, 0.4);
        d.add_place(1, -0.1, -0.2);
        let ids: Vec<&str> = d.styling().places.iter().map(|p| p.id.as_str()).collect();
        assert_eq!(ids, ["city-1", "city-2", "silo-1"]);
        assert!(d.rename_place(1, "city-1").is_err(), "taken");
        assert!(d.rename_place(1, "Москва").is_err(), "not an id");
        d.rename_place(1, "moscow").unwrap();
        assert_eq!(d.add_place(0, 0.0, 0.0), 3);
        assert_eq!(d.styling().places[3].id, "city-2", "a free id again");
        let before = d.styling().clone();
        d.move_place(1, 0.97, 0.65);
        assert_eq!((d.styling().places[1].lat, d.styling().places[1].lon), (0.97, 0.65));
        d.editor.undo();
        assert_eq!(d.styling(), &before, "a move is one step");
        d.set_place_kind(0, 1);
        d.rename_place_kind(1, "icbm").unwrap();
        assert_eq!(d.styling().places[0].kind, "icbm", "a kind's rename reaches its places");
        for encoding in [Encoding::Binary, Encoding::Text] {
            d.encoding = encoding;
            let opened = Document::open(&d.to_bruhl().unwrap(), PathBuf::from("x.bruhl")).unwrap();
            let by_id = |s: &Styling| {
                let mut places = s.places.clone();
                places.sort_by(|a, b| a.id.cmp(&b.id));
                (s.place_kinds.clone(), places)
            };
            assert_eq!(by_id(opened.styling()), by_id(d.styling()), "the file keeps them, by kind");
        }
        d.remove_place_kind(1);
        let ids: Vec<&str> = d.styling().places.iter().map(|p| p.id.as_str()).collect();
        assert_eq!(ids, ["moscow", "city-2"], "a kind goes with its places");
        d.remove_place(0);
        assert_eq!(d.styling().places.len(), 1);
    }
}
