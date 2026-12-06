//the map being edited: an Editor over its graph, whose faces' labels are the areas' ids, carrying the group layers, per-id colors and background images as undoable data. a .bruhl file is the graph baked into a map, with those
use crate::import::{Imported, slugify};
use anyhow::{Result, anyhow, bail};
use bruhl::{Background, Encoding, Group, GroupLayer, ImagePlacement, MapData, image_format, is_valid_id};
use bruhl_edit::{
    convert::{Purpose, from_builder, to_builder},
    editor::{EditData, Editor},
    topo::graph::{DEFAULT_EPSILON, FaceId, Graph, LabelId},
};
use std::{
    collections::{BTreeMap, BTreeSet, HashMap, HashSet},
    path::PathBuf,
};

//the group layers and per-id colors, keyed by area id, and the background images. every id named is some face's: after_edit drops the ones an edit took off the map, in the same undo step. an image's bytes are shared, so an undo step doesn't copy them
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Styling {
    pub layers: Vec<GroupLayer>,
    pub area_colors: BTreeMap<String, [f32; 4]>,
    pub backgrounds: Vec<Background>,
}

impl Styling {
    //every id the styling names
    pub fn named_ids(&self) -> BTreeSet<&str> {
        let grouped = self.layers.iter().flat_map(|l| &l.groups).flat_map(|g| &g.areas);
        grouped.chain(self.area_colors.keys()).map(String::as_str).collect()
    }

    fn retain_ids(&mut self, keep: impl Fn(&str) -> bool) {
        for group in self.layers.iter_mut().flat_map(|l| &mut l.groups) {
            group.areas.retain(|a| keep(a));
        }
        self.area_colors.retain(|id, _| keep(id));
    }

    //old becomes new wherever it is named. where new is already grouped in a layer, or has its own color, that stays and old's goes
    fn rename_id(&mut self, old: &str, new: &str) {
        for layer in &mut self.layers {
            let has_new = layer.group_of(new).is_some();
            for group in &mut layer.groups {
                if has_new {
                    group.areas.retain(|a| a != old);
                } else if let Some(a) = group.areas.iter_mut().find(|a| *a == old) {
                    *a = new.to_owned();
                }
            }
        }
        if let Some(color) = self.area_colors.remove(old) {
            self.area_colors.entry(new.to_owned()).or_insert(color);
        }
    }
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
        let (graph, faces) =
            from_builder(&imported.builder, DEFAULT_EPSILON).map_err(|e| anyhow!("the imported map doesn't load into the editor: {e}"))?;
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

    //swap this map's geometry and ids for an import's, as one undo step, keeping the groups and colors of every id that is still on the map. returns the ids that aren't, which lost their groups and colors
    pub fn reimport(&mut self, imported: Imported, field: &str) -> Result<Vec<String>> {
        let (graph, faces) = from_builder(&imported.builder, self.editor.graph.epsilon())
            .map_err(|e| anyhow!("the imported map doesn't load into the editor: {e}"))?;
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
        let encoding = bruhl::bruhl_header(data).map_or(Encoding::Binary, |(e, _, _)| e);
        let file = MapData::from_bruhl(data)?;
        let (graph, _) = from_builder(&file.map, DEFAULT_EPSILON).map_err(|e| anyhow!("the map doesn't load into the editor: {e}"))?;
        let editor = Editor::with_data(
            graph,
            Styling {
                layers: file.layers,
                area_colors: file.area_colors,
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

    pub fn add_layer(&mut self, id: &str) -> Result<()> {
        let id = id.trim();
        check_id("the layer id", id)?;
        if self.styling().layers.iter().any(|l| l.id == id) {
            bail!("there is already a layer {id:?}");
        }
        self.style(|s| {
            s.layers.push(GroupLayer {
                id: id.to_owned(),
                groups: Vec::new(),
            });
            true
        });
        Ok(())
    }

    pub fn rename_layer(&mut self, layer: usize, id: &str) -> Result<()> {
        let id = id.trim();
        check_id("the layer id", id)?;
        if self.styling().layers.iter().enumerate().any(|(i, l)| l.id == id && i != layer) {
            bail!("there is already a layer {id:?}");
        }
        self.style(|s| std::mem::replace(&mut s.layers[layer].id, id.to_owned()) != id);
        Ok(())
    }

    pub fn remove_layer(&mut self, layer: usize) {
        self.style(|s| {
            s.layers.remove(layer);
            true
        });
    }

    pub fn add_group(&mut self, layer: usize, id: &str, color: [f32; 4]) -> Result<()> {
        let id = id.trim();
        check_id("the group id", id)?;
        if self.styling().layers[layer].groups.iter().any(|g| g.id == id) {
            bail!("layer {:?} already has a group {id:?}", self.styling().layers[layer].id);
        }
        self.style(|s| {
            s.layers[layer].groups.push(Group {
                id: id.to_owned(),
                color,
                areas: Vec::new(),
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
        self.style(|s| std::mem::replace(&mut s.layers[layer].groups[group].id, id.to_owned()) != id);
        Ok(())
    }

    pub fn remove_group(&mut self, layer: usize, group: usize) {
        self.style(|s| {
            s.layers[layer].groups.remove(group);
            true
        });
    }

    //a group's color; a drag through many colors is one undo step
    pub fn set_group_color(&mut self, layer: usize, group: usize, color: [f32; 4]) {
        let key = 1 << 62 | (layer as u64) << 32 | group as u64;
        self.editor
            .edit_merging(key, |_, s| std::mem::replace(&mut s.layers[layer].groups[group].color, color) != color);
    }

    //put an id in a group of a layer (leaving any other group of it), or in none
    pub fn assign(&mut self, layer: usize, id: &str, group: Option<usize>) {
        if self.styling().layers[layer].group_of(id) == group {
            return;
        }
        self.style(|s| {
            for g in &mut s.layers[layer].groups {
                g.areas.retain(|a| a != id);
            }
            if let Some(g) = group {
                s.layers[layer].groups[g].areas.push(id.to_owned());
            }
            true
        });
    }

    //an id's own color, which wins over its groups', or none; a drag through many colors is one undo step
    pub fn set_id_color(&mut self, id: &str, color: Option<[f32; 4]>) {
        let key = 2 << 62 | id.bytes().fold(0u64, |h, b| h.wrapping_mul(31).wrapping_add(b as u64)) >> 2;
        self.editor.edit_merging(key, |_, s| match color {
            Some(c) => s.area_colors.insert(id.to_owned(), c) != Some(c),
            None => s.area_colors.remove(id).is_some(),
        });
    }

    //a background from a PNG or JPEG file's bytes, covering the whole globe, under an id made from name (the file's stem) that no other background has. returns the id
    pub fn add_background(&mut self, image: Vec<u8>, name: &str) -> Result<String> {
        if image_format(&image).is_none() {
            bail!("a background must be a PNG or JPEG image");
        }
        let base = slugify(name).unwrap_or_else(|| "background".to_owned());
        let taken = |id: &str| self.styling().backgrounds.iter().any(|b| b.id == id);
        let id = (1..)
            .map(|n| if n == 1 { base.clone() } else { format!("{base}-{n}") })
            .find(|id| !taken(id))
            .expect("some suffix is free");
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
        let key = 3 << 62 | background as u64;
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
        d.add_layer("country").unwrap();
        d.add_group(0, "fra", [0.0, 0.0, 1.0, 1.0]).unwrap();
        d.add_group(0, "esp", [1.0, 0.0, 0.0, 1.0]).unwrap();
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
        assert_eq!(d.styling().layers[0].groups[0].areas, ["paris"], "and the id in its group");
        let piece = face_of(&d, "paris");
        d.set_id(piece, "corsica", false).unwrap();
        assert_eq!((d.pieces("paris"), d.pieces("corsica")), (1, 1), "otherwise the piece leaves alone");
        d.set_id(piece, "Spain", false).unwrap();
        assert_eq!(d.pieces("Spain"), 2, "an id other faces have joins them");
        d.set_id(face_of(&d, "Spain"), "paris", true).unwrap();
        assert_eq!(d.pieces("paris"), 3);
        assert_eq!(
            (
                d.styling().layers[0].groups[0].areas.as_slice(),
                d.styling().layers[0].groups[1].areas.len()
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
        assert!(d.styling().layers[0].groups[0].areas.is_empty());
        d.editor.undo();
        assert_eq!((d.styling(), d.pieces("France")), (&before, 2));
        for c in [0.1, 0.2, 0.3] {
            d.set_group_color(0, 0, [c, 0.0, 1.0, 1.0]);
        }
        d.editor.undo();
        assert_eq!(d.styling(), &before, "a dragged color is one step");
    }

    #[test]
    fn invalid_or_taken_ids_are_refused_and_change_nothing() {
        let mut d = doc();
        countries(&mut d);
        let state = d.editor.state_id();
        assert!(d.set_id(face_of(&d, "France"), "Île-de-France", false).is_err());
        assert!(d.add_layer("country").is_err());
        assert!(d.add_layer("two words").is_err());
        assert!(d.add_group(0, "fra", [0.0; 4]).is_err());
        assert!(d.rename_group(0, 1, "fra").is_err());
        assert_eq!(d.editor.state_id(), state);
    }

    #[test]
    fn a_saved_document_opens_as_it_was_in_both_encodings() {
        let mut d = doc();
        countries(&mut d);
        d.set_id_color("Spain", Some([0.5, 0.5, 0.5, 1.0]));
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
                file.area_style(Some("country")).0.iter().filter(|c| **c == [0.0, 0.0, 1.0, 1.0]).count(),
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
        assert_eq!(d.styling().layers[0].groups[0].areas, ["France"]);
        assert!(d.styling().layers[0].groups[1].areas.is_empty());
        assert_eq!(d.pieces("Portugal"), 1);
        d.editor.undo();
        assert_eq!((d.pieces("Spain"), d.styling().layers[0].groups[1].areas.len()), (1, 1), "one undo step");
    }
}
