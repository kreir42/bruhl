use crate::{
    doc::{Document, Styling},
    import::{ImportOptions, Imported, import},
};
use anyhow::Context;
use bruhl::{
    __private::geo::unit_to_lat_lon,
    __private::{area_group, area_groups, area_style_of, layer_over},
    AreaId, AreaPattern, Background, BorderClass, Color, Encoding, ImageBytes, LineStyle, MAX_EPSILON, MIN_EPSILON, MapMode, MarkerStyle, Pattern,
    is_valid_id,
};
use bruhl_edit::{
    canvas::{self, Canvas, CanvasPoint},
    editor::{Editor, Tool},
    topo::graph::FaceId,
};
use bruhl_wgpu::{BackgroundFrame, DecodedImage};
use eframe::egui;
use std::{
    collections::HashMap,
    path::{Path, PathBuf},
    sync::Arc,
};

pub const TITLE: &str = "bruhl editor";
const EARTH_KM: f64 = 6371.0; //the Earth's mean radius: the import dialog shows the minimum feature size in km on it
const SELECT_TOOL: &str = "Select"; //the shared Label tool: here it picks the area whose id, groups and color the panel edits
const TOOLS: [(Tool, egui::Key); 5] = [canvas::TOOLS[0], canvas::TOOLS[1], canvas::TOOLS[2], canvas::TOOLS[3], canvas::PLACE_TOOL];
const PLACE_RADIUS_PX: f32 = 4.0;
const SELECTED_PLACE_RADIUS_PX: f32 = 6.5;
const BORDER_STYLE: LineStyle = LineStyle::solid(Color::rgb(0.85, 0.9, 0.96), 1.5); //between areas of different ids or groups
const PIECE_BORDER_STYLE: LineStyle = LineStyle::solid(Color::rgba(0.85, 0.9, 0.96, 0.3), 1.0); //within one id, or one group
const UNGROUPED_PATTERN: AreaPattern = AreaPattern::new(Pattern::Crosshatch, Color::rgba(0.9, 0.9, 0.9, 0.8)); //coloring by a nested layer, an area whose group below is in none of the layer's: grouped there, not here
const SELECTED_COLOR: Color = Color::rgba(1.0, 0.82, 0.25, 0.9);
const SELECTED_PIECE_COLOR: Color = Color::rgba(1.0, 0.82, 0.25, 0.5); //the other pieces of the selected area's id
const BRUHL_FILTER: (&str, &[&str]) = ("bruhl map (.bruhl)", &["bruhl"]);
const IMPORT_FILTER: (&str, &[&str]) = ("GeoJSON or TopoJSON", &["geojson", "topojson", "json"]);
const IMAGE_FILTER: (&str, &[&str]) = ("Images (PNG, JPEG)", &["png", "jpg", "jpeg"]);
const SHOWN_BACKGROUND: &str = "shown"; //the one slot in the canvas's background pool: the shown background, whichever it is

//a muted color fixed by an id's text, so its pieces match wherever they are and neighbors rarely do
fn id_color(id: &str, alpha: f32) -> Color {
    let hash = id
        .bytes()
        .fold(0xcbf2_9ce4_8422_2325_u64, |h, b| (h ^ b as u64).wrapping_mul(0x100_0000_01b3)); //FNV-1a
    let hue = (hash % 360) as f32 / 60.0;
    let (s, v) = (0.45, 0.72);
    let x = 1.0 - (hue % 2.0 - 1.0).abs();
    let (r, g, b) = match hue as u32 {
        0 => (1.0, x, 0.0),
        1 => (x, 1.0, 0.0),
        2 => (0.0, 1.0, x),
        3 => (0.0, x, 1.0),
        4 => (x, 0.0, 1.0),
        _ => (1.0, 0.0, x),
    };
    let channel = |c: f32| v * (1.0 - s + s * c);
    Color::rgba(channel(r), channel(g), channel(b), alpha)
}

//the id of a graph face
fn face_id(editor: &Editor<Styling>, face: FaceId) -> Option<&str> {
    let graph = &editor.graph;
    Some(graph.labels[graph.faces.get(face)?.label?].name.as_str())
}

//what the map is colored by
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ColorBy {
    Ids,          //each id its own color where it has one, else one fixed by its text, so pieces match; borders full between ids
    Layer(usize), //the layer's groups' colors alone (one fixed by its id for a group without), so editing them shows what each holds; borders between its groups
}

//each area's fill, border group and pattern. an area with nothing to show (no id, or in none of the colored-by layer's groups) is left transparent, so no color of the map's own is mistaken for it; coloring by a nested layer, an area whose group in the layer below is in none of this layer's is crosshatched over that. the selection is drawn over the rest
fn area_styles(editor: &Editor<Styling>, color_by: ColorBy) -> (Vec<Color>, Vec<u32>, Vec<Option<AreaPattern>>) {
    let map = editor.map();
    let ids: Vec<Option<&str>> = (0..map.area_count())
        .map(|a| face_id(editor, editor.area_face(AreaId(a as u32))))
        .collect();
    let styling = editor.data();
    let mut patterns = vec![None; ids.len()];
    let (mut colors, groups) = match color_by {
        ColorBy::Layer(l) if l < styling.layers.len() => {
            let (_, groups) = area_style_of(&ids, &styling.layers, Some(l), &Default::default());
            let color = |g: u32| match g.checked_sub(1).map(|g| &styling.layers[l].groups[g as usize]) {
                Some(group) => group.color.unwrap_or_else(|| id_color(&group.id, 0.8)), //a group without a color is told apart by its id, as an id is
                None => Color::TRANSPARENT,
            };
            if let Some(under) = layer_over(&styling.layers, l) {
                let grouped_under = area_groups(&styling.layers, under);
                for ((pattern, id), &g) in patterns.iter_mut().zip(&ids).zip(&groups) {
                    if g == 0 && id.is_some_and(|id| grouped_under.contains_key(id)) {
                        *pattern = Some(UNGROUPED_PATTERN);
                    }
                }
            }
            (groups.iter().map(|&g| color(g)).collect::<Vec<_>>(), groups)
        }
        _ => {
            let mut group_of: HashMap<&str, u32> = HashMap::new();
            ids.iter()
                .enumerate()
                .map(|(a, id)| match id {
                    Some(id) => {
                        let next = group_of.len() as u32;
                        let color = styling.area_colors.get(*id).copied().unwrap_or_else(|| id_color(id, 0.8));
                        (color, *group_of.entry(id).or_insert(next))
                    }
                    None => (Color::TRANSPARENT, u32::MAX - a as u32), //a group of its own: full borders all round
                })
                .unzip()
        }
    };
    if let Some(face) = editor.selected_face {
        let selected_id = face_id(editor, face);
        for (a, id) in ids.iter().enumerate() {
            if editor.area_face(AreaId(a as u32)) == face {
                colors[a] = SELECTED_COLOR;
            } else if id.is_some() && *id == selected_id {
                colors[a] = SELECTED_PIECE_COLOR;
            }
        }
    }
    (colors, groups, patterns)
}

//what waits on unsaved changes being confirmed away
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Pending {
    ImportFile, //pick a file and import it as a new map
    Open,
    Exit,
}

//the File menu's entries that have a shortcut
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Command {
    Import,
    Open,
    Save,
    SaveAs,
}

impl Command {
    fn label(self) -> &'static str {
        match self {
            Command::Import => "Import GeoJSON/TopoJSON…",
            Command::Open => "Open…",
            Command::Save => "Save",
            Command::SaveAs => "Save as…",
        }
    }

    fn shortcut(self) -> egui::KeyboardShortcut {
        use egui::{Key, Modifiers};
        let (modifiers, key) = match self {
            Command::Import => (Modifiers::COMMAND, Key::I),
            Command::Open => (Modifiers::COMMAND, Key::O),
            Command::Save => (Modifiers::COMMAND, Key::S),
            Command::SaveAs => (Modifiers::COMMAND | Modifiers::SHIFT, Key::S),
        };
        egui::KeyboardShortcut::new(modifiers, key)
    }
}

//what is being renamed in place: the colored-by layer, one of its groups, a place kind, or a background
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Renaming {
    Layer,
    Group(usize),
    PlaceKind(usize),
    Background(usize),
}

//an id typed into a text field that is open while rename is Some: Some(Some(text)) when Enter committed it, Some(None) when it lost focus otherwise
fn rename_field(ui: &mut egui::Ui, text: &mut String) -> Option<Option<String>> {
    let response = ui.add(egui::TextEdit::singleline(text).desired_width(120.0));
    if response.lost_focus() {
        let enter = ui.input(|i| i.key_pressed(egui::Key::Enter));
        return Some(enter.then(|| std::mem::take(text)));
    }
    response.request_focus();
    None
}

//give a text field the keyboard, with its whole text selected so typing replaces it
fn take_focus(ui: &egui::Ui, response: &egui::Response, text: &str) {
    response.request_focus();
    let all = egui::text::CCursorRange::two(egui::text::CCursor::new(0), egui::text::CCursor::new(text.chars().count()));
    if let Some(mut state) = egui::TextEdit::load_state(ui.ctx(), response.id) {
        state.cursor.set_char_range(Some(all));
        state.store(ui.ctx(), response.id);
    }
}

enum Modal {
    Import,                     //the import options, before picking the file
    Report { summary: String }, //what an import made; its notes are listed under it
    Error(String),              //something failed
    Discard(Pending),           //unsaved changes: go on anyway?
}

pub struct EditorApp {
    doc: Document,
    canvas: Canvas,
    color_by: ColorBy,
    styled: Option<(u64, u64, Option<FaceId>, ColorBy, u32)>, //the (map id, document state, selection, coloring, fill opacity's bits) the mode's colors and groups were last pushed for
    fill_opacity: f32,                                        //scales every area fill's alpha, so a background shows through to trace over
    hovered: Option<FaceId>,
    id_text: String,               //the selected face's id being edited
    id_for: Option<FaceId>,        //the face id_text was loaded from, so a new selection reloads it
    focus_id: bool,                //give the id field the keyboard next frame, after a double-click on an area without an id
    whole: bool,                   //apply an id edit to every piece of the selected face's id
    new_layer: String,             //the new layer's id being typed
    new_layer_over: Option<usize>, //the layer the new layer is to be over, if any
    new_group: String,             //the new group's id being typed
    new_kind: String,              //the new place kind's id being typed
    active_kind: Option<usize>,    //the place kind a Place-tool click on empty ground adds
    selected_place: Option<usize>, //the place the panel edits, by index into the places
    place_text: String,            //the selected place's id being edited
    place_for: Option<usize>,      //the place place_text was loaded from, so a new selection reloads it
    focus_place: bool,             //give the place id field the keyboard next frame, after adding a place
    show_places: bool,
    show_place_ids: bool,
    pointed: Option<(u64, u64, Option<usize>, bool, bool)>, //the (map id, document state, selected place, shown, ids shown) the canvas's points were last set for
    hovered_place: Option<usize>,
    rename: Option<(Renaming, String)>, //an id being renamed in place, and the text typed so far
    active_group: Option<usize>,        //in the colored-by layer: the group a click with "Assign on click" puts areas in
    assign_on_click: bool,
    import_options: ImportOptions,
    import_replace: bool,                                     //import into the open map's geometry, keeping its groups and colors
    shown_background: Option<ImageBytes>, //the image of the background the map shows, followed by identity through renames and undo; none shown when it is no background's
    decoded: Option<(ImageBytes, Option<Arc<DecodedImage>>)>, //the last image decoded for showing, or None where it failed; decoding a large one takes a while
    max_texture_side: u32,                                    //the device's: a larger image is refused
    modal: Option<Modal>,
    title: String, //the window title last sent
    exiting: bool, //Exit was confirmed: let the close through
}

impl EditorApp {
    //the editor, with the .bruhl file at path open if one is given
    pub fn new(cc: &eframe::CreationContext<'_>, path: Option<PathBuf>) -> Self {
        let wgpu = cc.wgpu_render_state.clone().expect("eframe was started without the wgpu backend");
        let max_texture_side = wgpu.device.limits().max_texture_dimension_2d;
        let mut canvas = Canvas::new(&wgpu);
        canvas.tint_selection = false; //area_styles draws it, with the id's other pieces
        canvas.with_mode(|_, mode| {
            mode.set_border_style(BorderClass::BetweenGroups, Some(BORDER_STYLE));
            mode.set_border_style(BorderClass::OneSided, Some(BORDER_STYLE));
            mode.set_border_style(BorderClass::WithinGroup, Some(PIECE_BORDER_STYLE));
        });
        let mut doc = Document::default();
        doc.editor.set_tool(Tool::Label);
        let mut app = Self {
            doc,
            canvas,
            color_by: ColorBy::Ids,
            styled: None,
            fill_opacity: 1.0,
            hovered: None,
            id_text: String::new(),
            id_for: None,
            focus_id: false,
            whole: true,
            new_layer: String::new(),
            new_layer_over: None,
            new_group: String::new(),
            new_kind: String::new(),
            active_kind: None,
            selected_place: None,
            place_text: String::new(),
            place_for: None,
            focus_place: false,
            show_places: true,
            show_place_ids: true,
            pointed: None,
            hovered_place: None,
            rename: None,
            active_group: None,
            assign_on_click: false,
            import_options: ImportOptions::default(),
            import_replace: false,
            shown_background: None,
            decoded: None,
            max_texture_side,
            modal: None,
            title: String::new(),
            exiting: false,
        };
        if let Some(path) = path {
            app.open_path(path);
        }
        app
    }

    fn show_error(&mut self, e: anyhow::Error) {
        let msg = format!("{e:#}");
        tracing::error!("{msg}");
        self.modal = Some(Modal::Error(msg));
    }

    //the colored-by layer, if it is one
    fn layer(&self) -> Option<usize> {
        match self.color_by {
            ColorBy::Layer(l) if l < self.doc.styling().layers.len() => Some(l),
            _ => None,
        }
    }

    //select a face (or none). center turns the view to it
    fn select(&mut self, face: Option<FaceId>, center: bool) {
        self.doc.editor.selected_face = face;
        if center && let Some(area) = face.and_then(|f| self.doc.editor.face_area(f)) {
            let (lat, lon) = self.doc.editor.map().area_anchor(area).pos.lat_lon();
            self.canvas.center_on(lat, lon);
        }
    }

    //the new document in place of the old, keeping the tool and the view, and showing its first background
    fn replace_doc(&mut self, mut doc: Document) {
        doc.editor.set_tool(self.doc.editor.tool);
        self.shown_background = doc.styling().backgrounds.first().map(|b| b.image.clone());
        self.doc = doc;
        self.color_by = ColorBy::Ids;
        self.active_group = None;
        self.id_for = None;
        self.active_kind = (!self.doc.styling().place_kinds.is_empty()).then_some(0);
        self.selected_place = None;
        self.place_for = None;
        self.new_layer_over = None;
    }

    //run an action, first asking about unsaved changes it would lose
    fn request(&mut self, ctx: &egui::Context, action: Pending) {
        if self.doc.dirty() {
            self.modal = Some(Modal::Discard(action));
        } else {
            self.run(ctx, action);
        }
    }

    fn run(&mut self, ctx: &egui::Context, action: Pending) {
        match action {
            Pending::ImportFile => self.import_file(),
            Pending::Open => self.open(),
            Pending::Exit => {
                self.exiting = true;
                ctx.send_viewport_cmd(egui::ViewportCommand::Close);
            }
        }
    }

    fn open(&mut self) {
        if let Some(path) = dialog(BRUHL_FILTER).pick_file() {
            self.open_path(path);
        }
    }

    fn open_path(&mut self, path: PathBuf) {
        let opened = std::fs::read(&path)
            .with_context(|| format!("reading {}", path.display()))
            .and_then(|data| Document::open(&data, path.clone()).with_context(|| format!("opening {}", path.display())));
        match opened {
            Ok(doc) => self.replace_doc(doc),
            Err(e) => self.show_error(e),
        }
    }

    //pick a file and import it, as a new map or into this one, then report what it made
    fn import_file(&mut self) {
        let Some(path) = dialog(IMPORT_FILTER).pick_file() else { return };
        let options = self.import_options.clone();
        let imported = std::fs::read(&path)
            .with_context(|| format!("reading {}", path.display()))
            .and_then(|data| import(&data, &options).with_context(|| format!("importing {}", path.display())));
        let gone = match imported.and_then(|imported| self.take_import(imported, &options.field)) {
            Ok(gone) => gone,
            Err(e) => return self.show_error(e),
        };
        let name = path
            .file_name()
            .map_or_else(|| path.display().to_string(), |n| n.to_string_lossy().into_owned());
        let (count, missing) = (self.doc.face_count(), self.doc.faces_without_id().len());
        let mut summary = format!("{count} areas from {name}: {} with an id, {missing} without", count - missing);
        if !gone.is_empty() {
            summary += &format!(
                "\n{} id(s) the groups or colors named aren't on the map any more, and left them: {}",
                gone.len(),
                gone.join(", ")
            );
        }
        self.modal = Some(Modal::Report { summary });
    }

    fn take_import(&mut self, imported: Imported, field: &str) -> anyhow::Result<Vec<String>> {
        if self.import_replace {
            let gone = self.doc.reimport(imported, field)?;
            self.select(None, false);
            return Ok(gone);
        }
        self.replace_doc(Document::from_import(imported, field)?);
        Ok(Vec::new())
    }

    //save to the document's file, or ask where with as_new or when it has none yet
    fn save(&mut self, as_new: bool) {
        let path = match &self.doc.path {
            Some(path) if !as_new => path.clone(),
            _ => {
                let Some(path) = dialog(BRUHL_FILTER)
                    .set_file_name("map.bruhl")
                    .set_can_create_directories(true)
                    .save_file()
                else {
                    return;
                };
                path
            }
        };
        match self.doc.to_bruhl().and_then(|bytes| write_replacing(&path, &bytes)) {
            Ok(()) => self.doc.mark_saved(path),
            Err(e) => self.show_error(e),
        }
    }

    fn command(&mut self, ctx: &egui::Context, command: Command) {
        match command {
            Command::Import => {
                self.import_replace = self.doc.face_count() > 1;
                self.modal = Some(Modal::Import);
            }
            Command::Open => self.request(ctx, Pending::Open),
            Command::Save => self.save(false),
            Command::SaveAs => self.save(true),
        }
    }

    fn handle_shortcuts(&mut self, ctx: &egui::Context) {
        //Save as first: Ctrl+S would also consume Ctrl+Shift+S
        for command in [Command::SaveAs, Command::Save, Command::Open, Command::Import] {
            if ctx.input_mut(|i| i.consume_shortcut(&command.shortcut())) {
                self.command(ctx, command);
            }
        }
        canvas::handle_shortcuts(ctx, &mut self.doc.editor, &TOOLS);
        //Delete removes the selected place, with the Place tool
        let delete = !ctx.egui_wants_keyboard_input() && ctx.input(|i| i.key_pressed(egui::Key::Delete) || i.key_pressed(egui::Key::Backspace));
        if delete
            && self.doc.editor.tool == Tool::Place
            && let Some(p) = self.selected_place()
        {
            self.doc.remove_place(p);
            self.selected_place = None;
        }
    }

    //the selected place, if it is still one
    fn selected_place(&self) -> Option<usize> {
        self.selected_place.filter(|&p| p < self.doc.styling().places.len())
    }

    //the active place kind, if it is still one
    fn active_kind(&self) -> Option<usize> {
        self.active_kind.filter(|&k| k < self.doc.styling().place_kinds.len())
    }

    fn show_menu(&mut self, ui: &mut egui::Ui) {
        let ctx = ui.ctx().clone();
        egui::Panel::top("menu").resizable(false).show_inside(ui, |ui| {
            ui.horizontal(|ui| {
                ui.menu_button("File", |ui| {
                    for command in [Command::Import, Command::Open, Command::Save, Command::SaveAs] {
                        let shortcut = ctx.format_shortcut(&command.shortcut());
                        if ui.add(egui::Button::new(command.label()).shortcut_text(shortcut)).clicked() {
                            self.command(&ctx, command);
                            ui.close();
                        }
                    }
                    let mut text = self.doc.encoding == Encoding::Text;
                    if ui
                        .checkbox(&mut text, "Save as text")
                        .on_hover_text("Readable RON that diffs well in git; binary is smaller and loads faster. Games read both")
                        .changed()
                    {
                        self.doc.encoding = if text { Encoding::Text } else { Encoding::Binary };
                    }
                    ui.separator();
                    if ui.button("Exit").clicked() {
                        self.request(&ctx, Pending::Exit);
                        ui.close();
                    }
                });
                ui.separator();
                canvas::undo_buttons(ui, &mut self.doc.editor);
                ui.separator();
                canvas::tool_buttons(ui, &mut self.doc.editor, &TOOLS, SELECT_TOOL);
            });
        });
    }

    fn show_status_bar(&mut self, ui: &mut egui::Ui) {
        egui::Panel::bottom("status_bar").resizable(false).show_inside(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label(TITLE);
                ui.separator();
                ui.checkbox(&mut self.canvas.show_graticule, "Graticule");
                ui.separator();
                ui.monospace(canvas::cursor_readout(self.canvas.last_hit()));
                if let Some(face) = self.hovered {
                    ui.separator();
                    match self.doc.face_id(face) {
                        Some(id) => ui.label(id),
                        None => ui.colored_label(ui.visuals().error_fg_color, "no id"),
                    };
                }
                if let Some(place) = self.hovered_place.and_then(|p| self.doc.styling().places.get(p)) {
                    ui.separator();
                    ui.label(format!("{} ({})", place.id, place.kind));
                }
                if self.doc.editor.tool == Tool::Add && self.doc.editor.add_previous().is_some() {
                    ui.separator();
                    ui.label("chaining: click to extend, Esc to end");
                }
                if self.doc.editor.tool == Tool::Place {
                    ui.separator();
                    ui.weak("click to add a place or pick one, drag one to move it, Delete to remove the picked one");
                }
            });
        });
    }

    fn show_right_panel(&mut self, ui: &mut egui::Ui) {
        egui::Panel::right("right_panel").resizable(false).show_inside(ui, |ui| {
            egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
                canvas::projection_panel(ui, &mut self.canvas.viewport);
                ui.add_space(12.0);
                self.ids_panel(ui);
                ui.add_space(12.0);
                self.selection_panel(ui);
                ui.add_space(12.0);
                self.layers_panel(ui);
                ui.add_space(12.0);
                self.places_panel(ui);
                ui.add_space(12.0);
                self.backgrounds_panel(ui);
                if !self.doc.notes.is_empty() {
                    ui.add_space(12.0);
                    egui::CollapsingHeader::new(format!("Import notes ({})", self.doc.notes.len())).show(ui, |ui| {
                        for note in &self.doc.notes {
                            ui.label(note);
                        }
                    });
                }
            });
        });
    }

    //how many areas lack an id, and a list of them to jump to
    fn ids_panel(&mut self, ui: &mut egui::Ui) {
        ui.heading("Ids");
        ui.separator();
        let count = self.doc.face_count();
        let missing = self.doc.faces_without_id();
        ui.label(format!("{count} areas, {} with an id", count - missing.len()));
        if missing.is_empty() {
            return;
        }
        ui.colored_label(ui.visuals().error_fg_color, format!("{} without an id", missing.len()));
        let field = self.doc.source_field.clone().unwrap_or_default();
        egui::ScrollArea::vertical().id_salt("missing").max_height(160.0).show(ui, |ui| {
            for (i, face) in missing.into_iter().enumerate() {
                let text = match self.doc.sources.get(&face) {
                    Some(value) => format!("{field} {value:?}"),
                    None => format!("area {}", i + 1),
                };
                if ui.selectable_label(self.doc.editor.selected_face == Some(face), text).clicked() {
                    self.select(Some(face), true);
                }
            }
        });
    }

    //the selected area's id, groups and own color, editable
    fn selection_panel(&mut self, ui: &mut egui::Ui) {
        ui.heading("Selected area");
        ui.separator();
        let Some(face) = self.doc.editor.selected_face else {
            ui.weak(format!("Click an area with the {SELECT_TOOL} tool"));
            return;
        };
        if self.id_for != Some(face) {
            self.id_text = self.doc.face_id(face).unwrap_or_default().to_owned();
            self.id_for = Some(face);
            self.whole = true;
        }
        if let (Some(field), Some(value)) = (&self.doc.source_field, self.doc.sources.get(&face)) {
            ui.label(format!("Imported {field}: {value}"));
        }
        let current = self.doc.face_id(face).map(str::to_owned);
        let typed = self.id_text.trim().to_owned();
        let valid = typed.is_empty() || is_valid_id(&typed);
        let changed = current.as_deref() != (!typed.is_empty()).then_some(typed.as_str());
        let mut apply = false;
        ui.horizontal(|ui| {
            ui.label("Id");
            let response = ui.text_edit_singleline(&mut self.id_text);
            if std::mem::take(&mut self.focus_id) {
                take_focus(ui, &response, &self.id_text);
                response.scroll_to_me(None);
            }
            apply = valid && changed && response.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));
        });
        if !valid {
            ui.colored_label(ui.visuals().error_fg_color, "Ids use only ASCII letters, digits, _ and -");
        } else if !typed.is_empty() && changed && self.doc.pieces(&typed) > 0 {
            ui.weak(format!("Joins {typed} ({} pieces)", self.doc.pieces(&typed)));
        }
        if let Some(current) = &current {
            let pieces = self.doc.pieces(current);
            if pieces > 1 {
                ui.checkbox(&mut self.whole, format!("All {pieces} pieces of {current}"))
                    .on_hover_text("Off: only the selected piece changes id");
            }
        }
        ui.horizontal(|ui| {
            apply |= ui.add_enabled(valid && changed, egui::Button::new("Apply")).clicked();
            if ui.add_enabled(current.is_some(), egui::Button::new("Clear")).clicked() {
                self.id_text.clear();
                apply = true;
            }
        });
        if apply {
            if let Err(e) = self.doc.set_id(face, &self.id_text, self.whole) {
                self.show_error(e);
            }
            self.id_text = self.doc.face_id(face).unwrap_or_default().to_owned();
        }
        //what its id is grouped as, layer by layer, and its own color. an area without an id can join an area layer's group, which names it for the group
        let id = self.doc.face_id(face).map(str::to_owned);
        ui.add_space(6.0);
        egui::Grid::new("membership").num_columns(2).show(ui, |ui| {
            for l in 0..self.doc.styling().layers.len() {
                //a nested layer groups the area's group in the layer it is over, so choosing here regroups that whole group
                let member = id.as_deref().and_then(|id| self.doc.member_for_area(l, id));
                let layers = &self.doc.styling().layers;
                let layer = &layers[l];
                let before = id.as_deref().and_then(|id| area_group(layers, l, id));
                let mut group = before;
                let name = |g: Option<usize>| g.map_or("(none)".to_owned(), |g| layer.groups[g].id.clone());
                match (&layer.over, &member) {
                    (Some(_), Some(member)) => ui.label(format!("{} (by {member})", layer.id)),
                    _ => ui.label(&layer.id),
                };
                ui.add_enabled_ui(member.is_some() || layer.over.is_none(), |ui| {
                    egui::ComboBox::from_id_salt(("member", l)).selected_text(name(group)).show_ui(ui, |ui| {
                        ui.selectable_value(&mut group, None, "(none)");
                        for (g, each) in layer.groups.iter().enumerate() {
                            ui.selectable_value(&mut group, Some(g), &each.id);
                        }
                    });
                })
                .response
                .on_disabled_hover_text(format!(
                    "Its groups hold {} groups: put the area in one first",
                    layer.over.as_deref().unwrap_or_default()
                ));
                if group != before {
                    if let Err(e) = self.doc.group_area(l, face, group) {
                        self.show_error(e);
                    }
                    self.id_for = None; //reload the id field, which a new id changes
                }
                ui.end_row();
            }
            let Some(id) = id else { return };
            ui.label("Own color");
            let own = self.doc.styling().area_colors.get(&id).copied();
            let hover = "A color for this id alone, over its groups' in a game. Coloring by Ids shows it";
            if let Some(color) = optional_color(ui, own, id_color(&id, 1.0), hover) {
                self.doc.set_id_color(&id, color);
            }
            ui.end_row();
        });
    }

    //the coloring, the layers, and the colored-by layer's groups
    fn layers_panel(&mut self, ui: &mut egui::Ui) {
        ui.heading("Layers");
        ui.separator();
        let name = |app: &Self, c: ColorBy| match c {
            ColorBy::Ids => "Ids".to_owned(),
            ColorBy::Layer(l) => app.doc.styling().layers.get(l).map_or_else(String::new, |l| l.id.clone()),
        };
        let mut color_by = self.color_by;
        ui.horizontal(|ui| {
            ui.label("Color by");
            egui::ComboBox::from_id_salt("color_by")
                .selected_text(name(self, color_by))
                .show_ui(ui, |ui| {
                    ui.selectable_value(&mut color_by, ColorBy::Ids, "Ids");
                    for l in 0..self.doc.styling().layers.len() {
                        ui.selectable_value(&mut color_by, ColorBy::Layer(l), name(self, ColorBy::Layer(l)));
                    }
                });
        });
        if color_by != self.color_by {
            self.color_by = color_by;
            self.active_group = None;
            self.rename = None;
        }
        ui.horizontal(|ui| {
            ui.add(
                egui::TextEdit::singleline(&mut self.new_layer)
                    .hint_text("new layer id")
                    .desired_width(120.0),
            );
            let layers = &self.doc.styling().layers;
            if self.new_layer_over.is_some_and(|l| l >= layers.len()) {
                self.new_layer_over = None;
            }
            let over_name = |l: Option<usize>| l.map_or("areas".to_owned(), |l| layers[l].id.clone());
            egui::ComboBox::from_id_salt("new_layer_over")
                .selected_text(format!("of {}", over_name(self.new_layer_over)))
                .show_ui(ui, |ui| {
                    ui.selectable_value(&mut self.new_layer_over, None, "of areas");
                    for (l, layer) in layers.iter().enumerate() {
                        ui.selectable_value(&mut self.new_layer_over, Some(l), format!("of {} groups", layer.id));
                    }
                })
                .response
                .on_hover_text("What the new layer's groups hold: area ids, or the groups of another layer (alliances of countries)");
            if ui
                .add_enabled(!self.new_layer.trim().is_empty(), egui::Button::new("Add layer"))
                .clicked()
            {
                match self.doc.add_layer(&self.new_layer, self.new_layer_over) {
                    Ok(()) => {
                        self.color_by = ColorBy::Layer(self.doc.styling().layers.len() - 1);
                        self.active_group = None;
                        self.new_layer.clear();
                        self.new_layer_over = None;
                    }
                    Err(e) => self.show_error(e),
                }
            }
        });
        let Some(l) = self.layer() else {
            ui.weak("Color by a layer to edit its groups");
            return;
        };
        let mut renamed = None;
        ui.horizontal(|ui| {
            match &mut self.rename {
                Some((Renaming::Layer, text)) => renamed = rename_field(ui, text).map(|t| (Renaming::Layer, t)),
                _ => {
                    if ui.button("Rename layer").clicked() {
                        self.rename = Some((Renaming::Layer, self.doc.styling().layers[l].id.clone()));
                    }
                }
            }
            if ui.button("Delete layer").clicked() {
                match self.doc.remove_layer(l) {
                    Ok(()) => {
                        self.color_by = ColorBy::Ids;
                        self.active_group = None;
                    }
                    Err(e) => self.show_error(e),
                }
            }
        });
        let Some(l) = self.layer() else { return };
        let under = layer_over(&self.doc.styling().layers, l).map(|u| self.doc.styling().layers[u].id.clone());
        if let Some(under) = &under {
            ui.weak(format!("Its groups hold {under} groups"));
        }
        ui.add_space(6.0);
        let groups = self.doc.styling().layers[l].groups.clone();
        let mut remove = None;
        egui::ScrollArea::vertical().id_salt("groups").max_height(220.0).show(ui, |ui| {
            egui::Grid::new("groups").num_columns(3).show(ui, |ui| {
                for (g, group) in groups.iter().enumerate() {
                    if let Some(color) = optional_color(ui, group.color, id_color(&group.id, 1.0), "A color for the group's areas") {
                        self.doc.set_group_color(l, g, color);
                    }
                    if let Some((Renaming::Group(r), text)) = &mut self.rename
                        && *r == g
                    {
                        renamed = rename_field(ui, text).map(|t| (Renaming::Group(g), t)).or(renamed.take());
                    } else {
                        let text = format!("{} ({})", group.id, group.members.len());
                        let response = ui
                            .selectable_label(self.active_group == Some(g), text)
                            .on_hover_text("The group Assign on click puts areas in. Double-click to rename");
                        if response.clicked() {
                            self.active_group = Some(g);
                        }
                        if response.double_clicked() {
                            self.rename = Some((Renaming::Group(g), group.id.clone()));
                        }
                    }
                    if ui.small_button("×").on_hover_text("Delete the group").clicked() {
                        remove = Some(g);
                    }
                    ui.end_row();
                }
            });
        });
        if let Some((target, text)) = renamed {
            self.apply_rename(target, text);
        }
        if let Some(g) = remove {
            self.doc.remove_group(l, g);
            self.active_group = None;
            self.rename = None;
        }
        ui.horizontal(|ui| {
            ui.add(
                egui::TextEdit::singleline(&mut self.new_group)
                    .hint_text("new group id")
                    .desired_width(120.0),
            );
            if ui
                .add_enabled(!self.new_group.trim().is_empty(), egui::Button::new("Add group"))
                .clicked()
            {
                let id = self.new_group.trim().to_owned();
                match self.doc.add_group(l, &id, None) {
                    Ok(()) => {
                        self.active_group = Some(self.doc.styling().layers[l].groups.len() - 1);
                        self.new_group.clear();
                    }
                    Err(e) => self.show_error(e),
                }
            }
        });
        let label = match self.active_group.and_then(|g| groups.get(g)) {
            Some(group) => format!("Assign on click to {}", group.id),
            None => "Assign on click (pick a group)".to_owned(),
        };
        let what = match &under {
            Some(under) => format!("the area's {under} group"),
            None => "the area's id".to_owned(),
        };
        ui.add_enabled_ui(self.active_group.is_some(), |ui| {
            ui.checkbox(&mut self.assign_on_click, label)
                .on_hover_text(format!("With the {SELECT_TOOL} tool, a click puts {what} in the group"));
        });
    }

    //the place kinds, the active one, and the selected place
    fn places_panel(&mut self, ui: &mut egui::Ui) {
        ui.heading("Places");
        ui.separator();
        ui.horizontal(|ui| {
            ui.checkbox(&mut self.show_places, "Show");
            ui.add_enabled(self.show_places, egui::Checkbox::new(&mut self.show_place_ids, "Ids"));
        });
        let kinds = self.doc.styling().place_kinds.clone();
        let (mut renamed, mut remove) = (None, None);
        egui::Grid::new("place_kinds").num_columns(3).show(ui, |ui| {
            for (k, kind) in kinds.iter().enumerate() {
                let mut color = kind.color;
                if rgba_button(ui, &mut color) {
                    self.doc.set_place_kind_color(k, color);
                }
                if let Some((Renaming::PlaceKind(r), text)) = &mut self.rename
                    && *r == k
                {
                    renamed = rename_field(ui, text).map(|t| (Renaming::PlaceKind(k), t));
                } else {
                    let count = self.doc.styling().places.iter().filter(|p| p.kind == kind.id).count();
                    let response = ui
                        .selectable_label(self.active_kind() == Some(k), format!("{} ({count})", kind.id))
                        .on_hover_text("The kind a Place-tool click adds. Double-click to rename");
                    if response.clicked() {
                        self.active_kind = Some(k);
                    }
                    if response.double_clicked() {
                        self.rename = Some((Renaming::PlaceKind(k), kind.id.clone()));
                    }
                }
                if ui.small_button("×").on_hover_text("Delete the kind and its places").clicked() {
                    remove = Some(k);
                }
                ui.end_row();
            }
        });
        if let Some((target, text)) = renamed {
            self.apply_rename(target, text);
        }
        if let Some(k) = remove {
            self.doc.remove_place_kind(k);
            self.active_kind = None;
            self.rename = None;
        }
        ui.horizontal(|ui| {
            ui.add(
                egui::TextEdit::singleline(&mut self.new_kind)
                    .hint_text("new kind id (city, silo...)")
                    .desired_width(160.0),
            );
            if ui.add_enabled(!self.new_kind.trim().is_empty(), egui::Button::new("Add kind")).clicked() {
                let id = self.new_kind.trim().to_owned();
                match self.doc.add_place_kind(&id, id_color(&id, 1.0)) {
                    Ok(()) => {
                        self.active_kind = Some(self.doc.styling().place_kinds.len() - 1);
                        self.new_kind.clear();
                    }
                    Err(e) => self.show_error(e),
                }
            }
        });
        //the active kind's places, to jump to
        if let Some(k) = self.active_kind() {
            let kind = &self.doc.styling().place_kinds[k].id;
            let of_kind: Vec<(usize, String)> = (self.doc.styling().places.iter().enumerate())
                .filter(|(_, p)| p.kind == *kind)
                .map(|(i, p)| (i, p.id.clone()))
                .collect();
            if !of_kind.is_empty() {
                egui::ScrollArea::vertical().id_salt("places").max_height(140.0).show(ui, |ui| {
                    for (p, id) in of_kind {
                        if ui.selectable_label(self.selected_place() == Some(p), id).clicked() {
                            self.select_place(Some(p), true);
                        }
                    }
                });
            }
        }
        ui.add_space(6.0);
        let Some(p) = self.selected_place() else {
            ui.weak(format!("Pick a place with the {} tool", Tool::Place.name()));
            return;
        };
        if self.place_for != Some(p) {
            self.place_text = self.doc.styling().places[p].id.clone();
            self.place_for = Some(p);
        }
        let place = self.doc.styling().places[p].clone();
        let typed = self.place_text.trim().to_owned();
        let valid = is_valid_id(&typed);
        let mut apply = false;
        ui.horizontal(|ui| {
            ui.label("Id");
            let response = ui.add(egui::TextEdit::singleline(&mut self.place_text).desired_width(160.0));
            if std::mem::take(&mut self.focus_place) {
                take_focus(ui, &response, &self.place_text);
            }
            apply = valid && typed != place.id && response.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));
            apply |= ui.add_enabled(valid && typed != place.id, egui::Button::new("Apply")).clicked();
        });
        if !valid {
            ui.colored_label(ui.visuals().error_fg_color, "Ids use only ASCII letters, digits, _ and -");
        }
        if apply {
            if let Err(e) = self.doc.rename_place(p, &typed) {
                self.show_error(e);
            }
            self.place_text = self.doc.styling().places[p].id.clone();
        }
        egui::Grid::new("place").num_columns(2).show(ui, |ui| {
            ui.label("Kind");
            let mut kind = kinds.iter().position(|k| k.id == place.kind);
            egui::ComboBox::from_id_salt("place_kind").selected_text(&place.kind).show_ui(ui, |ui| {
                for (k, each) in kinds.iter().enumerate() {
                    ui.selectable_value(&mut kind, Some(k), &each.id);
                }
            });
            if let Some(k) = kind
                && kinds[k].id != place.kind
            {
                self.doc.set_place_kind(p, k);
            }
            ui.end_row();
            let (mut lat, mut lon) = (place.lat.to_degrees(), place.lon.to_degrees());
            ui.label("Latitude °");
            let lat_changed = ui
                .add(egui::DragValue::new(&mut lat).range(-90.0..=90.0).speed(0.01).max_decimals(4))
                .changed();
            ui.end_row();
            ui.label("Longitude °");
            let lon_changed = ui
                .add(egui::DragValue::new(&mut lon).range(-180.0..=180.0).speed(0.01).max_decimals(4))
                .changed();
            ui.end_row();
            if lat_changed || lon_changed {
                self.doc.move_place(p, lat.to_radians(), lon.to_radians());
            }
        });
        ui.horizontal(|ui| {
            if ui.button("Go to").clicked() {
                self.canvas.center_on(place.lat, place.lon);
            }
            if ui.button("Delete").on_hover_text("Delete, with the Place tool").clicked() {
                self.doc.remove_place(p);
                self.selected_place = None;
            }
        });
    }

    //select a place (or none). center turns the view to it
    fn select_place(&mut self, place: Option<usize>, center: bool) {
        self.selected_place = place;
        if center && let Some(place) = place.and_then(|p| self.doc.styling().places.get(p)) {
            self.canvas.center_on(place.lat, place.lon);
        }
    }

    //the places as the canvas draws them, each tagged with its index, when they or how they show changed
    fn sync_points(&mut self) {
        let key = (
            self.doc.editor.map().id(),
            self.doc.editor.state_id(),
            self.selected_place(),
            self.show_places,
            self.show_place_ids,
        );
        if self.pointed == Some(key) {
            return;
        }
        self.pointed = Some(key);
        let styling = self.doc.styling();
        let color: HashMap<&str, Color> = styling.place_kinds.iter().map(|k| (k.id.as_str(), k.color)).collect();
        let selected = self.selected_place();
        let points = styling.places.iter().enumerate().filter(|_| self.show_places).map(|(p, place)| {
            let style = match selected == Some(p) {
                true => MarkerStyle::disk(SELECTED_COLOR, SELECTED_PLACE_RADIUS_PX),
                false => MarkerStyle::disk(color.get(place.kind.as_str()).copied().unwrap_or(Color::WHITE), PLACE_RADIUS_PX),
            };
            CanvasPoint {
                pos: place.pos().into(),
                style,
                label: (self.show_place_ids || selected == Some(p)).then(|| place.id.clone()),
                tag: p as u64,
            }
        });
        self.canvas.set_points(points.collect::<Vec<_>>());
    }

    //end an in-place rename: Some(text) renames, None leaves it as it was
    fn apply_rename(&mut self, target: Renaming, text: Option<String>) {
        self.rename = None;
        let Some(text) = text else { return };
        let result = match (target, self.layer()) {
            (Renaming::Layer, Some(l)) => self.doc.rename_layer(l, &text),
            (Renaming::Group(g), Some(l)) => self.doc.rename_group(l, g, &text),
            (Renaming::PlaceKind(k), _) => self.doc.rename_place_kind(k, &text),
            (Renaming::Background(b), _) => self.doc.rename_background(b, &text),
            (_, None) => Ok(()), //its layer went meanwhile
        };
        if let Err(e) = result {
            self.show_error(e);
        }
    }

    //the background the map shows, if it is still one of the document's
    fn shown_background(&self) -> Option<(usize, &Background)> {
        let shown = self.shown_background.as_ref()?;
        self.doc.styling().backgrounds.iter().enumerate().find(|(_, b)| b.image.same(shown))
    }

    //the backgrounds: which one the map shows, each renamed or deleted in place, and where the shown one lies
    fn backgrounds_panel(&mut self, ui: &mut egui::Ui) {
        ui.heading("Backgrounds");
        ui.separator();
        if ui
            .button("Add image…")
            .on_hover_text("A PNG or JPEG to trace areas over, saved in the map for a game to draw under it. Delete it before saving to keep it out")
            .clicked()
        {
            self.add_background();
        }
        let ids: Vec<String> = self.doc.styling().backgrounds.iter().map(|b| b.id.clone()).collect();
        if ids.is_empty() {
            return;
        }
        let shown = self.shown_background().map(|(b, _)| b);
        let (mut show, mut renamed, mut remove) = (None, None, None);
        egui::Grid::new("backgrounds").num_columns(2).show(ui, |ui| {
            if ui.radio(shown.is_none(), "(none)").clicked() {
                show = Some(None);
            }
            ui.end_row();
            for (b, id) in ids.iter().enumerate() {
                if let Some((Renaming::Background(r), text)) = &mut self.rename
                    && *r == b
                {
                    renamed = rename_field(ui, text).map(|t| (Renaming::Background(b), t));
                } else {
                    let response = ui
                        .radio(shown == Some(b), id)
                        .on_hover_text("Show it under the map. Double-click to rename");
                    if response.clicked() {
                        show = Some(Some(b));
                    }
                    if response.double_clicked() {
                        self.rename = Some((Renaming::Background(b), id.clone()));
                    }
                }
                if ui.small_button("×").on_hover_text("Delete the background").clicked() {
                    remove = Some(b);
                }
                ui.end_row();
            }
        });
        if let Some(show) = show {
            self.shown_background = show.map(|b| self.doc.styling().backgrounds[b].image.clone());
        }
        if let Some((target, text)) = renamed {
            self.apply_rename(target, text);
        }
        if let Some(b) = remove {
            self.doc.remove_background(b);
            self.rename = None;
            return;
        }
        let Some((b, background)) = self.shown_background() else { return };
        let mut placement = background.placement;
        ui.add(egui::Slider::new(&mut self.fill_opacity, 0.0..=1.0).text("Area fill opacity"))
            .on_hover_text("How much the areas' fills hide the background; the map's colors are unchanged");
        ui.add_space(6.0);
        if canvas::placement_panel(ui, &mut placement) {
            self.doc.set_background_placement(b, placement);
        }
    }

    //pick a PNG or JPEG and add it as a background, shown. refused unless it decodes within the GPU's texture limit
    fn add_background(&mut self) {
        let Some(path) = dialog(IMAGE_FILTER).pick_file() else { return };
        let decoded = std::fs::read(&path)
            .with_context(|| format!("reading {}", path.display()))
            .and_then(|data| {
                let image = DecodedImage::decode(&data, self.max_texture_side).with_context(|| format!("decoding {}", path.display()))?;
                Ok((data, image))
            });
        let stem = path.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
        let added = decoded.and_then(|(data, image)| Ok((self.doc.add_background(data, &stem)?, image)));
        match added {
            Ok((_, image)) => {
                let bytes = self.doc.styling().backgrounds.last().expect("just added").image.clone();
                self.decoded = Some((bytes.clone(), Some(Arc::new(image))));
                self.shown_background = Some(bytes);
            }
            Err(e) => self.show_error(e),
        }
    }

    //the shown background as the canvas draws it, decoded on first showing. one that fails to decode is reported once, and draws nothing
    fn background_frame(&mut self) -> Option<BackgroundFrame> {
        let (image, placement, id) = self.shown_background().map(|(_, b)| (b.image.clone(), b.placement, b.id.clone()))?;
        if !self.decoded.as_ref().is_some_and(|(bytes, _)| bytes.same(&image)) {
            let decoded = match DecodedImage::decode(&image, self.max_texture_side) {
                Ok(decoded) => Some(Arc::new(decoded)),
                Err(e) => {
                    self.show_error(anyhow::Error::new(e).context(format!("showing background {id:?}")));
                    None
                }
            };
            self.decoded = Some((image, decoded));
        }
        let image = self.decoded.as_ref()?.1.clone()?;
        Some(BackgroundFrame { image, placement })
    }

    fn show_modal(&mut self, ctx: &egui::Context) {
        let Some(modal) = &self.modal else { return };
        let mut close = false;
        let mut then: Option<Pending> = None; //run once the modal is closed, so it may open another
        let mut discarded = false; //the user agreed to lose unsaved changes for then
        let response = match modal {
            Modal::Import => egui::Modal::new(egui::Id::new("import")).show(ctx, |ui| {
                ui.set_width(360.0);
                ui.heading("Import");
                ui.add_space(8.0);
                ui.horizontal(|ui| {
                    ui.label("Id field");
                    ui.text_edit_singleline(&mut self.import_options.field);
                })
                .response
                .on_hover_text("The property each feature's id is read from; globe_tiler exports its labels as \"label\"");
                ui.checkbox(&mut self.import_options.slugify, "Slugify").on_hover_text(
                    "Turn values that aren't valid ids into ids (\"Île-de-France\" -> \"ile-de-france\") instead of leaving their areas without one",
                );
                ui.add_enabled_ui(!(self.import_replace && self.doc.face_count() > 1), |ui| {
                    ui.horizontal(|ui| {
                        ui.label("Minimum feature");
                        let mut km = self.import_options.epsilon * EARTH_KM;
                        let range = MIN_EPSILON * EARTH_KM..=MAX_EPSILON * EARTH_KM;
                        if ui.add(egui::DragValue::new(&mut km).range(range).speed(0.05).suffix(" km")).changed() {
                            self.import_options.epsilon = km / EARTH_KM;
                        }
                    })
                    .response
                    .on_hover_text("The new map's minimum feature size, which no two of its features may come closer than: the finer the file's detail, the smaller it must be. An import into this map keeps the map's own");
                });
                ui.add_enabled_ui(self.doc.face_count() > 1, |ui| {
                    ui.checkbox(&mut self.import_replace, "Into this map").on_hover_text(
                        "Replace this map's areas and ids with the file's, keeping the groups and colors of every id still there, as one undo step. Off: a new map",
                    );
                });
                ui.add_space(4.0);
                ui.weak("For an exact import, export TopoJSON from globe_tiler with \"Keep spherical winding\" and without densifying, precision limits or quantization.");
                ui.add_space(8.0);
                ui.horizontal(|ui| {
                    let can = !self.import_options.field.trim().is_empty();
                    if ui.add_enabled(can, egui::Button::new("Choose file…")).clicked() {
                        self.import_options.field = self.import_options.field.trim().to_owned();
                        close = true;
                        then = Some(Pending::ImportFile);
                    }
                    if ui.button("Cancel").clicked() {
                        close = true;
                    }
                });
            }),
            Modal::Report { summary } => {
                let summary = summary.clone();
                egui::Modal::new(egui::Id::new("report")).show(ctx, |ui| {
                    ui.set_width(460.0);
                    ui.heading("Imported");
                    ui.add_space(8.0);
                    ui.label(summary);
                    if !self.doc.notes.is_empty() {
                        ui.add_space(8.0);
                        egui::ScrollArea::vertical().max_height(300.0).show(ui, |ui| {
                            for note in &self.doc.notes {
                                ui.label(format!("• {note}"));
                            }
                        });
                    }
                    ui.add_space(8.0);
                    if ui.button("OK").clicked() {
                        close = true;
                    }
                })
            }
            Modal::Error(message) => {
                let message = message.clone();
                egui::Modal::new(egui::Id::new("error")).show(ctx, |ui| {
                    ui.set_width(420.0);
                    ui.label(message);
                    ui.add_space(8.0);
                    if ui.button("OK").clicked() {
                        close = true;
                    }
                })
            }
            &Modal::Discard(action) => egui::Modal::new(egui::Id::new("discard")).show(ctx, |ui| {
                ui.set_width(320.0);
                ui.label("The map has unsaved changes. Discard them?");
                ui.add_space(8.0);
                ui.horizontal(|ui| {
                    if ui.button("Discard").clicked() {
                        close = true;
                        discarded = true;
                        then = Some(action);
                    }
                    if ui.button("Cancel").clicked() {
                        close = true;
                    }
                });
            }),
        };
        if close || response.should_close() {
            self.modal = None;
        }
        match then {
            Some(Pending::ImportFile) if !discarded && !self.import_replace => self.request(ctx, Pending::ImportFile), //a new map over unsaved changes asks first
            Some(action) => self.run(ctx, action),
            None => {}
        }
    }

    //the map: the tools edit it, and the Select tool picks the area the panel edits, or puts it in the active group
    fn show_map(&mut self, ui: &mut egui::Ui) {
        self.sync_points();
        let background = self.background_frame();
        let (color_by, styled) = (self.color_by, &mut self.styled);
        let opacity = if background.is_some() { self.fill_opacity } else { 1.0 }; //nothing to show through otherwise
        let response = self.canvas.show(ui, &mut self.doc.editor, |core, mode: &mut MapMode, editor| {
            match background {
                Some(frame) => {
                    core.set_background(SHOWN_BACKGROUND, frame); //re-uploads only when the image changes
                    mode.set_background(Some(SHOWN_BACKGROUND));
                }
                None => {
                    core.remove_background(SHOWN_BACKGROUND);
                    mode.set_background(None);
                }
            }
            let key = (editor.map().id(), editor.state_id(), editor.selected_face, color_by, opacity.to_bits());
            if *styled != Some(key) {
                let (mut colors, groups, mut patterns) = area_styles(editor, color_by);
                for color in colors.iter_mut().chain(patterns.iter_mut().flatten().map(|p| &mut p.color)) {
                    *color = color.with_alpha(color.alpha() * opacity);
                }
                mode.set_area_colors(&colors); //all three write only what changed
                mode.set_area_groups(&groups);
                mode.set_area_patterns(&patterns);
                *styled = Some(key);
            }
        });
        self.hovered = response.hovered_area.map(|a| self.doc.editor.area_face(a));
        //a double-click on an area without an id opens its id for typing
        if response.double_clicked
            && let Some(face) = self.doc.editor.selected_face
        {
            self.focus_id = self.doc.face_id(face).is_none();
        }
        if response.selected
            && self.assign_on_click
            && let (Some(l), Some(g), Some(face)) = (self.layer(), self.active_group, self.doc.editor.selected_face)
        {
            if let Err(e) = self.doc.group_area(l, face, Some(g)) {
                self.show_error(e);
            }
            self.id_for = None; //reload the id field, which a new id changes
        }
        //the Place tool: pick a place, add one of the active kind, or move one
        self.hovered_place = response.hovered_point.map(|t| t as usize);
        if let Some(p) = response.clicked_point {
            self.select_place(Some(p as usize), false);
        }
        if let Some(pos) = response.clicked_empty {
            match self.active_kind() {
                Some(k) => {
                    let (lat, lon) = unit_to_lat_lon(pos);
                    let p = self.doc.add_place(k, lat, lon);
                    self.select_place(Some(p), false);
                    self.focus_place = true;
                }
                None => self.show_error(anyhow::anyhow!(
                    "Add a place kind first (city, silo...) and pick it: a place is of a kind"
                )),
            }
        }
        if let Some((p, pos)) = response.moved_point {
            let (lat, lon) = unit_to_lat_lon(pos);
            self.doc.move_place(p as usize, lat, lon);
            self.select_place(Some(p as usize), false);
        }
    }

    //the window title: the file's name, starred while it has unsaved changes
    fn update_title(&mut self, ctx: &egui::Context) {
        let name = self
            .doc
            .path
            .as_deref()
            .and_then(Path::file_name)
            .map_or("untitled".into(), |n| n.to_string_lossy());
        let title = format!("{TITLE} - {name}{}", if self.doc.dirty() { "*" } else { "" });
        if title != self.title {
            ctx.send_viewport_cmd(egui::ViewportCommand::Title(title.clone()));
            self.title = title;
        }
    }
}

impl eframe::App for EditorApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        //the window's close button asks first, as Exit does
        if ctx.input(|i| i.viewport().close_requested()) && self.doc.dirty() && !self.exiting {
            ctx.send_viewport_cmd(egui::ViewportCommand::CancelClose);
            self.modal = Some(Modal::Discard(Pending::Exit));
        }
        if self.modal.is_none() {
            self.handle_shortcuts(&ctx);
        }
        self.show_menu(ui);
        self.show_status_bar(ui);
        self.show_right_panel(ui);
        egui::CentralPanel::default().show_inside(ui, |ui| self.show_map(ui));
        self.show_modal(&ctx);
        self.update_title(&ctx);
    }
}

//an rgba color button; true when the color changed
//an optional color: a checkbox giving it (starting from fallback) or taking it away, then its picker while there is one. Some(the new color or none) when either changed it
fn optional_color(ui: &mut egui::Ui, color: Option<Color>, fallback: Color, hover: &str) -> Option<Option<Color>> {
    ui.horizontal(|ui| {
        let mut on = color.is_some();
        let mut changed = ui.checkbox(&mut on, "").on_hover_text(hover).changed().then(|| on.then_some(fallback));
        if let Some(mut c) = color
            && rgba_button(ui, &mut c)
        {
            changed = Some(Some(c));
        }
        changed
    })
    .inner
}

//egui's Rgba is linear and a Color sRGB, so the picker's swatch shows the color as the map draws it
fn rgba_button(ui: &mut egui::Ui, color: &mut Color) -> bool {
    use egui::ecolor::{gamma_from_linear, linear_from_gamma};
    let [r, g, b, a] = color.to_array();
    let mut rgba = egui::Rgba::from_rgba_unmultiplied(linear_from_gamma(r), linear_from_gamma(g), linear_from_gamma(b), a);
    let changed = egui::color_picker::color_edit_button_rgba(ui, &mut rgba, egui::color_picker::Alpha::OnlyBlend).changed();
    if changed {
        let [r, g, b, a] = rgba.to_rgba_unmultiplied().map(|c| c.clamp(0.0, 1.0));
        *color = Color::rgba(gamma_from_linear(r), gamma_from_linear(g), gamma_from_linear(b), a);
    }
    changed
}

//a native file dialog for one kind of file, opening in the directory the editor was started from
fn dialog((name, extensions): (&str, &[&str])) -> rfd::FileDialog {
    let dialog = rfd::FileDialog::new().add_filter(name, extensions).add_filter("All files", &["*"]);
    match std::env::current_dir() {
        Ok(dir) => dialog.set_directory(dir),
        Err(_) => dialog,
    }
}

//write to a sibling temp file and rename it over path, so a failed write leaves the previous file intact
fn write_replacing(path: &Path, data: &[u8]) -> anyhow::Result<()> {
    let mut tmp_name = path.file_name().with_context(|| format!("{} names no file", path.display()))?.to_owned();
    tmp_name.push(".tmp");
    let tmp: PathBuf = path.with_file_name(tmp_name);
    let written = std::fs::write(&tmp, data)
        .with_context(|| format!("writing {}", tmp.display()))
        .and_then(|()| std::fs::rename(&tmp, path).with_context(|| format!("replacing {}", path.display())));
    if written.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    written
}
