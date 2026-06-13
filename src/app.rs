use crate::{
    editor::{Editor, Tool},
    input::{DEFAULT_SNAP_RADIUS_PX, DEFAULT_SNAP_RADIUS_RAD, SnapTarget, SphereHit, ViewRef, cursor_to_surface, pixel_radius_to_rad, resolve_snap},
    io::{
        export::{GeoJsonExportOptions, export_geojson},
        project::{self, BackgroundConfig, BackgroundImage},
    },
    render::{
        ArcRenderResources, ArcRendererCallback, BackgroundRenderResources, BackgroundRendererCallback, Camera, Camera2D, DecodedImage,
        FacesRenderResources, FacesRendererCallback, GlobeRenderResources, GlobeRendererCallback, GraticuleRenderResources,
        GraticuleRendererCallback, MAX_DISTANCE, MIN_DISTANCE, PITCH_LIMIT, Projection, ProjectionParams, VertexRenderResources,
        VertexRendererCallback, View, arcs, faces, globe::default_light_dir, mercator_max_lat, vertices,
    },
    sphere::primitives::unit_to_lat_lon,
    ui,
    ui::MenuAction,
};
use eframe::{egui, egui_wgpu};
use std::sync::Arc;

//create a FileDialog pre-pointed at the directory the app was launched from
fn file_dialog() -> rfd::FileDialog {
    let dialog = rfd::FileDialog::new();
    match std::env::current_dir() {
        Ok(dir) => dialog.set_directory(dir),
        Err(_) => dialog,
    }
}

const ZOOM_SENSITIVITY: f64 = 0.0015;
const GRATICULE_COLOR: [f32; 4] = [0.75, 0.88, 1.0, 0.35];
const FACE_HIGHLIGHT_COLOR: [f32; 4] = [1.0, 0.9, 0.45, 0.28]; //translucent tint over the picked face

//what the in-progress left-drag is doing, decided once at drag start
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
enum DragKind {
    #[default]
    None,
    Orbit,      //rotate the camera
    MoveVertex, //drag the vertex grabbed at drag start
    Cancelled,  //a Move drag cancelled by Esc: neither moves nor orbits until release
}

//the Label tool's edit dialog: open while Some
struct LabelDialog {
    text: String,
    just_opened: bool, //requests text focus on its first frame only
}

//a loaded background reference image: the saved form (bytes + wrap config) plus the decoded pixels handed to the GPU pass
struct BackgroundState {
    source: BackgroundImage, //bytes + config, what gets written to the savefile
    rgba: Arc<DecodedImage>, //decoded once, re-uploaded only when bg_generation changes
}

pub struct GlobeTilerApp {
    editor: Editor,
    camera: Camera,
    camera_2d: Camera2D,
    view: View,         //which view the viewport uses
    view_changed: bool, //the chooser switched this frame: force a static-buffer rebuild
    last_hit: Option<SphereHit>,
    show_graticule: bool,
    drag: DragKind,
    label_dialog: Option<LabelDialog>,
    export_dialog: Option<ui::ExportDialog>, //the File>Export options dialog
    confirm_load: bool,                      //File>Load: "discard current map?"
    background: Option<BackgroundState>,
    show_background: bool,        //when false (or no image), only the plain shaded globe is drawn
    max_texture_size: u32,        //device's max 2D texture dimension; images larger than this are rejected
    error_dialog: Option<String>, //a message shown in an error modal
    //numbers of valid vertices currently uploaded to each static buffer
    arc_static_count: u32,
    vertex_static_count: u32,
    last_built_params: ProjectionParams, //projection params the static buffers were last baked with; a change forces a rebuild
}

//decode an embedded image file into RGBA8 for upload. reads the header first and rejects anything larger than max_texture_size on either axis
fn decode_background(data: &[u8], max_texture_size: u32) -> anyhow::Result<DecodedImage> {
    let (w, h) = image::ImageReader::new(std::io::Cursor::new(data))
        .with_guessed_format()?
        .into_dimensions()?; //header only: no pixel allocation yet
    if w > max_texture_size || h > max_texture_size {
        anyhow::bail!(
            "Image is too large: {w}×{h} px. The maximum supported size is {max_texture_size}×{max_texture_size} px (your GPU's texture limit). Please downscale the image and try again."
        );
    }
    let mut reader = image::ImageReader::new(std::io::Cursor::new(data)).with_guessed_format()?;
    reader.no_limits(); //dimensions are bounded above, so the decode allocation is bounded
    let img = reader.decode()?.to_rgba8();
    let (width, height) = img.dimensions();
    Ok(DecodedImage {
        width,
        height,
        rgba: img.into_raw(),
    })
}

impl GlobeTilerApp {
    pub fn new(cc: &eframe::CreationContext<'_>) -> Self {
        let wgpu = cc.wgpu_render_state.as_ref().expect("eframe was started without the wgpu backend");
        let mut renderer = wgpu.renderer.write();
        renderer
            .callback_resources
            .insert(Arc::new(GlobeRenderResources::new(&wgpu.device, wgpu.target_format)));
        renderer
            .callback_resources
            .insert(Arc::new(FacesRenderResources::new(&wgpu.device, wgpu.target_format)));
        renderer
            .callback_resources
            .insert(Arc::new(GraticuleRenderResources::new(&wgpu.device, wgpu.target_format)));
        renderer
            .callback_resources
            .insert(Arc::new(ArcRenderResources::new(&wgpu.device, wgpu.target_format)));
        renderer
            .callback_resources
            .insert(Arc::new(VertexRenderResources::new(&wgpu.device, wgpu.target_format)));
        renderer
            .callback_resources
            .insert(Arc::new(BackgroundRenderResources::new(&wgpu.device, wgpu.target_format)));
        let max_texture_size = wgpu.device.limits().max_texture_dimension_2d;
        drop(renderer);
        Self {
            editor: Editor::new(),
            camera: Camera::default(),
            camera_2d: Camera2D::default(),
            view: View::default(),
            view_changed: false,
            last_hit: None,
            show_graticule: true,
            drag: DragKind::None,
            label_dialog: None,
            export_dialog: None,
            confirm_load: false,
            background: None,
            show_background: true,
            max_texture_size,
            error_dialog: None,
            arc_static_count: 0,
            vertex_static_count: 0,
            last_built_params: ProjectionParams::default(),
        }
    }

    //decode picked/loaded image bytes into a BackgroundState and make it the current background, bumping the upload generation
    fn set_background(&mut self, source: BackgroundImage) {
        match decode_background(&source.data, self.max_texture_size) {
            Ok(rgba) => {
                self.background = Some(BackgroundState {
                    source,
                    rgba: Arc::new(rgba),
                });
                self.show_background = true;
            }
            Err(e) => {
                let msg = format!("{e:#}");
                tracing::error!("failed to load background image: {msg}");
                self.error_dialog = Some(msg);
            }
        }
    }

    //resolve the cursor's snap target for this frame, per tool and gesture phase
    fn frame_snap(&self, tool: Tool, ctrl: bool, snap_radius: f64) -> Option<SnapTarget> {
        let hit = self.last_hit?;
        match (tool, self.drag) {
            (Tool::Move, DragKind::MoveVertex) => Some(self.editor.move_destination_snap(hit.point, ctrl, snap_radius)), //dragging a vertex: snap the destination (vertex > edge), excluding the vertex's own geometry; Ctrl disables
            (Tool::Move, _) => self.editor.move_hover_candidate(hit.point, snap_radius).map(SnapTarget::Vertex), //hovering in Move mode: only vertices are draggable, so highlight the nearest vertex (if any)
            _ if (tool == Tool::Add && ctrl) || tool == Tool::Label => Some(SnapTarget::Empty(hit.point)), //Add suppresses snapping while Ctrl is held; Label always picks the raw point
            _ => Some(resolve_snap(&self.editor.graph, &self.editor.edge_index, hit.point, snap_radius)),
        }
    }

    //the Label tool's centered edit dialog: type a label, Enter/OK confirms, Esc/backdrop/Cancel dismisses
    fn show_label_dialog(&mut self, ctx: &egui::Context) {
        let Some(mut dialog) = self.label_dialog.take() else { return };
        let mut confirmed = false;
        let mut cancelled = false;
        let modal = egui::Modal::new(egui::Id::new("label_dialog")).show(ctx, |ui| {
            ui.set_width(260.0);
            ui.label("Face label");
            let resp = ui.text_edit_singleline(&mut dialog.text);
            if dialog.just_opened {
                resp.request_focus();
            }
            if resp.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)) {
                confirmed = true;
            }
            ui.add_space(8.0);
            ui.horizontal(|ui| {
                if ui.button("OK").clicked() {
                    confirmed = true;
                }
                if ui.button("Cancel").clicked() {
                    cancelled = true;
                }
            });
        });
        if confirmed {
            self.editor.set_selected_face_label(dialog.text.trim());
        } else if !cancelled && !modal.should_close() {
            dialog.just_opened = false;
            self.label_dialog = Some(dialog); //still open: keep editing
        }
    }

    fn show_export_dialog(&mut self, ctx: &egui::Context) {
        let Some(mut dialog) = self.export_dialog.take() else { return };
        match ui::show_export_dialog(ctx, &mut dialog) {
            ui::ExportDialogAction::None => self.export_dialog = Some(dialog), //still open: keep editing
            ui::ExportDialogAction::Cancel => {}
            ui::ExportDialogAction::Export => {
                if let Some(path) = file_dialog()
                    .add_filter("GeoJSON (.geojson)", &["geojson", "json"])
                    .add_filter("All files", &["*"])
                    .set_file_name("map.geojson")
                    .set_can_create_directories(true)
                    .save_file()
                {
                    let opts = GeoJsonExportOptions {
                        densify_max_dev_rad: dialog.densify.then(|| dialog.max_dev_deg.to_radians()),
                        label_property: dialog.label_property.trim().to_string(),
                        coordinate_precision: dialog.limit_precision.then_some(dialog.precision_digits),
                    };
                    if let Err(e) = export_geojson(&path, &self.editor.graph, &opts) {
                        let msg = format!("{e:#}");
                        tracing::error!("failed to export GeoJSON: {msg}");
                        self.error_dialog = Some(msg);
                    }
                } else {
                    self.export_dialog = Some(dialog); //save dialog cancelled: back to the options
                }
            }
        }
    }

    fn handle_menu_action(&mut self, ctx: &egui::Context, action: MenuAction) {
        match action {
            MenuAction::Save => {
                let background = self.background.as_ref().map(|b| &b.source);
                if let Some(path) = file_dialog()
                    .add_filter("Globe Tiler (.ron)", &["ron"])
                    .add_filter("All files", &["*"])
                    .set_can_create_directories(true)
                    .save_file()
                    && let Err(e) = project::save(&path, &self.editor.graph, background)
                {
                    tracing::error!("failed to save project: {e:#}");
                }
            }
            MenuAction::Export => self.export_dialog = Some(ui::ExportDialog::default()),
            MenuAction::Load => self.confirm_load = true,
            MenuAction::SetBackground => {
                if let Some(path) = file_dialog()
                    .add_filter("Images (PNG, JPEG)", &["png", "jpg", "jpeg"])
                    .add_filter("All files", &["*"])
                    .set_can_create_directories(false)
                    .pick_file()
                {
                    match std::fs::read(&path) {
                        Ok(data) => self.set_background(BackgroundImage {
                            data,
                            config: BackgroundConfig::default(),
                        }),
                        Err(e) => tracing::error!("failed to read image {}: {e:#}", path.display()),
                    }
                }
            }
            MenuAction::Exit => ctx.send_viewport_cmd(egui::ViewportCommand::Close),
        }
    }

    //File>Load guard: confirm before discarding the current map, then pick and load a file
    fn show_load_confirm(&mut self, ctx: &egui::Context) {
        if !self.confirm_load {
            return;
        }
        let mut load = false;
        let modal = egui::Modal::new(egui::Id::new("load_confirm")).show(ctx, |ui| {
            ui.set_width(300.0);
            ui.label("Discard the current map and load a file?");
            ui.add_space(8.0);
            ui.horizontal(|ui| {
                if ui.button("Load").clicked() {
                    load = true;
                }
                if ui.button("Cancel").clicked() {
                    self.confirm_load = false;
                }
            });
        });
        if modal.should_close() {
            self.confirm_load = false;
        }
        if load {
            self.confirm_load = false;
            if let Some(path) = file_dialog()
                .add_filter("Globe Tiler (.ron)", &["ron"])
                .add_filter("All files", &["*"])
                .set_can_create_directories(false)
                .pick_file()
            {
                match project::load(&path) {
                    Ok(pf) => {
                        self.editor = Editor::from_project(pf.graph);
                        match pf.background {
                            Some(bg) => self.set_background(bg),
                            None => self.background = None,
                        }
                    }
                    Err(e) => tracing::error!("failed to load project: {e:#}"),
                }
            }
        }
    }

    //after the view changes, carry the screen-center sphere point and zoom from the outgoing camera to the incoming one so the two views frame the same part of the map
    fn sync_view_switch(&mut self, old_view: View) {
        if old_view == self.view {
            return;
        }
        let (lat, lon, span) = match old_view {
            View::Globe => {
                let (lat, lon) = self.camera.center_lat_lon();
                (lat, lon, self.camera.angular_span())
            }
            View::Flat(_) => {
                let (lat, lon) = self.camera_2d.center_lat_lon();
                (lat, lon, self.camera_2d.angular_span())
            }
        };
        match self.view {
            View::Globe => self.camera.set_anchor(lat, lon, span),
            View::Flat(new_proj) => {
                self.camera_2d.projection = new_proj;
                self.camera_2d.set_anchor(lat, lon, span);
                //range-fixing happens via Camera2D::clamp at the top of the next viewport frame
            }
        }
    }

    //right-side panel. the Background section shows an "Add image…" button until an image is loaded, then its config controls.
    //scrolls vertically with a scrollbar when its content is taller than the window.
    //returns true when the user asked to add a background image this frame.
    fn show_right_panel(&mut self, ui: &mut egui::Ui) -> bool {
        let mut add_background = false;
        let mut remove = false;
        egui::Panel::right("right_panel").resizable(false).show_inside(ui, |ui| {
            egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
                ui.heading("Projection");
                ui.separator();
                let old_view = self.view;
                let view_response = egui::ComboBox::from_id_salt("view_projection")
                    .selected_text(match self.view {
                        View::Globe => "3D globe",
                        View::Flat(Projection::Equirectangular) => "Equirectangular",
                        View::Flat(Projection::Mercator) => "Mercator",
                    })
                    .show_ui(ui, |ui| {
                        ui.selectable_value(&mut self.view, View::Globe, "3D globe")
                            .union(ui.selectable_value(&mut self.view, View::Flat(Projection::Equirectangular), "Equirectangular"))
                            .union(ui.selectable_value(&mut self.view, View::Flat(Projection::Mercator), "Mercator"))
                    });
                if view_response.inner.is_some_and(|r| r.changed()) {
                    self.view_changed = true; //static geometry buffers hold the other projection's positions: rebuild
                    self.sync_view_switch(old_view);
                }
                match self.view {
                    View::Globe => {
                        let mut fov_deg = self.camera.fov_y_rad.to_degrees();
                        if ui.add(egui::Slider::new(&mut fov_deg, 10.0..=120.0).text("Field of view °")).changed() {
                            //re-anchor so only the perspective changes
                            let (lat, lon) = self.camera.center_lat_lon();
                            let span = self.camera.angular_span();
                            self.camera.fov_y_rad = fov_deg.to_radians();
                            self.camera.set_anchor(lat, lon, span);
                        }
                    }
                    View::Flat(Projection::Mercator) => {
                        //latitude of the map's top/bottom edge. cap below 90° where tan(lat) blows up
                        let mut max_lat_deg = self.camera_2d.params.mercator_max_lat.to_degrees();
                        if ui.add(egui::Slider::new(&mut max_lat_deg, 50.0..=89.5).text("Max latitude °")).changed() {
                            self.camera_2d.params.mercator_max_lat = max_lat_deg.to_radians();
                        }
                    }
                    View::Flat(Projection::Equirectangular) => {
                        //standard parallel φ1: the latitude shown true to scale; stretches the map vertically by 1/cos(φ1). cap below 90° where cos -> 0
                        let mut std_parallel_deg = self.camera_2d.params.equirect_std_parallel.to_degrees();
                        if ui
                            .add(egui::Slider::new(&mut std_parallel_deg, 0.0..=75.0).text("Standard parallel °"))
                            .changed()
                        {
                            self.camera_2d.params.equirect_std_parallel = std_parallel_deg.to_radians();
                        }
                    }
                }
                ui.add_space(12.0);
                ui.heading("Background");
                match &mut self.background {
                    None => {
                        if ui.button("Add image…").clicked() {
                            add_background = true;
                        }
                    }
                    Some(bg) => {
                        ui.checkbox(&mut self.show_background, "Show background");
                        ui.separator();
                        let cfg = &mut bg.source.config;
                        egui::ComboBox::from_label("Image projection")
                            .selected_text(match cfg.projection {
                                Projection::Equirectangular => "Equirectangular",
                                Projection::Mercator => "Mercator",
                            })
                            .show_ui(ui, |ui| {
                                ui.selectable_value(&mut cfg.projection, Projection::Equirectangular, "Equirectangular");
                                ui.selectable_value(&mut cfg.projection, Projection::Mercator, "Mercator");
                            });
                        //Mercator pushes the poles to infinity: cap the latitude band so the shader's v stays finite
                        let lat_limit = match cfg.projection {
                            Projection::Equirectangular => 90.0,
                            Projection::Mercator => mercator_max_lat().to_degrees(),
                        };
                        cfg.top_lat_deg = cfg.top_lat_deg.clamp(-lat_limit, lat_limit);
                        cfg.bottom_lat_deg = cfg.bottom_lat_deg.clamp(-lat_limit, lat_limit);
                        ui.add(egui::Slider::new(&mut cfg.top_lat_deg, -lat_limit..=lat_limit).text("Top latitude °"));
                        ui.add(egui::Slider::new(&mut cfg.bottom_lat_deg, -lat_limit..=lat_limit).text("Bottom latitude °"));
                        ui.add(egui::Slider::new(&mut cfg.lon_offset_deg, -180.0..=180.0).text("Longitude offset °"));
                        ui.separator();
                        if ui.button("Remove background").clicked() {
                            remove = true;
                        }
                    }
                }
            });
        });
        if remove {
            self.background = None;
            self.show_background = false;
        }
        add_background
    }

    //centered modal surfacing a user-facing error; dismissed with OK / Esc / backdrop
    fn show_error_dialog(&mut self, ctx: &egui::Context) {
        let Some(message) = self.error_dialog.clone() else { return };
        let mut close = false;
        let modal = egui::Modal::new(egui::Id::new("error_dialog")).show(ctx, |ui| {
            ui.set_width(360.0);
            ui.label(message);
            ui.add_space(8.0);
            if ui.button("OK").clicked() {
                close = true;
            }
        });
        if close || modal.should_close() {
            self.error_dialog = None;
        }
    }
}

impl eframe::App for GlobeTilerApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        ui::handle_tool_shortcuts(ui.ctx(), &mut self.editor);
        if let Some(action) = ui::show_toolbar(ui, &mut self.editor) {
            self.handle_menu_action(ui.ctx(), action);
        }
        egui::Panel::bottom("status_bar").resizable(false).show_inside(ui, |ui| {
            let bar = ui.max_rect(); //full panel width, captured before the row consumes it
            let row = ui
                .horizontal(|ui| {
                    ui.label("Globe Tiler");
                    ui.separator();
                    ui.checkbox(&mut self.show_graticule, "Graticule");
                    ui.separator();
                    let readout = match self.last_hit {
                        Some(hit) => {
                            let (lat, lon) = unit_to_lat_lon(hit.point);
                            format!("Cursor: {:>7.3}°, {:>8.3}°", lat.to_degrees(), lon.to_degrees())
                        }
                        None => "Cursor: off globe".to_owned(),
                    };
                    ui.monospace(readout);
                    if self.editor.tool == Tool::Add && self.editor.add_previous().is_some() {
                        ui.separator();
                        ui.label("chaining: click to extend, Esc to end");
                    }
                })
                .response
                .rect;
            //Label tool: the picked face's label, centered in the bar
            if self.editor.tool == Tool::Label && self.editor.selected_face.is_some() {
                let (text, color) = match self.editor.selected_face_label() {
                    Some(name) => (name.to_owned(), ui.visuals().text_color()),
                    None => ("(unlabeled)".to_owned(), ui.visuals().weak_text_color()),
                };
                ui.painter().text(
                    egui::pos2(bar.center().x, row.center().y),
                    egui::Align2::CENTER_CENTER,
                    text,
                    egui::FontId::proportional(14.0),
                    color,
                );
            }
        });

        //right-side panel
        if self.show_right_panel(ui) {
            self.handle_menu_action(ui.ctx(), MenuAction::SetBackground);
        }

        egui::CentralPanel::default().show_inside(ui, |ui| {
            let (response, painter) = ui.allocate_painter(ui.available_size(), egui::Sense::click_and_drag());
            let rect = response.rect;
            painter.rect_filled(rect, 0.0, egui::Color32::from_rgb(8, 10, 16)); //dark background
            let aspect = if rect.height() > 0.0 {
                (rect.width() / rect.height()) as f64
            } else {
                1.0
            };
            //re-clamp every frame: a viewport resize must not widen the 2D window past one map period; TODO remove this limitation
            self.camera_2d.clamp(aspect);
            let cursor = response.hover_pos();
            //the active view's cursor mapping; dropped before the camera mutations below
            let view_ref = match self.view {
                View::Globe => ViewRef::Globe(&self.camera),
                View::Flat(_) => ViewRef::Flat(&self.camera_2d),
            };
            self.last_hit = cursor.and_then(|p| cursor_to_surface(p, rect, &view_ref));
            //effective snap radius: the larger of the fixed radian tolerance and the pixel radius converted to radians at the cursor
            let snap_radius = cursor
                .and_then(|p| pixel_radius_to_rad(p, rect, &view_ref, DEFAULT_SNAP_RADIUS_PX))
                .map_or(DEFAULT_SNAP_RADIUS_RAD, |px_rad| px_rad.max(DEFAULT_SNAP_RADIUS_RAD));
            let tool = self.editor.tool;
            let ctrl = ui.input(|i| i.modifiers.ctrl);
            //decide the gesture once, at drag start. grab from where the press began, not the live cursor: egui only recognizes the drag after the pointer leaves the click threshold (~6px)
            if response.drag_started_by(egui::PointerButton::Primary) {
                let grab = (tool == Tool::Move)
                    .then(|| {
                        let p = ui.input(|i| i.pointer.press_origin())?;
                        let hit = cursor_to_surface(p, rect, &view_ref)?;
                        let r = pixel_radius_to_rad(p, rect, &view_ref, DEFAULT_SNAP_RADIUS_PX)
                            .map_or(DEFAULT_SNAP_RADIUS_RAD, |px_rad| px_rad.max(DEFAULT_SNAP_RADIUS_RAD));
                        self.editor.move_hover_candidate(hit.point, r)
                    })
                    .flatten();
                if let Some(v) = grab {
                    self.editor.begin_move(v);
                    self.drag = DragKind::MoveVertex;
                } else {
                    self.drag = DragKind::Orbit;
                }
            }
            //Esc cancels an in-progress move; it must not start orbiting for the rest of this drag
            if self.drag == DragKind::MoveVertex && ui.input(|i| i.key_pressed(egui::Key::Escape)) {
                self.editor.escape();
                self.drag = DragKind::Cancelled;
            }
            //left-drag rotates the 3D camera or pans the 2D map. scale so the surface point under the cursor roughly tracks it
            if self.drag == DragKind::Orbit && response.dragged_by(egui::PointerButton::Primary) {
                let delta = response.drag_delta();
                match self.view {
                    View::Globe => {
                        let surface_dist = (self.camera.distance - 1.0).max(0.0);
                        let rad_per_pixel = 2.0 * surface_dist * (self.camera.fov_y_rad * 0.5).tan() / rect.height() as f64;
                        self.camera.yaw += delta.x as f64 * rad_per_pixel;
                        self.camera.pitch += delta.y as f64 * rad_per_pixel;
                        self.camera.pitch = self.camera.pitch.clamp(-PITCH_LIMIT, PITCH_LIMIT);
                    }
                    View::Flat(_) => {
                        //pan: the map follows the cursor, so the view center moves opposite the horizontal drag and with the vertical one (screen y points down). pan is uniform in map-y
                        let units_per_pixel = self.camera_2d.height / rect.height() as f64;
                        self.camera_2d.center_lon -= delta.x as f64 * units_per_pixel;
                        self.camera_2d.center_y += delta.y as f64 * units_per_pixel;
                        self.camera_2d.clamp(aspect);
                    }
                }
            }
            //scroll zooms, including mid-drag so the user can zoom while moving a vertex
            if response.hovered() || self.drag != DragKind::None {
                let scroll_y = ui.input(|i| i.smooth_scroll_delta.y) as f64;
                if scroll_y != 0.0 {
                    let factor = (-scroll_y * ZOOM_SENSITIVITY).exp();
                    match self.view {
                        View::Globe => self.camera.distance = (self.camera.distance * factor).clamp(MIN_DISTANCE, MAX_DISTANCE),
                        View::Flat(_) => {
                            self.camera_2d.height *= factor;
                            self.camera_2d.clamp(aspect);
                        }
                    }
                }
            }
            //resolve what the cursor is snapped to this frame, per tool and gesture phase
            let mut snap = self.frame_snap(tool, ctrl, snap_radius);
            //a clean left-click drives click-based tools (Move acts on drags, so its on_click is a no-op); re-resolve afterwards so hover/preview reflect any edit
            if response.clicked()
                && let Some(target) = snap
            {
                self.editor.on_click(target);
                snap = self.frame_snap(tool, ctrl, snap_radius);
            }
            //Label tool: double-click the picked face to edit its label, prefilled with the current one
            if tool == Tool::Label && response.double_clicked() {
                if let Some(target) = snap {
                    self.editor.on_click(target);
                }
                if self.editor.selected_face.is_some() {
                    let text = self.editor.selected_face_label().unwrap_or_default().to_owned();
                    self.label_dialog = Some(LabelDialog { text, just_opened: true });
                }
            }
            //on release, a move drag commits at the destination snap (or cancels if released off the globe)
            if response.drag_stopped_by(egui::PointerButton::Primary) {
                if self.drag == DragKind::MoveVertex {
                    match snap {
                        Some(s) => self.editor.commit_move(s, snap_radius),
                        None => self.editor.escape(),
                    }
                }
                self.drag = DragKind::None;
            }
            //hover highlight and tool preview from the current snap target
            let (hovered_vertex, hovered_edge) = match snap {
                Some(SnapTarget::Vertex(v)) => (Some(v), None),
                Some(SnapTarget::Edge { id, .. }) => (None, Some(id)),
                _ => (None, None),
            };
            //ghost geometry plus its validity, so refused edits render red. for Add the whole click stands or falls together; for Move each reconnection is judged on its own
            let (ghost_vertex, ghost_arcs) = match snap {
                Some(s) if tool == Tool::Add => self.editor.preview(s).map_or((None, Vec::new()), |p| {
                    (
                        p.ghost_vertex.map(|v| (v, p.valid)),
                        p.ghost_arc.map(|(a, b)| (a, b, p.valid)).into_iter().collect(),
                    )
                }),
                Some(s) if self.editor.move_active() => self
                    .editor
                    .move_preview(s)
                    .map_or((None, Vec::new()), |p| (p.ghost_vertex.map(|v| (v, p.vertex_valid)), p.ghost_arcs)),
                _ => (None, Vec::new()),
            };
            //rebuild the static geometry buffers when the graph changed, the projection switched, or a projection param moved the baked map-space positions (always consume the editor flag)
            let params_changed = self.last_built_params != self.camera_2d.params;
            self.last_built_params = self.camera_2d.params;
            let dirty = self.editor.take_geometry_dirty() | std::mem::take(&mut self.view_changed) | params_changed;
            let arc_static_upload = dirty.then(|| arcs::build_static(&self.editor.graph, self.view, self.camera_2d.params));
            let vertex_static_upload = dirty.then(|| vertices::build_static(&self.editor.graph, self.view, self.camera_2d.params));
            if let Some(v) = &arc_static_upload {
                self.arc_static_count = v.len() as u32;
            }
            if let Some(v) = &vertex_static_upload {
                self.vertex_static_count = v.len() as u32;
            }
            let (face_points, face_cycles, face_selected) = faces::build_highlight(&self.editor.graph, self.editor.selected_face);
            let arc_overlay = arcs::build_overlay(&self.editor.graph, hovered_edge, &ghost_arcs, self.view, self.camera_2d.params);
            let vertex_overlay = vertices::build_overlay(&self.editor.graph, hovered_vertex, ghost_vertex, self.view, self.camera_2d.params);
            //camera-derived shared uniforms
            let (view_proj, eye, eye_dir, horizon, center_lon) = match self.view {
                View::Globe => {
                    let eye = self.camera.eye_f32();
                    (
                        self.camera.view_proj_f32(aspect),
                        eye,
                        eye.normalize(),
                        1.0 / eye.length().max(1.001),
                        0.0,
                    )
                }
                View::Flat(_) => (
                    //in the flat view there is no far side: eye_dir = +Z against z = 0 map positions and horizon = -1 keep every visibility test positive
                    self.camera_2d.view_proj_f32(aspect),
                    glam::Vec3::ZERO,
                    glam::Vec3::Z,
                    -1.0,
                    self.camera_2d.center_lon as f32,
                ),
            };
            //flat-mode projection tunable consumed by the analytic-sphere shaders (Mercator edge / equirectangular scale). unused in globe view
            let proj_param = match self.view {
                View::Globe => 0.0,
                View::Flat(p) => self.camera_2d.params.shader_param(p),
            };
            let ppp = ui.ctx().pixels_per_point();
            let viewport = glam::Vec2::new(rect.width() * ppp, rect.height() * ppp);
            //the shaded globe always draws first; then the face highlight, graticule, edges, and vertex sprites on top
            painter.add(egui_wgpu::Callback::new_paint_callback(
                rect,
                GlobeRendererCallback {
                    view_proj,
                    light_dir: default_light_dir(&self.camera),
                    eye,
                    view: self.view,
                    center_lon,
                    proj_param,
                },
            ));
            //the wrapped reference image, when enabled, composites over the globe; fragments outside its latitude band are discarded so the globe shows there
            if let (true, Some(bg)) = (self.show_background, &self.background) {
                let cfg = &bg.source.config;
                let top_lat = cfg.top_lat_deg.to_radians() as f32;
                //guard a degenerate band (top == bottom) so the shader's v denominator stays non-zero; TODO? debug_assert instead?
                let bottom_lat = (cfg.bottom_lat_deg.to_radians() as f32).min(top_lat - 1e-4);
                painter.add(egui_wgpu::Callback::new_paint_callback(
                    rect,
                    BackgroundRendererCallback {
                        view_proj,
                        eye,
                        top_lat,
                        bottom_lat,
                        lon_offset: cfg.lon_offset_deg.to_radians() as f32,
                        image: bg.rgba.clone(),
                        view: self.view,
                        center_lon,
                        image_mode: View::Flat(cfg.projection).shader_mode(), //source image's projection; reuses the view mode numbering
                        proj_param,
                    },
                ));
            }
            painter.add(egui_wgpu::Callback::new_paint_callback(
                rect,
                FacesRendererCallback {
                    view_proj,
                    eye,
                    reference_offset: self.editor.graph.probe_offset() as f32,
                    highlight: FACE_HIGHLIGHT_COLOR,
                    selected: face_selected,
                    points: face_points,
                    cycles: face_cycles,
                    view: self.view,
                    center_lon,
                    proj_param,
                },
            ));
            if self.show_graticule {
                //the flat graticule depends on the projection and its tunables (Mercator edge); rebuild it for the current frame
                let graticule_flat = match self.view {
                    View::Flat(p) => Some(crate::render::graticule::build_graticule_vertices_flat(p, self.camera_2d.params)),
                    View::Globe => None,
                };
                let graticule_flat_count = graticule_flat.as_ref().map_or(0, |v| v.len() as u32);
                painter.add(egui_wgpu::Callback::new_paint_callback(
                    rect,
                    GraticuleRendererCallback {
                        view_proj,
                        eye_dir,
                        eye_distance: eye.length(),
                        color: GRATICULE_COLOR,
                        view: self.view,
                        flat_upload: graticule_flat,
                        flat_count: graticule_flat_count,
                    },
                ));
            }
            painter.add(egui_wgpu::Callback::new_paint_callback(
                rect,
                ArcRendererCallback {
                    view_proj,
                    eye_dir,
                    horizon,
                    center_lon,
                    mode: self.view.shader_mode(),
                    static_upload: arc_static_upload,
                    static_count: self.arc_static_count,
                    dynamic: arc_overlay,
                },
            ));
            painter.add(egui_wgpu::Callback::new_paint_callback(
                rect,
                VertexRendererCallback {
                    view_proj,
                    eye_dir,
                    horizon,
                    viewport,
                    center_lon,
                    mode: self.view.shader_mode(),
                    static_upload: vertex_static_upload,
                    static_count: self.vertex_static_count,
                    dynamic: vertex_overlay,
                },
            ));
        });
        self.show_label_dialog(ui.ctx());
        self.show_export_dialog(ui.ctx());
        self.show_load_confirm(ui.ctx());
        self.show_error_dialog(ui.ctx());
    }
}
