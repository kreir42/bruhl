use crate::{
    editor::{Editor, Tool},
    input::{DEFAULT_SNAP_RADIUS_PX, DEFAULT_SNAP_RADIUS_RAD, SnapTarget, SphereHit, Viewport, cursor_to_surface, pixel_radius_to_rad},
    io::{
        export::{CommonExportOptions, GeoJsonExportOptions, export_geojson},
        project::{self, BackgroundConfig, BackgroundImage},
        topojson::{TopoJsonExportOptions, export_topojson},
    },
    scene::{EDGE_STYLE, GRATICULE_STYLE, VERTEX_RADIUS, arcs, vertices},
    ui,
    ui::MenuAction,
};
use bruhl::{
    AreaId, BackgroundFrame, BorderClass, Bruhl, DecodedImage, Hit, HitTarget, MAX_DISTANCE, MIN_DISTANCE, MapMode, MapView, Markers, OverlayArc,
    OverlayPoint, Overlays, PITCH_LIMIT, PickOptions, Projection, View, geo::unit_to_lat_lon, mercator_max_lat,
};
use eframe::{egui, egui_wgpu, wgpu};
use egui_wgpu::{CallbackResources, CallbackTrait, ScreenDescriptor};
use std::sync::Arc;

//the shared Bruhl. globe_tiler is single-viewport, so it holds exactly one mode and one view, which draws one marker set: the vertex sprites
struct MapRenderer {
    core: Bruhl,
    mode: MapMode,
    view: MapView,
    vertices: Markers,
    tinted: Option<AreaId>, //the area the mode currently tints for the Label tool, so a new pick can clear it
}

const BACKGROUND_ID: u32 = 0; //the single reference-image slot in the Bruhl pool this editor uses

impl MapRenderer {
    //an edit (or a load) bakes a map with a new id, renumbering its dense ids: hand it to the core and refill the vertex sprites from it
    fn sync_map(&mut self, editor: &Editor) {
        if self.core.map().id() == editor.map().id() {
            return;
        }
        self.core.set_map(editor.map());
        self.vertices.clear();
        for &marker in editor.vertex_markers() {
            self.vertices.add(marker);
        }
        self.mode.set_area_colors(&[]);
        self.tinted = None;
    }
}

//the Move and Remove tools pick what they act on: a vertex sprite reaches DEFAULT_SNAP_RADIUS_PX from its centre, an edge as far from its centre line, as snapping's pixel term does
fn hover_pick(edges: bool) -> PickOptions {
    PickOptions {
        markers: true,
        paths: false,
        edges,
        areas: false,
        marker_margin_px: DEFAULT_SNAP_RADIUS_PX as f32 - VERTEX_RADIUS,
        line_tolerance_px: DEFAULT_SNAP_RADIUS_PX as f32,
        ..PickOptions::default()
    }
}

//the per-frame ephemeral overlays handed to the renderer. the retained state is pushed via Bruhl/MapMode/MapView setters before the callback is queued
struct BruhlShim {
    rect: egui::Rect, //where the map draws, in points
    arc_overlay: Vec<OverlayArc>,
    vertex_overlay: Vec<OverlayPoint>,
}

impl CallbackTrait for BruhlShim {
    fn prepare(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        screen_descriptor: &ScreenDescriptor,
        _egui_encoder: &mut wgpu::CommandEncoder,
        callback_resources: &mut CallbackResources,
    ) -> Vec<wgpu::CommandBuffer> {
        //the viewport egui_wgpu sets for the callback, whole pixels, which the face fill relies on to rebuild each pixel's place
        let px = egui::epaint::ViewportInPixels::from_points(&self.rect, screen_descriptor.pixels_per_point, screen_descriptor.size_in_pixels);
        if let Some(MapRenderer {
            core, mode, view, vertices, ..
        }) = callback_resources.get_mut::<MapRenderer>()
        {
            core.prepare(device, queue);
            view.prepare(
                core,
                mode,
                &[vertices],
                &[],
                device,
                queue,
                glam::Vec2::new(px.width_px as f32, px.height_px as f32),
                Overlays {
                    arcs: &self.arc_overlay,
                    points: &self.vertex_overlay,
                },
            );
        }
        Vec::new()
    }

    fn paint(&self, _info: egui::PaintCallbackInfo, render_pass: &mut wgpu::RenderPass<'static>, callback_resources: &CallbackResources) {
        if let Some(r) = callback_resources.get::<MapRenderer>() {
            r.view.paint(&r.core, render_pass);
        }
    }
}

//create a FileDialog pre-pointed at the directory the app was launched from
fn file_dialog() -> rfd::FileDialog {
    let dialog = rfd::FileDialog::new();
    match std::env::current_dir() {
        Ok(dir) => dialog.set_directory(dir),
        Err(_) => dialog,
    }
}

const ZOOM_SENSITIVITY: f64 = 0.0015;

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
    rgba: Arc<DecodedImage>, //decoded once; bruhl re-uploads the texture only when this Arc changes
}

pub struct GlobeTilerApp {
    editor: Editor,
    viewport: Viewport, //both cameras plus the active view
    last_hit: Option<SphereHit>,
    show_graticule: bool,
    drag: DragKind,
    label_dialog: Option<LabelDialog>,
    export_dialog: Option<ui::ExportDialog>, //the File>Export options dialog
    confirm_load: bool,                      //File>Load: "discard current map?"
    background: Option<BackgroundState>,
    show_background: bool,                //when false (or no image), only the plain shaded globe is drawn
    max_texture_size: u32,                //device's max 2D texture dimension; images larger than this are rejected
    error_dialog: Option<String>,         //a message shown in an error modal
    render_state: egui_wgpu::RenderState, //shared handle to egui's renderer; lets us reach the resident Bruhl to push its retained state each frame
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
        let wgpu = cc.wgpu_render_state.clone().expect("eframe was started without the wgpu backend");
        let mut renderer = wgpu.renderer.write();
        //the whole map renderer lives in egui's callback-resource map; the per-frame shim fetches it by type, and update() reaches it through the cloned render state to push its retained draw state
        let core = Bruhl::new(&wgpu.device, wgpu.target_format);
        let view = MapView::new(&wgpu.device, &core);
        let mut mode = MapMode::new();
        for class in BorderClass::ALL {
            mode.set_border_style(class, Some(EDGE_STYLE)); //the editor draws every edge alike, whatever it separates
        }
        renderer.callback_resources.insert(MapRenderer {
            core,
            mode,
            view,
            vertices: Markers::new(),
            tinted: None,
        });
        let max_texture_size = wgpu.device.limits().max_texture_dimension_2d;
        drop(renderer);
        Self {
            editor: Editor::new(),
            viewport: Viewport::default(),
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
            render_state: wgpu,
        }
    }

    //decode picked/loaded image bytes into a BackgroundState and make it the current background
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

    //what the cursor targets this frame, per tool and gesture phase: what a placement snaps to (Add, a Move drag's destination), or what the cursor picks (Move hover, Remove). None off the globe, and for the Label tool, which picks its face with pick_area
    fn frame_snap(&self, tool: Tool, ctrl: bool, snap_radius: f64, cursor: Option<egui::Pos2>, rect: bruhl::Rect) -> Option<SnapTarget> {
        let picked = |options| cursor.and_then(|c| self.pick(c, rect, options, |hit, vertices| self.editor.snap_from_hit(hit, vertices)));
        match (tool, self.drag) {
            (Tool::Move, DragKind::MoveVertex) => Some(self.editor.move_destination_snap(self.last_hit?.point, ctrl, snap_radius)), //dragging a vertex: snap the destination (vertex > edge), excluding the vertex's own geometry; Ctrl disables
            (Tool::Move, _) => picked(hover_pick(false)), //hovering in Move mode: only vertices are draggable, so highlight the vertex under the cursor (if any)
            (Tool::Remove, _) => picked(hover_pick(true)).or(Some(SnapTarget::Empty(self.last_hit?.point))),
            (Tool::Label, _) => None,
            (Tool::Add, _) if ctrl => Some(SnapTarget::Empty(self.last_hit?.point)), //Add suppresses snapping while Ctrl is held
            (Tool::Add, _) => Some(self.editor.resolve_snap(self.last_hit?.point, snap_radius)),
        }
    }

    //pick under the cursor through the view, over the editor's current map and the vertex sprites (both synced first, so a pick right after an edit sees the new map), then read the hit with them
    fn pick<R>(&self, cursor: egui::Pos2, rect: bruhl::Rect, options: PickOptions, read: impl FnOnce(Hit, &Markers) -> Option<R>) -> Option<R> {
        let mut renderer = self.render_state.renderer.write();
        let r = renderer.callback_resources.get_mut::<MapRenderer>()?;
        r.sync_map(&self.editor);
        r.view.set_viewport(self.viewport);
        let map = self.editor.map();
        let hit = r
            .view
            .pick(glam::Vec2::new(cursor.x, cursor.y), rect, &map, &r.mode, &[&r.vertices], options)?;
        read(hit, &r.vertices)
    }

    //the Label tool's pick: the area under the cursor, if any
    fn pick_area(&self, cursor: egui::Pos2, rect: bruhl::Rect) -> Option<AreaId> {
        let options = PickOptions {
            markers: false,
            paths: false,
            edges: false,
            areas: true,
            area_offset: self.editor.graph.probe_offset(),
            ..PickOptions::default()
        };
        self.pick(cursor, rect, options, |hit, _| match hit.target {
            HitTarget::Area(area) => Some(area),
            _ => None,
        })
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
                let picked = match dialog.format {
                    ui::ExportFormat::GeoJson => file_dialog()
                        .add_filter("GeoJSON (.geojson)", &["geojson", "json"])
                        .add_filter("All files", &["*"])
                        .set_file_name("map.geojson"),
                    ui::ExportFormat::TopoJson => file_dialog()
                        .add_filter("TopoJSON (.topojson)", &["topojson", "json"])
                        .add_filter("All files", &["*"])
                        .set_file_name("map.topojson"),
                }
                .set_can_create_directories(true)
                .save_file();
                if let Some(path) = picked {
                    let common = CommonExportOptions {
                        densify_max_dev_rad: dialog.densify.then(|| dialog.max_dev_deg.to_radians()),
                        emit_labels: dialog.emit_labels,
                        label_property: dialog.label_property.trim().to_string(),
                        coordinate_precision: dialog.limit_precision.then_some(dialog.precision_digits),
                        pretty: dialog.pretty,
                        include_unlabeled: dialog.include_unlabeled,
                    };
                    let result = match dialog.format {
                        ui::ExportFormat::GeoJson => {
                            let opts = GeoJsonExportOptions {
                                common,
                                cut_antimeridian: dialog.cut_antimeridian,
                            };
                            export_geojson(&path, &self.editor.graph, &opts)
                        }
                        ui::ExportFormat::TopoJson => {
                            let opts = TopoJsonExportOptions {
                                common,
                                quantize: dialog.quantize.then_some(dialog.quantize_steps),
                            };
                            export_topojson(&path, &self.editor.graph, &opts)
                        }
                    };
                    if let Err(e) = result {
                        let msg = format!("{e:#}");
                        tracing::error!("failed to export {}: {msg}", dialog.format.name());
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
                let mut new_view = self.viewport.view;
                let view_response = egui::ComboBox::from_id_salt("view_projection")
                    .selected_text(match self.viewport.view {
                        View::Globe => "3D globe",
                        View::Flat(Projection::Equirectangular) => "Equirectangular",
                        View::Flat(Projection::Mercator) => "Mercator",
                        View::Flat(Projection::AzimuthalEquidistant) => "Azimuthal equidistant",
                    })
                    .show_ui(ui, |ui| {
                        ui.selectable_value(&mut new_view, View::Globe, "3D globe")
                            .union(ui.selectable_value(&mut new_view, View::Flat(Projection::Equirectangular), "Equirectangular"))
                            .union(ui.selectable_value(&mut new_view, View::Flat(Projection::Mercator), "Mercator"))
                            .union(ui.selectable_value(&mut new_view, View::Flat(Projection::AzimuthalEquidistant), "Azimuthal equidistant"))
                    });
                if view_response.inner.is_some_and(|r| r.changed()) {
                    //carries the screen center and zoom across, and re-points the flat camera at the new projection. range-fixing happens via Camera2D::clamp at the top of the next viewport frame
                    self.viewport.set_view(new_view);
                }
                match self.viewport.view {
                    View::Globe => {
                        let mut fov_deg = self.viewport.globe.fov_y_rad.to_degrees();
                        if ui.add(egui::Slider::new(&mut fov_deg, 10.0..=120.0).text("Field of view °")).changed() {
                            //re-anchor so only the perspective changes
                            let (lat, lon) = self.viewport.center_lat_lon();
                            let span = self.viewport.angular_span();
                            self.viewport.globe.fov_y_rad = fov_deg.to_radians();
                            self.viewport.set_anchor(lat, lon, span);
                        }
                    }
                    View::Flat(Projection::Mercator) => {
                        //latitude of the map's top/bottom edge. cap below 90° where tan(lat) blows up
                        let mut max_lat_deg = self.viewport.flat.params.mercator_max_lat.to_degrees();
                        if ui.add(egui::Slider::new(&mut max_lat_deg, 50.0..=89.5).text("Max latitude °")).changed() {
                            self.viewport.flat.params.mercator_max_lat = max_lat_deg.to_radians();
                        }
                    }
                    View::Flat(Projection::Equirectangular) => {
                        //standard parallel φ1: the latitude shown true to scale; stretches the map vertically by 1/cos(φ1). cap below 90° where cos -> 0
                        let mut std_parallel_deg = self.viewport.flat.params.equirect_std_parallel.to_degrees();
                        if ui
                            .add(egui::Slider::new(&mut std_parallel_deg, 0.0..=75.0).text("Standard parallel °"))
                            .changed()
                        {
                            self.viewport.flat.params.equirect_std_parallel = std_parallel_deg.to_radians();
                        }
                    }
                    View::Flat(Projection::AzimuthalEquidistant) => {
                        //the centre and bearing are read back from the map's rotation, which dragging turns, and written back whole when any one changes. at a pole the longitude names no other centre
                        let params = &mut self.viewport.flat.params;
                        let (lat, lon, bearing) = params.azimuthal_frame();
                        let (mut lat_deg, mut lon_deg, mut bearing_deg) = (lat.to_degrees(), lon.to_degrees(), bearing.to_degrees());
                        let changed = ui.add(egui::Slider::new(&mut lat_deg, -90.0..=90.0).text("Centre latitude °")).changed()
                            | ui.add(egui::Slider::new(&mut lon_deg, -180.0..=180.0).text("Centre longitude °"))
                                .changed()
                            | ui.add(egui::Slider::new(&mut bearing_deg, -180.0..=180.0).text("Rotation °")).changed();
                        if changed {
                            params.set_azimuthal_frame(lat_deg.to_radians(), lon_deg.to_radians(), bearing_deg.to_radians());
                        }
                        let mut max_dist_deg = params.azimuthal_max_dist.to_degrees();
                        if ui
                            .add(egui::Slider::new(&mut max_dist_deg, 10.0..=180.0).text("Max distance °"))
                            .changed()
                        {
                            params.azimuthal_max_dist = max_dist_deg.to_radians();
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
                                Projection::Equirectangular | Projection::AzimuthalEquidistant => "Equirectangular", //the image wrap reads an azimuthal source as equirectangular
                                Projection::Mercator => "Mercator",
                            })
                            .show_ui(ui, |ui| {
                                ui.selectable_value(&mut cfg.projection, Projection::Equirectangular, "Equirectangular");
                                ui.selectable_value(&mut cfg.projection, Projection::Mercator, "Mercator");
                            });
                        //Mercator pushes the poles to infinity: cap the latitude band so the shader's v stays finite
                        let lat_limit = match cfg.projection {
                            Projection::Equirectangular | Projection::AzimuthalEquidistant => 90.0,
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
            //re-clamp every frame: a viewport resize must not widen the 2D window past one map period; TODO remove this limitation. no-op outside the flat view
            self.viewport.clamp(aspect);
            let cursor = response.hover_pos();
            //the active view's cursor mapping
            let view_ref = &self.viewport;
            //bruhl's screen->surface inversion works in plain glam coordinates; convert egui's rect/cursor at the boundary
            let brect = bruhl::Rect {
                min: glam::Vec2::new(rect.min.x, rect.min.y),
                size: glam::Vec2::new(rect.width(), rect.height()),
            };
            self.last_hit = cursor.and_then(|p| cursor_to_surface(glam::Vec2::new(p.x, p.y), brect, view_ref));
            //effective snap radius: the larger of the fixed radian tolerance and the pixel radius converted to radians at the cursor
            let snap_radius = cursor
                .and_then(|p| pixel_radius_to_rad(glam::Vec2::new(p.x, p.y), brect, view_ref, DEFAULT_SNAP_RADIUS_PX))
                .map_or(DEFAULT_SNAP_RADIUS_RAD, |px_rad| px_rad.max(DEFAULT_SNAP_RADIUS_RAD));
            let tool = self.editor.tool;
            let ctrl = ui.input(|i| i.modifiers.ctrl);
            //decide the gesture once, at drag start. grab from where the press began, not the live cursor: egui only recognizes the drag after the pointer leaves the click threshold (~6px)
            if response.drag_started_by(egui::PointerButton::Primary) {
                let grab = (tool == Tool::Move)
                    .then(|| {
                        let p = ui.input(|i| i.pointer.press_origin())?;
                        match self.pick(p, brect, hover_pick(false), |hit, vertices| self.editor.snap_from_hit(hit, vertices))? {
                            SnapTarget::Vertex(v) => Some(v),
                            _ => None,
                        }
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
                match self.viewport.view {
                    View::Globe => {
                        let globe = &mut self.viewport.globe;
                        let surface_dist = (globe.distance - 1.0).max(0.0);
                        let rad_per_pixel = 2.0 * surface_dist * (globe.fov_y_rad * 0.5).tan() / rect.height() as f64;
                        globe.yaw += delta.x as f64 * rad_per_pixel;
                        globe.pitch += delta.y as f64 * rad_per_pixel;
                        globe.pitch = globe.pitch.clamp(-PITCH_LIMIT, PITCH_LIMIT);
                    }
                    View::Flat(Projection::AzimuthalEquidistant) => {
                        //the map rolls under the cursor like a trackball, keeping the grabbed point under it
                        if let Some(to) = response.interact_pointer_pos() {
                            let to = glam::Vec2::new(to.x, to.y);
                            self.viewport.roll_azimuthal(to - glam::Vec2::new(delta.x, delta.y), to, brect);
                        }
                    }
                    View::Flat(_) => {
                        //pan: the map follows the cursor, so the view center moves opposite the horizontal drag and with the vertical one (screen y points down). pan is uniform in map-y
                        let flat = &mut self.viewport.flat;
                        let units_per_pixel = flat.height / rect.height() as f64;
                        flat.center_lon -= delta.x as f64 * units_per_pixel;
                        flat.center_y += delta.y as f64 * units_per_pixel;
                        self.viewport.clamp(aspect);
                    }
                }
            }
            //scroll zooms, including mid-drag so the user can zoom while moving a vertex
            if response.hovered() || self.drag != DragKind::None {
                let scroll_y = ui.input(|i| i.smooth_scroll_delta.y) as f64;
                if scroll_y != 0.0 {
                    let factor = (-scroll_y * ZOOM_SENSITIVITY).exp();
                    match self.viewport.view {
                        View::Globe => self.viewport.globe.distance = (self.viewport.globe.distance * factor).clamp(MIN_DISTANCE, MAX_DISTANCE),
                        View::Flat(_) => {
                            self.viewport.flat.height *= factor;
                            self.viewport.clamp(aspect);
                        }
                    }
                }
            }
            //resolve what the cursor is snapped to this frame, per tool and gesture phase
            let mut snap = self.frame_snap(tool, ctrl, snap_radius, cursor, brect);
            //a clean left-click drives click-based tools (Move acts on drags, so its on_click is a no-op); re-resolve afterwards so hover/preview reflect any edit
            if response.clicked()
                && let Some(target) = snap
            {
                self.editor.on_click(target);
                snap = self.frame_snap(tool, ctrl, snap_radius, cursor, brect);
            }
            //Label tool: a click on the globe selects the face under it (none on a boundary); a double-click also opens its label for editing, prefilled with the current one
            if tool == Tool::Label
                && (response.clicked() || response.double_clicked())
                && self.last_hit.is_some()
                && let Some(p) = cursor
            {
                self.editor.select_area(self.pick_area(p, brect));
            }
            if tool == Tool::Label && response.double_clicked() && self.editor.selected_face.is_some() {
                let text = self.editor.selected_face_label().unwrap_or_default().to_owned();
                self.label_dialog = Some(LabelDialog { text, just_opened: true });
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
            //ghost geometry plus its validity, so refused edits render red. for Add the whole click stands or falls together; for Move each reconnection shows its own verdict, and any refusal refuses the whole release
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
            //the editor keeps the baked map current after every edit; bruhl re-tessellates on its own when the view/projection params move
            let arc_overlay = arcs::build_overlay(&self.editor.graph, hovered_edge, &ghost_arcs);
            let vertex_overlay = vertices::build_overlay(&self.editor.graph, hovered_vertex, ghost_vertex);
            let ppp = ui.ctx().pixels_per_point();

            //the wrapped reference image, when enabled, composites over the globe; fragments outside its latitude band are discarded so the globe shows there
            let background = match (self.show_background, &self.background) {
                (true, Some(bg)) => {
                    let cfg = &bg.source.config;
                    let top_lat = cfg.top_lat_deg.to_radians() as f32;
                    //guard a degenerate band (top == bottom) so the shader's v denominator stays non-zero; TODO? debug_assert instead?
                    let bottom_lat = (cfg.bottom_lat_deg.to_radians() as f32).min(top_lat - 1e-4);
                    Some(BackgroundFrame {
                        top_lat,
                        bottom_lat,
                        lon_offset: cfg.lon_offset_deg.to_radians() as f32,
                        image: bg.rgba.clone(),
                        projection: cfg.projection,
                    })
                }
                _ => None,
            };
            //push the retained draw state into the renderer, then queue the callback carrying only this frame's ephemeral overlays
            let mut renderer = self.render_state.renderer.write();
            if let Some(r) = renderer.callback_resources.get_mut::<MapRenderer>() {
                r.sync_map(&self.editor);
                let MapRenderer {
                    core, mode, view, tinted, ..
                } = r;
                //the Label tool's pick: clear the previous tint, then tint the current one. both writes are no-ops when nothing changed
                let want = self.editor.tinted_area();
                if let Some(old) = *tinted
                    && want.is_none_or(|(area, _)| area != old)
                {
                    mode.set_area_color(old, [0.0; 4]);
                }
                if let Some((area, color)) = want {
                    mode.set_area_color(area, color);
                }
                *tinted = want.map(|(area, _)| area);
                core.set_epsilon(self.editor.graph.epsilon());
                view.set_viewport(self.viewport);
                view.set_pixels_per_point(ppp);
                mode.set_graticule(self.show_graticule.then_some(GRATICULE_STYLE));
                //one reference image slot: upload it if present and point the mode at it, else clear both
                match background {
                    Some(frame) => {
                        core.set_background(BACKGROUND_ID, frame);
                        mode.set_background(Some(BACKGROUND_ID));
                    }
                    None => {
                        core.remove_background(BACKGROUND_ID);
                        mode.set_background(None);
                    }
                }
            }
            painter.add(egui_wgpu::Callback::new_paint_callback(
                rect,
                BruhlShim {
                    rect,
                    arc_overlay,
                    vertex_overlay,
                },
            ));
        });
        self.show_label_dialog(ui.ctx());
        self.show_export_dialog(ui.ctx());
        self.show_load_confirm(ui.ctx());
        self.show_error_dialog(ui.ctx());
    }
}
