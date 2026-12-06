use crate::{
    io::{
        export::{CommonExportOptions, GeoJsonExportOptions, export_geojson},
        files::{Files, Filter, Opened, Purpose},
        project::{self, BackgroundConfig, BackgroundImage},
        topojson::{TopoJsonExportOptions, export_topojson},
    },
    ui,
    ui::MenuAction,
};
use bruhl::{BackgroundFrame, DecodedImage, Projection, mercator_max_lat};
use bruhl_edit::{
    canvas::{self, Canvas},
    editor::{Editor, Tool},
};
use eframe::egui;
use std::sync::Arc;

const BACKGROUND_ID: u32 = 0; //the single reference-image slot in the Bruhl pool this editor uses

const PROJECT_FILES: Filter = Filter {
    name: "Globe Tiler (.ron)",
    extensions: &["ron"],
};
const IMAGE_FILES: Filter = Filter {
    name: "Images (PNG, JPEG)",
    extensions: &["png", "jpg", "jpeg"],
};
const GEOJSON_FILES: Filter = Filter {
    name: "GeoJSON (.geojson)",
    extensions: &["geojson", "json"],
};
const TOPOJSON_FILES: Filter = Filter {
    name: "TopoJSON (.topojson)",
    extensions: &["topojson", "json"],
};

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
    canvas: Canvas, //the map, its view and gestures
    label_dialog: Option<LabelDialog>,
    export_dialog: Option<ui::ExportDialog>, //the File>Export options dialog
    confirm_load: bool,                      //File>Load: "discard current map?"
    background: Option<BackgroundState>,
    show_background: bool,        //when false (or no image), only the plain shaded globe is drawn
    max_texture_size: u32,        //device's max 2D texture dimension; images larger than this are rejected
    error_dialog: Option<String>, //a message shown in an error modal
    files: Files,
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
        Self {
            editor: Editor::new(),
            canvas: Canvas::new(&wgpu),
            label_dialog: None,
            export_dialog: None,
            confirm_load: false,
            background: None,
            show_background: true,
            max_texture_size: wgpu.device.limits().max_texture_dimension_2d,
            error_dialog: None,
            files: Files::new(&cc.egui_ctx),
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
            Err(e) => self.show_error("failed to load background image".into(), e),
        }
    }

    //the Label tool's centered edit dialog: type a label, Enter/OK confirms, Esc/backdrop/Cancel dismisses
    fn show_label_dialog(&mut self, ctx: &egui::Context) {
        let Some(mut dialog) = self.label_dialog.take() else { return };
        let mut confirmed = false;
        let mut canceled = false;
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
                    canceled = true;
                }
            });
        });
        if confirmed {
            self.editor.set_selected_face_label(dialog.text.trim());
        } else if !canceled && !modal.should_close() {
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
                let common = CommonExportOptions {
                    densify_max_dev_rad: dialog.densify.then(|| dialog.max_dev_deg.to_radians()),
                    emit_labels: dialog.emit_labels,
                    label_property: dialog.label_property.trim().to_string(),
                    coordinate_precision: dialog.limit_precision.then_some(dialog.precision_digits),
                    pretty: dialog.pretty,
                    include_unlabeled: dialog.include_unlabeled,
                    merge_same_labels: dialog.merge_same_labels,
                };
                let (name, filter, text) = match dialog.format {
                    ui::ExportFormat::GeoJson => {
                        let opts = GeoJsonExportOptions {
                            common,
                            cut_antimeridian: dialog.cut_antimeridian,
                        };
                        ("map.geojson", &GEOJSON_FILES, export_geojson(&self.editor.graph, &opts))
                    }
                    ui::ExportFormat::TopoJson => {
                        let opts = TopoJsonExportOptions {
                            common,
                            quantize: dialog.quantize.then_some(dialog.quantize_steps),
                            spherical_winding: dialog.spherical_winding,
                        };
                        ("map.topojson", &TOPOJSON_FILES, export_topojson(&self.editor.graph, &opts))
                    }
                };
                match text.and_then(|text| self.files.save(name, filter, text.as_bytes())) {
                    Ok(true) => {}
                    Ok(false) => self.export_dialog = Some(dialog), //save dialog canceled: back to the options
                    Err(e) => self.show_error(format!("failed to export {}", dialog.format.name()), e),
                }
            }
        }
    }

    //log an error and surface it in the error modal, which the browser build relies on, having no visible log
    fn show_error(&mut self, what: String, e: anyhow::Error) {
        let msg = format!("{e:#}");
        tracing::error!("{what}: {msg}");
        self.error_dialog = Some(msg);
    }

    fn handle_menu_action(&mut self, ctx: &egui::Context, action: MenuAction) {
        match action {
            MenuAction::Save => {
                let background = self.background.as_ref().map(|b| &b.source);
                let saved =
                    project::to_ron(&self.editor.graph, background).and_then(|ron| self.files.save("map.ron", &PROJECT_FILES, ron.as_bytes()));
                if let Err(e) = saved {
                    self.show_error("failed to save project".into(), e);
                }
            }
            MenuAction::Export => self.export_dialog = Some(ui::ExportDialog::default()),
            MenuAction::Load => self.confirm_load = true,
            MenuAction::SetBackground => self.files.open(Purpose::Background, &IMAGE_FILES),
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
            self.files.open(Purpose::Project, &PROJECT_FILES);
        }
    }

    //act on a file the user picked, which in the browser arrives frames after the pick
    fn on_opened(&mut self, opened: Opened) {
        let data = match opened.data {
            Ok(data) => data,
            Err(e) => return self.show_error("failed to read file".into(), e),
        };
        match opened.purpose {
            Purpose::Project => match project::parse(&data) {
                Ok(pf) => {
                    self.editor = Editor::from_project(pf.graph);
                    match pf.background {
                        Some(bg) => self.set_background(bg),
                        None => self.background = None,
                    }
                }
                Err(e) => self.show_error("failed to load project".into(), e),
            },
            Purpose::Background => self.set_background(BackgroundImage {
                data,
                config: BackgroundConfig::default(),
            }),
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
                canvas::projection_panel(ui, &mut self.canvas.viewport);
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
        for opened in self.files.take_opened() {
            self.on_opened(opened);
        }
        if self.label_dialog.is_none() {
            canvas::handle_shortcuts(ui.ctx(), &mut self.editor);
        }
        if let Some(action) = ui::show_toolbar(ui, &mut self.editor) {
            self.handle_menu_action(ui.ctx(), action);
        }
        egui::Panel::bottom("status_bar").resizable(false).show_inside(ui, |ui| {
            let bar = ui.max_rect(); //full panel width, captured before the row consumes it
            let row = ui
                .horizontal(|ui| {
                    ui.label("Globe Tiler");
                    ui.separator();
                    ui.checkbox(&mut self.canvas.show_graticule, "Graticule");
                    ui.separator();
                    ui.monospace(canvas::cursor_readout(self.canvas.last_hit()));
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
        egui::CentralPanel::default().show_inside(ui, |ui| {
            //one reference image slot: upload it if present and point the mode at it, else clear both
            let response = self.canvas.show(ui, &mut self.editor, |core, mode, _| match background {
                Some(frame) => {
                    core.set_background(BACKGROUND_ID, frame);
                    mode.set_background(Some(BACKGROUND_ID));
                }
                None => {
                    core.remove_background(BACKGROUND_ID);
                    mode.set_background(None);
                }
            });
            //Label tool: a double-click opens the picked face's label for editing, prefilled with the current one
            if response.double_clicked {
                let text = self.editor.selected_face_label().unwrap_or_default().to_owned();
                self.label_dialog = Some(LabelDialog { text, just_opened: true });
            }
        });
        self.show_label_dialog(ui.ctx());
        self.show_export_dialog(ui.ctx());
        self.show_load_confirm(ui.ctx());
        self.show_error_dialog(ui.ctx());
    }
}
