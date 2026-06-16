use eframe::egui;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExportFormat {
    GeoJson,
    TopoJson,
}

impl ExportFormat {
    pub fn name(self) -> &'static str {
        match self {
            ExportFormat::GeoJson => "GeoJSON",
            ExportFormat::TopoJson => "TopoJSON",
        }
    }
}

//the File>Export options dialog
pub struct ExportDialog {
    pub format: ExportFormat,
    pub densify: bool,           //subdivide exported arcs so 2D viewers approximate the great circles
    pub max_dev_deg: f64,        //max angular deviation when densifying, in degrees
    pub label_property: String,  //the GeoJSON property key carrying the label
    pub limit_precision: bool,   //round exported coordinates to a fixed number of decimal places
    pub precision_digits: u8,    //decimal places kept when limit_precision is set
    pub cut_antimeridian: bool,  //split rings at the antimeridian/poles per RFC 7946 (GeoJSON only; not yet supported for TopoJSON)
    pub pretty: bool,            //pretty-print the JSON with indentation, vs compact single-line
    pub include_unlabeled: bool, //export unlabeled faces as features with a null label
}

impl Default for ExportDialog {
    fn default() -> Self {
        Self {
            format: ExportFormat::GeoJson,
            densify: false,
            max_dev_deg: 0.5,
            label_property: "label".to_string(),
            limit_precision: false,
            precision_digits: 6,
            cut_antimeridian: true,
            pretty: true,
            include_unlabeled: true,
        }
    }
}

pub enum ExportDialogAction {
    None,   //still open
    Export, //proceed to the OS save dialog
    Cancel, //dismissed
}

//centered modal with the export format and its options
pub fn show_export_dialog(ctx: &egui::Context, dialog: &mut ExportDialog) -> ExportDialogAction {
    let mut action = ExportDialogAction::None;
    let modal = egui::Modal::new(egui::Id::new("export_dialog")).show(ctx, |ui| {
        ui.set_width(280.0);
        ui.heading("Export");
        ui.add_space(8.0);
        egui::ComboBox::from_label("Format")
            .selected_text(dialog.format.name())
            .show_ui(ui, |ui| {
                ui.selectable_value(&mut dialog.format, ExportFormat::GeoJson, ExportFormat::GeoJson.name());
                ui.selectable_value(&mut dialog.format, ExportFormat::TopoJson, ExportFormat::TopoJson.name());
            });
        ui.separator();
        ui.checkbox(&mut dialog.include_unlabeled, "Include unlabeled faces")
            .on_hover_text("Export faces without a label as features with a null label property");
        //antimeridian cutting; TODO TopoJSON
        let cut_enabled = dialog.format == ExportFormat::GeoJson;
        ui.add_enabled(cut_enabled, egui::Checkbox::new(&mut dialog.cut_antimeridian, "Cut at antimeridian"))
            .on_hover_text(if cut_enabled {
                "Split rings crossing the antimeridian or poles per RFC 7946"
            } else {
                "Not yet supported for TopoJSON; rings are projected as-is"
            });
        ui.checkbox(&mut dialog.densify, "Densify arcs");
        ui.horizontal(|ui| {
            ui.add_enabled(
                dialog.densify,
                egui::DragValue::new(&mut dialog.max_dev_deg).range(0.01..=10.0).speed(0.01).suffix("°"),
            );
            ui.label("Max deviation");
        });
        ui.horizontal(|ui| {
            ui.label("Label property");
            ui.text_edit_singleline(&mut dialog.label_property);
        });
        ui.checkbox(&mut dialog.limit_precision, "Limit coordinate precision");
        ui.horizontal(|ui| {
            ui.add_enabled(dialog.limit_precision, egui::DragValue::new(&mut dialog.precision_digits).range(0..=15));
            ui.label("Decimal places");
        });
        ui.checkbox(&mut dialog.pretty, "Pretty-print")
            .on_hover_text("Indent the JSON for readability; uncheck for compact single-line output");
        ui.add_space(8.0);
        ui.horizontal(|ui| {
            let can_export = !dialog.label_property.trim().is_empty();
            if ui.add_enabled(can_export, egui::Button::new("Export…")).clicked() {
                action = ExportDialogAction::Export;
            }
            if ui.button("Cancel").clicked() {
                action = ExportDialogAction::Cancel;
            }
        });
    });
    if modal.should_close() && matches!(action, ExportDialogAction::None) {
        action = ExportDialogAction::Cancel;
    }
    action
}
