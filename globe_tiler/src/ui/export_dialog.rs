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
    pub emit_labels: bool,       //carry each feature's label name in a property; off omits the label property entirely
    pub label_property: String,  //the feature property key carrying the label
    pub limit_precision: bool,   //round exported coordinates to a fixed number of decimal places
    pub precision_digits: u8,    //decimal places kept when limit_precision is set
    pub quantize: bool,          //encode arcs as integer deltas with a top-level transform (TopoJSON only; mutually exclusive with limit_precision)
    pub quantize_steps: u32,     //grid steps per axis when quantize is set
    pub spherical_winding: bool, //keep each ring's orientation on the sphere instead of rewinding it on the flat map (TopoJSON only)
    pub cut_antimeridian: bool,  //split rings at the antimeridian/poles per RFC 7946 (GeoJSON only; not yet supported for TopoJSON)
    pub pretty: bool,            //pretty-print the JSON with indentation, vs compact single-line
    pub include_unlabeled: bool, //export unlabeled faces as features with a null label
    pub merge_same_labels: bool, //export labels sharing a name as one feature
}

impl Default for ExportDialog {
    fn default() -> Self {
        Self {
            format: ExportFormat::GeoJson,
            densify: false,
            max_dev_deg: 0.5,
            emit_labels: true,
            label_property: "label".to_string(),
            limit_precision: false,
            precision_digits: 6,
            quantize: false,
            quantize_steps: 100_000,
            spherical_winding: false,
            cut_antimeridian: true,
            pretty: true,
            include_unlabeled: true,
            merge_same_labels: true,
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
        ui.checkbox(&mut dialog.merge_same_labels, "Merge same-named labels")
            .on_hover_text("Export labels sharing a name as one feature, e.g. a country and its islands; uncheck for one feature per label");
        //antimeridian cutting; TODO TopoJSON
        let cut_enabled = dialog.format == ExportFormat::GeoJson;
        ui.add_enabled(cut_enabled, egui::Checkbox::new(&mut dialog.cut_antimeridian, "Cut at antimeridian"))
            .on_hover_text(if cut_enabled {
                "Split rings crossing the antimeridian or poles per RFC 7946"
            } else {
                "Not yet supported for TopoJSON; rings are projected as-is"
            });
        let spherical_enabled = dialog.format == ExportFormat::TopoJson;
        ui.add_enabled(spherical_enabled, egui::Checkbox::new(&mut dialog.spherical_winding, "Keep spherical winding"))
            .on_hover_text(if spherical_enabled {
                "Keep each ring's orientation on the sphere (interior on the left) instead of rewinding it on the flat lon/lat map. Exact for faces containing a pole, crossing the antimeridian or wrapping most of the sphere, which flat winding gets wrong; without densifying, precision limits or quantization the file is lossless"
            } else {
                "TopoJSON only"
            });
        ui.checkbox(&mut dialog.densify, "Densify arcs");
        ui.horizontal(|ui| {
            ui.add_enabled(
                dialog.densify,
                egui::DragValue::new(&mut dialog.max_dev_deg).range(0.01..=10.0).speed(0.01).suffix("°"),
            );
            ui.label("Max deviation");
        });
        ui.checkbox(&mut dialog.emit_labels, "Emit labels")
            .on_hover_text("Carry each feature's label name in a property; uncheck to omit the label property entirely");
        ui.horizontal(|ui| {
            ui.label("Label property");
            ui.add_enabled(dialog.emit_labels, egui::TextEdit::singleline(&mut dialog.label_property));
        });
        //precision rounding and quantization are mutually exclusive coordinate-fidelity reducers: enabling one clears the other
        if ui.checkbox(&mut dialog.limit_precision, "Limit coordinate precision").changed() && dialog.limit_precision {
            dialog.quantize = false;
        }
        ui.horizontal(|ui| {
            ui.add_enabled(dialog.limit_precision, egui::DragValue::new(&mut dialog.precision_digits).range(0..=15));
            ui.label("Decimal places");
        });
        //quantization; TopoJSON only (integer-delta arc encoding has no GeoJSON analog)
        let quantize_enabled = dialog.format == ExportFormat::TopoJson;
        let quantize_resp = ui
            .add_enabled(quantize_enabled, egui::Checkbox::new(&mut dialog.quantize, "Quantize coordinates"))
            .on_hover_text(if quantize_enabled {
                "Encode arcs as integer deltas with a top-level transform (TopoJSON size reduction; lossy)"
            } else {
                "TopoJSON only"
            });
        if quantize_resp.changed() && dialog.quantize {
            dialog.limit_precision = false;
        }
        ui.horizontal(|ui| {
            ui.add_enabled(
                quantize_enabled && dialog.quantize,
                egui::DragValue::new(&mut dialog.quantize_steps).range(2..=1_000_000_000).speed(1000.0),
            );
            ui.label("Quantization steps");
        });
        ui.checkbox(&mut dialog.pretty, "Pretty-print")
            .on_hover_text("Indent the JSON for readability; uncheck for compact single-line output");
        ui.add_space(8.0);
        ui.horizontal(|ui| {
            let can_export = !dialog.emit_labels || !dialog.label_property.trim().is_empty();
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
