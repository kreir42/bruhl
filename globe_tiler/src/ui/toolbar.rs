use bruhl_edit::{canvas, editor::Editor};
use eframe::egui;

//a File-menu entry the user picked this frame, handled by the app
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MenuAction {
    Load,
    Save,
    Export,
    SetBackground,
    Exit,
}

//top toolbar: a File drop-down on the left, undo and redo, then one selectable button per tool, the active one highlighted
pub fn show_toolbar(ui: &mut egui::Ui, editor: &mut Editor) -> Option<MenuAction> {
    let mut action = None;
    egui::Panel::top("toolbar").resizable(false).show_inside(ui, |ui| {
        ui.horizontal(|ui| {
            ui.menu_button("File", |ui| {
                if ui.button("Load…").clicked() {
                    action = Some(MenuAction::Load);
                    ui.close();
                }
                if ui.button("Save…").clicked() {
                    action = Some(MenuAction::Save);
                    ui.close();
                }
                if ui.button("Export…").clicked() {
                    action = Some(MenuAction::Export);
                    ui.close();
                }
                if cfg!(not(target_arch = "wasm32")) {
                    //a browser tab is closed by the browser
                    ui.separator();
                    if ui.button("Exit").clicked() {
                        action = Some(MenuAction::Exit);
                        ui.close();
                    }
                }
            });
            ui.separator();
            canvas::undo_buttons(ui, editor);
            ui.separator();
            canvas::tool_buttons(ui, editor, &canvas::TOOLS, "Label");
        });
    });
    action
}
