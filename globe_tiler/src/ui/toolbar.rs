use crate::editor::{Editor, Tool};
use eframe::egui;

const TOOLS: [Tool; 4] = [Tool::Add, Tool::Remove, Tool::Move, Tool::Label];

//the single key that switches to a tool, both bound in handle_tool_shortcuts and shown on its toolbar button
fn shortcut(tool: Tool) -> egui::Key {
    match tool {
        Tool::Add => egui::Key::A,
        Tool::Remove => egui::Key::R,
        Tool::Move => egui::Key::M,
        Tool::Label => egui::Key::L,
    }
}

//a File-menu entry the user picked this frame, handled by the app
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MenuAction {
    Load,
    Save,
    Export,
    SetBackground,
    Exit,
}

//top toolbar: a File drop-down on the left, then one selectable button per tool, the active one highlighted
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
            for tool in TOOLS {
                let label = format!("{} ({})", tool.name(), shortcut(tool).name());
                if ui.selectable_label(editor.tool == tool, label).clicked() {
                    editor.set_tool(tool);
                }
            }
            //remove-tool option: if selected, don't bridge a degree-2 vertex
            if editor.tool == Tool::Remove {
                ui.separator();
                ui.checkbox(&mut editor.always_cascade, "Always cascade");
            }
        });
    });
    action
}

//single-key tool switches (see shortcut) and Esc to end an Add chain or cancel a Move drag
pub fn handle_tool_shortcuts(ctx: &egui::Context, editor: &mut Editor) {
    if ctx.egui_wants_keyboard_input() {
        return;
    }
    ctx.input(|i| {
        for tool in TOOLS {
            if i.key_pressed(shortcut(tool)) {
                editor.set_tool(tool);
            }
        }
        if i.key_pressed(egui::Key::Escape) {
            editor.escape();
        }
    });
}
