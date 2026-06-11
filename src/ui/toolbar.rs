use crate::editor::{Editor, Tool};
use eframe::egui;

const TOOLS: [Tool; 4] = [Tool::Add, Tool::Remove, Tool::Move, Tool::Label];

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
                ui.separator();
                if ui.button("Set Background Image…").clicked() {
                    action = Some(MenuAction::SetBackground);
                    ui.close();
                }
                ui.separator();
                if ui.button("Exit").clicked() {
                    action = Some(MenuAction::Exit);
                    ui.close();
                }
            });
            ui.separator();
            for tool in TOOLS {
                let shortcut = tool.name().chars().next().unwrap_or(' ');
                let label = format!("{} ({shortcut})", tool.name());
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

//single-key mode switches A/R/M/L and Esc to end an Add chain or cancel a Move drag
pub fn handle_tool_shortcuts(ctx: &egui::Context, editor: &mut Editor) {
    if ctx.egui_wants_keyboard_input() {
        return;
    }
    ctx.input(|i| {
        if i.key_pressed(egui::Key::A) {
            editor.set_tool(Tool::Add);
        }
        if i.key_pressed(egui::Key::R) {
            editor.set_tool(Tool::Remove);
        }
        if i.key_pressed(egui::Key::M) {
            editor.set_tool(Tool::Move);
        }
        if i.key_pressed(egui::Key::L) {
            editor.set_tool(Tool::Label);
        }
        if i.key_pressed(egui::Key::Escape) {
            editor.escape();
        }
    });
}
