pub mod app;
pub mod editor;
pub mod input;
pub mod io;
pub mod render;
pub mod sphere;
pub mod topo;
pub mod ui;

use crate::app::GlobeTilerApp;
use anyhow::Result;

fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::from_default_env())
        .init();
    let native_options = eframe::NativeOptions {
        viewport: eframe::egui::ViewportBuilder::default()
            .with_inner_size([1920.0, 1080.0])
            .with_title("Globe Tiler"),
        renderer: eframe::Renderer::Wgpu,
        ..Default::default()
    };
    eframe::run_native("Globe Tiler", native_options, Box::new(|cc| Ok(Box::new(GlobeTilerApp::new(cc)))))
        .map_err(|e| anyhow::anyhow!("eframe failed: {e}"))
}
