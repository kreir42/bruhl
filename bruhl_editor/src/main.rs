mod app;
mod doc;
mod import;

fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::from_default_env())
        .init();
    let native_options = eframe::NativeOptions {
        viewport: eframe::egui::ViewportBuilder::default()
            .with_inner_size([1920.0, 1080.0])
            .with_title(app::TITLE),
        renderer: eframe::Renderer::Wgpu,
        ..Default::default()
    };
    let path = std::env::args_os().nth(1).map(std::path::PathBuf::from); //a .bruhl file to open
    eframe::run_native(app::TITLE, native_options, Box::new(|cc| Ok(Box::new(app::EditorApp::new(cc, path)))))
        .map_err(|e| anyhow::anyhow!("eframe failed: {e}"))
}
