pub mod app;
pub mod editor;
pub mod input;
pub mod io;
pub mod scene;
pub mod sphere;
pub mod topo;
pub mod ui;

use crate::app::GlobeTilerApp;

#[cfg(not(target_arch = "wasm32"))]
fn main() -> anyhow::Result<()> {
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

//the browser build, started by index.html: runs in its canvas, and replaces its loading text with the error when eframe fails to start
#[cfg(target_arch = "wasm32")]
fn main() {
    use eframe::{egui_wgpu, wasm_bindgen::JsCast, web_sys, wgpu};
    eframe::WebLogger::init(log::LevelFilter::Info).ok(); //tracing's events reach the console through its log feature
    //WebGPU only: the faces pass reads storage buffers, which WebGL2 lacks
    let mut setup = egui_wgpu::WgpuSetupCreateNew::without_display_handle();
    setup.instance_descriptor.backends = wgpu::Backends::BROWSER_WEBGPU;
    let mut web_options = eframe::WebOptions::default();
    web_options.wgpu_options.wgpu_setup = egui_wgpu::WgpuSetup::CreateNew(setup);
    wasm_bindgen_futures::spawn_local(async {
        let document = web_sys::window().and_then(|w| w.document()).expect("no document");
        let canvas = document
            .get_element_by_id("globe_tiler")
            .expect("index.html has no #globe_tiler canvas")
            .unchecked_into::<web_sys::HtmlCanvasElement>();
        let started = eframe::WebRunner::new()
            .start(canvas, web_options, Box::new(|cc| Ok(Box::new(GlobeTilerApp::new(cc)))))
            .await;
        if let Some(status) = document.get_element_by_id("status") {
            match started {
                Ok(()) => status.remove(),
                Err(e) => {
                    log::error!("eframe failed to start: {e:?}");
                    status.set_inner_html(
                        "Globe Tiler could not start: it needs WebGPU, which this browser doesn't offer or has disabled.<br>\
                         Recent Chrome, Edge, Safari and Firefox (Windows, macOS) have it. The developer console has the details.",
                    );
                }
            }
        }
    });
}
