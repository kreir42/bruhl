use crate::{
    input::{SphereHit, cursor_to_sphere},
    render::{Camera, GlobeRenderResources, GlobeRendererCallback, GraticuleRenderResources, GraticuleRendererCallback, globe::default_light_dir},
    sphere::primitives::unit_to_lat_lon,
};
use eframe::{egui, egui_wgpu};
use std::{f64::consts::FRAC_PI_2, sync::Arc};

const PIXELS_PER_RADIAN: f64 = 250.0;
const ZOOM_SENSITIVITY: f64 = 0.0015;
const MIN_DISTANCE: f64 = 1.05;
const MAX_DISTANCE: f64 = 50.0;
const PITCH_LIMIT: f64 = FRAC_PI_2 - 0.01; //to avoid gimbal flip
const GRATICULE_COLOR: [f32; 4] = [0.75, 0.88, 1.0, 0.35];

pub struct GlobeTilerApp {
    camera: Camera,
    last_hit: Option<SphereHit>,
    show_graticule: bool,
}

impl GlobeTilerApp {
    pub fn new(cc: &eframe::CreationContext<'_>) -> Self {
        let wgpu = cc.wgpu_render_state.as_ref().expect("eframe was started without the wgpu backend");
        let globe = Arc::new(GlobeRenderResources::new(&wgpu.device, wgpu.target_format));
        let graticule = Arc::new(GraticuleRenderResources::new(&wgpu.device, wgpu.target_format));
        let mut renderer = wgpu.renderer.write();
        renderer.callback_resources.insert(globe);
        renderer.callback_resources.insert(graticule);
        drop(renderer);
        Self {
            camera: Camera::default(),
            last_hit: None,
            show_graticule: true,
        }
    }
}

impl eframe::App for GlobeTilerApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        egui::Panel::bottom("status_bar").resizable(false).show_inside(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label("Globe Tiler");
                ui.separator();
                let readout = match self.last_hit {
                    Some(hit) => {
                        let (lat, lon) = unit_to_lat_lon(hit.point);
                        format!("Cursor: {:>7.3}°, {:>8.3}°", lat.to_degrees(), lon.to_degrees())
                    }
                    None => "Cursor: off globe".to_owned(),
                };
                ui.monospace(readout);
                ui.separator();
                ui.checkbox(&mut self.show_graticule, "Graticule");
            });
        });

        egui::CentralPanel::default().show_inside(ui, |ui| {
            let (response, painter) = ui.allocate_painter(ui.available_size(), egui::Sense::click_and_drag());
            let rect = response.rect;
            painter.rect_filled(rect, 0.0, egui::Color32::from_rgb(8, 10, 16)); //dark background
            //panning with dragging
            if response.dragged_by(egui::PointerButton::Primary) {
                let delta = response.drag_delta();
                self.camera.yaw += delta.x as f64 / PIXELS_PER_RADIAN;
                self.camera.pitch += delta.y as f64 / PIXELS_PER_RADIAN;
                self.camera.pitch = self.camera.pitch.clamp(-PITCH_LIMIT, PITCH_LIMIT);
            }
            if response.hovered() {
                //zooming with scroll
                let scroll_y = ui.input(|i| i.smooth_scroll_delta.y) as f64;
                if scroll_y != 0.0 {
                    let factor = (-scroll_y * ZOOM_SENSITIVITY).exp();
                    self.camera.distance = (self.camera.distance * factor).clamp(MIN_DISTANCE, MAX_DISTANCE);
                }
            }
            self.last_hit = response.hover_pos().and_then(|p| cursor_to_sphere(p, rect, &self.camera)); //ray-cast mouse over sphere for later display

            let aspect = if rect.height() > 0.0 {
                (rect.width() / rect.height()) as f64
            } else {
                1.0
            };
            let view_proj = self.camera.view_proj_f32(aspect); //projection matrix
            painter.add(egui_wgpu::Callback::new_paint_callback(
                rect,
                GlobeRendererCallback {
                    view_proj,
                    light_dir: default_light_dir(&self.camera),
                },
            ));
            if self.show_graticule {
                let eye = self.camera.eye_f32(); //camera position
                painter.add(egui_wgpu::Callback::new_paint_callback(
                    rect,
                    GraticuleRendererCallback {
                        view_proj,
                        eye_dir: eye.normalize(),
                        eye_distance: eye.length(),
                        color: GRATICULE_COLOR,
                    },
                ));
            }
        });
    }
}
