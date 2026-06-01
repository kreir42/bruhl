use crate::{
    editor::{Editor, Tool},
    input::{DEFAULT_SNAP_RADIUS_PX, DEFAULT_SNAP_RADIUS_RAD, SnapTarget, SphereHit, cursor_to_sphere, pixel_radius_to_rad, resolve_snap},
    render::{
        ArcRenderResources, ArcRendererCallback, Camera, FacesRenderResources, FacesRendererCallback, GlobeRenderResources, GlobeRendererCallback,
        GraticuleRenderResources, GraticuleRendererCallback, VertexRenderResources, VertexRendererCallback, arcs, faces, globe::default_light_dir,
        vertices,
    },
    sphere::primitives::unit_to_lat_lon,
    ui,
};
use eframe::{egui, egui_wgpu};
use std::{f64::consts::FRAC_PI_2, sync::Arc};

const ZOOM_SENSITIVITY: f64 = 0.0015;
const MIN_DISTANCE: f64 = 1.15;
const MAX_DISTANCE: f64 = 5.0;
const PITCH_LIMIT: f64 = FRAC_PI_2 - 0.01; //to avoid gimbal flip
const GRATICULE_COLOR: [f32; 4] = [0.75, 0.88, 1.0, 0.35];
const FACE_HIGHLIGHT_COLOR: [f32; 4] = [1.0, 0.9, 0.45, 0.28]; //translucent tint over the picked face

pub struct GlobeTilerApp {
    editor: Editor,
    camera: Camera,
    last_hit: Option<SphereHit>,
    show_graticule: bool,
    //numbers of valid vertices currently uploaded to each static buffer
    arc_static_count: u32,
    vertex_static_count: u32,
}

impl GlobeTilerApp {
    pub fn new(cc: &eframe::CreationContext<'_>) -> Self {
        let wgpu = cc.wgpu_render_state.as_ref().expect("eframe was started without the wgpu backend");
        let mut renderer = wgpu.renderer.write();
        renderer
            .callback_resources
            .insert(Arc::new(GlobeRenderResources::new(&wgpu.device, wgpu.target_format)));
        renderer
            .callback_resources
            .insert(Arc::new(FacesRenderResources::new(&wgpu.device, wgpu.target_format)));
        renderer
            .callback_resources
            .insert(Arc::new(GraticuleRenderResources::new(&wgpu.device, wgpu.target_format)));
        renderer
            .callback_resources
            .insert(Arc::new(ArcRenderResources::new(&wgpu.device, wgpu.target_format)));
        renderer
            .callback_resources
            .insert(Arc::new(VertexRenderResources::new(&wgpu.device, wgpu.target_format)));
        drop(renderer);
        Self {
            editor: Editor::new(),
            camera: Camera::default(),
            last_hit: None,
            show_graticule: true,
            arc_static_count: 0,
            vertex_static_count: 0,
        }
    }

    //resolve what the cursor is currently snapped to, given the latest sphere hit and effective snap radius (radians)
    fn current_snap(&self, disable_snap: bool, snap_radius: f64) -> Option<SnapTarget> {
        let hit = self.last_hit?;
        if disable_snap {
            return Some(SnapTarget::Empty(hit.point));
        }
        Some(resolve_snap(
            &self.editor.graph,
            &self.editor.vertex_index,
            &self.editor.edge_index,
            hit.point,
            snap_radius,
        ))
    }
}

impl eframe::App for GlobeTilerApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        ui::handle_tool_shortcuts(ui.ctx(), &mut self.editor);
        ui::show_toolbar(ui, &mut self.editor);
        egui::Panel::bottom("status_bar").resizable(false).show_inside(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label("Globe Tiler");
                ui.separator();
                ui.checkbox(&mut self.show_graticule, "Graticule");
                ui.separator();
                let readout = match self.last_hit {
                    Some(hit) => {
                        let (lat, lon) = unit_to_lat_lon(hit.point);
                        format!("Cursor: {:>7.3}°, {:>8.3}°", lat.to_degrees(), lon.to_degrees())
                    }
                    None => "Cursor: off globe".to_owned(),
                };
                ui.monospace(readout);
                if self.editor.tool == Tool::Add && self.editor.add_previous().is_some() {
                    ui.separator();
                    ui.label("chaining: click to extend, Esc to end");
                }
            });
        });

        egui::CentralPanel::default().show_inside(ui, |ui| {
            let (response, painter) = ui.allocate_painter(ui.available_size(), egui::Sense::click_and_drag());
            let rect = response.rect;
            painter.rect_filled(rect, 0.0, egui::Color32::from_rgb(8, 10, 16)); //dark background
            //left-drag rotates the camera. scale so the surface point under the cursor roughly tracks it
            if response.dragged_by(egui::PointerButton::Primary) {
                let delta = response.drag_delta();
                let surface_dist = (self.camera.distance - 1.0).max(0.0);
                let rad_per_pixel = 2.0 * surface_dist * (self.camera.fov_y_rad * 0.5).tan() / rect.height() as f64;
                self.camera.yaw += delta.x as f64 * rad_per_pixel;
                self.camera.pitch += delta.y as f64 * rad_per_pixel;
                self.camera.pitch = self.camera.pitch.clamp(-PITCH_LIMIT, PITCH_LIMIT);
            }
            if response.hovered() {
                let scroll_y = ui.input(|i| i.smooth_scroll_delta.y) as f64;
                if scroll_y != 0.0 {
                    let factor = (-scroll_y * ZOOM_SENSITIVITY).exp();
                    self.camera.distance = (self.camera.distance * factor).clamp(MIN_DISTANCE, MAX_DISTANCE);
                }
            }
            let cursor = response.hover_pos();
            self.last_hit = cursor.and_then(|p| cursor_to_sphere(p, rect, &self.camera));
            //effective snap radius: the larger of the fixed radian tolerance and the pixel radius converted to radians at the cursor.
            //this snaps when within EITHER, so distant-but-on-screen-close targets snap when zoomed out, while the radian floor holds when zoomed in.
            let snap_radius = cursor
                .and_then(|p| pixel_radius_to_rad(p, rect, &self.camera, DEFAULT_SNAP_RADIUS_PX))
                .map_or(DEFAULT_SNAP_RADIUS_RAD, |px_rad| px_rad.max(DEFAULT_SNAP_RADIUS_RAD));
            //holding Ctrl while adding suppresses snapping, so a click lands exactly under the cursor; the Label tool always picks the raw point
            let disable_snap = (self.editor.tool == Tool::Add && ui.input(|i| i.modifiers.ctrl)) || self.editor.tool == Tool::Label;
            //a clean left-click drives the active tool; re-resolve afterwards so hover/preview reflect any edit
            let mut snap = self.current_snap(disable_snap, snap_radius);
            if response.clicked()
                && let Some(target) = snap
            {
                self.editor.on_click(target);
                snap = self.current_snap(disable_snap, snap_radius);
            }
            //hover highlight and add tool preview from the current snap target
            let (hovered_vertex, hovered_edge) = match snap {
                Some(SnapTarget::Vertex(v)) => (Some(v), None),
                Some(SnapTarget::Edge { id, .. }) => (None, Some(id)),
                _ => (None, None),
            };
            let preview = snap.and_then(|s| self.editor.preview(s));
            let ghost_vertex = preview.and_then(|p| p.ghost_vertex);
            let ghost_arc = preview.and_then(|p| p.ghost_arc);
            //rebuild the static geometry buffers only when the graph changed
            let dirty = self.editor.take_geometry_dirty();
            let arc_static_upload = dirty.then(|| arcs::build_static(&self.editor.graph));
            let vertex_static_upload = dirty.then(|| vertices::build_static(&self.editor.graph));
            if let Some(v) = &arc_static_upload {
                self.arc_static_count = v.len() as u32;
            }
            if let Some(v) = &vertex_static_upload {
                self.vertex_static_count = v.len() as u32;
            }
            let (face_points, face_cycles, face_selected) = faces::build_highlight(&self.editor.graph, self.editor.selected_face);
            let arc_overlay = arcs::build_overlay(&self.editor.graph, hovered_edge, ghost_arc);
            let vertex_overlay = vertices::build_overlay(&self.editor.graph, hovered_vertex, self.editor.selected, ghost_vertex);
            //camera-derived shared uniforms
            let aspect = if rect.height() > 0.0 {
                (rect.width() / rect.height()) as f64
            } else {
                1.0
            };
            let view_proj = self.camera.view_proj_f32(aspect);
            let eye = self.camera.eye_f32();
            let eye_dir = eye.normalize();
            let horizon = 1.0 / eye.length().max(1.001);
            let ppp = ui.ctx().pixels_per_point();
            let viewport = glam::Vec2::new(rect.width() * ppp, rect.height() * ppp);
            //globe first, then the face highlight, then graticule, edges, and vertex sprites on top
            painter.add(egui_wgpu::Callback::new_paint_callback(
                rect,
                GlobeRendererCallback {
                    view_proj,
                    light_dir: default_light_dir(&self.camera),
                },
            ));
            painter.add(egui_wgpu::Callback::new_paint_callback(
                rect,
                FacesRendererCallback {
                    view_proj,
                    eye_dir,
                    horizon,
                    highlight: FACE_HIGHLIGHT_COLOR,
                    selected: face_selected,
                    points: face_points,
                    cycles: face_cycles,
                },
            ));
            if self.show_graticule {
                painter.add(egui_wgpu::Callback::new_paint_callback(
                    rect,
                    GraticuleRendererCallback {
                        view_proj,
                        eye_dir,
                        eye_distance: eye.length(),
                        color: GRATICULE_COLOR,
                    },
                ));
            }
            painter.add(egui_wgpu::Callback::new_paint_callback(
                rect,
                ArcRendererCallback {
                    view_proj,
                    eye_dir,
                    horizon,
                    static_upload: arc_static_upload,
                    static_count: self.arc_static_count,
                    dynamic: arc_overlay,
                },
            ));
            painter.add(egui_wgpu::Callback::new_paint_callback(
                rect,
                VertexRendererCallback {
                    view_proj,
                    eye_dir,
                    horizon,
                    viewport,
                    static_upload: vertex_static_upload,
                    static_count: self.vertex_static_count,
                    dynamic: vertex_overlay,
                },
            ));
        });
    }
}
