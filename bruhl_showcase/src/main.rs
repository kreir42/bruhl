use bruhl::{
    BackgroundFrame, Bruhl, DecodedImage, MapMode, MapView, Overlays, PolyArea, Projection, Scene, TopoEdge, View, Viewport, lat_lon_to_unit,
};
use eframe::{egui, egui_wgpu, wgpu};
use egui_wgpu::{CallbackResources, CallbackTrait, ScreenDescriptor};
use std::{
    collections::HashMap,
    f64::consts::FRAC_PI_2,
    sync::Arc,
    time::{Instant, SystemTime, UNIX_EPOCH},
};

const PANEL_COUNT: usize = 3;
const SHOWCASE_COUNT: usize = 2;
const RECOLOR_PERIOD: f64 = 3.0; //seconds between random face recolours in showcase 2
const PAN_RATE: f64 = 0.15; //showcase 1 orbit/pan speed, radians of longitude per second
const PANEL_BG: egui::Color32 = egui::Color32::from_rgb(8, 10, 16); //dark fill behind each panel, shown where the globe silhouette doesn't cover
const VIEWS: [View; PANEL_COUNT] = [View::Globe, View::Flat(Projection::Equirectangular), View::Flat(Projection::Mercator)];
const VIEW_NAMES: [&str; PANEL_COUNT] = ["Globe", "Equirectangular", "Mercator"];

//the renderer for all panels: one shared Bruhl (scene, pipelines, baked faces, background pool), one MapMode styling them all this frame, and one MapView per panel (the panels differ only in projection)
struct Showcase {
    core: Bruhl,
    mode: MapMode,
    views: Vec<MapView>,
}

const BG_ID: u32 = 0; //the world-map slot in the Bruhl background pool

//per-frame callback for one panel
struct ShowcaseShim {
    index: usize,
    viewport_px: glam::Vec2,
}

impl CallbackTrait for ShowcaseShim {
    fn prepare(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        _screen_descriptor: &ScreenDescriptor,
        _egui_encoder: &mut wgpu::CommandEncoder,
        callback_resources: &mut CallbackResources,
    ) -> Vec<wgpu::CommandBuffer> {
        if let Some(Showcase { core, mode, views }) = callback_resources.get_mut::<Showcase>() {
            core.prepare(device, queue); //bakes the shared faces/texture once; cheap no-op on the later panels of the same frame
            if let Some(view) = views.get_mut(self.index) {
                view.prepare(core, mode, device, queue, self.viewport_px, Overlays::default()); //no ephemeral overlays in the showcase
            }
        }
        Vec::new()
    }

    fn paint(&self, _info: egui::PaintCallbackInfo, render_pass: &mut wgpu::RenderPass<'static>, callback_resources: &CallbackResources) {
        if let Some(showcase) = callback_resources.get::<Showcase>()
            && let Some(view) = showcase.views.get(self.index)
        {
            view.paint(&showcase.core, render_pass);
        }
    }
}

struct Rng(u64); //a tiny xorshift64 PRNG, seeded from the wall clock. avoids pulling in the rand crate
impl Rng {
    fn from_time() -> Self {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0x9e3779b97f4a7c15);
        Self(nanos | 1) //a non-zero state
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    //return a float in [0, 1)
    fn unit(&mut self) -> f32 {
        (self.next_u64() >> 11) as f32 / (1u64 << 53) as f32
    }
}

//return a random opaque colour per face tag, biased away from black so every region stays visible
fn random_face_colors(tags: &[u64], rng: &mut Rng) -> HashMap<u64, [f32; 4]> {
    tags.iter()
        .map(|&t| (t, [0.25 + 0.7 * rng.unit(), 0.25 + 0.7 * rng.unit(), 0.25 + 0.7 * rng.unit(), 1.0]))
        .collect()
}

//return the four corners of a lat/lon quad, ordered CCW seen from outside the sphere (interior on the left): SW, SE, NE, NW
fn quad_corners(lat0: f64, lat1: f64, lon0: f64, lon1: f64) -> [glam::DVec3; 4] {
    [
        lat_lon_to_unit(lat0, lon0), //SW
        lat_lon_to_unit(lat0, lon1), //SE
        lat_lon_to_unit(lat1, lon1), //NE
        lat_lon_to_unit(lat1, lon0), //NW
    ]
}

//build showcase 2's static scene: a grid of disjoint lat/lon quads, each its own polyarea. they don't share edges (faces bake per-polyarea; adjacency is unused here), so each quad is four vertices + four edges + one cycle. returns the scene and the list of face tags to colour
fn build_polyarea_scene() -> (Scene, Vec<u64>) {
    let lon_edges = [-120.0_f64, -60.0, 0.0, 60.0, 120.0]; //away from the antimeridian
    let lat_edges = [-60.0_f64, -20.0, 20.0, 60.0];
    let inset = 5.0_f64; //degrees trimmed off each cell edge, leaving gaps between regions
    let mut vertices = Vec::new();
    let mut edges = Vec::new();
    let mut polyareas = Vec::new();
    let mut tags = Vec::new();
    let mut edge_tag = 1000_u64;
    let mut area_tag = 1_u64;
    for li in 0..lat_edges.len() - 1 {
        for lj in 0..lon_edges.len() - 1 {
            let lat0 = (lat_edges[li] + inset).to_radians();
            let lat1 = (lat_edges[li + 1] - inset).to_radians();
            let lon0 = (lon_edges[lj] + inset).to_radians();
            let lon1 = (lon_edges[lj + 1] - inset).to_radians();
            let base = vertices.len() as u32;
            vertices.extend(quad_corners(lat0, lat1, lon0, lon1)); //SW, SE, NE, NW at base + 0..4
            let e = edges.len() as u32;
            edges.push(TopoEdge {
                v0: base,
                v1: base + 1,
                tag: edge_tag,
            }); //SW -> SE
            edges.push(TopoEdge {
                v0: base + 1,
                v1: base + 2,
                tag: edge_tag + 1,
            }); //SE -> NE
            edges.push(TopoEdge {
                v0: base + 2,
                v1: base + 3,
                tag: edge_tag + 2,
            }); //NE -> NW
            edges.push(TopoEdge {
                v0: base + 3,
                v1: base,
                tag: edge_tag + 3,
            }); //NW -> SW
            edge_tag += 4;
            polyareas.push(PolyArea {
                cycles: vec![vec![(e, false), (e + 1, false), (e + 2, false), (e + 3, false)]],
                tag: area_tag,
            });
            tags.push(area_tag);
            area_tag += 1;
        }
    }
    let mut scene = Scene::new();
    scene.set_topology(vertices, edges, polyareas);
    (scene, tags)
}

//decode the embedded equirectangular world map once for the background pass
fn decode_world_map() -> DecodedImage {
    let img = image::load_from_memory(include_bytes!("../world_map.png"))
        .expect("embedded world_map.png decodes")
        .to_rgba8();
    let (width, height) = img.dimensions();
    DecodedImage {
        width,
        height,
        rgba: img.into_raw(),
    }
}

struct ShowcaseApp {
    render_state: egui_wgpu::RenderState, //handle to egui's renderer; reaches the Showcase (core + views) each frame
    current: usize,                       //active showcase, 0-based
    start: Instant,                       //animation clock
    last_recolor: Instant,
    rng: Rng,
    world_map: Arc<DecodedImage>,
    empty_scene: Arc<Scene>, //showcase 1: just the world-map background
    poly_scene: Arc<Scene>,  //showcase 2: the coloured regions
    face_tags: Vec<u64>,
    face_colors: HashMap<u64, [f32; 4]>,
}

impl ShowcaseApp {
    fn new(cc: &eframe::CreationContext<'_>) -> Self {
        let wgpu = cc.wgpu_render_state.clone().expect("eframe was started without the wgpu backend");
        {
            let mut renderer = wgpu.renderer.write();
            let core = Bruhl::new(&wgpu.device, wgpu.target_format);
            let views = (0..PANEL_COUNT).map(|_| MapView::new(&wgpu.device, &core)).collect();
            renderer.callback_resources.insert(Showcase {
                core,
                mode: MapMode::new(),
                views,
            });
        }
        let (poly_scene, face_tags) = build_polyarea_scene();
        let mut rng = Rng::from_time();
        let face_colors = random_face_colors(&face_tags, &mut rng);
        Self {
            render_state: wgpu,
            current: 0,
            start: Instant::now(),
            last_recolor: Instant::now(),
            rng,
            world_map: Arc::new(decode_world_map()),
            empty_scene: Arc::new(Scene::new()),
            poly_scene: Arc::new(poly_scene),
            face_tags,
            face_colors,
        }
    }

    //the world map covers the whole globe, equirectangular, no longitude offset
    fn world_map_frame(&self) -> BackgroundFrame {
        let top_lat = FRAC_PI_2 as f32;
        BackgroundFrame {
            top_lat,
            bottom_lat: -top_lat,
            lon_offset: 0.0,
            image: self.world_map.clone(),
            image_mode: View::Flat(Projection::Equirectangular).shader_mode(),
        }
    }

    //the shared screen-center anchor for this frame
    fn anchor(&self) -> (f64, f64, f64) {
        if self.current == 0 {
            let t = self.start.elapsed().as_secs_f64();
            (0.35, t * PAN_RATE, 1.6)
        } else {
            (0.0, 0.0, 2.8)
        }
    }

    //the bottom control bar
    fn show_controls(&mut self, ui: &mut egui::Ui) {
        egui::Panel::bottom("controls").resizable(false).show_inside(ui, |ui| {
            ui.add_space(4.0);
            ui.horizontal(|ui| {
                ui.add_space(((ui.available_width() - 120.0) * 0.5).max(0.0)); //roughly centre the trio
                if ui.button("◀").clicked() && self.current > 0 {
                    self.current -= 1;
                }
                ui.label(format!("{}/{}", self.current + 1, SHOWCASE_COUNT));
                if ui.button("▶").clicked() && self.current + 1 < SHOWCASE_COUNT {
                    self.current += 1;
                }
            });
            ui.add_space(4.0);
        });
    }
}

impl eframe::App for ShowcaseApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        ui.ctx().request_repaint(); //keep animating / ticking the recolour timer

        //every RECOLOR_PERIOD seconds, pick fresh random face colours
        if self.last_recolor.elapsed().as_secs_f64() >= RECOLOR_PERIOD {
            self.face_colors = random_face_colors(&self.face_tags, &mut self.rng);
            self.last_recolor = Instant::now();
        }

        //bottom control panel
        self.show_controls(ui);

        egui::CentralPanel::default().show_inside(ui, |ui| {
            let (_response, painter) = ui.allocate_painter(ui.available_size(), egui::Sense::hover());
            let rect = painter.clip_rect();
            let ppp = ui.ctx().pixels_per_point();
            //split the drawing surface into PANEL_COUNT equal columns with a thin gutter
            let gutter = 2.0;
            let col_w = (rect.width() - gutter * (PANEL_COUNT as f32 - 1.0)) / PANEL_COUNT as f32;
            let height = rect.height();
            let aspect = if height > 0.0 { (col_w / height) as f64 } else { 1.0 };
            let (lat, lon, span) = self.anchor();
            let sub_rects: Vec<egui::Rect> = (0..PANEL_COUNT)
                .map(|i| {
                    let x0 = rect.min.x + i as f32 * (col_w + gutter);
                    egui::Rect::from_min_size(egui::pos2(x0, rect.min.y), egui::vec2(col_w, height))
                })
                .collect();
            //push the retained draw state before queuing the callbacks. the scene lives on the shared core; what to show (background choice, face colours) lives on the mode; only the per-view camera differs across panels
            let mut renderer = self.render_state.renderer.write();
            if let Some(Showcase { core, mode, views }) = renderer.callback_resources.get_mut::<Showcase>() {
                core.set_background(BG_ID, self.world_map_frame()); //the static world map; sync dedups by Arc identity, so this re-uploads nothing
                if self.current == 0 {
                    core.set_scene(self.empty_scene.clone());
                    mode.set_background(Some(BG_ID));
                    mode.set_face_overrides(HashMap::new());
                } else {
                    core.set_scene(self.poly_scene.clone());
                    mode.set_background(None);
                    mode.set_face_overrides(self.face_colors.clone());
                }
                for (i, view) in views.iter_mut().enumerate() {
                    let mut vp = Viewport {
                        view: VIEWS[i],
                        ..Viewport::default()
                    };
                    vp.set_anchor(lat, lon, span);
                    vp.clamp(aspect);
                    view.set_viewport(vp);
                }
            }
            //draw each panel: dark fill, the bruhl callback scoped to the sub-rect, and a label
            for (i, &sub) in sub_rects.iter().enumerate() {
                painter.rect_filled(sub, 0.0, PANEL_BG);
                painter.add(egui_wgpu::Callback::new_paint_callback(
                    sub,
                    ShowcaseShim {
                        index: i,
                        viewport_px: glam::Vec2::new(sub.width() * ppp, sub.height() * ppp),
                    },
                ));
                painter.text(
                    egui::pos2(sub.center().x, sub.min.y + 8.0),
                    egui::Align2::CENTER_TOP,
                    VIEW_NAMES[i],
                    egui::FontId::proportional(14.0),
                    egui::Color32::from_white_alpha(200),
                );
            }
        });
    }
}

fn main() -> Result<(), eframe::Error> {
    let native_options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([1600.0, 700.0])
            .with_title("Bruhl Showcase"),
        renderer: eframe::Renderer::Wgpu,
        ..Default::default()
    };
    eframe::run_native("Bruhl Showcase", native_options, Box::new(|cc| Ok(Box::new(ShowcaseApp::new(cc)))))
}

#[cfg(test)]
mod tests {
    use super::*;
    use bruhl::point_in_spherical_polygon_eps;

    //the showcase-2 quads must be wound interior-on-the-left so bake_faces fills the small region, not the whole sphere. verify with the same predicate bruhl's outer-face detection uses: the quad's own centre is inside its ring, and its antipode (the far side) is outside
    #[test]
    fn quads_are_wound_interior_on_the_left() {
        let eps = 1e-9;
        let lat_bands: [(f64, f64); 3] = [(-55.0, -25.0), (-15.0, 15.0), (25.0, 55.0)];
        let lon_bands: [(f64, f64); 4] = [(-115.0, -65.0), (-55.0, -5.0), (5.0, 55.0), (65.0, 115.0)];
        for (lat0d, lat1d) in lat_bands {
            for (lon0d, lon1d) in lon_bands {
                let (lat0, lat1, lon0, lon1) = (lat0d.to_radians(), lat1d.to_radians(), lon0d.to_radians(), lon1d.to_radians());
                let ring = quad_corners(lat0, lat1, lon0, lon1);
                let center = lat_lon_to_unit((lat0 + lat1) * 0.5, (lon0 + lon1) * 0.5);
                assert!(
                    point_in_spherical_polygon_eps(center, &ring, eps),
                    "centre of quad {lat0d}..{lat1d}, {lon0d}..{lon1d} must be inside"
                );
                assert!(
                    !point_in_spherical_polygon_eps(-center, &ring, eps),
                    "antipode of quad {lat0d}..{lat1d}, {lon0d}..{lon1d} must be outside"
                );
            }
        }
    }

    //the built scene has one polyarea per grid cell, each a single 4-edge cycle that survives set_topology (i.e. none is dropped as a filament)
    #[test]
    fn scene_builds_one_quad_face_per_cell() {
        let (scene, tags) = build_polyarea_scene();
        assert_eq!(scene.polyareas().len(), 12, "3 lat bands x 4 lon bands");
        assert_eq!(tags.len(), 12);
        assert!(scene.polyareas().iter().all(|pa| pa.cycles.len() == 1 && pa.cycles[0].len() == 4));
    }
}
