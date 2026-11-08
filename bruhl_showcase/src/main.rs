use bruhl::{
    Area, AreaId, BackgroundFrame, Bruhl, Dash, DecodedImage, Edge, EdgeId, LineStyle, Map, MapBuilder, MapMode, MapView, OverlayArc, Overlays,
    Projection, Rect, Vertex, VertexId, View, Viewport, cursor_to_surface,
    geo::{lat_lon_to_unit, unit_to_lat_lon},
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
const SHOWCASE_NAMES: [&str; 4] = ["World map", "Regions", "Provinces", "Borders"];
const RECOLOR_PERIOD: f64 = 3.0; //seconds between random face recolours in showcase 2
const PAN_RATE: f64 = 0.15; //showcase 1 orbit/pan speed, radians of longitude per second
const PANEL_BG: egui::Color32 = egui::Color32::from_rgb(8, 10, 16); //dark fill behind each panel, shown where the globe silhouette doesn't cover
const VIEWS: [View; PANEL_COUNT] = [View::Globe, View::Flat(Projection::Equirectangular), View::Flat(Projection::Mercator)];
const VIEW_NAMES: [&str; PANEL_COUNT] = ["Globe", "Equirectangular", "Mercator"];
const PROVINCE_STEP_DEG: u32 = 5; //showcase 3 cell size; the rows between ±(90 - step) plus a cap on each pole
const PROBE_OFFSET: f64 = 2.5e-4; //area_at's nudge off a boundary edge: a quarter of bruhl's default feature size
const HOVERED_COLOR: [f32; 4] = [1.0, 0.8, 0.25, 0.9];
const NEIGHBOR_COLOR: [f32; 4] = [0.3, 0.7, 0.9, 0.6];
const HOVER_BORDER: LineStyle = LineStyle::solid([1.0, 0.45, 0.1, 1.0], 2.5);
const GRATICULE: LineStyle = LineStyle::dashed([1.0, 1.0, 1.0, 0.45], 1.0, Dash { on_px: 4.0, off_px: 4.0 });
//showcase 4: every province border thin, the 30-degree "country" borders thick, a dashed front line whose width pulses, and dashed great-circle routes drawn as overlays
const COUNTRY_DEG: u32 = 30;
const PROVINCE_BORDER: LineStyle = LineStyle::solid([0.05, 0.05, 0.08, 0.35], 0.75);
const COUNTRY_BORDER: LineStyle = LineStyle::solid([0.08, 0.06, 0.1, 1.0], 2.5);
const FRONT_COLOR: [f32; 4] = [0.85, 0.1, 0.1, 1.0];
const FRONT_DASH: Dash = Dash { on_px: 10.0, off_px: 5.0 };
const FRONT_MIN_LON_DEG: f64 = 150.0; //the front runs along the equator where |lon| >= this, across the antimeridian
const ROUTE: LineStyle = LineStyle::dashed([1.0, 0.85, 0.2, 1.0], 3.0, Dash { on_px: 12.0, off_px: 6.0 });
const ROUTES_DEG: [((f64, f64), (f64, f64)); 3] = [
    ((35.7, 139.7), (37.8, -122.4)),
    ((-33.9, 151.2), (21.3, -157.9)),
    ((61.2, -149.9), (-36.8, 174.8)),
];

//the renderer for all panels: one shared Bruhl (map, pipelines, baked faces, background pool), one MapMode styling them all this frame, one MapView per panel (the panels differ only in projection), and the frame's overlay arcs, shared by every panel
struct Showcase {
    core: Bruhl,
    mode: MapMode,
    views: Vec<MapView>,
    overlay: Vec<OverlayArc>,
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
        if let Some(Showcase { core, mode, views, overlay }) = callback_resources.get_mut::<Showcase>() {
            core.prepare(device, queue); //bakes the shared faces/texture once; cheap no-op on the later panels of the same frame
            if let Some(view) = views.get_mut(self.index) {
                let overlays = Overlays { arcs: overlay, points: &[] };
                view.prepare(core, mode, device, queue, self.viewport_px, overlays);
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

//build showcase 2's static map: a grid of disjoint lat/lon quads, each its own area. they don't share edges (faces bake per-area; adjacency is unused here), so each quad is four vertices + four edges + one cycle. returns the map and the list of face tags to colour
fn build_polyarea_map() -> (Map, Vec<u64>) {
    let lon_edges = [-120.0_f64, -60.0, 0.0, 60.0, 120.0]; //away from the antimeridian
    let lat_edges = [-60.0_f64, -20.0, 20.0, 60.0];
    let inset = 5.0_f64; //degrees trimmed off each cell edge, leaving gaps between regions
    let mut builder = MapBuilder::default();
    let mut tags = Vec::new();
    let mut edge_tag = 1000_u64;
    let mut area_tag = 1_u64;
    for li in 0..lat_edges.len() - 1 {
        for lj in 0..lon_edges.len() - 1 {
            let lat0 = (lat_edges[li] + inset).to_radians();
            let lat1 = (lat_edges[li + 1] - inset).to_radians();
            let lon0 = (lon_edges[lj] + inset).to_radians();
            let lon1 = (lon_edges[lj + 1] - inset).to_radians();
            let base = builder.vertices.len() as u32;
            //SW, SE, NE, NW at base + 0..4
            for (i, pos) in quad_corners(lat0, lat1, lon0, lon1).into_iter().enumerate() {
                builder.vertices.push(Vertex {
                    pos,
                    tag: base as u64 + i as u64,
                });
            }
            let first_edge = builder.edges.len() as u32;
            //SW -> SE -> NE -> NW -> SW
            for k in 0..4 {
                builder.edges.push(Edge {
                    v0: VertexId(base + k),
                    v1: VertexId(base + (k + 1) % 4),
                    tag: edge_tag + k as u64,
                });
            }
            edge_tag += 4;
            builder.areas.push(Area {
                cycles: vec![(first_edge..first_edge + 4).map(|e| (EdgeId(e), false)).collect()],
                tag: area_tag,
            });
            tags.push(area_tag);
            area_tag += 1;
        }
    }
    (builder.build(), tags)
}

//build showcase 3's static map: a partition of the whole sphere into lat/lon provinces with shared edges, plus one cap around each pole, so every edge has a province on both sides. tags are the dense ids here, since nothing else names them
fn build_province_map() -> Map {
    let step = PROVINCE_STEP_DEG;
    let rows = 180 / step - 2; //province rows between the polar caps
    let cols = 360 / step;
    let vertex_at = |r: u32, c: u32| VertexId(r * cols + c % cols);
    let eastward = |r: u32, c: u32| EdgeId(r * 2 * cols + c % cols); //along row r's southern line, leaving column c
    let northward = |r: u32, c: u32| EdgeId(r * 2 * cols + cols + c % cols); //up column c's western line, leaving row r
    let mut builder = MapBuilder::default();
    for r in 0..=rows {
        for c in 0..cols {
            builder.vertices.push(Vertex {
                pos: lat_lon_to_unit(((r * step + step) as f64 - 90.0).to_radians(), ((c * step) as f64 - 180.0).to_radians()),
                tag: vertex_at(r, c).0 as u64,
            });
        }
    }
    for r in 0..=rows {
        for c in 0..cols {
            builder.edges.push(Edge {
                v0: vertex_at(r, c),
                v1: vertex_at(r, c + 1),
                tag: eastward(r, c).0 as u64,
            });
        }
        if r < rows {
            for c in 0..cols {
                builder.edges.push(Edge {
                    v0: vertex_at(r, c),
                    v1: vertex_at(r + 1, c),
                    tag: northward(r, c).0 as u64,
                });
            }
        }
    }
    for r in 0..rows {
        for c in 0..cols {
            builder.areas.push(Area {
                cycles: vec![vec![
                    (eastward(r, c), false),
                    (northward(r, c + 1), false),
                    (eastward(r + 1, c), true),
                    (northward(r, c), true),
                ]],
                tag: builder.areas.len() as u64,
            });
        }
    }
    //the polar caps, walked with the pole on the left
    builder.areas.push(Area {
        cycles: vec![(0..cols).rev().map(|c| (eastward(0, c), true)).collect()],
        tag: builder.areas.len() as u64,
    });
    builder.areas.push(Area {
        cycles: vec![(0..cols).map(|c| (eastward(rows, c), false)).collect()],
        tag: builder.areas.len() as u64,
    });
    builder.build()
}

//showcase 3's per-frame styling for a hovered province: it and its neighbours filled, the borders it shares picked out. every lookup is a table the Map derived at build time
fn province_highlight(map: &Map, hovered: Option<AreaId>) -> (HashMap<u64, [f32; 4]>, HashMap<u64, LineStyle>) {
    let (mut faces, mut arcs) = (HashMap::new(), HashMap::new());
    if let Some(area) = hovered {
        faces.insert(map.area_tag(area), HOVERED_COLOR);
        for &neighbor in map.neighbors(area) {
            faces.insert(map.area_tag(neighbor), NEIGHBOR_COLOR);
            for &edge in map.border_edges(area, neighbor) {
                arcs.insert(map.edge_tag(edge), HOVER_BORDER);
            }
        }
    }
    (faces, arcs)
}

//showcase 4's "country" of a province: the COUNTRY_DEG block it sits in, with each polar cap a country of its own
fn country_of(area: AreaId) -> u32 {
    let step = PROVINCE_STEP_DEG;
    let (rows, cols) = (180 / step - 2, 360 / step);
    if area.0 >= rows * cols {
        return u32::MAX - (area.0 - rows * cols);
    }
    let (r, c) = (area.0 / cols, area.0 % cols);
    (r * step + step) / COUNTRY_DEG * 100 + c * step / COUNTRY_DEG
}

//showcase 4's static styling: each province filled in its country's colour, the edges whose two sides lie in different countries styled as country borders, and the front line's edges, restyled every frame
struct CountryStyles {
    faces: HashMap<u64, [f32; 4]>,
    borders: HashMap<u64, LineStyle>,
    front_line: Vec<u64>,
}

fn country_styles(map: &Map) -> CountryStyles {
    let faces = (0..map.areas().len() as u32)
        .map(|a| {
            let mut rng = Rng((country_of(AreaId(a)) as u64).wrapping_mul(0x9e3779b97f4a7c15) | 1);
            for _ in 0..2 {
                rng.next_u64(); //decorrelate neighbouring seeds
            }
            let color = [0.35 + 0.5 * rng.unit(), 0.35 + 0.5 * rng.unit(), 0.35 + 0.5 * rng.unit(), 1.0];
            (map.area_tag(AreaId(a)), color)
        })
        .collect();
    let mut borders = HashMap::new();
    let mut front = Vec::new();
    for (i, edge) in map.edges().iter().enumerate() {
        let id = EdgeId(i as u32);
        let sides = map.edge_sides(id);
        if let (Some(left), Some(right)) = (sides.left, sides.right)
            && country_of(left) != country_of(right)
        {
            borders.insert(map.edge_tag(id), COUNTRY_BORDER);
        }
        let ends = [edge.v0, edge.v1].map(|v| unit_to_lat_lon(map.vertices()[v.index()].pos));
        if ends
            .iter()
            .all(|&(lat, lon)| lat.abs() < 1e-9 && lon.abs().to_degrees() >= FRONT_MIN_LON_DEG - 1e-9)
        {
            front.push(map.edge_tag(id));
        }
    }
    CountryStyles {
        faces,
        borders,
        front_line: front,
    }
}

//showcase 4's routes as overlay arcs: a great circle per pair, cut in two so neither half is antipodal-ambiguous
fn route_arcs() -> Vec<OverlayArc> {
    let unit = |(lat, lon): (f64, f64)| lat_lon_to_unit(lat.to_radians(), lon.to_radians());
    ROUTES_DEG
        .iter()
        .flat_map(|&(a, b)| {
            let (a, b) = (unit(a), unit(b));
            let mid = (a + b).normalize();
            [OverlayArc { a, b: mid, style: ROUTE }, OverlayArc { a: mid, b, style: ROUTE }]
        })
        .collect()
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
    empty_map: Arc<Map>,    //showcase 1: just the world-map background
    poly_map: Arc<Map>,     //showcase 2: the coloured regions
    province_map: Arc<Map>, //showcase 3: the hoverable provinces
    face_tags: Vec<u64>,
    face_colors: HashMap<u64, [f32; 4]>,
    countries: CountryStyles, //showcase 4's static styling
    routes: Vec<OverlayArc>,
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
                overlay: Vec::new(),
            });
        }
        let (poly_map, face_tags) = build_polyarea_map();
        let province_map = build_province_map();
        let countries = country_styles(&province_map);
        let mut rng = Rng::from_time();
        let face_colors = random_face_colors(&face_tags, &mut rng);
        Self {
            render_state: wgpu,
            current: 0,
            start: Instant::now(),
            last_recolor: Instant::now(),
            rng,
            world_map: Arc::new(decode_world_map()),
            empty_map: Arc::new(Map::default()),
            poly_map: Arc::new(poly_map),
            province_map: Arc::new(province_map),
            face_tags,
            face_colors,
            countries,
            routes: route_arcs(),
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
        match self.current {
            0 => (0.35, self.start.elapsed().as_secs_f64() * PAN_RATE, 1.6),
            3 => (0.2, std::f64::consts::PI, 1.8), //centred on the antimeridian
            _ => (0.0, 0.0, 2.8),
        }
    }

    //the bottom control bar
    fn show_controls(&mut self, ui: &mut egui::Ui) {
        egui::Panel::bottom("controls").resizable(false).show_inside(ui, |ui| {
            ui.add_space(4.0);
            ui.horizontal(|ui| {
                ui.add_space(((ui.available_width() - 220.0) * 0.5).max(0.0)); //roughly centre the trio
                if ui.button("◀").clicked() && self.current > 0 {
                    self.current -= 1;
                }
                ui.label(format!("{}/{}: {}", self.current + 1, SHOWCASE_NAMES.len(), SHOWCASE_NAMES[self.current]));
                if ui.button("▶").clicked() && self.current + 1 < SHOWCASE_NAMES.len() {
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
            let (response, painter) = ui.allocate_painter(ui.available_size(), egui::Sense::hover());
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
            let viewports: [Viewport; PANEL_COUNT] = std::array::from_fn(|i| {
                let mut vp = Viewport {
                    view: VIEWS[i],
                    ..Viewport::default()
                };
                vp.set_anchor(lat, lon, span);
                vp.clamp(aspect);
                vp
            });
            //showcase 3: find the province under the cursor, in whichever panel it is over
            let mut query_readout = None;
            let mut hovered = None;
            if self.current == 2
                && let Some(cursor) = response.hover_pos()
                && let Some(panel) = sub_rects.iter().position(|r| r.contains(cursor))
            {
                let panel_rect = Rect {
                    min: glam::Vec2::new(sub_rects[panel].min.x, sub_rects[panel].min.y),
                    size: glam::Vec2::new(sub_rects[panel].width(), sub_rects[panel].height()),
                };
                if let Some(hit) = cursor_to_surface(glam::Vec2::new(cursor.x, cursor.y), panel_rect, &viewports[panel]) {
                    let started = Instant::now();
                    hovered = self.province_map.area_at(hit.point, PROBE_OFFSET);
                    let query_time = started.elapsed();
                    query_readout = hovered.map(|area| {
                        format!(
                            "province {}: {} neighbours, {} border edges, found in {:.1} µs among {} provinces",
                            self.province_map.area_tag(area),
                            self.province_map.neighbors(area).len(),
                            self.province_map
                                .neighbors(area)
                                .iter()
                                .map(|&n| self.province_map.border_edges(area, n).len())
                                .sum::<usize>(),
                            query_time.as_secs_f64() * 1e6,
                            self.province_map.areas().len(),
                        )
                    });
                }
            }
            //push the retained draw state before queuing the callbacks. the map lives on the shared core; what to show (background choice, face colours) lives on the mode; only the per-view camera differs across panels
            let mut renderer = self.render_state.renderer.write();
            if let Some(Showcase { core, mode, views, overlay }) = renderer.callback_resources.get_mut::<Showcase>() {
                core.set_background(BG_ID, self.world_map_frame()); //the static world map; sync dedups by Arc identity, so this re-uploads nothing
                mode.set_graticule(None);
                mode.set_arc_style(LineStyle::solid([0.78, 0.84, 0.92, 1.0], 1.0));
                overlay.clear();
                match self.current {
                    0 => {
                        core.set_map(self.empty_map.clone());
                        mode.set_background(Some(BG_ID));
                        mode.set_graticule(Some(GRATICULE));
                        mode.set_face_overrides(HashMap::new());
                        mode.set_arc_overrides(HashMap::new());
                    }
                    1 => {
                        core.set_map(self.poly_map.clone());
                        mode.set_background(None);
                        mode.set_face_overrides(self.face_colors.clone());
                        mode.set_arc_overrides(HashMap::new());
                    }
                    2 => {
                        core.set_map(self.province_map.clone());
                        mode.set_background(None);
                        let (faces, arcs) = province_highlight(&self.province_map, hovered);
                        mode.set_face_overrides(faces);
                        mode.set_arc_overrides(arcs);
                    }
                    _ => {
                        core.set_map(self.province_map.clone());
                        mode.set_background(None);
                        mode.set_face_overrides(self.countries.faces.clone());
                        mode.set_arc_style(PROVINCE_BORDER);
                        //restyling the front line every frame rewrites the edges' styles in place; nothing is re-tessellated
                        let pulse = 3.0 + 1.5 * (self.start.elapsed().as_secs_f32() * 3.0).sin();
                        let mut borders = self.countries.borders.clone();
                        for &tag in &self.countries.front_line {
                            borders.insert(tag, LineStyle::dashed(FRONT_COLOR, pulse, FRONT_DASH));
                        }
                        mode.set_arc_overrides(borders);
                        overlay.extend_from_slice(&self.routes);
                    }
                }
                for (view, &vp) in views.iter_mut().zip(&viewports) {
                    view.set_viewport(vp);
                    view.set_pixels_per_point(ppp);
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
            if self.current == 2 {
                painter.text(
                    egui::pos2(rect.center().x, rect.max.y - 8.0),
                    egui::Align2::CENTER_BOTTOM,
                    query_readout.as_deref().unwrap_or("hover a province"),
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
    use bruhl::geo::point_in_spherical_polygon_eps;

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

    //the built map has one area per grid cell, each a single 4-edge cycle that survives the build (i.e. none is dropped as a filament)
    #[test]
    fn polyarea_map_builds_one_quad_face_per_cell() {
        let (map, tags) = build_polyarea_map();
        assert_eq!(map.areas().len(), 12, "3 lat bands x 4 lon bands");
        assert_eq!(tags.len(), 12);
        assert!(map.areas().iter().all(|a| a.cycles.len() == 1 && a.cycles[0].len() == 4));
    }

    //the provinces partition the sphere: every edge has a province on each side, and a province off the poles touches exactly its four grid neighbours
    #[test]
    fn province_map_partitions_the_sphere() {
        let map = build_province_map();
        let rows = 180 / PROVINCE_STEP_DEG - 2;
        let cols = 360 / PROVINCE_STEP_DEG;
        assert_eq!(map.areas().len(), (rows * cols + 2) as usize);
        for e in 0..map.edges().len() {
            let sides = map.edge_sides(EdgeId(e as u32));
            assert!(sides.left.is_some() && sides.right.is_some() && sides.left != sides.right, "edge {e}");
        }
        let middle = AreaId(rows / 2 * cols);
        assert_eq!(map.neighbors(middle).len(), 4);
        let north_cap = AreaId(map.areas().len() as u32 - 1);
        assert_eq!(map.neighbors(north_cap).len(), cols as usize, "a cap touches its whole row");
        assert_eq!(map.area_at(glam::DVec3::Y, PROBE_OFFSET), Some(north_cap));
    }

    //hovering highlights the province, its neighbours and only the borders the province itself has
    #[test]
    fn province_highlight_covers_the_hovered_neighbourhood() {
        let map = build_province_map();
        let (faces, arcs) = province_highlight(&map, None);
        assert!(faces.is_empty() && arcs.is_empty());
        let area = map
            .area_at(lat_lon_to_unit(0.02, 0.02), PROBE_OFFSET)
            .expect("the provinces cover the sphere");
        let (faces, arcs) = province_highlight(&map, Some(area));
        assert_eq!(faces.len(), 5);
        assert_eq!(faces[&map.area_tag(area)], HOVERED_COLOR);
        assert_eq!(arcs.len(), 4);
    }

    //country borders are exactly the edges on the 30-degree grid (plus the polar caps' rims), and the front line is the equator's edges beyond FRONT_MIN_LON_DEG on both sides of the antimeridian
    #[test]
    fn country_styles_pick_out_the_coarse_grid_and_the_front() {
        let map = build_province_map();
        let CountryStyles {
            faces,
            borders,
            front_line: front,
        } = country_styles(&map);
        assert_eq!(faces.len(), map.areas().len());
        let cols = (360 / PROVINCE_STEP_DEG) as usize;
        let meridians = (360 / COUNTRY_DEG) as usize * (180 / PROVINCE_STEP_DEG - 2) as usize;
        let parallels = (180 / COUNTRY_DEG - 1) as usize * cols + 2 * cols; //interior 30-degree parallels, plus the two cap rims
        assert_eq!(borders.len(), meridians + parallels);
        let span = (180.0 - FRONT_MIN_LON_DEG) / PROVINCE_STEP_DEG as f64;
        assert_eq!(front.len(), 2 * span as usize);
        assert!(front.iter().all(|t| borders.contains_key(t)), "the front runs along a country border");
    }
}
