use bruhl::{
    Area, AreaId, BackgroundFrame, BorderClass, Bruhl, Dash, DecodedImage, Edge, EdgeId, HitTarget, IconId, LineStyle, Map, MapBuilder, MapMode,
    MapView, Marker, MarkerId, MarkerStyle, Markers, OverlayArc, Overlays, PathId, PickOptions, Projection, Rect, Vertex, VertexId, View, Viewport,
    geo::{lat_lon_to_unit, slerp, spherical_distance, unit_to_lat_lon},
};
use eframe::{egui, egui_wgpu, wgpu};
use egui_wgpu::{CallbackResources, CallbackTrait, ScreenDescriptor};
use glam::DVec3;
use std::{
    collections::VecDeque,
    f64::consts::FRAC_PI_2,
    sync::Arc,
    time::{Instant, SystemTime, UNIX_EPOCH},
};

const PANEL_COUNT: usize = 3;
const SHOWCASE_NAMES: [&str; 7] = [
    "World map",
    "Regions",
    "Provinces",
    "Borders",
    "Political map",
    "Moving armies",
    "Picking",
];
const TRANSPARENT: [f32; 4] = [0.0; 4];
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
//showcase 5: nations on the province grid trading border provinces every tick, over a sea that never changes hands
const NATIONS: usize = 24;
const POLITICAL_TICK: f64 = 1.0; //seconds between border shifts
const FLIPS_PER_TICK: usize = 60; //frontier provinces that change hands each tick
const WATER: u32 = u32::MAX; //the sea's group
const WATER_COLOR: [f32; 4] = [0.12, 0.22, 0.42, 1.0];
const NATION_BORDER: LineStyle = LineStyle::solid([0.05, 0.04, 0.06, 1.0], 2.0);
const PROVINCE_LINE: LineStyle = LineStyle::solid([0.05, 0.04, 0.06, 0.25], 0.5);
//showcase 6: armies of four factions marching along great-circle routes between scattered cities. each faction is its own Markers set, drawn over the cities' set; the Mercator panel is one faction's view, handed only the cities and that faction. every marker is an icon from the Bruhl's atlas (a tower per city, a shield per army, a star per general), white with a dark rim so its colour tints it
const FACTION_COLORS: [[f32; 4]; 4] = [
    [0.9, 0.2, 0.15, 1.0],
    [0.2, 0.45, 0.95, 1.0],
    [0.95, 0.8, 0.15, 1.0],
    [0.2, 0.75, 0.3, 1.0],
];
const ARMIES_PER_FACTION: usize = 75;
const CITIES: usize = 40;
const GENERAL_RADIUS: f32 = 6.0; //one army per faction, drawn over the rest of its set by its z
const CITY_COLOR: [f32; 4] = [0.95, 0.95, 0.9, 1.0];
const CITY_RADIUS: f32 = 4.0;
const CAPITAL_RADIUS: f32 = 6.5;
const ICON_SIDE: u32 = 40; //texels across each showcase icon: about the largest icon's size on a 2× display
const ARMY_ICON_RADIUS: f32 = 7.0;
const GENERAL_ICON_RADIUS: f32 = 11.0;
const CITY_ICON_RADIUS: f32 = 8.0;
const CAPITAL_ICON_RADIUS: f32 = 11.0;
const ROUTE_LEGS: usize = 3;
const ROUTE_DASH: Dash = Dash { on_px: 4.0, off_px: 3.0 };
const SCOUTED_FACTION: usize = 0; //the faction whose view the Mercator panel shows
const PICK_CITIES: usize = 30;
const PICK_ARMIES: usize = 24;
const HALO: MarkerStyle = MarkerStyle::disc([1.0, 1.0, 1.0, 0.18], 16.0);
const PICKED_MARKER: [f32; 4] = [1.0, 0.45, 0.1, 1.0];
const PICKED_ROUTE: LineStyle = LineStyle::solid([1.0, 0.45, 0.1, 1.0], 4.0);
const PICKED_AREA: [f32; 4] = [1.0, 0.9, 0.5, 1.0];

//the renderer for all panels: one shared Bruhl (map, pipelines, baked faces, background pool), one MapMode per showcase (each styled once, then written as its state changes; the bound one is modes[current]), one MapView per panel (the panels differ only in projection), the marker sets with which of them each panel draws this frame, in draw order, and the frame's overlay arcs, shared by every panel
struct Showcase {
    core: Bruhl,
    modes: Vec<MapMode>,
    current: usize,
    views: Vec<MapView>,
    markers: Vec<Markers>,
    shown: [Vec<usize>; PANEL_COUNT],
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
        if let Some(Showcase {
            core,
            modes,
            current,
            views,
            markers,
            shown,
            overlay,
        }) = callback_resources.get_mut::<Showcase>()
        {
            core.prepare(device, queue); //bakes the shared faces/texture once; cheap no-op on the later panels of the same frame
            if let Some(view) = views.get_mut(self.index) {
                let overlays = Overlays { arcs: overlay, points: &[] };
                let sets: Vec<&Markers> = shown[self.index].iter().map(|&i| &markers[i]).collect();
                view.prepare(core, &modes[*current], &sets, device, queue, self.viewport_px, overlays);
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

    //an index in 0..n
    fn below(&mut self, n: usize) -> usize {
        (self.next_u64() % n as u64) as usize
    }
}

//a random opaque colour per area, indexed by AreaId, biased away from black so every region stays visible
fn random_area_colors(count: usize, rng: &mut Rng) -> Vec<[f32; 4]> {
    (0..count)
        .map(|_| [0.25 + 0.7 * rng.unit(), 0.25 + 0.7 * rng.unit(), 0.25 + 0.7 * rng.unit(), 1.0])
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

//build showcase 2's static map: a grid of disjoint lat/lon quads, each its own area. they don't share edges (faces bake per-area; adjacency is unused here), so each quad is four vertices + four edges + one cycle, and every edge is OneSided, with no area outside it
fn build_polyarea_map() -> Map {
    let lon_edges = [-120.0_f64, -60.0, 0.0, 60.0, 120.0]; //away from the antimeridian
    let lat_edges = [-60.0_f64, -20.0, 20.0, 60.0];
    let inset = 5.0_f64; //degrees trimmed off each cell edge, leaving gaps between regions
    let mut builder = MapBuilder::default();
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
            area_tag += 1;
        }
    }
    builder.build()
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

//showcase 3's styling for a hovered province: it and its neighbours filled, the borders it shares picked out. every lookup is a table the Map derived at build time
fn province_highlight(map: &Map, area: AreaId) -> (Vec<(AreaId, [f32; 4])>, Vec<EdgeId>) {
    let mut areas = vec![(area, HOVERED_COLOR)];
    let mut edges = Vec::new();
    for &neighbor in map.neighbors(area) {
        areas.push((neighbor, NEIGHBOR_COLOR));
        edges.extend_from_slice(map.border_edges(area, neighbor));
    }
    (areas, edges)
}

//write a hovered province's highlight into the mode, or take it back out. only the handful of areas and edges around it change, so a view uploads just those
fn set_highlight(mode: &mut MapMode, map: &Map, area: AreaId, on: bool) {
    let (areas, edges) = province_highlight(map, area);
    for (a, color) in areas {
        mode.set_area_color(a, if on { color } else { TRANSPARENT });
    }
    for e in edges {
        mode.set_edge_style(e, on.then_some(HOVER_BORDER));
    }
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

//a stable pseudo-random opaque colour for a group id
fn group_color(group: u32) -> [f32; 4] {
    let mut rng = Rng((group as u64).wrapping_mul(0x9e3779b97f4a7c15) | 1);
    for _ in 0..2 {
        rng.next_u64(); //decorrelate neighbouring seeds
    }
    [0.35 + 0.5 * rng.unit(), 0.35 + 0.5 * rng.unit(), 0.35 + 0.5 * rng.unit(), 1.0]
}

//showcase 4's static styling: each province in its country's group and colour, and the front line's edges, restyled every frame. the mode tells country borders from province borders itself, from the groups
struct CountryStyles {
    groups: Vec<u32>,
    colors: Vec<[f32; 4]>,
    front_line: Vec<EdgeId>,
}

fn country_styles(map: &Map) -> CountryStyles {
    let groups: Vec<u32> = (0..map.areas().len() as u32).map(|a| country_of(AreaId(a))).collect();
    let colors = groups.iter().map(|&g| group_color(g)).collect();
    let front_line = (0..map.edges().len() as u32)
        .map(EdgeId)
        .filter(|&e| {
            let edge = map.edges()[e.index()];
            let ends = [edge.v0, edge.v1].map(|v| unit_to_lat_lon(map.vertices()[v.index()].pos));
            ends.iter()
                .all(|&(lat, lon)| lat.abs() < 1e-9 && lon.abs().to_degrees() >= FRONT_MIN_LON_DEG - 1e-9)
        })
        .collect();
    CountryStyles { groups, colors, front_line }
}

//showcase 5's world: which provinces are sea (a fixed pattern of continents), and who owns each land province. owner is the group, so the mode reclassifies the borders around a province when it changes hands
struct Political {
    owner: Vec<u32>, //per AreaId; WATER for the sea
    last_tick: Instant,
    flips: usize, //provinces that changed hands on the last tick
}

impl Political {
    //sea where a few interfering waves dip low, and around the poles; the rest is land
    fn is_water(map: &Map, a: AreaId) -> bool {
        let (lat, lon) = unit_to_lat_lon(map.area_bounds(a).cap_center);
        let wave = (2.0 * lon).sin() * (3.0 * lat).cos() + 0.6 * (5.0 * lon + 1.0).sin() * (4.0 * lat + 0.5).sin();
        lat.abs() > 65f64.to_radians() || wave < -0.35
    }

    //NATIONS seeds on land, grown breadth-first over the province adjacency; land a seed cannot reach becomes a nation of its own
    fn new(map: &Map, rng: &mut Rng) -> Self {
        let count = map.areas().len();
        let mut owner: Vec<u32> = (0..count)
            .map(|a| if Self::is_water(map, AreaId(a as u32)) { WATER } else { u32::MAX - 1 })
            .collect();
        let unowned = |owner: &[u32], a: usize| owner[a] == u32::MAX - 1;
        let mut queue = VecDeque::new();
        let mut nations: u32 = 0;
        for _ in 0..NATIONS * 20 {
            let a = rng.below(count);
            if (nations as usize) < NATIONS && unowned(&owner, a) {
                owner[a] = nations;
                queue.push_back(a);
                nations += 1;
            }
        }
        loop {
            while let Some(a) = queue.pop_front() {
                for &n in map.neighbors(AreaId(a as u32)) {
                    if unowned(&owner, n.index()) {
                        owner[n.index()] = owner[a];
                        queue.push_back(n.index());
                    }
                }
            }
            let Some(island) = (0..count).find(|&a| unowned(&owner, a)) else { break };
            owner[island] = nations;
            queue.push_back(island);
            nations += 1;
        }
        Self {
            owner,
            last_tick: Instant::now(),
            flips: 0,
        }
    }

    //every land province with a land neighbour of another nation, paired with that neighbour's owner
    fn frontier(&self, map: &Map) -> Vec<(AreaId, u32)> {
        (0..self.owner.len() as u32)
            .map(AreaId)
            .filter(|a| self.owner[a.index()] != WATER)
            .filter_map(|a| {
                let mine = self.owner[a.index()];
                map.neighbors(a)
                    .iter()
                    .map(|n| self.owner[n.index()])
                    .find(|&theirs| theirs != WATER && theirs != mine)
                    .map(|theirs| (a, theirs))
            })
            .collect()
    }

    //hand FLIPS_PER_TICK random frontier provinces to the neighbour across their border, writing just those into the mode
    fn tick(&mut self, map: &Map, mode: &mut MapMode, rng: &mut Rng) {
        let mut frontier = self.frontier(map);
        self.flips = 0;
        for _ in 0..FLIPS_PER_TICK.min(frontier.len()) {
            let (a, theirs) = frontier.swap_remove(rng.below(frontier.len()));
            self.owner[a.index()] = theirs;
            mode.set_area_group(a, theirs);
            mode.set_area_color(a, group_color(theirs));
            self.flips += 1;
        }
    }

    //the mode's whole state for this world, written once: groups, colours, the border styles, and the sea's own province lines hidden per edge
    fn style(&self, map: &Map, mode: &mut MapMode) {
        mode.set_area_groups(&self.owner);
        let colors: Vec<_> = self
            .owner
            .iter()
            .map(|&o| if o == WATER { WATER_COLOR } else { group_color(o) })
            .collect();
        mode.set_area_colors(&colors);
        mode.set_border_style(BorderClass::BetweenGroups, Some(NATION_BORDER));
        mode.set_border_style(BorderClass::WithinGroup, Some(PROVINCE_LINE));
        mode.set_border_style(BorderClass::OneSided, None);
        for e in 0..map.edges().len() as u32 {
            let sides = map.edge_sides(EdgeId(e));
            if [sides.left, sides.right]
                .iter()
                .all(|s| s.is_some_and(|a| self.owner[a.index()] == WATER))
            {
                mode.set_edge_style(EdgeId(e), Some(LineStyle::solid(TRANSPARENT, 0.0)));
            }
        }
    }
}

//showcase 6's marker icons, in the Bruhl's atlas
#[derive(Clone, Copy)]
struct Icons {
    city: IconId,
    army: IconId,
    general: IconId,
}

impl Icons {
    fn add(core: &mut Bruhl) -> Self {
        let mut add = |inside: fn(f32, f32) -> bool| core.add_icon(icon_image(inside)).expect("a small icon fits the atlas");
        Self {
            city: add(in_tower),
            army: add(in_shield),
            general: add(in_star),
        }
    }
}

//an ICON_SIDE-square icon of a shape given by its inside test over [-1, 1]² (y up): white, with a dark rim where the shape's edge is near, anti-aliased by 4 × 4 supersampling
fn icon_image(inside: fn(f32, f32) -> bool) -> DecodedImage {
    const SAMPLES: u32 = 4;
    const RIM: f32 = 0.13; //the rim's width, in the shape's units
    const RIM_SHADE: f32 = 0.15;
    let n = ICON_SIDE;
    let mut rgba = Vec::with_capacity((4 * n * n) as usize);
    for py in 0..n {
        for px in 0..n {
            let (mut covered, mut shade) = (0.0_f32, 0.0_f32);
            for sy in 0..SAMPLES {
                for sx in 0..SAMPLES {
                    let x = 2.0 * (px as f32 + (sx as f32 + 0.5) / SAMPLES as f32) / n as f32 - 1.0;
                    let y = 1.0 - 2.0 * (py as f32 + (sy as f32 + 0.5) / SAMPLES as f32) / n as f32;
                    if !inside(x, y) {
                        continue;
                    }
                    covered += 1.0;
                    let rim = (0..8).any(|k| {
                        let a = k as f32 * std::f32::consts::FRAC_PI_4;
                        !inside(x + RIM * a.cos(), y + RIM * a.sin())
                    });
                    shade += if rim { RIM_SHADE } else { 1.0 };
                }
            }
            let v = if covered > 0.0 { shade / covered } else { 0.0 };
            let level = (v * 255.0).round() as u8;
            rgba.extend_from_slice(&[level, level, level, (covered / (SAMPLES * SAMPLES) as f32 * 255.0).round() as u8]);
        }
    }
    DecodedImage { width: n, height: n, rgba }
}

//a tower with three merlons and a door
fn in_tower(x: f32, y: f32) -> bool {
    let body = x.abs() <= 0.55 && (-0.9..=0.4).contains(&y);
    let merlon = (0.4..=0.85).contains(&y) && [-0.42, 0.0, 0.42].iter().any(|&c| (x - c).abs() <= 0.13);
    let door = x.abs() <= 0.17 && y <= -0.45;
    (body || merlon) && !door
}

//a heater shield: a straight-sided top over a pointed base
fn in_shield(x: f32, y: f32) -> bool {
    let top = x.abs() <= 0.75 && (0.0..=0.9).contains(&y);
    let base = y < 0.0 && (x / 0.75).powi(2) + (y / 0.95).powi(2) <= 1.0 && x.abs() <= 0.75 * (1.0 + y / 0.95).sqrt();
    top || base
}

//a five-pointed star, point up
fn in_star(x: f32, y: f32) -> bool {
    let corners: Vec<(f32, f32)> = (0..10)
        .map(|k| {
            let r = if k % 2 == 0 { 1.0 } else { 0.42 };
            let a = std::f32::consts::FRAC_PI_2 + k as f32 * std::f32::consts::PI / 5.0;
            (r * a.cos(), r * a.sin() - 0.08)
        })
        .collect();
    //even-odd crossings of a ray toward +x
    let mut inside = false;
    for i in 0..corners.len() {
        let (a, b) = (corners[i], corners[(i + 1) % corners.len()]);
        if (a.1 > y) != (b.1 > y) && x < a.0 + (y - a.1) / (b.1 - a.1) * (b.0 - a.0) {
            inside = !inside;
        }
    }
    inside
}

//showcase 6's world: the cities' set and one set per faction, each army a marker following its route, which its set also draws as a path. on reaching the end of its route an army plans a new one from where it stands
struct Armies {
    sets: Vec<Markers>, //the cities, then one per faction
    armies: Vec<Army>,
    last_step: Instant,
    replans: usize, //routes replanned on the last step
}

struct Army {
    set: usize,
    marker: MarkerId,
    path: PathId,
    route: Vec<DVec3>,
    leg: usize,   //route[leg] -> route[leg + 1] is the current leg
    along: f64,   //radians along the current leg
    speed: f64,   //radians per second
    heading: f64, //the bearing the next route sets out on
}

//a random unit point
fn random_unit(rng: &mut Rng) -> DVec3 {
    let z = 2.0 * rng.unit() as f64 - 1.0;
    let lon = std::f64::consts::TAU * rng.unit() as f64;
    let r = (1.0 - z * z).sqrt();
    DVec3::new(r * lon.cos(), z, r * lon.sin())
}

//the point dist radians from p on the given bearing (0 = north, clockwise toward east)
fn travel(p: DVec3, bearing: f64, dist: f64) -> DVec3 {
    let east = DVec3::Y.cross(p).try_normalize().unwrap_or(DVec3::NEG_Z); //east is -Z at lon 0; a pole takes that one
    let north = p.cross(east);
    let dir = north * bearing.cos() + east * bearing.sin();
    (p * dist.cos() + dir * dist.sin()).normalize()
}

//a few great-circle legs out from start, wandering around the heading; returns the route and the heading at its end
fn plan_route(start: DVec3, heading: f64, rng: &mut Rng) -> (Vec<DVec3>, f64) {
    let mut route = vec![start];
    let mut heading = heading;
    for _ in 0..ROUTE_LEGS {
        heading += (rng.unit() as f64 - 0.5) * 1.6;
        route.push(travel(*route.last().unwrap(), heading, 0.15 + 0.25 * rng.unit() as f64));
    }
    (route, heading)
}

fn route_style(faction: usize) -> LineStyle {
    let [r, g, b, _] = FACTION_COLORS[faction];
    LineStyle::dashed([r, g, b, 0.55], 1.25, ROUTE_DASH)
}

impl Armies {
    fn new(icons: Icons, rng: &mut Rng) -> Self {
        let mut cities = Markers::new();
        for i in 0..CITIES {
            let capital = i < FACTION_COLORS.len();
            cities.add(Marker {
                z: capital as i32,
                tag: i as u64,
                ..Marker::new(
                    random_unit(rng),
                    MarkerStyle::icon(icons.city, CITY_COLOR, if capital { CAPITAL_ICON_RADIUS } else { CITY_ICON_RADIUS }),
                )
            });
        }
        let mut sets = vec![cities];
        let mut armies = Vec::new();
        for (faction, &color) in FACTION_COLORS.iter().enumerate() {
            let mut set = Markers::new();
            let home = random_unit(rng);
            for i in 0..ARMIES_PER_FACTION {
                let start = travel(home, std::f64::consts::TAU * rng.unit() as f64, 0.5 * rng.unit() as f64);
                let (route, heading) = plan_route(start, std::f64::consts::TAU * rng.unit() as f64, rng);
                let general = i == 0;
                let style = if general {
                    MarkerStyle::icon(icons.general, color, GENERAL_ICON_RADIUS)
                } else {
                    MarkerStyle::icon(icons.army, color, ARMY_ICON_RADIUS)
                };
                let marker = set.add(Marker {
                    z: general as i32,
                    tag: i as u64,
                    ..Marker::new(start, style)
                });
                let path = set.add_path(route.clone(), route_style(faction));
                armies.push(Army {
                    set: faction + 1,
                    marker,
                    path,
                    route,
                    leg: 0,
                    along: 0.0,
                    speed: 0.02 + 0.04 * rng.unit() as f64,
                    heading,
                });
            }
            sets.push(set);
        }
        Self {
            sets,
            armies,
            last_step: Instant::now(),
            replans: 0,
        }
    }

    //march every army on by the time since the last step, writing each new position into its set; an army at the end of its route plans the next one, reshaping its path
    fn step(&mut self, sets: &mut [Markers], rng: &mut Rng) {
        let dt = self.last_step.elapsed().as_secs_f64().min(0.1);
        self.last_step = Instant::now();
        self.replans = 0;
        for army in &mut self.armies {
            army.along += army.speed * dt;
            loop {
                let leg = spherical_distance(army.route[army.leg], army.route[army.leg + 1]);
                if army.along < leg {
                    break;
                }
                army.along -= leg;
                army.leg += 1;
                if army.leg + 1 == army.route.len() {
                    (army.route, army.heading) = plan_route(*army.route.last().unwrap(), army.heading, rng);
                    army.leg = 0;
                    sets[army.set].set_path_points(army.path, army.route.clone());
                    self.replans += 1;
                }
            }
            let (a, b) = (army.route[army.leg], army.route[army.leg + 1]);
            let pos = slerp(a, b, army.along / spherical_distance(a, b));
            sets[army.set].set_pos(army.marker, pos);
        }
    }
}

//showcase 7's scene over the country map: cities, each drawn over a halo that is not pickable, so a pick on the halo falls through to the province under it, and armies standing on their routes. whatever the cursor picks is highlighted, and put back when the cursor moves on
struct Picking {
    first_set: usize,                            //the cities' index among the showcase's marker sets; the armies' set is the next one
    hovered: Option<(HitTarget, Option<Saved>)>, //the hit names its set as in [cities, armies], with the style its highlight replaced
    pick_time: f64,                              //seconds the last pick took
}

#[derive(Clone, Copy)]
enum Saved {
    Marker(MarkerStyle),
    Path(LineStyle),
}

impl Picking {
    //the cities' and armies' sets, appended to sets
    fn new(sets: &mut Vec<Markers>, rng: &mut Rng) -> Self {
        let first_set = sets.len();
        let mut cities = Markers::new();
        for i in 0..PICK_CITIES {
            let pos = random_unit(rng);
            let capital = i < FACTION_COLORS.len();
            cities.add(Marker {
                z: -1,
                pickable: false,
                ..Marker::new(pos, HALO)
            });
            cities.add(Marker {
                z: capital as i32,
                tag: i as u64,
                ..Marker::new(pos, MarkerStyle::disc(CITY_COLOR, if capital { CAPITAL_RADIUS } else { CITY_RADIUS }))
            });
        }
        let mut armies = Markers::new();
        for i in 0..PICK_ARMIES {
            let faction = i % FACTION_COLORS.len();
            let (route, _) = plan_route(random_unit(rng), std::f64::consts::TAU * rng.unit() as f64, rng);
            armies.add(Marker {
                tag: i as u64,
                ..Marker::new(route[0], MarkerStyle::disc(FACTION_COLORS[faction], GENERAL_RADIUS))
            });
            let [r, g, b, _] = FACTION_COLORS[faction];
            armies.add_path(route, LineStyle::dashed([r, g, b, 0.9], 2.5, ROUTE_DASH));
        }
        sets.push(cities);
        sets.push(armies);
        Self {
            first_set,
            hovered: None,
            pick_time: 0.0,
        }
    }

    //move the highlight to what is now under the cursor; nothing is written while it stays on the same thing
    fn hover(&mut self, target: Option<HitTarget>, sets: &mut [Markers], mode: &mut MapMode) {
        if self.hovered.map(|(t, _)| t) == target {
            return;
        }
        if let Some((old, saved)) = self.hovered.take() {
            match (old, saved) {
                (HitTarget::Marker { set, id }, Some(Saved::Marker(style))) => sets[set].set_style(id, style),
                (HitTarget::Path { set, id }, Some(Saved::Path(style))) => sets[set].set_path_style(id, style),
                (HitTarget::Edge(e), _) => mode.set_edge_style(e, None),
                (HitTarget::Area(a), _) => mode.set_area_color(a, group_color(country_of(a))),
                _ => {}
            }
        }
        let Some(target) = target else { return };
        let saved = match target {
            HitTarget::Marker { set, id } => sets[set].get(id).map(|m| m.style).map(|style| {
                sets[set].set_style(
                    id,
                    MarkerStyle {
                        color: PICKED_MARKER,
                        radius_px: style.radius_px + 3.0,
                        ..style
                    },
                );
                Saved::Marker(style)
            }),
            HitTarget::Path { set, id } => sets[set].path_style(id).map(|style| {
                sets[set].set_path_style(id, PICKED_ROUTE);
                Saved::Path(style)
            }),
            HitTarget::Edge(e) => {
                mode.set_edge_style(e, Some(HOVER_BORDER));
                None
            }
            HitTarget::Area(a) => {
                mode.set_area_color(a, PICKED_AREA);
                None
            }
        };
        self.hovered = Some((target, saved));
    }

    //what the highlight is on, for the readout
    fn describe(&self, sets: &[Markers], map: &Map) -> String {
        let what = match self.hovered.map(|(t, _)| t) {
            None => return "hover a city, an army, its route, a border or a province; a city's halo is not pickable".to_owned(),
            Some(HitTarget::Marker { set: 0, id }) => format!("city {}", sets[0].get(id).map_or(0, |m| m.tag)),
            Some(HitTarget::Marker { id, .. }) => format!("army {}", sets[1].get(id).map_or(0, |m| m.tag)),
            Some(HitTarget::Path { .. }) => "an army's route".to_owned(),
            Some(HitTarget::Edge(e)) => {
                let sides = map.edge_sides(e);
                let (l, r) = (sides.left.map_or(0, country_of), sides.right.map_or(0, country_of));
                format!("edge {}: a {} border", e.0, if l == r { "province" } else { "country" })
            }
            Some(HitTarget::Area(a)) => format!("province {} of country {}", a.0, country_of(a)),
        };
        format!("{what}, picked in {:.1} µs", self.pick_time * 1e6)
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
    render_state: egui_wgpu::RenderState, //handle to egui's renderer; reaches the Showcase (core + modes + views) each frame
    current: usize,                       //active showcase, 0-based
    start: Instant,                       //animation clock
    last_recolor: Instant,
    rng: Rng,
    world_map: Arc<DecodedImage>,
    empty_map: Arc<Map>,         //showcase 1: just the world-map background
    poly_map: Arc<Map>,          //showcase 2: the coloured regions
    province_map: Arc<Map>,      //showcases 3-5: the province grid
    highlighted: Option<AreaId>, //showcase 3: the province whose highlight is written into its mode
    front_line: Vec<EdgeId>,     //showcase 4: the edges restyled every frame
    routes: Vec<OverlayArc>,     //showcase 4
    political: Political,        //showcase 5
    armies: Armies,              //showcase 6's simulation; its marker sets live on the Showcase from startup on
    picking: Picking,            //showcase 7; its marker sets follow the armies' on the Showcase
}

impl ShowcaseApp {
    fn new(cc: &eframe::CreationContext<'_>) -> Self {
        let wgpu = cc.wgpu_render_state.clone().expect("eframe was started without the wgpu backend");
        let poly_map = build_polyarea_map();
        let province_map = build_province_map();
        let mut rng = Rng::from_time();
        //each showcase's mode carries its static styling from the start; the frame loop only writes what changes
        let mut modes: Vec<MapMode> = SHOWCASE_NAMES.iter().map(|_| MapMode::new()).collect();
        modes[0].set_background(Some(BG_ID));
        modes[0].set_graticule(Some(GRATICULE));
        modes[1].set_area_colors(&random_area_colors(poly_map.areas().len(), &mut rng));
        let countries = country_styles(&province_map);
        modes[3].set_area_groups(&countries.groups);
        modes[3].set_area_colors(&countries.colors);
        modes[3].set_border_style(BorderClass::WithinGroup, Some(PROVINCE_BORDER));
        modes[3].set_border_style(BorderClass::BetweenGroups, Some(COUNTRY_BORDER));
        let political = Political::new(&province_map, &mut rng);
        political.style(&province_map, &mut modes[4]);
        modes[5].set_background(Some(BG_ID));
        modes[6].set_area_groups(&countries.groups);
        modes[6].set_area_colors(&countries.colors);
        modes[6].set_border_style(BorderClass::WithinGroup, Some(PROVINCE_BORDER));
        modes[6].set_border_style(BorderClass::BetweenGroups, Some(COUNTRY_BORDER));
        let mut core = Bruhl::new(&wgpu.device, wgpu.target_format);
        let mut armies = Armies::new(Icons::add(&mut core), &mut rng);
        let mut markers = std::mem::take(&mut armies.sets);
        let picking = Picking::new(&mut markers, &mut rng);
        {
            let mut renderer = wgpu.renderer.write();
            let views = (0..PANEL_COUNT).map(|_| MapView::new(&wgpu.device, &core)).collect();
            renderer.callback_resources.insert(Showcase {
                core,
                modes,
                current: 0,
                views,
                markers,
                shown: Default::default(),
                overlay: Vec::new(),
            });
        }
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
            highlighted: None,
            front_line: countries.front_line,
            routes: route_arcs(),
            political,
            armies,
            picking,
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
            5 => (0.2, self.start.elapsed().as_secs_f64() * PAN_RATE * 0.5, 2.4),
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
        ui.ctx().request_repaint(); //keep animating / ticking the timers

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
            //the panel under the cursor, with the cursor and the panel's rect in bruhl's terms; a pick goes through that panel's view, so it matches what the panel draws
            let under_cursor = response.hover_pos().and_then(|cursor| {
                let panel = sub_rects.iter().position(|r| r.contains(cursor))?;
                let rect = Rect {
                    min: glam::Vec2::new(sub_rects[panel].min.x, sub_rects[panel].min.y),
                    size: glam::Vec2::new(sub_rects[panel].width(), sub_rects[panel].height()),
                };
                Some((panel, glam::Vec2::new(cursor.x, cursor.y), rect))
            });
            let mut readout = None;
            //push the retained draw state before queuing the callbacks. the map lives on the shared core; what to show and in what styles lives on the showcase's own mode, written only where its state changed; only the per-view camera differs across panels
            let mut renderer = self.render_state.renderer.write();
            if let Some(Showcase {
                core,
                modes,
                current,
                views,
                markers,
                shown,
                overlay,
            }) = renderer.callback_resources.get_mut::<Showcase>()
            {
                for (view, &vp) in views.iter_mut().zip(&viewports) {
                    view.set_viewport(vp);
                    view.set_pixels_per_point(ppp);
                }
                core.set_background(BG_ID, self.world_map_frame()); //the static world map; sync dedups by Arc identity, so this re-uploads nothing
                *current = self.current; //binding a different mode re-syncs each view to it
                let mode = &mut modes[self.current];
                overlay.clear();
                for panel in shown.iter_mut() {
                    panel.clear();
                }
                match self.current {
                    0 => core.set_map(self.empty_map.clone()),
                    1 => {
                        core.set_map(self.poly_map.clone());
                        //every RECOLOR_PERIOD seconds, fresh random area colours: one 16-byte write per area
                        if self.last_recolor.elapsed().as_secs_f64() >= RECOLOR_PERIOD {
                            mode.set_area_colors(&random_area_colors(self.poly_map.areas().len(), &mut self.rng));
                            self.last_recolor = Instant::now();
                        }
                    }
                    2 => {
                        core.set_map(self.province_map.clone());
                        //the province under the cursor, in whichever panel it is over
                        let started = Instant::now();
                        let options = PickOptions {
                            edges: false,
                            area_offset: PROBE_OFFSET,
                            ..PickOptions::default()
                        };
                        let hovered = under_cursor
                            .and_then(|(panel, cursor, rect)| views[panel].pick(cursor, rect, &self.province_map, mode, &[], options))
                            .and_then(|hit| match hit.target {
                                HitTarget::Area(area) => Some(area),
                                _ => None,
                            });
                        let query_time = started.elapsed();
                        readout = hovered.map(|area| {
                            format!(
                                "province {}: {} neighbours, {} border edges, picked in {:.1} µs among {} provinces",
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
                        if hovered != self.highlighted {
                            if let Some(old) = self.highlighted {
                                set_highlight(mode, &self.province_map, old, false);
                            }
                            if let Some(new) = hovered {
                                set_highlight(mode, &self.province_map, new, true);
                            }
                            self.highlighted = hovered;
                        }
                    }
                    3 => {
                        core.set_map(self.province_map.clone());
                        //restyling the front line every frame rewrites those edges' instances in place; nothing is re-tessellated
                        let pulse = 3.0 + 1.5 * (self.start.elapsed().as_secs_f32() * 3.0).sin();
                        for &e in &self.front_line {
                            mode.set_edge_style(e, Some(LineStyle::dashed(FRONT_COLOR, pulse, FRONT_DASH)));
                        }
                        overlay.extend_from_slice(&self.routes);
                    }
                    4 => {
                        core.set_map(self.province_map.clone());
                        if self.political.last_tick.elapsed().as_secs_f64() >= POLITICAL_TICK {
                            self.political.tick(&self.province_map, mode, &mut self.rng);
                            self.political.last_tick = Instant::now();
                        }
                        readout = Some(format!(
                            "{} provinces changed hands on the last tick; the views reclassified only the borders around them",
                            self.political.flips
                        ));
                    }
                    5 => {
                        core.set_map(self.empty_map.clone());
                        self.armies.step(markers, &mut self.rng);
                        //every set on the globe and the equirectangular map; the Mercator panel is one faction's view: the cities and its own armies
                        let all: Vec<usize> = (0..self.picking.first_set).collect(); //the armies' sets; the picking showcase's follow them
                        shown[0] = all.clone();
                        shown[1] = all;
                        shown[2] = vec![0, 1 + SCOUTED_FACTION];
                        readout = Some(format!(
                            "{} armies moved this frame, {} replanned their route; every marker is an atlas icon tinted by its colour; the Mercator panel draws only the cities and the red faction",
                            self.armies.armies.len(),
                            self.armies.replans
                        ));
                    }
                    _ => {
                        core.set_map(self.province_map.clone());
                        //one pick through the panel's view finds a marker (honouring z and skipping the unpickable halos), a route, a border or a province, in that order
                        let first = self.picking.first_set;
                        let sets = &mut markers[first..first + 2];
                        let target = under_cursor.and_then(|(panel, cursor, rect)| {
                            let started = Instant::now();
                            let hit = views[panel].pick(cursor, rect, &self.province_map, mode, &[&sets[0], &sets[1]], PickOptions::default());
                            self.picking.pick_time = started.elapsed().as_secs_f64();
                            hit.map(|hit| hit.target)
                        });
                        self.picking.hover(target, sets, mode);
                        for panel in shown.iter_mut() {
                            *panel = vec![first, first + 1];
                        }
                        readout = Some(self.picking.describe(sets, &self.province_map));
                    }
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
            if matches!(self.current, 2 | 4 | 5 | 6) {
                painter.text(
                    egui::pos2(rect.center().x, rect.max.y - 8.0),
                    egui::Align2::CENTER_BOTTOM,
                    readout.as_deref().unwrap_or("hover a province"),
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
        let map = build_polyarea_map();
        assert_eq!(map.areas().len(), 12, "3 lat bands x 4 lon bands");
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
        let area = map
            .area_at(lat_lon_to_unit(0.02, 0.02), PROBE_OFFSET)
            .expect("the provinces cover the sphere");
        let (areas, edges) = province_highlight(&map, area);
        assert_eq!(areas.len(), 5);
        assert_eq!(areas[0], (area, HOVERED_COLOR));
        assert_eq!(edges.len(), 4);
    }

    //under the country groups, bruhl's BetweenGroups class is exactly the edges on the 30-degree grid (plus the polar caps' rims), and the front line is the equator's edges beyond FRONT_MIN_LON_DEG on both sides of the antimeridian
    #[test]
    fn country_groups_classify_the_coarse_grid_as_borders() {
        let map = build_province_map();
        let CountryStyles { groups, colors, front_line } = country_styles(&map);
        assert_eq!((groups.len(), colors.len()), (map.areas().len(), map.areas().len()));
        let class = |e: EdgeId| map.edge_sides(e).class(|a| groups[a.index()]);
        let borders: Vec<EdgeId> = (0..map.edges().len() as u32)
            .map(EdgeId)
            .filter(|&e| class(e) == BorderClass::BetweenGroups)
            .collect();
        let cols = (360 / PROVINCE_STEP_DEG) as usize;
        let meridians = (360 / COUNTRY_DEG) as usize * (180 / PROVINCE_STEP_DEG - 2) as usize;
        let parallels = (180 / COUNTRY_DEG - 1) as usize * cols + 2 * cols; //interior 30-degree parallels, plus the two cap rims
        assert_eq!(borders.len(), meridians + parallels);
        let span = (180.0 - FRONT_MIN_LON_DEG) / PROVINCE_STEP_DEG as f64;
        assert_eq!(front_line.len(), 2 * span as usize);
        assert!(front_line.iter().all(|t| borders.contains(t)), "the front runs along a country border");
    }

    //travel goes the given distance on the given bearing, north being +Y and east -Z at lon 0
    #[test]
    fn travel_follows_its_bearing() {
        let p = lat_lon_to_unit(0.0, 0.0);
        let north = travel(p, 0.0, 0.1);
        let east = travel(p, FRAC_PI_2, 0.1);
        assert!((spherical_distance(p, north) - 0.1).abs() < 1e-12);
        let (lat, lon) = unit_to_lat_lon(north);
        assert!((lat - 0.1).abs() < 1e-12 && lon.abs() < 1e-12);
        let (lat, lon) = unit_to_lat_lon(east);
        assert!(lat.abs() < 1e-12 && (lon - 0.1).abs() < 1e-12);
    }

    //each icon is white inside, dark on its rim and clear in its corners, so a marker's colour tints the shape and nothing around it
    #[test]
    fn icons_are_white_shapes_with_a_dark_rim() {
        for inside in [in_tower, in_shield, in_star] {
            let image = icon_image(inside);
            let px = |x: u32, y: u32| &image.rgba[(4 * (y * ICON_SIDE + x)) as usize..][..4];
            let n = ICON_SIDE;
            assert_eq!(px(0, 0)[3], 0);
            assert_eq!(px(n - 1, n - 1)[3], 0);
            assert_eq!(px(n / 2, n / 2), [255; 4], "the middle is fill");
            let rim = (0..n).map(|y| px(n / 2, y)).find(|p| p[3] == 255).unwrap();
            assert!(rim[0] < 100, "the first opaque texel down the middle is rim: {rim:?}");
        }
    }

    //every army starts on its route, as a marker and a path in its faction's set, and a step moves it along without leaving the sphere
    #[test]
    fn armies_march_along_their_routes() {
        let mut rng = Rng(0x2545f4914f6cdd1d);
        let none = IconId::default(); //names no icon; the armies' simulation never reads it
        let icons = Icons {
            city: none,
            army: none,
            general: none,
        };
        let mut armies = Armies::new(icons, &mut rng);
        let mut sets = std::mem::take(&mut armies.sets);
        assert_eq!(sets.len(), 1 + FACTION_COLORS.len());
        assert_eq!(sets[0].len(), CITIES);
        for set in &sets[1..] {
            assert_eq!((set.len(), set.path_count()), (ARMIES_PER_FACTION, ARMIES_PER_FACTION));
        }
        let before: Vec<DVec3> = armies.armies.iter().map(|a| sets[a.set].get(a.marker).unwrap().pos).collect();
        armies.last_step = Instant::now() - std::time::Duration::from_millis(50);
        armies.step(&mut sets, &mut rng);
        for (army, &was) in armies.armies.iter().zip(&before) {
            let pos = sets[army.set].get(army.marker).unwrap().pos;
            assert!((pos.length() - 1.0).abs() < 1e-9);
            let moved = spherical_distance(was, pos);
            assert!(moved > 0.0 && moved < 0.01, "{moved}");
            assert_eq!(sets[army.set].path_points(army.path), Some(army.route.as_slice()));
        }
    }

    //every land province gets a nation and the sea none; a tick hands frontier provinces across, each to a nation it borders
    #[test]
    fn political_world_partitions_the_land_and_ticks_along_frontiers() {
        let map = build_province_map();
        let mut rng = Rng(0x2545f4914f6cdd1d);
        let mut world = Political::new(&map, &mut rng);
        let water = world.owner.iter().filter(|&&o| o == WATER).count();
        assert!(water > 0 && water < map.areas().len() / 2, "{water} sea provinces");
        assert!(world.owner.iter().all(|&o| o == WATER || o < u32::MAX - 1), "all land is owned");
        for a in 0..map.areas().len() {
            assert_eq!(world.owner[a] == WATER, Political::is_water(&map, AreaId(a as u32)));
        }
        let before = world.owner.clone();
        let frontier = world.frontier(&map);
        assert!(frontier.len() > FLIPS_PER_TICK, "nations border each other");
        let mut mode = MapMode::new();
        world.tick(&map, &mut mode, &mut rng);
        assert_eq!(world.flips, FLIPS_PER_TICK);
        let changed: Vec<usize> = (0..map.areas().len()).filter(|&a| world.owner[a] != before[a]).collect();
        assert_eq!(changed.len(), FLIPS_PER_TICK);
        for a in changed {
            assert_ne!(before[a], WATER, "the sea never changes hands");
            let new = world.owner[a];
            assert!(
                map.neighbors(AreaId(a as u32)).iter().any(|n| before[n.index()] == new),
                "a province goes to a neighbour"
            );
        }
    }
}
