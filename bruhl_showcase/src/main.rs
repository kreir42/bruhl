use bruhl::{
    Area, AreaId, AreaLabel, AreaLabelStyle, AreaPattern, BackgroundFrame, BorderClass, Bruhl, Collision, Dash, DecodedImage, Edge, EdgeId, FontId,
    HitTarget, IconId, ImagePlacement, Label, LabelId, LabelPlace, LabelStyle, Labels, LineStyle, MARKER_Z, Map, MapBuilder, MapFile, MapMode,
    MapView, Marker, MarkerId, MarkerRef, MarkerSize, MarkerStyle, Markers, NamesShown, OverlayArc, OverlayPoint, Overlays, PathId, Pattern,
    PickOptions, Projection, Rotation, Vertex, VertexId, View, Viewport,
    geo::{lat_lon_to_unit, local_east, slerp, spherical_distance, unit_to_lat_lon},
};
#[cfg(test)]
use bruhl::{Background, Group, GroupLayer, MapData, Place, PlaceKind}; //province_map_data's
use eframe::{egui, egui_wgpu, wgpu};
use egui_wgpu::{CallbackResources, CallbackTrait, ScreenDescriptor};
use glam::DVec3;
#[cfg(test)]
use std::collections::BTreeMap;
use std::{collections::VecDeque, sync::Arc};
use web_time::{Instant, SystemTime, UNIX_EPOCH}; //std's panic on wasm32

mod nuclear_exchange;
use nuclear_exchange::{LauncherIcons, NuclearExchange};

const PANEL_COUNT: usize = 3;

//the showcases, in the order the controls step through them
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Demo {
    NuclearExchange,
    WorldMap,
    BordersAndPicking,
    PoliticalMap,
    Labels,
    WarpedLettering,
}

impl Demo {
    const ALL: [Demo; 6] = [
        Demo::NuclearExchange,
        Demo::WorldMap,
        Demo::BordersAndPicking,
        Demo::PoliticalMap,
        Demo::Labels,
        Demo::WarpedLettering,
    ];

    //its place in ALL, which is also its MapMode's index on the Showcase
    fn index(self) -> usize {
        self as usize
    }

    fn next(self) -> Option<Demo> {
        Demo::ALL.get(self.index() + 1).copied()
    }

    fn previous(self) -> Option<Demo> {
        self.index().checked_sub(1).map(|i| Demo::ALL[i])
    }

    fn name(self) -> &'static str {
        match self {
            Demo::NuclearExchange => "Nuclear exchange",
            Demo::WorldMap => "World map",
            Demo::BordersAndPicking => "Borders & picking",
            Demo::PoliticalMap => "Political map",
            Demo::Labels => "Labels",
            Demo::WarpedLettering => "Warped lettering",
        }
    }

    //the shared screen-center anchor (lat, lon, span) at the given second of its animation
    fn anchor(self, seconds: f64) -> (f64, f64, f64) {
        let phase = |period: f64| seconds / period * std::f64::consts::TAU;
        match self {
            Demo::NuclearExchange => (0.95, -0.4, 1.9), //where its main view starts, over the North Atlantic, before it is dragged and zoomed
            Demo::WorldMap => (0.4, -0.1 + seconds * PAN_RATE * 0.5, 2.1 + 0.8 * phase(ZOOM_PERIOD).sin()), //starts over the icons, then pans round the world
            Demo::BordersAndPicking => (0.2, std::f64::consts::PI, 2.2), //centered on the antimeridian, still so the cursor picks what it rests on
            Demo::PoliticalMap => (0.3, 0.6 + seconds * PAN_RATE * 0.2, 1.5 - 1.1 * phase(PATTERN_ZOOM_PERIOD).cos()),
            Demo::Labels => labels_anchor(seconds),
            Demo::WarpedLettering => (0.0, seconds * WARPED_TURN_RATE, 1.7 - 0.9 * phase(WARPED_ZOOM_PERIOD).cos()),
        }
    }
}

const TRANSPARENT: [f32; 4] = [0.0; 4];
//Demo::WorldMap: the world-map background under a graticule and a grid of disjoint translucent regions, recolored every few seconds, with marching armies and an ensemble of icons over it
const RECOLOR_PERIOD: f64 = 3.0; //seconds between random region recolors
const REGION_ALPHA: f32 = 0.4; //the regions' fill, so the world map shows through
const PAN_RATE: f64 = 0.15; //radians of longitude per second, scaled by each showcase that pans
const PANEL_BG: egui::Color32 = egui::Color32::from_rgb(8, 10, 16); //dark fill behind each panel, shown where the globe silhouette doesn't cover
const VIEWS: [View; PANEL_COUNT] = [View::Globe, View::Flat(Projection::Equirectangular), View::Flat(Projection::Mercator)];
const VIEW_NAMES: [&str; PANEL_COUNT] = ["Globe", "Equirectangular", "Mercator"];
const PROVINCE_STEP_DEG: u32 = 5; //the province grid's cell size; the rows between ±(90 - step) plus a cap on each pole
const PROBE_OFFSET: f64 = 2.5e-4; //area_at's nudge off a boundary edge: a quarter of bruhl's default feature size
const HOVERED_COLOR: [f32; 4] = [1.0, 0.8, 0.25, 0.9];
const NEIGHBOR_COLOR: [f32; 4] = [0.3, 0.7, 0.9, 0.6];
const HOVER_BORDER: LineStyle = LineStyle::solid([1.0, 0.45, 0.1, 1.0], 2.5);
const GRATICULE: LineStyle = LineStyle::dashed([1.0, 1.0, 1.0, 0.45], 1.0, Dash { on_px: 4.0, off_px: 4.0 });
//Demo::BordersAndPicking: the provinces file's layers in turn (countries, climate zones, and blocs of countries), then its relief background under the countries, every province border thin, the 30-degree "country" borders thick, a dashed front line whose width pulses, and dashed great-circle routes drawn as overlays; the file's cities and capitals and armies over it, and whatever the cursor picks highlighted, a province with its neighbors and the borders it shares with them
const COUNTRY_DEG: u32 = 30;
const POLAR_CAPS: [u32; 2] = [u32::MAX, u32::MAX - 1]; //the polar caps' countries, in the caps' area order
const PROVINCE_BORDER: LineStyle = LineStyle::solid([0.05, 0.05, 0.08, 0.35], 0.75);
const COUNTRY_BORDER: LineStyle = LineStyle::solid([0.08, 0.06, 0.1, 1.0], 2.5);
const LAYER_PERIOD: f64 = 6.0; //seconds Borders & picking shows each of the provinces file's layers, and its relief
const RELIEF: &str = "relief"; //the provinces file's background: shaded hills tinted by climate zone, a game's terrain map
const RELIEF_LAYER: &str = "country"; //the layer whose borders Borders & picking draws over the relief
#[cfg(test)]
const RELIEF_SIZE: (u32, u32) = (360, 180); //texels: one per degree
#[cfg(test)]
const ZONES: [(&str, [f32; 4]); 3] = [
    ("polar", [0.62, 0.7, 0.82, 1.0]),
    ("temperate", [0.42, 0.62, 0.4, 1.0]),
    ("tropical", [0.86, 0.74, 0.4, 1.0]),
];
#[cfg(test)]
const ICE_COLOR: [f32; 4] = [0.92, 0.95, 1.0, 1.0]; //the polar caps' own color, over every layer's
const FRONT_COLOR: [f32; 4] = [0.85, 0.1, 0.1, 1.0];
const FRONT_DASH: Dash = Dash { on_px: 10.0, off_px: 5.0 };
const FRONT_MIN_LON_DEG: f64 = 150.0; //the front runs along the equator where |lon| >= this, across the antimeridian
const ROUTE: LineStyle = LineStyle::dashed([1.0, 0.85, 0.2, 1.0], 3.0, Dash { on_px: 12.0, off_px: 6.0 });
const ROUTES_DEG: [((f64, f64), (f64, f64)); 3] = [
    ((35.7, 139.7), (37.8, -122.4)),
    ((-33.9, 151.2), (21.3, -157.9)),
    ((61.2, -149.9), (-36.8, 174.8)),
];
//Demo::PoliticalMap: nations on the province grid trading border provinces every tick, over a sea that never changes hands; Demo::Labels' world is another such
const NATIONS: usize = 24;
const POLITICAL_TICK: f64 = 1.0; //seconds between border shifts
const FLIPS_PER_TICK: usize = 60; //frontier provinces that change hands each tick
const WATER: u32 = u32::MAX; //the sea's group
const UNOWNED: u32 = u32::MAX - 1; //land no nation has reached yet, only while the nations grow
const WATER_COLOR: [f32; 4] = [0.12, 0.22, 0.42, 1.0];
const NATION_BORDER: LineStyle = LineStyle::solid([0.05, 0.04, 0.06, 1.0], 2.0);
const PROVINCE_LINE: LineStyle = LineStyle::solid([0.05, 0.04, 0.06, 0.25], 0.5);
//Demo::WorldMap's armies of four factions marching along great-circle routes between scattered cities. each faction is its own Markers set, drawn over the cities' set; the Mercator panel is one faction's view, handed only the cities and that faction. every marker is an icon from the Bruhl's atlas: a tower per city, sized on the surface; an arrow per army, turned along its route, steel with a banner its mask recolors in the faction's color; a star per general, white with a dark rim so its color tints it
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
const CITY_RADIUS_RAD: f64 = 0.025; //the cities' size on the surface: they grow as the view zooms in, between CITY_MIN_PX and CITY_MAX_PX
const CAPITAL_RADIUS_RAD: f64 = 0.035;
const CITY_MIN_PX: f32 = 3.0;
const CITY_MAX_PX: f32 = 16.0;
const ROUTE_LEGS: usize = 3;
const ROUTE_DASH: Dash = Dash { on_px: 4.0, off_px: 3.0 };
const SCOUTED_FACTION: usize = 0; //the faction whose view the Mercator panel shows
#[cfg(test)]
const PICK_CITIES: usize = 30; //the provinces file's places, the first CAPITALS of them capitals
#[cfg(test)]
const CAPITALS: usize = 4;
#[cfg(test)]
const CITY_SEED: u64 = 0x5eed_c17e5; //the provinces file's places are random, but the same every time it is written
#[cfg(test)]
const BLOCS: [(&str, [f32; 4]); 2] = [("west", [0.25, 0.45, 0.85, 1.0]), ("east", [0.85, 0.3, 0.25, 1.0])]; //the provinces file's blocs of countries, west and east of the 180-degree meridian's opposite
#[cfg(test)]
const CAPITAL_COLOR: [f32; 4] = [1.0, 0.85, 0.45, 1.0];
const PICK_ARMIES: usize = 24;
const HALO: MarkerStyle = MarkerStyle::disk([1.0, 1.0, 1.0, 0.18], 16.0);
const PICKED_MARKER: [f32; 4] = [1.0, 0.45, 0.1, 1.0];
const PICKED_ROUTE: LineStyle = LineStyle::solid([1.0, 0.45, 0.1, 1.0], 4.0);
//Demo::WorldMap's icons: a compass ring of arrows at fixed bearings with a needle turned on screen, units sharing one icon and one mask in each faction's color, and pixel-sized against surface-sized markers, under a slow zoom
const WHITE: [f32; 4] = [1.0; 4];
const COMPASS_CENTER_DEG: (f64, f64) = (35.0, -14.0);
const COMPASS_RADIUS: f64 = 0.11;
const COMPASS_ARROWS: usize = 12;
const COMPASS_COLOR: [f32; 4] = [1.0, 0.85, 0.3, 1.0];
const NORTH_ROW_LAT_DEG: f64 = 50.0; //a row of arrows all on bearing 0: upright on the flat maps, leaning toward the pole on the globe
const NEEDLE_COLOR: [f32; 4] = [0.95, 0.3, 0.25, 1.0];
const NEEDLE_RATE: f32 = 0.8; //radians per second the needle turns on screen
const UNITS_LAT_DEG: f64 = 2.0;
const UNITS_PER_FACTION: usize = 3;
const UNIT_RADIUS: f32 = 12.0;
const SIZES_LON_DEG: (f64, f64) = (2.0, 8.0); //the pixel-sized column, then the surface-sized one
const PX_COLOR: [f32; 4] = [1.0, 0.55, 0.15, 1.0];
const SURFACE_COLOR: [f32; 4] = [0.3, 0.85, 0.95, 1.0];
const ZOOM_PERIOD: f64 = 12.0; //seconds per zoom in and out
const NATION_NAME: [f32; 4] = [1.0, 1.0, 1.0, 0.95];
const NAME_HALO: [f32; 4] = [0.05, 0.04, 0.06, 0.75];
//Demo::Labels: a political world under a slow zoom and sway, nation names painted along curves through their nations (warped group labels) under everything, province names (area labels) over them as it zooms in, cities named in three scripts and placed by population, each name at the first of the eight places round its disk clear of the names before it, every name clear of every city's disk, the capital's population label rewritten every frame; rivers, a road and the equator named along them
const LABEL_ZOOM_PERIOD: f64 = 16.0;
const LABEL_SWAY_PERIOD: f64 = 30.0; //seconds per pan east and back
const LABEL_CITIES: usize = 36;
const LABEL_CITY_REACH: f64 = 0.8; //radians from the view's center the cities are scattered over
const CITY_NAME_OFFSET: [f32; 2] = [0.0, 12.0]; //Demo::WarpedLettering's: below the city's tower
const CITY_NAME_GAP: f32 = 1.0; //Demo::Labels': logical pixels between a city's disk and its name's box
const CITY_PRIORITY: i32 = 100; //city names rank 100 + their population order, on the cities' z, each attached to its disk so it keeps clear of the other disks alone
const ARMY_Z: i32 = MARKER_Z + 2; //armies and their routes over the cities (MARKER_Z) and capitals (one above)
const CAPITAL_POPULATION: f64 = 1_204_331.0;
const GROWTH_PER_SECOND: f64 = 0.01;
//Demo::PoliticalMap's war: frontier provinces marked with patterns
const WAR_TICK: f64 = 0.4; //seconds between moves
const MARKS_PER_TICK: usize = 8; //frontier provinces occupied, contested or claimed each tick
const MAX_MARKED: usize = 240; //past this many, the longest-held marks are lifted
const CONTESTED: [f32; 4] = [0.8, 0.1, 0.1, 0.9];
const BLOCKADE: [f32; 4] = [1.0, 1.0, 1.0, 0.5];
const PATTERN_ZOOM_PERIOD: f64 = 24.0;
const LABELS_TICK: f64 = 2.0; //seconds between Demo::Labels' border shifts
const RIVERS: usize = 7;
const RIVER_STEPS: usize = 16;
const RIVER_STEP_RAD: f64 = 0.035;
const RIVER_COLOR: [f32; 4] = [0.25, 0.5, 0.9, 1.0];
const RIVER_NAME: [f32; 4] = [0.1, 0.22, 0.55, 1.0];
const PALE_HALO: [f32; 4] = [0.95, 0.97, 1.0, 0.75];
const ROAD: LineStyle = LineStyle::dashed([0.45, 0.25, 0.08, 1.0], 2.5, Dash { on_px: 9.0, off_px: 4.0 });
const ROAD_NAME: [f32; 4] = [0.35, 0.18, 0.04, 1.0];
const WARPED_ZOOM_PERIOD: f64 = 20.0;
const WARPED_TURN_RATE: f64 = 0.1; //radians of longitude per second: a turn a minute, so the antimeridian and every limb pass by
const WARPED_CITIES: usize = 30; //in each hemisphere, the south's mirroring the north's
const WARPED_UNITS: usize = 12; //likewise
#[cfg(not(target_arch = "wasm32"))]
const FRAME_PERIOD: std::time::Duration = std::time::Duration::from_nanos(1_000_000_000 / 120); //the native frame-rate cap: the surface presents without vsync, so a 60 Hz display doesn't hold the showcases to 60. the browser paces frames itself
const BENCH_WARMUP: f64 = 1.0; //seconds each showcase runs under --bench before its frames count
const PAINTED_NAME: [f32; 4] = [0.14, 0.09, 0.06, 0.85]; //ink on the map
const PAINTED_HALO: [f32; 4] = [1.0, 0.97, 0.88, 0.55];
const CITY_EM_RAD: f64 = 0.02;
const CITY_DECAL_RAD: f64 = 0.018;
const UNIT_DECAL_RAD: f64 = 0.025;
const EQUATOR: LineStyle = LineStyle::dashed([1.0, 1.0, 1.0, 0.7], 1.0, Dash { on_px: 6.0, off_px: 4.0 });

//the renderer for all panels: one shared Bruhl (map, pipelines, baked faces, background pool, icons, font), one MapMode per showcase (each styled once, then written as its state changes; the bound one is modes[current.index()]), one MapView per panel, the marker and label sets with which of them each panel draws this frame, in draw order, and each panel's overlay arcs and points this frame
struct Showcase {
    core: Bruhl,
    modes: Vec<MapMode>,
    current: Demo,
    views: Vec<MapView>,
    markers: Vec<Markers>,
    shown: [Vec<usize>; PANEL_COUNT],
    labels: Vec<Labels>,
    shown_labels: [Vec<usize>; PANEL_COUNT], //which label sets each panel draws, like shown for the marker sets
    arcs: [Vec<OverlayArc>; PANEL_COUNT],
    points: [Vec<OverlayPoint>; PANEL_COUNT],
}

const BG_ID: &str = "world"; //the world-map slot in the Bruhl background pool

//per-frame callback for one panel
struct ShowcaseShim {
    index: usize,
    rect: egui::Rect, //the panel, in points
}

impl CallbackTrait for ShowcaseShim {
    fn prepare(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        screen_descriptor: &ScreenDescriptor,
        _egui_encoder: &mut wgpu::CommandEncoder,
        callback_resources: &mut CallbackResources,
    ) -> Vec<wgpu::CommandBuffer> {
        //the viewport egui_wgpu sets for the callback, whole pixels, which the face fill relies on to rebuild each pixel's place
        let px = egui::epaint::ViewportInPixels::from_points(&self.rect, screen_descriptor.pixels_per_point, screen_descriptor.size_in_pixels);
        if let Some(Showcase {
            core,
            modes,
            current,
            views,
            markers,
            shown,
            labels,
            shown_labels,
            arcs,
            points,
        }) = callback_resources.get_mut::<Showcase>()
        {
            core.prepare(device, queue); //bakes the shared faces/texture once; cheap no-op on the later panels of the same frame
            if let Some(view) = views.get_mut(self.index) {
                let overlays = Overlays {
                    arcs: &arcs[self.index],
                    points: &points[self.index],
                };
                let sets: Vec<&Markers> = shown[self.index].iter().map(|&i| &markers[i]).collect();
                let label_sets: Vec<&Labels> = shown_labels[self.index].iter().map(|&i| &labels[i]).collect();
                view.prepare(
                    core,
                    &modes[current.index()],
                    &sets,
                    &label_sets,
                    device,
                    queue,
                    glam::Vec2::new(px.width_px as f32, px.height_px as f32),
                    overlays,
                );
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
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32 //24 bits: all an f32 holds exactly, so the quotient stays under 1
    }

    //an index in 0..n
    fn below(&mut self, n: usize) -> usize {
        (self.next_u64() % n as u64) as usize
    }
}

//a random color of the given alpha per area, indexed by AreaId, biased away from black so every region stays visible
fn random_area_colors(count: usize, alpha: f32, rng: &mut Rng) -> Vec<[f32; 4]> {
    (0..count)
        .map(|_| [0.25 + 0.7 * rng.unit(), 0.25 + 0.7 * rng.unit(), 0.25 + 0.7 * rng.unit(), alpha])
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

//build Demo::WorldMap's regions: a grid of disjoint lat/lon quads, each its own area. they don't share edges (faces bake per-area; adjacency is unused here), so each quad is four vertices + four edges + one cycle, and every edge is OneSided, with no area outside it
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
                id: None,
            });
            area_tag += 1;
        }
    }
    builder.build()
}

//build the province grid under the other showcases: a partition of the whole sphere into lat/lon provinces with shared edges, plus one cap around each pole, so every edge has a province on both sides. tags are the dense ids here, since nothing else names them. each province's id is its country's, so a country is the areas sharing one
//the province grid as a game ships it: the provinces file, made by province_map_data and embedded in the binary, checked against it by a test
fn provinces() -> &'static MapFile {
    bruhl::include_map!("../provinces.bruhl")
}

fn province_map() -> Arc<Map> {
    provinces().map.clone()
}

//what provinces.bruhl holds, generated only by the test that checks the file (this and the items it alone uses are cfg(test)): the grid, each province with an id of its own, grouped by country and by climate zone, the countries grouped into two blocs, the polar caps colored as ice over every layer, and cities and capitals scattered at random
#[cfg(test)]
fn province_map_data() -> MapData {
    let map = province_grid();
    let ids: Vec<String> = map.areas.iter().map(|a| a.id.clone().expect("every province has an id")).collect();
    let mut countries: Vec<Group> = Vec::new();
    let mut zones: Vec<Group> = ZONES
        .iter()
        .map(|&(id, color)| Group {
            id: id.to_owned(),
            color: Some(color),
            members: Vec::new(),
        })
        .collect();
    let mut codes = Vec::new(); //each country's country_of
    for (a, id) in ids.iter().enumerate() {
        let area = AreaId(a as u32);
        let country = country_id(area);
        match countries.iter_mut().find(|g| g.id == country) {
            Some(group) => group.members.push(id.clone()),
            None => {
                codes.push(country_of(area));
                countries.push(Group {
                    id: country,
                    color: Some(group_color(country_of(area))),
                    members: vec![id.clone()],
                })
            }
        }
        zones[zone_of(area)].members.push(id.clone());
    }
    //each country west or east by its column of the grid; the caps in neither
    let mut blocs: Vec<Group> = BLOCS
        .iter()
        .map(|&(id, color)| Group {
            id: id.to_owned(),
            color: Some(color),
            members: Vec::new(),
        })
        .collect();
    for (country, &c) in countries.iter().zip(&codes) {
        if !is_polar_cap(c) {
            let west = (c % 100) * COUNTRY_DEG < 180;
            blocs[if west { 0 } else { 1 }].members.push(country.id.clone());
        }
    }
    let mut rng = Rng(CITY_SEED);
    let places = (0..PICK_CITIES)
        .map(|i| {
            let (lat, lon) = unit_to_lat_lon(random_unit(&mut rng));
            let kind = if i < CAPITALS { "capital" } else { "city" };
            Place {
                id: format!("{kind}-{}", i + 1),
                kind: kind.to_owned(),
                lat,
                lon,
            }
        })
        .collect();
    let place_kind = |id: &str, color| PlaceKind { id: id.to_owned(), color };
    let area_colors: BTreeMap<String, [f32; 4]> = ["antarctic", "arctic"].map(|cap| (cap.to_owned(), ICE_COLOR)).into();
    MapData {
        map,
        layers: vec![
            GroupLayer {
                id: "country".to_owned(),
                over: None,
                groups: countries,
            },
            GroupLayer {
                id: "zone".to_owned(),
                over: None,
                groups: zones,
            },
            GroupLayer {
                id: "bloc".to_owned(),
                over: Some("country".to_owned()),
                groups: blocs,
            },
        ],
        area_colors,
        place_kinds: vec![place_kind("capital", CAPITAL_COLOR), place_kind("city", CITY_COLOR)],
        places,
        backgrounds: vec![Background {
            id: RELIEF.to_owned(),
            placement: ImagePlacement::default(),
            image: relief_png().into(),
        }],
    }
}

//the provinces file's relief, an equirectangular PNG of the whole globe: each 30-degree band of latitude in its climate zone's color, shaded by a few sine ridges whose wavelengths divide the circle, so it wraps without a seam
#[cfg(test)]
fn relief_png() -> Vec<u8> {
    use std::f64::consts::{FRAC_PI_2, PI, TAU};
    let (w, h) = RELIEF_SIZE;
    let image = image::RgbImage::from_fn(w, h, |x, y| {
        let lat = FRAC_PI_2 - (y as f64 + 0.5) / h as f64 * PI;
        let lon = (x as f64 + 0.5) / w as f64 * TAU - PI;
        let band = ((lat.to_degrees() + 90.0) / 30.0) as usize;
        let zone = [0, 1, 2, 2, 1, 0][band.min(5)]; //zone_of's
        let ridges = (3.0 * lon + 2.0 * lat).sin() + 0.6 * (7.0 * lon - 5.0 * lat + 1.0).sin() + 0.35 * (19.0 * lon + 13.0 * lat + 2.0).sin();
        let shade = 0.6 + 0.3 * ridges / 1.95;
        image::Rgb(ZONES[zone].1.map(|c| (c as f64 * shade * 255.0).round() as u8)[..3].try_into().unwrap())
    });
    let mut png = Vec::new();
    image.write_to(&mut std::io::Cursor::new(&mut png), image::ImageFormat::Png).unwrap();
    png
}

//a province's climate zone, as an index into ZONES: by its country's band of latitude
#[cfg(test)]
fn zone_of(area: AreaId) -> usize {
    let c = country_of(area);
    if is_polar_cap(c) {
        return 0;
    }
    let band = c / 100; //0..6, south to north
    [0, 1, 2, 2, 1, 0][band as usize]
}

//a province's id: its row and column on the grid, the polar caps named
#[cfg(test)]
fn province_id(area: AreaId) -> String {
    let cols = 360 / PROVINCE_STEP_DEG;
    match country_of(area) {
        c if c == POLAR_CAPS[0] => "antarctic".to_owned(),
        c if c == POLAR_CAPS[1] => "arctic".to_owned(),
        _ => format!("p{}-{}", area.0 / cols, area.0 % cols),
    }
}

#[cfg(test)]
fn province_grid() -> MapBuilder {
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
                id: None,
            });
        }
    }
    //the polar caps, walked with the pole on the left
    builder.areas.push(Area {
        cycles: vec![(0..cols).rev().map(|c| (eastward(0, c), true)).collect()],
        tag: builder.areas.len() as u64,
        id: None,
    });
    builder.areas.push(Area {
        cycles: vec![(0..cols).map(|c| (eastward(rows, c), false)).collect()],
        tag: builder.areas.len() as u64,
        id: None,
    });
    for (a, area) in builder.areas.iter_mut().enumerate() {
        area.id = Some(province_id(AreaId(a as u32)));
    }
    builder
}

//the id of a province's country group: the polar caps are countries of their own
#[cfg(test)]
fn country_id(area: AreaId) -> String {
    match country_of(area) {
        c if c == POLAR_CAPS[0] => "antarctic".to_owned(),
        c if c == POLAR_CAPS[1] => "arctic".to_owned(),
        c => format!("country-{c}"),
    }
}

//Demo::BordersAndPicking's styling for a picked province: it and its neighbors filled, the borders it shares picked out. every lookup is a table the Map derived at build time
fn province_highlight(map: &Map, area: AreaId) -> (Vec<(AreaId, [f32; 4])>, Vec<EdgeId>) {
    let mut areas = vec![(area, HOVERED_COLOR)];
    let mut edges = Vec::new();
    for &neighbor in map.neighbors(area) {
        areas.push((neighbor, NEIGHBOR_COLOR));
        edges.extend_from_slice(map.border_edges(area, neighbor));
    }
    (areas, edges)
}

//write a picked province's highlight into the mode, or take it back out, back to base, the areas' colors under it. only the handful of areas and edges around it change, so a view uploads just those
fn set_highlight(mode: &mut MapMode, map: &Map, base: &[[f32; 4]], area: AreaId, on: bool) {
    let (areas, edges) = province_highlight(map, area);
    for (a, color) in areas {
        mode.set_area_color(a, if on { color } else { base[a.index()] });
    }
    for e in edges {
        mode.set_edge_style(e, on.then_some(HOVER_BORDER));
    }
}

//Demo::BordersAndPicking's "country" of a province: the COUNTRY_DEG block it sits in, with each polar cap a country of its own
fn country_of(area: AreaId) -> u32 {
    let step = PROVINCE_STEP_DEG;
    let (rows, cols) = (180 / step - 2, 360 / step);
    if area.0 >= rows * cols {
        return POLAR_CAPS[(area.0 - rows * cols) as usize];
    }
    let (r, c) = (area.0 / cols, area.0 % cols);
    (r * step + step) / COUNTRY_DEG * 100 + c * step / COUNTRY_DEG
}

fn is_polar_cap(group: u32) -> bool {
    POLAR_CAPS.contains(&group)
}

//a stable pseudo-random opaque color for a group id
fn group_color(group: u32) -> [f32; 4] {
    let mut rng = Rng((group as u64).wrapping_mul(0x9e3779b97f4a7c15) | 1);
    for _ in 0..2 {
        rng.next_u64(); //decorrelate neighboring seeds
    }
    [0.35 + 0.5 * rng.unit(), 0.35 + 0.5 * rng.unit(), 0.35 + 0.5 * rng.unit(), 1.0]
}

//the countries map's static styling: each province in its country's group and color, and the front line's edges, restyled every frame. the mode tells country borders from province borders itself, from the groups
struct CountryStyles {
    groups: Vec<u32>,
    colors: Vec<[f32; 4]>,
    front_line: Vec<EdgeId>,
}

fn country_styles(map: &Map) -> CountryStyles {
    let groups: Vec<u32> = (0..map.area_count() as u32).map(|a| country_of(AreaId(a))).collect();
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

//the countries map's styling: every province in its country's group and color, province borders thin and country borders thick
fn style_countries(mode: &mut MapMode, countries: &CountryStyles) {
    mode.set_area_groups(&countries.groups);
    mode.set_area_colors(&countries.colors);
    mode.set_border_style(BorderClass::WithinGroup, Some(PROVINCE_BORDER));
    mode.set_border_style(BorderClass::BetweenGroups, Some(COUNTRY_BORDER));
}

//Demo::PoliticalMap's world: which provinces are sea (a fixed pattern of continents), and who owns each land province. owner is the group, so the mode reclassifies the borders around a province when it changes hands
struct Political {
    owner: Vec<u32>, //per AreaId; WATER for the sea
    nations: u32,    //the nations are groups 0..nations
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
        let count = map.area_count();
        let mut owner: Vec<u32> = (0..count)
            .map(|a| if Self::is_water(map, AreaId(a as u32)) { WATER } else { UNOWNED })
            .collect();
        let mut queue = VecDeque::new();
        let mut nations: u32 = 0;
        for _ in 0..NATIONS * 20 {
            let a = rng.below(count);
            if (nations as usize) < NATIONS && owner[a] == UNOWNED {
                owner[a] = nations;
                queue.push_back(a);
                nations += 1;
            }
        }
        loop {
            while let Some(a) = queue.pop_front() {
                for &n in map.neighbors(AreaId(a as u32)) {
                    if owner[n.index()] == UNOWNED {
                        owner[n.index()] = owner[a];
                        queue.push_back(n.index());
                    }
                }
            }
            let Some(island) = (0..count).find(|&a| owner[a] == UNOWNED) else {
                break;
            };
            owner[island] = nations;
            queue.push_back(island);
            nations += 1;
        }
        Self {
            owner,
            nations,
            last_tick: Instant::now(),
            flips: 0,
        }
    }

    //every land province with a land neighbor of another nation, paired with that neighbor's owner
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

    //hand FLIPS_PER_TICK random frontier provinces to the neighbor across their border, writing just those into the mode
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

    //the mode's whole state for this world, written once: groups, colors, the border styles, the sea's own province lines hidden per edge, and each nation's name as its group's label in the given style, which every view moves to follow the nation's borders as provinces change hands
    fn style(&self, map: &Map, mode: &mut MapMode, name: AreaLabelStyle) {
        for nation in 0..self.nations {
            mode.set_group_label(nation, Some(AreaLabel::new(place_name(nation as u64, Script::Latin, 3), name)));
        }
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

//Demo::PoliticalMap: a war on a political map whose nations trade frontier provinces every POLITICAL_TICK (Political::tick), their names following their borders. each of the war's own ticks a few frontier provinces are occupied by the nation across their border (stripes in the occupier's color), contested (crosshatch) or claimed by it (dots in its color), and once too many are marked the longest-held marks are lifted, each a single set_area_pattern. the sea has no fill, so the globe shows through it, and the waters along the coast are blockaded: hatched over that nothing
struct War {
    world: Political,
    marks: Vec<Option<Pattern>>, //per AreaId, the land provinces' marks
    held: VecDeque<AreaId>,      //the marked provinces, longest-held first
    last_tick: Instant,
}

impl War {
    fn new(map: &Map, mode: &mut MapMode, font: FontId, rng: &mut Rng) -> Self {
        let world = Political::new(map, rng);
        world.style(map, mode, nation_names(font));
        for a in (0..map.area_count() as u32).map(AreaId) {
            if world.owner[a.index()] != WATER {
                continue;
            }
            mode.set_area_color(a, TRANSPARENT);
            if map.neighbors(a).iter().any(|n| world.owner[n.index()] != WATER) {
                mode.set_area_pattern(a, Some(AreaPattern::new(Pattern::BackStripes, BLOCKADE)));
            }
        }
        Self {
            marks: vec![None; map.area_count()],
            world,
            held: VecDeque::new(),
            last_tick: Instant::now(),
        }
    }

    fn tick(&mut self, map: &Map, mode: &mut MapMode, rng: &mut Rng) {
        let mut frontier = self.world.frontier(map);
        frontier.retain(|(a, _)| self.marks[a.index()].is_none());
        for _ in 0..MARKS_PER_TICK.min(frontier.len()) {
            let (a, theirs) = frontier.swap_remove(rng.below(frontier.len()));
            let mark = match rng.below(10) {
                0..6 => AreaPattern::new(Pattern::Stripes, group_color(theirs)),
                6..8 => AreaPattern::new(Pattern::Crosshatch, CONTESTED),
                _ => AreaPattern::new(Pattern::Dots, group_color(theirs)),
            };
            mode.set_area_pattern(a, Some(mark));
            self.marks[a.index()] = Some(mark.pattern);
            self.held.push_back(a);
        }
        while self.held.len() > MAX_MARKED {
            let a = self.held.pop_front().expect("over the limit, so not empty");
            mode.set_area_pattern(a, None);
            self.marks[a.index()] = None;
        }
    }

    fn count(&self, pattern: Pattern) -> usize {
        self.marks.iter().filter(|&&m| m == Some(pattern)).count()
    }
}

//the showcases' marker icons, in the Bruhl's atlas
#[derive(Clone, Copy)]
struct Icons {
    city: IconId,
    army: IconId, //an arrow pointing up, with a masked banner
    general: IconId,
    unit: IconId, //a soldier, with a masked tabard
}

impl Icons {
    fn add(core: &mut Bruhl) -> Self {
        let mut add = |(image, mask): (DecodedImage, Option<DecodedImage>)| core.add_icon(image, mask).expect("a small icon fits the atlas");
        Self {
            city: add((icon_image(in_tower), None)),
            army: add(masked(paint_army)),
            general: add((icon_image(in_star), None)),
            unit: add(masked(paint_unit)),
        }
    }
}

const RIM: f32 = 0.13; //an icon's dark rim, in the shape's units
const RIM_SHADE: [f32; 3] = [0.15; 3];

//one point of a painted icon: its color and how much of it the marker's secondary color recolors
#[derive(Clone, Copy)]
struct Paint {
    rgb: [f32; 3],
    mask: f32,
}

const fn plain(rgb: [f32; 3]) -> Paint {
    Paint { rgb, mask: 0.0 }
}

//an ICON_SIDE-square icon and its recolor mask, painted by a function over [-1, 1]² (y up) giving the paint at a point, None outside the shape, anti-aliased by 4 × 4 supersampling
fn paint_icon(paint: impl Fn(f32, f32) -> Option<Paint>) -> (DecodedImage, DecodedImage) {
    const SAMPLES: u32 = 4;
    let n = ICON_SIDE;
    let mut rgba = Vec::with_capacity((4 * n * n) as usize);
    let mut mask = Vec::with_capacity((4 * n * n) as usize);
    let byte = |v: f32| (v * 255.0).round() as u8;
    for py in 0..n {
        for px in 0..n {
            let (mut covered, mut rgb, mut weight) = (0.0_f32, [0.0_f32; 3], 0.0_f32);
            for sy in 0..SAMPLES {
                for sx in 0..SAMPLES {
                    let x = 2.0 * (px as f32 + (sx as f32 + 0.5) / SAMPLES as f32) / n as f32 - 1.0;
                    let y = 1.0 - 2.0 * (py as f32 + (sy as f32 + 0.5) / SAMPLES as f32) / n as f32;
                    if let Some(p) = paint(x, y) {
                        covered += 1.0;
                        for (sum, c) in rgb.iter_mut().zip(p.rgb) {
                            *sum += c;
                        }
                        weight += p.mask;
                    }
                }
            }
            let inv = if covered > 0.0 { 1.0 / covered } else { 0.0 };
            let alpha = byte(covered / (SAMPLES * SAMPLES) as f32);
            rgba.extend_from_slice(&[byte(rgb[0] * inv), byte(rgb[1] * inv), byte(rgb[2] * inv), alpha]);
            let w = byte(weight * inv);
            mask.extend_from_slice(&[w, w, w, alpha]);
        }
    }
    let image = |rgba| DecodedImage { width: n, height: n, rgba };
    (image(rgba), image(mask))
}

fn masked(paint: fn(f32, f32) -> Option<Paint>) -> (DecodedImage, Option<DecodedImage>) {
    let (image, mask) = paint_icon(paint);
    (image, Some(mask))
}

//whether (x, y) inside a shape lies within RIM of its edge
fn on_rim(inside: impl Fn(f32, f32) -> bool, x: f32, y: f32) -> bool {
    (0..8).any(|k| {
        let a = k as f32 * std::f32::consts::FRAC_PI_4;
        !inside(x + RIM * a.cos(), y + RIM * a.sin())
    })
}

//a shape given by its inside test, white with a dark rim, so a marker's color tints the shape and nothing around it
fn icon_image(inside: fn(f32, f32) -> bool) -> DecodedImage {
    paint_icon(|x, y| inside(x, y).then(|| plain(if on_rim(inside, x, y) { RIM_SHADE } else { [1.0; 3] }))).0
}

//an arrow pointing up: a steel head over a banner shaft the mask recolors
fn paint_army(x: f32, y: f32) -> Option<Paint> {
    const ARROW: [(f32, f32); 7] = [
        (0.0, 0.95),
        (0.8, 0.0),
        (0.33, 0.0),
        (0.33, -0.9),
        (-0.33, -0.9),
        (-0.33, 0.0),
        (-0.8, 0.0),
    ];
    let inside = |x, y| in_polygon(&ARROW, x, y);
    if !inside(x, y) {
        return None;
    }
    Some(if on_rim(inside, x, y) {
        plain(RIM_SHADE)
    } else if y < 0.0 {
        Paint { rgb: [1.0; 3], mask: 1.0 }
    } else {
        plain([0.78, 0.8, 0.86])
    })
}

//a soldier: a steel helmet over a face, a tabard the mask recolors, with an unmasked gold stripe and a brown belt
fn paint_unit(x: f32, y: f32) -> Option<Paint> {
    let in_head = |x: f32, y: f32| x * x + (y - 0.45) * (y - 0.45) <= 0.3 * 0.3;
    let in_tabard = |x: f32, y: f32| (-0.92..=0.12).contains(&y) && x.abs() <= 0.36 + 0.22 * (0.12 - y) / 1.04;
    let inside = |x, y| in_head(x, y) || in_tabard(x, y);
    if !inside(x, y) {
        return None;
    }
    Some(if on_rim(inside, x, y) {
        plain(RIM_SHADE)
    } else if in_head(x, y) {
        plain(if y > 0.47 { [0.72, 0.74, 0.8] } else { [0.94, 0.78, 0.62] })
    } else if (y + 0.38).abs() < 0.07 {
        plain([0.42, 0.27, 0.13])
    } else if x.abs() < 0.07 && y > -0.31 {
        plain([0.95, 0.8, 0.3])
    } else {
        Paint { rgb: [0.97; 3], mask: 1.0 }
    })
}

//a tower with three merlons and a door
fn in_tower(x: f32, y: f32) -> bool {
    let body = x.abs() <= 0.55 && (-0.9..=0.4).contains(&y);
    let merlon = (0.4..=0.85).contains(&y) && [-0.42, 0.0, 0.42].iter().any(|&c| (x - c).abs() <= 0.13);
    let door = x.abs() <= 0.17 && y <= -0.45;
    (body || merlon) && !door
}

//a five-pointed star, point up
fn in_star(x: f32, y: f32) -> bool {
    let corners: [(f32, f32); 10] = std::array::from_fn(|k| {
        let r = if k % 2 == 0 { 1.0 } else { 0.42 };
        let a = std::f32::consts::FRAC_PI_2 + k as f32 * std::f32::consts::PI / 5.0;
        (r * a.cos(), r * a.sin() - 0.08)
    });
    in_polygon(&corners, x, y)
}

//whether (x, y) is inside the polygon, by even-odd crossings of a ray toward +x
fn in_polygon(corners: &[(f32, f32)], x: f32, y: f32) -> bool {
    let mut inside = false;
    for i in 0..corners.len() {
        let (a, b) = (corners[i], corners[(i + 1) % corners.len()]);
        if (a.1 > y) != (b.1 > y) && x < a.0 + (y - a.1) / (b.1 - a.1) * (b.0 - a.0) {
            inside = !inside;
        }
    }
    inside
}

//Demo::WorldMap's armies: the cities' set and one set per faction, each army a marker following its route, which its set also draws as a path. on reaching the end of its route an army plans a new one from where it stands
struct Armies {
    first_set: usize, //the cities' index among the showcase's marker sets; one set per faction follows it
    armies: Vec<Army>,
    last_step: Instant,
    replans: usize, //routes replanned on the last step
}

struct Army {
    set: usize,
    marker: MarkerId,
    path: PathId,
    general: bool, //drawn upright; the rest turn along their route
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
    let east = local_east(p);
    let north = p.cross(east);
    let dir = north * bearing.cos() + east * bearing.sin();
    (p * dist.cos() + dir * dist.sin()).normalize()
}

//the bearing at p (0 = north, clockwise toward east) of the great circle toward q
fn bearing_toward(p: DVec3, q: DVec3) -> f64 {
    let east = local_east(p);
    let t = q - p * p.dot(q);
    t.dot(east).atan2(t.dot(p.cross(east)))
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
    //the cities' set and the factions', appended to sets
    fn new(sets: &mut Vec<Markers>, icons: Icons, rng: &mut Rng) -> Self {
        let first_set = sets.len();
        let mut cities = Markers::new();
        for i in 0..CITIES {
            let capital = i < FACTION_COLORS.len();
            let size = MarkerSize::Surface {
                radius_rad: if capital { CAPITAL_RADIUS_RAD } else { CITY_RADIUS_RAD },
                min_px: CITY_MIN_PX,
                max_px: CITY_MAX_PX,
            };
            cities.add(Marker {
                z: MARKER_Z + capital as i32,
                tag: i as u64,
                ..Marker::new(random_unit(rng), MarkerStyle::icon(icons.city, CITY_COLOR, 0.0).with_size(size))
            });
        }
        sets.push(cities);
        let mut armies = Vec::new();
        for (faction, &color) in FACTION_COLORS.iter().enumerate() {
            let mut set = Markers::new();
            let home = random_unit(rng);
            for i in 0..ARMIES_PER_FACTION {
                let start = travel(home, std::f64::consts::TAU * rng.unit() as f64, 0.5 * rng.unit() as f64);
                let (route, heading) = plan_route(start, std::f64::consts::TAU * rng.unit() as f64, rng);
                let general = i == 0;
                let (style, rotation) = if general {
                    (MarkerStyle::icon(icons.general, color, GENERAL_ICON_RADIUS), Rotation::ScreenUp)
                } else {
                    let style = MarkerStyle::icon(icons.army, WHITE, ARMY_ICON_RADIUS).with_secondary(color);
                    (style, Rotation::Bearing(bearing_toward(route[0], route[1]) as f32))
                };
                let marker = set.add(Marker {
                    rotation,
                    z: ARMY_Z + general as i32,
                    tag: i as u64,
                    ..Marker::new(start, style)
                });
                let path = set.add_path(route.clone(), route_style(faction));
                set.set_path_z(path, ARMY_Z);
                armies.push(Army {
                    set: first_set + 1 + faction,
                    marker,
                    path,
                    general,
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
            first_set,
            armies,
            last_step: Instant::now(),
            replans: 0,
        }
    }

    //march every army on by the time since the last step, writing each new position and heading into its set; an army at the end of its route plans the next one, reshaping its path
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
            if !army.general {
                sets[army.set].set_rotation(army.marker, Rotation::Bearing(bearing_toward(pos, b) as f32));
            }
        }
    }
}

//Demo::BordersAndPicking's scene over the provinces file: its layers in turn (countries, climate zones, then blocs of countries, a layer nested over the countries), each styled into the mode in one call, with the thick borders between the layer's groups; the file's places, cities and capitals each drawn in its kind's color over a halo that is not pickable, so a pick on the halo falls through to the province under it, and armies standing on their routes. whatever the cursor picks is highlighted (a province with its neighbors and shared borders), and put back when the cursor moves on
struct Picking {
    first_set: usize,                            //the cities' index among the showcase's marker sets; the armies' set is the next one
    hovered: Option<(HitTarget, Option<Saved>)>, //the hit names its set as in [cities, armies], with the style its highlight replaced
    pick_time: f64,                              //seconds the last pick took
    layer: usize,                                //the provinces file's layer shown, or its relief past the last
    shown_since: Instant,
    base: (Vec<[f32; 4]>, Vec<u32>), //the layer's area colors and groups, under the highlight
}

#[derive(Clone, Copy)]
enum Saved {
    Marker(MarkerStyle),
    Path(LineStyle),
}

impl Picking {
    //the cities' and armies' sets, appended to sets. the cities are the provinces file's places, each tagged with its index there
    fn new(sets: &mut Vec<Markers>, rng: &mut Rng) -> Self {
        let first_set = sets.len();
        let file = provinces();
        let mut cities = Markers::new();
        for (i, place) in file.places.iter().enumerate() {
            let pos = place.pos();
            let capital = place.kind == "capital";
            let color = file.place_kind(&place.kind).map_or(CITY_COLOR, |k| k.color);
            cities.add(Marker {
                z: MARKER_Z - 1,
                pickable: false,
                ..Marker::new(pos, HALO)
            });
            cities.add(Marker {
                z: MARKER_Z + capital as i32,
                tag: i as u64,
                ..Marker::new(pos, MarkerStyle::disk(color, if capital { CAPITAL_RADIUS } else { CITY_RADIUS }))
            });
        }
        let mut armies = Markers::new();
        for i in 0..PICK_ARMIES {
            let faction = i % FACTION_COLORS.len();
            let (route, _) = plan_route(random_unit(rng), std::f64::consts::TAU * rng.unit() as f64, rng);
            armies.add(Marker {
                tag: i as u64,
                z: ARMY_Z,
                ..Marker::new(route[0], MarkerStyle::disk(FACTION_COLORS[faction], GENERAL_RADIUS))
            });
            let [r, g, b, _] = FACTION_COLORS[faction];
            let path = armies.add_path(route, LineStyle::dashed([r, g, b, 0.9], 2.5, ROUTE_DASH));
            armies.set_path_z(path, ARMY_Z);
        }
        sets.push(cities);
        sets.push(armies);
        Self {
            first_set,
            hovered: None,
            pick_time: 0.0,
            layer: 0,
            shown_since: Instant::now(),
            base: Default::default(),
        }
    }

    //the layer whose groups the borders are drawn by: the shown one, or the countries over the relief
    fn layer_id(&self) -> &'static str {
        provinces().layers.get(self.layer).map_or(RELIEF_LAYER, |l| l.id.as_str())
    }

    //style the mode by the shown layer: one call writes every area's color and group, and the mode reclassifies the borders from the groups. past the last layer, the file's relief instead of fills, under the country borders. a highlight goes back over it
    fn style(&mut self, mode: &mut MapMode, map: &Map) {
        let file = provinces();
        let layer = self.layer_id();
        self.base = file.area_style(Some(layer));
        if self.layer < file.layers.len() {
            mode.set_file_style(file, Some(layer));
            mode.set_background(None);
        } else {
            self.base.0.fill(TRANSPARENT);
            mode.set_area_colors(&self.base.0);
            mode.set_area_groups(&self.base.1);
            mode.set_background(Some(RELIEF)); //the Bruhl loaded it from the file
        }
        mode.set_border_style(BorderClass::WithinGroup, Some(PROVINCE_BORDER));
        mode.set_border_style(BorderClass::BetweenGroups, Some(COUNTRY_BORDER));
        if let Some((HitTarget::Area(a), _)) = self.hovered {
            set_highlight(mode, map, &self.base.0, a, true);
        }
    }

    //every LAYER_PERIOD, the next layer
    fn step(&mut self, mode: &mut MapMode, map: &Map) {
        if self.shown_since.elapsed().as_secs_f64() >= LAYER_PERIOD {
            self.layer = (self.layer + 1) % (provinces().layers.len() + 1);
            self.shown_since = Instant::now();
            self.style(mode, map);
        }
    }

    //move the highlight to what is now under the cursor; nothing is written while it stays on the same thing
    fn hover(&mut self, target: Option<HitTarget>, sets: &mut [Markers], mode: &mut MapMode, map: &Map) {
        if self.hovered.map(|(t, _)| t) == target {
            return;
        }
        if let Some((old, saved)) = self.hovered.take() {
            match (old, saved) {
                (HitTarget::Marker { set, id }, Some(Saved::Marker(style))) => sets[set].set_style(id, style),
                (HitTarget::Path { set, id }, Some(Saved::Path(style))) => sets[set].set_path_style(id, style),
                (HitTarget::Edge(e), _) => mode.set_edge_style(e, None),
                (HitTarget::Area(a), _) => set_highlight(mode, map, &self.base.0, a, false),
                _ => {}
            }
        }
        let Some(target) = target else { return };
        let saved = match target {
            HitTarget::Marker { set, id } => sets[set].get(id).map(|m| m.style).map(|style| {
                let size = match style.size {
                    MarkerSize::Px(r) => MarkerSize::Px(r + 3.0),
                    size => size,
                };
                sets[set].set_style(
                    id,
                    MarkerStyle {
                        color: PICKED_MARKER,
                        size,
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
                set_highlight(mode, map, &self.base.0, a, true);
                None
            }
        };
        self.hovered = Some((target, saved));
    }

    //what the highlight is on, for the readout
    fn describe(&self, sets: &[Markers], map: &Map) -> String {
        let file = provinces();
        let layer = self.layer_id();
        let what = match self.hovered.map(|(t, _)| t) {
            None => return "hover a city, an army, its route, a border or a province; a city's halo is not pickable".to_owned(),
            Some(HitTarget::Marker { set: 0, id }) => {
                let place = &file.places[sets[0].get(id).map_or(0, |m| m.tag as usize)];
                let area = map.area_at(place.pos(), PROBE_OFFSET).and_then(|a| map.area_id(a)).unwrap_or("-");
                format!("{} ({}) in province {area}", place.id, place.kind)
            }
            Some(HitTarget::Marker { id, .. }) => format!("army {}", sets[1].get(id).map_or(0, |m| m.tag)),
            Some(HitTarget::Path { .. }) => "an army's route".to_owned(),
            Some(HitTarget::Edge(e)) => {
                let groups = &self.base.1;
                let class = map.edge_sides(e).class(|a| groups[a.index()]);
                let between = if class == BorderClass::WithinGroup { "province" } else { layer };
                format!("edge {}: a {between} border", e.0)
            }
            Some(HitTarget::Area(a)) => {
                let id = map.area_id(a).unwrap_or_default();
                let groups: Vec<String> = file
                    .layers
                    .iter()
                    .map(|l| format!("{} {}", l.id, l.group_of(id).map_or("-", |g| &l.groups[g].id)))
                    .collect();
                format!(
                    "province {id} ({}): {} neighbors, {} border edges",
                    groups.join(", "),
                    map.neighbors(a).len(),
                    map.neighbors(a).iter().map(|&n| map.border_edges(a, n).len()).sum::<usize>()
                )
            }
        };
        let shown = match file.layers.get(self.layer) {
            Some(_) => format!("{layer} layer"),
            None => format!("the file's {RELIEF} background, {layer} borders"),
        };
        format!("{shown}; {what}, picked in {:.1} µs", self.pick_time * 1e6)
    }
}

//Demo::WorldMap's icons: everything in one Markers set, the needle the only marker written per frame
struct IconsDemo {
    set: usize, //its index among the showcase's marker sets
    needle: MarkerId,
}

impl IconsDemo {
    //the set, appended to sets
    fn new(sets: &mut Vec<Markers>, icons: Icons) -> Self {
        let deg = |lat: f64, lon: f64| lat_lon_to_unit(lat.to_radians(), lon.to_radians());
        let mut set = Markers::new();
        let arrow = |color| MarkerStyle::icon(icons.army, WHITE, 11.0).with_secondary(color);
        //each ring arrow faces straight out from the center, a fixed bearing on the surface that every projection turns its own way
        let center = deg(COMPASS_CENTER_DEG.0, COMPASS_CENTER_DEG.1);
        for k in 0..COMPASS_ARROWS {
            let pos = travel(center, std::f64::consts::TAU * k as f64 / COMPASS_ARROWS as f64, COMPASS_RADIUS);
            let outward = bearing_toward(pos, center) + std::f64::consts::PI;
            set.add(Marker {
                rotation: Rotation::Bearing(outward as f32),
                ..Marker::new(pos, arrow(COMPASS_COLOR))
            });
        }
        let needle = set.add(Marker::new(center, MarkerStyle::icon(icons.army, NEEDLE_COLOR, 12.0)));
        for k in 0..5 {
            set.add(Marker {
                rotation: Rotation::Bearing(0.0),
                ..Marker::new(deg(NORTH_ROW_LAT_DEG, -26.0 + 5.0 * k as f64), arrow(SURFACE_COLOR))
            });
        }
        for (faction, &color) in FACTION_COLORS.iter().enumerate() {
            for k in 0..UNITS_PER_FACTION {
                let lon = -24.0 + 3.0 * (faction * UNITS_PER_FACTION + k) as f64;
                let style = MarkerStyle::icon(icons.unit, WHITE, UNIT_RADIUS).with_secondary(color);
                set.add(Marker::new(deg(UNITS_LAT_DEG, lon), style));
            }
        }
        for k in 0..7 {
            let lat = 12.0 + 6.0 * k as f64;
            set.add(Marker::new(deg(lat, SIZES_LON_DEG.0), MarkerStyle::disk(PX_COLOR, 7.0)));
            let size = MarkerSize::Surface {
                radius_rad: 0.03,
                min_px: 0.0,
                max_px: 40.0,
            };
            set.add(Marker::new(
                deg(lat, SIZES_LON_DEG.1),
                MarkerStyle::disk(SURFACE_COLOR, 0.0).with_size(size),
            ));
        }
        sets.push(set);
        Self { set: sets.len() - 1, needle }
    }

    //turn the needle on screen; a turn rewrites its one instance
    fn step(&self, sets: &mut [Markers], seconds: f64) {
        sets[self.set].set_rotation(self.needle, Rotation::Screen(seconds as f32 * NEEDLE_RATE));
    }
}

//the scripts the showcase names places in
#[derive(Clone, Copy)]
enum Script {
    Latin,
    Cyrillic,
    Greek,
}

//a made-up place name of a few syllables, the same for the same seed
fn place_name(seed: u64, script: Script, syllables: usize) -> String {
    const LATIN: [&str; 16] = [
        "val", "dor", "ka", "mar", "sel", "tin", "bra", "nor", "ul", "vey", "os", "ria", "len", "gar", "mo", "thi",
    ];
    const CYRILLIC: [&str; 12] = ["но", "во", "гра", "бе", "ло", "яр", "поль", "ми", "ра", "ла", "зе", "ск"];
    const GREEK: [&str; 12] = ["αρ", "γυ", "ρο", "πο", "λη", "θα", "λα", "σι", "νε", "κο", "ρι", "μη"];
    let table: &[&str] = match script {
        Script::Latin => &LATIN,
        Script::Cyrillic => &CYRILLIC,
        Script::Greek => &GREEK,
    };
    let mut rng = Rng(seed.wrapping_mul(0x9e3779b97f4a7c15) | 1);
    for _ in 0..3 {
        rng.next_u64(); //decorrelate neighboring seeds
    }
    let name: String = (0..syllables).map(|_| table[rng.below(table.len())]).collect();
    let mut chars = name.chars();
    chars.next().map(|c| c.to_uppercase().chain(chars).collect()).unwrap_or_default()
}

//Demo::Labels: a political world of its own, each nation's name painted on the map along a curve through it (a warped curved group label), traced again on the surface whenever the nation's borders shift, on its own z under every other name and marker and ignoring placement, so it always shows, and the provinces' names (area labels) over it as the view zooms in; cities, each named beside its disk (above and to the right where that is clear, else the next clear one of the eight places round it) in one of three scripts, ranked by population, the largest the capital, whose label carries its population, rewritten every frame; rivers and a road, drawn as marker paths, named along them by path labels; and the equator, a run of the map's own edges strung together by Map::edge_chains, named along it at the view's longitude. the cities' disks and the paths share one marker set, all their names one label set
struct LabelsDemo {
    world: Political,
    set: usize,   //the cities', rivers' and road's marker set among the showcase's
    names: usize, //their names' and the equator's label set among its label sets
    capital: LabelId,
    capital_name: String,
    equator: LabelId,
    last_tick: Instant,
}

impl LabelsDemo {
    //the world styled into mode, its sets appended to sets and labels, the cities scattered around center
    #[allow(clippy::too_many_arguments)]
    fn new(map: &Map, mode: &mut MapMode, sets: &mut Vec<Markers>, labels: &mut Vec<Labels>, font: FontId, center: DVec3, rng: &mut Rng) -> Self {
        let world = Political::new(map, rng);
        let nation = AreaLabelStyle::new(font, NATION_NAME, 0.0, 0.0) //never hidden by its size; max_px only counts with hide_above_max
            .with_halo(NAME_HALO, 0.08)
            .with_collision(Collision::Ignore)
            .curved()
            .warped(); //on AREA_NAME_Z, under every other label and marker, and ignoring, so it always shows
        world.style(map, mode, nation);
        let province = AreaLabelStyle::new(font, [0.08, 0.06, 0.1, 0.9], 9.0, 13.0)
            .with_halo([1.0, 1.0, 1.0, 0.45], 1.5)
            .with_z(MARKER_Z);
        for a in (0..map.area_count() as u32).map(AreaId) {
            if world.owner[a.index()] != WATER {
                mode.set_area_label(a, Some(AreaLabel::new(place_name(a.0 as u64, Script::Latin, 2), province)));
            }
        }
        let mut set = Markers::new();
        let mut names = Labels::new();
        let mut capital = None;
        let mut capital_name = String::new();
        for i in 0..LABEL_CITIES {
            let pos = travel(
                center,
                std::f64::consts::TAU * rng.unit() as f64,
                LABEL_CITY_REACH * (rng.unit() as f64).sqrt(),
            );
            let script = [Script::Latin, Script::Cyrillic, Script::Greek][i % 3];
            let name = place_name(1000 + i as u64, script, 2 + i % 2);
            let large = i < 6;
            let radius = if large { 5.0 } else { 3.5 };
            let disk = set.add(Marker::new(pos, MarkerStyle::disk(CITY_COLOR, radius)));
            let style = LabelStyle::new(font, if large { 15.0 } else { 12.0 }, WHITE).with_halo(NAME_HALO, 2.0);
            let [own, fallbacks @ ..] = LabelPlace::around(radius + CITY_NAME_GAP);
            let id = names.add(Label {
                offset: own.offset,
                align: own.align,
                fallbacks: fallbacks.into(),
                priority: CITY_PRIORITY + (LABEL_CITIES - i) as i32,
                z: MARKER_Z,
                attached: Some(MarkerRef::new(&set, disk)),
                ..Label::new(pos, name.clone(), style)
            });
            if i == 0 {
                (capital, capital_name) = (Some(id), name);
            }
        }
        let river = LabelStyle::new(font, 12.0, RIVER_NAME).with_halo(PALE_HALO, 2.0);
        let mut made = 0;
        for seed in 0..RIVERS * 50 {
            if made == RIVERS {
                break;
            }
            let Some(points) = world.wander(map, rng, RIVER_STEPS, true) else {
                continue;
            };
            set.add_path(points.clone(), LineStyle::solid(RIVER_COLOR, 2.0));
            names.add(Label {
                offset: [0.0, -8.0],
                priority: 50,
                ..Label::along(points, place_name(500 + seed as u64, Script::Latin, 2), river)
            });
            made += 1;
        }
        if let Some(road) = (0..50).find_map(|_| world.wander(map, rng, 3 * RIVER_STEPS, false)) {
            set.add_path(road.clone(), ROAD);
            names.add(Label {
                offset: [0.0, 9.0],
                priority: 60,
                ..Label::along(road, "Amber Road", LabelStyle::new(font, 13.0, ROAD_NAME).with_halo(PALE_HALO, 2.0))
            });
        }
        let on_equator = |v: VertexId| map.vertices()[v.index()].pos.y.abs() < 1e-9;
        let equator_edges: Vec<EdgeId> = (0..map.edges().len() as u32)
            .map(EdgeId)
            .filter(|&e| on_equator(map.edges()[e.index()].v0) && on_equator(map.edges()[e.index()].v1))
            .collect();
        for &e in &equator_edges {
            mode.set_edge_style(e, Some(EQUATOR));
        }
        let ring = map
            .edge_chains(&equator_edges)
            .into_iter()
            .next()
            .expect("the province grid has an equator");
        let equator = names.add(Label {
            offset: [0.0, 9.0],
            priority: 40,
            ..Label::along(ring, "Equator", LabelStyle::new(font, 12.0, WHITE).with_halo(NAME_HALO, 2.0))
        });
        sets.push(set);
        labels.push(names);
        Self {
            world,
            set: sets.len() - 1,
            names: labels.len() - 1,
            capital: capital.expect("there are cities"),
            capital_name,
            equator,
            last_tick: Instant::now(),
        }
    }

    //the capital's population grows; its label's new text lays out only cached glyphs and rewrites the label in place
    fn step(&self, labels: &mut [Labels], seconds: f64) {
        let population = (CAPITAL_POPULATION * (GROWTH_PER_SECOND * seconds).exp()) as u64;
        labels[self.names].set_text(self.capital, &format!("{} · {}", self.capital_name, population));
    }
}

//Demo::PoliticalMap's nation names
fn nation_names(font: FontId) -> AreaLabelStyle {
    AreaLabelStyle::new(font, NATION_NAME, 10.0, 34.0).with_halo(NAME_HALO, 2.0)
}

impl Political {
    //a meandering line over land from a random land province's anchor, steps of RIVER_STEP_RAD with the heading drifting: a river runs until it reaches the sea, taking the step into it, a road until it would; None when it ends within half its steps
    fn wander(&self, map: &Map, rng: &mut Rng, steps: usize, to_sea: bool) -> Option<Vec<DVec3>> {
        let land = |p: DVec3| map.area_at(p, PROBE_OFFSET).is_some_and(|a| self.owner[a.index()] != WATER);
        let start = AreaId(rng.below(map.area_count()) as u32);
        if self.owner[start.index()] == WATER {
            return None;
        }
        let mut points = vec![map.area_anchor(start).pos];
        let mut bearing = std::f64::consts::TAU * rng.unit() as f64;
        for _ in 0..steps {
            bearing += (rng.unit() as f64 - 0.5) * 0.7;
            let next = travel(*points.last().expect("starts with a point"), bearing, RIVER_STEP_RAD);
            if !land(next) {
                if to_sea {
                    points.push(next);
                }
                break;
            }
            points.push(next);
        }
        (points.len() > steps / 2).then_some(points)
    }
}

//Demo::WarpedLettering: one map lettered two ways side by side. north of the equator everything is painted on the map: the countries' names (warped curved group labels, fitted once to each whole country on the surface, on their own z under the rest), cities as tower decals named by warped labels, units as arrow decals facing their bearings, a river named along it on the surface; south of it the mirror image, the same names, towers, units and river, flat: names fitted to their room on screen, icons and names upright and pixel-sized. the cities' names are on the towers' and units' z, each attached to its tower, so they keep clear of every other tower and unit. under a slow zoom and a turn round the globe, the painted lettering foreshortens toward the globe's limb (cut at it), stretches toward the Mercator pole and grows and shrinks with the zoom, while the flat stays put on screen. one painted city sits on the antimeridian, its name across it on the flat maps
struct WarpedDemo {
    set: usize,   //the towers', units' and rivers' marker set among the showcase's
    names: usize, //the cities' and rivers' label set among its label sets
}

impl WarpedDemo {
    fn new(map: &Map, mode: &mut MapMode, sets: &mut Vec<Markers>, labels: &mut Vec<Labels>, icons: Icons, font: FontId, rng: &mut Rng) -> Self {
        let countries = country_styles(map);
        style_countries(mode, &countries);
        let flat_nation = AreaLabelStyle::new(font, NATION_NAME, 9.0, 72.0).with_halo(NAME_HALO, 2.0).curved();
        let painted_nation = AreaLabelStyle::new(font, PAINTED_NAME, 4.0, 72.0)
            .with_halo(PAINTED_HALO, 0.08)
            .curved()
            .warped();
        let bands = 180 / COUNTRY_DEG; //country rows, south to north
        let mut named = std::collections::HashSet::new();
        for &group in &countries.groups {
            if is_polar_cap(group) || !named.insert(group) {
                continue; //the polar caps, or named already
            }
            let (band, col) = (group / 100, group % 100);
            let north = band >= bands / 2;
            let seed = band.min(bands - 1 - band) * 100 + col; //a country and its mirror across the equator share a name
            let style = if north { painted_nation } else { flat_nation };
            mode.set_group_label(group, Some(AreaLabel::new(place_name(seed as u64 + 31, Script::Latin, 3), style)));
        }
        let mut set = Markers::new();
        let mut names = Labels::new();
        let deg = |lat: f64, lon: f64| lat_lon_to_unit(lat.to_radians(), lon.to_radians());
        let painted_city = LabelStyle::warped(font, CITY_EM_RAD, PAINTED_NAME).with_halo(PAINTED_HALO, 0.1);
        let flat_city = LabelStyle::new(font, 12.0, WHITE).with_halo(NAME_HALO, 2.0);
        let mut cities: Vec<(f64, f64)> = (0..WARPED_CITIES)
            .map(|_| (8.0 + 52.0 * rng.unit() as f64, 360.0 * rng.unit() as f64 - 180.0))
            .collect();
        cities[0] = (20.0, 179.9); //on the antimeridian
        for (i, &(lat, lon)) in cities.iter().enumerate() {
            let name = place_name(2000 + i as u64, Script::Latin, 2 + i % 2);
            let priority = CITY_PRIORITY + (WARPED_CITIES - i) as i32;
            let tower = MarkerStyle::icon(icons.city, CITY_COLOR, 0.0);
            let painted = set.add(Marker::new(deg(lat, lon), tower.with_size(MarkerSize::decal(CITY_DECAL_RAD))));
            names.add(Label {
                offset: [0.0, 1.6], //em, under the tower
                priority,
                z: MARKER_Z,
                attached: Some(MarkerRef::new(&set, painted)),
                ..Label::new(deg(lat, lon), name.clone(), painted_city)
            });
            let size = MarkerSize::Surface {
                radius_rad: CITY_DECAL_RAD,
                min_px: CITY_MIN_PX,
                max_px: CITY_MAX_PX,
            };
            let flat = set.add(Marker::new(deg(-lat, lon), tower.with_size(size)));
            names.add(Label {
                offset: CITY_NAME_OFFSET,
                priority,
                z: MARKER_Z,
                attached: Some(MarkerRef::new(&set, flat)),
                ..Label::new(deg(-lat, lon), name, flat_city)
            });
        }
        for k in 0..WARPED_UNITS {
            let (lat, lon) = (25.0 + 20.0 * rng.unit() as f64, 360.0 * k as f64 / WARPED_UNITS as f64 + 7.0);
            let bearing = std::f32::consts::TAU * rng.unit();
            let color = FACTION_COLORS[k % FACTION_COLORS.len()];
            let counter = MarkerStyle::icon(icons.army, WHITE, ARMY_ICON_RADIUS).with_secondary(color);
            for (lat, size) in [(lat, MarkerSize::decal(UNIT_DECAL_RAD)), (-lat, MarkerSize::Px(ARMY_ICON_RADIUS))] {
                set.add(Marker {
                    rotation: Rotation::Bearing(bearing),
                    ..Marker::new(deg(lat, lon), counter.with_size(size))
                });
            }
        }
        let river: Vec<(f64, f64)> = (0..=24).map(|k| (35.0 + 4.0 * (k as f64 * 0.6).sin(), -40.0 + 2.5 * k as f64)).collect();
        let river_name = place_name(4242, Script::Latin, 3);
        for (north, style) in [
            (true, LabelStyle::warped(font, CITY_EM_RAD, RIVER_NAME).with_halo(PALE_HALO, 0.1)),
            (false, LabelStyle::new(font, 12.0, RIVER_NAME).with_halo(PALE_HALO, 2.0)),
        ] {
            let points: Vec<DVec3> = river.iter().map(|&(lat, lon)| deg(if north { lat } else { -lat }, lon)).collect();
            set.add_path(points.clone(), LineStyle::solid(RIVER_COLOR, 2.0));
            names.add(Label {
                offset: if north { [0.0, -0.9] } else { [0.0, -8.0] }, //above the river: em on the surface, pixels on screen
                priority: 50,
                ..Label::along(points, river_name.clone(), style)
            });
        }
        sets.push(set);
        labels.push(names);
        Self {
            set: sets.len() - 1,
            names: labels.len() - 1,
        }
    }
}

//Demo::BordersAndPicking's routes as overlay arcs: a great circle per pair, cut in two so neither half is antipodal-ambiguous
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

//Demo::Labels' slow zoom at a given second, in to where province names show and out to where the nations fit on screen, under a sway east and back that keeps the cities in view
fn labels_anchor(seconds: f64) -> (f64, f64, f64) {
    let phase = |period: f64| seconds / period * std::f64::consts::TAU;
    (
        0.35,
        0.4 + 0.3 * phase(LABEL_SWAY_PERIOD).sin(),
        1.8 + 1.1 * phase(LABEL_ZOOM_PERIOD).sin(),
    )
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
    current: Demo,                        //active showcase
    start: Instant,                       //animation clock
    last_recolor: Instant,
    rng: Rng,
    world_map: Arc<DecodedImage>,
    poly_map: Arc<Map>,       //Demo::WorldMap's regions
    province_map: Arc<Map>,   //the province grid, under the other showcases
    front_line: Vec<EdgeId>,  //Demo::BordersAndPicking: the edges restyled every frame
    routes: Vec<OverlayArc>,  //Demo::BordersAndPicking
    nuclear: NuclearExchange, //Demo::NuclearExchange; its marker and label sets are the first on the Showcase
    armies: Armies,           //Demo::WorldMap's simulation; its marker sets follow the nuclear exchange's
    icons: IconsDemo,         //Demo::WorldMap; its marker set follows the armies'
    picking: Picking,         //Demo::BordersAndPicking; its marker sets follow the icons'
    war: War,                 //Demo::PoliticalMap
    labels: LabelsDemo,       //Demo::Labels; its marker sets follow the picking showcase's, its label set the nuclear exchange's
    warped: WarpedDemo,       //Demo::WarpedLettering; its marker and label sets follow the labels showcase's
    fps: Fps,
    #[cfg(not(target_arch = "wasm32"))]
    next_frame: Instant, //when the capped frame loop paints next
    bench: Option<Bench>,
    bench_table: Option<String>, //the finished bench's table, kept on screen where the window can't close
}

//`--bench [seconds] [showcase]`, or `?bench=seconds&showcase=n` in the browser: runs every showcase (or just the one numbered, from 1) uncapped for that long each (5 s by default), prints its frame-time statistics, then quits. the browser can't quit, so there the table stays on screen, and it only runs uncapped if the browser's own frame pacing is off
struct Bench {
    seconds: f64,
    only: Option<Demo>,
    started: Instant, //when the current showcase came up
    frames: Vec<f32>, //seconds between frames, past the warm-up
    cpu: Vec<f32>,    //eframe's CPU time per frame: the app's ui and the paint, without the wait for the surface
    table: String,    //the rows printed so far
}

impl Bench {
    fn new(seconds: Option<&str>, only: Option<&str>) -> Self {
        Bench {
            seconds: seconds.and_then(|s| s.parse().ok()).unwrap_or(5.0),
            only: only
                .and_then(|s| s.parse::<usize>().ok())
                .map(|n| Demo::ALL[n.clamp(1, Demo::ALL.len()) - 1]),
            started: Instant::now(),
            frames: Vec::new(),
            cpu: Vec::new(),
            table: String::new(),
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn from_args(_cc: &eframe::CreationContext<'_>) -> Option<Self> {
        let mut args = std::env::args().skip(1);
        (args.next()? == "--bench").then(|| Bench::new(args.next().as_deref(), args.next().as_deref()))
    }

    #[cfg(target_arch = "wasm32")]
    fn from_args(cc: &eframe::CreationContext<'_>) -> Option<Self> {
        let query = &cc.integration_info.web_info.location.query_map;
        let arg = |key: &str| query.get(key).and_then(|v| v.first()).map(String::as_str);
        query.contains_key("bench").then(|| Bench::new(arg("bench"), arg("showcase")))
    }

    //natively to stdout, in the browser to the console
    fn print(&mut self, row: String) {
        #[cfg(not(target_arch = "wasm32"))]
        println!("{row}");
        #[cfg(target_arch = "wasm32")]
        log::info!("{row}");
        self.table += &row;
        self.table.push('\n');
    }

    //records one frame of the showcase on screen; true once its time is up, after printing its row
    fn tick(&mut self, showcase: Demo, dt: f32, cpu: Option<f32>) -> bool {
        let elapsed = self.started.elapsed().as_secs_f64();
        if elapsed >= BENCH_WARMUP {
            self.frames.push(dt);
            self.cpu.extend(cpu);
        }
        if elapsed < BENCH_WARMUP + self.seconds {
            return false;
        }
        if showcase == self.only.unwrap_or(Demo::ALL[0]) {
            self.print(format!(
                "{:<18} {:>7} {:>8} {:>8} {:>8} {:>8} {:>8}",
                "showcase", "fps", "mean ms", "p50 ms", "p99 ms", "max ms", "cpu ms"
            ));
        }
        self.frames.sort_by(f32::total_cmp);
        let ms = |q: f64| {
            self.frames
                .get((self.frames.len().saturating_sub(1) as f64 * q) as usize)
                .map_or(0.0, |t| t * 1e3)
        };
        let mean = self.frames.iter().sum::<f32>() / self.frames.len().max(1) as f32;
        let cpu = self.cpu.iter().sum::<f32>() / self.cpu.len().max(1) as f32;
        let row = format!(
            "{:<18} {:>7.0} {:>8.2} {:>8.2} {:>8.2} {:>8.2} {:>8.2}",
            showcase.name(),
            1.0 / mean,
            mean * 1e3,
            ms(0.5),
            ms(0.99),
            ms(1.0),
            cpu * 1e3
        );
        self.print(row);
        self.frames.clear();
        self.cpu.clear();
        self.started = Instant::now();
        true
    }
}

//the top-left frame-rate readout: the mean over the recent frames, over a graph of each one's time
struct Fps {
    last_frame: Instant,
    frame_times: VecDeque<f32>, //seconds, oldest first: the graph's frames, or the average's window if that holds more
    window: f64,                //seconds the frame times span
}

impl Fps {
    const FRAMES: usize = 120; //graphed
    const AVERAGE_SECS: f64 = 3.0;
    const SIZE: egui::Vec2 = egui::vec2(160.0, 48.0);
    const GRAPH_MAX_MS: f32 = 50.0; //taller frames clip at the top

    fn new() -> Self {
        Fps {
            last_frame: Instant::now(),
            frame_times: VecDeque::with_capacity(Self::FRAMES),
            window: 0.0,
        }
    }

    //records a frame, returning the seconds since the last
    fn tick(&mut self) -> f32 {
        let now = Instant::now();
        let dt = (now - self.last_frame).as_secs_f32();
        self.last_frame = now;
        self.frame_times.push_back(dt);
        self.window += dt as f64;
        while self.frame_times.len() > Self::FRAMES && self.window - self.frame_times[0] as f64 >= Self::AVERAGE_SECS {
            self.window -= self.frame_times.pop_front().unwrap() as f64;
        }
        dt
    }

    fn draw(&self, painter: &egui::Painter, corner: egui::Pos2) {
        let rect = egui::Rect::from_min_size(corner + egui::vec2(6.0, 6.0), Self::SIZE);
        painter.rect_filled(rect, 3.0, egui::Color32::from_black_alpha(170));
        let (mut sum, mut count) = (0.0, 0);
        for &t in self.frame_times.iter().rev() {
            if sum >= Self::AVERAGE_SECS as f32 {
                break;
            }
            sum += t;
            count += 1;
        }
        let mean = sum / count.max(1) as f32;
        let fps = if mean > 0.0 { 1.0 / mean } else { 0.0 };
        painter.text(
            rect.min + egui::vec2(5.0, 3.0),
            egui::Align2::LEFT_TOP,
            format!("{fps:.0} FPS  {:.1} ms", mean * 1e3),
            egui::FontId::monospace(11.0),
            egui::Color32::from_white_alpha(220),
        );
        let graph = egui::Rect::from_min_max(rect.min + egui::vec2(4.0, 18.0), rect.max - egui::vec2(4.0, 4.0));
        //guides at 120, 60 and 30 FPS
        for (ms, color) in [
            (1e3 / 120.0, egui::Color32::from_rgb(60, 140, 60)),
            (1e3 / 60.0, egui::Color32::from_rgb(110, 140, 50)),
            (1e3 / 30.0, egui::Color32::from_rgb(150, 120, 40)),
        ] {
            let y = graph.max.y - graph.height() * ms / Self::GRAPH_MAX_MS;
            painter.hline(graph.x_range(), y, egui::Stroke::new(1.0_f32, color));
        }
        let step = graph.width() / Self::FRAMES as f32;
        let shown = self.frame_times.len().min(Self::FRAMES);
        let offset = Self::FRAMES - shown; //right-aligned, newest at the right edge
        let points: Vec<egui::Pos2> = self
            .frame_times
            .range(self.frame_times.len() - shown..)
            .enumerate()
            .map(|(i, &t)| {
                let h = (t * 1e3 / Self::GRAPH_MAX_MS).min(1.0) * graph.height();
                egui::pos2(graph.min.x + (offset + i) as f32 * step, graph.max.y - h)
            })
            .collect();
        painter.add(egui::Shape::line(
            points,
            egui::Stroke::new(1.0_f32, egui::Color32::from_rgb(230, 230, 240)),
        ));
    }
}

impl ShowcaseApp {
    fn new(cc: &eframe::CreationContext<'_>) -> Self {
        let wgpu = cc.wgpu_render_state.clone().expect("eframe was started without the wgpu backend");
        let bench = Bench::from_args(cc);
        let poly_map = build_polyarea_map();
        let province_map = province_map();
        let mut rng = Rng::from_time();
        //each showcase's mode carries its static styling from the start; the frame loop only writes what changes
        let mut modes: Vec<MapMode> = Demo::ALL.iter().map(|_| MapMode::new()).collect();
        let world = &mut modes[Demo::WorldMap.index()];
        world.set_background(Some(BG_ID));
        world.set_graticule(Some(GRATICULE));
        world.set_area_colors(&random_area_colors(poly_map.area_count(), REGION_ALPHA, &mut rng));
        let countries = country_styles(&province_map);
        let mut core = Bruhl::new(&wgpu.device, wgpu.target_format);
        let relief = provinces().background(RELIEF).expect("provinces.bruhl has its relief");
        core.load_background(relief).expect("the relief decodes"); //Borders & picking's, drawn by its id
        let font = core
            .add_font(epaint_default_fonts::UBUNTU_LIGHT.to_vec())
            .expect("the embedded font parses");
        let war = War::new(&province_map, &mut modes[Demo::PoliticalMap.index()], font, &mut rng);
        let icon_ids = Icons::add(&mut core);
        let mut markers = Vec::new();
        let mut label_sets = Vec::new();
        let nuclear = NuclearExchange::new(
            &mut modes[Demo::NuclearExchange.index()],
            &mut markers,
            &mut label_sets,
            LauncherIcons::add(&mut core),
            font,
            Demo::NuclearExchange.anchor(0.0),
            &mut rng,
        );
        let armies = Armies::new(&mut markers, icon_ids, &mut rng);
        let icons = IconsDemo::new(&mut markers, icon_ids);
        let mut picking = Picking::new(&mut markers, &mut rng);
        picking.style(&mut modes[Demo::BordersAndPicking.index()], &province_map);
        let (lat, lon, _) = labels_anchor(0.0);
        let labels = LabelsDemo::new(
            &province_map,
            &mut modes[Demo::Labels.index()],
            &mut markers,
            &mut label_sets,
            font,
            lat_lon_to_unit(lat, lon),
            &mut rng,
        );
        let warped = WarpedDemo::new(
            &province_map,
            &mut modes[Demo::WarpedLettering.index()],
            &mut markers,
            &mut label_sets,
            icon_ids,
            font,
            &mut rng,
        );
        {
            let mut renderer = wgpu.renderer.write();
            let views = (0..PANEL_COUNT).map(|_| MapView::new(&wgpu.device, &core)).collect();
            renderer.callback_resources.insert(Showcase {
                core,
                modes,
                current: Demo::ALL[0],
                views,
                markers,
                shown: Default::default(),
                labels: label_sets,
                shown_labels: Default::default(),
                arcs: Default::default(),
                points: Default::default(),
            });
        }
        Self {
            render_state: wgpu,
            current: bench.as_ref().and_then(|b| b.only).unwrap_or(Demo::ALL[0]),
            start: Instant::now(),
            last_recolor: Instant::now(),
            rng,
            world_map: Arc::new(decode_world_map()),
            poly_map: Arc::new(poly_map),
            province_map,
            front_line: countries.front_line,
            routes: route_arcs(),
            nuclear,
            armies,
            icons,
            picking,
            war,
            labels,
            warped,
            fps: Fps::new(),
            #[cfg(not(target_arch = "wasm32"))]
            next_frame: Instant::now(),
            bench,
            bench_table: None,
        }
    }

    //the world map covers the whole globe, equirectangular, no longitude offset
    fn world_map_frame(&self) -> BackgroundFrame {
        BackgroundFrame {
            image: self.world_map.clone(),
            placement: ImagePlacement::default(),
        }
    }

    //the bottom control bar
    fn show_controls(&mut self, ui: &mut egui::Ui) {
        egui::Panel::bottom("controls").resizable(false).show_inside(ui, |ui| {
            ui.add_space(4.0);
            ui.horizontal(|ui| {
                ui.add_space(((ui.available_width() - 220.0) * 0.5).max(0.0)); //roughly center the trio
                let (left, right) = ui.input(|i| (i.key_pressed(egui::Key::ArrowLeft), i.key_pressed(egui::Key::ArrowRight))); //the arrow keys step like the buttons
                if (ui.button("◀").clicked() || left)
                    && let Some(previous) = self.current.previous()
                {
                    self.current = previous;
                }
                ui.label(format!("{}/{}: {}", self.current.index() + 1, Demo::ALL.len(), self.current.name()));
                if (ui.button("▶").clicked() || right)
                    && let Some(next) = self.current.next()
                {
                    self.current = next;
                }
            });
            ui.add_space(4.0);
        });
    }
}

impl eframe::App for ShowcaseApp {
    fn ui(&mut self, ui: &mut egui::Ui, frame: &mut eframe::Frame) {
        //keep animating / ticking the timers: as fast as possible under --bench, else at the cap, every frame (those eframe paints at input events too) waiting for its deadline, each a period after the last so wake-up latency doesn't drift the rate
        #[cfg(not(target_arch = "wasm32"))] //a browser tab can't block, and paces its frames itself
        if self.bench.is_none() {
            if let Some(wait) = self.next_frame.checked_duration_since(Instant::now()) {
                std::thread::sleep(wait);
            }
            self.next_frame = (self.next_frame + FRAME_PERIOD).max(Instant::now());
        }
        ui.ctx().request_repaint();
        let dt = self.fps.tick();
        if let Some(bench) = &mut self.bench
            && bench.tick(self.current, dt, frame.info().cpu_usage)
        {
            if bench.only.is_none()
                && let Some(next) = self.current.next()
            {
                self.current = next;
                self.start = Instant::now(); //each showcase's animation runs from its start, so runs compare
            } else {
                ui.ctx().send_viewport_cmd(egui::ViewportCommand::Close); //the browser ignores it
                self.bench_table = self.bench.take().map(|b| b.table);
            }
        }

        //bottom control panel
        self.show_controls(ui);

        egui::CentralPanel::default().show_inside(ui, |ui| {
            let (response, painter) = ui.allocate_painter(ui.available_size(), egui::Sense::click_and_drag());
            let rect = painter.clip_rect();
            let ppp = ui.ctx().pixels_per_point();
            let nuclear = self.current == Demo::NuclearExchange;
            //the panels: the nuclear exchange's main view with its two insets over it, or PANEL_COUNT equal columns with a thin gutter, all on the showcase's anchor
            let (sub_rects, viewports, names): ([egui::Rect; PANEL_COUNT], [Viewport; PANEL_COUNT], [&str; PANEL_COUNT]) = if nuclear {
                let panels = NuclearExchange::layout(rect);
                self.nuclear.input(ui, &response, &panels);
                (panels, self.nuclear.viewports(), ["", "Mercator", ""])
            } else {
                let gutter = 2.0;
                let col_w = (rect.width() - gutter * (PANEL_COUNT as f32 - 1.0)) / PANEL_COUNT as f32;
                let (lat, lon, span) = self.current.anchor(self.start.elapsed().as_secs_f64());
                let columns = std::array::from_fn(|i| {
                    let x0 = rect.min.x + i as f32 * (col_w + gutter);
                    egui::Rect::from_min_size(egui::pos2(x0, rect.min.y), egui::vec2(col_w, rect.height()))
                });
                let viewports = std::array::from_fn(|i| {
                    let mut vp = Viewport {
                        view: VIEWS[i],
                        ..Viewport::default()
                    };
                    vp.set_anchor(lat, lon, span);
                    vp
                });
                (columns, viewports, VIEW_NAMES)
            };
            let lon = viewports[0].center_lat_lon().1;
            //the panel under the cursor, the topmost where they overlap, with the cursor and the panel's rect in bruhl's terms; a pick goes through that panel's view, so it matches what the panel draws
            let under_cursor = response.hover_pos().and_then(|cursor| {
                let panel = if nuclear {
                    NuclearExchange::panel_at(&sub_rects, cursor)?
                } else {
                    sub_rects.iter().position(|r| r.contains(cursor))?
                };
                Some((panel, glam::Vec2::new(cursor.x, cursor.y), nuclear_exchange::bruhl_rect(sub_rects[panel])))
            });
            let mut readout = None;
            let mut tooltip = None;
            //push the retained draw state before queuing the callbacks. the map lives on the shared core; what to show and in what styles lives on the showcase's own mode, written only where its state changed; only the per-view camera differs across panels
            let mut renderer = self.render_state.renderer.write();
            if let Some(Showcase {
                core,
                modes,
                current,
                views,
                markers,
                shown,
                labels,
                shown_labels,
                arcs,
                points,
            }) = renderer.callback_resources.get_mut::<Showcase>()
            {
                let names_shown = match self.current {
                    Demo::NuclearExchange => NuclearExchange::NAMES_SHOWN,
                    _ => [NamesShown::ALL; PANEL_COUNT],
                };
                for ((view, &vp), names) in views.iter_mut().zip(&viewports).zip(names_shown) {
                    view.set_viewport(vp);
                    view.set_pixels_per_point(ppp);
                    view.set_names_shown(names);
                }
                core.set_background(BG_ID, self.world_map_frame()); //the static world map; sync dedups by Arc identity, so this re-uploads nothing
                *current = self.current; //binding a different mode re-syncs each view to it
                let mode = &mut modes[self.current.index()];
                for panel in shown.iter_mut().chain(shown_labels.iter_mut()) {
                    panel.clear();
                }
                for panel in arcs.iter_mut() {
                    panel.clear();
                }
                for panel in points.iter_mut() {
                    panel.clear();
                }
                match self.current {
                    Demo::NuclearExchange => {
                        core.set_map(self.nuclear.map.clone());
                        self.nuclear.step(dt as f64, markers, &mut self.rng);
                        *shown = self.nuclear.shown();
                        *shown_labels = self.nuclear.shown_labels();
                        self.nuclear.name_by_zoom(mode, labels, markers, nuclear_exchange::bruhl_rect(sub_rects[0]));
                        self.nuclear.hover(under_cursor, views, mode, markers);
                        self.nuclear.overlays(sub_rects[0], arcs, points);
                        tooltip = self.nuclear.tooltip(); //drawn by its draw_hud, with its readout, clear of the minimap
                    }
                    Demo::WorldMap => {
                        core.set_map(self.poly_map.clone());
                        //every RECOLOR_PERIOD seconds, fresh random region colors: one 16-byte write per area
                        if self.last_recolor.elapsed().as_secs_f64() >= RECOLOR_PERIOD {
                            mode.set_area_colors(&random_area_colors(self.poly_map.area_count(), REGION_ALPHA, &mut self.rng));
                            self.last_recolor = Instant::now();
                        }
                        self.armies.step(markers, &mut self.rng);
                        self.icons.step(markers, self.start.elapsed().as_secs_f64());
                        //every set on the globe and the equirectangular map; the Mercator panel is one faction's view: the cities, its own armies and the icons
                        let first = self.armies.first_set;
                        let all: Vec<usize> = (first..first + 1 + FACTION_COLORS.len()).chain([self.icons.set]).collect();
                        shown[0] = all.clone();
                        shown[1] = all;
                        shown[2] = vec![first, first + 1 + SCOUTED_FACTION, self.icons.set];
                        readout = Some(format!(
                            "{} armies marched, {} replanned; banners are icon masks; the ring turns by Rotation::Bearing, the needle by Rotation::Screen; orange disks are Px, cyan Surface; Mercator shows one faction",
                            self.armies.armies.len(),
                            self.armies.replans
                        ));
                    }
                    Demo::BordersAndPicking => {
                        core.set_map(self.province_map.clone());
                        //one pick through the panel's view finds a marker (honoring z and skipping the unpickable halos), a route, a border or a province, in that order
                        let first = self.picking.first_set;
                        let sets = &mut markers[first..first + 2];
                        let target = under_cursor.and_then(|(panel, cursor, rect)| {
                            let started = Instant::now();
                            let hit = views[panel].pick(cursor, rect, &self.province_map, mode, &[&sets[0], &sets[1]], PickOptions::default());
                            self.picking.pick_time = started.elapsed().as_secs_f64();
                            hit.map(|hit| hit.target)
                        });
                        self.picking.hover(target, sets, mode, &self.province_map);
                        self.picking.step(mode, &self.province_map);
                        //restyling the front line every frame rewrites those edges' instances in place; nothing is re-tessellated. it goes over a highlight
                        let pulse = 3.0 + 1.5 * (self.start.elapsed().as_secs_f32() * 3.0).sin();
                        for &e in &self.front_line {
                            mode.set_edge_style(e, Some(LineStyle::dashed(FRONT_COLOR, pulse, FRONT_DASH)));
                        }
                        for panel in arcs.iter_mut() {
                            panel.extend_from_slice(&self.routes);
                        }
                        for panel in shown.iter_mut() {
                            *panel = vec![first, first + 1];
                        }
                        readout = Some(self.picking.describe(sets, &self.province_map));
                    }
                    Demo::PoliticalMap => {
                        core.set_map(self.province_map.clone());
                        let world = &mut self.war.world;
                        if world.last_tick.elapsed().as_secs_f64() >= POLITICAL_TICK {
                            world.tick(&self.province_map, mode, &mut self.rng);
                            world.last_tick = Instant::now();
                        }
                        if self.war.last_tick.elapsed().as_secs_f64() >= WAR_TICK {
                            self.war.tick(&self.province_map, mode, &mut self.rng);
                            self.war.last_tick = Instant::now();
                        }
                        readout = Some(format!(
                            "{} provinces changed hands on the last tick, reclassifying only their borders and moving their nations' names; {} occupied (stripes), {} contested (crosshatch), {} claimed (dots), the coast blockaded",
                            self.war.world.flips,
                            self.war.count(Pattern::Stripes),
                            self.war.count(Pattern::Crosshatch),
                            self.war.count(Pattern::Dots),
                        ));
                    }
                    Demo::Labels => {
                        core.set_map(self.province_map.clone());
                        let world = &mut self.labels.world;
                        if self.labels.last_tick.elapsed().as_secs_f64() >= LABELS_TICK {
                            world.tick(&self.province_map, mode, &mut self.rng);
                            self.labels.last_tick = Instant::now();
                        }
                        self.labels.step(labels, self.start.elapsed().as_secs_f64());
                        //the equator's name slides along it to stay under the view
                        labels[self.labels.names].set_anchor(self.labels.equator, lat_lon_to_unit(0.0, lon + 0.2));
                        for (panel, label_panel) in shown.iter_mut().zip(shown_labels.iter_mut()) {
                            *panel = vec![self.labels.set];
                            *label_panel = vec![self.labels.names];
                        }
                        readout = Some(format!(
                            "nation names painted along their nations under everything, retraced as {} provinces change hands, province names over them zoomed in; cities named in three scripts; paths named along them",
                            self.labels.world.flips
                        ));
                    }
                    Demo::WarpedLettering => {
                        core.set_map(self.province_map.clone());
                        for (panel, label_panel) in shown.iter_mut().zip(shown_labels.iter_mut()) {
                            *panel = vec![self.warped.set];
                            *label_panel = vec![self.warped.names];
                        }
                        readout = Some(
                            "north of the equator names, towers, units and river are painted on the map (warped labels, decals), south of it flat: the painted ones foreshorten, stretch and scale with the map"
                                .to_owned(),
                        );
                    }
                }
            }
            //draw each panel: dark fill, the bruhl callback scoped to the sub-rect, and a label
            for (i, &sub) in sub_rects.iter().enumerate() {
                if !(nuclear && i == 2) {
                    painter.rect_filled(sub, 0.0, if nuclear { nuclear_exchange::BACKGROUND } else { PANEL_BG }); //the polar map draws its disk alone, over the main view
                }
                painter.add(egui_wgpu::Callback::new_paint_callback(
                    sub,
                    ShowcaseShim {
                        index: i,
                        rect: sub,
                    },
                ));
                painter.text(
                    egui::pos2(sub.center().x, sub.min.y + 8.0),
                    egui::Align2::CENTER_TOP,
                    names[i],
                    egui::FontId::proportional(14.0),
                    egui::Color32::from_white_alpha(200),
                );
            }
            if nuclear {
                self.nuclear.draw_hud(&painter, &sub_rects, response.hover_pos(), tooltip.as_deref());
            }
            if let Some(readout) = &readout {
                painter.text(
                    egui::pos2(rect.center().x, rect.max.y - 8.0),
                    egui::Align2::CENTER_BOTTOM,
                    readout,
                    egui::FontId::proportional(14.0),
                    egui::Color32::from_white_alpha(200),
                );
            }
            self.fps.draw(&painter, rect.min);
            if let Some(table) = &self.bench_table {
                let text = painter.layout_no_wrap(table.clone(), egui::FontId::monospace(13.0), egui::Color32::from_white_alpha(230));
                let at = rect.center() - text.size() * 0.5;
                painter.rect_filled(egui::Rect::from_min_size(at, text.size()).expand(10.0), 4.0, egui::Color32::from_black_alpha(210));
                painter.galley(at, text, egui::Color32::WHITE);
            }
        });
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn main() -> Result<(), eframe::Error> {
    let native_options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([1600.0, 700.0])
            .with_title("Bruhl Showcase"),
        renderer: eframe::Renderer::Wgpu,
        wgpu_options: egui_wgpu::WgpuConfiguration {
            present_mode: wgpu::PresentMode::AutoNoVsync,
            ..Default::default()
        },
        ..Default::default()
    };
    eframe::run_native("Bruhl Showcase", native_options, Box::new(|cc| Ok(Box::new(ShowcaseApp::new(cc)))))
}

//the browser build, started by index.html: runs in its canvas, and replaces its loading text with the error when eframe fails to start
#[cfg(target_arch = "wasm32")]
fn main() {
    use eframe::{wasm_bindgen::JsCast, web_sys};
    eframe::WebLogger::init(log::LevelFilter::Info).ok(); //the --bench table reaches the console
    //WebGPU only: the faces pass reads storage buffers, which WebGL2 lacks
    let mut setup = egui_wgpu::WgpuSetupCreateNew::without_display_handle();
    setup.instance_descriptor.backends = wgpu::Backends::BROWSER_WEBGPU;
    let mut web_options = eframe::WebOptions::default();
    web_options.wgpu_options.wgpu_setup = egui_wgpu::WgpuSetup::CreateNew(setup);
    wasm_bindgen_futures::spawn_local(async {
        let document = web_sys::window().and_then(|w| w.document()).expect("no document");
        let canvas = document
            .get_element_by_id("bruhl_showcase")
            .expect("index.html has no #bruhl_showcase canvas")
            .unchecked_into::<web_sys::HtmlCanvasElement>();
        let started = eframe::WebRunner::new()
            .start(
                canvas,
                web_options,
                Box::new(|cc| {
                    cc.egui_ctx.set_theme(egui::Theme::Dark); //as natively, where winit reports no system theme, rather than the browser's light one
                    Ok(Box::new(ShowcaseApp::new(cc)))
                }),
            )
            .await;
        if let Some(status) = document.get_element_by_id("status") {
            match started {
                Ok(()) => status.remove(),
                Err(e) => {
                    log::error!("eframe failed to start: {e:?}");
                    status.set_inner_html(
                        "The bruhl showcase could not start: it needs WebGPU, which this browser doesn't offer or has disabled.<br>\
                         Recent Chrome, Edge, Safari and Firefox (Windows, macOS) have it. The developer console has the details.",
                    );
                }
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use bruhl::geo::point_in_spherical_polygon_eps;
    use std::f64::consts::FRAC_PI_2;

    //the Demo::Regions quads must be wound interior-on-the-left so bake_faces fills the small region, not the whole sphere. verify with the same predicate bruhl's outer-face detection uses: the quad's own center is inside its ring, and its antipode (the far side) is outside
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
                    "center of quad {lat0d}..{lat1d}, {lon0d}..{lon1d} must be inside"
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
        assert_eq!(map.area_count(), 12, "3 lat bands x 4 lon bands");
        assert!((0..map.area_count() as u32).all(|a| map.area_cycles(AreaId(a)).map(<[_]>::len).eq([4])));
    }

    //the provinces partition the sphere: every edge has a province on each side, and a province off the poles touches exactly its four grid neighbors
    #[test]
    fn province_map_partitions_the_sphere() {
        let map = province_map();
        let rows = 180 / PROVINCE_STEP_DEG - 2;
        let cols = 360 / PROVINCE_STEP_DEG;
        assert_eq!(map.area_count(), (rows * cols + 2) as usize);
        for e in 0..map.edges().len() {
            let sides = map.edge_sides(EdgeId(e as u32));
            assert!(sides.left.is_some() && sides.right.is_some() && sides.left != sides.right, "edge {e}");
        }
        let middle = AreaId(rows / 2 * cols);
        assert_eq!(map.neighbors(middle).len(), 4);
        let north_cap = AreaId(map.area_count() as u32 - 1);
        assert_eq!(map.neighbors(north_cap).len(), cols as usize, "a cap touches its whole row");
        assert_eq!(map.area_at(glam::DVec3::Y, PROBE_OFFSET), Some(north_cap));
        assert_eq!(map.area_id(north_cap), Some("arctic"));
        assert_eq!(
            map.areas_by_id(map.area_id(middle).unwrap()),
            [middle],
            "each province has an id of its own"
        );
        let country = provinces().layer("country").unwrap();
        let group = &country.groups[country.group_of(map.area_id(middle).unwrap()).unwrap()];
        assert_eq!(group.members.len(), 36, "a whole 30-degree country is 6 by 6 provinces");
        assert!(group.members.iter().all(|id| country_of(map.areas_by_id(id)[0]) == country_of(middle)));
    }

    //provinces.bruhl is what province_map_data makes, so the asset can't drift from its generator. BRUHL_WRITE_ASSETS=1 writes it afresh instead
    #[test]
    fn the_provinces_asset_is_its_generator_output() {
        let data = province_map_data().to_bruhl(bruhl::Encoding::Binary);
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/provinces.bruhl");
        if std::env::var_os("BRUHL_WRITE_ASSETS").is_some() {
            std::fs::write(path, &data).unwrap();
            return; //the binary under test embeds the old file
        }
        assert!(
            data == include_bytes!("../provinces.bruhl"),
            "provinces.bruhl is stale: rerun this test with BRUHL_WRITE_ASSETS=1"
        );
        assert_eq!(provinces().map.area_count(), province_grid().areas.len());
    }

    //the file's country layer draws the same borders and fills as the countries the other showcases compute, and the zone layer puts its thick borders on the 30 and 60 degree parallels
    #[test]
    fn the_provinces_layers_group_countries_and_zones() {
        let map = province_map();
        let CountryStyles { groups, colors, .. } = country_styles(&map);
        let (file_colors, file_groups) = provinces().area_style(Some("country"));
        let caps = map.area_count() - 2;
        assert_eq!(file_colors[..caps], colors[..caps]);
        assert!(
            file_colors[caps..].iter().all(|&c| c == ICE_COLOR),
            "an id's own color wins over its group's"
        );
        let between = |groups: &[u32]| {
            (0..map.edges().len() as u32)
                .filter(|&e| map.edge_sides(EdgeId(e)).class(|a| groups[a.index()]) == BorderClass::BetweenGroups)
                .count()
        };
        assert_eq!(between(&file_groups), between(&groups));
        let (_, zones) = provinces().area_style(Some("zone"));
        let cols = (360 / PROVINCE_STEP_DEG) as usize;
        assert_eq!(
            between(&zones),
            4 * cols,
            "the ±30 and ±60 degree parallels; the caps are polar like their neighbors"
        );
        let (_, blocs) = provinces().area_style(Some("bloc"));
        let rows = 180 / PROVINCE_STEP_DEG as usize - 2;
        assert_eq!(
            between(&blocs),
            2 * rows + 2 * cols,
            "the blocs, by their countries, meet on the prime and 180-degree meridians, and the caps are in neither"
        );
        let city = &provinces().places[CAPITALS];
        assert_eq!((city.kind.as_str(), provinces().places.len()), ("city", PICK_CITIES));
    }

    //hovering highlights the province, its neighbors and only the borders the province itself has
    #[test]
    fn province_highlight_covers_the_hovered_neighborhood() {
        let map = province_map();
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
        let map = province_map();
        let CountryStyles { groups, colors, front_line } = country_styles(&map);
        assert_eq!((groups.len(), colors.len()), (map.area_count(), map.area_count()));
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

    //ALL lists the showcases in declaration order, so each one's index is its place there, and stepping through them visits every one
    #[test]
    fn demos_are_listed_in_order() {
        for (i, demo) in Demo::ALL.into_iter().enumerate() {
            assert_eq!(demo.index(), i);
        }
        let mut stepped = vec![Demo::ALL[0]];
        while let Some(next) = stepped.last().unwrap().next() {
            assert_eq!(next.previous(), stepped.last().copied());
            stepped.push(next);
        }
        assert_eq!(stepped, Demo::ALL);
    }

    //bearing_toward reads back the bearing travel set out on
    #[test]
    fn bearing_toward_inverts_travel() {
        let p = lat_lon_to_unit(0.6, -1.0);
        for bearing in [0.0, 1.0, 2.5, -2.0] {
            let got = bearing_toward(p, travel(p, bearing, 0.2));
            assert!((got - bearing).abs() < 1e-9, "{bearing}: {got}");
        }
    }

    //each tinted icon is white inside, dark on its rim and clear in its corners, so a marker's color tints the shape and nothing around it
    #[test]
    fn icons_are_white_shapes_with_a_dark_rim() {
        for inside in [in_tower, in_star] {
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

    //a masked icon is opaque where painted, its mask set exactly on the recolored part: the army arrow's banner below its head, the unit's tabard but not its stripe
    #[test]
    fn masked_icons_mark_their_recolored_part() {
        let n = ICON_SIDE;
        let texel = |image: &DecodedImage, x: f32, y: f32| {
            let (px, py) = (((x + 1.0) * 0.5 * n as f32) as u32, ((1.0 - y) * 0.5 * n as f32) as u32);
            image.rgba[(4 * (py * n + px)) as usize..][..4].to_vec()
        };
        let (army, mask) = paint_icon(paint_army);
        assert_eq!(texel(&mask, 0.0, -0.5)[0], 255, "the banner is masked");
        assert_eq!(texel(&mask, 0.0, 0.5)[0], 0, "the head is not");
        assert_eq!(texel(&army, 0.0, 0.5)[3], 255);
        assert_eq!(texel(&army, 0.9, 0.9)[3], 0);
        let (unit, mask) = paint_icon(paint_unit);
        assert_eq!(texel(&mask, 0.2, -0.1)[0], 255, "the tabard is masked");
        assert_eq!(texel(&mask, 0.0, -0.1)[0], 0, "its stripe is not");
        assert_eq!(texel(&unit, 0.0, 0.4)[..3], [240, 199, 158], "the face");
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
            unit: none,
        };
        let mut sets = Vec::new();
        let mut armies = Armies::new(&mut sets, icons, &mut rng);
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
            let rotation = sets[army.set].get(army.marker).unwrap().rotation;
            if army.general {
                assert_eq!(rotation, Rotation::ScreenUp);
            } else {
                let ahead = army.route[army.leg + 1];
                assert_eq!(rotation, Rotation::Bearing(bearing_toward(pos, ahead) as f32), "it faces along its leg");
            }
        }
    }

    //every land province gets a nation and the sea none; a tick hands frontier provinces across, each to a nation it borders
    #[test]
    fn political_world_partitions_the_land_and_ticks_along_frontiers() {
        let map = province_map();
        let mut rng = Rng(0x2545f4914f6cdd1d);
        let mut world = Political::new(&map, &mut rng);
        let water = world.owner.iter().filter(|&&o| o == WATER).count();
        assert!(water > 0 && water < map.area_count() / 2, "{water} sea provinces");
        assert!(world.owner.iter().all(|&o| o == WATER || o < UNOWNED), "all land is owned");
        for a in 0..map.area_count() {
            assert_eq!(world.owner[a] == WATER, Political::is_water(&map, AreaId(a as u32)));
        }
        let before = world.owner.clone();
        let frontier = world.frontier(&map);
        assert!(frontier.len() > FLIPS_PER_TICK, "nations border each other");
        let mut mode = MapMode::new();
        world.tick(&map, &mut mode, &mut rng);
        assert_eq!(world.flips, FLIPS_PER_TICK);
        let changed: Vec<usize> = (0..map.area_count()).filter(|&a| world.owner[a] != before[a]).collect();
        assert_eq!(changed.len(), FLIPS_PER_TICK);
        for a in changed {
            assert_ne!(before[a], WATER, "the sea never changes hands");
            let new = world.owner[a];
            assert!(
                map.neighbors(AreaId(a as u32)).iter().any(|n| before[n.index()] == new),
                "a province goes to a neighbor"
            );
        }
    }

    //each tick marks frontier land with a pattern, never the sea, and past the limit lifts the longest-held marks
    #[test]
    fn the_war_marks_frontier_provinces_and_lifts_the_oldest() {
        let map = province_map();
        let mut rng = Rng(0x2545f4914f6cdd1d);
        let mut mode = MapMode::new();
        let mut war = War::new(&map, &mut mode, FontId::default(), &mut rng);
        let frontier: std::collections::HashSet<AreaId> = war.world.frontier(&map).into_iter().map(|(a, _)| a).collect();
        war.tick(&map, &mut mode, &mut rng);
        assert_eq!(war.held.len(), MARKS_PER_TICK);
        let first = war.held[0];
        for &a in &war.held {
            assert!(frontier.contains(&a), "only the frontier is marked");
            assert!(war.marks[a.index()].is_some() && war.world.owner[a.index()] != WATER);
        }
        for _ in 0..MAX_MARKED / MARKS_PER_TICK + 1 {
            war.tick(&map, &mut mode, &mut rng);
        }
        assert_eq!(war.held.len(), MAX_MARKED);
        assert!(
            war.marks[first.index()].is_none() && !war.held.contains(&first),
            "the oldest mark is lifted"
        );
        let total: usize = [Pattern::Stripes, Pattern::Crosshatch, Pattern::Dots].map(|p| war.count(p)).iter().sum();
        assert_eq!(total, MAX_MARKED);
    }

    //a name is the same for the same seed, starts with a capital in every script, and differs between seeds
    #[test]
    fn place_names_are_stable_and_capitalized() {
        for script in [Script::Latin, Script::Cyrillic, Script::Greek] {
            let name = place_name(42, script, 3);
            assert_eq!(name, place_name(42, script, 3));
            let first = name.chars().next().unwrap();
            assert!(first.is_uppercase(), "{name}");
        }
        let names: std::collections::HashSet<String> = (0..50).map(|seed| place_name(seed, Script::Latin, 3)).collect();
        assert!(names.len() > 40, "{} distinct names of 50", names.len());
    }

    //every city has its name in the label set, the largest ones ranked first, and the capital's label counts its growing population, and the paths and the equator are named along them under every city
    #[test]
    fn the_labels_demo_names_every_city_and_counts_the_capital() {
        let map = province_map();
        let mut rng = Rng(0x2545f4914f6cdd1d);
        let mut mode = MapMode::new();
        let (mut sets, mut labels) = (Vec::new(), Vec::new());
        let demo = LabelsDemo::new(
            &map,
            &mut mode,
            &mut sets,
            &mut labels,
            FontId::default(),
            lat_lon_to_unit(0.3, 0.4),
            &mut rng,
        );
        let names = &labels[demo.names];
        let paths = sets[demo.set].path_count();
        assert_eq!(sets[demo.set].len(), LABEL_CITIES);
        assert!(paths > 0 && paths <= RIVERS + 1, "{paths} rivers and roads");
        assert_eq!(names.len(), LABEL_CITIES + paths + 1, "every city and path, and the equator");
        let capital = names.get(demo.capital).unwrap().clone();
        let cities: Vec<_> = names.iter().filter(|(_, l)| l.priority > CITY_PRIORITY).collect();
        assert_eq!(cities.len(), LABEL_CITIES, "the path names rank under every city's");
        assert!(cities.iter().all(|(_, l)| l.priority <= capital.priority));
        demo.step(&mut labels, 0.0);
        let text = |labels: &[Labels]| labels[demo.names].get(demo.capital).unwrap().text.clone();
        assert!(text(&labels).ends_with(&format!("{}", CAPITAL_POPULATION as u64)), "{}", text(&labels));
        demo.step(&mut labels, 100.0);
        assert!(text(&labels).starts_with(&demo.capital_name) && !text(&labels).ends_with("1204331"));
    }
}
