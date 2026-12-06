//Demo::NuclearExchange: NATO and the Warsaw Pact trade their 1985 arsenals on a hand-traced world map (nuclear_exchange/). every silo and submarine fires its missiles one by one at enemy cities in its range, the larger ones more likely, and each warhead that lands kills a share of the city it hits. the main view is interactive and the other two are fixed: a Mercator minimap of the whole world and a north-polar map, where the ICBMs fly over
use super::Rng;
use bruhl::{
    BorderClass, Dash, HitTarget, LineStyle, Map, MapFile, MapMode, MapView, Marker, MarkerId, MarkerSize, MarkerStyle, Markers, OverlayArc,
    OverlayPoint, PathId, PickOptions, Projection, Rect, View, Viewport, cursor_to_surface,
    geo::{slerp, spherical_distance, unit_to_lat_lon},
};
use eframe::egui;
use glam::{DVec3, Vec2};
use std::{collections::HashMap, f64::consts::PI, sync::Arc};

fn file() -> &'static MapFile {
    bruhl::include_map!("../nuclear_exchange/nuclear_war_exchange.bruhl")
}

//the game's own tables, keyed by the map's ids: what a .bruhl doesn't hold
const CITIES_CSV: &str = include_str!("../nuclear_exchange/cities.csv"); //id, name, country_id, population (1985)
const SILOS_CSV: &str = include_str!("../nuclear_exchange/silos.csv"); //id, country_id, missile_id
const SUBS_CSV: &str = include_str!("../nuclear_exchange/subs.csv"); //id, country_id, missile_id, missiles
const MISSILES_CSV: &str = include_str!("../nuclear_exchange/missiles.csv"); //id, name, range_km, warheads, yield_kt
const COUNTRIES_CSV: &str = include_str!("../nuclear_exchange/countries.csv"); //id, side (west or east)

const EARTH_KM: f64 = 6371.0;
const LAUNCH_RATE: f64 = 2.995_732_273_553_991 / 300.0; //per missile left and second: ln 20 / 300, so 95% of the missiles are away after five minutes
const MISSILE_SPEED: f64 = 0.12; //radians a second: about 760 km/s, a twenty-minute flight in ten seconds
const MAX_STEP: f64 = 0.1; //seconds: the simulation steps at most this far a frame, so a stall doesn't jump it
const FLASH_SECONDS: f64 = 1.2;
const MAX_KILL_SHARE: f64 = 0.5; //the most of a city one warhead kills, however large

const SEA_ID: &str = "sea"; //the land_sea layer's group
const NATO_COLOR: [f32; 4] = [0.12, 0.24, 0.6, 1.0];
const PACT_COLOR: [f32; 4] = [0.6, 0.1, 0.1, 1.0];
const WEST_ALLY_COLOR: [f32; 4] = [0.25, 0.31, 0.45, 1.0]; //NATO's, muted
const EAST_ALLY_COLOR: [f32; 4] = [0.45, 0.26, 0.26, 1.0]; //the Pact's, muted
const LAND_COLOR: [f32; 4] = [0.27, 0.27, 0.28, 1.0];
const SEA_COLOR: [f32; 4] = [0.0, 0.0, 0.0, 1.0];
const WEST_FORCES: [f32; 4] = [0.4, 0.68, 1.0, 1.0];
const EAST_FORCES: [f32; 4] = [1.0, 0.32, 0.26, 1.0];
const SPENT: f32 = 0.35; //a spent launcher's brightness
const CITY_TINT: f32 = 0.45; //how far a city's disk is lightened from its country's fill toward white, so it stands out on it
const SILO_RADIUS: f32 = 2.5; //logical pixels
const SUB_RADIUS: f32 = 4.5;
const CITY_KM: f64 = 15.0; //a city's disk on the surface: this, plus CITY_KM_PER_SQRT_M times the square root of its population in millions
const CITY_KM_PER_SQRT_M: f64 = 25.0;
const CITY_MIN_PX: f32 = 1.5;
const CITY_MAX_PX: f32 = 20.0;
const MISSILE_RADIUS: f32 = 2.0;
const BORDER: LineStyle = LineStyle::solid([0.0, 0.0, 0.0, 0.7], 0.8);
const GRATICULE: LineStyle = LineStyle::solid([1.0, 1.0, 1.0, 0.07], 0.75);
const TRAIL_DASH: Dash = Dash { on_px: 3.0, off_px: 4.0 };
const TRAIL_ALPHA: f32 = 0.35;
const RANGE: LineStyle = LineStyle::dashed([1.0, 0.25, 0.2, 0.9], 1.5, Dash { on_px: 8.0, off_px: 6.0 });
const FRAME: LineStyle = LineStyle::solid([1.0, 1.0, 1.0, 0.85], 1.5); //the main view's frame on the minimap
const FRAME_SAMPLES: usize = 32; //per side of the main view
const FRAME_BISECTIONS: usize = 12; //finding the last point of a sample's ray that lands on the map
pub(super) const BACKGROUND: egui::Color32 = egui::Color32::from_rgb(30, 33, 42); //behind the panels, set off from the black sea
const MINIMAP_MAX_LAT: f64 = 80.0 * PI / 180.0;
const POLAR_REACH: f64 = PI / 3.0; //radians from the pole the polar map shows: to 30° N, about the US-Mexico border
const ZOOM_PER_SCROLL: f32 = 0.003; //the main view's zoom per logical pixel of scroll, as a power of e

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Side {
    West,
    East,
}

impl Side {
    fn forces(self) -> [f32; 4] {
        match self {
            Side::West => WEST_FORCES,
            Side::East => EAST_FORCES,
        }
    }
}

struct Missile {
    name: &'static str,
    range_km: f64,
    warheads: u32,
    yield_kt: f64,
}

impl Missile {
    //the share of a city one hit leaves alive: each warhead kills a share growing with the cube root of its yield, as a blast's reach does
    fn survivors(&self) -> f64 {
        let share = (0.1 * (self.yield_kt / 100.0).cbrt()).min(MAX_KILL_SHARE);
        (1.0 - share).powi(self.warheads as i32)
    }
}

struct City {
    name: &'static str,
    country: &'static str,
    pos: DVec3,
    color: [f32; 4],
    start: f64, //its population before the war
    population: f64,
    marker: MarkerId,
}

struct Launcher {
    id: &'static str,
    sub: bool,
    country: &'static str,
    side: Side,
    pos: DVec3,
    missile: usize,
    total: u32,
    left: u32,
    next: f64,         //simulation seconds when it fires again; infinite once it has nothing left to fire or nothing to fire at
    targets: Vec<u32>, //the enemy cities in its range
    marker: MarkerId,
    polar: Option<MarkerId>, //its marker on the polar map, until it is spent
}

struct Flight {
    from: DVec3,
    to: DVec3,
    length: f64, //radians
    launched: f64,
    side: Side,
    target: u32,
    missile: usize,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Hovered {
    City(usize),
    Launcher(usize),
}

//a csv table without quoting, as the showcase's are written: its rows past the header, each split into exactly fields fields
fn rows(csv: &'static str, fields: usize) -> impl Iterator<Item = Vec<&'static str>> {
    csv.lines().skip(1).filter(|l| !l.is_empty()).map(move |l| {
        let row: Vec<&str> = l.split(',').collect();
        assert_eq!(row.len(), fields, "a row of {fields} fields: {l}");
        row
    })
}

//an id as a reader would write it: a country's or a silo field's
fn display_name(id: &str) -> String {
    match id {
        "us" | "uk" | "ussr" => id.to_uppercase(),
        _ => id
            .split('_')
            .map(|w| {
                let mut c = w.chars();
                c.next().map_or(String::new(), |f| f.to_uppercase().chain(c).collect())
            })
            .collect::<Vec<_>>()
            .join(" "),
    }
}

//an integer with its thousands grouped
fn grouped(n: f64) -> String {
    let digits = format!("{:.0}", n.max(0.0));
    let mut out = String::new();
    for (i, c) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(c);
    }
    out
}

fn mix(a: [f32; 4], b: [f32; 4], t: f32) -> [f32; 4] {
    std::array::from_fn(|i| a[i] + (b[i] - a[i]) * t)
}

fn city_style(color: [f32; 4], population: f64) -> MarkerStyle {
    let radius_rad = (CITY_KM + CITY_KM_PER_SQRT_M * (population / 1e6).sqrt()) / EARTH_KM;
    MarkerStyle::disk(color, CITY_MIN_PX).with_size(MarkerSize::Surface {
        radius_rad,
        min_px: CITY_MIN_PX,
        max_px: CITY_MAX_PX,
    })
}

fn launcher_style(side: Side, sub: bool, spent: bool) -> MarkerStyle {
    let [r, g, b, a] = side.forces();
    let k = if spent { SPENT } else { 1.0 };
    MarkerStyle::disk([r * k, g * k, b * k, a], if sub { SUB_RADIUS } else { SILO_RADIUS })
}

//a time drawn from the exponential distribution of the given rate
fn exponential(rng: &mut Rng, rate: f64) -> f64 {
    -(1.0 - rng.unit() as f64).ln() / rate
}

//arcs joining consecutive points, skipping any two too close (or opposite) for an arc
fn polyline(points: &[DVec3], style: LineStyle, out: &mut Vec<OverlayArc>) {
    out.extend(
        points
            .windows(2)
            .filter(|w| (w[0] - w[1]).length() > 1e-9 && (w[0] + w[1]).length() > 1e-9)
            .map(|w| OverlayArc { a: w[0], b: w[1], style }),
    );
}

pub(super) fn bruhl_rect(r: egui::Rect) -> Rect {
    Rect {
        min: Vec2::new(r.min.x, r.min.y),
        size: Vec2::new(r.width(), r.height()),
    }
}

pub(super) struct NuclearExchange {
    pub(super) map: Arc<Map>,
    pub(super) first_set: usize, //the cities' index among the showcase's marker sets. the silos and subs follow it, then the polar map's (all one size, the spent ones removed), then the hovered launcher's range
    missiles: Vec<Missile>,
    cities: Vec<City>,
    launchers: Vec<Launcher>,
    flights: Vec<Flight>,
    flashes: Vec<(DVec3, f64)>, //where and when a missile landed, while its flash lasts
    sim: f64,                   //seconds of war so far
    paused: bool,
    launched: u32,
    pub(super) main: Viewport,
    hovered: Option<Hovered>,
    range: Option<(usize, PathId)>, //the launcher whose range is drawn, and its path
}

impl NuclearExchange {
    //the tables read against the map, the mode styled by alliance, and the cities' and the launchers' marker sets pushed onto sets
    pub(super) fn new(mode: &mut MapMode, sets: &mut Vec<Markers>, anchor: (f64, f64, f64), rng: &mut Rng) -> Self {
        let file = file();
        let map = file.map.clone();
        let place = |id: &str, kind: &str| {
            let p = file.places.iter().find(|p| p.id == id).unwrap_or_else(|| panic!("no place {id}"));
            assert_eq!(p.kind, kind, "{id}'s kind");
            p.pos()
        };
        let sides: HashMap<&str, Side> = rows(COUNTRIES_CSV, 2)
            .map(|r| (r[0], if r[1] == "east" { Side::East } else { Side::West }))
            .collect();
        //each country's fill: an alliance's own color for its members, a muted one for its allies
        let alliances = file.layer("alliances").expect("the map has its alliances");
        let country_color = |country: &str| match alliances.group_of(country).map(|g| alliances.groups[g].id.as_str()) {
            Some("nato") => NATO_COLOR,
            Some("warsaw_pact") => PACT_COLOR,
            _ => match sides.get(country) {
                Some(Side::West) => WEST_ALLY_COLOR,
                Some(Side::East) => EAST_ALLY_COLOR,
                None => LAND_COLOR,
            },
        };
        let countries = file.layer("countries").expect("the map has its countries");
        let (mut colors, mut groups) = (Vec::with_capacity(map.area_count()), Vec::with_capacity(map.area_count()));
        for a in 0..map.area_count() {
            let id = map.area_id(bruhl::AreaId(a as u32));
            let country = id.and_then(|id| countries.group_of(id));
            let sea = id.and_then(|id| file.area_group("land_sea", id)).is_some_and(|g| g.id == SEA_ID);
            let (color, group) = match country {
                _ if sea => (SEA_COLOR, u32::MAX),
                Some(c) => (country_color(&countries.groups[c].id), c as u32 + 1),
                None => (LAND_COLOR, 0), //the land no side counts on, one group so no border runs inside it
            };
            colors.push(color);
            groups.push(group);
        }
        mode.set_area_colors(&colors);
        mode.set_area_groups(&groups);
        mode.set_border_style(BorderClass::BetweenGroups, Some(BORDER));
        mode.set_border_style(BorderClass::WithinGroup, None);
        mode.set_border_style(BorderClass::OneSided, None);
        mode.set_graticule(Some(GRATICULE));

        let missiles: Vec<(&str, Missile)> = rows(MISSILES_CSV, 5)
            .map(|r| {
                let missile = Missile {
                    name: r[1],
                    range_km: r[2].parse().expect("a range"),
                    warheads: r[3].parse().expect("a warhead count"),
                    yield_kt: r[4].parse().expect("a yield"),
                };
                (r[0], missile)
            })
            .collect();
        let missile_index = |id: &str| missiles.iter().position(|m| m.0 == id).unwrap_or_else(|| panic!("no missile {id}"));

        let first_set = sets.len();
        let mut city_set = Markers::new();
        let cities: Vec<City> = rows(CITIES_CSV, 4)
            .enumerate()
            .map(|(i, r)| {
                let pos = place(r[0], "city");
                let population: f64 = r[3].parse().expect("a population");
                let color = mix(country_color(r[2]), [1.0; 4], CITY_TINT);
                let marker = city_set.add(Marker {
                    tag: i as u64,
                    ..Marker::new(pos, city_style(color, population))
                });
                City {
                    name: r[1],
                    country: r[2],
                    pos,
                    color,
                    start: population,
                    population,
                    marker,
                }
            })
            .collect();

        let (mut launcher_set, mut polar_set) = (Markers::new(), Markers::new());
        let silos = rows(SILOS_CSV, 3).map(|r| (r[0], false, r[1], r[2], 1));
        let subs = rows(SUBS_CSV, 4).map(|r| (r[0], true, r[1], r[2], r[3].parse().expect("a missile count")));
        let launchers = silos
            .chain(subs)
            .enumerate()
            .map(|(i, (id, sub, country, missile, total))| {
                let pos = place(id, if sub { "sub" } else { "silo" });
                let side = sides[country];
                let missile = missile_index(missile);
                let reach = missiles[missile].1.range_km / EARTH_KM;
                let targets: Vec<u32> = (0..cities.len() as u32)
                    .filter(|&c| {
                        let city = &cities[c as usize];
                        sides.get(city.country).is_some_and(|&s| s != side) && spherical_distance(pos, city.pos) <= reach
                    })
                    .collect();
                let next = if targets.is_empty() {
                    f64::INFINITY
                } else {
                    exponential(rng, total as f64 * LAUNCH_RATE)
                };
                let marker = launcher_set.add(Marker {
                    tag: i as u64,
                    ..Marker::new(pos, launcher_style(side, sub, targets.is_empty()))
                });
                let polar = polar_set.add(Marker {
                    tag: i as u64,
                    ..Marker::new(pos, launcher_style(side, false, targets.is_empty()))
                });
                Launcher {
                    id,
                    sub,
                    country,
                    side,
                    pos,
                    missile,
                    total,
                    left: total,
                    next,
                    targets,
                    marker,
                    polar: Some(polar),
                }
            })
            .collect();
        sets.extend([city_set, launcher_set, polar_set, Markers::new()]);

        let (lat, lon, span) = anchor;
        let mut main = Viewport::default();
        main.set_anchor(lat, lon, span);
        Self {
            map,
            first_set,
            missiles: missiles.into_iter().map(|(_, m)| m).collect(),
            cities,
            launchers,
            flights: Vec::new(),
            flashes: Vec::new(),
            sim: 0.0,
            paused: false,
            launched: 0,
            main,
            hovered: None,
            range: None,
        }
    }

    //the panels: the main view over the whole rect, the Mercator minimap in its bottom right corner and the polar map in its top right, both over it
    pub(super) fn layout(rect: egui::Rect) -> [egui::Rect; 3] {
        let margin = 8.0;
        let aspect = (std::f64::consts::TAU / (2.0 * MINIMAP_MAX_LAT.tan().asinh())) as f32;
        let mut width = (rect.width() * 0.24).clamp(160.0, 460.0);
        let polar_of = |width: f32| width * 0.7;
        //both insets fit the height, with a margin round each
        let tall = |width: f32| width / aspect + polar_of(width) + 3.0 * margin;
        if tall(width) > rect.height() {
            width *= rect.height() / tall(width);
        }
        let minimap = egui::Rect::from_min_size(
            rect.max - egui::vec2(width + margin, width / aspect + margin),
            egui::vec2(width, width / aspect),
        );
        let side = polar_of(width);
        let polar = egui::Rect::from_min_size(egui::pos2(rect.max.x - side - margin, rect.min.y + margin), egui::vec2(side, side));
        [rect, minimap, polar]
    }

    //the panel at p: the polar map's disk, the minimap, then the main view under them
    pub(super) fn panel_at(panels: &[egui::Rect; 3], p: egui::Pos2) -> Option<usize> {
        let [main, minimap, polar] = *panels;
        if p.distance(polar.center()) <= polar.width() / 2.0 {
            Some(2)
        } else if minimap.contains(p) {
            Some(1)
        } else {
            main.contains(p).then_some(0)
        }
    }

    //each panel's camera: the main view's own, the minimap's whole world, and the polar map's disk round the north pole, lon 0 down
    pub(super) fn viewports(&self) -> [Viewport; 3] {
        let mut minimap = Viewport::flat(bruhl::Camera2D::default(), Projection::Mercator);
        minimap.flat.params.mercator_max_lat = MINIMAP_MAX_LAT;
        minimap.flat.height = 2.0 * MINIMAP_MAX_LAT.tan().asinh();
        let mut polar = Viewport::flat(bruhl::Camera2D::default(), Projection::AzimuthalEquidistant);
        polar.flat.params.azimuthal_max_dist = POLAR_REACH;
        polar.set_anchor(PI / 2.0, 0.0, 2.0 * POLAR_REACH); //north up, which at the pole puts lon 0 down
        [self.main, minimap, polar]
    }

    //the main view's switch at the top middle of it, fitted round its texts, which come laid out, the current view's lit
    fn switch(painter: &egui::Painter, main: egui::Rect, globe: bool) -> (egui::Rect, [Arc<egui::Galley>; 3]) {
        const PAD: f32 = 12.0;
        const GAP: f32 = 8.0;
        let lit = |on: bool| egui::Color32::from_white_alpha(if on { 240 } else { 110 });
        let text = |s: &str, on: bool| painter.layout_no_wrap(s.to_owned(), egui::FontId::proportional(14.0), lit(on));
        let texts = [text("Globe", globe), text("|", true), text("Equirectangular", !globe)];
        let width = 2.0 * PAD + 2.0 * GAP + texts.iter().map(|t| t.size().x).sum::<f32>();
        let rect = egui::Rect::from_center_size(egui::pos2(main.center().x, main.min.y + 20.0), egui::vec2(width, 26.0));
        (rect, texts)
    }

    fn switch_view(&mut self) {
        let view = match self.main.view {
            View::Globe => View::Flat(Projection::Equirectangular),
            View::Flat(_) => View::Globe,
        };
        self.main.set_view(view);
    }

    //space pauses, V or the switch toggles the main view between globe and equirectangular; a drag or scroll in the main view moves or zooms it, and a click or drag on the minimap centers the main view on that point
    pub(super) fn input(&mut self, ui: &egui::Ui, response: &egui::Response, panels: &[egui::Rect; 3]) {
        let [main, minimap, _] = *panels;
        let (space, v, scroll, origin) = ui.input(|i| {
            (
                i.key_pressed(egui::Key::Space),
                i.key_pressed(egui::Key::V),
                i.smooth_scroll_delta.y,
                i.pointer.press_origin(),
            )
        });
        if space {
            self.paused = !self.paused;
        }
        let in_main = |p: egui::Pos2| Self::panel_at(panels, p) == Some(0);
        let (switch, _) = Self::switch(ui.painter(), main, self.main.view == View::Globe);
        let clicked_switch = response.clicked() && response.interact_pointer_pos().is_some_and(|p| switch.contains(p));
        if v || clicked_switch {
            self.switch_view();
        }
        let rect = bruhl_rect(main);
        if let (Some(origin), Some(pos)) = (origin.or(response.interact_pointer_pos()), response.interact_pointer_pos())
            && (response.dragged() || response.clicked())
        {
            if minimap.contains(origin) {
                let [_, minimap_view, _] = self.viewports();
                let cursor = Vec2::new(pos.x, pos.y).clamp(
                    Vec2::new(minimap.min.x, minimap.min.y),
                    Vec2::new(minimap.max.x - 0.01, minimap.max.y - 0.01),
                );
                if let Some(hit) = cursor_to_surface(cursor, bruhl_rect(minimap), &minimap_view) {
                    let (lat, lon) = unit_to_lat_lon(hit.point);
                    let span = self.main.angular_span();
                    self.main.set_anchor(lat, lon, span);
                }
            } else if in_main(origin) && response.dragged() {
                let delta = response.drag_delta();
                self.main.drag(Vec2::new(pos.x - delta.x, pos.y - delta.y), Vec2::new(pos.x, pos.y), rect);
            }
        }
        if scroll != 0.0
            && let Some(hover) = response.hover_pos()
            && in_main(hover)
        {
            self.main
                .zoom((-scroll * ZOOM_PER_SCROLL).exp() as f64, Some(Vec2::new(hover.x, hover.y)), rect);
        }
    }

    //advance the war by dt seconds unless paused: launchers whose time has come fire, flights move on, and those arriving strike their city
    pub(super) fn step(&mut self, dt: f64, sets: &mut [Markers], rng: &mut Rng) {
        if self.paused {
            return;
        }
        self.sim += dt.min(MAX_STEP);
        let [city_set, launcher_set, polar_set] = &mut sets[self.first_set..self.first_set + 3] else {
            unreachable!()
        };
        for l in &mut self.launchers {
            while l.next <= self.sim {
                //a target weighted by its people, so a struck city draws fewer missiles
                let total: f64 = l.targets.iter().map(|&c| self.cities[c as usize].population).sum();
                let mut pick = rng.unit() as f64 * total;
                let target = *l
                    .targets
                    .iter()
                    .find(|&&c| {
                        pick -= self.cities[c as usize].population;
                        pick < 0.0
                    })
                    .unwrap_or(&l.targets[0]);
                let to = self.cities[target as usize].pos;
                self.flights.push(Flight {
                    from: l.pos,
                    to,
                    length: spherical_distance(l.pos, to),
                    launched: l.next,
                    side: l.side,
                    target,
                    missile: l.missile,
                });
                self.launched += 1;
                l.left -= 1;
                if l.left == 0 {
                    l.next = f64::INFINITY;
                    launcher_set.set_style(l.marker, launcher_style(l.side, l.sub, true));
                    if let Some(polar) = l.polar.take() {
                        polar_set.remove(polar);
                    }
                } else {
                    l.next += exponential(rng, l.left as f64 * LAUNCH_RATE);
                }
            }
        }
        let (sim, missiles, cities, flashes) = (self.sim, &self.missiles, &mut self.cities, &mut self.flashes);
        self.flights.retain(|f| {
            if (sim - f.launched) * MISSILE_SPEED < f.length {
                return true;
            }
            let city = &mut cities[f.target as usize];
            city.population *= missiles[f.missile].survivors();
            city_set.set_style(city.marker, city_style(city.color, city.population));
            flashes.push((f.to, f.launched + f.length / MISSILE_SPEED));
            false
        });
        flashes.retain(|&(_, at)| sim - at < FLASH_SECONDS);
    }

    //which sets each panel draws, the range under the launchers: everything on the main view, the cities on the minimap, the launchers with missiles left on the polar map
    pub(super) fn shown(&self) -> [Vec<usize>; 3] {
        let [cities, launchers, polar, range] = std::array::from_fn(|i| self.first_set + i);
        [vec![cities, range, launchers], vec![cities, range], vec![range, polar]]
    }

    //the city or launcher under the cursor in the panel it is over, picked through that panel's view, and a hovered launcher's range drawn as a circle path, its dashes running on round it, tessellated once rather than every frame
    pub(super) fn hover(&mut self, under_cursor: Option<(usize, Vec2, Rect)>, views: &[MapView], mode: &MapMode, sets: &mut [Markers]) {
        let shown = self.shown();
        let picked = under_cursor.and_then(|(panel, cursor, rect)| {
            let panel_sets: Vec<&Markers> = shown[panel].iter().map(|&i| &sets[i]).collect();
            let options = PickOptions {
                markers: true,
                paths: false,
                edges: false,
                areas: false,
                ..PickOptions::default()
            };
            let HitTarget::Marker { set, id } = views[panel].pick(cursor, rect, &self.map, mode, &panel_sets, options)?.target else {
                return None;
            };
            let tag = panel_sets[set].get(id)?.tag as usize;
            Some(if shown[panel][set] == self.first_set {
                Hovered::City(tag)
            } else {
                Hovered::Launcher(tag)
            })
        });
        self.hovered = picked;
        let launcher = match picked {
            Some(Hovered::Launcher(l)) => Some(l),
            _ => None,
        };
        if launcher != self.range.map(|(l, _)| l) {
            let set = &mut sets[self.first_set + 3];
            if let Some((_, path)) = self.range.take() {
                set.remove_path(path);
            }
            self.range = launcher.map(|l| {
                let at = &self.launchers[l];
                (l, set.add_circle(at.pos, self.missiles[at.missile].range_km / EARTH_KM, RANGE))
            });
        }
    }

    //each panel's overlays this frame: the missiles and their flashes everywhere, their trails on the main and polar views, and the main view's frame on the minimap
    pub(super) fn overlays(&self, main: egui::Rect, arcs: &mut [Vec<OverlayArc>], points: &mut [Vec<OverlayPoint>]) {
        for f in &self.flights {
            let t = ((self.sim - f.launched) * MISSILE_SPEED / f.length).clamp(0.0, 1.0);
            let pos = slerp(f.from, f.to, t);
            let [r, g, b, _] = mix(f.side.forces(), [1.0; 4], 0.5);
            if (pos - f.from).length() > 1e-6 {
                let trail = OverlayArc {
                    a: f.from,
                    b: pos,
                    style: LineStyle::dashed([r, g, b, TRAIL_ALPHA], 1.0, TRAIL_DASH),
                };
                arcs[0].push(trail);
                arcs[2].push(trail);
            }
            for (panel, radius) in [(0, MISSILE_RADIUS), (1, MISSILE_RADIUS * 0.75), (2, MISSILE_RADIUS)] {
                points[panel].push(OverlayPoint {
                    pos,
                    color: [r, g, b, 1.0],
                    radius_px: radius,
                });
            }
        }
        for &(pos, at) in &self.flashes {
            let age = ((self.sim - at) / FLASH_SECONDS) as f32;
            for (panel, size) in [(0, 14.0), (1, 6.0), (2, 9.0)] {
                points[panel].push(OverlayPoint {
                    pos,
                    color: [1.0, 0.85, 0.5, 0.9 * (1.0 - age)],
                    radius_px: 2.0 + size * age,
                });
            }
        }
        polyline(&view_frame(&self.main, bruhl_rect(main)), FRAME, &mut arcs[1]);
    }

    //what the cursor rests on, for the tooltip
    pub(super) fn tooltip(&self) -> Option<String> {
        Some(match self.hovered? {
            Hovered::City(c) => {
                let c = &self.cities[c];
                let lost = 1.0 - c.population / c.start;
                let mut text = format!("{}, {}\nPopulation {}", c.name, display_name(c.country), grouped(c.population));
                if lost > 0.0 {
                    text += &format!(" of {} ({:.0}% killed)", grouped(c.start), lost * 100.0);
                }
                text
            }
            Hovered::Launcher(l) => {
                let l = &self.launchers[l];
                let m = &self.missiles[l.missile];
                let what = if l.sub {
                    format!("{} submarine", display_name(l.country))
                } else {
                    format!(
                        "{} silo at {}",
                        display_name(l.country),
                        display_name(l.id.trim_end_matches(|c: char| c.is_ascii_digit() || c == '_'))
                    )
                };
                let warheads = if m.warheads > 1 { format!("{} × ", m.warheads) } else { String::new() };
                let mut text = format!(
                    "{what}\n{}: {} of {} missiles left\nRange {} km, {warheads}{} kt",
                    m.name,
                    l.left,
                    l.total,
                    grouped(m.range_km),
                    grouped(m.yield_kt)
                );
                if l.targets.is_empty() {
                    text += "\nNo enemy city in range";
                }
                text
            }
        })
    }

    //the main view's switch, the insets' frames and the polar map's name, the pause sign, the readout and the tooltip at the cursor
    pub(super) fn draw_hud(&self, painter: &egui::Painter, panels: &[egui::Rect; 3], cursor: Option<egui::Pos2>, tooltip: Option<&str>) {
        let [main, minimap, polar] = *panels;
        let frame = egui::Stroke::new(1.0_f32, egui::Color32::from_gray(140));
        painter.rect_stroke(minimap, 0.0, frame, egui::StrokeKind::Outside);
        painter.circle_stroke(polar.center(), polar.width() / 2.0 + 0.5, frame);
        let font = egui::FontId::proportional(14.0);
        painter.text(
            polar.center_bottom() + egui::vec2(0.0, 6.0),
            egui::Align2::CENTER_TOP,
            "North pole",
            font.clone(),
            egui::Color32::from_white_alpha(200),
        );
        let (switch, [globe, bar, flat]) = Self::switch(painter, main, self.main.view == View::Globe);
        let hovered = cursor.is_some_and(|c| switch.contains(c));
        painter.rect_filled(switch, 4.0, egui::Color32::from_black_alpha(if hovered { 230 } else { 170 }));
        let mut x = switch.min.x + 12.0;
        for text in [globe, bar, flat] {
            let width = text.size().x;
            painter.galley(egui::pos2(x, switch.center().y - text.size().y / 2.0), text, egui::Color32::WHITE);
            x += width + 8.0;
        }
        if self.paused {
            painter.text(
                egui::pos2(switch.center().x, switch.max.y + 8.0),
                egui::Align2::CENTER_TOP,
                "Paused",
                egui::FontId::proportional(18.0),
                egui::Color32::from_rgb(255, 210, 120),
            );
        }
        let readout = painter.layout_no_wrap(self.readout(), font.clone(), egui::Color32::from_white_alpha(210));
        let at = main.left_bottom() + egui::vec2(12.0, -10.0 - readout.size().y);
        painter.rect_filled(
            egui::Rect::from_min_size(at, readout.size()).expand(6.0),
            4.0,
            egui::Color32::from_black_alpha(170),
        );
        painter.galley(at, readout, egui::Color32::WHITE);
        if let (Some(text), Some(cursor)) = (tooltip, cursor) {
            let galley = painter.layout_no_wrap(text.to_owned(), font, egui::Color32::from_white_alpha(235));
            let mut at = cursor + egui::vec2(16.0, 16.0);
            //kept on screen: flipped to the cursor's other side near the right and bottom edges
            if at.x + galley.size().x + 8.0 > painter.clip_rect().max.x {
                at.x = cursor.x - 16.0 - galley.size().x;
            }
            if at.y + galley.size().y + 8.0 > painter.clip_rect().max.y {
                at.y = cursor.y - 16.0 - galley.size().y;
            }
            painter.rect_filled(
                egui::Rect::from_min_size(at, galley.size()).expand(6.0),
                4.0,
                egui::Color32::from_black_alpha(220),
            );
            painter.galley(at, galley, egui::Color32::WHITE);
        }
    }

    fn readout(&self) -> String {
        let total: u32 = self.launchers.iter().map(|l| l.total).sum();
        let (now, start) = self.cities.iter().fold((0.0, 0.0), |(n, s), c| (n + c.population, s + c.start));
        let seconds = self.sim as u32;
        format!(
            "T+{}:{:02}   Launched {}/{total}   In flight {}   Alive {:.0}M/{:.0}M\nSpace: pause   V: globe/flat   Drag, scroll or click the minimap to look around",
            seconds / 60,
            seconds % 60,
            self.launched,
            self.flights.len(),
            now / 1e6,
            start / 1e6
        )
    }
}

//the outline of what a view shows, as sphere points: along each ray from the rect's middle to a point on its border, the farthest point that lands on the map, so a globe whose limb fits inside the rect gives its limb
fn view_frame(viewport: &Viewport, rect: Rect) -> Vec<DVec3> {
    let center = rect.min + rect.size * 0.5;
    let land = |p: Vec2| cursor_to_surface(p, rect, viewport).map(|h| h.point);
    if land(center).is_none() {
        return Vec::new();
    }
    let corners = [
        rect.min,
        rect.min + Vec2::new(rect.size.x, 0.0),
        rect.min + rect.size,
        rect.min + Vec2::new(0.0, rect.size.y),
    ];
    let inset = Vec2::splat(0.5); //the border's own pixels are the rect's last
    (0..4 * FRAME_SAMPLES + 1)
        .filter_map(|k| {
            let (side, t) = ((k / FRAME_SAMPLES) % 4, (k % FRAME_SAMPLES) as f32 / FRAME_SAMPLES as f32);
            let border = corners[side]
                .lerp(corners[(side + 1) % 4], t)
                .clamp(rect.min + inset, rect.min + rect.size - inset);
            if let Some(p) = land(border) {
                return Some(p);
            }
            let (mut lo, mut hi) = (0.0, 1.0);
            for _ in 0..FRAME_BISECTIONS {
                let mid = 0.5 * (lo + hi);
                if land(center.lerp(border, mid)).is_some() {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            land(center.lerp(border, lo))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    //every place on the map has its row in the tables (and NuclearExchange::new finds every row's place, of its kind), every country group has its side, and every launcher has an enemy city in its range
    #[test]
    fn the_tables_cover_the_map() {
        let file = file();
        let kinds: Vec<(&str, usize)> = [
            ("city", rows(CITIES_CSV, 4).count()),
            ("silo", rows(SILOS_CSV, 3).count()),
            ("sub", rows(SUBS_CSV, 4).count()),
        ]
        .into_iter()
        .collect();
        for (kind, count) in kinds {
            assert_eq!(file.places.iter().filter(|p| p.kind == kind).count(), count, "{kind} rows");
        }
        let sides: Vec<&str> = rows(COUNTRIES_CSV, 2).map(|r| r[0]).collect();
        let countries = file.layer("countries").unwrap();
        assert_eq!(sides.len(), countries.groups.len());
        assert!(countries.groups.iter().all(|g| sides.contains(&g.id.as_str())));
        let mut rng = Rng(1);
        let war = NuclearExchange::new(&mut MapMode::new(), &mut Vec::new(), (0.0, 0.0, 2.0), &mut rng);
        let idle: Vec<&str> = war.launchers.iter().filter(|l| l.targets.is_empty()).map(|l| l.id).collect();
        assert!(idle.is_empty(), "launchers with nothing in range: {idle:?}");
    }

    //with nothing in the way, 95% of the missiles are away after five minutes, give or take
    #[test]
    fn most_missiles_are_away_in_five_minutes() {
        let mut rng = Rng(7);
        let mut sets = Vec::new();
        let mut war = NuclearExchange::new(&mut MapMode::new(), &mut sets, (0.0, 0.0, 2.0), &mut rng);
        let total: u32 = war.launchers.iter().map(|l| l.total).sum();
        for _ in 0..3000 {
            war.step(MAX_STEP, &mut sets, &mut rng);
        }
        let away = war.launched as f64 / total as f64;
        assert!((0.93..0.97).contains(&away), "{away} launched after 300 s");
        assert!(war.cities.iter().any(|c| c.population < c.start), "something was hit");
    }

    #[test]
    fn numbers_read_grouped() {
        assert_eq!(grouped(1234567.4), "1,234,567");
        assert_eq!(grouped(999.0), "999");
        assert_eq!(display_name("west_germany"), "West Germany");
        assert_eq!(display_name("ussr"), "USSR");
    }
}
