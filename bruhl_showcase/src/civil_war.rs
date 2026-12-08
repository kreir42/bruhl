//the Civil War showcase: the war from Fort Sumter (April 12, 1861) to the last surrender (May 26, 1865), a day every 1/DAYS_PER_SECOND seconds, on every county of 1861 (civil_war/: civil_war.bruhl and CSV tables keyed by its ids). the states take their sides on their dates. each battle of the CWSAC's list flashes on its days and hands its winner the counties within its reach (farther along rivers and railroads), or leaves them contested; the surrenders of 1865 hand the Union the rest. counties are filled by their state's side and patterned where occupied, contested, blockaded or neutral. the armies move between their commanders' battles, their road behind them. rivers, railroads, cities, counties and states are named by zoom; a hovered river, railroad, road or county is lit on its own view alone, and a hovered battle's, city's or army's tooltip is pinned beside it (surface_to_screen). M switches the fills between the sides and the relief. T fades in the theaters of war over the counties: a second layer over a map of its own (theaters.csv), whose borders cross the counties' freely, dotted and tinted over the counties' borders (ViewContent::edges_per_layer), and named; a hovered county names its theater too (MapView::areas_at). the main view is interactive, and an equirectangular overview in its corner recenters it
use super::hud::{Switch, draw_readout, draw_tooltip, grouped, mix, navigate, push, rows};
use super::{Panel, Showcase};
use bruhl::{
    AREA_NAME_Z, Area, AreaId, AreaLabel, AreaLabelStyle, AreaPattern, Background, BorderClass, Camera2D, Collision, Color, Dash, Edge, EdgeId,
    FontId, HitTarget, IconId, Label, LabelId, LabelPlace, LabelStyle, Labels, LineStyle, MARKER_Z, Map, MapBuilder, MapFile, MapMode, Marker,
    MarkerId, MarkerRef, MarkerSize, MarkerStyle, Markers, NamesShown, OverlayLine, OverlayPoint, PathId, Pattern, PickOptions, Point, Projection,
    Rect, Rotation, ScaleRange, ScreenPos, Vertex, VertexId, View, Viewport, surface_to_screen,
};
use bruhl_egui::LayerFrame;
use bruhl_wgpu::MapView;
use eframe::egui;
use std::{
    collections::{HashMap, VecDeque},
    sync::Arc,
};

pub(super) fn file() -> &'static MapFile {
    bruhl::include_map!("../civil_war/civil_war.bruhl")
}

//the game's own tables, keyed by the map's ids
const COUNTIES_CSV: &str = include_str!("../civil_war/counties.csv"); //id, name, state, kind, state_1863 (west_virginia for the counties that left Virginia)
const STATES_CSV: &str = include_str!("../civil_war/states.csv"); //id, name, side, from, before: its side from that date, and before it
const CITIES_CSV: &str = include_str!("../civil_war/cities.csv"); //id, name, state, population_1860 (blank where the census's largest hundred leave it out), why (census, capital, war)
const BATTLES_CSV: &str = include_str!("../civil_war/battles.csv"); //id, name, start, end, result, significance (A-D), enemy (confederate or native), campaign, union_commanders, enemy_commanders, union_casualties, enemy_casualties, casualties
const ARMIES_CSV: &str = include_str!("../civil_war/armies.csv"); //id, side, name, commander, short, from, to: an army under one commander
const RIVERS_CSV: &str = include_str!("../civil_war/rivers.csv"); //id, name, points ("lat lon" pairs, degrees): the steamboat rivers of 1861
const RAILROADS_CSV: &str = include_str!("../civil_war/railroads.csv"); //id, name, points: the railroads running by 1861
const THEATERS_CSV: &str = include_str!("../civil_war/theaters.csv"); //left, right, points: the chains bounding the theaters of war, each with the theater on its left and on its right looking along it (blank for none), traced roughly along the Appalachians and offshore, and along the Mississippi as rivers.csv has it (written by civil_war_sources/gen/theaters.py)

const TERRAIN: &str = "terrain"; //the file's relief, under the Terrain look
//the theaters of war, a second layer over the counties: id, name and ink, their dots' color and, at THEATER_TINT, their fill's
const THEATERS: [(&str, &str, Color); 3] = [
    ("eastern", "Eastern Theater", Color::rgb(0.98, 0.62, 0.22)),
    ("western", "Western Theater", Color::rgb(0.45, 0.88, 0.45)),
    ("trans_mississippi", "Trans-Mississippi Theater", Color::rgb(0.8, 0.55, 0.98)),
];
const THEATER_TINT: f32 = 0.14;
const THEATER_DOTS: f32 = 0.6; //the dots' alpha
const THEATER_PERIOD_PX: f32 = 16.0; //their dots' spacing, apart from the counties' stripes
const THEATER_BORDER: LineStyle = LineStyle::dashed(Color::rgba(1.0, 0.95, 0.82, 0.85), 2.0, Dash { on_px: 10.0, off_px: 6.0 });
const THEATER_NAME_PX: (f32, f32) = (6.0, 110.0);
const THEATER_FADE_SECONDS: f64 = 0.35; //how long the theaters' fills take to fade in or out
const START: (i64, i64, i64) = (1861, 4, 12); //Fort Sumter
const HOVERED_COLOR: Color = Color::rgba(1.0, 0.8, 0.25, 0.9);
const NEIGHBOR_COLOR: Color = Color::rgba(0.3, 0.7, 0.9, 0.6);
const HOVER_BORDER: LineStyle = LineStyle::solid(Color::rgb(1.0, 0.45, 0.1), 2.5);

//the hovered county's styling: it and its neighbors filled, the borders it shares picked out. every lookup is a table the Map derived at build time
fn county_highlight(map: &Map, area: AreaId) -> (Vec<(AreaId, Color)>, Vec<EdgeId>) {
    let mut areas = vec![(area, HOVERED_COLOR)];
    let mut edges = Vec::new();
    for &neighbor in map.neighbors(area) {
        areas.push((neighbor, NEIGHBOR_COLOR));
        edges.extend_from_slice(map.border_edges(area, neighbor));
    }
    (areas, edges)
}

const END: &str = "1865-05-26"; //the Trans-Mississippi's surrender
const DAYS_PER_SECOND: f64 = 10.0;
const MAX_STEP: f64 = 0.1; //seconds: the war steps at most this far a frame, so a stall doesn't jump it
const BLOCKADE: &str = "1861-04-19"; //Lincoln's proclamation
const CONTESTED_DAYS: f64 = 60.0; //how long a drawn battle leaves its ground contested
const FLASH_DAYS: f64 = 6.0; //a battle's flash past its last day
const BATTLE_NAME_DAYS: f64 = 25.0; //a major battle's name past its last day
const REACH_DEG: [f64; 4] = [1.1, 0.7, 0.4, 0.22]; //degrees of arc a won battle of significance A to D takes ground within
const LINKED_REACH: f64 = 1.6; //how much farther a battle reaches into a county a river or railroad runs through
const DRAWN_REACH: f64 = 0.6; //a drawn battle's reach, against a won one's
const RAID_DAYS: f64 = 45.0; //how long the Confederacy holds what it wins in a state of the Union: its raids rode on, and the Union took the ground back
const SOUTH_SEA_LON_DEG: f64 = -97.5; //a coastal edge of the South east of this is on the sea, west of it on the Rio Grande

const UNION: Color = Color::rgb(0.28, 0.42, 0.7);
const TERRITORY: Color = Color::rgb(0.42, 0.5, 0.66); //the Union's territories, muted
const CONFEDERACY: Color = Color::rgb(0.6, 0.57, 0.52);
const BORDER_STATE: Color = Color::rgb(0.5, 0.42, 0.62);
const NEUTRAL: Color = Color::rgb(0.74, 0.68, 0.48);
const LAKE: Color = Color::rgb(0.1, 0.16, 0.26);
const SEA: Color = Color::rgb(0.05, 0.08, 0.13);
const TERRAIN_ALPHA: f32 = 0.3; //the sides' fill over the relief
const UNION_INK: Color = Color::rgba(0.12, 0.25, 0.62, 0.85); //occupation stripes, the holder's color
const CONFEDERATE_INK: Color = Color::rgba(0.42, 0.38, 0.33, 0.85);
const CONTESTED_INK: Color = Color::rgba(0.95, 0.8, 0.25, 0.85);
const DRAWN: Color = Color::rgb(0.95, 0.8, 0.25); //a drawn battle's swords
const BLOCKADE_INK: Color = Color::rgba(0.08, 0.12, 0.3, 0.45);
const NEUTRAL_INK: Color = Color::rgba(0.35, 0.28, 0.12, 0.6);
const PATTERN_PERIOD_PX: f32 = 7.0;
const COUNTY_BORDER: LineStyle = LineStyle::solid(Color::BLACK.with_alpha(0.22), 0.5);
const STATE_BORDER: LineStyle = LineStyle::solid(Color::rgba(0.04, 0.04, 0.07, 0.9), 1.6);
const COAST: LineStyle = LineStyle::solid(Color::rgba(0.02, 0.04, 0.1, 0.8), 1.0);
const FRONT: LineStyle = LineStyle::dashed(Color::rgb(0.85, 0.12, 0.1), 2.5, Dash { on_px: 9.0, off_px: 5.0 });
const HOVER_PULSE: f32 = 1.2; //logical pixels the hovered county's borders swell by, a second's sine
const RIVER: LineStyle = LineStyle::solid(Color::rgba(0.36, 0.6, 0.92, 0.85), 1.3);
const RAILROAD: LineStyle = LineStyle::dashed(Color::rgba(0.1, 0.08, 0.07, 0.75), 1.1, Dash { on_px: 4.0, off_px: 2.0 });
const CAPITAL_DECAL_RAD: f64 = 0.0008; //a state capital's star, painted on the map: a radius of 5 km, hidden zoomed out to the whole country and about 20 pixels across a few counties
const CAPITAL_Z: i32 = AREA_NAME_Z - 1; //a state capital's star, painted on the map: under the names painted on it and every line
const LINES_Z: i32 = MARKER_Z - 1; //the rivers', railroads' and armies' roads' draw order: under every marker, and one under a hovered one's (MARKER_Z), which so draws over the rest
const LIT_WIDEN_PX: f32 = 2.0; //how much wider a hovered river, railroad or road draws, in HOVER_BORDER's color
const RAILROAD_NAMED_DEG: f64 = 2.5; //a railroad's longest stretch is named from this long
const UNION_FORCES: Color = Color::rgb(0.25, 0.45, 1.0); //an army's banner and road
const CONFEDERATE_FORCES: Color = Color::rgb(0.85, 0.18, 0.15);
const ARMY_PX: f32 = 11.0;
const ROAD_DASH: Dash = Dash { on_px: 6.0, off_px: 4.0 };
const CITY: Color = Color::rgb(0.97, 0.95, 0.88);
const CAPITAL: Color = Color::rgb(1.0, 0.85, 0.35);
const CAPITAL_GLOW: Color = Color::rgba(1.0, 0.85, 0.35, 0.22);
const CITY_NAME: Color = Color::rgb(0.97, 0.96, 0.92);
const RIVER_NAME: Color = Color::rgb(0.68, 0.84, 1.0);
const RAILROAD_NAME: Color = Color::rgb(0.92, 0.86, 0.74);
const HALO: Color = Color::BLACK.with_alpha(0.75);
const NATIONAL_CAPITALS: [&str; 2] = ["washington_dc", "richmond_va"];
const STATE_INK: Color = Color::WHITE.with_alpha(0.5);
const NATION_INK: Color = Color::WHITE.with_alpha(0.3);
const PAINT_SHADOW: Color = Color::BLACK.with_alpha(0.45);
const STATE_PX: (f32, f32) = (4.0, 90.0); //a state's name shows while its em draws between these
const COUNTY_PX: (f32, f32) = (8.0, 14.0);
//map scales, radians of surface a logical pixel; the main view starts at about 6.5e-4 (4 km) in a window 1,160 pixels tall
const NATIONS_SCALE: f64 = 8.2e-4; //the two nations' names show at this scale or coarser
const CITY_NAMES_SCALE: f64 = 4.3e-4; //coarser than this no city is named but the national capitals; finer, those of CITY_NAMES_PEOPLE or more, and a smaller city from this times the square root of its share of them
const TOWN_SCALE: f64 = 3e-4; //the towns of the war (no census population, no capital) show their dots finer than this, and their names finer still, by CITY_NAMES_SCALE
const CITY_NAMES_PEOPLE: f64 = 150_000.0;
const DATE_AT_DEG: (f64, f64) = (31.5, -66.0); //where the date is painted, on the Atlantic
const DATE_EM_RAD: f64 = 0.022;
const DATE_INK: Color = Color::rgba(0.95, 0.92, 0.82, 0.9);
const ANCHOR: (f64, f64, f64) = (0.65, -1.6, 0.75); //where the main view starts, over the Mississippi
const OVERVIEW: (f64, f64, f64) = (0.66, -1.68, 0.5); //the overview's center and span, radians: the 1861 United States
const OVERVIEW_ASPECT: f32 = 2.2;
pub(super) const BACKGROUND: egui::Color32 = egui::Color32::from_rgb(13, 20, 33); //behind the panels: SEA

//the surrenders of 1865, each handing the Union the states its army held
const SURRENDERS: [(&str, &str, &[&str]); 4] = [
    ("1865-04-09", "Lee surrenders at Appomattox Court House", &["virginia"]),
    (
        "1865-04-26",
        "Johnston surrenders at Bennett Place",
        &["north_carolina", "south_carolina", "georgia", "florida"],
    ),
    ("1865-05-04", "Taylor surrenders at Citronelle", &["alabama", "mississippi", "tennessee"]),
    (
        "1865-05-26",
        "The Trans-Mississippi surrenders",
        &["texas", "arkansas", "louisiana", "indian_territory"],
    ),
];
const MONTHS: [&str; 12] = [
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
];

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Side {
    Union,
    Confederacy,
}

impl Side {
    fn ink(self) -> Color {
        match self {
            Side::Union => UNION_INK,
            Side::Confederacy => CONFEDERATE_INK,
        }
    }

    fn forces(self) -> Color {
        match self {
            Side::Union => UNION_FORCES,
            Side::Confederacy => CONFEDERATE_FORCES,
        }
    }

    fn name(self) -> &'static str {
        match self {
            Side::Union => "the Union",
            Side::Confederacy => "the Confederacy",
        }
    }
}

//a state's side on a day
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Allegiance {
    Union,
    Confederacy,
    Border, //a slave state that stayed in the Union
    Neutral,
}

impl Allegiance {
    fn parse(s: &str) -> Option<Self> {
        Some(match s {
            "union" => Allegiance::Union,
            "confederacy" => Allegiance::Confederacy,
            "border" => Allegiance::Border,
            "neutral" => Allegiance::Neutral,
            _ => return None,
        })
    }

    //the side its counties are held by until a battle says otherwise
    fn holder(self) -> Option<Side> {
        match self {
            Allegiance::Union | Allegiance::Border => Some(Side::Union),
            Allegiance::Confederacy => Some(Side::Confederacy),
            Allegiance::Neutral => None,
        }
    }
}

//how the counties are filled, switched by M; the patterns go over every look
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Look {
    Sides,
    Terrain,
}

impl Look {
    const ALL: [Look; 2] = [Look::Sides, Look::Terrain];
    const NAMES: [&'static str; 2] = ["Sides", "Terrain"];
}

//the theaters of war as a map of their own: the sphere cut along THEATERS_CSV's chains, which meet where they share an end, at the counties' minimum feature size. the rest of the world is area 0, then THEATERS' areas in order, each one cycle of its chains, those with it on their left run forward and those with it on their right backward
fn theaters_map(epsilon: f64) -> Map {
    let area = |id: &str| match id {
        "" => 0,
        id => 1 + THEATERS.iter().position(|t| t.0 == id).unwrap_or_else(|| panic!("a theater: {id}")),
    };
    let mut vertices: Vec<Vertex> = Vec::new();
    let mut edges: Vec<Edge> = Vec::new();
    let mut sides: Vec<[usize; 2]> = Vec::new(); //per edge, the areas on its left and right
    for r in rows(THEATERS_CSV, 3) {
        let chain: Vec<u32> = deg_points(r[2])
            .into_iter()
            .map(|pos| match vertices.iter().position(|v| v.pos == pos) {
                Some(v) => v as u32,
                None => {
                    vertices.push(Vertex {
                        pos,
                        tag: vertices.len() as u64,
                    });
                    vertices.len() as u32 - 1
                }
            })
            .collect();
        for w in chain.windows(2) {
            edges.push(Edge {
                v0: VertexId(w[0]),
                v1: VertexId(w[1]),
                tag: edges.len() as u64,
            });
            sides.push([area(r[0]), area(r[1])]);
        }
    }
    let areas = (0..=THEATERS.len())
        .map(|a| {
            let oriented = |(e, reversed): (usize, bool)| {
                let edge = &edges[e];
                let (from, to) = if reversed { (edge.v1, edge.v0) } else { (edge.v0, edge.v1) };
                ((EdgeId(e as u32), reversed), from, to)
            };
            let mine: Vec<_> = (0..edges.len())
                .flat_map(|e| [(e, false), (e, true)])
                .filter(|&(e, reversed)| sides[e][reversed as usize] == a)
                .map(oriented)
                .collect();
            let mut cycle = vec![mine[0]];
            while cycle.len() < mine.len() {
                let end = cycle[cycle.len() - 1].2;
                cycle.push(*mine.iter().find(|m| m.1 == end).expect("each area's chains close"));
            }
            assert_eq!(cycle[cycle.len() - 1].2, cycle[0].1, "area {a}'s chains make one cycle");
            Area {
                cycles: vec![cycle.into_iter().map(|(e, ..)| e).collect()],
                tag: a as u64,
                id: a.checked_sub(1).map(|t| THEATERS[t].0.to_owned()),
            }
        })
        .collect();
    MapBuilder {
        epsilon,
        vertices,
        edges,
        areas,
    }
    .build()
}

struct State {
    id: &'static str,
    name: &'static str,
    side: Allegiance,
    from: f64, //the day it took its side
    before: Allegiance,
    group: u32, //its border group: MapFile::group_number in the file's state layer
}

impl State {
    fn allegiance(&self, day: f64) -> Allegiance {
        if day >= self.from { self.side } else { self.before }
    }

    fn fill(&self, day: f64) -> Color {
        match self.allegiance(day) {
            Allegiance::Union if self.id.ends_with("territory") => TERRITORY,
            Allegiance::Union => UNION,
            Allegiance::Confederacy => CONFEDERACY,
            Allegiance::Border => BORDER_STATE,
            Allegiance::Neutral => NEUTRAL,
        }
    }
}

struct County {
    name: String,       //as a reader would write it: "Fairfax County"
    state: usize,       //its state now
    first_state: usize, //and in 1861
    west_virginia: bool,
    lake: bool,
    areas: Vec<AreaId>,
    largest: AreaId,
    center: Point,
    coastal: bool, //on the sea, which the blockade closes where its state seceded
    linked: bool,  //a river or railroad runs through it
    neighbors: Vec<u32>,
    holder: Option<Side>,
    contested_until: f64,
    raided_until: f64,
}

struct Battle {
    name: &'static str,
    start: f64,
    end: f64,
    result: Option<Side>, //None: inconclusive
    significance: usize,  //0 for A to 3 for D
    native: bool,         //against Native Americans, which takes no ground from either side
    commanders: [Vec<&'static str>; 2],
    casualties: Option<f64>,
    campaign: &'static str,
    pos: Point,
    county: Option<u32>,
    marker: Option<MarkerId>,
    label: Option<LabelId>,
}

struct Command {
    name: &'static str, //the army's name under this commander
    commander: &'static str,
    short: &'static str,
    from: f64,
    to: f64,
}

struct Army {
    side: Side,
    commands: Vec<Command>,
    waypoints: Vec<(f64, Point)>, //where its commanders fought, by day
    marker: Option<MarkerId>,
    label: Option<LabelId>,
    road: Option<PathId>,
    passed: usize, //waypoints its road has reached
    command: usize,
}

impl Army {
    fn command_on(&self, day: f64) -> Option<usize> {
        self.commands.iter().position(|c| (c.from..=c.to).contains(&day))
    }

    //where it is on a day: between the battles before and after it, by time
    fn pos_on(&self, day: f64) -> (Point, Option<Point>) {
        let w = &self.waypoints;
        let next = w.iter().position(|&(d, _)| d > day);
        match next {
            None => (w[w.len() - 1].1, None),
            Some(0) => (w[0].1, None),
            Some(i) => {
                let ((d0, a), (d1, b)) = (w[i - 1], w[i]);
                let t = ((day - d0) / (d1 - d0)).clamp(0.0, 1.0);
                (if a.distance(b) < 1e-9 { a } else { a.slerp(b, t) }, Some(b))
            }
        }
    }
}

struct City {
    name: &'static str,
    state: &'static str,
    population: Option<f64>,
    capital: bool,
    national: bool,
    pos: Point,
    marker: MarkerId,
    label: LabelId,
}

impl City {
    //how many people it counts as for naming by zoom: a capital or a city of the war left out of the census's largest hundred as a small one of them
    fn rank(&self) -> f64 {
        self.population.unwrap_or(if self.capital { 25_000.0 } else { 10_000.0 })
    }

    //its name beside its marker, 3 pixels clear of it as a capital's star grows with the zoom, the larger placed first, the national capitals before all and at every scale, the others finer than their rank earns them (CITY_NAMES_SCALE)
    fn label(&self, set: &Markers, font: FontId) -> Label {
        let [own, fallbacks @ ..] = LabelPlace::around(3.0);
        let rank = self.rank() / 1e3 + if self.national { 1e5 } else { 0.0 };
        let scales = if self.national {
            ScaleRange::ALL
        } else {
            ScaleRange::finer_than(CITY_NAMES_SCALE * (self.rank() / CITY_NAMES_PEOPLE).sqrt().min(1.0))
        };
        Label {
            offset: own.offset,
            align: own.align,
            fallbacks: Arc::from(fallbacks),
            priority: 100 + rank as i32,
            scales,
            attached: Some(MarkerRef::new(set, self.marker)),
            ..Label::new(self.pos, self.name, label_style(font, if self.national { 14.0 } else { 12.0 }, CITY_NAME))
        }
    }
}

//a river or railroad, for the tooltip
struct Line {
    name: &'static str,
    railroad: bool,
    path: PathId,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Event {
    Joins(usize), //a state takes its side
    WestVirginia,
    Begins(usize), //a battle
    Ends(usize),
    Unname(usize),
    Surrender(usize),
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Hovered {
    County(u32),
    Battle(usize),
    City(usize),
    Army(usize),
    Line(usize),
}

//the days since Fort Sumter of a date
fn days_from_civil(y: i64, m: i64, d: i64) -> i64 {
    let y = if m <= 2 { y - 1 } else { y };
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + d - 1;
    era * 146_097 + yoe * 365 + yoe / 4 - yoe / 100 + doy - 719_468
}

fn day_of(date: &str) -> f64 {
    let mut parts = date.split('-').map(|p| p.parse::<i64>().unwrap_or_else(|_| panic!("a date: {date}")));
    let (y, m, d) = (parts.next().unwrap(), parts.next().unwrap(), parts.next().unwrap());
    (days_from_civil(y, m, d) - days_from_civil(START.0, START.1, START.2)) as f64
}

//a day since Fort Sumter as a reader would write it: "April 12, 1861"
fn date_text(day: f64) -> String {
    let z = days_from_civil(START.0, START.1, START.2) + day.floor() as i64 + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + i64::from(m <= 2);
    format!("{} {d}, {y}", MONTHS[m as usize - 1])
}

fn deg_points(field: &str) -> Vec<Point> {
    let numbers: Vec<f64> = field.split(' ').map(|n| n.parse().expect("a coordinate")).collect();
    numbers
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&[lat, lon]| Point::from_lat_lon(lat.to_radians(), lon.to_radians()))
        .collect()
}

fn length(points: &[Point]) -> f64 {
    points.windows(2).map(|w| w[0].distance(w[1])).sum()
}

fn city_style(population: Option<f64>, [star, decal]: [IconId; 2], why: &str, national: bool) -> MarkerStyle {
    if national {
        MarkerStyle::icon(star, CAPITAL, 9.0)
    } else if why == "capital" {
        MarkerStyle::icon(decal, CITY, 0.0).with_size(MarkerSize::decal(CAPITAL_DECAL_RAD))
    } else {
        MarkerStyle::disk(CITY, (1.6 + 3.2 * (population.unwrap_or(0.0) / 800_000.0).sqrt()) as f32)
    }
}

//crossed swords in the winner's color, gold for a draw, larger for a more significant battle
fn battle_style(b: &Battle, icon: IconId) -> MarkerStyle {
    let color = match b.result {
        Some(side) => side.forces(),
        None => DRAWN,
    };
    MarkerStyle::icon(icon, mix(color, Color::WHITE, 0.2), [8.0, 7.0, 6.0, 5.0][b.significance])
}

fn army_style(icon: IconId, side: Side) -> MarkerStyle {
    MarkerStyle::icon(icon, Color::WHITE, ARMY_PX).with_secondary(side.forces())
}

fn label_style(font: FontId, px: f32, color: Color) -> LabelStyle {
    LabelStyle::new(font, px, color).with_halo(HALO, 2.0)
}

//the showcase's sets, each its index among the scene's marker or label sets
#[derive(Clone, Copy)]
struct Sets {
    lines: usize,   //markers: the rivers and railroads, as paths
    battles: usize, //markers
    cities: usize,  //markers
    armies: usize,  //markers: the armies and their roads so far, as paths
    names: usize,   //labels: the cities', rivers' and railroads' names
    live: usize,    //labels: those that come and go with the war: the date, the armies', the battles'
}

pub(super) struct CivilWar {
    pub(super) map: Arc<Map>,
    theaters: Arc<Map>,
    pub(super) theaters_mode: usize, //the theaters' mode (theaters_mode) by its index in the scene, which the app sets as it adds it
    theaters_shown: bool,            //switched by T
    theaters_opacity: f32,           //their fills', fading toward 1 while shown and toward 0 while hidden, when they leave the views
    theater: Option<usize>,          //the hovered county's theater, by THEATERS index, while the theaters show
    sets: Sets,
    font: FontId,
    army_icon: IconId,
    battle_icon: IconId,
    states: Vec<State>,
    counties: Vec<County>,
    county_of: Vec<Option<u32>>, //per area, its county; None for the sea, lakes and sounds no county covers
    battles: Vec<Battle>,
    armies: Vec<Army>,
    cities: Vec<City>,
    lines: Vec<Line>,
    line_of: HashMap<PathId, usize>,
    events: Vec<(f64, Event)>,
    next_event: usize,
    news: String, //the latest thing to happen
    day: f64,
    paused: bool,
    look: Look,
    coast: Vec<bool>, //per edge, whether it runs between a county and the sea, which draws it in COAST
    front: Vec<bool>, //per edge, whether it runs between the sides
    dirty: Vec<u32>,  //counties to paint again
    contested: Vec<u32>,
    raided: Vec<u32>,
    lit: Option<(usize, Hovered, Option<AreaId>)>, //what the overrides on that panel's view light: the hovered thing, and the county piece hovered
    pulsing: Vec<EdgeId>,                          //the lit county piece's borders with its neighbors, which swell and shrink
    hovered: Option<Hovered>,
    pinned: Option<(usize, Point)>, //the hovered marker's panel and position, which its tooltip is pinned beside (surface_to_screen) rather than following the cursor
    date: Option<LabelId>,
    dated: i64, //the day the date label was last written for
    pub(super) main: Viewport,
}

impl CivilWar {
    //the tables read against the map; the file's terrain handed to load_background (Bruhl::load_background, or nothing in the GPU-free tests), the mode styled (groups, borders, names), its marker sets (rivers and railroads, battles, cities, armies) pushed onto sets and its label sets (names, then the live ones) onto labels
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(
        load_background: impl FnOnce(&Background),
        mode: &mut MapMode,
        sets: &mut Vec<Markers>,
        labels: &mut Vec<Labels>,
        army_icon: IconId,
        capital: [IconId; 2], //the national capitals' star and the state capitals' decal one
        battle_icon: IconId,
        font: FontId,
    ) -> Self {
        let file = file();
        load_background(file.background(TERRAIN).expect("civil_war.bruhl has its terrain"));
        let map = file.map.clone();
        let layer = file.layer("state").expect("the map has its states");
        let states: Vec<State> = rows(STATES_CSV, 5)
            .map(|r| {
                let side = Allegiance::parse(r[2]).unwrap_or_else(|| panic!("a side: {}", r[2]));
                State {
                    id: r[0],
                    name: r[1],
                    side,
                    from: day_of(r[3]),
                    before: Allegiance::parse(r[4]).unwrap_or(side),
                    group: file.group_number("state", r[0]).unwrap_or(layer.groups.len() as u32 + 1), //West Virginia, in no group of the file's, after the file's
                }
            })
            .collect();
        let state_index = |id: &str| states.iter().position(|s| s.id == id).unwrap_or_else(|| panic!("no state {id}"));
        let west_virginia = state_index("west_virginia");

        //the counties, by the order of their rows; each area finds its county by its id
        let row_of: HashMap<&str, usize> = rows(COUNTIES_CSV, 5).enumerate().map(|(i, r)| (r[0], i)).collect();
        let mut counties: Vec<County> = rows(COUNTIES_CSV, 5)
            .map(|r| {
                let state = layer
                    .group_of(r[0])
                    .map(|g| state_index(&layer.groups[g].id))
                    .unwrap_or_else(|| panic!("{} in no state", r[0]));
                let suffix = match r[3] {
                    "county" => " County",
                    "parish" => " Parish",
                    "district" => " District",
                    _ => "",
                };
                County {
                    name: format!("{}{suffix}", r[1]),
                    state,
                    first_state: state,
                    west_virginia: r[4] == "west_virginia",
                    lake: r[3] == "lake",
                    areas: Vec::new(),
                    largest: AreaId(0),
                    center: Point::NORTH,
                    coastal: false,
                    linked: false,
                    neighbors: Vec::new(),
                    holder: None,
                    contested_until: 0.0,
                    raided_until: 0.0,
                }
            })
            .collect();
        let mut county_of = vec![None; map.area_count()];
        for (a, of) in county_of.iter_mut().enumerate() {
            let area = AreaId(a as u32);
            if let Some(&c) = map.area_id(area).and_then(|id| row_of.get(id)) {
                *of = Some(c as u32);
                counties[c].areas.push(area);
            }
        }
        let south_sea = SOUTH_SEA_LON_DEG.to_radians();
        for (c, county) in counties.iter_mut().enumerate() {
            assert!(!county.areas.is_empty(), "county {c} has no area");
            county.largest = *county
                .areas
                .iter()
                .max_by(|&&a, &&b| map.area_bounds(a).cap_radius.total_cmp(&map.area_bounds(b).cap_radius))
                .unwrap();
            county.center = map.area_bounds(county.largest).cap_center;
            let mut neighbors: Vec<u32> = county
                .areas
                .iter()
                .flat_map(|&a| map.neighbors(a))
                .filter_map(|n| county_of[n.index()])
                .filter(|&n| n != c as u32)
                .collect();
            neighbors.sort_unstable();
            neighbors.dedup();
            county.neighbors = neighbors;
        }
        //the coast: the edges between a county and the sea, the one area with no id round the map (and the sounds and bays no county covers), which is also where the map meets Canada and Mexico. a county on the South's sea is coastal, east of the Rio Grande's mouth
        let county_on = |a: Option<AreaId>| a.and_then(|a| county_of[a.index()]);
        let mut coast = vec![false; map.edges().len()];
        for (e, edge) in map.edges().iter().enumerate() {
            let sides = map.edge_sides(EdgeId(e as u32));
            let ((Some(c), None) | (None, Some(c))) = (county_on(sides.left), county_on(sides.right)) else {
                continue;
            };
            coast[e] = true;
            let mid = map.vertices()[edge.v0.index()].pos.slerp(map.vertices()[edge.v1.index()].pos, 0.5);
            if mid.lat_lon().1 > south_sea {
                counties[c as usize].coastal = true;
            }
        }

        //rivers and railroads: drawn as paths, each named once along its longest stretch, and marking the counties they run through
        let mut line_set = Markers::new();
        let mut names = Labels::new();
        let mut lines = Vec::new();
        let mut line_of = HashMap::new();
        let offset = map.epsilon() * 0.25;
        for (csv, railroad) in [(RIVERS_CSV, false), (RAILROADS_CSV, true)] {
            let mut longest: HashMap<&str, (Vec<Point>, usize)> = HashMap::new(); //each name's longest stretch and its line
            for r in rows(csv, 3) {
                let points = deg_points(r[2]);
                if points.len() < 2 {
                    continue;
                }
                for &p in &points {
                    if let Some(a) = map.area_at(p, offset)
                        && let Some(c) = county_of[a.index()]
                        && let Some(county) = counties.get_mut(c as usize)
                    {
                        county.linked = true;
                    }
                }
                let path = line_set.add_path(points.clone(), if railroad { RAILROAD } else { RIVER });
                line_set.set_path_z(path, LINES_Z);
                line_of.insert(path, lines.len());
                lines.push(Line { name: r[1], railroad, path });
                let kept = longest.entry(r[1]).or_default();
                if length(&points) > length(&kept.0) {
                    *kept = (points, lines.len() - 1);
                }
            }
            for (name, (points, line)) in longest {
                let run = length(&points);
                if railroad && run < RAILROAD_NAMED_DEG.to_radians() {
                    continue;
                }
                let (px, color, base) = if railroad { (10.0, RAILROAD_NAME, 20) } else { (11.0, RIVER_NAME, 60) };
                names.add(Label {
                    priority: base + (run.to_degrees() * 4.0) as i32,
                    tag: line as u64, //hovering the name hovers its line
                    ..Label::along(points, name, label_style(font, px, color))
                });
            }
        }
        //the Mason-Dixon line: Pennsylvania's border with Maryland, its edges joined into chains, named along the longest
        let (pennsylvania, maryland) = (state_index("pennsylvania"), state_index("maryland"));
        let mason_dixon: Vec<EdgeId> = (0..map.edges().len() as u32)
            .map(EdgeId)
            .filter(|&e| {
                let sides = map.edge_sides(e);
                let state = |a: Option<AreaId>| a.and_then(|a| county_of[a.index()]).map(|c| counties[c as usize].state);
                let pair = [state(sides.left), state(sides.right)];
                pair == [Some(pennsylvania), Some(maryland)] || pair == [Some(maryland), Some(pennsylvania)]
            })
            .collect();
        if let Some(line) = map.edge_chains(&mason_dixon).into_iter().max_by(|a, b| length(a).total_cmp(&length(b))) {
            names.add(Label {
                priority: 400,
                offset: [0.0, -9.0], //above the border, clear of its line
                pickable: false,     //it names no line the tooltip knows, so the county under it is hovered
                ..Label::along(line, "Mason–Dixon Line", label_style(font, 12.0, CITY_NAME))
            });
        }

        let place = |id: &str, kind: &str| {
            let p = file.places.iter().find(|p| p.id == id).unwrap_or_else(|| panic!("no place {id}"));
            assert_eq!(p.kind, kind, "{id}'s kind");
            p.pos()
        };
        //the cities, each named (see City::label)
        let mut city_set = Markers::new();
        let cities: Vec<City> = rows(CITIES_CSV, 5)
            .enumerate()
            .map(|(i, r)| {
                let population: Option<f64> = r[3].parse().ok();
                let national = NATIONAL_CAPITALS.contains(&r[0]);
                let style = city_style(population, capital, r[4], national);
                let pos = place(r[0], "city");
                if national {
                    //a glow round each capital, under its star: neither picked, so the pick falls through to the star or the county under it, nor in the labels' way
                    city_set.add(Marker {
                        pickable: false,
                        collision: Collision::Ignore,
                        ..Marker::new(pos, MarkerStyle::disk(CAPITAL_GLOW, 22.0))
                    });
                }
                let marker = city_set.add(Marker {
                    tag: i as u64,
                    z: if matches!(style.size, MarkerSize::Decal { .. }) {
                        CAPITAL_Z
                    } else {
                        MARKER_Z
                    },
                    scales: if population.is_none() && r[4] != "capital" {
                        ScaleRange::finer_than(TOWN_SCALE)
                    } else {
                        ScaleRange::ALL
                    },
                    ..Marker::new(pos, style)
                });
                let mut city = City {
                    name: r[1],
                    state: r[2],
                    population,
                    capital: national || r[4] == "capital",
                    national,
                    pos,
                    marker,
                    label: LabelId::default(),
                };
                city.label = names.add(city.label(&city_set, font));
                city
            })
            .collect();

        let battles: Vec<Battle> = rows(BATTLES_CSV, 13)
            .map(|r| {
                let pos = place(r[0], "battle");
                let county = map.area_at(pos, offset).and_then(|a| county_of[a.index()]).or_else(|| {
                    //a battle off the coast or on a river's far bank takes the nearest county's ground
                    (0..counties.len() as u32).filter(|&c| !counties[c as usize].lake).min_by(|&a, &b| {
                        pos.distance(counties[a as usize].center)
                            .total_cmp(&pos.distance(counties[b as usize].center))
                    })
                });
                let commanders = |field: &'static str| field.split(';').map(str::trim).filter(|s| !s.is_empty()).collect();
                Battle {
                    name: r[1],
                    start: day_of(r[2]),
                    end: day_of(r[3]),
                    result: match r[4] {
                        "union" => Some(Side::Union),
                        "confederate" => Some(Side::Confederacy),
                        _ => None,
                    },
                    significance: (r[5].as_bytes()[0] - b'A') as usize,
                    native: r[6] == "native",
                    campaign: r[7].split(" [").next().unwrap_or(r[7]),
                    commanders: [commanders(r[8]), commanders(r[9])],
                    casualties: r[12].parse().ok(),
                    pos,
                    county,
                    marker: None,
                    label: None,
                }
            })
            .collect();

        //the armies, each the commands under one id, moving between the battles their commanders fought while in command
        let mut armies: Vec<Army> = Vec::new();
        let mut army_ids: Vec<&str> = Vec::new();
        for r in rows(ARMIES_CSV, 7) {
            let side = if r[1] == "union" { Side::Union } else { Side::Confederacy };
            let command = Command {
                name: r[2],
                commander: r[3],
                short: r[4],
                from: day_of(r[5]),
                to: day_of(r[6]),
            };
            match army_ids.iter().position(|&id| id == r[0]) {
                Some(i) => armies[i].commands.push(command),
                None => {
                    army_ids.push(r[0]);
                    armies.push(Army {
                        side,
                        commands: vec![command],
                        waypoints: Vec::new(),
                        marker: None,
                        label: None,
                        road: None,
                        passed: 0,
                        command: usize::MAX,
                    });
                }
            }
        }
        for army in &mut armies {
            let k = usize::from(army.side == Side::Confederacy);
            for command in &army.commands {
                for b in battles.iter().filter(|b| !b.native && (command.from..=command.to).contains(&b.start)) {
                    if b.commanders[k].contains(&command.commander) {
                        army.waypoints.push((b.start, b.pos));
                        army.waypoints.push((b.end + 0.5, b.pos));
                    }
                }
            }
            army.waypoints.sort_by(|a, b| a.0.total_cmp(&b.0));
        }

        let mut events: Vec<(f64, Event)> = Vec::new();
        events.extend(
            states
                .iter()
                .enumerate()
                .filter(|(_, s)| s.from > 0.0)
                .map(|(i, s)| (s.from, Event::Joins(i))),
        );
        events.push((states[west_virginia].from, Event::WestVirginia));
        for (i, b) in battles.iter().enumerate() {
            events.push((b.start, Event::Begins(i)));
            events.push((b.end + 1.0, Event::Ends(i))); //at the end of its last day
            if b.significance <= 1 {
                events.push((b.end + 1.0 + BATTLE_NAME_DAYS, Event::Unname(i)));
            }
        }
        events.extend(SURRENDERS.iter().enumerate().map(|(i, s)| (day_of(s.0) + 1.0, Event::Surrender(i))));
        events.sort_by(|a, b| a.0.total_cmp(&b.0));

        //the borders by state and the coast; the names of the states painted, of the counties flat as they grow large enough
        let groups: Vec<u32> = county_of
            .iter()
            .map(|&c| c.map_or(0, |c| states[counties[c as usize].state].group))
            .collect();
        mode.set_area_groups(&groups);
        mode.set_border_style(BorderClass::BetweenGroups, Some(STATE_BORDER));
        mode.set_border_style(BorderClass::WithinGroup, Some(COUNTY_BORDER));
        mode.set_border_style(BorderClass::OneSided, None);
        mode.set_background_color(SEA);
        mode.set_pattern_period(PATTERN_PERIOD_PX);
        let state_style = AreaLabelStyle::new(font, STATE_INK, STATE_PX.0, STATE_PX.1)
            .with_halo(PAINT_SHADOW, 0.08)
            .curved()
            .warped()
            .hiding_above_max();
        for s in &states {
            mode.set_group_label(s.group, Some(AreaLabel::new(s.name.to_uppercase(), state_style)));
        }
        let county_style = AreaLabelStyle::new(font, CITY_NAME, COUNTY_PX.0, COUNTY_PX.1).with_halo(HALO, 0.15);
        for (c, row) in counties.iter().zip(rows(COUNTIES_CSV, 5)).filter(|(c, _)| !c.lake) {
            mode.set_area_label(c.largest, Some(AreaLabel::new(row[1], county_style))); //its bare name, which fits its county at a wider zoom than with County after it
        }

        let named = Sets {
            lines: push(sets, line_set),
            battles: push(sets, Markers::new()),
            cities: push(sets, city_set),
            armies: push(sets, Markers::new()),
            names: push(labels, names),
            live: push(labels, Labels::new()),
        };
        let mut main = Viewport {
            min_span: bruhl::deepest_span(map.epsilon()),
            ..Viewport::default()
        };
        main.set_anchor(ANCHOR.0, ANCHOR.1, ANCHOR.2);
        let mut war = Self {
            theaters: Arc::new(theaters_map(map.epsilon())),
            map,
            theaters_mode: 0,
            theaters_shown: false,
            theaters_opacity: 0.0,
            theater: None,
            sets: named,
            font,
            army_icon,
            battle_icon,
            states,
            counties,
            county_of,
            battles,
            armies,
            cities,
            lines,
            line_of,
            events,
            next_event: 0,
            news: String::new(),
            day: 0.0,
            paused: false,
            look: Look::Sides,
            coast,
            front: Vec::new(),
            dirty: Vec::new(),
            contested: Vec::new(),
            raided: Vec::new(),
            lit: None,
            pulsing: Vec::new(),
            hovered: None,
            pinned: None,
            date: None,
            dated: -1,
            main,
        };
        war.restart(mode, sets, labels);
        war
    }

    //back to Fort Sumter: every county held by its state's side, Virginia whole, no battle fought, every army waiting
    fn restart(&mut self, mode: &mut MapMode, sets: &mut [Markers], labels: &mut [Labels]) {
        self.day = 0.0;
        self.next_event = 0;
        self.news = "Confederate guns open on Fort Sumter".to_owned();
        for county in &mut self.counties {
            if county.state != county.first_state {
                county.state = county.first_state;
                let group = self.states[county.state].group;
                for &a in &county.areas {
                    mode.set_area_group(a, group);
                }
            }
            county.holder = if county.lake {
                None
            } else {
                self.states[county.state].allegiance(0.0).holder()
            };
            county.contested_until = 0.0;
            county.raided_until = 0.0;
        }
        self.contested.clear();
        self.raided.clear();
        let [battle_set, army_set] = sets.get_disjoint_mut([self.sets.battles, self.sets.armies]).expect("distinct sets");
        battle_set.clear();
        army_set.clear();
        let live = &mut labels[self.sets.live];
        live.clear();
        for b in &mut self.battles {
            b.marker = None;
            b.label = None;
        }
        for army in &mut self.armies {
            army.marker = None;
            army.label = None;
            army.road = None;
            army.passed = 0;
            army.command = usize::MAX;
        }
        let (lat, lon) = DATE_AT_DEG;
        self.date = Some(live.add(Label {
            collision: Collision::Ignore,
            priority: i32::MAX,
            pickable: false,
            ..Label::new(
                Point::from_lat_lon(lat.to_radians(), lon.to_radians()),
                date_text(0.0),
                LabelStyle::warped(self.font, DATE_EM_RAD, DATE_INK).with_halo(PAINT_SHADOW, 1.5),
            )
        }));
        self.dated = 0;
        self.front = vec![false; self.map.edges().len()];
        let styles: Vec<Option<LineStyle>> = self.coast.iter().map(|&c| c.then_some(COAST)).collect();
        mode.set_edge_styles(&styles);
        self.dirty = (0..self.counties.len() as u32).collect();
        self.restyle(mode);
    }

    //the look's background and every county's fill, after a switch
    fn restyle(&mut self, mode: &mut MapMode) {
        mode.set_background((self.look == Look::Terrain).then_some(TERRAIN));
        self.dirty = (0..self.counties.len() as u32).collect();
    }

    //a county's fill under the current look, and its pattern
    fn look_of(&self, county: &County) -> (Color, Option<AreaPattern>) {
        let state = &self.states[county.state];
        if county.lake {
            return (if self.look == Look::Terrain { Color::TRANSPARENT } else { LAKE }, None);
        }
        let color = match self.look {
            Look::Sides => state.fill(self.day),
            Look::Terrain => state.fill(self.day).with_alpha(TERRAIN_ALPHA),
        };
        let allegiance = state.allegiance(self.day);
        let pattern = if county.contested_until > self.day {
            Some(AreaPattern::new(Pattern::Crosshatch, CONTESTED_INK))
        } else if let Some(holder) = county.holder
            && Some(holder) != allegiance.holder()
        {
            Some(AreaPattern::new(Pattern::Stripes, holder.ink()))
        } else if allegiance == Allegiance::Neutral {
            Some(AreaPattern::new(Pattern::Dots, NEUTRAL_INK))
        } else if self.blockaded(county) {
            Some(AreaPattern::new(Pattern::BackStripes, BLOCKADE_INK))
        } else {
            None
        };
        (color, pattern)
    }

    //whether the Union's blockade closes the county's coast: a seceded state's, from Lincoln's proclamation on
    fn blockaded(&self, county: &County) -> bool {
        county.coastal && self.states[county.state].allegiance(self.day) == Allegiance::Confederacy && self.day >= day_of(BLOCKADE)
    }

    //an edge's own style, over its border class's: the front's, or the coast's
    fn edge_style(&self, e: EdgeId) -> Option<LineStyle> {
        if self.front[e.index()] {
            Some(FRONT)
        } else {
            self.coast[e.index()].then_some(COAST)
        }
    }

    //paint the counties whose look changed, and find the front again round them: the borders between counties the two sides hold
    fn flush(&mut self, mode: &mut MapMode) {
        let dirty = std::mem::take(&mut self.dirty);
        for &c in &dirty {
            let county = &self.counties[c as usize];
            let (color, pattern) = self.look_of(county);
            for &a in &county.areas {
                mode.set_area_color(a, color);
                mode.set_area_pattern(a, pattern);
            }
        }
        let holder = |c: Option<u32>| c.and_then(|c| self.counties[c as usize].holder);
        for &c in &dirty {
            for &a in &self.counties[c as usize].areas {
                for &n in self.map.neighbors(a) {
                    let (x, y) = (holder(Some(c)), holder(self.county_of[n.index()]));
                    let front = x.is_some() && y.is_some() && x != y;
                    for &e in self.map.border_edges(a, n) {
                        if self.front[e.index()] != front {
                            self.front[e.index()] = front;
                            mode.set_edge_style(e, self.edge_style(e));
                        }
                    }
                }
            }
        }
    }

    fn set_holder(&mut self, c: u32, holder: Option<Side>) {
        let county = &mut self.counties[c as usize];
        county.raided_until = 0.0;
        if county.holder != holder || county.contested_until > self.day {
            county.holder = holder;
            county.contested_until = 0.0;
            self.dirty.push(c);
        }
    }

    //a battle's ground: the counties from its own outward, within its reach of it (farther along a river or railroad); won, they go to the winner, drawn, they are contested a while
    fn take_ground(&mut self, b: usize) {
        let battle = &self.battles[b];
        let Some(start) = battle.county else {
            return;
        };
        if battle.native {
            return;
        }
        let (pos, result) = (battle.pos, battle.result);
        let reach = REACH_DEG[battle.significance].to_radians() * if result.is_some() { 1.0 } else { DRAWN_REACH };
        let mut seen = vec![false; self.counties.len()];
        let mut queue = VecDeque::from([start]);
        seen[start as usize] = true;
        while let Some(c) = queue.pop_front() {
            let county = &self.counties[c as usize];
            let within = reach * if county.linked { LINKED_REACH } else { 1.0 };
            if county.lake || (c != start && pos.distance(county.center) > within) {
                continue;
            }
            for &n in &county.neighbors {
                if !std::mem::replace(&mut seen[n as usize], true) {
                    queue.push_back(n);
                }
            }
            match result {
                Some(side) => {
                    self.set_holder(c, Some(side));
                    let county = &mut self.counties[c as usize];
                    if side == Side::Confederacy && self.states[county.state].allegiance(self.day).holder() == Some(Side::Union) {
                        county.raided_until = self.day + RAID_DAYS;
                        self.raided.push(c);
                    }
                }
                None => {
                    self.counties[c as usize].contested_until = self.day + CONTESTED_DAYS;
                    self.contested.push(c);
                    self.dirty.push(c);
                }
            }
        }
    }

    fn state_counties(&self, state: usize) -> Vec<u32> {
        (0..self.counties.len() as u32)
            .filter(|&c| self.counties[c as usize].state == state)
            .collect()
    }

    fn happen(&mut self, event: Event, mode: &mut MapMode, sets: &mut [Markers], labels: &mut [Labels]) {
        let battle_set = &mut sets[self.sets.battles];
        match event {
            Event::Joins(s) => {
                //its counties go with it, but for those a battle took
                let before = self.states[s].before.holder();
                let after = self.states[s].side.holder();
                for c in self.state_counties(s) {
                    if self.counties[c as usize].holder == before && !self.counties[c as usize].lake {
                        self.set_holder(c, after);
                    }
                    self.dirty.push(c);
                }
                let state = &self.states[s];
                self.news = match state.side {
                    Allegiance::Confederacy => format!("{} secedes", state.name),
                    Allegiance::Border => format!("{} ends its neutrality", state.name),
                    _ => format!("{} joins the Union", state.name),
                };
            }
            Event::WestVirginia => {
                let wv = self.states.iter().position(|s| s.id == "west_virginia").expect("West Virginia's row");
                let group = self.states[wv].group;
                for c in 0..self.counties.len() {
                    let county = &mut self.counties[c];
                    if county.west_virginia {
                        county.state = wv;
                        for &a in &county.areas {
                            mode.set_area_group(a, group); //its borders with Virginia become state borders, and Virginia's name moves
                        }
                        self.dirty.push(c as u32);
                    }
                }
            }
            Event::Begins(b) => {
                let battle = &mut self.battles[b];
                let marker = battle_set.add(Marker {
                    tag: b as u64,
                    collision: Collision::Ignore, //kept to the end, so many that they would crowd the names out
                    ..Marker::new(battle.pos, battle_style(battle, self.battle_icon))
                });
                battle.marker = Some(marker);
                if battle.significance <= 1 {
                    battle.label = Some(labels[self.sets.live].add(Label {
                        offset: [0.0, -3.0],
                        align: [0.0, -1.0],
                        priority: 100_000 - battle.significance as i32,
                        attached: Some(MarkerRef::new(battle_set, marker)),
                        ..Label::new(battle.pos, battle.name, label_style(self.font, 14.0, Color::rgb(1.0, 0.9, 0.7)))
                    }));
                }
                self.news = format!("Battle of {}", battle.name);
            }
            Event::Ends(b) => self.take_ground(b),
            Event::Unname(b) => {
                if let Some(label) = self.battles[b].label.take() {
                    labels[self.sets.live].remove(label);
                }
            }
            Event::Surrender(i) => {
                let (_, news, states) = SURRENDERS[i];
                let last = i + 1 == SURRENDERS.len();
                for c in 0..self.counties.len() as u32 {
                    let county = &self.counties[c as usize];
                    if !county.lake && (last || states.contains(&self.states[county.state].id)) {
                        self.set_holder(c, Some(Side::Union)); //the last hands the Union whatever is still held against it
                    }
                }
                self.news = news.to_owned();
            }
        }
    }

    fn ended(&self) -> bool {
        self.day >= day_of(END) + 1.0
    }

    //each army in command on the day at its place between its battles, turned toward the next, named by its commander (the name, attached, follows it), its road drawn to the last battle it reached
    fn march(&mut self, sets: &mut [Markers], labels: &mut [Labels]) {
        let army_set = &mut sets[self.sets.armies];
        let live = &mut labels[self.sets.live];
        for (i, army) in self.armies.iter_mut().enumerate() {
            let command = army.command_on(self.day).filter(|_| !army.waypoints.is_empty());
            let Some(k) = command else {
                if let Some(marker) = army.marker.take() {
                    army_set.remove(marker);
                }
                if let Some(label) = army.label.take() {
                    live.remove(label);
                }
                continue;
            };
            let (pos, next) = army.pos_on(self.day);
            let marker = *army.marker.get_or_insert_with(|| {
                army_set.add(Marker {
                    tag: i as u64,
                    ..Marker::new(pos, army_style(self.army_icon, army.side))
                })
            });
            army_set.set_pos(marker, pos);
            if let Some(next) = next
                && next.distance(pos) > 1e-9
            {
                army_set.set_rotation(marker, Rotation::Bearing(pos.bearing_to(next)));
            }
            if army.command != k {
                army.command = k;
                let text = army.commands[k].short;
                match army.label {
                    Some(label) => live.set_text(label, text),
                    None => {
                        let color = mix(army.side.forces(), Color::WHITE, 0.6).with_alpha(1.0);
                        army.label = Some(live.add(Label {
                            offset: [2.0, 0.0],
                            align: [-1.0, 0.0],
                            priority: 200_000,
                            attached: Some(MarkerRef::new(army_set, marker)),
                            ..Label::new(pos, text, label_style(self.font, 13.0, color))
                        }));
                    }
                }
            }
            let passed = army.waypoints.iter().take_while(|&&(d, _)| d <= self.day).count();
            if passed != army.passed {
                army.passed = passed;
                let road: Vec<Point> = army.waypoints[..passed].iter().map(|&(_, p)| p).collect();
                if road.len() >= 2 {
                    let style = LineStyle::dashed(army.side.forces().with_alpha(0.55), 2.0, ROAD_DASH);
                    match army.road {
                        Some(path) => army_set.set_path_points(path, road),
                        None => {
                            let path = army_set.add_path(road, style);
                            army_set.set_path_z(path, LINES_Z);
                            army.road = Some(path);
                        }
                    }
                }
            }
        }
    }

    //name the two nations over their states, each a bloc label over the groups of the states on its side that day, shown at NATIONS_SCALE or coarser
    fn update_names(&mut self, mode: &mut MapMode) {
        let style = AreaLabelStyle::new(self.font, NATION_INK, 0.0, 0.0)
            .with_halo(PAINT_SHADOW, 0.08)
            .curved()
            .warped()
            .with_priority(1)
            .with_scales(ScaleRange::coarser_than(NATIONS_SCALE));
        for (bloc, side, name) in [(0, Side::Union, "UNITED STATES"), (1, Side::Confederacy, "CONFEDERATE STATES")] {
            let groups: Vec<u32> = self
                .states
                .iter()
                .filter(|s| s.allegiance(self.day).holder() == Some(side))
                .map(|s| s.group)
                .collect();
            mode.set_bloc_label(bloc, &groups, Some(AreaLabel::new(name, style))); //a no-op while neither changes
        }
    }

    //the theaters' styling: each a faint tint of its ink under its dots, dashed borders, and its name painted across it while zoomed out to a few states
    pub(super) fn theaters_mode(&self) -> MapMode {
        let mut mode = MapMode::new(self.theaters.clone());
        for (t, &(_, name, ink)) in THEATERS.iter().enumerate() {
            let id = AreaId(t as u32 + 1);
            mode.set_area_color(id, ink.with_alpha(THEATER_TINT));
            mode.set_area_pattern(id, Some(AreaPattern::new(Pattern::Dots, ink.with_alpha(THEATER_DOTS))));
            let style = AreaLabelStyle::new(self.font, ink.with_alpha(0.75), THEATER_NAME_PX.0, THEATER_NAME_PX.1)
                .with_halo(PAINT_SHADOW, 0.08)
                .curved()
                .warped()
                .hiding_above_max()
                .with_priority(1);
            mode.set_area_label(id, Some(AreaLabel::new(name.to_uppercase(), style)));
        }
        for class in BorderClass::ALL {
            mode.set_border_style(class, Some(THEATER_BORDER));
        }
        mode.set_pattern_period(THEATER_PERIOD_PX);
        mode
    }

    //the theaters' layer over the counties, while it shows or fades
    fn theater_layers(&self) -> Vec<LayerFrame> {
        (self.theaters_opacity > 0.0)
            .then_some(LayerFrame {
                mode: self.theaters_mode,
                opacity: self.theaters_opacity,
            })
            .into_iter()
            .collect()
    }

    //each panel's camera: the main view's own and the overview's whole country
    fn viewports(&self) -> [Viewport; 2] {
        let mut overview = Viewport::flat(Camera2D::default(), Projection::Equirectangular);
        overview.set_anchor(OVERVIEW.0, OVERVIEW.1, OVERVIEW.2);
        [self.main, overview]
    }

    fn switches(&self, painter: &egui::Painter, main: egui::Rect) -> [Switch; 3] {
        let view = Switch::new(
            painter,
            &["Globe", "Mercator"],
            usize::from(self.main.view != View::Globe),
            egui::pos2(main.center().x, main.min.y + 7.0),
            egui::Align2::CENTER_TOP,
        );
        let look = Switch::new(
            painter,
            &Look::NAMES,
            Look::ALL.iter().position(|&l| l == self.look).unwrap_or(0),
            view.rect.right_top() + egui::vec2(8.0, 0.0),
            egui::Align2::LEFT_TOP,
        );
        let theaters = Switch::new(
            painter,
            &["No theaters", "Theaters"],
            usize::from(self.theaters_shown),
            view.rect.left_top() - egui::vec2(8.0, 0.0),
            egui::Align2::RIGHT_TOP,
        );
        [view, look, theaters]
    }

    //light what is hovered on the view of the panel it is hovered in, and no other: a county piece and its neighbors filled and the borders it shares picked out, or a line's paths raised over the others (see lit_paths). they are that view's overrides over the mode and the sets, so the war goes on writing the counties' fills and the front under them, and dropping them puts nothing back
    fn light(&mut self, hovered: Option<(usize, Hovered, Option<AreaId>)>, views: &mut [MapView], sets: &[Markers]) {
        if hovered == self.lit {
            return;
        }
        if let Some((panel, ..)) = self.lit {
            views[panel].clear_overrides();
        }
        self.lit = hovered;
        self.pulsing.clear();
        let Some((panel, _, area)) = hovered else {
            return;
        };
        let view = &mut views[panel];
        if let Some(a) = area {
            let (areas, edges) = county_highlight(&self.map, a);
            for (x, color) in areas {
                if self.county_of[x.index()].is_some() {
                    view.set_area_override(0, x, Some(color)); //on the counties' layer; the sea isn't a county, so isn't lit as a neighbor
                }
            }
            self.pulsing = edges;
        }
        for (set, path, style) in self.lit_paths(sets) {
            view.set_path_override(sets[set].id(), path, Some(style), Some(MARKER_Z));
        }
    }

    //the hovered line's paths in their lit style, as (marker set, path, style): every stretch of a river or railroad of its name, or an army's road, widened in HOVER_BORDER's color
    fn lit_paths(&self, sets: &[Markers]) -> Vec<(usize, PathId, LineStyle)> {
        let (lines, roads) = (self.sets.lines, self.sets.armies);
        let paths: Vec<(usize, PathId)> = match self.hovered {
            Some(Hovered::Line(l)) => {
                let line = &self.lines[l];
                let same = |x: &&Line| x.name == line.name && x.railroad == line.railroad;
                self.lines.iter().filter(same).map(|x| (lines, x.path)).collect()
            }
            Some(Hovered::Army(a)) => self.armies[a].road.map(|road| (roads, road)).into_iter().collect(),
            _ => Vec::new(),
        };
        let lit = |(set, path): (usize, PathId)| {
            let style = sets[set].path_style(path)?;
            let lit = LineStyle {
                color: HOVER_BORDER.color,
                width_px: style.width_px + LIT_WIDEN_PX,
                ..style
            };
            Some((set, path, lit))
        };
        paths.into_iter().filter_map(lit).collect()
    }

    //each panel's overlays this frame: the battles being fought flash, and the main view's frame on the overview
    fn overlays(&self, main: egui::Rect, panels: &mut [Panel]) {
        for b in &self.battles {
            if self.day < b.start || self.day > b.end + 1.0 + FLASH_DAYS {
                continue;
            }
            let age = (((self.day - b.start) % 3.0) / 3.0) as f32; //a pulse every three days while it lasts
            let fading = (1.0 - ((self.day - b.end - 1.0).max(0.0) / FLASH_DAYS) as f32).clamp(0.0, 1.0);
            let size = [22.0, 16.0, 11.0, 8.0][b.significance];
            for (panel, scale) in [(0, 1.0), (1, 0.45)] {
                panels[panel].frame.points.push(OverlayPoint {
                    pos: b.pos,
                    color: Color::rgba(1.0, 0.85, 0.5, 0.85 * (1.0 - age) * fading),
                    radius_px: (2.0 + size * age) * scale,
                });
            }
        }
        panels[1].frame.lines.push(OverlayLine {
            points: self.main.outline(bruhl_egui::rect(main)),
            style: LineStyle::solid(Color::WHITE.with_alpha(0.85), 1.5),
        });
    }

    fn tooltip(&self) -> Option<String> {
        Some(match self.hovered? {
            Hovered::County(c) => {
                let county = &self.counties[c as usize];
                let state = &self.states[county.state];
                let mut text = format!("{}, {}", county.name, state.name);
                if !county.lake {
                    text += &match county.holder {
                        Some(side) if Some(side) != state.allegiance(self.day).holder() => format!("\nOccupied by {}", side.name()),
                        Some(side) => format!("\nHeld by {}", side.name()),
                        None => "\nNeutral".to_owned(),
                    };
                    if county.contested_until > self.day {
                        text += ", contested";
                    }
                    if self.blockaded(county) {
                        text += "\nCoast under the Union's blockade";
                    }
                    if county.linked {
                        text += "\nOn a river or railroad";
                    }
                }
                if let Some(t) = self.theater {
                    text += &format!("\nIn the {}", THEATERS[t].1);
                }
                text
            }
            Hovered::Battle(b) => {
                let b = &self.battles[b];
                let when = if b.end > b.start {
                    format!("{} to {}", date_text(b.start), date_text(b.end))
                } else {
                    date_text(b.start)
                };
                let result = match (b.result, b.native) {
                    (Some(Side::Union), _) => "Union victory",
                    (Some(Side::Confederacy), false) => "Confederate victory",
                    (Some(Side::Confederacy), true) => "Native victory",
                    (None, _) => "Inconclusive",
                };
                let enemy = if b.native { "Native" } else { "Confederate" };
                let mut text = format!(
                    "Battle of {}, {when}\n{}\n{result}, significance {}\nUnion: {}\n{enemy}: {}",
                    b.name,
                    b.campaign,
                    (b'A' + b.significance as u8) as char,
                    b.commanders[0].join(", "),
                    b.commanders[1].join(", ")
                );
                if let Some(casualties) = b.casualties {
                    text += &format!("\nCasualties {}", grouped(casualties));
                }
                text
            }
            Hovered::City(c) => {
                let c = &self.cities[c];
                let mut text = format!("{}, {}", c.name, c.state);
                if let Some(p) = c.population {
                    text += &format!("\nPopulation {} (1860)", grouped(p));
                }
                if c.capital {
                    text += "\nCapital";
                }
                text
            }
            Hovered::Army(a) => {
                let army = &self.armies[a];
                let command = &army.commands[army.command.min(army.commands.len() - 1)];
                format!("{}\n{}", command.name, command.commander)
            }
            Hovered::Line(l) => {
                let line = &self.lines[l];
                format!(
                    "{}\n{}",
                    line.name,
                    if line.railroad { "Railroad, running by 1861" } else { "Steamboat river" }
                )
            }
        })
    }

    fn readout(&self) -> String {
        let (mut union, mut confederacy, mut contested) = (0, 0, 0);
        for c in self.counties.iter().filter(|c| !c.lake) {
            match c.holder {
                Some(Side::Union) => union += 1,
                Some(Side::Confederacy) => confederacy += 1,
                None => {}
            }
            contested += usize::from(c.contested_until > self.day);
        }
        let fought = self.battles.iter().filter(|b| b.start <= self.day).count();
        format!(
            "{}   {}\nBattles {fought}/{}   Counties held by the Union {union}, by the Confederacy {confederacy}, contested {contested}\nSpace: pause   V: globe/Mercator   M: sides/terrain   T: theaters of war   Drag, scroll or click the overview to look around",
            date_text(self.day),
            self.news,
            self.battles.len()
        )
    }
}

//the panel at p: the overview, then the main view under it
fn panel_at(panels: &[egui::Rect], p: egui::Pos2) -> Option<usize> {
    if panels[1].contains(p) {
        Some(1)
    } else {
        panels[0].contains(p).then_some(0)
    }
}

impl Showcase for CivilWar {
    fn name(&self) -> &'static str {
        "Civil War"
    }

    fn main_view(&mut self) -> &mut Viewport {
        &mut self.main
    }

    //advance the war by dt seconds unless paused: what happened by the new day, the armies on the march, the date written, then the counties painted and the nations named. it pauses at its end, and unpaused there starts again
    fn step(&mut self, dt: f64, mode: &mut MapMode, sets: &mut [Markers], labels: &mut [Labels]) {
        if !self.paused {
            if self.ended() {
                self.restart(mode, sets, labels);
            }
            self.day = (self.day + dt.min(MAX_STEP) * DAYS_PER_SECOND).min(day_of(END) + 1.0);
            while let Some(&(at, event)) = self.events.get(self.next_event)
                && at <= self.day
            {
                self.next_event += 1;
                self.happen(event, mode, sets, labels);
            }
            let day = self.day;
            let (contested, counties, dirty) = (&mut self.contested, &self.counties, &mut self.dirty);
            contested.retain(|&c| {
                let over = counties[c as usize].contested_until <= day;
                if over {
                    dirty.push(c);
                }
                !over
            });
            //a raid's ground goes back to the Union, unless a later battle has taken it since
            for c in std::mem::take(&mut self.raided) {
                let county = &self.counties[c as usize];
                if county.raided_until > day {
                    self.raided.push(c);
                } else if county.holder == Some(Side::Confederacy) && county.raided_until > 0.0 {
                    self.counties[c as usize].raided_until = 0.0;
                    self.set_holder(c, Some(Side::Union));
                }
            }
            self.march(sets, labels);
            let today = self.day.floor() as i64;
            if today != self.dated
                && let Some(date) = self.date
            {
                labels[self.sets.live].set_text(date, &date_text(self.day)); //rewritten in place, its glyphs all cached
                self.dated = today;
            }
            self.paused = self.ended();
        }
        let fade = (dt / THEATER_FADE_SECONDS) as f32;
        self.theaters_opacity = if self.theaters_shown {
            (self.theaters_opacity + fade).min(1.0)
        } else {
            (self.theaters_opacity - fade).max(0.0)
        };
        if !self.dirty.is_empty() {
            self.dirty.sort_unstable();
            self.dirty.dedup();
            self.flush(mode);
        }
        self.update_names(mode);
    }

    //the main view over the whole rect and the overview in its bottom right corner
    fn layout(&self, rect: egui::Rect) -> Vec<egui::Rect> {
        let margin = 8.0;
        let width = (rect.width() * 0.26).clamp(180.0, 520.0).min((rect.height() * 0.4) * OVERVIEW_ASPECT);
        let overview = egui::Rect::from_min_size(
            rect.max - egui::vec2(width + margin, width / OVERVIEW_ASPECT + margin),
            egui::vec2(width, width / OVERVIEW_ASPECT),
        );
        vec![rect, overview]
    }

    fn panel_at(&self, panels: &[egui::Rect], p: egui::Pos2) -> Option<usize> {
        panel_at(panels, p)
    }

    //every name, marker set and label set on the main view; no names on the overview, and only the battles and armies; on both the theaters over the counties and their borders while they show
    fn panels(&self, rects: &[egui::Rect]) -> Vec<Panel> {
        let Sets {
            lines,
            battles,
            cities,
            armies,
            names,
            live,
        } = self.sets;
        let [main_view, overview] = self.viewports();
        let fill = Some(BACKGROUND);
        let mut panels = vec![
            Panel::new(main_view, NamesShown::ALL, fill, vec![lines, battles, cities, armies], vec![names, live]),
            Panel::new(overview, NamesShown::NONE, fill, vec![battles, armies], Vec::new()),
        ];
        for panel in &mut panels {
            panel.frame.layers = self.theater_layers();
            panel.frame.edges_per_layer = true; //the counties' borders under the theaters' fills
        }
        self.overlays(rects[0], &mut panels);
        panels
    }

    //space pauses, V or its switch toggles the main view between globe and Mercator, M or its switch steps the look, T or its switch shows or hides the theaters; a drag or scroll in the main view moves or zooms it, and a click or drag on the overview centers the main view there
    fn input(&mut self, ui: &egui::Ui, response: &egui::Response, panels: &[egui::Rect], mode: &mut MapMode) {
        let (main, overview) = (panels[0], panels[1]);
        let (space, v, m, t) = ui.input(|i| {
            let key = |k| i.key_pressed(k);
            (key(egui::Key::Space), key(egui::Key::V), key(egui::Key::M), key(egui::Key::T))
        });
        if space {
            self.paused = !self.paused;
        }
        let [view, look, theaters] = self.switches(ui.painter(), main);
        if v || view.clicked(response) {
            let next = match self.main.view {
                View::Globe => View::Flat(Projection::Mercator),
                View::Flat(_) => View::Globe,
            };
            self.main.set_view(next);
        }
        if m || look.clicked(response) {
            let at = Look::ALL.iter().position(|&l| l == self.look).unwrap_or(0);
            self.look = Look::ALL[(at + 1) % Look::ALL.len()];
            self.restyle(mode);
        }
        if t || theaters.clicked(response) {
            self.theaters_shown = !self.theaters_shown;
        }
        let [_, overview_view] = self.viewports();
        navigate(ui, response, &mut self.main, main, (&overview_view, overview), |p| {
            panel_at(panels, p) == Some(0)
        });
    }

    //what the cursor rests on in the panel it is over, picked through that panel's view: a marker or its name, a river or railroad or its name, or a county (in the counties' layer, under the theaters if they show, whose theater it notes), and what it lights on that view alone (see light), a county piece's borders swelling and shrinking each second
    fn hover(
        &mut self,
        under_cursor: Option<(usize, ScreenPos, Rect)>,
        views: &mut [MapView],
        sets: &mut [Markers],
        labels: &[Labels],
        seconds: f64,
    ) {
        let mut pinned = None;
        let mut theater = None;
        let picked = under_cursor.and_then(|(panel, cursor, rect)| {
            let options = PickOptions {
                edges: false,
                ..PickOptions::default()
            };
            let s = self.sets;
            let ours = [s.lines, s.battles, s.cities, s.armies].map(|i| &sets[i]);
            let hit = views[panel].pick(cursor, rect, ours, options)?;
            let target = match hit.target {
                HitTarget::Label { attached: Some(m), .. } => HitTarget::Marker { set: m.set, id: m.id }, //a name attached to a marker hovers the marker
                target => target,
            };
            let (hovered, area) = match target {
                HitTarget::Marker { set, id } => {
                    let named = [s.battles, s.cities, s.armies].into_iter().find(|&i| sets[i].id() == set)?;
                    let marker = sets[named].get(id)?;
                    let tag = marker.tag as usize;
                    let hovered = if named == s.battles {
                        Hovered::Battle(tag)
                    } else if named == s.cities {
                        Hovered::City(tag)
                    } else {
                        Hovered::Army(tag)
                    };
                    pinned = Some((panel, marker.pos));
                    (hovered, None)
                }
                HitTarget::Path { set, id } if set == sets[s.lines].id() => (Hovered::Line(*self.line_of.get(&id)?), None),
                HitTarget::Path { set, id } if set == sets[s.armies].id() => {
                    (Hovered::Army(self.armies.iter().position(|a| a.road == Some(id))?), None) //its road so far
                }
                HitTarget::Path { .. } => return None,
                HitTarget::Area { .. } => {
                    let under = views[panel].areas_at(hit.point?); //the county, and the theater over it while they show
                    theater = under.get(1).copied().flatten().and_then(|t| t.index().checked_sub(1));
                    let a = under[0]?;
                    (Hovered::County(self.county_of.get(a.index()).copied().flatten()?), Some(a))
                }
                HitTarget::Label { set, id, .. } if set == labels[s.names].id() => (Hovered::Line(labels[s.names].get(id)?.tag as usize), None), //the rivers' and railroads' names, tagged with their lines
                HitTarget::Label { .. } => return None,
                HitTarget::Edge { .. } => return None,
            };
            Some((panel, hovered, area))
        });
        self.hovered = picked.map(|(_, h, _)| h);
        self.pinned = pinned;
        self.theater = theater;
        self.light(picked, views, sets);
        if let Some((panel, ..)) = self.lit {
            let style = LineStyle {
                width_px: HOVER_BORDER.width_px + HOVER_PULSE * (seconds * std::f64::consts::TAU).sin() as f32,
                ..HOVER_BORDER
            };
            for &e in &self.pulsing {
                views[panel].set_edge_override(0, e, Some(style)); //a handful of edges restyled every frame, each rewriting its own instances on that view
            }
        }
    }

    //drop what is lit, once the views draw another showcase
    fn leave(&mut self, views: &mut [MapView]) {
        self.hovered = None;
        self.pinned = None;
        self.light(None, views, &[]);
    }

    //the switches, the overview's frame, the pause sign, the readout and the tooltip
    fn draw_hud(&self, painter: &egui::Painter, panels: &[egui::Rect], cursor: Option<egui::Pos2>) {
        let (main, overview) = (panels[0], panels[1]);
        painter.rect_stroke(
            overview,
            0.0,
            egui::Stroke::new(1.0_f32, egui::Color32::from_gray(140)),
            egui::StrokeKind::Outside,
        );
        let switches = self.switches(painter, main);
        for switch in &switches {
            switch.draw(painter, cursor);
        }
        if self.paused {
            painter.text(
                egui::pos2(switches[0].rect.center().x, switches[0].rect.max.y + 8.0),
                egui::Align2::CENTER_TOP,
                if self.ended() {
                    "The war is over: Space starts it again"
                } else {
                    "Paused"
                },
                egui::FontId::proportional(18.0),
                egui::Color32::from_rgb(255, 210, 120),
            );
        }
        draw_readout(painter, main, self.readout());
        //a marker's tooltip sits beside the marker where its panel draws it, so a marching army's follows the army; anything else's beside the cursor
        let pin = self.pinned.and_then(|(panel, pos)| {
            let at = surface_to_screen(pos, bruhl_egui::rect(panels[panel]), &self.viewports()[panel])?;
            Some(bruhl_egui::pos2(at)).filter(|&at| panels[panel].contains(at))
        });
        if let (Some(text), Some(at)) = (self.tooltip(), pin.or(cursor)) {
            draw_tooltip(painter, at, &text);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn war(sets: &mut Vec<Markers>, labels: &mut Vec<Labels>, mode: &mut MapMode) -> CivilWar {
        CivilWar::new(
            |_| {},
            mode,
            sets,
            labels,
            IconId::default(),
            [IconId::default(); 2],
            IconId::default(),
            FontId::default(),
        )
    }

    //a hovered railroad lights every stretch of its name, widened in the hover's color, and nothing once the cursor moves off
    #[test]
    fn a_hovered_line_lights_every_stretch_of_its_name() {
        let (mut sets, mut labels, mut mode) = (Vec::new(), Vec::new(), MapMode::new(super::file().map.clone()));
        let mut war = war(&mut sets, &mut labels, &mut mode);
        let l = war.lines.iter().position(|x| x.railroad).expect("a railroad");
        let name = war.lines[l].name;
        let stretches: Vec<PathId> = war.lines.iter().filter(|x| x.railroad && x.name == name).map(|x| x.path).collect();
        war.hovered = Some(Hovered::Line(l));
        let lit = war.lit_paths(&sets);
        assert_eq!(lit.iter().map(|&(_, p, _)| p).collect::<Vec<_>>(), stretches);
        for (set, _, style) in lit {
            assert_eq!(set, war.sets.lines);
            assert_eq!((style.color, style.width_px), (HOVER_BORDER.color, RAILROAD.width_px + LIT_WIDEN_PX));
            assert_eq!(style.dash, RAILROAD.dash);
        }
        war.hovered = None;
        assert!(war.lit_paths(&sets).is_empty());
    }

    //the theaters' chains cut the sphere into the three theaters and the rest of the world, each place of the war in its theater
    #[test]
    fn the_theaters_partition_the_war() {
        let map = theaters_map(file().map.epsilon());
        assert_eq!(map.area_count(), THEATERS.len() + 1);
        let theater = |lat: f64, lon: f64| {
            let a = map.area_at(Point::from_lat_lon(lat.to_radians(), lon.to_radians()), map.epsilon())?;
            map.area_id(a)
        };
        for (place, lat, lon, id) in [
            ("Gettysburg", 39.83, -77.23, Some("eastern")),
            ("Richmond", 37.54, -77.43, Some("eastern")),
            ("Wilmington", 34.23, -77.94, Some("eastern")),
            ("Nashville", 36.16, -86.78, Some("western")),
            ("Atlanta", 33.75, -84.39, Some("western")),
            ("Charleston", 32.78, -79.93, Some("western")),
            ("Vicksburg", 32.35, -90.85, Some("western")),
            ("Little Rock", 34.75, -92.29, Some("trans_mississippi")),
            ("Glorieta", 35.58, -105.77, Some("trans_mississippi")),
            ("Galveston", 29.3, -94.8, Some("trans_mississippi")),
            ("Chicago", 41.88, -87.63, None),
            ("London", 51.5, -0.13, None),
        ] {
            assert_eq!(theater(lat, lon), id, "{place}");
        }
    }

    #[test]
    fn dates_read_as_days() {
        assert_eq!(day_of("1861-04-12"), 0.0);
        assert_eq!(day_of("1861-05-12"), 30.0);
        assert_eq!(date_text(0.0), "April 12, 1861");
        assert_eq!(date_text(day_of("1863-07-03")), "July 3, 1863");
        assert_eq!(date_text(day_of("1865-05-26") + 0.7), "May 26, 1865");
    }

    //every area has its county row, every county its areas, every state of the file its row, every place its row (and CivilWar::new finds every row's place, of its kind), and every army a battle of its commanders to stand at
    #[test]
    fn the_tables_cover_the_map() {
        let file = file();
        let ids: Vec<&str> = rows(COUNTIES_CSV, 5).map(|r| r[0]).collect();
        let mut water = 0; //the sounds and bays no county covers, left unfilled so the sea shows
        for a in 0..file.map.area_count() {
            match file.map.area_id(AreaId(a as u32)) {
                Some(id) => assert!(ids.contains(&id), "{id} has no row"),
                None => water += 1,
            }
        }
        assert!(water < 100, "{water} areas without a county");
        let states: Vec<&str> = rows(STATES_CSV, 5).map(|r| r[0]).collect();
        for g in &file.layer("state").unwrap().groups {
            assert!(states.contains(&g.id.as_str()), "{} has no row", g.id);
        }
        for (kind, count) in [("city", rows(CITIES_CSV, 5).count()), ("battle", rows(BATTLES_CSV, 13).count())] {
            assert_eq!(file.places.iter().filter(|p| p.kind == kind).count(), count, "{kind} rows");
        }
        let war = war(&mut Vec::new(), &mut Vec::new(), &mut MapMode::new(super::file().map.clone()));
        let idle: Vec<&str> = war.armies.iter().filter(|a| a.waypoints.len() < 4).map(|a| a.commands[0].name).collect();
        assert!(idle.is_empty(), "armies with fewer than two battles: {idle:?}");
        assert!(war.counties.iter().filter(|c| c.coastal).count() > 100, "the coast is found");
        assert!(
            war.counties.iter().filter(|c| c.linked).count() > 500,
            "the rivers and railroads run through counties"
        );
    }

    //the war runs to its end: Kentucky leaves its neutrality, West Virginia leaves Virginia, battles take ground both ways, and the surrenders leave the Union holding every county
    #[test]
    fn the_war_ends_in_the_unions_hands() {
        let (mut sets, mut labels, mut mode) = (Vec::new(), Vec::new(), MapMode::new(super::file().map.clone()));
        let mut war = war(&mut sets, &mut labels, &mut mode);
        let mut occupied_south = 0;
        let mut occupied_north = 0;
        let mut contested = 0;
        while war.day < day_of(END) + 1.0 {
            war.step(MAX_STEP, &mut mode, &mut sets, &mut labels);
            if war.day > day_of("1863-12-31") && occupied_south == 0 {
                for c in &war.counties {
                    match (war.states[c.state].allegiance(war.day), c.holder) {
                        (Allegiance::Confederacy, Some(Side::Union)) => occupied_south += 1,
                        (Allegiance::Union | Allegiance::Border, Some(Side::Confederacy)) => occupied_north += 1,
                        _ => {}
                    }
                }
            }
            contested = contested.max(war.contested.len());
        }
        assert!(occupied_south > 100, "{occupied_south} Southern counties occupied by 1864");
        assert!(occupied_north < occupied_south, "{occupied_north} Northern counties held by the South");
        assert!(contested > 0, "drawn battles contest ground");
        let kentucky = war.states.iter().position(|s| s.id == "kentucky").unwrap();
        assert_eq!(war.states[kentucky].allegiance(war.day), Allegiance::Border);
        assert!(war.counties.iter().any(|c| c.west_virginia && war.states[c.state].id == "west_virginia"));
        let holdouts: Vec<&str> = war
            .counties
            .iter()
            .filter(|c| !c.lake && c.holder != Some(Side::Union))
            .map(|c| c.name.as_str())
            .collect();
        assert!(holdouts.is_empty(), "held against the Union at the end: {holdouts:?}");
        assert!(war.front.iter().all(|&f| !f), "no front is left");
        //it holds its end, every battle still marked, until unpaused, and then starts again
        let end = war.day;
        for _ in 0..10 {
            war.step(MAX_STEP, &mut mode, &mut sets, &mut labels);
        }
        assert!(war.paused && war.day == end, "the war stops at its end");
        assert_eq!(sets[war.sets.battles].len(), war.battles.len(), "every battle keeps its marker");
        war.paused = false;
        war.step(MAX_STEP, &mut mode, &mut sets, &mut labels);
        assert!(war.day < 5.0, "the war starts again");
    }
}
