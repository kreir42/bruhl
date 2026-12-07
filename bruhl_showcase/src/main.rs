use bruhl::{Bruhl, DecodedImage, IconId, Labels, MapMode, MapView, Markers, OverlayArc, OverlayPoint, Overlays, Viewport};
use eframe::{egui, egui_wgpu, wgpu};
use egui_wgpu::{CallbackResources, CallbackTrait, ScreenDescriptor};
use std::collections::VecDeque;
use web_time::{Instant, SystemTime, UNIX_EPOCH}; //std's panic on wasm32

mod civil_war;
mod hud;
mod nuclear_exchange;
use civil_war::CivilWar;
use nuclear_exchange::{LauncherIcons, NuclearExchange};

const PANEL_COUNT: usize = 3; //the most panels a showcase draws: its main view and its insets

//the showcases, in the order the controls step through them
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Demo {
    NuclearExchange,
    CivilWar,
}

impl Demo {
    const ALL: [Demo; 2] = [Demo::NuclearExchange, Demo::CivilWar];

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
            Demo::CivilWar => "Civil War",
        }
    }
}

const NUCLEAR_ANCHOR: (f64, f64, f64) = (0.95, -0.4, 1.9); //where the nuclear exchange's main view starts, over the North Atlantic, before it is dragged and zoomed
const ICON_SIDE: u32 = 40; //texels across each showcase icon: about the largest icon's size on a 2× display
const DECAL_SIDE: u32 = 128; //texels across an icon drawn as a decal, which grows with the zoom: a state capital's star is some hundreds of pixels across at the deepest
#[cfg(not(target_arch = "wasm32"))]
const FRAME_PERIOD: std::time::Duration = std::time::Duration::from_nanos(1_000_000_000 / 120); //the native frame-rate cap: the surface presents without vsync, so a 60 Hz display doesn't hold the showcases to 60. the browser paces frames itself
const BENCH_WARMUP: f64 = 1.0; //seconds each showcase runs under --bench before its frames count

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
}

//the civil war's marker icons, in the Bruhl's atlas
#[derive(Clone, Copy)]
struct Icons {
    army: IconId,    //an arrow pointing up, with a masked banner
    star: IconId,    //a five-pointed star, for the national capitals
    capital: IconId, //the same star in more texels, painted on the map as a decal for the state capitals
    battle: IconId,  //crossed swords
}

impl Icons {
    fn add(core: &mut Bruhl) -> Self {
        let mut add = |(image, mask): (DecodedImage, Option<DecodedImage>)| core.add_icon(image, mask).expect("a small icon fits the atlas");
        Self {
            army: add(masked(paint_army)),
            star: add((icon_image(in_star, ICON_SIDE), None)),
            capital: add((icon_image(in_star, DECAL_SIDE), None)),
            battle: add((icon_image(in_swords, ICON_SIDE), None)),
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

//a side-texel-square icon and its recolor mask, painted by a function over [-1, 1]² (y up) giving the paint at a point, None outside the shape, anti-aliased by 4 × 4 supersampling
fn paint_icon(side: u32, paint: impl Fn(f32, f32) -> Option<Paint>) -> (DecodedImage, DecodedImage) {
    const SAMPLES: u32 = 4;
    let n = side;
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
    let (image, mask) = paint_icon(ICON_SIDE, paint);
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
fn icon_image(inside: fn(f32, f32) -> bool, side: u32) -> DecodedImage {
    paint_icon(side, |x, y| {
        inside(x, y).then(|| plain(if on_rim(inside, x, y) { RIM_SHADE } else { [1.0; 3] }))
    })
    .0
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

//two swords crossed, points up: each a blade along a diagonal with a guard across it near its hilt
fn in_swords(x: f32, y: f32) -> bool {
    [(1.0_f32, 1.0_f32), (-1.0, 1.0)].iter().any(|&(dx, dy)| {
        let (along, across) = ((x * dx + y * dy) / 2.0_f32.sqrt(), (y * dx - x * dy) / 2.0_f32.sqrt());
        let blade = across.abs() <= 0.11 && (-0.98..=0.98).contains(&along);
        let guard = (-0.6..=-0.46).contains(&along) && across.abs() <= 0.3;
        blade || guard
    })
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

struct ShowcaseApp {
    render_state: egui_wgpu::RenderState, //handle to egui's renderer; reaches the Showcase (core + modes + views) each frame
    current: Demo,                        //active showcase
    start: Instant,                       //animation clock
    rng: Rng,
    nuclear: NuclearExchange, //Demo::NuclearExchange; its marker and label sets are the first on the Showcase
    civil_war: CivilWar,      //Demo::CivilWar; its marker and label sets follow the nuclear exchange's
    fps: Fps,
    #[cfg(not(target_arch = "wasm32"))]
    next_frame: Instant, //when the capped frame loop paints next
    bench: Option<Bench>,
    bench_table: Option<String>, //the finished bench's table, kept on screen where the window can't close
}

//`--bench [seconds] [showcase] [span]`, or `?bench=seconds&showcase=n&span=radians` in the browser: runs every showcase (or just the one numbered, from 1) uncapped for that long each (5 s by default), its main view zoomed to the span given (radians of latitude, about its starting center) if any, prints its frame-time statistics, then quits. the browser can't quit, so there the table stays on screen, and it only runs uncapped if the browser's own frame pacing is off
struct Bench {
    seconds: f64,
    only: Option<Demo>,
    span: Option<f64>, //radians of latitude each showcase's main view is zoomed to as it comes up, or its own starting span
    zoomed: bool,      //whether the current showcase's main view has been zoomed to span
    started: Instant,  //when the current showcase came up
    frames: Vec<f32>,  //seconds between frames, past the warm-up
    cpu: Vec<f32>,     //eframe's CPU time per frame: the app's ui and the paint, without the wait for the surface
    table: String,     //the rows printed so far
}

impl Bench {
    fn new(seconds: Option<&str>, only: Option<&str>, span: Option<&str>) -> Self {
        Bench {
            seconds: seconds.and_then(|s| s.parse().ok()).unwrap_or(5.0),
            only: only
                .and_then(|s| s.parse::<usize>().ok())
                .map(|n| Demo::ALL[n.clamp(1, Demo::ALL.len()) - 1]),
            span: span.and_then(|s| s.parse().ok()),
            zoomed: false,
            started: Instant::now(),
            frames: Vec::new(),
            cpu: Vec::new(),
            table: String::new(),
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn from_args(_cc: &eframe::CreationContext<'_>) -> Option<Self> {
        let mut args = std::env::args().skip(1);
        (args.next()? == "--bench").then(|| Bench::new(args.next().as_deref(), args.next().as_deref(), args.next().as_deref()))
    }

    #[cfg(target_arch = "wasm32")]
    fn from_args(cc: &eframe::CreationContext<'_>) -> Option<Self> {
        let query = &cc.integration_info.web_info.location.query_map;
        let arg = |key: &str| query.get(key).and_then(|v| v.first()).map(String::as_str);
        query
            .contains_key("bench")
            .then(|| Bench::new(arg("bench"), arg("showcase"), arg("span")))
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
        self.zoomed = false;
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
        let mut rng = Rng::from_time();
        //each showcase's mode carries its static styling from the start; the frame loop only writes what changes
        let mut modes: Vec<MapMode> = Demo::ALL.iter().map(|_| MapMode::new()).collect();
        let mut core = Bruhl::new(&wgpu.device, wgpu.target_format);
        let font = core
            .add_font(epaint_default_fonts::UBUNTU_LIGHT.to_vec())
            .expect("the embedded font parses");
        let icon_ids = Icons::add(&mut core);
        let mut markers = Vec::new();
        let mut label_sets = Vec::new();
        let nuclear = NuclearExchange::new(
            &mut modes[Demo::NuclearExchange.index()],
            &mut markers,
            &mut label_sets,
            LauncherIcons::add(&mut core),
            font,
            NUCLEAR_ANCHOR,
            &mut rng,
        );
        let terrain = civil_war::file().background(civil_war::TERRAIN).expect("civil_war.bruhl has its terrain");
        core.load_background(terrain).expect("the terrain decodes");
        let civil_war = CivilWar::new(
            &mut modes[Demo::CivilWar.index()],
            &mut markers,
            &mut label_sets,
            icon_ids.army,
            [icon_ids.star, icon_ids.capital],
            icon_ids.battle,
            font,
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
            rng,
            nuclear,
            civil_war,
            fps: Fps::new(),
            #[cfg(not(target_arch = "wasm32"))]
            next_frame: Instant::now(),
            bench,
            bench_table: None,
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
        if let Some(bench) = &mut self.bench
            && !bench.zoomed
            && let Some(span) = bench.span
        {
            let main = match self.current {
                Demo::NuclearExchange => &mut self.nuclear.main,
                Demo::CivilWar => &mut self.civil_war.main,
            };
            let (lat, lon) = main.center_lat_lon();
            main.set_anchor(lat, lon, span);
            bench.zoomed = true;
        }

        //bottom control panel
        self.show_controls(ui);

        egui::CentralPanel::default().show_inside(ui, |ui| {
            let (response, painter) = ui.allocate_painter(ui.available_size(), egui::Sense::click_and_drag());
            let rect = painter.clip_rect();
            let ppp = ui.ctx().pixels_per_point();
            let nuclear = self.current == Demo::NuclearExchange;
            //the panels: the showcase's main view with its insets over it
            let (sub_rects, viewports, names): ([egui::Rect; PANEL_COUNT], [Viewport; PANEL_COUNT], [&str; PANEL_COUNT]) = if nuclear {
                let panels = NuclearExchange::layout(rect);
                self.nuclear.input(ui, &response, &panels);
                (panels, self.nuclear.viewports(), ["", "Mercator", ""])
            } else {
                let panels = CivilWar::layout(rect);
                let mut renderer = self.render_state.renderer.write();
                if let Some(showcase) = renderer.callback_resources.get_mut::<Showcase>() {
                    self.civil_war.input(ui, &response, &panels, &mut showcase.modes[Demo::CivilWar.index()]);
                }
                (panels, self.civil_war.viewports(), [""; PANEL_COUNT])
            };
            //the panel under the cursor, the topmost where they overlap, with the cursor and the panel's rect in bruhl's terms; a pick goes through that panel's view, so it matches what the panel draws
            let under_cursor = response.hover_pos().and_then(|cursor| {
                let panel = if nuclear {
                    NuclearExchange::panel_at(&sub_rects, cursor)?
                } else {
                    CivilWar::panel_at(&sub_rects, cursor)?
                };
                Some((panel, glam::Vec2::new(cursor.x, cursor.y), hud::bruhl_rect(sub_rects[panel])))
            });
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
                    Demo::CivilWar => CivilWar::NAMES_SHOWN,
                };
                for ((view, &vp), names) in views.iter_mut().zip(&viewports).zip(names_shown) {
                    view.set_viewport(vp);
                    view.set_pixels_per_point(ppp);
                    view.set_names_shown(names);
                }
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
                        self.nuclear.name_by_zoom(mode, labels, markers, hud::bruhl_rect(sub_rects[0]));
                        self.nuclear.hover(under_cursor, views, mode, markers);
                        self.nuclear.overlays(sub_rects[0], arcs, points);
                        tooltip = self.nuclear.tooltip(); //drawn by its draw_hud, with its readout, clear of the minimap
                    }
                    Demo::CivilWar => {
                        core.set_map(self.civil_war.map.clone());
                        self.civil_war.step(dt as f64, mode, markers, labels);
                        *shown = self.civil_war.shown();
                        *shown_labels = self.civil_war.shown_labels();
                        self.civil_war.name_by_zoom(mode, labels, markers, hud::bruhl_rect(sub_rects[0]));
                        self.civil_war
                            .hover(under_cursor, views, mode, markers, self.start.elapsed().as_secs_f64());
                        self.civil_war.overlays(sub_rects[0], arcs, points);
                        tooltip = self.civil_war.tooltip();
                    }
                }
            }
            //draw each panel: its fill, the bruhl callback scoped to the sub-rect, and a label
            for (i, &sub) in sub_rects.iter().enumerate() {
                if !nuclear && i == 2 {
                    continue; //the civil war draws two panels
                }
                if !(nuclear && i == 2) {
                    let fill = if nuclear { nuclear_exchange::BACKGROUND } else { civil_war::BACKGROUND };
                    painter.rect_filled(sub, 0.0, fill); //the polar map draws its disk alone, over the main view
                }
                painter.add(egui_wgpu::Callback::new_paint_callback(sub, ShowcaseShim { index: i, rect: sub }));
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
            } else {
                self.civil_war.draw_hud(&painter, &sub_rects, response.hover_pos(), tooltip.as_deref());
            }
            self.fps.draw(&painter, rect.min);
            if let Some(table) = &self.bench_table {
                let text = painter.layout_no_wrap(table.clone(), egui::FontId::monospace(13.0), egui::Color32::from_white_alpha(230));
                let at = rect.center() - text.size() * 0.5;
                painter.rect_filled(
                    egui::Rect::from_min_size(at, text.size()).expand(10.0),
                    4.0,
                    egui::Color32::from_black_alpha(210),
                );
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

    //a tinted icon is white inside, dark on its rim and clear in its corners, so a marker's color tints the shape and nothing around it
    #[test]
    fn icons_are_white_shapes_with_a_dark_rim() {
        let image = icon_image(in_star, ICON_SIDE); //the swords are thin enough to be rim all along their middle, so the star stands for them
        let px = |x: u32, y: u32| &image.rgba[(4 * (y * ICON_SIDE + x)) as usize..][..4];
        let n = ICON_SIDE;
        assert_eq!(px(0, 0)[3], 0);
        assert_eq!(px(n - 1, n - 1)[3], 0);
        assert_eq!(px(n / 2, n / 2), [255; 4], "the middle is fill");
        let rim = (0..n).map(|y| px(n / 2, y)).find(|p| p[3] == 255).unwrap();
        assert!(rim[0] < 100, "the first opaque texel down the middle is rim: {rim:?}");
    }

    //a masked icon is opaque where painted, its mask set exactly on the recolored part: the army arrow's banner below its head
    #[test]
    fn masked_icons_mark_their_recolored_part() {
        let n = ICON_SIDE;
        let texel = |image: &DecodedImage, x: f32, y: f32| {
            let (px, py) = (((x + 1.0) * 0.5 * n as f32) as u32, ((1.0 - y) * 0.5 * n as f32) as u32);
            image.rgba[(4 * (py * n + px)) as usize..][..4].to_vec()
        };
        let (army, mask) = paint_icon(ICON_SIDE, paint_army);
        assert_eq!(texel(&mask, 0.0, -0.5)[0], 255, "the banner is masked");
        assert_eq!(texel(&mask, 0.0, 0.5)[0], 0, "the head is not");
        assert_eq!(texel(&army, 0.0, 0.5)[3], 255);
        assert_eq!(texel(&army, 0.9, 0.9)[3], 0);
    }
}
