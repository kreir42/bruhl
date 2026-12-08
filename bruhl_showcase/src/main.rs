use bruhl::{IconId, Labels, MapMode, Markers, NamesShown, Rect, ScreenPos, Viewport};
use bruhl_egui::{LayerFrame, MapScene, Scene, ViewFrame};
use bruhl_wgpu::{Bruhl, DecodedImage, MapView};
use eframe::{egui, egui_wgpu, wgpu};
use std::collections::VecDeque;
use web_time::Instant; //std's panics on wasm32

mod civil_war;
mod hud;
mod nuclear_exchange;
use civil_war::CivilWar;
use nuclear_exchange::{LauncherIcons, NuclearExchange, Rng};

//a showcase: one MapMode of its map, drawn in its panels under any layers they add, a main view and its insets over it. each frame the app calls the current one's layout, input, step, panels (whose cameras the views take), hover and draw_hud, in that order
trait Showcase {
    fn name(&self) -> &'static str;

    //the main view's camera, which --bench zooms
    fn main_view(&mut self) -> &mut Viewport;

    //the panels' rects in rect, the main view's first, then the insets in draw order
    fn layout(&self, rect: egui::Rect) -> Vec<egui::Rect>;

    //the panel at p, the topmost where they overlap
    fn panel_at(&self, panels: &[egui::Rect], p: egui::Pos2) -> Option<usize>;

    //the keys, the switches and the main view's navigation
    fn input(&mut self, ui: &egui::Ui, response: &egui::Response, panels: &[egui::Rect], mode: &mut MapMode);

    //advance by dt seconds, writing what changed to the mode and the showcase's sets
    fn step(&mut self, dt: f64, mode: &mut MapMode, markers: &mut [Markers], labels: &mut [Labels]);

    //what each panel draws this frame
    fn panels(&self, rects: &[egui::Rect]) -> Vec<Panel>;

    //what the cursor rests on: under_cursor is the panel under it, with the cursor and the panel's rect in bruhl's terms, so a pick goes through that panel's view and matches what it draws. seconds is the animation clock
    fn hover(
        &mut self,
        under_cursor: Option<(usize, ScreenPos, Rect)>,
        views: &mut [MapView],
        markers: &mut [Markers],
        labels: &[Labels],
        seconds: f64,
    );

    //drop what it lit on the views, once they draw another showcase: the views are shared, and their overrides would light the same indices on its map
    fn leave(&mut self, _views: &mut [MapView]) {}

    //what egui paints over the panels: their frames, switches, readout and tooltip
    fn draw_hud(&self, painter: &egui::Painter, panels: &[egui::Rect], cursor: Option<egui::Pos2>);
}

//one panel this frame: its camera, which of the modes' names it draws (MapView::set_names_shown), the color painted under it, and what it draws: its layers over the showcase's mode (other modes of the scene), its marker and label sets in draw order and its overlays (the app sets the frame's view and puts the showcase's mode under its layers)
struct Panel {
    viewport: Viewport,
    names: NamesShown,
    fill: Option<egui::Color32>, //None draws the view alone over the panels under it
    frame: ViewFrame,
}

impl Panel {
    fn new(viewport: Viewport, names: NamesShown, fill: Option<egui::Color32>, markers: Vec<usize>, labels: Vec<usize>) -> Self {
        Panel {
            viewport,
            names,
            fill,
            frame: ViewFrame {
                markers,
                labels,
                ..ViewFrame::default()
            },
        }
    }
}

const NUCLEAR_ANCHOR: (f64, f64, f64) = (0.95, -0.4, 1.9); //where the nuclear exchange's main view starts, over the North Atlantic, before it is dragged and zoomed
const BENCH_WARMUP: f64 = 1.0; //seconds each showcase runs under --bench before its frames count

//the showcases' icons are 40 texels across, about the largest icon's size on a 2× display, but for the decal star, 128 as a decal grows with the zoom: a state capital's star is some hundreds of pixels across at the deepest
const ARMY_PNG: &[u8] = include_bytes!("../civil_war/icons/army.png"); //an arrow pointing up: a steel head over a white banner shaft
const ARMY_MASK_PNG: &[u8] = include_bytes!("../civil_war/icons/army_mask.png"); //white on the banner, which a marker's secondary color recolors
const STAR_PNG: &[u8] = include_bytes!("../civil_war/icons/star.png"); //a five-pointed star, for the national capitals
const CAPITAL_PNG: &[u8] = include_bytes!("../civil_war/icons/star_decal.png"); //the same star in more texels, painted on the map as a decal for the state capitals
const BATTLE_PNG: &[u8] = include_bytes!("../civil_war/icons/battle.png"); //crossed swords

//the civil war's marker icons, in the Bruhl's atlas
#[derive(Clone, Copy)]
struct Icons {
    army: IconId,
    star: IconId,
    capital: IconId,
    battle: IconId,
}

impl Icons {
    fn add(core: &mut Bruhl) -> Self {
        Self {
            army: add_icon(core, ARMY_PNG, Some(ARMY_MASK_PNG)),
            star: add_icon(core, STAR_PNG, None),
            capital: add_icon(core, CAPITAL_PNG, None),
            battle: add_icon(core, BATTLE_PNG, None),
        }
    }
}

//an icon from its PNG and its recolor mask's, as an app would ship them: white with a dark rim where a marker's color should tint it, the mask white where its secondary color recolors
fn add_icon(core: &mut Bruhl, png: &[u8], mask: Option<&[u8]>) -> IconId {
    let side = core.max_texture_side();
    let decode = |png| DecodedImage::decode(png, side).expect("the embedded icon decodes");
    core.add_icon(decode(png), mask.map(decode)).expect("a small icon fits the atlas")
}

struct ShowcaseApp {
    //the renderer for all panels: one shared Bruhl (pipelines, each map's baked fill grid, background pool, icons, font), one MapMode per showcase, holding its map, at the showcase's index (each styled once, then written as its state changes), then the modes the showcases draw over their own (the Civil War's theaters), one MapView per panel at its index (as many as the most panels a showcase has drawn), and the showcases' marker and label sets, each showcase's after the one's before it, named in its own Sets
    scene: MapScene,
    showcases: Vec<Box<dyn Showcase>>, //in the order the controls step through them
    current: usize,                    //the showcase shown
    drawn: usize,                      //the showcase the views drew last frame
    start: Instant,                    //animation clock
    fps: Fps,
    bench: Option<Bench>,
    bench_table: Option<String>, //the finished bench's table, kept on screen where the window can't close
}

//`--bench [seconds] [showcase] [span]`, or `?bench=seconds&showcase=n&span=radians` in the browser: runs every showcase (or just the one numbered, from 1) uncapped for that long each (5 s by default), its main view zoomed to the span given (radians of latitude, about its starting center) if any, prints its frame-time statistics, then quits. the browser can't quit, so there the table stays on screen, and it only runs uncapped if the browser's own frame pacing is off
struct Bench {
    seconds: f64,
    only: Option<usize>, //the showcase benched alone
    span: Option<f64>,   //radians of latitude each showcase's main view is zoomed to as it comes up, or its own starting span
    zoomed: bool,        //whether the current showcase's main view has been zoomed to span
    started: Instant,    //when the current showcase came up
    frames: Vec<f32>,    //seconds between frames, past the warm-up
    cpu: Vec<f32>,       //eframe's CPU time per frame: the app's ui and the paint, without the wait for the surface
    table: String,       //the rows printed so far
}

impl Bench {
    fn new(count: usize, seconds: Option<&str>, only: Option<&str>, span: Option<&str>) -> Self {
        Bench {
            seconds: seconds.and_then(|s| s.parse().ok()).unwrap_or(5.0),
            only: only.and_then(|s| s.parse::<usize>().ok()).map(|n| n.clamp(1, count) - 1),
            span: span.and_then(|s| s.parse().ok()),
            zoomed: false,
            started: Instant::now(),
            frames: Vec::new(),
            cpu: Vec::new(),
            table: String::new(),
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn from_args(_cc: &eframe::CreationContext<'_>, count: usize) -> Option<Self> {
        let mut args = std::env::args().skip(1);
        (args.next()? == "--bench").then(|| Bench::new(count, args.next().as_deref(), args.next().as_deref(), args.next().as_deref()))
    }

    #[cfg(target_arch = "wasm32")]
    fn from_args(cc: &eframe::CreationContext<'_>, count: usize) -> Option<Self> {
        let query = &cc.integration_info.web_info.location.query_map;
        let arg = |key: &str| query.get(key).and_then(|v| v.first()).map(String::as_str);
        query
            .contains_key("bench")
            .then(|| Bench::new(count, arg("bench"), arg("showcase"), arg("span")))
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
    fn tick(&mut self, showcase: usize, name: &str, dt: f32, cpu: Option<f32>) -> bool {
        let elapsed = self.started.elapsed().as_secs_f64();
        if elapsed >= BENCH_WARMUP {
            self.frames.push(dt);
            self.cpu.extend(cpu);
        }
        if elapsed < BENCH_WARMUP + self.seconds {
            return false;
        }
        if showcase == self.only.unwrap_or(0) {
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
            name,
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
        let scene = MapScene::new(&wgpu);
        //each showcase's mode carries its static styling from the start; the frame loop only writes what changes
        let showcases = scene.with(|scene| {
            let Scene {
                core,
                modes,
                markers,
                labels,
                ..
            } = scene;
            let font = core
                .add_font(epaint_default_fonts::UBUNTU_LIGHT.to_vec())
                .expect("the embedded font parses");
            let icon_ids = Icons::add(core);
            let mut mode = MapMode::new(nuclear_exchange::file().map.clone());
            let nuclear = NuclearExchange::new(
                &mut mode,
                markers,
                labels,
                LauncherIcons::add(core),
                font,
                NUCLEAR_ANCHOR,
                Rng::from_time(),
            );
            modes.push(mode);
            let mut mode = MapMode::new(civil_war::file().map.clone());
            let mut civil_war = CivilWar::new(
                |terrain| core.load_background(terrain).expect("the terrain decodes"),
                &mut mode,
                markers,
                labels,
                icon_ids.army,
                [icon_ids.star, icon_ids.capital],
                icon_ids.battle,
                font,
            );
            modes.push(mode);
            assert_eq!(modes.len(), 2, "each showcase's mode at its index");
            //the modes the showcases draw over their own, after every showcase's own
            civil_war.theaters_mode = modes.len();
            modes.push(civil_war.theaters_mode());
            let showcases: Vec<Box<dyn Showcase>> = vec![Box::new(nuclear), Box::new(civil_war)];
            showcases
        });
        let bench = Bench::from_args(cc, showcases.len());
        let current = bench.as_ref().and_then(|b| b.only).unwrap_or(0);
        Self {
            scene,
            showcases,
            current,
            drawn: current,
            start: Instant::now(),
            fps: Fps::new(),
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
                if (ui.button("◀").clicked() || left) && self.current > 0 {
                    self.current -= 1;
                }
                let count = self.showcases.len();
                ui.label(format!("{}/{count}: {}", self.current + 1, self.showcases[self.current].name()));
                if (ui.button("▶").clicked() || right) && self.current + 1 < count {
                    self.current += 1;
                }
            });
            ui.add_space(4.0);
        });
    }
}

impl eframe::App for ShowcaseApp {
    fn ui(&mut self, ui: &mut egui::Ui, frame: &mut eframe::Frame) {
        ui.ctx().request_repaint(); //keep animating and ticking the timers, paced by vsync (or under --bench by nothing, see main)
        let dt = self.fps.tick();
        if let Some(bench) = &mut self.bench
            && bench.tick(self.current, self.showcases[self.current].name(), dt, frame.info().cpu_usage)
        {
            if bench.only.is_none() && self.current + 1 < self.showcases.len() {
                self.current += 1;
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
            let main = self.showcases[self.current].main_view();
            let (lat, lon) = main.center_lat_lon();
            main.set_anchor(lat, lon, span);
            bench.zoomed = true;
        }

        //bottom control panel
        self.show_controls(ui);

        egui::CentralPanel::default().show_inside(ui, |ui| {
            let (response, painter) = ui.allocate_painter(ui.available_size(), egui::Sense::click_and_drag());
            let rect = painter.clip_rect();
            let (current, previous) = (self.current, std::mem::replace(&mut self.drawn, self.current));
            let seconds = self.start.elapsed().as_secs_f64();
            let showcases = &mut self.showcases;
            let rects = showcases[current].layout(rect);
            self.scene
                .with(|scene| showcases[current].input(ui, &response, &rects, &mut scene.modes[current]));
            let under_cursor = response.hover_pos().and_then(|cursor| {
                let panel = showcases[current].panel_at(&rects, cursor)?;
                Some((panel, bruhl_egui::screen_pos(cursor), bruhl_egui::rect(rects[panel])))
            });
            //write the retained draw state before queuing the callbacks. the map and what to show of it in what styles live on the showcase's own mode, written only where its state changed; only the per-view camera differs across panels
            let panels = self.scene.with(|scene| {
                if previous != current {
                    showcases[previous].leave(&mut scene.views);
                }
                let showcase = &mut showcases[current];
                showcase.step(dt as f64, &mut scene.modes[current], &mut scene.markers, &mut scene.labels);
                let panels = showcase.panels(&rects);
                while scene.views.len() < panels.len() {
                    scene.add_view();
                }
                for (view, panel) in scene.views.iter_mut().zip(&panels) {
                    view.set_viewport(panel.viewport);
                    view.set_names_shown(panel.names);
                }
                showcase.hover(under_cursor, &mut scene.views, &mut scene.markers, &scene.labels, seconds);
                panels
            });
            //draw each panel: its fill, then the bruhl callback scoped to its rect
            for (i, (panel, &sub)) in panels.into_iter().zip(&rects).enumerate() {
                if let Some(fill) = panel.fill {
                    painter.rect_filled(sub, 0.0, fill);
                }
                let mut frame = panel.frame;
                frame.view = i;
                frame.layers.insert(0, LayerFrame::new(current)); //the showcase's mode under the panel's layers; a different mode than last frame's re-syncs the view's bottom layer to it
                self.scene.paint(&painter, sub, frame);
            }
            showcases[current].draw_hud(&painter, &rects, response.hover_pos());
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
    //vsync paces the frames, as an app drawing with bruhl would. only --bench presents without it, so the display's refresh rate doesn't cap what it measures
    let bench = std::env::args().nth(1).as_deref() == Some("--bench");
    let native_options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([1600.0, 700.0])
            .with_title("Bruhl Showcase"),
        renderer: eframe::Renderer::Wgpu,
        wgpu_options: egui_wgpu::WgpuConfiguration {
            present_mode: if bench {
                wgpu::PresentMode::AutoNoVsync
            } else {
                wgpu::PresentMode::AutoVsync
            },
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

    //the shipped icons decode, white with a dark rim and clear in their corners, and the army's mask, its image's size, recolors its banner but not its head
    #[test]
    fn icons_decode() {
        let decode = |png| DecodedImage::decode(png, u32::MAX).expect("the icon decodes");
        let texel = |image: &DecodedImage, x: u32, y: u32| image.rgba[(4 * (y * image.width + x)) as usize..][..4].to_vec();
        for png in [
            ARMY_PNG,
            STAR_PNG,
            CAPITAL_PNG,
            BATTLE_PNG,
            nuclear_exchange::SILO_PNG,
            nuclear_exchange::SUB_PNG,
        ] {
            let image = decode(png);
            let n = image.width;
            assert_eq!(image.height, n);
            assert_eq!(texel(&image, 0, 0)[3], 0, "a corner is clear");
            let rim = (0..n).map(|y| texel(&image, n / 2, y)).find(|p| p[3] == 255).unwrap();
            assert!(rim[0] < 100, "the first opaque texel down the middle is rim: {rim:?}");
        }
        let (army, mask) = (decode(ARMY_PNG), decode(ARMY_MASK_PNG));
        let n = army.width;
        assert_eq!((mask.width, mask.height), (n, n));
        assert_eq!(texel(&mask, n / 2, 3 * n / 4)[0], 255, "the banner is masked");
        assert_eq!(texel(&mask, n / 2, n / 4)[0], 0, "the head is not");
    }
}
