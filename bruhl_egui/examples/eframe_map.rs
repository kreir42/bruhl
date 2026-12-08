//the least eframe app drawing a bruhl map through bruhl_egui: a .bruhl file's world filling the window, with one marker and its label. drag to move the map, scroll to zoom, V to switch between the globe and the flat maps
//cargo run --release -p bruhl_egui --example eframe_map
use bruhl::{
    Color, Label, LabelPlace, LabelStyle, Labels, LineStyle, MapFile, MapMode, Marker, MarkerRef, MarkerStyle, Markers, Projection, Rect, ScreenPos,
    View, Viewport, deepest_span,
};
use bruhl_egui::{MapScene, ViewFrame};
use eframe::egui;

//world.bruhl beside this file: the nuclear exchange showcase's hand-traced world, cut down to the land_sea layer and one place (Berlin), built and baked at compile time
fn map_file() -> &'static MapFile {
    bruhl::include_map!("world.bruhl")
}

const LAND: Color = Color::rgb(0.35, 0.36, 0.33);
const SEA: Color = Color::rgb(0.11, 0.2, 0.33);
const ZOOM_PER_POINT: f64 = 0.003; //the span shrinks by e^this a logical pixel of scroll up

struct App {
    scene: MapScene,    //owns the scene in egui's renderer: the core, the mode (index 0), the view (0) and the marker and label sets (0)
    viewport: Viewport, //the camera, which the app moves and hands the view each frame
}

impl App {
    fn new(cc: &eframe::CreationContext) -> Self {
        let scene = MapScene::new(cc.wgpu_render_state.as_ref().expect("eframe runs on wgpu"));
        let file = map_file();
        let berlin = file.place("berlin").expect("the map has Berlin");
        scene.with(|scene| {
            let font = scene.core.add_font(epaint_default_fonts::UBUNTU_LIGHT.to_vec()).expect("a valid font");
            //the file's land_sea layer fills the sea's areas in its group's color and leaves the land's transparent: fill them in our own colors instead (MapMode::set_file_style would take the file's)
            let (file_colors, _) = file.area_style(Some("land_sea"));
            let colors: Vec<Color> = file_colors.iter().map(|c| if c.alpha() > 0.0 { SEA } else { LAND }).collect();
            let mut mode = MapMode::new(file.map.clone());
            mode.set_area_colors(&colors);
            mode.set_graticule(Some(LineStyle::solid(Color::WHITE.with_alpha(0.15), 0.75)));
            //a disk on one of the file's places, and its name beside it, keeping 4 logical pixels clear of it
            let mut markers = Markers::new();
            let marker = markers.add(Marker::new(berlin.pos(), MarkerStyle::disk(Color::rgb(1.0, 0.8, 0.2), 5.0)));
            let [beside, ..] = LabelPlace::around(4.0);
            let mut labels = Labels::new();
            labels.add(Label {
                attached: Some(MarkerRef::new(&markers, marker)),
                offset: beside.offset,
                align: beside.align,
                ..Label::new(
                    berlin.pos(),
                    "Berlin",
                    LabelStyle::new(font, 16.0, Color::WHITE).with_halo(Color::BLACK, 2.0),
                )
            });
            scene.modes.push(mode);
            scene.markers.push(markers);
            scene.labels.push(labels);
            scene.add_view();
        });
        let mut viewport = Viewport {
            min_span: deepest_span(file.map.epsilon()), //zoom in as far as the map's detail holds up
            ..Viewport::default()
        };
        viewport.set_anchor(berlin.lat, berlin.lon, 1.0); //radians of latitude across the view
        Self { scene, viewport }
    }
}

//the globe, then each flat projection in turn
fn next_view(view: View) -> View {
    match view {
        View::Globe => View::Flat(Projection::Equirectangular),
        View::Flat(Projection::Equirectangular) => View::Flat(Projection::Mercator),
        View::Flat(Projection::Mercator) => View::Flat(Projection::AzimuthalEquidistant),
        View::Flat(Projection::AzimuthalEquidistant) => View::Globe,
    }
}

//egui's points are bruhl's logical pixels
fn screen_pos(p: egui::Pos2) -> ScreenPos {
    ScreenPos::new(p.x, p.y)
}

impl eframe::App for App {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        egui::CentralPanel::default().frame(egui::Frame::NONE).show_inside(ui, |ui| {
            let (response, painter) = ui.allocate_painter(ui.available_size(), egui::Sense::drag());
            let rect = response.rect;
            let map_rect = Rect::new(screen_pos(rect.min), rect.width(), rect.height());
            //move the camera, then hand it to the view and queue the view's paint over the rect
            if response.dragged()
                && let Some(pos) = response.interact_pointer_pos()
            {
                self.viewport.drag(screen_pos(pos - response.drag_delta()), screen_pos(pos), map_rect);
            }
            let scroll = ui.input(|i| i.smooth_scroll_delta.y) as f64;
            if scroll != 0.0
                && let Some(hover) = response.hover_pos()
            {
                self.viewport.zoom((-scroll * ZOOM_PER_POINT).exp(), Some(screen_pos(hover)), map_rect);
            }
            if ui.input(|i| i.key_pressed(egui::Key::V)) {
                self.viewport.set_view(next_view(self.viewport.view));
            }
            let viewport = self.viewport;
            self.scene.with(|scene| scene.views[0].set_viewport(viewport));
            let frame = ViewFrame {
                markers: vec![0],
                labels: vec![0],
                ..ViewFrame::new(0, 0)
            };
            self.scene.paint(&painter, rect, frame);
        });
    }
}

fn main() -> Result<(), eframe::Error> {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default().with_title("bruhl in egui"),
        ..Default::default()
    };
    eframe::run_native("bruhl in egui", options, Box::new(|cc| Ok(Box::new(App::new(cc)))))
}
