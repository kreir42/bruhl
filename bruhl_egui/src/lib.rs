//!Draws bruhl's maps in egui, through eframe's wgpu renderer.
//!
//!A [`Scene`] holds what the maps are drawn from: the [`Bruhl`] core, the [`MapMode`]s, [`MapView`]s, [`Markers`] and [`Labels`]. It lives in egui_wgpu's callback resources, where the paint callbacks reach it, and the app reaches it through its [`MapScene`] handle. Each frame the app writes what changed into the scene ([`MapScene::with`]), then queues each view's paint callback ([`MapScene::paint`]) with what that view draws this frame ([`ViewFrame`]): its modes as layers, bottom to top, its sets and its overlays.
//!
//![`Navigation`] moves a view's [`Viewport`] from egui's pointer and keys, and [`screen_pos`], [`rect`] and [`pos2`] convert between egui's positions and bruhl's, both in logical pixels.
//!
//!`examples/eframe_map.rs` is the least app drawing a map this way.

use bruhl::{Labels, MapMode, Markers, ModeLayer, OverlayLine, OverlayPoint, Rect, ScreenPos, ViewContent, Viewport};
use bruhl_wgpu::{Bruhl, MapView};
use egui_wgpu::{CallbackResources, CallbackTrait, RenderState, ScreenDescriptor, wgpu};

///What a scene's views draw from. The app adds the modes and sets it needs, and names them by their index here in its ViewFrames.
pub struct Scene {
    pub core: Bruhl,
    pub modes: Vec<MapMode>,
    pub views: Vec<MapView>,
    pub markers: Vec<Markers>,
    pub labels: Vec<Labels>,
    device: wgpu::Device, //egui's, which the views are made on
}

impl Scene {
    ///A new view of the core, returning its index in views.
    pub fn add_view(&mut self) -> usize {
        self.views.push(MapView::new(&self.device, &self.core));
        self.views.len() - 1
    }
}

///What one view draws this frame, by index into the scene's views, modes and sets, as ViewContent names them.
#[derive(Default)]
pub struct ViewFrame {
    pub view: usize,
    ///The modes drawn, bottom to top, as ViewContent::layers.
    pub layers: Vec<LayerFrame>,
    ///As ViewContent::edges_per_layer.
    pub edges_per_layer: bool,
    ///In draw order within each z: a later set over an earlier one.
    pub markers: Vec<usize>,
    ///As markers.
    pub labels: Vec<usize>,
    pub lines: Vec<OverlayLine>,
    pub points: Vec<OverlayPoint>,
}

impl ViewFrame {
    ///A view drawing a mode alone.
    pub fn new(view: usize, mode: usize) -> Self {
        ViewFrame {
            view,
            layers: vec![LayerFrame::new(mode)],
            ..ViewFrame::default()
        }
    }
}

///One layer of a view's frame: a mode by its index in the scene's modes, as ModeLayer names it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LayerFrame {
    pub mode: usize,
    ///As ModeLayer::opacity.
    pub opacity: f32,
}

impl LayerFrame {
    ///The mode, fully opaque.
    pub fn new(mode: usize) -> Self {
        LayerFrame { mode, opacity: 1.0 }
    }
}

//every live scene in egui's callback resources, by its MapScene's slot, so an app can hold several
#[derive(Default)]
struct Scenes(Vec<Option<Scene>>);

///The app's handle to its scene, which it owns: the scene is dropped with it. An app may hold several.
pub struct MapScene {
    render_state: RenderState,
    slot: usize,
}

impl MapScene {
    ///An empty scene, with a new core on egui's device drawing to its target format.
    pub fn new(render_state: &RenderState) -> Self {
        let scene = Scene {
            core: Bruhl::new(&render_state.device, render_state.target_format),
            modes: Vec::new(),
            views: Vec::new(),
            markers: Vec::new(),
            labels: Vec::new(),
            device: render_state.device.clone(),
        };
        let mut renderer = render_state.renderer.write();
        let resources = &mut renderer.callback_resources;
        if !resources.contains::<Scenes>() {
            resources.insert(Scenes::default());
        }
        let Scenes(scenes) = resources.get_mut::<Scenes>().expect("inserted above");
        let slot = match scenes.iter().position(Option::is_none) {
            Some(free) => free,
            None => {
                scenes.push(None);
                scenes.len() - 1
            }
        };
        scenes[slot] = Some(scene);
        drop(renderer);
        MapScene {
            render_state: render_state.clone(),
            slot,
        }
    }

    ///The scene, to write what changed or to pick through a view. It holds egui's renderer locked, so don't call it again from inside f.
    pub fn with<R>(&self, f: impl FnOnce(&mut Scene) -> R) -> R {
        let mut renderer = self.render_state.renderer.write();
        f(scene_mut(&mut renderer.callback_resources, self.slot).expect("a MapScene's scene lives as long as it does"))
    }

    ///Queue frame.view's paint callback over rect, within the painter's clip rect: it prepares the view at egui's pixels per point, then draws it. Call once per view a frame, after writing the scene.
    pub fn paint(&self, painter: &egui::Painter, rect: egui::Rect, frame: ViewFrame) {
        painter.add(egui_wgpu::Callback::new_paint_callback(
            rect,
            ViewCallback {
                slot: self.slot,
                rect,
                frame,
            },
        ));
    }
}

impl Drop for MapScene {
    fn drop(&mut self) {
        let mut renderer = self.render_state.renderer.write();
        if let Some(Scenes(scenes)) = renderer.callback_resources.get_mut::<Scenes>()
            && let Some(scene) = scenes.get_mut(self.slot)
        {
            *scene = None;
        }
    }
}

///How a map view's gestures move its viewport, and how fast. Navigation::default() turns them all on.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Navigation {
    ///Whether a primary-button drag that starts over the view moves the map under the cursor: it orbits the globe, pans a cylindrical map and rolls the azimuthal one.
    pub drag: bool,
    ///How far a logical pixel of scroll zooms about the cursor, as a power of e: the span shrinks by e^this a pixel of scroll up. Zero turns scrolling off.
    pub zoom_per_point: f64,
    ///How far a held arrow key moves the map, in view heights per second, so alike on screen at any zoom. Zero turns the arrows off.
    ///
    ///Held arrows move every view navigated with them on, whatever the pointer is over, so an app with several navigable views turns them off on all but one.
    pub arrow_pan: f32,
}

impl Default for Navigation {
    fn default() -> Self {
        Navigation {
            drag: true,
            zoom_per_point: 0.003,
            arrow_pan: 0.6,
        }
    }
}

const MAX_ARROW_DT: f32 = 0.1; //seconds: the longest step one frame of a held arrow key takes, so a slow frame doesn't jump

impl Navigation {
    ///Move the viewport of the view drawn over rect by this frame's input to response, the widget the view's pointer input goes to. It may cover more than rect, as for a view with insets: only gestures over rect move it.
    ///
    ///Drags and scrolls follow the pointer over rect. Held arrows move it unless an egui widget has the keyboard (a text field, or one Tab reached), and ask for the next frame, as a held key sends no input between its repeats.
    pub fn apply(&self, ui: &egui::Ui, response: &egui::Response, rect: egui::Rect, viewport: &mut Viewport) {
        let view_rect = self::rect(rect);
        let origin = ui.input(|i| i.pointer.press_origin());
        if self.drag
            && response.dragged_by(egui::PointerButton::Primary)
            && origin.is_some_and(|p| rect.contains(p))
            && let Some(to) = response.interact_pointer_pos()
        {
            viewport.drag(screen_pos(to - response.drag_delta()), screen_pos(to), view_rect);
        }
        let scroll = ui.input(|i| i.smooth_scroll_delta.y) as f64;
        if self.zoom_per_point != 0.0
            && scroll != 0.0
            && let Some(at) = response.hover_pos().or(response.interact_pointer_pos()).filter(|&p| rect.contains(p))
        {
            viewport.zoom((-scroll * self.zoom_per_point).exp(), Some(screen_pos(at)), view_rect);
        }
        if self.arrow_pan != 0.0 && !ui.ctx().egui_wants_keyboard_input() {
            let step = ui.input(|i| {
                let axis = |back, ahead| i.key_down(ahead) as i32 as f32 - i.key_down(back) as i32 as f32;
                let heading = egui::vec2(
                    axis(egui::Key::ArrowLeft, egui::Key::ArrowRight),
                    axis(egui::Key::ArrowUp, egui::Key::ArrowDown),
                );
                heading * self.arrow_pan * rect.height() * i.stable_dt.min(MAX_ARROW_DT)
            });
            if step != egui::Vec2::ZERO {
                let middle = rect.center();
                viewport.drag(screen_pos(middle), screen_pos(middle - step), view_rect); //as a drag from the middle would, the view heading the arrow's way
                ui.ctx().request_repaint();
            }
        }
    }
}

///An egui position as bruhl's: both are logical pixels.
pub fn screen_pos(p: egui::Pos2) -> ScreenPos {
    ScreenPos::new(p.x, p.y)
}

///An egui rect as bruhl's, both in logical pixels.
pub fn rect(r: egui::Rect) -> Rect {
    Rect::new(screen_pos(r.min), r.width(), r.height())
}

///A bruhl position as egui's, such as where surface_to_screen puts a point, to pin a widget there.
pub fn pos2(p: ScreenPos) -> egui::Pos2 {
    egui::pos2(p.x, p.y)
}

fn scene_mut(resources: &mut CallbackResources, slot: usize) -> Option<&mut Scene> {
    resources.get_mut::<Scenes>()?.0.get_mut(slot)?.as_mut()
}

//one view's paint callback this frame
struct ViewCallback {
    slot: usize,
    rect: egui::Rect, //where the view draws, logical points
    frame: ViewFrame,
}

impl CallbackTrait for ViewCallback {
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
        let Some(Scene {
            core,
            modes,
            views,
            markers,
            labels,
            ..
        }) = scene_mut(callback_resources, self.slot)
        else {
            return Vec::new(); //the scene was dropped after this frame queued its views
        };
        let frame = &self.frame;
        core.prepare(device, queue); //a no-op after the frame's first view
        let view = &mut views[frame.view];
        view.set_pixels_per_point(screen_descriptor.pixels_per_point);
        let sets: Vec<&Markers> = frame.markers.iter().map(|&i| &markers[i]).collect();
        let label_sets: Vec<&Labels> = frame.labels.iter().map(|&i| &labels[i]).collect();
        let layers: Vec<ModeLayer> = frame
            .layers
            .iter()
            .map(|l| ModeLayer {
                mode: &modes[l.mode],
                opacity: l.opacity,
            })
            .collect();
        let content = ViewContent {
            layers: &layers,
            edges_per_layer: frame.edges_per_layer,
            markers: &sets,
            labels: &label_sets,
            lines: &frame.lines,
            points: &frame.points,
        };
        view.prepare(core, device, queue, [px.width_px as u32, px.height_px as u32], content);
        Vec::new()
    }

    fn paint(&self, _info: egui::PaintCallbackInfo, render_pass: &mut wgpu::RenderPass<'static>, callback_resources: &CallbackResources) {
        if let Some(Scenes(scenes)) = callback_resources.get::<Scenes>()
            && let Some(Some(scene)) = scenes.get(self.slot)
        {
            scene.views[self.frame.view].paint(&scene.core, render_pass);
        }
    }
}
