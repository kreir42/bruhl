//bruhl's maps in egui. a Scene holds what the GPU draws from: the Bruhl core, the modes, the views and the marker and label sets. it lives in egui_wgpu's callback resources, where the paint callbacks reach it, and the app reaches it through its MapScene handle. each frame the app writes what changed into the scene (with), then queues each view's callback (paint) with what that view draws this frame
use bruhl::{Labels, MapMode, Markers, OverlayArc, OverlayPoint, Overlays};
use bruhl_wgpu::{Bruhl, MapView};
use egui_wgpu::{CallbackResources, CallbackTrait, RenderState, ScreenDescriptor, wgpu};

//the retained state a scene's views draw. the app adds the modes and sets it needs and names them by their index here, in its ViewFrames
pub struct Scene {
    pub core: Bruhl,
    pub modes: Vec<MapMode>,
    pub views: Vec<MapView>,
    pub markers: Vec<Markers>,
    pub labels: Vec<Labels>,
    device: wgpu::Device, //egui's, which the views are made on
}

impl Scene {
    //a new view of the core, returning its index in views
    pub fn add_view(&mut self) -> usize {
        self.views.push(MapView::new(&self.device, &self.core));
        self.views.len() - 1
    }
}

//what one view draws this frame: the mode, the marker and label sets (indices into the scene's, in draw order: see MapView::prepare) and the overlays. a set left out drops its GPU buffers in the view and uploads whole when it comes back, so leave one out for a while rather than every other frame
#[derive(Default)]
pub struct ViewFrame {
    pub view: usize,
    pub mode: usize,
    pub markers: Vec<usize>,
    pub labels: Vec<usize>,
    pub arcs: Vec<OverlayArc>,
    pub points: Vec<OverlayPoint>,
}

impl ViewFrame {
    //a view drawing a mode alone
    pub fn new(view: usize, mode: usize) -> Self {
        ViewFrame {
            view,
            mode,
            ..ViewFrame::default()
        }
    }
}

//every live scene in egui's callback resources, by its MapScene's slot, so an app can hold several
#[derive(Default)]
struct Scenes(Vec<Option<Scene>>);

//the app's handle to its scene: owns it, and drops it with itself
pub struct MapScene {
    render_state: RenderState,
    slot: usize,
}

impl MapScene {
    //an empty scene, with a new core on egui's device drawing to its target format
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

    //the scene, to write what changed or to pick through a view. it holds egui's renderer locked, so don't call it again from inside f
    pub fn with<R>(&self, f: impl FnOnce(&mut Scene) -> R) -> R {
        let mut renderer = self.render_state.renderer.write();
        f(scene_mut(&mut renderer.callback_resources, self.slot).expect("a MapScene's scene lives as long as it does"))
    }

    //queue frame.view's paint callback over rect (logical points), within the painter's clip rect. it prepares the view at the callback's whole-pixel viewport and egui's pixels per point, then draws it. call once per view a frame, after writing the scene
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
        let overlays = Overlays {
            arcs: &frame.arcs,
            points: &frame.points,
        };
        view.prepare(
            core,
            &modes[frame.mode],
            &sets,
            &label_sets,
            device,
            queue,
            [px.width_px as u32, px.height_px as u32],
            overlays,
        );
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
