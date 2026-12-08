//the least app drawing a bruhl map with bruhl_wgpu on winit: a window on a .bruhl file's world, with one marker and its label. drag to move the map, scroll to zoom, V to switch between the globe and the flat maps
//cargo run --release -p bruhl_wgpu --example winit_map
use bruhl::{
    Color, Label, LabelPlace, LabelStyle, Labels, LineStyle, MapFile, MapMode, Marker, MarkerRef, MarkerStyle, Markers, ModeLayer, Projection, Rect,
    ScreenPos, View, ViewContent, Viewport, deepest_span,
};
use bruhl_wgpu::{Bruhl, MapView};
use std::sync::Arc;
use winit::{
    application::ApplicationHandler,
    event::{ElementState, MouseButton, MouseScrollDelta, WindowEvent},
    event_loop::{ActiveEventLoop, EventLoop},
    keyboard::Key,
    window::{Window, WindowId},
};

//world.bruhl beside this file: the nuclear exchange showcase's hand-traced world, cut down to the land_sea layer and one place (Berlin), built and baked at compile time
fn map_file() -> &'static MapFile {
    bruhl::include_map!("world.bruhl")
}

const LAND: Color = Color::rgb(0.35, 0.36, 0.33);
const SEA: Color = Color::rgb(0.11, 0.2, 0.33);
const ZOOM_PER_LINE: f64 = 0.15; //the span shrinks by e^this a line of scroll up
const ZOOM_PER_PX: f64 = 0.003; //and by e^this a logical pixel of a touchpad's scroll

//what bruhl draws: the core (GPU programs, fonts, icons), one mode styling the map, one view of it, and the marker and label sets the view draws over it
struct Scene {
    core: Bruhl,
    mode: MapMode,
    view: MapView,
    markers: Markers,
    labels: Labels,
    viewport: Viewport, //the camera, which the app moves and hands the view each frame
}

impl Scene {
    fn new(device: &wgpu::Device, format: wgpu::TextureFormat) -> Self {
        let mut core = Bruhl::new(device, format);
        let view = MapView::new(device, &core);
        let font = core.add_font(epaint_default_fonts::UBUNTU_LIGHT.to_vec()).expect("a valid font");
        let file = map_file();
        //the file's land_sea layer fills the sea's areas in its group's color and leaves the land's transparent: fill them in our own colors instead (MapMode::set_file_style would take the file's)
        let (file_colors, _) = file.area_style(Some("land_sea"));
        let colors: Vec<Color> = file_colors.iter().map(|c| if c.alpha() > 0.0 { SEA } else { LAND }).collect();
        let mut mode = MapMode::new(file.map.clone());
        mode.set_area_colors(&colors);
        mode.set_graticule(Some(LineStyle::solid(Color::WHITE.with_alpha(0.15), 0.75)));
        //a disk on one of the file's places, and its name beside it, keeping 4 logical pixels clear of it
        let berlin = file.place("berlin").expect("the map has Berlin");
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
        let mut viewport = Viewport {
            min_span: deepest_span(file.map.epsilon()), //zoom in as far as the map's detail holds up
            ..Viewport::default()
        };
        viewport.set_anchor(berlin.lat, berlin.lon, 1.0); //radians of latitude across the view
        Self {
            core,
            mode,
            view,
            markers,
            labels,
            viewport,
        }
    }

    //draw one frame into target, of size_px physical pixels at scale physical pixels a logical one
    fn draw(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, target: &wgpu::TextureView, size_px: [u32; 2], scale: f32) {
        self.core.prepare(device, queue);
        self.view.set_viewport(self.viewport);
        self.view.set_pixels_per_point(scale);
        let layers = [ModeLayer::new(&self.mode)]; //the one mode, under no other
        let content = ViewContent {
            markers: &[&self.markers],
            labels: &[&self.labels],
            ..ViewContent::new(&layers)
        };
        self.view.prepare(&mut self.core, device, queue, size_px, content);
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        {
            let mut pass = encoder
                .begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("winit_map"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: target,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), //the space round the globe
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                })
                .forget_lifetime(); //MapView::paint takes a 'static pass, as egui_wgpu's callbacks hand one
            self.view.paint(&self.core, &mut pass);
        }
        queue.submit([encoder.finish()]);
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

//the window and its surface, made once the event loop resumes
struct Gpu {
    window: Arc<Window>,
    surface: wgpu::Surface<'static>,
    config: wgpu::SurfaceConfiguration,
    device: wgpu::Device,
    queue: wgpu::Queue,
}

#[derive(Default)]
struct App {
    gpu: Option<(Gpu, Scene)>,
    cursor: Option<ScreenPos>, //logical pixels
    dragging: bool,
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.gpu.is_some() {
            return;
        }
        let window = Arc::new(
            event_loop
                .create_window(Window::default_attributes().with_title("bruhl on winit"))
                .expect("a window"),
        );
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
        let surface = instance.create_surface(window.clone()).expect("a surface for the window");
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            compatible_surface: Some(&surface),
            ..Default::default()
        }))
        .expect("a GPU adapter");
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default())).expect("a GPU device");
        let size = window.inner_size();
        let config = surface
            .get_default_config(&adapter, size.width.max(1), size.height.max(1))
            .expect("the adapter draws to the surface");
        surface.configure(&device, &config);
        let scene = Scene::new(&device, config.format); //bruhl draws alike to an sRGB target and a plain one
        let gpu = Gpu {
            window,
            surface,
            config,
            device,
            queue,
        };
        self.gpu = Some((gpu, scene));
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _: WindowId, event: WindowEvent) {
        let Some((gpu, scene)) = &mut self.gpu else {
            return;
        };
        let scale = gpu.window.scale_factor();
        //the view covers the window, in logical pixels as bruhl's gestures take them
        let rect = Rect::new(
            ScreenPos::default(),
            (gpu.config.width as f64 / scale) as f32,
            (gpu.config.height as f64 / scale) as f32,
        );
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(size) => {
                gpu.config.width = size.width.max(1);
                gpu.config.height = size.height.max(1);
                gpu.surface.configure(&gpu.device, &gpu.config);
                gpu.window.request_redraw();
            }
            WindowEvent::CursorMoved { position, .. } => {
                let to = ScreenPos::new((position.x / scale) as f32, (position.y / scale) as f32);
                if self.dragging
                    && let Some(from) = self.cursor
                {
                    scene.viewport.drag(from, to, rect);
                    gpu.window.request_redraw();
                }
                self.cursor = Some(to);
            }
            WindowEvent::CursorLeft { .. } => self.cursor = None,
            WindowEvent::MouseInput {
                state,
                button: MouseButton::Left,
                ..
            } => self.dragging = state == ElementState::Pressed,
            WindowEvent::MouseWheel { delta, .. } => {
                let up = match delta {
                    MouseScrollDelta::LineDelta(_, lines) => lines as f64 * ZOOM_PER_LINE,
                    MouseScrollDelta::PixelDelta(px) => px.y / scale * ZOOM_PER_PX,
                };
                scene.viewport.zoom((-up).exp(), self.cursor, rect);
                gpu.window.request_redraw();
            }
            WindowEvent::KeyboardInput { event, .. }
                if event.state == ElementState::Pressed && matches!(event.logical_key.as_ref(), Key::Character("v" | "V")) =>
            {
                scene.viewport.set_view(next_view(scene.viewport.view));
                gpu.window.request_redraw();
            }
            WindowEvent::RedrawRequested => {
                let frame = match gpu.surface.get_current_texture() {
                    wgpu::CurrentSurfaceTexture::Success(frame) | wgpu::CurrentSurfaceTexture::Suboptimal(frame) => frame,
                    wgpu::CurrentSurfaceTexture::Outdated | wgpu::CurrentSurfaceTexture::Lost => {
                        gpu.surface.configure(&gpu.device, &gpu.config);
                        gpu.window.request_redraw();
                        return;
                    }
                    _ => return, //occluded or timed out: the next event draws again
                };
                let target = frame.texture.create_view(&wgpu::TextureViewDescriptor::default());
                let size_px = [gpu.config.width, gpu.config.height];
                scene.draw(&gpu.device, &gpu.queue, &target, size_px, scale as f32);
                gpu.window.pre_present_notify();
                frame.present();
            }
            _ => {}
        }
    }
}

fn main() {
    let event_loop = EventLoop::new().expect("an event loop");
    event_loop.run_app(&mut App::default()).expect("the event loop runs");
}
