//end-to-end checks of the render path: real Bruhl + MapMode + MapView drawn into an offscreen texture and read back. runs only where a GPU adapter is available, skips with a notice otherwise. set BRUHL_OFFSCREEN_DIR to also write each frame there as a PNG, to look at

use crate::{
    Bruhl, Camera2D, Dash, LineStyle, MapMode, MapView, OverlayArc, OverlayPoint, Overlays, Point, Projection, View, Viewport,
    map::{Area, Edge, EdgeId, Map, MapBuilder, Vertex, VertexId},
    sphere::primitives::lat_lon_to_unit,
};
use glam::{DVec3, Vec2};
use std::f64::consts::PI;
use std::{
    collections::HashMap,
    sync::{Arc, MutexGuard},
};

const SIZE: u32 = 256;
const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
const CLEAR: [u8; 4] = [0, 0, 0, 255];
const SPAN: f64 = 1.2; //the angular span every test's viewport shows, centred on lat 0 / lon 0
const VIEWS: [View; 3] = [View::Globe, View::Flat(Projection::Equirectangular), View::Flat(Projection::Mercator)];
const FILL: [f32; 4] = [0.0, 1.0, 0.0, 1.0];
const OTHER_FILL: [f32; 4] = [1.0, 0.0, 1.0, 1.0];
const HIDDEN: LineStyle = LineStyle::solid([0.0, 0.0, 0.0, 0.0], 1.0);

fn gpu(test: &str) -> Option<(wgpu::Device, wgpu::Queue)> {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
    let Ok(adapter) = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default())) else {
        eprintln!("skipping {test}: no GPU adapter available (sandboxed run or headless CI)");
        return None;
    };
    let Ok(device) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default())) else {
        eprintln!("skipping {test}: GPU device creation failed");
        return None;
    };
    Some(device)
}

//the renderer trio over one Map, viewing the middle of the map
struct Rig {
    device: wgpu::Device,
    queue: wgpu::Queue,
    core: Bruhl,
    mode: MapMode,
    view: MapView,
    _gpu_lock: MutexGuard<'static, ()>, //declared last: held until the device above has dropped
}

impl Rig {
    fn new(test: &str, map: Map) -> Option<Self> {
        let gpu_lock = super::shader_tests::lock_gpu();
        let (device, queue) = gpu(test)?;
        let mut core = Bruhl::new(&device, FORMAT);
        core.set_map(Arc::new(map));
        let view = MapView::new(&device, &core);
        Some(Self {
            device,
            queue,
            core,
            mode: MapMode::new(),
            view,
            _gpu_lock: gpu_lock,
        })
    }

    //draw one frame in the given view. name labels the PNG, when one is written
    fn draw(&mut self, name: &str, view: View, overlays: Overlays) -> Frame {
        let mut viewport = Viewport { view, ..Viewport::default() };
        viewport.set_anchor(0.0, 0.0, SPAN);
        self.draw_at(name, viewport, overlays)
    }

    //draw one frame through the given viewport, clamped to the frame's square aspect
    fn draw_at(&mut self, name: &str, mut viewport: Viewport, overlays: Overlays) -> Frame {
        viewport.clamp(1.0);
        self.view.set_viewport(viewport);
        self.core.prepare(&self.device, &self.queue);
        self.view
            .prepare(&self.core, &self.mode, &self.device, &self.queue, Vec2::splat(SIZE as f32), overlays);
        let extent = wgpu::Extent3d {
            width: SIZE,
            height: SIZE,
            depth_or_array_layers: 1,
        };
        let target = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("offscreen.target"),
            size: extent,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let readback = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("offscreen.readback"),
            size: (SIZE * SIZE * 4) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let attachment = target.create_view(&wgpu::TextureViewDescriptor::default());
        let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        {
            let mut pass = encoder
                .begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("offscreen.pass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &attachment,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                })
                .forget_lifetime();
            self.view.paint(&self.core, &mut pass);
        }
        encoder.copy_texture_to_buffer(
            target.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(SIZE * 4),
                    rows_per_image: None,
                },
            },
            extent,
        );
        self.queue.submit([encoder.finish()]);
        let slice = readback.slice(..);
        slice.map_async(wgpu::MapMode::Read, |result| result.expect("readback maps"));
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("the device finishes the frame");
        let pixels = slice.get_mapped_range().to_vec();
        if let Ok(dir) = std::env::var("BRUHL_OFFSCREEN_DIR") {
            let path = format!("{dir}/{name}.png");
            image::save_buffer(&path, &pixels, SIZE, SIZE, image::ColorType::Rgba8).expect("the PNG writes");
        }
        Frame { pixels }
    }
}

struct Frame {
    pixels: Vec<u8>,
}

impl Frame {
    fn at(&self, x: u32, y: u32) -> [u8; 4] {
        let i = ((y * SIZE + x) * 4) as usize;
        self.pixels[i..i + 4].try_into().unwrap()
    }

    fn center(&self) -> [u8; 4] {
        self.at(SIZE / 2, SIZE / 2)
    }

    //how many pixels are within a small tolerance of an opaque colour
    fn count(&self, color: [f32; 4]) -> usize {
        self.pixels.chunks_exact(4).filter(|p| is(p, color)).count()
    }

    fn is(&self, x: u32, y: u32, color: [f32; 4]) -> bool {
        is(&self.at(x, y), color)
    }
}

fn is(pixel: &[u8], color: [f32; 4]) -> bool {
    pixel.iter().zip(rgba(color)).all(|(&have, want)| (have as i32 - want as i32).abs() <= 2)
}

fn rgba(color: [f32; 4]) -> [u8; 4] {
    color.map(|c| (c * 255.0).round() as u8)
}

fn map_vertex(lat_deg: f64, lon_deg: f64, tag: u64) -> Vertex {
    Vertex {
        pos: lat_lon_to_unit(lat_deg.to_radians(), lon_deg.to_radians()),
        tag,
    }
}

fn map_edge(v0: u32, v1: u32, tag: u64) -> Edge {
    Edge {
        v0: VertexId(v0),
        v1: VertexId(v1),
        tag,
    }
}

//a lat/lon square around (0, 0), area tag 1, and the rest of the sphere, area tag 2, sharing edges tagged 100..104
fn square_on_a_sphere(half_deg: f64) -> Map {
    let h = half_deg;
    MapBuilder {
        vertices: vec![map_vertex(-h, -h, 0), map_vertex(-h, h, 1), map_vertex(h, h, 2), map_vertex(h, -h, 3)],
        edges: (0..4).map(|k| map_edge(k, (k + 1) % 4, 100 + k as u64)).collect(),
        areas: vec![
            Area {
                cycles: vec![(0..4).map(|e| (EdgeId(e), false)).collect()],
                tag: 1,
            },
            Area {
                cycles: vec![(0..4).rev().map(|e| (EdgeId(e), true)).collect()],
                tag: 2,
            },
        ],
    }
    .build()
}

fn overrides<T: Copy>(pairs: &[(u64, T)]) -> HashMap<u64, T> {
    pairs.iter().copied().collect()
}

//one meridian edge through the middle of every test viewport
fn meridian() -> Map {
    MapBuilder {
        vertices: vec![map_vertex(-20.0, 0.0, 0), map_vertex(20.0, 0.0, 1)],
        edges: vec![map_edge(0, 1, 100)],
        areas: vec![],
    }
    .build()
}

#[test]
fn an_area_fill_lands_where_area_at_says_in_every_view() {
    let map = square_on_a_sphere(8.0);
    assert_eq!(
        map.area_at(DVec3::X, 1e-4).map(|a| map.area_tag(a)),
        Some(1),
        "the viewport's centre is in the square"
    );
    let Some(mut rig) = Rig::new("an_area_fill_lands_where_area_at_says_in_every_view", map) else {
        return;
    };
    rig.mode.set_face_overrides(overrides(&[(1, FILL)]));
    rig.mode.set_arc_style(HIDDEN);
    for (i, view) in VIEWS.into_iter().enumerate() {
        let frame = rig.draw(&format!("area_fill_{i}"), view, Overlays::default());
        assert_eq!(frame.center(), rgba(FILL), "{view:?}: the square fills the middle of the frame");
        assert_ne!(frame.at(4, SIZE / 2), rgba(FILL), "{view:?}: and stops short of the frame's edge");
        let filled = frame.count(FILL);
        assert!(filled > 400 && filled < (SIZE * SIZE) as usize / 2, "{view:?}: {filled} filled pixels");
    }
}

//the outer face has a full-screen proxy: filling it covers everything but the square
#[test]
fn the_outer_face_fills_around_the_square() {
    let Some(mut rig) = Rig::new("the_outer_face_fills_around_the_square", square_on_a_sphere(8.0)) else {
        return;
    };
    rig.mode.set_face_overrides(overrides(&[(1, FILL), (2, OTHER_FILL)]));
    rig.mode.set_arc_style(HIDDEN);
    for (i, view) in VIEWS.into_iter().enumerate() {
        let frame = rig.draw(&format!("outer_face_{i}"), view, Overlays::default());
        assert_eq!(frame.center(), rgba(FILL), "{view:?}");
        assert!(
            frame.count(OTHER_FILL) > frame.count(FILL),
            "{view:?}: the outer face is the larger one on screen"
        );
    }
}

//a new Map has a new id, so everything baked from the old one is replaced with no further prompting
#[test]
fn set_map_rebakes_fills_and_edges() {
    let Some(mut rig) = Rig::new("set_map_rebakes_fills_and_edges", square_on_a_sphere(8.0)) else {
        return;
    };
    rig.mode.set_face_overrides(overrides(&[(1, FILL)]));
    for view in VIEWS {
        let small = rig.draw("rebake_small", view, Overlays::default()).count(FILL);
        rig.core.set_map(Arc::new(square_on_a_sphere(16.0)));
        let large = rig.draw("rebake_large", view, Overlays::default()).count(FILL);
        assert!(large > small * 2, "{view:?}: {small} -> {large} filled pixels");
        rig.core.set_map(Arc::new(Map::default()));
        assert_eq!(
            rig.draw("rebake_empty", view, Overlays::default()).count(FILL),
            0,
            "{view:?}: an empty map fills nothing"
        );
        rig.core.set_map(Arc::new(square_on_a_sphere(8.0)));
    }
}

#[test]
fn edges_draw_in_the_mode_colour_and_recolour_by_tag() {
    let Some(mut rig) = Rig::new("edges_draw_in_the_mode_colour_and_recolour_by_tag", square_on_a_sphere(8.0)) else {
        return;
    };
    rig.mode.set_arc_style(LineStyle::solid(FILL, 3.0));
    rig.mode.set_arc_overrides(overrides(&[(100, LineStyle::solid(OTHER_FILL, 3.0))]));
    for (i, view) in VIEWS.into_iter().enumerate() {
        let frame = rig.draw(&format!("edges_{i}"), view, Overlays::default());
        assert!(frame.count(FILL) > 40, "{view:?}: three edges in the mode's colour");
        assert!(frame.count(OTHER_FILL) > 12, "{view:?}: and the overridden one in its own");
        assert_ne!(frame.center(), rgba(FILL), "{view:?}: the middle of the square has no line through it");
    }
}

#[test]
fn points_draw_at_their_position_and_set_points_replaces_them() {
    let Some(mut rig) = Rig::new("points_draw_at_their_position_and_set_points_replaces_them", square_on_a_sphere(8.0)) else {
        return;
    };
    rig.mode.set_point_color(FILL);
    rig.mode.set_arc_style(HIDDEN);
    for view in VIEWS {
        rig.core.set_points(vec![Point {
            pos: DVec3::X,
            radius: 6.0,
            tag: 1,
        }]);
        assert_eq!(rig.draw("point", view, Overlays::default()).center(), rgba(FILL), "{view:?}");
        rig.core.set_points(vec![]);
        assert_eq!(rig.draw("no_point", view, Overlays::default()).count(FILL), 0, "{view:?}");
    }
}

#[test]
fn overlays_draw_without_touching_the_map() {
    let Some(mut rig) = Rig::new("overlays_draw_without_touching_the_map", Map::default()) else {
        return;
    };
    let arcs = [OverlayArc {
        a: lat_lon_to_unit(-0.2, 0.0),
        b: lat_lon_to_unit(0.2, 0.0),
        style: LineStyle::solid(FILL, 3.0),
    }];
    let points = [OverlayPoint {
        pos: lat_lon_to_unit(0.0, 0.3),
        color: OTHER_FILL,
        radius: 5.0,
    }];
    for (i, view) in VIEWS.into_iter().enumerate() {
        let overlays = Overlays {
            arcs: &arcs,
            points: &points,
        };
        let frame = rig.draw(&format!("overlays_{i}"), view, overlays);
        assert!(frame.count(FILL) > 10, "{view:?}: the arc overlay");
        assert!(frame.count(OTHER_FILL) > 10, "{view:?}: the point overlay");
        assert_ne!(frame.at(SIZE / 2, SIZE - 2), CLEAR, "{view:?}: the surface covers the frame");
    }
}

//a line's on-screen width is its width_px in logical pixels at any zoom and in every view, scaled by the view's pixels_per_point
#[test]
fn line_width_is_constant_on_screen_and_scales_with_pixels_per_point() {
    let Some(mut rig) = Rig::new("line_width_is_constant_on_screen_and_scales_with_pixels_per_point", meridian()) else {
        return;
    };
    //the width of the line across the middle row, in fully covered pixels
    let across = |frame: &Frame| (0..SIZE).filter(|&x| frame.is(x, SIZE / 2, FILL)).count();
    for (i, view) in VIEWS.into_iter().enumerate() {
        rig.mode.set_arc_style(LineStyle::solid(FILL, 2.0));
        let thin = across(&rig.draw(&format!("width_thin_{i}"), view, Overlays::default()));
        rig.mode.set_arc_style(LineStyle::solid(FILL, 8.0));
        let wide = across(&rig.draw(&format!("width_wide_{i}"), view, Overlays::default()));
        rig.view.set_pixels_per_point(2.0);
        let scaled = across(&rig.draw(&format!("width_scaled_{i}"), view, Overlays::default()));
        rig.view.set_pixels_per_point(1.0);
        let mut zoomed_in = Viewport { view, ..Viewport::default() };
        zoomed_in.set_anchor(0.0, 0.0, SPAN / 4.0);
        let zoomed = across(&rig.draw_at(&format!("width_zoomed_{i}"), zoomed_in, Overlays::default()));
        assert!((1..=2).contains(&thin), "{view:?}: a 2px line is about 2px wide, got {thin}");
        assert!((7..=8).contains(&wide), "{view:?}: an 8px line is about 8px wide, got {wide}");
        assert!(
            (15..=16).contains(&scaled),
            "{view:?}: at 2 pixels per point it is 16px wide, got {scaled}"
        );
        assert_eq!(zoomed, wide, "{view:?}: zooming in leaves the width alone");
    }
}

//a dashed line leaves gaps along its length, and solid restyling (no re-tessellation) fills them back in
#[test]
fn dashed_lines_leave_gaps() {
    let Some(mut rig) = Rig::new("dashed_lines_leave_gaps", meridian()) else {
        return;
    };
    //the fully covered pixels down the line's middle column
    let down = |frame: &Frame| (0..SIZE).filter(|&y| frame.is(SIZE / 2, y, FILL)).count();
    for (i, view) in VIEWS.into_iter().enumerate() {
        rig.mode.set_arc_style(LineStyle::solid(FILL, 4.0));
        let solid = down(&rig.draw(&format!("dash_solid_{i}"), view, Overlays::default()));
        rig.mode.set_arc_style(LineStyle::dashed(FILL, 4.0, Dash { on_px: 8.0, off_px: 8.0 }));
        let frame = rig.draw(&format!("dash_dashed_{i}"), view, Overlays::default());
        let dashed = down(&frame);
        let runs = (1..SIZE)
            .filter(|&y| frame.is(SIZE / 2, y, FILL) && !frame.is(SIZE / 2, y - 1, FILL))
            .count();
        assert!(solid > 100, "{view:?}: {solid}");
        assert!(
            dashed * 3 > solid && dashed * 3 < solid * 2,
            "{view:?}: half the line is gaps: {dashed} of {solid}"
        );
        assert!(runs > 5, "{view:?}: the dashes are separate runs, got {runs}");
    }
}

//the graticule draws through the line pass in every view; at the Mercator full zoom-out the window spans one whole period, and the seam meridian shows on both edges
#[test]
fn the_graticule_draws_in_every_view_and_on_both_seam_edges() {
    let Some(mut rig) = Rig::new("the_graticule_draws_in_every_view_and_on_both_seam_edges", Map::default()) else {
        return;
    };
    rig.mode.set_graticule(Some(LineStyle::solid(FILL, 2.0)));
    for (i, view) in VIEWS.into_iter().enumerate() {
        assert!(
            rig.draw(&format!("graticule_{i}"), view, Overlays::default()).count(FILL) > 500,
            "{view:?}"
        );
    }
    let whole = Viewport::flat(
        Camera2D {
            height: 100.0, //clamps to the one-period cap
            ..Camera2D::default()
        },
        Projection::Mercator,
    );
    let frame = rig.draw_at("graticule_whole_mercator", whole, Overlays::default());
    let row = SIZE / 2 + 20; //between parallels
    assert!(frame.is(0, row, FILL) && frame.is(SIZE - 1, row, FILL), "the seam meridian on both edges");
    rig.mode.set_graticule(None);
    assert_eq!(rig.draw("graticule_off", View::Globe, Overlays::default()).count(FILL), 0);
}

//an arc across the antimeridian, seen on a flat map centred on the seam, draws as one short line, with no streak back across the map
#[test]
fn a_seam_crossing_line_does_not_streak() {
    let Some(mut rig) = Rig::new("a_seam_crossing_line_does_not_streak", Map::default()) else {
        return;
    };
    let arcs = [OverlayArc {
        a: lat_lon_to_unit(0.0, PI - 0.2),
        b: lat_lon_to_unit(0.0, -(PI - 0.2)),
        style: LineStyle::solid(FILL, 4.0),
    }];
    for proj in [Projection::Equirectangular, Projection::Mercator] {
        let mut viewport = Viewport::flat(Camera2D::default(), proj);
        viewport.set_anchor(0.0, PI, SPAN);
        let overlays = Overlays { arcs: &arcs, points: &[] };
        let frame = rig.draw_at(&format!("seam_{proj:?}"), viewport, overlays);
        assert!(frame.is(SIZE / 2, SIZE / 2, FILL), "{proj:?}: the line crosses the middle");
        assert!(
            !frame.is(4, SIZE / 2, FILL) && !frame.is(SIZE - 5, SIZE / 2, FILL),
            "{proj:?}: and stops short of the frame's edges"
        );
        let drawn = frame.count(FILL);
        let expected = 0.4 / SPAN * SIZE as f64 * 4.0; //0.4 rad of a 4px line, the frame showing SPAN rad
        assert!(
            (drawn as f64) < expected * 1.3 && (drawn as f64) > expected * 0.6,
            "{proj:?}: {drawn} pixels"
        );
    }
}
