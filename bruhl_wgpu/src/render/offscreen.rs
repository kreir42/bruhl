use crate::{
    map::{Point, Rect, ScreenPos},
    pick::screen_pos,
    sphere::primitives::{dvec, to_point, to_points},
};
//end-to-end checks of the render path: real Bruhl + MapMode + MapView drawn into an offscreen texture and read back. runs only where a GPU adapter is available, skips with a notice otherwise. set BRUHL_OFFSCREEN_DIR to also write each frame there as a PNG, to look at

use crate::{
    AreaLabel, AreaLabelStyle, AreaPattern, BackgroundFrame, Bruhl, Camera2D, Collision, Color, Dash, DecodedImage, FontId, LABEL_Z, Label,
    LabelStyle, Labels, LineStyle, MARKER_Z, MapMode, MapView, Marker, MarkerRef, MarkerSize, MarkerStyle, Markers, ModeLayer, OverlayLine,
    OverlayPoint, Pattern, Projection, Rotation, View, ViewContent, Viewport,
    map::{Area, AreaId, Background, BorderClass, DEFAULT_EPSILON, Edge, EdgeId, ImagePlacement, ImageProjection, Map, MapBuilder, Vertex, VertexId},
    render::flat::MERCATOR_Y_MAX,
    sphere::primitives::lat_lon_to_unit,
};
use glam::{DVec3, Vec2};
use std::f64::consts::PI;
use std::sync::{Arc, MutexGuard};
use std::time::Duration;
use web_time::Instant;

const SIZE: u32 = 256;
const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
const CLEAR: [u8; 4] = [0, 0, 0, 255];
const SPAN: f64 = 1.2; //the angular span every test's viewport shows, centered on lat 0 / lon 0
const VIEWS: [View; 4] = [
    View::Globe,
    View::Flat(Projection::Equirectangular),
    View::Flat(Projection::Mercator),
    View::Flat(Projection::AzimuthalEquidistant),
];
const FILL: Color = Color::rgb(0.0, 1.0, 0.0);
const FRAME_RECT: Rect = Rect::new(ScreenPos::new(0.0, 0.0), SIZE as f32, SIZE as f32); //the frame in logical pixels, at a pixels per point of 1
const OTHER_FILL: Color = Color::rgb(1.0, 0.0, 1.0);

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

//one frame's overlays, which a draw hands its view
#[derive(Clone, Copy, Default)]
struct Overlays<'a> {
    lines: &'a [OverlayLine],
    points: &'a [OverlayPoint],
}

//the renderer trio over one Map, viewing the middle of the map, plus a second view of it sharing the mode, and the marker sets each view is handed (by index into markers, in draw order)
struct Rig {
    device: wgpu::Device,
    queue: wgpu::Queue,
    format: wgpu::TextureFormat, //the target's, which the core's pipelines draw to
    core: Bruhl,
    mode: MapMode,
    views: [MapView; 2],
    markers: Vec<Markers>,
    shown: [Vec<usize>; 2],
    labels: Vec<Labels>,                //every view draws every label set
    _gpu_lock: MutexGuard<'static, ()>, //declared last: held until the device above has dropped
}

impl Rig {
    fn new(test: &str, map: Map) -> Option<Self> {
        Self::with_format(test, map, FORMAT)
    }

    fn with_format(test: &str, map: Map, format: wgpu::TextureFormat) -> Option<Self> {
        let gpu_lock = super::shader_tests::lock_gpu();
        let (device, queue) = gpu(test)?;
        let core = Bruhl::new(&device, format);
        let views = [MapView::new(&device, &core), MapView::new(&device, &core)];
        Some(Self {
            device,
            queue,
            format,
            core,
            mode: MapMode::new(Arc::new(map)),
            views,
            markers: Vec::new(),
            shown: [Vec::new(), Vec::new()],
            labels: Vec::new(),
            _gpu_lock: gpu_lock,
        })
    }

    //draw one frame in the given view. name labels the PNG, when one is written
    fn draw(&mut self, name: &str, view: View, overlays: Overlays) -> Frame {
        self.draw_on(0, name, view, overlays)
    }

    //draw one frame through the first or second MapView
    fn draw_on(&mut self, which: usize, name: &str, view: View, overlays: Overlays) -> Frame {
        let mut viewport = Viewport { view, ..Viewport::default() };
        viewport.set_anchor(0.0, 0.0, SPAN);
        self.render(which, name, viewport, overlays)
    }

    //draw one frame through the given viewport, clamped to the frame's square aspect
    fn draw_at(&mut self, name: &str, viewport: Viewport, overlays: Overlays) -> Frame {
        self.render(0, name, viewport, overlays)
    }

    //a new marker set, shown on every view after the sets already shown
    fn add_markers(&mut self) -> usize {
        self.markers.push(Markers::new());
        let i = self.markers.len() - 1;
        for shown in &mut self.shown {
            shown.push(i);
        }
        i
    }

    fn render(&mut self, which: usize, name: &str, viewport: Viewport, overlays: Overlays) -> Frame {
        self.prepare(which, viewport, overlays, None);
        self.paint(which, name)
    }

    //prepare the first or second MapView, under mode, or the rig's own one if None
    fn prepare(&mut self, which: usize, viewport: Viewport, overlays: Overlays, mode: Option<&MapMode>) {
        let mode = mode.unwrap_or(&self.mode);
        let layers = [ModeLayer::new(mode)];
        prepare_view(
            &mut self.core,
            &self.device,
            &self.queue,
            &mut self.views[which],
            viewport,
            ViewContent {
                markers: &self.shown[which].iter().map(|&i| &self.markers[i]).collect::<Vec<_>>(),
                labels: &self.labels.iter().collect::<Vec<_>>(),
                lines: overlays.lines,
                points: overlays.points,
                ..ViewContent::new(&layers)
            },
        );
    }

    //paint what the first or second MapView last prepared, and read it back
    fn paint(&self, which: usize, name: &str) -> Frame {
        let view = &self.views[which];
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
            format: self.format,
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
            view.paint(&self.core, &mut pass);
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

//prepare view through viewport, clamped to the frame's square aspect, with content
fn prepare_view(core: &mut Bruhl, device: &wgpu::Device, queue: &wgpu::Queue, view: &mut MapView, mut viewport: Viewport, content: ViewContent) {
    viewport.clamp(1.0);
    view.set_viewport(viewport);
    core.prepare(device, queue);
    view.prepare(core, device, queue, [SIZE; 2], content);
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

    //how many pixels are within a small tolerance of an opaque color
    fn count(&self, color: Color) -> usize {
        self.pixels.as_chunks::<4>().0.iter().filter(|p| is(*p, color)).count()
    }

    fn is(&self, x: u32, y: u32, color: Color) -> bool {
        is(&self.at(x, y), color)
    }
}

fn is(pixel: &[u8], color: Color) -> bool {
    pixel
        .iter()
        .zip(color.to_rgba8())
        .all(|(&have, want)| (have as i32 - want as i32).abs() <= 2)
}

fn map_vertex(lat_deg: f64, lon_deg: f64, tag: u64) -> Vertex {
    Vertex {
        pos: to_point(lat_lon_to_unit(lat_deg.to_radians(), lon_deg.to_radians())),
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
    square_around_lon(0.0, half_deg)
}

//the same square around (0, lon_deg)
fn square_around_lon(lon_deg: f64, half_deg: f64) -> Map {
    square_around(0.0, lon_deg, half_deg)
}

//the same square around (lat_deg, lon_deg), at a minimum feature size it keeps to
fn square_around(lat_deg: f64, lon_deg: f64, half_deg: f64) -> Map {
    let (h, la, l) = (half_deg, lat_deg, lon_deg);
    MapBuilder {
        epsilon: DEFAULT_EPSILON.min(h.to_radians() / 2.0),
        vertices: vec![
            map_vertex(la - h, l - h, 0),
            map_vertex(la - h, l + h, 1),
            map_vertex(la + h, l + h, 2),
            map_vertex(la + h, l - h, 3),
        ],
        edges: (0..4).map(|k| map_edge(k, (k + 1) % 4, 100 + k as u64)).collect(),
        areas: vec![
            Area {
                cycles: vec![(0..4).map(|e| (EdgeId(e), false)).collect()],
                tag: 1,
                id: None,
            },
            Area {
                cycles: vec![(0..4).rev().map(|e| (EdgeId(e), true)).collect()],
                tag: 2,
                id: None,
            },
        ],
    }
    .build()
}

//every border class in one style, or hidden
fn style_all_edges(mode: &mut MapMode, style: Option<LineStyle>) {
    for class in BorderClass::ALL {
        mode.set_border_style(class, style);
    }
}

//the square's sides by EdgeId, as seen in an unrotated frame: 0 south, 1 east, 2 north, 3 west. whether the color shows on the frame's middle column or row on that side of the center
fn side_shows(frame: &Frame, edge: u32, color: Color) -> bool {
    let half = SIZE / 2;
    let (lower, upper) = (0..half - 4, half + 4..SIZE);
    match edge {
        0 => upper.clone().any(|y| frame.is(half, y, color)),
        1 => upper.clone().any(|x| frame.is(x, half, color)),
        2 => lower.clone().any(|y| frame.is(half, y, color)),
        _ => lower.clone().any(|x| frame.is(x, half, color)),
    }
}

//one meridian edge through the middle of every test viewport
fn meridian() -> Map {
    MapBuilder {
        vertices: vec![map_vertex(-20.0, 0.0, 0), map_vertex(20.0, 0.0, 1)],
        edges: vec![map_edge(0, 1, 100)],
        areas: vec![],
        ..MapBuilder::default()
    }
    .build()
}

#[test]
fn an_area_fill_lands_where_area_at_says_in_every_view() {
    let map = square_on_a_sphere(8.0);
    assert_eq!(
        map.area_at(Point::from_lat_lon(0.0, 0.0), 1e-4).map(|a| map.area_tag(a)),
        Some(1),
        "the viewport's center is in the square"
    );
    let Some(mut rig) = Rig::new("an_area_fill_lands_where_area_at_says_in_every_view", map) else {
        return;
    };
    rig.mode.set_area_color(AreaId(0), FILL);
    style_all_edges(&mut rig.mode, None);
    for (i, view) in VIEWS.into_iter().enumerate() {
        let frame = rig.draw(&format!("area_fill_{i}"), view, Overlays::default());
        assert_eq!(frame.center(), FILL.to_rgba8(), "{view:?}: the square fills the middle of the frame");
        assert_ne!(frame.at(4, SIZE / 2), FILL.to_rgba8(), "{view:?}: and stops short of the frame's edge");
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
    rig.mode.set_area_colors(&[FILL, OTHER_FILL]);
    style_all_edges(&mut rig.mode, None);
    for (i, view) in VIEWS.into_iter().enumerate() {
        let frame = rig.draw(&format!("outer_face_{i}"), view, Overlays::default());
        assert_eq!(frame.center(), FILL.to_rgba8(), "{view:?}");
        assert!(
            frame.count(OTHER_FILL) > frame.count(FILL),
            "{view:?}: the outer face is the larger one on screen"
        );
    }
}

//a lat/lon square around (0, 0) cut along the equator and the prime meridian into four quadrant areas (tags 1..=4), with the rest of the sphere as tag 5
fn quadrants(half_deg: f64) -> Map {
    let h = half_deg;
    let grid = [-h, 0.0, h];
    let vertices = (0..9).map(|k| map_vertex(grid[k / 3], grid[k % 3], k as u64)).collect();
    let v = |lat: usize, lon: usize| (lat * 3 + lon) as u32;
    let mut edges = Vec::new();
    for i in 0..3 {
        for j in 0..2 {
            edges.push(map_edge(v(i, j), v(i, j + 1), edges.len() as u64));
            edges.push(map_edge(v(j, i), v(j + 1, i), edges.len() as u64));
        }
    }
    //a ring of grid vertices, as the edges joining them in turn
    let ring = |corners: &[(usize, usize)]| {
        let cycle = (0..corners.len())
            .map(|k| {
                let (a, b) = (corners[k], corners[(k + 1) % corners.len()]);
                let (a, b) = (v(a.0, a.1), v(b.0, b.1));
                let e = edges
                    .iter()
                    .position(|e: &Edge| (e.v0.0, e.v1.0) == (a, b) || (e.v0.0, e.v1.0) == (b, a))
                    .unwrap();
                (EdgeId(e as u32), edges[e].v0.0 != a)
            })
            .collect();
        vec![cycle]
    };
    let mut areas: Vec<Area> = [(0, 0), (0, 1), (1, 0), (1, 1)]
        .into_iter()
        .zip(1..)
        .map(|((i, j), tag)| Area {
            cycles: ring(&[(i, j), (i, j + 1), (i + 1, j + 1), (i + 1, j)]),
            tag,
            id: None,
        })
        .collect();
    areas.push(Area {
        cycles: ring(&[(0, 0), (1, 0), (2, 0), (2, 1), (2, 2), (1, 2), (0, 2), (0, 1)]),
        tag: 5,
        id: None,
    });
    MapBuilder {
        vertices,
        edges,
        areas,
        ..MapBuilder::default()
    }
    .build()
}

//a pixel center on an edge two areas share falls in exactly one of them, so with the border hidden no seam of the globe shows between the two fills, wherever the pixel grid lands against the edge
#[test]
fn no_seam_shows_between_neighboring_fills() {
    let Some(mut rig) = Rig::new("no_seam_shows_between_neighboring_fills", quadrants(20.0)) else {
        return;
    };
    rig.mode.set_area_colors(&[FILL; 4]);
    style_all_edges(&mut rig.mode, None);
    let pixel = SPAN / SIZE as f64;
    let steps = 4;
    let mut failures = Vec::new();
    for (i, view) in VIEWS.into_iter().enumerate() {
        for k in 0..=steps {
            let nudge = pixel * k as f64 / steps as f64;
            let mut viewport = Viewport { view, ..Viewport::default() };
            viewport.set_anchor(nudge, nudge, SPAN);
            let frame = rig.draw_at(&format!("no_seam_{i}_{k}"), viewport, Overlays::default());
            let middle = SIZE * 3 / 8..SIZE * 5 / 8;
            let gaps: Vec<(u32, u32)> = middle
                .clone()
                .flat_map(|y| middle.clone().map(move |x| (x, y)))
                .filter(|&(x, y)| !frame.is(x, y, FILL))
                .collect();
            if !gaps.is_empty() {
                failures.push(format!("{view:?} nudged {k}/{steps} px: unfilled pixels {gaps:?}"));
            }
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

//a partition of the whole sphere into step_deg lat/lon cells between ±(90 - step_deg), with a cap round each pole, every edge shared by two areas
fn lat_lon_grid(step_deg: u32) -> Map {
    let (rows, cols) = (180 / step_deg - 2, 360 / step_deg);
    let vertex = |r: u32, c: u32| r * cols + c % cols;
    let vertices = (0..=rows)
        .flat_map(|r| (0..cols).map(move |c| (r, c)))
        .map(|(r, c)| map_vertex(((r + 1) * step_deg) as f64 - 90.0, (c * step_deg) as f64 - 180.0, vertex(r, c) as u64))
        .collect();
    let eastward = |r: u32, c: u32| EdgeId(r * 2 * cols + c % cols); //along row r's line, leaving column c
    let northward = |r: u32, c: u32| EdgeId(r * 2 * cols + cols + c % cols); //up column c's line, leaving row r
    let mut edges = Vec::new();
    for r in 0..=rows {
        edges.extend((0..cols).map(|c| map_edge(vertex(r, c), vertex(r, c + 1), eastward(r, c).0 as u64)));
        if r < rows {
            edges.extend((0..cols).map(|c| map_edge(vertex(r, c), vertex(r + 1, c), northward(r, c).0 as u64)));
        }
    }
    let areas = (0..rows)
        .flat_map(|r| (0..cols).map(move |c| (r, c)))
        .map(|(r, c)| {
            vec![vec![
                (eastward(r, c), false),
                (northward(r, c + 1), false),
                (eastward(r + 1, c), true),
                (northward(r, c), true),
            ]]
        })
        .chain([
            vec![(0..cols).rev().map(|c| (eastward(0, c), true)).collect()],
            vec![(0..cols).map(|c| (eastward(rows, c), false)).collect()],
        ])
        .zip(0..)
        .map(|(cycles, tag)| Area { cycles, tag, id: None })
        .collect();
    MapBuilder {
        vertices,
        edges,
        areas,
        ..MapBuilder::default()
    }
    .build()
}

//on the globe every pixel of the sphere falls in exactly one of a grid's cells, out to the limb: the silhouette proxy leaves no gap, and each pixel resolves to one area, so a translucent fill blends there once
#[test]
fn a_filled_partition_covers_the_whole_globe() {
    const HALF: Color = Color::rgba(0.0, 1.0, 0.0, 0.5);
    let mut failures = Vec::new();
    for step_deg in [60, 30, 10, 5] {
        let map = lat_lon_grid(step_deg);
        let areas = map.area_count();
        let Some(mut rig) = Rig::new("a_filled_partition_covers_the_whole_globe", map) else {
            return;
        };
        style_all_edges(&mut rig.mode, None);
        for (k, (lat, lon, span)) in [(0.0, 0.0, 2.5), (1.0, 0.3, 2.5), (-0.4, 2.0, 1.2), (1.4, -1.0, 0.6), (0.3, 0.7, 4.0)]
            .into_iter()
            .enumerate()
        {
            let mut viewport = Viewport::default();
            viewport.set_anchor(lat, lon, span);
            rig.mode.set_area_colors(&vec![Color::TRANSPARENT; areas]);
            let sphere = rig.draw_at(&format!("partition_{step_deg}_bare_{k}"), viewport, Overlays::default());
            rig.mode.set_area_colors(&vec![FILL; areas]);
            let filled = rig.draw_at(&format!("partition_{step_deg}_filled_{k}"), viewport, Overlays::default());
            rig.mode.set_area_colors(&vec![HALF; areas]);
            let half = rig.draw_at(&format!("partition_{step_deg}_half_{k}"), viewport, Overlays::default());
            let on_sphere = (0..SIZE)
                .flat_map(|y| (0..SIZE).map(move |x| (x, y)))
                .filter(|&(x, y)| sphere.at(x, y) != CLEAR);
            let gaps = on_sphere.clone().filter(|&(x, y)| !filled.is(x, y, FILL)).count();
            //premultiplied blending: half the fill over half the bare sphere, once
            let blended_once = |x, y| {
                let (bare, got) = (sphere.at(x, y), half.at(x, y));
                (0..3).all(|c| ((bare[c] as f32 * 0.5 + HALF.to_array()[c] * 127.5) - got[c] as f32).abs() <= 2.0)
            };
            let doubled = on_sphere.filter(|&(x, y)| filled.is(x, y, FILL) && !blended_once(x, y)).count();
            if gaps > 0 || doubled > 0 {
                failures.push(format!(
                    "{step_deg} degree cells anchored at ({lat}, {lon}, span {span}): {gaps} pixels of the sphere unfilled, {doubled} not blended exactly once"
                ));
            }
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

//the rig's square (lon -8 to 8) under a second layer's square over its eastern half and on east (lon 0 to 16), each filled in its square alone, with the given styles and opacity, prepared on the first view and drawn
fn draw_two_layers(rig: &mut Rig, upper: &MapMode, opacity: f32, edges_per_layer: bool, view: View, name: &str) -> (Frame, Viewport) {
    let mut viewport = Viewport { view, ..Viewport::default() };
    viewport.set_anchor(0.0, 0.0, SPAN);
    viewport.clamp(1.0);
    let layers = [ModeLayer::new(&rig.mode), ModeLayer { mode: upper, opacity }];
    let content = ViewContent {
        edges_per_layer,
        ..ViewContent::new(&layers)
    };
    prepare_view(&mut rig.core, &rig.device, &rig.queue, &mut rig.views[0], viewport, content);
    (rig.paint(0, name), viewport)
}

//where (0, lon_deg) draws
fn on_equator(lon_deg: f64, viewport: &Viewport) -> ScreenPos {
    crate::surface_to_screen(Point::from_lat_lon(0.0, lon_deg.to_radians()), FRAME_RECT, viewport).expect("in view")
}

fn pixel(frame: &Frame, at: ScreenPos) -> [u8; 4] {
    frame.at(at.x as u32, at.y as u32)
}

//an upper layer's translucent fill blends over the lower layer's in every view, scaled by its opacity and gone at 0, while where it has no fill the lower layer shows as drawn alone; the surface under them is the bottom mode's, whatever the upper mode's background color
#[test]
fn an_upper_layer_blends_over_the_lower_in_every_view() {
    let Some(mut rig) = Rig::new("an_upper_layer_blends_over_the_lower_in_every_view", square_on_a_sphere(8.0)) else {
        return;
    };
    let mut upper = MapMode::new(Arc::new(square_around_lon(8.0, 8.0)));
    style_all_edges(&mut rig.mode, None);
    style_all_edges(&mut upper, None);
    rig.mode.set_area_color(AreaId(0), FILL);
    upper.set_area_color(AreaId(0), Color::rgba(1.0, 0.0, 0.0, 0.5));
    upper.set_background_color(OTHER_FILL);
    for view in VIEWS {
        let alone = rig.draw(&format!("layers_alone_{view:?}"), view, Overlays::default());
        let (both, viewport) = draw_two_layers(&mut rig, &upper, 1.0, false, view, &format!("layers_both_{view:?}"));
        let (overlap, lower_only, outside) = (on_equator(4.0, &viewport), on_equator(-4.0, &viewport), on_equator(-20.0, &viewport));
        let near = |have: [u8; 4], want: [i32; 4]| have.iter().zip(want).all(|(&h, w)| (h as i32 - w).abs() <= 2);
        assert!(
            near(pixel(&both, overlap), [128, 128, 0, 255]),
            "{view:?}: {:?} where both fill",
            pixel(&both, overlap)
        );
        assert_eq!(pixel(&both, lower_only), FILL.to_rgba8(), "{view:?}: the lower layer alone");
        assert_eq!(pixel(&both, outside), pixel(&alone, outside), "{view:?}: the bottom mode's surface");
        let (faded, _) = draw_two_layers(&mut rig, &upper, 0.5, false, view, &format!("layers_faded_{view:?}"));
        assert!(
            near(pixel(&faded, overlap), [64, 191, 0, 255]),
            "{view:?}: {:?} at half opacity",
            pixel(&faded, overlap)
        );
        let (gone, _) = draw_two_layers(&mut rig, &upper, 0.0, false, view, &format!("layers_gone_{view:?}"));
        assert_eq!(pixel(&gone, overlap), FILL.to_rgba8(), "{view:?}: at no opacity");
    }
}

//the lower layer's edges draw over every layer's fills by default, and under the upper layer's fills when each layer's edges draw with its own
#[test]
fn edges_draw_over_all_fills_or_with_their_own_layer() {
    let Some(mut rig) = Rig::new("edges_draw_over_all_fills_or_with_their_own_layer", square_on_a_sphere(8.0)) else {
        return;
    };
    const EDGE: Color = Color::rgb(0.0, 0.0, 1.0);
    let mut upper = MapMode::new(Arc::new(square_around_lon(8.0, 8.0)));
    style_all_edges(&mut rig.mode, Some(LineStyle::solid(EDGE, 3.0)));
    style_all_edges(&mut upper, None);
    upper.set_area_color(AreaId(0), OTHER_FILL);
    let (over, _) = draw_two_layers(&mut rig, &upper, 1.0, false, View::Globe, "edges_over_fills");
    assert!(side_shows(&over, 1, EDGE), "the lower layer's east edge, over the upper fill");
    let (under, _) = draw_two_layers(&mut rig, &upper, 1.0, true, View::Globe, "edges_per_layer");
    assert!(!side_shows(&under, 1, EDGE), "the lower layer's east edge, under the upper fill");
    assert!(side_shows(&under, 3, EDGE), "its west edge, which no upper fill covers");
}

//a pick names the layer of its area or edge: the topmost layer drawing an area there, else the bottom one, and the nearest edge of any layer; areas_at names every layer's area; an override lands on its own layer alone; and a layer left out is neither drawn nor picked, and draws again as it was when handed back
#[test]
fn layers_pick_and_override_on_their_own() {
    let Some(mut rig) = Rig::new("layers_pick_and_override_on_their_own", square_on_a_sphere(8.0)) else {
        return;
    };
    let mut upper = MapMode::new(Arc::new(square_around_lon(8.0, 8.0)));
    style_all_edges(&mut rig.mode, None);
    style_all_edges(&mut upper, None);
    rig.mode.set_area_color(AreaId(0), FILL);
    upper.set_area_color(AreaId(0), Color::rgba(1.0, 0.0, 0.0, 0.5));
    let (_, viewport) = draw_two_layers(&mut rig, &upper, 1.0, false, View::Globe, "layers_pick");
    let (overlap, lower_only) = (on_equator(4.0, &viewport), on_equator(-4.0, &viewport));
    let target = |rig: &Rig, at| {
        rig.views[0]
            .pick(at, FRAME_RECT, &rig.markers, crate::PickOptions::default())
            .map(|h| h.target)
    };
    let area = |layer, a| Some(crate::HitTarget::Area { layer, id: AreaId(a) });
    assert_eq!(target(&rig, overlap), area(1, 0), "the upper layer's fill");
    assert_eq!(target(&rig, lower_only), area(0, 0), "the upper layer's area there is unfilled");
    let point = |lon: f64| Point::from_lat_lon(0.0, lon.to_radians());
    assert_eq!(rig.views[0].areas_at(point(4.0)), [Some(AreaId(0)), Some(AreaId(0))]);
    assert_eq!(rig.views[0].areas_at(point(-4.0)), [Some(AreaId(0)), Some(AreaId(1))]);
    assert_eq!(rig.views[0].map(1).map(|m| m.id()), Some(upper.map().id()));
    //the upper layer's west edge (lon 0) is picked as its own, and the lower layer's east one (lon 8) as the lower's
    upper.set_edge_style(EdgeId(3), Some(LineStyle::solid(Color::WHITE, 2.0)));
    rig.mode.set_edge_style(EdgeId(1), Some(LineStyle::solid(Color::WHITE, 2.0)));
    let (_, viewport) = draw_two_layers(&mut rig, &upper, 1.0, false, View::Globe, "layers_pick_edges");
    let edge = |layer, e| Some(crate::HitTarget::Edge { layer, id: EdgeId(e) });
    assert_eq!(target(&rig, on_equator(0.3, &viewport)), edge(1, 3));
    assert_eq!(target(&rig, on_equator(7.7, &viewport)), edge(0, 1));
    //an override on the upper layer, set before it is drawn again, lands there alone
    rig.views[0].set_area_override(1, AreaId(0), Some(OTHER_FILL));
    let (lit, _) = draw_two_layers(&mut rig, &upper, 1.0, false, View::Globe, "layers_override");
    assert_eq!(pixel(&lit, overlap), OTHER_FILL.to_rgba8());
    assert_eq!(pixel(&lit, lower_only), FILL.to_rgba8(), "the lower layer's area 0 isn't lit");
    //the upper layer left out, then handed back
    let alone = rig.draw("layers_left_out", View::Globe, Overlays::default());
    assert_eq!(pixel(&alone, overlap), FILL.to_rgba8());
    assert_eq!(target(&rig, overlap), area(0, 0));
    assert_eq!(rig.views[0].areas_at(point(4.0)), [Some(AreaId(0))]);
    assert!(rig.views[0].map(1).is_none());
    let (back, _) = draw_two_layers(&mut rig, &upper, 1.0, false, View::Globe, "layers_back");
    assert_eq!(pixel(&back, overlap), OTHER_FILL.to_rgba8(), "with its override");
}

//two layers styling one map share its fill grid
#[test]
fn two_layers_of_one_map_share_its_grid() {
    let Some(mut rig) = Rig::new("two_layers_of_one_map_share_its_grid", square_on_a_sphere(8.0)) else {
        return;
    };
    let mut upper = MapMode::new(rig.mode.map().clone());
    style_all_edges(&mut upper, None);
    upper.set_area_pattern(AreaId(0), Some(AreaPattern::new(Pattern::Stripes, OTHER_FILL)));
    rig.mode.set_area_color(AreaId(0), FILL);
    let (frame, _) = draw_two_layers(&mut rig, &upper, 1.0, false, View::Globe, "layers_one_map");
    assert_eq!(rig.core.baked_grid_count(), 1);
    assert!(
        frame.count(FILL) > 200 && frame.count(OTHER_FILL) > 200,
        "the fill under the other layer's stripes"
    );
}

//two views draw two modes of two maps in the same frame, both prepared before either paints: each draws its own map's fill grid. the grid of a map no longer drawn is dropped once the map is
#[test]
fn two_maps_draw_in_one_frame() {
    let Some(mut rig) = Rig::new("two_maps_draw_in_one_frame", square_on_a_sphere(8.0)) else {
        return;
    };
    let mut large = MapMode::new(Arc::new(square_on_a_sphere(16.0)));
    for mode in [&mut rig.mode, &mut large] {
        style_all_edges(mode, None);
        mode.set_area_color(AreaId(0), FILL);
    }
    let mut viewport = Viewport::default();
    viewport.set_anchor(0.0, 0.0, SPAN);
    for view in VIEWS {
        viewport.view = view;
        rig.prepare(0, viewport, Overlays::default(), None);
        rig.prepare(1, viewport, Overlays::default(), Some(&large));
        let small_px = rig.paint(0, "two_maps_small").count(FILL);
        let large_px = rig.paint(1, "two_maps_large").count(FILL);
        assert!(
            small_px > 400 && large_px > small_px * 2,
            "{view:?}: {small_px} and {large_px} filled pixels"
        );
        assert_eq!(rig.core.baked_grid_count(), 2, "{view:?}: one grid per map");
    }
    drop(large);
    rig.draw_on(1, "two_maps_one_left", View::Globe, Overlays::default());
    assert_eq!(rig.core.baked_grid_count(), 2, "the view held the large map until it drew another");
    rig.draw_on(1, "two_maps_one_left", View::Globe, Overlays::default());
    assert_eq!(rig.core.baked_grid_count(), 1, "the large map's grid went with the map");
}

//a pause between frames, however long, doesn't age the grids on screen: two views' maps both keep theirs through one, with the core prepared before each view as bruhl_egui does. a map put away while frames go on loses its grid
#[test]
fn a_pause_between_frames_keeps_the_grids_on_screen() {
    let Some(mut rig) = Rig::new("a_pause_between_frames_keeps_the_grids_on_screen", square_on_a_sphere(8.0)) else {
        return;
    };
    let other = MapMode::new(Arc::new(square_on_a_sphere(16.0)));
    //the rig's own prepares run on the real clock, so each of these is a gap of about an hour
    let pause = |rig: &mut Rig| rig.core.drop_idle_grids(Instant::now() + Duration::from_secs(3600));
    rig.prepare(0, Viewport::default(), Overlays::default(), None);
    rig.prepare(1, Viewport::default(), Overlays::default(), Some(&other));
    pause(&mut rig);
    assert_eq!(rig.core.baked_grid_count(), 2, "as the first view's frame begins");
    rig.prepare(0, Viewport::default(), Overlays::default(), None);
    assert_eq!(rig.core.baked_grid_count(), 2, "the second view's too, drawn after the first's");
    rig.prepare(1, Viewport::default(), Overlays::default(), Some(&other));
    for frame in 0..20 {
        pause(&mut rig);
        rig.prepare(0, Viewport::default(), Overlays::default(), None);
        assert!(frame > 3 || rig.core.baked_grid_count() == 2, "put away for {frame} frames");
    }
    assert_eq!(rig.core.baked_grid_count(), 1, "the map put away for longer than GRID_IDLE");
}

//a new Map has a new id, so everything baked from the old one is replaced with no further prompting
#[test]
fn set_map_rebakes_fills_and_edges() {
    let Some(mut rig) = Rig::new("set_map_rebakes_fills_and_edges", square_on_a_sphere(8.0)) else {
        return;
    };
    rig.mode.set_area_color(AreaId(0), FILL);
    for view in VIEWS {
        let small = rig.draw("rebake_small", view, Overlays::default()).count(FILL);
        rig.mode.set_map(Arc::new(square_on_a_sphere(16.0)));
        let large = rig.draw("rebake_large", view, Overlays::default()).count(FILL);
        assert!(large > small * 2, "{view:?}: {small} -> {large} filled pixels");
        rig.mode.set_map(Arc::new(Map::default()));
        assert_eq!(
            rig.draw("rebake_empty", view, Overlays::default()).count(FILL),
            0,
            "{view:?}: an empty map fills nothing"
        );
        rig.mode.set_map(Arc::new(square_on_a_sphere(8.0)));
    }
}

#[test]
fn edges_draw_in_their_class_style_and_take_per_edge_styles() {
    let Some(mut rig) = Rig::new("edges_draw_in_their_class_style_and_take_per_edge_styles", square_on_a_sphere(8.0)) else {
        return;
    };
    style_all_edges(&mut rig.mode, Some(LineStyle::solid(FILL, 3.0)));
    rig.mode.set_edge_style(EdgeId(0), Some(LineStyle::solid(OTHER_FILL, 3.0)));
    for (i, view) in VIEWS.into_iter().enumerate() {
        let frame = rig.draw(&format!("edges_{i}"), view, Overlays::default());
        assert!(frame.count(FILL) > 40, "{view:?}: three edges in their class's style");
        assert!(frame.count(OTHER_FILL) > 12, "{view:?}: and the styled one in its own");
        assert_ne!(
            frame.center(),
            FILL.to_rgba8(),
            "{view:?}: the middle of the square has no line through it"
        );
    }
}

//per-edge styles patch only the restyled edges' instances, in runs; every edge must still land in the right style after scattered writes and clears
#[test]
fn scattered_edge_restyles_each_land_on_their_own_edge() {
    let Some(mut rig) = Rig::new("scattered_edge_restyles_each_land_on_their_own_edge", square_on_a_sphere(8.0)) else {
        return;
    };
    let view = View::Flat(Projection::Equirectangular);
    style_all_edges(&mut rig.mode, Some(LineStyle::solid(FILL, 3.0)));
    rig.draw("restyle_before", view, Overlays::default());
    let other = Some(LineStyle::solid(OTHER_FILL, 3.0));
    for (step, styled) in [vec![0, 2], vec![1, 2], vec![3], vec![]].into_iter().enumerate() {
        let styles: Vec<_> = (0..4).map(|e| if styled.contains(&e) { other } else { None }).collect();
        rig.mode.set_edge_styles(&styles);
        let frame = rig.draw(&format!("restyle_{step}"), view, Overlays::default());
        for e in 0..4 {
            let want = if styled.contains(&e) { OTHER_FILL } else { FILL };
            assert!(side_shows(&frame, e, want), "step {step}: edge {e} should be {want:?}");
        }
    }
}

//the view draws only the runs of shown edges, so an edge a per-edge style hides must vanish and one shown again must come back, in every view. each view starts with every edge hidden, so its first draw has no runs and only the edges shown since can add them
#[test]
fn edges_hidden_and_shown_again_by_their_own_style() {
    let Some(mut rig) = Rig::new("edges_hidden_and_shown_again_by_their_own_style", square_on_a_sphere(8.0)) else {
        return;
    };
    style_all_edges(&mut rig.mode, Some(LineStyle::solid(FILL, 3.0)));
    let transparent = Some(LineStyle::solid(Color::TRANSPARENT, 3.0));
    let hairless = Some(LineStyle::solid(FILL, 0.0));
    for (i, view) in VIEWS.into_iter().enumerate() {
        rig.mode.set_edge_styles(&[transparent; 4]);
        let none = rig.draw(&format!("shown_none_{i}"), view, Overlays::default());
        assert!((0..4).all(|e| !side_shows(&none, e, FILL)), "{view:?}: every edge hidden");
        for (step, styles) in [
            vec![None, transparent, hairless, None],
            vec![None, None, hairless, transparent],
            vec![transparent, transparent, transparent, transparent],
            vec![None, None, None, None],
        ]
        .into_iter()
        .enumerate()
        {
            rig.mode.set_edge_styles(&styles);
            let frame = rig.draw(&format!("shown_{i}_{step}"), view, Overlays::default());
            for (e, style) in styles.iter().enumerate() {
                assert_eq!(
                    side_shows(&frame, e as u32, FILL),
                    style.is_none(),
                    "{view:?} step {step}: edge {e} under {style:?}"
                );
            }
        }
    }
}

//the default groups make every border between two areas a WithinGroup one; regrouping an area turns its borders into BetweenGroups, and back
#[test]
fn borders_reclassify_when_an_area_changes_group() {
    let Some(mut rig) = Rig::new("borders_reclassify_when_an_area_changes_group", square_on_a_sphere(8.0)) else {
        return;
    };
    rig.mode.set_border_style(BorderClass::WithinGroup, Some(LineStyle::solid(FILL, 3.0)));
    rig.mode
        .set_border_style(BorderClass::BetweenGroups, Some(LineStyle::solid(OTHER_FILL, 3.0)));
    for (i, view) in VIEWS.into_iter().enumerate() {
        let within = rig.draw(&format!("groups_within_{i}"), view, Overlays::default());
        assert!(
            within.count(FILL) > 40 && within.count(OTHER_FILL) == 0,
            "{view:?}: one group, so province borders"
        );
        rig.mode.set_area_group(AreaId(1), 1);
        let between = rig.draw(&format!("groups_between_{i}"), view, Overlays::default());
        assert!(
            between.count(OTHER_FILL) > 40 && between.count(FILL) == 0,
            "{view:?}: two groups, so country borders"
        );
        rig.mode.set_border_style(BorderClass::BetweenGroups, None);
        let hidden = rig.draw(&format!("groups_hidden_{i}"), view, Overlays::default());
        assert_eq!(hidden.count(OTHER_FILL), 0, "{view:?}: a hidden class draws nothing");
        rig.mode
            .set_border_style(BorderClass::BetweenGroups, Some(LineStyle::solid(OTHER_FILL, 3.0)));
        rig.mode.set_area_group(AreaId(1), 0);
    }
}

//two views drawing one mode each catch up on a write on their own, whichever prepares first
#[test]
fn a_recolor_reaches_every_view_of_the_mode() {
    let Some(mut rig) = Rig::new("a_recolor_reaches_every_view_of_the_mode", square_on_a_sphere(8.0)) else {
        return;
    };
    style_all_edges(&mut rig.mode, None);
    rig.mode.set_area_color(AreaId(0), FILL);
    for which in 0..2 {
        assert_eq!(
            rig.draw_on(which, "views_before", View::Globe, Overlays::default()).center(),
            FILL.to_rgba8()
        );
    }
    rig.mode.set_area_color(AreaId(0), OTHER_FILL);
    for which in 0..2 {
        let frame = rig.draw_on(which, &format!("views_after_{which}"), View::Globe, Overlays::default());
        assert_eq!(frame.center(), OTHER_FILL.to_rgba8(), "view {which}");
    }
    rig.mode.set_area_color(AreaId(0), Color::TRANSPARENT);
    assert_eq!(rig.draw_on(1, "views_cleared", View::Globe, Overlays::default()).count(OTHER_FILL), 0);
}

//a view switching between two modes shows each one whole, whatever was written to the other in between
#[test]
fn swapping_modes_redraws_each_in_full() {
    let Some(mut rig) = Rig::new("swapping_modes_redraws_each_in_full", square_on_a_sphere(8.0)) else {
        return;
    };
    let mut second = MapMode::new(rig.mode.map().clone());
    for mode in [&mut rig.mode, &mut second] {
        style_all_edges(mode, None);
    }
    rig.mode.set_area_color(AreaId(0), FILL);
    second.set_area_color(AreaId(1), OTHER_FILL);
    for round in 0..2 {
        let first = rig.draw(&format!("modes_first_{round}"), View::Globe, Overlays::default());
        assert!(first.count(FILL) > 400 && first.count(OTHER_FILL) == 0, "round {round}");
        std::mem::swap(&mut rig.mode, &mut second);
        let other = rig.draw(&format!("modes_second_{round}"), View::Globe, Overlays::default());
        assert!(other.count(OTHER_FILL) > 400 && other.count(FILL) == 0, "round {round}");
        std::mem::swap(&mut rig.mode, &mut second);
        second.set_area_color(AreaId(0), Color::TRANSPARENT); //a write to the mode not bound
    }
}

//an override draws on its own view alone, over whatever the shared mode is written meanwhile, and dropping it draws the mode's again; an edge an override shows is picked there, and only there
#[test]
fn overrides_draw_on_their_own_view_alone() {
    let Some(mut rig) = Rig::new("overrides_draw_on_their_own_view_alone", square_on_a_sphere(8.0)) else {
        return;
    };
    const THIRD: Color = Color::rgb(0.0, 0.0, 1.0);
    const FOURTH: Color = Color::rgb(1.0, 1.0, 0.0);
    style_all_edges(&mut rig.mode, None);
    rig.mode.set_area_color(AreaId(0), FILL);
    for which in 0..2 {
        rig.draw_on(which, "overrides_before", View::Globe, Overlays::default());
    }
    rig.views[0].set_area_override(0, AreaId(0), Some(OTHER_FILL));
    rig.views[0].set_edge_override(0, EdgeId(1), Some(LineStyle::solid(THIRD, 3.0)));
    let lit = rig.draw_on(0, "overrides_lit", View::Globe, Overlays::default());
    let other = rig.draw_on(1, "overrides_other_view", View::Globe, Overlays::default());
    assert_eq!(lit.center(), OTHER_FILL.to_rgba8(), "the area's override");
    assert!(side_shows(&lit, 1, THIRD) && !side_shows(&lit, 0, THIRD), "the edge's override, alone");
    assert_eq!(other.center(), FILL.to_rgba8(), "the other view draws the mode");
    assert_eq!(other.count(THIRD), 0);
    let mut viewport = Viewport::default();
    viewport.set_anchor(0.0, 0.0, SPAN);
    viewport.clamp(1.0);
    let east = crate::surface_to_screen(Point::from_lat_lon(0.0, 7.9f64.to_radians()), FRAME_RECT, &viewport).unwrap();
    let target = |rig: &Rig, which: usize| {
        let hit = rig.views[which].pick(east, FRAME_RECT, &rig.markers, crate::PickOptions::default());
        hit.map(|h| h.target)
    };
    assert_eq!(
        target(&rig, 0),
        Some(crate::HitTarget::Edge { layer: 0, id: EdgeId(1) }),
        "the edge its override shows"
    );
    assert_eq!(
        target(&rig, 1),
        Some(crate::HitTarget::Area { layer: 0, id: AreaId(0) }),
        "hidden on the other view"
    );
    rig.mode.set_area_color(AreaId(0), FOURTH);
    rig.mode.set_area_color(AreaId(1), FILL);
    let lit = rig.draw_on(0, "overrides_mode_written", View::Globe, Overlays::default());
    assert_eq!(lit.center(), OTHER_FILL.to_rgba8(), "the override holds over the mode's write");
    assert!(lit.count(FILL) > 400, "the rest takes the mode's write");
    rig.views[0].set_area_override(0, AreaId(0), None);
    let dropped = rig.draw_on(0, "overrides_area_dropped", View::Globe, Overlays::default());
    assert_eq!(dropped.center(), FOURTH.to_rgba8(), "the mode's color as written meanwhile");
    assert!(side_shows(&dropped, 1, THIRD));
    rig.views[0].set_area_override(0, AreaId(1), Some(OTHER_FILL));
    rig.views[0].clear_overrides();
    let cleared = rig.draw_on(0, "overrides_cleared", View::Globe, Overlays::default());
    assert!(
        !side_shows(&cleared, 1, THIRD) && cleared.count(OTHER_FILL) == 0,
        "every override dropped"
    );
    assert_eq!(target(&rig, 0), Some(crate::HitTarget::Area { layer: 0, id: AreaId(0) }));
    //kept by index across a new map, as the mode's own state
    rig.views[0].set_area_override(0, AreaId(0), Some(OTHER_FILL));
    rig.mode.set_map(Arc::new(square_on_a_sphere(4.0)));
    assert_eq!(
        rig.draw_on(0, "overrides_new_map", View::Globe, Overlays::default()).center(),
        OTHER_FILL.to_rgba8()
    );
}

//a path's override restyles and raises it on its own view alone
#[test]
fn a_path_override_draws_on_its_own_view_alone() {
    let Some(mut rig) = Rig::new("a_path_override_draws_on_its_own_view_alone", Map::default()) else {
        return;
    };
    let set = rig.add_markers();
    let style = LineStyle::solid(FILL, 4.0);
    let across = rig.markers[set].add_path(vec![Point::from_lat_lon(0.0, -0.4), Point::from_lat_lon(0.0, 0.4)], style);
    let down = rig.markers[set].add_path(vec![Point::from_lat_lon(-0.4, 0.0), Point::from_lat_lon(0.4, 0.0)], style);
    rig.markers[set].set_path_z(down, MARKER_Z + 1);
    let id = rig.markers[set].id();
    rig.views[0].set_path_override(id, across, Some(LineStyle::solid(OTHER_FILL, 4.0)), None);
    let lit = rig.draw_on(0, "path_override_lit", View::Globe, Overlays::default());
    assert!(lit.count(OTHER_FILL) > 100, "the override's style");
    assert_eq!(lit.center(), FILL.to_rgba8(), "under the path of a higher z");
    let other = rig.draw_on(1, "path_override_other_view", View::Globe, Overlays::default());
    assert_eq!(other.count(OTHER_FILL), 0, "the other view draws the set's own");
    rig.views[0].set_path_override(id, across, Some(LineStyle::solid(OTHER_FILL, 4.0)), Some(MARKER_Z + 2));
    assert_eq!(
        rig.draw_on(0, "path_override_raised", View::Globe, Overlays::default()).center(),
        OTHER_FILL.to_rgba8(),
        "raised over it"
    );
    assert_eq!(
        rig.draw_on(1, "path_override_other_still", View::Globe, Overlays::default()).center(),
        FILL.to_rgba8()
    );
    rig.views[0].set_path_override(id, across, None, None);
    let dropped = rig.draw_on(0, "path_override_dropped", View::Globe, Overlays::default());
    assert!(
        dropped.count(OTHER_FILL) == 0 && dropped.center() == FILL.to_rgba8(),
        "its own style and z again"
    );
}

const PATTERNS: [Pattern; 4] = [Pattern::Stripes, Pattern::BackStripes, Pattern::Crosshatch, Pattern::Dots];

//a lat/lon square around (0, 0) with a vertex halfway along its south and north sides: one area, tag 1, or (split) two halves west and east of the prime meridian, tags 1 and 3. either way the rest of the sphere is area tag 2, and the outline is the same
fn square_with_midpoints(half_deg: f64, split: bool) -> Map {
    let h = half_deg;
    let vertices = vec![
        map_vertex(-h, -h, 0),
        map_vertex(-h, 0.0, 1),
        map_vertex(-h, h, 2),
        map_vertex(h, h, 3),
        map_vertex(h, 0.0, 4),
        map_vertex(h, -h, 5),
    ];
    let mut edges: Vec<Edge> = (0..6).map(|k| map_edge(k, (k + 1) % 6, 100 + k as u64)).collect();
    let cycle = |es: &[(u32, bool)]| vec![es.iter().map(|&(e, r)| (EdgeId(e), r)).collect::<Vec<_>>()];
    let outer = Area {
        cycles: cycle(&[(5, true), (4, true), (3, true), (2, true), (1, true), (0, true)]),
        tag: 2,
        id: None,
    };
    let areas = if split {
        edges.push(map_edge(1, 4, 106));
        vec![
            Area {
                cycles: cycle(&[(0, false), (6, false), (4, false), (5, false)]),
                tag: 1,
                id: None,
            },
            outer,
            Area {
                cycles: cycle(&[(1, false), (2, false), (3, false), (6, true)]),
                tag: 3,
                id: None,
            },
        ]
    } else {
        vec![
            Area {
                cycles: cycle(&[(0, false), (1, false), (2, false), (3, false), (4, false), (5, false)]),
                tag: 1,
                id: None,
            },
            outer,
        ]
    };
    MapBuilder {
        vertices,
        edges,
        areas,
        ..MapBuilder::default()
    }
    .build()
}

//over the pixels that mix FILL and OTHER_FILL (each such pixel's red is its share of OTHER_FILL), how many there are and the mean share
fn mark_share(frame: &Frame) -> (usize, f64) {
    let mixed: Vec<f64> = frame
        .pixels
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|p| (p[0] as i32 + p[1] as i32 - 255).abs() <= 3 && (p[0] as i32 - p[2] as i32).abs() <= 3)
        .map(|p| p[0] as f64 / 255.0)
        .collect();
    (mixed.len(), mixed.iter().sum::<f64>() / mixed.len().max(1) as f64)
}

//the shortest lag, in pixels, at which the center row's share of OTHER_FILL matches itself about as well as at any: the spacing of the marks along it
fn row_period(frame: &Frame) -> usize {
    let row: Vec<f64> = (SIZE / 8..SIZE * 7 / 8).map(|x| frame.at(x, SIZE / 2)[0] as f64).collect();
    let mean = row.iter().sum::<f64>() / row.len() as f64;
    let row: Vec<f64> = row.iter().map(|r| r - mean).collect();
    let correlation = |lag: usize| row.iter().zip(&row[lag..]).map(|(a, b)| a * b).sum::<f64>() / (row.len() - lag) as f64;
    let best = (3..64).map(correlation).fold(f64::MIN, f64::max);
    (3..64).find(|&lag| correlation(lag) >= 0.8 * best).unwrap() //the first good match: a multiple of the spacing matches as well when the spacing is a fraction of a pixel off whole
}

//each pattern covers about its mean share of an opaque fill in every view: stripes a half, crosshatch 1 - 0.75², dots a quarter-period disk per period-square cell
#[test]
fn patterns_cover_their_mean_share_of_an_area_in_every_view() {
    let Some(mut rig) = Rig::new("patterns_cover_their_mean_share_of_an_area_in_every_view", square_on_a_sphere(20.0)) else {
        return;
    };
    style_all_edges(&mut rig.mode, None);
    rig.mode.set_area_color(AreaId(0), FILL);
    let means = [0.5, 0.5, 1.0 - 0.75 * 0.75, PI * 0.25 * 0.25];
    for (pattern, mean) in PATTERNS.into_iter().zip(means) {
        rig.mode.set_area_pattern(AreaId(0), Some(AreaPattern::new(pattern, OTHER_FILL)));
        for (i, view) in VIEWS.into_iter().enumerate() {
            let frame = rig.draw(&format!("pattern_share_{pattern:?}_{i}"), view, Overlays::default());
            let (count, share) = mark_share(&frame);
            assert!(count > 5000, "{pattern:?} {view:?}: the square fills {count} pixels");
            assert!((share - mean).abs() < 0.05, "{pattern:?} {view:?}: covers {share}, its mean is {mean}");
        }
    }
    rig.mode.set_area_pattern(AreaId(0), None);
    let frame = rig.draw("pattern_share_none", View::Globe, Overlays::default());
    assert_eq!(mark_share(&frame).1, 0.0, "a plain fill again");
}

//an area drawn only for its pattern shows just the marks, and leaves the drawn runs once the pattern goes; a transparent pattern leaves a plain fill
#[test]
fn a_pattern_over_a_transparent_fill_draws_alone() {
    let Some(mut rig) = Rig::new("a_pattern_over_a_transparent_fill_draws_alone", square_on_a_sphere(20.0)) else {
        return;
    };
    style_all_edges(&mut rig.mode, None);
    let plain = rig.draw("pattern_alone_before", View::Globe, Overlays::default());
    rig.mode.set_area_pattern(AreaId(0), Some(AreaPattern::new(Pattern::Stripes, OTHER_FILL)));
    for (i, view) in VIEWS.into_iter().enumerate() {
        let frame = rig.draw(&format!("pattern_alone_{i}"), view, Overlays::default());
        assert!(frame.count(OTHER_FILL) > 2000, "{view:?}: {} marked pixels", frame.count(OTHER_FILL));
        assert_eq!(frame.count(FILL), 0, "{view:?}");
    }
    rig.mode
        .set_area_pattern(AreaId(0), Some(AreaPattern::new(Pattern::Stripes, Color::rgba(1.0, 0.0, 1.0, 0.0))));
    assert_eq!(
        rig.draw("pattern_alone_transparent", View::Globe, Overlays::default()).pixels,
        plain.pixels
    );
    rig.mode.set_area_color(AreaId(0), FILL);
    assert_eq!(rig.draw("pattern_alone_filled", View::Globe, Overlays::default()).count(OTHER_FILL), 0);
    rig.mode.set_area_color(AreaId(0), Color::TRANSPARENT);
    rig.mode.set_area_pattern(AreaId(0), None);
    assert_eq!(rig.draw("pattern_alone_after", View::Globe, Overlays::default()).pixels, plain.pixels);
}

//the pattern is laid out on the surface, not per area, so two halves patterned alike draw what the whole square does
#[test]
fn patterns_run_on_across_borders() {
    let Some(mut rig) = Rig::new("patterns_run_on_across_borders", square_with_midpoints(20.0, false)) else {
        return;
    };
    style_all_edges(&mut rig.mode, None);
    let striped = Some(AreaPattern::new(Pattern::Crosshatch, OTHER_FILL));
    for (i, view) in VIEWS.into_iter().enumerate() {
        rig.mode.set_map(Arc::new(square_with_midpoints(20.0, false)));
        rig.mode.set_area_colors(&[FILL]);
        rig.mode.set_area_patterns(&[striped]);
        let whole = rig.draw(&format!("pattern_whole_{i}"), view, Overlays::default());
        rig.mode.set_map(Arc::new(square_with_midpoints(20.0, true)));
        rig.mode.set_area_colors(&[FILL, Color::TRANSPARENT, FILL]);
        rig.mode.set_area_patterns(&[striped, None, striped]);
        let halves = rig.draw(&format!("pattern_halves_{i}"), view, Overlays::default());
        assert!(mark_share(&whole).0 > 5000, "{view:?}");
        let differ = whole
            .pixels
            .as_chunks::<4>()
            .0
            .iter()
            .zip(halves.pixels.as_chunks::<4>().0)
            .filter(|(a, b)| a != b)
            .count();
        assert_eq!(differ, 0, "{view:?}: {differ} pixels differ");
    }
}

//panning the flat map by whole pixels moves the pattern with the map, pixel for pixel
#[test]
fn patterns_stay_put_on_the_surface_while_panning() {
    let Some(mut rig) = Rig::new("patterns_stay_put_on_the_surface_while_panning", square_on_a_sphere(40.0)) else {
        return;
    };
    style_all_edges(&mut rig.mode, None);
    rig.mode.set_area_color(AreaId(0), FILL);
    rig.mode.set_area_pattern(AreaId(0), Some(AreaPattern::new(Pattern::Dots, OTHER_FILL)));
    const SHIFT: u32 = 7;
    let at = |lon: f64| {
        let mut viewport = Viewport {
            view: View::Flat(Projection::Equirectangular),
            ..Viewport::default()
        };
        viewport.set_anchor(0.0, lon, SPAN);
        viewport
    };
    let before = rig.draw_at("pattern_pan_before", at(0.0), Overlays::default());
    let after = rig.draw_at("pattern_pan_after", at(SHIFT as f64 * SPAN / SIZE as f64), Overlays::default());
    let mut compared = 0;
    let mut differ = 0;
    for y in 0..SIZE {
        for x in SHIFT..SIZE {
            let (a, b) = (before.at(x, y), after.at(x - SHIFT, y));
            if a[1] > 0 && a[2] < 255 {
                compared += 1; //inside the square: some FILL or OTHER_FILL
                differ += a.iter().zip(b).any(|(&p, q)| (p as i32 - q as i32).abs() > 8) as usize;
            }
        }
    }
    assert!(compared > 20000, "{compared} pixels in the square");
    assert!(differ * 100 < compared, "{differ} of {compared} pixels moved off the pattern");
}

//the marks' spacing on screen follows the mode's period: a whole octave apart here, so each draws the same point of the octave's morph, at twice the scale
#[test]
fn the_pattern_period_sets_the_spacing_on_screen() {
    let Some(mut rig) = Rig::new("the_pattern_period_sets_the_spacing_on_screen", square_on_a_sphere(40.0)) else {
        return;
    };
    style_all_edges(&mut rig.mode, None);
    rig.mode.set_area_color(AreaId(0), FILL);
    rig.mode.set_area_pattern(AreaId(0), Some(AreaPattern::new(Pattern::Stripes, OTHER_FILL)));
    for (i, view) in VIEWS.into_iter().enumerate() {
        rig.mode.set_pattern_period(6.0);
        let fine = row_period(&rig.draw(&format!("pattern_period_fine_{i}"), view, Overlays::default()));
        rig.mode.set_pattern_period(12.0);
        let coarse = row_period(&rig.draw(&format!("pattern_period_coarse_{i}"), view, Overlays::default()));
        //45 degree stripes 6 px apart are 8.5 px apart along a row, or half that while every other stripe has yet to shrink away
        assert!((4..=18).contains(&fine), "{view:?}: stripes {fine} px apart at 6 px");
        assert!(
            coarse.abs_diff(2 * fine) <= 2,
            "{view:?}: stripes {fine} px apart at 6 px, {coarse} px at 12 px"
        );
    }
}

fn disk(pos: DVec3, color: Color, z: i32) -> Marker {
    Marker {
        z,
        ..Marker::new(to_point(pos), MarkerStyle::disk(color, 6.0))
    }
}

//the sprite pass projects each marker on the GPU, so one stored position lands in the right place in every view, and a move rewrites just that marker
#[test]
fn markers_draw_where_they_are_and_follow_their_moves() {
    let Some(mut rig) = Rig::new("markers_draw_where_they_are_and_follow_their_moves", square_on_a_sphere(8.0)) else {
        return;
    };
    style_all_edges(&mut rig.mode, None);
    let set = rig.add_markers();
    let id = rig.markers[set].add(disk(DVec3::X, FILL, 0));
    for (i, view) in VIEWS.into_iter().enumerate() {
        rig.markers[set].set_pos(id, to_point(DVec3::X));
        assert_eq!(
            rig.draw(&format!("marker_{i}"), view, Overlays::default()).center(),
            FILL.to_rgba8(),
            "{view:?}"
        );
        rig.markers[set].set_pos(id, to_point(lat_lon_to_unit(0.25, 0.25)));
        let moved = rig.draw(&format!("marker_moved_{i}"), view, Overlays::default());
        assert_ne!(moved.center(), FILL.to_rgba8(), "{view:?}: it left the center");
        assert!(moved.count(FILL) > 20, "{view:?}: and draws up and to the right");
        assert!(
            (0..SIZE / 2).all(|y| (0..SIZE / 2).all(|x| !moved.is(x, y + SIZE / 2, FILL))),
            "{view:?}: not down or left"
        );
    }
    rig.markers[set].remove(id);
    assert_eq!(rig.draw("marker_removed", View::Globe, Overlays::default()).count(FILL), 0);
}

//a higher z draws on top, across sets, and a later set draws over an earlier one at one z
#[test]
fn markers_stack_by_z_and_by_set_order() {
    let Some(mut rig) = Rig::new("markers_stack_by_z_and_by_set_order", Map::default()) else {
        return;
    };
    let (low, high) = (rig.add_markers(), rig.add_markers());
    let under = rig.markers[low].add(disk(DVec3::X, FILL, 0));
    rig.markers[low].add(disk(DVec3::X, OTHER_FILL, 1));
    assert_eq!(rig.draw("z_before", View::Globe, Overlays::default()).center(), OTHER_FILL.to_rgba8());
    rig.markers[low].set_z(under, 2);
    assert_eq!(rig.draw("z_after", View::Globe, Overlays::default()).center(), FILL.to_rgba8());
    const BLUE: Color = Color::rgb(0.0, 0.0, 1.0);
    let blue = rig.markers[high].add(disk(DVec3::X, BLUE, -5));
    assert_eq!(
        rig.draw("sets_under", View::Globe, Overlays::default()).center(),
        FILL.to_rgba8(),
        "a lower z draws under, whatever its set"
    );
    rig.markers[high].set_z(blue, 2);
    assert_eq!(
        rig.draw("sets_on_top", View::Globe, Overlays::default()).center(),
        BLUE.to_rgba8(),
        "the later set wins a tie"
    );
    rig.shown[0] = vec![high, low];
    assert_eq!(rig.draw("sets_swapped", View::Globe, Overlays::default()).center(), FILL.to_rgba8());
}

//each view draws the sets it is handed, a move reaches every view drawing the set, and a set no longer handed in stops drawing
#[test]
fn each_view_draws_only_its_own_marker_sets() {
    let Some(mut rig) = Rig::new("each_view_draws_only_its_own_marker_sets", Map::default()) else {
        return;
    };
    let (shared, own) = (rig.add_markers(), rig.add_markers());
    rig.shown = [vec![shared], vec![shared, own]];
    let a = rig.markers[shared].add(disk(lat_lon_to_unit(0.0, -0.2), FILL, 0));
    rig.markers[own].add(disk(lat_lon_to_unit(0.0, 0.2), OTHER_FILL, 0));
    for which in 0..2 {
        let frame = rig.draw_on(which, &format!("sets_view_{which}"), View::Globe, Overlays::default());
        assert!(frame.count(FILL) > 20, "view {which}: the shared set");
        assert_eq!(frame.count(OTHER_FILL) > 20, which == 1, "view {which}: its own set");
    }
    rig.markers[shared].set_pos(a, to_point(DVec3::X));
    for which in 0..2 {
        let frame = rig.draw_on(which, &format!("sets_moved_{which}"), View::Globe, Overlays::default());
        assert_eq!(frame.center(), FILL.to_rgba8(), "view {which} saw the move");
    }
    rig.shown[1] = vec![];
    let frame = rig.draw_on(1, "sets_dropped", View::Globe, Overlays::default());
    assert_eq!(frame.count(FILL) + frame.count(OTHER_FILL), 0);
}

//a view picks what it last drew: only the sets it was handed, in the order it was handed them, named by their ids; the mode's edges and the map as its last prepare took them in; nothing before its first
#[test]
fn a_view_picks_what_it_last_drew() {
    let Some(mut rig) = Rig::new("a_view_picks_what_it_last_drew", square_on_a_sphere(8.0)) else {
        return;
    };
    let (drawn, other) = (rig.add_markers(), rig.add_markers());
    rig.shown[0] = vec![drawn];
    let under = rig.markers[drawn].add(disk(DVec3::X, FILL, 0));
    let over = rig.markers[other].add(disk(DVec3::X, OTHER_FILL, 0));
    let center = FRAME_RECT.center();
    let marker = |rig: &Rig, handed: &[usize]| {
        let hit = rig.views[0].pick(center, FRAME_RECT, handed.iter().map(|&i| &rig.markers[i]), crate::PickOptions::default());
        match hit?.target {
            crate::HitTarget::Marker { set, id } => Some((set, id)),
            _ => None,
        }
    };
    assert_eq!(marker(&rig, &[drawn, other]), None, "nothing before the first prepare");
    assert!(rig.views[0].map(0).is_none());
    style_all_edges(&mut rig.mode, Some(LineStyle::solid(FILL, 2.0)));
    rig.draw("pick_one_set", View::Globe, Overlays::default());
    let (drawn_id, other_id) = (rig.markers[drawn].id(), rig.markers[other].id());
    assert_eq!(
        marker(&rig, &[drawn, other]),
        Some((drawn_id, under)),
        "a set the view didn't draw isn't picked"
    );
    rig.shown[0] = vec![drawn, other];
    rig.draw("pick_both_sets", View::Globe, Overlays::default());
    assert_eq!(marker(&rig, &[drawn, other]), Some((other_id, over)), "the later set drawn wins a tie");
    assert_eq!(marker(&rig, &[other, drawn]), Some((other_id, over)), "in the order drawn, not handed");
    assert_eq!(marker(&rig, &[drawn]), Some((drawn_id, under)), "only the sets handed");
    let mut viewport = Viewport::default();
    viewport.set_anchor(0.0, 0.0, SPAN);
    viewport.clamp(1.0);
    //under half a pixel inside the square's east side, so within an edge's reach but clear of the other area
    let east = crate::surface_to_screen(Point::from_lat_lon(0.0, 7.9f64.to_radians()), FRAME_RECT, &viewport).unwrap();
    let target = |rig: &Rig| {
        rig.views[0]
            .pick(east, FRAME_RECT, &rig.markers, crate::PickOptions::default())
            .map(|h| h.target)
    };
    assert_eq!(target(&rig), Some(crate::HitTarget::Edge { layer: 0, id: EdgeId(1) }));
    style_all_edges(&mut rig.mode, None);
    assert_eq!(
        target(&rig),
        Some(crate::HitTarget::Edge { layer: 0, id: EdgeId(1) }),
        "the mode's edges as last drawn"
    );
    rig.draw("pick_hidden_edges", View::Globe, Overlays::default());
    assert_eq!(
        target(&rig),
        Some(crate::HitTarget::Area { layer: 0, id: AreaId(0) }),
        "a hidden edge isn't picked"
    );
    let old = rig.mode.map().id();
    rig.mode.set_map(Arc::new(square_on_a_sphere(4.0)));
    assert_eq!(rig.views[0].map(0).map(|m| m.id()), Some(old), "the map as last drawn");
    assert_eq!(target(&rig), Some(crate::HitTarget::Area { layer: 0, id: AreaId(0) }));
    rig.draw("pick_new_map", View::Globe, Overlays::default());
    assert_eq!(rig.views[0].map(0).map(|m| m.id()), Some(rig.mode.map().id()));
    assert_eq!(
        target(&rig),
        Some(crate::HitTarget::Area { layer: 0, id: AreaId(1) }),
        "outside the smaller square"
    );
}

//a view picks a label where it last showed it, by draw order against a marker under it, wherever the rect it draws into sits; with the marker it is attached to, and not once unpickable
#[test]
fn a_view_picks_the_labels_it_showed() {
    let Some(mut rig) = Rig::new("a_view_picks_the_labels_it_showed", square_on_a_sphere(8.0)) else {
        return;
    };
    let font = test_font(&mut rig);
    let towns = rig.add_markers();
    rig.shown[0] = vec![towns];
    let town = rig.markers[towns].add(disk(DVec3::X, FILL, MARKER_Z));
    let mut set = Labels::new();
    let name = set.add(Label::new(to_point(DVec3::X), "HH", LabelStyle::new(font, 40.0, OTHER_FILL)));
    rig.labels.push(set);
    let names = rig.labels[0].id();
    let center = FRAME_RECT.center();
    let target = |rig: &Rig, cursor: ScreenPos, rect: Rect| {
        rig.views[0]
            .pick(cursor, rect, &rig.markers, crate::PickOptions::default())
            .map(|h| h.target)
    };
    let label = crate::HitTarget::Label {
        set: names,
        id: name,
        attached: None,
    };
    let marker = crate::HitTarget::Marker {
        set: rig.markers[towns].id(),
        id: town,
    };
    rig.draw("label_pick", View::Globe, Overlays::default());
    assert_eq!(target(&rig, center, FRAME_RECT), Some(label), "flat text over the marker, at LABEL_Z");
    let moved = Rect::new(ScreenPos::new(100.0, 50.0), FRAME_RECT.width, FRAME_RECT.height);
    assert_eq!(
        target(&rig, ScreenPos::new(center.x + 100.0, center.y + 50.0), moved),
        Some(label),
        "the same in a rect moved across the window"
    );
    let beside = ScreenPos::new(center.x + 40.0, center.y); //past the text's end
    assert!(matches!(target(&rig, beside, FRAME_RECT), Some(crate::HitTarget::Area { .. })));
    let no_labels = crate::PickOptions {
        labels: false,
        ..crate::PickOptions::default()
    };
    assert_eq!(
        rig.views[0].pick(center, FRAME_RECT, &rig.markers, no_labels).map(|h| h.target),
        Some(marker)
    );
    rig.labels[0].set_z(name, MARKER_Z);
    rig.labels[0].set_collision(name, Collision::Ignore); //else the marker blocking its z hides it
    rig.draw("label_pick_same_z", View::Globe, Overlays::default());
    assert_eq!(target(&rig, center, FRAME_RECT), Some(label), "flat text over a marker of its z");
    rig.labels[0].set_z(name, MARKER_Z - 1);
    rig.draw("label_pick_under", View::Globe, Overlays::default());
    assert_eq!(target(&rig, center, FRAME_RECT), Some(marker), "under the marker's z");
    rig.labels[0].set_z(name, LABEL_Z);
    let attached = Some(MarkerRef::new(&rig.markers[towns], town));
    rig.labels[0].set_attached(name, attached);
    let attached = crate::HitTarget::Label {
        set: names,
        id: name,
        attached,
    };
    rig.draw("label_pick_attached", View::Globe, Overlays::default());
    assert_eq!(target(&rig, center, FRAME_RECT), Some(attached));
    rig.labels[0].set_pickable(name, false);
    assert_eq!(target(&rig, center, FRAME_RECT), Some(attached), "as last drawn");
    rig.draw("label_pick_unpickable", View::Globe, Overlays::default());
    assert_eq!(
        target(&rig, center, FRAME_RECT),
        Some(marker),
        "an unpickable label lets the pick through"
    );
}

//at the Mercator full zoom-out the window spans one whole period, and a marker on the seam behind the camera shows on both edges
#[test]
fn a_marker_on_the_seam_shows_on_both_edges() {
    let Some(mut rig) = Rig::new("a_marker_on_the_seam_shows_on_both_edges", Map::default()) else {
        return;
    };
    let set = rig.add_markers();
    rig.markers[set].add(disk(lat_lon_to_unit(0.0, PI), FILL, 0));
    let whole = Viewport::flat(
        Camera2D {
            height: 2.0 * MERCATOR_Y_MAX,
            ..Camera2D::default()
        },
        Projection::Mercator,
    );
    let frame = rig.draw_at("marker_seam", whole, Overlays::default());
    assert!(frame.is(0, SIZE / 2, FILL) && frame.is(SIZE - 1, SIZE / 2, FILL), "on both edges");
}

//and so does an area the seam cuts
#[test]
fn an_area_on_the_seam_fills_both_edges() {
    let Some(mut rig) = Rig::new("an_area_on_the_seam_fills_both_edges", square_around_lon(180.0, 8.0)) else {
        return;
    };
    rig.mode.set_area_color(AreaId(0), FILL);
    style_all_edges(&mut rig.mode, None);
    let whole = Viewport::flat(
        Camera2D {
            height: 2.0 * MERCATOR_Y_MAX,
            ..Camera2D::default()
        },
        Projection::Mercator,
    );
    let frame = rig.draw_at("area_seam", whole, Overlays::default());
    assert!(frame.is(0, SIZE / 2, FILL) && frame.is(SIZE - 1, SIZE / 2, FILL), "on both edges");
    assert!(!frame.is(SIZE / 2, SIZE / 2, FILL), "and nowhere near the middle");
}

//a wide icon, its left half opaque white and its right half transparent
fn half_icon() -> DecodedImage {
    let (w, h) = (16, 8);
    let rgba = (0..w * h).flat_map(|i| if i % w < w / 2 { [255; 4] } else { [0; 4] }).collect();
    DecodedImage { width: w, height: h, rgba }
}

//an icon marker draws its image tinted by its color, keeping its aspect, in every view; it survives an atlas repack that grows the texture, and falls back to a disk once its icon is removed
#[test]
fn icon_markers_draw_their_tinted_image() {
    let Some(mut rig) = Rig::new("icon_markers_draw_their_tinted_image", Map::default()) else {
        return;
    };
    let icon = rig.core.add_icon(half_icon(), None).unwrap();
    let set = rig.add_markers();
    rig.markers[set].add(Marker::new(to_point(DVec3::X), MarkerStyle::icon(icon, FILL, 24.0)));
    let c = SIZE / 2;
    let check = |frame: &Frame, what: &str| {
        assert!(frame.is(c - 12, c, FILL), "{what}: the opaque half, tinted");
        assert!(!frame.is(c + 12, c, FILL), "{what}: the transparent half");
        assert!(!frame.is(c - 12, c - 18, FILL), "{what}: half as tall as wide");
    };
    for (i, view) in VIEWS.into_iter().enumerate() {
        check(&rig.draw(&format!("icon_{i}"), view, Overlays::default()), &format!("{view:?}"));
    }
    let big = rig.core.add_icon(
        DecodedImage {
            width: 300,
            height: 300,
            rgba: vec![0; 4 * 300 * 300],
        },
        None,
    );
    assert!(big.is_ok());
    check(&rig.draw("icon_repacked", View::Globe, Overlays::default()), "after a repack");
    rig.core.remove_icon(icon);
    let frame = rig.draw("icon_removed", View::Globe, Overlays::default());
    assert!(frame.is(c - 12, c, FILL) && frame.is(c + 12, c, FILL), "a disk");
}

//a color reads back the same from an sRGB target as from a plain one, in every pass that takes one: an sRGB target decodes it to linear light and encodes it again as it stores it. only antialiased edges and translucent blends may differ, as an sRGB target blends in linear light
#[test]
fn a_color_reads_the_same_on_srgb_and_plain_targets() {
    const SEA: Color = Color::hex(0x476bb3);
    const LAND: Color = Color::rgb8(0x9a, 0x7b, 0x4f);
    const ROAD: Color = Color::hex(0x3c8d5a);
    const TOWN: Color = Color::hex(0xc04a7e);
    const FLAG: Color = Color::hex(0x2f6f9f); //an icon's masked half, recolored by secondary
    const NAME: Color = Color::hex(0xe8c547);
    const OUTLINE: Color = Color::hex(0x5a2318);
    let test = "a_color_reads_the_same_on_srgb_and_plain_targets";
    let deg = |lat: f64, lon: f64| lat_lon_to_unit(lat.to_radians(), lon.to_radians());
    let mut frames: Vec<Vec<Frame>> = Vec::new();
    for format in [FORMAT, wgpu::TextureFormat::Rgba8UnormSrgb] {
        let Some(mut rig) = Rig::with_format(test, square_on_a_sphere(20.0), format) else {
            return;
        };
        rig.mode.set_background_color(SEA);
        rig.mode.set_area_color(AreaId(0), LAND);
        style_all_edges(&mut rig.mode, Some(LineStyle::solid(ROAD, 4.0)));
        let white = icon_of(16, 16, |_, _| [255; 4]);
        let left_mask = icon_of(16, 16, |x, _| if x < 8 { [255; 4] } else { [0; 4] });
        let icon = rig.core.add_icon(white, Some(left_mask)).unwrap();
        let set = rig.add_markers();
        rig.markers[set].add(Marker::new(to_point(deg(5.0, 0.0)), MarkerStyle::disk(TOWN, 12.0)));
        rig.markers[set].add(Marker::new(
            to_point(deg(5.0, -10.0)),
            MarkerStyle::icon(icon, Color::WHITE, 12.0).with_secondary(FLAG),
        ));
        let font = test_font(&mut rig);
        let mut names = Labels::new();
        names.add(Label::new(
            to_point(deg(-8.0, 0.0)),
            "HH",
            LabelStyle::new(font, 32.0, NAME).with_halo(OUTLINE, 3.0),
        ));
        rig.labels.push(names);
        frames.push(
            VIEWS
                .into_iter()
                .enumerate()
                .map(|(i, view)| rig.draw(&format!("color_{format:?}_{i}"), view, Overlays::default()))
                .collect(),
        );
    }
    let near = |a: [u8; 4], b: [u8; 4], by: i32| a.iter().zip(b).all(|(&a, b)| (a as i32 - b as i32).abs() <= by);
    for ((view, plain), srgb) in VIEWS.into_iter().zip(&frames[0]).zip(&frames[1]) {
        for color in [LAND, ROAD, TOWN, FLAG, NAME, OUTLINE] {
            assert!(
                plain.count(color) > 20 && srgb.count(color) > 20,
                "{view:?}: {color:?} draws on both targets"
            );
        }
        //a pixel within 3 levels of its eight neighbors on the plain target isn't on an edge: the sRGB target must agree with it there
        let (mut flat, mut differing) = (0, Vec::new());
        for y in 1..SIZE - 1 {
            for x in 1..SIZE - 1 {
                let here = plain.at(x, y);
                if (0..9).all(|k| near(plain.at(x + k % 3 - 1, y + k / 3 - 1), here, 3)) {
                    flat += 1;
                    if !near(srgb.at(x, y), here, 2) {
                        differing.push((x, y, here, srgb.at(x, y)));
                    }
                }
            }
        }
        assert!(
            flat > SIZE * SIZE * 3 / 4,
            "{view:?}: most of the frame is away from edges ({flat} pixels)"
        );
        assert!(
            differing.is_empty(),
            "{view:?}: {} pixels differ, e.g. (x, y, plain, sRGB) {:?}",
            differing.len(),
            &differing[..differing.len().min(5)]
        );
    }
}

//an icon of w × h texels, each from texel(x, y), y down
fn icon_of(w: u32, h: u32, texel: impl Fn(u32, u32) -> [u8; 4]) -> DecodedImage {
    let rgba = (0..w * h).flat_map(|i| texel(i % w, i / w)).collect();
    DecodedImage { width: w, height: h, rgba }
}

//a tall icon, its top half FILL and its bottom half OTHER_FILL, turned: Bearing by its direction on the surface (east is right at the middle of every view), Screen by a fixed on-screen angle
#[test]
fn icons_turn_by_bearing_and_by_screen_angle() {
    let Some(mut rig) = Rig::new("icons_turn_by_bearing_and_by_screen_angle", Map::default()) else {
        return;
    };
    let [top, bottom] = [FILL, OTHER_FILL].map(Color::to_rgba8);
    let icon = rig.core.add_icon(icon_of(4, 16, |_, y| if y < 8 { top } else { bottom }), None).unwrap();
    let set = rig.add_markers();
    let id = rig.markers[set].add(Marker::new(to_point(DVec3::X), MarkerStyle::icon(icon, Color::WHITE, 24.0)));
    let c = SIZE / 2;
    //where the icon's top and bottom halves show, 12 px out from the center: up, right, down, left
    let arms = |frame: &Frame| [(c, c - 12), (c + 12, c), (c, c + 12), (c - 12, c)].map(|(x, y)| (frame.is(x, y, FILL), frame.is(x, y, OTHER_FILL)));
    let (t, b, none) = ((true, false), (false, true), (false, false));
    for (i, view) in VIEWS.into_iter().enumerate() {
        for (rotation, expected) in [
            (Rotation::ScreenUp, [t, none, b, none]),
            (Rotation::Bearing(std::f64::consts::FRAC_PI_2), [none, t, none, b]),
            (Rotation::Bearing(std::f64::consts::PI), [b, none, t, none]),
            (Rotation::Screen(-std::f64::consts::FRAC_PI_2), [none, b, none, t]),
        ] {
            rig.markers[set].set_rotation(id, rotation);
            let frame = rig.draw(&format!("turned_{i}_{rotation:?}"), view, Overlays::default());
            assert_eq!(arms(&frame), expected, "{view:?} {rotation:?}");
        }
    }
}

//a mask recolors its part of the icon in the secondary color, and the color tints the rest; an icon without a mask tints whole
#[test]
fn a_mask_recolors_only_its_part() {
    let Some(mut rig) = Rig::new("a_mask_recolors_only_its_part", Map::default()) else {
        return;
    };
    let white = || icon_of(16, 8, |_, _| [255; 4]);
    let left_mask = icon_of(16, 8, |x, _| if x < 8 { [255; 4] } else { [0; 4] });
    let masked = rig.core.add_icon(white(), Some(left_mask)).unwrap();
    let plain = rig.core.add_icon(white(), None).unwrap();
    let set = rig.add_markers();
    let style = MarkerStyle::icon(masked, Color::WHITE, 24.0).with_secondary(OTHER_FILL);
    let id = rig.markers[set].add(Marker::new(to_point(DVec3::X), style));
    let c = SIZE / 2;
    let frame = rig.draw("masked", View::Globe, Overlays::default());
    assert!(frame.is(c - 12, c, OTHER_FILL), "the masked half takes the secondary color");
    assert!(frame.is(c + 12, c, Color::WHITE), "a white color keeps the art");
    rig.markers[set].set_style(id, MarkerStyle { color: FILL, ..style });
    let frame = rig.draw("masked_tinted", View::Globe, Overlays::default());
    assert!(frame.is(c - 12, c, OTHER_FILL) && frame.is(c + 12, c, FILL));
    rig.markers[set].set_style(id, MarkerStyle { icon: Some(plain), ..style });
    let frame = rig.draw("unmasked", View::Globe, Overlays::default());
    assert!(
        frame.is(c - 12, c, Color::WHITE) && frame.is(c + 12, c, Color::WHITE),
        "no mask, no recolor"
    );
}

//a surface-sized marker grows with the zoom, in every view, up to its max_px; a pixel-sized one keeps its size
#[test]
fn surface_sized_markers_follow_the_zoom() {
    let Some(mut rig) = Rig::new("surface_sized_markers_follow_the_zoom", Map::default()) else {
        return;
    };
    let set = rig.add_markers();
    let size = |max_px| MarkerSize::Surface {
        radius_rad: 0.05,
        min_px: 0.0,
        max_px,
    };
    let id = rig.markers[set].add(Marker::new(to_point(DVec3::X), MarkerStyle::disk(FILL, 0.0).with_size(size(100.0))));
    let drawn = |rig: &mut Rig, name: &str, view: View, span: f64| {
        let mut viewport = Viewport { view, ..Viewport::default() };
        viewport.set_anchor(0.0, 0.0, span);
        rig.draw_at(&format!("{name}_{view:?}"), viewport, Overlays::default()).count(FILL) as f64
    };
    for view in VIEWS {
        let (far, near) = (
            drawn(&mut rig, "surface_far", view, SPAN),
            drawn(&mut rig, "surface_near", view, SPAN / 2.0),
        );
        assert!(
            (near / far - 4.0).abs() < 0.6,
            "{view:?}: twice the zoom, four times the area: {far} -> {near}"
        );
        let r = 0.05 * SIZE as f64 / SPAN * 0.72; //the disk's unshaded core
        assert!((far / (PI * r * r) - 1.0).abs() < 0.2, "{view:?}: radius_rad at the view's scale: {far}");
        rig.markers[set].set_style(id, MarkerStyle::disk(FILL, 0.0).with_size(size(5.0)));
        assert!(drawn(&mut rig, "surface_clamped", view, SPAN / 2.0) < 60.0, "{view:?}: max_px bounds it");
        rig.markers[set].set_style(id, MarkerStyle::disk(FILL, 0.0).with_size(size(100.0)));
    }
}

//icon texels are premultiplied before filtering, so a white icon whose transparent texels are black draws no dark fringe over a white surface
#[test]
fn icon_edges_have_no_dark_fringe() {
    let Some(mut rig) = Rig::new("icon_edges_have_no_dark_fringe", Map::default()) else {
        return;
    };
    rig.mode.set_background_color(Color::WHITE);
    let icon = icon_of(4, 4, |x, y| {
        if (1..3).contains(&x) && (1..3).contains(&y) {
            [255; 4]
        } else {
            [0, 0, 0, 0]
        }
    });
    let icon = rig.core.add_icon(icon, None).unwrap();
    let set = rig.add_markers();
    rig.markers[set].add(Marker::new(to_point(DVec3::X), MarkerStyle::icon(icon, Color::WHITE, 40.0)));
    let frame = rig.draw("fringe", View::Flat(Projection::Equirectangular), Overlays::default());
    let darkest = (SIZE / 2 - 48..SIZE / 2 + 48).map(|x| frame.at(x, SIZE / 2)[0]).min().unwrap();
    assert!(darkest >= 250, "the row across the icon stays white: {darkest}");
    rig.mode.set_background_color(Color::BLACK);
    let half = rig.core.add_icon(icon_of(4, 4, |_, _| [255, 255, 255, 128]), None).unwrap();
    rig.markers[set].clear();
    rig.markers[set].add(Marker::new(to_point(DVec3::X), MarkerStyle::icon(half, Color::WHITE, 40.0)));
    let frame = rig.draw("half_alpha", View::Flat(Projection::Equirectangular), Overlays::default());
    assert!(
        frame.center()[0].abs_diff(128) <= 2,
        "half-transparent white over black is half gray: {:?}",
        frame.center()
    );
}

//a path draws through the line pass under its marker set, and a restyle reaches it
#[test]
fn paths_draw_and_restyle() {
    let Some(mut rig) = Rig::new("paths_draw_and_restyle", Map::default()) else {
        return;
    };
    let set = rig.add_markers();
    let points = vec![lat_lon_to_unit(-0.4, 0.0), lat_lon_to_unit(0.0, 0.0), lat_lon_to_unit(0.4, 0.0)];
    let path = rig.markers[set].add_path(to_points(&points).to_vec(), LineStyle::solid(FILL, 4.0));
    let down = |frame: &Frame, color| (0..SIZE).filter(|&y| frame.is(SIZE / 2, y, color)).count();
    for (i, view) in VIEWS.into_iter().enumerate() {
        rig.markers[set].set_path_style(path, LineStyle::solid(FILL, 4.0));
        let frame = rig.draw(&format!("path_{i}"), view, Overlays::default());
        assert!(down(&frame, FILL) > 150, "{view:?}: {}", down(&frame, FILL));
        rig.markers[set].set_path_style(path, LineStyle::solid(OTHER_FILL, 4.0));
        let frame = rig.draw(&format!("path_restyled_{i}"), view, Overlays::default());
        assert!(down(&frame, OTHER_FILL) > 150 && frame.count(FILL) == 0, "{view:?}");
    }
    rig.markers[set].remove_path(path);
    assert_eq!(rig.draw("path_removed", View::Globe, Overlays::default()).count(OTHER_FILL), 0);
}

#[test]
fn overlays_draw_without_touching_the_map() {
    let Some(mut rig) = Rig::new("overlays_draw_without_touching_the_map", Map::default()) else {
        return;
    };
    let north = Point::from_lat_lon(0.2, 0.0);
    let lines = [OverlayLine {
        points: vec![Point::from_lat_lon(-0.2, 0.0), north, north, Point::from_lat_lon(-0.2, PI)], //a repeated point and a jump to the opposite one, skipped
        style: LineStyle::solid(FILL, 3.0),
    }];
    let points = [OverlayPoint {
        pos: Point::from_lat_lon(0.0, 0.3),
        color: OTHER_FILL,
        radius_px: 5.0,
    }];
    for (i, view) in VIEWS.into_iter().enumerate() {
        let overlays = Overlays {
            lines: &lines,
            points: &points,
        };
        let frame = rig.draw(&format!("overlays_{i}"), view, overlays);
        assert!(frame.count(FILL) > 10, "{view:?}: the line overlay");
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
        style_all_edges(&mut rig.mode, Some(LineStyle::solid(FILL, 2.0)));
        let thin = across(&rig.draw(&format!("width_thin_{i}"), view, Overlays::default()));
        style_all_edges(&mut rig.mode, Some(LineStyle::solid(FILL, 8.0)));
        let wide = across(&rig.draw(&format!("width_wide_{i}"), view, Overlays::default()));
        rig.views[0].set_pixels_per_point(2.0);
        let scaled = across(&rig.draw(&format!("width_scaled_{i}"), view, Overlays::default()));
        rig.views[0].set_pixels_per_point(1.0);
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
        style_all_edges(&mut rig.mode, Some(LineStyle::solid(FILL, 4.0)));
        let solid = down(&rig.draw(&format!("dash_solid_{i}"), view, Overlays::default()));
        style_all_edges(&mut rig.mode, Some(LineStyle::dashed(FILL, 4.0, Dash { on_px: 8.0, off_px: 8.0 })));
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

//an arc across the antimeridian, seen on a flat map centered on the seam, draws as one short line, with no streak back across the map
#[test]
fn a_seam_crossing_line_does_not_streak() {
    let Some(mut rig) = Rig::new("a_seam_crossing_line_does_not_streak", Map::default()) else {
        return;
    };
    let lines = [OverlayLine {
        points: vec![Point::from_lat_lon(0.0, PI - 0.2), Point::from_lat_lon(0.0, -(PI - 0.2))],
        style: LineStyle::solid(FILL, 4.0),
    }];
    for proj in [Projection::Equirectangular, Projection::Mercator] {
        let mut viewport = Viewport::flat(Camera2D::default(), proj);
        viewport.set_anchor(0.0, PI, SPAN);
        let overlays = Overlays { lines: &lines, points: &[] };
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

const TEXT: Color = Color::rgb(1.0, 1.0, 0.0);
const HALO: Color = Color::rgb(1.0, 0.0, 0.0);

//Hack Regular: its stems are thick enough at test sizes to cover whole pixels
fn test_font(rig: &mut Rig) -> FontId {
    rig.core.add_font(epaint_default_fonts::HACK_REGULAR.to_vec()).expect("Hack parses")
}

//the bounding box (x0, y0, x1, y1) of a color's pixels, None without any
fn extent(frame: &Frame, color: Color) -> Option<(u32, u32, u32, u32)> {
    let mut b: Option<(u32, u32, u32, u32)> = None;
    for y in 0..SIZE {
        for x in 0..SIZE {
            if frame.is(x, y, color) {
                b = Some(b.map_or((x, y, x, y), |(x0, y0, x1, y1)| (x0.min(x), y0.min(y), x1.max(x), y1.max(y))));
            }
        }
    }
    b
}

//a label's text draws centered on its anchor in every view, over a halo cut from the same field
#[test]
fn a_label_draws_its_text_over_its_halo_at_its_anchor() {
    let Some(mut rig) = Rig::new("a_label_draws_its_text_over_its_halo_at_its_anchor", Map::default()) else {
        return;
    };
    let font = test_font(&mut rig);
    let mut set = Labels::new();
    set.add(Label::new(
        to_point(DVec3::X),
        "HH",
        LabelStyle::new(font, 48.0, TEXT).with_halo(HALO, 3.0),
    ));
    rig.labels.push(set);
    for (i, view) in VIEWS.into_iter().enumerate() {
        let frame = rig.draw(&format!("label_{i}"), view, Overlays::default());
        let (x0, y0, x1, y1) = extent(&frame, TEXT).unwrap_or_else(|| panic!("{view:?}: the text draws"));
        let center = ((x0 + x1) as f32 / 2.0, (y0 + y1) as f32 / 2.0);
        assert!(
            (center.0 - SIZE as f32 / 2.0).abs() < 3.0 && (center.1 - SIZE as f32 / 2.0).abs() < 3.0,
            "{view:?}: centered, {center:?}"
        );
        assert!(
            x1 - x0 > 40 && x1 - x0 < 64 && y1 - y0 > 25 && y1 - y0 < 40,
            "{view:?}: two caps at 48 px, {:?}",
            (x0, y0, x1, y1)
        );
        let (h0, _, h1, _) = extent(&frame, HALO).expect("the halo draws");
        assert!(h0 < x0 && h1 > x1, "{view:?}: the halo rings the text");
        assert!(frame.count(HALO) > 100);
    }
}

//a view prepared before another one's new glyphs repack the atlas still draws its labels that frame, exactly as it would have without them
#[test]
fn labels_survive_another_views_atlas_repack() {
    let Some(mut rig) = Rig::new("labels_survive_another_views_atlas_repack", Map::default()) else {
        return;
    };
    let font = test_font(&mut rig);
    let set_of = |text: String| {
        let mut set = Labels::new();
        set.add(Label::new(
            to_point(DVec3::X),
            text,
            LabelStyle::new(font, 48.0, TEXT).with_halo(HALO, 3.0),
        ));
        vec![set]
    };
    let mut other = set_of("HH".into()); //swapped with rig.labels, so the first view keeps its set
    let mut chars = (0x21..0x7f)
        .chain(0xa1..0x180)
        .chain(0x391..0x3ca)
        .chain(0x410..0x450)
        .filter_map(char::from_u32);
    let mut repacks = 0;
    loop {
        let text: String = chars.by_ref().take(40).collect();
        if text.is_empty() {
            break;
        }
        std::mem::swap(&mut rig.labels, &mut other);
        rig.prepare(0, Viewport::default(), Overlays::default(), None);
        let alone = rig.paint(0, "repack_alone");
        assert!(alone.count(TEXT) > 100, "the text draws");
        let layout = rig.core.glyph_layout();
        other = std::mem::replace(&mut rig.labels, set_of(text));
        rig.prepare(1, Viewport::default(), Overlays::default(), None);
        repacks += (rig.core.glyph_layout() != layout) as u32;
        assert!(rig.paint(0, "repack_shared").pixels == alone.pixels, "after {repacks} repacks");
        assert!(rig.paint(1, "repack_other").count(TEXT) > 100, "the other view's text draws");
    }
    assert!(repacks > 0, "the atlas repacked");
}

//a halo wider than the gap between adjacent glyphs draws behind every glyph's fill, never obscuring the glyph before it
#[test]
fn a_thick_halo_does_not_obscure_the_preceding_glyph() {
    let Some(mut rig) = Rig::new("a_thick_halo_does_not_obscure_the_preceding_glyph", Map::default()) else {
        return;
    };
    let font = test_font(&mut rig);
    let mut set = Labels::new();
    let id = set.add(Label::new(to_point(DVec3::X), "HH", LabelStyle::new(font, 32.0, TEXT)));
    rig.labels.push(set);
    let plain = rig.draw("halo_overlap_plain", View::Globe, Overlays::default());
    let plain_text = plain.count(TEXT);
    assert!(plain_text > 50, "plain text draws");
    rig.labels[0].set_style(id, LabelStyle::new(font, 32.0, TEXT).with_halo(HALO, 8.0));
    let with_halo = rig.draw("halo_overlap_thick", View::Globe, Overlays::default());
    assert!(with_halo.count(HALO) > 100, "the thick halo draws");
    assert_eq!(
        with_halo.count(TEXT),
        plain_text,
        "the next glyph's halo must not paint over the previous glyph"
    );
}

//of two labels on one anchor only the higher priority draws; a new priority or text shows on the next frame, and a label behind the globe gives way
#[test]
fn overlapping_labels_draw_only_the_higher_priority() {
    let Some(mut rig) = Rig::new("overlapping_labels_draw_only_the_higher_priority", Map::default()) else {
        return;
    };
    let font = test_font(&mut rig);
    let mut set = Labels::new();
    let low = set.add(Label {
        priority: 1,
        ..Label::new(to_point(DVec3::X), "II", LabelStyle::new(font, 40.0, FILL))
    });
    set.add(Label {
        priority: 2,
        ..Label::new(to_point(DVec3::X), "HH", LabelStyle::new(font, 40.0, OTHER_FILL))
    });
    rig.labels.push(set);
    let frame = rig.draw("priority_0", View::Globe, Overlays::default());
    assert!(frame.count(OTHER_FILL) > 50 && frame.count(FILL) == 0);
    rig.labels[0].set_priority(low, 3);
    let frame = rig.draw("priority_1", View::Globe, Overlays::default());
    let narrow = frame.count(FILL);
    assert!(narrow > 20 && frame.count(OTHER_FILL) == 0, "the raised label shows alone");
    rig.labels[0].set_text(low, "IIII");
    let frame = rig.draw("priority_2", View::Globe, Overlays::default());
    assert!(frame.count(FILL) > narrow * 3 / 2, "the longer text draws more");
    rig.labels[0].set_anchor(low, to_point(-DVec3::X));
    let frame = rig.draw("priority_3", View::Globe, Overlays::default());
    assert!(
        frame.count(FILL) == 0 && frame.count(OTHER_FILL) > 50,
        "behind the globe, it no longer blocks the other"
    );
}

//an area label fits inside its area at its pole, hides once zoomed out below its minimum size, and a group label draws for the group's areas
#[test]
fn area_and_group_labels_fit_their_areas() {
    let Some(mut rig) = Rig::new("area_and_group_labels_fit_their_areas", square_on_a_sphere(8.0)) else {
        return;
    };
    let font = test_font(&mut rig);
    style_all_edges(&mut rig.mode, None);
    let style = AreaLabelStyle::new(font, TEXT, 14.0, 200.0);
    rig.mode.set_area_label(AreaId(0), Some(AreaLabel::new("Mid", style)));
    let half_px = (8f64.to_radians() * SIZE as f64 / SPAN) as u32; //the square's half width at the view center
    for (i, view) in VIEWS.into_iter().enumerate() {
        let frame = rig.draw(&format!("area_label_{i}"), view, Overlays::default());
        let (x0, y0, x1, y1) = extent(&frame, TEXT).unwrap_or_else(|| panic!("{view:?}: the label draws"));
        let (lo, hi) = (SIZE / 2 - half_px, SIZE / 2 + half_px);
        assert!(
            x0 >= lo && x1 <= hi && y0 >= lo && y1 <= hi,
            "{view:?}: inside the square, {:?}",
            (x0, y0, x1, y1)
        );
        assert!(x1 - x0 > half_px, "{view:?}: and spans much of it");
    }
    let mut far = Viewport::default();
    far.set_anchor(0.0, 0.0, 8.0 * SPAN); //the globe's farthest: the label would fit at about 10 px
    let frame = rig.draw_at("area_label_far", far, Overlays::default());
    let yellowish = frame
        .pixels
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|p| p[0] > 120 && p[1] > 120 && p[2] < 100)
        .count();
    assert_eq!(yellowish, 0, "too small to show");
    rig.mode.set_area_label(AreaId(0), None);
    rig.mode.set_area_group(AreaId(0), 5);
    rig.mode.set_group_label(5, Some(AreaLabel::new("G", style)));
    let frame = rig.draw("group_label", View::Globe, Overlays::default());
    let (x0, _, x1, _) = extent(&frame, TEXT).expect("the group's label draws");
    assert!((x0 + x1) / 2 > SIZE / 2 - 4 && (x0 + x1) / 2 < SIZE / 2 + 4, "at its one area's pole");
}

//a box from (lat0, lon0) to (lat1, lon1) around the view's center, its edges hidden
fn box_area(lat0: f64, lat1: f64, lon0: f64, lon1: f64) -> Map {
    let corners = [(lat0, lon0), (lat0, lon1), (lat1, lon1), (lat1, lon0)];
    MapBuilder {
        vertices: corners
            .iter()
            .enumerate()
            .map(|(i, &(lat, lon))| map_vertex(lat, lon, i as u64))
            .collect(),
        edges: (0..4).map(|k| map_edge(k, (k + 1) % 4, k as u64)).collect(),
        areas: vec![Area {
            cycles: vec![(0..4).map(|i| (EdgeId(i), false)).collect()],
            tag: 0,
            id: None,
        }],
        ..MapBuilder::default()
    }
    .build()
}

//a curved area label writes along a long strip in every view, as tall as the strip holds and spread across most of its length, where the straight label, as tall, keeps its letters together
#[test]
fn a_curved_area_label_draws_along_its_area() {
    let Some(mut rig) = Rig::new("a_curved_area_label_draws_along_its_area", box_area(-6.0, 6.0, -28.0, 28.0)) else {
        return;
    };
    let font = test_font(&mut rig);
    style_all_edges(&mut rig.mode, None);
    let style = AreaLabelStyle::new(font, TEXT, 6.0, 200.0);
    let px = |deg: f64| deg.to_radians() * SIZE as f64 / SPAN;
    for (i, view) in VIEWS.into_iter().enumerate() {
        rig.mode.set_area_label(AreaId(0), Some(AreaLabel::new("Strip", style)));
        let frame = rig.draw(&format!("straight_label_{i}"), view, Overlays::default());
        let (s0, t0, s1, t1) = extent(&frame, TEXT).unwrap_or_else(|| panic!("{view:?}: the straight label draws"));
        rig.mode.set_area_label(AreaId(0), Some(AreaLabel::new("Strip", style.curved())));
        let frame = rig.draw(&format!("curved_label_{i}"), view, Overlays::default());
        let (x0, y0, x1, y1) = extent(&frame, TEXT).unwrap_or_else(|| panic!("{view:?}: the curved label draws"));
        let (half_w, half_h) = (px(28.0), px(6.0));
        let mid = SIZE as f64 / 2.0;
        assert!(
            (y0 as f64) > mid - half_h && (y1 as f64) < mid + half_h,
            "{view:?}: within the strip's height, {:?}",
            (y0, y1)
        );
        assert!((x1 - x0) as f64 > half_w, "{view:?}: spread along the strip, {:?}", (x0, x1));
        assert!(
            x1 - x0 > s1 - s0,
            "{view:?}: wider than the straight label, {:?} vs {:?}",
            (x0, x1),
            (s0, s1)
        );
        assert!(
            (t1 - t0) as f64 > half_h,
            "{view:?}: the straight label about as tall as the strip too, {:?}",
            (t0, t1)
        );
        assert!((y1 - y0) as f64 > half_h, "{view:?}: and about as tall as the strip, {:?}", (y0, y1));
    }
}

//a path label draws turned along its path, diagonal here, and the same whichever way the path runs
#[test]
fn a_path_label_draws_along_its_path_either_way() {
    let Some(mut rig) = Rig::new("a_path_label_draws_along_its_path_either_way", Map::default()) else {
        return;
    };
    let font = test_font(&mut rig);
    let path: Vec<DVec3> = (0..=6)
        .map(|k| lat_lon_to_unit((-15.0 + 5.0 * k as f64).to_radians(), (-15.0 + 5.0 * k as f64).to_radians()))
        .collect();
    let style = LabelStyle::new(font, 14.0, TEXT);
    let mut extents = Vec::new();
    for (i, path) in [path.clone(), path.into_iter().rev().collect::<Vec<_>>()].into_iter().enumerate() {
        rig.labels = vec![Labels::new()];
        rig.labels[0].add(Label::along(to_points(&path).to_vec(), "Diagonal", style));
        let frame = rig.draw(&format!("path_label_{i}"), View::Flat(Projection::Equirectangular), Overlays::default());
        let (x0, y0, x1, y1) = extent(&frame, TEXT).expect("the path label draws");
        assert!(x1 - x0 > 30 && y1 - y0 > 30, "turned to the diagonal: {:?}", (x0, y0, x1, y1));
        let center = ((x0 + x1) as f32 / 2.0, (y0 + y1) as f32 / 2.0);
        assert!(
            (center.0 - SIZE as f32 / 2.0).abs() < 7.0 && (center.1 - SIZE as f32 / 2.0).abs() < 7.0,
            "centered on the path's middle, give or take the descender's pull on the ink: {center:?}"
        );
        extents.push((x0, y0, x1, y1, frame.count(TEXT)));
    }
    let (a, b) = (extents[0], extents[1]);
    assert!(
        a.0.abs_diff(b.0) <= 1 && a.1.abs_diff(b.1) <= 1 && a.4.abs_diff(b.4) * 20 < a.4,
        "the same text either way: {a:?} vs {b:?}"
    );
}

//warped text draws painted on the map: centered on its anchor at its em's size on screen where the view faces it in every view, twice as large zoomed in twice, whole across the flat map's seam, cut at the globe's limb rather than collapsed, and with its halo; it draws in the warped run under the flat labels
#[test]
fn warped_text_draws_painted_on_the_map() {
    let Some(mut rig) = Rig::new("warped_text_draws_painted_on_the_map", Map::default()) else {
        return;
    };
    let font = test_font(&mut rig);
    let em_rad = 40.0 * SPAN / SIZE as f64; //40 px at the view's middle
    let style = LabelStyle::warped(font, em_rad, TEXT).with_halo(HALO, 0.1);
    let mut set = Labels::new();
    let id = set.add(Label::new(to_point(DVec3::X), "HH", style));
    rig.labels.push(set);
    let mut widths = Vec::new();
    for (i, view) in VIEWS.into_iter().enumerate() {
        let frame = rig.draw(&format!("warped_{i}"), view, Overlays::default());
        let (x0, y0, x1, y1) = extent(&frame, TEXT).unwrap_or_else(|| panic!("{view:?}: the text draws"));
        let center = ((x0 + x1) as f32 / 2.0, (y0 + y1) as f32 / 2.0);
        assert!(
            (center.0 - SIZE as f32 / 2.0).abs() < 3.0 && (center.1 - SIZE as f32 / 2.0).abs() < 3.0,
            "{view:?}: centered, {center:?}"
        );
        assert!(
            x1 - x0 > 33 && x1 - x0 < 56 && y1 - y0 > 20 && y1 - y0 < 34,
            "{view:?}: two caps at 40 px, {:?}",
            (x0, y0, x1, y1)
        );
        assert!(frame.count(HALO) > 50, "{view:?}: its halo draws");
        widths.push(x1 - x0);
        let mut near = Viewport { view, ..Viewport::default() };
        near.set_anchor(0.0, 0.0, SPAN / 2.0);
        let frame = rig.draw_at(&format!("warped_near_{i}"), near, Overlays::default());
        let (x0, _, x1, _) = extent(&frame, TEXT).expect("draws zoomed in");
        assert!(
            ((x1 - x0) as f64 / widths[i] as f64 - 2.0).abs() < 0.2,
            "{view:?}: twice as wide zoomed in twice"
        );
    }
    rig.labels[0].set_anchor(id, to_point(lat_lon_to_unit(0.0, PI - 0.01)));
    let mut seam = Viewport::flat(Camera2D::default(), Projection::Equirectangular);
    seam.set_anchor(0.0, PI, SPAN);
    let frame = rig.draw_at("warped_seam", seam, Overlays::default());
    let (x0, _, x1, _) = extent(&frame, TEXT).expect("draws across the seam");
    assert!((x1 - x0).abs_diff(widths[1]) <= 3, "whole across the seam: {:?}", (x0, x1));
    rig.labels[0].set_anchor(id, to_point(DVec3::X));
    let mut limb = Viewport::globe(crate::Camera::default());
    limb.set_anchor(0.0, 0.0, 3.0); //the whole disk in the frame
    let whole = rig.draw_at("warped_front", limb, Overlays::default());
    let horizon = (1.0 / limb.globe.eye().length()).acos();
    assert!(whole.count(TEXT) > 0);
    //the globe squashes the surface toward its rim to nothing, so a label large enough to show there: its near glyph in front, its far one behind
    rig.labels[0].set_style(id, LabelStyle::warped(font, 0.5, TEXT));
    rig.labels[0].set_anchor(id, to_point(lat_lon_to_unit(0.0, horizon - 0.1)));
    let frame = rig.draw_at("warped_limb", limb, Overlays::default());
    let (x0, _, x1, _) = extent(&frame, TEXT).expect("its near side draws");
    assert!(x1 > SIZE / 2 && x1 - x0 < SIZE / 3, "up to the rim: {:?}", (x0, x1));
}

//a decal is a disk or icon painted on the map: its radius in radians at the view's scale, larger toward the Mercator pole as the map stretches, cut at the globe's limb where its center has gone behind, and drawn with the flat sprites of its set in their order
#[test]
fn decals_draw_painted_on_the_map() {
    let Some(mut rig) = Rig::new("decals_draw_painted_on_the_map", Map::default()) else {
        return;
    };
    let set = rig.add_markers();
    let radius = 0.1;
    let decal = MarkerStyle::disk(FILL, 0.0).with_size(MarkerSize::decal(radius));
    let id = rig.markers[set].add(Marker::new(to_point(DVec3::X), decal));
    let r = radius * SIZE as f64 / SPAN;
    for view in VIEWS {
        let drawn = rig.draw(&format!("decal_{view:?}"), view, Overlays::default()).count(FILL) as f64;
        let core = PI * (0.72 * r).powi(2); //the disk's unshaded core
        assert!(
            (drawn / core - 1.0).abs() < 0.2,
            "{view:?}: radius_rad at the view's scale: {drawn} vs {core}"
        );
    }
    let lat: f64 = 0.8;
    let params = crate::ProjectionParams::default();
    let north = Viewport::flat(
        Camera2D {
            center_y: Projection::Mercator.lat_to_y(lat, params),
            height: SPAN,
            ..Camera2D::default()
        },
        Projection::Mercator,
    );
    rig.markers[set].set_pos(id, to_point(lat_lon_to_unit(lat, 0.0)));
    let up = rig.draw_at("decal_mercator_north", north, Overlays::default()).count(FILL) as f64;
    let stretch = 1.0 / lat.cos();
    let core = PI * (0.72 * r * stretch).powi(2);
    assert!((up / core - 1.0).abs() < 0.25, "stretched by sec(lat) both ways: {up} vs {core}");
    let mut limb = Viewport::globe(crate::Camera::default());
    limb.set_anchor(0.0, 0.0, 3.0); //the whole disk in the frame
    let horizon = (1.0 / limb.globe.eye().length()).acos();
    //the globe squashes the surface toward its rim to nothing, so decals large enough to show there
    let large = MarkerStyle::disk(FILL, 0.0).with_size(MarkerSize::decal(0.5));
    rig.markers[set].set_style(id, large);
    rig.markers[set].set_pos(id, to_point(DVec3::X));
    let facing = rig.draw_at("decal_facing", limb, Overlays::default()).count(FILL);
    rig.markers[set].set_pos(id, to_point(lat_lon_to_unit(0.0, horizon - 0.2)));
    let straddling = rig.draw_at("decal_straddling", limb, Overlays::default()).count(FILL);
    rig.markers[set].set_pos(id, to_point(lat_lon_to_unit(0.0, horizon + 0.12)));
    let behind = rig.draw_at("decal_limb", limb, Overlays::default()).count(FILL);
    assert!(straddling > 0 && straddling < facing / 2, "its near part draws: {straddling} of {facing}");
    assert!(
        behind > 0 && behind < straddling / 2,
        "its center behind, the sliver in front draws, its far side cut rather than folded over the disk: {behind}"
    );
    rig.markers[set].set_pos(id, to_point(lat_lon_to_unit(0.0, horizon + 0.6)));
    assert_eq!(
        rig.draw_at("decal_behind", limb, Overlays::default()).count(FILL),
        0,
        "wholly behind, nothing"
    );
}

//a minified background image draws its texels' average rather than aliasing, also along the column where its longitude wraps
#[test]
fn background_minifies_without_aliasing_or_seam() {
    let Some(mut rig) = Rig::new("background_minifies_without_aliasing_or_seam", Map::default()) else {
        return;
    };
    //the northern half a one-texel black/white checker, the southern plain white: dense enough to be minified about threefold at SPAN
    let (w, h) = (4096, 2048);
    let rgba = (0..h)
        .flat_map(|y| (0..w).map(move |x| if y >= h / 2 || (x + y) % 2 == 0 { [255u8; 4] } else { [0, 0, 0, 255] }))
        .flatten()
        .collect();
    let background = BackgroundFrame {
        image: Arc::new(DecodedImage { width: w, height: h, rgba }),
        placement: ImagePlacement {
            lon_offset: 0.003 - PI, //the image wraps just off lon 0, mid-frame and off the 2×2 pixel quads derivatives are taken over
            ..ImagePlacement::default()
        },
    };
    rig.core.set_background("checker", background);
    rig.mode.set_background(Some("checker"));
    let mid = SIZE / 2;
    for (i, view) in VIEWS.into_iter().enumerate() {
        let frame = rig.draw(&format!("background_minified_{i}"), view, Overlays::default());
        for y in (mid - 60..mid - 8).chain(mid + 8..mid + 60) {
            for x in mid - 60..mid + 60 {
                let gray = frame.at(x, y)[0];
                let (want, tolerance) = if y < mid { (128, 24) } else { (255, 8) };
                assert!(gray.abs_diff(want) <= tolerance, "{view:?}: ({x}, {y}) is {gray}, not about {want}");
            }
        }
    }
}

//a .bruhl file's background, a PNG decoded by load_background, draws only within its band of latitude, north of the frame's center, in every view and in either image projection
#[test]
fn a_file_background_draws_within_its_band() {
    let Some(mut rig) = Rig::new("a_file_background_draws_within_its_band", Map::default()) else {
        return;
    };
    let mut png = Vec::new();
    image::RgbaImage::from_pixel(8, 4, image::Rgba([255, 0, 255, 255]))
        .write_to(&mut std::io::Cursor::new(&mut png), image::ImageFormat::Png)
        .unwrap();
    for projection in [ImageProjection::Equirectangular, ImageProjection::Mercator] {
        let background = Background {
            id: "band".to_owned(),
            placement: ImagePlacement {
                projection,
                top_lat: 0.45,
                bottom_lat: 0.15,
                lon_offset: 0.0,
            },
            image: png.clone().into(),
        };
        rig.core.load_background(&background).unwrap();
        rig.mode.set_background(Some("band"));
        for (i, view) in VIEWS.into_iter().enumerate() {
            let frame = rig.draw(&format!("file_background_{projection:?}_{i}"), view, Overlays::default());
            let mid = SIZE / 2;
            assert!(frame.is(mid, mid - 50, OTHER_FILL), "{projection:?} {view:?}: lat 0.25 is in the band");
            let south = (mid - 15..SIZE).flat_map(|y| (0..SIZE).map(move |x| (x, y)));
            assert!(
                south.into_iter().all(|(x, y)| !frame.is(x, y, OTHER_FILL)),
                "{projection:?} {view:?}: nothing south of lat 0.07"
            );
        }
    }
    rig.mode.set_background(Some("elsewhere"));
    let frame = rig.draw("file_background_unknown", View::Globe, Overlays::default());
    assert_eq!(frame.count(OTHER_FILL), 0, "an id not in the pool draws nothing");
}

//markers and labels draw by z across their sets: a label on a z above a marker's draws over it, one below under it, and a hiding marker on a label's z gives way to a label of higher priority there
#[test]
fn labels_and_markers_draw_and_place_by_z() {
    let Some(mut rig) = Rig::new("labels_and_markers_draw_and_place_by_z", Map::default()) else {
        return;
    };
    let font = test_font(&mut rig);
    let set = rig.add_markers();
    let disk = rig.markers[set].add(Marker::new(to_point(DVec3::X), MarkerStyle::disk(FILL, 40.0)));
    let mut labels = Labels::new();
    let text = labels.add(Label::new(to_point(DVec3::X), "HH", LabelStyle::new(font, 40.0, OTHER_FILL)));
    rig.labels.push(labels);
    let over = rig.draw("label_over", View::Globe, Overlays::default()).count(OTHER_FILL);
    assert!(over > 50, "a label at LABEL_Z over a marker at MARKER_Z");
    rig.labels[0].set_z(text, MARKER_Z - 1);
    let frame = rig.draw("label_under", View::Globe, Overlays::default());
    assert!(frame.count(OTHER_FILL) == 0 && frame.count(FILL) > 50, "under the marker");
    rig.labels[0].set_z(text, MARKER_Z);
    rig.labels[0].set_priority(text, 1);
    rig.markers[set].set_collision(disk, Collision::Hide);
    let frame = rig.draw("marker_hidden", View::Globe, Overlays::default());
    assert!(frame.count(FILL) == 0 && frame.count(OTHER_FILL) > 50, "the hiding marker gives way");
}

//zoomed in as far as the globe goes, its eye is so near the surface that a long chord's sag below its arc would move it across the screen: the line shader cuts each arc to the part on screen, which then lies where its arc does
#[test]
fn a_long_line_stays_on_its_arc_at_the_deepest_zoom() {
    let Some(mut rig) = Rig::new("a_long_line_stays_on_its_arc_at_the_deepest_zoom", Map::default()) else {
        return;
    };
    let set = rig.add_markers();
    let lon = 0.3 * crate::MIN_SPAN; //off the view's middle, where a sag shows the most
    rig.markers[set].add_path(
        vec![Point::from_lat_lon(-1.2, lon), Point::from_lat_lon(1.2, lon)],
        LineStyle::solid(FILL, 3.0),
    );
    let mut viewport = Viewport {
        min_span: crate::MIN_SPAN,
        ..Viewport::globe(crate::Camera::default())
    };
    viewport.set_anchor(0.21, 0.0, crate::MIN_SPAN);
    let frame = rig.draw_at("long_line_deepest", viewport, Overlays::default());
    let rect = Rect::new(ScreenPos::new(0.0, 0.0), SIZE as f32, SIZE as f32);
    let at = crate::pick::Screen::new(Vec2::ZERO, rect, &viewport)
        .unwrap()
        .project_on_map(lat_lon_to_unit(0.21, lon))
        .unwrap();
    let row = at.y.round() as u32;
    let drawn: Vec<u32> = (0..SIZE).filter(|&x| frame.is(x, row, FILL)).collect();
    assert!(!drawn.is_empty(), "the line is drawn");
    let middle = drawn.iter().sum::<u32>() as f64 / drawn.len() as f64 + 0.5;
    assert!((middle - at.x).abs() < 1.0, "drawn at x {middle}, its arc at {}", at.x);
}

//zoomed in as far as any view goes, a fill ends where its edges are: every pixel the CPU puts clearly in or out of the square, its neighbors too, is drawn so. the fill test's edge planes once came from crossing two f32 unit vectors a few hundred meters apart, which tilted them by several pixels here and left specks along the rays through a corner
#[test]
fn fills_end_on_their_edges_at_the_deepest_zoom() {
    let (lat, lon, half) = (40.7, -74.0, 0.005); //edges under a kilometer, as a county's often are
    let map = square_around(lat, lon, half);
    let corners: Vec<DVec3> = map.vertices().iter().map(|v| dvec(v.pos)).collect();
    let Some(mut rig) = Rig::new("fills_end_on_their_edges_at_the_deepest_zoom", square_around(lat, lon, half)) else {
        return;
    };
    rig.mode.set_area_colors(&[FILL, OTHER_FILL]);
    style_all_edges(&mut rig.mode, None);
    let rect = Rect::new(ScreenPos::new(0.0, 0.0), SIZE as f32, SIZE as f32);
    for (i, view) in VIEWS.into_iter().enumerate() {
        let mut viewport = Viewport {
            view,
            min_span: crate::MIN_SPAN,
            ..Viewport::default()
        };
        viewport.set_anchor((lat + half).to_radians(), (lon + half).to_radians(), crate::MIN_SPAN); //on a corner, two edges across the frame
        let frame = rig.draw_at(&format!("deepest_fill_{i}"), viewport, Overlays::default());
        let inside: Vec<Option<bool>> = (0..SIZE * SIZE)
            .map(|k| {
                let at = Vec2::new((k % SIZE) as f32 + 0.5, (k / SIZE) as f32 + 0.5);
                let hit = crate::cursor_to_surface(screen_pos(at), rect, &viewport.clamped(1.0))?;
                let left_of_every_edge = (0..4).all(|k| dvec(hit).dot(corners[k].cross(corners[(k + 1) % 4] - corners[k])) > 0.0);
                Some(left_of_every_edge)
            })
            .collect();
        let (mut checked, mut wrong) = (0, 0);
        for y in 1..SIZE - 1 {
            for x in 1..SIZE - 1 {
                let here = inside[(y * SIZE + x) as usize];
                let clear = here.is_some() && (0..9).all(|n| inside[((y + n / 3 - 1) * SIZE + x + n % 3 - 1) as usize] == here);
                if clear {
                    checked += 1;
                    wrong += (frame.is(x, y, FILL) != here.unwrap()) as usize;
                }
            }
        }
        assert!(checked > (SIZE * SIZE / 2) as usize, "{view:?}: {checked} pixels checked");
        assert_eq!(wrong, 0, "{view:?}: pixels filled on the wrong side of an edge");
    }
}
