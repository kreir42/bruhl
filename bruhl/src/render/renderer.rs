use crate::{
    map::Map,
    render::{
        ArcLayer, ArcProgram, BackgroundFrame, BackgroundLayer, BackgroundProgram, ColorSpan, FacesLayer, FacesProgram, GlobeLayer, GlobeProgram,
        GraticuleLayer, GraticuleProgram, OverlayArc, OverlayPoint, Point, ProjectionParams, VertexLayer, VertexProgram, View, Viewport,
        arcs::{ArcVertex, EDGE_COLOR, push_arc, tessellate_arcs},
        default_light_dir,
        faces::{FaceInstance, FaceMeta, bake_faces},
        vertices::{VERTEX_COLOR, VertexInstance, push_instances, tessellate_points},
    },
    sphere::primitives::{arc_is_well_defined, is_unit},
};
use glam::{Mat4, Vec2, Vec3};
use std::{
    collections::HashMap,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
};

pub const DEFAULT_EPSILON: f64 = 1e-3; //default minimum feature size; the embedder overrides it via set_epsilon to match its own topology tolerance; TODO max/min limits
const DEFAULT_BACKGROUND: [f32; 4] = [0.22, 0.38, 0.62, 1.0]; //the default surface colour of the unlit globe/map; matches the former hard-coded globe.wgsl base

static NEXT_MODE_ID: AtomicU64 = AtomicU64::new(0); //hands each MapMode a process-unique id

//the shared, view and mode-independent renderer state: the GPU programs (pipelines + view-independent buffers), the Map being drawn, the retained points, the background image pool, and the baked face boundary geometry
pub struct Bruhl {
    //shared GPU programs, one per pass
    globe: GlobeProgram,
    background: BackgroundProgram,
    faces: FacesProgram,
    graticule: GraticuleProgram,
    arcs: ArcProgram,
    vertices: VertexProgram,
    //retained model
    map: Arc<Map>,
    points: Vec<Point>,
    points_gen: u64,                            //bumped by set_points; a MapView re-tessellates its sprites when it sees this move
    epsilon: f64,                               //minimum feature size, the single tolerance derived values come from
    backgrounds: HashMap<u32, BackgroundFrame>, //reference image pool keyed by id; a MapMode draws one by id, and several modes/views can share one upload
    //baked face boundary geometry, view and colour-independent: the membership test runs on unit-sphere points in both views, so this is keyed only on the map id. each MapView turns face_meta into its own coloured instances under its MapMode
    faces_built_for: Option<u64>,
    face_meta: Vec<FaceMeta>,
}

//one map configuration: what to draw and in what colours, independent of any camera or projection
pub struct MapMode {
    id: u64,                           //process-unique; a MapView keys its recolour cache on (id, color_gen)
    background: Option<u32>,           //which background pool id to draw, or None for no reference image
    graticule_color: Option<[f32; 4]>, //the line colour; None hides the graticule
    colors: Colors,
    point_overrides: HashMap<u64, [f32; 4]>, //vertex tag -> colour, overriding colors.point
    arc_overrides: HashMap<u64, [f32; 4]>,   //edge tag -> colour, overriding colors.arc
    face_overrides: HashMap<u64, [f32; 4]>,  //area tag -> colour, overriding colors.face
    color_gen: u64, //bumped on any colour/override change that touches resolved geometry; a MapView re-resolves its static arc/vertex colours and rebuilds its face instances when it sees this (or the mode id) move
}

//one view of a shared Bruhl under a given MapMode: its active view + cameras (a Viewport), the per-pass per-view GPU layers (camera uniforms + view-dependent line/sprite/face buffers), and the view-dependent arc/point tessellation. a MapView draws the core's map in its own projection without disturbing any other view's GPU state
pub struct MapView {
    viewport: Viewport, //this view's active view plus both cameras
    globe: GlobeLayer,
    background: BackgroundLayer,
    faces: FacesLayer,
    graticule: GraticuleLayer,
    arcs: ArcLayer,
    vertices: VertexLayer,
    last_built: Option<(u64, u64, View, ProjectionParams)>, //(map id, points generation, view, projection params) the retained positions were last tessellated for; a change re-bakes them
    applied: Option<(u64, u64)>,                            //(mode id, colour generation) the static colours + face instances were last resolved for
    //cached tessellated geometry with placeholder colours, plus the per-feature spans the recolour pass writes into. rebuilt only when last_built changes
    arc_verts: Vec<ArcVertex>,
    arc_spans: Vec<ColorSpan>,
    point_insts: Vec<VertexInstance>,
    point_spans: Vec<ColorSpan>,
    arc_static_count: u32,
    vertex_static_count: u32,
    //per-frame transient counts/flags carried from prepare to paint
    arc_dynamic_count: u32,
    vertex_dynamic_count: u32,
    graticule_flat_count: u32,
    graticule_on: bool,         //whether the active mode draws a graticule (the flat count is 0 on the globe even when on)
    background_id: Option<u32>, //the background pool id this frame's prepare staged, or None if the mode drew no image
}

//one view's ephemeral, world-space overlays for a frame: interaction feedback (hover highlights, ghost geometry) tessellated and projected fresh each frame, never retained. empty by default
#[derive(Clone, Copy, Default)]
pub struct Overlays<'a> {
    pub arcs: &'a [OverlayArc],
    pub points: &'a [OverlayPoint],
}

//a MapMode's default feature colours; a feature uses its default unless the embedder overrides it by tag
struct Colors {
    background: [f32; 4], //the globe/flat-map surface
    point: [f32; 4],      //vertices with no per-tag override
    arc: [f32; 4],        //edges with no per-tag override
    face: [f32; 4],       //areas with no per-tag override; transparent by default, so nothing is filled until the embedder colours a face
}

impl Default for Colors {
    fn default() -> Self {
        Self {
            background: DEFAULT_BACKGROUND,
            point: VERTEX_COLOR,
            arc: EDGE_COLOR,
            face: [0.0, 0.0, 0.0, 0.0],
        }
    }
}

//camera-derived uniforms shared across passes for one frame, built once by a MapView from its active view's camera and handed to every layer
pub(crate) struct CameraFrame {
    pub view_proj: Mat4,
    pub eye: Vec3,     //camera world position (origin in the flat view)
    pub eye_dir: Vec3, //normalized view direction
    pub horizon: f32,  //sphere visibility cutoff; -1 in the flat view keeps every position visible
    pub center_lon: f32,
    pub proj_param: f32, //flat-mode projection tunable (see render::flat); 0 in the globe view
    pub viewport: Vec2,  //physical pixels
    pub light_dir: Vec3,
    pub view: View,
}

impl CameraFrame {
    pub fn build(vp: &Viewport, aspect: f64, viewport_px: Vec2) -> Self {
        let (view_proj, eye, eye_dir, horizon, center_lon) = match vp.view {
            View::Globe => {
                let eye = vp.globe.eye_f32();
                (vp.globe.view_proj_f32(aspect), eye, eye.normalize(), 1.0 / eye.length().max(1.001), 0.0)
            }
            //in the flat view there is no far side: eye_dir = +Z against z = 0 map positions and horizon = -1 keep every visibility test positive
            View::Flat(_) => (vp.flat.view_proj_f32(aspect), Vec3::ZERO, Vec3::Z, -1.0, vp.flat.center_lon as f32),
        };
        let proj_param = match vp.view {
            View::Globe => 0.0,
            View::Flat(p) => vp.flat.params.shader_param(p),
        };
        Self {
            view_proj,
            eye,
            eye_dir,
            horizon,
            center_lon,
            proj_param,
            viewport: viewport_px,
            light_dir: default_light_dir(&vp.globe),
            view: vp.view,
        }
    }
}

impl Bruhl {
    pub fn new(device: &wgpu::Device, target_format: wgpu::TextureFormat) -> Self {
        Self {
            globe: GlobeProgram::new(device, target_format),
            background: BackgroundProgram::new(device, target_format),
            faces: FacesProgram::new(device, target_format),
            graticule: GraticuleProgram::new(device, target_format),
            arcs: ArcProgram::new(device, target_format),
            vertices: VertexProgram::new(device, target_format),
            map: Arc::new(Map::default()),
            points: Vec::new(),
            points_gen: 0,
            epsilon: DEFAULT_EPSILON,
            backgrounds: HashMap::new(),
            faces_built_for: None,
            face_meta: Vec::new(),
        }
    }

    //the map to draw; each MapView re-tessellates on its own when the map id (or its view/params) changes
    pub fn set_map(&mut self, map: Arc<Map>) {
        self.map = map;
    }

    pub fn map(&self) -> &Arc<Map> {
        &self.map
    }

    //the retained sprites, whole-replace. every call re-tessellates each view's sprites, so call it on a change rather than every frame
    pub fn set_points(&mut self, points: Vec<Point>) {
        debug_assert!(points.iter().all(|p| is_unit(p.pos)), "Bruhl::set_points: a point is not a unit vector");
        self.points = points;
        self.points_gen += 1;
    }

    //add or replace a reference image in the pool under id; a MapMode draws it by selecting that id. the GPU texture is (re)uploaded by prepare, and shared by every mode/view that names the id
    pub fn set_background(&mut self, id: u32, background: BackgroundFrame) {
        self.backgrounds.insert(id, background);
    }

    //drop a reference image from the pool; its GPU texture is released on the next prepare. a no-op if the id was never added
    pub fn remove_background(&mut self, id: u32) {
        self.backgrounds.remove(&id);
    }

    //the minimum feature size (the embedder's topology tolerance). derived values like the face pass's exterior-reference nudge follow from it, so it must match the CPU picking tolerance
    pub fn set_epsilon(&mut self, epsilon: f64) {
        self.epsilon = epsilon;
    }

    //bake the shared, view-independent state for this frame: the face boundary geometry (re-baked only on a map change) and the background texture pool (re-uploaded only when an image changes, dropped when removed). cheap and idempotent if nothing changed
    pub fn prepare(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        let map_id = self.map.id();
        if self.faces_built_for != Some(map_id) {
            let (face_points, face_cycles, face_meta) = bake_faces(&self.map);
            self.face_meta = face_meta;
            self.faces.upload_geometry(device, queue, &face_points, &face_cycles);
            self.faces_built_for = Some(map_id);
        }
        self.background.sync(device, queue, &self.backgrounds);
    }

    //exterior-reference nudge off a boundary edge for the face pass, a quarter of the feature size so it can never overshoot the thinnest legal feature
    fn reference_offset(&self) -> f32 {
        (self.epsilon * 0.25) as f32
    }
}

impl Default for MapMode {
    fn default() -> Self {
        Self {
            id: NEXT_MODE_ID.fetch_add(1, Ordering::Relaxed),
            background: None,
            graticule_color: None,
            colors: Colors::default(),
            point_overrides: HashMap::new(),
            arc_overrides: HashMap::new(),
            face_overrides: HashMap::new(),
            color_gen: 0,
        }
    }
}

impl MapMode {
    pub fn new() -> Self {
        Self::default()
    }

    //which background pool id to draw, or None to draw only the plain shaded globe. the id must have been added to the Bruhl with set_background
    pub fn set_background(&mut self, id: Option<u32>) {
        self.background = id;
    }

    //the graticule line colour, or None to hide it
    pub fn set_graticule(&mut self, color: Option<[f32; 4]>) {
        self.graticule_color = color;
    }

    //the unlit globe/flat-map surface colour. pushed to the globe pass every frame, so no rebuild is needed
    pub fn set_background_color(&mut self, color: [f32; 4]) {
        self.colors.background = color;
    }

    //the default colour for areas that carry no per-tag override; transparent by default, so faces are filled only where the embedder overrides them
    pub fn set_face_color(&mut self, color: [f32; 4]) {
        self.colors.face = color;
        self.color_gen += 1;
    }

    //the default colour for vertices/edges that carry no per-tag override
    pub fn set_point_color(&mut self, color: [f32; 4]) {
        self.colors.point = color;
        self.color_gen += 1;
    }

    pub fn set_arc_color(&mut self, color: [f32; 4]) {
        self.colors.arc = color;
        self.color_gen += 1;
    }

    //replace the per-tag colour overrides wholesale. idempotent: a no-op replacement does not bump the colour generation, so this is safe to call every frame
    pub fn set_point_overrides(&mut self, overrides: HashMap<u64, [f32; 4]>) {
        if self.point_overrides != overrides {
            self.point_overrides = overrides;
            self.color_gen += 1;
        }
    }
    pub fn set_arc_overrides(&mut self, overrides: HashMap<u64, [f32; 4]>) {
        if self.arc_overrides != overrides {
            self.arc_overrides = overrides;
            self.color_gen += 1;
        }
    }
    pub fn set_face_overrides(&mut self, overrides: HashMap<u64, [f32; 4]>) {
        if self.face_overrides != overrides {
            self.face_overrides = overrides;
            self.color_gen += 1;
        }
    }
}

impl MapView {
    pub fn new(device: &wgpu::Device, core: &Bruhl) -> Self {
        Self {
            viewport: Viewport::default(),
            globe: GlobeLayer::new(device, &core.globe),
            background: BackgroundLayer::new(device, &core.background),
            faces: FacesLayer::new(device, &core.faces),
            graticule: GraticuleLayer::new(device, &core.graticule),
            arcs: ArcLayer::new(device, &core.arcs),
            vertices: VertexLayer::new(device, &core.vertices),
            last_built: None,
            applied: None,
            arc_verts: Vec::new(),
            arc_spans: Vec::new(),
            point_insts: Vec::new(),
            point_spans: Vec::new(),
            arc_static_count: 0,
            vertex_static_count: 0,
            arc_dynamic_count: 0,
            vertex_dynamic_count: 0,
            graticule_flat_count: 0,
            graticule_on: false,
            background_id: None,
        }
    }

    //set both cameras; drives this view's camera uniforms and flat-view tessellation params
    pub fn set_viewport(&mut self, viewport: Viewport) {
        self.viewport = viewport;
    }

    //upload this view's retained state under the given mode plus this frame's ephemeral overlays; call after the core's prepare and before this view's paint. re-tessellates positions only when the map/points/view/params changed; re-resolves colours + face instances only when the mode (or its colour generation) changed. viewport_px is this view's render-target size in physical pixels. the overlays are world-space arcs/points; the view tessellates and projects them for its active view
    pub fn prepare(&mut self, core: &Bruhl, mode: &MapMode, device: &wgpu::Device, queue: &wgpu::Queue, viewport_px: Vec2, overlays: Overlays) {
        let aspect = if viewport_px.y > 0.0 {
            (viewport_px.x / viewport_px.y) as f64
        } else {
            1.0
        };
        let params = self.viewport.flat.params;
        let view = self.viewport.view;
        let cam = CameraFrame::build(&self.viewport, aspect, viewport_px);
        //re-tessellate only on a geometry/view/params change; recolour (cheap, no densify) on that or a mode/colour change
        let key = (core.map.id(), core.points_gen, view, params);
        let geometry_changed = self.last_built != Some(key);
        if geometry_changed {
            (self.arc_verts, self.arc_spans) = tessellate_arcs(&core.map, view, params);
            (self.point_insts, self.point_spans) = tessellate_points(&core.points, view, params);
            self.arc_static_count = self.arc_verts.len() as u32;
            self.vertex_static_count = self.point_insts.len() as u32;
            self.last_built = Some(key);
        }
        let color_key = (mode.id, mode.color_gen);
        if geometry_changed || self.applied != Some(color_key) {
            self.apply_colors(mode);
            self.arcs.upload_static(device, queue, &self.arc_verts);
            self.vertices.upload_static(device, queue, &self.point_insts);
            let instances = self.face_instances(core, mode);
            self.faces.upload_instances(device, queue, &instances);
            self.applied = Some(color_key);
        }
        self.globe.prepare(queue, &cam, mode.colors.background);
        self.background_id = None;
        if let Some(id) = mode.background
            && let Some(bg) = core.backgrounds.get(&id)
        {
            self.background.prepare(queue, &cam, bg);
            self.background_id = Some(id);
        }
        self.faces.prepare(queue, &cam, core.reference_offset());
        self.graticule_on = mode.graticule_color.is_some();
        self.graticule_flat_count = match mode.graticule_color {
            Some(color) => self.graticule.prepare(queue, &cam, color, params),
            None => 0,
        };
        let mut arc_verts = Vec::new();
        for o in overlays.arcs {
            debug_assert!(is_unit(o.a) && is_unit(o.b), "overlay arc endpoint is not a unit vector");
            debug_assert!(arc_is_well_defined(o.a, o.b), "overlay arc has coincident or antipodal endpoints");
            push_arc(&mut arc_verts, o.a, o.b, o.color, view, params);
        }
        let mut point_verts = Vec::new();
        for o in overlays.points {
            debug_assert!(is_unit(o.pos), "overlay point is not a unit vector");
            push_instances(&mut point_verts, o.pos, o.color, o.radius, view, params);
        }
        self.arc_dynamic_count = self.arcs.prepare(device, queue, &cam, &arc_verts);
        self.vertex_dynamic_count = self.vertices.prepare(device, queue, &cam, &point_verts);
    }

    //resolve every static feature's colour (override, else default) into the cached geometry, in place, reading the mode's colours. walks the per-feature spans, so it never re-tessellates
    fn apply_colors(&mut self, mode: &MapMode) {
        for &(tag, start, len) in &self.arc_spans {
            let c = mode.arc_overrides.get(&tag).copied().unwrap_or(mode.colors.arc);
            for v in &mut self.arc_verts[start..start + len] {
                v.color = c;
            }
        }
        for &(tag, start, len) in &self.point_spans {
            let c = mode.point_overrides.get(&tag).copied().unwrap_or(mode.colors.point);
            for inst in &mut self.point_insts[start..start + len] {
                inst.color = c;
            }
        }
    }

    //build this view's instance list for the faces pass from the core's baked face metadata under this mode: one per area whose resolved colour isn't transparent
    fn face_instances(&self, core: &Bruhl, mode: &MapMode) -> Vec<FaceInstance> {
        core.face_meta
            .iter()
            .filter_map(|m| {
                let color = mode.face_overrides.get(&m.tag).copied().unwrap_or(mode.colors.face);
                (color[3] > 0.0).then_some(FaceInstance {
                    cap: [m.cap_center[0], m.cap_center[1], m.cap_center[2], m.cap_radius],
                    bbox: m.bbox,
                    color,
                    meta: [m.cycle_start, m.cycle_count, m.flags, 0],
                })
            })
            .collect()
    }

    //draw order: shaded globe, background image, face fills, graticule, edges, vertex sprites. draws with the shared core's pipelines + face geometry and this view's own camera/buffers, as staged by the last prepare
    pub fn paint(&self, core: &Bruhl, render_pass: &mut wgpu::RenderPass<'static>) {
        self.globe.paint(render_pass, &core.globe);
        if let Some(id) = self.background_id {
            self.background.paint(render_pass, &core.background, id);
        }
        self.faces.paint(render_pass, &core.faces);
        if self.graticule_on {
            self.graticule
                .paint(render_pass, &core.graticule, self.viewport.view, self.graticule_flat_count);
        }
        self.arcs.paint(render_pass, &core.arcs, self.arc_static_count, self.arc_dynamic_count);
        self.vertices
            .paint(render_pass, &core.vertices, self.vertex_static_count, self.vertex_dynamic_count);
    }
}
