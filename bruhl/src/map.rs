use crate::{
    render::{
        ArcLayer, ArcProgram, BackgroundFrame, BackgroundLayer, BackgroundProgram, FacesLayer, FacesProgram, GlobeLayer, GlobeProgram,
        GraticuleLayer, GraticuleProgram, OverlayArc, OverlayPoint, ProjectionParams, VertexLayer, VertexProgram, View, Viewport,
        arcs::{ArcVertex, EDGE_COLOR, push_arc},
        default_light_dir,
        faces::FaceInstance,
        vertices::{VERTEX_COLOR, VertexInstance, push_instances},
    },
    scene::{ColorSpan, FaceMeta, Scene},
};
use glam::{Mat4, Vec2, Vec3};
use std::{collections::HashMap, sync::Arc};

pub const DEFAULT_EPSILON: f64 = 1e-3; //default minimum feature size; the embedder overrides it via set_epsilon to match its own topology tolerance; TODO max/min limits
const DEFAULT_BACKGROUND: [f32; 4] = [0.22, 0.38, 0.62, 1.0]; //the default surface colour of the unlit globe/map; matches the former hard-coded globe.wgsl base

//the shared, view-independent renderer state: the GPU programs (pipelines + view-independent buffers), the retained Scene, the appearance (default colours + per-tag overrides), and the baked face fill geometry + per-face instances. one Bruhl feeds any number of MapViews, each drawing the same scene in its own view/camera
pub struct Bruhl {
    //shared GPU programs, one per pass
    globe: GlobeProgram,
    background: BackgroundProgram,
    faces: FacesProgram,
    graticule: GraticuleProgram,
    arcs: ArcProgram,
    vertices: VertexProgram,
    //retained model + appearance
    scene: Arc<Scene>,
    epsilon: f64,                      //minimum feature size, the single tolerance derived values come from
    graticule_color: Option<[f32; 4]>, //the line colour; None hides the graticule
    background_frame: Option<BackgroundFrame>,
    colors: Colors,
    point_overrides: HashMap<u64, [f32; 4]>, //vertex tag -> colour, overriding colors.point
    arc_overrides: HashMap<u64, [f32; 4]>,   //edge tag -> colour, overriding colors.arc
    face_overrides: HashMap<u64, [f32; 4]>,  //polyarea tag -> colour, overriding colors.face
    color_gen: u64, //a counter bumped on any colour/override change that touches resolved geometry; each MapView re-resolves its static arc/vertex colours when it sees this move, and the core rebuilds its face instances on the same signal
    //baked face state, view-independent: the membership test runs on unit-sphere points in both views, so this is keyed only on the scene revision (+ colour gen for the instances)
    faces_built_rev: Option<u64>,
    faces_color_gen: Option<u64>,
    face_meta: Vec<FaceMeta>,
    face_instance_count: u32,
}

//one view of a shared Bruhl: its active view + cameras (a Viewport), the per-pass per-view GPU layers (camera uniforms + view-dependent line/sprite buffers), and the view-dependent arc/point tessellation. a MapView draws the core's scene in its own projection without disturbing any other view's GPU state
pub struct MapView {
    viewport: Viewport, //this view's active view plus both cameras
    globe: GlobeLayer,
    background: BackgroundLayer,
    faces: FacesLayer,
    graticule: GraticuleLayer,
    arcs: ArcLayer,
    vertices: VertexLayer,
    last_built: Option<(u64, View, ProjectionParams)>, //(scene revision, view, projection params) the retained buffers were last tessellated for; a change re-bakes them
    applied_color_gen: Option<u64>,                    //the core colour generation the static arc/vertex colours were last resolved for
    //cached tessellated geometry with placeholder colours, plus the per-feature spans the recolour pass writes into. rebuilt only when last_built changes
    arc_verts: Vec<ArcVertex>,
    arc_spans: Vec<ColorSpan>,
    point_insts: Vec<VertexInstance>,
    point_spans: Vec<ColorSpan>,
    arc_static_count: u32,
    vertex_static_count: u32,
    //per-frame transient counts carried from prepare to paint
    arc_dynamic_count: u32,
    vertex_dynamic_count: u32,
    graticule_flat_count: u32,
}

//Bruhl's default feature colours; a feature uses its default unless the embedder overrides it by tag
struct Colors {
    background: [f32; 4], //the globe/flat-map surface
    point: [f32; 4],      //vertices with no per-tag override
    arc: [f32; 4],        //edges with no per-tag override
    face: [f32; 4],       //polyareas with no per-tag override; transparent by default, so nothing is filled until the embedder colours a face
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
            scene: Arc::new(Scene::new()),
            epsilon: DEFAULT_EPSILON,
            graticule_color: None,
            background_frame: None,
            colors: Colors::default(),
            point_overrides: HashMap::new(),
            arc_overrides: HashMap::new(),
            face_overrides: HashMap::new(),
            color_gen: 0,
            faces_built_rev: None,
            faces_color_gen: None,
            face_meta: Vec::new(),
            face_instance_count: 0,
        }
    }

    //retained geometry; each MapView re-tessellates on its own when the scene revision (or its view/params) changes
    pub fn set_scene(&mut self, scene: Arc<Scene>) {
        self.scene = scene;
    }

    //the wrapped reference image, or None to draw only the plain shaded globe
    pub fn set_background(&mut self, background: Option<BackgroundFrame>) {
        self.background_frame = background;
    }

    //the default colour for polyareas that carry no per-tag override; transparent by default, so faces are filled only where the embedder overrides them
    pub fn set_face_color(&mut self, color: [f32; 4]) {
        self.colors.face = color;
        self.color_gen += 1;
    }

    //the minimum feature size (the embedder's topology tolerance). derived values like the face pass's exterior-reference nudge follow from it, so it must match the CPU picking tolerance
    pub fn set_epsilon(&mut self, epsilon: f64) {
        self.epsilon = epsilon;
    }

    //the graticule line colour, or None to hide it
    pub fn set_graticule(&mut self, color: Option<[f32; 4]>) {
        self.graticule_color = color;
    }

    //the unlit globe/flat-map surface colour. pushed to the globe pass every frame, so no rebuild is needed
    pub fn set_background_color(&mut self, color: [f32; 4]) {
        self.colors.background = color;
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

    //bake the shared, view-independent state for this frame: the face fill geometry + instances (re-baked only on a scene/colour change) and the background texture (re-uploaded only when the image changes). cheap and idempotent id nothing changed
    pub fn prepare(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        let rev = self.scene.revision();
        let geometry_changed = self.faces_built_rev != Some(rev);
        if geometry_changed {
            let (face_points, face_cycles, face_meta) = self.scene.bake_faces(self.epsilon * 0.25);
            self.face_meta = face_meta;
            self.faces.upload_geometry(device, queue, &face_points, &face_cycles);
            self.faces_built_rev = Some(rev);
        }
        if geometry_changed || self.faces_color_gen != Some(self.color_gen) {
            let instances = self.face_instances();
            self.face_instance_count = self.faces.upload_instances(device, queue, &instances);
            self.faces_color_gen = Some(self.color_gen);
        }
        if let Some(bg) = &self.background_frame {
            self.background.ensure_texture(device, queue, &bg.image);
        }
    }

    //exterior-reference nudge off a boundary edge for the face pass, a quarter of the feature size so it can never overshoot the thinnest legal feature
    fn reference_offset(&self) -> f32 {
        (self.epsilon * 0.25) as f32
    }

    //build the instance list for the faces pass: one per polyarea whose resolved colour isn't transparent
    fn face_instances(&self) -> Vec<FaceInstance> {
        self.face_meta
            .iter()
            .filter_map(|m| {
                let color = self.face_overrides.get(&m.tag).copied().unwrap_or(self.colors.face);
                (color[3] > 0.0).then_some(FaceInstance {
                    cap: [m.cap_center[0], m.cap_center[1], m.cap_center[2], m.cap_radius],
                    bbox: m.bbox,
                    color,
                    meta: [m.cycle_start, m.cycle_count, m.flags, 0],
                })
            })
            .collect()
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
            applied_color_gen: None,
            arc_verts: Vec::new(),
            arc_spans: Vec::new(),
            point_insts: Vec::new(),
            point_spans: Vec::new(),
            arc_static_count: 0,
            vertex_static_count: 0,
            arc_dynamic_count: 0,
            vertex_dynamic_count: 0,
            graticule_flat_count: 0,
        }
    }

    //set both cameras; drives this view's camera uniforms and flat-view tessellation params
    pub fn set_viewport(&mut self, viewport: Viewport) {
        self.viewport = viewport;
    }

    //upload this view's retained state plus this frame's ephemeral overlays; call after the core's prepare and before this view's paint. re-tessellates the retained scene only when it (or this view's view/params) changed. viewport_px is this view's render-target size in physical pixels. the overlays are world-space arcs/points; the view tessellates and projects them for its active view
    pub fn prepare(
        &mut self,
        core: &Bruhl,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        viewport_px: Vec2,
        arc_overlay: &[OverlayArc],
        point_overlay: &[OverlayPoint],
    ) {
        let aspect = if viewport_px.y > 0.0 {
            (viewport_px.x / viewport_px.y) as f64
        } else {
            1.0
        };
        let params = self.viewport.flat.params;
        let view = self.viewport.view;
        let cam = CameraFrame::build(&self.viewport, aspect, viewport_px);
        //re-tessellate only on a geometry/view/params change; recolour (cheap, no densify) on that or any colour change
        let key = (core.scene.revision(), view, params);
        let geometry_changed = self.last_built != Some(key);
        if geometry_changed {
            (self.arc_verts, self.arc_spans) = core.scene.tessellate_arcs(view, params);
            (self.point_insts, self.point_spans) = core.scene.tessellate_points(view, params);
            self.arc_static_count = self.arc_verts.len() as u32;
            self.vertex_static_count = self.point_insts.len() as u32;
            self.last_built = Some(key);
        }
        if geometry_changed || self.applied_color_gen != Some(core.color_gen) {
            self.apply_colors(core);
            self.arcs.upload_static(device, queue, &self.arc_verts);
            self.vertices.upload_static(device, queue, &self.point_insts);
            self.applied_color_gen = Some(core.color_gen);
        }
        self.globe.prepare(queue, &cam, core.colors.background);
        if let Some(bg) = &core.background_frame {
            self.background.prepare(queue, &cam, bg);
        }
        self.faces.prepare(queue, &cam, core.reference_offset());
        self.graticule_flat_count = match core.graticule_color {
            Some(color) => self.graticule.prepare(queue, &cam, color, params),
            None => 0,
        };
        let mut arc_verts = Vec::new();
        for o in arc_overlay {
            push_arc(&mut arc_verts, o.a, o.b, o.color, view, params);
        }
        let mut point_verts = Vec::new();
        for o in point_overlay {
            push_instances(&mut point_verts, o.pos, o.color, o.radius, view, params);
        }
        self.arc_dynamic_count = self.arcs.prepare(device, queue, &cam, &arc_verts);
        self.vertex_dynamic_count = self.vertices.prepare(device, queue, &cam, &point_verts);
    }

    //resolve every static feature's colour (override, else default) into the cached geometry, in place, reading the core's colours. walks the per-feature spans, so it never re-tessellates
    fn apply_colors(&mut self, core: &Bruhl) {
        for &(tag, start, len) in &self.arc_spans {
            let c = core.arc_overrides.get(&tag).copied().unwrap_or(core.colors.arc);
            for v in &mut self.arc_verts[start..start + len] {
                v.color = c;
            }
        }
        for &(tag, start, len) in &self.point_spans {
            let c = core.point_overrides.get(&tag).copied().unwrap_or(core.colors.point);
            for inst in &mut self.point_insts[start..start + len] {
                inst.color = c;
            }
        }
    }

    //draw order: shaded globe, background image, face fills, graticule, edges, vertex sprites. draws with the shared core's pipelines + face geometry and this view's own camera/buffers
    pub fn paint(&self, core: &Bruhl, render_pass: &mut wgpu::RenderPass<'static>) {
        self.globe.paint(render_pass, &core.globe);
        if core.background_frame.is_some() {
            self.background.paint(render_pass, &core.background);
        }
        self.faces.paint(render_pass, &core.faces, core.face_instance_count);
        if core.graticule_color.is_some() {
            self.graticule
                .paint(render_pass, &core.graticule, self.viewport.view, self.graticule_flat_count);
        }
        self.arcs.paint(render_pass, &core.arcs, self.arc_static_count, self.arc_dynamic_count);
        self.vertices
            .paint(render_pass, &core.vertices, self.vertex_static_count, self.vertex_dynamic_count);
    }
}
