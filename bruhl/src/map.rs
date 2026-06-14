use crate::{
    render::{
        ArcRenderResources, BackgroundFrame, BackgroundRenderResources, FacesFrame, FacesRenderResources, GlobeRenderResources,
        GraticuleRenderResources, OverlayArc, OverlayPoint, ProjectionParams, VertexRenderResources, View, Viewport,
        arcs::{ArcVertex, EDGE_COLOR, push_arc},
        default_light_dir,
        vertices::{VERTEX_COLOR, VertexInstance, push_instances},
    },
    scene::{ColorSpan, Scene},
};
use glam::{Mat4, Vec2, Vec3};
use std::{collections::HashMap, sync::Arc};

pub const DEFAULT_EPSILON: f64 = 1e-3; //default minimum feature size; the embedder overrides it via set_epsilon to match its own topology tolerance; TODO max/min limits
const DEFAULT_BACKGROUND: [f32; 4] = [0.22, 0.38, 0.62, 1.0]; //the default surface colour of the unlit globe/map; matches the former hard-coded globe.wgsl base

//Bruhl's default feature colours; a feature uses its default unless the embedder overrides it by tag
struct Colors {
    background: [f32; 4], //the globe/flat-map surface
    point: [f32; 4],      //vertices with no per-tag override
    arc: [f32; 4],        //edges with no per-tag override
}

impl Default for Colors {
    fn default() -> Self {
        Self {
            background: DEFAULT_BACKGROUND,
            point: VERTEX_COLOR,
            arc: EDGE_COLOR,
        }
    }
}

//camera-derived uniforms shared across passes for one frame, built once by Bruhl from the active view's camera and handed to every pass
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

//owns the GPU resources of every pass plus the retained draw state. everything has a default, so a fresh Bruhl draws an empty default-camera globe. the optional passes (background, graticule) are skipped while their state is None
pub struct Bruhl {
    globe: GlobeRenderResources,
    background: BackgroundRenderResources,
    faces: FacesRenderResources,
    graticule: GraticuleRenderResources,
    arcs: ArcRenderResources,
    vertices: VertexRenderResources,
    //retained draw state, set via the methods below; defaults draw an empty globe
    scene: Arc<Scene>,
    viewport: Viewport,
    background_frame: Option<BackgroundFrame>,
    face: FacesFrame,
    epsilon: f64,                                      //minimum feature size, the single tolerance derived values come from
    graticule_color: Option<[f32; 4]>,                 //the line colour; None hides the graticule
    last_built: Option<(u64, View, ProjectionParams)>, //(scene revision, view, projection params) the retained buffers were last tessellated for; a change re-bakes them
    //appearance: defaults + per-tag overrides. resolving colour is decoupled from tessellating geometry, so a recolour never re-bakes the static buffers
    colors: Colors,
    point_overrides: HashMap<u64, [f32; 4]>, //vertex tag -> colour, overriding colors.point
    arc_overrides: HashMap<u64, [f32; 4]>,   //edge tag -> colour, overriding colors.arc
    color_dirty: bool,                       //a default/override changed; the static colour buffers need re-resolving (but not re-tessellating)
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

impl Bruhl {
    pub fn new(device: &wgpu::Device, target_format: wgpu::TextureFormat) -> Self {
        Self {
            globe: GlobeRenderResources::new(device, target_format),
            background: BackgroundRenderResources::new(device, target_format),
            faces: FacesRenderResources::new(device, target_format),
            graticule: GraticuleRenderResources::new(device, target_format),
            arcs: ArcRenderResources::new(device, target_format),
            vertices: VertexRenderResources::new(device, target_format),
            scene: Arc::new(Scene::new()),
            viewport: Viewport::default(),
            background_frame: None,
            face: FacesFrame::default(),
            epsilon: DEFAULT_EPSILON,
            graticule_color: None,
            last_built: None,
            colors: Colors::default(),
            point_overrides: HashMap::new(),
            arc_overrides: HashMap::new(),
            color_dirty: true,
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

    //retained geometry; bruhl re-tessellates on its own when the scene revision (or the view/params) changes
    pub fn set_scene(&mut self, scene: Arc<Scene>) {
        self.scene = scene;
    }

    //the active view plus both cameras; drives the per-pass camera uniforms and the flat-view tessellation params
    pub fn set_viewport(&mut self, viewport: Viewport) {
        self.viewport = viewport;
    }

    //the wrapped reference image, or None to draw only the plain shaded globe
    pub fn set_background(&mut self, background: Option<BackgroundFrame>) {
        self.background_frame = background;
    }

    //the selected-face highlight (colour + boundary cycles); default is no selection
    pub fn set_face_highlight(&mut self, face: FacesFrame) {
        self.face = face;
    }

    //the minimum feature size (the embedder's topology tolerance). derived values like the face pass's exterior-reference nudge follow from it, so it must match the CPU picking tolerance
    pub fn set_epsilon(&mut self, epsilon: f64) {
        self.epsilon = epsilon;
    }

    //exterior-reference nudge off a boundary edge for the face pass, a quarter of the feature size so it can never overshoot the thinnest legal feature
    fn reference_offset(&self) -> f32 {
        (self.epsilon * 0.25) as f32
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
        self.color_dirty = true;
    }

    pub fn set_arc_color(&mut self, color: [f32; 4]) {
        self.colors.arc = color;
        self.color_dirty = true;
    }

    //replace the per-tag colour overrides wholesale (the embedder rebuilds these alongside the scene). idempotent: a no-op replacement does not trigger a recolour, so this is safe to call every frame
    pub fn set_point_overrides(&mut self, overrides: HashMap<u64, [f32; 4]>) {
        if self.point_overrides != overrides {
            self.point_overrides = overrides;
            self.color_dirty = true;
        }
    }
    pub fn set_arc_overrides(&mut self, overrides: HashMap<u64, [f32; 4]>) {
        if self.arc_overrides != overrides {
            self.arc_overrides = overrides;
            self.color_dirty = true;
        }
    }

    //resolve every static feature's colour (override, else default) into the cached geometry, in place. walks the per-feature spans, so it never re-tessellates
    fn apply_colors(&mut self) {
        for &(tag, start, len) in &self.arc_spans {
            let c = self.arc_overrides.get(&tag).copied().unwrap_or(self.colors.arc);
            for v in &mut self.arc_verts[start..start + len] {
                v.color = c;
            }
        }
        for &(tag, start, len) in &self.point_spans {
            let c = self.point_overrides.get(&tag).copied().unwrap_or(self.colors.point);
            for inst in &mut self.point_insts[start..start + len] {
                inst.color = c;
            }
        }
    }

    //upload the retained state plus this frame's ephemeral overlays; call before paint. re-tessellates the retained scene only when it (or the view/params) changed. viewport_px is the render target size in physical pixels. the overlays are world-space arcs/points; bruhl tessellates and projects them for the active view
    pub fn prepare(
        &mut self,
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
        let key = (self.scene.revision(), self.viewport.view, params);
        let geometry_changed = self.last_built != Some(key);
        if geometry_changed {
            (self.arc_verts, self.arc_spans) = self.scene.tessellate_arcs(self.viewport.view, params);
            (self.point_insts, self.point_spans) = self.scene.tessellate_points(self.viewport.view, params);
            self.arc_static_count = self.arc_verts.len() as u32;
            self.vertex_static_count = self.point_insts.len() as u32;
            self.last_built = Some(key);
        }
        if geometry_changed || self.color_dirty {
            self.apply_colors();
            self.arcs.upload_static(queue, &self.arc_verts);
            self.vertices.upload_static(queue, &self.point_insts);
            self.color_dirty = false;
        }
        self.globe.prepare(queue, &cam, self.colors.background);
        if let Some(bg) = &self.background_frame {
            self.background.prepare(device, queue, &cam, bg);
        }
        self.faces.prepare(queue, &cam, &self.face, self.reference_offset());
        self.graticule_flat_count = match self.graticule_color {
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
        self.arc_dynamic_count = self.arcs.prepare(queue, &cam, &arc_verts);
        self.vertex_dynamic_count = self.vertices.prepare(queue, &cam, &point_verts);
    }

    //draw order: shaded globe, background image, face highlight, graticule, edges, vertex sprites
    pub fn paint(&self, render_pass: &mut wgpu::RenderPass<'static>) {
        self.globe.paint(render_pass);
        if self.background_frame.is_some() {
            self.background.paint(render_pass);
        }
        self.faces.paint(render_pass);
        if self.graticule_color.is_some() {
            self.graticule.paint(render_pass, self.viewport.view, self.graticule_flat_count);
        }
        self.arcs.paint(render_pass, self.arc_static_count, self.arc_dynamic_count);
        self.vertices.paint(render_pass, self.vertex_static_count, self.vertex_dynamic_count);
    }
}
