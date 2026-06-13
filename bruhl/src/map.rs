use crate::{
    render::{
        ArcRenderResources, ArcsFrame, BackgroundFrame, BackgroundRenderResources, Camera, Camera2D, FacesFrame, FacesRenderResources, GlobeFrame,
        GlobeRenderResources, GraticuleFrame, GraticuleRenderResources, ProjectionParams, VertexFrame, VertexRenderResources, View,
        default_light_dir,
    },
    scene::Scene,
};
use glam::{Mat4, Vec2, Vec3};
use std::sync::Arc;

//camera-derived uniforms shared across passes for one frame, computed once from the active view's camera
pub struct CameraFrame {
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
    pub fn build(view: View, globe: &Camera, flat: &Camera2D, aspect: f64, viewport_px: Vec2) -> Self {
        let (view_proj, eye, eye_dir, horizon, center_lon) = match view {
            View::Globe => {
                let eye = globe.eye_f32();
                (globe.view_proj_f32(aspect), eye, eye.normalize(), 1.0 / eye.length().max(1.001), 0.0)
            }
            //in the flat view there is no far side: eye_dir = +Z against z = 0 map positions and horizon = -1 keep every visibility test positive
            View::Flat(_) => (flat.view_proj_f32(aspect), Vec3::ZERO, Vec3::Z, -1.0, flat.center_lon as f32),
        };
        let proj_param = match view {
            View::Globe => 0.0,
            View::Flat(p) => flat.params.shader_param(p),
        };
        Self {
            view_proj,
            eye,
            eye_dir,
            horizon,
            center_lon,
            proj_param,
            viewport: viewport_px,
            light_dir: default_light_dir(globe),
            view,
        }
    }
}

//everything to draw for one frame. the optional passes are skipped entirely when None
//"scene" is the retained geometry (Arc so FrameData stays 'static for the egui callback); "view"/"params" drive its tessellation
pub struct FrameData {
    pub scene: Arc<Scene>,
    pub view: View,
    pub params: ProjectionParams,
    pub globe: GlobeFrame,
    pub background: Option<BackgroundFrame>,
    pub faces: FacesFrame,
    pub graticule: Option<GraticuleFrame>,
    pub arcs: ArcsFrame,
    pub vertices: VertexFrame,
}

//owns the GPU resources of every pass; created once against the embedder's device
pub struct Map {
    globe: GlobeRenderResources,
    background: BackgroundRenderResources,
    faces: FacesRenderResources,
    graticule: GraticuleRenderResources,
    arcs: ArcRenderResources,
    vertices: VertexRenderResources,
    last_built: Option<(u64, View, ProjectionParams)>, //(scene revision, view, projection params) the retained buffers were last tessellated for; a change re-bakes them
    arc_static_count: u32,
    vertex_static_count: u32,
}

impl Map {
    pub fn new(device: &wgpu::Device, target_format: wgpu::TextureFormat) -> Self {
        Self {
            globe: GlobeRenderResources::new(device, target_format),
            background: BackgroundRenderResources::new(device, target_format),
            faces: FacesRenderResources::new(device, target_format),
            graticule: GraticuleRenderResources::new(device, target_format),
            arcs: ArcRenderResources::new(device, target_format),
            vertices: VertexRenderResources::new(device, target_format),
            last_built: None,
            arc_static_count: 0,
            vertex_static_count: 0,
        }
    }

    //upload this frame's uniforms and geometry; call before paint. re-tessellates the retained scene only when it (or the view/params) changed
    pub fn prepare(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, frame: &FrameData) {
        let key = (frame.scene.revision(), frame.view, frame.params);
        if self.last_built != Some(key) {
            let arcs = frame.scene.tessellate_arcs(frame.view, frame.params);
            let points = frame.scene.tessellate_points(frame.view, frame.params);
            self.arcs.upload_static(queue, &arcs);
            self.vertices.upload_static(queue, &points);
            self.arc_static_count = arcs.len() as u32;
            self.vertex_static_count = points.len() as u32;
            self.last_built = Some(key);
        }
        frame.globe.prepare(queue, &self.globe);
        if let Some(bg) = &frame.background {
            bg.prepare(device, queue, &self.background);
        }
        frame.faces.prepare(queue, &self.faces);
        if let Some(g) = &frame.graticule {
            g.prepare(queue, &self.graticule);
        }
        frame.arcs.prepare(queue, &self.arcs);
        frame.vertices.prepare(queue, &self.vertices);
    }

    //draw order: shaded globe, background image, face highlight, graticule, edges, vertex sprites
    pub fn paint(&self, render_pass: &mut wgpu::RenderPass<'static>, frame: &FrameData) {
        frame.globe.paint(render_pass, &self.globe);
        if let Some(bg) = &frame.background {
            bg.paint(render_pass, &self.background);
        }
        frame.faces.paint(render_pass, &self.faces);
        if let Some(g) = &frame.graticule {
            g.paint(render_pass, &self.graticule);
        }
        frame.arcs.paint(render_pass, &self.arcs, self.arc_static_count);
        frame.vertices.paint(render_pass, &self.vertices, self.vertex_static_count);
    }
}
