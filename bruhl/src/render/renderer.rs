use crate::{
    map::{AreaId, BorderClass, EdgeId, Map, VertexId},
    render::{
        BackgroundFrame, BackgroundLayer, BackgroundProgram, FacesLayer, FacesProgram, GlobeLayer, GlobeProgram, LineLayer, LineProgram, LineStyle,
        OverlayArc, OverlayPoint, Point, ProjectionParams, VertexLayer, VertexProgram, View, Viewport, default_light_dir,
        faces::bake_faces,
        graticule::graticule_lines,
        lines::{EDGE_STYLE, HIDDEN, LineInstance, push_arc, tessellate_arcs},
        tracked::Tracked,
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
const TRANSPARENT: [f32; 4] = [0.0; 4];

static NEXT_MODE_ID: AtomicU64 = AtomicU64::new(0); //hands each MapMode a process-unique id

//the shared, view and mode-independent renderer state: the GPU programs (pipelines + view-independent buffers), the Map being drawn, the retained points, the background image pool, and the baked face geometry (boundary rings plus one instance per area)
pub struct Bruhl {
    //shared GPU programs, one per pass
    globe: GlobeProgram,
    background: BackgroundProgram,
    faces: FacesProgram,
    lines: LineProgram,
    vertices: VertexProgram,
    //retained model
    map: Arc<Map>,
    points: Vec<Point>,
    points_gen: u64,                            //bumped by set_points; a MapView re-tessellates its sprites when it sees this move
    epsilon: f64,                               //minimum feature size, the single tolerance derived values come from
    backgrounds: HashMap<u32, BackgroundFrame>, //reference image pool keyed by id; a MapMode draws one by id, and several modes/views can share one upload
    faces_built_for: Option<u64>, //the map id the faces program's geometry and instances were baked from; colour-independent, so a recolour never re-bakes
}

//one map configuration: what to draw and in what styles, independent of any camera or projection. game state lands in dense arrays indexed by the Map's ids (area colours and groups, per-edge styles, per-vertex point colours), written one element at a time and kept apart from the Map, so a mode can be written before or across maps. every MapView drawing a mode uploads only what changed since it last looked
pub struct MapMode {
    id: u64,                                 //process-unique; a MapView re-syncs everything when a different mode is bound
    background: Option<u32>,                 //which background pool id to draw, or None for no reference image
    background_color: [f32; 4],              //the unlit globe/flat-map surface
    graticule: Option<LineStyle>,            //None hides the graticule
    border_styles: [Option<LineStyle>; 3],   //per BorderClass, indexed by its discriminant; None hides the class
    point_color: [f32; 4],                   //points with no per-VertexId colour
    area_colors: Tracked<[f32; 4]>,          //per AreaId; transparent by default, so nothing is filled until the embedder colours an area
    area_groups: Tracked<u32>,               //per AreaId; all in group 0 by default, so every border between two areas is WithinGroup
    edge_styles: Tracked<Option<LineStyle>>, //per EdgeId; None takes the style of the edge's class
    point_colors: Tracked<Option<[f32; 4]>>, //per point index (the VertexId, for points that follow the map's vertices); None takes point_color
}

//one view of a shared Bruhl under a given MapMode: its active view + cameras (a Viewport), the per-pass per-view GPU layers (camera uniforms + view-dependent line/sprite buffers + its area colours), and the view-dependent arc/point tessellation. a MapView draws the core's map in its own projection without disturbing any other view's GPU state
pub struct MapView {
    viewport: Viewport,    //this view's active view plus both cameras
    pixels_per_point: f32, //physical pixels per logical pixel; scales every _px width, radius and dash length
    globe: GlobeLayer,
    background: BackgroundLayer,
    faces: FacesLayer,
    lines: LineLayer,
    vertices: VertexLayer,
    tessellated: Option<(u64, u64, View, ProjectionParams)>, //(map id, points generation, view, projection params) the retained positions were last tessellated for; a change re-bakes them
    synced: Option<Synced>,                                  //the mode state the retained styles reflect
    graticule_built: Option<(View, ProjectionParams, LineStyle)>, //what the graticule lines were last built for; None when the mode hides it
    //cached tessellated geometry, restyled in place from the mode. rebuilt only when tessellated changes
    arc_lines: Vec<LineInstance>,
    edge_starts: Vec<u32>,            //edge e's instances are arc_lines[edge_starts[e]..edge_starts[e + 1]]
    edge_classes: Vec<BorderClass>,   //per EdgeId, under area_groups
    area_groups: Vec<u32>,            //per AreaId, the groups edge_classes were derived from
    point_insts: Vec<VertexInstance>, //instance i is point i
    graticule_count: u32,
    arc_static_count: u32,
    vertex_static_count: u32,
    //per-frame transient counts carried from prepare to paint
    arc_dynamic_count: u32,
    vertex_dynamic_count: u32,
    background_id: Option<u32>, //the background pool id this frame's prepare staged, or None if the mode drew no image
}

//what a MapView's retained styles last took in from a mode: which mode and map, each per-element array's change stamp, and the mode-wide styles they were resolved against
#[derive(Clone, Copy)]
struct Synced {
    mode: u64,
    map: u64,
    area_colors: u64,
    area_groups: u64,
    edge_styles: u64,
    point_colors: u64,
    border_styles: [Option<LineStyle>; 3],
    point_color: [f32; 4],
}

//one view's ephemeral, world-space overlays for a frame: interaction feedback (hover highlights, ghost geometry) tessellated and projected fresh each frame, never retained. empty by default
#[derive(Clone, Copy, Default)]
pub struct Overlays<'a> {
    pub arcs: &'a [OverlayArc],
    pub points: &'a [OverlayPoint],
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
    pub px_scale: f32,   //physical pixels per logical pixel
    pub px_per_rad: f32, //physical pixels per radian of arc at the view centre, from the shared zoom metric
    pub light_dir: Vec3,
    pub view: View,
}

impl CameraFrame {
    pub fn build(vp: &Viewport, aspect: f64, viewport_px: Vec2, px_scale: f32) -> Self {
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
        let span = vp.angular_span();
        Self {
            view_proj,
            eye,
            eye_dir,
            horizon,
            center_lon,
            proj_param,
            viewport: viewport_px,
            px_scale,
            px_per_rad: if span > 0.0 { (viewport_px.y as f64 / span) as f32 } else { 1.0 },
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
            lines: LineProgram::new(device, target_format),
            vertices: VertexProgram::new(device, target_format),
            map: Arc::new(Map::default()),
            points: Vec::new(),
            points_gen: 0,
            epsilon: DEFAULT_EPSILON,
            backgrounds: HashMap::new(),
            faces_built_for: None,
        }
    }

    //the map to draw; each MapView re-tessellates on its own when the map id (or its view/params) changes
    pub fn set_map(&mut self, map: Arc<Map>) {
        self.map = map;
    }

    pub fn map(&self) -> &Arc<Map> {
        &self.map
    }

    //the retained sprites, whole-replace. every call re-tessellates each view's sprites, so call it on a change rather than every frame. a MapMode colours point i by its per-VertexId colour at VertexId(i)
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

    //bake the shared, view-independent state for this frame: the face geometry and per-area instances (re-baked only on a map change) and the background texture pool (re-uploaded only when an image changes, dropped when removed). cheap and idempotent if nothing changed
    pub fn prepare(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        let map_id = self.map.id();
        if self.faces_built_for != Some(map_id) {
            let (points, cycles, instances) = bake_faces(&self.map);
            self.faces.upload_geometry(device, queue, &points, &cycles, &instances);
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
            background_color: DEFAULT_BACKGROUND,
            graticule: None,
            border_styles: [Some(EDGE_STYLE); 3],
            point_color: VERTEX_COLOR,
            area_colors: Tracked::new(TRANSPARENT),
            area_groups: Tracked::new(0),
            edge_styles: Tracked::new(None),
            point_colors: Tracked::new(None),
        }
    }
}

//every per-element setter below is a no-op when the value is unchanged, so an embedder can re-push unchanged state every tick; an id past the current map's end is kept for a later map that has it
impl MapMode {
    pub fn new() -> Self {
        Self::default()
    }

    //which background pool id to draw, or None to draw only the plain shaded globe. the id must have been added to the Bruhl with set_background
    pub fn set_background(&mut self, id: Option<u32>) {
        self.background = id;
    }

    //the graticule line style, or None to hide it. each view rebuilds its graticule lines only when this (or its view/params) changes
    pub fn set_graticule(&mut self, style: Option<LineStyle>) {
        self.graticule = style;
    }

    //the unlit globe/flat-map surface colour. pushed to the globe pass every frame, so no rebuild is needed
    pub fn set_background_color(&mut self, color: [f32; 4]) {
        self.background_color = color;
    }

    //an area's fill; a transparent one (the default) is not drawn. a view uploads 16 bytes per changed area
    pub fn set_area_color(&mut self, id: AreaId, color: [f32; 4]) {
        self.area_colors.set(id.index(), color);
    }

    //every area's fill, indexed by AreaId; areas past the end of colors turn transparent
    pub fn set_area_colors(&mut self, colors: &[[f32; 4]]) {
        self.area_colors.set_all(colors);
    }

    //an area's group (e.g. its owner or country; one group can stand for water), which classifies the borders around it. a view reclassifies only the edges of areas whose group changed
    pub fn set_area_group(&mut self, id: AreaId, group: u32) {
        self.area_groups.set(id.index(), group);
    }

    //every area's group, indexed by AreaId; areas past the end of groups return to group 0
    pub fn set_area_groups(&mut self, groups: &[u32]) {
        self.area_groups.set_all(groups);
    }

    //the style of every edge of a class that has no per-edge style, or None to hide them. every class draws in bruhl's default edge style until set
    pub fn set_border_style(&mut self, class: BorderClass, style: Option<LineStyle>) {
        self.border_styles[class as usize] = style;
    }

    //one edge's own style, over its class's; None returns it to its class. a fully transparent style hides it
    pub fn set_edge_style(&mut self, id: EdgeId, style: Option<LineStyle>) {
        self.edge_styles.set(id.index(), style);
    }

    //every edge's own style, indexed by EdgeId; edges past the end of styles return to their class
    pub fn set_edge_styles(&mut self, styles: &[Option<LineStyle>]) {
        self.edge_styles.set_all(styles);
    }

    //the colour of points with no colour of their own
    pub fn set_default_point_color(&mut self, color: [f32; 4]) {
        self.point_color = color;
    }

    //the sprite colour of point id.index() in Bruhl::set_points, over the default; None returns it to the default
    pub fn set_point_color(&mut self, id: VertexId, color: Option<[f32; 4]>) {
        self.point_colors.set(id.index(), color);
    }

    //every point's own colour, indexed like set_point_color; points past the end of colors return to the default
    pub fn set_point_colors(&mut self, colors: &[Option<[f32; 4]>]) {
        self.point_colors.set_all(colors);
    }

    fn edge_style(&self, e: usize, class: BorderClass) -> LineStyle {
        self.edge_styles.get(e).or(self.border_styles[class as usize]).unwrap_or(HIDDEN)
    }

    fn point_color(&self, i: usize) -> [f32; 4] {
        self.point_colors.get(i).unwrap_or(self.point_color)
    }
}

impl MapView {
    pub fn new(device: &wgpu::Device, core: &Bruhl) -> Self {
        Self {
            viewport: Viewport::default(),
            pixels_per_point: 1.0,
            globe: GlobeLayer::new(device, &core.globe),
            background: BackgroundLayer::new(device, &core.background),
            faces: FacesLayer::new(device, &core.faces),
            lines: LineLayer::new(device, &core.lines),
            vertices: VertexLayer::new(device, &core.vertices),
            tessellated: None,
            synced: None,
            graticule_built: None,
            arc_lines: Vec::new(),
            edge_starts: Vec::new(),
            edge_classes: Vec::new(),
            area_groups: Vec::new(),
            point_insts: Vec::new(),
            graticule_count: 0,
            arc_static_count: 0,
            vertex_static_count: 0,
            arc_dynamic_count: 0,
            vertex_dynamic_count: 0,
            background_id: None,
        }
    }

    //set both cameras; drives this view's camera uniforms and flat-view tessellation params
    pub fn set_viewport(&mut self, viewport: Viewport) {
        self.viewport = viewport;
    }

    //the host's display scale (e.g. egui's pixels_per_point), so line widths, dash lengths and sprite radii are given in logical pixels; 1.0 by default. applied in the shaders, so a change re-tessellates nothing
    pub fn set_pixels_per_point(&mut self, pixels_per_point: f32) {
        self.pixels_per_point = pixels_per_point;
    }

    //upload this view's retained state under the given mode plus this frame's ephemeral overlays; call after the core's prepare and before this view's paint. re-tessellates positions only when the map/points/view/params changed. under the same mode, uploads only the area colours, edge styles and point colours written since the last prepare, and reclassifies only the edges of areas whose group changed; a different mode, a new map or a mode-wide style change re-syncs everything. rebuilds the graticule only when its style or the view/params changed. viewport_px is this view's render-target size in physical pixels. the overlays are world-space arcs/points; the view tessellates and projects them for its active view
    pub fn prepare(&mut self, core: &Bruhl, mode: &MapMode, device: &wgpu::Device, queue: &wgpu::Queue, viewport_px: Vec2, overlays: Overlays) {
        let aspect = if viewport_px.y > 0.0 {
            (viewport_px.x / viewport_px.y) as f64
        } else {
            1.0
        };
        let params = self.viewport.flat.params;
        let view = self.viewport.view;
        let cam = CameraFrame::build(&self.viewport, aspect, viewport_px, self.pixels_per_point);
        let map = &core.map;
        let key = (map.id(), core.points_gen, view, params);
        let tessellate = self.tessellated != Some(key);
        if tessellate {
            (self.arc_lines, self.edge_starts) = tessellate_arcs(map, view, params);
            self.point_insts = tessellate_points(&core.points, view, params);
            self.arc_static_count = self.arc_lines.len() as u32;
            self.vertex_static_count = self.point_insts.len() as u32;
            self.tessellated = Some(key);
        }
        //what this view already holds of the mode, per array; None re-syncs that array whole
        let seen = self.synced.filter(|s| s.mode == mode.id);
        let same_map = seen.filter(|s| s.map == map.id());
        self.sync_area_colors(map, mode, same_map.map(|s| s.area_colors), device, queue);
        let edges_seen = same_map.filter(|s| !tessellate && s.border_styles == mode.border_styles);
        self.sync_edges(map, mode, edges_seen, device, queue);
        let points_seen = seen.filter(|s| !tessellate && s.point_color == mode.point_color);
        self.sync_points(mode, points_seen.map(|s| s.point_colors), device, queue);
        self.synced = Some(Synced {
            mode: mode.id,
            map: map.id(),
            area_colors: mode.area_colors.stamp(),
            area_groups: mode.area_groups.stamp(),
            edge_styles: mode.edge_styles.stamp(),
            point_colors: mode.point_colors.stamp(),
            border_styles: mode.border_styles,
            point_color: mode.point_color,
        });
        self.globe.prepare(queue, &cam, mode.background_color);
        self.background_id = None;
        if let Some(id) = mode.background
            && let Some(bg) = core.backgrounds.get(&id)
        {
            self.background.prepare(queue, &cam, bg);
            self.background_id = Some(id);
        }
        self.faces.prepare(queue, &cam, core.reference_offset());
        let graticule_key = mode.graticule.map(|style| (view, params, style));
        if self.graticule_built != graticule_key {
            let lines = graticule_key.map_or_else(Vec::new, |(view, params, style)| graticule_lines(view, params, &style));
            self.graticule_count = self.lines.upload_graticule(device, queue, &lines);
            self.graticule_built = graticule_key;
        }
        let mut arc_lines = Vec::new();
        for o in overlays.arcs {
            debug_assert!(is_unit(o.a) && is_unit(o.b), "overlay arc endpoint is not a unit vector");
            debug_assert!(arc_is_well_defined(o.a, o.b), "overlay arc has coincident or antipodal endpoints");
            push_arc(&mut arc_lines, o.a, o.b, &o.style, view, params);
        }
        let mut point_verts = Vec::new();
        for o in overlays.points {
            debug_assert!(is_unit(o.pos), "overlay point is not a unit vector");
            push_instances(&mut point_verts, o.pos, o.color, o.radius, view, params);
        }
        self.arc_dynamic_count = self.lines.prepare(device, queue, &cam, &arc_lines);
        self.vertex_dynamic_count = self.vertices.prepare(device, queue, &cam, &point_verts);
    }

    //the per-area colours, whole when seen is None, else only the chunks written after the stamp seen
    fn sync_area_colors(&mut self, map: &Map, mode: &MapMode, seen: Option<u64>, device: &wgpu::Device, queue: &wgpu::Queue) {
        let count = map.areas().len();
        let colors = |run: std::ops::Range<usize>| run.map(|a| mode.area_colors.get(a)).collect::<Vec<_>>();
        match seen {
            None => self.faces.upload_colors(device, queue, &colors(0..count)),
            Some(stamp) => {
                for run in mode.area_colors.changed_since(stamp, count) {
                    self.faces.write_colors(queue, run.start, &colors(run));
                }
            }
        }
    }

    //the edge classes and styles, whole when seen is None. otherwise reclassify the edges of each area whose group changed and restyle those whose class or own style changed, uploading only their instances
    fn sync_edges(&mut self, map: &Map, mode: &MapMode, seen: Option<Synced>, device: &wgpu::Device, queue: &wgpu::Queue) {
        let edge_count = map.edges().len();
        let Some(seen) = seen else {
            self.area_groups = (0..map.areas().len()).map(|a| mode.area_groups.get(a)).collect();
            let groups = &self.area_groups;
            self.edge_classes = (0..edge_count)
                .map(|e| map.edge_sides(EdgeId(e as u32)).class(|a| groups[a.index()]))
                .collect();
            for e in 0..edge_count {
                restyle_edge(&mut self.arc_lines, &self.edge_starts, e, &mode.edge_style(e, self.edge_classes[e]));
            }
            self.lines.upload_static(device, queue, &self.arc_lines);
            return;
        };
        let mut dirty = Vec::new();
        for run in mode.area_groups.changed_since(seen.area_groups, map.areas().len()) {
            for a in run {
                let group = mode.area_groups.get(a);
                if group == self.area_groups[a] {
                    continue;
                }
                self.area_groups[a] = group;
                for &(e, _) in map.areas()[a].cycles.iter().flatten() {
                    let class = map.edge_sides(e).class(|b| self.area_groups[b.index()]);
                    if class != self.edge_classes[e.index()] {
                        self.edge_classes[e.index()] = class;
                        dirty.push(e.index());
                    }
                }
            }
        }
        for run in mode.edge_styles.changed_since(seen.edge_styles, edge_count) {
            dirty.extend(run);
        }
        dirty.sort_unstable();
        dirty.dedup();
        //upload each run of adjacent restyled edges in one write
        let mut run: Option<(usize, usize)> = None; //instance range
        for e in dirty {
            restyle_edge(&mut self.arc_lines, &self.edge_starts, e, &mode.edge_style(e, self.edge_classes[e]));
            let (start, end) = (self.edge_starts[e] as usize, self.edge_starts[e + 1] as usize);
            run = match run {
                Some((s, end_so_far)) if end_so_far == start => Some((s, end)),
                Some((s, end_so_far)) => {
                    self.lines.write_static(queue, s, &self.arc_lines[s..end_so_far]);
                    Some((start, end))
                }
                None => Some((start, end)),
            };
        }
        if let Some((s, e)) = run {
            self.lines.write_static(queue, s, &self.arc_lines[s..e]);
        }
    }

    //the point colours, whole when seen is None, else only the chunks written after the stamp seen
    fn sync_points(&mut self, mode: &MapMode, seen: Option<u64>, device: &wgpu::Device, queue: &wgpu::Queue) {
        let count = self.point_insts.len();
        match seen {
            None => {
                for (i, inst) in self.point_insts.iter_mut().enumerate() {
                    inst.color = mode.point_color(i);
                }
                self.vertices.upload_static(device, queue, &self.point_insts);
            }
            Some(stamp) => {
                for run in mode.point_colors.changed_since(stamp, count) {
                    for i in run.clone() {
                        self.point_insts[i].color = mode.point_color(i);
                    }
                    self.vertices.write_static(queue, run.start, &self.point_insts[run]);
                }
            }
        }
    }

    //draw order: shaded globe, background image, face fills, graticule, edges, edge overlays, vertex sprites. draws with the shared core's pipelines + face geometry and this view's own camera/buffers, as staged by the last prepare
    pub fn paint(&self, core: &Bruhl, render_pass: &mut wgpu::RenderPass<'static>) {
        self.globe.paint(render_pass, &core.globe);
        if let Some(id) = self.background_id {
            self.background.paint(render_pass, &core.background, id);
        }
        //the colours index the core's instances by AreaId, so they must have been sized for the map the core baked
        if self.synced.is_some_and(|s| core.faces_built_for == Some(s.map)) {
            self.faces.paint(render_pass, &core.faces);
        }
        self.lines.paint(
            render_pass,
            &core.lines,
            self.viewport.view,
            [self.graticule_count, self.arc_static_count, self.arc_dynamic_count],
        );
        self.vertices
            .paint(render_pass, &core.vertices, self.vertex_static_count, self.vertex_dynamic_count);
    }
}

//write one edge's style into its tessellated instances
fn restyle_edge(lines: &mut [LineInstance], starts: &[u32], e: usize, style: &LineStyle) {
    for line in &mut lines[starts[e] as usize..starts[e + 1] as usize] {
        line.set_style(style);
    }
}
