use crate::{Color, FontId, IconId, NamesShown, PathId, ViewContent};
use crate::{
    map::{AreaId, Background, BorderClass, EdgeId, Map, Point, Rect, ScreenPos},
    pick::{Hit, HitTarget, LabelHit, PickOptions, Screen, areas_at, pick, vec2},
    render::{
        BackgroundFrame, BackgroundLayer, BackgroundProgram, DecodedImage, FacesLayer, FacesProgram, GlobeLayer, GlobeProgram, ImageError, LineLayer,
        LineProgram, LineStyle, MapMode, Markers, Projection, ProjectionParams, SpriteLayer, SpriteProgram, View, Viewport,
        buffer::{GrowableBuffer, join_runs},
        default_light_dir,
        faces::{GridBuffers, PatternInstance},
        fill_grid::FillGrid,
        flat::FLAT_RENDER_MAX_DEV,
        fonts::{GlyphAtlas, InvalidFont},
        graticule::graticule_lines,
        icons::{AtlasFull, IconAtlas},
        label_layer::{GroupChanges, LabelGlyphs, LabelLayer, LabelsSeen, ModeLabels, place},
        labels::Labels,
        lines::{self, LineInstance, OVERLAY_MAX_DEV_PX, push_arc_within, tessellate_arcs},
        marker_layer::{MarkerLayer, PathOverrides, SpriteOrder},
        sprites::{SpriteInstance, SpriteRun},
        text::TextProgram,
    },
    sphere::primitives::{dvec, dvecs, polyline_arcs},
};
use glam::{DVec2, Mat4, Vec2, Vec3};
use std::{
    collections::HashMap,
    sync::{Arc, Weak},
    time::Duration,
};
use web_time::Instant; //std's panics on wasm32

///The GPU state every view shares: the pipelines, the background images, the icons and the fonts. Make one per device and render target format, and a MapView for each map view to draw.
///
///Each frame, call prepare once, then each view's MapView::prepare and MapView::paint.
pub struct Bruhl {
    //shared GPU programs, one per pass
    globe: GlobeProgram,
    background: BackgroundProgram,
    faces: FacesProgram,
    lines: LineProgram,
    sprites: SpriteProgram,
    text: TextProgram,
    //retained model
    grids: HashMap<u64, BakedGrid>, //the faces pass's fill grid per map id, baked when a view first draws the map; color-independent, so a recolor never re-bakes
    clock: Duration, //the time spent drawing: what passed between prepares, each gap counted up to MAX_FRAME_GAP. idle grids are timed by it
    prepared: Option<Instant>, //the last prepare
    backgrounds: HashMap<String, BackgroundFrame>, //background image pool keyed by id; a MapMode draws one by id, and several modes/views can share one upload
    max_texture_side: u32,                         //the device's largest 2D texture, which a background image must fit
    icons: IconAtlas,                              //the marker icons, packed into the sprite program's atlas texture
    glyphs: GlyphAtlas,                            //the fonts and every glyph laid out so far, packed into the text program's atlas texture
}

//one map's fill grid as uploaded, kept while the map lives and some view has drawn it within GRID_IDLE of the core's clock
struct BakedGrid {
    map: Weak<Map>, //dead once no mode, view or app holds the map, which can't be drawn again then: an editor's every edit makes a new map
    buffers: GridBuffers,
    drawn: Duration, //the core's clock when a view last prepared to draw it
}

const GRID_IDLE: Duration = Duration::from_secs(10); //how long, by the core's clock, a map's fill grid outlives its last draw, so switching between maps doesn't bake their grids again each time while a map put away doesn't hold its grid for good
const MAX_FRAME_GAP: Duration = Duration::from_secs(1); //the most one gap between prepares adds to the core's clock: an app that repaints only on input may draw nothing for minutes, which must not age the grids of the maps still on screen. well under GRID_IDLE

///One view of the maps: its Viewport and its own GPU buffers, drawing the stack of MapModes and the Markers and Labels it is handed each frame (ViewContent). Views are independent of one another, so two can draw two maps, or one map in two projections, in the same frame.
pub struct MapView {
    viewport: Viewport,    //this view's active view plus both cameras
    pixels_per_point: f32, //physical pixels per logical pixel; scales every _px width, radius and dash length
    globe: GlobeLayer,
    background: BackgroundLayer,
    lines: LineLayer,
    sprites: SpriteLayer,
    layers: Vec<LayerState>, //per layer index, bottom to top: the first `drawn` the last prepare drew, which pick reads; those past them, no longer handed in, kept for LAYER_IDLE, so a layer toggled off and on again catches up on what changed rather than uploading its mode whole
    drawn: usize,
    edges_per_layer: bool,                       //as the last prepare's content said (ViewContent::edges_per_layer)
    surface_drawn: bool,                         //whether the last prepare had a bottom layer, whose surface the globe pass draws
    overrides: Vec<Overrides>, //per layer index, apart from the layers' state, so an override can be set before its layer is first drawn and outlives the state of one left out
    path_overrides: HashMap<u64, PathOverrides>, //per Markers set id
    marker_layers: Vec<MarkerLayer>, //one per Markers set the last prepare was handed, in draw order
    label_layers: Vec<LabelLayer>, //one per Labels set the last prepare was handed, in draw order
    glyph_atlas: Option<wgpu::BindGroup>, //the glyph atlas texture the last prepare laid every label layer out on, held since a later view may repack the atlas before this one paints; None before the first prepare
    names_shown: NamesShown,              //the kinds of the modes' names this view draws, in every layer
    names_view: Option<(Viewport, DVec2)>, //the camera and logical size the names were last placed for
    name_budget: Option<Duration>,        //per frame for placing names; None places them all at once
    graticule_built: Option<(View, ProjectionParams, LineStyle)>, //what the graticule lines were last built for; None when the bottom mode hides it
    graticule_count: u32,
    //per-frame transient counts carried from prepare to paint
    overlay_line_count: u32,
    overlay_sprite_count: u32,
    background_id: Option<String>, //the background pool id this frame's prepare staged, or None if the bottom mode drew no image
}

const LAYER_IDLE: Duration = Duration::from_secs(10); //how long a view keeps the state of a layer it is no longer handed

//one layer of a view: the GPU state and retained styles of the mode it draws, caught up each prepare from the stamps it last saw
struct LayerState {
    map: Arc<Map>, //the map the last prepare drew, which pick reads along with edge_shown and the faces' fill flags
    faces: FacesLayer,
    edges: GrowableBuffer, //arc_lines as uploaded: re-uploaded whole when retessellated, else patched where restyled; sized to an exact fit
    names: ModeLabels,     //the mode's area and group labels, fitted to their areas on screen under this layer's groups
    name_layer: LabelLayer, //and the layer drawing them
    tessellated: Option<(u64, View, ProjectionParams)>, //(map id, view, projection params) the edges were last tessellated for; a change re-bakes them
    synced: Option<Synced>,                             //the mode state the retained styles reflect
    //cached tessellated geometry, restyled in place from the mode. rebuilt only when tessellated changes
    arc_lines: Vec<LineInstance>,
    edge_starts: Vec<u32>,                //edge e's instances are arc_lines[edge_starts[e]..edge_starts[e + 1]]
    edge_classes: Vec<BorderClass>,       //per EdgeId, under area_groups
    area_groups: Vec<u32>,                //per AreaId, the groups edge_classes were derived from
    edge_shown: Vec<bool>,                //per EdgeId, whether its style shows (LineStyle::shows)
    edge_runs: Vec<std::ops::Range<u32>>, //the instance ranges painted: the shown edges' joined across at most lines::RUN_GAP hidden instances, rebuilt only when an edge turns shown or hidden
    drawn: Instant,                       //when a prepare last drew it
}

//a view's own looks over one of its layers' mode (MapView::set_area_override and set_edge_override), with the areas and edges whose override changed since the last prepare took them in. by index, as the mode's own per-element state, so they outlive a change of mode or map
#[derive(Default)]
struct Overrides {
    areas: HashMap<usize, Color>,
    edges: HashMap<usize, LineStyle>,
    areas_changed: Vec<usize>,
    edges_changed: Vec<usize>,
}

//write an override into overrides, noting index in changed when that changed it
fn set_override<T: PartialEq>(overrides: &mut HashMap<usize, T>, changed: &mut Vec<usize>, index: usize, value: Option<T>) {
    let old = match value {
        Some(v) => overrides.insert(index, v),
        None => overrides.remove(&index),
    };
    if old.as_ref() != overrides.get(&index) {
        changed.push(index);
    }
}

//what a MapView's retained styles last took in from a mode: which mode and map, each per-element array's change stamp, and the border-class styles they were resolved against
#[derive(Clone, Copy)]
struct Synced {
    mode: u64,
    map: u64,
    area_colors: u64,
    area_patterns: u64,
    area_groups: u64,
    edge_styles: u64,
    border_styles: [Option<LineStyle>; 3],
    labels: LabelsSeen,
}

//camera-derived uniforms shared across passes for one frame, built once by a MapView from its active view's camera and handed to every layer
pub(crate) struct CameraFrame {
    pub view_proj: Mat4,
    pub inv_view_proj: Mat4,
    pub eye: Vec3,     //camera world position (origin in the flat view)
    pub eye_dir: Vec3, //normalized view direction; on the azimuthal map its center
    pub horizon: f32, //sphere visibility cutoff: a unit point p is drawn iff dot(p, eye_dir) >= horizon. -1 in the cylindrical flat views keeps every position visible; on the azimuthal map the cosine of its radius
    pub center_lon: f32,
    pub proj_param: f32,    //flat-mode projection tunable (see render::flat); 0 in the globe view
    pub proj_rot: [f32; 4], //the azimuthal map's rotation (ProjectionParams::shader_rotation)
    pub viewport: Vec2,     //physical pixels
    pub px_scale: f32,      //physical pixels per logical pixel
    pub px_per_rad: f32,    //physical pixels per radian of arc at the view center, from the shared zoom metric
    pub view_cap: f32, //on the globe, the angular radius round eye_dir that holds all the screen shows, past its corners by VIEW_CAP_MARGIN_PX (radians); 0 where that reaches the horizon, and in the flat views
    pub light_dir: Vec3, //unit length
    pub view: View,
}

const VIEW_CAP_MARGIN_PX: f64 = 64.0; //how far past the screen's corners the globe's view cap reaches, in physical pixels: farther than any line's half-width, so a line cut at the cap ends off screen

//the central angle from the globe camera's nadir to where its screen corners' rays meet the sphere, plus margin (radians); 0 when a corner looks past the limb or the cap would reach the horizon. the screen's farthest points from the nadir are its corners, so the cap holds all it shows
fn globe_view_cap(camera: &super::Camera, aspect: f64, margin: f64) -> f64 {
    let d: f64 = camera.distance;
    let corner = ((camera.fov_y_rad * 0.5).tan() * (1.0 + aspect * aspect).sqrt()).atan(); //the corner ray's angle off the view axis
    let sine = d * corner.sin(); //the sine of the angle the corner ray meets the sphere at, from its normal (law of sines)
    let radius = sine.asin() - corner + margin;
    if sine >= 1.0 || radius >= (1.0 / d).acos() { 0.0 } else { radius }
}

impl CameraFrame {
    pub(crate) fn build(vp: &Viewport, aspect: f64, viewport_px: Vec2, px_scale: f32) -> Self {
        let (view_proj, eye, eye_dir, horizon, center_lon) = match vp.view {
            View::Globe => {
                let eye = vp.globe.eye_f32();
                (
                    vp.globe.view_proj_f32(aspect),
                    eye,
                    eye.normalize(),
                    1.0 / eye.length().max(1.0 + 1e-6),
                    0.0,
                )
            }
            //the azimuthal map draws the cap of the sphere within its radius of its center, the cap a globe's horizon would bound
            View::Flat(Projection::AzimuthalEquidistant) => {
                let params = vp.flat.params;
                let horizon = if params.azimuthal_max_dist >= std::f64::consts::PI {
                    -1.0
                } else {
                    params.azimuthal_max_dist.cos() as f32
                };
                (
                    vp.flat.view_proj_f32(aspect),
                    Vec3::ZERO,
                    params.azimuthal_center().as_vec3(),
                    horizon,
                    0.0,
                )
            }
            //in the cylindrical flat views there is no far side: eye_dir = +Z against z = 0 map positions and horizon = -1 keep every visibility test positive
            View::Flat(_) => (vp.flat.view_proj_f32(aspect), Vec3::ZERO, Vec3::Z, -1.0, vp.flat.center_lon as f32),
        };
        let proj_param = match vp.view {
            View::Globe => 0.0,
            View::Flat(p) => vp.flat.params.shader_param(p),
        };
        let span = vp.angular_span();
        let px_per_rad = if span > 0.0 { viewport_px.y as f64 / span } else { 1.0 };
        let view_cap = match vp.view {
            View::Globe => globe_view_cap(&vp.globe, aspect, VIEW_CAP_MARGIN_PX / px_per_rad),
            View::Flat(_) => 0.0,
        };
        Self {
            view_proj,
            inv_view_proj: view_proj.as_dmat4().inverse().as_mat4(),
            eye,
            eye_dir,
            horizon,
            center_lon,
            proj_param,
            proj_rot: vp.flat.params.shader_rotation(),
            viewport: viewport_px,
            px_scale,
            px_per_rad: px_per_rad as f32,
            view_cap: view_cap as f32,
            light_dir: default_light_dir(&vp.globe),
            view: vp.view,
        }
    }
}

impl Bruhl {
    ///A core on device, drawing to target_format.
    pub fn new(device: &wgpu::Device, target_format: wgpu::TextureFormat) -> Self {
        let sprites = SpriteProgram::new(device, target_format);
        let glyphs = GlyphAtlas::new(device.limits().max_texture_dimension_2d);
        Self {
            globe: GlobeProgram::new(device, target_format),
            background: BackgroundProgram::new(device, target_format),
            faces: FacesProgram::new(device, target_format),
            lines: LineProgram::new(device, target_format),
            text: TextProgram::new(device, target_format, sprites.camera_layout(), &glyphs),
            sprites,
            grids: HashMap::new(),
            clock: Duration::ZERO,
            prepared: None,
            backgrounds: HashMap::new(),
            max_texture_side: device.limits().max_texture_dimension_2d,
            icons: IconAtlas::new(device.limits().max_texture_dimension_2d),
            glyphs,
        }
    }

    //map's fill grid, baked from its minimum feature size (Map::epsilon) and uploaded the first time a view draws it, and marked drawn now
    fn grid(&mut self, map: &Arc<Map>, device: &wgpu::Device, queue: &wgpu::Queue) -> &GridBuffers {
        let faces = &self.faces;
        let baked = self.grids.entry(map.id()).or_insert_with(|| BakedGrid {
            map: Arc::downgrade(map),
            buffers: faces.upload_grid(device, queue, &FillGrid::build(map, map.epsilon() * 0.25)),
            drawn: self.clock,
        });
        baked.drawn = self.clock;
        &baked.buffers
    }

    //advance the clock to now and drop the grids of the maps gone or idle. an app may prepare the core before each of its views rather than once a frame, so this can't tell a frame's grids by the prepare they were drawn after
    pub(crate) fn drop_idle_grids(&mut self, now: Instant) {
        let gap = self.prepared.map_or(Duration::ZERO, |last| now.saturating_duration_since(last));
        self.prepared = Some(now);
        self.clock += gap.min(MAX_FRAME_GAP);
        self.grids
            .retain(|_, grid| grid.map.strong_count() > 0 && self.clock - grid.drawn < GRID_IDLE);
    }

    #[cfg(test)]
    pub(crate) fn baked_grid_count(&self) -> usize {
        self.grids.len()
    }

    #[cfg(test)]
    pub(crate) fn glyph_layout(&self) -> u64 {
        self.glyphs.layout()
    }

    ///Add or replace the background image MapMode::set_background names by id, uploaded by the next prepare. The image must fit max_texture_side.
    pub fn set_background(&mut self, id: &str, background: BackgroundFrame) {
        match self.backgrounds.get_mut(id) {
            Some(pooled) => *pooled = background,
            None => {
                self.backgrounds.insert(id.to_owned(), background);
            }
        }
    }

    ///Decode a .bruhl file's background image and add it under its id, as set_background. Decoding a large image takes a while (tenths of a second for 4k×2k), so load only those a game shows.
    pub fn load_background(&mut self, background: &Background) -> Result<(), ImageError> {
        let image = DecodedImage::decode(&background.image, self.max_texture_side)?;
        self.set_background(
            &background.id,
            BackgroundFrame {
                image: Arc::new(image),
                placement: background.placement,
            },
        );
        Ok(())
    }

    ///Drop a background image; the next prepare releases its texture.
    pub fn remove_background(&mut self, id: &str) {
        self.backgrounds.remove(id);
    }

    ///The widest and tallest image the device takes as a texture, pixels: DecodedImage::decode's max_side for a background.
    pub fn max_texture_side(&self) -> u32 {
        self.max_texture_side
    }

    ///Add an icon for markers to draw (MarkerStyle::icon), uploaded by the next prepare. The mask, an image of the icon's size, marks the part MarkerStyle::secondary recolors, by its red channel times its alpha; without one MarkerStyle::color tints the whole icon. An icon that doesn't fit the atlas's free space repacks it, growing it if need be, and each view then uploads its markers once.
    pub fn add_icon(&mut self, image: DecodedImage, mask: Option<DecodedImage>) -> Result<IconId, AtlasFull> {
        self.icons.add(image, mask)
    }

    ///Drop an icon, so markers still naming it draw as disks. Returns whether the id was live.
    pub fn remove_icon(&mut self, id: IconId) -> bool {
        self.icons.remove(id)
    }

    ///Add a TrueType or OpenType font for labels to draw in (LabelStyle::font, AreaLabelStyle::font). Each glyph is made once, as it is first laid out, for every size and view.
    pub fn add_font(&mut self, bytes: Vec<u8>) -> Result<FontId, InvalidFont> {
        self.glyphs.add_font(bytes)
    }

    ///Upload what changed in the shared state (background images, icons, glyphs) since the last frame, before the views' prepare. Cheap when nothing did.
    pub fn prepare(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        self.drop_idle_grids(Instant::now());
        self.background.sync(device, queue, &self.backgrounds);
        self.sprites.sync_atlas(device, queue, &mut self.icons);
        self.text.sync_atlas(device, queue, &mut self.glyphs);
    }
}

impl MapView {
    ///A view on core's device, through the default Viewport.
    pub fn new(device: &wgpu::Device, core: &Bruhl) -> Self {
        Self {
            viewport: Viewport::default(),
            pixels_per_point: 1.0,
            globe: GlobeLayer::new(device, &core.globe),
            background: BackgroundLayer::new(device, &core.background),
            lines: LineLayer::new(device, &core.lines),
            sprites: SpriteLayer::new(device, &core.sprites),
            layers: Vec::new(),
            drawn: 0,
            edges_per_layer: false,
            surface_drawn: false,
            overrides: Vec::new(),
            path_overrides: HashMap::new(),
            marker_layers: Vec::new(),
            label_layers: Vec::new(),
            glyph_atlas: None,
            names_shown: NamesShown::ALL,
            names_view: None,
            name_budget: None,
            graticule_built: None,
            graticule_count: 0,
            overlay_line_count: 0,
            overlay_sprite_count: 0,
            background_id: None,
        }
    }

    ///The cameras this view draws and picks through.
    pub fn set_viewport(&mut self, viewport: Viewport) {
        self.viewport = viewport;
    }

    ///Physical pixels per logical pixel (egui's pixels_per_point), by which every size given in logical pixels is drawn; 1.0 by default.
    pub fn set_pixels_per_point(&mut self, pixels_per_point: f32) {
        self.pixels_per_point = pixels_per_point;
    }

    ///How long each prepare may spend fitting the modes' names again after the camera or the view's size changed. None (the default) fits them all in the frame of the change; with a budget, a view fits them in turn (never placed, then by priority, then the longest waiting), at least one a frame per layer, the rest keeping their last place meanwhile, which bounds a frame's cost on maps with many names.
    pub fn set_name_budget(&mut self, budget: Option<Duration>) {
        self.name_budget = budget;
    }

    ///Which of its modes' names this view draws, in every layer, all by default. Those it leaves out cost it nothing.
    pub fn set_names_shown(&mut self, shown: NamesShown) {
        self.names_shown = shown;
    }

    ///This view's own fill for an area of a layer (an index into ViewContent::layers) over its mode's, or None to draw the mode's again: a hover highlight on one view alone, which no other view of the mode sees and which outlasts the mode's writes, so nothing need put the mode's color back. Kept by layer and index across modes and maps, as a mode's per-area state is, so it may be set before the layer is first drawn.
    pub fn set_area_override(&mut self, layer: usize, id: AreaId, color: Option<Color>) {
        let o = self.overrides_of(layer);
        set_override(&mut o.areas, &mut o.areas_changed, id.index(), color);
    }

    ///This view's own style for an edge of a layer over its mode's, or None to draw the mode's again, as set_area_override. A transparent style hides the edge on this view, and from its picks.
    pub fn set_edge_override(&mut self, layer: usize, id: EdgeId, style: Option<LineStyle>) {
        let o = self.overrides_of(layer);
        set_override(&mut o.edges, &mut o.edges_changed, id.index(), style);
    }

    fn overrides_of(&mut self, layer: usize) -> &mut Overrides {
        if self.overrides.len() <= layer {
            self.overrides.resize_with(layer + 1, Overrides::default);
        }
        &mut self.overrides[layer]
    }

    ///This view's own style and z for a path of the Markers set whose id is set (Markers::id), over the path's own, as set_area_override: a lit route raised over the others in one inset. None keeps the set's, and both None drop the override, as removing the path does.
    pub fn set_path_override(&mut self, set: u64, id: PathId, style: Option<LineStyle>, z: Option<i32>) {
        self.path_overrides.entry(set).or_default().set(id, style, z);
    }

    ///Drop every override this view holds, so it draws its modes and marker sets as they are again.
    pub fn clear_overrides(&mut self) {
        for o in &mut self.overrides {
            o.areas_changed.extend(o.areas.drain().map(|(a, _)| a));
            o.edges_changed.extend(o.edges.drain().map(|(e, _)| e));
        }
        for paths in self.path_overrides.values_mut() {
            paths.clear();
        }
    }

    ///What lies under the cursor in this view drawn in rect (logical pixels), as it last drew: the topmost marker or label (by draw order, see Label), else the nearest path, else the nearest edge of any layer (an upper layer's on a tie), else the area of the topmost layer that draws one there (filled or patterned, at an opacity above 0), or the bottom layer's area where none does. None before the first prepare. Every layer's area under a point is areas_at's.
    ///
    ///Markers and paths are looked for in those of the given sets the last prepare was handed, so markers may hold every set an app has, or only those to pick from, and are read as they are now. Labels, edges and areas are found as the last prepare took them in, so between a map change and the next prepare a pick names the old map's ids (see map).
    pub fn pick<'a>(&self, cursor: ScreenPos, rect: Rect, markers: impl IntoIterator<Item = &'a Markers>, options: PickOptions) -> Option<Hit> {
        let drawn = &self.layers[..self.drawn];
        let maps: Vec<&Map> = drawn.iter().map(|l| &*l.map).collect();
        let handed: Vec<&Markers> = markers.into_iter().collect();
        let (layers, sets): (Vec<&MarkerLayer>, Vec<&Markers>) = self
            .marker_layers
            .iter()
            .filter_map(|layer| Some((layer, *handed.iter().find(|set| set.id() == layer.id)?)))
            .unzip();
        let hidden = |set: usize, id| layers[set].sprites().hidden(id); //a marker this view's placement hides is not picked
        let edge_shown = |l: usize, e: EdgeId| drawn[l].edge_shown.get(e.index()).copied().unwrap_or(false);
        let area_shown = |l: usize, a: AreaId| drawn[l].faces.draws(a.index());
        let path_style = |set: usize, id| self.path_overrides.get(&sets[set].id())?.style(id); //the view's override, as it draws the path
        let label = options.labels.then(|| self.label_hit(cursor, rect)).flatten();
        pick(
            vec2(cursor),
            rect,
            &self.viewport,
            &maps,
            edge_shown,
            area_shown,
            &sets,
            hidden,
            path_style,
            label,
            options,
        )
    }

    ///The area at point of each layer's map, by layer index, as the last prepare drew them: a province and the ice over it, say, where pick names only the topmost. None where a map has no area there, and empty before the first prepare.
    pub fn areas_at(&self, point: Point) -> Vec<Option<AreaId>> {
        let maps: Vec<&Map> = self.layers[..self.drawn].iter().map(|l| &*l.map).collect();
        areas_at(&maps, point).map(|(_, a)| a).collect()
    }

    //the topmost label of the sets this view last drew where its last placement showed it under the cursor: a later set's over an earlier's within one z and kind (see Label)
    fn label_hit(&self, cursor: ScreenPos, rect: Rect) -> Option<LabelHit> {
        let p = DVec2::new((cursor.x - rect.min.x) as f64, (cursor.y - rect.min.y) as f64);
        let ((z, flat, ..), set, label) = self
            .label_layers
            .iter()
            .enumerate()
            .filter_map(|(k, layer)| {
                let ((z, flat, slot), label) = layer.glyphs.hit(p)?;
                Some(((z, flat, k, slot), layer.id, label))
            })
            .max_by_key(|(key, ..)| *key)?;
        Some(LabelHit {
            z,
            warped: !flat,
            target: HitTarget::Label {
                set,
                id: label.id,
                attached: label.attached,
            },
        })
    }

    ///The map a layer (an index into ViewContent::layers) drew in this view's last prepare, whose ids its picks name; None for a layer it didn't draw, and before its first prepare.
    pub fn map(&self, layer: usize) -> Option<&Arc<Map>> {
        self.layers[..self.drawn].get(layer).map(|l| &l.map)
    }

    ///Upload what this view draws this frame, after the core's prepare and before this view's paint, and place its markers and labels.
    ///
    ///It uploads only what changed since this view last drew it: in each layer, the mode's per-area and per-edge state written since, and in each marker and label set the elements changed since. A layer handed a different mode or map than it last drew uploads the mode whole. A layer left out keeps its buffers for some seconds, so turning it off and on again is cheap, while a set left out of content drops its buffers, so leave one out for a while rather than every other frame. The modes' names are fitted again where they or their areas changed, and all of them once the camera or the view's size changes, within the view's name budget (set_name_budget).
    ///
    ///Pass as viewport_px the size, in physical pixels, of the viewport paint draws into, which must sit at a whole-pixel origin in the render target, as egui_wgpu's callback viewport does.
    pub fn prepare(&mut self, core: &mut Bruhl, device: &wgpu::Device, queue: &wgpu::Queue, viewport_px: [u32; 2], content: ViewContent) {
        let ViewContent {
            layers,
            edges_per_layer,
            markers,
            labels,
            lines,
            points,
        } = content;
        let viewport_px = Vec2::new(viewport_px[0] as f32, viewport_px[1] as f32);
        let aspect = if viewport_px.y > 0.0 {
            (viewport_px.x / viewport_px.y) as f64
        } else {
            1.0
        };
        let params = self.viewport.flat.params;
        let view = self.viewport.view;
        let cam = CameraFrame::build(&self.viewport.clamped(aspect), aspect, viewport_px, self.pixels_per_point);
        let now = Instant::now();
        if self.overrides.len() < layers.len() {
            self.overrides.resize_with(layers.len(), Overrides::default);
        }
        for (i, layer) in layers.iter().enumerate() {
            if i == self.layers.len() {
                self.layers.push(LayerState::new(device, &core.faces, layer.mode.map()));
            }
            let state = &mut self.layers[i];
            state.names.set_shown(self.names_shown);
            state.sync(layer.mode, &mut self.overrides[i], view, params, device, queue);
            state.drawn = now;
        }
        //the state of a layer no longer handed in goes once idle, from the top down
        while self.layers.len() > layers.len() && self.layers.last().is_some_and(|l| now.saturating_duration_since(l.drawn) >= LAYER_IDLE) {
            self.layers.pop();
        }
        self.drawn = layers.len();
        self.edges_per_layer = edges_per_layer;
        self.sync_markers(markers, &core.icons, view, params, device, queue);
        let size = (viewport_px / self.pixels_per_point.max(1e-6)).as_dvec2();
        let screen = Screen::new(
            size.as_vec2() * 0.5,
            Rect::new(ScreenPos::new(0.0, 0.0), size.x as f32, size.y as f32),
            &self.viewport,
        );
        if let Some(screen) = &screen {
            if self.names_view != Some((self.viewport, size)) {
                for state in &mut self.layers {
                    state.names.view_moved(); //the idle layers' too, whose names are placed again once drawn
                }
                self.names_view = Some((self.viewport, size));
            }
            let deadline = self.name_budget.map(|b| now + b);
            for state in &mut self.layers[..self.drawn] {
                let glyphs = &state.name_layer.glyphs;
                state
                    .names
                    .place_names(&state.map, &mut core.glyphs, screen, size, deadline, |id| glyphs.blocked(id));
            }
        }
        self.sync_labels(core, labels, markers, screen.as_ref(), size, device, queue);
        let base = layers.first().map(|l| l.mode); //the bottom mode, whose surface every layer draws over
        self.surface_drawn = base.is_some();
        if let Some(mode) = base {
            self.globe.prepare(queue, &cam, mode.background_color.to_array());
        }
        match base
            .and_then(|mode| mode.background.as_deref())
            .and_then(|id| Some((id, core.backgrounds.get(id)?)))
        {
            Some((id, bg)) => {
                self.background.prepare(queue, &cam, bg);
                if self.background_id.as_deref() != Some(id) {
                    self.background_id = Some(id.to_owned()); //only on a change: no allocation per frame
                }
            }
            None => self.background_id = None,
        }
        for (state, layer) in self.layers.iter_mut().zip(layers) {
            let grid = core.grid(&state.map, device, queue);
            state
                .faces
                .prepare(queue, &cam, grid, state.map.area_count(), layer.mode.pattern_period_px, layer.opacity);
        }
        let graticule_key = base.and_then(|mode| mode.graticule).map(|style| (view, params, style));
        if self.graticule_built != graticule_key {
            let lines = graticule_key.map_or_else(Vec::new, |(view, params, style)| graticule_lines(view, params, &style));
            self.graticule_count = self.lines.upload_graticule(device, queue, &lines);
            self.graticule_built = graticule_key;
        }
        let mut arc_lines = Vec::new();
        let px_height = self.viewport.clamped(aspect).flat.height / viewport_px.y.max(1.0) as f64; //map-plane units per physical pixel, on a flat view
        let overlay_dev = (OVERLAY_MAX_DEV_PX * px_height).max(FLAT_RENDER_MAX_DEV);
        for line in lines {
            let mut s = 0.0;
            for [a, b] in polyline_arcs(dvecs(&line.points)) {
                s = push_arc_within(&mut arc_lines, a, b, s, &line.style, view, params, Some(overlay_dev));
            }
        }
        let sprites: Vec<SpriteInstance> = points.iter().map(|o| SpriteInstance::disk(dvec(o.pos), o.color, o.radius_px)).collect();
        self.overlay_line_count = self.lines.prepare(device, queue, &cam, &arc_lines);
        self.overlay_sprite_count = self.sprites.prepare(device, queue, &cam, &sprites);
    }

    //one label layer per set handed in, in the order given, synced like the marker layers, after each drawn layer's names: each lays out what changed, the glyphs that made are uploaded, and the view's placement then shows or hides every label, before each layer uploads its frame's changes. a repack of the glyph atlas while laying out moves glyphs the layers synced before it name, so they sync again until it holds still
    #[allow(clippy::too_many_arguments)]
    fn sync_labels(
        &mut self,
        core: &mut Bruhl,
        labels: &[&Labels],
        markers: &[&Markers],
        screen: Option<&Screen>,
        size: DVec2,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) {
        debug_assert!(
            labels.iter().enumerate().all(|(i, l)| labels[..i].iter().all(|m| m.id() != l.id())),
            "MapView::prepare: a Labels set is handed in twice"
        );
        let mut old = std::mem::take(&mut self.label_layers);
        for set in labels {
            let layer = match old.iter().position(|l| l.id == set.id()) {
                Some(i) => old.swap_remove(i),
                None => LabelLayer::new(device, set.id()),
            };
            self.label_layers.push(layer);
        }
        let names = &mut self.layers[..self.drawn];
        loop {
            let atlas = core.glyphs.layout();
            for state in names.iter_mut() {
                state.name_layer.sync(&state.names.store, &mut core.glyphs);
            }
            for (layer, set) in self.label_layers.iter_mut().zip(labels) {
                layer.sync(set, &mut core.glyphs);
            }
            if core.glyphs.layout() == atlas {
                break;
            }
        }
        core.text.sync_atlas(device, queue, &mut core.glyphs);
        self.glyph_atlas = Some(core.text.atlas_group());
        if let Some(screen) = screen {
            let mut layers: Vec<(&mut LabelGlyphs, &Labels)> = names.iter_mut().map(|s| (&mut s.name_layer.glyphs, &s.names.store)).collect();
            layers.extend(self.label_layers.iter_mut().map(|l| &mut l.glyphs).zip(labels.iter().copied()));
            let mut sprites: Vec<(&mut SpriteOrder, &Markers)> = self
                .marker_layers
                .iter_mut()
                .map(|l| l.sprites_mut())
                .zip(markers.iter().copied())
                .collect();
            place(&mut layers, &mut sprites, screen, size);
        }
        for layer in &mut self.marker_layers {
            layer.flush_hidden(queue);
        }
        for state in names {
            state.name_layer.flush(device, queue);
        }
        for layer in &mut self.label_layers {
            layer.flush(device, queue);
        }
    }

    //one marker layer per set handed in, in the order given: an existing layer catches up on what changed, a new set gets a fresh one, and the layers of sets no longer handed in are dropped
    fn sync_markers(
        &mut self,
        markers: &[&Markers],
        icons: &IconAtlas,
        view: View,
        params: ProjectionParams,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) {
        debug_assert!(
            markers.iter().enumerate().all(|(i, m)| markers[..i].iter().all(|n| n.id() != m.id())),
            "MapView::prepare: a Markers set is handed in twice"
        );
        let mut old = std::mem::take(&mut self.marker_layers);
        for set in markers {
            let mut layer = match old.iter().position(|l| l.id == set.id()) {
                Some(i) => old.swap_remove(i),
                None => MarkerLayer::new(device, set.id()),
            };
            let mut none = PathOverrides::default();
            let overrides = self.path_overrides.get_mut(&set.id()).unwrap_or(&mut none);
            overrides.prune(set);
            layer.sync(set, icons, view, params, overrides, device, queue);
            if overrides.is_empty() {
                self.path_overrides.remove(&set.id()); //its changes taken in, nothing is left to keep
            }
            self.marker_layers.push(layer);
        }
    }

    ///Draw this view as its last prepare left it, into a render pass on the core's target format and the viewport prepare was given: the shaded globe or flat map and the background image of the bottom layer, each layer's area fills, the graticule and each layer's edges (the edges after all the fills, or each layer's after its own, see ViewContent::edges_per_layer), then the markers and labels by z (see Label), then the overlays.
    pub fn paint(&self, core: &Bruhl, render_pass: &mut wgpu::RenderPass<'static>) {
        let view = self.viewport.view;
        if self.surface_drawn {
            self.globe.paint(render_pass, &core.globe);
        }
        if let Some(id) = &self.background_id {
            self.background.paint(render_pass, &core.background, id);
        }
        let layers = &self.layers[..self.drawn];
        if self.edges_per_layer {
            for (i, state) in layers.iter().enumerate() {
                state.paint_fills(core, render_pass);
                if i == 0 {
                    self.lines.paint_graticule(render_pass, &core.lines, view, self.graticule_count);
                }
                state.paint_edges(&self.lines, core, view, render_pass);
            }
        } else {
            for state in layers {
                state.paint_fills(core, render_pass);
            }
            self.lines.paint_graticule(render_pass, &core.lines, view, self.graticule_count);
            for state in layers {
                state.paint_edges(&self.lines, core, view, render_pass);
            }
        }
        //the markers and labels by z, ascending; within a z the paths, warped text (painted on the map), sprites, then flat text; then by layer (the marker sets, and the modes' names, bottom layer first, before the label sets, in the order handed in)
        enum Step<'a> {
            Paths(&'a MarkerLayer, std::ops::Range<u32>),
            Sprites(&'a MarkerLayer, &'a [SpriteRun]),
            Text(&'a LabelLayer, std::ops::Range<u32>, bool),
        }
        let mut steps: Vec<((i32, u8, usize), Step)> = Vec::new();
        for (k, layer) in self.marker_layers.iter().enumerate() {
            steps.extend(layer.path_runs().iter().map(|(z, run)| ((*z, 0, k), Step::Paths(layer, run.clone()))));
            let runs = layer.sprite_runs();
            for run in runs.chunk_by(|a, b| a.z == b.z) {
                steps.push(((run[0].z, 2, k), Step::Sprites(layer, run)));
            }
        }
        let label_layers = layers.iter().map(|state| &state.name_layer).chain(&self.label_layers);
        for (k, layer) in label_layers.enumerate() {
            for warped in [true, false] {
                let kind = if warped { 1 } else { 3 };
                steps.extend(
                    layer
                        .runs(warped)
                        .map(|run| ((run.z, kind, k), Step::Text(layer, run.range.clone(), warped))),
                );
            }
        }
        steps.sort_by_key(|(key, _)| *key);
        for (_, step) in steps {
            match step {
                Step::Paths(layer, run) => self.lines.draw_range(render_pass, &core.lines, view, &layer.path_buffer, run),
                Step::Sprites(layer, runs) => self.sprites.draw(render_pass, &core.sprites, view, &layer.sprite_buffer, runs),
                Step::Text(layer, range, warped) => {
                    if let Some(atlas) = &self.glyph_atlas {
                        core.text
                            .draw(render_pass, self.sprites.camera(), atlas, view, &layer.buffer, range, warped);
                    }
                }
            }
        }
        self.lines.paint_overlay(render_pass, &core.lines, view, self.overlay_line_count);
        self.sprites.paint_overlay(render_pass, &core.sprites, view, self.overlay_sprite_count);
    }
}

impl LayerState {
    fn new(device: &wgpu::Device, faces: &FacesProgram, map: &Arc<Map>) -> Self {
        let names = ModeLabels::default();
        Self {
            map: map.clone(),
            faces: FacesLayer::new(device, faces),
            edges: GrowableBuffer::new(device, wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST, 1.0, "lines.edges"),
            name_layer: LabelLayer::new(device, names.store.id()),
            names,
            tessellated: None,
            synced: None,
            arc_lines: Vec::new(),
            edge_starts: Vec::new(),
            edge_classes: Vec::new(),
            area_groups: Vec::new(),
            edge_shown: Vec::new(),
            edge_runs: Vec::new(),
            drawn: Instant::now(),
        }
    }

    //catch up on mode under the layer's overrides: the edges tessellated again for a new map or projection, then the colors, patterns, edge styles and names, each whole for another mode or map, else from the stamps last seen
    fn sync(&mut self, mode: &MapMode, overrides: &mut Overrides, view: View, params: ProjectionParams, device: &wgpu::Device, queue: &wgpu::Queue) {
        let map = mode.map();
        let key = (map.id(), view, params);
        let tessellate = self.tessellated != Some(key);
        if tessellate {
            (self.arc_lines, self.edge_starts) = tessellate_arcs(map, view, params);
            self.tessellated = Some(key);
        }
        //what this layer already holds of the mode, per array; None re-syncs that array whole
        let seen = self.synced.filter(|s| s.mode == mode.id);
        let same_map = seen.filter(|s| s.map == map.id());
        self.sync_area_colors(map, mode, overrides, same_map.map(|s| s.area_colors), device, queue);
        self.sync_area_patterns(map, mode, same_map.map(|s| s.area_patterns), device, queue);
        let edges_seen = same_map.filter(|s| !tessellate && s.border_styles == mode.border_styles);
        let regrouped = self.sync_edges(map, mode, overrides, edges_seen, device, queue);
        self.names.sync(map, mode, same_map.map(|s| s.labels), &self.area_groups, regrouped);
        if !Arc::ptr_eq(&self.map, map) {
            self.map = map.clone();
        }
        self.synced = Some(Synced {
            mode: mode.id,
            map: map.id(),
            area_colors: mode.area_colors.stamp(),
            area_patterns: mode.area_patterns.stamp(),
            area_groups: mode.area_groups.stamp(),
            edge_styles: mode.edge_styles.stamp(),
            border_styles: mode.border_styles,
            labels: LabelsSeen {
                areas: mode.area_labels_stamp(),
                groups: mode.group_labels_stamp(),
            },
        });
    }

    //the per-area colors under the overrides, whole when seen is None, else only the chunks written after the stamp seen and the areas whose override changed
    fn sync_area_colors(
        &mut self,
        map: &Map,
        mode: &MapMode,
        overrides: &mut Overrides,
        seen: Option<u64>,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) {
        let count = map.area_count();
        let mut changed = std::mem::take(&mut overrides.areas_changed);
        let overrides = &overrides.areas;
        let colors = |run: std::ops::Range<usize>| {
            run.map(|a| overrides.get(&a).copied().unwrap_or_else(|| mode.area_colors.get(a)).to_array())
                .collect::<Vec<_>>()
        };
        match seen {
            None => self.faces.upload_colors(device, queue, &colors(0..count)),
            Some(stamp) => {
                changed.retain(|&a| a < count);
                changed.sort_unstable();
                changed.dedup();
                let overridden = join_runs(changed.iter().map(|&a| a..a + 1), 0);
                for run in mode.area_colors.changed_since(stamp, count).into_iter().chain(overridden) {
                    self.faces.write_colors(queue, run.start, &colors(run));
                }
            }
        }
    }

    //the per-area patterns, like the colors
    fn sync_area_patterns(&mut self, map: &Map, mode: &MapMode, seen: Option<u64>, device: &wgpu::Device, queue: &wgpu::Queue) {
        let count = map.area_count();
        let patterns = |run: std::ops::Range<usize>| run.map(|a| PatternInstance::from(mode.area_patterns.get(a))).collect::<Vec<_>>();
        match seen {
            None => self.faces.upload_patterns(device, queue, &patterns(0..count)),
            Some(stamp) => {
                for run in mode.area_patterns.changed_since(stamp, count) {
                    self.faces.write_patterns(queue, run.start, &patterns(run));
                }
            }
        }
    }

    //the edge classes and styles under the overrides, whole when seen is None. otherwise reclassify the edges of each area whose group changed and restyle those whose class, own style or override changed, uploading only their instances. returns the groups an area left or joined
    fn sync_edges(
        &mut self,
        map: &Map,
        mode: &MapMode,
        overrides: &mut Overrides,
        seen: Option<Synced>,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> GroupChanges {
        let edge_count = map.edges().len();
        let overridden = std::mem::take(&mut overrides.edges_changed);
        let style_of = |e: usize, class| overrides.edges.get(&e).copied().unwrap_or_else(|| mode.edge_style(e, class)); //its override, else the mode's
        let Some(seen) = seen else {
            let old = std::mem::take(&mut self.area_groups);
            self.area_groups = (0..map.area_count()).map(|a| mode.area_groups.get(a)).collect();
            let regrouped = if old.len() == self.area_groups.len() {
                GroupChanges::Some(
                    old.iter()
                        .zip(&self.area_groups)
                        .filter(|(o, n)| o != n)
                        .flat_map(|(&o, &n)| [o, n])
                        .collect(),
                )
            } else {
                GroupChanges::All
            };
            let groups = &self.area_groups;
            self.edge_classes = (0..edge_count)
                .map(|e| map.edge_sides(EdgeId(e as u32)).class(|a| groups[a.index()]))
                .collect();
            self.edge_shown = (0..edge_count)
                .map(|e| {
                    let style = style_of(e, self.edge_classes[e]);
                    restyle_edge(&mut self.arc_lines, &self.edge_starts, e, &style);
                    style.shows()
                })
                .collect();
            self.rebuild_edge_runs();
            self.edges.upload(device, queue, &self.arc_lines);
            return regrouped;
        };
        let mut dirty = Vec::new();
        let mut regrouped = Vec::new();
        for run in mode.area_groups.changed_since(seen.area_groups, map.area_count()) {
            for a in run {
                let group = mode.area_groups.get(a);
                if group == self.area_groups[a] {
                    continue;
                }
                regrouped.extend([self.area_groups[a], group]);
                self.area_groups[a] = group;
                for e in map.area_cycles(AreaId(a as u32)).flatten().map(|(e, _)| e) {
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
        dirty.extend(overridden.into_iter().filter(|&e| e < edge_count));
        dirty.sort_unstable();
        dirty.dedup();
        //upload each run of adjacent restyled edges in one write
        let mut run: Option<(usize, usize)> = None; //instance range
        let mut flipped = false;
        for e in dirty {
            let style = style_of(e, self.edge_classes[e]);
            restyle_edge(&mut self.arc_lines, &self.edge_starts, e, &style);
            flipped |= std::mem::replace(&mut self.edge_shown[e], style.shows()) != style.shows();
            let (start, end) = (self.edge_starts[e] as usize, self.edge_starts[e + 1] as usize);
            run = match run {
                Some((s, end_so_far)) if end_so_far == start => Some((s, end)),
                Some((s, end_so_far)) => {
                    self.edges.write(queue, s, &self.arc_lines[s..end_so_far]);
                    Some((start, end))
                }
                None => Some((start, end)),
            };
        }
        if let Some((s, e)) = run {
            self.edges.write(queue, s, &self.arc_lines[s..e]);
        }
        if flipped {
            self.rebuild_edge_runs();
        }
        GroupChanges::Some(regrouped)
    }

    fn rebuild_edge_runs(&mut self) {
        let starts = &self.edge_starts;
        let shown = (0..self.edge_shown.len())
            .filter(|&e| self.edge_shown[e])
            .map(|e| starts[e]..starts[e + 1]);
        self.edge_runs = join_runs(shown, lines::RUN_GAP);
    }

    //the area fills, with the fill grid of the map the last prepare sized the colors for, which it baked
    fn paint_fills(&self, core: &Bruhl, render_pass: &mut wgpu::RenderPass<'static>) {
        if let Some(grid) = self.synced.and_then(|s| core.grids.get(&s.map)) {
            self.faces.paint(render_pass, &core.faces, &grid.buffers);
        }
    }

    //the edges shown, under the view's camera
    fn paint_edges(&self, lines: &LineLayer, core: &Bruhl, view: View, render_pass: &mut wgpu::RenderPass<'static>) {
        lines.draw_runs(render_pass, &core.lines, view, &self.edges, self.edge_runs.iter().cloned());
    }
}

//write one edge's style into its tessellated instances
fn restyle_edge(lines: &mut [LineInstance], starts: &[u32], e: usize, style: &LineStyle) {
    for line in &mut lines[starts[e] as usize..starts[e + 1] as usize] {
        line.set_style(style);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{cursor_to_surface, sphere::primitives::spherical_distance};
    use crate::{
        map::{Rect, ScreenPos},
        pick::{rect_size, screen_pos},
        sphere::primitives::dvec,
    };

    //the view cap holds every point the screen shows, from its corners in, and is off (0) once the corners look past the limb
    #[test]
    fn the_view_cap_holds_the_screen() {
        let rect = Rect::new(ScreenPos::new(0.0, 0.0), 1920.0, 1178.0);
        let aspect = (rect.width / rect.height) as f64;
        for span in [crate::MIN_SPAN, 0.01, 0.1] {
            let mut viewport = Viewport::globe(super::super::Camera::default());
            viewport.set_anchor(0.4, -1.0, span);
            let cap = globe_view_cap(&viewport.globe, aspect, 0.0);
            assert!(cap > 0.0, "span {span}");
            let nadir = viewport.globe.eye().normalize();
            for corner in [Vec2::ZERO, rect_size(rect), Vec2::new(rect.width, 0.0), Vec2::new(0.0, rect.height)] {
                let hit = cursor_to_surface(screen_pos(corner), rect, &viewport).map(dvec).unwrap();
                let from_nadir = spherical_distance(nadir, hit);
                assert!(
                    from_nadir <= cap * (1.0 + 1e-6) && from_nadir > 0.9 * cap,
                    "span {span}: {from_nadir} against {cap}"
                );
            }
        }
        let whole = Viewport::globe(super::super::Camera::default());
        assert_eq!(globe_view_cap(&whole.globe, aspect, 0.0), 0.0);
    }
}
