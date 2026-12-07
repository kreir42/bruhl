use crate::{
    map::{AreaId, Background, BorderClass, EdgeId, Map, MapFile},
    pick::{Hit, PickOptions, Rect, Screen, pick},
    render::{
        BackgroundFrame, BackgroundLayer, BackgroundProgram, DecodedImage, FacesLayer, FacesProgram, GlobeLayer, GlobeProgram, ImageError, LineLayer,
        LineProgram, LineStyle, Markers, OverlayArc, OverlayPoint, Projection, ProjectionParams, SpriteLayer, SpriteProgram, View, Viewport,
        buffer::join_runs,
        default_light_dir,
        faces::{AreaPattern, DEFAULT_PATTERN_PERIOD_PX, PatternInstance, bake_faces},
        flat::FLAT_RENDER_MAX_DEV,
        fonts::{FontId, GlyphAtlas, InvalidFont},
        graticule::graticule_lines,
        icons::{AtlasFull, IconAtlas, IconId},
        label_layer::{GroupChanges, LabelGlyphs, LabelLayer, LabelsSeen, ModeLabels, place},
        labels::{AreaLabel, Labels, NamesShown},
        lines::{self, EDGE_STYLE, HIDDEN, LineInstance, OVERLAY_MAX_DEV_PX, push_arc_within, tessellate_arcs},
        marker_layer::{MarkerLayer, SpriteOrder},
        sprites::{SpriteInstance, SpriteRun},
        text::TextProgram,
        tracked::Tracked,
    },
    sphere::primitives::{arc_is_well_defined, is_unit},
};
use glam::{DVec2, Mat4, Vec2, Vec3};
use std::{
    collections::{BTreeMap, HashMap},
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
    time::Duration,
};
use web_time::Instant; //std's panics on wasm32

const DEFAULT_BACKGROUND: [f32; 4] = [0.22, 0.38, 0.62, 1.0]; //the default surface color of the unlit globe/map
const TRANSPARENT: [f32; 4] = [0.0; 4];

static NEXT_MODE_ID: AtomicU64 = AtomicU64::new(0); //hands each MapMode a process-unique id

//the shared, view and mode-independent renderer state: the GPU programs (pipelines + view-independent buffers), the Map being drawn, the background image pool, the icon atlas, the fonts with their glyph atlas, and the baked face geometry (boundary rings plus one instance per area)
pub struct Bruhl {
    //shared GPU programs, one per pass
    globe: GlobeProgram,
    background: BackgroundProgram,
    faces: FacesProgram,
    lines: LineProgram,
    sprites: SpriteProgram,
    text: TextProgram,
    //retained model
    map: Arc<Map>,
    backgrounds: HashMap<String, BackgroundFrame>, //background image pool keyed by id; a MapMode draws one by id, and several modes/views can share one upload
    max_texture_side: u32,                         //the device's largest 2D texture, which a background image must fit
    icons: IconAtlas,                              //the marker icons, packed into the sprite program's atlas texture
    glyphs: GlyphAtlas,                            //the fonts and every glyph laid out so far, packed into the text program's atlas texture
    faces_built_for: Option<u64>, //the map id the faces program's geometry and instances were baked from; color-independent, so a recolor never re-bakes
}

//one map configuration: what to draw and in what styles, independent of any camera or projection. game state lands in dense arrays indexed by the Map's ids (area colors, patterns, groups and labels, per-edge styles), written one element at a time and kept apart from the Map, so a mode can be written before or across maps. every MapView drawing a mode uploads only what changed since it last looked
pub struct MapMode {
    id: u64,                                                  //process-unique; a MapView re-syncs everything when a different mode is bound
    background: Option<String>,                               //which background pool id to draw, or None for no image
    background_color: [f32; 4],                               //the unlit globe/flat-map surface
    graticule: Option<LineStyle>,                             //None hides the graticule
    border_styles: [Option<LineStyle>; 3],                    //per BorderClass, indexed by its discriminant; None hides the class
    area_colors: Tracked<[f32; 4]>, //per AreaId; transparent by default, so nothing is filled until the embedder colors an area
    area_patterns: Tracked<Option<AreaPattern>>, //per AreaId; none by default
    pattern_period_px: f32,         //the patterns' period on screen, logical pixels
    area_groups: Tracked<u32>,      //per AreaId; all in group 0 by default, so every border between two areas is WithinGroup
    edge_styles: Tracked<Option<LineStyle>>, //per EdgeId; None takes the style of the edge's class
    area_labels: Tracked<Option<AreaLabel>>, //per AreaId; none by default
    group_labels: BTreeMap<u32, (AreaLabel, u64)>, //per labeled group, its label and the stamp of its latest change
    group_labels_stamp: u64,        //the latest stamp handed to a group or bloc label, set or cleared
    bloc_labels: BTreeMap<u32, (Arc<[u32]>, AreaLabel, u64)>, //per labeled bloc, its groups (sorted, deduplicated), its label and the stamp of its latest change
}

//one view of a shared Bruhl under a given MapMode, drawing the Markers and Labels sets it is handed: its active view + cameras (a Viewport), the per-pass per-view GPU layers (camera uniforms + view-dependent line buffers + its area colors), one marker layer per marker set, one label layer per label set plus one for the mode's area and group labels, and the view-dependent edge tessellation. a MapView draws the core's map in its own projection without disturbing any other view's GPU state
pub struct MapView {
    viewport: Viewport,    //this view's active view plus both cameras
    pixels_per_point: f32, //physical pixels per logical pixel; scales every _px width, radius and dash length
    globe: GlobeLayer,
    background: BackgroundLayer,
    faces: FacesLayer,
    lines: LineLayer,
    sprites: SpriteLayer,
    marker_layers: Vec<MarkerLayer>,                    //one per Markers set the last prepare was handed, in draw order
    label_layers: Vec<LabelLayer>,                      //one per Labels set the last prepare was handed, in draw order
    mode_labels: ModeLabels,                            //the mode's area and group labels, fitted to their areas on screen under this view's groups
    mode_label_layer: LabelLayer,                       //and the layer drawing them
    names_view: Option<(Viewport, DVec2)>,              //the camera and logical size the names were last placed for
    name_budget: Option<Duration>,                      //per frame for placing names; None places them all at once
    tessellated: Option<(u64, View, ProjectionParams)>, //(map id, view, projection params) the edges were last tessellated for; a change re-bakes them
    synced: Option<Synced>,                             //the mode state the retained styles reflect
    graticule_built: Option<(View, ProjectionParams, LineStyle)>, //what the graticule lines were last built for; None when the mode hides it
    //cached tessellated geometry, restyled in place from the mode. rebuilt only when tessellated changes
    arc_lines: Vec<LineInstance>,
    edge_starts: Vec<u32>,                //edge e's instances are arc_lines[edge_starts[e]..edge_starts[e + 1]]
    edge_classes: Vec<BorderClass>,       //per EdgeId, under area_groups
    area_groups: Vec<u32>,                //per AreaId, the groups edge_classes were derived from
    edge_shown: Vec<bool>,                //per EdgeId, whether its style shows (LineStyle::shows)
    edge_runs: Vec<std::ops::Range<u32>>, //the instance ranges painted: the shown edges' joined across at most lines::RUN_GAP hidden instances, rebuilt only when an edge turns shown or hidden
    graticule_count: u32,
    //per-frame transient counts carried from prepare to paint
    overlay_line_count: u32,
    overlay_sprite_count: u32,
    background_id: Option<String>, //the background pool id this frame's prepare staged, or None if the mode drew no image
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

//one view's ephemeral, world-space overlays for a frame: interaction feedback (hover highlights, ghost geometry) tessellated fresh each frame, never retained, and drawn over everything else. empty by default
#[derive(Clone, Copy, Default)]
pub struct Overlays<'a> {
    pub arcs: &'a [OverlayArc],
    pub points: &'a [OverlayPoint],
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
    pub fn new(device: &wgpu::Device, target_format: wgpu::TextureFormat) -> Self {
        let sprites = SpriteProgram::new(device, target_format);
        let glyphs = GlyphAtlas::new(device.limits().max_texture_dimension_2d);
        Self {
            globe: GlobeProgram::new(device, target_format),
            background: BackgroundProgram::new(device, target_format),
            faces: FacesProgram::new(device, target_format),
            lines: LineProgram::new(device, target_format),
            text: TextProgram::new(device, target_format, sprites.camera_layout(), glyphs.side()),
            sprites,
            map: Arc::new(Map::default()),
            backgrounds: HashMap::new(),
            max_texture_side: device.limits().max_texture_dimension_2d,
            icons: IconAtlas::new(device.limits().max_texture_dimension_2d),
            glyphs,
            faces_built_for: None,
        }
    }

    //the map to draw, whose minimum feature size (Map::epsilon) the face pass and picking derive their tolerances from; each MapView re-tessellates on its own when the map id (or its view/params) changes
    pub fn set_map(&mut self, map: Arc<Map>) {
        self.map = map;
    }

    pub fn map(&self) -> &Arc<Map> {
        &self.map
    }

    //add or replace a background image in the pool under id; a MapMode draws it by selecting that id. the GPU texture is (re)uploaded by prepare when the image's Arc changes, and shared by every mode/view that names the id. the image must fit max_texture_side
    pub fn set_background(&mut self, id: &str, background: BackgroundFrame) {
        match self.backgrounds.get_mut(id) {
            Some(pooled) => *pooled = background,
            None => {
                self.backgrounds.insert(id.to_owned(), background);
            }
        }
    }

    //decode a .bruhl file's background image and pool it under the background's id, for a MapMode to draw with set_background. decoding a large image takes a while (tenths of a second for 4k×2k), so load only those a game shows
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

    //drop a background image from the pool; its GPU texture is released on the next prepare. a no-op if the id was never added
    pub fn remove_background(&mut self, id: &str) {
        self.backgrounds.remove(id);
    }

    //pixels across the widest image the device takes as a texture: DecodedImage::decode's max_side for a background
    pub fn max_texture_side(&self) -> u32 {
        self.max_texture_side
    }

    //add an icon for markers to draw (MarkerStyle::icon), packed into the shared atlas texture and uploaded by the next prepare. mask, an image of the icon's size, marks the part a marker's MarkerStyle::secondary recolors, weighted per texel by its red channel times its alpha; without one the whole icon tints by MarkerStyle::color. refused when it cannot fit even an atlas of the device's largest texture size. adding an icon that does not fit the atlas's free space repacks every icon, growing the atlas if need be, after which each view rebuilds its marker sprites once
    pub fn add_icon(&mut self, image: DecodedImage, mask: Option<DecodedImage>) -> Result<IconId, AtlasFull> {
        self.icons.add(image, mask)
    }

    //drop an icon; markers still naming it draw as disks, and its atlas space is reclaimed at the next repack. returns whether the id was live
    pub fn remove_icon(&mut self, id: IconId) -> bool {
        self.icons.remove(id)
    }

    //add a TrueType or OpenType font for labels to draw in (LabelStyle::font, AreaLabelStyle::font). its glyphs are made as they are first laid out: one signed distance field per glyph, shared by every size and every view, so changing a label's text or size makes nothing new once its glyphs have been drawn
    pub fn add_font(&mut self, bytes: Vec<u8>) -> Result<FontId, InvalidFont> {
        self.glyphs.add_font(bytes)
    }

    //bake the shared, view-independent state for this frame: the face geometry and per-area instances (re-baked only on a map change), the background texture pool (re-uploaded only when an image changes, dropped when removed), the icon atlas (uploading only the icons added since, or the whole atlas after a repack) and the glyph atlas (the same; each view also uploads the glyphs its own labels make). cheap and idempotent if nothing changed
    pub fn prepare(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        let map_id = self.map.id();
        if self.faces_built_for != Some(map_id) {
            let (grid, instances) = bake_faces(&self.map, self.map.epsilon() * 0.25);
            self.faces.upload_geometry(device, queue, &grid, &instances);
            self.faces_built_for = Some(map_id);
        }
        self.background.sync(device, queue, &self.backgrounds);
        self.sprites.sync_atlas(device, queue, &mut self.icons);
        self.text.sync_atlas(device, queue, &mut self.glyphs);
    }

    //exterior-reference nudge off a boundary edge for the face pass, a quarter of the map's minimum feature size (Map::epsilon) so it can never overshoot the thinnest legal feature; a pick nudges as far
    fn reference_offset(&self) -> f32 {
        (self.map.epsilon() * 0.25) as f32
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
            area_colors: Tracked::new(TRANSPARENT),
            area_patterns: Tracked::new(None),
            pattern_period_px: DEFAULT_PATTERN_PERIOD_PX,
            area_groups: Tracked::new(0),
            edge_styles: Tracked::new(None),
            area_labels: Tracked::new(None),
            group_labels: BTreeMap::new(),
            group_labels_stamp: 0,
            bloc_labels: BTreeMap::new(),
        }
    }
}

//every per-element setter below is a no-op when the value is unchanged, so an embedder can re-push unchanged state every tick; an id past the current map's end is kept for a later map that has it
impl MapMode {
    pub fn new() -> Self {
        Self::default()
    }

    //style the mode the way a .bruhl file says, by one of its layers (or none): every area's color and border group in one call
    pub fn set_file_style(&mut self, file: &MapFile, layer: Option<&str>) {
        let (colors, groups) = file.area_style(layer);
        self.set_area_colors(&colors);
        self.set_area_groups(&groups);
    }

    //which background pool id to draw, or None to draw only the plain shaded globe. an id not in the Bruhl's pool (set_background, load_background) draws nothing until it is
    pub fn set_background(&mut self, id: Option<&str>) {
        if self.background.as_deref() != id {
            self.background = id.map(str::to_owned);
        }
    }

    //the graticule line style, or None to hide it. each view rebuilds its graticule lines only when this (or its view/params) changes
    pub fn set_graticule(&mut self, style: Option<LineStyle>) {
        self.graticule = style;
    }

    //the unlit globe/flat-map surface color. pushed to the globe pass every frame, so no rebuild is needed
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

    //a pattern drawn over an area's fill in its own color (stripes for occupied territory, say), or None for a plain fill, the default. an area with a transparent fill and a pattern draws just the pattern. a view uploads 20 bytes per changed area
    pub fn set_area_pattern(&mut self, id: AreaId, pattern: Option<AreaPattern>) {
        self.area_patterns.set(id.index(), pattern);
    }

    //every area's pattern, indexed by AreaId; areas past the end of patterns return to a plain fill
    pub fn set_area_patterns(&mut self, patterns: &[Option<AreaPattern>]) {
        self.area_patterns.set_all(patterns);
    }

    //how far apart, in logical pixels, a pattern's stripes or dots sit on screen, measured across them; 10 by default. the spacing on the surface follows the zoom in steps of two, so the marks stay put on the map while panning and zooming, and each step fades into the next. pushed every frame, so a change rebuilds nothing
    pub fn set_pattern_period(&mut self, period_px: f32) {
        self.pattern_period_px = period_px;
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

    //an area's label, fitted to the largest box of its text's shape that stays inside it (see AreaLabelStyle), or None for none, the default
    pub fn set_area_label(&mut self, id: AreaId, label: Option<AreaLabel>) {
        self.area_labels.set(id.index(), label);
    }

    //every area's label, indexed by AreaId; areas past the end of labels lose theirs
    pub fn set_area_labels(&mut self, labels: &[Option<AreaLabel>]) {
        self.area_labels.set_all(labels);
    }

    //a group's label (a country's name over its provinces), or None for none, the default: fitted to the largest box of its text's shape that stays inside the group's areas, like an area label. a view finds that point again for a group only when its areas change, so the label follows the group's borders as areas change hands
    pub fn set_group_label(&mut self, group: u32, label: Option<AreaLabel>) {
        if self.group_labels.get(&group).map(|(l, _)| l) == label.as_ref() {
            return;
        }
        self.group_labels_stamp += 1;
        match label {
            Some(label) => {
                self.group_labels.insert(group, (label, self.group_labels_stamp));
            }
            None => {
                self.group_labels.remove(&group);
            }
        }
    }

    //a bloc's label (an alliance's name over its member countries), or None for none, the default: fitted over the areas of all of its groups as a group label is over one group's, and found again when any of those groups' areas change. blocs are numbered apart from groups, so bloc 1 and group 1 are two labels
    pub fn set_bloc_label(&mut self, bloc: u32, groups: &[u32], label: Option<AreaLabel>) {
        let label = label.map(|l| {
            let mut groups = groups.to_vec();
            groups.sort_unstable();
            groups.dedup(); //a group listed twice would count its areas twice
            (Arc::<[u32]>::from(groups), l)
        });
        if self.bloc_labels.get(&bloc).map(|(g, l, _)| (g, l)) == label.as_ref().map(|(g, l)| (g, l)) {
            return;
        }
        self.group_labels_stamp += 1;
        match label {
            Some((groups, label)) => {
                self.bloc_labels.insert(bloc, (groups, label, self.group_labels_stamp));
            }
            None => {
                self.bloc_labels.remove(&bloc);
            }
        }
    }

    pub(crate) fn area_label(&self, a: usize) -> Option<&AreaLabel> {
        self.area_labels.get_ref(a).as_ref()
    }

    pub(crate) fn area_label_changes(&self, seen: u64, len: usize) -> Vec<std::ops::Range<usize>> {
        self.area_labels.changed_since(seen, len)
    }

    pub(crate) fn group_label(&self, group: u32) -> Option<&AreaLabel> {
        self.group_labels.get(&group).map(|(l, _)| l)
    }

    //every group label with the stamp of its latest change
    pub(crate) fn group_labels(&self) -> impl Iterator<Item = (u32, &AreaLabel, u64)> {
        self.group_labels.iter().map(|(&g, (l, stamp))| (g, l, *stamp))
    }

    pub(crate) fn bloc_label(&self, bloc: u32) -> Option<(&[u32], &AreaLabel)> {
        self.bloc_labels.get(&bloc).map(|(g, l, _)| (&g[..], l))
    }

    //every bloc label with its groups and the stamp of its latest change
    pub(crate) fn bloc_labels(&self) -> impl Iterator<Item = (u32, &[u32], u64)> {
        self.bloc_labels.iter().map(|(&b, (g, _, stamp))| (b, &g[..], *stamp))
    }

    pub(crate) fn area_labels_stamp(&self) -> u64 {
        self.area_labels.stamp()
    }

    pub(crate) fn group_labels_stamp(&self) -> u64 {
        self.group_labels_stamp
    }

    fn edge_style(&self, e: usize, class: BorderClass) -> LineStyle {
        self.edge_styles.get(e).or(self.border_styles[class as usize]).unwrap_or(HIDDEN)
    }

    //whether an edge of map draws under this mode, so a pick skips the hidden ones
    pub(crate) fn edge_shown(&self, map: &Map, e: EdgeId) -> bool {
        let class = map.edge_sides(e).class(|a| self.area_groups.get(a.index()));
        self.edge_style(e.index(), class).shows()
    }
}

impl MapView {
    pub fn new(device: &wgpu::Device, core: &Bruhl) -> Self {
        let mode_labels = ModeLabels::default();
        Self {
            viewport: Viewport::default(),
            pixels_per_point: 1.0,
            globe: GlobeLayer::new(device, &core.globe),
            background: BackgroundLayer::new(device, &core.background),
            faces: FacesLayer::new(device, &core.faces),
            lines: LineLayer::new(device, &core.lines),
            sprites: SpriteLayer::new(device, &core.sprites),
            marker_layers: Vec::new(),
            label_layers: Vec::new(),
            mode_label_layer: LabelLayer::new(device, mode_labels.store.id()),
            mode_labels,
            names_view: None,
            name_budget: None,
            tessellated: None,
            synced: None,
            graticule_built: None,
            arc_lines: Vec::new(),
            edge_starts: Vec::new(),
            edge_classes: Vec::new(),
            area_groups: Vec::new(),
            edge_shown: Vec::new(),
            edge_runs: Vec::new(),
            graticule_count: 0,
            overlay_line_count: 0,
            overlay_sprite_count: 0,
            background_id: None,
        }
    }

    //set both cameras; drives this view's camera uniforms and flat-view tessellation params
    pub fn set_viewport(&mut self, viewport: Viewport) {
        self.viewport = viewport;
    }

    //the host's display scale (e.g. egui's pixels_per_point), so line widths, dash lengths and marker radii are given in logical pixels; 1.0 by default. applied in the shaders, so a change re-tessellates nothing
    pub fn set_pixels_per_point(&mut self, pixels_per_point: f32) {
        self.pixels_per_point = pixels_per_point;
    }

    //how long each prepare may spend placing the mode's area and group names again after the camera or size changed: None (the default) places them all in the frame of the change, so they always fit the view; Some(budget) places them in order (never placed, then by priority, then the longest waiting) until the budget runs out, at least one a frame, the rest keeping their last place meanwhile, which bounds a frame's cost on maps with many names. each view has its own budget
    pub fn set_name_budget(&mut self, budget: Option<Duration>) {
        self.name_budget = budget;
    }

    //which of the mode's names this view draws: its area, group and bloc labels, all by default. the others it neither places nor keeps, so they cost it nothing
    pub fn set_names_shown(&mut self, shown: NamesShown) {
        self.mode_labels.set_shown(shown);
    }

    //what lies under the cursor (logical points, like rect, the area this view draws into) through this view's viewport, so it matches what the view draws: the topmost marker this view's placement shows, else the nearest path, else the nearest edge, else the area (see pick::pick). map, mode and markers should be what this view draws: the mode decides which edges are hidden and so unpickable, and a Hit::Marker or Hit::Path names its set by its index in markers
    pub fn pick(&self, cursor: Vec2, rect: Rect, map: &Map, mode: &MapMode, markers: &[&Markers], options: PickOptions) -> Option<Hit> {
        //a marker this view's placement hides is not picked, the layer found by its set's id
        let hidden = |set: usize, id| {
            self.marker_layers
                .iter()
                .find(|l| l.id == markers[set].id())
                .is_some_and(|l| l.sprites().hidden(id))
        };
        pick(cursor, rect, &self.viewport, map, mode, markers, hidden, options)
    }

    //upload this view's retained state under the given mode, the marker and label sets it draws this frame (in draw order: by z first, then a later set over an earlier one; see Label) and this frame's ephemeral overlays; call after the core's prepare and before this view's paint. takes the core mutably to lay out text, making the glyphs its labels need. re-tessellates the edges only when the map/view/params changed. under the same mode, uploads only the area colors, patterns and edge styles written since the last prepare, and reclassifies only the edges of areas whose group changed; a different mode, a new map or a border-class style change re-syncs everything. each marker set uploads only the markers moved or restyled and the paths restyled since this view last drew it (and its sprites whole once after an icon repack or removal); each label set the labels moved, restyled or given a new text, and every frame the labels and hiding markers the placement shows or hides (see Label, Collision); a set not handed in is dropped with its GPU buffers. the mode's area and group names are placed again in their areas' room on screen where their labels or the groups' areas changed, and all of them once the camera or size changes, within the view's name budget (see set_name_budget); a warped name is fitted to its whole area on the surface once, when it or its areas change, and never for a camera move. rebuilds the graticule only when its style or the view/params changed. viewport_px is this view's render-target size in physical pixels: the size of the viewport paint draws into, which sits at a whole-pixel origin in the framebuffer (as egui_wgpu's callback viewport does: pass its width_px and height_px), since the face fill rebuilds each pixel's place on the map from it. the overlays are world-space arcs/points; the view tessellates them for its active view
    #[allow(clippy::too_many_arguments)]
    pub fn prepare(
        &mut self,
        core: &mut Bruhl,
        mode: &MapMode,
        markers: &[&Markers],
        labels: &[&Labels],
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        viewport_px: Vec2,
        overlays: Overlays,
    ) {
        let aspect = if viewport_px.y > 0.0 {
            (viewport_px.x / viewport_px.y) as f64
        } else {
            1.0
        };
        let params = self.viewport.flat.params;
        let view = self.viewport.view;
        let cam = CameraFrame::build(&self.viewport.clamped(aspect), aspect, viewport_px, self.pixels_per_point);
        let map = &core.map;
        let key = (map.id(), view, params);
        let tessellate = self.tessellated != Some(key);
        if tessellate {
            (self.arc_lines, self.edge_starts) = tessellate_arcs(map, view, params);
            self.tessellated = Some(key);
        }
        //what this view already holds of the mode, per array; None re-syncs that array whole
        let seen = self.synced.filter(|s| s.mode == mode.id);
        let same_map = seen.filter(|s| s.map == map.id());
        self.sync_area_colors(map, mode, same_map.map(|s| s.area_colors), device, queue);
        self.sync_area_patterns(map, mode, same_map.map(|s| s.area_patterns), device, queue);
        let edges_seen = same_map.filter(|s| !tessellate && s.border_styles == mode.border_styles);
        let regrouped = self.sync_edges(map, mode, edges_seen, device, queue);
        self.mode_labels.sync(map, mode, same_map.map(|s| s.labels), &self.area_groups, regrouped);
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
        self.sync_markers(markers, &core.icons, view, params, device, queue);
        let size = (viewport_px / self.pixels_per_point.max(1e-6)).as_dvec2();
        let screen = Screen::new(
            size.as_vec2() * 0.5,
            Rect {
                min: Vec2::ZERO,
                size: size.as_vec2(),
            },
            &self.viewport,
        );
        if let Some(screen) = &screen {
            if self.names_view != Some((self.viewport, size)) {
                self.mode_labels.view_moved();
                self.names_view = Some((self.viewport, size));
            }
            let deadline = self.name_budget.map(|b| Instant::now() + b);
            let glyphs = &self.mode_label_layer.glyphs;
            self.mode_labels
                .place_names(&core.map, &mut core.glyphs, screen, size, deadline, |id| glyphs.blocked(id));
        }
        self.sync_labels(core, labels, markers, screen.as_ref(), size, device, queue);
        self.globe.prepare(queue, &cam, mode.background_color);
        match mode.background.as_deref().and_then(|id| Some((id, core.backgrounds.get(id)?))) {
            Some((id, bg)) => {
                self.background.prepare(queue, &cam, bg);
                if self.background_id.as_deref() != Some(id) {
                    self.background_id = Some(id.to_owned()); //only on a change: no allocation per frame
                }
            }
            None => self.background_id = None,
        }
        self.faces.prepare(queue, &cam, core.reference_offset(), mode.pattern_period_px);
        let graticule_key = mode.graticule.map(|style| (view, params, style));
        if self.graticule_built != graticule_key {
            let lines = graticule_key.map_or_else(Vec::new, |(view, params, style)| graticule_lines(view, params, &style));
            self.graticule_count = self.lines.upload_graticule(device, queue, &lines);
            self.graticule_built = graticule_key;
        }
        let mut arc_lines = Vec::new();
        let px_height = self.viewport.clamped(aspect).flat.height / viewport_px.y.max(1.0) as f64; //map-plane units per physical pixel, on a flat view
        let overlay_dev = (OVERLAY_MAX_DEV_PX * px_height).max(FLAT_RENDER_MAX_DEV);
        for o in overlays.arcs {
            debug_assert!(is_unit(o.a) && is_unit(o.b), "overlay arc endpoint is not a unit vector");
            debug_assert!(arc_is_well_defined(o.a, o.b), "overlay arc has coincident or antipodal endpoints");
            push_arc_within(&mut arc_lines, o.a, o.b, 0.0, &o.style, view, params, Some(overlay_dev));
        }
        let sprites: Vec<SpriteInstance> = overlays
            .points
            .iter()
            .map(|o| {
                debug_assert!(is_unit(o.pos), "overlay point is not a unit vector");
                SpriteInstance::disk(o.pos, o.color, o.radius_px)
            })
            .collect();
        self.overlay_line_count = self.lines.prepare(device, queue, &cam, &arc_lines);
        self.overlay_sprite_count = self.sprites.prepare(device, queue, &cam, &sprites);
    }

    //one label layer per set handed in, in the order given, synced like the marker layers, plus the mode's: each lays out what changed, the glyphs that made are uploaded, and the view's placement then shows or hides every label, before each layer uploads its frame's changes. a repack of the glyph atlas while laying out moves glyphs the layers synced before it name, so they sync again until it holds still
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
        loop {
            let atlas = core.glyphs.layout();
            self.mode_label_layer.sync(&self.mode_labels.store, &mut core.glyphs);
            for (layer, set) in self.label_layers.iter_mut().zip(labels) {
                layer.sync(set, &mut core.glyphs);
            }
            if core.glyphs.layout() == atlas {
                break;
            }
        }
        core.text.sync_atlas(device, queue, &mut core.glyphs);
        if let Some(screen) = screen {
            let mut layers: Vec<(&mut LabelGlyphs, &Labels)> = vec![(&mut self.mode_label_layer.glyphs, &self.mode_labels.store)];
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
        self.mode_label_layer.flush(device, queue);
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
            layer.sync(set, icons, view, params, device, queue);
            self.marker_layers.push(layer);
        }
    }

    //the per-area colors, whole when seen is None, else only the chunks written after the stamp seen
    fn sync_area_colors(&mut self, map: &Map, mode: &MapMode, seen: Option<u64>, device: &wgpu::Device, queue: &wgpu::Queue) {
        let count = map.area_count();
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

    //the edge classes and styles, whole when seen is None. otherwise reclassify the edges of each area whose group changed and restyle those whose class or own style changed, uploading only their instances. returns the groups an area left or joined
    fn sync_edges(&mut self, map: &Map, mode: &MapMode, seen: Option<Synced>, device: &wgpu::Device, queue: &wgpu::Queue) -> GroupChanges {
        let edge_count = map.edges().len();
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
                    let style = mode.edge_style(e, self.edge_classes[e]);
                    restyle_edge(&mut self.arc_lines, &self.edge_starts, e, &style);
                    style.shows()
                })
                .collect();
            self.rebuild_edge_runs();
            self.lines.upload_static(device, queue, &self.arc_lines);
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
                for e in map.area_cycles(AreaId(a as u32)).flatten().map(|d| d.edge()) {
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
        let mut flipped = false;
        for e in dirty {
            let style = mode.edge_style(e, self.edge_classes[e]);
            restyle_edge(&mut self.arc_lines, &self.edge_starts, e, &style);
            flipped |= std::mem::replace(&mut self.edge_shown[e], style.shows()) != style.shows();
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

    //draw order: shaded globe, background image, face fills, graticule, edges, every warped label (the mode's area and group labels first, then each label set's in the order prepare was handed them), the mode's flat area and group labels, then each marker set's paths and sprites in that order (a set's flat sprites and decals together in its draw order), then each label set's flat labels in that order, then the overlay arcs and points. draws with the shared core's pipelines + face geometry and this view's own camera/buffers, as staged by the last prepare. a label layer laid out before another view's labels repacked the glyph atlas this frame names moved glyphs, so it sits this frame out
    pub fn paint(&self, core: &Bruhl, render_pass: &mut wgpu::RenderPass<'static>) {
        let view = self.viewport.view;
        self.globe.paint(render_pass, &core.globe);
        if let Some(id) = &self.background_id {
            self.background.paint(render_pass, &core.background, id);
        }
        //the colors index the core's instances by AreaId, so they must have been sized for the map the core baked
        if self.synced.is_some_and(|s| core.faces_built_for == Some(s.map)) {
            self.faces.paint(render_pass, &core.faces);
        }
        self.lines
            .paint_map(render_pass, &core.lines, view, self.graticule_count, &self.edge_runs);
        //the markers and labels by z, ascending; within a z the paths, warped text (painted on the map), sprites, then flat text; then by layer (the marker sets, and the mode's names before the label sets, in the order handed in)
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
        let label_layers = std::iter::once(&self.mode_label_layer).chain(&self.label_layers);
        for (k, layer) in label_layers.enumerate().filter(|(_, layer)| layer.current(&core.glyphs)) {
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
                Step::Text(layer, range, warped) => core.text.draw(render_pass, self.sprites.camera(), view, &layer.buffer, range, warped),
            }
        }
        self.lines.paint_overlay(render_pass, &core.lines, view, self.overlay_line_count);
        self.sprites.paint_overlay(render_pass, &core.sprites, view, self.overlay_sprite_count);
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
    use crate::{Rect, cursor_to_surface, sphere::primitives::spherical_distance};

    //the view cap holds every point the screen shows, from its corners in, and is off (0) once the corners look past the limb
    #[test]
    fn the_view_cap_holds_the_screen() {
        let rect = Rect {
            min: Vec2::ZERO,
            size: Vec2::new(1920.0, 1178.0),
        };
        let aspect = (rect.size.x / rect.size.y) as f64;
        for span in [crate::MIN_SPAN, 0.01, 0.1] {
            let mut viewport = Viewport::globe(super::super::Camera::default());
            viewport.set_anchor(0.4, -1.0, span);
            let cap = globe_view_cap(&viewport.globe, aspect, 0.0);
            assert!(cap > 0.0, "span {span}");
            let nadir = viewport.globe.eye().normalize();
            for corner in [Vec2::ZERO, rect.size, Vec2::new(rect.size.x, 0.0), Vec2::new(0.0, rect.size.y)] {
                let hit = cursor_to_surface(corner, rect, &viewport).unwrap().point;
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
