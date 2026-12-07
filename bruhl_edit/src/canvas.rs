//the map canvas the apps draw and edit in: one bruhl view of the editor's map, whose drags orbit or move a vertex (or an app's point), whose scroll zooms, whose held arrow keys move the map and whose clicks drive the active tool, with the hover and ghost overlays. the app styles the map through a callback, hands it the points it draws (set_points), and owns everything around it
use crate::{
    editor::{EditData, Editor, Tool},
    input::{DEFAULT_SNAP_RADIUS_PX, DEFAULT_SNAP_RADIUS_RAD, SnapTarget},
    scene::{EDGE_STYLE, GRATICULE_STYLE, VERTEX_RADIUS, arcs, vertices},
};
use bruhl::{
    __private::geo::unit_to_lat_lon, AreaId, BorderClass, Color, FontId, Hit, HitTarget, ImagePlacement, ImageProjection, LabelPlace, LabelStyle,
    Labels, MARKER_Z, Map, MapMode, Marker, MarkerId, MarkerRef, MarkerStyle, Markers, PickOptions, Projection, ProjectionParams, View, Viewport,
    cursor_to_surface, pixel_radius_to_rad,
};
use bruhl_egui::{MapScene, Scene, ViewFrame};
use bruhl_wgpu::Bruhl;
use glam::DVec3;
use std::{ops::RangeInclusive, sync::Arc};

const ZOOM_SENSITIVITY: f64 = 0.0015;
const ARROW_PAN: f32 = 0.6; //how far a held arrow key moves the map, in canvas heights per second, so alike on screen at any zoom
const MAX_ARROW_DT: f32 = 0.1; //seconds: the longest step one frame of a held arrow key takes, so a slow frame doesn't jump
const BACKDROP: egui::Color32 = egui::Color32::from_rgb(8, 10, 16); //behind the globe and off the flat map
const MIN_BAND_DEG: f64 = 0.1; //a background image's top latitude stays this far above its bottom, so its band never closes up
const POINT_Z: i32 = MARKER_Z + 10; //an app's points draw over the vertex sprites
const POINT_PICK_MARGIN_PX: f32 = 4.0; //a point is picked this far past its sprite's edge
const POINT_LABEL_STYLE_PX: f32 = 13.0; //a point label's em, logical pixels
const POINT_LABEL_GAP_PX: f32 = 3.0; //between a point's sprite and its label

//a point an app draws on the canvas, such as a city: its sprite, an optional label beside it, and the app's tag for it, which the canvas reports picks and drags by
#[derive(Clone, Debug, PartialEq)]
pub struct CanvasPoint {
    pub pos: DVec3,
    pub style: MarkerStyle,
    pub label: Option<String>,
    pub tag: u64,
}

//the canvas's scene: one mode and one view, which draws two marker sets, the vertex sprites (with a tool that edits the geometry) and the app's points, and the points' labels
const MODE: usize = 0;
const VIEW: usize = 0;
const VERTICES: usize = 0;
const POINTS: usize = 1;
const POINT_LABELS: usize = 0;

//an edit (or a load) bakes a map with a new id, renumbering its dense ids: hand it to the mode and refill the vertex sprites from it. the area colors go back to transparent, for the app's style to fill again. returns whether the map was new
fn sync_map<D: EditData>(scene: &mut Scene, editor: &Editor<D>) -> bool {
    if scene.modes[MODE].map().id() == editor.map().id() {
        return false;
    }
    scene.modes[MODE].set_map(editor.map());
    let vertices = &mut scene.markers[VERTICES];
    vertices.clear();
    for &marker in editor.vertex_markers() {
        vertices.add(marker);
    }
    scene.modes[MODE].set_area_colors(&[]);
    true
}

//the Move and Remove tools pick what they act on: a vertex sprite reaches DEFAULT_SNAP_RADIUS_PX from its center, an edge as far from its center line, as snapping's pixel term does
fn hover_pick(edges: bool) -> PickOptions {
    PickOptions {
        markers: true,
        labels: false,
        paths: false,
        edges,
        areas: false,
        marker_margin_px: DEFAULT_SNAP_RADIUS_PX as f32 - VERTEX_RADIUS,
        line_tolerance_px: DEFAULT_SNAP_RADIUS_PX as f32,
    }
}

//what the in-progress left-drag is doing, decided once at drag start
#[derive(Clone, Copy, Debug, PartialEq, Default)]
enum DragKind {
    #[default]
    None,
    Orbit,      //rotate the camera
    MoveVertex, //drag the vertex grabbed at drag start
    MovePoint {
        marker: MarkerId,
        tag: u64,
        from: DVec3,
    }, //drag the app's point grabbed at drag start, with the Place tool
    Canceled,   //a Move or Place drag canceled by Esc: neither moves nor orbits until release
}

//what happened on the canvas this frame that the app may act on
#[derive(Clone, Copy, Debug, Default)]
pub struct CanvasResponse {
    pub hovered_area: Option<AreaId>,      //the area under the cursor, with the Label tool; tagged with its graph face
    pub selected: bool,                    //a Label-tool click picked a face (or none), already set as the editor's selection
    pub double_clicked: bool,              //a Label-tool double-click on a face, which is selected
    pub hovered_point: Option<u64>,        //the tag of the app's point under the cursor, with the Place tool
    pub clicked_point: Option<u64>,        //a Place-tool click on a point, by tag
    pub clicked_empty: Option<DVec3>,      //a Place-tool click on the surface off every point, where
    pub moved_point: Option<(u64, DVec3)>, //a Place-tool drag of a point, released on the surface: its tag and where. the canvas shows it there until the app's next set_points
}

pub struct Canvas {
    pub viewport: Viewport, //both cameras plus the active view
    pub show_graticule: bool,
    pub tint_selection: bool, //tint the selected face; off when the app's style draws the selection itself
    last_hit: Option<DVec3>,
    drag: DragKind,
    scene: MapScene,
    font: Option<FontId>,          //the point labels' font, added to the core the first time a point has a label
    tinted: Option<(u64, AreaId)>, //the area the mode currently tints for the selection, so a new pick can clear it, and the id of the map it is in: a new map's colors start cleared
}

impl Canvas {
    pub fn new(render_state: &egui_wgpu::RenderState) -> Self {
        let scene = MapScene::new(render_state);
        scene.with(|scene| {
            let mut mode = MapMode::new(Arc::new(Map::default())); //the editor's map comes with the first frame (sync_map)
            for class in BorderClass::ALL {
                mode.set_border_style(class, Some(EDGE_STYLE)); //every edge alike, whatever it separates, until the app styles them
            }
            scene.modes.push(mode);
            scene.add_view();
            scene.markers.extend([Markers::new(), Markers::new()]);
            scene.labels.push(Labels::new());
        });
        Self {
            viewport: Viewport::default(),
            show_graticule: true,
            tint_selection: true,
            last_hit: None,
            drag: DragKind::None,
            scene,
            font: None,
            tinted: None,
        }
    }

    //where the cursor is on the sphere this frame, None off it
    pub fn last_hit(&self) -> Option<DVec3> {
        self.last_hit
    }

    //the canvas's core and mode, for state the app sets once or rarely (border styles, a background)
    pub fn with_mode<R>(&self, f: impl FnOnce(&mut Bruhl, &mut MapMode) -> R) -> R {
        self.scene.with(|scene| f(&mut scene.core, &mut scene.modes[MODE]))
    }

    //the app's points, in place of the last ones: call when they change, since it rebuilds every sprite and label. a point's label sits beside it where it fits
    pub fn set_points(&mut self, points: impl IntoIterator<Item = CanvasPoint>) {
        let font = &mut self.font;
        self.scene.with(|Scene { core, markers, labels, .. }| {
            let (sprites, names) = (&mut markers[POINTS], &mut labels[POINT_LABELS]);
            sprites.clear();
            names.clear();
            let fallbacks: std::sync::Arc<[LabelPlace]> = LabelPlace::around(POINT_LABEL_GAP_PX).into();
            for point in points {
                let radius = match point.style.size {
                    bruhl::MarkerSize::Px(r) => r,
                    _ => 0.0,
                };
                let marker = sprites.add(Marker {
                    z: POINT_Z,
                    tag: point.tag,
                    ..Marker::new(point.pos.into(), point.style)
                });
                let Some(text) = point.label else { continue };
                let font = *font.get_or_insert_with(|| {
                    core.add_font(epaint_default_fonts::UBUNTU_LIGHT.to_vec())
                        .expect("egui's default font parses")
                });
                let style = LabelStyle::new(font, POINT_LABEL_STYLE_PX, Color::WHITE).with_halo(Color::BLACK.with_alpha(0.85), 2.0);
                let first = LabelPlace::around(POINT_LABEL_GAP_PX + radius)[0];
                names.add(bruhl::Label {
                    offset: first.offset,
                    align: first.align,
                    fallbacks: fallbacks.clone(),
                    attached: Some(MarkerRef::new(sprites, marker)),
                    ..bruhl::Label::new(point.pos.into(), text, style)
                });
            }
        });
    }

    //the app's point under the cursor, if any: its marker and tag
    fn pick_point<D: EditData>(&self, editor: &Editor<D>, cursor: egui::Pos2, rect: bruhl::Rect) -> Option<(MarkerId, u64)> {
        let options = PickOptions {
            markers: true,
            paths: false,
            edges: false,
            areas: false,
            marker_margin_px: POINT_PICK_MARGIN_PX,
            ..PickOptions::default()
        };
        self.pick(editor, cursor, rect, options, POINTS, |hit, points| match hit.target {
            HitTarget::Marker { id, .. } => Some((id, points.get(id)?.tag)),
            _ => None,
        })
    }

    //where a point's sprite is now
    fn point_pos(&self, marker: MarkerId) -> Option<DVec3> {
        self.scene.with(|scene| Some(scene.markers[POINTS].get(marker)?.pos.into()))
    }

    //put a point's sprite and label at pos, mid-drag or back where it was
    fn place_point(&self, marker: MarkerId, pos: DVec3) {
        self.scene.with(|scene| {
            scene.markers[POINTS].set_pos(marker, pos.into());
            let names = &mut scene.labels[POINT_LABELS];
            let label = names.iter().find(|(_, l)| l.attached.is_some_and(|a| a.id == marker)).map(|(id, _)| id);
            if let Some(label) = label {
                names.set_anchor(label, pos.into());
            }
        });
    }

    //turn the view to put a point (lat, lon radians) in its middle, keeping the zoom
    pub fn center_on(&mut self, lat: f64, lon: f64) {
        let span = self.viewport.angular_span();
        self.viewport.set_anchor(lat, lon, span);
    }

    //what the cursor targets this frame, per tool and gesture phase: what a placement snaps to (Add, a Move drag's destination), or what the cursor picks (Move hover, Remove). None off the globe, and for the Label tool, which picks its face with pick_area
    fn frame_snap<D: EditData>(
        &self,
        editor: &Editor<D>,
        ctrl: bool,
        snap_radius: f64,
        cursor: Option<egui::Pos2>,
        rect: bruhl::Rect,
    ) -> Option<SnapTarget> {
        let picked =
            |options| cursor.and_then(|c| self.pick(editor, c, rect, options, VERTICES, |hit, vertices| editor.snap_from_hit(hit, vertices)));
        match (editor.tool, self.drag) {
            (Tool::Move, DragKind::MoveVertex) => Some(editor.move_destination_snap(self.last_hit?, ctrl, snap_radius)), //dragging a vertex: snap the destination (vertex > edge), excluding the vertex's own geometry; Ctrl disables
            (Tool::Move, _) => picked(hover_pick(false)), //hovering in Move mode: only vertices are draggable, so highlight the vertex under the cursor (if any)
            (Tool::Remove, _) => picked(hover_pick(true)).or(Some(SnapTarget::Empty(self.last_hit?))),
            (Tool::Label | Tool::Place, _) => None,
            (Tool::Add, _) if ctrl => Some(SnapTarget::Empty(self.last_hit?)), //Add suppresses snapping while Ctrl is held
            (Tool::Add, _) => Some(editor.resolve_snap(self.last_hit?, snap_radius)),
        }
    }

    //pick under the cursor through the view, among one of the scene's marker sets, then read the hit with that set. the view picks on the map it last drew, so until it has drawn the editor's current map (a frame after an edit, which asks for that frame) nothing is picked, as the hit's ids would name the old map's
    fn pick<D: EditData, R>(
        &self,
        editor: &Editor<D>,
        cursor: egui::Pos2,
        rect: bruhl::Rect,
        options: PickOptions,
        set: usize,
        read: impl FnOnce(Hit, &Markers) -> Option<R>,
    ) -> Option<R> {
        self.scene.with(|scene| {
            let view = &mut scene.views[VIEW];
            if view.map()?.id() != editor.map().id() {
                return None;
            }
            view.set_viewport(self.viewport);
            let markers = &scene.markers[set];
            let hit = view.pick(screen_pos(cursor), rect, [markers], options)?;
            read(hit, markers)
        })
    }

    //the Label tool's pick: the area under the cursor, if any
    fn pick_area<D: EditData>(&self, editor: &Editor<D>, cursor: egui::Pos2, rect: bruhl::Rect) -> Option<AreaId> {
        let options = PickOptions {
            markers: false,
            paths: false,
            edges: false,
            areas: true,
            ..PickOptions::default()
        };
        self.pick(editor, cursor, rect, options, VERTICES, |hit, _| match hit.target {
            HitTarget::Area(area) => Some(area),
            _ => None,
        })
    }

    //fill ui with the map. style runs every frame after this frame's edits, once the renderer holds the editor's current map, to set what the app draws in the mode; it should write only what changed (the mode's setters diff anyway). a new map comes with transparent areas
    pub fn show<D: EditData>(
        &mut self,
        ui: &mut egui::Ui,
        editor: &mut Editor<D>,
        style: impl FnOnce(&mut Bruhl, &mut MapMode, &Editor<D>),
    ) -> CanvasResponse {
        let mut out = CanvasResponse::default();
        self.viewport.min_span = bruhl::deepest_span(editor.graph.epsilon()); //the map's, which a file can change
        let (response, painter) = ui.allocate_painter(ui.available_size(), egui::Sense::click_and_drag());
        let rect = response.rect;
        painter.rect_filled(rect, 0.0, BACKDROP);
        let cursor = response.hover_pos();
        let brect = bruhl::Rect::new(screen_pos(rect.min), rect.width(), rect.height());
        self.last_hit = cursor
            .and_then(|p| cursor_to_surface(screen_pos(p), brect, &self.viewport))
            .map(DVec3::from);
        //effective snap radius: the larger of the fixed radian tolerance and the pixel radius converted to radians at the cursor
        let snap_radius = cursor
            .and_then(|p| pixel_radius_to_rad(screen_pos(p), brect, &self.viewport, DEFAULT_SNAP_RADIUS_PX))
            .map_or(DEFAULT_SNAP_RADIUS_RAD, |px_rad| px_rad.max(DEFAULT_SNAP_RADIUS_RAD));
        let tool = editor.tool;
        let ctrl = ui.input(|i| i.modifiers.ctrl);
        //decide the gesture once, at drag start. grab from where the press began, not the live cursor: egui only recognizes the drag after the pointer leaves the click threshold (~6px)
        if response.drag_started_by(egui::PointerButton::Primary) {
            let point = (tool == Tool::Place)
                .then(|| self.pick_point(editor, ui.input(|i| i.pointer.press_origin())?, brect))
                .flatten();
            let grab = (tool == Tool::Move)
                .then(|| {
                    let p = ui.input(|i| i.pointer.press_origin())?;
                    match self.pick(editor, p, brect, hover_pick(false), VERTICES, |hit, vertices| {
                        editor.snap_from_hit(hit, vertices)
                    })? {
                        SnapTarget::Vertex(v) => Some(v),
                        _ => None,
                    }
                })
                .flatten();
            if let Some(v) = grab {
                editor.begin_move(v);
                self.drag = DragKind::MoveVertex;
            } else if let Some((marker, tag)) = point {
                let from = self.point_pos(marker).unwrap_or(DVec3::X);
                self.drag = DragKind::MovePoint { marker, tag, from };
            } else {
                self.drag = DragKind::Orbit;
            }
        }
        //Esc cancels an in-progress move; it must not start orbiting for the rest of this drag
        let escape = ui.input(|i| i.key_pressed(egui::Key::Escape));
        if self.drag == DragKind::MoveVertex && escape {
            editor.escape();
            self.drag = DragKind::Canceled;
        }
        //a point follows the cursor while it is on the surface; Esc puts it back
        if let DragKind::MovePoint { marker, from, .. } = self.drag {
            if escape {
                self.place_point(marker, from);
                self.drag = DragKind::Canceled;
            } else if let Some(hit) = self.last_hit {
                self.place_point(marker, hit);
            }
        }
        //left-drag moves the map under the cursor: orbits the globe, pans a cylindrical map, rolls the azimuthal one
        if self.drag == DragKind::Orbit
            && response.dragged_by(egui::PointerButton::Primary)
            && let Some(to) = response.interact_pointer_pos()
        {
            self.viewport.drag(screen_pos(to - response.drag_delta()), screen_pos(to), brect);
        }
        //held arrow keys move the map as a drag from its middle would, the view heading the arrow's way, unless a widget has the keyboard (a text field, or one Tab reached, which arrows move the focus from)
        let arrows = (!ui.ctx().egui_wants_keyboard_input()).then(|| {
            ui.input(|i| {
                let axis = |back, ahead| i.key_down(ahead) as i32 as f32 - i.key_down(back) as i32 as f32;
                let heading = egui::vec2(
                    axis(egui::Key::ArrowLeft, egui::Key::ArrowRight),
                    axis(egui::Key::ArrowUp, egui::Key::ArrowDown),
                );
                heading * ARROW_PAN * rect.height() * i.stable_dt.min(MAX_ARROW_DT)
            })
        });
        if let Some(step) = arrows
            && step != egui::Vec2::ZERO
        {
            let middle = rect.center();
            self.viewport.drag(screen_pos(middle), screen_pos(middle - step), brect);
            ui.ctx().request_repaint(); //the apps repaint on input only, and a held key sends none between its repeats
        }
        //scroll zooms about the view's middle, including mid-drag so the user can zoom while moving a vertex
        if response.hovered() || self.drag != DragKind::None {
            let scroll_y = ui.input(|i| i.smooth_scroll_delta.y) as f64;
            if scroll_y != 0.0 {
                self.viewport.zoom((-scroll_y * ZOOM_SENSITIVITY).exp(), None, brect);
            }
        }
        //resolve what the cursor is snapped to this frame, per tool and gesture phase
        let mut snap = self.frame_snap(editor, ctrl, snap_radius, cursor, brect);
        //a clean left-click drives click-based tools (Move acts on drags, so its on_click is a no-op); re-resolve afterwards so hover/preview reflect any edit
        if response.clicked()
            && let Some(target) = snap
        {
            editor.on_click(target);
            snap = self.frame_snap(editor, ctrl, snap_radius, cursor, brect);
        }
        //Label tool: the area under the cursor; a click selects its face (none on a boundary or off the globe), and a double-click is reported for the app to open the face's label
        if tool == Tool::Label {
            out.hovered_area = cursor.filter(|_| self.last_hit.is_some()).and_then(|p| self.pick_area(editor, p, brect));
            if response.clicked() || response.double_clicked() {
                editor.select_area(out.hovered_area);
                out.selected = true;
            }
            out.double_clicked = response.double_clicked() && editor.selected_face.is_some();
        }
        //Place tool: the point under the cursor; a click picks it, or reports where on the surface it fell
        if tool == Tool::Place {
            let hovered = cursor.and_then(|p| self.pick_point(editor, p, brect));
            out.hovered_point = hovered.map(|(_, tag)| tag);
            if response.clicked() {
                out.clicked_point = out.hovered_point;
                out.clicked_empty = self.last_hit.filter(|_| hovered.is_none());
            }
        }
        //on release, a move drag commits at the destination snap (or cancels if released off the globe)
        if response.drag_stopped_by(egui::PointerButton::Primary) {
            if self.drag == DragKind::MoveVertex {
                match snap {
                    Some(s) => editor.commit_move(s, snap_radius),
                    None => editor.escape(),
                }
            }
            if let DragKind::MovePoint { marker, tag, from } = self.drag {
                match self.last_hit {
                    Some(hit) => out.moved_point = Some((tag, hit)),
                    None => self.place_point(marker, from), //released off the globe
                }
            }
            self.drag = DragKind::None;
        }
        //hover highlight and tool preview from the current snap target
        let (hovered_vertex, hovered_edge) = match snap {
            Some(SnapTarget::Vertex(v)) => (Some(v), None),
            Some(SnapTarget::Edge { id, .. }) => (None, Some(id)),
            _ => (None, None),
        };
        //ghost geometry plus its validity, so refused edits render red. for Add the whole click stands or falls together; for Move each reconnection shows its own verdict, and any refusal refuses the whole release
        let (ghost_vertex, ghost_arcs) = match snap {
            Some(s) if tool == Tool::Add => editor.preview(s).map_or((None, Vec::new()), |p| {
                (
                    p.ghost_vertex.map(|v| (v, p.valid)),
                    p.ghost_arc.map(|(a, b)| (a, b, p.valid)).into_iter().collect(),
                )
            }),
            Some(s) if editor.move_active() => editor
                .move_preview(s)
                .map_or((None, Vec::new()), |p| (p.ghost_vertex.map(|v| (v, p.vertex_valid)), p.ghost_arcs)),
            _ => (None, Vec::new()),
        };
        let arc_overlay = arcs::build_overlay(&editor.graph, hovered_edge, &ghost_arcs);
        let vertex_overlay = vertices::build_overlay(&editor.graph, hovered_vertex, ghost_vertex);
        //push the retained draw state into the scene, then queue the view's callback with this frame's ephemeral overlays
        let tinted = &mut self.tinted;
        let new_map = self.scene.with(|scene| {
            let new_map = sync_map(scene, editor);
            let map = scene.modes[MODE].map().id();
            let Scene { core, modes, views, .. } = scene;
            let mode = &mut modes[MODE];
            //the selection's tint: clear the previous one (unless a new map cleared it), then tint the current one. both writes are no-ops when nothing changed
            let want = editor.tinted_area().filter(|_| self.tint_selection);
            if let Some((in_map, old)) = *tinted
                && in_map == map
                && want.is_none_or(|(area, _)| area != old)
            {
                mode.set_area_color(old, Color::TRANSPARENT);
            }
            if let Some((area, color)) = want {
                mode.set_area_color(area, color);
            }
            *tinted = want.map(|(area, _)| (map, area));
            views[VIEW].set_viewport(self.viewport);
            mode.set_graticule(self.show_graticule.then_some(GRATICULE_STYLE));
            style(core, mode, editor);
            new_map
        });
        if new_map {
            ui.ctx().request_repaint(); //the view draws the new map this frame, so the next one picks on it
        }
        //the vertex sprites draw only with a tool that edits the geometry, so they don't clutter the map otherwise. a set left out drops its layer in the view, and comes back whole: a cost on a tool switch, not per frame
        let markers = if editor.tool.edits_geometry() {
            vec![VERTICES, POINTS]
        } else {
            vec![POINTS]
        };
        let frame = ViewFrame {
            markers,
            labels: vec![POINT_LABELS],
            arcs: arc_overlay,
            points: vertex_overlay,
            ..ViewFrame::new(VIEW, MODE)
        };
        self.scene.paint(&painter, rect, frame);
        out
    }
}

//the cursor's place for a status bar: "Cursor: lat°, lon°" or off the globe
pub fn cursor_readout(hit: Option<DVec3>) -> String {
    match hit {
        Some(hit) => {
            let (lat, lon) = unit_to_lat_lon(hit);
            format!("Cursor: {:>7.3}°, {:>8.3}°", lat.to_degrees(), lon.to_degrees())
        }
        None => "Cursor: off globe".to_owned(),
    }
}

//the tools every app has, in toolbar order, with the key that switches to each. the Label tool picks faces; an app names it for what its faces carry
pub const TOOLS: [(Tool, egui::Key); 4] = [
    (Tool::Add, egui::Key::A),
    (Tool::Remove, egui::Key::R),
    (Tool::Move, egui::Key::M),
    (Tool::Label, egui::Key::L),
];

//the Place tool, for an app that draws points (set_points)
pub const PLACE_TOOL: (Tool, egui::Key) = (Tool::Place, egui::Key::P);

//one selectable button per tool of the app's (TOOLS, then maybe PLACE_TOOL), the active one highlighted, then the active tool's options. label_tool names the Label tool
pub fn tool_buttons<D: EditData>(ui: &mut egui::Ui, editor: &mut Editor<D>, tools: &[(Tool, egui::Key)], label_tool: &str) {
    for &(tool, key) in tools {
        let name = if tool == Tool::Label { label_tool } else { tool.name() };
        if ui.selectable_label(editor.tool == tool, format!("{name} ({})", key.name())).clicked() {
            editor.set_tool(tool);
        }
    }
    //remove-tool option: if selected, don't bridge a degree-2 vertex
    if editor.tool == Tool::Remove {
        ui.separator();
        ui.checkbox(&mut editor.always_cascade, "Always cascade");
    }
}

//undo and redo buttons, each disabled when there is nothing to take back or bring back
pub fn undo_buttons<D: EditData>(ui: &mut egui::Ui, editor: &mut Editor<D>) {
    if ui
        .add_enabled(editor.can_undo(), egui::Button::new("Undo"))
        .on_hover_text("Ctrl+Z")
        .clicked()
    {
        editor.undo();
    }
    if ui
        .add_enabled(editor.can_redo(), egui::Button::new("Redo"))
        .on_hover_text("Ctrl+Shift+Z or Ctrl+Y")
        .clicked()
    {
        editor.redo();
    }
}

//single-key switches to the app's tools, Esc to end an Add chain or cancel a Move drag, and Ctrl+Z / Ctrl+Shift+Z / Ctrl+Y to undo and redo. none fire while a text field has the keyboard, so it keeps its own undo
pub fn handle_shortcuts<D: EditData>(ctx: &egui::Context, editor: &mut Editor<D>, tools: &[(Tool, egui::Key)]) {
    if ctx.egui_wants_keyboard_input() {
        return;
    }
    use egui::{Key, KeyboardShortcut, Modifiers};
    let pressed = |m, k| ctx.input_mut(|i| i.consume_shortcut(&KeyboardShortcut::new(m, k)));
    //redo first: Ctrl+Z would also consume Ctrl+Shift+Z
    if pressed(Modifiers::COMMAND | Modifiers::SHIFT, Key::Z) || pressed(Modifiers::COMMAND, Key::Y) {
        editor.redo();
    } else if pressed(Modifiers::COMMAND, Key::Z) {
        editor.undo();
    }
    ctx.input(|i| {
        if i.modifiers.any() {
            return; //a plain key only, so Ctrl+S and the like don't switch tools
        }
        for &(tool, key) in tools {
            if i.key_pressed(key) {
                editor.set_tool(tool);
            }
        }
        if i.key_pressed(Key::Escape) {
            editor.escape();
        }
    });
}

//the view's projection and its settings
pub fn projection_panel(ui: &mut egui::Ui, viewport: &mut Viewport) {
    ui.heading("Projection");
    ui.separator();
    let name = |view: View| match view {
        View::Globe => "3D globe",
        View::Flat(Projection::Equirectangular) => "Equirectangular",
        View::Flat(Projection::Mercator) => "Mercator",
        View::Flat(Projection::AzimuthalEquidistant) => "Azimuthal equidistant",
    };
    let mut new_view = viewport.view;
    egui::ComboBox::from_id_salt("view_projection")
        .selected_text(name(viewport.view))
        .show_ui(ui, |ui| {
            for view in [
                View::Globe,
                View::Flat(Projection::Equirectangular),
                View::Flat(Projection::Mercator),
                View::Flat(Projection::AzimuthalEquidistant),
            ] {
                ui.selectable_value(&mut new_view, view, name(view));
            }
        });
    if new_view != viewport.view {
        //carries the screen center and zoom across, and re-points the flat camera at the new projection. range-fixing happens via Camera2D::clamp at the top of the next viewport frame
        viewport.set_view(new_view);
    }
    match viewport.view {
        View::Globe => {
            let mut fov_deg = viewport.globe.fov_y_rad.to_degrees();
            if ui.add(egui::Slider::new(&mut fov_deg, 10.0..=120.0).text("Field of view °")).changed() {
                //re-anchor so only the perspective changes
                let (lat, lon) = viewport.center_lat_lon();
                let span = viewport.angular_span();
                viewport.globe.fov_y_rad = fov_deg.to_radians();
                viewport.set_anchor(lat, lon, span);
            }
        }
        View::Flat(Projection::Mercator) => {
            //latitude of the map's top/bottom edge, capped below 90° where tan(lat) blows up
            let mut max_lat_deg = viewport.flat.params.mercator_max_lat.to_degrees();
            if ui.add(egui::Slider::new(&mut max_lat_deg, 50.0..=89.5).text("Max latitude °")).changed() {
                viewport.flat.params.mercator_max_lat = max_lat_deg.to_radians();
            }
        }
        View::Flat(Projection::Equirectangular) => {
            //standard parallel φ1: the latitude shown true to scale; stretches the map vertically by 1/cos(φ1). capped below 90° where cos -> 0
            let mut std_parallel_deg = viewport.flat.params.equirect_std_parallel.to_degrees();
            if ui
                .add(egui::Slider::new(&mut std_parallel_deg, 0.0..=75.0).text("Standard parallel °"))
                .changed()
            {
                viewport.flat.params.equirect_std_parallel = std_parallel_deg.to_radians();
            }
        }
        View::Flat(Projection::AzimuthalEquidistant) => {
            //the center and bearing are read back from the map's rotation, which dragging turns, and written back whole when any one changes. at a pole the longitude names no other center
            let params = &mut viewport.flat.params;
            let (lat, lon, bearing) = params.azimuthal_frame();
            let (mut lat_deg, mut lon_deg, mut bearing_deg) = (lat.to_degrees(), lon.to_degrees(), bearing.to_degrees());
            let changed = ui.add(egui::Slider::new(&mut lat_deg, -90.0..=90.0).text("Center latitude °")).changed()
                | ui.add(egui::Slider::new(&mut lon_deg, -180.0..=180.0).text("Center longitude °"))
                    .changed()
                | ui.add(egui::Slider::new(&mut bearing_deg, -180.0..=180.0).text("Rotation °")).changed();
            if changed {
                params.set_azimuthal_frame(lat_deg.to_radians(), lon_deg.to_radians(), bearing_deg.to_radians());
            }
            let mut max_dist_deg = params.azimuthal_max_dist.to_degrees();
            if ui
                .add(egui::Slider::new(&mut max_dist_deg, 10.0..=180.0).text("Max distance °"))
                .changed()
            {
                params.azimuthal_max_dist = max_dist_deg.to_radians();
            }
        }
    }
}

//a background image's placement: its projection, its band of latitude and its longitude offset, edited in degrees. returns whether it changed. a field is written only when its own slider moves, so the round trip through degrees changes nothing by itself
pub fn placement_panel(ui: &mut egui::Ui, placement: &mut ImagePlacement) -> bool {
    let name = |projection| match projection {
        ImageProjection::Equirectangular => "Equirectangular",
        ImageProjection::Mercator => "Mercator",
    };
    let mut projection = placement.projection;
    egui::ComboBox::from_label("Image projection")
        .selected_text(name(projection))
        .show_ui(ui, |ui| {
            for each in [ImageProjection::Equirectangular, ImageProjection::Mercator] {
                ui.selectable_value(&mut projection, each, name(each));
            }
        });
    let mut changed = projection != placement.projection;
    placement.projection = projection;
    //Mercator never reaches the poles: its band stops where a Mercator view does
    let limit = match projection {
        ImageProjection::Equirectangular => std::f64::consts::FRAC_PI_2,
        ImageProjection::Mercator => ProjectionParams::default().mercator_max_lat,
    };
    let min_band = MIN_BAND_DEG.to_radians();
    let top = placement.top_lat.clamp(-limit + min_band, limit);
    let bottom = placement.bottom_lat.clamp(-limit, top - min_band);
    if (top, bottom) != (placement.top_lat, placement.bottom_lat) {
        (placement.top_lat, placement.bottom_lat) = (top, bottom);
        changed = true;
    }
    let mut slider = |ui: &mut egui::Ui, radians: &mut f64, range: RangeInclusive<f64>, text: &str| {
        let mut degrees = radians.to_degrees();
        let (lo, hi) = (range.start().to_degrees(), range.end().to_degrees());
        if ui.add(egui::Slider::new(&mut degrees, lo..=hi).text(text)).changed() {
            *radians = degrees.to_radians().clamp(*range.start(), *range.end());
            changed = true;
        }
    };
    let bottom = placement.bottom_lat;
    slider(ui, &mut placement.top_lat, bottom + min_band..=limit, "Top latitude °");
    let top = placement.top_lat;
    slider(ui, &mut placement.bottom_lat, -limit..=top - min_band, "Bottom latitude °");
    slider(
        ui,
        &mut placement.lon_offset,
        -std::f64::consts::PI..=std::f64::consts::PI,
        "Longitude offset °",
    );
    changed
}

//egui's positions are bruhl's logical pixels too
fn screen_pos(p: egui::Pos2) -> bruhl::ScreenPos {
    bruhl::ScreenPos::new(p.x, p.y)
}
