use crate::{
    AreaId, BorderClass, Color, EdgeId, Map, MapFile,
    labels::AreaLabel,
    style::{AreaPattern, DEFAULT_PATTERN_PERIOD_PX, EDGE_STYLE, HIDDEN, LineStyle},
    tracked::Tracked,
};
use std::{
    collections::BTreeMap,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
};

const DEFAULT_BACKGROUND: Color = Color::rgb(0.22, 0.38, 0.62); //the default surface color of the unlit globe/map

static NEXT_MODE_ID: AtomicU64 = AtomicU64::new(0); //hands each MapMode a process-unique id

//one styling of one map: the map, and what of it to draw in what styles, independent of any camera or projection. game state lands in dense arrays indexed by the map's ids (area colors, patterns, groups and labels, per-edge styles), written one element at a time. a view draws the map its mode holds, so views of different modes can draw different maps in the same frame. every MapView drawing a mode uploads only what changed since it last looked
//the fields are public only for a renderer (bruhl_wgpu) to read, outside the semver promise
pub struct MapMode {
    #[doc(hidden)]
    pub id: u64, //process-unique; a MapView re-syncs everything when a different mode is bound
    map: Arc<Map>,
    #[doc(hidden)]
    pub background: Option<String>, //which background pool id to draw, or None for no image
    #[doc(hidden)]
    pub background_color: Color, //the unlit globe/flat-map surface
    #[doc(hidden)]
    pub graticule: Option<LineStyle>, //None hides the graticule
    #[doc(hidden)]
    pub border_styles: [Option<LineStyle>; 3], //per BorderClass, indexed by its discriminant; None hides the class
    #[doc(hidden)]
    pub area_colors: Tracked<Color>, //per AreaId; transparent by default, so nothing is filled until the embedder colors an area
    #[doc(hidden)]
    pub area_patterns: Tracked<Option<AreaPattern>>, //per AreaId; none by default
    #[doc(hidden)]
    pub pattern_period_px: f32, //the patterns' period on screen, logical pixels
    #[doc(hidden)]
    pub area_groups: Tracked<u32>, //per AreaId; all in group 0 by default, so every border between two areas is WithinGroup
    #[doc(hidden)]
    pub edge_styles: Tracked<Option<LineStyle>>, //per EdgeId; None takes the style of the edge's class
    area_labels: Tracked<Option<AreaLabel>>,                  //per AreaId; none by default
    group_labels: BTreeMap<u32, (AreaLabel, u64)>,            //per labeled group, its label and the stamp of its latest change
    group_labels_stamp: u64,                                  //the latest stamp handed to a group or bloc label, set or cleared
    bloc_labels: BTreeMap<u32, (Arc<[u32]>, AreaLabel, u64)>, //per labeled bloc, its groups (sorted, deduplicated), its label and the stamp of its latest change
}

//every per-element setter below is a no-op when the value is unchanged, so an embedder can re-push unchanged state every tick; an id past the map's end is kept for a later map that has it (set_map)
impl MapMode {
    //a mode drawing map, with nothing filled, every border in bruhl's default edge style and no labels
    pub fn new(map: Arc<Map>) -> Self {
        Self {
            id: NEXT_MODE_ID.fetch_add(1, Ordering::Relaxed),
            map,
            background: None,
            background_color: DEFAULT_BACKGROUND,
            graticule: None,
            border_styles: [Some(EDGE_STYLE); 3],
            area_colors: Tracked::new(Color::TRANSPARENT),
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

    //the map this mode styles, which every view drawing the mode draws and picks on
    pub fn map(&self) -> &Arc<Map> {
        &self.map
    }

    //draw another map under the same styling, as an editor does after each edit. the per-element state stays put by index, so it now styles whichever of the new map's ids those are: rewrite it where the ids moved. every view drawing the mode syncs to the new map whole, and the renderer bakes its fill grid once
    pub fn set_map(&mut self, map: Arc<Map>) {
        self.map = map;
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
    pub fn set_background_color(&mut self, color: Color) {
        self.background_color = color;
    }

    //an area's fill; a transparent one (the default) is not drawn. a view uploads 16 bytes per changed area
    pub fn set_area_color(&mut self, id: AreaId, color: Color) {
        self.area_colors.set(id.index(), color);
    }

    //every area's fill, indexed by AreaId; areas past the end of colors turn transparent
    pub fn set_area_colors(&mut self, colors: &[Color]) {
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

    #[doc(hidden)]
    pub fn area_label(&self, a: usize) -> Option<&AreaLabel> {
        self.area_labels.get_ref(a).as_ref()
    }

    #[doc(hidden)]
    pub fn area_label_changes(&self, seen: u64, len: usize) -> Vec<std::ops::Range<usize>> {
        self.area_labels.changed_since(seen, len)
    }

    #[doc(hidden)]
    pub fn group_label(&self, group: u32) -> Option<&AreaLabel> {
        self.group_labels.get(&group).map(|(l, _)| l)
    }

    //every group label with the stamp of its latest change
    #[doc(hidden)]
    pub fn group_labels(&self) -> impl Iterator<Item = (u32, &AreaLabel, u64)> {
        self.group_labels.iter().map(|(&g, (l, stamp))| (g, l, *stamp))
    }

    #[doc(hidden)]
    pub fn bloc_label(&self, bloc: u32) -> Option<(&[u32], &AreaLabel)> {
        self.bloc_labels.get(&bloc).map(|(g, l, _)| (&g[..], l))
    }

    //every bloc label with its groups and the stamp of its latest change
    #[doc(hidden)]
    pub fn bloc_labels(&self) -> impl Iterator<Item = (u32, &[u32], u64)> {
        self.bloc_labels.iter().map(|(&b, (g, _, stamp))| (b, &g[..], *stamp))
    }

    #[doc(hidden)]
    pub fn area_labels_stamp(&self) -> u64 {
        self.area_labels.stamp()
    }

    #[doc(hidden)]
    pub fn group_labels_stamp(&self) -> u64 {
        self.group_labels_stamp
    }

    #[doc(hidden)]
    pub fn edge_style(&self, e: usize, class: BorderClass) -> LineStyle {
        self.edge_styles.get(e).or(self.border_styles[class as usize]).unwrap_or(HIDDEN)
    }

    //whether an edge of the map draws under this mode, as a view resolves it for its pick
    #[cfg(test)]
    pub(crate) fn edge_shown(&self, e: EdgeId) -> bool {
        let class = self.map.edge_sides(e).class(|a| self.area_groups.get(a.index()));
        self.edge_style(e.index(), class).shows()
    }
}
