use crate::render::{
    LineStyle,
    buffer::{GrowableBuffer, join_runs},
    flat::{ProjectionParams, View},
    icons::IconAtlas,
    lines::{LineInstance, push_arc},
    markers::{MarkerId, Markers, PathId},
    sprites::{HIDDEN, SpriteInstance, SpriteRun, sprite_runs},
};
use crate::sphere::primitives::polyline_arcs;
use slotmap::SecondaryMap;
use std::{collections::HashSet, ops::Range};

const RUN_GAP: usize = 8; //two runs of changed sprites at most this many apart upload as one write, re-sending the unchanged ones between

//what a sync asks the GPU buffer for
#[derive(Debug, PartialEq)]
pub(crate) enum Upload {
    Nothing,
    Whole,
    Runs(Vec<Range<usize>>), //instance ranges to rewrite in place
}

//a set's sprites in draw order (z, then order of addition), with each marker's slot in it and whether the view's placement hides it (the HIDDEN flag, kept across rewrites): the CPU side of one view's sprite buffer for one set
#[derive(Default)]
pub(crate) struct SpriteOrder {
    pub(crate) instances: Vec<SpriteInstance>,
    pub(crate) runs: Vec<SpriteRun>, //the instances' runs of flat sprites and decals of each z, found again whenever an instance changes
    zs: Vec<i32>,                    //each instance's z
    pub(crate) slot: SecondaryMap<MarkerId, u32>,
    atlas_layout: Option<u64>,  //the icon atlas layout the instances' icon rects were taken from
    hidden_changed: Vec<usize>, //instances the placement hid or showed since the last upload
}

impl SpriteOrder {
    //catch up on the set from the stamp seen (None for a set never synced): a changed layout, of the set or of the icon atlas, rebuilds the order whole, otherwise only the markers stamped since (moved, turned, restyled) are rewritten
    pub(crate) fn sync(&mut self, markers: &Markers, seen: Option<u64>, atlas: &IconAtlas) -> Upload {
        let upload = self.sync_instances(markers, seen, atlas);
        if upload != Upload::Nothing {
            self.runs = sprite_runs(&self.instances, &self.zs);
        }
        upload
    }

    fn sync_instances(&mut self, markers: &Markers, seen: Option<u64>, atlas: &IconAtlas) -> Upload {
        let current = self.atlas_layout == Some(atlas.layout());
        let Some(seen) = seen.filter(|&s| current && markers.marker_layout() <= s) else {
            self.atlas_layout = Some(atlas.layout());
            let hidden: HashSet<MarkerId> = self.slot.iter().filter(|&(_, &i)| self.is_hidden(i as usize)).map(|(id, _)| id).collect();
            let mut order: Vec<_> = markers.marker_slots().map(|(id, m, key, _)| (key, id, m)).collect();
            order.sort_unstable_by_key(|&(key, ..)| key);
            self.slot.clear();
            self.instances.clear();
            self.zs.clear();
            self.hidden_changed.clear();
            for (i, ((z, _), id, m)) in order.into_iter().enumerate() {
                self.slot.insert(id, i as u32);
                let mut inst = SpriteInstance::new(m, atlas);
                if hidden.contains(&id) {
                    inst.flags |= HIDDEN;
                }
                self.instances.push(inst);
                self.zs.push(z);
            }
            return Upload::Whole;
        };
        if markers.stamp() <= seen {
            return Upload::Nothing;
        }
        let mut changed: Vec<usize> = markers
            .marker_slots()
            .filter(|&(.., stamp)| stamp > seen)
            .map(|(id, m, ..)| {
                let i = self.slot[id] as usize;
                let hidden = self.instances[i].flags & HIDDEN;
                self.instances[i] = SpriteInstance::new(m, atlas);
                self.instances[i].flags |= hidden;
                i
            })
            .collect();
        if changed.len() * 2 > self.instances.len() {
            return Upload::Whole;
        }
        changed.sort_unstable();
        Upload::Runs(join_runs(changed.iter().map(|&i| i..i + 1), RUN_GAP))
    }

    pub(crate) fn is_hidden(&self, i: usize) -> bool {
        self.instances[i].flags & HIDDEN != 0
    }

    //the placement's verdict on the sprite at i, uploaded by MarkerLayer::flush_hidden
    pub(crate) fn set_hidden(&mut self, i: usize, hidden: bool) {
        if self.is_hidden(i) != hidden {
            self.instances[i].flags ^= HIDDEN;
            self.hidden_changed.push(i);
        }
    }

    //whether the placement hides this marker in the view
    pub(crate) fn hidden(&self, id: MarkerId) -> bool {
        self.slot.get(id).is_some_and(|&i| self.is_hidden(i as usize))
    }
}

//one view's own style and z for some of a set's paths, over the set's own (MapView::set_path_override), with what changed since the view's layer for the set last synced
#[derive(Default)]
pub(crate) struct PathOverrides {
    paths: SecondaryMap<PathId, PathOverride>,
    restyled: Vec<PathId>, //paths whose drawn style changed
    reordered: bool,       //some path's drawn z changed
}

#[derive(Clone, Copy, Default, PartialEq)]
struct PathOverride {
    style: Option<LineStyle>,
    z: Option<i32>,
}

impl PathOverrides {
    //None keeps the set's own; both None drop the path's override
    pub(crate) fn set(&mut self, id: PathId, style: Option<LineStyle>, z: Option<i32>) {
        let new = PathOverride { style, z };
        let old = self.paths.get(id).copied().unwrap_or_default();
        if new == old {
            return;
        }
        if new.style != old.style {
            self.restyled.push(id);
        }
        self.reordered |= new.z != old.z;
        if new == PathOverride::default() {
            self.paths.remove(id);
        } else {
            self.paths.insert(id, new);
        }
    }

    pub(crate) fn clear(&mut self) {
        for (id, o) in self.paths.drain() {
            if o.style.is_some() {
                self.restyled.push(id);
            }
            self.reordered |= o.z.is_some();
        }
    }

    //drop the overrides of paths no longer in the set
    pub(crate) fn prune(&mut self, markers: &Markers) {
        self.paths.retain(|id, _| markers.path_points(id).is_some());
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.paths.is_empty()
    }

    //a path's style as the view draws it
    pub(crate) fn style(&self, id: PathId) -> Option<LineStyle> {
        self.paths.get(id)?.style
    }

    fn z(&self, id: PathId) -> Option<i32> {
        self.paths.get(id)?.z
    }

    //forget what changed, once the view's layer took it in
    fn synced(&mut self) {
        self.restyled.clear();
        self.reordered = false;
    }
}

//a set's paths tessellated for one view, concatenated by z, with each path's instance range and each z's, plus each path's own tessellation, so a reshape re-densifies only the paths whose points changed
#[derive(Default)]
pub(crate) struct PathLines {
    pub(crate) lines: Vec<LineInstance>,
    pub(crate) z_runs: Vec<(i32, Range<u32>)>,
    ranges: SecondaryMap<PathId, Range<u32>>,
    shapes: SecondaryMap<PathId, Vec<LineInstance>>, //per path, its instances as last tessellated; their style is rewritten when they are concatenated
    built_for: Option<(View, ProjectionParams)>,
}

impl PathLines {
    //catch up on the set's paths from the stamp seen, drawing each in the view's override of its style and z where it has one: a changed path layout or z override re-tessellates the paths reshaped since (all of them under a new view or params) and re-concatenates; otherwise only the paths restyled since, in the set or by an override, are rewritten
    pub(crate) fn sync(&mut self, markers: &Markers, seen: Option<u64>, view: View, params: ProjectionParams, overrides: &PathOverrides) -> Upload {
        let key = Some((view, params));
        let kept = seen.filter(|_| self.built_for == key); //the stamp the cached tessellations are current to
        let style = |id, own: &LineStyle| overrides.style(id).unwrap_or(*own);
        let Some(seen) = kept.filter(|&s| markers.path_layout() <= s && !overrides.reordered) else {
            let mut shapes = SecondaryMap::new();
            self.lines.clear();
            self.ranges.clear();
            self.z_runs.clear();
            let zs: SecondaryMap<PathId, i32> = markers.path_zs().map(|(id, z)| (id, overrides.z(id).unwrap_or(z))).collect();
            let mut paths: Vec<_> = markers.path_slots().collect();
            paths.sort_by_key(|p| zs[p.0]);
            for (id, points, own, _, shape) in paths {
                let lines = match self.shapes.remove(id) {
                    Some(lines) if kept.is_some_and(|s| shape <= s) => lines,
                    _ => {
                        let mut lines = Vec::new();
                        let mut s = 0.0;
                        for [a, b] in polyline_arcs(points) {
                            s = push_arc(&mut lines, a, b, s, own, view, params);
                        }
                        lines
                    }
                };
                let start = self.lines.len() as u32;
                let drawn = style(id, own);
                self.lines.extend(lines.iter().map(|&line| {
                    let mut line = line;
                    line.set_style(&drawn);
                    line
                }));
                let end = self.lines.len() as u32;
                self.ranges.insert(id, start..end);
                match self.z_runs.last_mut() {
                    Some((z, run)) if *z == zs[id] => run.end = end,
                    _ => self.z_runs.push((zs[id], start..end)),
                }
                shapes.insert(id, lines);
            }
            self.shapes = shapes;
            self.built_for = key;
            return Upload::Whole;
        };
        if markers.stamp() <= seen && overrides.restyled.is_empty() {
            return Upload::Nothing;
        }
        let restyled = markers.path_slots().filter(|&(.., stamp, _)| stamp > seen).map(|(id, ..)| id);
        let mut out = Vec::new();
        for id in restyled.chain(overrides.restyled.iter().copied()) {
            let (Some(range), Some(own)) = (self.ranges.get(id), markers.path_style(id)) else {
                continue; //an override of a path removed since
            };
            let range = range.start as usize..range.end as usize;
            let drawn = style(id, &own);
            for line in &mut self.lines[range.clone()] {
                line.set_style(&drawn);
            }
            out.push(range);
        }
        if out.is_empty() { Upload::Nothing } else { Upload::Runs(out) }
    }
}

//one view's GPU realization of one Markers set: its sprites and its paths, each a buffer patched in place from what changed
pub(crate) struct MarkerLayer {
    pub(crate) id: u64, //the Markers set's id
    seen: Option<u64>,  //the set's stamp at the last sync
    sprites: SpriteOrder,
    paths: PathLines,
    pub(crate) sprite_buffer: GrowableBuffer,
    pub(crate) path_buffer: GrowableBuffer,
}

impl MarkerLayer {
    pub(crate) fn new(device: &wgpu::Device, id: u64) -> Self {
        let usage = wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST;
        Self {
            id,
            seen: None,
            sprites: SpriteOrder::default(),
            paths: PathLines::default(),
            sprite_buffer: GrowableBuffer::new(device, usage, 1.0, "markers.sprites"),
            path_buffer: GrowableBuffer::new(device, usage, 1.0, "markers.paths"),
        }
    }

    //catch up on the set, its paths drawn under the view's overrides of them, which are then marked taken in
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn sync(
        &mut self,
        markers: &Markers,
        atlas: &IconAtlas,
        view: View,
        params: ProjectionParams,
        overrides: &mut PathOverrides,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) {
        debug_assert_eq!(markers.id(), self.id);
        match self.sprites.sync(markers, self.seen, atlas) {
            Upload::Nothing => {}
            Upload::Whole => {
                self.sprite_buffer.upload(device, queue, &self.sprites.instances);
            }
            Upload::Runs(runs) => {
                for run in runs {
                    self.sprite_buffer.write(queue, run.start, &self.sprites.instances[run]);
                }
            }
        }
        match self.paths.sync(markers, self.seen, view, params, overrides) {
            Upload::Nothing => {}
            Upload::Whole => {
                self.path_buffer.upload(device, queue, &self.paths.lines);
            }
            Upload::Runs(runs) => {
                for run in runs {
                    self.path_buffer.write(queue, run.start, &self.paths.lines[run]);
                }
            }
        }
        overrides.synced();
        self.seen = Some(markers.stamp());
    }

    //upload the sprites the placement hid or showed since the last upload
    pub(crate) fn flush_hidden(&mut self, queue: &wgpu::Queue) {
        let mut changed = std::mem::take(&mut self.sprites.hidden_changed);
        changed.sort_unstable();
        changed.dedup();
        for run in join_runs(changed.iter().map(|&i| i..i + 1), RUN_GAP) {
            self.sprite_buffer.write(queue, run.start, &self.sprites.instances[run]);
        }
    }

    pub(crate) fn sprites(&self) -> &SpriteOrder {
        &self.sprites
    }

    pub(crate) fn sprites_mut(&mut self) -> &mut SpriteOrder {
        &mut self.sprites
    }

    pub(crate) fn sprite_runs(&self) -> &[SpriteRun] {
        &self.sprites.runs
    }

    //the paths' runs of each z, ascending
    pub(crate) fn path_runs(&self) -> &[(i32, Range<u32>)] {
        &self.paths.z_runs
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Color;
    use crate::{
        LineStyle, MARKER_Z,
        render::markers::{Marker, MarkerStyle},
        sphere::primitives::lat_lon_to_unit,
    };
    use crate::{Point, sphere::primitives::to_point};
    use glam::DVec3;

    fn marker(lon: f64, z: i32) -> Marker {
        Marker {
            z,
            ..Marker::new(to_point(lat_lon_to_unit(0.0, lon)), MarkerStyle::disk(Color::WHITE, 4.0))
        }
    }

    impl SpriteOrder {
        //sync against an atlas without icons
        fn sync_bare(&mut self, markers: &Markers, seen: Option<u64>) -> Upload {
            self.sync(markers, seen, &IconAtlas::new(1024))
        }
    }

    //the instance a marker draws as
    fn instance_of(order: &SpriteOrder, markers: &Markers, id: MarkerId) -> SpriteInstance {
        let m = markers.get(id).unwrap();
        let inst = order.instances[order.slot[id] as usize];
        assert_eq!(inst, SpriteInstance::new(m, &IconAtlas::new(1024)));
        inst
    }

    #[test]
    fn the_draw_order_is_z_then_the_order_of_addition() {
        let mut set = Markers::new();
        let ids = [
            set.add(marker(0.0, 1)),
            set.add(marker(0.1, 0)),
            set.add(marker(0.2, 1)),
            set.add(marker(0.3, -2)),
        ];
        let mut order = SpriteOrder::default();
        assert_eq!(order.sync_bare(&set, None), Upload::Whole);
        let slots: Vec<u32> = ids.iter().map(|&id| order.slot[id]).collect();
        assert_eq!(slots, vec![2, 1, 3, 0]);
        set.set_z(ids[3], 5);
        assert_eq!(order.sync_bare(&set, Some(set.stamp() - 1)), Upload::Whole, "a z change reorders");
        assert_eq!(order.slot[ids[3]], 3);
    }

    //a view catching up on a few moves rewrites just those instances, in merged runs, and nothing when nothing changed
    #[test]
    fn moves_rewrite_only_the_moved_instances() {
        let mut set = Markers::new();
        let ids: Vec<_> = (0..100).map(|i| set.add(marker(i as f64 * 0.01, 0))).collect();
        let mut order = SpriteOrder::default();
        order.sync_bare(&set, None);
        let seen = set.stamp();
        assert_eq!(order.sync_bare(&set, Some(seen)), Upload::Nothing);
        for &i in &[3, 5, 60] {
            set.set_pos(ids[i], to_point(lat_lon_to_unit(0.1, i as f64 * 0.01)));
        }
        assert_eq!(order.sync_bare(&set, Some(seen)), Upload::Runs(vec![3..6, 60..61]));
        for &i in &[3, 5, 60] {
            instance_of(&order, &set, ids[i]);
        }
        let seen = set.stamp();
        for &id in &ids[..60] {
            set.set_pos(id, to_point(lat_lon_to_unit(0.2, 0.0)));
        }
        assert_eq!(order.sync_bare(&set, Some(seen)), Upload::Whole, "most of the set moved: one upload");
        instance_of(&order, &set, ids[10]);
    }

    //an icon repack or removal moves icon rects, so the next sync rebuilds the sprites whole even when the set itself is unchanged
    #[test]
    fn an_atlas_layout_change_rebuilds_the_sprites() {
        let mut atlas = IconAtlas::new(1024);
        let icon = atlas
            .add(
                crate::render::DecodedImage {
                    width: 4,
                    height: 4,
                    rgba: vec![255; 64],
                },
                None,
            )
            .unwrap();
        let mut set = Markers::new();
        let id = set.add(Marker::new(to_point(DVec3::X), MarkerStyle::icon(icon, Color::WHITE, 8.0)));
        let mut order = SpriteOrder::default();
        assert_eq!(order.sync(&set, None, &atlas), Upload::Whole);
        assert_ne!(order.instances[0].icon, [0; 4]);
        let seen = set.stamp();
        assert_eq!(order.sync(&set, Some(seen), &atlas), Upload::Nothing);
        atlas.remove(icon);
        assert_eq!(order.sync(&set, Some(seen), &atlas), Upload::Whole);
        assert_eq!(order.instances[order.slot[id] as usize].icon, [0; 4], "a removed icon draws a disk");
        assert_eq!(order.sync(&set, Some(seen), &atlas), Upload::Nothing);
    }

    #[test]
    fn a_removal_rebuilds_the_order_without_the_marker() {
        let mut set = Markers::new();
        let a = set.add(marker(0.0, 0));
        let b = set.add(marker(0.1, 0));
        let mut order = SpriteOrder::default();
        order.sync_bare(&set, None);
        let seen = set.stamp();
        set.remove(a);
        assert_eq!(order.sync_bare(&set, Some(seen)), Upload::Whole);
        assert_eq!(order.instances.len(), 1);
        assert_eq!(order.slot[b], 0);
        assert!(order.slot.get(a).is_none());
    }

    //a path's dash phase runs on across its points, a repeated point or a jump to the opposite one skipped; a restyle rewrites only its own range, and a new view re-tessellates
    #[test]
    fn paths_tessellate_continuously_and_restyle_in_place() {
        let mut set = Markers::new();
        let style = LineStyle::solid(Color::WHITE, 2.0);
        let route = set.add_path(
            vec![
                Point::from_lat_lon(0.0, 0.0),
                Point::from_lat_lon(0.0, 0.2),
                Point::from_lat_lon(0.0, 0.2),
                Point::from_lat_lon(0.2, 0.2),
            ],
            style,
        );
        let other = set.add_path(vec![Point::from_lat_lon(-0.3, 0.0), Point::from_lat_lon(-0.3, 0.2)], style);
        let empty = set.add_path(vec![Point::from_lat_lon(0.5, 0.5)], style);
        let p = Point::from_lat_lon(0.0, 0.0);
        let degenerate = set.add_path(vec![p, p, Point::from_lat_lon(0.0, std::f64::consts::PI)], style);
        let mut paths = PathLines::default();
        let params = ProjectionParams::default();
        assert_eq!(paths.sync(&set, None, View::Globe, params, &PathOverrides::default()), Upload::Whole);
        let r = paths.ranges[route].clone();
        let lines = &paths.lines[r.start as usize..r.end as usize];
        for w in lines.windows(2) {
            assert_eq!(w[0].s1, w[1].s0, "the arc length runs on across the corner");
        }
        assert!((lines.last().unwrap().s1 - 0.4).abs() < 1e-3);
        assert!(paths.ranges[empty].is_empty(), "a single point draws nothing");
        assert!(paths.ranges[degenerate].is_empty(), "nor a repeated point or a jump to the opposite one");
        let seen = set.stamp();
        set.set_path_style(other, LineStyle::solid(Color::rgba(0.5, 0.5, 0.5, 0.5), 3.0));
        let o = paths.ranges[other].start as usize..paths.ranges[other].end as usize;
        assert_eq!(
            paths.sync(&set, Some(seen), View::Globe, params, &PathOverrides::default()),
            Upload::Runs(vec![o.clone()])
        );
        assert!(paths.lines[o].iter().all(|l| l.width_px == 3.0));
        assert!(paths.lines[r.start as usize..r.end as usize].iter().all(|l| l.width_px == 2.0));
        let seen = set.stamp();
        assert_eq!(
            paths.sync(&set, Some(seen), View::Globe, params, &PathOverrides::default()),
            Upload::Nothing
        );
        assert_eq!(
            paths.sync(
                &set,
                Some(seen),
                View::Flat(crate::Projection::Mercator),
                params,
                &PathOverrides::default()
            ),
            Upload::Whole
        );
    }

    //reshaping one path re-densifies it alone; the others keep their cached tessellation
    #[test]
    fn a_reshape_retessellates_only_that_path() {
        let mut set = Markers::new();
        let style = LineStyle::solid(Color::WHITE, 2.0);
        let a = set.add_path(vec![Point::from_lat_lon(0.0, 0.0), Point::from_lat_lon(0.0, 0.2)], style);
        let b = set.add_path(vec![Point::from_lat_lon(0.3, 0.0), Point::from_lat_lon(0.3, 0.2)], style);
        let mut paths = PathLines::default();
        let params = ProjectionParams::default();
        paths.sync(&set, None, View::Globe, params, &PathOverrides::default());
        let seen = set.stamp();
        paths.shapes[b][0].s1 = -1.0; //a marker on b's cached shape, which a re-tessellation would overwrite
        set.set_path_points(a, vec![Point::from_lat_lon(0.0, 0.0), Point::from_lat_lon(0.0, 0.5)]);
        assert_eq!(
            paths.sync(&set, Some(seen), View::Globe, params, &PathOverrides::default()),
            Upload::Whole
        );
        assert_eq!(paths.shapes[b][0].s1, -1.0, "b kept its tessellation");
        let ra = paths.ranges[a].clone();
        assert!((paths.lines[ra.end as usize - 1].s1 - 0.5).abs() < 1e-3, "a was re-tessellated");
    }

    //a view's override restyles a path's own instances alone, and a z override reorders the set's paths without re-tessellating them; dropping it draws the set's own style and z again, and a removed path's override is pruned
    #[test]
    fn path_overrides_restyle_and_reorder_only_what_they_touch() {
        let mut set = Markers::new();
        let own = LineStyle::solid(Color::WHITE, 2.0);
        let lit = LineStyle::solid(Color::rgb(1.0, 0.5, 0.0), 4.0);
        let a = set.add_path(vec![Point::from_lat_lon(0.0, 0.0), Point::from_lat_lon(0.0, 0.2)], own);
        let b = set.add_path(vec![Point::from_lat_lon(0.3, 0.0), Point::from_lat_lon(0.3, 0.2)], own);
        let (view, params) = (View::Globe, ProjectionParams::default());
        let mut paths = PathLines::default();
        let mut overrides = PathOverrides::default();
        paths.sync(&set, None, view, params, &overrides);
        let seen = set.stamp();
        let range = |paths: &PathLines, id| paths.ranges[id].start as usize..paths.ranges[id].end as usize;
        let widths = |paths: &PathLines, id| paths.lines[range(paths, id)].iter().map(|l| l.width_px).collect::<Vec<_>>();
        overrides.set(a, Some(lit), None);
        assert_eq!(
            paths.sync(&set, Some(seen), view, params, &overrides),
            Upload::Runs(vec![range(&paths, a)])
        );
        assert!(widths(&paths, a).iter().all(|&w| w == 4.0) && widths(&paths, b).iter().all(|&w| w == 2.0));
        overrides.synced();
        assert_eq!(paths.sync(&set, Some(seen), view, params, &overrides), Upload::Nothing);
        paths.shapes[b][0].s1 = -1.0; //a marker on b's cached shape, which a re-tessellation would overwrite
        overrides.set(a, Some(lit), Some(MARKER_Z + 1));
        assert_eq!(paths.sync(&set, Some(seen), view, params, &overrides), Upload::Whole);
        assert_eq!(paths.z_runs.last().map(|(z, _)| *z), Some(MARKER_Z + 1), "a draws over b");
        assert_eq!(paths.ranges[a].start, paths.ranges[b].end);
        assert_eq!(paths.shapes[b][0].s1, -1.0, "reordered, not re-tessellated");
        assert!(widths(&paths, a).iter().all(|&w| w == 4.0), "the override's style holds over the rebuild");
        overrides.synced();
        overrides.clear();
        assert_eq!(paths.sync(&set, Some(seen), view, params, &overrides), Upload::Whole);
        assert!(widths(&paths, a).iter().all(|&w| w == 2.0) && paths.z_runs.len() == 1, "back to its own");
        overrides.synced();
        overrides.set(b, Some(lit), None);
        set.remove_path(b);
        overrides.prune(&set);
        assert!(overrides.is_empty());
    }
}
