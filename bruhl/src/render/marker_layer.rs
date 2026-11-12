use crate::render::{
    buffer::GrowableBuffer,
    flat::{ProjectionParams, View},
    icons::IconAtlas,
    lines::{LineInstance, push_arc},
    markers::{MarkerId, Markers, PathId},
    sprites::{SpriteInstance, SpriteRun, sprite_runs},
};
use slotmap::SecondaryMap;
use std::ops::Range;

const RUN_GAP: usize = 8; //two runs of changed sprites closer than this upload as one write, re-sending the unchanged ones between

//what a sync asks the GPU buffer for
#[derive(Debug, PartialEq)]
pub(crate) enum Upload {
    Nothing,
    Whole,
    Runs(Vec<Range<usize>>), //instance ranges to rewrite in place
}

//a set's sprites in draw order (z, then order of addition), with each marker's slot in it: the CPU side of one view's sprite buffer for one set
#[derive(Default)]
pub(crate) struct SpriteOrder {
    pub(crate) instances: Vec<SpriteInstance>,
    pub(crate) runs: Vec<SpriteRun>, //the instances' runs of flat sprites and decals, found again whenever an instance changes
    slot: SecondaryMap<MarkerId, u32>,
    atlas_layout: Option<u64>, //the icon atlas layout the instances' icon rects were taken from
}

impl SpriteOrder {
    //catch up on the set from the stamp seen (None for a set never synced): a changed layout, of the set or of the icon atlas, rebuilds the order whole, otherwise only the markers stamped since (moved, turned, restyled) are rewritten
    pub(crate) fn sync(&mut self, markers: &Markers, seen: Option<u64>, atlas: &IconAtlas) -> Upload {
        let upload = self.sync_instances(markers, seen, atlas);
        if upload != Upload::Nothing {
            self.runs = sprite_runs(&self.instances);
        }
        upload
    }

    fn sync_instances(&mut self, markers: &Markers, seen: Option<u64>, atlas: &IconAtlas) -> Upload {
        let current = self.atlas_layout == Some(atlas.layout());
        let Some(seen) = seen.filter(|&s| current && markers.marker_layout() <= s) else {
            self.atlas_layout = Some(atlas.layout());
            let mut order: Vec<_> = markers.marker_slots().map(|(id, m, key, _)| (key, id, m)).collect();
            order.sort_unstable_by_key(|&(key, ..)| key);
            self.slot.clear();
            self.instances.clear();
            for (i, (_, id, m)) in order.into_iter().enumerate() {
                self.slot.insert(id, i as u32);
                self.instances.push(SpriteInstance::new(m, atlas));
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
                self.instances[i] = SpriteInstance::new(m, atlas);
                i
            })
            .collect();
        if changed.len() * 2 > self.instances.len() {
            return Upload::Whole;
        }
        changed.sort_unstable();
        Upload::Runs(runs(&changed))
    }
}

//sorted indices merged into ranges, bridging gaps under RUN_GAP
fn runs(sorted: &[usize]) -> Vec<Range<usize>> {
    let mut out: Vec<Range<usize>> = Vec::new();
    for &i in sorted {
        match out.last_mut() {
            Some(run) if i < run.end + RUN_GAP => run.end = i + 1,
            _ => out.push(i..i + 1),
        }
    }
    out
}

//a set's paths tessellated for one view, concatenated, with each path's instance range, plus each path's own tessellation, so a reshape re-densifies only the paths whose points changed
#[derive(Default)]
pub(crate) struct PathLines {
    pub(crate) lines: Vec<LineInstance>,
    ranges: SecondaryMap<PathId, Range<u32>>,
    shapes: SecondaryMap<PathId, Vec<LineInstance>>, //per path, its instances as last tessellated; their style is rewritten when they are concatenated
    built_for: Option<(View, ProjectionParams)>,
}

impl PathLines {
    //catch up on the set's paths from the stamp seen: a changed path layout re-tessellates the paths reshaped since (all of them under a new view or params) and re-concatenates; otherwise only the paths restyled since are rewritten
    pub(crate) fn sync(&mut self, markers: &Markers, seen: Option<u64>, view: View, params: ProjectionParams) -> Upload {
        let key = Some((view, params));
        let kept = seen.filter(|_| self.built_for == key); //the stamp the cached tessellations are current to
        let Some(seen) = kept.filter(|&s| markers.path_layout() <= s) else {
            let mut shapes = SecondaryMap::new();
            self.lines.clear();
            self.ranges.clear();
            for (id, points, style, _, shape) in markers.path_slots() {
                let lines = match self.shapes.remove(id) {
                    Some(lines) if kept.is_some_and(|s| shape <= s) => lines,
                    _ => {
                        let mut lines = Vec::new();
                        let mut s = 0.0;
                        for w in points.windows(2) {
                            s = push_arc(&mut lines, w[0], w[1], s, style, view, params);
                        }
                        lines
                    }
                };
                let start = self.lines.len() as u32;
                self.lines.extend(lines.iter().map(|&line| {
                    let mut line = line;
                    line.set_style(style);
                    line
                }));
                self.ranges.insert(id, start..self.lines.len() as u32);
                shapes.insert(id, lines);
            }
            self.shapes = shapes;
            self.built_for = key;
            return Upload::Whole;
        };
        if markers.stamp() <= seen {
            return Upload::Nothing;
        }
        let mut out = Vec::new();
        for (id, _, style, stamp, _) in markers.path_slots() {
            if stamp > seen {
                let range = self.ranges[id].start as usize..self.ranges[id].end as usize;
                for line in &mut self.lines[range.clone()] {
                    line.set_style(style);
                }
                out.push(range);
            }
        }
        if out.is_empty() { Upload::Nothing } else { Upload::Runs(out) }
    }
}

//one view's GPU realisation of one Markers set: its sprites and its paths, each a buffer patched in place from what changed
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

    pub(crate) fn sync(
        &mut self,
        markers: &Markers,
        atlas: &IconAtlas,
        view: View,
        params: ProjectionParams,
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
        match self.paths.sync(markers, self.seen, view, params) {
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
        self.seen = Some(markers.stamp());
    }

    pub(crate) fn sprite_runs(&self) -> &[SpriteRun] {
        &self.sprites.runs
    }

    pub(crate) fn path_count(&self) -> u32 {
        self.paths.lines.len() as u32
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        render::{
            lines::LineStyle,
            markers::{Marker, MarkerStyle},
        },
        sphere::primitives::lat_lon_to_unit,
    };
    use glam::DVec3;

    fn marker(lon: f64, z: i32) -> Marker {
        Marker {
            z,
            ..Marker::new(lat_lon_to_unit(0.0, lon), MarkerStyle::disc([1.0; 4], 4.0))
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
            set.set_pos(ids[i], lat_lon_to_unit(0.1, i as f64 * 0.01));
        }
        assert_eq!(order.sync_bare(&set, Some(seen)), Upload::Runs(vec![3..6, 60..61]));
        for &i in &[3, 5, 60] {
            instance_of(&order, &set, ids[i]);
        }
        let seen = set.stamp();
        for &id in &ids[..60] {
            set.set_pos(id, lat_lon_to_unit(0.2, 0.0));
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
        let id = set.add(Marker::new(DVec3::X, MarkerStyle::icon(icon, [1.0; 4], 8.0)));
        let mut order = SpriteOrder::default();
        assert_eq!(order.sync(&set, None, &atlas), Upload::Whole);
        assert_ne!(order.instances[0].icon, [0; 4]);
        let seen = set.stamp();
        assert_eq!(order.sync(&set, Some(seen), &atlas), Upload::Nothing);
        atlas.remove(icon);
        assert_eq!(order.sync(&set, Some(seen), &atlas), Upload::Whole);
        assert_eq!(order.instances[order.slot[id] as usize].icon, [0; 4], "a removed icon draws a disc");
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

    //a path's dash phase runs on across its points; a restyle rewrites only its own range, and a new view re-tessellates
    #[test]
    fn paths_tessellate_continuously_and_restyle_in_place() {
        let mut set = Markers::new();
        let style = LineStyle::solid([1.0; 4], 2.0);
        let route = set.add_path(
            vec![lat_lon_to_unit(0.0, 0.0), lat_lon_to_unit(0.0, 0.2), lat_lon_to_unit(0.2, 0.2)],
            style,
        );
        let other = set.add_path(vec![lat_lon_to_unit(-0.3, 0.0), lat_lon_to_unit(-0.3, 0.2)], style);
        let empty = set.add_path(vec![lat_lon_to_unit(0.5, 0.5)], style);
        let mut paths = PathLines::default();
        let params = ProjectionParams::default();
        assert_eq!(paths.sync(&set, None, View::Globe, params), Upload::Whole);
        let r = paths.ranges[route].clone();
        let lines = &paths.lines[r.start as usize..r.end as usize];
        for w in lines.windows(2) {
            assert_eq!(w[0].s1, w[1].s0, "the arc length runs on across the corner");
        }
        assert!((lines.last().unwrap().s1 - 0.4).abs() < 1e-3);
        assert!(paths.ranges[empty].is_empty(), "a single point draws nothing");
        let seen = set.stamp();
        set.set_path_style(other, LineStyle::solid([0.5; 4], 3.0));
        let o = paths.ranges[other].start as usize..paths.ranges[other].end as usize;
        assert_eq!(paths.sync(&set, Some(seen), View::Globe, params), Upload::Runs(vec![o.clone()]));
        assert!(paths.lines[o].iter().all(|l| l.width_px == 3.0));
        assert!(paths.lines[r.start as usize..r.end as usize].iter().all(|l| l.width_px == 2.0));
        let seen = set.stamp();
        assert_eq!(paths.sync(&set, Some(seen), View::Globe, params), Upload::Nothing);
        assert_eq!(
            paths.sync(&set, Some(seen), View::Flat(crate::Projection::Mercator), params),
            Upload::Whole
        );
    }

    //reshaping one path re-densifies it alone; the others keep their cached tessellation
    #[test]
    fn a_reshape_retessellates_only_that_path() {
        let mut set = Markers::new();
        let style = LineStyle::solid([1.0; 4], 2.0);
        let a = set.add_path(vec![lat_lon_to_unit(0.0, 0.0), lat_lon_to_unit(0.0, 0.2)], style);
        let b = set.add_path(vec![lat_lon_to_unit(0.3, 0.0), lat_lon_to_unit(0.3, 0.2)], style);
        let mut paths = PathLines::default();
        let params = ProjectionParams::default();
        paths.sync(&set, None, View::Globe, params);
        let seen = set.stamp();
        paths.shapes[b][0].s1 = -1.0; //a marker on b's cached shape, which a re-tessellation would overwrite
        set.set_path_points(a, vec![lat_lon_to_unit(0.0, 0.0), lat_lon_to_unit(0.0, 0.5)]);
        assert_eq!(paths.sync(&set, Some(seen), View::Globe, params), Upload::Whole);
        assert_eq!(paths.shapes[b][0].s1, -1.0, "b kept its tessellation");
        let ra = paths.ranges[a].clone();
        assert!((paths.lines[ra.end as usize - 1].s1 - 0.5).abs() < 1e-3, "a was re-tessellated");
    }

    #[test]
    fn runs_merge_across_small_gaps() {
        assert_eq!(runs(&[0, 1, 2, 9, 30]), vec![0..10, 30..31]);
        assert!(runs(&[]).is_empty());
    }
}
