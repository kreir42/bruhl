use super::{AreaBounds, AreaId};
use crate::sphere::primitives::unit_to_lat_lon;
use glam::DVec3;
use std::f64::consts::{FRAC_PI_2, PI, TAU};

const CAP_PAD_RAD: f64 = 1e-9; //margin on every cap, so rounding in the raster or the query can't drop an area from its own cell
const MAX_ROWS: usize = 1024;

//a coarse lat/lon grid of candidate areas for area_at: each cell lists the areas whose bounding cap touches it. a query reads one cell, so its cost follows the number of caps overlapping the point rather than the number of areas, and it allocates nothing
//a cap under a hemisphere is convex, so it contains its boundary's arcs; and when the area does not reach the cap's antipode, the boundary-free complement of the cap lies outside the area, so the cap contains the interior too. areas failing either condition have no usable cap and are tested at every query. they are few, since areas are disjoint
#[derive(Debug)]
pub(super) struct AreaIndex {
    rows: usize,
    cols: usize,
    cell_start: Vec<u32>,    //rows * cols + 1 offsets into cell_areas
    cell_areas: Vec<AreaId>, //ascending within a cell
    unbounded: Vec<AreaId>,  //ascending
    caps: Vec<(DVec3, f64)>, //per area: cap centre and the minimum dot product with it of a point in the padded cap
}

impl AreaIndex {
    //has_boundary filters out areas with no stored cycles, which never match a query
    pub(super) fn build(bounds: &[AreaBounds], has_boundary: impl Fn(usize) -> bool) -> Self {
        let rows = ((bounds.len() as f64).sqrt().ceil() as usize).clamp(1, MAX_ROWS);
        let cols = 2 * rows;
        let is_bounded = |b: &AreaBounds| !b.outer && b.cap_radius + CAP_PAD_RAD < FRAC_PI_2;
        let indexed = || bounds.iter().enumerate().filter(|&(a, b)| has_boundary(a) && is_bounded(b));
        let mut cell_start = vec![0_u32; rows * cols + 1];
        for (_, b) in indexed() {
            for_each_cell(b, rows, cols, |cell| cell_start[cell + 1] += 1);
        }
        for cell in 0..rows * cols {
            cell_start[cell + 1] += cell_start[cell];
        }
        let mut next = cell_start.clone();
        let mut cell_areas = vec![AreaId(0); cell_start[rows * cols] as usize];
        for (a, b) in indexed() {
            for_each_cell(b, rows, cols, |cell| {
                cell_areas[next[cell] as usize] = AreaId(a as u32);
                next[cell] += 1;
            });
        }
        Self {
            rows,
            cols,
            cell_start,
            cell_areas,
            unbounded: bounds
                .iter()
                .enumerate()
                .filter(|&(a, b)| has_boundary(a) && !is_bounded(b))
                .map(|(a, _)| AreaId(a as u32))
                .collect(),
            caps: bounds.iter().map(|b| (b.cap_center, (b.cap_radius + CAP_PAD_RAD).cos())).collect(),
        }
    }

    //the areas that can contain p: those listed in its grid cell (check them with in_cap) and those with no usable cap
    pub(super) fn candidates(&self, p: DVec3) -> (&[AreaId], &[AreaId]) {
        let (lat, lon) = unit_to_lat_lon(p);
        let cell = row_of(lat, self.rows) * self.cols + col_of(lon, self.cols).rem_euclid(self.cols as isize) as usize;
        let span = self.cell_start[cell] as usize..self.cell_start[cell + 1] as usize;
        (&self.cell_areas[span], &self.unbounded)
    }

    //a cheap reject before an area's full membership test, whose cost grows with its boundary
    pub(super) fn in_cap(&self, a: AreaId, p: DVec3) -> bool {
        let (center, min_dot) = self.caps[a.index()];
        p.dot(center) >= min_dot
    }
}

fn row_of(lat: f64, rows: usize) -> usize {
    (((lat + FRAC_PI_2) / PI * rows as f64).floor() as isize).clamp(0, rows as isize - 1) as usize
}

//unwrapped, so a cap's column span stays contiguous across the antimeridian
fn col_of(lon: f64, cols: usize) -> isize {
    ((lon + PI) / TAU * cols as f64).floor() as isize
}

//visit every cell a cap touches, once
fn for_each_cell(b: &AreaBounds, rows: usize, cols: usize, mut visit: impl FnMut(usize)) {
    let radius = b.cap_radius + CAP_PAD_RAD;
    let (lat, lon) = unit_to_lat_lon(b.cap_center);
    let (first_col, col_count) = if lat.abs() + radius >= FRAC_PI_2 {
        (0, cols) //the cap reaches a pole, so it spans every longitude
    } else {
        let half_width = (radius.sin() / lat.cos()).min(1.0).asin(); //the cap's widest longitude extent
        let first = col_of(lon - half_width, cols);
        let last = col_of(lon + half_width, cols);
        (first, ((last - first + 1) as usize).min(cols))
    };
    for row in row_of(lat - radius, rows)..=row_of(lat + radius, rows) {
        for col in 0..col_count as isize {
            visit(row * cols + (first_col + col).rem_euclid(cols as isize) as usize);
        }
    }
}
