use crate::{
    pick::{Screen, SurfaceKind},
    sphere::primitives::{exp_map, local_east, log_map, spherical_distance},
};
use glam::{DVec2, DVec3, Vec2};
use std::{
    borrow::Cow,
    cmp::Ordering,
    collections::BinaryHeap,
    f64::consts::{FRAC_PI_4, FRAC_PI_8, PI, SQRT_2, TAU},
};

pub(crate) const CURVE_SAMPLES: usize = 33; //the clearance profile's samples along a label line, evenly spaced from end to end
pub(crate) const LINE_POINTS: usize = 2 * (CURVE_SAMPLES - 1) + 1; //the line's points, two to each sample's one, so it bends smoothly between them on screen
const DIRECTIONS: usize = 12; //candidate axes tried through the pole, evenly spread over a half turn
const MAX_STATIONS: usize = 64; //cross-sections marched each way along an axis
const MAX_GRID: usize = 64; //cells along each side of the grid an outline's segments are bucketed in
const SMALL_OUTLINE: usize = 48; //segments an outline's clearance reads all of, as the grid's rings would read most of them anyway
const NECK: f64 = 0.2; //the march stops where the shape narrows below this fraction of the pole's clearance, so a curve does not wander through a thin neck into another lobe
const WIDE: f64 = 2.0; //and where a cross-section is wider than this many times the pole's clearance, which no section across the shape can be: it runs along the shape, which has turned away from the axis
const MAX_SLOPE: f64 = 1.0; //and where the shape's middle runs steeper than this to the axis
const MAX_BEND: f64 = 1.2; //radians the curve may turn over its whole length
const OVERSHOOT: f64 = 1.15; //the profile runs this much past the marched span, so the fit sees where the shape ends
const HORIZONTAL_BIAS: f64 = 0.2; //a steep curve must fit text this much larger than a level one to be chosen, as level text reads easier
const NOMINAL_BOX: DVec2 = DVec2::new(5.0, 1.2); //the text box, em, candidate axes are compared by
const NOMINAL_GAPS: usize = 7;
const BAND: f64 = 0.9; //the share of the clearance on each side of the curve the text may fill
const FIT_BLEND: f64 = 0.93; //a text's size and place along its line blend every stretch holding text at least this share of the largest, weighted by how far past it they are
pub(crate) const BASE_TRACKING: f64 = 0.1; //em of extra letter spacing every curved label gets
pub(crate) const MAX_TRACKING: f64 = 1.5; //em; a short name in a long shape spreads its letters no farther apart than this, and centers instead
const POLE_PRECISION_PX: f64 = 0.5; //the pole search stops once no cell can beat the best clearance found by more than this
const MAX_CELLS: usize = 2048; //and in any case after evaluating this many cells
const FLATNESS_PX: f64 = 0.25; //a boundary arc is halved until each piece strays from its chord on screen by no more than this
const MAX_HALVINGS: u32 = 10; //of one arc
const DISK_PIECES: usize = 128; //sides of the polygon the globe's or the azimuthal map's disk is traced as
const HIDDEN_RADIUS: f64 = 1.25; //the boundary behind the globe is routed round the disk at this many times its radius
const MAX_HIDDEN_STEP: f64 = FRAC_PI_8; //radians of boundary behind the globe per piece of its route round the disk
const MAX_HIDDEN_TURN: f64 = FRAC_PI_4; //radians that route turns per piece
const KEEP: f64 = 1.25; //a name keeps its place until a fresh one would fit a nominal name this many times larger
const CLIMB_PX: f64 = 0.25; //a kept point climbs the room's clearance in steps down to this
const CLIMB_TRIES: usize = 256; //and tries at most this many steps
const CLIMB_GAIN: f64 = 0.25; //a step is taken only where it gains this share of its length, so a point near its peak stays put rather than creeping round it by slivers
const PLANE_SPAN: f64 = 1000.0; //units a shape traced on the sphere spans from its anchor to its farthest boundary point, so the pixel-tuned constants above read them as pixels
const PLANE_STEP_RAD: f64 = 1e-6; //radians stepped along the surface to read a direction or scale off the sphere's plane
const SAME_CLEARANCE: f64 = 0.01; //a kept point's clearance measured again within this share of what it was stays as it was
const ALTERNATES: usize = 3; //fallback places a straight name has, should a label placed before it cover its own
const HOLE: f64 = 0.5; //each found clear of a hole round every place before it, this share of that place's clearance in radius
const MIN_ALTERNATE: f64 = 0.25; //and holding at least this share of the first place's clearance
const ALTERNATE_PRECISION: f64 = 0.05; //each found to within this share of the first place's clearance, a fallback needing no finer place
const ALTERNATE_CELLS: usize = MAX_CELLS / 8; //and after evaluating at most this many cells
//the windows of its label line a curved name falls back to, should a label placed before it cover its text: shares of the run of the line inside its room, the whole first, then either side of its middle, then its thirds
const FIT_MARGIN_EM: f32 = 0.15; //em of room a straight name keeps clear at either end of its text, as its box's height already holds the line's leading
pub(crate) const WINDOWS: [(f64, f64); 6] = [(0.0, 1.0), (0.0, 0.6), (0.4, 1.0), (0.0, 0.4), (0.3, 0.7), (0.6, 1.0)];

//the box (em) a straight name's text is fitted to its room by: its text box with FIT_MARGIN_EM more at either end
pub(crate) fn fit_box(box_em: Vec2) -> DVec2 {
    DVec2::new((box_em.x + 2.0 * FIT_MARGIN_EM) as f64, box_em.y as f64)
}

//how a room measures the clearance at a point: the distance to its edge, the radius of the largest circle round the point inside it (a curved name's room, as its line takes the room either side of it); or the half height of the largest box of this aspect (width over height: a straight name's fit_box) centered on the point inside it. a box room is traced in the plane squeezed across by its aspect, where that box is a square and the clearance the distance by the greater of the two axes (Chebyshev), so the pole search, the climb and the fallback places carry over from the circle
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Fit {
    Circle,
    Box(f64),
}

impl Fit {
    //a straight name's, for its text box (em)
    pub(crate) fn of_text(box_em: Vec2) -> Self {
        let b = fit_box(box_em);
        Fit::Box((b.x / b.y.max(1e-9)).max(1e-3))
    }

    fn squeeze(self) -> f64 {
        match self {
            Fit::Circle => 1.0,
            Fit::Box(aspect) => 1.0 / aspect,
        }
    }

    //a point of the plane in the room's squeezed plane, and back
    fn room_point(self, q: DVec2) -> DVec2 {
        DVec2::new(q.x * self.squeeze(), q.y)
    }

    fn plane_point(self, q: DVec2) -> DVec2 {
        DVec2::new(q.x / self.squeeze(), q.y)
    }

    //the length of v in the squeezed plane, as the room measures clearance
    fn norm(self, v: DVec2) -> f64 {
        match self {
            Fit::Circle => v.length(),
            Fit::Box(_) => v.abs().max_element(),
        }
    }

    //how far a square cell's corner lies from its center, per half its side, as the room measures it
    fn corner(self) -> f64 {
        match self {
            Fit::Circle => SQRT_2,
            Fit::Box(_) => 1.0,
        }
    }

    //the half height of the box (fit_box) of this text that a clearance of this room holds: a box room's own, and the box whose diagonal spans a circle room's
    pub(crate) fn half_height(self, clearance: f64, box_em: Vec2) -> f64 {
        match self {
            Fit::Circle => {
                let b = fit_box(box_em);
                clearance * b.y / b.length().max(1e-9)
            }
            Fit::Box(_) => clearance,
        }
    }
}

//where an area's or a group's name goes in a view, found on screen and pinned to the sphere so it stays on the map as the view moves: at a point, sized by a clearance (radians, as Sizing::Fit takes it: the half height of its text's fit_box there), or along a line
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Placement {
    Point { anchor: DVec3, clearance: f64 },
    Line(Box<LabelLine>),
}

//a line to write a name along, traced as a circular arc on screen and pinned to the sphere: LINE_POINTS points of the sphere from end to end, evenly spaced on screen when traced, and at every other one (CURVE_SAMPLES samples) the tangent across the line there and the room either side of it, as radians of surface along that tangent, so the room on screen is that times the screen's scale across the line (Screen::step_px), as it was when traced; negative off the shape
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct LabelLine {
    pub(crate) points: [DVec3; LINE_POINTS],
    pub(crate) across: [DVec3; CURVE_SAMPLES],
    pub(crate) clearance: [f64; CURVE_SAMPLES],
}

impl LabelLine {
    pub(crate) fn middle(&self) -> DVec3 {
        self.points[LINE_POINTS / 2]
    }
}

//whether a shape within the cap of this center and angular radius might hold a room least_px across in the view: not where the cap lies wholly behind the globe or off the view's rect (Screen::cap_may_reach_rect), nor where even its diameter at the largest scale the view draws at is less (no circle on screen inside the shape is wider than that: it spans a stretch of the shape along the direction the view scales least, which no projection here scales more than max_fit_px_per_rad)
pub(crate) fn may_show(screen: &Screen, (center, radius): (DVec3, f64), least_px: f32) -> bool {
    if 2.0 * radius * screen.max_fit_px_per_rad() < least_px as f64 || !screen.cap_may_reach_rect(center, radius) {
        return false;
    }
    match screen.surface_kind() {
        SurfaceKind::Disk { center: facing, horizon, .. } => {
            spherical_distance(center, facing) - radius < (1.0 - horizon * horizon).max(0.0).sqrt().atan2(horizon)
        }
        SurfaceKind::Flat { .. } => true,
    }
}

//a straight name's fallback places, each an anchor and its clearance (radians, as Sizing::Fit takes them)
pub(crate) type Alternates = Vec<(DVec3, f64)>;

//the room along a label line held to one of its WINDOWS: none outside that share of the run from its first sample with room to its last
pub(crate) fn windowed(room: &[f64], (lo, hi): (f64, f64)) -> Vec<f64> {
    let (Some(first), Some(last)) = (room.iter().position(|&r| r > 0.0), room.iter().rposition(|&r| r > 0.0)) else {
        return room.to_vec();
    };
    let span = (last - first) as f64;
    let (from, to) = (first + (lo * span).floor() as usize, first + (hi * span).ceil() as usize);
    room.iter()
        .enumerate()
        .map(|(i, &r)| if (from..=to).contains(&i) { r } else { -1.0 })
        .collect()
}

//where a name goes on screen in this view, given where it went before (see fresh_place): the previous placement is measured in the room as it is now, a point first moved uphill in it (Room::climb) so it keeps clear of a view edge closing in, and kept unless its room is no longer least_px across (logical pixels: the least the name shows in, by the room's measure: a straight name's fit_box's height in a box room of its text's aspect, Fit::of_text; a curved name's line's in a circle room) or the fresh placement fits the name (a curved one: a nominal name) KEEP times larger, so a name stays put while the camera moves instead of jumping between near-equal places. previous holds the name's placement before and whether to search as well: without, a previous placement that still fits is kept without the fresh one being looked for. a search asked for fallbacks also finds a point's fallback places (Room::alternates, keeping those of before that still hold; none for a line), which are otherwise None, the name keeping the ones it had. contains says whether a point of the sphere is in the shape
#[allow(clippy::too_many_arguments)]
pub(crate) fn place_name(
    screen: &Screen,
    view: &ViewRoom,
    boundary: &[(DVec3, DVec3)],
    contains: impl Fn(DVec3) -> bool,
    curved: bool,
    least_px: f32,
    previous: Option<(Placement, bool)>,
    fallbacks: Option<&[(DVec3, f64)]>,
    box_em: Vec2,
) -> Option<(Placement, Option<Alternates>)> {
    let fit = if curved { Fit::Circle } else { Fit::of_text(box_em) };
    let room = Room::new(screen, view, boundary, contains, fit);
    //a bounded shape holds no circle (or square, in its squeezed plane) wider than its bounds
    let narrow = room.shape.base <= 0 && (room.shape.max - room.shape.min).min_element() < (least_px as f64).max(1.0);
    if narrow || room.is_empty() {
        return None;
    }
    let search = previous.as_ref().is_none_or(|&(_, search)| search);
    let kept = previous.and_then(|(p, _)| room.remeasure(screen, p, least_px, box_em));
    if !search && let Some((kept, _)) = kept {
        return Some((kept, None));
    }
    //a straight name's fresh place wins only with KEEP times the kept point's em, which holds half its fit_box's height as clearance, so the pole search gives up on any room short of that
    let beat = match &kept {
        Some((Placement::Point { .. }, em)) if !curved => KEEP * em * 0.5 * fit_box(box_em).y,
        _ => 0.0,
    };
    let fresh = fresh_place(&room, screen, curved, least_px, beat, box_em);
    let placement = match (kept, fresh) {
        (Some((kept, em)), Some(fresh)) if em * KEEP >= nominal_em(screen, &fresh, box_em, curved).unwrap_or(0.0) => kept,
        (Some((kept, _)), None) => kept,
        (_, fresh) => fresh?,
    };
    let alternates = match (&placement, fallbacks) {
        (_, None) => None,
        (&Placement::Point { anchor, .. }, Some(before)) => {
            let q = fit.room_point(screen.surface_near(anchor, None));
            let before: Vec<_> = before
                .iter()
                .filter(|&&(p, _)| screen.project_on_map(p).is_some())
                .map(|&(p, c)| (p, fit.room_point(screen.surface_near(p, None)), c))
                .collect();
            Some(room.alternates(screen, (q, room.signed_clearance(q)), (least_px as f64).max(1.0), &before, box_em))
        }
        (Placement::Line(_), Some(_)) => Some(Vec::new()),
    };
    Some((placement, alternates))
}

//where a name goes on screen in this view, found afresh: the shape (the boundary's left side, its arcs directed so) as it draws within the view (ViewRoom). its room is found where both the shape and the view hold: the pole of that room (the point farthest inside it by the room's measure, by polylabel's search: for a straight name the center of the largest box of its text's fit_box's shape inside it), and, for a curved name, a circular arc through it along the room's long axis: for each of DIRECTIONS axes through the pole, the room's middle is marched out along cross-sections both ways (each following the stretch that overlaps the last, until the room ends, narrows to a neck or turns away from the axis), a parabola is fitted through the middles weighted by width, and the arc through three of its points is bent to it, held to MAX_BEND; the axis whose arc fits a nominal name largest wins, a steep one only by HORIZONTAL_BIAS, ties to the first axis. the arcs are profiled for clearance longest first, and only while one could still win. None where the room is less than least_px across. a straight name's search gives up on cells that can't beat clearance beat (the kept place's, which a fresh one must outdo anyway), so it may then return a place short of it
fn fresh_place(room: &Room, screen: &Screen, curved: bool, least_px: f32, beat: f64, box_em: Vec2) -> Option<Placement> {
    let least = (least_px as f64).max(1.0);
    let (pole, clearance) = room.pole((0.5 * least).max(beat));
    if 2.0 * clearance < least {
        return None;
    }
    if curved && let Some(line) = room.best_bow(pole, clearance).and_then(|(bow, middle)| room.pin(screen, bow, middle)) {
        return Some(Placement::Line(Box::new(line)));
    }
    let anchor = screen.surface_to_sphere(room.fit.plane_point(pole))?;
    let (north, east) = screen.local_scales(anchor);
    Some(Placement::Point {
        anchor,
        clearance: room.fit.half_height(clearance, box_em) / north.min(east).max(1e-9),
    })
}

//the em size, logical pixels, a placement fits on screen: a straight name's own text (of this box, em) at a point, its fit_box's height twice its clearance there; for a curved name, that of a nominal name (NOMINAL_BOX, NOMINAL_GAPS), at a point in the circle its own fit_box's diagonal spans, along a line fitted to its room along it (fit_profile); None where it fits none
fn nominal_em(screen: &Screen, placement: &Placement, box_em: Vec2, curved: bool) -> Option<f64> {
    match placement {
        Placement::Point { anchor, clearance } => {
            let (north, east) = screen.local_scales(*anchor);
            let b = fit_box(box_em);
            let across = if curved { b.length() / NOMINAL_BOX.length() } else { 1.0 };
            Some(2.0 * clearance * north.min(east) / b.y.max(1e-9) * across)
        }
        Placement::Line(line) => {
            let (mut at, mut room) = ([0.0; CURVE_SAMPLES], [0.0; CURVE_SAMPLES]);
            let mut last = screen.surface_near(line.points[0], None);
            let mut length = 0.0;
            for (j, &p) in line.points.iter().enumerate() {
                let q = screen.surface_near(p, Some(last));
                length += (q - last).length();
                last = q;
                if j % 2 == 0 {
                    let i = j / 2;
                    at[i] = length;
                    room[i] = if screen.project_on_map(p).is_some() {
                        line.clearance[i] * screen.step_px(p, line.across[i])
                    } else {
                        -1.0
                    };
                }
            }
            fit_profile(&at, &room, NOMINAL_BOX, NOMINAL_GAPS, f64::INFINITY).map(|s| s.em)
        }
    }
}

//a shape's boundary traced in a plane: directed segments with the shape on their left, so the shape is where base plus the winding number is positive (base 1 for a shape holding the plane's far reaches), and their bounds (min, max). its clearance is the distance to the nearest segment, or with chebyshev the distance by the greater of the two axes (Fit::Box's squeezed plane). they are bucketed in a grid of square cells, each listing the segments whose bounds overlap it, about one segment per cell, so a point's winding and clearance read only the cells near it; an outline of at most SMALL_OUTLINE segments takes one cell, as scanning them all is cheaper than walking the grid
#[derive(Clone)]
struct Outline {
    segments: Vec<(DVec2, DVec2)>,
    base: i32,
    chebyshev: bool,
    min: DVec2,
    max: DVec2,
    cell: f64,
    cols: usize,
    rows: usize,
    starts: Vec<u32>, //where each cell's run of listed segments starts, row by row, and where the last one ends
    listed: Vec<u32>,
}

impl Outline {
    fn new(segments: Vec<(DVec2, DVec2)>, base: i32, chebyshev: bool) -> Self {
        let (min, max) = segments.iter().fold((DVec2::INFINITY, DVec2::NEG_INFINITY), |(lo, hi), &(a, b)| {
            (lo.min(a).min(b), hi.max(a).max(b))
        });
        let (min, size) = if segments.is_empty() {
            (DVec2::ZERO, DVec2::ONE)
        } else {
            (min, (max - min).max(DVec2::splat(1e-12)))
        };
        let cell = if segments.len() <= SMALL_OUTLINE {
            size.max_element() //one cell
        } else {
            (size.x * size.y / segments.len() as f64).sqrt().max(size.max_element() / MAX_GRID as f64)
        };
        let cols = ((size.x / cell).ceil() as usize).clamp(1, MAX_GRID);
        let rows = ((size.y / cell).ceil() as usize).clamp(1, MAX_GRID);
        let mut outline = Self {
            segments,
            base,
            chebyshev,
            min,
            max: min + size,
            cell,
            cols,
            rows,
            starts: vec![0; cols * rows + 1],
            listed: Vec::new(),
        };
        //each cell's segments counted, the counts summed into where each cell's run starts, then the segments listed in order
        let spans: Vec<_> = outline
            .segments
            .iter()
            .map(|&(a, b)| (outline.cell_of(a.min(b)), outline.cell_of(a.max(b))))
            .collect();
        let cells = |&((c0, r0), (c1, r1)): &((usize, usize), (usize, usize))| (r0..=r1).flat_map(move |r| (c0..=c1).map(move |c| r * cols + c));
        for k in spans.iter().flat_map(cells) {
            outline.starts[k + 1] += 1;
        }
        for k in 1..outline.starts.len() {
            outline.starts[k] += outline.starts[k - 1];
        }
        let mut next = outline.starts.clone();
        outline.listed = vec![0; outline.starts[cols * rows] as usize];
        for (i, span) in spans.iter().enumerate() {
            for k in cells(span) {
                outline.listed[next[k] as usize] = i as u32;
                next[k] += 1;
            }
        }
        outline
    }

    //the segments listed in the cell of this column and row
    fn cell_segments(&self, c: usize, r: usize) -> &[u32] {
        let k = r * self.cols + c;
        &self.listed[self.starts[k] as usize..self.starts[k + 1] as usize]
    }

    //the cell holding p, clamped into the grid (the clamp to non-negatives first, so the conversion's truncation floors)
    fn cell_of(&self, p: DVec2) -> (usize, usize) {
        let q = (p - self.min) / self.cell;
        (
            q.x.clamp(0.0, (self.cols - 1) as f64) as usize,
            q.y.clamp(0.0, (self.rows - 1) as f64) as usize,
        )
    }

    //the winding number round p, from the segments crossing the level line through p to its right: each counted in the cell where it crosses, so once
    fn winding(&self, p: DVec2) -> i32 {
        let row = (p.y - self.min.y) / self.cell;
        if !(0.0..=self.rows as f64).contains(&row) {
            return 0;
        }
        let r = (row as usize).min(self.rows - 1);
        let (c0, _) = self.cell_of(p);
        let mut w = 0;
        for c in c0..self.cols {
            for &i in self.cell_segments(c, r) {
                let (a, b) = self.segments[i as usize];
                let (up, down) = (a.y <= p.y && b.y > p.y, a.y > p.y && b.y <= p.y);
                if !(up || down) {
                    continue;
                }
                let x = (a.x + (p.y - a.y) / (b.y - a.y) * (b.x - a.x)).clamp(a.x.min(b.x), a.x.max(b.x));
                if self.cell_of(DVec2::new(x, p.y)).0 != c {
                    continue;
                }
                let left = (b - a).perp_dot(p - a);
                if up && left > 0.0 {
                    w += 1;
                } else if down && left < 0.0 {
                    w -= 1;
                }
            }
        }
        w
    }

    //no segment reaches past the bounds, so the winding round a point beyond them is 0
    fn inside(&self, p: DVec2) -> bool {
        let within = p.cmpge(self.min).all() && p.cmple(self.max).all();
        self.base + if within { self.winding(p) } else { 0 } > 0
    }

    #[cfg(test)]
    fn signed_clearance(&self, p: DVec2) -> f64 {
        self.clearance_above(p, f64::NEG_INFINITY)
    }

    //the distance to the nearest segment (by the greater axis with chebyshev), negative outside the shape, where that exceeds floor; otherwise some value no more than floor. the grid is searched in rings of cells out from p's until no farther ring can hold a nearer segment, the next ring lying as far beyond the last as p lies from its own cell's edge (by either measure, as the rings are square), or, for a positive floor, until a segment lies within it, which leaves p's winding unread; a point off the grid reads every segment
    fn clearance_above(&self, p: DVec2, floor: f64) -> f64 {
        let settled = if floor > 0.0 { floor * floor } else { -1.0 };
        let distance_squared = |&(a, b): &(DVec2, DVec2)| {
            if self.chebyshev {
                return chebyshev_to_segment(p, a, b).powi(2);
            }
            let ab = b - a;
            let t = if ab.length_squared() > 0.0 {
                ((p - a).dot(ab) / ab.length_squared()).clamp(0.0, 1.0)
            } else {
                0.0
            };
            (p - (a + ab * t)).length_squared()
        };
        if self.segments.len() <= SMALL_OUTLINE {
            let mut d2 = f64::INFINITY;
            for s in &self.segments {
                d2 = d2.min(distance_squared(s));
                if d2 <= settled {
                    return d2.sqrt();
                }
            }
            let d = d2.sqrt();
            return if self.inside(p) { d } else { -d };
        }
        let (pc, pr) = self.cell_of(p);
        let within = (p - self.min) / self.cell - DVec2::new(pc as f64, pr as f64);
        let margin = if within.cmpge(DVec2::ZERO).all() && within.cmple(DVec2::ONE).all() {
            within.min(DVec2::ONE - within).min_element() * self.cell
        } else {
            0.0
        };
        let (pc, pr) = (pc as i64, pr as i64);
        let mut d2 = f64::INFINITY;
        for ring in 0..=self.cols.max(self.rows) as i64 {
            for r in (pr - ring).max(0)..=(pr + ring).min(self.rows as i64 - 1) {
                let step = if (r - pr).abs() == ring { 1 } else { 2 * ring.max(1) };
                let mut c = pc - ring;
                while c <= pc + ring {
                    if (0..self.cols as i64).contains(&c) {
                        for &i in self.cell_segments(c as usize, r as usize) {
                            d2 = d2.min(distance_squared(&self.segments[i as usize]));
                        }
                        if d2 <= settled {
                            return d2.sqrt();
                        }
                    }
                    c += step;
                }
            }
            let reached = ring as f64 * self.cell + margin;
            if d2 <= reached * reached {
                break;
            }
        }
        let d = d2.sqrt();
        if self.inside(p) { d } else { -d }
    }

    //the stretches, as (from, to) along dir, where the line o + y × dir runs inside the shape, ascending, from the given segments, which hold every one crossing the line; a stretch reaching past every segment is open to infinity
    fn intervals(&self, segments: &[u32], o: DVec2, dir: DVec2, out: &mut Vec<(f64, f64)>) {
        let left = dir.perp();
        let mut crossings: Vec<(f64, i32)> = Vec::new();
        for &i in segments {
            let (a, b) = self.segments[i as usize];
            let (sa, sb) = ((a - o).dot(left), (b - o).dot(left));
            if (sa >= 0.0) == (sb >= 0.0) {
                continue;
            }
            let at = a + (b - a) * (sa / (sa - sb));
            crossings.push(((at - o).dot(dir), if sa >= 0.0 { 1 } else { -1 }));
        }
        crossings.sort_unstable_by(|p, q| p.0.total_cmp(&q.0));
        out.clear();
        let mut winding = self.base;
        let mut start = f64::NEG_INFINITY;
        for (y, delta) in crossings {
            let was = winding > 0;
            winding += delta;
            match (was, winding > 0) {
                (false, true) => start = y,
                (true, false) => out.push((start, y)),
                _ => {}
            }
        }
        if winding > 0 {
            out.push((start, f64::INFINITY));
        }
    }
}

//the Chebyshev distance from p to the segment ab: the least over the segment of the greater axis's distance, a convex piecewise linear function of the place along it, so least at an end or where one axis's distance is zero or the two are equal
fn chebyshev_to_segment(p: DVec2, a: DVec2, b: DVec2) -> f64 {
    let (w, d) = (p - a, b - a);
    let at = |t: f64| (a + d * t.clamp(0.0, 1.0) - p).abs().max_element();
    [(w.x, d.x), (w.y, d.y), (w.x - w.y, d.x - d.y), (w.x + w.y, d.x + d.y)]
        .into_iter()
        .filter(|&(_, den)| den != 0.0)
        .fold(at(0.0).min(at(1.0)), |best, (num, den)| best.min(at(num / den)))
}

//the overlaps of two ascending lists of disjoint stretches
fn intersect(a: &[(f64, f64)], b: &[(f64, f64)], out: &mut Vec<(f64, f64)>) {
    out.clear();
    let (mut i, mut j) = (0, 0);
    while i < a.len() && j < b.len() {
        let (lo, hi) = (a[i].0.max(b[j].0), a[i].1.min(b[j].1));
        if lo < hi {
            out.push((lo, hi));
        }
        if a[i].1 < b[j].1 {
            i += 1;
        } else {
            j += 1;
        }
    }
}

//a view's outline in the screen's surface plane (Screen::surface_near: logical pixels, y up), the same for every shape's room in it: the screen rect, of size logical pixels, cut to the globe's or the azimuthal map's disk (DISK_PIECES sides of this circumradius) or the cylindrical flat map's band, which leaves the box. None where the flat map's band misses the rect
#[derive(Clone)]
pub(crate) struct ViewRoom {
    rect: (DVec2, DVec2),
    shape: ((DVec2, DVec2), Option<f64>), //the box and the disk's radius
    sides: Vec<DVec2>,                    //the disk's sides' outward normals, in turn from the +x axis
    outline: Outline,
}

impl ViewRoom {
    pub(crate) fn new(screen: &Screen, size: DVec2) -> Option<Self> {
        let (a, b) = (screen.screen_to_surface(DVec2::ZERO), screen.screen_to_surface(size));
        let rect = (a.min(b), a.max(b));
        let (view, shape) = match screen.surface_kind() {
            SurfaceKind::Disk { disk_radius, .. } => {
                let disk: Vec<DVec2> = (0..DISK_PIECES)
                    .map(|i| DVec2::from_angle(TAU * i as f64 / DISK_PIECES as f64) * disk_radius)
                    .collect();
                (closed(&disk), (rect, Some(disk_radius)))
            }
            SurfaceKind::Flat { y_limit, .. } => {
                let (y0, y1) = (rect.0.y.max(-y_limit), rect.1.y.min(y_limit));
                if y0 >= y1 {
                    return None;
                }
                let band = [
                    DVec2::new(rect.0.x, y0),
                    DVec2::new(rect.1.x, y0),
                    DVec2::new(rect.1.x, y1),
                    DVec2::new(rect.0.x, y1),
                ];
                (closed(&band), ((band[0], band[2]), None))
            }
        };
        let piece = TAU / DISK_PIECES as f64;
        let sides = match shape.1 {
            Some(_) => (0..DISK_PIECES).map(|i| DVec2::from_angle((i as f64 + 0.5) * piece)).collect(),
            None => Vec::new(),
        };
        Some(Self {
            rect,
            shape,
            sides,
            outline: Outline::new(clamp_to(rect, &view), 0, false),
        })
    }

    //a box with no disk, its own rect
    fn boxed(min: DVec2, max: DVec2) -> Self {
        let square = [min, DVec2::new(max.x, min.y), max, DVec2::new(min.x, max.y)];
        Self {
            rect: (min, max),
            shape: ((min, max), None),
            sides: Vec::new(),
            outline: Outline::new(closed(&square), 0, false),
        }
    }

    //the outline's signed clearance at p of a room measuring by fit (p in its squeezed plane), read off the convex shape it traces rather than its segments: for a circle, inside, the nearer of the box's sides and the line of the disk's nearest side, as it is; for a box, the nearer of the box's sides and the half height of the box round p whose far corner meets the disk's inscribed circle, a little short of the disk; outside, never farther than the outline, and like it 1-Lipschitz by the room's measure, as the pole search needs
    fn signed_clearance(&self, p: DVec2, fit: Fit) -> f64 {
        let Fit::Box(aspect) = fit else { return self.circle_clearance(p) };
        let ((min, max), disk) = self.shape;
        let (min, max) = (fit.room_point(min), fit.room_point(max));
        let in_box = -((p - (min + max) * 0.5).abs() - (max - min) * 0.5).max_element();
        let Some(radius) = disk else { return in_box };
        let r = radius * (PI / DISK_PIECES as f64).cos();
        let q = fit.plane_point(p).abs();
        //(q.x + aspect h)² + (q.y + h)² = r²
        let (along, n2) = (aspect * q.x + q.y, aspect * aspect + 1.0);
        let h = if q.length() <= r {
            ((along * along - n2 * (q.length_squared() - r * r)).max(0.0).sqrt() - along) / n2
        } else {
            -(q.length() - r) / n2.sqrt()
        };
        in_box.min(h)
    }

    fn circle_clearance(&self, p: DVec2) -> f64 {
        let ((min, max), disk) = self.shape;
        let half = (max - min) * 0.5;
        let q = (p - (min + max) * 0.5).abs() - half;
        let in_box = -(q.max(DVec2::ZERO).length() + q.max_element().min(0.0));
        let Some(radius) = disk else { return in_box };
        let piece = TAU / DISK_PIECES as f64;
        let side = (p.y.atan2(p.x).rem_euclid(TAU) / piece) as usize % DISK_PIECES;
        in_box.min(radius * (0.5 * piece).cos() - p.dot(self.sides[side]))
    }
}

//the room a shape has in a view, in the screen's surface plane: where both its outline and the view's (ViewRoom) hold. the shape's boundary is projected and clamped onto the rect (every point outside moved to the rect's nearest point, which leaves its winding round every point inside the rect as it was); on the globe its stretches behind the horizon are routed round the disk instead, turning as far round as they do behind it (on the azimuthal map likewise its stretches past the rim), and on the cylindrical flat map it is laid in every copy along the rect, the copies' loose ends at either side joined over the top. a point inside is then in the shape when the reference point (on the globe the one facing away from the eye, on the azimuthal map its center's antipode, on the cylindrical flat map the south pole, all off the routes) is or the winding says so. the room measures its clearance by fit, its shape traced in fit's squeezed plane, where its points are found (Fit::room_point, plane_point)
struct Room<'a> {
    shape: Outline,
    view: Cow<'a, ViewRoom>,
    fit: Fit,
}

impl<'a> Room<'a> {
    fn new(screen: &Screen, view: &'a ViewRoom, boundary: &[(DVec3, DVec3)], contains: impl Fn(DVec3) -> bool, fit: Fit) -> Self {
        let rect = view.rect;
        let (chain, reference) = match screen.surface_kind() {
            SurfaceKind::Disk {
                center,
                horizon,
                disk_radius,
            } => (globe_chain(screen, boundary, center, horizon, disk_radius * HIDDEN_RADIUS, rect), -center),
            SurfaceKind::Flat { period, y_limit } => (flat_chain(screen, boundary, period, y_limit, rect), DVec3::NEG_Y),
        };
        Self {
            shape: Outline::new(squeezed(fit, clamp_to(rect, &chain)), contains(reference) as i32, fit != Fit::Circle),
            view: Cow::Borrowed(view),
            fit,
        }
    }

    fn signed_clearance(&self, p: DVec2) -> f64 {
        self.clearance_above(p, f64::NEG_INFINITY)
    }

    //the signed clearance where it exceeds floor; otherwise some value no more than floor, found sooner: the view's side read first, and the shape's (Outline::clearance_above) only past it
    fn clearance_above(&self, p: DVec2, floor: f64) -> f64 {
        let view = self.view.signed_clearance(p, self.fit);
        if view <= floor {
            return view;
        }
        self.shape.clearance_above(p, floor).min(view)
    }

    //a placement made for an earlier view, measured in this room, with the em size of the nominal name it fits (nominal_em, for a text of this box, em): a point moved uphill first (climb), a line's clearance profiled again along it; None where it is off the drawn map or its room is less than least_px across
    fn remeasure(&self, screen: &Screen, placement: Placement, least_px: f32, box_em: Vec2) -> Option<(Placement, f64)> {
        let least = (least_px as f64).max(1.0);
        let placement = match placement {
            Placement::Point { anchor, clearance: before } => {
                screen.project_on_map(anchor)?;
                let start = self.fit.room_point(screen.surface_near(anchor, None));
                let (q, clearance) = self.climb(start);
                if 2.0 * clearance < least {
                    return None;
                }
                //an anchor that does not climb stays exactly where it was, and a clearance about as before stays as it was, so a still name leaves its label untouched rather than rewritten each frame by rounding
                let anchor = if q == start {
                    anchor
                } else {
                    screen.surface_to_sphere(self.fit.plane_point(q))?
                };
                let (north, east) = screen.local_scales(anchor);
                let clearance = self.fit.half_height(clearance, box_em) / north.min(east).max(1e-9);
                Placement::Point {
                    anchor,
                    clearance: if (clearance - before).abs() <= SAME_CLEARANCE * before {
                        before
                    } else {
                        clearance
                    },
                }
            }
            Placement::Line(mut line) => {
                let mut last = None;
                let mut widest = f64::NEG_INFINITY;
                for j in 0..LINE_POINTS {
                    let p = line.points[j];
                    let q = screen.surface_near(p, last);
                    last = Some(q);
                    if j % 2 == 0 {
                        let i = j / 2;
                        let px = if screen.project_on_map(p).is_some() {
                            self.signed_clearance(q)
                        } else {
                            -1.0
                        };
                        widest = widest.max(px);
                        line.clearance[i] = px / screen.step_px(p, line.across[i]).max(1e-9);
                    }
                }
                if 2.0 * widest < least {
                    return None;
                }
                Placement::Line(line)
            }
        };
        let em = nominal_em(screen, &placement, box_em, self.fit == Fit::Circle)?;
        Some((placement, em))
    }

    //from p uphill in the room's clearance by compass search: a step tried in 8 directions, the best taken while it gains CLIMB_GAIN of the step, halved while none does, from a quarter of the clearance at p down to CLIMB_PX, within CLIMB_TRIES tries
    fn climb(&self, mut p: DVec2) -> (DVec2, f64) {
        let mut d = self.signed_clearance(p);
        let mut step = (d.abs() * 0.25).max(2.0 * CLIMB_PX);
        let compass: [DVec2; 8] = std::array::from_fn(|k| DVec2::from_angle(FRAC_PI_4 * k as f64));
        let mut tries = 0;
        while step >= CLIMB_PX && tries < CLIMB_TRIES {
            let mut best = (p, d + CLIMB_GAIN * step);
            for dir in compass {
                let q = p + dir * step;
                let dq = self.clearance_above(q, best.1);
                if dq > best.1 {
                    best = (q, dq);
                }
            }
            tries += 8;
            if best.0 != p {
                (p, d) = best;
            } else {
                step *= 0.5;
            }
        }
        (p, d)
    }

    //whether no part of the shape shows: none of its boundary lies inside the view, so the view is all in it or all out of it, and its middle is out
    fn is_empty(&self) -> bool {
        let inside = |p: DVec2| self.view.signed_clearance(p, self.fit) > 0.0;
        if self.shape.segments.iter().any(|&(a, b)| inside(a) || inside(b)) {
            return false;
        }
        !self
            .shape
            .inside(self.fit.room_point((self.view.outline.min + self.view.outline.max) * 0.5))
    }

    //the point farthest inside the room (in its squeezed plane) and that distance, by polylabel's search over the view (or, for a bounded shape, over its outline's bounds within the view): square cells, refined best potential first (the room's signed clearance is 1-Lipschitz by its measure, so no point of a cell is farther inside than its center's clearance plus the reach of its corner, Fit::corner) until none can beat the best by POLE_PRECISION_PX, none can reach enough (the best found is then returned, short of it), or MAX_CELLS are spent
    fn pole(&self, enough: f64) -> (DVec2, f64) {
        self.pole_apart(enough, &[], (POLE_PRECISION_PX, MAX_CELLS))
    }

    //the pole of the room with these holes (center, radius by the room's measure: a box room's are boxes) cut out of it, to within this precision and cell budget: the clearance searched is the least of the room's and the distance to each hole's rim, which is 1-Lipschitz too
    fn pole_apart(&self, enough: f64, holes: &[(DVec2, f64)], (precision, max_cells): (f64, usize)) -> (DVec2, f64) {
        let fit = self.fit;
        let (mut min, mut max) = (fit.room_point(self.view.outline.min), fit.room_point(self.view.outline.max));
        if self.shape.base <= 0 && !self.shape.segments.is_empty() {
            min = min.max(self.shape.min);
            max = max.min(self.shape.max).max(min);
        }
        let side = (max - min).min_element().max(1e-9);
        //the clearance at c, exact above floor (clearance_above)
        let clearance = |c: DVec2, floor: f64| {
            let d = holes.iter().fold(f64::INFINITY, |d, &(h, r)| d.min(fit.norm(c - h) - r));
            if d <= floor { d } else { self.clearance_above(c, floor).min(d) }
        };
        //a cell is queued only if it could still be taken or refined: one that would stop the search when reached (no potential past best by more than precision, nor up to enough) and could not become the best is dropped as it is measured, which leaves the search as it was
        let push = |queue: &mut BinaryHeap<Cell>, best: f64, c: DVec2, half: f64| {
            let floor = ((best + precision).max(enough) - half * fit.corner()).min(best);
            let d = clearance(c, floor);
            if d > floor {
                queue.push(Cell {
                    c,
                    half,
                    d,
                    corner: fit.corner(),
                });
            }
        };
        let center = (min + max) * 0.5;
        let mut best = Cell {
            c: center,
            half: 0.0,
            d: clearance(center, f64::NEG_INFINITY),
            corner: fit.corner(),
        };
        let mut queue = BinaryHeap::new();
        let (cols, rows) = (((max.x - min.x) / side).ceil() as usize, ((max.y - min.y) / side).ceil() as usize);
        for i in 0..cols.max(1) {
            for j in 0..rows.max(1) {
                push(&mut queue, best.d, min + DVec2::new(i as f64 + 0.5, j as f64 + 0.5) * side, side * 0.5);
            }
        }
        let mut evaluated = cols.max(1) * rows.max(1) + 1;
        while let Some(c) = queue.pop() {
            if c.d > best.d {
                best = Cell { half: 0.0, ..c };
            }
            if c.potential() - best.d <= precision || c.potential() < enough || evaluated >= max_cells {
                break;
            }
            let half = c.half / 2.0;
            for (dx, dy) in [(-1.0, -1.0), (1.0, -1.0), (-1.0, 1.0), (1.0, 1.0)] {
                push(&mut queue, best.d, c.c + DVec2::new(dx, dy) * half, half);
            }
            evaluated += 4;
        }
        (best.c, best.d)
    }

    //a straight name's fallback places should first (a point of the room's squeezed plane and its clearance there) be covered: the places it had before (each its anchor, that drawn in the squeezed plane, and its clearance in radians) that still hold in the room apart from a hole round first and every place kept before it (HOLE of its clearance in radius, by the room's measure), so a name shown at one stays put, then each the pole of the room apart from such holes (pole_apart, searched coarsely: ALTERNATE_PRECISION, ALTERNATE_CELLS), so each lies clear of the text before it; at most ALTERNATES, while they hold least across and MIN_ALTERNATE of first's clearance, each pinned to the sphere with its clearance in radians at the plane's smaller scale there (as Placement holds it, for a text of this box, em; a kept one's as it was while within SAME_CLEARANCE of that)
    fn alternates(&self, plane: &impl Plane, first: (DVec2, f64), least: f64, before: &[(DVec3, DVec2, f64)], box_em: Vec2) -> Alternates {
        let floor = (0.5 * least).max(MIN_ALTERNATE * first.1);
        let search = ((ALTERNATE_PRECISION * first.1).max(POLE_PRECISION_PX), ALTERNATE_CELLS);
        let mut holes = vec![(first.0, HOLE * first.1)];
        let mut out = Vec::new();
        let rad = |anchor: DVec3, d: f64| {
            let east = local_east(anchor);
            self.fit.half_height(d, box_em) / plane.step_px(anchor, east).min(plane.step_px(anchor, anchor.cross(east))).max(1e-9)
        };
        for &(anchor, q, was) in before.iter().take(ALTERNATES) {
            let d = holes.iter().fold(self.signed_clearance(q), |d, &(h, r)| d.min(self.fit.norm(q - h) - r));
            if d < floor {
                continue;
            }
            holes.push((q, HOLE * d));
            let c = rad(anchor, d);
            out.push((anchor, if (c - was).abs() <= SAME_CLEARANCE * was { was } else { c }));
        }
        while out.len() < ALTERNATES {
            let (q, d) = self.pole_apart(floor, &holes, search);
            if d < floor {
                break;
            }
            holes.push((q, HOLE * d));
            let Some(anchor) = plane.surface_to_sphere(self.fit.plane_point(q)) else {
                continue;
            };
            out.push((anchor, rad(anchor, d)));
        }
        out
    }

    //how far the room can reach from the pole, to the view's farthest corner, and the march's step: half the clearance, or longer to cover that reach in MAX_STATIONS
    fn reach(&self, pole: DVec2, clearance: f64) -> (f64, f64) {
        let (min, max) = (self.view.outline.min, self.view.outline.max);
        let reach = [min, max, DVec2::new(min.x, max.y), DVec2::new(max.x, min.y)]
            .iter()
            .map(|&c| (c - pole).length())
            .fold(clearance, f64::max);
        (reach, (clearance * 0.5).max(reach / MAX_STATIONS as f64))
    }

    //the curved name's bow through the pole (see place_name), profiled, and where along it a nominal name centers; None when no axis gives one
    fn best_bow(&self, pole: DVec2, clearance: f64) -> Option<(Bow, f64)> {
        let (reach, delta) = self.reach(pole, clearance);
        let mut candidates: Vec<(usize, Bow)> = (0..DIRECTIONS)
            .filter_map(|k| {
                let axis = DVec2::from_angle(PI * k as f64 / DIRECTIONS as f64);
                let stations = self.march(pole, axis, delta, clearance, reach);
                arc_along(&stations, pole, axis, delta).map(|arc| (k, arc))
            })
            .collect();
        //no text on an arc is wider than its length, so once the longest left could not beat the best even level, none can
        candidates.sort_by(|a, b| b.1.half_length.total_cmp(&a.1.half_length));
        let width = NOMINAL_BOX.x + NOMINAL_GAPS as f64 * BASE_TRACKING;
        let mut best: Option<(f64, usize, Bow, f64)> = None;
        for (k, mut arc) in candidates {
            if best.as_ref().is_some_and(|(s, ..)| 2.0 * arc.half_length / width < *s) {
                break;
            }
            self.profile(&mut arc);
            let at: [f64; CURVE_SAMPLES] = std::array::from_fn(|i| arc.sample_at(i));
            let Some(fit) = fit_profile(&at, &arc.clearance, NOMINAL_BOX, NOMINAL_GAPS, f64::INFINITY) else {
                continue;
            };
            let steep = arc.tangent_at(fit.middle()).y.abs();
            let score = fit.em * (1.0 - HORIZONTAL_BIAS * steep);
            if best.as_ref().is_none_or(|&(s, j, ..)| score > s || score == s && k < j) {
                best = Some((score, k, arc, fit.middle()));
            }
        }
        best.map(|(.., arc, middle)| (arc, middle))
    }

    //the arc pinned to the sphere, cut first to the run of it around middle that lies on the drawn map
    fn pin(&self, screen: &impl Plane, mut arc: Bow, mut middle: f64) -> Option<LabelLine> {
        for _ in 0..2 {
            let along = |j: usize| -arc.half_length + 2.0 * arc.half_length * j as f64 / (LINE_POINTS - 1) as f64;
            let points: Vec<Option<DVec3>> = (0..LINE_POINTS).map(|j| screen.surface_to_sphere(arc.point(along(j)))).collect();
            if points.iter().all(Option::is_some) {
                let points: [DVec3; LINE_POINTS] = std::array::from_fn(|j| points[j].unwrap());
                let mut across = [DVec3::ZERO; CURVE_SAMPLES];
                let mut clearance = [0.0; CURVE_SAMPLES];
                for i in 0..CURVE_SAMPLES {
                    let p = points[2 * i];
                    let ahead = points[(2 * i + 1).min(LINE_POINTS - 1)] - points[(2 * i).saturating_sub(1)];
                    across[i] = screen
                        .tangent_toward(p, arc.tangent_at(arc.sample_at(i)).perp())
                        .unwrap_or_else(|| p.cross(ahead).normalize_or_zero());
                    clearance[i] = arc.clearance[i] / screen.step_px(p, across[i]).max(1e-9);
                }
                return Some(LabelLine { points, across, clearance });
            }
            let mid = ((middle + arc.half_length) / (2.0 * arc.half_length) * (LINE_POINTS - 1) as f64).round() as usize;
            points.get(mid)?.as_ref()?;
            let first = (0..=mid).rev().take_while(|&j| points[j].is_some()).last()?;
            let last = (mid..LINE_POINTS).take_while(|&j| points[j].is_some()).last()?;
            let (from, to) = (along(first), along(last));
            if to - from <= 0.0 {
                return None;
            }
            let center = (from + to) * 0.5;
            middle -= center;
            arc = Bow {
                center: arc.point(center),
                tangent: arc.tangent_at(center),
                half_length: (to - from) * 0.5,
                ..arc
            };
            self.profile(&mut arc);
        }
        None
    }

    //the room's clearance at each of the arc's samples
    fn profile(&self, arc: &mut Bow) {
        for i in 0..CURVE_SAMPLES {
            arc.clearance[i] = self.signed_clearance(arc.point(arc.sample_at(i)));
        }
    }

    //the room's middle along the axis through origin, one station every delta (each cross-section reading only the segments whose span along the axis reaches it, bucketed per station first): the cross-section through origin takes the stretch nearest it, each later one the stretch overlapping its neighbor's the most, both ways until none does, the stretch is narrower than NECK or wider than WIDE times the clearance, the middle turns steeper than MAX_SLOPE, or the march passes reach. a section through origin already too wide marches nowhere: the axis runs across the room
    fn march(&self, origin: DVec2, axis: DVec2, delta: f64, clearance: f64, reach: f64) -> Vec<Station> {
        let (neck, wide) = (clearance * NECK, clearance * WIDE);
        let across = axis.perp();
        let n = MAX_STATIONS as i64;
        let buckets = |outline: &Outline| {
            let mut sections: Vec<Vec<u32>> = vec![Vec::new(); 2 * MAX_STATIONS + 1];
            for (i, &(a, b)) in outline.segments.iter().enumerate() {
                let (u, v) = ((a - origin).dot(axis), (b - origin).dot(axis));
                let (lo, hi) = (((u.min(v) / delta).floor() as i64).max(-n), ((u.max(v) / delta).ceil() as i64).min(n));
                for k in lo..=hi {
                    sections[(k + n) as usize].push(i as u32);
                }
            }
            sections
        };
        let (shape, view) = (buckets(&self.shape), buckets(&self.view.outline));
        let (mut a, mut b) = (Vec::new(), Vec::new());
        let mut section = |k: i64, out: &mut Vec<(f64, f64)>| {
            let o = origin + axis * (k as f64 * delta);
            self.shape.intervals(&shape[(k + n) as usize], o, across, &mut a);
            self.view.outline.intervals(&view[(k + n) as usize], o, across, &mut b);
            intersect(&a, &b, out);
        };
        let mut stretches = Vec::new();
        section(0, &mut stretches);
        let Some(&first) = stretches.iter().min_by(|a, b| distance_to(a, 0.0).total_cmp(&distance_to(b, 0.0))) else {
            return Vec::new();
        };
        let station = |x: f64, (lo, hi): (f64, f64)| Station {
            x,
            mid: (lo + hi) * 0.5,
            half: (hi - lo) * 0.5,
        };
        let mut stations = vec![station(0.0, first)];
        if stations[0].half > wide {
            return stations;
        }
        for sign in [1i64, -1] {
            let mut prev = first;
            for i in 1..=n {
                let x = (sign * i) as f64 * delta;
                if x.abs() > reach {
                    break;
                }
                section(sign * i, &mut stretches);
                let overlap = |&(lo, hi): &(f64, f64)| hi.min(prev.1) - lo.max(prev.0);
                let Some(&next) = stretches
                    .iter()
                    .filter(|s| overlap(s) > 0.0)
                    .max_by(|a, b| overlap(a).total_cmp(&overlap(b)))
                else {
                    break;
                };
                let next_station = station(x, next);
                let slope = (next_station.mid - (prev.0 + prev.1) * 0.5).abs() / delta;
                if next_station.half < neck || next_station.half > wide || slope > MAX_SLOPE {
                    break;
                }
                stations.push(next_station);
                prev = next;
            }
        }
        stations.sort_unstable_by(|a, b| a.x.total_cmp(&b.x));
        stations
    }
}

//a plane the sphere is laid on that a room is traced in: a view's screen, or the tangent plane at a shape's anchor (SpherePlane). what pinning a line traced there to the sphere reads of it
pub(crate) trait Plane {
    //the unit point drawn at the plane point q, or None where q is off what the plane shows of the sphere
    fn surface_to_sphere(&self, q: DVec2) -> Option<DVec3>;
    //the unit tangent at p whose step runs the plane's unit direction dir, or None where it foreshortens to a line
    fn tangent_toward(&self, p: DVec3, dir: DVec2) -> Option<DVec3>;
    //the plane's units per radian of surface stepped from p along the unit tangent t
    fn step_px(&self, p: DVec3, t: DVec3) -> f64;
}

impl Plane for Screen {
    fn surface_to_sphere(&self, q: DVec2) -> Option<DVec3> {
        Screen::surface_to_sphere(self, q)
    }

    fn tangent_toward(&self, p: DVec3, dir: DVec2) -> Option<DVec3> {
        Screen::tangent_toward(self, p, dir)
    }

    fn step_px(&self, p: DVec3, t: DVec3) -> f64 {
        Screen::step_px(self, p, t)
    }
}

//the tangent plane at a shape's anchor, the sphere laid on it by log_map (distances and directions from the anchor kept, x east, y north), scaled so the shape reaches PLANE_SPAN units from it: the plane a warped name's room is traced in, once, the same for every view
pub(crate) struct SpherePlane {
    center: DVec3,
    east: DVec3,
    scale: f64, //units per radian
}

impl SpherePlane {
    pub(crate) fn new(center: DVec3, boundary: &[(DVec3, DVec3)]) -> Self {
        let reach = boundary.iter().map(|&(u, _)| spherical_distance(center, u)).fold(0.0, f64::max);
        Self {
            center,
            east: local_east(center),
            scale: PLANE_SPAN / reach.max(1e-9),
        }
    }

    fn to_plane(&self, p: DVec3) -> DVec2 {
        log_map(self.center, self.east, p) * self.scale
    }

    //the plane's step for a PLANE_STEP_RAD step from p along t
    fn step(&self, p: DVec3, t: DVec3) -> DVec2 {
        self.to_plane((p + t * PLANE_STEP_RAD).normalize()) - self.to_plane(p)
    }
}

impl Plane for SpherePlane {
    fn surface_to_sphere(&self, q: DVec2) -> Option<DVec3> {
        Some(exp_map(self.center, self.east, q / self.scale))
    }

    fn tangent_toward(&self, p: DVec3, dir: DVec2) -> Option<DVec3> {
        let east = local_east(p);
        let north = p.cross(east);
        let (se, sn) = (self.step(p, east), self.step(p, north));
        let det = se.perp_dot(sn);
        if det.abs() < 1e-18 {
            return None;
        }
        (east * dir.perp_dot(sn) / det + north * se.perp_dot(dir) / det).try_normalize()
    }

    fn step_px(&self, p: DVec3, t: DVec3) -> f64 {
        self.step(p, t).length() / PLANE_STEP_RAD
    }
}

impl Room<'static> {
    //the shape's room traced in a SpherePlane: its boundary laid on the plane (each arc halved until within FLATNESS_PX of its chord there) and bounded by a square half as wide again as the shape all round, so only the shape bounds it; the shape holds the plane's far reaches when it holds the anchor's antipode
    fn on_sphere(plane: &SpherePlane, boundary: &[(DVec3, DVec3)], contains: impl Fn(DVec3) -> bool, fit: Fit) -> Option<Self> {
        let project = |p: DVec3, _: DVec2| plane.to_plane(p);
        let everywhere = (DVec2::splat(f64::NEG_INFINITY), DVec2::splat(f64::INFINITY));
        let mut segments = Vec::new();
        let mut points = Vec::new();
        for &(u, v) in boundary {
            points.clear();
            points.push(plane.to_plane(u));
            subdivide(&project, everywhere, (u, points[0]), v, &mut points);
            segments.extend(points.windows(2).map(|w| (w[0], w[1])));
        }
        let (min, max) = segments.iter().fold((DVec2::INFINITY, DVec2::NEG_INFINITY), |(lo, hi), &(a, b)| {
            (lo.min(a).min(b), hi.max(a).max(b))
        });
        if !(min.x < max.x && min.y < max.y) {
            return None;
        }
        let pad = (max - min) * 0.5;
        Some(Self {
            shape: Outline::new(squeezed(fit, segments), contains(-plane.center) as i32, fit != Fit::Circle),
            view: Cow::Owned(ViewRoom::boxed(min - pad, max + pad)),
            fit,
        })
    }
}

//where a warped name goes: fitted once to its whole shape on the surface, the same in every view, in the tangent plane at its area's anchor (its pole of inaccessibility on the sphere, clearance radians from its boundary). a straight name at the center of the largest box of its text's fit_box's shape in its room there (east and north on the plane), pinned to the sphere with its clearance in radians (as Placement holds it, for a text of this box, em); a curved one along a circular arc through the pole of its room, found as a flat curved name's is on screen (fresh_place: the march, the bow and its profile) and pinned to the sphere with its room in radians; where neither fits, at the anchor. a name at a point has its fallback places found in that plane too (Room::alternates). contains says whether a point of the sphere is in the shape
pub(crate) fn place_on_sphere(
    (anchor, clearance): (DVec3, f64),
    boundary: &[(DVec3, DVec3)],
    contains: impl Fn(DVec3) -> bool,
    curved: bool,
    box_em: Vec2,
) -> (Placement, Alternates) {
    let point = Placement::Point {
        anchor,
        clearance: Fit::Circle.half_height(clearance, box_em),
    };
    if boundary.is_empty() {
        return (point, Vec::new());
    }
    let plane = SpherePlane::new(anchor, boundary);
    let fit = if curved { Fit::Circle } else { Fit::of_text(box_em) };
    let Some(room) = Room::on_sphere(&plane, boundary, contains, fit) else {
        return (point, Vec::new());
    };
    let first = match fit {
        Fit::Circle => {
            let (pole, d) = room.pole(f64::NEG_INFINITY);
            if let Some(line) = room.best_bow(pole, d).and_then(|(bow, middle)| room.pin(&plane, bow, middle)) {
                return (Placement::Line(Box::new(line)), Vec::new());
            }
            (DVec2::ZERO, clearance * plane.scale)
        }
        Fit::Box(_) => room.pole(f64::NEG_INFINITY),
    };
    let point = match (fit, plane.surface_to_sphere(fit.plane_point(first.0))) {
        (Fit::Box(_), Some(at)) if first.1 > 0.0 => {
            let east = local_east(at);
            let px = plane.step_px(at, east).min(plane.step_px(at, at.cross(east))).max(1e-9);
            Placement::Point {
                anchor: at,
                clearance: first.1 / px,
            }
        }
        _ => point,
    };
    let alternates = room.alternates(&plane, first, 0.0, &[], box_em);
    (point, alternates)
}

//one square cell of the pole search: its center, half its side, the room's signed clearance at its center, and how far its corner reaches per half its side (Fit::corner)
struct Cell {
    c: DVec2,
    half: f64,
    d: f64,
    corner: f64,
}

impl Cell {
    fn potential(&self) -> f64 {
        self.d + self.half * self.corner
    }
}

impl PartialEq for Cell {
    fn eq(&self, other: &Self) -> bool {
        self.potential() == other.potential()
    }
}

impl Eq for Cell {}

impl PartialOrd for Cell {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Cell {
    //ties by position, so the search doesn't hang on the order cells were pushed in
    fn cmp(&self, other: &Self) -> Ordering {
        self.potential()
            .total_cmp(&other.potential())
            .then(self.c.x.total_cmp(&other.c.x))
            .then(self.c.y.total_cmp(&other.c.y))
    }
}

//segments of the plane in fit's squeezed plane
fn squeezed(fit: Fit, mut segments: Vec<(DVec2, DVec2)>) -> Vec<(DVec2, DVec2)> {
    if fit != Fit::Circle {
        for (a, b) in &mut segments {
            (*a, *b) = (fit.room_point(*a), fit.room_point(*b));
        }
    }
    segments
}

//the closed polygon through these points, as directed segments
fn closed(points: &[DVec2]) -> Vec<(DVec2, DVec2)> {
    (0..points.len()).map(|i| (points[i], points[(i + 1) % points.len()])).collect()
}

//the segments clamped onto the rect: each cut where it crosses the rect's sides' lines, so clamping each piece's ends clamps all of it, and pieces clamped to a point dropped
fn clamp_to((min, max): (DVec2, DVec2), segments: &[(DVec2, DVec2)]) -> Vec<(DVec2, DVec2)> {
    let mut out = Vec::with_capacity(segments.len());
    for &(a, b) in segments {
        let d = b - a;
        let mut cuts = [0.0; 6];
        let mut n = 1;
        for (lo, hi, from, step) in [(min.x, max.x, a.x, d.x), (min.y, max.y, a.y, d.y)] {
            for line in [lo, hi] {
                if step != 0.0 {
                    let t = (line - from) / step;
                    if t > 0.0 && t < 1.0 {
                        cuts[n] = t;
                        n += 1;
                    }
                }
            }
        }
        cuts[n] = 1.0;
        n += 1;
        cuts[..n].sort_unstable_by(f64::total_cmp);
        //the segment's own ends where the cuts start and stop, as a + (b - a) need not round back to b, which would open a gap the next segment's start does not close
        let at = |t: f64| if t >= 1.0 { b } else { a + d * t };
        for w in cuts[..n].windows(2) {
            let (p, q) = (at(w[0]).clamp(min, max), at(w[1]).clamp(min, max));
            if p != q {
                out.push((p, q));
            }
        }
    }
    out
}

//the boundary arc u -> v halved until each piece lies within FLATNESS_PX of its chord on screen, as the points after its start (at q0); project places a point, continuing from the one before. a piece lying far off the rect past one of its sides is left whole, as clamping lays it on that side wherever it runs
fn subdivide(project: &impl Fn(DVec3, DVec2) -> DVec2, rect: (DVec2, DVec2), (u, q0): (DVec3, DVec2), v: DVec3, out: &mut Vec<DVec2>) {
    fn halve(
        project: &impl Fn(DVec3, DVec2) -> DVec2,
        rect: (DVec2, DVec2),
        (u, q0): (DVec3, DVec2),
        (v, q1): (DVec3, DVec2),
        depth: u32,
        out: &mut Vec<DVec2>,
    ) {
        let m = (u + v).normalize(); //the arc's middle, as it is under a half turn
        let qm = project(m, q0);
        let margin = (q1 - q0).length() + FLATNESS_PX;
        let beyond = |f: &dyn Fn(DVec2) -> bool| f(q0) && f(q1) && f(qm);
        let far = beyond(&|q| q.x < rect.0.x - margin)
            || beyond(&|q| q.x > rect.1.x + margin)
            || beyond(&|q| q.y < rect.0.y - margin)
            || beyond(&|q| q.y > rect.1.y + margin);
        if depth < MAX_HALVINGS && !far && (qm - (q0 + q1) * 0.5).length() > FLATNESS_PX {
            halve(project, rect, (u, q0), (m, qm), depth + 1, out);
            halve(project, rect, (m, qm), (v, q1), depth + 1, out);
        } else {
            out.push(q1);
        }
    }
    let q1 = project(v, q0);
    halve(project, rect, (u, q0), (v, q1), 0, out);
}

//the shape's boundary on the globe, or on the azimuthal map with its center for eye and the cosine of its radius for horizon, as one closed chain (see Room): each arc cut where it crosses the horizon, its pieces in front projected, its pieces behind replaced by a route at radius round the disk turning as they turn about the eye, and a piece's end joined radially to the route where the point it ends at falls on the other side of the horizon from the piece
fn globe_chain(screen: &Screen, boundary: &[(DVec3, DVec3)], eye: DVec3, horizon: f64, radius: f64, rect: (DVec2, DVec2)) -> Vec<(DVec2, DVec2)> {
    let project = |p: DVec3, _: DVec2| screen.surface_near(p, None);
    let around = |p: DVec3| screen.surface_near(p, None).normalize_or(DVec2::X) * radius;
    let mut chain = Vec::new();
    let mut path: Vec<DVec2> = Vec::new();
    for &(u, v) in boundary {
        let theta = spherical_distance(u, v);
        let Some(w) = (v - u * u.dot(v)).try_normalize() else { continue };
        let at = |t: f64| {
            if t <= 0.0 {
                u
            } else if t >= theta {
                v
            } else {
                (u * t.cos() + w * t.sin()).normalize()
            }
        };
        let (a, b) = (u.dot(eye), w.dot(eye));
        let amp = a.hypot(b);
        let mut cuts = vec![0.0, theta];
        if amp > horizon.abs() {
            let (phi, spread) = (b.atan2(a), (horizon / amp).acos());
            for t in [phi - spread, phi + spread] {
                let t = t.rem_euclid(TAU);
                if t > 0.0 && t < theta {
                    cuts.push(t);
                }
            }
        }
        cuts.sort_unstable_by(f64::total_cmp);
        for w in cuts.windows(2) {
            let (t0, t1) = (w[0], w[1]);
            let (p0, p1) = (at(t0), at(t1));
            //an end on the horizon counts as in front, a vertex by its own side of it
            let front = |p: DVec3, t: f64| (t > 0.0 && t < theta) || p.dot(eye) >= horizon;
            let (f0, f1) = (front(p0, t0), front(p1, t1));
            path.clear();
            if at((t0 + t1) * 0.5).dot(eye) >= horizon {
                if !f0 {
                    path.push(around(p0));
                }
                let q0 = project(p0, DVec2::ZERO);
                path.push(q0);
                subdivide(&project, rect, (p0, q0), p1, &mut path);
                if !f1 {
                    path.push(around(p1));
                }
            } else {
                if f0 {
                    path.push(project(p0, DVec2::ZERO));
                }
                route_behind(&around, (t0, p0), (t1, p1), &at, &mut path);
                if f1 {
                    path.push(project(p1, DVec2::ZERO));
                }
            }
            chain.extend(path.windows(2).map(|w| (w[0], w[1])));
        }
    }
    chain
}

//the route round the disk for the boundary behind the globe from t0 to t1: the points around places, at least every MAX_HIDDEN_STEP of arc and every MAX_HIDDEN_TURN of turn, so the route turns as far round as the arc does
fn route_behind(around: &impl Fn(DVec3) -> DVec2, (t0, p0): (f64, DVec3), (t1, p1): (f64, DVec3), at: &impl Fn(f64) -> DVec3, out: &mut Vec<DVec2>) {
    fn step(
        around: &impl Fn(DVec3) -> DVec2,
        at: &impl Fn(f64) -> DVec3,
        (t0, a): (f64, DVec2),
        (t1, b): (f64, DVec2),
        depth: u32,
        out: &mut Vec<DVec2>,
    ) {
        if depth < 16 && (t1 - t0 > MAX_HIDDEN_STEP || a.perp_dot(b).atan2(a.dot(b)).abs() > MAX_HIDDEN_TURN) {
            let tm = (t0 + t1) * 0.5;
            let m = around(at(tm));
            step(around, at, (t0, a), (tm, m), depth + 1, out);
            step(around, at, (tm, m), (t1, b), depth + 1, out);
        } else {
            out.push(b);
        }
    }
    let a = around(p0);
    out.push(a);
    step(around, at, (t0, a), (t1, around(p1)), 0, out);
}

//the shape's boundary on the flat map as one closed chain (see Room): each arc projected from its start's copy nearest the rect's middle, unwrapped along it and held within a pixel past the map's top and bottom, then laid in every copy that reaches the rect (with one more on either side where the chain crosses the copies' seam). an arc crossing the copies' seam ends in the next copy along from where the arc after it starts, so the chain runs on through the copies, and its loose ends past the rect's sides are joined over the top
fn flat_chain(screen: &Screen, boundary: &[(DVec3, DVec3)], period: f64, y_limit: f64, rect: (DVec2, DVec2)) -> Vec<(DVec2, DVec2)> {
    let hold = |q: DVec2| DVec2::new(q.x, q.y.clamp(-y_limit - 1.0, y_limit + 1.0));
    let project = |p: DVec3, prev: DVec2| hold(screen.surface_near(p, Some(prev)));
    let middle = DVec2::new((rect.0.x + rect.1.x) * 0.5, 0.0);
    let mut base = Vec::new();
    let mut seams: Vec<(DVec2, i64)> = Vec::new();
    let mut path = Vec::new();
    let mut last = None; //the arc before's end and its copy nearest the middle, which an arc going on from it starts at
    for &(u, v) in boundary {
        if spherical_distance(u, v) <= 0.0 {
            continue;
        }
        let q0 = match last {
            Some((end, q)) if end == u => q,
            _ => project(u, middle),
        };
        path.clear();
        path.push(q0);
        subdivide(&project, rect, (u, q0), v, &mut path);
        base.extend(path.windows(2).map(|w| (w[0], w[1])));
        let end = *path.last().unwrap();
        let q1 = project(v, middle);
        let shift = ((end.x - q1.x) / period).round() as i64;
        if shift != 0 {
            seams.push((end, shift));
        }
        last = Some((v, q1));
    }
    let Some((lo, hi)) = base
        .iter()
        .flat_map(|&(a, b)| [a.x, b.x])
        .fold(None, |r: Option<(f64, f64)>, x| Some(r.map_or((x, x), |(lo, hi)| (lo.min(x), hi.max(x)))))
    else {
        return Vec::new();
    };
    //a closed chain needs only the copies that reach the rect, as one clamped onto a side of it winds round no point in it; one running on through the copies its neighbors on either side too
    let reach = if seams.is_empty() { 0 } else { 1 };
    let (k0, k1) = (
        ((rect.0.x - hi) / period).ceil() as i64 - reach,
        ((rect.1.x - lo) / period).floor() as i64 + reach,
    );
    let mut chain = Vec::with_capacity(base.len() * (k1 - k0 + 1).max(0) as usize);
    for k in k0..=k1 {
        let shift = DVec2::new(k as f64 * period, 0.0);
        chain.extend(base.iter().map(|&(a, b)| (a + shift, b + shift)));
    }
    let top = rect.1.y + (rect.1.y - rect.0.y) + 1.0;
    let hub = DVec2::new(middle.x, top);
    for (end, shift) in seams {
        let (last, first) = if shift > 0 { (k1, k0) } else { (k0, k1) };
        let loose_end = end + DVec2::new(last as f64 * period, 0.0);
        let loose_start = end + DVec2::new((first - shift) as f64 * period, 0.0);
        chain.push((loose_end, DVec2::new(loose_end.x, top)));
        chain.push((DVec2::new(loose_end.x, top), hub));
        chain.push((hub, DVec2::new(loose_start.x, top)));
        chain.push((DVec2::new(loose_start.x, top), loose_start));
    }
    chain
}

//one cross-section of the march: where along the axis, the middle of the room across it there, and half the room's width
#[derive(Clone, Copy, Debug)]
struct Station {
    x: f64,
    mid: f64,
    half: f64,
}

fn distance_to(&(lo, hi): &(f64, f64), y: f64) -> f64 {
    if y < lo {
        lo - y
    } else if y > hi {
        y - hi
    } else {
        0.0
    }
}

//a circular arc in the surface plane, a bow for a name to be written along: its middle point, the unit tangent there, its curvature (positive bending left), its half length, and its clearance profile, one sample every 2 × half_length / (CURVE_SAMPLES - 1) from -half_length to half_length
#[derive(Clone, Copy, Debug)]
struct Bow {
    center: DVec2,
    tangent: DVec2,
    curvature: f64,
    half_length: f64,
    clearance: [f64; CURVE_SAMPLES],
}

impl Bow {
    fn point(&self, s: f64) -> DVec2 {
        let (k, n) = (self.curvature, self.tangent.perp());
        let turn = k * s;
        if turn.abs() < 1e-9 {
            return self.center + self.tangent * s + n * (turn * s * 0.5);
        }
        self.center + self.tangent * (turn.sin() / k) + n * ((1.0 - turn.cos()) / k)
    }

    fn tangent_at(&self, s: f64) -> DVec2 {
        DVec2::from_angle(self.curvature * s).rotate(self.tangent)
    }

    fn sample_at(&self, i: usize) -> f64 {
        -self.half_length + 2.0 * self.half_length * i as f64 / (CURVE_SAMPLES - 1) as f64
    }
}

//the arc along the stations, unprofiled: the parabola y = a + b x + c x² across the axis fitted through their middles, weighted by their width squared, then the circle through its points at both ends and the middle of the marched span, its bend held to MAX_BEND, reaching OVERSHOOT past the span
fn arc_along(stations: &[Station], origin: DVec2, axis: DVec2, delta: f64) -> Option<Bow> {
    let (first, last) = (stations.first()?, stations.last()?);
    let (a, b, c) = fit_parabola(stations);
    let across = axis.perp();
    let at = |x: f64| origin + axis * x + across * (a + b * x + c * x * x);
    let (start, center, end) = (at(first.x), at((first.x + last.x) * 0.5), at(last.x));
    let (s, e) = (start - center, end - center);
    let d = 2.0 * s.perp_dot(e);
    let (tangent, mut curvature) = if d.abs() > 1e-9 * s.length_squared().max(e.length_squared()) {
        let o = DVec2::new(
            s.length_squared() * e.y - e.length_squared() * s.y,
            e.length_squared() * s.x - s.length_squared() * e.x,
        ) / d;
        let t = (-o).perp().try_normalize()?;
        let t = if t.dot(end - start) < 0.0 { -t } else { t };
        (t, t.perp_dot(o).signum() / o.length())
    } else {
        ((end - start).try_normalize().unwrap_or(axis), 0.0)
    };
    let half_length = s.length().max(e.length()) * OVERSHOOT + delta * 0.5;
    if curvature.abs() * 2.0 * half_length > MAX_BEND {
        curvature = curvature.signum() * MAX_BEND / (2.0 * half_length);
    }
    Some(Bow {
        center,
        tangent,
        curvature,
        half_length,
        clearance: [0.0; CURVE_SAMPLES],
    })
}

//(a, b, c) of the parabola y = a + b x + c x² nearest the stations' middles by least squares, each weighted by its width squared; a line through fewer than three stations, a level line through one
fn fit_parabola(stations: &[Station]) -> (f64, f64, f64) {
    let weight = |s: &Station| (s.half * s.half).max(1e-18);
    if stations.len() < 3 {
        let (w0, w1): (f64, f64) = (weight(&stations[0]), stations.get(1).map_or(0.0, weight));
        if stations.len() == 1 || (stations[1].x - stations[0].x).abs() < 1e-15 {
            return ((stations[0].mid * w0 + stations.get(1).map_or(0.0, |s| s.mid) * w1) / (w0 + w1), 0.0, 0.0);
        }
        let b = (stations[1].mid - stations[0].mid) / (stations[1].x - stations[0].x);
        return (stations[0].mid - b * stations[0].x, b, 0.0);
    }
    //the normal equations, scaled by the span so their entries stay near 1
    let scale = stations.iter().map(|s| s.x.abs()).fold(0.0, f64::max).max(1e-15);
    let mut m = [[0.0; 3]; 3];
    let mut r = [0.0; 3];
    for s in stations {
        let (w, x) = (weight(s), s.x / scale);
        let powers = [1.0, x, x * x];
        for i in 0..3 {
            for j in 0..3 {
                m[i][j] += w * powers[i] * powers[j];
            }
            r[i] += w * powers[i] * s.mid;
        }
    }
    let Some([a, b, c]) = solve3(m, r) else {
        let w: f64 = stations.iter().map(weight).sum();
        return (stations.iter().map(|s| s.mid * weight(s)).sum::<f64>() / w, 0.0, 0.0);
    };
    (a, b / scale, c / (scale * scale))
}

//m x = r by Cramer's rule; None when m is near singular
fn solve3(m: [[f64; 3]; 3], r: [f64; 3]) -> Option<[f64; 3]> {
    let det = |m: [[f64; 3]; 3]| {
        m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
            + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
    };
    let d = det(m);
    let size = m.iter().flatten().map(|v| v.abs()).fold(0.0, f64::max);
    if d.abs() <= 1e-12 * size * size * size {
        return None;
    }
    let mut out = [0.0; 3];
    for (k, o) in out.iter_mut().enumerate() {
        let mut mk = m;
        for i in 0..3 {
            mk[i][k] = r[i];
        }
        *o = det(mk) / d;
    }
    Some(out)
}

//where d falls along a polyline of at least two points, given the ascending distance along it to each (along picks that out of a point): the segment from the kth point holding it and how far along that segment, held to the line's ends
pub(crate) fn segment_at<T>(points: &[T], along: impl Fn(&T) -> f64, d: f64) -> (usize, f64) {
    let k = points.partition_point(|p| along(p) <= d).clamp(1, points.len() - 1) - 1;
    let (a, b) = (along(&points[k]), along(&points[k + 1]));
    (k, if b > a { ((d - a) / (b - a)).clamp(0.0, 1.0) } else { 0.0 })
}

//the profile's value at x, straight between its samples and level past its ends
fn interpolate(at: &[f64], values: &[f64], x: f64) -> f64 {
    let (k, t) = segment_at(at, |&a| a, x);
    values[k] + (values[k + 1] - values[k]) * t
}

//where along a profiled line a text sits: the stretch it fills (from and to, in the profile's distances), its em size (in the same units) and its extra letter spacing, em per gap between characters
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Stretch {
    pub from: f64,
    pub to: f64,
    pub em: f64,
    pub tracking: f64,
}

impl Stretch {
    pub(crate) fn middle(&self) -> f64 {
        (self.from + self.to) * 0.5
    }
}

//the largest text of this box (em: its advance width and line height) with gaps gaps between characters that a line holds, given its room (the clearance on each side, negative off the shape) at ascending distances at along it: each stretch between two samples holds the text where its height fits BAND of the room on each side and its width (each gap BASE_TRACKING em wide) fits the length, up to max_em. the text's size and place blend those of every stretch holding at least FIT_BLEND of the largest, each weighted by its length and by how far past that share it is, so they shift smoothly as the room changes rather than jumping between near-equal stretches; it is spaced out over the room around that place where its height fits (the profile taken as straight between samples), up to MAX_TRACKING per gap. None when the room is nowhere positive
pub(crate) fn fit_profile(at: &[f64], room: &[f64], size: DVec2, gaps: usize, max_em: f64) -> Option<Stretch> {
    let n = at.len().min(room.len());
    if n == 0 {
        return None;
    }
    let width = size.x + gaps as f64 * BASE_TRACKING;
    let mut stretches = Vec::new();
    for i in 0..n {
        let mut least = f64::INFINITY;
        for j in i..n {
            least = least.min(room[j]);
            if least <= 0.0 {
                break;
            }
            let em = (2.0 * least * BAND / size.y.max(1e-9)).min((at[j] - at[i]) / width.max(1e-9)).min(max_em);
            if em > 0.0 {
                stretches.push((i, j, em));
            }
        }
    }
    let largest = stretches.iter().map(|s| s.2).fold(0.0, f64::max);
    if largest <= 0.0 {
        return None;
    }
    let floor = largest * FIT_BLEND;
    let (mut total, mut middle, mut em) = (0.0, 0.0, 0.0);
    for &(i, j, e) in stretches.iter().filter(|s| s.2 > floor) {
        let w = (e - floor) / (largest - floor) * (at[j] - at[i]);
        total += w;
        middle += w * (at[i] + at[j]) * 0.5;
        em += w * e;
    }
    if total <= 0.0 {
        return None;
    }
    //the blend of sizes each held to max_em can round past it
    let (middle, em) = (middle / total, (em / total).min(max_em));
    let need = em * size.y / (2.0 * BAND);
    //how far the room around the middle holds the text's height one way (step 1 ahead, -1 back)
    let reach = |step: isize| {
        let mut k = at[..n].partition_point(|&a| a <= middle) as isize - if step > 0 { 0 } else { 1 };
        let (mut from, mut room_from) = (middle, interpolate(&at[..n], &room[..n], middle));
        while k >= 0 && (k as usize) < n {
            let (a, r) = (at[k as usize], room[k as usize]);
            if r < need {
                let t = if room_from > r {
                    ((room_from - need) / (room_from - r)).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                return (from + (a - from) * t - middle).abs();
            }
            (from, room_from) = (a, r);
            k += step;
        }
        (from - middle).abs()
    };
    let usable = (2.0 * reach(-1).min(reach(1))).clamp(em * width, em * (size.x + gaps as f64 * MAX_TRACKING));
    let tracking = if gaps == 0 {
        0.0
    } else {
        ((usable / em - size.x) / gaps as f64).clamp(BASE_TRACKING, MAX_TRACKING)
    };
    Some(Stretch {
        from: middle - usable * 0.5,
        to: middle + usable * 0.5,
        em,
        tracking,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        Projection, View, Viewport,
        map::{Area, AreaId, Edge, EdgeId, Map, MapBuilder, Vertex, VertexId},
        sphere::primitives::{lat_lon_to_unit, slerp},
    };
    use crate::{
        map::{Rect, ScreenPos},
        pick::rect_size,
        sphere::primitives::{dvec, to_point},
    };

    const SIZE: DVec2 = DVec2::new(400.0, 300.0);

    fn deg(lat: f64, lon: f64) -> DVec3 {
        lat_lon_to_unit(lat.to_radians(), lon.to_radians())
    }

    //one area per ring of (lat, lon) corners, each wound with its interior on the left
    fn map_of(rings: &[Vec<(f64, f64)>]) -> Map {
        let mut b = MapBuilder::default();
        for (q, ring) in rings.iter().enumerate() {
            let base = b.vertices.len() as u32;
            for &(lat, lon) in ring {
                b.vertices.push(Vertex {
                    pos: to_point(deg(lat, lon)),
                    tag: b.vertices.len() as u64,
                });
            }
            let e = b.edges.len() as u32;
            let n = ring.len() as u32;
            for k in 0..n {
                b.edges.push(Edge {
                    v0: VertexId(base + k),
                    v1: VertexId(base + (k + 1) % n),
                    tag: b.edges.len() as u64,
                });
            }
            b.areas.push(Area {
                cycles: vec![(e..e + n).map(|i| (EdgeId(i), false)).collect()],
                tag: q as u64,
                id: None,
            });
        }
        b.build()
    }

    //a box from (lat0, lon0) to (lat1, lon1), counter-clockwise seen from outside, its sides cut every few degrees so they follow the parallels and meridians
    fn boxed(lat0: f64, lat1: f64, lon0: f64, lon1: f64) -> Vec<(f64, f64)> {
        let steps = |a: f64, b: f64| ((b - a).abs() / 4.0).ceil().max(1.0) as usize;
        let mut ring = Vec::new();
        let (nx, ny) = (steps(lon0, lon1), steps(lat0, lat1));
        ring.extend((0..nx).map(|k| (lat0, lon0 + (lon1 - lon0) * k as f64 / nx as f64)));
        ring.extend((0..ny).map(|k| (lat0 + (lat1 - lat0) * k as f64 / ny as f64, lon1)));
        ring.extend((0..nx).map(|k| (lat1, lon1 - (lon1 - lon0) * k as f64 / nx as f64)));
        ring.extend((0..ny).map(|k| (lat1 - (lat1 - lat0) * k as f64 / ny as f64, lon0)));
        ring
    }

    //an arch: a band bent over the north, its feet down at the equator, thicker at the top than at its feet, as a list of corners around it
    fn arch() -> Vec<(f64, f64)> {
        arch_of(12)
    }

    //the arch with pieces corners along each of its sides, end to end
    fn arch_of(pieces: usize) -> Vec<(f64, f64)> {
        let mut ring = Vec::new();
        for k in 0..=pieces {
            let a = PI * k as f64 / pieces as f64;
            ring.push((30.0 * a.sin(), -36.0 * a.cos()));
        }
        for k in (0..=pieces).rev() {
            let a = PI * k as f64 / pieces as f64;
            ring.push((24.0 * a.sin(), -32.0 * a.cos()));
        }
        ring.reverse();
        ring
    }

    //a view of SIZE centered on (lat, lon) showing span radians of latitude
    fn screen(view: View, lat: f64, lon: f64, span: f64) -> Screen {
        let mut viewport = Viewport { view, ..Viewport::default() };
        viewport.set_anchor(lat.to_radians(), lon.to_radians(), span);
        viewport.clamp(SIZE.x / SIZE.y);
        let rect = Rect::new(ScreenPos::new(0.0, 0.0), SIZE.x as f32, SIZE.y as f32);
        Screen::new(rect_size(rect) * 0.5, rect, &viewport).unwrap()
    }

    fn contains<'a>(map: &'a Map, members: &'a [AreaId]) -> impl Fn(DVec3) -> bool + 'a {
        move |p| map.region_contains(members, p)
    }

    //a text box (em) the tests' straight names are fitted by
    const TEXT: Vec2 = Vec2::new(4.0, 1.2);

    //the room of these areas measured by fit
    fn room_by(s: &Screen, map: &Map, members: &[AreaId], fit: Fit) -> Room<'static> {
        let view = ViewRoom::new(s, SIZE).unwrap();
        let shape = Room::new(s, &view, &map.region_boundary(members), contains(map, members), fit).shape;
        Room {
            shape,
            view: Cow::Owned(view),
            fit,
        }
    }

    fn room(s: &Screen, map: &Map, members: &[AreaId]) -> Room<'static> {
        room_by(s, map, members, Fit::Circle)
    }

    //place_name's placement alone, without its fallbacks
    fn place_name(
        screen: &Screen,
        view: &ViewRoom,
        boundary: &[(DVec3, DVec3)],
        contains: impl Fn(DVec3) -> bool,
        curved: bool,
        least_px: f32,
        previous: Option<(Placement, bool)>,
    ) -> Option<Placement> {
        super::place_name(screen, view, boundary, contains, curved, least_px, previous, None, TEXT).map(|(p, _)| p)
    }

    //likewise place_on_sphere's
    fn place_on_sphere((anchor, clearance): (DVec3, f64), boundary: &[(DVec3, DVec3)], contains: impl Fn(DVec3) -> bool, curved: bool) -> Placement {
        super::place_on_sphere((anchor, clearance), boundary, contains, curved, TEXT).0
    }

    fn line(s: &Screen, map: &Map, members: &[AreaId]) -> LabelLine {
        match place_name(
            s,
            &ViewRoom::new(s, SIZE).unwrap(),
            &map.region_boundary(members),
            contains(map, members),
            true,
            1.0,
            None,
        ) {
            Some(Placement::Line(line)) => *line,
            other => panic!("no line: {other:?}"),
        }
    }

    //where a point of the sphere draws, logical pixels, y down
    fn at(s: &Screen, p: DVec3) -> DVec2 {
        s.project_on_map(p).unwrap()
    }

    //the room holds exactly the shape's points on the drawn map, whatever the view leaves off: a shape cut by the screen's edge, across the flat map's seam, round a pole, over the globe's limb and round the point facing away from the eye
    #[test]
    fn the_room_holds_what_the_view_shows_of_the_shape() {
        let cap: Vec<(f64, f64)> = (0..24).map(|k| (70.0, 15.0 * k as f64)).collect();
        let cases = [
            (screen(View::Flat(Projection::Equirectangular), 10.0, -20.0, 0.8), arch()),
            (
                screen(View::Flat(Projection::Equirectangular), 0.0, 180.0, 0.8),
                boxed(-10.0, 10.0, 160.0, 200.0),
            ),
            (screen(View::Flat(Projection::Mercator), 60.0, 0.0, 1.0), cap.clone()),
            (
                screen(View::Flat(Projection::Equirectangular), 0.0, 150.0, 3.2),
                boxed(-10.0, 10.0, 160.0, 200.0),
            ),
            (screen(View::Flat(Projection::Equirectangular), 0.0, 150.0, 3.2), cap.clone()),
            (screen(View::Globe, 0.0, 0.0, 2.0), boxed(-20.0, 20.0, 50.0, 140.0)),
            (screen(View::Globe, 0.0, 0.0, 2.0), boxed(-60.0, 60.0, 30.0, 330.0)),
            (screen(View::Globe, 60.0, 0.0, 2.0), cap),
        ];
        for (n, (s, ring)) in cases.iter().enumerate() {
            let map = map_of(std::slice::from_ref(ring));
            let members = [AreaId(0)];
            let room = room(s, &map, &members);
            let (mut inside, mut outside) = (0, 0);
            for i in 0..80 {
                for j in 0..60 {
                    let px = DVec2::new(i as f64 + 0.5, j as f64 + 0.5) * 5.0;
                    let q = s.screen_to_surface(px);
                    let d = room.signed_clearance(q);
                    if d.abs() < 1.0 {
                        continue;
                    }
                    let truth = s.surface_to_sphere(q).is_some_and(|p| map.region_contains(&members, p));
                    assert_eq!(d > 0.0, truth, "case {n}, at {px}: clearance {d}");
                    if truth { inside += 1 } else { outside += 1 }
                }
            }
            assert!(inside > 20 && outside > 20, "case {n}: {inside} inside, {outside} outside");
        }
    }

    //an outline gives every point the winding and clearance a scan over all its segments does: one of many segments through its grid, a small one in its single cell, and either by distance or (a box room's, in its squeezed plane) by the greater axis's
    #[test]
    fn the_outline_grid_answers_as_every_segment_would() {
        let s = screen(View::Flat(Projection::Equirectangular), 15.0, 0.0, 1.2);
        for fit in [Fit::Circle, Fit::Box(3.0)] {
            let fine = room_by(&s, &map_of(&[arch_of(60)]), &[AreaId(0)], fit).shape;
            assert!(fine.segments.len() > SMALL_OUTLINE && fine.cols > 4 && fine.rows > 4);
            let small = room_by(&s, &map_of(&[arch()]), &[AreaId(0)], fit).shape;
            assert!(small.segments.len() <= SMALL_OUTLINE && small.cols == 1 && small.rows == 1);
            for outline in [fine, small] {
                answers_as_every_segment_would(&s, &outline, fit);
            }
        }
    }

    fn answers_as_every_segment_would(s: &Screen, outline: &Outline, fit: Fit) {
        let winding = |p: DVec2| {
            let mut w = 0;
            for &(a, b) in &outline.segments {
                let left = (b - a).perp_dot(p - a);
                if a.y <= p.y {
                    if b.y > p.y && left > 0.0 {
                        w += 1;
                    }
                } else if b.y <= p.y && left < 0.0 {
                    w -= 1;
                }
            }
            w
        };
        let distance = |p: DVec2| {
            outline
                .segments
                .iter()
                .map(|&(a, b)| {
                    if fit != Fit::Circle {
                        return chebyshev_to_segment(p, a, b);
                    }
                    let ab = b - a;
                    (p - (a + ab * ((p - a).dot(ab) / ab.length_squared()).clamp(0.0, 1.0))).length()
                })
                .fold(f64::INFINITY, f64::min)
        };
        let (mut inside, mut outside) = (0, 0);
        for i in 0..60 {
            for j in 0..45 {
                let p = fit.room_point(s.screen_to_surface(DVec2::new(i as f64 * 6.7 + 0.13, j as f64 * 6.7 + 0.07)));
                let w = winding(p);
                assert_eq!(outline.winding(p), w, "winding at {p}");
                let d = if outline.base + w > 0 { distance(p) } else { -distance(p) };
                assert!(
                    (outline.signed_clearance(p) - d).abs() < 1e-9,
                    "clearance at {p}: {} vs {d}",
                    outline.signed_clearance(p)
                );
                if d > 0.0 { inside += 1 } else { outside += 1 }
            }
        }
        assert!(inside > 100 && outside > 100, "{inside} inside, {outside} outside");
    }

    //a point on the level line through a vertex of the room's outline, as the pole search's first cells are when the view is centered on a latitude the boundary has vertices at, is in the room just where the shape shows: the outline closes exactly there, also where the screen's edge cuts it, so no crossing goes uncanceled
    #[test]
    fn the_room_holds_the_shape_on_its_vertices_level_lines() {
        let mut rings = Vec::new();
        for i in 0..7 {
            for j in 0..10 {
                let (lat, lon) = (-35.0 + 10.0 * i as f64, -50.0 + 10.0 * j as f64);
                rings.push(boxed(lat, lat + 10.0, lon, lon + 10.0));
            }
        }
        let map = map_of(&rings);
        let mut checked = 0;
        for view in [View::Globe, View::Flat(Projection::Equirectangular), View::Flat(Projection::Mercator)] {
            for span in [0.8, 1.6, 3.2] {
                let s = screen(view, 25.0, -10.0, span);
                for a in 0..rings.len() as u32 {
                    let members = [AreaId(a)];
                    let room = room(&s, &map, &members);
                    let mut levels: Vec<f64> = room.shape.segments.iter().flat_map(|&(p, q)| [p.y, q.y]).collect();
                    levels.sort_unstable_by(f64::total_cmp);
                    levels.dedup();
                    for &y in &levels {
                        for i in 0..40 {
                            let x = room.view.rect.0.x + (room.view.rect.1.x - room.view.rect.0.x) * (i as f64 + 0.5) / 40.0;
                            let q = DVec2::new(x, y);
                            let d = room.shape.signed_clearance(q);
                            let Some(p) = s.surface_to_sphere(q) else { continue };
                            if d.abs() < 1.0 || s.project_on_map(p).is_none() {
                                continue;
                            }
                            assert_eq!(
                                d > 0.0,
                                map.region_contains(&members, p),
                                "{view:?} span {span}, area {a}, at {q}: clearance {d}"
                            );
                            checked += 1;
                        }
                    }
                }
            }
        }
        assert!(checked > 10_000, "{checked} points checked");
    }

    //the view's clearance read off its shape is its outline's inside it, and outside no farther, with the same sign: on the globe's disk cut by the screen's edges and on the flat map's band
    #[test]
    fn the_view_clearance_matches_its_outline() {
        let screens = [
            screen(View::Globe, 0.0, 0.0, 2.0),
            screen(View::Globe, 30.0, 40.0, 0.7),
            screen(View::Flat(Projection::Equirectangular), 80.0, 0.0, 1.0),
            screen(View::Flat(Projection::Mercator), 10.0, 0.0, 1.0),
        ];
        for (n, s) in screens.iter().enumerate() {
            let view = ViewRoom::new(s, SIZE).unwrap();
            let (mut inside, mut outside) = (0, 0);
            for i in -10..70 {
                for j in -10..55 {
                    let p = s.screen_to_surface(DVec2::new(i as f64 * 6.7 + 0.13, j as f64 * 6.7 + 0.07));
                    let (shaped, traced) = (view.signed_clearance(p, Fit::Circle), view.outline.signed_clearance(p));
                    if traced > 0.0 {
                        assert!((shaped - traced).abs() < 1e-9, "screen {n} at {p}: {shaped} vs {traced}");
                        inside += 1;
                    } else {
                        assert!(shaped <= 1e-9 && shaped >= traced - 1e-9, "screen {n} at {p}: {shaped} vs {traced}");
                        outside += 1;
                    }
                }
            }
            assert!(inside > 100 && outside > 100, "screen {n}: {inside} inside, {outside} outside");
        }
    }

    //the Chebyshev distance to a segment is the least, over the points along it, of the greater axis's distance
    #[test]
    fn the_chebyshev_distance_to_a_segment_is_its_least_along_it() {
        let mut seed = 1u64;
        let mut next = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 11) as f64 / (1u64 << 53) as f64 * 20.0 - 10.0
        };
        for _ in 0..500 {
            let (p, a, b) = (DVec2::new(next(), next()), DVec2::new(next(), next()), DVec2::new(next(), next()));
            let brute = (0..=10_000)
                .map(|k| (a + (b - a) * (k as f64 / 10_000.0) - p).abs().max_element())
                .fold(f64::INFINITY, f64::min);
            let d = chebyshev_to_segment(p, a, b);
            assert!(d <= brute + 1e-12 && d >= brute - 1e-2, "{p} to {a}-{b}: {d} vs {brute}");
        }
        assert_eq!(
            chebyshev_to_segment(DVec2::ZERO, DVec2::new(1.0, 2.0), DVec2::new(1.0, 2.0)),
            2.0,
            "a point"
        );
    }

    //a box room's view clearance at a point inside the view is the half height of the largest box of its aspect round the point inside the view's outline (on the disk a hair short of it, as it reads the disk's inscribed circle), and outside it is not positive
    #[test]
    fn the_view_box_clearance_holds_the_largest_box() {
        let screens = [
            screen(View::Globe, 0.0, 0.0, 2.0),
            screen(View::Flat(Projection::Equirectangular), 80.0, 0.0, 1.0),
        ];
        for (n, s) in screens.iter().enumerate() {
            let view = ViewRoom::new(s, SIZE).unwrap();
            for aspect in [3.0, 0.5] {
                let fit = Fit::Box(aspect);
                let fits = |p: DVec2, h: f64| {
                    [(-1.0, -1.0), (1.0, -1.0), (-1.0, 1.0), (1.0, 1.0)]
                        .iter()
                        .all(|&(x, y)| view.outline.signed_clearance(p + DVec2::new(x * aspect * h, y * h)) >= -1e-9)
                };
                let mut inside = 0;
                for i in -10..70 {
                    for j in -10..55 {
                        let p = s.screen_to_surface(DVec2::new(i as f64 * 6.7 + 0.13, j as f64 * 6.7 + 0.07));
                        let h = view.signed_clearance(fit.room_point(p), fit);
                        if view.outline.signed_clearance(p) > 0.0 {
                            assert!(
                                h > 0.0 && fits(p, h * 0.999) && !fits(p, h * 1.01 + 0.05),
                                "screen {n}, aspect {aspect}, at {p}: {h}"
                            );
                            inside += 1;
                        } else {
                            assert!(h <= 1e-9, "screen {n}, aspect {aspect}, at {p}: {h} outside");
                        }
                    }
                }
                assert!(inside > 100, "screen {n}: {inside} inside");
            }
        }
    }

    //a straight name in a long, thin box fills its height, centered in it, its text's box far larger than the circle the box holds would allow
    #[test]
    fn a_straight_name_fills_a_long_box() {
        let map = map_of(&[boxed(-3.0, 3.0, -20.0, 20.0)]);
        let s = screen(View::Flat(Projection::Equirectangular), 0.0, 0.0, 0.9);
        let members = [AreaId(0)];
        let placed = place_name(
            &s,
            &ViewRoom::new(&s, SIZE).unwrap(),
            &map.region_boundary(&members),
            contains(&map, &members),
            false,
            1.0,
            None,
        );
        let Some(Placement::Point { anchor, clearance }) = placed else {
            panic!("a point: {placed:?}")
        };
        let half = 3f64.to_radians();
        assert!((clearance - half).abs() < 0.05 * half, "half the box's height: {clearance} vs {half}");
        assert!(clearance > 2.0 * Fit::Circle.half_height(half, TEXT), "far larger than in the circle");
        assert!(spherical_distance(anchor, deg(0.0, 0.0)) < 1f64.to_radians(), "centered");
    }

    //a long, thin box takes a level line along its length, inside it and centered, its room about the box's half height where it is widest and gone past its ends
    #[test]
    fn a_long_box_takes_a_level_line_along_it() {
        let map = map_of(&[boxed(-3.0, 3.0, -20.0, 20.0)]);
        let s = screen(View::Flat(Projection::Equirectangular), 0.0, 0.0, 0.9);
        let line = line(&s, &map, &[AreaId(0)]);
        let (first, last) = (at(&s, line.points[0]), at(&s, line.points[LINE_POINTS - 1]));
        assert!(
            (first.y - last.y).abs() < 1.0 && (last.x - first.x).abs() > 0.0,
            "level: {first} to {last}"
        );
        let middle = at(&s, line.middle());
        assert!((middle - SIZE * 0.5).length() < 3.0, "centered: {middle}");
        assert!(spherical_distance(line.points[0], line.points[LINE_POINTS - 1]) > 36f64.to_radians());
        let room = line.clearance[CURVE_SAMPLES / 2];
        assert!((room - 3f64.to_radians()).abs() < 0.2f64.to_radians(), "{}", room.to_degrees());
        assert!(
            line.clearance[0] < 0.0 && line.clearance[CURVE_SAMPLES - 1] < 0.0,
            "the profile overshoots the ends"
        );
    }

    //a straight name's fallback places, found when asked for, lie in its area, each clear of a hole round its own place and the ones before it, smaller than its own but not by more than MIN_ALTERNATE, at most ALTERNATES of them; a curved name along a line has none, and a name kept without a search keeps the ones it had
    #[test]
    fn a_straight_name_falls_back_to_places_apart_from_its_own() {
        let map = map_of(&[boxed(-10.0, 10.0, -20.0, 20.0)]);
        let members = [AreaId(0)];
        let s = screen(View::Flat(Projection::Equirectangular), 0.0, 0.0, 1.2);
        let view = ViewRoom::new(&s, SIZE).unwrap();
        let boundary = map.region_boundary(&members);
        let place = |curved, previous, fallbacks| {
            super::place_name(&s, &view, &boundary, contains(&map, &members), curved, 4.0, previous, fallbacks, TEXT).unwrap()
        };
        assert_eq!(place(false, None, None).1, None, "none unless asked for");
        let (own, alternates) = place(false, None, Some(&[]));
        let Placement::Point { anchor, clearance } = own else {
            panic!("a point")
        };
        let alternates = alternates.expect("found with the search");
        assert!(!alternates.is_empty() && alternates.len() <= ALTERNATES, "{alternates:?}");
        let mut before = vec![(anchor, clearance)];
        for &(p, c) in &alternates {
            assert_eq!(map.area_at(to_point(p), 1e-7), Some(AreaId(0)), "inside");
            assert!(c < clearance && c >= MIN_ALTERNATE * clearance * 0.99, "{c} of {clearance}");
            for &(q, d) in &before {
                assert!(spherical_distance(p, q) >= HOLE * d * 0.99, "clear of the place before");
            }
            before.push((p, c));
        }
        assert_eq!(place(false, Some((own.clone(), false)), Some(&[])).1, None, "kept, so it keeps its own");
        let nudged: Vec<_> = before[1..].iter().map(|&(p, c)| (slerp(p, anchor, 1e-3), c)).collect();
        let (_, again) = place(false, Some((own.clone(), true)), Some(&nudged));
        assert_eq!(
            again.unwrap()[..nudged.len()],
            nudged[..],
            "the places it had still hold, so it keeps them"
        );
        let (line, alternates) = place(true, None, Some(&[]));
        assert!(matches!(line, Placement::Line(_)) && alternates == Some(Vec::new()));
    }

    //a warped straight name falls back to places on the surface likewise, found in the plane at its anchor
    #[test]
    fn a_warped_straight_name_falls_back_to_places_on_the_surface() {
        let map = map_of(&[boxed(-10.0, 10.0, -20.0, 20.0)]);
        let a = map.area_anchor(AreaId(0));
        let (point, alternates) = super::place_on_sphere(
            (dvec(a.pos), a.clearance),
            &map.region_boundary(&[AreaId(0)]),
            contains(&map, &[AreaId(0)]),
            false,
            TEXT,
        );
        let Placement::Point { anchor, clearance } = point else {
            panic!("a point")
        };
        assert_eq!(map.area_at(to_point(anchor), 1e-7), Some(AreaId(0)));
        assert!(
            clearance > Fit::Circle.half_height(a.clearance, TEXT),
            "a box fits a wide area better than a circle"
        );
        assert!(!alternates.is_empty());
        for &(p, c) in &alternates {
            assert_eq!(map.area_at(to_point(p), 1e-7), Some(AreaId(0)));
            assert!(spherical_distance(p, dvec(a.pos)) >= HOLE * a.clearance);
            assert!(c < a.clearance && c > 0.0);
            assert!(
                map.area_at(to_point(exp_map(p, local_east(p), DVec2::new(0.9 * c, 0.0))), 1e-7) == Some(AreaId(0)),
                "its clearance holds"
            );
        }
    }

    //a window of a line keeps its room within that share of the line's run inside the shape and none past it
    #[test]
    fn a_window_keeps_the_room_within_its_share_of_the_run() {
        let room = [-1.0, 2.0, 3.0, 4.0, 5.0, 6.0, -1.0];
        assert_eq!(windowed(&room, (0.0, 1.0)), room);
        assert_eq!(windowed(&room, (0.0, 0.5)), [-1.0, 2.0, 3.0, 4.0, -1.0, -1.0, -1.0]);
        assert_eq!(windowed(&room, (0.6, 1.0)), [-1.0, -1.0, -1.0, 4.0, 5.0, 6.0, -1.0]);
        assert_eq!(windowed(&[-1.0; 3], (0.0, 0.5)), [-1.0; 3]);
    }

    //a tall box reads up or down it, as no level line fits text half as large
    #[test]
    fn a_tall_box_takes_a_steep_line() {
        let map = map_of(&[boxed(-20.0, 20.0, -3.0, 3.0)]);
        let s = screen(View::Flat(Projection::Equirectangular), 0.0, 0.0, 0.9);
        let line = line(&s, &map, &[AreaId(0)]);
        let (first, last) = (at(&s, line.points[0]), at(&s, line.points[LINE_POINTS - 1]));
        assert!((first.x - last.x).abs() < 1.0, "upright: {first} to {last}");
    }

    //an arch over the north bends with it on screen, its middle above its ends, and stays inside it wherever its room is positive
    #[test]
    fn an_arch_takes_a_bent_line_inside_it() {
        let map = map_of(&[arch()]);
        let s = screen(View::Flat(Projection::Equirectangular), 15.0, 0.0, 1.2);
        let line = line(&s, &map, &[AreaId(0)]);
        let (first, middle, last) = (at(&s, line.points[0]), at(&s, line.middle()), at(&s, line.points[LINE_POINTS - 1]));
        assert!(middle.y < first.y.min(last.y) - 20.0, "bends over: {first} {middle} {last}");
        let inside = (0..CURVE_SAMPLES).filter(|&i| line.clearance[i] > 0.0).count();
        assert!(inside > CURVE_SAMPLES * 3 / 4, "{inside}");
        for i in (0..CURVE_SAMPLES).filter(|&i| line.clearance[i] > 1e-3) {
            assert_eq!(
                map.area_at(to_point(line.points[2 * i]), 1e-7),
                Some(AreaId(0)),
                "sample {i} is inside the arch"
            );
        }
    }

    //traced on the sphere, the arch takes a line bent over inside it, the same as a view would find facing it, its room in radians of surface: about the arch's half width at its middle. a straight name takes the center of the largest box of its text's shape inside the arch
    #[test]
    fn an_arch_traced_on_the_sphere_takes_a_bent_line_inside_it() {
        let map = map_of(&[arch()]);
        let a = map.area_anchor(AreaId(0));
        let boundary = map.region_boundary(&[AreaId(0)]);
        let Placement::Line(line) = place_on_sphere((dvec(a.pos), a.clearance), &boundary, contains(&map, &[AreaId(0)]), true) else {
            panic!("no line")
        };
        let lat = |p: DVec3| p.y.asin().to_degrees();
        let (first, middle, last) = (lat(line.points[0]), lat(line.middle()), lat(line.points[LINE_POINTS - 1]));
        assert!(middle > first.max(last) + 10.0, "bends over: {first} {middle} {last}");
        for i in (0..CURVE_SAMPLES).filter(|&i| line.clearance[i] > 1e-4) {
            assert_eq!(
                map.area_at(to_point(line.points[2 * i]), 1e-7),
                Some(AreaId(0)),
                "sample {i} is inside the arch"
            );
        }
        let half_width = 3f64.to_radians();
        let room = line.clearance[CURVE_SAMPLES / 2];
        assert!(
            (room - half_width).abs() < 0.3 * half_width,
            "{room} radians either side, about {half_width}"
        );
        let length: f64 = line.points.windows(2).map(|w| spherical_distance(w[0], w[1])).sum();
        assert!(length > 40f64.to_radians(), "along the arch: {length}");
        let Placement::Point { anchor, clearance } = place_on_sphere((dvec(a.pos), a.clearance), &boundary, contains(&map, &[AreaId(0)]), false)
        else {
            panic!("a point")
        };
        let fit = fit_box(TEXT);
        assert!(clearance > 0.0);
        for (x, y) in [(-1.0, -1.0), (1.0, -1.0), (-1.0, 1.0), (1.0, 1.0)] {
            let corner = exp_map(anchor, local_east(anchor), DVec2::new(x * fit.x / fit.y, y) * clearance * 0.95);
            assert_eq!(
                map.area_at(to_point(corner), 1e-7),
                Some(AreaId(0)),
                "the box's corner ({x}, {y}) is inside the arch"
            );
        }
    }

    //two boxes side by side make one long room, whose line runs across their shared border, longer than either's own
    #[test]
    fn a_group_line_runs_across_its_members() {
        let map = map_of(&[boxed(-4.0, 4.0, -24.0, 0.0), boxed(-4.0, 4.0, 0.0, 24.0)]);
        let s = screen(View::Flat(Projection::Equirectangular), 0.0, 0.0, 0.9);
        let length = |l: &LabelLine| spherical_distance(l.points[0], l.points[LINE_POINTS - 1]);
        let pair = line(&s, &map, &[AreaId(0), AreaId(1)]);
        assert!(length(&line(&s, &map, &[AreaId(0)])) < length(&pair) * 0.7);
        assert!(pair.points[0].z * pair.points[LINE_POINTS - 1].z < 0.0, "across the border");
    }

    //the search skips only axes too short to win, so it picks the bow profiling every axis would, on rooms long, tall, round, bent and lobed
    #[test]
    fn the_pruned_search_picks_the_bow_every_axis_would() {
        let blob = |lat: f64, lon: f64, size: f64, lobes: f64, turn: f64| -> Vec<(f64, f64)> {
            (0..48)
                .map(|k| {
                    let a = 2.0 * PI * k as f64 / 48.0;
                    let r = size * (1.0 + 0.45 * (lobes * a + turn).cos() + 0.2 * (3.0 * a).sin());
                    (lat + r * a.sin(), lon + r * a.cos() * 1.6)
                })
                .collect()
        };
        let shapes = [
            boxed(-4.0, 4.0, -30.0, 30.0),
            boxed(-25.0, 25.0, -3.0, 3.0),
            boxed(-5.0, 5.0, -7.0, 7.0),
            arch(),
            blob(0.0, 0.0, 6.0, 2.0, 0.7),
            blob(0.0, 0.0, 5.0, 3.0, 1.9),
            blob(0.0, 0.0, 7.0, 1.0, 0.3),
        ];
        let s = screen(View::Flat(Projection::Equirectangular), 10.0, 0.0, 1.3);
        for (n, shape) in shapes.into_iter().enumerate() {
            let map = map_of(&[shape]);
            let room = room(&s, &map, &[AreaId(0)]);
            let (pole, clearance) = room.pole(f64::NEG_INFINITY);
            let pruned = room.best_bow(pole, clearance).map(|(bow, _)| bow);
            let (reach, delta) = room.reach(pole, clearance);
            let mut best: Option<(f64, Bow)> = None;
            for k in 0..DIRECTIONS {
                let axis = DVec2::from_angle(PI * k as f64 / DIRECTIONS as f64);
                let Some(mut bow) = arc_along(&room.march(pole, axis, delta, clearance, reach), pole, axis, delta) else {
                    continue;
                };
                room.profile(&mut bow);
                let at: [f64; CURVE_SAMPLES] = std::array::from_fn(|i| bow.sample_at(i));
                let Some(fit) = fit_profile(&at, &bow.clearance, NOMINAL_BOX, NOMINAL_GAPS, f64::INFINITY) else {
                    continue;
                };
                let score = fit.em * (1.0 - HORIZONTAL_BIAS * bow.tangent_at(fit.middle()).y.abs());
                if best.as_ref().is_none_or(|(s, _)| score > *s) {
                    best = Some((score, bow));
                }
            }
            let every = best.map(|(_, bow)| bow);
            assert!(pruned.is_some(), "shape {n} takes a bow");
            let same = |a: &Bow, b: &Bow| a.center == b.center && a.tangent == b.tangent && a.half_length == b.half_length;
            assert!(same(pruned.as_ref().unwrap(), every.as_ref().unwrap()), "shape {n}");
        }
    }

    //a text fills the stretch of the profile where its height fits: a short name spreads out to MAX_TRACKING and centers, a long one tracks less; one longer than the room fits smaller; a cap holds the size to it
    #[test]
    fn a_fit_fills_the_profile_up_to_its_tracking() {
        let at: Vec<f64> = (0..CURVE_SAMPLES).map(|i| i as f64 * 10.0).collect();
        let room: Vec<f64> = (0..CURVE_SAMPLES).map(|i| if (2..=30).contains(&i) { 20.0 } else { -5.0 }).collect();
        let short = fit_profile(&at, &room, DVec2::new(1.5, 1.2), 2, f64::INFINITY).unwrap();
        assert_eq!(short.tracking, MAX_TRACKING);
        let band = 2.0 * 20.0 * BAND / 1.2;
        assert!((short.em - band).abs() < band * 0.05, "height-bound: {} vs {band}", short.em);
        assert!((short.middle() - 160.0).abs() < 1e-9, "centered");
        let long = fit_profile(&at, &room, DVec2::new(8.0, 1.2), 12, f64::INFINITY).unwrap();
        assert!(long.tracking < short.tracking && long.tracking >= BASE_TRACKING);
        assert!(
            (8.0 + 12.0 * long.tracking) * long.em <= 280.0 + 2.0 * 10.0,
            "fits the room's length, to within the sample past each end it reaches toward"
        );
        let huge = fit_profile(&at, &room, DVec2::new(60.0, 1.2), 0, f64::INFINITY).unwrap();
        assert!(huge.em < short.em / 2.0, "length-bound");
        let capped = fit_profile(&at, &room, DVec2::new(1.5, 1.2), 2, 10.0).unwrap().em;
        assert!(capped <= 10.0 && capped > 9.9, "capped: {capped}");
    }

    //a small change in the room moves the fitted text a little: two near-equal plateaus trading places shift its middle by a fraction of a sample, where picking the best stretch would jump it to the other plateau
    #[test]
    fn a_fit_moves_a_little_as_its_room_changes_a_little() {
        let at: Vec<f64> = (0..CURVE_SAMPLES).map(|i| i as f64 * 10.0).collect();
        let room = |right: f64| -> Vec<f64> {
            (0..CURVE_SAMPLES)
                .map(|i| match i {
                    2..=14 => 20.0,
                    18..=30 => right,
                    15..=17 => 4.0,
                    _ => -5.0,
                })
                .collect()
        };
        let size = DVec2::new(3.0, 1.2);
        //the right plateau about 3% lower: where a pick among the stretches within 3% of the largest would leave it in or out
        let fits: Vec<Stretch> = [0.968, 0.97, 0.972]
            .iter()
            .map(|&r| fit_profile(&at, &room(20.0 * r), size, 3, f64::INFINITY).unwrap())
            .collect();
        for w in fits.windows(2) {
            assert!((w[1].middle() - w[0].middle()).abs() < 5.0, "{} to {}", w[0].middle(), w[1].middle());
            assert!((w[1].em - w[0].em).abs() < 0.05 * w[0].em, "{} to {}", w[0].em, w[1].em);
        }
    }

    //a name placed in one view keeps its place on the map as the view pans along a long box, whose middle is about as roomy all along; a previous place far poorer than a fresh one gives way to it, and without a search is kept while it still fits
    #[test]
    fn a_name_keeps_its_place_until_a_much_better_one_shows() {
        let map = map_of(&[boxed(-3.0, 3.0, -30.0, 30.0)]);
        let members = [AreaId(0)];
        let boundary = map.region_boundary(&members);
        let place = |s: &Screen, previous: Option<Placement>, search: bool| {
            place_name(
                s,
                &ViewRoom::new(s, SIZE).unwrap(),
                &boundary,
                contains(&map, &members),
                false,
                1.0,
                previous.map(|p| (p, search)),
            )
            .expect("the box shows")
        };
        let anchor = |p: &Placement| match p {
            Placement::Point { anchor, .. } => *anchor,
            Placement::Line(_) => panic!("a straight name takes a point"),
        };
        let view = |lon: f64| screen(View::Flat(Projection::Equirectangular), 0.0, lon, 0.6);
        let first = place(&view(0.0), None, true);
        //a small box wholly in view keeps its name's placement as it was, to the bit, as the view pans: nothing to rewrite
        let small = map_of(&[boxed(-4.0, 4.0, -6.0, 6.0)]);
        let small_boundary = small.region_boundary(&members);
        let small_place = |s: &Screen, previous: Option<Placement>| {
            place_name(
                s,
                &ViewRoom::new(s, SIZE).unwrap(),
                &small_boundary,
                contains(&small, &members),
                false,
                1.0,
                previous.map(|p| (p, false)),
            )
            .expect("the box shows")
        };
        let still = small_place(&view(0.0), None);
        for step in 1..=10 {
            assert_eq!(
                small_place(&view(step as f64 * 0.3), Some(still.clone())),
                still,
                "untouched at step {step}"
            );
        }
        let mut kept = first.clone();
        for step in 1..=10 {
            let s = view(step as f64 * 0.5);
            kept = place(&s, Some(kept), true);
            assert!(
                spherical_distance(anchor(&kept), anchor(&first)) < 0.05f64.to_radians(),
                "kept at step {step}"
            );
        }
        //a group of a small box and a far roomier one: a name in the small one gives way to the large one, unless it does not search
        let map = map_of(&[boxed(-2.0, 2.0, -20.0, -16.0), boxed(-8.0, 8.0, 0.0, 16.0)]);
        let members = [AreaId(0), AreaId(1)];
        let boundary = map.region_boundary(&members);
        let s = screen(View::Flat(Projection::Equirectangular), 0.0, -2.0, 0.6);
        let place = |previous: Option<Placement>, search: bool| {
            place_name(
                &s,
                &ViewRoom::new(&s, SIZE).unwrap(),
                &boundary,
                contains(&map, &members),
                false,
                1.0,
                previous.map(|p| (p, search)),
            )
            .expect("the boxes show")
        };
        let small = Placement::Point {
            anchor: deg(0.0, -18.0),
            clearance: 2f64.to_radians(),
        };
        let searched = anchor(&place(Some(small.clone()), true));
        assert_eq!(map.area_at(to_point(searched), 1e-7), Some(AreaId(1)), "into the roomier box");
        let unsearched = anchor(&place(Some(small), false));
        assert!(spherical_distance(unsearched, deg(0.0, -18.0)) < 0.2f64.to_radians(), "kept where it was");
    }

    //a cap wholly behind the globe, off the view's rect, or too small on screen for the name's least size, is passed over before it is traced
    #[test]
    fn caps_that_cannot_show_are_passed_over() {
        let globe = screen(View::Globe, 0.0, 0.0, 2.0);
        let cap = |lat, lon, radius: f64| (deg(lat, lon), radius.to_radians());
        assert!(may_show(&globe, cap(0.0, 0.0, 5.0), 6.0));
        assert!(!may_show(&globe, cap(0.0, 180.0, 20.0), 6.0), "behind the globe");
        assert!(may_show(&globe, cap(0.0, 120.0, 90.0), 6.0), "reaching round the limb");
        assert!(!may_show(&globe, cap(0.0, 0.0, 0.01), 6.0), "too small");
        let near = screen(View::Globe, 0.0, 0.0, 0.3);
        assert!(!may_show(&near, cap(0.0, 40.0, 5.0), 6.0), "in front of the globe, off the rect's side");
        assert!(!may_show(&near, cap(40.0, 0.0, 5.0), 6.0), "in front of the globe, above the rect");
        assert!(may_show(&near, cap(0.0, 40.0, 40.0), 6.0), "reaching into the rect");
        let flat = screen(View::Flat(Projection::Mercator), 0.0, 0.0, 1.0);
        assert!(may_show(&flat, cap(0.0, 10.0, 5.0), 6.0) && !may_show(&flat, cap(0.0, 0.0, 0.01), 6.0));
        assert!(!may_show(&flat, cap(0.0, 170.0, 5.0), 6.0), "off the rect's side");
        assert!(!may_show(&flat, cap(60.0, 0.0, 5.0), 6.0), "above the rect");
        assert!(may_show(&flat, cap(0.0, 170.0, 150.0), 6.0), "reaching round into the rect");
        assert!(may_show(&flat, cap(85.0, 180.0, 70.0), 6.0), "round the pole, every longitude");
        let wide = screen(View::Flat(Projection::Equirectangular), 0.0, 170.0, 1.0);
        assert!(may_show(&wide, cap(0.0, -175.0, 5.0), 6.0), "across the antimeridian");
    }

    //a name goes where its shape lies in the view: in the part in front of the globe's limb, in the part of a large shape on screen, held from the view's edges; a shape off screen or behind the globe has none
    #[test]
    fn a_name_goes_where_its_shape_shows() {
        let map = map_of(&[boxed(-10.0, 10.0, 40.0, 140.0), boxed(-40.0, 40.0, -80.0, 80.0)]);
        let point = |s: &Screen, a: u32| match place_name(
            s,
            &ViewRoom::new(s, SIZE).unwrap(),
            &map.region_boundary(&[AreaId(a)]),
            contains(&map, &[AreaId(a)]),
            false,
            1.0,
            None,
        ) {
            Some(Placement::Point { anchor, clearance }) => Some((anchor, clearance)),
            None => None,
            other => panic!("{other:?}"),
        };
        let globe = screen(View::Globe, 0.0, 0.0, 2.0);
        let (anchor, _) = point(&globe, 0).expect("its front part shows");
        let (_, lon) = crate::sphere::primitives::unit_to_lat_lon(anchor);
        assert!(lon.to_degrees() > 40.0 && lon.to_degrees() < 85.0, "in front: {}", lon.to_degrees());
        assert!(point(&screen(View::Globe, 0.0, -100.0, 2.0), 0).is_none(), "behind the globe");
        assert!(
            point(&screen(View::Flat(Projection::Equirectangular), 0.0, -100.0, 0.5), 0).is_none(),
            "off screen"
        );
        let zoomed = screen(View::Flat(Projection::Equirectangular), 30.0, 60.0, 0.3);
        let (anchor, clearance) = point(&zoomed, 1).expect("the part on screen");
        let c = at(&zoomed, anchor);
        let px = clearance * zoomed.local_scales(anchor).0.min(zoomed.local_scales(anchor).1);
        assert!(
            c.x - px > -1.0 && c.x + px < SIZE.x + 1.0 && c.y - px > -1.0 && c.y + px < SIZE.y + 1.0,
            "within the view: {c} ± {px}"
        );
        assert!(px > 30.0, "filling the corner of the shape on screen: {px}");
    }
}
