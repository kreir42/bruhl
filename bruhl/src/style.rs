use crate::{Color, Labels, MapMode, Markers, Point};
use slotmap::new_key_type;

pub const EDGE_STYLE: LineStyle = LineStyle::solid(Color::rgb(0.78, 0.84, 0.92), 1.0); //MapMode's default style for every border class
pub const HIDDEN: LineStyle = LineStyle::solid(Color::rgba(0.0, 0.0, 0.0, 0.0), 0.0); //an edge whose class is hidden: zero alpha, so the vertex shader collapses it
pub const DEFAULT_PATTERN_PERIOD_PX: f32 = 10.0;

///The map scales a marker or label shows at, in radians of surface per logical pixel where it shows: shown while min <= scale < max, so zoomed in is a smaller scale. Like a web map's zoom levels, it holds whatever the window's size. An item outside its range is hidden, and not picked, as one covered is.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScaleRange {
    pub min: f64,
    pub max: f64,
}

impl ScaleRange {
    pub const ALL: Self = Self {
        min: 0.0,
        max: f64::INFINITY,
    };

    pub const fn new(min: f64, max: f64) -> Self {
        Self { min, max }
    }

    ///Shown zoomed in, while the scale is finer than max.
    pub const fn finer_than(max: f64) -> Self {
        Self { min: 0.0, max }
    }

    ///Shown zoomed out, while the scale is min or coarser.
    pub const fn coarser_than(min: f64) -> Self {
        Self { min, max: f64::INFINITY }
    }

    pub fn contains(&self, rad_per_px: f64) -> bool {
        self.min <= rad_per_px && rad_per_px < self.max
    }

    #[doc(hidden)]
    pub fn is_all(&self) -> bool {
        self.min <= 0.0 && self.max == f64::INFINITY
    }
}

impl Default for ScaleRange {
    fn default() -> Self {
        Self::ALL
    }
}

///How a line draws, the same width on screen at any zoom, with round joins and caps.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LineStyle {
    pub color: Color,
    ///Logical pixels.
    pub width_px: f32,
    pub dash: Option<Dash>,
}

impl LineStyle {
    pub const fn solid(color: Color, width_px: f32) -> Self {
        Self { color, width_px, dash: None }
    }

    //whether a line with this style covers any pixel: zero alpha collapses its quad in the vertex shader, zero width scales its coverage to nothing
    #[doc(hidden)]
    pub fn shows(&self) -> bool {
        self.color.alpha() > 0.0 && self.width_px > 0.0
    }

    pub const fn dashed(color: Color, width_px: f32, dash: Dash) -> Self {
        Self {
            color,
            width_px,
            dash: Some(dash),
        }
    }
}

///A dash pattern in logical pixels at the view's center, with square dash ends. It follows the line's length on the sphere, so it keeps its phase while panning and stretches where the projection does (toward the Mercator poles, the globe's limb).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Dash {
    pub on_px: f32,
    pub off_px: f32,
}

///A pattern drawn over an area's fill in a second color, to mark territory that is occupied, contested or claimed while keeping its own color. The marks of neighboring areas run on across their borders, spaced about MapMode::set_pattern_period apart on screen at any zoom. The stripes follow rhumb lines on a bearing of 45° (straight diagonals on the Mercator map), fading to their mean color as they spiral into the poles.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Pattern {
    ///`/`, north-east to south-west, half the period wide.
    Stripes,
    ///`\`, north-west to south-east, half the period wide.
    BackStripes,
    ///Both diagonals, a quarter of the period wide each.
    Crosshatch,
    ///Dots half the period across, the period apart along both diagonals.
    Dots,
}

///An area's pattern and the color its marks draw in over the area's fill.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AreaPattern {
    pub pattern: Pattern,
    pub color: Color,
}

impl AreaPattern {
    pub const fn new(pattern: Pattern, color: Color) -> Self {
        Self { pattern, color }
    }
}

new_key_type! {
    ///An icon's handle in a renderer's icon atlas (bruhl_wgpu's Bruhl::add_icon). Generational, so the id of a removed icon never names a later one.
    pub struct IconId;
    ///A font's handle on a renderer (bruhl_wgpu's Bruhl::add_font).
    pub struct FontId;
}

///What one view draws this frame (bruhl_wgpu's MapView::prepare), and so what its pick sees.
#[derive(Clone, Copy)]
pub struct ViewContent<'a> {
    pub mode: &'a MapMode,
    ///In draw order within each z: a later set over an earlier one.
    pub markers: &'a [&'a Markers],
    ///As markers.
    pub labels: &'a [&'a Labels],
    ///This frame's overlays (a hover highlight, an editor's ghost geometry), drawn over everything else.
    pub lines: &'a [OverlayLine],
    ///As lines.
    pub points: &'a [OverlayPoint],
}

impl<'a> ViewContent<'a> {
    ///The mode alone, with no sets or overlays.
    pub fn new(mode: &'a MapMode) -> Self {
        Self {
            mode,
            markers: &[],
            labels: &[],
            lines: &[],
            points: &[],
        }
    }
}

///A polyline drawn for one frame over everything else, as a path draws (Markers::add_path).
#[derive(Clone, Debug)]
pub struct OverlayLine {
    pub points: Vec<Point>,
    pub style: LineStyle,
}

///A disk drawn for one frame over everything else.
#[derive(Clone, Copy, Debug)]
pub struct OverlayPoint {
    pub pos: Point,
    pub color: Color,
    ///Logical pixels.
    pub radius_px: f32,
}
