use crate::{Color, Labels, MapMode, Markers, Point};
use slotmap::new_key_type;

pub const EDGE_STYLE: LineStyle = LineStyle::solid(Color::rgb(0.78, 0.84, 0.92), 1.0); //MapMode's default style for every border class
pub const HIDDEN: LineStyle = LineStyle::solid(Color::rgba(0.0, 0.0, 0.0, 0.0), 0.0); //an edge whose class is hidden: zero alpha, so the vertex shader collapses it
pub const DEFAULT_PATTERN_PERIOD_PX: f32 = 10.0;

//the map scales a marker or label shows at, in radians of surface per logical pixel at it (the larger of the view's two local scales there, by which warped text sizes too): shown while min <= scale < max, so a finer scale (zoomed in) is a smaller one. as a web map's zoom levels, it holds whatever the window's size, a larger window showing the same detail over more of the map. each view applies it in its placement: an item outside it is hidden there as one covered is, a marker so also unpicked, and a label attached to a marker hidden with it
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

    //shown zoomed in, while the scale is finer than max
    pub const fn finer_than(max: f64) -> Self {
        Self { min: 0.0, max }
    }

    //shown zoomed out, while the scale is min or coarser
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

//how a line draws: color, width in logical pixels (see MapView::set_pixels_per_point), and an optional dash pattern. the width stays constant on screen at any zoom; joins and caps are round
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LineStyle {
    pub color: Color,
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

//a dash pattern in logical pixels, measured at the view center: the pattern follows the line's arc length on the sphere, so it keeps its phase while panning and stretches where the projection does (toward the Mercator poles, the globe's limb). the dash ends are square
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Dash {
    pub on_px: f32,
    pub off_px: f32,
}

//a pattern drawn over an area's fill in a second color, to mark territory that is occupied, contested or claimed while keeping its own color. every pattern lies in one coordinate system on the surface shared by every area, so the marks of neighboring areas run on across their borders: the stripes follow rhumb lines on a bearing of 45° (straight diagonals on the Mercator map; they spiral into the poles, where they fade to their mean color), spaced about MapMode::set_pattern_period apart on screen at any zoom
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Pattern {
    Stripes,     //"/": north-east to south-west, half the period wide
    BackStripes, //"\": north-west to south-east, half the period wide
    Crosshatch,  //both diagonals, a quarter of the period wide each
    Dots,        //dots half the period across, the period apart along both diagonals
}

//an area's pattern and the color its marks draw in (rgba, over the area's own color, which may be transparent)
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
    //an icon's handle in a renderer's icon atlas (bruhl_wgpu's Bruhl::add_icon). generational, so the id of a removed icon never names a later one
    pub struct IconId;
    //a font's handle on a renderer (bruhl_wgpu's Bruhl::add_font)
    pub struct FontId;
}

//what one view draws this frame (bruhl_wgpu's MapView::prepare): the mode, the marker and label sets in draw order (by z first, then a later set over an earlier one; see Label), and its ephemeral world-space overlays, interaction feedback (hover highlights, ghost geometry) tessellated fresh each frame, never retained, and drawn over everything else. the view's pick then sees this mode's edges and these marker sets in this order
#[derive(Clone, Copy)]
pub struct ViewContent<'a> {
    pub mode: &'a MapMode,
    pub markers: &'a [&'a Markers],
    pub labels: &'a [&'a Labels],
    pub lines: &'a [OverlayLine],
    pub points: &'a [OverlayPoint],
}

impl<'a> ViewContent<'a> {
    //the mode alone, with no sets or overlays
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

//one polyline overlay in world space, great-circle arcs through its points in one style, its dash running on unbroken across them as a path's does (see Markers::add_path); the renderer tessellates and projects it for the active view each frame. fewer than two points draw nothing, and two consecutive points with no arc between them (the same point, or opposite ones) are skipped
#[derive(Clone, Debug)]
pub struct OverlayLine {
    pub points: Vec<Point>,
    pub style: LineStyle,
}

//one sprite overlay in world space, drawn for one frame
#[derive(Clone, Copy, Debug)]
pub struct OverlayPoint {
    pub pos: Point,
    pub color: Color,
    pub radius_px: f32,
}
