pub mod picker;

pub const DEFAULT_SNAP_RADIUS_RAD: f64 = 0.0025; //default snap tolerance
pub const DEFAULT_SNAP_RADIUS_PX: f64 = 8.0; //pixel-based snap tolerance (egui points); the effective radius is max() of this (converted to radians) and the radian one

pub use bruhl::{SphereHit, Viewport, cursor_to_surface, pixel_radius_to_rad};
pub use picker::SnapTarget;
