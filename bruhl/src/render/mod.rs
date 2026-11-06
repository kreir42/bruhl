pub mod arcs;
pub mod background;
pub(crate) mod buffer;
pub mod camera;
pub mod faces;
pub mod flat;
pub mod globe;
pub mod graticule;
pub(crate) mod renderer;
pub mod vertices;
pub mod viewport;

pub use arcs::OverlayArc;
pub use background::{BackgroundFrame, DecodedImage};
pub use camera::{Camera, MAX_DISTANCE, MIN_DISTANCE, PITCH_LIMIT};
pub use flat::{Camera2D, Projection, ProjectionParams, View, mercator_max_lat};
pub use renderer::{Bruhl, MapMode, MapView, Overlays};
pub use vertices::{OverlayPoint, Point};
pub use viewport::Viewport;

const PLACEHOLDER_COLOR: [f32; 4] = [0.0, 0.0, 0.0, 0.0]; //placeholder written into tessellated geometry; each MapView overwrites it before upload, so it never reaches the GPU

pub(crate) type ColorSpan = (u64, usize, usize); //(feature tag, start, len) into a tessellated vertex/instance list, so a MapView can recolour one feature's range without re-tessellating

//internal to Bruhl/MapView; not part of the public surface
pub(crate) use arcs::{ArcLayer, ArcProgram};
pub(crate) use background::{BackgroundLayer, BackgroundProgram};
pub(crate) use faces::{FacesLayer, FacesProgram};
pub(crate) use globe::{GlobeLayer, GlobeProgram, default_light_dir};
pub(crate) use graticule::{GraticuleLayer, GraticuleProgram};
pub(crate) use vertices::{VertexLayer, VertexProgram};

#[cfg(test)]
mod offscreen;
#[cfg(test)]
mod projection_parity;

//validation of every WGSL shader: parse + type-check with the same naga that wgpu uses, so syntax and type errors are caught on cargo test
#[cfg(test)]
mod shader_tests {
    use naga::valid::{Capabilities, ValidationFlags, Validator};
    use std::sync::{Mutex, MutexGuard};

    static GPU_LOCK: Mutex<()> = Mutex::new(());

    //hold this for as long as a test has a wgpu device: software GL drivers crash on concurrent contexts. a panicking test poisons nothing that matters
    pub(crate) fn lock_gpu() -> MutexGuard<'static, ()> {
        GPU_LOCK.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    pub(crate) fn validate(name: &str, src: &str) {
        let module = naga::front::wgsl::parse_str(src).unwrap_or_else(|e| panic!("{name} failed to parse:\n{}", e.emit_to_string(src)));
        Validator::new(ValidationFlags::all(), Capabilities::all())
            .validate(&module)
            .unwrap_or_else(|e| panic!("{name} failed validation: {e:?}"));
    }

    #[test]
    fn all_wgsl_shaders_parse_and_validate() {
        //the three analytic-sphere passes validate the concatenated source, with projection.wgsl prepended
        //a const or function left behind in a per-pass file would fail here as a naga redefinition error
        validate("projection.wgsl", include_str!("projection.wgsl"));
        validate("globe.wgsl (+projection)", super::globe::SHADER_SOURCE);
        validate("background.wgsl (+projection)", super::background::SHADER_SOURCE);
        validate("faces.wgsl (+projection)", super::faces::SHADER_SOURCE);
        validate("graticule.wgsl", include_str!("graticule.wgsl"));
        validate("arcs.wgsl", include_str!("arcs.wgsl"));
        validate("vertices.wgsl", include_str!("vertices.wgsl"));
    }
}
