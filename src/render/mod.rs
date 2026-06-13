pub mod arcs;
pub mod background;
pub mod camera;
pub mod faces;
pub mod flat;
pub mod globe;
pub mod graticule;
pub mod vertices;

pub use arcs::{ArcRenderResources, ArcRendererCallback};
pub use background::{BackgroundRenderResources, BackgroundRendererCallback, DecodedImage};
pub use camera::{Camera, MAX_DISTANCE, MIN_DISTANCE, PITCH_LIMIT};
pub use faces::{FacesRenderResources, FacesRendererCallback};
pub use flat::{Camera2D, Projection, ProjectionParams, View, mercator_max_lat};
pub use globe::{GlobeRenderResources, GlobeRendererCallback};
pub use graticule::{GraticuleRenderResources, GraticuleRendererCallback};
pub use vertices::{VertexRenderResources, VertexRendererCallback};

#[cfg(test)]
mod projection_parity;

//validation of every WGSL shader: parse + type-check with the same naga that wgpu 29 uses, so syntax and type errors are caught on cargo test
#[cfg(test)]
mod shader_tests {
    use naga::valid::{Capabilities, ValidationFlags, Validator};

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
