pub(crate) mod atlas;
pub mod background;
pub(crate) mod buffer;
pub mod camera;
pub mod faces;
pub(crate) mod fill_grid;
pub mod flat;
pub mod fonts;
pub mod globe;
pub(crate) mod graticule;
pub mod icons;
pub(crate) mod label_layer;
pub(crate) mod label_trace;
pub mod labels;
pub mod lines;
pub(crate) mod marker_layer;
pub mod markers;
pub(crate) mod renderer;
pub mod sprites;
pub mod text;
pub(crate) mod tracked;
pub mod viewport;

pub use background::{BackgroundFrame, DecodedImage, ImageError};
pub use camera::{Camera, MIN_SPAN, deepest_span};
pub use faces::{AreaPattern, Pattern};
pub use flat::{Camera2D, Projection, ProjectionParams, View};
pub use fonts::{FontId, InvalidFont};
pub use icons::{AtlasFull, IconId};
pub use labels::{
    AREA_NAME_Z, AreaLabel, AreaLabelStyle, Collision, Halo, LABEL_Z, Label, LabelId, LabelPlace, LabelStyle, Labels, MARKER_Z, NamesShown, TextSize,
};
pub use lines::{Dash, LineStyle, OverlayArc};
pub use markers::{Marker, MarkerId, MarkerRef, MarkerSize, MarkerStyle, Markers, PathId, Rotation};
pub use renderer::{Bruhl, MapMode, MapView, Overlays};
pub use sprites::OverlayPoint;
pub use viewport::Viewport;

//internal to Bruhl/MapView; not part of the public surface
pub(crate) use background::{BackgroundLayer, BackgroundProgram};
pub(crate) use faces::{FacesLayer, FacesProgram};
pub(crate) use globe::{GlobeLayer, GlobeProgram, default_light_dir};
pub(crate) use lines::{LineLayer, LineProgram};
pub(crate) use sprites::{SpriteLayer, SpriteProgram};

//the compilation options of a pipeline drawing to target_format: color.wgsl's SRGB_TARGET is set where the target is sRGB, so the colors given in sRGB are decoded for it
pub(crate) fn target_options(target_format: wgpu::TextureFormat) -> wgpu::PipelineCompilationOptions<'static> {
    let constants: &'static [(&'static str, f64)] = if target_format.is_srgb() { &[("SRGB_TARGET", 1.0)] } else { &[] };
    wgpu::PipelineCompilationOptions {
        constants,
        ..Default::default()
    }
}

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
        //the passes that use projection.wgsl validate the concatenated source, with it prepended
        //a const or function left behind in a per-pass file would fail here as a naga redefinition error
        validate("projection.wgsl", include_str!("projection.wgsl"));
        validate("globe.wgsl (+projection, color)", super::globe::SHADER_SOURCE);
        validate("background.wgsl (+projection)", super::background::SHADER_SOURCE);
        validate("mipmap.wgsl", super::background::MIPMAP_SHADER_SOURCE);
        validate("faces.wgsl (+projection, color)", super::faces::SHADER_SOURCE);
        validate("color.wgsl", include_str!("color.wgsl"));
        validate("lines.wgsl (+color)", super::lines::SHADER_SOURCE);
        validate("sprites.wgsl (+projection, sprite_screen, color)", super::sprites::SHADER_SOURCE);
        validate("text.wgsl (+projection, sprite_screen, color)", super::text::SHADER_SOURCE);
    }
}
