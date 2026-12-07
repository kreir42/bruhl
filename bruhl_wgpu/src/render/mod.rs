pub(crate) mod atlas;
pub(crate) mod background;
pub(crate) mod buffer;
pub(crate) mod faces;
pub(crate) mod fill_grid;
pub(crate) mod fonts;
pub(crate) mod globe;
pub(crate) mod graticule;
pub(crate) mod icons;
pub(crate) mod label_layer;
pub(crate) mod lines;
pub(crate) mod marker_layer;
pub(crate) mod renderer;
pub(crate) mod sprites;
pub(crate) mod text;

//the GPU-free halves the passes draw from, which live in bruhl: named here, where they lived before the split
pub(crate) use bruhl::__private::{flat, label_trace, labels, markers, style};
pub(crate) use bruhl::{Camera, LineStyle, MapMode, Markers, Projection, ProjectionParams, View, Viewport};

pub use background::{BackgroundFrame, DecodedImage, ImageError};
pub use fonts::InvalidFont;
pub use icons::AtlasFull;
pub use renderer::{Bruhl, MapView};

//internal to Bruhl/MapView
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
