use serde::{Deserialize, Serialize};

///A color as CSS, image editors and egui's Color32 write one: sRGB red, green and blue with straight (not premultiplied) alpha, each in 0..=1. It shows the same on any render target, sRGB or not, and a .bruhl stores it as its four numbers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct Color([f32; 4]);

impl Color {
    pub const TRANSPARENT: Self = Self::rgba(0.0, 0.0, 0.0, 0.0);
    pub const BLACK: Self = Self::rgb(0.0, 0.0, 0.0);
    pub const WHITE: Self = Self::rgb(1.0, 1.0, 1.0);

    ///Opaque.
    pub const fn rgb(r: f32, g: f32, b: f32) -> Self {
        Self([r, g, b, 1.0])
    }

    pub const fn rgba(r: f32, g: f32, b: f32, a: f32) -> Self {
        Self([r, g, b, a])
    }

    ///Opaque, each channel in 0..=255.
    pub const fn rgb8(r: u8, g: u8, b: u8) -> Self {
        Self::rgba8(r, g, b, 255)
    }

    ///Each channel in 0..=255.
    pub const fn rgba8(r: u8, g: u8, b: u8, a: u8) -> Self {
        Self([r as f32 / 255.0, g as f32 / 255.0, b as f32 / 255.0, a as f32 / 255.0])
    }

    ///Opaque, from 0xRRGGBB as CSS writes #rrggbb.
    pub const fn hex(rgb: u32) -> Self {
        Self::rgb8((rgb >> 16) as u8, (rgb >> 8) as u8, rgb as u8)
    }

    pub const fn with_alpha(self, a: f32) -> Self {
        let [r, g, b, _] = self.0;
        Self([r, g, b, a])
    }

    pub const fn alpha(self) -> f32 {
        self.0[3]
    }

    ///`[r, g, b, a]`, as given.
    pub const fn to_array(self) -> [f32; 4] {
        self.0
    }

    ///Each channel rounded to the nearest of 0..=255.
    pub fn to_rgba8(self) -> [u8; 4] {
        self.0.map(|c| (c.clamp(0.0, 1.0) * 255.0).round() as u8)
    }
}

#[cfg(test)]
mod tests {
    use super::Color;

    #[test]
    fn constructors_agree() {
        assert_eq!(Color::hex(0x476bb3), Color::rgb8(0x47, 0x6b, 0xb3));
        assert_eq!(Color::hex(0x476bb3).to_rgba8(), [0x47, 0x6b, 0xb3, 255]);
        assert_eq!(Color::rgba8(255, 0, 51, 0), Color::rgba(1.0, 0.0, 0.2, 0.0));
        assert_eq!(Color::WHITE.with_alpha(0.5), Color::rgba(1.0, 1.0, 1.0, 0.5));
    }

    #[test]
    fn stored_as_four_numbers() {
        let text = ron::to_string(&Color::rgba(0.25, 0.5, 1.0, 0.75)).unwrap();
        assert_eq!(text, "(0.25,0.5,1.0,0.75)");
        assert_eq!(ron::from_str::<Color>(&text).unwrap(), Color::rgba(0.25, 0.5, 1.0, 0.75));
        let bytes = postcard::to_allocvec(&Color::WHITE).unwrap();
        assert_eq!(bytes, postcard::to_allocvec(&[1.0f32; 4]).unwrap());
    }
}
