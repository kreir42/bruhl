///A position on screen, in logical pixels (egui's points, CSS pixels) from the window's top-left corner, y down.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ScreenPos {
    pub x: f32,
    pub y: f32,
}

impl ScreenPos {
    pub const fn new(x: f32, y: f32) -> Self {
        Self { x, y }
    }
}

///A rectangle on screen, as a view draws in: its top-left corner and its size, in logical pixels.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Rect {
    pub min: ScreenPos,
    pub width: f32,
    pub height: f32,
}

impl Rect {
    pub const fn new(min: ScreenPos, width: f32, height: f32) -> Self {
        Self { min, width, height }
    }

    ///The bottom-right corner.
    pub fn max(&self) -> ScreenPos {
        ScreenPos::new(self.min.x + self.width, self.min.y + self.height)
    }

    pub fn center(&self) -> ScreenPos {
        ScreenPos::new(self.min.x + self.width * 0.5, self.min.y + self.height * 0.5)
    }
}
