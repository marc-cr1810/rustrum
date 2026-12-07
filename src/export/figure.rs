//! A drawn figure, described once and written out in several formats.
//!
//! The spectrogram is a raster and everything around it — ticks, labels,
//! traces, boxes — is not. Describing the page as primitives rather than as
//! pixels lets the PNG writer rasterize it and the SVG writer keep the lines
//! and the text as lines and text, from one piece of layout code.
//!
//! Coordinates are figure pixels: x right, y down, origin at the top left.

/// Straight (non-premultiplied) RGBA.
pub type Rgba = [u8; 4];

pub const fn rgb(r: u8, g: u8, b: u8) -> Rgba {
    [r, g, b, 255]
}

pub const fn rgba(r: u8, g: u8, b: u8, a: u8) -> Rgba {
    [r, g, b, a]
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pt {
    pub x: f32,
    pub y: f32,
}

pub const fn pt(x: f32, y: f32) -> Pt {
    Pt { x, y }
}

/// An axis-aligned rectangle, `x0 <= x1` and `y0 <= y1` by construction.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Box2 {
    pub x0: f32,
    pub y0: f32,
    pub x1: f32,
    pub y1: f32,
}

impl Box2 {
    pub fn new(x0: f32, y0: f32, x1: f32, y1: f32) -> Self {
        Self {
            x0: x0.min(x1),
            y0: y0.min(y1),
            x1: x0.max(x1),
            y1: y0.max(y1),
        }
    }

    pub fn from_size(x: f32, y: f32, w: f32, h: f32) -> Self {
        Self::new(x, y, x + w, y + h)
    }

    pub fn width(&self) -> f32 {
        self.x1 - self.x0
    }

    pub fn height(&self) -> f32 {
        self.y1 - self.y0
    }

    /// The overlap of two rectangles, empty (zero or negative extent) if they
    /// do not meet.
    pub fn intersect(&self, other: &Self) -> Self {
        Self {
            x0: self.x0.max(other.x0),
            y0: self.y0.max(other.y0),
            x1: self.x1.min(other.x1),
            y1: self.y1.min(other.y1),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.x1 <= self.x0 || self.y1 <= self.y0
    }

    pub fn expand(&self, by: f32) -> Self {
        Self {
            x0: self.x0 - by,
            y0: self.y0 - by,
            x1: self.x1 + by,
            y1: self.y1 + by,
        }
    }
}

/// Where a piece of text sits relative to the point it is given.
///
/// The corners the layout actually hangs labels from, rather than all nine:
/// a position nothing uses is a position nothing has ever checked.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Anchor {
    LeftTop,
    LeftCenter,
    LeftBottom,
    CenterBottom,
    RightTop,
    RightCenter,
}

impl Anchor {
    /// 0 at the left edge of the text, 1 at the right.
    pub fn h(self) -> f32 {
        match self {
            Self::LeftTop | Self::LeftCenter | Self::LeftBottom => 0.0,
            Self::CenterBottom => 0.5,
            Self::RightTop | Self::RightCenter => 1.0,
        }
    }

    /// 0 at the top of the text, 1 at the bottom.
    pub fn v(self) -> f32 {
        match self {
            Self::LeftTop | Self::RightTop => 0.0,
            Self::LeftCenter | Self::RightCenter => 0.5,
            Self::LeftBottom | Self::CenterBottom => 1.0,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Stroke {
    pub width: f32,
    pub color: Rgba,
}

impl Stroke {
    pub fn new(width: f32, color: Rgba) -> Self {
        Self { width, color }
    }
}

/// A block of RGBA pixels, row-major from the top.
pub struct Raster {
    pub w: usize,
    pub h: usize,
    pub rgba: Vec<u8>,
}

pub enum Item {
    /// Pixels drawn over `at`. Rasterized 1:1 when the sizes agree.
    Image { at: Box2, image: Raster },
    Rect {
        at: Box2,
        fill: Option<Rgba>,
        stroke: Option<Stroke>,
    },
    /// A vertical ramp, `stops` running from the top (t = 0) down.
    Gradient { at: Box2, stops: Vec<(f32, Rgba)> },
    Line { a: Pt, b: Pt, stroke: Stroke },
    Polyline { points: Vec<Pt>, stroke: Stroke },
    Text {
        at: Pt,
        anchor: Anchor,
        size: f32,
        color: Rgba,
        text: String,
    },
    /// Everything inside, confined to `at`.
    Clip { at: Box2, items: Vec<Item> },
}

/// A whole page, ready to be written out.
pub struct Figure {
    pub width: usize,
    pub height: usize,
    pub background: Rgba,
    pub items: Vec<Item>,
}

impl Figure {
    pub fn new(width: usize, height: usize, background: Rgba) -> Self {
        Self {
            width,
            height,
            background,
            items: Vec::new(),
        }
    }

    pub fn push(&mut self, item: Item) {
        self.items.push(item);
    }

    pub fn line(&mut self, a: Pt, b: Pt, stroke: Stroke) {
        self.push(Item::Line { a, b, stroke });
    }

    pub fn text(&mut self, at: Pt, anchor: Anchor, size: f32, color: Rgba, text: impl Into<String>) {
        self.push(Item::Text {
            at,
            anchor,
            size,
            color,
            text: text.into(),
        });
    }

    pub fn stroke_rect(&mut self, at: Box2, stroke: Stroke) {
        self.push(Item::Rect {
            at,
            fill: None,
            stroke: Some(stroke),
        });
    }

    pub fn fill_rect(&mut self, at: Box2, fill: Rgba) {
        self.push(Item::Rect {
            at,
            fill: Some(fill),
            stroke: None,
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_box_orders_its_corners_and_clips_against_another() {
        let b = Box2::new(10.0, 40.0, 0.0, 20.0);
        assert_eq!((b.x0, b.y0, b.x1, b.y1), (0.0, 20.0, 10.0, 40.0));

        let overlap = b.intersect(&Box2::new(5.0, 0.0, 50.0, 30.0));
        assert_eq!((overlap.x0, overlap.y0, overlap.x1, overlap.y1), (5.0, 20.0, 10.0, 30.0));
        assert!(!overlap.is_empty());

        assert!(b.intersect(&Box2::new(100.0, 100.0, 200.0, 200.0)).is_empty());
    }
}
