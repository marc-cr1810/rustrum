//! Turning a figure into pixels.
//!
//! A small software rasterizer: enough for images, filled and stroked boxes,
//! anti-aliased segments and text. Text is drawn from egui's own glyph atlas,
//! so an exported label is the same typeface at the same weight as the one on
//! screen rather than an approximation of it — the font size asked for is
//! divided by the atlas's scale so one texel lands on one exported pixel.

use eframe::egui;

use super::figure::*;

/// One glyph, already placed: where it goes on the page and where to read it
/// from in the atlas. Sizes are equal in both, one texel to one pixel.
struct Quad {
    x: i32,
    y: i32,
    u: usize,
    v: usize,
    w: usize,
    h: usize,
}

/// A figure item flattened out of the clip tree, with text resolved.
enum Op<'a> {
    Image(Box2, &'a Raster),
    Fill(Box2, Rgba),
    Gradient(Box2, &'a [(f32, Rgba)]),
    Seg(Pt, Pt, Stroke),
    Glyphs(Vec<Quad>, Rgba),
}

struct Draw<'a> {
    clip: Box2,
    op: Op<'a>,
}

/// Rasterize `fig` into straight RGBA8, row-major from the top.
pub fn rasterize(fig: &Figure, ctx: &egui::Context) -> Vec<u8> {
    let (w, h) = (fig.width, fig.height);
    let page = Box2::new(0.0, 0.0, w as f32, h as f32);

    // Text first: laying it out adds glyphs to the atlas, so the atlas has to
    // be read afterwards or the new ones come back blank.
    let ppp = ctx.pixels_per_point().max(0.1);
    let mut ops = Vec::new();
    flatten(&fig.items, page, ctx, ppp, &mut ops);
    let atlas = ctx.fonts(|f| f.image());

    let mut canvas = vec![0_u8; w * h * 4];
    let (pixels, _) = canvas.as_chunks_mut::<4>();
    for px in pixels {
        *px = fig.background;
    }

    for Draw { clip, op } in &ops {
        let clip = clip.intersect(&page);
        if clip.is_empty() {
            continue;
        }
        match op {
            Op::Image(at, raster) => blit(&mut canvas, w, &clip, at, raster),
            Op::Fill(at, color) => fill(&mut canvas, w, &clip, at, *color),
            Op::Gradient(at, stops) => gradient(&mut canvas, w, &clip, at, stops),
            Op::Seg(a, b, stroke) => segment(&mut canvas, w, &clip, *a, *b, *stroke),
            Op::Glyphs(quads, color) => {
                for q in quads {
                    glyph(&mut canvas, w, &clip, q, *color, &atlas);
                }
            }
        }
    }

    canvas
}

/// Walk the clip tree into a flat list, resolving text into glyph quads on
/// the way.
fn flatten<'a>(
    items: &'a [Item],
    clip: Box2,
    ctx: &egui::Context,
    ppp: f32,
    out: &mut Vec<Draw<'a>>,
) {
    for item in items {
        match item {
            Item::Clip { at, items } => flatten(items, clip.intersect(at), ctx, ppp, out),
            Item::Image { at, image } => out.push(Draw { clip, op: Op::Image(*at, image) }),
            Item::Gradient { at, stops } => {
                out.push(Draw { clip, op: Op::Gradient(*at, stops) })
            }
            Item::Rect { at, fill, stroke } => {
                if let Some(color) = fill {
                    out.push(Draw { clip, op: Op::Fill(*at, *color) });
                }
                if let Some(stroke) = stroke {
                    for (a, b) in [
                        (pt(at.x0, at.y0), pt(at.x1, at.y0)),
                        (pt(at.x1, at.y0), pt(at.x1, at.y1)),
                        (pt(at.x1, at.y1), pt(at.x0, at.y1)),
                        (pt(at.x0, at.y1), pt(at.x0, at.y0)),
                    ] {
                        out.push(Draw { clip, op: Op::Seg(a, b, *stroke) });
                    }
                }
            }
            Item::Line { a, b, stroke } => out.push(Draw { clip, op: Op::Seg(*a, *b, *stroke) }),
            Item::Polyline { points, stroke } => {
                for pair in points.windows(2) {
                    out.push(Draw { clip, op: Op::Seg(pair[0], pair[1], *stroke) });
                }
            }
            Item::Text { at, anchor, size, color, text } => {
                let quads = lay_out(ctx, ppp, *at, *anchor, *size, text);
                out.push(Draw { clip, op: Op::Glyphs(quads, *color) });
            }
        }
    }
}

/// Place a string's glyphs on the page.
///
/// The atlas rasterizes at the context's scale, so a label asked for at `size`
/// page pixels is laid out at `size / scale` points: its glyphs then come out
/// of the atlas at exactly `size` texels and can be copied across one for one.
fn lay_out(
    ctx: &egui::Context,
    ppp: f32,
    at: Pt,
    anchor: Anchor,
    size: f32,
    text: &str,
) -> Vec<Quad> {
    let font = egui::FontId::monospace((size / ppp).max(1.0));
    let galley = ctx.fonts(|f| f.layout_no_wrap(text.to_owned(), font, egui::Color32::WHITE));

    let origin_x = at.x - anchor.h() * galley.size().x * ppp;
    let origin_y = at.y - anchor.v() * galley.size().y * ppp;

    let mut quads = Vec::new();
    for row in &galley.rows {
        for g in &row.glyphs {
            if g.uv_rect.is_nothing() {
                continue;
            }
            let left_top = g.pos + g.uv_rect.offset;
            quads.push(Quad {
                x: (origin_x + left_top.x * ppp).round() as i32,
                y: (origin_y + left_top.y * ppp).round() as i32,
                u: g.uv_rect.min[0] as usize,
                v: g.uv_rect.min[1] as usize,
                w: (g.uv_rect.max[0] - g.uv_rect.min[0]) as usize,
                h: (g.uv_rect.max[1] - g.uv_rect.min[1]) as usize,
            });
        }
    }
    quads
}

/// Source-over one straight-alpha colour onto another.
#[inline]
fn blend(dst: &mut [u8], color: Rgba, coverage: f32) {
    let a = color[3] as f32 / 255.0 * coverage;
    if a <= 0.0 {
        return;
    }
    if a >= 1.0 {
        dst[0] = color[0];
        dst[1] = color[1];
        dst[2] = color[2];
        dst[3] = 255;
        return;
    }
    for c in 0..3 {
        dst[c] = (color[c] as f32 * a + dst[c] as f32 * (1.0 - a)).round() as u8;
    }
    dst[3] = (255.0 * a + dst[3] as f32 * (1.0 - a)).round().min(255.0) as u8;
}

/// The whole-pixel range a box covers, already clipped.
fn bounds(clip: &Box2, at: &Box2, width: usize) -> (usize, usize, usize, usize) {
    let r = at.intersect(clip);
    if r.is_empty() {
        return (0, 0, 0, 0);
    }
    let x0 = r.x0.floor().max(0.0) as usize;
    let y0 = r.y0.floor().max(0.0) as usize;
    let x1 = (r.x1.ceil().max(0.0) as usize).min(width);
    let y1 = r.y1.ceil().max(0.0) as usize;
    (x0, y0, x1, y1)
}

fn fill(canvas: &mut [u8], width: usize, clip: &Box2, at: &Box2, color: Rgba) {
    let height = canvas.len() / (width * 4);
    let (x0, y0, x1, y1) = bounds(clip, at, width);
    for y in y0..y1.min(height) {
        for x in x0..x1 {
            let p = (y * width + x) * 4;
            blend(&mut canvas[p..p + 4], color, 1.0);
        }
    }
}

fn gradient(canvas: &mut [u8], width: usize, clip: &Box2, at: &Box2, stops: &[(f32, Rgba)]) {
    if stops.is_empty() || at.height() <= 0.0 {
        return;
    }
    let height = canvas.len() / (width * 4);
    let (x0, y0, x1, y1) = bounds(clip, at, width);
    for y in y0..y1.min(height) {
        let t = ((y as f32 + 0.5 - at.y0) / at.height()).clamp(0.0, 1.0);
        let color = sample_stops(stops, t);
        for x in x0..x1 {
            let p = (y * width + x) * 4;
            blend(&mut canvas[p..p + 4], color, 1.0);
        }
    }
}

/// Linear interpolation between the two stops `t` falls between.
fn sample_stops(stops: &[(f32, Rgba)], t: f32) -> Rgba {
    if t <= stops[0].0 {
        return stops[0].1;
    }
    for pair in stops.windows(2) {
        let (t0, c0) = pair[0];
        let (t1, c1) = pair[1];
        if t <= t1 {
            let f = if t1 > t0 { (t - t0) / (t1 - t0) } else { 0.0 };
            let mut out = [0_u8; 4];
            for c in 0..4 {
                out[c] = (c0[c] as f32 + (c1[c] as f32 - c0[c] as f32) * f).round() as u8;
            }
            return out;
        }
    }
    stops[stops.len() - 1].1
}

fn blit(canvas: &mut [u8], width: usize, clip: &Box2, at: &Box2, raster: &Raster) {
    if raster.w == 0 || raster.h == 0 || at.width() <= 0.0 || at.height() <= 0.0 {
        return;
    }
    let height = canvas.len() / (width * 4);
    let (x0, y0, x1, y1) = bounds(clip, at, width);
    // Nearest sampling, which is an exact copy when the figure reserved the
    // box at the size the image was rendered for — as the layout always does.
    for y in y0..y1.min(height) {
        let sy = (((y as f32 + 0.5 - at.y0) / at.height() * raster.h as f32) as usize)
            .min(raster.h - 1);
        for x in x0..x1 {
            let sx = (((x as f32 + 0.5 - at.x0) / at.width() * raster.w as f32) as usize)
                .min(raster.w - 1);
            let s = (sy * raster.w + sx) * 4;
            let d = (y * width + x) * 4;
            let src = [
                raster.rgba[s],
                raster.rgba[s + 1],
                raster.rgba[s + 2],
                raster.rgba[s + 3],
            ];
            blend(&mut canvas[d..d + 4], src, 1.0);
        }
    }
}

fn glyph(canvas: &mut [u8], width: usize, clip: &Box2, q: &Quad, color: Rgba, atlas: &egui::FontImage) {
    let height = canvas.len() / (width * 4);
    let (aw, ah) = (atlas.size[0], atlas.size[1]);
    for row in 0..q.h {
        let y = q.y + row as i32;
        if y < 0 || y as usize >= height {
            continue;
        }
        let y = y as usize;
        if (y as f32) < clip.y0.floor() || (y as f32) >= clip.y1.ceil() {
            continue;
        }
        let v = q.v + row;
        if v >= ah {
            continue;
        }
        for col in 0..q.w {
            let x = q.x + col as i32;
            if x < 0 || x as usize >= width {
                continue;
            }
            let x = x as usize;
            if (x as f32) < clip.x0.floor() || (x as f32) >= clip.x1.ceil() {
                continue;
            }
            let u = q.u + col;
            if u >= aw {
                continue;
            }
            let coverage = atlas.pixels[v * aw + u];
            if coverage > 0.0 {
                let p = (y * width + x) * 4;
                blend(&mut canvas[p..p + 4], color, coverage.min(1.0));
            }
        }
    }
}

/// An anti-aliased segment, by coverage against the distance to the line.
///
/// Thin horizontal and vertical runs are snapped to the middle of a pixel
/// first: a gridline landing on a pixel boundary would otherwise be spread as
/// two half-lit rows, which on a dark spectrogram reads as a smudge.
fn segment(canvas: &mut [u8], width: usize, clip: &Box2, a: Pt, b: Pt, stroke: Stroke) {
    let (mut a, mut b) = (a, b);
    let half = (stroke.width * 0.5).max(0.35);
    if stroke.width <= 1.5 {
        if (a.x - b.x).abs() < 0.01 {
            let x = a.x.floor() + 0.5;
            a.x = x;
            b.x = x;
        }
        if (a.y - b.y).abs() < 0.01 {
            let y = a.y.floor() + 0.5;
            a.y = y;
            b.y = y;
        }
    }

    let span = Box2::new(a.x, a.y, b.x, b.y).expand(half + 1.0);
    let height = canvas.len() / (width * 4);
    let (x0, y0, x1, y1) = bounds(clip, &span, width);

    let (dx, dy) = (b.x - a.x, b.y - a.y);
    let len_sq = dx * dx + dy * dy;

    for y in y0..y1.min(height) {
        for x in x0..x1 {
            let (px, py) = (x as f32 + 0.5, y as f32 + 0.5);
            // Distance from the pixel centre to the segment.
            let t = if len_sq > 0.0 {
                (((px - a.x) * dx + (py - a.y) * dy) / len_sq).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let (cx, cy) = (a.x + dx * t, a.y + dy * t);
            let d = ((px - cx).powi(2) + (py - cy).powi(2)).sqrt();
            let coverage = (half + 0.5 - d).clamp(0.0, 1.0);
            if coverage > 0.0 {
                let p = (y * width + x) * 4;
                blend(&mut canvas[p..p + 4], stroke.color, coverage);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn canvas(w: usize, h: usize) -> Vec<u8> {
        [0_u8, 0, 0, 255].repeat(w * h)
    }

    fn at(c: &[u8], w: usize, x: usize, y: usize) -> [u8; 4] {
        let p = (y * w + x) * 4;
        [c[p], c[p + 1], c[p + 2], c[p + 3]]
    }

    #[test]
    fn a_thin_line_lands_on_one_row_of_pixels() {
        // Snapping is what keeps a gridline a line: on the boundary between
        // two rows it would otherwise be drawn as two half-lit ones.
        let (w, h) = (16, 8);
        let mut c = canvas(w, h);
        let clip = Box2::new(0.0, 0.0, w as f32, h as f32);
        segment(&mut c, w, &clip, pt(0.0, 4.0), pt(16.0, 4.0), Stroke::new(1.0, rgb(255, 255, 255)));

        assert_eq!(at(&c, w, 8, 4), [255, 255, 255, 255]);
        assert_eq!(at(&c, w, 8, 3), [0, 0, 0, 255]);
        assert_eq!(at(&c, w, 8, 5), [0, 0, 0, 255]);
    }

    #[test]
    fn an_image_lands_pixel_for_pixel_at_its_own_size() {
        let (w, h) = (8, 4);
        let mut c = canvas(w, h);
        let clip = Box2::new(0.0, 0.0, w as f32, h as f32);
        // A 4x2 image of distinct values, placed at (2, 1).
        let mut rgba = Vec::new();
        for i in 0..8 {
            rgba.extend_from_slice(&[(i * 10) as u8, 0, 0, 255]);
        }
        let raster = Raster { w: 4, h: 2, rgba };
        blit(&mut c, w, &clip, &Box2::from_size(2.0, 1.0, 4.0, 2.0), &raster);

        for (i, (x, y)) in [(2, 1), (3, 1), (4, 1), (5, 1), (2, 2), (3, 2), (4, 2), (5, 2)]
            .into_iter()
            .enumerate()
        {
            assert_eq!(at(&c, w, x, y)[0], (i * 10) as u8, "pixel {x},{y}");
        }
        // Nothing outside the box was touched.
        assert_eq!(at(&c, w, 1, 1), [0, 0, 0, 255]);
        assert_eq!(at(&c, w, 6, 1), [0, 0, 0, 255]);
    }

    #[test]
    fn drawing_is_held_inside_the_clip() {
        let (w, h) = (16, 16);
        let mut c = canvas(w, h);
        let clip = Box2::new(4.0, 4.0, 8.0, 8.0);
        fill(&mut c, w, &clip, &Box2::new(0.0, 0.0, 16.0, 16.0), rgb(255, 0, 0));

        assert_eq!(at(&c, w, 5, 5)[0], 255);
        assert_eq!(at(&c, w, 2, 5)[0], 0);
        assert_eq!(at(&c, w, 12, 5)[0], 0);
    }

    #[test]
    fn a_gradient_runs_from_its_first_stop_to_its_last() {
        let (w, h) = (4, 10);
        let mut c = canvas(w, h);
        let clip = Box2::new(0.0, 0.0, w as f32, h as f32);
        let stops = [(0.0, rgb(0, 0, 0)), (1.0, rgb(200, 0, 0))];
        gradient(&mut c, w, &clip, &Box2::new(0.0, 0.0, 4.0, 10.0), &stops);

        assert!(at(&c, w, 0, 0)[0] < 30, "top should be the first stop");
        assert!(at(&c, w, 0, 9)[0] > 170, "bottom should be the last stop");
        assert!(at(&c, w, 0, 4)[0] < at(&c, w, 0, 5)[0], "ramp should rise");
    }

    #[test]
    fn a_translucent_colour_blends_rather_than_replaces() {
        let (w, h) = (2, 2);
        let mut c = canvas(w, h);
        let clip = Box2::new(0.0, 0.0, 2.0, 2.0);
        fill(&mut c, w, &clip, &clip, rgba(255, 255, 255, 128));
        let p = at(&c, w, 0, 0);
        assert!((120..=135).contains(&p[0]), "half-covered white gave {}", p[0]);
        assert_eq!(p[3], 255);
    }
}
