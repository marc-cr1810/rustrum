//! Writing a figure out as SVG.
//!
//! The spectrogram is pixels and goes in as an embedded PNG; everything around
//! it — ticks, labels, traces, boxes — stays as lines and as text, so the
//! labels are still text in a drawing program and the figure scales to
//! whatever a page needs it to be.

use std::fmt::Write as _;

use super::figure::*;
use super::png;

/// Rough ascent and descent as fractions of the font size, for turning an
/// anchor into a baseline. SVG's own `dominant-baseline` is read differently
/// by different renderers, so the baseline is placed here instead.
const ASCENT: f32 = 0.79;
const DESCENT: f32 = 0.21;

/// A monospace stack: the exported labels are a column of numbers, and they
/// only line up in a font whose digits are the same width.
const FONT_STACK: &str = "ui-monospace, DejaVu Sans Mono, Menlo, Consolas, monospace";

pub fn write(fig: &Figure) -> Result<String, String> {
    let mut out = String::with_capacity(16 * 1024);
    writeln!(out, r#"<?xml version="1.0" encoding="UTF-8"?>"#).ok();
    writeln!(
        out,
        r#"<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="{w}" height="{h}" viewBox="0 0 {w} {h}">"#,
        w = fig.width,
        h = fig.height,
    )
    .ok();

    let mut defs = String::new();
    let mut body = String::new();
    let mut next_id = 0_usize;
    emit(&fig.items, &mut body, &mut defs, &mut next_id)?;

    if !defs.is_empty() {
        writeln!(out, "<defs>\n{defs}</defs>").ok();
    }
    writeln!(
        out,
        r#"<rect width="{}" height="{}" fill="{}"/>"#,
        fig.width,
        fig.height,
        color(fig.background),
    )
    .ok();
    out.push_str(&body);
    writeln!(out, "</svg>").ok();
    Ok(out)
}

fn emit(
    items: &[Item],
    body: &mut String,
    defs: &mut String,
    next_id: &mut usize,
) -> Result<(), String> {
    for item in items {
        match item {
            Item::Clip { at, items } => {
                let id = format!("clip{}", take_id(next_id));
                writeln!(
                    defs,
                    r#"<clipPath id="{id}"><rect x="{}" y="{}" width="{}" height="{}"/></clipPath>"#,
                    n(at.x0),
                    n(at.y0),
                    n(at.width()),
                    n(at.height()),
                )
                .ok();
                writeln!(body, r##"<g clip-path="url(#{id})">"##).ok();
                emit(items, body, defs, next_id)?;
                writeln!(body, "</g>").ok();
            }
            Item::Image { at, image } => {
                let bytes = png::encode_raster(image)?;
                writeln!(
                    body,
                    r#"<image x="{}" y="{}" width="{}" height="{}" preserveAspectRatio="none" xlink:href="data:image/png;base64,{}"/>"#,
                    n(at.x0),
                    n(at.y0),
                    n(at.width()),
                    n(at.height()),
                    png::base64(&bytes),
                )
                .ok();
            }
            Item::Gradient { at, stops } => {
                let id = format!("grad{}", take_id(next_id));
                writeln!(
                    defs,
                    r#"<linearGradient id="{id}" x1="0" y1="0" x2="0" y2="1">"#
                )
                .ok();
                for (t, c) in stops {
                    writeln!(
                        defs,
                        r#"<stop offset="{}" stop-color="{}"/>"#,
                        n(*t),
                        color(*c)
                    )
                    .ok();
                }
                writeln!(defs, "</linearGradient>").ok();
                writeln!(
                    body,
                    r##"<rect x="{}" y="{}" width="{}" height="{}" fill="url(#{id})"/>"##,
                    n(at.x0),
                    n(at.y0),
                    n(at.width()),
                    n(at.height()),
                )
                .ok();
            }
            Item::Rect { at, fill, stroke } => {
                let mut attrs = String::new();
                match fill {
                    Some(c) => {
                        write!(attrs, r#" fill="{}""#, color(*c)).ok();
                        if c[3] != 255 {
                            write!(attrs, r#" fill-opacity="{}""#, n(c[3] as f32 / 255.0)).ok();
                        }
                    }
                    None => attrs.push_str(r#" fill="none""#),
                }
                if let Some(s) = stroke {
                    attrs.push_str(&stroke_attrs(*s));
                }
                // Strokes straddle the edge; the raster backend draws them on
                // the line too, so the two agree.
                writeln!(
                    body,
                    r#"<rect x="{}" y="{}" width="{}" height="{}"{attrs}/>"#,
                    n(at.x0),
                    n(at.y0),
                    n(at.width()),
                    n(at.height()),
                )
                .ok();
            }
            Item::Line { a, b, stroke } => {
                writeln!(
                    body,
                    r#"<line x1="{}" y1="{}" x2="{}" y2="{}"{}/>"#,
                    n(a.x),
                    n(a.y),
                    n(b.x),
                    n(b.y),
                    stroke_attrs(*stroke),
                )
                .ok();
            }
            Item::Polyline { points, stroke } => {
                if points.len() < 2 {
                    continue;
                }
                let mut d = String::with_capacity(points.len() * 12);
                for p in points {
                    if !d.is_empty() {
                        d.push(' ');
                    }
                    write!(d, "{},{}", n(p.x), n(p.y)).ok();
                }
                writeln!(
                    body,
                    r#"<polyline points="{d}" fill="none" stroke-linejoin="round"{}/>"#,
                    stroke_attrs(*stroke),
                )
                .ok();
            }
            Item::Text { at, anchor, size, color: c, text } => {
                let anchor_attr = match anchor.h() {
                    h if h < 0.25 => "start",
                    h if h < 0.75 => "middle",
                    _ => "end",
                };
                // v: 0 at the top of the line box, 1 at the bottom.
                let baseline = at.y + size * (ASCENT - anchor.v() * (ASCENT + DESCENT));
                writeln!(
                    body,
                    r#"<text x="{}" y="{}" font-family="{FONT_STACK}" font-size="{}" text-anchor="{anchor_attr}" fill="{}" xml:space="preserve">{}</text>"#,
                    n(at.x),
                    n(baseline),
                    n(*size),
                    color(*c),
                    escape(text),
                )
                .ok();
            }
        }
    }
    Ok(())
}

fn take_id(next_id: &mut usize) -> usize {
    *next_id += 1;
    *next_id
}

fn stroke_attrs(s: Stroke) -> String {
    let mut attrs = format!(r#" stroke="{}" stroke-width="{}""#, color(s.color), n(s.width));
    if s.color[3] != 255 {
        write!(attrs, r#" stroke-opacity="{}""#, n(s.color[3] as f32 / 255.0)).ok();
    }
    attrs
}

fn color(c: Rgba) -> String {
    format!("#{:02x}{:02x}{:02x}", c[0], c[1], c[2])
}

/// Numbers, short: three decimals is well under a pixel and keeps the file
/// from being mostly zeroes.
fn n(v: f32) -> String {
    if v == v.trunc() && v.abs() < 1e7 {
        format!("{}", v as i64)
    } else {
        let s = format!("{v:.3}");
        s.trim_end_matches('0').trim_end_matches('.').to_string()
    }
}

fn escape(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for ch in text.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            _ => out.push(ch),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_figure_comes_out_as_well_formed_svg_with_its_parts() {
        let mut fig = Figure::new(200, 100, rgb(0, 0, 0));
        fig.push(Item::Image {
            at: Box2::from_size(10.0, 10.0, 4.0, 2.0),
            image: Raster { w: 4, h: 2, rgba: vec![255; 4 * 2 * 4] },
        });
        fig.line(pt(0.0, 0.0), pt(10.0, 10.0), Stroke::new(1.0, rgb(255, 0, 0)));
        fig.text(pt(5.0, 5.0), Anchor::LeftTop, 11.0, rgb(1, 2, 3), "a < b & \"c\"");
        fig.push(Item::Clip {
            at: Box2::from_size(0.0, 0.0, 50.0, 50.0),
            items: vec![Item::Polyline {
                points: vec![pt(0.0, 0.0), pt(1.0, 1.0)],
                stroke: Stroke::new(1.0, rgb(0, 255, 0)),
            }],
        });

        let svg = write(&fig).unwrap();
        assert!(svg.starts_with("<?xml"));
        assert!(svg.contains(r#"viewBox="0 0 200 100""#));
        assert!(svg.contains("data:image/png;base64,iVBOR"), "image not embedded");
        assert!(svg.contains("a &lt; b &amp; &quot;c&quot;"), "text not escaped");
        assert!(svg.contains("clip-path=\"url(#clip1)\""));
        assert!(svg.contains("<polyline"));
        assert!(svg.trim_end().ends_with("</svg>"));
        // Every tag opened is closed.
        assert_eq!(svg.matches("<g ").count(), svg.matches("</g>").count());
    }

    #[test]
    fn an_anchor_moves_the_baseline_not_the_anchor_point() {
        let mut fig = Figure::new(100, 100, rgb(0, 0, 0));
        fig.text(pt(50.0, 50.0), Anchor::LeftTop, 10.0, rgb(255, 255, 255), "x");
        fig.text(pt(50.0, 50.0), Anchor::LeftBottom, 10.0, rgb(255, 255, 255), "x");
        let svg = write(&fig).unwrap();

        // Top-anchored text sits below the point, bottom-anchored above it.
        assert!(svg.contains(r#"y="57.9""#), "{svg}");
        assert!(svg.contains(r#"y="47.9""#), "{svg}");
    }

    #[test]
    fn numbers_are_written_short() {
        assert_eq!(n(12.0), "12");
        assert_eq!(n(12.5), "12.5");
        assert_eq!(n(12.000_4), "12");
        assert_eq!(n(-0.25), "-0.25");
    }
}
