//! Laying the view out as a figure, at whatever size is asked for.
//!
//! This mirrors what the waterfall widget draws — the same ticks, the same
//! strips, the same overlays — but onto a page of its own rather than onto the
//! window, so an export is not limited to the pixels the window happens to
//! have. Everything is sized from one scale factor taken off the figure's
//! width, so a 4K export is the same picture with the labels still legible
//! rather than the same picture with ant-sized labels.

use crate::export::ExportOptions;
use crate::export::figure::*;
use crate::ui::markers::MarkerState;
use crate::ui::psd::TraceVisibility;
use crate::ui::theme;
use crate::ui::waterfall::{DetectView, WaterfallState};
use crate::colormap::Colormap;

/// Figure width the on-screen sizes were chosen for; the scale is measured
/// against it.
const REFERENCE_WIDTH: f32 = 1280.0;

const BACKGROUND: Rgba = rgb(18, 18, 24);
const STRIP_BG: Rgba = rgb(12, 12, 18);
const FRAME: Rgba = rgb(70, 74, 92);
const LABEL: Rgba = rgb(190, 195, 215);
const DIM_LABEL: Rgba = rgb(150, 158, 180);
const TICK: Rgba = rgb(90, 95, 115);
const GRID: Rgba = rgba(190, 200, 235, 38);
const STRIP_GRID: Rgba = rgba(190, 200, 235, 26);
const AVG: Rgba = rgb(120, 190, 255);
const MAX: Rgba = rgb(255, 170, 110);
const POWER: Rgba = rgb(150, 220, 160);
const SELECTION_FILL: Rgba = rgba(120, 170, 255, 28);
const SELECTION_EDGE: Rgba = rgb(150, 190, 255);
const BURST: Rgba = rgba(220, 228, 250, 120);
const BURST_PICKED: Rgba = rgb(255, 214, 102);

fn marker_color(index: usize) -> Rgba {
    if index == 0 {
        rgb(255, 214, 102)
    } else {
        rgb(126, 231, 255)
    }
}

/// Smallest figure worth producing on either side.
pub const MIN_SIDE: usize = 64;

/// Largest, so a slipped digit in the size box cannot ask for a gigabyte of
/// pixels and wedge the program producing it.
pub const MAX_SIDE: usize = 16384;

/// And a cap on the two together: 16384 x 16384 is 1 GB of RGBA.
pub const MAX_PIXELS: usize = 64_000_000;

/// Everything the figure is drawn from. The waterfall is borrowed mutably
/// because resampling the view at the export's size goes through its caches.
pub struct Scene<'a> {
    pub waterfall: &'a mut WaterfallState,
    pub colormap: &'a dyn Colormap,
    pub markers: &'a MarkerState,
    pub sample_rate: f64,
    pub center_freq: f64,
    /// The PSD strip and its traces, if the view has it.
    pub psd: Option<TraceVisibility>,
    /// The power-over-time strip, if the view has it.
    pub power: bool,
    /// Detections to outline, if the view has them.
    pub detect: Option<DetectView>,
    /// A line naming the capture and the settings behind the picture.
    pub caption: String,
}

/// Round to whole pixels: every box the image is blitted into has to land on
/// the pixel grid or the spectrogram is resampled on the way out.
fn px(v: f32) -> f32 {
    v.round()
}

pub fn build(scene: &mut Scene<'_>, opts: &ExportOptions) -> Figure {
    let width = opts.width.clamp(MIN_SIDE, MAX_SIDE);
    let height = opts.height.clamp(MIN_SIDE, MAX_SIDE);
    let s = (width as f32 / REFERENCE_WIDTH).clamp(0.7, 4.0);
    let font = 11.0 * s;
    let small = 9.0 * s;

    let mut fig = Figure::new(width, height, BACKGROUND);

    // ── Reserve the frame around the image ───────────────────────────────
    // Wide enough on the left for a full "1234.567 MHz" at the tick size.
    let (left, top, right, bottom) = if opts.annotated {
        (px(92.0 * s), px(20.0 * s), px(64.0 * s), px(4.0 * s))
    } else {
        (0.0, 0.0, 0.0, 0.0)
    };

    let psd = if opts.annotated && opts.strips { scene.psd } else { None };
    let psd_w = match psd {
        Some(_) => px((width as f32 * 0.22).min(220.0 * s)),
        None => 0.0,
    };
    let psd_gap = if psd_w > 0.0 { px(8.0 * s) } else { 0.0 };

    let power_h = if opts.annotated && opts.strips && scene.power {
        px((height as f32 * 0.18).clamp(52.0 * s, 120.0 * s))
    } else {
        0.0
    };
    let power_gap = if power_h > 0.0 { px(8.0 * s) } else { 0.0 };

    let caption = if opts.annotated && opts.caption {
        scene.caption.trim().to_string()
    } else {
        String::new()
    };
    let caption_h = if caption.is_empty() { 0.0 } else { px(20.0 * s) };

    let plot_w = px(width as f32 - left - right - psd_w - psd_gap).max(16.0);
    let plot_h = px(height as f32 - top - bottom - power_h - power_gap - caption_h).max(16.0);
    let plot = Box2::from_size(left, top, plot_w, plot_h);

    // ── The spectrogram itself, resampled at exactly the plot's size ─────
    let (img_w, img_h) = (plot_w as usize, plot_h as usize);
    let rgba = scene.waterfall.snapshot_pixels(scene.colormap, img_w, img_h);
    if rgba.len() == img_w * img_h * 4 {
        fig.push(Item::Image {
            at: plot,
            image: Raster { w: img_w, h: img_h, rgba },
        });
    }

    // ── Axis geometry, the same mapping the widget labels with ───────────
    let wf = &scene.waterfall;
    let (sample_rate, center_freq) = (scene.sample_rate, scene.center_freq);
    let max_freq = center_freq + sample_rate / 2.0;
    let freq_range = sample_rate;
    let vis_max_freq = max_freq - wf.view_y_start as f64 * freq_range;
    let vis_min_freq = max_freq - wf.view_y_end as f64 * freq_range;
    let vis_freq_range = (vis_max_freq - vis_min_freq).max(f64::MIN_POSITIVE);

    let total_time = wf.total_seconds(sample_rate);
    let vis_time_start = wf.view_x_start as f64 * total_time;
    let vis_time_end = wf.view_x_end as f64 * total_time;
    let vis_time_range = (vis_time_end - vis_time_start).max(f64::MIN_POSITIVE);

    let grid_stroke = Stroke::new(1.0 * s, GRID);

    if opts.annotated {
        // ── Frequency ticks, down the left ───────────────────────────────
        let target = (plot_h / (55.0 * s)) as usize;
        let spacing = theme::nice_tick_spacing(vis_freq_range, target.max(3));
        let mut freq = (vis_min_freq / spacing).ceil() * spacing;
        while freq <= vis_max_freq {
            let frac = ((vis_max_freq - freq) / vis_freq_range) as f32;
            let y = plot.y0 + frac * plot_h;
            if y >= plot.y0 && y <= plot.y1 {
                fig.text(
                    pt(plot.x0 - 6.0 * s, y),
                    Anchor::RightCenter,
                    font,
                    LABEL,
                    theme::format_frequency(freq),
                );
                fig.line(
                    pt(plot.x0 - 4.0 * s, y),
                    pt(plot.x0, y),
                    Stroke::new(1.0 * s, TICK),
                );
                if opts.grid {
                    fig.line(pt(plot.x0, y), pt(plot.x1, y), grid_stroke);
                }
            }
            freq += spacing;
        }

        // ── Time ticks, across the top ───────────────────────────────────
        let target = (plot_w / (110.0 * s)) as usize;
        let spacing = theme::nice_tick_spacing(vis_time_range, target.max(3));
        let mut t = (vis_time_start / spacing).ceil() * spacing;
        while t <= vis_time_end {
            let frac = ((t - vis_time_start) / vis_time_range) as f32;
            let x = plot.x0 + frac * plot_w;
            if x >= plot.x0 && x <= plot.x1 {
                fig.text(
                    pt(x, plot.y0 - 4.0 * s),
                    Anchor::CenterBottom,
                    font,
                    LABEL,
                    theme::format_time(t),
                );
                fig.line(
                    pt(x, plot.y0 - 4.0 * s),
                    pt(x, plot.y0),
                    Stroke::new(1.0 * s, TICK),
                );
                if opts.grid {
                    fig.line(pt(x, plot.y0), pt(x, plot.y1), grid_stroke);
                }
            }
            t += spacing;
        }
    } else if opts.grid {
        // No labels asked for, but the grid was: keep the lines.
        let target = (plot_h / (55.0 * s)) as usize;
        let spacing = theme::nice_tick_spacing(vis_freq_range, target.max(3));
        let mut freq = (vis_min_freq / spacing).ceil() * spacing;
        while freq <= vis_max_freq {
            let frac = ((vis_max_freq - freq) / vis_freq_range) as f32;
            fig.line(
                pt(plot.x0, plot.y0 + frac * plot_h),
                pt(plot.x1, plot.y0 + frac * plot_h),
                grid_stroke,
            );
            freq += spacing;
        }
    }

    // ── Strips ───────────────────────────────────────────────────────────
    if let Some(show) = psd
        && psd_w > 8.0 * s
    {
        let rect = Box2::from_size(plot.x1 + psd_gap, plot.y0, psd_w, plot_h);
        draw_psd(&mut fig, scene, rect, show, small, s);
    }
    if power_h > 8.0 * s {
        let rect = Box2::from_size(plot.x0, plot.y1 + power_gap, plot_w, power_h);
        draw_power(&mut fig, scene, rect, small, s);
    }

    // ── Overlays, confined to the image ──────────────────────────────────
    if opts.overlays {
        let mut over: Vec<Item> = Vec::new();
        draw_detections(&mut over, scene, plot, s);
        draw_markers(&mut over, scene, plot, font, s);
        if !over.is_empty() {
            fig.push(Item::Clip { at: plot, items: over });
        }
    }

    // A frame belongs with the axes it encloses. Asked for the spectrogram
    // and nothing else, a border is a line of someone else's ink in the file.
    if opts.annotated {
        fig.stroke_rect(plot, Stroke::new(1.0 * s, FRAME));
    }

    // ── Colour scale ─────────────────────────────────────────────────────
    if opts.annotated {
        let bar_w = px(12.0 * s);
        let bar_left = px(plot.x1 + psd_gap + psd_w + 10.0 * s);
        if bar_left + bar_w + 4.0 * s <= width as f32 {
            let bar = Box2::from_size(bar_left, plot.y0, bar_w, plot_h);
            let ramp = scene.waterfall.shade_ramp(scene.colormap, 64);
            let stops = ramp
                .iter()
                .enumerate()
                .map(|(i, c)| (i as f32 / (ramp.len() - 1) as f32, [c[0], c[1], c[2], 255]))
                .collect();
            fig.push(Item::Gradient { at: bar, stops });
            fig.stroke_rect(bar, Stroke::new(1.0 * s, FRAME));

            let (floor, ceiling) = (scene.waterfall.floor_db, scene.waterfall.ceiling_db);
            for (frac, anchor, db) in [
                (0.0, Anchor::LeftTop, ceiling),
                (0.5, Anchor::LeftCenter, (ceiling + floor) * 0.5),
                (1.0, Anchor::LeftBottom, floor),
            ] {
                fig.text(
                    pt(bar.x1 + 5.0 * s, bar.y0 + plot_h * frac),
                    anchor,
                    font,
                    LABEL,
                    format!("{db:.0}"),
                );
            }
        }
    }

    // ── Caption ──────────────────────────────────────────────────────────
    if !caption.is_empty() {
        fig.text(
            pt(left.max(4.0 * s), height as f32 - caption_h * 0.5),
            Anchor::LeftCenter,
            small,
            DIM_LABEL,
            &caption,
        );
    }

    fig
}

/// The spectrum traces beside the image, sharing its frequency axis.
fn draw_psd(
    fig: &mut Figure,
    scene: &mut Scene<'_>,
    rect: Box2,
    show: TraceVisibility,
    font: f32,
    s: f32,
) {
    fig.fill_rect(rect, STRIP_BG);

    let wf = &mut *scene.waterfall;
    let (floor, ceiling) = (wf.floor_db, wf.ceiling_db);
    let range = (ceiling - floor) as f64;
    if range <= 0.0 {
        return;
    }

    let mut items: Vec<Item> = Vec::new();

    // ── dB grid ──────────────────────────────────────────────────────────
    let step = theme::nice_tick_spacing(range, (rect.width() / (46.0 * s)).max(2.0) as usize);
    let mut db = (floor as f64 / step).ceil() * step;
    while db <= ceiling as f64 {
        let x = rect.x0 + ((db - floor as f64) / range) as f32 * rect.width();
        items.push(Item::Line {
            a: pt(x, rect.y0),
            b: pt(x, rect.y1),
            stroke: Stroke::new(1.0 * s, STRIP_GRID),
        });
        items.push(Item::Text {
            at: pt(x, rect.y1 - 1.0 * s),
            anchor: Anchor::CenterBottom,
            size: font,
            color: DIM_LABEL,
            text: format!("{db:.0}"),
        });
        db += step;
    }

    // ── Traces ───────────────────────────────────────────────────────────
    let (view_y_start, view_y_end) = (wf.view_y_start, wf.view_y_end);
    let out_w = rect.height().max(1.0) as usize;
    let traces = wf.traces(out_w);
    let band = traces.band;
    let avg = traces.avg.clone();
    let max = traces.max.clone();

    let y_span = (view_y_end - view_y_start).max(f32::MIN_POSITIVE);
    let db_range = (ceiling - floor).max(f32::MIN_POSITIVE);
    let band_span = band.1 - band.0;
    let project = |values: &[f32]| -> Vec<Pt> {
        values
            .iter()
            .enumerate()
            .map(|(i, &db)| {
                // The trace's own bins map onto the band it covers, and that
                // band onto the view — the two steps the image goes through.
                let b = band.0 + (i as f32 + 0.5) / values.len() as f32 * band_span;
                let y_view = ((1.0 - b) - view_y_start) / y_span;
                let t = ((db - floor) / db_range).clamp(0.0, 1.0);
                pt(rect.x0 + t * rect.width(), rect.y0 + y_view * rect.height())
            })
            .collect()
    };

    for (values, color, width, on) in [
        (&max, MAX, 1.0 * s, show.max),
        (&avg, AVG, 1.2 * s, show.avg),
    ] {
        if on && values.len() >= 2 {
            items.push(Item::Polyline {
                points: project(values),
                stroke: Stroke::new(width, color),
            });
        }
    }

    fig.push(Item::Clip { at: rect, items });

    // ── Legend ───────────────────────────────────────────────────────────
    // The cursor trace is a hover readout; there is no cursor in an export.
    let mut x = rect.x0 + 4.0 * s;
    for (label, color, on) in [("avg", AVG, show.avg), ("max", MAX, show.max)] {
        if !on {
            continue;
        }
        fig.text(pt(x, rect.y0 + 2.0 * s), Anchor::LeftTop, font, color, label);
        x += font * 2.4;
    }

    fig.stroke_rect(rect, Stroke::new(1.0 * s, FRAME));
}

/// Band power over time under the image, sharing its time axis.
fn draw_power(fig: &mut Figure, scene: &mut Scene<'_>, rect: Box2, font: f32, s: f32) {
    fig.fill_rect(rect, STRIP_BG);

    let wf = &mut *scene.waterfall;
    let (view_x_start, view_x_end) = (wf.view_x_start, wf.view_x_end);
    let out_w = rect.width().max(1.0) as usize;
    let trace = wf.power_trace(out_w);
    if trace.is_empty() {
        fig.stroke_rect(rect, Stroke::new(1.0 * s, FRAME));
        return;
    }
    let db = trace.db.clone();
    let lo_env = trace.lo.clone();
    let hi_env = trace.hi.clone();
    let span = trace.span;

    // Scaled to what is in view rather than to the colour range: band power is
    // a sum over bins and sits well above any single bin's level.
    let (mut lo, mut hi) = lo_env
        .iter()
        .chain(&hi_env)
        .filter(|v| v.is_finite())
        .fold((f32::MAX, f32::MIN), |(lo, hi), &v| (lo.min(v), hi.max(v)));
    if !(lo.is_finite() && hi.is_finite()) {
        fig.stroke_rect(rect, Stroke::new(1.0 * s, FRAME));
        return;
    }
    const MIN_SPAN_DB: f32 = 6.0;
    if hi - lo < MIN_SPAN_DB {
        let mid = (hi + lo) * 0.5;
        lo = mid - MIN_SPAN_DB * 0.5;
        hi = mid + MIN_SPAN_DB * 0.5;
    } else {
        let pad = (hi - lo) * 0.08;
        lo -= pad;
        hi += pad;
    }
    let db_span = (hi - lo).max(f32::MIN_POSITIVE);

    let mut items: Vec<Item> = Vec::new();

    let step = theme::nice_tick_spacing(db_span as f64, (rect.height() / (26.0 * s)).max(2.0) as usize);
    let mut level = (lo as f64 / step).ceil() * step;
    while level <= hi as f64 {
        let y = rect.y1 - ((level - lo as f64) / db_span as f64) as f32 * rect.height();
        items.push(Item::Line {
            a: pt(rect.x0, y),
            b: pt(rect.x1, y),
            stroke: Stroke::new(1.0 * s, STRIP_GRID),
        });
        items.push(Item::Text {
            at: pt(rect.x0 + 3.0 * s, y),
            anchor: Anchor::LeftBottom,
            size: font,
            color: DIM_LABEL,
            text: format!("{level:.0}"),
        });
        level += step;
    }

    let trace_span = span.1 - span.0;
    let view_span = (view_x_end - view_x_start).max(f32::MIN_POSITIVE);
    let x_of = |i: usize| {
        let x = span.0 + (i as f32 + 0.5) / db.len() as f32 * trace_span;
        rect.x0 + (x - view_x_start) / view_span * rect.width()
    };
    let y_of = |v: f32| rect.y1 - ((v - lo) / db_span).clamp(0.0, 1.0) * rect.height();

    // The envelope as a column per point, as the strip draws it.
    let envelope = Stroke::new(1.0 * s, dim(POWER, 0.35));
    for i in 0..db.len() {
        let (low, high) = (lo_env[i], hi_env[i]);
        if !(low.is_finite() && high.is_finite()) || high - low < 0.05 {
            continue;
        }
        let x = x_of(i);
        items.push(Item::Line {
            a: pt(x, y_of(low)),
            b: pt(x, y_of(high)),
            stroke: envelope,
        });
    }
    items.push(Item::Polyline {
        points: db.iter().enumerate().map(|(i, &v)| pt(x_of(i), y_of(v))).collect(),
        stroke: Stroke::new(1.2 * s, POWER),
    });

    fig.push(Item::Clip { at: rect, items });
    fig.text(
        pt(rect.x1 - 4.0 * s, rect.y0 + 1.0 * s),
        Anchor::RightTop,
        font,
        dim(POWER, 0.8),
        "band power",
    );
    fig.stroke_rect(rect, Stroke::new(1.0 * s, FRAME));
}

/// Outline the bursts the detector found, as the display does.
fn draw_detections(items: &mut Vec<Item>, scene: &mut Scene<'_>, plot: Box2, s: f32) {
    let Some(view) = scene.detect else { return };
    let wf = &mut *scene.waterfall;
    let (x0, x1) = (wf.view_x_start, wf.view_x_end);
    let (y0, y1) = (wf.view_y_start, wf.view_y_end);
    let x_span = (x1 - x0).max(f32::MIN_POSITIVE);
    let y_span = (y1 - y0).max(f32::MIN_POSITIVE);
    let to_page = |x: f32, band: f32| {
        pt(
            plot.x0 + (x - x0) / x_span * plot.width(),
            plot.y0 + ((1.0 - band) - y0) / y_span * plot.height(),
        )
    };

    let out_w = plot.width().max(1.0) as usize;
    let detections = wf.detections(out_w, &view.settings);
    for (i, channel) in detections.channels.iter().enumerate() {
        let picked = view.selected == Some(i);
        // A carrier's box spans the whole view; drawn unasked it is a frame
        // around the image rather than a useful mark.
        if channel.continuous && !picked {
            continue;
        }
        let stroke = if picked {
            Stroke::new(1.5 * s, BURST_PICKED)
        } else {
            Stroke::new(1.0 * s, BURST)
        };
        for burst in &channel.bursts {
            let a = to_page(burst.x0, burst.band_hi);
            let b = to_page(burst.x1, burst.band_lo);
            items.push(Item::Rect {
                at: Box2::new(a.x, a.y, b.x, b.y).expand(1.5 * s),
                fill: None,
                stroke: Some(stroke),
            });
        }
    }
}

/// The measured region and the M1/M2 markers.
fn draw_markers(items: &mut Vec<Item>, scene: &Scene<'_>, plot: Box2, font: f32, s: f32) {
    let wf = &*scene.waterfall;
    let to_page = |x: f32, band: f32| {
        let (fx, fy) = wf.data_to_view(x, band);
        pt(plot.x0 + fx * plot.width(), plot.y0 + fy * plot.height())
    };

    if let Some(sel) = scene.markers.selection {
        let a = to_page(sel.x0, sel.band_hi);
        let b = to_page(sel.x1, sel.band_lo);
        let at = Box2::new(a.x, a.y, b.x, b.y).intersect(&plot);
        if !at.is_empty() {
            items.push(Item::Rect {
                at,
                fill: Some(SELECTION_FILL),
                stroke: Some(Stroke::new(1.0 * s, SELECTION_EDGE)),
            });
        }
    }

    for (i, marker) in scene.markers.markers.iter().enumerate() {
        let Some(marker) = marker else { continue };
        let p = to_page(marker.x, marker.band);
        if !plot.expand(2.0).intersect(&Box2::new(p.x, p.y, p.x, p.y).expand(0.5)).is_empty() {
            let color = marker_color(i);
            let stroke = Stroke::new(1.0 * s, color);
            let arm = 7.0 * s;
            items.push(Item::Line { a: pt(p.x - arm, p.y), b: pt(p.x + arm, p.y), stroke });
            items.push(Item::Line { a: pt(p.x, p.y - arm), b: pt(p.x, p.y + arm), stroke });
            items.push(Item::Text {
                at: pt(p.x + 8.0 * s, p.y - 8.0 * s),
                anchor: Anchor::LeftBottom,
                size: font,
                color,
                text: format!("M{}", i + 1),
            });
        }
    }
}

/// Scale a colour towards black, as egui's `gamma_multiply` does for opaque
/// colours.
fn dim(c: Rgba, factor: f32) -> Rgba {
    [
        (c[0] as f32 * factor) as u8,
        (c[1] as f32 * factor) as u8,
        (c[2] as f32 * factor) as u8,
        c[3],
    ]
}
