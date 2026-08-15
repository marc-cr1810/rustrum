//! The power-over-time strip below the waterfall.
//!
//! The counterpart to the PSD strip: that shares the spectrogram's frequency
//! axis, this shares its time axis. It plots the power in the visible band as
//! it changes, which is where burst structure, duty cycle and keying show up
//! as shapes rather than as texture in the image.

use eframe::egui;

use crate::ui::theme;
use crate::ui::waterfall::PowerTrace;

const TRACE_COLOR: egui::Color32 = egui::Color32::from_rgb(150, 220, 160);

/// Smallest dB range the strip will scale to. A flat trace stretched to fill
/// the height would turn a quiet noise floor into dramatic-looking hash.
const MIN_SPAN_DB: f32 = 6.0;

/// Draw the strip into `rect`, which spans exactly the waterfall's columns.
///
/// `view_x_start` and `view_x_end` are the visible time range as file
/// fractions, so the trace lines up with the image column for column.
pub fn draw_power(
    painter: &egui::Painter,
    rect: egui::Rect,
    trace: &PowerTrace,
    view_x_start: f32,
    view_x_end: f32,
) {
    let font = egui::FontId::monospace(9.0);
    let label_color = egui::Color32::from_rgb(150, 158, 180);

    painter.rect_filled(rect, 0.0, egui::Color32::from_rgb(12, 12, 18));
    painter.rect_stroke(
        rect,
        0.0,
        egui::Stroke::new(1.0_f32, egui::Color32::from_rgb(70, 74, 92)),
        egui::StrokeKind::Outside,
    );

    if trace.is_empty() {
        return;
    }

    // Scale to what is actually in view rather than to the colour range: band
    // power is a sum over bins, so it sits well above any single bin's level
    // and would otherwise be pinned to the top of the strip. The envelope sets
    // the range, so a burst's floor and peak both stay on screen.
    let (mut lo, mut hi) = trace
        .lo
        .iter()
        .chain(&trace.hi)
        .filter(|v| v.is_finite())
        .fold((f32::MAX, f32::MIN), |(lo, hi), &v| (lo.min(v), hi.max(v)));
    if !(lo.is_finite() && hi.is_finite()) {
        return;
    }
    if hi - lo < MIN_SPAN_DB {
        let mid = (hi + lo) * 0.5;
        lo = mid - MIN_SPAN_DB * 0.5;
        hi = mid + MIN_SPAN_DB * 0.5;
    } else {
        let pad = (hi - lo) * 0.08;
        lo -= pad;
        hi += pad;
    }
    let span = (hi - lo).max(f32::MIN_POSITIVE);

    // ── dB grid ─────────────────────────────────────────────────────
    let step = theme::nice_tick_spacing(span as f64, (rect.height() / 26.0).max(2.0) as usize);
    let grid = egui::Stroke::new(1.0_f32, egui::Color32::from_rgba_unmultiplied(190, 200, 235, 26));
    // Clipped, so a gridline near the top does not hang its label over the
    // spectrogram above.
    let clip = painter.with_clip_rect(rect);
    let mut db = (lo as f64 / step).ceil() * step;
    while db <= hi as f64 {
        let y = rect.max.y - ((db - lo as f64) / span as f64) as f32 * rect.height();
        clip.line_segment([egui::pos2(rect.min.x, y), egui::pos2(rect.max.x, y)], grid);
        clip.text(
            egui::pos2(rect.min.x + 3.0, y),
            egui::Align2::LEFT_BOTTOM,
            format!("{db:.0}"),
            font.clone(),
            label_color,
        );
        db += step;
    }

    // ── Trace ───────────────────────────────────────────────────────
    let (span_lo, span_hi) = trace.span;
    let trace_span = span_hi - span_lo;
    let view_span = (view_x_end - view_x_start).max(f32::MIN_POSITIVE);

    let x_of = |i: usize| {
        let x = span_lo + (i as f32 + 0.5) / trace.db.len() as f32 * trace_span;
        rect.min.x + (x - view_x_start) / view_span * rect.width()
    };
    let y_of = |db: f32| rect.max.y - ((db - lo) / span).clamp(0.0, 1.0) * rect.height();

    // The envelope first, as a column per point: a filled shape would need the
    // outline built forwards and back, and this reads the same.
    let envelope = egui::Stroke::new(1.0_f32, TRACE_COLOR.gamma_multiply(0.35));
    for i in 0..trace.db.len() {
        let (low, high) = (trace.lo[i], trace.hi[i]);
        if !(low.is_finite() && high.is_finite()) || high - low < 0.05 {
            continue;
        }
        let x = x_of(i);
        clip.line_segment([egui::pos2(x, y_of(low)), egui::pos2(x, y_of(high))], envelope);
    }

    let points: Vec<egui::Pos2> = trace
        .db
        .iter()
        .enumerate()
        .map(|(i, &db)| egui::pos2(x_of(i), y_of(db)))
        .collect();
    clip.add(egui::Shape::line(points, egui::Stroke::new(1.2_f32, TRACE_COLOR)));
    clip.text(
        egui::pos2(rect.max.x - 4.0, rect.min.y + 1.0),
        egui::Align2::RIGHT_TOP,
        "band power",
        font,
        TRACE_COLOR.gamma_multiply(0.8),
    );
}
