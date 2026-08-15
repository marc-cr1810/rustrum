//! The PSD strip beside the waterfall.
//!
//! Frequency runs down the strip exactly as it does on the spectrogram, and
//! power runs across it over the same dB range the colours use. Sharing the
//! frequency axis is the point: a bump in the trace lines up, row for row, with
//! the signal that produced it.

use eframe::egui;

use crate::ui::theme;
use crate::ui::waterfall::PsdTraces;

/// Which traces the strip is showing.
#[derive(Clone, Copy, PartialEq)]
pub struct TraceVisibility {
    pub avg: bool,
    pub max: bool,
    pub cursor: bool,
}

impl Default for TraceVisibility {
    fn default() -> Self {
        Self { avg: true, max: true, cursor: true }
    }
}

const AVG_COLOR: egui::Color32 = egui::Color32::from_rgb(120, 190, 255);
const MAX_COLOR: egui::Color32 = egui::Color32::from_rgb(255, 170, 110);
const CURSOR_COLOR: egui::Color32 = egui::Color32::from_rgb(235, 240, 255);

/// Everything the strip needs about the view it belongs to.
pub struct PsdView<'a> {
    pub traces: &'a PsdTraces,
    /// The spectrum under the cursor, over the same bins as the traces.
    pub cursor: Option<&'a [f32]>,
    /// Visible band as view fractions, matching the waterfall's y axis.
    pub view_y_start: f32,
    pub view_y_end: f32,
    pub floor_db: f32,
    pub ceiling_db: f32,
    pub show: TraceVisibility,
}

/// Draw the strip into `rect`, which spans exactly the waterfall's rows.
pub fn draw_psd(painter: &egui::Painter, rect: egui::Rect, view: &PsdView<'_>) {
    let font = egui::FontId::monospace(9.0);
    let label_color = egui::Color32::from_rgb(150, 158, 180);

    painter.rect_filled(rect, 0.0, egui::Color32::from_rgb(12, 12, 18));

    // ── dB grid ─────────────────────────────────────────────────────
    let range = (view.ceiling_db - view.floor_db) as f64;
    if range <= 0.0 {
        return;
    }
    let step = theme::nice_tick_spacing(range, (rect.width() / 46.0).max(2.0) as usize);
    let grid = egui::Stroke::new(1.0_f32, egui::Color32::from_rgba_unmultiplied(190, 200, 235, 26));

    let mut db = (view.floor_db as f64 / step).ceil() * step;
    while db <= view.ceiling_db as f64 {
        let x = rect.min.x + ((db - view.floor_db as f64) / range) as f32 * rect.width();
        painter.line_segment(
            [egui::pos2(x, rect.min.y), egui::pos2(x, rect.max.y)],
            grid,
        );
        painter.text(
            egui::pos2(x, rect.max.y - 1.0),
            egui::Align2::CENTER_BOTTOM,
            format!("{db:.0}"),
            font.clone(),
            label_color,
        );
        db += step;
    }

    // ── Traces ──────────────────────────────────────────────────────
    let clip = painter.with_clip_rect(rect);
    let traces = view.traces;
    if !traces.is_empty() {
        if view.show.max {
            polyline(&clip, rect, view, &traces.max, MAX_COLOR, 1.0);
        }
        if view.show.avg {
            polyline(&clip, rect, view, &traces.avg, AVG_COLOR, 1.2);
        }
        if view.show.cursor
            && let Some(cursor) = view.cursor
            && cursor.len() == traces.avg.len()
        {
            polyline(&clip, rect, view, cursor, CURSOR_COLOR, 1.0);
        }
    }

    // ── Legend ──────────────────────────────────────────────────────
    let mut x = rect.min.x + 4.0;
    for (label, color, on) in [
        ("avg", AVG_COLOR, view.show.avg),
        ("max", MAX_COLOR, view.show.max),
        ("cur", CURSOR_COLOR, view.show.cursor && view.cursor.is_some()),
    ] {
        if !on {
            continue;
        }
        let galley = painter.layout_no_wrap(label.to_string(), font.clone(), color);
        painter.galley(egui::pos2(x, rect.min.y + 2.0), galley.clone(), color);
        x += galley.size().x + 6.0;
    }

    painter.rect_stroke(
        rect,
        0.0,
        egui::Stroke::new(1.0_f32, egui::Color32::from_rgb(70, 74, 92)),
        egui::StrokeKind::Outside,
    );
}

/// Plot one trace: dB across the strip, frequency down it.
fn polyline(
    painter: &egui::Painter,
    rect: egui::Rect,
    view: &PsdView<'_>,
    values: &[f32],
    color: egui::Color32,
    width: f32,
) {
    if values.len() < 2 {
        return;
    }
    let (band_lo, band_hi) = view.traces.band;
    let band_span = band_hi - band_lo;
    let y_span = (view.view_y_end - view.view_y_start).max(f32::MIN_POSITIVE);
    let db_range = (view.ceiling_db - view.floor_db).max(f32::MIN_POSITIVE);

    let points: Vec<egui::Pos2> = values
        .iter()
        .enumerate()
        .map(|(i, &db)| {
            // The trace's own bins map onto the band it covers, and that band
            // maps onto the view — the same two steps the image goes through.
            let band = band_lo + (i as f32 + 0.5) / values.len() as f32 * band_span;
            let y_view = ((1.0 - band) - view.view_y_start) / y_span;
            let t = ((db - view.floor_db) / db_range).clamp(0.0, 1.0);
            egui::pos2(
                rect.min.x + t * rect.width(),
                rect.min.y + y_view * rect.height(),
            )
        })
        .collect();

    painter.add(egui::Shape::line(points, egui::Stroke::new(width, color)));
}
