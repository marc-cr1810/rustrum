//! Markers and region measurement over the spectrogram.
//!
//! Positions are kept in data coordinates — a fraction of the file along time,
//! a fraction of the spectrum along frequency — so markers and selections stay
//! on the signal they were placed on through any amount of zooming and panning.

use eframe::egui;

use crate::dsp::measure::{self, BandMeasurement};
use crate::ui::theme;
use crate::ui::waterfall::WaterfallState;

/// How far a marker will move to land on a peak, in pixels. Frequency gets more
/// room than time: it is the axis a signal has structure on.
const SNAP_X_PX: i32 = 2;
const SNAP_Y_PX: i32 = 8;

/// A point of interest on the spectrogram.
#[derive(Clone, Copy, PartialEq)]
pub struct Marker {
    /// Fraction of the file.
    pub x: f32,
    /// Fraction of the spectrum, 0 at -fs/2.
    pub band: f32,
    pub db: f32,
}

/// A dragged-out rectangle, corners ordered.
#[derive(Clone, Copy, PartialEq)]
pub struct Selection {
    pub x0: f32,
    pub x1: f32,
    pub band_lo: f32,
    pub band_hi: f32,
}

impl Selection {
    fn from_corners(a: (f32, f32), b: (f32, f32)) -> Self {
        Self {
            x0: a.0.min(b.0),
            x1: a.0.max(b.0),
            band_lo: a.1.min(b.1),
            band_hi: a.1.max(b.1),
        }
    }

    /// Big enough to be a deliberate drag rather than a slipped click.
    fn is_meaningful(&self) -> bool {
        self.x1 - self.x0 > 1e-5 && self.band_hi - self.band_lo > 1e-5
    }
}

/// Markers, the current selection, and the measurement taken from it.
#[derive(Default)]
pub struct MarkerState {
    /// M1 and M2. A delta readout appears once both are placed.
    pub markers: [Option<Marker>; 2],
    pub selection: Option<Selection>,
    /// Cached measurement, and what it was measured from.
    stats: Option<BandMeasurement>,
    stats_for: Option<(Selection, u64)>,
}

impl MarkerState {
    pub fn clear(&mut self) {
        self.markers = [None, None];
        self.selection = None;
        self.stats = None;
        self.stats_for = None;
    }

    /// Force the next [`Self::refresh_stats`] to measure again, for a change
    /// the cache key cannot see — the sample rate and centre frequency turn
    /// bins into hertz, so the readout is wrong until it is retaken.
    pub fn invalidate_stats(&mut self) {
        self.stats_for = None;
    }

    /// Place, drag and clear markers and selections.
    ///
    /// Left click drops M1 and shift-left drops M2, both snapping to the
    /// strongest point nearby unless alt is held. Right-dragging sweeps out a
    /// region to measure; a right click on its own clears it.
    pub fn handle_input(
        &mut self,
        response: &egui::Response,
        rect: egui::Rect,
        waterfall: &WaterfallState,
    ) {
        if !waterfall.has_data() {
            return;
        }
        let to_data = |pos: egui::Pos2| {
            let fx = ((pos.x - rect.min.x) / rect.width()).clamp(0.0, 1.0);
            let fy = ((pos.y - rect.min.y) / rect.height()).clamp(0.0, 1.0);
            waterfall.view_to_data(fx, fy)
        };

        let (shift, alt) = response
            .ctx
            .input(|i| (i.modifiers.shift, i.modifiers.alt));

        // ── Markers ─────────────────────────────────────────────────
        if response.clicked()
            && let Some(pos) = response.interact_pointer_pos()
            && rect.contains(pos)
        {
            let (x, band) = to_data(pos);
            let (x, band) = if alt {
                (x, band)
            } else {
                snap_to_peak(waterfall, rect, x, band)
            };
            let slot = usize::from(shift);
            self.markers[slot] = Some(Marker {
                x,
                band,
                db: waterfall.value_at_data(x, band),
            });
        }

        // ── Region selection ────────────────────────────────────────
        // The corner comes from where the button went down rather than from
        // where the drag was first noticed: egui only reports a drag once the
        // pointer has moved past its threshold, by which point the pointer has
        // already left the corner the user meant.
        if response.dragged_by(egui::PointerButton::Secondary)
            && let (Some(origin), Some(now)) = (
                response.ctx.input(|i| i.pointer.press_origin()),
                response.interact_pointer_pos(),
            )
        {
            let selection = Selection::from_corners(to_data(origin), to_data(now));
            self.selection = selection.is_meaningful().then_some(selection);
        }

        // A right click that went nowhere clears the region.
        if response.clicked_by(egui::PointerButton::Secondary) {
            self.selection = None;
        }
    }

    /// Measure the selection, reusing the last result while it still applies.
    ///
    /// A wide selection covers a lot of data, so this only runs when the region
    /// or the underlying analysis has actually changed.
    pub fn refresh_stats(&mut self, waterfall: &WaterfallState, sample_rate: f64, center_freq: f64) {
        let Some(selection) = self.selection else {
            self.stats = None;
            self.stats_for = None;
            return;
        };

        let key = (selection, waterfall.data_epoch());
        if self.stats_for == Some(key) {
            return;
        }

        self.stats = waterfall
            .region_trace(selection.x0, selection.x1, selection.band_lo, selection.band_hi)
            .and_then(|(trace, band)| {
                let bin_hz = (band.1 - band.0) as f64 / trace.len() as f64 * sample_rate;
                let first_hz = center_freq + (band.0 as f64 - 0.5) * sample_rate;
                measure::measure_band(&trace, first_hz, bin_hz)
            });
        self.stats_for = Some(key);
    }

    /// Draw markers, the selection, and their readouts.
    pub fn draw(
        &self,
        painter: &egui::Painter,
        rect: egui::Rect,
        waterfall: &WaterfallState,
        sample_rate: f64,
        center_freq: f64,
    ) {
        let to_screen = |x: f32, band: f32| {
            let (fx, fy) = waterfall.data_to_view(x, band);
            egui::pos2(rect.min.x + fx * rect.width(), rect.min.y + fy * rect.height())
        };

        // ── Selection rectangle ─────────────────────────────────────
        if let Some(sel) = self.selection {
            let a = to_screen(sel.x0, sel.band_hi);
            let b = to_screen(sel.x1, sel.band_lo);
            let sel_rect = egui::Rect::from_min_max(a, b).intersect(rect);
            painter.rect_filled(
                sel_rect,
                0.0,
                egui::Color32::from_rgba_unmultiplied(120, 170, 255, 28),
            );
            painter.rect_stroke(
                sel_rect,
                0.0,
                egui::Stroke::new(1.0_f32, egui::Color32::from_rgb(150, 190, 255)),
                egui::StrokeKind::Inside,
            );
        }

        // ── Markers ─────────────────────────────────────────────────
        for (i, marker) in self.markers.iter().enumerate() {
            let Some(marker) = marker else { continue };
            let pos = to_screen(marker.x, marker.band);
            if !rect.expand(2.0).contains(pos) {
                continue;
            }
            let color = marker_color(i);

            painter.line_segment(
                [egui::pos2(pos.x - 7.0, pos.y), egui::pos2(pos.x + 7.0, pos.y)],
                egui::Stroke::new(1.0_f32, color),
            );
            painter.line_segment(
                [egui::pos2(pos.x, pos.y - 7.0), egui::pos2(pos.x, pos.y + 7.0)],
                egui::Stroke::new(1.0_f32, color),
            );
            painter.circle_stroke(pos, 4.0, egui::Stroke::new(1.0_f32, color));
            painter.text(
                egui::pos2(pos.x + 8.0, pos.y - 8.0),
                egui::Align2::LEFT_BOTTOM,
                format!("M{}", i + 1),
                egui::FontId::monospace(10.0),
                color,
            );
        }

        // ── Readout ─────────────────────────────────────────────────
        let lines = self.readout(waterfall, sample_rate, center_freq);
        if lines.is_empty() {
            return;
        }

        let font = egui::FontId::monospace(11.0);
        let galleys: Vec<_> = lines
            .iter()
            .map(|(text, color)| painter.layout_no_wrap(text.clone(), font.clone(), *color))
            .collect();
        let width = galleys.iter().map(|g| g.size().x).fold(0.0_f32, f32::max);
        let height: f32 = galleys.iter().map(|g| g.size().y).sum();
        let pad = egui::vec2(7.0, 5.0);

        let origin = rect.min + egui::vec2(8.0, 8.0);
        let bg = egui::Rect::from_min_size(origin, egui::vec2(width, height) + pad * 2.0);
        painter.rect_filled(bg, 3.0, egui::Color32::from_black_alpha(205));
        painter.rect_stroke(
            bg,
            3.0,
            egui::Stroke::new(1.0_f32, egui::Color32::from_rgb(70, 74, 92)),
            egui::StrokeKind::Inside,
        );

        let mut y = origin.y + pad.y;
        for (galley, (_, color)) in galleys.into_iter().zip(&lines) {
            let line_height = galley.size().y;
            painter.galley(egui::pos2(origin.x + pad.x, y), galley, *color);
            y += line_height;
        }
    }

    /// Mark where the markers and selection fall on a strip that shares the
    /// waterfall's time axis, so the two line up by eye.
    pub fn draw_time_lines(
        &self,
        painter: &egui::Painter,
        rect: egui::Rect,
        waterfall: &WaterfallState,
    ) {
        let x_of = |x: f32| {
            let (fx, _) = waterfall.data_to_view(x, 0.0);
            rect.min.x + fx * rect.width()
        };
        let clip = painter.with_clip_rect(rect);

        if let Some(sel) = self.selection {
            let (a, b) = (x_of(sel.x0), x_of(sel.x1));
            clip.rect_filled(
                egui::Rect::from_min_max(egui::pos2(a, rect.min.y), egui::pos2(b, rect.max.y)),
                0.0,
                egui::Color32::from_rgba_unmultiplied(120, 170, 255, 24),
            );
        }

        for (i, marker) in self.markers.iter().enumerate() {
            let Some(marker) = marker else { continue };
            let x = x_of(marker.x);
            clip.line_segment(
                [egui::pos2(x, rect.min.y), egui::pos2(x, rect.max.y)],
                egui::Stroke::new(1.0_f32, marker_color(i).gamma_multiply(0.7)),
            );
        }
    }

    /// The readout lines: marker positions, their delta, and region stats.
    fn readout(
        &self,
        waterfall: &WaterfallState,
        sample_rate: f64,
        center_freq: f64,
    ) -> Vec<(String, egui::Color32)> {
        let mut lines = Vec::new();
        let plain = egui::Color32::from_rgb(225, 230, 245);
        let dim = egui::Color32::from_rgb(150, 158, 180);

        let to_hz = |band: f32| center_freq + (band as f64 - 0.5) * sample_rate;
        let to_time = |x: f32| x as f64 * waterfall.total_seconds(sample_rate);

        for (i, marker) in self.markers.iter().enumerate() {
            let Some(m) = marker else { continue };
            lines.push((
                format!(
                    "M{}  {:>13}  t={:>10}  {:>7.1} dB",
                    i + 1,
                    theme::format_frequency(to_hz(m.band)),
                    theme::format_time(to_time(m.x)),
                    m.db,
                ),
                marker_color(i),
            ));
        }

        if let (Some(a), Some(b)) = (self.markers[0], self.markers[1]) {
            let df = to_hz(b.band) - to_hz(a.band);
            let dt = to_time(b.x) - to_time(a.x);
            lines.push((
                format!(
                    "Δ   {:>13}  Δt={:>9}  {:>7.1} dB",
                    theme::format_frequency(df),
                    theme::format_time(dt.abs()),
                    b.db - a.db,
                ),
                plain,
            ));
            // The reciprocal of a time delta is what turns a pair of markers
            // into a symbol-rate or hop-rate measurement.
            if dt.abs() > 0.0 {
                lines.push((
                    format!("    1/Δt = {}", theme::format_frequency(1.0 / dt.abs())),
                    dim,
                ));
            }
        }

        if let (Some(sel), Some(stats)) = (self.selection, self.stats) {
            let span_hz = (sel.band_hi - sel.band_lo) as f64 * sample_rate;
            let span_s = (sel.x1 - sel.x0) as f64 * waterfall.total_seconds(sample_rate);
            if !lines.is_empty() {
                lines.push((String::new(), dim));
            }
            lines.push((
                format!(
                    "Region {} × {}",
                    theme::format_frequency(span_hz),
                    theme::format_time(span_s),
                ),
                plain,
            ));
            lines.push((
                format!(
                    "  peak   {:>7.1} dB  @ {}",
                    stats.peak_db,
                    theme::format_frequency(stats.peak_hz),
                ),
                plain,
            ));
            lines.push((
                format!(
                    "  OBW99  {:>13}  @ {}",
                    theme::format_frequency(stats.obw_hz),
                    theme::format_frequency(stats.obw_center_hz),
                ),
                plain,
            ));
            lines.push((
                format!("  -3 dB  {:>13}", theme::format_frequency(stats.bw3_hz)),
                plain,
            ));
            lines.push((
                format!(
                    "  noise  {:>7.1} dB/bin   SNR {:.1} dB",
                    stats.noise_db, stats.snr_db,
                ),
                dim,
            ));
            lines.push((
                format!("  power  {:>7.1} dBFS in band", stats.total_db),
                dim,
            ));
        }

        lines
    }
}

fn marker_color(index: usize) -> egui::Color32 {
    if index == 0 {
        egui::Color32::from_rgb(255, 214, 102)
    } else {
        egui::Color32::from_rgb(126, 231, 255)
    }
}

/// Move a point onto the strongest cell in its immediate neighbourhood.
///
/// The search is sized in pixels, so it always feels the same: a click lands on
/// the peak you were aiming at rather than a shoulder a pixel away, at any zoom.
fn snap_to_peak(
    waterfall: &WaterfallState,
    rect: egui::Rect,
    x: f32,
    band: f32,
) -> (f32, f32) {
    let (x_span, y_span) = waterfall.view_span();
    let x_step = x_span / rect.width().max(1.0);
    let band_step = y_span / rect.height().max(1.0);

    let mut best = (x, band, f32::NEG_INFINITY);
    for dy in -SNAP_Y_PX..=SNAP_Y_PX {
        for dx in -SNAP_X_PX..=SNAP_X_PX {
            let sx = (x + dx as f32 * x_step).clamp(0.0, 1.0);
            let sb = (band + dy as f32 * band_step).clamp(0.0, 1.0);
            let db = waterfall.value_at_data(sx, sb);
            if db > best.2 {
                best = (sx, sb, db);
            }
        }
    }
    (best.0, best.1)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::colormap;
    use crate::dsp::spectrum::Spectrogram;
    use crate::ui::waterfall::{DisplayOptions, WaterfallState};

    const BINS: usize = 64;
    const HOP: usize = 512;
    const TONE_BIN: usize = 3 * BINS / 4;
    const SCREEN: egui::Vec2 = egui::vec2(1200.0, 800.0);

    /// The waterfall's own margins, which a zero-margin panel makes exact.
    fn waterfall_rect() -> egui::Rect {
        egui::Rect::from_min_max(
            egui::pos2(92.0, 20.0),
            egui::pos2(SCREEN.x - 64.0, SCREEN.y - 4.0),
        )
    }

    fn waterfall_with_tone() -> WaterfallState {
        let frames: Vec<Vec<f32>> = (0..2000)
            .map(|_| {
                (0..BINS)
                    .map(|b| if b == TONE_BIN { -10.0 } else { -90.0 })
                    .collect()
            })
            .collect();
        let mut w = WaterfallState::new();
        w.load_frames(Spectrogram::from_rows(frames), HOP);
        w
    }

    /// Where a point in the data lands on screen.
    fn screen_pos(w: &WaterfallState, x: f32, band: f32) -> egui::Pos2 {
        let rect = waterfall_rect();
        let (fx, fy) = w.data_to_view(x, band);
        egui::pos2(rect.min.x + fx * rect.width(), rect.min.y + fy * rect.height())
    }

    /// Run one frame with the given pointer events.
    fn frame(
        ctx: &egui::Context,
        w: &mut WaterfallState,
        markers: &mut MarkerState,
        events: Vec<egui::Event>,
    ) {
        let cmap = colormap::default_colormap();
        let input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(egui::pos2(0.0, 0.0), SCREEN)),
            events,
            ..Default::default()
        };
        let _ = ctx.run(input, |ctx| {
            egui::CentralPanel::default()
                .frame(egui::Frame::NONE)
                .show(ctx, |ui| {
                    w.draw(
                        ui,
                        cmap.as_ref(),
                        &DisplayOptions {
                            sample_rate: 2_400_000.0,
                            center_freq: 915_000_000.0,
                            psd: None,
                            power: false,
                            detect: None,
                        },
                        markers,
                    );
                });
        });
    }

    fn click(pos: egui::Pos2, button: egui::PointerButton, pressed: bool) -> Vec<egui::Event> {
        vec![
            egui::Event::PointerMoved(pos),
            egui::Event::PointerButton {
                pos,
                button,
                pressed,
                modifiers: egui::Modifiers::default(),
            },
        ]
    }

    #[test]
    fn clicking_drops_a_marker_on_the_nearest_peak() {
        let ctx = egui::Context::default();
        let mut w = waterfall_with_tone();
        let mut markers = MarkerState::default();

        // Aim a few pixels off the tone; the marker should still land on it.
        let tone_band = (TONE_BIN as f32 + 0.5) / BINS as f32;
        let aim = screen_pos(&w, 0.5, tone_band) + egui::vec2(0.0, -4.0);

        // egui matches a press to whatever the previous frame put under the
        // pointer, so the display has to exist before the click arrives.
        frame(&ctx, &mut w, &mut markers, vec![egui::Event::PointerMoved(aim)]);
        frame(&ctx, &mut w, &mut markers, click(aim, egui::PointerButton::Primary, true));
        frame(&ctx, &mut w, &mut markers, click(aim, egui::PointerButton::Primary, false));

        let marker = markers.markers[0].expect("left click should place M1");
        assert!(markers.markers[1].is_none(), "M2 placed without shift");
        assert!(
            (marker.band - tone_band).abs() < 0.5 / BINS as f32,
            "marker landed at {} rather than on the tone at {tone_band}",
            marker.band,
        );
        assert!(
            (marker.db - -10.0).abs() < 0.1,
            "marker reads {} dB, not the tone's level",
            marker.db,
        );
    }

    #[test]
    fn right_dragging_measures_a_region() {
        let ctx = egui::Context::default();
        let mut w = waterfall_with_tone();
        let mut markers = MarkerState::default();

        let tone_band = (TONE_BIN as f32 + 0.5) / BINS as f32;
        let from = screen_pos(&w, 0.2, tone_band + 0.1);
        let to = screen_pos(&w, 0.6, tone_band - 0.1);

        frame(&ctx, &mut w, &mut markers, vec![egui::Event::PointerMoved(from)]);
        frame(&ctx, &mut w, &mut markers, click(from, egui::PointerButton::Secondary, true));
        frame(&ctx, &mut w, &mut markers, vec![egui::Event::PointerMoved(to)]);
        frame(&ctx, &mut w, &mut markers, click(to, egui::PointerButton::Secondary, false));

        let selection = markers.selection.expect("right drag should select a region");
        assert!((selection.x0 - 0.2).abs() < 0.01 && (selection.x1 - 0.6).abs() < 0.01);
        assert!(markers.markers[0].is_none(), "a right drag should not place markers");

        // The measurement is taken while drawing, so it is already waiting.
        let stats = markers.stats.expect("a selection should be measured");
        assert!(
            (stats.peak_db - -10.0).abs() < 0.5,
            "peak measured at {} dB, tone is at -10",
            stats.peak_db,
        );
        // One bin of tone in a band of noise: the occupied bandwidth is one bin.
        let bin_hz = 2_400_000.0 / BINS as f64;
        assert!(
            (stats.obw_hz - bin_hz).abs() < bin_hz * 0.5,
            "occupied bandwidth {} Hz, expected about one {bin_hz} Hz bin",
            stats.obw_hz,
        );
        assert!(stats.snr_db > 70.0, "SNR only {} dB", stats.snr_db);

        // A plain right click puts it away again.
        frame(&ctx, &mut w, &mut markers, click(to, egui::PointerButton::Secondary, true));
        frame(&ctx, &mut w, &mut markers, click(to, egui::PointerButton::Secondary, false));
        assert!(markers.selection.is_none(), "right click should clear the region");
    }
}
