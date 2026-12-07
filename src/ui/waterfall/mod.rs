//! The spectrogram display.
//!
//! Frequency on the Y axis (bottom = -fs/2, top = +fs/2), time on the X axis.
//! The image is resampled for the visible region at the widget's own pixel
//! resolution whenever the view changes, so zooming out box-averages instead of
//! aliasing and zooming in reveals real detail — asking the worker for a finer
//! analysis of the visible slice when it has to.
//!
//! The parts live next door: [`layers`] holds the storage and the reductions
//! taken off it, [`plan`] decides when a finer analysis is needed and what to
//! ask for, and [`render`] turns the chosen layer into pixels. What is left
//! here is the state itself and the drawing of the display around the image.

mod layers;
mod plan;
mod render;

#[cfg(test)]
mod fixtures;

pub use layers::{Detections, PowerTrace, PsdTraces};
pub use plan::DetailRequest;

use std::time::Instant;

use eframe::egui;

use eframe::egui::emath::GuiRounding;

use crate::colormap::Colormap;
use crate::dsp::detect::DetectSettings;
use crate::dsp::fft::min_analyzable_samples;
use crate::dsp::spectrum::Spectrogram;
use crate::ui::markers::MarkerState;
use crate::ui::psd::TraceVisibility;
use crate::ui::theme;

use layers::{DetailLayer, DetectKey, Level, TraceKey};
use render::{RenderKey, SHADE_STEPS, shade_table};

/// What to draw alongside the spectrogram, and the axes to label it with.
pub struct DisplayOptions {
    pub sample_rate: f64,
    pub center_freq: f64,
    /// Show the PSD strip, and which of its traces.
    pub psd: Option<TraceVisibility>,
    /// Show the power-over-time strip.
    pub power: bool,
    /// Outline detected bursts, at these settings, with one channel picked out.
    pub detect: Option<DetectView>,
}

/// How to draw detections over the image.
#[derive(Clone, Copy)]
pub struct DetectView {
    pub settings: DetectSettings,
    /// Index into the channel list. Its bursts are drawn brightly and the rest
    /// are dimmed — with a busy capture, every box at equal weight is noise.
    pub selected: Option<usize>,
}

/// Upper bound on the texture we upload, guarding against huge windows / DPI.
/// The backend's own limit is honoured too, whichever is smaller.
const MAX_TEX_DIM: usize = 4096;

/// Narrowest view either axis will zoom to, as a fraction of the whole. Keeps
/// a degenerate view — one with nothing in it — off the screen.
const MIN_VIEW_SPAN: f32 = 1e-4;

/// Order a range, hold it to at least `min` wide, and keep it inside 0..1.
fn clamp_span(start: f32, end: f32, min: f32) -> (f32, f32) {
    let (lo, hi) = if start <= end { (start, end) } else { (end, start) };
    let min = min.clamp(0.0, 1.0);
    if hi - lo >= min {
        // Wide enough already: it keeps the edges it was given, only sliding
        // back inside the data if it hangs off an end.
        let span = (hi - lo).min(1.0);
        let start = lo.clamp(0.0, 1.0 - span);
        (start, start + span)
    } else {
        // Too narrow to show anything: widened about its own middle.
        let start = ((lo + hi) * 0.5 - min * 0.5).clamp(0.0, 1.0 - min);
        (start, start + min)
    }
}

/// Complete spectrogram display — entire file analyzed and rendered as a 2D image.
///
/// Frequency on Y-axis (bottom = -fs/2, top = +fs/2).
/// Time on X-axis (left = start of file, right = end of file).
///
/// The image is resampled for the visible region at the widget's own pixel
/// resolution every time the view changes, so zooming reveals real detail and
/// zooming out box-averages instead of aliasing.
pub struct WaterfallState {
    /// Time-axis mip pyramid; `levels[0]` is full resolution.
    levels: Vec<Level>,

    /// Number of frequency bins (FFT size).
    bins: usize,

    /// Total number of time columns (frames) at full resolution.
    num_frames: usize,

    /// Scratch buffer for the time-resampling pass, laid out `[column][bin]`.
    col_buf: Vec<f32>,

    /// Rendered RGBA pixels for the current view.
    pixels: Vec<u8>,

    /// Dimensions of `pixels`.
    tex_size: [usize; 2],

    /// GPU texture handle.
    texture: Option<egui::TextureHandle>,

    /// Key the current `pixels` were rendered with; `None` forces a re-render.
    last_key: Option<RenderKey>,

    /// Bumped whenever the underlying data changes, so cached derivatives know
    /// to recompute even if the view has not moved.
    data_epoch: u64,

    /// Cached PSD traces for the current view.
    psd_cache: Option<(TraceKey, PsdTraces)>,

    /// Cached power-over-time trace for the current view.
    power_cache: Option<(TraceKey, PowerTrace)>,

    /// Cached detections for the current view and settings.
    detect_cache: Option<(DetectKey, Detections)>,

    /// Size the last render was drawn at, in pixels.
    last_out_w: usize,
    last_out_h: usize,

    /// Samples advanced per base frame. Anchors detail layers to the time axis.
    hop_base: usize,

    /// Finer re-analysis of the visible range, when zoomed past base resolution.
    detail: Option<DetailLayer>,

    /// A re-analysis the app should hand to the worker.
    detail_request: Option<DetailRequest>,

    /// When the current re-analysis was issued, if one is outstanding.
    detail_in_flight: Option<Instant>,

    /// The last plan handed out, so an unsatisfiable view can't loop forever.
    last_plan: Option<DetailRequest>,

    /// View as of the previous frame, and when it last changed.
    prev_view: [f32; 4],
    view_settled_at: Instant,

    /// Draw grid lines across the image.
    pub show_grid: bool,

    /// Shrink the re-analysis window to suit the zoom level.
    pub auto_fft: bool,

    /// FFT size of the layer the last render drew from.
    active_bins: usize,

    /// Fraction of the spectrum that layer's bins covered; below 1.0 the image
    /// is coming from a zoom-FFT of one band.
    active_band: f32,

    /// dB range for color mapping.
    pub floor_db: f32,
    pub ceiling_db: f32,

    /// Contrast shaping exponent applied to the normalized value.
    /// < 1 lifts weak signals, > 1 suppresses the noise floor.
    pub gamma: f32,

    /// Zoom and pan state.
    /// Visible region as fractions [0.0, 1.0] of the full extent.
    pub view_x_start: f32,
    pub view_x_end: f32,
    pub view_y_start: f32,
    pub view_y_end: f32,
}

impl WaterfallState {
    pub fn new() -> Self {
        Self {
            levels: Vec::new(),
            bins: 0,
            num_frames: 0,
            col_buf: Vec::new(),
            pixels: Vec::new(),
            tex_size: [0, 0],
            texture: None,
            last_key: None,
            data_epoch: 0,
            psd_cache: None,
            power_cache: None,
            detect_cache: None,
            last_out_w: 0,
            last_out_h: 0,
            hop_base: 1,
            detail: None,
            detail_request: None,
            detail_in_flight: None,
            last_plan: None,
            prev_view: [0.0, 1.0, 0.0, 1.0],
            view_settled_at: Instant::now(),
            show_grid: false,
            auto_fft: true,
            active_bins: 0,
            active_band: 1.0,
            floor_db: -90.0,
            ceiling_db: 0.0,
            gamma: 1.0,
            view_x_start: 0.0,
            view_x_end: 1.0,
            view_y_start: 0.0,
            view_y_end: 1.0,
        }
    }

    /// Load a complete set of pre-processed spectrum frames.
    ///
    /// `hop_size` is the sample distance between consecutive frames; it defines
    /// the mapping from the view's time axis back to sample offsets in the file.
    pub fn load_frames(&mut self, frames: Spectrogram, hop_size: usize) {
        self.bins = frames.bins;
        self.num_frames = frames.frames();
        self.hop_base = hop_size.max(1);
        self.levels.clear();
        self.detail = None;
        self.detail_request = None;
        self.detail_in_flight = None;
        self.last_plan = None;
        self.texture = None;
        self.last_key = None;
        self.data_epoch += 1;
        self.psd_cache = None;
        self.power_cache = None;
        self.detect_cache = None;

        // Reset view to show everything
        self.view_x_start = 0.0;
        self.view_x_end = 1.0;
        self.view_y_start = 0.0;
        self.view_y_end = 1.0;

        if self.num_frames == 0 {
            return;
        }

        // The analysis already laid the frames out frame-major in one buffer,
        // which is how the renderer reads them, so the base level takes it as
        // it stands.
        self.build_pyramid(frames.data);
        self.auto_range();
    }

    /// FFT size of the layer the last render drew from — the base analysis
    /// size, or a shorter window if a zoomed-in re-analysis is on screen.
    pub fn active_fft_size(&self) -> usize {
        if self.active_bins == 0 { self.bins } else { self.active_bins }
    }

    /// Decimation behind what's on screen: 1 for a full-band analysis, higher
    /// when a zoom-FFT is resolving one band that many times finer.
    pub fn active_decim(&self) -> usize {
        if self.active_band <= 0.0 {
            1
        } else {
            (1.0 / self.active_band).round().max(1.0) as usize
        }
    }

    /// Width of one bin on screen, as a fraction of the sample rate.
    pub fn active_bin_width(&self) -> f64 {
        let bins = self.active_fft_size().max(1) as f64;
        let decim = self.active_decim().max(1) as f64;
        1.0 / (bins * decim)
    }

    /// The band on screen, as fractions of the full span with 0 at -fs/2.
    ///
    /// The view's y runs downwards from the top of the image, which is +fs/2.
    pub fn visible_band(&self) -> (f32, f32) {
        (1.0 - self.view_y_end, 1.0 - self.view_y_start)
    }

    /// Fractions of the visible rect (y from the top) to a position in the
    /// data: fraction of the file, and fraction of the band with 0 at -fs/2.
    pub fn view_to_data(&self, frac_x: f32, frac_y: f32) -> (f32, f32) {
        let x = self.view_x_start + frac_x * (self.view_x_end - self.view_x_start);
        let y = self.view_y_start + frac_y * (self.view_y_end - self.view_y_start);
        (x, 1.0 - y)
    }

    /// The inverse of [`Self::view_to_data`]. Values outside 0..1 are off screen.
    pub fn data_to_view(&self, x: f32, band: f32) -> (f32, f32) {
        let x_span = (self.view_x_end - self.view_x_start).max(f32::MIN_POSITIVE);
        let y_span = (self.view_y_end - self.view_y_start).max(f32::MIN_POSITIVE);
        (
            (x - self.view_x_start) / x_span,
            ((1.0 - band) - self.view_y_start) / y_span,
        )
    }

    /// Output columns the last render used. The signals panel runs detection
    /// at the same width, so it and the image agree.
    pub fn render_width(&self) -> usize {
        self.last_out_w.max(1)
    }

    /// The pixel size of the image on screen, which is what "match the view"
    /// in the export dialog means.
    pub fn render_size(&self) -> (usize, usize) {
        (self.last_out_w.max(1), self.last_out_h.max(1))
    }

    /// Bumped whenever the analysis behind the display changes.
    pub fn data_epoch(&self) -> u64 {
        self.data_epoch
    }

    /// How much of each axis is on screen, as fractions of the whole.
    pub fn view_span(&self) -> (f32, f32) {
        (
            self.view_x_end - self.view_x_start,
            self.view_y_end - self.view_y_start,
        )
    }

    /// Duration of the loaded capture.
    pub fn total_seconds(&self, sample_rate: f64) -> f64 {
        if sample_rate <= 0.0 {
            0.0
        } else {
            self.file_span_samples() / sample_rate
        }
    }

    /// Mark as needing re-render (e.g. when the colormap changes).
    pub fn mark_dirty(&mut self) {
        self.last_key = None;
    }

    /// Returns true if we have data to display.
    pub fn has_data(&self) -> bool {
        self.num_frames > 0 && self.bins > 0
    }

    /// Colour pixels for the current view at an arbitrary size, for export.
    ///
    /// Rendering at a size other than the widget's leaves the cached image at
    /// that size, so the cache key is dropped and the next frame re-renders
    /// for the screen.
    pub fn snapshot_pixels(&mut self, colormap: &dyn Colormap, w: usize, h: usize) -> Vec<u8> {
        self.render(colormap, w, h);
        let out = self.pixels.clone();
        self.last_key = None;
        out
    }

    /// The dB values behind that picture, row-major from the top row.
    pub fn snapshot_grid(&mut self, w: usize, h: usize) -> Vec<f32> {
        let mut grid = Vec::with_capacity(w * h);
        self.for_each_row(w, h, |_, row| grid.extend_from_slice(row));
        self.last_key = None;
        grid
    }

    /// `steps` colours from the ceiling down to the floor, gamma included —
    /// the colour scale as the image uses it.
    pub fn shade_ramp(&self, colormap: &dyn Colormap, steps: usize) -> Vec<[u8; 4]> {
        let shades = shade_table(colormap, self.gamma);
        (0..steps.max(2))
            .map(|i| {
                let t = 1.0 - i as f32 / (steps.max(2) - 1) as f32;
                shades[(t * (SHADE_STEPS - 1) as f32) as usize]
            })
            .collect()
    }

    /// Draw the waterfall spectrogram.
    ///
    /// `psd` turns on the trace strip beside it and says which traces to show.
    pub fn draw(
        &mut self,
        ui: &mut egui::Ui,
        colormap: &dyn Colormap,
        opts: &DisplayOptions,
        markers: &mut MarkerState,
    ) {
        let DisplayOptions { sample_rate, center_freq, psd, power: show_power, detect } = *opts;
        if !self.has_data() {
            ui.centered_and_justified(|ui| {
                ui.label("Open an IQ file to view its spectrogram");
            });
            return;
        }

        // ── Layout ───────────────────────────────────────────────────
        let available = ui.available_size();
        // Wide enough for a full "1234.567 MHz" label at the monospace tick size.
        let left_margin = 92.0;
        let top_margin = 20.0;
        let bottom_margin = 4.0;
        let right_margin = 64.0;
        // The strip only earns its width on a window with room to spare; below
        // that the spectrogram itself is more use than a trace beside it.
        let psd_width = match psd {
            Some(_) => (available.x * 0.22).clamp(0.0, 220.0).max(0.0),
            None => 0.0,
        };
        let psd_gap = if psd_width > 0.0 { 8.0 } else { 0.0 };

        let power_height = if show_power {
            (available.y * 0.18).clamp(52.0, 120.0)
        } else {
            0.0
        };
        let power_gap = if power_height > 0.0 { 8.0 } else { 0.0 };

        let waterfall_width =
            (available.x - left_margin - right_margin - psd_width - psd_gap).max(64.0);
        let waterfall_height =
            (available.y - top_margin - bottom_margin - power_height - power_gap).max(64.0);

        let (response, painter) = ui.allocate_painter(available, egui::Sense::click_and_drag());
        let rect = response.rect;

        // Snapped to whole physical pixels. The image is rendered at exactly
        // the rect's pixel size, so a rect sitting on a half pixel — which any
        // fractional display scaling produces — would have the GPU resample
        // the whole spectrogram and soften every row and column of it.
        let ppp = ui.ctx().pixels_per_point();
        let waterfall_rect = egui::Rect::from_min_size(
            egui::pos2(rect.min.x + left_margin, rect.min.y + top_margin),
            egui::vec2(waterfall_width, waterfall_height),
        )
        .round_to_pixels(ppp);
        let (waterfall_width, waterfall_height) = (waterfall_rect.width(), waterfall_rect.height());
        let psd_rect = egui::Rect::from_min_size(
            egui::pos2(waterfall_rect.max.x + psd_gap, waterfall_rect.min.y),
            egui::vec2(psd_width, waterfall_height),
        );
        let power_rect = egui::Rect::from_min_size(
            egui::pos2(waterfall_rect.min.x, waterfall_rect.max.y + power_gap),
            egui::vec2(waterfall_width, power_height),
        );

        // ── Handle zoom and pan (before rendering, so it lands this frame) ──
        self.handle_interaction(&response, waterfall_rect);
        markers.handle_input(&response, waterfall_rect, self);

        // ── Render the visible region at the widget's own pixel density ──
        // Exceeding the backend's max texture side is a panic, so respect it.
        let max_dim = ui.ctx().input(|i| i.max_texture_side).clamp(1, MAX_TEX_DIM);
        let out_w = ((waterfall_width * ppp).round() as usize).clamp(1, max_dim);
        let out_h = ((waterfall_height * ppp).round() as usize).clamp(1, max_dim);
        self.last_out_w = out_w;
        self.last_out_h = out_h;
        self.update_detail_request(ui.ctx(), out_w, out_h);
        self.sync_texture(ui, colormap, out_w, out_h);

        let Some(texture_id) = self.texture.as_ref().map(|t| t.id()) else {
            return;
        };

        painter.image(
            texture_id,
            waterfall_rect,
            egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)),
            egui::Color32::WHITE,
        );

        // ── Axis geometry ────────────────────────────────────────────
        let min_freq = center_freq - sample_rate / 2.0;
        let max_freq = center_freq + sample_rate / 2.0;
        let freq_range = max_freq - min_freq;

        // view_y_start=0 → top of image → max_freq; view_y_end=1 → bottom → min_freq
        let vis_max_freq = max_freq - self.view_y_start as f64 * freq_range;
        let vis_min_freq = max_freq - self.view_y_end as f64 * freq_range;
        let vis_freq_range = (vis_max_freq - vis_min_freq).max(f64::MIN_POSITIVE);

        let time_per_frame = self.hop_base as f64 / sample_rate;
        let total_time = self.num_frames as f64 * time_per_frame;
        let vis_time_start = self.view_x_start as f64 * total_time;
        let vis_time_end = self.view_x_end as f64 * total_time;
        let vis_time_range = (vis_time_end - vis_time_start).max(f64::MIN_POSITIVE);

        // ── Gutters: opaque backgrounds so labels never sit on the image ──
        let gutter = ui.visuals().panel_fill;
        painter.rect_filled(
            egui::Rect::from_min_max(rect.min, egui::pos2(waterfall_rect.min.x, rect.max.y)),
            0.0,
            gutter,
        );
        painter.rect_filled(
            egui::Rect::from_min_max(rect.min, egui::pos2(rect.max.x, waterfall_rect.min.y)),
            0.0,
            gutter,
        );
        painter.rect_filled(
            egui::Rect::from_min_max(egui::pos2(waterfall_rect.max.x, rect.min.y), rect.max),
            0.0,
            gutter,
        );

        let label_color = egui::Color32::from_rgb(190, 195, 215);
        let grid_color = egui::Color32::from_rgba_unmultiplied(190, 200, 235, 38);
        let tick_color = egui::Color32::from_rgb(90, 95, 115);
        let font = egui::FontId::monospace(11.0);

        // ── Frequency ticks (Y-axis) ─────────────────────────────────
        let target_freq_ticks = (waterfall_height / 55.0) as usize;
        let freq_tick_spacing = theme::nice_tick_spacing(vis_freq_range, target_freq_ticks.max(3));

        let first_freq_tick = (vis_min_freq / freq_tick_spacing).ceil() * freq_tick_spacing;
        let mut freq = first_freq_tick;
        while freq <= vis_max_freq {
            let frac = (vis_max_freq - freq) / vis_freq_range;
            let y = waterfall_rect.min.y + frac as f32 * waterfall_height;

            if y >= waterfall_rect.min.y && y <= waterfall_rect.max.y {
                painter.text(
                    egui::pos2(waterfall_rect.min.x - 6.0, y),
                    egui::Align2::RIGHT_CENTER,
                    theme::format_frequency(freq),
                    font.clone(),
                    label_color,
                );
                painter.line_segment(
                    [
                        egui::pos2(waterfall_rect.min.x - 4.0, y),
                        egui::pos2(waterfall_rect.min.x, y),
                    ],
                    egui::Stroke::new(1.0_f32, tick_color),
                );
                if self.show_grid {
                    painter.line_segment(
                        [
                            egui::pos2(waterfall_rect.min.x, y),
                            egui::pos2(waterfall_rect.max.x, y),
                        ],
                        egui::Stroke::new(1.0_f32, grid_color),
                    );
                }
            }
            freq += freq_tick_spacing;
        }

        // ── Time ticks (X-axis) ──────────────────────────────────────
        let target_time_ticks = (waterfall_width / 110.0) as usize;
        let time_tick_spacing = theme::nice_tick_spacing(vis_time_range, target_time_ticks.max(3));

        let first_time_tick = (vis_time_start / time_tick_spacing).ceil() * time_tick_spacing;
        let mut t = first_time_tick;
        while t <= vis_time_end {
            let frac = ((t - vis_time_start) / vis_time_range) as f32;
            let x = waterfall_rect.min.x + frac * waterfall_width;

            if x >= waterfall_rect.min.x && x <= waterfall_rect.max.x {
                painter.text(
                    egui::pos2(x, waterfall_rect.min.y - 4.0),
                    egui::Align2::CENTER_BOTTOM,
                    theme::format_time(t),
                    font.clone(),
                    label_color,
                );
                painter.line_segment(
                    [
                        egui::pos2(x, waterfall_rect.min.y - 4.0),
                        egui::pos2(x, waterfall_rect.min.y),
                    ],
                    egui::Stroke::new(1.0_f32, tick_color),
                );
                if self.show_grid {
                    painter.line_segment(
                        [
                            egui::pos2(x, waterfall_rect.min.y),
                            egui::pos2(x, waterfall_rect.max.y),
                        ],
                        egui::Stroke::new(1.0_f32, grid_color),
                    );
                }
            }
            t += time_tick_spacing;
        }

        painter.rect_stroke(
            waterfall_rect,
            0.0,
            egui::Stroke::new(1.0_f32, egui::Color32::from_rgb(70, 74, 92)),
            egui::StrokeKind::Outside,
        );

        // ── Color scale legend ───────────────────────────────────────
        let bar_left = psd_rect.max.x + 10.0;
        self.draw_colorbar(&painter, colormap, waterfall_rect, bar_left, right_margin, &font, label_color);

        // ── PSD strip ────────────────────────────────────────────────
        let hover_x = response
            .hover_pos()
            .filter(|p| waterfall_rect.contains(*p))
            .map(|p| {
                let frac = ((p.x - waterfall_rect.min.x) / waterfall_width).clamp(0.0, 1.0);
                self.view_to_data(frac, 0.0).0
            });

        if let Some(show) = psd
            && psd_width > 8.0
        {
            // The traces borrow the state, so everything they are drawn against
            // is read out first.
            let (view_y_start, view_y_end) = (self.view_y_start, self.view_y_end);
            let (floor_db, ceiling_db) = (self.floor_db, self.ceiling_db);
            let cursor = hover_x.map(|x| self.cursor_trace(x, out_w));
            let traces = self.traces(out_w);
            crate::ui::psd::draw_psd(
                &painter,
                psd_rect,
                &crate::ui::psd::PsdView {
                    traces,
                    cursor: cursor.as_deref(),
                    view_y_start,
                    view_y_end,
                    floor_db,
                    ceiling_db,
                    show,
                },
            );
        }

        // ── Power over time ──────────────────────────────────────────
        if show_power && power_height > 8.0 {
            let (view_x_start, view_x_end) = (self.view_x_start, self.view_x_end);
            let trace = self.power_trace(out_w);
            crate::ui::power::draw_power(&painter, power_rect, trace, view_x_start, view_x_end);
            markers.draw_time_lines(&painter, power_rect, self);
        }

        // ── Detected bursts ──────────────────────────────────────────
        if let Some(view) = detect {
            // The transform is read out first: the detections borrow the state
            // that holds it.
            let (x0, x1) = (self.view_x_start, self.view_x_end);
            let (y0, y1) = (self.view_y_start, self.view_y_end);
            let x_span = (x1 - x0).max(f32::MIN_POSITIVE);
            let y_span = (y1 - y0).max(f32::MIN_POSITIVE);
            let to_screen = |x: f32, band: f32| {
                egui::pos2(
                    waterfall_rect.min.x + (x - x0) / x_span * waterfall_width,
                    waterfall_rect.min.y + ((1.0 - band) - y0) / y_span * waterfall_height,
                )
            };

            let detections = self.detections(out_w, &view.settings);
            let clip = painter.with_clip_rect(waterfall_rect);
            for (i, channel) in detections.channels.iter().enumerate() {
                let picked = view.selected == Some(i);
                // A carrier's box spans the whole view; drawn unasked it is a
                // frame around the image rather than a useful mark.
                if channel.continuous && !picked {
                    continue;
                }
                let stroke = if picked {
                    egui::Stroke::new(1.5_f32, egui::Color32::from_rgb(255, 214, 102))
                } else {
                    egui::Stroke::new(
                        1.0_f32,
                        egui::Color32::from_rgba_unmultiplied(220, 228, 250, 120),
                    )
                };
                for burst in &channel.bursts {
                    let rect = egui::Rect::from_min_max(
                        to_screen(burst.x0, burst.band_hi),
                        to_screen(burst.x1, burst.band_lo),
                    )
                    .expand(1.5);
                    clip.rect_stroke(rect, 0.0, stroke, egui::StrokeKind::Outside);
                }
            }
        }

        // ── Markers and region measurement ───────────────────────────
        markers.refresh_stats(self, sample_rate, center_freq);
        markers.draw(&painter, waterfall_rect, self, sample_rate, center_freq);

        // ── Hover crosshair + readout ────────────────────────────────
        if let Some(hover_pos) = response.hover_pos()
            && waterfall_rect.contains(hover_pos)
        {
            {
                let frac_x =
                    ((hover_pos.x - waterfall_rect.min.x) / waterfall_width).clamp(0.0, 1.0);
                let frac_y =
                    ((hover_pos.y - waterfall_rect.min.y) / waterfall_height).clamp(0.0, 1.0);

                let hover_freq = vis_max_freq - frac_y as f64 * vis_freq_range;
                let hover_time = vis_time_start + frac_x as f64 * vis_time_range;
                let db_value = self.value_at(frac_x, frac_y);

                let ch_color = egui::Color32::from_rgba_unmultiplied(220, 225, 245, 110);
                painter.line_segment(
                    [
                        egui::pos2(hover_pos.x, waterfall_rect.min.y),
                        egui::pos2(hover_pos.x, waterfall_rect.max.y),
                    ],
                    egui::Stroke::new(1.0_f32, ch_color),
                );
                painter.line_segment(
                    [
                        egui::pos2(waterfall_rect.min.x, hover_pos.y),
                        egui::pos2(waterfall_rect.max.x, hover_pos.y),
                    ],
                    egui::Stroke::new(1.0_f32, ch_color),
                );

                let text = format!(
                    "{}  t={}  {:.1} dB",
                    theme::format_frequency(hover_freq),
                    theme::format_time(hover_time),
                    db_value,
                );
                let galley = painter.layout_no_wrap(
                    text,
                    egui::FontId::monospace(11.0),
                    egui::Color32::from_rgb(235, 240, 255),
                );

                // Keep the readout inside the plot, flipping sides near the edges.
                let pad = egui::vec2(6.0, 3.0);
                let mut origin = hover_pos + egui::vec2(12.0, -12.0) - egui::vec2(0.0, galley.size().y);
                if origin.x + galley.size().x + pad.x * 2.0 > waterfall_rect.max.x {
                    origin.x = hover_pos.x - 12.0 - galley.size().x - pad.x * 2.0;
                }
                if origin.y < waterfall_rect.min.y {
                    origin.y = hover_pos.y + 12.0;
                }

                let bg = egui::Rect::from_min_size(
                    origin,
                    galley.size() + pad * 2.0,
                );
                painter.rect_filled(bg, 3.0, egui::Color32::from_black_alpha(190));
                painter.galley(origin + pad, galley, egui::Color32::WHITE);
            }
        }
    }

    /// Draw the vertical dB color scale to the right of the waterfall.
    #[allow(clippy::too_many_arguments)]
    fn draw_colorbar(
        &self,
        painter: &egui::Painter,
        colormap: &dyn Colormap,
        waterfall_rect: egui::Rect,
        bar_left: f32,
        right_margin: f32,
        font: &egui::FontId,
        label_color: egui::Color32,
    ) {
        let bar_width = 12.0;
        let bar = egui::Rect::from_min_size(
            egui::pos2(bar_left, waterfall_rect.min.y),
            egui::vec2(bar_width, waterfall_rect.height()),
        );
        if right_margin < bar_width + 12.0 {
            return;
        }

        // The bar shows the same shaping the image uses, gamma included.
        let shades = shade_table(colormap, self.gamma);
        let steps = (bar.height().round() as usize).clamp(1, 512);
        for i in 0..steps {
            let t = 1.0 - (i as f32 + 0.5) / steps as f32; // top = ceiling
            let c = shades[(t * (SHADE_STEPS - 1) as f32) as usize];
            let y = bar.min.y + bar.height() * i as f32 / steps as f32;
            painter.rect_filled(
                egui::Rect::from_min_size(
                    egui::pos2(bar.min.x, y),
                    egui::vec2(bar_width, bar.height() / steps as f32 + 1.0),
                ),
                0.0,
                egui::Color32::from_rgb(c[0], c[1], c[2]),
            );
        }
        painter.rect_stroke(
            bar,
            0.0,
            egui::Stroke::new(1.0_f32, egui::Color32::from_rgb(70, 74, 92)),
            egui::StrokeKind::Outside,
        );

        for (frac, align, db) in [
            (0.0, egui::Align2::LEFT_TOP, self.ceiling_db),
            (0.5, egui::Align2::LEFT_CENTER, (self.ceiling_db + self.floor_db) * 0.5),
            (1.0, egui::Align2::LEFT_BOTTOM, self.floor_db),
        ] {
            let y = bar.min.y + bar.height() * frac;
            painter.text(
                egui::pos2(bar.max.x + 5.0, y),
                align,
                format!("{:.0}", db),
                font.clone(),
                label_color,
            );
        }
    }

    /// Narrowest slice of the file worth putting on screen.
    ///
    /// Zooming past the point where the shortest window can still fit across
    /// the view several times buys nothing: there is no analysis left to ask
    /// for, so the image only gets larger and blurrier. The limit is in
    /// samples, so a short capture can still be zoomed as far as it deserves.
    fn min_x_span(&self) -> f32 {
        let file_span = self.file_span_samples();
        if file_span <= 0.0 {
            return MIN_VIEW_SPAN;
        }
        ((min_analyzable_samples() as f64 / file_span) as f32).clamp(MIN_VIEW_SPAN, 1.0)
    }

    /// Install a view, held inside the data and no narrower than the analysis
    /// behind it can resolve.
    fn set_view(&mut self, x_start: f32, x_end: f32, y_start: f32, y_end: f32) {
        let (x_start, x_end) = clamp_span(x_start, x_end, self.min_x_span());
        let (y_start, y_end) = clamp_span(y_start, y_end, MIN_VIEW_SPAN);
        self.view_x_start = x_start;
        self.view_x_end = x_end;
        self.view_y_start = y_start;
        self.view_y_end = y_end;
    }

    /// Handle scroll-to-zoom and drag-to-pan on the waterfall.
    fn handle_interaction(&mut self, response: &egui::Response, waterfall_rect: egui::Rect) {
        // Scroll to zoom, with shift and ctrl holding one axis still.
        let (raw_scroll, shift, ctrl) = response.ctx.input(|i| {
            (
                i.raw_scroll_delta,
                i.modifiers.shift,
                i.modifiers.ctrl || i.modifiers.command,
            )
        });
        // egui folds a wheel turned with shift held into horizontal scroll, so
        // the gesture arrives on the other axis — reading only y lost the
        // shift-zoom entirely.
        let wheel = if shift { raw_scroll.x + raw_scroll.y } else { raw_scroll.y };

        if wheel != 0.0
            && let Some(hover_pos) = response.hover_pos()
            && waterfall_rect.contains(hover_pos)
        {
            // Smooth exponential zoom factor based on scroll magnitude
            let zoom_scale = (-wheel * 0.003).exp();

            // Shift zooms time alone, ctrl frequency alone, as the controls say.
            let zoom_x_factor = if ctrl { 1.0 } else { zoom_scale };
            let zoom_y_factor = if shift { 1.0 } else { zoom_scale };

            let cur_x_range = self.view_x_end - self.view_x_start;
            let cur_y_range = self.view_y_end - self.view_y_start;

            let new_x_range = (cur_x_range * zoom_x_factor).clamp(MIN_VIEW_SPAN, 1.0);
            let new_y_range = (cur_y_range * zoom_y_factor).clamp(MIN_VIEW_SPAN, 1.0);

            // Fractional position of hover cursor within visible rect
            let frac_x =
                ((hover_pos.x - waterfall_rect.min.x) / waterfall_rect.width()).clamp(0.0, 1.0);
            let frac_y =
                ((hover_pos.y - waterfall_rect.min.y) / waterfall_rect.height()).clamp(0.0, 1.0);

            // Data coordinate under cursor
            let data_x = self.view_x_start + frac_x * cur_x_range;
            let data_y = self.view_y_start + frac_y * cur_y_range;

            // New view limits maintaining anchor at cursor position
            let new_x_start = data_x - frac_x * new_x_range;
            let new_y_start = data_y - frac_y * new_y_range;
            self.set_view(
                new_x_start,
                new_x_start + new_x_range,
                new_y_start,
                new_y_start + new_y_range,
            );
        }

        // Drag to pan. The right button is left alone: that is how a region
        // gets swept out for measurement.
        if response.dragged_by(egui::PointerButton::Primary) {
            let delta = response.drag_delta();
            let x_range = self.view_x_end - self.view_x_start;
            let y_range = self.view_y_end - self.view_y_start;

            let dx = -delta.x / waterfall_rect.width() * x_range;
            let dy = -delta.y / waterfall_rect.height() * y_range;

            let x_start = self.view_x_start + dx;
            let y_start = self.view_y_start + dy;
            self.set_view(x_start, x_start + x_range, y_start, y_start + y_range);
        }

        // Double-click to reset zoom
        if response.double_clicked() {
            self.reset_view();
        }
    }

    /// Zoom the view onto a rectangle of the data, given as fractions of the
    /// file and of the spectrum.
    pub fn zoom_to(&mut self, x0: f32, x1: f32, band_lo: f32, band_hi: f32) {
        // The y axis runs downwards from +fs/2, so the bands swap over.
        self.set_view(x0, x1, 1.0 - band_hi, 1.0 - band_lo);
    }

    /// Reset zoom and pan to show the whole file.
    pub fn reset_view(&mut self) {
        self.view_x_start = 0.0;
        self.view_x_end = 1.0;
        self.view_y_start = 0.0;
        self.view_y_end = 1.0;
    }

    /// Clear all data.
    #[allow(dead_code)]
    pub fn clear(&mut self) {
        self.levels.clear();
        self.detail = None;
        self.detail_request = None;
        self.detail_in_flight = None;
        self.last_plan = None;
        self.num_frames = 0;
        self.bins = 0;
        self.pixels.clear();
        self.col_buf.clear();
        self.texture = None;
        self.last_key = None;
        self.data_epoch += 1;
        self.psd_cache = None;
        self.power_cache = None;
        self.detect_cache = None;
    }

    /// Get the number of frames.
    #[allow(dead_code)]
    pub fn frame_count(&self) -> usize {
        self.num_frames
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::colormap;
    use crate::ui::waterfall::fixtures::*;

    const SCREEN: egui::Vec2 = egui::vec2(1200.0, 800.0);

    fn waterfall() -> WaterfallState {
        let mut w = WaterfallState::new();
        // 2000 frames, 512 samples apart: a megabyte-ish capture.
        w.load_frames(test_frames(2000, 64), TEST_HOP);
        w
    }

    /// Run one frame of the real display with the given input events.
    fn frame(ctx: &egui::Context, w: &mut WaterfallState, events: Vec<egui::Event>) {
        let cmap = colormap::default_colormap();
        let mut markers = MarkerState::default();
        // The window reports which modifiers are held alongside the events, as
        // winit does.
        let modifiers = events
            .iter()
            .find_map(|e| match e {
                egui::Event::MouseWheel { modifiers, .. } => Some(*modifiers),
                _ => None,
            })
            .unwrap_or_default();
        let input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(egui::pos2(0.0, 0.0), SCREEN)),
            modifiers,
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
                        &mut markers,
                    );
                });
        });
    }

    fn wheel(notches: f32, modifiers: egui::Modifiers) -> egui::Event {
        egui::Event::MouseWheel {
            unit: egui::MouseWheelUnit::Line,
            delta: egui::vec2(0.0, notches),
            modifiers,
        }
    }

    #[test]
    fn scrolling_zooms_both_axes_and_the_modifiers_hold_one_still() {
        let ctx = egui::Context::default();
        let mut w = waterfall();
        let center = egui::pos2(600.0, 400.0);

        // The pointer has to be over the display before a wheel event counts.
        frame(&ctx, &mut w, vec![egui::Event::PointerMoved(center)]);
        frame(&ctx, &mut w, vec![wheel(1.0, egui::Modifiers::default())]);
        let (x, y) = w.view_span();
        assert!(x < 1.0 && y < 1.0, "a plain scroll should zoom both axes: {x} x {y}");

        // Shift: time alone, as the controls say. egui turns a shift-held
        // wheel into horizontal scroll, which is what used to swallow this
        // gesture whole.
        w.reset_view();
        frame(&ctx, &mut w, vec![wheel(1.0, egui::Modifiers::SHIFT)]);
        let (x, y) = w.view_span();
        assert!(x < 1.0, "shift-scroll did not zoom time");
        assert_eq!(y, 1.0, "shift-scroll should leave frequency alone");

        // Ctrl: frequency alone.
        w.reset_view();
        frame(&ctx, &mut w, vec![wheel(1.0, egui::Modifiers::CTRL)]);
        let (x, y) = w.view_span();
        assert_eq!(x, 1.0, "ctrl-scroll should leave time alone");
        assert!(y < 1.0, "ctrl-scroll did not zoom frequency");

        // Scrolling the other way zooms back out, all the way to the whole file.
        for _ in 0..20 {
            frame(&ctx, &mut w, vec![wheel(-4.0, egui::Modifiers::default())]);
        }
        assert_eq!(w.view_span(), (1.0, 1.0), "the view never came back out");
    }

    #[test]
    fn zooming_stops_where_the_analysis_runs_out() {
        // 2000 frames at a 512-sample hop is about a million samples, so the
        // smallest analyzable slice is a thousandth of the file. Magnifying
        // past that only enlarges the pixels.
        let ctx = egui::Context::default();
        let mut w = waterfall();
        let limit = w.min_x_span();
        assert!(limit > MIN_VIEW_SPAN, "a megabyte capture should bound the zoom");

        frame(&ctx, &mut w, vec![egui::Event::PointerMoved(egui::pos2(600.0, 400.0))]);
        for _ in 0..50 {
            frame(&ctx, &mut w, vec![wheel(4.0, egui::Modifiers::default())]);
        }
        let (x, y) = w.view_span();
        assert!(
            (x - limit).abs() < 1e-6,
            "time zoomed to {x}, past the {limit} the analysis can describe",
        );
        assert!((y - MIN_VIEW_SPAN).abs() < 1e-6, "frequency zoomed to {y}");
        assert!(w.view_x_start >= 0.0 && w.view_x_end <= 1.0);

        // Jumping straight to a sliver — clicking a signal row — is held too.
        w.zoom_to(0.5, 0.5000001, 0.25, 0.2500001);
        let (x, y) = w.view_span();
        assert!((x - limit).abs() < 1e-6, "zoom_to ignored the limit: {x}");
        assert!((y - MIN_VIEW_SPAN).abs() < 1e-6, "zoom_to ignored the floor: {y}");
    }

    #[test]
    fn a_span_is_ordered_held_to_a_minimum_and_kept_in_range() {
        assert_eq!(clamp_span(0.2, 0.6, 0.01), (0.2, 0.6));
        // Corners the wrong way round still give the region between them.
        assert_eq!(clamp_span(0.6, 0.2, 0.01), (0.2, 0.6));
        // A sliver is widened about its middle...
        let (lo, hi) = clamp_span(0.5, 0.5, 0.1);
        assert!((lo - 0.45).abs() < 1e-6 && (hi - 0.55).abs() < 1e-6);
        // ...and pushed inside the data when it would hang off the end.
        assert_eq!(clamp_span(0.99, 1.0, 0.1), (0.9, 1.0));
        // A range reaching outside the data keeps its width and slides inside.
        assert_eq!(clamp_span(-0.5, 0.0, 0.1), (0.0, 0.5));
        assert_eq!(clamp_span(0.0, 1.0, 0.1), (0.0, 1.0));
        assert_eq!(clamp_span(-1.0, 2.0, 0.1), (0.0, 1.0));
    }
}

