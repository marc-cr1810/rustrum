//! Deciding when the view has outrun the analysis behind it, and what to ask
//! for instead.
//!
//! Every zoom eventually magnifies the whole-file pass past what it resolved.
//! This module notices that — on either axis — and works out the slice, hop,
//! window and decimation that would make the view sharp again, subject to the
//! filter's limits, the memory a layer may occupy and the work one re-analysis
//! may cost.

use std::time::{Duration, Instant};

use eframe::egui;

use crate::dsp::decimate::{decim_for_span, trusted_band_frac};
use crate::dsp::fft::{fitted_fft_size, longest_fft_size};
use crate::dsp::spectrum::Spectrogram;

use super::layers::DetailLayer;
use super::WaterfallState;

/// Let the view stop moving before re-analyzing, so one zoom gesture issues a
/// single request instead of one per frame.
pub(super) const DETAIL_DEBOUNCE: Duration = Duration::from_millis(120);

/// Assume an in-flight re-analysis is never coming back after this long.
const DETAIL_TIMEOUT: Duration = Duration::from_secs(10);

/// Cap on a detail layer's size in cells — about 32 MB at 4 bytes each.
const MAX_DETAIL_CELLS: usize = 8_000_000;

/// Cap on the samples one re-analysis may read and filter. A zoom-FFT frame
/// covers `fft_size * decim` samples, so without a ceiling a deep frequency
/// zoom across a long capture would ask for hours of work. Past this the time
/// axis is coarsened instead.
const MAX_ANALYSIS_SAMPLES: u64 = 48_000_000;

/// Deepest frequency zoom the analyzer will follow. Beyond ~4096x the window
/// covers so many samples that no capture worth viewing has the length to
/// support it.
const MAX_DECIM: usize = 4096;

/// A slice of the file the display wants re-analyzed more finely.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DetailRequest {
    pub start_sample: u64,
    pub sample_count: u64,
    /// Original samples between consecutive frames.
    pub hop: usize,
    /// Window length for this slice, at most the configured FFT size.
    pub fft_size: usize,
    /// Decimation for the zoom-FFT front end; 1 analyzes the whole band.
    pub decim: usize,
    /// Centre of the band to analyze, as a fraction of the full span.
    /// Stored as bits so the request stays comparable and hashable.
    freq_center_bits: u32,
}

impl DetailRequest {
    pub fn freq_center(&self) -> f32 {
        f32::from_bits(self.freq_center_bits)
    }
}

impl WaterfallState {
    /// Clamp a view range to the part any analysis can actually cover.
    ///
    /// A frame needs a whole window of samples behind it, so no layer — base or
    /// detail — places one past the last base frame. Judging coverage against
    /// the raw view instead would leave a view touching the end of the file
    /// permanently unsatisfiable, re-requesting the same slice every frame.
    pub(super) fn coverable(&self, x0: f32, x1: f32) -> (f32, f32) {
        let last = self.num_frames.saturating_sub(1) as f32 / self.num_frames.max(1) as f32;
        (x0.min(last), x1.min(last))
    }

    /// Whether the detail layer, if there is one, spans the whole view.
    pub(super) fn detail_covers_view(&self) -> bool {
        let (x0, x1) = self.coverable(self.view_x_start, self.view_x_end);
        let (lo, hi) = self.visible_band();
        self.detail
            .as_ref()
            .is_some_and(|d| d.covers_time(x0, x1) && d.covers_band(lo, hi))
    }

    /// Frames and bins the best layer covering the view can spread across it.
    pub(super) fn view_resolution(&self) -> (f32, f32) {
        let x_span = self.view_x_end - self.view_x_start;
        let (lo, hi) = self.visible_band();
        match self.detail.as_ref().filter(|_| self.detail_covers_view()) {
            Some(d) => (
                x_span / d.frac_per_frame.max(f32::MIN_POSITIVE),
                (hi - lo) / (d.freq_hi - d.freq_lo).max(f32::MIN_POSITIVE) * d.bins as f32,
            ),
            None => (
                x_span * self.num_frames as f32,
                (hi - lo) * self.bins as f32,
            ),
        }
    }

    /// Whether the view is being magnified past what the available analysis
    /// resolves — on either axis — with no detail layer already covering it.
    pub(super) fn needs_finer_analysis(&self, out_w: usize, out_h: usize) -> bool {
        if !self.has_data() || out_w == 0 || out_h == 0 {
            return false;
        }

        // The margin keeps a view that is only marginally short of sharp from
        // spending a pass over the file for a barely visible gain.
        let (frames_across, bins_across) = self.view_resolution();
        frames_across * 1.3 < out_w as f32 || bins_across * 1.3 < out_h as f32
    }

    /// Take the pending re-analysis request, if any, and mark it in flight.
    pub fn take_detail_request(&mut self) -> Option<DetailRequest> {
        let request = self.detail_request.take()?;
        self.detail_in_flight = Some(Instant::now());
        self.last_plan = Some(request);
        Some(request)
    }

    /// Install a finished re-analysis of part of the file.
    ///
    /// `decim` and `freq_center` describe the band it covers: the frames span
    /// `1 / decim` of the sample rate around `freq_center`, which is a fraction
    /// of the full span with 0 at -fs/2.
    pub fn set_detail(
        &mut self,
        frames: Spectrogram,
        start_sample: u64,
        hop: usize,
        decim: usize,
        freq_center: f32,
    ) {
        self.detail_in_flight = None;

        let bins = frames.bins;
        if self.num_frames == 0 || bins == 0 || frames.is_empty() {
            return;
        }
        let decim = decim.max(1);

        // A bin holding more of the spectrum holds more noise with it, so a
        // handover between layers of different bin widths would step the noise
        // floor — 3 dB per halving — and visibly brighten or dim the image
        // mid-zoom. Referencing every layer back to the base layer's bin width
        // keeps the floor, and so the picture, steady across the change.
        // Decimating narrows the bins in the same proportion it narrows the
        // band, which is exactly the resolution the zoom buys.
        let effective_bins = bins as f32 * decim as f32;
        let rbw_offset_db = 10.0 * (effective_bins / self.bins as f32).log10();

        let mut data = frames.data;
        for v in &mut data {
            *v += rbw_offset_db;
        }

        let half_band = 0.5 / decim as f32;
        // Only the flat middle of the extracted band is the spectrum as it
        // was; the rest is the decimating filter's skirt.
        let half_trust = 0.5 * trusted_band_frac(decim);
        let file_span = self.file_span_samples();
        self.detail = Some(DetailLayer {
            frames: data.len() / bins,
            data,
            bins,
            frac_start: (start_sample as f64 / file_span) as f32,
            frac_per_frame: (hop.max(1) as f64 / file_span) as f32,
            window_frac: ((bins * decim) as f64 / file_span) as f32,
            freq_lo: freq_center - half_band,
            freq_hi: freq_center + half_band,
            trust_lo: (freq_center - half_trust).max(0.0),
            trust_hi: (freq_center + half_trust).min(1.0),
        });
        self.last_key = None;
        self.data_epoch += 1;
        self.psd_cache = None;
        self.power_cache = None;
    }

    /// Decide whether the current view needs a finer re-analysis than the
    /// whole-file pass can provide, and queue one if so.
    pub(super) fn update_detail_request(&mut self, ctx: &egui::Context, out_w: usize, out_h: usize) {
        if !self.has_data() || out_w == 0 || out_h == 0 {
            return;
        }

        let view = [
            self.view_x_start,
            self.view_x_end,
            self.view_y_start,
            self.view_y_end,
        ];
        if view != self.prev_view {
            self.prev_view = view;
            self.view_settled_at = Instant::now();
        }

        if !self.needs_finer_analysis(out_w, out_h) {
            return;
        }

        if let Some(issued) = self.detail_in_flight
            && issued.elapsed() < DETAIL_TIMEOUT
        {
            return;
        }

        // Wait for the gesture to finish before spending a pass over the file.
        if self.view_settled_at.elapsed() < DETAIL_DEBOUNCE {
            ctx.request_repaint_after(DETAIL_DEBOUNCE);
            return;
        }

        // Re-issuing a plan that already failed to satisfy the view would spin
        // forever; wait for the view to change instead.
        let plan = self.plan_detail(out_w, out_h);
        if plan.is_some() && plan != self.last_plan {
            self.detail_request = plan;
        }
    }

    /// Window for a re-analysis: short enough that the visible span still
    /// looks like a spectrogram rather than a smear, long enough to give the
    /// rows on screen bins to fill, and never above the configured size.
    ///
    /// `wanted_bins` is what this layer would need for the view's rows. A
    /// shorter window buys time resolution with frequency resolution, and past
    /// the point where the bins no longer fill the screen that is a bad trade:
    /// the image gains columns it cannot show and loses detail it could have.
    /// A deep time zoom used to come back with a 64-point window stretched
    /// over eight hundred rows.
    pub(super) fn window_for(&self, visible_samples: u64, decim: usize, wanted_bins: usize) -> usize {
        if !self.auto_fft {
            return self.bins;
        }
        let per_window = visible_samples / decim.max(1) as u64;
        let fitted = fitted_fft_size(per_window, self.bins);
        let wanted = wanted_bins.clamp(1, self.bins);
        fitted.max(longest_fft_size(per_window, wanted))
    }

    /// Bins a layer at this decimation needs for its share of the spectrum to
    /// fill the rows on screen.
    fn bins_for_rows(&self, out_h: usize, y_span: f64, decim: usize) -> usize {
        let needed = out_h as f64 / (y_span.max(f64::MIN_POSITIVE) * decim as f64);
        needed.ceil().clamp(1.0, usize::MAX as f64) as usize
    }

    /// Work out the slice, hop, window and decimation that would make the
    /// current view sharp on both axes.
    pub(super) fn plan_detail(&self, out_w: usize, out_h: usize) -> Option<DetailRequest> {
        let file_span = self.file_span_samples();
        let span = (self.view_x_end - self.view_x_start) as f64;
        if file_span <= 0.0 || span <= 0.0 || out_w == 0 || out_h == 0 {
            return None;
        }

        // Analyze a margin either side so small pans reuse the same layer.
        let margin = span * 0.25;
        let f0 = (self.view_x_start as f64 - margin).max(0.0);
        let f1 = (self.view_x_end as f64 + margin).min(1.0);
        let visible_samples = (span * file_span) as u64;

        // ── Frequency: how far down to decimate ─────────────────────
        // Two ceilings apply. The filter can only keep a band flat well inside
        // the decimated rate, and there is no point resolving bins finer than
        // the rows available to draw them in — that would spend time resolution
        // on detail nobody can see.
        let (lo, hi) = self.visible_band();
        let y_span = ((hi - lo) as f64).clamp(f64::MIN_POSITIVE, 1.0);
        let by_display = ((out_h as f64 / y_span / self.bins as f64).ceil().max(1.0) as usize)
            .next_power_of_two();
        let mut decim = decim_for_span(y_span, MAX_DECIM).min(by_display);

        // ── Time: how long a window fits, and how often ─────────────
        let mut fft_size =
            self.window_for(visible_samples, decim, self.bins_for_rows(out_h, y_span, decim));

        // Decimating stretches the window over `decim` times as many original
        // samples. Once two of them no longer fit across the view there is
        // nothing left to see, so give the frequency zoom back a factor at a
        // time until they do.
        while decim > 1
            && (fft_size as u64).saturating_mul(decim as u64).saturating_mul(2) > visible_samples
        {
            decim /= 2;
            fft_size =
                self.window_for(visible_samples, decim, self.bins_for_rows(out_h, y_span, decim));
        }

        // If the shortened window hands the band back no more bins than the
        // base pass already had, the mixing and filtering would buy nothing.
        if fft_size.saturating_mul(decim) <= self.bins {
            decim = 1;
            fft_size = self.window_for(visible_samples, 1, self.bins_for_rows(out_h, y_span, 1));
        }

        let start_sample = (f0 * file_span) as u64;
        // The trailing frame still needs a whole window of samples past its
        // start, and a decimated window covers `decim` samples per bin.
        let frame_span = (fft_size * decim) as u64;
        let sample_count = ((f1 - f0) * file_span) as u64 + frame_span;

        // One frame per output column across the visible span.
        let mut hop = ((span * file_span) / out_w as f64).floor().max(1.0) as usize;

        // Bound both the layer's memory and the work behind it by coarsening
        // the time axis — the axis a frequency zoom cares least about, and the
        // one the renderer can still interpolate along.
        let by_memory = (MAX_DETAIL_CELLS / fft_size.max(1)).max(1) as u64;
        let by_work = (MAX_ANALYSIS_SAMPLES / frame_span.max(1)).max(1);
        let max_frames = by_memory.min(by_work);
        if sample_count / hop as u64 > max_frames {
            hop = (sample_count / max_frames).max(1) as usize;
        }

        // Only worth it if it beats what is already on screen.
        if hop >= self.hop_base && fft_size >= self.bins && decim == 1 {
            return None;
        }

        // Centre the extracted band on the view, keeping the part of it the
        // filter leaves flat inside the spectrum. Only that part is ever
        // displayed, so a view hard against the edge of the band can still be
        // resolved — clamping the whole decimated band inside the spectrum
        // instead left the outermost slice of it stuck at base resolution.
        let half_trust = (0.5 * trusted_band_frac(decim)).min(0.5);
        let center = ((lo + hi) * 0.5).clamp(half_trust, 1.0 - half_trust);

        Some(DetailRequest {
            start_sample,
            sample_count,
            hop,
            fft_size,
            decim,
            freq_center_bits: center.to_bits(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::colormap;
    use crate::ui::markers::MarkerState;
    use crate::ui::psd::TraceVisibility;
    use crate::ui::waterfall::DisplayOptions;
    use crate::ui::waterfall::fixtures::*;

    #[test]
    fn zoom_plans_a_finer_reanalysis() {
        let bins = 64;
        let mut w = WaterfallState::new();
        w.load_frames(test_frames(1000, bins), TEST_HOP);

        // Whole file across 1000 columns: the base frames already outnumber the
        // pixels, so there is nothing to gain from re-analyzing.
        assert_eq!(w.plan_detail(1000, bins), None);

        // Zoomed to 1% of the file, 1000 columns want 10x more frames than exist.
        w.view_x_start = 0.40;
        w.view_x_end = 0.41;
        let req = w.plan_detail(1000, bins).expect("zoomed view should want detail");
        assert!(req.hop < TEST_HOP, "hop {} is no finer than the base", req.hop);

        // The request must cover the visible span, with margin for small pans.
        let file_span = 1000.0 * TEST_HOP as f64;
        assert!((req.start_sample as f64) <= 0.40 * file_span);
        assert!((req.start_sample + req.sample_count) as f64 >= 0.41 * file_span);
    }

    /// Drive a real egui frame so the debounce, request and re-render path all
    /// run the way they do in the app.
    #[test]
    fn draw_requests_detail_once_the_view_settles() {
        let ctx = egui::Context::default();
        let mut w = WaterfallState::new();
        w.load_frames(test_frames(1000, 64), TEST_HOP);
        w.view_x_start = 0.40;
        w.view_x_end = 0.41;

        let cmap = colormap::default_colormap();
        let mut markers = MarkerState::default();
        let input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::pos2(0.0, 0.0),
                egui::vec2(1200.0, 800.0),
            )),
            ..Default::default()
        };
        let mut frame = |w: &mut WaterfallState| {
            let _ = ctx.run(input.clone(), |ctx| {
                egui::CentralPanel::default().show(ctx, |ui| {
                    w.draw(
                        ui,
                        cmap.as_ref(),
                        &DisplayOptions {
                            sample_rate: 2_400_000.0,
                            center_freq: 915_000_000.0,
                            psd: Some(TraceVisibility::default()),
                            power: true,
                            detect: None,
                        },
                        &mut markers,
                    );
                });
            });
        };

        // First frame only notices the view moved; nothing is requested yet.
        frame(&mut w);
        assert_eq!(w.take_detail_request(), None, "requested before settling");

        std::thread::sleep(DETAIL_DEBOUNCE + Duration::from_millis(20));
        frame(&mut w);
        let request = w.take_detail_request().expect("no request after settling");
        assert!(request.hop < TEST_HOP);

        // With one in flight, further frames must not queue duplicates.
        frame(&mut w);
        assert_eq!(w.take_detail_request(), None, "queued a duplicate request");

        // Once the answer lands, the view is satisfied and asks for nothing more.
        let frames = (request.sample_count / request.hop as u64) as usize;
        w.set_detail(test_frames(frames, 64), request.start_sample, request.hop, 1, 0.5);
        std::thread::sleep(DETAIL_DEBOUNCE + Duration::from_millis(20));
        frame(&mut w);
        assert_eq!(w.take_detail_request(), None, "re-requested satisfied detail");
    }

    #[test]
    fn detail_covering_the_file_end_satisfies_the_view() {
        // A short capture shown whole: the view runs to x = 1.0, but no frame
        // can start within a window of the end. Demanding literal coverage made
        // this re-request the same slice every frame, pegging a core.
        let bins = 64;
        let mut w = WaterfallState::new();
        w.load_frames(test_frames(65, bins), 128);

        let out_w = 880;
        assert!(
            w.needs_finer_analysis(out_w, bins),
            "65 frames over 880 px needs detail",
        );

        let request = w.plan_detail(out_w, bins).expect("should plan a re-analysis");
        // The worker stops once a whole window no longer fits before the end.
        let frames = ((request.sample_count - bins as u64) / request.hop as u64) as usize;
        w.set_detail(test_frames(frames, bins), request.start_sample, request.hop, 1, 0.5);

        assert!(
            !w.needs_finer_analysis(out_w, bins),
            "view still unsatisfied after re-analysis: detail ends at {}",
            w.detail.as_ref().unwrap().frac_end(),
        );
    }

    #[test]
    fn an_unsatisfiable_plan_is_never_reissued() {
        let mut w = WaterfallState::new();
        w.load_frames(test_frames(65, 64), 128);

        let out_w = 880;
        w.detail_request = w.plan_detail(out_w, 64);
        let first = w.take_detail_request().expect("first plan");

        // Pretend the answer never arrives and the view hasn't moved: planning
        // again must not hand out the same work twice.
        w.detail_in_flight = None;
        w.view_settled_at = Instant::now() - DETAIL_DEBOUNCE * 2;
        let ctx = egui::Context::default();
        w.update_detail_request(&ctx, out_w, 64);
        assert_eq!(w.take_detail_request(), None, "re-issued plan {first:?}");
    }

    #[test]
    fn deep_zoom_shortens_the_window() {
        // 1M samples analyzed at 2048; zooming to 0.2% leaves ~2000 samples on
        // screen, where a 2048-point window would span the entire view.
        let bins = 2048;
        let mut w = WaterfallState::new();
        w.load_frames(test_frames(2000, bins), 512);

        // A tenth of the file: more columns than frames, but 102k visible
        // samples still dwarf a 2048-point window, so only the hop tightens.
        w.view_x_start = 0.40;
        w.view_x_end = 0.50;
        let mild = w.plan_detail(1000, bins).expect("mild zoom still wants frames");
        assert!(mild.hop < 512, "hop not tightened: {}", mild.hop);
        assert_eq!(mild.fft_size, bins, "no need to shorten the window yet");

        w.view_x_start = 0.400;
        w.view_x_end = 0.402;
        let out_h = 800;
        let deep = w.plan_detail(1000, out_h).expect("deep zoom should plan");
        assert!(deep.fft_size < bins, "window not shortened: {}", deep.fft_size);
        let visible_samples = (0.002 * (2000.0 * 512.0)) as u64;
        assert!(
            deep.fft_size as u64 * 8 <= visible_samples,
            "{}-pt window still dominates {visible_samples} visible samples",
            deep.fft_size,
        );
        // ...but no shorter than that. The window is shortened to sharpen
        // time, not to leave the rows on screen with nothing to draw: with 800
        // rows wanting bins, the planner spends what the 8-window floor allows
        // rather than the 16-window fit it would otherwise settle for.
        assert!(
            deep.fft_size > fitted_fft_size(visible_samples, bins),
            "window shortened past what the display can show: {} bins over {out_h} rows",
            deep.fft_size,
        );

        // A view with few rows has no use for those bins, and gets the sharper
        // time axis instead.
        let short_view = w.plan_detail(1000, 64).expect("deep zoom should plan");
        assert!(
            short_view.fft_size < deep.fft_size,
            "{} bins for 64 rows is more than the view can show",
            short_view.fft_size,
        );

        // With the toggle off, the configured size is honoured at any zoom.
        w.auto_fft = false;
        assert_eq!(w.plan_detail(1000, bins).unwrap().fft_size, bins);
    }

    #[test]
    fn zooming_into_a_band_plans_a_decimated_re_analysis() {
        let bins = 512;
        let mut w = WaterfallState::new();
        w.load_frames(test_frames(4000, bins), 128);

        // A thirty-second of the spectrum, the whole capture in time.
        w.view_y_start = 0.40;
        w.view_y_end = 0.40 + 1.0 / 32.0;

        let req = w.plan_detail(1000, 800).expect("frequency zoom should plan");
        assert!(req.decim > 1, "no decimation planned");
        assert!(
            req.fft_size * req.decim > bins,
            "{} bins over 1/{} of the band is no finer than the base {bins}",
            req.fft_size,
            req.decim,
        );

        // The extracted band must be centred on what's on screen.
        let (lo, hi) = w.visible_band();
        assert!(
            (req.freq_center() - (lo + hi) * 0.5).abs() < 1e-4,
            "band centred at {} but the view is at {}",
            req.freq_center(),
            (lo + hi) * 0.5,
        );
        // ...and wide enough to hold it.
        let half = 0.5 / req.decim as f32;
        assert!(req.freq_center() - half <= lo && req.freq_center() + half >= hi);
    }

    /// A decimated layer, and the band it was asked for.
    fn band_zoom(view_lo: f32, view_hi: f32) -> (WaterfallState, DetailRequest) {
        let bins = 512;
        let mut w = WaterfallState::new();
        w.load_frames(test_frames(4000, bins), 128);
        w.zoom_to(0.0, 1.0, view_lo, view_hi);

        let req = w.plan_detail(1000, 800).expect("a frequency zoom should plan");
        assert!(req.decim > 1, "no decimation planned for a 1/32 band");
        let frames = (req.sample_count / req.hop as u64) as usize;
        w.set_detail(
            test_frames(frames, req.fft_size),
            req.start_sample,
            req.hop,
            req.decim,
            req.freq_center(),
        );
        (w, req)
    }

    #[test]
    fn a_band_layer_does_not_claim_its_filter_skirt() {
        // The decimator only keeps the middle of the band it extracts flat;
        // the edges roll off by tens of dB. Treating the whole extracted band
        // as usable let a frequency pan slide into the skirt, where every
        // signal quietly faded out instead of the display asking for the band
        // it had moved to.
        let (mut w, req) = band_zoom(0.40, 0.40 + 1.0 / 32.0);
        assert!(w.detail_covers_view(), "the layer should cover the view it was planned for");

        let (band_lo, band_hi) = layer_band(&w);
        let span = 1.0 / 32.0;
        w.zoom_to(0.0, 1.0, band_hi - span, band_hi);
        assert!(
            !w.detail_covers_view(),
            "the top of the extracted band ({band_lo}..{band_hi}) is the filter's skirt",
        );
        assert_eq!(w.pick_time_source(1000).bins, 512, "the skirt was drawn as data");
        assert_ne!(
            w.plan_detail(1000, 800),
            Some(req),
            "a view in the skirt should ask for the band it is now over",
        );
    }

    #[test]
    fn a_band_at_the_very_edge_of_the_spectrum_can_still_be_resolved() {
        // The extracted band is centred on the view, and only the trusted part
        // of it is ever shown — so the centre may sit close enough to the edge
        // that the untrusted remainder hangs off it. Holding the whole band
        // inside the spectrum instead left the outermost slice of every
        // capture stuck at the base resolution.
        let (w, _) = band_zoom(1.0 - 1.0 / 32.0, 1.0);
        assert!(
            w.detail_covers_view(),
            "a zoom to the top of the spectrum went unresolved",
        );
        let src = w.pick_time_source(1000);
        assert!(
            src.freq_hi - src.freq_lo < 1.0,
            "the whole-band base pass is still what's on screen",
        );
    }

    #[test]
    fn a_band_layer_is_used_only_where_it_applies() {
        let bins = 512;
        let mut w = WaterfallState::new();
        w.load_frames(test_frames(4000, bins), 128);
        w.view_y_start = 0.40;
        w.view_y_end = 0.40 + 1.0 / 32.0;

        let req = w.plan_detail(1000, 800).unwrap();
        let frames = (req.sample_count / req.hop as u64) as usize;
        w.set_detail(
            test_frames(frames, req.fft_size),
            req.start_sample,
            req.hop,
            req.decim,
            req.freq_center(),
        );

        let (band_lo, band_hi) = layer_band(&w);
        assert!((band_hi - band_lo - 1.0 / req.decim as f32).abs() < 1e-6);

        // Inside its band the layer wins: it resolves the view far more finely
        // than the base pass, even though it holds fewer frames.
        let source = w.pick_time_source(1000);
        assert_eq!(source.frames, frames);
        let (_, bins_across) = w.view_resolution();
        assert!(
            bins_across >= (w.view_y_end - w.view_y_start) * bins as f32 * req.decim as f32 - 1.0,
            "the band layer resolves {bins_across} bins across the view, no better than the base",
        );

        // Zoom back out past the band and the base data has to take over, or
        // the display would show one band's bins stretched across the whole
        // spectrum.
        w.view_y_start = 0.0;
        w.view_y_end = 1.0;
        let source = w.pick_time_source(1000);
        assert_eq!(source.bins, bins);
        assert_eq!((source.freq_lo, source.freq_hi), (0.0, 1.0));
    }
}
