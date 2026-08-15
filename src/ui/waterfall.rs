use std::time::{Duration, Instant};

use eframe::egui;

use crate::colormap::Colormap;
use crate::dsp::decimate::decim_for_span;
use crate::dsp::fft::fitted_fft_size;
use crate::ui::markers::MarkerState;
use crate::ui::psd::TraceVisibility;
use crate::ui::theme;

/// Upper bound on the texture we upload, guarding against huge windows / DPI.
/// The backend's own limit is honoured too, whichever is smaller.
const MAX_TEX_DIM: usize = 4096;

/// Stop shrinking the time axis once a pyramid level gets this short.
const MIN_PYRAMID_FRAMES: usize = 256;

/// Frames collapsed into one per pyramid level. At 4:1 the whole pyramid costs
/// ~1/3 of the base data (1/4 + 1/16 + …) instead of the ~100% a 2:1 chain
/// would, while a render still box-averages at most 4 frames per column.
const PYRAMID_FACTOR: usize = 4;

/// Resolution of the combined colormap + gamma table used while colorizing.
const SHADE_STEPS: usize = 1024;

/// Let the view stop moving before re-analyzing, so one zoom gesture issues a
/// single request instead of one per frame.
const DETAIL_DEBOUNCE: Duration = Duration::from_millis(120);

/// Assume an in-flight re-analysis is never coming back after this long.
const DETAIL_TIMEOUT: Duration = Duration::from_secs(10);

/// Frames the PSD traces will scan before they start sampling every nth.
const MAX_TRACE_FRAMES: usize = 8192;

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

/// One level of the time-axis mip pyramid.
///
/// Level 0 is the raw data; each subsequent level averages groups of
/// `PYRAMID_FACTOR` frames, so a zoomed-out view can read ~1 value per output
/// column instead of scanning (and throwing away) thousands of frames.
struct Level {
    /// dB values, frame-major: `data[frame * bins + bin]`.
    data: Vec<f32>,
    frames: usize,
}

/// A finer re-analysis of part of the file, covering the zoomed-in view.
///
/// The whole-file pass fixes the resolution of both axes. Zooming past it can
/// only stretch what it produced, so once a view wants more columns than the
/// file has frames — or more rows than the analysis has bins across the visible
/// band — that slice is re-run: at a smaller hop for time, and mixed down and
/// decimated for frequency. Positions are kept as fractions of the file and of
/// the full frequency span, so the renderer treats this and the base pyramid
/// identically.
struct DetailLayer {
    /// dB values, frame-major: `data[frame * bins + bin]`.
    data: Vec<f32>,
    frames: usize,
    /// Frequency bins, i.e. the FFT size this layer was analyzed with. May be
    /// smaller than the base layer's: a shorter window buys time resolution.
    bins: usize,
    /// Fraction of the file at the first frame.
    frac_start: f32,
    /// Fraction of the file advanced per frame.
    frac_per_frame: f32,
    /// Fraction of the file one frame's window spans. A zoom-FFT window covers
    /// `bins * decim` samples, which can be a sizeable slice of a short capture.
    window_frac: f32,
    /// The band these bins span, as fractions of the full spectrum with
    /// 0 at -fs/2. A full-band layer is 0.0 to 1.0; a zoom-FFT layer covers
    /// `1 / decim` of it, and so resolves that much finer.
    freq_lo: f32,
    freq_hi: f32,
}

impl DetailLayer {
    fn frac_end(&self) -> f32 {
        self.frac_start + (self.frames.saturating_sub(1)) as f32 * self.frac_per_frame
    }

    /// How far into the file the layer says anything about. The last frame
    /// starts a whole window before the end of the slice — it has to, since a
    /// frame needs a window of samples behind it — but what it measured runs
    /// to the end of that window.
    fn reach(&self) -> f32 {
        self.frac_end() + self.window_frac
    }

    fn covers_time(&self, x0: f32, x1: f32) -> bool {
        self.frac_start <= x0 && self.reach() >= x1
    }

    /// Whether the layer spans a band, given as fractions with 0 at -fs/2.
    fn covers_band(&self, lo: f32, hi: f32) -> bool {
        self.freq_lo <= lo + 1e-6 && self.freq_hi >= hi - 1e-6
    }
}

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

/// One layer to resample from: a pyramid level or the detail layer. Both are
/// frames on a uniform grid in file-fraction space, covering some band.
struct TimeSource<'a> {
    data: &'a [f32],
    frames: usize,
    bins: usize,
    frac_start: f32,
    frac_per_frame: f32,
    freq_lo: f32,
    freq_hi: f32,
}

impl TimeSource<'_> {
    /// Where a point on the full frequency axis (0 at -fs/2, 1 at +fs/2) falls
    /// in this layer's bins.
    fn bin_coord(&self, band_frac: f32) -> f32 {
        let width = (self.freq_hi - self.freq_lo).max(f32::MIN_POSITIVE);
        (band_frac - self.freq_lo) / width * self.bins as f32
    }

    /// Bins this layer devotes to a band `span` wide.
    fn bins_across(&self, span: f32) -> f32 {
        let width = (self.freq_hi - self.freq_lo).max(f32::MIN_POSITIVE);
        span / width * self.bins as f32
    }

    fn row(&self, frame: usize) -> &[f32] {
        &self.data[frame * self.bins..(frame + 1) * self.bins]
    }

    /// The inverse of [`Self::bin_coord`]: where a bin sits on the full
    /// frequency axis.
    fn band_of_bin(&self, bin: f32) -> f32 {
        self.freq_lo + bin / self.bins.max(1) as f32 * (self.freq_hi - self.freq_lo)
    }
}

/// Spectrum traces across the visible band, for the PSD panel.
///
/// Values run from the bottom of [`Self::band`] to the top, one per bin of the
/// layer currently on screen.
#[derive(Default)]
pub struct PsdTraces {
    pub avg: Vec<f32>,
    pub max: Vec<f32>,
    /// The band these bins span, as fractions with 0 at -fs/2.
    pub band: (f32, f32),
}

impl PsdTraces {
    pub fn is_empty(&self) -> bool {
        self.avg.is_empty()
    }
}

/// What the cached traces were computed from.
#[derive(Clone, Copy, PartialEq)]
struct TraceKey {
    view: [f32; 4],
    out_w: usize,
    epoch: u64,
}

/// Everything that affects the rendered pixels. Re-render only when it changes.
#[derive(Clone, Copy, PartialEq)]
struct RenderKey {
    view: [f32; 4],
    size: [usize; 2],
    floor_db: f32,
    ceiling_db: f32,
    gamma: f32,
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
    pub fn load_frames(&mut self, frames: Vec<Vec<f32>>, hop_size: usize) {
        self.bins = frames.first().map_or(0, |f| f.len());
        self.num_frames = if self.bins == 0 { 0 } else { frames.len() };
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

        // Reset view to show everything
        self.view_x_start = 0.0;
        self.view_x_end = 1.0;
        self.view_y_start = 0.0;
        self.view_y_end = 1.0;

        if self.num_frames == 0 {
            return;
        }

        // Flatten into one contiguous buffer; the renderer streams whole frames.
        let bins = self.bins;
        let mut base = Vec::with_capacity(self.num_frames * bins);
        for frame in &frames {
            if frame.len() == bins {
                base.extend_from_slice(frame);
            } else {
                // Ragged tail frame: pad so the row stride stays uniform.
                base.extend_from_slice(&frame[..frame.len().min(bins)]);
                base.resize(base.len() + bins.saturating_sub(frame.len()), f32::NEG_INFINITY);
            }
        }
        drop(frames);

        self.build_pyramid(base);
        self.auto_range();
    }

    /// Build the time-axis mip pyramid from the full-resolution data.
    fn build_pyramid(&mut self, base: Vec<f32>) {
        let bins = self.bins;
        self.levels.push(Level {
            data: base,
            frames: self.num_frames,
        });

        while self.levels.last().is_some_and(|l| l.frames > MIN_PYRAMID_FRAMES) {
            let src = self.levels.last().unwrap();
            let out_frames = src.frames.div_ceil(PYRAMID_FACTOR);
            let mut data = vec![0.0_f32; out_frames * bins];

            for f in 0..out_frames {
                let first = f * PYRAMID_FACTOR;
                let last = (first + PYRAMID_FACTOR).min(src.frames);
                let dst = &mut data[f * bins..(f + 1) * bins];

                for src_frame in first..last {
                    let row = &src.data[src_frame * bins..(src_frame + 1) * bins];
                    for (d, s) in dst.iter_mut().zip(row) {
                        *d += *s;
                    }
                }
                let inv = 1.0 / (last - first) as f32;
                for d in dst.iter_mut() {
                    *d *= inv;
                }
            }

            self.levels.push(Level {
                data,
                frames: out_frames,
            });
        }
    }

    /// Set floor/ceiling from the data's dB distribution.
    ///
    /// Percentiles rather than min/max: a single dead bin or one DC spike would
    /// otherwise stretch the range until everything collapses into one color.
    /// The ceiling sits at p99.5 rather than the extreme tail because LO leakage
    /// occupies a whole row — around 0.05% of all cells at a typical FFT size —
    /// which is enough to drag a p99.9 ceiling up by 20 dB and dim everything
    /// else. Signals above the ceiling simply clip to the top color.
    pub fn auto_range(&mut self) {
        let Some(level) = self.levels.first() else {
            return;
        };

        // Sample a bounded subset. The stride is forced odd so it stays coprime
        // with the (power-of-two) bin count — otherwise we'd sample the same few
        // frequency bins over and over.
        let total = level.data.len();
        let mut stride = (total / 250_000).max(1);
        if stride > 1 && stride.is_multiple_of(2) {
            stride += 1;
        }

        let mut samples: Vec<f32> = level
            .data
            .iter()
            .step_by(stride)
            .copied()
            .filter(|v| v.is_finite())
            .collect();

        if samples.len() < 2 {
            return;
        }
        samples.sort_unstable_by(f32::total_cmp);

        let pct = |p: f32| samples[((samples.len() - 1) as f32 * p) as usize];
        let mut floor = pct(0.05);
        let mut ceiling = pct(0.995);

        // Keep a usable span even for near-constant data (e.g. pure noise).
        if ceiling - floor < 12.0 {
            let mid = (ceiling + floor) * 0.5;
            floor = mid - 6.0;
            ceiling = mid + 6.0;
        }

        self.floor_db = (floor * 10.0).round() / 10.0;
        self.ceiling_db = (ceiling * 10.0).round() / 10.0;
        self.last_key = None;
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

    /// Mark as needing re-render (e.g. when the colormap changes).
    pub fn mark_dirty(&mut self) {
        self.last_key = None;
    }

    /// Returns true if we have data to display.
    pub fn has_data(&self) -> bool {
        self.num_frames > 0 && self.bins > 0
    }

    /// Total samples spanned by the loaded frames.
    fn file_span_samples(&self) -> f64 {
        self.num_frames as f64 * self.hop_base as f64
    }

    /// Clamp a view range to the part any analysis can actually cover.
    ///
    /// A frame needs a whole window of samples behind it, so no layer — base or
    /// detail — places one past the last base frame. Judging coverage against
    /// the raw view instead would leave a view touching the end of the file
    /// permanently unsatisfiable, re-requesting the same slice every frame.
    fn coverable(&self, x0: f32, x1: f32) -> (f32, f32) {
        let last = self.num_frames.saturating_sub(1) as f32 / self.num_frames.max(1) as f32;
        (x0.min(last), x1.min(last))
    }

    /// The band on screen, as fractions of the full span with 0 at -fs/2.
    ///
    /// The view's y runs downwards from the top of the image, which is +fs/2.
    pub fn visible_band(&self) -> (f32, f32) {
        (1.0 - self.view_y_end, 1.0 - self.view_y_start)
    }

    /// Whether the detail layer, if there is one, spans the whole view.
    fn detail_covers_view(&self) -> bool {
        let (x0, x1) = self.coverable(self.view_x_start, self.view_x_end);
        let (lo, hi) = self.visible_band();
        self.detail
            .as_ref()
            .is_some_and(|d| d.covers_time(x0, x1) && d.covers_band(lo, hi))
    }

    /// Frames and bins the best layer covering the view can spread across it.
    fn view_resolution(&self) -> (f32, f32) {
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
    fn needs_finer_analysis(&self, out_w: usize, out_h: usize) -> bool {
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
        frames: Vec<Vec<f32>>,
        start_sample: u64,
        hop: usize,
        decim: usize,
        freq_center: f32,
    ) {
        self.detail_in_flight = None;

        let Some(bins) = frames.first().map(|f| f.len()) else {
            return;
        };
        if self.num_frames == 0 || bins == 0 {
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

        let mut data = Vec::with_capacity(frames.len() * bins);
        for frame in &frames {
            if frame.len() == bins {
                data.extend(frame.iter().map(|v| v + rbw_offset_db));
            }
        }

        let half_band = 0.5 / decim as f32;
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
        });
        self.last_key = None;
        self.data_epoch += 1;
        self.psd_cache = None;
    }

    /// Decide whether the current view needs a finer re-analysis than the
    /// whole-file pass can provide, and queue one if so.
    fn update_detail_request(&mut self, ctx: &egui::Context, out_w: usize, out_h: usize) {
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

    /// Longest window that still leaves the visible span looking like a
    /// spectrogram rather than a smear, capped by the configured FFT size.
    fn window_for(&self, visible_samples: u64, decim: usize) -> usize {
        if self.auto_fft {
            fitted_fft_size(visible_samples / decim.max(1) as u64, self.bins)
        } else {
            self.bins
        }
    }

    /// Work out the slice, hop, window and decimation that would make the
    /// current view sharp on both axes.
    fn plan_detail(&self, out_w: usize, out_h: usize) -> Option<DetailRequest> {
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
        let mut fft_size = self.window_for(visible_samples, decim);

        // Decimating stretches the window over `decim` times as many original
        // samples. Once two of them no longer fit across the view there is
        // nothing left to see, so give the frequency zoom back a factor at a
        // time until they do.
        while decim > 1
            && (fft_size as u64).saturating_mul(decim as u64).saturating_mul(2) > visible_samples
        {
            decim /= 2;
            fft_size = self.window_for(visible_samples, decim);
        }

        // If the shortened window hands the band back no more bins than the
        // base pass already had, the mixing and filtering would buy nothing.
        if fft_size.saturating_mul(decim) <= self.bins {
            decim = 1;
            fft_size = self.window_for(visible_samples, 1);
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

        // Centre the extracted band on the view, but keep it inside the
        // spectrum: a band running off the edge would wrap around and show the
        // opposite end of the capture folded into it.
        let half_band = 0.5 / decim as f32;
        let center = ((lo + hi) * 0.5).clamp(half_band, 1.0 - half_band);

        Some(DetailRequest {
            start_sample,
            sample_count,
            hop,
            fft_size,
            decim,
            freq_center_bits: center.to_bits(),
        })
    }

    /// The layer the current view should be resampled from.
    fn pick_time_source(&self, out_w: usize) -> TimeSource<'_> {
        // Coarsest pyramid level that still has ~1 frame per output column.
        let visible_frames = (self.view_x_end - self.view_x_start) * self.num_frames as f32;
        let frames_per_px = visible_frames / out_w as f32;
        let level_idx = if frames_per_px > PYRAMID_FACTOR as f32 {
            let steps = frames_per_px.log2() / (PYRAMID_FACTOR as f32).log2();
            (steps.floor() as usize).min(self.levels.len() - 1)
        } else {
            0
        };
        let level = &self.levels[level_idx];
        let base = TimeSource {
            data: &level.data,
            frames: level.frames,
            bins: self.bins,
            frac_start: 0.0,
            frac_per_frame: 1.0 / level.frames as f32,
            freq_lo: 0.0,
            freq_hi: 1.0,
        };

        // Use the detail layer when it spans the view and is finer on either
        // axis. A band layer can be coarser in time than the base — the work
        // budget coarsens the hop before it gives up frequency resolution —
        // and that is the right trade once the view has been zoomed into a band.
        let (lo, hi) = self.visible_band();
        match &self.detail {
            Some(detail)
                if self.detail_covers_view()
                    && (detail.frac_per_frame < base.frac_per_frame
                        || (hi - lo) / (detail.freq_hi - detail.freq_lo) * detail.bins as f32
                            > base.bins_across(hi - lo)) =>
            {
                TimeSource {
                    data: &detail.data,
                    frames: detail.frames,
                    bins: detail.bins,
                    frac_start: detail.frac_start,
                    frac_per_frame: detail.frac_per_frame,
                    freq_lo: detail.freq_lo,
                    freq_hi: detail.freq_hi,
                }
            }
            _ => base,
        }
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

    /// The finest layer holding a point: the zoomed-in re-analysis where it
    /// applies — that is what's on screen — and the full-resolution base
    /// data otherwise.
    fn finest_source_at(&self, x: f32, band: f32) -> Option<TimeSource<'_>> {
        if let Some(d) = &self.detail
            && d.frames > 0
            && d.covers_time(x, x)
            && d.covers_band(band, band)
        {
            return Some(TimeSource {
                data: &d.data,
                frames: d.frames,
                bins: d.bins,
                frac_start: d.frac_start,
                frac_per_frame: d.frac_per_frame,
                freq_lo: d.freq_lo,
                freq_hi: d.freq_hi,
            });
        }

        let level = self.levels.first()?;
        Some(TimeSource {
            data: &level.data,
            frames: level.frames,
            bins: self.bins,
            frac_start: 0.0,
            frac_per_frame: 1.0 / level.frames.max(1) as f32,
            freq_lo: 0.0,
            freq_hi: 1.0,
        })
    }

    /// Look up the full-resolution dB value at a point in the data.
    ///
    /// `x` is a fraction of the file, `band` a fraction of the spectrum.
    pub fn value_at_data(&self, x: f32, band: f32) -> f32 {
        let Some(src) = self.finest_source_at(x, band) else {
            return f32::NAN;
        };
        if src.frames == 0 || src.bins == 0 {
            return f32::NAN;
        }
        // Casts from float to int saturate, so a point left of or below the
        // layer lands on its first frame or bin rather than wrapping.
        let frame = (((x - src.frac_start) / src.frac_per_frame) as usize).min(src.frames - 1);
        let bin = (src.bin_coord(band) as usize).min(src.bins - 1);
        src.row(frame)[bin]
    }

    /// Look up the dB value at a point in view space.
    ///
    /// `frac_x` / `frac_y` are fractions of the visible rect, y measured from
    /// the top (highest frequency).
    fn value_at(&self, frac_x: f32, frac_y: f32) -> f32 {
        let (x, band) = self.view_to_data(frac_x, frac_y);
        self.value_at_data(x, band)
    }

    /// Bins of `src` that fall inside the visible band, as a half-open range.
    fn visible_bins(&self, src: &TimeSource<'_>) -> (usize, usize) {
        let (lo, hi) = self.visible_band();
        let last = src.bins.saturating_sub(1);
        let b0 = (src.bin_coord(lo).floor() as usize).min(last);
        let b1 = (src.bin_coord(hi).ceil() as usize).clamp(b0 + 1, src.bins);
        (b0, b1)
    }

    /// Frames of `src` that fall inside the visible time range.
    fn visible_frames(&self, src: &TimeSource<'_>) -> (usize, usize) {
        let coord = |x: f32| (x - src.frac_start) / src.frac_per_frame.max(f32::MIN_POSITIVE);
        let last = src.frames.saturating_sub(1);
        let f0 = (coord(self.view_x_start).floor() as usize).min(last);
        let f1 = (coord(self.view_x_end).ceil() as usize).clamp(f0 + 1, src.frames);
        (f0, f1)
    }

    /// Average and peak spectrum across the visible time range.
    ///
    /// Computed from the same layer the image is drawn from, so the traces
    /// always describe what is on screen: zoomed out that means frames the
    /// pyramid has already averaged, and the peak trace is a peak of those
    /// averages rather than of individual windows. Zoomed in far enough to
    /// resolve single frames, both are exact.
    ///
    /// Averaging happens in dB, matching the pyramid and the image.
    pub fn traces(&mut self, out_w: usize) -> &PsdTraces {
        let key = TraceKey {
            view: [self.view_x_start, self.view_x_end, self.view_y_start, self.view_y_end],
            out_w,
            epoch: self.data_epoch,
        };
        if self.psd_cache.as_ref().map(|(k, _)| *k) != Some(key) {
            let traces = self.compute_traces(out_w);
            self.psd_cache = Some((key, traces));
        }
        &self.psd_cache.as_ref().expect("just populated").1
    }

    fn compute_traces(&self, out_w: usize) -> PsdTraces {
        let mut traces = PsdTraces::default();
        if !self.has_data() {
            return traces;
        }
        let src = self.pick_time_source(out_w);
        let (b0, b1) = self.visible_bins(&src);
        let (f0, f1) = self.visible_frames(&src);
        let n = b1 - b0;

        // A wide view can cover more frames than the traces need; sampling
        // every nth keeps a hover redraw cheap. The pyramid has usually
        // already brought the count down to roughly one frame per column.
        let stride = ((f1 - f0) / MAX_TRACE_FRAMES).max(1);

        traces.avg = vec![0.0; n];
        traces.max = vec![f32::NEG_INFINITY; n];
        let mut count = 0.0_f32;
        for f in (f0..f1).step_by(stride) {
            let row = &src.row(f)[b0..b1];
            for (i, &v) in row.iter().enumerate() {
                traces.avg[i] += v;
                traces.max[i] = traces.max[i].max(v);
            }
            count += 1.0;
        }
        if count > 0.0 {
            for v in &mut traces.avg {
                *v /= count;
            }
        }

        traces.band = (src.band_of_bin(b0 as f32), src.band_of_bin(b1 as f32));
        traces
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

    /// Time-averaged spectrum over a rectangle of the data, and the band its
    /// bins span. Both rectangle bounds are fractions, as elsewhere.
    ///
    /// Unlike the display traces this averages powers rather than decibels,
    /// which is what a level measurement means — averaging dB reads low on
    /// anything noisy, by about 2.5 dB on Gaussian noise. It also reads from
    /// the finest layer available rather than the one the image was drawn
    /// from, so a measurement does not get coarser just because the window is
    /// small.
    pub fn region_trace(
        &self,
        x0: f32,
        x1: f32,
        band_lo: f32,
        band_hi: f32,
    ) -> Option<(Vec<f32>, (f32, f32))> {
        let src = self.finest_source_at((x0 + x1) * 0.5, (band_lo + band_hi) * 0.5)?;
        if src.frames == 0 || src.bins == 0 {
            return None;
        }

        let b0 = (src.bin_coord(band_lo).floor() as usize).min(src.bins - 1);
        let b1 = (src.bin_coord(band_hi).ceil() as usize).clamp(b0 + 1, src.bins);
        let coord = |x: f32| (x - src.frac_start) / src.frac_per_frame.max(f32::MIN_POSITIVE);
        let f0 = (coord(x0).floor() as usize).min(src.frames - 1);
        let f1 = (coord(x1).ceil() as usize).clamp(f0 + 1, src.frames);

        let stride = ((f1 - f0) / MAX_TRACE_FRAMES).max(1);
        let mut acc = vec![0.0_f64; b1 - b0];
        let mut count = 0.0_f64;
        for f in (f0..f1).step_by(stride) {
            for (a, &db) in acc.iter_mut().zip(&src.row(f)[b0..b1]) {
                *a += db_to_power(db);
            }
            count += 1.0;
        }
        if count == 0.0 {
            return None;
        }

        let trace = acc
            .iter()
            .map(|p| 10.0 * (p / count).max(1e-30).log10() as f32)
            .collect();
        Some((trace, (src.band_of_bin(b0 as f32), src.band_of_bin(b1 as f32))))
    }

    /// The single spectrum at a point in the file, over the same bins and band
    /// as [`Self::traces`].
    pub fn cursor_trace(&self, x: f32, out_w: usize) -> Vec<f32> {
        if !self.has_data() {
            return Vec::new();
        }
        let src = self.pick_time_source(out_w);
        let (b0, b1) = self.visible_bins(&src);
        let coord = (x - src.frac_start) / src.frac_per_frame.max(f32::MIN_POSITIVE);
        let frame = (coord as usize).min(src.frames.saturating_sub(1));
        if src.frames == 0 {
            return Vec::new();
        }
        src.row(frame)[b0..b1].to_vec()
    }

    /// Resample the visible region into `pixels` at `out_w` x `out_h`.
    fn render(&mut self, colormap: &dyn Colormap, out_w: usize, out_h: usize) {
        if !self.has_data() || out_w == 0 || out_h == 0 {
            return;
        }
        // Borrow the scratch buffers out of `self` so the levels stay readable.
        let mut col_buf = std::mem::take(&mut self.col_buf);
        let mut pixels = std::mem::take(&mut self.pixels);

        // ── Pass 1: resample the time axis into per-column spectra ───────────
        // The bin count and the band they cover both come from whichever layer
        // we draw from: a zoomed-in detail layer may have been analyzed with a
        // shorter window, over a decimated slice of the spectrum.
        let (bins, src_lo, src_hi) = {
            // Scoped so the borrow ends before the buffers are put back.
            let source = self.pick_time_source(out_w);
            let bins = source.bins;
            let lf = source.frames;

            col_buf.clear();
            col_buf.resize(out_w * bins, 0.0);

            // Frame coordinates of the view within this source.
            let x0 = (self.view_x_start - source.frac_start) / source.frac_per_frame;
            let step = ((self.view_x_end - self.view_x_start) / source.frac_per_frame
                / out_w as f32)
                .max(f32::MIN_POSITIVE);

            for col in 0..out_w {
                let a = x0 + col as f32 * step;
                let dst = &mut col_buf[col * bins..(col + 1) * bins];

                if step >= 1.0 {
                    // Minifying: box-average every frame the column covers. Averaging
                    // (not max-hold) keeps the noise floor at its true level instead
                    // of pulling it up to meet the signal.
                    let f0 = (a.max(0.0) as usize).min(lf - 1);
                    let f1 = ((a + step).ceil().max(0.0) as usize).clamp(f0 + 1, lf);
                    for f in f0..f1 {
                        let src = &source.data[f * bins..(f + 1) * bins];
                        for (d, s) in dst.iter_mut().zip(src) {
                            *d += *s;
                        }
                    }
                    let inv = 1.0 / (f1 - f0) as f32;
                    for d in dst.iter_mut() {
                        *d *= inv;
                    }
                } else {
                    // Magnifying: interpolate between neighbouring frames.
                    let c = (a + step * 0.5 - 0.5).clamp(0.0, (lf - 1) as f32);
                    let f0 = c.floor() as usize;
                    let f1 = (f0 + 1).min(lf - 1);
                    let t = c - f0 as f32;
                    let s0 = &source.data[f0 * bins..(f0 + 1) * bins];
                    let s1 = &source.data[f1 * bins..(f1 + 1) * bins];
                    for (bin, d) in dst.iter_mut().enumerate() {
                        *d = s0[bin] + (s1[bin] - s0[bin]) * t;
                    }
                }
            }

            (bins, source.freq_lo, source.freq_hi)
        };
        self.active_bins = bins;
        self.active_band = src_hi - src_lo;

        // ── Pass 2: resample the frequency axis and colorize ─────────────────
        let shades = shade_table(colormap, self.gamma);
        let range = self.ceiling_db - self.floor_db;
        let inv_range = if range.abs() > 1e-6 { 1.0 / range } else { 0.0 };
        let floor_db = self.floor_db;

        pixels.clear();
        pixels.resize(out_w * out_h * 4, 0);

        let band_width = (src_hi - src_lo).max(f32::MIN_POSITIVE);
        let dy = (self.view_y_end - self.view_y_start) / out_h as f32;
        let bin_span = dy / band_width * bins as f32;

        for row in 0..out_h {
            // Image space y (0 = top) maps to the band fraction (1 - y), since
            // bin 0 is the bottom of the layer's band; that fraction then maps
            // into the layer's own bins, which may only span part of the
            // spectrum.
            let bin_hi = (1.0 - (self.view_y_start + row as f32 * dy) - src_lo) / band_width
                * bins as f32;
            let bin_lo = bin_hi - bin_span;
            let out_row = &mut pixels[row * out_w * 4..(row + 1) * out_w * 4];

            if bin_span >= 1.0 {
                let b0 = (bin_lo.max(0.0) as usize).min(bins - 1);
                let b1 = (bin_hi.ceil().max(0.0) as usize).clamp(b0 + 1, bins);
                let inv = 1.0 / (b1 - b0) as f32;

                for col in 0..out_w {
                    let src = &col_buf[col * bins + b0..col * bins + b1];
                    let mut acc = 0.0;
                    for &v in src {
                        acc += v;
                    }
                    let shade = shade_index(acc * inv, floor_db, inv_range);
                    out_row[col * 4..col * 4 + 4].copy_from_slice(&shades[shade]);
                }
            } else {
                let c = ((bin_lo + bin_hi) * 0.5 - 0.5).clamp(0.0, (bins - 1) as f32);
                let b0 = c.floor() as usize;
                let b1 = (b0 + 1).min(bins - 1);
                let t = c - b0 as f32;

                for col in 0..out_w {
                    let base = col * bins;
                    let v = col_buf[base + b0] + (col_buf[base + b1] - col_buf[base + b0]) * t;
                    let shade = shade_index(v, floor_db, inv_range);
                    out_row[col * 4..col * 4 + 4].copy_from_slice(&shades[shade]);
                }
            }
        }

        self.col_buf = col_buf;
        self.pixels = pixels;
        self.tex_size = [out_w, out_h];
    }

    /// Re-render and re-upload the texture if anything it depends on changed.
    fn sync_texture(&mut self, ui: &egui::Ui, colormap: &dyn Colormap, out_w: usize, out_h: usize) {
        let key = RenderKey {
            view: [
                self.view_x_start,
                self.view_x_end,
                self.view_y_start,
                self.view_y_end,
            ],
            size: [out_w, out_h],
            floor_db: self.floor_db,
            ceiling_db: self.ceiling_db,
            gamma: self.gamma,
        };

        if self.last_key == Some(key) && self.texture.is_some() {
            return;
        }

        self.render(colormap, out_w, out_h);
        self.last_key = Some(key);

        let image = egui::ColorImage::from_rgba_unmultiplied(self.tex_size, &self.pixels);
        let options = egui::TextureOptions::LINEAR;
        match &mut self.texture {
            Some(handle) => handle.set(image, options),
            None => {
                self.texture = Some(ui.ctx().load_texture("waterfall", image, options));
            }
        }
    }

    /// Draw the waterfall spectrogram.
    ///
    /// `psd` turns on the trace strip beside it and says which traces to show.
    pub fn draw(
        &mut self,
        ui: &mut egui::Ui,
        colormap: &dyn Colormap,
        sample_rate: f64,
        center_freq: f64,
        markers: &mut MarkerState,
        psd: Option<TraceVisibility>,
    ) {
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

        let waterfall_width =
            (available.x - left_margin - right_margin - psd_width - psd_gap).max(64.0);
        let waterfall_height = (available.y - top_margin - bottom_margin).max(64.0);

        let (response, painter) = ui.allocate_painter(available, egui::Sense::click_and_drag());
        let rect = response.rect;

        let waterfall_rect = egui::Rect::from_min_size(
            egui::pos2(rect.min.x + left_margin, rect.min.y + top_margin),
            egui::vec2(waterfall_width, waterfall_height),
        );
        let psd_rect = egui::Rect::from_min_size(
            egui::pos2(waterfall_rect.max.x + psd_gap, waterfall_rect.min.y),
            egui::vec2(psd_width, waterfall_height),
        );

        // ── Handle zoom and pan (before rendering, so it lands this frame) ──
        self.handle_interaction(&response, waterfall_rect);
        markers.handle_input(&response, waterfall_rect, self);

        // ── Render the visible region at the widget's own pixel density ──
        let ppp = ui.ctx().pixels_per_point();
        // Exceeding the backend's max texture side is a panic, so respect it.
        let max_dim = ui.ctx().input(|i| i.max_texture_side).clamp(1, MAX_TEX_DIM);
        let out_w = ((waterfall_width * ppp).round() as usize).clamp(1, max_dim);
        let out_h = ((waterfall_height * ppp).round() as usize).clamp(1, max_dim);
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

        // ── Markers and region measurement ───────────────────────────
        markers.refresh_stats(self, sample_rate, center_freq);
        markers.draw(&painter, waterfall_rect, self, sample_rate, center_freq);

        // ── Hover crosshair + readout ────────────────────────────────
        if let Some(hover_pos) = response.hover_pos() {
            if waterfall_rect.contains(hover_pos) {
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

    /// Handle scroll-to-zoom and drag-to-pan on the waterfall.
    fn handle_interaction(&mut self, response: &egui::Response, waterfall_rect: egui::Rect) {
        // Scroll to zoom
        let scroll = response.ctx.input(|i| i.raw_scroll_delta);
        if scroll.y != 0.0 {
            if let Some(hover_pos) = response.hover_pos() {
                if waterfall_rect.contains(hover_pos) {
                    let shift = response.ctx.input(|i| i.modifiers.shift);
                    let ctrl = response.ctx.input(|i| i.modifiers.ctrl || i.modifiers.command);

                    // Smooth exponential zoom factor based on scroll magnitude
                    let zoom_scale = (-scroll.y * 0.003).exp();

                    let zoom_x_factor = if shift { 1.0 } else { zoom_scale };
                    let zoom_y_factor = if ctrl { 1.0 } else { zoom_scale };

                    let cur_x_range = self.view_x_end - self.view_x_start;
                    let cur_y_range = self.view_y_end - self.view_y_start;

                    let new_x_range = (cur_x_range * zoom_x_factor).clamp(0.0001, 1.0);
                    let new_y_range = (cur_y_range * zoom_y_factor).clamp(0.0001, 1.0);

                    // Fractional position of hover cursor within visible rect
                    let frac_x = ((hover_pos.x - waterfall_rect.min.x) / waterfall_rect.width())
                        .clamp(0.0, 1.0);
                    let frac_y = ((hover_pos.y - waterfall_rect.min.y) / waterfall_rect.height())
                        .clamp(0.0, 1.0);

                    // Data coordinate under cursor
                    let data_x = self.view_x_start + frac_x * cur_x_range;
                    let data_y = self.view_y_start + frac_y * cur_y_range;

                    // New view limits maintaining anchor at cursor position
                    let mut new_x_start = data_x - frac_x * new_x_range;
                    let mut new_x_end = new_x_start + new_x_range;

                    if new_x_start < 0.0 {
                        new_x_start = 0.0;
                        new_x_end = (new_x_start + new_x_range).min(1.0);
                    } else if new_x_end > 1.0 {
                        new_x_end = 1.0;
                        new_x_start = (new_x_end - new_x_range).max(0.0);
                    }

                    let mut new_y_start = data_y - frac_y * new_y_range;
                    let mut new_y_end = new_y_start + new_y_range;

                    if new_y_start < 0.0 {
                        new_y_start = 0.0;
                        new_y_end = (new_y_start + new_y_range).min(1.0);
                    } else if new_y_end > 1.0 {
                        new_y_end = 1.0;
                        new_y_start = (new_y_end - new_y_range).max(0.0);
                    }

                    self.view_x_start = new_x_start;
                    self.view_x_end = new_x_end;
                    self.view_y_start = new_y_start;
                    self.view_y_end = new_y_end;
                }
            }
        }

        // Drag to pan. The right button is left alone: that is how a region
        // gets swept out for measurement.
        if response.dragged_by(egui::PointerButton::Primary) {
            let delta = response.drag_delta();
            let x_range = self.view_x_end - self.view_x_start;
            let y_range = self.view_y_end - self.view_y_start;

            let dx = -delta.x / waterfall_rect.width() * x_range;
            let dy = -delta.y / waterfall_rect.height() * y_range;

            // Clamp pan to [0, 1]
            let new_x_start = (self.view_x_start + dx).clamp(0.0, 1.0 - x_range);
            let new_y_start = (self.view_y_start + dy).clamp(0.0, 1.0 - y_range);

            self.view_x_end = new_x_start + x_range;
            self.view_x_start = new_x_start;
            self.view_y_end = new_y_start + y_range;
            self.view_y_start = new_y_start;
        }

        // Double-click to reset zoom
        if response.double_clicked() {
            self.reset_view();
        }
    }

    /// Zoom the view onto a rectangle of the data, given as fractions of the
    /// file and of the spectrum.
    pub fn zoom_to(&mut self, x0: f32, x1: f32, band_lo: f32, band_hi: f32) {
        // A degenerate rectangle would leave nothing on screen, so keep a
        // sliver either way.
        const MIN_SPAN: f32 = 1e-5;
        let (x0, x1) = (x0.min(x1), x1.max(x0 + MIN_SPAN));
        let (lo, hi) = (band_lo.min(band_hi), band_hi.max(band_lo + MIN_SPAN));

        self.view_x_start = x0.clamp(0.0, 1.0);
        self.view_x_end = x1.clamp(self.view_x_start + MIN_SPAN, 1.0);
        self.view_y_start = (1.0 - hi).clamp(0.0, 1.0);
        self.view_y_end = (1.0 - lo).clamp(self.view_y_start + MIN_SPAN, 1.0);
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
    }

    /// Get the number of frames.
    #[allow(dead_code)]
    pub fn frame_count(&self) -> usize {
        self.num_frames
    }
}

/// Build the colormap table with the contrast curve already baked in, so the
/// per-pixel path is a single array index.
fn shade_table(colormap: &dyn Colormap, gamma: f32) -> Vec<[u8; 4]> {
    let lut = colormap.lut();
    (0..SHADE_STEPS)
        .map(|i| {
            let t = i as f32 / (SHADE_STEPS - 1) as f32;
            let shaped = if (gamma - 1.0).abs() < 1e-3 { t } else { t.powf(gamma) };
            lut[((shaped * 255.0 + 0.5) as usize).min(255)]
        })
        .collect()
}

/// Linear power for a dB value; a non-finite level holds no power.
#[inline]
fn db_to_power(db: f32) -> f64 {
    if db.is_finite() {
        10.0_f64.powf(db as f64 / 10.0)
    } else {
        0.0
    }
}

/// Map a dB value onto an index into the shade table.
#[inline]
fn shade_index(db: f32, floor_db: f32, inv_range: f32) -> usize {
    let t = ((db - floor_db) * inv_range).clamp(0.0, 1.0);
    (t * (SHADE_STEPS - 1) as f32) as usize
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::colormap;

    /// Frames are this many samples apart in the tests below.
    const TEST_HOP: usize = 512;

    /// frames[time][bin], with a constant floor and one bright bin.
    fn test_frames(num_frames: usize, bins: usize) -> Vec<Vec<f32>> {
        (0..num_frames)
            .map(|t| {
                (0..bins)
                    .map(|b| if b == bins / 4 && t % 2 == 0 { 0.0 } else { -80.0 })
                    .collect()
            })
            .collect()
    }

    #[test]
    fn pyramid_shrinks_until_short() {
        let mut w = WaterfallState::new();
        w.load_frames(test_frames(40_000, 16), TEST_HOP);

        assert_eq!(w.levels[0].frames, 40_000);
        for pair in w.levels.windows(2) {
            assert_eq!(pair[1].frames, pair[0].frames.div_ceil(PYRAMID_FACTOR));
        }
        assert!(w.levels.last().unwrap().frames <= MIN_PYRAMID_FRAMES);

        // The whole pyramid above level 0 must stay a small fraction of the data.
        let base = w.levels[0].data.len();
        let extra: usize = w.levels[1..].iter().map(|l| l.data.len()).sum();
        assert!(extra * 2 < base, "pyramid overhead {extra} vs base {base}");
    }

    #[test]
    fn auto_range_ignores_outliers() {
        let mut frames = test_frames(500, 64);
        // A single dead bin used to drag the floor down and flatten everything.
        frames[10][0] = -400.0;
        let mut w = WaterfallState::new();
        w.load_frames(frames, TEST_HOP);

        assert!(w.floor_db > -100.0, "floor {} pulled down by outlier", w.floor_db);
        assert!(w.ceiling_db > w.floor_db);
    }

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

    #[test]
    fn detail_layer_supersedes_the_base_data() {
        let bins = 64;
        let num_frames = 1000;
        let mut w = WaterfallState::new();
        w.load_frames(test_frames(num_frames, bins), TEST_HOP);
        w.view_x_start = 0.40;
        w.view_x_end = 0.41;

        // Base data is what gets used until a detail layer arrives.
        assert_eq!(w.pick_time_source(1000).frames, num_frames);

        let req = w.plan_detail(1000, bins).unwrap();
        let frames = (req.sample_count / req.hop as u64) as usize;
        w.set_detail(test_frames(frames, bins), req.start_sample, req.hop, 1, 0.5);

        let source = w.pick_time_source(1000);
        assert_eq!(source.frames, frames);
        assert!(source.frac_per_frame < 1.0 / num_frames as f32);

        // Zooming back out must fall back to the pyramid, not stretch the slice.
        w.view_x_start = 0.0;
        w.view_x_end = 1.0;
        assert!(w.pick_time_source(1000).frames <= num_frames);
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
                        2_400_000.0,
                        915_000_000.0,
                        &mut markers,
                        Some(TraceVisibility::default()),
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
        let deep = w.plan_detail(1000, bins).expect("deep zoom should plan");
        assert!(deep.fft_size < bins, "window not shortened: {}", deep.fft_size);
        let visible_samples = 0.002 * (2000.0 * 512.0);
        assert!(
            (deep.fft_size as f32) < visible_samples / 8.0,
            "{}-pt window still dominates {visible_samples} visible samples",
            deep.fft_size,
        );

        // With the toggle off, the configured size is honoured at any zoom.
        w.auto_fft = false;
        assert_eq!(w.plan_detail(1000, bins).unwrap().fft_size, bins);
    }

    #[test]
    fn detail_with_a_shorter_window_renders_and_keeps_the_floor() {
        // The detail layer has a different bin count from the base, so the
        // renderer has to take its stride from the layer, not from self.bins.
        let base_bins = 512;
        let detail_bins = 64;
        let mut w = WaterfallState::new();
        w.load_frames(test_frames(500, base_bins), 128);
        w.floor_db = -80.0;
        w.ceiling_db = 0.0;
        w.view_x_start = 0.40;
        w.view_x_end = 0.41;

        let request = w.plan_detail(600, base_bins).unwrap();
        let frames = (request.sample_count / request.hop as u64) as usize;
        w.set_detail(
            test_frames(frames, detail_bins),
            request.start_sample,
            request.hop,
            1,
            0.5,
        );

        assert_eq!(w.pick_time_source(600).bins, detail_bins);
        w.render(colormap::default_colormap().as_ref(), 600, 400);
        assert_eq!(w.pixels.len(), 600 * 400 * 4);
        assert_eq!(w.active_fft_size(), detail_bins);

        // A quarter as many bins would raise the noise floor 9 dB without the
        // resolution-bandwidth correction; the stored values must be referenced
        // back to the base bin width instead.
        let expected = -80.0 + 10.0 * (detail_bins as f32 / base_bins as f32).log10();
        let stored = w.detail.as_ref().unwrap().data[0];
        assert!(
            (stored - expected).abs() < 0.01,
            "detail floor {stored} not referenced to the base bin width ({expected})",
        );
    }

    /// The band a detail layer analyzed at `decim` around `center` spans.
    fn layer_band(w: &WaterfallState) -> (f32, f32) {
        let d = w.detail.as_ref().expect("no detail layer");
        (d.freq_lo, d.freq_hi)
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

    #[test]
    fn a_band_layer_draws_at_the_frequency_it_belongs_to() {
        // A tone in the middle of a zoomed-in band must render in the middle of
        // the image: the renderer has to map rows through the layer's band, not
        // assume its bins cover the whole spectrum.
        let bins = 512;
        let detail_bins = 256;
        let decim = 16;
        let mut w = WaterfallState::new();
        w.load_frames(test_frames(4000, bins), 128);
        w.floor_db = -80.0;
        w.ceiling_db = 20.0;
        w.view_y_start = 0.40;
        w.view_y_end = 0.40 + 1.0 / 32.0;

        let (lo, hi) = w.visible_band();
        let center = (lo + hi) * 0.5;

        // Bright bin exactly at the band centre, which is the middle of the view.
        let bright = detail_bins / 2;
        let frames: Vec<Vec<f32>> = (0..300)
            .map(|_| {
                (0..detail_bins)
                    .map(|b| if b == bright { 0.0 } else { -80.0 })
                    .collect()
            })
            .collect();
        w.set_detail(frames, 0, 2000, decim, center);

        let (out_w, out_h) = (200, 400);
        w.render(colormap::default_colormap().as_ref(), out_w, out_h);

        let luma = |row: usize| {
            let p = (row * out_w + out_w / 2) * 4;
            w.pixels[p] as u32 + w.pixels[p + 1] as u32 + w.pixels[p + 2] as u32
        };
        let brightest = (0..out_h).max_by_key(|&r| luma(r)).unwrap();
        assert!(
            (brightest as i32 - out_h as i32 / 2).abs() <= 3,
            "tone at the band centre drew at row {brightest} of {out_h}",
        );
        assert_eq!(w.active_decim(), decim);
    }

    #[test]
    fn traces_cover_the_visible_band() {
        let bins = 128;
        let mut w = WaterfallState::new();
        w.load_frames(test_frames(2000, bins), 512);

        // Whole spectrum: one trace point per bin, peaking where the tone is.
        let traces = w.traces(500);
        assert_eq!(traces.avg.len(), bins);
        assert_eq!(traces.band, (0.0, 1.0));
        let peak = (0..bins).max_by(|&a, &b| traces.max[a].total_cmp(&traces.max[b])).unwrap();
        assert_eq!(peak, bins / 4, "trace peak is not at the tone's bin");

        // The tone is only in every other frame, so it stands above the average
        // by less than it does above the peak trace.
        let (avg, max) = (traces.avg[bins / 4], traces.max[bins / 4]);
        assert!(max > avg, "max-hold {max} is not above the average {avg}");

        // Zoom to the top half: the traces follow the view.
        w.view_y_start = 0.0;
        w.view_y_end = 0.5;
        let traces = w.traces(500);
        assert!(traces.band.0 >= 0.5 - 1e-6 && traces.band.1 <= 1.0 + 1e-6);
        assert!(traces.avg.len() <= bins / 2 + 1);
    }

    #[test]
    fn auto_range_survives_a_dc_spike() {
        // LO leakage lights up one bin in every frame. That whole row must not
        // be allowed to set the ceiling, or the rest of the image goes dim.
        let bins = 2048;
        let mut clean = test_frames(400, bins);
        let mut spiked = clean.clone();
        for frame in &mut spiked {
            frame[bins / 2] = 40.0;
        }

        let mut a = WaterfallState::new();
        a.load_frames(std::mem::take(&mut clean), TEST_HOP);
        let mut b = WaterfallState::new();
        b.load_frames(spiked, TEST_HOP);

        assert!(
            (a.ceiling_db - b.ceiling_db).abs() < 3.0,
            "DC spike moved the ceiling from {} to {}",
            a.ceiling_db,
            b.ceiling_db,
        );
    }

    #[test]
    fn render_orientation_and_extremes() {
        let bins = 64;
        let mut w = WaterfallState::new();
        w.load_frames(test_frames(200, bins), TEST_HOP);
        w.floor_db = -80.0;
        w.ceiling_db = 0.0;

        let (out_w, out_h) = (100, bins);
        w.render(colormap::default_colormap().as_ref(), out_w, out_h);
        assert_eq!(w.pixels.len(), out_w * out_h * 4);

        // The bright bin sits at bins/4 from the bottom, i.e. 3/4 down the image.
        let bright_row = out_h - 1 - bins / 4;
        let luma = |row: usize| {
            let p = (row * out_w + out_w / 2) * 4;
            w.pixels[p] as u32 + w.pixels[p + 1] as u32 + w.pixels[p + 2] as u32
        };
        assert!(
            luma(bright_row) > luma(bright_row - 4) * 2,
            "signal row is not brighter than the floor",
        );
    }

    #[test]
    fn zoomed_view_reads_full_resolution() {
        // Zooming into 1% of a long file must resolve individual frames rather
        // than magnifying a pre-baked, already-decimated image.
        let bins = 64;
        let num_frames = 20_000;
        let mut w = WaterfallState::new();
        w.load_frames(test_frames(num_frames, bins), TEST_HOP);
        w.floor_db = -80.0;
        w.ceiling_db = 0.0;
        w.view_x_start = 0.5;
        w.view_x_end = 0.5 + 20.0 / num_frames as f32; // 20 frames across

        // One output row per bin, so row and bin line up exactly.
        w.render(colormap::default_colormap().as_ref(), 400, bins);

        // Alternating frames means alternating bright/dark stripes must appear.
        let row = bins - 1 - bins / 4;
        let mut min = u32::MAX;
        let mut max = 0;
        for col in 0..400 {
            let p = (row * 400 + col) * 4;
            let l = w.pixels[p] as u32 + w.pixels[p + 1] as u32 + w.pixels[p + 2] as u32;
            min = min.min(l);
            max = max.max(l);
        }
        assert!(max > min * 2, "zoomed view lost per-frame detail");
    }
}
