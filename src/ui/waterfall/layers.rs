//! The layers the display reads from, and the reductions taken off them.
//!
//! Three kinds of storage answer the same question — what was the level at this
//! time and this frequency — at different resolutions: the base analysis, the
//! time-axis mip pyramid built from it, and a zoomed-in re-analysis of one
//! slice. [`TimeSource`] is the common view of them, so the renderer and the
//! measurements never have to care which one they are looking at.

use crate::dsp::detect::DetectSettings;

use super::WaterfallState;

/// Stop shrinking the time axis once a pyramid level gets this short.
pub(super) const MIN_PYRAMID_FRAMES: usize = 256;

/// Frames collapsed into one per pyramid level. At 4:1 the whole pyramid costs
/// ~1/3 of the base data (1/4 + 1/16 + …) instead of the ~100% a 2:1 chain
/// would, while a render still box-averages at most 4 frames per column.
pub(super) const PYRAMID_FACTOR: usize = 4;

/// Frames the PSD traces will scan before they start sampling every nth.
const MAX_TRACE_FRAMES: usize = 8192;

/// How far below the noise the colour scale starts. Enough that the noise is
/// still drawn as texture rather than as flat black, and no more.
const NOISE_HEADROOM_DB: f32 = 6.0;

/// Narrowest colour scale auto-ranging will settle on.
const MIN_RANGE_DB: f32 = 24.0;

/// Width of the histogram bins the noise floor is found in.
const LEVEL_BIN_DB: f32 = 1.0;

/// The level a capture spends most of its time and bandwidth at.
///
/// That is its noise floor, whatever else is in it: a signal is by definition
/// the exception, however loud and however many there are. Taking the mode
/// rather than a percentile means nothing has to be assumed about how much of
/// the span or of the time is occupied, and the dead edges of an
/// over-wide capture are left out of it rather than defining it.
///
/// `sorted` must be sorted ascending and hold at least two values.
fn modal_level(sorted: &[f32]) -> f32 {
    // The outermost thousandth at each end is dropped first: one dead bin at
    // -300 dB would otherwise stretch the histogram until the whole capture
    // fell into a single bin of it.
    let last = sorted.len() - 1;
    let lo = sorted[last / 1000];
    let hi = sorted[last - last / 1000];
    // Non-finite values were filtered out before the sort, so this is only
    // the genuinely flat case.
    if hi <= lo {
        return lo;
    }

    let count = (((hi - lo) / LEVEL_BIN_DB).ceil() as usize).clamp(1, 4096);
    let width = (hi - lo) / count as f32;
    let mut hist = vec![0_u32; count];
    for &v in sorted {
        let bin = ((v - lo) / width) as isize;
        if let Ok(bin) = usize::try_from(bin) {
            hist[bin.min(count - 1)] += 1;
        }
    }

    // Smoothed over three bins before the peak is taken: the exact bin
    // boundaries are arbitrary, and a flat-topped distribution can otherwise
    // hand the peak to whichever neighbour the rounding favoured.
    let at = |i: usize| hist.get(i).copied().unwrap_or(0) as u64;
    let peak = (0..count)
        .max_by_key(|&i| at(i.wrapping_sub(1)) + at(i) + at(i + 1))
        .unwrap_or(0);

    lo + (peak as f32 + 0.5) * width
}

/// One level of the time-axis mip pyramid.
///
/// Level 0 is the raw data; each subsequent level averages groups of
/// `PYRAMID_FACTOR` frames, so a zoomed-out view can read ~1 value per output
/// column instead of scanning (and throwing away) thousands of frames.
pub(super) struct Level {
    /// dB values, frame-major: `data[frame * bins + bin]`.
    pub(super) data: Vec<f32>,
    pub(super) frames: usize,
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
pub(super) struct DetailLayer {
    /// dB values, frame-major: `data[frame * bins + bin]`.
    pub(super) data: Vec<f32>,
    pub(super) frames: usize,
    /// Frequency bins, i.e. the FFT size this layer was analyzed with. May be
    /// smaller than the base layer's: a shorter window buys time resolution.
    pub(super) bins: usize,
    /// Fraction of the file at the first frame.
    pub(super) frac_start: f32,
    /// Fraction of the file advanced per frame.
    pub(super) frac_per_frame: f32,
    /// Fraction of the file one frame's window spans. A zoom-FFT window covers
    /// `bins * decim` samples, which can be a sizeable slice of a short capture.
    pub(super) window_frac: f32,
    /// The band these bins span, as fractions of the full spectrum with
    /// 0 at -fs/2. A full-band layer is 0.0 to 1.0; a zoom-FFT layer covers
    /// `1 / decim` of it, and so resolves that much finer.
    pub(super) freq_lo: f32,
    pub(super) freq_hi: f32,
    /// The part of that band the decimator kept flat. Outside it the bins hold
    /// the filter's skirt rather than the spectrum, so the layer only speaks
    /// for this much of it, however many bins it has.
    pub(super) trust_lo: f32,
    pub(super) trust_hi: f32,
}

impl DetailLayer {
    pub(super) fn frac_end(&self) -> f32 {
        self.frac_start + (self.frames.saturating_sub(1)) as f32 * self.frac_per_frame
    }

    /// How far into the file the layer says anything about. The last frame
    /// starts a whole window before the end of the slice — it has to, since a
    /// frame needs a window of samples behind it — but what it measured runs
    /// to the end of that window.
    pub(super) fn reach(&self) -> f32 {
        self.frac_end() + self.window_frac
    }

    pub(super) fn covers_time(&self, x0: f32, x1: f32) -> bool {
        self.frac_start <= x0 && self.reach() >= x1
    }

    /// Whether the layer speaks for a band, given as fractions with 0 at
    /// -fs/2. Only the trusted part counts: a view straddling the edge of a
    /// decimated layer would show the filter rolling off as if the signals in
    /// it had faded.
    pub(super) fn covers_band(&self, lo: f32, hi: f32) -> bool {
        self.trust_lo <= lo + 1e-6 && self.trust_hi >= hi - 1e-6
    }
}

/// One layer to resample from: a pyramid level or the detail layer. Both are
/// frames on a uniform grid in file-fraction space, covering some band.
pub(super) struct TimeSource<'a> {
    pub(super) data: &'a [f32],
    pub(super) frames: usize,
    pub(super) bins: usize,
    pub(super) frac_start: f32,
    pub(super) frac_per_frame: f32,
    pub(super) freq_lo: f32,
    pub(super) freq_hi: f32,
}

impl TimeSource<'_> {
    /// Where a point on the full frequency axis (0 at -fs/2, 1 at +fs/2) falls
    /// in this layer's bins.
    pub(super) fn bin_coord(&self, band_frac: f32) -> f32 {
        let width = (self.freq_hi - self.freq_lo).max(f32::MIN_POSITIVE);
        (band_frac - self.freq_lo) / width * self.bins as f32
    }

    /// Bins this layer devotes to a band `span` wide.
    pub(super) fn bins_across(&self, span: f32) -> f32 {
        let width = (self.freq_hi - self.freq_lo).max(f32::MIN_POSITIVE);
        span / width * self.bins as f32
    }

    pub(super) fn row(&self, frame: usize) -> &[f32] {
        &self.data[frame * self.bins..(frame + 1) * self.bins]
    }

    /// The inverse of [`Self::bin_coord`]: where a bin sits on the full
    /// frequency axis.
    pub(super) fn band_of_bin(&self, bin: f32) -> f32 {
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

/// Power across the visible band as it changes over time.
///
/// Values run from the start of [`Self::span`] to its end, in dBFS.
#[derive(Default)]
pub struct PowerTrace {
    /// Mean band power for each point.
    pub db: Vec<f32>,
    /// The lowest and highest frame power the point covers. Where a point
    /// spans many frames — a whole capture across a few hundred columns — the
    /// mean alone flattens bursts into a smear, and the envelope is what shows
    /// a duty cycle. Zoomed in far enough that a point is one frame, the three
    /// coincide.
    pub lo: Vec<f32>,
    pub hi: Vec<f32>,
    /// File fractions the points span.
    pub span: (f32, f32),
}

impl PowerTrace {
    pub fn is_empty(&self) -> bool {
        self.db.is_empty()
    }
}

/// One signal the detector found, in data coordinates: fractions of the file
/// along time and of the spectrum along frequency.
pub struct DetectedChannel {
    pub band_lo: f32,
    pub band_hi: f32,
    pub bursts: Vec<DetectedBurst>,
    pub burst_count: usize,
    pub snr_db: f32,
    /// Fraction of the visible span the bursts occupy.
    pub duty: f32,
    /// Mean burst length, as a fraction of the file.
    pub mean_burst_x: f32,
    /// Median spacing between burst starts, once there are enough to mean
    /// something.
    pub interval_x: Option<f32>,
    /// On throughout: a carrier or leakage rather than traffic.
    pub continuous: bool,
    /// Covers the whole span on screen — usually the broadband step made by
    /// something else keying on and off.
    pub spans_view: bool,
    /// How much of its bounding box the weakest-shaped burst actually fills.
    /// Well under 1 means the box is the wrong shape for what is inside it.
    pub min_fill: f32,
}

/// One keying of a channel.
pub struct DetectedBurst {
    pub x0: f32,
    pub x1: f32,
    pub band_lo: f32,
    pub band_hi: f32,
}

/// What the detector found in the visible region, strongest first.
#[derive(Default)]
pub struct Detections {
    pub channels: Vec<DetectedChannel>,
    /// Detections dropped for being shorter than the duration floor.
    pub brief_detections: usize,
}

/// What the cached detections were computed from.
#[derive(Clone, Copy, PartialEq)]
pub(super) struct DetectKey {
    view: [f32; 4],
    out_w: usize,
    epoch: u64,
    threshold_db: u32,
    bridge_frames: usize,
    min_cells: usize,
    min_frames: usize,
}

/// What the cached traces were computed from.
#[derive(Clone, Copy, PartialEq)]
pub(super) struct TraceKey {
    pub(super) view: [f32; 4],
    pub(super) out_w: usize,
    pub(super) epoch: u64,
}

impl WaterfallState {
    /// Build the time-axis mip pyramid from the full-resolution data.
    pub(super) fn build_pyramid(&mut self, base: Vec<f32>) {
        let bins = self.bins;
        self.levels.push(Level {
            data: base,
            frames: self.num_frames,
        });

        while self.levels.last().is_some_and(|l| l.frames > MIN_PYRAMID_FRAMES) {
            let src = self.levels.last().unwrap();
            let out_frames = src.frames.div_ceil(PYRAMID_FACTOR);
            let mut data = vec![0.0_f32; out_frames * bins];
            let mut acc = vec![0.0_f64; bins];

            for f in 0..out_frames {
                let first = f * PYRAMID_FACTOR;
                let last = (first + PYRAMID_FACTOR).min(src.frames);
                let dst = &mut data[f * bins..(f + 1) * bins];
                acc.fill(0.0);

                // Averaged as power, not as dB. The mean of the dB values is
                // the geometric mean of the power, which a brief burst barely
                // moves: one frame in sixteen at 25 dB over the floor lifts a
                // dB average by 1.6 dB and a power average by 13. Two or three
                // pyramid levels deep — which is where a whole capture on one
                // screen reads from — that is the difference between a burst
                // you can see and one indistinguishable from the noise, and it
                // is also why two passes of the same emitter can come out at
                // very different brightnesses depending on how they happen to
                // straddle the frames being collapsed.
                for src_frame in first..last {
                    let row = &src.data[src_frame * bins..(src_frame + 1) * bins];
                    for (a, s) in acc.iter_mut().zip(row) {
                        *a += db_to_power(*s);
                    }
                }
                let inv = 1.0 / (last - first) as f64;
                for (d, a) in dst.iter_mut().zip(&acc) {
                    *d = power_to_db(*a * inv);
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
    /// The floor is anchored to the noise rather than to a low percentile. A
    /// percentile has nothing under it to hold it in place: the noise is
    /// Rayleigh, so its own deep fades run 15-20 dB below its mean, and a
    /// capture taken wider than the front end passes has dead bins at both
    /// edges of the span that are lower still. Both drag a low percentile well
    /// under the level the signals actually sit in, and the picture then opens
    /// with its noise floor rendered a third of the way up the colour ramp:
    /// a bright, busy background with only the top of the ramp left to tell
    /// signals apart. Anchored to the noise, the same captures put their floor
    /// at about a sixth of the ramp and the signals stand out.
    ///
    /// The ceiling sits at p99.5 rather than the extreme tail because LO
    /// leakage occupies a whole row — around 0.05% of all cells at a typical
    /// FFT size — which is enough to drag a p99.9 ceiling up by 20 dB and dim
    /// everything else. Signals above the ceiling simply clip to the top color.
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
        let floor = modal_level(&samples) - NOISE_HEADROOM_DB;
        let mut ceiling = pct(0.995);

        // Keep a usable span even where there is nothing above the noise — a
        // capture of an empty band still has its texture worth looking at.
        if ceiling - floor < MIN_RANGE_DB {
            ceiling = floor + MIN_RANGE_DB;
        }

        self.floor_db = (floor * 10.0).round() / 10.0;
        self.ceiling_db = (ceiling * 10.0).round() / 10.0;
        self.last_key = None;
    }

    /// Total samples spanned by the loaded frames.
    pub(super) fn file_span_samples(&self) -> f64 {
        self.num_frames as f64 * self.hop_base as f64
    }

    /// The layer the current view should be resampled from.
    pub(super) fn pick_time_source(&self, out_w: usize) -> TimeSource<'_> {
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

    /// The finest layer holding a point: the zoomed-in re-analysis where it
    /// applies — that is what's on screen — and the full-resolution base
    /// data otherwise.
    pub(super) fn finest_source_at(&self, x: f32, band: f32) -> Option<TimeSource<'_>> {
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
    pub(super) fn value_at(&self, frac_x: f32, frac_y: f32) -> f32 {
        let (x, band) = self.view_to_data(frac_x, frac_y);
        self.value_at_data(x, band)
    }

    /// Bins of `src` that fall inside the visible band, as a half-open range.
    pub(super) fn visible_bins(&self, src: &TimeSource<'_>) -> (usize, usize) {
        let (lo, hi) = self.visible_band();
        let last = src.bins.saturating_sub(1);
        let b0 = (src.bin_coord(lo).floor() as usize).min(last);
        let b1 = (src.bin_coord(hi).ceil() as usize).clamp(b0 + 1, src.bins);
        (b0, b1)
    }

    /// Frames of `src` that fall inside the visible time range.
    pub(super) fn visible_frames(&self, src: &TimeSource<'_>) -> (usize, usize) {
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

    /// Power across the visible band over time, one point per column.
    ///
    /// The dual of [`Self::traces`]: that reduces the visible rectangle along
    /// time to give a spectrum, this reduces it along frequency to give a
    /// power envelope. Powers are summed across the band, not averaged, so the
    /// value is the power in the band rather than the power in an average bin —
    /// which is what makes a burst's on and off levels comparable.
    pub fn power_trace(&mut self, out_w: usize) -> &PowerTrace {
        let key = TraceKey {
            view: [self.view_x_start, self.view_x_end, self.view_y_start, self.view_y_end],
            out_w,
            epoch: self.data_epoch,
        };
        if self.power_cache.as_ref().map(|(k, _)| *k) != Some(key) {
            let trace = self.compute_power(out_w);
            self.power_cache = Some((key, trace));
        }
        &self.power_cache.as_ref().expect("just populated").1
    }

    fn compute_power(&self, out_w: usize) -> PowerTrace {
        let mut trace = PowerTrace::default();
        if !self.has_data() || out_w == 0 {
            return trace;
        }
        let src = self.pick_time_source(out_w);
        let (b0, b1) = self.visible_bins(&src);
        let (f0, f1) = self.visible_frames(&src);
        let frames = f1 - f0;
        if frames == 0 {
            return trace;
        }

        // One point per column at most. More would be invisible; fewer would
        // throw away burst structure the image is showing.
        let points = frames.min(out_w);
        let mut sums = vec![0.0_f64; points];
        let mut counts = vec![0.0_f64; points];
        let mut lo = vec![f64::MAX; points];
        let mut hi = vec![0.0_f64; points];

        for f in f0..f1 {
            let bucket = ((f - f0) * points / frames).min(points - 1);
            let power: f64 = src.row(f)[b0..b1].iter().map(|&db| db_to_power(db)).sum();
            sums[bucket] += power;
            counts[bucket] += 1.0;
            lo[bucket] = lo[bucket].min(power);
            hi[bucket] = hi[bucket].max(power);
        }

        let to_db = |p: f64| 10.0 * p.max(1e-30).log10() as f32;
        trace.db = sums
            .iter()
            .zip(&counts)
            .map(|(sum, count)| {
                if *count > 0.0 {
                    to_db(sum / count)
                } else {
                    f32::NEG_INFINITY
                }
            })
            .collect();
        trace.lo = lo.iter().map(|p| to_db(p.min(f64::MAX))).collect();
        trace.hi = hi.iter().map(|p| to_db(*p)).collect();
        trace.span = (
            src.frac_start + f0 as f32 * src.frac_per_frame,
            src.frac_start + f1 as f32 * src.frac_per_frame,
        );
        trace
    }

    /// Signals found in the visible region, in data coordinates.
    ///
    /// Detection runs on the layer the image is drawn from, so it sees what
    /// you see: zoomed out, bursts shorter than a column have already been
    /// averaged into it, and zooming in finds them. That also bounds the cost,
    /// since the pyramid keeps the grid to roughly a column per pixel.
    pub fn detections(&mut self, out_w: usize, settings: &DetectSettings) -> &Detections {
        let key = DetectKey {
            view: [self.view_x_start, self.view_x_end, self.view_y_start, self.view_y_end],
            out_w,
            epoch: self.data_epoch,
            threshold_db: settings.threshold_db.to_bits(),
            bridge_frames: settings.bridge_frames,
            min_cells: settings.min_cells,
            min_frames: settings.min_frames,
        };
        if self.detect_cache.as_ref().map(|(k, _)| *k) != Some(key) {
            let found = self.compute_detections(out_w, settings);
            self.detect_cache = Some((key, found));
        }
        &self.detect_cache.as_ref().expect("just populated").1
    }

    fn compute_detections(&self, out_w: usize, settings: &DetectSettings) -> Detections {
        let mut out = Detections::default();
        if !self.has_data() || out_w == 0 {
            return out;
        }
        let src = self.pick_time_source(out_w);
        let (b0, b1) = self.visible_bins(&src);
        let (f0, f1) = self.visible_frames(&src);
        if f1 <= f0 || b1 <= b0 {
            return out;
        }

        // The detector wants a contiguous grid, and the visible region is a
        // window into a larger one.
        let (frames, bins) = (f1 - f0, b1 - b0);
        let mut grid = Vec::with_capacity(frames * bins);
        for f in f0..f1 {
            grid.extend_from_slice(&src.row(f)[b0..b1]);
        }

        let x_of = |frame: usize| src.frac_start + (f0 + frame) as f32 * src.frac_per_frame;
        let band_of = |bin: usize| src.band_of_bin((b0 + bin) as f32);

        let started = std::time::Instant::now();
        let found = crate::dsp::detect::detect(&grid, frames, bins, settings);
        log::debug!(
            "detected {} channels in {}x{} cells in {:?}",
            found.channels.len(),
            frames,
            bins,
            started.elapsed(),
        );
        out.brief_detections = found.brief_detections;
        out.channels = found
            .channels
            .into_iter()
            .map(|c| DetectedChannel {
                band_lo: band_of(c.bin0),
                band_hi: band_of(c.bin1),
                bursts: c
                    .bursts
                    .iter()
                    .map(|b| DetectedBurst {
                        x0: x_of(b.frame0),
                        x1: x_of(b.frame1),
                        band_lo: band_of(b.bin0),
                        band_hi: band_of(b.bin1),
                    })
                    .collect(),
                burst_count: c.bursts.len(),
                snr_db: c.snr_db(),
                duty: c.duty,
                mean_burst_x: c.mean_burst_frames() * src.frac_per_frame,
                interval_x: c.interval_frames.map(|f| f * src.frac_per_frame),
                continuous: c.continuous,
                spans_view: c.spans_view,
                min_fill: c.min_fill(),
            })
            .collect();
        out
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

/// The dB level a linear power stands for, floored well under anything an
/// analysis produces so that a silent cell reads as very quiet rather than as
/// negative infinity.
#[inline]
fn power_to_db(power: f64) -> f32 {
    (10.0 * power.max(1e-30).log10()) as f32
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dsp::spectrum::Spectrogram;
    use crate::ui::waterfall::fixtures::*;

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
        let mut rows = test_rows(500, 64);
        // A single dead bin used to drag the floor down and flatten everything.
        rows[10][0] = -400.0;
        let mut w = WaterfallState::new();
        w.load_frames(Spectrogram::from_rows(rows), TEST_HOP);

        assert!(w.floor_db > -100.0, "floor {} pulled down by outlier", w.floor_db);
        assert!(w.ceiling_db > w.floor_db);
    }

    #[test]
    fn the_colour_floor_follows_the_noise_not_the_quiet_edges_of_the_span() {
        // A capture taken wider than the front end passes has dead bins at
        // both edges of the span, well below the noise the signals sit in. A
        // low percentile lands in them, and the picture then opens with its
        // noise floor a third of the way up the colour ramp: a bright, busy
        // background with only the top of the ramp left to tell signals apart.
        let bins = 256;
        let frames = 300;
        let edge = bins / 8; // the outer eighth at each end is filtered away
        let rows: Vec<Vec<f32>> = (0..frames)
            .map(|t| {
                (0..bins)
                    .map(|b| {
                        if b < edge || b >= bins - edge {
                            -95.0
                        } else if b == bins / 2 && t % 5 == 0 {
                            -50.0
                        } else {
                            -77.0
                        }
                    })
                    .collect()
            })
            .collect();

        let mut w = WaterfallState::new();
        w.load_frames(Spectrogram::from_rows(rows), TEST_HOP);

        assert!(
            (w.floor_db - (-77.0 - NOISE_HEADROOM_DB)).abs() < 2.0,
            "floor {} is not anchored to the -77 dB noise",
            w.floor_db,
        );
        let noise_on_ramp = (-77.0 - w.floor_db) / (w.ceiling_db - w.floor_db);
        assert!(
            noise_on_ramp < 0.3,
            "noise renders {:.0}% up the colour ramp",
            noise_on_ramp * 100.0,
        );
    }

    #[test]
    fn the_colour_scale_keeps_a_usable_span_over_bare_noise() {
        let bins = 64;
        let rows: Vec<Vec<f32>> = (0..300).map(|_| vec![-80.0_f32; bins]).collect();
        let mut w = WaterfallState::new();
        w.load_frames(Spectrogram::from_rows(rows), TEST_HOP);

        assert!(w.floor_db < -80.0, "floor {} is above the noise", w.floor_db);
        assert!(
            w.ceiling_db - w.floor_db >= MIN_RANGE_DB - 0.2,
            "span {} is too narrow to shade anything",
            w.ceiling_db - w.floor_db,
        );
    }

    #[test]
    fn a_brief_burst_survives_being_collapsed_into_the_pyramid() {
        // One frame in sixteen, 30 dB over the floor. Averaged as dB it would
        // come back under 2 dB up and be indistinguishable from the noise at
        // any zoomed-out view; averaged as the power it stands for, it is
        // still most of the way up.
        let bins = 8;
        let frames = 4096;
        let rows: Vec<Vec<f32>> = (0..frames)
            .map(|t| {
                let level = if t % 16 == 0 { -50.0 } else { -80.0 };
                vec![level; bins]
            })
            .collect();

        let mut w = WaterfallState::new();
        w.load_frames(Spectrogram::from_rows(rows), TEST_HOP);

        let top = w.levels.last().expect("no pyramid");
        assert!(top.frames < frames, "the pyramid did not shrink");
        let collapsed = top.data[0];
        assert!(
            collapsed > -70.0,
            "a burst 30 dB up came back at {collapsed} dB over a -80 dB floor",
        );
        // And it has not been turned into a peak hold: a burst that fills one
        // frame in sixteen must still read below one that fills them all.
        assert!(collapsed < -55.0, "collapsed level {collapsed} is a peak, not a mean");
    }

    #[test]
    fn the_noise_floor_is_found_whatever_sits_on_top_of_it() {
        // Half the span occupied by a strong signal must not move the floor:
        // the mode is the level most cells share, not the middle of the range.
        let quiet: Vec<f32> = (0..2000).map(|i| -80.0 + (i % 7) as f32 * 0.4).collect();
        let loud: Vec<f32> = (0..1200).map(|i| -30.0 + (i % 5) as f32 * 0.3).collect();
        let mut all: Vec<f32> = quiet.iter().chain(&loud).copied().collect();
        all.sort_unstable_by(f32::total_cmp);

        let mode = modal_level(&all);
        assert!((mode - -79.0).abs() < 2.0, "mode {mode} is not the noise floor");
    }

    #[test]
    fn auto_range_survives_a_dc_spike() {
        // LO leakage lights up one bin in every frame. That whole row must not
        // be allowed to set the ceiling, or the rest of the image goes dim.
        let bins = 2048;
        let clean = test_rows(400, bins);
        let mut spiked = clean.clone();
        for frame in &mut spiked {
            frame[bins / 2] = 40.0;
        }

        let mut a = WaterfallState::new();
        a.load_frames(Spectrogram::from_rows(clean), TEST_HOP);
        let mut b = WaterfallState::new();
        b.load_frames(Spectrogram::from_rows(spiked), TEST_HOP);

        assert!(
            (a.ceiling_db - b.ceiling_db).abs() < 3.0,
            "DC spike moved the ceiling from {} to {}",
            a.ceiling_db,
            b.ceiling_db,
        );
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

    #[test]
    fn detections_come_back_in_data_coordinates() {
        // Four bursts in bins 32..48 of 128, ten frames long, every hundred.
        let bins = 128;
        let frames = 400;
        let rows: Vec<Vec<f32>> = (0..frames)
            .map(|f| {
                let on = f % 100 < 10;
                (0..bins)
                    .map(|b| if on && (32..48).contains(&b) { -20.0 } else { -90.0 })
                    .collect()
            })
            .collect();

        let mut w = WaterfallState::new();
        w.load_frames(Spectrogram::from_rows(rows), TEST_HOP);

        let found = w.detections(400, &DetectSettings::default());
        assert_eq!(found.channels.len(), 1, "expected one channel");
        let channel = &found.channels[0];
        assert_eq!(channel.burst_count, 4);
        assert!(!channel.continuous);

        // Grid coordinates have to come back as fractions of the spectrum and
        // of the file, or the boxes would be drawn somewhere else entirely.
        assert!((channel.band_lo - 32.0 / 128.0).abs() < 0.01, "lo {}", channel.band_lo);
        assert!((channel.band_hi - 48.0 / 128.0).abs() < 0.01, "hi {}", channel.band_hi);
        assert!((channel.mean_burst_x - 10.0 / 400.0).abs() < 0.005);
        assert_eq!(channel.interval_x.map(|x| (x * 400.0).round()), Some(100.0));
        assert!((channel.duty - 0.1).abs() < 0.02, "duty {}", channel.duty);

        let first = &channel.bursts[0];
        assert!(first.x0 < 0.01 && (first.x1 - 10.0 / 400.0).abs() < 0.01);
        assert!((first.band_lo - 32.0 / 128.0).abs() < 0.01);
    }

    #[test]
    fn detections_follow_the_view() {
        // Zoomed onto the quiet half, there is nothing to find — the detector
        // only ever describes what is on screen.
        let bins = 64;
        let rows: Vec<Vec<f32>> = (0..200)
            .map(|f| {
                (0..bins)
                    .map(|b| if f < 40 && (10..20).contains(&b) { -20.0 } else { -90.0 })
                    .collect()
            })
            .collect();

        let mut w = WaterfallState::new();
        w.load_frames(Spectrogram::from_rows(rows), TEST_HOP);
        assert_eq!(w.detections(200, &DetectSettings::default()).channels.len(), 1);

        w.view_x_start = 0.5;
        w.view_x_end = 1.0;
        assert!(w.detections(200, &DetectSettings::default()).channels.is_empty());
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
    fn the_power_trace_follows_the_bursts() {
        let bins = 64;
        let mut w = WaterfallState::new();
        w.load_frames(test_frames(2000, bins), TEST_HOP);

        // Twenty frames across: the fixture's tone is in every other one, so
        // band power has to alternate rather than sit at some average.
        w.view_x_start = 0.5;
        w.view_x_end = 0.5 + 20.0 / 2000.0;
        let (view_start, view_end) = (w.view_x_start, w.view_x_end);
        let trace = w.power_trace(400);
        assert!(!trace.is_empty());

        let (lo, hi) = trace
            .db
            .iter()
            .fold((f32::MAX, f32::MIN), |(lo, hi), &v| (lo.min(v), hi.max(v)));
        assert!(hi - lo > 10.0, "burst and gap only {} dB apart", hi - lo);

        // The points must span the view, or the strip would not line up with
        // the image above it.
        assert!(trace.span.0 <= view_start && trace.span.1 >= view_end);

        // Band power is a sum over bins, so it sits above the strongest single
        // bin rather than being an average of the band.
        assert!(hi > -1.0, "band power {hi} dB is below the tone in it");
    }
}

