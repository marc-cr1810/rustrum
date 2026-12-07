//! Frequency shift and decimation — the front end of the zoom-FFT path.
//!
//! Zooming into a narrow slice of the spectrum with a plain FFT only magnifies
//! the bins that were already computed. To get real resolution, the band of
//! interest is mixed down to DC and the sample rate reduced to match it: an
//! `fft_size`-point FFT on data decimated by `D` covers `fs / D` with the same
//! number of bins, so the bin width shrinks by `D`. The window then spans
//! `fft_size * D` original samples, which is exactly the time resolution that
//! must be given up to buy the frequency resolution.

use num_complex::Complex;

/// Taps in each halving stage's low-pass filter.
///
/// The filter is a Blackman-windowed sinc, whose transition band is about
/// `11/N` wide. At 63 taps and a cutoff of 0.25 cycles/sample, the passband
/// stays flat out to ~0.16 and the stopband starts by ~0.34, so anything that
/// could fold onto the kept band (see [`OVERSAMPLE`]) is suppressed by roughly
/// 74 dB — below the noise floor of any capture worth looking at.
const STAGE_TAPS: usize = 63;

/// How much wider the decimated rate is kept than the band being displayed.
///
/// The last halving stage's passband is only flat to ~0.16 of its input rate
/// (0.32 of its output rate), so a band occupying the full decimated bandwidth
/// would droop at its edges and pick up the transition region. Keeping the band
/// to 1/1.6 of the decimated rate leaves it inside the flat part, at the cost of
/// at most one factor of two in resolution.
const OVERSAMPLE: f64 = 1.6;

/// Fraction of the full sample rate a `decim` extraction can be trusted over.
///
/// The decimated band is `1 / decim` of the rate, but only the flat middle of
/// it — see [`OVERSAMPLE`] — is the signal as it was: the edges droop into the
/// filter's transition region and collect whatever folded in from outside.
/// The display uses this to decide where a layer actually applies, so a pan
/// never drifts into the skirt and quietly dims everything in it.
pub fn trusted_band_frac(decim: usize) -> f32 {
    if decim <= 1 {
        1.0
    } else {
        (1.0 / (decim as f64 * OVERSAMPLE)) as f32
    }
}

/// Largest power-of-two decimation whose passband comfortably holds a band
/// `span_frac` wide, expressed as a fraction of the full sample rate.
///
/// Returns 1 when no decimation helps, and never exceeds `max_decim`.
pub fn decim_for_span(span_frac: f64, max_decim: usize) -> usize {
    if span_frac <= 0.0 || !span_frac.is_finite() {
        return 1;
    }
    let ideal = 1.0 / (span_frac * OVERSAMPLE);
    let mut decim = 1;
    while decim * 2 <= max_decim && (decim * 2) as f64 <= ideal {
        decim *= 2;
    }
    decim
}

/// Mixes a band down to DC and decimates it by a power of two.
///
/// Stateless between calls in the sense that matters here: each frame is
/// extracted independently, and since only magnitude spectra are displayed, the
/// mixer's absolute phase is irrelevant. What does matter is timing, so
/// [`Self::history_samples`] reports how far *before* the wanted first sample
/// the input has to start for the filter's group delay to cancel exactly.
pub struct BandExtractor {
    /// Mixer frequency in cycles per input sample; the input is multiplied by
    /// `exp(-j2π f n)`, so a band centred at `+f` lands at DC.
    shift: f64,
    decim: usize,
    /// Halving low-pass, shared by every stage of the cascade.
    taps: Vec<f32>,
    /// Ping-pong buffers for the cascade.
    buf_a: Vec<Complex<f32>>,
    buf_b: Vec<Complex<f32>>,
}

impl BandExtractor {
    /// `shift` is in cycles per sample; `decim` is rounded down to a power of two.
    pub fn new(shift: f64, decim: usize) -> Self {
        // Rounded down for real: the cascade halves, so a factor of three
        // would otherwise keep the claimed band while running no stages at
        // all, and the display would stretch full-rate data across a
        // third of the spectrum.
        let decim = prev_power_of_two(decim.max(1));
        let taps = if decim > 1 {
            halfband_taps()
        } else {
            Vec::new()
        };
        Self {
            shift,
            decim,
            taps,
            buf_a: Vec::new(),
            buf_b: Vec::new(),
        }
    }

    /// Whether this extractor changes the data at all.
    pub fn is_identity(&self) -> bool {
        self.decim == 1 && self.shift == 0.0
    }

    /// Number of stages in the halving cascade.
    fn stages(&self) -> u32 {
        self.decim.trailing_zeros()
    }

    /// Input samples that must precede the first wanted sample.
    ///
    /// Each stage delays by `(STAGE_TAPS - 1) / 2` of its own input samples, so
    /// the cascade delays by `d * (decim - 1)` original samples. Starting the
    /// read that far back makes output sample 0 line up with the requested
    /// start sample, keeping every frame on the time axis where it belongs.
    pub fn history_samples(&self) -> usize {
        if self.decim == 1 {
            0
        } else {
            (STAGE_TAPS - 1) / 2 * (self.decim - 1)
        }
    }

    /// Total input samples needed to produce `out_len` decimated samples,
    /// including [`Self::history_samples`] at the front.
    pub fn input_len(&self, out_len: usize) -> usize {
        if out_len == 0 {
            return 0;
        }
        let mut need = out_len;
        for _ in 0..self.stages() {
            need = 2 * (need - 1) + STAGE_TAPS;
        }
        need
    }

    /// Mix and decimate, returning up to `out_len` samples.
    ///
    /// `input` must start [`Self::history_samples`] before the wanted first
    /// sample; supply zeros there when the file begins first. Fewer than
    /// `out_len` samples come back if the input is short.
    pub fn process(&mut self, input: &[Complex<f32>], out_len: usize) -> &[Complex<f32>] {
        let mut src = std::mem::take(&mut self.buf_a);
        src.clear();
        src.reserve(input.len());

        // ── Mix the band of interest down to DC ──────────────────────
        if self.shift == 0.0 {
            src.extend_from_slice(input);
        } else {
            // A rotating phasor rather than a sin/cos per sample; renormalized
            // often enough that its magnitude never drifts from unity.
            let step = Complex::new(
                (-std::f64::consts::TAU * self.shift).cos(),
                (-std::f64::consts::TAU * self.shift).sin(),
            );
            let mut phasor = Complex::new(1.0_f64, 0.0);
            for (i, s) in input.iter().enumerate() {
                if i % 1024 == 0 {
                    let norm = phasor.norm();
                    if norm > 0.0 {
                        phasor /= norm;
                    }
                }
                src.push(Complex::new(
                    (s.re as f64 * phasor.re - s.im as f64 * phasor.im) as f32,
                    (s.re as f64 * phasor.im + s.im as f64 * phasor.re) as f32,
                ));
                phasor *= step;
            }
        }

        // ── Halve the rate, once per stage ───────────────────────────
        let mut dst = std::mem::take(&mut self.buf_b);
        for _ in 0..self.stages() {
            decimate_by_two(&src, &self.taps, &mut dst);
            std::mem::swap(&mut src, &mut dst);
        }

        src.truncate(out_len);
        self.buf_b = dst;
        self.buf_a = src;
        &self.buf_a
    }
}

/// Largest power of two no greater than `n`, for `n >= 1`.
fn prev_power_of_two(n: usize) -> usize {
    1 << (usize::BITS - 1 - n.max(1).leading_zeros())
}

/// One halving stage: filter with `taps` and keep every second sample.
///
/// Output `k` is centred on input `2k + (taps - 1) / 2`, so the whole cascade
/// has an exactly integral group delay.
fn decimate_by_two(input: &[Complex<f32>], taps: &[f32], out: &mut Vec<Complex<f32>>) {
    out.clear();
    let n = taps.len();
    if input.len() < n {
        return;
    }
    out.reserve((input.len() - n) / 2 + 1);

    let mut pos = 0;
    while pos + n <= input.len() {
        let window = &input[pos..pos + n];
        let mut re = 0.0_f32;
        let mut im = 0.0_f32;
        for (t, s) in taps.iter().zip(window) {
            re += t * s.re;
            im += t * s.im;
        }
        out.push(Complex::new(re, im));
        pos += 2;
    }
}

/// Blackman-windowed sinc low-pass, cutoff at a quarter of the sample rate,
/// normalized to unity gain at DC so in-band levels survive the trip.
fn halfband_taps() -> Vec<f32> {
    let n = STAGE_TAPS;
    let center = (n - 1) as f64 / 2.0;
    let fc = 0.25_f64; // cycles/sample

    let mut taps: Vec<f32> = (0..n)
        .map(|i| {
            let x = i as f64 - center;
            let sinc = if x.abs() < 1e-12 {
                2.0 * fc
            } else {
                (std::f64::consts::TAU * fc * x).sin() / (std::f64::consts::PI * x)
            };
            // Symmetric Blackman: denominator n-1, so the taps mirror exactly.
            let t = std::f64::consts::TAU * i as f64 / (n - 1) as f64;
            let w = 0.42 - 0.5 * t.cos() + 0.08 * (2.0 * t).cos();
            (sinc * w) as f32
        })
        .collect();

    let sum: f32 = taps.iter().sum();
    if sum.abs() > 0.0 {
        for t in &mut taps {
            *t /= sum;
        }
    }
    taps
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::TAU;

    /// A unit-amplitude complex tone at `freq` cycles/sample.
    fn tone(len: usize, freq: f64) -> Vec<Complex<f32>> {
        (0..len)
            .map(|i| {
                let p = TAU * freq * i as f64;
                Complex::new(p.cos() as f32, p.sin() as f32)
            })
            .collect()
    }

    /// Mean magnitude of the middle of a run, away from filter transients.
    fn steady_amplitude(x: &[Complex<f32>]) -> f32 {
        let skip = x.len() / 4;
        let body = &x[skip..x.len() - skip.min(x.len() / 4)];
        body.iter().map(|c| c.norm()).sum::<f32>() / body.len() as f32
    }

    #[test]
    fn passband_tones_come_through_at_full_amplitude() {
        // Anything inside the band the planner would keep must survive with its
        // level intact, or measured dB values shift as soon as you zoom in.
        for &decim in &[2_usize, 4, 16, 64] {
            let edge = 0.5 / (decim as f64 * OVERSAMPLE); // the widest band kept
            for &frac in &[0.0, 0.5, 1.0] {
                let freq = edge * frac;
                let mut ext = BandExtractor::new(0.0, decim);
                let out_len = 512;
                let input = tone(ext.input_len(out_len), freq);
                let amp = steady_amplitude(ext.process(&input, out_len));
                let db = 20.0 * amp.log10();
                assert!(
                    db.abs() < 0.3,
                    "decim {decim}, tone at {freq} cycles/sample: {db:.2} dB error",
                );
            }
        }
    }

    #[test]
    fn out_of_band_tones_are_rejected() {
        // A strong signal just outside the view must not fold back into it as a
        // ghost. Everything that can alias onto the kept band sits in the
        // stopband of at least one stage.
        for &decim in &[2_usize, 4, 16] {
            let keep = 0.5 / (decim as f64 * OVERSAMPLE);
            // Images of the kept band repeat every 1/decim; each one folds back
            // onto it. Only those below Nyquist are distinct input frequencies.
            for k in 1.. {
                let freq = k as f64 / decim as f64 - keep * 0.5;
                if freq >= 0.5 {
                    break;
                }
                let mut ext = BandExtractor::new(0.0, decim);
                let out_len = 512;
                let input = tone(ext.input_len(out_len), freq);
                let amp = steady_amplitude(ext.process(&input, out_len));
                let db = 20.0 * amp.max(1e-12).log10();
                assert!(
                    db < -60.0,
                    "decim {decim}: tone at {freq} leaks through at {db:.1} dB",
                );
            }
        }
    }

    #[test]
    fn the_shift_lands_the_band_at_dc() {
        // Mixing by the band centre must leave a tone there sitting still.
        let freq = 0.3_f64;
        let decim = 8;
        let mut ext = BandExtractor::new(freq, decim);
        let out_len = 256;
        let input = tone(ext.input_len(out_len), freq);
        let out = ext.process(&input, out_len);

        assert!((steady_amplitude(out) - 1.0).abs() < 0.05);

        // Residual frequency shows up as a steady phase step between samples.
        let mid = &out[out.len() / 4..out.len() * 3 / 4];
        let drift: f32 = mid
            .windows(2)
            .map(|w| (w[1] * w[0].conj()).arg())
            .sum::<f32>()
            / (mid.len() - 1) as f32;
        assert!(drift.abs() < 1e-3, "band did not land at DC: {drift} rad/sample");
    }

    #[test]
    fn history_cancels_the_group_delay() {
        // An impulse at the requested start sample must come out at output 0,
        // otherwise every zoomed-in frame slides along the time axis.
        let decim = 8;
        let mut ext = BandExtractor::new(0.0, decim);
        let out_len = 64;
        let mut input = vec![Complex::new(0.0_f32, 0.0); ext.input_len(out_len)];
        input[ext.history_samples()] = Complex::new(1.0, 0.0);

        let out = ext.process(&input, out_len);
        let peak = out
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.norm().total_cmp(&b.norm()))
            .unwrap()
            .0;
        assert_eq!(peak, 0, "impulse response peaks {peak} samples late");
    }

    #[test]
    fn an_awkward_decimation_is_rounded_down_rather_than_ignored() {
        // The cascade only halves. A factor of three used to be kept as-is,
        // which ran no stages: the caller got full-rate samples back while
        // believing they covered a third of the band.
        for (asked, expect) in [(1_usize, 1_u32), (2, 2), (3, 2), (7, 4), (9, 8), (64, 64)] {
            let mut ext = BandExtractor::new(0.0, asked);
            assert_eq!(
                1_u32 << ext.stages(),
                expect,
                "decim {asked} ran {} halving stages",
                ext.stages(),
            );
            let out_len = 64;
            let input = tone(ext.input_len(out_len), 0.0);
            assert_eq!(ext.process(&input, out_len).len(), out_len);
        }
    }

    #[test]
    fn the_trusted_band_is_the_flat_part_of_the_passband() {
        // A tone at the edge of the trusted band must come through intact; one
        // just outside it is in the skirt, which is why the display must not
        // treat that part of a layer as showing what is there.
        assert_eq!(trusted_band_frac(1), 1.0);
        for &decim in &[2_usize, 8, 32] {
            let trusted = trusted_band_frac(decim) as f64;
            assert!(trusted < 1.0 / decim as f64, "trusted band is the whole decimated rate");

            let mut ext = BandExtractor::new(0.0, decim);
            let out_len = 512;
            let input = tone(ext.input_len(out_len), trusted * 0.5);
            let db = 20.0 * steady_amplitude(ext.process(&input, out_len)).log10();
            assert!(db.abs() < 0.3, "decim {decim}: trusted edge is {db:.2} dB down");
        }
    }

    #[test]
    fn decimation_is_chosen_to_keep_the_band_inside_the_passband() {
        assert_eq!(decim_for_span(1.0, 1024), 1);
        assert_eq!(decim_for_span(0.5, 1024), 1);
        // A band an eighth of the rate wide: 4x, not 8x, because of the margin.
        assert_eq!(decim_for_span(0.125, 1024), 4);
        assert_eq!(decim_for_span(0.001, 64), 64, "must respect the cap");

        for span in [0.4_f64, 0.2, 0.05, 0.01, 0.002] {
            let decim = decim_for_span(span, 4096);
            assert!(
                span * decim as f64 * OVERSAMPLE <= 1.0 + 1e-9,
                "span {span} at decim {decim} overflows the flat passband",
            );
        }
    }
}
