use num_complex::Complex;

use super::fft::FftPlan;
use super::window::WindowFunction;

/// The parts of the analysis that every frame shares: the FFT plan, the window
/// and the level normalization.
///
/// Held apart from the per-frame working buffers so a parallel pass can plan
/// once and hand every worker a cheap [`SpectrumProcessor`] borrowing it.
/// Planning per worker instead is easy to do by accident and costs more than
/// the transforms: a work-stealing split can hand out nearly one job per frame.
pub struct SpectrumPlan {
    fft: FftPlan,
    window_coeffs: Vec<f32>,
    /// dB offset that normalizes the output to dBFS, cancelling both the FFT's
    /// unscaled sum and the window's coherent gain.
    norm_db: f32,
}

impl SpectrumPlan {
    pub fn new(fft_size: usize, window_fn: WindowFunction) -> Self {
        let window_coeffs = window_fn.generate(fft_size);
        let norm_db = normalization_db(&window_coeffs);
        Self {
            fft: FftPlan::new(fft_size),
            window_coeffs,
            norm_db,
        }
    }

    pub fn size(&self) -> usize {
        self.fft.size()
    }

    /// A processor over this plan: two buffers, no twiddle factors.
    pub fn processor(&self) -> SpectrumProcessor<'_> {
        SpectrumProcessor {
            plan: self,
            work_buffer: vec![Complex::new(0.0, 0.0); self.fft.size()],
            scratch: vec![Complex::new(0.0, 0.0); self.fft.scratch_len()],
        }
    }
}

/// Complete DSP pipeline: window → FFT → fftshift → magnitude → dB.
///
/// One per worker; the plan behind it is shared.
pub struct SpectrumProcessor<'a> {
    plan: &'a SpectrumPlan,
    /// Reusable buffer for windowed + FFT data.
    work_buffer: Vec<Complex<f32>>,
    /// Scratch the FFT needs, sized by the plan.
    scratch: Vec<Complex<f32>>,
}

/// dB offset such that a full-scale complex sinusoid peaks at 0 dBFS.
///
/// An unnormalized FFT bin for a tone of amplitude A is `A * sum(w)`, so
/// dividing by the window's coherent gain puts full scale at 0 dB regardless
/// of FFT size or window choice.
fn normalization_db(window_coeffs: &[f32]) -> f32 {
    let coherent_gain: f32 = window_coeffs.iter().sum();
    if coherent_gain > 0.0 {
        -20.0 * coherent_gain.log10()
    } else {
        0.0
    }
}

impl SpectrumProcessor<'_> {
    /// Process a frame of IQ samples into a dB magnitude spectrum.
    ///
    /// Input: `samples` must have exactly `fft_size` complex samples.
    /// Output: `fft_size` dBFS values, ordered from -fs/2 to +fs/2 (post-fftshift).
    /// A full-scale complex sinusoid reads 0 dBFS at its bin.
    #[cfg(test)]
    pub fn process(&mut self, samples: &[Complex<f32>]) -> Vec<f32> {
        let mut out = vec![0.0; self.plan.size()];
        self.process_into(samples, &mut out);
        out
    }

    /// As [`Self::process`], but writing into storage the caller owns.
    ///
    /// The whole-file pass runs this straight into one buffer holding every
    /// frame, so no part of an analysis allocates per frame.
    pub fn process_into(&mut self, samples: &[Complex<f32>], out: &mut [f32]) {
        let n = self.plan.size();
        assert_eq!(samples.len(), n);
        assert_eq!(out.len(), n);

        // 1. Apply window function (real window × complex sample)
        for ((dst, sample), w) in self
            .work_buffer
            .iter_mut()
            .zip(samples)
            .zip(&self.plan.window_coeffs)
        {
            *dst = Complex::new(sample.re * w, sample.im * w);
        }

        // 2. In-place complex-to-complex FFT
        self.plan.fft.process(&mut self.work_buffer, &mut self.scratch);

        // 3. fftshift: rotate so DC (0 Hz) is centered
        let mid = n / 2;
        self.work_buffer.rotate_left(mid);

        // 4. Magnitude in dBFS
        let norm_db = self.plan.norm_db;
        for (dst, c) in out.iter_mut().zip(&self.work_buffer) {
            let power = c.re * c.re + c.im * c.im;
            *dst = 10.0 * power.max(1e-25).log10() + norm_db;
        }
    }
}

/// A run of spectrum frames in a single buffer, laid out frame-major:
/// `data[frame * bins + bin]`.
///
/// One allocation for the whole analysis rather than one per frame. The
/// display reads it in this layout too, so the frames never have to be copied
/// or gathered on the way to the screen.
pub struct Spectrogram {
    pub data: Vec<f32>,
    pub bins: usize,
}

impl Spectrogram {
    /// Room for `frames` frames of `bins` bins, zeroed.
    pub fn new(frames: usize, bins: usize) -> Self {
        Self {
            data: vec![0.0; frames * bins],
            bins,
        }
    }

    pub fn frames(&self) -> usize {
        self.data.len().checked_div(self.bins).unwrap_or(0)
    }

    pub fn is_empty(&self) -> bool {
        self.frames() == 0
    }

    #[cfg(test)]
    pub fn row(&self, frame: usize) -> &[f32] {
        &self.data[frame * self.bins..(frame + 1) * self.bins]
    }

    /// Drop everything past `frames`, for an analysis that stopped early.
    pub fn truncate(&mut self, frames: usize) {
        self.data.truncate(frames * self.bins);
    }

    /// Build one from separate rows. Test fixtures are written that way; the
    /// analysis paths fill the buffer in place instead.
    #[cfg(test)]
    pub fn from_rows(rows: Vec<Vec<f32>>) -> Self {
        let bins = rows.first().map_or(0, Vec::len);
        let mut data = Vec::with_capacity(rows.len() * bins);
        for row in &rows {
            assert_eq!(row.len(), bins, "ragged test fixture");
            data.extend_from_slice(row);
        }
        Self { data, bins }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::PI;

    #[test]
    fn test_single_tone() {
        // Generate a complex exponential at bin 1 (positive frequency)
        let n = 1024;
        let samples: Vec<Complex<f32>> = (0..n)
            .map(|i| {
                let phase = 2.0 * PI * i as f32 / n as f32;
                Complex::new(phase.cos(), phase.sin())
            })
            .collect();

        let plan = SpectrumPlan::new(n, WindowFunction::Rectangular);
        let spectrum = plan.processor().process(&samples);

        assert_eq!(spectrum.len(), n);

        // After fftshift, bin n/2 is DC. Our tone is at bin +1 from DC,
        // so it should be at index n/2 + 1
        let peak_idx = spectrum
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap())
            .unwrap()
            .0;

        assert_eq!(peak_idx, n / 2 + 1);
    }

    #[test]
    fn test_full_scale_tone_reads_0_dbfs() {
        // A unit-amplitude complex exponential landing exactly on a bin should
        // read 0 dBFS for every window and FFT size.
        for &n in &[256_usize, 1024, 4096] {
            let samples: Vec<Complex<f32>> = (0..n)
                .map(|i| {
                    let phase = 2.0 * PI * 4.0 * i as f32 / n as f32;
                    Complex::new(phase.cos(), phase.sin())
                })
                .collect();

            for &win in WindowFunction::all() {
                let plan = SpectrumPlan::new(n, win);
                let spectrum = plan.processor().process(&samples);
                let peak = spectrum.iter().cloned().fold(f32::MIN, f32::max);
                assert!(
                    peak.abs() < 0.5,
                    "n={n} window={win}: peak {peak} dBFS is not ~0",
                );
            }
        }
    }
}
