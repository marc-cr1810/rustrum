use num_complex::Complex;

use super::fft::FftProcessor;
use super::window::WindowFunction;

/// Complete DSP pipeline: window → FFT → fftshift → magnitude → dB.
pub struct SpectrumProcessor {
    fft: FftProcessor,
    window_coeffs: Vec<f32>,
    #[allow(dead_code)]
    window_fn: WindowFunction,
    /// Reusable buffer for windowed + FFT data.
    work_buffer: Vec<Complex<f32>>,
    /// dB offset that normalizes the output to dBFS, cancelling both the FFT's
    /// unscaled sum and the window's coherent gain.
    norm_db: f32,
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

impl SpectrumProcessor {
    /// Create a new spectrum processor with the given FFT size and window function.
    pub fn new(fft_size: usize, window_fn: WindowFunction) -> Self {
        let fft = FftProcessor::new(fft_size);
        let window_coeffs = window_fn.generate(fft_size);
        let work_buffer = vec![Complex::new(0.0, 0.0); fft_size];
        let norm_db = normalization_db(&window_coeffs);

        Self {
            fft,
            window_coeffs,
            window_fn,
            work_buffer,
            norm_db,
        }
    }

    /// Reconfigure the processor (e.g., when FFT size or window changes).
    #[allow(dead_code)]
    pub fn reconfigure(&mut self, fft_size: usize, window_fn: WindowFunction) {
        if fft_size != self.fft.size() {
            self.fft = FftProcessor::new(fft_size);
            self.work_buffer.resize(fft_size, Complex::new(0.0, 0.0));
        }
        if window_fn != self.window_fn || self.window_coeffs.len() != fft_size {
            self.window_coeffs = window_fn.generate(fft_size);
            self.window_fn = window_fn;
            self.norm_db = normalization_db(&self.window_coeffs);
        }
    }

    /// Process a frame of IQ samples into a dB magnitude spectrum.
    ///
    /// Input: `samples` must have exactly `fft_size` complex samples.
    /// Output: `fft_size` dBFS values, ordered from -fs/2 to +fs/2 (post-fftshift).
    /// A full-scale complex sinusoid reads 0 dBFS at its bin.
    pub fn process(&mut self, samples: &[Complex<f32>]) -> Vec<f32> {
        let n = self.fft.size();
        assert_eq!(samples.len(), n);

        // 1. Apply window function (real window × complex sample)
        for i in 0..n {
            self.work_buffer[i] = Complex::new(
                samples[i].re * self.window_coeffs[i],
                samples[i].im * self.window_coeffs[i],
            );
        }

        // 2. In-place complex-to-complex FFT
        self.fft.process(&mut self.work_buffer);

        // 3. fftshift: rotate so DC (0 Hz) is centered
        let mid = n / 2;
        self.work_buffer.rotate_left(mid);

        // 4. Magnitude in dBFS
        let norm_db = self.norm_db;
        self.work_buffer
            .iter()
            .map(|c| {
                let power = c.re * c.re + c.im * c.im;
                10.0 * power.max(1e-25).log10() + norm_db
            })
            .collect()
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

        let mut proc = SpectrumProcessor::new(n, WindowFunction::Rectangular);
        let spectrum = proc.process(&samples);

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
                let mut proc = SpectrumProcessor::new(n, win);
                let spectrum = proc.process(&samples);
                let peak = spectrum.iter().cloned().fold(f32::MIN, f32::max);
                assert!(
                    peak.abs() < 0.5,
                    "n={n} window={win}: peak {peak} dBFS is not ~0",
                );
            }
        }
    }
}
