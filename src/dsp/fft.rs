use std::sync::Arc;

use num_complex::Complex;
use rustfft::{Fft, FftPlanner};

/// FFT sizes the app offers and picks between automatically.
pub const FFT_SIZES: &[usize] = &[64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384];

/// Below this many window-widths across what's on screen, the spectrogram is
/// mostly smear: every column is one window wide, so a window spanning a
/// sizeable fraction of the view blurs the whole thing horizontally.
const MIN_WINDOWS_PER_VIEW: u64 = 16;

/// Largest offered FFT size whose window stays a modest slice of `samples`,
/// never exceeding `max`.
///
/// Used both for a whole capture on open and for the visible span when zoomed:
/// in both cases the window has to be short relative to what's displayed, or
/// the time axis smears. Only ever returns `max` or smaller, so the configured
/// size acts as a ceiling on frequency resolution.
pub fn fitted_fft_size(samples: u64, max: usize) -> usize {
    let budget = (samples / MIN_WINDOWS_PER_VIEW) as usize;
    FFT_SIZES
        .iter()
        .rev()
        .copied()
        .find(|&size| size <= budget && size <= max)
        .unwrap_or_else(|| FFT_SIZES[0].min(max))
}

/// Cached FFT plan wrapper.
///
/// Holds a forward FFT plan and reusable scratch buffer for a specific FFT size.
/// Create a new `FftProcessor` when the FFT size changes.
pub struct FftProcessor {
    fft: Arc<dyn Fft<f32>>,
    scratch: Vec<Complex<f32>>,
    size: usize,
}

impl FftProcessor {
    /// Create a new FFT processor for the given size.
    pub fn new(size: usize) -> Self {
        let mut planner = FftPlanner::new();
        let fft = planner.plan_fft_forward(size);
        let scratch_len = fft.get_inplace_scratch_len();

        Self {
            fft,
            scratch: vec![Complex::new(0.0, 0.0); scratch_len],
            size,
        }
    }

    /// FFT size this processor was created for.
    pub fn size(&self) -> usize {
        self.size
    }

    /// Perform an in-place forward FFT on the given buffer.
    ///
    /// The buffer must have exactly `self.size` elements.
    /// After this call, `buffer` contains the frequency-domain data.
    pub fn process(&mut self, buffer: &mut [Complex<f32>]) {
        assert_eq!(
            buffer.len(),
            self.size,
            "FFT buffer size mismatch: expected {}, got {}",
            self.size,
            buffer.len()
        );
        self.fft.process_with_scratch(buffer, &mut self.scratch);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn short_spans_get_a_smaller_fft() {
        // The 8777-sample capture that opened as 14 smeared columns at 2048.
        assert_eq!(fitted_fft_size(8_777, 2048), 512);
        assert_eq!(fitted_fft_size(2_000, 2048), 64);
        // Shorter than the smallest window: fall back to the smallest size.
        assert_eq!(fitted_fft_size(100, 2048), FFT_SIZES[0]);
    }

    #[test]
    fn long_spans_keep_the_configured_fft() {
        assert_eq!(fitted_fft_size(1_048_576, 2048), 2048);
        assert_eq!(fitted_fft_size(50_000_000, 512), 512, "must never raise it");
        assert_eq!(fitted_fft_size(1_048_576, 16384), 16384);
    }

    #[test]
    fn window_never_dominates_the_view() {
        for samples in [1_000_u64, 9_000, 100_000, 5_000_000] {
            let fitted = fitted_fft_size(samples, 16384);
            assert!(
                fitted as u64 * MIN_WINDOWS_PER_VIEW <= samples || fitted == FFT_SIZES[0],
                "{fitted}-pt window is too long for {samples} samples",
            );
        }
    }
}
