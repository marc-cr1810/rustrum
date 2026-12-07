use std::sync::Arc;

use num_complex::Complex;
use rustfft::{Fft, FftPlanner};

/// FFT sizes the app offers and picks between automatically.
pub const FFT_SIZES: &[usize] = &[64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384];

/// Below this many window-widths across what's on screen, the spectrogram is
/// mostly smear: every column is one window wide, so a window spanning a
/// sizeable fraction of the view blurs the whole thing horizontally.
const MIN_WINDOWS_PER_VIEW: u64 = 16;

/// Fewest windows that may fit across a view at all. [`fitted_fft_size`] aims
/// well clear of this; [`longest_fft_size`] is allowed to come down to it when
/// the rows on screen have bins going spare, since a window shorter than the
/// display can show is frequency resolution thrown away for nothing.
const MIN_WINDOWS_HARD: u64 = 8;

/// Samples the shortest window still needs to describe a span rather than
/// smear it. A view narrower than this can only be magnified, so zooming is
/// held here.
pub fn min_analyzable_samples() -> u64 {
    FFT_SIZES[0] as u64 * MIN_WINDOWS_PER_VIEW
}

/// Largest offered FFT size whose window stays a modest slice of `samples`,
/// never exceeding `max`.
///
/// Used both for a whole capture on open and for the visible span when zoomed:
/// in both cases the window has to be short relative to what's displayed, or
/// the time axis smears. Only ever returns `max` or smaller, so the configured
/// size acts as a ceiling on frequency resolution.
pub fn fitted_fft_size(samples: u64, max: usize) -> usize {
    fitted_with(samples, max, MIN_WINDOWS_PER_VIEW)
}

/// As [`fitted_fft_size`], but spending the time axis as freely as it may:
/// the longest window that still fits across `samples` several times.
pub fn longest_fft_size(samples: u64, max: usize) -> usize {
    fitted_with(samples, max, MIN_WINDOWS_HARD)
}

fn fitted_with(samples: u64, max: usize, min_windows: u64) -> usize {
    let budget = (samples / min_windows.max(1)) as usize;
    FFT_SIZES
        .iter()
        .rev()
        .copied()
        .find(|&size| size <= budget && size <= max)
        .unwrap_or_else(|| FFT_SIZES[0].min(max))
}

/// A planned forward FFT, shared between threads.
///
/// Planning computes twiddle factors, which costs far more than transforming a
/// single frame. A parallel pass therefore plans once and lends the plan out:
/// each worker brings only its own scratch buffer, which is what
/// [`Self::scratch_len`] sizes.
pub struct FftPlan {
    fft: Arc<dyn Fft<f32>>,
    size: usize,
}

impl FftPlan {
    /// Plan a forward FFT of the given size.
    pub fn new(size: usize) -> Self {
        let mut planner = FftPlanner::new();
        let fft = planner.plan_fft_forward(size);
        Self { fft, size }
    }

    /// FFT size this plan was built for.
    pub fn size(&self) -> usize {
        self.size
    }

    /// Scratch elements [`Self::process`] needs.
    pub fn scratch_len(&self) -> usize {
        self.fft.get_inplace_scratch_len()
    }

    /// Perform an in-place forward FFT.
    ///
    /// `buffer` must hold exactly [`Self::size`] elements and `scratch` at
    /// least [`Self::scratch_len`]. Afterwards `buffer` holds the spectrum.
    pub fn process(&self, buffer: &mut [Complex<f32>], scratch: &mut [Complex<f32>]) {
        assert_eq!(
            buffer.len(),
            self.size,
            "FFT buffer size mismatch: expected {}, got {}",
            self.size,
            buffer.len()
        );
        self.fft.process_with_scratch(buffer, scratch);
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
    fn the_longest_window_still_leaves_several_across_the_view() {
        // Used when the rows on screen want more bins than the usual fit
        // offers: longer windows, but never one that fills the view.
        for samples in [2_048_u64, 10_000, 100_000] {
            let longest = longest_fft_size(samples, 16384);
            assert!(longest >= fitted_fft_size(samples, 16384));
            assert!(
                longest as u64 * MIN_WINDOWS_HARD <= samples || longest == FFT_SIZES[0],
                "{longest}-pt window leaves fewer than {MIN_WINDOWS_HARD} across {samples}",
            );
        }
        // The ceiling still rules.
        assert_eq!(longest_fft_size(10_000_000, 256), 256);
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
