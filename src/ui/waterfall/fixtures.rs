//! Shared test fixtures for the waterfall's submodules.

use crate::dsp::spectrum::Spectrogram;

use super::WaterfallState;

/// Frames are this many samples apart in the tests.
pub(super) const TEST_HOP: usize = 512;

    /// frames[time][bin], with a constant floor and one bright bin.
pub(in crate::ui::waterfall) fn test_rows(num_frames: usize, bins: usize) -> Vec<Vec<f32>> {
    (0..num_frames)
        .map(|t| {
            (0..bins)
                .map(|b| if b == bins / 4 && t % 2 == 0 { 0.0 } else { -80.0 })
                .collect()
        })
        .collect()
}

    /// The same fixture as the analysis would hand over: one flat buffer.
pub(in crate::ui::waterfall) fn test_frames(num_frames: usize, bins: usize) -> Spectrogram {
    Spectrogram::from_rows(test_rows(num_frames, bins))
}

    /// The band a detail layer analyzed at `decim` around `center` spans.
pub(in crate::ui::waterfall) fn layer_band(w: &WaterfallState) -> (f32, f32) {
    let d = w.detail.as_ref().expect("no detail layer");
    (d.freq_lo, d.freq_hi)
}
