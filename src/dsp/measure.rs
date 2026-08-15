//! Measurements over a selected region of the spectrogram.
//!
//! Everything here works on one spectrum: the time-average of the selection,
//! one dB value per bin. Keeping the maths separate from the display means it
//! can be checked against signals whose answers are known.

/// What a region of the spectrogram measures.
#[derive(Debug, Clone, Copy)]
pub struct BandMeasurement {
    /// Strongest bin in the selection, and where it sits.
    pub peak_db: f32,
    pub peak_hz: f64,
    /// Noise floor estimate: the 25th percentile of the selected bins, which
    /// survives a signal occupying most — but not all — of the selection.
    /// Like every level here it is per bin, so it moves with the FFT size.
    pub noise_db: f32,
    /// Peak above the noise floor estimate.
    pub snr_db: f32,
    /// Span holding 99% of the power once the noise floor is subtracted, and
    /// its midpoint — the standard occupied-bandwidth measure.
    pub obw_hz: f64,
    pub obw_center_hz: f64,
    /// Contiguous span around the peak that stays within 3 dB of it.
    pub bw3_hz: f64,
    /// Every selected bin's power added together.
    pub total_db: f32,
}

/// Measure a time-averaged spectrum.
///
/// `trace_db` runs from `first_bin_hz` upwards in steps of `bin_hz`, each value
/// the power in that bin in dBFS. Returns `None` for an empty trace.
pub fn measure_band(trace_db: &[f32], first_bin_hz: f64, bin_hz: f64) -> Option<BandMeasurement> {
    if trace_db.is_empty() || !bin_hz.is_finite() || bin_hz <= 0.0 {
        return None;
    }

    let center_of = |bin: usize| first_bin_hz + (bin as f64 + 0.5) * bin_hz;
    let power: Vec<f64> = trace_db.iter().map(|db| db_to_power(*db)).collect();

    // ── Peak ────────────────────────────────────────────────────────
    let peak_bin = (0..trace_db.len())
        .max_by(|&a, &b| trace_db[a].total_cmp(&trace_db[b]))
        .unwrap_or(0);
    let peak_db = trace_db[peak_bin];

    // ── Noise floor ─────────────────────────────────────────────────
    // A percentile rather than a mean: the mean of a selection containing a
    // strong carrier is not a noise floor, it is the carrier.
    let mut sorted: Vec<f32> = trace_db.iter().copied().filter(|v| v.is_finite()).collect();
    sorted.sort_unstable_by(f32::total_cmp);
    let noise_db = if sorted.is_empty() {
        f32::NEG_INFINITY
    } else {
        sorted[(sorted.len() - 1) / 4]
    };
    let noise_power = db_to_power(noise_db);

    // ── Occupied bandwidth ──────────────────────────────────────────
    // Subtracting the noise floor first keeps a wide, mostly empty selection
    // from reporting its own width: without it the tails of the cumulative sum
    // are noise, and the 0.5% marks land near the edges of whatever was
    // selected rather than on the signal.
    let signal: Vec<f64> = power.iter().map(|p| (p - noise_power).max(0.0)).collect();
    let total_signal: f64 = signal.iter().sum();

    let (obw_lo, obw_hi) = if total_signal > 0.0 {
        let mut acc = 0.0;
        let mut lo = 0;
        let mut hi = signal.len() - 1;
        for (i, p) in signal.iter().enumerate() {
            acc += p;
            if acc >= total_signal * 0.005 {
                lo = i;
                break;
            }
        }
        acc = 0.0;
        for (i, p) in signal.iter().enumerate().rev() {
            acc += p;
            if acc >= total_signal * 0.005 {
                hi = i;
                break;
            }
        }
        (lo, hi.max(lo))
    } else {
        (peak_bin, peak_bin)
    };

    // ── 3 dB bandwidth about the peak ───────────────────────────────
    let threshold = peak_db - 3.0;
    let mut lo3 = peak_bin;
    while lo3 > 0 && trace_db[lo3 - 1] >= threshold {
        lo3 -= 1;
    }
    let mut hi3 = peak_bin;
    while hi3 + 1 < trace_db.len() && trace_db[hi3 + 1] >= threshold {
        hi3 += 1;
    }

    let total_power: f64 = power.iter().sum();

    Some(BandMeasurement {
        peak_db,
        peak_hz: center_of(peak_bin),
        noise_db,
        snr_db: peak_db - noise_db,
        obw_hz: (obw_hi - obw_lo + 1) as f64 * bin_hz,
        obw_center_hz: (center_of(obw_lo) + center_of(obw_hi)) * 0.5,
        bw3_hz: (hi3 - lo3 + 1) as f64 * bin_hz,
        total_db: 10.0 * total_power.max(1e-30).log10() as f32,
    })
}

fn db_to_power(db: f32) -> f64 {
    if db.is_finite() {
        10.0_f64.powf(db as f64 / 10.0)
    } else {
        0.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `width` bins at `signal_db` centred in a `len`-bin trace of noise.
    fn plateau(len: usize, width: usize, signal_db: f32, noise_db: f32) -> Vec<f32> {
        let lo = (len - width) / 2;
        (0..len)
            .map(|i| if i >= lo && i < lo + width { signal_db } else { noise_db })
            .collect()
    }

    #[test]
    fn a_flat_carrier_reports_its_own_width() {
        // 100 bins of signal at -30 dB in 1000 bins of -80 dB noise, 1 kHz bins.
        let trace = plateau(1000, 100, -30.0, -80.0);
        let m = measure_band(&trace, 0.0, 1000.0).unwrap();

        assert!((m.peak_db - -30.0).abs() < 1e-3);
        assert!((m.noise_db - -80.0).abs() < 1e-3);
        assert!((m.snr_db - 50.0).abs() < 1e-3);

        // 99% of the power sits in the plateau, give or take an edge bin.
        assert!(
            (m.obw_hz - 100_000.0).abs() <= 2_000.0,
            "occupied bandwidth {} Hz, expected ~100 kHz",
            m.obw_hz,
        );
        assert!((m.obw_center_hz - 500_000.0).abs() < 2_000.0);
        assert!((m.bw3_hz - 100_000.0).abs() < 1e-6);
    }

    #[test]
    fn noise_does_not_stretch_the_occupied_bandwidth() {
        // The same carrier selected with a lot of empty spectrum around it must
        // measure the same. Without subtracting the noise floor, the tails
        // would drag the 0.5% marks out towards the edges of the selection.
        let narrow = measure_band(&plateau(400, 40, -20.0, -75.0), 0.0, 500.0).unwrap();
        let wide = measure_band(&plateau(4000, 40, -20.0, -75.0), 0.0, 500.0).unwrap();

        assert!(
            (narrow.obw_hz - wide.obw_hz).abs() < 2_000.0,
            "{} Hz in a narrow selection vs {} Hz in a wide one",
            narrow.obw_hz,
            wide.obw_hz,
        );
    }

    #[test]
    fn a_single_bin_tone_measures_one_bin_wide() {
        let mut trace = vec![-90.0_f32; 512];
        trace[200] = 0.0;
        let m = measure_band(&trace, 1_000_000.0, 100.0).unwrap();

        assert!((m.peak_hz - (1_000_000.0 + 200.5 * 100.0)).abs() < 1e-6);
        assert!((m.bw3_hz - 100.0).abs() < 1e-6);
        assert!((m.obw_hz - 100.0).abs() < 1e-6);
        assert!((m.snr_db - 90.0).abs() < 1e-3);
    }

    #[test]
    fn total_power_adds_the_bins_up() {
        // Ten equal bins hold ten times the power of one: 10 dB more.
        let mut trace = vec![f32::NEG_INFINITY; 64];
        for v in trace.iter_mut().take(10) {
            *v = -40.0;
        }
        let m = measure_band(&trace, 0.0, 1.0).unwrap();
        assert!(
            (m.total_db - -30.0).abs() < 1e-3,
            "ten bins at -40 dB total {} dB",
            m.total_db,
        );
    }

    #[test]
    fn an_empty_trace_measures_nothing() {
        assert!(measure_band(&[], 0.0, 1.0).is_none());
        assert!(measure_band(&[-10.0], 0.0, 0.0).is_none());
    }
}
