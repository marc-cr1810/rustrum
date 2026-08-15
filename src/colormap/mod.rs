mod viridis;

use std::sync::OnceLock;

/// Trait for mapping a normalized scalar value to an RGBA color.
pub trait Colormap: Send + Sync {
    /// Human-readable name for the UI selector.
    fn name(&self) -> &str;

    /// 256-entry RGBA lookup table for this colormap.
    ///
    /// The waterfall renderer indexes this directly (one lookup per output
    /// pixel), so implementations must return a cached table rather than
    /// building one per call.
    fn lut(&self) -> &'static [[u8; 4]; 256];
}

/// All available colormaps. The entry at [`DEFAULT_COLORMAP_IDX`] is the default.
pub fn all_colormaps() -> Vec<Box<dyn Colormap>> {
    vec![
        Box::new(viridis::Viridis),
        Box::new(NavyTeal),
        Box::new(Inferno),
        Box::new(Turbo),
        Box::new(Grayscale),
    ]
}

/// Index of the default colormap within [`all_colormaps`]. The toolbar's initial
/// selection reads from here so the dropdown can't drift out of sync with what
/// the app actually renders with.
pub const DEFAULT_COLORMAP_IDX: usize = 0;

/// Get the default colormap.
pub fn default_colormap() -> Box<dyn Colormap> {
    all_colormaps().swap_remove(DEFAULT_COLORMAP_IDX)
}

/// Build a 256-entry LUT by linearly interpolating between color anchors.
///
/// Anchors must be sorted by position and span [0.0, 1.0].
fn lut_from_anchors(anchors: &[(f32, [u8; 3])]) -> [[u8; 4]; 256] {
    let mut lut = [[0u8, 0, 0, 255]; 256];
    for (i, entry) in lut.iter_mut().enumerate() {
        let t = i as f32 / 255.0;

        // Find the anchor pair bracketing t.
        let hi = anchors.iter().position(|(p, _)| *p >= t).unwrap_or(anchors.len() - 1);
        let lo = hi.saturating_sub(1);

        let (p0, c0) = anchors[lo];
        let (p1, c1) = anchors[hi];
        let f = if (p1 - p0).abs() < 1e-6 { 0.0 } else { (t - p0) / (p1 - p0) };

        for ch in 0..3 {
            entry[ch] = (c0[ch] as f32 + (c1[ch] as f32 - c0[ch] as f32) * f).round() as u8;
        }
    }
    lut
}

/// Build a 256-entry LUT by evaluating a closure at each step.
fn lut_from_fn(f: impl Fn(f32) -> [u8; 3]) -> [[u8; 4]; 256] {
    let mut lut = [[0u8, 0, 0, 255]; 256];
    for (i, entry) in lut.iter_mut().enumerate() {
        let c = f(i as f32 / 255.0);
        entry[0] = c[0];
        entry[1] = c[1];
        entry[2] = c[2];
    }
    lut
}

// ── Navy Teal ────────────────────────────────────────────────────────

/// Navy-teal colormap: dark navy → blue → teal → cyan → near-white.
/// The classic inspectrum / SDR waterfall look.
pub struct NavyTeal;

/// Anchors chosen for a monotonic luminance ramp: the top of the range stays
/// unsaturated so strong signals still show internal structure instead of
/// clipping to a flat block of cyan.
const NAVY_TEAL_ANCHORS: &[(f32, [u8; 3])] = &[
    (0.00, [5, 7, 15]),
    (0.15, [10, 22, 55]),
    (0.35, [11, 68, 110]),
    (0.55, [14, 122, 140]),
    (0.75, [35, 190, 168]),
    (0.90, [140, 232, 205]),
    (1.00, [236, 253, 244]),
];

impl Colormap for NavyTeal {
    fn name(&self) -> &str {
        "Navy Teal"
    }

    fn lut(&self) -> &'static [[u8; 4]; 256] {
        static LUT: OnceLock<[[u8; 4]; 256]> = OnceLock::new();
        LUT.get_or_init(|| lut_from_anchors(NAVY_TEAL_ANCHORS))
    }
}

// ── Inferno ──────────────────────────────────────────────────────────

/// Inferno colormap: near-black → purple → red → orange → pale yellow.
pub struct Inferno;

/// Sampled from matplotlib's `inferno` at regular intervals.
const INFERNO_ANCHORS: &[(f32, [u8; 3])] = &[
    (0.00, [0, 0, 4]),
    (0.10, [22, 11, 57]),
    (0.20, [66, 10, 104]),
    (0.30, [106, 23, 110]),
    (0.40, [147, 38, 103]),
    (0.50, [188, 55, 84]),
    (0.60, [221, 81, 58]),
    (0.70, [243, 120, 25]),
    (0.80, [252, 165, 10]),
    (0.90, [246, 215, 70]),
    (1.00, [252, 255, 164]),
];

impl Colormap for Inferno {
    fn name(&self) -> &str {
        "Inferno"
    }

    fn lut(&self) -> &'static [[u8; 4]; 256] {
        static LUT: OnceLock<[[u8; 4]; 256]> = OnceLock::new();
        LUT.get_or_init(|| lut_from_anchors(INFERNO_ANCHORS))
    }
}

// ── Turbo ────────────────────────────────────────────────────────────

/// Turbo colormap: improved rainbow (dark blue → cyan → yellow → red → dark red).
pub struct Turbo;

impl Colormap for Turbo {
    fn name(&self) -> &str {
        "Turbo"
    }

    fn lut(&self) -> &'static [[u8; 4]; 256] {
        static LUT: OnceLock<[[u8; 4]; 256]> = OnceLock::new();
        LUT.get_or_init(|| {
            lut_from_fn(|t| {
                // Google's Turbo polynomial approximation.
                let r = (0.13572138 + t * (4.61539260 + t * (-42.66032258 + t * (132.13108234
                    + t * (-152.94239396 + t * 59.28637943))))).clamp(0.0, 1.0);
                let g = (0.09140261 + t * (2.19418839 + t * (4.84296658 + t * (-14.18503333
                    + t * 7.56348072)))).clamp(0.0, 1.0);
                let b = (0.10667330 + t * (12.64194608 + t * (-60.58204836 + t * (110.36276771
                    + t * (-89.90310912 + t * 27.34824973))))).clamp(0.0, 1.0);
                [
                    (r * 255.0).round() as u8,
                    (g * 255.0).round() as u8,
                    (b * 255.0).round() as u8,
                ]
            })
        })
    }
}

// ── Grayscale ────────────────────────────────────────────────────────

/// Simple linear grayscale: black → white.
pub struct Grayscale;

impl Colormap for Grayscale {
    fn name(&self) -> &str {
        "Grayscale"
    }

    fn lut(&self) -> &'static [[u8; 4]; 256] {
        static LUT: OnceLock<[[u8; 4]; 256]> = OnceLock::new();
        LUT.get_or_init(|| lut_from_fn(|t| [(t * 255.0).round() as u8; 3]))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Turbo is a rainbow map: its lightness peaks in the middle by design, so
    /// the sequential-map invariants below don't apply to it.
    fn sequential_maps() -> Vec<Box<dyn Colormap>> {
        all_colormaps().into_iter().filter(|c| c.name() != "Turbo").collect()
    }

    #[test]
    fn luts_are_monotonic_in_luminance() {
        // A colormap that dips in brightness makes strong signals read as weak
        // ones, so every sequential map must ramp monotonically.
        for cmap in sequential_maps() {
            let lut = cmap.lut();
            let luma = |c: &[u8; 4]| {
                0.2126 * c[0] as f32 + 0.7152 * c[1] as f32 + 0.0722 * c[2] as f32
            };
            for pair in lut.windows(2) {
                assert!(
                    luma(&pair[1]) >= luma(&pair[0]) - 1.5,
                    "{} is not monotonic in luminance",
                    cmap.name(),
                );
            }
        }
    }

    #[test]
    fn default_index_matches_default_colormap() {
        assert_eq!(
            all_colormaps()[DEFAULT_COLORMAP_IDX].name(),
            default_colormap().name(),
        );
    }

    #[test]
    fn endpoints_are_dark_and_bright() {
        for cmap in sequential_maps() {
            let lut = cmap.lut();
            let first: u32 = lut[0][..3].iter().map(|&c| c as u32).sum();
            let last: u32 = lut[255][..3].iter().map(|&c| c as u32).sum();
            assert!(first < 200, "{} does not start dark", cmap.name());
            assert!(last > 400, "{} does not end bright", cmap.name());
        }
    }
}
