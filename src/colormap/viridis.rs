use std::sync::OnceLock;

use super::{Colormap, lut_from_anchors};

/// Viridis colormap. Perceptually uniform, colorblind-friendly.
/// Dark purple → blue → teal → green → yellow.
pub struct Viridis;

/// matplotlib's `viridis` sampled every 5%. Interpolating these anchors stays
/// within ~2/255 of the reference table across the whole ramp.
const VIRIDIS_ANCHORS: &[(f32, [u8; 3])] = &[
    (0.00, [68, 1, 84]),
    (0.05, [72, 26, 108]),
    (0.10, [72, 40, 120]),
    (0.15, [69, 55, 129]),
    (0.20, [64, 68, 135]),
    (0.25, [59, 82, 139]),
    (0.30, [53, 95, 141]),
    (0.35, [49, 107, 142]),
    (0.40, [45, 119, 142]),
    (0.45, [41, 130, 142]),
    (0.50, [37, 141, 141]),
    (0.55, [34, 152, 138]),
    (0.60, [33, 163, 133]),
    (0.65, [39, 173, 125]),
    (0.70, [54, 183, 114]),
    (0.75, [77, 192, 100]),
    (0.80, [107, 200, 83]),
    (0.85, [142, 208, 64]),
    (0.90, [181, 214, 44]),
    (0.95, [217, 224, 34]),
    (1.00, [253, 231, 37]),
];

impl Colormap for Viridis {
    fn name(&self) -> &str {
        "Viridis"
    }

    fn lut(&self) -> &'static [[u8; 4]; 256] {
        static LUT: OnceLock<[[u8; 4]; 256]> = OnceLock::new();
        LUT.get_or_init(|| lut_from_anchors(VIRIDIS_ANCHORS))
    }
}
