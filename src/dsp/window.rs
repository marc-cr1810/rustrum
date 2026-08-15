use std::f32::consts::PI;

/// Available window functions for FFT preprocessing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum WindowFunction {
    /// No windowing (rectangular). Maximum frequency resolution, worst leakage.
    Rectangular,
    /// Hann window. Good general-purpose choice.
    Hann,
    /// Hamming window. Better side-lobe suppression than Hann.
    Hamming,
    /// Blackman window. Excellent side-lobe suppression, wider main lobe.
    Blackman,
    /// Flat-top window. Best amplitude accuracy.
    FlatTop,
}

impl WindowFunction {
    /// Human-readable label for the UI.
    pub fn label(self) -> &'static str {
        match self {
            WindowFunction::Rectangular => "Rectangular",
            WindowFunction::Hann => "Hann",
            WindowFunction::Hamming => "Hamming",
            WindowFunction::Blackman => "Blackman",
            WindowFunction::FlatTop => "Flat-top",
        }
    }

    /// All available window functions.
    pub fn all() -> &'static [WindowFunction] {
        &[
            WindowFunction::Rectangular,
            WindowFunction::Hann,
            WindowFunction::Hamming,
            WindowFunction::Blackman,
            WindowFunction::FlatTop,
        ]
    }

    /// Generate the window coefficients for a given size.
    ///
    /// Returns a Vec of length `size` with values in [0.0, 1.0].
    pub fn generate(self, size: usize) -> Vec<f32> {
        match self {
            WindowFunction::Rectangular => vec![1.0; size],
            WindowFunction::Hann => hann(size),
            WindowFunction::Hamming => hamming(size),
            WindowFunction::Blackman => blackman(size),
            WindowFunction::FlatTop => flat_top(size),
        }
    }
}

impl std::fmt::Display for WindowFunction {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.label())
    }
}

fn hann(n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| {
            let x = 2.0 * PI * i as f32 / n as f32;
            0.5 * (1.0 - x.cos())
        })
        .collect()
}

fn hamming(n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| {
            let x = 2.0 * PI * i as f32 / n as f32;
            0.54 - 0.46 * x.cos()
        })
        .collect()
}

fn blackman(n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| {
            let x = 2.0 * PI * i as f32 / n as f32;
            0.42 - 0.5 * x.cos() + 0.08 * (2.0 * x).cos()
        })
        .collect()
}

fn flat_top(n: usize) -> Vec<f32> {
    // Coefficients from the standard flat-top window
    let a0 = 0.21557895;
    let a1 = 0.41663158;
    let a2 = 0.277263158;
    let a3 = 0.083578947;
    let a4 = 0.006947368;

    (0..n)
        .map(|i| {
            let x = 2.0 * PI * i as f32 / n as f32;
            a0 - a1 * x.cos() + a2 * (2.0 * x).cos() - a3 * (3.0 * x).cos()
                + a4 * (4.0 * x).cos()
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_hann_endpoints() {
        let w = WindowFunction::Hann.generate(1024);
        assert_eq!(w.len(), 1024);
        // Hann window is ~0 at endpoints
        assert!(w[0].abs() < 1e-6);
        // Peak at center
        assert!((w[512] - 1.0).abs() < 0.01);
    }

    #[test]
    fn test_rectangular() {
        let w = WindowFunction::Rectangular.generate(256);
        assert!(w.iter().all(|&v| (v - 1.0).abs() < 1e-7));
    }
}
