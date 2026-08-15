use num_complex::Complex;

/// Supported IQ sample formats.
///
/// All formats store interleaved I/Q pairs: [I₀, Q₀, I₁, Q₁, ...].
/// Integer formats are normalized to [-1.0, +1.0] on decode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SampleFormat {
    /// Signed complex 8-bit integers (i8 + i8). 2 bytes/sample.
    Sc8,
    /// Signed complex 16-bit integers (i16 + i16). 4 bytes/sample.
    Sc16,
    /// Signed complex 32-bit integers (i32 + i32). 8 bytes/sample.
    Sc32,
    /// Float complex 32-bit (f32 + f32). 8 bytes/sample.
    Fc32,
    /// Float complex 64-bit (f64 + f64). 16 bytes/sample.
    Fc64,
}

impl SampleFormat {
    /// Bytes consumed per complex sample (I + Q pair).
    pub fn bytes_per_sample(self) -> usize {
        match self {
            SampleFormat::Sc8 => 2,
            SampleFormat::Sc16 => 4,
            SampleFormat::Sc32 => 8,
            SampleFormat::Fc32 => 8,
            SampleFormat::Fc64 => 16,
        }
    }

    /// Human-readable label for UI display.
    pub fn label(self) -> &'static str {
        match self {
            SampleFormat::Sc8 => "sc8",
            SampleFormat::Sc16 => "sc16",
            SampleFormat::Sc32 => "sc32",
            SampleFormat::Fc32 => "fc32",
            SampleFormat::Fc64 => "fc64",
        }
    }

    /// All supported formats, for UI enumeration.
    pub fn all() -> &'static [SampleFormat] {
        &[
            SampleFormat::Sc8,
            SampleFormat::Sc16,
            SampleFormat::Sc32,
            SampleFormat::Fc32,
            SampleFormat::Fc64,
        ]
    }

    /// Try to infer the sample format from a file path (extension or filename tokens).
    pub fn from_path(path: &std::path::Path) -> Option<SampleFormat> {
        let path_str = path.to_string_lossy().to_lowercase();

        // 1. Check file extension
        if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
            let ext_lower = ext.to_lowercase();
            match ext_lower.as_str() {
                "sc8" | "c8" | "ci8" | "cs8" | "cu8" | "u8" => return Some(SampleFormat::Sc8),
                "sc16" | "c16" | "ci16" | "cs16" => return Some(SampleFormat::Sc16),
                "sc32" | "c32" | "ci32" | "cs32" => return Some(SampleFormat::Sc32),
                "fc32" | "cf32" | "f32" | "float" | "complex" => return Some(SampleFormat::Fc32),
                "fc64" | "cf64" | "f64" | "double" => return Some(SampleFormat::Fc64),
                _ => {}
            }
        }

        // 2. Check filename / path string for format tokens
        if path_str.contains("sc16") || path_str.contains("cs16") || path_str.contains("_c16") {
            return Some(SampleFormat::Sc16);
        }
        if path_str.contains("sc8") || path_str.contains("cs8") || path_str.contains("_c8") {
            return Some(SampleFormat::Sc8);
        }
        if path_str.contains("sc32") || path_str.contains("cs32") || path_str.contains("_c32") {
            return Some(SampleFormat::Sc32);
        }
        if path_str.contains("fc32") || path_str.contains("cf32") || path_str.contains("_f32") {
            return Some(SampleFormat::Fc32);
        }
        if path_str.contains("fc64") || path_str.contains("cf64") || path_str.contains("_f64") {
            return Some(SampleFormat::Fc64);
        }

        None
    }

    /// Decode a byte slice into complex f32 samples.
    ///
    /// The input length must be a multiple of `bytes_per_sample()`.
    /// Integer formats are normalized to [-1.0, +1.0].
    pub fn decode(self, bytes: &[u8]) -> Vec<Complex<f32>> {
        let bps = self.bytes_per_sample();
        assert!(
            bytes.len() % bps == 0,
            "byte slice length {} is not a multiple of {} (format {:?})",
            bytes.len(),
            bps,
            self,
        );
        let num_samples = bytes.len() / bps;
        let mut out = Vec::with_capacity(num_samples);

        match self {
            SampleFormat::Sc8 => {
                for chunk in bytes.chunks_exact(2) {
                    let i = chunk[0] as i8 as f32 / 128.0;
                    let q = chunk[1] as i8 as f32 / 128.0;
                    out.push(Complex::new(i, q));
                }
            }
            SampleFormat::Sc16 => {
                for chunk in bytes.chunks_exact(4) {
                    let i = i16::from_le_bytes([chunk[0], chunk[1]]) as f32 / 32768.0;
                    let q = i16::from_le_bytes([chunk[2], chunk[3]]) as f32 / 32768.0;
                    out.push(Complex::new(i, q));
                }
            }
            SampleFormat::Sc32 => {
                for chunk in bytes.chunks_exact(8) {
                    let i = i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) as f32
                        / 2_147_483_648.0;
                    let q = i32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]) as f32
                        / 2_147_483_648.0;
                    out.push(Complex::new(i, q));
                }
            }
            SampleFormat::Fc32 => {
                for chunk in bytes.chunks_exact(8) {
                    let i = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                    let q = f32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
                    out.push(Complex::new(i, q));
                }
            }
            SampleFormat::Fc64 => {
                for chunk in bytes.chunks_exact(16) {
                    let i = f64::from_le_bytes([
                        chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6],
                        chunk[7],
                    ]) as f32;
                    let q = f64::from_le_bytes([
                        chunk[8], chunk[9], chunk[10], chunk[11], chunk[12], chunk[13], chunk[14],
                        chunk[15],
                    ]) as f32;
                    out.push(Complex::new(i, q));
                }
            }
        }

        out
    }
}

impl std::fmt::Display for SampleFormat {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.label())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sc16_decode() {
        // I=16384 (0.5), Q=-16384 (-0.5)
        let bytes: Vec<u8> = vec![
            0x00, 0x40, // i16 LE = 16384
            0x00, 0xC0, // i16 LE = -16384
        ];
        let samples = SampleFormat::Sc16.decode(&bytes);
        assert_eq!(samples.len(), 1);
        assert!((samples[0].re - 0.5).abs() < 1e-4);
        assert!((samples[0].im - (-0.5)).abs() < 1e-4);
    }

    #[test]
    fn test_fc32_decode() {
        let i: f32 = 0.25;
        let q: f32 = -0.75;
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&i.to_le_bytes());
        bytes.extend_from_slice(&q.to_le_bytes());
        let samples = SampleFormat::Fc32.decode(&bytes);
        assert_eq!(samples.len(), 1);
        assert!((samples[0].re - 0.25).abs() < 1e-7);
        assert!((samples[0].im - (-0.75)).abs() < 1e-7);
    }

    #[test]
    fn test_bytes_per_sample() {
        assert_eq!(SampleFormat::Sc8.bytes_per_sample(), 2);
        assert_eq!(SampleFormat::Sc16.bytes_per_sample(), 4);
        assert_eq!(SampleFormat::Sc32.bytes_per_sample(), 8);
        assert_eq!(SampleFormat::Fc32.bytes_per_sample(), 8);
        assert_eq!(SampleFormat::Fc64.bytes_per_sample(), 16);
    }

    #[test]
    fn test_from_path() {
        use std::path::Path;
        assert_eq!(SampleFormat::from_path(Path::new("signal.sc16")), Some(SampleFormat::Sc16));
        assert_eq!(SampleFormat::from_path(Path::new("capture.cs8")), Some(SampleFormat::Sc8));
        assert_eq!(SampleFormat::from_path(Path::new("test_fc32.bin")), Some(SampleFormat::Fc32));
        assert_eq!(SampleFormat::from_path(Path::new("unknown_file")), None);
    }
}
