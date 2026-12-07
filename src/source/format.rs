use num_complex::Complex;

/// Supported IQ sample formats.
///
/// All formats store interleaved I/Q pairs: [I₀, Q₀, I₁, Q₁, ...].
/// Integer formats are normalized to [-1.0, +1.0] on decode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SampleFormat {
    /// Unsigned complex 8-bit integers (u8 + u8), offset binary about 127.5.
    /// 2 bytes/sample. What rtl_sdr and most cheap SDRs write.
    Cu8,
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

/// Extensions that name a sample format outright, and what they mean.
///
/// One table rather than a match arm, so the file dialog can offer exactly the
/// extensions the loader understands instead of a hand-maintained subset of
/// them — which is how `.sc16` and `.fc32` captures came to be hidden by the
/// very filter meant to show IQ files.
const FORMAT_EXTENSIONS: &[(&str, SampleFormat)] = &[
    ("cu8", SampleFormat::Cu8),
    ("u8", SampleFormat::Cu8),
    ("rtl", SampleFormat::Cu8),
    ("sc8", SampleFormat::Sc8),
    ("c8", SampleFormat::Sc8),
    ("ci8", SampleFormat::Sc8),
    ("cs8", SampleFormat::Sc8),
    ("sc16", SampleFormat::Sc16),
    ("c16", SampleFormat::Sc16),
    ("ci16", SampleFormat::Sc16),
    ("cs16", SampleFormat::Sc16),
    ("sc32", SampleFormat::Sc32),
    ("c32", SampleFormat::Sc32),
    ("ci32", SampleFormat::Sc32),
    ("cs32", SampleFormat::Sc32),
    ("fc32", SampleFormat::Fc32),
    ("cf32", SampleFormat::Fc32),
    ("f32", SampleFormat::Fc32),
    ("float", SampleFormat::Fc32),
    ("complex", SampleFormat::Fc32),
    ("fc64", SampleFormat::Fc64),
    ("cf64", SampleFormat::Fc64),
    ("f64", SampleFormat::Fc64),
    ("double", SampleFormat::Fc64),
];

/// Extensions that say "raw samples" without saying of what. The format then
/// comes from a SigMF sidecar, a token in the filename, or the toolbar.
const CONTAINER_EXTENSIONS: &[&str] = &["raw", "iq", "bin", "dat", "sigmf-data"];

/// Every extension worth offering in a file dialog, format-naming ones first.
pub fn iq_extensions() -> Vec<&'static str> {
    FORMAT_EXTENSIONS
        .iter()
        .map(|(ext, _)| *ext)
        .chain(CONTAINER_EXTENSIONS.iter().copied())
        .collect()
}

impl SampleFormat {
    /// Bytes consumed per complex sample (I + Q pair).
    pub fn bytes_per_sample(self) -> usize {
        match self {
            SampleFormat::Cu8 => 2,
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
            SampleFormat::Cu8 => "cu8",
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
            SampleFormat::Cu8,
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
            if let Some((_, format)) = FORMAT_EXTENSIONS
                .iter()
                .find(|(known, _)| *known == ext_lower)
            {
                return Some(*format);
            }
        }

        // 2. Check filename / path string for format tokens
        if path_str.contains("sc16") || path_str.contains("cs16") || path_str.contains("_c16") {
            return Some(SampleFormat::Sc16);
        }
        if path_str.contains("cu8") || path_str.contains("_u8") {
            return Some(SampleFormat::Cu8);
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
            bytes.len().is_multiple_of(bps),
            "byte slice length {} is not a multiple of {} (format {:?})",
            bytes.len(),
            bps,
            self,
        );
        let num_samples = bytes.len() / bps;
        let mut out = Vec::with_capacity(num_samples);

        match self {
            SampleFormat::Cu8 => {
                // Offset binary: mid-scale is 127.5, so a silent capture of all
                // 127s or 128s decodes to a half-LSB of DC rather than a large
                // one — which is what shows up as a bright line down the middle
                // of the waterfall if the offset is taken as 128.
                for chunk in bytes.chunks_exact(2) {
                    let i = (chunk[0] as f32 - 127.5) / 127.5;
                    let q = (chunk[1] as f32 - 127.5) / 127.5;
                    out.push(Complex::new(i, q));
                }
            }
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
    fn cu8_decodes_around_mid_scale() {
        // rtl_sdr writes offset binary: 0 is the most negative sample, 255 the
        // most positive, and a quiet capture sits at 127/128.
        let samples = SampleFormat::Cu8.decode(&[255, 0, 127, 128]);
        assert_eq!(samples.len(), 2);
        assert!((samples[0].re - 1.0).abs() < 0.01, "full scale: {}", samples[0].re);
        assert!((samples[0].im - -1.0).abs() < 0.01);

        // The quiet pair must straddle zero rather than sitting off to one
        // side; a constant offset here becomes a DC spike in every frame.
        assert!(samples[1].re < 0.0 && samples[1].im > 0.0);
        assert!((samples[1].re + samples[1].im).abs() < 1e-6);
    }

    #[test]
    fn test_bytes_per_sample() {
        assert_eq!(SampleFormat::Cu8.bytes_per_sample(), 2);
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
        // The unsigned and signed 8-bit formats must not be confused: reading
        // one as the other leaves the whole capture offset by half scale.
        assert_eq!(SampleFormat::from_path(Path::new("dump.cu8")), Some(SampleFormat::Cu8));
        assert_eq!(
            SampleFormat::from_path(Path::new("gqrx_20240101_cu8.raw")),
            Some(SampleFormat::Cu8),
        );
        assert_eq!(SampleFormat::from_path(Path::new("test_fc32.bin")), Some(SampleFormat::Fc32));
        assert_eq!(SampleFormat::from_path(Path::new("unknown_file")), None);
    }

    #[test]
    fn the_dialog_offers_every_extension_the_loader_knows() {
        // A filter narrower than the loader hides captures the app can open;
        // `.sc16` and `.fc32` files were invisible in the picker for exactly
        // that reason.
        let offered = iq_extensions();
        for ext in ["sc16", "fc32", "fc64", "cf64", "ci16", "u8", "rtl", "raw", "sigmf-data"] {
            assert!(offered.contains(&ext), "{ext} is not offered by the file dialog");
        }
        for &(ext, _) in FORMAT_EXTENSIONS {
            let name = format!("capture.{ext}");
            assert!(
                SampleFormat::from_path(std::path::Path::new(&name)).is_some(),
                "{ext} is offered but not recognized",
            );
            assert!(offered.contains(&ext));
        }
    }
}
