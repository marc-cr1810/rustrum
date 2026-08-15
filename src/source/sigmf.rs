use std::path::Path;

use serde::Deserialize;

use super::format::SampleFormat;

/// Parsed SigMF metadata (subset of the specification).
#[derive(Debug, Clone)]
pub struct SigMfMeta {
    pub datatype: SampleFormat,
    pub sample_rate: f64,
    pub center_frequency: Option<f64>,
    #[allow(dead_code)]
    pub description: Option<String>,
}

/// Raw SigMF JSON structure for deserialization.
#[derive(Deserialize)]
struct SigMfJson {
    global: SigMfGlobal,
    #[serde(default)]
    captures: Vec<SigMfCapture>,
}

#[derive(Deserialize)]
struct SigMfGlobal {
    #[serde(rename = "core:datatype")]
    datatype: String,
    #[serde(rename = "core:sample_rate")]
    sample_rate: Option<f64>,
    #[serde(rename = "core:description")]
    description: Option<String>,
}

#[derive(Deserialize)]
struct SigMfCapture {
    #[serde(rename = "core:frequency")]
    frequency: Option<f64>,
}

/// Attempt to parse a SigMF `.sigmf-meta` sidecar file.
///
/// Given the path to a data file (e.g., `recording.sigmf-data` or `recording.raw`),
/// looks for a corresponding `.sigmf-meta` file and parses it.
pub fn try_load_sigmf(data_path: &Path) -> Option<SigMfMeta> {
    // Try .sigmf-meta extension
    let meta_path = data_path.with_extension("sigmf-meta");
    let content = std::fs::read_to_string(&meta_path).ok()?;
    parse_sigmf_json(&content)
}

fn parse_sigmf_json(json: &str) -> Option<SigMfMeta> {
    let parsed: SigMfJson = serde_json::from_str(json).ok()?;

    let datatype = parse_datatype(&parsed.global.datatype)?;
    let sample_rate = parsed.global.sample_rate.unwrap_or(1.0);

    let center_frequency = parsed
        .captures
        .first()
        .and_then(|c| c.frequency);

    Some(SigMfMeta {
        datatype,
        sample_rate,
        center_frequency,
        description: parsed.global.description,
    })
}

/// Parse a SigMF datatype string like "cf32_le" or "ci16_le" into our SampleFormat.
fn parse_datatype(s: &str) -> Option<SampleFormat> {
    // SigMF datatypes: cf32_le, cf64_le, ci8_le, ci16_le, ci32_le, etc.
    // Also accept: cf32, ci16, etc. (assume LE)
    let s = s.trim().to_lowercase();
    let s = s.strip_suffix("_le").or_else(|| s.strip_suffix("_be")).unwrap_or(&s);

    match s {
        "cu8" => Some(SampleFormat::Cu8),
        "ci8" => Some(SampleFormat::Sc8),
        "ci16" => Some(SampleFormat::Sc16),
        "ci32" => Some(SampleFormat::Sc32),
        "cf32" => Some(SampleFormat::Fc32),
        "cf64" => Some(SampleFormat::Fc64),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_sigmf_json() {
        let json = r#"{
            "global": {
                "core:datatype": "cf32_le",
                "core:sample_rate": 2400000.0,
                "core:description": "Test recording"
            },
            "captures": [
                {
                    "core:sample_start": 0,
                    "core:frequency": 915000000.0
                }
            ],
            "annotations": []
        }"#;

        let meta = parse_sigmf_json(json).expect("should parse");
        assert_eq!(meta.datatype, SampleFormat::Fc32);
        assert!((meta.sample_rate - 2_400_000.0).abs() < 1.0);
        assert!((meta.center_frequency.unwrap() - 915_000_000.0).abs() < 1.0);
        assert_eq!(meta.description.as_deref(), Some("Test recording"));
    }

    #[test]
    fn test_parse_datatype() {
        assert_eq!(parse_datatype("cf32_le"), Some(SampleFormat::Fc32));
        assert_eq!(parse_datatype("ci16_le"), Some(SampleFormat::Sc16));
        assert_eq!(parse_datatype("ci8"), Some(SampleFormat::Sc8));
        assert_eq!(parse_datatype("cf64_le"), Some(SampleFormat::Fc64));
        assert_eq!(parse_datatype("unknown"), None);
    }
}
