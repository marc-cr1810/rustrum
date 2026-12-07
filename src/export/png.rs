//! PNG encoding, and the base64 the SVG writer wraps an image in.

use super::figure::Raster;

/// Encode straight RGBA8 as a PNG.
pub fn encode(rgba: &[u8], width: usize, height: usize) -> Result<Vec<u8>, String> {
    if width == 0 || height == 0 {
        return Err("an image with no pixels in it".to_string());
    }
    if rgba.len() != width * height * 4 {
        return Err(format!(
            "{} bytes of pixels for a {width}x{height} image, which needs {}",
            rgba.len(),
            width * height * 4,
        ));
    }

    let mut out = Vec::new();
    {
        let mut encoder = ::png::Encoder::new(&mut out, width as u32, height as u32);
        encoder.set_color(::png::ColorType::Rgba);
        encoder.set_depth(::png::BitDepth::Eight);
        let mut writer = encoder
            .write_header()
            .map_err(|e| format!("could not start the PNG: {e}"))?;
        writer
            .write_image_data(rgba)
            .map_err(|e| format!("could not write the PNG: {e}"))?;
        writer
            .finish()
            .map_err(|e| format!("could not finish the PNG: {e}"))?;
    }
    Ok(out)
}

pub fn encode_raster(raster: &Raster) -> Result<Vec<u8>, String> {
    encode(&raster.rgba, raster.w, raster.h)
}

const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

/// Standard base64, for embedding bytes in a data URI.
pub fn base64(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b = [
            chunk[0],
            *chunk.get(1).unwrap_or(&0),
            *chunk.get(2).unwrap_or(&0),
        ];
        let n = ((b[0] as u32) << 16) | ((b[1] as u32) << 8) | b[2] as u32;
        out.push(ALPHABET[(n >> 18) as usize & 63] as char);
        out.push(ALPHABET[(n >> 12) as usize & 63] as char);
        out.push(if chunk.len() > 1 {
            ALPHABET[(n >> 6) as usize & 63] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            ALPHABET[n as usize & 63] as char
        } else {
            '='
        });
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn base64_matches_the_standard_vectors() {
        assert_eq!(base64(b""), "");
        assert_eq!(base64(b"f"), "Zg==");
        assert_eq!(base64(b"fo"), "Zm8=");
        assert_eq!(base64(b"foo"), "Zm9v");
        assert_eq!(base64(b"foob"), "Zm9vYg==");
        assert_eq!(base64(b"fooba"), "Zm9vYmE=");
        assert_eq!(base64(b"foobar"), "Zm9vYmFy");
    }

    #[test]
    fn a_png_comes_back_with_its_signature_and_its_pixels() {
        let rgba: Vec<u8> = (0..4 * 3 * 4).map(|i| i as u8).collect();
        let bytes = encode(&rgba, 4, 3).unwrap();
        assert_eq!(&bytes[..8], b"\x89PNG\r\n\x1a\n");

        let decoder = ::png::Decoder::new(std::io::Cursor::new(&bytes));
        let mut reader = decoder.read_info().unwrap();
        let mut buf = vec![0; reader.output_buffer_size().unwrap()];
        let info = reader.next_frame(&mut buf).unwrap();
        assert_eq!((info.width, info.height), (4, 3));
        assert_eq!(&buf[..info.buffer_size()], &rgba[..]);
    }

    #[test]
    fn a_mismatched_buffer_is_refused_rather_than_truncated() {
        let err = encode(&[0; 8], 4, 3).unwrap_err();
        assert!(err.contains("8 bytes"), "{err}");
    }
}
