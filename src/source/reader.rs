use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom};
use std::path::Path;

use num_complex::Complex;

use super::format::SampleFormat;

/// Buffered reader for raw IQ files.
///
/// Reads chunks of complex samples from a binary file, supporting
/// seek and overlap for windowed FFT processing.
pub struct IqFileReader {
    file: File,
    format: SampleFormat,
    file_size: u64,
    /// Current byte position in the file.
    byte_offset: u64,
    /// Reusable byte buffer for reads.
    read_buf: Vec<u8>,
}

impl IqFileReader {
    /// Open an IQ file for reading.
    pub fn open(path: &Path, format: SampleFormat) -> io::Result<Self> {
        let file = File::open(path)?;
        let file_size = file.metadata()?.len();
        Ok(Self {
            file,
            format,
            file_size,
            byte_offset: 0,
            read_buf: Vec::new(),
        })
    }

    /// Total number of complex samples in the file.
    pub fn total_samples(&self) -> u64 {
        self.file_size / self.format.bytes_per_sample() as u64
    }

    /// Current sample offset (0-based).
    pub fn sample_offset(&self) -> u64 {
        self.byte_offset / self.format.bytes_per_sample() as u64
    }

    /// Remaining samples from current position to end of file.
    #[allow(dead_code)]
    pub fn remaining_samples(&self) -> u64 {
        self.total_samples().saturating_sub(self.sample_offset())
    }

    /// Seek to an absolute sample position.
    #[allow(dead_code)]
    pub fn seek_to_sample(&mut self, sample: u64) -> io::Result<()> {
        let byte_pos = sample * self.format.bytes_per_sample() as u64;
        let byte_pos = byte_pos.min(self.file_size);
        self.file.seek(SeekFrom::Start(byte_pos))?;
        self.byte_offset = byte_pos;
        Ok(())
    }

    /// Read exactly `count` complex samples from the current position.
    ///
    /// Returns `None` if fewer than `count` samples are available.
    /// Advances the file position by `count` samples.
    pub fn read_samples(&mut self, count: usize) -> io::Result<Option<Vec<Complex<f32>>>> {
        let bytes_needed = count * self.format.bytes_per_sample();

        // Check if enough data remains
        if self.byte_offset + bytes_needed as u64 > self.file_size {
            return Ok(None);
        }

        // Resize read buffer if needed
        self.read_buf.resize(bytes_needed, 0);

        self.file.read_exact(&mut self.read_buf)?;
        self.byte_offset += bytes_needed as u64;

        Ok(Some(self.format.decode(&self.read_buf)))
    }

    /// Read samples with overlap support for windowed FFT.
    ///
    /// Reads `fft_size` samples, then seeks back by `fft_size - hop_size`
    /// so the next call overlaps correctly.
    pub fn read_frame(
        &mut self,
        fft_size: usize,
        hop_size: usize,
    ) -> io::Result<Option<Vec<Complex<f32>>>> {
        let samples = self.read_samples(fft_size)?;

        if samples.is_some() && hop_size < fft_size {
            // Seek back so the next read overlaps
            let rewind_bytes = (fft_size - hop_size) * self.format.bytes_per_sample();
            let new_offset = self.byte_offset - rewind_bytes as u64;
            self.file.seek(SeekFrom::Start(new_offset))?;
            self.byte_offset = new_offset;
        }

        Ok(samples)
    }
}
