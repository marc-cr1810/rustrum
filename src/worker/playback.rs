use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;
use std::time::Instant;

use crossbeam_channel::{Receiver, Sender, bounded, unbounded};
use num_complex::Complex;
use rayon::prelude::*;

use crate::dsp::decimate::BandExtractor;
use crate::dsp::spectrum::{Spectrogram, SpectrumPlan};
use crate::dsp::window::WindowFunction;
use crate::source::format::SampleFormat;
use crate::source::reader::IqFileReader;

/// Frames transformed per read of the file. Large enough that the parallel
/// pass has real work to divide, small enough that a block's samples stay a
/// modest allocation — at a 75% overlap this is a few tens of megabytes.
const FRAMES_PER_BLOCK: usize = 2048;

/// Smallest run of frames handed to one worker. Enough work that setting a
/// worker up is lost in the noise, small enough that the tail of a pass does
/// not leave cores idle.
const FRAMES_PER_JOB: usize = 32;

/// Samples decoded per parallel chunk. Small enough to keep every core busy on
/// a modest block, large enough that the per-chunk allocation is amortized.
const DECODE_CHUNK_SAMPLES: usize = 16_384;

/// Commands sent from the UI thread to the worker thread.
#[derive(Debug, Clone)]
pub enum PlaybackCommand {
    /// Load and process an entire file. Results sent back as ProcessedFile.
    LoadAndProcess {
        path: PathBuf,
        format: SampleFormat,
        #[allow(dead_code)]
        sample_rate: f64,
        fft_size: usize,
        window: WindowFunction,
        overlap: f32,
        /// Identifies this load; a result the UI has since moved past is
        /// dropped rather than displayed with the wrong geometry.
        generation: u64,
    },
    /// Re-analyze one slice of the file, finer in time, frequency, or both.
    ///
    /// The whole-file pass fixes the resolution on both axes; zooming past that
    /// would only magnify what it produced. This recomputes the visible slice
    /// with `hop` chosen for the time zoom, and — when `decim` exceeds 1 — with
    /// the visible band mixed to DC and decimated first, so the same FFT size
    /// resolves `decim` times finer in frequency. Either way the result is real
    /// added detail rather than interpolation.
    ProcessRange {
        path: PathBuf,
        format: SampleFormat,
        fft_size: usize,
        window: WindowFunction,
        start_sample: u64,
        sample_count: u64,
        /// Original samples between consecutive frames, decimation aside.
        hop: usize,
        /// Decimation factor for the zoom-FFT front end; 1 analyzes full band.
        decim: usize,
        /// Centre of the band to analyze, as a fraction of the full span
        /// (0 = -fs/2, 0.5 = DC, 1 = +fs/2). Ignored when `decim` is 1.
        freq_center: f32,
        /// Identifies the loaded file; results from an older file are dropped.
        generation: u64,
    },
    /// Shutdown the worker thread.
    Shutdown,
}

/// Result sent back from the worker to the UI.
pub struct ProcessedFile {
    /// All spectrum frames for the entire file, in order.
    pub frames: Spectrogram,
    /// Total complex samples in the file.
    pub total_samples: u64,
    /// Processing time (for status display).
    pub processing_time_ms: u64,
    /// Window length these frames were analyzed with, and the samples between
    /// consecutive frames. The display maps its time axis back to the file
    /// with the hop, so it has to be the one the analysis actually used — not
    /// whatever the toolbar says by the time the result lands.
    pub fft_size: usize,
    pub hop: usize,
    pub generation: u64,
}

/// A finer re-analysis of part of the file, for a zoomed-in view.
pub struct ProcessedRange {
    pub frames: Spectrogram,
    /// Sample index of the first frame's first sample.
    pub start_sample: u64,
    /// Original samples between consecutive frames.
    pub hop: usize,
    /// Decimation the band was analyzed at; the frames span `1 / decim` of the
    /// sample rate, centred on `freq_center`.
    pub decim: usize,
    pub freq_center: f32,
    pub generation: u64,
}

/// A load that could not be done at all, so the UI can stop waiting on it and
/// say why instead of spinning for ever.
pub struct FailedLoad {
    pub path: PathBuf,
    pub message: String,
    pub generation: u64,
}

pub enum WorkerResult {
    File(ProcessedFile),
    Range(ProcessedRange),
    Failed(FailedLoad),
}

/// Handle to the worker thread, held by the UI.
pub struct WorkerHandle {
    /// Send commands to the worker.
    pub cmd_tx: Sender<PlaybackCommand>,
    /// Receive processed results.
    pub result_rx: Receiver<WorkerResult>,
    /// Thread join handle.
    join_handle: Option<thread::JoinHandle<()>>,
}

impl WorkerHandle {
    /// Spawn the worker thread.
    pub fn spawn() -> Self {
        // Commands are unbounded so the UI thread can never be made to wait on
        // a worker that is mid-analysis: a handful of settings changed during
        // a long load used to fill a bounded queue and freeze the window.
        // Superseded work is cheap to drop, and the results carry the
        // generation that says which of them still matter.
        let (cmd_tx, cmd_rx) = unbounded::<PlaybackCommand>();
        let (result_tx, result_rx) = bounded::<WorkerResult>(4);

        let join_handle = thread::Builder::new()
            .name("rustrum-worker".to_string())
            .spawn(move || {
                worker_main(cmd_rx, result_tx);
            })
            .expect("failed to spawn worker thread");

        Self {
            cmd_tx,
            result_rx,
            join_handle: Some(join_handle),
        }
    }

    /// Send a command to the worker.
    pub fn send(&self, cmd: PlaybackCommand) {
        let _ = self.cmd_tx.send(cmd);
    }
}

impl Drop for WorkerHandle {
    fn drop(&mut self) {
        let _ = self.cmd_tx.send(PlaybackCommand::Shutdown);
        if let Some(handle) = self.join_handle.take() {
            let _ = handle.join();
        }
    }
}

/// Worker thread main loop.
fn worker_main(cmd_rx: Receiver<PlaybackCommand>, result_tx: Sender<WorkerResult>) {
    loop {
        match cmd_rx.recv() {
            Ok(PlaybackCommand::LoadAndProcess {
                path,
                format,
                sample_rate: _,
                fft_size,
                window,
                overlap,
                generation,
            }) => {
                let start = Instant::now();

                match process_entire_file(&path, format, fft_size, window, overlap) {
                    Ok((frames, total_samples, hop)) => {
                        let elapsed = start.elapsed().as_millis() as u64;
                        log::info!(
                            "Processed {} frames from {} in {}ms",
                            frames.frames(),
                            path.display(),
                            elapsed
                        );
                        let _ = result_tx.send(WorkerResult::File(ProcessedFile {
                            frames,
                            total_samples,
                            processing_time_ms: elapsed,
                            fft_size,
                            hop,
                            generation,
                        }));
                    }
                    Err(e) => {
                        log::error!("Failed to process file {}: {}", path.display(), e);
                        let _ = result_tx.send(WorkerResult::Failed(FailedLoad {
                            path,
                            message: e.to_string(),
                            generation,
                        }));
                    }
                }
            }
            Ok(PlaybackCommand::ProcessRange {
                path,
                format,
                fft_size,
                window,
                start_sample,
                sample_count,
                hop,
                decim,
                freq_center,
                generation,
            }) => {
                let job = RangeJob {
                    format,
                    fft_size,
                    window,
                    start_sample,
                    sample_count,
                    hop,
                    decim,
                    freq_center,
                };
                match process_range(&path, &job) {
                    Ok(frames) if !frames.is_empty() => {
                        log::debug!(
                            "Re-analyzed {} frames from sample {} at hop {} (decim {})",
                            frames.frames(),
                            start_sample,
                            hop,
                            decim,
                        );
                        let _ = result_tx.send(WorkerResult::Range(ProcessedRange {
                            frames,
                            start_sample,
                            hop,
                            decim,
                            freq_center,
                            generation,
                        }));
                    }
                    Ok(_) => {}
                    Err(e) => log::error!("Failed to re-analyze range: {}", e),
                }
            }
            Ok(PlaybackCommand::Shutdown) | Err(_) => return,
        }
    }
}

/// One re-analysis, as [`PlaybackCommand::ProcessRange`] describes it.
struct RangeJob {
    format: SampleFormat,
    fft_size: usize,
    window: WindowFunction,
    start_sample: u64,
    sample_count: u64,
    hop: usize,
    decim: usize,
    freq_center: f32,
}

/// Process one slice of the file at an arbitrary hop, optionally zoomed into
/// one band of the spectrum.
///
/// With `decim` at 1 this is a plain windowed FFT every `hop` samples. Above
/// that, each frame is mixed down and decimated first, so the same `fft_size`
/// bins cover `1 / decim` of the sample rate. A frame then spans
/// `fft_size * decim` original samples — the time resolution given up to buy
/// the frequency resolution.
fn process_range(path: &std::path::Path, job: &RangeJob) -> std::io::Result<Spectrogram> {
    let &RangeJob { format, fft_size, window, start_sample, sample_count, .. } = job;
    let hop = job.hop.max(1) as u64;
    let decim = job.decim.max(1);
    let total_samples = IqFileReader::open(path, format)?.total_samples();
    let end_sample = start_sample.saturating_add(sample_count).min(total_samples);

    // Band fraction 0.5 is DC, so that is where the mixer stays put.
    let shift = if decim > 1 { job.freq_center as f64 - 0.5 } else { 0.0 };
    let extractor = BandExtractor::new(shift, decim);
    let history = extractor.history_samples() as u64;
    let input_len = extractor.input_len(fft_size);
    let frame_span = (fft_size * decim) as u64;

    // Frames are placed wherever a whole window still fits before the end.
    let frame_count = match end_sample.checked_sub(start_sample + frame_span) {
        Some(span) => (span / hop + 1) as usize,
        None => 0,
    };

    // Each worker gets its own file handle, filter and FFT plan; the frames
    // themselves never touch each other. Deep frequency zooms filter tens of
    // millions of samples, so this is the difference between a wait and a
    // flicker.
    let plan = SpectrumPlan::new(fft_size, window);
    let mut out = Spectrogram::new(frame_count, fft_size);
    // Where the analysis first ran out of file. A frame that cannot be read
    // ends the layer rather than leaving a hole in the middle of it: the
    // display maps a contiguous run of frames onto the time axis.
    let first_gap = AtomicUsize::new(frame_count);

    out.data
        .par_chunks_mut(fft_size)
        .enumerate()
        // Rayon splits until its workers stop stealing, which on cheap items is
        // very nearly one job per frame. Every split runs the initializer, and
        // here that opens a file and builds a filter, so the granularity is
        // pinned to something a worker can chew on.
        .with_min_len(FRAMES_PER_JOB)
        .for_each_init(
            || {
                IqFileReader::open(path, format).ok().map(|reader| {
                    (
                        reader,
                        BandExtractor::new(shift, decim),
                        plan.processor(),
                        Vec::<Complex<f32>>::new(),
                    )
                })
            },
            |state, (f, dst)| {
                let Some((reader, extractor, processor, buf)) = state.as_mut() else {
                    first_gap.fetch_min(f, Ordering::Relaxed);
                    return;
                };
                let frame_start = start_sample + f as u64 * hop;

                // The filter reaches back before the frame and forward past it.
                // Where the file runs out at either end, zeros stand in: the
                // frame's own samples are all present, only the skirt is short.
                let read_from = frame_start.saturating_sub(history);
                let head_pad = history.saturating_sub(frame_start) as usize;
                let wanted = input_len - head_pad;
                let available = (total_samples - read_from).min(wanted as u64) as usize;

                let read = reader
                    .seek_to_sample(read_from)
                    .ok()
                    .and_then(|()| reader.read_samples(available).ok().flatten());
                let Some(samples) = read else {
                    first_gap.fetch_min(f, Ordering::Relaxed);
                    return;
                };

                if extractor.is_identity() && samples.len() == fft_size {
                    processor.process_into(&samples, dst);
                    return;
                }

                buf.clear();
                buf.resize(head_pad, Complex::new(0.0, 0.0));
                buf.extend_from_slice(&samples);
                buf.resize(input_len, Complex::new(0.0, 0.0));

                let decimated = extractor.process(buf, fft_size);
                if decimated.len() == fft_size {
                    processor.process_into(decimated, dst);
                } else {
                    first_gap.fetch_min(f, Ordering::Relaxed);
                }
            },
        );

    out.truncate(first_gap.load(Ordering::Relaxed));
    Ok(out)
}

/// Process an entire IQ file into spectrum frames.
///
/// The file is read in blocks and each block's frames are transformed across
/// all cores. This is the pass the user waits on when opening a capture, and
/// the windows within a block are entirely independent of one another, so it
/// is also the easiest work in the program to spread out.
fn process_entire_file(
    path: &std::path::Path,
    format: SampleFormat,
    fft_size: usize,
    window: WindowFunction,
    overlap: f32,
) -> std::io::Result<(Spectrogram, u64, usize)> {
    let mut reader = IqFileReader::open(path, format)?;
    let total_samples = reader.total_samples();
    let hop_size = (((1.0 - overlap) * fft_size as f32) as usize).max(1);

    // A frame needs a whole window behind it, so the last one starts a window
    // short of the end.
    let total_frames = match total_samples.checked_sub(fft_size as u64) {
        Some(span) => (span / hop_size as u64 + 1) as usize,
        None => 0,
    };

    let plan = SpectrumPlan::new(fft_size, window);
    let mut out = Spectrogram::new(total_frames, fft_size);
    let mut first_frame = 0;
    while first_frame < total_frames {
        let block_frames = FRAMES_PER_BLOCK.min(total_frames - first_frame);
        let first_sample = first_frame as u64 * hop_size as u64;
        // Frames overlap, so a block needs one window more than its hops.
        let block_samples = (block_frames - 1) * hop_size + fft_size;

        reader.seek_to_sample(first_sample)?;
        let Some(bytes) = reader.read_raw(block_samples)? else {
            break;
        };

        // Decode in parallel too. Once the transforms are spread over every
        // core, turning bytes into samples is the longest serial stretch left.
        let per_chunk = format.bytes_per_sample() * DECODE_CHUNK_SAMPLES;
        let samples: Vec<Complex<f32>> = bytes
            .par_chunks(per_chunk)
            .flat_map_iter(|chunk| format.decode(chunk))
            .collect();

        // `for_each_init` builds one processor per worker rather than per
        // frame: planning an FFT and generating a window are far from free.
        let block_start = first_frame * fft_size;
        let block_end = block_start + block_frames * fft_size;
        out.data[block_start..block_end]
            .par_chunks_mut(fft_size)
            .enumerate()
            .with_min_len(FRAMES_PER_JOB)
            .for_each_init(
                || plan.processor(),
                |processor, (f, dst)| {
                    let start = f * hop_size;
                    processor.process_into(&samples[start..start + fft_size], dst);
                },
            );

        first_frame += block_frames;
    }

    // A short read leaves the tail of the buffer untouched; drop it.
    out.truncate(first_frame);

    Ok((out, total_samples, hop_size))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    /// Write a little-endian cf32 capture of the given tones, each `(frequency
    /// in cycles per sample, amplitude)`.
    fn write_capture(name: &str, samples: usize, tones: &[(f64, f32)]) -> PathBuf {
        let path = std::env::temp_dir().join(name);
        let file = std::fs::File::create(&path).expect("create capture");
        let mut out = std::io::BufWriter::new(file);
        for n in 0..samples {
            let (mut re, mut im) = (0.0_f32, 0.0_f32);
            for &(freq, amp) in tones {
                let phase = std::f64::consts::TAU * freq * n as f64;
                re += amp * phase.cos() as f32;
                im += amp * phase.sin() as f32;
            }
            out.write_all(&re.to_le_bytes()).unwrap();
            out.write_all(&im.to_le_bytes()).unwrap();
        }
        out.flush().unwrap();
        path
    }

    /// Indices of peaks standing at least 6 dB above everything around them.
    fn peaks(spectrum: &[f32], within_db: f32) -> Vec<usize> {
        let max = spectrum.iter().cloned().fold(f32::MIN, f32::max);
        (1..spectrum.len() - 1)
            .filter(|&i| {
                spectrum[i] >= max - within_db
                    && spectrum[i] >= spectrum[i - 1]
                    && spectrum[i] > spectrum[i + 1]
            })
            .collect()
    }

    #[test]
    fn a_zoom_fft_resolves_tones_the_base_analysis_cannot() {
        // Two tones six decimated bins apart — at 2.4 MS/s, 110 Hz. A 2048-point
        // FFT across the whole rate has 1.2 kHz bins and sees one carrier;
        // decimating by 64 first gives the same FFT 18 Hz bins, and two.
        let fft_size = 2048;
        let decim = 64;
        let tone1 = 0.125_f64;
        let spacing = 6.0 / (fft_size * decim) as f64;
        let path = write_capture(
            "rustrum_zoom_fft.cf32",
            400_000,
            &[(tone1, 0.5), (tone1 + spacing, 0.5)],
        );

        let base = RangeJob {
            format: SampleFormat::Fc32,
            fft_size,
            window: WindowFunction::Hann,
            start_sample: 0,
            sample_count: 200_000,
            hop: fft_size,
            decim: 1,
            freq_center: 0.5,
        };
        let frames = process_range(&path, &base).expect("base analysis");
        assert_eq!(
            peaks(frames.row(0), 6.0).len(),
            1,
            "the whole-band analysis should not be able to separate them",
        );

        // Band fraction 0.5 is DC, so the tones sit at 0.5 + 0.125.
        let zoomed = RangeJob {
            decim,
            freq_center: 0.5 + tone1 as f32,
            sample_count: 300_000,
            hop: fft_size * decim,
            ..base
        };
        let frames = process_range(&path, &zoomed).expect("zoomed analysis");
        assert!(!frames.is_empty(), "no frames came back from the zoom-FFT");

        let found = peaks(frames.row(0), 6.0);
        assert_eq!(found.len(), 2, "zoom-FFT resolved {} peaks, wanted 2", found.len());
        assert_eq!(found[1] - found[0], 6, "peaks {found:?} are not 6 bins apart");

        // The first tone was mixed exactly to DC, which is the middle bin.
        assert_eq!(found[0], fft_size / 2);

        // Levels have to survive the mixing and filtering: two tones at half
        // amplitude each read -6 dBFS.
        for &bin in &found {
            let db = frames.row(0)[bin];
            assert!(
                (db - -6.02).abs() < 0.5,
                "tone at bin {bin} reads {db:.2} dBFS, expected -6",
            );
        }

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn a_file_that_cannot_be_read_comes_back_as_a_failure() {
        // Logging it and sending nothing left the UI waiting on a result that
        // was never coming, spinner and all.
        let worker = WorkerHandle::spawn();
        worker.send(PlaybackCommand::LoadAndProcess {
            path: PathBuf::from("/nonexistent-rustrum-directory/capture.cf32"),
            format: SampleFormat::Fc32,
            sample_rate: 2_400_000.0,
            fft_size: 256,
            window: WindowFunction::Hann,
            overlap: 0.5,
            generation: 7,
        });

        let WorkerResult::Failed(failed) = worker.result_rx.recv().unwrap() else {
            panic!("expected a failure, not a spectrogram");
        };
        assert_eq!(failed.generation, 7, "the UI could not tell which load failed");
        assert!(!failed.message.is_empty(), "no reason given");
    }

    #[test]
    fn the_whole_file_pass_reports_the_hop_it_used() {
        // The display maps its time axis back to the file with this, so it has
        // to be the analysis's own hop rather than one recomputed later from
        // settings that may have moved on.
        let path = write_capture("rustrum_hop_report.cf32", 8192, &[(0.1, 0.5)]);
        let (frames, total, hop) =
            process_entire_file(&path, SampleFormat::Fc32, 512, WindowFunction::Hann, 0.75)
                .expect("analysis");

        assert_eq!(hop, 128, "75% overlap on a 512-point window is a 128-sample hop");
        assert_eq!(total, 8192);
        assert_eq!(frames.frames(), (8192 - 512) / 128 + 1);

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn frames_start_where_they_were_asked_to() {
        // A burst one window long, placed a known distance in. Decimated
        // analysis has to put it in the frame that covers it, or everything on
        // the time axis slides once you zoom into a band.
        let fft_size = 256;
        let decim = 8;
        let frame_span = fft_size * decim;
        let burst_frame = 3;

        let path = std::env::temp_dir().join("rustrum_alignment.cf32");
        let file = std::fs::File::create(&path).unwrap();
        let mut out = std::io::BufWriter::new(file);
        for n in 0..frame_span * 8 {
            let on = n / frame_span == burst_frame;
            let (re, im) = if on {
                let phase = std::f64::consts::TAU * 0.25 * n as f64;
                (0.5 * phase.cos() as f32, 0.5 * phase.sin() as f32)
            } else {
                (0.0, 0.0)
            };
            out.write_all(&re.to_le_bytes()).unwrap();
            out.write_all(&im.to_le_bytes()).unwrap();
        }
        out.flush().unwrap();

        let job = RangeJob {
            format: SampleFormat::Fc32,
            fft_size,
            window: WindowFunction::Hann,
            start_sample: 0,
            sample_count: (frame_span * 8) as u64,
            hop: frame_span,
            decim,
            freq_center: 0.75,
            };
        let frames = process_range(&path, &job).expect("aligned analysis");

        let energy: Vec<f32> = (0..frames.frames())
            .map(|f| frames.row(f).iter().cloned().fold(f32::MIN, f32::max))
            .collect();
        let loudest = (0..energy.len()).max_by(|&a, &b| energy[a].total_cmp(&energy[b])).unwrap();
        assert_eq!(loudest, burst_frame, "burst landed in frame {loudest}");

        let _ = std::fs::remove_file(&path);
    }
}
