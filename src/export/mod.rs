//! Writing the view out to a file.
//!
//! The same picture goes three ways. PNG is what is on screen, drawn again at
//! whatever size is asked for rather than scaled up from the window. SVG keeps
//! the ticks, labels and traces as lines and text so the figure can be scaled
//! or relabelled afterwards, with only the spectrogram itself — which is
//! pixels and nothing else — embedded as a raster. CSV is the numbers the
//! picture was drawn from, on the same grid.
//!
//! The work is split in two on purpose. [`prepare`] needs the view and the
//! font atlas, so it runs on the UI thread; [`finish`] only compresses bytes
//! and writes them, so it runs anywhere — and encoding a 4K PNG is slow enough
//! that doing it on the UI thread would stall the window.

pub mod figure;

mod csv;
mod layout;
mod png;
mod raster;
mod svg;

use std::path::{Path, PathBuf};

use eframe::egui;

pub use figure::Figure;
pub use layout::{MAX_PIXELS, MAX_SIDE, MIN_SIDE, Scene};

#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum ExportFormat {
    #[default]
    Png,
    Svg,
    Csv,
}

impl ExportFormat {
    pub fn all() -> &'static [ExportFormat] {
        &[ExportFormat::Png, ExportFormat::Svg, ExportFormat::Csv]
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Png => "PNG",
            Self::Svg => "SVG",
            Self::Csv => "CSV",
        }
    }

    pub fn extension(self) -> &'static str {
        match self {
            Self::Png => "png",
            Self::Svg => "svg",
            Self::Csv => "csv",
        }
    }

    pub fn description(self) -> &'static str {
        match self {
            Self::Png => "The view as an image, drawn again at the size below.",
            Self::Svg => {
                "Ticks, labels and traces as vectors, with the spectrogram embedded as an image."
            }
            Self::Csv => "The dB values behind the picture, one cell per pixel of it.",
        }
    }

    /// True where the size is a count of cells rather than of pixels.
    pub fn is_data(self) -> bool {
        matches!(self, Self::Csv)
    }
}

/// What to draw, and how large.
#[derive(Clone, Debug)]
pub struct ExportOptions {
    pub format: ExportFormat,
    pub width: usize,
    pub height: usize,
    /// Axes, tick labels, the colour scale and the caption around the image.
    /// Off, the file is the spectrogram and nothing else.
    pub annotated: bool,
    /// Grid lines across the image.
    pub grid: bool,
    /// The PSD and power strips, as the view has them.
    pub strips: bool,
    /// Detection boxes, markers and the measured region.
    pub overlays: bool,
    /// A line under the figure naming the capture and its settings.
    pub caption: bool,
}

impl Default for ExportOptions {
    fn default() -> Self {
        Self {
            format: ExportFormat::Png,
            width: 1920,
            height: 1080,
            annotated: true,
            grid: false,
            strips: true,
            overlays: true,
            caption: true,
        }
    }
}

impl ExportOptions {
    /// A copy with the size held to something that can actually be produced.
    ///
    /// The cap on the two together matters more than either on its own: a
    /// slipped digit in both boxes asks for a gigabyte of pixels, and the
    /// program would spend a minute on it before running out of memory.
    pub fn clamped(&self) -> Self {
        let mut out = self.clone();
        out.width = out.width.clamp(MIN_SIDE, MAX_SIDE);
        out.height = out.height.clamp(MIN_SIDE, MAX_SIDE);
        if out.width * out.height > MAX_PIXELS {
            // Shrink both sides by the same factor, so the aspect is kept.
            let scale = (MAX_PIXELS as f64 / (out.width * out.height) as f64).sqrt();
            out.width = ((out.width as f64 * scale) as usize).max(MIN_SIDE);
            out.height = ((out.height as f64 * scale) as usize).max(MIN_SIDE);
        }
        out
    }

    /// Whether the size the user typed had to be cut down to fit.
    pub fn is_oversized(&self) -> bool {
        self.width > MAX_SIDE || self.height > MAX_SIDE || self.width * self.height > MAX_PIXELS
    }
}

/// An export with the view already read out of it, ready to be encoded.
///
/// Deliberately free of anything borrowed from the application: this is what
/// crosses to the thread that does the writing.
pub enum Job {
    Raster {
        rgba: Vec<u8>,
        width: usize,
        height: usize,
    },
    Vector(Figure),
    Text(String),
}

/// Read the view out into a job. Runs on the UI thread: resampling goes
/// through the waterfall's caches and the text is drawn from egui's atlas.
pub fn prepare(scene: &mut Scene<'_>, opts: &ExportOptions, ctx: &egui::Context) -> Job {
    let opts = opts.clamped();
    match opts.format {
        ExportFormat::Csv => {
            let axes = csv::Axes {
                sample_rate: scene.sample_rate,
                center_freq: scene.center_freq,
                caption: scene.caption.clone(),
            };
            Job::Text(csv::write(scene.waterfall, &axes, opts.width, opts.height))
        }
        ExportFormat::Svg => Job::Vector(layout::build(scene, &opts)),
        ExportFormat::Png => {
            let fig = layout::build(scene, &opts);
            let rgba = raster::rasterize(&fig, ctx);
            Job::Raster {
                rgba,
                width: fig.width,
                height: fig.height,
            }
        }
    }
}

/// Encode the job and write it out. Runs off the UI thread.
pub fn finish(job: Job, path: &Path) -> Result<(), String> {
    let bytes = match job {
        Job::Raster { rgba, width, height } => png::encode(&rgba, width, height)?,
        Job::Vector(fig) => svg::write(&fig)?.into_bytes(),
        Job::Text(text) => text.into_bytes(),
    };
    if bytes.is_empty() {
        return Err("there was nothing on screen to export".to_string());
    }
    std::fs::write(path, bytes).map_err(|e| format!("could not write {}: {e}", path.display()))
}

/// A filename to offer in the save dialog: the capture's own name with the
/// format's extension, so a directory of exports sorts beside its captures.
pub fn suggested_name(source: Option<&Path>, format: ExportFormat) -> String {
    let stem = source
        .and_then(|p| p.file_stem())
        .map(|s| s.to_string_lossy().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "spectrogram".to_string());
    format!("{stem}.{}", format.extension())
}

/// Give a path the extension the chosen format needs.
///
/// A save dialog returns whatever was typed, and a `.png` named by hand while
/// SVG is selected would otherwise be an SVG called `.png`.
pub fn with_extension(path: PathBuf, format: ExportFormat) -> PathBuf {
    let wanted = format.extension();
    let matches = path
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case(wanted));
    if matches { path } else { path.with_extension(wanted) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::colormap;
    use crate::dsp::spectrum::Spectrogram;
    use crate::ui::markers::MarkerState;
    use crate::ui::waterfall::WaterfallState;

    /// A waterfall with a bright stripe across the middle of the band, so a
    /// rendered image has something in it to find.
    fn waterfall(frames: usize, bins: usize) -> WaterfallState {
        let rows: Vec<Vec<f32>> = (0..frames)
            .map(|_| {
                (0..bins)
                    .map(|b| if b == bins / 2 { 0.0 } else { -90.0 })
                    .collect()
            })
            .collect();
        let mut w = WaterfallState::new();
        w.load_frames(Spectrogram::from_rows(rows), 128);
        w.floor_db = -100.0;
        w.ceiling_db = 0.0;
        w
    }

    fn scene<'a>(
        wf: &'a mut WaterfallState,
        cmap: &'a dyn colormap::Colormap,
        markers: &'a MarkerState,
    ) -> Scene<'a> {
        Scene {
            waterfall: wf,
            colormap: cmap,
            markers,
            sample_rate: 2_400_000.0,
            center_freq: 915_000_000.0,
            psd: None,
            power: false,
            detect: None,
            caption: "probe.cf32".to_string(),
        }
    }

    #[test]
    fn a_figure_is_built_at_the_size_that_was_asked_for() {
        let mut wf = waterfall(400, 64);
        let cmap = colormap::default_colormap();
        let markers = MarkerState::default();
        let mut sc = scene(&mut wf, cmap.as_ref(), &markers);

        let opts = ExportOptions {
            width: 640,
            height: 400,
            ..ExportOptions::default()
        };
        let fig = layout::build(&mut sc, &opts);
        assert_eq!((fig.width, fig.height), (640, 400));

        // The spectrogram is in there, and at a size the raster backend can
        // copy one pixel at a time rather than resample.
        let image = fig
            .items
            .iter()
            .find_map(|i| match i {
                figure::Item::Image { at, image } => Some((*at, image)),
                _ => None,
            })
            .expect("no spectrogram in the figure");
        assert_eq!(image.1.w as f32, image.0.width());
        assert_eq!(image.1.h as f32, image.0.height());
        assert!(image.0.width() < 640.0, "the axes were given no room");
    }

    #[test]
    fn a_png_export_rasterizes_to_the_requested_size_with_the_picture_in_it() {
        let mut wf = waterfall(400, 64);
        let cmap = colormap::default_colormap();
        let markers = MarkerState::default();
        let mut sc = scene(&mut wf, cmap.as_ref(), &markers);

        // The atlas only has glyphs in it once a pass has run.
        let ctx = egui::Context::default();
        let _ = ctx.run(egui::RawInput::default(), |_| {});

        let opts = ExportOptions {
            width: 480,
            height: 320,
            ..ExportOptions::default()
        };
        let job = prepare(&mut sc, &opts, &ctx);
        let Job::Raster { rgba, width, height } = job else {
            panic!("a PNG export should come back as a raster");
        };
        assert_eq!((width, height), (480, 320));
        assert_eq!(rgba.len(), 480 * 320 * 4);

        // Opaque throughout, and not one flat colour: the stripe is in there
        // somewhere, so the image area has to carry more than one value.
        let (pixels, _) = rgba.as_chunks::<4>();
        assert!(pixels.iter().all(|p| p[3] == 255), "the page is not opaque");
        let distinct: std::collections::HashSet<[u8; 3]> =
            pixels.iter().map(|p| [p[0], p[1], p[2]]).collect();
        assert!(distinct.len() > 8, "the figure came out flat: {} colours", distinct.len());

        // And it really does encode.
        let bytes = png::encode(&rgba, width, height).unwrap();
        assert_eq!(&bytes[..8], b"\x89PNG\r\n\x1a\n");
    }

    #[test]
    fn the_svg_is_well_formed_and_carries_the_spectrogram_inside_it() {
        let mut wf = waterfall(400, 64);
        let cmap = colormap::default_colormap();
        let markers = MarkerState::default();
        let mut sc = scene(&mut wf, cmap.as_ref(), &markers);

        let opts = ExportOptions {
            format: ExportFormat::Svg,
            width: 800,
            height: 500,
            ..ExportOptions::default()
        };
        let fig = layout::build(&mut sc, &opts);
        let text = svg::write(&fig).unwrap();

        assert!(text.starts_with("<?xml"));
        assert!(text.contains(r#"viewBox="0 0 800 500""#));
        assert!(text.contains("data:image/png;base64,iVBOR"), "no embedded image");
        // The labels stayed text rather than being drawn as paths.
        assert!(text.contains("<text "), "no vector labels");
        assert!(text.contains("MHz"), "the frequency axis lost its labels");
        assert_eq!(text.matches("<g ").count(), text.matches("</g>").count());
        assert!(text.trim_end().ends_with("</svg>"));
    }

    #[test]
    fn the_csv_has_one_cell_for_every_pixel_of_the_picture() {
        let mut wf = waterfall(400, 64);
        let axes = csv::Axes {
            sample_rate: 2_400_000.0,
            center_freq: 915_000_000.0,
            caption: "probe.cf32".to_string(),
        };
        // One row per bin, so the stripe is not averaged away against its
        // neighbours before it reaches the file.
        let (w, h) = (24, 64);
        let text = csv::write(&mut wf, &axes, w, h);

        let rows: Vec<&str> = text.lines().filter(|l| !l.starts_with('#')).collect();
        assert_eq!(rows.len(), h + 1, "a header row and one row per picture row");
        for row in &rows {
            assert_eq!(row.split(',').count(), w + 1, "a label column and one cell per column");
        }

        // The bright stripe is in the middle of the band, so some cell well
        // above the floor has to be in there.
        let peak = rows[1..]
            .iter()
            .flat_map(|r| r.split(',').skip(1))
            .filter_map(|c| c.parse::<f32>().ok())
            .fold(f32::MIN, f32::max);
        assert!(peak > -10.0, "the signal is missing from the data: peak {peak}");
    }

    #[test]
    fn an_impossible_size_is_cut_down_rather_than_attempted() {
        let huge = ExportOptions {
            width: 40_000,
            height: 40_000,
            ..ExportOptions::default()
        };
        assert!(huge.is_oversized());

        let fits = huge.clamped();
        assert!(fits.width <= MAX_SIDE && fits.height <= MAX_SIDE);
        assert!(fits.width * fits.height <= MAX_PIXELS);
        assert!(!fits.is_oversized());
        // Square in, square out.
        assert_eq!(fits.width, fits.height);

        // A size that already fits is left exactly as it is.
        let ordinary = ExportOptions { width: 1920, height: 1080, ..ExportOptions::default() };
        let same = ordinary.clamped();
        assert_eq!((same.width, same.height), (1920, 1080));
    }

    #[test]
    fn the_suggested_name_follows_the_capture_and_the_format() {
        let path = PathBuf::from("/captures/ocusync_30m.sc16");
        assert_eq!(suggested_name(Some(&path), ExportFormat::Png), "ocusync_30m.png");
        assert_eq!(suggested_name(Some(&path), ExportFormat::Csv), "ocusync_30m.csv");
        assert_eq!(suggested_name(None, ExportFormat::Svg), "spectrogram.svg");
    }

    #[test]
    fn a_typed_name_keeps_the_extension_the_format_needs() {
        // Typing over the suggestion is how the wrong extension gets in.
        assert_eq!(
            with_extension(PathBuf::from("/out/view.png"), ExportFormat::Svg),
            PathBuf::from("/out/view.svg"),
        );
        // One that already agrees is left alone, case and all.
        assert_eq!(
            with_extension(PathBuf::from("/out/view.PNG"), ExportFormat::Png),
            PathBuf::from("/out/view.PNG"),
        );
        assert_eq!(
            with_extension(PathBuf::from("/out/view"), ExportFormat::Csv),
            PathBuf::from("/out/view.csv"),
        );
    }
}

