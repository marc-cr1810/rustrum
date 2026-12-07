use std::path::PathBuf;

use crossbeam_channel::{Receiver, TryRecvError, bounded};
use eframe::egui;

use crate::colormap::{self, Colormap};
use crate::dsp::fft::fitted_fft_size;
use crate::export::{self, ExportFormat, ExportOptions};
use crate::settings::Settings;
use crate::ui::markers::MarkerState;
use crate::ui::toolbar::{self, ToolbarState};
use crate::dsp::detect::DetectSettings;
use crate::ui::waterfall::{DetectView, DisplayOptions, WaterfallState};
use crate::ui::theme;
use crate::worker::{PlaybackCommand, WorkerHandle, WorkerResult};

/// One row of the signals panel, already in the units shown on the axes.
struct SignalRow {
    title: String,
    detail: String,
    /// Something the reader should know about this detection, if anything.
    note: Option<String>,
    /// Band and time extent, for zooming to it.
    band: (f32, f32),
    span: (f32, f32),
}

/// Take a background thread's answer if it has one, letting go of the channel
/// as soon as it has spoken. `None` means it is still working — or that it
/// went away without answering, which is the same thing to act on.
fn take_answer<T>(slot: &mut Option<Receiver<T>>) -> Option<T> {
    let rx = slot.take()?;
    match rx.try_recv() {
        // Still working: keep waiting on it.
        Err(TryRecvError::Empty) => {
            *slot = Some(rx);
            None
        }
        Ok(answer) => Some(answer),
        // The thread went away without answering.
        Err(TryRecvError::Disconnected) => None,
    }
}

/// A file dialog's answer: `None` while the user is still browsing, and also
/// when they cancelled — either way there is nothing to act on.
fn take_dialog_answer(slot: &mut Option<Receiver<Option<PathBuf>>>) -> Option<PathBuf> {
    take_answer(slot).flatten()
}

/// Top-level application state.
pub struct RustrumApp {
    /// Handle to the background worker thread.
    worker: WorkerHandle,

    /// Toolbar UI state.
    toolbar: ToolbarState,

    /// Waterfall display state.
    waterfall: WaterfallState,

    /// Markers and the region being measured.
    markers: MarkerState,

    /// How hard the detector looks, and which channel is picked out.
    detect_settings: DetectSettings,
    selected_signal: Option<usize>,

    /// Active colormap instance.
    colormap: Box<dyn Colormap>,

    /// Parsed sample rate from the toolbar text field.
    sample_rate: f64,

    /// Parsed center frequency from the toolbar text field.
    center_freq: f64,

    /// Whether the theme has been applied.
    theme_applied: bool,

    /// Status message shown at the bottom.
    status_msg: String,

    /// Whether we're currently processing a file.
    processing: bool,

    /// Path of the currently loaded file (for reprocessing on config change).
    current_file: Option<PathBuf>,

    /// Bumped on every load so late re-analyses of the previous file are dropped.
    data_generation: u64,

    /// Set when the FFT size was fitted to the file, to say so in the status bar.
    auto_fft_note: Option<String>,

    /// Window length the data on screen was analyzed with. Not the toolbar's
    /// value: with auto-fitting on, a short capture is analyzed with less.
    base_fft: usize,

    /// Status text as of the last load, before any live suffix is appended.
    base_status: String,

    /// Preferences that outlive the session: where to open the file dialog.
    settings: Settings,

    /// A file dialog running on its own thread, and the answer when it comes.
    file_dialog: Option<Receiver<Option<PathBuf>>>,

    /// Whether the export dialog is up, and what it will write. The settings
    /// outlive each opening: an export is usually one of a series.
    export_open: bool,
    export_options: ExportOptions,
    /// Set once the size has been fitted to the view, which only happens the
    /// first time: after that the size is the user's.
    export_sized: bool,

    /// A save dialog running on its own thread, and the export being encoded
    /// and written on another. Neither touches the UI thread, because a
    /// blocking portal dialog and a 4K PNG encode are both long enough for the
    /// desktop to decide the window has hung.
    export_dialog: Option<Receiver<Option<PathBuf>>>,
    export_writer: Option<Receiver<Result<PathBuf, String>>>,
}

impl RustrumApp {
    pub fn new(_cc: &eframe::CreationContext<'_>) -> Self {
        Self::fresh()
    }

    /// The initial state, with no window behind it yet. Split out from
    /// [`Self::new`] so the panels can be exercised without one.
    fn fresh() -> Self {
        let toolbar = ToolbarState::default();
        Self {
            worker: WorkerHandle::spawn(),
            base_fft: toolbar.fft_size,
            toolbar,
            waterfall: WaterfallState::new(),
            markers: MarkerState::default(),
            detect_settings: DetectSettings::default(),
            selected_signal: None,
            colormap: colormap::default_colormap(),
            sample_rate: 2_400_000.0,
            center_freq: 915_000_000.0,
            theme_applied: false,
            status_msg: "Open an IQ file to begin".to_string(),
            processing: false,
            current_file: None,
            data_generation: 0,
            auto_fft_note: None,
            base_status: String::new(),
            settings: Settings::load(),
            file_dialog: None,
            export_open: false,
            export_options: ExportOptions::default(),
            export_sized: false,
            export_dialog: None,
            export_writer: None,
        }
    }

    /// Put up the native file dialog, off the UI thread.
    ///
    /// The dialog is modal and blocking, and a file picker stays open for as
    /// long as the user takes to find something. Run here, it stops the event
    /// loop for all of that time and the desktop puts an "application is not
    /// responding" notice over the top of it. On its own thread the window
    /// keeps drawing, and the answer is collected the frame it arrives.
    ///
    /// The IQ filter offers every extension the loader can make sense of, and
    /// the dialog starts in the directory the last capture came from — captures
    /// live together, and the next one is nearly always beside the last.
    fn open_file_dialog(&mut self, ctx: &egui::Context) {
        // One at a time; the button is still live behind the dialog.
        if self.file_dialog.is_some() {
            return;
        }
        let start_dir = self
            .settings
            .last_dir
            .clone()
            .filter(|d| d.is_dir());
        let (tx, rx) = bounded(1);
        let ctx = ctx.clone();

        let spawned = std::thread::Builder::new()
            .name("rustrum-file-dialog".to_string())
            .spawn(move || {
                let mut dialog = rfd::FileDialog::new()
                    .add_filter("IQ captures", &crate::source::format::iq_extensions())
                    .add_filter("All files", &["*"]);
                if let Some(dir) = start_dir {
                    dialog = dialog.set_directory(dir);
                }
                let _ = tx.send(dialog.pick_file());
                // The UI is idle while the dialog is up; wake it to collect.
                ctx.request_repaint();
            });

        match spawned {
            Ok(_) => self.file_dialog = Some(rx),
            Err(e) => {
                log::error!("could not open the file dialog: {e}");
                self.status_msg = format!("Could not open the file dialog: {e}");
            }
        }
    }

    /// Take the dialog's answer, once the user has given one.
    fn poll_file_dialog(&mut self) {
        if let Some(path) = take_dialog_answer(&mut self.file_dialog) {
            self.load_file(path);
        }
    }


    /// Put up the export dialog, fitting the size to the view the first time.
    ///
    /// Matching the window is the usual intent, but doubling it is what makes
    /// an export worth having: the figure is drawn again at that size rather
    /// than scaled up, so twice the window is twice the detail, not the same
    /// picture enlarged.
    fn open_export_dialog(&mut self) {
        if !self.export_sized {
            let (w, h) = self.waterfall.render_size();
            if w > 1 && h > 1 {
                self.export_options.width = w * 2;
                self.export_options.height = h * 2;
                self.export_sized = true;
            }
        }
        self.export_open = true;
    }

    /// A line naming the capture and the settings the picture was made with,
    /// so a figure in a report still says what it is a figure of.
    fn export_caption(&self) -> String {
        let name = self
            .current_file
            .as_deref()
            .and_then(|p| p.file_name())
            .map(|n| n.to_string_lossy().to_string())
            .unwrap_or_else(|| "unsaved capture".to_string());
        format!(
            "{name}   {} span at {}   FFT {}   {}",
            theme::format_frequency(self.sample_rate),
            theme::format_frequency(self.center_freq),
            self.waterfall.active_fft_size(),
            self.colormap.name(),
        )
    }

    /// Draw the export dialog. Returns true if the user asked to save.
    fn draw_export_dialog(&mut self, ctx: &egui::Context) -> bool {
        let mut save = false;
        let mut open = self.export_open;
        let has_data = self.waterfall.has_data();
        let (view_w, view_h) = self.waterfall.render_size();

        egui::Window::new("Export view")
            .open(&mut open)
            .collapsible(false)
            .resizable(false)
            .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
            .show(ctx, |ui| {
                let opts = &mut self.export_options;

                ui.horizontal(|ui| {
                    ui.label("Format:");
                    for format in ExportFormat::all() {
                        ui.selectable_value(&mut opts.format, *format, format.label());
                    }
                });
                ui.label(egui::RichText::new(opts.format.description()).weak());

                ui.add_space(6.0);
                ui.separator();
                ui.add_space(2.0);

                let is_data = opts.format.is_data();
                ui.horizontal(|ui| {
                    ui.label(if is_data { "Columns:" } else { "Width:" });
                    ui.add(
                        egui::DragValue::new(&mut opts.width)
                            .range(export::MIN_SIDE..=export::MAX_SIDE)
                            .speed(8.0),
                    );
                    ui.label(if is_data { "Rows:" } else { "Height:" });
                    ui.add(
                        egui::DragValue::new(&mut opts.height)
                            .range(export::MIN_SIDE..=export::MAX_SIDE)
                            .speed(8.0),
                    );
                });
                ui.horizontal(|ui| {
                    for (label, factor) in [("Match view", 1), ("2x view", 2), ("4x view", 4)] {
                        if ui
                            .button(label)
                            .on_hover_text(
                                "The figure is drawn again at this size, so a larger \
                                 export resolves more, not the same picture enlarged.",
                            )
                            .clicked()
                        {
                            opts.width = view_w * factor;
                            opts.height = view_h * factor;
                        }
                    }
                });

                let fitted = opts.clamped();
                let cells = fitted.width * fitted.height;
                let note = if is_data {
                    format!(
                        "{} x {} = {:.1}M cells",
                        fitted.width,
                        fitted.height,
                        cells as f64 / 1e6,
                    )
                } else {
                    format!(
                        "{} x {} = {:.1} megapixels",
                        fitted.width,
                        fitted.height,
                        cells as f64 / 1e6,
                    )
                };
                let note = if opts.is_oversized() {
                    format!("{note}  (cut down to what can be produced)")
                } else {
                    note
                };
                ui.label(egui::RichText::new(note).weak());

                ui.add_space(6.0);
                ui.separator();
                ui.add_space(2.0);

                // None of the drawing options mean anything for a file of
                // numbers, so they are shown greyed rather than hidden: the
                // dialog keeps its shape as the format changes.
                ui.add_enabled_ui(!is_data, |ui| {
                    ui.checkbox(&mut opts.annotated, "Axes, labels and colour scale")
                        .on_hover_text("Off, the file is the spectrogram and nothing else");
                    ui.add_enabled_ui(opts.annotated, |ui| {
                        ui.checkbox(&mut opts.strips, "PSD and power strips, as the view has them");
                        ui.checkbox(&mut opts.caption, "Caption naming the capture and settings");
                    });
                    ui.checkbox(&mut opts.grid, "Grid lines over the image");
                    ui.checkbox(&mut opts.overlays, "Detections, markers and the measured region");
                });

                ui.add_space(8.0);
                ui.horizontal(|ui| {
                    if ui
                        .add_enabled(has_data, egui::Button::new("Save..."))
                        .clicked()
                    {
                        save = true;
                    }
                    if ui.button("Cancel").clicked() {
                        self.export_open = false;
                    }
                    if !has_data {
                        ui.label(egui::RichText::new("Open a capture first").weak());
                    }
                });
            });

        // The window's own close button speaks through `open`; Cancel has
        // already cleared the flag.
        self.export_open &= open;
        save
    }

    /// Put up the save dialog, off the UI thread for the same reason the open
    /// dialog is: it is modal and blocks for as long as the user takes.
    fn open_export_save_dialog(&mut self, ctx: &egui::Context) {
        if self.export_dialog.is_some() {
            return;
        }
        let format = self.export_options.format;
        let name = export::suggested_name(self.current_file.as_deref(), format);
        // Exports usually go where the last one went, and only failing that
        // beside the capture.
        let start_dir = self
            .settings
            .last_export_dir
            .clone()
            .or_else(|| self.settings.last_dir.clone())
            .filter(|d| d.is_dir());

        let (tx, rx) = bounded(1);
        let ctx = ctx.clone();
        let spawned = std::thread::Builder::new()
            .name("rustrum-export-dialog".to_string())
            .spawn(move || {
                let mut dialog = rfd::FileDialog::new()
                    .add_filter(format.label(), &[format.extension()])
                    .set_file_name(name);
                if let Some(dir) = start_dir {
                    dialog = dialog.set_directory(dir);
                }
                let _ = tx.send(dialog.save_file());
                ctx.request_repaint();
            });

        match spawned {
            Ok(_) => self.export_dialog = Some(rx),
            Err(e) => {
                log::error!("could not open the save dialog: {e}");
                self.status_msg = format!("Could not open the save dialog: {e}");
            }
        }
    }

    /// Read the view out into a job. This is the part that needs the display
    /// and the font atlas, so it has to happen here on the UI thread.
    fn prepare_export(&mut self, ctx: &egui::Context) -> export::Job {
        let caption = self.export_caption();
        let opts = self.export_options.clone();
        let mut scene = export::Scene {
            waterfall: &mut self.waterfall,
            colormap: self.colormap.as_ref(),
            markers: &self.markers,
            sample_rate: self.sample_rate,
            center_freq: self.center_freq,
            psd: self.toolbar.psd_visible.then_some(self.toolbar.traces),
            power: self.toolbar.power_visible,
            detect: self.toolbar.signals_visible.then_some(DetectView {
                settings: self.detect_settings,
                selected: self.selected_signal,
            }),
            caption,
        };
        export::prepare(&mut scene, &opts, ctx)
    }

    /// Encode and write the job on a thread of its own: compressing a few tens
    /// of megapixels takes long enough to be felt as a freeze.
    fn start_export_write(&mut self, ctx: &egui::Context, path: PathBuf, job: export::Job) {
        let (tx, rx) = bounded(1);
        let repaint = ctx.clone();
        let spawned = std::thread::Builder::new()
            .name("rustrum-export".to_string())
            .spawn(move || {
                let result = export::finish(job, &path).map(|()| path);
                let _ = tx.send(result);
                repaint.request_repaint();
            });

        match spawned {
            Ok(_) => {
                self.export_writer = Some(rx);
                self.status_msg = "Writing the export...".to_string();
                self.base_status = String::new();
            }
            Err(e) => {
                log::error!("could not start the export: {e}");
                self.status_msg = format!("Could not start the export: {e}");
            }
        }
    }

    /// Collect whatever the save dialog and the writer have to say.
    fn poll_export(&mut self, ctx: &egui::Context) {
        if let Some(path) = take_dialog_answer(&mut self.export_dialog) {
            // A name typed over the suggestion can carry the wrong extension.
            let path = export::with_extension(path, self.export_options.format);
            let job = self.prepare_export(ctx);
            self.export_open = false;
            self.start_export_write(ctx, path, job);
        }

        if let Some(result) = take_answer(&mut self.export_writer) {
            self.status_msg = match result {
                Ok(path) => {
                    self.settings.remember_export(&path);
                    format!("Exported to {}", path.display())
                }
                Err(message) => {
                    log::error!("{message}");
                    format!("Export failed: {message}")
                }
            };
            // The status bar rewrites itself from the load each frame; this
            // has to survive that, so the baseline goes with it.
            self.base_status = String::new();
        }
    }

    /// Open a new file: pick up its metadata, size the FFT for it, and process.
    pub fn load_file(&mut self, path: PathBuf) {
        // Try SigMF metadata first
        if let Some(meta) = crate::source::sigmf::try_load_sigmf(&path) {
            self.toolbar.selected_format = meta.datatype;
            self.sample_rate = meta.sample_rate;
            self.toolbar.sample_rate_text = format!("{}", meta.sample_rate);
            if let Some(cf) = meta.center_frequency {
                self.center_freq = cf;
                self.toolbar.center_freq_text = format!("{}", cf);
            }
        } else if let Some(inferred_format) = crate::source::format::SampleFormat::from_path(&path) {
            // Auto-detect format from file extension / filename
            self.toolbar.selected_format = inferred_format;
        }

        self.parse_toolbar_values();
        self.markers.clear();
        self.selected_signal = None;
        self.settings.remember_file(&path);
        self.start_processing(path);
    }

    /// Shrink the FFT size if the window would be a large slice of the capture.
    ///
    /// Every column of the spectrogram is one window wide, so a window that is
    /// a sizeable fraction of the file smears the whole image: a 2048-point FFT
    /// over an 8.8k-sample capture yields 14 columns, each covering 23% of the
    /// display. Only ever lowers the chosen size, which stays as it is: the
    /// dropdown is the ceiling, not a value this fitting may overwrite — a
    /// short capture used to leave the setting lowered for every file opened
    /// after it.
    fn fitted_for_file(&mut self, path: &std::path::Path) -> usize {
        let chosen = self.toolbar.fft_size;
        if !self.toolbar.auto_fft {
            self.auto_fft_note = None;
            return chosen;
        }
        let Ok(meta) = std::fs::metadata(path) else {
            return chosen;
        };
        let bytes_per_sample = self.toolbar.selected_format.bytes_per_sample() as u64;
        if bytes_per_sample == 0 {
            return chosen;
        }
        let total_samples = meta.len() / bytes_per_sample;
        let fitted = fitted_fft_size(total_samples, chosen);

        self.auto_fft_note = (fitted != chosen)
            .then(|| format!("FFT set to {} for this capture length", fitted));
        fitted
    }

    /// Reprocess the current file (e.g. when FFT size or window changes).
    fn reprocess(&mut self) {
        if let Some(path) = self.current_file.clone() {
            self.start_processing(path);
        }
    }

    /// Hand the file to the worker with the current DSP settings.
    fn start_processing(&mut self, path: PathBuf) {
        let fft_size = self.fitted_for_file(&path);
        self.data_generation += 1;
        self.status_msg = format!(
            "Processing: {} ...",
            path.file_name().unwrap_or_default().to_string_lossy(),
        );
        self.processing = true;

        self.worker.send(PlaybackCommand::LoadAndProcess {
            path: path.clone(),
            format: self.toolbar.selected_format,
            sample_rate: self.sample_rate,
            fft_size,
            window: self.toolbar.window_fn,
            overlap: self.toolbar.overlap,
            generation: self.data_generation,
        });

        self.current_file = Some(path);
    }

    /// Dim the window and say what dropping will do, while a file is held
    /// over it.
    fn draw_drop_hint(&self, ctx: &egui::Context) {
        let painter = ctx.layer_painter(egui::LayerId::new(
            egui::Order::Foreground,
            egui::Id::new("drop_hint"),
        ));
        let screen = ctx.screen_rect();
        painter.rect_filled(screen, 0.0, egui::Color32::from_black_alpha(170));
        painter.text(
            screen.center(),
            egui::Align2::CENTER_CENTER,
            "Drop an IQ capture to open it",
            egui::FontId::proportional(22.0),
            egui::Color32::from_rgb(225, 232, 250),
        );
    }

    /// One display row per detected channel, in the units on the axes, plus
    /// how many frames were skipped as transients.
    fn signal_rows(&mut self, sample_rate: f64, center_freq: f64) -> (Vec<SignalRow>, usize) {
        let seconds = self.waterfall.total_seconds(sample_rate);
        let width = self.waterfall.render_width();
        let settings = self.detect_settings;
        let detections = self.waterfall.detections(width, &settings);
        let brief = detections.brief_detections;

        let rows = detections
            .channels
            .iter()
            .map(|c| {
                let center = center_freq + ((c.band_lo + c.band_hi) as f64 * 0.5 - 0.5) * sample_rate;
                let bandwidth = (c.band_hi - c.band_lo) as f64 * sample_rate;
                let title = format!(
                    "{}  {}",
                    theme::format_frequency(center),
                    theme::format_frequency(bandwidth),
                );

                let detail = if c.continuous {
                    format!("continuous · snr {:.0} dB", c.snr_db)
                } else {
                    let each = theme::format_time(c.mean_burst_x as f64 * seconds);
                    match c.interval_x {
                        Some(interval) => format!(
                            "{} bursts · {} each\nevery {} · {:.0}% duty",
                            c.burst_count,
                            each,
                            theme::format_time(interval as f64 * seconds),
                            c.duty * 100.0,
                        ),
                        None => format!(
                            "{} burst{} · {} each · snr {:.0} dB",
                            c.burst_count,
                            if c.burst_count == 1 { "" } else { "s" },
                            each,
                            c.snr_db,
                        ),
                    }
                };

                // A box its contents barely fill is the wrong shape for them:
                // a sweep or a hopper rather than a channel.
                let note = if c.spans_view {
                    Some("spans the view — keying transient?".to_string())
                } else if c.min_fill < 0.35 && !c.continuous {
                    Some(format!("fills {:.0}% of its box — sweeping?", c.min_fill * 100.0))
                } else {
                    None
                };

                let span = c.bursts.iter().fold((1.0_f32, 0.0_f32), |(lo, hi), b| {
                    (lo.min(b.x0), hi.max(b.x1))
                });

                SignalRow {
                    title,
                    detail,
                    note,
                    band: (c.band_lo, c.band_hi),
                    span,
                }
            })
            .collect();
        (rows, brief)
    }

    /// Parse numeric values from toolbar text fields.
    fn parse_toolbar_values(&mut self) {
        if let Ok(rate) = self.toolbar.sample_rate_text.parse::<f64>()
            && rate > 0.0
        {
            self.sample_rate = rate;
        }
        if let Ok(cf) = self.toolbar.center_freq_text.parse::<f64>() {
            self.center_freq = cf;
        }
    }
}

impl eframe::App for RustrumApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        if !self.theme_applied {
            theme::apply_theme(ctx);
            self.theme_applied = true;
        }

        self.poll_file_dialog();
        self.poll_export(ctx);

        // Check for results from the worker
        while let Ok(result) = self.worker.result_rx.try_recv() {
            match result {
                // A pass whose file or settings have since been replaced would
                // be laid out against the wrong hop and window.
                WorkerResult::File(file) if file.generation == self.data_generation => {
                    let num_frames = file.frames.frames();
                    self.base_fft = file.fft_size;
                    self.waterfall.load_frames(file.frames, file.hop);
                    self.processing = false;
                    self.status_msg = format!(
                        "{} frames | {} samples | {} | processed in {}ms",
                        num_frames,
                        file.total_samples,
                        theme::format_duration(file.total_samples, self.sample_rate),
                        file.processing_time_ms,
                    );
                    if let Some(note) = &self.auto_fft_note {
                        self.status_msg = format!("{} | {}", self.status_msg, note);
                    }
                    self.base_status = self.status_msg.clone();

                    // Nothing came back: a capture shorter than one window has
                    // no spectrogram, and "0 frames" on its own reads like a
                    // failure of the program rather than of the file.
                    if num_frames == 0 {
                        self.status_msg = format!(
                            "{} samples is less than one {}-point window — nothing to analyze. \
                             Check the sample format.",
                            file.total_samples, file.fft_size,
                        );
                        self.base_status = String::new();
                    }
                }
                WorkerResult::File(_) => {}
                // Say so, rather than leaving the spinner turning for ever.
                WorkerResult::Failed(failed) if failed.generation == self.data_generation => {
                    self.processing = false;
                    self.status_msg = format!(
                        "Could not read {}: {}",
                        failed.path.file_name().unwrap_or_default().to_string_lossy(),
                        failed.message,
                    );
                    self.base_status = String::new();
                }
                WorkerResult::Failed(_) => {}
                // Drop re-analyses that belong to a file we've since replaced.
                WorkerResult::Range(range) if range.generation == self.data_generation => {
                    self.waterfall
                        .set_detail(
                            range.frames,
                            range.start_sample,
                            range.hop,
                            range.decim,
                            range.freq_center,
                        );
                }
                WorkerResult::Range(_) => {}
            }
        }

        // If processing, request repaints to catch the result
        if self.processing {
            ctx.request_repaint();
        }

        self.waterfall.auto_fft = self.toolbar.auto_fft;

        // Say what the display is resolving when the zoom has changed it: a
        // shorter window, a decimated band, or both.
        if self.waterfall.has_data() && !self.base_status.is_empty() {
            let active = self.waterfall.active_fft_size();
            let decim = self.waterfall.active_decim();
            let rbw = self.waterfall.active_bin_width() * self.sample_rate;
            self.status_msg = if active != self.base_fft || decim > 1 {
                let zoom = if decim > 1 {
                    format!(" x{decim} zoom")
                } else {
                    String::new()
                };
                format!(
                    "{} | FFT {}{} at this zoom, RBW {}",
                    self.base_status,
                    active,
                    zoom,
                    theme::format_frequency(rbw),
                )
            } else {
                self.base_status.clone()
            };
        }

        // ── Files dropped on the window ──────────────────────────────
        // Only the first: opening several captures at once would just be the
        // last one winning, with a pass over each of the others wasted first.
        if let Some(path) = ctx.input(|i| {
            i.raw.dropped_files.iter().find_map(|f| f.path.clone())
        }) {
            self.load_file(path);
        }
        if ctx.input(|i| !i.raw.hovered_files.is_empty()) {
            self.draw_drop_hint(ctx);
        }

        // Shortcuts, unless a text field has the keyboard.
        if !ctx.wants_keyboard_input() {
            let key = |k| ctx.input(|i| i.key_pressed(k));
            if key(egui::Key::G) {
                self.waterfall.show_grid = !self.waterfall.show_grid;
            }
            if key(egui::Key::P) {
                self.toolbar.psd_visible = !self.toolbar.psd_visible;
            }
            if key(egui::Key::T) {
                self.toolbar.power_visible = !self.toolbar.power_visible;
            }
            if key(egui::Key::D) {
                self.toolbar.signals_visible = !self.toolbar.signals_visible;
            }
            if key(egui::Key::E) {
                self.open_export_dialog();
            }
            if key(egui::Key::Escape) || key(egui::Key::Delete) {
                self.markers.clear();
                self.selected_signal = None;
            }
            // Zoom to the measured region, which is usually what you selected
            // it to look at.
            if key(egui::Key::Z)
                && let Some(sel) = self.markers.selection
            {
                self.waterfall.zoom_to(sel.x0, sel.x1, sel.band_lo, sel.band_hi);
            }
        }

        // Collect deferred actions
        let mut wants_open_file = false;
        let mut wants_export = false;
        let mut wants_dsp_change = false;
        let mut wants_axes_change = false;
        let mut wants_colormap_change = false;

        // ── Top toolbar ──────────────────────────────────────────────
        egui::TopBottomPanel::top("toolbar").show(ctx, |ui| {
            let actions = toolbar::draw_toolbar(ui, &mut self.toolbar);
            wants_open_file = actions.open_file;
            wants_export = actions.export;
            wants_dsp_change = actions.dsp_changed;
            wants_axes_change = actions.axes_changed;
            wants_colormap_change = actions.colormap_changed;
        });

        // ── Bottom status bar ────────────────────────────────────────
        egui::TopBottomPanel::bottom("statusbar").show(ctx, |ui| {
            ui.horizontal(|ui| {
                // Controls first: the status text then truncates into whatever
                // room is left instead of running underneath them.
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    // Levels are dBFS: 0 dB is a full-scale complex sinusoid.
                    ui.add(egui::DragValue::new(&mut self.waterfall.ceiling_db)
                        .range(-200.0..=30.0)
                        .suffix(" dB")
                        .speed(0.5));
                    ui.label("Ceil:");

                    ui.add(egui::DragValue::new(&mut self.waterfall.floor_db)
                        .range(-200.0..=30.0)
                        .suffix(" dB")
                        .speed(0.5));
                    ui.label("Floor:");

                    // Keep a usable span; dragging one past the other otherwise
                    // collapses the whole image to a single color.
                    if self.waterfall.ceiling_db < self.waterfall.floor_db + 1.0 {
                        self.waterfall.ceiling_db = self.waterfall.floor_db + 1.0;
                    }

                    if ui.button("Auto").on_hover_text("Fit the dB range to the data").clicked() {
                        self.waterfall.auto_range();
                    }

                    ui.add(egui::Slider::new(&mut self.waterfall.gamma, 0.4..=3.0)
                        .logarithmic(true)
                        .fixed_decimals(2))
                        .on_hover_text("Contrast: < 1 lifts weak signals, > 1 darkens the noise floor");
                    ui.label("Contrast:");

                    if ui.button("Reset Zoom").clicked() {
                        self.waterfall.reset_view();
                    }

                    ui.checkbox(&mut self.waterfall.show_grid, "Grid")
                        .on_hover_text("Show axis grid lines over the spectrogram (G)");

                    ui.with_layout(egui::Layout::left_to_right(egui::Align::Center), |ui| {
                        ui.add(egui::Label::new(&self.status_msg).truncate())
                            .on_hover_text(&self.status_msg);
                    });
                });
            });
        });

        // ── Signals panel ────────────────────────────────────────────
        // Built from an owned snapshot so the panel can adjust the settings
        // and the selection while it draws, without holding the display's
        // cache open across the closure.
        if self.toolbar.signals_visible {
            let (rows, brief) = self.signal_rows(self.sample_rate, self.center_freq);
            let mut clicked = None;

            egui::SidePanel::right("signals")
                .min_width(196.0)
                .default_width(212.0)
                .show(ctx, |ui| {
                    ui.add_space(4.0);
                    ui.horizontal(|ui| {
                        ui.strong("Signals");
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            ui.label(
                                egui::RichText::new(match rows.len() {
                                    0 => "none".to_string(),
                                    1 => "1 channel".to_string(),
                                    n => format!("{n} channels"),
                                })
                                .weak(),
                            );
                        });
                    });
                    ui.separator();

                    let settings = &mut self.detect_settings;
                    ui.add(
                        egui::Slider::new(&mut settings.threshold_db, 3.0..=30.0)
                            .text("above floor")
                            .suffix(" dB"),
                    )
                    .on_hover_text("How far a cell must stand above its bin's noise floor");
                    ui.add(
                        egui::Slider::new(&mut settings.bridge_frames, 0..=20).text("bridge"),
                    )
                    .on_hover_text("Frames of silence bridged before a burst counts as ended");
                    ui.add(
                        egui::Slider::new(&mut settings.min_cells, 4..=400)
                            .logarithmic(true)
                            .text("min area"),
                    )
                    .on_hover_text("Smallest detection kept, in cells");
                    ui.add(egui::Slider::new(&mut settings.min_frames, 1..=64).text("min frames"))
                        .on_hover_text(
                            "Shortest detection kept. Keying a transmitter puts a broadband \
                             click into the capture; only its length tells it from a signal.",
                        );

                    ui.separator();
                    if rows.is_empty() {
                        ui.add_space(6.0);
                        ui.label(
                            egui::RichText::new("Nothing stands above the floor here. Lower the threshold, or zoom to where the signal is.")
                                .weak()
                                .size(11.0),
                        );
                        return;
                    }

                    if brief > 0 {
                        ui.label(
                            egui::RichText::new(format!(
                                "{brief} detections too brief to list"
                            ))
                            .size(10.0)
                            .weak(),
                        );
                        ui.add_space(2.0);
                    }

                    egui::ScrollArea::vertical().show(ui, |ui| {
                        for (i, row) in rows.iter().enumerate() {
                            let selected = self.selected_signal == Some(i);
                            let text = egui::RichText::new(format!("{}\n{}", row.title, row.detail))
                                .monospace()
                                .size(11.0);
                            if ui.add(egui::SelectableLabel::new(selected, text)).clicked() {
                                clicked = Some(i);
                            }
                            if let Some(note) = &row.note {
                                ui.label(
                                    egui::RichText::new(note)
                                        .size(10.0)
                                        .color(egui::Color32::from_rgb(232, 163, 61)),
                                );
                            }
                            ui.add_space(2.0);
                        }
                    });
                });

            if let Some(i) = clicked {
                // Clicking the selected row again lets go of it.
                if self.selected_signal == Some(i) {
                    self.selected_signal = None;
                } else {
                    self.selected_signal = Some(i);
                    let row = &rows[i];
                    let margin = (row.band.1 - row.band.0).max(1e-5) * 0.6;
                    let time_margin = (row.span.1 - row.span.0).max(1e-5) * 0.1;
                    self.waterfall.zoom_to(
                        row.span.0 - time_margin,
                        row.span.1 + time_margin,
                        row.band.0 - margin,
                        row.band.1 + margin,
                    );
                }
            }
        }

        // ── Central panel: full-window waterfall ─────────────────────
        let sample_rate = self.sample_rate;
        let center_freq = self.center_freq;

        egui::CentralPanel::default().show(ctx, |ui| {
            if self.processing {
                ui.centered_and_justified(|ui| {
                    ui.spinner();
                });
            } else {
                self.waterfall.draw(
                    ui,
                    self.colormap.as_ref(),
                    &DisplayOptions {
                        sample_rate,
                        center_freq,
                        psd: self.toolbar.psd_visible.then_some(self.toolbar.traces),
                        power: self.toolbar.power_visible,
                        detect: self.toolbar.signals_visible.then_some(DetectView {
                            settings: self.detect_settings,
                            selected: self.selected_signal,
                        }),
                    },
                    &mut self.markers,
                );
            }
        });

        // ── Export dialog ────────────────────────────────────────────
        // Drawn last so it floats over the display rather than taking room
        // from it, and only while the save dialog is not already up.
        if self.export_open && self.draw_export_dialog(ctx) && self.export_dialog.is_none() {
            self.open_export_save_dialog(ctx);
        }

        // ── Re-analyze the visible range when zoomed past the base data ──
        if let Some(request) = self.waterfall.take_detail_request()
            && let Some(path) = self.current_file.clone()
        {
            {
                self.worker.send(PlaybackCommand::ProcessRange {
                    path,
                    format: self.toolbar.selected_format,
                    fft_size: request.fft_size,
                    window: self.toolbar.window_fn,
                    start_sample: request.start_sample,
                    sample_count: request.sample_count,
                    hop: request.hop,
                    decim: request.decim,
                    freq_center: request.freq_center(),
                    generation: self.data_generation,
                });
                ctx.request_repaint();
            }
        }

        // ── Apply deferred actions ───────────────────────────────────

        if wants_open_file {
            self.open_file_dialog(ctx);
        }

        if wants_export {
            self.open_export_dialog();
        }

        if wants_dsp_change {
            self.parse_toolbar_values();
            self.reprocess();
        } else if wants_axes_change {
            // Nothing to re-analyze: the numbers only name the axes. The
            // measurement readout is in hertz, though, so it has to be retaken.
            self.parse_toolbar_values();
            self.markers.invalidate_stats();
        }

        if wants_colormap_change {
            let colormaps = colormap::all_colormaps();
            if self.toolbar.selected_colormap_idx < colormaps.len() {
                self.colormap = colormap::all_colormaps()
                    .into_iter()
                    .nth(self.toolbar.selected_colormap_idx)
                    .unwrap_or_else(colormap::default_colormap);
                self.waterfall.mark_dirty();
            }
        }
    }
}


#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    use crate::dsp::window::WindowFunction;
    use crate::source::format::SampleFormat;

    use crate::ui::waterfall::WaterfallState;
    use crate::worker::{PlaybackCommand, WorkerHandle, WorkerResult};

    const FS: f64 = 2_400_000.0;

    /// A screen for the dialog to be laid out against.
    fn screen() -> egui::RawInput {
        egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::pos2(0.0, 0.0),
                egui::vec2(1200.0, 800.0),
            )),
            ..Default::default()
        }
    }

    #[test]
    fn the_export_dialog_lays_out_for_every_format_and_reports_what_it_will_produce() {
        let ctx = egui::Context::default();
        let mut app = RustrumApp::fresh();
        app.export_open = true;
        // A slipped digit in both boxes: the dialog has to say what will
        // really be written rather than accept an impossible size.
        app.export_options.width = 99_999;
        app.export_options.height = 99_999;

        for format in ExportFormat::all() {
            app.export_options.format = *format;
            // Both states of the switch that hides half the dialog.
            for annotated in [true, false] {
                app.export_options.annotated = annotated;
                let mut asked_to_save = false;
                let _ = ctx.run(screen(), |ctx| {
                    asked_to_save = app.draw_export_dialog(ctx);
                });
                assert!(!asked_to_save, "nothing was clicked, so nothing should be saved");
                assert!(app.export_open, "the dialog closed itself for {}", format.label());
            }
        }

        assert!(app.export_options.is_oversized());
        let fitted = app.export_options.clamped();
        assert!(fitted.width * fitted.height <= export::MAX_PIXELS);
    }

    #[test]
    fn an_export_prepared_from_the_live_view_writes_the_file_it_was_pointed_at() {
        use crate::dsp::spectrum::Spectrogram;

        let ctx = egui::Context::default();
        // The font atlas only has glyphs in it once a pass has run, and the
        // export draws its labels out of that atlas.
        let _ = ctx.run(screen(), |_| {});

        let mut app = RustrumApp::fresh();
        let rows: Vec<Vec<f32>> = (0..200)
            .map(|_| (0..64).map(|b| if b == 20 { -5.0 } else { -90.0 }).collect())
            .collect();
        app.waterfall.load_frames(Spectrogram::from_rows(rows), 128);

        let dir = std::env::temp_dir();
        for (format, typed) in [
            (ExportFormat::Png, "rustrum_export_probe.png"),
            (ExportFormat::Svg, "rustrum_export_probe.svg"),
            // Named with the wrong extension, as typing over the suggestion
            // in the save dialog does.
            (ExportFormat::Csv, "rustrum_export_probe.png"),
        ] {
            app.export_options = ExportOptions {
                format,
                width: 320,
                height: 200,
                ..ExportOptions::default()
            };
            let job = app.prepare_export(&ctx);
            let path = export::with_extension(dir.join(typed), format);
            assert_eq!(path.extension().unwrap(), format.extension());

            export::finish(job, &path).expect("the export should write");
            let written = std::fs::metadata(&path).expect("no file was written").len();
            assert!(written > 0, "{} came out empty", format.label());

            let _ = std::fs::remove_file(&path);
        }
    }

    #[test]
    fn the_file_dialog_is_waited_on_without_blocking() {
        // The dialog runs on its own thread precisely so the UI thread never
        // waits on the user: every state it can be in has to be answered
        // immediately, and the channel let go of as soon as it has spoken.
        let (tx, rx) = bounded::<Option<PathBuf>>(1);
        let mut slot = Some(rx);

        assert_eq!(take_dialog_answer(&mut slot), None, "an open dialog is not an answer");
        assert!(slot.is_some(), "the dialog was dropped while still open");

        let path = PathBuf::from("/tmp/rustrum_picked.cf32");
        tx.send(Some(path.clone())).unwrap();
        assert_eq!(take_dialog_answer(&mut slot), Some(path));
        assert!(slot.is_none(), "the finished dialog was not let go of");

        // Cancelled: nothing to open, and nothing left to wait on.
        let (tx, rx) = bounded::<Option<PathBuf>>(1);
        tx.send(None).unwrap();
        let mut slot = Some(rx);
        assert_eq!(take_dialog_answer(&mut slot), None);
        assert!(slot.is_none());

        // The thread died without answering.
        let (tx, rx) = bounded::<Option<PathBuf>>(1);
        drop(tx);
        let mut slot = Some(rx);
        assert_eq!(take_dialog_answer(&mut slot), None);
        assert!(slot.is_none(), "a dead dialog would never be reopened");
    }

    /// Two tones `spacing_hz` apart, written as a little-endian cf32 capture.
    fn two_tone_capture(name: &str, samples: usize, freq_hz: f64, spacing_hz: f64) -> PathBuf {
        let path = std::env::temp_dir().join(name);
        let mut out = std::io::BufWriter::new(std::fs::File::create(&path).unwrap());
        for n in 0..samples {
            let t = n as f64 / FS;
            let mut re = 0.0_f64;
            let mut im = 0.0_f64;
            for f in [freq_hz, freq_hz + spacing_hz] {
                let phase = std::f64::consts::TAU * f * t;
                re += 0.25 * phase.cos();
                im += 0.25 * phase.sin();
            }
            out.write_all(&(re as f32).to_le_bytes()).unwrap();
            out.write_all(&(im as f32).to_le_bytes()).unwrap();
        }
        out.flush().unwrap();
        path
    }

    fn peak_count(trace: &[f32]) -> usize {
        let max = trace.iter().cloned().fold(f32::MIN, f32::max);
        (1..trace.len() - 1)
            .filter(|&i| trace[i] >= max - 6.0 && trace[i] >= trace[i - 1] && trace[i] > trace[i + 1])
            .count()
    }

    /// The whole path a frequency zoom takes: the display works out what it
    /// needs, the worker analyzes that band, and the answer goes back on screen
    /// where the view can read it.
    #[test]
    fn zooming_into_a_band_resolves_what_the_first_pass_could_not() {
        let fft_size = 2048;
        let tone_hz = -600_000.0;
        let spacing_hz = 400.0; // a third of a bin at the base FFT size
        let path = two_tone_capture("rustrum_app_zoom.cf32", 300_000, tone_hz, spacing_hz);

        let worker = WorkerHandle::spawn();
        worker.send(PlaybackCommand::LoadAndProcess {
            path: path.clone(),
            format: SampleFormat::Fc32,
            sample_rate: FS,
            fft_size,
            window: WindowFunction::Hann,
            overlap: 0.75,
            generation: 1,
        });
        let WorkerResult::File(file) = worker.result_rx.recv().unwrap() else {
            panic!("expected the whole-file pass first");
        };

        let mut w = WaterfallState::new();
        assert_eq!(file.hop, fft_size / 4, "the worker should report the hop it used");
        w.load_frames(file.frames, file.hop);

        // Zoom to 50 kHz around the tones, the whole capture in time.
        let band = 0.5 + tone_hz / FS;
        let half = 50_000.0 / FS / 2.0;
        w.zoom_to(0.0, 1.0, (band - half) as f32, (band + half) as f32);

        // At the base resolution the pair is a single carrier.
        let (lo, hi) = w.visible_band();
        let (base_trace, _) = w.region_trace(0.0, 1.0, lo, hi).unwrap();
        assert_eq!(peak_count(&base_trace), 1, "base pass should see one carrier");

        // Drawing the zoomed view is what asks for the band, once the view has
        // stopped moving — exactly as the running app does it.
        let ctx = egui::Context::default();
        let cmap = colormap::default_colormap();
        let mut markers = MarkerState::default();
        let input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::pos2(0.0, 0.0),
                egui::vec2(320.0, 800.0),
            )),
            ..Default::default()
        };
        let mut frame = |w: &mut WaterfallState| {
            let _ = ctx.run(input.clone(), |ctx| {
                egui::CentralPanel::default().show(ctx, |ui| {
                    w.draw(
                        ui,
                        cmap.as_ref(),
                        &DisplayOptions {
                            sample_rate: FS,
                            center_freq: 915e6,
                            psd: None,
                            power: false,
                            detect: None,
                        },
                        &mut markers,
                    );
                });
            });
        };
        frame(&mut w);
        std::thread::sleep(std::time::Duration::from_millis(150));
        frame(&mut w);

        let request = w.take_detail_request().expect("a frequency zoom should ask for detail");
        assert!(request.decim > 1, "no decimation planned for a 50 kHz view");

        worker.send(PlaybackCommand::ProcessRange {
            path: path.clone(),
            format: SampleFormat::Fc32,
            fft_size: request.fft_size,
            window: WindowFunction::Hann,
            start_sample: request.start_sample,
            sample_count: request.sample_count,
            hop: request.hop,
            decim: request.decim,
            freq_center: request.freq_center(),
            generation: 0,
        });
        let WorkerResult::Range(range) = worker.result_rx.recv().unwrap() else {
            panic!("expected a re-analysis");
        };
        w.set_detail(range.frames, range.start_sample, range.hop, range.decim, range.freq_center);
        // Draw again so the image, and the resolution the status bar reports,
        // come from the new layer.
        frame(&mut w);

        // The bin width on screen must now be fine enough to separate them,
        // and the trace must actually show two peaks.
        let rbw = w.active_bin_width() * FS;
        let (trace, _) = w.region_trace(0.0, 1.0, lo, hi).unwrap();
        assert!(
            peak_count(&trace) == 2,
            "{} peaks at {rbw:.1} Hz resolution, wanted 2",
            peak_count(&trace),
        );
        assert!(rbw < spacing_hz / 2.0, "resolution bandwidth {rbw:.1} Hz is too coarse");

        let _ = std::fs::remove_file(&path);
    }
}
