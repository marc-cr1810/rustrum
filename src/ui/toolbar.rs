use eframe::egui;

use crate::colormap;
use crate::dsp::fft::FFT_SIZES;
use crate::dsp::window::WindowFunction;
use crate::source::format::SampleFormat;
use crate::ui::psd::TraceVisibility;

/// State for the toolbar panel.
pub struct ToolbarState {
    pub selected_format: SampleFormat,
    pub sample_rate_text: String,
    pub center_freq_text: String,
    pub fft_size: usize,
    /// Fit the FFT size to the capture on open and to the span when zoomed in.
    /// The `fft_size` above then acts as the ceiling rather than a fixed value.
    pub auto_fft: bool,
    pub overlap: f32,
    pub window_fn: WindowFunction,
    pub selected_colormap_idx: usize,
    pub colormap_names: Vec<String>,
    /// Show the PSD strip beside the spectrogram.
    pub psd_visible: bool,
    /// Show the power-over-time strip below it.
    pub power_visible: bool,
    /// Show the detected-signals panel.
    pub signals_visible: bool,
    /// Which traces that strip draws.
    pub traces: TraceVisibility,
}

impl Default for ToolbarState {
    fn default() -> Self {
        let colormaps = colormap::all_colormaps();
        let names: Vec<String> = colormaps.iter().map(|c| c.name().to_string()).collect();
        Self {
            selected_format: SampleFormat::Fc32,
            sample_rate_text: "2400000".to_string(),
            center_freq_text: "915000000".to_string(),
            fft_size: 2048,
            auto_fft: true,
            overlap: 0.75,
            window_fn: WindowFunction::Hann,
            selected_colormap_idx: colormap::DEFAULT_COLORMAP_IDX,
            colormap_names: names,
            psd_visible: true,
            power_visible: true,
            signals_visible: false,
            traces: TraceVisibility::default(),
        }
    }
}

/// Describes changes the toolbar made that the app needs to act on.
#[derive(Default)]
pub struct ToolbarActions {
    pub open_file: bool,
    /// Put up the export dialog for whatever is on screen.
    pub export: bool,
    /// Something the analysis depends on changed: the file has to be re-run.
    pub dsp_changed: bool,
    /// Only the axis labels and readouts changed. The sample rate and centre
    /// frequency do not enter the analysis at all, so re-running the file for
    /// them would spend a pass over a capture to relabel an axis.
    pub axes_changed: bool,
    pub colormap_changed: bool,
}

/// Draw the toolbar and return any actions triggered.
pub fn draw_toolbar(ui: &mut egui::Ui, state: &mut ToolbarState) -> ToolbarActions {
    let mut actions = ToolbarActions::default();

    ui.horizontal_wrapped(|ui| {
        // ── File open button ─────────────────────────────
        if ui.button("📁 Open").clicked() {
            actions.open_file = true;
        }
        if ui
            .button("Export")
            .on_hover_text("Write the view out as a PNG, an SVG or a CSV of its values (E)")
            .clicked()
        {
            actions.export = true;
        }

        ui.separator();

        // ── Sample format ────────────────────────────────
        ui.label("Format:");
        let format_label = state.selected_format.label();
        let prev_format = state.selected_format;
        egui::ComboBox::from_id_salt("format_combo")
            .selected_text(format_label)
            .width(60.0)
            .show_ui(ui, |ui| {
                for fmt in SampleFormat::all() {
                    ui.selectable_value(&mut state.selected_format, *fmt, fmt.label());
                }
            });
        // How the bytes are decoded is the one setting that changes everything
        // downstream, and picking it by hand is the whole point of the
        // dropdown: it used to be read only on the next unrelated change.
        if state.selected_format != prev_format {
            actions.dsp_changed = true;
        }

        // ── Sample rate ──────────────────────────────────
        ui.label("Rate:");
        let rate_response = ui.add(
            egui::TextEdit::singleline(&mut state.sample_rate_text)
                .desired_width(80.0)
                .hint_text("Hz"),
        );
        if rate_response.changed() {
            actions.axes_changed = true;
        }

        // ── Center frequency ─────────────────────────────
        ui.label("Center:");
        let center_response = ui.add(
            egui::TextEdit::singleline(&mut state.center_freq_text)
                .desired_width(100.0)
                .hint_text("Hz"),
        );
        if center_response.changed() {
            actions.axes_changed = true;
        }

        ui.separator();

        // ── FFT size ─────────────────────────────────────
        ui.label("FFT:");
        let fft_label = format!("{}", state.fft_size);
        let prev_fft = state.fft_size;
        egui::ComboBox::from_id_salt("fft_combo")
            .selected_text(&fft_label)
            .width(60.0)
            .show_ui(ui, |ui| {
                for &size in FFT_SIZES {
                    ui.selectable_value(&mut state.fft_size, size, format!("{}", size));
                }
            });
        if state.fft_size != prev_fft {
            actions.dsp_changed = true;
        }

        let prev_auto = state.auto_fft;
        ui.checkbox(&mut state.auto_fft, "auto").on_hover_text(
            "Shrink the FFT to suit the capture length, and again when zoomed in: \
             a shorter window sharpens time at the cost of frequency resolution. \
             The size above is the ceiling.",
        );
        if state.auto_fft != prev_auto {
            actions.dsp_changed = true;
        }

        // ── Overlap ──────────────────────────────────────
        ui.label("Overlap:");
        let prev_overlap = state.overlap;
        let overlap_label = format!("{:.0}%", state.overlap * 100.0);
        egui::ComboBox::from_id_salt("overlap_combo")
            .selected_text(&overlap_label)
            .width(60.0)
            .show_ui(ui, |ui| {
                ui.selectable_value(&mut state.overlap, 0.0, "0%");
                ui.selectable_value(&mut state.overlap, 0.50, "50%");
                ui.selectable_value(&mut state.overlap, 0.75, "75%");
                ui.selectable_value(&mut state.overlap, 0.875, "87.5%");
                ui.selectable_value(&mut state.overlap, 0.9375, "93.75%");
            });
        if (state.overlap - prev_overlap).abs() > 0.001 {
            actions.dsp_changed = true;
        }

        // ── Window function ──────────────────────────────
        ui.label("Window:");
        let prev_win = state.window_fn;
        egui::ComboBox::from_id_salt("window_combo")
            .selected_text(state.window_fn.label())
            .width(90.0)
            .show_ui(ui, |ui| {
                for wf in WindowFunction::all() {
                    ui.selectable_value(&mut state.window_fn, *wf, wf.label());
                }
            });
        if state.window_fn != prev_win {
            actions.dsp_changed = true;
        }

        ui.separator();

        // ── Colormap ─────────────────────────────────────
        ui.label("Colormap:");
        let prev_cmap = state.selected_colormap_idx;
        let cmap_name = state
            .colormap_names
            .get(state.selected_colormap_idx)
            .cloned()
            .unwrap_or_default();
        egui::ComboBox::from_id_salt("cmap_combo")
            .selected_text(&cmap_name)
            .width(80.0)
            .show_ui(ui, |ui| {
                for (i, name) in state.colormap_names.iter().enumerate() {
                    ui.selectable_value(&mut state.selected_colormap_idx, i, name);
                }
            });
        if state.selected_colormap_idx != prev_cmap {
            actions.colormap_changed = true;
        }

        ui.separator();

        // ── PSD strip ────────────────────────────────────────────
        ui.checkbox(&mut state.psd_visible, "PSD")
            .on_hover_text("Spectrum traces beside the waterfall, sharing its frequency axis (P)");
        ui.checkbox(&mut state.signals_visible, "Signals")
            .on_hover_text("Find bursts and list them by channel (D)");
        ui.checkbox(&mut state.power_visible, "Power")
            .on_hover_text("Power in the visible band over time, under the waterfall (T)");
        ui.add_enabled_ui(state.psd_visible, |ui| {
            ui.menu_button("Traces", |ui| {
                ui.checkbox(&mut state.traces.avg, "Average over view");
                ui.checkbox(&mut state.traces.max, "Peak hold over view");
                ui.checkbox(&mut state.traces.cursor, "Spectrum at cursor");
            });
        });
    });

    actions
}
