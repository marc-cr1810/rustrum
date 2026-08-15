use eframe::egui;

/// Apply the Rustrum dark theme.
pub fn apply_theme(ctx: &egui::Context) {
    let mut style = (*ctx.style()).clone();

    // Dark base with blue-purple accent
    let mut visuals = egui::Visuals::dark();

    // Darker background for the main panels
    visuals.panel_fill = egui::Color32::from_rgb(18, 18, 24);
    visuals.window_fill = egui::Color32::from_rgb(24, 24, 32);
    visuals.extreme_bg_color = egui::Color32::from_rgb(10, 10, 16);
    visuals.faint_bg_color = egui::Color32::from_rgb(28, 28, 38);

    // Accent color (cool blue)
    let accent = egui::Color32::from_rgb(80, 140, 220);
    visuals.selection.bg_fill = accent.gamma_multiply(0.4);
    visuals.selection.stroke = egui::Stroke::new(1.0_f32, accent);
    visuals.hyperlink_color = accent;

    // Widget styling
    visuals.widgets.noninteractive.bg_fill = egui::Color32::from_rgb(30, 30, 40);
    visuals.widgets.inactive.bg_fill = egui::Color32::from_rgb(38, 38, 50);
    visuals.widgets.hovered.bg_fill = egui::Color32::from_rgb(50, 50, 68);
    visuals.widgets.active.bg_fill = accent.gamma_multiply(0.3);

    style.visuals = visuals;

    // Tighter spacing
    style.spacing.item_spacing = egui::vec2(6.0, 4.0);
    style.spacing.button_padding = egui::vec2(8.0, 3.0);

    ctx.set_style(style);
}

/// Format a frequency in Hz with appropriate SI prefix.
#[allow(dead_code)]
pub fn format_frequency(hz: f64) -> String {
    let abs = hz.abs();
    if abs >= 1e9 {
        format!("{:.3} GHz", hz / 1e9)
    } else if abs >= 1e6 {
        format!("{:.3} MHz", hz / 1e6)
    } else if abs >= 1e3 {
        format!("{:.3} kHz", hz / 1e3)
    } else {
        format!("{:.1} Hz", hz)
    }
}

/// Format a time in seconds with an appropriate SI prefix.
pub fn format_time(t: f64) -> String {
    let abs = t.abs();
    if abs >= 1.0 {
        format!("{:.3}s", t)
    } else if abs >= 0.001 {
        format!("{:.3}ms", t * 1e3)
    } else if abs >= 0.000_001 {
        format!("{:.3}\u{00b5}s", t * 1e6)
    } else if abs > 0.0 {
        format!("{:.1}ns", t * 1e9)
    } else {
        "0s".to_string()
    }
}

/// Format a sample count as a duration string given a sample rate.
pub fn format_duration(samples: u64, sample_rate: f64) -> String {
    if sample_rate <= 0.0 {
        return "—".to_string();
    }
    let secs = samples as f64 / sample_rate;
    if secs >= 60.0 {
        let mins = (secs / 60.0).floor() as u64;
        let rem = secs - mins as f64 * 60.0;
        format!("{}m {:.1}s", mins, rem)
    } else {
        format!("{:.3}s", secs)
    }
}

/// Choose a "nice" tick spacing given a range and desired number of ticks.
pub fn nice_tick_spacing(range: f64, target_ticks: usize) -> f64 {
    if target_ticks == 0 || range <= 0.0 {
        return range;
    }
    let rough = range / target_ticks as f64;
    let magnitude = 10.0_f64.powf(rough.log10().floor());
    let residual = rough / magnitude;

    let nice = if residual <= 1.5 {
        1.0
    } else if residual <= 3.5 {
        2.0
    } else if residual <= 7.5 {
        5.0
    } else {
        10.0
    };

    nice * magnitude
}
