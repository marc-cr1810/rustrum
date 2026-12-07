mod app;
mod colormap;
mod dsp;
mod export;
mod settings;
mod source;
mod ui;
mod worker;

use std::path::PathBuf;

fn main() -> eframe::Result {
    env_logger::init();

    // Accept an optional file path as a CLI argument
    let initial_file: Option<PathBuf> = std::env::args().nth(1).map(PathBuf::from);

    let native_options = eframe::NativeOptions {
        viewport: eframe::egui::ViewportBuilder::default()
            .with_inner_size([1200.0, 800.0])
            .with_min_inner_size([800.0, 500.0])
            .with_title("Rustrum — RF Spectrum Viewer")
            // Matches packaging/rustrum.desktop.in, so the desktop can pair the
            // window with its launcher entry and show the right icon.
            .with_app_id("rustrum"),
        ..Default::default()
    };

    eframe::run_native(
        "Rustrum",
        native_options,
        Box::new(move |cc| {
            let mut app = app::RustrumApp::new(cc);
            if let Some(path) = initial_file {
                app.load_file(path);
            }
            Ok(Box::new(app))
        }),
    )
}
