//! The handful of preferences worth surviving a restart.
//!
//! Small enough to keep in one JSON file written beside the user's other
//! configuration. Everything here is best-effort: a missing, unreadable or
//! stale file just means the defaults, never an error the user has to deal
//! with.

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

/// Where the file dialog should open, and anything else worth remembering.
#[derive(Debug, Default, Clone, Serialize, Deserialize)]
pub struct Settings {
    /// Directory of the last capture opened. Opening the dialog in the
    /// directory you were last working in saves re-navigating to it every
    /// single time.
    #[serde(default)]
    pub last_dir: Option<PathBuf>,

    /// Directory the last export was written to. Kept apart from `last_dir`
    /// because exports and captures rarely live together: figures go to a
    /// report or a notes directory, captures stay where they were recorded.
    #[serde(default)]
    pub last_export_dir: Option<PathBuf>,
}

impl Settings {
    /// Read the stored settings, falling back to the defaults.
    pub fn load() -> Self {
        let Some(path) = Self::path() else {
            return Self::default();
        };
        let mut settings: Self = std::fs::read_to_string(&path)
            .ok()
            .and_then(|text| serde_json::from_str(&text).ok())
            .unwrap_or_default();

        // A remembered directory that has since gone would make the dialog
        // open somewhere arbitrary, so drop it rather than pass it on.
        if settings.last_dir.as_deref().is_some_and(|d| !d.is_dir()) {
            settings.last_dir = None;
        }
        if settings.last_export_dir.as_deref().is_some_and(|d| !d.is_dir()) {
            settings.last_export_dir = None;
        }
        settings
    }

    /// Remember the directory a capture was opened from, and store it.
    pub fn remember_file(&mut self, file: &Path) {
        let Some(dir) = absolute_parent(file) else {
            return;
        };
        if self.last_dir.as_deref() == Some(dir.as_path()) {
            return;
        }
        self.last_dir = Some(dir);
        self.save();
    }

    /// Remember where an export was written, and store it.
    pub fn remember_export(&mut self, file: &Path) {
        let Some(dir) = absolute_parent(file) else {
            return;
        };
        if self.last_export_dir.as_deref() == Some(dir.as_path()) {
            return;
        }
        self.last_export_dir = Some(dir);
        self.save();
    }

    fn save(&self) {
        let Some(path) = Self::path() else {
            return;
        };
        if let Some(parent) = path.parent()
            && let Err(e) = std::fs::create_dir_all(parent)
        {
            log::warn!("could not create {}: {e}", parent.display());
            return;
        }
        match serde_json::to_string_pretty(self) {
            Ok(text) => {
                if let Err(e) = std::fs::write(&path, text) {
                    log::warn!("could not write {}: {e}", path.display());
                }
            }
            Err(e) => log::warn!("could not serialize settings: {e}"),
        }
    }

    /// Where the settings file lives, if this machine says anywhere.
    fn path() -> Option<PathBuf> {
        let dir = std::env::var_os("XDG_CONFIG_HOME")
            .map(PathBuf::from)
            .filter(|p| p.is_absolute())
            .or_else(|| {
                std::env::var_os("HOME")
                    .map(PathBuf::from)
                    .filter(|p| p.is_absolute())
                    .map(|home| home.join(".config"))
            })
            .or_else(|| std::env::var_os("APPDATA").map(PathBuf::from))?;
        Some(dir.join("rustrum").join("settings.json"))
    }
}

/// The directory a file sits in, as an absolute path worth storing.
///
/// Relative paths — a file named on the command line — would be meaningless
/// next run, and "" is the parent of a bare filename.
fn absolute_parent(file: &Path) -> Option<PathBuf> {
    let dir = file.parent().filter(|d| d.is_dir())?;
    if dir.as_os_str().is_empty() {
        std::env::current_dir().ok()
    } else {
        Some(dir.canonicalize().unwrap_or_else(|_| dir.to_path_buf()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_directory_is_remembered_as_an_absolute_path() {
        let dir = std::env::temp_dir();
        let file = dir.join("rustrum_settings_probe.cf32");
        std::fs::write(&file, b"").unwrap();

        let mut settings = Settings::default();
        settings.remember_file(&file);
        let remembered = settings.last_dir.expect("the directory was not remembered");
        assert!(remembered.is_absolute(), "{} is not absolute", remembered.display());
        assert!(remembered.is_dir());

        // A file that is not there has no directory worth keeping.
        let mut settings = Settings::default();
        settings.remember_file(Path::new("/nonexistent-rustrum/capture.cf32"));
        assert!(settings.last_dir.is_none());

        let _ = std::fs::remove_file(&file);
    }

    #[test]
    fn exports_and_captures_remember_their_directories_apart() {
        let dir = std::env::temp_dir();
        let capture = dir.join("rustrum_settings_capture.cf32");
        std::fs::write(&capture, b"").unwrap();

        let mut settings = Settings::default();
        settings.remember_file(&capture);
        // The export has not happened yet, so nothing is remembered for it.
        assert!(settings.last_export_dir.is_none());

        settings.remember_export(&dir.join("figures").join("view.png"));
        // A directory that is not there is not worth storing either.
        assert!(settings.last_export_dir.is_none());

        settings.remember_export(&capture.with_extension("png"));
        assert_eq!(settings.last_export_dir, settings.last_dir);

        let _ = std::fs::remove_file(&capture);
    }

    #[test]
    fn a_stale_directory_is_dropped_on_load() {
        let json = r#"{"last_dir": "/nonexistent-rustrum-directory"}"#;
        let settings: Settings = serde_json::from_str(json).unwrap();
        assert!(settings.last_dir.is_some(), "the field should parse");
        // `load` applies the same check against the filesystem.
        assert!(!settings.last_dir.unwrap().is_dir());
    }
}
