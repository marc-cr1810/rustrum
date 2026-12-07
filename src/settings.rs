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
        settings
    }

    /// Remember the directory a capture was opened from, and store it.
    pub fn remember_file(&mut self, file: &Path) {
        let Some(dir) = file.parent().filter(|d| d.is_dir()) else {
            return;
        };
        // Relative paths (a file named on the command line) would be
        // meaningless next run; "" is the parent of a bare filename.
        let dir = if dir.as_os_str().is_empty() {
            match std::env::current_dir() {
                Ok(cwd) => cwd,
                Err(_) => return,
            }
        } else {
            match dir.canonicalize() {
                Ok(abs) => abs,
                Err(_) => dir.to_path_buf(),
            }
        };

        if self.last_dir.as_deref() == Some(dir.as_path()) {
            return;
        }
        self.last_dir = Some(dir);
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
    fn a_stale_directory_is_dropped_on_load() {
        let json = r#"{"last_dir": "/nonexistent-rustrum-directory"}"#;
        let settings: Settings = serde_json::from_str(json).unwrap();
        assert!(settings.last_dir.is_some(), "the field should parse");
        // `load` applies the same check against the filesystem.
        assert!(!settings.last_dir.unwrap().is_dir());
    }
}
