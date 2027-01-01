//! Crash-during-model-load marker file so the next launch detects two consecutive driver crashes.
//!
//! Appends the current PID on entry and deletes the file on normal exit; a hard crash leaves the PID behind.

use std::collections::HashSet;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};

/// Tracks a `model-loading` crash marker file.
pub struct LoadMark {
    path: PathBuf,
}

/// RAII guard returned by [`LoadMark::loading`]; removes the marker file on drop.
pub struct LoadMarkGuard<'a> {
    mark: &'a LoadMark,
}

impl Drop for LoadMarkGuard<'_> {
    fn drop(&mut self) {
        self.mark.clear();
    }
}

impl LoadMark {
    pub fn new(path: PathBuf) -> Self {
        Self { path }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Appends the current PID and returns a guard that removes the marker file on normal completion.
    pub fn loading(&self) -> LoadMarkGuard<'_> {
        if let Some(parent) = self.path.parent() {
            let _ = fs::create_dir_all(parent);
        }
        if let Ok(mut file) = OpenOptions::new().create(true).append(true).open(&self.path) {
            let _ = writeln!(file, "{}", std::process::id());
        }
        LoadMarkGuard { mark: self }
    }

    /// Removes the marker file if present.
    pub fn clear(&self) {
        let _ = fs::remove_file(&self.path);
    }

    /// Counts how many distinct earlier processes (excluding the current PID) ended while loading a model.
    pub fn starts_ended_by_loading(&self) -> usize {
        let Ok(raw) = fs::read_to_string(&self.path) else {
            return 0;
        };
        let mine = std::process::id().to_string();
        let foreign: HashSet<&str> = raw.split_whitespace().filter(|&pid| pid != mine).collect();
        foreign.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn load_mark_counts_distinct_crashed_pids_and_clears_on_normal_exit() {
        let dir = std::env::temp_dir().join(format!("skryb-loadmark-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let mark = LoadMark::new(dir.join("model-loading"));
        assert_eq!(mark.starts_ended_by_loading(), 0);
        // Simulate two crashed prior PIDs plus a duplicate entry and our own PID.
        fs::write(mark.path(), format!("1001\n1002\n1001\n{}\n", std::process::id())).unwrap();
        assert_eq!(mark.starts_ended_by_loading(), 2);

        {
            let _guard = mark.loading();
            assert!(mark.path().is_file());
        }
        assert!(!mark.path().is_file());
        assert_eq!(mark.starts_ended_by_loading(), 0);

        fs::write(mark.path(), b"999\n").unwrap();
        mark.clear();
        assert!(!mark.path().is_file());
        let _ = fs::remove_dir_all(dir);
    }
}
