//! What several tests need.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use skryb_core::models::Model;

/// An empty folder of its own for the test called `name`.
pub fn home(name: &str) -> PathBuf {
    // Two tests may choose the same name and run side by side.
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let number = NEXT.fetch_add(1, Ordering::Relaxed);
    let home = std::env::temp_dir().join(format!("skryb-app-{}-{number}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&home);
    std::fs::create_dir_all(&home).unwrap();
    home
}

/// Lays files where the download of the model called `name` leaves them, with nothing of the model in them.
pub fn install_stub(models_dir: &Path, name: &str) -> PathBuf {
    let model = Model::find_any(name).unwrap();
    let folder = models_dir.join(format!("models--{}", model.repo.replace('/', "--")));
    let commit = if model.revision.is_empty() { "abc123" } else { model.revision };
    let snapshot = folder.join("snapshots").join(commit);
    fs::create_dir_all(&snapshot).unwrap();
    fs::create_dir_all(folder.join("refs")).unwrap();
    if !model.weights.is_empty() {
        fs::write(snapshot.join(model.weights), "weights").unwrap();
    } else {
        fs::write(snapshot.join("config.json"), "{}").unwrap();
        fs::write(snapshot.join("model.safetensors"), "").unwrap();
    }
    fs::write(folder.join("refs").join("main"), format!("{commit}\n")).unwrap();
    snapshot
}

/// Waits up to 5 seconds until `is_so`.
pub fn wait_until(is_so: impl Fn() -> bool) {
    let deadline = Instant::now() + Duration::from_secs(5);
    while !is_so() {
        assert!(Instant::now() < deadline, "it didn't happen within 5 seconds");
        std::thread::sleep(Duration::from_millis(10));
    }
}
