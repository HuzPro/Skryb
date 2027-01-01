//! Intel NPU and Intel graphics speech engines over OpenVINO IR v11 and dynamic `openvino_c.dll`.

pub mod cohere;
pub mod cohere_graph;
pub mod devices;
pub mod diarizer;
pub mod files;
pub mod graph;
pub mod int8_weights;
pub mod jais;
pub mod parakeet;
pub mod parakeet_graph;
pub mod qwen;
pub mod qwen_graph;
pub mod runtime;
pub mod safetensors;
pub mod tdt;
pub mod whisper;
pub mod whisper_features;
pub mod whisper_graph;

use std::fmt;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::thread;
use std::time::Duration;

pub const SAMPLE_RATE: usize = 16_000;

/// Error returned by OpenVINO runtime, graph building, download, or model execution.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OpenVinoError {
    Runtime(String),
    DeviceLost(String),
    Graph(String),
    DamagedModel(String),
    Unsupported(String),
    Io(String),
}

impl OpenVinoError {
    pub fn runtime(msg: impl Into<String>) -> Self {
        Self::Runtime(msg.into())
    }

    pub fn graph(msg: impl Into<String>) -> Self {
        Self::Graph(msg.into())
    }

    pub fn damaged_model(msg: impl Into<String>) -> Self {
        Self::DamagedModel(msg.into())
    }

    pub fn is_device_error(&self) -> bool {
        matches!(self, Self::Runtime(_) | Self::DeviceLost(_))
    }

    /// Why it came about and what to do about it, to follow what failed.
    pub fn in_words(&self) -> String {
        let text = self.to_string();
        // Windows tells its reason in the language of the PC, with a number after it.
        let number = text.rsplit_once("(os error ").and_then(|(_, number)| number.strip_suffix(')')?.parse().ok());
        match number {
            Some(number) => skryb_core::in_words(&io::Error::from_raw_os_error(number)),
            None => skryb_core::text_in_words(&text),
        }
    }
}

impl fmt::Display for OpenVinoError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Runtime(m)
            | Self::DeviceLost(m)
            | Self::Graph(m)
            | Self::DamagedModel(m)
            | Self::Unsupported(m)
            | Self::Io(m) => f.write_str(m),
        }
    }
}

impl std::error::Error for OpenVinoError {}

impl From<io::Error> for OpenVinoError {
    fn from(err: io::Error) -> Self {
        Self::Io(err.to_string())
    }
}

impl From<serde_json::Error> for OpenVinoError {
    fn from(err: serde_json::Error) -> Self {
        Self::Graph(err.to_string())
    }
}

impl From<skryb_download::Failure> for OpenVinoError {
    fn from(err: skryb_download::Failure) -> Self {
        Self::Io(err.to_string())
    }
}

pub type Result<T> = std::result::Result<T, OpenVinoError>;

/// Audio clip at a given sample rate.
#[derive(Clone, Debug)]
pub struct AudioClip {
    pub samples: Vec<f32>,
    pub sample_rate: usize,
}

impl AudioClip {
    pub fn new(samples: Vec<f32>, sample_rate: usize) -> Self {
        Self { samples, sample_rate }
    }

    pub fn duration_seconds(&self) -> f64 {
        if self.sample_rate == 0 { 0.0 } else { self.samples.len() as f64 / self.sample_rate as f64 }
    }
}

/// Transcription result returned by OpenVINO speech adapters.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Transcript {
    pub text: String,
    pub language: String,
    pub language_probability: f32,
    pub transcription_seconds: f64,
}

/// Writes `bytes` atomically to `target` via a sibling `.partial` file, retrying antivirus locks.
pub fn write_atomic(target: &Path, bytes: &[u8]) -> Result<()> {
    if let Some(parent) = target.parent() {
        fs::create_dir_all(parent)?;
    }
    let staged = staged_path(target);
    fs::write(&staged, bytes)?;
    replace_with_retry(&staged, target)
}

/// Writes a pair of IR files (`.bin` first, then `.xml`) atomically so `.xml` lands last.
pub fn write_ir_pair_atomic(xml_path: &Path, xml: &str, bin: &[u8]) -> Result<()> {
    let bin_path = xml_path.with_extension("bin");
    write_atomic(&bin_path, bin)?;
    write_atomic(xml_path, xml.as_bytes())
}

pub(crate) fn staged_path(target: &Path) -> PathBuf {
    let stem = target.file_stem().and_then(|s| s.to_str()).unwrap_or("file");
    let ext = target.extension().and_then(|s| s.to_str()).unwrap_or("tmp");
    let pid = std::process::id();
    target.with_file_name(format!("{stem}.partial.{pid}.{ext}"))
}

pub(crate) fn replace_with_retry(from: &Path, to: &Path) -> Result<()> {
    let mut last_err = None;
    for attempt in 0..20 {
        if to.exists() {
            let _ = clear_readonly(to);
            let _ = fs::remove_file(to);
        }
        match fs::rename(from, to) {
            Ok(()) => return Ok(()),
            Err(err) => {
                last_err = Some(err);
                if attempt < 19 {
                    thread::sleep(Duration::from_millis(25));
                }
            }
        }
    }
    let _ = fs::remove_file(from);
    Err(OpenVinoError::Io(format!(
        "Could not replace {}: {}",
        to.display(),
        last_err.map(|e| e.to_string()).unwrap_or_default()
    )))
}

/// Clears the read-only attribute on a file or every entry under a directory before deleting it.
#[allow(clippy::permissions_set_readonly_false)]
pub fn clear_readonly(path: &Path) -> io::Result<()> {
    let meta = fs::metadata(path)?;
    let mut perms = meta.permissions();
    if perms.readonly() {
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            perms.set_mode(perms.mode() | 0o200);
        }
        #[cfg(not(unix))]
        {
            perms.set_readonly(false);
        }
        fs::set_permissions(path, perms)?;
    }
    Ok(())
}

/// Removes a directory tree whose files may have been marked read-only (as OpenVINO does for cache blobs).
pub fn remove_readonly_dir_all(dir: &Path) -> io::Result<()> {
    if !dir.exists() {
        return Ok(());
    }
    clear_readonly_recursive(dir)?;
    fs::remove_dir_all(dir)
}

fn clear_readonly_recursive(dir: &Path) -> io::Result<()> {
    let _ = clear_readonly(dir);
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        if path.is_dir() {
            clear_readonly_recursive(&path)?;
        } else {
            let _ = clear_readonly(&path);
        }
    }
    Ok(())
}

/// Deletes an IR `.xml` and its sibling `.bin`, ignoring missing files and logging failures.
pub fn delete_graph(xml_path: &Path) {
    for path in [xml_path.to_path_buf(), xml_path.with_extension("bin")] {
        if path.exists() {
            let _ = clear_readonly(&path);
            if let Err(err) = fs::remove_file(&path) {
                log::warn!("Could not delete {}: {err}", path.display());
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn what_stopped_a_device_is_told_in_words_a_person_can_act_on() {
        let disk_full = OpenVinoError::from(io::Error::from_raw_os_error(112));
        for (error, said) in [
            (OpenVinoError::runtime("Its results were wrong."), "Its results were wrong."),
            (
                OpenVinoError::runtime("Exception from src\\plugin.cpp:12:\nbad allocation"),
                "There isn't enough memory. Close a few programs, then try again.",
            ),
            (disk_full, "The disk is full. Free up some space, then try again."),
            (
                OpenVinoError::DeviceLost("ZE_RESULT_ERROR_DEVICE_LOST".into()),
                "What went wrong is in Skryb's logs. You can open them in Settings.",
            ),
        ] {
            assert_eq!(error.in_words(), said);
        }
    }
}
