//! Common polymorphic interface implemented by all speech-to-text engines.

use std::path::PathBuf;

use crate::qwen::SoFar;
use crate::{Result, Transcript};

/// An engine that took so long to load, or longer, doesn't rest: somebody who says a sentence would wait for the model,
/// as on a PC that reads it from a hard disk.
pub(crate) const LONG_LOAD_SECONDS: f64 = 3.0;

/// Per-call transcription options shared across engines.
#[derive(Clone, Debug, Default)]
pub struct TranscribeOptions<'a> {
    pub context: Option<&'a str>,
    pub language: Option<&'a str>,
    pub hotwords: &'a [String],
    pub clean: bool,
    pub alternatives: bool,
    pub so_far: Option<&'a SoFar>,
}

/// An upcoming utterance passed to [`SpeechEngine::expect_lines`] for batched decoding.
#[derive(Clone, Debug)]
pub struct ExpectedLine {
    pub samples: Vec<f32>,
    pub context: Option<String>,
    pub language: Option<String>,
}

/// Describes which device an engine runs on and any fallback note for the UI.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DeviceInfo {
    pub encoder_device: String,
    pub note: Option<String>,
    pub works_ahead: bool,
    pub works_ahead_only_at_pauses: bool,
    pub supports_alternatives: bool,
}

/// One decoded SentencePiece token with its 80 ms encoder frame bounds (`[start_frame, end_frame)`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TimedPiece {
    pub piece: String,
    pub start_frame: usize,
    pub end_frame: usize,
}

/// Polymorphic batch speech-to-text engine.
pub trait SpeechEngine: Send + Sync {
    /// Turns 16 kHz mono float32 audio into a [`Transcript`].
    fn transcribe(&self, samples: &[f32], options: &TranscribeOptions<'_>) -> Result<Transcript>;

    /// Turns 16 kHz mono float32 audio into frame-timed SentencePiece pieces when the engine supports it.
    fn transcribe_timed(&self, _samples: &[f32], _options: &TranscribeOptions<'_>) -> Result<Option<Vec<TimedPiece>>> {
        Ok(None)
    }

    /// Pre-tokenizes or warms prompt state ahead of the first recording.
    fn warm_prompt(&self, _context: Option<&str>, _language: Option<&str>) -> Result<()> {
        Ok(())
    }

    /// Updates hotwords/names for engines that support biased decoding.
    fn set_hotwords(&self, _words: &[String]) {}

    /// Whether this engine accepts a names/terms text hint in `TranscribeOptions::context` (Qwen3-ASR only).
    fn takes_hint(&self) -> bool {
        false
    }

    /// Releases graphics memory between recordings when reloading is fast enough.
    fn rest(&self) {}

    /// Whether the model is currently resting (unloaded until next call).
    fn is_resting(&self) -> bool {
        false
    }

    /// Hints the OS to page packed weights back into memory at recording start.
    fn recording_begins(&self) {}

    /// Packed model file path, if the engine loads from a single large pack file.
    fn packed_file(&self) -> Option<PathBuf> {
        None
    }

    /// How many upcoming lines this engine benefits from batching ahead.
    fn lines_ahead(&self) -> usize {
        0
    }

    /// Supplies upcoming lines for batched multi-line decoding; empty releases batch memory.
    fn expect_lines(&self, _lines: &[ExpectedLine]) {}

    /// Ranked single-word alternatives for a short clip, where supported.
    fn single_word_alternatives(&self, _samples: &[f32], _language: &str, _clean: bool) -> Vec<String> {
        Vec::new()
    }

    /// Device and capability metadata for UI and scheduling. Can wait for a run under way.
    fn device_info(&self) -> DeviceInfo {
        DeviceInfo::default()
    }

    /// Whether it reads a recording while it goes on, and if so whether only at pauses.
    /// Asked before the microphone opens, so it must not wait for a run under way.
    fn works_ahead(&self) -> Option<bool> {
        let info = self.device_info();
        info.works_ahead.then_some(info.works_ahead_only_at_pauses)
    }
}
