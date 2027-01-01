//! Speech to text engines, weight packers, hardware detection, and runtime reliability.

pub mod amd_runtime;
pub mod cached_hardware_detector;
pub mod cohere_adapter;
pub mod cohere_pack;
pub mod cohere_writer;
pub mod cpu_cohere;
pub mod cpu_pack_file;
pub mod cpu_parakeet;
pub mod cpu_parakeet_pack;
pub mod cpu_qwen3_asr;
pub mod cpu_qwen3_asr_pack;
pub mod cuts;
pub mod dll_lookup;
pub mod driver_hardware_detector;
pub mod engine_turns;
pub mod hardware_files;
pub mod intel_npu;
pub mod jais_asr_pack;
pub mod load_mark;
pub mod long_audio;
pub mod loops;
pub mod lost_card;
pub mod marks;
pub mod native_cohere;
pub mod native_jais_asr;
pub mod native_parakeet;
pub mod native_whisper;
pub mod pack;
pub mod parakeet_mel;
pub mod parakeet_pack;
pub mod phonon_weights;
pub mod prompt;
pub mod qasr;
pub mod qwen;
mod qwen_lines;
pub mod result;
pub mod roman_urdu;
pub mod safetensors;
pub mod second_reader;
pub mod seh;
pub mod sha256;
pub mod slow_disk;
pub mod speculative_draft;
pub mod speech_engine;
pub mod speech_level;
pub mod tdt_cpu;
mod tokens;
pub mod whisper_mel;
pub mod whole_file;
pub mod win32_display_adapters;
pub mod work_ahead;

pub const SAMPLE_RATE: usize = 16_000;

/// What an engine made of one recording.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Transcript {
    pub text: String,
    /// The engine's odds of "?" over "." at the end of the text, where it said.
    pub question_probability: Option<f64>,
    pub seconds: f64,
    pub language: Option<String>,
    pub language_probability: f64,
    /// True when the model had so much doubt that a second reader may transcribe it better.
    pub unsure: bool,
    /// Average token log-probability across decoded pieces, or 0.0 when unreported.
    pub log_chance: f64,
    pub pieces: usize,
    /// Ranked single-word alternatives when re-dictating over a short selection.
    pub single_word_alternatives: Vec<String>,
}

impl Transcript {
    /// Builds a [`Transcript`] and cleans unknown-piece markers via [`result::in_known_letters`].
    pub fn new(text: impl AsRef<str>, language: Option<&str>, language_probability: f64, seconds: f64) -> Self {
        Self {
            text: result::in_known_letters(text.as_ref()),
            language: language.map(str::to_owned),
            language_probability,
            seconds,
            ..Self::default()
        }
    }

    pub fn is_empty(&self) -> bool {
        self.text.trim().is_empty()
    }
}

/// Category of an [`EngineError`] so callers react to GPU failures and rested-model reloads directly
/// instead of guessing from error wording.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum EngineErrorKind {
    #[default]
    Other,
    /// Failure while loading or running on the graphics card (including VRAM exhaustion).
    Gpu,
    /// Failure waking a model that rested after an idle spell.
    Reload,
}

/// Whether a `GpuEngineError` message came from a HIP/CUDA driver refusal rather than VRAM exhaustion.
///
/// Both AMD and NVIDIA builds stringify the HIP macro call name (`" hip..."`) before the driver reason.
pub fn is_graphics_driver_refusal(message: &str) -> bool {
    let lower = message.to_ascii_lowercase();
    lower.contains(" hip") && !lower.contains("out of memory")
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EngineError {
    pub message: String,
    pub kind: EngineErrorKind,
    /// True when this GPU error (or the GPU cause beneath a `Reload` error) was a graphics driver refusal
    /// rather than VRAM exhaustion.
    pub driver_refused: bool,
}

impl EngineError {
    pub fn new(message: impl Into<String>) -> Self {
        Self { message: message.into(), kind: EngineErrorKind::Other, driver_refused: false }
    }

    pub fn gpu(message: impl Into<String>) -> Self {
        let message = message.into();
        let driver_refused = is_graphics_driver_refusal(&message);
        Self { message, kind: EngineErrorKind::Gpu, driver_refused }
    }

    pub fn reload(message: impl Into<String>) -> Self {
        Self { message: message.into(), kind: EngineErrorKind::Reload, driver_refused: false }
    }

    /// Reclassifies an error raised while waking a rested model as [`EngineErrorKind::Reload`],
    /// preserving `driver_refused` if the underlying GPU error was a driver refusal.
    pub fn as_reload(mut self) -> Self {
        self.kind = EngineErrorKind::Reload;
        self
    }

    pub fn is_gpu(&self) -> bool {
        self.kind == EngineErrorKind::Gpu
    }

    pub fn is_reload(&self) -> bool {
        self.kind == EngineErrorKind::Reload
    }

    pub fn is_driver_refused(&self) -> bool {
        self.driver_refused
    }

    pub fn damaged() -> Self {
        Self::new("The model is damaged. Download it again on the Model page.")
    }

    pub fn incomplete() -> Self {
        Self::new("The model isn't completely downloaded. Download it again on the Model page.")
    }

    pub fn not_loaded() -> Self {
        Self::new("The model isn't loaded. Pick one on the Model page.")
    }
}

impl std::fmt::Display for EngineError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for EngineError {}

pub type Result<T> = std::result::Result<T, EngineError>;

pub(crate) fn seconds(samples: usize) -> f64 {
    samples as f64 / SAMPLE_RATE as f64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn graphics_driver_refusal_matches_only_gpu_hip_errors_that_are_not_oom() {
        // Real AMD and NVIDIA native DLL errors both stringify the HIP macro name after a space.
        assert!(
            EngineError::gpu("Qwen3-ASR stopped with an error. hipStreamSynchronize(s): unspecified launch failure")
                .is_driver_refused()
        );
        assert!(
            EngineError::gpu("Parakeet stopped with an error. hipStreamSynchronize(s): the launch timed out")
                .is_driver_refused()
        );
        assert!(
            EngineError::gpu(
                "Cohere Transcribe didn't start on your graphics card. hipStreamCreate(&s): invalid device"
            )
            .as_reload()
            .is_driver_refused()
        );

        // Start failures without `" hip"` must NOT count as driver refusals even though they mention "graphics card".
        assert!(
            !EngineError::gpu("Qwen3-ASR didn't start on your graphics card. Couldn't open pack file.")
                .is_driver_refused()
        );
        assert!(!EngineError::gpu("Parakeet didn't start on your graphics card. Damaged header.").is_driver_refused());
        assert!(
            !EngineError::gpu("Cohere Transcribe stopped with an error. driver version mismatch").is_driver_refused()
        );
        assert!(!EngineError::gpu("CUDA stream unavailable").is_driver_refused());

        // VRAM exhaustion is never a driver refusal.
        assert!(
            !EngineError::gpu("Cohere Transcribe stopped with an error. hipMalloc(&p, n): out of memory")
                .is_driver_refused()
        );
        assert!(
            !EngineError::gpu("Qwen3-ASR didn't start on your graphics card. hipMalloc(&p, n): out of memory")
                .as_reload()
                .is_driver_refused()
        );

        // Non-GPU errors never set `driver_refused` even if their text contains `" hip"`.
        assert!(!EngineError::new("CPU failed after hipStreamSynchronize(s): launch failure").is_driver_refused());
        assert!(!EngineError::reload("reloading hipStreamSynchronize(s): launch failure").is_driver_refused());
    }
}
