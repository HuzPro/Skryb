//! OpenVINO Jais-ASR adapter over Qwen3-ASR's stateful decoder with Jais prompt and decision-tag cleanup.

use std::path::PathBuf;
use std::sync::Arc;

use crate::qwen::{OpenVinoQwen3AsrAdapter, PromptStrategy, QwenTokenizer};
use crate::runtime::OpenVinoRuntime;
use crate::{AudioClip, Result, Transcript};

/// Jais-ASR chat prompt before and after `<audio>`.
pub fn prompt_text(code_switch: bool) -> (String, String) {
    let system = if code_switch { "<|ifm|im_start|>system\n[Code-switch]<|ifm|im_end|>" } else { "" };
    (
        format!("<|ifm|begin_of_text|>{system}<|ifm|im_start|>user\n<audio>"),
        "</audio><|ifm|im_end|><|ifm|im_start|>assistant\n<ifm|think>\n</ifm|think>".to_owned(),
    )
}

/// Removes Jais-ASR's leading bracketed decision tags (e.g. `[SA]`, `[msa]`), returning empty on `[IFM-NoTranscript]`.
pub fn without_decision_tag(text: &str) -> String {
    let mut rest = text;
    let mut saw_no_speech = false;
    loop {
        let trimmed = rest.trim_start();
        let Some(after_open) = trimmed.strip_prefix('[') else {
            break;
        };
        let Some(close_idx) = after_open.find(']') else {
            break;
        };
        let tag = &after_open[..close_idx];
        if close_idx > 40 || tag.contains('\n') {
            break;
        }
        if tag.trim().to_ascii_uppercase().starts_with("IF") {
            saw_no_speech = true;
        }
        rest = &after_open[close_idx + 1..];
    }
    if saw_no_speech { String::new() } else { rest.trim().to_owned() }
}

/// Returns Jais-ASR's transcript without leading decision tags or Arabic short vowel marks.
pub fn transcript_text(raw: &str) -> String {
    without_decision_tag(raw).chars().filter(|&c| !('\u{064B}'..='\u{0652}').contains(&c) && c != '\u{0670}').collect()
}

struct JaisPromptStrategy {
    code_switch: bool,
}

impl PromptStrategy for JaisPromptStrategy {
    fn prompt(&self, _context: Option<&str>, _language: Option<&str>) -> (String, String) {
        prompt_text(self.code_switch)
    }

    fn finish(&self, raw_text: &str) -> String {
        transcript_text(raw_text)
    }
}

/// OpenVINO Jais-ASR adapter delegating execution to `OpenVinoQwen3AsrAdapter`.
pub struct OpenVinoJaisAsrAdapter {
    inner: Arc<OpenVinoQwen3AsrAdapter>,
}

impl OpenVinoJaisAsrAdapter {
    pub fn new(
        files_dir: PathBuf,
        hidden: usize,
        embedding_bf16: Vec<u16>,
        eos: Vec<i32>,
        code_switch: bool,
        runtime: Arc<dyn OpenVinoRuntime>,
        tokenizer: Arc<dyn QwenTokenizer>,
    ) -> Self {
        let strategy = Arc::new(JaisPromptStrategy { code_switch });
        let inner = OpenVinoQwen3AsrAdapter::new(
            "Jais-ASR",
            files_dir,
            "ar",
            hidden,
            embedding_bf16,
            eos,
            runtime,
            tokenizer,
            strategy,
            None,
        );
        Self { inner: Arc::new(inner) }
    }

    pub fn with_crash_identity(self, app_version: impl Into<String>, adapter_fingerprint: impl Into<String>) -> Self {
        let inner = Arc::into_inner(self.inner).expect("it only gets shared once it loads");
        Self { inner: Arc::new(inner.with_crash_identity(app_version, adapter_fingerprint)) }
    }

    /// As `OpenVinoQwen3AsrAdapter::build_and_load`.
    pub fn build_and_load(&self, build: impl FnOnce() -> Result<()> + Send + 'static) -> Result<()> {
        self.inner.build_and_load(build)
    }

    pub fn load_model(&self) -> Result<()> {
        self.inner.load_model()
    }

    pub fn is_model_loaded(&self) -> bool {
        self.inner.is_model_loaded()
    }

    pub fn encoder_device(&self) -> Option<String> {
        self.inner.encoder_device()
    }

    pub fn device_note(&self) -> Option<String> {
        self.inner.device_note()
    }

    pub fn transcribe(&self, clip: &AudioClip) -> Result<Transcript> {
        self.inner.transcribe(clip)
    }

    pub fn dispose(&self) {
        self.inner.dispose();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn jais_prompt_toggles_code_switch_system_turn() {
        let (on_pre, on_suf) = prompt_text(true);
        assert!(on_pre.contains("[Code-switch]"));
        assert!(on_suf.contains("</ifm|think>"));
        let (off_pre, _) = prompt_text(false);
        assert!(!off_pre.contains("[Code-switch]"));
    }

    #[test]
    fn jais_transcript_strips_decision_tags_no_speech_and_arabic_vowel_marks() {
        assert_eq!(transcript_text("[SA] مَرْحَبًا"), "مرحبا");
        assert_eq!(transcript_text(" [msa] [Gulf] أهلاً "), "أهلا");
        assert_eq!(transcript_text("[IFM-NoTranscript] ignored"), "");
        assert_eq!(transcript_text("plain text"), "plain text");
    }
}
