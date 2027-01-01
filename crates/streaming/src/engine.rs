//! Core traits and snapshot types shared by all live streaming engines.

use crate::error::Result;

/// Standard mono PCM sample rate expected by all streaming engines.
pub const SAMPLE_RATE: usize = 16_000;

const UNKNOWN_MARKER: &str = "<unk>";

/// Mono floating-point audio samples paired with their sample rate.
#[derive(Debug, Clone, PartialEq)]
pub struct AudioSegment {
    pub data: Vec<f32>,
    pub sample_rate: usize,
}

impl AudioSegment {
    /// Creates an audio segment from mono samples and a sample rate.
    pub fn new(data: Vec<f32>, sample_rate: usize) -> Self {
        Self { data, sample_rate }
    }

    /// Length of the audio in seconds.
    pub fn duration_seconds(&self) -> f64 {
        if self.sample_rate == 0 {
            return 0.0;
        }
        self.data.len() as f64 / self.sample_rate as f64
    }
}

/// Snapshot of a live streaming transcription after one audio frame.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StreamingUpdate {
    pub committed_text: String,
    pub tentative_text: String,
    pub is_final: bool,
}

impl StreamingUpdate {
    /// Builds a snapshot after normalizing any unknown-piece markers.
    pub fn new(committed_text: impl AsRef<str>, tentative_text: impl AsRef<str>, is_final: bool) -> Self {
        Self {
            committed_text: in_known_letters(committed_text.as_ref()),
            tentative_text: in_known_letters(tentative_text.as_ref()),
            is_final,
        }
    }

    /// Full visible hypothesis formed by joining committed and tentative text.
    pub fn text(&self) -> String {
        match (self.committed_text.is_empty(), self.tentative_text.is_empty()) {
            (true, true) => String::new(),
            (false, true) => self.committed_text.clone(),
            (true, false) => self.tentative_text.clone(),
            (false, false) => format!("{} {}", self.committed_text, self.tentative_text),
        }
    }
}

/// Finalized result returned when a streaming session finishes.
#[derive(Debug, Clone, PartialEq)]
pub struct TranscriptionResult {
    pub text: String,
    pub language: String,
    pub language_probability: f32,
    pub transcription_seconds: f64,
}

impl TranscriptionResult {
    /// Builds a finalized transcript after normalizing unknown-piece markers.
    pub fn new(
        text: impl AsRef<str>,
        language: impl Into<String>,
        language_probability: f32,
        transcription_seconds: f64,
    ) -> Self {
        Self {
            text: in_known_letters(text.as_ref()),
            language: language.into(),
            language_probability,
            transcription_seconds,
        }
    }

    /// Whether the finalized transcript contains no visible text.
    pub fn is_empty(&self) -> bool {
        self.text.trim().is_empty()
    }
}

/// One active live transcription fed audio chunk by chunk.
pub trait StreamingSession: Send {
    /// Pushes the next 16 kHz mono float32 frame and returns the latest snapshot.
    fn feed(&mut self, chunk: &[f32]) -> Result<StreamingUpdate>;

    /// Closes the stream, flushes any remainder, and returns the finalized transcript.
    fn finalize(&mut self) -> Result<TranscriptionResult>;
}

/// Factory owning a loaded streaming model and starting live sessions.
pub trait StreamingEngine: Send + Sync {
    /// Loads model weights and prepares inference resources.
    fn load_model(&mut self) -> Result<()>;

    /// Whether the model is loaded and ready to start sessions.
    fn is_model_loaded(&self) -> bool;

    /// Starts a new incremental transcription session.
    fn start_session(&self) -> Result<Box<dyn StreamingSession>>;

    /// Releases loaded model resources.
    fn dispose(&mut self);
}

/// Repairs or strips unknown-piece markers emitted by SentencePiece decoders.
pub fn in_known_letters(text: &str) -> String {
    let normalized = replace_double_question_marker(text);
    if !normalized.contains(UNKNOWN_MARKER) {
        return normalized;
    }

    let maltese = has_maltese_letter(&normalized);
    let mut out = String::with_capacity(normalized.len());
    let mut cursor = 0;

    while let Some(rel) = normalized[cursor..].find(UNKNOWN_MARKER) {
        let start = cursor + rel;
        let end = start + UNKNOWN_MARKER.len();
        let before = &normalized[cursor..start];
        let prev_char = normalized[..start].chars().next_back();
        let next_char = normalized[end..].chars().next();

        if let Some(replacement) = repair_unknown(prev_char, next_char, maltese) {
            out.push_str(before);
            out.push(replacement);
        } else if next_char.is_none_or(|c| !is_word_char(c)) {
            let trimmed_before = trim_trailing_whitespace_if_preceded_by_space(&out, before);
            out.push_str(trimmed_before);
            if before.is_empty() {
                trim_trailing_whitespace_in_place(&mut out);
            }
        } else {
            out.push_str(before);
        }

        cursor = end;
    }

    out.push_str(&normalized[cursor..]);
    out.trim().to_owned()
}

fn replace_double_question_marker(text: &str) -> String {
    if !text.contains('\u{2047}') {
        return text.to_owned();
    }
    let bytes = text.as_bytes();
    let mut out = String::with_capacity(text.len());
    let mut i = 0;
    while i < bytes.len() {
        let ch = text[i..].chars().next().unwrap();
        if ch == ' ' && text[i + 1..].starts_with('\u{2047}') {
            i += 1 + '\u{2047}'.len_utf8();
            if text[i..].starts_with(' ') {
                i += 1;
            }
            out.push_str(UNKNOWN_MARKER);
        } else if ch == '\u{2047}' {
            i += '\u{2047}'.len_utf8();
            if text[i..].starts_with(' ') {
                i += 1;
            }
            out.push_str(UNKNOWN_MARKER);
        } else {
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    out
}

fn repair_unknown(prev: Option<char>, next: Option<char>, maltese: bool) -> Option<char> {
    if let Some(p) = prev {
        if is_greek(p) && next.is_none_or(|n| !is_word_char(n)) {
            return Some('ς');
        }
        if p == 'ο' && next.is_some_and(is_greek) {
            return Some('ϋ');
        }
        if is_greek(p) && next.is_some_and(is_greek) {
            return Some('ΐ');
        }
        if maltese && is_letter(p) {
            return Some('\'');
        }
    }
    None
}

fn is_greek(c: char) -> bool {
    matches!(c, '\u{0370}'..='\u{03ff}' | '\u{1f00}'..='\u{1fff}')
}

fn has_maltese_letter(text: &str) -> bool {
    text.chars().any(|c| matches!(c, 'ħ' | 'Ħ' | 'ġ' | 'Ġ' | 'ċ' | 'Ċ'))
}

fn is_letter(c: char) -> bool {
    c.is_alphabetic()
}

fn is_word_char(c: char) -> bool {
    c == '_' || c.is_alphanumeric()
}

fn trim_trailing_whitespace_if_preceded_by_space<'a>(out: &str, before: &'a str) -> &'a str {
    let trimmed = before.trim_end_matches(char::is_whitespace);
    if trimmed.len() < before.len() || (before.is_empty() && !out.is_empty()) { trimmed } else { before }
}

fn trim_trailing_whitespace_in_place(out: &mut String) {
    let new_len = out.trim_end_matches(char::is_whitespace).len();
    out.truncate(new_len);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalizes_unknown_markers_for_greek_maltese_and_punctuation() {
        for unknown in ["<unk>", " \u{2047} "] {
            let greek_sigma = format!(
                "Ο ζαμπίτο{unknown} του Βελίδη είναι καλό{unknown}, είπε ο Μάρτο{unknown}. Τι{unknown}; Τη{unknown}"
            );
            assert_eq!(
                in_known_letters(greek_sigma.trim()),
                "Ο ζαμπίτος του Βελίδη είναι καλός, είπε ο Μάρτος. Τις; Της"
            );
            assert_eq!(
                in_known_letters(&format!("Ο προ{unknown}πολογισμός του Μα{unknown}ου.")),
                "Ο προϋπολογισμός του Μαΐου."
            );
            assert_eq!(
                in_known_letters(&format!("Il-ħanut ta{unknown} Zorbit b{unknown}kollox.")),
                "Il-ħanut ta' Zorbit b'kollox."
            );
            for (heard, read) in [
                (format!("The Zorbit{unknown} is new."), "The Zorbit is new."),
                (format!("The Zorbit{unknown}{unknown} is new."), "The Zorbit is new."),
                (format!("Write to zorbit{unknown}example."), "Write to zorbitexample."),
                (format!("One {unknown} two"), "One two"),
                (format!("One {unknown}, two"), "One, two"),
                (format!("{unknown} one"), "one"),
                (format!("{unknown}urbo and {unknown}ora"), "urbo and ora"),
                (format!("one {unknown}"), "one"),
                (format!("a {unknown}Zorbit{unknown}, he said"), "a Zorbit, he said"),
                (format!("και {unknown} ζαμπίτο"), "και ζαμπίτο"),
                (unknown.to_owned(), ""),
            ] {
                assert_eq!(in_known_letters(heard.trim()), read);
            }
        }
        let preserved = "  Two  spaces,\na line and ζαμπίτο \n";
        assert_eq!(in_known_letters(preserved), preserved);
    }

    #[test]
    fn streaming_update_joins_committed_and_tentative() {
        let both = StreamingUpdate::new("hello", "world", false);
        assert_eq!(both.text(), "hello world");
        assert_eq!(StreamingUpdate::new("", "world", false).text(), "world");
        assert_eq!(StreamingUpdate::new("hello", "", true).text(), "hello");
        assert_eq!(StreamingUpdate::new("", "", false).text(), "");
    }

    #[test]
    fn transcription_result_reports_empty_for_whitespace() {
        let empty = TranscriptionResult::new("   ", "en", 0.0, 0.2);
        assert!(empty.is_empty());
        let filled = TranscriptionResult::new("hello", "en", 1.0, 0.2);
        assert!(!filled.is_empty());
    }
}
