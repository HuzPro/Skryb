//! Everything that turns the engine's raw transcript into the text that is typed.

mod caret;
mod cleanup;
mod dictionary;
mod hints;
mod language;
mod pattern;
mod people;
mod pipeline;
mod repick;
mod sound;
mod spoken_numbers;
mod steps;
mod swaps;
mod unicode;
pub mod word_alternatives;
mod words;

pub use caret::{CONTEXT_CHARS, CaretContext, fit_to_caret};
pub use cleanup::fillers::remove_fillers;
pub use dictionary::{Dictionary, LiteralRule, Options, RegexRule, Rule};
pub use hints::{
    MAX_HOTWORDS, MIN_HINT_SECONDS, echoes_hint, hears_arabic, hint_text, hotword_terms, may_be_urdu, with_names,
};
pub use people::{People, Suggestion, Term, swap_heard_as, terms_from_window};
pub use pipeline::{Pipeline, ProcessOptions, Processed, StreamingPipeline};
pub use steps::{or_before, text_step_is_under_way};
pub use word_alternatives::{
    RepickMemory, RepickWordOptions, WordAlternativesLexicon, default_lexicon, label_letter_follows, repick_word,
};

/// Whether a dictionary rule with this pattern can be used, and if not, why.
pub fn check_pattern(pattern: &str, replacement: &str) -> Result<(), String> {
    dictionary::compile(pattern, replacement).map(drop)
}
