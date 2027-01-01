//! Telling the speech model which names and terms may come up.
//!
//! Qwen3-ASR reads the list, notes included, as text before the audio, so it can tell a name with a
//! note from the ordinary word.

use std::collections::HashSet;

use crate::people::Term;
use crate::unicode::{casefold, trim};

const PREAMBLE: &str = "Names and terms that may come up";
/// What the model writes when it reads the hint back, with or without the first words.
const ECHO: &str = "terms that may come up";
/// On shorter clips the hint makes the model invent words or read the hint back, so it goes without.
pub const MIN_HINT_SECONDS: f64 = 2.0;
/// Maximum newest entries handed to Parakeet, Phonon, and Cohere hotword decoders.
pub const MAX_HOTWORDS: usize = 70;
const SURE_OF_ARABIC: f64 = 0.9999;
const HEARS_ARABIC: f64 = 0.1;

/// The list followed by any speaker `names` not already present.
pub fn with_names(terms: &[Term], names: &[&str]) -> Vec<Term> {
    let mut known: HashSet<String> = terms.iter().map(|term| casefold(&term.written).into_owned()).collect();
    let mut out = terms.to_vec();
    for raw in names {
        let name = trim(raw);
        if !name.is_empty() && known.insert(casefold(name).into_owned()) {
            out.push(Term { written: name.to_owned(), ..Term::default() });
        }
    }
    out
}

/// The `MAX_HOTWORDS` newest entries' written forms for hotword decoders.
pub fn hotword_terms(terms: &[Term]) -> Vec<String> {
    let start = terms.len().saturating_sub(MAX_HOTWORDS);
    terms[start..].iter().map(|term| term.written.clone()).collect()
}

/// Whether a transcript in Arabic may have been Urdu (never when Arabic is the configured language).
pub fn may_be_urdu(result_language: &str, language_probability: f64, configured_language: &str) -> bool {
    result_language == "ar" && configured_language != "ar" && language_probability < SURE_OF_ARABIC
}

/// Whether the first model genuinely heard Arabic rather than writing it only because Arabic was requested.
pub fn hears_arabic(result_language: &str, language_probability: f64) -> bool {
    result_language == "ar" && language_probability > HEARS_ARABIC
}

/// The hint for one clip: every entry with its note.
pub fn hint_text(terms: &[Term]) -> Option<String> {
    if terms.is_empty() {
        return None;
    }
    let entries: Vec<String> = terms
        .iter()
        .map(|term| match term.note.as_str() {
            "" => term.written.clone(),
            note => format!("{} ({note})", term.written),
        })
        .collect();
    Some(format!("{PREAMBLE}: {}.", entries.join(", ")))
}

/// Whether a transcript is the hint read back: its opening words, or three of its entries in a row.
pub fn echoes_hint(text: &str, hint: &str) -> bool {
    let folded = casefold(text);
    if folded.contains(ECHO) {
        return true;
    }
    let entries = hint.split_once(": ").map_or("", |(_, entries)| entries);
    let entries = casefold(entries.trim_end_matches('.'));
    let entries: Vec<&str> = entries.split(", ").collect();
    entries.windows(3).any(|three| folded.contains(&three.join(", ")))
}
