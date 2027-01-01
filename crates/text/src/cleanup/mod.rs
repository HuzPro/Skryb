//! The switches under "Clean up dictation", one module each.

pub mod commands;
pub mod fillers;
pub mod numbers;
pub mod pauses;
pub mod stutters;
pub mod texting;

use std::sync::LazyLock;

use crate::pattern::Pattern;
use crate::unicode::{casefold, is_digit, is_word};
use crate::words::{self, ORDINARY_OPENERS};

fn pattern(pattern: &str) -> Pattern {
    Pattern::any_case(pattern).expect("a valid pattern")
}

/// Builds every pattern now rather than during the first dictation.
pub fn prepare() {
    LazyLock::force(&commands::PATTERNS);
    LazyLock::force(&fillers::PATTERNS);
    LazyLock::force(&numbers::PATTERNS);
    LazyLock::force(&pauses::PAUSE_MARK);
    LazyLock::force(&stutters::PATTERNS);
}

/// "I" and its contractions, and words with a capital inside: these are no sentence starts.
fn is_deliberate_capital(word: &str) -> bool {
    word == "I" || word.starts_with("I'") || word.starts_with("I’") || word.chars().skip(1).any(char::is_uppercase)
}

fn can_follow_a_comma(word: &str) -> bool {
    word.starts_with(is_digit) || is_deliberate_capital(word) || words::contains(ORDINARY_OPENERS, &plain(word))
}

/// The word in lower case and with a typewriter apostrophe, as the word lists have it.
fn plain(word: &str) -> String {
    casefold(&word.replace('’', "'")).into_owned()
}

/// The last word in `text`, wherever it ends.
fn last_word(text: &str) -> Option<&str> {
    let text = text.trim_end_matches(|c| !is_word(c));
    let start = text.trim_end_matches(is_word).len();
    (start < text.len()).then(|| &text[start..])
}
