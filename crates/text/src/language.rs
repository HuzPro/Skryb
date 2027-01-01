use crate::unicode::{casefold, is_decimal, is_word};
use crate::words::{self, NOT_ENGLISH, STARTS_A_PHRASE};

/// Where fewer than one word in so many is a common English one or a number, and some word is a
/// common one of another language or has an accent, the text is not English.
const ENGLISH_IS_ONE_IN: usize = 4;

/// Languages written in Latin letters that a speech model may name explicitly.
pub fn is_same_letters_language(language: Option<&str>) -> bool {
    matches!(language, Some("de" | "es" | "fr" | "it" | "nl" | "pl" | "pt" | "vi"))
}

/// Whether English-only cleanup stages should run on `text` when the model reported `language`.
pub fn is_english_text(text: &str, language: Option<&str>) -> bool {
    !is_same_letters_language(language) && !is_another_language(text)
}

/// Whether the cleanup rules would misread the text: "um" is Portuguese for "a", "ten" is Polish for
/// "this", and "nous nous" is no stutter.
pub fn is_another_language(text: &str) -> bool {
    let folded = casefold(text);
    let (mut count, mut english, mut is_foreign) = (0, 0, false);
    for word in phrase_words(&folded) {
        let plain;
        let word = if word.contains('’') {
            plain = word.replace('’', "'");
            plain.as_str()
        } else {
            word
        };
        count += 1;
        is_foreign |= word.contains(is_accented) || words::contains(NOT_ENGLISH, word);
        // Not the short numbers: "ten" and "six" are words elsewhere too.
        let is_long_number = || word.chars().nth(3).is_some() && is_number_word(word);
        english += usize::from(words::contains(STARTS_A_PHRASE, word) || is_long_number());
    }
    count >= 3 && is_foreign && ENGLISH_IS_ONE_IN * english < count
}

/// Words that start with a letter, with the apostrophes inside them.
fn phrase_words(text: &str) -> impl Iterator<Item = &str> {
    text.split(|c| !is_word(c) && !matches!(c, '\'' | '’'))
        .map(|run| run.trim_start_matches(|c| !is_word(c) || is_decimal(c) || c == '_'))
        .filter(|word| !word.is_empty())
}

fn is_accented(c: char) -> bool {
    matches!(c, '\u{c0}'..='\u{24f}' | '\u{1e00}'..='\u{1eff}')
}

pub fn is_number_word(word: &str) -> bool {
    matches!(
        word,
        "zero"
            | "one"
            | "two"
            | "three"
            | "four"
            | "five"
            | "six"
            | "seven"
            | "eight"
            | "nine"
            | "ten"
            | "eleven"
            | "twelve"
            | "twenty"
            | "thirty"
            | "forty"
            | "fifty"
            | "sixty"
            | "seventy"
            | "eighty"
            | "ninety"
            | "hundred"
            | "thousand"
            | "million"
            | "billion"
            | "point"
            | "oh"
    ) || word.strip_suffix("teen").is_some_and(|stem| !stem.is_empty() && stem.chars().all(is_word))
        || word.starts_with(is_decimal) && word.chars().all(|c| is_decimal(c) || matches!(c, '.' | ','))
}
