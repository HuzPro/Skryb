//! Character classes and case rules the way Python defines them.
//!
//! The cleanup rules and the user's own regular expressions were written against Python's `\w`,
//! `\s` and `casefold()`. Rust's differ: `char::is_alphanumeric` counts Hindi vowel signs as
//! letters, and `to_lowercase` leaves "ß" as it is.

mod names;
mod tables;

use std::borrow::Cow;

pub use names::char_named;
use tables::{DECIMAL_ZEROS, MARKS_AND_SYMBOLS, SUPERSCRIPT_LIKE_DIGITS};

/// Letters that match each other when case is ignored, although lower-casing keeps them apart.
const SAME_LETTER: &[&[char]] = &[
    &['i', 'ı'],
    &['s', 'ſ'],
    &['µ', 'μ'],
    &['\u{345}', '\u{3b9}', '\u{1fbe}'],
    &['\u{390}', '\u{1fd3}'],
    &['\u{3b0}', '\u{1fe3}'],
    &['\u{3b2}', '\u{3d0}'],
    &['\u{3b5}', '\u{3f5}'],
    &['\u{3b8}', '\u{3d1}'],
    &['\u{3ba}', '\u{3f0}'],
    &['\u{3c0}', '\u{3d6}'],
    &['\u{3c1}', '\u{3f1}'],
    &['\u{3c2}', '\u{3c3}'],
    &['\u{3c6}', '\u{3d5}'],
    &['\u{432}', '\u{1c80}'],
    &['\u{434}', '\u{1c81}'],
    &['\u{43e}', '\u{1c82}'],
    &['\u{441}', '\u{1c83}'],
    &['\u{442}', '\u{1c84}', '\u{1c85}'],
    &['\u{44a}', '\u{1c86}'],
    &['\u{463}', '\u{1c87}'],
    &['\u{1c88}', '\u{a64b}'],
    &['\u{1e61}', '\u{1e9b}'],
    &['\u{fb05}', '\u{fb06}'],
];

pub fn is_space(c: char) -> bool {
    c.is_whitespace() || matches!(c, '\u{1c}'..='\u{1f}')
}

pub fn is_word(c: char) -> bool {
    if c.is_ascii() {
        return c.is_ascii_alphanumeric() || c == '_';
    }
    is_alphanumeric(c)
}

pub fn is_alphanumeric(c: char) -> bool {
    if c.is_ascii() {
        return c.is_ascii_alphanumeric();
    }
    c.is_alphanumeric() && !in_ranges(MARKS_AND_SYMBOLS, c)
}

pub fn is_alphabetic(c: char) -> bool {
    if c.is_ascii() {
        return c.is_ascii_alphabetic();
    }
    c.is_alphabetic() && !c.is_numeric() && !in_ranges(MARKS_AND_SYMBOLS, c)
}

/// The value of a decimal digit in any script.
pub fn decimal_value(c: char) -> Option<u8> {
    if c.is_ascii() {
        return c.is_ascii_digit().then(|| c as u8 - b'0');
    }
    let after = DECIMAL_ZEROS.partition_point(|zero| *zero <= c);
    let zero = *DECIMAL_ZEROS.get(after.checked_sub(1)?)?;
    let value = c as u32 - zero as u32;
    (value < 10).then_some(value as u8)
}

pub fn is_decimal(c: char) -> bool {
    decimal_value(c).is_some()
}

/// Decimal digits and digits such as "²".
pub fn is_digit(c: char) -> bool {
    is_decimal(c) || (!c.is_ascii() && in_ranges(SUPERSCRIPT_LIKE_DIGITS, c))
}

fn in_ranges(ranges: &[(char, char)], c: char) -> bool {
    let after = ranges.partition_point(|(low, _)| *low <= c);
    after > 0 && c <= ranges[after - 1].1
}

/// The one lower-case character a pattern compares when it ignores case.
pub fn lower_char(c: char) -> char {
    if c.is_ascii() {
        return c.to_ascii_lowercase();
    }
    c.to_lowercase().next().unwrap_or(c)
}

/// Two characters match with case ignored exactly when their keys are equal.
pub fn case_key(c: char) -> char {
    let lower = lower_char(c);
    if lower.is_ascii() {
        return lower;
    }
    same_letters(lower).map_or(lower, |group| group[0])
}

/// The letters that match the lower-case letter `lower` besides itself, itself included.
pub fn same_letters(lower: char) -> Option<&'static [char]> {
    SAME_LETTER.iter().copied().find(|group| group.contains(&lower))
}

/// Full case folding: "Straße" and "STRASSE" fold to the same text.
pub fn casefold(text: &str) -> Cow<'_, str> {
    if text.bytes().all(|b| b.is_ascii() && !b.is_ascii_uppercase()) {
        return Cow::Borrowed(text);
    }
    if text.is_ascii() {
        return Cow::Owned(text.to_ascii_lowercase());
    }
    let mut folded = String::with_capacity(text.len());
    for c in text.chars() {
        match c {
            _ if c.is_ascii() => folded.push(c.to_ascii_lowercase()),
            'ı' => folded.push(c),
            'ẞ' => folded.push_str("ss"),
            // Cherokee folds to its capitals.
            '\u{13a0}'..='\u{13fd}' | '\u{ab70}'..='\u{abbf}' => folded.extend(c.to_uppercase()),
            _ => folded.extend(c.to_uppercase().flat_map(char::to_lowercase)),
        }
    }
    Cow::Owned(folded)
}

pub fn lowercase(text: &str) -> Cow<'_, str> {
    if text.bytes().all(|b| b.is_ascii() && !b.is_ascii_uppercase()) {
        return Cow::Borrowed(text);
    }
    Cow::Owned(text.to_lowercase())
}

/// `text` with its first character in capitals; one character can become two ("ß" is "SS").
pub fn with_first_upper(text: &str) -> String {
    let mut chars = text.chars();
    let first = chars.next();
    first.into_iter().flat_map(char::to_uppercase).chain(chars).collect()
}

pub fn with_first_lower(text: &str) -> String {
    let mut chars = text.chars();
    let first = chars.next();
    first.into_iter().flat_map(char::to_lowercase).chain(chars).collect()
}

pub fn trim(text: &str) -> &str {
    text.trim_matches(is_space)
}

pub fn trim_start(text: &str) -> &str {
    text.trim_start_matches(is_space)
}

pub fn trim_end(text: &str) -> &str {
    text.trim_end_matches(is_space)
}

/// The words between runs of white space.
pub fn split_words(text: &str) -> impl Iterator<Item = &str> {
    text.split(is_space).filter(|word| !word.is_empty())
}

/// Whether any letter is lower case and none is a capital.
pub fn is_all_lowercase(text: &str) -> bool {
    let mut any = false;
    for c in text.chars() {
        // A title-case letter such as "ǅ" is neither, but lower-casing changes it.
        if c.is_uppercase() || (!c.is_lowercase() && c.to_lowercase().next() != Some(c)) {
            return false;
        }
        any |= c.is_lowercase();
    }
    any
}

/// Whether any letter is a capital and none is lower case.
pub fn is_all_uppercase(text: &str) -> bool {
    let mut any = false;
    for c in text.chars() {
        if c.is_lowercase() || (!c.is_uppercase() && c.to_lowercase().next() != Some(c)) {
            return false;
        }
        any |= c.is_uppercase();
    }
    any
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vowel_signs_split_a_hindi_word_and_letters_of_every_script_do_not() {
        assert!(is_word('न') && is_word('é') && is_word('ع') && is_word('中'));
        assert!(!is_word('ि') && !is_word('\u{301}') && !is_word('Ⓐ'));
    }

    #[test]
    fn digits_are_read_in_every_script_and_superscripts_are_digits_but_no_decimals() {
        assert_eq!(decimal_value('٧'), Some(7));
        assert_eq!(decimal_value('९'), Some(9));
        assert!(is_digit('²') && !is_decimal('²'));
        assert!(!is_digit('½'));
    }

    #[test]
    fn folding_reads_a_sharp_s_as_two_letters_and_keeps_the_dotless_i() {
        assert_eq!(casefold("STRAẞE Straße"), "strasse strasse");
        assert_eq!(casefold("ςΣ"), "σσ");
        assert_eq!(casefold("ı"), "ı");
        assert_eq!(casefold("ﬁne"), "fine");
    }

    #[test]
    fn the_separator_control_characters_count_as_white_space() {
        assert_eq!(trim("\u{1c} a\u{a0}\u{1f}"), "a");
    }
}
