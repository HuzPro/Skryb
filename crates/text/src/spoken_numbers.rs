//! English number words read as digits: "twenty one" as 21, "one hundred and third" as 103rd.
//!
//! The English part of the text2num crate 2.8.0 (MIT, see THIRD-PARTY.txt), reading the same
//! words to the same digits.

use std::borrow::Cow;

use crate::unicode::lowercase;

enum Stop {
    /// The word cannot follow the digits so far, so it may start the next number.
    NewNumber,
    /// "and" or "point": the number goes on after it, or else ends before it.
    Joining,
}

/// The digits of a number being read, built up word by word.
#[derive(Default)]
struct Digits {
    digits: Vec<u8>,
    leading_zeros: usize,
    /// Nothing can follow an ordinal.
    ordinal: Option<&'static str>,
}

fn all_zeros(digits: &[u8]) -> bool {
    digits.iter().all(|digit| *digit == b'0')
}

impl Digits {
    fn is_empty(&self) -> bool {
        self.digits.is_empty() && self.leading_zeros == 0
    }

    fn len(&self) -> usize {
        self.digits.len() + self.leading_zeros
    }

    fn last_two(&self) -> &[u8] {
        &self.digits[self.digits.len().saturating_sub(2)..]
    }

    /// Whether the places from `low` to `high`, counted from the units, are still free.
    fn is_free(&self, low: usize, high: usize) -> bool {
        let len = self.digits.len();
        low >= len || all_zeros(&self.digits[len.saturating_sub(high + 1)..len - low])
    }

    /// Writes digits into the last places, which have to be free.
    fn put(&mut self, digits: &[u8]) -> Result<(), Stop> {
        if self.ordinal.is_some() {
            return Err(Stop::NewNumber);
        }
        if self.digits.is_empty() && digits == b"0" {
            self.leading_zeros += 1;
            return Ok(());
        }
        if all_zeros(digits) {
            return Err(Stop::NewNumber);
        }
        if self.digits.is_empty() {
            self.digits.extend_from_slice(digits);
            return Ok(());
        }
        match self.digits.len().checked_sub(digits.len()) {
            Some(at) if all_zeros(&self.digits[at..]) => {
                self.digits[at..].copy_from_slice(digits);
                Ok(())
            }
            _ => Err(Stop::NewNumber),
        }
    }

    /// Multiplies what the last `places` places hold by a hundred, a thousand and so on.
    fn shift(&mut self, places: usize) -> Result<(), Stop> {
        if self.ordinal.is_some() {
            return Err(Stop::NewNumber);
        }
        if self.digits.is_empty() {
            self.digits.push(b'1');
        }
        let len = self.digits.len();
        if len <= places {
            self.digits.resize(len + places, b'0');
            return Ok(());
        }
        let tail = &self.digits[len - places..];
        let mut padding = tail.iter().take_while(|digit| **digit == b'0').count();
        if padding == places {
            self.digits[len - 1] = b'1';
            padding -= 1;
        }
        let span = 2 * places - padding;
        if len < span || !all_zeros(&self.digits[len - span..len - places]) {
            return Err(Stop::NewNumber);
        }
        let (left, right) = self.digits.split_at_mut(len - places);
        left[len - span..].swap_with_slice(&mut right[padding..]);
        Ok(())
    }

    fn value(&self) -> f64 {
        let value =
            self.digits.iter().fold(0u64, |value, digit| value.wrapping_mul(10).wrapping_add(u64::from(digit - b'0')));
        value as f64
    }

    fn push_to(&self, text: &mut String) {
        text.extend(std::iter::repeat_n('0', self.leading_zeros));
        text.extend(self.digits.iter().map(|digit| *digit as char));
    }

    fn read(&mut self, word: &str) -> Result<(), Stop> {
        if word.contains('-') {
            return self.read_joined(word);
        }
        let singular = if word.ends_with('s') && word != "seconds" { word.trim_end_matches('s') } else { word };
        let read = match digits_of(singular) {
            // "ten" takes no units after it.
            Some([digit]) if *digit != b'0' && self.last_two() == b"10" => {
                return Err(Stop::NewNumber);
            }
            Some(digits) => self.put(digits),
            None => match singular {
                "hundred" | "hundredth" if self.last_two() != b"00" => self.shift(2),
                "thousand" | "thousandth" if self.is_free(3, 5) => self.shift(3),
                "million" | "millionth" if self.is_free(6, 8) => self.shift(6),
                "billion" | "billionth" => self.shift(9),
                "and" if self.len() >= 2 => Err(Stop::Joining),
                _ => Err(Stop::NewNumber),
            },
        };
        if read.is_ok() && (singular.ends_with("th") || matches!(word, "first" | "second") || singular == "third") {
            self.ordinal = Some(ordinal_ending(word));
        }
        read
    }

    /// "twenty-one", all or nothing.
    fn read_joined(&mut self, word: &str) -> Result<(), Stop> {
        let group = read_group(word.split('-'))?;
        if (4..=6).contains(&group.len()) && !self.is_free(3, 5) {
            return Err(Stop::NewNumber);
        }
        self.put(&group.digits)?;
        self.ordinal = group.ordinal.filter(|ending| !ending.is_empty());
        Ok(())
    }

    fn read_decimal(&mut self, word: &str) -> Result<(), Stop> {
        match digits_of(word) {
            Some([digit]) if !is_ordinal_word(word) => {
                self.digits.push(*digit);
                Ok(())
            }
            _ => Err(Stop::NewNumber),
        }
    }
}

fn is_ordinal_word(word: &str) -> bool {
    word.ends_with("th") || matches!(word, "first" | "second" | "third")
}

fn digits_of(word: &str) -> Option<&'static [u8]> {
    Some(match word {
        "zero" | "o" | "nought" => b"0",
        "one" | "first" | "oneth" => b"1",
        "two" | "second" => b"2",
        "three" | "third" => b"3",
        "four" | "fourth" => b"4",
        "five" | "fifth" => b"5",
        "six" | "sixth" => b"6",
        "seven" | "seventh" => b"7",
        "eight" | "eighth" => b"8",
        "nine" | "ninth" => b"9",
        "ten" | "tenth" => b"10",
        "eleven" | "eleventh" => b"11",
        "twelve" | "twelfth" => b"12",
        "thirteen" | "thirteenth" => b"13",
        "fourteen" | "fourteenth" => b"14",
        "fifteen" | "fifteenth" => b"15",
        "sixteen" | "sixteenth" => b"16",
        "seventeen" | "seventeenth" => b"17",
        "eighteen" | "eighteenth" => b"18",
        "nineteen" | "nineteenth" => b"19",
        "twenty" | "twentieth" => b"20",
        "thirty" | "thirtieth" => b"30",
        "fourty" | "forty" | "fortieth" | "fourtieth" => b"40",
        "fifty" | "fiftieth" => b"50",
        "sixty" | "sixteeth" => b"60",
        "seventy" | "seventieth" => b"70",
        "eighty" | "eightieth" => b"80",
        "ninety" | "ninetieth" => b"90",
        _ => return None,
    })
}

fn ordinal_ending(word: &str) -> &'static str {
    match word {
        _ if word.ends_with("th") => "th",
        _ if word.ends_with("ths") => "ths",
        "first" => "st",
        "second" => "nd",
        "third" => "rd",
        "thirds" => "rds",
        _ => "",
    }
}

fn read_group<'a>(words: impl Iterator<Item = &'a str>) -> Result<Digits, Stop> {
    let mut digits = Digits::default();
    let mut unfinished = false;
    for word in words {
        unfinished = match digits.read(word) {
            Ok(()) => false,
            Err(Stop::Joining) => true,
            Err(Stop::NewNumber) => return Err(Stop::NewNumber),
        };
    }
    if unfinished {
        return Err(Stop::Joining);
    }
    Ok(digits)
}

/// A whole number written as words and nothing else, as digits.
pub fn number_in_digits(words: &str) -> Option<String> {
    let digits = read_group(words.to_lowercase().split_whitespace()).ok()?;
    // An ordinal is no plain number, and an empty text no number at all.
    if digits.ordinal.is_some_and(|ending| !ending.is_empty()) || digits.is_empty() {
        return None;
    }
    let mut text = String::new();
    digits.push_to(&mut text);
    let significant = text.trim_start_matches('0');
    Some(if significant.is_empty() { "0" } else { significant }.to_owned())
}

struct Token<'t> {
    text: &'t str,
    lower: Cow<'t, str>,
}

/// Runs of letters, digits, hyphens and apostrophes, and the runs of anything else between them.
fn tokens(text: &str) -> Vec<Token<'_>> {
    let mut tokens = Vec::new();
    let mut rest = text;
    while let Some(first) = rest.chars().next() {
        let in_word = first.is_alphanumeric();
        let end = rest
            .char_indices()
            .skip(1)
            .find(
                |(_, c)| {
                    if in_word { !(c.is_alphanumeric() || matches!(c, '-' | '\'')) } else { c.is_alphanumeric() }
                },
            )
            .map_or(rest.len(), |(at, _)| at);
        let (text, after) = rest.split_at(end);
        tokens.push(Token { text, lower: lowercase(text) });
        rest = after;
    }
    tokens
}

/// Whether the "o" at `at` stands for a zero, which it does only beside another number word.
fn is_zero(tokens: &[Token], at: usize) -> bool {
    let is_blank = |token: &&Token| token.lower.chars().all(|c| c.is_ascii_whitespace());
    let is_number =
        |token: Option<&Token>, digits: &mut Digits| token.is_some_and(|token| digits.read(&token.lower).is_ok());
    let mut digits = Digits::default();
    is_number(tokens[..at].iter().rev().find(|token| !is_blank(token)), &mut digits)
        || is_number(tokens[at + 1..].iter().find(|token| !is_blank(token)), &mut digits)
}

/// Words that leave two numbers next to each other: "two plus three is uh five".
fn links_numbers(word: &str) -> bool {
    matches!(
        word,
        "and"
            | "ha"
            | "ah"
            | "hu"
            | "hum"
            | "minus"
            | "more"
            | "ok"
            | "plus"
            | "so"
            | "that's"
            | "then"
            | "uh"
            | "well"
            | "yeah"
            | "yes"
            | "is"
    )
}

struct Found {
    start: usize,
    end: usize,
    text: String,
}

#[derive(Default)]
struct Reader {
    whole: Digits,
    decimals: Option<Digits>,
    start: usize,
    end: usize,
    /// Whether the number before this one was an ordinal, while no other word came between them.
    previous: Option<bool>,
    /// A small number that stays a word unless another number follows it.
    held: Option<Found>,
    found: Vec<Found>,
}

impl Reader {
    fn read(&mut self, word: &str) -> Result<(), Stop> {
        if let Some(decimals) = &mut self.decimals {
            return decimals.read_decimal(word);
        }
        let read = self.whole.read(word);
        if matches!(read, Err(Stop::NewNumber)) && !self.whole.is_empty() && word == "point" {
            self.decimals = Some(Digits::default());
            return Err(Stop::Joining);
        }
        read
    }

    fn advance(&mut self, at: usize) {
        if self.start == self.end {
            self.start = at;
        }
        self.end = at + 1;
    }

    fn end_number(&mut self, threshold: f64) {
        let whole = std::mem::take(&mut self.whole);
        let decimals = self.decimals.take().filter(|decimals| !decimals.is_empty());
        let mut text = String::new();
        whole.push_to(&mut text);
        let mut value = whole.value();
        if let Some(decimals) = decimals {
            text.push('.');
            decimals.push_to(&mut text);
            value += decimals.value() / 10f64.powi(decimals.len() as i32);
        } else {
            text.push_str(whole.ordinal.unwrap_or_default());
        }
        let is_ordinal = whole.ordinal.is_some_and(|ending| !ending.is_empty());
        let is_small = (text.len() == 1 || is_ordinal) && value < threshold;
        let found = Found { start: self.start, end: self.end, text };
        if self.previous == Some(is_ordinal) {
            self.found.extend(self.held.take());
            self.found.push(found);
        } else if is_small {
            self.held = Some(found);
        } else {
            self.held = None;
            self.found.push(found);
        }
        self.previous = Some(is_ordinal);
        self.start = self.end;
    }

    fn pass(&mut self, token: &str) {
        let is_only_marks = !token.chars().any(char::is_alphabetic) && token.trim() != ".";
        if !is_only_marks && !links_numbers(token) {
            self.previous = None;
        }
    }
}

/// `text` with its number words as digits. A number below `threshold` on its own stays a word.
pub fn words_to_digits(text: &str, threshold: f64) -> String {
    let tokens = tokens(text);
    let mut reader = Reader::default();
    for (at, token) in tokens.iter().enumerate() {
        if token.text == "-" || token.text.chars().all(char::is_whitespace) {
            continue;
        }
        if token.lower == "o" && !is_zero(&tokens, at) {
            if !reader.whole.is_empty() {
                reader.end_number(threshold);
            }
            reader.pass(token.text);
            continue;
        }
        match reader.read(&token.lower) {
            Ok(()) => reader.advance(at),
            Err(Stop::Joining) => {}
            Err(Stop::NewNumber) if !reader.whole.is_empty() => {
                reader.end_number(threshold);
                if reader.read(&token.lower).is_ok() {
                    reader.advance(at);
                } else {
                    reader.pass(token.text);
                }
            }
            Err(Stop::NewNumber) => reader.pass(token.text),
        }
    }
    if !reader.whole.is_empty() {
        reader.end_number(threshold);
    }

    let mut converted = String::with_capacity(text.len());
    let mut cursor = 0;
    let push_words = |converted: &mut String, tokens: &[Token]| {
        converted.extend(tokens.iter().map(|token| token.text));
    };
    for found in &reader.found {
        push_words(&mut converted, &tokens[cursor..found.start]);
        converted.push_str(&found.text);
        cursor = found.end;
    }
    push_words(&mut converted, &tokens[cursor..]);
    converted
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read(text: &str) -> String {
        words_to_digits(text, 3.0)
    }

    #[test]
    fn number_words_become_digits() {
        assert_eq!(read("two hundred and fifty-three boxes, one thousand and one nights"), "253 boxes, 1001 nights");
        assert_eq!(read("the twenty first of May"), "the 21st of May");
        assert_eq!(read("three point one four"), "3.14");
    }

    #[test]
    fn a_small_number_on_its_own_stays_a_word_unless_everything_is_asked_for() {
        assert_eq!(read("one of them"), "one of them");
        assert_eq!(read("one, two, three"), "1, 2, 3");
        assert_eq!(words_to_digits("two", 0.0), "2");
    }

    #[test]
    fn an_o_is_a_zero_only_beside_a_number() {
        assert_eq!(read("three o four"), "3 04");
        assert_eq!(read("Jack o lantern"), "Jack o lantern");
    }

    #[test]
    fn words_that_are_no_number_give_none() {
        assert_eq!(number_in_digits("twenty one").as_deref(), Some("21"));
        assert_eq!(number_in_digits("twenty cats"), None);
        assert_eq!(number_in_digits("first"), None);
    }
}
