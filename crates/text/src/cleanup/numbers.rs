use std::borrow::Cow;
use std::sync::LazyLock;

use super::pattern;
use crate::caret::{CaretContext, text_follows_on_the_line};
use crate::pattern::{Match, Pattern};
use crate::spoken_numbers::{number_in_digits, words_to_digits};
use crate::unicode::{casefold, decimal_value, is_digit, is_space, trim};
use crate::word_alternatives::{LABEL_END, LABEL_LETTER};
use crate::words::{self, CLOCK_BEFORE, ONE_THING_BEFORE, SINGULAR_UNITS, YEAR_BEFORE};

/// Below this a number on its own stays a word: "one of them".
const SMALLEST_ALONE: f64 = 3.0;

pub struct Patterns {
    kept_as_words: Pattern,
    decimal_scale: Pattern,
    label_hundred_percent: Pattern,
    digits_in_a_version: Pattern,
    digit_run: Pattern,
    in_halves: Pattern,
    number_before: Pattern,
    clock_after: Pattern,
    a_scale: Pattern,
    dotted: Pattern,
    separator: Pattern,
    percent: Pattern,
    dollars_and_cents: Pattern,
    dollars: Pattern,
    written: Pattern,
    label: Pattern,
    label_word_before: Pattern,
    label_at_end: Pattern,
    misheard_label: Pattern,
    small_number: Pattern,
    ended_before: Pattern,
}

pub static PATTERNS: LazyLock<Patterns> = LazyLock::new(|| {
    let units = "one|two|three|four|five|six|seven|eight|nine";
    let tens = format!(r"(?:twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)(?:[- ](?:{units}))?");
    let teens = "ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen";
    let two_digits = format!("(?:{tens}|{teens})");
    let part = format!(r"(?:\d+(?:\.\d+)*|{tens}|{teens}|zero|{units})");
    let number = r"\d+(?:\.\d+)?";
    let version_digits = format!("(?:zero|{units})(?: (?:zero|{units}))+(?= (?:dot|point)\\b)");
    Patterns {
        // Idioms, plural amounts and large scale words stay readable prose: "1.7 million".
        kept_as_words: pattern(&format!(
            r"((?<![\w'’-])at\s+one\s+point(?!\w)(?!\s+{part}\s+(?:point|dot)\s+{part})|(?<![\w'’-])(?:tens|hundreds|thousands|millions|billions|trillions)(?!\w)|(?<![\w'’-])(?:million|billion|trillion)(?!\w)|(?<![\w'’-])(?:half\s+a|quarter(?:\s+of)?\s+a|a\s+couple(?:\s+of)?|a\s+few|several|many)\s+(?:hundred|thousand)(?!\w)|(?<=\d)\s+(?:hundred(?!\s+percent\b)|thousand)(?!\w))"
        )),
        // In "one point five thousand" only the decimal becomes digits.
        decimal_scale: pattern(&format!(
            r"((?<![\w.]){part}\s+point\s+(?:{units}|zero)(?:\s+(?:{units}|zero))*\s+)(hundred|thousand)(?!\w)"
        )),
        // "number ten hundred percent" is 100% of number ten, not 1000%.
        label_hundred_percent: pattern(&format!(
            r"(?<![\w'’-])((?:number|item|option|step|line|row|part|task|rule|section|page|chapter)\s+{part}|ten)(\s+)(hundred\s+percent)\b"
        )),
        digits_in_a_version: pattern(&format!(
            r"(?<=\b(?:dot) ){version_digits}|(?<=\bpoint ){version_digits}"
        )),
        digit_run: pattern(&format!(
            r"(?<![\w-])(?:zero|{units})(?:[ ]+(?:zero|oh|{units})){{2,}}(?![\w-])"
        )),
        // One number read in two halves: "fourteen forty" is 1440, "twenty twenty six" 2026.
        in_halves: pattern(&format!(
            r"(?P<before>(?:[\w'’]+[ ]+)?)(?<![\w.-])(?P<a>{two_digits}|{units})[ ]+(?P<b>{two_digits})(?![\w-])(?![ ]+(?:hundred|thousand|million|billion|point|dot|{units}|{two_digits})(?!\w))(?=(?P<after>[ ]*[\w.]*))"
        )),
        number_before: pattern(&format!(
            r"(?:{two_digits}|{units}|zero|hundred|thousand|million|point|dot)[ ]*$"
        )),
        clock_after: pattern(r"[ap]\.?m\b"),
        // "a hundred grams" is 100 grams. A capital inside a sentence ("Option A") stays a letter.
        a_scale: Pattern::new(
            r"(?:(?<=^)|(?<=\n)|(?<=[.!?] ))A(\s+)(?=(?:hundred|thousand)(?!\w|-))|(?<![\w'’-])a(\s+)(?=(?:hundred|thousand)(?!\w|-))",
        )
        .expect("a valid pattern"),
        // Version numbers: "zero point three point one", "Python three dot twelve".
        dotted: pattern(&format!(
            r"(?<![\w.]){part}(?:\s+(?:point|dot)\s+{part})+(?!\w|\.\d)"
        )),
        separator: pattern(r"\s+(point|dot)\s+"),
        percent: pattern(&format!(r"\b({number})\s+percent\b")),
        dollars_and_cents: pattern(&format!(
            r"\b({number})\s+dollars\s+and\s+(\d+)\s+cents\b"
        )),
        dollars: pattern(&format!(r"\b({number})\s+dollars\b")),
        // "3", "1,000", "0.17.1".
        written: pattern(r"\d+(?:[.,]\d+)*"),
        label: pattern(&format!(
            r"(?<![\w.'’-])(?P<number>\d{{1,2}}|{two_digits}|zero|{units})[ ]+(?P<letter>{LABEL_LETTER}){LABEL_END}"
        )),
        label_word_before: pattern(
            r"\b(?:number|item|option|step|line|row|part|task|rule|section|page|chapter|question|point|phase|figure|table|unit|room)[ ]+$",
        ),
        label_at_end: Pattern::new(r"(?<![\w.])(?P<number>\d{1,2})(?P<letter>[A-Za-z])[.,;:)]*\s*$")
            .expect("a valid pattern"),
        misheard_label: pattern(&format!(
            r"(?P<number>to|too|for|ate)[ ]+(?P<letter>{LABEL_LETTER})(?P<end>[.,!?]?\s*)"
        )),
        small_number: pattern(r"(?:zero|one|two)[.!]?\s*"),
        ended_before: Pattern::new(r"(?:^|[\r\n]|[.!?:)])[ \t]*$").expect("a valid pattern"),
    }
});

/// Types spoken numbers as digits. `None` when a word looked like a number and is none, which only
/// odd letters such as a dotless i can do.
pub fn format_numbers(text: &str) -> Option<String> {
    let text = join_labels(text)?;
    let patterns = &*PATTERNS;
    let mut converted = String::with_capacity(text.len());
    let mut cursor = 0;
    // The stretches between the shielded words are read apart, so none of those changes.
    for kept in patterns.kept_as_words.find_iter(&text) {
        convert_stretch(&text[cursor..kept.start()], &mut converted)?;
        converted.push_str(kept.text());
        cursor = kept.end();
    }
    convert_stretch(&text[cursor..], &mut converted)?;

    let amount = |found: &Match| found.group(1).unwrap_or_default().to_owned();
    let with_percent = patterns.percent.replace_all(&converted, |found| amount(found) + "%");
    let with_cents = patterns.dollars_and_cents.replace_all(&with_percent, |found| {
        let cents: String = found
            .group(2)
            .unwrap_or_default()
            .chars()
            .filter_map(|c| decimal_value(c).map(|digit| (b'0' + digit) as char))
            .collect();
        format!("${}.{:0>2}", amount(found), cents.trim_start_matches('0'))
    });
    let with_dollars = patterns.dollars.replace_all(&with_cents, |found| format!("${}", amount(found)));
    Some(with_dollars.into_owned())
}

fn convert_stretch(text: &str, converted: &mut String) -> Option<()> {
    let mut cursor = 0;
    for found in PATTERNS.decimal_scale.find_iter(text) {
        convert_labels(&text[cursor..found.start()], converted)?;
        convert_labels(found.group(1).unwrap_or_default(), converted)?;
        converted.push_str(found.group(2).unwrap_or_default());
        cursor = found.end();
    }
    convert_labels(&text[cursor..], converted)
}

fn convert_labels(text: &str, converted: &mut String) -> Option<()> {
    let mut cursor = 0;
    for found in PATTERNS.label_hundred_percent.find_iter(text) {
        convert_run(&text[cursor..found.start()], converted)?;
        convert_run(found.group(1).unwrap_or_default(), converted)?;
        converted.push_str(found.group(2).unwrap_or_default());
        convert_run(found.group(3).unwrap_or_default(), converted)?;
        cursor = found.end();
    }
    convert_run(&text[cursor..], converted)
}

fn convert_run(text: &str, converted: &mut String) -> Option<()> {
    if text.is_empty() {
        return Some(());
    }
    let patterns = &*PATTERNS;
    let text = replace(&patterns.digits_in_a_version, text, |found| join_digits(found.text()))?;
    let text = replace(&patterns.digit_run, &text, |found| {
        let digits = join_digits(found.text())?;
        // Counting ("one two three") stays apart.
        let is_counting = digits.as_bytes().windows(2).all(|two| two[0] + 1 == two[1]);
        Some(if is_counting { found.text().to_owned() } else { digits })
    })?;
    let text = replace(&patterns.in_halves, &text, join_halves)?;
    let text = patterns.a_scale.replace_all(&text, |found| {
        let space = found.group(1).or_else(|| found.group(2));
        format!("one{}", space.unwrap_or_default())
    });
    let text = replace(&patterns.dotted, &text, join_dotted)?;
    converted.push_str(&words_to_digits(&text, SMALLEST_ALONE));
    Some(())
}

/// `Pattern::replace_all` with a replacement that can fail.
fn replace<'t>(
    pattern: &Pattern,
    text: &'t str,
    replacement: impl Fn(&Match) -> Option<String>,
) -> Option<Cow<'t, str>> {
    let mut failed = false;
    let replaced = pattern.replace_all(text, |found| {
        replacement(found).unwrap_or_else(|| {
            failed = true;
            String::new()
        })
    });
    (!failed).then_some(replaced)
}

fn join_digits(words: &str) -> Option<String> {
    words
        .split(is_space)
        .filter(|word| !word.is_empty())
        .map(|word| match casefold(word).as_ref() {
            "oh" => Some("0".to_owned()),
            _ => digits_of(word),
        })
        .collect()
}

fn digits_of(words: &str) -> Option<String> {
    if words.starts_with(is_digit) {
        return Some(words.to_owned());
    }
    number_in_digits(&casefold(words).replace('-', " "))
}

fn join_halves(found: &Match) -> Option<String> {
    let part = |name| found.named(name).unwrap_or_default();
    let (before, after) = (part("before"), part("after"));
    let first: u32 = digits_of(part("a"))?.parse().ok()?;
    let second: u32 = digits_of(part("b"))?.parse().ok()?;
    let word = casefold(trim(before));
    if PATTERNS.number_before.is_in(before) || counts_things(first, &word, after) {
        return Some(found.text().to_owned());
    }
    let is_clock = || words::contains(CLOCK_BEFORE, &word) || PATTERNS.clock_after.match_at(trim(after), 0).is_some();
    if first <= 12 && second < 60 && is_clock() {
        return Some(format!("{before}{first}:{second}"));
    }
    if are_two_numbers(first, second, &word) {
        return Some(found.text().to_owned());
    }
    Some(format!("{before}{first}{second}"))
}

/// "two twenty minute sessions" are two of 20 minutes each, but "a two fifty dollar card" is one.
fn counts_things(first: u32, word_before: &str, after: &str) -> bool {
    let unit = casefold(after.trim_matches([' ', '.']));
    first <= 12 && !matches!(word_before, "a" | "an") && words::contains(SINGULAR_UNITS, &unit)
}

/// "ten twenty hours" and "eight ten people" are guesses, "fifty fifty" odds, "twenty one
/// seventeen" a score.
fn are_two_numbers(first: u32, second: u32, word_before: &str) -> bool {
    if first == second {
        return first != 20;
    }
    if first > 20 && !first.is_multiple_of(10) && second < first {
        return true;
    }
    let are_round = first.is_multiple_of(5) && second.is_multiple_of(5);
    let is_range = first < second && second <= 2 * first && (are_round || first <= 12 && second - first <= 3);
    let is_year = first == 20 && words::contains(YEAR_BEFORE, word_before);
    is_range && !is_year && !words::contains(ONE_THING_BEFORE, word_before)
}

fn join_dotted(found: &Match) -> Option<String> {
    let text = found.text();
    let mut parts = Vec::new();
    let mut separators = Vec::new();
    let mut cursor = 0;
    for separator in PATTERNS.separator.find_iter(text) {
        parts.push(&text[cursor..separator.start()]);
        separators.push(casefold(separator.group(1).unwrap_or_default()));
        cursor = separator.end();
    }
    parts.push(&text[cursor..]);
    // A single digit after one "point" is a decimal, which is read digit by digit later on:
    // "three point one four" is 3.14.
    let is_digit_word = |word: &str| {
        matches!(
            casefold(word).as_ref(),
            "zero" | "one" | "two" | "three" | "four" | "five" | "six" | "seven" | "eight" | "nine"
        )
    };
    if let ([separator], [whole, decimal]) = (separators.as_slice(), parts.as_slice())
        && separator == "point"
        && !whole.starts_with(is_digit)
        && is_digit_word(decimal)
    {
        return Some(text.to_owned());
    }
    let parts: Option<Vec<String>> = parts.into_iter().map(digits_of).collect();
    Some(parts?.join("."))
}

/// Whether the whole of `text` is a number in digits.
pub fn is_written_number(text: &str) -> bool {
    PATTERNS.written.full_match(text).is_some()
}

/// A number said over a selected number, as digits however small: "two" over "3" types 2.
pub fn number_over_a_number(text: String) -> String {
    let digits = words_to_digits(&text, 0.0);
    let is_around = |c| matches!(c, '.' | ',' | ';' | ':' | '!' | '?' | ' ' | '\t' | '\r' | '\n');
    if is_written_number(digits.trim_matches(is_around)) { digits } else { text }
}

/// Turns alphanumeric item labels such as "One A." into "1A." and "one a and two a" into "1a and 2a".
fn join_labels(text: &str) -> Option<String> {
    let patterns = &*PATTERNS;
    let labels: Vec<(usize, usize, String, String)> = patterns
        .label
        .find_iter(text)
        .filter(|found| !patterns.number_before.is_in(&text[..found.start()]))
        .filter_map(|found| {
            Some((found.start(), found.end(), found.named("number")?.to_owned(), found.named("letter")?.to_owned()))
        })
        .collect();
    if labels.is_empty() {
        return Some(text.to_owned());
    }
    let several = labels.len() > 1;
    let mut result = text.to_owned();
    let is_stray = |c| matches!(c, '.' | ',' | ';' | ':' | '!' | '?' | ' ' | '\t' | '\r' | '\n');
    for (start, end, number, letter) in labels.into_iter().rev() {
        let alone = trim(&result[..start]).is_empty() && result[end..].trim_matches(is_stray).is_empty();
        let is_upper = !letter.is_empty() && letter.chars().all(char::is_uppercase);
        if several || alone || is_upper || patterns.label_word_before.is_in(&result[..start]) {
            let digits = digits_of(&number)?;
            result.replace_range(start..end, &format!("{digits}{letter}"));
        }
    }
    Some(result)
}

/// Mends a misheard number ("To a" right after "1A" -> "2A") when it continues the previous label.
pub fn next_label(text: &str, context: &CaretContext) -> String {
    let patterns = &*PATTERNS;
    let (Some(said), Some(last)) =
        (patterns.misheard_label.full_match(text), patterns.label_at_end.find(&context.before))
    else {
        return text.to_owned();
    };
    let (Some(said_number), Some(said_letter), Some(last_number), Some(last_letter)) = (
        said.named("number"),
        said.named("letter").and_then(|s| s.chars().next()),
        last.named("number").and_then(parse_decimal_i32),
        last.named("letter").and_then(|s| s.chars().next()),
    ) else {
        return text.to_owned();
    };
    let number = match casefold(said_number).as_ref() {
        "to" | "too" => 2,
        "for" => 4,
        "ate" => 8,
        _ => return text.to_owned(),
    };
    let steps =
        (number - last_number, said_letter.to_ascii_lowercase() as i32 - last_letter.to_ascii_lowercase() as i32);
    if steps != (1, 0) && steps != (0, 1) {
        return text.to_owned();
    }
    let letter =
        if last_letter.is_uppercase() { said_letter.to_ascii_uppercase() } else { said_letter.to_ascii_lowercase() };
    format!("{number}{letter}{}", said.named("end").unwrap_or_default())
}

fn parse_decimal_i32(text: &str) -> Option<i32> {
    if text.is_empty() {
        return None;
    }
    let mut value: i32 = 0;
    for ch in text.chars() {
        let digit = i32::from(crate::unicode::decimal_value(ch)?);
        value = value.checked_mul(10)?.checked_add(digit)?;
    }
    Some(value)
}

/// Formats a lone small number ("Two." -> "2.") when it is not inserted inside a sentence.
pub fn number_on_its_own(text: &str, context: &CaretContext) -> String {
    if !trim(&context.selected).is_empty()
        || PATTERNS.small_number.full_match(text).is_none()
        || !PATTERNS.ended_before.is_in(&context.before)
        || text_follows_on_the_line(context)
    {
        return text.to_owned();
    }
    number_over_a_number(text.to_owned())
}
