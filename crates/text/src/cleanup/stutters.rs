use std::sync::LazyLock;

use super::{pattern, plain};
use crate::language::is_number_word;
use crate::pattern::{Match, Pattern};
use crate::unicode::{is_word, split_words, with_first_upper};
use crate::words::{
    self, CONTRACTIONS, KEPT_WHEN_REPEATED, RESTARTED_OVER_A_COMMA, STARTS_A_PHRASE, STUTTERED, STUTTERED_OVER_A_COMMA,
};

pub struct Patterns {
    word: Pattern,
    phrase: Pattern,
    opens_a_sentence: Pattern,
}

pub static PATTERNS: LazyLock<Patterns> = LazyLock::new(|| {
    let phrase_word = r"[^\W\d_][\w'’]*";
    Patterns {
        word: pattern(r"(?<![\w'’-])(\w+(?:['’]\w+)?)(?:,?[ \t]+\1)+(?![\w'’-])"),
        phrase: pattern(&format!(
            r"(?<![\w'’-])({phrase_word}(?:[ \t]+{phrase_word}){{1,3}})(?:,?[ \t]+\1)+(?![\w'’-])"
        )),
        // Where "it" opens a sentence, "it, it" is a stutter. Anywhere else the first one closes a
        // sentence: "when you click on it, it plays".
        opens_a_sentence: pattern(concat!(
            r"(?:^|[^\w\s'’]|(?:^|[^\w\s'’][ \t]*)like|\b(?:and|but|or|so|then|as|if|when|because",
            r"|that|than|since|while|until|whether|how|where|why|would|will|can|could|does|did",
            r"|should|though|although|yeah|yes|no|well|okay|oh|now|maybe))[ \t]*$",
        )),
    }
});

/// Drops accidental repeats: "the the", "for the, for the" and "I want, I want to go".
pub fn collapse_stutters(text: &str) -> String {
    let collapsed = PATTERNS.word.replace_all(text, |found| collapse_word(text, found));
    let collapsed = PATTERNS.phrase.replace_all(&collapsed, |found| collapse_phrase(&collapsed, found));
    let lines: Vec<String> = collapsed.split('\n').map(drop_repeats).collect();
    lines.join("\n")
}

fn collapse_word(text: &str, found: &Match) -> String {
    let once = found.group(1).unwrap_or_default();
    let (word, over_a_comma) = (plain(once), found.text().contains(','));
    let is_restart = || words::contains(CONTRACTIONS, &word) || words::contains(RESTARTED_OVER_A_COMMA, &word);
    if !words::contains(STUTTERED, &word) && !(over_a_comma && is_restart()) {
        return found.text().to_owned();
    }
    if over_a_comma && closes_and_opens(text, found, &word) {
        return format!("{once}, {word}");
    }
    once.to_owned()
}

/// Whether both are meant: "when you click on it, it plays", "unless you, you know, have it".
fn closes_and_opens(text: &str, doubled: &Match, word: &str) -> bool {
    /// How much before the word can tell that it opens a sentence.
    const REACH: usize = 14;
    if word == "you" {
        return text[doubled.end()..].starts_with(" know");
    }
    if word != "it" {
        return false;
    }
    let before = &text[..doubled.start()];
    let from = before.char_indices().nth_back(REACH - 1).map_or(0, |(at, _)| at);
    !PATTERNS.opens_a_sentence.is_in_from(before, from)
}

fn collapse_phrase(text: &str, found: &Match) -> String {
    let phrase = found.group(1).unwrap_or_default();
    // "If it's there, it's there." closes on the repeat.
    let closes = found.text().contains(',') && text[found.end()..].starts_with(['.', '?', '!']);
    if is_stutter_phrase(phrase) && !closes { phrase.to_owned() } else { found.text().to_owned() }
}

fn is_stutter_phrase(phrase: &str) -> bool {
    let words: Vec<String> = split_words(phrase).map(plain).collect();
    let leans = |word: &String| words::contains(STARTS_A_PHRASE, word);
    words.first().is_some_and(leans)
        && words.iter().any(|word| *word != words[0])
        && words.iter().filter(|word| leans(word)).count() >= 2
}

struct Token {
    text: String,
    /// The word alone, in lower case.
    key: String,
}

impl Token {
    fn new(text: String) -> Token {
        let is_kept = |c: &char| is_word(*c) || *c == '\'';
        let key = text.to_lowercase().chars().filter(is_kept).collect();
        Token { text, key }
    }
}

/// Drops an accidental immediate repeat of one to four words, keeping the second copy, which
/// carries the sentence on.
fn drop_repeats(line: &str) -> String {
    let mut kept: Vec<Token> = Vec::new();
    for word in line.split(' ') {
        kept.push(Token::new(word.to_owned()));
        let size = (1..=4).rev().find(|size| kept.len() >= 2 * size && is_accidental_repeat(&kept, *size));
        if let Some(size) = size {
            drop_first_copy(&mut kept, size);
        }
    }
    let words: Vec<&str> = kept.iter().map(|token| token.text.as_str()).collect();
    words.join(" ")
}

fn is_accidental_repeat(tokens: &[Token], size: usize) -> bool {
    let start = tokens.len() - 2 * size;
    let (first, second) = tokens[start..].split_at(size);
    let is_same = |a: &[Token], b: &[Token]| a.iter().map(|t| &t.key).eq(b.iter().map(|t| &t.key));
    if !is_same(first, second) || second.iter().any(|token| token.key.is_empty()) {
        return false;
    }
    let is_kept = |token: &Token| words::contains(KEPT_WHEN_REPEATED, &token.key) || is_number_word(&token.key);
    if second.iter().any(is_kept) {
        return false;
    }
    let only_word = (size == 1).then_some(second[0].key.as_str());
    // A name said that way: "Bora Bora".
    let has_capital = |token: &Token| token.text.starts_with(char::is_uppercase);
    if second.iter().all(has_capital) && only_word != Some("i") {
        return false;
    }
    let around: Vec<&str> = tokens[start.saturating_sub(1)..].iter().map(|token| token.key.as_str()).collect();
    if around.join(" ").contains("time to time") {
        return false;
    }
    // "If it's there, it's there." closes on the repeat; "I want, I want to go" runs on.
    if first[size - 1].text.ends_with(',') && second[size - 1].text.ends_with(['.', '?', '!', ',']) {
        return false;
    }
    // "It sank lower and lower, and stopped."
    let gains_a_comma = first[..size - 1]
        .iter()
        .zip(&second[..size - 1])
        .any(|(once, again)| again.text.ends_with(',') && !once.text.ends_with(','));
    if gains_a_comma {
        return false;
    }
    if let Some(word) = only_word
        && first[0].text.ends_with([',', ';', ':'])
        && !words::contains(STUTTERED_OVER_A_COMMA, word)
    {
        return false;
    }
    // Two sentences that each stand ("That's it. It was"), and spelled letters ("L L M").
    let ends_a_sentence = |token: &Token| token.text.ends_with(['.', '?', '!', '"']);
    let is_letter = |token: &Token| token.key.chars().nth(1).is_none() && !matches!(token.key.as_str(), "i" | "a");
    if first.iter().any(ends_a_sentence) || second.iter().any(is_letter) {
        return false;
    }
    // Deliberate doubling in Urdu and Hindi script.
    if second.iter().any(|token| token.key.chars().any(|c| c > '\u{24f}')) {
        return false;
    }
    // Three or more in a row is emphasis: "always, always, always".
    let is_third = start >= size && is_same(&tokens[start - size..start], second);
    !is_third
}

fn drop_first_copy(tokens: &mut Vec<Token>, size: usize) {
    let start = tokens.len() - 2 * size;
    let opened_sentence = tokens[start].text.starts_with(char::is_uppercase);
    tokens.drain(start..start + size);
    let first = &mut tokens[start];
    if opened_sentence && !first.text.starts_with(char::is_uppercase) {
        *first = Token::new(with_first_upper(&first.text));
    }
}
