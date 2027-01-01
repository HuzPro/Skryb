//! Full stops the engine nearly wrote as something else: a question mark at the end, a comma in a pause.

use serde_json::Value;

/// The engine's own odds of "?" over "." from which a full stop becomes a question mark.
pub const QUESTION_THRESHOLD: f64 = 0.3;
/// The lower bar for a sentence that opens like a question or ends with a tag such as ", right".
pub const CUE_QUESTION_THRESHOLD: f64 = 0.12;
const COMMA_THRESHOLD: f64 = 0.4;
const CONJUNCTION_COMMA_THRESHOLD: f64 = 0.3;

const QUESTION_STARTERS: &[&str] = &[
    "what",
    "who",
    "where",
    "when",
    "why",
    "how",
    "which",
    "whose",
    "whom",
    "can",
    "could",
    "would",
    "should",
    "will",
    "do",
    "does",
    "did",
    "is",
    "are",
    "was",
    "were",
    "am",
    "have",
    "has",
    "had",
    "may",
    "might",
    "shall",
    "isn't",
    "aren't",
    "wasn't",
    "weren't",
    "don't",
    "doesn't",
    "didn't",
    "can't",
    "couldn't",
    "wouldn't",
    "shouldn't",
    "won't",
    "haven't",
    "hasn't",
    "hadn't",
];
const QUESTION_TAGS: &[&str] = &[
    "right",
    "yeah",
    "no",
    "huh",
    "eh",
    "okay",
    "ok",
    "isn't it",
    "aren't they",
    "don't you",
    "doesn't it",
    "didn't you",
    "can't we",
    "wouldn't it",
    "won't it",
    "shouldn't it",
    "is it",
    "are they",
    "do you",
    "did you",
    "would you",
];
const ABBREVIATIONS: &[&str] =
    &["mr", "mrs", "ms", "dr", "prof", "sr", "jr", "vs", "etc", "inc", "ltd", "corp", "approx", "dept", "est"];
const CONTINUATIONS: &[&str] = &[
    "and", "but", "so", "or", "because", "which", "while", "although", "though", "whereas", "unless", "until", "since",
];

/// One full stop in the text, with the odds the engine gave the marks it could have been.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Mark {
    /// Byte offset in the text.
    pub offset: usize,
    pub dot: f64,
    pub question: f64,
    pub comma: f64,
    pub is_final: bool,
}

impl Mark {
    /// The marks in the engine's JSON; what isn't one is left out.
    pub fn parse_all(json: &[u8]) -> Vec<Mark> {
        let Ok(Value::Array(items)) = serde_json::from_slice(json) else {
            log::warn!("Ignoring malformed punctuation marks from the engine.");
            return Vec::new();
        };
        items.iter().filter_map(Mark::parse).collect()
    }

    fn parse(item: &Value) -> Option<Mark> {
        let odds = |name: &str| item[name].as_f64().filter(|p| p.is_finite() && *p > 0.0);
        Some(Mark {
            offset: usize::try_from(item["offset"].as_i64()?).ok()?,
            dot: odds("p_dot").unwrap_or(0.0),
            question: odds("p_question").unwrap_or(0.0),
            comma: odds("p_comma").unwrap_or(0.0),
            is_final: item["is_final"].as_bool().unwrap_or(false),
        })
    }

    fn question_share(&self) -> f64 {
        share(self.question, self.dot)
    }
}

fn share(odds: f64, against: f64) -> f64 {
    let both = odds + against;
    if both > 0.0 { odds / both } else { 0.0 }
}

/// `\w` as Python has it, where vowel signs and other combining marks are no part of a word.
pub(crate) fn is_word(c: char) -> bool {
    c == '_' || c.is_numeric() || is_letter(c)
}

fn is_letter(c: char) -> bool {
    c.is_alphabetic() && !unicode_normalization::char::is_combining_mark(c)
}

/// The text with the full stops corrected that the engine's odds speak against.
pub fn apply(text: &str, marks: &[Mark], threshold: f64, language: Option<&str>) -> String {
    let resolved = resolve(text, marks);
    if resolved.is_empty() {
        return text.to_owned();
    }
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let sentence = Text { text, chars: &chars };
    let (question_mark, comma_mark) = if language == Some("ar") { ("؟", "،") } else { ("?", ",") };
    let mut capitals = None;
    let mut out = String::with_capacity(text.len() + 8);
    let mut cursor = 0;
    let mut last = None;
    for mark in resolved {
        let at = mark.offset;
        if last == Some(at) || at < cursor {
            continue;
        }
        last = Some(at);
        if sentence.is_protected(at) {
            continue;
        }
        let is_final = mark.is_final || text[at + 1..].trim().is_empty();
        let bar = if has_question_cue(&text[..at]) { threshold.min(CUE_QUESTION_THRESHOLD) } else { threshold };
        if mark.question_share() >= bar && (is_final || mark.question >= mark.comma) {
            out.push_str(&text[cursor..at]);
            out.push_str(question_mark);
            cursor = at + 1;
            continue;
        }
        let Some((start, word)) = next_word(text, at + 1).filter(|_| !is_final) else { continue };
        let continues = CONTINUATIONS.contains(&word.to_lowercase().as_str());
        let bar = if continues { CONJUNCTION_COMMA_THRESHOLD } else { COMMA_THRESHOLD };
        if share(mark.comma, mark.dot) < bar {
            continue;
        }
        let capitals = capitals.get_or_insert_with(|| capitals_inside_sentences(&chars, text));
        out.push_str(&text[cursor..at]);
        out.push_str(comma_mark);
        out.push_str(&text[at + 1..start]);
        out.push_str(&uncapitalized(word, capitals));
        cursor = start + word.len();
    }
    out.push_str(&text[cursor..]);
    out
}

/// The engine's odds that the text ends in a question.
pub fn final_question_probability(text: &str, marks: &[Mark]) -> Option<f64> {
    let is_final = |mark: &&&Mark| mark.is_final || text[mark.offset + 1..].trim().is_empty();
    resolve(text, marks).iter().rev().find(is_final).map(|mark| mark.question_share())
}

fn resolve<'a>(text: &str, marks: &'a [Mark]) -> Vec<&'a Mark> {
    let is_dot = |mark: &&Mark| text.as_bytes().get(mark.offset) == Some(&b'.');
    let mut found: Vec<&Mark> = marks.iter().filter(is_dot).collect();
    found.sort_by_key(|mark| mark.offset);
    found
}

struct Text<'a> {
    text: &'a str,
    chars: &'a [(usize, char)],
}

impl Text<'_> {
    /// A full stop that is part of a number, an abbreviation, an ellipsis or a name such as "e.g.".
    fn is_protected(&self, byte: usize) -> bool {
        let Ok(at) = self.chars.binary_search_by_key(&byte, |(offset, _)| *offset) else { return true };
        if at == 0 {
            return true;
        }
        let (before, after) = (self.chars[at - 1].1, self.chars.get(at + 1).map(|(_, c)| *c));
        if before == '.' || before.is_whitespace() || after == Some('.') {
            return true;
        }
        if after.is_some_and(|c| !c.is_whitespace() && !"\"')]".contains(c)) {
            return true;
        }
        if at >= 2 && is_letter(before) && self.chars[at - 2].1 == '.' {
            return true;
        }
        let letters = self.chars[..at].iter().rev().take_while(|(_, c)| is_letter(*c)).count();
        let start = at - letters;
        let word = &self.text[self.chars[start].0..byte];
        letters > 0
            && (start == 0 || !is_word(self.chars[start - 1].1) || self.chars[start - 1].1 == '_')
            && ABBREVIATIONS.contains(&word.to_lowercase().as_str())
    }
}

/// Whether the sentence that ends `before` opens like a question or closes with a question tag.
pub(crate) fn has_question_cue(before: &str) -> bool {
    let start = before.rfind(['.', '?', '!', '؟', '\n']);
    let start = start.map_or(0, |at| at + before[at..].chars().next().map_or(1, char::len_utf8));
    let sentence = before[start..].trim();
    let Some(first) = sentence.split_whitespace().next() else { return false };
    if ends_with_question_tag(sentence) {
        return true;
    }
    let first = first.trim_start_matches(['"', '\'', '(', '[', '“', '‘']).trim_end_matches([',', ';', ':']);
    QUESTION_STARTERS.contains(&first.replace('’', "'").to_lowercase().as_str())
}

fn ends_with_question_tag(sentence: &str) -> bool {
    let sentence = sentence.to_lowercase();
    let after_comma = |tag: &&str| sentence.strip_suffix(*tag).is_some_and(|rest| rest.trim_end().ends_with(','));
    QUESTION_TAGS.iter().any(after_comma)
}

fn next_word(text: &str, from: usize) -> Option<(usize, &str)> {
    let rest = &text[from..];
    let word = rest.trim_start_matches([' ', '\t']);
    let start = from + rest.len() - word.len();
    if start == from || !word.chars().next().is_some_and(is_word) {
        return None;
    }
    Some((start, &word[..word_length(word)]))
}

fn word_length(text: &str) -> usize {
    text.find(|c| !is_word(c) && c != '\'' && c != '’').unwrap_or(text.len())
}

/// Words that have a capital in the middle of a sentence, so they are names.
fn capitals_inside_sentences<'a>(chars: &[(usize, char)], text: &'a str) -> Vec<&'a str> {
    let opens = |w: &&[(usize, char)]| {
        w[1].1 == ' ' && w[2].1.is_ascii_uppercase() && (is_word(w[0].1) || ",;:".contains(w[0].1))
    };
    let word = |w: &[(usize, char)]| &text[w[2].0..][..word_length(&text[w[2].0..])];
    chars.windows(3).filter(opens).map(word).collect()
}

fn uncapitalized(word: &str, names: &[&str]) -> String {
    let mut letters = word.chars();
    let first = letters.next().unwrap_or_default();
    let is_i = word == "I" || word.starts_with("I'") || word.starts_with("I’");
    if is_i || names.contains(&word) || letters.clone().any(char::is_uppercase) {
        return word.to_owned();
    }
    first.to_lowercase().chain(letters).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mark(text: &str, nth: usize, dot: f64, question: f64, comma: f64) -> Mark {
        let offset = text.match_indices('.').nth(nth).unwrap().0;
        Mark { offset, dot, question, comma, is_final: false }
    }

    fn applied(text: &str, marks: &[Mark]) -> String {
        apply(text, marks, QUESTION_THRESHOLD, None)
    }

    #[test]
    fn a_final_full_stop_heard_as_a_question_becomes_one() {
        let text = "You left the keys at home.";
        assert_eq!(applied(text, &[mark(text, 0, 0.6, 0.4, 0.0)]), "You left the keys at home?");
        assert_eq!(applied(text, &[mark(text, 0, 0.8, 0.2, 0.0)]), text);
    }

    #[test]
    fn a_question_word_or_a_tag_lowers_the_bar() {
        for text in ["Where did it go.", "It works now, right.", "“Can’t you come."] {
            let odds = [mark(text, 0, 0.85, 0.15, 0.0)];
            assert_eq!(applied(text, &odds), text.replace('.', "?"));
        }
    }

    #[test]
    fn a_pause_in_the_middle_of_a_sentence_becomes_a_comma_and_the_next_word_loses_its_capital() {
        let text = "We went to the shop. And bought bread.";
        assert_eq!(applied(text, &[mark(text, 0, 0.6, 0.0, 0.3)]), "We went to the shop, and bought bread.");
    }

    #[test]
    fn a_name_and_the_word_i_keep_their_capitals_after_the_comma() {
        let text = "I asked Zorblat first. Zorblat said no. I agreed.";
        let odds = [mark(text, 0, 0.4, 0.0, 0.5), mark(text, 1, 0.4, 0.0, 0.5)];
        assert_eq!(applied(text, &odds), "I asked Zorblat first, Zorblat said no, I agreed.");
    }

    #[test]
    fn dots_in_abbreviations_numbers_and_ellipses_stay() {
        for text in ["Ask Dr. Quill about it", "It is 3.5 metres", "Well... maybe", "See e.g. the list"] {
            let all: Vec<Mark> = (0..text.matches('.').count()).map(|n| mark(text, n, 0.1, 0.8, 0.8)).collect();
            assert_eq!(applied(text, &all), text);
        }
    }

    #[test]
    fn arabic_gets_its_own_marks() {
        let text = "هل وصلت.";
        assert_eq!(apply(text, &[mark(text, 0, 0.2, 0.8, 0.0)], 0.3, Some("ar")), "هل وصلت؟");
    }

    #[test]
    fn offsets_count_bytes_and_wrong_ones_are_ignored() {
        let text = "Café crème brûlée ist fertig.";
        assert_eq!(applied(text, &[mark(text, 0, 0.1, 0.9, 0.0)]), "Café crème brûlée ist fertig?");
        let odd = [Mark { offset: 4, question: 1.0, ..Mark::default() }, Mark { offset: 9999, ..Mark::default() }];
        assert_eq!(applied(text, &odd), text);
        assert_eq!(applied("", &odd), "");
    }

    #[test]
    fn json_that_is_no_list_or_holds_odd_values_does_no_harm() {
        assert!(Mark::parse_all(b"{}").is_empty());
        assert!(Mark::parse_all(b"\xff").is_empty());
        let odd = br#"[1, {"offset": true}, {"offset": -1}, {"offset": 3, "p_dot": "x", "p_question": 0.5}]"#;
        assert_eq!(Mark::parse_all(odd), [Mark { offset: 3, question: 0.5, ..Mark::default() }]);
    }
}
