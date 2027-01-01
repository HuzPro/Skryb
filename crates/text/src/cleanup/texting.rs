use super::{can_follow_a_comma, is_deliberate_capital};
use crate::caret::{CaretContext, is_invisible, text_follows_on_the_line};
use crate::pattern::{Pattern, escape};
use crate::unicode::{casefold, is_space, is_word, split_words, trim, trim_end, trim_start, with_first_upper};
use crate::words::{self, SEARCH_FIELD_APPS};

const MOST_SEARCH_WORDS: usize = 4;

/// The words the dictionary types the way they are texted, "idk" for "i don't know".
pub struct TextingWords {
    words: Vec<String>,
    with_stops: Pattern,
    ends_text: Pattern,
    closing_stop: Pattern,
}

impl TextingWords {
    /// `None` where there are no such words.
    pub fn new(words: Vec<String>) -> Option<TextingWords> {
        if words.is_empty() {
            return None;
        }
        let escaped: Vec<String> = words.iter().map(|word| escape(word)).collect();
        let word = format!(r"(?<![\w'’-])(?P<word>{})(?![\w'’-])", escaped.join("|"));
        let build = |pattern: String| Pattern::any_case(&pattern).ok();
        Some(TextingWords {
            words,
            with_stops: build(format!(
                r"(?P<before>(?<!\.)\.[ \t]+|[?!][ \t]+)?{word}(?P<stop>\.(?!\S)(?:[ \t]+(?P<next>\w[\w'’]*))?)?"
            ))?,
            ends_text: build(format!(r"{word}\W*$"))?,
            closing_stop: build(format!(r"{word}\.(?P<space>\s*)$"))?,
        })
    }

    fn holds(&self, word: &str) -> bool {
        let folded = casefold(word);
        self.words.iter().any(|known| *known == folded)
    }

    /// Punctuates "idk" the way it is texted, not as the sentence "I don't know." was: "It broke.
    /// idk. Fix this." is "It broke, idk, fix this." The second stop stays when the next word may
    /// be a name. An "idk" still opening a sentence takes its capital.
    pub fn join(&self, text: &str) -> String {
        let mut joined = String::with_capacity(text.len());
        let mut cursor = 0;
        while let Some(found) = self.with_stops.find_from(text, cursor) {
            let Some((word_start, word_end)) = found.named_span("word") else {
                break;
            };
            let before = found.named("before").unwrap_or_default();
            let word = &text[word_start..word_end];
            joined.push_str(&text[cursor..found.start()]);
            match before.strip_prefix('.') {
                Some(space) if found.named("stop").is_some() => {
                    joined.push(',');
                    joined.push_str(space);
                    joined.push_str(word);
                }
                _ if !before.is_empty() => {
                    joined.push_str(before);
                    joined.push_str(&with_first_upper(word));
                }
                _ => joined.push_str(word),
            }
            cursor = word_end;
            let Some((next_start, next_end)) = found.named_span("next") else {
                continue;
            };
            let next = &text[next_start..next_end];
            if !self.holds(next) && !can_follow_a_comma(next) {
                continue;
            }
            joined.push_str(", ");
            cursor = next_start;
            if !self.holds(next)
                && !is_deliberate_capital(next)
                && let Some(first) = next.chars().next()
            {
                joined.extend(first.to_lowercase());
                cursor += first.len_utf8();
            }
        }
        joined.push_str(&text[cursor..]);
        joined
    }

    /// The first word of `text` when it may be a name and lands right after an "idk" that has no
    /// full stop.
    pub fn name_after<'t>(&self, text: &'t str, before: &str) -> Option<&'t str> {
        let start = text.find(is_word)?;
        let rest = &text[start..];
        let end = rest.find(|c| !is_word(c) && !matches!(c, '\'' | '’'));
        let first = &rest[..end.unwrap_or(rest.len())];
        (!can_follow_a_comma(first) && self.ends_text.is_in(before)).then_some(first)
    }

    /// No full stop after a closing "idk", unless more text follows it on the line.
    pub fn drop_stop(&self, text: String, context: &CaretContext) -> String {
        if text_follows_on_the_line(context) {
            return text;
        }
        self.closing_stop
            .replace_all(&text, |found| {
                let part = |name| found.named(name).unwrap_or_default();
                format!("{}{}", part("word"), part("space"))
            })
            .into_owned()
    }
}

/// No full stop or trailing space after a short entry in a browser or Skryb's own window: "Open
/// data. " becomes "Open data".
///
/// Left alone when the caret sits beside text or inside a web editor, so a short sentence in a
/// message keeps its full stop.
pub fn drop_search_entry_stop(text: String, process: &str, context: &CaretContext) -> String {
    if !words::contains(SEARCH_FIELD_APPS, &trim(process).to_lowercase()) || is_prose(context) {
        return text;
    }
    let Some(entry) = trim_end(&text).strip_suffix('.') else {
        return text;
    };
    let count = split_words(entry).count();
    if count == 0 || count > MOST_SEARCH_WORDS || holds_a_sentence_end(entry) {
        return text;
    }
    let lead = &text[..text.len() - trim_start(&text).len()];
    format!("{lead}{}", trim(entry))
}

fn holds_a_sentence_end(entry: &str) -> bool {
    entry
        .match_indices(['.', '!', '?'])
        .map(|(at, _)| &entry[at + 1..])
        .any(|rest| rest.is_empty() || rest.starts_with(is_space))
}

/// Whether the surrounding text or an editor's own markers show a place for prose.
fn is_prose(context: &CaretContext) -> bool {
    [&context.before, &context.after]
        .iter()
        .any(|text| text.contains(|c| matches!(c, '\n' | '\r' | '\u{fffc}') || !is_invisible(c) && !is_space(c)))
}
