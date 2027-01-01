use std::cell::OnceCell;
use std::sync::LazyLock;

use super::{can_follow_a_comma, is_deliberate_capital, last_word};
use crate::pattern::Pattern;
use crate::unicode::{casefold, is_word, with_first_lower};
use crate::words::{self, NEVER_FINAL, PAUSE_ONLY_BEFORE_MORE};

pub static PAUSE_MARK: LazyLock<Pattern> = LazyLock::new(|| {
    Pattern::new(r"(?P<word>(?<![\w'’])[^\W\d_]+)(?P<mark>[.?])(?:[ \t]+(?P<next>\w[\w'’]*)|[ \t]*$)")
        .expect("a valid pattern")
});

/// Carries a sentence on through a mark the transcriber put at a pause.
///
/// Only after a word no sentence ends on, and never after a sentence's first word, where "And?" is
/// a question of its own. The next word drops its capital unless it is a name. At the end of a
/// dictation the mark goes and a space stays, so the next dictation carries the sentence on. With
/// `trail_off` a full stop before more words becomes "...", as the pause is typed.
pub fn join_pause_breaks(text: &str, trail_off: bool) -> String {
    let names = OnceCell::new();
    let joined = PAUSE_MARK.replace_all(text, |found| {
        let word = found.named("word").unwrap_or_default();
        let is_full_stop = found.named("mark") == Some(".");
        let next = found.named("next");
        let before = &text[..found.start()];
        let trails_off = trail_off && is_full_stop && next.is_some();
        if !is_pause(before, word, is_full_stop, next.is_some()) && !(trails_off && is_trail_off(before, word)) {
            return found.text().to_owned();
        }
        let Some(next) = next else {
            return format!("{word} ");
        };
        // After "..." a capital reads fine, so a word that may be a name keeps it.
        let may_be_name = trails_off && !can_follow_a_comma(next);
        let keeps_capital = may_be_name
            || is_deliberate_capital(next)
            || names.get_or_init(|| capitalized_mid_sentence(text)).contains(&next);
        let next = if keeps_capital { next.to_owned() } else { with_first_lower(next) };
        format!("{word}{} {next}", if trails_off { "..." } else { "" })
    });
    joined.into_owned()
}

/// Words a speaker trails off on without the sentence being broken: "It just... never loads."
fn is_trail_off(before: &str, word: &str) -> bool {
    last_word(before)
        .is_some_and(|previous| matches!(word, "just" | "every") || word == "then" && casefold(previous) == "and")
}

fn is_pause(before: &str, word: &str, is_full_stop: bool, has_more: bool) -> bool {
    // "Do you want tea or?" ends a dictation as a real question.
    if !is_full_stop && !has_more {
        return false;
    }
    let is_pause_word = if words::contains(PAUSE_ONLY_BEFORE_MORE, word) {
        is_full_stop && has_more
    } else {
        words::contains(NEVER_FINAL, word)
    };
    is_pause_word && last_word(sentence_so_far(before)).is_some_and(|previous| !completes(&casefold(previous), word))
}

fn sentence_so_far(before: &str) -> &str {
    let before = before.strip_suffix('\n').unwrap_or(before);
    before.rsplit(['.', '!', '?', '\n']).next().unwrap_or_default()
}

/// Whether the word before makes `word` a real ending: "It took a while. Next", "As if. Whatever."
fn completes(previous: &str, word: &str) -> bool {
    match word {
        "while" => matches!(
            previous,
            "a" | "the" | "little" | "long" | "short" | "good" | "brief" | "some" | "this" | "that" | "whole"
        ),
        "if" => previous == "as",
        "since" => previous == "ever",
        "between" => previous == "in",
        // "what it looks like", and "you'd like", whose last word reads as "d".
        "like" => matches!(previous, "look" | "looks" | "looked" | "sound" | "sounds" | "d"),
        "through" => {
            matches!(previous, "it" | "this" | "that" | "them" | "me" | "us" | "go" | "goes" | "going" | "went")
        }
        _ => false,
    }
}

/// Capitalized words that follow another word, so are names and not sentence starts.
fn capitalized_mid_sentence(text: &str) -> Vec<&str> {
    let mut names = Vec::new();
    for (at, _) in text.match_indices(' ') {
        let follows = |c: char| is_word(c) || matches!(c, ',' | ';' | ':');
        let rest = &text[at + 1..];
        if !text[..at].ends_with(follows) || !rest.starts_with(|c: char| c.is_ascii_uppercase()) {
            continue;
        }
        let end = rest.find(|c| !is_word(c) && !matches!(c, '\'' | '’')).unwrap_or(rest.len());
        names.push(&rest[..end]);
    }
    names
}
