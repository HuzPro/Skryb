use std::sync::LazyLock;

use super::{pattern, plain};
use crate::pattern::{Match, Pattern};
use crate::unicode::{is_alphanumeric, is_space, is_word};
use crate::words::{self, ENDS_NO_CLAUSE};

pub struct Patterns {
    filler: Pattern,
    ah: Pattern,
}

pub static PATTERNS: LazyLock<Patterns> = LazyLock::new(|| {
    // Not the one in "uh-huh".
    let filler = r"(?<!\w)(?<!\w-)(?:um+|uh+|erm+)(?!\w|-\w)";
    Patterns {
        filler: pattern(&format!(r"{filler}(?:,?[ \t]+{filler})*")), ah: pattern(r"(?<![\w'’-])ah+(?![\w'’-])")
    }
});

struct Cut {
    start: usize,
    end: usize,
    /// The capital that the next word takes over.
    capital: String,
}

/// Drops "um", "uh", "erm" and an "ah" that is set off, with the comma or full stop they came with.
pub fn remove_fillers(text: &str) -> String {
    let fillers = PATTERNS.filler.find_iter(text);
    let set_off = PATTERNS.ah.find_iter(text).filter(|found| is_set_off(text, found));
    let mut cuts: Vec<Cut> = fillers.chain(set_off).map(|found| cut_around(text, &found)).collect();
    if cuts.is_empty() {
        return text.to_owned();
    }
    cuts.sort_by_key(|cut| (cut.start, std::cmp::Reverse(cut.end)));
    let mut kept = String::with_capacity(text.len());
    let mut cursor = 0;
    for cut in &cuts {
        if cut.start < cursor {
            continue;
        }
        kept.push_str(&text[cursor..cut.start]);
        kept.push_str(&cut.capital);
        cursor = cut.end;
    }
    kept.push_str(&text[cursor..]);
    kept
}

fn is_blank(c: char) -> bool {
    matches!(c, ' ' | '\t')
}

/// "ah" is a filler only beside a comma or a sentence edge.
fn is_set_off(text: &str, found: &Match) -> bool {
    let is_edge = |c: char| matches!(c, '.' | '!' | '?' | ',' | '\n');
    let before = text[..found.start()].trim_end_matches(is_blank);
    let after = text[found.end()..].trim_start_matches(is_blank);
    before.is_empty() || before.ends_with(is_edge) || after.is_empty() || after.starts_with(is_edge)
}

fn cut_around(text: &str, found: &Match) -> Cut {
    let (start, end) = (found.start(), found.end());
    let cut = |start: usize, end: usize| Cut { start, end, capital: String::new() };
    let before = text[..start].trim_end_matches(is_blank);
    let after = &text[end..];
    if before.is_empty() || before.ends_with(['.', '!', '?', '\n']) {
        return cut_at_sentence_start(text, start, end);
    }
    let comma_follows = after.starts_with(',');
    if let Some(clause) = before.strip_suffix(',') {
        if ends_no_clause(clause) {
            return cut(clause.len(), end + usize::from(comma_follows));
        }
        let ends_the_clause = !after.starts_with(is_alphanumeric) && !after.starts_with(is_space);
        if !comma_follows && ends_the_clause {
            return cut(clause.len(), end);
        }
    }
    if comma_follows {
        return cut(start, past_blank(text, end + 1));
    }
    if after.starts_with(is_blank) {
        return cut(start, end + 1);
    }
    let start = start - usize::from(text[..start].ends_with(is_blank));
    cut(start, end)
}

/// A filler that opens a sentence goes with its mark ("Um. Yeah." is "Yeah."), and the next word
/// takes the capital.
fn cut_at_sentence_start(text: &str, start: usize, end: usize) -> Cut {
    let has_mark = text[end..].starts_with([',', '.', '!', '?']);
    let stop = past_blank(text, end + usize::from(has_mark));
    let next = text[stop..].chars().next().filter(|c| c.is_lowercase());
    Cut {
        start,
        end: stop + next.map_or(0, char::len_utf8),
        capital: next.into_iter().flat_map(char::to_uppercase).collect(),
    }
}

fn past_blank(text: &str, at: usize) -> usize {
    at + usize::from(text[at..].starts_with(is_blank))
}

fn ends_no_clause(clause: &str) -> bool {
    /// The longest word in the list and more.
    const REACH: usize = 12;
    let clause_start = clause.char_indices().nth_back(REACH - 1).map_or(0, |(at, _)| at);
    let reach = &clause[clause_start..];
    let reach = reach.strip_suffix('\n').unwrap_or(reach);
    let before = reach.trim_end_matches(|c| is_word(c) || matches!(c, '\'' | '’'));
    let word = &reach[before.len()..];
    !word.is_empty() && words::contains(ENDS_NO_CLAUSE, &plain(word))
}
