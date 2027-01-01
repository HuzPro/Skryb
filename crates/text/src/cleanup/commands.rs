use std::sync::LazyLock;

use super::pattern;
use crate::pattern::Pattern;
use crate::unicode::{casefold, is_space, is_word, split_words, trim_start, with_first_upper};

#[derive(Clone, Copy, PartialEq)]
enum Spacing {
    /// Sits against the word before it.
    Punctuation,
    /// Sits against the word after it.
    Opener,
    Break,
}

struct Command {
    spoken: &'static str,
    typed: &'static str,
    spacing: Spacing,
    capital_after: bool,
}

const fn command(spoken: &'static str, typed: &'static str, spacing: Spacing, capital_after: bool) -> Command {
    Command { spoken, typed, spacing, capital_after }
}

static COMMANDS: &[Command] = &[
    command("question mark", "?", Spacing::Punctuation, true),
    command("exclamation mark", "!", Spacing::Punctuation, true),
    command("new paragraph", "\n\n", Spacing::Break, true),
    command("open paren", "(", Spacing::Opener, false),
    command("close paren", ")", Spacing::Punctuation, false),
    command("open quote", "\"", Spacing::Opener, false),
    command("close quote", "\"", Spacing::Punctuation, false),
    command("new line", "\n", Spacing::Break, false),
    command("semicolon", ";", Spacing::Punctuation, false),
    command("period", ".", Spacing::Punctuation, true),
    command("comma", ",", Spacing::Punctuation, false),
    command("colon", ":", Spacing::Punctuation, false),
    command("tab", "\t", Spacing::Break, false),
    command("dash", "-", Spacing::Punctuation, false),
];

pub struct Patterns {
    command: Pattern,
    literal: Pattern,
}

pub static PATTERNS: LazyLock<Patterns> = LazyLock::new(|| {
    let spoken: Vec<String> = COMMANDS.iter().map(|command| command.spoken.replace(' ', r"\s+")).collect();
    Patterns {
        command: pattern(&format!(r"(?<!\w)(?:{})(?!\w)", spoken.join("|"))),
        literal: pattern(r"(?<!\w)literal(?!\w)\s+"),
    }
});

enum Action<'t> {
    Type(&'static Command),
    /// "literal comma" types the word.
    Keep(&'t str),
}

/// Types "new line", "comma" and the like as what they name. `None` when a command matched that is
/// in no list, which only odd letters such as a dotless i can do.
pub fn apply_spoken_commands(text: &str) -> Option<String> {
    let actions = actions(text)?;
    if actions.is_empty() {
        return Some(text.to_owned());
    }
    let mut writer = Writer::default();
    let mut cursor = 0;
    for (start, end, action) in actions {
        writer.write_text(&text[cursor..start]);
        match action {
            Action::Type(command) => writer.write_command(command),
            Action::Keep(words) => writer.write_text(words),
        }
        cursor = end;
    }
    writer.write_text(&text[cursor..]);
    Some(writer.written)
}

fn actions(text: &str) -> Option<Vec<(usize, usize, Action<'_>)>> {
    let mut actions = Vec::new();
    for literal in PATTERNS.literal.find_iter(text) {
        if let Some(kept) = PATTERNS.command.match_at(text, literal.end()) {
            actions.push((literal.start(), kept.end(), Action::Keep(kept.text())));
        }
    }
    let escaped: Vec<(usize, usize)> = actions.iter().map(|(start, end, _)| (*start, *end)).collect();
    for found in PATTERNS.command.find_iter(text) {
        let at = found.start();
        if escaped.iter().any(|(start, end)| (*start..*end).contains(&at)) {
            continue;
        }
        let spoken = casefold(found.text());
        let command = COMMANDS.iter().find(|command| split_words(&spoken).eq(command.spoken.split(' ')))?;
        actions.push((at, found.end(), Action::Type(command)));
    }
    actions.sort_by_key(|(start, ..)| *start);
    let mut cursor = 0;
    actions.retain(|(start, end, _)| {
        let is_free = *start >= cursor;
        if is_free {
            cursor = *end;
        }
        is_free
    });
    Some(actions)
}

fn is_blank(c: char) -> bool {
    matches!(c, ' ' | '\t')
}

fn is_mark(c: char) -> bool {
    matches!(c, '.' | ',' | ';' | ':' | '!' | '?')
}

#[derive(Default)]
struct Writer {
    written: String,
    /// Where the last piece begins; only that piece gives up its trailing space.
    last_piece: usize,
    pending_space: Option<&'static str>,
    capitalize_next: bool,
    follows_mark: bool,
    ends_with_text: bool,
}

impl Writer {
    fn write_text(&mut self, text: &str) {
        let mut text = text;
        if self.follows_mark {
            text = text.trim_start_matches(|c| is_mark(c) || is_blank(c));
        }
        let mut space = "";
        if let Some(pending) = self.pending_space {
            text = trim_start(text);
            if text.is_empty() {
                return;
            }
            space = pending;
            self.pending_space = None;
        }
        if text.is_empty() {
            return;
        }
        self.last_piece = self.written.len();
        self.written.push_str(space);
        match text.find(is_word).filter(|_| self.capitalize_next) {
            Some(at) => {
                self.written.push_str(&text[..at]);
                self.written.push_str(&with_first_upper(&text[at..]));
                self.capitalize_next = false;
            }
            None => self.written.push_str(text),
        }
        self.follows_mark = false;
        self.ends_with_text = true;
    }

    fn write_command(&mut self, command: &Command) {
        let is_spoken_mark = command.typed.chars().all(is_mark);
        if is_spoken_mark && self.ends_with_text {
            self.trim_last_piece(|c| is_mark(c) || is_blank(c));
        }
        self.follows_mark = is_spoken_mark;
        self.ends_with_text = false;
        let pending = self.pending_space.take();
        self.trim_last_piece(is_blank);
        if command.spacing == Spacing::Opener {
            let needs_space = |c: char| !is_space(c) && !matches!(c, '(' | '[' | '"');
            let space = match pending {
                Some(pending) => pending,
                None if self.written.ends_with(needs_space) => " ",
                None => "",
            };
            self.written.push_str(space);
        }
        self.last_piece = self.written.len();
        self.written.push_str(command.typed);
        self.pending_space = Some(match command.spacing {
            Spacing::Punctuation => " ",
            Spacing::Opener | Spacing::Break => "",
        });
        self.capitalize_next |= command.capital_after;
    }

    fn trim_last_piece(&mut self, is_trimmed: impl Fn(char) -> bool) {
        let kept = self.written[self.last_piece..].trim_end_matches(is_trimmed).len();
        self.written.truncate(self.last_piece + kept);
    }
}
