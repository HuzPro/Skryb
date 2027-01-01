//! Fitting a dictation to the text around the caret: its first letter, the space before it and the
//! full stop after it.

use std::sync::LazyLock;

use crate::pattern::Pattern;
use crate::spoken_numbers::words_to_digits;
use crate::unicode::{
    casefold, is_alphanumeric, is_digit, is_space, is_word, split_words, trim, trim_end, trim_start, with_first_upper,
};
use crate::words::{self, NOT_FIRST_IN_A_TITLE, TITLE_CONNECTORS};

/// How much of the text on each side of the caret is read.
pub const CONTEXT_CHARS: usize = 40;

/// What stands around the caret. All three empty means nothing could be read, or an empty box.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct CaretContext {
    pub before: String,
    pub selected: String,
    pub after: String,
}

/// The least words for a dictated sentence to keep its full stop over an unended selection at the
/// end of a field, and to keep its capital after a colon.
const STANDALONE_SENTENCE_WORDS: usize = 6;
const COLON_SENTENCE_WORDS: usize = 4;
const COLON_EXCLAMATION_WORDS: usize = 2;

const QUOTES_AND_BRACKETS: &[char] = &['"', '\'', '(', '[', '{', '“', '‘', ')', ']', '}', '”', '’'];
const OPENING_MARKS: &[char] = &[' ', '\t', '"', '\'', '(', '[', '{', '“', '‘'];

fn is_newline(c: char) -> bool {
    matches!(c, '\n' | '\r')
}

/// A full stop, exclamation mark or question mark, Arabic's own included.
fn is_sentence_mark(c: char) -> bool {
    matches!(c, '.' | '!' | '?' | '؟')
}

fn ends_a_sentence(c: char) -> bool {
    is_sentence_mark(c) || is_newline(c)
}

fn is_terminal_punctuation(c: char) -> bool {
    is_sentence_mark(c) || matches!(c, ',' | ';' | ':' | '،' | '؛')
}

fn is_mid_sentence_punctuation(c: char) -> bool {
    matches!(c, ',' | ';' | ':' | ')' | ']' | '}' | '،' | '؛')
}

fn follows_a_word(c: char) -> bool {
    is_terminal_punctuation(c) || matches!(c, ')' | ']' | '}' | '"' | '\'')
}

fn is_closing_mark(c: char) -> bool {
    matches!(c, ')' | ']' | '}' | '"' | '\'' | '”' | '’')
}

fn is_blank(c: char) -> bool {
    matches!(c, ' ' | '\t')
}

struct Patterns {
    prose_word: Pattern,
    list_marker: Pattern,
    slash_command_line: Pattern,
    lowercase_token: Pattern,
    number_list_end: Pattern,
    spoken_number_run: Pattern,
}

static PATTERNS: LazyLock<Patterns> = LazyLock::new(|| {
    let build = |pattern: &str| Pattern::new(pattern).expect("a valid pattern");
    Patterns {
        prose_word: build(r"\w+(?:['’-]\w+)*"),
        // "3. ", "3) ", "- ", "* " or "• " at the start of a line.
        list_marker: build(r"^[ \t]*(?:(?P<number>\d+)(?P<dot>[.)])|(?P<bullet>[-*•]))(?:[ \t]+|$)"),
        // "/plan ", "/deploy:check ".
        slash_command_line: build(r"^[ \t]*/[A-Za-z][\w:.-]*[ \t]*$"),
        // Addresses, paths, commands and handles start with a small letter on purpose.
        lowercase_token: build(r"(?i)^[ \t]*(?:https?://|www\.|/|@|#|\S+@\S+\.\S+)"),
        // "1, 2, 3" at the end of a line.
        number_list_end: build(r"(?<![\d.])\d+(?:[ \t]*,[ \t]*\d+)+[ \t]*$"),
        spoken_number_run: build(r"(?P<numbers>\d+(?:(?:[ \t]*,[ \t]*|[ \t]+)\d+)*)(?P<end>[.!?]?)"),
    }
});

/// Builds the patterns now rather than during the first dictation.
pub fn prepare() {
    LazyLock::force(&PATTERNS);
}

/// `text` as it goes in at the caret. The phrases in `preserve_case` keep their capital wherever
/// they land.
pub fn fit_to_caret(text: &str, context: &CaretContext, preserve_case: &[&str]) -> String {
    if *context == CaretContext::default() {
        return text.to_owned();
    }
    let context = context.visible();
    let item = trim(&context.selected).is_empty().then(|| last_item(&context)).flatten();
    if let Some(item) = item {
        return continue_vertical_list(text, &item, preserve_case);
    }
    let following = context.after.trim_start_matches(is_blank);
    let core = continue_number_list(trim(text), &context.before);
    let core = core.as_deref().unwrap_or(trim(text));
    let mut core = match_preceding_case(core, &context, following, preserve_case);
    let lead = lead(&core, &context);
    let trail = trailing_whitespace(&context.selected);
    let next = following.chars().next().filter(|c| !is_newline(*c));
    // Words selected without a full stop get none back, whatever follows them. Several sentences,
    // or a whole one at the end of the field, are prose of their own and keep theirs.
    let unended = replaces_words_without_an_ending(&context.selected) && !is_standalone_prose(&core, next.is_none());
    let Some(next) = next else {
        if unended && !ends_with_expressive_mark(&core) {
            core = strip_terminal_punctuation(&core).to_owned();
        }
        let trail = if trail.is_empty() { trailing_whitespace(text) } else { trail };
        return format!("{lead}{core}{trail}");
    };
    if follows_a_word(next) {
        return format!("{lead}{}{trail}", strip_terminal_punctuation(&core));
    }
    if unended || continues_the_sentence(next) || is_mid_sentence(&context, next) {
        core = strip_terminal_punctuation(&core).to_owned();
    } else if !starts_a_new_sentence(next) {
        return format!("{lead}{core}{trail}");
    }
    let is_apart = context.after.starts_with(is_space) || !trail.is_empty();
    format!("{lead}{core}{}{trail}", if is_apart { "" } else { " " })
}

pub fn text_follows_on_the_line(context: &CaretContext) -> bool {
    let after = visible(&context.after);
    !trim(first_line(&after)).is_empty()
}

impl CaretContext {
    fn visible(&self) -> CaretContext {
        CaretContext { before: visible(&self.before), selected: visible(&self.selected), after: visible(&self.after) }
    }
}

/// Without the markers web editors leave around an empty line, which the speaker cannot see, and
/// with the no-break space Chromium puts at the end of a line as a plain one.
fn visible(text: &str) -> String {
    text.chars().filter(|c| !is_invisible(*c)).map(|c| if c == '\u{a0}' { ' ' } else { c }).collect()
}

pub fn is_invisible(c: char) -> bool {
    matches!(c, '\u{feff}' | '\u{200b}' | '\u{200c}' | '\u{200d}' | '\u{2060}' | '\u{fffc}')
}

struct ListItem {
    /// What follows the number, or the whole bullet.
    marker: String,
    number: Option<u128>,
    is_empty: bool,
    on_current_line: bool,
    is_lowercase: bool,
}

/// The list item the caret sits at the end of, or on the empty line after.
fn last_item(context: &CaretContext) -> Option<ListItem> {
    if !trim(first_line(&context.after)).is_empty() {
        return None;
    }
    let lines = lines(&context.before);
    let mut index = lines.len() - 1;
    let on_current_line = !trim(lines[index]).is_empty() || index == 0;
    if !on_current_line {
        index -= 1;
    }
    // Where the reading stopped short of the start of the field, its first line may be cut off.
    if index == 0 && context.before.chars().count() >= CONTEXT_CHARS {
        return None;
    }
    let line = lines[index];
    let found = PATTERNS.list_marker.match_at(line, 0)?;
    let text = trim(&line[found.end()..]);
    let number = match found.named("number") {
        Some(digits) => Some(decimal(digits)?),
        None => None,
    };
    let sign = found.named("dot").or_else(|| found.named("bullet"))?;
    Some(ListItem {
        marker: format!("{sign} "),
        number,
        is_empty: text.is_empty(),
        on_current_line,
        is_lowercase: text.starts_with(char::is_lowercase),
    })
}

fn decimal(digits: &str) -> Option<u128> {
    digits.chars().try_fold(0u128, |value, c| {
        let digit = crate::unicode::decimal_value(c)?;
        value.checked_mul(10)?.checked_add(u128::from(digit))
    })
}

fn lines(text: &str) -> Vec<&str> {
    let mut lines = Vec::new();
    let mut rest = text;
    while let Some(end) = rest.find(is_newline) {
        lines.push(&rest[..end]);
        let is_pair = rest[end..].starts_with("\r\n");
        rest = &rest[end + if is_pair { 2 } else { 1 }..];
    }
    lines.push(rest);
    lines
}

fn first_line(text: &str) -> &str {
    text.split(is_newline).next().unwrap_or_default()
}

fn current_line(before: &str) -> &str {
    before.rsplit(is_newline).next().unwrap_or_default()
}

/// The dictation as the next items of the list the caret is in.
fn continue_vertical_list(text: &str, item: &ListItem, preserve_case: &[&str]) -> String {
    let entries: Vec<String> =
        lines(text)
            .into_iter()
            .map(|line| {
                let marker = PATTERNS.list_marker.match_at(line, 0);
                trim(&line[marker.map_or(0, |marker| marker.end())..])
            })
            .filter(|entry| !entry.is_empty())
            .map(|entry| {
                if item.is_lowercase {
                    lowercase_first_word(entry, preserve_case)
                } else {
                    capitalize_first_word(entry)
                }
            })
            .collect();
    if entries.is_empty() {
        return text.to_owned();
    }
    let fills_empty_slot = item.on_current_line && item.is_empty;
    let mut number = item.number;
    let mut continued = String::new();
    if item.on_current_line && !item.is_empty {
        continued.push('\n');
    }
    for (index, entry) in entries.iter().enumerate() {
        if index > 0 {
            continued.push('\n');
        }
        if index > 0 || !fills_empty_slot {
            number = number.map(|number| number.saturating_add(1));
            if let Some(number) = number {
                continued.push_str(&number.to_string());
            }
            continued.push_str(&item.marker);
        }
        continued.push_str(entry);
    }
    continued
}

/// Spoken numbers after "1, 2, 3" as ", 4, 5", or `None` when that does not apply.
fn continue_number_list(core: &str, before: &str) -> Option<String> {
    if !PATTERNS.number_list_end.is_in(current_line(before)) {
        return None;
    }
    let digits = words_to_digits(core, 0.0);
    let run = PATTERNS.spoken_number_run.full_match(trim(&digits))?;
    let numbers = run.named("numbers")?;
    let numbers: Vec<&str> =
        numbers.split(|c| !crate::unicode::is_decimal(c)).filter(|number| !number.is_empty()).collect();
    Some(format!(", {}{}", numbers.join(", "), run.named("end").unwrap_or_default()))
}

fn lead<'c>(core: &str, context: &'c CaretContext) -> &'c str {
    if core.starts_with(is_terminal_punctuation) {
        return "";
    }
    let selected = context.selected.as_str();
    let leading = &selected[..selected.len() - trim_start(selected).len()];
    if leading.is_empty() { glue_space(&context.before) } else { leading }
}

fn match_preceding_case(core: &str, context: &CaretContext, following: &str, preserve_case: &[&str]) -> String {
    let before = context.before.as_str();
    if before.is_empty()
        && let Some(first) = first_word(&context.selected)
    {
        return match_selection_case(core, first, preserve_case);
    }
    if at_sentence_start(before) {
        return capitalize_first_word(core);
    }
    let preceding = unwrapped(before.trim_end_matches(is_blank));
    if is_sentence_after_colon(preceding, core, following) {
        return capitalize_first_word(core);
    }
    let is_unfinished = |c: char| is_word(c) || is_mid_sentence_punctuation(c);
    if preceding.ends_with(is_unfinished) {
        return lowercase_first_word(core, preserve_case);
    }
    core.to_owned()
}

/// The case of the words a dictation replaces, with nothing read before them.
///
/// That is either the start of the field or an app that reports the selection and nothing around
/// it. The selection's own first letter answers for both, but "I" has its capital anywhere.
fn match_selection_case(core: &str, first: &str, preserve_case: &[&str]) -> String {
    if first == "I" {
        return core.to_owned();
    }
    if first.starts_with(char::is_lowercase) {
        return lowercase_first_word(core, preserve_case);
    }
    if first.starts_with(char::is_uppercase) {
        return capitalize_first_word(core);
    }
    core.to_owned()
}

pub fn at_sentence_start(before: &str) -> bool {
    if is_after_slash_command(before) {
        return true;
    }
    let preceding = unwrapped(before.trim_end_matches(is_blank));
    preceding.is_empty() || preceding.ends_with(ends_a_sentence)
}

fn is_after_slash_command(before: &str) -> bool {
    let line = current_line(before);
    if !line.trim_start_matches(is_blank).starts_with('/') {
        return false;
    }
    if line.len() == before.len() && before.chars().count() >= CONTEXT_CHARS {
        return false;
    }
    PATTERNS.slash_command_line.match_at(line, 0).is_some()
}

fn is_sentence_after_colon(preceding: &str, core: &str, following: &str) -> bool {
    let Some(before_colon) = preceding.strip_suffix(':') else {
        return false;
    };
    if before_colon.ends_with(is_digit) || following.starts_with(continues_the_sentence) {
        return false;
    }
    if holds_a_sentence_ending(core) {
        return true;
    }
    match unwrapped(trim_end(core)).chars().next_back() {
        Some('?' | '!' | '؟') => word_count(core) >= COLON_EXCLAMATION_WORDS,
        Some('.') => word_count(core) >= COLON_SENTENCE_WORDS,
        _ => false,
    }
}

fn replaces_words_without_an_ending(selected: &str) -> bool {
    selected.contains(is_word) && !unwrapped(trim(selected)).ends_with(ends_a_sentence)
}

fn is_standalone_prose(core: &str, at_end: bool) -> bool {
    holds_a_sentence_ending(core)
        || at_end
            && unwrapped(trim_end(core)).ends_with(ends_a_sentence)
            && word_count(core) >= STANDALONE_SENTENCE_WORDS
}

/// Whether the dictation is prose of its own: a sentence ends before its last word.
fn holds_a_sentence_ending(core: &str) -> bool {
    core.trim_end_matches(|c| is_terminal_punctuation(c) || c == ' ').contains(is_sentence_mark)
}

fn ends_with_expressive_mark(core: &str) -> bool {
    unwrapped(trim_end(core)).ends_with(['?', '!', '؟'])
}

fn word_count(text: &str) -> usize {
    PATTERNS.prose_word.find_iter(text).count()
}

/// Dictated between two words of one sentence with nothing selected. A capital right after the
/// caret does not start a sentence on its own, as it can be a name.
fn is_mid_sentence(context: &CaretContext, following: char) -> bool {
    trim(&context.selected).is_empty() && starts_a_new_sentence(following) && !at_sentence_start(&context.before)
}

fn continues_the_sentence(c: char) -> bool {
    c.is_lowercase() || is_digit(c)
}

fn starts_a_new_sentence(c: char) -> bool {
    c.is_uppercase() || is_newline(c)
}

fn first_word(text: &str) -> Option<&str> {
    let start = text.find(is_word)?;
    let rest = &text[start..];
    Some(&rest[..rest.find(|c| !is_word(c)).unwrap_or(rest.len())])
}

fn capitalize_first_word(core: &str) -> String {
    match core.find(is_word) {
        Some(index)
            if !first_word(core).is_some_and(is_deliberate_capital)
                && PATTERNS.lowercase_token.match_at(core, 0).is_none() =>
        {
            format!("{}{}", &core[..index], with_first_upper(&core[index..]))
        }
        _ => core.to_owned(),
    }
}

fn lowercase_first_word(core: &str, preserve_case: &[&str]) -> String {
    match core.find(is_word) {
        Some(index)
            if !first_word(core).is_some_and(is_deliberate_capital)
                && !starts_with_preserved_phrase(core, preserve_case)
                && !is_proper_title(core) =>
        {
            let lowered = crate::unicode::with_first_lower(&core[index..]);
            format!("{}{lowered}", &core[..index])
        }
        _ => core.to_owned(),
    }
}

fn is_deliberate_capital(word: &str) -> bool {
    word == "I" || word.chars().skip(1).any(char::is_uppercase)
}

fn starts_with_preserved_phrase(core: &str, preserve_case: &[&str]) -> bool {
    let trimmed = core.trim_start_matches(OPENING_MARKS);
    preserve_case.iter().any(|phrase| {
        let rest = trimmed.strip_prefix(phrase);
        !phrase.is_empty() && rest.is_some_and(|rest| !rest.starts_with(is_word))
    })
}

/// Whether `core` is nothing but a title of two to five words, like "Account Manager".
pub fn is_proper_title(core: &str) -> bool {
    let phrase = unwrapped(trim(core)).trim_end_matches(is_terminal_punctuation);
    let phrase = trim(phrase);
    if phrase.contains(|c| is_terminal_punctuation(c) || is_newline(c)) {
        return false;
    }
    let tokens: Vec<&str> = split_words(phrase).collect();
    let [first, middle @ .., last] = tokens.as_slice() else {
        return false;
    };
    let is_named = |token: &str| is_title_word(token) || is_deliberate_capital_token(token);
    tokens.len() <= 5
        && is_title_word(first)
        && first_word(first).is_some_and(|word| !words::contains(NOT_FIRST_IN_A_TITLE, &casefold(word)))
        && is_named(last)
        && middle.iter().all(|token| is_named(token) || words::contains(TITLE_CONNECTORS, &casefold(token)))
        && tokens[1..].iter().any(|token| is_title_word(token))
}

fn is_title_word(token: &str) -> bool {
    let clean = token.trim_matches(QUOTES_AND_BRACKETS);
    let mut letters = clean.split(['\'', '’']).next().unwrap_or_default().chars();
    letters.next().is_some_and(char::is_uppercase)
        && !letters.clone().any(char::is_uppercase)
        && letters.any(char::is_lowercase)
}

fn is_deliberate_capital_token(token: &str) -> bool {
    first_word(token.trim_matches(QUOTES_AND_BRACKETS)).is_some_and(is_deliberate_capital)
}

fn strip_terminal_punctuation(core: &str) -> &str {
    match trim_end(core.trim_end_matches(is_terminal_punctuation)) {
        "" => core,
        stripped => stripped,
    }
}

fn glue_space(before: &str) -> &'static str {
    let needs_space = |c: char| is_alphanumeric(c) || c == '_' || is_terminal_punctuation(c) || c == '…';
    if unwrapped(before).ends_with(needs_space) { " " } else { "" }
}

fn unwrapped(text: &str) -> &str {
    text.trim_end_matches(is_closing_mark)
}

fn trailing_whitespace(text: &str) -> &str {
    &text[trim_end(text).len()..]
}
