//! Regular expressions with Python's syntax and Python's results.
//!
//! The dictionary holds the user's own Python expressions, and the cleanup rules need look-behind
//! and "the same word again", which the usual linear-time engines leave out.

mod class;
mod parse;
mod run;
mod template;

use std::borrow::Cow;

use run::{Ending, Program, Runner, UNSET};

pub use template::Template;

pub struct Pattern {
    program: Program,
    groups: usize,
    names: Vec<(String, usize)>,
}

pub struct Match<'p, 't> {
    pattern: &'p Pattern,
    text: &'t str,
    slots: Vec<usize>,
}

impl Pattern {
    pub fn new(pattern: &str) -> Result<Pattern, String> {
        Pattern::build(pattern, false)
    }

    pub fn any_case(pattern: &str) -> Result<Pattern, String> {
        Pattern::build(pattern, true)
    }

    fn build(pattern: &str, any_case: bool) -> Result<Pattern, String> {
        let parsed = parse::parse(pattern, any_case)?;
        Ok(Pattern { program: Program::new(&parsed.root, parsed.groups), groups: parsed.groups, names: parsed.names })
    }

    pub fn find<'p, 't>(&'p self, text: &'t str) -> Option<Match<'p, 't>> {
        self.find_from(text, 0)
    }

    /// The first match from `from` on; what stands before it still counts for look-behind.
    pub fn find_from<'p, 't>(&'p self, text: &'t str, from: usize) -> Option<Match<'p, 't>> {
        let mut runner = Runner::new(&self.program, text);
        let (start, end) = runner.search(from, false)?;
        Some(self.found(text, runner.slots, start, end))
    }

    pub fn is_in(&self, text: &str) -> bool {
        self.is_in_from(text, 0)
    }

    pub fn is_in_from(&self, text: &str, from: usize) -> bool {
        Runner::new(&self.program, text).search(from, false).is_some()
    }

    pub fn match_at<'p, 't>(&'p self, text: &'t str, at: usize) -> Option<Match<'p, 't>> {
        self.anchored(text, at, Ending::Anywhere)
    }

    pub fn full_match<'p, 't>(&'p self, text: &'t str) -> Option<Match<'p, 't>> {
        self.anchored(text, 0, Ending::AtTextEnd)
    }

    fn anchored<'p, 't>(&'p self, text: &'t str, at: usize, ending: Ending) -> Option<Match<'p, 't>> {
        let mut runner = Runner::new(&self.program, text);
        let end = runner.match_at(at, ending)?;
        Some(self.found(text, runner.slots, at, end))
    }

    pub fn find_iter<'p, 't>(&'p self, text: &'t str) -> Matches<'p, 't> {
        Matches { pattern: self, text, runner: Runner::new(&self.program, text), at: 0, after_empty: false }
    }

    pub fn replace_all<'t>(&self, text: &'t str, mut replacement: impl FnMut(&Match) -> String) -> Cow<'t, str> {
        let mut replaced = String::new();
        let mut cursor = 0;
        let mut any = false;
        for found in self.find_iter(text) {
            any = true;
            replaced.push_str(&text[cursor..found.start()]);
            replaced.push_str(&replacement(&found));
            cursor = found.end();
        }
        if !any {
            return Cow::Borrowed(text);
        }
        replaced.push_str(&text[cursor..]);
        Cow::Owned(replaced)
    }

    fn found<'p, 't>(&'p self, text: &'t str, mut slots: Vec<usize>, start: usize, end: usize) -> Match<'p, 't> {
        slots.truncate(self.groups * 2);
        (slots[0], slots[1]) = (start, end);
        Match { pattern: self, text, slots }
    }

    fn group_named(&self, name: &str) -> Option<usize> {
        let known = self.names.iter().find(|(known, _)| known == name);
        known.map(|(_, group)| *group)
    }
}

impl<'t> Match<'_, 't> {
    pub fn start(&self) -> usize {
        self.slots[0]
    }

    pub fn end(&self) -> usize {
        self.slots[1]
    }

    pub fn text(&self) -> &'t str {
        &self.text[self.start()..self.end()]
    }

    pub fn span(&self, group: usize) -> Option<(usize, usize)> {
        let (start, end) = (*self.slots.get(group * 2)?, *self.slots.get(group * 2 + 1)?);
        (start != UNSET && end != UNSET && start <= end).then_some((start, end))
    }

    pub fn group(&self, group: usize) -> Option<&'t str> {
        self.span(group).map(|(start, end)| &self.text[start..end])
    }

    pub fn named_span(&self, name: &str) -> Option<(usize, usize)> {
        self.span(self.pattern.group_named(name)?)
    }

    pub fn named(&self, name: &str) -> Option<&'t str> {
        self.group(self.pattern.group_named(name)?)
    }
}

pub struct Matches<'p, 't> {
    pattern: &'p Pattern,
    text: &'t str,
    runner: Runner<'p, 't>,
    at: usize,
    after_empty: bool,
}

impl<'p, 't> Iterator for Matches<'p, 't> {
    type Item = Match<'p, 't>;

    fn next(&mut self) -> Option<Match<'p, 't>> {
        let (start, end) = self.runner.search(self.at, self.after_empty)?;
        self.at = end;
        self.after_empty = start == end;
        let slots = self.runner.slots.clone();
        Some(self.pattern.found(self.text, slots, start, end))
    }
}

/// `text` as a pattern that matches exactly it.
pub fn escape(text: &str) -> String {
    let mut escaped = String::with_capacity(text.len());
    for c in text.chars() {
        if c.is_ascii() && !c.is_ascii_alphanumeric() && c != '_' {
            escaped.push('\\');
        }
        escaped.push(c);
    }
    escaped
}

#[cfg(test)]
mod tests {
    use super::*;

    fn all(pattern: &str, text: &str) -> Vec<String> {
        let pattern = Pattern::new(pattern).expect("a valid pattern");
        pattern.find_iter(text).map(|found| found.text().to_owned()).collect()
    }

    #[test]
    fn looking_behind_ahead_and_at_the_same_word_again_work() {
        assert_eq!(all(r"(?<=\$)\d+(?!%)", "$12 $34% 56"), ["12", "3"]);
        assert_eq!(all(r"(?i)\b(\w+) \1\b", "The the cat Sat sat"), ["The the", "Sat sat"]);
    }

    #[test]
    fn a_character_can_be_given_by_its_name() {
        assert_eq!(all(r"\d+ ?\N{DEGREE SIGN}", "21° and 7 °"), ["21°", "7 °"]);
        assert_eq!(all(r"[\N{EM DASH}\N{en dash}]+", "a–—b-c"), ["–—"]);
        assert_eq!(all(r"[\N{DIGIT ONE}-\N{DIGIT THREE}]", "0123456"), ["1", "2", "3"]);
        assert_eq!(all(r"(?i)\N{LATIN SMALL LETTER E WITH ACUTE}\N{NBSP}", "É\u{a0}é"), ["É\u{a0}"]);
    }

    #[test]
    fn a_repeated_empty_match_ends_and_each_place_is_matched_once() {
        assert_eq!(all(r"(?:a*)*", "baac"), ["", "aa", "", ""]);
        assert_eq!(all(r"x*?", "xx"), ["", "x", "", "x", ""]);
    }

    #[test]
    fn a_dollar_sign_matches_before_a_newline_that_ends_the_text() {
        assert_eq!(all(r"\w+$", "one\ntwo\n"), ["two"]);
        assert_eq!(all(r"(?m)^\w+$", "one\ntwo\n"), ["one", "two"]);
    }

    #[test]
    fn ignoring_case_joins_the_letters_that_share_a_capital() {
        let pattern = Pattern::any_case("[r-t]kelvin").expect("a valid pattern");
        assert!(pattern.is_in("ſ\u{212a}ELVİN"));
    }

    #[test]
    fn a_long_text_does_not_overflow_the_stack() {
        let text = "ab ".repeat(100_000);
        assert_eq!(all(r"(?:(?:ab|cd) ?)+", &text), [text]);
    }

    #[test]
    fn broken_patterns_are_refused() {
        for broken in [
            "(",
            ")",
            "[a",
            "a**",
            "*a",
            r"\q",
            "(?<=a+)b",
            r"(a)\2",
            "(?P<x>a)(?P<x>b)",
            "a{3,2}",
            "a(?i)b",
            r"\x1",
            "[z-a]",
            r"(?P=no)",
            r"(\1)",
            r"\N",
            r"\N{",
            r"\N{}",
            r"\N{DEGREE SIGN",
            r"\N{NO SUCH CHARACTER}",
            r"[\N]",
            r"[\N{DIGIT THREE}-\N{DIGIT ONE}]",
        ] {
            assert!(Pattern::new(broken).is_err(), "{broken}");
        }
    }

    #[test]
    fn a_brace_that_counts_nothing_is_only_a_brace() {
        assert_eq!(all("a{x}", "a{x}"), ["a{x}"]);
        assert_eq!(all("a{,2}", "aaa"), ["aa", "a", ""]);
    }
}
