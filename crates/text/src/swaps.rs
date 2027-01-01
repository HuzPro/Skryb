//! Swapping what was said for what the dictionary and the people list write.

use std::cmp::Reverse;
use std::collections::HashMap;

use crate::dictionary::{LiteralRule, Rule, compile};
use crate::pattern::{Pattern, Template};
use crate::sound::{distance, metaphone};
use crate::unicode::{case_key, is_space, is_word, split_words, trim};
use crate::words::{self, NOT_ALONE_BY_SOUND};

const PHONETIC_DISTANCE: f64 = 0.34;
const MOST_PHONETIC_WORDS: usize = 4;

/// Every rule, ready to run over a text at once.
pub struct Swaps {
    replacements: Vec<String>,
    aliases: Vec<Alias>,
    any_case: Tree,
    exact: Tree,
    regexes: Vec<(usize, Pattern, Template)>,
    phonetic: Vec<PhoneticRule>,
    /// The rules in `phonetic` with a target of each sound.
    by_sound: HashMap<String, Vec<usize>>,
}

struct Alias {
    rule: usize,
    /// Whether the text has to end or change to another kind of character there.
    starts_word: bool,
    ends_word: bool,
    /// An address or symbol takes the full stop that ended the sentence with it.
    takes_full_stop: bool,
    glue_left: bool,
    glue_right: bool,
}

struct PhoneticRule {
    rule: usize,
    /// Its spellings, by sound.
    targets: Vec<(String, String)>,
    written: String,
}

/// The aliases as a tree of characters, so that thousands of them cost no more than a few. A run
/// of white space is a single step, `None`.
#[derive(Default)]
struct Tree {
    nodes: Vec<Node>,
}

#[derive(Default)]
struct Node {
    children: Vec<(Option<char>, usize)>,
    aliases: Vec<usize>,
}

impl Tree {
    fn add(&mut self, steps: impl Iterator<Item = Option<char>>, alias: usize) {
        if self.nodes.is_empty() {
            self.nodes.push(Node::default());
        }
        let mut at = 0;
        for step in steps {
            let place = self.nodes[at].place_of(step);
            at = match place {
                Ok(place) => self.nodes[at].children[place].1,
                Err(place) => {
                    let new = self.nodes.len();
                    self.nodes.push(Node::default());
                    self.nodes[at].children.insert(place, (step, new));
                    new
                }
            };
        }
        self.nodes[at].aliases.push(alias);
    }

    /// Calls `found` with each alias that starts at `start` and where it ends.
    fn walk(&self, text: &str, start: usize, key: impl Fn(char) -> char, mut found: impl FnMut(usize, usize)) {
        let mut at = start;
        let mut node = match self.nodes.first() {
            Some(root) => root,
            None => return,
        };
        while let Some(c) = text[at..].chars().next() {
            let is_gap = is_space(c);
            let Ok(place) = node.place_of((!is_gap).then(|| key(c))) else {
                return;
            };
            node = &self.nodes[node.children[place].1];
            at += c.len_utf8();
            if is_gap {
                let rest = &text[at..];
                at += rest.len() - rest.trim_start_matches(is_space).len();
            }
            for alias in &node.aliases {
                found(*alias, at);
            }
        }
    }
}

impl Node {
    fn place_of(&self, step: Option<char>) -> Result<usize, usize> {
        self.children.binary_search_by_key(&step, |(step, _)| *step)
    }
}

struct Found {
    start: usize,
    end: usize,
    rule: usize,
    /// Which of the rule's spellings it was, in their order.
    alias: usize,
    consumed_full_stop: bool,
    glue_left: bool,
    glue_right: bool,
    /// A regular expression's own text; every other swap types the rule's replacement.
    filled: Option<String>,
}

impl Swaps {
    pub fn new(rules: &[Rule]) -> Swaps {
        let mut swaps = Swaps {
            replacements: Vec::with_capacity(rules.len()),
            aliases: Vec::new(),
            any_case: Tree::default(),
            exact: Tree::default(),
            regexes: Vec::new(),
            phonetic: Vec::new(),
            by_sound: HashMap::new(),
        };
        for (index, rule) in rules.iter().enumerate() {
            match rule {
                Rule::Literal(rule) => {
                    swaps.replacements.push(rule.replacement.clone());
                    if rule.enabled {
                        swaps.add_literal(rule, index);
                    }
                }
                Rule::Regex(rule) => {
                    swaps.replacements.push(rule.replacement.clone());
                    // One that does not compile was refused when the dictionary was read.
                    if rule.enabled
                        && let Ok((pattern, template)) = compile(&rule.pattern, &rule.replacement)
                    {
                        swaps.regexes.push((index, pattern, template));
                    }
                }
            }
        }
        swaps
    }

    fn add_literal(&mut self, rule: &LiteralRule, index: usize) {
        let takes_full_stop = rule.whole_words && takes_full_stop(&rule.replacement);
        for spoken in &rule.spoken {
            let core = trim(spoken);
            let ends_word = core.ends_with(is_word);
            let glue_right = spoken.ends_with(is_space);
            let alias = self.aliases.len();
            self.aliases.push(Alias {
                rule: index,
                starts_word: rule.whole_words && core.starts_with(is_word),
                ends_word: rule.whole_words && ends_word,
                takes_full_stop: takes_full_stop && !glue_right && ends_word,
                glue_left: spoken.starts_with(is_space),
                glue_right,
            });
            let mut after_gap = false;
            let steps = core.chars().filter_map(|c| {
                let is_gap = is_space(c);
                let is_repeated = is_gap && std::mem::replace(&mut after_gap, is_gap);
                after_gap = is_gap;
                (!is_repeated).then_some((!is_gap).then_some(c))
            });
            if rule.case_sensitive {
                self.exact.add(steps, alias);
            } else {
                self.any_case.add(steps.map(|c| c.map(case_key)), alias);
            }
        }
        if rule.phonetic {
            self.add_phonetic(rule, index);
        }
    }

    fn add_phonetic(&mut self, rule: &LiteralRule, index: usize) {
        let mut targets = Vec::new();
        for spelling in rule.spoken.iter().chain([&rule.replacement]) {
            let spelling = squashed(spelling);
            let sound = metaphone(&spelling);
            if sound.is_empty() {
                continue;
            }
            let rules = self.by_sound.entry(sound.clone()).or_default();
            if rules.last() != Some(&self.phonetic.len()) {
                rules.push(self.phonetic.len());
            }
            targets.push((sound, spelling));
        }
        if !targets.is_empty() {
            self.phonetic.push(PhoneticRule { rule: index, targets, written: squashed(&rule.replacement) });
        }
    }

    /// `text` with every swap made, and the rules that made one, in the order of the text.
    pub fn apply(&self, text: &str) -> (String, Vec<usize>) {
        let (rendered, fired, _) = self.apply_tracking_glue(text);
        (rendered, fired)
    }

    /// Like `apply`, and also reports whether the final swap glues to the next streaming chunk.
    pub fn apply_tracking_glue(&self, text: &str) -> (String, Vec<usize>, bool) {
        let mut found = self.find_literal(text);
        for (rule, pattern, template) in &self.regexes {
            let matches = pattern.find_iter(text);
            found.extend(matches.filter(|matched| matched.start() != matched.end()).map(|matched| Found {
                filled: Some(template.fill(&matched)),
                ..Found::new(matched.start(), matched.end(), *rule)
            }));
        }
        found.sort_by_key(|found| (found.start, Reverse(found.end), found.consumed_full_stop, found.rule, found.alias));
        let mut free_from = 0;
        found.retain(|found| {
            let is_free = found.start >= free_from;
            if is_free {
                free_from = found.end;
            }
            is_free
        });
        // What a rule names wins over what only sounds like one.
        for sounded in self.find_phonetic(text) {
            let place = found.partition_point(|found| found.start < sounded.end);
            if place == 0 || found[place - 1].end <= sounded.start {
                log::info!("phonetic replacement applied");
                found.insert(place, sounded);
            }
        }
        let glue_next =
            found.last().is_some_and(|last| last.glue_right && text[last.end..].trim_matches([' ', '\t']).is_empty());
        if found.is_empty() {
            return (text.to_owned(), Vec::new(), false);
        }
        let fired = found.iter().map(|found| found.rule).collect();
        (self.render(text, &found), fired, glue_next)
    }

    fn find_literal(&self, text: &str) -> Vec<Found> {
        let mut found: Vec<Found> = Vec::new();
        // Where each alias last ended: one alias does not overlap itself.
        let mut ends = vec![0; self.aliases.len()];
        let mut before = None;
        for (start, c) in text.char_indices() {
            let splits_word = before.is_some_and(is_word);
            before = Some(c);
            let mut keep = |index: usize, end: usize| {
                let alias = &self.aliases[index];
                let rest = &text[end..];
                if start < ends[index]
                    || alias.starts_word && splits_word
                    || alias.ends_word && rest.starts_with(is_word)
                {
                    return;
                }
                ends[index] = end;
                let consumed_full_stop = alias.takes_full_stop && opens_with_full_stop(rest);
                found.push(Found {
                    alias: index,
                    consumed_full_stop,
                    glue_left: alias.glue_left,
                    glue_right: alias.glue_right,
                    ..Found::new(start, end + usize::from(consumed_full_stop), alias.rule)
                });
            };
            self.any_case.walk(text, start, case_key, &mut keep);
            self.exact.walk(text, start, |c| c, &mut keep);
        }
        found
    }

    fn find_phonetic(&self, text: &str) -> Vec<Found> {
        struct Candidate {
            distance: f64,
            start: usize,
            end: usize,
            rule: usize,
            phonetic_idx: usize,
        }

        let mut found = Vec::new();
        if self.phonetic.is_empty() {
            return found;
        }
        for words in word_runs(text) {
            let mut candidates = Vec::new();
            for first in 0..words.len() {
                let mut joined = String::new();
                for (last, word) in words[first..].iter().take(MOST_PHONETIC_WORDS).enumerate() {
                    joined.push_str(&text[word.0..word.1]);
                    let said = joined.to_lowercase();
                    if last == 0 && words::contains(NOT_ALONE_BY_SOUND, &said) {
                        continue;
                    }
                    let sound = metaphone(&said);
                    let Some(indices) = self.by_sound.get(&sound) else {
                        continue;
                    };
                    for &phonetic_idx in indices {
                        let rule = &self.phonetic[phonetic_idx];
                        let dist = rule
                            .targets
                            .iter()
                            .filter(|(target_sound, _)| *target_sound == sound)
                            .map(|(_, target)| distance(&said, target))
                            .fold(f64::INFINITY, f64::min);
                        if dist <= PHONETIC_DISTANCE {
                            candidates.push(Candidate {
                                distance: dist,
                                start: words[first].0,
                                end: word.1,
                                rule: rule.rule,
                                phonetic_idx,
                            });
                        }
                    }
                }
            }
            for (index, cand) in candidates.iter().enumerate() {
                let beaten = candidates.iter().enumerate().any(|(other_index, other)| {
                    other_index != index
                        && other.distance <= cand.distance
                        && cand.start <= other.start
                        && other.end <= cand.end
                        && (other.rule == cand.rule || (other.start, other.end) == (cand.start, cand.end))
                });
                if !beaten && squashed(&text[cand.start..cand.end]) != self.phonetic[cand.phonetic_idx].written {
                    found.push(Found::new(cand.start, cand.end, cand.rule));
                }
            }
        }
        found.sort_by_key(|found| (found.start, Reverse(found.end), found.rule));
        found
    }

    fn render(&self, text: &str, found: &[Found]) -> String {
        let is_blank = |c: char| matches!(c, ' ' | '\t');
        let mut rendered = String::with_capacity(text.len());
        let mut cursor = 0;
        for swap in found {
            // A swap that glues to the right can have taken the space before this one already.
            let gap = text.get(cursor..swap.start).unwrap_or_default();
            rendered.push_str(if swap.glue_left { gap.trim_end_matches(is_blank) } else { gap });
            let written = swap.filled.as_ref();
            rendered.push_str(written.unwrap_or(&self.replacements[swap.rule]));
            cursor = swap.end;
            if swap.glue_right {
                let rest = &text[cursor..];
                cursor += rest.len() - rest.trim_start_matches(is_blank).len();
            }
        }
        rendered.push_str(&text[cursor..]);
        rendered
    }
}

impl Found {
    fn new(start: usize, end: usize, rule: usize) -> Found {
        Found {
            start,
            end,
            rule,
            alias: 0,
            consumed_full_stop: false,
            glue_left: false,
            glue_right: false,
            filled: None,
        }
    }
}

fn opens_with_full_stop(rest: &str) -> bool {
    rest.strip_prefix('.').is_some_and(|after| after.is_empty() || after.starts_with(is_space))
}

/// Whether a replacement is an address, or signs without a word, where a full stop would be wrong.
fn takes_full_stop(replacement: &str) -> bool {
    let written = trim(replacement);
    if written.is_empty() {
        return false;
    }
    let is_one_piece = !written.contains(is_space);
    let folded: String = written.chars().map(case_key).collect();
    let is_link = ["http://", "https://", "ftp://", "mailto:", "www."]
        .iter()
        .any(|start| folded.strip_prefix(start).is_some_and(|rest| !rest.is_empty()));
    let is_email = written.split_once('@').is_some_and(|(name, host)| {
        let has_dot_inside = host.char_indices().any(|(at, c)| c == '.' && at > 0 && at + 1 < host.len());
        !name.is_empty() && !host.contains('@') && has_dot_inside
    });
    is_one_piece && (is_link || is_email) || !written.contains(is_word)
}

/// The words between two punctuation marks, as spans.
fn word_runs(text: &str) -> Vec<Vec<(usize, usize)>> {
    let mut runs: Vec<Vec<(usize, usize)>> = vec![Vec::new()];
    let mut in_word = false;
    for (at, c) in text.char_indices() {
        if is_word(c) {
            let end = at + c.len_utf8();
            let run = runs.last_mut().expect("never empty");
            match run.last_mut().filter(|_| in_word) {
                Some(word) => word.1 = end,
                None => run.push((at, end)),
            }
            in_word = true;
        } else {
            in_word = false;
            if !is_space(c) && runs.last().is_some_and(|run| !run.is_empty()) {
                runs.push(Vec::new());
            }
        }
    }
    runs
}

fn squashed(text: &str) -> String {
    split_words(text).collect::<String>().to_lowercase()
}
