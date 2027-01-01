//! Dictating over a selection that already says what was dictated picks the other spelling.
//!
//! Selecting a name that came out wrong and saying it again asks for a different spelling, not the
//! same one back. The spellings to go through are the entries that sound like the selection, two
//! people called Mikaela and Michaela say, and the ordinary word when the entry is a name that is
//! also a word.

use crate::caret::{CaretContext, at_sentence_start, is_proper_title};
use crate::pattern::{Pattern, escape};
use crate::people::Term;
use crate::sound::{distance, metaphone};
use crate::unicode::{
    casefold, is_all_uppercase, is_alphabetic, is_decimal, is_digit, is_space, split_words, with_first_lower,
};
use crate::words::{self, FUNCTION_WORDS, LEADING_DETERMINERS};

const MOST_WORDS: usize = 4;
const MOST_LEARNED_WORDS: usize = 3;
/// The share of letters two spellings may differ by and still be one name said twice.
const SOUND_DISTANCE: f64 = 0.34;
const PHONETIC_LEARN_DISTANCE: f64 = 0.50;
const CLOSE_EDIT_LEARN_DISTANCE: f64 = 0.25;
const EDGES: &[char] =
    &[' ', '\t', '\r', '\n', '.', ',', ';', ':', '!', '?', '"', '“', '”', '(', ')', '[', ']', '{', '}', '…'];
const TECH_SYMBOLS: &[&str] = &["_", "/", "::", "++", "#", "@", "."];

#[derive(Debug, Clone, PartialEq)]
pub struct Repick {
    pub text: String,
    /// The spellings that were dictated over, to suggest as heard-as when `written` is an entry.
    pub heard: Vec<String>,
    pub written: Option<String>,
}

fn trim_edges(text: &str) -> &str {
    text.trim_matches(EDGES)
}

/// `text` with the next spelling after the selection's, or `None` when it says something else.
pub fn repick(text: &str, selected: &str, terms: &[Term]) -> Option<Repick> {
    let (said, chosen) = (trim_edges(text), trim_edges(selected));
    let is_long = |words: &str| split_words(words).nth(MOST_WORDS).is_some();
    if said.is_empty() || chosen.is_empty() || is_long(chosen) || is_long(said) {
        return None;
    }
    let start = text.find(said)?;
    repick_span(text, start, said, chosen, terms)
        .or_else(|| repick_between_shared_words(text, start, said, chosen, terms))
}

fn repick_span(text: &str, start: usize, said: &str, chosen: &str, terms: &[Term]) -> Option<Repick> {
    let (said_base, tail) = split_possessive(said);
    let (chosen_base, chosen_tail) = split_possessive(chosen);
    if casefold(tail) != casefold(chosen_tail) {
        return None;
    }
    let group: Vec<&Term> = terms.iter().filter(|term| covers(term, chosen_base)).collect();
    let says_the_same = same(said_base, chosen_base) || group.iter().any(|term| covers(term, said_base));
    if group.is_empty() || !says_the_same {
        return None;
    }
    let pick = choose_spelling(&group, terms, chosen_base, said_base)?;
    let is_name = terms.iter().any(|term| term.written == pick);
    let spelling = if is_name { pick.clone() } else { ordinary_case(&pick) };
    let rest = &text[start + said.len()..];
    let heard = distinct([said_base, chosen_base])
        .into_iter()
        .filter(|word| !same_words(word, &pick))
        .map(str::to_owned)
        .collect();
    Some(Repick { text: format!("{}{spelling}{tail}{rest}", &text[..start]), heard, written: is_name.then_some(pick) })
}

fn choose_spelling(group: &[&Term], terms: &[Term], chosen: &str, said: &str) -> Option<String> {
    let names = || group.iter().map(|term| term.written.as_str());
    // The new dictation already landed on a different entry.
    let landed_on = terms.iter().find(|term| same(said, &term.written) && !same(chosen, &term.written));
    if let Some(term) = landed_on {
        return Some(term.written.clone());
    }
    // The selection is an entry in the wrong case or spacing.
    if let Some(name) = names().find(|name| same(chosen, name) && chosen != *name) {
        return Some(name.to_owned());
    }
    if !names().any(|name| same(chosen, name)) {
        return names().next().map(str::to_owned);
    }
    // Two people with one name go round between them; one entry also gives back the ordinary word.
    let mut spellings: Vec<&str> = names().collect();
    if let [only] = group {
        let words = std::iter::once(said).chain(only.heard_as.iter().map(String::as_str));
        spellings.extend(words.filter(|word| !terms.iter().any(|term| same(word, &term.written))));
    }
    let spellings = distinct(spellings);
    if spellings.len() < 2 {
        return None;
    }
    let at = spellings.iter().position(|spelling| same(spelling, chosen))?;
    Some(spellings[(at + 1) % spellings.len()].to_owned())
}

/// Tries again without the words both have around it: "the Castrol" over "the Kestril".
fn repick_between_shared_words(text: &str, start: usize, said: &str, chosen: &str, terms: &[Term]) -> Option<Repick> {
    let said_words: Vec<&str> = split_words(said).collect();
    let chosen_words: Vec<&str> = split_words(chosen).collect();
    if said_words.len() < 2 || chosen_words.len() < 2 {
        return None;
    }
    let (before, after) = shared_edges(&said_words, &chosen_words);
    if before == 0 && after == 0 {
        return None;
    }
    let mut inner_start = start;
    for word in &said_words[..before] {
        inner_start += text[inner_start..].find(word)? + word.len();
    }
    let rest = &text[inner_start..];
    inner_start += rest.len() - rest.trim_start_matches(is_space).len();
    let mut inner_end = inner_start;
    for word in &said_words[before..said_words.len() - after] {
        inner_end += text[inner_end..].find(word)? + word.len();
    }
    let inner_said = trim_edges(&text[inner_start..inner_end]);
    let inner_chosen = chosen_words[before..chosen_words.len() - after].join(" ");
    let inner_chosen = trim_edges(&inner_chosen);
    if inner_said.is_empty() || inner_chosen.is_empty() {
        return None;
    }
    let at = inner_start + text[inner_start..].find(inner_said)?;
    repick_span(text, at, inner_said, inner_chosen, terms)
}

/// The word that was heard wrong and how it should be written, when a short selection is dictated
/// again. `None` for a change of wording, a grammatical ending, a number or a change of case.
pub fn correction_pair(context: &CaretContext, raw: &str, fitted: &str, terms: &[Term]) -> Option<(String, String)> {
    let chosen: Vec<&str> = split_words(trim_edges(&context.selected)).collect();
    let fitted: Vec<&str> = split_words(trim_edges(fitted)).collect();
    let raw = trim_edges(raw);
    if chosen.is_empty() || fitted.is_empty() || chosen.len() > MOST_LEARNED_WORDS || fitted.len() > MOST_LEARNED_WORDS
    {
        return None;
    }
    let (before, after) = shared_edges(&fitted, &chosen);
    let between = |words: &[&str]| {
        let end = words.len().saturating_sub(after).max(before);
        trim_edges(&words[before..end].join(" ")).to_owned()
    };
    let (heard, written) = (between(&chosen), between(&fitted));
    let raw_words: Vec<&str> = split_words(raw).collect();
    let raw = if raw_words.len() == fitted.len() { between(&raw_words) } else { raw.to_owned() };
    let (heard, mut written, raw) = without_shared_possessive(&heard, &written, &raw);
    if !is_learnable(heard, written) {
        return None;
    }
    let known = terms.iter().find(|term| same_words(written, &term.written));
    if let Some(term) = known {
        written = &term.written;
    }
    let is_phonetic = is_heard_alike(heard, written);
    // Fitting a new name mid-sentence lowered its capital; the name it replaces had one.
    if is_phonetic
        && known.is_none()
        && heard.starts_with(char::is_uppercase)
        && !is_all_uppercase(heard)
        && written.starts_with(char::is_lowercase)
        && raw.starts_with(char::is_uppercase)
    {
        written = raw;
    }
    let is_name = known.is_some() || is_technical(written) || is_capitalized_name(written, &context.before, before > 0);
    if !is_phonetic && !(is_name && has_the_same_shape(heard, written)) {
        return None;
    }
    Some((heard.to_owned(), written.to_owned()))
}

/// `text` with `written` spelt as the entry is, after fitting changed its first letter.
pub fn keep_written_case(text: &str, written: &str) -> String {
    let Ok(pattern) = Pattern::any_case(&format!(r"(?<!\w){}(?!\w)", escape(written))) else {
        return text.to_owned();
    };
    match pattern.find(text) {
        Some(found) => format!("{}{written}{}", &text[..found.start()], &text[found.end()..]),
        None => text.to_owned(),
    }
}

fn distinct<'w>(words: impl IntoIterator<Item = &'w str>) -> Vec<&'w str> {
    let mut kept: Vec<&str> = Vec::new();
    for word in words {
        if !kept.iter().any(|other| same(word, other)) {
            kept.push(word);
        }
    }
    kept
}

fn covers(term: &Term, word: &str) -> bool {
    same(word, &term.written)
        || term.heard_as.iter().any(|spelling| same(word, spelling) || sounds_closely_alike(word, spelling))
        || sounds_alike(word, &term.written)
}

fn same(first: &str, second: &str) -> bool {
    squashed(first) == squashed(second)
}

fn same_words(first: &str, second: &str) -> bool {
    casefold(first)
        .split(is_space)
        .filter(|word| !word.is_empty())
        .eq(casefold(second).split(is_space).filter(|word| !word.is_empty()))
}

fn share_a_key(first: &str, second: &str) -> bool {
    let key = metaphone(first);
    !key.is_empty() && key == metaphone(second)
}

fn sounds_alike(first: &str, second: &str) -> bool {
    let (first, second) = (squashed(first), squashed(second));
    !first.is_empty()
        && !second.is_empty()
        && (share_a_key(&first, &second) || distance(&first, &second) <= SOUND_DISTANCE)
}

fn sounds_closely_alike(first: &str, second: &str) -> bool {
    let (first, second) = (squashed(first), squashed(second));
    first.chars().count() >= 3
        && second.chars().count() >= 3
        && share_a_key(&first, &second)
        && distance(&first, &second) <= SOUND_DISTANCE
}

fn is_heard_alike(heard: &str, written: &str) -> bool {
    let (heard, written) = (squashed(heard), squashed(written));
    if heard.is_empty() || written.is_empty() {
        return false;
    }
    if heard == written {
        return true;
    }
    let distance = distance(&heard, &written);
    let key = metaphone(&heard);
    if key.chars().count() >= 2 && key == metaphone(&written) && distance <= PHONETIC_LEARN_DISTANCE {
        return true;
    }
    heard.chars().count().max(written.chars().count()) >= 5
        && heard.chars().next() == written.chars().next()
        && distance <= CLOSE_EDIT_LEARN_DISTANCE
}

fn is_learnable(heard: &str, written: &str) -> bool {
    let is_address = |text: &str| {
        let text = casefold(text);
        ["http://", "https://", "www."].iter().any(|start| text.starts_with(start))
    };
    let only_word = |text| {
        let mut words = split_words(text);
        words.next().filter(|_| words.next().is_none())
    };
    let is_function_word = |text| {
        only_word(text).is_some_and(|word: &str| words::contains(FUNCTION_WORDS, &casefold(&word.replace('’', "'"))))
    };
    heard.contains(is_alphabetic)
        && written.contains(is_alphabetic)
        && !is_address(heard)
        && !is_address(written)
        && !same_words(heard, written)
        && squashed(heard).chars().count() >= 2
        && !is_function_word(heard)
        && !is_function_word(written)
        && !(only_word(heard).is_some() && only_word(written).is_some() && is_plain_inflection(heard, written))
}

fn is_plain_inflection(first: &str, second: &str) -> bool {
    if first.contains(char::is_uppercase) || second.contains(char::is_uppercase) {
        return false;
    }
    let (first, second) = (casefold(first), casefold(second));
    let (short, long) = if second.chars().count() < first.chars().count() { (second, first) } else { (first, second) };
    if short.chars().count() < 3 {
        return false;
    }
    let adds = |stem: &str, endings: &[&str]| long.strip_prefix(stem).is_some_and(|ending| endings.contains(&ending));
    adds(&short, &["s", "es", "d", "ed", "ing", "er", "ly"])
        || short.strip_suffix('y').is_some_and(|stem| adds(stem, &["ies", "ied"]))
        || short.strip_suffix('e').is_some_and(|stem| adds(stem, &["ing"]))
}

/// Whether any word is an acronym, has a capital or a digit inside, or a sign such as "/".
fn is_technical(text: &str) -> bool {
    split_words(text).map(trim_edges).any(|word| {
        let (base, _) = split_possessive(word);
        word.contains(is_alphabetic)
            && (base.chars().filter(|c| c.is_uppercase()).count() >= 2 && base == base.to_uppercase()
                || base.chars().skip(1).any(char::is_uppercase)
                || base.contains(is_digit) && !is_ordinal(base)
                || TECH_SYMBOLS.iter().any(|symbol| base.contains(symbol)))
    })
}

fn is_ordinal(word: &str) -> bool {
    let ending = word.trim_start_matches(is_decimal);
    ending.len() < word.len() && ["st", "nd", "rd", "th"].contains(&casefold(ending).as_ref())
}

fn is_capitalized_name(written: &str, before: &str, follows_a_word: bool) -> bool {
    is_proper_title(written)
        || written.starts_with(char::is_uppercase)
            && (follows_a_word || !before.is_empty() && !at_sentence_start(before))
}

fn has_the_same_shape(heard: &str, written: &str) -> bool {
    let heard: Vec<&str> = split_words(heard).collect();
    let written = split_words(written).count();
    if heard.len().abs_diff(written) > 1 {
        return false;
    }
    heard.len() <= written || !words::contains(LEADING_DETERMINERS, &casefold(heard[0]))
}

/// How many words both begin with and how many both end with, leaving each at least one.
fn shared_edges(first: &[&str], second: &[&str]) -> (usize, usize) {
    let spare = first.len().min(second.len()).saturating_sub(1);
    let alike = |(a, b): &(&&str, &&str)| casefold(a) == casefold(b);
    let before = first.iter().zip(second).take(spare).take_while(alike).count();
    let after = first.iter().rev().zip(second.iter().rev()).take(spare - before).take_while(alike).count();
    (before, after)
}

fn without_shared_possessive<'a>(heard: &'a str, written: &'a str, raw: &'a str) -> (&'a str, &'a str, &'a str) {
    let (heard_base, heard_tail) = split_possessive(heard);
    let (written_base, written_tail) = split_possessive(written);
    if heard_tail.is_empty() || casefold(heard_tail) != casefold(written_tail) {
        return (heard, written, raw);
    }
    (heard_base, written_base, split_possessive(raw).0)
}

fn squashed(text: &str) -> String {
    let kept: String = text.chars().filter(|c| !is_space(*c) && *c != '-').collect();
    casefold(&kept).into_owned()
}

/// A word and the "'s" it ends with, if any.
fn split_possessive(word: &str) -> (&str, &str) {
    let base = word.strip_suffix(['s', 'S', 'ſ']).and_then(|base| base.strip_suffix(['\'', '’']));
    match base {
        Some(base) if !base.is_empty() => word.split_at(base.len()),
        _ => (word, ""),
    }
}

/// The ordinary word in lower case, for the caret to capitalise at a sentence start.
fn ordinary_case(word: &str) -> String {
    if word == "I" || word.chars().skip(1).any(char::is_uppercase) {
        return word.to_owned();
    }
    with_first_lower(word)
}
