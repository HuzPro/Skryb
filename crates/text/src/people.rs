//! The people and terms list, `people.json`: the names and words dictation should spell right.
//!
//! Each entry is how the name is written, an optional note that tells the speech model which thing
//! it is, and the spellings it has been heard as, which are swapped for it. The file also keeps the
//! swaps that dictating over a selection suggested, until each is accepted or dismissed.

use std::collections::{HashMap, HashSet};

use serde_json::{Value, json};

use crate::dictionary::{LiteralRule, Rule};
use crate::swaps::Swaps;
use crate::unicode::{casefold, split_words, trim};

#[derive(Debug, Clone, PartialEq, Default)]
pub struct Term {
    pub written: String,
    pub note: String,
    pub heard_as: Vec<String>,
    /// Also swap words that only sound like the entry, not just the spellings listed.
    pub phonetic: bool,
}

/// A spelling to swap for `written`, from dictating over a selection that held `heard`.
#[derive(Debug, Clone, PartialEq)]
pub struct Suggestion {
    pub heard: String,
    pub written: String,
    pub times: u64,
}

#[derive(Debug, Clone, PartialEq, Default)]
pub struct People {
    pub terms: Vec<Term>,
    pub suggestions: Vec<Suggestion>,
    /// (heard, written) pairs never to suggest again.
    pub dismissed: Vec<(String, String)>,
    pub vocabulary_imported: bool,
}

impl People {
    /// The saved list; a part that cannot be read is skipped rather than losing the rest. `Null`
    /// stands for no file.
    pub fn from_saved(document: &Value) -> People {
        if document.is_null() {
            return People::default();
        }
        People::read(document).unwrap_or_else(|problem| {
            log::warn!("People and terms list ignored: {problem}");
            People::default()
        })
    }

    /// Like `from_saved`, but a document that is no such list is an error instead of an empty list,
    /// which would then be saved over it.
    pub fn read(document: &Value) -> Result<People, String> {
        if !document.is_object() {
            return Err("it is not a JSON object".into());
        }
        let rows = |key: &str| {
            let rows = document.get(key).and_then(Value::as_array);
            rows.map(Vec::as_slice).unwrap_or_default()
        };
        Ok(People {
            terms: tidy(rows("people").iter().filter_map(read_term).collect()),
            suggestions: rows("suggestions").iter().filter_map(read_suggestion).collect(),
            dismissed: rows("dismissed")
                .iter()
                .filter_map(|row| match row.as_array()?.as_slice() {
                    [heard, written] => Some((heard.as_str()?.to_owned(), written.as_str()?.to_owned())),
                    _ => None,
                })
                .collect(),
            vocabulary_imported: document.get("vocabulary_imported") == Some(&Value::Bool(true)),
        })
    }

    pub fn to_json(&self) -> Value {
        json!({
            "version": 1,
            "people": self.terms.iter().map(|term| json!({
                "written": term.written,
                "note": term.note,
                "heard_as": term.heard_as,
                "phonetic": term.phonetic,
            })).collect::<Vec<_>>(),
            "suggestions": self.suggestions.iter().map(|suggestion| json!({
                "heard": suggestion.heard,
                "written": suggestion.written,
                "times": suggestion.times,
            })).collect::<Vec<_>>(),
            "dismissed": self.dismissed,
            "vocabulary_imported": self.vocabulary_imported,
        })
    }

    /// Remembers that a selection holding `heard` was dictated again as `written`. False when there
    /// is nothing new to save.
    pub fn suggest(&mut self, heard: &str, written: &str) -> bool {
        let (heard, written) = (trim(heard), trim(written));
        let (folded, target) = (casefold(heard), casefold(written));
        if heard.is_empty() || written.is_empty() || folded == target {
            return false;
        }
        let known = self.terms.iter().find(|term| casefold(&term.written) == target);
        let written = known.map_or(written, |term| &term.written).to_owned();
        let is_dismissed =
            self.dismissed.iter().any(|(heard, written)| casefold(heard) == folded && casefold(written) == target);
        let is_taken = self.terms.iter().any(|term| {
            casefold(&term.written) == folded || term.heard_as.iter().any(|spelling| casefold(spelling) == folded)
        });
        if is_dismissed || is_taken {
            return false;
        }
        let earlier = self
            .suggestions
            .iter()
            .position(|suggestion| casefold(&suggestion.heard) == folded)
            .map(|index| self.suggestions.remove(index));
        let times =
            earlier.filter(|earlier| casefold(&earlier.written) == target).map_or(1, |earlier| earlier.times + 1);
        self.suggestions.push(Suggestion { heard: heard.to_owned(), written, times });
        true
    }

    /// Adds the suggested spelling to its entry, making the entry when it is new. False when there
    /// is no such suggestion.
    pub fn accept_suggestion(&mut self, heard: &str) -> bool {
        let Some(suggestion) = self.take_suggestion(heard) else {
            return false;
        };
        let target = casefold(&suggestion.written);
        let mut found = false;
        for term in &mut self.terms {
            if casefold(&term.written) == target {
                term.heard_as.push(suggestion.heard.clone());
                found = true;
            }
        }
        if !found {
            self.terms.push(Term {
                written: suggestion.written.clone(),
                heard_as: vec![suggestion.heard.clone()],
                ..Term::default()
            });
        }
        self.terms = tidy(std::mem::take(&mut self.terms));
        true
    }

    /// Drops the suggestion for good. False when there is no such suggestion.
    pub fn dismiss_suggestion(&mut self, heard: &str) -> bool {
        let Some(suggestion) = self.take_suggestion(heard) else {
            return false;
        };
        let heard = casefold(&suggestion.heard).into_owned();
        self.dismissed.push((heard, suggestion.written));
        true
    }

    fn take_suggestion(&mut self, heard: &str) -> Option<Suggestion> {
        let folded = casefold(trim(heard));
        let index = self.suggestions.iter().position(|suggestion| casefold(&suggestion.heard) == folded)?;
        Some(self.suggestions.remove(index))
    }

    /// Puts `terms` in place of the saved entries, and drops the suggestions for entries that are
    /// gone or spellings that are now covered.
    pub fn set_terms(&mut self, terms: Vec<Term>) {
        let fold = |text: &str| casefold(text).into_owned();
        let kept: HashSet<String> = terms.iter().map(|term| fold(&term.written)).collect();
        let spellings: HashSet<String> =
            terms.iter().flat_map(|term| term.heard_as.iter().map(|spelling| fold(spelling))).collect();
        let removed: HashSet<String> =
            self.terms.iter().map(|term| fold(&term.written)).filter(|written| !kept.contains(written)).collect();
        self.suggestions.retain(|suggestion| {
            let heard = fold(&suggestion.heard);
            !removed.contains(&fold(&suggestion.written)) && !kept.contains(&heard) && !spellings.contains(&heard)
        });
        self.terms = terms;
    }
}

/// The entries the settings window sent, or which one of them cannot be saved and why.
pub fn terms_from_window(rows: &[Value]) -> Result<Vec<Term>, String> {
    let terms = rows
        .iter()
        .enumerate()
        .map(|(index, row)| {
            read_term(row).ok_or_else(|| {
                format!("Entry {} needs how it is written, a note, heard-as spellings and sounds-alike.", index + 1)
            })
        })
        .collect::<Result<Vec<_>, _>>()?;
    match first_conflict(&terms) {
        Some(problem) => Err(problem),
        None => Ok(terms),
    }
}

/// Each entry's heard-as spellings as one swap rule. An entry that is matched by sound and has no
/// such spellings gets its own, which gives the sound a target and is left as it is.
pub fn swap_rules(terms: &[Term]) -> Vec<LiteralRule> {
    terms
        .iter()
        .filter(|term| term.phonetic || !term.heard_as.is_empty())
        .map(|term| {
            let by_sound_alone = term.heard_as.is_empty();
            LiteralRule {
                spoken: if by_sound_alone { vec![term.written.clone()] } else { term.heard_as.clone() },
                replacement: term.written.clone(),
                case_sensitive: by_sound_alone,
                whole_words: true,
                phonetic: term.phonetic,
                enabled: true,
            }
        })
        .collect()
}

/// `text` with each entry's heard-as spellings written the entry's way. The dictionary's own rules are left out.
pub fn swap_heard_as(text: &str, terms: &[Term]) -> String {
    let rules: Vec<Rule> = swap_rules(terms).into_iter().map(Rule::Literal).collect();
    Swaps::new(&rules).apply(text).0
}

/// Keeps the first entry for each spelling, and drops heard-as spellings that are another entry or
/// already taken: swapping one entry's name for another's would erase that person, and a spelling
/// under two entries could go to either.
fn tidy(terms: Vec<Term>) -> Vec<Term> {
    let mut taken: HashSet<String> = HashSet::new();
    let mut unique: Vec<Term> =
        terms.into_iter().filter(|term| taken.insert(casefold(&term.written).into_owned())).collect();
    for term in &mut unique {
        term.heard_as.retain(|spelling| taken.insert(casefold(spelling).into_owned()));
    }
    unique
}

fn first_conflict(terms: &[Term]) -> Option<String> {
    let mut names = HashSet::new();
    for term in terms {
        if !names.insert(casefold(&term.written)) {
            return Some(format!("“{}” is in the list twice.", term.written));
        }
    }
    let mut owners: HashMap<_, &str> = HashMap::new();
    for term in terms {
        for spelling in &term.heard_as {
            let folded = casefold(spelling);
            let written = &term.written;
            if names.contains(&folded) {
                return Some(format!("“{spelling}” has its own line in the list, so it can't become “{written}”."));
            }
            if let Some(owner) = owners.insert(folded, written) {
                return Some(format!("“{spelling}” can't become both “{owner}” and “{written}”."));
            }
        }
    }
    None
}

fn read_term(row: &Value) -> Option<Term> {
    let row = row.as_object()?;
    let written = trim(row.get("written")?.as_str()?);
    if written.is_empty() {
        return None;
    }
    let note = row.get("note").map_or(Some(""), Value::as_str)?;
    let phonetic = row.get("phonetic").map_or(Some(false), Value::as_bool)?;
    let heard = match row.get("heard_as") {
        Some(heard) => heard.as_array()?.as_slice(),
        None => &[],
    };
    let mut seen = HashSet::from([casefold(written).into_owned()]);
    let mut heard_as = Vec::new();
    for spelling in heard {
        let spelling = trim(spelling.as_str()?);
        if !spelling.is_empty() && seen.insert(casefold(spelling).into_owned()) {
            heard_as.push(spelling.to_owned());
        }
    }
    Some(Term {
        written: written.to_owned(),
        note: split_words(note).collect::<Vec<_>>().join(" "),
        heard_as,
        phonetic,
    })
}

fn read_suggestion(row: &Value) -> Option<Suggestion> {
    let text = |key: &str| {
        let text = trim(row.get(key)?.as_str()?);
        (!text.is_empty()).then(|| text.to_owned())
    };
    Some(Suggestion {
        heard: text("heard")?,
        written: text("written")?,
        times: row.get("times").and_then(Value::as_u64).filter(|times| *times > 0).unwrap_or(1),
    })
}
