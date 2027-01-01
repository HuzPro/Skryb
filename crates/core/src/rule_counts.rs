//! How many times each dictionary rule has fired. Editing a rule starts its count again.

use std::collections::BTreeMap;
use std::fs;
use std::io;
use std::path::PathBuf;
use std::sync::Mutex;

use serde::Serialize;
use serde_json::{Map, Value};

use crate::dictionary::Rule;
use crate::files::{patiently, write_whole};
use crate::unpoisoned;

pub struct RuleCounts {
    path: PathBuf,
    counts: Mutex<Option<Map<String, Value>>>,
}

impl RuleCounts {
    pub fn new(path: PathBuf) -> Self {
        Self { path, counts: Mutex::default() }
    }

    /// One dictation's firings by the keys of their rules, saved at once so that a crash loses none.
    pub fn add(&self, rules: impl IntoIterator<Item = String>) {
        let mut fired: BTreeMap<String, i64> = BTreeMap::new();
        for key in rules {
            *fired.entry(key).or_default() += 1;
        }
        if fired.is_empty() {
            return;
        }
        let mut counts = unpoisoned(&self.counts);
        let counts = counts.get_or_insert_with(|| self.read());
        for (key, times) in fired {
            let before = counts.get(&key).and_then(Value::as_i64).unwrap_or(0);
            counts.insert(key, (before + times).into());
        }
        if let Err(error) = write_whole(&self.path, &spaced(counts)) {
            log::warn!("Could not save the rule counts: {error}");
        }
    }

    /// How often each of `rules` has fired.
    pub fn of(&self, rules: &[Rule]) -> Vec<i64> {
        let mut counts = unpoisoned(&self.counts);
        let counts = counts.get_or_insert_with(|| self.read());
        rules.iter().map(|rule| counts.get(&key(rule)).and_then(Value::as_i64).unwrap_or(0)).collect()
    }

    fn read(&self) -> Map<String, Value> {
        let read = patiently(|| fs::read_to_string(&self.path)).and_then(|text| Ok(serde_json::from_str(&text)?));
        match read {
            Ok(Value::Object(mut counts)) => {
                counts.retain(|_, count| count.as_i64().is_some_and(|count| count > 0));
                counts
            }
            Ok(_) => Map::new(),
            Err(error) => {
                if error.kind() != io::ErrorKind::NotFound {
                    log::warn!("Rule counts start again: {error}");
                }
                Map::new()
            }
        }
    }
}

pub(crate) fn key(rule: &Rule) -> String {
    match rule {
        Rule::Literal(rule) => spaced(&("literal", &rule.spoken, &rule.replacement)),
        Rule::Regex { pattern, replacement, .. } => spaced(&("regex", pattern, replacement)),
    }
}

/// JSON with a space after each comma and colon. The saved keys are written so, and have to stay the same.
fn spaced(value: &impl Serialize) -> String {
    struct Spaced;
    impl serde_json::ser::Formatter for Spaced {
        fn begin_array_value<W: ?Sized + io::Write>(&mut self, writer: &mut W, first: bool) -> io::Result<()> {
            if first { Ok(()) } else { writer.write_all(b", ") }
        }
        fn begin_object_key<W: ?Sized + io::Write>(&mut self, writer: &mut W, first: bool) -> io::Result<()> {
            if first { Ok(()) } else { writer.write_all(b", ") }
        }
        fn begin_object_value<W: ?Sized + io::Write>(&mut self, writer: &mut W) -> io::Result<()> {
            writer.write_all(b": ")
        }
    }
    let mut written = Vec::new();
    let mut serializer = serde_json::Serializer::with_formatter(&mut written, Spaced);
    let _ = value.serialize(&mut serializer);
    String::from_utf8(written).unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dictionary::Literal;
    use crate::files::testing::Scratch;

    fn literal(spoken: &[&str], replacement: &str) -> Rule {
        Rule::Literal(Literal {
            spoken: spoken.iter().map(|alias| (*alias).to_owned()).collect(),
            replacement: replacement.to_owned(),
            case_sensitive: false,
            whole_words: true,
            phonetic: false,
            enabled: true,
        })
    }

    #[test]
    fn counts_last_between_starts_under_the_keys_older_files_have() {
        let folder = Scratch::new();
        let path = folder.join("rule_counts.json");
        let rule = literal(&["scribe", "skrîb"], "Skryb \"v2\"");
        let pattern = Rule::Regex { pattern: r"\bum\b".into(), replacement: "".into(), enabled: true };
        RuleCounts::new(path.clone()).add([&rule, &rule, &pattern].map(key));
        let saved = fs::read_to_string(&path).unwrap();
        assert!(saved.contains(r#""[\"literal\", [\"scribe\", \"skrîb\"], \"Skryb \\\"v2\\\"\"]": 2"#), "{saved}");
        assert_eq!(RuleCounts::new(path).of(&[pattern, rule, literal(&["a"], "b")]), [1, 2, 0]);
    }

    #[test]
    fn a_damaged_file_starts_the_counts_again() {
        let folder = Scratch::new();
        let path = folder.join("rule_counts.json");
        let rule = literal(&["a"], "b");
        for damaged in ["{", "[]", "\"x\"", r#"{"[\"literal\", [\"a\"], \"b\"]": "many"}"#] {
            fs::write(&path, damaged).unwrap();
            let counts = RuleCounts::new(path.clone());
            assert_eq!(counts.of(std::slice::from_ref(&rule)), [0]);
            counts.add([key(&rule)]);
            assert_eq!(counts.of(std::slice::from_ref(&rule)), [1]);
        }
    }
}
