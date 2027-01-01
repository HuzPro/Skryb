//! `dictionary.json`: the words to swap and the clean-up switches.

use std::io;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use serde::Serialize;
use serde_json::{Map, Value, json};

use crate::fields::Fields;
use crate::files::{ReadError, read_before_saving, read_words, write_whole};
use crate::unpoisoned;
use crate::words::{fold, split_words, strip};

/// The clean-up switches. `cleanup` is the master: with it off the others keep their values but do nothing.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct Options {
    pub cleanup: bool,
    pub remove_fillers: bool,
    pub spoken_commands: bool,
    pub numbers: bool,
    pub punctuation_model: bool,
    pub texting_shortcuts: bool,
    pub trailing_off: bool,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            cleanup: true,
            remove_fillers: false,
            spoken_commands: false,
            numbers: false,
            punctuation_model: false,
            texting_shortcuts: true,
            trailing_off: false,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Rule {
    Literal(Literal),
    Regex { pattern: String, replacement: String, enabled: bool },
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct Literal {
    pub spoken: Vec<String>,
    pub replacement: String,
    pub case_sensitive: bool,
    pub whole_words: bool,
    pub phonetic: bool,
    pub enabled: bool,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Dictionary {
    pub options: Options,
    pub rules: Vec<Rule>,
}

/// The file, changed by one thread at a time.
pub struct DictionaryFile {
    path: PathBuf,
    writing: Mutex<()>,
}

impl Rule {
    /// The rule with its type under `kind`, which the file calls `type` and the window `kind`.
    pub(crate) fn json(&self, kind: &str) -> Map<String, Value> {
        let mut row = Map::new();
        match self {
            Self::Literal(rule) => {
                row.insert(kind.to_owned(), json!("literal"));
                if let Value::Object(fields) = json!(rule) {
                    row.extend(fields);
                }
            }
            Self::Regex { pattern, replacement, enabled } => {
                row.insert(kind.to_owned(), json!("regex"));
                row.insert("pattern".to_owned(), json!(pattern));
                row.insert("replacement".to_owned(), json!(replacement));
                row.insert("enabled".to_owned(), json!(enabled));
            }
        }
        row
    }

    fn from_json(row: &Value, kind: &str) -> Option<Self> {
        let row = row.as_object()?;
        let flag = |key: &str, default: bool| row.get(key).map_or(Some(default), Value::as_bool);
        let replacement = || Some(row.get("replacement")?.as_str()?.to_owned());
        match row.get(kind)?.as_str()? {
            "literal" => {
                let spoken: Option<Vec<String>> = row
                    .get("spoken")?
                    .as_array()?
                    .iter()
                    .map(|alias| alias.as_str().filter(|alias| !strip(alias).is_empty()).map(str::to_owned))
                    .collect();
                Some(Self::Literal(Literal {
                    spoken: spoken.filter(|spoken| !spoken.is_empty())?,
                    replacement: replacement()?,
                    case_sensitive: flag("case_sensitive", false)?,
                    whole_words: flag("whole_words", true)?,
                    phonetic: flag("phonetic", false)?,
                    enabled: flag("enabled", true)?,
                }))
            }
            "regex" => Some(Self::Regex {
                pattern: row.get("pattern")?.as_str().filter(|pattern| !pattern.is_empty())?.to_owned(),
                replacement: replacement()?,
                enabled: flag("enabled", true)?,
            }),
            _ => None,
        }
    }

    /// What the rule matches, folded where case makes no difference, so that two rules for the same words share it.
    fn phrases(&self) -> Vec<(String, bool)> {
        match self {
            Self::Regex { pattern, .. } => vec![(format!("pattern {pattern}"), true)],
            Self::Literal(rule) => rule.spoken.iter().map(|phrase| phrase_key(phrase, rule.case_sensitive)).collect(),
        }
    }
}

fn phrase_key(phrase: &str, exact: bool) -> (String, bool) {
    (if exact { strip(phrase).to_owned() } else { fold(strip(phrase)) }, exact)
}

impl Options {
    fn from_json(row: &Map<String, Value>) -> Option<Self> {
        let default = Self::default();
        let flag = |key: &str, default: bool| row.get(key).map_or(Some(default), Value::as_bool);
        Some(Self {
            cleanup: flag("cleanup", default.cleanup)?,
            remove_fillers: flag("remove_fillers", default.remove_fillers)?,
            spoken_commands: flag("spoken_commands", default.spoken_commands)?,
            numbers: flag("numbers", default.numbers)?,
            punctuation_model: flag("punctuation_model", default.punctuation_model)?,
            texting_shortcuts: flag("texting_shortcuts", default.texting_shortcuts)?,
            trailing_off: flag("trailing_off", default.trailing_off)?,
        })
    }
}

impl Dictionary {
    pub fn to_json(&self) -> Value {
        let rules: Vec<_> = self.rules.iter().map(|rule| rule.json("type")).collect();
        json!({"version": 2, "options": self.options, "rules": rules})
    }

    /// The options and rules of a file, which may have parts that can't be read: those are left out.
    fn from_file(document: &Map<String, Value>) -> Result<Self, String> {
        let Some(version) = document.get("version") else { return Ok(Self::from_first_version(document)) };
        if version.as_i64() != Some(2) {
            return Err("version must be 2".into());
        }
        let (Some(Value::Object(options)), Some(Value::Array(rows))) = (document.get("options"), document.get("rules"))
        else {
            return Err("options and rules have invalid types".into());
        };
        let mut read = Options::from_json(options).ok_or("an option is neither true nor false")?;
        let rules: Vec<Rule> = rows.iter().enumerate().filter_map(|(at, row)| readable(at, row)).collect();
        if !options.contains_key("trailing_off") {
            // Saved before the switch existed: on for someone who already types "idk", off for everyone else.
            read.trailing_off = types_initials(&rules);
        }
        Ok(Self { options: read, rules })
    }

    /// The first files were one flat list of a phrase and what to write for it.
    fn from_first_version(document: &Map<String, Value>) -> Self {
        let rules = document
            .iter()
            .filter(|(phrase, _)| !strip(phrase).is_empty())
            .filter_map(|(phrase, text)| Some((phrase, text.as_str().filter(|text| !text.is_empty())?)))
            .map(|(phrase, text)| {
                Rule::Literal(Literal {
                    spoken: vec![phrase.clone()],
                    replacement: text.to_owned(),
                    case_sensitive: true,
                    whole_words: true,
                    phonetic: false,
                    enabled: true,
                })
            })
            .collect();
        Self { options: Options::default(), rules }
    }

    /// Options and rules that have to be whole, their type under `kind`. A pattern has to pass `works`.
    pub(crate) fn from_whole(
        options: Option<&Value>,
        rules: Option<&Value>,
        kind: &str,
        works: impl Fn(&str, &str) -> bool,
    ) -> Result<Self, String> {
        let options = options.and_then(Value::as_object).and_then(Options::from_json);
        let (Some(options), Some(rows)) = (options, rules.and_then(Value::as_array)) else {
            return Err("The dictionary needs true or false options and a list of rules.".into());
        };
        let read = |(at, row): (usize, &Value)| {
            Rule::from_json(row, kind)
                .filter(|rule| match rule {
                    Rule::Regex { pattern, replacement, .. } => works(pattern, replacement),
                    Rule::Literal(_) => true,
                })
                .ok_or_else(|| format!("Replacement {} doesn't work. Check its pattern.", at + 1))
        };
        Ok(Self { options, rules: rows.iter().enumerate().map(read).collect::<Result<_, _>>()? })
    }

    /// The dictionary as the window sends it.
    pub(crate) fn from_window(document: &Fields, works: impl Fn(&str, &str) -> bool) -> Result<Self, String> {
        for (index, row) in document.items("rules")?.iter().enumerate() {
            Fields::new(row, format!("rules[{index}]"))?;
        }
        document.section("options")?;
        Self::from_whole(document.object().get("options"), document.object().get("rules"), "kind", works)
    }

    /// This plus the rules only `other` has. A phrase or pattern in both keeps this one's replacement.
    pub(crate) fn with_missing_rules(mut self, other: Self) -> Self {
        let taken: std::collections::HashSet<_> = self.rules.iter().flat_map(Rule::phrases).collect();
        for mut rule in other.rules {
            if let Rule::Literal(literal) = &mut rule {
                let exact = literal.case_sensitive;
                let mut seen = taken.clone();
                literal.spoken.retain(|phrase| seen.insert(phrase_key(phrase, exact)));
                if literal.spoken.is_empty() {
                    continue;
                }
            } else if rule.phrases().iter().any(|phrase| taken.contains(phrase)) {
                continue;
            }
            self.rules.push(rule);
        }
        self
    }
}

fn readable(at: usize, row: &Value) -> Option<Rule> {
    let rule = Rule::from_json(row, "type");
    if rule.is_none() {
        log::warn!("Dictionary rule {} ignored: it can't be read", at + 1);
    }
    rule
}

/// Whether a rule writes its phrase's initials: "i don't know" typed as "idk".
fn types_initials(rules: &[Rule]) -> bool {
    rules.iter().any(|rule| {
        let Rule::Literal(rule) = rule else { return false };
        let written = strip(&rule.replacement);
        let is_lower =
            rule.replacement.chars().any(char::is_lowercase) && !rule.replacement.chars().any(char::is_uppercase);
        rule.enabled
            && is_lower
            && written.chars().count() >= 3
            && rule.spoken.iter().any(|phrase| {
                split_words(&fold(phrase)).filter_map(|word| word.chars().next()).collect::<String>() == written
            })
    })
}

fn read(path: &Path) -> Result<Dictionary, ReadError> {
    Dictionary::from_file(&read_words(path)?).map_err(ReadError::Damaged)
}

impl DictionaryFile {
    pub fn new(path: PathBuf) -> Self {
        Self { path, writing: Mutex::default() }
    }

    /// The dictionary for dictating; without one that can be read, an empty one.
    pub fn load(&self) -> Dictionary {
        match read(&self.path) {
            Ok(dictionary) => dictionary,
            Err(ReadError::Closed(error)) if error.kind() == io::ErrorKind::NotFound => Dictionary::default(),
            Err(error) => {
                log::warn!("Dictionary ignored: {error}");
                Dictionary::default()
            }
        }
    }

    /// The dictionary for the window, which saves back all of what it was given. An error when the file can't be
    /// opened just now: given as empty, it would be saved as empty.
    pub fn to_edit(&self) -> io::Result<Dictionary> {
        let _writing = unpoisoned(&self.writing);
        read_before_saving(&self.path, read)
    }

    pub fn save(&self, dictionary: &Dictionary) -> io::Result<()> {
        let _writing = unpoisoned(&self.writing);
        read_before_saving(&self.path, read)?;
        write_whole(&self.path, &format!("{:#}\n", dictionary.to_json()))
    }

    pub fn update(&self, change: impl FnOnce(Dictionary) -> Dictionary) -> io::Result<()> {
        let _writing = unpoisoned(&self.writing);
        let before = read_before_saving(&self.path, read)?;
        let after = change(before.clone());
        if after == before && self.path.exists() {
            return Ok(());
        }
        write_whole(&self.path, &format!("{:#}\n", after.to_json()))
    }
}

#[cfg(test)]
mod tests {
    use std::fs;

    use super::*;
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
    fn a_dictionary_of_thousands_of_rules_comes_back_as_saved() {
        let folder = Scratch::new();
        let file = DictionaryFile::new(folder.join("dictionary.json"));
        assert_eq!(file.load(), Dictionary::default());
        let mut rules: Vec<Rule> =
            (0..3000).map(|n| literal(&[&format!("wörd {n}"), "東京"], &format!("Wörd-{n} ✓"))).collect();
        rules.push(Rule::Regex { pattern: r"\bcolou?r\b".into(), replacement: r"\g<0>".into(), enabled: false });
        let dictionary = Dictionary { options: Options { numbers: true, ..Options::default() }, rules };
        file.save(&dictionary).unwrap();
        assert_eq!(file.load(), dictionary);
        assert_eq!(file.to_edit().unwrap(), dictionary);
    }

    #[test]
    fn one_letter_from_an_old_editor_costs_neither_the_other_rules_nor_the_file() {
        let folder = Scratch::new();
        let path = folder.join("dictionary.json");
        let rule = |spoken: &str| format!(r#"{{"type": "literal", "spoken": ["{spoken}"], "replacement": "x"}}"#);
        let saved = format!(r#"{{"version": 2, "options": {{}}, "rules": [{}, {}]}}"#, rule("M#ller"), rule("btw"));
        let saved: Vec<u8> = saved.bytes().map(|byte| if byte == b'#' { 0xfc } else { byte }).collect();
        fs::write(&path, &saved).unwrap();
        let file = DictionaryFile::new(path.clone());
        let rules = [literal(&["M\u{fffd}ller"], "x"), literal(&["btw"], "x")];
        assert_eq!(file.load().rules, rules);
        assert_eq!(file.to_edit().unwrap().rules, rules, "the window shows them too");
        assert_eq!(fs::read(&path).unwrap(), saved);
    }

    #[test]
    fn a_part_that_cannot_be_read_is_left_out_and_the_rest_stays() {
        let folder = Scratch::new();
        let path = folder.join("dictionary.json");
        fs::write(
            &path,
            r#"{"version": 2, "options": {"cleanup": false}, "rules": [
                {"type": "literal", "spoken": ["btw"], "replacement": "by the way"},
                {"type": "literal", "spoken": [" "], "replacement": "x"},
                {"type": "literal", "spoken": ["a"], "replacement": 5},
                {"type": "literal", "spoken": ["a"], "replacement": "b", "enabled": "yes"},
                {"type": "regex", "pattern": "", "replacement": "b"},
                {"type": "poem"}, 7,
                {"type": "regex", "pattern": "a+", "replacement": ""}]}"#,
        )
        .unwrap();
        let dictionary = DictionaryFile::new(path).load();
        assert!(!dictionary.options.cleanup && dictionary.options.texting_shortcuts);
        assert_eq!(dictionary.rules.len(), 2);
    }

    #[test]
    fn the_first_kind_of_file_still_reads_with_exact_case() {
        let folder = Scratch::new();
        let path = folder.join("dictionary.json");
        fs::write(&path, r#"{"github": "GitHub", " ": "x", "empty": "", "number": 4}"#).unwrap();
        let dictionary = DictionaryFile::new(path).load();
        let [Rule::Literal(rule)] = &dictionary.rules[..] else { panic!("{dictionary:?}") };
        assert_eq!(
            (rule.spoken[0].as_str(), rule.replacement.as_str(), rule.case_sensitive),
            ("github", "GitHub", true)
        );
    }

    #[test]
    fn trailing_off_starts_on_only_for_someone_who_already_types_initials() {
        let folder = Scratch::new();
        let path = folder.join("dictionary.json");
        let file = DictionaryFile::new(path.clone());
        for (spoken, written, on) in [
            ("I don't know", "idk", true),
            ("I don't know", "IDK", false),
            ("by way", "bw", false),
            ("okay", "idk", false),
        ] {
            let rule = json!({"type": "literal", "spoken": [spoken], "replacement": written});
            let document = json!({"version": 2, "options": {}, "rules": [rule]});
            fs::write(&path, document.to_string()).unwrap();
            assert_eq!(file.load().options.trailing_off, on, "{written}");
        }
    }

    #[test]
    fn an_imported_dictionary_keeps_the_words_only_this_pc_has() {
        let imported =
            Dictionary { rules: vec![literal(&["Skribb"], "Skryb"), literal(&["x"], "y")], ..Dictionary::default() };
        let pattern = Rule::Regex { pattern: "a+".into(), replacement: "a".into(), enabled: true };
        let here = Dictionary {
            rules: vec![literal(&["skribb ", "scrib", "SCRIB"], "Scribe"), pattern.clone(), literal(&["X"], "z")],
            ..Dictionary::default()
        };
        let together = imported.with_missing_rules(here);
        assert_eq!(together.rules[2..], [literal(&["scrib"], "Scribe"), pattern]);
    }

    #[test]
    fn a_dictionary_with_a_broken_rule_is_refused_naming_it() {
        let works = |pattern: &str, _: &str| pattern != "(";
        let sent = |rules: Value| json!({"options": Options::default(), "rules": rules, "people": []});
        let read = |document: &Value| Dictionary::from_window(&Fields::new(document, "dictionary").unwrap(), works);
        let good = json!({"kind": "literal", "spoken": ["a"], "replacement": "b", "fired": 4});
        assert_eq!(read(&sent(json!([good]))).unwrap().rules, [literal(&["a"], "b")]);
        for (rules, why) in [
            (
                json!([good, {"kind": "regex", "pattern": "(", "replacement": ""}]),
                "Replacement 2 doesn't work. Check its pattern.",
            ),
            (json!([{"spoken": ["a"], "replacement": "b"}]), "Replacement 1 doesn't work. Check its pattern."),
            (json!([5]), "rules[0] must be an object."),
            (json!({}), "dictionary.rules must be a list."),
        ] {
            assert_eq!(read(&sent(rules)), Err(why.to_owned()));
        }
        let options = json!({"options": {"cleanup": 1}, "rules": []});
        assert_eq!(read(&options), Err("The dictionary needs true or false options and a list of rules.".into()));
    }
}
