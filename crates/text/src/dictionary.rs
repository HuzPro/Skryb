//! The replacements the user made and the switches under "Clean up dictation": `dictionary.json`.

use std::collections::HashSet;

use serde_json::{Map, Value, json};

use crate::pattern::{Pattern, Template};
use crate::unicode::{casefold, is_all_lowercase, split_words, trim};

const SHORTEST_TEXTING_WORD: usize = 3;

/// `cleanup` is the master: with it off the others keep their values but do nothing.
#[derive(Debug, Clone, PartialEq)]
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
    fn default() -> Options {
        Options { texting_shortcuts: true, ..Options::none(true) }
    }
}

impl Options {
    fn none(cleanup: bool) -> Options {
        Options {
            cleanup,
            remove_fillers: false,
            spoken_commands: false,
            numbers: false,
            punctuation_model: false,
            texting_shortcuts: false,
            trailing_off: false,
        }
    }

    pub fn in_effect(&self) -> Options {
        if self.cleanup { self.clone() } else { Options::none(false) }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct LiteralRule {
    pub spoken: Vec<String>,
    pub replacement: String,
    pub case_sensitive: bool,
    pub whole_words: bool,
    pub phonetic: bool,
    pub enabled: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct RegexRule {
    pub pattern: String,
    pub replacement: String,
    pub enabled: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Rule {
    Literal(LiteralRule),
    Regex(RegexRule),
}

#[derive(Debug, Clone, PartialEq, Default)]
pub struct Dictionary {
    pub options: Options,
    pub rules: Vec<Rule>,
}

impl Rule {
    /// What a rule's firings are counted under, the same in `rule_counts.json` as before.
    pub fn key(&self) -> String {
        match self {
            Rule::Literal(rule) => {
                let spoken: Vec<String> = rule.spoken.iter().map(|s| json_text(s)).collect();
                format!("[\"literal\", [{}], {}]", spoken.join(", "), json_text(&rule.replacement))
            }
            Rule::Regex(rule) => format!("[\"regex\", {}, {}]", json_text(&rule.pattern), json_text(&rule.replacement)),
        }
    }

    fn to_json(&self) -> Value {
        match self {
            Rule::Literal(rule) => json!({
                "type": "literal",
                "spoken": rule.spoken,
                "replacement": rule.replacement,
                "case_sensitive": rule.case_sensitive,
                "whole_words": rule.whole_words,
                "phonetic": rule.phonetic,
                "enabled": rule.enabled,
            }),
            Rule::Regex(rule) => json!({
                "type": "regex",
                "pattern": rule.pattern,
                "replacement": rule.replacement,
                "enabled": rule.enabled,
            }),
        }
    }

    /// What the rule matches, so that two rules for the same words share a key.
    fn phrases(&self) -> Vec<((String, bool), String)> {
        match self {
            Rule::Regex(rule) => vec![((format!("pattern {}", rule.pattern), true), rule.pattern.clone())],
            Rule::Literal(rule) => {
                let mut phrases: Vec<((String, bool), String)> = Vec::new();
                for phrase in &rule.spoken {
                    let exact = rule.case_sensitive;
                    let bare = trim(phrase);
                    let key = if exact { bare.to_owned() } else { casefold(bare).into_owned() };
                    let key = (key, exact);
                    match phrases.iter_mut().find(|(known, _)| *known == key) {
                        Some((_, known)) => known.clone_from(phrase),
                        None => phrases.push((key, phrase.clone())),
                    }
                }
                phrases
            }
        }
    }
}

fn json_text(text: &str) -> String {
    Value::from(text).to_string()
}

impl Dictionary {
    /// The saved dictionary. A rule that is not valid is skipped, and a file that is no dictionary
    /// is an empty one; both leave a line in the log. `Null` stands for no file.
    pub fn from_saved(document: &Value) -> Dictionary {
        if document.is_null() {
            return Dictionary::default();
        }
        Dictionary::read(document).unwrap_or_else(|problem| {
            log::warn!("Dictionary ignored: {problem}");
            Dictionary::default()
        })
    }

    /// Like `from_saved`, but says why a document is no dictionary instead of giving an empty one,
    /// which would then be saved over it.
    pub fn read(document: &Value) -> Result<Dictionary, String> {
        let document = document.as_object().ok_or("root must be a JSON object")?;
        let Some(version) = document.get("version") else {
            return Ok(from_first_version(document));
        };
        if version.as_i64() != Some(2) {
            return Err("version must be 2".into());
        }
        let (Some(Value::Object(raw_options)), Some(Value::Array(raw_rules))) =
            (document.get("options"), document.get("rules"))
        else {
            return Err("options and rules have invalid types".into());
        };
        let mut options = read_options(raw_options)?;
        let rules: Vec<Rule> = raw_rules
            .iter()
            .enumerate()
            .filter_map(|(index, rule)| {
                read_rule(rule)
                    .inspect_err(|problem| {
                        log::warn!("Dictionary rule {} ignored: {problem}", index + 1);
                    })
                    .ok()
            })
            .collect();
        if !raw_options.contains_key("trailing_off") {
            // Saved before the switch existed: on for someone who already types "idk".
            options.trailing_off = !texting_words(&rules).is_empty();
        }
        Ok(Dictionary { options, rules })
    }

    /// Input that has to be whole, such as what the settings window sends: the first part that is
    /// not valid is the error.
    pub fn from_window(document: &Value) -> Result<Dictionary, String> {
        const INCOMPLETE: &str = "The dictionary needs true or false options and a list of rules.";
        let options = document.get("options").and_then(Value::as_object);
        let options = options.and_then(|options| read_options(options).ok()).ok_or(INCOMPLETE)?;
        let rules = document
            .get("rules")
            .and_then(Value::as_array)
            .ok_or(INCOMPLETE)?
            .iter()
            .enumerate()
            .map(|(index, rule)| {
                read_rule(rule).map_err(|_| format!("Replacement {} doesn't work. Check its pattern.", index + 1))
            })
            .collect::<Result<_, _>>()?;
        Ok(Dictionary { options, rules })
    }

    pub fn to_json(&self) -> Value {
        let options = &self.options;
        json!({
            "version": 2,
            "options": {
                "cleanup": options.cleanup,
                "remove_fillers": options.remove_fillers,
                "spoken_commands": options.spoken_commands,
                "numbers": options.numbers,
                "punctuation_model": options.punctuation_model,
                "texting_shortcuts": options.texting_shortcuts,
                "trailing_off": options.trailing_off,
            },
            "rules": self.rules.iter().map(Rule::to_json).collect::<Vec<_>>(),
        })
    }

    /// Adds the rules only `other` has. A phrase or pattern in both keeps this one's replacement.
    pub fn add_missing_rules(&mut self, other: &Dictionary) {
        let taken: HashSet<(String, bool)> = self.rules.iter().flat_map(Rule::phrases).map(|(key, _)| key).collect();
        for rule in &other.rules {
            let missing: Vec<String> =
                rule.phrases().into_iter().filter(|(key, _)| !taken.contains(key)).map(|(_, phrase)| phrase).collect();
            if missing.is_empty() {
                continue;
            }
            self.rules.push(match rule {
                Rule::Literal(rule) => Rule::Literal(LiteralRule { spoken: missing, ..rule.clone() }),
                Rule::Regex(_) => rule.clone(),
            });
        }
    }
}

/// Lower-case replacements spelled from their phrase's initials: "i don't know" typed as "idk".
pub fn texting_words(rules: &[Rule]) -> Vec<String> {
    let mut words: Vec<String> = rules
        .iter()
        .filter_map(|rule| match rule {
            Rule::Literal(rule) if rule.enabled => Some(rule),
            _ => None,
        })
        .filter(|rule| {
            let word = trim(&rule.replacement);
            word.chars().count() >= SHORTEST_TEXTING_WORD
                && is_all_lowercase(&rule.replacement)
                && rule
                    .spoken
                    .iter()
                    .any(|alias| split_words(&casefold(alias)).filter_map(|word| word.chars().next()).eq(word.chars()))
        })
        .map(|rule| trim(&rule.replacement).to_owned())
        .collect();
    words.sort();
    words.dedup();
    words
}

/// The first dictionaries were only `{"spoken": "written"}`.
fn from_first_version(document: &Map<String, Value>) -> Dictionary {
    let mut rules = Vec::new();
    for (spoken, written) in document {
        if trim(spoken).is_empty() {
            log::warn!("Dictionary entry ignored: key must be a non-empty string");
            continue;
        }
        let Some(written) = written.as_str().filter(|written| !written.is_empty()) else {
            log::warn!("Dictionary entry '{spoken}' ignored: value must be a non-empty string");
            continue;
        };
        rules.push(Rule::Literal(LiteralRule {
            spoken: vec![spoken.clone()],
            replacement: written.to_owned(),
            case_sensitive: true,
            whole_words: true,
            phonetic: false,
            enabled: true,
        }));
    }
    Dictionary { options: Options::default(), rules }
}

fn read_options(document: &Map<String, Value>) -> Result<Options, String> {
    let read = |name: &str, default: bool| read_switch(document, name, default);
    let default = Options::default();
    Ok(Options {
        cleanup: read("cleanup", default.cleanup)?,
        remove_fillers: read("remove_fillers", default.remove_fillers)?,
        spoken_commands: read("spoken_commands", default.spoken_commands)?,
        numbers: read("numbers", default.numbers)?,
        punctuation_model: read("punctuation_model", default.punctuation_model)?,
        texting_shortcuts: read("texting_shortcuts", default.texting_shortcuts)?,
        trailing_off: read("trailing_off", default.trailing_off)?,
    })
}

fn read_switch(document: &Map<String, Value>, name: &str, default: bool) -> Result<bool, String> {
    match document.get(name) {
        None => Ok(default),
        Some(Value::Bool(value)) => Ok(*value),
        Some(_) => Err(format!("{name} must be boolean")),
    }
}

fn read_rule(document: &Value) -> Result<Rule, String> {
    let document = document.as_object().ok_or("rule must be an object")?;
    match document.get("type").and_then(Value::as_str) {
        Some("literal") => read_literal_rule(document).map(Rule::Literal),
        Some("regex") => read_regex_rule(document).map(Rule::Regex),
        _ => Err("type must be 'literal' or 'regex'".into()),
    }
}

fn read_replacement(document: &Map<String, Value>) -> Result<String, String> {
    let replacement = document.get("replacement").and_then(Value::as_str);
    Ok(replacement.ok_or("replacement must be a string")?.to_owned())
}

fn read_literal_rule(document: &Map<String, Value>) -> Result<LiteralRule, String> {
    let spoken = document.get("spoken").and_then(Value::as_array).ok_or("spoken must be a list")?;
    let spoken: Option<Vec<String>> = spoken
        .iter()
        .map(|alias| {
            let alias = alias.as_str().filter(|alias| !trim(alias).is_empty());
            alias.map(str::to_owned)
        })
        .collect();
    let spoken = spoken.filter(|spoken| !spoken.is_empty()).ok_or("spoken aliases must be non-empty strings")?;
    Ok(LiteralRule {
        spoken,
        replacement: read_replacement(document)?,
        case_sensitive: read_switch(document, "case_sensitive", false)?,
        whole_words: read_switch(document, "whole_words", true)?,
        phonetic: read_switch(document, "phonetic", false)?,
        enabled: read_switch(document, "enabled", true)?,
    })
}

fn read_regex_rule(document: &Map<String, Value>) -> Result<RegexRule, String> {
    let pattern = document
        .get("pattern")
        .and_then(Value::as_str)
        .filter(|pattern| !pattern.is_empty())
        .ok_or("pattern must be a non-empty string")?;
    let replacement = read_replacement(document)?;
    let enabled = read_switch(document, "enabled", true)?;
    compile(pattern, &replacement).map_err(|problem| format!("invalid regex or replacement: {problem}"))?;
    Ok(RegexRule { pattern: pattern.to_owned(), replacement, enabled })
}

pub fn compile(pattern: &str, replacement: &str) -> Result<(Pattern, Template), String> {
    let pattern = Pattern::new(pattern)?;
    let template = Template::new(replacement, &pattern)?;
    Ok((pattern, template))
}
