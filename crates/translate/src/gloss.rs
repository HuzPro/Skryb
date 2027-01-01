//! Word-by-word English glossing of Arabic lines using grammar-locked JSON output.

use std::fmt;

use serde_json::Value;

use crate::words::{collapse_whitespace, split_words};

pub const MAX_GLOSS_CHARS: usize = 60;
pub const WORDS_PER_CALL: usize = 48;

const GLOSS_CHAR: &str = r#"[^"\\\x00-\x1f\u0600-\u06ff\u0750-\u077f\u08a0-\u08ff\ufb50-\ufdff\ufe70-\ufeff]"#;
const GLOSS_START: &str = r#"[^ "\\\x00-\x1f\u0600-\u06ff\u0750-\u077f\u08a0-\u08ff\ufb50-\ufdff\ufe70-\ufeff]"#;

pub type Gloss = Vec<(String, String)>;

/// Validation error for a model's gloss answer; never contains the user's words.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GlossError(pub String);

impl fmt::Display for GlossError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for GlossError {}

/// Return true when `word` contains at least one Arabic letter (excluding standalone punctuation).
pub fn is_arabic(word: &str) -> bool {
    word.chars().any(is_arabic_letter)
}

fn is_arabic_letter(c: char) -> bool {
    matches!(
        c,
        '\u{0620}'..='\u{063f}'
            | '\u{0641}'..='\u{064a}'
            | '\u{066e}'..='\u{066f}'
            | '\u{0671}'..='\u{06d3}'
            | '\u{06d5}'
            | '\u{06ee}'..='\u{06ef}'
            | '\u{06fa}'..='\u{06fc}'
            | '\u{06ff}'
            | '\u{0750}'..='\u{077f}'
            | '\u{08a0}'..='\u{08c9}'
            | '\u{fb50}'..='\u{fdfb}'
            | '\u{fe70}'..='\u{fefc}'
    )
}

/// Pair every written word of `line` with its English gloss in order.
pub fn gloss_line<E, F>(line: &str, mut complete: F, translation: &str) -> Result<Gloss, E>
where
    E: From<GlossError>,
    F: FnMut(&str, usize, Option<&str>) -> Result<String, E>,
{
    let words: Vec<&str> = split_words(line).collect();
    let arabic: Vec<&str> = words.iter().copied().filter(|word| is_arabic(word)).collect();
    let chunked = arabic.len() > WORDS_PER_CALL;
    let mut glosses = Vec::with_capacity(arabic.len());
    for batch in arabic.chunks(WORDS_PER_CALL) {
        let joined;
        let (context, hint) = if chunked {
            joined = batch.join(" ");
            (joined.as_str(), "")
        } else {
            (line, translation)
        };
        let prompt = gloss_prompt(context, batch, hint);
        let grammar = gloss_grammar(batch);
        let answer = complete(&prompt, budget(batch), Some(&grammar))?;
        glosses.extend(read_glosses(&answer, batch)?);
    }
    let mut found = glosses.into_iter();
    Ok(words
        .into_iter()
        .map(|word| {
            let gloss = if is_arabic(word) { found.next().unwrap_or_default() } else { word.to_owned() };
            (word.to_owned(), gloss)
        })
        .collect())
}

/// Build the user prompt asking for word-by-word English glosses of `words`.
pub fn gloss_prompt(line: &str, words: &[&str], translation: &str) -> String {
    let example = r#"[{"w":"وبيتهم","g":"and their house"},{"w":"بالسيارة","g":"in the car"}]"#;
    let mut lines = vec![
        "Gloss this spoken Arabic (often Gulf dialect) word by word in English, in order.".to_owned(),
        format!(
            "Give every written word one short English gloss that includes its attached prefixes and suffixes, \
             as a word-by-word Quran translation does. For example: {example}"
        ),
        String::new(),
        format!("Sentence: {line}"),
    ];
    if !translation.is_empty() {
        lines.push(format!("Translation: {translation}"));
    }
    lines.push(String::new());
    lines.push(format!("Answer with a JSON list of these {} words, each with its gloss.", words.len()));
    lines.join("\n")
}

/// Build a llama.cpp GBNF grammar pinning every Arabic word literal in order.
pub fn gloss_grammar(words: &[&str]) -> String {
    let mut lines = Vec::with_capacity(words.len() + 2);
    let root_items: Vec<String> = (0..words.len()).map(|index| format!("w{index}")).collect();
    lines.push(format!(r#"root ::= "[" {} "]""#, root_items.join(r#" "," "#)));
    for (index, word) in words.iter().enumerate() {
        let json_word = serde_json::to_string(word).expect("string serializes to JSON");
        lines.push(format!(r#"w{index} ::= "{{\"w\":" {} ",\"g\":\"" gloss "\"}}""#, gbnf_literal(&json_word)));
    }
    lines.push(format!("gloss ::= {GLOSS_START} {GLOSS_CHAR}{{0,{}}}", MAX_GLOSS_CHARS - 1));
    lines.join("\n") + "\n"
}

/// Parse and validate a grammar-locked JSON gloss list against `words`.
pub fn read_glosses(answer: &str, words: &[&str]) -> Result<Vec<String>, GlossError> {
    let parsed: Value = serde_json::from_str(answer)
        .map_err(|_| GlossError(format!("expected a list of {} glossed words", words.len())))?;
    let Some(items) = parsed.as_array() else {
        return Err(GlossError(format!("expected a list of {} glossed words", words.len())));
    };
    if items.len() != words.len() {
        return Err(GlossError(format!("expected a list of {} glossed words", words.len())));
    }
    let mut glosses = Vec::with_capacity(words.len());
    for (index, (item, &word)) in items.iter().zip(words.iter()).enumerate() {
        let number = index + 1;
        let Some(object) = item.as_object() else {
            return Err(GlossError(format!("no gloss for word {number} of {}", words.len())));
        };
        let word_matches = object.get("w").and_then(Value::as_str) == Some(word);
        let Some(gloss) = object.get("g").and_then(Value::as_str) else {
            return Err(GlossError(format!("no gloss for word {number} of {}", words.len())));
        };
        if !word_matches {
            return Err(GlossError(format!("no gloss for word {number} of {}", words.len())));
        }
        glosses.push(collapse_whitespace(gloss));
    }
    Ok(glosses)
}

fn gbnf_literal(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + 2);
    out.push('"');
    for ch in text.chars() {
        match ch {
            '\\' => out.push_str(r"\\"),
            '"' => out.push_str(r#"\""#),
            other => out.push(other),
        }
    }
    out.push('"');
    out
}

fn budget(words: &[&str]) -> usize {
    64 + words.iter().map(|word| 2 * word.chars().count() + 24).sum::<usize>()
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;
    use crate::testing::words_in_grammar;

    const LINE: &str = "وين حطيت مفاتيح المحل؟";

    #[derive(Default)]
    struct Model {
        calls: Vec<(String, usize, Option<String>)>,
    }

    impl Model {
        fn call(&mut self, prompt: &str, max_tokens: usize, grammar: Option<&str>) -> Result<String, GlossError> {
            self.calls.push((prompt.to_owned(), max_tokens, grammar.map(str::to_owned)));
            let grammar = grammar.expect("gloss call must pass a grammar");
            let items: Vec<Value> = words_in_grammar(grammar)
                .into_iter()
                .map(|word| json!({"w": word, "g": format!("g:{word}")}))
                .collect();
            Ok(serde_json::to_string(&items).unwrap())
        }
    }

    #[test]
    fn every_written_arabic_word_gets_one_gloss_in_the_order_written() {
        let mut model = Model::default();
        let pairs = gloss_line(LINE, |p, m, g| model.call(p, m, g), "").unwrap();
        let expected: Gloss = LINE.split_whitespace().map(|w| (w.to_owned(), format!("g:{w}"))).collect();
        assert_eq!(pairs, expected);
        assert_eq!(model.calls.len(), 1);
    }

    #[test]
    fn a_word_said_twice_is_glossed_twice_in_place() {
        let mut model = Model::default();
        let pairs = gloss_line("زين زين، خلاص زين", |p, m, g| model.call(p, m, g), "").unwrap();
        let words: Vec<&str> = pairs.iter().map(|(w, _)| w.as_str()).collect();
        assert_eq!(words, ["زين", "زين،", "خلاص", "زين"]);
    }

    #[test]
    fn english_words_numbers_and_punctuation_are_their_own_gloss_and_never_sent() {
        let mut model = Model::default();
        let pairs = gloss_line("خلنا نراجع الـ budget قبل 3:30 ، OK؟", |p, m, g| model.call(p, m, g), "").unwrap();
        assert!(pairs.contains(&("budget".into(), "budget".into())));
        assert!(pairs.contains(&("3:30".into(), "3:30".into())));
        assert!(pairs.contains(&("،".into(), "،".into())));
        assert!(pairs.contains(&("OK؟".into(), "OK؟".into())));
        let grammar = model.calls[0].2.as_deref().unwrap();
        assert_eq!(words_in_grammar(grammar), ["خلنا", "نراجع", "الـ", "قبل"]);
    }

    #[test]
    fn a_line_with_no_arabic_letter_needs_no_model() {
        for line in ["", "   ", "\n\t", "Send the invoice today", "12 / 30 - 45"] {
            let mut model = Model::default();
            let pairs = gloss_line(line, |p, m, g| model.call(p, m, g), "").unwrap();
            let expected: Gloss = split_words(line).map(|w| (w.to_owned(), w.to_owned())).collect();
            assert_eq!(pairs, expected);
            assert!(model.calls.is_empty());
        }
    }

    #[test]
    fn a_line_of_thousands_of_words_is_glossed_in_calls_small_enough_for_the_context() {
        let words: Vec<String> = (0..3_000).map(|index| format!("كلمة{index}")).collect();
        let mut model = Model::default();
        let pairs = gloss_line(&words.join(" "), |p, m, g| model.call(p, m, g), "").unwrap();
        let got_words: Vec<String> = pairs.iter().map(|(w, _)| w.clone()).collect();
        let got_glosses: Vec<String> = pairs.iter().map(|(_, g)| g.clone()).collect();
        let expected_glosses: Vec<String> = words.iter().map(|w| format!("g:{w}")).collect();
        assert_eq!(got_words, words);
        assert_eq!(got_glosses, expected_glosses);
        assert_eq!(model.calls.len(), 3_000_usize.div_ceil(WORDS_PER_CALL));
        assert!(model.calls.iter().all(|(_, _, g)| words_in_grammar(g.as_deref().unwrap()).len() <= WORDS_PER_CALL));
    }

    #[test]
    fn the_translation_is_given_as_context_for_a_line_glossed_in_one_call() {
        let mut model = Model::default();
        gloss_line(LINE, |p, m, g| model.call(p, m, g), "Where did you put the shop keys?").unwrap();
        assert!(model.calls[0].0.contains("Translation: Where did you put the shop keys?"));
    }

    #[test]
    fn quotes_and_backslashes_inside_a_word_survive_the_grammar() {
        let words = [r#"قال"زين""#, r"مسار\ملف", "عادي"];
        assert_eq!(words_in_grammar(&gloss_grammar(&words)), words);
    }

    #[test]
    fn the_grammar_leaves_only_english_glosses_open() {
        let grammar = gloss_grammar(&["زين"]);
        let gloss_rule = grammar.lines().last().unwrap();
        assert!(gloss_rule.starts_with("gloss ::= "));
        assert!(gloss_rule.contains(r"\u0600-\u06ff") && gloss_rule.contains('"') && gloss_rule.contains(r"\\"));
    }

    #[test]
    fn the_prompt_asks_for_prefixes_and_suffixes_folded_into_each_gloss() {
        let words: Vec<&str> = split_words(LINE).collect();
        let prompt = gloss_prompt(LINE, &words, "");
        assert!(prompt.contains("prefixes and suffixes"));
        assert!(prompt.contains("and their house"));
        assert!(prompt.contains(&format!("Sentence: {LINE}")));
    }

    #[test]
    fn an_answer_that_does_not_hold_exactly_the_words_is_refused() {
        let bad_answers = [
            r#"[{"w":"وين","g":"where"}]"#,
            r#"[{"w":"حطيت","g":"put"},{"w":"وين","g":"where"}]"#,
            r#"[{"w":"وين حطيت","g":"where put"}]"#,
            r#"{"w":"وين","g":"where"}"#,
            r#"[{"w":"وين"},{"w":"حطيت","g":"put"}]"#,
        ];
        for answer in bad_answers {
            let error = read_glosses(answer, &["وين", "حطيت"]).unwrap_err();
            assert!(!is_arabic(&error.0), "what was said must not reach the log: {}", error.0);
        }
    }

    #[test]
    fn whitespace_inside_a_gloss_is_tidied() {
        assert_eq!(read_glosses(r#"[{"w":"وين","g":"  where   now "}]"#, &["وين"]).unwrap(), ["where now"]);
    }

    #[test]
    fn only_words_with_an_arabic_letter_count_as_arabic() {
        for (word, arabic) in [
            ("وين", true),
            ("؟", false),
            ("،", false),
            ("١٢", false),
            ("budget", false),
            ("الـiPhone", true),
            ("ـ", false),
        ] {
            assert_eq!(is_arabic(word), arabic, "{word}");
        }
    }
}
