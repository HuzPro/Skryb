use serde_json::Value;

use crate::caret::{self, CaretContext, fit_to_caret};
use crate::cleanup::commands::apply_spoken_commands;
use crate::cleanup::fillers::remove_fillers;
use crate::cleanup::numbers::{format_numbers, is_written_number, next_label, number_on_its_own, number_over_a_number};
use crate::cleanup::pauses::join_pause_breaks;
use crate::cleanup::stutters::collapse_stutters;
use crate::cleanup::texting::{TextingWords, drop_search_entry_stop};
use crate::cleanup::{self};
use crate::dictionary::{Dictionary, LiteralRule, Options, Rule, texting_words};
use crate::language::is_english_text;
use crate::people::{People, Term, swap_rules};
use crate::repick::{Repick, correction_pair, keep_written_case, repick};
use crate::steps::or_before;
use crate::swaps::Swaps;
use crate::unicode::{is_word, split_words, trim};
use crate::word_alternatives::{RepickMemory, RepickWordOptions, label_letter_follows, repick_word};

/// Turns what the engine heard into the text that is typed, with the dictionary, the people list
/// and the cleanup switches as they were when it was built.
pub struct Pipeline {
    options: Options,
    rules: Vec<Rule>,
    terms: Vec<Term>,
    swaps: Swaps,
    texting: Option<TextingWords>,
    /// Names and replacements with a capital, which keep it in the middle of a sentence.
    preserve_case: Vec<String>,
    repick_memory: RepickMemory,
}

/// Live streaming text pipeline carrying cross-chunk right-glue state.
pub struct StreamingPipeline {
    remove_fillers: bool,
    swaps: Swaps,
    rule_keys: Vec<String>,
    glue_next: bool,
}

/// Extra context for `Pipeline::process_full`.
#[derive(Default)]
pub struct ProcessOptions<'a> {
    pub language: Option<&'a str>,
    pub alternatives: &'a [&'a str],
    pub hwnd: isize,
    pub secret: bool,
    pub repick_memory: Option<&'a RepickMemory>,
}

#[derive(Debug, Clone, PartialEq, Default)]
pub struct Processed {
    pub text: String,
    /// The key of each rule that made a swap, once per swap: what `rule_counts.json` counts.
    pub rules_fired: Vec<String>,
    /// A spelling to suggest for the people list, as (heard, written) pairs.
    pub suggestions: Vec<(String, String)>,
}

impl Pipeline {
    /// `dictionary` and `people` are the saved files, `Null` for one that is not there.
    pub fn new(dictionary: &Value, people: &Value) -> Pipeline {
        Pipeline::build(Dictionary::from_saved(dictionary), People::from_saved(people).terms)
    }

    pub fn build(dictionary: Dictionary, terms: Vec<Term>) -> Pipeline {
        cleanup::prepare();
        caret::prepare();
        let options = dictionary.options.in_effect();
        let texting = options.texting_shortcuts.then(|| TextingWords::new(texting_words(&dictionary.rules))).flatten();
        let preserve_case = capitalized_phrases(&dictionary.rules, &terms);
        let mut rules = dictionary.rules;
        rules.extend(swap_rules(&terms).into_iter().map(Rule::Literal));
        Pipeline {
            options,
            swaps: Swaps::new(&rules),
            rules,
            terms,
            texting,
            preserve_case,
            repick_memory: RepickMemory::new(),
        }
    }

    /// The same words for live text, which comes in pieces.
    pub fn streaming(&self) -> StreamingPipeline {
        let (safe_rules, rule_keys): (Vec<_>, Vec<_>) =
            self.rules.iter().filter_map(|rule| Some((streaming_rule(rule.clone())?, rule.key()))).unzip();
        StreamingPipeline {
            remove_fillers: self.options.remove_fillers,
            swaps: Swaps::new(&safe_rules),
            rule_keys,
            glue_next: false,
        }
    }

    pub fn terms(&self) -> &[Term] {
        &self.terms
    }

    /// The text with no text box to fit it to.
    pub fn process(&self, raw: &str) -> Processed {
        self.process_at(raw, &CaretContext::default(), "")
    }

    /// The text as it is typed at a caret in the app `process` ("chrome.exe").
    pub fn process_at(&self, raw: &str, context: &CaretContext, process: &str) -> Processed {
        self.process_at_with_language(raw, context, process, None)
    }

    /// Like `process_at`, with the language code reported by the speech model.
    pub fn process_at_with_language(
        &self,
        raw: &str,
        context: &CaretContext,
        process: &str,
        language: Option<&str>,
    ) -> Processed {
        self.process_full(raw, context, process, &ProcessOptions { language, ..ProcessOptions::default() })
    }

    /// Full batch processing with language, ASR beam alternatives, window handle, and repick memory.
    pub fn process_full(
        &self,
        raw: &str,
        context: &CaretContext,
        process: &str,
        extra: &ProcessOptions<'_>,
    ) -> Processed {
        let options = &self.options;
        let english = reads_as_english(raw, extra.language);
        let mut text = raw.to_owned();
        if options.remove_fillers && english {
            text = without_fillers_and_stutters(text);
        }
        // Before the spoken commands, so a full stop asked for by saying "period" is no pause.
        if english {
            text = after_step("pauses", text, |text| Some(join_pause_breaks(text, options.trailing_off)));
        }
        if options.spoken_commands {
            text = after_step("spoken commands", text, apply_spoken_commands);
        }
        if text.ends_with(['.', '?', '!', '؟']) {
            text.push(' ');
        }
        // Before the dictionary, so its rules match what is typed: "V 3 lab", not "V three lab".
        if options.numbers && english {
            text = after_step("numbers", text, format_numbers);
        }
        self.place(&text, context, process, extra)
    }

    fn place(&self, text: &str, context: &CaretContext, process: &str, extra: &ProcessOptions<'_>) -> Processed {
        let as_it_is = |text: &str| Processed { text: text.to_owned(), ..Processed::default() };
        if !trim(&context.selected).is_empty()
            && let Some(picked) = or_before("re-pick", None, || {
                repick(text, &context.selected, &self.terms).map(|picked| place_repick(picked, context, process))
            })
        {
            return picked;
        }
        let swapped = or_before("dictionary", as_it_is(text), || {
            let (swapped, fired) = self.swaps.apply(text);
            let swapped = self.texting.as_ref().map(|texting| texting.join(&swapped)).unwrap_or(swapped);
            let rules_fired = fired.iter().map(|rule| self.rules[*rule].key()).collect();
            Processed { text: swapped, rules_fired, suggestions: Vec::new() }
        });
        or_before("caret", swapped.clone(), || self.fit(text, swapped, context, process, extra))
    }

    /// `swapped` is what the dictionary made of `text`.
    fn fit(
        &self,
        text: &str,
        swapped: Processed,
        context: &CaretContext,
        process: &str,
        extra: &ProcessOptions<'_>,
    ) -> Processed {
        let selected = trim(&context.selected);
        let mut text = text.to_owned();
        let Processed { text: mut swapped, rules_fired, .. } = swapped;
        let is_english = matches!(extra.language, None | Some("" | "en"));
        if self.options.numbers && is_english && trim(&swapped) == trim(&text) {
            swapped = number_on_its_own(&next_label(&swapped, context), context);
            text = swapped.clone();
        }
        if !selected.is_empty() && is_english && trim(&swapped) == trim(&text) {
            let memory = extra.repick_memory.unwrap_or(&self.repick_memory);
            let repick_opts = RepickWordOptions {
                alternatives: extra.alternatives,
                memory: Some(memory),
                hwnd: extra.hwnd,
                lexicon: None,
                secret: extra.secret,
                numbers: self.options.numbers,
            };
            if let Some(alt_text) = repick_word(&swapped, context, &repick_opts) {
                let fitted = fit_to_caret(&alt_text, context, &[]);
                let text = drop_search_entry_stop(fitted, process, context);
                return Processed { text, rules_fired, suggestions: Vec::new() };
            }
        }
        let mut protected: Vec<&str> = self.preserve_case.iter().map(String::as_str).collect();
        if let Some(texting) = &self.texting {
            protected.extend(texting.name_after(&swapped, &context.before));
        }
        protected.extend(swapped_capital(&text, &swapped));
        let mut fitted = fit_to_caret(&swapped, context, &protected);
        // Only here is the selection known, so until here a small number has stayed a word.
        if self.options.numbers
            && !selected.is_empty()
            && (is_written_number(selected) || (is_english && label_letter_follows(context)))
        {
            fitted = number_over_a_number(fitted);
        }
        if let Some(texting) = &self.texting {
            fitted = texting.drop_stop(fitted, context);
        }
        let fitted = drop_search_entry_stop(fitted, process, context);
        let correction =
            (!selected.is_empty()).then(|| correction_pair(context, &text, &fitted, &self.terms)).flatten();
        Processed { text: fitted, rules_fired, suggestions: correction.into_iter().collect() }
    }
}

/// `text` after the step called `name`, which gives nothing where there is nothing to change.
fn after_step(name: &str, text: String, step: impl FnOnce(&str) -> Option<String>) -> String {
    or_before(name, None, || step(&text)).unwrap_or(text)
}

/// A text nobody can tell the language of is left alone by what reads English words.
fn reads_as_english(text: &str, language: Option<&str>) -> bool {
    or_before("language", false, || is_english_text(text, language))
}

fn without_fillers_and_stutters(text: String) -> String {
    let text = after_step("fillers", text, |text| Some(remove_fillers(text)));
    after_step("stutters", text, |text| Some(collapse_stutters(text)))
}

impl StreamingPipeline {
    pub fn process(&mut self, raw: &str) -> Processed {
        self.process_with_language(raw, None)
    }

    pub fn process_with_language(&mut self, raw: &str, language: Option<&str>) -> Processed {
        let mut text = raw.to_owned();
        if self.remove_fillers && reads_as_english(raw, language) {
            text = without_fillers_and_stutters(text);
        }
        if text.is_empty() {
            return Processed::default();
        }
        if self.glue_next {
            let trimmed = text.trim_start_matches([' ', '\t']);
            if trimmed.is_empty() {
                return Processed::default();
            }
            text = trimmed.to_owned();
        }
        let (swapped, fired, glue_next) =
            or_before("dictionary", (text.clone(), Vec::new(), false), || self.swaps.apply_tracking_glue(&text));
        self.glue_next = glue_next;
        Processed {
            text: swapped,
            rules_fired: fired.iter().map(|&idx| self.rule_keys[idx].clone()).collect(),
            suggestions: Vec::new(),
        }
    }

    pub fn reset(&mut self) {
        self.glue_next = false;
    }
}

fn streaming_rule(rule: Rule) -> Option<Rule> {
    match rule {
        Rule::Regex(regex) => Some(Rule::Regex(regex)),
        Rule::Literal(literal) => {
            let spoken: Vec<String> =
                literal.spoken.into_iter().filter(|alias| split_words(alias).count() == 1).collect();
            (!spoken.is_empty()).then_some(Rule::Literal(LiteralRule { spoken, phonetic: false, ..literal }))
        }
    }
}

/// No swaps after a re-pick: the ordinary word can be a heard-as spelling of the name, so they
/// would undo it.
fn place_repick(picked: Repick, context: &CaretContext, process: &str) -> Processed {
    let mut fitted = fit_to_caret(&picked.text, context, &[]);
    let mut suggestions = Vec::new();
    if let Some(written) = picked.written {
        fitted = keep_written_case(&fitted, &written);
        suggestions = picked.heard.into_iter().map(|heard| (heard, written.clone())).collect();
    }
    Processed { text: drop_search_entry_stop(fitted, process, context), rules_fired: Vec::new(), suggestions }
}

fn capitalized_phrases(rules: &[Rule], terms: &[Term]) -> Vec<String> {
    let written = terms.iter().map(|term| term.written.as_str());
    let replacements = rules.iter().filter_map(|rule| match rule {
        Rule::Literal(rule) if rule.enabled => Some(trim(&rule.replacement)),
        _ => None,
    });
    let mut phrases: Vec<String> =
        written.chain(replacements).filter(|phrase| phrase.contains(char::is_uppercase)).map(str::to_owned).collect();
    phrases.sort();
    phrases.dedup();
    phrases
}

/// The first word, when a swap put it there with a capital.
fn swapped_capital<'t>(before: &str, after: &'t str) -> Option<&'t str> {
    fn first_word(text: &str) -> Option<&str> {
        let rest = &text[text.find(is_word)?..];
        Some(&rest[..rest.find(|c| !is_word(c)).unwrap_or(rest.len())])
    }
    let word = first_word(after)?;
    (word.starts_with(char::is_uppercase) && first_word(before) != Some(word)).then_some(word)
}
