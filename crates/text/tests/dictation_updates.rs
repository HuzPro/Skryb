use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use serde_json::{Value, json};
use skryb_text::{
    CaretContext, MAX_HOTWORDS, Pipeline, ProcessOptions, RepickMemory, Term, default_lexicon, hears_arabic, hint_text,
    hotword_terms, may_be_urdu, with_names,
};

fn numbers_on() -> Value {
    json!({"version": 2, "options": {"cleanup": true, "numbers": true}, "rules": []})
}

fn everything_on() -> Value {
    json!({
        "version": 2,
        "options": {"cleanup": true, "remove_fillers": true, "numbers": true, "trailing_off": true},
        "rules": []
    })
}

fn literal(spoken: &[&str], replacement: &str) -> Value {
    json!({"type": "literal", "spoken": spoken, "replacement": replacement})
}

fn ctx(before: &str, selected: &str, after: &str) -> CaretContext {
    CaretContext { before: before.into(), selected: selected.into(), after: after.into() }
}

#[test]
fn alphanumeric_labels_join_and_ordinary_prose_stays_words() {
    let pipeline = Pipeline::new(&numbers_on(), &Value::Null);
    for (spoken, typed) in [
        ("One A.", "1A. "),
        ("two b", "2b"),
        ("Do one a and two a and three a and stuff.", "Do 1a and 2a and 3a and stuff. "),
        ("Let's go with two B.", "Let's go with 2B. "),
        ("Pick option one a, please.", "Pick option 1a, please. "),
    ] {
        assert_eq!(pipeline.process(spoken).text, typed, "spoken: {spoken}");
    }
    for unchanged in [
        "I take one a day",
        "I only need one a",
        "Which one I want",
        "How should one A M own an email",
        "Ask one or two A. M. s to try it",
        "Give me one a, a big one",
        "She bought one T shirt",
        "one of them and two others",
    ] {
        assert_eq!(pipeline.process(unchanged).text, unchanged, "spoken: {unchanged}");
    }
}

#[test]
fn next_label_mends_misheard_number_only_when_continuing_previous_label() {
    let pipeline = Pipeline::new(&numbers_on(), &Value::Null);
    for (before, spoken, typed) in [
        ("1A. ", "to a", "2A"),
        ("1a\n", "To a.", "2a "),
        ("2A, ", "to b", "2B"),
        ("3b ", "For B.", "4b. "),
        ("7A. ", "to a", "To a"),
        ("I gave it ", "to a", "to a"),
        ("", "to a", "to a"),
    ] {
        assert_eq!(
            pipeline.process_at(spoken, &ctx(before, "", ""), "").text,
            typed,
            "before={before:?} spoken={spoken:?}"
        );
    }
}

#[test]
fn lone_small_number_and_label_letter_selection_become_digits() {
    let pipeline = Pipeline::new(&numbers_on(), &Value::Null);
    for (before, after, typed) in
        [("", "", "2. "), ("Which one?\n", "", "2. "), ("I want ", " of them", "two"), ("I want ", "", "two. ")]
    {
        assert_eq!(pipeline.process_at("Two.", &ctx(before, "", after), "").text, typed);
    }
    for (selected, after, spoken, typed) in
        [("To ", "a", "Two.", "2 "), ("Five ", "b.", "One.", "1 "), ("to ", "apples.", "Two.", "two ")]
    {
        assert_eq!(pipeline.process_at(spoken, &ctx("I have ", selected, after), "").text, typed);
    }
}

#[test]
fn phonetic_sub_span_guard_does_not_swallow_adjacent_words_or_other_entries() {
    let people = json!({"people": [
        {"written": "Thandiwe", "heard_as": ["Tandiwe"], "phonetic": true},
        {"written": "Sindiwe", "heard_as": ["Cindiwe"], "phonetic": true},
        {"written": "Adaeze", "heard_as": ["Adeze"], "phonetic": true},
    ]});
    let pipeline = Pipeline::new(&Value::Null, &people);
    for (heard, typed) in [
        ("is Thandiwe a better name", "is Thandiwe a better name"),
        ("ask Thandeewe a question", "ask Thandiwe a question"),
        ("there's Sindiwe", "there's Sindiwe"),
        ("is that a Adaeze I know", "is that a Adaeze I know"),
    ] {
        assert_eq!(pipeline.process(heard).text, typed, "heard={heard:?}");
    }
    let sisters = json!({"people": [
        {"written": "Katryna", "heard_as": ["Katrina"], "phonetic": true},
        {"written": "Catrina", "heard_as": ["Catriona"], "phonetic": true},
    ]});
    assert_eq!(Pipeline::new(&Value::Null, &sisters).process("Katryna met Catrina").text, "Katryna met Catrina");
}

#[test]
fn explicit_language_protects_short_non_english_utterances() {
    let pipeline = Pipeline::new(&everything_on(), &Value::Null);
    for (spoken, language, typed) in [
        ("Comprei um livro ontem.", Some("pt"), "Comprei um livro ontem. "),
        ("Kto ten pan?", Some("pl"), "Kto ten pan? "),
        ("Um, ten books.", Some("en"), "10 books. "),
        ("Um, ten books.", Some("ar"), "10 books. "),
        ("Um, ten books.", None, "10 books. "),
    ] {
        assert_eq!(pipeline.process_at_with_language(spoken, &CaretContext::default(), "", language).text, typed);
    }
}

#[test]
fn word_alternatives_cycles_homophones_digits_and_beam_without_looping_back() {
    assert!(default_lexicon().is_known_word("two"));
    let memory = RepickMemory::new();
    let pipeline = Pipeline::new(&numbers_on(), &Value::Null);
    let beam = ["Two", "2", "True", "Too"];

    let opts = ProcessOptions {
        language: Some("en"),
        alternatives: &beam,
        hwnd: 101,
        secret: false,
        repick_memory: Some(&memory),
    };

    let first = pipeline.process_full("Two.", &ctx("I want ", "two ", "go home."), "", &opts).text;
    assert_eq!(first, "to ");

    let second = pipeline.process_full("Two.", &ctx("I want ", "to", " go home."), "", &opts).text;
    assert!(second == "too" || second == "2", "unexpected second: {second:?}");

    let third = pipeline.process_full("Two.", &ctx("I want ", &format!("{second} "), "go home."), "", &opts).text;
    let third_trimmed = third.trim();
    assert!(third_trimmed != second && (third_trimmed == "too" || third_trimmed == "2"));

    let fourth = pipeline.process_full("Two.", &ctx("I want ", &third, "go home."), "", &opts).text;
    assert_eq!(fourth, "true ");

    let fifth = pipeline.process_full("Two.", &ctx("I want ", "true ", "go home."), "", &opts).text;
    assert_eq!(fifth, "two ");
}

#[test]
fn word_alternatives_disambiguates_common_pairs_and_respects_guards() {
    let cases = [
        ("me ", "two", "", "Two.", "too "),
        ("me ", "two", ". Next sentence", "Two.", "too"),
        ("I think ", "there ", "going.", "There.", "they're "),
        ("That is ", "there ", "house.", "There.", "their "),
        ("Walk over ", "their", ".", "There.", "there"),
        ("Done. ", "Your ", "welcome.", "Your.", "You're "),
        ("Better ", "then ", "nothing.", "Then.", "than "),
        ("Clear the ", "cash ", "memory.", "Cash.", "cache "),
        ("It had a big ", "affect ", "on us.", "Affect.", "effect "),
        ("Thanks ", "four ", "helping.", "Four.", "for "),
    ];
    for (before, selected, after, spoken, expected) in cases {
        let pipeline = Pipeline::new(&numbers_on(), &Value::Null);
        let out = pipeline
            .process_full(
                spoken,
                &ctx(before, selected, after),
                "",
                &ProcessOptions { language: Some("en"), ..Default::default() },
            )
            .text;
        assert_eq!(out, expected, "case {before:?}[{selected:?}]{after:?}");
    }

    // Dictionary rules, people terms, password boxes, and self-learning guards remain intact.
    let dict = json!({"version": 2, "options": {"cleanup": true}, "rules": [literal(&["rep"], "Account Manager")]});
    assert_eq!(
        Pipeline::new(&dict, &Value::Null).process_at("Rep.", &ctx("Ask the ", "rep ", "today."), "").text,
        "Account Manager "
    );

    let people = json!({"people": [{"written": "Skryb", "heard_as": ["scribe"]}]});
    assert_eq!(
        Pipeline::new(&Value::Null, &people).process_at("Scribe.", &ctx("I opened ", "scribe ", "again."), "").text,
        "Skryb "
    );

    // Homophone repick never creates a self-learning suggestion.
    let res = Pipeline::new(&Value::Null, &Value::Null).process_at("Two.", &ctx("I want ", "two ", "go."), "");
    assert_eq!(res.text, "to ");
    assert!(res.suggestions.is_empty());

    // Password box (empty caret + secret=true) never reads or writes chain memory.
    let memory = RepickMemory::new();
    let pw = Pipeline::new(&Value::Null, &Value::Null).process_full(
        "Two.",
        &CaretContext::default(),
        "",
        &ProcessOptions { language: Some("en"), secret: true, repick_memory: Some(&memory), ..Default::default() },
    );
    assert_eq!(pw.text, "Two. ");
    assert!(memory.active(&(0, String::new(), String::new()), "to").is_none());

    // Memory expires after 45s TTL.
    let now = Arc::new(AtomicU64::new(0));
    let clock_now = now.clone();
    let expiring = RepickMemory::with_clock(Arc::new(move || clock_now.load(Ordering::Relaxed) as f64), 45.0);
    let anchor = (7, "I want".into(), "go".into());
    expiring.record(anchor.clone(), "two".into(), vec!["two".into(), "to".into()], "to".into());
    assert!(expiring.active(&anchor, "to").is_some());
    now.store(46, Ordering::Relaxed);
    assert!(expiring.active(&anchor, "to").is_none());
}

#[test]
fn streaming_pipeline_preserves_cross_chunk_glue_and_counts_original_rules() {
    let dict = json!({
        "version": 2,
        "options": {"cleanup": true, "remove_fillers": true, "numbers": true, "spoken_commands": true},
        "rules": [
            literal(&[" underscore "], "_"),
            literal(&["git", "git hub"], "Git"),
            {"type": "regex", "pattern": r"\bissue (\d+)\b", "replacement": r"#\1"},
            {"type": "literal", "spoken": ["github"], "replacement": "GitHub", "phonetic": true},
        ]
    });
    let mut stream = Pipeline::new(&dict, &Value::Null).streaming();

    // Cross-chunk right glue eats the leading space of the next chunk, and reset clears it.
    assert_eq!(stream.process("foo").text, "foo");
    assert_eq!(stream.process(" underscore").text, "_");
    assert_eq!(stream.process(" bar").text, "bar");
    assert_eq!(stream.process(" underscore").text, "_");
    stream.reset();
    assert_eq!(stream.process(" new").text, " new");

    // Fillers, single-token literals, and regex apply; phrase rules, numbers, commands, and phonetic rules do not.
    let res = stream.process("um git hub issue 42 comma get hub twenty percent");
    assert_eq!(res.text, "Git hub #42 comma get hub twenty percent");
    assert_eq!(
        res.rules_fired,
        vec![r#"["literal", ["git", "git hub"], "Git"]"#, r##"["regex", "\\bissue (\\d+)\\b", "#\\1"]"##]
    );
}

#[test]
fn hotwords_and_urdu_arabic_helpers() {
    // 70-newest hotword builder and speaker name merging.
    let many: Vec<Term> = (0..1000).map(|i| Term { written: format!("Name{i}"), ..Term::default() }).collect();
    let hot = hotword_terms(&many);
    assert_eq!(hot.len(), MAX_HOTWORDS);
    assert_eq!(hot[0], "Name930");
    assert_eq!(hot[69], "Name999");

    let combined = with_names(&[Term { written: "Skryb".into(), ..Term::default() }], &["", "skryb", "Omar", " Omar "]);
    assert_eq!(hint_text(&combined).as_deref(), Some("Names and terms that may come up: Skryb, Omar."));

    // may_be_urdu and hears_arabic thresholds.
    assert!(may_be_urdu("ar", 0.995, "en"));
    assert!(!may_be_urdu("ar", 0.99995, "en"));
    assert!(!may_be_urdu("ar", 0.995, "ar"));
    assert!(!may_be_urdu("de", 0.995, "en"));
    assert!(hears_arabic("ar", 0.11));
    assert!(!hears_arabic("ar", 0.09));
    assert!(!hears_arabic("en", 0.99));
}
