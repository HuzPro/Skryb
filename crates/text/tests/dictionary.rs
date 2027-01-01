use serde_json::{Value, json};
use skryb_text::{Dictionary, Options, Pipeline};

fn literal(spoken: &str, replacement: &str) -> Value {
    json!({"type": "literal", "spoken": [spoken], "replacement": replacement})
}

fn saved(options: Value, rules: Vec<Value>) -> Value {
    json!({"version": 2, "options": options, "rules": rules})
}

fn typed(dictionary: &Value, raw: &str) -> String {
    Pipeline::new(dictionary, &Value::Null).process(raw).text
}

#[test]
fn a_new_user_starts_with_cleanup_and_texting_shortcuts_on_and_the_rest_off() {
    let options = Dictionary::from_saved(&Value::Null).options;
    let all = json!({"cleanup": true, "texting_shortcuts": true});
    assert_eq!(options, Dictionary::read(&saved(all, vec![])).unwrap().options);
    assert!(!options.remove_fillers && !options.numbers && !options.trailing_off);
}

#[test]
fn a_dictionary_saved_before_the_trailing_off_switch_has_it_on_only_for_someone_who_texts() {
    let trails_off = |rules| Dictionary::from_saved(&saved(json!({"numbers": true}), rules)).options.trailing_off;
    assert!(trails_off(vec![literal("I don't know", "idk")]));
    assert!(!trails_off(vec![literal("application programming interface", "API")]));
    assert!(!trails_off(vec![]));
}

#[test]
fn with_cleanup_off_every_switch_rests_and_keeps_its_value() {
    let options = Options { cleanup: false, remove_fillers: true, ..Options::default() };
    assert!(!options.in_effect().remove_fillers && !options.in_effect().texting_shortcuts);
    assert!(options.remove_fillers);
}

#[test]
fn a_broken_rule_is_skipped_when_loading_and_named_when_the_window_sends_it() {
    let broken = json!({"type": "regex", "pattern": "(open", "replacement": ""});
    let document = saved(json!({}), vec![literal("teh", "the"), broken]);
    assert_eq!(Dictionary::from_saved(&document).rules.len(), 1);
    assert_eq!(Dictionary::from_window(&document).unwrap_err(), "Replacement 2 doesn't work. Check its pattern.");
}

#[test]
fn a_file_that_is_no_dictionary_is_an_empty_one_and_an_error_when_read_to_be_saved_again() {
    for document in [json!([1]), json!({"version": 3}), json!({"version": 2, "options": {"numbers": 1}, "rules": []})] {
        assert_eq!(Dictionary::from_saved(&document), Dictionary::default());
        assert!(Dictionary::read(&document).is_err());
    }
}

#[test]
fn a_dictionary_comes_back_from_its_own_json() {
    let regex = json!({"type": "regex", "pattern": r"(\d+) km", "replacement": r"\1km"});
    let document = saved(json!({"numbers": true}), vec![literal("größe", "Größe"), regex]);
    let dictionary = Dictionary::from_saved(&document);
    assert_eq!(Dictionary::read(&dictionary.to_json()), Ok(dictionary));
}

#[test]
fn importing_adds_only_phrases_that_have_no_rule_yet() {
    let rule = |spoken: &[&str], replacement| json!({"type": "literal", "spoken": spoken, "replacement": replacement});
    let mut own = Dictionary::from_saved(&saved(json!({}), vec![rule(&["New York"], "NYC")]));
    let other = Dictionary::from_saved(&saved(
        json!({}),
        vec![rule(&[" new york ", "big apple"], "New York City"), rule(&["NEW YORK"], "x")],
    ));
    own.add_missing_rules(&other);
    assert_eq!(own.rules.len(), 2);
    assert_eq!(own.rules[1].key(), r#"["literal", ["big apple"], "New York City"]"#);
}

#[test]
fn the_longest_phrase_wins_where_two_rules_overlap() {
    let rules = vec![literal("new york", "NY"), literal("new york city", "NYC"), literal("york", "York")];
    let dictionary = saved(json!({}), rules);
    assert_eq!(typed(&dictionary, "New  York City, new york, york"), "NYC, NY, York");
}

#[test]
fn an_address_takes_the_full_stop_that_ended_the_sentence() {
    let dictionary = saved(json!({}), vec![literal("my mail", "ada@example.org")]);
    assert_eq!(typed(&dictionary, "Write to my mail. Thanks"), "Write to ada@example.org Thanks");
}

#[test]
fn a_phrase_with_a_space_at_its_edge_glues_to_the_word_beside_it() {
    let dictionary = saved(json!({}), vec![literal(" underscore ", "_")]);
    assert_eq!(typed(&dictionary, "user underscore name"), "user_name");
}

#[test]
fn each_swap_counts_for_the_rule_that_made_it() {
    let dictionary = saved(json!({}), vec![literal("teh", "the"), literal("zoë \"z\"", "Zoë")]);
    let pipeline = Pipeline::new(&dictionary, &Value::Null);
    let fired = pipeline.process("teh cat, zoë \"z\" and teh dog").rules_fired;
    let the = r#"["literal", ["teh"], "the"]"#;
    assert_eq!(fired, [the, r#"["literal", ["zoë \"z\""], "Zoë"]"#, the]);
}

#[test]
fn thousands_of_rules_each_still_find_their_own_words() {
    let rules = (0..5000).map(|n| literal(&format!("word{n} é"), &format!("W{n}"))).collect();
    let dictionary = saved(json!({}), rules);
    assert_eq!(typed(&dictionary, "a word7 É b word4999 é c word49999 é"), "a W7 b W4999 c word49999 é");
}
