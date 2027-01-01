use serde_json::{Value, json};
use skryb_text::{CaretContext, People, Pipeline, Suggestion, Term, echoes_hint, hint_text, terms_from_window};

fn list(people: Value) -> People {
    People::from_saved(&json!({"version": 1, "people": people}))
}

fn two_sisters() -> Value {
    json!({"people": [
        {"written": "Mikaela", "note": "design lead", "heard_as": ["Makayla"]},
        {"written": "Michaela"},
        {"written": "Kestril", "heard_as": ["kestrel"]},
        {"written": "Tariq", "phonetic": true},
    ]})
}

fn said_over(raw: &str, selected: &str, before: &str) -> (String, Vec<(String, String)>) {
    let context = CaretContext { before: before.into(), selected: selected.into(), after: String::new() };
    let typed = Pipeline::new(&Value::Null, &two_sisters()).process_at(raw, &context, "");
    (typed.text, typed.suggestions)
}

fn pair(heard: &str, written: &str) -> (String, String) {
    (heard.into(), written.into())
}

#[test]
fn a_hand_edited_list_keeps_its_readable_entries_and_skips_the_broken_ones() {
    let people = list(json!([
        {"written": " Zoë ", "note": "my\n sister", "heard_as": ["zoey", " ", "ZOEY", "zoë"]},
        {"written": ""}, 7, {"written": "Ada", "heard_as": "aida"}, {"written": "ZOË"},
    ]));
    let zoe = Term { written: "Zoë".into(), note: "my sister".into(), heard_as: vec!["zoey".into()], phonetic: false };
    assert_eq!(people.terms, [zoe]);
    assert_eq!(People::read(&people.to_json()), Ok(people));
}

#[test]
fn a_spelling_that_is_another_entry_is_never_swapped() {
    let people = list(json!([
        {"written": "Mia", "heard_as": ["Maya", "mea"]},
        {"written": "Maya", "heard_as": ["MEA"]},
    ]));
    assert_eq!(people.terms[0].heard_as, ["mea"]);
    assert!(people.terms[1].heard_as.is_empty());
}

#[test]
fn the_window_is_told_which_entries_clash() {
    let clash = |rows: Value| terms_from_window(rows.as_array().unwrap()).unwrap_err();
    assert_eq!(clash(json!([{"written": "Ada"}, {"written": "ADA"}])), "“ADA” is in the list twice.");
    assert_eq!(
        clash(json!([{"written": "Ada", "heard_as": ["x"]}, {"written": "Bo", "heard_as": ["X"]}])),
        "“X” can't become both “Ada” and “Bo”."
    );
    assert_eq!(
        clash(json!([{"written": "Ada"}, {"note": "no name"}])),
        "Entry 2 needs how it is written, a note, heard-as spellings and sounds-alike."
    );
}

#[test]
fn a_suggestion_counts_up_and_is_accepted_or_dismissed_for_good() {
    let mut people = list(json!([{"written": "Ada"}]));
    assert!(people.suggest(" aida ", "ada") && people.suggest("Aida", "Ada"));
    let twice = Suggestion { heard: "Aida".into(), written: "Ada".into(), times: 2 };
    assert_eq!(people.suggestions, [twice]);
    assert!(people.accept_suggestion("AIDA"));
    assert_eq!(people.terms[0].heard_as, ["Aida"]);
    assert!(!people.suggest("aida", "Ada") && !people.suggest("ADA", "Ada"));

    assert!(people.suggest("bow", "Bo") && people.dismiss_suggestion("bow"));
    assert!(!people.suggest("BOW", "bo") && !people.dismiss_suggestion("bow"));
}

#[test]
fn removing_an_entry_drops_its_suggestions_and_keeps_those_for_new_names() {
    let mut people = list(json!([{"written": "Ada"}, {"written": "Bo"}]));
    people.suggest("aida", "Ada");
    people.suggest("sea", "Cee");
    people.set_terms(vec![people.terms[1].clone()]);
    let heard: Vec<&str> = people.suggestions.iter().map(|s| s.heard.as_str()).collect();
    assert_eq!(heard, ["sea"]);
}

#[test]
fn a_heard_as_spelling_and_a_word_that_sounds_like_an_entry_are_swapped() {
    let pipeline = Pipeline::new(&Value::Null, &two_sisters());
    assert_eq!(pipeline.process("makayla and tarik fed the kestrel").text, "Mikaela and Tariq fed the Kestril");
}

#[test]
fn saying_a_name_over_itself_picks_the_other_person_and_then_the_first_again() {
    assert_eq!(said_over("Mikaela.", "Mikaela", "").0, "Michaela ");
    assert_eq!(said_over("Mikaela", "Michaela ", "ask ").0, "Mikaela ");
}

#[test]
fn an_ordinary_word_said_over_itself_becomes_the_entry_and_is_suggested() {
    assert_eq!(said_over("Castril", "castril", "open "), ("Kestril".into(), vec![pair("Castril", "Kestril")]));
}

#[test]
fn a_new_name_said_over_a_wrong_one_is_suggested_and_a_change_of_wording_is_not() {
    assert_eq!(said_over("Joakim.", "Joakin", "ask ").1, [pair("Joakin", "Joakim")]);
    assert!(said_over("walked", "walk", "I ").1.is_empty());
    assert!(said_over("yesterday", "tomorrow", "until ").1.is_empty());
}

#[test]
fn the_hint_lists_every_entry_with_its_note() {
    let terms = People::from_saved(&two_sisters()).terms;
    let hint = hint_text(&terms).unwrap();
    assert_eq!(hint, "Names and terms that may come up: Mikaela (design lead), Michaela, Kestril, Tariq.");
    assert_eq!(hint_text(&[]), None);
    assert!(echoes_hint("terms that MAY come up", &hint));
    assert!(echoes_hint("so michaela, kestril, tariq.", &hint));
    assert!(!echoes_hint("I asked Michaela and Tariq, Kestril", &hint));
}
