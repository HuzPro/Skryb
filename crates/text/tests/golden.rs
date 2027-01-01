//! Invented dictations with the text the Python version typed for each. A line with a dictionary
//! sets what the lines after it run with.

use serde_json::Value;
use skryb_text::{CaretContext, People, Pipeline, hint_text};

#[test]
fn every_dictation_is_typed_as_the_python_version_typed_it() {
    let mut pipeline = Pipeline::new(&Value::Null, &Value::Null);
    let mut checked = 0;
    for (number, line) in include_str!("golden.jsonl").lines().enumerate() {
        let case: Value = serde_json::from_str(line).expect("a line of JSON");
        let number = number + 1;
        if let Some(dictionary) = case.get("dictionary") {
            pipeline = Pipeline::new(dictionary, &case["people"]);
            let hint = hint_text(&People::from_saved(&case["people"]).terms);
            assert_eq!(hint.as_deref(), case["hint"].as_str(), "line {number}");
            continue;
        }
        let part = |key: &str| case[key].as_str().unwrap_or_default().to_owned();
        let context = CaretContext { before: part("before"), selected: part("selected"), after: part("after") };
        let processed = pipeline.process_at(&part("raw"), &context, &part("app"));
        assert_eq!(processed.text, part("text"), "line {number}: {line}");
        let list = |key: &str| case.get(key).cloned().unwrap_or_else(|| Value::Array(vec![]));
        let fired = Value::from(processed.rules_fired);
        assert_eq!(fired, list("fired"), "line {number}: {line}");
        let suggested = serde_json::to_value(processed.suggestions).expect("pairs of text");
        assert_eq!(suggested, list("suggested"), "line {number}: {line}");
        checked += 1;
    }
    assert!(checked > 200, "only {checked} dictations");
}

#[test]
fn a_pipeline_can_be_shared_between_threads() {
    fn shared<T: Send + Sync>() {}
    shared::<Pipeline>();
}
