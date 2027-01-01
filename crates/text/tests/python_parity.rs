//! Differential test against Python Skryb 0.42.1's TextPipeline across targeted + 1,000 seeded combined cases.

use std::path::Path;

use serde_json::{Value, json};
use skryb_text::{CaretContext, Pipeline, ProcessOptions};

#[test]
fn matches_python_text_pipeline_across_all_options_and_rules() {
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/python_text_parity.json");
    let raw = std::fs::read_to_string(&fixture).expect("read python_text_parity.json");
    let doc: Value = serde_json::from_str(&raw).expect("parse python_text_parity.json");

    let mut mismatches = Vec::new();
    for item in doc["batch"].as_array().expect("batch array") {
        let case = &item["case"];
        let expected = &item["expected"];
        let name = case["name"].as_str().unwrap_or("unnamed");

        let dict = if let Some(d) = case.get("dictionary") {
            d.clone()
        } else {
            let options = case.get("options").cloned().unwrap_or_else(|| json!({}));
            let rules = case.get("rules").cloned().unwrap_or_else(|| json!([]));
            json!({"version": 2, "options": options, "rules": rules})
        };
        let people = json!({"version": 1, "people": case.get("terms").cloned().unwrap_or_else(|| json!([]))});
        let pipeline = Pipeline::new(&dict, &people);

        let caret = case.get("caret").map_or_else(CaretContext::default, |c| CaretContext {
            before: c["before"].as_str().unwrap_or("").to_owned(),
            selected: c["selected"].as_str().unwrap_or("").to_owned(),
            after: c["after"].as_str().unwrap_or("").to_owned(),
        });
        let target_app = case.get("target_app").and_then(Value::as_str).unwrap_or("");
        let language = case.get("language").and_then(Value::as_str);
        let alts_owned: Vec<String> = case
            .get("alternatives")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .filter_map(Value::as_str)
            .map(str::to_owned)
            .collect();
        let alt_refs: Vec<&str> = alts_owned.iter().map(String::as_str).collect();

        let got = pipeline.process_full(
            case["raw"].as_str().unwrap(),
            &caret,
            target_app,
            &ProcessOptions { language, alternatives: &alt_refs, ..ProcessOptions::default() },
        );

        let exp_text = expected["text"].as_str().unwrap();
        let exp_fired: Vec<String> = expected["rules_fired"]
            .as_array()
            .expect("rules_fired array")
            .iter()
            .map(|v| v.as_str().unwrap().to_owned())
            .collect();
        let exp_suggestions: Vec<(String, String)> = expected["suggestions"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|pair| {
                let arr = pair.as_array()?;
                Some((arr.first()?.as_str()?.to_owned(), arr.get(1)?.as_str()?.to_owned()))
            })
            .collect();

        if got.text != exp_text || got.rules_fired != exp_fired || got.suggestions != exp_suggestions {
            mismatches.push(format!(
                "[{name}] raw={:?} opts={} lang={language:?}\n  py text={exp_text:?} fired={exp_fired:?} sugg={exp_suggestions:?}\n  rs text={:?} fired={:?} sugg={:?}",
                case["raw"].as_str().unwrap(),
                case.get("options").cloned().unwrap_or_else(|| json!({})),
                got.text,
                got.rules_fired,
                got.suggestions,
            ));
        }
    }

    for item in doc["streaming"].as_array().expect("streaming array") {
        let case = &item["case"];
        let expected = &item["expected"];
        let name = case["name"].as_str().unwrap_or("unnamed");
        let dict = json!({
            "version": 2,
            "options": case.get("options").cloned().unwrap_or_else(|| json!({})),
            "rules": case.get("rules").cloned().unwrap_or_else(|| json!([])),
        });
        let people = json!({"version": 1, "people": case.get("terms").cloned().unwrap_or_else(|| json!([]))});
        let language = case.get("language").and_then(Value::as_str);
        let mut sp = Pipeline::new(&dict, &people).streaming();
        let mut chunks = Vec::new();
        let mut fired_per_chunk = Vec::new();
        for c in case["chunks"].as_array().unwrap() {
            let processed = sp.process_with_language(c.as_str().unwrap(), language);
            chunks.push(processed.text);
            fired_per_chunk.push(processed.rules_fired);
        }
        let exp_chunks: Vec<String> =
            expected["chunks"].as_array().unwrap().iter().map(|c| c.as_str().unwrap().to_owned()).collect();
        let exp_fired: Vec<Vec<String>> = expected["rules_fired"]
            .as_array()
            .expect("streaming rules_fired array")
            .iter()
            .map(|row| row.as_array().unwrap().iter().map(|v| v.as_str().unwrap().to_owned()).collect())
            .collect();
        if chunks != exp_chunks || fired_per_chunk != exp_fired {
            mismatches.push(format!(
                "[{name}] lang={language:?}\n  py chunks={exp_chunks:?} fired={exp_fired:?}\n  rs chunks={chunks:?} fired={fired_per_chunk:?}"
            ));
        }
    }

    assert!(
        mismatches.is_empty(),
        "{} text parity mismatches out of {} batch + {} streaming:\n{}",
        mismatches.len(),
        doc["batch"].as_array().unwrap().len(),
        doc["streaming"].as_array().unwrap().len(),
        mismatches.iter().take(25).cloned().collect::<Vec<_>>().join("\n")
    );
}

#[test]
fn the_ascii_flag_of_a_rule_works() {
    // (?a) ASCII regex flag matches ASCII words and excludes accented letters from \w.
    let dict = json!({
        "version": 2,
        "options": {},
        "rules": [{"type": "regex", "pattern": r"(?a)\btest_(\w+)\b", "replacement": r"TEST-\1"}]
    });
    let pipeline = Pipeline::new(&dict, &json!({}));
    assert_eq!(pipeline.process("Run test_abc123 today.").text, "Run TEST-abc123 today. ");
}
