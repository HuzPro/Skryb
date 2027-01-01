use std::collections::HashSet;
use std::io::{Read, Write};
use std::net::{Ipv4Addr, TcpListener};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

use serde_json::{Value, json};

use crate::models::{
    CoachPoint, CoachSettings, CoachState, DEFAULT_COACH_MODEL, DEFAULT_MAX_COST_USD, TokenUsage, TranscriptLine,
    effort_for_model, estimate_cost_usd,
};
use crate::prompt::{
    COACH_SYSTEM_PROMPT, ChatMessage, MAX_CONVERSATION_CHARS, build_delta_turn, build_initial_turn,
    build_summary_prompt, coach_response_schema, compact_conversation_if_needed, parse_coach_reply,
};
use crate::provider::{
    ANTHROPIC_MESSAGES_URL, AnthropicApiProvider, CoachProvider, HttpRequest, HttpResponse, HttpTransport,
    TransportError, WinHttpTransport,
};
use crate::tests::install_test_logger;

struct FnTransport<F>(F);

impl<F> HttpTransport for FnTransport<F>
where
    F: Fn(&HttpRequest) -> Result<HttpResponse, TransportError> + Send + Sync,
{
    fn post_json(&self, request: &HttpRequest) -> Result<HttpResponse, TransportError> {
        (self.0)(request)
    }
}

fn fn_transport(
    f: impl Fn(&HttpRequest) -> Result<HttpResponse, TransportError> + Send + Sync + 'static,
) -> Arc<dyn HttpTransport> {
    Arc::new(FnTransport(f))
}

fn json_response(status_code: u16, body: Value) -> Result<HttpResponse, TransportError> {
    Ok(HttpResponse { status_code, body: serde_json::to_vec(&body).unwrap() })
}

fn walk_schema<'a>(node: &'a Value, found: &mut Vec<&'a serde_json::Map<String, Value>>) {
    match node {
        Value::Object(map) => {
            found.push(map);
            for value in map.values() {
                walk_schema(value, found);
            }
        }
        Value::Array(items) => {
            for item in items {
                walk_schema(item, found);
            }
        }
        _ => {}
    }
}

#[test]
fn coach_response_schema_omits_keywords_anthropic_structured_outputs_reject() {
    let forbidden: HashSet<&str> =
        ["maxItems", "minItems", "minLength", "maxLength", "minimum", "maximum", "pattern", "format"]
            .into_iter()
            .collect();
    let schema = coach_response_schema();
    let mut nodes = Vec::new();
    walk_schema(&schema, &mut nodes);

    assert!(!nodes.is_empty());
    for node in nodes {
        for key in node.keys() {
            assert!(!forbidden.contains(key.as_str()), "forbidden keyword {key}");
        }
        if node.get("type").and_then(Value::as_str) == Some("object") {
            assert_eq!(node.get("additionalProperties"), Some(&Value::Bool(false)));
        }
    }
}

#[test]
fn anthropic_provider_sends_ga_structured_output_and_keeps_cache_breakpoints_at_two() {
    let captured: Arc<Mutex<Vec<HttpRequest>>> = Arc::new(Mutex::new(Vec::new()));
    let capture_clone = Arc::clone(&captured);
    let provider = AnthropicApiProvider::with_transport(
        "sk-ant-test-key",
        ANTHROPIC_MESSAGES_URL,
        fn_transport(move |req| {
            capture_clone.lock().unwrap().push(req.clone());
            json_response(
                200,
                json!({
                    "content": [{
                        "type": "text",
                        "text": r#"{"point_updates":[{"id":"p1","status":"covered","note":"Agreed budget","entry_id":4}],"suggestions":[{"kind":"ask","text":"Confirm the Q3 launch date.","point_id":"p2"}]}"#
                    }],
                    "usage": {
                        "input_tokens": 120,
                        "cache_creation_input_tokens": 800,
                        "cache_read_input_tokens": 2400,
                        "output_tokens": 65
                    }
                }),
            )
        }),
    );

    let mut messages = Vec::new();
    for turn in 0..20 {
        messages.push(ChatMessage::user(format!("Turn {turn} lines")));
        messages.push(ChatMessage::assistant(r#"{"point_updates":[],"suggestions":[]}"#));
    }
    messages.push(ChatMessage::user("Latest turn lines"));

    let schema = coach_response_schema();
    let reply = provider.check(COACH_SYSTEM_PROMPT, &messages, &schema, "claude-sonnet-5-5").unwrap();

    let calls = captured.lock().unwrap();
    assert_eq!(calls.len(), 1);
    let req = &calls[0];
    assert!(req.headers.iter().all(|(k, _)| k != "anthropic-beta"));
    assert!(req.headers.iter().any(|(k, v)| k == "anthropic-version" && v == "2023-06-01"));
    assert_eq!(req.body["max_tokens"], 2048);
    assert_eq!(
        req.body["output_config"],
        json!({
            "effort": "low",
            "format": {"type": "json_schema", "schema": schema}
        })
    );

    let serialized = serde_json::to_string(&req.body).unwrap();
    assert_eq!(serialized.matches("\"cache_control\"").count(), 2);
    assert_eq!(reply.point_updates[0].id, "p1");
    assert_eq!(reply.point_updates[0].entry_id, Some(4));
    assert_eq!(reply.suggestions[0].kind, "ask");
    assert_eq!(reply.usage.cache_read_tokens, 2400);
}

#[test]
fn anthropic_provider_maps_http_errors_to_clear_retry_and_auth_flags() {
    let cases = [
        (401u16, json!({"error": {"message": "invalid x-api-key"}}), true, false),
        (403, json!({"error": {"message": "forbidden"}}), true, false),
        (429, json!({"error": {"message": "rate limit"}}), false, true),
        (529, json!({"error": {"message": "overloaded"}}), false, true),
        (400, json!({"error": {"message": "Your credit balance is too low"}}), true, false),
        (400, json!({"error": {"message": "invalid model"}}), false, false),
    ];
    let schema = coach_response_schema();

    for (status_code, body, expect_auth, expect_retry) in cases {
        let provider = AnthropicApiProvider::with_transport(
            "sk-ant-test-key",
            ANTHROPIC_MESSAGES_URL,
            fn_transport(move |_| json_response(status_code, body.clone())),
        );
        let err = provider
            .check(COACH_SYSTEM_PROMPT, &[ChatMessage::user("check")], &schema, "claude-sonnet-5-5")
            .unwrap_err();
        assert_eq!(err.auth_failed, expect_auth, "status {status_code}");
        assert_eq!(err.retryable, expect_retry, "status {status_code}");
        assert_eq!(err.status_code, Some(status_code));
    }
}

#[test]
fn only_the_checks_during_a_meeting_promise_that_skryb_asks_a_busy_claude_again() {
    let schema = coach_response_schema();
    for (status_code, why) in [(429u16, "Claude is asking Skryb to slow down."), (529, "Claude is busy.")] {
        let provider = AnthropicApiProvider::with_transport(
            "sk-ant-test-key",
            ANTHROPIC_MESSAGES_URL,
            fn_transport(move |_| json_response(status_code, json!({"error": {"message": "overloaded"}}))),
        );
        let check_err = provider.check("", &[ChatMessage::user("check")], &schema, "claude-sonnet-5-5").unwrap_err();
        let summary_err = provider.summarize("", "summarise", "claude-sonnet-5-5").unwrap_err();

        assert_eq!(check_err.to_string(), format!("{why} Skryb will try again by itself."));
        assert_eq!(summary_err.to_string(), format!("{why} Try again in a moment."));
    }
}

#[test]
fn what_claude_says_about_a_request_it_refuses_goes_to_the_log_only() {
    let logs = install_test_logger();
    logs.lock().unwrap().clear();

    let provider = AnthropicApiProvider::with_transport(
        "sk-ant-test-key",
        ANTHROPIC_MESSAGES_URL,
        fn_transport(|_| {
            json_response(400, json!({"error": {"message": "max_tokens: 64000 > 32000, which is the maximum allowed"}}))
        }),
    );

    let err = provider.test_connection("claude-opus-5-5").unwrap_err();

    assert_eq!(err.to_string(), "Claude answered with error 400. Try again in a moment.");
    let recorded = logs.lock().unwrap().join("\n");
    assert!(recorded.contains("max_tokens: 64000 > 32000"), "logs were: {recorded}");
}

#[test]
fn anthropic_provider_treats_timeouts_and_network_errors_as_retryable() {
    let timeout_provider = AnthropicApiProvider::with_transport(
        "sk-ant-test-key",
        ANTHROPIC_MESSAGES_URL,
        fn_transport(|_| Err(TransportError::Timeout)),
    );
    let err = timeout_provider.test_connection("claude-opus-5-5").unwrap_err();
    assert!(err.retryable);
    assert!(!err.auth_failed);
    assert_eq!(err.to_string(), "Claude took too long to answer. Try again in a moment.");

    let net_provider = AnthropicApiProvider::with_transport(
        "sk-ant-test-key",
        ANTHROPIC_MESSAGES_URL,
        fn_transport(|_| Err(TransportError::Network("reset".to_owned()))),
    );
    let err2 = net_provider.test_connection("claude-opus-5-5").unwrap_err();
    assert!(err2.retryable);
    assert!(!err2.auth_failed);
    assert_eq!(err2.to_string(), "Couldn't reach Claude. Check your internet connection.");
}

#[test]
fn anthropic_provider_sends_model_effort_higher_summary_limit_and_handles_refusals() {
    let captured: Arc<Mutex<Vec<Value>>> = Arc::new(Mutex::new(Vec::new()));
    let cap_clone = Arc::clone(&captured);
    let provider = AnthropicApiProvider::with_transport(
        "sk-ant-test-key",
        ANTHROPIC_MESSAGES_URL,
        fn_transport(move |req| {
            cap_clone.lock().unwrap().push(req.body.clone());
            json_response(
                200,
                json!({
                    "stop_reason": "end_turn",
                    "content": [{"type": "text", "text": "## Overview\n\nSummary text."}],
                    "usage": {"input_tokens": 500, "output_tokens": 2500}
                }),
            )
        }),
    );

    let reply = provider.summarize("Summarize.", "Transcript.", "claude-fable-5-2").unwrap();

    assert_eq!(reply.markdown, "## Overview\n\nSummary text.");
    let sent = &captured.lock().unwrap()[0];
    assert_eq!(sent["max_tokens"], 8192);
    assert_eq!(sent["output_config"], json!({"effort": "medium"}));
    assert_eq!(effort_for_model("claude-sonnet-5-5"), "low");
    assert_eq!(effort_for_model("claude-opus-5-5"), "low");
    assert_eq!(effort_for_model("claude-fable-5-2"), "medium");

    let refusing = AnthropicApiProvider::with_transport(
        "sk-ant-test-key",
        ANTHROPIC_MESSAGES_URL,
        fn_transport(|_| {
            json_response(
                200,
                json!({"stop_reason": "refusal", "content": [{"type": "text", "text": "Cannot comply."}]}),
            )
        }),
    );
    let schema = coach_response_schema();
    let check_refusal =
        refusing.check(COACH_SYSTEM_PROMPT, &[ChatMessage::user("check")], &schema, "claude-opus-5-5").unwrap_err();
    assert!(!check_refusal.retryable);
    let summary_refusal = refusing.summarize("Summarize.", "Transcript.", "claude-opus-5-5").unwrap_err();
    assert!(!summary_refusal.retryable);

    let truncated = AnthropicApiProvider::with_transport(
        "sk-ant-test-key",
        ANTHROPIC_MESSAGES_URL,
        fn_transport(|_| {
            json_response(
                200,
                json!({"stop_reason": "max_tokens", "content": [{"type": "text", "text": r#"{"point_updates":["#}]}),
            )
        }),
    );
    let trunc_err =
        truncated.check(COACH_SYSTEM_PROMPT, &[ChatMessage::user("check")], &schema, "claude-fable-5-2").unwrap_err();
    assert!(trunc_err.retryable);
    assert!(trunc_err.to_string().to_lowercase().contains("cut off"));
}

#[test]
fn an_answer_that_stops_early_is_thrown_away_but_its_cost_is_reported() {
    let complete = r#"{"point_updates":[],"suggestions":[]}"#;
    let schema = coach_response_schema();

    for stop_reason in ["refusal", "max_tokens", "schema_enforcement_failed"] {
        let text = if stop_reason == "max_tokens" { &complete[..9] } else { complete };
        let body = json!({
            "stop_reason": stop_reason,
            "content": [{"type": "text", "text": text}],
            "usage": {"input_tokens": 900, "cache_read_input_tokens": 4_000, "output_tokens": 60}
        });
        let provider = AnthropicApiProvider::with_transport(
            "sk-ant-test-key",
            ANTHROPIC_MESSAGES_URL,
            fn_transport(move |_| json_response(200, body.clone())),
        );

        let err = provider
            .check(COACH_SYSTEM_PROMPT, &[ChatMessage::user("check")], &schema, "claude-sonnet-5-6")
            .unwrap_err();

        assert_eq!(
            err.usage,
            Some(TokenUsage { input_tokens: 900, cache_write_tokens: 0, cache_read_tokens: 4_000, output_tokens: 60 }),
            "stop_reason={stop_reason}"
        );
        assert_eq!(err.retryable, stop_reason != "refusal", "stop_reason={stop_reason}");
    }
}

#[test]
fn reply_parser_clamps_suggestions_handles_fences_unicode_and_ignores_bad_rows() {
    let raw = "```json\n\
    {\n\
      \"point_updates\": [\n\
        {\"id\": \"p1\", \"status\": \"covered\", \"note\": \"  Confirmed   timeline  \", \"entry_id\": 0},\n\
        {\"id\": \"p2\", \"status\": \"bogus\", \"note\": \"ignore\", \"entry_id\": 3},\n\
        {\"id\": \"\", \"status\": \"open\", \"note\": \"blank id\", \"entry_id\": -1},\n\
        {\"id\": \"p3\", \"status\": \"partial\", \"note\": \"Haan kal bhej denge \u{2014} \u{0645}\u{062e}\u{062a}\u{0635}\u{0631}\", \"entry_id\": -1}\n\
      ],\n\
      \"suggestions\": [\n\
        {\"kind\": \"ask\", \"text\": \"   Ask about   delivery   date. \", \"point_id\": \"p2\"},\n\
        {\"kind\": \"unknown_kind\", \"text\": \"Keep scope to phase one.\", \"point_id\": \"\"},\n\
        {\"kind\": \"watch\", \"text\": \"   \", \"point_id\": \"\"},\n\
        {\"kind\": \"watch\", \"text\": \"They promised Friday without checking capacity.\", \"point_id\": \"p3\"},\n\
        {\"kind\": \"steer\", \"text\": \"Fourth suggestion must be dropped.\", \"point_id\": \"\"}\n\
      ]\n\
    }\n\
    ```";

    let (updates, suggestions) = parse_coach_reply(raw).unwrap();

    assert_eq!(updates.len(), 2);
    assert_eq!(updates[0].id, "p1");
    assert_eq!(updates[0].entry_id, Some(0));
    assert_eq!(updates[0].note, "Confirmed timeline");
    assert_eq!(updates[1].id, "p3");
    assert_eq!(updates[1].entry_id, None);
    assert!(updates[1].note.contains("\u{0645}\u{062e}\u{062a}\u{0635}\u{0631}"));

    assert_eq!(suggestions.len(), 3);
    assert_eq!(suggestions.iter().map(|s| s.kind.as_str()).collect::<Vec<_>>(), ["ask", "steer", "watch"]);
    assert_eq!(suggestions[0].text, "Ask about delivery date.");
    assert_eq!(suggestions[1].point_id, None);
}

#[test]
fn marathon_conversation_compacts_below_context_ceiling_on_thousands_of_lines() {
    let points = vec![CoachPoint::open("p1", "Confirm schedule"), CoachPoint::open("p2", "Agree pricing")];
    let filler = "word ".repeat(25);
    let lines: Vec<TranscriptLine> = (0..2_000)
        .map(|index| TranscriptLine {
            id: index as i64,
            speaker: if index % 2 == 0 { "Me".to_owned() } else { "Marta".to_owned() },
            start: index as f64 * 4.0,
            text: format!(
                "Utterance {index}: reviewing LedgerLine schedule, Haan theek hai, \u{0648}\u{062e}\u{0644}\u{0646}\u{0627} \u{0646}\u{0631}\u{0627}\u{062c}\u{0639} \u{0627}\u{0644}\u{062e}\u{0637}\u{0629} {filler}"
            ),
        })
        .collect();
    let huge_messages = vec![
        ChatMessage::user(build_initial_turn("Kickoff", &points, &lines[..1000], &[], false)),
        ChatMessage::assistant(r#"{"point_updates":[],"suggestions":[]}"#),
        ChatMessage::user(build_delta_turn(&lines[1000..], "", &[], false)),
    ];

    let compacted = compact_conversation_if_needed(
        huge_messages,
        "Kickoff",
        &points,
        &lines,
        &["Old nudge".to_owned()],
        MAX_CONVERSATION_CHARS,
    );

    assert_eq!(compacted.len(), 1);
    assert!(compacted[0].content.chars().count() < MAX_CONVERSATION_CHARS);
    assert!(compacted[0].content.contains("Utterance 1999"));
    assert!(compacted[0].content.contains("Confirm schedule"));
}

#[test]
fn summary_prompt_combines_brief_notes_and_transcript() {
    let mut state = CoachState::idle("2026-12-19 13-00 Sync");
    state.context = "Finalize scope with Northwind.".to_owned();
    let mut point = CoachPoint::open("p1", "Confirm timeline");
    point.status = "covered".to_owned();
    point.note = "Agreed May 1".to_owned();
    state.points.push(point);

    let lines = vec![
        TranscriptLine {
            id: 0,
            speaker: "Me".to_owned(),
            start: 2.0,
            text: "Let's lock down the May 1 handoff.".to_owned(),
        },
        TranscriptLine { id: 1, speaker: "Marta".to_owned(), start: 9.5, text: "May 1 works for our team.".to_owned() },
    ];

    let prompt = build_summary_prompt(
        "2026-12-19 13-00 Sync",
        "2026-12-19T13:00:00",
        &lines,
        "[00:00:10] Marta confirmed May 1",
        Some(&state),
    );

    assert!(prompt.contains("Finalize scope with Northwind."));
    assert!(prompt.contains("Marta confirmed May 1"));
    assert!(prompt.contains("[id=1 00:09 Marta] May 1 works for our team."));
}

#[test]
fn cost_estimation_covers_sonnet_opus_fable_haiku_and_legacy_model_migration() {
    let approx = |a: f64, b: f64| (a - b).abs() < 1e-9;

    let sonnet_cached = estimate_cost_usd("claude-sonnet-5-5", 0, 0, 1_000_000, 0);
    assert!(approx(sonnet_cached, 0.10));

    let opus_cost = estimate_cost_usd("claude-opus-5-5", 100_000, 100_000, 1_000_000, 10_000);
    assert!(approx(opus_cost, 0.40 + 0.50 + 0.20 + 0.20));

    let fable_cost = estimate_cost_usd("claude-fable-5-2", 100_000, 100_000, 1_000_000, 10_000);
    assert!(approx(fable_cost, 0.80 + 1.00 + 0.20 + 0.40));

    let haiku_small = estimate_cost_usd("claude-haiku-5-5", 100_000, 0, 0, 10_000);
    assert!(approx(haiku_small, 0.01 + 0.005));

    let haiku_large = estimate_cost_usd("claude-haiku-5-5", 100_001, 0, 0, 10_000);
    assert!(approx(haiku_large, (100_001.0 * 0.10 * 5.0 + 10_000.0 * 0.50 * 5.0) / 1_000_000.0));

    let saved_as = |model: Value| CoachSettings::from_getter(|key| (key == "coach.model").then(|| model.clone()));
    let migrated = saved_as(json!("claude-haiku-5-5"));
    assert_eq!(migrated.model, DEFAULT_COACH_MODEL);
    assert_eq!(DEFAULT_COACH_MODEL, "claude-opus-5-5");
    assert_eq!(migrated.max_cost_usd, DEFAULT_MAX_COST_USD);
    assert_eq!(DEFAULT_MAX_COST_USD, 2.5);

    let replaced = saved_as(json!("claude-sonnet-5-5"));
    assert_eq!(replaced.model, "claude-sonnet-5-6");

    let bad_type = saved_as(json!(["claude-sonnet-5-5"]));
    assert_eq!(bad_type.model, DEFAULT_COACH_MODEL);
}

#[cfg(windows)]
#[test]
fn winhttp_transport_posts_json_headers_and_body_over_loopback() {
    let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
    let addr = listener.local_addr().unwrap();
    let received: Arc<Mutex<String>> = Arc::new(Mutex::new(String::new()));
    let received_clone = Arc::clone(&received);

    let server = thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        stream.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        let mut buf = Vec::new();
        let mut chunk = [0u8; 4096];
        let mut header_end = None;
        let mut content_len = 0usize;
        loop {
            let n = stream.read(&mut chunk).unwrap();
            if n == 0 {
                break;
            }
            buf.extend_from_slice(&chunk[..n]);
            if header_end.is_none()
                && let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n")
            {
                header_end = Some(pos + 4);
                let head = String::from_utf8_lossy(&buf[..pos]);
                for line in head.lines() {
                    if let Some((k, v)) = line.split_once(':')
                        && k.eq_ignore_ascii_case("content-length")
                    {
                        content_len = v.trim().parse().unwrap_or(0);
                    }
                }
            }
            if let Some(end) = header_end
                && buf.len() >= end + content_len
            {
                break;
            }
        }
        *received_clone.lock().unwrap() = String::from_utf8_lossy(&buf).into_owned();
        let reply = r#"{"content":[{"type":"text","text":"OK"}],"usage":{"input_tokens":5,"output_tokens":2}}"#;
        let resp = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{reply}",
            reply.len()
        );
        stream.write_all(resp.as_bytes()).unwrap();
    });

    let provider = AnthropicApiProvider::with_transport(
        "sk-ant-loopback-key",
        format!("http://127.0.0.1:{}/v1/messages", addr.port()),
        Arc::new(WinHttpTransport::new()),
    );
    let msg = provider.test_connection("claude-opus-5-5").unwrap();
    server.join().unwrap();

    assert_eq!(msg, "It works. Skryb can reach Claude.");
    let raw = received.lock().unwrap().clone();
    assert!(raw.starts_with("POST /v1/messages HTTP/1.1\r\n"), "{raw}");
    assert!(raw.to_ascii_lowercase().contains("x-api-key: sk-ant-loopback-key\r\n"), "{raw}");
    assert!(raw.to_ascii_lowercase().contains("anthropic-version: 2023-06-01\r\n"), "{raw}");
    assert!(!raw.to_ascii_lowercase().contains("anthropic-beta:"), "{raw}");
    assert!(raw.contains("\"Reply with OK.\""), "{raw}");
}

#[cfg(windows)]
#[test]
fn winhttp_transport_maps_receive_timeout_to_timeout_error() {
    let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
    let addr = listener.local_addr().unwrap();
    let (done_tx, done_rx) = std::sync::mpsc::channel::<()>();

    let server = thread::spawn(move || {
        let (_stream, _) = listener.accept().unwrap();
        let _ = done_rx.recv_timeout(Duration::from_secs(5));
    });

    let transport = WinHttpTransport::new();
    let req = HttpRequest {
        url: format!("http://127.0.0.1:{}/v1/messages", addr.port()),
        headers: vec![("content-type".to_owned(), "application/json".to_owned())],
        body: json!({"ping": true}),
        timeout_ms: 150,
    };
    let err = transport.post_json(&req).unwrap_err();
    let _ = done_tx.send(());
    server.join().unwrap();

    assert_eq!(err, TransportError::Timeout);
}

#[test]
fn brief_state_reply_and_summary_prompt_enforce_all_length_and_count_limits() {
    use crate::models::{CoachBrief, MAX_CONTEXT_CHARS, MAX_DISMISSED, MAX_POINT_CHARS, MAX_POINTS};

    let long_context = "a".repeat(MAX_CONTEXT_CHARS + 500);
    let long_point = "b".repeat(MAX_POINT_CHARS + 50);
    let mut raw_points: Vec<Value> =
        vec![json!({"id": "p1", "text": long_point}), json!({"id": "p1", "text": "Duplicate id"})];
    for idx in 2..60 {
        raw_points.push(json!(format!("Point {idx}")));
    }
    let brief = CoachBrief::from_json(&json!({"context": long_context, "points": raw_points}));
    assert_eq!(brief.context.chars().count(), MAX_CONTEXT_CHARS);
    assert_eq!(brief.points.len(), MAX_POINTS);
    assert_eq!(brief.points[0].text.chars().count(), MAX_POINT_CHARS);
    assert_eq!(brief.points[0].id, "p1");
    assert_eq!(brief.points[1].id, "p1_2");

    let many_dismissed: Vec<Value> = (0..80).map(|i| json!(format!("item {i}"))).collect();
    let state = CoachState::from_json(&json!({"dismissed": many_dismissed}), "m1").unwrap();
    assert_eq!(state.dismissed.len(), MAX_DISMISSED);
    assert_eq!(state.dismissed.first().unwrap(), "item 30");
    assert_eq!(state.dismissed.last().unwrap(), "item 79");

    let long_note = "n".repeat(250);
    let long_sugg = "s".repeat(250);
    let (updates, suggestions) = parse_coach_reply(
        &json!({
            "point_updates": [{"id": "p1", "status": "partial", "note": long_note, "entry_id": 1}],
            "suggestions": [{"kind": "ask", "text": long_sugg, "point_id": "p1"}]
        })
        .to_string(),
    )
    .unwrap();
    assert_eq!(updates[0].note.chars().count(), 160);
    assert_eq!(suggestions[0].text.chars().count(), 180);

    let huge_notes = "x".repeat(25_000);
    let huge_line = TranscriptLine { id: 0, speaker: "Me".to_owned(), start: 1.0, text: "y".repeat(260_000) };
    let summary_prompt = build_summary_prompt("Title", "2026-12-19T10:00:00", &[huge_line], &huge_notes, None);
    assert!(summary_prompt.contains("... (earlier/later portion truncated for length)"));
    assert!(summary_prompt.chars().count() < 265_000);
}
