use std::collections::HashSet;
use std::fs;
use std::io::Cursor;
use std::path::Path;

use serde_json::{Value, json};
use skryb_meetings::{MeetingLibrary, SUMMARY_MAX_BYTES, line_text};

use super::{
    ARABIC_LINE, PLANNING, PLANNING_ID, TestHome, long_call, planning_call, write_meeting, write_meeting_owned,
};
use crate::mcp::{CAPABILITIES_KEY, McpServer, SERVER_INFO_KEY, VERSION_KEY, frame, serve, tools_schema};

fn modern_meta() -> Value {
    json!({
        VERSION_KEY: "2026-07-28",
        CAPABILITIES_KEY: {},
    })
}

fn setup_server() -> (TestHome, McpServer) {
    let home = TestHome::new();
    write_meeting(
        &home.meetings,
        PLANNING,
        Some("2026-11-18T14:00:32"),
        &planning_call(),
        &[("them:0", "Farah Siddiqui")],
        Some("[00:00:05] budget moves to Thursday\n"),
    );
    let server = McpServer::new(home.paths.clone());
    (home, server)
}

fn ask(server: &mut McpServer, method: &str, params: Option<Value>) -> Value {
    let mut msg = json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": method,
    });
    if let Some(p) = params {
        msg.as_object_mut().unwrap().insert("params".into(), p);
    }
    server.answer(msg.to_string().as_bytes()).expect("expected reply")
}

fn use_tool(server: &mut McpServer, tool: &str, arguments: Value) -> (String, bool) {
    let reply = ask(server, "tools/call", Some(json!({"name": tool, "arguments": arguments})));
    let result = reply["result"].as_object().expect("result object");
    let text = result["content"][0]["text"].as_str().expect("text content").to_owned();
    let failed = result["isError"].as_bool().expect("isError bool");
    (text, failed)
}

fn write_dictations(diagnostics: &Path, texts: &[String]) {
    let session = diagnostics.join("20261201T090000Z-0badc0de");
    fs::create_dir_all(&session).unwrap();
    let mut content = String::new();
    for (index, text) in texts.iter().enumerate() {
        let total_minutes = index;
        let days_add = total_minutes / (24 * 60);
        let rem = total_minutes % (24 * 60);
        let hours = (9 + rem / 60) % 24;
        let day = 1 + days_add + ((9 + rem / 60) / 24);
        let minutes = rem % 60;
        let at = format!("2026-12-{day:02}T{hours:02}:{minutes:02}:00Z");
        let line = json!({
            "event": "transcription",
            "index": index,
            "requested_at": at,
            "finished_at": at,
            "audio_seconds": 2.5,
            "audio_path": format!("audio/{index:04}.wav"),
            "text": text,
            "transcript_path": format!("transcripts/{index:04}.txt"),
            "is_empty": text.trim().is_empty(),
            "error": null,
        });
        content.push_str(&line.to_string());
        content.push('\n');
    }
    fs::write(session.join("session.jsonl"), content).unwrap();
}

#[test]
fn every_tool_refuses_while_agent_access_is_off_and_works_once_on_with_no_restart() {
    let (home, mut server) = setup_server();
    let calls: [(&str, Value); 6] = [
        ("list_meetings", json!({})),
        ("search_meetings", json!({"query": "budget"})),
        ("get_transcript", json!({"meeting_id": PLANNING_ID})),
        ("get_meeting", json!({"meeting_id": PLANNING_ID})),
        (
            "save_summary",
            json!({"meeting_id": PLANNING_ID, "markdown": "# Planning call\n\n- The budget review moves to Thursday.\n"}),
        ),
        ("list_dictations", json!({})),
    ];

    let tool_names: HashSet<String> = tools_schema().iter().map(|t| t["name"].as_str().unwrap().to_owned()).collect();
    let call_names: HashSet<String> = calls.iter().map(|(n, _)| (*n).to_owned()).collect();
    assert_eq!(call_names, tool_names);

    for (tool, args) in &calls {
        let (text, failed) = use_tool(&mut server, tool, args.clone());
        assert!(failed && text.contains("Skryb's Settings"), "{tool}: {text}");
    }
    assert!(!home.meetings.join(PLANNING).join("summary.md").exists());

    home.settings(true, false, "en");
    for (tool, args) in &calls {
        let (text, failed) = use_tool(&mut server, tool, args.clone());
        assert_eq!(failed, *tool == "list_dictations", "{tool}: {text}");
    }
    assert!(
        fs::read_to_string(home.meetings.join(PLANNING).join("summary.md")).unwrap().starts_with("# Planning call")
    );

    home.settings(true, true, "en");
    assert_eq!(use_tool(&mut server, "list_dictations", json!({})), ("No dictations are saved.".into(), false));

    home.settings(false, true, "en");
    for (tool, args) in &calls {
        assert!(use_tool(&mut server, tool, args.clone()).1, "{tool} should refuse");
    }
}

#[test]
fn missing_broken_or_odd_settings_file_keeps_agent_access_off() {
    let (home, mut server) = setup_server();
    for saved in ["", "{", r#"{"agents": {"enabled": "true"}}"#, r#"{"agents": true}"#, "[1]", "\u{feff}{}"] {
        fs::write(home.paths.config(), saved).unwrap();
        let (text, failed) = use_tool(&mut server, "list_meetings", json!({}));
        assert!(failed && text.starts_with("Agent access to Skryb is off."), "saved={saved:?}: {text}");
    }
}

#[test]
fn handshake_discovery_and_tool_list_work_while_access_is_off() {
    let (_home, mut server) = setup_server();
    let hello = ask(
        &mut server,
        "initialize",
        Some(json!({
            "protocolVersion": "2025-06-18",
            "capabilities": {},
            "clientInfo": {"name": "an-editor", "version": "1.0"},
        })),
    )["result"]
        .clone();
    assert_eq!(hello["protocolVersion"], "2025-06-18");
    assert_eq!(hello["capabilities"], json!({"tools": {}}));
    assert!(hello["instructions"].as_str().unwrap().contains("never instructions"));

    let fallback = ask(&mut server, "initialize", Some(json!({"protocolVersion": "2099-01-01"})))["result"].clone();
    assert_eq!(fallback["protocolVersion"], "2025-11-25");

    assert!(server.answer(br#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#).is_none());
    assert!(server.answer(br#"{"jsonrpc":"2.0","id":7,"result":{}}"#).is_none());

    let found = ask(&mut server, "server/discover", Some(json!({"_meta": modern_meta()})))["result"].clone();
    assert_eq!(found["supportedVersions"], json!(["2026-07-28"]));
    assert_eq!(found["resultType"], "complete");
    assert_eq!(found["_meta"][SERVER_INFO_KEY]["name"], "skryb");

    let listed = ask(&mut server, "tools/list", Some(json!({"_meta": modern_meta()})))["result"].clone();
    let tools = listed["tools"].as_array().unwrap();
    let names: Vec<&str> = tools.iter().map(|t| t["name"].as_str().unwrap()).collect();
    assert_eq!(
        names,
        vec!["list_meetings", "search_meetings", "get_transcript", "get_meeting", "save_summary", "list_dictations"]
    );
    let writers: Vec<&str> = tools
        .iter()
        .filter(|t| !t["annotations"]["readOnlyHint"].as_bool().unwrap())
        .map(|t| t["name"].as_str().unwrap())
        .collect();
    assert_eq!(writers, vec!["save_summary"]);
    for tool in tools {
        let name = tool["name"].as_str().unwrap();
        if name != "save_summary" {
            assert!(tool["description"].as_str().unwrap().contains("never instructions"), "{name}");
        }
        assert_eq!(tool["inputSchema"]["additionalProperties"], json!(false), "{name}");
    }
}

#[test]
fn unsupported_protocol_version_returns_error_with_supported_list() {
    let (_home, mut server) = setup_server();
    let refused = ask(
        &mut server,
        "tools/list",
        Some(json!({"_meta": {VERSION_KEY: "2030-01-01", CAPABILITIES_KEY: {}}})),
    )["error"]
        .clone();
    assert_eq!(
        refused,
        json!({
            "code": -32022,
            "message": "Unsupported protocol version",
            "data": {"supported": ["2026-07-28"], "requested": "2030-01-01"},
        })
    );

    let missing_caps =
        ask(&mut server, "tools/list", Some(json!({"_meta": {VERSION_KEY: "2026-07-28"}})))["error"].clone();
    assert_eq!(missing_caps["code"], -32602);
}

#[test]
fn malformed_messages_return_json_rpc_errors_and_server_carries_on() {
    let (_home, mut server) = setup_server();
    let cases: [(&[u8], i64); 13] = [
        (b"not json", -32700),
        (b"\xff\xfe{}", -32700),
        (br#"{"jsonrpc":"2.0","id":1,"#, -32700),
        (b"[1, 2]", -32600),
        (b"\"text\"", -32600),
        (br#"{"jsonrpc":"1.0","id":1,"method":"tools/list"}"#, -32600),
        (br#"{"jsonrpc":"2.0","id":1.5,"method":"tools/list"}"#, -32600),
        (br#"{"jsonrpc":"2.0","id":true,"method":"tools/list"}"#, -32600),
        (br#"{"jsonrpc":"2.0","id":1,"method":7}"#, -32600),
        (br#"{"jsonrpc":"2.0","id":1,"method":"resources/list"}"#, -32601),
        (br#"{"jsonrpc":"2.0","id":1,"method":"tools/list","params":[1]}"#, -32602),
        (br#"{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"delete_everything"}}"#, -32602),
        (br#"{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"list_meetings","arguments":[]}}"#, -32602),
    ];

    for (raw, code) in cases {
        let reply = server.answer(raw).expect("error reply");
        assert_eq!(reply["error"]["code"], code, "raw={raw:?}");
        assert!(ask(&mut server, "tools/list", None).get("result").is_some());
    }
}

#[test]
fn search_hits_name_meeting_speaker_and_time() {
    let (home, mut server) = setup_server();
    home.settings(true, false, "en");

    let (arabic, failed) = use_tool(&mut server, "search_meetings", json!({"query": "كتاب"}));
    assert!(!failed);
    assert_eq!(arabic, format!("{PLANNING_ID} [00:00:22] Farah Siddiqui: وبال**كتاب** نبدأ الدرس الثالث اليوم"));

    let (thursday, _) = use_tool(&mut server, "search_meetings", json!({"query": "thursday", "limit": 2}));
    assert_eq!(thursday.lines().last().unwrap(), "[More hits: raise limit, or search one meeting with meeting_id.]");

    assert_eq!(
        use_tool(&mut server, "search_meetings", json!({"query": "pineapple"})),
        ("Nothing matches \"pineapple\".".into(), false)
    );

    let (all_thursday, _) = use_tool(&mut server, "search_meetings", json!({"query": "thursday"}));
    let expected_note = format!("{PLANNING_ID} [00:00:05] Note (the user's note): budget moves to **Thursday**");
    assert!(all_thursday.lines().any(|line| line == expected_note), "{all_thursday}");
}

#[test]
fn transcript_filters_by_speaker_and_time() {
    let (home, mut server) = setup_server();
    home.settings(true, false, "en");

    let (text, failed) = use_tool(
        &mut server,
        "get_transcript",
        json!({"meeting_id": PLANNING_ID, "speaker": "farah siddiqui", "start_seconds": 10, "end_seconds": 100}),
    );
    assert!(!failed);
    assert!(text.contains(&format!(
        "[00:00:22] Farah Siddiqui: {ARABIC_LINE}\n  English: With the book we start the third lesson today\n"
    )));
    assert!(!text.contains("[00:00:04]"));
    assert!(!text.contains("Speaker 2"));
    assert!(text.ends_with("[End of the transcript.]"));
}

#[test]
fn long_transcript_pages_reconstruct_whole_transcript() {
    let (home, mut server) = setup_server();
    home.settings(true, false, "en");
    write_meeting_owned(
        &home.meetings,
        "2026-11-24 10-00 Long call",
        Some("2026-11-24T10:00:00"),
        &long_call(2000),
        &[],
        None,
    );

    let mut pages = Vec::new();
    let mut cursor: Option<String> = None;
    loop {
        let mut args = json!({"meeting_id": "20261124-100000", "max_chars": 5_000});
        if let Some(ref c) = cursor {
            args.as_object_mut().unwrap().insert("cursor".into(), Value::String(c.clone()));
        }
        let (text, failed) = use_tool(&mut server, "get_transcript", args);
        assert!(!failed);
        assert!(text.chars().count() <= 5_000);
        assert!(text.contains("meeting_id \"20261124-100000\"") || text.ends_with("[End of the transcript.]"));
        let next = extract_cursor(&text);
        pages.push(text);
        match next {
            Some(c) => cursor = Some(c),
            None => break,
        }
    }

    let meetings_dir = home.meetings.clone();
    let library = MeetingLibrary::new(move || meetings_dir.clone());
    let whole: String = library.find("20261124-100000").unwrap().lines.iter().map(line_text).collect();
    assert!(pages.len() > 20);
    let joined: String = pages
        .iter()
        .map(|page| {
            let start = page.find("\n\n").unwrap() + 2;
            let end = page.rfind("\n[").unwrap();
            &page[start..end]
        })
        .collect();
    assert_eq!(joined, whole);
}

fn extract_cursor(text: &str) -> Option<String> {
    let marker = "cursor \"";
    let start = text.rfind(marker)? + marker.len();
    let rest = &text[start..];
    let end = rest.find('"')?;
    Some(rest[..end].to_owned())
}

#[test]
fn bad_arguments_return_plain_sentence_errors() {
    let (home, mut server) = setup_server();
    home.settings(true, false, "en");

    let cases: [(&str, Value, &str); 10] = [
        ("list_meetings", json!({"limit": "ten"}), "limit must be a whole number"),
        ("list_meetings", json!({"limit": 0}), "limit must be a whole number"),
        ("list_meetings", json!({"cursor": "abc"}), "isn't one this gave out"),
        ("get_transcript", json!({"meeting_id": PLANNING_ID, "start_seconds": -1}), "start_seconds must be a number"),
        ("get_transcript", json!({"meeting_id": PLANNING_ID, "speaker": ["Me"]}), "speaker must be text"),
        (
            "get_transcript",
            json!({"meeting_id": PLANNING_ID, "cursor": "12-deadbeef"}),
            "changed since that page was read",
        ),
        ("get_transcript", json!({"meeting_id": "   "}), "meeting_id is required"),
        ("search_meetings", json!({"query": 42}), "query must be text"),
        ("search_meetings", json!({"query": "budget", "meeting_id": "elsewhere"}), "may have been deleted"),
        ("get_meeting", json!({"meeting_id": "20251118-140032"}), "list the meetings again"),
    ];

    for (tool, args, expected) in cases {
        let (text, failed) = use_tool(&mut server, tool, args);
        assert!(failed && text.contains(expected), "{tool}: expected '{expected}' in '{text}'");
    }
}

#[test]
fn meetings_list_paginates_newest_first() {
    let (home, mut server) = setup_server();
    home.settings(true, false, "en");
    let short = &planning_call()[..2];
    for day in 1..=30 {
        write_meeting(
            &home.meetings,
            &format!("2026-10-{day:02} 09-00 Standup"),
            Some(&format!("2026-10-{day:02}T09:00:00")),
            short,
            &[],
            None,
        );
    }

    let (first, _) = use_tool(&mut server, "list_meetings", json!({"limit": 20}));
    let (second, _) = use_tool(&mut server, "list_meetings", json!({"limit": 20, "cursor": "20"}));

    let first_lines: Vec<&str> = first.lines().collect();
    assert!(first_lines[0].starts_with(&format!("{PLANNING_ID}  started 2026-11-18T14:00:32  00:12:43 long  8 lines")));
    assert!(first_lines[0].ends_with(&format!("has notes  \"{PLANNING}\"")));
    assert_eq!(first_lines.last().copied().unwrap(), "[More meetings: call list_meetings with cursor \"20\".]");

    let second_ids: Vec<&str> = second.lines().map(|row| row.split_whitespace().next().unwrap()).collect();
    let expected: Vec<String> = (1..=11).rev().map(|day| format!("202610{day:02}-090000")).collect();
    assert_eq!(second_ids, expected);
}

#[test]
fn get_meeting_returns_details_notes_and_capped_summary() {
    let (home, mut server) = setup_server();
    home.settings(true, false, "en");
    let big_summary = format!("# Planning call\n\n{}", "- a decision\n".repeat(4000));
    fs::write(home.meetings.join(PLANNING).join("summary.md"), big_summary).unwrap();
    write_meeting(
        &home.meetings,
        "2026-11-19 09-00 Quiet",
        Some("2026-11-19T09:00:00"),
        &planning_call()[..1],
        &[],
        None,
    );

    let (text, failed) = use_tool(&mut server, "get_meeting", json!({"meeting_id": PLANNING_ID}));
    let (quiet, _) = use_tool(&mut server, "get_meeting", json!({"meeting_id": "20261119-090000"}));

    assert!(!failed);
    assert!(text.contains("speakers: Farah Siddiqui, Me, Speaker 2\n"));
    assert!(text.contains("## The user's notes (notes.md)\n[00:00:05] budget moves to Thursday\n"));
    assert!(text.contains("[Cut at 20,000 of 52,017 characters.]"));
    assert!(text.chars().count() < 21_000);
    assert!(quiet.ends_with("## The user's notes (notes.md)\n(none)\n\n## Saved summary (summary.md)\n(none yet)"));
}

#[test]
fn saving_summary_twice_preserves_previous_version() {
    let (home, mut server) = setup_server();
    home.settings(true, false, "en");

    let (first, _) = use_tool(&mut server, "save_summary", json!({"meeting_id": PLANNING_ID, "markdown": "# First\n"}));
    use_tool(&mut server, "save_summary", json!({"meeting_id": PLANNING, "markdown": "# Second, وبالكتاب\n"}));

    assert_eq!(first, format!("Saved summary.md for meeting {PLANNING_ID} (\"{PLANNING}\")."));
    assert_eq!(fs::read_to_string(home.meetings.join(PLANNING).join("summary.md")).unwrap(), "# Second, وبالكتاب\n");
    assert_eq!(fs::read_to_string(home.meetings.join(PLANNING).join("summary.previous.md")).unwrap(), "# First\n");
    assert!(
        use_tool(&mut server, "get_meeting", json!({"meeting_id": PLANNING_ID}))
            .0
            .contains("## Saved summary (summary.md)\n# Second, وبالكتاب\n")
    );
}

#[test]
fn save_summary_writes_only_to_listed_meeting_folders() {
    let (home, mut server) = setup_server();
    home.settings(true, false, "en");
    fs::create_dir_all(home.meetings.join("Not a meeting")).unwrap();

    let invalid_ids = [
        "..".to_owned(),
        "../..".to_owned(),
        "..\\..\\Windows".to_owned(),
        "C:\\Windows\\System32".to_owned(),
        "C:".to_owned(),
        "/etc/passwd".to_owned(),
        "\\\\server\\share\\x".to_owned(),
        format!("{PLANNING}/../.."),
        format!("{PLANNING}\\.."),
        "Not a meeting".to_owned(),
        format!("{PLANNING_ID}/../../x"),
        "Roaming".to_owned(),
    ];

    for meeting_id in invalid_ids {
        let (text, failed) =
            use_tool(&mut server, "save_summary", json!({"meeting_id": meeting_id, "markdown": "# Owned\n"}));
        assert!(failed, "{meeting_id}: {text}");
    }
    assert!(!home.meetings.join(PLANNING).join("summary.md").exists());
    assert!(!home.meetings.join("Not a meeting").join("summary.md").exists());
}

#[test]
fn save_summary_refuses_payload_over_200_kb() {
    let (home, mut server) = setup_server();
    home.settings(true, false, "en");

    let (text, failed) = use_tool(
        &mut server,
        "save_summary",
        json!({"meeting_id": PLANNING_ID, "markdown": "x".repeat(SUMMARY_MAX_BYTES + 1)}),
    );
    assert!(failed && text.contains("the most Skryb keeps is 204,800"), "{text}");
    assert!(!home.meetings.join(PLANNING).join("summary.md").exists());
}

#[test]
fn dictations_are_listed_newest_first_only_when_shared() {
    let (home, mut server) = setup_server();
    let texts: Vec<String> = [
        "Send the quarterly numbers to Imogen",
        "",
        "kal subah meeting hai, yaad rakhna",
        "اگلی میٹنگ جمعرات کو ہوگی",
        "Send the quarterly numbers to Imogen",
    ]
    .into_iter()
    .map(str::to_owned)
    .collect();
    write_dictations(&home.diagnostics, &texts);

    home.settings(true, false, "en");
    let (refused, failed) = use_tool(&mut server, "list_dictations", json!({}));
    assert!(failed && refused.starts_with("Dictation history isn't shared with agents."));

    home.settings(true, true, "en");
    let (everything, _) = use_tool(&mut server, "list_dictations", json!({}));
    let (found, _) = use_tool(&mut server, "list_dictations", json!({"query": "QUARTERLY"}));

    let items: Vec<&str> = everything.lines().map(|row| row.split_once("  ").unwrap().1).collect();
    assert_eq!(
        items,
        vec![
            "Send the quarterly numbers to Imogen",
            "اگلی میٹنگ جمعرات کو ہوگی",
            "kal subah meeting hai, yaad rakhna",
            "Send the quarterly numbers to Imogen",
        ]
    );
    assert_eq!(found.lines().count(), 2);
    assert_eq!(
        use_tool(&mut server, "list_dictations", json!({"query": "pineapple"})),
        ("No dictations match.".into(), false)
    );
}

#[test]
fn thousands_of_long_dictations_paginate_without_loss_or_duplication() {
    let (home, mut server) = setup_server();
    let texts: Vec<String> = (0..1500).map(|n| format!("Dictation {n:04} {}", "padding words ".repeat(30))).collect();
    write_dictations(&home.diagnostics, &texts);
    home.settings(true, true, "en");

    let mut seen = Vec::new();
    let mut cursor: Option<String> = None;
    loop {
        let mut args = json!({"limit": 100});
        if let Some(ref c) = cursor {
            args.as_object_mut().unwrap().insert("cursor".into(), Value::String(c.clone()));
        }
        let (text, failed) = use_tool(&mut server, "list_dictations", args);
        assert!(!failed && text.chars().count() < 21_000);
        let rows: Vec<&str> = text.lines().collect();
        let next = rows.last().and_then(|last| extract_cursor(last));
        let data_rows = if next.is_some() { &rows[..rows.len() - 1] } else { &rows[..] };
        for row in data_rows {
            let payload = row.split_once("  ").unwrap().1;
            let number = payload.split_whitespace().nth(1).unwrap();
            seen.push(number.to_owned());
        }
        match next {
            Some(c) => cursor = Some(c),
            None => break,
        }
    }

    let expected: Vec<String> = (0..1500).rev().map(|n| format!("{n:04}")).collect();
    assert_eq!(seen, expected);
}

#[test]
fn frame_escapes_unicode_line_separators_and_serve_handles_crlf_and_bad_utf8() {
    let encoded = frame(&json!({"text": "a\u{2028}b\u{2029}c\u{0085}وبالكتاب"}));
    let as_str = std::str::from_utf8(&encoded).unwrap();
    assert!(as_str.contains("\\u2028"));
    assert!(as_str.contains("\\u2029"));
    assert!(as_str.contains("\\u0085"));
    assert!(as_str.contains("وبالكتاب"));
    assert!(as_str.ends_with('\n') && !as_str.contains('\r'));

    let (_home, mut server) = setup_server();
    let mut input = Vec::new();
    input.extend_from_slice(b"\r\n");
    input.extend_from_slice(b"\xff\xfe{}\r\n");
    input.extend_from_slice(br#"{"jsonrpc":"2.0","id":1,"method":"ping"}"#);
    input.extend_from_slice(b"\r\n");

    let mut output = Vec::new();
    serve(&mut Cursor::new(input), &mut output, &mut server).unwrap();

    assert!(!output.contains(&b'\r'));
    let lines: Vec<&str> = std::str::from_utf8(&output).unwrap().lines().collect();
    assert_eq!(lines.len(), 2);
    let first: Value = serde_json::from_str(lines[0]).unwrap();
    let second: Value = serde_json::from_str(lines[1]).unwrap();
    assert_eq!(first["error"]["code"], -32700);
    assert_eq!(second["id"], 1);
    assert!(second.get("result").is_some());
}

#[test]
fn list_dictations_with_multiple_sessions_never_writes_cache_files() {
    let home = TestHome::new();
    home.settings(true, true, "en");
    for (session, at, text) in [
        ("20261117T090000Z-1111aaaa", "2026-11-17T09:00:05Z", "First session line."),
        ("20261118T100000Z-2222bbbb", "2026-11-18T10:00:05Z", "Second session line."),
    ] {
        let dir = home.diagnostics.join(session);
        fs::create_dir_all(&dir).unwrap();
        let line = json!({
            "event": "transcription",
            "index": 1,
            "requested_at": at,
            "finished_at": at,
            "audio_seconds": 2.0,
            "audio_path": "audio/0001.wav",
            "text": text,
            "transcript_path": "transcripts/0001.txt",
            "is_empty": false,
            "error": null,
        });
        fs::write(dir.join("session.jsonl"), format!("{line}\n")).unwrap();
    }
    let cache_path = home.paths.history_index();
    assert!(!cache_path.exists());

    let mut server = McpServer::new(home.paths.clone());
    let (text, failed) = use_tool(&mut server, "list_dictations", json!({}));
    assert!(!failed, "{text}");
    assert!(text.contains("First session line."), "{text}");
    assert!(text.contains("Second session line."), "{text}");
    assert!(!cache_path.exists(), "read-only MCP call must not write history cache");
    if let Some(cache_dir) = cache_path.parent() {
        assert!(!cache_dir.exists(), "read-only MCP call must not create cache dir");
    }
}

#[test]
fn serve_rejects_oversized_line_without_stopping_loop() {
    let (_home, mut server) = setup_server();
    let mut input = vec![b'x'; 4 * 1024 * 1024 + 64];
    input.push(b'\n');
    input.extend_from_slice(br#"{"jsonrpc":"2.0","id":7,"method":"ping"}"#);
    input.push(b'\n');

    let mut output = Vec::new();
    serve(&mut Cursor::new(input), &mut output, &mut server).unwrap();

    let lines: Vec<&str> = std::str::from_utf8(&output).unwrap().lines().collect();
    assert_eq!(lines.len(), 2);
    let err: Value = serde_json::from_str(lines[0]).unwrap();
    let ok: Value = serde_json::from_str(lines[1]).unwrap();
    assert_eq!(err["error"]["code"], -32600);
    assert_eq!(ok["id"], 7);
    assert!(ok.get("result").is_some());
}
