use std::io::Cursor;

use serde_json::{Value, json};
use skryb_meetings::{MeetingLibrary, line_text};

use super::{
    ARABIC_LINE, PLANNING, PLANNING_ID, ROMAN_URDU_LINE, TestHome, URDU_LINE, URDU_TITLE, planning_call, write_meeting,
};
use crate::cli::{is_cli_command, run_cli_with_io};

fn saved_home() -> TestHome {
    let home = TestHome::new();
    write_meeting(
        &home.meetings,
        PLANNING,
        Some("2026-11-18T14:00:32"),
        &planning_call(),
        &[("them:0", "Farah Siddiqui")],
        Some("[00:00:05] budget moves to Thursday\n"),
    );
    write_meeting(
        &home.meetings,
        URDU_TITLE,
        Some("2026-11-19T10:00:00"),
        &[("them", 0, 3.0, URDU_LINE, ""), ("me", 0, 8.0, "Theek hai, main bata dunga.", "")],
        &[],
        None,
    );
    home
}

fn run(home: &TestHome, args: &[&str]) -> (i32, Vec<u8>, Vec<u8>) {
    let owned: Vec<String> = args.iter().map(|s| (*s).to_owned()).collect();
    let mut stdin = Cursor::new(Vec::new());
    let mut stdout = Vec::new();
    let mut stderr = Vec::new();
    let code = run_cli_with_io(&owned, &home.paths, &mut stdin, &mut stdout, &mut stderr, false, &|| false);
    (code, stdout, stderr)
}

fn out(home: &TestHome, args: &[&str]) -> String {
    let (code, stdout, stderr) = run(home, args);
    assert_eq!(code, 0, "stderr: {}", String::from_utf8_lossy(&stderr));
    assert!(!stdout.contains(&b'\r'), "CR in stdout");
    String::from_utf8(stdout).unwrap()
}

#[test]
fn meetings_are_listed_newest_first_in_utf8_even_with_agent_access_off() {
    let home = saved_home();
    let rows: Vec<String> = out(&home, &["meetings", "list"]).lines().map(str::to_owned).collect();

    let ids: Vec<&str> = rows.iter().map(|r| r.split_whitespace().next().unwrap()).collect();
    assert_eq!(ids, vec!["20261119-100000", PLANNING_ID]);
    assert!(rows[0].ends_with(URDU_TITLE));
    assert_eq!(rows[1], format!("{PLANNING_ID}   2026-11-18 14:00  00:12:43      8 lines  notes         {PLANNING}"));
}

#[test]
fn meetings_list_json_is_script_readable() {
    let home = saved_home();
    let listed: Value = serde_json::from_str(&out(&home, &["meetings", "list", "--json", "--limit", "1"])).unwrap();

    assert_eq!(
        listed,
        json!([{
            "id": "20261119-100000",
            "title": URDU_TITLE,
            "folder": home.meetings.join(URDU_TITLE).to_string_lossy(),
            "started": "2026-11-19T10:00:00",
            "seconds": 11.0,
            "speakers": ["Speaker 1", "Me"],
            "lines": 2,
            "words": 10,
            "has_notes": false,
            "has_summary": false,
        }])
    );
}

#[test]
fn search_prints_one_hit_per_line_and_supports_json_and_meeting_filter() {
    let home = saved_home();

    let found = out(&home, &["meetings", "search", "كتاب"]);
    let scripted: Value = serde_json::from_str(&out(&home, &["meetings", "search", "bhej", "--json"])).unwrap();
    let elsewhere = out(&home, &["meetings", "search", "budget", "--meeting", "20261119-100000"]);

    assert_eq!(found, format!("{PLANNING_ID}  [00:00:22] Farah Siddiqui: وبال«كتاب» نبدأ الدرس الثالث اليوم\n"));
    assert_eq!(
        scripted,
        json!({
            "hits": [{
                "meeting": PLANNING,
                "meeting_id": PLANNING_ID,
                "entry_id": 2,
                "key": "them:1",
                "speaker": "Speaker 2",
                "start": 15.0,
                "field": "text",
                "snippet": ROMAN_URDU_LINE.replace("bhej", "\u{0002}bhej\u{0003}"),
            }],
            "more": false,
        })
    );
    assert_eq!(elsewhere, "Nothing matches \"budget\".\n");
}

#[test]
fn show_renders_every_export_format() {
    let home = saved_home();
    let md_prefix = format!(
        "# {PLANNING}\n\nMeeting {PLANNING_ID}, started 2026-11-18T14:00:32.\n\n**Farah Siddiqui** [00:00:04]\n\
         Okay, let's move the budget review to Thursday.\n\n**Me** [00:00:09]\n"
    );
    let cases = [
        ("md", md_prefix.as_str()),
        (
            "srt",
            "1\n00:00:04,000 --> 00:00:07,000\nFarah Siddiqui: Okay, let's move the budget review to Thursday.\n\n2\n",
        ),
        (
            "vtt",
            "WEBVTT\n\n00:00:04.000 --> 00:00:07.000\n<v Farah Siddiqui>Okay, let's move the budget review to Thursday.\n",
        ),
        ("txt", "[00:00:04] Farah Siddiqui: Okay, let's move the budget review to Thursday.\n[00:00:09] Me: "),
    ];

    for (format, begins) in cases {
        let printed = out(&home, &["meetings", "show", PLANNING_ID, "--format", format]);
        assert!(printed.starts_with(begins), "format={format}: {printed}");
        assert!(printed.contains(ARABIC_LINE));
        assert!(printed.contains("With the book we start the third lesson today"));
    }
}

#[test]
fn show_text_matches_exact_lines_and_json_includes_all_lines() {
    let home = saved_home();
    let meetings_dir = home.meetings.clone();
    let library = MeetingLibrary::new(move || meetings_dir.clone());
    let meeting = library.find(PLANNING_ID).unwrap();
    let expected_txt: String = meeting.lines.iter().map(line_text).collect();

    assert_eq!(out(&home, &["meetings", "show", PLANNING, "--format", "txt"]), expected_txt);

    let document: Value =
        serde_json::from_str(&out(&home, &["meetings", "show", PLANNING_ID, "--format", "json"])).unwrap();
    let got_lines: Vec<(f64, String, String)> = document["lines"]
        .as_array()
        .unwrap()
        .iter()
        .map(|l| {
            (
                l["start"].as_f64().unwrap(),
                l["speaker"].as_str().unwrap().to_owned(),
                l["text"].as_str().unwrap().to_owned(),
            )
        })
        .collect();
    let expected_lines: Vec<(f64, String, String)> =
        meeting.lines.iter().map(|l| (l.start, l.speaker.clone(), l.text.clone())).collect();
    assert_eq!(got_lines, expected_lines);
}

#[test]
fn show_filters_by_speaker_and_time_range() {
    let home = saved_home();
    let printed = out(&home, &["meetings", "show", PLANNING_ID, "--speaker", "SPEAKER 2", "--from", "0", "--to", "20"]);
    assert_eq!(printed, format!("[00:00:15] Speaker 2: {ROMAN_URDU_LINE}\n"));
}

#[test]
fn unknown_meeting_prints_sentence_on_stderr_and_exits_one() {
    let home = saved_home();
    let (code, stdout, stderr) = run(&home, &["meetings", "show", "20250101-000000"]);
    assert_eq!(code, 1);
    assert!(stdout.is_empty());
    assert!(String::from_utf8(stderr).unwrap().contains("may have been deleted; list the meetings again"));
}

#[test]
fn empty_meetings_folder_reports_no_saved_meetings() {
    let home = TestHome::new();
    assert_eq!(out(&home, &["meetings", "list"]), "No saved meetings.\n");
    let listed: Value = serde_json::from_str(&out(&home, &["meetings", "list", "--json"])).unwrap();
    assert_eq!(listed, json!([]));
}

#[test]
fn help_and_usage_errors_return_expected_exit_codes() {
    let home = TestHome::new();
    assert!(
        is_cli_command("dictate")
            && is_cli_command("meetings")
            && is_cli_command("mcp")
            && is_cli_command("transcribe")
    );
    assert!(!is_cli_command("--doctor"));

    for help_args in [
        &["--help"][..],
        &["-h"][..],
        &["dictate", "--help"][..],
        &["meetings", "--help"][..],
        &["meetings", "list", "--help"][..],
        &["meetings", "search", "--help"][..],
        &["meetings", "show", "--help"][..],
        &["transcribe", "--help"][..],
        &["mcp", "--help"][..],
    ] {
        let (code, stdout, stderr) = run(&home, help_args);
        assert_eq!(code, 0, "args={help_args:?}");
        assert!(stderr.is_empty());
        let help = String::from_utf8(stdout).unwrap();
        assert!(help.contains("usage: skryb"));
        assert_eq!(help.contains("--enable-autostart"), help_args.len() == 1, "{help}");
        assert_eq!(help.contains("skryb-cli.exe"), help_args[0] == "mcp", "{help}");
    }

    for bad_args in [
        &[][..],
        &["unknown"][..],
        &["meetings"][..],
        &["meetings", "list", "--limit", "abc"][..],
        &["meetings", "search"][..],
        &["meetings", "show", PLANNING_ID, "--format", "xml"][..],
        &["meetings", "show", PLANNING_ID, "--from", "nope"][..],
        &["transcribe", "a.m4a", "--lang", "fr"][..],
        &["mcp", "extra"][..],
    ] {
        let (code, stdout, stderr) = run(&home, bad_args);
        assert_eq!(code, 2, "args={bad_args:?}");
        assert!(stdout.is_empty());
        assert!(String::from_utf8(stderr).unwrap().contains("error:"));
    }
}
