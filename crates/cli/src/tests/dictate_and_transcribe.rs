use std::fs;
use std::io::Cursor;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use serde_json::{Value, json};
use skryb_meetings::MeetingLibrary;

use super::{DictateStandIn, ROMAN_URDU_LINE, StandInServer, TestHome, URDU_LINE, write_meeting};
use crate::address::AppAddress;
use crate::cli::{INTERRUPTED, run_cli_with_io, run_dictate_with_io};
use crate::running_app::{NOT_RUNNING, RunningApp, RunningAppError, transcribe_with};

const BUSY: &str = "A meeting is being recorded. Stop it before transcribing a file.";

fn run_args(home: &TestHome, args: &[&str], interrupted: &dyn Fn() -> bool) -> (i32, String, String) {
    let owned: Vec<String> = args.iter().map(|s| (*s).to_owned()).collect();
    let mut stdin = Cursor::new(Vec::new());
    let mut stdout = Vec::new();
    let mut stderr = Vec::new();
    let code = run_cli_with_io(&owned, &home.paths, &mut stdin, &mut stdout, &mut stderr, false, interrupted);
    (code, String::from_utf8(stdout).unwrap(), String::from_utf8(stderr).unwrap())
}

#[test]
fn each_dictate_word_reaches_running_app() {
    let home = TestHome::new();
    let app = DictateStandIn::start();
    AppAddress::for_paths(&home.paths).publish(app.server.port, &app.server.token);

    let cases: [(&[&str], &str); 5] = [
        (&["dictate"], "toggle"),
        (&["dictate", "toggle"], "toggle"),
        (&["dictate", "start"], "start"),
        (&["dictate", "stop"], "stop"),
        (&["dictate", "cancel"], "cancel"),
    ];

    for (args, expected) in cases {
        app.asked.lock().unwrap().clear();
        let (code, stdout, stderr) = run_args(&home, args, &|| false);
        assert_eq!(code, 0, "stderr: {stderr}");
        assert_eq!(stdout, "");
        assert_eq!(*app.asked.lock().unwrap(), vec![expected.to_owned()]);
    }
}

#[test]
fn run_dictate_helper_dispatches_without_subcommand_prefix() {
    let home = TestHome::new();
    let app = DictateStandIn::start();
    AppAddress::for_paths(&home.paths).publish(app.server.port, &app.server.token);

    let mut stdout = Vec::new();
    let mut stderr = Vec::new();
    assert_eq!(run_dictate_with_io(&[], &home.paths, &mut stdout, &mut stderr), 0);
    assert_eq!(*app.asked.lock().unwrap(), vec!["toggle"]);

    let args = vec!["status".to_owned()];
    assert_eq!(run_dictate_with_io(&args, &home.paths, &mut stdout, &mut stderr), 0);
    assert_eq!(String::from_utf8(stdout).unwrap(), "idle\n");
}

#[test]
fn dictate_status_prints_app_state_and_changes_nothing() {
    let home = TestHome::new();
    let app = DictateStandIn::start();
    AppAddress::for_paths(&home.paths).publish(app.server.port, &app.server.token);

    for state in ["loading", "idle", "recording", "transcribing", "error"] {
        *app.state.lock().unwrap() = state.to_owned();
        let (code, stdout, stderr) = run_args(&home, &["dictate", "status"], &|| false);
        assert_eq!(code, 0, "stderr: {stderr}");
        assert_eq!(stdout, format!("{state}\n"));
        assert!(app.asked.lock().unwrap().is_empty());
    }
}

#[test]
fn dictate_without_running_app_says_to_start_skryb() {
    let home = TestHome::new();
    let (code, stdout, stderr) = run_args(&home, &["dictate", "start"], &|| false);
    assert_eq!(code, 1);
    assert_eq!(stdout, "");
    assert_eq!(stderr, format!("{NOT_RUNNING}\n"));
}

#[test]
fn unknown_dictate_action_is_refused_before_asking_app() {
    let home = TestHome::new();
    let app = DictateStandIn::start();
    AppAddress::for_paths(&home.paths).publish(app.server.port, &app.server.token);

    let (code, stdout, stderr) = run_args(&home, &["dictate", "begin"], &|| false);
    assert_eq!(code, 2);
    assert_eq!(stdout, "");
    assert!(stderr.contains("invalid choice: 'begin'"), "{stderr}");
    assert!(app.asked.lock().unwrap().is_empty());
}

fn start_transcribe_server(
    meetings_dir: &Path,
    refuse: Option<&str>,
    states: usize,
    empty_lines: bool,
) -> (StandInServer, Arc<Mutex<Vec<Value>>>) {
    let received = Arc::new(Mutex::new(Vec::new()));
    let live: Arc<Mutex<Vec<Value>>> = Arc::new(Mutex::new(Vec::new()));
    let received_bg = Arc::clone(&received);
    let live_bg = Arc::clone(&live);
    let meetings_bg = meetings_dir.to_path_buf();
    let refuse_bg = refuse.map(str::to_owned);

    let server = StandInServer::start("transcribe-tok", move |method, path, body| match (method, path) {
        ("GET", "/api/app") => (200, br#"{"version":"0.1.0","state":"idle"}"#.to_vec()),
        ("POST", "/api/meetings/files") => {
            let body = body.unwrap();
            received_bg.lock().unwrap().push(body.clone());
            if let Some(ref refusal) = refuse_bg {
                return (400, json!({"error": refusal}).to_string().into_bytes());
            }
            let stem = Path::new(body["path"].as_str().unwrap()).file_stem().unwrap().to_str().unwrap();
            let name = format!("2026-12-10 15-30 {stem}");
            let lines: Vec<(&str, u32, f64, &str, &str)> = if empty_lines {
                Vec::new()
            } else {
                vec![("them", 0, 2.0, URDU_LINE, ""), ("me", 0, 6.5, ROMAN_URDU_LINE, "")]
            };
            write_meeting(&meetings_bg, &name, Some("2026-12-10T15:30:07"), &lines, &[], None);
            let mut all_states = vec![
                json!({"id": name, "status": "Reading the file", "progress": 0.0, "warning": null}),
                json!({"id": name, "status": "Transcribing", "progress": 0.5, "warning": "Speakers aren't told apart"}),
                json!({"id": name, "status": "Transcribing", "progress": 0.5, "warning": "Speakers aren't told apart"}),
            ];
            all_states.truncate(states);
            *live_bg.lock().unwrap() = all_states;
            (202, Vec::new())
        }
        ("GET", "/api/meetings/live") => {
            let mut q = live_bg.lock().unwrap();
            let next = if q.is_empty() { Value::Null } else { q.remove(0) };
            (200, json!({"meeting": next}).to_string().into_bytes())
        }
        _ => (404, br#"{"error":"not found"}"#.to_vec()),
    });
    (server, received)
}

#[test]
fn file_finished_before_first_poll_is_still_found() {
    let home = TestHome::new();
    let interview = home.root.join("interview.m4a");
    fs::write(&interview, b"audio").unwrap();
    write_meeting(
        &home.meetings,
        "2026-12-09 11-00 Earlier",
        Some("2026-12-09T11:00:00"),
        &[("me", 0, 1.0, "Earlier.", "")],
        &[],
        None,
    );
    let (server, _) = start_transcribe_server(&home.meetings, None, 0, false);

    let meetings_dir = home.meetings.clone();
    let library = MeetingLibrary::new(move || meetings_dir.clone());
    let app = RunningApp::new(server.port, &server.token);
    let meeting = transcribe_with(&app, &library, &interview, "en", &mut |_| {}, &|| false, &mut |_| true).unwrap();

    assert_eq!(meeting.title(), "2026-12-10 15-30 interview");
}

#[test]
fn transcribe_refusal_is_propagated_verbatim() {
    let home = TestHome::new();
    let interview = home.root.join("interview.m4a");
    fs::write(&interview, b"audio").unwrap();
    let (server, _) = start_transcribe_server(&home.meetings, Some(BUSY), 0, false);

    let meetings_dir = home.meetings.clone();
    let library = MeetingLibrary::new(move || meetings_dir.clone());
    let app = RunningApp::new(server.port, &server.token);
    let err = transcribe_with(&app, &library, &interview, "en", &mut |_| {}, &|| false, &mut |_| true).unwrap_err();

    assert!(matches!(err, RunningAppError::Refused(ref msg) if msg == BUSY));
}

#[test]
fn ctrl_c_stops_waiting_and_exits_130_while_app_continues() {
    let home = TestHome::new();
    let interview = home.root.join("interview.m4a");
    fs::write(&interview, b"audio").unwrap();
    let (server, _) = start_transcribe_server(&home.meetings, None, 3, false);
    AppAddress::for_paths(&home.paths).publish(server.port, &server.token);

    let flag = Arc::new(AtomicBool::new(true));
    let flag_check = Arc::clone(&flag);
    let (code, stdout, stderr) =
        run_args(&home, &["transcribe", interview.to_str().unwrap()], &move || flag_check.load(Ordering::Acquire));

    assert_eq!(code, INTERRUPTED);
    assert_eq!(stdout, "");
    assert!(stderr.contains("Skryb is still transcribing the file"), "{stderr}");
}

#[test]
fn transcribe_mixed_language_setting_defaults_to_en_and_empty_warns() {
    let home = TestHome::new();
    home.settings(false, false, "auto");
    let interview = home.root.join("quiet.m4a");
    fs::write(&interview, b"audio").unwrap();
    let (server, received) = start_transcribe_server(&home.meetings, None, 0, true);
    AppAddress::for_paths(&home.paths).publish(server.port, &server.token);

    let (code, stdout, stderr) = run_args(&home, &["transcribe", interview.to_str().unwrap()], &|| false);

    assert_eq!(code, 0);
    assert_eq!(stdout, "");
    assert_eq!(received.lock().unwrap()[0]["language"], "en");
    assert!(stderr.contains("Skryb found nothing to transcribe in the file"), "{stderr}");
}

#[test]
fn running_app_probes_live_server_when_pid_is_zero_or_absent() {
    let home = TestHome::new();
    let app = DictateStandIn::start();
    let addr_path = crate::address::address_path(&home.paths);
    fs::create_dir_all(addr_path.parent().unwrap()).unwrap();

    for payload in [
        json!({"port": app.server.port, "token": app.server.token, "pid": 0}),
        json!({"port": app.server.port, "token": app.server.token}),
    ] {
        fs::write(&addr_path, payload.to_string()).unwrap();
        let found = RunningApp::find_at(&addr_path).expect("should reach live server without pid fast-fail");
        assert!(found.state().is_ok());
    }
}

#[test]
fn running_app_rejects_oversized_http_header_without_oom() {
    use std::io::Write as _;
    use std::net::TcpListener;
    use std::thread;

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let handle = thread::spawn(move || {
        if let Ok((mut stream, _)) = listener.accept() {
            let chunk = vec![b'A'; 16 * 1024];
            for _ in 0..8 {
                if stream.write_all(&chunk).is_err() {
                    break;
                }
            }
        }
    });

    let home = TestHome::new();
    let addr_path = crate::address::address_path(&home.paths);
    fs::create_dir_all(addr_path.parent().unwrap()).unwrap();
    fs::write(&addr_path, json!({"port": port, "token": "tok"}).to_string()).unwrap();

    let err = RunningApp::find_at(&addr_path).unwrap_err();
    assert!(matches!(err, RunningAppError::NotRunning(_)));
    let _ = handle.join();
}
