//! End-to-end tests spawning the compiled `skryb-cli` console binary over real pipes.

use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{Ipv4Addr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;

use serde_json::{Value, json};
use skryb_cli::address::AppAddress;
use skryb_cli::mcp::{CAPABILITIES_KEY, VERSION_KEY};
use skryb_cli::running_app::NOT_RUNNING;
use skryb_core::paths::Paths;

const PLANNING: &str = "2026-11-18 14-00 Planning call";
const PLANNING_ID: &str = "20261118-140032";
const URDU_TITLE: &str = "2026-11-19 10-00 جمعرات کی میٹنگ";
const ARABIC_LINE: &str = "وبالكتاب نبدأ الدرس الثالث اليوم";
const URDU_LINE: &str = "اگلی میٹنگ جمعرات کو ہوگی";
const ROMAN_URDU_LINE: &str = "theek hai, release notes kal tak bhej dena";
const BUSY: &str = "A meeting is being recorded. Stop it before transcribing a file.";

struct BinHome {
    root: PathBuf,
    appdata: PathBuf,
    local: PathBuf,
    meetings: PathBuf,
    paths: Paths,
}

impl BinHome {
    fn new() -> Self {
        static NEXT: AtomicU32 = AtomicU32::new(0);
        let root = std::env::temp_dir().join(format!(
            "skryb-cli-bin-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        let appdata = root.join("Roaming");
        let local = root.join("Local");
        let meetings = root.join("Meetings");
        fs::create_dir_all(&meetings).unwrap();
        let paths = Paths { base: appdata.join("Skryb"), local: local.join("Skryb") };
        let home = Self { root, appdata, local, meetings, paths };
        home.settings(false, false, "en");
        home
    }

    fn settings(&self, enabled: bool, dictation_history: bool, language: &str) {
        let cfg = self.paths.config();
        fs::create_dir_all(cfg.parent().unwrap()).unwrap();
        let body = json!({
            "meetings": {
                "folder": self.meetings.to_string_lossy(),
                "language": language,
            },
            "agents": {
                "enabled": enabled,
                "dictation_history": dictation_history,
            },
        });
        fs::write(&cfg, body.to_string()).unwrap();
    }

    fn run(&self, args: &[&str], stdin_bytes: Option<&[u8]>) -> Output {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_skryb-cli"));
        cmd.args(args)
            .env_remove("SKRYB_HOME")
            .env("APPDATA", &self.appdata)
            .env("LOCALAPPDATA", &self.local)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        if stdin_bytes.is_some() {
            cmd.stdin(Stdio::piped());
        } else {
            cmd.stdin(Stdio::null());
        }
        let mut child = cmd.spawn().unwrap();
        if let Some(input) = stdin_bytes {
            child.stdin.take().unwrap().write_all(input).unwrap();
        }
        child.wait_with_output().unwrap()
    }
}

impl Drop for BinHome {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}

fn write_meeting(
    root: &Path,
    name: &str,
    started: &str,
    said: &[(&str, u32, f64, &str, &str)],
    names: &[(&str, &str)],
    notes: Option<&str>,
) {
    let folder = root.join(name);
    fs::create_dir_all(&folder).unwrap();
    let entries: Vec<Value> = said
        .iter()
        .enumerate()
        .map(|(id, &(track, speaker, start, text, english))| {
            json!({
                "id": id,
                "track": track,
                "speaker": speaker,
                "start": start,
                "end": start + 3.0,
                "text": text,
                "english": english,
                "words": [],
            })
        })
        .collect();
    let names_map: serde_json::Map<String, Value> =
        names.iter().map(|&(k, v)| (k.to_owned(), Value::String(v.to_owned()))).collect();
    let body = json!({"started": started, "names": names_map, "entries": entries});
    fs::write(folder.join("transcript.json"), serde_json::to_string_pretty(&body).unwrap()).unwrap();
    if let Some(notes) = notes {
        fs::write(folder.join("notes.md"), notes).unwrap();
    }
}

struct LoopbackApp {
    port: u16,
    token: String,
    closed: Arc<AtomicBool>,
    handle: Option<thread::JoinHandle<()>>,
}

impl LoopbackApp {
    fn start<F>(token: &str, handler: F) -> Self
    where
        F: Fn(&str, &str, Option<Value>) -> (u16, Vec<u8>) + Send + Sync + 'static,
    {
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
        let port = listener.local_addr().unwrap().port();
        let closed = Arc::new(AtomicBool::new(false));
        let closed_bg = Arc::clone(&closed);
        let expected_auth = format!("Bearer {token}");
        let handler = Arc::new(handler);
        let handle = thread::spawn(move || {
            for conn in listener.incoming() {
                if closed_bg.load(Ordering::Acquire) {
                    break;
                }
                let Ok(mut stream) = conn else { continue };
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                let mut head = String::new();
                if reader.read_line(&mut head).unwrap_or(0) == 0 {
                    continue;
                }
                let mut parts = head.split_ascii_whitespace();
                let method = parts.next().unwrap_or("").to_owned();
                let path = parts.next().unwrap_or("").to_owned();
                let mut auth = String::new();
                let mut len = 0usize;
                loop {
                    let mut line = String::new();
                    if reader.read_line(&mut line).unwrap_or(0) == 0 || line.trim().is_empty() {
                        break;
                    }
                    if let Some((k, v)) = line.split_once(':') {
                        if k.eq_ignore_ascii_case("authorization") {
                            auth = v.trim().to_owned();
                        } else if k.eq_ignore_ascii_case("content-length") {
                            len = v.trim().parse().unwrap_or(0);
                        }
                    }
                }
                let mut raw = vec![0u8; len];
                if len > 0 {
                    let _ = reader.read_exact(&mut raw);
                }
                let (status, reply) = if auth != expected_auth {
                    (401, br#"{"error":"unauthorized"}"#.to_vec())
                } else {
                    let body = if raw.is_empty() { None } else { serde_json::from_slice(&raw).ok() };
                    handler(&method, &path, body)
                };
                let resp = format!(
                    "HTTP/1.1 {status} OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    reply.len()
                );
                let _ = stream.write_all(resp.as_bytes());
                let _ = stream.write_all(&reply);
                let _ = stream.flush();
            }
        });
        Self { port, token: token.to_owned(), closed, handle: Some(handle) }
    }
}

impl Drop for LoopbackApp {
    fn drop(&mut self) {
        self.closed.store(true, Ordering::Release);
        let _ = TcpStream::connect((Ipv4Addr::LOCALHOST, self.port));
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

fn collect_relative_files(root: &Path) -> Vec<String> {
    let mut files = Vec::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        for entry in fs::read_dir(&dir).unwrap().flatten() {
            let path = entry.path();
            if path.is_dir() {
                stack.push(path);
            } else if path.is_file() {
                let rel = path.strip_prefix(root).unwrap().to_string_lossy().replace('\\', "/");
                files.push(rel);
            }
        }
    }
    files.sort();
    files
}

#[test]
fn binary_dictate_reaches_running_app_without_stdout_or_stderr() {
    let home = BinHome::new();
    let asked: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
    let asked_bg = Arc::clone(&asked);
    let app = LoopbackApp::start("tok", move |method, path, _| match (method, path) {
        ("GET", "/api/app") => (200, br#"{"version":"0.1.0","state":"idle"}"#.to_vec()),
        ("POST", "/api/dictation/toggle") => {
            asked_bg.lock().unwrap().push("toggle".into());
            (204, Vec::new())
        }
        _ => (404, br#"{"error":"not found"}"#.to_vec()),
    });
    AppAddress::for_paths(&home.paths).publish(app.port, &app.token);

    let done = home.run(&["dictate"], None);

    assert_eq!(done.status.code(), Some(0));
    assert!(done.stdout.is_empty());
    assert!(done.stderr.is_empty());
    assert_eq!(*asked.lock().unwrap(), vec!["toggle"]);
}

#[test]
fn binary_meetings_list_speaks_utf8_with_plain_newlines_and_respects_skryb_home() {
    let home = BinHome::new();
    write_meeting(
        &home.meetings,
        URDU_TITLE,
        "2026-11-19T10:00:00",
        &[("them", 0, 3.0, URDU_LINE, ""), ("me", 0, 8.0, "Theek hai.", "")],
        &[],
        None,
    );

    let done = home.run(&["meetings", "list"], None);
    assert_eq!(done.status.code(), Some(0));
    assert!(!done.stdout.contains(&b'\r'));
    let text = String::from_utf8(done.stdout).unwrap();
    assert!(text.contains(URDU_TITLE));

    let skryb_home = home.root.join("PortableHome");
    fs::create_dir_all(&skryb_home).unwrap();
    fs::write(
        skryb_home.join("config.json"),
        json!({"meetings": {"folder": home.meetings.to_string_lossy()}}).to_string(),
    )
    .unwrap();
    let portable = Command::new(env!("CARGO_BIN_EXE_skryb-cli"))
        .args(["meetings", "list", "--json"])
        .env("SKRYB_HOME", &skryb_home)
        .output()
        .unwrap();
    assert_eq!(portable.status.code(), Some(0));
    let listed: Value = serde_json::from_slice(&portable.stdout).unwrap();
    assert_eq!(listed[0]["id"], "20261119-100000");
}

#[test]
fn binary_transcribe_prints_transcript_writes_subtitles_and_handles_errors() {
    let home = BinHome::new();
    let recordings = home.root.join("Recordings");
    fs::create_dir_all(&recordings).unwrap();
    let interview = recordings.join("interview.m4a");
    fs::write(&interview, b"\x00\x00\x00\x20ftypM4A ").unwrap();

    let missing = home.root.join("missing.m4a");
    let done_missing = home.run(&["transcribe", missing.to_str().unwrap()], None);
    assert_eq!(done_missing.status.code(), Some(1));
    assert_eq!(
        String::from_utf8(done_missing.stderr).unwrap(),
        format!("There is no file at {}.\n", missing.display())
    );

    let done_stopped = home.run(&["transcribe", interview.to_str().unwrap()], None);
    assert_eq!(done_stopped.status.code(), Some(1));
    assert!(done_stopped.stdout.is_empty());
    assert_eq!(String::from_utf8(done_stopped.stderr).unwrap(), format!("{NOT_RUNNING}\n"));

    let busy_app = LoopbackApp::start("busy-tok", |method, path, _| match (method, path) {
        ("GET", "/api/app") => (200, br#"{"version":"0.1.0","state":"idle"}"#.to_vec()),
        ("POST", "/api/meetings/files") => (400, json!({"error": BUSY}).to_string().into_bytes()),
        _ => (404, br#"{"error":"not found"}"#.to_vec()),
    });
    AppAddress::for_paths(&home.paths).publish(busy_app.port, &busy_app.token);
    let done_busy = home.run(&["transcribe", interview.to_str().unwrap()], None);
    assert_eq!(done_busy.status.code(), Some(1));
    assert!(done_busy.stdout.is_empty());
    assert_eq!(String::from_utf8(done_busy.stderr).unwrap(), format!("{BUSY}\n"));
    drop(busy_app);

    let received: Arc<Mutex<Vec<Value>>> = Arc::new(Mutex::new(Vec::new()));
    let live: Arc<Mutex<Vec<Value>>> = Arc::new(Mutex::new(Vec::new()));
    let received_bg = Arc::clone(&received);
    let live_bg = Arc::clone(&live);
    let meetings_bg = home.meetings.clone();
    let app = LoopbackApp::start("ok-tok", move |method, path, body| match (method, path) {
        ("GET", "/api/app") => (200, br#"{"version":"0.1.0","state":"idle"}"#.to_vec()),
        ("POST", "/api/meetings/files") => {
            let body = body.unwrap();
            received_bg.lock().unwrap().push(body.clone());
            let stem = Path::new(body["path"].as_str().unwrap()).file_stem().unwrap().to_str().unwrap();
            let name = format!("2026-12-10 15-30 {stem}");
            write_meeting(
                &meetings_bg,
                &name,
                "2026-12-10T15:30:07",
                &[("them", 0, 2.0, URDU_LINE, ""), ("me", 0, 6.5, ROMAN_URDU_LINE, "")],
                &[],
                None,
            );
            *live_bg.lock().unwrap() = vec![
                json!({"id": name, "status": "Reading the file", "progress": 0.0, "warning": null}),
                json!({"id": name, "status": "Transcribing", "progress": 0.5, "warning": "Speakers aren't told apart"}),
            ];
            (202, Vec::new())
        }
        ("GET", "/api/meetings/live") => {
            let mut q = live_bg.lock().unwrap();
            let next = if q.is_empty() { Value::Null } else { q.remove(0) };
            (200, json!({"meeting": next}).to_string().into_bytes())
        }
        _ => (404, br#"{"error":"not found"}"#.to_vec()),
    });
    AppAddress::for_paths(&home.paths).publish(app.port, &app.token);
    home.settings(false, false, "ur");

    let done = home.run(&["transcribe", interview.to_str().unwrap()], None);
    assert_eq!(done.status.code(), Some(0), "stderr: {}", String::from_utf8_lossy(&done.stderr));
    assert!(!done.stdout.contains(&b'\r'));
    assert_eq!(
        String::from_utf8(done.stdout).unwrap(),
        format!("[00:00:02] Speaker 1: {URDU_LINE}\n[00:00:06] Me: {ROMAN_URDU_LINE}\n")
    );
    let stderr_lines: Vec<String> = String::from_utf8(done.stderr).unwrap().lines().map(str::to_owned).collect();
    assert_eq!(
        stderr_lines,
        vec![
            "Reading the file 0%".to_owned(),
            "Transcribing 50% (Speakers aren't told apart)".to_owned(),
            format!(
                "Saved as meeting 20261210-153007 in {}",
                home.meetings.join("2026-12-10 15-30 interview").display()
            ),
        ]
    );
    assert_eq!(received.lock().unwrap()[0]["language"], "ur");

    let subtitles = home.root.join("interview.srt");
    let done_srt = home.run(
        &[
            "transcribe",
            interview.to_str().unwrap(),
            "--lang",
            "ar",
            "--format",
            "srt",
            "-o",
            subtitles.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(done_srt.status.code(), Some(0));
    assert!(done_srt.stdout.is_empty());
    assert_eq!(received.lock().unwrap()[1]["language"], "ar");
    let srt_bytes = fs::read(&subtitles).unwrap();
    assert!(!srt_bytes.contains(&b'\r'));
    assert!(
        String::from_utf8(srt_bytes)
            .unwrap()
            .starts_with(&format!("1\n00:00:02,000 --> 00:00:05,000\nSpeaker 1: {URDU_LINE}\n"))
    );
}

#[test]
fn binary_mcp_speaks_utf8_json_lines_over_binary_pipes_and_writes_nothing_else() {
    let home = BinHome::new();
    write_meeting(
        &home.meetings,
        PLANNING,
        "2026-11-18T14:00:32",
        &[
            ("them", 0, 4.0, "Okay, let's move the budget review to Thursday.", ""),
            ("them", 0, 22.0, ARABIC_LINE, "With the book we start the third lesson today"),
        ],
        &[("them:0", "Farah Siddiqui")],
        None,
    );
    home.settings(true, false, "en");

    let modern = json!({VERSION_KEY: "2026-07-28", CAPABILITIES_KEY: {}});
    let requests = [
        json!({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
            "protocolVersion": "2025-11-25", "capabilities": {}, "clientInfo": {"name": "pipe-test", "version": "0"},
        }}),
        json!({"jsonrpc": "2.0", "method": "notifications/initialized"}),
        json!({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}),
        json!({"jsonrpc": "2.0", "id": "three", "method": "tools/call", "params": {
            "name": "search_meetings", "arguments": {"query": "كتاب"},
        }}),
        json!({"jsonrpc": "2.0", "id": 4, "method": "server/discover", "params": {"_meta": modern}}),
        json!({"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {
            "_meta": modern, "name": "get_transcript", "arguments": {"meeting_id": PLANNING_ID},
        }}),
    ];
    let mut sent = Vec::new();
    for req in &requests {
        sent.extend_from_slice(req.to_string().as_bytes());
        sent.extend_from_slice(b"\r\n");
    }
    sent.extend_from_slice(b"\xff\xfe{}\r\n");
    sent.extend_from_slice(br#"{"jsonrpc":"2.0","id":6,"method":"ping"}"#);
    sent.extend_from_slice(b"\r\n");

    let done = home.run(&["mcp"], Some(&sent));

    assert_eq!(done.status.code(), Some(0), "stderr: {}", String::from_utf8_lossy(&done.stderr));
    assert!(!done.stdout.contains(&b'\r'));
    assert!(done.stdout.ends_with(b"\n"));
    let text = String::from_utf8(done.stdout).unwrap();
    let replies: Vec<Value> = text.lines().map(|line| serde_json::from_str(line).unwrap()).collect();
    let ids: Vec<Value> = replies.iter().map(|r| r["id"].clone()).collect();
    assert_eq!(ids, vec![json!(1), json!(2), json!("three"), json!(4), json!(5), Value::Null, json!(6)]);
    for idx in [0, 1, 2, 3, 4, 6] {
        assert!(replies[idx].get("result").is_some(), "reply[{idx}]={}", replies[idx]);
    }
    assert_eq!(replies[5]["error"]["code"], -32700);
    assert!(text.contains("وبال**كتاب**"));
    assert!(text.contains(ARABIC_LINE));
    assert_eq!(
        collect_relative_files(&home.root),
        vec![format!("Meetings/{PLANNING}/transcript.json"), "Roaming/Skryb/config.json".to_owned()]
    );
}
