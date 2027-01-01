//! End-to-end HTTP and SSE contract tests across meetings, intelligence, translation, coach, models, setup, and UI parity.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::{self, File};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::os::windows::fs::OpenOptionsExt;
use std::os::windows::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::time::{Duration, SystemTime};

use serde_json::{Value, json};
use skryb_coach::{
    ChatMessage, CoachCoordinator, CoachProvider, CoachProviderError, CoachReply, CoachSettings, PassthroughCipher,
    SecretStore, SuggestionDraft, SummaryReply, TokenUsage, default_draft_path,
};
use skryb_download::testing::Server as DownloadServer;
use skryb_listen::flac::{FlacWriter, write_flac_f32};
use skryb_listen::resample::RATE;
use skryb_meetings::{MeetingDateTime, Segment, THUMBNAIL_JPG, Transcript, Translation as MeetingTranslation};
use skryb_translate::{
    CPU as TRANSLATE_CPU, Downloads as TranslateDownloads, Endpoint, HardwareKind as TranslateHardwareKind,
    HardwareProfile as TranslateHardware, InstallJob, Server as TranslateServer, ServerError, TranslationService,
    model_file as translate_model_file, runtime_exe as translate_runtime_exe,
};

use super::Api;
use crate::core::Core;
use crate::files::testing::Scratch;
use crate::history::testing::{dictation, session};
use crate::host::{LiveMeetingHandle, Microphone};
use crate::license::LicenseTerms;
use crate::models::testing::{amd_card, install};
use crate::models::{
    COHERE, COHERE_NANO, DEFAULT_MODEL, Engine, HardwareKind, HardwareProfile, LARGEST_MODEL, MODELS, SMALLEST_MODEL,
};
use crate::paths::Paths;
use crate::settings::OFFERED_LANGUAGES;
use crate::testing::TestHost;
use crate::time::Stamp;
use crate::unpoisoned;

const ALL_NATIVE_ENGINES: [Engine; 8] = [
    Engine::NativeParakeet,
    Engine::NativeQwen3Asr,
    Engine::NativeJaisAsr,
    Engine::NativeCohere,
    Engine::CpuParakeet,
    Engine::CpuQwen3Asr,
    Engine::CpuCohere,
    Engine::OpenvinoCohere,
];

struct ContractRig {
    core: Arc<Core>,
    host: Arc<TestHost>,
    api: Arc<Api>,
    home: Scratch,
}

struct EventWindow(BufReader<TcpStream>);

struct RawResponse {
    status: u16,
    headers: HashMap<String, String>,
    body: Vec<u8>,
}

impl Drop for ContractRig {
    fn drop(&mut self) {
        self.api.close();
    }
}

impl ContractRig {
    fn new(host: TestHost, first_run: bool, prepare: impl FnOnce(&Scratch, &Core)) -> Self {
        Self::with_hub(host, first_run, None, prepare)
    }

    fn with_hub(
        host: TestHost,
        first_run: bool,
        hub_url: Option<String>,
        prepare: impl FnOnce(&Scratch, &Core),
    ) -> Self {
        let home = Scratch::new();
        if !first_run {
            install(&home.join("models"), DEFAULT_MODEL);
            install(&home.join("models"), SMALLEST_MODEL);
        }
        let engines = if host.engines.is_empty() { ALL_NATIVE_ENGINES.to_vec() } else { host.engines.clone() };
        let core = Core::open(Paths::at(home.to_path_buf()), "1.2.3", Stamp::now(), &engines).unwrap();
        core.config.set("meetings.folder", home.join("meetings").to_string_lossy());
        prepare(&home, &core);
        let core = Arc::new(core);
        if !first_run {
            core.state.end_loading(false);
        }
        let hardware = if unpoisoned(&host.hardware).is_some() || unpoisoned(&host.hardware_profile).is_some() {
            unpoisoned(&host.hardware).clone()
        } else {
            Some(amd_card())
        };
        let host = Arc::new(TestHost { engines, hardware: hardware.into(), ..host });
        let api = match hub_url {
            Some(url) => Api::start_with(Arc::clone(&core), host.clone(), first_run, url).unwrap(),
            None => Api::start(Arc::clone(&core), host.clone(), first_run).unwrap(),
        };
        Self { core, host, api, home }
    }

    fn meetings_dir(&self) -> PathBuf {
        self.home.join("meetings")
    }

    fn raw(&self, method: &str, path: &str, extra_headers: &[(&str, &str)], body: &[u8], auth: bool) -> RawResponse {
        let mut conn = TcpStream::connect(("127.0.0.1", self.api.port())).unwrap();
        conn.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
        let mut head = format!("{method} {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n");
        if auth {
            head.push_str(&format!("Authorization: Bearer {}\r\n", self.api.token()));
        }
        for (name, value) in extra_headers {
            head.push_str(&format!("{name}: {value}\r\n"));
        }
        head.push_str(&format!("Content-Length: {}\r\n\r\n", body.len()));
        conn.write_all(head.as_bytes()).unwrap();
        conn.write_all(body).unwrap();
        let mut bytes = Vec::new();
        conn.read_to_end(&mut bytes).unwrap();
        let split = bytes.windows(4).position(|w| w == b"\r\n\r\n").expect("HTTP separator");
        let head_str = String::from_utf8_lossy(&bytes[..split]);
        let mut lines = head_str.lines();
        let status: u16 = lines.next().unwrap().split(' ').nth(1).unwrap().parse().unwrap();
        let mut headers = HashMap::new();
        for line in lines {
            if let Some((k, v)) = line.split_once(':') {
                headers.insert(k.trim().to_ascii_lowercase(), v.trim().to_owned());
            }
        }
        RawResponse { status, headers, body: bytes[split + 4..].to_vec() }
    }

    fn ask(&self, method: &str, path: &str, body: Option<&Value>) -> (u16, Value) {
        let encoded = body.map(|b| b.to_string().into_bytes()).unwrap_or_default();
        let resp = self.raw(method, path, &[], &encoded, true);
        let parsed = if resp.body.is_empty() { Value::Null } else { serde_json::from_slice(&resp.body).unwrap() };
        (resp.status, parsed)
    }

    fn get(&self, path: &str) -> Value {
        let (status, body) = self.ask("GET", path, None);
        assert_eq!(status, 200, "{path}: {body}");
        body
    }

    fn post(&self, path: &str, body: Value) -> (u16, Value) {
        self.ask("POST", path, Some(&body))
    }

    fn put_json(&self, path: &str, body: Value) -> (u16, Value) {
        self.ask("PUT", path, Some(&body))
    }

    fn delete(&self, path: &str) -> (u16, Value) {
        self.ask("DELETE", path, None)
    }

    fn window(&self) -> EventWindow {
        let mut conn = TcpStream::connect(("127.0.0.1", self.api.port())).unwrap();
        write!(conn, "GET /api/events?token={} HTTP/1.1\r\n\r\n", self.api.token()).unwrap();
        conn.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
        let mut win = EventWindow(BufReader::new(conn));
        assert_eq!(win.next().0, "app");
        win
    }

    fn write_meeting(&self, name: &str, lines: &[(&str, u32, f64, &str)]) -> PathBuf {
        let folder = self.meetings_dir().join(name);
        fs::create_dir_all(&folder).unwrap();
        let started = MeetingDateTime::parse_iso("2026-11-18T14:00:00").unwrap();
        let transcript = Transcript::new(folder.clone(), started, false);
        for &(track, speaker, start, text) in lines {
            transcript.add(track, Segment { start, end: start + 2.0, speaker }, text).unwrap();
        }
        folder
    }

    fn wait_for_call(&self, call: &str) {
        for _ in 0..400 {
            if self.host.calls().iter().any(|c| c == call) {
                return;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        panic!("expected call {call:?}, got {:?}", self.host.calls());
    }
}

impl EventWindow {
    fn next(&mut self) -> (String, Value) {
        let mut name = String::new();
        loop {
            let mut line = String::new();
            assert!(self.0.read_line(&mut line).unwrap() > 0, "event stream ended");
            if let Some(event) = line.strip_prefix("event: ") {
                event.trim().clone_into(&mut name);
            } else if let Some(data) = line.strip_prefix("data: ") {
                return (name, serde_json::from_str(data).unwrap());
            }
        }
    }

    fn event(&mut self, wanted: &str) -> Value {
        loop {
            let (name, data) = self.next();
            if name == wanted {
                return data;
            }
        }
    }
}

fn encode_segment(raw: &str) -> String {
    let mut out = String::new();
    for byte in raw.bytes() {
        if byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.' | b'~') {
            out.push(byte as char);
        } else {
            out.push_str(&format!("%{byte:02X}"));
        }
    }
    out
}

// Meetings (all 25 routes, Range WAV, query token auth, crash recovery, and SSE events).

#[test]
fn meetings_overview_live_start_stop_files_models_download_and_folder_open() {
    let rig = ContractRig::new(TestHost::default(), false, |_, _| ());
    rig.write_meeting("2026-11-18 14-00 Sync", &[("them", 0, 0.0, "Hello team."), ("me", 0, 3.0, "Ready.")]);

    let overview = rig.get("/api/meetings");
    assert_eq!(overview["recording"], false);
    assert_eq!(overview["folder"], rig.meetings_dir().to_string_lossy().as_ref());
    assert_eq!(overview["meetings"][0]["id"], "2026-11-18 14-00 Sync");
    assert!(overview["models"].as_array().unwrap().iter().any(|m| m["name"] == "nemotron-3-diarization"));

    assert_eq!(rig.get("/api/meetings/live"), json!({"meeting": null}));
    *unpoisoned(&rig.host.live_meeting) = Some(json!({"id": "live-1", "recording": true, "status": "Recording"}));
    assert_eq!(rig.get("/api/meetings/live")["meeting"]["id"], "live-1");

    assert_eq!(rig.post("/api/meetings/start", json!({})).0, 202);
    assert_eq!(rig.get("/api/app")["meeting_recording"], true);
    assert_eq!(rig.post("/api/meetings/stop", json!({})).0, 202);
    rig.wait_for_call("stop meeting");

    *unpoisoned(&rig.host.start_meeting_error) = Some("Download the meeting models first.".into());
    let (status, err) = rig.post("/api/meetings/start", json!({}));
    assert_eq!((status, err["error"].as_str().unwrap()), (400, "Download the meeting models first."));

    // File transcription validates existence and language.
    let media = rig.home.join("clip.mp4");
    fs::write(&media, b"fake-media").unwrap();
    let (bad_lang, err) = rig.post("/api/meetings/files", json!({"path": media, "language": "fr"}));
    assert_eq!((bad_lang, err["error"].as_str().unwrap()), (400, "Pick English, Urdu or Arabic for the file."));
    let (missing_file, _) =
        rig.post("/api/meetings/files", json!({"path": rig.home.join("gone.mp4"), "language": "en"}));
    assert_eq!(missing_file, 400);
    assert_eq!(rig.post("/api/meetings/files", json!({"path": media, "language": "ur"})).0, 202);
    assert!(rig.host.calls().iter().any(|c| c == "transcribe file clip.mp4 [ur]"));

    assert_eq!(rig.post("/api/meetings/folder/open", json!({})).0, 204);
    assert!(rig.host.calls().iter().any(|c| c == &format!("open {}", rig.meetings_dir().display())));

    // Models download endpoint enqueues missing meeting models.
    let server = DownloadServer::start();
    let dl_rig = ContractRig::with_hub(TestHost::default(), false, Some(server.address()), |_, _| ());
    assert_eq!(dl_rig.post("/api/meetings/models/download", json!({})).0, 202);
}

#[test]
fn meeting_transcript_read_text_export_formats_speaker_rename_and_open() {
    let rig = ContractRig::new(TestHost::default(), false, |_, _| ());
    let name = "2026-11-18 14-00 Harbor plans";
    let folder = rig.write_meeting(name, &[("them", 0, 0.0, "Hi there."), ("them", 1, 4.0, "Hello.")]);
    let enc = encode_segment(name);

    let transcript = rig.get(&format!("/api/meetings/{enc}"));
    assert_eq!(transcript["entries"].as_array().unwrap().len(), 2);
    assert_eq!(transcript["names"]["them:1"], "Speaker 2");

    let mut win = rig.window();
    let long_name = "A".repeat(75);
    assert_eq!(rig.post(&format!("/api/meetings/{enc}/rename"), json!({"key": "them:1", "name": long_name})).0, 204);
    let event = win.event("meeting");
    assert_eq!(event["type"], "names");
    assert_eq!(event["id"], name);
    assert_eq!(event["names"]["them:1"].as_str().unwrap().chars().count(), 60);

    let (bad_key, _) = rig.post(&format!("/api/meetings/{enc}/rename"), json!({"key": "bad", "name": "Sam"}));
    assert_eq!(bad_key, 400);

    let text = rig.get(&format!("/api/meetings/{enc}/text"));
    assert!(text["text"].as_str().unwrap().contains("Hi there."));

    for ext in ["txt", "md", "srt", "vtt", "json"] {
        let out = rig.home.join(format!("export.{ext}"));
        assert_eq!(rig.post(&format!("/api/meetings/{enc}/export"), json!({"path": out})).0, 204);
        assert!(fs::read_to_string(&out).unwrap().contains("Hi there."));
    }
    let (bad_ext, err) = rig.post(&format!("/api/meetings/{enc}/export"), json!({"path": rig.home.join("export.pdf")}));
    assert_eq!((bad_ext, err["error"].as_str().unwrap()), (400, "Save it as a .txt, .md, .srt or .vtt file."));

    assert_eq!(rig.post(&format!("/api/meetings/{enc}/open"), json!({})).0, 204);
    assert!(rig.host.calls().iter().any(|c| c == &format!("open {}", folder.display())));
}

#[test]
fn meeting_all_eight_manual_corrections_undo_and_recording_conflict() {
    let rig = ContractRig::new(TestHost::default(), false, |_, _| ());
    let name = "2026-11-18 15-00 Review";
    rig.write_meeting(
        name,
        &[
            ("them", 0, 0.0, "Alpha beta gamma."),
            ("them", 1, 3.0, "Second line beta."),
            ("me", 0, 7.0, "Third line here."),
        ],
    );
    let enc = encode_segment(name);

    // 1. Edit line text
    let (status, edited) = rig.post(&format!("/api/meetings/{enc}/lines/0/text"), json!({"text": "Alpha updated."}));
    assert_eq!((status, edited["entries"][0]["text"].as_str().unwrap()), (200, "Alpha updated."));
    assert_eq!(edited["entries"][0]["edited"], true);
    assert_eq!(edited["entries"][0]["heard"], "Alpha beta gamma.");

    // 2. Revert line text
    let (status, reverted) = rig.post(&format!("/api/meetings/{enc}/lines/0/revert"), json!({}));
    assert_eq!((status, reverted["entries"][0]["text"].as_str().unwrap()), (200, "Alpha beta gamma."));
    assert_eq!(reverted["entries"][0]["edited"], false);

    // 3. Move speaker to "new"
    let (status, moved) = rig.post(&format!("/api/meetings/{enc}/lines/0/speaker"), json!({"key": "new"}));
    assert_eq!(status, 200);
    assert_eq!(moved["entries"][0]["key"], "them:2");

    // 4. Replace across lines
    let (status, replaced) =
        rig.post(&format!("/api/meetings/{enc}/replace"), json!({"find": "beta", "replace": "delta"}));
    assert_eq!((status, replaced["changed"].as_u64().unwrap()), (200, 2));

    // 5. Merge speakers
    let (status, merged) =
        rig.post(&format!("/api/meetings/{enc}/speakers/merge"), json!({"from": "them:2", "into": "them:1"}));
    assert_eq!(status, 200);
    assert_eq!(merged["entries"][0]["key"], "them:1");

    // 6. Join line 1 into line 0
    let (status, joined) = rig.post(&format!("/api/meetings/{enc}/lines/1/join"), json!({}));
    assert_eq!((status, joined["entries"].as_array().unwrap().len()), (200, 2));

    // 7. Delete remaining line 2
    let (status, deleted) = rig.delete(&format!("/api/meetings/{enc}/lines/2"));
    assert_eq!((status, deleted["entries"].as_array().unwrap().len()), (200, 1));

    // 8. Undo restores deleted line
    let (status, undone) = rig.post(&format!("/api/meetings/{enc}/undo"), json!({}));
    assert_eq!((status, undone["entries"].as_array().unwrap().len()), (200, 2));

    // Invalid entry id returns 404
    assert_eq!(rig.delete(&format!("/api/meetings/{enc}/lines/notanumber")).0, 404);

    // Active recording refuses edits with 409
    let live_folder = rig.meetings_dir().join("2026-11-18 16-00 Live");
    fs::create_dir_all(&live_folder).unwrap();
    let live_transcript =
        Transcript::new(live_folder.clone(), MeetingDateTime::parse_iso("2026-11-18T16:00:00").unwrap(), true);
    live_transcript.add("them", Segment { start: 0.0, end: 2.0, speaker: 0 }, "Live line.").unwrap();
    unpoisoned(&rig.host.live_sessions).insert(
        "2026-11-18 16-00 Live".into(),
        LiveMeetingHandle { folder: live_folder, transcript: live_transcript, is_recording: true },
    );
    let live_enc = encode_segment("2026-11-18 16-00 Live");
    let (conflict, err) = rig.post(&format!("/api/meetings/{live_enc}/lines/0/text"), json!({"text": "No."}));
    assert_eq!(conflict, 409);
    assert!(err["error"].as_str().unwrap().contains("Stop it first"));
}

#[test]
fn meeting_rename_deferred_while_recording_and_immediate_when_saved_and_delete_to_recycle() {
    let bin = Scratch::new();
    let rig =
        ContractRig::new(TestHost { recycle_dir: Some(bin.to_path_buf()), ..TestHost::default() }, false, |_, _| ());
    let name = "2026-11-18 17-00 Standup";
    rig.write_meeting(name, &[("them", 0, 0.0, "Hello.")]);
    let enc = encode_segment(name);

    // Immediate rename on saved meeting keeps leading date stamp.
    let (status, renamed) = rig.post(&format!("/api/meetings/{enc}/name"), json!({"name": "Sprint Planning"}));
    assert_eq!((status, renamed["id"].as_str().unwrap()), (200, "2026-11-18 17-00 Sprint Planning"));
    assert!(rig.meetings_dir().join("2026-11-18 17-00 Sprint Planning").is_dir());

    // A terminal that was opened in the folder holds it: Windows refuses to rename the folder a program runs in.
    let open_in_it = rig.meetings_dir().join("2026-11-18 17-00 Sprint Planning");
    let mut terminal = Command::new("cmd.exe")
        .args(["/d", "/q"])
        .current_dir(&open_in_it)
        .creation_flags(0x0800_0000) // no window
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    // It holds the folder once it has greeted, not yet when it was started.
    BufReader::new(terminal.stdout.take().unwrap()).read_line(&mut String::new()).unwrap();
    let at = format!("/api/meetings/{}/name", encode_segment("2026-11-18 17-00 Sprint Planning"));
    let refused = rig.post(&at, json!({"name": "Retro"}));
    drop(terminal.stdin.take());
    terminal.wait().unwrap();
    let why = "Couldn't rename this meeting. Another program is using the file. Close that program, then try again.";
    assert_eq!(refused, (400, json!({"error": why})));
    assert!(open_in_it.is_dir());

    // Delete moves meeting folder into recycle bin hook.
    let new_enc = encode_segment("2026-11-18 17-00 Sprint Planning");
    assert_eq!(rig.delete(&format!("/api/meetings/{new_enc}")).0, 204);
    assert!(!rig.meetings_dir().join("2026-11-18 17-00 Sprint Planning").exists());
    assert!(bin.join("2026-11-18 17-00 Sprint Planning").is_dir());

    // Deferred rename while recording returns {id, later: true}.
    let live_id = "2026-11-18 18-00 Active";
    let live_folder = rig.meetings_dir().join(live_id);
    fs::create_dir_all(&live_folder).unwrap();
    let live_transcript =
        Transcript::new(live_folder.clone(), MeetingDateTime::parse_iso("2026-11-18T18:00:00").unwrap(), true);
    unpoisoned(&rig.host.live_sessions).insert(
        live_id.into(),
        LiveMeetingHandle { folder: live_folder, transcript: live_transcript, is_recording: true },
    );
    let (status, body) = rig.post(&format!("/api/meetings/{}/name", encode_segment(live_id)), json!({"name": "Later"}));
    assert_eq!((status, body), (200, json!({"id": live_id, "later": true})));
    assert_eq!(unpoisoned(&rig.host.deferred_meeting_names).get(live_id).map(String::as_str), Some("Later"));
}

#[test]
fn meeting_audio_wav_range_streaming_200_206_416_409_and_query_token_auth() {
    let rig = ContractRig::new(TestHost::default(), false, |_, _| ());
    let name = "2026-11-18 19-00 Audio";
    let folder = rig.write_meeting(name, &[("them", 0, 0.0, "Sound check.")]);
    write_flac_f32(&folder.join("them.flac"), &vec![0.25f32; RATE as usize], RATE).unwrap();
    write_flac_f32(&folder.join("me.flac"), &vec![0.10f32; RATE as usize], RATE).unwrap();
    let enc = encode_segment(name);
    let expected_size = 44 + 2 * RATE as usize;

    // 200 full WAV via ?token= (no Authorization header, as <audio> sends)
    let full = rig.raw("GET", &format!("/api/meetings/{enc}/audio.wav?token={}", rig.api.token()), &[], &[], false);
    assert_eq!(full.status, 200);
    assert_eq!(full.headers.get("content-type").map(String::as_str), Some("audio/wav"));
    assert_eq!(full.headers.get("accept-ranges").map(String::as_str), Some("bytes"));
    assert_eq!(full.body.len(), expected_size);
    assert_eq!(&full.body[0..4], b"RIFF");

    // 206 Partial Content matching exact slice of full WAV
    let partial = rig.raw(
        "GET",
        &format!("/api/meetings/{enc}/audio.wav?token={}", rig.api.token()),
        &[("Range", "bytes=0-127")],
        &[],
        false,
    );
    assert_eq!(partial.status, 206);
    assert_eq!(
        partial.headers.get("content-range").map(String::as_str),
        Some(&*format!("bytes 0-127/{expected_size}"))
    );
    assert_eq!(partial.body, full.body[0..=127]);

    // 416 Range Not Satisfiable
    let oob = rig.raw(
        "GET",
        &format!("/api/meetings/{enc}/audio.wav?token={}", rig.api.token()),
        &[("Range", "bytes=9999999-")],
        &[],
        false,
    );
    assert_eq!(oob.status, 416);
    assert_eq!(oob.headers.get("content-range").map(String::as_str), Some(&*format!("bytes */{expected_size}")));

    // Wrong ?token= returns 401
    let denied = rig.raw("GET", &format!("/api/meetings/{enc}/audio.wav?token=wrong"), &[], &[], false);
    assert_eq!(denied.status, 401);

    // 409 while recording
    let transcript = Transcript::load(&folder).unwrap();
    unpoisoned(&rig.host.live_sessions)
        .insert(name.into(), LiveMeetingHandle { folder, transcript, is_recording: true });
    let busy = rig.raw("GET", &format!("/api/meetings/{enc}/audio.wav?token={}", rig.api.token()), &[], &[], false);
    assert_eq!(busy.status, 409);
}

#[test]
fn meeting_thumbnail_serves_jpeg_with_query_token_and_rejects_missing_or_traversal() {
    let rig = ContractRig::new(TestHost::default(), false, |_, _| ());
    let name = "2026-11-18 20-00 Video";
    let folder = rig.write_meeting(name, &[("them", 0, 0.0, "Clip.")]);
    let enc = encode_segment(name);

    let missing = rig.raw("GET", &format!("/api/meetings/{enc}/thumbnail?token={}", rig.api.token()), &[], &[], false);
    assert_eq!(missing.status, 404);

    let jpeg = b"\xFF\xD8\xFF\xE0fakejpeg\xFF\xD9";
    fs::write(folder.join(THUMBNAIL_JPG), jpeg).unwrap();
    let ok = rig.raw("GET", &format!("/api/meetings/{enc}/thumbnail?token={}", rig.api.token()), &[], &[], false);
    assert_eq!(ok.status, 200);
    assert_eq!(ok.headers.get("content-type").map(String::as_str), Some("image/jpeg"));
    assert_eq!(ok.body, jpeg);

    let traversal =
        rig.raw("GET", &format!("/api/meetings/..%2Fsecret/thumbnail?token={}", rig.api.token()), &[], &[], false);
    assert_eq!(traversal.status, 404);
}

#[test]
fn meeting_crashed_journal_finishes_on_open_and_publishes_saved_event() {
    let rig = ContractRig::new(TestHost::default(), false, |_, _| ());
    let name = "2026-11-18 21-00 Crashed";
    let folder = rig.meetings_dir().join(name);
    fs::create_dir_all(&folder).unwrap();
    // Simulate a live meeting that crashed with an active journal and an unclosed FLAC file.
    let transcript = Transcript::new(folder.clone(), MeetingDateTime::parse_iso("2026-11-18T21:00:00").unwrap(), true);
    transcript.add("them", Segment { start: 0.0, end: 1.5, speaker: 0 }, "Before crash.").unwrap();
    drop(transcript);
    // It crashed before this app was started.
    let journal = File::options().append(true).open(folder.join("transcript.jsonl")).unwrap();
    journal.set_modified(SystemTime::now() - Duration::from_secs(60)).unwrap();
    let mut writer = FlacWriter::create(&folder.join("them.flac"), RATE).unwrap();
    writer.write_f32(&vec![0.2f32; 3 * RATE as usize]).unwrap();
    writer.flush().unwrap();
    drop(writer);

    let mut win = rig.window();
    let view = rig.get(&format!("/api/meetings/{}", encode_segment(name)));
    assert_eq!(view["entries"][0]["text"], "Before crash.");
    assert!(!folder.join("transcript.jsonl").exists());
    assert!(view["seconds"].as_f64().unwrap() >= 2.0);
    let saved = win.event("meeting");
    assert_eq!(saved, json!({"type": "saved", "id": name}));
}

/// Not a test by itself: the other program of the next one. It has a track open the way Python's recorder has.
#[test]
fn other_program_that_records() {
    let Some(track) = std::env::var_os("SKRYB_TEST_RECORDS") else { return };
    let _open = File::options().write(true).share_mode(1 | 2).open(track).unwrap(); // others may read and write
    println!("\nrecording");
    let _ = std::io::stdin().read_line(&mut String::new());
}

struct OtherProgram(Child);

impl OtherProgram {
    fn records(track: &Path) -> Self {
        let mut child = Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "api::contract_tests::other_program_that_records", "--nocapture"])
            .env("SKRYB_TEST_RECORDS", track)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .creation_flags(0x0800_0000) // no window
            .spawn()
            .unwrap();
        let said = BufReader::new(child.stdout.take().unwrap());
        let other = Self(child);
        let (tell, hear) = mpsc::channel();
        std::thread::spawn(move || said.lines().map_while(Result::ok).try_for_each(|line| tell.send(line)));
        while hear.recv_timeout(Duration::from_secs(5)).expect("the other program didn't start") != "recording" {}
        other
    }
}

impl Drop for OtherProgram {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

#[test]
fn meeting_that_another_program_records_is_shown_but_never_written_to() {
    let rig = ContractRig::new(TestHost::default(), false, |_, _| ());
    *unpoisoned(&rig.host.meeting_english) = Some(Arc::new(|line, done| {
        done(MeetingTranslation { english: format!("EN: {line}"), words: Vec::new() });
    }));
    let folder = rig.meetings_dir().join("2026-11-18 21-30 Theirs");
    let (journal, them) = (folder.join("transcript.jsonl"), folder.join("them.flac"));
    fs::create_dir_all(&folder).unwrap();
    let transcript = Transcript::new(folder.clone(), MeetingDateTime::parse_iso("2026-11-18T21:30:00").unwrap(), true);
    transcript.add("them", Segment { start: 0.0, end: 2.0, speaker: 0 }, "وين المفاتيح؟").unwrap();
    transcript.add("them", Segment { start: 5.0, end: 7.0, speaker: 0 }, "Second line.").unwrap();
    drop(transcript);
    let mut writer = FlacWriter::create(&them, RATE).unwrap();
    writer.write_f32(&vec![0.2f32; 3 * RATE as usize]).unwrap();
    let without_length = fs::read(&them).unwrap();
    drop(writer);
    fs::write(&them, without_length).unwrap();

    let files = || -> BTreeMap<PathBuf, Vec<u8>> {
        fs::read_dir(&folder)
            .unwrap()
            .map(|file| file.unwrap().path())
            .map(|path| (path.clone(), fs::read(path).unwrap()))
            .collect()
    };
    let at = |what: &str| format!("/api/meetings/2026-11-18%2021-30%20Theirs{what}");
    let lines = || rig.get(&at(""))["entries"].as_array().unwrap().len();

    let other = OtherProgram::records(&them);
    let before = files();
    assert_eq!(rig.get("/api/meetings")["meetings"][0]["lines"], 2);
    assert_eq!(lines(), 2);
    assert!(rig.get(&at("/text"))["text"].as_str().unwrap().contains("Second line."));
    for (method, what, body) in [
        ("GET", "/audio.wav", json!({})),
        ("POST", "/lines/1/text", json!({"text": "Changed."})),
        ("POST", "/lines/1/revert", json!({})),
        ("DELETE", "/lines/1", json!({})),
        ("POST", "/lines/1/speaker", json!({"key": "me:0"})),
        ("POST", "/lines/1/join", json!({})),
        ("POST", "/replace", json!({"find": "line", "replace": "row"})),
        ("POST", "/speakers/merge", json!({"from": "them:0", "into": "me:0"})),
        ("POST", "/undo", json!({})),
        ("POST", "/rename", json!({"key": "them:0", "name": "Omar"})),
        ("POST", "/english", json!({})),
        ("PUT", "/notes", json!({"text": "Mine."})),
        ("PUT", "/coach/brief", json!({"context": "Mine.", "points": []})),
        ("POST", "/coach/summary", json!({})),
        ("POST", "/name", json!({"name": "Mine"})),
        ("DELETE", "", json!({})),
    ] {
        let (status, answer) = rig.ask(method, &at(what), Some(&body));
        assert_eq!(status, 409, "{method} {what}: {answer}");
        assert!(answer["error"].as_str().unwrap().starts_with("Another Skryb"), "{method} {what}: {answer}");
    }
    assert!(files() == before, "something was written");

    // A line that comes meanwhile shows. The sound of a file ends long before its lines, so the journal counts too.
    let third = r#"{"id": 2, "track": "them", "speaker": 0, "start": 10.0, "end": 12.0, "text": "Third line."}"#;
    fs::write(&journal, [&before[&journal][..], b"\n", third.as_bytes()].concat()).unwrap();
    assert_eq!(lines(), 3);
    drop(other);
    assert_eq!(lines(), 3);
    assert_eq!(rig.post(&at("/lines/1/text"), json!({"text": "Changed."})).0, 409);
    assert!(journal.is_file());

    // The other program is gone for good: the meeting is completed, and can be changed.
    let last_line = File::options().append(true).open(&journal).unwrap();
    last_line.set_modified(SystemTime::now() - Duration::from_secs(3600)).unwrap();
    drop(last_line);
    assert_eq!(lines(), 3);
    assert!(!journal.exists());
    let saved: Value = serde_json::from_slice(&fs::read(folder.join("transcript.json")).unwrap()).unwrap();
    assert!(saved["seconds"].as_f64().unwrap() > 2.5, "{saved}");
    assert_eq!(rig.post(&at("/lines/1/text"), json!({"text": "Changed."})).0, 200);
    assert_eq!(rig.raw("GET", &at("/audio.wav"), &[], &[], true).status, 200);
}

#[test]
fn renamed_meeting_keeps_its_undo_steps_and_the_english_on_its_way() {
    let rig = ContractRig::new(TestHost::default(), false, |_, _| ());
    rig.write_meeting("2026-11-18 22-30", &[("them", 0, 0.0, "وين المفاتيح؟"), ("them", 1, 5.0, "بكرة نروح السوق")]);
    type Waiting = Vec<(String, Box<dyn FnOnce(MeetingTranslation) + Send>)>;
    let waiting = Arc::new(Mutex::new(Waiting::new()));
    let sink = Arc::clone(&waiting);
    *unpoisoned(&rig.host.meeting_english) = Some(Arc::new(move |line, done| unpoisoned(&sink).push((line, done))));

    let old = "/api/meetings/2026-11-18%2022-30";
    assert_eq!(rig.post(&format!("{old}/english"), json!({})), (200, json!({"lines": 2})));
    assert_eq!(rig.post(&format!("{old}/lines/0/text"), json!({"text": "Where are the keys?"})).0, 200);
    let (status, renamed) = rig.post(&format!("{old}/name"), json!({"name": "Market"}));
    assert_eq!((status, &renamed["id"]), (200, &json!("2026-11-18 22-30 Market")));

    let mut win = rig.window();
    for (line, done) in std::mem::take(&mut *unpoisoned(&waiting)) {
        done(MeetingTranslation { english: format!("EN: {line}"), words: Vec::new() });
    }
    let event = win.event("meeting");
    assert_eq!((&event["id"], &event["entry"]["english"]), (&renamed["id"], &json!("EN: بكرة نروح السوق")));
    let new = format!("{old}%20Market");
    let view = rig.get(&new);
    assert_eq!((&view["entries"][0]["text"], &view["undoable"]), (&json!("Where are the keys?"), &json!(1)));
    let (status, view) = rig.post(&format!("{new}/undo"), json!({}));
    assert_eq!((status, &view["entries"][0]["text"]), (200, &json!("وين المفاتيح؟")));
    assert_eq!(view["entries"][1]["english"], "EN: بكرة نروح السوق");
}

#[test]
fn meeting_english_request_refuses_when_off_and_annotates_arabic_lines() {
    let rig = ContractRig::new(TestHost::default(), false, |_, _| ());
    let name = "2026-11-18 22-00 Souq";
    rig.write_meeting(name, &[("them", 0, 0.0, "وين المفاتيح؟"), ("me", 0, 3.0, "In the car.")]);
    let enc = encode_segment(name);

    let (status, err) = rig.post(&format!("/api/meetings/{enc}/english"), json!({}));
    assert_eq!(status, 409);
    assert!(err["error"].as_str().unwrap().contains("Show English"));

    *unpoisoned(&rig.host.meeting_english) = Some(Arc::new(|line, done| {
        done(MeetingTranslation { english: format!("EN: {line}"), words: vec![("وين".into(), "where".into())] });
    }));
    let mut win = rig.window();
    let (status, body) = rig.post(&format!("/api/meetings/{enc}/english"), json!({}));
    assert_eq!((status, body), (200, json!({"lines": 1})));
    let entry_event = win.event("meeting");
    assert_eq!(entry_event["type"], "entry");
    assert_eq!(entry_event["id"], name);
    assert_eq!(entry_event["entry"]["english"], "EN: وين المفاتيح؟");
    // Second call finds zero untranslated Arabic lines left.
    assert_eq!(rig.post(&format!("/api/meetings/{enc}/english"), json!({})), (200, json!({"lines": 0})));
}

// Intelligence and Agents (all 5 routes).

#[test]
fn meeting_search_returns_snippets_respects_limits_and_refuses_bad_limit() {
    let rig = ContractRig::new(TestHost::default(), false, |_, _| ());
    rig.write_meeting(
        "2026-11-18 14-00 Planning",
        &[
            ("them", 0, 0.0, "Roadmap item one."),
            ("them", 0, 5.0, "Roadmap item two."),
            ("them", 0, 10.0, "Roadmap item three."),
        ],
    );

    let found = rig.get("/api/meeting-search?q=roadmap&limit=2");
    assert_eq!(found["hits"].as_array().unwrap().len(), 2);
    assert_eq!(found["more"], true);
    assert_eq!(found["hits"][0]["meeting"], "2026-11-18 14-00 Planning");
    assert!(found["hits"][0]["snippet"].as_str().unwrap().contains('\u{0002}'));
    assert_eq!(rig.get("/api/meeting-search?q="), json!({"hits": [], "more": false}));

    let (status, err) = rig.ask("GET", "/api/meeting-search?q=roadmap&limit=lots", None);
    assert_eq!((status, err["error"].as_str().unwrap()), (400, "The number of hits must be a whole number."));
}

#[test]
fn meeting_notes_and_summary_work_for_saved_and_live_meetings_and_enforce_size_limit() {
    let rig = ContractRig::new(TestHost::default(), false, |_, _| ());
    let saved = "2026-11-18 14-00 Notes";
    let folder = rig.write_meeting(saved, &[("them", 0, 0.0, "Budget talk.")]);
    let enc = encode_segment(saved);

    assert_eq!(rig.get(&format!("/api/meetings/{enc}/notes")), json!({"text": ""}));
    let notes = "[00:01:30] Follow up on pricing.\n";
    assert_eq!(rig.put_json(&format!("/api/meetings/{enc}/notes"), json!({"text": notes})).0, 204);
    assert_eq!(rig.get(&format!("/api/meetings/{enc}/notes")), json!({"text": notes}));
    // Saved notes are searchable through meeting-search.
    let search = rig.get("/api/meeting-search?q=pricing");
    assert_eq!(search["hits"][0]["field"], "note");
    assert_eq!(search["hits"][0]["start"], 90.0);

    // Notes > 1 MB are refused without overwriting existing notes.
    let huge = "x".repeat(1024 * 1024 + 1);
    let (status, err) = rig.put_json(&format!("/api/meetings/{enc}/notes"), json!({"text": huge}));
    assert_eq!((status, err["error"].as_str().unwrap()), (400, "Notes can't be longer than 1 MB."));
    assert_eq!(rig.get(&format!("/api/meetings/{enc}/notes")), json!({"text": notes}));

    // Summary reads summary.md.
    assert_eq!(rig.get(&format!("/api/meetings/{enc}/summary")), json!({"text": ""}));
    fs::write(folder.join("summary.md"), "# Summary\n\n- Agreed.\n").unwrap();
    assert_eq!(rig.get(&format!("/api/meetings/{enc}/summary")), json!({"text": "# Summary\n\n- Agreed.\n"}));

    // Notes also work on a live meeting before its transcript is saved.
    let live_id = "2026-11-18 15-00 Live";
    let live_folder = rig.home.join("live").join(live_id);
    fs::create_dir_all(&live_folder).unwrap();
    let live_transcript =
        Transcript::new(live_folder.clone(), MeetingDateTime::parse_iso("2026-11-18T15:00:00").unwrap(), true);
    unpoisoned(&rig.host.live_sessions).insert(
        live_id.into(),
        LiveMeetingHandle { folder: live_folder.clone(), transcript: live_transcript, is_recording: true },
    );
    let live_enc = encode_segment(live_id);
    assert_eq!(rig.put_json(&format!("/api/meetings/{live_enc}/notes"), json!({"text": "Live note"})).0, 204);
    assert_eq!(rig.get(&format!("/api/meetings/{live_enc}/notes")), json!({"text": "Live note"}));
    assert!(live_folder.join("notes.md").is_file());
}

#[test]
fn agent_setup_points_to_skryb_cli_exe_with_mcp_config() {
    let cli = std::env::current_exe().unwrap().with_file_name("skryb-cli.exe");
    let rig = ContractRig::new(TestHost::default(), false, |_, _| ());
    let setup = rig.get("/api/agents/setup");
    assert_eq!(setup["command"], cli.to_string_lossy().as_ref());
    assert_eq!(setup["args"], json!(["mcp"]));
    assert_eq!(setup["command_line"], format!("\"{}\" mcp", cli.display()));
    let parsed: Value = serde_json::from_str(setup["config_json"].as_str().unwrap()).unwrap();
    assert_eq!(parsed["mcpServers"]["skryb"], json!({"command": cli.to_string_lossy(), "args": ["mcp"]}));
}

// Translation (all 3 routes and show_english save trigger).

struct MockTranslateDownloads {
    enqueued: Mutex<Vec<String>>,
}

impl TranslateDownloads for MockTranslateDownloads {
    fn enqueue(&self, job: InstallJob) {
        unpoisoned(&self.enqueued).push(job.job_id.to_owned());
    }
    fn others_to_come(&self, _job_id: &str) -> u64 {
        0
    }
}

struct MockLlamaServer {
    endpoint: Endpoint,
}

impl TranslateServer for MockLlamaServer {
    fn endpoint(&self) -> Result<Endpoint, ServerError> {
        Ok(self.endpoint.clone())
    }
    fn stop(&self) {}
}

fn spawn_fake_chat_server() -> (String, Arc<AtomicBool>) {
    let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
    let addr = listener.local_addr().unwrap();
    let stop = Arc::new(AtomicBool::new(false));
    let stop_flag = Arc::clone(&stop);
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            if stop_flag.load(Ordering::Acquire) {
                break;
            }
            let Ok(mut stream) = stream else { continue };
            let mut reader = BufReader::new(stream.try_clone().unwrap());
            let mut content_len = 0usize;
            loop {
                let mut line = String::new();
                if reader.read_line(&mut line).unwrap_or(0) == 0 || line == "\r\n" {
                    break;
                }
                if let Some((k, v)) = line.split_once(':')
                    && k.eq_ignore_ascii_case("content-length")
                {
                    content_len = v.trim().parse().unwrap_or(0);
                }
            }
            let mut body_bytes = vec![0u8; content_len];
            let _ = reader.read_exact(&mut body_bytes);
            let req = String::from_utf8_lossy(&body_bytes);
            let is_gloss = req.contains("Gloss this spoken Arabic");
            let content = if is_gloss { r#"[{"w":"مرحبا","g":"hello"}]"# } else { "Hello" };
            let payload = json!({"choices": [{"finish_reason": "stop", "message": {"content": content}}]}).to_string();
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
                payload.len()
            );
            let _ = stream.write_all(resp.as_bytes());
        }
    });
    (format!("http://127.0.0.1:{}", addr.port()), stop)
}

#[test]
fn translation_routes_report_status_download_and_translate_with_live_service() {
    let (base_url, stop) = spawn_fake_chat_server();
    let downloads = Arc::new(MockTranslateDownloads { enqueued: Mutex::default() });
    let rig = ContractRig::new(TestHost::default(), false, |_, _| ());
    let models_dir = rig.core.paths.models();
    let mut cpu_path = TRANSLATE_CPU.clone();
    cpu_path.model.size = 4;
    let service_path = cpu_path.clone();
    let endpoint = Endpoint { base_url: base_url.clone(), api_key: "test".into() };
    let service = Arc::new(
        TranslationService::builder(
            models_dir.clone(),
            rig.home.join("llama.log"),
            || TranslateHardware { kind: TranslateHardwareKind::Cpu, device_name: String::new(), npu: None },
            downloads.clone(),
        )
        .with_path_resolver(move |_| service_path.clone())
        .with_server(Box::new(move |_, _| Box::new(MockLlamaServer { endpoint: endpoint.clone() })))
        .build(),
    );
    *unpoisoned(&rig.host.translation_service) = Some(Arc::clone(&service));

    let status = rig.get("/api/translation");
    assert_eq!((&status["name"], &status["installed"]), (&json!("translation"), &json!(false)));

    // Download & translate refused while Show English is off.
    assert_eq!(rig.post("/api/translation/download", json!({})).0, 409);
    assert_eq!(rig.post("/api/translation", json!({"text": "مرحبا"})).0, 409);
    assert_eq!(rig.post("/api/translation", json!({})).0, 400);

    // Enable Show English: download succeeds (202), translate still 409 until installed.
    rig.core.config.set("translation.show_english", true);
    assert_eq!(rig.post("/api/translation/download", json!({})).0, 202);
    assert_eq!(unpoisoned(&downloads.enqueued).as_slice(), ["translation"]);
    assert_eq!(rig.post("/api/translation", json!({"text": "مرحبا"})).0, 409);

    // Install fake runtime + GGUF model, then translate succeeds with 200.
    let exe = translate_runtime_exe(&models_dir, &cpu_path);
    fs::create_dir_all(exe.parent().unwrap()).unwrap();
    fs::write(&exe, b"MZ").unwrap();
    let model = translate_model_file(&models_dir, &cpu_path.model);
    fs::create_dir_all(model.parent().unwrap()).unwrap();
    fs::write(&model, b"GGUF").unwrap();
    let refs =
        models_dir.join(format!("models--{}", cpu_path.model.repo_id.replace('/', "--"))).join("refs").join("main");
    fs::create_dir_all(refs.parent().unwrap()).unwrap();
    fs::write(refs, cpu_path.model.revision.as_ref()).unwrap();

    assert_eq!(rig.get("/api/translation")["installed"], true);
    let (code, translated) = rig.post("/api/translation", json!({"text": "Hello\nمرحبا"}));
    assert_eq!(code, 200, "{translated}");
    assert_eq!(translated["lines"][0], Value::Null);
    assert_eq!(translated["lines"][1]["english"], "Hello");

    stop.store(true, Ordering::Release);
    let _ = TcpStream::connect(base_url.trim_start_matches("http://"));
}

#[test]
fn translation_routes_without_service_and_turning_on_show_english_triggers_install() {
    let rig = ContractRig::new(TestHost::default(), false, |_, _| ());
    assert_eq!(rig.get("/api/translation")["label"], "Jais-3 3.7B");
    assert_eq!(rig.post("/api/translation/download", json!({})).0, 409);

    let mut settings = rig.get("/api/settings");
    settings["show_english"] = json!(true);
    let (status, _) = rig.put_json("/api/settings", settings);
    assert_eq!(status, 200);
    assert!(rig.host.calls().iter().any(|c| c == "install translation"));

    assert_eq!(rig.post("/api/translation/download", json!({})).0, 202);
    // Publishing an external download event surfaces on GET /api/translation.
    rig.api.publish_download(&json!({
        "name": "translation",
        "state": "downloading",
        "bytes_done": 500,
        "bytes_total": 1000,
        "minutes_left": 1,
        "silent": false,
        "error": "",
    }));
    assert_eq!(rig.get("/api/translation")["download"]["state"], "downloading");
}

// Coach (all 14 routes and all 4 SSE event types).

struct FakeCoachProvider;

impl CoachProvider for FakeCoachProvider {
    fn check(
        &self,
        _system_prompt: &str,
        _messages: &[ChatMessage],
        _schema: &Value,
        _model: &str,
    ) -> Result<CoachReply, CoachProviderError> {
        Ok(CoachReply {
            point_updates: Vec::new(),
            suggestions: vec![SuggestionDraft {
                kind: "ask".into(),
                text: "Ask about timeline.".into(),
                point_id: None,
            }],
            usage: TokenUsage { input_tokens: 100, output_tokens: 20, ..TokenUsage::default() },
            model: "claude-opus-5-5".into(),
            raw_text: String::new(),
        })
    }

    fn summarize(
        &self,
        _system_prompt: &str,
        _user_prompt: &str,
        _model: &str,
    ) -> Result<SummaryReply, CoachProviderError> {
        Ok(SummaryReply {
            markdown: "# Summary\n\n- Covered agenda.\n".into(),
            usage: TokenUsage { input_tokens: 200, output_tokens: 50, ..TokenUsage::default() },
            model: "claude-opus-5-5".into(),
        })
    }

    fn test_connection(&self, _model: &str) -> Result<String, CoachProviderError> {
        Ok("Connected to Claude.".into())
    }
}

fn coordinator_for(
    home: &Path,
    meetings_folder: PathBuf,
    events: Arc<Mutex<Vec<Value>>>,
    enabled: bool,
) -> Arc<CoachCoordinator> {
    let secrets = Arc::new(SecretStore::with_cipher(home.join("secrets.json"), Arc::new(PassthroughCipher)));
    let draft_path = default_draft_path(home);
    Arc::new(CoachCoordinator::with_builder(
        secrets,
        draft_path,
        Arc::new(move || CoachSettings { enabled, ..CoachSettings::default() }),
        Arc::new(move || meetings_folder.clone()),
        Arc::new(move |event| {
            unpoisoned(&events).push(serde_json::to_value(event).unwrap());
        }),
        Arc::new(|_| Arc::new(FakeCoachProvider)),
        Arc::new(|| "2026-11-18T14:00:00".into()),
    ))
}

#[test]
fn coach_status_api_key_draft_test_and_saved_meeting_brief_points_and_summary() {
    let published = Arc::new(Mutex::new(Vec::<Value>::new()));
    let home_tmp = Scratch::new();
    let coord = coordinator_for(&home_tmp, home_tmp.join("meetings"), Arc::clone(&published), true);
    let rig = ContractRig::new(
        TestHost { coach_coordinator: Some(Arc::clone(&coord)).into(), ..TestHost::default() },
        false,
        |_, core| {
            core.config.set("meetings.folder", home_tmp.join("meetings").to_string_lossy());
        },
    );
    let meeting_name = "2026-11-18 14-00 CoachCall";
    let meeting_folder = home_tmp.join("meetings").join(meeting_name);
    fs::create_dir_all(&meeting_folder).unwrap();
    let t = Transcript::new(meeting_folder.clone(), MeetingDateTime::parse_iso("2026-11-18T14:00:00").unwrap(), false);
    t.add("them", Segment { start: 0.0, end: 3.0, speaker: 0 }, "Let's review budget.").unwrap();
    let enc = encode_segment(meeting_name);

    // 1. GET /api/coach/status
    assert_eq!(rig.get("/api/coach/status")["configured"], false);

    // 2. PUT /api/coach/api-key & 3. POST /api/coach/test
    let (status, body) = rig.put_json("/api/coach/api-key", json!({"key": "sk-ant-test-key-123456"}));
    assert_eq!((status, body["configured"].as_bool().unwrap()), (200, true));
    assert_eq!(rig.post("/api/coach/test", json!({})), (200, json!({"message": "Connected to Claude."})));

    // 4. GET /api/coach/draft & 5. PUT /api/coach/draft
    assert_eq!(rig.get("/api/coach/draft")["points"], json!([]));
    let (status, draft) = rig
        .put_json("/api/coach/draft", json!({"context": "Q4 budget", "points": [{"id": "p1", "text": "Confirm cap"}]}));
    assert_eq!((status, draft["context"].as_str().unwrap()), (200, "Q4 budget"));

    // 6. GET /api/meetings/{id}/coach & 7. PUT /api/meetings/{id}/coach/brief
    let (status, state) = rig.put_json(
        &format!("/api/meetings/{enc}/coach/brief"),
        json!({"context": "Budget review", "points": [{"id": "p1", "text": "Confirm cap"}]}),
    );
    assert_eq!((status, state["context"].as_str().unwrap()), (200, "Budget review"));
    assert_eq!(rig.get(&format!("/api/meetings/{enc}/coach"))["points"][0]["status"], "open");

    // 8. POST /api/meetings/{id}/coach/points/{point_id}/status
    let (status, updated) =
        rig.post(&format!("/api/meetings/{enc}/coach/points/p1/status"), json!({"status": "covered"}));
    assert_eq!((status, updated["points"][0]["status"].as_str().unwrap()), (200, "covered"));

    // 9. POST /api/meetings/{id}/coach/summary -> 202 and writes summary.md
    let (status, summary_resp) = rig.post(&format!("/api/meetings/{enc}/coach/summary"), json!({}));
    assert_eq!((status, summary_resp), (202, json!({"started": true})));
    for _ in 0..400 {
        if meeting_folder.join("summary.md").is_file() {
            break;
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    assert!(fs::read_to_string(meeting_folder.join("summary.md")).unwrap().contains("Covered agenda."));

    // 10. DELETE /api/coach/api-key
    let (status, cleared) = rig.delete("/api/coach/api-key");
    assert_eq!((status, cleared["configured"].as_bool().unwrap()), (200, false));

    let kinds: HashSet<String> = unpoisoned(&published)
        .iter()
        .filter_map(|e| e.get("type").and_then(Value::as_str).map(str::to_owned))
        .collect();
    assert!(
        kinds.contains("status") && kinds.contains("draft") && kinds.contains("state") && kinds.contains("summary")
    );
}

#[test]
fn meeting_keeps_its_name_while_its_summary_is_written_into_it() {
    let home_tmp = Scratch::new();
    let (go_on, wait) = mpsc::channel::<()>();
    let wait = Mutex::new(wait);
    let folder_of_all = home_tmp.join("meetings");
    let coord = Arc::new(CoachCoordinator::with_builder(
        Arc::new(SecretStore::with_cipher(home_tmp.join("secrets.json"), Arc::new(PassthroughCipher))),
        default_draft_path(&home_tmp),
        Arc::new(move || {
            if std::thread::current().name().is_some_and(|name| name.starts_with("coach-summary")) {
                let _ = unpoisoned(&wait).recv_timeout(Duration::from_secs(5));
            }
            CoachSettings { enabled: true, ..CoachSettings::default() }
        }),
        Arc::new({
            let folder = folder_of_all.clone();
            move || folder.clone()
        }),
        Arc::new(|_| ()),
        Arc::new(|_| Arc::new(FakeCoachProvider)),
        Arc::new(|| "2026-11-18T14:00:00".into()),
    ));
    coord.set_api_key("sk-ant-test-key-123456").unwrap();
    let rig = ContractRig::new(
        TestHost { coach_coordinator: Some(coord).into(), ..TestHost::default() },
        false,
        |_, core| core.config.set("meetings.folder", folder_of_all.to_string_lossy()),
    );
    let folder = folder_of_all.join("2026-11-18 14-30");
    fs::create_dir_all(&folder).unwrap();
    Transcript::new(folder.clone(), MeetingDateTime::parse_iso("2026-11-18T14:30:00").unwrap(), false)
        .add("them", Segment { start: 0.0, end: 3.0, speaker: 0 }, "Let's review budget.")
        .unwrap();

    let at = "/api/meetings/2026-11-18%2014-30";
    assert_eq!(rig.post(&format!("{at}/coach/summary"), json!({})).0, 202);
    let (status, answer) = rig.post(&format!("{at}/name"), json!({"name": "Budget"}));
    assert_eq!((status, answer["error"].as_str().unwrap().contains("summary")), (409, true));
    go_on.send(()).unwrap();
    let deadline = std::time::Instant::now() + Duration::from_secs(5);
    while rig.post(&format!("{at}/name"), json!({"name": "Budget"})).0 == 409 {
        assert!(std::time::Instant::now() < deadline, "the summary never came");
        std::thread::sleep(Duration::from_millis(10));
    }
    assert!(folder_of_all.join("2026-11-18 14-30 Budget").join("summary.md").is_file());
}

#[test]
fn coach_live_session_supports_nudge_pause_resume_dismiss_and_refuses_summary_while_recording() {
    let published = Arc::new(Mutex::new(Vec::<Value>::new()));
    let home_tmp = Scratch::new();
    let coord = coordinator_for(&home_tmp, home_tmp.join("meetings"), Arc::clone(&published), true);
    coord.set_api_key("sk-ant-live-key-987654").unwrap();
    let live_id = "2026-11-18 16-00 LiveCoach";
    let live_folder = home_tmp.join("meetings").join(live_id);
    fs::create_dir_all(&live_folder).unwrap();
    let live_t = Transcript::new(live_folder.clone(), MeetingDateTime::parse_iso("2026-11-18T16:00:00").unwrap(), true);
    live_t.add("them", Segment { start: 0.0, end: 2.0, speaker: 0 }, "We should set a date.").unwrap();
    coord.on_meeting_started(live_id, live_folder.clone(), false);

    let rig = ContractRig::new(
        TestHost { coach_coordinator: Some(Arc::clone(&coord)).into(), ..TestHost::default() },
        false,
        |_, core| {
            core.config.set("meetings.folder", home_tmp.join("meetings").to_string_lossy());
        },
    );
    unpoisoned(&rig.host.live_sessions)
        .insert(live_id.into(), LiveMeetingHandle { folder: live_folder, transcript: live_t, is_recording: true });
    let enc = encode_segment(live_id);

    // 11. POST pause, 12. POST resume, 13. POST nudge, 14. POST suggestions/{id}/dismiss
    assert_eq!(rig.post(&format!("/api/meetings/{enc}/coach/pause"), json!({})).1["status"], "paused");
    assert_eq!(rig.post(&format!("/api/meetings/{enc}/coach/resume"), json!({})).1["status"], "watching");
    assert_eq!(rig.post(&format!("/api/meetings/{enc}/coach/nudge"), json!({})).0, 200);
    assert_eq!(rig.post(&format!("/api/meetings/{enc}/coach/suggestions/s1/dismiss"), json!({})).0, 200);

    // Summary is refused while recording.
    let (status, err) = rig.post(&format!("/api/meetings/{enc}/coach/summary"), json!({}));
    assert_eq!((status, err["error"].as_str().unwrap()), (400, "Stop the meeting first, then summarise it."));
    coord.on_meeting_stopping(live_id);
}

// License, Setup 6 rows, download lock, history, and telemetry.

#[test]
fn license_policy_blocks_download_and_save_until_accepted_and_returns_terms() {
    let server = DownloadServer::start();
    let rig = ContractRig::with_hub(TestHost::default(), false, Some(server.address()), |_, core| {
        let terms =
            LicenseTerms::from_bytes("cohere-cc", "https://example.test/licence", b"Non-commercial terms.").unwrap();
        core.licenses.register(COHERE_NANO, terms);
    });

    // GET /api/models exposes license_id for the gated model.
    let models = rig.get("/api/models");
    let nano = models.as_array().unwrap().iter().find(|m| m["name"] == COHERE_NANO).unwrap();
    assert_eq!(nano["license_id"], "cohere-cc");

    // POST download returns 409 with license payload until accepted.
    let (status, body) = rig.post(&format!("/api/models/{COHERE_NANO}/download"), json!({}));
    assert_eq!(status, 409);
    assert_eq!(body["license"]["id"], "cohere-cc");
    assert_eq!(body["license"]["text"], "Non-commercial terms.");

    // PUT settings also returns 409 with license payload even if model is installed.
    install(&rig.home.join("models"), COHERE_NANO);
    let mut settings = rig.get("/api/settings");
    settings["model_size"] = json!(COHERE_NANO);
    let (status, body) = rig.put_json("/api/settings", settings.clone());
    assert_eq!(status, 409);
    assert_eq!(body["license"]["id"], "cohere-cc");

    // Unknown license id returns 404; accepting the real id returns 204 and unblocks both save and download.
    assert_eq!(rig.post("/api/license/accept", json!({"id": "unknown"})).0, 404);
    assert_eq!(rig.post("/api/license/accept", json!({"id": "cohere-cc"})).0, 204);
    assert_eq!(rig.put_json("/api/settings", settings).0, 200);
}

#[test]
fn model_download_runs_outside_settings_save_lock_and_first_run_orders_selected_first() {
    let server = DownloadServer::start();
    let rig = ContractRig::with_hub(TestHost::default(), true, Some(server.address()), |_, core| {
        core.config.set("transcription.model_size", SMALLEST_MODEL);
    });

    let models = rig.get("/api/models");
    assert_eq!(models[0]["name"], SMALLEST_MODEL);

    // Holding the settings save lock must not block starting a model download.
    let _saving = unpoisoned(&rig.api.saving);
    assert_eq!(rig.post(&format!("/api/models/{SMALLEST_MODEL}/download"), json!({})).0, 202);
}

#[test]
fn setup_check_returns_all_six_rows_including_npu_gpu_problem_and_untuned_card() {
    let check_ids = |host: TestHost| -> HashMap<String, Value> {
        let rig = ContractRig::new(host, true, |_, _| ());
        let bindings = rig.get("/api/settings")["hotkey_bindings"].clone();
        let (status, body) = rig.post("/api/setup/check", json!({"bindings": bindings, "input_device": ""}));
        assert_eq!(status, 200, "{body}");
        let checks = body["checks"].as_array().unwrap();
        let ids: Vec<&str> = checks.iter().map(|c| c["id"].as_str().unwrap()).collect();
        assert_eq!(ids, ["graphics", "npu", "memory", "disk", "microphone", "shortcut"]);
        checks.iter().map(|c| (c["id"].as_str().unwrap().to_owned(), c.clone())).collect()
    };

    // NPU laptop with no discrete GPU.
    let npu_hw = HardwareProfile {
        kind: HardwareKind::Cpu,
        device_name: String::new(),
        gfx_arch: None,
        npu: Some("FD3E".into()),
        has_npu: true,
        problem: None,
        hip_runtime: None,
        hip_device: None,
    };
    let rows = check_ids(TestHost {
        hardware_profile: Some(npu_hw).into(),
        total_memory_bytes: Some(4 << 30),
        microphones: vec![Microphone {
            name: "Mic".into(),
            label: "Mic".into(),
            is_default: true,
            is_bluetooth: false,
        }],
        ..TestHost::default()
    });
    assert_eq!(rows["graphics"]["status"], "absent");
    assert_eq!((&rows["npu"]["status"], &rows["npu"]["value"]), (&json!("ok"), &json!("Found")));
    assert_eq!(rows["memory"]["status"], "warning");

    // GPU with crashed driver problem.
    let crashed = HardwareProfile {
        kind: HardwareKind::Cpu,
        device_name: "CPU".into(),
        gfx_arch: None,
        npu: None,
        has_npu: false,
        problem: Some("Skryb isn't using your AMD Radeon RX 6800 XT. Update the driver.".into()),
        hip_runtime: None,
        hip_device: None,
    };
    let rows = check_ids(TestHost { hardware_profile: Some(crashed).into(), ..TestHost::default() });
    assert_eq!((&rows["graphics"]["status"], &rows["graphics"]["value"]), (&json!("warning"), &json!("Not in use")));
    assert!(rows["graphics"]["detail"].as_str().unwrap().contains("Until then your processor does the work."));

    // Older untuned GPU architecture.
    let older = HardwareProfile {
        kind: HardwareKind::Amd,
        device_name: "AMD Radeon VII".into(),
        gfx_arch: Some("gfx906".into()),
        npu: None,
        has_npu: false,
        problem: None,
        hip_runtime: None,
        hip_device: None,
    };
    let rows = check_ids(TestHost { hardware_profile: Some(older).into(), ..TestHost::default() });
    assert_eq!(
        (&rows["graphics"]["status"], &rows["graphics"]["value"]),
        (&json!("warning"), &json!("AMD Radeon VII"))
    );
    assert!(rows["graphics"]["detail"].as_str().unwrap().contains("isn't tuned for it yet"));
}

#[test]
fn history_retry_passes_explicit_language_and_delete_all_publishes_error_when_file_locked() {
    let session_name = "20260920T090001Z-abcdef01";
    let rig =
        ContractRig::new(TestHost { heard: Some(Ok("retried".into())), ..TestHost::default() }, false, |home, _| {
            let lines = vec![dictation(1, "2026-09-20T09:00:01.000001Z", "hello")];
            let folder = session(&home.join("diagnostics"), session_name, &lines);
            let sound = crate::audio::Sound { samples: &[0.25; 1600], rate: 16000 };
            crate::audio::save_flac(&folder.join("audio/0001.flac"), sound).unwrap();
        });

    // Retry with explicit language forwards it to Host::transcribe_in_language.
    let mut win = rig.window();
    assert_eq!(rig.post(&format!("/api/history/{session_name}.0/retry"), json!({"language": "ar"})).0, 202);
    assert_eq!(win.event("history")["event"], "retry_done");
    assert_eq!(unpoisoned(&rig.host.last_retry_language).as_deref(), Some("ar"));

    // Locking the session's audio file with exclusive share_mode(0) forces delete_all to report an error event.
    let locked_audio = rig.core.history.root().join(session_name).join("audio/0001.flac");
    let hold = File::options().read(true).share_mode(0).open(&locked_audio).unwrap();
    assert_eq!(rig.delete("/api/history").0, 202);
    let event = win.event("history");
    drop(hold);
    assert_eq!(event["event"], "changed");
    assert_eq!(event["error"], "Something may be using the files. Try again in a moment.");
}

#[test]
fn telemetry_export_includes_capture_profile_and_reliable_paste_and_app_reports_meeting_recording() {
    let rig = ContractRig::new(TestHost::default(), false, |_, _| ());
    let mut settings = rig.get("/api/settings");
    settings["telemetry"] = json!(true);
    settings["capture_profile"] = json!(true);
    settings["reliable_paste"] = json!(false);
    assert_eq!(rig.put_json("/api/settings", settings).0, 200);
    assert_eq!(rig.get("/api/settings")["capture_profile"], true);
    assert_eq!(rig.get("/api/settings")["reliable_paste"], false);

    let out = rig.home.join("telemetry.json");
    assert_eq!(rig.post("/api/telemetry/export", json!({"path": out})).0, 200);
    let exported: Value = serde_json::from_str(&fs::read_to_string(&out).unwrap()).unwrap();
    assert_eq!(exported["settings"]["capture_profile"], true);
    assert_eq!(exported["settings"]["reliable_paste"], false);
    assert!(exported["settings"].get("wait_for_slow_apps").is_none());

    *unpoisoned(&rig.host.meeting_recording) = true;
    assert_eq!(rig.get("/api/app")["meeting_recording"], true);
}

#[test]
fn default_coach_coordinator_uses_base_paths_for_secrets_bin_and_draft() {
    let root = Scratch::new();
    let base = root.join("Roaming");
    let local = root.join("Local");
    fs::create_dir_all(&base).unwrap();
    fs::create_dir_all(&local).unwrap();
    install(&base.join("models"), DEFAULT_MODEL);
    let paths = Paths { base: base.clone(), local: local.clone() };
    let core = Core::open(paths, "1.2.3", Stamp::now(), &ALL_NATIVE_ENGINES).unwrap();
    core.config.set("meetings.folder", root.join("meetings").to_string_lossy());
    let core = Arc::new(core);
    core.state.end_loading(false);
    let host = Arc::new(TestHost {
        engines: ALL_NATIVE_ENGINES.to_vec(),
        hardware: Some(amd_card()).into(),
        ..TestHost::default()
    });
    let api = Api::start(Arc::clone(&core), host, false).unwrap();
    let send = |method: &str, path: &str, body: Option<&Value>| -> (u16, Value) {
        let payload = body.map(|b| b.to_string().into_bytes()).unwrap_or_default();
        let mut conn = TcpStream::connect(("127.0.0.1", api.port())).unwrap();
        write!(
            conn,
            "{method} {path} HTTP/1.1\r\nAuthorization: Bearer {}\r\nConnection: close\r\nContent-Length: {}\r\n\r\n",
            api.token(),
            payload.len()
        )
        .unwrap();
        conn.write_all(&payload).unwrap();
        let mut text = String::new();
        conn.read_to_string(&mut text).unwrap();
        let (head, body) = text.split_once("\r\n\r\n").unwrap();
        let status: u16 = head.split(' ').nth(1).unwrap().parse().unwrap();
        (status, if body.is_empty() { Value::Null } else { serde_json::from_str(body).unwrap() })
    };

    let (status, _) = send("PUT", "/api/coach/draft", Some(&json!({"context": "Roadmap", "points": []})));
    assert_eq!(status, 200);
    let (status, saved_key) = send("PUT", "/api/coach/api-key", Some(&json!({"key": "sk-ant-roaming-check-9999"})));
    assert_eq!((status, saved_key["configured"].as_bool().unwrap()), (200, true));

    assert!(base.join("coach_draft.json").is_file());
    assert!(base.join("secrets.bin").is_file());
    assert!(!local.join("coach_draft.json").exists());
    assert!(!local.join("secrets.json").exists());
    assert!(!local.join("secrets.bin").exists());

    let (status, draft) = send("GET", "/api/coach/draft", None);
    assert_eq!((status, draft["context"].as_str().unwrap()), (200, "Roadmap"));
    api.close();
}

#[test]
fn meeting_routes_reject_junctions_escaping_meetings_folder() {
    use std::process::Command;

    let rig = ContractRig::new(TestHost::default(), false, |_, _| ());
    fs::create_dir_all(rig.meetings_dir()).unwrap();
    let outside = rig.home.join("OutsideTarget");
    fs::create_dir_all(&outside).unwrap();
    let t = Transcript::new(outside.clone(), MeetingDateTime::parse_iso("2026-11-18T14:00:00").unwrap(), false);
    t.add("them", Segment { start: 0.0, end: 1.0, speaker: 0 }, "Secret.").unwrap();
    fs::write(outside.join(THUMBNAIL_JPG), b"\xFF\xD8\xFF\xD9").unwrap();
    write_flac_f32(&outside.join("them.flac"), &vec![0.1f32; RATE as usize], RATE).unwrap();

    let link = rig.meetings_dir().join("2026-11-18 Escape");
    let ok = Command::new("cmd").args(["/C", "mklink", "/J"]).arg(&link).arg(&outside).status().unwrap().success();
    assert!(ok, "mklink /J failed");
    let enc = encode_segment("2026-11-18 Escape");

    assert_eq!(rig.ask("GET", &format!("/api/meetings/{enc}"), None).0, 404);
    assert_eq!(
        rig.raw("GET", &format!("/api/meetings/{enc}/thumbnail?token={}", rig.api.token()), &[], &[], false).status,
        404
    );
    assert_eq!(
        rig.raw("GET", &format!("/api/meetings/{enc}/audio.wav?token={}", rig.api.token()), &[], &[], false).status,
        404
    );
    assert_eq!(rig.delete(&format!("/api/meetings/{enc}")).0, 404);
    assert!(outside.join("transcript.json").is_file());
}

#[test]
fn meeting_models_download_checks_all_licenses_before_starting_any_download() {
    let server = DownloadServer::start();
    let rig = ContractRig::with_hub(TestHost::default(), false, Some(server.address()), |_, core| {
        let terms = LicenseTerms::from_bytes("cohere-terms", "https://example.test/l", b"Terms.").unwrap();
        core.licenses.register(COHERE_NANO, terms);
    });
    // Both DIARIZER and COHERE_NANO are missing: COHERE_NANO is second and unlicensed, so nothing starts.
    let (status, body) = rig.post("/api/meetings/models/download", json!({}));
    assert_eq!(status, 409);
    assert_eq!(body["license"]["id"], "cohere-terms");
    assert_eq!(rig.api.download_shown("nemotron-3-diarization"), Value::Null);
    assert_eq!(rig.api.download_shown(COHERE_NANO), Value::Null);
}

#[test]
fn import_settings_enabling_show_english_triggers_translation_install() {
    let rig = ContractRig::new(TestHost::default(), false, |_, _| ());
    let file = rig.home.join("imported.json");
    fs::write(&file, json!({"translation": {"show_english": true}}).to_string()).unwrap();
    assert_eq!(rig.post("/api/settings/import", json!({"path": file})).0, 204);
    assert!(rig.host.calls().iter().any(|c| c == "install translation"));
}

// Window contract checking crates/core against ui/src.

#[test]
fn window_contract_languages_models_and_enums_match_ui_sources() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("..").join("..");
    let transcription = fs::read_to_string(root.join("ui/src/pages/transcription.tsx")).unwrap();
    let models_tsx = fs::read_to_string(root.join("ui/src/components/models.tsx")).unwrap();
    let types_ts = fs::read_to_string(root.join("ui/src/lib/types.ts")).unwrap();

    // 1. Every offered language in ui/src/pages/transcription.tsx matches OFFERED_LANGUAGES in exact order.
    let block_start = transcription.find("export const LANGUAGES = [").expect("LANGUAGES array in transcription.tsx");
    let block_end = transcription[block_start..].find("];").expect("end of LANGUAGES array") + block_start;
    let ui_langs: Vec<(&str, &str)> = transcription[block_start..block_end]
        .lines()
        .filter_map(|line| {
            let value_pos = line.find("value: \"")? + 8;
            let value_end = line[value_pos..].find('"')? + value_pos;
            let label_pos = line.find("label: \"")? + 8;
            let label_end = line[label_pos..].find('"')? + label_pos;
            Some((&line[value_pos..value_end], &line[label_pos..label_end]))
        })
        .collect();
    assert_eq!(ui_langs.as_slice(), &OFFERED_LANGUAGES);

    // 2. Every model constant named in ui/src/components/models.tsx and transcription.tsx exists in MODELS.
    let model_names: HashSet<&str> = MODELS.iter().map(|m| m.name).collect();
    for constant in [COHERE, COHERE_NANO, LARGEST_MODEL, "jais-asr"] {
        assert!(models_tsx.contains(&format!("\"{constant}\"")), "missing {constant} in models.tsx");
        assert!(model_names.contains(constant), "missing {constant} in MODELS");
    }
    for mentioned in [DEFAULT_MODEL, SMALLEST_MODEL] {
        assert!(transcription.contains(&format!("\"{mentioned}\"")), "missing {mentioned} in transcription.tsx");
        assert!(model_names.contains(mentioned), "missing {mentioned} in MODELS");
    }
    assert_eq!(MODELS.len(), 7);

    // 3. Coach models and meeting languages in ui/src/lib/types.ts match Rust catalogs.
    for coach_model in skryb_coach::COACH_MODELS {
        assert!(types_ts.contains(&format!("\"{coach_model}\"")), "missing {coach_model} in types.ts");
    }
    for lang in skryb_meetings::LANGUAGES {
        assert!(types_ts.contains(&format!("\"{lang}\"")), "missing meeting language {lang} in types.ts");
    }
}
