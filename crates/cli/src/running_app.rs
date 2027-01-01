//! Proxy-free loopback client for the running Skryb HTTP API and file transcription polling.

use std::collections::HashSet;
use std::fmt;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{Ipv4Addr, SocketAddr, TcpStream};
use std::path::Path;
use std::time::{Duration, Instant};

use serde_json::{Value, json};
use skryb_core::paths::Paths;
use skryb_meetings::{Meeting, MeetingLibrary, QueryError};

use crate::address::{address_path, is_pid_alive, read_address};

pub const NOT_RUNNING: &str = "Skryb isn't running. Start Skryb, then run this again.";
pub const DEFAULT_TIMEOUT: Duration = Duration::from_secs(10);
pub const POLL_INTERVAL: Duration = Duration::from_millis(200);

const MAX_HEADER_BYTES: usize = 64 * 1024;
const MAX_BODY_BYTES: usize = 16 * 1024 * 1024;
const INTERRUPT_SLICE: Duration = Duration::from_millis(50);

/// Errors returned when talking to the running Skryb app.
#[derive(Debug)]
pub enum RunningAppError {
    NotRunning(String),
    Refused(String),
    Interrupted,
    Query(QueryError),
}

impl RunningAppError {
    /// Standard message when Skryb is not running or cannot be reached.
    pub fn not_running() -> Self {
        Self::NotRunning(NOT_RUNNING.to_owned())
    }
}

impl fmt::Display for RunningAppError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotRunning(msg) | Self::Refused(msg) => f.write_str(msg),
            Self::Interrupted => f.write_str("Stopped waiting."),
            Self::Query(err) => err.fmt(f),
        }
    }
}

impl std::error::Error for RunningAppError {}

impl From<QueryError> for RunningAppError {
    fn from(err: QueryError) -> Self {
        Self::Query(err)
    }
}

/// Authenticated direct loopback client for the running Skryb HTTP server.
#[derive(Clone, Debug)]
pub struct RunningApp {
    port: u16,
    token: String,
    timeout: Duration,
}

impl RunningApp {
    /// Connect target on `127.0.0.1:port` with Bearer `token` and default timeout.
    pub fn new(port: u16, token: impl Into<String>) -> Self {
        Self::with_timeout(port, token, DEFAULT_TIMEOUT)
    }

    /// Connect target on `127.0.0.1:port` with Bearer `token` and explicit `timeout`.
    pub fn with_timeout(port: u16, token: impl Into<String>, timeout: Duration) -> Self {
        Self { port, token: token.into(), timeout }
    }

    /// Locate the running app from `paths.local/api-address.json` and confirm it answers.
    pub fn find(paths: &Paths) -> Result<Self, RunningAppError> {
        Self::find_at(&address_path(paths))
    }

    /// Locate the running app from an explicit `api-address.json` path and confirm it answers.
    pub fn find_at(path: &Path) -> Result<Self, RunningAppError> {
        let record = read_address(path).ok_or_else(RunningAppError::not_running)?;
        if let Some(pid) = record.pid
            && !is_pid_alive(pid)
        {
            return Err(RunningAppError::not_running());
        }
        let app = Self::new(record.port, record.token);
        app.call("GET", "/api/app", None)?;
        Ok(app)
    }

    /// Current app state: `loading`, `idle`, `recording`, `transcribing`, or `error`.
    pub fn state(&self) -> Result<String, RunningAppError> {
        let info = self.call("GET", "/api/app", None)?;
        Ok(match info.as_object().and_then(|obj| obj.get("state")) {
            Some(Value::String(state)) => state.clone(),
            Some(other) => other.to_string(),
            None => "error".to_owned(),
        })
    }

    /// Send an authenticated HTTP/1.1 request directly over `127.0.0.1` without any system proxy.
    pub fn call(&self, method: &str, path: &str, body: Option<&Value>) -> Result<Value, RunningAppError> {
        if self.port == 0 {
            return Err(RunningAppError::not_running());
        }
        let payload = match body {
            Some(value) => serde_json::to_vec(value).map_err(|_| RunningAppError::not_running())?,
            None => Vec::new(),
        };
        let response = self.exchange(method, path, &payload).map_err(|_| RunningAppError::not_running())?;
        if (200..=299).contains(&response.status) {
            if response.body.is_empty() {
                return Ok(Value::Null);
            }
            return serde_json::from_slice(&response.body).map_err(|_| RunningAppError::not_running());
        }
        Err(refused(response.status, &response.body))
    }

    fn exchange(&self, method: &str, path: &str, payload: &[u8]) -> io::Result<HttpResponse> {
        let address = SocketAddr::from((Ipv4Addr::LOCALHOST, self.port));
        let mut stream = TcpStream::connect_timeout(&address, self.timeout)?;
        stream.set_nodelay(true)?;
        stream.set_read_timeout(Some(self.timeout))?;
        stream.set_write_timeout(Some(self.timeout))?;

        let mut request = format!(
            "{method} {path} HTTP/1.1\r\n\
             Host: 127.0.0.1:{}\r\n\
             Authorization: Bearer {}\r\n\
             Content-Type: application/json\r\n\
             Content-Length: {}\r\n\
             Connection: close\r\n\
             \r\n",
            self.port,
            self.token,
            payload.len(),
        )
        .into_bytes();
        request.extend_from_slice(payload);
        stream.write_all(&request)?;
        stream.flush()?;

        read_response(&mut BufReader::new(stream))
    }
}

struct HttpResponse {
    status: u16,
    body: Vec<u8>,
}

fn read_response(reader: &mut impl BufRead) -> io::Result<HttpResponse> {
    let mut header_bytes = 0usize;
    let status_line = read_header_line(reader, &mut header_bytes)?;
    let mut parts = status_line.split_ascii_whitespace();
    let version = parts.next().ok_or_else(bad_http)?;
    if !version.starts_with("HTTP/1.") {
        return Err(bad_http());
    }
    let status: u16 = parts.next().ok_or_else(bad_http)?.parse().map_err(|_| bad_http())?;

    let mut content_length: Option<usize> = None;
    let mut chunked = false;
    loop {
        let line = read_header_line(reader, &mut header_bytes)?;
        if line.is_empty() {
            break;
        }
        if let Some((name, value)) = line.split_once(':') {
            let value = value.trim();
            if name.eq_ignore_ascii_case("content-length") {
                content_length = Some(value.parse().map_err(|_| bad_http())?);
            } else if name.eq_ignore_ascii_case("transfer-encoding") && value.to_ascii_lowercase().contains("chunked") {
                chunked = true;
            }
        }
    }

    let body = if (100..200).contains(&status) || status == 204 || status == 304 {
        Vec::new()
    } else if chunked {
        read_chunked_body(reader)?
    } else if let Some(length) = content_length {
        if length > MAX_BODY_BYTES {
            return Err(bad_http());
        }
        let mut buf = vec![0u8; length];
        reader.read_exact(&mut buf)?;
        buf
    } else {
        let mut buf = Vec::new();
        reader.take((MAX_BODY_BYTES + 1) as u64).read_to_end(&mut buf)?;
        if buf.len() > MAX_BODY_BYTES {
            return Err(bad_http());
        }
        buf
    };

    Ok(HttpResponse { status, body })
}

fn read_header_line(reader: &mut impl BufRead, total: &mut usize) -> io::Result<String> {
    read_bounded_line(reader, total, MAX_HEADER_BYTES)
}

fn read_bounded_line(reader: &mut impl BufRead, total: &mut usize, cap: usize) -> io::Result<String> {
    let remaining = cap.saturating_sub(*total);
    if remaining == 0 {
        return Err(bad_http());
    }
    let mut raw = Vec::new();
    let count = reader.take((remaining + 1) as u64).read_until(b'\n', &mut raw)?;
    if count == 0 {
        return Err(io::Error::from(io::ErrorKind::UnexpectedEof));
    }
    if raw.len() > remaining || !raw.ends_with(b"\n") {
        return Err(bad_http());
    }
    *total = total.saturating_add(count);
    let text = std::str::from_utf8(&raw).map_err(|_| bad_http())?;
    Ok(text.trim_end_matches(['\r', '\n']).to_owned())
}

fn read_chunked_body(reader: &mut impl BufRead) -> io::Result<Vec<u8>> {
    let mut out = Vec::new();
    let mut meta_bytes = 0usize;
    loop {
        let line = read_bounded_line(reader, &mut meta_bytes, MAX_HEADER_BYTES)?;
        let size_hex = line.trim().split(';').next().unwrap_or("");
        let size = usize::from_str_radix(size_hex, 16).map_err(|_| bad_http())?;
        if size == 0 {
            loop {
                let trailer = read_bounded_line(reader, &mut meta_bytes, MAX_HEADER_BYTES)?;
                if trailer.trim().is_empty() {
                    break;
                }
            }
            return Ok(out);
        }
        if out.len().saturating_add(size) > MAX_BODY_BYTES {
            return Err(bad_http());
        }
        let start = out.len();
        out.resize(start + size, 0);
        reader.read_exact(&mut out[start..])?;
        let crlf = read_bounded_line(reader, &mut meta_bytes, MAX_HEADER_BYTES)?;
        if !crlf.is_empty() {
            return Err(bad_http());
        }
    }
}

fn bad_http() -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, "invalid HTTP response")
}

fn refused(status: u16, body: &[u8]) -> RunningAppError {
    if status == 401 {
        return RunningAppError::not_running();
    }
    let said = serde_json::from_slice::<Value>(body)
        .ok()
        .and_then(|v| v.as_object()?.get("error")?.as_str().map(str::to_owned))
        .filter(|msg| !msg.is_empty());
    RunningAppError::Refused(said.unwrap_or_else(|| format!("Skryb refused it (HTTP {status}).")))
}

/// Ask the running app to transcribe `file` as a meeting, poll progress, and return the saved meeting.
pub fn transcribe(
    app: &RunningApp,
    library: &MeetingLibrary,
    file: &Path,
    language: &str,
    report: &mut dyn FnMut(&str),
    interrupted: &dyn Fn() -> bool,
) -> Result<Meeting, RunningAppError> {
    transcribe_with(app, library, file, language, report, interrupted, &mut |duration| {
        sleep_interruptible(duration, interrupted)
    })
}

/// Variant of [`transcribe`] with an injectable sleep callback for deterministic tests.
pub fn transcribe_with(
    app: &RunningApp,
    library: &MeetingLibrary,
    file: &Path,
    language: &str,
    report: &mut dyn FnMut(&str),
    interrupted: &dyn Fn() -> bool,
    sleep: &mut dyn FnMut(Duration) -> bool,
) -> Result<Meeting, RunningAppError> {
    let before: HashSet<String> = library.meetings().into_iter().map(|m| m.title().to_owned()).collect();
    let payload = json!({
        "path": file.to_string_lossy(),
        "language": language,
    });
    app.call("POST", "/api/meetings/files", Some(&payload))?;
    let folder = wait_for_meeting(app, report, interrupted, sleep)?;
    let meetings = library.meetings();
    let found = folder
        .as_deref()
        .and_then(|name| meetings.iter().find(|m| m.title() == name))
        .or_else(|| meetings.iter().find(|m| !before.contains(m.title())))
        .cloned();
    found.ok_or_else(|| {
        RunningAppError::Query(QueryError::NotFound(
            "Skryb finished the file, but its meeting isn't in the meetings folder any more.".into(),
        ))
    })
}

fn wait_for_meeting(
    app: &RunningApp,
    report: &mut dyn FnMut(&str),
    interrupted: &dyn Fn() -> bool,
    sleep: &mut dyn FnMut(Duration) -> bool,
) -> Result<Option<String>, RunningAppError> {
    let mut seen: Option<String> = None;
    let mut shown = String::new();
    loop {
        if interrupted() {
            return Err(RunningAppError::Interrupted);
        }
        let answer = app.call("GET", "/api/meetings/live", None)?;
        let live = answer.as_object().and_then(|obj| obj.get("meeting")).and_then(Value::as_object);
        let Some(live) = live else {
            return Ok(seen);
        };
        let live_id = match live.get("id") {
            Some(Value::String(s)) => s.clone(),
            Some(Value::Null) | None => "None".to_owned(),
            Some(other) => other.to_string(),
        };
        if let Some(ref current) = seen
            && *current != live_id
        {
            return Ok(seen);
        }
        seen = Some(live_id);

        let mut status =
            live.get("status").and_then(Value::as_str).filter(|s| !s.is_empty()).unwrap_or("Working").to_owned();
        if let Some(progress) = live.get("progress").and_then(Value::as_f64)
            && progress.is_finite()
        {
            let percent = (progress * 100.0).round_ties_even() as i64;
            status.push_str(&format!(" {percent}%"));
        }
        if let Some(warning) = live.get("warning").and_then(Value::as_str).filter(|w| !w.is_empty()) {
            status.push_str(&format!(" ({warning})"));
        }
        if status != shown {
            report(&status);
            shown = status;
        }
        if !sleep(POLL_INTERVAL) || interrupted() {
            return Err(RunningAppError::Interrupted);
        }
    }
}

fn sleep_interruptible(duration: Duration, interrupted: &dyn Fn() -> bool) -> bool {
    let deadline = Instant::now() + duration;
    loop {
        if interrupted() {
            return false;
        }
        let Some(remaining) = deadline.checked_duration_since(Instant::now()) else {
            return true;
        };
        if remaining.is_zero() {
            return true;
        }
        std::thread::sleep(remaining.min(INTERRUPT_SLICE));
    }
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::net::TcpListener;
    use std::os::windows::process::CommandExt;
    use std::path::PathBuf;
    use std::process::{Command, Stdio};
    use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
    use std::sync::{Arc, Mutex};
    use std::thread;

    use super::*;
    use crate::address::AppAddress;

    const CREATE_NO_WINDOW: u32 = 0x0800_0000;
    const BUSY: &str = "A meeting is being recorded. Stop it before transcribing a file.";

    struct TempDir(PathBuf);

    impl TempDir {
        fn new() -> Self {
            static NEXT: AtomicU32 = AtomicU32::new(0);
            let dir = std::env::temp_dir().join(format!(
                "skryb-cli-run-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    struct MockServer {
        port: u16,
        token: String,
        closed: Arc<AtomicBool>,
        handle: Option<thread::JoinHandle<()>>,
    }

    impl MockServer {
        fn start<F>(token: &str, handler: F) -> Self
        where
            F: Fn(&str, &str, &str, Option<Value>) -> (u16, String, Vec<u8>) + Send + Sync + 'static,
        {
            let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
            let port = listener.local_addr().unwrap().port();
            let closed = Arc::new(AtomicBool::new(false));
            let closed_bg = Arc::clone(&closed);
            let handler = Arc::new(handler);
            let handle = thread::spawn(move || {
                for conn in listener.incoming() {
                    if closed_bg.load(Ordering::Acquire) {
                        break;
                    }
                    let Ok(mut stream) = conn else { continue };
                    let handler = Arc::clone(&handler);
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
                    let mut raw_body = vec![0u8; len];
                    if len > 0 {
                        let _ = reader.read_exact(&mut raw_body);
                    }
                    let body = if raw_body.is_empty() { None } else { serde_json::from_slice(&raw_body).ok() };
                    let (status, content_type, reply) = handler(&method, &path, &auth, body);
                    let resp = format!(
                        "HTTP/1.1 {status} OK\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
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

    impl Drop for MockServer {
        fn drop(&mut self) {
            self.closed.store(true, Ordering::Release);
            let _ = TcpStream::connect((Ipv4Addr::LOCALHOST, self.port));
            if let Some(handle) = self.handle.take() {
                let _ = handle.join();
            }
        }
    }

    fn closed_port() -> u16 {
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
        listener.local_addr().unwrap().port()
    }

    #[test]
    fn missing_broken_or_closed_address_reports_not_running() {
        let dir = TempDir::new();
        let addr_file = dir.0.join("api-address.json");
        let closed_json = json!({"port": closed_port(), "token": "t"}).to_string();

        let cases: [Option<&str>; 7] = [
            None,
            Some(""),
            Some("{"),
            Some(r#"{"port": "51234", "token": "t"}"#),
            Some(r#"{"token": "t"}"#),
            Some("[1]"),
            Some(&closed_json),
        ];

        for case in cases {
            if let Some(content) = case {
                fs::write(&addr_file, content).unwrap();
            } else {
                let _ = fs::remove_file(&addr_file);
            }
            let err = RunningApp::find_at(&addr_file).unwrap_err();
            assert!(matches!(err, RunningAppError::NotRunning(_)));
            assert_eq!(err.to_string(), NOT_RUNNING);
        }
    }

    #[test]
    fn stale_pid_counts_as_not_running_even_when_port_is_open() {
        let dir = TempDir::new();
        let addr_file = dir.0.join("api-address.json");
        let server =
            MockServer::start("tok", |_, _, _, _| (200, "application/json".into(), br#"{"state":"idle"}"#.to_vec()));
        let mut child = Command::new("cmd")
            .args(["/c", "exit", "0"])
            .creation_flags(CREATE_NO_WINDOW)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        let dead_pid = child.id();
        let _ = child.wait().unwrap();

        AppAddress::with_pid(&addr_file, dead_pid).publish(server.port, &server.token);
        let err = RunningApp::find_at(&addr_file).unwrap_err();
        assert!(matches!(err, RunningAppError::NotRunning(_)));
        assert_eq!(err.to_string(), NOT_RUNNING);
    }

    #[test]
    fn non_json_program_or_stale_token_counts_as_not_running() {
        let server = MockServer::start("good-token", |_, _, auth, _| {
            if auth != "Bearer good-token" {
                return (401, "application/json".into(), br#"{"error":"bad token"}"#.to_vec());
            }
            (200, "text/html".into(), b"<html>hello</html>".to_vec())
        });

        assert!(matches!(
            RunningApp::new(server.port, &server.token).call("GET", "/api/app", None),
            Err(RunningAppError::NotRunning(_))
        ));
        assert!(matches!(
            RunningApp::new(server.port, "an old token").call("GET", "/api/app", None),
            Err(RunningAppError::NotRunning(_))
        ));
    }

    #[test]
    fn server_refusal_is_passed_through_in_its_own_words() {
        let server = MockServer::start("tok", |_, _, _, _| {
            (400, "application/json".into(), json!({"error": BUSY}).to_string().into_bytes())
        });

        let err = RunningApp::new(server.port, &server.token)
            .call("POST", "/api/meetings/files", Some(&json!({"path": "x.m4a", "language": "en"})))
            .unwrap_err();
        assert!(matches!(err, RunningAppError::Refused(ref msg) if msg == BUSY));
    }

    #[test]
    fn chunked_response_body_is_decoded_cleanly() {
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
        let port = listener.local_addr().unwrap().port();
        let thread = thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut reader = BufReader::new(stream.try_clone().unwrap());
            loop {
                let mut line = String::new();
                if reader.read_line(&mut line).unwrap_or(0) == 0 || line.trim().is_empty() {
                    break;
                }
            }
            let raw = b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nContent-Type: application/json\r\n\r\n\
                        a\r\n{\"state\":\"\r\n6\r\nidle\"}\r\n0\r\n\r\n";
            stream.write_all(raw).unwrap();
            stream.flush().unwrap();
        });

        let state = RunningApp::new(port, "tok").state().unwrap();
        assert_eq!(state, "idle");
        thread.join().unwrap();
    }

    #[test]
    fn transcribe_polls_progress_and_returns_saved_meeting() {
        let dir = TempDir::new();
        let meetings_dir = dir.0.join("Meetings");
        fs::create_dir_all(&meetings_dir).unwrap();
        let interview = dir.0.join("interview.m4a");
        fs::write(&interview, b"fake audio").unwrap();

        let received: Arc<Mutex<Vec<Value>>> = Arc::new(Mutex::new(Vec::new()));
        let live_states: Arc<Mutex<Vec<Value>>> = Arc::new(Mutex::new(Vec::new()));
        let received_bg = Arc::clone(&received);
        let live_bg = Arc::clone(&live_states);
        let meetings_bg = meetings_dir.clone();

        let server = MockServer::start("tok", move |method, path, auth, body| {
            if auth != "Bearer tok" {
                return (401, "application/json".into(), br#"{"error":"unauthorized"}"#.to_vec());
            }
            match (method, path) {
                ("GET", "/api/app") => {
                    (200, "application/json".into(), br#"{"version":"0.1.0","state":"idle"}"#.to_vec())
                }
                ("POST", "/api/meetings/files") => {
                    let body = body.unwrap();
                    received_bg.lock().unwrap().push(body.clone());
                    let stem = Path::new(body["path"].as_str().unwrap()).file_stem().unwrap().to_str().unwrap();
                    let name = format!("2026-12-10 15-30 {stem}");
                    let folder = meetings_bg.join(&name);
                    fs::create_dir_all(&folder).unwrap();
                    let transcript = json!({
                        "started": "2026-12-10T15:30:07",
                        "names": {},
                        "entries": [
                            {"id": 0, "track": "them", "speaker": 0, "start": 2.0, "end": 5.0, "text": "hello", "english": "", "words": []}
                        ]
                    });
                    fs::write(folder.join("transcript.json"), transcript.to_string()).unwrap();
                    *live_bg.lock().unwrap() = vec![
                        json!({"id": name, "status": "Reading the file", "progress": 0.0, "warning": null}),
                        json!({"id": name, "status": "Transcribing", "progress": 0.5, "warning": "Speakers aren't told apart"}),
                        json!({"id": name, "status": "Transcribing", "progress": 0.5, "warning": "Speakers aren't told apart"}),
                    ];
                    (202, "application/json".into(), Vec::new())
                }
                ("GET", "/api/meetings/live") => {
                    let mut states = live_bg.lock().unwrap();
                    let next = if states.is_empty() { Value::Null } else { states.remove(0) };
                    (200, "application/json".into(), json!({"meeting": next}).to_string().into_bytes())
                }
                _ => (404, "application/json".into(), br#"{"error":"not found"}"#.to_vec()),
            }
        });

        let app = RunningApp::new(server.port, &server.token);
        let library = MeetingLibrary::new(move || meetings_dir.clone());
        let mut reported = Vec::new();
        let meeting = transcribe_with(
            &app,
            &library,
            &interview,
            "ur",
            &mut |status| reported.push(status.to_owned()),
            &|| false,
            &mut |_| true,
        )
        .unwrap();

        assert_eq!(meeting.id, "20261210-153007");
        assert_eq!(meeting.title(), "2026-12-10 15-30 interview");
        assert_eq!(reported, vec!["Reading the file 0%", "Transcribing 50% (Speakers aren't told apart)"]);
        assert_eq!(*received.lock().unwrap(), vec![json!({"path": interview.to_string_lossy(), "language": "ur"})]);
    }
}
