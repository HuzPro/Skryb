//! Lazy llama-server child process lifecycle, loopback HTTP client and device listing.

use std::collections::BTreeMap;
use std::fmt;
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufRead, BufReader, Read, Seek, SeekFrom, Write};
use std::net::{Ipv4Addr, SocketAddr, TcpListener, TcpStream};
use std::os::windows::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde_json::{Map, Value, json};
use windows::Win32::Security::Cryptography::{BCRYPT_USE_SYSTEM_PREFERRED_RNG, BCryptGenRandom};

use crate::unpoisoned;
use crate::win32_job::bind_to_app_lifetime;
use crate::words::{IN_THE_LOGS, in_words};

const CREATE_NO_WINDOW: u32 = 0x0800_0000;
// One slot of 4096 tokens holds the longest gloss call (48 words) with its prompt.
pub const BASE_FLAGS: [&str; 7] = ["-c", "4096", "-np", "1", "--no-webui", "--offline", "--jinja"];
pub const READINESS_TIMEOUT: Duration = Duration::from_secs(180);
pub const REQUEST_TIMEOUT: Duration = Duration::from_secs(180);
const LIST_TIMEOUT: Duration = Duration::from_secs(60);
const HEALTH_POLL: Duration = Duration::from_millis(30);
const HEALTH_TIMEOUT: Duration = Duration::from_secs(1);
const KILL_WAIT: Duration = Duration::from_secs(5);
const LOG_TAIL_BYTES: usize = 16_384;
const MAX_ANSWER_BYTES: usize = 4_000_000;
const MAX_HEAD_BYTES: usize = 64 * 1024;
const CRASHED: u32 = 0xC000_0000;
const READ_AT_ONCE: usize = 4 << 20;
const STOPPED: &str = "The translation model was stopped. Try again in a moment.";

/// Failure starting or querying the local translation server; `Display` is a sentence for people.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ServerError(pub String);

impl fmt::Display for ServerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for ServerError {}

/// Loopback URL and bearer API key for a running `llama-server` process.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Endpoint {
    pub base_url: String,
    pub api_key: String,
}

/// Parameters required to start `llama-server.exe`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ServerLaunch {
    pub runtime: PathBuf,
    pub model: PathBuf,
    pub flags: Vec<String>,
    pub env: BTreeMap<String, String>,
}

/// Device where the translation model actually runs (`GPU`, `NPU` or `CPU`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Device {
    pub kind: String,
    pub name: String,
}

/// One offload device parsed from `llama-server --list-devices`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ListedDevice {
    pub id: String,
    pub name: String,
    pub mib: u64,
}

/// Handle to a spawned `llama-server` child process.
pub trait ChildProcess: Send {
    fn pid(&self) -> u32;
    fn poll(&mut self) -> Option<u32>;
    fn wait(&mut self, timeout: Option<Duration>) -> io::Result<u32>;
    fn kill(&mut self) -> io::Result<()>;
}

/// Spawn function producing a [`ChildProcess`].
pub type StartChild =
    Box<dyn Fn(&[String], &BTreeMap<String, String>, File, &Path) -> io::Result<Box<dyn ChildProcess>> + Send + Sync>;

/// Managed `llama-server` backend behind [`crate::TranslationService`].
pub trait Server: Send + Sync {
    fn endpoint(&self) -> Result<Endpoint, ServerError>;
    fn stop(&self);
}

struct StdChild(Child);

impl ChildProcess for StdChild {
    fn pid(&self) -> u32 {
        self.0.id()
    }

    fn poll(&mut self) -> Option<u32> {
        self.0.try_wait().ok().flatten().map(|status| status.code().unwrap_or(0) as u32)
    }

    fn wait(&mut self, timeout: Option<Duration>) -> io::Result<u32> {
        let Some(timeout) = timeout else {
            return self.0.wait().map(|status| status.code().unwrap_or(0) as u32);
        };
        let deadline = Instant::now() + timeout;
        loop {
            if let Some(status) = self.0.try_wait()? {
                return Ok(status.code().unwrap_or(0) as u32);
            }
            if Instant::now() >= deadline {
                return Err(io::Error::new(io::ErrorKind::TimedOut, "process did not exit in time"));
            }
            std::thread::sleep(Duration::from_millis(10));
        }
    }

    fn kill(&mut self) -> io::Result<()> {
        self.0.kill()
    }
}

fn popen(
    args: &[String],
    env: &BTreeMap<String, String>,
    stdout: File,
    cwd: &Path,
) -> io::Result<Box<dyn ChildProcess>> {
    let stderr = stdout.try_clone()?;
    let child = Command::new(&args[0])
        .args(&args[1..])
        .env_clear()
        .envs(env)
        .stdin(Stdio::null())
        .stdout(Stdio::from(stdout))
        .stderr(Stdio::from(stderr))
        .current_dir(cwd)
        .creation_flags(CREATE_NO_WINDOW)
        .spawn()?;
    Ok(Box::new(StdChild(child)))
}

/// Parse `(id, name, MiB)` entries from `llama-server --list-devices` output.
pub fn parse_devices(output: &str) -> Vec<ListedDevice> {
    let mut devices = Vec::new();
    for line in output.lines() {
        let trimmed = line.trim_start();
        let Some((key, rest)) = trimmed.split_once(':') else { continue };
        let key_chars = key.chars().count();
        let valid_key = key_chars >= 2
            && key.chars().all(|c| c.is_alphanumeric() || c == '_')
            && key.chars().last().is_some_and(|c| c.is_ascii_digit());
        if !valid_key {
            continue;
        }
        let rest = rest.trim_start();
        if let Some((name, mib)) = parse_name_and_mib(rest) {
            devices.push(ListedDevice { id: key.to_owned(), name: name.to_owned(), mib });
        }
    }
    devices
}

fn parse_name_and_mib(rest: &str) -> Option<(&str, u64)> {
    for (open_idx, _) in rest.match_indices('(') {
        let after = &rest[open_idx + 1..];
        let digits_len = after.bytes().take_while(u8::is_ascii_digit).count();
        if digits_len == 0 {
            continue;
        }
        if !after[digits_len..].starts_with(" MiB") {
            continue;
        }
        let name = rest[..open_idx].trim_end();
        if name.is_empty() {
            continue;
        }
        let mib = after[..digits_len].parse().ok()?;
        return Some((name, mib));
    }
    None
}

/// Run `llama-server --list-devices` and return every offload device it reports.
pub fn list_devices(runtime: &Path, env: &BTreeMap<String, String>) -> Result<Vec<ListedDevice>, ServerError> {
    let merged = merge_env(env, None);
    let cwd = runtime.parent().unwrap_or_else(|| Path::new("."));
    let output = run_listing(runtime, &merged, cwd)
        .map_err(|error| ServerError(format!("Skryb couldn't check your graphics card. {}", in_words(&error))))?;
    Ok(parse_devices(&output))
}

/// Do `work` and use its time to read `file` from its start into Windows' memory of recent files, where a server that
/// loads it next finds it.
pub(crate) fn while_reading<T>(file: &Path, work: impl FnOnce() -> T) -> T {
    let is_done = AtomicBool::new(false);
    std::thread::scope(|scope| {
        scope.spawn(|| {
            let Ok(mut file) = File::open(file) else { return };
            let mut piece = vec![0; READ_AT_ONCE];
            while !is_done.load(Ordering::Acquire) {
                if !file.read(&mut piece).is_ok_and(|read| read > 0) {
                    break;
                }
            }
        });
        let result = work();
        is_done.store(true, Ordering::Release);
        result
    })
}

fn run_listing(runtime: &Path, env: &BTreeMap<String, String>, cwd: &Path) -> io::Result<String> {
    let mut child = Command::new(runtime)
        .arg("--list-devices")
        .env_clear()
        .envs(env)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .current_dir(cwd)
        .creation_flags(CREATE_NO_WINDOW)
        .spawn()?;
    let stdout = child.stdout.take();
    let stderr = child.stderr.take();
    let read_out = std::thread::spawn(move || read_pipe(stdout));
    let read_err = std::thread::spawn(move || read_pipe(stderr));
    let deadline = Instant::now() + LIST_TIMEOUT;
    let timed_out = loop {
        if child.try_wait()?.is_some() {
            break false;
        }
        if Instant::now() >= deadline {
            let _ = child.kill();
            let _ = child.wait();
            break true;
        }
        std::thread::sleep(Duration::from_millis(20));
    };
    let mut combined = read_out.join().unwrap_or_default();
    combined.push_str(&read_err.join().unwrap_or_default());
    if timed_out {
        return Err(io::Error::new(io::ErrorKind::TimedOut, "device listing timed out"));
    }
    Ok(combined)
}

fn read_pipe(pipe: Option<impl Read>) -> String {
    let Some(mut pipe) = pipe else { return String::new() };
    let mut bytes = Vec::new();
    let _ = pipe.read_to_end(&mut bytes);
    String::from_utf8_lossy(&bytes).into_owned()
}

/// Read up to the last 16 KiB of `path`, or empty text on error.
pub fn log_tail(path: &Path) -> String {
    let Ok(mut file) = File::open(path) else { return String::new() };
    let Ok(len) = file.seek(SeekFrom::End(0)) else { return String::new() };
    let start = len.saturating_sub(LOG_TAIL_BYTES as u64);
    if file.seek(SeekFrom::Start(start)).is_err() {
        return String::new();
    }
    let mut bytes = Vec::new();
    if file.read_to_end(&mut bytes).is_err() {
        return String::new();
    }
    String::from_utf8_lossy(&bytes).into_owned()
}

fn last_line(text: &str) -> &str {
    text.lines().rev().map(str::trim).find(|line| !line.is_empty()).unwrap_or("")
}

fn free_port() -> io::Result<u16> {
    let probe = TcpListener::bind((Ipv4Addr::LOCALHOST, 0))?;
    Ok(probe.local_addr()?.port())
}

fn random_api_key() -> io::Result<String> {
    let mut bytes = [0u8; 32];
    // SAFETY: `BCryptGenRandom` writes only into `bytes`.
    unsafe { BCryptGenRandom(None, &mut bytes, BCRYPT_USE_SYSTEM_PREFERRED_RNG) }
        .ok()
        .map_err(|error| io::Error::from_raw_os_error(error.code().0))?;
    Ok(encode_base64_url_nopad(&bytes))
}

fn encode_base64_url_nopad(bytes: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b0 = u32::from(chunk[0]);
        let b1 = u32::from(*chunk.get(1).unwrap_or(&0));
        let b2 = u32::from(*chunk.get(2).unwrap_or(&0));
        let triple = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((triple >> 18) & 0x3f) as usize] as char);
        out.push(TABLE[((triple >> 12) & 0x3f) as usize] as char);
        if chunk.len() > 1 {
            out.push(TABLE[((triple >> 6) & 0x3f) as usize] as char);
        }
        if chunk.len() > 2 {
            out.push(TABLE[(triple & 0x3f) as usize] as char);
        }
    }
    out
}

fn merge_env(extra: &BTreeMap<String, String>, api_key: Option<&str>) -> BTreeMap<String, String> {
    let mut merged: BTreeMap<String, String> =
        std::env::vars_os().filter_map(|(k, v)| Some((k.into_string().ok()?, v.into_string().ok()?))).collect();
    let set_ci = |map: &mut BTreeMap<String, String>, key: &str, value: String| {
        let existing: Vec<String> = map.keys().filter(|k| k.eq_ignore_ascii_case(key)).cloned().collect();
        for old in existing {
            map.remove(&old);
        }
        map.insert(key.to_owned(), value);
    };
    for (key, value) in extra {
        set_ci(&mut merged, key, value.clone());
    }
    if let Some(api_key) = api_key {
        set_ci(&mut merged, "LLAMA_API_KEY", api_key.to_owned());
    }
    merged
}

fn kill_child(child: &mut dyn ChildProcess) {
    if child.poll().is_some() {
        return;
    }
    if let Err(error) = child.kill().and_then(|()| child.wait(Some(KILL_WAIT)).map(drop)) {
        log::warn!("Could not stop the translation server: {error}");
    }
}

/// Check `GET /health` directly on loopback, bypassing any system proxy.
pub fn is_healthy(endpoint: &Endpoint) -> bool {
    loopback_request(&endpoint.base_url, "GET", "/health", &endpoint.api_key, None, HEALTH_TIMEOUT, 64 * 1024)
        .is_ok_and(|(status, _)| status == 200)
}

/// One `llama-server` child process started lazily by the first `endpoint()` call.
pub struct LlamaServer {
    launch: Box<dyn Fn() -> Result<ServerLaunch, ServerError> + Send + Sync>,
    pub log_path: PathBuf,
    start_child: StartChild,
    is_healthy: Box<dyn Fn(&Endpoint) -> bool + Send + Sync>,
    bind: Box<dyn Fn(u32) -> io::Result<()> + Send + Sync>,
    readiness_timeout: Duration,
    poll_interval: Duration,
    state: Mutex<Running>,
    /// How often it was stopped. A load that is under way holds `state`, and finds out here.
    stops: AtomicU64,
}

#[derive(Default)]
struct Running {
    child: Option<Box<dyn ChildProcess>>,
    endpoint: Option<Endpoint>,
}

impl LlamaServer {
    /// Construct a lazily-started `llama-server` manager.
    pub fn new(
        launch: impl Fn() -> Result<ServerLaunch, ServerError> + Send + Sync + 'static,
        log_path: PathBuf,
    ) -> Self {
        Self {
            launch: Box::new(launch),
            log_path,
            start_child: Box::new(popen),
            is_healthy: Box::new(is_healthy),
            bind: Box::new(bind_to_app_lifetime),
            readiness_timeout: READINESS_TIMEOUT,
            poll_interval: HEALTH_POLL,
            state: Mutex::default(),
            stops: AtomicU64::new(0),
        }
    }

    pub fn with_start_child(mut self, start_child: StartChild) -> Self {
        self.start_child = start_child;
        self
    }

    pub fn with_is_healthy(mut self, is_healthy: impl Fn(&Endpoint) -> bool + Send + Sync + 'static) -> Self {
        self.is_healthy = Box::new(is_healthy);
        self
    }

    pub fn with_bind(mut self, bind: impl Fn(u32) -> io::Result<()> + Send + Sync + 'static) -> Self {
        self.bind = Box::new(bind);
        self
    }

    pub fn with_readiness_timeout(mut self, timeout: Duration) -> Self {
        self.readiness_timeout = timeout;
        self
    }

    pub fn with_poll_interval(mut self, interval: Duration) -> Self {
        self.poll_interval = interval;
        self
    }

    fn spawn(&self, launch: &ServerLaunch, endpoint: &Endpoint) -> Result<Box<dyn ChildProcess>, ServerError> {
        self.start_logged(launch, endpoint)
            .map_err(|error| ServerError(format!("Windows couldn't run the translation model. {}", in_words(&error))))
    }

    fn start_logged(&self, launch: &ServerLaunch, endpoint: &Endpoint) -> io::Result<Box<dyn ChildProcess>> {
        let port = endpoint.base_url.rsplit_once(':').map_or("0", |(_, port)| port);
        let mut args = vec![
            launch.runtime.to_string_lossy().into_owned(),
            "-m".to_owned(),
            launch.model.to_string_lossy().into_owned(),
            "--host".to_owned(),
            "127.0.0.1".to_owned(),
            "--port".to_owned(),
            port.to_owned(),
        ];
        args.extend(BASE_FLAGS.iter().map(|flag| (*flag).to_owned()));
        args.extend(launch.flags.iter().cloned());
        if let Some(parent) = self.log_path.parent() {
            fs::create_dir_all(parent)?;
        }
        let mut log = OpenOptions::new().create(true).append(true).open(&self.log_path)?;
        writeln!(log, "\n=== {} starting: {}", utc_iso_now(), args.join(" "))?;
        log.flush()?;
        let env = merge_env(&launch.env, Some(&endpoint.api_key));
        let cwd = launch.runtime.parent().unwrap_or_else(|| Path::new("."));
        (self.start_child)(&args, &env, log, cwd)
    }

    fn bind_quietly(&self, child: &dyn ChildProcess) {
        if let Err(error) = (self.bind)(child.pid()) {
            log::warn!("The translation server is not tied to the app's lifetime: {error}");
        }
    }

    fn wait_until_healthy(
        &self,
        child: &mut dyn ChildProcess,
        endpoint: &Endpoint,
        stops: u64,
    ) -> Result<(), ServerError> {
        let deadline = Instant::now() + self.readiness_timeout;
        while Instant::now() < deadline {
            if let Some(ended) = child.poll() {
                if ended & CRASHED == CRASHED {
                    return Err(ServerError(
                        "The translation model crashed while it was loading. If it runs on your graphics card, a newer driver may help."
                            .into(),
                    ));
                }
                let tail = log_tail(&self.log_path);
                log::warn!("The translation server ended with {ended}. Its last line: {}", last_line(&tail));
                return Err(ServerError(format!("The translation model stopped while it was loading. {IN_THE_LOGS}")));
            }
            if self.stops.load(Ordering::Acquire) != stops {
                kill_child(child);
                return Err(ServerError(STOPPED.into()));
            }
            if (self.is_healthy)(endpoint) {
                return Ok(());
            }
            std::thread::sleep(self.poll_interval);
        }
        kill_child(child);
        Err(ServerError(format!(
            "The translation model took more than {} seconds to load.",
            format_seconds(self.readiness_timeout)
        )))
    }
}

impl Server for LlamaServer {
    fn endpoint(&self) -> Result<Endpoint, ServerError> {
        let mut guard = unpoisoned(&self.state);
        let state = &mut *guard;
        if let (Some(child), Some(endpoint)) = (state.child.as_mut(), state.endpoint.as_ref())
            && child.poll().is_none()
        {
            return Ok(endpoint.clone());
        }
        state.child = None;
        state.endpoint = None;
        let stops = self.stops.load(Ordering::Acquire);
        let launch = (self.launch)()?;
        let port = free_port().map_err(|error| {
            ServerError(format!("Windows couldn't run the translation model. {}", in_words(&error)))
        })?;
        let api_key = random_api_key().map_err(|error| {
            ServerError(format!("Windows couldn't run the translation model. {}", in_words(&error)))
        })?;
        let endpoint = Endpoint { base_url: format!("http://127.0.0.1:{port}"), api_key };
        let mut child = self.spawn(&launch, &endpoint)?;
        self.bind_quietly(child.as_ref());
        self.wait_until_healthy(child.as_mut(), &endpoint, stops)?;
        state.child = Some(child);
        state.endpoint = Some(endpoint.clone());
        Ok(endpoint)
    }

    fn stop(&self) {
        self.stops.fetch_add(1, Ordering::AcqRel);
        let child = {
            let mut state = unpoisoned(&self.state);
            state.endpoint = None;
            state.child.take()
        };
        if let Some(mut child) = child {
            kill_child(child.as_mut());
        }
    }
}

impl Drop for LlamaServer {
    fn drop(&mut self) {
        self.stop();
    }
}

fn format_seconds(duration: Duration) -> String {
    let secs = duration.as_secs_f64();
    if secs.fract() == 0.0 {
        format!("{}", secs as u64)
    } else {
        let text = format!("{secs:.6}");
        text.trim_end_matches('0').trim_end_matches('.').to_owned()
    }
}

fn utc_iso_now() -> String {
    let since = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default();
    let total_secs = since.as_secs();
    let days = (total_secs / 86_400) as i64;
    let rem = (total_secs % 86_400) as u32;
    let (year, month, day) = civil_from_days(days);
    format!(
        "{year:04}-{month:02}-{day:02}T{:02}:{:02}:{:02}.{:06}+00:00",
        rem / 3600,
        (rem / 60) % 60,
        rem % 60,
        since.subsec_micros(),
    )
}

fn civil_from_days(days_since_epoch: i64) -> (i64, u32, u32) {
    let z = days_since_epoch + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = mp + if mp < 10 { 3 } else { -9 };
    (y + i64::from(m <= 2), m as u32, d as u32)
}

/// Send one greedy chat completion request, optionally constrained by a GBNF grammar.
pub fn chat(
    endpoint: &Endpoint,
    prompt: &str,
    max_tokens: usize,
    grammar: Option<&str>,
    timeout: Duration,
    options: Option<&BTreeMap<String, String>>,
) -> Result<String, ServerError> {
    let mut payload = Map::new();
    payload.insert("messages".into(), json!([{"role": "user", "content": prompt}]));
    payload.insert("temperature".into(), json!(0));
    payload.insert("max_tokens".into(), json!(max_tokens));
    payload.insert("cache_prompt".into(), json!(true));
    if let Some(grammar) = grammar {
        payload.insert("grammar".into(), json!(grammar));
    }
    if let Some(options) = options.filter(|opts| !opts.is_empty()) {
        payload.insert("chat_template_kwargs".into(), json!(options));
    }
    let body_bytes = serde_json::to_vec(&payload)
        .map_err(|_| ServerError("Skryb couldn't read the translation model's answer.".into()))?;
    let (status, answer) = loopback_request(
        &endpoint.base_url,
        "POST",
        "/v1/chat/completions",
        &endpoint.api_key,
        Some(&body_bytes),
        timeout,
        MAX_ANSWER_BYTES,
    )
    .map_err(|error| {
        log::warn!("The translation server didn't answer: {error}");
        ServerError("The translation model didn't answer. Try again in a moment.".into())
    })?;
    if status != 200 {
        log::warn!("The translation server didn't answer: HTTP {status}");
        return Err(ServerError("The translation model didn't answer. Try again in a moment.".into()));
    }
    content_of(&answer, grammar.is_some())
}

fn content_of(body: &[u8], locked: bool) -> Result<String, ServerError> {
    let (finish_reason, content, reasoning) =
        first_choice(body).ok_or_else(|| ServerError("Skryb couldn't read the translation model's answer.".into()))?;
    // Jais-3's template opens a thinking block before every answer; a grammar-locked answer
    // cannot close it first, so llama.cpp files the whole answer under reasoning_content.
    let chosen = if locked && is_empty_value(&content) { reasoning } else { content };
    let finish_ok = finish_reason.as_str() == Some("stop");
    let Some(text) = chosen.as_str().filter(|_| finish_ok) else {
        log::warn!("The translation model's answer ended because of: {finish_reason}");
        return Err(ServerError("The translation model's answer was cut short.".into()));
    };
    Ok(text.to_owned())
}

fn is_empty_value(value: &Value) -> bool {
    match value {
        Value::Null => true,
        Value::String(text) => text.is_empty(),
        _ => false,
    }
}

fn first_choice(body: &[u8]) -> Option<(Value, Value, Value)> {
    let parsed: Value = serde_json::from_slice(body).ok()?;
    let choice = parsed.get("choices")?.as_array()?.first()?.as_object()?;
    let finish_reason = choice.get("finish_reason")?.clone();
    let message = choice.get("message")?.as_object()?;
    let content = message.get("content")?.clone();
    let reasoning = message.get("reasoning_content").cloned().unwrap_or(Value::Null);
    Some((finish_reason, content, reasoning))
}

fn parse_loopback_addr(base_url: &str) -> io::Result<(SocketAddr, String)> {
    let rest = base_url
        .strip_prefix("http://")
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "unsupported URL scheme"))?;
    let host_port = rest.split('/').next().unwrap_or(rest);
    let (host, port_str) =
        host_port.rsplit_once(':').ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "missing port"))?;
    let ip: Ipv4Addr = if host.eq_ignore_ascii_case("localhost") {
        Ipv4Addr::LOCALHOST
    } else {
        host.parse().map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "invalid loopback host"))?
    };
    let port: u16 = port_str.parse().map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "invalid port"))?;
    Ok((SocketAddr::from((ip, port)), format!("{host}:{port}")))
}

fn loopback_request(
    base_url: &str,
    method: &str,
    path: &str,
    api_key: &str,
    body: Option<&[u8]>,
    timeout: Duration,
    max_body: usize,
) -> io::Result<(u16, Vec<u8>)> {
    let (addr, host_header) = parse_loopback_addr(base_url)?;
    let mut stream = TcpStream::connect_timeout(&addr, timeout)?;
    stream.set_nodelay(true)?;
    stream.set_read_timeout(Some(timeout))?;
    stream.set_write_timeout(Some(timeout))?;

    let mut head = format!(
        "{method} {path} HTTP/1.1\r\nHost: {host_header}\r\nAuthorization: Bearer {api_key}\r\nConnection: close\r\n"
    );
    if let Some(body) = body {
        head.push_str(&format!("Content-Type: application/json\r\nContent-Length: {}\r\n\r\n", body.len()));
        stream.write_all(head.as_bytes())?;
        stream.write_all(body)?;
    } else {
        head.push_str("\r\n");
        stream.write_all(head.as_bytes())?;
    }
    stream.flush()?;

    let mut reader = BufReader::new(stream);
    let (status, content_length, chunked) = read_response_head(&mut reader)?;
    let response_body = if chunked {
        read_chunked_body(&mut reader, max_body)?
    } else if let Some(length) = content_length {
        if length > max_body as u64 {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "Its answer was too long."));
        }
        let mut buf = vec![0u8; length as usize];
        reader.read_exact(&mut buf)?;
        buf
    } else {
        let mut buf = Vec::new();
        reader.take((max_body + 1) as u64).read_to_end(&mut buf)?;
        if buf.len() > max_body {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "Its answer was too long."));
        }
        buf
    };
    Ok((status, response_body))
}

fn read_response_head(reader: &mut impl BufRead) -> io::Result<(u16, Option<u64>, bool)> {
    let mut head_read = 0usize;
    let mut line = String::new();
    let n = read_bounded_line(reader, &mut line, &mut head_read)?;
    if n == 0 {
        return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "empty HTTP response"));
    }
    let status: u16 = line
        .split_whitespace()
        .nth(1)
        .and_then(|code| code.parse().ok())
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "malformed HTTP status line"))?;
    let mut content_length = None;
    let mut chunked = false;
    loop {
        line.clear();
        let n = read_bounded_line(reader, &mut line, &mut head_read)?;
        if n == 0 {
            return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "truncated HTTP headers"));
        }
        let trimmed = line.trim_end_matches(['\r', '\n']);
        if trimmed.is_empty() {
            return Ok((status, content_length, chunked));
        }
        if let Some((name, value)) = trimmed.split_once(':') {
            let value = value.trim();
            if name.eq_ignore_ascii_case("content-length") {
                content_length = Some(
                    value
                        .parse()
                        .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "malformed Content-Length"))?,
                );
            } else if name.eq_ignore_ascii_case("transfer-encoding") && value.to_ascii_lowercase().contains("chunked") {
                chunked = true;
            }
        }
    }
}

fn read_bounded_line(reader: &mut impl BufRead, line: &mut String, head_read: &mut usize) -> io::Result<usize> {
    let remaining = MAX_HEAD_BYTES.saturating_sub(*head_read);
    let mut limited = reader.take(remaining as u64);
    let n = limited.read_line(line)?;
    *head_read += n;
    if n > 0 && !line.ends_with('\n') && *head_read >= MAX_HEAD_BYTES {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "HTTP response headers too large"));
    }
    Ok(n)
}

fn read_chunked_body(reader: &mut impl BufRead, max_body: usize) -> io::Result<Vec<u8>> {
    let mut out = Vec::new();
    let mut line = String::new();
    let mut meta_read = 0usize;
    loop {
        line.clear();
        if read_bounded_line(reader, &mut line, &mut meta_read)? == 0 {
            return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "truncated chunked body"));
        }
        let size_hex = line.trim_end_matches(['\r', '\n']).split(';').next().unwrap_or("").trim();
        let size = usize::from_str_radix(size_hex, 16)
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "invalid chunk size"))?;
        if size == 0 {
            loop {
                line.clear();
                let n = read_bounded_line(reader, &mut line, &mut meta_read)?;
                if n == 0 || line.trim_end_matches(['\r', '\n']).is_empty() {
                    return Ok(out);
                }
            }
        }
        if out.len().saturating_add(size) > max_body {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "Its answer was too long."));
        }
        let start = out.len();
        out.resize(start + size, 0);
        reader.read_exact(&mut out[start..])?;
        let mut crlf = [0u8; 2];
        reader.read_exact(&mut crlf)?;
        if crlf != *b"\r\n" {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "malformed chunk delimiter"));
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::VecDeque;
    use std::sync::Arc;
    use std::sync::atomic::AtomicU32;

    use super::*;
    use crate::gloss::gloss_grammar;
    use crate::testing::{FakeLlamaServer, Scratch};

    #[derive(Clone)]
    struct FakeChildState {
        pid: u32,
        exit_code: Arc<Mutex<Option<u32>>>,
        killed: Arc<AtomicBool>,
    }

    impl FakeChildState {
        fn new(pid: u32, exits_with: Option<u32>) -> Self {
            Self { pid, exit_code: Arc::new(Mutex::new(exits_with)), killed: Arc::new(AtomicBool::new(false)) }
        }

        fn set_exit(&self, code: u32) {
            *unpoisoned(&self.exit_code) = Some(code);
        }

        fn is_killed(&self) -> bool {
            self.killed.load(Ordering::Acquire)
        }
    }

    struct FakeChild(FakeChildState);

    impl ChildProcess for FakeChild {
        fn pid(&self) -> u32 {
            self.0.pid
        }

        fn poll(&mut self) -> Option<u32> {
            *unpoisoned(&self.0.exit_code)
        }

        fn wait(&mut self, _timeout: Option<Duration>) -> io::Result<u32> {
            Ok(unpoisoned(&self.0.exit_code).unwrap_or(0))
        }

        fn kill(&mut self) -> io::Result<()> {
            self.0.killed.store(true, Ordering::Release);
            *unpoisoned(&self.0.exit_code) = Some(9);
            Ok(())
        }
    }

    type SpawnCall = (Vec<String>, BTreeMap<String, String>);

    struct Starts {
        children: Mutex<VecDeque<FakeChildState>>,
        calls: Mutex<Vec<SpawnCall>>,
    }

    impl Starts {
        fn new(children: Vec<FakeChildState>) -> Arc<Self> {
            Arc::new(Self { children: Mutex::new(children.into()), calls: Mutex::default() })
        }

        fn calls(&self) -> Vec<SpawnCall> {
            unpoisoned(&self.calls).clone()
        }
    }

    fn make_server(
        dir: &Path,
        starts: &Arc<Starts>,
        healthy: bool,
        timeout: Duration,
    ) -> (LlamaServer, Arc<Mutex<Vec<u32>>>) {
        let bound = Arc::new(Mutex::new(Vec::new()));
        let launch = ServerLaunch {
            runtime: dir.join("llama-server.exe"),
            model: dir.join("model.gguf"),
            flags: vec!["--device".into(), "ROCm0".into()],
            env: BTreeMap::from([("PATH".into(), "rocm".into())]),
        };
        let starts_clone = Arc::clone(starts);
        let start_child: StartChild = Box::new(move |args, env, mut stdout, _cwd| {
            unpoisoned(&starts_clone.calls).push((args.to_vec(), env.clone()));
            writeln!(stdout, "model loading")?;
            stdout.flush()?;
            let next = unpoisoned(&starts_clone.children).pop_front().expect("test child");
            Ok(Box::new(FakeChild(next)))
        });
        let bound_clone = Arc::clone(&bound);
        let server = LlamaServer::new(move || Ok(launch.clone()), dir.join("logs").join("translation-server.log"))
            .with_start_child(start_child)
            .with_is_healthy(move |_| healthy)
            .with_bind(move |pid| {
                unpoisoned(&bound_clone).push(pid);
                Ok(())
            })
            .with_readiness_timeout(timeout)
            .with_poll_interval(Duration::from_millis(1));
        (server, bound)
    }

    #[test]
    fn nothing_starts_until_the_first_request_asks_for_the_server() {
        let dir = Scratch::new();
        let starts = Starts::new(vec![FakeChildState::new(41, None)]);
        let (llama, _bound) = make_server(&dir, &starts, true, Duration::from_secs(5));
        assert!(starts.calls().is_empty());
        llama.endpoint().unwrap();
        assert_eq!(starts.calls().len(), 1);
    }

    #[test]
    fn a_running_server_is_reused_by_every_later_request() {
        let dir = Scratch::new();
        let starts = Starts::new(vec![FakeChildState::new(41, None)]);
        let (llama, _bound) = make_server(&dir, &starts, true, Duration::from_secs(5));
        assert_eq!(llama.endpoint().unwrap(), llama.endpoint().unwrap());
        assert_eq!(starts.calls().len(), 1);
    }

    #[test]
    fn a_server_that_died_is_started_again_by_the_next_request() {
        let dir = Scratch::new();
        let (first, second) = (FakeChildState::new(41, None), FakeChildState::new(42, None));
        let starts = Starts::new(vec![first.clone(), second]);
        let (llama, bound) = make_server(&dir, &starts, true, Duration::from_secs(5));
        llama.endpoint().unwrap();
        first.set_exit(3);
        llama.endpoint().unwrap();
        assert_eq!(starts.calls().len(), 2);
        assert_eq!(*unpoisoned(&bound), [41, 42]);
    }

    #[test]
    fn the_child_gets_the_model_device_and_loopback_port_but_its_key_only_in_its_environment() {
        let dir = Scratch::new();
        let starts = Starts::new(vec![FakeChildState::new(41, None)]);
        let (llama, bound) = make_server(&dir, &starts, true, Duration::from_secs(5));
        let endpoint = llama.endpoint().unwrap();
        let calls = starts.calls();
        let (args, env) = &calls[0];
        let port = endpoint.base_url.rsplit_once(':').unwrap().1;
        assert_eq!(
            &args[..3],
            &[
                dir.join("llama-server.exe").to_string_lossy().into_owned(),
                "-m".into(),
                dir.join("model.gguf").to_string_lossy().into_owned()
            ]
        );
        assert_eq!(&args[3..7], &["--host", "127.0.0.1", "--port", port]);
        let mut expected_tail: Vec<String> = BASE_FLAGS.iter().map(|s| (*s).to_owned()).collect();
        expected_tail.extend(["--device".into(), "ROCm0".into()]);
        assert_eq!(&args[7..], expected_tail.as_slice());
        assert_eq!(env.get("LLAMA_API_KEY").map(String::as_str), Some(endpoint.api_key.as_str()));
        assert!(!args.join(" ").contains(&endpoint.api_key));
        assert_eq!(env.get("PATH").map(String::as_str), Some("rocm"));
        assert_eq!(*unpoisoned(&bound), [41]);
    }

    #[test]
    fn a_child_that_exits_while_loading_is_reported_and_the_end_of_its_log_is_kept() {
        let dir = Scratch::new();
        let starts = Starts::new(vec![FakeChildState::new(41, Some(1))]);
        let (llama, _bound) = make_server(&dir, &starts, false, Duration::from_secs(5));
        let failed = llama.endpoint().unwrap_err();
        assert_eq!(failed.0, format!("The translation model stopped while it was loading. {IN_THE_LOGS}"));
        assert_eq!(last_line(&log_tail(&llama.log_path)), "model loading");
    }

    #[test]
    fn a_child_that_crashes_with_a_windows_fault_code_mentions_the_driver() {
        let dir = Scratch::new();
        let starts = Starts::new(vec![FakeChildState::new(41, Some(0xC000_0005))]);
        let (llama, _bound) = make_server(&dir, &starts, false, Duration::from_secs(5));
        let failed = llama.endpoint().unwrap_err();
        assert!(failed.0.contains("crashed while it was loading") && failed.0.contains("newer driver"));
    }

    #[test]
    fn a_child_windows_refuses_to_run_is_reported_like_any_other_failed_start() {
        let dir = Scratch::new();
        let launch = ServerLaunch {
            runtime: dir.join("llama-server.exe"),
            model: dir.join("model.gguf"),
            flags: Vec::new(),
            env: BTreeMap::new(),
        };
        let llama =
            LlamaServer::new(move || Ok(launch.clone()), dir.join("log")).with_start_child(Box::new(|_, _, _, _| {
                Err(io::Error::new(io::ErrorKind::PermissionDenied, "Access is denied"))
            }));
        let failed = llama.endpoint().unwrap_err();
        assert!(
            failed.0.starts_with("Windows couldn't run the translation model. Windows won't let Skryb use that file"),
            "{}",
            failed.0
        );
    }

    #[test]
    fn a_child_that_never_becomes_healthy_is_stopped_and_reported() {
        let dir = Scratch::new();
        let child = FakeChildState::new(41, None);
        let starts = Starts::new(vec![child.clone()]);
        let (llama, _bound) = make_server(&dir, &starts, false, Duration::from_millis(50));
        let failed = llama.endpoint().unwrap_err();
        assert!(failed.0.contains("seconds to load"), "{}", failed.0);
        assert!(child.is_killed());
    }

    #[test]
    fn stopping_kills_the_child_and_the_next_request_starts_a_new_one() {
        let dir = Scratch::new();
        let (first, second) = (FakeChildState::new(41, None), FakeChildState::new(42, None));
        let starts = Starts::new(vec![first.clone(), second]);
        let (llama, _bound) = make_server(&dir, &starts, true, Duration::from_secs(5));
        llama.endpoint().unwrap();
        llama.stop();
        assert!(first.is_killed());
        llama.endpoint().unwrap();
        assert_eq!(starts.calls().len(), 2);
    }

    #[test]
    fn a_chat_answer_is_the_assistant_text() {
        let fake = FakeLlamaServer::start();
        let answer = chat(&fake.endpoint(), "Translate this:\n\nوين؟", 32, None, REQUEST_TIMEOUT, None).unwrap();
        assert_eq!(answer, "EN: وين؟");
        let requests = fake.requests();
        assert_eq!(requests[0]["temperature"], 0);
        assert_eq!(requests[0]["max_tokens"], 32);
    }

    #[test]
    fn chat_options_go_to_the_template_and_none_are_sent_by_default() {
        let fake = FakeLlamaServer::start();
        let options = BTreeMap::from([("reasoning_effort".into(), "low".into())]);
        chat(&fake.endpoint(), "Translate this:\n\nوين؟", 32, None, REQUEST_TIMEOUT, Some(&options)).unwrap();
        chat(&fake.endpoint(), "Translate this:\n\nوين؟", 32, None, REQUEST_TIMEOUT, None).unwrap();
        let requests = fake.requests();
        assert_eq!(requests[0]["chat_template_kwargs"], json!({"reasoning_effort": "low"}));
        assert!(requests[1].get("chat_template_kwargs").is_none());
    }

    #[test]
    fn a_chat_answer_cut_short_by_the_token_limit_is_refused() {
        let fake = FakeLlamaServer::start();
        fake.set_finish_reason("length");
        let error = chat(&fake.endpoint(), "Translate this:\n\nوين؟", 32, None, REQUEST_TIMEOUT, None).unwrap_err();
        assert!(error.0.contains("cut short"), "{}", error.0);
    }

    #[test]
    fn a_grammar_locked_answer_filed_as_reasoning_is_still_the_answer_but_free_text_reasoning_is_not() {
        let grammar = gloss_grammar(&["وين", "المفتاح؟"]);
        let fake = FakeLlamaServer::start();
        fake.set_answers_as_reasoning(true);
        let locked = chat(&fake.endpoint(), "Gloss this", 64, Some(&grammar), REQUEST_TIMEOUT, None).unwrap();
        assert_eq!(locked, r#"[{"w":"وين","g":"gloss of وين"},{"w":"المفتاح؟","g":"gloss of المفتاح؟"}]"#);
        let free = chat(&fake.endpoint(), "Translate this:\n\nوين؟", 32, None, REQUEST_TIMEOUT, None).unwrap();
        assert_eq!(free, "");
    }

    #[test]
    fn a_chat_with_the_wrong_key_or_no_server_is_refused() {
        let endpoint = {
            let fake = FakeLlamaServer::start();
            let wrong = Endpoint { base_url: fake.endpoint().base_url, api_key: "wrong".into() };
            let error = chat(&wrong, "hi", 8, None, REQUEST_TIMEOUT, None).unwrap_err();
            assert!(error.0.contains("didn't answer"), "{}", error.0);
            fake.endpoint()
        };
        let error = chat(&endpoint, "hi", 8, None, Duration::from_secs(1), None).unwrap_err();
        assert!(error.0.contains("didn't answer"), "{}", error.0);
    }

    #[test]
    fn health_check_and_chunked_and_oversized_responses_work_over_loopback() {
        let fake = FakeLlamaServer::start();
        assert!(is_healthy(&fake.endpoint()));
        assert!(!is_healthy(&Endpoint { base_url: fake.endpoint().base_url, api_key: "wrong".into() }));

        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
        let port = listener.local_addr().unwrap().port();
        let step = Arc::new(AtomicU32::new(0));
        let step_server = Arc::clone(&step);
        let handle = std::thread::spawn(move || {
            for mut stream in listener.incoming().flatten().take(2) {
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                let mut content_length = 0usize;
                let mut line = String::new();
                while reader.read_line(&mut line).unwrap_or(0) > 0 {
                    let trimmed = line.trim_end_matches(['\r', '\n']);
                    if trimmed.is_empty() {
                        break;
                    }
                    if let Some((name, value)) = trimmed.split_once(':')
                        && name.eq_ignore_ascii_case("content-length")
                    {
                        content_length = value.trim().parse().unwrap_or(0);
                    }
                    line.clear();
                }
                let mut body_in = vec![0u8; content_length];
                let _ = reader.read_exact(&mut body_in);
                if step_server.fetch_add(1, Ordering::SeqCst) == 0 {
                    let body = r#"{"choices":[{"finish_reason":"stop","message":{"content":"ok"}}]}"#;
                    let mid = body.len() / 2;
                    let reply = format!(
                        "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n{:x}\r\n{}\r\n{:x}\r\n{}\r\n0\r\n\r\n",
                        mid,
                        &body[..mid],
                        body.len() - mid,
                        &body[mid..]
                    );
                    let _ = stream.write_all(reply.as_bytes());
                } else {
                    let huge = MAX_ANSWER_BYTES + 1;
                    let reply = format!("HTTP/1.1 200 OK\r\nContent-Length: {huge}\r\nConnection: close\r\n\r\n");
                    let _ = stream.write_all(reply.as_bytes());
                }
                let _ = stream.flush();
            }
        });
        let endpoint = Endpoint { base_url: format!("http://127.0.0.1:{port}"), api_key: "k".into() };
        assert_eq!(chat(&endpoint, "hi", 8, None, Duration::from_secs(2), None).unwrap(), "ok");
        assert!(chat(&endpoint, "hi", 8, None, Duration::from_secs(2), None).is_err());
        handle.join().unwrap();
    }

    #[test]
    fn devices_are_read_from_the_builds_own_listing() {
        let listing = "Available devices:\n\
              ROCm0: AMD Radeon RX 9060 XT (16304 MiB, 16158 MiB free)\n\
              ROCm1: AMD Radeon(TM) Graphics (12455 MiB, 12172 MiB free)\n\
              OPENVINO0: GGML_OPENVINO_DEVICE=NPU (selected) - Intel(R) AI Boost (18000 MiB, 18000 MiB free)\n";
        assert_eq!(
            parse_devices(listing),
            vec![
                ListedDevice { id: "ROCm0".into(), name: "AMD Radeon RX 9060 XT".into(), mib: 16304 },
                ListedDevice { id: "ROCm1".into(), name: "AMD Radeon(TM) Graphics".into(), mib: 12455 },
                ListedDevice {
                    id: "OPENVINO0".into(),
                    name: "GGML_OPENVINO_DEVICE=NPU (selected) - Intel(R) AI Boost".into(),
                    mib: 18000,
                },
            ]
        );
    }

    #[test]
    fn a_build_that_lists_no_device_lists_nothing() {
        assert!(parse_devices("Available devices:\n  (none)\n").is_empty());
    }

    #[test]
    fn a_stop_ends_a_load_that_is_under_way_and_the_next_request_starts_afresh() {
        let dir = Scratch::new();
        let (first, second) = (FakeChildState::new(41, None), FakeChildState::new(42, Some(1)));
        let starts = Starts::new(vec![first.clone(), second]);
        let (llama, _bound) = make_server(&dir, &starts, false, Duration::from_secs(30));
        let began = Instant::now();
        std::thread::scope(|scope| {
            let loading = scope.spawn(|| llama.endpoint());
            while starts.calls().is_empty() && began.elapsed() < Duration::from_secs(5) {
                std::thread::sleep(Duration::from_millis(1));
            }
            llama.stop();
            assert_eq!(loading.join().unwrap(), Err(ServerError(STOPPED.into())));
        });
        assert!(first.is_killed());
        assert!(began.elapsed() < Duration::from_secs(5), "{:?}", began.elapsed());
        let failed = llama.endpoint().unwrap_err();
        assert!(failed.0.contains("stopped while it was loading"), "{failed}");
        assert_eq!(starts.calls().len(), 2);
    }
}
