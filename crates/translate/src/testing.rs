//! Shared test stand-ins: loopback fake llama-server, GBNF word extractor, ZIP builder and scratch folder.

use std::collections::HashSet;
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{Ipv4Addr, SocketAddr, TcpListener, TcpStream};
use std::ops::Deref;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;

use flate2::Compression;
use flate2::write::DeflateEncoder;
use serde_json::{Value, json};
use skryb_update::sha256_of;

use crate::llama_server::Endpoint;
use crate::unpoisoned;

/// Extract the fixed Arabic word literal from each `wN ::=` rule in a gloss GBNF grammar.
pub(crate) fn words_in_grammar(grammar: &str) -> Vec<String> {
    let mut words = Vec::new();
    for line in grammar.lines() {
        let Some(rest) = line.strip_prefix('w') else { continue };
        let digits = rest.bytes().take_while(u8::is_ascii_digit).count();
        if digits == 0 || !rest[digits..].starts_with(" ::= ") {
            continue;
        }
        let literals = quoted_literals(&rest[digits + 5..]);
        if let Some(second) = literals.get(1) {
            let unescaped = unescape_gbnf_literal(second);
            let parsed: String = serde_json::from_str(&unescaped).expect("valid JSON string literal");
            words.push(parsed);
        }
    }
    words
}

fn quoted_literals(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut chars = text.chars();
    while let Some(ch) = chars.next() {
        if ch != '"' {
            continue;
        }
        let mut lit = String::new();
        while let Some(inner) = chars.next() {
            if inner == '\\' {
                lit.push('\\');
                if let Some(escaped) = chars.next() {
                    lit.push(escaped);
                }
            } else if inner == '"' {
                out.push(lit);
                break;
            } else {
                lit.push(inner);
            }
        }
    }
    out
}

fn unescape_gbnf_literal(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut chars = raw.chars();
    while let Some(ch) = chars.next() {
        if ch == '\\' {
            if let Some(next) = chars.next() {
                out.push(next);
            }
        } else {
            out.push(ch);
        }
    }
    out
}

type CustomAnswer = Arc<dyn Fn(&Value) -> String + Send + Sync>;

struct FakeState {
    api_key: String,
    requests: Mutex<Vec<Value>>,
    finish_reason: Mutex<String>,
    cut_short: Mutex<HashSet<String>>,
    answers_as_reasoning: AtomicBool,
    custom_answer: Mutex<Option<CustomAnswer>>,
    closed: AtomicBool,
}

/// Stand-in for `llama-server` on loopback answering translation and grammar-locked gloss requests.
pub(crate) struct FakeLlamaServer {
    addr: SocketAddr,
    state: Arc<FakeState>,
    handle: Option<JoinHandle<()>>,
}

impl FakeLlamaServer {
    pub(crate) fn start() -> Self {
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
        let addr = listener.local_addr().unwrap();
        let state = Arc::new(FakeState {
            api_key: "test-key".to_owned(),
            requests: Mutex::default(),
            finish_reason: Mutex::new("stop".to_owned()),
            cut_short: Mutex::default(),
            answers_as_reasoning: AtomicBool::new(false),
            custom_answer: Mutex::default(),
            closed: AtomicBool::new(false),
        });
        let serving = Arc::clone(&state);
        let handle = std::thread::spawn(move || {
            for stream in listener.incoming().flatten() {
                if serving.closed.load(Ordering::Acquire) {
                    return;
                }
                let state = Arc::clone(&serving);
                std::thread::spawn(move || {
                    let _ = handle_connection(stream, &state);
                });
            }
        });
        Self { addr, state, handle: Some(handle) }
    }

    pub(crate) fn endpoint(&self) -> Endpoint {
        Endpoint { base_url: format!("http://127.0.0.1:{}", self.addr.port()), api_key: self.state.api_key.clone() }
    }

    pub(crate) fn requests(&self) -> Vec<Value> {
        unpoisoned(&self.state.requests).clone()
    }

    pub(crate) fn set_finish_reason(&self, reason: &str) {
        *unpoisoned(&self.state.finish_reason) = reason.to_owned();
    }

    pub(crate) fn add_cut_short(&self, needle: &str) {
        unpoisoned(&self.state.cut_short).insert(needle.to_owned());
    }

    pub(crate) fn set_answers_as_reasoning(&self, flag: bool) {
        self.state.answers_as_reasoning.store(flag, Ordering::Release);
    }

    pub(crate) fn set_custom_answer(&self, answer: CustomAnswer) {
        *unpoisoned(&self.state.custom_answer) = Some(answer);
    }
}

impl Drop for FakeLlamaServer {
    fn drop(&mut self) {
        self.state.closed.store(true, Ordering::Release);
        let _ = TcpStream::connect(self.addr);
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

fn handle_connection(mut stream: TcpStream, state: &FakeState) -> std::io::Result<()> {
    let mut reader = BufReader::new(stream.try_clone()?);
    let mut first = String::new();
    if reader.read_line(&mut first)? == 0 {
        return Ok(());
    }
    let method = first.split_whitespace().next().unwrap_or("").to_owned();
    let mut auth = String::new();
    let mut content_length = 0usize;
    loop {
        let mut line = String::new();
        if reader.read_line(&mut line)? == 0 {
            return Ok(());
        }
        let trimmed = line.trim_end_matches(['\r', '\n']);
        if trimmed.is_empty() {
            break;
        }
        if let Some((name, value)) = trimmed.split_once(':') {
            if name.eq_ignore_ascii_case("authorization") {
                auth = value.trim().to_owned();
            } else if name.eq_ignore_ascii_case("content-length") {
                content_length = value.trim().parse().unwrap_or(0);
            }
        }
    }
    let expected_auth = format!("Bearer {}", state.api_key);
    let allowed = auth == expected_auth;
    if method == "GET" {
        return send_json(&mut stream, if allowed { 200 } else { 401 }, &json!({"status": "ok"}));
    }
    let mut body = vec![0u8; content_length];
    reader.read_exact(&mut body)?;
    if !allowed {
        return send_json(&mut stream, 401, &json!({"error": "no key"}));
    }
    let payload: Value = serde_json::from_slice(&body).unwrap();
    unpoisoned(&state.requests).push(payload.clone());

    let content = if let Some(custom) = unpoisoned(&state.custom_answer).clone() {
        custom(&payload)
    } else {
        default_answer(&payload)
    };
    let messages_text = serde_json::to_string(&payload["messages"]).unwrap();
    let cut = unpoisoned(&state.cut_short).iter().any(|needle| messages_text.contains(needle));
    let finish_reason = if cut { "length".to_owned() } else { unpoisoned(&state.finish_reason).clone() };
    let message = if state.answers_as_reasoning.load(Ordering::Acquire) {
        json!({"content": "", "reasoning_content": content})
    } else {
        json!({"content": content})
    };
    send_json(&mut stream, 200, &json!({"choices": [{"finish_reason": finish_reason, "message": message}]}))
}

fn default_answer(payload: &Value) -> String {
    if let Some(grammar) = payload.get("grammar").and_then(Value::as_str) {
        let items: Vec<Value> = words_in_grammar(grammar)
            .into_iter()
            .map(|word| json!({"w": word, "g": format!("gloss of {word}")}))
            .collect();
        return serde_json::to_string(&items).unwrap();
    }
    let messages = payload["messages"].as_array().unwrap();
    let prompt = messages.last().unwrap()["content"].as_str().unwrap();
    let text = prompt.rsplit_once("\n\n").map_or(prompt, |(_, tail)| tail);
    format!("EN: {text}")
}

fn send_json(stream: &mut TcpStream, status: u16, body: &Value) -> std::io::Result<()> {
    let data = serde_json::to_vec(body).unwrap();
    let reason = if status == 200 { "OK" } else { "Unauthorized" };
    let head = format!(
        "HTTP/1.1 {status} {reason}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        data.len()
    );
    stream.write_all(head.as_bytes())?;
    stream.write_all(&data)
}

/// Build an uncompressed (Stored) ZIP archive in memory.
pub(crate) fn make_zip(entries: &[(&str, &[u8])]) -> Vec<u8> {
    build_zip(entries, false)
}

/// Build a Deflate-compressed ZIP archive in memory.
pub(crate) fn make_zip_deflated(entries: &[(&str, &[u8])]) -> Vec<u8> {
    build_zip(entries, true)
}

fn build_zip(entries: &[(&str, &[u8])], deflate: bool) -> Vec<u8> {
    let mut out = Vec::new();
    let mut cd = Vec::new();
    for &(name, data) in entries {
        let offset = out.len() as u32;
        let crc = crc32fast::hash(data);
        let (method, compressed): (u16, Vec<u8>) = if deflate {
            let mut enc = DeflateEncoder::new(Vec::new(), Compression::fast());
            enc.write_all(data).unwrap();
            (8, enc.finish().unwrap())
        } else {
            (0, data.to_vec())
        };
        let name_bytes = name.as_bytes();
        // Local file header.
        out.extend_from_slice(&0x0403_4b50u32.to_le_bytes());
        out.extend_from_slice(&20u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&method.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&crc.to_le_bytes());
        out.extend_from_slice(&(compressed.len() as u32).to_le_bytes());
        out.extend_from_slice(&(data.len() as u32).to_le_bytes());
        out.extend_from_slice(&(name_bytes.len() as u16).to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(name_bytes);
        out.extend_from_slice(&compressed);

        // Central directory entry.
        cd.extend_from_slice(&0x0201_4b50u32.to_le_bytes());
        cd.extend_from_slice(&20u16.to_le_bytes());
        cd.extend_from_slice(&20u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&method.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&crc.to_le_bytes());
        cd.extend_from_slice(&(compressed.len() as u32).to_le_bytes());
        cd.extend_from_slice(&(data.len() as u32).to_le_bytes());
        cd.extend_from_slice(&(name_bytes.len() as u16).to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u32.to_le_bytes());
        cd.extend_from_slice(&offset.to_le_bytes());
        cd.extend_from_slice(name_bytes);
    }
    let cd_offset = out.len() as u32;
    let cd_size = cd.len() as u32;
    out.extend_from_slice(&cd);
    // End of central directory.
    out.extend_from_slice(&0x0605_4b50u32.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&(entries.len() as u16).to_le_bytes());
    out.extend_from_slice(&(entries.len() as u16).to_le_bytes());
    out.extend_from_slice(&cd_size.to_le_bytes());
    out.extend_from_slice(&cd_offset.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out
}

/// SHA-256 hex digest of an in-memory buffer for test fixtures.
pub(crate) fn sha256_hex(bytes: &[u8]) -> String {
    let dir = Scratch::new();
    let file = dir.join("hash.bin");
    fs::write(&file, bytes).unwrap();
    sha256_of(&file).unwrap()
}

/// Temporary directory owned by a single test and deleted on drop.
pub(crate) struct Scratch(PathBuf);

impl Scratch {
    pub(crate) fn new() -> Self {
        static NEXT: AtomicU32 = AtomicU32::new(0);
        let name = format!("skryb-translate-{}-{}", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed));
        let folder = std::env::temp_dir().join(name);
        fs::create_dir_all(&folder).unwrap();
        Self(folder)
    }
}

impl Deref for Scratch {
    type Target = Path;

    fn deref(&self) -> &Path {
        &self.0
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
