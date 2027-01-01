//! HTTP/1.1 for one program on the same PC: JSON, binary and streaming answers, and a stream of events.

use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{Ipv4Addr, SocketAddr, TcpListener, TcpStream};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use serde::Serialize;
use serde_json::{Map, Value, json};

const LARGEST_BODY: u64 = 8 * 1024 * 1024;
const LARGEST_HEAD: u64 = 64 * 1024;
/// The window's page has an origin of its own, so any is allowed: the token is what grants access.
const CORS: &str = "Access-Control-Allow-Origin: *\r\n\
    Access-Control-Allow-Methods: GET, PUT, POST, DELETE, OPTIONS\r\n\
    Access-Control-Allow-Headers: Authorization, Content-Type\r\n\
    Access-Control-Allow-Private-Network: true\r\n\
    Access-Control-Max-Age: 7200\r\n";

pub(super) struct Request {
    pub method: String,
    /// The parts of the path between its slashes, decoded.
    pub path: Vec<String>,
    query: Vec<(String, String)>,
    /// Request headers with ASCII-lowercased names.
    headers: Vec<(String, String)>,
    pub body: Value,
}

pub(super) enum Body {
    Empty,
    Json(Vec<u8>),
    Bytes { content_type: &'static str, data: Vec<u8> },
    Stream { content_type: &'static str, length: u64, chunks: Box<dyn Iterator<Item = io::Result<Vec<u8>>> + Send> },
}

pub(super) struct Reply {
    pub status: u16,
    pub headers: Vec<(String, String)>,
    pub body: Body,
}

/// Why a request isn't granted. The window shows `error`, a whole sentence, as it is.
#[derive(Debug, PartialEq)]
pub(super) struct Refusal {
    pub status: u16,
    pub error: String,
    pub detail: String,
    pub settings: Option<String>,
    pub extra: Option<Box<Map<String, Value>>>,
}

/// What answers the requests.
pub(super) trait Service: Send + Sync + 'static {
    fn token(&self) -> &str;
    fn answer(&self, request: &Request) -> Result<Reply, Refusal>;
    /// Send events until the client or the app goes.
    fn stream(&self, send: &mut dyn FnMut(&[u8]) -> io::Result<()>) -> io::Result<()>;
}

impl Request {
    /// The value of `key` in the address; an empty one is as good as none.
    pub fn query(&self, key: &str) -> Option<&str> {
        self.query.iter().rev().find(|(name, _)| name == key).map(|(_, value)| value.as_str())
    }

    /// Case-insensitive lookup of a request header (such as `"range"`).
    pub fn header(&self, name: &str) -> Option<&str> {
        let lower = name.to_ascii_lowercase();
        self.headers.iter().rev().find(|(key, _)| *key == lower).map(|(_, value)| value.as_str())
    }
}

impl Reply {
    pub fn json(body: &impl Serialize) -> Result<Self, Refusal> {
        Self::json_status(200, body)
    }

    pub fn json_status(status: u16, body: &impl Serialize) -> Result<Self, Refusal> {
        let body = serde_json::to_vec(body).map_err(|error| Refusal::failed(&error))?;
        Ok(Self { status, headers: Vec::new(), body: Body::Json(body) })
    }

    /// Done.
    pub fn done() -> Result<Self, Refusal> {
        Ok(Self::empty(204))
    }

    /// Under way.
    pub fn accepted() -> Result<Self, Refusal> {
        Ok(Self::empty(202))
    }

    pub fn empty(status: u16) -> Self {
        Self { status, headers: Vec::new(), body: Body::Empty }
    }

    pub fn bytes(status: u16, content_type: &'static str, data: Vec<u8>) -> Self {
        Self { status, headers: Vec::new(), body: Body::Bytes { content_type, data } }
    }

    pub fn stream(
        status: u16,
        content_type: &'static str,
        length: u64,
        chunks: Box<dyn Iterator<Item = io::Result<Vec<u8>>> + Send>,
    ) -> Self {
        Self { status, headers: Vec::new(), body: Body::Stream { content_type, length, chunks } }
    }

    pub fn with_header(mut self, name: impl Into<String>, value: impl Into<String>) -> Self {
        self.headers.push((name.into(), value.into()));
        self
    }
}

impl Refusal {
    pub fn new(status: u16, error: impl Into<String>) -> Self {
        Self { status, error: error.into(), detail: String::new(), settings: None, extra: None }
    }

    pub fn with_detail(self, detail: impl Into<String>) -> Self {
        Self { detail: detail.into(), ..self }
    }

    pub fn with_extra(mut self, key: impl Into<String>, value: Value) -> Self {
        self.extra.get_or_insert_with(|| Box::new(Map::new())).insert(key.into(), value);
        self
    }

    pub fn failed(error: &(dyn std::error::Error + 'static)) -> Self {
        log::error!("A request of the window failed: {error}");
        Self::new(500, format!("Skryb couldn't do that. {}", crate::words::in_words(error)))
            .with_detail(error.to_string())
    }
}

impl From<io::Error> for Refusal {
    fn from(error: io::Error) -> Self {
        Self::failed(&error)
    }
}

impl From<Refusal> for Reply {
    fn from(refusal: Refusal) -> Self {
        let mut body = Map::from_iter([("error".to_owned(), refusal.error.into())]);
        if let Some(extra) = refusal.extra {
            for (key, value) in *extra {
                body.insert(key, value);
            }
        }
        if let Some(settings) = refusal.settings {
            body.insert("settings".into(), settings.into());
        }
        if !refusal.detail.is_empty() {
            body.insert("detail".into(), refusal.detail.into());
        }
        Self { status: refusal.status, headers: Vec::new(), body: Body::Json(json!(body).to_string().into_bytes()) }
    }
}

/// Serves on a port of its own that only this PC can reach, one thread for each connection.
pub(super) struct Server {
    address: SocketAddr,
    is_closed: Arc<AtomicBool>,
}

impl Server {
    pub fn start(service: Arc<dyn Service>) -> io::Result<Self> {
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0))?;
        let address = listener.local_addr()?;
        let is_closed = Arc::new(AtomicBool::new(false));
        let closed = Arc::clone(&is_closed);
        std::thread::Builder::new().name("ui-api".into()).spawn(move || {
            for connection in listener.incoming() {
                if closed.load(Ordering::Acquire) {
                    return;
                }
                let Ok(connection) = connection else { continue };
                let service = Arc::clone(&service);
                let serving = std::thread::Builder::new().name("ui-api-client".into());
                let _ = serving.spawn(move || {
                    if let Err(error) = serve(&connection, &*service) {
                        log::debug!("The window's connection ended: {error}");
                    }
                });
            }
        })?;
        log::info!("UI API listening on {address}");
        Ok(Self { address, is_closed })
    }

    pub fn port(&self) -> u16 {
        self.address.port()
    }

    pub fn close(&self) {
        if !self.is_closed.swap(true, Ordering::AcqRel) {
            // The thread that waits for the next connection gets one.
            let _ = TcpStream::connect(self.address);
        }
    }
}

fn serve(connection: &TcpStream, service: &dyn Service) -> io::Result<()> {
    connection.set_nodelay(true)?;
    let mut reader = BufReader::new(connection);
    while let Some(head) = Head::read(&mut reader)? {
        if head.method == "GET" && head.path == "/api/events" && head.is_let_in(service, true) {
            log::debug!("UI API: {} {} 200", head.method, redact_query_token(&head.target));
            return stream_events(connection, service);
        }
        let mut outcome = answer(&head, &mut reader, connection, service)?;
        let is_last = head.is_last || outcome.close;
        if outcome.close {
            outcome.reply = outcome.reply.with_header("Connection", "close");
        }
        let closed_mid_stream = send(connection, outcome.reply)?;
        if is_last || closed_mid_stream {
            break;
        }
    }
    Ok(())
}

struct AnswerOutcome {
    reply: Reply,
    close: bool,
}

fn answer(
    head: &Head,
    reader: &mut impl Read,
    mut connection: &TcpStream,
    service: &dyn Service,
) -> io::Result<AnswerOutcome> {
    if head.method == "OPTIONS" {
        return Ok(AnswerOutcome { reply: Reply::empty(204), close: false });
    }
    let Some(length) = head.length else {
        return Ok(AnswerOutcome {
            reply: Refusal::new(400, "The request has an unreadable length.").into(),
            close: true,
        });
    };
    let is_events = head.path == "/api/events" && head.method == "GET";
    let allows_query_token = is_media_route(&head.method, &head.path);
    let allowed =
        !is_events && (head.is_let_in(service, false) || (allows_query_token && head.is_let_in(service, true)));
    // Never drain unbounded or oversized bodies on a keep-alive connection: refuse and close cleanly.
    if length > LARGEST_BODY {
        if !allowed {
            let what = if is_events {
                "The events stream needs the app's token."
            } else {
                "This request needs the app's token."
            };
            log::debug!("UI API: {} {} 401", head.method, redact_query_token(&head.target));
            return Ok(AnswerOutcome { reply: Refusal::new(401, what).into(), close: true });
        }
        log::debug!("UI API: {} {} 400", head.method, redact_query_token(&head.target));
        return Ok(AnswerOutcome { reply: Refusal::new(400, "The request is too large.").into(), close: true });
    }
    if head.expects_go_ahead {
        connection.write_all(b"HTTP/1.1 100 Continue\r\n\r\n")?;
    }
    // Read even when refused so a normal-sized keep-alive connection stays framed.
    let mut body = Vec::new();
    reader.by_ref().take(length).read_to_end(&mut body)?;
    if (body.len() as u64) < length {
        return Err(io::ErrorKind::UnexpectedEof.into());
    }
    if !allowed {
        let what =
            if is_events { "The events stream needs the app's token." } else { "This request needs the app's token." };
        log::debug!("UI API: {} {} 401", head.method, redact_query_token(&head.target));
        return Ok(AnswerOutcome { reply: Refusal::new(401, what).into(), close: false });
    }
    let body = if body.is_empty() { Ok(Value::Null) } else { serde_json::from_slice(&body) };
    let request = body
        .map_err(|error| Refusal::new(400, "The request body is not valid JSON.").with_detail(error.to_string()))
        .map(|body| Request {
            method: head.method.clone(),
            path: head.path.split('/').skip(1).map(|part| decoded(part, false)).collect(),
            query: head.query.clone(),
            headers: head.headers.clone(),
            body,
        });
    let reply = request.and_then(|request| service.answer(&request));
    log::debug!(
        "UI API: {} {} {}",
        head.method,
        redact_query_token(&head.target),
        reply.as_ref().map_or_else(|no| no.status, |yes| yes.status)
    );
    Ok(AnswerOutcome { reply: reply.unwrap_or_else(Reply::from), close: false })
}

/// Only `GET /api/meetings/{id}/audio.wav` and `GET /api/meetings/{id}/thumbnail` accept `?token=`.
fn is_media_route(method: &str, path: &str) -> bool {
    if method != "GET" {
        return false;
    }
    let Some(rest) = path.strip_prefix('/') else { return false };
    let mut parts = rest.split('/');
    matches!(
        (parts.next(), parts.next(), parts.next(), parts.next(), parts.next()),
        (Some("api"), Some("meetings"), Some(id), Some("audio.wav" | "thumbnail"), None) if !id.is_empty()
    )
}

/// Replace any `token=...` query parameter value (including percent-encoded key spellings) with `token=***`.
pub(crate) fn redact_query_token(target: &str) -> String {
    let Some((path, query)) = target.split_once('?') else {
        return target.to_owned();
    };
    let redacted: Vec<String> = query
        .split('&')
        .map(|part| match part.split_once('=') {
            Some((raw_key, _)) if decoded(raw_key, true).eq_ignore_ascii_case("token") => "token=***".to_owned(),
            _ => part.to_owned(),
        })
        .collect();
    format!("{path}?{}", redacted.join("&"))
}

/// A request up to its body.
struct Head {
    method: String,
    target: String,
    path: String,
    query: Vec<(String, String)>,
    headers: Vec<(String, String)>,
    bearer: String,
    /// None for one that is no number.
    length: Option<u64>,
    is_last: bool,
    expects_go_ahead: bool,
}

impl Head {
    /// None once the client has gone.
    fn read(reader: &mut impl BufRead) -> io::Result<Option<Self>> {
        let mut lines = reader.take(LARGEST_HEAD);
        let mut line = String::new();
        let mut next = || -> io::Result<Option<String>> {
            line.clear();
            let is_whole = lines.read_line(&mut line)? > 0 && line.ends_with('\n');
            Ok(is_whole.then(|| line.trim_end_matches(['\r', '\n']).to_owned()))
        };
        let Some(first) = next()? else { return Ok(None) };
        let mut first = first.split(' ');
        let (Some(method), Some(target), Some(version)) = (first.next(), first.next(), first.next()) else {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "it doesn't speak HTTP"));
        };
        let (path, query) = target.split_once('?').unwrap_or((target, ""));
        let mut head = Self {
            method: method.to_owned(),
            target: target.to_owned(),
            path: path.to_owned(),
            query: pairs(query),
            headers: Vec::new(),
            bearer: String::new(),
            length: Some(0),
            is_last: version != "HTTP/1.1",
            expects_go_ahead: false,
        };
        loop {
            let Some(header) = next()? else { return Err(io::ErrorKind::UnexpectedEof.into()) };
            if header.is_empty() {
                return Ok(Some(head));
            }
            let (name, value) = header.split_once(':').unwrap_or((&header, ""));
            let lower = name.to_ascii_lowercase();
            let value = value.trim();
            head.headers.push((lower.clone(), value.to_owned()));
            match lower.as_str() {
                "authorization" => {
                    let (scheme, token) = value.split_once(' ').unwrap_or_default();
                    if scheme.eq_ignore_ascii_case("bearer") {
                        token.trim().clone_into(&mut head.bearer);
                    }
                }
                "content-length" => head.length = value.parse().ok(),
                "connection" => head.is_last |= value.eq_ignore_ascii_case("close"),
                "expect" => head.expects_go_ahead = value.eq_ignore_ascii_case("100-continue"),
                _ => {}
            }
        }
    }

    /// Event streams and media elements cannot send headers, so they carry the token in `?token=`.
    fn is_let_in(&self, service: &dyn Service, by_address: bool) -> bool {
        let given = if by_address {
            self.query.iter().rev().find(|(name, _)| name == "token").map_or("", |(_, token)| token)
        } else {
            &self.bearer
        };
        is_same(given.as_bytes(), service.token().as_bytes())
    }
}

/// Takes as long for a token that is wrong at its start as for one that is wrong at its end.
fn is_same(given: &[u8], token: &[u8]) -> bool {
    given.len() == token.len() && given.iter().zip(token).fold(0, |all, (one, other)| all | (one ^ other)) == 0
}

fn pairs(query: &str) -> Vec<(String, String)> {
    let pair = |pair: &str| {
        let (name, value) = pair.split_once('=')?;
        (!value.is_empty()).then(|| (decoded(name, true), decoded(value, true)))
    };
    query.split('&').filter_map(pair).collect()
}

/// `text` with its `%41`s as what they stand for.
fn decoded(text: &str, plus_is_space: bool) -> String {
    let mut bytes = Vec::with_capacity(text.len());
    let mut rest = text.as_bytes();
    while let [byte, after @ ..] = rest {
        rest = after;
        let digit = |at: usize| after.get(at).and_then(|digit| char::from(*digit).to_digit(16));
        match (byte, digit(0), digit(1)) {
            (b'%', Some(high), Some(low)) => {
                bytes.push((high * 16 + low) as u8);
                rest = &after[2..];
            }
            (b'+', _, _) if plus_is_space => bytes.push(b' '),
            _ => bytes.push(*byte),
        }
    }
    String::from_utf8_lossy(&bytes).into_owned()
}

fn reason_phrase(status: u16) -> &'static str {
    match status {
        200 => "OK",
        202 => "Accepted",
        204 => "No Content",
        206 => "Partial Content",
        400 => "Bad Request",
        401 => "Unauthorized",
        404 => "Not Found",
        409 => "Conflict",
        416 => "Range Not Satisfiable",
        501 => "Not Implemented",
        503 => "Service Unavailable",
        _ => "Internal Server Error",
    }
}

fn format_extra_headers(headers: &[(String, String)]) -> String {
    let mut out = String::new();
    for (name, value) in headers {
        out.push_str(name);
        out.push_str(": ");
        out.push_str(value);
        out.push_str("\r\n");
    }
    out
}

/// Write `reply` to `connection`. Returns `true` if a streaming reply ended early and the connection must close.
fn send(mut connection: &TcpStream, reply: Reply) -> io::Result<bool> {
    let reason = reason_phrase(reply.status);
    let extra = format_extra_headers(&reply.headers);
    match reply.body {
        Body::Empty => {
            let head = format!("HTTP/1.1 {} {reason}\r\n{CORS}{extra}Content-Length: 0\r\n\r\n", reply.status);
            connection.write_all(head.as_bytes())?;
            Ok(false)
        }
        Body::Json(data) => {
            let kind = if data.is_empty() { "" } else { "Content-Type: application/json; charset=utf-8\r\n" };
            let mut message = format!(
                "HTTP/1.1 {} {reason}\r\n{CORS}{kind}{extra}Content-Length: {}\r\n\r\n",
                reply.status,
                data.len()
            )
            .into_bytes();
            message.extend(&data);
            connection.write_all(&message)?;
            Ok(false)
        }
        Body::Bytes { content_type, data } => {
            let kind = if data.is_empty() { String::new() } else { format!("Content-Type: {content_type}\r\n") };
            let mut message = format!(
                "HTTP/1.1 {} {reason}\r\n{CORS}{kind}{extra}Content-Length: {}\r\n\r\n",
                reply.status,
                data.len()
            )
            .into_bytes();
            message.extend(&data);
            connection.write_all(&message)?;
            Ok(false)
        }
        Body::Stream { content_type, length, chunks } => {
            let head = format!(
                "HTTP/1.1 {} {reason}\r\n{CORS}Content-Type: {content_type}\r\n{extra}Content-Length: {length}\r\n\r\n",
                reply.status
            );
            connection.write_all(head.as_bytes())?;
            let mut written = 0u64;
            for chunk in chunks {
                match chunk {
                    Ok(bytes) => {
                        if let Err(err) = connection.write_all(&bytes) {
                            if is_client_disconnect(&err) {
                                log::debug!("UI API: the client stopped reading part way.");
                                return Ok(true);
                            }
                            return Err(err);
                        }
                        written = written.saturating_add(bytes.len() as u64);
                    }
                    Err(err) => {
                        log::error!("UI API: a streamed answer stopped part way: {err}");
                        return Ok(true);
                    }
                }
            }
            Ok(written != length)
        }
    }
}

fn is_client_disconnect(err: &io::Error) -> bool {
    matches!(err.kind(), io::ErrorKind::BrokenPipe | io::ErrorKind::ConnectionReset | io::ErrorKind::ConnectionAborted)
}

fn stream_events(mut connection: &TcpStream, service: &dyn Service) -> io::Result<()> {
    let head = format!(
        "HTTP/1.1 200 OK\r\n{CORS}Content-Type: text/event-stream; charset=utf-8\r\n\
         Cache-Control: no-cache\r\nConnection: close\r\n\r\n"
    );
    let mut head = Some(head);
    service.stream(&mut |frame| {
        if let Some(head) = head.take() {
            connection.write_all(head.as_bytes())?;
        }
        connection.write_all(frame)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Echo;

    impl Service for Echo {
        fn token(&self) -> &str {
            "s3cret"
        }

        fn answer(&self, request: &Request) -> Result<Reply, Refusal> {
            if request.path.last().is_some_and(|last| last == "refused") {
                return Err(Refusal::new(404, "Nö.").with_detail("why").with_extra("code", json!("gone")));
            }
            if request.path.last().is_some_and(|last| last == "thumbnail") {
                return Ok(Reply::bytes(200, "image/jpeg", b"JPEG!".to_vec()));
            }
            if request.path.last().is_some_and(|last| last == "audio.wav") {
                let range = request.header("Range").unwrap_or("").to_owned();
                if range == "bytes=999-" {
                    return Ok(Reply::empty(416).with_header("Content-Range", "bytes */5"));
                }
                if range == "bytes=short" {
                    let chunks = vec![Ok(b"RIFF!".to_vec())];
                    return Ok(Reply::stream(200, "audio/wav", 10, Box::new(chunks.into_iter())));
                }
                let chunks = vec![Ok(b"RI".to_vec()), Ok(b"FF!".to_vec())];
                return Ok(Reply::stream(206, "audio/wav", 5, Box::new(chunks.into_iter()))
                    .with_header("Accept-Ranges", "bytes")
                    .with_header("Content-Range", format!("bytes 0-4/5; req={range}")));
            }
            Reply::json(&json!([request.method, request.path, request.query("q"), request.body]))
        }

        fn stream(&self, send: &mut dyn FnMut(&[u8]) -> io::Result<()>) -> io::Result<()> {
            send(b"event: app\ndata: {}\n\n")
        }
    }

    fn asked(requests: &str) -> String {
        let server = Server::start(Arc::new(Echo)).unwrap();
        let mut client = TcpStream::connect(server.address).unwrap();
        let _ = client.write_all(requests.as_bytes());
        let _ = client.shutdown(std::net::Shutdown::Write);
        let mut answers = String::new();
        client.read_to_string(&mut answers).unwrap();
        server.close();
        answers
    }

    #[test]
    fn several_requests_on_one_connection_are_each_answered_in_turn() {
        let answers = asked(
            "GET /api/a%20b/%C3%A9?q=&q=x+y%26z&r HTTP/1.1\r\nHost: x\r\nauthorization: bearer s3cret\r\n\r\n\
             PUT /api/x HTTP/1.1\r\nAuthorization: Bearer s3cret\r\nContent-Length: 11\r\n\r\n{\"a\": \"\u{e9}\"}\
             GET /refused HTTP/1.1\r\nAuthorization: Bearer s3cret\r\nConnection: close\r\n\r\n\
             GET /never HTTP/1.1\r\n\r\n",
        );
        assert_eq!(answers.matches("HTTP/1.1 200 OK\r\n").count(), 2);
        assert!(answers.contains(r#"["GET",["api","a b","é"],"x y&z",null]"#), "{answers}");
        assert!(answers.contains(r#"["PUT",["api","x"],null,{"a":"é"}]"#), "{answers}");
        assert!(answers.ends_with(r#"{"error":"Nö.","code":"gone","detail":"why"}"#), "{answers}");
        assert_eq!(answers.matches("Access-Control-Allow-Origin: *").count(), 3);
    }

    #[test]
    fn nobody_gets_in_without_the_token_and_a_page_may_ask_what_is_allowed() {
        let answers = asked(
            "POST /api/x HTTP/1.1\r\nContent-Length: 4\r\n\r\nnullGET /api/x?token=s3cret HTTP/1.1\r\n\r\n\
             GET /api/events?token=s3cre HTTP/1.1\r\nAuthorization: Bearer s3cret\r\n\r\nOPTIONS /api/x HTTP/1.1\r\n\r\n",
        );
        assert_eq!(answers.matches(r#"{"error":"This request needs the app's token."}"#).count(), 2);
        assert_eq!(answers.matches(r#"{"error":"The events stream needs the app's token."}"#).count(), 1);
        assert_eq!(answers.matches("HTTP/1.1 204 No Content\r\n").count(), 1);
    }

    #[test]
    fn media_routes_accept_query_token_and_stream_binary_range_responses() {
        let thumb = asked("GET /api/meetings/m1/thumbnail?token=s3cret HTTP/1.1\r\nConnection: close\r\n\r\n");
        assert!(thumb.starts_with("HTTP/1.1 200 OK\r\n"), "{thumb}");
        assert!(thumb.contains("Content-Type: image/jpeg\r\n") && thumb.ends_with("\r\n\r\nJPEG!"));

        let audio = asked(
            "GET /api/meetings/m1/audio.wav?token=s3cret HTTP/1.1\r\nRange: bytes=0-4\r\nConnection: close\r\n\r\n",
        );
        assert!(audio.starts_with("HTTP/1.1 206 Partial Content\r\n"), "{audio}");
        assert!(audio.contains("Accept-Ranges: bytes\r\n"));
        assert!(audio.contains("Content-Range: bytes 0-4/5; req=bytes=0-4\r\n"));
        assert!(audio.ends_with("\r\n\r\nRIFF!"));

        let bad_range = asked(
            "GET /api/meetings/m1/audio.wav?token=s3cret HTTP/1.1\r\nRange: bytes=999-\r\nConnection: close\r\n\r\n",
        );
        assert!(bad_range.starts_with("HTTP/1.1 416 Range Not Satisfiable\r\n"), "{bad_range}");
        assert!(bad_range.contains("Content-Range: bytes */5\r\n"));

        // Non-media routes and POST to media routes reject ?token=.
        for denied in [
            "POST /api/meetings/m1/audio.wav?token=s3cret HTTP/1.1\r\nConnection: close\r\n\r\n",
            "GET /api/meetings/m1/audio.wav/extra?token=s3cret HTTP/1.1\r\nConnection: close\r\n\r\n",
            "GET /api/meetings/m1/thumbnail/extra?token=s3cret HTTP/1.1\r\nConnection: close\r\n\r\n",
            "GET /api/meetings?token=s3cret HTTP/1.1\r\nConnection: close\r\n\r\n",
        ] {
            let reply = asked(denied);
            assert!(reply.starts_with("HTTP/1.1 401 Unauthorized\r\n"), "{denied}: {reply}");
        }

        assert_eq!(
            redact_query_token("/api/meetings/m1/audio.wav?token=s3cret&foo=1"),
            "/api/meetings/m1/audio.wav?token=***&foo=1"
        );
        assert_eq!(
            redact_query_token("/api/meetings/m1/audio.wav?%74oken=s3cret&foo=1"),
            "/api/meetings/m1/audio.wav?token=***&foo=1"
        );
        assert_eq!(redact_query_token("/api/events?%74%6fken=s3cret"), "/api/events?token=***");
        assert_eq!(redact_query_token("/api/events?token=s3cret"), "/api/events?token=***");
        assert_eq!(redact_query_token("/api/app"), "/api/app");
    }

    #[test]
    fn oversized_bodies_and_truncated_streams_close_the_connection_without_framing_poison() {
        let oversized_auth = asked(
            "PUT /api/x HTTP/1.1\r\nAuthorization: Bearer s3cret\r\nContent-Length: 999999999999\r\n\r\n\
             GET /api/y HTTP/1.1\r\nAuthorization: Bearer s3cret\r\n\r\n",
        );
        assert!(oversized_auth.starts_with("HTTP/1.1 400 Bad Request\r\n"), "{oversized_auth}");
        assert!(oversized_auth.contains("Connection: close\r\n"), "{oversized_auth}");
        assert!(oversized_auth.ends_with(r#"{"error":"The request is too large."}"#), "{oversized_auth}");
        assert_eq!(oversized_auth.matches("HTTP/1.1 ").count(), 1);

        let oversized_unauth = asked(
            "PUT /api/x HTTP/1.1\r\nContent-Length: 999999999999\r\n\r\n\
             GET /api/y HTTP/1.1\r\nAuthorization: Bearer s3cret\r\n\r\n",
        );
        assert!(oversized_unauth.starts_with("HTTP/1.1 401 Unauthorized\r\n"), "{oversized_unauth}");
        assert!(oversized_unauth.contains("Connection: close\r\n"), "{oversized_unauth}");
        assert_eq!(oversized_unauth.matches("HTTP/1.1 ").count(), 1);

        // A stream that yields fewer bytes than its Content-Length must close the socket, not serve follow-up requests.
        let truncated = asked(
            "GET /api/meetings/m1/audio.wav?token=s3cret HTTP/1.1\r\nRange: bytes=short\r\n\r\n\
             GET /api/y HTTP/1.1\r\nAuthorization: Bearer s3cret\r\n\r\n",
        );
        assert!(truncated.starts_with("HTTP/1.1 200 OK\r\n"), "{truncated}");
        assert!(truncated.ends_with("\r\n\r\nRIFF!"), "{truncated}");
        assert_eq!(truncated.matches("HTTP/1.1 ").count(), 1);
    }

    #[test]
    fn the_stream_is_sent_to_who_has_the_token_in_the_address() {
        let answer = asked("GET /api/events?token=s3cret HTTP/1.1\r\n\r\n");
        assert!(answer.contains("Content-Type: text/event-stream; charset=utf-8\r\n"));
        assert!(answer.ends_with("\r\n\r\nevent: app\ndata: {}\n\n"));
    }

    #[test]
    fn a_body_that_cannot_be_read_is_refused_in_words() {
        let with = |length: &str, body: &str| {
            asked(&format!(
                "PUT /api/x HTTP/1.1\r\nAuthorization: Bearer s3cret\r\nContent-Length: {length}\r\n\r\n{body}"
            ))
        };
        assert!(with("5", "{\"a\":").contains(r#"{"error":"The request body is not valid JSON.","detail":"#));
        assert!(with("many", "").ends_with(r#"{"error":"The request has an unreadable length."}"#));
        let large = LARGEST_BODY as usize + 5;
        assert!(with(&large.to_string(), "").ends_with(r#"{"error":"The request is too large."}"#));
        assert_eq!(asked("PUT /api/x HTTP/1.1\r\nContent-Length: 50\r\n\r\nhalf"), "");
        assert_eq!(asked("hello\r\n\r\n"), "");
    }
}
