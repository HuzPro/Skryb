//! Windows' own web client, which knows the PC's proxy and certificates.

use std::ffi::c_void;
use std::fmt;
use std::sync::Arc;
use std::sync::mpsc::{RecvTimeoutError, channel};
use std::time::Duration;

use windows::Win32::Networking::WinHttp::{
    ERROR_WINHTTP_OPERATION_CANCELLED, ERROR_WINHTTP_SECURE_CERT_CN_INVALID, ERROR_WINHTTP_SECURE_CERT_DATE_INVALID,
    ERROR_WINHTTP_SECURE_CERT_REV_FAILED, ERROR_WINHTTP_SECURE_CERT_REVOKED, ERROR_WINHTTP_SECURE_CERT_WRONG_USAGE,
    ERROR_WINHTTP_SECURE_CHANNEL_ERROR, ERROR_WINHTTP_SECURE_FAILURE, ERROR_WINHTTP_SECURE_FAILURE_PROXY,
    ERROR_WINHTTP_SECURE_INVALID_CA, ERROR_WINHTTP_SECURE_INVALID_CERT, ERROR_WINHTTP_TIMEOUT,
    WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY, WINHTTP_FLAG_SECURE, WINHTTP_OPEN_REQUEST_FLAGS, WINHTTP_QUERY_CONTENT_RANGE,
    WINHTTP_QUERY_ETAG, WINHTTP_QUERY_FLAG_NUMBER, WINHTTP_QUERY_STATUS_CODE, WinHttpCloseHandle, WinHttpConnect,
    WinHttpOpen, WinHttpOpenRequest, WinHttpQueryDataAvailable, WinHttpQueryHeaders, WinHttpReadData,
    WinHttpReceiveResponse, WinHttpSendRequest, WinHttpSetTimeouts,
};
use windows::core::{Error, HSTRING, PCWSTR, w};

/// In milliseconds. A server that says nothing for longer is given up on.
const TO_CONNECT: i32 = 15_000;
const TO_ANSWER: i32 = 60_000;
/// How soon a click on Pause or Cancel is noticed.
const STOP_POLL: Duration = Duration::from_millis(50);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WebError {
    /// Given up on before the server answered.
    Cancelled,
    /// With Windows' number for it.
    Unreachable(u32),
    TooSlow,
    /// The server can't prove who it is.
    Insecure(u32),
    /// The server's answer was no, with its number.
    Refused(u32),
}

impl WebError {
    fn last() -> Self {
        Self::from(Error::from_thread())
    }

    /// Whether asking again can't help.
    pub(crate) fn is_final(self) -> bool {
        matches!(self, Self::Cancelled | Self::Refused(401 | 404 | 410))
    }
}

impl From<Error> for WebError {
    fn from(error: Error) -> Self {
        // The lower half of the code is Windows' number.
        match error.code().0 as u32 & 0xffff {
            ERROR_WINHTTP_OPERATION_CANCELLED => Self::Cancelled,
            ERROR_WINHTTP_TIMEOUT => Self::TooSlow,
            number @ (ERROR_WINHTTP_SECURE_CERT_CN_INVALID
            | ERROR_WINHTTP_SECURE_CERT_DATE_INVALID
            | ERROR_WINHTTP_SECURE_CERT_REV_FAILED
            | ERROR_WINHTTP_SECURE_CERT_REVOKED
            | ERROR_WINHTTP_SECURE_CERT_WRONG_USAGE
            | ERROR_WINHTTP_SECURE_CHANNEL_ERROR
            | ERROR_WINHTTP_SECURE_FAILURE
            | ERROR_WINHTTP_SECURE_FAILURE_PROXY
            | ERROR_WINHTTP_SECURE_INVALID_CA
            | ERROR_WINHTTP_SECURE_INVALID_CERT) => Self::Insecure(number),
            number => Self::Unreachable(number),
        }
    }
}

impl fmt::Display for WebError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Cancelled => "The download was stopped.",
            Self::Unreachable(_) => "Skryb couldn't reach the internet. Check your connection, then try again.",
            Self::TooSlow => "The server took too long to answer. Try again in a moment.",
            Self::Insecure(_) => {
                "Skryb couldn't make a secure connection. Check your PC's clock and antivirus, or try another network."
            }
            Self::Refused(408 | 429 | 500..) => "The server is too busy or has a problem. Try again in a few minutes.",
            Self::Refused(_) => "The server refused. Try again later.",
        })
    }
}

impl std::error::Error for WebError {}

struct Handle(*mut c_void);

// SAFETY: WinHTTP's handles can be used from any thread, and each request here from one at a time.
unsafe impl Send for Handle {}
unsafe impl Sync for Handle {}

impl Handle {
    fn new(handle: *mut c_void) -> Result<Self, WebError> {
        if handle.is_null() { Err(WebError::last()) } else { Ok(Self(handle)) }
    }
}

impl Drop for Handle {
    fn drop(&mut self) {
        // SAFETY: the handle is ours, and nobody uses it any more.
        let _ = unsafe { WinHttpCloseHandle(self.0) };
    }
}

/// Do `work` on a thread of its own, and stop waiting for it as soon as `stop` says so. A request that hangs can't be
/// called back: Windows forbids closing one that another thread is using. It is left to run into its own time limit, and
/// what it brings by then is thrown away.
fn unless_stopped<T: Send + 'static>(
    stop: &dyn Fn() -> bool,
    work: impl FnOnce() -> Result<T, WebError> + Send + 'static,
) -> Result<T, WebError> {
    if stop() {
        return Err(WebError::Cancelled);
    }
    let (tell, told) = channel();
    std::thread::Builder::new()
        .name("web-request".into())
        .spawn(move || drop(tell.send(work())))
        .map_err(|error| WebError::Unreachable(error.raw_os_error().unwrap_or_default() as u32))?;
    loop {
        match told.recv_timeout(STOP_POLL) {
            Ok(outcome) => return outcome,
            Err(RecvTimeoutError::Timeout) if stop() => return Err(WebError::Cancelled),
            Err(RecvTimeoutError::Timeout) => {}
            Err(RecvTimeoutError::Disconnected) => return Err(WebError::Unreachable(0)),
        }
    }
}

#[derive(Clone)]
pub struct Web {
    session: Arc<Handle>,
}

/// What a server sends back. The request goes before its connection does.
pub(crate) struct Answer {
    request: Handle,
    _connection: Handle,
    _session: Arc<Handle>,
    pub status: u32,
}

impl Web {
    /// `name` is what servers are told of this program.
    pub fn new(name: &str) -> Result<Self, WebError> {
        // SAFETY: the texts outlive the call.
        let session = Handle::new(unsafe {
            WinHttpOpen(&HSTRING::from(name), WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY, PCWSTR::null(), PCWSTR::null(), 0)
        })?;
        // SAFETY: the handle is a session.
        unsafe { WinHttpSetTimeouts(session.0, TO_CONNECT, TO_CONNECT, TO_ANSWER, TO_ANSWER) }?;
        Ok(Self { session: Arc::new(session) })
    }

    /// Ask for `url`, or for the bytes `from..=to` of it. This waits for as long as the server is allowed to take.
    pub(crate) fn get(&self, url: &str, range: Option<(u64, u64)>) -> Result<Answer, WebError> {
        self.request(w!("GET"), url, range)
    }

    /// The status and the `ETag` of `url`, without its content.
    pub(crate) fn head_until(&self, url: &str, stop: &dyn Fn() -> bool) -> Result<(u32, Option<String>), WebError> {
        let (web, url) = (self.clone(), url.to_owned());
        unless_stopped(stop, move || {
            let answer = web.request(w!("HEAD"), &url, None)?;
            Ok((answer.status, answer.etag()))
        })
    }

    fn request(&self, verb: PCWSTR, url: &str, range: Option<(u64, u64)>) -> Result<Answer, WebError> {
        const NOT_AN_ADDRESS: WebError = WebError::Unreachable(12005);
        let place = Place::of(url).ok_or(NOT_AN_ADDRESS)?;
        let headers: Vec<u16> = range
            .map(|(from, to)| format!("Range: bytes={from}-{to}\r\n"))
            .unwrap_or_default()
            .encode_utf16()
            .collect();
        let flags = if place.is_secure { WINHTTP_FLAG_SECURE } else { WINHTTP_OPEN_REQUEST_FLAGS(0) };
        // SAFETY: the texts and the numbers outlive the calls, and the handles are closed after the last of them.
        unsafe {
            let connection = Handle::new(WinHttpConnect(self.session.0, &HSTRING::from(place.server), place.port, 0))?;
            let request = Handle::new(WinHttpOpenRequest(
                connection.0,
                verb,
                &HSTRING::from(place.path),
                PCWSTR::null(),
                PCWSTR::null(),
                std::ptr::null(),
                flags,
            ))?;
            WinHttpSendRequest(request.0, (!headers.is_empty()).then_some(headers.as_slice()), None, 0, 0, 0)?;
            WinHttpReceiveResponse(request.0, std::ptr::null_mut())?;
            let (mut status, mut length) = (0_u32, size_of::<u32>() as u32);
            WinHttpQueryHeaders(
                request.0,
                WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER,
                PCWSTR::null(),
                Some((&raw mut status).cast()),
                &mut length,
                std::ptr::null_mut(),
            )?;
            Ok(Answer { request, _connection: connection, _session: Arc::clone(&self.session), status })
        }
    }

    /// All of a small file.
    pub fn read(&self, url: &str, at_most: usize) -> Result<Vec<u8>, WebError> {
        let mut answer = self.get(url, None)?;
        if answer.status != 200 {
            return Err(WebError::Refused(answer.status));
        }
        let mut read = Vec::new();
        while answer.read_on(&mut read, at_most + 1)? > 0 {
            if read.len() > at_most {
                return Err(WebError::Refused(413));
            }
        }
        Ok(read)
    }

    /// The same, given up on as soon as `stop` says so.
    pub fn read_until(&self, url: &str, at_most: usize, stop: &dyn Fn() -> bool) -> Result<Vec<u8>, WebError> {
        let (web, url) = (self.clone(), url.to_owned());
        unless_stopped(stop, move || web.read(&url, at_most))
    }
}

impl Answer {
    /// The `ETag` response header, when the server sent one.
    pub(crate) fn etag(&self) -> Option<String> {
        let mut text = [0_u16; 256];
        let mut length = size_of_val(&text) as u32;
        // SAFETY: there is room for `length` bytes.
        unsafe {
            WinHttpQueryHeaders(
                self.request.0,
                WINHTTP_QUERY_ETAG,
                PCWSTR::null(),
                Some(text.as_mut_ptr().cast()),
                &mut length,
                std::ptr::null_mut(),
            )
        }
        .ok()?;
        let value = String::from_utf16_lossy(&text[..length as usize / 2]).trim().to_owned();
        (!value.is_empty()).then_some(value)
    }

    /// Which byte of the file a part of it begins with, as far as the server says.
    pub(crate) fn starts_at(&self) -> Option<u64> {
        let mut text = [0_u16; 128];
        let mut length = size_of_val(&text) as u32;
        // SAFETY: there is room for `length` bytes.
        unsafe {
            WinHttpQueryHeaders(
                self.request.0,
                WINHTTP_QUERY_CONTENT_RANGE,
                PCWSTR::null(),
                Some(text.as_mut_ptr().cast()),
                &mut length,
                std::ptr::null_mut(),
            )
        }
        .ok()?;
        let text = String::from_utf16_lossy(&text[..length as usize / 2]);
        text.trim().strip_prefix("bytes ")?.split_once('-')?.0.parse().ok()
    }

    /// Add what has come to `into`, which holds `at_most` bytes, and say how much that was. 0 is the end.
    pub(crate) fn read_on(&mut self, into: &mut Vec<u8>, at_most: usize) -> Result<usize, WebError> {
        let mut there = 0;
        // SAFETY: `there` outlives the call.
        unsafe { WinHttpQueryDataAvailable(self.request.0, &mut there) }?;
        let (held, room) = (into.len(), at_most.saturating_sub(into.len()));
        let wanted = (there as usize).min(room);
        if wanted == 0 {
            return Ok(0);
        }
        into.resize(held + wanted, 0);
        let mut read = 0;
        // SAFETY: there is room for `wanted` bytes from `held` on.
        let done =
            unsafe { WinHttpReadData(self.request.0, into[held..].as_mut_ptr().cast(), wanted as u32, &mut read) };
        into.truncate(held + read as usize);
        done?;
        Ok(read as usize)
    }
}

struct Place<'a> {
    is_secure: bool,
    server: &'a str,
    port: u16,
    path: String,
}

impl<'a> Place<'a> {
    fn of(url: &'a str) -> Option<Self> {
        let (is_secure, rest) = match url.split_once("://")? {
            ("https", rest) => (true, rest),
            ("http", rest) => (false, rest),
            _ => return None,
        };
        let (server, path) = rest.split_once('/').unwrap_or((rest, ""));
        let (server, port) = match server.split_once(':') {
            Some((server, port)) => (server, port.parse().ok()?),
            None => (server, if is_secure { 443 } else { 80 }),
        };
        (!server.is_empty()).then(|| Self { is_secure, server, port, path: format!("/{path}") })
    }
}

#[cfg(test)]
mod tests {
    use std::time::Instant;

    use super::*;

    #[test]
    fn an_address_is_taken_apart() {
        let place = |url| Place::of(url).map(|place| (place.is_secure, place.server, place.port, place.path));
        assert_eq!(place("https://example.com/a/b?c=1"), Some((true, "example.com", 443, "/a/b?c=1".into())));
        assert_eq!(place("http://127.0.0.1:8080"), Some((false, "127.0.0.1", 8080, "/".into())));
        for bad in ["ftp://example.com/a", "example.com/a", "https:///a", "https://example.com:port/"] {
            assert_eq!(place(bad), None, "{bad}");
        }
    }

    #[test]
    fn a_request_that_hangs_is_given_up_on_at_once_and_left_to_end_by_itself() {
        let silent = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/list", silent.local_addr().unwrap());
        let web = Web::new("test").unwrap();
        for only_about_it in [false, true] {
            let began = Instant::now();
            let stop = || began.elapsed() > Duration::from_millis(100);
            let stopped = if only_about_it {
                web.head_until(&url, &stop).map(drop)
            } else {
                web.read_until(&url, 10, &stop).map(drop)
            };
            assert_eq!(stopped, Err(WebError::Cancelled));
            assert!(began.elapsed() < Duration::from_secs(2), "{:?}", began.elapsed());
        }
        // Its session is still open for it, whoever else has let go of it.
        let session = Arc::clone(&web.session);
        drop(web);
        assert!(Arc::strong_count(&session) > 1);
        // Both end with the server, and only then is the session closed.
        drop(silent);
        let latest = Instant::now() + Duration::from_secs(10);
        while Arc::strong_count(&session) > 1 {
            assert!(Instant::now() < latest, "a request that is given up on has to end");
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    #[test]
    fn each_way_to_fail_has_words_that_say_what_to_do() {
        let error = |number: u32| WebError::from(Error::from_hresult(windows::core::HRESULT::from_win32(number)));
        assert_eq!(error(12002), WebError::TooSlow);
        assert_eq!(error(12175), WebError::Insecure(12175));
        assert_eq!(error(12007), WebError::Unreachable(12007));
        assert!(error(12029).to_string().contains("Check your connection"));
        assert!(WebError::Refused(503).to_string().contains("too busy"));
        assert!(WebError::Refused(403).to_string().contains("refused"));
    }
}
