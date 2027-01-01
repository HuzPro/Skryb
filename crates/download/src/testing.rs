//! A web server on this PC that can be slow, broken or silent.

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufRead, BufReader, Write};
use std::net::{Ipv4Addr, TcpListener, TcpStream};
use std::os::windows::io::AsRawHandle;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use windows::Win32::Foundation::HANDLE;
use windows::Win32::System::IO::DeviceIoControl;
use windows::Win32::System::Ioctl::FSCTL_GET_RETRIEVAL_POINTERS;

const PIECE: usize = 32 << 10;

#[derive(Default)]
struct Shared {
    files: Mutex<HashMap<String, Arc<[u8]>>>,
    etags: Mutex<HashMap<String, String>>,
    sent: AtomicU64,
    answering: AtomicU32,
    breaks_after: AtomicU64,
    breaks: AtomicU32,
    wait_ms: AtomicU64,
    knows_no_ranges: AtomicBool,
    sends_the_start: AtomicBool,
}

pub struct Server {
    port: u16,
    shared: Arc<Shared>,
}

impl Server {
    pub fn start() -> Self {
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
        let port = listener.local_addr().unwrap().port();
        let shared = Arc::new(Shared::default());
        let serving = Arc::clone(&shared);
        std::thread::spawn(move || {
            for connection in listener.incoming().flatten() {
                let shared = Arc::clone(&serving);
                shared.answering.fetch_add(1, Ordering::SeqCst);
                std::thread::spawn(move || {
                    let _ = shared.answer(&connection);
                    shared.answering.fetch_sub(1, Ordering::SeqCst);
                });
            }
        });
        Self { port, shared }
    }

    pub fn address(&self) -> String {
        format!("http://127.0.0.1:{}", self.port)
    }

    /// Have `content` at `path`, which is all of an address after the server.
    pub fn put(&self, path: &str, content: &[u8]) {
        self.shared.files.lock().unwrap_or_else(PoisonError::into_inner).insert(path.to_owned(), content.into());
    }

    /// Set the ETag header returned for `path`.
    pub fn set_etag(&self, path: &str, etag: &str) {
        self.shared.etags.lock().unwrap_or_else(PoisonError::into_inner).insert(path.to_owned(), etag.to_owned());
    }

    /// How many bytes of files have gone out.
    pub fn sent(&self) -> u64 {
        self.shared.sent.load(Ordering::SeqCst)
    }

    /// The same once the connections of a stopped download have noticed.
    pub fn sent_once_quiet(&self) -> u64 {
        while self.shared.answering.load(Ordering::SeqCst) > 0 {
            std::thread::sleep(Duration::from_millis(5));
        }
        self.sent()
    }

    /// Hang up on the next `times` requests for more than `bytes` once that many are sent.
    pub fn break_after(&self, bytes: u64, times: u32) {
        self.shared.breaks_after.store(bytes, Ordering::SeqCst);
        self.shared.breaks.store(times, Ordering::SeqCst);
    }

    /// Send whole files, whatever is asked for.
    pub fn forget_ranges(&self) {
        self.shared.knows_no_ranges.store(true, Ordering::SeqCst);
    }

    /// Send the start of a file in place of the part that is asked for, and say so.
    pub fn send_the_start(&self) {
        self.shared.sends_the_start.store(true, Ordering::SeqCst);
    }

    /// Wait before every 32 KB.
    pub fn wait_between_pieces(&self, wait: Duration) {
        self.shared.wait_ms.store(wait.as_millis() as u64, Ordering::SeqCst);
    }
}

impl Shared {
    fn answer(&self, mut connection: &TcpStream) -> std::io::Result<()> {
        let mut lines = BufReader::new(connection).lines();
        let first = lines.next().unwrap_or(Ok(String::new()))?;
        let mut head_parts = first.split(' ');
        let method = head_parts.next().unwrap_or_default().to_owned();
        let path = head_parts.next().unwrap_or_default().to_owned();
        let mut range: Option<(usize, usize)> = None;
        for line in lines {
            let line = line?;
            if line.is_empty() {
                break;
            }
            if let Some(bytes) = line.strip_prefix("Range: bytes=") {
                range = bytes.split_once('-').and_then(|(from, to)| Some((from.parse().ok()?, to.parse().ok()?)));
            }
        }
        let found = self.files.lock().unwrap_or_else(PoisonError::into_inner).get(&path).cloned();
        let Some(content) = found else {
            return connection.write_all(b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
        };
        let etag = self.etags.lock().unwrap_or_else(PoisonError::into_inner).get(&path).cloned();
        let etag_line = etag.map(|tag| format!("ETag: {tag}\r\n")).unwrap_or_default();
        if method == "HEAD" {
            let ranges = if self.knows_no_ranges.load(Ordering::SeqCst) { "" } else { "Accept-Ranges: bytes\r\n" };
            return write!(
                connection,
                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\n{ranges}{etag_line}Connection: close\r\n\r\n",
                content.len()
            );
        }
        let (status, content): (String, &[u8]) = match range.filter(|_| !self.knows_no_ranges.load(Ordering::SeqCst)) {
            Some((from, to)) => {
                let (to, size) = (content.len().min(to + 1), content.len());
                let first = if self.sends_the_start.load(Ordering::SeqCst) { 0 } else { from };
                let about =
                    format!("206 Partial Content\r\nContent-Range: bytes {first}-{}/{size}", first + to - from - 1);
                (about, &content[first..first + to - from])
            }
            None => ("200 OK".into(), &content),
        };
        let length = content.len();
        write!(connection, "HTTP/1.1 {status}\r\nContent-Length: {length}\r\n{etag_line}Connection: close\r\n\r\n")?;
        let limit = self.breaks_after.load(Ordering::SeqCst);
        let is_broken = length as u64 > limit
            && self.breaks.fetch_update(Ordering::SeqCst, Ordering::SeqCst, |left| left.checked_sub(1)).is_ok();
        let content = if is_broken { &content[..limit as usize] } else { content };
        for piece in content.chunks(PIECE) {
            std::thread::sleep(Duration::from_millis(self.wait_ms.load(Ordering::SeqCst)));
            connection.write_all(piece)?;
            self.sent.fetch_add(piece.len() as u64, Ordering::SeqCst);
        }
        Ok(())
    }
}

/// Bytes that don't repeat, so that a part in the wrong place shows.
pub fn noise(length: usize) -> Vec<u8> {
    let mut state = 0x9e37_79b9_7f4a_7c15_u64;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 32) as u8
    };
    (0..length).map(|_| next()).collect()
}

/// In how many pieces a file lies on its drive.
pub fn pieces(path: &Path) -> usize {
    let (file, start, mut runs) = (File::open(path).unwrap(), 0_i64, vec![0_i64; 1 << 14]);
    // SAFETY: the file is open, and the numbers outlive the call.
    unsafe {
        DeviceIoControl(
            HANDLE(file.as_raw_handle()),
            FSCTL_GET_RETRIEVAL_POINTERS,
            Some((&raw const start).cast()),
            size_of_val(&start) as u32,
            Some(runs.as_mut_ptr().cast()),
            size_of_val(runs.as_slice()) as u32,
            Some(&mut 0),
            None,
        )
    }
    .unwrap();
    // How many runs there are and where the first begins, then where each ends and its place, -1 for a hole.
    let (count, mut from, mut goes_on_at, mut pieces) = (runs[0] as u32 as usize, runs[1], -1, 0);
    for run in runs[2..].chunks_exact(2).take(count) {
        pieces += usize::from(run[1] != -1 && run[1] != goes_on_at);
        goes_on_at = run[1] + run[0] - from;
        from = run[0];
    }
    pieces
}

/// A folder of its own for one test, gone afterwards.
pub struct Scratch(PathBuf);

impl Scratch {
    #[allow(clippy::new_without_default)]
    pub fn new() -> Self {
        static NEXT: AtomicU32 = AtomicU32::new(0);
        let name = format!("skryb-download-{}-{}", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed));
        let folder = std::env::temp_dir().join(name);
        std::fs::create_dir_all(&folder).unwrap();
        Self(folder)
    }
}

impl std::ops::Deref for Scratch {
    type Target = Path;
    fn deref(&self) -> &Path {
        &self.0
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}
