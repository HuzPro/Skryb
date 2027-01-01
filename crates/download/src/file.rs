//! One file, brought in parts over several connections.
//!
//! The parts go into `<file>.part`, and every two seconds `<file>.part.meta` notes how much of each is on the disk
//! (keeping the prior snapshot as `<file>.part.meta.bak`). The next try goes on from there unless the server ETag
//! changed. The file has its own name only once it is whole.
//!
//! The room of the whole file is reserved before the first part comes, as a hard disk otherwise has it in hundreds of
//! pieces and takes longer to read it. Windows gives back what isn't filled when the file is closed, so nothing of it
//! stays behind and the end of the file never says more than what has come. Only on a fast line the file ends up in
//! pieces after all: there the zeros that Windows writes up to each part would hold up the download.

use std::ffi::OsString;
use std::fs::{self, File};
use std::io;
use std::os::windows::fs::{FileExt, OpenOptionsExt};
use std::os::windows::io::AsRawHandle;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc::{RecvTimeoutError, channel};
use std::sync::{Arc, Mutex, PoisonError, RwLock, Weak};
use std::time::{Duration, Instant};

use serde_json::{Value, json};
use windows::Win32::Foundation::{HANDLE, MAX_PATH};
use windows::Win32::Storage::FileSystem::{
    FILE_ALLOCATION_INFO, FILE_READ_ATTRIBUTES, FILE_STANDARD_INFO, FileAllocationInfo, FileStandardInfo,
    GetDiskFreeSpaceExW, GetFileInformationByHandleEx, GetVolumePathNameW, SetFileInformationByHandle,
};
use windows::Win32::System::IO::DeviceIoControl;
use windows::Win32::System::Ioctl::FSCTL_SET_SPARSE;
use windows::core::{HRESULT, HSTRING};

use crate::{Failure, Web, WebError};

const CONNECTIONS: usize = 8;
/// A longer file has more parts than connections. They are begun in the file's order, as Windows writes zeros up to a
/// part that begins behind the others.
const PART: u64 = 32 << 20;
/// A shorter one comes in one part.
const WORTH_PARTS: u64 = 1 << 20;
/// How much a connection gathers before it writes, and for how long on a slow line.
const PIECE: usize = 256 << 10;
const LONGEST_GATHERING: Duration = Duration::from_secs(1);
/// All that a power cut can lose.
const BETWEEN_NOTES: Duration = Duration::from_secs(2);
/// How soon a click on Pause or Cancel is noticed.
const LOOK: Duration = Duration::from_millis(100);
/// In bytes a second. When more than this comes, a hard disk may not have the time to write zeros up to each part too.
const FAST: f64 = 30e6;
/// Servers drop long connections now and then. The waits begin again whenever something came, so only a connection that
/// stays dead ends the download.
const WAITS: [u64; 5] = [1, 2, 4, 8, 16];
/// Some virus scanners hold a large new file for that long.
const LONGEST_RENAME: Duration = Duration::from_secs(60);
const DISK_FULL: i32 = 112;
const OTHER_PART: &str = "The server didn't send what Skryb asked for. Try again later.";
const IN_USE: &str = "A virus scanner or another program is still using Skryb's files. Try again in a few minutes.";

pub struct Wanted<'a> {
    pub url: &'a str,
    pub target: &'a Path,
    pub size: u64,
}

struct Part {
    from: u64,
    length: u64,
    done: AtomicU64,
}

impl Part {
    fn done(&self) -> u64 {
        self.done.load(Ordering::Acquire)
    }

    fn is_whole(&self) -> bool {
        self.done() >= self.length
    }
}

/// What the connections share.
struct Shared {
    web: Web,
    url: String,
    /// ETag observed from the server, saved in the sidecar for resume checks.
    etag: RwLock<Option<String>>,
    /// None once the download is over. A connection that waits for a silent server can't be told, and finds out here.
    file: RwLock<Option<File>>,
    parts: Vec<Part>,
    next: AtomicUsize,
    is_over: AtomicBool,
}

/// The downloads that run, each with its drive.
static RUNNING: Mutex<Vec<(Drive, Weak<Shared>)>> = Mutex::new(Vec::new());

/// Bring a file. `on_progress` hears about ten times a second how much of it is there, and `stop` is asked as often.
pub fn fetch(web: &Web, wanted: &Wanted, on_progress: &dyn Fn(u64), stop: &dyn Fn() -> bool) -> Result<(), Failure> {
    if stop() {
        return Err(Failure::Stopped);
    }
    let (part, note, bak) = beside(wanted.target);
    if let Some(folder) = wanted.target.parent() {
        fs::create_dir_all(folder)?;
    }
    let mut saved = noted(&part, &note, &bak, wanted);
    if let Some(ref progress) = saved
        && let Some(ref saved_etag) = progress.etag
    {
        match web.head_until(wanted.url, stop) {
            Ok((200, Some(server_etag))) if server_etag != *saved_etag => {
                log::info!("ETag changed for {}; restarting download from scratch.", wanted.url);
                saved = None;
            }
            Err(WebError::Cancelled) => return Err(Failure::Stopped),
            _ => {}
        }
    }
    if stop() {
        return Err(Failure::Stopped);
    }
    let (done, saved_etag) = match saved {
        Some(progress) => (progress.done, progress.etag),
        None => (Vec::new(), None),
    };
    let file = if done.is_empty() {
        fresh(&part, &note, &bak, wanted.size)?
    } else {
        File::options().write(true).open(&part)?
    };
    if !reserve(&file, wanted.size)? {
        make_sparse(&file);
    }
    let shared = Arc::new(Shared {
        web: web.clone(),
        url: wanted.url.to_owned(),
        etag: RwLock::new(saved_etag),
        file: RwLock::new(Some(file)),
        parts: parts_of(wanted.size, &done),
        next: AtomicUsize::new(0),
        is_over: AtomicBool::new(false),
    });
    {
        let mut running = RUNNING.lock().unwrap_or_else(PoisonError::into_inner);
        running.retain(|(_, other)| other.strong_count() > 0);
        running.push((drive_of(&part), Arc::downgrade(&shared)));
    }
    let ended = shared.bring_all(wanted, &note, &bak, on_progress, stop);
    let kept = shared.write_note(wanted, &note, &bak);
    shared.close();
    ended?;
    kept?;
    on_progress(wanted.size);
    if fs::metadata(&part)?.len() != wanted.size {
        return Err(Failure::Unfit("The download came out incomplete. Try again.".into()));
    }
    give_name(&part, wanted.target, stop)?;
    let _ = fs::remove_file(&note);
    let _ = fs::remove_file(&bak);
    let _ = fs::remove_file(with_added(wanted.target, ".part.json"));
    Ok(())
}

/// How much of its room a download of `target` that didn't end has taken: what has come, and the zeros between its
/// parts. What is only reserved isn't in it.
pub fn room_taken(target: &Path) -> u64 {
    let part = File::options().access_mode(FILE_READ_ATTRIBUTES.0).open(with_added(target, ".part"));
    // A sparse file has less than it is long, one with its room reserved more.
    let taken = |about: FILE_STANDARD_INFO| about.AllocationSize.min(about.EndOfFile) as u64;
    part.ok().and_then(|part| about(&part)).map_or(0, taken)
}

/// The same for all of `folder`, with the files that are whole.
pub fn room_taken_in(folder: &Path) -> u64 {
    let taken = |file: fs::DirEntry| {
        let (path, name) = (file.path(), file.file_name().to_string_lossy().into_owned());
        match name.strip_suffix(".part") {
            Some(target) => room_taken(&path.with_file_name(target)),
            None if name.contains(".part") => 0,
            None => file.metadata().ok().filter(fs::Metadata::is_file).map_or(0, |about| about.len()),
        }
    };
    fs::read_dir(folder).into_iter().flatten().flatten().map(taken).fold(0, u64::saturating_add)
}

/// How much room the drive of `folder`, which has to be there, has for this user. What running downloads have reserved
/// counts as free until they fill it, so that it takes nothing off twice to subtract what they still bring.
pub fn room_at(folder: &Path) -> io::Result<u64> {
    let drive = drive_of(folder);
    let running = RUNNING.lock().unwrap_or_else(PoisonError::into_inner);
    let on_it = running.iter().filter(|(other, _)| *other == drive).filter_map(|(_, shared)| shared.upgrade());
    let unfilled = on_it.map(|shared| shared.unfilled()).fold(0, u64::saturating_add);
    Ok(free_at(folder)?.saturating_add(unfilled))
}

fn free_at(folder: &Path) -> io::Result<u64> {
    let mut free = 0;
    // SAFETY: the path and the number outlive the call.
    unsafe { GetDiskFreeSpaceExW(&HSTRING::from(folder), Some(&mut free), None, None) }?;
    Ok(free)
}

impl Shared {
    fn bring_all(
        self: &Arc<Self>,
        wanted: &Wanted,
        note: &Path,
        bak: &Path,
        on_progress: &dyn Fn(u64),
        stop: &dyn Fn() -> bool,
    ) -> Result<(), Failure> {
        let (tell, told) = channel();
        for number in 0..CONNECTIONS.min(self.parts.len()) {
            let (shared, tell) = (Arc::clone(self), tell.clone());
            let work = move || drop(tell.send(shared.work()));
            std::thread::Builder::new().name(format!("download-{number}")).spawn(work)?;
        }
        drop(tell);
        let (began, before) = (Instant::now(), self.done());
        let mut note_at = began + BETWEEN_NOTES;
        loop {
            if stop() {
                return Err(Failure::Stopped);
            }
            on_progress(self.done());
            match told.recv_timeout(LOOK) {
                Ok(ended) => ended?,
                Err(RecvTimeoutError::Timeout) => {}
                Err(RecvTimeoutError::Disconnected) => break,
            }
            if Instant::now() >= note_at {
                if let Err(error) = self.write_note(wanted, note, bak) {
                    log::warn!("How far {} is wasn't noted: {error}", wanted.target.display());
                }
                if self.done().saturating_sub(before) as f64 > FAST * began.elapsed().as_secs_f64()
                    && let Some(file) = &*self.file.read().unwrap_or_else(PoisonError::into_inner)
                {
                    make_sparse(file);
                }
                note_at = Instant::now() + BETWEEN_NOTES;
            }
        }
        if self.parts.iter().all(Part::is_whole) { Ok(()) } else { Err(WebError::Unreachable(0).into()) }
    }

    fn done(&self) -> u64 {
        self.parts.iter().map(Part::done).sum()
    }

    /// How much room the file has on the disk for what is still to come.
    fn unfilled(&self) -> u64 {
        let file = self.file.read().unwrap_or_else(PoisonError::into_inner);
        let held = file.as_ref().and_then(about).map_or(0, |about| about.AllocationSize as u64);
        held.saturating_sub(self.done())
    }

    fn is_over(&self) -> bool {
        self.is_over.load(Ordering::Acquire)
    }

    fn close(&self) {
        self.is_over.store(true, Ordering::Release);
        *self.file.write().unwrap_or_else(PoisonError::into_inner) = None;
    }

    /// Note what is on the disk: what has arrived by now, once Windows has written it there.
    fn write_note(&self, wanted: &Wanted, note: &Path, bak: &Path) -> io::Result<()> {
        let done: Vec<u64> = self.parts.iter().map(Part::done).collect();
        if let Some(file) = &*self.file.read().unwrap_or_else(PoisonError::into_inner) {
            file.sync_data()?;
        }
        let etag = self.etag.read().unwrap_or_else(PoisonError::into_inner).clone();
        let staged = with_added(note, ".tmp");
        let payload = json!({"url": wanted.url, "etag": etag, "size": wanted.size, "done": done}).to_string();
        let mut tmp = File::create(&staged)?;
        io::Write::write_all(&mut tmp, payload.as_bytes())?;
        tmp.sync_data()?;
        drop(tmp);
        if note.exists() {
            let _ = fs::rename(note, bak);
        }
        if let Err(err) = fs::rename(&staged, note) {
            let _ = fs::remove_file(&staged);
            return Err(err);
        }
        Ok(())
    }

    // -- one connection --

    fn work(&self) -> Result<(), Failure> {
        while !self.is_over()
            && let Some(part) = self.parts.get(self.next.fetch_add(1, Ordering::Relaxed))
        {
            self.bring(part)?;
        }
        Ok(())
    }

    fn bring(&self, part: &Part) -> Result<(), Failure> {
        let mut waits = WAITS.iter();
        loop {
            let before = part.done();
            if part.is_whole() || self.is_over() {
                return Ok(());
            }
            let failed = self.stream(part).err();
            if part.is_whole() || self.is_over() {
                return Ok(());
            }
            let is_final = match &failed {
                Some(Failure::Disk(error)) => error.raw_os_error() == Some(DISK_FULL), // waiting makes no room
                Some(Failure::Web(error)) => error.is_final(),
                Some(Failure::Unfit(_)) => true,
                _ => false,
            };
            if part.done() > before {
                waits = WAITS.iter();
            }
            let wait = waits.next().filter(|_| !is_final);
            let Some(wait) = wait else { return Err(failed.unwrap_or(WebError::Unreachable(0).into())) };
            log::warn!(
                "A part of {} stopped at {} of {} bytes, trying again in {wait}s: {failed:?}",
                self.url,
                part.done(),
                part.length
            );
            let until = Instant::now() + Duration::from_secs(*wait);
            while Instant::now() < until && !self.is_over() {
                std::thread::sleep(LOOK);
            }
        }
    }

    /// Bring what is missing of `part` for as long as the connection lasts.
    fn stream(&self, part: &Part) -> Result<(), Failure> {
        let from = part.from + part.done();
        let mut answer = self.web.get(&self.url, Some((from, part.from + part.length - 1)))?;
        match answer.status {
            206 if answer.starts_at() == Some(from) => {}
            206 => return Err(Failure::Unfit(OTHER_PART.into())),
            // A server that doesn't know ranges sends the file from its start.
            200 if part.from == 0 => part.done.store(0, Ordering::Release),
            status => return Err(WebError::Refused(status).into()),
        }
        if let Some(tag) = answer.etag() {
            let mut slot = self.etag.write().unwrap_or_else(PoisonError::into_inner);
            if slot.is_none() {
                *slot = Some(tag);
            }
        }
        let mut piece = Vec::with_capacity(PIECE);
        while !part.is_whole() && !self.is_over() {
            let (began, room) = (Instant::now(), PIECE.min((part.length - part.done()) as usize));
            piece.clear();
            let mut broken = None;
            while piece.len() < room && began.elapsed() < LONGEST_GATHERING {
                match answer.read_on(&mut piece, room) {
                    Ok(0) => break,
                    Ok(_) => {}
                    Err(error) => {
                        broken = Some(error);
                        break;
                    }
                }
            }
            if !piece.is_empty() {
                self.write(part, &piece)?;
            }
            if let Some(error) = broken {
                return Err(error.into());
            }
            if piece.is_empty() {
                return Ok(());
            }
        }
        Ok(())
    }

    fn write(&self, part: &Part, piece: &[u8]) -> io::Result<()> {
        let file = self.file.read().unwrap_or_else(PoisonError::into_inner);
        let Some(file) = &*file else { return Ok(()) };
        let mut written = 0;
        while written < piece.len() {
            written += file.seek_write(&piece[written..], part.from + part.done() + written as u64)?;
        }
        part.done.fetch_add(piece.len() as u64, Ordering::AcqRel);
        Ok(())
    }
}

fn beside(target: &Path) -> (PathBuf, PathBuf, PathBuf) {
    (with_added(target, ".part"), with_added(target, ".part.meta"), with_added(target, ".part.meta.bak"))
}

struct SavedNote {
    done: Vec<u64>,
    etag: Option<String>,
}

fn with_added(path: &Path, ending: &str) -> PathBuf {
    let mut name = OsString::from(path);
    name.push(ending);
    name.into()
}

fn parts_of(size: u64, done: &[u64]) -> Vec<Part> {
    let count = if size < WORTH_PARTS { 1 } else { (size / PART).max(CONNECTIONS as u64) };
    let length = size / count;
    let part = |number: u64| Part {
        from: number * length,
        length: if number + 1 == count { size - number * length } else { length },
        done: AtomicU64::new(done.get(number as usize).copied().unwrap_or(0)),
    };
    (0..count).map(part).collect()
}

fn parse_note(bytes: &[u8], length: u64, wanted: &Wanted) -> Option<SavedNote> {
    let note: Value = serde_json::from_slice(bytes).ok()?;
    if note["url"] != wanted.url || note["size"] != wanted.size || length > wanted.size {
        return None;
    }
    let done: Vec<u64> = note["done"].as_array()?.iter().map(Value::as_u64).collect::<Option<_>>()?;
    let parts = parts_of(wanted.size, &[]);
    let fits = |(done, part): (&u64, &Part)| *done <= part.length && (*done == 0 || part.from + done <= length);
    if done.len() != parts.len() || !done.iter().zip(&parts).all(fits) {
        return None;
    }
    let etag = note.get("etag").and_then(Value::as_str).map(str::to_owned);
    Some(SavedNote { done, etag })
}

/// How much of each part an earlier try has left, or nothing when that was another file.
/// Falls back to `.part.meta.bak` if `.part.meta` was truncated or corrupted.
fn noted(part: &Path, note: &Path, bak: &Path, wanted: &Wanted) -> Option<SavedNote> {
    let length = fs::metadata(part).ok()?.len();
    for candidate in [note, bak, &with_added(wanted.target, ".part.json")] {
        if let Ok(bytes) = fs::read(candidate)
            && let Some(parsed) = parse_note(&bytes, length, wanted)
        {
            return Some(parsed);
        }
    }
    None
}

/// An empty file, once nothing of an earlier try is left.
fn fresh(part: &Path, note: &Path, bak: &Path, size: u64) -> Result<File, Failure> {
    for old in [note, bak, part] {
        match fs::remove_file(old) {
            Err(error) if error.kind() != io::ErrorKind::NotFound => return Err(error.into()),
            _ => {}
        }
    }
    if free_at(part.parent().unwrap_or(part))? < size {
        return Err(io::Error::from_raw_os_error(DISK_FULL).into()); // said now, not once the disk is full
    }
    Ok(File::create(part)?)
}

/// Reserve room for a file of `size`, in one piece if the drive has one, and leave the file's end where it is. What isn't
/// filled is free again once the file is closed. Says whether that worked: some drives don't, and neither do sparse
/// files, which older versions of Skryb began.
pub fn reserve(file: &File, size: u64) -> io::Result<bool> {
    let wanted = FILE_ALLOCATION_INFO { AllocationSize: size as i64 };
    // SAFETY: the file is open, and `wanted` is what this kind of call reads.
    let asked = unsafe {
        SetFileInformationByHandle(
            HANDLE(file.as_raw_handle()),
            FileAllocationInfo,
            (&raw const wanted).cast(),
            size_of_val(&wanted) as u32,
        )
    };
    match asked {
        Err(error) if error.code() == HRESULT::from_win32(DISK_FULL as u32) => {
            Err(io::Error::from_raw_os_error(DISK_FULL))
        }
        _ => Ok(about(file).is_some_and(|about| about.AllocationSize >= wanted.AllocationSize)),
    }
}

/// From here on Windows writes no zeros up to a part, and gives back the room that is reserved there. A drive that knows
/// no sparse files refuses, and is only slower.
fn make_sparse(file: &File) {
    // SAFETY: the file is open.
    let _ = unsafe {
        DeviceIoControl(HANDLE(file.as_raw_handle()), FSCTL_SET_SPARSE, None, 0, None, 0, Some(&mut 0), None)
    };
}

fn about(file: &File) -> Option<FILE_STANDARD_INFO> {
    let mut about = FILE_STANDARD_INFO::default();
    // SAFETY: the file is open, and there is room for what this kind of call writes.
    unsafe {
        GetFileInformationByHandleEx(
            HANDLE(file.as_raw_handle()),
            FileStandardInfo,
            (&raw mut about).cast(),
            size_of_val(&about) as u32,
        )
    }
    .ok()?;
    Some(about)
}

type Drive = [u16; MAX_PATH as usize + 1];

fn drive_of(path: &Path) -> Drive {
    let mut drive = [0; MAX_PATH as usize + 1];
    // SAFETY: the path outlives the call. If it fails, only what is reserved there isn't counted.
    let _ = unsafe { GetVolumePathNameW(&HSTRING::from(path), &mut drive) };
    drive
}

fn give_name(part: &Path, target: &Path, stop: &dyn Fn() -> bool) -> Result<(), Failure> {
    let latest = Instant::now() + LONGEST_RENAME;
    loop {
        match fs::rename(part, target) {
            Ok(()) => return Ok(()),
            Err(error)
                if error.kind() != io::ErrorKind::PermissionDenied
                    && !matches!(error.raw_os_error(), Some(32 | 33)) =>
            {
                return Err(error.into());
            }
            Err(_) if stop() => return Err(Failure::Stopped),
            Err(_) if Instant::now() > latest => return Err(Failure::Unfit(IN_USE.into())),
            Err(_) => std::thread::sleep(LOOK),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::cell::{Cell, RefCell};

    use super::*;
    use crate::testing::{Scratch, Server, noise, pieces};

    struct Rig {
        folder: Scratch,
        server: Server,
        content: Vec<u8>,
        web: Web,
    }

    fn rig(size: usize) -> Rig {
        let (server, content) = (Server::start(), noise(size));
        server.put("/file", &content);
        Rig { folder: Scratch::new(), server, content, web: Web::new("test").unwrap() }
    }

    impl Rig {
        fn bring(&self, on_progress: &dyn Fn(u64), stop: &dyn Fn() -> bool) -> Result<(), Failure> {
            let (url, target) = (format!("{}/file", self.server.address()), self.target());
            fetch(&self.web, &Wanted { url: &url, target: &target, size: self.content.len() as u64 }, on_progress, stop)
        }

        fn target(&self) -> PathBuf {
            self.folder.join("models").join("größe.bin")
        }

        /// How much of the file the next try has.
        fn kept(&self) -> u64 {
            let (url, target) = (format!("{}/file", self.server.address()), self.target());
            let (part, note, bak) = beside(&target);
            let wanted = Wanted { url: &url, target: &target, size: self.content.len() as u64 };
            noted(&part, &note, &bak, &wanted).map_or(0, |saved| saved.done.iter().sum())
        }

        fn is_there_alone(&self) -> bool {
            let files = fs::read_dir(self.folder.join("models")).unwrap().count();
            files == 1 && fs::read(self.target()).unwrap() == self.content
        }
    }

    #[test]
    fn what_comes_in_parts_lies_together_on_the_drive_also_after_a_pause() {
        let rig = rig(16 << 20);
        rig.server.wait_between_pieces(Duration::from_millis(1));
        let done = Cell::new(0);
        let stopped = rig.bring(&|so_far| done.set(so_far), &|| done.get() > 6 << 20);
        assert!(matches!(stopped, Err(Failure::Stopped)));
        let paused = pieces(&beside(&rig.target()).0);
        rig.bring(&|_| (), &|| false).unwrap();
        assert!(rig.is_there_alone());
        let whole = pieces(&rig.target());
        // One of each, and one more where the drive had no larger piece.
        assert!(paused <= 2 && whole <= 4, "{paused} pieces while paused, {whole} in the end");
    }

    #[test]
    fn room_that_is_only_reserved_is_neither_taken_nor_gone_and_given_back_by_a_pause() {
        let size = 24 << 20;
        let rig = rig(size as usize);
        let (target, folder) = (rig.target(), rig.folder.join("models"));
        let (part, ..) = beside(&target);
        let on_disk = || about(&File::open(&part).unwrap()).unwrap();
        rig.server.wait_between_pieces(Duration::from_millis(10));
        let seen = Cell::new(false);
        let look = |done: u64| {
            if done > 1 << 20 {
                assert!(on_disk().EndOfFile < size && on_disk().AllocationSize >= size);
                assert!(room_taken(&target) < size as u64);
                // Others use the drive too, so half of it has to do.
                assert!(room_at(&folder).unwrap() > free_at(&folder).unwrap() + (size as u64 - done) / 2);
                seen.set(true);
            }
        };
        assert!(matches!(rig.bring(&look, &|| seen.get()), Err(Failure::Stopped)));
        assert!(on_disk().AllocationSize < on_disk().EndOfFile + (1 << 20));
        assert!(room_taken(&target) >= rig.kept() && room_taken(&target) < size as u64);
        assert_eq!(room_taken_in(&folder), room_taken(&target));
    }

    #[test]
    fn a_reserved_file_that_turns_sparse_halfway_keeps_what_it_has() {
        let (folder, content) = (Scratch::new(), noise(8 << 20));
        let path = folder.join("file.part");
        let file = File::create(&path).unwrap();
        assert!(reserve(&file, 8 << 20).unwrap());
        let put = |numbers: &[usize]| {
            for from in numbers.iter().map(|number| number << 20) {
                file.seek_write(&content[from..from + (1 << 20)], from as u64).unwrap();
            }
        };
        put(&[0, 3]);
        make_sparse(&file);
        put(&[6, 1, 4]);
        assert!(about(&file).unwrap().AllocationSize < 8 << 20, "it has to be sparse");
        put(&[7, 2, 5]);
        drop(file);
        assert!(fs::read(path).unwrap() == content);
    }

    #[test]
    fn a_sparse_file_an_older_skryb_began_is_gone_on_with() {
        let rig = rig(9 << 20);
        let (part, note, _bak) = beside(&rig.target());
        fs::create_dir_all(rig.folder.join("models")).unwrap();
        let begun = File::create(&part).unwrap();
        make_sparse(&begun);
        assert!(!reserve(&begun, 9 << 20).unwrap());
        begun.seek_write(&rig.content[..1 << 20], 0).unwrap();
        begun.sync_data().unwrap();
        drop(begun);
        let url = format!("{}/file", rig.server.address());
        fs::write(&note, json!({"url": url, "size": 9 << 20, "done": [1 << 20, 0, 0, 0, 0, 0, 0, 0]}).to_string())
            .unwrap();
        assert_eq!((rig.kept(), room_taken(&rig.target())), (1 << 20, 1 << 20));
        rig.bring(&|_| (), &|| false).unwrap();
        assert!(rig.is_there_alone());
        assert_eq!(rig.server.sent(), 8 << 20);
    }

    #[test]
    fn a_file_comes_whole_in_parts_whatever_its_size() {
        for size in [0, 1, 4000, (1 << 20) - 1, (9 << 20) + 7] {
            let rig = rig(size);
            let told = RefCell::new(Vec::new());
            rig.bring(&|done| told.borrow_mut().push(done), &|| false).unwrap();
            assert!(rig.is_there_alone(), "{size}");
            assert!(told.borrow().is_sorted() && told.borrow().last() == Some(&(size as u64)));
        }
    }

    #[test]
    fn connections_that_break_go_on_where_they_were() {
        let rig = rig(9 << 20);
        rig.server.break_after(300_000, 6);
        rig.bring(&|_| (), &|| false).unwrap();
        assert!(rig.is_there_alone());
        assert!(rig.server.sent() < (9 << 20) + 6 * 300_000);
    }

    #[test]
    fn a_server_that_knows_no_ranges_sends_a_small_file_again() {
        let rig = rig((1 << 20) - 1);
        rig.server.forget_ranges();
        rig.server.break_after(300_000, 1);
        rig.bring(&|_| (), &|| false).unwrap();
        assert!(rig.is_there_alone());
    }

    #[test]
    fn another_part_than_the_one_asked_for_is_refused() {
        let rig = rig(9 << 20);
        rig.server.send_the_start();
        assert!(matches!(rig.bring(&|_| (), &|| false), Err(Failure::Unfit(_))));
        assert!(!rig.target().exists());
    }

    #[test]
    fn a_stopped_download_is_picked_up_and_brings_only_the_rest() {
        let rig = rig(12 << 20);
        rig.server.wait_between_pieces(Duration::from_millis(10));
        let done = Cell::new(0);
        let stopped = rig.bring(&|so_far| done.set(so_far), &|| done.get() > 4 << 20);
        assert!(matches!(stopped, Err(Failure::Stopped)));
        assert!(!rig.target().exists());
        let kept = rig.kept();
        assert!(kept > 4 << 20);
        rig.server.wait_between_pieces(Duration::ZERO);
        let before = rig.server.sent_once_quiet();
        let first = Cell::new(None);
        rig.bring(&|so_far| first.set(first.get().or(Some(so_far))), &|| false).unwrap();
        assert_eq!(first.get(), Some(kept));
        assert!(rig.is_there_alone());
        assert!(rig.server.sent() - before <= (12 << 20) - kept);
    }

    #[test]
    fn what_is_left_of_another_file_is_not_gone_on_from() {
        let rig = rig(2 << 20);
        fs::create_dir_all(rig.folder.join("models")).unwrap();
        let (part, note, _bak) = beside(&rig.target());
        for text in ["{", r#"{"url": "http://other/file", "size": 2097152, "done": [9,9,9,9,9,9,9,9]}"#] {
            fs::write(&part, vec![7; 1000]).unwrap();
            fs::write(&note, text).unwrap();
            rig.bring(&|_| (), &|| false).unwrap();
            assert!(rig.is_there_alone());
        }
    }

    #[test]
    fn changed_etag_restarts_from_scratch_instead_of_resuming() {
        let rig = rig(9 << 20);
        rig.server.set_etag("/file", "\"v1\"");
        rig.server.wait_between_pieces(Duration::from_millis(10));
        let done = Cell::new(0);
        let stopped = rig.bring(&|so_far| done.set(so_far), &|| done.get() > 2 << 20);
        assert!(matches!(stopped, Err(Failure::Stopped)));
        assert!(rig.kept() > 0);

        // Server serves new content under a new ETag of the same length.
        let replacement = noise(9 << 20);
        let mut flipped = replacement;
        for byte in &mut flipped {
            *byte ^= 0x55;
        }
        rig.server.put("/file", &flipped);
        rig.server.set_etag("/file", "\"v2\"");
        rig.server.wait_between_pieces(Duration::ZERO);
        let before_sent = rig.server.sent_once_quiet();
        rig.bring(&|_| (), &|| false).unwrap();
        assert_eq!(fs::read(rig.target()).unwrap(), flipped);
        assert!(rig.server.sent() - before_sent >= 9 << 20);
    }

    #[test]
    fn corrupt_primary_sidecar_recovers_from_bak_backup() {
        let rig = rig(9 << 20);
        rig.server.wait_between_pieces(Duration::from_millis(10));
        let done = Cell::new(0);
        let stopped = rig.bring(&|so_far| done.set(so_far), &|| done.get() > 3 << 20);
        assert!(matches!(stopped, Err(Failure::Stopped)));
        let (_part, meta, bak) = beside(&rig.target());
        // Copy valid sidecar into .part.meta.bak and corrupt the primary .part.meta.
        fs::copy(&meta, &bak).unwrap();
        fs::write(&meta, b"{corrupt json").unwrap();

        let kept = rig.kept();
        assert!(kept > 3 << 20);

        rig.server.wait_between_pieces(Duration::ZERO);
        let before_sent = rig.server.sent_once_quiet();
        rig.bring(&|_| (), &|| false).unwrap();
        assert!(rig.is_there_alone());
        assert!(rig.server.sent() - before_sent <= (9 << 20) - kept);
        assert!(!meta.exists() && !bak.exists());
    }

    #[test]
    fn a_silent_server_does_not_hold_up_a_stop() {
        let rig = rig(2 << 20);
        rig.server.wait_between_pieces(Duration::from_secs(5));
        let started = Instant::now();
        let stopped = rig.bring(&|_| (), &|| started.elapsed() > Duration::from_millis(300));
        assert!(matches!(stopped, Err(Failure::Stopped)));
        assert!(started.elapsed() < Duration::from_secs(2));
    }

    #[test]
    fn a_file_the_server_does_not_have_is_told_at_once() {
        let rig = rig(5000);
        let target = rig.target();
        let url = format!("{}/other", rig.server.address());
        let started = Instant::now();
        let gone = fetch(&rig.web, &Wanted { url: &url, target: &target, size: 5000 }, &|_| (), &|| false);
        assert!(matches!(gone, Err(Failure::Web(WebError::Refused(404)))));
        assert!(started.elapsed() < Duration::from_secs(1));
    }

    #[test]
    fn stalled_resume_head_stops_promptly_without_waiting_for_network_timeout() {
        use std::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let keep_open = Arc::new(AtomicBool::new(true));
        let keep_open_srv = Arc::clone(&keep_open);
        let srv = std::thread::spawn(move || {
            let _ = listener.set_nonblocking(true);
            let mut held = Vec::new();
            while keep_open_srv.load(Ordering::Acquire) {
                if let Ok((stream, _)) = listener.accept() {
                    held.push(stream);
                }
                std::thread::sleep(Duration::from_millis(20));
            }
        });

        let dir = Scratch::new();
        let target = dir.join("model.bin");
        let url = format!("http://127.0.0.1:{port}/model.bin");
        let (part, note, _) = beside(&target);
        fs::write(&part, vec![0u8; 4096]).unwrap();
        fs::write(&note, json!({"url": url, "etag": "\"v1\"", "size": 4096, "done": [1024]}).to_string()).unwrap();

        let web = Web::new("test").unwrap();
        let started = Instant::now();
        let res = fetch(&web, &Wanted { url: &url, target: &target, size: 4096 }, &|_| (), &|| {
            started.elapsed() >= Duration::from_millis(150)
        });
        let elapsed = started.elapsed();
        keep_open.store(false, Ordering::Release);
        let _ = srv.join();

        assert!(matches!(res, Err(Failure::Stopped)), "expected Stopped, got {res:?}");
        assert!(elapsed < Duration::from_secs(2), "stalled HEAD took {elapsed:?} instead of cancelling promptly");
    }
}
