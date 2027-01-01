//! Downloading and unpacking verified `.zip` and `.tar.gz` archives atomically.

use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;
use std::fs::{self, File};
use std::io::{self, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, LazyLock, Mutex, PoisonError};
use std::time::Duration;

use crc32fast::Hasher as Crc32;
use flate2::read::{DeflateDecoder, GzDecoder};
use windows::Win32::Security::Cryptography::{
    BCRYPT_ALG_HANDLE, BCRYPT_HASH_HANDLE, BCRYPT_OPEN_ALGORITHM_PROVIDER_FLAGS, BCRYPT_SHA256_ALGORITHM,
    BCryptCloseAlgorithmProvider, BCryptCreateHash, BCryptDestroyHash, BCryptFinishHash, BCryptHashData,
    BCryptOpenAlgorithmProvider,
};

use crate::{Failure, Wanted, Web, fetch, reserve, room_taken};

const PARALLEL_UNPACK_BYTES: u64 = 4 * 1024 * 1024;
const UNPACK_BUFFER_BYTES: usize = 1024 * 1024;
const FILE_OPEN_WEIGHT: u64 = 64 * 1024;
const SMALL_ARCHIVE_BYTES: u64 = 4 * 1024 * 1024;
const MAX_CONCURRENT_SMALL_ARCHIVES: usize = 4;
const MIN_CONCURRENT_SMALL_ARCHIVES: usize = 3;
const RENAME_ATTEMPTS: usize = 120;
const RENAME_WAIT: Duration = Duration::from_millis(500);
const TURN_WAIT: Duration = Duration::from_millis(500);
const IN_USE: &str = "A virus scanner or another program is still using Skryb's files. Try again in a few minutes.";
const DAMAGED: &str = "The download was damaged. Try again.";
const INCOMPLETE: &str = "The download was incomplete. Try again.";

static TURNS: LazyLock<Mutex<HashMap<PathBuf, Arc<Mutex<()>>>>> = LazyLock::new(Default::default);

fn turn_for(target: &Path) -> Arc<Mutex<()>> {
    let mut map = TURNS.lock().unwrap_or_else(PoisonError::into_inner);
    Arc::clone(map.entry(target.to_path_buf()).or_insert_with(|| Arc::new(Mutex::new(()))))
}

/// One downloadable archive with its expected size and lowercase hex SHA-256 digest.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Archive {
    pub url: String,
    pub size: u64,
    pub sha256: String,
}

impl Archive {
    pub fn file_name(&self) -> &str {
        self.url.rsplit('/').next().unwrap_or(&self.url)
    }
}

/// Options controlling archive extraction.
#[derive(Debug, Clone, Default)]
pub struct UnpackOptions<'a> {
    /// Relative path prefixes to skip while unpacking (e.g. `["_rocm_sdk_core/lib/llvm/"]`).
    pub leave_out: &'a [&'a str],
    /// When set for `.tar.gz`, keeps only entries containing this marker and strips everything up to it (e.g. `"/src/"`).
    pub strip_through: Option<&'a str>,
}

/// Downloader interface used by `ArchivesJob`. Implemented by `Web`.
pub trait ArchiveDownloader: Send + Sync {
    fn download(&self, wanted: &Wanted, on_progress: &dyn Fn(u64), stop: &dyn Fn() -> bool) -> Result<(), Failure>;
}

impl ArchiveDownloader for Web {
    fn download(&self, wanted: &Wanted, on_progress: &dyn Fn(u64), stop: &dyn Fn() -> bool) -> Result<(), Failure> {
        fetch(self, wanted, on_progress, stop)
    }
}

type Unpacker = Arc<dyn Fn(&Path, &Path) -> Result<(), Failure> + Send + Sync>;

/// Downloads and unpacks a set of verified archives into `target`, atomically replacing broken copies.
pub struct ArchivesJob {
    pub job_id: String,
    pub archives: Vec<Archive>,
    pub target: PathBuf,
    pub landmark: String,
    downloader: Arc<dyn ArchiveDownloader>,
    unpacker: Unpacker,
    then: Arc<dyn Fn() + Send + Sync>,
    rename_attempts: usize,
    rename_wait: Duration,
}

impl ArchivesJob {
    pub fn new(
        job_id: impl Into<String>,
        archives: Vec<Archive>,
        target: PathBuf,
        landmark: impl Into<String>,
        downloader: Arc<dyn ArchiveDownloader>,
    ) -> Self {
        Self {
            job_id: job_id.into(),
            archives,
            target,
            landmark: landmark.into(),
            downloader,
            unpacker: Arc::new(|archive, folder| unpack(archive, folder, &[])),
            then: Arc::new(|| ()),
            rename_attempts: RENAME_ATTEMPTS,
            rename_wait: RENAME_WAIT,
        }
    }

    pub fn with_unpacker(
        mut self,
        unpacker: impl Fn(&Path, &Path) -> Result<(), Failure> + Send + Sync + 'static,
    ) -> Self {
        self.unpacker = Arc::new(unpacker);
        self
    }

    pub fn with_then(mut self, then: impl Fn() + Send + Sync + 'static) -> Self {
        self.then = Arc::new(then);
        self
    }

    pub fn total_bytes(&self) -> u64 {
        self.archives.iter().map(|archive| archive.size).sum()
    }

    pub fn is_done(&self) -> bool {
        self.target.join(&self.landmark).is_file()
    }

    /// Disk space needed: up to 3x the archive total until unpacked, minus bytes already on disk.
    pub fn room_needed(&self) -> u64 {
        if self.is_done() {
            return 0;
        }
        let taken: u64 = self.archives.iter().map(|archive| self.room_taken(archive)).sum();
        (3 * self.total_bytes()).saturating_sub(taken)
    }

    fn downloads_dir(&self) -> PathBuf {
        self.target.parent().unwrap_or(&self.target).join("downloads")
    }

    fn room_taken(&self, archive: &Archive) -> u64 {
        let staged = self.downloads_dir().join(archive.file_name());
        if has_size(&staged, archive.size) { archive.size } else { room_taken(&staged) }
    }

    /// Deletes staged downloads unless another job targeting the same folder is currently active.
    pub fn discard(&self) {
        let turn = turn_for(&self.target);
        if let Ok(_guard) = turn.try_lock() {
            let _ = fs::remove_dir_all(self.downloads_dir());
        }
    }

    /// Runs the download, verification, extraction, and atomic finalization.
    pub fn run(
        &self,
        on_progress: &(dyn Fn(u64, u64) + Sync),
        stop: &(dyn Fn() -> bool + Sync),
    ) -> Result<(), Failure> {
        let total = self.total_bytes();
        let progress_state = Mutex::new(0u64);
        let advance = |delta: u64| {
            let mut done = progress_state.lock().unwrap_or_else(PoisonError::into_inner);
            *done = done.saturating_add(delta).min(total);
            on_progress(*done, total);
        };

        let turn = turn_for(&self.target);
        let guard = loop {
            if let Ok(guard) = turn.try_lock() {
                break guard;
            }
            if stop() {
                return Err(Failure::Stopped);
            }
            std::thread::sleep(TURN_WAIT.min(Duration::from_millis(50)));
        };

        let result = if self.is_done() { Ok(()) } else { self.fetch_and_unpack(&advance, stop) };
        drop(guard);
        result?;
        (self.then)();
        on_progress(total, total);
        Ok(())
    }

    fn fetch_and_unpack(
        &self,
        advance: &(dyn Fn(u64) + Sync),
        stop: &(dyn Fn() -> bool + Sync),
    ) -> Result<(), Failure> {
        let unpacked = self.downloads_dir().join("unpacked");
        let _ = fs::remove_dir_all(&unpacked);
        let result = self.run_pipeline(&unpacked, advance, stop);
        let _ = fs::remove_dir_all(&unpacked);
        if result.is_ok() {
            let _ = fs::remove_dir_all(self.downloads_dir());
        }
        result
    }

    fn run_pipeline(
        &self,
        unpacked: &Path,
        advance: &(dyn Fn(u64) + Sync),
        stop: &(dyn Fn() -> bool + Sync),
    ) -> Result<(), Failure> {
        let small: Vec<&Archive> = self.archives.iter().filter(|a| a.size < SMALL_ARCHIVE_BYTES).collect();
        let large: Vec<&Archive> = self.archives.iter().filter(|a| a.size >= SMALL_ARCHIVE_BYTES).collect();
        let fetch_small_concurrently = small.len() >= MIN_CONCURRENT_SMALL_ARCHIVES;

        let (tx, rx) = std::sync::mpsc::channel::<PathBuf>();
        let failed = AtomicBool::new(false);
        let unpacker = &self.unpacker;

        let pipeline_result: Result<(), Failure> = std::thread::scope(|scope| {
            let failed_ref = &failed;
            let unpack_handle = scope.spawn(move || -> Result<(), Failure> {
                while let Ok(staged) = rx.recv() {
                    if failed_ref.load(Ordering::Acquire) {
                        return Ok(());
                    }
                    if stop() {
                        failed_ref.store(true, Ordering::Release);
                        return Err(Failure::Stopped);
                    }
                    if let Err(err) = unpacker(&staged, unpacked) {
                        failed_ref.store(true, Ordering::Release);
                        return Err(err);
                    }
                }
                Ok(())
            });

            let fetch_result: Result<(), Failure> = if !fetch_small_concurrently {
                self.archives.iter().try_for_each(|archive| {
                    let staged = self.fetch_checked(archive, advance, stop, &failed)?;
                    let _ = tx.send(staged);
                    Ok(())
                })
            } else {
                let small_res = self.fetch_small_archives(&small, &tx, advance, stop, &failed);
                if let Err(err) = small_res {
                    Err(err)
                } else {
                    large.iter().try_for_each(|archive| {
                        let staged = self.fetch_checked(archive, advance, stop, &failed)?;
                        let _ = tx.send(staged);
                        Ok(())
                    })
                }
            };

            if fetch_result.is_err() {
                failed.store(true, Ordering::Release);
            }
            drop(tx);
            let unpack_result =
                unpack_handle.join().map_err(|_| Failure::Unfit("Archive extraction thread panicked.".into()))?;
            match (fetch_result, unpack_result) {
                // If the unpacker failed first and signalled `failed`, the fetcher returns `Stopped`;
                // always report the unpacker's real cause instead of masking it as cancellation.
                (Err(Failure::Stopped), Err(unpack_err)) if !matches!(unpack_err, Failure::Stopped) => Err(unpack_err),
                (Err(fetch_err), _) => Err(fetch_err),
                (Ok(()), Err(unpack_err)) => Err(unpack_err),
                (Ok(()), Ok(())) => Ok(()),
            }
        });
        pipeline_result?;
        if stop() {
            return Err(Failure::Stopped);
        }
        self.finalize_unpacked(unpacked, stop)
    }

    fn fetch_small_archives(
        &self,
        small: &[&Archive],
        tx: &std::sync::mpsc::Sender<PathBuf>,
        advance: &(dyn Fn(u64) + Sync),
        stop: &(dyn Fn() -> bool + Sync),
        failed: &AtomicBool,
    ) -> Result<(), Failure> {
        let workers = small.len().min(MAX_CONCURRENT_SMALL_ARCHIVES);
        let queue = Mutex::new(small.iter().copied());
        std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(workers);
            for _ in 0..workers {
                handles.push(scope.spawn(|| -> Result<(), Failure> {
                    loop {
                        if failed.load(Ordering::Acquire) {
                            return Ok(());
                        }
                        let next = queue.lock().unwrap_or_else(PoisonError::into_inner).next();
                        let Some(archive) = next else { return Ok(()) };
                        match self.fetch_checked(archive, advance, stop, failed) {
                            Ok(staged) => {
                                let _ = tx.send(staged);
                            }
                            Err(err) => {
                                failed.store(true, Ordering::Release);
                                return Err(err);
                            }
                        }
                    }
                }));
            }
            let mut first_err: Option<Failure> = None;
            for handle in handles {
                let outcome = match handle.join() {
                    Ok(res) => res,
                    Err(_) => Err(Failure::Unfit("Archive download thread panicked.".into())),
                };
                if let Err(err) = outcome {
                    let replace = match (&first_err, &err) {
                        (None, _) => true,
                        (Some(Failure::Stopped), other) if !matches!(other, Failure::Stopped) => true,
                        _ => false,
                    };
                    if replace {
                        first_err = Some(err);
                    }
                }
            }
            match first_err {
                Some(err) => Err(err),
                None => Ok(()),
            }
        })
    }

    fn fetch_checked(
        &self,
        archive: &Archive,
        advance: &(dyn Fn(u64) + Sync),
        stop: &(dyn Fn() -> bool + Sync),
        failed: &AtomicBool,
    ) -> Result<PathBuf, Failure> {
        if stop() {
            return Err(Failure::Stopped);
        }
        if failed.load(Ordering::Acquire) {
            return Err(Failure::Stopped);
        }
        let staged = self.downloads_dir().join(archive.file_name());
        if has_size(&staged, archive.size) {
            advance(archive.size);
        } else {
            let prev = AtomicU64::new(0);
            let on_file_progress = |done: u64| {
                let before = prev.fetch_max(done, Ordering::AcqRel);
                if done > before {
                    advance(done - before);
                }
            };
            let wanted = Wanted { url: &archive.url, target: &staged, size: archive.size };
            self.downloader.download(&wanted, &on_file_progress, &|| stop() || failed.load(Ordering::Acquire))?;
            let reported = prev.load(Ordering::Acquire);
            if archive.size > reported {
                advance(archive.size - reported);
            }
        }
        let digest = sha256_of(&staged)?;
        if !digest.eq_ignore_ascii_case(&archive.sha256) {
            let _ = fs::remove_file(&staged);
            return Err(Failure::Unfit(DAMAGED.into()));
        }
        Ok(staged)
    }

    fn finalize_unpacked(&self, unpacked: &Path, stop: &(dyn Fn() -> bool + Sync)) -> Result<(), Failure> {
        if !unpacked.join(&self.landmark).is_file() {
            return Err(Failure::Unfit(INCOMPLETE.into()));
        }
        if renamed_in_time(
            || {
                let _ = fs::remove_dir_all(&self.target);
                fs::rename(unpacked, &self.target)
            },
            stop,
            self.rename_attempts,
            self.rename_wait,
        )? {
            Ok(())
        } else {
            Err(Failure::Unfit(IN_USE.into()))
        }
    }
}

/// Runs several `ArchivesJob`s sequentially under one combined progress bar.
pub struct JobsInOrder {
    pub job_id: String,
    jobs: Vec<ArchivesJob>,
    then: Box<dyn Fn() + Send + Sync>,
}

impl JobsInOrder {
    pub fn new(job_id: impl Into<String>, jobs: Vec<ArchivesJob>) -> Self {
        Self { job_id: job_id.into(), jobs, then: Box::new(|| ()) }
    }

    pub fn with_then(mut self, then: impl Fn() + Send + Sync + 'static) -> Self {
        self.then = Box::new(then);
        self
    }

    pub fn total_bytes(&self) -> u64 {
        self.jobs.iter().map(ArchivesJob::total_bytes).sum()
    }

    pub fn run(
        &self,
        on_progress: &(dyn Fn(u64, u64) + Sync),
        stop: &(dyn Fn() -> bool + Sync),
    ) -> Result<(), Failure> {
        let total = self.total_bytes();
        let mut before = 0u64;
        for job in &self.jobs {
            job.run(&|done, _of_this| on_progress(before + done, total), stop)?;
            before += job.total_bytes();
        }
        (self.then)();
        Ok(())
    }

    pub fn discard(&self) {
        for job in &self.jobs {
            job.discard();
        }
    }
}

fn renamed_in_time(
    mut rename: impl FnMut() -> io::Result<()>,
    stop: &dyn Fn() -> bool,
    attempts: usize,
    wait: Duration,
) -> Result<bool, Failure> {
    for _ in 0..attempts {
        match rename() {
            Ok(()) => return Ok(true),
            Err(err)
                if err.kind() == io::ErrorKind::PermissionDenied
                    || err.kind() == io::ErrorKind::AlreadyExists
                    || matches!(err.raw_os_error(), Some(5 | 32 | 33 | 183)) => {}
            Err(err) => return Err(err.into()),
        }
        if stop() {
            return Err(Failure::Stopped);
        }
        if !wait.is_zero() {
            std::thread::sleep(wait);
        }
    }
    Ok(false)
}

fn has_size(path: &Path, size: u64) -> bool {
    fs::metadata(path).is_ok_and(|meta| meta.is_file() && meta.len() == size)
}

/// Unpacks a `.zip`/`.whl` or `.tar.gz` archive into `folder`, rejecting path traversal and symlinks.
pub fn unpack(archive: &Path, folder: &Path, leave_out: &[&str]) -> Result<(), Failure> {
    unpack_with_options(archive, folder, &UnpackOptions { leave_out, strip_through: None })
}

/// Unpacks an archive with custom filtering options, rejecting zip-slip path escapes and symlinks.
pub fn unpack_with_options(archive: &Path, folder: &Path, options: &UnpackOptions<'_>) -> Result<(), Failure> {
    let name = archive.file_name().and_then(|n| n.to_str()).unwrap_or_default();
    if name.ends_with(".tar.gz") || name.ends_with(".tgz") {
        unpack_tar_gz(archive, folder, options)
    } else {
        unpack_zip(archive, folder, options.leave_out)
    }
}

/// Validates and maps an archive member path strictly inside `folder_resolved`.
/// Rejects `..` traversal, absolute paths, drive prefixes, colons, and NUL bytes.
fn safe_member_target(folder_resolved: &Path, member_name: &str) -> Result<Option<PathBuf>, Failure> {
    if member_name.contains('\0') {
        return Err(Failure::Unfit(DAMAGED.into()));
    }
    let normalized = member_name.replace('\\', "/");
    if normalized.starts_with('/') {
        return Err(Failure::Unfit(DAMAGED.into()));
    }
    let bytes = normalized.as_bytes();
    if bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
        return Err(Failure::Unfit(DAMAGED.into()));
    }
    let mut rel = PathBuf::new();
    for segment in normalized.split('/') {
        if segment.is_empty() || segment == "." {
            continue;
        }
        if segment == ".." || segment.contains(':') {
            return Err(Failure::Unfit(DAMAGED.into()));
        }
        let cleaned: String =
            segment.chars().map(|c| if matches!(c, '<' | '>' | '"' | '|' | '?' | '*') { '_' } else { c }).collect();
        let cleaned = cleaned.trim_end_matches(['.', ' ']);
        if cleaned.is_empty() {
            continue;
        }
        rel.push(cleaned);
    }
    if rel.as_os_str().is_empty() {
        return Ok(None);
    }
    for comp in rel.components() {
        if !matches!(comp, Component::Normal(_)) {
            return Err(Failure::Unfit(DAMAGED.into()));
        }
    }
    let target = folder_resolved.join(&rel);
    if !target.starts_with(folder_resolved) {
        return Err(Failure::Unfit(DAMAGED.into()));
    }
    Ok(Some(target))
}

#[derive(Clone)]
struct ZipEntry {
    name: String,
    compression_method: u16,
    crc32: u32,
    compressed_size: u64,
    uncompressed_size: u64,
    local_header_offset: u64,
    is_dir: bool,
}

fn unpack_zip(archive: &Path, folder: &Path, leave_out: &[&str]) -> Result<(), Failure> {
    fs::create_dir_all(folder)?;
    let folder_resolved = fs::canonicalize(folder).unwrap_or_else(|_| folder.to_path_buf());
    let entries = read_zip_central_directory(archive)?;

    let mut dirs = HashSet::new();
    let mut files: Vec<(ZipEntry, PathBuf)> = Vec::new();
    let mut total_uncompressed = 0u64;

    for entry in entries {
        if leave_out.iter().any(|prefix| entry.name.starts_with(prefix)) {
            continue;
        }
        let Some(target) = safe_member_target(&folder_resolved, &entry.name)? else {
            continue;
        };
        if entry.is_dir {
            dirs.insert(target);
        } else {
            if let Some(parent) = target.parent() {
                dirs.insert(parent.to_path_buf());
            }
            total_uncompressed = total_uncompressed.saturating_add(entry.uncompressed_size);
            files.push((entry, target));
        }
    }

    for dir in &dirs {
        fs::create_dir_all(dir)?;
    }
    if files.is_empty() {
        return Ok(());
    }

    if files.len() <= 1 || total_uncompressed < PARALLEL_UNPACK_BYTES {
        let mut reader = File::open(archive)?;
        for (entry, target) in &files {
            extract_zip_entry(&mut reader, entry, target)?;
        }
        return Ok(());
    }

    files.sort_by_key(|b| std::cmp::Reverse(b.0.uncompressed_size));
    let cpus = std::thread::available_parallelism().map(usize::from).unwrap_or(4);
    let n_workers = cpus.min(8).min(files.len());
    let mut buckets: Vec<Vec<(ZipEntry, PathBuf)>> = vec![Vec::new(); n_workers];
    let mut bucket_weights = vec![0u64; n_workers];
    for item in files {
        let lightest = bucket_weights.iter().enumerate().min_by_key(|&(_, weight)| *weight).map_or(0, |(idx, _)| idx);
        bucket_weights[lightest] = bucket_weights[lightest].saturating_add(item.0.uncompressed_size + FILE_OPEN_WEIGHT);
        buckets[lightest].push(item);
    }

    let stop = AtomicBool::new(false);
    std::thread::scope(|scope| {
        let stop_ref = &stop;
        let mut handles = Vec::new();
        for bucket in buckets {
            if bucket.is_empty() {
                continue;
            }
            handles.push(scope.spawn(move || -> Result<(), Failure> {
                let mut reader = File::open(archive)?;
                for (entry, target) in &bucket {
                    if stop_ref.load(Ordering::Acquire) {
                        return Ok(());
                    }
                    if let Err(err) = extract_zip_entry(&mut reader, entry, target) {
                        stop_ref.store(true, Ordering::Release);
                        return Err(err);
                    }
                }
                Ok(())
            }));
        }
        let mut first_err = None;
        for handle in handles {
            match handle.join() {
                Ok(Ok(())) => {}
                Ok(Err(err)) if first_err.is_none() => first_err = Some(err),
                Ok(Err(_)) => {}
                Err(_) if first_err.is_none() => {
                    first_err = Some(Failure::Unfit("Zip extraction worker panicked.".into()));
                }
                Err(_) => {}
            }
        }
        match first_err {
            Some(err) => Err(err),
            None => Ok(()),
        }
    })
}

fn read_zip_central_directory(archive: &Path) -> Result<Vec<ZipEntry>, Failure> {
    const EOCD_SIG: [u8; 4] = [0x50, 0x4b, 0x05, 0x06];
    const ZIP64_LOCATOR_SIG: [u8; 4] = [0x50, 0x4b, 0x06, 0x07];
    const ZIP64_EOCD_SIG: [u8; 4] = [0x50, 0x4b, 0x06, 0x06];
    const CD_SIG: [u8; 4] = [0x50, 0x4b, 0x01, 0x02];

    let mut file = File::open(archive)?;
    let file_len = file.metadata()?.len();
    if file_len < 22 {
        return Err(Failure::Unfit(DAMAGED.into()));
    }
    let tail_len = file_len.min(65_557) as usize;
    let tail_start = file_len - tail_len as u64;
    file.seek(SeekFrom::Start(tail_start))?;
    let mut tail = vec![0u8; tail_len];
    file.read_exact(&mut tail)?;

    let eocd_rel = (0..=tail_len - 22)
        .rev()
        .find(|&pos| {
            tail[pos..pos + 4] == EOCD_SIG && {
                let comment_len = u16::from_le_bytes([tail[pos + 20], tail[pos + 21]]) as usize;
                pos + 22 + comment_len == tail_len
            }
        })
        .ok_or_else(|| Failure::Unfit(DAMAGED.into()))?;

    let mut entry_count = u64::from(u16::from_le_bytes([tail[eocd_rel + 10], tail[eocd_rel + 11]]));
    let mut cd_size = u64::from(u32::from_le_bytes(tail[eocd_rel + 12..eocd_rel + 16].try_into().unwrap()));
    let mut cd_offset = u64::from(u32::from_le_bytes(tail[eocd_rel + 16..eocd_rel + 20].try_into().unwrap()));

    // Check for ZIP64 End of Central Directory Locator right before EOCD.
    let eocd_abs = tail_start + eocd_rel as u64;
    if eocd_abs >= 20 && (entry_count == 0xFFFF || cd_size == 0xFFFF_FFFF || cd_offset == 0xFFFF_FFFF) {
        let mut loc = [0u8; 20];
        file.seek(SeekFrom::Start(eocd_abs - 20))?;
        file.read_exact(&mut loc)?;
        if loc[0..4] == ZIP64_LOCATOR_SIG {
            let z64_offset = u64::from_le_bytes(loc[8..16].try_into().unwrap());
            let mut z64 = [0u8; 56];
            file.seek(SeekFrom::Start(z64_offset))?;
            file.read_exact(&mut z64)?;
            if z64[0..4] == ZIP64_EOCD_SIG {
                entry_count = u64::from_le_bytes(z64[32..40].try_into().unwrap());
                cd_size = u64::from_le_bytes(z64[40..48].try_into().unwrap());
                cd_offset = u64::from_le_bytes(z64[48..56].try_into().unwrap());
            }
        }
    }

    if cd_offset.saturating_add(cd_size) > file_len || cd_size > 128 * 1024 * 1024 {
        return Err(Failure::Unfit(DAMAGED.into()));
    }
    file.seek(SeekFrom::Start(cd_offset))?;
    let mut cd = vec![0u8; cd_size as usize];
    file.read_exact(&mut cd)?;

    let mut entries = Vec::with_capacity(entry_count.min(65_536) as usize);
    let mut pos = 0usize;
    for _ in 0..entry_count {
        if pos + 46 > cd.len() || cd[pos..pos + 4] != CD_SIG {
            return Err(Failure::Unfit(DAMAGED.into()));
        }
        let version_made_by = u16::from_le_bytes([cd[pos + 4], cd[pos + 5]]);
        let compression_method = u16::from_le_bytes([cd[pos + 10], cd[pos + 11]]);
        let crc32 = u32::from_le_bytes(cd[pos + 16..pos + 20].try_into().unwrap());
        let mut compressed_size = u64::from(u32::from_le_bytes(cd[pos + 20..pos + 24].try_into().unwrap()));
        let mut uncompressed_size = u64::from(u32::from_le_bytes(cd[pos + 24..pos + 28].try_into().unwrap()));
        let name_len = u16::from_le_bytes([cd[pos + 28], cd[pos + 29]]) as usize;
        let extra_len = u16::from_le_bytes([cd[pos + 30], cd[pos + 31]]) as usize;
        let comment_len = u16::from_le_bytes([cd[pos + 32], cd[pos + 33]]) as usize;
        let external_attr = u32::from_le_bytes(cd[pos + 38..pos + 42].try_into().unwrap());
        let mut local_header_offset = u64::from(u32::from_le_bytes(cd[pos + 42..pos + 46].try_into().unwrap()));

        let name_start = pos + 46;
        let extra_start = name_start + name_len;
        let next_pos = extra_start + extra_len + comment_len;
        if next_pos > cd.len() {
            return Err(Failure::Unfit(DAMAGED.into()));
        }

        // Reject Unix / macOS symlinks (S_IFLNK = 0o120000).
        if matches!(version_made_by >> 8, 3 | 19) {
            let mode = (external_attr >> 16) & 0o170_000;
            if mode == 0o120_000 {
                return Err(Failure::Unfit(DAMAGED.into()));
            }
        }

        if uncompressed_size == 0xFFFF_FFFF || compressed_size == 0xFFFF_FFFF || local_header_offset == 0xFFFF_FFFF {
            parse_zip64_extra(
                &cd[extra_start..extra_start + extra_len],
                &mut uncompressed_size,
                &mut compressed_size,
                &mut local_header_offset,
            );
        }

        let name = String::from_utf8_lossy(&cd[name_start..extra_start]).into_owned();
        let is_dir = name.ends_with('/') || name.ends_with('\\');
        entries.push(ZipEntry {
            name,
            compression_method,
            crc32,
            compressed_size,
            uncompressed_size,
            local_header_offset,
            is_dir,
        });
        pos = next_pos;
    }
    Ok(entries)
}

fn parse_zip64_extra(extra: &[u8], uncomp: &mut u64, comp: &mut u64, offset: &mut u64) {
    let mut i = 0;
    while i + 4 <= extra.len() {
        let header_id = u16::from_le_bytes([extra[i], extra[i + 1]]);
        let data_len = u16::from_le_bytes([extra[i + 2], extra[i + 3]]) as usize;
        i += 4;
        if i + data_len > extra.len() {
            break;
        }
        if header_id == 0x0001 {
            let mut cursor = i;
            let end = i + data_len;
            if *uncomp == 0xFFFF_FFFF && cursor + 8 <= end {
                *uncomp = u64::from_le_bytes(extra[cursor..cursor + 8].try_into().unwrap());
                cursor += 8;
            }
            if *comp == 0xFFFF_FFFF && cursor + 8 <= end {
                *comp = u64::from_le_bytes(extra[cursor..cursor + 8].try_into().unwrap());
                cursor += 8;
            }
            if *offset == 0xFFFF_FFFF && cursor + 8 <= end {
                *offset = u64::from_le_bytes(extra[cursor..cursor + 8].try_into().unwrap());
            }
            break;
        }
        i += data_len;
    }
}

/// A new file that will have `size`. A large one gets its room at once, as a hard disk otherwise has it in many pieces.
fn create(target: &Path, size: u64) -> io::Result<File> {
    let file = File::create(target)?;
    if size > UNPACK_BUFFER_BYTES as u64 {
        let _ = reserve(&file, size);
    }
    Ok(file)
}

fn extract_zip_entry(reader: &mut File, entry: &ZipEntry, target: &Path) -> Result<(), Failure> {
    const LFH_SIG: [u8; 4] = [0x50, 0x4b, 0x03, 0x04];
    reader.seek(SeekFrom::Start(entry.local_header_offset))?;
    let mut lfh = [0u8; 30];
    reader.read_exact(&mut lfh)?;
    if lfh[0..4] != LFH_SIG {
        return Err(Failure::Unfit(DAMAGED.into()));
    }
    let name_len = u16::from_le_bytes([lfh[26], lfh[27]]) as u64;
    let extra_len = u16::from_le_bytes([lfh[28], lfh[29]]) as u64;
    reader.seek(SeekFrom::Current((name_len + extra_len) as i64))?;

    let limited = reader.take(entry.compressed_size);
    let mut dst = BufWriter::with_capacity(UNPACK_BUFFER_BYTES, create(target, entry.uncompressed_size)?);
    let mut crc = Crc32::new();
    let mut written = 0u64;

    match entry.compression_method {
        0 => copy_and_hash_checked(limited, &mut dst, &mut crc, &mut written, entry.uncompressed_size, false)?,
        8 => {
            let decoder = DeflateDecoder::new(limited);
            copy_and_hash_checked(decoder, &mut dst, &mut crc, &mut written, entry.uncompressed_size, true)?;
        }
        _ => return Err(Failure::Unfit(DAMAGED.into())),
    }
    dst.flush()?;
    if written != entry.uncompressed_size || crc.finalize() != entry.crc32 {
        return Err(Failure::Unfit(DAMAGED.into()));
    }
    Ok(())
}

fn copy_and_hash_checked<R: Read, W: Write>(
    mut src: R,
    dst: &mut W,
    crc: &mut Crc32,
    written: &mut u64,
    max_bytes: u64,
    is_compressed: bool,
) -> Result<(), Failure> {
    let mut buf = vec![0u8; 64 * 1024];
    loop {
        let n = match src.read(&mut buf) {
            Ok(n) => n,
            Err(err)
                if is_compressed
                    && matches!(
                        err.kind(),
                        io::ErrorKind::InvalidInput | io::ErrorKind::InvalidData | io::ErrorKind::UnexpectedEof
                    ) =>
            {
                return Err(Failure::Unfit(DAMAGED.into()));
            }
            Err(err) => return Err(err.into()),
        };
        if n == 0 {
            break;
        }
        *written = written.saturating_add(n as u64);
        if *written > max_bytes {
            return Err(Failure::Unfit(DAMAGED.into()));
        }
        crc.update(&buf[..n]);
        dst.write_all(&buf[..n])?;
    }
    Ok(())
}

fn unpack_tar_gz(archive: &Path, folder: &Path, options: &UnpackOptions<'_>) -> Result<(), Failure> {
    fs::create_dir_all(folder)?;
    let folder_resolved = fs::canonicalize(folder).unwrap_or_else(|_| folder.to_path_buf());
    let file = File::open(archive)?;
    let mut gz = GzDecoder::new(file);

    let mut header = [0u8; 512];
    let mut gnu_long_name: Option<String> = None;
    let mut pax_path: Option<String> = None;
    let mut pax_size: Option<u64> = None;

    loop {
        if !read_tar_block(&mut gz, &mut header).map_err(classify_gzip_error)? {
            break;
        }
        if header.iter().all(|&b| b == 0) {
            break;
        }
        if !valid_tar_checksum(&header) {
            return Err(Failure::Unfit(DAMAGED.into()));
        }
        let typeflag = header[156];
        let raw_size = parse_tar_octal(&header[124..136]).ok_or_else(|| Failure::Unfit(DAMAGED.into()))?;
        let size = pax_size.take().unwrap_or(raw_size);
        let pad = (512 - (size % 512)) % 512;

        const MAX_TAR_META_BYTES: u64 = 1024 * 1024;
        let padded_size = size.checked_add(pad).ok_or_else(|| Failure::Unfit(DAMAGED.into()))?;

        if typeflag == b'L' {
            if size > MAX_TAR_META_BYTES {
                return Err(Failure::Unfit(DAMAGED.into()));
            }
            let data = read_exact_vec(&mut gz, size as usize)?;
            skip_exact(&mut gz, pad)?;
            let name = String::from_utf8_lossy(&data).trim_end_matches('\0').to_owned();
            gnu_long_name = Some(name);
            continue;
        }
        if typeflag == b'x' || typeflag == b'g' {
            if size > MAX_TAR_META_BYTES {
                return Err(Failure::Unfit(DAMAGED.into()));
            }
            let data = read_exact_vec(&mut gz, size as usize)?;
            skip_exact(&mut gz, pad)?;
            if typeflag == b'x' {
                parse_pax_records(&data, &mut pax_path, &mut pax_size);
            }
            continue;
        }

        let raw_name = pax_path.take().or_else(|| gnu_long_name.take()).unwrap_or_else(|| tar_header_name(&header));

        // Reject symlinks, hardlinks, and special device/FIFO nodes.
        if matches!(typeflag, b'1' | b'2' | b'3' | b'4' | b'6') {
            return Err(Failure::Unfit(DAMAGED.into()));
        }

        let effective_name = match options.strip_through {
            Some(marker) => match raw_name.split_once(marker) {
                Some((_, rest)) if !rest.is_empty() => rest,
                _ => {
                    skip_exact(&mut gz, padded_size)?;
                    continue;
                }
            },
            None => raw_name.as_str(),
        };

        if options.leave_out.iter().any(|prefix| effective_name.starts_with(prefix)) {
            skip_exact(&mut gz, padded_size)?;
            continue;
        }

        let Some(target) = safe_member_target(&folder_resolved, effective_name)? else {
            skip_exact(&mut gz, padded_size)?;
            continue;
        };

        match typeflag {
            b'5' => {
                fs::create_dir_all(&target)?;
                skip_exact(&mut gz, padded_size)?;
            }
            b'0' | 0 => {
                if let Some(parent) = target.parent() {
                    fs::create_dir_all(parent)?;
                }
                let mut dst = BufWriter::new(create(&target, size)?);
                let mut limited = (&mut gz).take(size);
                let copied = io::copy(&mut limited, &mut dst).map_err(classify_gzip_error)?;
                dst.flush()?;
                if copied != size {
                    return Err(Failure::Unfit(DAMAGED.into()));
                }
                skip_exact(&mut gz, pad).map_err(classify_gzip_error)?;
            }
            _ => {
                skip_exact(&mut gz, padded_size)?;
            }
        }
    }
    Ok(())
}

fn classify_gzip_error(err: io::Error) -> Failure {
    if matches!(err.kind(), io::ErrorKind::InvalidInput | io::ErrorKind::InvalidData | io::ErrorKind::UnexpectedEof) {
        Failure::Unfit(DAMAGED.into())
    } else {
        Failure::Disk(err)
    }
}

fn read_tar_block<R: Read>(reader: &mut R, buf: &mut [u8; 512]) -> io::Result<bool> {
    let mut read = 0;
    while read < 512 {
        let n = reader.read(&mut buf[read..])?;
        if n == 0 {
            if read == 0 {
                return Ok(false);
            }
            return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "truncated tar header"));
        }
        read += n;
    }
    Ok(true)
}

fn valid_tar_checksum(header: &[u8; 512]) -> bool {
    let Some(expected) = parse_tar_octal(&header[148..156]) else {
        return false;
    };
    let unsigned_sum: u64 = header
        .iter()
        .enumerate()
        .map(|(idx, &b)| if (148..156).contains(&idx) { u64::from(b' ') } else { u64::from(b) })
        .sum();
    if unsigned_sum == expected {
        return true;
    }
    let signed_sum: i64 = header
        .iter()
        .enumerate()
        .map(|(idx, &b)| if (148..156).contains(&idx) { i64::from(b' ') } else { i64::from(b as i8) })
        .sum();
    signed_sum as u64 == expected
}

fn parse_tar_octal(field: &[u8]) -> Option<u64> {
    if let Some(&first) = field.first()
        && first & 0x80 != 0
    {
        // Reject negative two's-complement or >64-bit GNU base-256 sizes.
        if first != 0x80 {
            return None;
        }
        let rest = &field[1..];
        let overflow_prefix = rest.len().saturating_sub(8);
        if rest[..overflow_prefix].iter().any(|&b| b != 0) {
            return None;
        }
        let mut value = 0u64;
        for &b in &rest[overflow_prefix..] {
            value = (value << 8) | u64::from(b);
        }
        return Some(value);
    }
    let text = std::str::from_utf8(field).ok()?.trim_matches(|c: char| c == '\0' || c.is_ascii_whitespace());
    if text.is_empty() {
        return Some(0);
    }
    u64::from_str_radix(text, 8).ok()
}

fn tar_header_name(header: &[u8; 512]) -> String {
    let name_bytes = &header[0..100];
    let name_end = name_bytes.iter().position(|&b| b == 0).unwrap_or(name_bytes.len());
    let name = String::from_utf8_lossy(&name_bytes[..name_end]);
    let prefix_bytes = &header[345..500];
    let prefix_end = prefix_bytes.iter().position(|&b| b == 0).unwrap_or(prefix_bytes.len());
    let prefix = String::from_utf8_lossy(&prefix_bytes[..prefix_end]);
    if prefix.is_empty() { name.into_owned() } else { format!("{prefix}/{name}") }
}

fn parse_pax_records(data: &[u8], path: &mut Option<String>, size: &mut Option<u64>) {
    let mut pos = 0;
    while pos < data.len() {
        let Some(sp) = data[pos..].iter().position(|&b| b == b' ') else {
            break;
        };
        let Ok(len_str) = std::str::from_utf8(&data[pos..pos + sp]) else {
            break;
        };
        let Ok(record_len) = len_str.parse::<usize>() else {
            break;
        };
        if record_len == 0 || pos + record_len > data.len() {
            break;
        }
        let body = &data[pos + sp + 1..pos + record_len];
        let body = body.strip_suffix(b"\n").unwrap_or(body);
        if let Ok(entry) = std::str::from_utf8(body)
            && let Some((key, val)) = entry.split_once('=')
        {
            match key {
                "path" => *path = Some(val.to_owned()),
                "size" => *size = val.parse().ok(),
                _ => {}
            }
        }
        pos += record_len;
    }
}

fn read_exact_vec<R: Read>(reader: &mut R, len: usize) -> io::Result<Vec<u8>> {
    let mut out = vec![0u8; len];
    reader.read_exact(&mut out)?;
    Ok(out)
}

fn skip_exact<R: Read>(reader: &mut R, mut count: u64) -> io::Result<()> {
    let mut sink = [0u8; 4096];
    while count > 0 {
        let chunk = (count as usize).min(sink.len());
        reader.read_exact(&mut sink[..chunk])?;
        count -= chunk as u64;
    }
    Ok(())
}

struct BcryptAlg(BCRYPT_ALG_HANDLE);
impl Drop for BcryptAlg {
    fn drop(&mut self) {
        // SAFETY: opened by BCryptOpenAlgorithmProvider.
        let _ = unsafe { BCryptCloseAlgorithmProvider(self.0, 0) };
    }
}

struct BcryptHash(BCRYPT_HASH_HANDLE);
impl Drop for BcryptHash {
    fn drop(&mut self) {
        // SAFETY: opened by BCryptCreateHash.
        let _ = unsafe { BCryptDestroyHash(self.0) };
    }
}

/// Lowercase 64-character SHA-256 hex digest of `path` using Windows BCrypt.
pub fn sha256_of(path: &Path) -> io::Result<String> {
    let mut file = File::open(path)?;
    let mut alg = BCRYPT_ALG_HANDLE::default();
    // SAFETY: `alg` is filled by Windows and wrapped in a drop guard immediately.
    unsafe {
        BCryptOpenAlgorithmProvider(&mut alg, BCRYPT_SHA256_ALGORITHM, None, BCRYPT_OPEN_ALGORITHM_PROVIDER_FLAGS(0))
    }
    .ok()?;
    let alg = BcryptAlg(alg);

    let mut handle = BCRYPT_HASH_HANDLE::default();
    // SAFETY: `alg.0` outlives `hash`.
    unsafe { BCryptCreateHash(alg.0, &mut handle, None, None, 0) }.ok()?;
    let hash = BcryptHash(handle);

    let mut buf = vec![0u8; 64 * 1024];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        // SAFETY: `&buf[..n]` is valid for reading.
        unsafe { BCryptHashData(hash.0, &buf[..n], 0) }.ok()?;
    }
    let mut digest = [0u8; 32];
    // SAFETY: SHA-256 digest is always 32 bytes.
    unsafe { BCryptFinishHash(hash.0, &mut digest, 0) }.ok()?;
    let mut hex = String::with_capacity(64);
    for byte in digest {
        let _ = write!(hex, "{byte:02x}");
    }
    Ok(hex)
}

#[cfg(test)]
mod tests {
    use std::sync::Barrier;

    use flate2::Compression;
    use flate2::write::{DeflateEncoder, GzEncoder};

    use super::*;
    use crate::testing::{Scratch, pieces};

    struct ZipSpec<'a> {
        name: &'a str,
        data: &'a [u8],
        deflate: bool,
        unix_mode: Option<u32>,
    }

    fn build_zip(entries: &[ZipSpec<'_>]) -> Vec<u8> {
        let mut out = Vec::new();
        let mut central = Vec::new();
        for entry in entries {
            let offset = out.len() as u32;
            let mut crc = Crc32::new();
            crc.update(entry.data);
            let crc_val = crc.finalize();
            let (method, payload) = if entry.deflate {
                let mut enc = DeflateEncoder::new(Vec::new(), Compression::fast());
                enc.write_all(entry.data).unwrap();
                (8u16, enc.finish().unwrap())
            } else {
                (0u16, entry.data.to_vec())
            };
            let name_bytes = entry.name.as_bytes();
            let comp_len = payload.len() as u32;
            let uncomp_len = entry.data.len() as u32;

            // Local file header
            out.extend_from_slice(&[0x50, 0x4b, 0x03, 0x04]);
            out.extend_from_slice(&20u16.to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(&method.to_le_bytes());
            out.extend_from_slice(&0u32.to_le_bytes());
            out.extend_from_slice(&crc_val.to_le_bytes());
            out.extend_from_slice(&comp_len.to_le_bytes());
            out.extend_from_slice(&uncomp_len.to_le_bytes());
            out.extend_from_slice(&(name_bytes.len() as u16).to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(name_bytes);
            out.extend_from_slice(&payload);

            // Central directory header
            let (ver_made_by, ext_attr) = match entry.unix_mode {
                Some(mode) => ((3u16 << 8) | 20, mode << 16),
                None => (20u16, 0u32),
            };
            central.extend_from_slice(&[0x50, 0x4b, 0x01, 0x02]);
            central.extend_from_slice(&ver_made_by.to_le_bytes());
            central.extend_from_slice(&20u16.to_le_bytes());
            central.extend_from_slice(&0u16.to_le_bytes());
            central.extend_from_slice(&method.to_le_bytes());
            central.extend_from_slice(&0u32.to_le_bytes());
            central.extend_from_slice(&crc_val.to_le_bytes());
            central.extend_from_slice(&comp_len.to_le_bytes());
            central.extend_from_slice(&uncomp_len.to_le_bytes());
            central.extend_from_slice(&(name_bytes.len() as u16).to_le_bytes());
            central.extend_from_slice(&0u16.to_le_bytes());
            central.extend_from_slice(&0u16.to_le_bytes());
            central.extend_from_slice(&0u16.to_le_bytes());
            central.extend_from_slice(&0u16.to_le_bytes());
            central.extend_from_slice(&ext_attr.to_le_bytes());
            central.extend_from_slice(&offset.to_le_bytes());
            central.extend_from_slice(name_bytes);
        }
        let cd_offset = out.len() as u32;
        let cd_size = central.len() as u32;
        out.extend_from_slice(&central);
        // EOCD
        out.extend_from_slice(&[0x50, 0x4b, 0x05, 0x06]);
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&(entries.len() as u16).to_le_bytes());
        out.extend_from_slice(&(entries.len() as u16).to_le_bytes());
        out.extend_from_slice(&cd_size.to_le_bytes());
        out.extend_from_slice(&cd_offset.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out
    }

    fn build_tar_gz(entries: &[(&str, u8, &[u8])]) -> Vec<u8> {
        let mut enc = GzEncoder::new(Vec::new(), Compression::fast());
        for &(name, typeflag, data) in entries {
            let mut hdr = [0u8; 512];
            let nb = name.as_bytes();
            hdr[..nb.len()].copy_from_slice(nb);
            hdr[100..107].copy_from_slice(b"0000644");
            let size_oct = format!("{:011o}", data.len());
            hdr[124..135].copy_from_slice(size_oct.as_bytes());
            hdr[136..147].copy_from_slice(b"00000000000");
            hdr[148..156].fill(b' ');
            hdr[156] = typeflag;
            hdr[257..263].copy_from_slice(b"ustar\0");
            hdr[263..265].copy_from_slice(b"00");
            let sum: u64 = hdr.iter().map(|&b| u64::from(b)).sum();
            let csum = format!("{sum:06o}\0 ");
            hdr[148..156].copy_from_slice(csum.as_bytes());
            enc.write_all(&hdr).unwrap();
            enc.write_all(data).unwrap();
            let pad = (512 - (data.len() % 512)) % 512;
            if pad > 0 {
                enc.write_all(&vec![0u8; pad]).unwrap();
            }
        }
        enc.write_all(&[0u8; 1024]).unwrap();
        enc.finish().unwrap()
    }

    fn sha256_bytes(bytes: &[u8]) -> String {
        let dir = Scratch::new();
        let p = dir.join("h.bin");
        fs::write(&p, bytes).unwrap();
        sha256_of(&p).unwrap()
    }

    type StartHook = Arc<dyn Fn(&str) + Send + Sync>;

    struct FakeDownloader {
        files: HashMap<String, Vec<u8>>,
        fetched: Mutex<Vec<String>>,
        on_start: Option<StartHook>,
    }

    impl FakeDownloader {
        fn new(files: Vec<(&str, Vec<u8>)>) -> Arc<Self> {
            Arc::new(Self {
                files: files.into_iter().map(|(k, v)| (k.to_owned(), v)).collect(),
                fetched: Mutex::new(Vec::new()),
                on_start: None,
            })
        }

        fn archive(&self, name: &str) -> Archive {
            let data = &self.files[name];
            Archive {
                url: format!("https://example.org/v1/{name}"),
                size: data.len() as u64,
                sha256: sha256_bytes(data),
            }
        }
    }

    impl ArchiveDownloader for FakeDownloader {
        fn download(&self, wanted: &Wanted, on_progress: &dyn Fn(u64), stop: &dyn Fn() -> bool) -> Result<(), Failure> {
            let name = wanted.url.rsplit('/').next().unwrap();
            if let Some(hook) = &self.on_start {
                hook(name);
            }
            if stop() {
                return Err(Failure::Stopped);
            }
            let data = &self.files[name];
            if let Some(parent) = wanted.target.parent() {
                fs::create_dir_all(parent)?;
            }
            fs::write(wanted.target, data)?;
            on_progress(data.len() as u64);
            self.fetched.lock().unwrap().push(name.to_owned());
            Ok(())
        }
    }

    #[test]
    fn archives_job_downloads_verifies_unpacks_zip_and_tar_gz_and_cleans_staging() {
        let dir = Scratch::new();
        let server_zip = build_zip(&[
            ZipSpec { name: "llama-server.exe", data: &vec![b'M'; 4096], deflate: true, unix_mode: None },
            ZipSpec { name: "licences/größe.txt", data: "ß".as_bytes(), deflate: false, unix_mode: None },
        ]);
        let extra_tgz = build_tar_gz(&[("extra/info.txt", b'0', b"hello tar")]);
        let dl = FakeDownloader::new(vec![("server.zip", server_zip), ("extra.tar.gz", extra_tgz)]);
        let archives = vec![dl.archive("server.zip"), dl.archive("extra.tar.gz")];
        let target = dir.join("llama").join("build");
        let job = ArchivesJob::new("translation", archives, target.clone(), "llama-server.exe", dl.clone());
        let seen = Mutex::new(Vec::new());
        job.run(&|d, t| seen.lock().unwrap().push((d, t)), &|| false).unwrap();

        assert_eq!(fs::read(target.join("llama-server.exe")).unwrap().len(), 4096);
        assert_eq!(fs::read_to_string(target.join("licences").join("größe.txt")).unwrap(), "ß");
        assert_eq!(fs::read_to_string(target.join("extra").join("info.txt")).unwrap(), "hello tar");
        assert!(!dir.join("llama").join("downloads").exists());
        assert!(job.is_done() && job.room_needed() == 0);
        // Running again skips network fetch completely.
        dl.fetched.lock().unwrap().clear();
        job.run(&|_, _| (), &|| false).unwrap();
        assert!(dl.fetched.lock().unwrap().is_empty());
    }

    #[test]
    fn a_large_file_from_an_archive_lies_together_on_the_drive() {
        let (dir, data) = (Scratch::new(), vec![7; 24 << 20]);
        let zip = build_zip(&[ZipSpec { name: "large.dll", data: &data, deflate: true, unix_mode: None }]);
        for (name, archive) in [("a.zip", zip), ("a.tar.gz", build_tar_gz(&[("large.dll", b'0', &data)]))] {
            let (packed, folder) = (dir.join(name), dir.join(format!("{name} unpacked")));
            fs::write(&packed, archive).unwrap();
            fs::create_dir_all(&folder).unwrap();
            unpack(&packed, &folder, &[]).unwrap();
            let large = folder.join("large.dll");
            assert!(fs::read(&large).unwrap() == data);
            assert!(pieces(&large) <= 2, "{name}: {} pieces", pieces(&large));
        }
    }

    #[test]
    fn zip_slip_and_symlinks_are_rejected_in_zip_and_tar_gz() {
        let dir = Scratch::new();
        let zip_escape = build_zip(&[ZipSpec { name: "../../evil.txt", data: b"x", deflate: false, unix_mode: None }]);
        let zip_symlink =
            build_zip(&[ZipSpec { name: "link", data: b"/etc/passwd", deflate: false, unix_mode: Some(0o120_777) }]);
        let tar_escape = build_tar_gz(&[("../evil.txt", b'0', b"x")]);
        let tar_symlink = build_tar_gz(&[("link", b'2', b"")]);

        for (label, bytes, ext) in [
            ("zip_escape", zip_escape, "zip"),
            ("zip_symlink", zip_symlink, "zip"),
            ("tar_escape", tar_escape, "tar.gz"),
            ("tar_symlink", tar_symlink, "tar.gz"),
        ] {
            let arch = dir.join(format!("{label}.{ext}"));
            let dest = dir.join(format!("out_{label}"));
            fs::write(&arch, bytes).unwrap();
            assert!(matches!(unpack(&arch, &dest, &[]), Err(Failure::Unfit(_))), "{label} should be rejected");
        }
    }

    #[test]
    fn large_zip_unpacks_in_parallel_and_disk_full_rolls_back_unpacked_staging() {
        let dir = Scratch::new();
        let big1 = vec![b'A'; 1_600_000];
        let big2 = vec![b'B'; 1_600_000];
        let big3 = vec![b'C'; 1_600_000];
        let big_zip = build_zip(&[
            ZipSpec { name: "pkg/part1.dll", data: &big1, deflate: true, unix_mode: None },
            ZipSpec { name: "pkg/part2.dll", data: &big2, deflate: true, unix_mode: None },
            ZipSpec { name: "pkg/part3.dll", data: &big3, deflate: true, unix_mode: None },
            ZipSpec { name: "skip/me.bin", data: b"ignored", deflate: true, unix_mode: None },
        ]);
        let arch_path = dir.join("big.zip");
        fs::write(&arch_path, &big_zip).unwrap();
        let dest = dir.join("parallel_out");
        unpack(&arch_path, &dest, &["skip/"]).unwrap();
        assert_eq!(fs::read(dest.join("pkg").join("part1.dll")).unwrap(), big1);
        assert_eq!(fs::read(dest.join("pkg").join("part2.dll")).unwrap(), big2);
        assert_eq!(fs::read(dest.join("pkg").join("part3.dll")).unwrap(), big3);
        assert!(!dest.join("skip").exists());

        // Disk-full error during unpack rolls back downloads/unpacked while keeping fetched archives for retry.
        let dl = FakeDownloader::new(vec![("big.zip", big_zip)]);
        let target = dir.join("rollback").join("build");
        let failing = ArchivesJob::new("t", vec![dl.archive("big.zip")], target.clone(), "pkg/part1.dll", dl.clone())
            .with_unpacker(|_, folder| {
                fs::create_dir_all(folder)?;
                fs::write(folder.join("partial.bin"), b"half")?;
                Err(io::Error::from_raw_os_error(112).into())
            });
        assert!(failing.run(&|_, _| (), &|| false).is_err());
        assert!(!target.exists());
        assert!(!dir.join("rollback").join("downloads").join("unpacked").exists());
        assert!(dir.join("rollback").join("downloads").join("big.zip").is_file());

        // Retry succeeds without re-downloading big.zip.
        let retry = ArchivesJob::new("t", vec![dl.archive("big.zip")], target.clone(), "pkg/part1.dll", dl.clone());
        retry.run(&|_, _| (), &|| false).unwrap();
        assert_eq!(dl.fetched.lock().unwrap().len(), 1);
        assert!(target.join("pkg").join("part1.dll").is_file());
    }

    #[test]
    fn concurrent_jobs_for_same_target_deduplicate_fetch_and_retry_on_av_lock() {
        let dir = Scratch::new();
        let server_zip = build_zip(&[ZipSpec { name: "app.exe", data: b"MZ1234", deflate: true, unix_mode: None }]);
        let entered = Arc::new(Barrier::new(1));
        let mut dl_inner = FakeDownloader {
            files: HashMap::from([("app.zip".into(), server_zip)]),
            fetched: Mutex::new(Vec::new()),
            on_start: Some(Arc::new(move |_| {
                entered.wait();
                std::thread::sleep(Duration::from_millis(60));
            })),
        };
        let dl = Arc::new({
            let f = std::mem::take(&mut dl_inner.files);
            FakeDownloader { files: f, fetched: Mutex::new(Vec::new()), on_start: dl_inner.on_start.take() }
        });
        let target = dir.join("shared").join("build");
        let a = ArchivesJob::new("m1", vec![dl.archive("app.zip")], target.clone(), "app.exe", dl.clone());
        let b = ArchivesJob::new("m2", vec![dl.archive("app.zip")], target.clone(), "app.exe", dl.clone());

        std::thread::scope(|scope| {
            let h1 = scope.spawn(|| a.run(&|_, _| (), &|| false).unwrap());
            std::thread::sleep(Duration::from_millis(15));
            let h2 = scope.spawn(|| b.run(&|_, _| (), &|| false).unwrap());
            h1.join().unwrap();
            h2.join().unwrap();
        });
        assert_eq!(dl.fetched.lock().unwrap().len(), 1);

        // AV lock retry succeeds once transient PermissionDenied clears.
        let tries = AtomicU64::new(0);
        let ok = renamed_in_time(
            || {
                if tries.fetch_add(1, Ordering::Relaxed) < 3 {
                    Err(io::Error::new(io::ErrorKind::PermissionDenied, "AV scan"))
                } else {
                    Ok(())
                }
            },
            &|| false,
            10,
            Duration::ZERO,
        )
        .unwrap();
        assert!(ok);
        assert_eq!(tries.load(Ordering::Relaxed), 4);
    }
}
