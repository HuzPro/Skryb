//! Downloading a translation path: its llama.cpp runtime archives and pinned GGUF model as one job.

use std::collections::HashMap;
use std::fmt;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use skryb_download::{Failure, Wanted, Web, fetch, room_at, room_taken};
use skryb_update::sha256_of;

use crate::models::{Archive, TranslationModel, TranslationPath};
use crate::unpoisoned;
use crate::words::in_words;
use crate::zip_unpack;

pub const INSTALL_JOB_ID: &str = "translation";
const RUNTIMES: &str = "llama.cpp";
const SERVER: &str = "llama-server.exe";
const ATTEMPTS: usize = 20;
const RETRY: Duration = Duration::from_millis(50);
const LONGEST_RENAME: Duration = Duration::from_secs(60);
const RENAME_POLL: Duration = Duration::from_millis(100);
const STILL_IN_USE: &str =
    "A virus scanner or another program is still using Skryb's files. Try again in a few minutes.";

static TARGET_TURNS: OnceLock<Mutex<HashMap<PathBuf, Arc<Mutex<()>>>>> = OnceLock::new();

fn turn_for(target: &Path) -> Arc<Mutex<()>> {
    let map = TARGET_TURNS.get_or_init(Mutex::default);
    let mut guard = unpoisoned(map);
    Arc::clone(guard.entry(target.to_path_buf()).or_default())
}

/// Failure during a translation download or archive unpack.
#[derive(Debug)]
pub enum InstallError {
    Stopped,
    Disk(io::Error),
    Message(String),
}

impl fmt::Display for InstallError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Stopped => f.write_str("It was stopped before it was finished."),
            Self::Disk(error) => f.write_str(&in_words(error)),
            Self::Message(text) => f.write_str(text),
        }
    }
}

impl std::error::Error for InstallError {}

impl From<io::Error> for InstallError {
    fn from(error: io::Error) -> Self {
        Self::Disk(error)
    }
}

impl From<Failure> for InstallError {
    fn from(failure: Failure) -> Self {
        match failure {
            Failure::Stopped => Self::Stopped,
            Failure::Disk(error) => Self::Disk(error),
            Failure::Web(error) => Self::Message(error.to_string()),
            Failure::Unfit(text) => Self::Message(text),
        }
    }
}

/// One file to fetch onto disk.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FileDownloadPlan {
    pub url: String,
    pub target: PathBuf,
    pub expected_size: u64,
}

/// File transfer abstraction used by [`InstallJob`].
pub trait FileDownloader: Send + Sync {
    fn download(
        &self,
        plan: &FileDownloadPlan,
        on_progress: &dyn Fn(u64),
        stop: &dyn Fn() -> bool,
    ) -> Result<(), InstallError>;
}

/// Production file downloader backed by `skryb-download` (WinHTTP, multi-connection, resumable).
pub struct WebDownloader {
    web: Web,
}

impl WebDownloader {
    pub fn new(user_agent: &str) -> Result<Self, InstallError> {
        Ok(Self { web: Web::new(user_agent).map_err(Failure::from)? })
    }
}

impl FileDownloader for WebDownloader {
    fn download(
        &self,
        plan: &FileDownloadPlan,
        on_progress: &dyn Fn(u64),
        stop: &dyn Fn() -> bool,
    ) -> Result<(), InstallError> {
        let wanted = Wanted { url: &plan.url, target: &plan.target, size: plan.expected_size };
        fetch(&self.web, &wanted, on_progress, stop).map_err(InstallError::from)
    }
}

/// Path to `llama-server.exe` for `path` inside `models_dir`.
pub fn runtime_exe(models_dir: &Path, path: &TranslationPath) -> PathBuf {
    models_dir.join(RUNTIMES).join(path.runtime_name()).join(SERVER)
}

/// Path to the pinned GGUF file in Hugging Face cache layout.
pub fn model_file(models_dir: &Path, model: &TranslationModel) -> PathBuf {
    repo_dir(models_dir, model).join("snapshots").join(model.revision.as_ref()).join(model.file_name.as_ref())
}

fn repo_dir(models_dir: &Path, model: &TranslationModel) -> PathBuf {
    models_dir.join(format!("models--{}", model.repo_id.replace('/', "--")))
}

fn refs_main(models_dir: &Path, model: &TranslationModel) -> PathBuf {
    repo_dir(models_dir, model).join("refs").join("main")
}

/// Return true when `path` is a regular file with exact byte length `size`.
pub fn has_size(path: &Path, size: u64) -> bool {
    fs::metadata(path).is_ok_and(|meta| meta.is_file() && meta.len() == size)
}

/// Return true when the pinned GGUF file is complete and `refs/main` matches its commit.
pub fn model_installed(models_dir: &Path, model: &TranslationModel) -> bool {
    has_size(&model_file(models_dir, model), model.size)
        && read_trimmed(&refs_main(models_dir, model)) == model.revision.as_ref()
}

/// Return true when both the runtime executable and pinned GGUF model are on disk.
pub fn installed(models_dir: &Path, path: &TranslationPath) -> bool {
    missing_bytes(models_dir, path) == 0
}

/// Total download bytes still missing for `path`.
pub fn missing_bytes(models_dir: &Path, path: &TranslationPath) -> u64 {
    let runtime: u64 =
        if runtime_exe(models_dir, path).is_file() { 0 } else { path.runtime.iter().map(|archive| archive.size).sum() };
    runtime + if model_installed(models_dir, &path.model) { 0 } else { path.model.size }
}

/// Remove older `llama-*` build directories once this version's own build is in place.
pub fn delete_other_builds(models_dir: &Path, path: &TranslationPath) {
    let current = runtime_exe(models_dir, path);
    let Some(current_dir) = current.parent() else { return };
    if !current.is_file() {
        return;
    }
    let Ok(entries) = fs::read_dir(models_dir.join(RUNTIMES)) else { return };
    for entry in entries.flatten() {
        let entry_path = entry.path();
        if entry.file_name().to_string_lossy().starts_with("llama-") && entry_path != current_dir {
            let _ = fs::remove_dir_all(entry_path);
        }
    }
}

/// Combined download job bringing a translation path's runtime archives and GGUF model under one progress bar.
pub struct InstallJob {
    pub job_id: &'static str,
    models_dir: PathBuf,
    path: TranslationPath,
    downloader: Arc<dyn FileDownloader>,
    others_to_come: Arc<dyn Fn() -> u64 + Send + Sync>,
    needs_runtime: bool,
    needs_model: bool,
    fetched_model: AtomicBool,
    retry_delay: Duration,
}

impl InstallJob {
    /// Build a job for whichever parts of `path` are missing in `models_dir`.
    pub fn new(
        models_dir: PathBuf,
        path: TranslationPath,
        downloader: Arc<dyn FileDownloader>,
        others_to_come: Arc<dyn Fn() -> u64 + Send + Sync>,
    ) -> Self {
        let needs_runtime = !runtime_exe(&models_dir, &path).is_file();
        let needs_model = !model_installed(&models_dir, &path.model);
        Self {
            job_id: INSTALL_JOB_ID,
            models_dir,
            path,
            downloader,
            others_to_come,
            needs_runtime,
            needs_model,
            fetched_model: AtomicBool::new(false),
            retry_delay: RETRY,
        }
    }

    /// Bytes scheduled for this job at creation time.
    pub fn total_bytes(&self) -> u64 {
        let runtime = if self.needs_runtime { self.path.runtime.iter().map(|archive| archive.size).sum() } else { 0 };
        let model = if self.needs_model { self.path.model.size } else { 0 };
        runtime + model
    }

    /// Execute the runtime unpack and model download in order.
    pub fn run(&self, on_progress: &dyn Fn(u64, u64), stop: &(dyn Fn() -> bool + Sync)) -> Result<(), InstallError> {
        let total = self.total_bytes();
        let mut before = 0u64;

        if self.needs_runtime {
            let runtime_total: u64 = self.path.runtime.iter().map(|a| a.size).sum();
            self.run_runtime(before, total, on_progress, stop)?;
            delete_other_builds(&self.models_dir, &self.path);
            before += runtime_total;
            on_progress(before, total);
        }

        if self.needs_model {
            self.run_model(before, total, on_progress, stop)?;
            before += self.path.model.size;
            on_progress(before, total);
        }

        Ok(())
    }

    /// Roll back partial files on cancellation, keeping anything that was already complete beforehand.
    pub fn discard(&self) -> io::Result<()> {
        let program = runtime_exe(&self.models_dir, &self.path);
        let runtime_dir = program.parent().unwrap_or(&self.models_dir);
        let downloads_dir = self.models_dir.join(RUNTIMES).join("downloads");

        if self.needs_runtime {
            let turn = turn_for(runtime_dir);
            if let Ok(_guard) = turn.try_lock() {
                delete_folder_patiently(&downloads_dir, self.retry_delay);
            }
        }

        if self.needs_model {
            self.discard_model();
        }

        if !model_installed(&self.models_dir, &self.path.model) {
            // Delete `llama-server.exe` first so a half-deleted runtime folder never passes for a whole one.
            delete_patiently(&program, self.retry_delay)?;
            delete_folder_patiently(runtime_dir, self.retry_delay);
            remove_if_empty(&self.models_dir.join(RUNTIMES));
        }
        Ok(())
    }

    fn run_runtime(
        &self,
        before: u64,
        total: u64,
        on_progress: &dyn Fn(u64, u64),
        stop: &(dyn Fn() -> bool + Sync),
    ) -> Result<(), InstallError> {
        let exe = runtime_exe(&self.models_dir, &self.path);
        let target = exe.parent().expect("runtime dir").to_path_buf();
        let downloads_dir = target.parent().expect("runtimes root").join("downloads");
        let unpacked = downloads_dir.join("unpacked");
        let turn = turn_for(&target);
        let _guard = loop {
            if stop() {
                return Err(InstallError::Stopped);
            }
            if let Ok(guard) = turn.try_lock() {
                break guard;
            }
            std::thread::sleep(Duration::from_millis(50));
        };
        if exe.is_file() {
            return Ok(());
        }
        let _ = fs::remove_dir_all(&unpacked);
        let result = self.fetch_and_unpack(&target, &downloads_dir, &unpacked, before, total, on_progress, stop);
        let _ = fs::remove_dir_all(&unpacked);
        result?;
        let _ = fs::remove_dir_all(&downloads_dir);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn fetch_and_unpack(
        &self,
        target: &Path,
        downloads_dir: &Path,
        unpacked: &Path,
        before: u64,
        total: u64,
        on_progress: &dyn Fn(u64, u64),
        stop: &(dyn Fn() -> bool + Sync),
    ) -> Result<(), InstallError> {
        let mut archive_before = 0u64;
        for archive in self.path.runtime.iter() {
            if stop() {
                return Err(InstallError::Stopped);
            }
            let staged =
                self.fetch_archive(archive, downloads_dir, before + archive_before, total, on_progress, stop)?;
            zip_unpack::unpack(&staged, unpacked, stop)?;
            archive_before += archive.size;
        }
        if stop() {
            return Err(InstallError::Stopped);
        }
        if !unpacked.join(SERVER).is_file() {
            return Err(InstallError::Message("The download was incomplete. Try again.".into()));
        }
        rename_in_time(
            || {
                let _ = fs::remove_dir_all(target);
                fs::rename(unpacked, target)
            },
            stop,
        )?;
        Ok(())
    }

    fn fetch_archive(
        &self,
        archive: &Archive,
        downloads_dir: &Path,
        before: u64,
        total: u64,
        on_progress: &dyn Fn(u64, u64),
        stop: &dyn Fn() -> bool,
    ) -> Result<PathBuf, InstallError> {
        let staged = downloads_dir.join(archive.file_name());
        if has_size(&staged, archive.size) {
            on_progress(before + archive.size, total);
        } else {
            let plan = FileDownloadPlan {
                url: archive.url.clone().into_owned(),
                target: staged.clone(),
                expected_size: archive.size,
            };
            self.downloader.download(&plan, &|done| on_progress(before + done, total), stop)?;
        }
        let digest = sha256_of(&staged)?;
        if digest != archive.sha256.as_ref() {
            let _ = fs::remove_file(&staged);
            return Err(InstallError::Message("The download was damaged. Try again.".into()));
        }
        Ok(staged)
    }

    fn run_model(
        &self,
        before: u64,
        total: u64,
        on_progress: &dyn Fn(u64, u64),
        stop: &dyn Fn() -> bool,
    ) -> Result<(), InstallError> {
        let model = &self.path.model;
        let target = model_file(&self.models_dir, model);
        let snapshot = target.parent().expect("snapshot dir");
        fs::create_dir_all(snapshot)?;
        self.check_model_room(&target, snapshot)?;
        if stop() {
            return Err(InstallError::Stopped);
        }
        if has_size(&target, model.size) {
            on_progress(before + model.size, total);
        } else {
            self.fetched_model.store(true, Ordering::Release);
            let plan = FileDownloadPlan { url: model.url(), target, expected_size: model.size };
            self.downloader.download(&plan, &|done| on_progress(before + done, total), stop)?;
        }
        let refs = refs_main(&self.models_dir, model);
        if let Some(parent) = refs.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(refs, model.revision.as_ref())?;
        Ok(())
    }

    fn check_model_room(&self, target: &Path, snapshot: &Path) -> Result<(), InstallError> {
        let model = &self.path.model;
        let missing = if has_size(target, model.size) { 0 } else { model.size.saturating_sub(room_taken(target)) };
        let others = (self.others_to_come)();
        let free = room_at(snapshot)?.saturating_sub(others);
        if free < missing {
            let beside = if others > 0 { " once the other downloads are in" } else { "" };
            return Err(InstallError::Message(format!(
                "You need {:.1} GB free for this, and there's {:.1} GB at {}{beside}. \
                 Free up some space, then try again.",
                (missing as f64 / 1e8).ceil() / 10.0,
                (free as f64 / 1e8).floor() / 10.0,
                self.models_dir.display(),
            )));
        }
        Ok(())
    }

    fn discard_model(&self) {
        let model = &self.path.model;
        let refs = refs_main(&self.models_dir, model);
        let finished = read_trimmed(&refs) == model.revision.as_ref();
        if finished && !self.fetched_model.load(Ordering::Acquire) {
            return;
        }
        if finished && let Err(error) = delete_patiently(&refs, self.retry_delay) {
            log::warn!("Another program holds {}, so the model wasn't deleted: {error}", refs.display());
            return;
        }
        let repo = repo_dir(&self.models_dir, model);
        let snapshots = repo.join("snapshots");
        let snapshot = snapshots.join(model.revision.as_ref());
        delete_folder_patiently(&snapshot, self.retry_delay);
        if snapshot.exists() {
            log::warn!("Another program holds a file in {}, so it wasn't all deleted", snapshot.display());
        }
        for folder in [snapshots, repo.join("refs"), repo] {
            remove_if_empty(&folder);
        }
    }
}

fn read_trimmed(path: &Path) -> String {
    fs::read_to_string(path).map_or_else(|_| String::new(), |text| text.trim().to_owned())
}

fn rename_in_time(mut step: impl FnMut() -> io::Result<()>, stop: &dyn Fn() -> bool) -> Result<(), InstallError> {
    let deadline = Instant::now() + LONGEST_RENAME;
    loop {
        match step() {
            Ok(()) => return Ok(()),
            Err(error) if !is_rename_retryable(&error) => return Err(error.into()),
            Err(_) if stop() => return Err(InstallError::Stopped),
            Err(_) if Instant::now() >= deadline => return Err(InstallError::Message(STILL_IN_USE.into())),
            Err(_) => std::thread::sleep(RENAME_POLL),
        }
    }
}

fn is_rename_retryable(error: &io::Error) -> bool {
    is_locked(error) || error.kind() == io::ErrorKind::AlreadyExists || matches!(error.raw_os_error(), Some(183))
}

fn is_locked(error: &io::Error) -> bool {
    error.kind() == io::ErrorKind::PermissionDenied || matches!(error.raw_os_error(), Some(5 | 32 | 33))
}

fn patiently<T>(delay: Duration, mut step: impl FnMut() -> io::Result<T>) -> io::Result<T> {
    for _ in 1..ATTEMPTS {
        match step() {
            Err(error) if is_locked(&error) => std::thread::sleep(delay),
            done => return done,
        }
    }
    step()
}

fn delete_patiently(path: &Path, delay: Duration) -> io::Result<()> {
    match patiently(delay, || fs::remove_file(path)) {
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(()),
        done => done,
    }
}

fn delete_folder_patiently(folder: &Path, delay: Duration) {
    if !folder.exists() {
        return;
    }
    let _ = patiently(delay, || remove_dir_all_checked(folder));
    remove_dir_all_best_effort(folder);
}

fn remove_dir_all_checked(folder: &Path) -> io::Result<()> {
    match fs::remove_dir_all(folder) {
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(()),
        done => done,
    }
}

fn remove_dir_all_best_effort(folder: &Path) {
    let Ok(entries) = fs::read_dir(folder) else { return };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            remove_dir_all_best_effort(&path);
        } else {
            let _ = fs::remove_file(&path);
        }
    }
    let _ = fs::remove_dir(folder);
}

fn remove_if_empty(folder: &Path) {
    if let Ok(mut entries) = fs::read_dir(folder)
        && entries.next().is_none()
    {
        let _ = fs::remove_dir(folder);
    }
}

#[cfg(test)]
mod tests {
    use std::borrow::Cow;
    use std::collections::BTreeSet;
    use std::fs::File;
    use std::os::windows::fs::OpenOptionsExt;

    use skryb_download::testing::Server;

    use super::*;
    use crate::models::CPU;
    use crate::testing::{Scratch, make_zip, sha256_hex};

    fn fixture() -> (Vec<u8>, Vec<u8>, TranslationPath) {
        let program = make_zip(&[
            ("llama-server.exe", b"MZ"),
            ("ggml-cpu.dll", &b"MZ".repeat(50)),
            ("llama.dll", &b"MZ".repeat(70)),
        ]);
        let model = b"GGUF".repeat(1000);
        let archive = Archive::new("https://example.com/llama-cpu.zip", program.len() as u64, sha256_hex(&program));
        let mut small = CPU.clone();
        small.runtime = Cow::Owned(vec![archive]);
        small.model.size = model.len() as u64;
        (program, model, small)
    }

    struct FakeDownloader {
        archive_url: String,
        program: Vec<u8>,
        model: Vec<u8>,
        cancelled_at: String,
        brought: Mutex<Vec<String>>,
    }

    impl FakeDownloader {
        fn new(path: &TranslationPath, program: Vec<u8>, model: Vec<u8>, cancelled_at: &str) -> Arc<Self> {
            Arc::new(Self {
                archive_url: path.runtime[0].url.clone().into_owned(),
                program,
                model,
                cancelled_at: cancelled_at.to_owned(),
                brought: Mutex::default(),
            })
        }

        fn brought(&self) -> Vec<String> {
            unpoisoned(&self.brought).clone()
        }
    }

    impl FileDownloader for FakeDownloader {
        fn download(
            &self,
            plan: &FileDownloadPlan,
            on_progress: &dyn Fn(u64),
            _stop: &dyn Fn() -> bool,
        ) -> Result<(), InstallError> {
            let data = if plan.url == self.archive_url { &self.program } else { &self.model };
            if let Some(parent) = plan.target.parent() {
                fs::create_dir_all(parent)?;
            }
            let name = plan.target.file_name().unwrap().to_string_lossy().into_owned();
            if name == self.cancelled_at {
                let part = plan.target.with_file_name(format!("{name}.part"));
                fs::write(part, &data[..100])?;
                return Err(InstallError::Message("Cancelled".into()));
            }
            fs::write(&plan.target, data)?;
            unpoisoned(&self.brought).push(name);
            on_progress(data.len() as u64);
            Ok(())
        }
    }

    fn all_files(root: &Path) -> Vec<PathBuf> {
        let mut out = Vec::new();
        let mut stack = vec![root.to_path_buf()];
        while let Some(dir) = stack.pop() {
            let Ok(entries) = fs::read_dir(dir) else { continue };
            for entry in entries.flatten() {
                let path = entry.path();
                if path.is_dir() {
                    stack.push(path);
                } else if path.is_file() {
                    out.push(path);
                }
            }
        }
        out
    }

    fn run_job(job: &InstallJob) -> Result<Vec<(u64, u64)>, InstallError> {
        let progress = Mutex::new(Vec::new());
        job.run(&|done, total| unpoisoned(&progress).push((done, total)), &|| false)?;
        Ok(unpoisoned(&progress).clone())
    }

    fn cancelled_job(models_dir: &Path, small: &TranslationPath, program: &[u8], model: &[u8], at: &str) -> InstallJob {
        let downloader = FakeDownloader::new(small, program.to_vec(), model.to_vec(), at);
        let mut job = InstallJob::new(models_dir.to_path_buf(), small.clone(), downloader, Arc::new(|| 0));
        job.retry_delay = Duration::from_millis(10);
        let error = run_job(&job).unwrap_err();
        assert!(error.to_string().contains("Cancelled"));
        assert!(!all_files(models_dir).is_empty());
        job
    }

    #[test]
    fn the_program_and_the_model_arrive_as_one_download() {
        let dir = Scratch::new();
        let (program, model, small) = fixture();
        let total = (program.len() + model.len()) as u64;
        let downloader = FakeDownloader::new(&small, program, model, "");
        let job = InstallJob::new(dir.to_path_buf(), small.clone(), downloader, Arc::new(|| 0));
        let progress = run_job(&job).unwrap();
        assert_eq!(progress.last().copied(), Some((total, total)));
        assert!(installed(&dir, &small));
        assert!(all_files(&dir).into_iter().all(|p| p.extension().and_then(|e| e.to_str()) != Some("zip")));
    }

    #[test]
    fn the_program_of_an_earlier_skryb_goes_as_soon_as_this_ones_is_here() {
        let dir = Scratch::new();
        let (program, model, small) = fixture();
        let older = dir.join("llama.cpp").join("llama-b12144-rocm");
        fs::create_dir_all(&older).unwrap();
        fs::write(older.join("llama-server.exe"), b"MZ").unwrap();

        let downloader = FakeDownloader::new(&small, program, model, "");
        let job = InstallJob::new(dir.to_path_buf(), small.clone(), downloader, Arc::new(|| 0));
        run_job(&job).unwrap();

        let builds: Vec<String> = fs::read_dir(dir.join("llama.cpp"))
            .unwrap()
            .flatten()
            .map(|entry| entry.file_name().to_string_lossy().into_owned())
            .collect();
        assert_eq!(builds, [small.runtime_name()]);
    }

    #[test]
    fn cancelling_it_leaves_neither_half_a_model_nor_the_program_that_needs_one() {
        let (program, model, small) = fixture();
        for cancelled_at in [small.runtime[0].file_name().to_owned(), small.model.file_name.clone().into_owned()] {
            let dir = Scratch::new();
            let job = cancelled_job(&dir, &small, &program, &model, &cancelled_at);
            job.discard().unwrap();
            assert!(all_files(&dir).is_empty(), "leftover files for {cancelled_at}");
        }
    }

    #[test]
    fn a_virus_scanner_that_still_looks_at_a_file_when_somebody_cancels_leaves_nothing_behind() {
        let (program, model, small) = fixture();
        let part_name = format!("{}.part", small.model.file_name);
        for looked_at in ["llama-server.exe", "ggml-cpu.dll", part_name.as_str()] {
            let dir = Scratch::new();
            let job = cancelled_job(&dir, &small, &program, &model, small.model.file_name.as_ref());
            let locked_path = all_files(&dir)
                .into_iter()
                .find(|p| p.file_name().and_then(|n| n.to_str()) == Some(looked_at))
                .expect("target file exists");
            let held = File::options().read(true).share_mode(1).open(&locked_path).unwrap();
            let releaser = std::thread::spawn(move || {
                std::thread::sleep(Duration::from_millis(60));
                drop(held);
            });
            job.discard().unwrap();
            releaser.join().unwrap();
            assert!(all_files(&dir).is_empty(), "file {looked_at} was not cleaned up");
        }
    }

    #[test]
    fn a_program_of_which_a_file_stays_in_use_when_somebody_cancels_is_here_whole_or_not_at_all() {
        let (program, model, small) = fixture();
        let whole: BTreeSet<String> =
            ["llama-server.exe", "ggml-cpu.dll", "llama.dll"].into_iter().map(str::to_owned).collect();
        for in_use in ["llama-server.exe", "ggml-cpu.dll"] {
            let dir = Scratch::new();
            let job = cancelled_job(&dir, &small, &program, &model, small.model.file_name.as_ref());
            let locked_path = runtime_exe(&dir, &small).parent().unwrap().join(in_use);
            let held = File::options().read(true).share_mode(1).open(&locked_path).unwrap();
            let _ = job.discard();
            drop(held);
            let left: BTreeSet<String> =
                all_files(&dir).into_iter().map(|p| p.file_name().unwrap().to_string_lossy().into_owned()).collect();
            let expected =
                if runtime_exe(&dir, &small).is_file() { whole.clone() } else { BTreeSet::from([in_use.to_owned()]) };
            assert_eq!(left, expected, "in_use={in_use}");
        }
    }

    #[test]
    fn cancelling_a_download_that_found_everything_here_keeps_it() {
        let dir = Scratch::new();
        let (program, model, small) = fixture();
        let first = InstallJob::new(
            dir.to_path_buf(),
            small.clone(),
            FakeDownloader::new(&small, program.clone(), model.clone(), ""),
            Arc::new(|| 0),
        );
        run_job(&first).unwrap();

        let downloader = FakeDownloader::new(&small, program, model, "");
        let again = InstallJob::new(
            dir.to_path_buf(),
            small.clone(),
            Arc::clone(&downloader) as Arc<dyn FileDownloader>,
            Arc::new(|| 0),
        );
        run_job(&again).unwrap();
        again.discard().unwrap();
        assert!(installed(&dir, &small));
        assert!(downloader.brought().is_empty());
    }

    #[test]
    fn web_downloader_verifies_sha256_and_unpacks_over_http() {
        let dir = Scratch::new();
        let server = Server::start();
        let zip_bytes = make_zip(&[("llama-server.exe", b"MZ"), ("llama.dll", b"DLL")]);
        server.put("/llama.zip", &zip_bytes);

        let mut path = CPU.clone();
        path.runtime = Cow::Owned(vec![Archive::new(
            format!("{}/llama.zip", server.address()),
            zip_bytes.len() as u64,
            sha256_hex(&zip_bytes),
        )]);
        // Pre-install model so this tests the runtime archive download through WebDownloader end to end.
        let model_path = model_file(&dir, &path.model);
        path.model.size = 4;
        fs::create_dir_all(model_path.parent().unwrap()).unwrap();
        fs::write(&model_path, b"GGUF").unwrap();
        fs::create_dir_all(refs_main(&dir, &path.model).parent().unwrap()).unwrap();
        fs::write(refs_main(&dir, &path.model), path.model.revision.as_ref()).unwrap();

        let web = Arc::new(WebDownloader::new("skryb-test").unwrap());
        let job = InstallJob::new(dir.to_path_buf(), path.clone(), web, Arc::new(|| 0));
        run_job(&job).unwrap();
        assert!(installed(&dir, &path));
        assert!(runtime_exe(&dir, &path).is_file());
    }

    #[test]
    fn damaged_archive_sha256_mismatch_is_refused_and_deleted() {
        let dir = Scratch::new();
        let (program, model, mut small) = fixture();
        let mut bad_archive = small.runtime[0].clone();
        bad_archive.sha256 = Cow::Borrowed("0000000000000000000000000000000000000000000000000000000000000000");
        small.runtime = Cow::Owned(vec![bad_archive]);
        let downloader = FakeDownloader::new(&small, program, model, "");
        let job = InstallJob::new(dir.to_path_buf(), small.clone(), downloader, Arc::new(|| 0));
        let error = run_job(&job).unwrap_err();
        assert_eq!(error.to_string(), "The download was damaged. Try again.");
        assert!(!installed(&dir, &small));
        assert!(all_files(&dir).is_empty());
    }
}
