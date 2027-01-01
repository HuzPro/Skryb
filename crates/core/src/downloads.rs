//! Bringing models to this PC and deleting them, with what the window shows of it.
//!
//! A model's files lie the way Hugging Face's own tools keep them, and `refs/main` is written last. So whatever stops a
//! download, half a model never passes for a whole one.

use std::collections::{HashMap, HashSet, VecDeque};
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use serde_json::{Value, json};
use skryb_download::{
    Failure, HUGGING_FACE, Repo, RepoFile, Wanted, Web, fetch, resolve_until, room_at, room_taken, room_taken_in,
};

use crate::files::delete_patiently;
use crate::models::{MEETING_MODELS, MODELS, Model, folder_of};
use crate::names::named;
use crate::words::in_words;
use crate::{random, unpoisoned};

/// Another place with Hugging Face's models, as its own tools read it.
const HUB_ENV: &str = "HF_ENDPOINT";
pub(crate) const DELETED: &str = ".deleting-";
pub const MAX_CONCURRENT_DOWNLOADS: usize = 5;
const SMALL_FILE_BYTES: u64 = 512 * 1024;
const MAX_CONCURRENT_SMALL_FILES: usize = 4;
const PROGRESS_THROTTLE: Duration = Duration::from_millis(100);
/// How often a download that waits for another one's file looks whether it was stopped.
const LOOK_AGAIN: Duration = Duration::from_millis(100);
/// The connections bring their pieces nearly together, so the speed is taken over several rounds of them.
const SPEED_OVER: Duration = Duration::from_secs(30);
const LEAST_FOR_A_SPEED: Duration = Duration::from_secs(3);
const BETWEEN_SAMPLES: Duration = Duration::from_millis(500);
/// More than this at once is what an earlier try left on the disk, and says nothing about the line.
const MOST_AT_ONCE: u64 = 8 << 20;
const SILENT_AFTER: Duration = Duration::from_secs(14);

const GO_ON: u8 = 0;
const PAUSE: u8 = 1;
const CANCEL: u8 = 2;

named! {
    pub enum State { Queued = "queued", Downloading = "downloading", Paused = "paused", Failed = "failed" }
}

/// What has to be made of a model's files before an engine can load them.
pub trait Prepare: Send + Sync {
    /// How much more room that takes on the disk.
    fn room(&self, model: &Model, snapshot: &Path) -> u64;
    /// `stop` is asked now and then.
    fn prepare(&self, model: &Model, snapshot: &Path, stop: &dyn Fn() -> bool) -> io::Result<()>;

    /// Extra runtime bytes that must be downloaded alongside `model` (e.g. OpenVINO when nothing else runs it).
    fn extra_bytes(&self, _model: &Model) -> u64 {
        0
    }

    /// Extra disk room required to download and unpack the accompanying runtime.
    fn extra_room(&self, _model: &Model) -> u64 {
        0
    }

    /// Downloads and unpacks the accompanying runtime after the model files finish.
    fn bring_extra(
        &self,
        _model: &Model,
        _on_progress: &(dyn Fn(u64, u64) + Sync),
        _stop: &(dyn Fn() -> bool + Sync),
    ) -> Result<(), Failure> {
        Ok(())
    }

    /// Deletes what a cancelled download has brought of the accompanying runtime.
    fn discard_extra(&self, _model: &Model) {}
}

/// How much the downloads of others still bring, but for the one that is named.
pub type ToCome = Arc<dyn Fn(&str) -> u64 + Send + Sync>;
pub type Tell = Box<dyn Fn(&Value) + Send + Sync>;

/// Where models come from.
pub fn hub() -> String {
    let named = std::env::var(HUB_ENV).ok().filter(|hub| !hub.is_empty());
    named.as_deref().unwrap_or(HUGGING_FACE).trim_end_matches('/').to_owned()
}

struct Slots {
    limit: usize,
    active: Mutex<usize>,
    ready: Condvar,
}

impl Slots {
    fn new(limit: usize) -> Self {
        Self { limit: limit.max(1), active: Mutex::new(0), ready: Condvar::new() }
    }

    /// Wait for a download slot unless `wish` becomes pause or cancel first.
    fn acquire<'a>(&'a self, wish: &AtomicU8) -> Option<SlotGuard<'a>> {
        let mut active = unpoisoned(&self.active);
        while *active >= self.limit {
            if wish.load(Ordering::Acquire) != GO_ON {
                return None;
            }
            active = self.ready.wait(active).unwrap_or_else(|e| e.into_inner());
        }
        if wish.load(Ordering::Acquire) != GO_ON {
            return None;
        }
        *active += 1;
        Some(SlotGuard { slots: self })
    }

    fn wake_all(&self) {
        let _guard = unpoisoned(&self.active);
        self.ready.notify_all();
    }
}

struct SlotGuard<'a> {
    slots: &'a Slots,
}

impl Drop for SlotGuard<'_> {
    fn drop(&mut self) {
        let mut active = unpoisoned(&self.slots.active);
        *active = active.saturating_sub(1);
        self.slots.ready.notify_one();
    }
}

/// The files that are on their way. Two models in one repository share some, and only one of them may bring such a file.
#[derive(Default)]
struct Claims {
    taken: Mutex<HashSet<PathBuf>>,
    freed: Condvar,
}

impl Claims {
    /// Wait until nobody else brings `target`, or until `stop`.
    fn claim<'a>(&'a self, target: &'a Path, stop: &dyn Fn() -> bool) -> Option<Claim<'a>> {
        let mut taken = unpoisoned(&self.taken);
        while taken.contains(target) {
            if stop() {
                return None;
            }
            (taken, _) = self.freed.wait_timeout(taken, LOOK_AGAIN).unwrap_or_else(|e| e.into_inner());
        }
        taken.insert(target.to_path_buf());
        Some(Claim { claims: self, target })
    }
}

struct Claim<'a> {
    claims: &'a Claims,
    target: &'a Path,
}

impl Drop for Claim<'_> {
    fn drop(&mut self) {
        unpoisoned(&self.claims.taken).remove(self.target);
        self.claims.freed.notify_all();
    }
}

pub struct Downloads {
    models_dir: PathBuf,
    hub: String,
    prepare: Box<dyn Prepare>,
    /// Hears of every change, in order.
    tell: Tell,
    slots: Slots,
    claims: Claims,
    progress_throttle: Duration,
    external_to_come: Option<ToCome>,
    jobs: Mutex<HashMap<&'static str, Job>>,
}

struct Job {
    state: State,
    wish: Arc<AtomicU8>,
    /// Target files this download (or a prior interrupted try) started writing.
    fetched: Vec<PathBuf>,
    /// Another model sharing the same repository folder is already completely installed.
    beside_another: bool,
    done: u64,
    total: u64,
    speed: Speed,
    minutes_left: Option<u64>,
    changed_at: Instant,
    is_silent: bool,
    last_published: Option<(State, Instant)>,
    error: String,
}

impl Job {
    /// One that goes on from what `before` has brought.
    fn after(before: Option<&Self>, beside_another: bool) -> Self {
        Self {
            state: State::Queued,
            wish: Arc::default(),
            fetched: before.map_or_else(Vec::new, |job| job.fetched.clone()),
            beside_another: beside_another || before.is_some_and(|job| job.beside_another),
            done: before.map_or(0, |job| job.done),
            total: before.map_or(0, |job| job.total),
            speed: Speed::default(),
            minutes_left: None,
            changed_at: Instant::now(),
            is_silent: false,
            last_published: None,
            error: String::new(),
        }
    }

    fn has_worker(&self) -> bool {
        matches!(self.state, State::Queued | State::Downloading)
    }

    fn shown(&self) -> Value {
        let minutes_left = self.minutes_left.filter(|_| self.state == State::Downloading && !self.is_silent);
        json!({
            "state": self.state,
            "bytes_done": self.done,
            "bytes_total": self.total,
            "minutes_left": minutes_left,
            "silent": self.is_silent,
            "error": self.error,
        })
    }
}

impl Downloads {
    pub fn new(models_dir: PathBuf, hub: String, prepare: Box<dyn Prepare>, tell: Tell) -> Self {
        Self::with_limits(models_dir, hub, prepare, tell, MAX_CONCURRENT_DOWNLOADS, PROGRESS_THROTTLE)
    }

    pub fn with_limits(
        models_dir: PathBuf,
        hub: String,
        prepare: Box<dyn Prepare>,
        tell: Tell,
        max_concurrent: usize,
        progress_throttle: Duration,
    ) -> Self {
        Self {
            models_dir,
            hub,
            prepare,
            tell,
            slots: Slots::new(max_concurrent),
            claims: Claims::default(),
            progress_throttle,
            external_to_come: None,
            jobs: Mutex::default(),
        }
    }

    /// Bring `model`, going on from what an earlier try left. One on its way stays as it is.
    pub fn start(self: &Arc<Self>, model: &'static Model) {
        let events = {
            let mut jobs = unpoisoned(&self.jobs);
            if !jobs.get(model.name).is_some_and(Job::has_worker) {
                let beside = self.has_other_sibling_locked(&jobs, model);
                self.set_going(&mut jobs, model, GO_ON, beside)
            } else {
                Vec::new()
            }
        };
        for event in events {
            (self.tell)(&event);
        }
    }

    pub fn resume(self: &Arc<Self>, model: &'static Model) {
        let events = {
            let mut jobs = unpoisoned(&self.jobs);
            if jobs.get(model.name).is_some_and(|job| job.state == State::Paused) {
                let beside = self.has_other_sibling_locked(&jobs, model);
                self.set_going(&mut jobs, model, GO_ON, beside)
            } else {
                Vec::new()
            }
        };
        for event in events {
            (self.tell)(&event);
        }
    }

    pub fn pause(&self, model: &Model) {
        if let Some(job) = unpoisoned(&self.jobs).get(model.name) {
            let _ = job.wish.compare_exchange(GO_ON, PAUSE, Ordering::AcqRel, Ordering::Acquire);
        }
        self.slots.wake_all();
    }

    /// Stop the download and delete what it brought.
    pub fn cancel(self: &Arc<Self>, model: &'static Model) {
        let events = {
            let mut jobs = unpoisoned(&self.jobs);
            let Some(job) = jobs.get(model.name) else { return };
            job.wish.store(CANCEL, Ordering::Release);
            if !job.has_worker() {
                let beside = self.has_other_sibling_locked(&jobs, model);
                self.set_going(&mut jobs, model, CANCEL, beside)
            } else {
                Vec::new()
            }
        };
        for event in events {
            (self.tell)(&event);
        }
        self.slots.wake_all();
    }

    /// Stop every download the way a pause does, and wait a moment for them. The next start goes on from there.
    pub fn pause_all(&self, longest: Duration) {
        for job in unpoisoned(&self.jobs).values() {
            let _ = job.wish.compare_exchange(GO_ON, PAUSE, Ordering::AcqRel, Ordering::Acquire);
        }
        self.slots.wake_all();
        let latest = Instant::now() + longest;
        while unpoisoned(&self.jobs).values().any(Job::has_worker) && Instant::now() < latest {
            std::thread::sleep(Duration::from_millis(20));
        }
    }

    /// The download of the model called `name` as the window shows it, or null.
    pub fn shown(&self, name: &str) -> Value {
        unpoisoned(&self.jobs).get(name).map_or(Value::Null, Job::shown)
    }

    pub fn is_on_its_way(&self, model: &Model) -> bool {
        unpoisoned(&self.jobs).get(model.name).is_some_and(Job::has_worker)
    }

    /// Whether any model download is currently queued or running.
    pub fn has_active(&self) -> bool {
        unpoisoned(&self.jobs).values().any(Job::has_worker)
    }

    /// Remaining bytes that other active downloads (including external jobs like Show English) have yet to write.
    pub fn others_to_come(&self, exclude: &str) -> u64 {
        let jobs = unpoisoned(&self.jobs);
        let models = jobs
            .iter()
            .filter(|(name, job)| **name != exclude && job.has_worker())
            .map(|(_, job)| job.total.saturating_sub(job.done))
            .fold(0u64, u64::saturating_add);
        let external = self.external_to_come.as_ref().map_or(0, |f| f(exclude));
        models.saturating_add(external)
    }

    pub fn with_external_to_come(mut self, external: ToCome) -> Self {
        self.external_to_come = Some(external);
        self
    }

    /// Delete a downloaded model. It stays whole when a program has a file of it open.
    /// When a sibling variant sharing the same repository folder is installed or downloading,
    /// only files exclusive to `model` are removed.
    pub fn delete(&self, model: &Model) -> io::Result<()> {
        let has_sibling = {
            let jobs = unpoisoned(&self.jobs);
            self.has_other_sibling_locked(&jobs, model)
        };
        let folder = folder_of(&self.models_dir, model.repo);
        if has_sibling {
            self.delete_exclusive_files(model, &folder)?;
        } else if fs::symlink_metadata(&folder).is_ok() {
            delete_whole_folder(&folder, &self.models_dir)?;
        }
        self.clear_deleted();
        unpoisoned(&self.jobs).remove(model.name);
        self.publish(model.name, "deleted");
        Ok(())
    }

    fn delete_exclusive_files(&self, model: &Model, folder: &Path) -> io::Result<()> {
        let snap = model.snapshot(&self.models_dir).or_else(|| {
            if model.revision.is_empty() {
                return None;
            }
            let candidate = folder.join("snapshots").join(model.revision);
            candidate.is_dir().then_some(candidate)
        });
        let Some(snapshot) = snap else { return Ok(()) };
        if !model.weights.is_empty() {
            let target = snapshot.join(model.weights);
            if target.exists() {
                fs::remove_file(&target)?;
            }
            remove_part_files(&target);
            return Ok(());
        }
        let sibling_weights: Vec<&str> = MODELS
            .iter()
            .chain(MEETING_MODELS.iter().copied())
            .filter(|other| other.name != model.name && other.repo == model.repo && !other.weights.is_empty())
            .map(|other| other.weights)
            .collect();
        let active_fetched: Vec<PathBuf> = {
            let jobs = unpoisoned(&self.jobs);
            jobs.iter()
                .filter(|(name, job)| {
                    **name != model.name
                        && job.has_worker()
                        && Model::find_any(name).is_some_and(|other| other.repo == model.repo)
                })
                .flat_map(|(_, job)| job.fetched.iter().cloned())
                .collect()
        };
        for entry in fs::read_dir(&snapshot)? {
            let entry = entry?;
            let path = entry.path();
            if !path.is_file() || active_fetched.contains(&path) {
                continue;
            }
            let name = entry.file_name().to_string_lossy().into_owned();
            let belongs_to_sibling =
                sibling_weights.iter().any(|w| name == *w || name.starts_with(&format!("{w}.part")));
            if !belongs_to_sibling {
                fs::remove_file(&path)?;
            }
        }
        Ok(())
    }

    /// What a virus scanner still holds stays for the next time.
    fn clear_deleted(&self) {
        for folder in fs::read_dir(&self.models_dir).into_iter().flatten().flatten() {
            if folder.file_name().to_string_lossy().starts_with(DELETED)
                && let Err(error) = delete_folder(&folder.path())
            {
                log::warn!("{} isn't all deleted yet: {error}", folder.path().display());
            }
        }
    }

    /// How much room the drive with the models has, or its nearest folder that is there.
    pub fn room(&self) -> io::Result<u64> {
        let there = self.models_dir.ancestors().find(|folder| folder.is_dir());
        room_at(there.unwrap_or(&self.models_dir))
    }

    /// How much room `model` takes from its download to its first use.
    ///
    /// What of it is on this PC already has its room.
    pub fn room_for(&self, model: &Model) -> u64 {
        if model.is_installed(&self.models_dir) {
            return 0;
        }
        let here = folder_of(&self.models_dir, model.repo).join("snapshots").join(model.revision);
        let files = (u64::from(model.size_mb) * 1_000_000).saturating_sub(room_taken_in(&here));
        let packed = u64::from(model.packed_mb) * 1_000_000;
        files + packed.max(self.prepare.room(model, Path::new("")))
    }

    fn has_installed_sibling(&self, model: &Model) -> bool {
        MODELS
            .iter()
            .chain(MEETING_MODELS.iter().copied())
            .any(|other| other.name != model.name && other.repo == model.repo && other.is_installed(&self.models_dir))
    }

    fn has_other_sibling_locked(&self, jobs: &HashMap<&'static str, Job>, model: &Model) -> bool {
        if self.has_installed_sibling(model) {
            return true;
        }
        jobs.iter().any(|(name, job)| {
            *name != model.name
                && job.has_worker()
                && Model::find_any(name).is_some_and(|other| other.repo == model.repo)
        })
    }

    // -- one download --

    fn set_going(
        self: &Arc<Self>,
        jobs: &mut HashMap<&'static str, Job>,
        model: &'static Model,
        wish: u8,
        beside_another: bool,
    ) -> Vec<Value> {
        let mut events = Vec::new();
        let mut job = Job::after(jobs.get(model.name), beside_another);
        job.wish.store(wish, Ordering::Release);
        let (downloads, wish_arc) = (Arc::clone(self), Arc::clone(&job.wish));
        if wish != CANCEL {
            events.push(prepare_job_event(model.name, &mut job));
        }
        jobs.insert(model.name, job);
        let work = move || downloads.work(model, &wish_arc);
        // Its first look at the jobs waits for this one's lock.
        if let Err(error) = std::thread::Builder::new().name("download".into()).spawn(work)
            && let Some(job) = jobs.get_mut(model.name)
        {
            (job.state, job.error) = (State::Failed, in_words(&error));
            events.push(prepare_job_event(model.name, job));
        }
        events
    }

    fn work(&self, model: &'static Model, wish: &AtomicU8) {
        let ended = if wish.load(Ordering::Acquire) == CANCEL {
            Err(Failure::Stopped)
        } else if let Some(_slot) = self.slots.acquire(wish) {
            self.bring(model, wish)
        } else {
            Err(Failure::Stopped)
        };
        if self.settle(model, wish, ended) {
            return;
        }
        self.discard(model);
        self.prepare.discard_extra(model);
        unpoisoned(&self.jobs).remove(model.name);
        self.publish(model.name, "cancelled");
    }

    /// Show how the download ended. False when it was cancelled.
    ///
    /// Whoever cancels holds the same lock, and leaves the rest to this thread for as long as the job has it.
    fn settle(&self, model: &'static Model, wish: &AtomicU8, ended: Result<(), Failure>) -> bool {
        enum Action {
            Cancelled,
            PublishEnded(&'static str),
            PublishEvent(Value),
            Done,
        }
        let action = {
            let mut jobs = unpoisoned(&self.jobs);
            let wish = wish.load(Ordering::Acquire);
            if wish == CANCEL {
                Action::Cancelled
            } else if let Err(failure) = ended {
                if let Some(job) = jobs.get_mut(model.name) {
                    if wish == PAUSE {
                        job.state = State::Paused;
                    } else {
                        log::warn!("The download of {} failed: {failure:?}", model.label);
                        (job.state, job.error) = (State::Failed, words_for(&failure));
                    }
                    Action::PublishEvent(prepare_job_event(model.name, job))
                } else {
                    Action::Done
                }
            } else {
                log::info!("{} is downloaded.", model.label);
                jobs.remove(model.name);
                Action::PublishEnded("completed")
            }
        };
        match action {
            Action::Cancelled => false,
            Action::PublishEnded(state) => {
                self.publish(model.name, state);
                true
            }
            Action::PublishEvent(event) => {
                (self.tell)(&event);
                true
            }
            Action::Done => true,
        }
    }

    fn bring(&self, model: &'static Model, wish: &AtomicU8) -> Result<(), Failure> {
        let stop = || wish.load(Ordering::Acquire) != GO_ON;
        if stop() {
            return Err(Failure::Stopped);
        }
        self.change(model, |job| job.state = State::Downloading);
        self.clear_deleted();
        let web = Web::new("skryb")?;
        let repo = resolve_until(&web, &self.hub, model.repo, model.revision, model.weights, &stop)?;
        let folder = folder_of(&self.models_dir, model.repo);
        let snapshot = folder.join("snapshots").join(&repo.commit);
        fs::create_dir_all(&snapshot)?;
        self.check_room(model, &repo, &snapshot)?;
        let model_total: u64 = repo.files.iter().map(|file| file.size).fold(0u64, u64::saturating_add);
        let extra_total = self.prepare.extra_bytes(model);
        let total = model_total.saturating_add(extra_total);

        let mut already_done = 0u64;
        let mut small: Vec<&RepoFile> = Vec::new();
        let mut large: Vec<&RepoFile> = Vec::new();
        for file in &repo.files {
            if stop() {
                return Err(Failure::Stopped);
            }
            if is_here(&snapshot, file) {
                already_done = already_done.saturating_add(file.size);
                self.on_progress(model, already_done, total);
            } else if file.size < SMALL_FILE_BYTES {
                small.push(file);
            } else {
                large.push(file);
            }
        }

        if !small.is_empty() {
            already_done = self.download_small_files(&web, model, &snapshot, &small, already_done, total, &stop)?;
        }
        for file in large {
            if stop() {
                return Err(Failure::Stopped);
            }
            let on_done = |done| self.on_progress(model, already_done.saturating_add(done), total);
            self.bring_file(&web, model, &snapshot, file, &on_done, &stop)?;
            already_done = already_done.saturating_add(file.size);
            self.on_progress(model, already_done, total);
        }

        if extra_total > 0 {
            self.prepare.bring_extra(
                model,
                &|done, _| self.on_progress(model, already_done.saturating_add(done), total),
                &stop,
            )?;
            already_done = already_done.saturating_add(extra_total);
            self.on_progress(model, already_done, total);
        }

        self.prepare.prepare(model, &snapshot, &stop)?;
        if stop() {
            return Err(Failure::Stopped);
        }
        let refs = folder.join("refs");
        fs::create_dir_all(&refs)?;
        fs::write(refs.join("main"), &repo.commit)?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn download_small_files(
        &self,
        web: &Web,
        model: &'static Model,
        snapshot: &Path,
        small: &[&RepoFile],
        base_done: u64,
        total: u64,
        stop: &(dyn Fn() -> bool + Sync),
    ) -> Result<u64, Failure> {
        if small.len() == 1 {
            let file = small[0];
            let on_done = |done| self.on_progress(model, base_done.saturating_add(done), total);
            self.bring_file(web, model, snapshot, file, &on_done, stop)?;
            let next = base_done.saturating_add(file.size);
            self.on_progress(model, next, total);
            return Ok(next);
        }

        let per_file: Vec<AtomicU64> = small.iter().map(|_| AtomicU64::new(0)).collect();
        let queue: Mutex<VecDeque<(usize, &RepoFile)>> = Mutex::new(small.iter().copied().enumerate().collect());
        let failed = AtomicBool::new(false);
        let first_error: Mutex<Option<Failure>> = Mutex::new(None);
        let workers = small.len().min(MAX_CONCURRENT_SMALL_FILES);

        std::thread::scope(|scope| {
            for _ in 0..workers {
                scope.spawn(|| {
                    let combined_stop = || stop() || failed.load(Ordering::Acquire);
                    loop {
                        if combined_stop() {
                            return;
                        }
                        let next = unpoisoned(&queue).pop_front();
                        let Some((idx, file)) = next else { return };
                        let on_done = |done| {
                            per_file[idx].store(done, Ordering::Relaxed);
                            let sum =
                                per_file.iter().map(|a| a.load(Ordering::Relaxed)).fold(0u64, u64::saturating_add);
                            self.on_progress(model, base_done.saturating_add(sum), total);
                        };
                        match self.bring_file(web, model, snapshot, file, &on_done, &combined_stop) {
                            Ok(()) => on_done(file.size),
                            Err(err) => {
                                failed.store(true, Ordering::Release);
                                let mut slot = unpoisoned(&first_error);
                                if slot.is_none() {
                                    *slot = Some(err);
                                }
                                return;
                            }
                        }
                    }
                });
            }
        });

        if let Some(err) = unpoisoned(&first_error).take() {
            return Err(err);
        }
        let added: u64 = small.iter().map(|file| file.size).fold(0u64, u64::saturating_add);
        Ok(base_done.saturating_add(added))
    }

    /// Bring `file`, unless the download of another model in the same repository has just brought it.
    fn bring_file(
        &self,
        web: &Web,
        model: &Model,
        snapshot: &Path,
        file: &RepoFile,
        on_done: &dyn Fn(u64),
        stop: &dyn Fn() -> bool,
    ) -> Result<(), Failure> {
        let target = snapshot.join(&file.name);
        self.note_fetched(model, target.clone());
        let Some(_claim) = self.claims.claim(&target, stop) else { return Err(Failure::Stopped) };
        if is_here(snapshot, file) {
            return Ok(());
        }
        fetch(web, &Wanted { url: &file.url, target: &target, size: file.size }, on_done, stop)
    }

    fn note_fetched(&self, model: &Model, target: PathBuf) {
        self.change_quietly(model, |job| {
            if !job.fetched.contains(&target) {
                job.fetched.push(target);
            }
        });
    }

    fn check_room(&self, model: &Model, repo: &Repo, snapshot: &Path) -> Result<(), Failure> {
        let missing = |file: &RepoFile| file.size.saturating_sub(room_taken(&snapshot.join(&file.name)));
        let files =
            repo.files.iter().filter(|file| !is_here(snapshot, file)).map(missing).fold(0u64, u64::saturating_add);
        let needed =
            files.saturating_add(self.prepare.room(model, snapshot)).saturating_add(self.prepare.extra_room(model));
        // The other downloads take up room only as they come, so what is free is partly theirs.
        let others = self.others_to_come(model.name);
        let free = room_at(snapshot)?.saturating_sub(others);
        if free >= needed {
            return Ok(());
        }
        Err(Failure::Unfit(format!(
            "You need {:.1} GB free for this, and there's {:.1} GB at {}{}. Free up some space, then try again.",
            (needed as f64 / 1e8).ceil() / 10.0,
            (free as f64 / 1e8).floor() / 10.0,
            self.models_dir.display(),
            if others > 0 { " once the other downloads are in" } else { "" },
        )))
    }

    /// Delete what this download, and any earlier try at it, brought.
    /// A sibling model sharing the same repository folder (installed or downloading), or a model that was already
    /// whole, stays intact.
    fn discard(&self, model: &Model) {
        let (fetched, beside_another, sibling_fetched) = {
            let jobs = unpoisoned(&self.jobs);
            let active_or_installed = self.has_other_sibling_locked(&jobs, model);
            let sibling_fetched: Vec<PathBuf> = jobs
                .iter()
                .filter(|(name, job)| {
                    **name != model.name
                        && job.has_worker()
                        && Model::find_any(name).is_some_and(|other| other.repo == model.repo)
                })
                .flat_map(|(_, job)| job.fetched.iter().cloned())
                .collect();
            let (fetched, beside) = jobs.get(model.name).map_or_else(
                || (Vec::new(), active_or_installed),
                |job| (job.fetched.clone(), job.beside_another || active_or_installed),
            );
            (fetched, beside, sibling_fetched)
        };
        if beside_another {
            for target in &fetched {
                if sibling_fetched.contains(target) {
                    continue;
                }
                let file_name = target.file_name().and_then(|n| n.to_str()).unwrap_or("");
                // Shared JSON metadata files belong to the shared repo and must stay for the sibling.
                if !model.weights.is_empty() && file_name != model.weights {
                    continue;
                }
                if model.weights.is_empty() && file_name.ends_with(".json") {
                    continue;
                }
                let _ = delete_patiently(target);
                remove_part_files(target);
            }
            return;
        }
        let folder = folder_of(&self.models_dir, model.repo);
        if model.is_installed(&self.models_dir) && fetched.is_empty() {
            return;
        }
        let refs_dir = folder.join("refs");
        let refs_main = refs_dir.join("main");
        // The note goes first, so that a model deleted halfway never passes for a downloaded one.
        let _ = delete_patiently(&refs_main);
        // Remove the snapshot directory (or its target files) patiently, then remove parent dirs only when empty
        // so Windows never unlinks a non-empty junction on cancel.
        let snapshots_dir = folder.join("snapshots");
        let snapshot_targets: Vec<PathBuf> = if !model.revision.is_empty() {
            vec![snapshots_dir.join(model.revision)]
        } else {
            fs::read_dir(&snapshots_dir).into_iter().flatten().flatten().map(|entry| entry.path()).collect()
        };
        for snap in snapshot_targets {
            if !snap.exists() && fs::symlink_metadata(&snap).is_err() {
                continue;
            }
            let mut is_gone = delete_folder(&snap);
            for _ in 0..20 {
                if is_gone.is_ok() || fs::symlink_metadata(&snap).is_err() {
                    break;
                }
                std::thread::sleep(Duration::from_millis(100));
                is_gone = delete_folder(&snap);
            }
            if is_gone.is_err() {
                log::warn!("Not all of {} is deleted: {is_gone:?}", snap.display());
            }
        }
        for dir in [&snapshots_dir, &refs_dir, &folder] {
            if let Ok(mut entries) = fs::read_dir(dir)
                && entries.next().is_none()
            {
                let _ = fs::remove_dir(dir);
            }
        }
    }

    fn on_progress(&self, model: &Model, done: u64, total: u64) {
        let event = {
            let mut jobs = unpoisoned(&self.jobs);
            let Some(job) = jobs.get_mut(model.name) else { return };
            // Concurrent small-file workers can acquire `self.jobs` out of order: never regress progress.
            let done = if total == job.total { done.max(job.done) } else { done };
            let now = Instant::now();
            let was_silent = job.is_silent;
            if (job.done, job.total) == (done, total) {
                if job.is_silent || now.duration_since(job.changed_at) < SILENT_AFTER || done == total {
                    return;
                }
                (job.is_silent, job.speed) = (true, Speed::default()); // or the silence would count as a slow line
            } else {
                let left = job.speed.seconds_left(now, done, total);
                job.minutes_left = minutes_left(left, job.minutes_left);
                (job.done, job.total, job.changed_at, job.is_silent) = (done, total, now, false);
            }
            let force = job.is_silent != was_silent || done >= total;
            let throttled = !force
                && job
                    .last_published
                    .is_some_and(|(state, at)| state == job.state && now.duration_since(at) < self.progress_throttle);
            if throttled { None } else { Some(prepare_job_event(model.name, job)) }
        };
        if let Some(event) = event {
            (self.tell)(&event);
        }
    }

    fn change_quietly<T>(&self, model: &Model, change: impl FnOnce(&mut Job) -> T) {
        if let Some(job) = unpoisoned(&self.jobs).get_mut(model.name) {
            change(job);
        }
    }

    fn change(&self, model: &Model, change: impl FnOnce(&mut Job)) {
        let event = {
            let mut jobs = unpoisoned(&self.jobs);
            jobs.get_mut(model.name).map(|job| {
                change(job);
                prepare_job_event(model.name, job)
            })
        };
        if let Some(event) = event {
            (self.tell)(&event);
        }
    }

    /// How a download ended that nothing is shown of any more.
    fn publish(&self, name: &str, ended: &str) {
        (self.tell)(&json!({
            "name": name, "state": ended, "bytes_done": 0, "bytes_total": 0, "minutes_left": null, "silent": false,
            "error": "",
        }));
    }
}

fn prepare_job_event(name: &str, job: &mut Job) -> Value {
    job.last_published = Some((job.state, Instant::now()));
    let mut event = job.shown();
    event["name"] = name.into();
    event
}

fn is_reparse_point(path: &Path) -> bool {
    crate::files::is_symlink_or_junction(path)
}

#[allow(clippy::permissions_set_readonly_false)]
fn clear_readonly_tree(root: &Path) {
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        if let Ok(meta) = fs::symlink_metadata(&dir)
            && meta.permissions().readonly()
        {
            let mut perms = meta.permissions();
            perms.set_readonly(false);
            let _ = fs::set_permissions(&dir, perms);
        }
        let Ok(entries) = fs::read_dir(&dir) else { continue };
        for entry in entries.flatten() {
            let path = entry.path();
            let Ok(meta) = fs::symlink_metadata(&path) else { continue };
            if crate::files::is_symlink_or_junction_with_meta(&path, &meta) {
                continue;
            }
            if meta.permissions().readonly() {
                let mut perms = meta.permissions();
                perms.set_readonly(false);
                let _ = fs::set_permissions(&path, perms);
            }
            if meta.is_dir() {
                stack.push(path);
            }
        }
    }
}

/// Move `folder` aside under `models_dir` atomically, probing behind a Windows junction/symlink first so an open
/// file in the target folder refuses the delete instead of unlinking the junction.
fn delete_whole_folder(folder: &Path, models_dir: &Path) -> io::Result<()> {
    let aside = format!("{DELETED}{}", random::hex::<4>()?);
    if is_reparse_point(folder)
        && let Ok(behind) = fs::canonicalize(folder)
        && behind.is_dir()
        && let Some(parent) = behind.parent()
    {
        let probe = parent.join(&aside);
        fs::rename(&behind, &probe)?;
        fs::rename(&probe, &behind)?;
    }
    fs::rename(folder, models_dir.join(&aside))
}

/// Delete `folder`, clearing read-only bits OpenVINO leaves behind, and removing the target folder behind a
/// top-level Windows junction/symlink together with the link itself.
pub(crate) fn delete_folder(folder: &Path) -> io::Result<()> {
    if is_reparse_point(folder) {
        if let Ok(behind) = fs::canonicalize(folder)
            && behind.is_dir()
            && behind.parent().is_some()
        {
            clear_readonly_tree(&behind);
            fs::remove_dir_all(&behind)?;
        }
        return match fs::remove_dir(folder) {
            Ok(()) => Ok(()),
            Err(err) if err.kind() == io::ErrorKind::NotFound => Ok(()),
            Err(_) => match fs::remove_file(folder) {
                Ok(()) => Ok(()),
                Err(err) if err.kind() == io::ErrorKind::NotFound => Ok(()),
                Err(err) => Err(err),
            },
        };
    }
    match fs::symlink_metadata(folder) {
        Ok(meta) if meta.is_dir() => {
            clear_readonly_tree(folder);
            fs::remove_dir_all(folder)
        }
        Ok(_) => fs::remove_file(folder),
        Err(err) if err.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(err) => Err(err),
    }
}

fn remove_part_files(target: &Path) {
    let Some(parent) = target.parent() else { return };
    let Some(file_name) = target.file_name().and_then(|n| n.to_str()) else { return };
    let prefix = format!("{file_name}.part");
    for entry in fs::read_dir(parent).into_iter().flatten().flatten() {
        if entry.file_name().to_string_lossy().starts_with(&prefix) {
            let _ = delete_patiently(&entry.path());
        }
    }
}

fn is_here(snapshot: &Path, file: &RepoFile) -> bool {
    file.size > 0 && fs::metadata(snapshot.join(&file.name)).is_ok_and(|here| here.is_file() && here.len() == file.size)
}

/// Why something from the internet didn't come, for people.
pub fn words_for(failure: &Failure) -> String {
    match failure {
        Failure::Disk(error) => in_words(error),
        other => other.to_string(),
    }
}

#[derive(Default)]
struct Speed {
    samples: VecDeque<(Instant, u64)>,
}

impl Speed {
    /// How long the rest takes at the speed of the last half minute, once there is one.
    fn seconds_left(&mut self, now: Instant, done: u64, total: u64) -> Option<f64> {
        if self.samples.back().is_some_and(|(_, before)| done.saturating_sub(*before) > MOST_AT_ONCE) {
            self.samples.clear();
        }
        if self.samples.back().is_none_or(|(at, _)| now.duration_since(*at) >= BETWEEN_SAMPLES) {
            self.samples.push_back((now, done));
        }
        while self.samples.front().is_some_and(|(at, _)| now.duration_since(*at) > SPEED_OVER) {
            self.samples.pop_front();
        }
        let ((first, from), (last, to)) = (self.samples.front()?, self.samples.back()?);
        let took = last.duration_since(*first);
        if took < LEAST_FOR_A_SPEED || to <= from {
            return None;
        }
        Some(total.saturating_sub(done) as f64 * took.as_secs_f64() / (to - from) as f64)
    }
}

/// Reusable progress tracker (speed window, smoothed minutes-left, 14s silence detection, and 100ms throttle)
/// shared between model downloads and auxiliary downloads like Show English.
pub struct DownloadProgress {
    done: u64,
    total: u64,
    speed: Speed,
    minutes_left: Option<u64>,
    changed_at: Instant,
    is_silent: bool,
    last_published: Option<Instant>,
    throttle: Duration,
}

impl DownloadProgress {
    pub fn new(total: u64, now: Instant) -> Self {
        Self::with_throttle(total, now, PROGRESS_THROTTLE)
    }

    pub fn with_throttle(total: u64, now: Instant, throttle: Duration) -> Self {
        Self {
            done: 0,
            total,
            speed: Speed::default(),
            minutes_left: None,
            changed_at: now,
            is_silent: false,
            last_published: None,
            throttle,
        }
    }

    pub fn bytes_done(&self) -> u64 {
        self.done
    }

    pub fn bytes_total(&self) -> u64 {
        self.total
    }

    /// Record `(done, total)` at `now`, returning a ready-to-publish `"downloading"` payload unless throttled.
    pub fn update(&mut self, name: &str, now: Instant, done: u64, total: u64) -> Option<Value> {
        let done = if total == self.total { done.max(self.done) } else { done };
        let was_silent = self.is_silent;
        if (self.done, self.total) == (done, total) {
            if self.is_silent || now.duration_since(self.changed_at) < SILENT_AFTER || done == total {
                return None;
            }
            (self.is_silent, self.speed) = (true, Speed::default());
        } else {
            let left = self.speed.seconds_left(now, done, total);
            self.minutes_left = minutes_left(left, self.minutes_left);
            (self.done, self.total, self.changed_at, self.is_silent) = (done, total, now, false);
        }
        let force = self.is_silent != was_silent || done >= total;
        let throttled = !force && self.last_published.is_some_and(|at| now.duration_since(at) < self.throttle);
        if throttled {
            return None;
        }
        self.last_published = Some(now);
        Some(self.event(name, "downloading", ""))
    }

    /// Build a download status payload preserving the latest `bytes_done` and `bytes_total`.
    pub fn event(&self, name: &str, state: &str, error: &str) -> Value {
        let minutes = self.minutes_left.filter(|_| state == "downloading" && !self.is_silent);
        json!({
            "name": name,
            "state": state,
            "bytes_done": self.done,
            "bytes_total": self.total,
            "minutes_left": minutes,
            "silent": self.is_silent && state == "downloading",
            "error": error,
        })
    }
}

/// `seconds` in whole minutes, or those `shown` for as long as they are near enough. No line is steady, and the number
/// would jump back and forth.
fn minutes_left(seconds: Option<f64>, shown: Option<u64>) -> Option<u64> {
    let Some(minutes) = seconds.map(|seconds| seconds / 60.0) else { return shown };
    match shown.map(|shown| shown as f64) {
        Some(near) if near - 0.75 < minutes && minutes < 1.3 * near + 1.0 => shown,
        _ => Some(minutes.round() as u64),
    }
}

#[cfg(test)]
mod tests {
    use skryb_download::testing::{Server, noise};

    use super::*;
    use crate::files::testing::Scratch;
    use crate::models::testing::install;
    use crate::models::{COHERE_NANO, DEFAULT_MODEL, DIARIZER, SMALL_DIARIZER, SMALLEST_MODEL};

    #[derive(Default)]
    struct Kitchen {
        room: u64,
        fails: bool,
    }

    impl Prepare for Kitchen {
        fn room(&self, _model: &Model, _snapshot: &Path) -> u64 {
            self.room
        }

        fn prepare(&self, _model: &Model, snapshot: &Path, _stop: &dyn Fn() -> bool) -> io::Result<()> {
            if self.fails {
                return Err(io::Error::from_raw_os_error(112));
            }
            fs::write(snapshot.join("ready"), "")
        }
    }

    struct Rig {
        home: Scratch,
        server: Server,
        downloads: Arc<Downloads>,
        told: Arc<Mutex<Vec<Value>>>,
        model: &'static Model,
    }

    fn rig(kitchen: Kitchen) -> Rig {
        let (home, server, told) = (Scratch::new(), Server::start(), Arc::new(Mutex::new(Vec::new())));
        let model = Model::find(SMALLEST_MODEL).unwrap();
        let weights = noise(6 << 20);
        let list = json!({"sha": model.revision, "siblings": [
            {"rfilename": "config.json", "size": 2},
            {"rfilename": "model.tar.zst", "size": weights.len()},
        ]});
        let at = format!("/api/models/{}/revision/{}?blobs=true", model.repo, model.revision);
        server.put(&at, list.to_string().as_bytes());
        server.put(&format!("/{}/resolve/{}/config.json", model.repo, model.revision), b"{}");
        server.put(&format!("/{}/resolve/{}/model.tar.zst", model.repo, model.revision), &weights);
        let telling = Arc::clone(&told);
        let tell = Box::new(move |event: &Value| unpoisoned(&telling).push(event.clone()));
        let downloads = Arc::new(Downloads::new(home.join("models"), server.address(), Box::new(kitchen), tell));
        Rig { home, server, downloads, told, model }
    }

    impl Rig {
        fn wait_for(&self, state: &str) -> Value {
            for _ in 0..1000 {
                let told = unpoisoned(&self.told).last().cloned();
                if let Some(event) = told.filter(|event| event["state"] == state) {
                    return event;
                }
                std::thread::sleep(Duration::from_millis(10));
            }
            panic!("never {state}: {:?}", unpoisoned(&self.told).last());
        }

        /// Begin, and let some of it come.
        fn begin_slowly(&self) {
            self.server.wait_between_pieces(Duration::from_millis(20));
            self.downloads.start(self.model);
            for _ in 0..1000 {
                if self.downloads.shown(self.model.name)["bytes_done"].as_u64() > Some(1 << 20) {
                    return;
                }
                std::thread::sleep(Duration::from_millis(5));
            }
            panic!("nothing comes");
        }

        fn is_installed(&self) -> bool {
            self.model.is_installed(&self.home.join("models"))
        }

        fn folder(&self) -> PathBuf {
            folder_of(&self.home.join("models"), self.model.repo)
        }
    }

    #[test]
    fn a_model_is_downloaded_once_it_is_whole_and_ready() {
        let rig = rig(Kitchen::default());
        rig.downloads.start(rig.model);
        rig.downloads.start(rig.model);
        let last = rig.wait_for("completed");
        assert_eq!(last["name"], rig.model.name);
        assert!(rig.is_installed());
        assert!(rig.model.snapshot(&rig.home.join("models")).unwrap().join("ready").is_file());
        assert_eq!(rig.downloads.shown(rig.model.name), Value::Null);
        let told = unpoisoned(&rig.told).clone();
        assert_eq!(told[0]["state"], "queued");
        assert_eq!(told.iter().filter(|event| event["state"] == "queued").count(), 1);
        assert!(told.iter().any(|event| event["bytes_done"] == (6 << 20) + 2 && event["bytes_total"] == (6 << 20) + 2));
    }

    #[test]
    fn a_paused_download_goes_on_and_a_cancelled_one_leaves_nothing() {
        let rig = rig(Kitchen::default());
        rig.begin_slowly();
        rig.downloads.pause(rig.model);
        let paused = rig.wait_for("paused");
        assert!(paused["bytes_done"].as_u64() > Some(1 << 20) && !rig.is_installed());
        rig.downloads.resume(rig.model);
        rig.wait_for("downloading");
        rig.downloads.cancel(rig.model);
        rig.wait_for("cancelled");
        assert!(!rig.folder().exists());
        rig.begin_slowly();
        rig.downloads.pause(rig.model);
        rig.wait_for("paused");
        rig.downloads.cancel(rig.model);
        rig.wait_for("cancelled");
        assert!(!rig.folder().exists());
    }

    #[test]
    fn what_came_before_skryb_quit_is_there_at_the_next_start() {
        let rig = rig(Kitchen::default());
        rig.begin_slowly();
        rig.downloads.pause_all(Duration::from_secs(5));
        assert_eq!(rig.downloads.shown(rig.model.name)["state"], "paused");
        let before = rig.server.sent_once_quiet();
        rig.server.wait_between_pieces(Duration::ZERO);
        let (models, hub) = (rig.home.join("models"), rig.server.address());
        let next = Arc::new(Downloads::new(models, hub, Box::new(Kitchen::default()), Box::new(|_| ())));
        next.start(rig.model);
        while next.is_on_its_way(rig.model) {
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(rig.is_installed());
        assert!(rig.server.sent() - before < 5 << 20);
    }

    #[test]
    fn a_failure_says_why_keeps_the_files_and_can_be_tried_again() {
        let rig = rig(Kitchen { fails: true, ..Kitchen::default() });
        rig.downloads.start(rig.model);
        assert_eq!(rig.wait_for("failed")["error"], "The disk is full. Free up some space, then try again.");
        assert!(!rig.is_installed());
        let before = rig.server.sent();
        rig.downloads.start(rig.model);
        std::thread::sleep(Duration::from_millis(50));
        rig.wait_for("failed");
        assert!(rig.server.sent() - before < 1000);
    }

    #[test]
    fn a_model_that_does_not_fit_on_the_drive_is_not_begun() {
        let rig = rig(Kitchen { room: 1 << 60, ..Kitchen::default() });
        rig.downloads.start(rig.model);
        let error = rig.wait_for("failed")["error"].as_str().unwrap().to_owned();
        assert!(error.starts_with("You need ") && error.contains(" GB free for this, and there's "), "{error}");
        assert!(rig.server.sent() < 1000);
    }

    #[test]
    fn cancelling_leaves_a_model_that_was_whole_and_deleting_takes_it_unless_it_is_in_use() {
        use std::os::windows::fs::OpenOptionsExt;

        let rig = rig(Kitchen::default());
        rig.downloads.start(rig.model);
        rig.wait_for("completed");
        rig.server.wait_between_pieces(Duration::from_millis(300)); // the list takes a moment, and the cancel comes first
        rig.downloads.start(rig.model);
        rig.downloads.cancel(rig.model);
        rig.wait_for("cancelled");
        assert!(rig.is_installed());
        let file = rig.model.snapshot(&rig.home.join("models")).unwrap().join("model.tar.zst");
        let held = fs::File::options().read(true).share_mode(1).open(file).unwrap();
        assert_eq!(rig.downloads.delete(rig.model).unwrap_err().kind(), io::ErrorKind::PermissionDenied);
        assert!(rig.is_installed());
        drop(held);
        rig.downloads.delete(rig.model).unwrap();
        assert!(!rig.is_installed());
        assert_eq!(fs::read_dir(rig.home.join("models")).unwrap().count(), 0);
        assert_eq!(rig.wait_for("deleted")["name"], rig.model.name);
    }

    #[test]
    fn cancelling_a_sibling_variant_leaves_the_already_installed_variant_intact() {
        let (home, server) = (Scratch::new(), Server::start());
        let models_dir = home.join("models");
        install(&models_dir, DIARIZER.name);
        let gguf = noise(3 << 20);
        let list = json!({"sha": SMALL_DIARIZER.revision, "siblings": [
            {"rfilename": SMALL_DIARIZER.weights, "size": gguf.len()},
        ]});
        server.put(
            &format!("/api/models/{}/revision/{}?blobs=true", SMALL_DIARIZER.repo, SMALL_DIARIZER.revision),
            list.to_string().as_bytes(),
        );
        server.put(
            &format!("/{}/resolve/{}/{}", SMALL_DIARIZER.repo, SMALL_DIARIZER.revision, SMALL_DIARIZER.weights),
            &gguf,
        );
        server.wait_between_pieces(Duration::from_millis(20));

        let told = Arc::new(Mutex::new(Vec::<Value>::new()));
        let sink = Arc::clone(&told);
        let downloads = Arc::new(Downloads::new(
            models_dir.clone(),
            server.address(),
            Box::new(Kitchen::default()),
            Box::new(move |event| unpoisoned(&sink).push(event.clone())),
        ));
        downloads.start(&SMALL_DIARIZER);
        for _ in 0..1000 {
            if downloads.shown(SMALL_DIARIZER.name)["bytes_done"].as_u64() > Some(1 << 19) {
                break;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        downloads.cancel(&SMALL_DIARIZER);
        server.wait_between_pieces(Duration::ZERO);
        for _ in 0..1000 {
            if unpoisoned(&told).iter().any(|e| e["name"] == SMALL_DIARIZER.name && e["state"] == "cancelled") {
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(DIARIZER.is_installed(&models_dir));
        assert!(!SMALL_DIARIZER.is_installed(&models_dir));
    }

    #[test]
    fn small_files_download_concurrently_and_queue_enforces_concurrency_limit() {
        let (home, server) = (Scratch::new(), Server::start());
        let models_dir = home.join("models");
        let small_model = Model::find(DEFAULT_MODEL).unwrap();
        let siblings: Vec<Value> = (0..6)
            .map(|i| {
                let name = if i == 0 {
                    "config.json".to_owned()
                } else if i == 1 {
                    "model.safetensors".to_owned()
                } else {
                    format!("small_{i}.txt")
                };
                let body = vec![b'x'; 2048];
                server.put(&format!("/{}/resolve/{}/{name}", small_model.repo, small_model.revision), &body);
                json!({"rfilename": name, "size": body.len()})
            })
            .collect();
        server.put(
            &format!("/api/models/{}/revision/{}?blobs=true", small_model.repo, small_model.revision),
            json!({"sha": small_model.revision, "siblings": siblings}).to_string().as_bytes(),
        );

        let second = Model::find(COHERE_NANO).unwrap();
        server.put(
            &format!("/api/models/{}/revision/{}?blobs=true", second.repo, second.revision),
            json!({"sha": second.revision, "siblings": [
                {"rfilename": "config.json", "size": 2},
                {"rfilename": "model.safetensors", "size": 8},
            ]})
            .to_string()
            .as_bytes(),
        );
        server.put(&format!("/{}/resolve/{}/config.json", second.repo, second.revision), b"{}");
        server.put(&format!("/{}/resolve/{}/model.safetensors", second.repo, second.revision), b"12345678");

        let told = Arc::new(Mutex::new(Vec::<Value>::new()));
        let sink = Arc::clone(&told);
        let downloads = Arc::new(Downloads::with_limits(
            models_dir.clone(),
            server.address(),
            Box::new(Kitchen::default()),
            Box::new(move |event| unpoisoned(&sink).push(event.clone())),
            1,
            Duration::from_millis(100),
        ));
        downloads.start(small_model);
        downloads.start(second);
        for _ in 0..1000 {
            if small_model.is_installed(&models_dir) && second.is_installed(&models_dir) {
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(small_model.is_installed(&models_dir));
        assert!(second.is_installed(&models_dir));
    }

    #[test]
    fn the_minutes_left_come_from_the_line_and_hold_still() {
        let (start, mut speed) = (Instant::now(), Speed::default());
        let at = |seconds: u64| start + Duration::from_secs(seconds);
        assert_eq!(speed.seconds_left(at(0), 500_000_000, 1_000_000_000), None);
        assert_eq!(speed.seconds_left(at(1), 501_000_000, 1_000_000_000), None);
        let left = speed.seconds_left(at(4), 504_000_000, 1_000_000_000).unwrap();
        assert!((left - 496.0).abs() < 0.5, "{left}");
        assert_eq!(minutes_left(Some(496.0), None), Some(8));
        assert_eq!(minutes_left(Some(560.0), Some(8)), Some(8));
        assert_eq!(minutes_left(Some(430.0), Some(8)), Some(7));
        assert_eq!(minutes_left(None, Some(8)), Some(8));
        assert_eq!(minutes_left(Some(10.0), Some(1)), Some(0));
    }

    #[test]
    fn deleting_one_shared_repo_sibling_preserves_the_other_sibling() {
        let home = Scratch::new();
        let models_dir = home.join("models");
        install(&models_dir, DIARIZER.name);
        install(&models_dir, SMALL_DIARIZER.name);
        assert!(DIARIZER.is_installed(&models_dir) && SMALL_DIARIZER.is_installed(&models_dir));

        let downloads = Arc::new(Downloads::new(
            models_dir.clone(),
            "http://127.0.0.1:1".into(),
            Box::new(Kitchen::default()),
            Box::new(|_| ()),
        ));
        downloads.delete(&SMALL_DIARIZER).unwrap();
        assert!(DIARIZER.is_installed(&models_dir));
        assert!(!SMALL_DIARIZER.is_installed(&models_dir));

        // Reinstall small variant, then delete full variant: small stays installed.
        install(&models_dir, SMALL_DIARIZER.name);
        downloads.delete(&DIARIZER).unwrap();
        assert!(!DIARIZER.is_installed(&models_dir));
        assert!(SMALL_DIARIZER.is_installed(&models_dir));
    }

    #[test]
    fn cancelling_a_sibling_while_another_sibling_is_downloading_keeps_the_active_download_intact() {
        let (home, server) = (Scratch::new(), Server::start());
        let models_dir = home.join("models");
        let full_weights = noise(4 << 20);
        let small_weights = noise(4 << 20);
        let list = json!({"sha": DIARIZER.revision, "siblings": [
            {"rfilename": "config.json", "size": 2},
            {"rfilename": "model.safetensors", "size": full_weights.len()},
            {"rfilename": SMALL_DIARIZER.weights, "size": small_weights.len()},
        ]});
        server.put(
            &format!("/api/models/{}/revision/{}?blobs=true", DIARIZER.repo, DIARIZER.revision),
            list.to_string().as_bytes(),
        );
        server.put(&format!("/{}/resolve/{}/config.json", DIARIZER.repo, DIARIZER.revision), b"{}");
        server.put(&format!("/{}/resolve/{}/model.safetensors", DIARIZER.repo, DIARIZER.revision), &full_weights);
        server.put(
            &format!("/{}/resolve/{}/{}", SMALL_DIARIZER.repo, SMALL_DIARIZER.revision, SMALL_DIARIZER.weights),
            &small_weights,
        );
        server.wait_between_pieces(Duration::from_millis(15));

        let told = Arc::new(Mutex::new(Vec::<Value>::new()));
        let sink = Arc::clone(&told);
        let downloads = Arc::new(Downloads::new(
            models_dir.clone(),
            server.address(),
            Box::new(Kitchen::default()),
            Box::new(move |event| unpoisoned(&sink).push(event.clone())),
        ));
        // Start both sibling jobs concurrently before either is installed.
        downloads.start(&DIARIZER);
        downloads.start(&SMALL_DIARIZER);
        for _ in 0..1000 {
            if downloads.shown(SMALL_DIARIZER.name)["bytes_done"].as_u64() > Some(1 << 19) {
                break;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        downloads.cancel(&SMALL_DIARIZER);
        server.wait_between_pieces(Duration::ZERO);
        for _ in 0..1000 {
            let events = unpoisoned(&told);
            let small_cancelled = events.iter().any(|e| e["name"] == SMALL_DIARIZER.name && e["state"] == "cancelled");
            let full_done = events.iter().any(|e| e["name"] == DIARIZER.name && e["state"] == "completed");
            if small_cancelled && full_done {
                break;
            }
            drop(events);
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(DIARIZER.is_installed(&models_dir));
        assert!(!SMALL_DIARIZER.is_installed(&models_dir));
    }

    #[test]
    fn two_models_that_share_a_file_both_arrive_when_they_are_brought_at_once() {
        let (home, server) = (Scratch::new(), Server::start());
        let models_dir = home.join("models");
        let (shared, weights) = (noise(400 << 10), noise(1 << 10));
        let list = json!({"sha": DIARIZER.revision, "siblings": [
            {"rfilename": "config.json", "size": shared.len()},
            {"rfilename": "model.safetensors", "size": weights.len()},
            {"rfilename": SMALL_DIARIZER.weights, "size": weights.len()},
        ]});
        let at = |rest: &str| format!("{}/{rest}", DIARIZER.repo);
        let list_at = format!("/api/models/{}?blobs=true", at(&format!("revision/{}", DIARIZER.revision)));
        server.put(&list_at, list.to_string().as_bytes());
        for (name, content) in
            [("config.json", &shared), ("model.safetensors", &weights), (SMALL_DIARIZER.weights, &weights)]
        {
            server.put(&format!("/{}", at(&format!("resolve/{}/{name}", DIARIZER.revision))), content);
        }
        server.wait_between_pieces(Duration::from_millis(20)); // so that the file they share takes a quarter of a second

        let ended = Arc::new(Mutex::new(Vec::new()));
        let sink = Arc::clone(&ended);
        let downloads = Arc::new(Downloads::new(
            models_dir.clone(),
            server.address(),
            Box::new(Kitchen::default()),
            Box::new(move |event| {
                if event["state"] == "completed" || event["state"] == "failed" {
                    unpoisoned(&sink).push(event.clone());
                }
            }),
        ));
        downloads.start(&DIARIZER);
        downloads.start(&SMALL_DIARIZER);
        for _ in 0..1000 {
            if unpoisoned(&ended).len() == 2 {
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        let ended = unpoisoned(&ended);
        assert!(ended.len() == 2 && ended.iter().all(|event| event["state"] == "completed"), "{ended:?}");
        assert!(DIARIZER.is_installed(&models_dir) && SMALL_DIARIZER.is_installed(&models_dir));
    }

    #[test]
    fn tell_callback_can_query_downloads_without_deadlocking() {
        use std::sync::OnceLock;

        let (home, server) = (Scratch::new(), Server::start());
        let model = Model::find(SMALLEST_MODEL).unwrap();
        let list = json!({"sha": model.revision, "siblings": [
            {"rfilename": "config.json", "size": 2},
            {"rfilename": "model.tar.zst", "size": 1024},
        ]});
        server.put(
            &format!("/api/models/{}/revision/{}?blobs=true", model.repo, model.revision),
            list.to_string().as_bytes(),
        );
        server.put(&format!("/{}/resolve/{}/config.json", model.repo, model.revision), b"{}");
        server.put(&format!("/{}/resolve/{}/model.tar.zst", model.repo, model.revision), &[b'a'; 1024]);

        let handle: Arc<OnceLock<std::sync::Weak<Downloads>>> = Arc::new(OnceLock::new());
        let observed = Arc::new(Mutex::new(Vec::<String>::new()));
        let h = Arc::clone(&handle);
        let obs = Arc::clone(&observed);
        let downloads = Arc::new(Downloads::new(
            home.join("models"),
            server.address(),
            Box::new(Kitchen::default()),
            Box::new(move |event| {
                if let Some(dl) = h.get().and_then(std::sync::Weak::upgrade) {
                    let _ = dl.shown(model.name);
                    let _ = dl.is_on_its_way(model);
                }
                if let Some(state) = event["state"].as_str() {
                    unpoisoned(&obs).push(state.to_owned());
                }
            }),
        ));
        let _ = handle.set(Arc::downgrade(&downloads));
        downloads.start(model);
        for _ in 0..1000 {
            if unpoisoned(&observed).iter().any(|s| s == "completed") {
                break;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(unpoisoned(&observed).iter().any(|s| s == "completed"));
        downloads.delete(model).unwrap();
        assert!(unpoisoned(&observed).iter().any(|s| s == "deleted"));
    }

    #[test]
    fn progress_never_moves_backwards_and_throttles_rapid_updates() {
        let home = Scratch::new();
        let model = Model::find(SMALLEST_MODEL).unwrap();
        let told = Arc::new(Mutex::new(Vec::<Value>::new()));
        let sink = Arc::clone(&told);
        let downloads = Arc::new(Downloads::with_limits(
            home.join("models"),
            "http://127.0.0.1:1".into(),
            Box::new(Kitchen::default()),
            Box::new(move |event| unpoisoned(&sink).push(event.clone())),
            2,
            Duration::from_millis(100),
        ));
        unpoisoned(&downloads.jobs).insert(model.name, Job::after(None, false));
        downloads.change(model, |job| job.state = State::Downloading);
        unpoisoned(&told).clear();

        // Rapid progress within 100ms is throttled; out-of-order smaller `done` is clamped.
        downloads.on_progress(model, 500, 1000);
        downloads.on_progress(model, 300, 1000);
        downloads.on_progress(model, 700, 1000);
        assert_eq!(downloads.shown(model.name)["bytes_done"], 700);
        assert_eq!(unpoisoned(&told).len(), 0);

        // After the throttle interval elapses, the next update publishes monotonically.
        std::thread::sleep(Duration::from_millis(115));
        downloads.on_progress(model, 600, 1000);
        assert_eq!(downloads.shown(model.name)["bytes_done"], 700);
        downloads.on_progress(model, 800, 1000);
        assert_eq!(unpoisoned(&told).len(), 1);
        assert_eq!(unpoisoned(&told)[0]["bytes_done"], 800);

        // Reaching total always flushes immediately even inside the throttle window.
        downloads.on_progress(model, 1000, 1000);
        assert_eq!(unpoisoned(&told).len(), 2);
        assert_eq!(unpoisoned(&told)[1]["bytes_done"], 1000);
    }

    #[test]
    fn speed_clears_samples_on_mid_job_large_jump() {
        let mut speed = Speed::default();
        let t0 = Instant::now();
        // Steady 1 MB/s over 4s (multi-sample history already established).
        assert_eq!(speed.seconds_left(t0, 0, 100_000_000), None);
        let _ = speed.seconds_left(t0 + Duration::from_secs(1), 1_000_000, 100_000_000);
        let _ = speed.seconds_left(t0 + Duration::from_secs(2), 2_000_000, 100_000_000);
        let eta = speed.seconds_left(t0 + Duration::from_secs(4), 4_000_000, 100_000_000);
        assert!(eta.is_some());
        // Mid-job instant jump > 8 MiB (e.g. second cached file in a multi-file job) must reset samples
        // so the ETA does not jump artificially low before 3s of fresh network samples arrive.
        let after_jump = speed.seconds_left(t0 + Duration::from_secs(5), 40_000_000, 100_000_000);
        assert_eq!(after_jump, None, "large mid-job jump must clear stale speed samples");
    }

    #[test]
    fn download_progress_tracks_eta_silence_throttle_and_preserves_bytes_on_pause_or_fail() {
        let t0 = Instant::now();
        let mut p = DownloadProgress::new(100_000_000, t0);
        let first = p.update("translation", t0, 100_000, 100_000_000).expect("first byte progress emitted");
        assert_eq!(first["state"], "downloading");
        assert_eq!(first["minutes_left"], Value::Null);
        assert_eq!(first["silent"], false);

        // Throttled within 100ms.
        assert!(p.update("translation", t0 + Duration::from_millis(50), 500_000, 100_000_000).is_none());

        // Steady 1 MB/s over 4s yields a real minutes_left (~2 minutes for ~96 MB left).
        let _ = p.update("translation", t0 + Duration::from_secs(1), 1_000_000, 100_000_000);
        let _ = p.update("translation", t0 + Duration::from_secs(2), 2_000_000, 100_000_000);
        let ev = p.update("translation", t0 + Duration::from_secs(4), 4_000_000, 100_000_000).expect("after 2s");
        assert_eq!(ev["minutes_left"], 2);
        assert_eq!(ev["silent"], false);

        // 14 seconds with no new bytes marks silent=true and hides minutes_left.
        assert!(p.update("translation", t0 + Duration::from_secs(10), 4_000_000, 100_000_000).is_none());
        let stalled = p.update("translation", t0 + Duration::from_secs(18), 4_000_000, 100_000_000).expect("stalled");
        assert_eq!(stalled["silent"], true);
        assert_eq!(stalled["minutes_left"], Value::Null);

        // Paused and failed snapshots preserve bytes_done instead of zeroing it.
        let paused = p.event("translation", "paused", "");
        assert_eq!(paused["bytes_done"], 4_000_000);
        assert_eq!(paused["silent"], false);
        let failed = p.event("translation", "failed", "No internet.");
        assert_eq!(failed["bytes_done"], 4_000_000);
        assert_eq!(failed["error"], "No internet.");
    }

    #[test]
    fn deleting_junction_model_folder_refuses_when_open_and_deletes_target_when_free() {
        use std::os::windows::fs::OpenOptionsExt;
        use std::process::Command;

        let home = Scratch::new();
        let models_dir = home.join("models");
        let target_root = home.join("other-drive");
        let model = Model::find(SMALLEST_MODEL).unwrap();
        let real_folder = target_root.join(format!("models--{}", model.repo.replace('/', "--")));
        let snap = real_folder.join("snapshots").join(model.revision);
        fs::create_dir_all(&snap).unwrap();
        fs::create_dir_all(real_folder.join("refs")).unwrap();
        fs::write(real_folder.join("refs").join("main"), model.revision).unwrap();
        fs::write(snap.join("config.json"), "{}").unwrap();
        let weights = snap.join("model.safetensors");
        fs::write(&weights, b"pretend-weights").unwrap();
        let mut perms = fs::metadata(&weights).unwrap().permissions();
        perms.set_readonly(true);
        fs::set_permissions(&weights, perms).unwrap();

        fs::create_dir_all(&models_dir).unwrap();
        let link_folder = folder_of(&models_dir, model.repo);
        let status = Command::new("cmd")
            .args(["/C", "mklink", "/J"])
            .arg(&link_folder)
            .arg(&real_folder)
            .status()
            .expect("mklink /J");
        assert!(status.success(), "mklink /J failed");

        let downloads =
            Downloads::new(models_dir, "http://127.0.0.1:1".into(), Box::new(Kitchen::default()), Box::new(|_| {}));

        // 1. While a file behind the junction is open, delete must refuse and leave both link and target whole.
        let held = fs::OpenOptions::new().read(true).share_mode(0).open(&weights).unwrap();
        let err = downloads.delete(model).expect_err("open file behind junction must block delete");
        assert!(err.kind() == io::ErrorKind::PermissionDenied || err.raw_os_error() == Some(32), "err: {err}");
        assert!(fs::symlink_metadata(&link_folder).is_ok(), "junction must stay when delete refused");
        assert!(real_folder.exists(), "target folder must stay when delete refused");
        drop(held);

        // 2. Once closed, delete removes both the junction and the target folder (including read-only files).
        downloads.delete(model).expect("delete junction model when free");
        assert!(fs::symlink_metadata(&link_folder).is_err(), "junction must be removed");
        assert!(!real_folder.exists(), "target folder behind junction must also be deleted");
    }

    #[test]
    fn pause_and_cancel_right_at_download_start_do_not_wait_for_network_timeout() {
        use std::net::TcpListener;
        use std::sync::mpsc::channel;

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

        let home = Scratch::new();
        let (tx, rx) = channel::<String>();
        let downloads = Arc::new(Downloads::new(
            home.join("models"),
            format!("http://127.0.0.1:{port}"),
            Box::new(Kitchen::default()),
            Box::new(move |ev| {
                if let Some(st) = ev["state"].as_str() {
                    let _ = tx.send(st.to_owned());
                }
            }),
        ));
        let model = Model::find(SMALLEST_MODEL).unwrap();

        // 1. Pause while blocked in initial HuggingFace API resolve.
        let t0 = Instant::now();
        downloads.start(model);
        std::thread::sleep(Duration::from_millis(120));
        downloads.pause(model);
        let mut paused = false;
        while t0.elapsed() < Duration::from_secs(3) {
            if let Ok(st) = rx.recv_timeout(Duration::from_millis(100))
                && st == "paused"
            {
                paused = true;
                break;
            }
        }
        assert!(paused, "pause during stalled resolve must settle within 3s (elapsed {:?})", t0.elapsed());

        // 2. Resume and immediately cancel while blocked in resolve.
        let t1 = Instant::now();
        downloads.resume(model);
        std::thread::sleep(Duration::from_millis(120));
        downloads.cancel(model);
        let mut cancelled = false;
        while t1.elapsed() < Duration::from_secs(3) {
            if let Ok(st) = rx.recv_timeout(Duration::from_millis(100))
                && st == "cancelled"
            {
                cancelled = true;
                break;
            }
        }
        keep_open.store(false, Ordering::Release);
        let _ = srv.join();
        assert!(cancelled, "cancel during stalled resolve must settle within 3s (elapsed {:?})", t1.elapsed());
    }

    /// A runtime of 500 bytes that comes along with the model.
    struct WithRuntime {
        room: u64,
        hangs: bool,
        refs_main: PathBuf,
        /// What happened to it, in order.
        seen: Arc<Mutex<Vec<&'static str>>>,
    }

    impl Prepare for WithRuntime {
        fn room(&self, _: &Model, _: &Path) -> u64 {
            0
        }

        fn prepare(&self, _: &Model, _: &Path, _: &dyn Fn() -> bool) -> io::Result<()> {
            unpoisoned(&self.seen).push("model made ready");
            Ok(())
        }

        fn extra_bytes(&self, _: &Model) -> u64 {
            500
        }

        fn extra_room(&self, _: &Model) -> u64 {
            self.room
        }

        fn bring_extra(
            &self,
            _: &Model,
            on_progress: &(dyn Fn(u64, u64) + Sync),
            stop: &(dyn Fn() -> bool + Sync),
        ) -> Result<(), Failure> {
            let is_noted = self.refs_main.exists();
            unpoisoned(&self.seen).push(if is_noted { "brought after the model counts" } else { "brought" });
            on_progress(250, 500);
            let latest = Instant::now() + Duration::from_secs(5);
            while self.hangs && Instant::now() < latest {
                if stop() {
                    return Err(Failure::Stopped);
                }
                std::thread::sleep(Duration::from_millis(1));
            }
            on_progress(500, 500);
            Ok(())
        }

        fn discard_extra(&self, _: &Model) {
            unpoisoned(&self.seen).push("deleted");
        }
    }

    type Seen = Arc<Mutex<Vec<&'static str>>>;

    fn rig_with_runtime(room: u64, hangs: bool) -> (Rig, Seen) {
        let mut rig = rig(Kitchen::default());
        let folder = folder_of(&rig.home.join("models"), rig.model.repo);
        let (seen, sink) = (Seen::default(), Arc::clone(&rig.told));
        let runtime = WithRuntime { room, hangs, refs_main: folder.join("refs").join("main"), seen: Arc::clone(&seen) };
        rig.downloads = Arc::new(Downloads::with_limits(
            rig.home.join("models"),
            rig.server.address(),
            Box::new(runtime),
            Box::new(move |event| unpoisoned(&sink).push(event.clone())),
            1,
            Duration::ZERO,
        ));
        (rig, seen)
    }

    #[test]
    fn a_runtime_that_comes_along_is_there_before_the_model_counts_as_downloaded() {
        let (rig, seen) = rig_with_runtime(1500, false);
        rig.downloads.start(rig.model);
        rig.wait_for("completed");
        assert!(rig.is_installed());
        assert_eq!(*unpoisoned(&seen), ["brought", "model made ready"]);
        let total = unpoisoned(&rig.told).iter().filter_map(|event| event["bytes_total"].as_u64()).max().unwrap();
        let folder = rig.model.snapshot(&rig.home.join("models")).unwrap();
        let of_the_model: u64 = fs::read_dir(folder).unwrap().map(|file| file.unwrap().metadata().unwrap().len()).sum();
        assert_eq!(total, of_the_model + 500);
    }

    #[test]
    fn without_room_for_the_runtime_too_nothing_is_brought() {
        let (rig, seen) = rig_with_runtime(1 << 50, false);
        rig.downloads.start(rig.model);
        let failed = rig.wait_for("failed");
        assert!(failed["error"].as_str().unwrap().starts_with("You need 1125900"), "{failed}");
        assert!(unpoisoned(&seen).is_empty());
        assert!(!rig.is_installed());
    }

    #[test]
    fn a_cancel_while_the_runtime_comes_leaves_nothing_of_either() {
        let (rig, seen) = rig_with_runtime(1500, true);
        rig.downloads.start(rig.model);
        let latest = Instant::now() + Duration::from_secs(5);
        while unpoisoned(&seen).is_empty() && Instant::now() < latest {
            std::thread::sleep(Duration::from_millis(1));
        }
        rig.downloads.cancel(rig.model);
        rig.wait_for("cancelled");
        assert_eq!(*unpoisoned(&seen), ["brought", "deleted"]);
        assert_eq!(fs::read_dir(rig.home.join("models")).unwrap().count(), 0);
    }
}
