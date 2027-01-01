//! The updater's state machine: hourly checks, background download, verification, and handover to setup.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, SystemTime};

use serde::Serialize;
use serde_json::{Map, Value, json};

use crate::hash::sha256_of;
use crate::release::{INSTALLER_PREFIX, Release, is_newer, release_from_github};
use crate::setup::{RunningSetup, io_in_words, run_installer};
use crate::unpoisoned;

pub const FIRST_CHECK: Duration = Duration::from_secs(15);
pub const CHECK_EVERY: Duration = Duration::from_secs(3600);
pub const PENDING_FILE: &str = "pending.json";
pub const PROGRESS_FILE: &str = "install-progress.json";
pub const WINDOW_FILE: &str = "window.json";
/// Older than this, a saved window is from an update that never finished, not one to reopen.
pub const RESTORE_WITHIN: Duration = Duration::from_secs(600);

const IDLE_POLL: Duration = Duration::from_millis(500);
const SETUP_POLL: Duration = Duration::from_millis(250);
const LOGS_KEPT: usize = 3;

/// Where release metadata and installer binaries come from.
pub trait Source: Send + Sync {
    fn latest(&self) -> Result<serde_json::Value, String>;
    fn download(
        &self,
        url: &str,
        target: &Path,
        size: u64,
        on_progress: &(dyn Fn(u64) + Sync),
        cancelled: &AtomicBool,
    ) -> Result<(), String>;
}

pub type StartInstaller = Box<dyn Fn(&Path, &Path, &Path) -> Result<Box<dyn RunningSetup>, String> + Send + Sync>;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum UpdateState {
    Off,
    #[default]
    Idle,
    Checking,
    UpToDate,
    Downloading,
    Ready,
    Installing,
    Updated,
    Failed,
}

/// What the tray and Settings show, with the exact fields the window reads.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize)]
pub struct UpdateStatus {
    pub state: UpdateState,
    pub version: String,
    pub bytes_done: u64,
    pub bytes_total: u64,
    pub error: String,
}

pub struct Options {
    pub running_version: String,
    pub updates_dir: PathBuf,
    pub source: Arc<dyn Source>,
    pub enabled: Box<dyn Fn() -> bool + Send + Sync>,
    pub is_busy: Box<dyn Fn() -> bool + Send + Sync>,
    pub close_window: Box<dyn Fn() + Send + Sync>,
    pub quit: Box<dyn Fn() + Send + Sync>,
    pub on_change: Box<dyn Fn(&UpdateStatus) + Send + Sync>,
    pub offer: Box<dyn Fn(&str) + Send + Sync>,
    pub start_installer: Option<StartInstaller>,
}

struct State {
    status: UpdateStatus,
    ready: Option<Release>,
    offered: String,
    installing: bool,
}

#[derive(Default)]
struct Wake {
    manual: bool,
    awake: bool,
    stopped: bool,
}

pub struct Updater {
    running_version: String,
    updates_dir: PathBuf,
    source: Arc<dyn Source>,
    enabled: Box<dyn Fn() -> bool + Send + Sync>,
    is_busy: Box<dyn Fn() -> bool + Send + Sync>,
    close_window: Box<dyn Fn() + Send + Sync>,
    quit: Box<dyn Fn() + Send + Sync>,
    on_change: Box<dyn Fn(&UpdateStatus) + Send + Sync>,
    offer: Box<dyn Fn(&str) + Send + Sync>,
    came_back_from: Box<dyn Fn() -> String + Send + Sync>,
    start_installer: StartInstaller,
    check_every: Duration,
    idle_poll: Duration,
    setup_poll: Duration,
    state: Mutex<State>,
    /// Held while checking, downloading or installing: one of them at a time.
    working: Mutex<()>,
    wake: Mutex<Wake>,
    woken: Condvar,
    cancelled: AtomicBool,
}

impl Updater {
    /// `came_back_from` says which update didn't come up, if this is the version before one.
    pub fn new(options: Options, came_back_from: Box<dyn Fn() -> String + Send + Sync>) -> Arc<Self> {
        Arc::new(Self {
            running_version: options.running_version,
            updates_dir: options.updates_dir,
            source: options.source,
            enabled: options.enabled,
            is_busy: options.is_busy,
            close_window: options.close_window,
            quit: options.quit,
            on_change: options.on_change,
            offer: options.offer,
            came_back_from,
            start_installer: options.start_installer.unwrap_or_else(|| Box::new(run_installer)),
            check_every: CHECK_EVERY,
            idle_poll: IDLE_POLL,
            setup_poll: SETUP_POLL,
            state: Mutex::new(State {
                status: UpdateStatus::default(),
                ready: None,
                offered: String::new(),
                installing: false,
            }),
            working: Mutex::new(()),
            wake: Mutex::default(),
            woken: Condvar::new(),
            cancelled: AtomicBool::new(false),
        })
    }

    pub fn updates_dir(&self) -> &Path {
        &self.updates_dir
    }

    pub fn status(&self) -> UpdateStatus {
        unpoisoned(&self.state).status.clone()
    }

    /// The version waiting to be installed, if any.
    pub fn offered_version(&self) -> Option<String> {
        unpoisoned(&self.state).ready.as_ref().map(|release| release.version.clone())
    }

    /// Whether the last version's Settings window handed its place over to this one.
    /// A saved window too old to be from an update that just finished is thrown away.
    pub fn window_to_restore(&self) -> bool {
        let saved = self.updates_dir.join(WINDOW_FILE);
        let Ok(modified) = fs::metadata(&saved).and_then(|meta| meta.modified()) else {
            return false;
        };
        if SystemTime::now().duration_since(modified).is_ok_and(|age| age <= RESTORE_WITHIN) {
            return true;
        }
        let _ = fs::remove_file(&saved);
        false
    }

    /// Settle any pending update from before this launch, clean up stale files, and begin hourly checks.
    pub fn start(self: &Arc<Self>) {
        self.start_after(FIRST_CHECK);
    }

    pub fn start_after(self: &Arc<Self>, first_check_after: Duration) {
        self.report_unfinished_update();
        let _ = fs::remove_file(self.updates_dir.join(PROGRESS_FILE));
        self.delete_old_logs();
        let updater = Arc::clone(self);
        if let Err(error) =
            std::thread::Builder::new().name("release-updater".into()).spawn(move || updater.run(first_check_after))
        {
            log::error!("Could not start the release updater thread: {error}");
        }
    }

    /// Check at once, even with automatic checks turned off.
    pub fn check_now(&self) {
        let mut wake = unpoisoned(&self.wake);
        wake.manual = true;
        wake.awake = true;
        self.woken.notify_all();
    }

    /// Stop background checks and cancel any download under way.
    pub fn dispose(&self) {
        self.cancelled.store(true, Ordering::Release);
        let mut wake = unpoisoned(&self.wake);
        wake.stopped = true;
        wake.awake = true;
        self.woken.notify_all();
    }

    /// Install the newest release, and close Skryb for it once no dictation is under way.
    ///
    /// A release newer than the one downloaded is fetched first; when that fails, the one
    /// downloaded is installed. Ignored while an install is under way or with nothing downloaded.
    pub fn install(self: &Arc<Self>) {
        let ready = {
            let mut state = unpoisoned(&self.state);
            let Some(ready) = state.ready.clone() else { return };
            if state.installing {
                return;
            }
            state.installing = true;
            ready
        };
        let updater = Arc::clone(self);
        if let Err(error) =
            std::thread::Builder::new().name("release-install".into()).spawn(move || updater.install_newest(ready))
        {
            log::error!("Could not start the release install thread: {error}");
            unpoisoned(&self.state).installing = false;
        }
    }

    // -- checking --

    fn run(&self, first_check_after: Duration) {
        self.wait(first_check_after);
        while !self.is_stopped() {
            let manual = {
                let mut wake = unpoisoned(&self.wake);
                if wake.stopped {
                    return;
                }
                wake.awake = false;
                std::mem::take(&mut wake.manual)
            };
            if manual || (self.enabled)() {
                self.check_once();
            } else if !matches!(self.status().state, UpdateState::Ready | UpdateState::Installing) {
                self.set(
                    self.unless_last_did_not_come_up(UpdateStatus {
                        state: UpdateState::Off,
                        ..UpdateStatus::default()
                    }),
                );
            }
            self.wait(self.check_every);
        }
    }

    fn wait(&self, duration: Duration) {
        let guard = unpoisoned(&self.wake);
        if guard.stopped || guard.awake {
            return;
        }
        let _ = self.woken.wait_timeout_while(guard, duration, |wake| !wake.awake && !wake.stopped);
    }

    fn is_stopped(&self) -> bool {
        self.cancelled.load(Ordering::Acquire)
    }

    /// Look for a newer release; ignored while a check, a download or an install is under way.
    pub fn check_once(&self) {
        if self.is_stopped() || self.status().state == UpdateState::Installing {
            return;
        }
        let Ok(_working) = self.working.try_lock() else { return };
        let error = self.fetch_newest();
        self.show_outcome(error);
    }

    /// Make the newest release the ready one; returns what went wrong, or empty.
    fn fetch_newest(&self) -> String {
        let checking = UpdateStatus { state: UpdateState::Checking, error: String::new(), ..self.status() };
        self.set(checking);
        match self.newer_release() {
            Ok(Some(release)) => self.fetch(release),
            Ok(None) => String::new(),
            Err(error) => error,
        }
    }

    fn newer_release(&self) -> Result<Option<Release>, String> {
        let document = self.source.latest().map_err(|why| {
            log::warn!("Couldn't check for updates: {why}");
            format!("Couldn't check for updates. {why}")
        })?;
        let Some(release) = release_from_github(&document) else {
            return Ok(None);
        };
        if !is_newer(&release.version, &self.running_version) {
            return Ok(None);
        }
        if let Some(offered) = self.offered_version()
            && !is_newer(&release.version, &offered)
        {
            return Ok(None);
        }
        let broken = (self.came_back_from)();
        if !broken.is_empty() && !is_newer(&release.version, &broken) {
            return Ok(None);
        }
        Ok(Some(release))
    }

    fn fetch(&self, release: Release) -> String {
        match self.download(&release) {
            Ok(()) => {
                unpoisoned(&self.state).ready = Some(release);
                String::new()
            }
            Err(why) => {
                log::warn!("Couldn't download Skryb {}: {why}", release.version);
                format!("Couldn't download Skryb {}. {why}", release.version)
            }
        }
    }

    fn show_outcome(&self, error: String) {
        let (ready, first_offer) = {
            let mut state = unpoisoned(&self.state);
            let ready = state.ready.clone();
            let first = ready.as_ref().is_some_and(|release| state.offered != release.version);
            if let Some(release) = &ready {
                state.offered = release.version.clone();
            }
            (ready, first)
        };
        if let Some(ready) = ready {
            self.set(UpdateStatus {
                state: UpdateState::Ready,
                version: ready.version.clone(),
                error,
                ..UpdateStatus::default()
            });
            if first_offer {
                (self.offer)(&ready.version);
            }
        } else if !error.is_empty() {
            self.set(UpdateStatus { state: UpdateState::Failed, error, ..UpdateStatus::default() });
        } else {
            self.set(
                self.unless_last_did_not_come_up(UpdateStatus {
                    state: UpdateState::UpToDate,
                    ..UpdateStatus::default()
                }),
            );
        }
    }

    // -- downloading --

    /// Fetch `release`'s installer and verify it; the previously ready one stays until this one matches.
    fn download(&self, release: &Release) -> Result<(), String> {
        let target = self.updates_dir.join(&release.installer_name);
        let ready = unpoisoned(&self.state).ready.clone();
        let mut keep = vec![target.clone()];
        if let Some(ready) = &ready {
            keep.push(self.updates_dir.join(&ready.installer_name));
        }
        self.remove_other_installers(&keep);
        let already_verified = target.is_file() && sha256_of(&target).ok().as_deref() == Some(release.sha256.as_str());
        if !already_verified {
            self.download_afresh(release, &target)?;
        }
        self.remove_other_installers(&[target]);
        Ok(())
    }

    fn download_afresh(&self, release: &Release, target: &Path) -> Result<(), String> {
        let _ = fs::remove_file(target);
        self.set(UpdateStatus {
            state: UpdateState::Downloading,
            version: release.version.clone(),
            bytes_done: 0,
            bytes_total: release.size,
            error: String::new(),
        });
        let shown_percent = Mutex::new(0u64);
        let on_progress = |done: u64| {
            let done = done.min(release.size);
            let percent = done.saturating_mul(100) / release.size;
            let mut shown = unpoisoned(&shown_percent);
            if percent <= *shown {
                return;
            }
            *shown = percent;
            // Updated while holding `shown_percent` so 99% can't arrive after 100%.
            self.set(UpdateStatus {
                state: UpdateState::Downloading,
                version: release.version.clone(),
                bytes_done: done,
                bytes_total: release.size,
                error: String::new(),
            });
        };
        if let Err(error) = self.source.download(&release.url, target, release.size, &on_progress, &self.cancelled) {
            let _ = fs::remove_file(target);
            return Err(error);
        }
        if self.is_stopped() {
            let _ = fs::remove_file(target);
            return Err("The download was cancelled.".into());
        }
        let actual = sha256_of(target).map_err(|error| {
            let _ = fs::remove_file(target);
            io_in_words(&error)
        })?;
        if actual != release.sha256 {
            let _ = fs::remove_file(target);
            return Err("The download doesn't match the file GitHub published. Try again later.".into());
        }
        Ok(())
    }

    fn remove_other_installers(&self, keep: &[PathBuf]) {
        if fs::create_dir_all(&self.updates_dir).is_err() {
            return;
        }
        let kept_names: Vec<String> =
            keep.iter().filter_map(|path| path.file_name().map(|name| name.to_string_lossy().into_owned())).collect();
        let Ok(entries) = fs::read_dir(&self.updates_dir) else { return };
        for entry in entries.flatten() {
            let name = entry.file_name().to_string_lossy().into_owned();
            if name.starts_with(INSTALLER_PREFIX)
                && name.contains(".exe")
                && !kept_names.iter().any(|kept| name.starts_with(kept))
            {
                let _ = fs::remove_file(entry.path());
            }
        }
    }

    // -- installing --

    fn install_newest(&self, ready: Release) {
        let _working = unpoisoned(&self.working);
        let mut error = self.fetch_newest();
        let newest = unpoisoned(&self.state).ready.clone().unwrap_or(ready);
        if !error.is_empty() {
            error = format!("{error} Installing Skryb {} instead, which was already downloaded.", newest.version);
            log::warn!("{error}");
        }
        self.install_when_idle(&newest, error);
    }

    fn install_when_idle(&self, release: &Release, error: String) {
        self.set(UpdateStatus {
            state: UpdateState::Installing,
            version: release.version.clone(),
            error,
            ..UpdateStatus::default()
        });
        if !self.wait_until_idle() {
            unpoisoned(&self.state).installing = false;
            return;
        }
        let installer = self.updates_dir.join(&release.installer_name);
        let verified = installer.is_file() && sha256_of(&installer).ok().as_deref() == Some(release.sha256.as_str());
        if !verified {
            {
                let mut state = unpoisoned(&self.state);
                state.ready = None;
                state.installing = false;
            }
            self.set(UpdateStatus {
                state: UpdateState::Failed,
                version: release.version.clone(),
                error: "The downloaded update has been changed on this PC, so Skryb didn't run it. Check for updates to download it again.".into(),
                ..UpdateStatus::default()
            });
            return;
        }
        log::info!("Installing Skryb {}.", release.version);
        let log = self.updates_dir.join(format!("install-{}.log", release.version));
        if let Err(why) = self.remember_pending(&release.version, &log) {
            self.give_up(UpdateStatus {
                state: UpdateState::Failed,
                error: format!("Couldn't start the installer. {why}"),
                ..UpdateStatus::default()
            });
            return;
        }
        let mut setup = match (self.start_installer)(&installer, &log, &self.updates_dir.join(PROGRESS_FILE)) {
            Ok(setup) => setup,
            Err(why) => {
                self.give_up(UpdateStatus {
                    state: UpdateState::Failed,
                    error: format!("Couldn't start the installer. {why}"),
                    ..UpdateStatus::default()
                });
                return;
            }
        };
        if !(self.unpacks(setup.as_mut()) && self.makes_room(setup.as_mut(), &release.version)) {
            let error = self.why_it_stopped(&release.version, &log.to_string_lossy());
            self.give_up(UpdateStatus {
                state: UpdateState::Failed,
                version: release.version.clone(),
                error,
                ..UpdateStatus::default()
            });
        }
    }

    /// Returns false if the updater was disposed before dictation ended.
    fn wait_until_idle(&self) -> bool {
        while (self.is_busy)() {
            if self.is_stopped() {
                return false;
            }
            std::thread::sleep(self.idle_poll);
        }
        !self.is_stopped()
    }

    fn remember_pending(&self, version: &str, log: &Path) -> Result<(), String> {
        fs::create_dir_all(&self.updates_dir).map_err(|error| io_in_words(&error))?;
        let pending = json!({"version": version, "log": log.to_string_lossy()});
        fs::write(self.updates_dir.join(PENDING_FILE), pending.to_string()).map_err(|error| io_in_words(&error))?;
        self.note_step("copying", version);
        Ok(())
    }

    fn note_step(&self, step: &str, version: &str) {
        let note = json!({"step": step, "percent": 0, "version": version});
        let _ = fs::write(self.updates_dir.join(PROGRESS_FILE), note.to_string());
    }

    /// Wait until setup has unpacked the new version; false if setup stopped before.
    fn unpacks(&self, setup: &mut dyn RunningSetup) -> bool {
        loop {
            let ended = setup.has_exited();
            let note = self.setups_note();
            match note.get("step").and_then(Value::as_str) {
                Some("ready") => return true,
                Some("failed") => return false,
                _ if ended || self.is_stopped() => return false,
                _ => std::thread::sleep(self.setup_poll),
            }
        }
    }

    /// Close the window so it can hand over its place, then quit once no dictation is under way.
    fn makes_room(&self, setup: &mut dyn RunningSetup, version: &str) -> bool {
        loop {
            if !self.wait_until_idle() || setup.has_exited() {
                return false;
            }
            self.note_step("starting", version);
            (self.close_window)();
            if !(self.is_busy)() {
                (self.quit)();
                return true;
            }
            self.note_step("ready", version);
        }
    }

    fn give_up(&self, status: UpdateStatus) {
        for marker in [PENDING_FILE, PROGRESS_FILE] {
            let _ = fs::remove_file(self.updates_dir.join(marker));
        }
        unpoisoned(&self.state).installing = false;
        self.set(status);
    }

    fn report_unfinished_update(&self) {
        self.set(self.unless_last_did_not_come_up(self.status()));
        let marker = self.updates_dir.join(PENDING_FILE);
        if !marker.is_file() {
            return;
        }
        let pending = fs::read_to_string(&marker)
            .ok()
            .and_then(|text| serde_json::from_str::<Value>(&text).ok())
            .and_then(|value| value.as_object().cloned())
            .unwrap_or_default();
        let _ = fs::remove_file(&marker);
        let version = pending.get("version").and_then(Value::as_str).unwrap_or_default().to_owned();
        if !version.is_empty() && version == self.running_version {
            self.set(UpdateStatus { state: UpdateState::Updated, version, ..UpdateStatus::default() });
        } else if !version.is_empty() && is_newer(&version, &self.running_version) {
            let log = pending.get("log").and_then(Value::as_str).unwrap_or_default();
            let error = self.why_it_stopped(&version, log);
            self.set(UpdateStatus { state: UpdateState::Failed, version, error, ..UpdateStatus::default() });
        }
    }

    fn why_it_stopped(&self, version: &str, log: &str) -> String {
        let note = self.setups_note();
        let failed = note.get("step").and_then(Value::as_str) == Some("failed");
        if failed {
            if let Some(held) = note.get("held").and_then(Value::as_str).filter(|name| !name.is_empty()) {
                return format!(
                    "Skryb {version} didn't install because another program is using {held} in Skryb's folder. \
                     Close that program or restart your PC, then update again."
                );
            }
            if let Some(room) = note.get("room").and_then(Value::as_u64).filter(|mb| *mb > 0) {
                let drive = note.get("drive").and_then(Value::as_str).unwrap_or_default();
                return format!(
                    "Skryb {version} needs {room} MB of room on drive {drive}. Make some room there, then update again."
                );
            }
            if note.get("another").and_then(Value::as_bool) == Some(true) {
                return format!(
                    "Skryb {version} didn't install because another Skryb setup is running. \
                     Finish or close that one, then update again."
                );
            }
        }
        if (self.came_back_from)() == version {
            return self.could_not_start(version);
        }
        format!("Skryb {version} didn't finish installing. What went wrong is in {log}.")
    }

    fn could_not_start(&self, version: &str) -> String {
        format!(
            "Skryb {version} couldn't start on this PC, so you have {} again and keep it until the next version is out.",
            self.running_version
        )
    }

    fn unless_last_did_not_come_up(&self, status: UpdateStatus) -> UpdateStatus {
        let version = (self.came_back_from)();
        if version.is_empty() {
            status
        } else {
            let error = self.could_not_start(&version);
            UpdateStatus { state: UpdateState::Failed, version, error, ..UpdateStatus::default() }
        }
    }

    fn setups_note(&self) -> Map<String, Value> {
        fs::read_to_string(self.updates_dir.join(PROGRESS_FILE))
            .ok()
            .and_then(|text| serde_json::from_str::<Value>(&text).ok())
            .and_then(|value| value.as_object().cloned())
            .unwrap_or_default()
    }

    fn delete_old_logs(&self) {
        let Ok(entries) = fs::read_dir(&self.updates_dir) else { return };
        let mut logs: Vec<(SystemTime, PathBuf)> = entries
            .flatten()
            .filter_map(|entry| {
                let name = entry.file_name().to_string_lossy().into_owned();
                if name.starts_with("install-") && name.ends_with(".log") {
                    let modified = entry.metadata().ok()?.modified().ok()?;
                    Some((modified, entry.path()))
                } else {
                    None
                }
            })
            .collect();
        logs.sort_by_key(|entry| std::cmp::Reverse(entry.0));
        for (_, old) in logs.into_iter().skip(LOGS_KEPT) {
            if fs::remove_file(&old).is_err() {
                log::info!("Left {}: another program has it open.", old.display());
            }
        }
    }

    fn set(&self, status: UpdateStatus) {
        {
            let mut state = unpoisoned(&self.state);
            if state.status == status {
                return;
            }
            state.status = status.clone();
        }
        (self.on_change)(&status);
    }
}

#[cfg(test)]
mod tests {
    use std::collections::VecDeque;
    use std::sync::atomic::AtomicU32;
    use std::sync::mpsc;

    use super::*;

    struct Scratch(PathBuf);

    impl Scratch {
        fn new() -> Self {
            static NEXT: AtomicU32 = AtomicU32::new(0);
            let folder = std::env::temp_dir().join(format!(
                "skryb-update-test-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            fs::create_dir_all(&folder).unwrap();
            Self(folder)
        }
    }

    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    struct FakeSource {
        releases: Mutex<VecDeque<Result<Value, String>>>,
        downloads: Mutex<VecDeque<Result<Vec<u8>, String>>>,
        download_count: AtomicU32,
    }

    impl FakeSource {
        fn new() -> Arc<Self> {
            Arc::new(Self {
                releases: Mutex::default(),
                downloads: Mutex::default(),
                download_count: AtomicU32::new(0),
            })
        }

        fn push_release(&self, version: &str, bytes: &[u8]) {
            let hash = hash_bytes(bytes);
            let name = format!("{INSTALLER_PREFIX}{version}.exe");
            let doc = json!({
                "tag_name": format!("v{version}"),
                "assets": [{
                    "name": name,
                    "size": bytes.len(),
                    "digest": format!("sha256:{hash}"),
                    "browser_download_url": format!("https://github.com/HuzPro/Skryb/releases/download/v{version}/{name}"),
                }]
            });
            unpoisoned(&self.releases).push_back(Ok(doc));
        }

        fn push_release_error(&self, message: &str) {
            unpoisoned(&self.releases).push_back(Err(message.into()));
        }

        fn push_download(&self, result: Result<Vec<u8>, String>) {
            unpoisoned(&self.downloads).push_back(result);
        }
    }

    impl Source for FakeSource {
        fn latest(&self) -> Result<Value, String> {
            let mut queue = unpoisoned(&self.releases);
            if queue.len() > 1 {
                queue.pop_front().unwrap()
            } else {
                queue.front().cloned().unwrap_or_else(|| Err("No release configured.".into()))
            }
        }

        fn download(
            &self,
            _url: &str,
            target: &Path,
            _size: u64,
            on_progress: &(dyn Fn(u64) + Sync),
            _cancelled: &AtomicBool,
        ) -> Result<(), String> {
            self.download_count.fetch_add(1, Ordering::Relaxed);
            let next =
                unpoisoned(&self.downloads).pop_front().unwrap_or_else(|| Err("No download configured.".into()))?;
            let half = next.len() / 2;
            on_progress(half as u64);
            fs::write(target, &next).map_err(|error| error.to_string())?;
            on_progress(next.len() as u64);
            Ok(())
        }
    }

    fn hash_bytes(bytes: &[u8]) -> String {
        let scratch = Scratch::new();
        let file = scratch.0.join("sample.bin");
        fs::write(&file, bytes).unwrap();
        sha256_of(&file).unwrap()
    }

    struct FakeSetup {
        exited: Arc<AtomicBool>,
    }

    impl RunningSetup for FakeSetup {
        fn has_exited(&mut self) -> bool {
            self.exited.load(Ordering::Acquire)
        }
    }

    fn fast_updater(options: Options) -> Arc<Updater> {
        fast_updater_with_rollback(options, Box::new(String::new))
    }

    fn fast_updater_with_rollback(
        mut options: Options,
        came_back_from: Box<dyn Fn() -> String + Send + Sync>,
    ) -> Arc<Updater> {
        Arc::new(Updater {
            running_version: options.running_version,
            updates_dir: options.updates_dir,
            source: options.source,
            enabled: options.enabled,
            is_busy: options.is_busy,
            close_window: options.close_window,
            quit: options.quit,
            on_change: options.on_change,
            offer: options.offer,
            came_back_from,
            start_installer: options.start_installer.take().unwrap_or_else(|| Box::new(run_installer)),
            check_every: Duration::from_secs(3600),
            idle_poll: Duration::from_millis(5),
            setup_poll: Duration::from_millis(5),
            state: Mutex::new(State {
                status: UpdateStatus::default(),
                ready: None,
                offered: String::new(),
                installing: false,
            }),
            working: Mutex::new(()),
            wake: Mutex::default(),
            woken: Condvar::new(),
            cancelled: AtomicBool::new(false),
        })
    }

    fn base_options(dir: &Path, source: Arc<dyn Source>) -> Options {
        Options {
            running_version: "0.1.0".into(),
            updates_dir: dir.to_path_buf(),
            source,
            enabled: Box::new(|| true),
            is_busy: Box::new(|| false),
            close_window: Box::new(|| {}),
            quit: Box::new(|| {}),
            on_change: Box::new(|_| {}),
            offer: Box::new(|_| {}),
            start_installer: None,
        }
    }

    fn wait_until(predicate: impl Fn() -> bool) {
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        while !predicate() {
            assert!(std::time::Instant::now() < deadline, "timed out waiting for condition");
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    #[test]
    fn a_download_that_does_not_match_its_digest_is_deleted_and_never_offered() {
        let scratch = Scratch::new();
        let source = FakeSource::new();
        source.push_release("0.2.0", b"expected installer bytes");
        source.push_download(Ok(b"tampered installer bytes".to_vec()));
        let offered = Arc::new(Mutex::new(Vec::<String>::new()));
        let mut options = base_options(&scratch.0, source);
        let offered_in = Arc::clone(&offered);
        options.offer = Box::new(move |version| unpoisoned(&offered_in).push(version.to_owned()));
        let updater = fast_updater(options);

        updater.check_once();

        assert_eq!(updater.status().state, UpdateState::Failed);
        assert!(updater.status().error.contains("doesn't match"));
        assert_eq!(updater.offered_version(), None);
        assert!(unpoisoned(&offered).is_empty());
        assert!(!scratch.0.join("Skryb-Setup-0.2.0.exe").exists());
    }

    #[test]
    fn an_update_is_offered_once_and_reused_without_downloading_again() {
        let scratch = Scratch::new();
        let source = FakeSource::new();
        source.push_release("0.2.0", b"installer-0.2.0");
        source.push_download(Ok(b"installer-0.2.0".to_vec()));
        let offered = Arc::new(Mutex::new(Vec::<String>::new()));
        let seen_states = Arc::new(Mutex::new(Vec::<UpdateState>::new()));
        let mut options = base_options(&scratch.0, Arc::clone(&source) as Arc<dyn Source>);
        let (offered_in, states_in) = (Arc::clone(&offered), Arc::clone(&seen_states));
        options.offer = Box::new(move |version| unpoisoned(&offered_in).push(version.to_owned()));
        options.on_change = Box::new(move |status| unpoisoned(&states_in).push(status.state));
        let updater = fast_updater(options);

        updater.check_once();
        updater.check_once();

        assert_eq!(updater.status().state, UpdateState::Ready);
        assert_eq!(updater.offered_version().as_deref(), Some("0.2.0"));
        assert_eq!(*unpoisoned(&offered), ["0.2.0"]);
        assert_eq!(source.download_count.load(Ordering::Relaxed), 1);
        assert!(unpoisoned(&seen_states).contains(&UpdateState::Downloading));
    }

    #[test]
    fn a_newer_release_appearing_between_offer_and_install_is_fetched_and_installed() {
        let scratch = Scratch::new();
        let source = FakeSource::new();
        source.push_release("0.2.0", b"installer-0.2.0");
        source.push_download(Ok(b"installer-0.2.0".to_vec()));
        source.push_release("0.3.0", b"installer-0.3.0");
        source.push_download(Ok(b"installer-0.3.0".to_vec()));

        let ran = Arc::new(Mutex::new(PathBuf::new()));
        let quit_called = Arc::new(AtomicBool::new(false));
        let mut options = base_options(&scratch.0, source);
        let ran_in = Arc::clone(&ran);
        options.start_installer = Some(Box::new(move |installer, _log, progress| {
            *unpoisoned(&ran_in) = installer.to_path_buf();
            fs::write(progress, r#"{"step":"ready","percent":100,"version":"0.3.0"}"#).unwrap();
            Ok(Box::new(FakeSetup { exited: Arc::new(AtomicBool::new(false)) }))
        }));
        let quit_in = Arc::clone(&quit_called);
        options.quit = Box::new(move || quit_in.store(true, Ordering::Release));
        let updater = fast_updater(options);

        updater.check_once();
        assert_eq!(updater.offered_version().as_deref(), Some("0.2.0"));
        assert!(scratch.0.join("Skryb-Setup-0.2.0.exe").is_file());

        updater.install();
        wait_until(|| quit_called.load(Ordering::Acquire));

        assert_eq!(*unpoisoned(&ran), scratch.0.join("Skryb-Setup-0.3.0.exe"));
        assert!(!scratch.0.join("Skryb-Setup-0.2.0.exe").exists());
        let pending: Value = serde_json::from_str(&fs::read_to_string(scratch.0.join(PENDING_FILE)).unwrap()).unwrap();
        assert_eq!(pending["version"], "0.3.0");
    }

    #[test]
    fn when_the_newer_download_fails_on_install_the_already_downloaded_version_installs_instead() {
        let scratch = Scratch::new();
        let source = FakeSource::new();
        source.push_release("0.2.0", b"installer-0.2.0");
        source.push_download(Ok(b"installer-0.2.0".to_vec()));
        source.push_release("0.3.0", b"installer-0.3.0");
        source.push_download(Err("The connection dropped.".into()));

        let ran = Arc::new(Mutex::new(PathBuf::new()));
        let quit_called = Arc::new(AtomicBool::new(false));
        let mut options = base_options(&scratch.0, source);
        let ran_in = Arc::clone(&ran);
        options.start_installer = Some(Box::new(move |installer, _log, progress| {
            *unpoisoned(&ran_in) = installer.to_path_buf();
            fs::write(progress, r#"{"step":"ready","percent":100,"version":"0.2.0"}"#).unwrap();
            Ok(Box::new(FakeSetup { exited: Arc::new(AtomicBool::new(false)) }))
        }));
        let quit_in = Arc::clone(&quit_called);
        options.quit = Box::new(move || quit_in.store(true, Ordering::Release));
        let updater = fast_updater(options);

        updater.check_once();
        updater.install();
        wait_until(|| quit_called.load(Ordering::Acquire));

        assert_eq!(*unpoisoned(&ran), scratch.0.join("Skryb-Setup-0.2.0.exe"));
        assert_eq!(updater.status().state, UpdateState::Installing);
        assert_eq!(updater.status().version, "0.2.0");
        assert!(updater.status().error.contains("Installing Skryb 0.2.0 instead"));
    }

    #[test]
    fn install_waits_for_an_ongoing_dictation_before_starting_setup_and_before_quitting() {
        let scratch = Scratch::new();
        let source = FakeSource::new();
        source.push_release("0.2.0", b"installer-0.2.0");
        source.push_download(Ok(b"installer-0.2.0".to_vec()));
        source.push_release("0.2.0", b"installer-0.2.0");

        let busy = Arc::new(AtomicBool::new(true));
        let (setup_started_tx, setup_started_rx) = mpsc::channel();
        let closed_windows = Arc::new(AtomicU32::new(0));
        let quit_called = Arc::new(AtomicBool::new(false));

        let mut options = base_options(&scratch.0, source);
        let busy_in = Arc::clone(&busy);
        options.is_busy = Box::new(move || busy_in.load(Ordering::Acquire));
        options.start_installer = Some(Box::new(move |_installer, _log, progress| {
            let _ = setup_started_tx.send(());
            fs::write(progress, r#"{"step":"ready","percent":100,"version":"0.2.0"}"#).unwrap();
            Ok(Box::new(FakeSetup { exited: Arc::new(AtomicBool::new(false)) }))
        }));
        // Simulate a dictation beginning right as the window closes on the first try.
        let (busy_during_close, closed_in) = (Arc::clone(&busy), Arc::clone(&closed_windows));
        options.close_window = Box::new(move || {
            if closed_in.fetch_add(1, Ordering::AcqRel) == 0 {
                busy_during_close.store(true, Ordering::Release);
            }
        });
        let quit_in = Arc::clone(&quit_called);
        options.quit = Box::new(move || quit_in.store(true, Ordering::Release));
        let updater = fast_updater(options);

        updater.check_once();
        updater.install();

        // Setup must not launch while dictating.
        assert!(setup_started_rx.recv_timeout(Duration::from_millis(40)).is_err());

        // Dictation ends: setup starts, reports ready, close_window triggers a second dictation.
        busy.store(false, Ordering::Release);
        setup_started_rx.recv_timeout(Duration::from_secs(2)).unwrap();
        wait_until(|| closed_windows.load(Ordering::Acquire) == 1);
        std::thread::sleep(Duration::from_millis(30));
        assert!(!quit_called.load(Ordering::Acquire));

        // Second dictation ends: window closes again and Skryb quits.
        busy.store(false, Ordering::Release);
        wait_until(|| quit_called.load(Ordering::Acquire));
        assert_eq!(closed_windows.load(Ordering::Acquire), 2);
    }

    #[test]
    fn a_tampered_file_on_disk_is_refused_at_install_time() {
        let scratch = Scratch::new();
        let source = FakeSource::new();
        source.push_release("0.2.0", b"installer-0.2.0");
        source.push_download(Ok(b"installer-0.2.0".to_vec()));
        source.push_release("0.2.0", b"installer-0.2.0");

        let started = Arc::new(AtomicBool::new(false));
        let mut options = base_options(&scratch.0, source);
        let started_in = Arc::clone(&started);
        options.start_installer = Some(Box::new(move |_, _, _| {
            started_in.store(true, Ordering::Release);
            Ok(Box::new(FakeSetup { exited: Arc::new(AtomicBool::new(false)) }))
        }));
        let updater = fast_updater(options);

        updater.check_once();
        fs::write(scratch.0.join("Skryb-Setup-0.2.0.exe"), b"changed after download").unwrap();
        updater.install();
        wait_until(|| updater.status().state == UpdateState::Failed);

        assert!(!started.load(Ordering::Acquire));
        assert_eq!(updater.offered_version(), None);
        assert!(updater.status().error.contains("changed on this PC"));
    }

    #[test]
    fn restarting_after_an_update_reports_updated_or_why_it_failed() {
        let scratch = Scratch::new();
        fs::write(scratch.0.join(PENDING_FILE), r#"{"version":"0.2.0","log":"C:\\u\\install-0.2.0.log"}"#).unwrap();
        let mut options = base_options(&scratch.0, FakeSource::new());
        options.running_version = "0.2.0".into();
        let updater = fast_updater(options);
        updater.report_unfinished_update();
        assert_eq!(updater.status().state, UpdateState::Updated);
        assert_eq!(updater.status().version, "0.2.0");
        assert!(!scratch.0.join(PENDING_FILE).exists());

        // Failed with a held file reported in install-progress.json.
        fs::write(scratch.0.join(PENDING_FILE), r#"{"version":"0.3.0","log":"C:\\u\\install-0.3.0.log"}"#).unwrap();
        fs::write(
            scratch.0.join(PROGRESS_FILE),
            r#"{"step":"failed","percent":0,"version":"0.3.0","held":"qasr.dll","log":"C:\\u\\install-0.3.0.log"}"#,
        )
        .unwrap();
        let mut options = base_options(&scratch.0, FakeSource::new());
        options.running_version = "0.2.0".into();
        let updater = fast_updater(options);
        updater.report_unfinished_update();
        assert_eq!(updater.status().state, UpdateState::Failed);
        assert_eq!(updater.status().version, "0.3.0");
        assert!(updater.status().error.contains("qasr.dll"));

        // Failed without a progress reason falls back to naming the log file.
        fs::write(scratch.0.join(PENDING_FILE), r#"{"version":"0.3.0","log":"C:\\u\\install-0.3.0.log"}"#).unwrap();
        let _ = fs::remove_file(scratch.0.join(PROGRESS_FILE));
        let mut options = base_options(&scratch.0, FakeSource::new());
        options.running_version = "0.2.0".into();
        let updater = fast_updater(options);
        updater.report_unfinished_update();
        assert_eq!(updater.status().state, UpdateState::Failed);
        assert!(updater.status().error.contains(r"C:\u\install-0.3.0.log"));
    }

    #[test]
    fn manual_check_runs_even_when_automatic_checks_are_off() {
        let scratch = Scratch::new();
        let source = FakeSource::new();
        source.push_release_error("No internet connection.");
        let mut options = base_options(&scratch.0, source);
        options.enabled = Box::new(|| false);
        let updater = fast_updater(options);

        updater.start_after(Duration::from_millis(5));
        wait_until(|| updater.status().state == UpdateState::Off);

        updater.check_now();
        wait_until(|| updater.status().state == UpdateState::Failed);
        assert!(updater.status().error.contains("No internet connection."));
        updater.dispose();
    }

    #[test]
    fn fresh_window_file_is_restored_and_missing_one_is_not() {
        let scratch = Scratch::new();
        let updater = fast_updater(base_options(&scratch.0, FakeSource::new()));
        assert!(!updater.window_to_restore());
        fs::write(scratch.0.join(WINDOW_FILE), "{}").unwrap();
        assert!(updater.window_to_restore());
    }

    #[test]
    fn version_that_did_not_come_up_is_suppressed_until_a_newer_release() {
        let scratch = Scratch::new();
        let source = FakeSource::new();
        let v2_bytes = b"installer-0.2.0";
        let v21_bytes = b"installer-0.2.1";
        source.push_release("0.2.0", v2_bytes);
        source.push_download(Ok(v21_bytes.to_vec()));

        let offers = Arc::new(Mutex::new(Vec::<String>::new()));
        let offers_in = Arc::clone(&offers);
        let mut options = base_options(&scratch.0, Arc::clone(&source) as Arc<dyn Source>);
        options.offer = Box::new(move |version| unpoisoned(&offers_in).push(version.to_owned()));
        let updater = fast_updater_with_rollback(options, Box::new(|| "0.2.0".to_owned()));

        updater.report_unfinished_update();
        let failed = updater.status();
        assert_eq!(failed.state, UpdateState::Failed);
        assert_eq!(failed.version, "0.2.0");
        assert!(failed.error.starts_with("Skryb 0.2.0 couldn't start on this PC"));

        // Repeated checks while 0.2.0 is still latest never download or re-offer it.
        updater.check_once();
        updater.check_once();
        assert_eq!(updater.status(), failed);
        assert_eq!(source.download_count.load(Ordering::Relaxed), 0);
        assert!(unpoisoned(&offers).is_empty());

        // Once 0.2.1 releases, it is downloaded and offered normally.
        unpoisoned(&source.releases).clear();
        source.push_release("0.2.1", v21_bytes);
        updater.check_once();
        assert_eq!(updater.status().state, UpdateState::Ready);
        assert_eq!(updater.status().version, "0.2.1");
        assert_eq!(*unpoisoned(&offers), ["0.2.1"]);
    }
}
