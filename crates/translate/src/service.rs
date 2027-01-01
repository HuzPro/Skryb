//! Show English service: LRU cache, async meeting worker, device selection and failure cooldown.

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Sender};
use std::sync::{Arc, Mutex, OnceLock};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::api::MAX_TEXT_CHARS;
use crate::install::{self, FileDownloader, INSTALL_JOB_ID, InstallJob, WebDownloader};
use crate::llama_server::{
    Device, Endpoint, ListedDevice, LlamaServer, REQUEST_TIMEOUT, Server, ServerError, ServerLaunch, chat,
    list_devices, while_reading,
};
use crate::models::{HardwareProfile, TranslationPath, format_size_mb, path_for};
use crate::translator::{TranslateError, Translation, Translator, has_arabic};
use crate::unpoisoned;
use crate::words::{collapse_whitespace, split_words};

const CACHED_LINES: usize = 512;
const SECONDS_BETWEEN_STARTS: Duration = Duration::from_secs(60);

/// Callback delivered with the finished translation on the background translation thread.
pub type Done = Box<dyn FnOnce(Translation) + Send + 'static>;
/// Device-listing hook mirroring `llama-server --list-devices`.
pub type ListDevices =
    Arc<dyn Fn(&Path, &BTreeMap<String, String>) -> Result<Vec<ListedDevice>, ServerError> + Send + Sync>;
/// Factory creating the managed [`Server`] instance.
pub type MakeServer =
    Box<dyn FnOnce(Box<dyn Fn() -> Result<ServerLaunch, ServerError> + Send + Sync>, PathBuf) -> Box<dyn Server>>;
type HardwareFn = Arc<dyn Fn() -> HardwareProfile + Send + Sync>;
type PathResolver = Arc<dyn Fn(&HardwareProfile) -> TranslationPath + Send + Sync>;
type MakeDownloader = Arc<dyn Fn() -> Result<Arc<dyn FileDownloader>, ServerError> + Send + Sync>;
type ClockFn = Arc<dyn Fn() -> Duration + Send + Sync>;

/// Minimal download-manager interface used by [`TranslationService`].
pub trait Downloads: Send + Sync {
    fn enqueue(&self, job: InstallJob);
    fn others_to_come(&self, job_id: &str) -> u64;
}

/// Core status fields returned by `TranslationService::view`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TranslationView {
    pub name: String,
    pub label: String,
    pub description: String,
    pub display_size: String,
    pub installed: bool,
    pub device: Option<String>,
    pub device_name: Option<String>,
    pub error: Option<String>,
}

/// Full `GET /api/translation` JSON payload.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct TranslationStatus {
    #[serde(flatten)]
    pub view: TranslationView,
    pub download: Value,
}

enum WorkerMsg {
    Line(String, Done),
    Shutdown,
}

struct Worker {
    tx: Sender<WorkerMsg>,
    handle: Option<JoinHandle<()>>,
}

struct LruCache {
    capacity: usize,
    entries: HashMap<String, Translation>,
    order: VecDeque<String>,
}

impl LruCache {
    fn new(capacity: usize) -> Self {
        Self { capacity, entries: HashMap::with_capacity(capacity), order: VecDeque::with_capacity(capacity) }
    }

    fn get(&mut self, key: &str) -> Option<Translation> {
        let value = self.entries.get(key)?.clone();
        if let Some(pos) = self.order.iter().position(|existing| existing == key) {
            self.order.remove(pos);
            self.order.push_back(key.to_owned());
        }
        Some(value)
    }

    fn insert(&mut self, key: String, value: Translation) {
        if self.entries.contains_key(&key) {
            if let Some(pos) = self.order.iter().position(|existing| existing == &key) {
                self.order.remove(pos);
            }
        } else if self.entries.len() >= self.capacity
            && let Some(oldest) = self.order.pop_front()
        {
            self.entries.remove(&oldest);
        }
        self.order.push_back(key.clone());
        self.entries.insert(key, value);
    }
}

#[derive(Default)]
struct ServiceState {
    device: Option<Device>,
    failure: String,
    next_start: Duration,
}

struct Shared {
    models_dir: PathBuf,
    hardware: HardwareFn,
    path_resolver: PathResolver,
    downloads: Arc<dyn Downloads>,
    make_downloader: MakeDownloader,
    devices: ListDevices,
    now: ClockFn,
    path_cache: OnceLock<TranslationPath>,
    state: Mutex<ServiceState>,
    cache: Mutex<LruCache>,
}

impl Shared {
    fn path(&self) -> &TranslationPath {
        self.path_cache.get_or_init(|| (self.path_resolver)(&(self.hardware)()))
    }

    fn installed(&self) -> bool {
        install::installed(&self.models_dir, self.path())
    }

    fn launch(&self) -> Result<ServerLaunch, ServerError> {
        let path = self.path();
        let runtime = install::runtime_exe(&self.models_dir, path);
        let env = env_for_path(path.name.as_ref());
        let model = install::model_file(&self.models_dir, &path.model);
        let (device_flags, device) = while_reading(&model, || self.device_for(path, &runtime, &env))?;
        let suffix = if device.name.is_empty() { String::new() } else { format!(" ({})", device.name) };
        log::info!("Translation runs {} on the {}{suffix}.", path.model.label, device.kind);
        unpoisoned(&self.state).device = Some(device);
        let mut flags: Vec<String> = path.flags.iter().map(|flag| (*flag).to_owned()).collect();
        flags.extend(device_flags);
        Ok(ServerLaunch { runtime, model, flags, env })
    }

    fn device_for(
        &self,
        path: &TranslationPath,
        runtime: &Path,
        env: &BTreeMap<String, String>,
    ) -> Result<(Vec<String>, Device), ServerError> {
        if path.name == "cpu" {
            return Ok((Vec::new(), Device { kind: "CPU".into(), name: String::new() }));
        }
        let listed = (self.devices)(runtime, env)?;
        if path.name == "openvino" {
            let npu = listed.iter().find(|device| device.name.contains("GGML_OPENVINO_DEVICE=NPU"));
            let Some(npu) = npu else {
                return Err(ServerError("Skryb couldn't find an NPU to translate on.".into()));
            };
            let display = npu.name.split_once(" - ").map_or(npu.name.as_str(), |(_, after)| after).trim().to_owned();
            return Ok((vec!["--device".into(), npu.id.clone()], Device { kind: "NPU".into(), name: display }));
        }
        if listed.is_empty() {
            let maker = match path.name.as_ref() {
                "vulkan" => "AMD",
                "cuda" => "NVIDIA",
                other => other,
            };
            return Err(ServerError(format!("Skryb couldn't find an {maker} graphics card to translate on.")));
        }
        // Prefer the discrete card Skryb probed over an integrated GPU that may claim more shared memory.
        let card = (self.hardware)().device_name;
        let best = listed
            .iter()
            .reduce(|best, candidate| {
                let best_key = (best.name == card, best.mib);
                let cand_key = (candidate.name == card, candidate.mib);
                if cand_key > best_key { candidate } else { best }
            })
            .expect("listed is non-empty");
        Ok((vec!["--device".into(), best.id.clone()], Device { kind: "GPU".into(), name: best.name.clone() }))
    }
}

struct CoreService {
    shared: Arc<Shared>,
    server: Box<dyn Server>,
    disposed: std::sync::atomic::AtomicBool,
}

impl CoreService {
    fn annotate(&self, line: &str) -> Result<Translation, TranslateError> {
        if !has_arabic(line) {
            return Ok(Translation {
                english: collapse_whitespace(line),
                words: split_words(line).map(|word| (word.to_owned(), word.to_owned())).collect(),
            });
        }
        let normalized = collapse_whitespace(line);
        if let Some(cached) = unpoisoned(&self.shared.cache).get(&normalized) {
            return Ok(cached);
        }
        let translator = Translator::new(|prompt, max_tokens, grammar| self.complete(prompt, max_tokens, grammar));
        let result = translator.annotate(&normalized)?;
        unpoisoned(&self.shared.cache).insert(normalized, result.clone());
        Ok(result)
    }

    /// The running server, started first if it has to be. One that fails is left alone for a while.
    fn endpoint(&self) -> Result<Endpoint, ServerError> {
        if self.disposed.load(std::sync::atomic::Ordering::Acquire) {
            return Err(ServerError("Translation has stopped.".into()));
        }
        if !self.shared.installed() {
            return Err(ServerError(
                "The translation model isn't downloaded yet. Turn on Show English to download it.".into(),
            ));
        }
        {
            let state = unpoisoned(&self.shared.state);
            if !state.failure.is_empty() && (self.shared.now)() < state.next_start {
                return Err(ServerError(state.failure.clone()));
            }
        }
        let started = self.server.endpoint();
        let mut state = unpoisoned(&self.shared.state);
        match &started {
            Ok(_) => state.failure.clear(),
            Err(error) => {
                state.failure = error.0.clone();
                state.next_start = (self.shared.now)() + SECONDS_BETWEEN_STARTS;
            }
        }
        started
    }

    fn complete(&self, prompt: &str, max_tokens: usize, grammar: Option<&str>) -> Result<String, ServerError> {
        let endpoint = self.endpoint()?;
        let options: BTreeMap<String, String> =
            self.shared.path().model.chat_options.iter().map(|(k, v)| ((*k).to_owned(), (*v).to_owned())).collect();
        chat(&endpoint, prompt, max_tokens, grammar, REQUEST_TIMEOUT, Some(&options))
    }
}

/// Manages local Arabic-to-English translation, installation, caching and async meeting annotation.
pub struct TranslationService {
    core: Arc<CoreService>,
    worker: Mutex<Option<Worker>>,
}

/// Builder for [`TranslationService`] allowing dependency injection in tests.
pub struct TranslationServiceBuilder {
    models_dir: PathBuf,
    log_path: PathBuf,
    hardware: HardwareFn,
    downloads: Arc<dyn Downloads>,
    make_downloader: Option<MakeDownloader>,
    devices: Option<ListDevices>,
    make_server: Option<MakeServer>,
    path_resolver: Option<PathResolver>,
    now: Option<ClockFn>,
}

impl TranslationServiceBuilder {
    pub fn with_downloader(
        mut self,
        make_downloader: impl Fn() -> Result<Arc<dyn FileDownloader>, ServerError> + Send + Sync + 'static,
    ) -> Self {
        self.make_downloader = Some(Arc::new(make_downloader));
        self
    }

    pub fn with_devices(mut self, devices: ListDevices) -> Self {
        self.devices = Some(devices);
        self
    }

    pub fn with_server(mut self, make_server: MakeServer) -> Self {
        self.make_server = Some(make_server);
        self
    }

    pub fn with_path_resolver(
        mut self,
        resolver: impl Fn(&HardwareProfile) -> TranslationPath + Send + Sync + 'static,
    ) -> Self {
        self.path_resolver = Some(Arc::new(resolver));
        self
    }

    pub fn with_clock(mut self, now: impl Fn() -> Duration + Send + Sync + 'static) -> Self {
        self.now = Some(Arc::new(now));
        self
    }

    pub fn build(self) -> TranslationService {
        let origin = Instant::now();
        let shared = Arc::new(Shared {
            models_dir: self.models_dir,
            hardware: self.hardware,
            path_resolver: self.path_resolver.unwrap_or_else(|| Arc::new(|hw| path_for(hw).clone())),
            downloads: self.downloads,
            make_downloader: self.make_downloader.unwrap_or_else(|| {
                Arc::new(|| {
                    WebDownloader::new("skryb")
                        .map(|dl| Arc::new(dl) as Arc<dyn FileDownloader>)
                        .map_err(|error| ServerError(error.to_string()))
                })
            }),
            devices: self.devices.unwrap_or_else(|| Arc::new(list_devices)),
            now: self.now.unwrap_or_else(|| Arc::new(move || origin.elapsed())),
            path_cache: OnceLock::new(),
            state: Mutex::default(),
            cache: Mutex::new(LruCache::new(CACHED_LINES)),
        });
        let for_launch = Arc::clone(&shared);
        let launch_fn: Box<dyn Fn() -> Result<ServerLaunch, ServerError> + Send + Sync> =
            Box::new(move || for_launch.launch());
        let server = match self.make_server {
            Some(make) => make(launch_fn, self.log_path),
            None => Box::new(LlamaServer::new(launch_fn, self.log_path)),
        };
        TranslationService {
            core: Arc::new(CoreService { shared, server, disposed: std::sync::atomic::AtomicBool::new(false) }),
            worker: Mutex::default(),
        }
    }
}

impl TranslationService {
    /// Start configuring a [`TranslationService`].
    pub fn builder(
        models_dir: PathBuf,
        log_path: PathBuf,
        hardware: impl Fn() -> HardwareProfile + Send + Sync + 'static,
        downloads: Arc<dyn Downloads>,
    ) -> TranslationServiceBuilder {
        TranslationServiceBuilder {
            models_dir,
            log_path,
            hardware: Arc::new(hardware),
            downloads,
            make_downloader: None,
            devices: None,
            make_server: None,
            path_resolver: None,
            now: None,
        }
    }

    /// Construct a [`TranslationService`] with default downloader, device listing and server.
    pub fn new(
        models_dir: PathBuf,
        log_path: PathBuf,
        hardware: impl Fn() -> HardwareProfile + Send + Sync + 'static,
        downloads: Arc<dyn Downloads>,
    ) -> Self {
        Self::builder(models_dir, log_path, hardware, downloads).build()
    }

    /// Cached translation path selected for this machine's hardware.
    pub fn path(&self) -> &TranslationPath {
        self.core.shared.path()
    }

    /// Return true when both runtime and model for this machine's path are on disk.
    pub fn installed(&self) -> bool {
        self.core.shared.installed()
    }

    /// Enqueue missing runtime and model files, clearing any previous startup error.
    pub fn install(&self) {
        unpoisoned(&self.core.shared.state).failure.clear();
        if self.installed() {
            return;
        }
        let downloader = match (self.core.shared.make_downloader)() {
            Ok(downloader) => downloader,
            Err(error) => {
                log::warn!("Couldn't start translation download: {error}");
                unpoisoned(&self.core.shared.state).failure = error.0;
                return;
            }
        };
        let downloads = Arc::clone(&self.core.shared.downloads);
        let job = InstallJob::new(
            self.core.shared.models_dir.clone(),
            self.path().clone(),
            downloader,
            Arc::new(move || downloads.others_to_come(INSTALL_JOB_ID)),
        );
        self.core.shared.downloads.enqueue(job);
    }

    /// Fetch an updated llama.cpp build if the model was already installed, and remove older builds.
    pub fn catch_up(&self) {
        let path = self.path();
        if install::model_installed(&self.core.shared.models_dir, &path.model) {
            self.install();
        }
        install::delete_other_builds(&self.core.shared.models_dir, path);
    }

    /// Start the translation server in the background, so that the first line doesn't wait for it.
    pub fn warm_up(&self) {
        if !self.installed() {
            return;
        }
        let core = Arc::clone(&self.core);
        let warm = move || {
            if let Err(error) = core.endpoint() {
                log::warn!("Translation didn't start ahead of its first line: {error}");
            }
        };
        let _ = std::thread::Builder::new().name("translation-warm".into()).spawn(warm);
    }

    /// Translate and gloss one line synchronously, using the 512-entry LRU cache.
    pub fn annotate(&self, line: &str) -> Result<Translation, TranslateError> {
        self.core.annotate(line)
    }

    /// Translate multi-line text synchronously: `Some(Translation)` per Arabic line, `None` for the rest.
    pub fn translate_text(&self, text: &str) -> Result<Vec<Option<Translation>>, TranslateError> {
        if text.chars().count() > MAX_TEXT_CHARS {
            return Err(TranslateError::TooLong);
        }
        let mut lines = Vec::new();
        for line in text.split('\n') {
            if has_arabic(line) {
                lines.push(Some(self.annotate(line)?));
            } else {
                lines.push(None);
            }
        }
        Ok(lines)
    }

    /// Queue `line` for FIFO annotation on the background `"translation"` thread, invoking `done` on success.
    pub fn submit(&self, line: impl Into<String>, done: Done) {
        if self.core.disposed.load(std::sync::atomic::Ordering::Acquire) {
            return;
        }
        let tx = {
            let mut slot = unpoisoned(&self.worker);
            if self.core.disposed.load(std::sync::atomic::Ordering::Acquire) {
                return;
            }
            if slot.is_none() {
                let (tx, rx) = mpsc::channel::<WorkerMsg>();
                let core = Arc::clone(&self.core);
                let handle =
                    std::thread::Builder::new().name("translation".into()).spawn(move || work_loop(core, rx)).ok();
                *slot = Some(Worker { tx, handle });
            }
            slot.as_ref().expect("worker initialized").tx.clone()
        };
        let _ = tx.send(WorkerMsg::Line(line.into(), done));
    }

    /// Current service status fields without the download-manager slot.
    pub fn view(&self) -> TranslationView {
        let path = self.path();
        let missing = install::missing_bytes(&self.core.shared.models_dir, path);
        let size_mb = (missing as f64 / 1e6).round_ties_even() as u64;
        let state = unpoisoned(&self.core.shared.state);
        TranslationView {
            name: INSTALL_JOB_ID.to_owned(),
            label: path.model.label.clone().into_owned(),
            description: path.model.description.clone().into_owned(),
            display_size: format_size_mb(size_mb),
            installed: self.installed(),
            device: state.device.as_ref().map(|device| device.kind.clone()),
            device_name: state
                .device
                .as_ref()
                .and_then(|device| (!device.name.is_empty()).then(|| device.name.clone())),
            error: (!state.failure.is_empty()).then(|| state.failure.clone()),
        }
    }

    /// Full `GET /api/translation` status payload combining [`Self::view`] and `download`.
    pub fn status(&self, download: Value) -> TranslationStatus {
        TranslationStatus { view: self.view(), download }
    }

    /// Stop the running server process and background worker thread.
    pub fn dispose(&self) {
        self.core.disposed.store(true, std::sync::atomic::Ordering::Release);
        self.core.server.stop();
        let worker = unpoisoned(&self.worker).take();
        if let Some(mut worker) = worker {
            let _ = worker.tx.send(WorkerMsg::Shutdown);
            if let Some(handle) = worker.handle.take() {
                let _ = handle.join();
            }
        }
        self.core.server.stop();
    }
}

impl Drop for TranslationService {
    fn drop(&mut self) {
        self.dispose();
    }
}

fn work_loop(core: Arc<CoreService>, rx: mpsc::Receiver<WorkerMsg>) {
    while let Ok(msg) = rx.recv() {
        if core.disposed.load(std::sync::atomic::Ordering::Acquire) {
            return;
        }
        let WorkerMsg::Line(line, done) = msg else { return };
        let annotated = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| core.annotate(&line)));
        match annotated {
            Ok(Ok(translation)) => {
                if core.disposed.load(std::sync::atomic::Ordering::Acquire) {
                    return;
                }
                if let Err(panic) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| done(translation))) {
                    let detail = panic
                        .downcast_ref::<&str>()
                        .copied()
                        .or_else(|| panic.downcast_ref::<String>().map(String::as_str))
                        .unwrap_or("unknown panic");
                    log::error!("A line was left without English: {detail}");
                }
            }
            Ok(Err(error)) => {
                log::warn!("A line was left without English: {error}");
            }
            Err(panic) => {
                let detail = panic
                    .downcast_ref::<&str>()
                    .copied()
                    .or_else(|| panic.downcast_ref::<String>().map(String::as_str))
                    .unwrap_or("unknown panic");
                log::error!("A line was left without English: {detail}");
                let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| core.server.stop()));
                let mut state = unpoisoned(&core.shared.state);
                state.failure = "Translation stopped unexpectedly and will retry shortly.".to_owned();
                state.next_start = (core.shared.now)() + SECONDS_BETWEEN_STARTS;
            }
        }
    }
}

fn env_for_path(name: &str) -> BTreeMap<String, String> {
    match name {
        "openvino" => BTreeMap::from([("GGML_OPENVINO_DEVICE".into(), "NPU".into())]),
        // Older secondary Radeon drivers miscompute matrix-core products (llama.cpp #34131).
        "vulkan" => BTreeMap::from([("GGML_VK_DISABLE_COOPMAT".into(), "1".into())]),
        _ => BTreeMap::new(),
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;
    use std::fs;
    use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
    use std::sync::mpsc;

    use serde_json::json;

    use super::*;
    use crate::api::{handle_download, handle_status, handle_translate};
    use crate::install::FileDownloadPlan;
    use crate::llama_server::Endpoint;
    use crate::models::{AMD, CPU, HardwareKind, NPU, NVIDIA};
    use crate::testing::{FakeLlamaServer, Scratch};

    const LINE: &str = "زين، بنطلب عشرين كرتون تمر من المزرعة.";

    struct FakeDownloads {
        jobs: Mutex<Vec<InstallJob>>,
        others: AtomicU64,
    }

    impl FakeDownloads {
        fn new() -> Arc<Self> {
            Arc::new(Self { jobs: Mutex::default(), others: AtomicU64::new(0) })
        }
    }

    impl Downloads for FakeDownloads {
        fn enqueue(&self, job: InstallJob) {
            unpoisoned(&self.jobs).push(job);
        }

        fn others_to_come(&self, job_id: &str) -> u64 {
            assert_eq!(job_id, "translation");
            self.others.load(Ordering::Acquire)
        }
    }

    struct NoopDownloader;
    impl FileDownloader for NoopDownloader {
        fn download(
            &self,
            _plan: &FileDownloadPlan,
            _on_progress: &dyn Fn(u64),
            _stop: &dyn Fn() -> bool,
        ) -> Result<(), install::InstallError> {
            Ok(())
        }
    }

    struct MockServerState {
        starts: AtomicUsize,
        stops: AtomicUsize,
        panic_next: AtomicBool,
        launches: Mutex<Vec<ServerLaunch>>,
    }

    struct MockServer {
        launch: Box<dyn Fn() -> Result<ServerLaunch, ServerError> + Send + Sync>,
        endpoint: Endpoint,
        state: Arc<MockServerState>,
    }

    impl Server for MockServer {
        fn endpoint(&self) -> Result<Endpoint, ServerError> {
            if self.state.panic_next.swap(false, Ordering::AcqRel) {
                panic!("simulated translation server panic");
            }
            let mut launches = unpoisoned(&self.state.launches);
            if launches.is_empty() {
                self.state.starts.fetch_add(1, Ordering::AcqRel);
                launches.push((self.launch)()?);
            }
            Ok(self.endpoint.clone())
        }

        fn stop(&self) {
            self.state.stops.fetch_add(1, Ordering::AcqRel);
            unpoisoned(&self.state.launches).clear();
        }
    }

    fn small(path: &TranslationPath) -> TranslationPath {
        let mut copy = path.clone();
        copy.model.size = 4;
        copy
    }

    fn install_stand_in(models_dir: &Path, path: &TranslationPath) {
        let path = small(path);
        let runtime = install::runtime_exe(models_dir, &path);
        fs::create_dir_all(runtime.parent().unwrap()).unwrap();
        fs::write(&runtime, b"MZ").unwrap();
        let model = install::model_file(models_dir, &path.model);
        fs::create_dir_all(model.parent().unwrap()).unwrap();
        fs::write(&model, b"GGUF").unwrap();
        let refs = model.parent().unwrap().parent().unwrap().parent().unwrap().join("refs").join("main");
        fs::create_dir_all(refs.parent().unwrap()).unwrap();
        fs::write(refs, path.model.revision.as_ref()).unwrap();
    }

    fn build_service(
        dir: &Path,
        fake: &FakeLlamaServer,
        kind: HardwareKind,
        npu: Option<&str>,
        devices: Option<Arc<Mutex<Vec<ListedDevice>>>>,
        clock: Option<Arc<AtomicU64>>,
    ) -> (TranslationService, Arc<FakeDownloads>, Arc<MockServerState>) {
        let downloads = FakeDownloads::new();
        let server_state = Arc::new(MockServerState {
            starts: AtomicUsize::new(0),
            stops: AtomicUsize::new(0),
            panic_next: AtomicBool::new(false),
            launches: Mutex::default(),
        });
        let endpoint = fake.endpoint();
        let server_state_clone = Arc::clone(&server_state);
        let npu_owned = npu.map(str::to_owned);
        let listed = devices.unwrap_or_else(|| {
            Arc::new(Mutex::new(vec![
                ListedDevice { id: "Vulkan0".into(), name: "AMD Radeon RX 9060 XT".into(), mib: 16304 },
                ListedDevice { id: "Vulkan1".into(), name: "AMD Radeon(TM) Graphics".into(), mib: 12455 },
            ]))
        });
        let mut builder = TranslationService::builder(
            dir.join("models"),
            dir.join("translation-server.log"),
            move || HardwareProfile { kind, device_name: "a test device".into(), npu: npu_owned.clone() },
            Arc::clone(&downloads) as Arc<dyn Downloads>,
        )
        .with_downloader(|| Ok(Arc::new(NoopDownloader)))
        .with_devices(Arc::new(move |_runtime, _env| Ok(unpoisoned(&listed).clone())))
        .with_path_resolver(|hw| small(path_for(hw)))
        .with_server(Box::new(move |launch, _log| {
            Box::new(MockServer { launch, endpoint, state: server_state_clone })
        }));
        if let Some(clock) = clock {
            builder = builder.with_clock(move || Duration::from_secs(clock.load(Ordering::Acquire)));
        }
        (builder.build(), downloads, server_state)
    }

    #[test]
    fn each_computer_gets_its_own_build_and_model_in_service() {
        let cases = [
            (HardwareKind::Amd, None, &AMD),
            (HardwareKind::Nvidia, None, &NVIDIA),
            (HardwareKind::Cpu, Some("FD3E"), &NPU),
            (HardwareKind::Cpu, None, &CPU),
            (HardwareKind::Amd, Some("FD3E"), &AMD),
        ];
        for (kind, npu, expected) in cases {
            let dir = Scratch::new();
            let fake = FakeLlamaServer::start();
            let (service, _, _) = build_service(&dir, &fake, kind, npu, None, None);
            assert_eq!(*service.path(), small(expected));
        }
    }

    #[test]
    fn a_warm_up_starts_the_server_that_the_first_line_then_uses() {
        let dir = Scratch::new();
        let fake = FakeLlamaServer::start();
        let (service, _, state) = build_service(&dir, &fake, HardwareKind::Amd, None, None, None);
        service.warm_up();
        std::thread::sleep(Duration::from_millis(50));
        assert_eq!(state.starts.load(Ordering::Acquire), 0, "there is nothing to start yet");
        install_stand_in(&dir.join("models"), service.path());
        service.warm_up();
        let latest = Instant::now() + Duration::from_secs(5);
        while service.view().device.is_none() && Instant::now() < latest {
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(service.view().device.as_deref(), Some("GPU"));
        service.annotate("مرحبا").unwrap();
        assert_eq!(state.starts.load(Ordering::Acquire), 1);
    }

    #[test]
    fn nothing_is_downloaded_until_install_is_asked_for_and_then_only_once_installed_it_stops() {
        let dir = Scratch::new();
        let fake = FakeLlamaServer::start();
        let (service, downloads, _) = build_service(&dir, &fake, HardwareKind::Amd, None, None, None);
        assert!(unpoisoned(&downloads.jobs).is_empty() && !service.installed());
        service.install();
        assert_eq!(unpoisoned(&downloads.jobs).iter().map(|j| j.job_id).collect::<Vec<_>>(), ["translation"]);
        install_stand_in(&dir.join("models"), &AMD);
        service.install();
        assert_eq!(unpoisoned(&downloads.jobs).len(), 1);
        assert!(service.installed());
    }

    #[test]
    fn the_model_is_not_fetched_into_room_that_another_download_still_needs() {
        let dir = Scratch::new();
        let fake = FakeLlamaServer::start();
        let (service, downloads, _) = build_service(&dir, &fake, HardwareKind::Amd, None, None, None);
        let runtime = install::runtime_exe(&dir.join("models"), &AMD);
        fs::create_dir_all(runtime.parent().unwrap()).unwrap();
        fs::write(&runtime, b"MZ").unwrap();
        service.install();
        downloads.others.store(1_000_000_000_000_000_000, Ordering::Release);
        let error = unpoisoned(&downloads.jobs)[0].run(&|_, _| (), &|| false).unwrap_err();
        assert!(error.to_string().contains("once the other downloads are in"), "{error}");
    }

    #[test]
    fn after_an_update_with_another_build_only_that_is_fetched_and_then_the_old_one_goes() {
        let dir = Scratch::new();
        let models_dir = dir.join("models");
        install_stand_in(&models_dir, &AMD);
        let build = install::runtime_exe(&models_dir, &AMD).parent().unwrap().to_path_buf();
        let old = build.with_file_name("llama-b12144-rocm");
        fs::rename(&build, &old).unwrap();

        let fake = FakeLlamaServer::start();
        let (service, downloads, _) = build_service(&dir, &fake, HardwareKind::Amd, None, None, None);
        service.catch_up();
        assert_eq!(
            unpoisoned(&downloads.jobs).iter().map(InstallJob::total_bytes).collect::<Vec<_>>(),
            [AMD.runtime[0].size]
        );
        assert_eq!(service.view().display_size, "38 MB");
        assert!(old.is_dir());

        fs::create_dir_all(&build).unwrap();
        fs::copy(old.join("llama-server.exe"), build.join("llama-server.exe")).unwrap();
        service.catch_up();
        assert_eq!(unpoisoned(&downloads.jobs).len(), 1);
        assert!(service.installed());
        assert!(build.is_dir() && !old.exists());
    }

    #[test]
    fn a_start_fetches_nothing_when_the_model_was_never_downloaded() {
        let dir = Scratch::new();
        let fake = FakeLlamaServer::start();
        let (service, downloads, _) = build_service(&dir, &fake, HardwareKind::Amd, None, None, None);
        service.catch_up();
        assert!(unpoisoned(&downloads.jobs).is_empty());
    }

    #[test]
    fn a_line_before_the_model_is_downloaded_is_refused_with_a_sentence() {
        let dir = Scratch::new();
        let fake = FakeLlamaServer::start();
        let (service, _, _) = build_service(&dir, &fake, HardwareKind::Amd, None, None, None);
        let error = service.annotate(LINE).unwrap_err();
        assert!(error.to_string().contains("isn't downloaded yet"), "{error}");
    }

    #[test]
    fn the_model_loads_with_the_first_line_and_runs_on_the_largest_gpu() {
        let dir = Scratch::new();
        let fake = FakeLlamaServer::start();
        let (service, _, server) = build_service(&dir, &fake, HardwareKind::Amd, None, None, None);
        install_stand_in(&dir.join("models"), &AMD);
        assert!(unpoisoned(&server.launches).is_empty() && service.view().device.is_none());

        let result = service.annotate(LINE).unwrap();
        assert_eq!(result.english, format!("EN: {LINE}"));
        let launch = unpoisoned(&server.launches)[0].clone();
        let mut expected_flags: Vec<String> = AMD.flags.iter().map(|s| (*s).to_owned()).collect();
        expected_flags.extend(["--device".into(), "Vulkan0".into()]);
        assert_eq!(launch.flags, expected_flags);
        assert!(launch.flags.contains(&"--fit".to_owned()) && launch.flags.contains(&"off".to_owned()));
        let view = service.view();
        assert_eq!(view.device.as_deref(), Some("GPU"));
        assert_eq!(view.device_name.as_deref(), Some("AMD Radeon RX 9060 XT"));
    }

    #[test]
    fn the_model_runs_on_the_card_skryb_uses_even_when_the_processors_own_graphics_claim_more_memory() {
        let dir = Scratch::new();
        let fake = FakeLlamaServer::start();
        let listed = Arc::new(Mutex::new(vec![
            ListedDevice { id: "Vulkan0".into(), name: "AMD Radeon(TM) Graphics".into(), mib: 24300 },
            ListedDevice { id: "Vulkan1".into(), name: "a test device".into(), mib: 8176 },
        ]));
        let (service, _, server) = build_service(&dir, &fake, HardwareKind::Amd, None, Some(listed), None);
        install_stand_in(&dir.join("models"), &AMD);
        service.annotate(LINE).unwrap();
        let flags = &unpoisoned(&server.launches)[0].flags;
        assert_eq!(&flags[flags.len() - 2..], &["--device", "Vulkan1"]);
    }

    #[test]
    fn an_amd_card_never_uses_the_matrix_cores_that_a_second_older_driver_gets_wrong() {
        let dir = Scratch::new();
        let fake = FakeLlamaServer::start();
        let (service, _, server) = build_service(&dir, &fake, HardwareKind::Amd, None, None, None);
        install_stand_in(&dir.join("models"), &AMD);
        service.annotate(LINE).unwrap();
        assert_eq!(
            unpoisoned(&server.launches)[0].env,
            BTreeMap::from([("GGML_VK_DISABLE_COOPMAT".into(), "1".into())])
        );
    }

    #[test]
    fn a_gpu_build_that_finds_no_gpu_says_so_and_never_falls_back_to_the_processor() {
        let dir = Scratch::new();
        let fake = FakeLlamaServer::start();
        let empty = Arc::new(Mutex::new(Vec::new()));
        let (service, _, _) = build_service(&dir, &fake, HardwareKind::Amd, None, Some(empty), None);
        install_stand_in(&dir.join("models"), &AMD);
        let error = service.annotate(LINE).unwrap_err();
        assert!(error.to_string().contains("couldn't find an AMD graphics card"), "{error}");
        assert!(fake.requests().is_empty());
        let view = service.view();
        assert!(view.device.is_none());
        assert!(view.error.as_deref().is_some_and(|e| e.contains("couldn't find an AMD graphics card")));
    }

    #[test]
    fn a_failed_start_is_not_retried_for_every_line_until_install_is_asked_for_again() {
        let dir = Scratch::new();
        let fake = FakeLlamaServer::start();
        let empty = Arc::new(Mutex::new(Vec::new()));
        let (service, _, server) = build_service(&dir, &fake, HardwareKind::Amd, None, Some(empty), None);
        install_stand_in(&dir.join("models"), &AMD);
        for _ in 0..3 {
            let error = service.annotate(LINE).unwrap_err();
            assert!(error.to_string().contains("couldn't find an AMD graphics card"));
        }
        assert_eq!(server.starts.load(Ordering::Acquire), 1);
        service.install();
        assert!(service.view().error.is_none());
    }

    #[test]
    fn a_minute_after_a_failed_start_the_next_line_tries_again_and_gets_its_english() {
        let dir = Scratch::new();
        let fake = FakeLlamaServer::start();
        let clock = Arc::new(AtomicU64::new(5000));
        let cards = Arc::new(Mutex::new(Vec::new()));
        let (service, _, server) =
            build_service(&dir, &fake, HardwareKind::Amd, None, Some(Arc::clone(&cards)), Some(Arc::clone(&clock)));
        install_stand_in(&dir.join("models"), &AMD);
        assert!(service.annotate(LINE).is_err());

        unpoisoned(&cards).push(ListedDevice {
            id: "Vulkan0".into(),
            name: "AMD Radeon RX 9060 XT".into(),
            mib: 16304,
        });
        clock.fetch_add(59, Ordering::AcqRel);
        let error = service.annotate(LINE).unwrap_err();
        assert!(error.to_string().contains("couldn't find an AMD graphics card"));
        assert_eq!(server.starts.load(Ordering::Acquire), 1);

        clock.fetch_add(1, Ordering::AcqRel);
        assert_eq!(service.annotate(LINE).unwrap().english, format!("EN: {LINE}"));
        assert!(service.view().error.is_none());
    }

    #[test]
    fn the_npu_path_runs_only_on_an_npu_openvino_lists() {
        let dir = Scratch::new();
        let fake = FakeLlamaServer::start();
        let npu_listed = Arc::new(Mutex::new(vec![ListedDevice {
            id: "OPENVINO0".into(),
            name: "GGML_OPENVINO_DEVICE=NPU (selected) - Intel(R) AI Boost".into(),
            mib: 18000,
        }]));
        let (service, _, server) = build_service(&dir, &fake, HardwareKind::Cpu, Some("FD3E"), Some(npu_listed), None);
        install_stand_in(&dir.join("models"), &NPU);
        service.annotate(LINE).unwrap();
        let launch = &unpoisoned(&server.launches)[0];
        assert_eq!(launch.env, BTreeMap::from([("GGML_OPENVINO_DEVICE".into(), "NPU".into())]));
        assert_eq!(&launch.flags[launch.flags.len() - 2..], &["--device", "OPENVINO0"]);
        let view = service.view();
        assert_eq!(view.device.as_deref(), Some("NPU"));
        assert_eq!(view.device_name.as_deref(), Some("Intel(R) AI Boost"));
    }

    #[test]
    fn an_npu_openvino_cannot_see_is_reported_not_swapped_for_the_processor() {
        let dir = Scratch::new();
        let fake = FakeLlamaServer::start();
        let cpu_only = Arc::new(Mutex::new(vec![ListedDevice {
            id: "OPENVINO0".into(),
            name: "GGML_OPENVINO_DEVICE=CPU (selected) - Some Processor".into(),
            mib: 32000,
        }]));
        let (service, _, _) = build_service(&dir, &fake, HardwareKind::Cpu, Some("FD3E"), Some(cpu_only), None);
        install_stand_in(&dir.join("models"), &NPU);
        let error = service.annotate(LINE).unwrap_err();
        assert!(error.to_string().contains("couldn't find an NPU"), "{error}");
        assert!(fake.requests().is_empty());
    }

    #[test]
    fn the_processor_path_needs_no_device_listing() {
        let dir = Scratch::new();
        let fake = FakeLlamaServer::start();
        let empty = Arc::new(Mutex::new(Vec::new()));
        let (service, _, server) = build_service(&dir, &fake, HardwareKind::Cpu, None, Some(empty), None);
        install_stand_in(&dir.join("models"), &CPU);
        service.annotate(LINE).unwrap();
        let expected: Vec<String> = CPU.flags.iter().map(|s| (*s).to_owned()).collect();
        assert_eq!(unpoisoned(&server.launches)[0].flags, expected);
        assert_eq!(service.view().device.as_deref(), Some("CPU"));
        assert_eq!(service.view().device_name, None);
    }

    #[test]
    fn every_request_asks_the_model_not_to_think_first() {
        for (kind, path) in [(HardwareKind::Amd, &AMD), (HardwareKind::Cpu, &CPU)] {
            let dir = Scratch::new();
            let fake = FakeLlamaServer::start();
            let (service, _, _) = build_service(&dir, &fake, kind, None, None, None);
            install_stand_in(&dir.join("models"), path);
            service.annotate(LINE).unwrap();
            let requests = fake.requests();
            assert_eq!(requests.len(), 2);
            assert!(requests.iter().all(|req| req["chat_template_kwargs"] == json!({"reasoning_effort": "low"})));
        }
    }

    #[test]
    fn the_same_line_twice_asks_the_model_once_and_lru_evicts_past_512() {
        let dir = Scratch::new();
        let fake = FakeLlamaServer::start();
        let (service, _, _) = build_service(&dir, &fake, HardwareKind::Amd, None, None, None);
        install_stand_in(&dir.join("models"), &AMD);
        let first = service.annotate(LINE).unwrap();
        let second = service.annotate(&format!("  {LINE} ")).unwrap();
        assert_eq!(first, second);
        assert_eq!(fake.requests().len(), 2);

        let mut cache = LruCache::new(2);
        let tr = |s: &str| Translation { english: s.into(), words: Vec::new() };
        cache.insert("a".into(), tr("A"));
        cache.insert("b".into(), tr("B"));
        assert_eq!(cache.get("a"), Some(tr("A")));
        cache.insert("c".into(), tr("C"));
        assert_eq!(cache.get("b"), None);
        assert_eq!(cache.get("a"), Some(tr("A")));
        assert_eq!(cache.get("c"), Some(tr("C")));
    }

    #[test]
    fn meeting_lines_are_translated_in_order_on_their_own_thread() {
        let dir = Scratch::new();
        let fake = FakeLlamaServer::start();
        let (service, _, _) = build_service(&dir, &fake, HardwareKind::Amd, None, None, None);
        install_stand_in(&dir.join("models"), &AMD);

        let lines = ["وين حطيت مفاتيح المحل؟", "", "Send the photos tonight.", "وين حطيت مفاتيح المحل؟", LINE];
        let (tx, rx) = mpsc::channel();
        for line in lines {
            let tx = tx.clone();
            service.submit(
                line,
                Box::new(move |result| {
                    let thread = std::thread::current().name().unwrap_or("").to_owned();
                    let _ = tx.send((result.english, thread));
                }),
            );
        }
        let mut english = Vec::new();
        let mut threads = BTreeSet::new();
        for _ in 0..lines.len() {
            let (text, thread) = rx.recv_timeout(Duration::from_secs(10)).unwrap();
            english.push(text);
            threads.insert(thread);
        }
        assert_eq!(
            english,
            [
                format!("EN: {}", lines[0]),
                String::new(),
                "Send the photos tonight.".to_owned(),
                format!("EN: {}", lines[0]),
                format!("EN: {LINE}"),
            ]
        );
        assert_eq!(threads, BTreeSet::from(["translation".to_owned()]));
    }

    #[test]
    fn a_line_that_fails_is_left_without_english_and_the_next_still_comes() {
        let dir = Scratch::new();
        let fake = FakeLlamaServer::start();
        let broken = "وين حطيت مفاتيح المحل؟";
        fake.add_cut_short(broken);
        let (service, _, _) = build_service(&dir, &fake, HardwareKind::Amd, None, None, None);
        install_stand_in(&dir.join("models"), &AMD);

        let (tx, rx) = mpsc::channel();
        let tx1 = tx.clone();
        service.submit(
            broken,
            Box::new(move |r| {
                let _ = tx1.send(r.english);
            }),
        );
        service.submit(
            LINE,
            Box::new(move |r| {
                let _ = tx.send(r.english);
            }),
        );
        assert_eq!(rx.recv_timeout(Duration::from_secs(10)).unwrap(), format!("EN: {LINE}"));
    }

    #[test]
    fn a_callback_failure_doesnt_cost_the_next_line_its_english() {
        let dir = Scratch::new();
        let fake = FakeLlamaServer::start();
        let (service, _, _) = build_service(&dir, &fake, HardwareKind::Amd, None, None, None);
        install_stand_in(&dir.join("models"), &AMD);

        let (tx, rx) = mpsc::channel();
        service.submit(LINE, Box::new(|_| panic!("transcript.json.tmp missing")));
        service.submit(
            LINE,
            Box::new(move |r| {
                let _ = tx.send(r.english);
            }),
        );
        assert_eq!(rx.recv_timeout(Duration::from_secs(10)).unwrap(), format!("EN: {LINE}"));
    }

    #[test]
    fn history_gets_english_for_each_arabic_line_and_null_for_the_rest() {
        let dir = Scratch::new();
        let fake = FakeLlamaServer::start();
        let (service, _, _) = build_service(&dir, &fake, HardwareKind::Amd, None, None, None);
        install_stand_in(&dir.join("models"), &AMD);
        let text = [LINE, "", "Call the supplier first.", LINE, "  "].join("\n");
        let answer = handle_translate(&service, true, &json!({"text": text})).unwrap();
        let english: Vec<Option<&str>> =
            answer.lines.iter().map(|line| line.as_ref().map(|l| l.english.as_str())).collect();
        let expected_en = format!("EN: {LINE}");
        assert_eq!(english, [Some(expected_en.as_str()), None, None, Some(expected_en.as_str()), None]);
        assert_eq!(
            answer.lines[0].as_ref().unwrap().words.last(),
            Some(&("المزرعة.".to_owned(), "gloss of المزرعة.".to_owned()))
        );
    }

    #[test]
    fn an_answer_that_leaves_words_out_is_refused_without_repeating_what_was_said() {
        let dir = Scratch::new();
        let fake = FakeLlamaServer::start();
        fake.set_custom_answer(Arc::new(|_| r#"[{"w": "المزرعة", "g": "the farm"}]"#.to_owned()));
        let (service, _, _) = build_service(&dir, &fake, HardwareKind::Amd, None, None, None);
        install_stand_in(&dir.join("models"), &AMD);
        let refused = handle_translate(&service, true, &json!({"text": LINE})).unwrap_err();
        assert_eq!(refused.status, 503);
        assert_eq!(refused.error, "Couldn't translate this. Skryb couldn't read the translation model's answer.");
        assert!(!refused.error.contains("المزرعة"));
    }

    #[test]
    fn history_is_refused_english_while_off_downloading_or_given_too_much() {
        let too_long = "ز".repeat(MAX_TEXT_CHARS + 1);
        let cases = [
            (false, true, json!({"text": LINE}), 409),
            (true, false, json!({"text": LINE}), 409),
            (true, true, json!({"text": too_long}), 400),
            (true, true, json!({"text": null}), 400),
        ];
        for (enabled, is_installed, body, expected_status) in cases {
            let dir = Scratch::new();
            let fake = FakeLlamaServer::start();
            let (service, _, _) = build_service(&dir, &fake, HardwareKind::Amd, None, None, None);
            if is_installed {
                install_stand_in(&dir.join("models"), &AMD);
            }
            let refused = handle_translate(&service, enabled, &body).unwrap_err();
            assert_eq!(refused.status, expected_status);
            assert!(fake.requests().is_empty());
        }
    }

    #[test]
    fn status_and_download_handlers_match_api_contract() {
        let dir = Scratch::new();
        let fake = FakeLlamaServer::start();
        let (service, downloads, _) = build_service(&dir, &fake, HardwareKind::Amd, None, None, None);
        let status = serde_json::to_value(handle_status(&service, Value::Null)).unwrap();
        assert_eq!(status["name"], "translation");
        assert_eq!(status["label"], "Jais-3 3.7B");
        assert_eq!(status["installed"], false);
        assert_eq!(status["device"], Value::Null);
        assert_eq!(status["device_name"], Value::Null);
        assert_eq!(status["error"], Value::Null);
        assert_eq!(status["download"], Value::Null);

        let refused = handle_download(&service, false).unwrap_err();
        assert_eq!(refused.status, 409);
        assert_eq!(refused.error, "Turn on Show English first.");

        handle_download(&service, true).unwrap();
        assert_eq!(unpoisoned(&downloads.jobs).len(), 1);
    }

    #[test]
    fn worker_panic_stops_server_sets_error_and_enters_cooldown() {
        let dir = Scratch::new();
        let fake = FakeLlamaServer::start();
        let clock = Arc::new(AtomicU64::new(100));
        let (service, _, server_state) =
            build_service(&dir, &fake, HardwareKind::Amd, None, None, Some(Arc::clone(&clock)));
        install_stand_in(&dir.join("models"), &AMD);

        server_state.panic_next.store(true, Ordering::Release);
        let (tx, rx) = mpsc::channel();
        // Line 1 panics inside server.endpoint(); Line 2 arrives immediately and must hit cooldown instead of restarting.
        service.submit(LINE, Box::new(|_| panic!("done must not fire on panicked line")));
        let tx_imm = tx.clone();
        service.submit(
            "شو أخبار الشحنة؟",
            Box::new(move |r| {
                let _ = tx_imm.send(r.english);
            }),
        );

        // Give worker thread a clean fence by advancing clock after checking view, using a bounded wait for stops.
        let deadline = Instant::now() + Duration::from_secs(5);
        while server_state.stops.load(Ordering::Acquire) == 0 && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(server_state.stops.load(Ordering::Acquire) >= 1, "worker panic must stop translation server");
        assert!(service.view().error.is_some(), "worker panic must record an error in service view");
        assert_eq!(
            server_state.starts.load(Ordering::Acquire),
            0,
            "cooldown must prevent immediate restart after panic"
        );

        // Advance past cooldown and verify a subsequent line succeeds.
        clock.store(200, Ordering::Release);
        service.submit(
            LINE,
            Box::new(move |r| {
                let _ = tx.send(r.english);
            }),
        );
        assert_eq!(
            rx.recv_timeout(Duration::from_secs(5)).expect("translation recovers after cooldown"),
            format!("EN: {LINE}")
        );
    }
}
