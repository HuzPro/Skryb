//! Lazy on-demand second speech model (`SecondReader`) for re-transcribing clips the primary model is unsure of.
//!
//! Loads on a background worker only when requested, unloads after 20s idle, respects caller patience &
//! slow-disk ETA bailout, never blocks shutdown past 1s, and recovers cleanly from engine failures.

use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use windows::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};

use crate::slow_disk;
use crate::{Result, Transcript};

pub const KEPT_SECONDS: f64 = 20.0;
pub const POLL_INTERVAL: Duration = Duration::from_millis(20);
pub const LAST_READING_SECONDS: f64 = 1.0;
/// Minimum available physical RAM required before loading CPU Qwen3-ASR beside Cohere.
pub const MIN_CPU_SECOND_READER_RAM: u64 = 2_500_000_000;

/// Returns currently available physical RAM in bytes via Win32 `GlobalMemoryStatusEx`.
pub fn available_ram_bytes() -> Option<u64> {
    let mut status = MEMORYSTATUSEX { dwLength: std::mem::size_of::<MEMORYSTATUSEX>() as u32, ..Default::default() };
    unsafe { GlobalMemoryStatusEx(&mut status) }.ok()?;
    Some(status.ullAvailPhys)
}

/// Returns whether the machine has at least 2.5 GB of free RAM to load a CPU second reader beside Cohere.
pub fn has_room_for_cpu_second_reader() -> bool {
    available_ram_bytes().is_none_or(|avail| avail >= MIN_CPU_SECOND_READER_RAM)
}

/// Minimal lifecycle interface for an engine managed by [`SecondReader`].
pub trait SecondReaderEngine: Send {
    fn load_model(&mut self) -> Result<()>;
    fn recording_begins(&mut self) {}
    fn packed_file(&self) -> Option<PathBuf> {
        None
    }
    fn dispose(&mut self) {}
}

type ReadTask = Box<dyn FnOnce(&mut dyn SecondReaderEngine) -> Result<Transcript> + Send>;
type SlowDiskHook = Arc<dyn Fn(&Path, f64, &mut dyn FnMut(f64) -> bool) + Send + Sync>;

struct PendingReading {
    task: Mutex<Option<ReadTask>>,
    result: Mutex<Option<Option<Transcript>>>,
    done_cv: Condvar,
    cancelled: AtomicBool,
    running: AtomicBool,
}

impl PendingReading {
    fn new(task: ReadTask) -> Arc<Self> {
        Arc::new(Self {
            task: Mutex::new(Some(task)),
            result: Mutex::new(None),
            done_cv: Condvar::new(),
            cancelled: AtomicBool::new(false),
            running: AtomicBool::new(false),
        })
    }

    fn cancel(&self) {
        self.cancelled.store(true, Ordering::SeqCst);
        let _ = self.task.lock().unwrap_or_else(|e| e.into_inner()).take();
    }

    fn try_begin(&self) -> Option<ReadTask> {
        if self.cancelled.load(Ordering::SeqCst) {
            return None;
        }
        self.running.store(true, Ordering::SeqCst);
        self.task.lock().unwrap_or_else(|e| e.into_inner()).take()
    }

    fn finish(&self, value: Option<Transcript>) {
        let mut slot = self.result.lock().unwrap_or_else(|e| e.into_inner());
        if slot.is_none() {
            *slot = Some(value);
            self.done_cv.notify_all();
        }
    }

    fn wait_timeout(&self, timeout: Duration) -> Option<Option<Transcript>> {
        let slot = self.result.lock().unwrap_or_else(|e| e.into_inner());
        let (slot, _) = self.done_cv.wait_timeout_while(slot, timeout, |v| v.is_none()).unwrap();
        slot.clone()
    }
}

enum WorkItem {
    Read(Arc<PendingReading>),
    Rest(Arc<(Mutex<bool>, Condvar)>),
}

struct Shared {
    build: Box<dyn Fn() -> Option<Box<dyn SecondReaderEngine>> + Send + Sync>,
    is_installed: Box<dyn Fn() -> bool + Send + Sync>,
    patience: Duration,
    kept: Duration,
    last_reading: Duration,
    slow_disk_hook: SlowDiskHook,
    queue: Mutex<VecDeque<WorkItem>>,
    queue_cv: Condvar,
    state: Mutex<WorkerState>,
    has_to_go: AtomicBool,
    /// Monotonic deadline nanos relative to `epoch` when slow-disk prefetch will finish (0 = not slow).
    near_at_ns: AtomicU64,
    epoch: Instant,
    dictations: AtomicUsize,
}

struct WorkerState {
    at_work: bool,
    is_over: bool,
}

/// Manages a lazily loaded secondary speech engine with idle unloading and slow-disk bailout.
pub struct SecondReader {
    shared: Arc<Shared>,
}

impl SecondReader {
    pub fn new(
        build: impl Fn() -> Option<Box<dyn SecondReaderEngine>> + Send + Sync + 'static,
        is_installed: impl Fn() -> bool + Send + Sync + 'static,
        patience: Duration,
    ) -> Self {
        Self::with_timings(build, is_installed, patience, Duration::from_secs_f64(KEPT_SECONDS))
    }

    pub fn with_timings(
        build: impl Fn() -> Option<Box<dyn SecondReaderEngine>> + Send + Sync + 'static,
        is_installed: impl Fn() -> bool + Send + Sync + 'static,
        patience: Duration,
        kept: Duration,
    ) -> Self {
        let default_slow: SlowDiskHook = Arc::new(|path, slow_secs, on_rem| {
            let _ = slow_disk::read_from_a_slow_disk(path, slow_secs, on_rem);
        });
        Self::with_hooks(
            build,
            is_installed,
            patience,
            kept,
            Duration::from_secs_f64(LAST_READING_SECONDS),
            default_slow,
        )
    }

    pub fn with_hooks(
        build: impl Fn() -> Option<Box<dyn SecondReaderEngine>> + Send + Sync + 'static,
        is_installed: impl Fn() -> bool + Send + Sync + 'static,
        patience: Duration,
        kept: Duration,
        last_reading: Duration,
        slow_disk_hook: SlowDiskHook,
    ) -> Self {
        Self {
            shared: Arc::new(Shared {
                build: Box::new(build),
                is_installed: Box::new(is_installed),
                patience,
                kept,
                last_reading,
                slow_disk_hook,
                queue: Mutex::new(VecDeque::new()),
                queue_cv: Condvar::new(),
                state: Mutex::new(WorkerState { at_work: false, is_over: false }),
                has_to_go: AtomicBool::new(false),
                near_at_ns: AtomicU64::new(0),
                epoch: Instant::now(),
                dictations: AtomicUsize::new(0),
            }),
        }
    }

    pub fn patience(&self) -> Duration {
        self.shared.patience
    }

    pub fn dictations(&self) -> usize {
        self.shared.dictations.load(Ordering::Relaxed)
    }

    pub fn is_there(&self) -> bool {
        (self.shared.is_installed)()
    }

    /// Asks the second model to transcribe a clip, returning `None` if it is missing, fails, is dropped,
    /// exceeds `patience` (or default patience), or is coming from a disk too slow for that patience.
    pub fn read<F, D>(&self, transcribe: F, mut dropped: D, patience: Option<Duration>) -> Option<Transcript>
    where
        F: FnOnce(&mut dyn SecondReaderEngine) -> Result<Transcript> + Send + 'static,
        D: FnMut() -> bool,
    {
        if !self.is_there() {
            return None;
        }
        let budget = match patience {
            Some(p) => p,
            None => {
                self.shared.dictations.fetch_add(1, Ordering::Relaxed);
                self.shared.patience
            }
        };
        let reading = self.ask(Box::new(transcribe));
        let deadline = Instant::now() + budget;

        loop {
            if dropped() {
                reading.cancel();
                return None;
            }
            let now = Instant::now();
            let near_ns = self.shared.near_at_ns.load(Ordering::Acquire);
            let near_at = if near_ns == 0 { now } else { self.shared.epoch + Duration::from_nanos(near_ns) };
            if now.max(near_at) >= deadline {
                reading.cancel();
                return None;
            }
            let step = POLL_INTERVAL.min(deadline.saturating_duration_since(now));
            if let Some(done) = reading.wait_timeout(step) {
                return done;
            }
        }
    }

    /// Releases the second model's memory between sessions (waiting at most `last_reading`, default 1s).
    pub fn rest(&self) {
        let done = Arc::new((Mutex::new(false), Condvar::new()));
        {
            let state = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
            if !state.at_work {
                return;
            }
            self.shared.has_to_go.store(true, Ordering::SeqCst);
            let mut q = self.shared.queue.lock().unwrap_or_else(|e| e.into_inner());
            q.push_back(WorkItem::Rest(Arc::clone(&done)));
            self.shared.queue_cv.notify_all();
        }
        let (m, cv) = &*done;
        let g = m.lock().unwrap_or_else(|e| e.into_inner());
        let _ = cv.wait_timeout_while(g, self.shared.last_reading, |v| !*v);
    }

    /// Permanently shuts down the second reader; future `read()` calls immediately return `None`.
    pub fn dispose(&self) {
        {
            let mut state = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
            state.is_over = true;
        }
        self.rest();
    }

    fn ask(&self, task: ReadTask) -> Arc<PendingReading> {
        let pending = PendingReading::new(task);
        let mut state = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
        if state.is_over {
            pending.finish(None);
            return pending;
        }
        if !state.at_work {
            state.at_work = true;
            let shared = Arc::clone(&self.shared);
            let _ = std::thread::Builder::new().name("second-reader".into()).spawn(move || worker_loop(shared));
        }
        let mut q = self.shared.queue.lock().unwrap_or_else(|e| e.into_inner());
        q.push_back(WorkItem::Read(Arc::clone(&pending)));
        self.shared.queue_cv.notify_all();
        pending
    }
}

fn worker_loop(shared: Arc<Shared>) {
    let mut engine: Option<Box<dyn SecondReaderEngine>> = None;
    loop {
        let item = {
            let mut q = shared.queue.lock().unwrap_or_else(|e| e.into_inner());
            if q.is_empty() {
                let (guard, _) = shared.queue_cv.wait_timeout_while(q, shared.kept, |q| q.is_empty()).unwrap();
                q = guard;
            }
            q.pop_front()
        };

        match item {
            Some(WorkItem::Read(pending)) => {
                let ok = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    handle_read(&shared, &mut engine, &pending);
                }));
                if ok.is_err() {
                    log::warn!("The second model panicked while reading a recording.");
                    dispose_engine(&mut engine);
                }
                pending.finish(None);
            }
            Some(WorkItem::Rest(done)) => {
                dispose_engine(&mut engine);
                shared.has_to_go.store(false, Ordering::SeqCst);
                let (m, cv) = &*done;
                *m.lock().unwrap_or_else(|e| e.into_inner()) = true;
                cv.notify_all();
                let mut state = shared.state.lock().unwrap_or_else(|e| e.into_inner());
                let q = shared.queue.lock().unwrap_or_else(|e| e.into_inner());
                if q.is_empty() {
                    state.at_work = false;
                    return;
                }
            }
            None => {
                let mut state = shared.state.lock().unwrap_or_else(|e| e.into_inner());
                let q = shared.queue.lock().unwrap_or_else(|e| e.into_inner());
                if q.is_empty() {
                    dispose_engine(&mut engine);
                    state.at_work = false;
                    return;
                }
            }
        }
    }
}

fn handle_read(shared: &Shared, engine: &mut Option<Box<dyn SecondReaderEngine>>, pending: &PendingReading) {
    let started = Instant::now();
    if engine.is_none() && !shared.has_to_go.load(Ordering::Acquire) {
        let Some(mut built) = (shared.build)() else {
            return;
        };
        if !comes_near(shared, built.as_ref()) {
            return;
        }
        if let Err(err) = built.load_model() {
            log::warn!("The second model couldn't load: {err}");
            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| built.dispose()));
            return;
        }
        built.recording_begins();
        *engine = Some(built);
    }

    if shared.has_to_go.load(Ordering::Acquire) {
        return;
    }
    let Some(task) = pending.try_begin() else {
        return;
    };
    let Some(eng) = engine.as_mut() else {
        return;
    };
    match task(eng.as_mut()) {
        Ok(transcript) => {
            log::info!(
                "The model was unsure of a recording, and a second one read it in {:.2}s.",
                started.elapsed().as_secs_f64()
            );
            pending.finish(Some(transcript));
        }
        Err(err) => {
            log::warn!("The second model couldn't read a recording: {err}");
            dispose_engine(engine);
        }
    }
}

fn comes_near(shared: &Shared, engine: &dyn SecondReaderEngine) -> bool {
    if let Some(file) = engine.packed_file() {
        let slow_secs = 2.0 * shared.patience.as_secs_f64();
        (shared.slow_disk_hook)(&file, slow_secs, &mut |remaining_secs| {
            if shared.has_to_go.load(Ordering::Acquire) {
                return false;
            }
            let eta = Instant::now() + Duration::from_secs_f64(remaining_secs.max(0.0));
            let ns = eta.saturating_duration_since(shared.epoch).as_nanos().min(u64::MAX as u128) as u64;
            shared.near_at_ns.store(ns, Ordering::Release);
            true
        });
    }
    shared.near_at_ns.store(0, Ordering::Release);
    !shared.has_to_go.load(Ordering::Acquire)
}

fn dispose_engine(engine: &mut Option<Box<dyn SecondReaderEngine>>) {
    if let Some(mut eng) = engine.take()
        && std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| eng.dispose())).is_err()
    {
        log::warn!("The second model didn't end well.");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::EngineError;

    struct FakeEngine {
        loads: Arc<AtomicUsize>,
        disposed: Arc<AtomicBool>,
        packed: Option<PathBuf>,
        fail_load: bool,
        panic_dispose: bool,
    }

    impl SecondReaderEngine for FakeEngine {
        fn load_model(&mut self) -> Result<()> {
            if self.fail_load {
                return Err(EngineError::new("the graphics driver was reset"));
            }
            self.loads.fetch_add(1, Ordering::SeqCst);
            Ok(())
        }
        fn packed_file(&self) -> Option<PathBuf> {
            self.packed.clone()
        }
        fn dispose(&mut self) {
            self.disposed.store(true, Ordering::SeqCst);
            if self.panic_dispose {
                panic!("access violation");
            }
        }
    }

    fn wait_true(cond: impl Fn() -> bool) -> bool {
        let deadline = Instant::now() + Duration::from_secs(5);
        while !cond() && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(5));
        }
        cond()
    }

    #[test]
    fn sequential_reads_reuse_one_model_and_idle_timeout_disposes_it() {
        let loads = Arc::new(AtomicUsize::new(0));
        let disposed = Arc::new(AtomicBool::new(false));
        let built = Arc::new(AtomicUsize::new(0));
        let (l_c, d_c, b_c) = (loads.clone(), disposed.clone(), built.clone());

        let reader = SecondReader::with_timings(
            move || {
                b_c.fetch_add(1, Ordering::SeqCst);
                Some(Box::new(FakeEngine {
                    loads: l_c.clone(),
                    disposed: d_c.clone(),
                    packed: None,
                    fail_load: false,
                    panic_dispose: false,
                }))
            },
            || true,
            Duration::from_secs(5),
            Duration::from_millis(120),
        );

        for _ in 0..3 {
            let t = reader.read(|_| Ok(Transcript::new("Kal subah milte hain.", Some("hi"), 0.0, 0.1)), || false, None);
            assert_eq!(t.unwrap().text, "Kal subah milte hain.");
        }
        assert_eq!(loads.load(Ordering::SeqCst), 1);
        assert_eq!(reader.dictations(), 3);
        assert!(wait_true(|| disposed.load(Ordering::SeqCst)));

        // Reading again builds a fresh engine.
        let t = reader.read(|_| Ok(Transcript::new("Kal subah milte hain.", Some("hi"), 0.0, 0.1)), || false, None);
        assert_eq!(t.unwrap().text, "Kal subah milte hain.");
        assert_eq!(built.load(Ordering::SeqCst), 2);
        reader.dispose();
    }

    #[test]
    fn slow_disk_bails_immediately_and_rest_disposes_promptly() {
        let release = Arc::new(AtomicBool::new(false));
        let rel_c = release.clone();
        let loads = Arc::new(AtomicUsize::new(0));
        let l_c = loads.clone();
        let disposed = Arc::new(AtomicBool::new(false));
        let d_c = disposed.clone();

        let hook: SlowDiskHook = Arc::new(move |_path, _slow, on_rem| {
            while !rel_c.load(Ordering::SeqCst) {
                if !on_rem(1000.0) {
                    return;
                }
                std::thread::sleep(Duration::from_millis(10));
            }
        });

        let reader = SecondReader::with_hooks(
            move || {
                Some(Box::new(FakeEngine {
                    loads: l_c.clone(),
                    disposed: d_c.clone(),
                    packed: Some(PathBuf::from("qwen3-asr.bin")),
                    fail_load: false,
                    panic_dispose: false,
                }))
            },
            || true,
            Duration::from_secs(30),
            Duration::from_secs(20),
            Duration::from_secs(5),
            hook,
        );

        let start = Instant::now();
        assert!(reader.read(|_| Ok(Transcript::new("ok", None, 0.0, 0.0)), || false, None).is_none());
        assert!(start.elapsed() < Duration::from_secs(2));
        assert_eq!(loads.load(Ordering::SeqCst), 0);

        release.store(true, Ordering::SeqCst);
        assert!(wait_true(|| loads.load(Ordering::SeqCst) == 1));
        assert_eq!(
            reader.read(|_| Ok(Transcript::new("ready", None, 0.0, 0.0)), || false, None).unwrap().text,
            "ready"
        );

        reader.rest();
        assert!(disposed.load(Ordering::SeqCst));
        reader.dispose();
        assert!(reader.read(|_| Ok(Transcript::new("after", None, 0.0, 0.0)), || false, None).is_none());
    }

    #[test]
    fn failures_and_panicking_dispose_recover_on_next_recording() {
        let attempt = Arc::new(AtomicUsize::new(0));
        let a_c = attempt.clone();
        let reader = SecondReader::new(
            move || {
                let n = a_c.fetch_add(1, Ordering::SeqCst);
                Some(Box::new(FakeEngine {
                    loads: Arc::new(AtomicUsize::new(0)),
                    disposed: Arc::new(AtomicBool::new(false)),
                    packed: None,
                    fail_load: n == 0,
                    panic_dispose: n == 1,
                }))
            },
            || true,
            Duration::from_secs(5),
        );

        // Attempt 0 fails load_model -> returns None.
        assert!(reader.read(|_| Ok(Transcript::new("x", None, 0.0, 0.0)), || false, None).is_none());
        // Attempt 1 fails transcribe AND panics during dispose -> still returns None cleanly.
        assert!(reader.read(|_| Err(EngineError::new("reset")), || false, None).is_none());
        // Attempt 2 succeeds on a fresh engine.
        assert_eq!(
            reader.read(|_| Ok(Transcript::new("recovered", None, 0.0, 0.0)), || false, None).unwrap().text,
            "recovered"
        );
        reader.dispose();
    }

    #[test]
    fn unavailable_or_roomless_second_reader_returns_none_and_respects_dropped() {
        let asked = Arc::new(AtomicUsize::new(0));
        let a_c = asked.clone();
        let not_installed = SecondReader::new(
            move || {
                a_c.fetch_add(1, Ordering::SeqCst);
                None
            },
            || false,
            Duration::from_secs(5),
        );
        assert!(not_installed.read(|_| Ok(Transcript::new("x", None, 0.0, 0.0)), || false, None).is_none());
        assert_eq!(asked.load(Ordering::SeqCst), 0);

        let no_room = SecondReader::new(|| None, || true, Duration::from_secs(5));
        assert!(no_room.read(|_| Ok(Transcript::new("x", None, 0.0, 0.0)), || false, None).is_none());

        // Dropped callback ends immediately.
        let start = Instant::now();
        let dropped = SecondReader::new(|| None, || true, Duration::from_secs(60));
        assert!(dropped.read(|_| Ok(Transcript::new("x", None, 0.0, 0.0)), || true, None).is_none());
        assert!(start.elapsed() < Duration::from_secs(2));
        let _ = available_ram_bytes();
    }
}
