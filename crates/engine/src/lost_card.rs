//! TDR / lost graphics card recovery: 10-minute restart cooldown, 4-second readable notice,
//! busy-check deferral, and automatic fallback to the processor when restarting would loop.

use std::fs::{self, FileTimes, OpenOptions};
use std::io;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

pub const TOO_SOON_SECONDS: f64 = 600.0;
pub const TIME_TO_READ_SECONDS: f64 = 4.0;

/// Abstraction over filesystem timestamp probing and touching so I/O failures can be tested cleanly.
pub trait RestartStampStore: Send + Sync {
    /// Returns the previous restart epoch seconds (0.0 if absent), verifying the file can be touched and reset.
    fn probe_last_time(&self, path: &Path) -> io::Result<f64>;
    /// Updates `path`'s mtime to `now` right before restarting.
    fn touch_now(&self, path: &Path, now: SystemTime) -> io::Result<()>;
}

/// Default filesystem implementation matching `lost_card.py`'s `stat` + `touch` + `utime` check.
pub struct FsRestartStampStore;

impl RestartStampStore for FsRestartStampStore {
    fn probe_last_time(&self, path: &Path) -> io::Result<f64> {
        let last = if path.exists() {
            let mtime = fs::metadata(path)?.modified()?;
            mtime.duration_since(UNIX_EPOCH).unwrap_or_default().as_secs_f64()
        } else {
            0.0
        };
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let file = OpenOptions::new().create(true).truncate(false).write(true).open(path)?;
        let stamped = UNIX_EPOCH + Duration::from_secs_f64(last.max(0.0));
        file.set_times(FileTimes::new().set_accessed(stamped).set_modified(stamped))?;
        Ok(last)
    }

    fn touch_now(&self, path: &Path, now: SystemTime) -> io::Result<()> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let file = OpenOptions::new().create(true).truncate(false).write(true).open(path)?;
        file.set_times(FileTimes::new().set_accessed(now).set_modified(now))
    }
}

pub type GuiDispatchFn = Box<dyn Fn(Box<dyn FnOnce() + Send>) + Send + Sync>;

struct LostCardInner {
    last_restart: PathBuf,
    is_busy: Box<dyn Fn() -> bool + Send + Sync>,
    restart: Box<dyn Fn() + Send + Sync>,
    use_the_processor: Box<dyn Fn() + Send + Sync>,
    tell: Box<dyn Fn(&str) + Send + Sync>,
    on_gui_thread: GuiDispatchFn,
    sleep: Box<dyn Fn(f64) + Send + Sync>,
    now: Box<dyn Fn() -> SystemTime + Send + Sync>,
    store: Box<dyn RestartStampStore>,
}

impl LostCardInner {
    fn is_left_to_the_user(&self, recording_is_saved: bool) -> bool {
        let busy = (self.is_busy)();
        if busy {
            self.say(". Restart Skryb when you can.", recording_is_saved);
        }
        busy
    }

    fn say(&self, what_now: &str, recording_is_saved: bool) {
        let tail = if recording_is_saved { " Your recording is saved." } else { "" };
        let news = format!("Your graphics card stopped answering{what_now}{tail}");
        log::warn!("{news}");
        (self.tell)(&news);
    }
}

/// Coordinates recovery when Windows resets a graphics driver (TDR) and the card stops answering.
#[derive(Clone)]
pub struct LostCard {
    inner: Arc<LostCardInner>,
}

impl LostCard {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        last_restart: PathBuf,
        is_busy: impl Fn() -> bool + Send + Sync + 'static,
        restart: impl Fn() + Send + Sync + 'static,
        use_the_processor: impl Fn() + Send + Sync + 'static,
        tell: impl Fn(&str) + Send + Sync + 'static,
        on_gui_thread: impl Fn(Box<dyn FnOnce() + Send>) + Send + Sync + 'static,
    ) -> Self {
        Self {
            inner: Arc::new(LostCardInner {
                last_restart,
                is_busy: Box::new(is_busy),
                restart: Box::new(restart),
                use_the_processor: Box::new(use_the_processor),
                tell: Box::new(tell),
                on_gui_thread: Box::new(on_gui_thread),
                sleep: Box::new(|secs| std::thread::sleep(Duration::from_secs_f64(secs.max(0.0)))),
                now: Box::new(SystemTime::now),
                store: Box::new(FsRestartStampStore),
            }),
        }
    }

    pub fn with_sleep(mut self, sleep: impl Fn(f64) + Send + Sync + 'static) -> Self {
        Arc::get_mut(&mut self.inner).expect("with_sleep called on shared LostCard").sleep = Box::new(sleep);
        self
    }

    pub fn with_clock(mut self, now: impl Fn() -> SystemTime + Send + Sync + 'static) -> Self {
        Arc::get_mut(&mut self.inner).expect("with_clock called on shared LostCard").now = Box::new(now);
        self
    }

    pub fn with_store(mut self, store: impl RestartStampStore + 'static) -> Self {
        Arc::get_mut(&mut self.inner).expect("with_store called on shared LostCard").store = Box::new(store);
        self
    }

    /// Returns `true` when restarting is safe (outside the 10-minute cooldown and stamp file writable).
    /// Otherwise lets the processor take over, without waiting for it, and returns `false`.
    pub fn a_restart_helps(&self) -> bool {
        let now_secs = (self.inner.now)().duration_since(UNIX_EPOCH).unwrap_or_default().as_secs_f64();
        let too_soon = match self.inner.store.probe_last_time(&self.inner.last_restart) {
            Ok(last) => (now_secs - last).abs() < TOO_SOON_SECONDS,
            Err(err) => {
                log::warn!("Skryb couldn't note a restart, so it goes on without one: {err}");
                true
            }
        };
        if too_soon {
            (self.inner.use_the_processor)();
        }
        !too_soon
    }

    /// Announces the restart, waits 4 seconds so the user can read it, and dispatches the final
    /// busy-check, timestamp touch, and restart onto `on_gui_thread`.
    pub fn restart_soon(&self, recording_is_saved: bool) {
        if self.inner.is_left_to_the_user(recording_is_saved) {
            return;
        }
        self.inner.say(", so Skryb is restarting.", recording_is_saved);
        (self.inner.sleep)(TIME_TO_READ_SECONDS);
        let inner = Arc::clone(&self.inner);
        (self.inner.on_gui_thread)(Box::new(move || {
            if !inner.is_left_to_the_user(recording_is_saved) {
                let _ = inner.store.touch_now(&inner.last_restart, (inner.now)());
                (inner.restart)();
            }
        }));
    }
}

#[cfg(test)]
mod tests {
    use std::collections::VecDeque;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};

    use super::*;

    static SEQ: AtomicUsize = AtomicUsize::new(0);

    fn temp_dir(tag: &str) -> PathBuf {
        let n = SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("skryb-lostcard-{tag}-{}-{n}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[derive(Default)]
    struct Log {
        events: Mutex<Vec<String>>,
    }

    impl Log {
        fn push(&self, s: impl Into<String>) {
            self.events.lock().unwrap().push(s.into());
        }
        fn take(&self) -> Vec<String> {
            self.events.lock().unwrap().clone()
        }
    }

    fn build(stamp: PathBuf, busy_seq: &[bool]) -> (Arc<LostCard>, Arc<Log>) {
        let log = Arc::new(Log::default());
        let q = Arc::new(Mutex::new(VecDeque::from(busy_seq.to_vec())));
        let (l1, l2, l3, l4, l5) = (log.clone(), log.clone(), log.clone(), log.clone(), log.clone());
        let card = Arc::new(
            LostCard::new(
                stamp,
                move || {
                    l1.push("is_busy");
                    q.lock().unwrap().pop_front().unwrap_or(false)
                },
                move || l2.push("restart"),
                move || l3.push("use_the_processor"),
                move |msg| l4.push(format!("tell:{msg}")),
                |action| action(),
            )
            .with_sleep(move |secs| l5.push(format!("sleep:{secs}"))),
        );
        (card, log)
    }

    #[test]
    fn restarts_after_four_seconds_and_defers_when_busy_before_or_during_notice() {
        let dir = temp_dir("flow");

        for (saved, tail) in [(true, " Your recording is saved."), (false, "")] {
            let (card, log) = build(dir.join(format!("r_{saved}")), &[false, false]);
            card.restart_soon(saved);
            assert_eq!(
                log.take(),
                vec![
                    "is_busy",
                    &format!("tell:Your graphics card stopped answering, so Skryb is restarting.{tail}"),
                    "sleep:4",
                    "is_busy",
                    "restart",
                ]
            );
        }

        // Busy immediately -> leaves restart to user.
        let (card_busy, log_busy) = build(dir.join("busy1"), &[true]);
        card_busy.restart_soon(true);
        assert_eq!(
            log_busy.take(),
            vec![
                "is_busy",
                "tell:Your graphics card stopped answering. Restart Skryb when you can. Your recording is saved."
            ]
        );

        // Becomes busy during the 4s wait -> cancels restart and never stamps file.
        let stamp = dir.join("busy2");
        let (card_mid, log_mid) = build(stamp.clone(), &[false, true]);
        card_mid.restart_soon(false);
        assert_eq!(
            log_mid.take(),
            vec![
                "is_busy",
                "tell:Your graphics card stopped answering, so Skryb is restarting.",
                "sleep:4",
                "is_busy",
                "tell:Your graphics card stopped answering. Restart Skryb when you can.",
            ]
        );
        assert!(card_mid.a_restart_helps());

        // Deferred GUI dispatch: restart_soon(&self) runs final busy-check + restart inside on_gui_thread.
        type DeferredAction = Box<dyn FnOnce() + Send>;
        let queued: Arc<Mutex<Option<DeferredAction>>> = Arc::new(Mutex::new(None));
        let queued_c = Arc::clone(&queued);
        let log_def = Arc::new(Log::default());
        let (ld1, ld2, ld3) = (log_def.clone(), log_def.clone(), log_def.clone());
        let card_def = LostCard::new(
            dir.join("deferred"),
            move || {
                ld1.push("is_busy");
                false
            },
            move || ld2.push("restart"),
            || {},
            move |m| ld3.push(format!("tell:{m}")),
            move |action| {
                *queued_c.lock().unwrap() = Some(action);
            },
        )
        .with_sleep(|_| {});
        card_def.restart_soon(false);
        assert_eq!(
            log_def.take(),
            vec!["is_busy", "tell:Your graphics card stopped answering, so Skryb is restarting."]
        );
        queued.lock().unwrap().take().unwrap()();
        assert_eq!(
            log_def.take(),
            vec!["is_busy", "tell:Your graphics card stopped answering, so Skryb is restarting.", "is_busy", "restart"]
        );

        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn cooldown_ten_minutes_and_io_errors_fall_back_to_processor() {
        let dir = temp_dir("cooldown");
        let stamp = dir.join("Skryb").join("restarted");

        let (before, log1) = build(stamp.clone(), &[false, false]);
        assert!(before.a_restart_helps());
        assert!(log1.take().is_empty());
        before.restart_soon(true);

        // Within 10 minutes -> hands over to processor.
        let (after, log2) = build(stamp.clone(), &[]);
        assert!(!after.a_restart_helps());
        assert_eq!(log2.take(), vec!["use_the_processor"]);

        // 605 seconds later -> restarting helps again.
        let future = SystemTime::now() + Duration::from_secs(605);
        let (later, _) = build(stamp.clone(), &[]);
        let later = Arc::try_unwrap(later).ok().unwrap().with_clock(move || future);
        assert!(later.a_restart_helps());

        // Unwritable stamp store -> processor takes over.
        struct DenyStore;
        impl RestartStampStore for DenyStore {
            fn probe_last_time(&self, _path: &Path) -> io::Result<f64> {
                Err(io::Error::new(io::ErrorKind::PermissionDenied, "Access is denied"))
            }
            fn touch_now(&self, _path: &Path, _now: SystemTime) -> io::Result<()> {
                Err(io::Error::other("No space left on device"))
            }
        }
        let (denied, log3) = build(stamp.clone(), &[false, false]);
        let denied = Arc::new(Arc::try_unwrap(denied).ok().unwrap().with_store(DenyStore));
        assert!(!denied.a_restart_helps());
        assert_eq!(log3.take(), vec!["use_the_processor"]);

        // Announced restart still runs even if touching fails.
        denied.restart_soon(true);
        assert!(log3.take().iter().any(|e| e == "restart"));

        let _ = fs::remove_dir_all(dir);
    }
}
