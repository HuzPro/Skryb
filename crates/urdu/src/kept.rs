//! Thread-safe 5-minute resident cache for the Roman Urdu speech model.

use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::{Duration, Instant};

/// Default resident lifetime matching `KeptUrduModel` (5 quiet minutes).
pub const DEFAULT_KEEP_DURATION: Duration = Duration::from_secs(300);

type ReleaseHook<T> = Arc<dyn Fn(T) + Send + Sync>;

struct InnerState<T> {
    model: Option<T>,
    deadline: Option<Instant>,
    watcher_running: bool,
    closed: bool,
}

struct Shared<T> {
    state: Mutex<InnerState<T>>,
    wake: Condvar,
    on_release: Option<ReleaseHook<T>>,
}

/// Holds a loaded Roman Urdu model across nearby files and releases it after an idle window.
pub struct KeptUrduModel<T: Send + 'static> {
    ttl: Duration,
    shared: Arc<Shared<T>>,
}

impl<T: Send + 'static> KeptUrduModel<T> {
    /// Creates a cache with the default 5-minute idle lifetime.
    pub fn new() -> Self {
        Self::with_duration(DEFAULT_KEEP_DURATION)
    }

    /// Creates a cache with a custom idle lifetime.
    pub fn with_duration(ttl: Duration) -> Self {
        Self::with_release_hook(ttl, None)
    }

    /// Creates a cache with a custom idle lifetime and callback invoked whenever a kept model is released.
    pub fn with_on_release<F>(ttl: Duration, on_release: F) -> Self
    where
        F: Fn(T) + Send + Sync + 'static,
    {
        Self::with_release_hook(ttl, Some(Arc::new(on_release)))
    }

    fn with_release_hook(ttl: Duration, on_release: Option<ReleaseHook<T>>) -> Self {
        Self {
            ttl,
            shared: Arc::new(Shared {
                state: Mutex::new(InnerState { model: None, deadline: None, watcher_running: false, closed: false }),
                wake: Condvar::new(),
                on_release,
            }),
        }
    }

    /// Stores `model` and starts (or resets) its idle release timer.
    pub fn keep(&self, model: T) {
        let displaced;
        let should_spawn;
        let deadline = Instant::now().checked_add(self.ttl);
        {
            let mut guard = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
            displaced = guard.model.replace(model);
            guard.deadline = deadline;
            if deadline.is_none() || guard.watcher_running {
                should_spawn = false;
                self.shared.wake.notify_all();
            } else {
                guard.watcher_running = true;
                should_spawn = true;
            }
        }
        if let Some(old) = displaced {
            release_value(old, self.shared.on_release.as_deref());
        }
        if should_spawn {
            let shared = Arc::clone(&self.shared);
            if thread::Builder::new().name("kept-urdu-model".to_owned()).spawn(move || watcher_loop(&shared)).is_err() {
                let mut guard = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
                guard.watcher_running = false;
            }
        }
    }

    /// Claims the kept model and cancels any pending release timer.
    pub fn take(&self) -> Option<T> {
        let mut guard = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
        guard.deadline = None;
        let model = guard.model.take();
        self.shared.wake.notify_all();
        model
    }

    /// Releases the kept model immediately, invoking the release hook if configured.
    pub fn let_go(&self) -> bool {
        let Some(model) = self.take() else {
            return false;
        };
        release_value(model, self.shared.on_release.as_deref());
        true
    }

    /// Returns whether a model is currently resident in the cache.
    pub fn is_kept(&self) -> bool {
        self.shared.state.lock().unwrap_or_else(|e| e.into_inner()).model.is_some()
    }
}

impl<T: Send + 'static> Default for KeptUrduModel<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: Send + 'static> Drop for KeptUrduModel<T> {
    fn drop(&mut self) {
        let model = {
            let mut guard = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
            guard.closed = true;
            guard.deadline = None;
            let m = guard.model.take();
            self.shared.wake.notify_all();
            m
        };
        if let Some(m) = model {
            release_value(m, self.shared.on_release.as_deref());
        }
    }
}

fn release_value<T>(model: T, hook: Option<&(dyn Fn(T) + Send + Sync)>) {
    if let Some(cb) = hook {
        cb(model);
    } else {
        drop(model);
    }
}

fn watcher_loop<T: Send + 'static>(shared: &Shared<T>) {
    let mut guard = shared.state.lock().unwrap_or_else(|e| e.into_inner());
    loop {
        if guard.closed || guard.model.is_none() {
            guard.watcher_running = false;
            return;
        }
        let Some(deadline) = guard.deadline else {
            guard.watcher_running = false;
            return;
        };
        let now = Instant::now();
        if now >= deadline {
            let expired = guard.model.take();
            guard.deadline = None;
            guard.watcher_running = false;
            drop(guard);
            if let Some(model) = expired {
                release_value(model, shared.on_release.as_deref());
            }
            return;
        }
        let remaining = deadline.saturating_duration_since(now);
        let (next_guard, _) = shared.wake.wait_timeout(guard, remaining).unwrap_or_else(|e| e.into_inner());
        guard = next_guard;
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::*;

    #[test]
    fn take_returns_kept_model_and_cancels_release_timer() {
        let released = Arc::new(AtomicUsize::new(0));
        let released_cb = Arc::clone(&released);
        let kept = KeptUrduModel::with_on_release(Duration::from_millis(60), move |_v: u32| {
            released_cb.fetch_add(1, Ordering::SeqCst);
        });

        kept.keep(42);
        assert!(kept.is_kept());
        assert_eq!(kept.take(), Some(42));
        assert!(!kept.is_kept());
        assert_eq!(kept.take(), None);

        thread::sleep(Duration::from_millis(120));
        assert_eq!(released.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn timer_releases_model_after_idle_duration() {
        let released = Arc::new(AtomicUsize::new(0));
        let released_cb = Arc::clone(&released);
        let kept = KeptUrduModel::with_on_release(Duration::from_millis(40), move |v: usize| {
            released_cb.fetch_add(v, Ordering::SeqCst);
        });

        kept.keep(7);
        let deadline = Instant::now() + Duration::from_secs(2);
        while released.load(Ordering::SeqCst) == 0 && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(released.load(Ordering::SeqCst), 7);
        assert!(!kept.is_kept());
        assert_eq!(kept.take(), None);
    }

    #[test]
    fn let_go_releases_immediately_and_is_idempotent() {
        let released = Arc::new(AtomicUsize::new(0));
        let released_cb = Arc::clone(&released);
        let kept = KeptUrduModel::with_on_release(Duration::from_secs(60), move |_v: &str| {
            released_cb.fetch_add(1, Ordering::SeqCst);
        });

        kept.keep("model");
        assert!(kept.let_go());
        assert!(!kept.let_go());
        assert_eq!(released.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn keep_replacing_existing_model_invokes_on_release() {
        let released = Arc::new(AtomicUsize::new(0));
        let released_cb = Arc::clone(&released);
        let kept = KeptUrduModel::with_on_release(Duration::from_secs(60), move |v: usize| {
            released_cb.fetch_add(v, Ordering::SeqCst);
        });

        kept.keep(10);
        kept.keep(25);
        assert_eq!(released.load(Ordering::SeqCst), 10);
        assert_eq!(kept.take(), Some(25));
        assert_eq!(released.load(Ordering::SeqCst), 10);
    }

    #[test]
    fn keep_with_max_duration_ttl_does_not_panic() {
        let kept = KeptUrduModel::with_duration(Duration::MAX);
        kept.keep(99u32);
        assert!(kept.is_kept());
        assert_eq!(kept.take(), Some(99));
        assert!(!kept.is_kept());
    }
}
