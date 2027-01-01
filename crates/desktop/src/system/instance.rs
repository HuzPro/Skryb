//! One copy of the app per Windows session, and what a second launch does instead.
//!
//! A second launch asks the copy already running to answer for it. A copy that never answers is
//! stuck, so the second launch ends it and takes its place. The names decide which copies count as
//! the same app.

use std::ffi::c_void;
use std::fs;
use std::io;
use std::os::windows::io::AsRawHandle;
use std::os::windows::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};

use windows::Win32::Foundation::{CloseHandle, ERROR_ALREADY_EXISTS, FILETIME, GetLastError, HANDLE};
use windows::Win32::System::Threading::{
    CREATE_NO_WINDOW, CreateMutexW, GetProcessTimes, INFINITE, OpenProcess, PROCESS_ACCESS_RIGHTS,
    PROCESS_QUERY_LIMITED_INFORMATION, PROCESS_TERMINATE, RegisterWaitForSingleObject, TerminateProcess,
    UnregisterWaitEx, WT_EXECUTEDEFAULT, WaitForSingleObject,
};
use windows::core::PCWSTR;

use crate::win::{Event, wide};

const RETRY: Duration = Duration::from_millis(100);
const ASK_AGAIN: Duration = Duration::from_millis(500);
const TASKKILL_LIMIT_MS: u32 = 15_000;
/// How long a restarting copy (e.g. `--restart` after an update) waits for the previous copy to exit.
pub const RESTART_WAIT: Duration = Duration::from_secs(30);
/// How long a second launch waits for an already-running copy to answer.
pub const ANSWER_WAIT: Duration = Duration::from_secs(20);

/// The right to be the only copy, given up when dropped.
#[derive(Debug)]
pub struct SingleInstance(HANDLE);

// SAFETY: kernel handles may be used from any thread.
unsafe impl Send for SingleInstance {}

impl SingleInstance {
    /// Nothing when another copy still holds `name`, such as `Local\Skryb`, after `wait`.
    pub fn acquire(name: &str, wait: Duration) -> windows::core::Result<Option<Self>> {
        Self::acquire_until(name, wait, || false)
    }

    /// Has `name` exist for as long as this does, whoever else has it too.
    pub fn hold(name: &str) -> windows::core::Result<Self> {
        let name = wide(name);
        // SAFETY: the name outlives the call.
        unsafe { CreateMutexW(None, false, PCWSTR(name.as_ptr())) }.map(Self)
    }

    /// Takes `name`, waiting up to `wait` unless `give_up` returns true first.
    pub fn acquire_until(
        name: &str,
        wait: Duration,
        mut give_up: impl FnMut() -> bool,
    ) -> windows::core::Result<Option<Self>> {
        let name = wide(name);
        let give_up_at = Instant::now() + wait;
        loop {
            // SAFETY: the name outlives the call, and its error is asked for right after.
            let (mutex, is_taken) = unsafe {
                let mutex = CreateMutexW(None, false, PCWSTR(name.as_ptr()))?;
                (mutex, GetLastError() == ERROR_ALREADY_EXISTS)
            };
            let instance = Self(mutex);
            if !is_taken {
                return Ok(Some(instance));
            }
            drop(instance);
            if Instant::now() >= give_up_at || give_up() {
                return Ok(None);
            }
            thread::sleep(RETRY);
        }
    }
}

impl Drop for SingleInstance {
    fn drop(&mut self) {
        // SAFETY: opened by `acquire`, closed once.
        let _ = unsafe { CloseHandle(self.0) };
    }
}

/// How a second launch asks the copy already running to answer for it.
pub struct LaunchSignal {
    asked: Event,
    answered: Event,
    waiting: Option<Waiting>,
}

struct Waiting {
    registration: HANDLE,
    on_asked: *mut Box<dyn Fn() + Send + Sync>,
}

// SAFETY: only what is `Send` and `Sync` hides behind the pointer, and only `drop` frees it.
unsafe impl Send for LaunchSignal {}
unsafe impl Sync for LaunchSignal {}

impl LaunchSignal {
    pub fn new(asked: &str, answered: &str) -> windows::core::Result<Self> {
        Ok(Self { asked: Event::named(Some(asked))?, answered: Event::named(Some(answered))?, waiting: None })
    }

    /// From the second launch: whether the copy running answered in time.
    pub fn ask(&self, limit: Duration) -> bool {
        self.ask_until(limit, || false)
    }

    /// Asks every 0.5 s until answered, `limit` elapses, or `give_up` returns true.
    ///
    /// Retrying lets every launch in a concurrent burst receive an answer, because one auto-reset
    /// `answered` signal frees only one waiter at a time.
    pub fn ask_until(&self, limit: Duration, mut give_up: impl FnMut() -> bool) -> bool {
        self.answered.reset();
        let deadline = Instant::now() + limit;
        loop {
            self.asked.set();
            let remaining = deadline.saturating_duration_since(Instant::now());
            let step = remaining.min(ASK_AGAIN);
            if self.answered.wait(Some(step)) {
                return true;
            }
            if Instant::now() >= deadline || give_up() {
                break;
            }
        }
        // The copy that replaces the stuck one must not find this request waiting for it.
        self.asked.reset();
        false
    }

    /// From the copy running: `on_asked` is called on some thread of Windows' own at each second launch.
    ///
    /// It should have the main thread call [`LaunchSignal::answer`]: only that shows that this copy is
    /// alive.
    pub fn when_asked(&mut self, on_asked: impl Fn() + Send + Sync + 'static) -> windows::core::Result<()> {
        self.stop_waiting();
        let on_asked: *mut Box<dyn Fn() + Send + Sync> = Box::into_raw(Box::new(Box::new(on_asked)));
        let mut registration = HANDLE::default();
        // SAFETY: `on_asked` lives until the registration has ended.
        let registered = unsafe {
            RegisterWaitForSingleObject(
                &mut registration,
                self.asked.handle(),
                Some(call),
                Some(on_asked.cast()),
                INFINITE,
                WT_EXECUTEDEFAULT,
            )
        };
        if let Err(error) = registered {
            // SAFETY: nobody else was given it.
            drop(unsafe { Box::from_raw(on_asked) });
            return Err(error);
        }
        self.waiting = Some(Waiting { registration, on_asked });
        Ok(())
    }

    pub fn answer(&self) {
        self.answered.set();
    }

    fn stop_waiting(&mut self) {
        if let Some(waiting) = self.waiting.take() {
            // SAFETY: an invalid handle here means "return once no call is under way", after which
            // nobody uses the callback any more.
            unsafe {
                let _ = UnregisterWaitEx(waiting.registration, Some(HANDLE(-1isize as *mut c_void)));
                drop(Box::from_raw(waiting.on_asked));
            }
        }
    }
}

impl Drop for LaunchSignal {
    fn drop(&mut self) {
        self.stop_waiting();
    }
}

unsafe extern "system" fn call(on_asked: *mut c_void, _timed_out: bool) {
    // SAFETY: the pointer registered above, alive for as long as Windows may call this.
    let on_asked = unsafe { &*on_asked.cast::<Box<dyn Fn() + Send + Sync>>() };
    on_asked();
}

/// Which process is the copy running, noted in a file so a later launch can end it if it is stuck.
pub struct RunningCopy(PathBuf);

impl RunningCopy {
    pub fn new(path: impl Into<PathBuf>) -> Self {
        Self(path.into())
    }

    /// Notes this process.
    pub fn record(&self) -> io::Result<()> {
        if let Some(folder) = self.0.parent() {
            fs::create_dir_all(folder)?;
        }
        let process = std::process::id();
        let started = Process::open(process, PROCESS_QUERY_LIMITED_INFORMATION).and_then(|process| process.started());
        fs::write(&self.0, format!("{process} {}", started.unwrap_or(0)))
    }

    /// The process and creation time recorded on disk, if readable and valid.
    pub fn recorded(&self) -> Option<(u32, u64)> {
        fs::read_to_string(&self.0).ok().and_then(|text| parse(&text))
    }

    /// Ends the copy currently noted on disk. False when it is not running any more.
    pub fn end(&self) -> bool {
        self.end_recorded(self.recorded())
    }

    /// Ends a specific `(pid, started)` snapshot captured earlier, so a newer launch that took
    /// over in the meantime is never ended.
    pub fn end_recorded(&self, copy: Option<(u32, u64)>) -> bool {
        let Some((id, started)) = copy else {
            return false;
        };
        let Some(process) = Process::open(id, PROCESS_TERMINATE | PROCESS_QUERY_LIMITED_INFORMATION) else {
            return false;
        };
        if process.started() != Some(started) {
            return false;
        }
        end_with_children(id);
        // taskkill leaves a copy that is stuck in its own exit running.
        // SAFETY: still the process checked above, for its handle is open.
        let _ = unsafe { TerminateProcess(process.0, 1) };
        true
    }
}

/// Outcome of negotiating the single-instance lock at startup.
pub enum LockOutcome {
    /// This process holds the lock and has recorded itself in `running.pid`.
    Acquired(SingleInstance),
    /// An already-running copy answered this launch, so this process should exit cleanly.
    HandedOff,
    /// Another copy could not be reached or replaced.
    Blocked,
}

/// Negotiates the single-instance lock across restarts, closing copies, stuck copies, and
/// concurrent launches (`another_was_quicker`).
pub fn take_instance_lock(
    mutex_name: &str,
    asked_event: &str,
    answered_event: &str,
    pid_path: &Path,
    restarting: bool,
    answer_wait: Duration,
) -> windows::core::Result<LockOutcome> {
    let running = RunningCopy::new(pid_path);
    let mut restarting = restarting;
    loop {
        let initial_wait = if restarting { RESTART_WAIT } else { Duration::ZERO };
        if let Some(instance) = SingleInstance::acquire(mutex_name, initial_wait)? {
            let _ = running.record();
            return Ok(LockOutcome::Acquired(instance));
        }
        let asked = running.recorded();
        let signal = LaunchSignal::new(asked_event, answered_event)?;
        let mut taken_while_asking: Option<SingleInstance> = None;
        let answered = signal.ask_until(answer_wait, || {
            if let Ok(Some(inst)) = SingleInstance::acquire(mutex_name, Duration::ZERO) {
                taken_while_asking = Some(inst);
                true
            } else {
                false
            }
        });
        if answered {
            return Ok(LockOutcome::HandedOff);
        }
        if let Some(instance) = taken_while_asking {
            let _ = running.record();
            return Ok(LockOutcome::Acquired(instance));
        }
        let another_was_quicker = || running.recorded() != asked;
        let already_free = SingleInstance::acquire(mutex_name, Duration::ZERO)?;
        if let Some(instance) = already_free {
            let _ = running.record();
            return Ok(LockOutcome::Acquired(instance));
        }
        let ended = running.end_recorded(asked);
        let replace_wait = if ended { RESTART_WAIT } else { Duration::from_secs(1) };
        if let Some(instance) = SingleInstance::acquire_until(mutex_name, replace_wait, another_was_quicker)? {
            let _ = running.record();
            return Ok(LockOutcome::Acquired(instance));
        }
        if another_was_quicker() {
            restarting = false;
            continue;
        }
        return Ok(LockOutcome::Blocked);
    }
}

fn parse(text: &str) -> Option<(u32, u64)> {
    let mut parts = text.split_ascii_whitespace();
    let process = parts.next()?.parse().ok()?;
    let started = parts.next()?.parse().ok()?;
    if parts.next().is_some() {
        return None;
    }
    Some((process, started))
}

fn end_with_children(process: u32) {
    let taskkill = Command::new("taskkill")
        .args(["/PID", &process.to_string(), "/T", "/F"])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .creation_flags(CREATE_NO_WINDOW.0)
        .spawn();
    if let Ok(taskkill) = taskkill {
        // SAFETY: the handle is open for as long as `taskkill` lives.
        unsafe { WaitForSingleObject(HANDLE(taskkill.as_raw_handle()), TASKKILL_LIMIT_MS) };
    }
}

struct Process(HANDLE);

impl Process {
    fn open(id: u32, access: PROCESS_ACCESS_RIGHTS) -> Option<Self> {
        // SAFETY: closed on drop.
        unsafe { OpenProcess(access, false, id) }.ok().map(Self)
    }

    fn started(&self) -> Option<u64> {
        let [mut created, mut exited, mut kernel, mut user] = [FILETIME::default(); 4];
        // SAFETY: all four are valid for the call.
        unsafe { GetProcessTimes(self.0, &mut created, &mut exited, &mut kernel, &mut user) }.ok()?;
        Some(u64::from(created.dwHighDateTime) << 32 | u64::from(created.dwLowDateTime))
    }
}

impl Drop for Process {
    fn drop(&mut self) {
        // SAFETY: opened by `open`, closed once.
        let _ = unsafe { CloseHandle(self.0) };
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, AtomicU32, Ordering::SeqCst};

    use super::*;

    fn name(of: &str) -> String {
        format!(r"Local\Skryb-test-{of}-{}", std::process::id())
    }

    #[test]
    fn only_one_copy_holds_a_name_and_the_next_gets_it_once_it_is_free() {
        let name = name("instance");
        let first = SingleInstance::acquire(&name, Duration::ZERO).expect("asked").expect("free");
        assert!(SingleInstance::acquire(&name, Duration::from_millis(120)).expect("asked").is_none());
        let holder = thread::spawn(move || {
            thread::sleep(Duration::from_millis(150));
            drop(first);
        });
        assert!(SingleInstance::acquire(&name, Duration::from_secs(5)).expect("asked").is_some());
        holder.join().expect("ended");
    }

    #[test]
    fn a_second_launch_is_answered_by_a_copy_that_is_alive_and_not_by_one_that_is_stuck() {
        let (asked, answered) = (name("asked"), name("answered"));
        let second = LaunchSignal::new(&asked, &answered).expect("events");
        assert!(!second.ask(Duration::from_millis(20)));

        let launches = Arc::new(AtomicU32::new(0));
        let mut running = LaunchSignal::new(&asked, &answered).expect("events");
        let answer = LaunchSignal::new(&asked, &answered).expect("events");
        let counted = Arc::clone(&launches);
        running
            .when_asked(move || {
                counted.fetch_add(1, SeqCst);
                answer.answer();
            })
            .expect("waiting");
        assert!(second.ask(Duration::from_secs(5)) && second.ask(Duration::from_secs(5)));
        assert_eq!(launches.load(SeqCst), 2);
        drop(running);
        assert!(!second.ask(Duration::from_millis(20)));
    }

    #[test]
    fn a_stuck_copy_is_ended_only_while_its_number_is_still_its_own() {
        let path = std::env::temp_dir().join(format!("{}.pid", name("running").replace('\\', "-")));
        let copy = RunningCopy::new(&path);
        assert!(!copy.end());
        let mut stuck = Command::new("cmd")
            .args(["/c", "pause"])
            .creation_flags(CREATE_NO_WINDOW.0)
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .spawn()
            .expect("cmd");
        let started =
            Process::open(stuck.id(), PROCESS_QUERY_LIMITED_INFORMATION).and_then(|it| it.started()).expect("time");
        for (noted, ends) in [
            (String::new(), false),
            ("12 tea".into(), false),
            (format!("{} {}", stuck.id(), started + 1), false),
            (format!("{} {started}", stuck.id()), true),
        ] {
            fs::write(&path, noted).expect("written");
            assert_eq!(copy.end(), ends);
        }
        assert!(!stuck.wait().expect("ended").success());

        copy.record().expect("recorded");
        let (process, started) = copy.recorded().expect("both numbers");
        assert!(process == std::process::id() && started > 0);
        fs::remove_file(path).expect("removed");
    }

    #[test]
    fn acquire_until_honors_give_up_and_restart_waits_for_closing_copy() {
        let lock_name = name("restart");
        let first = SingleInstance::acquire(&lock_name, Duration::ZERO).expect("ok").expect("first");
        let mut checks = 0usize;
        let started = Instant::now();
        let stopped_early = SingleInstance::acquire_until(&lock_name, Duration::from_secs(10), || {
            checks += 1;
            checks >= 2
        })
        .expect("ok");
        assert!(stopped_early.is_none());
        assert!(started.elapsed() < Duration::from_secs(2));

        let holder = thread::spawn(move || {
            thread::sleep(Duration::from_millis(120));
            drop(first);
        });
        assert!(SingleInstance::acquire(&lock_name, RESTART_WAIT).expect("ok").is_some());
        holder.join().expect("joined");
    }

    #[test]
    fn launch_signal_retries_for_concurrent_launches_and_honors_give_up() {
        let (asked, answered) = (name("burst-asked"), name("burst-answered"));
        // Concurrent burst: 3 launches ask at the same moment; one periodic responder answers them all.
        let done = Arc::new(AtomicBool::new(false));
        let done_bg = Arc::clone(&done);
        let asked_bg = asked.clone();
        let answered_bg = answered.clone();
        let responder = thread::spawn(move || {
            let sig = LaunchSignal::new(&asked_bg, &answered_bg).expect("events");
            while !done_bg.load(SeqCst) {
                if sig.asked.wait(Some(Duration::from_millis(30))) {
                    sig.answer();
                }
            }
        });
        let waiters: Vec<_> = (0..3)
            .map(|_| {
                let (a, b) = (asked.clone(), answered.clone());
                thread::spawn(move || LaunchSignal::new(&a, &b).expect("events").ask(Duration::from_secs(5)))
            })
            .collect();
        for waiter in waiters {
            assert!(waiter.join().expect("joined"));
        }
        done.store(true, SeqCst);
        responder.join().expect("joined");

        // Unanswered ask stops early when give_up triggers.
        let (a2, b2) = (name("giveup-a"), name("giveup-b"));
        let sig = LaunchSignal::new(&a2, &b2).expect("events");
        let started = Instant::now();
        assert!(!sig.ask_until(Duration::from_secs(10), || true));
        assert!(started.elapsed() < Duration::from_secs(2));
    }
}
