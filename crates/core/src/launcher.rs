//! The settings window, a program of its own that is only started once somebody wants to see it.
//!
//! Closing the window hides it, and it opens again in a quarter of a second. Its browser holds a lot of memory, so
//! after ten minutes the program is ended, and the next look at it starts a new one.

use std::ffi::OsString;
use std::io;
use std::os::windows::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use skryb_place::{Place, WINDOW};
use windows::Win32::Foundation::HWND;
use windows::Win32::UI::WindowsAndMessaging::{
    ASFW_ANY, AllowSetForegroundWindow, FindWindowExW, GetWindowThreadProcessId, IsWindowVisible,
};
use windows::core::{PCWSTR, w};

use crate::api::Api;
use crate::unpoisoned;

const EXE_ENV: &str = "SKRYB_UI_EXE";
/// How Skryb's own program is told to be the window of the version that asks (native/host/skryb.c).
const SETTINGS_WINDOW_FLAG: &str = "--settings-window";
const FROM_FLAG: &str = "--from";
/// What a checkout runs in its place.
const EXE_NAME: &str = "skryb-ui.exe";
const BUILT_IN: &str = r"ui\src-tauri\target\release";
const NOT_BUILT: &str = "The settings window isn't built yet. Run scripts\\build_ui.ps1.";
const WOULD_NOT_START: &str = "Skryb couldn't open its window. The log says why.";
const CREATE_NO_WINDOW: u32 = 0x0800_0000;
const TITLE: PCWSTR = w!("Skryb");
const QUIET_MINUTES: u32 = 10;
const QUIET_GRACE: Duration = Duration::from_secs(2);
const HANDOVER_GRACE: Duration = Duration::from_secs(3);
const QUIT_GRACE: Duration = Duration::from_millis(500);
const LAST_EVENT: Duration = Duration::from_millis(150);
const POLL: Duration = Duration::from_millis(20);

pub struct Launcher {
    api: Arc<Api>,
    updates_dir: Option<PathBuf>,
    now: Mutex<Now>,
}

#[derive(Default)]
struct Now {
    windows: Vec<Child>,
    has_started: bool,
    is_closed: bool,
    quiet_checks: u32,
}

impl Now {
    fn forget_ended(&mut self) {
        self.windows.retain_mut(is_running);
    }
}

impl Launcher {
    pub fn new(api: Arc<Api>) -> Self {
        Self { api, updates_dir: None, now: Mutex::default() }
    }

    /// Pass `--updates-dir` to the window so it can follow an in-app update and hand over its place.
    pub fn with_updates_dir(mut self, updates_dir: Option<PathBuf>) -> Self {
        self.updates_dir = updates_dir;
        self
    }

    /// Show `page`, in the window that is open or a new one. An error is a sentence for people.
    ///
    /// It can take a moment, so it is for a thread that nobody waits for.
    pub fn open(&self, page: &str) -> Result<(), String> {
        self.open_with(page, false)
    }

    /// Reopen the window the last version handed over on updating, where it was and on the page it showed.
    pub fn restore(&self, page: &str) -> Result<(), String> {
        self.open_with(page, true)
    }

    fn open_with(&self, page: &str, restore: bool) -> Result<(), String> {
        let has_ended = {
            let mut now = unpoisoned(&self.now);
            if now.is_closed {
                return Ok(());
            }
            now.quiet_checks = 0;
            now.forget_ended();
            // Its page counts as open for up to a heartbeat more, and would be asked to show itself.
            now.has_started && now.windows.is_empty()
        };
        let_it_come_to_the_front();
        if !restore && !has_ended && self.api.show(page) {
            log::info!("Reopened warm UI shell on the {page} page.");
            return Ok(());
        }
        let Some((program, version)) = window_of(Place::here()) else {
            log::warn!("No UI shell found beside {}.", Place::here().folder().display());
            return Err(NOT_BUILT.into());
        };
        // One that is open already gets the page from the new one, which then ends.
        let mut window = self.start(&program, &version, page, restore).map_err(|error| {
            log::error!("Could not start the UI shell {}: {error}", program.display());
            WOULD_NOT_START
        })?;
        let mut now = unpoisoned(&self.now);
        if now.is_closed {
            let _ = window.kill();
            return Ok(());
        }
        now.windows.push(window);
        now.has_started = true;
        log::info!("Opened the UI shell on the {page} page.");
        Ok(())
    }

    fn start(&self, program: &Path, version: &[OsString], page: &str, restore: bool) -> io::Result<Child> {
        Command::new(program)
            .args(version)
            .args(arguments(self.api.port(), self.api.token(), page, self.updates_dir.as_deref(), restore))
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .creation_flags(CREATE_NO_WINDOW)
            .spawn()
    }

    pub fn is_running(&self) -> bool {
        let mut now = unpoisoned(&self.now);
        now.forget_ended();
        !now.windows.is_empty()
    }

    /// To be called once a minute: ends the window's program once the window has been closed for ten minutes and
    /// nothing in it `is_busy`.
    pub fn rest_if_quiet(&self, is_busy: bool) {
        // Held to the end: a window started before the old one is gone would hand its page to that and end.
        let mut now = unpoisoned(&self.now);
        now.forget_ended();
        let is_quiet = !is_busy && !now.windows.is_empty() && now.windows.iter().all(|window| is_hidden(window.id()));
        now.quiet_checks = if is_quiet { now.quiet_checks + 1 } else { 0 };
        if now.quiet_checks <= QUIET_MINUTES {
            return; // the first one may come right after it was closed
        }
        now.quiet_checks = 0;
        self.api.ask_to_close();
        end(&mut now.windows, QUIET_GRACE);
        wait_for_the_end_of(&mut now.windows, QUIET_GRACE);
        now.windows.clear();
        log::info!("The window was closed for {QUIET_MINUTES} minutes, so its process has ended.");
    }

    /// Wait for the window to save its place and close for an update, and end one that doesn't.
    pub fn hand_over(&self) {
        let mut windows = {
            let mut now = unpoisoned(&self.now);
            now.forget_ended();
            std::mem::take(&mut now.windows)
        };
        if !windows.is_empty() {
            end(&mut windows, HANDOVER_GRACE);
        }
    }

    /// Close every window, as Skryb quits. None opens after this.
    pub fn close(&self) {
        let mut windows = {
            let mut now = unpoisoned(&self.now);
            now.is_closed = true;
            now.forget_ended();
            std::mem::take(&mut now.windows)
        };
        let is_listening = self.api.windows() > 0;
        if windows.is_empty() && !is_listening {
            return;
        }
        self.api.ask_to_close();
        if windows.is_empty() {
            std::thread::sleep(LAST_EVENT);
        } else {
            end(&mut windows, QUIT_GRACE);
        }
    }
}

fn arguments(port: u16, token: &str, page: &str, updates_dir: Option<&Path>, restore: bool) -> Vec<OsString> {
    let core = std::process::id().to_string();
    // With the core's process the window can let what we open for it come to the front.
    let mut args: Vec<OsString> = ["--port", &port.to_string(), "--token", token, "--core-pid", &core, "--page", page]
        .into_iter()
        .map(OsString::from)
        .collect();
    if let Some(dir) = updates_dir {
        args.push(OsString::from("--updates-dir"));
        args.push(dir.as_os_str().to_owned());
        if restore {
            args.push(OsString::from("--restore"));
        }
    }
    args
}

/// The program that is the window, and what it is told ahead of everything else.
///
/// An installed Skryb is that program itself, so Windows lists the two as one app and a pin stays where it is.
fn window_of(place: &Place) -> Option<(PathBuf, Vec<OsString>)> {
    if let Some(named) = std::env::var_os(EXE_ENV).filter(|path| !path.is_empty()) {
        return Some((named.into(), Vec::new()));
    }
    if let Some(version) = place.version().filter(|version| version.join(WINDOW).is_file()) {
        let version = version.file_name()?.to_owned();
        return Some((place.program(), vec![SETTINGS_WINDOW_FLAG.into(), FROM_FLAG.into(), version]));
    }
    let built = place.folder().ancestors().map(|folder| folder.join(BUILT_IN).join(EXE_NAME));
    let window = std::iter::once(place.beside(EXE_NAME)).chain(built).find(|window| window.is_file())?;
    Some((window, Vec::new()))
}

/// Pass on the right to take the foreground that a click on our icon gave us. Without it Windows only flashes the
/// window's button on the taskbar.
fn let_it_come_to_the_front() {
    // SAFETY: it takes no pointers. Without the right to pass on it fails, and the window opens behind.
    let _ = unsafe { AllowSetForegroundWindow(ASFW_ANY) };
}

/// Whether `process` has hidden its window, which is what closing it does. Minimised isn't hidden.
fn is_hidden(process: u32) -> bool {
    let mut window: Option<HWND> = None;
    loop {
        // SAFETY: the title is a constant, and a window that is gone by now ends the search.
        let Ok(next) = (unsafe { FindWindowExW(None, window, PCWSTR::null(), TITLE) }) else { return false };
        let mut owner = 0;
        // SAFETY: `owner` outlives the call.
        unsafe { GetWindowThreadProcessId(next, Some(&mut owner)) };
        if owner == process {
            // SAFETY: a window that is gone by now isn't visible.
            return !unsafe { IsWindowVisible(next) }.as_bool();
        }
        window = Some(next);
    }
}

fn is_running(window: &mut Child) -> bool {
    matches!(window.try_wait(), Ok(None))
}

fn end(windows: &mut [Child], longest: Duration) {
    wait_for_the_end_of(windows, longest);
    for window in windows {
        if is_running(window) {
            let _ = window.kill();
        }
    }
}

fn wait_for_the_end_of(windows: &mut [Child], longest: Duration) {
    let latest = Instant::now() + longest;
    while windows.iter_mut().any(is_running) && Instant::now() < latest {
        std::thread::sleep(POLL);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::Core;
    use crate::files::testing::Scratch;
    use crate::paths::Paths;
    use crate::testing::TestHost;
    use crate::time::Stamp;

    fn launcher(home: &Scratch) -> Launcher {
        let core = Core::open(Paths::at(home.to_path_buf()), "1", Stamp::now(), &[]).unwrap();
        Launcher::new(Api::start(Arc::new(core), Arc::new(TestHost::default()), false).unwrap())
    }

    /// Something that runs for a while without a window.
    fn sleeper() -> Child {
        Command::new("ping")
            .args(["-n", "60", "127.0.0.1"])
            .stdout(Stdio::null())
            .creation_flags(CREATE_NO_WINDOW)
            .spawn()
            .unwrap()
    }

    #[test]
    fn the_window_is_told_where_to_ask_and_what_to_show() {
        let arguments = arguments(5000, "t0ken", "history", None, false);
        let core = std::process::id().to_string();
        assert_eq!(
            arguments,
            ["--port", "5000", "--token", "t0ken", "--core-pid", &core, "--page", "history"].map(OsString::from)
        );
        let restored = arguments_with(5000, "t0ken", "settings", Path::new(r"C:\Skryb\home\updates"), true);
        assert_eq!(
            restored,
            [
                "--port",
                "5000",
                "--token",
                "t0ken",
                "--core-pid",
                &core,
                "--page",
                "settings",
                "--updates-dir",
                r"C:\Skryb\home\updates",
                "--restore",
            ]
            .map(OsString::from)
        );
    }

    #[test]
    fn an_installed_skryb_is_its_own_window_and_says_which_version_asks() {
        let app = Scratch::new();
        let place = Place::of(app.join("0.43.0.2").join("skryb_host.dll"));
        assert_eq!(window_of(&place), None);
        let window = app.join("0.43.0.2").join(WINDOW);
        std::fs::create_dir_all(window.parent().unwrap()).unwrap();
        std::fs::write(&window, "").unwrap();
        let args = ["--settings-window", "--from", "0.43.0.2"].map(OsString::from);
        assert_eq!(window_of(&place), Some((app.join("python").join("Skryb.exe"), args.to_vec())));
    }

    fn arguments_with(port: u16, token: &str, page: &str, updates_dir: &Path, restore: bool) -> Vec<OsString> {
        arguments(port, token, page, Some(updates_dir), restore)
    }

    #[test]
    fn a_window_that_does_not_close_when_asked_is_ended_as_skryb_quits_and_none_opens_after() {
        let home = Scratch::new();
        let launcher = launcher(&home);
        assert!(!launcher.is_running());
        launcher.close();
        assert_eq!(launcher.open("settings"), Ok(()));
        assert!(!launcher.is_running());
        let mut now = Now { windows: vec![sleeper()], ..Now::default() };
        assert!(is_running(&mut now.windows[0]));
        *unpoisoned(&launcher.now) = now;
        assert!(launcher.is_running());
        launcher.close();
        assert!(!launcher.is_running());
    }

    #[test]
    fn a_window_that_was_not_closed_or_is_busy_stays() {
        let home = Scratch::new();
        let launcher = launcher(&home);
        unpoisoned(&launcher.now).windows.push(sleeper());
        unpoisoned(&launcher.now).quiet_checks = QUIET_MINUTES;
        // This one has no window at all, so it has hidden none.
        launcher.rest_if_quiet(false);
        assert_eq!(unpoisoned(&launcher.now).quiet_checks, 0);
        launcher.rest_if_quiet(true);
        assert!(launcher.is_running());
        launcher.close();
    }
}
