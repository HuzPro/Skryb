//! Skryb's settings and history window.
//!
//! Built twice from this one crate. `skryb-ui.exe` (src/main.rs) is what a source checkout runs.
//! `skryb_ui.dll` is the same window for an installed copy: Skryb.exe loads it and calls
//! `skryb_ui_run`, so the window is a second process of Skryb's own program and Windows lists
//! the two as one app.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;
use std::time::Duration;

use serde::{Deserialize, Serialize};
use tauri::{webview::PageLoadEvent, Emitter, Manager, PhysicalPosition, PhysicalSize};

const PAGES: [&str; 7] = ["settings", "history", "microphone", "setup", "updates", "meetings", "transcription"];
// The page shows the window once its first view has its data; this only covers a page that never does.
const SHOW_ANYWAY_AFTER: Duration = Duration::from_secs(4);
// In the updates folder: the installer's progress during an in-app update,
// and the window the old version hands over to the new one.
const PROGRESS_FILE: &str = "install-progress.json";
const WINDOW_FILE: &str = "window.json";
const BOUNDS_FILE: &str = "window-bounds.json";
const MIN_WINDOW_WIDTH: u32 = 880;
const MIN_WINDOW_HEIGHT: u32 = 600;

#[derive(Clone, Debug, PartialEq, Serialize)]
struct LaunchArgs {
    port: u16,
    token: String,
    page: String,
    native_titlebar: bool,
    /// The page and scroll the last version's window showed when it handed over.
    restored: Option<Restored>,
    #[serde(skip)]
    core_pid: Option<u32>,
    #[serde(skip)]
    updates_dir: Option<PathBuf>,
    #[serde(skip)]
    restore: bool,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
struct Restored {
    route: String,
    scroll: f64,
}

/// Where the window was and what it showed, saved by the version being replaced.
#[derive(Debug, PartialEq, Serialize, Deserialize)]
struct SavedWindow {
    route: String,
    scroll: f64,
    x: i32,
    y: i32,
    width: u32,
    height: u32,
    maximized: bool,
}

/// `skryb-ui.exe --port 12345 --token <token> --core-pid 6789 --page settings [--updates-dir <dir> [--restore]]`, as the core spawns it.
/// Flags are found by name, so Skryb.exe's own `--settings-window` ahead of them changes nothing.
fn parse_args(args: &[String]) -> LaunchArgs {
    let value = |flag: &str| {
        args.iter()
            .position(|arg| arg == flag)
            .and_then(|at| args.get(at + 1))
            .cloned()
    };
    LaunchArgs {
        port: value("--port").and_then(|port| port.parse().ok()).unwrap_or(8765),
        token: value("--token").unwrap_or_else(|| "dev".into()),
        page: value("--page")
            .filter(|page| PAGES.contains(&page.as_str()))
            .unwrap_or_else(|| "settings".into()),
        native_titlebar: cfg!(feature = "native-titlebar"),
        restored: None,
        core_pid: value("--core-pid").and_then(|pid| pid.parse().ok()),
        updates_dir: value("--updates-dir")
            .filter(|dir| !dir.is_empty() && !dir.starts_with("--"))
            .map(PathBuf::from),
        restore: args.iter().any(|arg| arg == "--restore"),
    }
}

/// The handed-over window, read once: the file is deleted so a later launch opens normally.
fn take_saved_window(updates_dir: &Path) -> Option<SavedWindow> {
    let path = updates_dir.join(WINDOW_FILE);
    let text = std::fs::read_to_string(&path).ok();
    let _ = std::fs::remove_file(&path);
    serde_json::from_str::<SavedWindow>(&text?)
        .ok()
        .filter(|saved| saved.width > 0 && saved.height > 0)
}

/// Persisted window position and size across normal restarts.
#[derive(Debug, PartialEq, Serialize, Deserialize)]
struct WindowBounds {
    x: i32,
    y: i32,
    width: u32,
    height: u32,
    maximized: bool,
}

fn load_window_bounds(dir: &Path) -> Option<WindowBounds> {
    let text = std::fs::read_to_string(dir.join(BOUNDS_FILE)).ok()?;
    serde_json::from_str::<WindowBounds>(&text)
        .ok()
        .filter(|b| b.width >= MIN_WINDOW_WIDTH && b.height >= MIN_WINDOW_HEIGHT && b.width <= 16384 && b.height <= 16384)
}

fn save_window_bounds(dir: &Path, bounds: &WindowBounds) -> std::io::Result<()> {
    std::fs::create_dir_all(dir)?;
    let partial = dir.join(format!("{BOUNDS_FILE}.partial"));
    std::fs::write(&partial, serde_json::to_vec(bounds)?)?;
    std::fs::rename(&partial, dir.join(BOUNDS_FILE))
}

fn capture_and_persist_bounds(app: &tauri::AppHandle, window: &tauri::WebviewWindow) {
    if window.is_minimized().unwrap_or(false) {
        return;
    }
    let Ok(dir) = app.path().app_local_data_dir() else {
        return;
    };
    let (Ok(position), Ok(size)) = (window.outer_position(), window.outer_size()) else {
        return;
    };
    if size.width < MIN_WINDOW_WIDTH || size.height < MIN_WINDOW_HEIGHT {
        return;
    }
    let bounds = WindowBounds {
        x: position.x,
        y: position.y,
        width: size.width,
        height: size.height,
        maximized: window.is_maximized().unwrap_or(false),
    };
    let _ = save_window_bounds(&dir, &bounds);
}

/// Written beside and renamed over, so the new version never reads half a file.
fn save_window(updates_dir: &Path, saved: &SavedWindow) -> std::io::Result<()> {
    let partial = updates_dir.join(format!("{WINDOW_FILE}.partial"));
    std::fs::write(&partial, serde_json::to_vec(saved)?)?;
    std::fs::rename(&partial, updates_dir.join(WINDOW_FILE))
}

/// The latest launch's arguments; a second launch replaces them so a reload picks up a restarted core.
struct Launch(Mutex<LaunchArgs>);

/// True once the window was hidden into warm standby so the startup fallback timer never pops it up.
struct Hidden(AtomicBool);

fn updates_dir(launch: &Launch) -> Option<PathBuf> {
    launch.0.lock().expect("launch arguments lock").updates_dir.clone()
}

#[tauri::command]
fn launch_args(launch: tauri::State<'_, Launch>) -> LaunchArgs {
    launch.0.lock().expect("launch arguments lock").clone()
}

/// Hides the warm window into low-memory standby instead of tearing down WebView2.
#[tauri::command]
fn hide_window(app: tauri::AppHandle, window: tauri::WebviewWindow, hidden: tauri::State<'_, Hidden>) {
    capture_and_persist_bounds(&app, &window);
    hidden.0.store(true, Ordering::Relaxed);
    let _ = window.hide();
    set_memory_level(&window, true);
    trim_working_set();
}

/// Brings the warm window back to normal memory priority and raises it to the front.
#[tauri::command]
fn present_window(window: tauri::WebviewWindow, hidden: tauri::State<'_, Hidden>) {
    hidden.0.store(false, Ordering::Relaxed);
    bring_forward(&window);
}

fn bring_forward(window: &tauri::WebviewWindow) {
    set_memory_level(window, false);
    let _ = window.unminimize();
    keep_in_sight(window);
    let _ = window.show();
    let _ = window.set_focus();
}

/// Lets the core bring what it opens next to the front, until the next click or key. Windows gives
/// that right to the program just clicked, which is this one, and leaves the core's window behind it.
#[tauri::command]
fn let_core_come_to_the_front(launch: tauri::State<'_, Launch>) {
    if let Some(core) = launch.0.lock().expect("launch arguments lock").core_pid {
        allow_foreground(core);
    }
}

#[cfg(windows)]
fn allow_foreground(process: u32) {
    #[link(name = "user32")]
    extern "system" {
        fn AllowSetForegroundWindow(process: u32) -> i32;
    }
    // SAFETY: takes a process id by value; for one that has ended it does nothing.
    unsafe {
        let _ = AllowSetForegroundWindow(process);
    }
}

#[cfg(not(windows))]
fn allow_foreground(_process: u32) {}

#[cfg(windows)]
fn set_memory_level(window: &tauri::WebviewWindow, low: bool) {
    use webview2_com::Microsoft::Web::WebView2::Win32::{
        ICoreWebView2_19, COREWEBVIEW2_MEMORY_USAGE_TARGET_LEVEL_LOW,
        COREWEBVIEW2_MEMORY_USAGE_TARGET_LEVEL_NORMAL,
    };
    use windows_core::Interface;

    let level = if low {
        COREWEBVIEW2_MEMORY_USAGE_TARGET_LEVEL_LOW
    } else {
        COREWEBVIEW2_MEMORY_USAGE_TARGET_LEVEL_NORMAL
    };
    let _ = window.with_webview(move |webview| unsafe {
        if let Ok(core) = webview.controller().CoreWebView2() {
            if let Ok(wv19) = core.cast::<ICoreWebView2_19>() {
                let _ = wv19.SetMemoryUsageTargetLevel(level);
            }
        }
    });
}

#[cfg(not(windows))]
fn set_memory_level(_window: &tauri::WebviewWindow, _low: bool) {}

#[cfg(windows)]
fn trim_working_set() {
    #[link(name = "kernel32")]
    extern "system" {
        fn GetCurrentProcess() -> isize;
        fn SetProcessWorkingSetSize(process: isize, min: usize, max: usize) -> i32;
    }
    // SAFETY: trims only this process's own working set with the documented (-1, -1) sentinel.
    unsafe {
        let _ = SetProcessWorkingSetSize(GetCurrentProcess(), usize::MAX, usize::MAX);
    }
}

#[cfg(not(windows))]
fn trim_working_set() {}

/// The installer's latest step as it wrote it, or nothing when no update is installing.
#[tauri::command]
fn update_progress(launch: tauri::State<'_, Launch>) -> Option<String> {
    std::fs::read_to_string(updates_dir(&launch)?.join(PROGRESS_FILE)).ok()
}

/// Saves where the window is and what it shows for the new version, then closes this one.
#[tauri::command]
fn hand_over(
    app: tauri::AppHandle,
    window: tauri::WebviewWindow,
    launch: tauri::State<'_, Launch>,
    route: String,
    scroll: f64,
) -> Result<(), String> {
    let dir = updates_dir(&launch).ok_or("this copy has no updates folder")?;
    let position = window.outer_position().map_err(|error| error.to_string())?;
    // Not inner_size: on this frameless window it counts a 30 px title bar it doesn't draw.
    let size = window.outer_size().map_err(|error| error.to_string())?;
    let saved = SavedWindow {
        route,
        scroll,
        x: position.x,
        y: position.y,
        width: size.width,
        height: size.height,
        maximized: window.is_maximized().unwrap_or(false),
    };
    save_window(&dir, &saved).map_err(|error| error.to_string())?;
    app.exit(0);
    Ok(())
}

/// Puts the new window where the old one was, before it is first shown.
fn place(window: &tauri::WebviewWindow, saved: &SavedWindow) {
    // A maximised window keeps only its place, so it maximises on the same
    // screen and un-maximises to the usual size rather than to full screen.
    if saved.maximized || !set_outer_bounds(window, saved) {
        let _ = window.set_position(PhysicalPosition::new(saved.x, saved.y));
    }
    keep_in_sight(window);
}

/// Moves a window that nobody could see to the main screen. The screen it was last on may be unplugged by now.
fn keep_in_sight(window: &tauri::WebviewWindow) {
    let (Ok(at), Ok(size), Ok(screens), Ok(Some(main))) =
        (window.outer_position(), window.outer_size(), window.available_monitors(), window.primary_monitor())
    else {
        return;
    };
    if screens.iter().any(|screen| in_sight(*screen.position(), *screen.size(), at, size.width)) {
        return;
    }
    let (corner, room) = (main.work_area().position, main.work_area().size);
    let (width, height) = (size.width.min(room.width), size.height.min(room.height));
    let (x, y) = (corner.x + (room.width - width) as i32 / 2, corner.y + (room.height - height) as i32 / 2);
    set_outer_bounds(window, &SavedWindow { route: String::new(), scroll: 0.0, x, y, width, height, maximized: false });
}

/// Whether enough of a window's top edge is on this screen to see it and to drag it by.
fn in_sight(corner: PhysicalPosition<i32>, screen: PhysicalSize<u32>, at: PhysicalPosition<i32>, width: u32) -> bool {
    const ENOUGH: i32 = 120;
    let across = (at.x + width as i32).min(corner.x + screen.width as i32) - at.x.max(corner.x);
    let down = at.y - corner.y;
    // A maximised window starts a few pixels above its screen.
    across >= ENOUGH && down > -ENOUGH / 2 && down < screen.height as i32 - ENOUGH / 2
}

/// The window's outer edges exactly as saved. Tauri's set_size takes an
/// inner size and adds a frame to it that this frameless window may or may
/// not have yet, so it came out 30 to 40 px off in the VM.
#[cfg(windows)]
fn set_outer_bounds(window: &tauri::WebviewWindow, saved: &SavedWindow) -> bool {
    #[link(name = "user32")]
    extern "system" {
        fn SetWindowPos(hwnd: isize, insert_after: isize, x: i32, y: i32, cx: i32, cy: i32, flags: u32) -> i32;
    }
    const SWP_NOZORDER: u32 = 0x0004;
    const SWP_NOACTIVATE: u32 = 0x0010;
    let (Ok(hwnd), Ok(width), Ok(height)) = (window.hwnd(), i32::try_from(saved.width), i32::try_from(saved.height)) else {
        return false;
    };
    // SAFETY: a plain Win32 call on this process's own live window handle.
    unsafe { SetWindowPos(hwnd.0 as isize, 0, saved.x, saved.y, width, height, SWP_NOZORDER | SWP_NOACTIVATE) != 0 }
}

#[cfg(not(windows))]
fn set_outer_bounds(window: &tauri::WebviewWindow, saved: &SavedWindow) -> bool {
    window.set_position(PhysicalPosition::new(saved.x, saved.y)).is_ok()
        && window.set_size(PhysicalSize::new(saved.width, saved.height)).is_ok()
}

/// For Skryb.exe (native/host/skryb.c), which calls this on its main thread and exits with the result.
#[no_mangle]
pub extern "C" fn skryb_ui_run() -> i32 {
    run();
    0
}

pub fn run() {
    let mut args = parse_args(&std::env::args().collect::<Vec<_>>());
    let saved = match (&args.updates_dir, args.restore) {
        (Some(dir), true) => take_saved_window(dir),
        _ => None,
    };
    args.restored = saved.as_ref().map(|saved| Restored {
        route: saved.route.clone(),
        scroll: saved.scroll,
    });
    // Maximising a hidden window shows it at once, so it waits for the page to load.
    let maximize_on_show = std::sync::Arc::new(AtomicBool::new(saved.as_ref().is_some_and(|saved| saved.maximized)));
    let maximize_in_setup = maximize_on_show.clone();
    tauri::Builder::default()
        .plugin(tauri_plugin_single_instance::init(|app, argv, _cwd| {
            let args = parse_args(&argv);
            *app.state::<Launch>().0.lock().expect("launch arguments lock") = args.clone();
            app.state::<Hidden>().0.store(false, Ordering::Relaxed);
            if let Some(window) = app.get_webview_window("main") {
                bring_forward(&window);
            }
            let _ = app.emit("launch", args);
        }))
        .plugin(tauri_plugin_dialog::init())
        .manage(Launch(Mutex::new(args)))
        .manage(Hidden(AtomicBool::new(false)))
        .invoke_handler(tauri::generate_handler![launch_args, update_progress, hand_over, hide_window, present_window, let_core_come_to_the_front])
        .setup(move |app| {
            if let Some(window) = app.get_webview_window("main") {
                if cfg!(feature = "native-titlebar") {
                    window.set_decorations(true)?;
                }
                let initial = saved.or_else(|| {
                    let dir = app.path().app_local_data_dir().ok()?;
                    let b = load_window_bounds(&dir)?;
                    Some(SavedWindow {
                        route: String::new(),
                        scroll: 0.0,
                        x: b.x,
                        y: b.y,
                        width: b.width,
                        height: b.height,
                        maximized: b.maximized,
                    })
                });
                if let Some(saved) = initial {
                    if saved.maximized {
                        maximize_in_setup.store(true, Ordering::Relaxed);
                    }
                    // Queued rather than run here: moving the window sends it messages
                    // the event loop can't take while setup runs, and it hung there.
                    let placed = window.clone();
                    window.run_on_main_thread(move || place(&placed, &saved))?;
                }
                let close_app = app.handle().clone();
                let close_window = window.clone();
                window.on_window_event(move |event| {
                    if matches!(event, tauri::WindowEvent::CloseRequested { .. }) {
                        capture_and_persist_bounds(&close_app, &close_window);
                    }
                });
                let handle = app.handle().clone();
                std::thread::spawn(move || {
                    std::thread::sleep(SHOW_ANYWAY_AFTER);
                    if !handle.state::<Hidden>().0.load(Ordering::Relaxed) {
                        let _ = window.show();
                    }
                });
            }
            Ok(())
        })
        .on_page_load(move |webview, payload| {
            if payload.event() == PageLoadEvent::Finished && maximize_on_show.swap(false, Ordering::Relaxed) {
                let _ = webview.window().maximize();
            }
        })
        .run(tauri::generate_context!())
        .expect("the Skryb window could not start");
}

#[cfg(test)]
mod tests {
    use super::*;

    fn argv(parts: &[&str]) -> Vec<String> {
        parts.iter().map(|part| part.to_string()).collect()
    }

    fn scratch_dir(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("skryb-ui-test-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("scratch folder");
        dir
    }

    fn window(route: &str) -> SavedWindow {
        SavedWindow { route: route.into(), scroll: 412.5, x: -1910, y: 37, width: 1240, height: 860, maximized: false }
    }

    #[test]
    fn reads_port_token_and_page_from_the_command_line() {
        let args = parse_args(&argv(&["ui.exe", "--port", "12345", "--token", "a-b_c", "--page", "history"]));
        assert_eq!((args.port, args.token.as_str(), args.page.as_str()), (12345, "a-b_c", "history"));
    }

    #[test]
    fn the_tray_can_open_the_meetings_page() {
        let args = parse_args(&argv(&["ui.exe", "--port", "1", "--token", "t", "--page", "meetings"]));
        assert_eq!(args.page.as_str(), "meetings");
    }

    #[test]
    fn a_notice_can_open_the_microphone_page_and_the_model_page() {
        for page in ["microphone", "transcription"] {
            assert_eq!(parse_args(&argv(&["ui.exe", "--port", "1", "--token", "t", "--page", page])).page.as_str(), page);
        }
    }

    #[test]
    fn falls_back_to_the_mock_defaults_and_the_settings_page() {
        let args = parse_args(&argv(&["ui.exe", "--port", "not-a-port", "--page", "nowhere", "--token"]));
        assert_eq!((args.port, args.token.as_str(), args.page.as_str()), (8765, "dev", "settings"));
    }

    #[test]
    fn the_window_knows_which_process_the_core_is_and_ignores_anything_but_a_number() {
        let told = parse_args(&argv(&["ui.exe", "--port", "1", "--token", "t", "--core-pid", "48213", "--page", "setup"]));
        assert_eq!((told.core_pid, told.page.as_str()), (Some(48213), "setup"));
        for odd in ["", "-1", "4294967296", "--page"] {
            assert_eq!(parse_args(&argv(&["ui.exe", "--core-pid", odd, "history"])).core_pid, None, "{odd}");
        }
    }

    #[test]
    fn an_installed_copy_is_told_its_updates_folder_and_whether_to_restore() {
        let args = parse_args(&argv(&[
            "ui.exe", "--port", "1", "--token", "t", "--page", "settings",
            "--updates-dir", r"C:\Users\Hüz Ö'Brien\AppData\Local\Skryb\updates", "--restore",
        ]));
        assert_eq!(args.updates_dir, Some(PathBuf::from(r"C:\Users\Hüz Ö'Brien\AppData\Local\Skryb\updates")));
        assert!(args.restore);
    }

    #[test]
    fn a_source_checkout_has_no_updates_folder_and_restores_nothing() {
        let args = parse_args(&argv(&["ui.exe", "--port", "1", "--token", "t", "--page", "settings"]));
        assert_eq!((args.updates_dir, args.restore), (None, false));
        let flag_without_folder = parse_args(&argv(&["ui.exe", "--updates-dir", "--restore"]));
        assert_eq!(flag_without_folder.updates_dir, None);
    }

    #[test]
    fn the_handed_over_window_reads_back_once_then_is_gone() {
        let dir = scratch_dir("round-trip");
        save_window(&dir, &window("/microphone")).expect("saved");

        assert_eq!(take_saved_window(&dir), Some(window("/microphone")));
        assert_eq!(take_saved_window(&dir), None);
        assert!(!dir.join("window.json.partial").exists());
    }

    #[test]
    fn a_damaged_or_empty_saved_window_opens_normally_and_is_cleared() {
        let dir = scratch_dir("damaged");
        for text in ["", "{", "null", r#"{"route":"/updates"}"#, r#"{"route":"/updates","scroll":0,"x":0,"y":0,"width":0,"height":720,"maximized":false}"#] {
            std::fs::write(dir.join("window.json"), text).expect("written");
            assert_eq!(take_saved_window(&dir), None, "{text}");
            assert!(!dir.join("window.json").exists());
        }
    }

    #[test]
    fn persisted_window_bounds_round_trip_and_reject_undersized_values() {
        let dir = scratch_dir("bounds");
        let saved = WindowBounds { x: 120, y: 80, width: 1480, height: 920, maximized: false };
        save_window_bounds(&dir, &saved).expect("saved bounds");
        assert_eq!(load_window_bounds(&dir), Some(saved));
        assert!(!dir.join("window-bounds.json.partial").exists());

        let tiny = WindowBounds { x: 0, y: 0, width: 300, height: 200, maximized: false };
        save_window_bounds(&dir, &tiny).expect("saved tiny");
        assert_eq!(load_window_bounds(&dir), None);
    }

    #[test]
    fn a_window_is_out_of_sight_once_the_screen_it_was_on_is_gone() {
        let screen = |x, y, width, height| (PhysicalPosition::new(x, y), PhysicalSize::new(width, height));
        let (main, right, left) = (screen(0, 0, 1920, 1080), screen(1920, -300, 2560, 1440), screen(-1080, -420, 1080, 1920));
        let seen = |screens: &[(PhysicalPosition<i32>, PhysicalSize<u32>)], x, y| {
            screens.iter().any(|&(corner, size)| in_sight(corner, size, PhysicalPosition::new(x, y), 1480))
        };
        assert!(seen(&[main, right], 2300, -180) && !seen(&[main], 2300, -180));
        assert!(seen(&[main, left], -1070, 900) && !seen(&[main], -1500, 80));
        // Pushed to an edge, or maximised, it stays where it is.
        assert!(seen(&[main], 1800, 40) && seen(&[main], -1360, 40) && seen(&[main], -11, -11) && seen(&[main], 200, 1019));
        assert!(!seen(&[main], 1801, 40) && !seen(&[main], -1361, 40) && !seen(&[main], 200, -61) && !seen(&[main], 200, 1021));
    }
}
