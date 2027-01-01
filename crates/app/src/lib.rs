//! Skryb: puts the parts together and runs them.

mod app;
mod card;
mod cli_flags;
mod dictation;
mod engines;
mod host;
mod icon;
mod meetings;
mod notices;
mod openvino_bridge;
mod setup;
#[cfg(test)]
mod testing;
mod updates;
mod words;

use std::hash::{DefaultHasher, Hash, Hasher};
use std::io::Write;
use std::panic::PanicHookInfo;
use std::sync::mpsc::channel;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use skryb_core::api::Api;
use skryb_core::legacy_migrate::move_voicetotext_folders_in;
use skryb_core::models::Engine;
use skryb_core::paths::Paths;
use skryb_core::state::AppState;
use skryb_core::time::Stamp;
use skryb_core::{Core, in_words, session_log};
use skryb_desktop::system::{
    self, ANSWER_WAIT, LaunchSignal, LockOutcome, SingleInstance, attach_parent_console, dev_install,
    take_instance_lock,
};
use skryb_desktop::tray::{Tray, keep_shown};
use skryb_place::Place;
use skryb_text::text_step_is_under_way;
use skryb_update::installed_versions::{coming_up_name, it_works};
use windows::Win32::System::Performance::{QueryPerformanceCounter, QueryPerformanceFrequency};
use windows::Win32::UI::WindowsAndMessaging::{
    MB_ICONERROR, MB_ICONWARNING, MB_OK, MB_SETFOREGROUND, MB_TOPMOST, MESSAGEBOX_STYLE, MessageBoxW,
};
use windows::core::{HSTRING, PCWSTR, w};

use app::{App, EarlyShortcuts};
use cli_flags::LaunchCommand;
use engines::Engines;
use host::WindowHost;
use notices::Notices;
use setup::{Setup, has_its_model};
use words::Words;

/// What this build has to run models with.
pub const ENGINES: [Engine; 14] = engines::ALL_ENGINES;

/// `SKRYB_VERSION` is for building something to try an update with (scripts/build_installer.ps1).
pub(crate) const VERSION: &str = match option_env!("SKRYB_VERSION") {
    Some(version) => version,
    None => env!("CARGO_PKG_VERSION"),
};
const STUCK: &str = "Skryb is already open but it's stuck, and it couldn't be closed. End it in Task Manager, then open \
                     Skryb again.";

const BROKE: &str = "Something in Skryb itself went wrong, so it had to stop. Try opening it again.";

/// What an installed Skryb ran as up to 0.18, in the folder of its program.
const PROGRAM_UP_TO_018: &str = "pythonw.exe";
/// Explorer notes a new icon a moment after it is shown.
const BETWEEN_TRAY_LOOKS: Duration = Duration::from_millis(500);
const TRAY_LOOKS: u32 = 20;

/// A lock that a panic elsewhere doesn't take away.
pub fn unpoisoned<T: ?Sized>(lock: &Mutex<T>) -> MutexGuard<'_, T> {
    lock.lock().unwrap_or_else(PoisonError::into_inner)
}

pub fn in_background(name: &str, work: impl FnOnce() + Send + 'static) {
    if let Err(error) = std::thread::Builder::new().name(name.into()).spawn(work) {
        log::error!("There is no thread for {name}: {error}");
    }
}

/// Runs what the arguments of this process ask for, and returns what it is to exit with.
///
/// `has_terminal` is true for the program that is started in one. `began` is Windows' performance counter as the process
/// started, if that is known.
pub fn start(has_terminal: bool, began: Option<i64>) -> i32 {
    let (started, clock) = (Stamp::now(), began.and_then(moment_of).unwrap_or_else(Instant::now));
    let raw_args: Vec<String> = std::env::args().skip(1).collect();
    let asked = cli_flags::parse_args(&raw_args);
    if has_terminal {
        skryb_cli::speak_utf8();
    } else if !matches!(asked, Ok(LaunchCommand::Normal | LaunchCommand::Restart | LaunchCommand::TryCard)) {
        attach_parent_console();
    }
    let command = match asked {
        Ok(command) => command,
        Err(error) => {
            eprintln!("{error}");
            return ended(2);
        }
    };
    let restarting = match command {
        LaunchCommand::Normal | LaunchCommand::Restart if has_terminal => {
            // Windows knows Skryb's place on the taskbar and by the clock by the program that has no terminal.
            let args: Vec<&str> = raw_args.iter().map(String::as_str).collect();
            return maintained(
                dev_install::start_another_copy(&Place::here().program(), &args)
                    .map(|_| String::new())
                    .map_err(|error| format!("Couldn't start Skryb: {error}")),
            );
        }
        LaunchCommand::Normal => false,
        LaunchCommand::Restart => true,
        LaunchCommand::TryCard => {
            card::try_card();
            return ended(0);
        }
        LaunchCommand::Command(all) => return ended(with_paths(|paths| skryb_cli::run_cli(&all, paths))),
        LaunchCommand::Doctor => return ended(with_paths(cli_flags::run_doctor)),
        LaunchCommand::CreateShortcut => {
            return maintained(cli_flags::create_start_menu_shortcut(&Place::here().program(), None));
        }
        LaunchCommand::EnableAutostart => {
            return maintained(cli_flags::enable_autostart_in(&Place::here().program(), None));
        }
        LaunchCommand::DisableAutostart => return maintained(cli_flags::disable_autostart_in(None)),
        LaunchCommand::ImportFrom(source) => {
            return maintained(paths_with_old_settings().and_then(|paths| cli_flags::run_import_from(&source, &paths)));
        }
    };

    let _ = system::stay_at_full_speed();
    system::become_dpi_aware();
    std::panic::set_hook(Box::new(note_panic));
    let tell = |why: &str| say_in_a_box(w!("Skryb had a problem"), why, MB_ICONERROR | MB_TOPMOST);
    let ended = told_if_it_fails(|| run(started, clock, restarting), tell);
    system::exit_now(u32::from(ended.is_err()));
}

/// What last panicked, for the box that says so: before the log is there nothing else has it.
static LAST_PANIC: Mutex<String> = Mutex::new(String::new());

fn note_panic(panic: &PanicHookInfo) {
    let place = panic.location().map(ToString::to_string).unwrap_or_default();
    // What it says there can quote what was dictated.
    let said = match text_step_is_under_way() {
        true => format!("a step of the text clean-up panicked at {place}"),
        false => panic.to_string(),
    };
    log::error!("{said}\n{}", std::backtrace::Backtrace::force_capture());
    *unpoisoned(&LAST_PANIC) = said;
    log::logger().flush();
}

/// Runs Skryb and tells why it can't go on, also when that is a mistake in Skryb itself.
fn told_if_it_fails(run: impl FnOnce() -> Result<(), String>, tell: impl FnOnce(&str)) -> Result<(), ()> {
    let ended = std::panic::catch_unwind(std::panic::AssertUnwindSafe(run));
    ended.unwrap_or_else(|_| Err(format!("{BROKE}\n\n{}", unpoisoned(&LAST_PANIC)))).map_err(|why| {
        log::error!("Skryb can't start: {why}");
        log::logger().flush();
        tell(&why);
    })
}

/// For `skryb-check.exe`, which setup asks about the version it has just unpacked: `check` whether it can run, and then
/// `take-over`. The card is tried in that program too.
pub fn check() -> i32 {
    let version = Place::here().folder();
    let first = std::env::args().nth(1).unwrap_or_default();
    match first.as_str() {
        card::TRY_CARD => {
            card::try_card();
            ended(0)
        }
        "check" => maintained(cli_flags::check_install_in(version).map(|()| "Skryb can run.".to_owned())),
        "take-over" => maintained(cli_flags::take_over_dir(version).map(|()| "Skryb starts this version.".to_owned())),
        _ => maintained(Err("This program is for Skryb's setup.".to_owned())),
    }
}

fn moment_of(counter: i64) -> Option<Instant> {
    let (mut now, mut a_second) = (0, 0);
    // SAFETY: both are only written to.
    unsafe { QueryPerformanceCounter(&mut now).and_then(|()| QueryPerformanceFrequency(&mut a_second)) }.ok()?;
    let ago = Duration::try_from_secs_f64((now - counter) as f64 / a_second as f64).ok()?;
    Instant::now().checked_sub(ago)
}

fn with_paths(command: impl FnOnce(&Paths) -> i32) -> i32 {
    match Paths::from_env() {
        Ok(paths) => command(&paths),
        Err(error) => {
            eprintln!("{}", in_words(&error));
            1
        }
    }
}

fn ended(code: i32) -> i32 {
    let _ = std::io::stdout().flush();
    let _ = std::io::stderr().flush();
    code
}

fn maintained(result: Result<String, String>) -> i32 {
    match result {
        Ok(said) if said.is_empty() => 0,
        Ok(said) => {
            println!("{said}");
            ended(0)
        }
        Err(error) => {
            eprintln!("{error}");
            ended(1)
        }
    }
}

fn run(started: Stamp, clock: Instant, restarting: bool) -> Result<(), String> {
    let coming_up_guard = hold_coming_up_mutex();
    let paths = paths_with_old_settings()?;
    let names = Names::new(&paths);
    let Some(_instance) = only_copy(&paths, &names, restarting)? else { return Ok(()) };
    if std::env::var_os("GPU_RESOURCE_CACHE_SIZE").is_none() {
        // SAFETY: no other thread is there yet. AMD's runtime reads it as it is loaded.
        unsafe { std::env::set_var("GPU_RESOURCE_CACHE_SIZE", "0") };
    }
    let is_new = !paths.config().exists();
    let core = Arc::new(Core::open(paths, VERSION, started, &ENGINES).map_err(|error| in_words(&error))?);
    let needs_setup = is_new || !has_its_model(&core);
    // Before anything that can wait: a press from here on counts, however long the rest takes.
    let shortcuts = EarlyShortcuts::listen(&core, needs_setup);
    if let Err(error) = session_log::start(core.session.folder()) {
        say(&in_words(&error));
    }
    log::info!("session-start id={} version={VERSION}", core.session.id());
    let after = move || clock.elapsed().as_secs_f64() * 1000.0;

    // The model takes longest, so it goes first. What comes of it waits for everybody who wants to know.
    let words = Arc::new(Words::new(&core.paths));
    let engines = Arc::new(Engines::new(Arc::clone(&core), Arc::clone(&words)));
    let app_for_hw: Arc<std::sync::OnceLock<std::sync::Weak<App>>> = Arc::new(std::sync::OnceLock::new());
    let hw_slot = Arc::clone(&app_for_hw);
    engines.attach_hardware_files(move || {
        if let Some(app) = hw_slot.get().and_then(std::sync::Weak::upgrade) {
            app.publish_hardware();
            if !app.setup.is_open() {
                let swap_app = Arc::clone(&app);
                in_background("hw-model-swap", move || swap_app.swap_model());
            }
        }
    });
    let (everybody_is_there, wait) = channel::<Arc<App>>();
    let first = Arc::clone(&engines);
    in_background("model-load", move || {
        let loaded = (!needs_setup).then(|| first.load());
        let Ok(app) = wait.recv() else { return };
        let loaded = loaded.unwrap_or_else(|| {
            app.setup.wait_until_done();
            app.parts.overlay.model_loading(true);
            first.end_trial();
            first.load()
        });
        first.install_first(loaded);
        app.publish_hardware();
        app.dictations.ask(dictation::Ask::StreamingReady);
        app.parts.overlay.model_loading(false);
        log::info!("Ready to transcribe after {:.0} ms.", after());
        first.warm_up_in_background();
    });

    let app = App::new(Arc::clone(&core), engines, words, Setup::new(needs_setup))?;
    let _ = app_for_hw.set(Arc::downgrade(&app));
    app.parts.overlay.model_loading(!needs_setup);
    let tray = {
        let (asked, picking) = (Arc::clone(&app), Arc::clone(&app));
        let on_event = move |event| picking.picked(event);
        let (state, label) = match needs_setup {
            true => (AppState::Idle, setup::NOT_SET_UP),
            false => (AppState::Loading, icon::label_of(AppState::Loading)),
        };
        Tray::new(state, label, move || asked.menu(), on_event)?
    };
    app.show_icon(tray.handle());
    tray.handle().set_visible(true);
    let notices = Notices::start(&app);
    app.attach_notices(notices);
    keep_tray_shown_from_018();
    app.listen_for_shortcuts(shortcuts);
    if let Some(version) = Place::here().version() {
        it_works(version);
    }
    drop(coming_up_guard);
    log::info!("The icon is there and the shortcuts work after {:.0} ms.", after());

    updates::attach_if_installed(&app);
    let api = Api::start(Arc::clone(&core), Arc::new(WindowHost(Arc::clone(&app))), needs_setup)
        .map_err(|error| in_words(&error))?;
    app.serve(api);
    if needs_setup {
        app.engines.bring_hardware_files();
        app.set_up();
    }
    app.catch_up_once_ready();
    let _ = everybody_is_there.send(Arc::clone(&app));

    updates::start(&app);
    let _signal = answer_launches(&names, &app, &tray);
    app.watch_engine_device();
    app.rest_when_quiet();
    let watching = Arc::clone(&app);
    in_background("microphones", move || watching.watch_for_microphones());
    if let Err(error) = core.config.save_if_changed() {
        log::warn!("The settings aren't saved: {error}");
    }
    log::info!("Everything else is there after {:.0} ms.", after());

    tray.run();
    drop(tray);
    app.say_goodbye();
    Ok(())
}

/// What the copies of Skryb on this PC know each other by. One with a home of its own is by itself.
struct Names {
    instance: String,
    asked: String,
    answered: String,
}

impl Names {
    fn new(paths: &Paths) -> Self {
        let own = paths.is_own_home().then(|| {
            let mut hasher = DefaultHasher::new();
            paths.base.as_os_str().to_ascii_lowercase().hash(&mut hasher);
            format!("-{:016x}", hasher.finish())
        });
        let own = own.unwrap_or_default();
        Self {
            instance: format!(r"Local\Skryb{own}"),
            asked: format!(r"Local\Skryb-launched-again{own}"),
            answered: format!(r"Local\Skryb-launch-answered{own}"),
        }
    }
}

/// The right to run, or nothing when the copy already running has answered for this launch.
fn only_copy(paths: &Paths, names: &Names, restarting: bool) -> Result<Option<SingleInstance>, String> {
    let noted = paths.base.join("running.pid");
    match take_instance_lock(&names.instance, &names.asked, &names.answered, &noted, restarting, ANSWER_WAIT) {
        Ok(LockOutcome::Acquired(instance)) => Ok(Some(instance)),
        Ok(LockOutcome::HandedOff) => Ok(None),
        Ok(LockOutcome::Blocked) => Err(STUCK.to_owned()),
        Err(error) => Err(error.message()),
    }
}

/// What tells the next start that this version is still coming up.
fn hold_coming_up_mutex() -> Option<SingleInstance> {
    let version = Place::here().version()?.file_name()?.to_str()?;
    SingleInstance::hold(&coming_up_name(version)).ok()
}

fn keep_tray_shown_from_018() {
    let program = Place::here().program();
    if Place::here().app().is_none() {
        return;
    }
    in_background("tray-place", move || {
        let before = [program.with_file_name(PROGRAM_UP_TO_018)];
        for _ in 0..TRAY_LOOKS {
            std::thread::sleep(BETWEEN_TRAY_LOOKS);
            if keep_shown(&before, &program) {
                return;
            }
        }
    });
}

/// Where everything is kept, with what is still there from when Skryb was called VoiceToText moved in first.
///
/// Anything written before that would make the new folder, and then the old one is never moved.
fn paths_with_old_settings() -> Result<Paths, String> {
    let paths = Paths::from_env().map_err(|error| in_words(&error))?;
    let Some(roaming_root) = paths.base.parent().filter(|_| !paths.is_own_home()) else { return Ok(paths) };
    let local_root = paths.local.parent().filter(|p| *p != roaming_root);
    move_voicetotext_folders_in(roaming_root, local_root).map_err(|err| {
        format!(
            "Skryb couldn't bring over your settings and models from VoiceToText. Close VoiceToText if it's open, then open Skryb again. {}",
            in_words(&err)
        )
    })?;
    Ok(paths)
}

/// Opening Skryb again shows the window of the copy that runs.
fn answer_launches(names: &Names, app: &Arc<App>, tray: &Tray) -> Option<LaunchSignal> {
    let answering = Arc::new(LaunchSignal::new(&names.asked, &names.answered).ok()?);
    let mut signal = LaunchSignal::new(&names.asked, &names.answered).ok()?;
    let (app, tray) = (Arc::clone(app), Mutex::new(tray.handle()));
    let answer = move || {
        let (app, answering) = (Arc::clone(&app), Arc::clone(&answering));
        // On the icon's thread, as only that shows that this copy isn't stuck.
        unpoisoned(&tray).call(move || {
            answering.answer();
            if let Some(updater) = app.updater() {
                updater.check_now();
                app.show_page("updates");
            } else {
                app.show_page("settings");
            }
        });
    };
    signal.when_asked(answer).inspect_err(|error| log::warn!("Opening Skryb again shows nothing: {error}")).ok()?;
    Some(signal)
}

/// Before the icon is there, a box is the only way to say something.
pub fn say(message: &str) {
    say_in_a_box(w!("Skryb"), message, MB_ICONWARNING);
}

/// Not in a test: that runs on a PC that somebody is using.
fn say_in_a_box(title: PCWSTR, message: &str, kind: MESSAGEBOX_STYLE) {
    if !cfg!(test) {
        // SAFETY: the texts outlive the call.
        unsafe { MessageBoxW(None, &HSTRING::from(message), title, MB_OK | MB_SETFOREGROUND | kind) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_start_that_fails_is_told_once_also_when_it_panics() {
        type Start = fn() -> Result<(), String>;
        let fails: [(Start, &str); 3] = [
            (|| Err("The disk is full.".into()), "The disk is full."),
            (|| panic!("a mistake"), BROKE),
            (|| std::panic::panic_any(7), BROKE),
        ];
        for (start, why) in fails {
            let mut told = Vec::new();
            assert!(told_if_it_fails(start, |why| told.push(why.to_owned())).is_err());
            assert_eq!(told.len(), 1);
            assert!(told[0].starts_with(why), "{told:?}");
        }
        assert!(told_if_it_fails(|| Ok(()), |why| panic!("nothing to tell: {why}")).is_ok());
    }
}
