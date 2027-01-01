//! What the arguments ask for (`dictate`, `--doctor`, `--restart`, shortcuts/autostart), and what setup asks of a version.

use std::fs;
use std::os::windows::ffi::OsStrExt;
use std::path::{Path, PathBuf};

use skryb_core::files::read_object;
use skryb_core::legacy_migrate::migrate_from_legacy;
use skryb_core::models::{MEETING_MODELS, MODELS};
use skryb_core::paths::Paths;
use skryb_desktop::microphone::devices::{connected, default_microphone};
use skryb_desktop::microphone::is_blocked_by_windows;
use skryb_desktop::system::dev_install;
use skryb_download::room_at;
use skryb_place::{CHECK, HOST, Place, WINDOW};
use skryb_update::installed_versions::{NEW_IN_A_TERMINAL, NEW_SKRYB};
use skryb_update::{flush_tree_to_disk, take_over};
use windows::Win32::System::LibraryLoader::{LOAD_WITH_ALTERED_SEARCH_PATH, LoadLibraryExW};
use windows::core::PCWSTR;

use crate::{VERSION, card, engines};

/// What a version can't do without.
const NEEDED: [&str; 6] = [HOST, CHECK, WINDOW, NEW_SKRYB, NEW_IN_A_TERMINAL, "qasr.dll"];

const SHORTCUT_NAME: &str = "Skryb.lnk";

/// Parsed startup action from command-line arguments (excluding argv[0]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LaunchCommand {
    Normal,
    Restart,
    TryCard,
    /// What [`skryb_cli`] does.
    Command(Vec<String>),
    Doctor,
    CreateShortcut,
    EnableAutostart,
    DisableAutostart,
    ImportFrom(PathBuf),
}

/// Parses `args` (argv[1..]), enforcing mutual exclusion across maintenance flags and subcommands.
pub fn parse_args<S: AsRef<str>>(args: &[S]) -> Result<LaunchCommand, String> {
    if args.is_empty() {
        return Ok(LaunchCommand::Normal);
    }
    let first = args[0].as_ref();
    if first == card::TRY_CARD {
        return Ok(LaunchCommand::TryCard);
    }
    if matches!(first, "-h" | "--help") || !first.starts_with('-') {
        return Ok(LaunchCommand::Command(args.iter().map(|arg| arg.as_ref().to_owned()).collect()));
    }

    let mut chosen: Option<LaunchCommand> = None;
    let mut i = 0usize;
    while i < args.len() {
        let arg = args[i].as_ref();
        let next = match arg {
            "--doctor" => LaunchCommand::Doctor,
            "--create-shortcut" => LaunchCommand::CreateShortcut,
            "--enable-autostart" => LaunchCommand::EnableAutostart,
            "--disable-autostart" => LaunchCommand::DisableAutostart,
            "--restart" => LaunchCommand::Restart,
            "--import-from" => {
                i += 1;
                let Some(path) = args.get(i).map(|s| s.as_ref().trim()).filter(|s| !s.is_empty()) else {
                    return Err("Give the folder to import from after --import-from.".to_owned());
                };
                LaunchCommand::ImportFrom(PathBuf::from(path))
            }
            other => return Err(format!("Unknown option: {other}")),
        };
        if chosen.is_some() {
            return Err("Use only one startup option at a time.".to_owned());
        }
        chosen = Some(next);
        i += 1;
    }
    Ok(chosen.unwrap_or(LaunchCommand::Normal))
}

/// Builds a read-only diagnostics report for `--doctor` without mutating user directories.
pub fn doctor_report(paths: &Paths) -> String {
    let mut lines = Vec::new();
    lines.push(format!("Skryb {VERSION}"));
    lines.push(format!("Program: {}", Place::here().program().display()));
    lines.push(format!("This version: {}", Place::here().folder().display()));
    lines.push(format!("Settings folder: {}", paths.base.display()));
    lines.push(format!("Local data folder: {}", paths.local.display()));
    let models_dir = paths.models();
    lines.push(format!("Models folder: {}", models_dir.display()));
    let free_line = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let existing = models_dir.ancestors().find(|p| p.exists()).unwrap_or(&models_dir);
        room_at(existing).map(|bytes| format!("Free disk space: {:.1} GB", bytes as f64 / 1_000_000_000.0))
    }));
    match free_line {
        Ok(Ok(line)) => lines.push(line),
        Ok(Err(err)) => lines.push(format!("Free disk space: ERROR ({err})")),
        Err(_) => lines.push("Free disk space: ERROR (probe panicked)".to_owned()),
    }
    lines.push(format!("Config file: {}", if paths.config().is_file() { "present" } else { "not created yet" }));
    let diag_dir = read_object(&paths.config())
        .ok()
        .and_then(|obj| {
            obj.get("diagnostics")
                .and_then(|d| d.get("directory"))
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(PathBuf::from)
        })
        .unwrap_or_else(|| paths.base.join("diagnostics"));
    lines.push(format!("Session diagnostics: {}", diag_dir.display()));

    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| card::probe_for_doctor(&models_dir))) {
        Ok(hw) => {
            lines.push(format!(
                "Hardware: {} ({})",
                hw.kind.name(),
                if hw.device_name.is_empty() { "unknown" } else { &hw.device_name }
            ));
            if let Some(arch) = &hw.gfx_arch {
                lines.push(format!("GPU architecture: {arch}"));
            }
            lines.push(format!(
                "Fast native engine: {}",
                if hw.native_engine_supports() { "supported" } else { "not supported" }
            ));
            if let Some(npu) = &hw.npu {
                lines.push(format!("Intel NPU: {npu}"));
            } else if hw.has_npu {
                lines.push("Intel NPU: found (untuned)".to_owned());
            }
            if let Some(problem) = &hw.problem {
                lines.push(format!("Hardware note: {problem}"));
            }
        }
        Err(_) => lines.push("Hardware: ERROR (probe panicked)".to_owned()),
    }
    lines.push(format!("CPU diarizer supported: {}", if card::has_cpu_diarizer() { "yes" } else { "no" }));

    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| engines::descriptors_here(&models_dir))) {
        Ok(descriptors) => {
            let available: Vec<&str> = descriptors.iter().filter(|d| d.available).map(|d| d.id.name()).collect();
            let comes_along: Vec<&str> =
                descriptors.iter().filter(|d| !d.available && d.comes_along).map(|d| d.id.name()).collect();
            lines.push(format!("Available engines ({}): {}", available.len(), available.join(", ")));
            if !comes_along.is_empty() {
                lines.push(format!("Downloadable runtimes: {}", comes_along.join(", ")));
            }
        }
        Err(_) => lines.push("Available engines: ERROR (probe panicked)".to_owned()),
    }

    let installed_dict: Vec<&str> = MODELS.iter().filter(|m| m.is_installed(&models_dir)).map(|m| m.name).collect();
    let installed_meet: Vec<&str> =
        MEETING_MODELS.iter().filter(|m| m.is_installed(&models_dir)).map(|m| m.name).collect();
    lines.push(format!(
        "Installed dictation models: {}",
        if installed_dict.is_empty() { "none".to_owned() } else { installed_dict.join(", ") }
    ));
    lines.push(format!(
        "Installed meeting models: {}",
        if installed_meet.is_empty() { "none".to_owned() } else { installed_meet.join(", ") }
    ));

    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        (connected(), default_microphone(), is_blocked_by_windows())
    })) {
        Ok((mics, default_mic, blocked)) => {
            lines.push(format!("Connected microphones: {}", mics.len()));
            lines.push(format!("Default microphone: {}", default_mic.as_deref().unwrap_or("(none)")));
            lines.push(format!(
                "Windows microphone access: {}",
                if blocked { "blocked in Windows privacy settings" } else { "allowed" }
            ));
        }
        Err(_) => lines.push("Audio: ERROR (probe panicked)".to_owned()),
    }

    lines.join("\n")
}

/// Runs `--doctor` and writes the read-only diagnostics report to stdout.
pub fn run_doctor(paths: &Paths) -> i32 {
    let report = doctor_report(paths);
    println!("{report}");
    0
}

/// Fails unless the version unpacked in `version` can run, and has the disk hold it before anything starts it.
pub fn check_install_in(version: &Path) -> Result<(), String> {
    for name in NEEDED {
        let path = version.join(name);
        match fs::metadata(&path) {
            Ok(file) if file.len() > 0 => {}
            Ok(_) => return Err(format!("{} is empty.", path.display())),
            Err(error) => return Err(format!("{} can't be read: {error}", path.display())),
        }
    }
    loads(&version.join(WINDOW))?;
    flush_tree_to_disk(version).map_err(|error| format!("{} can't be read: {error}", version.display()))
}

fn loads(library: &Path) -> Result<(), String> {
    let path: Vec<u16> = library.as_os_str().encode_wide().chain([0]).collect();
    // SAFETY: the path ends in a zero. What the library runs as it is loaded is our own.
    unsafe { LoadLibraryExW(PCWSTR(path.as_ptr()), None, LOAD_WITH_ALTERED_SEARCH_PATH) }
        .map(|_| ())
        .map_err(|error| format!("{} can't be loaded: {}", library.display(), error.message()))
}

/// Has every start run `version` from now on, and the one that works today if it never comes up.
pub fn take_over_dir(version: &Path) -> Result<(), String> {
    take_over(version).map_err(|error| format!("{} can't take over: {error}", version.display()))
}

/// Copies settings, dictionary, people, sessions, and models from `source_dir` into `target` without touching `source_dir`.
pub fn run_import_from(source_dir: &Path, target: &Paths) -> Result<String, String> {
    if !source_dir.is_dir() {
        return Err(format!("{} isn't a folder on this PC.", source_dir.display()));
    }
    let source = Paths::at(source_dir);
    let report = migrate_from_legacy(&source, target, VERSION, None)
        .map_err(|err| format!("Couldn't import from {}: {err}", source_dir.display()))?;
    Ok(format!(
        "Imported from {}: config={}, files={}, sessions={}, models={}.",
        source_dir.display(),
        if report.config_migrated { "copied" } else { "kept" },
        report.files_copied.len(),
        report.sessions_copied,
        report.models_copied,
    ))
}

/// Puts Skryb in the Start Menu.
pub fn create_start_menu_shortcut(target: &Path, programs_dir: Option<&Path>) -> Result<String, String> {
    let root = match programs_dir {
        Some(dir) => dir.to_path_buf(),
        None => start_menu_programs_dir()?,
    };
    dev_install::create_shortcut(target, &root.join(SHORTCUT_NAME))
}

/// Has Windows start Skryb when the user signs in.
pub fn enable_autostart_in(target: &Path, startup_dir: Option<&Path>) -> Result<String, String> {
    let root = match startup_dir {
        Some(dir) => dir.to_path_buf(),
        None => windows_startup_dir()?,
    };
    dev_install::create_shortcut(target, &root.join(SHORTCUT_NAME))
}

pub fn disable_autostart_in(startup_dir: Option<&Path>) -> Result<String, String> {
    let root = match startup_dir {
        Some(dir) => dir.to_path_buf(),
        None => windows_startup_dir()?,
    };
    let link = root.join(SHORTCUT_NAME);
    if !link.exists() {
        return Ok("Autostart is already disabled.".to_owned());
    }
    fs::remove_file(&link).map_err(|err| format!("Couldn't turn off autostart: {err}"))?;
    Ok(format!("Removed {}", link.display()))
}

fn start_menu_programs_dir() -> Result<PathBuf, String> {
    let appdata = std::env::var_os("APPDATA").ok_or_else(|| "APPDATA is not set.".to_owned())?;
    Ok(PathBuf::from(appdata).join(r"Microsoft\Windows\Start Menu\Programs"))
}

fn windows_startup_dir() -> Result<PathBuf, String> {
    Ok(start_menu_programs_dir()?.join("Startup"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_all_maintenance_flags_cli_commands_and_enforces_mutual_exclusion() {
        assert_eq!(parse_args::<&str>(&[]), Ok(LaunchCommand::Normal));
        assert_eq!(parse_args(&["--doctor"]), Ok(LaunchCommand::Doctor));
        assert_eq!(parse_args(&["--restart"]), Ok(LaunchCommand::Restart));
        assert_eq!(parse_args(&["--create-shortcut"]), Ok(LaunchCommand::CreateShortcut));
        assert_eq!(parse_args(&["--enable-autostart"]), Ok(LaunchCommand::EnableAutostart));
        assert_eq!(parse_args(&["--disable-autostart"]), Ok(LaunchCommand::DisableAutostart));
        assert_eq!(parse_args(&["--import-from", r"C:\old"]), Ok(LaunchCommand::ImportFrom(PathBuf::from(r"C:\old"))));
        assert!(parse_args(&["--import-from"]).is_err());
        assert!(parse_args(&["--import-from", r"C:\old", "--doctor"]).is_err());
        assert_eq!(parse_args(&["--try-card", "--runtime", "driver"]), Ok(LaunchCommand::TryCard));
        for command in [&["dictate", "toggle"][..], &["meetings", "list"], &["--help"], &["no-such-command"]] {
            let all = command.iter().map(|&word| word.to_owned()).collect();
            assert_eq!(parse_args(command), Ok(LaunchCommand::Command(all)));
        }

        // Mutual exclusion across maintenance flags.
        assert!(parse_args(&["--doctor", "--restart"]).is_err());
        assert!(parse_args(&["--enable-autostart", "--disable-autostart"]).is_err());
        assert!(parse_args(&["--create-shortcut", "--doctor"]).is_err());

        // Unknown flags are rejected.
        assert!(parse_args(&["--not-a-real-flag"]).is_err());
    }

    #[test]
    fn a_version_that_lacks_a_file_or_has_one_that_cannot_run_does_not_take_over() {
        let version = crate::testing::home("check-install").join("0.43.0");
        for name in NEEDED {
            let missing = check_install_in(&version).unwrap_err();
            assert!(missing.contains(name) && missing.contains("can't be read"), "{missing}");
            fs::create_dir_all(version.join(name).parent().unwrap()).unwrap();
            fs::write(version.join(name), b"half a file").unwrap();
        }
        let broken = check_install_in(&version).unwrap_err();
        assert!(broken.contains(WINDOW) && broken.contains("can't be loaded"), "{broken}");
        fs::write(version.join(HOST), b"").unwrap();
        assert!(check_install_in(&version).unwrap_err().contains("is empty"));
        let _ = fs::remove_dir_all(version.parent().unwrap());
    }

    #[test]
    fn disable_autostart_in_temp_dir_is_idempotent_and_isolated() {
        let dir = crate::testing::home("cli-autostart");
        fs::create_dir_all(&dir).unwrap();
        let link = dir.join(SHORTCUT_NAME);
        fs::write(&link, b"shortcut").unwrap();

        disable_autostart_in(Some(&dir)).unwrap();
        assert!(!link.exists());
        // Second call succeeds cleanly when already absent.
        disable_autostart_in(Some(&dir)).unwrap();

        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn doctor_report_is_read_only_against_isolated_home() {
        let dir = crate::testing::home("cli-doctor");
        let paths = Paths::at(&dir);
        let report = doctor_report(&paths);
        assert!(report.contains("Skryb"));
        assert!(report.contains("Free disk space:"));
        assert!(report.contains("Session diagnostics:"));
        assert!(report.contains("Hardware:"));
        assert!(report.contains("Fast native engine:"));
        assert!(report.contains("Available engines"));
        assert!(report.contains("Default microphone:"));
        assert!(!paths.config().exists(), "--doctor must stay read-only");
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn import_from_copies_profile_without_modifying_source() {
        let dir = crate::testing::home("cli-import-from");
        let src = dir.join("old-skryb");
        let dst = dir.join("new-skryb");
        fs::create_dir_all(&src).unwrap();
        fs::write(src.join("config.json"), r#"{"transcription":{"language":"ur"}}"#).unwrap();
        fs::write(src.join("people.json"), r#"{"terms":[{"written":"Sana"}],"suggestions":[]}"#).unwrap();

        let target = Paths::at(&dst);
        let msg = run_import_from(&src, &target).unwrap();
        assert!(msg.contains("config=copied"));
        assert!(target.config().is_file());
        assert!(target.people().is_file());
        // Source stays completely untouched.
        assert!(src.join("config.json").is_file());
        assert!(src.join("people.json").is_file());

        let _ = fs::remove_dir_all(dir);
    }
}
