//! Safe migration of user data from legacy `VoiceToText` or Python Skryb folders into a target [`Paths`].

use std::fs;
use std::io;
use std::path::{Component, Path, PathBuf};

use crate::config::Config;
use crate::files::{is_symlink_or_junction_with_meta, patiently, read_object};
use crate::history::is_session_name;
use crate::migrations;
use crate::models::best_model_left;
use crate::paths::{Paths, expanded};
use crate::words::strip;

const PROFILE_FILES: [&str; 6] =
    ["dictionary.json", "people.json", "rule_counts.json", "vocabulary.txt", "coach_draft.json", "secrets.bin"];

/// Summary of what [`migrate_from_legacy`] moved or copied into the target profile.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MigrationReport {
    pub config_migrated: bool,
    pub files_copied: Vec<String>,
    pub sessions_copied: usize,
    pub models_copied: usize,
    pub meetings_copied: usize,
}

fn real_metadata(path: &Path) -> io::Result<Option<fs::Metadata>> {
    match fs::symlink_metadata(path) {
        Ok(meta) if is_symlink_or_junction_with_meta(path, &meta) => Ok(None),
        Ok(meta) => Ok(Some(meta)),
        Err(err) if err.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(err) => Err(err),
    }
}

fn resolve_target_path(target: &Path) -> io::Result<PathBuf> {
    let abs = std::path::absolute(target)?;
    let mut normalized = PathBuf::new();
    for component in abs.components() {
        match component {
            Component::CurDir => {}
            Component::ParentDir => {
                normalized.pop();
            }
            other => normalized.push(other),
        }
    }
    let mut tail = Vec::new();
    let mut current = normalized.as_path();
    while !current.exists() {
        if let Some(name) = current.file_name() {
            tail.push(name.to_os_string());
        } else {
            break;
        }
        let Some(parent) = current.parent() else { break };
        current = parent;
    }
    let mut resolved = if current.exists() { fs::canonicalize(current)? } else { normalized };
    for name in tail.into_iter().rev() {
        resolved.push(name);
    }
    Ok(resolved)
}

fn reject_overlapping_target(source: &Path, target: &Path) -> io::Result<()> {
    let real_source = fs::canonicalize(source)?;
    let resolved_target = resolve_target_path(target)?;
    if resolved_target.starts_with(&real_source) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "Target folder cannot be the same as or inside the source folder.",
        ));
    }
    Ok(())
}

/// Rename legacy `VoiceToText` folders to `Skryb` inside explicit parent roots when `Skryb` does not exist yet.
pub fn move_voicetotext_folders_in(
    roaming_root: &Path,
    local_root: Option<&Path>,
) -> io::Result<Vec<(PathBuf, PathBuf)>> {
    let mut moved = Vec::new();
    for root in std::iter::once(roaming_root).chain(local_root) {
        let old = root.join("VoiceToText");
        let new = root.join("Skryb");
        if !old.is_dir() || new.exists() {
            continue;
        }
        match fs::rename(&old, &new) {
            Ok(()) => {
                log::info!("Moved {} to {}", old.display(), new.display());
                moved.push((old, new));
            }
            Err(error) => {
                if !old.exists() && new.exists() {
                    moved.push((old, new));
                } else {
                    return Err(error);
                }
            }
        }
    }
    Ok(moved)
}

/// Copy and upgrade settings, dictionary, people, history, models, and optional meetings from `source` to `target`.
///
/// Existing files, sessions, models, and meeting folders in `target` are never overwritten.
/// Symlinks and Windows directory junctions are skipped, and overlapping targets are refused.
///
/// A target with a home of its own gets a copy of the history wherever `source` keeps it, never the folder itself:
/// deleting there would delete the other Skryb's.
pub fn migrate_from_legacy(
    source: &Paths,
    target: &Paths,
    app_version: &str,
    meetings: Option<(&Path, &Path)>,
) -> io::Result<MigrationReport> {
    let mut report = MigrationReport::default();
    let source_meta = match fs::symlink_metadata(&source.base) {
        Ok(meta) => {
            if is_symlink_or_junction_with_meta(&source.base, &meta) {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "Source folder cannot be a symlink or junction.",
                ));
            }
            Some(meta)
        }
        Err(err) if err.kind() == io::ErrorKind::NotFound => None,
        Err(err) => return Err(err),
    };
    if !source_meta.is_some_and(|m| m.is_dir()) {
        if let Some((from_meetings, to_meetings)) = meetings {
            report.meetings_copied = migrate_meetings(from_meetings, to_meetings)?;
        }
        return Ok(report);
    }

    reject_overlapping_target(&source.base, &target.base)?;
    reject_overlapping_target(&source.base, &target.local)?;

    fs::create_dir_all(&target.base)?;
    fs::create_dir_all(&target.local)?;

    if real_metadata(&source.models())?.is_some_and(|m| m.is_dir()) {
        report.models_copied = copy_missing_entries(&source.models(), &target.models())?;
    }

    if real_metadata(&source.config())?.is_some_and(|m| m.is_file()) && !target.config().exists() {
        fs::copy(source.config(), target.config())?;
        if let Ok(config) = Config::load(target.config(), app_version) {
            config.change(|data| {
                migrations::bring_up_to_date(data, |data| best_model_left(data, &target.models()).to_owned());
                if target.is_own_home() {
                    data.set("diagnostics.directory", "");
                }
            });
            config.save()?;
            report.config_migrated = true;
        }
    }

    for name in PROFILE_FILES {
        let from = source.base.join(name);
        let to = target.base.join(name);
        if real_metadata(&from)?.is_some_and(|m| m.is_file()) && !to.exists() {
            fs::copy(&from, &to)?;
            report.files_copied.push(name.to_owned());
        }
    }
    let dashed_counts = source.base.join("rule-counts.json");
    if real_metadata(&dashed_counts)?.is_some_and(|m| m.is_file()) && !target.rule_counts().exists() {
        fs::copy(&dashed_counts, target.rule_counts())?;
        report.files_copied.push("rule_counts.json".to_owned());
    }

    let source_diag = source.base.join("diagnostics");
    let target_diag = target.base.join("diagnostics");
    if real_metadata(&source_diag)?.is_some_and(|m| m.is_dir()) {
        report.sessions_copied = copy_missing_diagnostics(&source_diag, &target_diag, |_| true)?;
    }
    if target.is_own_home()
        && let Some(chosen) = chosen_history(source)
    {
        // Somebody else's files may lie there too.
        report.sessions_copied += copy_missing_diagnostics(&chosen, &target_diag, is_session_name)?;
    }

    if let Some((from_meetings, to_meetings)) = meetings {
        report.meetings_copied = migrate_meetings(from_meetings, to_meetings)?;
    }

    Ok(report)
}

/// The folder that the settings of `source` name for its history, if they do.
fn chosen_history(source: &Paths) -> Option<PathBuf> {
    let settings = read_object(&source.config()).ok()?;
    let chosen = strip(settings.get("diagnostics")?.get("directory")?.as_str()?);
    (!chosen.is_empty()).then(|| expanded(chosen)).filter(|folder| folder.is_dir())
}

/// Copy saved meeting folders from `source` into `target` without overwriting existing meetings.
pub fn migrate_meetings(source: &Path, target: &Path) -> io::Result<usize> {
    match fs::symlink_metadata(source) {
        Ok(meta) if is_symlink_or_junction_with_meta(source, &meta) => {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "Meetings source folder cannot be a symlink or junction.",
            ));
        }
        Ok(meta) if meta.is_dir() => {}
        Ok(_) => return Ok(0),
        Err(err) if err.kind() == io::ErrorKind::NotFound => return Ok(0),
        Err(err) => return Err(err),
    }
    reject_overlapping_target(source, target)?;
    fs::create_dir_all(target)?;
    let mut copied = 0;
    for entry in fs::read_dir(source)? {
        let entry = entry?;
        let from = entry.path();
        let Some(meta) = real_metadata(&from)? else { continue };
        if !meta.is_dir() {
            continue;
        }
        let has_transcript = real_metadata(&from.join("transcript.json"))?.is_some_and(|m| m.is_file());
        let has_journal = real_metadata(&from.join("transcript.jsonl"))?.is_some_and(|m| m.is_file());
        if !(has_transcript || has_journal) {
            continue;
        }
        let to = target.join(entry.file_name());
        if to.exists() {
            continue;
        }
        copy_whole(&from, &to)?;
        copied += 1;
    }
    Ok(copied)
}

fn copy_missing_diagnostics(source: &Path, target: &Path, is_wanted: impl Fn(&str) -> bool) -> io::Result<usize> {
    fs::create_dir_all(target)?;
    let mut sessions = 0;
    for entry in fs::read_dir(source)? {
        let entry = entry?;
        if !entry.file_name().to_str().is_some_and(&is_wanted) {
            continue;
        }
        let from = entry.path();
        let Some(meta) = real_metadata(&from)? else { continue };
        let to = target.join(entry.file_name());
        if to.exists() {
            continue;
        }
        if meta.is_dir() {
            copy_whole(&from, &to)?;
            sessions += 1;
        } else if meta.is_file() {
            copy_whole(&from, &to)?;
        }
    }
    Ok(sessions)
}

fn copy_missing_entries(source: &Path, target: &Path) -> io::Result<usize> {
    fs::create_dir_all(target)?;
    let mut copied = 0;
    for entry in fs::read_dir(source)? {
        let entry = entry?;
        let from = entry.path();
        let Some(meta) = real_metadata(&from)? else { continue };
        let to = target.join(entry.file_name());
        if to.exists() {
            continue;
        }
        if meta.is_dir() || meta.is_file() {
            copy_whole(&from, &to)?;
            copied += 1;
        }
    }
    Ok(copied)
}

/// Copies the folder or file `from` to `to`, which is there only once it is whole: the next import skips what is there.
fn copy_whole(from: &Path, to: &Path) -> io::Result<()> {
    let mut name = to.file_name().unwrap_or_default().to_os_string();
    name.push(".copying");
    let staged = to.with_file_name(name);
    let clear = || if staged.is_dir() { fs::remove_dir_all(&staged) } else { fs::remove_file(&staged) };
    let _ = clear();
    let copy = || if from.is_dir() { copy_tree(from, &staged) } else { fs::copy(from, &staged).map(drop) };
    copy().and_then(|()| patiently(|| fs::rename(&staged, to))).inspect_err(|_| drop(clear()))
}

fn copy_tree(from: &Path, to: &Path) -> io::Result<()> {
    let Some(meta) = real_metadata(from)? else { return Ok(()) };
    if !meta.is_dir() {
        return Ok(());
    }
    fs::create_dir_all(to)?;
    for entry in fs::read_dir(from)? {
        let entry = entry?;
        let src = entry.path();
        let Some(src_meta) = real_metadata(&src)? else { continue };
        let dst = to.join(entry.file_name());
        if src_meta.is_dir() {
            copy_tree(&src, &dst)?;
        } else if src_meta.is_file() {
            fs::copy(&src, &dst)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::os::windows::fs::OpenOptionsExt;
    use std::process::Command;

    use serde_json::json;

    use super::*;
    use crate::files::testing::Scratch;

    fn make_junction(link: &Path, target: &Path) {
        let status =
            Command::new("cmd").args(["/C", "mklink", "/J"]).arg(link).arg(target).status().expect("cmd mklink /J");
        assert!(status.success(), "mklink /J {} -> {} failed", link.display(), target.display());
    }

    #[test]
    fn voicetotext_folders_move_only_when_target_is_absent() {
        let root = Scratch::new();
        let roaming = root.join("Roaming");
        let local = root.join("Local");
        fs::create_dir_all(roaming.join("VoiceToText")).unwrap();
        fs::write(roaming.join("VoiceToText").join("config.json"), "{}").unwrap();
        fs::create_dir_all(local.join("VoiceToText")).unwrap();
        fs::create_dir_all(local.join("Skryb")).unwrap();

        let moved = move_voicetotext_folders_in(&roaming, Some(&local)).unwrap();
        assert_eq!(moved.len(), 1);
        assert!(roaming.join("Skryb").join("config.json").is_file());
        assert!(!roaming.join("VoiceToText").exists());
        assert!(local.join("VoiceToText").is_dir());
    }

    #[test]
    fn legacy_profile_migrates_without_overwriting_existing_target_files() {
        let root = Scratch::new();
        let source = Paths::at(root.join("VoiceToText"));
        let target = Paths::at(root.join("Skryb"));
        let src_meetings = root.join("OldMeetings");
        let dst_meetings = root.join("NewMeetings");

        fs::create_dir_all(source.base.join("diagnostics").join("20260920T080001Z-0123abcd")).unwrap();
        fs::write(
            source.config(),
            json!({
                "output": {"mode": "auto_paste", "reliable_paste": false},
                "transcription": {"model_size": "large-v3", "language": "fr"}
            })
            .to_string(),
        )
        .unwrap();
        fs::write(source.dictionary(), r#"{"version": 2, "options": {}, "rules": []}"#).unwrap();
        fs::write(source.people(), r#"{"terms": [{"written": "Sana"}], "suggestions": []}"#).unwrap();
        fs::write(source.base.join("diagnostics").join("20260920T080001Z-0123abcd").join("session.jsonl"), "{}\n")
            .unwrap();
        fs::create_dir_all(source.models().join("models--moondream--parakeet-ultra").join("refs")).unwrap();
        fs::write(source.models().join("models--moondream--parakeet-ultra").join("refs").join("main"), "abc\n")
            .unwrap();

        fs::create_dir_all(src_meetings.join("2026-10-16 Sync")).unwrap();
        fs::write(src_meetings.join("2026-10-16 Sync").join("transcript.json"), "{}").unwrap();
        fs::create_dir_all(src_meetings.join("not-a-meeting")).unwrap();

        // Pre-populate people.json in target so we verify it is never clobbered.
        fs::create_dir_all(&target.base).unwrap();
        fs::write(target.people(), r#"{"terms": [{"written": "Kept"}], "suggestions": []}"#).unwrap();

        let report = migrate_from_legacy(&source, &target, "1.0.0", Some((&src_meetings, &dst_meetings))).unwrap();
        assert!(report.config_migrated);
        assert_eq!(report.files_copied, vec!["dictionary.json"]);
        assert_eq!(report.sessions_copied, 1);
        assert_eq!(report.models_copied, 1);
        assert_eq!(report.meetings_copied, 1);

        let migrated = Config::load(target.config(), "1.0.0").unwrap();
        assert_eq!(migrated.get("output.mode"), Some(json!("paste_and_clipboard")));
        assert_eq!(migrated.get("output.reliable_paste"), None);
        assert_eq!(migrated.get("transcription.model_size"), Some(json!("parakeet-ultra")));
        assert_eq!(migrated.get("transcription.language"), Some(json!("fr")));
        assert!(fs::read_to_string(target.people()).unwrap().contains("Kept"));
        assert!(dst_meetings.join("2026-10-16 Sync").join("transcript.json").is_file());
        assert!(!dst_meetings.join("not-a-meeting").exists());
    }

    #[test]
    fn what_an_import_only_got_half_of_is_there_whole_after_the_next_one() {
        let root = Scratch::new();
        let (source, target) = (Paths::at(root.join("Python")), Paths::at(root.join("home")));
        let [there, here] = [&source, &target].map(|of| of.base.join("diagnostics").join("20260920T080001Z-0123abcd"));
        fs::create_dir_all(&there).unwrap();
        for file in ["a.flac", "session.jsonl"] {
            fs::write(there.join(file), file).unwrap();
        }
        let held = fs::File::options().read(true).share_mode(0).open(there.join("session.jsonl")).unwrap();
        assert!(migrate_from_legacy(&source, &target, "1.0.0", None).is_err());
        drop(held);
        assert!(!here.exists());
        assert_eq!(migrate_from_legacy(&source, &target, "1.0.0", None).unwrap().sessions_copied, 1);
        assert_eq!(fs::read_to_string(here.join("session.jsonl")).unwrap(), "session.jsonl");
        assert_eq!(fs::read_dir(here.parent().unwrap()).unwrap().count(), 1);
    }

    #[test]
    fn a_copy_with_a_home_of_its_own_gets_the_history_and_not_the_folder_it_lies_in() {
        const OWN: &str = "20260920T080001Z-0123abcd";
        const CHOSEN: &str = "20260921T080001Z-0123abcd";
        let root = Scratch::new();
        let source = Paths::at(root.join("Python"));
        let (chosen, meetings) = (root.join("Logs"), root.join("Meetings").display().to_string());
        for session in [source.base.join("diagnostics").join(OWN), chosen.join(CHOSEN), chosen.join("My own notes")] {
            fs::create_dir_all(&session).unwrap();
            fs::write(session.join("session.jsonl"), "{}\n").unwrap();
        }
        let config =
            json!({"diagnostics": {"directory": format!(" {}/ ", chosen.display())}, "meetings": {"folder": meetings}});
        fs::write(source.config(), config.to_string()).unwrap();

        let own = Paths::at(root.join("home"));
        let shared = Paths { base: root.join("Roaming"), local: root.join("Local") };
        for (target, directory, sessions) in
            [(&own, json!(""), vec![OWN, CHOSEN]), (&shared, config["diagnostics"]["directory"].clone(), vec![OWN])]
        {
            let report = migrate_from_legacy(&source, target, "1.0.0", None).unwrap();
            assert_eq!(report.sessions_copied, sessions.len());
            let migrated = Config::load(target.config(), "1.0.0").unwrap();
            assert_eq!(migrated.get("diagnostics.directory"), Some(directory));
            assert_eq!(migrated.get("meetings.folder"), Some(json!(meetings)));
            let copied = fs::read_dir(target.base.join("diagnostics")).unwrap();
            let mut copied: Vec<_> = copied.map(|entry| entry.unwrap().file_name().into_string().unwrap()).collect();
            copied.sort();
            assert_eq!(copied, sessions);
        }
        assert_eq!(fs::read_dir(&chosen).unwrap().count(), 2, "nothing was moved");
    }

    #[test]
    fn junctions_are_skipped_and_never_escape_source() {
        let root = Scratch::new();
        let outside = root.join("OutsideSecret");
        fs::create_dir_all(&outside).unwrap();
        fs::write(outside.join("secret.txt"), "private").unwrap();
        fs::write(outside.join("transcript.json"), "{}").unwrap();

        let source = Paths::at(root.join("VoiceToText"));
        let target = Paths::at(root.join("Skryb"));
        let src_meetings = root.join("OldMeetings");
        let dst_meetings = root.join("NewMeetings");

        fs::create_dir_all(source.base.join("diagnostics").join("real-session")).unwrap();
        fs::write(source.base.join("diagnostics").join("real-session").join("session.jsonl"), "{}\n").unwrap();
        make_junction(&source.base.join("diagnostics").join("escape-link"), &outside);
        // Also place a junction nested inside a real session folder to test copy_tree.
        make_junction(&source.base.join("diagnostics").join("real-session").join("nested-link"), &outside);

        fs::create_dir_all(source.models()).unwrap();
        make_junction(&source.models().join("escape-model"), &outside);

        fs::create_dir_all(&src_meetings).unwrap();
        make_junction(&src_meetings.join("2026-10-16 Escape"), &outside);

        let report = migrate_from_legacy(&source, &target, "1.0.0", Some((&src_meetings, &dst_meetings))).unwrap();
        assert_eq!(report.sessions_copied, 1);
        assert_eq!(report.models_copied, 0);
        assert_eq!(report.meetings_copied, 0);
        assert!(!target.base.join("diagnostics").join("escape-link").exists());
        assert!(!target.base.join("diagnostics").join("real-session").join("nested-link").exists());
        assert!(!target.models().join("escape-model").exists());
        assert!(!dst_meetings.join("2026-10-16 Escape").exists());
    }

    #[test]
    fn target_equal_to_or_nested_inside_source_is_rejected() {
        let root = Scratch::new();
        let source = Paths::at(root.join("VoiceToText"));
        fs::create_dir_all(&source.base).unwrap();

        let same = migrate_from_legacy(&source, &source, "1.0.0", None).unwrap_err();
        assert_eq!(same.kind(), io::ErrorKind::InvalidInput);

        let nested = Paths::at(source.base.join("nested").join("child"));
        let nested_err = migrate_from_legacy(&source, &nested, "1.0.0", None).unwrap_err();
        assert_eq!(nested_err.kind(), io::ErrorKind::InvalidInput);

        let src_meetings = root.join("Meetings");
        fs::create_dir_all(&src_meetings).unwrap();
        let meeting_nested = migrate_meetings(&src_meetings, &src_meetings.join("copy")).unwrap_err();
        assert_eq!(meeting_nested.kind(), io::ErrorKind::InvalidInput);
    }

    #[test]
    fn damaged_source_config_is_not_reported_as_migrated() {
        let root = Scratch::new();
        let source = Paths::at(root.join("Old"));
        let target = Paths::at(root.join("New"));
        fs::create_dir_all(&source.base).unwrap();
        fs::write(source.config(), "{ not valid json").unwrap();
        let report = migrate_from_legacy(&source, &target, "1.0.0", None).unwrap();
        assert!(!report.config_migrated);
    }
}
