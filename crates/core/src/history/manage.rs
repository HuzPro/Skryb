//! Deleting and exporting dictations.
//!
//! A deletion takes the recording and the transcript, blanks every text on the entry's line of the log, and adds a line
//! that names it as deleted. Every other line of the log stays byte for byte.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use serde_json::{Map, Value, json};

use super::ExportError;
use super::entries::{Entry, Status};
use crate::audio;
use crate::files::delete_patiently;
use crate::jsonl;
use crate::time::Stamp;

/// The only folders a session keeps an entry's files in; a line that names anything else is never acted on.
const ENTRY_FOLDERS: [&str; 2] = ["audio", "transcripts"];
/// What somebody said or saw. Older logs also have what a model that cleaned up was given and gave back.
const TEXTS: [&str; 5] = ["text", "typed_text", "cleanup_answer", "cleanup_context_before", "cleanup_window"];
const LINE_END: &[u8] = b"\r\n";

/// Returns how many entries are gone. A session whose log can't be written keeps its own listed, so that it shows.
pub(super) fn delete<'a>(root: &Path, entries: impl Iterator<Item = &'a Entry>, now: Stamp) -> usize {
    delete_checked(root, entries, now).0
}

/// Returns `(deleted_count, all_succeeded)`.
pub(super) fn delete_checked<'a>(root: &Path, entries: impl Iterator<Item = &'a Entry>, now: Stamp) -> (usize, bool) {
    let mut by_session: BTreeMap<&str, Vec<&Entry>> = BTreeMap::new();
    for entry in entries {
        by_session.entry(&entry.session).or_default().push(entry);
    }
    let mut total = 0;
    let mut all_ok = true;
    for (session, entries) in by_session {
        let (count, ok) = delete_in_session(root, session, &entries, now);
        total += count;
        all_ok &= ok;
    }
    (total, all_ok)
}

fn delete_in_session(root: &Path, session: &str, entries: &[&Entry], now: Stamp) -> (usize, bool) {
    let folder = root.join(session);
    let mut all_ok = true;
    for file in entries.iter().flat_map(|entry| [entry.audio_path(root), entry.transcript_path(root)]).flatten() {
        let deleted = match own_file(&folder, &file) {
            Ok(Some(own)) => delete_patiently(&own),
            Ok(None) => Ok(()),
            Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(()),
            Err(error) => Err(error),
        };
        if let Err(error) = deleted {
            all_ok = false;
            log::warn!("Could not delete {}: {error}", file.display());
        }
    }
    let seqs: BTreeSet<i64> = entries.iter().filter_map(|entry| entry.seq).collect();
    if seqs.is_empty() {
        return (0, all_ok);
    }
    match mark_deleted(&folder.join("session.jsonl"), &seqs, now) {
        Ok(()) => (seqs.len(), all_ok),
        Err(error) => {
            log::warn!("Could not mark history deleted in {}: {error}", folder.display());
            (0, false)
        }
    }
}

fn mark_deleted(log: &Path, seqs: &BTreeSet<i64>, now: Stamp) -> io::Result<()> {
    let at = now.utc_iso();
    jsonl::rewrite(log, |lines| {
        let mut edited = Vec::with_capacity(lines.iter().map(|line| line.len()).sum::<usize>() + 80 * seqs.len());
        for line in lines {
            match redacted(line, seqs)? {
                Some(line) => edited.extend(line),
                None => edited.extend(line),
            }
        }
        if edited.last().is_some_and(|last| *last != b'\n') {
            edited.extend(LINE_END); // a line cut short by a crash stays apart
        }
        for seq in seqs {
            edited.extend(jsonl::encoded(&json!({"event": "history_deleted", "seq": seq, "at": at}), LINE_END)?);
        }
        Ok(edited)
    })
}

/// The line without its texts, if it is a dictation of `seqs` that still has them.
fn redacted(line: &[u8], seqs: &BTreeSet<i64>) -> io::Result<Option<Vec<u8>>> {
    let Ok(mut event) = serde_json::from_slice::<Map<String, Value>>(line) else { return Ok(None) };
    let is_meant = event.get("event").and_then(Value::as_str) == Some("transcription")
        && event.get("index").and_then(Value::as_i64).is_some_and(|index| seqs.contains(&index));
    if !is_meant {
        return Ok(None);
    }
    for text in TEXTS {
        if let Some(text) = event.get_mut(text) {
            *text = "".into();
        }
    }
    event.insert("history_deleted".into(), true.into());
    let line_end = if line.ends_with(LINE_END) || !line.ends_with(b"\n") { LINE_END } else { b"\n" };
    jsonl::encoded(&event, line_end).map(Some)
}

/// `file` with every link followed, if that is an entry's file inside `session`: a link there can't lead out of it.
fn own_file(session: &Path, file: &Path) -> io::Result<Option<PathBuf>> {
    let (session, file) = (fs::canonicalize(session)?, fs::canonicalize(file)?);
    let is_own = file.strip_prefix(&session).is_ok_and(|inside| {
        let mut parts = inside.iter();
        let folder = parts.next().unwrap_or_default();
        ENTRY_FOLDERS.iter().any(|own| folder.eq_ignore_ascii_case(own)) && parts.next().is_some()
    });
    Ok(is_own.then_some(file))
}

pub(super) fn export_audio(root: &Path, entry: &Entry, destination: &Path) -> Result<(), ExportError> {
    let recording = entry.audio_path(root).ok_or(ExportError::NotOurs)?;
    let own = own_file(&root.join(&*entry.session), &recording).map_err(ExportError::Io)?;
    let recording = own.ok_or(ExportError::NotOurs)?;
    let is_flac = |path: &Path| path.extension().is_some_and(|ending| ending.eq_ignore_ascii_case("flac"));
    let copied = if is_flac(&recording) && !is_flac(destination) {
        audio::copy_as_wav(&recording, destination)
    } else {
        fs::copy(&recording, destination).map(drop)
    };
    copied.map_err(ExportError::Io)
}

/// UTF-8 with a byte order mark, so that Excel reads accents and emoji right.
pub(super) fn export_csv(entries: &[Arc<Entry>], destination: &Path) -> io::Result<()> {
    let mut sheet = String::from("\u{feff}Time,Status,Audio seconds,Transcription,Typed\r\n");
    for entry in entries {
        let status = if entry.status == Status::Done { "Done" } else { entry.status.name() };
        let (time, seconds) = (entry.at.local().iso(), format!("{:.1}", entry.audio_seconds));
        for (at, cell) in [time.as_str(), status, &seconds, &entry.text, &entry.typed].into_iter().enumerate() {
            if at > 0 {
                sheet.push(',');
            }
            push_cell(&mut sheet, cell);
        }
        sheet.push_str("\r\n");
    }
    fs::write(destination, sheet)
}

fn push_cell(sheet: &mut String, cell: &str) {
    // A cell that starts so runs as a formula when a spreadsheet opens it.
    let guard = if cell.starts_with(['=', '+', '-', '@', '\t', '\r']) { "'" } else { "" };
    if cell.contains([',', '"', '\r', '\n']) {
        sheet.extend(["\"", guard, &cell.replace('"', "\"\""), "\""]);
    } else {
        sheet.extend([guard, cell]);
    }
}

#[cfg(test)]
mod tests {
    use super::super::testing::{dictation, session};
    use super::super::{History, Status};
    use super::*;
    use crate::audio::Sound;
    use crate::files::testing::Scratch;

    const NAME: &str = "20260920T080001Z-0123abcd";
    const OLDER: &str = "20260820T080001Z-0123abcd";

    fn history(root: &Scratch) -> History {
        History::new(root.to_path_buf(), root.join("cache").join("index.json"))
    }

    fn with_files(root: &Path, name: &str, lines: &[Value]) -> PathBuf {
        let folder = session(root, name, lines);
        for index in 1..=lines.len() {
            let sound = Sound { samples: &[0.1, 0.2], rate: 16000 };
            audio::save_flac(&folder.join(format!("audio/{index:04}.flac")), sound).unwrap();
            fs::write(folder.join(format!("transcripts/{index:04}.txt")), "said").unwrap();
        }
        folder
    }

    #[test]
    fn a_deleted_dictation_leaves_nothing_of_what_was_said_and_the_other_lines_stay_as_they_were() {
        let root = Scratch::new();
        let mut secret = dictation(2, "2026-09-20T08:02:00Z", "secret plan");
        secret["cleanup_window"] = json!("secret window");
        let lines = [
            dictation(1, "2026-09-20T08:01:00Z", "first"),
            secret,
            json!({"event": "transcription", "index": 3, "text": "third", "wall_seconds": 0.123456789012345}),
        ];
        let folder = with_files(&root, NAME, &lines);
        let log = folder.join("session.jsonl");
        let before = fs::read_to_string(&log).unwrap() + "{\"event\": \"transcr";
        fs::write(&log, &before).unwrap();
        let history = history(&root);
        let entry = history.entries().iter().find(|entry| entry.text == "secret plan").unwrap().clone();
        history.delete(&entry);
        let after = fs::read_to_string(&log).unwrap();
        assert!(!after.to_lowercase().contains("secret"), "{after}");
        let (before, after): (Vec<_>, Vec<_>) = (before.split("\r\n").collect(), after.split("\r\n").collect());
        assert_eq!((after[0], after[2], after[3]), (before[0], before[2], before[3]));
        let deletion: Value = serde_json::from_str(after[4]).unwrap();
        assert_eq!((&deletion["event"], &deletion["seq"]), (&json!("history_deleted"), &json!(2)));
        assert!(!folder.join("audio/0002.flac").exists() && !folder.join("transcripts/0002.txt").exists());
        assert!(folder.join("audio/0001.flac").exists() && folder.join("transcripts/0003.txt").exists());
        assert_eq!(history.entries().len(), 2);
        assert_eq!(history.find(&entry.id()), None);
        assert_eq!(history.find(&history.entries()[0].id()).as_ref(), Some(&*history.entries()[0]));
    }

    #[test]
    fn a_log_that_names_another_file_of_its_session_does_not_get_it_deleted_or_exported() {
        let root = Scratch::new();
        let mut said = dictation(1, "2026-09-20T08:01:00Z", "x");
        said["audio_path"] = json!("session.jsonl");
        said["transcript_path"] = json!("audio");
        let folder = session(&root, NAME, &[said]);
        let history = history(&root);
        let entry = Arc::clone(&history.entries()[0]);
        assert!(matches!(history.export_audio(&entry, &root.join("copy.wav")), Err(ExportError::NotOurs)));
        history.delete(&entry);
        assert!(folder.join("session.jsonl").exists() && folder.join("audio").exists());
        assert!(history.entries().is_empty());
    }

    #[test]
    fn only_what_is_older_than_the_days_to_keep_goes() {
        let root = Scratch::new();
        with_files(
            &root,
            OLDER,
            &[dictation(1, "2026-08-20T08:00:00Z", "older"), dictation(2, "2026-08-21T08:00:00Z", "exactly")],
        );
        with_files(&root, NAME, &[dictation(1, "2026-09-20T08:00:00Z", "newer")]);
        let history = history(&root);
        let now = Stamp::parse_iso("2026-09-20T08:00:00Z").unwrap();
        assert_eq!(history.prune_at(0, now), 0);
        assert_eq!(history.prune_at(-3, now), 0);
        assert_eq!(history.prune_at(i64::MAX, now), 0);
        assert_eq!(history.prune_at(30, now), 1);
        assert_eq!(history.entries().len(), 2);
        assert_eq!(history.delete_all_checked(), (2, true));
        assert!(history.entries().is_empty());
        assert_eq!(history.delete_all_checked(), (0, true));
    }

    #[test]
    fn a_deleted_dictation_of_an_old_log_no_longer_makes_the_whole_session_be_read_each_time() {
        let root = Scratch::new();
        with_files(
            &root,
            NAME,
            &[dictation(1, "2026-09-20T08:01:00Z", "a"), dictation(2, "2026-09-20T08:02:00Z", "b")],
        );
        let history = history(&root);
        history.delete(&Arc::clone(&history.entries()[0]));
        assert!(Arc::ptr_eq(&history.entries(), &history.entries()));
    }

    #[test]
    fn an_export_is_a_wav_unless_a_flac_is_asked_for() {
        let root = Scratch::new();
        with_files(&root, NAME, &[dictation(1, "2026-09-20T08:01:00Z", "a")]);
        let history = history(&root);
        let entry = Arc::clone(&history.entries()[0]);
        for (name, start) in [("a.wav", b"RIFF"), ("a.FLAC", b"fLaC"), ("a", b"RIFF")] {
            history.export_audio(&entry, &root.join(name)).unwrap();
            assert_eq!(fs::read(root.join(name)).unwrap()[..4], *start);
        }
        let nowhere = history.export_audio(&entry, &root.join("no such folder").join("a.wav"));
        assert!(matches!(nowhere, Err(ExportError::Io(_))));
    }

    #[test]
    fn a_spreadsheet_shows_text_as_text_with_its_commas_quotes_and_lines() {
        let root = Scratch::new();
        let mut lines = vec![
            dictation(1, "2026-09-20T08:01:00Z", "=1+1"),
            dictation(2, "2026-09-20T08:00:00Z", "a, \"b\"\nc é"),
            json!({"event": "cancelled", "index": 3, "at": "2026-09-20T07:00:00Z", "audio_seconds": 0.25}),
        ];
        lines[1]["typed_text"] = json!("-x");
        session(&root, NAME, &lines);
        let history = history(&root);
        assert_eq!(history.entries()[2].status, Status::Cancelled);
        assert_eq!(history.export_csv("", &root.join("all.csv")).unwrap(), 3);
        let sheet = fs::read_to_string(root.join("all.csv")).unwrap();
        let rows: Vec<&str> = sheet.split("\r\n").collect();
        assert_eq!(rows[0], "\u{feff}Time,Status,Audio seconds,Transcription,Typed");
        assert!(rows[1].ends_with(",Done,2.5,'=1+1,'=1+1"), "{}", rows[1]);
        assert!(rows[2].ends_with(",Done,2.5,\"a, \"\"b\"\"\nc é\",'-x"), "{}", rows[2]);
        assert!(rows[3].ends_with(",Cancelled,0.2,,"), "{}", rows[3]);
        assert_eq!(history.export_csv("nothing", &root.join("none.csv")).unwrap(), 0);
    }
}
