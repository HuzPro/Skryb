//! Tests for append-only journal, crash recovery, fsync ordering, and stale journals.

use std::fs::{self, OpenOptions};
use std::io::{self, Write};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use serde_json::{Value, json};

use super::{ARABIC_LINE, Scratch, dt};
use crate::journal::{self, JOURNAL};
use crate::query::read_meeting;
use crate::segmenter::Segment;
use crate::transcript::{Entry, TestHooks, Transcript, TranscriptError, Translation};

fn started() -> crate::time::MeetingDateTime {
    dt(2026, 12, 1, 10, 0, 7)
}

fn run_call_steps(t: &Transcript, mut check_each: impl FnMut(&Transcript)) {
    t.add("them", Segment::new(0.5, 3.0, 0), "All right, let's jump in.").unwrap();
    check_each(t);
    t.add("them", Segment::new(3.4, 6.0, 0), "First the launch board.").unwrap();
    check_each(t);
    t.add("me", Segment::new(8.1, 10.9, 0), "the tailor can come to you").unwrap();
    check_each(t);
    t.add("them", Segment::new(8.0, 11.0, 1), "One of the perks of Lisbon is the tailor can come to you.").unwrap();
    check_each(t);
    t.rename("them:1", "نادیہ رحمان").unwrap();
    check_each(t);
    t.add("me", Segment::new(8.1, 10.9, 0), "perks of Lisbon is the tailor can come to").unwrap();
    check_each(t);
    t.add("them", Segment::new(20.0, 22.0, 0), "   ").unwrap();
    check_each(t);
    t.add("me", Segment::new(30.0, 31.0, 0), "Yeah.").unwrap();
    check_each(t);
    t.add("them", Segment::new(25.0, 27.0, 2), "Yeah.").unwrap();
    check_each(t);
    t.add("them", Segment::new(30.0, 32.0, 2), &format!("{ARABIC_LINE}\nline two \u{2028} “ok” 🙂")).unwrap();
    check_each(t);
    let arabic = t.entries().pop().unwrap();
    t.annotate(
        arabic.id,
        &arabic.text,
        Translation { english: "We start the third lesson".into(), words: vec![("اليوم".into(), "today".into())] },
    );
    check_each(t);
    t.add("me", Segment::new(30.0, 31.5, 0), "Starting at the very same moment.").unwrap();
    check_each(t);
    t.rename("them:0", "Omar").unwrap();
    check_each(t);
    t.add("them", Segment::new(40.0, 41.0, 0), "See you on Friday.").unwrap();
    check_each(t);
}

fn texts_on_disk(folder: &Path) -> Vec<String> {
    Transcript::load(folder).unwrap().entries().into_iter().map(|e| e.text).collect()
}

fn saved_json(folder: &Path) -> Value {
    serde_json::from_str(&fs::read_to_string(folder.join("transcript.json")).unwrap()).unwrap()
}

#[test]
fn running_meeting_cut_off_at_any_step_recovers_every_line_and_matches_finished_whole_files() {
    for files_every in [Duration::from_secs(1_000_000), Duration::ZERO] {
        let dir = Scratch::new();
        let meeting = Transcript::new(dir.to_path_buf(), started(), true);
        meeting.set_hooks(TestHooks { files_every: Some(files_every), ..TestHooks::default() });
        run_call_steps(&meeting, |m| {
            let opened = Transcript::load(&dir).unwrap();
            assert_eq!((opened.started(), opened.entries(), opened.names()), (started(), m.entries(), m.names()));
            let q = read_meeting(&dir).unwrap();
            let q_rows: Vec<_> = q
                .lines
                .iter()
                .map(|l| (l.entry_id, l.speaker.as_str(), l.end, l.text.as_str(), l.english.as_str()))
                .collect();
            let m_entries = m.entries();
            let m_rows: Vec<_> = m_entries
                .iter()
                .map(|e| (e.id, m.label(&e.key()), e.end, e.text.as_str(), e.english.as_str()))
                .collect();
            let m_refs: Vec<_> =
                m_rows.iter().map(|(id, sp, end, tx, en)| (*id, sp.as_str(), *end, *tx, *en)).collect();
            assert_eq!(q_rows, m_refs);
        });
        assert_eq!(meeting.entries().len(), 7);
    }

    let root = Scratch::new();
    let whole_dir = root.join("whole");
    let running_dir = root.join("running");
    fs::create_dir(&whole_dir).unwrap();
    fs::create_dir(&running_dir).unwrap();
    let whole = Transcript::new(whole_dir.clone(), started(), false);
    let running = Transcript::new(running_dir.clone(), started(), true);
    run_call_steps(&whole, |_| {});
    whole.finish(0.0);
    run_call_steps(&running, |_| {});
    running.finish(0.0);

    let mut names: Vec<String> =
        fs::read_dir(&running_dir).unwrap().flatten().map(|e| e.file_name().to_string_lossy().into_owned()).collect();
    names.sort();
    assert_eq!(names, ["transcript.json", "transcript.md"]);
    for file in ["transcript.json", "transcript.md"] {
        assert_eq!(fs::read(running_dir.join(file)).unwrap(), fs::read(whole_dir.join(file)).unwrap(), "{file}");
    }
}

#[test]
fn running_meeting_appends_to_journal_without_rewriting_five_thousand_line_json() {
    let dir = Scratch::new();
    let meeting = Transcript::new(dir.to_path_buf(), started(), true);
    let seeded: Vec<Entry> = (0..5000)
        .map(|n| {
            Entry::new(
                n,
                "them",
                (n % 4) as u32,
                n as f64 * 3.6,
                n as f64 * 3.6 + 1.5,
                format!("Line {n}: the estimator ✓ connects."),
            )
        })
        .collect();
    meeting.seed_entries(seeded, 5000);
    meeting.save().unwrap();
    let before = fs::metadata(dir.join("transcript.json")).unwrap();

    for n in 5000..5010 {
        meeting
            .add(
                "them",
                Segment::new(n as f64 * 3.6, n as f64 * 3.6 + 1.5, (n % 4) as u32),
                &format!("Line {n}: the estimator ✓ connects."),
            )
            .unwrap();
    }

    let after = fs::metadata(dir.join("transcript.json")).unwrap();
    assert_eq!((after.modified().unwrap(), after.len()), (before.modified().unwrap(), before.len()));
    assert!(fs::metadata(dir.join(JOURNAL)).unwrap().len() < 10 * 400);
    let expected: Vec<String> = meeting.entries().into_iter().map(|e| e.text).collect();
    assert_eq!(texts_on_disk(&dir), expected);
}

#[test]
fn truncated_or_zero_padded_journal_line_loses_only_itself_and_subsequent_line_survives() {
    let dir = Scratch::new();
    let meeting = Transcript::new(dir.to_path_buf(), started(), true);
    for (n, said) in ["First.", "Second.", ARABIC_LINE].into_iter().enumerate() {
        meeting.add("them", Segment::new(n as f64 * 5.0, n as f64 * 5.0 + 1.0, 0), said).unwrap();
    }
    let journal_path = dir.join(JOURNAL);
    let whole = fs::read(&journal_path).unwrap();
    let last_nl = whole.iter().rposition(|&b| b == b'\n').unwrap();
    for kept in last_nl..whole.len() {
        fs::write(&journal_path, &whole[..kept]).unwrap();
        assert_eq!(texts_on_disk(&dir), ["First.", "Second."]);
        let mut padded = whole[..kept].to_vec();
        padded.resize(whole.len(), 0);
        fs::write(&journal_path, &padded).unwrap();
        assert_eq!(texts_on_disk(&dir), ["First.", "Second."]);
    }

    let d2 = Scratch::new();
    let m2 = Transcript::new(d2.to_path_buf(), started(), true);
    m2.add("them", Segment::new(0.0, 1.0, 0), "First.").unwrap();
    let mut f = OpenOptions::new().append(true).open(d2.join(JOURNAL)).unwrap();
    f.write_all(b"\n{\"id\": 1, \"track\": \"them\", \"spea").unwrap();
    drop(f);
    m2.add("them", Segment::new(5.0, 6.0, 0), "There is room again.").unwrap();
    assert_eq!(texts_on_disk(&d2), ["First.", "There is room again."]);
}

#[test]
fn running_meeting_fsyncs_before_replacing_files_on_disk() {
    let dir = Scratch::new();
    let log = Arc::new(Mutex::new(Vec::<&'static str>::new()));
    let log_sync = Arc::clone(&log);
    let log_swap = Arc::clone(&log);
    let meeting = Transcript::new(dir.to_path_buf(), started(), true);
    meeting.set_hooks(TestHooks {
        sync: Some(Arc::new(move |file| {
            let _ = file.sync_all();
            log_sync.lock().unwrap().push("on the disk");
        })),
        swap: Some(Arc::new(move |src, dst| {
            log_swap.lock().unwrap().push("replaced");
            fs::rename(src, dst)
        })),
        ..TestHooks::default()
    });
    meeting.add("them", Segment::new(0.0, 1.0, 0), "First.").unwrap();
    meeting.rename("them:0", "Omar").unwrap();
    meeting.add("them", Segment::new(5.0, 6.0, 0), "Second.").unwrap();
    meeting.finish(0.0);

    let expected: Vec<&str> = std::iter::repeat_n(["on the disk", "replaced"], 6).flatten().collect();
    assert_eq!(*log.lock().unwrap(), expected);
}

#[test]
fn stale_journal_left_open_after_finish_never_undoes_later_corrections() {
    let dir = Scratch::new();
    let meeting = Transcript::new(dir.to_path_buf(), started(), true);
    meeting.set_hooks(TestHooks { remove_journal: Some(Arc::new(|_| {})), ..TestHooks::default() });
    run_call_steps(&meeting, |_| {});
    meeting.finish(0.0);

    let first = meeting.entries()[0].id;
    let second = meeting.entries()[1].id;
    meeting.edit(first, "All right, let's begin.").unwrap();
    meeting.delete(second).unwrap();

    assert!(dir.join(JOURNAL).is_file());
    assert_eq!(Transcript::load(&dir).unwrap().entries(), meeting.entries());
    assert_eq!(meeting.entries()[0].text, "All right, let's begin.");
}

#[test]
fn edits_and_deletes_while_running_persist_across_subsequent_lines() {
    let dir = Scratch::new();
    let meeting = Transcript::new(dir.to_path_buf(), started(), true);
    run_call_steps(&meeting, |_| {});
    let last_id = meeting.entries().last().unwrap().id;
    let first_id = meeting.entries()[0].id;
    meeting.edit(last_id, "See you on Thursday.").unwrap();
    meeting.delete(first_id).unwrap();
    assert_eq!(Transcript::load(&dir).unwrap().entries(), meeting.entries());

    meeting.add("me", Segment::new(50.0, 51.0, 0), "Bye.").unwrap();
    assert_eq!(Transcript::load(&dir).unwrap().entries(), meeting.entries());
    let texts = texts_on_disk(&dir);
    assert_eq!(&texts[texts.len() - 2..], ["See you on Thursday.", "Bye."]);
}

#[test]
fn full_disk_on_finish_keeps_journal_until_reopened_and_finished() {
    let dir = Scratch::new();
    let meeting = Transcript::new(dir.to_path_buf(), started(), true);
    run_call_steps(&meeting, |_| {});
    meeting.set_hooks(TestHooks {
        write_atomic: Some(Arc::new(|_, _, _| Err(io::Error::new(io::ErrorKind::StorageFull, "disk full")))),
        ..TestHooks::default()
    });
    meeting.finish(0.0);
    assert_eq!(Transcript::load(&dir).unwrap().entries(), meeting.entries());
    assert!(!fs::read_to_string(dir.join("transcript.md")).unwrap().contains("See you on Friday."));

    Transcript::load(&dir).unwrap().finish(0.0);
    assert!(fs::read_to_string(dir.join("transcript.md")).unwrap().contains("See you on Friday."));
    assert!(saved_json(&dir).get("journal").is_none());
    assert!(!dir.join(JOURNAL).exists());
}

#[test]
fn locked_file_while_running_does_not_block_and_locked_file_on_finish_retries() {
    let dir = Scratch::new();
    let meeting = Transcript::new(dir.to_path_buf(), started(), true);
    meeting.set_hooks(TestHooks { files_every: Some(Duration::ZERO), ..TestHooks::default() });
    meeting.add("them", Segment::new(0.0, 1.0, 0), "First.").unwrap();

    meeting.set_hooks(TestHooks {
        files_every: Some(Duration::ZERO),
        swap: Some(Arc::new(|_, _| Err(io::Error::new(io::ErrorKind::PermissionDenied, "in use")))),
        ..TestHooks::default()
    });
    meeting.add("them", Segment::new(5.0, 6.0, 0), "Said while another program read the file.").unwrap();
    assert_eq!(texts_on_disk(&dir), ["First.", "Said while another program read the file."]);

    meeting.set_hooks(TestHooks { files_every: Some(Duration::ZERO), ..TestHooks::default() });
    meeting.add("them", Segment::new(10.0, 11.0, 0), "Third.").unwrap();
    assert_eq!(saved_json(&dir)["entries"].as_array().unwrap().len(), 3);

    let d2 = Scratch::new();
    let m2 = Transcript::new(d2.to_path_buf(), started(), true);
    m2.add("them", Segment::new(0.0, 1.0, 0), "First.").unwrap();
    m2.add("them", Segment::new(5.0, 6.0, 0), "Last.").unwrap();
    let attempts = Arc::new(AtomicUsize::new(0));
    let attempts_hook = Arc::clone(&attempts);
    m2.set_hooks(TestHooks {
        swap: Some(Arc::new(move |src, dst| {
            crate::files::patiently_with(10, Duration::ZERO, || {
                if attempts_hook.fetch_add(1, Ordering::SeqCst) < 3 {
                    Err(io::Error::new(io::ErrorKind::PermissionDenied, "in use"))
                } else {
                    fs::rename(src, dst)
                }
            })
        })),
        ..TestHooks::default()
    });
    m2.finish(0.0);
    assert!(fs::read_to_string(d2.join("transcript.md")).unwrap().contains("Last."));
    assert!(!d2.join(JOURNAL).exists());
}

#[test]
fn failed_journal_flush_stops_nothing_and_failed_rename_rolls_back_while_running() {
    let dir = Scratch::new();
    let meeting = Transcript::new(dir.to_path_buf(), started(), true);
    run_call_steps(&meeting, |_| {});
    journal::flush(&dir);
    journal::flush(&dir.join("missing"));
    assert_eq!(Transcript::load(&dir).unwrap().entries(), meeting.entries());

    for held in ["transcript.json", "transcript.md"] {
        let d = Scratch::new();
        let m = Transcript::new(d.to_path_buf(), started(), true);
        m.add("them", Segment::new(0.0, 1.0, 0), "First.").unwrap();
        let held_name = held.to_owned();
        m.set_hooks(TestHooks {
            swap: Some(Arc::new(move |src, dst| {
                if dst.file_name().and_then(|n| n.to_str()) == Some(held_name.as_str()) {
                    Err(io::Error::new(io::ErrorKind::PermissionDenied, "in use"))
                } else {
                    fs::rename(src, dst)
                }
            })),
            ..TestHooks::default()
        });
        assert!(matches!(m.rename("them:0", "Omar"), Err(TranscriptError::Io(_))));
        assert!(m.names().is_empty());
        m.set_hooks(TestHooks::default());
        m.add("them", Segment::new(5.0, 6.0, 0), "Second.").unwrap();
        m.finish(0.0);
        assert_eq!(saved_json(&d)["names"], json!({"them:0": "Speaker 1"}));
        assert_eq!(texts_on_disk(&d), ["First.", "Second."]);
    }
}

#[test]
fn damaged_entries_field_in_running_json_still_replays_journal_lines_and_lone_surrogates() {
    for bad_entries in [
        json!(null),
        json!(5),
        json!("abc"),
        json!({"id": 1}),
        json!([7, null, {"text": "No id."}, {"id": [], "text": "Odd."}]),
    ] {
        let dir = Scratch::new();
        let meeting = Transcript::new(dir.to_path_buf(), started(), true);
        meeting.add("them", Segment::new(0.0, 1.0, 0), "First.").unwrap();
        meeting.add("them", Segment::new(5.0, 6.0, 0), "Second.").unwrap();
        drop(meeting);
        let mut raw = saved_json(&dir);
        raw["entries"] = bad_entries;
        fs::write(dir.join("transcript.json"), raw.to_string()).unwrap();

        assert_eq!(texts_on_disk(&dir), ["Second."]);
        let lines: Vec<String> = read_meeting(&dir).unwrap().lines.into_iter().map(|l| l.text).collect();
        assert_eq!(lines, ["Second."]);
    }

    let sur = Scratch::new();
    fs::write(
        sur.join("transcript.json"),
        r#"{"started":"2026-12-01T10:00:00","names":{"them:0":"Omar \ud83d"},"entries":[{"id":0,"track":"them","speaker":0,"start":1.0,"end":2.0,"text":"Hi \ud83d\ude80 and \ud83d"}]}"#,
    )
    .unwrap();
    let loaded = Transcript::load(&sur).unwrap();
    assert_eq!(loaded.names().get("them:0").map(String::as_str), Some("Omar ?"));
    assert_eq!(loaded.entries()[0].text, "Hi 🚀 and ?");
}

#[test]
fn no_other_program_can_end_or_overwrite_a_running_meeting() {
    let dir = Scratch::new();
    let meeting = Transcript::new(dir.to_path_buf(), started(), true);
    let (json, theirs) = (dir.join("transcript.json"), dir.join("theirs.tmp"));
    let is_kept = || {
        fs::write(&theirs, r#"{"entries": []}"#).unwrap();
        fs::rename(&theirs, &json).is_err() && fs::write(&json, "{}").is_err() && fs::remove_file(&json).is_err()
    };
    meeting.add("them", Segment::new(0.0, 1.0, 0), "First.").unwrap();
    assert!(is_kept());
    assert_eq!(texts_on_disk(&dir), ["First."]);

    // Its own files still follow, and stay its own.
    meeting.set_hooks(TestHooks { files_every: Some(Duration::ZERO), ..TestHooks::default() });
    meeting.add("them", Segment::new(5.0, 6.0, 0), "Second.").unwrap();
    assert_eq!(saved_json(&dir)["entries"].as_array().unwrap().len(), 2);
    assert!(is_kept());

    // Over is over, even when the last save fails.
    meeting.set_hooks(TestHooks {
        write_atomic: Some(Arc::new(|_, _, _| Err(io::Error::new(io::ErrorKind::StorageFull, "disk full")))),
        ..TestHooks::default()
    });
    meeting.finish(6.0);
    fs::rename(&theirs, &json).unwrap();
}
