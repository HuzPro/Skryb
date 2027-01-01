//! Tests for manual transcript corrections, 50-step undo, rollback, and external reloads.

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io;
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde_json::{Value, json};

use super::{Scratch, Sent, dt};
use crate::segmenter::Segment;
use crate::storage::list_meetings;
use crate::transcript::{Entry, TestHooks, Transcript, TranscriptError};

const LINES: [(&str, u32, f64, &str); 6] = [
    ("them", 0, 0.0, "Morning all, shall we start with the Kwik numbers?"),
    ("me", 0, 4.0, "Haan, Kwik ka dashboard ready hai."),
    ("them", 1, 8.0, "بكرة نروح السوق"),
    ("them", 0, 12.0, "“Kwik” looks good 🚀 \u{2014} kwik, KWIK, Kwiker."),
    ("me", 0, 16.0, "Okay."),
    ("them", 1, 20.0, "Okay."),
];

fn make_meeting(folder: &Path, lines: &[(&str, u32, f64, &str)]) -> Transcript {
    let t = Transcript::new(folder.to_path_buf(), dt(2026, 11, 3, 9, 30, 0), false);
    for &(track, speaker, start, text) in lines {
        t.add(track, Segment::new(start, start + 2.0, speaker), text).unwrap();
    }
    t
}

fn saved_json(folder: &Path) -> Value {
    serde_json::from_str(&fs::read_to_string(folder.join("transcript.json")).unwrap()).unwrap()
}

fn saved_md(folder: &Path) -> String {
    fs::read_to_string(folder.join("transcript.md")).unwrap()
}

#[test]
fn edit_preserves_first_heard_reverts_when_restored_and_refuses_blank_or_missing() {
    let dir = Scratch::new();
    let t = make_meeting(&dir, &LINES);

    t.edit(0, "Morning all, shall we start with the Quick numbers?").unwrap();
    t.edit(0, "  Morning all \u{2014} start with the Quick numbers?  ").unwrap();
    let line = &t.entries()[0];
    assert_eq!(line.text, "Morning all \u{2014} start with the Quick numbers?");
    assert_eq!(line.heard, LINES[0].3);
    assert!(line.edited);
    assert!(saved_md(&dir).contains("Morning all \u{2014} start with the Quick numbers?"));
    assert!(!saved_md(&dir).contains(LINES[0].3));

    t.edit(1, "Haan, Quick ka dashboard ready hai.").unwrap();
    t.edit(1, LINES[1].3).unwrap();
    assert_eq!(
        (t.entries()[1].text.as_str(), t.entries()[1].heard.as_str(), t.entries()[1].edited),
        (LINES[1].3, "", false)
    );

    let before = fs::read(dir.join("transcript.json")).unwrap();
    for blank in ["", "   ", "\n\t"] {
        assert!(matches!(t.edit(2, blank), Err(TranscriptError::Invalid(_))));
    }
    assert_eq!(fs::read(dir.join("transcript.json")).unwrap(), before);

    for bad_id in [6, 99, -1] {
        assert!(matches!(t.edit(bad_id, "Hello."), Err(TranscriptError::NotFound(_))));
        assert!(matches!(t.revert(bad_id), Err(TranscriptError::NotFound(_))));
        assert!(matches!(t.delete(bad_id), Err(TranscriptError::NotFound(_))));
        assert!(matches!(t.move_speaker(bad_id, "me:0"), Err(TranscriptError::NotFound(_))));
        assert!(matches!(t.join(bad_id), Err(TranscriptError::NotFound(_))));
    }
}

#[test]
fn revert_and_delete_update_entries_and_disk_and_refuse_unedited_or_missing() {
    let dir = Scratch::new();
    let t = make_meeting(&dir, &LINES);
    assert!(matches!(t.revert(0), Err(TranscriptError::Refused(_))));

    t.edit(3, "“Quick” looks good 🚀").unwrap();
    t.revert(3).unwrap();
    let restored = &t.entries()[3];
    assert_eq!((restored.text.as_str(), restored.heard.as_str(), restored.edited), (LINES[3].3, "", false));
    assert_eq!(saved_json(&dir)["entries"][3]["text"], LINES[3].3);

    t.delete(0).unwrap();
    t.delete(5).unwrap();
    let ids: Vec<i64> = t.entries().into_iter().map(|e| e.id).collect();
    assert_eq!(ids, [1, 2, 3, 4]);
    for id in [1, 2, 3, 4] {
        t.delete(id).unwrap();
    }
    assert!(t.entries().is_empty());
    assert_eq!(saved_json(&dir)["entries"], json!([]));
}

#[test]
fn move_speaker_supports_me_remote_new_speaker_and_rejects_unknown() {
    let dir = Scratch::new();
    let t = make_meeting(&dir, &LINES);

    t.move_speaker(3, "me:0").unwrap();
    let moved = &t.entries()[3];
    assert_eq!(
        (moved.key().as_str(), moved.speaker_key.as_str(), moved.track.as_str(), moved.speaker),
        ("me:0", "me:0", "them", 0)
    );
    assert!(saved_md(&dir).contains("**Me** [00:00:12]\n“Kwik” looks good"));
    t.move_speaker(3, "them:0").unwrap();
    assert_eq!((t.entries()[3].key().as_str(), t.entries()[3].speaker_key.as_str()), ("them:0", ""));

    t.rename("them:1", "Ines Varga").unwrap();
    t.move_speaker(4, "them:1").unwrap();
    assert_eq!(t.entries()[4].key(), "them:1");
    assert!(saved_md(&dir).contains("**Ines Varga** [00:00:16]\nOkay.\nOkay."));

    t.rename("them:2", "Rafa Quint").unwrap();
    t.move_speaker(5, "new").unwrap();
    t.move_speaker(2, "new").unwrap();
    assert_eq!(t.entries()[5].key(), "them:3");
    assert_eq!(t.entries()[2].key(), "them:4");
    assert_eq!(t.name_view().get("them:3").map(String::as_str), Some("Speaker 4"));

    for bad in ["them:7", "me:1"] {
        assert!(matches!(t.move_speaker(0, bad), Err(TranscriptError::NotFound(_))));
    }

    let remote_only_dir = Scratch::new();
    let remote_only: Vec<_> = LINES.iter().copied().filter(|l| l.0 == "them").collect();
    let tr = make_meeting(&remote_only_dir, &remote_only);
    tr.move_speaker(0, "me:0").unwrap();
    assert_eq!(tr.entries()[0].key(), "me:0");
}

#[test]
fn merge_speakers_reassigns_lines_clears_override_on_native_track_and_drops_source_name() {
    let dir = Scratch::new();
    let t = make_meeting(&dir, &LINES);
    t.rename("them:0", "Tomas Reil").unwrap();
    t.rename("them:1", "Ines Varga").unwrap();
    t.move_speaker(0, "them:1").unwrap();

    t.merge("them:1", "them:0").unwrap();
    let keys: Vec<String> = t.entries().into_iter().map(|e| e.key()).collect();
    assert_eq!(keys, ["them:0", "me:0", "them:0", "them:0", "me:0", "them:0"]);
    assert_eq!(t.entries()[0].speaker_key, "");
    assert_eq!(t.entries()[2].speaker_key, "them:0");
    assert_eq!(t.names(), BTreeMap::from([("them:0".into(), "Tomas Reil".into())]));
    assert!(!saved_md(&dir).contains("Ines Varga"));

    for (src, dst) in
        [("them:0", "them:0"), ("them:9", "them:0"), ("them:0", "them:9"), ("radio:0", "them:0"), ("", "them:0")]
    {
        assert!(matches!(t.merge(src, dst), Err(TranscriptError::Invalid(_))));
    }
}

#[test]
fn join_appends_to_line_above_preserving_heard_and_refuses_first_line() {
    let dir = Scratch::new();
    let t = make_meeting(&dir, &LINES);
    assert!(matches!(t.join(0), Err(TranscriptError::Refused(_))));

    t.edit(1, "Haan, Quick ka dashboard ready hai.").unwrap();
    t.join(2).unwrap();
    let above = &t.entries()[1];
    assert_eq!(above.text, "Haan, Quick ka dashboard ready hai. بكرة نروح السوق");
    assert_eq!(above.heard, "Haan, Kwik ka dashboard ready hai. بكرة نروح السوق");
    assert_eq!((above.key().as_str(), above.start, above.end, above.edited), ("me:0", 4.0, 10.0, true));

    t.join(5).unwrap();
    let last = t.entries().pop().unwrap();
    assert_eq!((last.id, last.text.as_str(), last.end), (4, "Okay. Okay.", 22.0));
}

#[test]
fn replace_swaps_whole_words_case_insensitively_across_unicode_and_keeps_blank_lines() {
    let dir = Scratch::new();
    let t = make_meeting(&dir, &LINES);
    assert_eq!(t.replace("kwik", "Quick").unwrap(), 3);
    let texts: Vec<String> = t.entries().into_iter().map(|e| e.text).collect();
    assert_eq!(
        texts,
        [
            "Morning all, shall we start with the Quick numbers?",
            "Haan, Quick ka dashboard ready hai.",
            "بكرة نروح السوق",
            "“Quick” looks good 🚀 \u{2014} Quick, Quick, Kwiker.",
            "Okay.",
            "Okay.",
        ]
    );

    for (text, find, replacement, after) in [
        ("بكرة نروح السوق", "السوق", "the souk", "بكرة نروح the souk"),
        ("We ship C++ and C++17.", "C++", "Rust", "We ship Rust and C++17."),
        ("Price is $5 not $50.", "$5", "$6", "Price is $6 not $50."),
        ("It’s “done” 🎉 and done-ish", "DONE", "finished", "It’s “finished” 🎉 and finished-ish"),
        ("Haan haan theek hai", "haan", "", "theek hai"),
        ("Send it to group one", "group one", r"group \1", r"Send it to group \1"),
        ("Okay okay okay.", " okay ", "fine", "fine fine fine."),
    ] {
        let d = Scratch::new();
        let tr = make_meeting(&d, &[("them", 0, 0.0, text)]);
        assert_eq!(tr.replace(find, replacement).unwrap(), 1);
        assert_eq!(tr.entries()[0].text, after);
    }

    let d_blank = Scratch::new();
    let tr = make_meeting(&d_blank, &[("them", 0, 0.0, "Um"), ("me", 0, 5.0, "Um, okay.")]);
    assert_eq!(tr.replace("um", "").unwrap(), 1);
    assert_eq!(tr.entries()[0].text, "Um");
    assert_eq!(tr.entries()[1].text, ", okay.");

    for empty in ["", "   "] {
        assert!(matches!(tr.replace(empty, "x"), Err(TranscriptError::Invalid(_))));
    }
}

#[test]
fn undo_reverses_every_correction_kind_caps_at_fifty_and_ignores_noops() {
    type Op = (&'static str, fn(&Transcript), fn(&Transcript));
    let ops: [Op; 8] = [
        ("edit", |_| {}, |t| t.edit(0, "Morning all.").unwrap()),
        ("revert", |t| t.edit(1, "Haan.").unwrap(), |t| t.revert(1).unwrap()),
        ("delete", |_| {}, |t| t.delete(5).unwrap()),
        ("move", |_| {}, |t| t.move_speaker(3, "new").unwrap()),
        ("join", |_| {}, |t| t.join(4).unwrap()),
        (
            "replace",
            |_| {},
            |t| {
                t.replace("okay", "Fine").unwrap();
            },
        ),
        ("merge", |t| t.rename("them:1", "Ines Varga").unwrap(), |t| t.merge("them:1", "them:0").unwrap()),
        ("rename", |_| {}, |t| t.rename("them:0", "Tomas Reil").unwrap()),
    ];
    for (name, prep, change) in ops {
        let dir = Scratch::new();
        let t = make_meeting(&dir, &LINES);
        prep(&t);
        let steps = t.undoable();
        let before = (t.entries(), t.names(), saved_json(&dir), saved_md(&dir));
        change(&t);
        assert_eq!(t.undoable(), steps + 1, "{name}");
        t.undo().unwrap();
        assert_eq!((t.entries(), t.names(), saved_json(&dir), saved_md(&dir)), before, "{name}");
        assert_eq!(t.undoable(), steps, "{name}");
    }

    let cap_dir = Scratch::new();
    let cap_t = make_meeting(&cap_dir, &LINES);
    for n in 0..60 {
        cap_t.edit(0, &format!("Version {n}.")).unwrap();
    }
    assert_eq!(cap_t.undoable(), 50);
    for _ in 0..50 {
        cap_t.undo().unwrap();
    }
    assert_eq!(cap_t.entries()[0].text, "Version 9.");
    assert!(matches!(cap_t.undo(), Err(TranscriptError::Refused(_))));

    let noop_dir = Scratch::new();
    let noop_t = make_meeting(&noop_dir, &LINES);
    let fixed_time = UNIX_EPOCH + Duration::from_secs(1_700_000_000);
    File::options().write(true).open(noop_dir.join("transcript.json")).unwrap().set_modified(fixed_time).unwrap();
    noop_t.edit(0, &format!("  {} ", LINES[0].3)).unwrap();
    assert_eq!(noop_t.replace("nowhere", "x").unwrap(), 0);
    noop_t.move_speaker(0, "them:0").unwrap();
    noop_t.rename("them:0", "Speaker 1").unwrap();
    assert_eq!(noop_t.undoable(), 0);
    assert_eq!(fs::metadata(noop_dir.join("transcript.json")).unwrap().modified().unwrap(), fixed_time);
}

#[test]
fn failed_save_rolls_back_state_for_every_correction_and_undo() {
    type Op = (&'static str, fn(&Transcript), fn(&Transcript) -> Result<(), TranscriptError>);
    let ops: [Op; 9] = [
        ("edit", |_| {}, |t| t.edit(0, "Morning all.")),
        ("revert", |t| t.edit(1, "Haan.").unwrap(), |t| t.revert(1)),
        ("delete", |_| {}, |t| t.delete(5)),
        ("move", |_| {}, |t| t.move_speaker(3, "new")),
        ("join", |_| {}, |t| t.join(4)),
        ("replace", |_| {}, |t| t.replace("okay", "Fine").map(|_| ())),
        ("merge", |t| t.rename("them:1", "Ines Varga").unwrap(), |t| t.merge("them:1", "them:0")),
        ("rename", |_| {}, |t| t.rename("them:0", "Tomas Reil")),
        ("undo", |t| t.edit(0, "Morning all.").unwrap(), |t| t.undo()),
    ];
    for (name, prep, change) in ops {
        let dir = Scratch::new();
        let t = make_meeting(&dir, &LINES);
        prep(&t);
        let before = (t.view(), saved_json(&dir), saved_md(&dir));
        t.set_hooks(TestHooks {
            swap: Some(Arc::new(|_, _| Err(io::Error::new(io::ErrorKind::PermissionDenied, "in use")))),
            ..TestHooks::default()
        });
        assert!(matches!(change(&t), Err(TranscriptError::Io(_))), "{name}");
        assert_eq!((t.view(), saved_json(&dir), saved_md(&dir)), before, "{name}");

        t.set_hooks(TestHooks::default());
        change(&t).unwrap();
        assert_eq!(Transcript::load(&dir).unwrap().entries(), t.entries(), "{name}");
        assert_ne!((t.view(), saved_json(&dir), saved_md(&dir)), before, "{name}");
    }
}

#[test]
fn live_add_clears_undo_never_merges_edited_line_and_never_drops_edited_mic_as_echo() {
    let dir = Scratch::new();
    let t = make_meeting(&dir, &LINES);
    t.rename("them:0", "Tomas Reil").unwrap();
    t.add("them", Segment::new(30.0, 32.0, 0), "One more thing.").unwrap();
    assert_eq!(t.undoable(), 0);
    assert!(matches!(t.undo(), Err(TranscriptError::Refused(_))));

    let d_merge = Scratch::new();
    let tm = make_meeting(&d_merge, &[("them", 0, 0.0, "First part.")]);
    tm.edit(0, "First part, corrected.").unwrap();
    tm.add("them", Segment::new(2.5, 4.0, 0), "Second part.").unwrap();
    let texts: Vec<String> = tm.entries().into_iter().map(|e| e.text).collect();
    assert_eq!(texts, ["First part, corrected.", "Second part."]);

    let d_echo = Scratch::new();
    let te = Transcript::new(d_echo.to_path_buf(), dt(2026, 11, 3, 9, 30, 0), false);
    te.add("me", Segment::new(10.1, 13.8, 0), "the tailor can come to you").unwrap();
    te.edit(0, "the tailor can come to you, right?").unwrap();
    te.add("them", Segment::new(10.0, 14.0, 1), "One of the perks of Lisbon is the tailor can come to you.").unwrap();
    let tracks: Vec<String> = te.entries().into_iter().map(|e| e.track).collect();
    assert_eq!(tracks, ["them", "me"]);
}

#[test]
fn edited_arabic_lines_clear_and_retrigger_english_and_undo_restores_english() {
    let dir = Scratch::new();
    let t = make_meeting(&dir, &LINES);
    let sent = Sent::new();
    assert_eq!(t.request_english(sent.hook()), 1);

    t.edit(2, "بكرة نروح المول").unwrap();
    sent.answer_one_prefixed(0);
    assert_eq!((t.entries()[2].english.as_str(), t.entries()[2].words.len()), ("", 0));
    sent.answer_one_prefixed(1);
    assert_eq!(t.entries()[2].english, "EN بكرة نروح المول");

    t.set_english(None);
    t.edit(2, "بكرة نروح البيت").unwrap();
    assert_eq!(t.entries()[2].english, "");
    assert_eq!(sent.lines().len(), 2);

    t.set_english(Some(sent.hook()));
    t.edit(0, "Morning all.").unwrap();
    t.join(2).unwrap();
    assert_eq!(sent.lines().len(), 3);
    assert_eq!(sent.lines()[2], "Haan, Kwik ka dashboard ready hai. بكرة نروح البيت");

    let undo_dir = Scratch::new();
    let tu = make_meeting(&undo_dir, &LINES);
    let sent2 = Sent::new();
    tu.request_english(sent2.hook());
    sent2.answer_one_prefixed(0);
    tu.replace("السوق", "المول").unwrap();
    tu.undo().unwrap();
    assert_eq!(tu.entries()[2].english, "EN بكرة نروح السوق");
    sent2.answer_one_prefixed(1);
    assert_eq!(tu.entries()[2].english, "EN بكرة نروح السوق");
}

#[test]
fn legacy_and_corrupt_correction_fields_load_safely_and_external_reload_resets_undo() {
    let legacy = Scratch::new();
    fs::write(
        legacy.join("transcript.json"),
        json!({
            "started": "2026-10-16T20:20:00",
            "names": {"them:0": "Ines Varga"},
            "entries": [
                {"id": 0, "track": "them", "speaker": 0, "start": 1.0, "end": 2.0, "text": "هلا", "english": "Hi", "words": [["هلا", "hi"]]},
                {"id": 1, "track": "me", "speaker": 0, "start": 3.0, "end": 4.0, "text": "Haan ji."},
            ],
        })
        .to_string(),
    )
    .unwrap();
    let t = Transcript::load(&legacy).unwrap();
    assert_eq!(
        t.view()["entries"][0],
        json!({
            "id": 0, "track": "them", "speaker": 0, "start": 1.0, "end": 2.0, "text": "هلا",
            "english": "Hi", "words": [["هلا", "hi"]], "heard": "", "edited": false,
            "speaker_key": "", "key": "them:0"
        })
    );

    for (extra, heard, edited, key) in [
        (json!({"speaker_key": "../them:0"}), "", false, "them:2"),
        (json!({"speaker_key": "radio:1"}), "", false, "them:2"),
        (json!({"speaker_key": 7}), "", false, "them:2"),
        (json!({"speaker_key": "them:x"}), "", false, "them:2"),
        (json!({"speaker_key": "them:2"}), "", false, "them:2"),
        (json!({"speaker_key": "me:0"}), "", false, "me:0"),
        (json!({"heard": 5, "edited": true}), "", false, "them:2"),
        (json!({"heard": "   ", "edited": true}), "", false, "them:2"),
        (json!({"heard": "Hello.", "edited": "yes"}), "", false, "them:2"),
        (json!({"heard": "Hello.", "edited": true}), "Hello.", true, "them:2"),
    ] {
        let d = Scratch::new();
        let mut entry = json!({"id": 0, "track": "them", "speaker": 2, "start": 1.0, "end": 2.0, "text": "Hi there."});
        for (k, v) in extra.as_object().unwrap() {
            entry[k] = v.clone();
        }
        fs::write(d.join("transcript.json"), json!({"entries": [entry]}).to_string()).unwrap();
        let loaded = Transcript::load(&d).unwrap().entries().pop().unwrap();
        assert_eq!((loaded.heard.as_str(), loaded.edited, loaded.key().as_str()), (heard, edited, key));
        assert!(loaded.speaker_key.is_empty() || loaded.speaker_key == "me:0");
    }

    let reload_dir = Scratch::new();
    let t1 = make_meeting(&reload_dir, &LINES);
    t1.edit(0, "Morning all.").unwrap();
    t1.reload_if_changed().unwrap();
    assert_eq!(t1.undoable(), 1);
    let other = Transcript::load(&reload_dir).unwrap();
    other.edit(1, "Written elsewhere.").unwrap();
    let bumped = SystemTime::now() + Duration::from_secs(5);
    File::options().write(true).open(reload_dir.join("transcript.json")).unwrap().set_modified(bumped).unwrap();
    t1.reload_if_changed().unwrap();
    assert_eq!(t1.entries()[0].text, "Morning all.");
    assert_eq!(t1.entries()[1].text, "Written elsewhere.");
    assert_eq!(t1.undoable(), 0);
}

#[test]
fn moved_lines_count_toward_me_talk_time_and_large_meeting_corrections_stay_fast() {
    let root = Scratch::new();
    let folder = root.join("2026-11-03 09-30 Planning");
    fs::create_dir(&folder).unwrap();
    let t = make_meeting(&folder, &LINES);
    t.merge("them:1", "me:0").unwrap();
    let summary = &list_meetings(&root)[0];
    assert_eq!((summary.speakers, summary.me_seconds, summary.talk_seconds), (2, 8.0, 12.0));

    let big_dir = Scratch::new();
    let big = Transcript::new(big_dir.to_path_buf(), dt(2026, 11, 3, 9, 30, 0), false);
    let seeded: Vec<Entry> = (0..3000)
        .map(|i| {
            Entry::new(
                i,
                if i % 3 == 0 { "me" } else { "them" },
                (i % 4) as u32,
                i as f64 * 1.8,
                i as f64 * 1.8 + 1.5,
                if i % 10 == 0 {
                    "Okay.".into()
                } else {
                    format!("Line {i}: Kwik ✓ connects \u{2014} “ठीक” {}.", i % 7)
                },
            )
        })
        .collect();
    big.seed_entries(seeded, 3000);
    big.save().unwrap();
    let original = saved_json(&big_dir);

    let start = Instant::now();
    big.edit(2999, "The very last line, corrected.").unwrap();
    assert_eq!(big.replace("okay", "Sure").unwrap(), 300);
    big.join(1501).unwrap();
    big.move_speaker(0, "new").unwrap();
    big.delete(0).unwrap();
    for _ in 0..5 {
        big.undo().unwrap();
    }
    assert!(start.elapsed().as_secs_f64() < 10.0);
    assert_eq!(saved_json(&big_dir), original);
}

#[test]
fn late_english_never_undoes_what_another_program_corrected() {
    let dir = Scratch::new();
    let t = make_meeting(&dir, &[("them", 0, 0.0, "وين المفاتيح؟"), ("them", 1, 5.0, "بكرة نروح السوق")]);
    let sent = Sent::new();
    assert_eq!(t.request_english(sent.hook()), 2);
    Transcript::load(&dir).unwrap().edit(0, "Where are they?").unwrap();
    sent.answer_one_prefixed(0);
    sent.answer_one_prefixed(1);

    let saved = Transcript::load(&dir).unwrap().entries();
    assert_eq!((saved[0].text.as_str(), saved[0].english.as_str()), ("Where are they?", ""));
    assert_eq!(saved[1].english, "EN بكرة نروح السوق");
}

#[test]
fn undoing_a_correction_keeps_the_english_other_lines_got_since() {
    let dir = Scratch::new();
    let t = make_meeting(&dir, &[("them", 0, 0.0, "Morning."), ("them", 1, 5.0, "بكرة نروح السوق")]);
    let sent = Sent::new();
    t.request_english(sent.hook());
    t.edit(0, "Good morning.").unwrap();
    sent.answer_one_prefixed(0);
    t.undo().unwrap();

    let saved = Transcript::load(&dir).unwrap().entries();
    assert_eq!((saved[0].text.as_str(), saved[1].english.as_str()), ("Morning.", "EN بكرة نروح السوق"));
}
