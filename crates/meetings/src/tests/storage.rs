//! Tests for meeting folder storage, naming, renames, listing, and summary cache.

use std::fs::{self, File};
use std::io;
use std::os::windows::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use serde_json::json;

use super::{Scratch, Sent, create_meeting, dt};
use crate::segmenter::Segment;
use crate::storage::{
    MeetingSummaryCache, default_meetings_folder_with, list_meetings, meeting_folder, new_meeting_folder,
    rename_meeting, rename_meeting_with,
};
use crate::transcript::Transcript;

#[test]
fn default_meetings_folder_picks_d_drive_or_documents() {
    assert_eq!(default_meetings_folder_with(|_| true, None), PathBuf::from(r"D:\Meetings"));
    let home = Scratch::new();
    assert_eq!(default_meetings_folder_with(|_| false, Some(&home)), home.join("Documents").join("Skryb Meetings"));
}

#[test]
fn new_meeting_folder_formats_minute_name_sanitises_and_numbers_collisions() {
    let root = Scratch::new();
    let started = dt(2026, 10, 29, 9, 5, 41);
    assert_eq!(new_meeting_folder(&root, started, ""), root.join("2026-10-29 09-05"));

    fs::create_dir(root.join("2026-10-29 09-05")).unwrap();
    fs::create_dir(root.join("2026-10-29 09-05 (2)")).unwrap();
    assert_eq!(new_meeting_folder(&root, started, ""), root.join("2026-10-29 09-05 (3)"));

    let file_time = dt(2026, 10, 29, 14, 5, 33);
    let long_a = "a".repeat(200);
    let expected_long = format!("2026-10-29 14-05 {}", "a".repeat(80));
    for (name, expected) in [
        ("Sprint review", "2026-10-29 14-05 Sprint review"),
        ("Q3: plan/review?* \"final\"", "2026-10-29 14-05 Q3 plan review final"),
        ("  ٹیم   میٹنگ\tnotes  ", "2026-10-29 14-05 ٹیم میٹنگ notes"),
        (long_a.as_str(), expected_long.as_str()),
        ("trailing dots...", "2026-10-29 14-05 trailing dots"),
        ("", "2026-10-29 14-05"),
    ] {
        assert_eq!(new_meeting_folder(&root, file_time, name).file_name().unwrap().to_str().unwrap(), expected);
    }

    fs::create_dir(root.join("2026-10-29 14-05 Sprint review")).unwrap();
    assert_eq!(
        new_meeting_folder(&root, file_time, "Sprint review").file_name().unwrap().to_str().unwrap(),
        "2026-10-29 14-05 Sprint review (2)"
    );
}

#[test]
fn list_meetings_sorts_newest_first_with_duration_speakers_words_and_talk_share() {
    let root = Scratch::new();
    create_meeting(
        &root,
        "2026-10-16 Ops Onboarding",
        dt(2026, 10, 16, 20, 20, 0),
        &[
            ("them", 0, 0.0, "All right, let's jump in."),
            ("them", 1, 3.0, "Sounds good."),
            ("me", 0, 3065.0, "Thanks everyone."),
        ],
    );
    create_meeting(
        &root,
        "2026-10-28 22-45 Marta garden planning",
        dt(2026, 10, 28, 22, 45, 0),
        &[("them", 2, 10.0, "Haan theek hai, main kal tak bhej dunga.")],
    );
    fs::create_dir(root.join("2026-10-29 07-00")).unwrap();
    fs::write(root.join("vocabulary.txt"), "Northwind\n").unwrap();

    let meetings = list_meetings(&root);
    let ids: Vec<&str> = meetings.iter().map(|m| m.id.as_str()).collect();
    assert_eq!(ids, ["2026-10-28 22-45 Marta garden planning", "2026-10-16 Ops Onboarding"]);
    let onboarding = &meetings[1];
    assert_eq!((onboarding.seconds, onboarding.speakers, onboarding.lines, onboarding.words), (3066.5, 3, 3, 9));
    assert_eq!(onboarding.started, "2026-10-16T20:20:00");
    assert!(!onboarding.has_audio);
    assert_eq!((onboarding.me_seconds, onboarding.talk_seconds), (1.5, 4.5));
    assert_eq!(meetings[0].me_seconds, 0.0);
}

#[test]
fn list_meetings_uses_recorded_duration_when_present_else_last_line_end() {
    let root = Scratch::new();
    create_meeting(&root, "2026-10-16 Older", dt(2026, 10, 16, 20, 20, 0), &[("them", 0, 22.5, "That was all.")]);
    let folder = root.join("2026-12-01 10-00");
    fs::create_dir(&folder).unwrap();
    let running = Transcript::new(folder, dt(2026, 12, 1, 10, 0, 0), true);
    running.add("them", Segment::new(22.5, 24.0, 0), "That was all.").unwrap();
    running.finish(57.31);

    let listed: Vec<f64> = list_meetings(&root).into_iter().map(|m| m.seconds).collect();
    let cached: Vec<f64> = MeetingSummaryCache::new(None).list_meetings(&root).into_iter().map(|m| m.seconds).collect();
    assert_eq!(listed, [57.31, 24.0]);
    assert_eq!(cached, [57.31, 24.0]);
}

#[test]
fn list_meetings_reports_thumbnails_only_for_real_thumbnail_jpg_files() {
    let root = Scratch::new();
    for n in 0..70 {
        let folder = create_meeting(
            &root,
            &format!("2026-10-21 {n:03} میٹنگ – Harbor ✓"),
            dt(2026, 10, 21, 9, 0, 0),
            &[("them", 0, 0.0, "Hi.")],
        );
        match n % 7 {
            0 => fs::write(folder.join("thumbnail.jpg"), b"\xff\xd8\xff\xe0 jpeg").unwrap(),
            1 => fs::write(folder.join("thumbnail.jpg.tmp"), b"\xff\xd8 half").unwrap(),
            2 => fs::create_dir(folder.join("thumbnail.jpg")).unwrap(),
            _ => {}
        }
    }

    let meetings = list_meetings(&root);
    let mut with_thumb: Vec<String> =
        meetings.iter().filter(|m| m.has_thumbnail).map(|m| m.id[11..14].to_owned()).collect();
    with_thumb.sort();
    let expected: Vec<String> = (0..70).step_by(7).map(|n| format!("{n:03}")).collect();
    assert_eq!(with_thumb, expected);
    assert!(meetings.iter().all(|m| m.to_json()["has_thumbnail"] == json!(m.has_thumbnail)));
}

#[test]
fn list_meetings_skips_broken_transcripts_and_handles_missing_root() {
    let root = Scratch::new();
    create_meeting(&root, "2026-10-20 22-53", dt(2026, 10, 20, 22, 53, 0), &[("them", 0, 1.0, "Fine.")]);
    let broken = root.join("Dana call");
    fs::create_dir(&broken).unwrap();
    fs::write(broken.join("transcript.json"), "{ half written").unwrap();
    let non_utf8 = root.join("Ruth Abbott");
    fs::create_dir(&non_utf8).unwrap();
    fs::write(non_utf8.join("transcript.json"), b"\xff\xfe not utf-8").unwrap();

    let ids: Vec<String> = list_meetings(&root).into_iter().map(|m| m.id).collect();
    assert_eq!(ids, ["2026-10-20 22-53"]);
    assert!(list_meetings(&root.join("nowhere")).is_empty());
}

#[test]
fn list_meetings_handles_hundreds_of_meetings_in_order() {
    let root = Scratch::new();
    for day in 0..300 {
        let started = dt(2026, (1 + (day / 28) % 12) as u8, (1 + day % 28) as u8, 9, 0, 0);
        let folder = root.join(format!("meeting {day:03}"));
        fs::create_dir(&folder).unwrap();
        let entries: Vec<_> = (0..40)
            .map(|n| {
                json!({
                    "id": n, "track": "them", "speaker": n % 3,
                    "start": n as f64 * 2.0, "end": n as f64 * 2.0 + 1.5, "text": "ठीक है ok"
                })
            })
            .collect();
        fs::write(
            folder.join("transcript.json"),
            serde_json::to_string(&json!({"started": started.isoformat_seconds(), "names": {}, "entries": entries}))
                .unwrap(),
        )
        .unwrap();
    }

    let meetings = list_meetings(&root);
    assert_eq!(meetings.len(), 300);
    assert!(meetings.windows(2).all(|w| w[0].started >= w[1].started));
}

#[test]
fn meeting_summary_cache_persists_to_disk_and_invalidates_on_file_changes() {
    let root = Scratch::new();
    let meetings_root = root.join("meetings");
    let cache_path = root.join("cache").join("meetings-index.json");
    let folder = create_meeting(
        &meetings_root,
        "2026-10-20 10-00 Harbor sync",
        dt(2026, 10, 20, 10, 0, 0),
        &[("them", 0, 0.0, "Hello everyone.")],
    );

    let cache1 = MeetingSummaryCache::new(Some(cache_path.clone()));
    let first = cache1.list_meetings(&meetings_root);
    assert_eq!(first.len(), 1);
    assert!(!first[0].has_audio && !first[0].has_thumbnail);

    let deadline = Instant::now() + Duration::from_secs(2);
    while !cache_path.is_file() && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(10));
    }
    assert!(cache_path.is_file());

    fs::write(folder.join("them.flac"), b"fake-audio").unwrap();
    fs::write(folder.join("thumbnail.jpg"), b"fake-jpeg").unwrap();
    let cache2 = MeetingSummaryCache::new(Some(cache_path));
    cache2.warm_from_disk(&meetings_root);
    let second = cache2.list_meetings(&meetings_root);
    assert_eq!(second.len(), 1);
    assert!(second[0].has_audio && second[0].has_thumbnail);
    assert_eq!(second, list_meetings(&meetings_root));
}

#[test]
fn meeting_summary_cache_tracks_crashed_running_meeting_lines_via_journal() {
    let root = Scratch::new();
    let folder = root.join("2026-12-01 10-00");
    fs::create_dir(&folder).unwrap();
    let running = Transcript::new(folder, dt(2026, 12, 1, 10, 0, 0), true);
    let cache = MeetingSummaryCache::new(None);

    for said in 1..5usize {
        running
            .add(
                "them",
                Segment::new(said as f64 * 5.0, said as f64 * 5.0 + 1.0, (said % 2) as u32),
                "Same words every time.",
            )
            .unwrap();
        let line_counts: Vec<usize> = cache.list_meetings(&root).into_iter().map(|m| m.lines).collect();
        assert_eq!(line_counts, [said]);
    }

    let fresh = MeetingSummaryCache::new(None).list_meetings(&root);
    assert_eq!(cache.list_meetings(&root), list_meetings(&root));
    assert_eq!(fresh, list_meetings(&root));
    assert_eq!((fresh[0].speakers, fresh[0].seconds), (2, 21.0));
}

#[test]
fn meeting_folder_rejects_traversal_and_opens_unicode_names() {
    let root = Scratch::new();
    fs::write(root.join("vocabulary.txt"), "Northwind\n").unwrap();
    for bad in ["", ".", "..", "../Windows", "a/b", "a\\b", "C:", "vocabulary.txt", "missing"] {
        assert_eq!(meeting_folder(&root, bad), None, "{bad}");
    }
    let unicode =
        create_meeting(&root, "2026-10-21 میٹنگ – Harbor ✓", dt(2026, 10, 21, 22, 55, 0), &[("them", 0, 0.0, "Hi.")]);
    assert_eq!(meeting_folder(&root, "2026-10-21 میٹنگ – Harbor ✓"), Some(unicode));
}

#[test]
fn rename_meeting_preserves_timestamp_sanitises_moves_files_and_numbers_collisions() {
    let started = dt(2026, 10, 16, 20, 20, 0);
    let lines = [("them", 0, 0.0, "Shall we start?"), ("me", 0, 2.0, "Haan, chalein.")];
    let long_x = "x".repeat(300);
    let expected_x = format!("2026-10-16 20-20 {}", "x".repeat(80));
    for (old, name, expected) in [
        ("2026-10-16 20-20 Weekly sync", "Planning – ٹیم میٹنگ", "2026-10-16 20-20 Planning – ٹیم میٹنگ"),
        ("2026-10-16 20-20", "Sprint review", "2026-10-16 20-20 Sprint review"),
        ("2026-10-16 20-20 Weekly sync (3)", "Retro", "2026-10-16 20-20 Retro"),
        ("2026-10-16 Weekly sync", "Retro", "2026-10-16 Retro"),
        ("Weekly sync", "Retro", "Retro"),
        ("2026-10-16 20-20 Weekly sync", "Q3: \"plan\" / review?", "2026-10-16 20-20 Q3 plan review"),
        ("2026-10-16 20-20 Weekly sync", long_x.as_str(), expected_x.as_str()),
        ("2026-10-16 20-20 Weekly sync", "   ", "2026-10-16 20-20"),
        ("Weekly sync", "", "Meeting"),
    ] {
        let root = Scratch::new();
        let folder = create_meeting(&root, old, started, &lines);
        fs::write(folder.join("them.flac"), b"fLaC").unwrap();
        let renamed = rename_meeting(&folder, name).unwrap();
        assert_eq!(renamed, root.join(expected));
        assert!(!folder.exists());
        assert_eq!(fs::read(renamed.join("them.flac")).unwrap(), b"fLaC");
        let ids: Vec<String> = list_meetings(&root).into_iter().map(|m| m.id).collect();
        assert_eq!(ids, [expected]);
    }

    let root = Scratch::new();
    fs::create_dir(root.join("2026-10-16 20-20 Standup")).unwrap();
    for n in 2..=1000 {
        fs::create_dir(root.join(format!("2026-10-16 20-20 Standup ({n})"))).unwrap();
    }
    let folder = create_meeting(&root, "2026-10-16 20-20 Weekly sync", started, &lines);
    let renamed = rename_meeting(&folder, "Standup").unwrap();
    assert_eq!(renamed.file_name().unwrap().to_str().unwrap(), "2026-10-16 20-20 Standup (1001)");

    let same = create_meeting(&root, "2026-10-16 20-20 Same", started, &lines);
    assert_eq!(rename_meeting(&same, "Same").unwrap(), same);
    assert!(same.is_dir());
}

#[test]
fn rename_meeting_retries_when_file_temporarily_locked_and_handles_case_only_rename() {
    let root = Scratch::new();
    let started = dt(2026, 10, 16, 20, 20, 0);
    let lines = [("them", 0, 0.0, "Shall we start?")];
    let folder = create_meeting(&root, "2026-10-16 20-20", started, &lines);
    let held = File::options().read(true).share_mode(0).open(folder.join("transcript.json")).unwrap();
    let releaser = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(120));
        drop(held);
    });
    let renamed = rename_meeting(&folder, "Retro – ٹیم").unwrap();
    releaser.join().unwrap();
    assert_eq!(renamed.file_name().unwrap().to_str().unwrap(), "2026-10-16 20-20 Retro – ٹیم");

    let case_root = Scratch::new();
    let lower = create_meeting(&case_root, "2026-10-16 20-20 weekly sync", started, &lines);
    let upper = rename_meeting(&lower, "Weekly Sync").unwrap();
    assert_eq!(upper.file_name().unwrap().to_str().unwrap(), "2026-10-16 20-20 Weekly Sync");
    let on_disk: Vec<String> =
        fs::read_dir(&*case_root).unwrap().flatten().map(|e| e.file_name().to_string_lossy().into_owned()).collect();
    assert_eq!(on_disk, ["2026-10-16 20-20 Weekly Sync"]);
}

#[test]
fn rename_meeting_error_names_only_original_folder_never_typed_name() {
    let root = Scratch::new();
    let folder = create_meeting(
        &root,
        "2026-10-16 20-20 Weekly sync",
        dt(2026, 10, 16, 20, 20, 0),
        &[("them", 0, 0.0, "Hello.")],
    );
    let err = rename_meeting_with(&folder, "Salary talks – ٹیم", |_src: &Path, dst: &Path| {
        Err(io::Error::new(io::ErrorKind::PermissionDenied, format!("denied moving to {}", dst.display())))
    })
    .unwrap_err();
    assert_eq!(err.kind(), io::ErrorKind::PermissionDenied);
    assert!(!format!("{err}").contains("Salary"));
}

#[test]
fn a_folder_that_another_program_holds_keeps_its_name_and_the_error_windows_gave() {
    const FILE_FLAG_BACKUP_SEMANTICS: u32 = 0x0200_0000; // what opens a folder
    let root = Scratch::new();
    let folder = create_meeting(&root, "2026-10-16 20-20", dt(2026, 10, 16, 20, 20, 0), &[("them", 0, 0.0, "Hello.")]);
    let held = File::options().read(true).share_mode(3).custom_flags(FILE_FLAG_BACKUP_SEMANTICS).open(&folder).unwrap();
    assert_eq!(rename_meeting(&folder, "Retro").unwrap_err().raw_os_error(), Some(32));
    assert!(folder.is_dir());
    drop(held);
    assert_eq!(rename_meeting(&folder, "Retro").unwrap(), root.join("2026-10-16 20-20 Retro"));
}

#[test]
fn a_transcript_in_use_follows_its_renamed_meeting_with_late_english_events_and_undo_steps() {
    let root = Scratch::new();
    let arabic = "بكرة نروح السوق";
    let folder = create_meeting(
        &root,
        "2026-10-16 20-20",
        dt(2026, 10, 16, 20, 20, 0),
        &[("them", 0, 0.0, arabic), ("me", 0, 5.0, "Ok.")],
    );
    assert!(Transcript::in_use(&folder).is_none());
    let events = Arc::new(Mutex::new(Vec::new()));
    let sink = Arc::clone(&events);
    let transcript = Transcript::open(&folder, Arc::new(move |event| sink.lock().unwrap().push(event))).unwrap();
    let sent = Sent::new();
    transcript.request_english(sent.hook());
    transcript.edit(1, "Okay.").unwrap();

    let renamed = rename_meeting(&folder, "Market").unwrap();
    // The next meeting of that minute takes the old name.
    create_meeting(&root, "2026-10-16 20-20", dt(2026, 10, 16, 20, 20, 0), &[("them", 0, 0.0, arabic)]);
    sent.answer_one_prefixed(0);

    let texts = |folder: &Path| -> Vec<(String, String)> {
        Transcript::load(folder).unwrap().entries().into_iter().map(|line| (line.text, line.english)).collect()
    };
    let english = format!("EN {arabic}");
    assert_eq!(texts(&renamed), [(arabic.to_owned(), english.clone()), ("Okay.".to_owned(), String::new())]);
    assert_eq!(texts(&folder), [(arabic.to_owned(), String::new())]);
    let last = events.lock().unwrap().last().unwrap().clone();
    assert_eq!((&last["id"], &last["entry"]["english"]), (&json!("2026-10-16 20-20 Market"), &json!(english)));

    assert!(Transcript::in_use(&renamed).unwrap().is_same(&transcript));
    transcript.undo().unwrap();
    assert_eq!(texts(&renamed), [(arabic.to_owned(), english), ("Ok.".to_owned(), String::new())]);
}
