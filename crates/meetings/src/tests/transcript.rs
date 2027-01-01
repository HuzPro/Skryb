//! Tests for Transcript echo dropping, merging, Arabic translation, speaker names, and AudioBuffer.

use std::collections::BTreeMap;
use std::fs;
use std::os::windows::fs::OpenOptionsExt;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use serde_json::{Value, json};

use super::{Scratch, Sent, dt};
use crate::query::read_meeting;
use crate::segmenter::{AudioBuffer, SAMPLE_RATE, Segment};
use crate::transcript::{
    Entry, Event, Transcript, TranscriptError, default_label, extra_speaker_names, is_echo, is_speaker_key,
};

const GULF: &str = "بكرة نروح السوق ونشتري Laptop جديد";

fn make_with_events(root: &Scratch) -> (Transcript, Arc<Mutex<Vec<Event>>>) {
    let events = Arc::new(Mutex::new(Vec::new()));
    let sink = Arc::clone(&events);
    let t = Transcript::with_publish(
        root.to_path_buf(),
        dt(2026, 10, 16, 20, 20, 0),
        Arc::new(move |ev| sink.lock().unwrap().push(ev)),
        false,
    );
    (t, events)
}

#[test]
fn echo_dropped_in_either_arrival_order_and_publishes_remove_event() {
    let dir1 = Scratch::new();
    let (t1, _) = make_with_events(&dir1);
    t1.add("them", Segment::new(10.0, 14.0, 0), "One of the perks of Lisbon is the tailor can come to you.").unwrap();
    t1.add("me", Segment::new(10.1, 13.8, 0), "perks of Lisbon is the tailor can come to").unwrap();
    let tracks1: Vec<String> = t1.entries().into_iter().map(|e| e.track).collect();
    assert_eq!(tracks1, ["them"]);

    let dir2 = Scratch::new();
    let (t2, events) = make_with_events(&dir2);
    t2.add("me", Segment::new(10.1, 13.8, 0), "the tailor can come to you").unwrap();
    t2.add("them", Segment::new(10.0, 14.0, 1), "One of the perks of Lisbon is the tailor can come to you.").unwrap();
    let tracks2: Vec<String> = t2.entries().into_iter().map(|e| e.track).collect();
    assert_eq!(tracks2, ["them"]);
    let id = dir2.file_name().unwrap().to_str().unwrap();
    assert!(events.lock().unwrap().contains(&json!({"type": "remove", "entry_id": 0, "id": id})));
}

#[test]
fn same_words_at_different_times_different_overlap_and_punctuation_only_are_not_echo() {
    let mic = Entry::new(0, "me", 0, 30.0, 31.0, "Yeah, exactly.");
    let speakers = Entry::new(1, "them", 0, 10.0, 11.0, "Yeah, exactly.");
    assert!(!is_echo(&mic, &speakers));
    assert!(!is_echo(&Entry::new(0, "me", 0, 1.0, 2.0, "..."), &Entry::new(1, "them", 0, 1.0, 2.0, "Okay.")));

    let dir = Scratch::new();
    let (t, _) = make_with_events(&dir);
    t.add("them", Segment::new(5.0, 9.0, 0), "So the estimator connects to LedgerLine first.").unwrap();
    t.add("me", Segment::new(7.0, 8.0, 0), "Right, makes sense.").unwrap();
    assert_eq!(t.entries().len(), 2);
}

#[test]
fn blank_transcriptions_ignored_and_out_of_order_lines_sorted_by_start() {
    let dir = Scratch::new();
    let (t, _) = make_with_events(&dir);
    for blank in ["", "   ", "\n\t"] {
        t.add("them", Segment::new(1.0, 2.0, 0), blank).unwrap();
    }
    assert!(t.entries().is_empty());
    assert!(!dir.join("transcript.md").exists());

    t.add("me", Segment::new(20.0, 22.0, 0), "Second.").unwrap();
    t.add("them", Segment::new(3.0, 5.0, 0), "First.").unwrap();
    t.add("them", Segment::new(40.0, 41.0, 1), "Third.").unwrap();
    let texts: Vec<String> = t.entries().into_iter().map(|e| e.text).collect();
    assert_eq!(texts, ["First.", "Second.", "Third."]);
    let saved: Value = serde_json::from_str(&fs::read_to_string(dir.join("transcript.json")).unwrap()).unwrap();
    let saved_texts: Vec<&str> =
        saved["entries"].as_array().unwrap().iter().map(|e| e["text"].as_str().unwrap()).collect();
    assert_eq!(saved_texts, ["First.", "Second.", "Third."]);
}

#[test]
fn renaming_and_clearing_speaker_names_updates_markdown_and_events() {
    let dir = Scratch::new();
    let (t, events) = make_with_events(&dir);
    t.add("them", Segment::new(0.0, 2.0, 0), "All right, let's jump in.").unwrap();
    t.add("them", Segment::new(3.0, 5.0, 1), "Sounds good.").unwrap();
    t.add("them", Segment::new(6.0, 8.0, 0), "Launch Board first.").unwrap();
    t.rename("them:0", "Leo Brandt").unwrap();
    t.rename("them:1", "نادیہ رحمان").unwrap();

    let md = fs::read_to_string(dir.join("transcript.md")).unwrap();
    assert_eq!(md.matches("**Leo Brandt**").count(), 2);
    assert!(md.contains("**نادیہ رحمان**"));
    assert_eq!(
        events.lock().unwrap().last().unwrap(),
        &json!({"type": "names", "names": {"them:0": "Leo Brandt", "them:1": "نادیہ رحمان"}, "id": dir.file_name().unwrap().to_str()})
    );

    t.add("them", Segment::new(10.0, 12.0, 2), "Hello.").unwrap();
    t.rename("them:2", "Omar").unwrap();
    t.rename("them:2", "   ").unwrap();
    assert_eq!(t.label("them:2"), "Speaker 3");
    assert_eq!(t.label("me:0"), "Me");
}

#[test]
fn consecutive_same_speaker_lines_share_markdown_heading_byte_for_byte() {
    let dir = Scratch::new();
    let (t, _) = make_with_events(&dir);
    t.add("me", Segment::new(61.0, 62.0, 0), "I think that's just it.").unwrap();
    t.add("me", Segment::new(65.0, 66.0, 0), "Yeah.").unwrap();
    t.add("them", Segment::new(3725.0, 3726.0, 0), "That's amazing.").unwrap();
    assert_eq!(
        t.markdown(),
        "# Meeting 2026-10-16 20:20\n\n\n**Me** [00:01:01]\nI think that's just it.\nYeah.\n\n**Speaker 1** [01:02:05]\nThat's amazing.\n"
    );
}

#[test]
fn saved_meeting_reloads_names_lines_recorded_seconds_and_skips_malformed_entries() {
    let dir = Scratch::new();
    let (t, _) = make_with_events(&dir);
    t.add("them", Segment::new(0.0, 2.0, 0), "Hello there.").unwrap();
    t.add("me", Segment::new(3.0, 4.0, 0), "Haan theek hai.").unwrap();
    t.rename("them:0", "Marta Lindgren").unwrap();

    let again = Transcript::load(&dir).unwrap();
    assert_eq!(again.started(), dt(2026, 10, 16, 20, 20, 0));
    assert_eq!(again.names(), BTreeMap::from([("them:0".into(), "Marta Lindgren".into())]));
    again.add("them", Segment::new(5.0, 6.0, 1), "New line.").unwrap();
    assert_eq!(again.entries().last().unwrap().id, 2);

    let dir_rec = Scratch::new();
    let meeting = Transcript::new(dir_rec.to_path_buf(), dt(2026, 10, 16, 20, 20, 0), true);
    meeting.add("them", Segment::new(3.0, 9.0, 0), "Shall we begin?").unwrap();
    let kept = Transcript::load(&dir_rec).unwrap();
    meeting.add("me", Segment::new(20.0, 24.0, 0), "That was all.").unwrap();
    assert_eq!((meeting.seconds(), kept.seconds()), (24.0, 9.0));
    meeting.finish(57.312);
    kept.reload_if_changed().unwrap();
    kept.delete(1).unwrap();
    kept.rename("them:0", "Marta Lindgren").unwrap();
    assert_eq!(meeting.view()["seconds"], json!(57.31));
    assert_eq!(kept.view()["seconds"], json!(57.31));
    assert_eq!(Transcript::load(&dir_rec).unwrap().view()["seconds"], json!(57.31));

    for noted in [json!(null), json!("57"), json!(-3), json!([57]), json!(12.5)] {
        let d = Scratch::new();
        let tr = Transcript::new(d.to_path_buf(), dt(2026, 10, 16, 20, 20, 0), false);
        tr.add("them", Segment::new(20.0, 24.0, 0), "That was all.").unwrap();
        let mut raw: Value = serde_json::from_str(&fs::read_to_string(d.join("transcript.json")).unwrap()).unwrap();
        raw["seconds"] = noted;
        fs::write(d.join("transcript.json"), raw.to_string()).unwrap();
        assert_eq!(Transcript::load(&d).unwrap().seconds(), 24.0);
        assert_eq!(read_meeting(&d).unwrap().seconds(), 24.0);
    }

    let hand = Scratch::new();
    fs::write(
        hand.join("transcript.json"),
        json!({
            "started": "not a date",
            "names": {"them:0": "Speaker 1", "them:1": "Ivan Petrov", "../x": "intruder", "them:2": ""},
            "entries": [
                {"id": 0, "track": "them", "speaker": 0, "start": 1.0, "end": 2.0, "text": "Kept."},
                {"id": 1, "track": "them", "speaker": "x", "start": 2.0, "end": 3.0, "text": "Bad speaker."},
                {"id": 2, "track": "radio", "speaker": 0, "start": 3.0, "end": 4.0, "text": "Unknown track."},
                "not a line",
                {"id": 3, "track": "me", "speaker": 0, "start": 0.5, "end": 0.9, "text": "Earlier, kept."},
            ],
        })
        .to_string(),
    )
    .unwrap();
    let parsed = Transcript::load(&hand).unwrap();
    let texts: Vec<String> = parsed.entries().into_iter().map(|e| e.text).collect();
    assert_eq!(texts, ["Earlier, kept.", "Kept."]);
    assert_eq!(parsed.names(), BTreeMap::from([("them:1".into(), "Ivan Petrov".into())]));

    fs::write(hand.join("transcript.json"), "[1, 2, 3]").unwrap();
    assert!(matches!(Transcript::load(&hand), Err(TranscriptError::Invalid(_))));
}

#[test]
fn a_meeting_is_saved_while_the_other_skryb_saves_it_too() {
    let dir = Scratch::new();
    let (transcript, _) = make_with_events(&dir);
    transcript.add("them", Segment::new(0.0, 2.0, 0), "Hello there.").unwrap();
    let theirs = ["transcript.json.tmp", "transcript.md.tmp"].map(|name| {
        fs::write(dir.join(name), "half of what Python saves").unwrap();
        fs::File::options().read(true).share_mode(0).open(dir.join(name)).unwrap()
    });
    transcript.edit(0, "Hello, Marta.").unwrap();
    drop(theirs);
    assert_eq!(Transcript::load(&dir).unwrap().entries()[0].text, "Hello, Marta.");
    let half = fs::read_to_string(dir.join("transcript.json.tmp")).unwrap();
    assert_eq!(half, "half of what Python saves");
}

#[test]
fn is_speaker_key_accepts_only_me_or_them_with_ascii_digits() {
    for (key, valid) in [
        ("them:0", true),
        ("me:0", true),
        ("them:12", true),
        ("them:", false),
        ("them:-1", false),
        ("../me:0", false),
        ("them:१", false),
        ("radio:0", false),
        ("", false),
    ] {
        assert_eq!(is_speaker_key(key), valid, "{key}");
    }
}

#[test]
fn audio_buffer_cuts_by_time_prunes_old_samples_and_finds_quietest_pause() {
    let audio = AudioBuffer::new();
    let total = SAMPLE_RATE * 600;
    let tone: Vec<f32> = (0..total).map(|i| i as f32).collect();
    for chunk in tone.chunks(1600) {
        audio.append(chunk.to_vec());
    }
    let cuts = audio.cut(&[Segment::new(123.5, 125.0, 0), Segment::new(599.0, 700.0, 0)], 599.0);
    assert_eq!(cuts[0][0], 123.5 * SAMPLE_RATE as f32);
    assert_eq!(cuts[0].len(), (1.5 * SAMPLE_RATE as f64) as usize);
    assert_eq!(cuts[1].len(), SAMPLE_RATE);

    let after_prune = audio.cut(&[Segment::new(123.5, 125.0, 0), Segment::new(599.0, 600.0, 0)], 600.0);
    assert!(after_prune[0].is_empty());
    assert_eq!(after_prune[1].len(), SAMPLE_RATE);

    let pause_buf = AudioBuffer::new();
    let mut loud = vec![0.4f32; 10 * SAMPLE_RATE];
    let quiet_at = 7 * SAMPLE_RATE;
    let window = SAMPLE_RATE / 10;
    loud[quiet_at..quiet_at + window].fill(0.0);
    pause_buf.append(loud);
    let cut = pause_buf.quietest(0.0, 10.0);
    let expected = 7.1 - 1.0 / SAMPLE_RATE as f64;
    assert!((cut - expected).abs() < 1e-9, "got {cut}, expected {expected}");
}

#[test]
fn extra_speaker_names_deduplicates_case_insensitively_and_default_label_saturates_huge_keys() {
    let existing = ["Leo Brandt", "QuoteDesk"];
    let names = BTreeMap::from([
        ("them:0", "Leo Brandt"),
        ("them:1", "leo brandt"),
        ("them:2", "نادیہ رحمان"),
        ("them:3", "  "),
    ]);
    let added = extra_speaker_names(existing, names.values());
    assert_eq!(added, vec!["نادیہ رحمان".to_owned()]);
    assert_eq!(default_label(&format!("them:{}", u64::MAX)), format!("Speaker {}", u64::MAX));
}

#[test]
fn arabic_translation_annotates_saves_reopens_and_ignores_dropped_echo() {
    let dir = Scratch::new();
    let (t, events) = make_with_events(&dir);
    let sent = Sent::new();
    t.set_english(Some(sent.hook()));
    t.add("them", Segment::new(1.0, 3.0, 0), GULF).unwrap();
    sent.answer_all_word_counts();

    let entry_events: Vec<Value> =
        events.lock().unwrap().iter().filter(|e| e["type"] == "entry").map(|e| e["entry"].clone()).collect();
    assert_eq!(entry_events.len(), 2);
    assert_eq!(entry_events[0]["id"], entry_events[1]["id"]);
    assert_eq!(entry_events[0]["english"], "");
    assert_eq!(entry_events[1]["english"], "EN 6 words");
    assert_eq!(entry_events[1]["words"][4], json!(["Laptop", "g:Laptop"]));
    let md = fs::read_to_string(dir.join("transcript.md")).unwrap();
    assert!(md.contains(&format!("{GULF}\n> EN 6 words\n> بكرة = g:بكرة · ")));

    t.set_english(None);
    t.add("them", Segment::new(4.0, 5.0, 1), "وين المفاتيح؟").unwrap();
    t.add("me", Segment::new(6.0, 7.0, 0), "On the table.").unwrap();
    let again = Transcript::load(&dir).unwrap();
    let later = Sent::new();
    assert_eq!(again.request_english(later.hook()), 1);
    assert_eq!(later.lines(), ["وين المفاتيح؟"]);

    let echo_dir = Scratch::new();
    let echo_t = Transcript::new(echo_dir.to_path_buf(), dt(2026, 10, 16, 20, 20, 0), false);
    let echo_sent = Sent::new();
    echo_t.set_english(Some(echo_sent.hook()));
    echo_t.add("me", Segment::new(10.1, 13.8, 0), "نروح السوق بكرة الصبح").unwrap();
    echo_t.add("them", Segment::new(10.0, 14.0, 1), "قلت لك نروح السوق بكرة الصبح إن شاء الله").unwrap();
    echo_sent.answer_all_word_counts();
    let entries = echo_t.entries();
    assert_eq!(entries.len(), 1);
    assert_eq!((entries[0].track.as_str(), entries[0].english.as_str()), ("them", "EN 9 words"));
}

#[test]
fn saved_glosses_that_are_not_word_pairs_read_as_empty() {
    let dir = Scratch::new();
    fs::write(
        dir.join("transcript.json"),
        json!({
            "started": "2026-10-16T20:20:00",
            "entries": [
                {"id": 0, "track": "them", "speaker": 0, "start": 1.0, "end": 2.0, "text": "هلا", "english": "Hi", "words": [["هلا"]]},
                {"id": 1, "track": "them", "speaker": 0, "start": 3.0, "end": 4.0, "text": "زين", "english": null, "words": "زين"},
            ],
        })
        .to_string(),
    )
    .unwrap();
    let entries = Transcript::load(&dir).unwrap().entries();
    assert_eq!(entries[0].english, "Hi");
    assert!(entries[0].words.is_empty());
    assert_eq!(entries[1].english, "");
    assert!(entries[1].words.is_empty());
}

#[test]
fn consecutive_same_speaker_fragments_merge_with_pause_word_smoothing_and_caps() {
    let dir = Scratch::new();
    let (t, events) = make_with_events(&dir);
    t.add("them", Segment::new(10.0, 12.0, 0), "Let's check the deployment logs.").unwrap();
    t.add("them", Segment::new(13.5, 16.0, 0), "Then we can tag the release.").unwrap();
    assert_eq!(t.entries().len(), 1);
    let e = &t.entries()[0];
    assert_eq!((e.id, e.start, e.end), (0, 10.0, 16.0));
    assert_eq!(e.text, "Let's check the deployment logs. Then we can tag the release.");
    assert_eq!(events.lock().unwrap().len(), 2);

    for (first, second, joined) in [
        ("We should deploy the.", "New build tonight.", "We should deploy the new build tonight."),
        ("Make a plan and.", "I will review it.", "Make a plan and I will review it."),
        ("Send it over and.", "QuoteDesk will pick it up.", "Send it over and QuoteDesk will pick it up."),
        ("We talked to Marta and.", "Marta said yes.", "We talked to Marta and Marta said yes."),
        ("It was like.", "Ten minutes ago.", "It was like ten minutes ago."),
        ("Main keh raha tha ke.", "Kal bhej dunga.", "Main keh raha tha ke kal bhej dunga."),
        ("Check the API.", "Tomorrow morning.", "Check the API. Tomorrow morning."),
        ("And.", "Then we left.", "And. Then we left."),
        ("We waited...", "Until noon.", "We waited... Until noon."),
    ] {
        let d = Scratch::new();
        let tr = Transcript::new(d.to_path_buf(), dt(2026, 10, 16, 20, 20, 0), false);
        tr.add("them", Segment::new(1.0, 3.0, 0), first).unwrap();
        tr.add("them", Segment::new(3.8, 5.5, 0), second).unwrap();
        assert_eq!(tr.entries().len(), 1);
        assert_eq!(tr.entries()[0].text, joined, "{first} + {second}");
    }

    let cap_dir = Scratch::new();
    let cap_t = Transcript::new(cap_dir.to_path_buf(), dt(2026, 10, 16, 20, 20, 0), false);
    cap_t.add("them", Segment::new(0.0, 10.0, 0), "Part one.").unwrap();
    cap_t.add("them", Segment::new(12.0, 20.0, 0), "Part two.").unwrap();
    cap_t.add("them", Segment::new(21.0, 30.0, 0), "Part three.").unwrap();
    cap_t.add("them", Segment::new(31.0, 35.0, 0), "Part four.").unwrap();
    cap_t.add("them", Segment::new(37.01, 40.0, 0), "Part five.").unwrap();
    let spans: Vec<(f64, f64, String)> = cap_t.entries().into_iter().map(|e| (e.start, e.end, e.text)).collect();
    assert_eq!(
        spans,
        [
            (0.0, 30.0, "Part one. Part two. Part three.".into()),
            (31.0, 35.0, "Part four.".into()),
            (37.01, 40.0, "Part five.".into()),
        ]
    );
}

#[test]
fn other_speaker_blocks_merge_while_dropped_echo_allows_merge() {
    let d1 = Scratch::new();
    let t1 = Transcript::new(d1.to_path_buf(), dt(2026, 10, 16, 20, 20, 0), false);
    t1.add("them", Segment::new(1.0, 3.0, 0), "First half.").unwrap();
    t1.add("me", Segment::new(3.2, 3.8, 0), "Right.").unwrap();
    t1.add("them", Segment::new(4.0, 5.5, 0), "Second half.").unwrap();
    assert_eq!(t1.entries().len(), 3);

    let d2 = Scratch::new();
    let t2 = Transcript::new(d2.to_path_buf(), dt(2026, 10, 16, 20, 20, 0), false);
    t2.add("them", Segment::new(0.0, 2.0, 0), "Opening line.").unwrap();
    t2.add("me", Segment::new(2.6, 4.9, 0), "the tailor can come to you").unwrap();
    t2.add("them", Segment::new(2.5, 5.0, 0), "One of the perks of Lisbon is the tailor can come to you.").unwrap();
    assert_eq!(t2.entries().len(), 1);
    assert_eq!(t2.entries()[0].text, "Opening line. One of the perks of Lisbon is the tailor can come to you.");
}

#[test]
fn arabic_lines_skip_merge_with_live_english_or_saved_annotations_and_merge_without() {
    let d1 = Scratch::new();
    let t1 = Transcript::new(d1.to_path_buf(), dt(2026, 10, 16, 20, 20, 0), false);
    let sent = Sent::new();
    t1.set_english(Some(sent.hook()));
    t1.add("them", Segment::new(1.0, 3.0, 0), "بكرة نروح السوق").unwrap();
    t1.add("them", Segment::new(3.5, 5.0, 0), "ونشتري خبز").unwrap();
    sent.answer_all_word_counts();
    assert_eq!(t1.entries().len(), 2);
    t1.set_english(None);
    t1.add("them", Segment::new(5.5, 7.0, 0), "Okay.").unwrap();
    assert_eq!(t1.entries().len(), 3);

    let d2 = Scratch::new();
    let t2 = Transcript::new(d2.to_path_buf(), dt(2026, 10, 16, 20, 20, 0), false);
    t2.add("them", Segment::new(1.0, 3.0, 0), "بكرة نروح السوق").unwrap();
    t2.add("them", Segment::new(3.5, 5.0, 0), "ونشتري خبز").unwrap();
    assert_eq!(t2.entries().len(), 1);
    assert_eq!(t2.entries()[0].text, "بكرة نروح السوق ونشتري خبز");
    let later = Sent::new();
    assert_eq!(t2.request_english(later.hook()), 1);
    assert_eq!(later.lines(), ["بكرة نروح السوق ونشتري خبز"]);

    let perf_dir = Scratch::new();
    let perf_t = Transcript::new(perf_dir.to_path_buf(), dt(2026, 10, 16, 20, 20, 0), false);
    let start = Instant::now();
    for i in 0..400 {
        perf_t.add("them", Segment::new(i as f64 * 2.5, i as f64 * 2.5 + 1.5, 0), &format!("Fragment {i}.")).unwrap();
    }
    assert!(start.elapsed().as_secs_f64() < 15.0);
    assert!(perf_t.entries().iter().all(|e| e.end - e.start <= 30.0 + 1e-9));
    assert!(perf_t.entries().len() < 60);
}
