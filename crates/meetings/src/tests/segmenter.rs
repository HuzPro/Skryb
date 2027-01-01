//! Tests for utterance Segmenter live defaults, file overrides, flicker suppression, and cuts.

use crate::segmenter::{SILENCE, Segment, Segmenter, SegmenterConfig};

const FRAME: f64 = 0.01;

fn frames(seconds: f64, label: i32) -> Vec<i32> {
    let count = (seconds / FRAME).round_ties_even() as usize;
    vec![label; count]
}

fn run_with(labels: &[i32], config: SegmenterConfig) -> Vec<Segment> {
    let mut seg = Segmenter::with_config(FRAME, config, |_s, end| end);
    let mut out = seg.push(labels.iter().copied());
    out.extend(seg.flush());
    out
}

fn r2(value: f64) -> f64 {
    (value * 100.0).round() / 100.0
}

#[test]
fn default_and_explicit_silence_thresholds_split_or_keep_pauses() {
    let mut labels = frames(2.0, 0);
    labels.extend(frames(0.85, SILENCE));
    labels.extend(frames(1.0, 0));
    let segs = run_with(&labels, SegmenterConfig::LIVE);
    let spans: Vec<(f64, f64)> = segs.iter().map(|s| (r2(s.start), r2(s.end))).collect();
    assert_eq!(spans, [(0.0, 2.0), (2.85, 3.85)]);

    let mut breathing = frames(2.0, 0);
    breathing.extend(frames(0.5, SILENCE));
    breathing.extend(frames(1.0, 0));
    assert_eq!(
        run_with(&breathing, SegmenterConfig::LIVE).iter().map(|s| (r2(s.start), r2(s.end))).collect::<Vec<_>>(),
        [(0.0, 3.5)]
    );

    let explicit = SegmenterConfig { min_silence: 0.5, ..SegmenterConfig::LIVE };
    assert_eq!(
        run_with(&breathing, explicit).iter().map(|s| (r2(s.start), r2(s.end))).collect::<Vec<_>>(),
        [(0.0, 2.0), (2.5, 3.5)]
    );

    let mut short = frames(2.0, 0);
    short.extend(frames(0.4, SILENCE));
    short.extend(frames(1.0, 0));
    assert_eq!(
        run_with(&short, SegmenterConfig::LIVE).iter().map(|s| (r2(s.start), r2(s.end))).collect::<Vec<_>>(),
        [(0.0, 3.4)]
    );
}

#[test]
fn speaker_change_splits_when_sustained_and_ignores_brief_flicker() {
    let mut sustained = frames(2.0, 0);
    sustained.extend(frames(1.5, 1));
    assert_eq!(run_with(&sustained, SegmenterConfig::LIVE), [Segment::new(0.0, 2.0, 0), Segment::new(2.0, 3.5, 1)]);

    let mut flicker = frames(1.0, 0);
    flicker.extend(frames(0.2, 1));
    flicker.extend(frames(1.0, 0));
    let segs = run_with(&flicker, SegmenterConfig::LIVE);
    assert_eq!(segs.len(), 1);
    assert_eq!((r2(segs[0].start), r2(segs[0].end), segs[0].speaker), (0.0, 2.2, 0));
}

#[test]
fn long_monologue_cuts_at_max_length_and_respects_cut_at_callback() {
    let forty = frames(40.0, 2);
    let custom = SegmenterConfig { max_length: 15.0, ..SegmenterConfig::LIVE };
    let segs = run_with(&forty, custom);
    let rows: Vec<_> = segs.iter().map(|s| (r2(s.start), r2(s.end), s.speaker)).collect();
    assert_eq!(rows, [(0.0, 15.0, 2), (15.0, 30.0, 2), (30.0, 40.0, 2)]);

    let default_rows: Vec<_> =
        run_with(&forty, SegmenterConfig::LIVE).iter().map(|s| (r2(s.start), r2(s.end), s.speaker)).collect();
    assert_eq!(default_rows, [(0.0, 18.0, 2), (18.0, 36.0, 2), (36.0, 40.0, 2)]);

    let mut asked = Vec::new();
    let mut seg = Segmenter::with_config(FRAME, SegmenterConfig::LIVE, |start, end| {
        asked.push((r2(start), r2(end)));
        end - 1.3
    });
    let mut cut_segs = seg.push(forty);
    cut_segs.extend(seg.flush());
    let cut_rows: Vec<_> = cut_segs.iter().map(|s| (r2(s.start), r2(s.end), s.speaker)).collect();
    assert_eq!(cut_rows, [(0.0, 16.7, 2), (16.7, 33.4, 2), (33.4, 40.0, 2)]);
    assert_eq!(asked, [(0.0, 18.0), (16.7, 34.7)]);
}

#[test]
fn soft_length_breaks_at_brief_pause_and_speaker_change_after_pause_ends_before_silence() {
    let mut soft = frames(10.0, 0);
    soft.extend(frames(0.25, SILENCE));
    soft.extend(frames(3.0, 0));
    soft.extend(frames(0.2, SILENCE));
    soft.extend(frames(4.0, 0));
    let rows: Vec<_> =
        run_with(&soft, SegmenterConfig::LIVE).iter().map(|s| (r2(s.start), r2(s.end), s.speaker)).collect();
    assert_eq!(rows, [(0.0, 13.25, 0), (13.45, 17.45, 0)]);

    let mut change = frames(2.0, 0);
    change.extend(frames(0.6, SILENCE));
    change.extend(frames(1.5, 1));
    let rows2: Vec<_> =
        run_with(&change, SegmenterConfig::LIVE).iter().map(|s| (r2(s.start), r2(s.end), s.speaker)).collect();
    assert_eq!(rows2, [(0.0, 2.0, 0), (2.6, 4.1, 1)]);
}

#[test]
fn blips_dropped_flush_closes_open_utterance_and_chunk_size_invariant() {
    let mut blips = frames(0.2, 0);
    blips.extend(frames(1.0, SILENCE));
    blips.extend(frames(0.3, 0));
    blips.extend(frames(1.0, SILENCE));
    let spans: Vec<_> = run_with(&blips, SegmenterConfig::LIVE).iter().map(|s| (r2(s.start), r2(s.end))).collect();
    assert_eq!(spans, [(1.2, 1.5)]);

    let mut open = Segmenter::new(FRAME);
    assert!(open.push(frames(3.0, 0)).is_empty());
    assert_eq!(open.needed_since(), 0.0);
    assert_eq!(open.flush(), [Segment::new(0.0, 3.0, 0)]);
    assert_eq!(r2(open.needed_since()), 3.0);

    let mut mixed = frames(2.0, 0);
    mixed.extend(frames(0.6, SILENCE));
    mixed.extend(frames(1.2, 1));
    mixed.extend(frames(0.7, 0));
    let whole = run_with(&mixed, SegmenterConfig::LIVE);
    let mut chunked_seg = Segmenter::new(FRAME);
    let mut chunked = Vec::new();
    for piece in mixed.chunks(7) {
        chunked.extend(chunked_seg.push(piece.iter().copied()));
    }
    chunked.extend(chunked_seg.flush());
    assert_eq!(chunked, whole);
}

#[test]
fn file_preset_overrides_silence_soft_and_max_length_and_hour_long_turn_taking() {
    assert_eq!(
        (SegmenterConfig::FILE.min_silence, SegmenterConfig::FILE.soft_length, SegmenterConfig::FILE.max_length),
        (2.0, 20.0, 27.0)
    );
    let forty = frames(40.0, 0);
    let file_cuts: Vec<_> = run_with(&forty, SegmenterConfig::FILE).iter().map(|s| (r2(s.start), r2(s.end))).collect();
    assert_eq!(file_cuts, [(0.0, 27.0), (27.0, 40.0)]);

    let mut seed: u64 = 7;
    let mut next_u64 = || {
        seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        seed
    };
    let mut labels = Vec::with_capacity(370_000);
    let mut turns = Vec::new();
    let mut speaker = 0u32;
    while labels.len() < 360_000 {
        let mut choices = Vec::with_capacity(4);
        for s in 0..5u32 {
            if s != speaker {
                choices.push(s);
            }
        }
        speaker = choices[(next_u64() as usize) % choices.len()];
        let length_frames = 50 + ((next_u64() as usize) % 1401);
        let start = labels.len() as f64 * FRAME;
        labels.extend(std::iter::repeat_n(speaker as i32, length_frames));
        turns.push((r2(start), r2(start + length_frames as f64 * FRAME), speaker));
        if (next_u64() % 10) < 6 {
            let pause_frames = 50 + ((next_u64() as usize) % 251);
            labels.extend(std::iter::repeat_n(SILENCE, pause_frames));
        }
    }
    let segs: Vec<_> =
        run_with(&labels, SegmenterConfig::LIVE).iter().map(|s| (r2(s.start), r2(s.end), s.speaker)).collect();
    assert_eq!(segs, turns);
}
