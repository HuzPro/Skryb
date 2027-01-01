use crate::motion::{BOUNCY, Levels, SLICES, SMOOTH, Spring, VoiceHistory, shimmer_position};

use super::{FRAME, is_near};

fn sprung(damping: f64, target: f64) -> Spring {
    let mut spring = Spring::new(0.0, damping);
    spring.target = target;
    spring
}

#[test]
fn a_spring_comes_to_rest_exactly_on_its_target() {
    let mut spring = sprung(BOUNCY, 100.0);

    for _ in 0..120 {
        spring.step(FRAME);
    }

    assert_eq!(spring.value, 100.0);
    assert!(spring.is_at_rest());
}

#[test]
fn a_spring_is_stable_even_with_a_long_stalled_frame() {
    let mut spring = sprung(BOUNCY, 1.0);

    spring.step(0.5);

    assert!(spring.value.abs() < 2.0);
}

#[test]
fn a_smooth_spring_never_overshoots_and_a_bouncy_one_does_once_by_a_little() {
    let highest = |damping| {
        let mut spring = sprung(damping, 1.0);
        (0..120).fold(0.0, |most, _| {
            spring.step(FRAME);
            f64::max(most, spring.value)
        })
    };

    assert!(highest(SMOOTH) <= 1.0 + 1e-6);
    assert!((1.01..1.12).contains(&highest(BOUNCY)));
}

#[test]
fn a_spring_told_to_finish_is_on_its_target_at_once_and_stays_there() {
    let mut spring = sprung(BOUNCY, 100.0);
    spring.step(FRAME);

    spring.finish();
    spring.step(0.5);

    assert_eq!(spring.value, 100.0);
}

const BLOCK: f64 = 1024.0 / 16000.0;

fn rms(db: f64) -> f64 {
    10f64.powf(db / 20.0)
}

/// How high the newest bar gets in one block of sound at `db`.
fn bar(history: &mut VoiceHistory, db: f64) -> f64 {
    history.clear();
    history.update(rms(db), BLOCK);
    history.levels()[SLICES - 1]
}

/// Syllables with short gaps over the room's own noise; the bars of the syllables.
fn speak(history: &mut VoiceHistory, voice_db: f64, seconds: f64, room_db: f64) -> Vec<f64> {
    let mut bars = Vec::new();
    for i in 0..(seconds / BLOCK).round() as i32 {
        let wobble = f64::from(i * 37 % 11 - 5) * 0.6;
        if [5, 6].contains(&(i % 7)) {
            bar(history, room_db);
        } else {
            bars.push(bar(history, voice_db + wobble));
        }
    }
    bars
}

fn median(values: &[f64]) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    sorted[sorted.len() / 2]
}

#[test]
fn quiet_speech_moves_the_bars_clearly() {
    let bars = speak(&mut VoiceHistory::new(), -45.0, 6.0, -62.0);

    assert!(median(&bars[20..]) > 0.4);
}

#[test]
fn speech_from_across_the_room_fills_the_bars_like_speech_up_close() {
    let near = speak(&mut VoiceHistory::new(), -24.0, 6.0, -62.0);
    let far = speak(&mut VoiceHistory::new(), -42.0, 6.0, -70.0);

    assert!(is_near(median(&far[20..]), median(&near[20..]), 0.15));
}

#[test]
fn louder_syllables_draw_taller_bars_and_a_shout_never_overflows_them() {
    let mut history = VoiceHistory::new();
    speak(&mut history, -32.0, 4.0, -62.0);

    let soft = bar(&mut history, -40.0);
    let strong = bar(&mut history, -26.0);

    assert!(strong > soft + 0.2);
    assert_eq!(bar(&mut history, -0.9), 1.0);
}

#[test]
fn room_noise_alone_draws_flat() {
    let mut history = VoiceHistory::new();
    let bars: Vec<f64> = (0..200).map(|i| bar(&mut history, -60.0 + f64::from(i % 5) * 0.8)).collect();

    assert!(bars[10..].iter().all(|&level| level == 0.0));
}

#[test]
fn one_cough_does_not_flatten_the_next_sentence_for_long() {
    let mut history = VoiceHistory::new();
    speak(&mut history, -32.0, 3.0, -62.0);
    bar(&mut history, -3.0);

    let later = speak(&mut history, -32.0, 4.0, -62.0);

    assert!(median(&later[later.len() - 15..]) > 0.45);
}

#[test]
fn bad_readings_never_break_the_bars() {
    for reading in [f64::NAN, -1.0, f64::INFINITY, 0.0] {
        let mut history = VoiceHistory::new();

        history.update(reading, BLOCK);
        history.update(0.05, BLOCK);

        assert!(history.levels().iter().all(|level| (0.0..=1.0).contains(level)));
    }
}

#[test]
fn only_the_newest_slice_fills_while_you_speak_and_moves_left_as_the_next_begins() {
    let mut history = VoiceHistory::new();
    history.update(rms(-60.0), 0.01);
    history.update(rms(-25.0), 0.01);
    let first: Levels = history.levels();
    assert!(first[SLICES - 1] > 0.5);
    assert!(first[..SLICES - 1].iter().all(|&level| level == 0.0));

    for _ in 0..10 {
        history.update(rms(-60.0), 0.0075);
    }

    assert_eq!(history.levels()[SLICES - 2], first[SLICES - 1]);
}

#[test]
fn the_row_scrolls_smoothly_and_wraps_at_each_slice() {
    let mut history = VoiceHistory::new();
    let scrolls: Vec<f64> = (0..60)
        .map(|_| {
            history.update(rms(-40.0), 1.0 / 240.0);
            history.scroll()
        })
        .collect();

    assert!(scrolls.iter().all(|scroll| (0.0..1.0).contains(scroll)));
    assert_eq!(scrolls.windows(2).filter(|pair| pair[1] < pair[0]).count(), 3);
}

#[test]
fn a_new_recording_starts_flat_but_remembers_the_speaker() {
    let mut history = VoiceHistory::new();
    for i in 0..400 {
        history.update(rms(if i % 3 == 0 { -62.0 } else { -45.0 }), BLOCK);
    }

    history.clear();

    assert_eq!((history.levels(), history.scroll()), ([0.0; SLICES], 0.0));
    history.update(rms(-45.0), BLOCK);
    assert!(history.levels()[SLICES - 1] > 0.4);
}

#[test]
fn the_sweep_starts_at_the_left_eases_to_the_right_and_repeats() {
    assert_eq!(shimmer_position(0.0), 0.0);
    assert_eq!(shimmer_position(-3.0), 0.0);
    assert!(shimmer_position(0.8999) > 0.99);
    assert!(is_near(shimmer_position(1.1), shimmer_position(0.2), 1e-9));
    let start = shimmer_position(0.05);
    let middle = shimmer_position(0.475) - shimmer_position(0.425);
    assert!(start < middle / 3.0);
}
