//! How loud a recording is, and whether anybody speaks in it.

use crate::{SAMPLE_RATE, seconds};

const TARGET_PEAK: f64 = 0.5;
/// 20 dB. Past this the room noise comes up faster than the voice helps.
const MAX_GAIN: f64 = 10.0;
const SILENCE_PEAK: f32 = 0.01;
const SMALLEST_USEFUL_GAIN: f64 = 1.05;
const MIN_SPEECH_SECONDS: f64 = 0.25;
/// A muted microphone still delivers samples a step either side of zero.
const MUTED_PEAK: f32 = 0.001;
const NO_SOUND_PEAK: f32 = 1e-4;
/// Speech rises and falls, room noise is flat.
const FLATTEST_SPEECH_RATIO: f64 = 2.24;
const FRAME_SAMPLES: usize = SAMPLE_RATE / 50;
const SHORT_SILENCE_SECONDS: f64 = 2.0;

pub fn peak(samples: &[f32]) -> f32 {
    samples.iter().fold(0.0, |loudest, s| loudest.max(s.abs()))
}

/// What brings a recording whose loudest sample is `peak` up to a normal level; `None` where it stays as it is.
pub fn gain_for(peak: f32) -> Option<f32> {
    if peak < SILENCE_PEAK {
        return None;
    }
    let gain = (TARGET_PEAK / f64::from(peak)).min(MAX_GAIN);
    (gain >= SMALLEST_USEFUL_GAIN).then_some(gain as f32)
}

pub fn has_no_sound(samples: &[f32]) -> bool {
    peak(samples) < NO_SOUND_PEAK
}

/// A brief tap, a muted microphone, or a short recording with nothing but room noise.
pub fn is_silent_or_accidental_tap(samples: &[f32]) -> bool {
    let length = seconds(samples.len());
    if length < MIN_SPEECH_SECONDS {
        return true;
    }
    let peak = peak(samples);
    peak < MUTED_PEAK || length < SHORT_SILENCE_SECONDS && peak < SILENCE_PEAK && is_flat(samples)
}

fn is_flat(samples: &[f32]) -> bool {
    let mut spread: Vec<f64> = samples.chunks_exact(FRAME_SAMPLES).map(deviation).collect();
    spread.sort_by(f64::total_cmp);
    percentile(&spread, 0.9) < FLATTEST_SPEECH_RATIO * percentile(&spread, 0.1)
}

fn deviation(frame: &[f32]) -> f64 {
    let count = frame.len() as f64;
    let mean = frame.iter().map(|&s| f64::from(s)).sum::<f64>() / count;
    let square = |s: &f32| (f64::from(*s) - mean).powi(2);
    (frame.iter().map(square).sum::<f64>() / count).sqrt()
}

fn percentile(sorted: &[f64], share: f64) -> f64 {
    let at = share * (sorted.len() - 1) as f64;
    let (below, above) = (sorted[at as usize], sorted[at.ceil() as usize]);
    below + (above - below) * at.fract()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tone(seconds: f64, level: f32) -> Vec<f32> {
        (0..(seconds * SAMPLE_RATE as f64) as usize).map(|n| level * (n as f32 * 0.17).sin()).collect()
    }

    #[test]
    fn a_tap_shorter_than_a_quarter_second_is_no_speech_however_loud() {
        assert!(is_silent_or_accidental_tap(&tone(0.24, 0.9)));
        assert!(!is_silent_or_accidental_tap(&tone(0.26, 0.9)));
    }

    #[test]
    fn a_muted_microphone_is_silent_however_long() {
        assert!(is_silent_or_accidental_tap(&tone(40.0, 0.0009)));
    }

    #[test]
    fn short_flat_noise_is_silence_but_short_quiet_speech_is_not() {
        assert!(is_silent_or_accidental_tap(&tone(1.0, 0.005)));
        let mut speech = tone(0.5, 0.0015);
        speech.extend(tone(0.5, 0.009));
        assert!(!is_silent_or_accidental_tap(&speech));
        assert!(!is_silent_or_accidental_tap(&tone(2.0, 0.005)));
    }

    #[test]
    fn quiet_speech_is_raised_to_half_of_full_scale_but_never_more_than_ten_times() {
        assert_eq!(gain_for(0.25), Some(2.0));
        assert_eq!(gain_for(0.02), Some(10.0));
        assert_eq!(gain_for(0.49), None);
        assert_eq!(gain_for(0.009), None);
    }

    #[test]
    fn an_empty_recording_has_no_sound() {
        assert!(has_no_sound(&[]));
        assert!(is_silent_or_accidental_tap(&[]));
    }
}
