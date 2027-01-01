//! How long a transcription should take, learnt from how long past ones did.

use std::collections::{HashMap, VecDeque};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use serde_json::{Map, Value};

use crate::unpoisoned;

const MOST_SAMPLES: usize = 200;
const FEWEST_SAMPLES: usize = 3;
const SHORTEST: f64 = 0.05;
const SESSIONS_TO_LEARN_FROM: usize = 100;

#[derive(Clone, Copy, Debug, PartialEq)]
struct Sample {
    audio: f64,
    wall: f64,
}

/// Kept for each model, engine and device apart.
#[derive(Default)]
pub(crate) struct Timing {
    samples: Mutex<HashMap<String, VecDeque<Sample>>>,
}

impl Timing {
    pub fn record(&self, key: String, audio: f64, wall: f64) {
        if let Some(sample) = Sample::new(audio, wall) {
            add(&mut unpoisoned(&self.samples), key, sample);
        }
    }

    /// A line through the past ones, as a fixed cost weighs most in short clips and the length in long ones.
    pub fn estimate(&self, key: &str, audio: f64) -> Option<f64> {
        let samples = unpoisoned(&self.samples);
        let samples = samples.get(key).filter(|samples| samples.len() >= FEWEST_SAMPLES && is_positive(audio))?;
        let count = samples.len() as f64;
        let mean = |of: fn(&Sample) -> f64| samples.iter().map(of).sum::<f64>() / count;
        let (audio_mean, wall_mean) = (mean(|sample| sample.audio), mean(|sample| sample.wall));
        let spread: f64 = samples.iter().map(|sample| (sample.audio - audio_mean).powi(2)).sum();
        if spread > 0.0 {
            let together: f64 =
                samples.iter().map(|sample| (sample.audio - audio_mean) * (sample.wall - wall_mean)).sum();
            let slope = together / spread;
            if slope >= 0.0 {
                return Some((wall_mean - slope * audio_mean + slope * audio).max(SHORTEST));
            }
        }
        let mut walls: Vec<f64> = samples.iter().map(|sample| sample.wall).collect();
        walls.sort_by(f64::total_cmp);
        let middle = walls.len() / 2;
        let median = if walls.len() % 2 == 1 { walls[middle] } else { 0.5 * (walls[middle - 1] + walls[middle]) };
        Some(median.max(SHORTEST))
    }

    /// Learn from the newest sessions in `root` but `current`, as far back as `key` needs.
    pub fn learn(&self, root: &Path, current: &Path, key: &str) {
        let Ok(folders) = fs::read_dir(root) else { return };
        let mut sessions: Vec<PathBuf> =
            folders.flatten().map(|folder| folder.path()).filter(|path| path != current).collect();
        sessions.sort_unstable_by(|one, other| other.cmp(one));
        let mut newest_first = Vec::new();
        let mut enough = 0;
        for session in sessions.iter().take(SESSIONS_TO_LEARN_FROM) {
            let found = samples_in(&session.join("session.jsonl"));
            enough += found.iter().filter(|(of, _)| of == key).count();
            newest_first.push(found);
            if enough >= MOST_SAMPLES {
                break;
            }
        }
        let mut samples = unpoisoned(&self.samples);
        // What this start has measured by now is newer than all of these.
        let measured = std::mem::take(&mut *samples);
        for (key, sample) in newest_first.into_iter().rev().flatten() {
            add(&mut samples, key, sample);
        }
        for (key, newer) in measured {
            newer.into_iter().for_each(|sample| add(&mut samples, key.clone(), sample));
        }
    }
}

impl Sample {
    fn new(audio: f64, wall: f64) -> Option<Self> {
        (is_positive(audio) && is_positive(wall)).then_some(Self { audio, wall })
    }
}

fn add(samples: &mut HashMap<String, VecDeque<Sample>>, key: String, sample: Sample) {
    let samples = samples.entry(key).or_default();
    if samples.len() == MOST_SAMPLES {
        samples.pop_front();
    }
    samples.push_back(sample);
}

fn is_positive(value: f64) -> bool {
    value.is_finite() && value > 0.0
}

fn samples_in(log: &Path) -> Vec<(String, Sample)> {
    let Ok(log) = fs::read_to_string(log) else { return Vec::new() };
    let sample = |line: &str| {
        let event: Map<String, Value> =
            line.contains("\"transcription\"").then(|| serde_json::from_str(line).ok())??;
        let text = |key: &str| event.get(key).and_then(Value::as_str);
        let number = |key: &str| event.get(key).and_then(Value::as_f64).unwrap_or(0.0);
        if text("event") != Some("transcription") || text("error").is_some_and(|error| !error.is_empty()) {
            return None;
        }
        let sample = Sample::new(number("audio_seconds"), number("wall_seconds") - number("output_seconds"))?;
        Some((format!("{}|{}|{}", text("model")?, text("engine")?, text("device")?), sample))
    };
    log.lines().filter_map(sample).collect()
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;
    use crate::files::testing::Scratch;
    use crate::history::testing::session;

    fn learnt(samples: &[(f64, f64)]) -> Timing {
        let timing = Timing::default();
        samples.iter().for_each(|(audio, wall)| timing.record("m".into(), *audio, *wall));
        timing
    }

    #[test]
    fn the_estimate_follows_the_line_through_past_ones() {
        let timing = learnt(&[(1.0, 1.5), (2.0, 2.0), (4.0, 3.0), (0.0, 9.0), (3.0, f64::NAN)]);
        assert!((timing.estimate("m", 10.0).unwrap() - 6.0).abs() < 1e-9);
        assert_eq!(timing.estimate("other", 10.0), None);
        assert_eq!(timing.estimate("m", 0.0), None);
        assert_eq!(learnt(&[(1.0, 1.0), (2.0, 2.0)]).estimate("m", 3.0), None);
    }

    #[test]
    fn without_a_line_that_makes_sense_it_is_the_median() {
        assert_eq!(learnt(&[(2.0, 1.0), (2.0, 5.0), (2.0, 3.0)]).estimate("m", 9.0), Some(3.0));
        assert_eq!(learnt(&[(1.0, 4.0), (2.0, 2.0), (3.0, 1.0), (4.0, 0.5)]).estimate("m", 9.0), Some(1.5));
        assert_eq!(learnt(&[(1.0, 0.001), (2.0, 0.001), (3.0, 0.001)]).estimate("m", 9.0), Some(0.05));
    }

    #[test]
    fn a_new_start_learns_from_earlier_sessions_and_its_own_count_as_the_newest() {
        let root = Scratch::new();
        let line = |seconds: f64, error: Value| {
            json!({"event": "transcription", "model": "m", "engine": "e", "device": "d", "audio_seconds": 1.0,
                   "wall_seconds": seconds + 1.0, "output_seconds": 1.0, "error": error})
        };
        let old: Vec<Value> = (0..300).map(|_| line(9.0, Value::Null)).collect();
        session(&root, "20260919T080001Z-0123abcd", &old);
        let newer: Vec<Value> =
            (0..198).map(|_| line(2.0, Value::Null)).chain([line(70.0, json!("no memory"))]).collect();
        session(&root, "20260920T080001Z-0123abcd", &newer);
        let current = session(&root, "20260921T080001Z-0123abcd", &[line(500.0, Value::Null)]);
        let timing = Timing::default();
        timing.record("m|e|d".into(), 1.0, 4.0);
        timing.learn(&root, &current, "m|e|d");
        let samples = unpoisoned(&timing.samples)["m|e|d"].clone();
        assert_eq!(samples.len(), 200);
        assert_eq!(samples.iter().filter(|sample| sample.wall == 2.0).count(), 198);
        assert_eq!((samples[0].wall, samples[199].wall), (9.0, 4.0));
    }
}
