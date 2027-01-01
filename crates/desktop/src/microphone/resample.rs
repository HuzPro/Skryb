//! Turns whatever rate the microphone runs at into the 16 kHz the speech models hear.

use std::f64::consts::PI;

pub const SAMPLE_RATE: u32 = 16_000;

/// Sound up to here passes unchanged; nothing above half of either rate gets through.
const PASS_SHARE: f64 = 0.9375;
/// How far down whatever would fold back into speech is pushed.
const REJECTION_DB: f64 = 90.0;

/// A windowed-sinc filter with one row of weights for each place an output sample can fall between
/// two input samples. The output lines up with the input: nothing is delayed or cut.
pub struct Resampler {
    up: usize,
    down: usize,
    taps: usize,
    weights: Vec<f32>,
    input: Vec<f32>,
    /// Where the next output sample falls: a whole input sample, and `up`-ths of one.
    at: usize,
    phase: usize,
}

impl Resampler {
    pub fn new(input_rate: u32) -> Self {
        let shared = greatest_common_divisor(input_rate, SAMPLE_RATE);
        let (up, down) = ((SAMPLE_RATE / shared) as usize, (input_rate / shared) as usize);
        if up == down {
            return Self { up, down, taps: 0, weights: Vec::new(), input: Vec::new(), at: 0, phase: 0 };
        }
        let edge = f64::from(input_rate.min(SAMPLE_RATE)) / 2.0;
        let transition = edge * (1.0 - PASS_SHARE) / f64::from(input_rate);
        let half = ((REJECTION_DB - 7.95) / (14.36 * transition) / 2.0).ceil() as usize;
        let cutoff = edge * (1.0 + PASS_SHARE) / f64::from(input_rate);
        let taps = 2 * half;
        Self { up, down, taps, weights: weights(up, half, cutoff), input: vec![0.0; half - 1], at: 0, phase: 0 }
    }

    pub fn push(&mut self, samples: &[f32], out: &mut Vec<f32>) {
        if self.taps == 0 {
            out.extend_from_slice(samples);
            return;
        }
        self.input.extend_from_slice(samples);
        while let Some(heard) = self.input.get(self.at..self.at + self.taps) {
            let row = self.phase * self.taps;
            out.push(weigh(heard, &self.weights[row..row + self.taps]));
            self.phase += self.down;
            self.at += self.phase / self.up;
            self.phase %= self.up;
        }
        let used = self.at.min(self.input.len());
        self.input.drain(..used);
        self.at -= used;
    }

    /// The samples still inside the filter, once no more sound follows.
    pub fn finish(&mut self, out: &mut Vec<f32>) {
        if self.taps > 0 {
            self.push(&vec![0.0; self.taps / 2], out);
        }
    }
}

fn weigh(samples: &[f32], weights: &[f32]) -> f32 {
    let mut lanes = [0.0f32; 8];
    let (samples, samples_rest) = samples.as_chunks::<8>();
    let (weights, weights_rest) = weights.as_chunks::<8>();
    for (samples, weights) in samples.iter().zip(weights) {
        for lane in 0..8 {
            lanes[lane] += samples[lane] * weights[lane];
        }
    }
    let rest: f32 = samples_rest.iter().zip(weights_rest).map(|(sample, weight)| sample * weight).sum();
    lanes.iter().sum::<f32>() + rest
}

fn weights(up: usize, half: usize, cutoff: f64) -> Vec<f32> {
    let beta = 0.1102 * (REJECTION_DB - 8.7);
    let mut all = Vec::with_capacity(up * 2 * half);
    let mut row = Vec::with_capacity(2 * half);
    for phase in 0..up {
        row.clear();
        row.extend((0..2 * half).map(|tap| {
            let away = tap as f64 - (half - 1) as f64 - phase as f64 / up as f64;
            let across = away / half as f64;
            let window = bessel(beta * (1.0 - across * across).max(0.0).sqrt());
            sinc(cutoff * away) * window
        }));
        let sum: f64 = row.iter().sum();
        all.extend(row.iter().map(|weight| (weight / sum) as f32));
    }
    all
}

fn sinc(x: f64) -> f64 {
    if x == 0.0 { 1.0 } else { (PI * x).sin() / (PI * x) }
}

/// The modified Bessel function of order zero, which shapes a Kaiser window.
fn bessel(x: f64) -> f64 {
    let quarter = x * x / 4.0;
    let (mut term, mut sum) = (1.0, 1.0);
    for step in 1..60 {
        term *= quarter / f64::from(step * step);
        sum += term;
    }
    sum
}

fn greatest_common_divisor(a: u32, b: u32) -> u32 {
    if b == 0 { a } else { greatest_common_divisor(b, a % b) }
}

#[cfg(test)]
mod tests {
    use super::*;

    const RATES: [u32; 9] = [8_000, 11_025, 22_050, 24_000, 32_000, 44_100, 48_000, 96_000, 192_000];

    fn tone(rate: u32, hertz: f64, seconds: f64) -> Vec<f32> {
        (0..(f64::from(rate) * seconds) as usize)
            .map(|index| (0.5 * (2.0 * PI * hertz * index as f64 / f64::from(rate)).sin()) as f32)
            .collect()
    }

    fn resampled(rate: u32, input: &[f32], packet: usize) -> Vec<f32> {
        let mut resampler = Resampler::new(rate);
        let mut out = Vec::new();
        for packet in input.chunks(packet) {
            resampler.push(packet, &mut out);
        }
        resampler.finish(&mut out);
        out
    }

    /// The loudest sample away from both ends, in decibels against the tone that went in.
    fn level(samples: &[f32]) -> f64 {
        let middle = &samples[1600..samples.len() - 1600];
        let energy: f64 = middle.iter().map(|&x| f64::from(x) * f64::from(x)).sum();
        10.0 * (energy / middle.len() as f64 / 0.125).log10()
    }

    #[test]
    fn speech_comes_through_every_rate_at_its_own_loudness_and_time() {
        for rate in RATES {
            for hertz in [100.0, 1000.0, 3000.0, 3700.0, 5000.0, 7400.0] {
                if hertz >= f64::from(rate.min(SAMPLE_RATE)) / 2.0 * PASS_SHARE {
                    continue;
                }
                let got = resampled(rate, &tone(rate, hertz, 0.5), 441);
                let wanted = tone(SAMPLE_RATE, hertz, 0.5);
                assert!(got.len().abs_diff(wanted.len()) <= 1, "{rate} Hz");
                let worst = got[800..7000]
                    .iter()
                    .zip(&wanted[800..7000])
                    .map(|(got, wanted)| (got - wanted).abs())
                    .fold(0.0, f32::max);
                assert!(worst < 1e-4, "{hertz} Hz at {rate} Hz is off by {worst}");
            }
        }
    }

    #[test]
    fn nothing_too_high_to_keep_folds_back_into_the_speech() {
        for rate in RATES.into_iter().filter(|&rate| rate > SAMPLE_RATE) {
            for hertz in [8_000.0, 8_500.0, 10_000.0, 15_900.0, 23_000.0, 40_000.0, 90_000.0] {
                if hertz < f64::from(rate) / 2.0 {
                    let folded = level(&resampled(rate, &tone(rate, hertz, 0.5), 480));
                    assert!(folded < -80.0, "{hertz} Hz at {rate} Hz leaves {folded:.1} dB");
                }
            }
        }
    }

    #[test]
    fn the_size_of_the_packets_changes_nothing() {
        let input = tone(44_100, 440.0, 0.3);
        let whole = resampled(44_100, &input, input.len());
        for packet in [1, 7, 441, 1000] {
            assert_eq!(resampled(44_100, &input, packet), whole);
        }
    }

    #[test]
    fn a_microphone_already_at_sixteen_kilohertz_is_left_alone() {
        let input = tone(SAMPLE_RATE, 440.0, 0.1);
        assert_eq!(resampled(SAMPLE_RATE, &input, 160), input);
    }

    #[test]
    fn a_recording_of_nothing_or_of_one_sample_is_no_problem() {
        assert!(resampled(48_000, &[], 480).is_empty());
        assert_eq!(resampled(48_000, &[0.5], 480).len(), 1);
    }
}
