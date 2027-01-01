//! Stateful windowed-sinc polyphase resampler to 16 kHz mono float32.

use std::f64::consts::PI;

pub const RATE: u32 = 16_000;

const ZERO_CROSSINGS: f64 = 8.0;
const PASSBAND: f64 = 0.92;

/// Windowed-sinc resampler to 16 kHz that keeps filter state across blocks with zero drift.
pub struct Resampler {
    rate: u32,
    up: u64,
    down: u64,
    half: usize,
    taps: usize,
    kernels: Vec<f32>,
    buffer: Vec<f32>,
    first: i64,
    next: u64,
}

impl Resampler {
    pub fn new(rate: u32) -> Self {
        assert!(rate > 0, "sample rate must be positive");
        let common = gcd(rate, RATE);
        let up = u64::from(RATE / common);
        let down = u64::from(rate / common);
        if up == down {
            return Self {
                rate,
                up,
                down,
                half: 0,
                taps: 0,
                kernels: Vec::new(),
                buffer: Vec::new(),
                first: 0,
                next: 0,
            };
        }
        let cutoff = 0.5 * (f64::from(RATE) / f64::from(rate)).min(1.0) * PASSBAND;
        let half = (ZERO_CROSSINGS / (2.0 * cutoff)).ceil() as usize;
        let taps = 2 * half;
        let mut kernels = Vec::with_capacity(up as usize * taps);
        for phase in 0..up {
            let frac = phase as f64 / up as f64;
            for k in 0..taps {
                let tap = (k as i64 - half as i64 + 1) as f64;
                let distance = tap - frac;
                let ratio = (distance / half as f64).clamp(-1.0, 1.0);
                let window = 0.5 * (1.0 + (PI * ratio).cos());
                let value = 2.0 * cutoff * sinc(2.0 * cutoff * distance) * window;
                kernels.push(value as f32);
            }
        }
        Self { rate, up, down, half, taps, kernels, buffer: vec![0.0; half], first: -(half as i64), next: 0 }
    }

    pub fn rate(&self) -> u32 {
        self.rate
    }

    pub fn push(&mut self, samples: &[f32], out: &mut Vec<f32>) {
        if self.taps == 0 {
            out.extend_from_slice(samples);
            return;
        }
        self.buffer.extend_from_slice(samples);
        let usable = self.first + self.buffer.len() as i64 - 1 - self.half as i64;
        if usable >= 0 {
            let last = ((usable as u64 + 1) * self.up - 1) / self.down;
            if last >= self.next {
                let count = (last + 1 - self.next) as usize;
                out.reserve(count);
                let tap_start = -(self.half as i64) + 1;
                for output_idx in self.next..=last {
                    let product = output_idx * self.down;
                    let base = (product / self.up) as i64;
                    let phase = (product % self.up) as usize;
                    let start = (base - self.first + tap_start) as usize;
                    let kernel = &self.kernels[phase * self.taps..(phase + 1) * self.taps];
                    let window = &self.buffer[start..start + self.taps];
                    out.push(dot(window, kernel));
                }
                self.next = last + 1;
            }
        }
        let keep_from = (self.next * self.down / self.up) as i64 - self.half as i64 + 1;
        let drop = (keep_from - self.first).max(0) as usize;
        let drop = drop.min(self.buffer.len());
        if drop > 0 {
            self.buffer.drain(..drop);
            self.first += drop as i64;
        }
    }

    pub fn process(&mut self, samples: &[f32]) -> Vec<f32> {
        let mut out = Vec::new();
        self.push(samples, &mut out);
        out
    }

    /// Samples still held back in the filter, padded on the right with silence.
    pub fn flush(&mut self) -> Vec<f32> {
        if self.taps == 0 {
            return Vec::new();
        }
        let pad = vec![0.0f32; self.half + 1];
        self.process(&pad)
    }
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut lanes = [0.0f32; 8];
    let (a_chunks, a_rest) = a.as_chunks::<8>();
    let (b_chunks, b_rest) = b.as_chunks::<8>();
    for (ac, bc) in a_chunks.iter().zip(b_chunks) {
        for i in 0..8 {
            lanes[i] += ac[i] * bc[i];
        }
    }
    let tail: f32 = a_rest.iter().zip(b_rest).map(|(x, y)| x * y).sum();
    lanes.iter().sum::<f32>() + tail
}

fn sinc(x: f64) -> f64 {
    if x == 0.0 { 1.0 } else { (PI * x).sin() / (PI * x) }
}

fn gcd(mut a: u32, mut b: u32) -> u32 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tone(rate: u32, freq: f64, seconds: f64) -> Vec<f32> {
        let count = (f64::from(rate) * seconds) as usize;
        (0..count).map(|i| (0.5 * (2.0 * PI * freq * i as f64 / f64::from(rate)).sin()) as f32).collect()
    }

    /// Dominant frequency in Hz using a radix-2 FFT over the largest power-of-two prefix.
    fn peak_hz(audio: &[f32]) -> f64 {
        let n = 1usize << audio.len().ilog2();
        let mut re: Vec<f64> = audio[..n].iter().map(|&x| f64::from(x)).collect();
        let mut im = vec![0.0f64; n];
        fft_in_place(&mut re, &mut im);
        let (best_k, _) =
            (1..n / 2).map(|k| (k, re[k] * re[k] + im[k] * im[k])).max_by(|a, b| a.1.total_cmp(&b.1)).unwrap();
        best_k as f64 * f64::from(RATE) / n as f64
    }

    fn fft_in_place(re: &mut [f64], im: &mut [f64]) {
        let n = re.len();
        let mut j = 0usize;
        for i in 1..n {
            let mut bit = n >> 1;
            while j & bit != 0 {
                j ^= bit;
                bit >>= 1;
            }
            j ^= bit;
            if i < j {
                re.swap(i, j);
                im.swap(i, j);
            }
        }
        let mut len = 2;
        while len <= n {
            let half = len / 2;
            let step = -2.0 * PI / len as f64;
            for start in (0..n).step_by(len) {
                for k in 0..half {
                    let angle = step * k as f64;
                    let (wr, wi) = (angle.cos(), angle.sin());
                    let u_r = re[start + k];
                    let u_i = im[start + k];
                    let v_r = re[start + k + half] * wr - im[start + k + half] * wi;
                    let v_i = re[start + k + half] * wi + im[start + k + half] * wr;
                    re[start + k] = u_r + v_r;
                    im[start + k] = u_i + v_i;
                    re[start + k + half] = u_r - v_r;
                    im[start + k + half] = u_i - v_i;
                }
            }
            len <<= 1;
        }
    }

    #[test]
    fn every_common_device_rate_keeps_speech_tones_and_their_level() {
        for rate in [8_000, 16_000, 22_050, 44_100, 48_000, 96_000, 192_000] {
            let input = tone(rate, 1_000.0, 3.0);
            let audio = Resampler::new(rate).process(&input);
            assert!(audio.len().abs_diff(3 * RATE as usize) < 64, "rate={rate} len={}", audio.len());
            let middle = &audio[RATE as usize / 2..audio.len() - RATE as usize / 2];
            assert!((peak_hz(middle) - 1_000.0).abs() < 2.0, "rate={rate}");
            let rms = (middle.iter().map(|&x| f64::from(x) * f64::from(x)).sum::<f64>() / middle.len() as f64).sqrt();
            assert!((rms - 0.5 / 2.0f64.sqrt()).abs() < 0.01, "rate={rate} rms={rms}");
        }
    }

    #[test]
    fn sounds_above_what_16k_can_hold_are_filtered_out_rather_than_folded_into_speech() {
        let input = tone(48_000, 11_000.0, 2.0);
        let audio = Resampler::new(48_000).process(&input);
        let middle = &audio[RATE as usize / 2..audio.len() - RATE as usize / 2];
        let peak = middle.iter().map(|x| x.abs()).fold(0.0f32, f32::max);
        assert!(peak < 0.005, "11 kHz aliased with peak {peak}");
    }

    #[test]
    fn resampling_block_by_block_gives_exactly_what_one_pass_gives() {
        for rate in [44_100u32, 48_000] {
            let mut seed = 5u64;
            let audio: Vec<f32> = (0..rate as usize * 4)
                .map(|_| {
                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    ((seed >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0
                })
                .collect();
            let whole = Resampler::new(rate).process(&audio);
            let mut blocks = Resampler::new(rate);
            let mut pieces = Vec::new();
            for chunk in audio.chunks(rate as usize / 100) {
                blocks.push(chunk, &mut pieces);
            }
            assert_eq!(pieces, whole, "rate={rate}");
        }
    }

    #[test]
    fn ten_minutes_at_44_1k_in_odd_sized_blocks_neither_gains_nor_loses_a_sample() {
        let mut resampler = Resampler::new(44_100);
        let block = vec![0.0f32; 44_100 * 60 + 37];
        let mut produced = 0usize;
        for _ in 0..10 {
            produced += resampler.process(&block).len();
        }
        let expected = block.len() as f64 * 10.0 * f64::from(RATE) / 44_100.0;
        assert!((produced as f64 - expected).abs() <= 16.0, "produced={produced} expected={expected}");
    }
}
