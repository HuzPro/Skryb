//! Causal log-mel spectrogram frontend without per-utterance normalization.

use std::f64::consts::PI;

use crate::engine::SAMPLE_RATE;
use crate::error::{Result, StreamingError};

const SLANEY_LINEAR_HZ: f64 = 200.0 / 3.0;
const SLANEY_LOG_HZ: f64 = 1000.0;

/// Configuration for the NeMo causal log-mel preprocessor (`normalize: NA`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LogMelConfig {
    pub sample_rate: usize,
    pub n_fft: usize,
    pub hop_length: usize,
    pub win_length: usize,
    pub n_mels: usize,
    pub preemph: f32,
    pub log_zero_guard: f32,
}

impl Default for LogMelConfig {
    fn default() -> Self {
        Self {
            sample_rate: SAMPLE_RATE,
            n_fft: 512,
            hop_length: 160,
            win_length: 400,
            n_mels: 128,
            preemph: 0.97,
            log_zero_guard: 5.960_464e-8,
        }
    }
}

/// Time-major log-mel features `[n_frames, n_mels]`.
#[derive(Debug, Clone, PartialEq)]
pub struct MelSpectrogram {
    pub data: Vec<f32>,
    pub n_frames: usize,
    pub n_mels: usize,
}

impl MelSpectrogram {
    /// Returns the log-mel energy at `(frame, mel)`.
    pub fn get(&self, frame: usize, mel: usize) -> f32 {
        self.data[frame * self.n_mels + mel]
    }
}

/// Causal STFT + Slaney mel filterbank + log preprocessor matching `StreamingLogMelPreprocessor`.
#[derive(Debug, Clone)]
pub struct CausalLogMel {
    config: LogMelConfig,
    /// Window centered inside `n_fft` samples (`[n_fft]`).
    centered_window: Vec<f32>,
    /// Row-major mel filterbank `[n_mels, n_fft / 2 + 1]`.
    fb: Vec<f32>,
    /// Precomputed twiddle tables for radix-2 FFT when `n_fft` is a power of two.
    twiddle_re: Vec<f32>,
    twiddle_im: Vec<f32>,
}

impl CausalLogMel {
    /// Creates a causal log-mel extractor using standard symmetric Hann window and Slaney mel filters.
    pub fn new(config: LogMelConfig) -> Self {
        Self::try_new(config).expect("valid log-mel configuration")
    }

    /// Fallible constructor validating non-zero FFT, window, hop, and mel dimensions.
    pub fn try_new(config: LogMelConfig) -> Result<Self> {
        validate_log_mel_config(&config)?;
        let window = symmetric_hann_window(config.win_length);
        let fb = slaney_mel_filterbank(config.sample_rate, config.n_fft, config.n_mels);
        Self::with_buffers(config, &window, fb)
    }

    /// Creates a causal log-mel extractor using checkpoint-loaded `window` and `fb` buffers.
    pub fn with_buffers(config: LogMelConfig, window: &[f32], fb: Vec<f32>) -> Result<Self> {
        validate_log_mel_config(&config)?;
        let n_bins = config.n_fft / 2 + 1;
        let expected_fb = config
            .n_mels
            .checked_mul(n_bins)
            .ok_or_else(|| StreamingError::Model("mel filterbank size overflow".to_owned()))?;
        if fb.len() != expected_fb {
            return Err(StreamingError::Model(format!(
                "mel filterbank length {} does not match [{}, {}]",
                fb.len(),
                config.n_mels,
                n_bins
            )));
        }
        let centered_window = center_window(window, config.n_fft);
        let (twiddle_re, twiddle_im) = build_fft_twiddles(config.n_fft);
        Ok(Self { config, centered_window, fb, twiddle_re, twiddle_im })
    }

    /// Preprocessor configuration.
    pub fn config(&self) -> &LogMelConfig {
        &self.config
    }

    /// Computes unnormalized causal log-mel features `[n_frames, n_mels]` from mono 16 kHz PCM.
    pub fn extract(&self, audio: &[f32]) -> MelSpectrogram {
        let n_mels = self.config.n_mels;
        if audio.is_empty() {
            return MelSpectrogram { data: Vec::new(), n_frames: 0, n_mels };
        }

        let n_fft = self.config.n_fft;
        let hop = self.config.hop_length.max(1);
        let pad = n_fft / 2;
        let n_bins = n_fft / 2 + 1;

        let mut pre = Vec::with_capacity(audio.len());
        pre.push(audio[0]);
        for i in 1..audio.len() {
            pre.push(audio[i] - self.config.preemph * audio[i - 1]);
        }

        let padded = reflect_pad(&pre, pad);
        if padded.len() < n_fft {
            return MelSpectrogram { data: Vec::new(), n_frames: 0, n_mels };
        }
        let n_frames = 1 + (padded.len() - n_fft) / hop;
        let mut out = vec![0.0f32; n_frames * n_mels];

        let mut re = vec![0.0f32; n_fft];
        let mut im = vec![0.0f32; n_fft];
        let mut power = vec![0.0f32; n_bins];
        let guard = self.config.log_zero_guard;
        let is_pow2 = n_fft.is_power_of_two();

        for frame in 0..n_frames {
            let start = frame * hop;
            for i in 0..n_fft {
                re[i] = padded[start + i] * self.centered_window[i];
                im[i] = 0.0;
            }
            if is_pow2 {
                fft_radix2(&mut re, &mut im, &self.twiddle_re, &self.twiddle_im);
            } else {
                dft_direct(&re, &mut im, &mut power, n_bins);
            }
            if is_pow2 {
                for k in 0..n_bins {
                    power[k] = re[k] * re[k] + im[k] * im[k];
                }
            }
            let row = &mut out[frame * n_mels..(frame + 1) * n_mels];
            for (m, dst) in row.iter_mut().enumerate() {
                let bank = &self.fb[m * n_bins..(m + 1) * n_bins];
                let mut sum = 0.0f32;
                for k in 0..n_bins {
                    sum += bank[k] * power[k];
                }
                *dst = (sum + guard).ln();
            }
        }

        MelSpectrogram { data: out, n_frames, n_mels }
    }
}

fn validate_log_mel_config(config: &LogMelConfig) -> Result<()> {
    if config.sample_rate == 0
        || config.n_fft == 0
        || config.n_mels == 0
        || config.hop_length == 0
        || config.win_length == 0
    {
        return Err(StreamingError::Model("log-mel parameters must all be non-zero".to_owned()));
    }
    Ok(())
}

/// Builds a symmetric Hann window matching `torch.hann_window(win_length, periodic=False)`.
pub fn symmetric_hann_window(win_length: usize) -> Vec<f32> {
    if win_length <= 1 {
        return vec![1.0; win_length];
    }
    let denom = (win_length - 1) as f64;
    (0..win_length).map(|i| (0.5 - 0.5 * (2.0 * PI * i as f64 / denom).cos()) as f32).collect()
}

/// Builds a Slaney-scale, Slaney-normalized mel filterbank `[n_mels, n_fft / 2 + 1]`.
pub fn slaney_mel_filterbank(sample_rate: usize, n_fft: usize, n_mels: usize) -> Vec<f32> {
    let n_bins = n_fft / 2 + 1;
    let nyquist = sample_rate as f64 / 2.0;
    let min_mel = hz_to_mel(0.0);
    let max_mel = hz_to_mel(nyquist);
    let hz_points: Vec<f64> = (0..n_mels + 2)
        .map(|i| {
            let mel = min_mel + (max_mel - min_mel) * i as f64 / (n_mels + 1) as f64;
            mel_to_hz(mel)
        })
        .collect();

    let mut fb = vec![0.0f32; n_mels * n_bins];
    for k in 0..n_bins {
        let freq = nyquist * k as f64 / (n_bins - 1) as f64;
        for m in 0..n_mels {
            let f_left = hz_points[m];
            let f_center = hz_points[m + 1];
            let f_right = hz_points[m + 2];
            let down = (freq - f_left) / (f_center - f_left);
            let up = (f_right - freq) / (f_right - f_center);
            let tri = down.min(up).max(0.0);
            let norm = 2.0 / (f_right - f_left);
            fb[m * n_bins + k] = (tri * norm) as f32;
        }
    }
    fb
}

fn hz_to_mel(hz: f64) -> f64 {
    let log_step = 6.4f64.ln() / 27.0;
    if hz < SLANEY_LOG_HZ {
        hz / SLANEY_LINEAR_HZ
    } else {
        SLANEY_LOG_HZ / SLANEY_LINEAR_HZ + (hz / SLANEY_LOG_HZ).ln() / log_step
    }
}

fn mel_to_hz(mel: f64) -> f64 {
    let log_step = 6.4f64.ln() / 27.0;
    let min_log_mel = SLANEY_LOG_HZ / SLANEY_LINEAR_HZ;
    if mel < min_log_mel { mel * SLANEY_LINEAR_HZ } else { SLANEY_LOG_HZ * (log_step * (mel - min_log_mel)).exp() }
}

fn center_window(window: &[f32], n_fft: usize) -> Vec<f32> {
    let mut centered = vec![0.0f32; n_fft];
    if window.len() >= n_fft {
        centered.copy_from_slice(&window[..n_fft]);
    } else {
        let start = (n_fft - window.len()) / 2;
        centered[start..start + window.len()].copy_from_slice(window);
    }
    centered
}

fn reflect_pad(signal: &[f32], pad: usize) -> Vec<f32> {
    let n = signal.len();
    let mut out = Vec::with_capacity(n + 2 * pad);
    for i in (1..=pad).rev() {
        out.push(signal[reflect_index(-(i as isize), n)]);
    }
    out.extend_from_slice(signal);
    for i in 0..pad {
        out.push(signal[reflect_index((n + i) as isize, n)]);
    }
    out
}

fn reflect_index(mut idx: isize, len: usize) -> usize {
    if len <= 1 {
        return 0;
    }
    let last = (len - 1) as isize;
    while idx < 0 || idx > last {
        if idx < 0 {
            idx = -idx;
        }
        if idx > last {
            idx = 2 * last - idx;
        }
    }
    idx as usize
}

fn build_fft_twiddles(n_fft: usize) -> (Vec<f32>, Vec<f32>) {
    let half = n_fft / 2;
    let mut re = Vec::with_capacity(half);
    let mut im = Vec::with_capacity(half);
    for k in 0..half {
        let angle = -2.0 * PI * k as f64 / n_fft as f64;
        re.push(angle.cos() as f32);
        im.push(angle.sin() as f32);
    }
    (re, im)
}

fn fft_radix2(re: &mut [f32], im: &mut [f32], twiddle_re: &[f32], twiddle_im: &[f32]) {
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

    let mut len = 2usize;
    while len <= n {
        let half = len >> 1;
        let step = n / len;
        let mut base = 0;
        while base < n {
            for k in 0..half {
                let tw = k * step;
                let wr = twiddle_re[tw];
                let wi = twiddle_im[tw];
                let u_idx = base + k;
                let v_idx = u_idx + half;
                let tr = re[v_idx] * wr - im[v_idx] * wi;
                let ti = re[v_idx] * wi + im[v_idx] * wr;
                re[v_idx] = re[u_idx] - tr;
                im[v_idx] = im[u_idx] - ti;
                re[u_idx] += tr;
                im[u_idx] += ti;
            }
            base += len;
        }
        len <<= 1;
    }
}

fn dft_direct(re_in: &[f32], _im_in: &mut [f32], power: &mut [f32], n_bins: usize) {
    let n = re_in.len();
    for (k, p) in power.iter_mut().enumerate().take(n_bins) {
        let mut sr = 0.0f64;
        let mut si = 0.0f64;
        let base = -2.0 * PI * k as f64 / n as f64;
        for (t, &x) in re_in.iter().enumerate() {
            let angle = base * t as f64;
            sr += x as f64 * angle.cos();
            si += x as f64 * angle.sin();
        }
        *p = (sr * sr + si * si) as f32;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn produces_128_mel_bins_over_time_for_one_second() {
        let mel = CausalLogMel::new(LogMelConfig::default());
        let one_second = vec![0.0f32; 16_000];
        let spec = mel.extract(&one_second);
        assert_eq!(spec.n_mels, 128);
        assert_eq!(spec.n_frames, 101);
        let expected_floor = LogMelConfig::default().log_zero_guard.ln();
        assert!(spec.data.iter().all(|&v| (v - expected_floor).abs() < 1e-4));
    }

    #[test]
    fn causal_log_mel_is_invariant_to_trailing_audio_past_window() {
        let mel = CausalLogMel::new(LogMelConfig::default());
        let tone: Vec<f32> = (0..16_000).map(|i| (2.0 * PI * 440.0 * i as f64 / 16_000.0).sin() as f32 * 0.5).collect();
        let mut extended = tone.clone();
        extended.extend((0..8_000).map(|i| ((i % 13) as f32 - 6.0) * 0.1));

        let short_spec = mel.extract(&tone);
        let long_spec = mel.extract(&extended);
        // Interior frames well before the reflect-pad boundary must match bit-for-bit.
        for frame in 5..90 {
            for bin in 0..128 {
                let diff = (short_spec.get(frame, bin) - long_spec.get(frame, bin)).abs();
                assert!(diff < 1e-5, "frame {frame} bin {bin} differed by {diff}");
            }
        }
    }

    #[test]
    fn radix2_fft_matches_direct_dft() {
        let n = 64;
        let input: Vec<f32> = (0..n).map(|i| (i as f32 * 0.37).sin()).collect();
        let mut re = input.clone();
        let mut im = vec![0.0f32; n];
        let (tr, ti) = build_fft_twiddles(n);
        fft_radix2(&mut re, &mut im, &tr, &ti);

        let mut direct_power = vec![0.0f32; n / 2 + 1];
        let mut dummy_im = vec![0.0f32; n];
        dft_direct(&input, &mut dummy_im, &mut direct_power, n / 2 + 1);

        for k in 0..=n / 2 {
            let fft_power = re[k] * re[k] + im[k] * im[k];
            assert!((fft_power - direct_power[k]).abs() < 1e-3);
        }
    }

    #[test]
    fn validates_zero_dimensions_and_filterbank_length() {
        let zero_fft = LogMelConfig { n_fft: 0, ..Default::default() };
        assert!(CausalLogMel::try_new(zero_fft).is_err());

        let zero_mels = LogMelConfig { n_mels: 0, ..Default::default() };
        assert!(CausalLogMel::try_new(zero_mels).is_err());

        let cfg = LogMelConfig::default();
        assert!(CausalLogMel::with_buffers(cfg, &[1.0; 400], vec![0.0; 10]).is_err());
    }
}
