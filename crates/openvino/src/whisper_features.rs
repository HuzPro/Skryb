//! Whisper and Qwen3-ASR audio front end: 400-FFT, 160-hop, 128-bin Slaney log10-mel spectrogram.

use std::f64::consts::PI;
use std::sync::OnceLock;

pub const SAMPLE_RATE: usize = 16_000;
pub const N_FFT: usize = 400;
pub const HOP_LENGTH: usize = 160;
pub const MEL_BIN_COUNT: usize = 128;
pub const ENCODER_WINDOW_SAMPLES: usize = 30 * SAMPLE_RATE;
pub const ENCODER_WINDOW_FRAMES: usize = ENCODER_WINDOW_SAMPLES / HOP_LENGTH;

const FREQ_BINS: usize = N_FFT / 2 + 1;
const MEL_LINEAR_STEP_HZ: f64 = 200.0 / 3.0;
const MEL_LOG_START_HZ: f64 = 1000.0;
const MEL_LOG_START: f64 = MEL_LOG_START_HZ / MEL_LINEAR_STEP_HZ;
const MEL_POWER_FLOOR: f32 = 1e-10;
const LOG_DYNAMIC_RANGE: f32 = 8.0;
const LOG_SHIFT: f32 = 4.0;

/// Computes `[128, samples.len() / 160]` float32 Slaney log10-mel features for 16 kHz audio.
///
/// Matches `whisper_features.py::log_mel_features`: reflect-padded 400-sample periodic Hann STFT,
/// 160-sample hop, 128-bin Slaney filterbank, `log10(max(p, 1e-10))`, clamped to `max - 8`,
/// then shifted and scaled by `(x + 4) / 4`.
pub fn log_mel_features(samples: &[f32]) -> (Vec<f32>, usize) {
    log_mel_features_with_bins(samples, MEL_BIN_COUNT)
}

/// Computes `[mel_bins, samples.len() / 160]` float32 Slaney log10-mel features for 16 kHz audio.
pub fn log_mel_features_with_bins(samples: &[f32], mel_bins: usize) -> (Vec<f32>, usize) {
    let frames = samples.len() / HOP_LENGTH;
    if frames == 0 || mel_bins == 0 {
        return (Vec::new(), 0);
    }

    let hann = hann_window();
    let fft_plan = fft400_plan();
    let filterbank_owned;
    let filterbank: &[f32] = if mel_bins == MEL_BIN_COUNT {
        default_mel_filterbank()
    } else {
        filterbank_owned = build_mel_filterbank(mel_bins);
        &filterbank_owned
    };

    let pad = N_FFT / 2;
    let mut frame_buf = [0.0_f64; N_FFT];
    let mut power = [0.0_f32; FREQ_BINS];
    let mut mel = vec![0.0_f32; mel_bins * frames];
    let mut global_max = f32::NEG_INFINITY;

    for t in 0..frames {
        let base = t * HOP_LENGTH;
        for i in 0..N_FFT {
            let s_idx = reflect_index(base as isize + i as isize - pad as isize, samples.len());
            frame_buf[i] = samples[s_idx] as f64 * hann[i] as f64;
        }
        fft_plan.power_spectrum(&frame_buf, &mut power);

        for m in 0..mel_bins {
            let f_row = &filterbank[m * FREQ_BINS..(m + 1) * FREQ_BINS];
            let mut sum = 0.0_f32;
            for k in 0..FREQ_BINS {
                sum += power[k] * f_row[k];
            }
            let log_val = sum.max(MEL_POWER_FLOOR).log10();
            if log_val > global_max {
                global_max = log_val;
            }
            mel[m * frames + t] = log_val;
        }
    }

    let floor = global_max - LOG_DYNAMIC_RANGE;
    let inv_shift = 1.0_f32 / LOG_SHIFT;
    for v in &mut mel {
        *v = (v.max(floor) + LOG_SHIFT) * inv_shift;
    }
    (mel, frames)
}

/// Computes a 30-second Whisper encoder input `[128, 3000]` float32 log-mel spectrogram.
///
/// Audio shorter than 30 s is zero-padded; audio longer than 30 s is truncated.
pub fn log_mel_spectrogram(samples: &[f32]) -> Vec<f32> {
    log_mel_spectrogram_with_bins(samples, MEL_BIN_COUNT)
}

/// Computes a 30-second Whisper encoder input `[mel_bins, 3000]` float32 log-mel spectrogram.
pub fn log_mel_spectrogram_with_bins(samples: &[f32], mel_bins: usize) -> Vec<f32> {
    let mut padded = vec![0.0_f32; ENCODER_WINDOW_SAMPLES];
    let copy_len = samples.len().min(ENCODER_WINDOW_SAMPLES);
    padded[..copy_len].copy_from_slice(&samples[..copy_len]);
    let (mel, _) = log_mel_features_with_bins(&padded, mel_bins);
    mel
}

fn reflect_index(idx: isize, len: usize) -> usize {
    if len <= 1 {
        return 0;
    }
    let last = (len - 1) as isize;
    let period = 2 * last;
    let mut m = idx.rem_euclid(period);
    if m > last {
        m = period - m;
    }
    m as usize
}

fn hann_window() -> &'static [f32; N_FFT] {
    static WIN: OnceLock<[f32; N_FFT]> = OnceLock::new();
    WIN.get_or_init(|| {
        let mut w = [0.0_f32; N_FFT];
        for (i, slot) in w.iter_mut().enumerate() {
            *slot = (0.5 - 0.5 * (2.0 * PI * i as f64 / N_FFT as f64).cos()) as f32;
        }
        w
    })
}

fn default_mel_filterbank() -> &'static Vec<f32> {
    static FB: OnceLock<Vec<f32>> = OnceLock::new();
    FB.get_or_init(|| build_mel_filterbank(MEL_BIN_COUNT))
}

fn hertz_to_mel(hz: f64) -> f64 {
    let log_step = (6.4_f64).ln() / 27.0;
    if hz < MEL_LOG_START_HZ {
        hz / MEL_LINEAR_STEP_HZ
    } else {
        MEL_LOG_START + (hz / MEL_LOG_START_HZ).ln() / log_step
    }
}

fn mel_to_hertz(mel: f64) -> f64 {
    let log_step = (6.4_f64).ln() / 27.0;
    if mel < MEL_LOG_START {
        mel * MEL_LINEAR_STEP_HZ
    } else {
        MEL_LOG_START_HZ * (log_step * (mel - MEL_LOG_START)).exp()
    }
}

fn build_mel_filterbank(mel_bins: usize) -> Vec<f32> {
    let max_mel = hertz_to_mel(SAMPLE_RATE as f64 / 2.0);
    let edges_count = mel_bins + 2;
    let mut band_edges = Vec::with_capacity(edges_count);
    for i in 0..edges_count {
        let m = max_mel * (i as f64) / ((edges_count - 1) as f64);
        band_edges.push(mel_to_hertz(m));
    }

    let mut fft_freqs = [0.0_f64; FREQ_BINS];
    for (k, slot) in fft_freqs.iter_mut().enumerate() {
        *slot = (k as f64) * (SAMPLE_RATE as f64 / N_FFT as f64);
    }

    let mut fb = vec![0.0_f32; mel_bins * FREQ_BINS];
    for m in 0..mel_bins {
        let left = band_edges[m];
        let center = band_edges[m + 1];
        let right = band_edges[m + 2];
        let w_left = center - left;
        let w_right = right - center;
        let equal_energy = 2.0 / (right - left);
        for (k, &freq) in fft_freqs.iter().enumerate() {
            let rising = (freq - left) / w_left;
            let falling = (right - freq) / w_right;
            let tri = rising.min(falling).max(0.0);
            fb[m * FREQ_BINS + k] = (tri * equal_energy) as f32;
        }
    }
    fb
}

/// Exact mixed-radix 400-point DFT (`400 = 16 * 25`) using precomputed twiddles.
struct Fft400Plan {
    // Twiddle factors W_25^(k * j) for the 25-point inner DFTs.
    dft25_re: [[f64; 25]; 25],
    dft25_im: [[f64; 25]; 25],
    // Combined twiddles W_400^(r * k2) for r in 0..16, k2 in 0..25.
    tw400_re: [[f64; 25]; 16],
    tw400_im: [[f64; 25]; 16],
    // Twiddles for 16-point radix-2 butterflies (stages 1, 2, 4, 8).
    rad16_re: [f64; 8],
    rad16_im: [f64; 8],
}

fn fft400_plan() -> &'static Fft400Plan {
    static PLAN: OnceLock<Fft400Plan> = OnceLock::new();
    PLAN.get_or_init(|| {
        let mut dft25_re = [[0.0_f64; 25]; 25];
        let mut dft25_im = [[0.0_f64; 25]; 25];
        for k in 0..25 {
            for j in 0..25 {
                let angle = -2.0 * PI * ((k * j) % 25) as f64 / 25.0;
                dft25_re[k][j] = angle.cos();
                dft25_im[k][j] = angle.sin();
            }
        }

        let mut tw400_re = [[0.0_f64; 25]; 16];
        let mut tw400_im = [[0.0_f64; 25]; 16];
        for r in 0..16 {
            for k2 in 0..25 {
                let angle = -2.0 * PI * (r * k2) as f64 / 400.0;
                tw400_re[r][k2] = angle.cos();
                tw400_im[r][k2] = angle.sin();
            }
        }

        let mut rad16_re = [0.0_f64; 8];
        let mut rad16_im = [0.0_f64; 8];
        for j in 0..8 {
            let angle = -2.0 * PI * j as f64 / 16.0;
            rad16_re[j] = angle.cos();
            rad16_im[j] = angle.sin();
        }

        Fft400Plan { dft25_re, dft25_im, tw400_re, tw400_im, rad16_re, rad16_im }
    })
}

impl Fft400Plan {
    fn power_spectrum(&self, x: &[f64; N_FFT], out_power: &mut [f32; FREQ_BINS]) {
        // Cooley-Tukey decomposition N = 16 * 25:
        // Index n = 16 * j + r (j in 0..25, r in 0..16),
        // Frequency k = 25 * k1 + k2 (k1 in 0..16, k2 in 0..25).
        // Step 1: 16 real-input 25-point DFTs -> stage[k2][r].
        let mut stage_re = [[0.0_f64; 16]; 25];
        let mut stage_im = [[0.0_f64; 16]; 25];

        for r in 0..16 {
            let mut col = [0.0_f64; 25];
            for j in 0..25 {
                col[j] = x[16 * j + r];
            }
            for k2 in 0..25 {
                let mut re = 0.0_f64;
                let mut im = 0.0_f64;
                let w_re = &self.dft25_re[k2];
                let w_im = &self.dft25_im[k2];
                for j in 0..25 {
                    let v = col[j];
                    re += v * w_re[j];
                    im += v * w_im[j];
                }
                let tr = self.tw400_re[r][k2];
                let ti = self.tw400_im[r][k2];
                stage_re[k2][r] = re * tr - im * ti;
                stage_im[k2][r] = re * ti + im * tr;
            }
        }

        // Step 2: 25 complex 16-point radix-2 FFTs; keep bins 0..=200.
        const BITREV16: [usize; 16] = [0, 8, 4, 12, 2, 10, 6, 14, 1, 9, 5, 13, 3, 11, 7, 15];
        let mut buf_re = [0.0_f64; 16];
        let mut buf_im = [0.0_f64; 16];

        for k2 in 0..25 {
            for i in 0..16 {
                let bi = BITREV16[i];
                buf_re[i] = stage_re[k2][bi];
                buf_im[i] = stage_im[k2][bi];
            }
            let mut half = 1_usize;
            while half < 16 {
                let step = half * 2;
                let tw_stride = 8 / half;
                let mut start = 0;
                while start < 16 {
                    for j in 0..half {
                        let wr = self.rad16_re[j * tw_stride];
                        let wi = self.rad16_im[j * tw_stride];
                        let u_re = buf_re[start + j];
                        let u_im = buf_im[start + j];
                        let v_re = buf_re[start + j + half];
                        let v_im = buf_im[start + j + half];
                        let t_re = v_re * wr - v_im * wi;
                        let t_im = v_re * wi + v_im * wr;
                        buf_re[start + j] = u_re + t_re;
                        buf_im[start + j] = u_im + t_im;
                        buf_re[start + j + half] = u_re - t_re;
                        buf_im[start + j + half] = u_im - t_im;
                    }
                    start += step;
                }
                half = step;
            }
            for k1 in 0..16 {
                let k = 25 * k1 + k2;
                if k < FREQ_BINS {
                    let re = buf_re[k1];
                    let im = buf_im[k1];
                    out_power[k] = (re * re + im * im) as f32;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fft400_power_matches_direct_dft_on_multitone_signal() {
        let mut x = [0.0_f64; N_FFT];
        for (n, slot) in x.iter_mut().enumerate() {
            let t = n as f64 / SAMPLE_RATE as f64;
            *slot = 0.6 * (2.0 * PI * 440.0 * t).sin() + 0.3 * (2.0 * PI * 1800.0 * t).cos() + 0.1;
        }
        let mut fast = [0.0_f32; FREQ_BINS];
        fft400_plan().power_spectrum(&x, &mut fast);

        for (k, &got) in fast.iter().enumerate() {
            let mut re = 0.0_f64;
            let mut im = 0.0_f64;
            for (n, &v) in x.iter().enumerate() {
                let a = -2.0 * PI * (k * n) as f64 / N_FFT as f64;
                re += v * a.cos();
                im += v * a.sin();
            }
            let expected = (re * re + im * im) as f32;
            let tol = expected.abs() * 1e-4 + 1e-4;
            assert!((got - expected).abs() <= tol, "bin {k}: got {got}, expected {expected}");
        }
    }

    #[test]
    fn log_mel_features_computes_real_normalized_spectrogram_not_raw_pcm() {
        let samples: Vec<f32> = (0..16_000)
            .map(|i| 0.5 * (2.0 * std::f32::consts::PI * 1000.0 * i as f32 / SAMPLE_RATE as f32).sin())
            .collect();
        let (mel, frames) = log_mel_features(&samples);
        assert_eq!(frames, 100);
        assert_eq!(mel.len(), MEL_BIN_COUNT * 100);
        assert!(mel.iter().all(|v| v.is_finite()));

        // A 1 kHz pure tone peaks around Slaney bin ~38-44 and stays flat near floor at top bins.
        let low_bin_mean: f32 = (0..frames).map(|t| mel[t]).sum::<f32>() / frames as f32;
        let tone_bin_peak: f32 = (30..55)
            .map(|m| (0..frames).map(|t| mel[m * frames + t]).sum::<f32>() / frames as f32)
            .fold(f32::NEG_INFINITY, f32::max);
        let high_bin_mean: f32 = (0..frames).map(|t| mel[125 * frames + t]).sum::<f32>() / frames as f32;
        assert!(tone_bin_peak > low_bin_mean + 0.5, "tone_bin_peak={tone_bin_peak} low={low_bin_mean}");
        assert!(tone_bin_peak > high_bin_mean + 0.5, "tone_bin_peak={tone_bin_peak} high={high_bin_mean}");

        // Exact golden comparison against whisper_features.py on a 440 Hz + 1000 Hz waveform.
        let mixed: Vec<f32> = (0..16_000)
            .map(|i| {
                let t = i as f32 / SAMPLE_RATE as f32;
                0.5 * (2.0 * std::f32::consts::PI * 1000.0 * t).sin()
                    + 0.25 * (2.0 * std::f32::consts::PI * 440.0 * t).cos()
            })
            .collect();
        let (m, f) = log_mel_features(&mixed);
        assert_eq!(f, 100);
        for &(bin, frame, expected) in &[
            (0_usize, 0_usize, 0.7239888_f32),
            (0, 50, -0.5255532),
            (16, 25, 1.1939889),
            (38, 50, -0.5255532),
            (64, 75, -0.5255532),
            (127, 99, -0.4086848),
        ] {
            let got = m[bin * f + frame];
            assert!((got - expected).abs() < 1e-3, "mel[{bin},{frame}]: got {got}, expected {expected}");
        }
        let m_min = m.iter().copied().fold(f32::INFINITY, f32::min);
        let m_max = m.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let m_mean = m.iter().sum::<f32>() / m.len() as f32;
        assert!((m_min - (-0.5255532)).abs() < 1e-3, "min={m_min}");
        assert!((m_max - 1.4744468).abs() < 1e-3, "max={m_max}");
        assert!((m_mean - (-0.3642327)).abs() < 1e-3, "mean={m_mean}");

        // Silence maps identically to (-10 + 4) / 4 = -1.5 (all bins at log10(1e-10) = -10).
        let (silent_mel, silent_frames) = log_mel_features(&[0.0_f32; 1600]);
        assert_eq!(silent_frames, 10);
        assert!(silent_mel.iter().all(|&v| (v - (-1.5)).abs() < 1e-5));
    }

    #[test]
    fn log_mel_spectrogram_pads_to_3000_frames() {
        let samples = vec![0.1_f32; 8_000];
        let spec = log_mel_spectrogram(&samples);
        assert_eq!(spec.len(), MEL_BIN_COUNT * ENCODER_WINDOW_FRAMES);
        assert!(spec.iter().all(|v| v.is_finite()));
    }
}
