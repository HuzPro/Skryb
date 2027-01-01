//! Whisper / Qwen3-ASR 128-mel front end: 400-sample exact `16 x 25` mixed-radix FFT in `f64`,
//! 160-sample hop, Slaney filterbank, log10 compression clamped 8 decades below peak, scaled to `[-1, 1]`.

use std::f64::consts::PI;
use std::sync::OnceLock;

pub const SAMPLE_RATE: usize = 16_000;
pub const N_FFT: usize = 400;
pub const HOP_LENGTH: usize = 160;
pub const MEL_BINS: usize = 128;
pub const FREQ_BINS: usize = N_FFT / 2 + 1;

const POWER_FLOOR: f32 = 1e-10;
const LOG_DYNAMIC_RANGE: f32 = 8.0;
const LOG_SHIFT: f32 = 4.0;
const SLANEY_LINEAR_HZ: f64 = 200.0 / 3.0;
const SLANEY_LOG_HZ: f64 = 1000.0;

struct MelTables {
    window: [f32; N_FFT],
    filterbank: Vec<f32>, // [MEL_BINS * FREQ_BINS]
    dft25_re: [[f64; 25]; 25],
    dft25_im: [[f64; 25]; 25],
    tw400_re: [[f64; 25]; 16],
    tw400_im: [[f64; 25]; 16],
    rad16_re: [f64; 8],
    rad16_im: [f64; 8],
}

fn tables() -> &'static MelTables {
    static TABLES: OnceLock<MelTables> = OnceLock::new();
    TABLES.get_or_init(|| {
        let mut window = [0.0_f32; N_FFT];
        for (i, slot) in window.iter_mut().enumerate() {
            // Matches `np.hanning(401)[:-1]`: periodic Hann window of length 400.
            *slot = (0.5 - 0.5 * (2.0 * PI * i as f64 / N_FFT as f64).cos()) as f32;
        }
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
        let filterbank = build_whisper_filterbank();
        MelTables { window, filterbank, dft25_re, dft25_im, tw400_re, tw400_im, rad16_re, rad16_im }
    })
}

impl MelTables {
    fn power_spectrum(&self, x: &[f64; N_FFT], out_power: &mut [f32; FREQ_BINS]) {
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

fn hz_to_mel(hz: f64) -> f64 {
    let log_step = 6.4_f64.ln() / 27.0;
    if hz < SLANEY_LOG_HZ {
        hz / SLANEY_LINEAR_HZ
    } else {
        SLANEY_LOG_HZ / SLANEY_LINEAR_HZ + (hz / SLANEY_LOG_HZ).ln() / log_step
    }
}

fn mel_to_hz(mel: f64) -> f64 {
    let log_step = 6.4_f64.ln() / 27.0;
    let mel_log_start = SLANEY_LOG_HZ / SLANEY_LINEAR_HZ;
    if mel < mel_log_start { mel * SLANEY_LINEAR_HZ } else { SLANEY_LOG_HZ * (log_step * (mel - mel_log_start)).exp() }
}

/// `[128, 201]` Slaney-normalized triangular mel filterbank matching Whisper / Qwen3-ASR.
pub fn build_whisper_filterbank() -> Vec<f32> {
    let max_hz = SAMPLE_RATE as f64 / 2.0;
    let min_mel = hz_to_mel(0.0);
    let max_mel = hz_to_mel(max_hz);
    let edges: Vec<f64> = (0..=MEL_BINS + 1)
        .map(|i| mel_to_hz(min_mel + (max_mel - min_mel) * i as f64 / (MEL_BINS + 1) as f64))
        .collect();
    let freqs: Vec<f64> = (0..FREQ_BINS).map(|k| k as f64 * SAMPLE_RATE as f64 / N_FFT as f64).collect();

    let mut filters = vec![0.0_f32; MEL_BINS * FREQ_BINS];
    for m in 0..MEL_BINS {
        let left = edges[m];
        let center = edges[m + 1];
        let right = edges[m + 2];
        let w_left = center - left;
        let w_right = right - center;
        let norm = 2.0 / (right - left);
        for (k, &f) in freqs.iter().enumerate() {
            let rising = (f - left) / w_left;
            let falling = (right - f) / w_right;
            let tri = rising.min(falling).max(0.0);
            filters[m * FREQ_BINS + k] = (tri * norm) as f32;
        }
    }
    filters
}

/// Computes `[128, frames]` (mel-major, `frames = samples.len() / 160`) Whisper/Qwen3-ASR log-mel features.
pub fn log_mel_features(samples: &[f32]) -> (Vec<f32>, usize) {
    let frames = samples.len() / HOP_LENGTH;
    if frames == 0 {
        return (Vec::new(), 0);
    }
    let tbl = tables();
    let pad = N_FFT / 2;
    let n = samples.len();
    let mut padded = vec![0.0_f32; n + 2 * pad];
    padded[pad..pad + n].copy_from_slice(samples);
    if n > 1 {
        for k in 1..=pad {
            let left_src = reflect_index(k, n);
            let right_src = reflect_index(n - 1 + k, n);
            padded[pad - k] = samples[left_src];
            padded[pad + n - 1 + k] = samples[right_src];
        }
    } else if n == 1 {
        padded.fill(samples[0]);
    }

    let mut mel = vec![0.0_f32; MEL_BINS * frames];
    let mut frame_buf = [0.0_f64; N_FFT];
    let mut power = [0.0_f32; FREQ_BINS];
    let mut max_log = f32::NEG_INFINITY;

    for t in 0..frames {
        let slice = &padded[t * HOP_LENGTH..t * HOP_LENGTH + N_FFT];
        for i in 0..N_FFT {
            frame_buf[i] = f64::from(slice[i] * tbl.window[i]);
        }
        tbl.power_spectrum(&frame_buf, &mut power);
        for m in 0..MEL_BINS {
            let frow = &tbl.filterbank[m * FREQ_BINS..(m + 1) * FREQ_BINS];
            let mut acc = 0.0_f32;
            for k in 0..FREQ_BINS {
                acc += power[k] * frow[k];
            }
            let v = acc.max(POWER_FLOOR).log10();
            if v > max_log {
                max_log = v;
            }
            mel[m * frames + t] = v;
        }
    }

    let floor = max_log - LOG_DYNAMIC_RANGE;
    let inv_shift = 1.0_f32 / LOG_SHIFT;
    for v in &mut mel {
        *v = (v.max(floor) + LOG_SHIFT) * inv_shift;
    }
    (mel, frames)
}

fn reflect_index(idx: usize, len: usize) -> usize {
    let period = 2 * (len - 1);
    let r = idx % period;
    if r < len { r } else { period - r }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn whisper_log_mel_shape_and_values_are_finite_for_silence_and_tone() {
        let silence = vec![0.0_f32; SAMPLE_RATE];
        let (mel_s, frames_s) = log_mel_features(&silence);
        assert_eq!(frames_s, 100);
        assert_eq!(mel_s.len(), MEL_BINS * 100);
        assert!(mel_s.iter().all(|v| v.is_finite()));

        let tone: Vec<f32> =
            (0..8000).map(|i| (2.0 * std::f32::consts::PI * 440.0 * i as f32 / 16000.0).sin() * 0.5).collect();
        let (mel_t, frames_t) = log_mel_features(&tone);
        assert_eq!(frames_t, 50);
        assert!(mel_t.iter().all(|v| v.is_finite()));
        let min_v = mel_t.iter().copied().fold(f32::INFINITY, f32::min);
        let max_v = mel_t.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        assert!(max_v - min_v <= 2.0 + 1e-4);
        assert!(max_v > min_v + 0.5);
    }
}
