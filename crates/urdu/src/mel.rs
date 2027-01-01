//! Whisper 128-bin log10-mel spectrogram frontend and 30-second windowing.

use std::f64::consts::PI;
use std::sync::OnceLock;

use rayon::prelude::*;

use crate::error::{Result, UrduError};

/// Sample rate expected by Whisper models (16 kHz mono).
pub const SAMPLE_RATE: usize = 16_000;
/// FFT size from Whisper `preprocessor_config.json`.
pub const N_FFT: usize = 400;
/// STFT hop length in samples (10 ms at 16 kHz).
pub const HOP_LENGTH: usize = 160;
/// Number of Slaney mel bins in Whisper large-v3 / large-v3-turbo.
pub const N_MELS: usize = 128;
/// Number of positive FFT frequency bins (`N_FFT / 2 + 1`).
pub const N_FFT_BINS: usize = N_FFT / 2 + 1;
/// Duration of one Whisper encoder window in seconds.
pub const ENCODER_WINDOW_SECONDS: usize = 30;
/// Samples in one 30-second encoder window.
pub const ENCODER_WINDOW_SAMPLES: usize = ENCODER_WINDOW_SECONDS * SAMPLE_RATE;
/// Log-mel frames in one 30-second encoder window.
pub const ENCODER_WINDOW_FRAMES: usize = ENCODER_WINDOW_SAMPLES / HOP_LENGTH;

const BOUNDARY_SEARCH_SECONDS: usize = 2;
const BOUNDARY_FRAME_SAMPLES: usize = SAMPLE_RATE / 50; // 20 ms
const WINDOW_OVERLAP_SAMPLES: usize = 4 * SAMPLE_RATE;
const SEAM_SPEECH_SAMPLES: usize = 25 * SAMPLE_RATE / 10;
const SPEECH_LEVEL_RATIO: f32 = 0.1;
const CONTEXT_WORDS: usize = 12;
const SEAM_WORDS: usize = 2;

const MEL_LINEAR_STEP_HZ: f64 = 200.0 / 3.0;
const MEL_LOG_START_HZ: f64 = 1000.0;
const MEL_POWER_FLOOR: f32 = 1e-10;
const LOG_DYNAMIC_RANGE: f32 = 8.0;
const LOG_SHIFT: f32 = 4.0;

/// Mel-major log10-mel spectrogram `[n_mels, n_frames]`.
#[derive(Debug, Clone, PartialEq)]
pub struct WhisperMel {
    pub data: Vec<f32>,
    pub n_mels: usize,
    pub n_frames: usize,
}

impl WhisperMel {
    /// Returns the value at `(mel_bin, frame)`.
    #[inline]
    pub fn get(&self, mel: usize, frame: usize) -> f32 {
        self.data[mel * self.n_frames + frame]
    }
}

struct MelTables {
    hann: [f32; N_FFT],
    /// Row-major `[N_MELS, N_FFT_BINS]`.
    filterbank: Vec<f32>,
    /// Precomputed twiddle factors `exp(-2*pi*i * k1 * n2 / 400)` for `k1 in 0..16, n2 in 0..25`.
    twiddle_re: [[f64; 25]; 16],
    twiddle_im: [[f64; 25]; 16],
    /// Precomputed 5-point DFT table `exp(-2*pi*i * k * n / 5)`.
    dft5_re: [[f64; 5]; 5],
    dft5_im: [[f64; 5]; 5],
    /// Precomputed 25-point inter-stage twiddle `exp(-2*pi*i * k1 * n2 / 25)` for `5x5`.
    tw25_re: [[f64; 5]; 5],
    tw25_im: [[f64; 5]; 5],
    /// Precomputed 16-point radix-2 twiddles `exp(-2*pi*i * k / 16)` for `k in 0..8`.
    tw16_re: [f64; 8],
    tw16_im: [f64; 8],
}

fn tables() -> &'static MelTables {
    static TABLES: OnceLock<MelTables> = OnceLock::new();
    TABLES.get_or_init(|| {
        let mut hann = [0.0f32; N_FFT];
        for (n, slot) in hann.iter_mut().enumerate() {
            // Periodic Hann matching `np.hanning(N_FFT + 1)[:-1]`.
            *slot = (0.5 - 0.5 * (2.0 * PI * n as f64 / N_FFT as f64).cos()) as f32;
        }
        let filterbank = slaney_mel_filterbank(SAMPLE_RATE, N_FFT, N_MELS);

        let mut twiddle_re = [[0.0f64; 25]; 16];
        let mut twiddle_im = [[0.0f64; 25]; 16];
        for k1 in 0..16 {
            for n2 in 0..25 {
                let angle = -2.0 * PI * (k1 * n2) as f64 / N_FFT as f64;
                twiddle_re[k1][n2] = angle.cos();
                twiddle_im[k1][n2] = angle.sin();
            }
        }

        let mut dft5_re = [[0.0f64; 5]; 5];
        let mut dft5_im = [[0.0f64; 5]; 5];
        for k in 0..5 {
            for n in 0..5 {
                let angle = -2.0 * PI * (k * n) as f64 / 5.0;
                dft5_re[k][n] = angle.cos();
                dft5_im[k][n] = angle.sin();
            }
        }

        let mut tw25_re = [[0.0f64; 5]; 5];
        let mut tw25_im = [[0.0f64; 5]; 5];
        for k1 in 0..5 {
            for n2 in 0..5 {
                let angle = -2.0 * PI * (k1 * n2) as f64 / 25.0;
                tw25_re[k1][n2] = angle.cos();
                tw25_im[k1][n2] = angle.sin();
            }
        }

        let mut tw16_re = [0.0f64; 8];
        let mut tw16_im = [0.0f64; 8];
        for k in 0..8 {
            let angle = -2.0 * PI * k as f64 / 16.0;
            tw16_re[k] = angle.cos();
            tw16_im[k] = angle.sin();
        }

        MelTables { hann, filterbank, twiddle_re, twiddle_im, dft5_re, dft5_im, tw25_re, tw25_im, tw16_re, tw16_im }
    })
}

/// Computes the padded/trimmed 30-second `[128, 3000]` Whisper log10-mel spectrogram.
pub fn log_mel_spectrogram(samples: &[f32], sample_rate: usize) -> Result<WhisperMel> {
    if sample_rate != SAMPLE_RATE {
        return Err(UrduError::InvalidInput(format!(
            "Whisper features require {SAMPLE_RATE} Hz audio, got {sample_rate} Hz"
        )));
    }
    let mut padded = vec![0.0f32; ENCODER_WINDOW_SAMPLES];
    let copy_len = samples.len().min(ENCODER_WINDOW_SAMPLES);
    padded[..copy_len].copy_from_slice(&samples[..copy_len]);
    Ok(log_mel_features(&padded))
}

/// Computes unpadded `[128, samples.len() / 160]` log10-mel features for 16 kHz mono audio.
pub fn log_mel_features(samples: &[f32]) -> WhisperMel {
    let n_frames = samples.len() / HOP_LENGTH;
    if n_frames == 0 {
        return WhisperMel { data: Vec::new(), n_mels: N_MELS, n_frames: 0 };
    }
    let tbl = tables();
    let pad = N_FFT / 2;
    let centered = reflect_pad(samples, pad);

    // Compute per-frame log10 mel values `[n_frames, N_MELS]` in parallel, then transpose to `[N_MELS, n_frames]`.
    let frame_mels: Vec<[f32; N_MELS]> = crate::whisper::whisper_pool().install(|| {
        (0..n_frames)
            .into_par_iter()
            .map(|frame| {
                let start = frame * HOP_LENGTH;
                let mut windowed = [0.0f64; N_FFT];
                for i in 0..N_FFT {
                    windowed[i] = (centered[start + i] * tbl.hann[i]) as f64;
                }
                let power = rfft_400_power(&windowed, tbl);
                let mut mels = [0.0f32; N_MELS];
                for (m, slot) in mels.iter_mut().enumerate() {
                    let bank = &tbl.filterbank[m * N_FFT_BINS..(m + 1) * N_FFT_BINS];
                    let mut acc = 0.0f32;
                    for k in 0..N_FFT_BINS {
                        acc += bank[k] * power[k];
                    }
                    *slot = acc.max(MEL_POWER_FLOOR).log10();
                }
                mels
            })
            .collect()
    });

    let mut max_val = f32::NEG_INFINITY;
    for row in &frame_mels {
        for &v in row {
            if v > max_val {
                max_val = v;
            }
        }
    }
    let floor_val = max_val - LOG_DYNAMIC_RANGE;
    let inv_shift = 1.0 / LOG_SHIFT;

    let mut data = vec![0.0f32; N_MELS * n_frames];
    for (frame, row) in frame_mels.iter().enumerate() {
        for (m, &v) in row.iter().enumerate() {
            data[m * n_frames + frame] = (v.max(floor_val) + LOG_SHIFT) * inv_shift;
        }
    }
    WhisperMel { data, n_mels: N_MELS, n_frames }
}

/// Builds the Slaney-normalized triangular mel filterbank `[n_mels, n_fft / 2 + 1]`.
pub fn slaney_mel_filterbank(sample_rate: usize, n_fft: usize, n_mels: usize) -> Vec<f32> {
    let n_bins = n_fft / 2 + 1;
    let nyquist = sample_rate as f64 / 2.0;
    let max_mel = hertz_to_mel(nyquist);
    let band_edges: Vec<f64> = (0..n_mels + 2)
        .map(|i| {
            let mel = max_mel * (i as f64) / ((n_mels + 1) as f64);
            mel_to_hertz(mel)
        })
        .collect();

    let mut fb = vec![0.0f32; n_mels * n_bins];
    for m in 0..n_mels {
        let f_left = band_edges[m];
        let f_center = band_edges[m + 1];
        let f_right = band_edges[m + 2];
        let left_width = f_center - f_left;
        let right_width = f_right - f_center;
        let equal_energy = 2.0 / (f_right - f_left);
        for k in 0..n_bins {
            let freq = (k as f64) * (sample_rate as f64) / (n_fft as f64);
            let rising = (freq - f_left) / left_width;
            let falling = (f_right - freq) / right_width;
            let tri = rising.min(falling).max(0.0);
            fb[m * n_bins + k] = (tri * equal_energy) as f32;
        }
    }
    fb
}

fn hertz_to_mel(hz: f64) -> f64 {
    if hz < MEL_LOG_START_HZ {
        hz / MEL_LINEAR_STEP_HZ
    } else {
        let log_step = 6.4f64.ln() / 27.0;
        let log_start = MEL_LOG_START_HZ / MEL_LINEAR_STEP_HZ;
        log_start + (hz / MEL_LOG_START_HZ).ln() / log_step
    }
}

fn mel_to_hertz(mel: f64) -> f64 {
    let log_start = MEL_LOG_START_HZ / MEL_LINEAR_STEP_HZ;
    if mel < log_start {
        mel * MEL_LINEAR_STEP_HZ
    } else {
        let log_step = 6.4f64.ln() / 27.0;
        MEL_LOG_START_HZ * (log_step * (mel - log_start)).exp()
    }
}

fn reflect_pad(samples: &[f32], pad: usize) -> Vec<f32> {
    let n = samples.len();
    let mut out = Vec::with_capacity(n + 2 * pad);
    if n == 0 {
        out.resize(2 * pad, 0.0);
        return out;
    }
    for i in (1..=pad).rev() {
        out.push(samples[reflect_index(-(i as isize), n)]);
    }
    out.extend_from_slice(samples);
    for i in 0..pad {
        out.push(samples[reflect_index((n + i) as isize, n)]);
    }
    out
}

#[inline]
fn reflect_index(idx: isize, len: usize) -> usize {
    if len <= 1 {
        return 0;
    }
    let period = 2 * (len as isize - 1);
    let mut m = idx.rem_euclid(period);
    if m >= len as isize {
        m = period - m;
    }
    m as usize
}

/// Exact 400-point real-to-power-spectrum via Cooley-Tukey `400 = 16 * 25` (`25 = 5 * 5`).
fn rfft_400_power(x: &[f64; N_FFT], tbl: &MelTables) -> [f32; N_FFT_BINS] {
    let mut stage_re = [[0.0f64; 25]; 16];
    let mut stage_im = [[0.0f64; 25]; 16];

    // Stage 1: 25 independent 16-point radix-2 FFTs along stride 25, then apply W_400^{k1 * n2}.
    let mut r16 = [0.0f64; 16];
    let mut i16 = [0.0f64; 16];
    for n2 in 0..25 {
        for n1 in 0..16 {
            r16[n1] = x[25 * n1 + n2];
            i16[n1] = 0.0;
        }
        fft16(&mut r16, &mut i16, tbl);
        for k1 in 0..16 {
            let wr = tbl.twiddle_re[k1][n2];
            let wi = tbl.twiddle_im[k1][n2];
            stage_re[k1][n2] = r16[k1] * wr - i16[k1] * wi;
            stage_im[k1][n2] = r16[k1] * wi + i16[k1] * wr;
        }
    }

    // Stage 2: 16 independent 25-point FFTs (5 x 5), writing bins k = 16 * k2 + k1 <= 200.
    let mut power = [0.0f32; N_FFT_BINS];
    let mut out_re = [0.0f64; 25];
    let mut out_im = [0.0f64; 25];
    for k1 in 0..16 {
        fft25(&stage_re[k1], &stage_im[k1], &mut out_re, &mut out_im, tbl);
        for k2 in 0..25 {
            let k = 16 * k2 + k1;
            if k < N_FFT_BINS {
                let re = out_re[k2];
                let im = out_im[k2];
                power[k] = (re * re + im * im) as f32;
            }
        }
    }
    power
}

#[inline]
fn fft16(re: &mut [f64; 16], im: &mut [f64; 16], tbl: &MelTables) {
    const BITREV: [usize; 16] = [0, 8, 4, 12, 2, 10, 6, 14, 1, 9, 5, 13, 3, 11, 7, 15];
    let src_re = *re;
    let src_im = *im;
    for i in 0..16 {
        re[i] = src_re[BITREV[i]];
        im[i] = src_im[BITREV[i]];
    }
    let mut len = 2;
    while len <= 16 {
        let half = len / 2;
        let step = 16 / len;
        for start in (0..16).step_by(len) {
            for j in 0..half {
                let tw = j * step;
                let wr = tbl.tw16_re[tw];
                let wi = tbl.tw16_im[tw];
                let u_re = re[start + j];
                let u_im = im[start + j];
                let v_re = re[start + j + half] * wr - im[start + j + half] * wi;
                let v_im = re[start + j + half] * wi + im[start + j + half] * wr;
                re[start + j] = u_re + v_re;
                im[start + j] = u_im + v_im;
                re[start + j + half] = u_re - v_re;
                im[start + j + half] = u_im - v_im;
            }
        }
        len <<= 1;
    }
}

#[inline]
fn fft25(in_re: &[f64; 25], in_im: &[f64; 25], out_re: &mut [f64; 25], out_im: &mut [f64; 25], tbl: &MelTables) {
    let mut t_re = [[0.0f64; 5]; 5];
    let mut t_im = [[0.0f64; 5]; 5];

    for n2 in 0..5 {
        for k1 in 0..5 {
            let mut sr = 0.0;
            let mut si = 0.0;
            for n1 in 0..5 {
                let xr = in_re[5 * n1 + n2];
                let xi = in_im[5 * n1 + n2];
                let wr = tbl.dft5_re[k1][n1];
                let wi = tbl.dft5_im[k1][n1];
                sr += xr * wr - xi * wi;
                si += xr * wi + xi * wr;
            }
            let twr = tbl.tw25_re[k1][n2];
            let twi = tbl.tw25_im[k1][n2];
            t_re[k1][n2] = sr * twr - si * twi;
            t_im[k1][n2] = sr * twi + si * twr;
        }
    }

    for k1 in 0..5 {
        for k2 in 0..5 {
            let mut sr = 0.0;
            let mut si = 0.0;
            for n2 in 0..5 {
                let xr = t_re[k1][n2];
                let xi = t_im[k1][n2];
                let wr = tbl.dft5_re[k2][n2];
                let wi = tbl.dft5_im[k2][n2];
                sr += xr * wr - xi * wi;
                si += xr * wi + xi * wr;
            }
            out_re[5 * k2 + k1] = sr;
            out_im[5 * k2 + k1] = si;
        }
    }
}

/// Splits long 16 kHz audio into overlapping <=30 s slices split at quiet frame boundaries.
pub fn split_into_encoder_windows(samples: &[f32]) -> Vec<&[f32]> {
    if samples.is_empty() {
        return Vec::new();
    }
    let mut windows = Vec::new();
    let mut start = 0usize;
    while start < samples.len() {
        let limit = start + ENCODER_WINDOW_SAMPLES;
        let end = if limit >= samples.len() { samples.len() } else { quietest_split_point(samples, start, limit) };
        windows.push(&samples[start..end]);
        if end == samples.len() {
            break;
        }
        start = end.saturating_sub(WINDOW_OVERLAP_SAMPLES);
    }
    windows
}

fn quietest_split_point(samples: &[f32], start: usize, limit: usize) -> usize {
    let frame = BOUNDARY_FRAME_SAMPLES;
    let search_samples = BOUNDARY_SEARCH_SECONDS * SAMPLE_RATE;
    let search_start = (start + frame).max(limit.saturating_sub(search_samples));
    let frame_count = (limit.saturating_sub(search_start)) / frame;
    if frame_count < 2 {
        return limit;
    }
    let mut min_energy = f32::INFINITY;
    let mut quietest = frame_count - 1;
    for f in 0..frame_count {
        let slice = &samples[search_start + f * frame..search_start + (f + 1) * frame];
        let energy = slice.iter().map(|v| v.abs()).sum::<f32>() / frame as f32;
        if energy <= min_energy {
            min_energy = energy;
            quietest = f;
        }
    }
    search_start + (quietest + 1) * frame
}

/// Truncates a decoded word list after the first copy of a stuck phrase repetition loop.
pub fn remove_word_loop(words: &[String]) -> Vec<String> {
    const THRESHOLDS: [(usize, usize); 5] = [(1, 8), (2, 8), (3, 4), (4, 3), (5, 3)];
    for start in 0..words.len() {
        for (size, copies) in THRESHOLDS {
            let total = size * copies;
            if start + total > words.len() {
                continue;
            }
            let phrase = &words[start..start + size];
            let repeated = (1..copies).all(|c| &words[start + c * size..start + (c + 1) * size] == phrase);
            if repeated {
                return words[..start + size].to_vec();
            }
        }
    }
    words.to_vec()
}

/// Transcribes arbitrarily long 16 kHz audio by stitching overlapping 30-second encoder windows.
pub fn transcribe_in_windows<F>(samples: &[f32], mut transcribe_window: F) -> Result<String>
where
    F: FnMut(&[f32], &str) -> Result<String>,
{
    let windows = split_into_encoder_windows(samples);
    let mut confirmed: Vec<String> = Vec::new();
    let mut seam: Vec<String> = Vec::new();

    for (index, window) in windows.iter().enumerate() {
        let ctx_start = confirmed.len().saturating_sub(CONTEXT_WORDS);
        let context = confirmed[ctx_start..].join(" ");
        let raw_words: Vec<String> =
            transcribe_window(window, &context)?.split_whitespace().map(str::to_owned).collect();
        let mut heard = remove_word_loop(&raw_words);
        if !context.is_empty() && heard.len() < raw_words.len() && transcribe_window(window, "")?.trim().is_empty() {
            heard.clear();
        }
        if heard.is_empty() {
            confirmed.append(&mut seam);
        } else {
            seam.clear();
        }
        if index + 1 < windows.len() && heard.len() > SEAM_WORDS && speech_in_tail(window) {
            let split_at = heard.len() - SEAM_WORDS;
            seam = heard.split_off(split_at);
        }
        confirmed.extend(heard);
    }
    Ok(confirmed.join(" "))
}

fn speech_in_tail(window: &[f32]) -> bool {
    let frame = BOUNDARY_FRAME_SAMPLES;
    let frame_count = window.len() / frame;
    if frame_count == 0 {
        return false;
    }
    let tail_frames = (SEAM_SPEECH_SAMPLES / frame).min(frame_count);
    let mut overall_max = 0.0f32;
    let mut tail_max = 0.0f32;
    for f in 0..frame_count {
        let slice = &window[f * frame..(f + 1) * frame];
        let energy = slice.iter().map(|v| v.abs()).sum::<f32>() / frame as f32;
        if energy > overall_max {
            overall_max = energy;
        }
        if f >= frame_count - tail_frames && energy > tail_max {
            tail_max = energy;
        }
    }
    tail_max > SPEECH_LEVEL_RATIO * overall_max
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mixed_radix_fft_400_matches_direct_dft() {
        let mut signal = [0.0f64; N_FFT];
        for (n, slot) in signal.iter_mut().enumerate() {
            let t = n as f64 / SAMPLE_RATE as f64;
            *slot = (2.0 * PI * 440.0 * t).sin() + 0.5 * (2.0 * PI * 1730.0 * t).cos() + 0.1 * ((n * 17 % 13) as f64);
        }
        let fast = rfft_400_power(&signal, tables());

        let mut max_err = 0.0f64;
        for (k, &actual) in fast.iter().enumerate() {
            let mut re = 0.0f64;
            let mut im = 0.0f64;
            for (n, &x) in signal.iter().enumerate() {
                let angle = -2.0 * PI * (k * n) as f64 / N_FFT as f64;
                re += x * angle.cos();
                im += x * angle.sin();
            }
            let expected = re * re + im * im;
            let rel_err = (actual as f64 - expected).abs() / expected.max(1.0);
            if rel_err > max_err {
                max_err = rel_err;
            }
        }
        assert!(max_err < 1e-5, "FFT max relative error was {max_err}");
    }

    #[test]
    fn log_mel_spectrogram_has_whisper_shape_and_range() {
        let samples: Vec<f32> =
            (0..SAMPLE_RATE).map(|i| 0.3 * (2.0 * PI * 1000.0 * i as f64 / SAMPLE_RATE as f64).sin() as f32).collect();
        let mel = log_mel_spectrogram(&samples, SAMPLE_RATE).unwrap();
        assert_eq!(mel.n_mels, N_MELS);
        assert_eq!(mel.n_frames, ENCODER_WINDOW_FRAMES);
        assert_eq!(mel.data.len(), N_MELS * ENCODER_WINDOW_FRAMES);
        assert!(mel.data.iter().all(|v| v.is_finite()));

        let max_v = mel.data.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let min_v = mel.data.iter().copied().fold(f32::INFINITY, f32::min);
        let mean_v = (mel.data.iter().map(|&v| v as f64).sum::<f64>() / mel.data.len() as f64) as f32;
        assert!((max_v - min_v - 2.0).abs() < 1e-4, "expected 8 dB / 4 = 2.0 range, got {min_v}..{max_v}");
        assert!((min_v - (-0.636_478)).abs() < 1e-4, "min mismatch: {min_v}");
        assert!((max_v - 1.363_522).abs() < 1e-4, "max mismatch: {max_v}");
        assert!((mean_v - (-0.632_862)).abs() < 1e-4, "mean mismatch: {mean_v}");
        assert!((mel.get(0, 0) - 0.613_064).abs() < 1e-4, "mel[0,0]={}", mel.get(0, 0));
        assert!((mel.get(31, 0) - 0.865_385).abs() < 1e-4, "mel[31,0]={}", mel.get(31, 0));
        assert!((mel.get(31, 1) - 0.339_022).abs() < 1e-4, "mel[31,1]={}", mel.get(31, 1));

        assert!(log_mel_spectrogram(&samples, 44_100).is_err());
    }

    #[test]
    fn removes_stuck_word_loops() {
        let words: Vec<String> = ["hello", "world", "ok", "ok", "ok", "ok", "ok", "ok", "ok", "ok", "ok"]
            .iter()
            .map(|s| (*s).to_owned())
            .collect();
        assert_eq!(remove_word_loop(&words), vec!["hello", "world", "ok"]);
    }

    #[test]
    fn splits_long_audio_at_quiet_boundary() {
        let mut audio = vec![0.5f32; ENCODER_WINDOW_SAMPLES + 80_000];
        // Carve a silent pause 1 second before the 30 s limit.
        let pause_start = ENCODER_WINDOW_SAMPLES - SAMPLE_RATE;
        for s in &mut audio[pause_start..pause_start + 1600] {
            *s = 0.0;
        }
        let windows = split_into_encoder_windows(&audio);
        assert_eq!(windows.len(), 2);
        assert!(windows[0].len() <= ENCODER_WINDOW_SAMPLES);
        assert!(windows[0].len() >= pause_start && windows[0].len() <= pause_start + 1600);
    }
}
