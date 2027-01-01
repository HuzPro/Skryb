//! Parakeet and Cohere front-end tables (512-point Hann window, 128-band Slaney mel filterbank) and log-mel features.

use std::f64::consts::PI;
use std::sync::OnceLock;

use crate::SAMPLE_RATE;

pub const N_FFT: usize = 512;
pub const HOP: usize = 160;
pub const WIN: usize = 400;
pub const N_MELS: usize = 128;
pub const BINS: usize = N_FFT / 2 + 1;
const PREEMPHASIS: f32 = 0.97;
const LOG_GUARD: f32 = 5.960_464_5e-8; // 2^-24

const SLANEY_LINEAR_HZ: f64 = 200.0 / 3.0;
const SLANEY_LOG_HZ: f64 = 1000.0;

fn slaney_log_step() -> f64 {
    6.4_f64.ln() / 27.0
}

fn hz_to_mel(hz: f64) -> f64 {
    if hz < SLANEY_LOG_HZ {
        hz / SLANEY_LINEAR_HZ
    } else {
        SLANEY_LOG_HZ / SLANEY_LINEAR_HZ + (hz / SLANEY_LOG_HZ).ln() / slaney_log_step()
    }
}

fn mel_to_hz(mel: f64) -> f64 {
    let linear_top = SLANEY_LOG_HZ / SLANEY_LINEAR_HZ;
    if mel < linear_top {
        mel * SLANEY_LINEAR_HZ
    } else {
        SLANEY_LOG_HZ * (slaney_log_step() * (mel - linear_top)).exp()
    }
}

/// Symmetric 400-sample Hann window centred in 512 samples, matching `torch.stft` and `parakeet_numpy._window`.
pub fn hann_window_512() -> &'static [f32; N_FFT] {
    static WINDOW: OnceLock<[f32; N_FFT]> = OnceLock::new();
    WINDOW.get_or_init(|| {
        let mut w = [0.0_f32; N_FFT];
        let start = (N_FFT - WIN) / 2;
        for i in 0..WIN {
            w[start + i] = (0.5 - 0.5 * (2.0 * PI * i as f64 / (WIN - 1) as f64).cos()) as f32;
        }
        w
    })
}

/// `[128, 257]` row-major Slaney-scale, Slaney-normalised mel filterbank matching librosa and NeMo.
pub fn slaney_filterbank() -> &'static [f32] {
    static FB: OnceLock<Vec<f32>> = OnceLock::new();
    FB.get_or_init(|| {
        let nyquist = SAMPLE_RATE as f64 / 2.0;
        let freqs: Vec<f64> = (0..BINS).map(|k| k as f64 * nyquist / (BINS - 1) as f64).collect();
        let mel_min = hz_to_mel(0.0);
        let mel_max = hz_to_mel(nyquist);
        let hz_points: Vec<f64> = (0..N_MELS + 2)
            .map(|m| {
                let mel = mel_min + (mel_max - mel_min) * m as f64 / (N_MELS + 1) as f64;
                mel_to_hz(mel)
            })
            .collect();

        let mut filters = vec![0.0_f32; N_MELS * BINS];
        for b in 0..N_MELS {
            let left = hz_points[b];
            let mid = hz_points[b + 1];
            let right = hz_points[b + 2];
            let enorm = 2.0 / (right - left);
            for (k, &f) in freqs.iter().enumerate() {
                let down = (f - left) / (mid - left);
                let up = (right - f) / (right - mid);
                let tri = down.min(up).max(0.0);
                filters[b * BINS + k] = (tri * enorm) as f32;
            }
        }
        filters
    })
}

struct Fft512Tables {
    bit_rev: [usize; N_FFT],
    twiddles: Vec<(f64, f64)>,
    filter_spans: [(usize, usize); N_MELS],
}

fn fft_512_tables() -> &'static Fft512Tables {
    static TABLES: OnceLock<Fft512Tables> = OnceLock::new();
    TABLES.get_or_init(|| {
        let mut bit_rev = [0usize; N_FFT];
        let mut j = 0usize;
        for slot in &mut bit_rev[1..] {
            let mut bit = N_FFT >> 1;
            while j & bit != 0 {
                j ^= bit;
                bit >>= 1;
            }
            j ^= bit;
            *slot = j;
        }
        let mut twiddles = Vec::with_capacity(N_FFT - 1);
        let mut len = 2;
        while len <= N_FFT {
            let half = len / 2;
            let step = -2.0 * PI / len as f64;
            for k in 0..half {
                let angle = step * k as f64;
                twiddles.push((angle.cos(), angle.sin()));
            }
            len <<= 1;
        }
        let fb = slaney_filterbank();
        let mut filter_spans = [(0usize, 0usize); N_MELS];
        for m in 0..N_MELS {
            let row = &fb[m * BINS..(m + 1) * BINS];
            let lo = row.iter().position(|&v| v != 0.0).unwrap_or(0);
            let hi = row.iter().rposition(|&v| v != 0.0).map_or(lo, |p| p + 1);
            filter_spans[m] = (lo, hi);
        }
        Fft512Tables { bit_rev, twiddles, filter_spans }
    })
}

fn extract_mel_chunk(
    padded: &[f32],
    window: &[f32; N_FFT],
    fb: &[f32],
    tbl: &Fft512Tables,
    start_frame: usize,
    out: &mut [f32],
) {
    let count = out.len() / N_MELS;
    let half_n = N_FFT / 2;
    let mut re = [0.0_f64; N_FFT];
    let mut im = [0.0_f64; N_FFT];
    let mut power0 = [0.0_f32; BINS];
    let mut power1 = [0.0_f32; BINS];

    let apply_mel = |power: &[f32; BINS], row: &mut [f32]| {
        for (m, out_val) in row.iter_mut().enumerate() {
            let (lo, hi) = tbl.filter_spans[m];
            let f_row = &fb[m * BINS + lo..m * BINS + hi];
            let mut sum = 0.0_f32;
            for (&pv, &fv) in power[lo..hi].iter().zip(f_row) {
                sum += pv * fv;
            }
            *out_val = (sum + LOG_GUARD).ln();
        }
    };

    let mut local = 0usize;
    while local + 2 <= count {
        let s0 = (start_frame + local) * HOP;
        let s1 = (start_frame + local + 1) * HOP;
        let x0 = &padded[s0..s0 + N_FFT];
        let x1 = &padded[s1..s1 + N_FFT];
        for i in 0..N_FFT {
            let dst = tbl.bit_rev[i];
            let w = window[i];
            re[dst] = f64::from(x0[i] * w);
            im[dst] = f64::from(x1[i] * w);
        }
        fft_512_precomputed(&mut re, &mut im, &tbl.twiddles);
        power0[0] = (re[0] * re[0]) as f32;
        power1[0] = (im[0] * im[0]) as f32;
        power0[half_n] = (re[half_n] * re[half_n]) as f32;
        power1[half_n] = (im[half_n] * im[half_n]) as f32;
        for k in 1..half_n {
            let zr = re[k];
            let zi = im[k];
            let mr = re[N_FFT - k];
            let mi = im[N_FFT - k];
            let ar = 0.5 * (zr + mr);
            let ai = 0.5 * (zi - mi);
            let br = 0.5 * (zi + mi);
            let bi = 0.5 * (mr - zr);
            power0[k] = (ar * ar + ai * ai) as f32;
            power1[k] = (br * br + bi * bi) as f32;
        }
        apply_mel(&power0, &mut out[local * N_MELS..(local + 1) * N_MELS]);
        apply_mel(&power1, &mut out[(local + 1) * N_MELS..(local + 2) * N_MELS]);
        local += 2;
    }
    if local < count {
        let s0 = (start_frame + local) * HOP;
        let x0 = &padded[s0..s0 + N_FFT];
        for i in 0..N_FFT {
            let dst = tbl.bit_rev[i];
            re[dst] = f64::from(x0[i] * window[i]);
            im[dst] = 0.0;
        }
        fft_512_precomputed(&mut re, &mut im, &tbl.twiddles);
        for k in 0..BINS {
            power0[k] = (re[k] * re[k] + im[k] * im[k]) as f32;
        }
        apply_mel(&power0, &mut out[local * N_MELS..(local + 1) * N_MELS]);
    }
}

/// Normalised `[128, frames]` row-major log-mel features matching `parakeet_numpy.log_mel_features`.
pub fn log_mel_features(samples: &[f32]) -> (Vec<f32>, usize) {
    if samples.is_empty() {
        return (Vec::new(), 0);
    }
    let mut pre = Vec::with_capacity(samples.len());
    pre.push(samples[0]);
    for i in 1..samples.len() {
        pre.push(samples[i] - PREEMPHASIS * samples[i - 1]);
    }
    let pad = N_FFT / 2;
    let padded = reflect_pad(&pre, pad);
    let frames = 1 + (padded.len() - N_FFT) / HOP;
    let window = hann_window_512();
    let fb = slaney_filterbank();
    let tbl = fft_512_tables();

    // `[frames][N_MELS]`
    let mut log_mel = vec![0.0_f32; frames * N_MELS];
    let threads = if frames >= 512 {
        let cores = std::thread::available_parallelism().map_or(1, usize::from);
        (frames / 256).clamp(1, cores.min(6))
    } else {
        1
    };
    if threads <= 1 {
        extract_mel_chunk(&padded, window, fb, tbl, 0, &mut log_mel);
    } else {
        let frames_per_chunk = frames.div_ceil(threads);
        let padded_ref = &padded;
        std::thread::scope(|scope| {
            for (chunk_idx, out_chunk) in log_mel.chunks_mut(frames_per_chunk * N_MELS).enumerate() {
                let start_frame = chunk_idx * frames_per_chunk;
                scope.spawn(move || extract_mel_chunk(padded_ref, window, fb, tbl, start_frame, out_chunk));
            }
        });
    }

    // Per-mel-band normalisation across frames (`ddof = 1` as in `parakeet_numpy`).
    let mut out = vec![0.0_f32; N_MELS * frames];
    let denom_std = if frames > 1 { (frames - 1) as f64 } else { 1.0 };
    for m in 0..N_MELS {
        let mut sum = 0.0_f64;
        for f in 0..frames {
            sum += f64::from(log_mel[f * N_MELS + m]);
        }
        let mean = sum / frames as f64;
        let mut var = 0.0_f64;
        for f in 0..frames {
            let diff = f64::from(log_mel[f * N_MELS + m]) - mean;
            var += diff * diff;
        }
        let std = (var / denom_std).sqrt() as f32;
        let inv = 1.0 / (std + 1e-5);
        for f in 0..frames {
            out[m * frames + f] = (log_mel[f * N_MELS + m] - mean as f32) * inv;
        }
    }
    (out, frames)
}

pub(crate) fn reflect_pad(src: &[f32], pad: usize) -> Vec<f32> {
    let n = src.len();
    let mut out = Vec::with_capacity(n + 2 * pad);
    if n == 1 {
        out.resize(1 + 2 * pad, src[0]);
        return out;
    }
    let period = 2 * (n - 1);
    let reflect_idx = |mut idx: isize| -> usize {
        idx = idx.rem_euclid(period as isize);
        if idx >= n as isize { period - idx as usize } else { idx as usize }
    };
    for i in 0..pad {
        let pos = i as isize - pad as isize;
        out.push(src[reflect_idx(pos)]);
    }
    out.extend_from_slice(src);
    for i in 0..pad {
        let pos = (n + i) as isize;
        out.push(src[reflect_idx(pos)]);
    }
    out
}

/// In-place radix-2 Cooley-Tukey FFT of length 512 using precomputed twiddles (input already bit-reversed).
#[inline]
fn fft_512_precomputed(re: &mut [f64; N_FFT], im: &mut [f64; N_FFT], twiddles: &[(f64, f64)]) {
    let mut tw_base = 0usize;
    let mut len = 2;
    while len <= N_FFT {
        let half = len / 2;
        let tw = &twiddles[tw_base..tw_base + half];
        for start in (0..N_FFT).step_by(len) {
            for (k, &(w_re, w_im)) in tw.iter().enumerate() {
                let i0 = start + k;
                let i1 = i0 + half;
                let u_re = re[i0];
                let u_im = im[i0];
                let v_re = re[i1] * w_re - im[i1] * w_im;
                let v_im = re[i1] * w_im + im[i1] * w_re;
                re[i0] = u_re + v_re;
                im[i0] = u_im + v_im;
                re[i1] = u_re - v_re;
                im[i1] = u_im - v_im;
            }
        }
        tw_base += half;
        len <<= 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hann_window_and_slaney_filterbank_have_expected_shapes_and_properties() {
        let w = hann_window_512();
        assert_eq!(w[0], 0.0);
        assert_eq!(w[55], 0.0);
        assert!((w[256] - 1.0).abs() < 1e-4);
        assert_eq!(w[511], 0.0);

        let fb = slaney_filterbank();
        assert_eq!(fb.len(), N_MELS * BINS);
        assert!(fb.iter().all(|v| v.is_finite() && *v >= 0.0));
        // Nyquist bin (256) is outside the last triangle's strict interior.
        assert_eq!(fb[(N_MELS - 1) * BINS + 256], 0.0);
    }

    #[test]
    fn log_mel_features_returns_finite_normalized_frames_for_short_and_long_audio() {
        let samples: Vec<f32> = (0..SAMPLE_RATE).map(|i| 0.1 * (i as f32 * 0.05).sin()).collect();
        let (feats, frames) = log_mel_features(&samples);
        assert_eq!(frames, 101);
        assert_eq!(feats.len(), N_MELS * frames);
        assert!(feats.iter().all(|v| v.is_finite()));

        // Short audio (<= 256 samples) still works via reflection padding.
        let (short, sframes) = log_mel_features(&samples[..200]);
        assert_eq!(sframes, 2);
        assert_eq!(short.len(), N_MELS * sframes);
        assert!(short.iter().all(|v| v.is_finite()));
    }
}
