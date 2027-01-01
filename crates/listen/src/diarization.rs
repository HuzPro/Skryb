//! Streaming Nemotron-3 Diarization: Slaney log-mel features, Arrival-Order Speaker Cache,
//! chunk scheduler, GPU `nd.dll`/`nd_cuda.dll` FFI, and mid-meeting GPU-to-CPU fallback.

use std::collections::HashMap;
use std::f64::consts::PI;
use std::ffi::{CStr, CString, c_char, c_float, c_int, c_void};
use std::fs::{self, File};
use std::io::Read;
use std::os::windows::fs::FileExt;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use log::{info, warn};
use serde::Deserialize;
use windows::Win32::Foundation::HMODULE;
use windows::Win32::System::LibraryLoader::{
    GetProcAddress, LOAD_LIBRARY_SEARCH_DEFAULT_DIRS, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR, LoadLibraryExW,
};
use windows::core::{HSTRING, PCSTR};

use crate::error::{ListenError, Result};
use crate::silero::{Labeller, SILENCE};

pub const HIDDEN: usize = 512;
pub const SPEAKERS: usize = 8;
pub const FRAME_SECONDS: f64 = 0.01;
/// Maximum step rows for the fixed NPU / CPU offline graph (264 cache + 265 chunk/lookahead <= 544).
pub const STEP_ROWS: usize = 544;

const SPEECH_THRESHOLD: f32 = 0.5;
const ERROR_BUFFER_BYTES: usize = 1024;
const LOG_ZERO_GUARD: f32 = 1.0 / 16_777_216.0; // 2^-24

/// Offline chunk and cache sizes matching NVIDIA's NeMo-Speech.cpp ("v3-offline") used by CPU & NPU.
pub const OFFLINE_SIZES: ChunkSizes =
    ChunkSizes { chunk_length: 264, chunk_right_context: 1, fifo_length: 0, speaker_cache_update_period: 188 };

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChunkSizes {
    pub chunk_length: usize,
    pub chunk_right_context: usize,
    pub fifo_length: usize,
    pub speaker_cache_update_period: usize,
}

#[derive(Clone, Debug, Deserialize)]
pub struct FeatureConfig {
    pub feature_size: usize,
    pub hop_length: usize,
    pub n_fft: usize,
    #[serde(default)]
    pub preemphasis: Option<f32>,
    pub sampling_rate: u32,
    pub win_length: usize,
}

#[derive(Clone, Debug, Deserialize)]
pub struct StreamingConfig {
    pub fifo_length: usize,
    pub speaker_cache_length: usize,
    pub speaker_cache_update_period: usize,
    pub speaker_cache_silence_frames_per_speaker: usize,
    pub prediction_score_threshold: f32,
    pub latest_frames_score_boost: f32,
    pub min_positive_scores_rate: f64,
    pub strong_boost_rate: f64,
    pub weak_boost_rate: f64,
    pub num_speakers: usize,
    pub subsampling_factor: usize,
}

#[derive(Clone, Debug, Deserialize)]
pub struct AudioConfig {
    pub subsampling_factor: usize,
    pub num_hidden_layers: usize,
    #[serde(default = "default_heads")]
    pub num_attention_heads: usize,
}

fn default_heads() -> usize {
    8
}

#[derive(Clone, Debug, Deserialize)]
pub struct DiarizerConfig {
    pub audio_config: AudioConfig,
    pub streaming_config: StreamingConfig,
    #[serde(default = "default_offline_chunk")]
    pub chunk_length: usize,
    #[serde(default = "default_offline_lookahead")]
    pub chunk_right_context: usize,
    #[serde(default = "default_offline_fifo")]
    pub fifo_length: usize,
    #[serde(default = "default_offline_period")]
    pub speaker_cache_update_period: usize,
}

fn default_offline_chunk() -> usize {
    340
}
fn default_offline_lookahead() -> usize {
    40
}
fn default_offline_fifo() -> usize {
    40
}
fn default_offline_period() -> usize {
    300
}

#[derive(Clone, Debug, Deserialize)]
pub struct ProcessorConfig {
    pub feature_extractor: FeatureConfig,
    pub streaming_mode: String,
    pub streaming_modes: HashMap<String, [usize; 2]>,
}

pub fn load_configs(snapshot: &Path) -> Result<(DiarizerConfig, ProcessorConfig)> {
    let config_raw = fs::read_to_string(snapshot.join("config.json"))?;
    let proc_raw = fs::read_to_string(snapshot.join("processor_config.json"))?;
    let config: DiarizerConfig =
        serde_json::from_str(&config_raw).map_err(|e| ListenError::InvalidData(format!("config.json: {e}")))?;
    let processor: ProcessorConfig =
        serde_json::from_str(&proc_raw).map_err(|e| ListenError::InvalidData(format!("processor_config.json: {e}")))?;
    Ok((config, processor))
}

/// Speaker cache settings for a live meeting or a finished recording.
pub fn speaker_cache_settings(
    config: &DiarizerConfig,
    finished: bool,
    override_sizes: Option<ChunkSizes>,
) -> StreamingConfig {
    let mut settings = config.streaming_config.clone();
    if finished {
        if let Some(sizes) = override_sizes {
            settings.fifo_length = sizes.fifo_length;
            settings.speaker_cache_update_period = sizes.speaker_cache_update_period;
        } else {
            settings.fifo_length = config.fifo_length;
            settings.speaker_cache_update_period = config.speaker_cache_update_period;
        }
    }
    settings
}

/// `librosa.filters.mel(sr, n_fft, n_mels, fmin=0, fmax=sr/2, norm="slaney")`: `[n_mels][n_fft / 2 + 1]`.
pub fn slaney_mel_filters(sample_rate: u32, n_fft: usize, n_mels: usize) -> Vec<f32> {
    let f_sp = 200.0 / 3.0;
    let min_log_hz = 1000.0;
    let min_log_mel = min_log_hz / f_sp;
    let logstep = 6.4f64.ln() / 27.0;

    let to_mel = |hz: f64| -> f64 {
        if hz >= min_log_hz { min_log_mel + (hz.max(1e-10) / min_log_hz).ln() / logstep } else { hz / f_sp }
    };
    let to_hz = |mel: f64| -> f64 {
        if mel >= min_log_mel { min_log_hz * (logstep * (mel - min_log_mel)).exp() } else { f_sp * mel }
    };

    let n_freqs = n_fft / 2 + 1;
    let fft_freqs: Vec<f64> = (0..n_freqs).map(|k| k as f64 * f64::from(sample_rate) / n_fft as f64).collect();
    let mel_lo = to_mel(0.0);
    let mel_hi = to_mel(f64::from(sample_rate) / 2.0);
    let mel_freqs: Vec<f64> =
        (0..n_mels + 2).map(|i| to_hz(mel_lo + (mel_hi - mel_lo) * i as f64 / (n_mels + 1) as f64)).collect();

    let mut weights = vec![0.0f32; n_mels * n_freqs];
    for i in 0..n_mels {
        let fdiff_lo = mel_freqs[i + 1] - mel_freqs[i];
        let fdiff_hi = mel_freqs[i + 2] - mel_freqs[i + 1];
        let enorm = 2.0 / (mel_freqs[i + 2] - mel_freqs[i]);
        let row = &mut weights[i * n_freqs..(i + 1) * n_freqs];
        for (k, &freq) in fft_freqs.iter().enumerate() {
            let lower = -(mel_freqs[i] - freq) / fdiff_lo;
            let upper = (mel_freqs[i + 2] - freq) / fdiff_hi;
            let tri = lower.min(upper).max(0.0) as f32;
            row[k] = (f64::from(tri) * enorm) as f32;
        }
    }
    weights
}

/// `NemotronAsrStreamingFeatureExtractor`: pre-emphasis, 512-point STFT of a 400-sample symmetric
/// Hann window, power spectrum, Slaney mel filterbank, and natural log without normalization.
pub struct StreamingFeatures {
    pub n_fft: usize,
    pub hop_length: usize,
    pub win_length: usize,
    pub feature_size: usize,
    pub preemphasis: f32,
    window: Vec<f32>,
    filters: Vec<f32>,
    filter_spans: Vec<(usize, usize)>,
    bit_rev: Vec<usize>,
    twiddles: Vec<(f64, f64)>,
    n_freqs: usize,
}

impl StreamingFeatures {
    pub fn new(config: &FeatureConfig) -> Self {
        let n_fft = config.n_fft;
        let win_length = config.win_length;
        let offset = (n_fft - win_length) / 2;
        let mut window = vec![0.0f32; n_fft];
        for n in 0..win_length {
            let hann = 0.5 - 0.5 * (2.0 * PI * n as f64 / (win_length - 1) as f64).cos();
            window[offset + n] = hann as f32;
        }
        let n_freqs = n_fft / 2 + 1;
        let filters = slaney_mel_filters(config.sampling_rate, n_fft, config.feature_size);
        let filter_spans = mel_nonzero_spans(&filters, config.feature_size, n_freqs);
        let (bit_rev, twiddles) = build_fft_tables(n_fft);
        Self {
            n_fft,
            hop_length: config.hop_length,
            win_length,
            feature_size: config.feature_size,
            preemphasis: config.preemphasis.unwrap_or(0.0),
            window,
            filters,
            filter_spans,
            bit_rev,
            twiddles,
            n_freqs,
        }
    }

    fn extract_range(&self, x: &[f32], start_frame: usize, out: &mut [f32]) {
        let count = out.len() / self.feature_size;
        let n = self.n_fft;
        let half_n = n / 2;
        let mut re = vec![0.0f64; n];
        let mut im = vec![0.0f64; n];
        let mut power0 = vec![0.0f32; self.n_freqs];
        let mut power1 = vec![0.0f32; self.n_freqs];

        let mut local = 0usize;
        while local + 2 <= count {
            let s0 = (start_frame + local) * self.hop_length;
            let s1 = (start_frame + local + 1) * self.hop_length;
            let x0 = &x[s0..s0 + n];
            let x1 = &x[s1..s1 + n];
            for k in 0..n {
                let dst = self.bit_rev[k];
                let w = self.window[k];
                re[dst] = f64::from(x0[k] * w);
                im[dst] = f64::from(x1[k] * w);
            }
            fft_precomputed(&mut re, &mut im, &self.twiddles);
            power0[0] = (re[0] * re[0]) as f32;
            power1[0] = (im[0] * im[0]) as f32;
            power0[half_n] = (re[half_n] * re[half_n]) as f32;
            power1[half_n] = (im[half_n] * im[half_n]) as f32;
            for k in 1..half_n {
                let zr = re[k];
                let zi = im[k];
                let mr = re[n - k];
                let mi = im[n - k];
                let ar = 0.5 * (zr + mr);
                let ai = 0.5 * (zi - mi);
                let br = 0.5 * (zi + mi);
                let bi = 0.5 * (mr - zr);
                power0[k] = (ar * ar + ai * ai) as f32;
                power1[k] = (br * br + bi * bi) as f32;
            }
            self.apply_mel(&power0, &mut out[local * self.feature_size..(local + 1) * self.feature_size]);
            self.apply_mel(&power1, &mut out[(local + 1) * self.feature_size..(local + 2) * self.feature_size]);
            local += 2;
        }
        if local < count {
            let s0 = (start_frame + local) * self.hop_length;
            let x0 = &x[s0..s0 + n];
            for (k, &x_val) in x0.iter().enumerate() {
                let dst = self.bit_rev[k];
                re[dst] = f64::from(x_val * self.window[k]);
                im[dst] = 0.0;
            }
            fft_precomputed(&mut re, &mut im, &self.twiddles);
            for k in 0..self.n_freqs {
                power0[k] = (re[k] * re[k] + im[k] * im[k]) as f32;
            }
            self.apply_mel(&power0, &mut out[local * self.feature_size..(local + 1) * self.feature_size]);
        }
    }

    #[inline]
    fn apply_mel(&self, power: &[f32], dst: &mut [f32]) {
        for (m, out_val) in dst.iter_mut().enumerate() {
            let (lo, hi) = self.filter_spans[m];
            let filt = &self.filters[m * self.n_freqs + lo..m * self.n_freqs + hi];
            let p = &power[lo..hi];
            let mut mel = 0.0f32;
            for (&pv, &fv) in p.iter().zip(filt) {
                mel += pv * fv;
            }
            *out_val = (mel + LOG_ZERO_GUARD).ln();
        }
    }

    /// Extract `[frames][feature_size]` log-mel features, returning `(flat_features, frames)`.
    pub fn extract(&self, audio: &[f32], center: bool, last: bool) -> (Vec<f32>, usize) {
        let mut x: Vec<f32> = if self.preemphasis != 0.0 && !audio.is_empty() {
            let mut pre = Vec::with_capacity(audio.len() + self.n_fft);
            pre.push(audio[0]);
            for i in 1..audio.len() {
                pre.push(audio[i] - self.preemphasis * audio[i - 1]);
            }
            pre
        } else {
            audio.to_vec()
        };

        let mut length = x.len();
        if last && !center {
            let extra = self.n_fft / 2 - self.hop_length;
            x.resize(x.len() + extra, 0.0);
            length += extra;
        }

        let valid = if center {
            let pad = self.n_fft / 2;
            let mut padded = Vec::with_capacity(x.len() + 2 * pad);
            padded.resize(pad, 0.0);
            padded.extend_from_slice(&x);
            padded.resize(padded.len() + pad, 0.0);
            x = padded;
            (length + 2 * pad).saturating_sub(self.n_fft) / self.hop_length
        } else if length < self.n_fft {
            0
        } else {
            (length - self.n_fft) / self.hop_length + 1
        };

        let frames = if x.len() < self.n_fft { 0 } else { 1 + (x.len() - self.n_fft) / self.hop_length };
        let count = frames.min(valid);
        if count == 0 {
            return (Vec::new(), 0);
        }

        let mut out = vec![0.0f32; count * self.feature_size];
        let threads = if count >= 512 {
            let cores = std::thread::available_parallelism().map_or(1, usize::from);
            (count / 256).clamp(1, cores.min(6))
        } else {
            1
        };
        if threads <= 1 {
            self.extract_range(&x, 0, &mut out);
        } else {
            let frames_per_chunk = count.div_ceil(threads);
            let x_ref = &x;
            std::thread::scope(|scope| {
                for (chunk_idx, out_chunk) in out.chunks_mut(frames_per_chunk * self.feature_size).enumerate() {
                    let start_frame = chunk_idx * frames_per_chunk;
                    scope.spawn(move || self.extract_range(x_ref, start_frame, out_chunk));
                }
            });
        }
        (out, count)
    }
}

fn mel_nonzero_spans(filters: &[f32], n_mels: usize, n_freqs: usize) -> Vec<(usize, usize)> {
    (0..n_mels)
        .map(|m| {
            let row = &filters[m * n_freqs..(m + 1) * n_freqs];
            let lo = row.iter().position(|&v| v != 0.0).unwrap_or(0);
            let hi = row.iter().rposition(|&v| v != 0.0).map_or(lo, |p| p + 1);
            (lo, hi)
        })
        .collect()
}

fn build_fft_tables(n: usize) -> (Vec<usize>, Vec<(f64, f64)>) {
    debug_assert!(n.is_power_of_two(), "n_fft must be a power of two");
    let mut bit_rev = vec![0usize; n];
    let mut j = 0usize;
    for slot in &mut bit_rev[1..] {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        *slot = j;
    }
    let mut twiddles = Vec::with_capacity(n.saturating_sub(1));
    let mut len = 2;
    while len <= n {
        let half = len / 2;
        let step = -2.0 * PI / len as f64;
        for k in 0..half {
            let angle = step * k as f64;
            twiddles.push((angle.cos(), angle.sin()));
        }
        len <<= 1;
    }
    (bit_rev, twiddles)
}

#[inline]
fn fft_precomputed(re: &mut [f64], im: &mut [f64], twiddles: &[(f64, f64)]) {
    let n = re.len();
    let mut tw_base = 0usize;
    let mut len = 2;
    while len <= n {
        let half = len / 2;
        let tw = &twiddles[tw_base..tw_base + half];
        for start in (0..n).step_by(len) {
            for (k, &(wr, wi)) in tw.iter().enumerate() {
                let i0 = start + k;
                let i1 = i0 + half;
                let u_r = re[i0];
                let u_i = im[i0];
                let v_r = re[i1] * wr - im[i1] * wi;
                let v_i = re[i1] * wi + im[i1] * wr;
                re[i0] = u_r + v_r;
                im[i0] = u_i + v_i;
                re[i1] = u_r - v_r;
                im[i1] = u_i - v_i;
            }
        }
        tw_base += half;
        len <<= 1;
    }
}

fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    let mut lanes = [0.0f32; 8];
    let (ac, ar) = a.as_chunks::<8>();
    let (bc, br) = b.as_chunks::<8>();
    for (x, y) in ac.iter().zip(bc) {
        for i in 0..8 {
            lanes[i] += x[i] * y[i];
        }
    }
    let tail: f32 = ar.iter().zip(br).map(|(x, y)| x * y).sum();
    lanes.iter().sum::<f32>() + tail
}

/// Arrival-Order Speaker Cache and FIFO queue of encoder inputs (`[rows][512]`).
pub struct SpeakerCache {
    pub fifo_length: usize,
    pub update_period: usize,
    pub cache_length: usize,
    pub num_silence_frames: usize,
    pub threshold: f32,
    pub latest_boost: f32,
    pub num_speakers: usize,
    pub factor: usize,
    pub min_positive_scores: usize,
    pub num_strong_boosted: usize,
    pub num_weak_boosted: usize,
    pub embeds: Vec<f32>,
    pub probs: Vec<f32>,
    pub fifo: Vec<f32>,
    pub num_cache_frames: usize,
    pub num_fifo_frames: usize,
    pub is_compressed: bool,
}

impl SpeakerCache {
    pub fn new(config: &StreamingConfig) -> Self {
        let budget =
            config.speaker_cache_length / config.num_speakers - config.speaker_cache_silence_frames_per_speaker;
        let min_positive_scores = (budget as f64 * config.min_positive_scores_rate).floor() as usize;
        let num_strong_boosted = (budget as f64 * config.strong_boost_rate).floor() as usize;
        let num_weak_boosted = (budget as f64 * config.weak_boost_rate).floor() as usize;
        Self {
            fifo_length: config.fifo_length,
            update_period: config.speaker_cache_update_period,
            cache_length: config.speaker_cache_length,
            num_silence_frames: config.speaker_cache_silence_frames_per_speaker,
            threshold: config.prediction_score_threshold,
            latest_boost: config.latest_frames_score_boost,
            num_speakers: config.num_speakers,
            factor: config.subsampling_factor,
            min_positive_scores,
            num_strong_boosted,
            num_weak_boosted,
            embeds: vec![0.0; config.speaker_cache_length * HIDDEN],
            probs: vec![0.0; config.speaker_cache_length * config.num_speakers],
            fifo: vec![0.0; config.fifo_length * HIDDEN],
            num_cache_frames: 0,
            num_fifo_frames: 0,
            is_compressed: false,
        }
    }

    /// Concatenated speaker cache + FIFO encoder rows `[num_rows][512]`.
    pub fn get_embeds(&self) -> (Vec<f32>, usize) {
        let rows = self.num_cache_frames + self.num_fifo_frames;
        let mut out = Vec::with_capacity(rows * HIDDEN);
        out.extend_from_slice(&self.embeds[..self.num_cache_frames * HIDDEN]);
        out.extend_from_slice(&self.fifo[..self.num_fifo_frames * HIDDEN]);
        (out, rows)
    }

    /// Push this step's chunk frames into the FIFO and compress overflowing frames into the cache.
    pub fn update(
        &mut self,
        step_input: &[f32],
        total_rows: usize,
        logits: &[f32],
        silence: &[f32],
        num_chunk_frames: usize,
    ) {
        let num_cache = self.num_cache_frames;
        let num_fifo = self.num_fifo_frames;
        let s = self.num_speakers;

        // Average sigmoid probabilities across each subsampling group of `factor` frames.
        let mut probs = vec![0.0f32; total_rows * s];
        let inv_factor = 1.0 / self.factor as f32;
        for row in 0..total_rows {
            let dst = &mut probs[row * s..(row + 1) * s];
            for k in 0..self.factor {
                let src = &logits[(row * self.factor + k) * s..(row * self.factor + k + 1) * s];
                for spk in 0..s {
                    dst[spk] += sigmoid_f64_to_f32(src[spk]);
                }
            }
            for v in dst.iter_mut() {
                *v *= inv_factor;
            }
        }

        let chunk_start = num_cache + num_fifo;
        let chunk = &step_input[chunk_start * HIDDEN..(chunk_start + num_chunk_frames) * HIDDEN];
        let mut fifo_rows = num_fifo + num_chunk_frames;
        let mut fifo = Vec::with_capacity(fifo_rows * HIDDEN);
        fifo.extend_from_slice(&self.fifo[..num_fifo * HIDDEN]);
        fifo.extend_from_slice(chunk);

        let popped = self.num_popped_frames(fifo_rows);
        if popped > 0 {
            let fifo_probs = &probs[num_cache * s..(num_cache + fifo_rows) * s];
            let stored = if self.is_compressed { &self.probs[..num_cache * s] } else { &probs[..num_cache * s] };

            let mut cache_rows = num_cache + popped;
            let mut cache_embeds = Vec::with_capacity(cache_rows * HIDDEN);
            cache_embeds.extend_from_slice(&self.embeds[..num_cache * HIDDEN]);
            cache_embeds.extend_from_slice(&fifo[..popped * HIDDEN]);

            let mut cache_probs = Vec::with_capacity(cache_rows * s);
            cache_probs.extend_from_slice(stored);
            cache_probs.extend_from_slice(&fifo_probs[..popped * s]);

            fifo.drain(..popped * HIDDEN);
            fifo_rows -= popped;

            if cache_rows > self.cache_length {
                (cache_embeds, cache_probs) = self.compress(&cache_embeds, &cache_probs, cache_rows, silence);
                cache_rows = self.cache_length;
                self.is_compressed = true;
            }
            self.num_cache_frames = cache_rows;
            self.embeds[..cache_rows * HIDDEN].copy_from_slice(&cache_embeds);
            self.probs[..cache_rows * s].copy_from_slice(&cache_probs);
        }
        self.num_fifo_frames = fifo_rows;
        self.fifo[..fifo_rows * HIDDEN].copy_from_slice(&fifo);
    }

    fn num_popped_frames(&self, num_fifo_frames: usize) -> usize {
        if num_fifo_frames <= self.fifo_length {
            return 0;
        }
        self.update_period.max(num_fifo_frames - self.fifo_length).min(num_fifo_frames)
    }

    fn frame_scores(&self, probs: &[f32], num_frames: usize) -> Vec<f32> {
        let s = self.num_speakers;
        let ln_half = 0.5f64.ln() as f32;
        let mut scores = vec![f32::NEG_INFINITY; num_frames * s];
        let mut positive_counts = vec![0usize; s];

        let mut log_comp = vec![0.0f32; s];
        for t in 0..num_frames {
            let p_row = &probs[t * s..(t + 1) * s];
            let mut sum_log_comp = 0.0f32;
            for spk in 0..s {
                let lc = (1.0 - p_row[spk]).max(self.threshold).ln();
                log_comp[spk] = lc;
                sum_log_comp += lc;
            }
            for spk in 0..s {
                if p_row[spk] > 0.5 {
                    let lp = p_row[spk].max(self.threshold).ln();
                    let val = lp - log_comp[spk] + sum_log_comp - ln_half;
                    scores[t * s + spk] = val;
                    if val > 0.0 {
                        positive_counts[spk] += 1;
                    }
                }
            }
        }

        for (spk, &pos_count) in positive_counts.iter().enumerate() {
            if pos_count >= self.min_positive_scores {
                for t in 0..num_frames {
                    let idx = t * s + spk;
                    if probs[idx] > 0.5 && scores[idx] <= 0.0 {
                        scores[idx] = f32::NEG_INFINITY;
                    }
                }
            }
        }
        scores
    }

    fn boost(scores: &mut [f32], num_frames: usize, num_speakers: usize, count: usize, boost: f32) {
        let k = count.min(num_frames);
        if k == 0 {
            return;
        }
        let mut order: Vec<usize> = (0..num_frames).collect();
        for spk in 0..num_speakers {
            for (i, slot) in order.iter_mut().enumerate() {
                *slot = i;
            }
            order.sort_by(|&a, &b| scores[b * num_speakers + spk].total_cmp(&scores[a * num_speakers + spk]));
            for &row in &order[..k] {
                scores[row * num_speakers + spk] += boost;
            }
        }
    }

    fn compress(&self, embeds: &[f32], probs: &[f32], num_frames: usize, silence: &[f32]) -> (Vec<f32>, Vec<f32>) {
        let s = self.num_speakers;
        let mut scores = self.frame_scores(probs, num_frames);
        for t in self.cache_length..num_frames {
            for spk in 0..s {
                scores[t * s + spk] += self.latest_boost;
            }
        }
        Self::boost(&mut scores, num_frames, s, self.num_strong_boosted, (-2.0 * 0.5f64.ln()) as f32);
        Self::boost(&mut scores, num_frames, s, self.num_weak_boosted, (-0.5f64.ln()) as f32);

        let num_scored = num_frames + self.num_silence_frames;
        let sentinel = num_scored * s;
        // Speaker-major flat scores: [speaker][frame + silence_slots].
        let mut flat = vec![f32::INFINITY; sentinel];
        for spk in 0..s {
            for t in 0..num_frames {
                flat[spk * num_scored + t] = scores[t * s + spk];
            }
        }

        let mut indices: Vec<usize> = (0..sentinel).collect();
        indices.select_nth_unstable_by(self.cache_length - 1, |&a, &b| flat[b].total_cmp(&flat[a]));
        let mut top: Vec<usize> = indices[..self.cache_length]
            .iter()
            .map(|&idx| if flat[idx] == f32::NEG_INFINITY { sentinel } else { idx })
            .collect();
        top.sort_unstable();

        let mut out_embeds = Vec::with_capacity(self.cache_length * HIDDEN);
        let mut out_probs = Vec::with_capacity(self.cache_length * s);
        for idx in top {
            let frame = if idx == sentinel { num_frames } else { (idx % num_scored).min(num_frames) };
            if frame == num_frames {
                out_embeds.extend_from_slice(&silence[..HIDDEN]);
                out_probs.extend(std::iter::repeat_n(0.0f32, s));
            } else {
                out_embeds.extend_from_slice(&embeds[frame * HIDDEN..(frame + 1) * HIDDEN]);
                out_probs.extend_from_slice(&probs[frame * s..(frame + 1) * s]);
            }
        }
        (out_embeds, out_probs)
    }
}

/// Chunked streaming driver turning 16 kHz audio into per-10 ms speaker labels (`0..8` or `SILENCE`).
pub struct DiarizerStream<F> {
    pub features: StreamingFeatures,
    pub factor: usize,
    chunk: usize,
    lookahead: usize,
    step_model: F,
    audio: Vec<f32>,
    offset: usize,
    step: usize,
}

impl<F> DiarizerStream<F>
where
    F: FnMut(&[f32], usize, usize) -> Result<Vec<f32>>,
{
    pub fn from_snapshot(snapshot: &Path, step_model: F, finished: bool, sizes: Option<ChunkSizes>) -> Result<Self> {
        let (config, processor) = load_configs(snapshot)?;
        Ok(Self::new(&config, &processor, step_model, finished, sizes))
    }

    pub fn new(
        config: &DiarizerConfig,
        processor: &ProcessorConfig,
        step_model: F,
        finished: bool,
        sizes: Option<ChunkSizes>,
    ) -> Self {
        let features = StreamingFeatures::new(&processor.feature_extractor);
        let factor = config.audio_config.subsampling_factor;
        let (chunk, lookahead) = if let Some(s) = sizes {
            (s.chunk_length, s.chunk_right_context)
        } else if finished {
            (config.chunk_length, config.chunk_right_context)
        } else {
            let mode = processor.streaming_modes.get(&processor.streaming_mode).copied().unwrap_or([9, 4]);
            (mode[0], mode[1])
        };
        Self { features, factor, chunk, lookahead, step_model, audio: Vec::new(), offset: 0, step: 0 }
    }

    pub fn buffered_samples(&self) -> usize {
        self.audio.len()
    }

    fn mel_frames_per_chunk(&self) -> usize {
        (self.chunk + self.lookahead) * self.factor
    }

    fn mel_frames_per_step(&self) -> usize {
        self.chunk * self.factor
    }

    fn chunk_bounds(&self) -> (usize, usize) {
        let f = &self.features;
        if self.step == 0 {
            (0, (self.mel_frames_per_chunk() - 1) * f.hop_length + f.win_length / 2)
        } else {
            let start = self.step * self.mel_frames_per_step() * f.hop_length - f.n_fft / 2;
            (start, self.mel_frames_per_chunk() * f.hop_length + f.win_length)
        }
    }

    pub fn push(&mut self, audio: &[f32], last: bool) -> Result<Vec<i32>> {
        self.audio.extend_from_slice(audio);
        let mut labels = Vec::new();
        loop {
            let (start, length) = self.chunk_bounds();
            let rel_start = start.saturating_sub(self.offset);
            if rel_start + length > self.audio.len() {
                break;
            }
            let chunk_audio = self.audio[rel_start..rel_start + length].to_vec();
            labels.extend(self.run_chunk(&chunk_audio, false)?);
        }
        if last {
            let (start, _) = self.chunk_bounds();
            let rel_start = start.saturating_sub(self.offset);
            if rel_start < self.audio.len() {
                let tail = self.audio[rel_start..].to_vec();
                if tail.len() > self.features.win_length {
                    labels.extend(self.run_chunk(&tail, true)?);
                }
            }
        }
        Ok(labels)
    }

    fn run_chunk(&mut self, chunk: &[f32], last: bool) -> Result<Vec<i32>> {
        let (feats, num_frames) = self.features.extract(chunk, self.step == 0, last);
        if last && num_frames == 0 {
            return Ok(Vec::new());
        }
        if !last && num_frames != self.mel_frames_per_chunk() {
            return Err(ListenError::Diarization(format!(
                "a diarizer chunk held {num_frames} mel frames, not {}",
                self.mel_frames_per_chunk()
            )));
        }
        let lookahead = if last { 0 } else { self.lookahead };
        let logits = (self.step_model)(&feats, num_frames, lookahead)?;
        self.step += 1;
        let (next_start, _) = self.chunk_bounds();
        let drop = next_start.saturating_sub(self.offset).min(self.audio.len());
        if drop > 0 {
            self.audio.drain(..drop);
            self.offset += drop;
        }
        let out_frames = logits.len() / SPEAKERS;
        let mut labels = Vec::with_capacity(out_frames);
        for f in 0..out_frames {
            let row = &logits[f * SPEAKERS..(f + 1) * SPEAKERS];
            let mut best_spk = 0usize;
            let mut best_prob = -1.0f32;
            for (spk, &logit) in row.iter().enumerate() {
                let p = sigmoid_f64_to_f32(logit);
                if p > best_prob {
                    best_prob = p;
                    best_spk = spk;
                }
            }
            labels.push(if best_prob > SPEECH_THRESHOLD { best_spk as i32 } else { SILENCE });
        }
        Ok(labels)
    }
}

/// Model-step backend shared by GPU (`nd.dll` / `nd_cuda.dll`), CPU (`nd_cpu_*.dll`), and test doubles.
pub trait DiarizerBackend: Send {
    /// Run one encoder + upsampler + classifier step on `[rows][512]` embeds, returning `[rows * 8][8]` logits.
    fn forward(&mut self, step_input: &[f32], rows: usize) -> Result<Vec<f32>>;
    fn free(&mut self);
}

type NdLoadFn = unsafe extern "C" fn(
    *const c_char,
    *const *const c_char,
    *const u64,
    c_int,
    c_int,
    *mut c_char,
    c_int,
) -> *mut c_void;
type NdForwardFn =
    unsafe extern "C" fn(*mut c_void, *const c_float, c_int, c_int, *mut c_float, *mut c_char, c_int) -> c_int;
type NdStatsFn = unsafe extern "C" fn(*mut c_void) -> *const c_char;
type NdFreeFn = unsafe extern "C" fn(*mut c_void);

#[derive(Clone, Copy)]
struct NdCalls {
    load: NdLoadFn,
    forward: NdForwardFn,
    stats: NdStatsFn,
    free: NdFreeFn,
}

/// Native GPU Nemotron-3 Diarization engine wrapping `nd.dll` or `nd_cuda.dll` (`native/diar/nd.h`).
pub struct GpuDiarizerEngine {
    calls: NdCalls,
    handle: *mut c_void,
}

// SAFETY: engine handle is accessed exclusively through `&mut self`.
unsafe impl Send for GpuDiarizerEngine {}

impl GpuDiarizerEngine {
    pub fn load(dll_path: &Path, weights_path: &Path, layers: usize) -> Result<Self> {
        if !dll_path.is_file() {
            return Err(ListenError::GpuEngine(format!(
                "The native diarizer isn't installed ({} is missing).",
                dll_path.display()
            )));
        }
        let (header, data_start) = safetensors_header(weights_path)?;
        let flags = LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS;
        let module = unsafe { LoadLibraryExW(&HSTRING::from(dll_path), None, flags) }
            .map_err(|e| ListenError::GpuEngine(format!("The native diarizer failed to load: {e}")))?;
        let calls = unsafe {
            NdCalls {
                load: std::mem::transmute::<*const c_void, NdLoadFn>(proc_addr(module, c"nd_load")?),
                forward: std::mem::transmute::<*const c_void, NdForwardFn>(proc_addr(module, c"nd_forward")?),
                stats: std::mem::transmute::<*const c_void, NdStatsFn>(proc_addr(module, c"nd_stats")?),
                free: std::mem::transmute::<*const c_void, NdFreeFn>(proc_addr(module, c"nd_free")?),
            }
        };

        let mut names_c = Vec::with_capacity(header.len());
        let mut offsets = Vec::with_capacity(header.len());
        for (name, info) in &header {
            if info.dtype != "F32" {
                return Err(ListenError::Diarization("The native diarizer needs the fp32 checkpoint".into()));
            }
            names_c.push(CString::new(name.as_str()).map_err(|e| ListenError::InvalidData(e.to_string()))?);
            offsets.push(data_start + info.data_offsets[0]);
        }
        let name_ptrs: Vec<*const c_char> = names_c.iter().map(|s| s.as_ptr()).collect();
        let path_c = weights_path
            .to_str()
            .and_then(|s| CString::new(s).ok())
            .ok_or_else(|| ListenError::InvalidData(format!("{} isn't a usable path.", weights_path.display())))?;

        let mut err_buf = [0u8; ERROR_BUFFER_BYTES];
        let started = Instant::now();
        // SAFETY: pointers stay valid for the duration of nd_load.
        let handle = unsafe {
            (calls.load)(
                path_c.as_ptr(),
                name_ptrs.as_ptr(),
                offsets.as_ptr(),
                names_c.len() as c_int,
                layers as c_int,
                err_buf.as_mut_ptr().cast(),
                ERROR_BUFFER_BYTES as c_int,
            )
        };
        if handle.is_null() {
            let msg = CStr::from_bytes_until_nul(&err_buf).unwrap_or_default().to_string_lossy();
            return Err(ListenError::GpuEngine(format!("The native diarizer failed to load: {msg}")));
        }
        let stats_raw = unsafe { (calls.stats)(handle) };
        let stats = if stats_raw.is_null() {
            String::new()
        } else {
            unsafe { CStr::from_ptr(stats_raw) }.to_string_lossy().into_owned()
        };
        info!("[load_model native diarizer] complete in {:.2}s | {stats}", started.elapsed().as_secs_f64());
        Ok(Self { calls, handle })
    }

    pub fn stats(&self) -> String {
        if self.handle.is_null() {
            return String::new();
        }
        let ptr = unsafe { (self.calls.stats)(self.handle) };
        if ptr.is_null() { String::new() } else { unsafe { CStr::from_ptr(ptr) }.to_string_lossy().into_owned() }
    }
}

impl DiarizerBackend for GpuDiarizerEngine {
    fn forward(&mut self, step_input: &[f32], rows: usize) -> Result<Vec<f32>> {
        if self.handle.is_null() {
            return Err(ListenError::Diarization("The native diarizer was freed".into()));
        }
        let rows_i32 = c_int::try_from(rows)
            .ok()
            .filter(|&r| r > 0)
            .ok_or_else(|| ListenError::InvalidData("invalid diarizer row count".into()))?;
        let needed_in =
            rows.checked_mul(HIDDEN).ok_or_else(|| ListenError::InvalidData("diarizer input size overflow".into()))?;
        if step_input.len() < needed_in {
            return Err(ListenError::InvalidData("diarizer input slice shorter than rows * hidden".into()));
        }
        let out_len = rows
            .checked_mul(SPEAKERS * SPEAKERS)
            .ok_or_else(|| ListenError::InvalidData("diarizer output size overflow".into()))?;
        let mut logits = vec![0.0f32; out_len];
        let mut err_buf = [0u8; ERROR_BUFFER_BYTES];
        // SAFETY: `step_input` has at least `rows * HIDDEN` floats and `logits` has `rows * SPEAKERS * SPEAKERS` floats.
        let status = unsafe {
            (self.calls.forward)(
                self.handle,
                step_input.as_ptr(),
                rows_i32,
                rows_i32,
                logits.as_mut_ptr(),
                err_buf.as_mut_ptr().cast(),
                ERROR_BUFFER_BYTES as c_int,
            )
        };
        if status != 0 {
            let msg = CStr::from_bytes_until_nul(&err_buf).unwrap_or_default().to_string_lossy();
            return Err(ListenError::GpuEngine(format!("The native diarizer failed: {msg}")));
        }
        Ok(logits)
    }

    fn free(&mut self) {
        if !self.handle.is_null() {
            let handle = self.handle;
            self.handle = std::ptr::null_mut();
            // SAFETY: frees handle once.
            unsafe { (self.calls.free)(handle) };
        }
    }
}

impl Drop for GpuDiarizerEngine {
    fn drop(&mut self) {
        self.free();
    }
}

fn proc_addr(module: HMODULE, name: &CStr) -> Result<*const c_void> {
    let found = unsafe { GetProcAddress(module, PCSTR(name.as_ptr().cast())) };
    found
        .map(|f| f as *const c_void)
        .ok_or_else(|| ListenError::GpuEngine(format!("nd.dll is missing symbol {}.", name.to_string_lossy())))
}

#[derive(Clone, Debug, Deserialize)]
pub struct SafetensorMeta {
    pub dtype: String,
    pub shape: Vec<usize>,
    pub data_offsets: [u64; 2],
}

pub fn safetensors_header(weights: &Path) -> Result<(HashMap<String, SafetensorMeta>, u64)> {
    let mut file = File::open(weights)?;
    let mut len_bytes = [0u8; 8];
    file.read_exact(&mut len_bytes)?;
    let header_len = u64::from_le_bytes(len_bytes);
    if header_len > 100 << 20 {
        return Err(ListenError::InvalidData("safetensors header is too large".into()));
    }
    let mut raw = vec![0u8; header_len as usize];
    file.read_exact(&mut raw)?;
    let parsed: HashMap<String, serde_json::Value> =
        serde_json::from_slice(&raw).map_err(|e| ListenError::InvalidData(format!("safetensors JSON: {e}")))?;
    let mut tensors = HashMap::new();
    for (name, value) in parsed {
        if name == "__metadata__" {
            continue;
        }
        let meta: SafetensorMeta = serde_json::from_value(value)
            .map_err(|e| ListenError::InvalidData(format!("safetensors entry {name}: {e}")))?;
        tensors.insert(name, meta);
    }
    Ok((tensors, 8 + header_len))
}

pub fn read_safetensor_f32_from(
    file: &File,
    file_len: u64,
    weights: &Path,
    header: &HashMap<String, SafetensorMeta>,
    data_start: u64,
    name: &str,
) -> Result<(Vec<f32>, Vec<usize>)> {
    let info = header
        .get(name)
        .ok_or_else(|| ListenError::InvalidData(format!("{name} is missing from {}", weights.display())))?;
    if info.dtype != "F32" {
        return Err(ListenError::Diarization(format!("{name} is {}, not fp32", info.dtype)));
    }
    let [start, end] = info.data_offsets;
    if end < start {
        return Err(ListenError::InvalidData(format!("{name} has inverted offsets in {}", weights.display())));
    }
    let byte_len_u64 = end - start;
    let abs_start = data_start
        .checked_add(start)
        .ok_or_else(|| ListenError::InvalidData(format!("{name} offset overflows in {}", weights.display())))?;
    let abs_end = data_start
        .checked_add(end)
        .ok_or_else(|| ListenError::InvalidData(format!("{name} end overflows in {}", weights.display())))?;
    if abs_end > file_len || !byte_len_u64.is_multiple_of(4) {
        return Err(ListenError::InvalidData(format!("{name} lies outside {}", weights.display())));
    }
    let byte_len =
        usize::try_from(byte_len_u64).map_err(|_| ListenError::InvalidData("safetensors slice too large".into()))?;
    let mut buf = vec![0u8; byte_len];
    let mut done = 0usize;
    while done < byte_len {
        match file.seek_read(&mut buf[done..], abs_start + done as u64)? {
            0 => return Err(ListenError::InvalidData(format!("{name} truncated in {}", weights.display()))),
            n => done += n,
        }
    }
    let floats: Vec<f32> = buf.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
    Ok((floats, info.shape.clone()))
}

pub fn read_safetensor_f32(
    weights: &Path,
    header: &HashMap<String, SafetensorMeta>,
    data_start: u64,
    name: &str,
) -> Result<(Vec<f32>, Vec<usize>)> {
    let file = File::open(weights)?;
    let file_len = file.metadata()?.len();
    read_safetensor_f32_from(&file, file_len, weights, header, data_start, name)
}

/// How often the processor's speaker model is opened before the meeting goes on without its transcript. A virus scanner
/// can hold its file for a moment.
const OPEN_TRIES: usize = 4;
const BETWEEN_OPENS: Duration = Duration::from_millis(250);

fn opened_patiently<T>(mut open: impl FnMut() -> Result<T>) -> Result<T> {
    for _ in 1..OPEN_TRIES {
        match open() {
            Err(error) => warn!("The speaker model didn't open on the processor, trying again: {error}"),
            opened => return opened,
        }
        std::thread::sleep(BETWEEN_OPENS);
    }
    open()
}

type FallbackFactory = Box<dyn FnMut(&Path) -> Result<Box<dyn DiarizerBackend>> + Send>;

/// Live CPU chunk auto-tuning state: starts at fast 18-row chunks without blocking open on
/// synthetic 568-row probes, then switches cleanly to 36-row chunks if real steps exceed the budget.
#[derive(Clone, Debug)]
pub(crate) struct AdaptiveLive {
    pub slow_chunk: usize,
    pub full_step_rows: usize,
    pub threshold_seconds: f64,
    pub steps_seen: usize,
    pub slow_streak: usize,
}

struct StepState {
    snapshot: PathBuf,
    embedder: Vec<f32>,
    embed_cols: usize,
    silence: Vec<f32>,
    cache: SpeakerCache,
    factor: usize,
    engine: Box<dyn DiarizerBackend>,
    cpu_fallback: Option<FallbackFactory>,
    last_total_rows: usize,
    last_forward_seconds: f64,
}

impl StepState {
    fn step(&mut self, features: &[f32], num_frames: usize, lookahead: usize) -> Result<Vec<f32>> {
        let factor = self.factor;
        let feature_size = self.embed_cols / factor;
        let (embeds, num_embed_rows) = self.embed(features, num_frames, feature_size);
        let num_chunk_frames = num_embed_rows.saturating_sub(lookahead);
        if num_chunk_frames < 1 {
            return Err(ListenError::Diarization("a diarizer chunk had no frames to score".into()));
        }
        let (cached, num_cached_rows) = self.cache.get_embeds();
        let total_rows = num_cached_rows + num_embed_rows;
        let mut step_input = Vec::with_capacity(total_rows * HIDDEN);
        step_input.extend_from_slice(&cached);
        step_input.extend_from_slice(&embeds);

        let started = Instant::now();
        let logits = self.logits_of(&step_input, total_rows)?;
        self.last_total_rows = total_rows;
        self.last_forward_seconds = started.elapsed().as_secs_f64();
        self.cache.update(&step_input, total_rows, &logits, &self.silence, num_chunk_frames);

        let start_frame = num_cached_rows * factor;
        let take_frames = (num_chunk_frames * factor).min(num_frames);
        Ok(logits[start_frame * SPEAKERS..(start_frame + take_frames) * SPEAKERS].to_vec())
    }

    fn logits_of(&mut self, step_input: &[f32], rows: usize) -> Result<Vec<f32>> {
        match self.engine.forward(step_input, rows) {
            Ok(logits) => Ok(logits),
            Err(ListenError::GpuEngine(refused)) => {
                let Some(open_cpu) = self.cpu_fallback.as_mut() else {
                    return Err(ListenError::GpuEngine(refused));
                };
                warn!("The graphics card stopped telling the speakers apart, so the processor does: {refused}");
                let replacement = opened_patiently(|| open_cpu(&self.snapshot))?;
                self.cpu_fallback = None;
                let mut failing = std::mem::replace(&mut self.engine, replacement);
                failing.free();
                self.engine.forward(step_input, rows)
            }
            Err(other) => Err(other),
        }
    }

    /// Stack every `factor` mel frames (zero-padding the tail) and multiply by `embedder.T`.
    fn embed(&self, features: &[f32], num_frames: usize, feature_size: usize) -> (Vec<f32>, usize) {
        let factor = self.factor;
        let groups = num_frames.div_ceil(factor);
        let stacked_cols = factor * feature_size;
        let mut stacked = vec![0.0f32; groups * stacked_cols];
        stacked[..num_frames * feature_size].copy_from_slice(&features[..num_frames * feature_size]);

        let mut out = vec![0.0f32; groups * HIDDEN];
        #[cfg(target_arch = "x86_64")]
        let use_avx2 = std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma");
        #[cfg(not(target_arch = "x86_64"))]
        let use_avx2 = false;

        let embedder = self.embedder.as_slice();
        let threads = if groups >= 32 {
            let cores = std::thread::available_parallelism().map_or(1, usize::from);
            (groups / 16).clamp(1, cores.min(6))
        } else {
            1
        };
        if threads <= 1 {
            embed_groups(&stacked, embedder, stacked_cols, &mut out, use_avx2);
        } else {
            let groups_per_chunk = groups.div_ceil(threads);
            let stacked_ref = &stacked;
            std::thread::scope(|scope| {
                for (chunk_idx, out_chunk) in out.chunks_mut(groups_per_chunk * HIDDEN).enumerate() {
                    let g_start = chunk_idx * groups_per_chunk;
                    let g_count = out_chunk.len() / HIDDEN;
                    let x_chunk = &stacked_ref[g_start * stacked_cols..(g_start + g_count) * stacked_cols];
                    scope.spawn(move || embed_groups(x_chunk, embedder, stacked_cols, out_chunk, use_avx2));
                }
            });
        }
        (out, groups)
    }
}

fn embed_groups(stacked: &[f32], embedder: &[f32], stacked_cols: usize, out: &mut [f32], use_avx2: bool) {
    let groups = out.len() / HIDDEN;
    #[cfg(target_arch = "x86_64")]
    if use_avx2 && stacked_cols >= 8 {
        // SAFETY: caller verified AVX2 + FMA.
        unsafe {
            embed_groups_avx2(stacked, embedder, stacked_cols, groups, out);
        }
        return;
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = use_avx2;
    for g in 0..groups {
        let x = &stacked[g * stacked_cols..(g + 1) * stacked_cols];
        let dst = &mut out[g * HIDDEN..(g + 1) * HIDDEN];
        for (row_idx, out_val) in dst.iter_mut().enumerate() {
            let w = &embedder[row_idx * stacked_cols..(row_idx + 1) * stacked_cols];
            *out_val = dot_f32(x, w);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn hsum256_ps(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let hi = _mm256_extractf128_ps(v, 1);
    let lo = _mm256_castps256_ps128(v);
    let sum128 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(sum128);
    let sums = _mm_add_ps(sum128, shuf);
    let shuf2 = _mm_movehl_ps(sums, sums);
    _mm_cvtss_f32(_mm_add_ss(sums, shuf2))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn embed_groups_avx2(stacked: &[f32], embedder: &[f32], cols: usize, groups: usize, out: &mut [f32]) {
    use std::arch::x86_64::*;
    assert!(stacked.len() >= groups * cols);
    assert!(embedder.len() >= HIDDEN * cols);
    assert!(out.len() >= groups * HIDDEN);
    let xp_base = stacked.as_ptr();
    let wp_base = embedder.as_ptr();
    let simd_cols = cols & !7;
    for g in 0..groups {
        let xp = unsafe { xp_base.add(g * cols) };
        let dst = &mut out[g * HIDDEN..(g + 1) * HIDDEN];
        let mut r = 0usize;
        while r + 4 <= HIDDEN {
            let w0 = unsafe { wp_base.add(r * cols) };
            let w1 = unsafe { wp_base.add((r + 1) * cols) };
            let w2 = unsafe { wp_base.add((r + 2) * cols) };
            let w3 = unsafe { wp_base.add((r + 3) * cols) };
            let mut a0 = _mm256_setzero_ps();
            let mut a1 = _mm256_setzero_ps();
            let mut a2 = _mm256_setzero_ps();
            let mut a3 = _mm256_setzero_ps();
            let mut c = 0usize;
            while c < simd_cols {
                let xv = unsafe { _mm256_loadu_ps(xp.add(c)) };
                a0 = _mm256_fmadd_ps(xv, unsafe { _mm256_loadu_ps(w0.add(c)) }, a0);
                a1 = _mm256_fmadd_ps(xv, unsafe { _mm256_loadu_ps(w1.add(c)) }, a1);
                a2 = _mm256_fmadd_ps(xv, unsafe { _mm256_loadu_ps(w2.add(c)) }, a2);
                a3 = _mm256_fmadd_ps(xv, unsafe { _mm256_loadu_ps(w3.add(c)) }, a3);
                c += 8;
            }
            let mut s0 = unsafe { hsum256_ps(a0) };
            let mut s1 = unsafe { hsum256_ps(a1) };
            let mut s2 = unsafe { hsum256_ps(a2) };
            let mut s3 = unsafe { hsum256_ps(a3) };
            while c < cols {
                let xv = unsafe { *xp.add(c) };
                s0 += xv * unsafe { *w0.add(c) };
                s1 += xv * unsafe { *w1.add(c) };
                s2 += xv * unsafe { *w2.add(c) };
                s3 += xv * unsafe { *w3.add(c) };
                c += 1;
            }
            dst[r] = s0;
            dst[r + 1] = s1;
            dst[r + 2] = s2;
            dst[r + 3] = s3;
            r += 4;
        }
    }
}

/// Nemotron-3 Diarization with GPU engine (`nd.dll` / `nd_cuda.dll`) and automatic mid-meeting
/// fallback to CPU (`nd_cpu_*.dll`) while preserving the `SpeakerCache`.
pub struct NativeDiarizer {
    features: StreamingFeatures,
    factor: usize,
    chunk: usize,
    lookahead: usize,
    audio: Vec<f32>,
    offset: usize,
    step_idx: usize,
    emitted_mel_frames: usize,
    adaptive_live: Option<AdaptiveLive>,
    state: StepState,
}

impl NativeDiarizer {
    /// Load a GPU `NativeDiarizer` from `snapshot` and `dll_path`, falling back to CPU on GPU error.
    pub fn open(snapshot: &Path, dll_path: &Path, finished: bool) -> Result<Self> {
        Self::open_with_cpu_dll(snapshot, dll_path, finished, None)
    }

    /// Load a GPU `NativeDiarizer` with an explicit fallback CPU diarizer DLL path when available.
    pub fn open_with_cpu_dll(
        snapshot: &Path,
        dll_path: &Path,
        finished: bool,
        cpu_dll: Option<PathBuf>,
    ) -> Result<Self> {
        let (config, processor) = load_configs(snapshot)?;
        let weights = snapshot.join("model.safetensors");
        let (header, data_start) = safetensors_header(&weights)?;
        let (embedder, embed_shape) =
            read_safetensor_f32(&weights, &header, data_start, "model.audio_tower.embedder.projection.weight")?;
        if embed_shape.len() < 2 {
            return Err(ListenError::InvalidData("embedder projection weight must be 2D".into()));
        }
        let (silence, _) = read_safetensor_f32(&weights, &header, data_start, "silence_embeds")?;
        let engine = GpuDiarizerEngine::load(dll_path, &weights, config.audio_config.num_hidden_layers)?;
        let gpu_dir = dll_path.parent().map(Path::to_path_buf);
        let fallback: FallbackFactory = Box::new(move |snap| {
            if let Some(dll) = &cpu_dll {
                crate::cpu_diarizer::open_engine_with_dll(snap, dll, None)
            } else {
                crate::cpu_diarizer::open_engine_in(snap, gpu_dir.as_deref())
            }
        });
        Ok(Self::from_parts(
            snapshot.to_path_buf(),
            &config,
            &processor,
            embedder,
            embed_shape[1],
            silence,
            Box::new(engine),
            Some(fallback),
            finished,
            None,
        ))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_parts(
        snapshot: PathBuf,
        config: &DiarizerConfig,
        processor: &ProcessorConfig,
        embedder: Vec<f32>,
        embed_cols: usize,
        silence: Vec<f32>,
        engine: Box<dyn DiarizerBackend>,
        cpu_fallback: Option<FallbackFactory>,
        finished: bool,
        sizes: Option<ChunkSizes>,
    ) -> Self {
        let features = StreamingFeatures::new(&processor.feature_extractor);
        let factor = config.audio_config.subsampling_factor;
        let cache_cfg = speaker_cache_settings(config, finished, sizes);
        let (chunk, lookahead) = if let Some(s) = sizes {
            (s.chunk_length, s.chunk_right_context)
        } else if finished {
            (config.chunk_length, config.chunk_right_context)
        } else {
            let mode = processor.streaming_modes.get(&processor.streaming_mode).copied().unwrap_or([9, 4]);
            (mode[0], mode[1])
        };
        Self {
            features,
            factor,
            chunk,
            lookahead,
            audio: Vec::new(),
            offset: 0,
            step_idx: 0,
            emitted_mel_frames: 0,
            adaptive_live: None,
            state: StepState {
                snapshot,
                embedder,
                embed_cols,
                silence,
                cache: SpeakerCache::new(&cache_cfg),
                factor,
                engine,
                cpu_fallback,
                last_total_rows: 0,
                last_forward_seconds: 0.0,
            },
        }
    }

    pub(crate) fn enable_adaptive_live(&mut self, config: AdaptiveLive) {
        self.adaptive_live = Some(config);
    }

    #[cfg(test)]
    pub(crate) fn current_chunk(&self) -> usize {
        self.chunk
    }

    pub fn dispose(&mut self) {
        self.state.engine.free();
    }

    fn mel_frames_per_chunk(&self) -> usize {
        (self.chunk + self.lookahead) * self.factor
    }

    fn mel_frames_per_step(&self) -> usize {
        self.chunk * self.factor
    }

    fn chunk_bounds(&self) -> (usize, usize) {
        let f = &self.features;
        if self.step_idx == 0 {
            (0, (self.mel_frames_per_chunk() - 1) * f.hop_length + f.win_length / 2)
        } else {
            let start = self.emitted_mel_frames * f.hop_length - f.n_fft / 2;
            (start, self.mel_frames_per_chunk() * f.hop_length + f.win_length)
        }
    }

    fn run_chunk(&mut self, chunk: &[f32], last: bool) -> Result<Vec<i32>> {
        let (feats, num_frames) = self.features.extract(chunk, self.step_idx == 0, last);
        if !last && num_frames != self.mel_frames_per_chunk() {
            return Err(ListenError::Diarization(format!(
                "a diarizer chunk held {num_frames} mel frames, not {}",
                self.mel_frames_per_chunk()
            )));
        }
        let lookahead = if last { 0 } else { self.lookahead };
        let logits = self.state.step(&feats, num_frames, lookahead)?;
        self.step_idx += 1;
        if !last {
            self.emitted_mel_frames += self.mel_frames_per_step();
            if let Some(adapt) = &mut self.adaptive_live {
                adapt.steps_seen += 1;
                // The first one also brings the weights into memory. After that the best of three steps counts, so
                // that something else that is busy for a moment doesn't slow the labels down for the whole meeting.
                if adapt.steps_seen >= 2 {
                    let rows = self.state.last_total_rows.max(1) as f64;
                    let projected = self.state.last_forward_seconds * (adapt.full_step_rows as f64 / rows);
                    if projected > adapt.threshold_seconds {
                        adapt.slow_streak += 1;
                    } else {
                        adapt.slow_streak = 0;
                    }
                    if adapt.slow_streak >= 3 {
                        let slow_chunk = adapt.slow_chunk;
                        info!(
                            "[diarizer cpu] slow live step ({projected:.2}s projected full step), switching to {slow_chunk} rows a step"
                        );
                        self.chunk = slow_chunk;
                        self.adaptive_live = None;
                    }
                }
            }
        }
        let (next_start, _) = self.chunk_bounds();
        let drop = next_start.saturating_sub(self.offset).min(self.audio.len());
        if drop > 0 {
            self.audio.drain(..drop);
            self.offset += drop;
        }
        let out_frames = logits.len() / SPEAKERS;
        let mut labels = Vec::with_capacity(out_frames);
        for f in 0..out_frames {
            let row = &logits[f * SPEAKERS..(f + 1) * SPEAKERS];
            let mut best_spk = 0usize;
            let mut best_prob = -1.0f32;
            for (spk, &logit) in row.iter().enumerate() {
                let p = sigmoid_f64_to_f32(logit);
                if p > best_prob {
                    best_prob = p;
                    best_spk = spk;
                }
            }
            labels.push(if best_prob > SPEECH_THRESHOLD { best_spk as i32 } else { SILENCE });
        }
        Ok(labels)
    }
}

impl Labeller for NativeDiarizer {
    fn frame_seconds(&self) -> f64 {
        FRAME_SECONDS
    }

    fn push(&mut self, audio: &[f32], last: bool) -> Result<Vec<i32>> {
        self.audio.extend_from_slice(audio);
        let mut labels = Vec::new();
        loop {
            let (start, length) = self.chunk_bounds();
            let rel_start = start.saturating_sub(self.offset);
            if rel_start + length > self.audio.len() {
                break;
            }
            let chunk_audio = self.audio[rel_start..rel_start + length].to_vec();
            labels.extend(self.run_chunk(&chunk_audio, false)?);
        }
        if last {
            let (start, _) = self.chunk_bounds();
            let rel_start = start.saturating_sub(self.offset);
            if rel_start < self.audio.len() {
                let tail = self.audio[rel_start..].to_vec();
                if tail.len() > self.features.win_length {
                    labels.extend(self.run_chunk(&tail, true)?);
                }
            }
        }
        Ok(labels)
    }
}

#[inline]
fn sigmoid_f64_to_f32(x: f32) -> f32 {
    (1.0 / (1.0 + (-f64::from(x)).exp())) as f32
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;
    use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};

    const FIRST_CHUNK_SAMPLES: usize = 103 * 160 + 200;
    const LATER_CHUNK_SAMPLES: usize = 104 * 160 + 400;

    fn scratch_dir(tag: &str) -> PathBuf {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "skryb-listen-diar-{tag}-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn feature_config() -> FeatureConfig {
        FeatureConfig {
            feature_size: 128,
            hop_length: 160,
            n_fft: 512,
            preemphasis: Some(0.97),
            sampling_rate: 16_000,
            win_length: 400,
        }
    }

    fn streaming_config() -> StreamingConfig {
        StreamingConfig {
            fifo_length: 264,
            speaker_cache_length: 264,
            speaker_cache_update_period: 222,
            speaker_cache_silence_frames_per_speaker: 1,
            prediction_score_threshold: 0.25,
            latest_frames_score_boost: 0.05,
            min_positive_scores_rate: 0.5,
            strong_boost_rate: 0.75,
            weak_boost_rate: 1.5,
            num_speakers: 8,
            subsampling_factor: 8,
        }
    }

    fn write_snapshot(dir: &Path) {
        let config = serde_json::json!({
            "audio_config": {"subsampling_factor": 8, "num_hidden_layers": 31},
            "streaming_config": {
                "fifo_length": 264, "speaker_cache_length": 264, "speaker_cache_update_period": 222,
                "speaker_cache_silence_frames_per_speaker": 1, "prediction_score_threshold": 0.25,
                "latest_frames_score_boost": 0.05, "min_positive_scores_rate": 0.5,
                "strong_boost_rate": 0.75, "weak_boost_rate": 1.5, "num_speakers": 8, "subsampling_factor": 8
            },
            "chunk_length": 340, "chunk_right_context": 40, "fifo_length": 40, "speaker_cache_update_period": 300
        });
        let processor = serde_json::json!({
            "feature_extractor": {
                "feature_size": 128, "hop_length": 160, "n_fft": 512,
                "preemphasis": 0.97, "sampling_rate": 16000, "win_length": 400
            },
            "streaming_mode": "low_latency",
            "streaming_modes": {"low_latency": [9, 4], "very_low_latency": [6, 2]}
        });
        fs::write(dir.join("config.json"), config.to_string()).unwrap();
        fs::write(dir.join("processor_config.json"), processor.to_string()).unwrap();
    }

    fn write_dummy_safetensors(dir: &Path) {
        let embed_bytes = 512 * 1024 * 4;
        let sil_bytes = 512 * 4;
        let header = serde_json::json!({
            "model.audio_tower.embedder.projection.weight": {
                "dtype": "F32", "shape": [512, 1024], "data_offsets": [0, embed_bytes]
            },
            "silence_embeds": {
                "dtype": "F32", "shape": [512], "data_offsets": [embed_bytes, embed_bytes + sil_bytes]
            }
        });
        let raw_header = header.to_string().into_bytes();
        let mut bytes = Vec::with_capacity(8 + raw_header.len() + embed_bytes + sil_bytes);
        bytes.extend_from_slice(&(raw_header.len() as u64).to_le_bytes());
        bytes.extend_from_slice(&raw_header);
        let mut seed = 1u64;
        for _ in 0..(512 * 1024 + 512) {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let val = (((seed >> 33) as f32 / (1u64 << 31) as f32) - 0.5) * 0.5;
            bytes.extend_from_slice(&val.to_le_bytes());
        }
        fs::write(dir.join("model.safetensors"), bytes).unwrap();
    }

    fn speech(seconds: f64, mut seed: u64) -> Vec<f32> {
        let n = (seconds * 16_000.0) as usize;
        (0..n)
            .map(|i| {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let noise = (((seed >> 33) as f32 / (1u64 << 31) as f32) - 0.5) * 0.1;
                let t = i as f64 / 16_000.0;
                (0.3 * (2.0 * PI * 220.0 * t).sin()) as f32 + noise
            })
            .collect()
    }

    fn make_logits(rows: usize, active: &[(usize, std::ops::Range<usize>)]) -> Vec<f32> {
        let mut logits = vec![-6.0f32; rows * 8 * 8];
        for &(spk, ref range) in active {
            for r in range.clone() {
                for k in 0..8 {
                    logits[(r * 8 + k) * 8 + spk] = 6.0;
                }
            }
        }
        logits
    }

    fn make_embeds(rows: usize, start: usize) -> Vec<f32> {
        let mut out = Vec::with_capacity(rows * HIDDEN);
        for r in start..start + rows {
            out.extend(std::iter::repeat_n(r as f32, HIDDEN));
        }
        out
    }

    #[test]
    fn slaney_mel_filters_match_librosa_values() {
        let filters = slaney_mel_filters(16_000, 512, 128);
        assert_eq!(filters.len(), 128 * 257);
        assert!((f64::from(filters[1]) - 0.02837754227221012).abs() / 0.02837754227221012 < 1e-6);
        assert!((f64::from(filters[127 * 257 + 250]) - 0.005223188549280167).abs() / 0.005223188549280167 < 1e-6);
        assert_eq!(filters[64 * 257 + 100], 0.0);
        let row64 = &filters[64 * 257..65 * 257];
        let argmax = row64.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
        assert_eq!(argmax, 55);
        let total: f64 = filters.iter().map(|&v| f64::from(v)).sum();
        assert!((total - 4.090487480163574).abs() / 4.090487480163574 < 1e-6);
    }

    #[test]
    fn streaming_features_match_chunk_shapes_silence_floor_and_centered_pass() {
        let features = StreamingFeatures::new(&feature_config());
        let s = speech(1.1, 3);
        assert_eq!(features.extract(&s[..FIRST_CHUNK_SAMPLES], true, false).1, 104);
        assert_eq!(features.extract(&s[..LATER_CHUNK_SAMPLES], false, false).1, 104);

        let tail = &speech(0.4, 3)[..3000];
        assert_eq!(features.extract(tail, false, true).1, features.extract(tail, false, false).1 + 1);

        let (sil_out, sil_frames) = features.extract(&vec![0.0f32; LATER_CHUNK_SAMPLES], false, false);
        assert_eq!(sil_frames, 104);
        let floor = LOG_ZERO_GUARD.ln();
        assert!(sil_out.iter().all(|&v| (v - floor).abs() < 1e-5));

        assert_eq!(features.extract(&vec![0.0f32; 100], false, false).1, 0);

        let full_audio = speech(3.0, 3);
        let (whole, _) = features.extract(&full_audio, true, false);
        let start = 72 * 160 - 256;
        let (later, _) = features.extract(&full_audio[start..start + LATER_CHUNK_SAMPLES], false, false);
        for f in 1..104 {
            for b in 0..128 {
                let a = later[f * 128 + b];
                let w = whole[(72 + f) * 128 + b];
                assert!((a - w).abs() < 1e-4, "frame={f} bin={b} a={a} w={w}");
            }
        }
    }

    #[test]
    fn diarizer_stream_cuts_live_gpu_offline_and_cpu_offline_chunks_and_drops_old_audio() {
        let dir = scratch_dir("stream");
        write_snapshot(&dir);

        // Live mode (9 + 4 = 13 -> 104 mel frames).
        let mut calls = Vec::new();
        let mut stream = DiarizerStream::from_snapshot(
            &dir,
            |_feats, frames, lookahead| {
                calls.push((frames, lookahead));
                let out_frames = if lookahead == 0 { frames } else { (frames / 8 - lookahead) * 8 };
                let mut logits = vec![-8.0f32; out_frames * 8];
                for f in 0..out_frames / 2 {
                    logits[f * 8 + 2] = 8.0;
                }
                Ok(logits)
            },
            false,
            None,
        )
        .unwrap();
        let audio = speech(60.0, 3);
        let mut labels = Vec::new();
        for (idx, chunk) in audio.chunks(1234).enumerate() {
            let last = (idx + 1) * 1234 >= audio.len();
            labels.extend(stream.push(chunk, last).unwrap());
        }
        assert_eq!(calls[0], (104, 4));
        assert!(calls[1..calls.len() - 1].iter().all(|&c| c == (104, 4)));
        assert_eq!(calls.last().unwrap().1, 0);
        assert!((labels.len() as i64 - 6000).abs() <= 8);
        let set: HashSet<i32> = labels.into_iter().collect();
        assert_eq!(set, HashSet::from([2, SILENCE]));

        // GPU offline mode (340 + 40 = 380 -> 3040 mel frames).
        let mut off_calls = Vec::new();
        let mut off_stream = DiarizerStream::from_snapshot(
            &dir,
            |_feats, frames, lookahead| {
                off_calls.push((frames, lookahead));
                let out_frames = if lookahead == 0 { frames } else { (frames / 8 - lookahead) * 8 };
                let mut logits = vec![-8.0f32; out_frames * 8];
                for f in 0..out_frames / 2 {
                    logits[f * 8 + 5] = 8.0;
                }
                Ok(logits)
            },
            true,
            None,
        )
        .unwrap();
        let audio200 = speech(200.0, 3);
        let mut off_labels = Vec::new();
        for (idx, chunk) in audio200.chunks(160_000).enumerate() {
            let last = (idx + 1) * 160_000 >= audio200.len();
            off_labels.extend(off_stream.push(chunk, last).unwrap());
        }
        assert_eq!(&off_calls[..off_calls.len() - 1], &vec![(3040, 40); 7]);
        assert_eq!(off_calls.last().unwrap().1, 0);
        assert!((off_labels.len() as i64 - 20_000).abs() <= 8);

        // CPU / NPU offline sizes (264 + 1 = 265 -> 2120 mel frames).
        let mut cpu_calls = Vec::new();
        let mut cpu_stream = DiarizerStream::from_snapshot(
            &dir,
            |_feats, frames, lookahead| {
                cpu_calls.push((frames, lookahead));
                let out_frames = if lookahead == 0 { frames } else { (frames / 8 - lookahead) * 8 };
                Ok(vec![-8.0f32; out_frames * 8])
            },
            true,
            Some(OFFLINE_SIZES),
        )
        .unwrap();
        let cpu_labels = cpu_stream.push(&speech(60.0, 3), true).unwrap();
        assert_eq!(&cpu_calls[..cpu_calls.len() - 1], &[(265 * 8, 1), (265 * 8, 1)]);
        assert_eq!(cpu_calls.last().unwrap().1, 0);
        assert!((cpu_labels.len() as i64 - 6000).abs() <= 8);

        // Bounded audio buffer and short clip returning no labels.
        let mut long_stream = DiarizerStream::from_snapshot(
            &dir,
            |_f, frames, la| {
                let out_frames = if la == 0 { frames } else { (frames / 8 - la) * 8 };
                Ok(vec![-8.0f32; out_frames * 8])
            },
            false,
            None,
        )
        .unwrap();
        for start in 0..240 {
            long_stream.push(&speech(0.5, start as u64 + 1), false).unwrap();
        }
        assert!(long_stream.buffered_samples() < 2 * LATER_CHUNK_SAMPLES);

        let mut short_calls = 0usize;
        let mut short_stream = DiarizerStream::from_snapshot(
            &dir,
            |_f, _frames, _la| {
                short_calls += 1;
                Ok(Vec::new())
            },
            false,
            None,
        )
        .unwrap();
        assert!(short_stream.push(&vec![0.0f32; 300], true).unwrap().is_empty());
        assert_eq!(short_calls, 0);
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn speaker_cache_fifo_overflow_compression_and_offline_bounds() {
        let dir = scratch_dir("cache");
        write_snapshot(&dir);
        let (cfg, _) = load_configs(&dir).unwrap();

        let live_cfg = speaker_cache_settings(&cfg, false, None);
        let gpu_off_cfg = speaker_cache_settings(&cfg, true, None);
        let cpu_off_cfg = speaker_cache_settings(&cfg, true, Some(OFFLINE_SIZES));
        assert_eq!(
            (live_cfg.fifo_length, live_cfg.speaker_cache_update_period, live_cfg.speaker_cache_length),
            (264, 222, 264)
        );
        assert_eq!(
            (gpu_off_cfg.fifo_length, gpu_off_cfg.speaker_cache_update_period, gpu_off_cfg.speaker_cache_length),
            (40, 300, 264)
        );
        assert_eq!(
            (cpu_off_cfg.fifo_length, cpu_off_cfg.speaker_cache_update_period, cpu_off_cfg.speaker_cache_length),
            (0, 188, 264)
        );

        // 1-hour GPU offline never exceeds 264 + 40 + 380.
        let mut gpu_cache = SpeakerCache::new(&gpu_off_cfg);
        let silence = vec![0.0f32; HIDDEN];
        let mut max_rows = 0usize;
        for step in 0..133 {
            let (mut inp, n) = gpu_cache.get_embeds();
            inp.extend_from_slice(&make_embeds(380, step * 340));
            let rows = n + 380;
            max_rows = max_rows.max(rows);
            gpu_cache.update(&inp, rows, &make_logits(rows, &[(step % 3, 0..rows)]), &silence, 340);
        }
        assert_eq!(max_rows, 264 + 40 + 380);
        assert!(gpu_cache.is_compressed && gpu_cache.num_cache_frames == 264);

        // 1-hour CPU/NPU offline never exceeds STEP_ROWS (544).
        let mut npu_cache = SpeakerCache::new(&cpu_off_cfg);
        let mut max_npu = 0usize;
        for step in 0..172 {
            let (mut inp, n) = npu_cache.get_embeds();
            inp.extend_from_slice(&make_embeds(265, step * 264));
            let rows = n + 265;
            max_npu = max_npu.max(rows);
            npu_cache.update(&inp, rows, &make_logits(rows, &[(step % 3, 0..rows)]), &silence, 264);
        }
        assert_eq!(max_npu, 264 + 265);
        assert!(max_npu <= STEP_ROWS);
        assert!(npu_cache.is_compressed && npu_cache.num_cache_frames == 264);

        // Live FIFO fill -> overflow -> compression with silence slots and stored compressed probs.
        let mut cache = SpeakerCache::new(&streaming_config());
        for step in 0..29 {
            let (mut inp, n) = cache.get_embeds();
            inp.extend_from_slice(&make_embeds(13, step * 9));
            let rows = n + 13;
            cache.update(&inp, rows, &make_logits(rows, &[(0, 0..rows)]), &silence, 9);
        }
        assert_eq!((cache.num_cache_frames, cache.num_fifo_frames), (0, 261));
        let (e, n) = cache.get_embeds();
        assert_eq!(e[(n - 1) * HIDDEN], 260.0);

        let (mut inp, n) = cache.get_embeds();
        inp.extend_from_slice(&make_embeds(13, 29 * 9));
        let rows = n + 13;
        cache.update(&inp, rows, &make_logits(rows, &[(1, 0..rows)]), &silence, 9);
        assert_eq!((cache.num_cache_frames, cache.num_fifo_frames, cache.is_compressed), (222, 48, false));

        // Compression with two speakers and sentinel -1.0 silence embedding.
        let mut comp = SpeakerCache::new(&streaming_config());
        let sil_mark = vec![-1.0f32; HIDDEN];
        for step in 0..70 {
            let (mut inp, n) = comp.get_embeds();
            inp.extend_from_slice(&make_embeds(13, step * 9));
            let rows = n + 13;
            let spk = (step / 10) % 2;
            comp.update(&inp, rows, &make_logits(rows, &[(spk, rows - 13..rows)]), &sil_mark, 9);
        }
        assert!(comp.is_compressed && comp.num_cache_frames == 264);
        let kept: Vec<f32> = (0..264).map(|r| comp.embeds[r * HIDDEN]).collect();
        let silence_count = kept.iter().filter(|&&v| v == -1.0).count();
        assert!(silence_count >= 2);
        let heard: Vec<i64> = kept.iter().filter(|&&v| v != -1.0).map(|&v| v as i64).collect();
        let unique: HashSet<i64> = heard.iter().copied().collect();
        assert_eq!(unique.len(), heard.len());

        // Compressed cache keeps its stored probabilities.
        let stored_before = comp.probs[..10 * SPEAKERS].to_vec();
        let (mut inp, n) = comp.get_embeds();
        inp.extend_from_slice(&make_embeds(13, 9999));
        comp.update(&inp, n + 13, &make_logits(n + 13, &[]), &sil_mark, 9);
        assert_eq!(comp.probs[..10 * SPEAKERS], stored_before);
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn missing_gpu_dll_reports_not_installed_and_mid_meeting_gpu_failure_preserves_speakers() {
        let dir = scratch_dir("fallback");
        write_snapshot(&dir);
        write_dummy_safetensors(&dir);
        let err = NativeDiarizer::open(&dir, &dir.join("nd.dll"), false).err().unwrap();
        assert!(err.to_string().contains("isn't installed"), "{err}");

        struct FakeBackend {
            fails_at: Option<usize>,
            fail_with_freed: bool,
            steps: Arc<AtomicUsize>,
            freed: Arc<AtomicUsize>,
            weights: Vec<f32>,
        }
        impl FakeBackend {
            fn new(fails_at: Option<usize>, fail_with_freed: bool) -> (Self, Arc<AtomicUsize>, Arc<AtomicUsize>) {
                let mut seed = 5u64;
                let weights: Vec<f32> = (0..512 * 64)
                    .map(|_| {
                        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                        (((seed >> 33) as f32 / (1u64 << 31) as f32) - 0.5) * 2.0
                    })
                    .collect();
                let steps = Arc::new(AtomicUsize::new(0));
                let freed = Arc::new(AtomicUsize::new(0));
                (
                    Self { fails_at, fail_with_freed, steps: Arc::clone(&steps), freed: Arc::clone(&freed), weights },
                    steps,
                    freed,
                )
            }
        }
        impl DiarizerBackend for FakeBackend {
            fn forward(&mut self, step_input: &[f32], rows: usize) -> Result<Vec<f32>> {
                if self.fail_with_freed {
                    return Err(ListenError::Diarization("The native diarizer was freed".into()));
                }
                let cur = self.steps.load(Ordering::Relaxed);
                if self.fails_at == Some(cur) {
                    return Err(ListenError::GpuEngine("hipStreamSynchronize: unspecified launch failure".into()));
                }
                self.steps.fetch_add(1, Ordering::Relaxed);
                let mut mean = [0.0f32; HIDDEN];
                for r in 0..rows {
                    for c in 0..HIDDEN {
                        mean[c] += step_input[r * HIDDEN + c];
                    }
                }
                for m in &mut mean {
                    *m /= rows as f32;
                }
                let mut out = vec![0.0f32; rows * 64];
                for r in 0..rows {
                    let mut heard = [0.0f32; HIDDEN];
                    let mut norm_sq = 0.0f32;
                    for c in 0..HIDDEN {
                        heard[c] = step_input[r * HIDDEN + c] + mean[c];
                        norm_sq += heard[c] * heard[c];
                    }
                    let inv = 1.0 / norm_sq.sqrt().max(1e-8);
                    for h in &mut heard {
                        *h *= inv;
                    }
                    for o in 0..64 {
                        out[r * 64 + o] = dot_f32(&heard, &self.weights[o * HIDDEN..(o + 1) * HIDDEN]);
                    }
                }
                Ok(out)
            }
            fn free(&mut self) {
                self.freed.fetch_add(1, Ordering::Relaxed);
            }
        }

        let (cfg, proc) = load_configs(&dir).unwrap();
        let (header, data_start) = safetensors_header(&dir.join("model.safetensors")).unwrap();
        let (embedder, _) = read_safetensor_f32(
            &dir.join("model.safetensors"),
            &header,
            data_start,
            "model.audio_tower.embedder.projection.weight",
        )
        .unwrap();
        let (silence, _) =
            read_safetensor_f32(&dir.join("model.safetensors"), &header, data_start, "silence_embeds").unwrap();
        let sound = speech(90.0, 3);

        for finished in [false, true] {
            let (card, card_steps, card_freed) = FakeBackend::new(Some(2), false);
            let (cpu, cpu_steps, cpu_freed) = FakeBackend::new(None, false);
            let cpu_slot = Arc::new(Mutex::new(Some(Box::new(cpu) as Box<dyn DiarizerBackend>)));
            let asked = Arc::new(Mutex::new(Vec::<PathBuf>::new()));
            let asked_ref = Arc::clone(&asked);
            let cpu_slot_ref = Arc::clone(&cpu_slot);

            let mut swap_diar = NativeDiarizer::from_parts(
                dir.clone(),
                &cfg,
                &proc,
                embedder.clone(),
                1024,
                silence.clone(),
                Box::new(card),
                Some(Box::new(move |snap| {
                    asked_ref.lock().unwrap().push(snap.to_path_buf());
                    Ok(cpu_slot_ref.lock().unwrap().take().unwrap())
                })),
                finished,
                None,
            );
            let mut swapped_labels = Vec::new();
            for (idx, chunk) in sound.chunks(8000).enumerate() {
                let last = (idx + 1) * 8000 >= sound.len();
                swapped_labels.extend(swap_diar.push(chunk, last).unwrap());
            }
            swap_diar.dispose();

            let (whole_engine, whole_steps, whole_freed) = FakeBackend::new(None, false);
            let mut whole_diar = NativeDiarizer::from_parts(
                dir.clone(),
                &cfg,
                &proc,
                embedder.clone(),
                1024,
                silence.clone(),
                Box::new(whole_engine),
                None,
                finished,
                None,
            );
            let mut whole_labels = Vec::new();
            for (idx, chunk) in sound.chunks(8000).enumerate() {
                let last = (idx + 1) * 8000 >= sound.len();
                whole_labels.extend(whole_diar.push(chunk, last).unwrap());
            }
            whole_diar.dispose();

            assert_eq!(swapped_labels, whole_labels, "finished={finished}");
            assert_eq!(*asked.lock().unwrap(), vec![dir.clone()]);
            assert_eq!(card_steps.load(Ordering::Relaxed), 2);
            assert_eq!(
                card_steps.load(Ordering::Relaxed) + cpu_steps.load(Ordering::Relaxed),
                whole_steps.load(Ordering::Relaxed)
            );
            assert_eq!(
                (
                    card_freed.load(Ordering::Relaxed),
                    cpu_freed.load(Ordering::Relaxed),
                    whole_freed.load(Ordering::Relaxed)
                ),
                (1, 1, 1)
            );
        }

        // A freed diarizer must NOT fall back to the CPU engine.
        let (freed_engine, _, _) = FakeBackend::new(None, true);
        let fallback_called = Arc::new(AtomicUsize::new(0));
        let fc = Arc::clone(&fallback_called);
        let mut freed_diar = NativeDiarizer::from_parts(
            dir.clone(),
            &cfg,
            &proc,
            embedder,
            1024,
            silence,
            Box::new(freed_engine),
            Some(Box::new(move |_| {
                fc.fetch_add(1, Ordering::Relaxed);
                unreachable!()
            })),
            false,
            None,
        );
        let err = freed_diar.push(&speech(3.0, 3), false).unwrap_err();
        assert!(err.to_string().contains("was freed"), "{err}");
        assert_eq!(fallback_called.load(Ordering::Relaxed), 0);
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn a_processor_that_is_only_slow_now_and_then_keeps_its_short_live_steps() {
        let dir = scratch_dir("adaptive-fast");
        write_snapshot(&dir);
        let (cfg, proc) = load_configs(&dir).unwrap();

        struct FastEveryThirdTime(usize);
        impl DiarizerBackend for FastEveryThirdTime {
            fn forward(&mut self, _: &[f32], rows: usize) -> Result<Vec<f32>> {
                self.0 += 1;
                if !self.0.is_multiple_of(3) {
                    std::thread::sleep(Duration::from_millis(60));
                }
                Ok(vec![-6.0; rows * 8 * 8])
            }
            fn free(&mut self) {}
        }

        let sizes =
            ChunkSizes { chunk_length: 18, chunk_right_context: 4, fifo_length: 264, speaker_cache_update_period: 222 };
        let (embedder, silence) = (vec![0.01; HIDDEN * 1024], vec![0.0; HIDDEN]);
        let engine = Box::new(FastEveryThirdTime(0));
        let mut diar = NativeDiarizer::from_parts(
            dir.clone(),
            &cfg,
            &proc,
            embedder,
            1024,
            silence,
            engine,
            None,
            false,
            Some(sizes),
        );
        diar.enable_adaptive_live(AdaptiveLive {
            slow_chunk: 36,
            full_step_rows: 568,
            threshold_seconds: 0.15,
            steps_seen: 0,
            slow_streak: 0,
        });
        diar.push(&speech(12.0, 11), true).unwrap();
        assert_eq!(diar.current_chunk(), 18);
        diar.dispose();
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn adaptive_live_widens_slow_cpu_chunks_without_dropping_or_duplicating_frames() {
        let dir = scratch_dir("adaptive-live");
        write_snapshot(&dir);
        let (cfg, proc) = load_configs(&dir).unwrap();
        let embedder = vec![0.01f32; HIDDEN * 1024];
        let silence = vec![0.0f32; HIDDEN];

        struct SlowBackend {
            row_counts: Arc<Mutex<Vec<usize>>>,
        }
        impl DiarizerBackend for SlowBackend {
            fn forward(&mut self, _step_input: &[f32], rows: usize) -> Result<Vec<f32>> {
                self.row_counts.lock().unwrap().push(rows);
                std::thread::sleep(std::time::Duration::from_millis(5));
                Ok(vec![-6.0f32; rows * 8 * 8])
            }
            fn free(&mut self) {}
        }

        let row_counts = Arc::new(Mutex::new(Vec::new()));
        let sizes =
            ChunkSizes { chunk_length: 18, chunk_right_context: 4, fifo_length: 264, speaker_cache_update_period: 222 };
        let mut diar = NativeDiarizer::from_parts(
            dir.clone(),
            &cfg,
            &proc,
            embedder,
            1024,
            silence,
            Box::new(SlowBackend { row_counts: Arc::clone(&row_counts) }),
            None,
            false,
            Some(sizes),
        );
        // Every step counts as slow here.
        diar.enable_adaptive_live(AdaptiveLive {
            slow_chunk: 36,
            full_step_rows: 568,
            threshold_seconds: 0.001,
            steps_seen: 0,
            slow_streak: 0,
        });
        assert_eq!(diar.current_chunk(), 18);

        let sound = speech(12.0, 11);
        let mut labels = Vec::new();
        for (idx, chunk) in sound.chunks(4000).enumerate() {
            let last = (idx + 1) * 4000 >= sound.len();
            labels.extend(diar.push(chunk, last).unwrap());
        }
        diar.dispose();

        assert_eq!(diar.current_chunk(), 36, "slow CPU backend should widen from 18 to 36 rows");
        assert!((labels.len() as i64 - 1200).abs() <= 8, "expected ~1200 10ms frames, got {}", labels.len());
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn a_speaker_model_that_is_held_for_a_moment_still_takes_over_from_the_card() {
        let dir = scratch_dir("diar-retry-fallback");
        write_snapshot(&dir);
        write_dummy_safetensors(&dir);
        let (cfg, proc) = load_configs(&dir).unwrap();
        let (header, data_start) = safetensors_header(&dir.join("model.safetensors")).unwrap();
        let (embedder, _) = read_safetensor_f32(
            &dir.join("model.safetensors"),
            &header,
            data_start,
            "model.audio_tower.embedder.projection.weight",
        )
        .unwrap();
        let (silence, _) =
            read_safetensor_f32(&dir.join("model.safetensors"), &header, data_start, "silence_embeds").unwrap();

        struct FlakyGpu {
            freed: Arc<AtomicUsize>,
        }
        impl DiarizerBackend for FlakyGpu {
            fn forward(&mut self, _: &[f32], _: usize) -> Result<Vec<f32>> {
                Err(ListenError::GpuEngine("hipErrorDeviceLost".into()))
            }
            fn free(&mut self) {
                self.freed.fetch_add(1, Ordering::Relaxed);
            }
        }
        struct WorkingCpu;
        impl DiarizerBackend for WorkingCpu {
            fn forward(&mut self, _: &[f32], rows: usize) -> Result<Vec<f32>> {
                Ok(vec![0.0; rows * 64])
            }
            fn free(&mut self) {}
        }

        let gpu_freed = Arc::new(AtomicUsize::new(0));
        let attempts = Arc::new(AtomicUsize::new(0));
        let att_ref = Arc::clone(&attempts);
        let mut diar = NativeDiarizer::from_parts(
            dir.clone(),
            &cfg,
            &proc,
            embedder,
            1024,
            silence,
            Box::new(FlakyGpu { freed: Arc::clone(&gpu_freed) }),
            Some(Box::new(move |_| {
                if att_ref.fetch_add(1, Ordering::AcqRel) == 0 {
                    Err(ListenError::Diarization("temporary file lock".into()))
                } else {
                    Ok(Box::new(WorkingCpu))
                }
            })),
            false,
            None,
        );

        // Whoever listens gives up on the first error, so the retry has to happen in the same step.
        let labels = diar.push(&speech(4.0, 1), true).expect("the processor takes over");
        assert!(!labels.is_empty());
        assert_eq!(attempts.load(Ordering::Acquire), 2);
        assert_eq!(gpu_freed.load(Ordering::Acquire), 1);
        diar.dispose();
        let _ = fs::remove_dir_all(dir);
    }
}
