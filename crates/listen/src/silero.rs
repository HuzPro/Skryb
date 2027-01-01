//! Pure-Rust Silero VAD v6.3 (16 kHz) and speaker-label wrapper.

use std::io::Read;
use std::sync::OnceLock;

use flate2::read::ZlibDecoder;

use crate::error::Result;
use crate::resample::RATE;

/// Label emitted for silence frames across VAD and speaker diarization.
pub const SILENCE: i32 = -1;

/// Warning shown when neither GPU nor AVX2 CPU diarization is available.
pub const ONE_SPEAKER_WARNING: &str = "Skryb can't tell people apart on this PC, so everyone on the call is Speaker 1.";

/// Audio samples per Silero VAD window (32 ms at 16 kHz).
pub const WINDOW: usize = 512;

const CONTEXT: usize = 64;
const HOP: usize = 128;
const FFT: usize = 256;
const SPEECH_THRESHOLD: f32 = 0.5;
const WEIGHTS_ZLIB: &[u8] = include_bytes!("silero_v6_3.zlib");

/// One label per frame: a non-negative speaker index, or [`SILENCE`].
pub trait Labeller: Send {
    fn frame_seconds(&self) -> f64;
    fn push(&mut self, audio: &[f32], last: bool) -> Result<Vec<i32>>;
}

struct Weights {
    stft: Vec<f32>,
    stft_win: [f32; FFT],
    fft_bit_rev: [usize; FFT],
    fft_twiddles: [(f32, f32); FFT - 1],
    conv1: Vec<f32>,
    bias1: Vec<f32>,
    conv2: Vec<f32>,
    bias2: Vec<f32>,
    conv3: Vec<f32>,
    bias3: Vec<f32>,
    conv4: Vec<f32>,
    bias4: Vec<f32>,
    lstm_in: Vec<f32>,
    lstm_state: Vec<f32>,
    lstm_bias: Vec<f32>,
    out: Vec<f32>,
    out_bias: f32,
}

fn weights() -> &'static Weights {
    static WEIGHTS: OnceLock<Weights> = OnceLock::new();
    WEIGHTS.get_or_init(load_weights)
}

fn reorder_conv_okc(raw: &[f32], c_out: usize, c_in: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; c_out * 3 * c_in];
    for o in 0..c_out {
        let src_o = &raw[o * c_in * 3..(o + 1) * c_in * 3];
        let dst_o = &mut out[o * 3 * c_in..(o + 1) * 3 * c_in];
        for c in 0..c_in {
            dst_o[c] = src_o[c * 3];
            dst_o[c_in + c] = src_o[c * 3 + 1];
            dst_o[2 * c_in + c] = src_o[c * 3 + 2];
        }
    }
    out
}

fn build_fft256_tables() -> ([usize; FFT], [(f32, f32); FFT - 1]) {
    let mut bit_rev = [0usize; FFT];
    let mut j = 0usize;
    for slot in &mut bit_rev[1..] {
        let mut bit = FFT >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        *slot = j;
    }
    let mut twiddles = [(0.0f32, 0.0f32); FFT - 1];
    let mut idx = 0usize;
    let mut len = 2;
    while len <= FFT {
        let half = len / 2;
        let step = -2.0 * std::f64::consts::PI / len as f64;
        for k in 0..half {
            let angle = step * k as f64;
            twiddles[idx] = (angle.cos() as f32, angle.sin() as f32);
            idx += 1;
        }
        len <<= 1;
    }
    (bit_rev, twiddles)
}

fn load_weights() -> Weights {
    let mut decoder = ZlibDecoder::new(WEIGHTS_ZLIB);
    let mut raw = Vec::new();
    decoder.read_to_end(&mut raw).expect("embedded silero_v6_3.zlib must decompress");
    let floats: Vec<f32> = raw.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
    let mut at = 0usize;
    let mut take = |len: usize| -> Vec<f32> {
        let slice = floats[at..at + len].to_vec();
        at += len;
        slice
    };
    let stft = take(258 * 256);
    let mut stft_win = [0.0f32; FFT];
    stft_win.copy_from_slice(&stft[..FFT]);
    let (fft_bit_rev, fft_twiddles) = build_fft256_tables();
    let conv1 = reorder_conv_okc(&take(128 * 129 * 3), 128, 129);
    let bias1 = take(128);
    let conv2 = reorder_conv_okc(&take(64 * 128 * 3), 64, 128);
    let bias2 = take(64);
    let conv3 = reorder_conv_okc(&take(64 * 64 * 3), 64, 64);
    let bias3 = take(64);
    let conv4 = reorder_conv_okc(&take(128 * 64 * 3), 128, 64);
    let bias4 = take(128);
    let lstm_in = take(512 * 128);
    let lstm_state = take(512 * 128);
    let lstm_bias_in = take(512);
    let lstm_bias_state = take(512);
    let out = take(128);
    let out_bias = take(1)[0];
    assert_eq!(at, floats.len(), "silero weight blob size mismatch");
    let lstm_bias = lstm_bias_in.iter().zip(&lstm_bias_state).map(|(a, b)| a + b).collect();
    Weights {
        stft,
        stft_win,
        fft_bit_rev,
        fft_twiddles,
        conv1,
        bias1,
        conv2,
        bias2,
        conv3,
        bias3,
        conv4,
        bias4,
        lstm_in,
        lstm_state,
        lstm_bias,
        out,
        out_bias,
    }
}

/// Stateful 16 kHz Silero VAD v6.3 detector emitting a speech probability per 512-sample window.
pub struct Silero {
    context: [f32; CONTEXT],
    hidden: [f32; 128],
    cell: [f32; 128],
}

impl Default for Silero {
    fn default() -> Self {
        Self::new()
    }
}

impl Silero {
    pub fn new() -> Self {
        let _ = weights();
        Self { context: [0.0; CONTEXT], hidden: [0.0; 128], cell: [0.0; 128] }
    }

    pub fn reset(&mut self) {
        self.context = [0.0; CONTEXT];
        self.hidden = [0.0; 128];
        self.cell = [0.0; 128];
    }

    /// Speech probability for each full 512-sample window in `audio`.
    pub fn process(&mut self, audio: &[f32]) -> Vec<f32> {
        self.process_with_simd(audio, true)
    }

    fn process_with_simd(&mut self, audio: &[f32], allow_avx2: bool) -> Vec<f32> {
        let count = audio.len() / WINDOW;
        if count == 0 {
            return Vec::new();
        }
        let w = weights();
        let used = count * WINDOW;
        let mut joined = Vec::with_capacity(CONTEXT + used);
        joined.extend_from_slice(&self.context);
        joined.extend_from_slice(&audio[..used]);
        self.context.copy_from_slice(&joined[joined.len() - CONTEXT..]);

        #[cfg(target_arch = "x86_64")]
        let use_avx2 =
            allow_avx2 && std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma");
        #[cfg(not(target_arch = "x86_64"))]
        let use_avx2 = false;

        let mut probs = Vec::with_capacity(count);
        if allow_avx2 && count >= 256 {
            let cores = std::thread::available_parallelism().map_or(1, usize::from);
            let threads = (count / 256).clamp(1, cores.min(6));
            // Process in bounded batches (<= 4096 windows = 8 MB) so working memory stays small even for hour-long meetings.
            const BATCH: usize = 4096;
            let mut in_gates = vec![[0.0f32; 512]; count.min(BATCH)];
            let mut offset = 0usize;
            while offset < count {
                let n = (count - offset).min(BATCH);
                let batch_slice = &mut in_gates[..n];
                let chunk_len = n.div_ceil(threads);
                let joined_ref = &joined;
                std::thread::scope(|scope| {
                    for (chunk_idx, out_chunk) in batch_slice.chunks_mut(chunk_len).enumerate() {
                        let start = offset + chunk_idx * chunk_len;
                        scope.spawn(move || encode_windows_in_gates(joined_ref, start, out_chunk, w, use_avx2));
                    }
                });
                for gates_in in batch_slice.iter() {
                    probs.push(self.step_lstm_precomputed(gates_in, w, use_avx2));
                }
                offset += n;
            }
            return probs;
        }

        let mut row = [0.0f32; CONTEXT + WINDOW + CONTEXT];
        let mut mag = [0.0f32; 4 * 129];
        let mut c1 = [0.0f32; 4 * 128];
        let mut c2 = [0.0f32; 2 * 64];
        let mut c3 = [0.0f32; 64];
        let mut c4 = [0.0f32; 128];

        for i in 0..count {
            let base = i * WINDOW;
            row[..CONTEXT + WINDOW].copy_from_slice(&joined[base..base + CONTEXT + WINDOW]);
            // Reflect the 64 samples before the end: row[-2], row[-3], ..., row[-65].
            for k in 0..CONTEXT {
                row[CONTEXT + WINDOW + k] = row[CONTEXT + WINDOW - 2 - k];
            }

            if allow_avx2 {
                stft_4frames_fft256(&row, w, &mut mag);
                #[cfg(target_arch = "x86_64")]
                if use_avx2 {
                    // SAFETY: runtime detection confirmed AVX2 + FMA.
                    unsafe {
                        conv1d_relu_avx2(&mag, 4, 129, &w.conv1, &w.bias1, 128, 1, &mut c1);
                        conv1d_relu_avx2(&c1, 4, 128, &w.conv2, &w.bias2, 64, 2, &mut c2);
                        conv1d_relu_avx2(&c2, 2, 64, &w.conv3, &w.bias3, 64, 2, &mut c3);
                        conv1d_relu_avx2(&c3, 1, 64, &w.conv4, &w.bias4, 128, 1, &mut c4);
                    }
                    probs.push(self.step_lstm(&c4, w, true));
                    continue;
                }
                conv1d_relu(&mag, 4, 129, &w.conv1, &w.bias1, 128, 1, &mut c1);
                conv1d_relu(&c1, 4, 128, &w.conv2, &w.bias2, 64, 2, &mut c2);
                conv1d_relu(&c2, 2, 64, &w.conv3, &w.bias3, 64, 2, &mut c3);
                conv1d_relu(&c3, 1, 64, &w.conv4, &w.bias4, 128, 1, &mut c4);
                probs.push(self.step_lstm(&c4, w, false));
                continue;
            }

            for f in 0..4 {
                let frame = &row[f * HOP..f * HOP + FFT];
                let dst = &mut mag[f * 129..(f + 1) * 129];
                for (bin, out_mag) in dst.iter_mut().enumerate() {
                    let re = dot(frame, &w.stft[bin * FFT..(bin + 1) * FFT]);
                    let im = dot(frame, &w.stft[(bin + 129) * FFT..(bin + 130) * FFT]);
                    *out_mag = (re * re + im * im).sqrt();
                }
            }

            conv1d_relu(&mag, 4, 129, &w.conv1, &w.bias1, 128, 1, &mut c1);
            conv1d_relu(&c1, 4, 128, &w.conv2, &w.bias2, 64, 2, &mut c2);
            conv1d_relu(&c2, 2, 64, &w.conv3, &w.bias3, 64, 2, &mut c3);
            conv1d_relu(&c3, 1, 64, &w.conv4, &w.bias4, 128, 1, &mut c4);

            probs.push(self.step_lstm(&c4, w, false));
        }
        probs
    }

    fn step_lstm_precomputed(&mut self, in_gates: &[f32; 512], w: &Weights, use_avx2: bool) -> f32 {
        let mut gates = [0.0f32; 512];
        #[cfg(target_arch = "x86_64")]
        if use_avx2 {
            // SAFETY: runtime detection confirmed AVX2 + FMA.
            unsafe { lstm_state_add_avx2(&self.hidden, &w.lstm_state, in_gates, &mut gates) };
        } else {
            for (j, gate) in gates.iter_mut().enumerate() {
                let row = j * 128;
                *gate = in_gates[j] + dot(&self.hidden, &w.lstm_state[row..row + 128]);
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = use_avx2;
            for (j, gate) in gates.iter_mut().enumerate() {
                let row = j * 128;
                *gate = in_gates[j] + dot(&self.hidden, &w.lstm_state[row..row + 128]);
            }
        }
        self.finish_lstm_step(&gates, w)
    }

    fn step_lstm(&mut self, features: &[f32; 128], w: &Weights, use_avx2: bool) -> f32 {
        let mut gates = [0.0f32; 512];
        #[cfg(target_arch = "x86_64")]
        if use_avx2 {
            // SAFETY: runtime detection confirmed AVX2 + FMA.
            unsafe { lstm_gates_avx2(features, &self.hidden, &w.lstm_in, &w.lstm_state, &w.lstm_bias, &mut gates) };
        } else {
            for (j, gate) in gates.iter_mut().enumerate() {
                let row = j * 128;
                let x = dot(features, &w.lstm_in[row..row + 128]);
                let h = dot(&self.hidden, &w.lstm_state[row..row + 128]);
                *gate = x + h + w.lstm_bias[j];
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = use_avx2;
            for (j, gate) in gates.iter_mut().enumerate() {
                let row = j * 128;
                let x = dot(features, &w.lstm_in[row..row + 128]);
                let h = dot(&self.hidden, &w.lstm_state[row..row + 128]);
                *gate = x + h + w.lstm_bias[j];
            }
        }
        self.finish_lstm_step(&gates, w)
    }

    #[inline]
    fn finish_lstm_step(&mut self, gates: &[f32; 512], w: &Weights) -> f32 {
        for i in 0..128 {
            let input_gate = sigmoid(gates[i]);
            let forget_gate = sigmoid(gates[128 + i]);
            let cell_gate = gates[256 + i].tanh();
            let out_gate = sigmoid(gates[384 + i]);
            self.cell[i] = forget_gate * self.cell[i] + input_gate * cell_gate;
            self.hidden[i] = out_gate * self.cell[i].tanh();
        }
        let mut score = w.out_bias;
        for i in 0..128 {
            score += self.hidden[i].max(0.0) * w.out[i];
        }
        sigmoid(score)
    }
}

/// Conv1d with kernel size 3, padding 1, and ReLU activation over contiguous `[c_out, 3, c_in]` weights.
#[allow(clippy::too_many_arguments)]
fn conv1d_relu(
    input: &[f32],
    t_in: usize,
    c_in: usize,
    weight: &[f32],
    bias: &[f32],
    c_out: usize,
    stride: usize,
    output: &mut [f32],
) {
    let t_out = t_in.div_ceil(stride);
    let w_stride = 3 * c_in;
    for to in 0..t_out {
        let center = (to * stride) as isize;
        let out_row = &mut output[to * c_out..(to + 1) * c_out];
        for o in 0..c_out {
            let w_out = &weight[o * w_stride..(o + 1) * w_stride];
            let mut acc = bias[o];
            for k in 0..3isize {
                let ti = center + k - 1;
                if ti >= 0 && (ti as usize) < t_in {
                    let in_row = &input[ti as usize * c_in..(ti as usize + 1) * c_in];
                    let w_k = &w_out[k as usize * c_in..(k as usize + 1) * c_in];
                    acc += dot(in_row, w_k);
                }
            }
            out_row[o] = acc.max(0.0);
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

fn encode_windows_in_gates(joined: &[f32], start: usize, out: &mut [[f32; 512]], w: &Weights, use_avx2: bool) {
    let mut row = [0.0f32; CONTEXT + WINDOW + CONTEXT];
    let mut mag = [0.0f32; 4 * 129];
    let mut c1 = [0.0f32; 4 * 128];
    let mut c2 = [0.0f32; 2 * 64];
    let mut c3 = [0.0f32; 64];
    let mut c4 = [0.0f32; 128];

    for (local, gates_in) in out.iter_mut().enumerate() {
        let base = (start + local) * WINDOW;
        row[..CONTEXT + WINDOW].copy_from_slice(&joined[base..base + CONTEXT + WINDOW]);
        for k in 0..CONTEXT {
            row[CONTEXT + WINDOW + k] = row[CONTEXT + WINDOW - 2 - k];
        }
        stft_4frames_fft256(&row, w, &mut mag);
        #[cfg(target_arch = "x86_64")]
        if use_avx2 {
            // SAFETY: caller verified AVX2 + FMA.
            unsafe {
                conv1d_relu_avx2(&mag, 4, 129, &w.conv1, &w.bias1, 128, 1, &mut c1);
                conv1d_relu_avx2(&c1, 4, 128, &w.conv2, &w.bias2, 64, 2, &mut c2);
                conv1d_relu_avx2(&c2, 2, 64, &w.conv3, &w.bias3, 64, 2, &mut c3);
                conv1d_relu_avx2(&c3, 1, 64, &w.conv4, &w.bias4, 128, 1, &mut c4);
                lstm_state_add_avx2(&c4, &w.lstm_in, &w.lstm_bias, gates_in);
            }
            continue;
        }
        #[cfg(not(target_arch = "x86_64"))]
        let _ = use_avx2;
        conv1d_relu(&mag, 4, 129, &w.conv1, &w.bias1, 128, 1, &mut c1);
        conv1d_relu(&c1, 4, 128, &w.conv2, &w.bias2, 64, 2, &mut c2);
        conv1d_relu(&c2, 2, 64, &w.conv3, &w.bias3, 64, 2, &mut c3);
        conv1d_relu(&c3, 1, 64, &w.conv4, &w.bias4, 128, 1, &mut c4);
        for (j, g) in gates_in.iter_mut().enumerate() {
            let r = j * 128;
            *g = w.lstm_bias[j] + dot(&c4, &w.lstm_in[r..r + 128]);
        }
    }
}

#[inline]
fn fft256_pair_mag(f0: &[f32], f1: &[f32], w: &Weights, mag0: &mut [f32], mag1: &mut [f32]) {
    let mut re = [0.0f32; FFT];
    let mut im = [0.0f32; FFT];
    for t in 0..FFT {
        let dst = w.fft_bit_rev[t];
        let win = w.stft_win[t];
        re[dst] = f0[t] * win;
        im[dst] = f1[t] * win;
    }
    let mut tw_base = 0usize;
    let mut len = 2usize;
    while len <= FFT {
        let half = len / 2;
        let tw = &w.fft_twiddles[tw_base..tw_base + half];
        let mut start = 0usize;
        while start < FFT {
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
            start += len;
        }
        tw_base += half;
        len <<= 1;
    }
    let half_n = FFT / 2;
    mag0[0] = re[0].abs();
    mag1[0] = im[0].abs();
    mag0[half_n] = re[half_n].abs();
    mag1[half_n] = im[half_n].abs();
    for k in 1..half_n {
        let zr = re[k];
        let zi = im[k];
        let mr = re[FFT - k];
        let mi = im[FFT - k];
        let ar = 0.5 * (zr + mr);
        let ai = 0.5 * (zi - mi);
        let br = 0.5 * (zi + mi);
        let bi = 0.5 * (mr - zr);
        mag0[k] = (ar * ar + ai * ai).sqrt();
        mag1[k] = (br * br + bi * bi).sqrt();
    }
}

#[inline]
fn stft_4frames_fft256(row: &[f32; CONTEXT + WINDOW + CONTEXT], w: &Weights, mag: &mut [f32; 4 * 129]) {
    let (p01, p23) = mag.split_at_mut(258);
    let (m0, m1) = p01.split_at_mut(129);
    let (m2, m3) = p23.split_at_mut(129);
    fft256_pair_mag(&row[0..FFT], &row[HOP..HOP + FFT], w, m0, m1);
    fft256_pair_mag(&row[2 * HOP..2 * HOP + FFT], &row[3 * HOP..3 * HOP + FFT], w, m2, m3);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn conv1d_relu_avx2(
    input: &[f32],
    t_in: usize,
    c_in: usize,
    weight: &[f32],
    bias: &[f32],
    c_out: usize,
    stride: usize,
    output: &mut [f32],
) {
    use std::arch::x86_64::*;
    assert_eq!(c_out % 4, 0, "conv1d_relu_avx2 requires c_out divisible by 4");
    let t_out = t_in.div_ceil(stride);
    let w_stride = 3 * c_in;
    assert!(input.len() >= t_in * c_in);
    assert!(weight.len() >= c_out * w_stride);
    assert!(bias.len() >= c_out);
    assert!(output.len() >= t_out * c_out);
    let wp = weight.as_ptr();
    let ip = input.as_ptr();

    for to in 0..t_out {
        let center = (to * stride) as isize;
        let out_row = &mut output[to * c_out..(to + 1) * c_out];
        let mut o = 0usize;
        while o + 4 <= c_out {
            let mut a0 = _mm256_setzero_ps();
            let mut a1 = _mm256_setzero_ps();
            let mut a2 = _mm256_setzero_ps();
            let mut a3 = _mm256_setzero_ps();
            let mut s0 = bias[o];
            let mut s1 = bias[o + 1];
            let mut s2 = bias[o + 2];
            let mut s3 = bias[o + 3];
            for k in 0..3isize {
                let ti = center + k - 1;
                if ti >= 0 && (ti as usize) < t_in {
                    let xp = unsafe { ip.add(ti as usize * c_in) };
                    let k_off = k as usize * c_in;
                    let w0 = unsafe { wp.add(o * w_stride + k_off) };
                    let w1 = unsafe { wp.add((o + 1) * w_stride + k_off) };
                    let w2 = unsafe { wp.add((o + 2) * w_stride + k_off) };
                    let w3 = unsafe { wp.add((o + 3) * w_stride + k_off) };
                    let mut c = 0usize;
                    while c + 8 <= c_in {
                        let xv = unsafe { _mm256_loadu_ps(xp.add(c)) };
                        a0 = _mm256_fmadd_ps(xv, unsafe { _mm256_loadu_ps(w0.add(c)) }, a0);
                        a1 = _mm256_fmadd_ps(xv, unsafe { _mm256_loadu_ps(w1.add(c)) }, a1);
                        a2 = _mm256_fmadd_ps(xv, unsafe { _mm256_loadu_ps(w2.add(c)) }, a2);
                        a3 = _mm256_fmadd_ps(xv, unsafe { _mm256_loadu_ps(w3.add(c)) }, a3);
                        c += 8;
                    }
                    while c < c_in {
                        let xv = unsafe { *xp.add(c) };
                        s0 += xv * unsafe { *w0.add(c) };
                        s1 += xv * unsafe { *w1.add(c) };
                        s2 += xv * unsafe { *w2.add(c) };
                        s3 += xv * unsafe { *w3.add(c) };
                        c += 1;
                    }
                }
            }
            out_row[o] = (s0 + unsafe { hsum256_ps(a0) }).max(0.0);
            out_row[o + 1] = (s1 + unsafe { hsum256_ps(a1) }).max(0.0);
            out_row[o + 2] = (s2 + unsafe { hsum256_ps(a2) }).max(0.0);
            out_row[o + 3] = (s3 + unsafe { hsum256_ps(a3) }).max(0.0);
            o += 4;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn lstm_state_add_avx2(vec: &[f32; 128], mat: &[f32], add: &[f32], out: &mut [f32; 512]) {
    use std::arch::x86_64::*;
    assert!(mat.len() >= 512 * 128);
    assert!(add.len() >= 512);
    let vp = vec.as_ptr();
    let mp = mat.as_ptr();
    let mut j = 0usize;
    while j < 512 {
        let mut a0 = _mm256_setzero_ps();
        let mut a1 = _mm256_setzero_ps();
        let mut a2 = _mm256_setzero_ps();
        let mut a3 = _mm256_setzero_ps();
        let mut a4 = _mm256_setzero_ps();
        let mut a5 = _mm256_setzero_ps();
        let mut a6 = _mm256_setzero_ps();
        let mut a7 = _mm256_setzero_ps();
        let m0 = unsafe { mp.add(j * 128) };
        let m1 = unsafe { mp.add((j + 1) * 128) };
        let m2 = unsafe { mp.add((j + 2) * 128) };
        let m3 = unsafe { mp.add((j + 3) * 128) };
        let m4 = unsafe { mp.add((j + 4) * 128) };
        let m5 = unsafe { mp.add((j + 5) * 128) };
        let m6 = unsafe { mp.add((j + 6) * 128) };
        let m7 = unsafe { mp.add((j + 7) * 128) };
        let mut c = 0usize;
        while c < 128 {
            let vv = unsafe { _mm256_loadu_ps(vp.add(c)) };
            a0 = _mm256_fmadd_ps(vv, unsafe { _mm256_loadu_ps(m0.add(c)) }, a0);
            a1 = _mm256_fmadd_ps(vv, unsafe { _mm256_loadu_ps(m1.add(c)) }, a1);
            a2 = _mm256_fmadd_ps(vv, unsafe { _mm256_loadu_ps(m2.add(c)) }, a2);
            a3 = _mm256_fmadd_ps(vv, unsafe { _mm256_loadu_ps(m3.add(c)) }, a3);
            a4 = _mm256_fmadd_ps(vv, unsafe { _mm256_loadu_ps(m4.add(c)) }, a4);
            a5 = _mm256_fmadd_ps(vv, unsafe { _mm256_loadu_ps(m5.add(c)) }, a5);
            a6 = _mm256_fmadd_ps(vv, unsafe { _mm256_loadu_ps(m6.add(c)) }, a6);
            a7 = _mm256_fmadd_ps(vv, unsafe { _mm256_loadu_ps(m7.add(c)) }, a7);
            c += 8;
        }
        out[j] = unsafe { hsum256_ps(a0) } + add[j];
        out[j + 1] = unsafe { hsum256_ps(a1) } + add[j + 1];
        out[j + 2] = unsafe { hsum256_ps(a2) } + add[j + 2];
        out[j + 3] = unsafe { hsum256_ps(a3) } + add[j + 3];
        out[j + 4] = unsafe { hsum256_ps(a4) } + add[j + 4];
        out[j + 5] = unsafe { hsum256_ps(a5) } + add[j + 5];
        out[j + 6] = unsafe { hsum256_ps(a6) } + add[j + 6];
        out[j + 7] = unsafe { hsum256_ps(a7) } + add[j + 7];
        j += 8;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn lstm_gates_avx2(
    features: &[f32; 128],
    hidden: &[f32; 128],
    lstm_in: &[f32],
    lstm_state: &[f32],
    lstm_bias: &[f32],
    gates: &mut [f32; 512],
) {
    use std::arch::x86_64::*;
    assert!(lstm_in.len() >= 512 * 128);
    assert!(lstm_state.len() >= 512 * 128);
    assert!(lstm_bias.len() >= 512);
    let fp = features.as_ptr();
    let hp = hidden.as_ptr();
    let ip = lstm_in.as_ptr();
    let sp = lstm_state.as_ptr();
    let mut j = 0usize;
    while j < 512 {
        let mut a0 = _mm256_setzero_ps();
        let mut a1 = _mm256_setzero_ps();
        let mut a2 = _mm256_setzero_ps();
        let mut a3 = _mm256_setzero_ps();
        let i0 = unsafe { ip.add(j * 128) };
        let i1 = unsafe { ip.add((j + 1) * 128) };
        let i2 = unsafe { ip.add((j + 2) * 128) };
        let i3 = unsafe { ip.add((j + 3) * 128) };
        let s0 = unsafe { sp.add(j * 128) };
        let s1 = unsafe { sp.add((j + 1) * 128) };
        let s2 = unsafe { sp.add((j + 2) * 128) };
        let s3 = unsafe { sp.add((j + 3) * 128) };
        let mut c = 0usize;
        while c < 128 {
            let fv = unsafe { _mm256_loadu_ps(fp.add(c)) };
            let hv = unsafe { _mm256_loadu_ps(hp.add(c)) };
            a0 = _mm256_fmadd_ps(fv, unsafe { _mm256_loadu_ps(i0.add(c)) }, a0);
            a0 = _mm256_fmadd_ps(hv, unsafe { _mm256_loadu_ps(s0.add(c)) }, a0);
            a1 = _mm256_fmadd_ps(fv, unsafe { _mm256_loadu_ps(i1.add(c)) }, a1);
            a1 = _mm256_fmadd_ps(hv, unsafe { _mm256_loadu_ps(s1.add(c)) }, a1);
            a2 = _mm256_fmadd_ps(fv, unsafe { _mm256_loadu_ps(i2.add(c)) }, a2);
            a2 = _mm256_fmadd_ps(hv, unsafe { _mm256_loadu_ps(s2.add(c)) }, a2);
            a3 = _mm256_fmadd_ps(fv, unsafe { _mm256_loadu_ps(i3.add(c)) }, a3);
            a3 = _mm256_fmadd_ps(hv, unsafe { _mm256_loadu_ps(s3.add(c)) }, a3);
            c += 8;
        }
        gates[j] = unsafe { hsum256_ps(a0) } + lstm_bias[j];
        gates[j + 1] = unsafe { hsum256_ps(a1) } + lstm_bias[j + 1];
        gates[j + 2] = unsafe { hsum256_ps(a2) } + lstm_bias[j + 2];
        gates[j + 3] = unsafe { hsum256_ps(a3) } + lstm_bias[j + 3];
        j += 4;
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

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Silero speech detector producing one label (`0` for speech, [`SILENCE`] otherwise) per 32 ms frame.
pub struct Vad {
    silero: Silero,
    rest: Vec<f32>,
}

impl Default for Vad {
    fn default() -> Self {
        Self::new()
    }
}

impl Vad {
    pub const WINDOW: usize = WINDOW;
    pub const FRAME_SECONDS: f64 = WINDOW as f64 / RATE as f64;

    pub fn new() -> Self {
        Self { silero: Silero::new(), rest: Vec::new() }
    }

    pub fn push_samples(&mut self, audio: &[f32]) -> Vec<i32> {
        self.rest.extend_from_slice(audio);
        let whole = self.rest.len() / WINDOW * WINDOW;
        let probs = self.silero.process(&self.rest[..whole]);
        self.rest.drain(..whole);
        probs.into_iter().map(|p| if p > SPEECH_THRESHOLD { 0 } else { SILENCE }).collect()
    }
}

impl Labeller for Vad {
    fn frame_seconds(&self) -> f64 {
        Self::FRAME_SECONDS
    }

    fn push(&mut self, audio: &[f32], _last: bool) -> Result<Vec<i32>> {
        Ok(self.push_samples(audio))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    fn hush(seconds: f64) -> Vec<f32> {
        let mut seed = 1u64;
        let n = (f64::from(RATE) * seconds) as usize;
        (0..n)
            .map(|_| {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let u1 = ((seed >> 11) as f64 / (1u64 << 53) as f64).max(1e-12);
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let u2 = (seed >> 11) as f64 / (1u64 << 53) as f64;
                ((-2.0 * u1.ln()).sqrt() * (2.0 * PI * u2).cos() * 0.002) as f32
            })
            .collect()
    }

    fn vowels(seconds: f64, pitch: f64) -> Vec<f32> {
        let n = (f64::from(RATE) * seconds) as usize;
        let formants = [(500.0, 1.0), (1500.0, 0.5), (2500.0, 0.25)];
        let loudness: Vec<f64> = (1..30)
            .map(|h| {
                let freq = h as f64 * pitch;
                formants.iter().map(|&(peak, level)| level * (-((freq - peak) / 150.0).powi(2)).exp()).sum()
            })
            .collect();
        (0..n)
            .map(|i| {
                let t = i as f64 / f64::from(RATE);
                let vibrato = t + 0.01 * (6.0 * PI * t).sin();
                let voice: f64 = loudness
                    .iter()
                    .enumerate()
                    .map(|(idx, &amp)| amp * (2.0 * PI * pitch * (idx + 1) as f64 * vibrato).sin())
                    .sum();
                let envelope = (8.0 * PI * t).sin().clamp(0.0, 1.0);
                (0.2 * envelope * voice) as f32
            })
            .collect()
    }

    fn synthetic_speech() -> Vec<f32> {
        let mut audio = Vec::new();
        audio.extend(hush(1.0));
        audio.extend(vowels(2.0, 120.0));
        audio.extend(hush(1.0));
        audio.extend(vowels(1.0, 210.0));
        let whole = audio.len() / WINDOW * WINDOW;
        audio.truncate(whole);
        audio
    }

    #[test]
    fn silero_separates_synthetic_speech_from_silence() {
        let sound = synthetic_speech();
        let probs = Silero::new().process(&sound);
        let min = probs.iter().copied().fold(f32::INFINITY, f32::min);
        let max = probs.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        assert!(min < 0.1, "expected quiet frames < 0.1, got {min}");
        assert!(max > 0.9, "expected speech frames > 0.9, got {max}");
    }

    #[test]
    fn it_hears_the_same_however_the_sound_is_cut_up() {
        let sound = synthetic_speech();
        let whole = Silero::new().process(&sound);

        let mut detector = Silero::new();
        let mut windows = Vec::new();
        for chunk in sound.chunks(WINDOW) {
            windows.extend(detector.process(chunk));
        }

        assert_eq!(windows.len(), whole.len());
        for (a, b) in windows.iter().zip(&whole) {
            assert!((a - b).abs() < 1e-5, "{a} != {b}");
        }
        assert!(Silero::new().process(&[]).is_empty());
    }

    #[test]
    fn vad_buffers_partial_windows_and_emits_speaker_zero_or_silence() {
        let sound = synthetic_speech();
        let mut vad = Vad::new();
        let mut labels = Vec::new();
        for chunk in sound.chunks(300) {
            labels.extend(vad.push(chunk, false).unwrap());
        }
        assert_eq!(labels.len(), sound.len() / WINDOW);
        assert!(labels.contains(&0));
        assert!(labels.contains(&SILENCE));
        assert!(labels.iter().all(|&l| l == 0 || l == SILENCE));
    }

    #[test]
    fn silero_avx2_matches_scalar_within_1e_5_and_keeps_identical_cuts() {
        let sound = synthetic_speech();
        let avx = Silero::new().process_with_simd(&sound, true);
        let scalar = Silero::new().process_with_simd(&sound, false);
        assert_eq!(avx.len(), scalar.len());
        let max_diff = avx.iter().zip(&scalar).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_diff < 1e-5, "Silero AVX2 vs scalar max diff {max_diff} >= 1e-5");
        let avx_speech: Vec<bool> = avx.iter().map(|&p| p >= 0.5).collect();
        let scalar_speech: Vec<bool> = scalar.iter().map(|&p| p >= 0.5).collect();
        assert_eq!(avx_speech, scalar_speech, "Silero speech/silence cuts diverged between AVX2 and scalar");
    }

    #[test]
    #[ignore = "requires SKRYB_SILERO_AUDIO and SKRYB_SILERO_REF generated by Python Silero"]
    fn silero_matches_python_reference_within_1e_3() {
        let audio_bytes = std::fs::read(std::env::var_os("SKRYB_SILERO_AUDIO").unwrap()).unwrap();
        let ref_bytes = std::fs::read(std::env::var_os("SKRYB_SILERO_REF").unwrap()).unwrap();
        let audio: Vec<f32> =
            audio_bytes.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
        let expected: Vec<f32> =
            ref_bytes.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
        let ours = Silero::new().process(&audio);
        assert_eq!(ours.len(), expected.len());
        let max_diff = ours.iter().zip(&expected).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        eprintln!("Silero Rust vs Python max abs diff across {} windows: {max_diff:.8}", ours.len());
        assert!(max_diff < 1e-3, "max abs diff {max_diff} >= 1e-3");
    }
}
