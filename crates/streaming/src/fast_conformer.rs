//! Cache-aware FastConformer encoder with causal dw-striding subsampling and [left, right] attention cache.

use std::sync::OnceLock;

use rayon::prelude::*;

use crate::error::{Result, StreamingError};

fn infer_pool() -> &'static rayon::ThreadPool {
    static POOL: OnceLock<rayon::ThreadPool> = OnceLock::new();
    POOL.get_or_init(|| {
        let threads = std::thread::available_parallelism().map_or(4, |n| n.get()).clamp(1, 8);
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .thread_name(|i| format!("skryb-stream-{i}"))
            .build()
            .expect("build streaming inference thread pool")
    })
}

/// Default Nemotron encoder hyperparameters.
pub const DEFAULT_N_MELS: usize = 128;
pub const DEFAULT_D_MODEL: usize = 1024;
pub const DEFAULT_N_LAYERS: usize = 24;
pub const DEFAULT_N_HEADS: usize = 8;
pub const DEFAULT_D_FF: usize = 4096;
pub const DEFAULT_CONV_KERNEL: usize = 9;
pub const DEFAULT_SUBSAMPLING_CHANNELS: usize = 256;
pub const DEFAULT_ATT_LEFT: usize = 70;
pub const DEFAULT_ATT_RIGHT: usize = 13;

const SUBSAMPLE_STEPS: usize = 3;
const SUBSAMPLE_PAD_LEFT: usize = 2;
const SUBSAMPLE_PAD_RIGHT: usize = 1;
const LAYER_NORM_EPS: f32 = 1e-5;
const PARALLEL_MATMUL_WORK: usize = 65_536;

/// Structural configuration for `FastConformerEncoder`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FastConformerConfig {
    pub n_mels: usize,
    pub d_model: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub d_ff: usize,
    pub conv_kernel: usize,
    pub subsampling_channels: usize,
    pub att_left: usize,
    pub att_right: usize,
}

impl Default for FastConformerConfig {
    fn default() -> Self {
        Self {
            n_mels: DEFAULT_N_MELS,
            d_model: DEFAULT_D_MODEL,
            n_layers: DEFAULT_N_LAYERS,
            n_heads: DEFAULT_N_HEADS,
            d_ff: DEFAULT_D_FF,
            conv_kernel: DEFAULT_CONV_KERNEL,
            subsampling_channels: DEFAULT_SUBSAMPLING_CHANNELS,
            att_left: DEFAULT_ATT_LEFT,
            att_right: DEFAULT_ATT_RIGHT,
        }
    }
}

impl FastConformerConfig {
    /// Width of one streaming attention chunk (`att_right + 1`).
    pub const fn chunk_frames(&self) -> usize {
        self.att_right + 1
    }

    /// Dimension per attention head (`d_model / n_heads`).
    pub const fn head_dim(&self) -> usize {
        self.d_model / self.n_heads
    }

    /// Frequency dimension after three causal stride-2 convolutions.
    pub const fn subsampled_freq(&self) -> usize {
        causal_subsample_len(self.n_mels)
    }

    /// Causal depthwise convolution cache length (`conv_kernel - 1`).
    pub const fn conv_cache_len(&self) -> usize {
        self.conv_kernel.saturating_sub(1)
    }
}

/// Computes length after three causal stride-2 convolutions (`floor(L/2) + 1` per step).
pub const fn causal_subsample_len(mut len: usize) -> usize {
    if len == 0 {
        return 0;
    }
    let mut step = 0;
    while step < SUBSAMPLE_STEPS {
        len = len / 2 + 1;
        step += 1;
    }
    len
}

/// Builds NeMo `chunked_limited` boolean attention mask `[n_frames, n_frames]` where `true` masks out a key.
pub fn chunked_limited_mask(n_frames: usize, left: usize, chunk_size: usize) -> Vec<bool> {
    let chunk_size = chunk_size.max(1);
    let mut mask = vec![false; n_frames * n_frames];
    for i in 0..n_frames {
        let chunk = i / chunk_size;
        let right_bound = (chunk + 1) * chunk_size - 1;
        let left_bound = (chunk * chunk_size) as isize - left as isize;
        let row = &mut mask[i * n_frames..(i + 1) * n_frames];
        for (j, cell) in row.iter_mut().enumerate() {
            let ji = j as isize;
            *cell = ji < left_bound || j > right_bound;
        }
    }
    mask
}

/// Dense linear projection `y = x @ W^T + b` with row-major weight `[out_dim, in_dim]`.
#[derive(Debug, Clone)]
pub struct Linear {
    pub in_dim: usize,
    pub out_dim: usize,
    pub weight: Vec<f32>,
    pub bias: Option<Vec<f32>>,
}

impl Linear {
    /// Creates a linear projection after validating weight and optional bias dimensions.
    pub fn new(in_dim: usize, out_dim: usize, weight: Vec<f32>, bias: Option<Vec<f32>>) -> Result<Self> {
        let expected = out_dim
            .checked_mul(in_dim)
            .ok_or_else(|| StreamingError::Model(format!("linear weight shape [{out_dim}, {in_dim}] overflow")))?;
        if weight.len() != expected {
            return Err(StreamingError::Model(format!(
                "linear weight size {} does not match [{out_dim}, {in_dim}]",
                weight.len()
            )));
        }
        if let Some(b) = &bias
            && b.len() != out_dim
        {
            return Err(StreamingError::Model(format!("linear bias size {} does not match [{out_dim}]", b.len())));
        }
        Ok(Self { in_dim, out_dim, weight, bias })
    }

    /// Projects `rows` input vectors `[rows, in_dim]` into `out` (`[rows, out_dim]`).
    pub fn forward_into(&self, x: &[f32], rows: usize, out: &mut [f32]) {
        assert_eq!(x.len(), rows.checked_mul(self.in_dim).expect("input matrix dimensions overflow"));
        assert_eq!(out.len(), rows.checked_mul(self.out_dim).expect("output matrix dimensions overflow"));
        assert_eq!(
            self.weight.len(),
            self.out_dim.checked_mul(self.in_dim).expect("linear weight dimensions overflow")
        );
        if let Some(b) = &self.bias {
            assert_eq!(b.len(), self.out_dim);
        }
        let in_dim = self.in_dim;
        let out_dim = self.out_dim;
        let weight = &self.weight;
        let bias = self.bias.as_deref();
        let work = rows.saturating_mul(out_dim).saturating_mul(in_dim);

        #[cfg(target_arch = "x86_64")]
        let use_avx2 = std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma");
        #[cfg(not(target_arch = "x86_64"))]
        let use_avx2 = false;

        #[cfg(target_arch = "x86_64")]
        if use_avx2 && rows >= 2 && work >= PARALLEL_MATMUL_WORK && out_dim >= 64 {
            // Parallelize over output-channel tiles so each worker streams each weight row once across all `rows`.
            const OUT_TILE: usize = 64;
            let n_tiles = out_dim.div_ceil(OUT_TILE);
            let tile_outputs: Vec<Vec<f32>> = infer_pool().install(|| {
                (0..n_tiles)
                    .into_par_iter()
                    .map(|tile_idx| {
                        let o0 = tile_idx * OUT_TILE;
                        let o_len = (out_dim - o0).min(OUT_TILE);
                        let mut local = vec![0.0f32; rows * o_len];
                        // SAFETY: runtime detection confirmed AVX2 + FMA and release asserts validated slice sizes.
                        unsafe {
                            gemm_tile_avx2(x, rows, in_dim, weight, bias, o0, o_len, &mut local);
                        }
                        local
                    })
                    .collect()
            });
            for (tile_idx, local) in tile_outputs.iter().enumerate() {
                let o0 = tile_idx * OUT_TILE;
                let o_len = (out_dim - o0).min(OUT_TILE);
                for r in 0..rows {
                    out[r * out_dim + o0..r * out_dim + o0 + o_len].copy_from_slice(&local[r * o_len..(r + 1) * o_len]);
                }
            }
            return;
        }

        if work >= PARALLEL_MATMUL_WORK && rows > 1 {
            infer_pool().install(|| {
                out.par_chunks_exact_mut(out_dim).enumerate().for_each(|(r, dst)| {
                    let row_x = &x[r * in_dim..(r + 1) * in_dim];
                    matvec_rows_tiled(row_x, weight, bias, dst, in_dim, out_dim, use_avx2);
                });
            });
        } else if work >= PARALLEL_MATMUL_WORK && out_dim >= 128 {
            const BLOCK: usize = 64;
            let row_x = &x[..in_dim];
            infer_pool().install(|| {
                out.par_chunks_mut(BLOCK).enumerate().for_each(|(blk, dst)| {
                    let o0 = blk * BLOCK;
                    let o_len = dst.len();
                    let w_slice = &weight[o0 * in_dim..(o0 + o_len) * in_dim];
                    let b_slice = bias.map(|b| &b[o0..o0 + o_len]);
                    matvec_rows_tiled(row_x, w_slice, b_slice, dst, in_dim, o_len, use_avx2);
                });
            });
        } else {
            for r in 0..rows {
                let row_x = &x[r * in_dim..(r + 1) * in_dim];
                let dst = &mut out[r * out_dim..(r + 1) * out_dim];
                matvec_rows_tiled(row_x, weight, bias, dst, in_dim, out_dim, use_avx2);
            }
        }
    }

    /// Projects `rows` input vectors into a newly allocated buffer.
    pub fn forward(&self, x: &[f32], rows: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; rows * self.out_dim];
        self.forward_into(x, rows, &mut out);
        out
    }

    /// Projects a single vector `[in_dim]` into `out` (`[out_dim]`).
    pub fn forward_vec(&self, x: &[f32], out: &mut [f32]) {
        self.forward_into(x, 1, out);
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
#[allow(clippy::too_many_arguments)]
unsafe fn gemm_tile_avx2(
    x: &[f32],
    rows: usize,
    in_dim: usize,
    weight: &[f32],
    bias: Option<&[f32]>,
    o0: usize,
    o_len: usize,
    local: &mut [f32],
) {
    use std::arch::x86_64::*;
    assert!(x.len() >= rows.checked_mul(in_dim).expect("x dimensions overflow"));
    assert!(
        weight.len() >= o0.checked_add(o_len).and_then(|v| v.checked_mul(in_dim)).expect("weight dimensions overflow")
    );
    assert!(local.len() >= rows.checked_mul(o_len).expect("local dimensions overflow"));
    if let Some(b) = bias {
        assert!(b.len() >= o0.checked_add(o_len).expect("bias dimensions overflow"));
    }
    let xp = x.as_ptr();
    let wp = weight.as_ptr();

    // Compute 4 input rows x 3 output columns (12 YMM accumulators) to reuse every loaded weight vector 4x.
    let mut o_rel = 0usize;
    while o_rel + 3 <= o_len {
        let w0 = unsafe { wp.add((o0 + o_rel) * in_dim) };
        let w1 = unsafe { wp.add((o0 + o_rel + 1) * in_dim) };
        let w2 = unsafe { wp.add((o0 + o_rel + 2) * in_dim) };
        let b0 = bias.map_or(0.0, |b| b[o0 + o_rel]);
        let b1 = bias.map_or(0.0, |b| b[o0 + o_rel + 1]);
        let b2 = bias.map_or(0.0, |b| b[o0 + o_rel + 2]);

        let mut r = 0usize;
        while r + 4 <= rows {
            let x0 = unsafe { xp.add(r * in_dim) };
            let x1 = unsafe { xp.add((r + 1) * in_dim) };
            let x2 = unsafe { xp.add((r + 2) * in_dim) };
            let x3 = unsafe { xp.add((r + 3) * in_dim) };

            let mut c00 = _mm256_setzero_ps();
            let mut c01 = _mm256_setzero_ps();
            let mut c02 = _mm256_setzero_ps();
            let mut c10 = _mm256_setzero_ps();
            let mut c11 = _mm256_setzero_ps();
            let mut c12 = _mm256_setzero_ps();
            let mut c20 = _mm256_setzero_ps();
            let mut c21 = _mm256_setzero_ps();
            let mut c22 = _mm256_setzero_ps();
            let mut c30 = _mm256_setzero_ps();
            let mut c31 = _mm256_setzero_ps();
            let mut c32 = _mm256_setzero_ps();

            let mut k = 0usize;
            while k + 8 <= in_dim {
                let wv0 = unsafe { _mm256_loadu_ps(w0.add(k)) };
                let wv1 = unsafe { _mm256_loadu_ps(w1.add(k)) };
                let wv2 = unsafe { _mm256_loadu_ps(w2.add(k)) };

                let xv0 = unsafe { _mm256_loadu_ps(x0.add(k)) };
                c00 = _mm256_fmadd_ps(xv0, wv0, c00);
                c01 = _mm256_fmadd_ps(xv0, wv1, c01);
                c02 = _mm256_fmadd_ps(xv0, wv2, c02);

                let xv1 = unsafe { _mm256_loadu_ps(x1.add(k)) };
                c10 = _mm256_fmadd_ps(xv1, wv0, c10);
                c11 = _mm256_fmadd_ps(xv1, wv1, c11);
                c12 = _mm256_fmadd_ps(xv1, wv2, c12);

                let xv2 = unsafe { _mm256_loadu_ps(x2.add(k)) };
                c20 = _mm256_fmadd_ps(xv2, wv0, c20);
                c21 = _mm256_fmadd_ps(xv2, wv1, c21);
                c22 = _mm256_fmadd_ps(xv2, wv2, c22);

                let xv3 = unsafe { _mm256_loadu_ps(x3.add(k)) };
                c30 = _mm256_fmadd_ps(xv3, wv0, c30);
                c31 = _mm256_fmadd_ps(xv3, wv1, c31);
                c32 = _mm256_fmadd_ps(xv3, wv2, c32);
                k += 8;
            }
            let mut s00 = unsafe { hsum256_ps(c00) } + b0;
            let mut s01 = unsafe { hsum256_ps(c01) } + b1;
            let mut s02 = unsafe { hsum256_ps(c02) } + b2;
            let mut s10 = unsafe { hsum256_ps(c10) } + b0;
            let mut s11 = unsafe { hsum256_ps(c11) } + b1;
            let mut s12 = unsafe { hsum256_ps(c12) } + b2;
            let mut s20 = unsafe { hsum256_ps(c20) } + b0;
            let mut s21 = unsafe { hsum256_ps(c21) } + b1;
            let mut s22 = unsafe { hsum256_ps(c22) } + b2;
            let mut s30 = unsafe { hsum256_ps(c30) } + b0;
            let mut s31 = unsafe { hsum256_ps(c31) } + b1;
            let mut s32 = unsafe { hsum256_ps(c32) } + b2;
            while k < in_dim {
                let w0k = unsafe { *w0.add(k) };
                let w1k = unsafe { *w1.add(k) };
                let w2k = unsafe { *w2.add(k) };
                let a0 = unsafe { *x0.add(k) };
                let a1 = unsafe { *x1.add(k) };
                let a2 = unsafe { *x2.add(k) };
                let a3 = unsafe { *x3.add(k) };
                s00 += a0 * w0k;
                s01 += a0 * w1k;
                s02 += a0 * w2k;
                s10 += a1 * w0k;
                s11 += a1 * w1k;
                s12 += a1 * w2k;
                s20 += a2 * w0k;
                s21 += a2 * w1k;
                s22 += a2 * w2k;
                s30 += a3 * w0k;
                s31 += a3 * w1k;
                s32 += a3 * w2k;
                k += 1;
            }
            local[r * o_len + o_rel] = s00;
            local[r * o_len + o_rel + 1] = s01;
            local[r * o_len + o_rel + 2] = s02;
            local[(r + 1) * o_len + o_rel] = s10;
            local[(r + 1) * o_len + o_rel + 1] = s11;
            local[(r + 1) * o_len + o_rel + 2] = s12;
            local[(r + 2) * o_len + o_rel] = s20;
            local[(r + 2) * o_len + o_rel + 1] = s21;
            local[(r + 2) * o_len + o_rel + 2] = s22;
            local[(r + 3) * o_len + o_rel] = s30;
            local[(r + 3) * o_len + o_rel + 1] = s31;
            local[(r + 3) * o_len + o_rel + 2] = s32;
            r += 4;
        }
        while r < rows {
            let x0 = unsafe { xp.add(r * in_dim) };
            let mut c0 = _mm256_setzero_ps();
            let mut c1 = _mm256_setzero_ps();
            let mut c2 = _mm256_setzero_ps();
            let mut k = 0usize;
            while k + 8 <= in_dim {
                let xv = unsafe { _mm256_loadu_ps(x0.add(k)) };
                c0 = _mm256_fmadd_ps(xv, unsafe { _mm256_loadu_ps(w0.add(k)) }, c0);
                c1 = _mm256_fmadd_ps(xv, unsafe { _mm256_loadu_ps(w1.add(k)) }, c1);
                c2 = _mm256_fmadd_ps(xv, unsafe { _mm256_loadu_ps(w2.add(k)) }, c2);
                k += 8;
            }
            let mut s0 = unsafe { hsum256_ps(c0) } + b0;
            let mut s1 = unsafe { hsum256_ps(c1) } + b1;
            let mut s2 = unsafe { hsum256_ps(c2) } + b2;
            while k < in_dim {
                let a = unsafe { *x0.add(k) };
                s0 += a * unsafe { *w0.add(k) };
                s1 += a * unsafe { *w1.add(k) };
                s2 += a * unsafe { *w2.add(k) };
                k += 1;
            }
            local[r * o_len + o_rel] = s0;
            local[r * o_len + o_rel + 1] = s1;
            local[r * o_len + o_rel + 2] = s2;
            r += 1;
        }
        o_rel += 3;
    }

    while o_rel < o_len {
        let w = &weight[(o0 + o_rel) * in_dim..(o0 + o_rel + 1) * in_dim];
        let b = bias.map_or(0.0, |bs| bs[o0 + o_rel]);
        for r in 0..rows {
            let row_x = &x[r * in_dim..(r + 1) * in_dim];
            local[r * o_len + o_rel] = unsafe { dot_f32_avx2(row_x, w) } + b;
        }
        o_rel += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn matvec_rows_tiled_avx2(
    row_x: &[f32],
    weight: &[f32],
    bias: Option<&[f32]>,
    dst: &mut [f32],
    in_dim: usize,
    out_dim: usize,
) {
    use std::arch::x86_64::*;
    assert!(row_x.len() >= in_dim);
    assert!(weight.len() >= out_dim.checked_mul(in_dim).expect("weight dimensions overflow"));
    assert!(dst.len() >= out_dim);
    if let Some(b) = bias {
        assert!(b.len() >= out_dim);
    }
    let xp = row_x.as_ptr();
    let wp = weight.as_ptr();
    let mut o = 0usize;
    while o + 4 <= out_dim {
        let w0 = unsafe { wp.add(o * in_dim) };
        let w1 = unsafe { wp.add((o + 1) * in_dim) };
        let w2 = unsafe { wp.add((o + 2) * in_dim) };
        let w3 = unsafe { wp.add((o + 3) * in_dim) };
        let mut a0 = _mm256_setzero_ps();
        let mut a1 = _mm256_setzero_ps();
        let mut a2 = _mm256_setzero_ps();
        let mut a3 = _mm256_setzero_ps();
        let mut k = 0usize;
        while k + 8 <= in_dim {
            let xv = unsafe { _mm256_loadu_ps(xp.add(k)) };
            a0 = _mm256_fmadd_ps(xv, unsafe { _mm256_loadu_ps(w0.add(k)) }, a0);
            a1 = _mm256_fmadd_ps(xv, unsafe { _mm256_loadu_ps(w1.add(k)) }, a1);
            a2 = _mm256_fmadd_ps(xv, unsafe { _mm256_loadu_ps(w2.add(k)) }, a2);
            a3 = _mm256_fmadd_ps(xv, unsafe { _mm256_loadu_ps(w3.add(k)) }, a3);
            k += 8;
        }
        let (mut s0, mut s1, mut s2, mut s3) = match bias {
            Some(b) => (b[o], b[o + 1], b[o + 2], b[o + 3]),
            None => (0.0, 0.0, 0.0, 0.0),
        };
        s0 += unsafe { hsum256_ps(a0) };
        s1 += unsafe { hsum256_ps(a1) };
        s2 += unsafe { hsum256_ps(a2) };
        s3 += unsafe { hsum256_ps(a3) };
        while k < in_dim {
            let xv = row_x[k];
            s0 += xv * unsafe { *w0.add(k) };
            s1 += xv * unsafe { *w1.add(k) };
            s2 += xv * unsafe { *w2.add(k) };
            s3 += xv * unsafe { *w3.add(k) };
            k += 1;
        }
        dst[o] = s0;
        dst[o + 1] = s1;
        dst[o + 2] = s2;
        dst[o + 3] = s3;
        o += 4;
    }
    while o < out_dim {
        let w = &weight[o * in_dim..(o + 1) * in_dim];
        let b = bias.map_or(0.0, |bs| bs[o]);
        dst[o] = unsafe { dot_f32_avx2(row_x, w) } + b;
        o += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_f32_avx2(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let n = a.len().min(b.len());
    let ap = a.as_ptr();
    let bp = b.as_ptr();
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 16 <= n {
        acc0 = _mm256_fmadd_ps(unsafe { _mm256_loadu_ps(ap.add(i)) }, unsafe { _mm256_loadu_ps(bp.add(i)) }, acc0);
        acc1 =
            _mm256_fmadd_ps(unsafe { _mm256_loadu_ps(ap.add(i + 8)) }, unsafe { _mm256_loadu_ps(bp.add(i + 8)) }, acc1);
        i += 16;
    }
    while i + 8 <= n {
        acc0 = _mm256_fmadd_ps(unsafe { _mm256_loadu_ps(ap.add(i)) }, unsafe { _mm256_loadu_ps(bp.add(i)) }, acc0);
        i += 8;
    }
    let mut sum = unsafe { hsum256_ps(_mm256_add_ps(acc0, acc1)) };
    while i < n {
        sum += a[i] * b[i];
        i += 1;
    }
    sum
}

fn matvec_rows_tiled(
    row_x: &[f32],
    weight: &[f32],
    bias: Option<&[f32]>,
    dst: &mut [f32],
    in_dim: usize,
    out_dim: usize,
    use_avx2: bool,
) {
    #[cfg(target_arch = "x86_64")]
    if use_avx2 {
        // SAFETY: runtime detection confirmed AVX2 + FMA.
        unsafe { matvec_rows_tiled_avx2(row_x, weight, bias, dst, in_dim, out_dim) };
        return;
    }
    let _ = use_avx2;
    let mut o = 0;
    while o + 4 <= out_dim {
        let w0 = &weight[o * in_dim..(o + 1) * in_dim];
        let w1 = &weight[(o + 1) * in_dim..(o + 2) * in_dim];
        let w2 = &weight[(o + 2) * in_dim..(o + 3) * in_dim];
        let w3 = &weight[(o + 3) * in_dim..(o + 4) * in_dim];
        let (mut s0, mut s1, mut s2, mut s3) = match bias {
            Some(b) => (b[o], b[o + 1], b[o + 2], b[o + 3]),
            None => (0.0, 0.0, 0.0, 0.0),
        };
        let mut k = 0;
        while k + 4 <= in_dim {
            let x0 = row_x[k];
            let x1 = row_x[k + 1];
            let x2 = row_x[k + 2];
            let x3 = row_x[k + 3];
            s0 += x0 * w0[k] + x1 * w0[k + 1] + x2 * w0[k + 2] + x3 * w0[k + 3];
            s1 += x0 * w1[k] + x1 * w1[k + 1] + x2 * w1[k + 2] + x3 * w1[k + 3];
            s2 += x0 * w2[k] + x1 * w2[k + 1] + x2 * w2[k + 2] + x3 * w2[k + 3];
            s3 += x0 * w3[k] + x1 * w3[k + 1] + x2 * w3[k + 2] + x3 * w3[k + 3];
            k += 4;
        }
        while k < in_dim {
            let xv = row_x[k];
            s0 += xv * w0[k];
            s1 += xv * w1[k];
            s2 += xv * w2[k];
            s3 += xv * w3[k];
            k += 1;
        }
        dst[o] = s0;
        dst[o + 1] = s1;
        dst[o + 2] = s2;
        dst[o + 3] = s3;
        o += 4;
    }
    while o < out_dim {
        let w = &weight[o * in_dim..(o + 1) * in_dim];
        let b = bias.map_or(0.0, |bs| bs[o]);
        dst[o] = dot_f32(row_x, w) + b;
        o += 1;
    }
}

#[inline]
pub(crate) fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
        // SAFETY: runtime detection confirmed AVX2 + FMA.
        return unsafe { dot_f32_avx2(a, b) };
    }
    let n = a.len();
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    let mut i = 0;
    while i + 4 <= n {
        s0 += a[i] * b[i];
        s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2];
        s3 += a[i + 3] * b[i + 3];
        i += 4;
    }
    let mut sum = (s0 + s1) + (s2 + s3);
    while i < n {
        sum += a[i] * b[i];
        i += 1;
    }
    sum
}

/// Affine LayerNorm operating over the trailing feature dimension.
#[derive(Debug, Clone)]
pub struct LayerNorm {
    pub weight: Vec<f32>,
    pub bias: Vec<f32>,
    pub eps: f32,
}

impl LayerNorm {
    /// Creates a LayerNorm with standard epsilon `1e-5`.
    pub fn new(weight: Vec<f32>, bias: Vec<f32>) -> Result<Self> {
        if weight.len() != bias.len() {
            return Err(StreamingError::Model(format!(
                "layer_norm weight ({}) and bias ({}) length mismatch",
                weight.len(),
                bias.len()
            )));
        }
        Ok(Self { weight, bias, eps: LAYER_NORM_EPS })
    }

    /// Normalizes each row of `x` (`[rows, dim]`) into `out`.
    pub fn forward_into(&self, x: &[f32], rows: usize, out: &mut [f32]) {
        let dim = self.weight.len();
        debug_assert_eq!(x.len(), rows * dim);
        debug_assert_eq!(out.len(), rows * dim);
        let inv_dim = 1.0 / dim as f32;
        for r in 0..rows {
            let src = &x[r * dim..(r + 1) * dim];
            let dst = &mut out[r * dim..(r + 1) * dim];
            let mean: f32 = src.iter().copied().sum::<f32>() * inv_dim;
            let var: f32 = src
                .iter()
                .map(|&v| {
                    let d = v - mean;
                    d * d
                })
                .sum::<f32>()
                * inv_dim;
            let inv_std = 1.0 / (var + self.eps).sqrt();
            for i in 0..dim {
                dst[i] = (src[i] - mean) * inv_std * self.weight[i] + self.bias[i];
            }
        }
    }

    /// Normalizes `x` in place across all rows.
    pub fn forward_in_place(&self, x: &mut [f32], rows: usize) {
        let dim = self.weight.len();
        debug_assert_eq!(x.len(), rows * dim);
        let inv_dim = 1.0 / dim as f32;
        for r in 0..rows {
            let row = &mut x[r * dim..(r + 1) * dim];
            let mean: f32 = row.iter().copied().sum::<f32>() * inv_dim;
            let var: f32 = row
                .iter()
                .map(|&v| {
                    let d = v - mean;
                    d * d
                })
                .sum::<f32>()
                * inv_dim;
            let inv_std = 1.0 / (var + self.eps).sqrt();
            for (i, slot) in row.iter_mut().enumerate() {
                *slot = (*slot - mean) * inv_std * self.weight[i] + self.bias[i];
            }
        }
    }
}

/// Convolution module normalization: LayerNorm (Nemotron default) or eval-mode fused BatchNorm1d.
#[derive(Debug, Clone)]
pub enum ConvNorm {
    LayerNorm(LayerNorm),
    FusedBatchNorm { scale: Vec<f32>, shift: Vec<f32> },
}

impl ConvNorm {
    /// Constructs eval-mode fused BatchNorm1d from trained parameters and running statistics.
    pub fn fused_batch_norm(
        weight: &[f32],
        bias: &[f32],
        running_mean: &[f32],
        running_var: &[f32],
        eps: f32,
    ) -> Result<Self> {
        let n = weight.len();
        if bias.len() != n || running_mean.len() != n || running_var.len() != n {
            return Err(StreamingError::Model("batch_norm parameter length mismatch".to_owned()));
        }
        let mut scale = Vec::with_capacity(n);
        let mut shift = Vec::with_capacity(n);
        for i in 0..n {
            let s = weight[i] / (running_var[i] + eps).sqrt();
            scale.push(s);
            shift.push(bias[i] - running_mean[i] * s);
        }
        Ok(Self::FusedBatchNorm { scale, shift })
    }

    fn apply_in_place(&self, x: &mut [f32], rows: usize) {
        match self {
            Self::LayerNorm(ln) => ln.forward_in_place(x, rows),
            Self::FusedBatchNorm { scale, shift } => {
                let dim = scale.len();
                for r in 0..rows {
                    let row = &mut x[r * dim..(r + 1) * dim];
                    for i in 0..dim {
                        row[i] = row[i] * scale[i] + shift[i];
                    }
                }
            }
        }
    }
}

/// 8x causal depthwise-separable Conv2d subsampling (`128 -> 65 -> 33 -> 17`).
#[derive(Debug, Clone)]
pub struct CausalConvSubsampling {
    pub channels: usize,
    pub n_mels: usize,
    pub d_model: usize,
    /// `[channels, 9]` (conv.0: 1 -> channels, k=3, s=2).
    pub conv0_weight: Vec<f32>,
    pub conv0_bias: Vec<f32>,
    /// `[channels, 9]` (conv.2: depthwise k=3, s=2).
    pub dw1_weight: Vec<f32>,
    pub dw1_bias: Vec<f32>,
    /// `[channels, channels]` (conv.3: pointwise k=1).
    pub pw1: Linear,
    /// `[channels, 9]` (conv.5: depthwise k=3, s=2).
    pub dw2_weight: Vec<f32>,
    pub dw2_bias: Vec<f32>,
    /// `[channels, channels]` (conv.6: pointwise k=1).
    pub pw2: Linear,
    /// `[d_model, channels * subsampled_freq]`.
    pub out: Linear,
}

impl CausalConvSubsampling {
    /// Runs causal 8x subsampling on time-major mel frames `[t_in, n_mels]` -> `[t_out, d_model]`.
    pub fn forward(&self, mel: &[f32], t_in: usize) -> (Vec<f32>, usize) {
        if t_in == 0 {
            return (Vec::new(), 0);
        }
        let c = self.channels;
        let f0 = self.n_mels;
        let t1 = t_in / 2 + 1;
        let f1 = f0 / 2 + 1;
        let t2 = t1 / 2 + 1;
        let f2 = f1 / 2 + 1;
        let t3 = t2 / 2 + 1;
        let f3 = f2 / 2 + 1;

        // Stage 0: Conv2d(1 -> C, k=3, s=2, pad=(left=2, right=1)) + ReLU, stored as [t, f, c].
        let mut s1 = vec![0.0f32; t1 * f1 * c];
        infer_pool().install(|| {
            s1.par_chunks_exact_mut(f1 * c).enumerate().for_each(|(ot, row_t)| {
                for of in 0..f1 {
                    let dst = &mut row_t[of * c..(of + 1) * c];
                    dst.copy_from_slice(&self.conv0_bias);
                    for kt in 0..3 {
                        let it = (ot * 2 + kt) as isize - SUBSAMPLE_PAD_LEFT as isize;
                        if it < 0 || it >= t_in as isize {
                            continue;
                        }
                        let mel_row = &mel[it as usize * f0..(it as usize + 1) * f0];
                        for kf in 0..3 {
                            let inf = (of * 2 + kf) as isize - SUBSAMPLE_PAD_LEFT as isize;
                            if inf < 0 || inf >= f0 as isize {
                                continue;
                            }
                            let xv = mel_row[inf as usize];
                            let k_idx = kt * 3 + kf;
                            for (ch, slot) in dst.iter_mut().enumerate() {
                                *slot += xv * self.conv0_weight[ch * 9 + k_idx];
                            }
                        }
                    }
                    for v in dst.iter_mut() {
                        *v = v.max(0.0);
                    }
                }
            });
        });

        // Stage 1: causal DW2d(C, k=3, s=2) + PW(C -> C) + ReLU.
        let d1 = depthwise_conv2d_causal(&s1, t1, f1, c, &self.dw1_weight, &self.dw1_bias);
        let mut s2 = vec![0.0f32; t2 * f2 * c];
        self.pw1.forward_into(&d1, t2 * f2, &mut s2);
        for v in &mut s2 {
            *v = v.max(0.0);
        }

        // Stage 2: causal DW2d(C, k=3, s=2) + PW(C -> C) + ReLU.
        let d2 = depthwise_conv2d_causal(&s2, t2, f2, c, &self.dw2_weight, &self.dw2_bias);
        let mut s3 = vec![0.0f32; t3 * f3 * c];
        self.pw2.forward_into(&d2, t3 * f3, &mut s3);
        for v in &mut s3 {
            *v = v.max(0.0);
        }

        // Reorder [t, f, c] -> [t, c, f] matching PyTorch transpose(1,2).reshape(B, T, C*F).
        let flat_dim = c * f3;
        let mut flattened = vec![0.0f32; t3 * flat_dim];
        for t in 0..t3 {
            let src_t = &s3[t * f3 * c..(t + 1) * f3 * c];
            let dst_t = &mut flattened[t * flat_dim..(t + 1) * flat_dim];
            for ch in 0..c {
                for f in 0..f3 {
                    dst_t[ch * f3 + f] = src_t[f * c + ch];
                }
            }
        }

        let out = self.out.forward(&flattened, t3);
        debug_assert_eq!(SUBSAMPLE_PAD_RIGHT, 1);
        (out, t3)
    }
}

fn depthwise_conv2d_causal(
    input: &[f32],
    t_in: usize,
    f_in: usize,
    channels: usize,
    weight: &[f32],
    bias: &[f32],
) -> Vec<f32> {
    let t_out = t_in / 2 + 1;
    let f_out = f_in / 2 + 1;
    let mut out = vec![0.0f32; t_out * f_out * channels];
    infer_pool().install(|| {
        out.par_chunks_exact_mut(f_out * channels).enumerate().for_each(|(ot, row_t)| {
            for of in 0..f_out {
                let dst = &mut row_t[of * channels..(of + 1) * channels];
                dst.copy_from_slice(bias);
                for kt in 0..3 {
                    let it = (ot * 2 + kt) as isize - SUBSAMPLE_PAD_LEFT as isize;
                    if it < 0 || it >= t_in as isize {
                        continue;
                    }
                    let t_base = it as usize * f_in * channels;
                    for kf in 0..3 {
                        let inf = (of * 2 + kf) as isize - SUBSAMPLE_PAD_LEFT as isize;
                        if inf < 0 || inf >= f_in as isize {
                            continue;
                        }
                        let src = &input[t_base + inf as usize * channels..t_base + (inf as usize + 1) * channels];
                        let k_idx = kt * 3 + kf;
                        for ch in 0..channels {
                            dst[ch] += src[ch] * weight[ch * 9 + k_idx];
                        }
                    }
                }
            }
        });
    });
    out
}

/// Macaron feed-forward block `linear1 -> SiLU -> linear2`.
#[derive(Debug, Clone)]
pub struct ConformerFeedForward {
    pub linear1: Linear,
    pub linear2: Linear,
}

impl ConformerFeedForward {
    fn forward_add_scaled(&self, x: &[f32], rows: usize, scale: f32, target: &mut [f32], scratch: &mut Vec<f32>) {
        let d_ff = self.linear1.out_dim;
        let d_model = self.linear2.out_dim;
        scratch.resize(rows * d_ff, 0.0);
        self.linear1.forward_into(x, rows, &mut scratch[..rows * d_ff]);
        for v in &mut scratch[..rows * d_ff] {
            *v = silu(*v);
        }
        let mut proj = vec![0.0f32; rows * d_model];
        self.linear2.forward_into(&scratch[..rows * d_ff], rows, &mut proj);
        for (dst, &val) in target.iter_mut().zip(proj.iter()) {
            *dst += scale * val;
        }
    }
}

/// Relative sinusoidal positional encoder matching NeMo `RelPositionalEncoding` (`xscaling=False`).
pub fn sinusoidal_relative_positions(d_model: usize, distances: &[isize]) -> Vec<f32> {
    let half = d_model / 2;
    let div_terms: Vec<f64> =
        (0..half).map(|k| (-(2.0 * k as f64) * 10_000.0f64.ln() / d_model as f64).exp()).collect();
    let mut pe = vec![0.0f32; distances.len() * d_model];
    for (idx, &dist) in distances.iter().enumerate() {
        let row = &mut pe[idx * d_model..(idx + 1) * d_model];
        let d = dist as f64;
        for (k, &rate) in div_terms.iter().enumerate() {
            let angle = d * rate;
            row[2 * k] = angle.sin() as f32;
            row[2 * k + 1] = angle.cos() as f32;
        }
    }
    pe
}

/// Relative-position multi-head attention with precomputed streaming relative projections.
#[derive(Debug, Clone)]
pub struct RelPositionMha {
    pub d_model: usize,
    pub n_heads: usize,
    pub head_dim: usize,
    pub linear_q: Linear,
    pub linear_k: Linear,
    pub linear_v: Linear,
    pub linear_pos: Linear,
    pub pos_bias_u: Vec<f32>,
    pub pos_bias_v: Vec<f32>,
    pub linear_out: Linear,
    /// Precomputed `linear_pos(pe(d))` for `d in -precomputed_min_neg ..= precomputed_max_pos`.
    precomputed_neg_span: usize,
    precomputed_pos_proj: Vec<f32>,
}

impl RelPositionMha {
    /// Builds a relative-position MHA block and precomputes relative projections for `[att_left, att_right]`.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        d_model: usize,
        n_heads: usize,
        linear_q: Linear,
        linear_k: Linear,
        linear_v: Linear,
        linear_pos: Linear,
        pos_bias_u: Vec<f32>,
        pos_bias_v: Vec<f32>,
        linear_out: Linear,
        att_left: usize,
        att_right: usize,
    ) -> Result<Self> {
        if n_heads == 0 || !d_model.is_multiple_of(n_heads) {
            return Err(StreamingError::Model(format!("d_model ({d_model}) must be divisible by n_heads ({n_heads})")));
        }
        if pos_bias_u.len() != d_model || pos_bias_v.len() != d_model {
            return Err(StreamingError::Model("pos_bias_u/v size mismatch".to_owned()));
        }
        let neg_span = att_right;
        let max_pos = att_left + att_right;
        let distances: Vec<isize> = (-(neg_span as isize)..=(max_pos as isize)).collect();
        let pe = sinusoidal_relative_positions(d_model, &distances);
        let precomputed_pos_proj = linear_pos.forward(&pe, distances.len());
        Ok(Self {
            d_model,
            n_heads,
            head_dim: d_model / n_heads,
            linear_q,
            linear_k,
            linear_v,
            linear_pos,
            pos_bias_u,
            pos_bias_v,
            linear_out,
            precomputed_neg_span: neg_span,
            precomputed_pos_proj,
        })
    }

    fn forward_offline(&self, x: &[f32], n_frames: usize, mask: Option<&[bool]>) -> Vec<f32> {
        let q = self.linear_q.forward(x, n_frames);
        let k = self.linear_k.forward(x, n_frames);
        let v = self.linear_v.forward(x, n_frames);
        let neg_span = n_frames.saturating_sub(1);
        let distances: Vec<isize> = (-(neg_span as isize)..=(neg_span as isize)).collect();
        let pe = sinusoidal_relative_positions(self.d_model, &distances);
        let pos_proj = self.linear_pos.forward(&pe, distances.len());
        let att = self.attend_core(&q, n_frames, &k, &v, n_frames, 0, &pos_proj, neg_span, mask);
        self.linear_out.forward(&att, n_frames)
    }

    fn forward_chunk(
        &self,
        a_in: &[f32],
        chunk_len: usize,
        cached_k: &[f32],
        cached_v: &[f32],
        cache_len: usize,
    ) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let q = self.linear_q.forward(a_in, chunk_len);
        let new_k = self.linear_k.forward(a_in, chunk_len);
        let new_v = self.linear_v.forward(a_in, chunk_len);

        let kv_len = cache_len + chunk_len;
        let mut full_k = Vec::with_capacity(kv_len * self.d_model);
        full_k.extend_from_slice(&cached_k[..cache_len * self.d_model]);
        full_k.extend_from_slice(&new_k);

        let mut full_v = Vec::with_capacity(kv_len * self.d_model);
        full_v.extend_from_slice(&cached_v[..cache_len * self.d_model]);
        full_v.extend_from_slice(&new_v);

        let min_d = -(chunk_len.saturating_sub(1) as isize);
        let max_d = (cache_len + chunk_len.saturating_sub(1)) as isize;
        let pre_max =
            (self.precomputed_pos_proj.len() / self.d_model) as isize - 1 - self.precomputed_neg_span as isize;
        let att = if min_d >= -(self.precomputed_neg_span as isize) && max_d <= pre_max {
            self.attend_core(
                &q,
                chunk_len,
                &full_k,
                &full_v,
                kv_len,
                cache_len,
                &self.precomputed_pos_proj,
                self.precomputed_neg_span,
                None,
            )
        } else {
            let neg_span = chunk_len.saturating_sub(1);
            let distances: Vec<isize> = (-(neg_span as isize)..=max_d).collect();
            let pe = sinusoidal_relative_positions(self.d_model, &distances);
            let pos_proj = self.linear_pos.forward(&pe, distances.len());
            self.attend_core(&q, chunk_len, &full_k, &full_v, kv_len, cache_len, &pos_proj, neg_span, None)
        };

        let out = self.linear_out.forward(&att, chunk_len);
        (out, new_k, new_v)
    }

    #[allow(clippy::too_many_arguments)]
    fn attend_core(
        &self,
        q: &[f32],
        q_len: usize,
        k: &[f32],
        v: &[f32],
        kv_len: usize,
        q_offset: usize,
        pos_proj: &[f32],
        pos_zero_idx: usize,
        mask: Option<&[bool]>,
    ) -> Vec<f32> {
        let d_model = self.d_model;
        let n_heads = self.n_heads;
        let hd = self.head_dim;
        let scale = 1.0 / (hd as f32).sqrt();
        let mut out = vec![0.0f32; q_len * d_model];

        let head_outputs: Vec<Vec<f32>> = infer_pool().install(|| {
            (0..n_heads)
                .into_par_iter()
                .map(|h| {
                    let h_off = h * hd;
                    let u = &self.pos_bias_u[h_off..h_off + hd];
                    let vb = &self.pos_bias_v[h_off..h_off + hd];
                    let mut qu = vec![0.0f32; hd];
                    let mut qv = vec![0.0f32; hd];
                    let mut scores = vec![0.0f32; kv_len];
                    let mut head_out = vec![0.0f32; q_len * hd];

                    for qi in 0..q_len {
                        let q_slice = &q[qi * d_model + h_off..qi * d_model + h_off + hd];
                        for d in 0..hd {
                            qu[d] = q_slice[d] + u[d];
                            qv[d] = q_slice[d] + vb[d];
                        }
                        let global_q = (q_offset + qi) as isize;
                        let mask_row = mask.map(|m| &m[qi * kv_len..(qi + 1) * kv_len]);
                        let mut max_score = f32::NEG_INFINITY;

                        for (j, score_slot) in scores.iter_mut().enumerate() {
                            if mask_row.is_some_and(|row| row[j]) {
                                *score_slot = f32::NEG_INFINITY;
                                continue;
                            }
                            let k_slice = &k[j * d_model + h_off..j * d_model + h_off + hd];
                            let dist = global_q - j as isize;
                            let p_idx = (pos_zero_idx as isize + dist) as usize;
                            let p_slice = &pos_proj[p_idx * d_model + h_off..p_idx * d_model + h_off + hd];
                            let s = (dot_f32(&qu, k_slice) + dot_f32(&qv, p_slice)) * scale;
                            *score_slot = s;
                            if s > max_score {
                                max_score = s;
                            }
                        }

                        let mut sum = 0.0f32;
                        for s in &mut scores {
                            if s.is_finite() {
                                *s = (*s - max_score).exp();
                                sum += *s;
                            } else {
                                *s = 0.0;
                            }
                        }
                        let inv_sum = if sum > 0.0 { 1.0 / sum } else { 0.0 };
                        let dst = &mut head_out[qi * hd..(qi + 1) * hd];
                        for (j, &w_raw) in scores.iter().enumerate() {
                            let w = w_raw * inv_sum;
                            if w == 0.0 {
                                continue;
                            }
                            let v_slice = &v[j * d_model + h_off..j * d_model + h_off + hd];
                            for d in 0..hd {
                                dst[d] += w * v_slice[d];
                            }
                        }
                    }
                    head_out
                })
                .collect()
        });

        for (h, head_out) in head_outputs.iter().enumerate() {
            let h_off = h * hd;
            for qi in 0..q_len {
                out[qi * d_model + h_off..qi * d_model + h_off + hd].copy_from_slice(&head_out[qi * hd..(qi + 1) * hd]);
            }
        }
        out
    }
}

/// Causal depthwise Conformer convolution sub-layer: PW1 -> GLU -> causal DW -> Norm -> SiLU -> PW2.
#[derive(Debug, Clone)]
pub struct CausalConvModule {
    pub d_model: usize,
    pub kernel: usize,
    pub pointwise_conv1: Linear,
    /// `[d_model, kernel]` row-major depthwise weights.
    pub depthwise_weight: Vec<f32>,
    pub depthwise_bias: Option<Vec<f32>>,
    pub norm: ConvNorm,
    pub pointwise_conv2: Linear,
}

impl CausalConvModule {
    /// Runs offline causal convolution (zero left padding of length `kernel - 1`).
    pub fn forward_offline(&self, x: &[f32], n_frames: usize) -> Vec<f32> {
        let mut zero_cache = vec![0.0f32; self.kernel.saturating_sub(1) * self.d_model];
        self.forward_chunk(x, n_frames, &mut zero_cache)
    }

    /// Runs streaming causal convolution using and updating `conv_cache` (`[kernel - 1, d_model]`).
    pub fn forward_chunk(&self, x: &[f32], chunk_len: usize, conv_cache: &mut [f32]) -> Vec<f32> {
        let d = self.d_model;
        let left_pad = self.kernel.saturating_sub(1);
        debug_assert_eq!(conv_cache.len(), left_pad * d);
        if chunk_len == 0 {
            return Vec::new();
        }

        let pw1_out = self.pointwise_conv1.forward(x, chunk_len);
        let mut glu = vec![0.0f32; (left_pad + chunk_len) * d];
        glu[..left_pad * d].copy_from_slice(conv_cache);
        for t in 0..chunk_len {
            let src = &pw1_out[t * 2 * d..(t + 1) * 2 * d];
            let dst = &mut glu[(left_pad + t) * d..(left_pad + t + 1) * d];
            for c in 0..d {
                dst[c] = src[c] * sigmoid(src[d + c]);
            }
        }

        // Update causal depthwise cache with the trailing `kernel - 1` post-GLU frames.
        let total = left_pad + chunk_len;
        let cache_start = (total - left_pad) * d;
        conv_cache.copy_from_slice(&glu[cache_start..]);

        let mut dw_out = vec![0.0f32; chunk_len * d];
        for t in 0..chunk_len {
            let dst = &mut dw_out[t * d..(t + 1) * d];
            if let Some(b) = &self.depthwise_bias {
                dst.copy_from_slice(b);
            }
            for k in 0..self.kernel {
                let src = &glu[(t + k) * d..(t + k + 1) * d];
                for c in 0..d {
                    dst[c] += src[c] * self.depthwise_weight[c * self.kernel + k];
                }
            }
        }

        self.norm.apply_in_place(&mut dw_out, chunk_len);
        for v in &mut dw_out {
            *v = silu(*v);
        }
        self.pointwise_conv2.forward(&dw_out, chunk_len)
    }
}

/// One FastConformer layer (FF1 -> Self-Attn -> Causal Conv -> FF2 -> LayerNorm).
#[derive(Debug, Clone)]
pub struct FastConformerLayer {
    pub norm_ff1: LayerNorm,
    pub ff1: ConformerFeedForward,
    pub norm_self_att: LayerNorm,
    pub self_attn: RelPositionMha,
    pub norm_conv: LayerNorm,
    pub conv: CausalConvModule,
    pub norm_ff2: LayerNorm,
    pub ff2: ConformerFeedForward,
    pub norm_out: LayerNorm,
}

impl FastConformerLayer {
    fn forward_offline(&self, x: &mut [f32], n_frames: usize, mask: &[bool], scratch: &mut Vec<f32>) {
        let d = self.norm_ff1.weight.len();
        let mut normed = vec![0.0f32; n_frames * d];

        self.norm_ff1.forward_into(x, n_frames, &mut normed);
        self.ff1.forward_add_scaled(&normed, n_frames, 0.5, x, scratch);

        self.norm_self_att.forward_into(x, n_frames, &mut normed);
        let att_out = self.self_attn.forward_offline(&normed, n_frames, Some(mask));
        add_in_place(x, &att_out);

        self.norm_conv.forward_into(x, n_frames, &mut normed);
        let conv_out = self.conv.forward_offline(&normed, n_frames);
        add_in_place(x, &conv_out);

        self.norm_ff2.forward_into(x, n_frames, &mut normed);
        self.ff2.forward_add_scaled(&normed, n_frames, 0.5, x, scratch);

        self.norm_out.forward_in_place(x, n_frames);
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_chunk(
        &self,
        x: &mut [f32],
        chunk_len: usize,
        att_left: usize,
        att_cache: &mut Vec<f32>,
        cached_k: &mut Vec<f32>,
        cached_v: &mut Vec<f32>,
        conv_cache: &mut [f32],
        scratch: &mut Vec<f32>,
    ) {
        let d = self.norm_ff1.weight.len();
        let mut normed = vec![0.0f32; chunk_len * d];

        self.norm_ff1.forward_into(x, chunk_len, &mut normed);
        self.ff1.forward_add_scaled(&normed, chunk_len, 0.5, x, scratch);

        self.norm_self_att.forward_into(x, chunk_len, &mut normed);
        let cache_len = att_cache.len() / d;
        let (att_out, new_k, new_v) = self.self_attn.forward_chunk(&normed, chunk_len, cached_k, cached_v, cache_len);
        add_in_place(x, &att_out);

        // Keep at most `att_left` trailing frames in channel and KV caches.
        append_capped_frames(att_cache, &normed, d, att_left);
        append_capped_frames(cached_k, &new_k, d, att_left);
        append_capped_frames(cached_v, &new_v, d, att_left);

        self.norm_conv.forward_into(x, chunk_len, &mut normed);
        let conv_out = self.conv.forward_chunk(&normed, chunk_len, conv_cache);
        add_in_place(x, &conv_out);

        self.norm_ff2.forward_into(x, chunk_len, &mut normed);
        self.ff2.forward_add_scaled(&normed, chunk_len, 0.5, x, scratch);

        self.norm_out.forward_in_place(x, chunk_len);
    }
}

fn append_capped_frames(buf: &mut Vec<f32>, incoming: &[f32], d_model: usize, max_frames: usize) {
    if max_frames == 0 {
        buf.clear();
        return;
    }
    buf.extend_from_slice(incoming);
    let max_elems = max_frames * d_model;
    if buf.len() > max_elems {
        let excess = buf.len() - max_elems;
        buf.drain(..excess);
    }
}

/// Persistent per-layer cache state carried across streaming encoder chunks.
#[derive(Debug, Clone)]
pub struct EncoderCache {
    cache_last_channel: Vec<Vec<f32>>,
    cache_last_time: Vec<Vec<f32>>,
    cache_last_channel_len: usize,
    cached_k: Vec<Vec<f32>>,
    cached_v: Vec<Vec<f32>>,
    d_model: usize,
    att_left: usize,
    conv_left: usize,
}

impl EncoderCache {
    /// Allocates zero-initialized per-layer streaming caches for `config`.
    pub fn new(config: &FastConformerConfig) -> Self {
        let n_layers = config.n_layers;
        let conv_left = config.conv_cache_len();
        Self {
            cache_last_channel: vec![Vec::new(); n_layers],
            cache_last_time: vec![vec![0.0f32; conv_left * config.d_model]; n_layers],
            cache_last_channel_len: 0,
            cached_k: vec![Vec::new(); n_layers],
            cached_v: vec![Vec::new(); n_layers],
            d_model: config.d_model,
            att_left: config.att_left,
            conv_left,
        }
    }

    /// Per-layer cached `norm_self_att(x)` frames `[n_layers][<=att_left * d_model]`.
    pub fn cache_last_channel(&self) -> &[Vec<f32>] {
        &self.cache_last_channel
    }

    /// Per-layer causal depthwise convolution left context `[n_layers][(conv_kernel - 1) * d_model]`.
    pub fn cache_last_time(&self) -> &[Vec<f32>] {
        &self.cache_last_time
    }

    /// Number of valid cached attention frames (`0..=att_left`).
    pub fn cache_last_channel_len(&self) -> usize {
        self.cache_last_channel_len
    }

    /// Per-layer attention cache shape `(n_layers, frames, d_model)`.
    pub fn channel_cache_shape(&self) -> (usize, usize, usize) {
        (self.cache_last_channel.len(), self.cache_last_channel_len, self.d_model)
    }

    /// Per-layer convolution cache shape `(n_layers, conv_kernel - 1, d_model)`.
    pub fn time_cache_shape(&self) -> (usize, usize, usize) {
        (self.cache_last_time.len(), self.conv_left, self.d_model)
    }

    /// Clears all cached activations back to initial empty state.
    pub fn reset(&mut self) {
        for c in &mut self.cache_last_channel {
            c.clear();
        }
        for k in &mut self.cached_k {
            k.clear();
        }
        for v in &mut self.cached_v {
            v.clear();
        }
        for t in &mut self.cache_last_time {
            t.fill(0.0);
        }
        self.cache_last_channel_len = 0;
    }
}

/// Complete cache-aware FastConformer encoder (subsampling + N Conformer layers).
#[derive(Debug, Clone)]
pub struct FastConformerEncoder {
    pub config: FastConformerConfig,
    pub pre_encode: CausalConvSubsampling,
    pub layers: Vec<FastConformerLayer>,
}

impl FastConformerEncoder {
    /// Allocates fresh per-layer caches matching this encoder's dimensions.
    pub fn new_cache(&self) -> EncoderCache {
        EncoderCache::new(&self.config)
    }

    /// Runs causal 8x subsampling on time-major mel frames `[t_mel, n_mels]` -> `[t_sub, d_model]`.
    pub fn pre_encode_frames(&self, mel: &[f32], t_mel: usize) -> (Vec<f32>, usize) {
        self.pre_encode.forward(mel, t_mel)
    }

    /// Runs full-utterance offline forward with `chunked_limited` attention mask.
    pub fn forward_offline(&self, mel: &[f32], t_mel: usize) -> (Vec<f32>, usize) {
        let (mut x, t_sub) = self.pre_encode.forward(mel, t_mel);
        if t_sub == 0 {
            return (x, 0);
        }
        let mask = chunked_limited_mask(t_sub, self.config.att_left, self.config.chunk_frames());
        let mut scratch = Vec::new();
        for layer in &self.layers {
            layer.forward_offline(&mut x, t_sub, &mask, &mut scratch);
        }
        (x, t_sub)
    }

    /// Streams one subsampled chunk `[chunk_len, d_model]` through all layers, updating `cache`.
    pub fn forward_chunk(&self, sub_chunk: &[f32], chunk_len: usize, cache: &mut EncoderCache) -> Vec<f32> {
        let mut h = sub_chunk.to_vec();
        if chunk_len == 0 {
            return h;
        }
        let mut scratch = Vec::new();
        for (i, layer) in self.layers.iter().enumerate() {
            layer.forward_chunk(
                &mut h,
                chunk_len,
                self.config.att_left,
                &mut cache.cache_last_channel[i],
                &mut cache.cached_k[i],
                &mut cache.cached_v[i],
                &mut cache.cache_last_time[i],
                &mut scratch,
            );
        }
        cache.cache_last_channel_len = (cache.cache_last_channel_len + chunk_len).min(cache.att_left);
        h
    }
}

#[inline]
pub(crate) fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

fn add_in_place(dst: &mut [f32], src: &[f32]) {
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d += s;
    }
}

#[cfg(test)]
pub(crate) mod test_helpers {
    use super::*;

    fn det_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
        let mut state = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
        (0..len)
            .map(|_| {
                state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                let bits = ((state >> 33) as i32) as f32 / (i32::MAX as f32);
                bits * scale
            })
            .collect()
    }

    pub fn make_test_encoder(cfg: FastConformerConfig, seed: u64) -> FastConformerEncoder {
        let sub_f = cfg.subsampled_freq();
        let c = cfg.subsampling_channels;
        let pre_encode = CausalConvSubsampling {
            channels: c,
            n_mels: cfg.n_mels,
            d_model: cfg.d_model,
            conv0_weight: det_vec(c * 9, seed + 1, 0.15),
            conv0_bias: det_vec(c, seed + 2, 0.05),
            dw1_weight: det_vec(c * 9, seed + 3, 0.15),
            dw1_bias: det_vec(c, seed + 4, 0.05),
            pw1: Linear::new(c, c, det_vec(c * c, seed + 5, 0.15), Some(det_vec(c, seed + 6, 0.05))).unwrap(),
            dw2_weight: det_vec(c * 9, seed + 7, 0.15),
            dw2_bias: det_vec(c, seed + 8, 0.05),
            pw2: Linear::new(c, c, det_vec(c * c, seed + 9, 0.15), Some(det_vec(c, seed + 10, 0.05))).unwrap(),
            out: Linear::new(
                c * sub_f,
                cfg.d_model,
                det_vec(cfg.d_model * c * sub_f, seed + 11, 0.1),
                Some(det_vec(cfg.d_model, seed + 12, 0.02)),
            )
            .unwrap(),
        };

        let mut layers = Vec::with_capacity(cfg.n_layers);
        for l in 0..cfg.n_layers {
            let s = seed + 100 + l as u64 * 37;
            let d = cfg.d_model;
            let ff = cfg.d_ff;
            let k = cfg.conv_kernel;
            let ones = vec![1.0f32; d];
            let zeros = vec![0.0f32; d];
            layers.push(FastConformerLayer {
                norm_ff1: LayerNorm::new(ones.clone(), zeros.clone()).unwrap(),
                ff1: ConformerFeedForward {
                    linear1: Linear::new(d, ff, det_vec(ff * d, s + 1, 0.1), None).unwrap(),
                    linear2: Linear::new(ff, d, det_vec(d * ff, s + 2, 0.1), None).unwrap(),
                },
                norm_self_att: LayerNorm::new(ones.clone(), zeros.clone()).unwrap(),
                self_attn: RelPositionMha::new(
                    d,
                    cfg.n_heads,
                    Linear::new(d, d, det_vec(d * d, s + 3, 0.1), None).unwrap(),
                    Linear::new(d, d, det_vec(d * d, s + 4, 0.1), None).unwrap(),
                    Linear::new(d, d, det_vec(d * d, s + 5, 0.1), None).unwrap(),
                    Linear::new(d, d, det_vec(d * d, s + 6, 0.1), None).unwrap(),
                    det_vec(d, s + 7, 0.05),
                    det_vec(d, s + 8, 0.05),
                    Linear::new(d, d, det_vec(d * d, s + 9, 0.1), None).unwrap(),
                    cfg.att_left,
                    cfg.att_right,
                )
                .unwrap(),
                norm_conv: LayerNorm::new(ones.clone(), zeros.clone()).unwrap(),
                conv: CausalConvModule {
                    d_model: d,
                    kernel: k,
                    pointwise_conv1: Linear::new(d, 2 * d, det_vec(2 * d * d, s + 10, 0.1), None).unwrap(),
                    depthwise_weight: det_vec(d * k, s + 11, 0.1),
                    depthwise_bias: None,
                    norm: ConvNorm::LayerNorm(LayerNorm::new(ones.clone(), zeros.clone()).unwrap()),
                    pointwise_conv2: Linear::new(d, d, det_vec(d * d, s + 12, 0.1), None).unwrap(),
                },
                norm_ff2: LayerNorm::new(ones.clone(), zeros.clone()).unwrap(),
                ff2: ConformerFeedForward {
                    linear1: Linear::new(d, ff, det_vec(ff * d, s + 13, 0.1), None).unwrap(),
                    linear2: Linear::new(ff, d, det_vec(d * ff, s + 14, 0.1), None).unwrap(),
                },
                norm_out: LayerNorm::new(ones, zeros).unwrap(),
            });
        }
        FastConformerEncoder { config: cfg, pre_encode, layers }
    }
}

#[cfg(test)]
mod tests {
    use super::test_helpers::make_test_encoder;
    use super::*;

    #[test]
    fn causal_subsampling_collapses_128_to_17_and_64_to_9() {
        assert_eq!(causal_subsample_len(128), 17);
        assert_eq!(causal_subsample_len(64), 9);

        let cfg = FastConformerConfig {
            n_mels: 128,
            d_model: 32,
            n_layers: 0,
            n_heads: 4,
            d_ff: 64,
            conv_kernel: 5,
            subsampling_channels: 8,
            att_left: 8,
            att_right: 3,
        };
        let enc = make_test_encoder(cfg, 1);

        let (out128, t128) = enc.pre_encode_frames(&vec![0.1; 128 * 128], 128);
        assert_eq!(t128, 17);
        assert_eq!(out128.len(), 17 * 32);

        let (out64, t64) = enc.pre_encode_frames(&vec![0.1; 64 * 128], 64);
        assert_eq!(t64, 9);
        assert_eq!(out64.len(), 9 * 32);
    }

    #[test]
    fn chunked_limited_mask_matches_nemo_chunk_boundaries_and_self_attends() {
        let mask = chunked_limited_mask(6, 2, 2);
        let expected: Vec<bool> = vec![
            false, false, true, true, true, true, false, false, true, true, true, true, false, false, false, false,
            true, true, false, false, false, false, true, true, true, true, false, false, false, false, true, true,
            false, false, false, false,
        ];
        assert_eq!(mask, expected);

        let mask7 = chunked_limited_mask(7, 3, 2);
        for i in 0..7 {
            assert!(!mask7[i * 7 + i], "frame {i} must attend to itself");
        }
    }

    #[test]
    fn streaming_chunks_match_offline_chunked_limited_forward_and_preserve_cache_shapes() {
        let cfg = FastConformerConfig {
            n_mels: 16,
            d_model: 16,
            n_layers: 2,
            n_heads: 4,
            d_ff: 32,
            conv_kernel: 5,
            subsampling_channels: 8,
            att_left: 6,
            att_right: 3, // chunk_frames = 4
        };
        let enc = make_test_encoder(cfg, 42);

        // 13 subsampled frames = 3 full chunks of 4 + 1 trailing frame.
        let t_mel = 96; // 96 -> 49 -> 25 -> 13
        let mel: Vec<f32> = (0..t_mel * cfg.n_mels).map(|i| ((i as f32) * 0.13).sin() * 0.5).collect();

        let (offline_out, t_sub) = enc.forward_offline(&mel, t_mel);
        assert_eq!(t_sub, 13);
        assert!(offline_out.iter().all(|v| v.is_finite()));

        let (sub, _) = enc.pre_encode_frames(&mel, t_mel);
        let mut cache = enc.new_cache();
        assert_eq!(cache.channel_cache_shape(), (2, 0, 16));
        assert_eq!(cache.time_cache_shape(), (2, 4, 16));

        let mut streamed_out = Vec::new();
        let chunk_frames = cfg.chunk_frames();
        let mut offset = 0;
        while offset < t_sub {
            let take = chunk_frames.min(t_sub - offset);
            let slice = &sub[offset * cfg.d_model..(offset + take) * cfg.d_model];
            let chunk_out = enc.forward_chunk(slice, take, &mut cache);
            assert!(chunk_out.iter().all(|v| v.is_finite()));
            streamed_out.extend_from_slice(&chunk_out);
            offset += take;
            assert!(cache.cache_last_channel_len() <= cfg.att_left);
            assert_eq!(cache.cache_last_channel().len(), cfg.n_layers);
            assert_eq!(cache.cache_last_time().len(), cfg.n_layers);
            assert_eq!(cache.time_cache_shape(), (2, 4, 16));
        }

        assert_eq!(cache.channel_cache_shape(), (2, cfg.att_left, 16));
        assert_eq!(streamed_out.len(), offline_out.len());
        let max_diff = streamed_out.iter().zip(offline_out.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_diff < 1e-4, "streaming vs offline max diff was {max_diff}");
    }

    #[test]
    fn streaming_cache_stays_bounded_with_70_13_context_preset() {
        let cfg = FastConformerConfig {
            n_mels: 16,
            d_model: 16,
            n_layers: 1,
            n_heads: 4,
            d_ff: 32,
            conv_kernel: 9,
            subsampling_channels: 4,
            att_left: DEFAULT_ATT_LEFT,
            att_right: DEFAULT_ATT_RIGHT,
        };
        let enc = make_test_encoder(cfg, 99);
        let mut cache = enc.new_cache();
        let chunk = vec![0.25f32; cfg.chunk_frames() * cfg.d_model];

        for step in 0..8 {
            let out = enc.forward_chunk(&chunk, cfg.chunk_frames(), &mut cache);
            assert_eq!(out.len(), chunk.len());
            assert!(out.iter().all(|v| v.is_finite()));
            let expected_len = ((step + 1) * cfg.chunk_frames()).min(DEFAULT_ATT_LEFT);
            assert_eq!(cache.channel_cache_shape(), (1, expected_len, 16));
            assert_eq!(cache.time_cache_shape(), (1, 8, 16));
        }
    }

    #[test]
    fn fused_batch_norm_matches_eval_formula() {
        let bn = ConvNorm::fused_batch_norm(&[2.0, 3.0], &[0.5, -1.0], &[1.0, 2.0], &[4.0, 9.0], 0.0).unwrap();
        let mut x = vec![3.0f32, 5.0];
        bn.apply_in_place(&mut x, 1);
        assert!((x[0] - 2.5).abs() < 1e-5);
        assert!((x[1] - 2.0).abs() < 1e-5);
    }

    #[test]
    fn linear_avx2_tiled_gemm_and_matvec_match_scalar_across_odd_shapes() {
        let cases = [
            // Triggers gemm_tile_avx2 (rows >= 2, work >= 65536, out_dim >= 64) with odd tails on all 3 axes.
            (7usize, 73usize, 130usize, true),
            (7, 73, 130, false),
            // Triggers parallel matvec_rows_tiled (rows == 1, work >= 65536, out_dim >= 128) with odd tails.
            (1, 515, 130, true),
            // Small odd shape on scalar/single-thread path.
            (3, 19, 11, true),
        ];
        for (rows, in_dim, out_dim, with_bias) in cases {
            let x: Vec<f32> = (0..rows * in_dim).map(|i| (((i * 37) % 101) as f32 - 50.0) * 0.02).collect();
            let w: Vec<f32> = (0..out_dim * in_dim).map(|i| (((i * 53) % 97) as f32 - 48.0) * 0.02).collect();
            let bias = if with_bias {
                Some((0..out_dim).map(|i| ((i % 13) as f32 - 6.0) * 0.05).collect::<Vec<f32>>())
            } else {
                None
            };
            let linear = Linear::new(in_dim, out_dim, w.clone(), bias.clone()).unwrap();
            let actual = linear.forward(&x, rows);

            let mut expected = vec![0.0f32; rows * out_dim];
            for r in 0..rows {
                for o in 0..out_dim {
                    let mut sum = bias.as_ref().map_or(0.0f32, |b| b[o]);
                    for k in 0..in_dim {
                        sum += x[r * in_dim + k] * w[o * in_dim + k];
                    }
                    expected[r * out_dim + o] = sum;
                }
            }

            let max_diff = actual.iter().zip(expected.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(max_diff < 1e-4, "shape ({rows}, {in_dim}, {out_dim}) bias={with_bias} max_diff={max_diff}");
        }
    }

    #[test]
    #[should_panic]
    fn linear_forward_into_panics_on_short_input_buffer() {
        let linear = Linear::new(73, 130, vec![0.1; 130 * 73], None).unwrap();
        let short_x = vec![0.1; 73];
        let mut out = vec![0.0; 7 * 130];
        linear.forward_into(&short_x, 7, &mut out);
    }
}
