// Device kernels particular to Parakeet TDT, for every card ../engine/tile.h knows.
#include "pk_kernels.h"
#include "../engine/tile.h"

#define NEG_INF (-__builtin_huge_valf())

namespace {

constexpr int MELS = 128, BINS = 257, NFFT = 512, HOP = 160;
constexpr int D = 1024, HEADS = 8, DK = 128, QKV = 3072;
constexpr int PRED = 640, VOCAB_OUT = 8198, BLANK = 8192, DURATIONS = 5;

__device__ __forceinline__ float f(bf16 x) { return (float)x; }
__device__ __forceinline__ bf16 b(float x) { return (bf16)x; }
__device__ __forceinline__ float sigm(float x) { return 1.f / (1.f + expf(-x)); }
__device__ __forceinline__ float wave_sum(float v) {
    for (int m = 16; m; m >>= 1) v += __shfl_xor(v, m, 32);
    return v;
}
__device__ float block_sum(float v, float* red) {
    v = wave_sum(v);
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5, waves = (blockDim.x + 31) >> 5;
    __syncthreads();
    if (lane == 0) red[wave] = v;
    __syncthreads();
    float t = 0.f;
    for (int i = 0; i < waves; i++) t += red[i];
    return t;
}
int cdiv(int a, int c) { return (a + c - 1) / c; }

// ---- features ----

// One frame per block. The padded signal is the pre-emphasised one, reflected at both ends (torch.stft, center).
// 512-point radix-2 Cooley-Tukey FFT in shared memory (9 stages vs 512-step O(N^2) DFT).
__global__ __launch_bounds__(256) void log_mel_kernel(const float* __restrict__ pcm, int n, const float* __restrict__ win,
                                                      const float* __restrict__ cs, const float* __restrict__ fb, float* out) {
    __shared__ float re[NFFT], im[NFFT], pw[BINS];
    const int t = blockIdx.x, tid = threadIdx.x;
    for (int i = tid; i < NFFT; i += 256) {
        int q = t * HOP + i - NFFT / 2;
        if (q < 0) q = -q;
        if (q >= n) q = 2 * (n - 1) - q;
        q = max(0, min(n - 1, q));
        const float y = q == 0 ? pcm[0] : pcm[q] - 0.97f * pcm[q - 1];
        const unsigned rev = __brev((unsigned)i) >> 23;
        re[rev] = y * win[i];
        im[rev] = 0.f;
    }
    __syncthreads();
    #pragma unroll
    for (int s = 0; s < 9; s++) {
        const int half = 1 << s;
        const int group = tid >> s;
        const int j = tid & (half - 1);
        const int a = (group << (s + 1)) + j;
        const int b = a + half;
        const int tw = j << (8 - s);
        const float wr = cs[tw], wi = -cs[NFFT + tw];
        const float rb = re[b], ib = im[b];
        const float tr = fmaf(wr, rb, -wi * ib);
        const float ti = fmaf(wr, ib, wi * rb);
        const float ra = re[a], ia = im[a];
        re[a] = ra + tr;
        im[a] = ia + ti;
        re[b] = ra - tr;
        im[b] = ia - ti;
        __syncthreads();
    }
    for (int k = tid; k < BINS; k += 256) {
        const float rk = re[k], ik = im[k];
        pw[k] = fmaf(rk, rk, ik * ik);
    }
    __syncthreads();
    if (tid < MELS) {
        float acc = 0.f;
        const float* fbr = fb + tid * BINS;
        for (int k = 0; k < BINS; k++) acc = fmaf(fbr[k], pw[k], acc);
        out[(size_t)t * MELS + tid] = logf(acc + 5.960464e-8f);
    }
}

__global__ __launch_bounds__(256) void pos_enc_kernel(const float* __restrict__ div, int T, bf16* out) {
    const int r = blockIdx.x;
    const float pos = (float)(T - 1 - r);
    bf16* row = out + (size_t)r * D;
    for (int i = threadIdx.x; i < D / 2; i += 256) {
        const float a = pos * div[i];
        row[2 * i] = b(sinf(a));
        row[2 * i + 1] = b(cosf(a));
    }
}

// One band per block: (x - mean) / (std + 1e-5) with the unbiased std, as bf16 [frames][128].
__global__ __launch_bounds__(256) void normalize_kernel(const float* __restrict__ mel, int frames, bf16* out) {
    __shared__ float red[8];
    const int m = blockIdx.x;
    float s = 0.f;
    for (int t = threadIdx.x; t < frames; t += 256) s += mel[(size_t)t * MELS + m];
    const float mean = block_sum(s, red) / frames;
    float q = 0.f;
    for (int t = threadIdx.x; t < frames; t += 256) {
        const float d = mel[(size_t)t * MELS + m] - mean;
        q += d * d;
    }
    const float var = block_sum(q, red) / max(frames - 1, 1);
    const float inv = 1.f / (sqrtf(var) + 1e-5f);
    for (int t = threadIdx.x; t < frames; t += 256) out[(size_t)t * MELS + m] = b((mel[(size_t)t * MELS + m] - mean) * inv);
}

// ---- subsampling ----

__global__ void conv0_kernel(const bf16* __restrict__ in, int t_in, const bf16* __restrict__ w, const bf16* __restrict__ bias,
                             bf16* out, int t_out) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= t_out * 64 * 256) return;
    const int c = idx & 255, p = idx >> 8, fo = p % 64, to = p / 64;
    float acc = f(bias[c]);
    for (int ky = 0; ky < 3; ky++) {
        const int ti = 2 * to - 1 + ky;
        if (ti < 0 || ti >= t_in) continue;
        for (int kx = 0; kx < 3; kx++) {
            const int fi = 2 * fo - 1 + kx;
            if (fi < 0 || fi >= MELS) continue;
            acc = fmaf(f(w[c * 9 + ky * 3 + kx]), f(in[(size_t)ti * MELS + fi]), acc);
        }
    }
    out[idx] = b(fmaxf(acc, 0.f));
}

__global__ void dwconv_kernel(const bf16* __restrict__ in, int t_in, int f_in, const bf16* __restrict__ w,
                              const bf16* __restrict__ bias, bf16* out, int t_out, int f_out) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= t_out * f_out * 256) return;
    const int c = idx & 255, p = idx >> 8, fo = p % f_out, to = p / f_out;
    float acc = f(bias[c]);
    for (int ky = 0; ky < 3; ky++) {
        const int ti = 2 * to - 1 + ky;
        if (ti < 0 || ti >= t_in) continue;
        for (int kx = 0; kx < 3; kx++) {
            const int fi = 2 * fo - 1 + kx;
            if (fi < 0 || fi >= f_in) continue;
            acc = fmaf(f(w[c * 9 + ky * 3 + kx]), f(in[((size_t)ti * f_in + fi) * 256 + c]), acc);
        }
    }
    out[idx] = b(acc);
}

// ---- relative-position attention: one wave per (16 query rows, head), online softmax over 16-key tiles ----
//
// The positional term for query i and key j uses p row t - 1 - i + j. For one 16 x 16 tile those rows span 31
// consecutive ones, so two WMMA tiles against them cover it, and a diagonal read from LDS picks each entry.
__global__ __launch_bounds__(32) void relpos_attn_kernel(const bf16* __restrict__ qkv, const bf16* __restrict__ p,
                                                         const bf16* __restrict__ u, const bf16* __restrict__ vb, int T,
                                                         bf16* out) {
    constexpr int KS = DK / 16;
    __shared__ alignas(16) bf16 Ps[16][24];
    __shared__ alignas(16) bf16 Vs[16][DK + 8];
    __shared__ float Bd[16][33];
    const int lane = threadIdx.x, h = blockIdx.y, q0 = blockIdx.x * 16;
    const int npos = 2 * T - 1;
    FragA qu[KS], qv[KS];
    for (int ks = 0; ks < KS; ks++) {
        auto q = [&](const bf16* bias, int r, int k) {
            const int qrow = q0 + r, d = ks * 16 + k;
            return qrow < T ? b(f(qkv[(size_t)qrow * QKV + h * DK + d]) + f(bias[h * DK + d])) : b(0.f);
        };
        qu[ks] = frag_at_a(lane, [&](int r, int k) { return q(u, r, k); });
        qv[ks] = frag_at_a(lane, [&](int r, int k) { return q(vb, r, k); });
    }
    Acc o[KS];
    for (int nt = 0; nt < KS; nt++) o[nt] = Acc{};
    float m[8], l[8];
    for (int i = 0; i < 8; i++) { m[i] = NEG_INF; l[i] = 0.f; }
    const float scale = 0.08838834764831845f;  // 1 / sqrt(128)
    for (int kb = 0; kb < T; kb += 16) {
        Acc sc = Acc{}, b0 = Acc{}, b1 = Acc{};
        const int base = T - 1 - (q0 + 15) + kb;
        for (int ks = 0; ks < KS; ks++) {
            const int off = h * DK + ks * 16;
            auto pos = [&](int r) -> const bf16* { return r >= 0 && r < npos ? p + (size_t)r * D + off : nullptr; };
            const FragB kf = frag_rows_b(lane, [&](int r) { return kb + r < T ? qkv + (size_t)(kb + r) * QKV + D + off : nullptr; });
            sc = mma(qu[ks], kf, sc);
            b0 = mma(qv[ks], frag_rows_b(lane, [&](int r) { return pos(base + r); }), b0);
            b1 = mma(qv[ks], frag_rows_b(lane, [&](int r) { return pos(base + 16 + r); }), b1);
        }
        for (int i = 0; i < 8; i++) {
            Bd[acc_row(lane, i)][acc_col(lane, i)] = b0[i];
            Bd[acc_row(lane, i)][16 + acc_col(lane, i)] = b1[i];
        }
        for (int j = lane; j < 16 * DK / 8; j += 32) {
            const int kr = j / (DK / 8), dv = (j - kr * (DK / 8)) * 8, kk = kb + kr;
            *(uint4*)&Vs[kr][dv] = kk < T ? *(const uint4*)(qkv + (size_t)kk * QKV + 2 * D + h * DK + dv) : uint4{0, 0, 0, 0};
        }
        __syncthreads();
        Acc v;
        for (int i = 0; i < 8; i++) {
            const int li = acc_row(lane, i), col = acc_col(lane, i);
            const bool ok = kb + col < T && q0 + li < T;
            v[i] = ok ? (sc[i] + Bd[li][col - li + 15]) * scale : NEG_INF;
        }
        const Acc mx = row_max(v);
        Acc pr;
        float alpha[8];
        for (int i = 0; i < 8; i++) {
            const float mn = fmaxf(m[i], mx[i]);
            pr[i] = mn == NEG_INF ? 0.f : expf(v[i] - mn);
            alpha[i] = mn == NEG_INF ? 1.f : expf(m[i] - mn);
            m[i] = mn;
        }
        const Acc ps = row_sum(pr);
        for (int i = 0; i < 8; i++) {
            l[i] = l[i] * alpha[i] + ps[i];
            for (int nt = 0; nt < KS; nt++) o[nt][i] *= alpha[i];
            Ps[acc_row(lane, i)][acc_col(lane, i)] = b(pr[i]);
        }
        __syncthreads();
        const FragA pf = frag_lds_a(&Ps[0][0], 24, lane);
        for (int nt = 0; nt < KS; nt++)
            o[nt] = mma(pf, frag_at_b(lane, [&](int r, int k) { return Vs[k][nt * 16 + r]; }), o[nt]);
        __syncthreads();
    }
    for (int i = 0; i < 8; i++) {
        const int row = q0 + acc_row(lane, i), col = acc_col(lane, i);
        if (row >= T) continue;
        const float inv = l[i] > 0.f ? 1.f / l[i] : 0.f;
        for (int nt = 0; nt < KS; nt++) out[(size_t)row * D + h * DK + nt * 16 + col] = b(o[nt][i] * inv);
    }
}

// ---- conformer convolution module middle: GLU, depthwise conv (batch norm folded), SiLU ----

__global__ void glu_dwconv_silu_kernel(const bf16* __restrict__ g, int T, const float* __restrict__ w,
                                       const float* __restrict__ bias, bf16* out) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * D) return;
    const int c = idx % D, t = idx / D;
    float acc = bias[c];
    for (int k = 0; k < 9; k++) {
        const int ti = t + k - 4;
        if (ti < 0 || ti >= T) continue;
        const float glu = f(b(f(g[(size_t)ti * 2 * D + c]) * sigm(f(g[(size_t)ti * 2 * D + D + c]))));
        acc = fmaf(w[c * 9 + k], glu, acc);
    }
    out[idx] = b(acc * sigm(acc));
}

// ---- TDT decoder ----

// 4 units per block (1 warp per unit): vectorized uint2/float4 loads, wave_sum, zero __syncthreads().
__global__ __launch_bounds__(128) void lstm_step_kernel(const bf16* __restrict__ x, const float* __restrict__ h,
                                                        const float* __restrict__ c, const bf16* __restrict__ w_ih,
                                                        const bf16* __restrict__ w_hh, const float* __restrict__ bias,
                                                        float* h_out, float* c_out, bf16* h_bf16) {
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    const int unit = blockIdx.x * 4 + wave;
    if (unit >= PRED) return;
    float gate[4] = {0.f, 0.f, 0.f, 0.f};
    const uint2* xv = (const uint2*)x;
    const float4* hv = (const float4*)h;
    for (int k4 = lane; k4 < PRED / 4; k4 += 32) {
        const uint2 xw = xv[k4];
        const float4 hf = hv[k4];
        const float x0 = __uint_as_float(xw.x << 16), x1 = __uint_as_float(xw.x & 0xffff0000u);
        const float x2 = __uint_as_float(xw.y << 16), x3 = __uint_as_float(xw.y & 0xffff0000u);
        #pragma unroll
        for (int g = 0; g < 4; g++) {
            const int row = g * PRED + unit;
            const uint2 wi = ((const uint2*)(w_ih + (size_t)row * PRED))[k4];
            const uint2 wh = ((const uint2*)(w_hh + (size_t)row * PRED))[k4];
            float a = gate[g];
            a = fmaf(__uint_as_float(wi.x << 16), x0, fmaf(__uint_as_float(wh.x << 16), hf.x, a));
            a = fmaf(__uint_as_float(wi.x & 0xffff0000u), x1, fmaf(__uint_as_float(wh.x & 0xffff0000u), hf.y, a));
            a = fmaf(__uint_as_float(wi.y << 16), x2, fmaf(__uint_as_float(wh.y << 16), hf.z, a));
            a = fmaf(__uint_as_float(wi.y & 0xffff0000u), x3, fmaf(__uint_as_float(wh.y & 0xffff0000u), hf.w, a));
            gate[g] = a;
        }
    }
    #pragma unroll
    for (int g = 0; g < 4; g++) gate[g] = wave_sum(gate[g]) + bias[g * PRED + unit];
    if (lane == 0) {
        const float cn = sigm(gate[1]) * c[unit] + sigm(gate[0]) * tanhf(gate[2]);
        const float hn = sigm(gate[3]) * tanhf(cn);
        c_out[unit] = cn;
        h_out[unit] = hn;
        h_bf16[unit] = b(hn);
    }
}

__global__ __launch_bounds__(128) void linear640_kernel(const float* __restrict__ h, const bf16* __restrict__ w,
                                                        const bf16* __restrict__ bias, float* out) {
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    const int j = blockIdx.x * 4 + wave;
    if (j >= PRED) return;
    const float4* hv = (const float4*)h;
    const uint2* wv = (const uint2*)(w + (size_t)j * PRED);
    float acc = 0.f;
    for (int k4 = lane; k4 < PRED / 4; k4 += 32) {
        const float4 hf = hv[k4];
        const uint2 ww = wv[k4];
        acc = fmaf(__uint_as_float(ww.x << 16), f(b(hf.x)), acc);
        acc = fmaf(__uint_as_float(ww.x & 0xffff0000u), f(b(hf.y)), acc);
        acc = fmaf(__uint_as_float(ww.y << 16), f(b(hf.z)), acc);
        acc = fmaf(__uint_as_float(ww.y & 0xffff0000u), f(b(hf.w)), acc);
    }
    acc = wave_sum(acc);
    if (lane == 0) out[j] = f(b(acc + f(bias[j])));
}

__global__ void joint_window_kernel(const bf16* __restrict__ enc, const float* __restrict__ pred, const int* __restrict__ tT,
                                    int rows, bf16* z) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rows * PRED) return;
    const int t = tT[0] + idx / PRED, j = idx % PRED;
    z[idx] = t < tT[1] ? b(fmaxf(f(b(f(enc[(size_t)t * PRED + j]) + pred[j])), 0.f)) : b(0.f);
}

__global__ __launch_bounds__(256) void token_duration_kernel(const bf16* __restrict__ logits, int* out) {
    __shared__ float bv[8];
    __shared__ int bi[8];
    const int row = blockIdx.x, lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    const bf16* lr = logits + (size_t)row * VOCAB_OUT;
    float best = NEG_INF;
    int arg = 0;
    for (int k = threadIdx.x; k <= BLANK; k += 256) {
        const float v = f(lr[k]);
        if (v > best) { best = v; arg = k; }
    }
    for (int x = 16; x; x >>= 1) {
        const float ov = __shfl_xor(best, x, 32);
        const int oi = __shfl_xor(arg, x, 32);
        if (ov > best || (ov == best && oi < arg)) { best = ov; arg = oi; }
    }
    if (lane == 0) { bv[wave] = best; bi[wave] = arg; }
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int w = 1; w < 8; w++)
            if (bv[w] > best || (bv[w] == best && bi[w] < arg)) { best = bv[w]; arg = bi[w]; }
        int dur = 0;
        float dbest = f(lr[BLANK + 1]);
        for (int d = 1; d < DURATIONS; d++)
            if (f(lr[BLANK + 1 + d]) > dbest) { dbest = f(lr[BLANK + 1 + d]); dur = d; }
        out[2 * row] = arg;
        out[2 * row + 1] = dur;
    }
}

__global__ void embed_kernel(const bf16* __restrict__ table, const int* __restrict__ label, bf16* x) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < PRED) x[i] = table[(size_t)label[0] * PRED + i];
}

}  // namespace

void pk_log_mel(hipStream_t s, const float* pcm, int n, int frames, const float* window512, const float* cos_sin,
                const float* fb, float* out) {
    log_mel_kernel<<<frames, 256, 0, s>>>(pcm, n, window512, cos_sin, fb, out);
}

void pk_normalize(hipStream_t s, const float* mel, int frames, bf16* out) {
    normalize_kernel<<<MELS, 256, 0, s>>>(mel, frames, out);
}

void pk_conv0(hipStream_t s, const bf16* in, int t, const bf16* w, const bf16* bias, bf16* out) {
    const int t_out = (t - 1) / 2 + 1;
    conv0_kernel<<<cdiv(t_out * 64 * 256, 256), 256, 0, s>>>(in, t, w, bias, out, t_out);
}

void pk_dwconv(hipStream_t s, const bf16* in, int t, int f_in, const bf16* w, const bf16* bias, bf16* out) {
    const int t_out = (t - 1) / 2 + 1, f_out = (f_in - 1) / 2 + 1;
    dwconv_kernel<<<cdiv(t_out * f_out * 256, 256), 256, 0, s>>>(in, t, f_in, w, bias, out, t_out, f_out);
}

void pk_relpos_attention(hipStream_t s, const bf16* qkv, const bf16* p, const bf16* u, const bf16* v, int t, bf16* out) {
    relpos_attn_kernel<<<dim3(cdiv(t, 16), HEADS), 32, 0, s>>>(qkv, p, u, v, t, out);
}

void pk_glu_dwconv_silu(hipStream_t s, const bf16* g, int t, const float* w, const float* bias, bf16* out) {
    glu_dwconv_silu_kernel<<<cdiv(t * D, 256), 256, 0, s>>>(g, t, w, bias, out);
}

void pk_lstm_step(hipStream_t s, const bf16* x, const float* h, const float* c, const bf16* w_ih, const bf16* w_hh,
                  const float* bias, float* h_out, float* c_out, bf16* h_bf16) {
    lstm_step_kernel<<<cdiv(PRED, 4), 128, 0, s>>>(x, h, c, w_ih, w_hh, bias, h_out, c_out, h_bf16);
}

void pk_linear640(hipStream_t s, const float* h, const bf16* w, const bf16* bias, float* out) {
    linear640_kernel<<<cdiv(PRED, 4), 128, 0, s>>>(h, w, bias, out);
}

void pk_joint_window(hipStream_t s, const bf16* enc, const float* pred, const int* tT, int rows, bf16* z) {
    joint_window_kernel<<<cdiv(rows * PRED, 256), 256, 0, s>>>(enc, pred, tT, rows, z);
}

void pk_token_duration(hipStream_t s, const bf16* logits, int rows, int* out) {
    token_duration_kernel<<<rows, 256, 0, s>>>(logits, out);
}

void pk_embed(hipStream_t s, const bf16* table, const int* label, bf16* x) {
    embed_kernel<<<cdiv(PRED, 256), 256, 0, s>>>(table, label, x);
}

void pk_pos_enc(hipStream_t s, const float* div, int T, bf16* out) {
    pos_enc_kernel<<<2 * T - 1, 256, 0, s>>>(div, T, out);
}
