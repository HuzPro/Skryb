// Device kernels for Qwen3-ASR, shared by the other native engines: tuned on RDNA 4 (gfx1200, wave32); each card's
// own matrix instruction, or plain multiply-adds, comes in through tile.h.
#include "kernels.h"
#include "tile.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#define NEG_INF (-__builtin_huge_valf())

namespace {

__device__ __forceinline__ float f(bf16 x) { return (float)x; }
__device__ __forceinline__ bf16 b(float x) { return (bf16)x; }
__device__ __forceinline__ float gelu(float x) { return 0.5f * x * (1.f + erff(x * 0.70710678118654752f)); }
__device__ __forceinline__ unsigned fkey(float v) {
    unsigned u = __float_as_uint(v);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
__device__ __forceinline__ float unkey(unsigned k) {
    return __uint_as_float((k & 0x80000000u) ? (k & 0x7fffffffu) : ~k);
}
__device__ __forceinline__ float lo(unsigned w) { return __uint_as_float(w << 16); }
__device__ __forceinline__ float hi(unsigned w) { return __uint_as_float(w & 0xffff0000u); }
__device__ __forceinline__ float dot8(uint4 a, uint4 c, float acc) {
    acc = fmaf(lo(a.x), lo(c.x), acc); acc = fmaf(hi(a.x), hi(c.x), acc);
    acc = fmaf(lo(a.y), lo(c.y), acc); acc = fmaf(hi(a.y), hi(c.y), acc);
    acc = fmaf(lo(a.z), lo(c.z), acc); acc = fmaf(hi(a.z), hi(c.z), acc);
    acc = fmaf(lo(a.w), lo(c.w), acc); acc = fmaf(hi(a.w), hi(c.w), acc);
    return acc;
}
__device__ __forceinline__ float wave_sum(float v) {
    for (int m = 16; m; m >>= 1) v += __shfl_xor(v, m, 32);
    return v;
}
__device__ __forceinline__ float wave_max(float v) {
    for (int m = 16; m; m >>= 1) v = fmaxf(v, __shfl_xor(v, m, 32));
    return v;
}
// Sum over a block of up to 1024 threads; every thread gets the result.
__device__ float block_sum(float v, float* red) {
    v = wave_sum(v);
    int lane = threadIdx.x & 31, wave = threadIdx.x >> 5, waves = (blockDim.x + 31) >> 5;
    __syncthreads();
    if (lane == 0) red[wave] = v;
    __syncthreads();
    float t = 0.f;
    for (int i = 0; i < waves; i++) t += red[i];
    return t;
}

__device__ __forceinline__ bf16 epi_value(const Epi& e, int row, int col, float v) {
    if (e.bias) v += f(e.bias[col]);
    bf16 r = b(v);
    if (e.act == ACT_GELU) r = b(gelu(f(r)));
    else if (e.act == ACT_SILU) r = b(f(r) / (1.f + expf(-f(r))));
    else if (e.act == ACT_RELU) r = b(fmaxf(f(r), 0.f));
    if (e.scale != 1.f) r = b(f(r) * e.scale);
    if (e.res) {
        int rr = e.res_mod ? row % e.res_mod : row;
        r = b(f(r) + f(e.res[(size_t)rr * e.res_ld + col]));
    }
    return r;
}

// ---- GEMM (WMMA) ----

struct DenseA {
    const bf16* a; int lda;
    __device__ uint4 load(int row, int k, int M) const {
        return row < M ? *(const uint4*)(a + (size_t)row * lda + k) : uint4{0, 0, 0, 0};
    }
};

// Implicit im2col for a 3x3 stride-2 pad-1 conv; k = (ky*3 + kx)*480 + ci.
struct ConvA {
    const bf16* in; int ih, iw, oh, ow;
    __device__ uint4 load(int row, int k, int M) const {
        if (row >= M) return uint4{0, 0, 0, 0};
        int per = oh * ow, chunk = row / per, r = row - chunk * per, oy = r / ow, ox = r - oy * ow;
        int tap = k / 480, ci = k - tap * 480, ky = tap / 3, kx = tap - ky * 3;
        int iy = 2 * oy - 1 + ky, ix = 2 * ox - 1 + kx;
        if (iy < 0 || iy >= ih || ix < 0 || ix >= iw) return uint4{0, 0, 0, 0};
        return *(const uint4*)(in + (((size_t)chunk * ih + iy) * iw + ix) * 480 + ci);
    }
};

// Implicit im2col for a kernel-3 pad-1 1D conv over channels-last input; k = tap * C + ci, C a multiple of 8.
struct Conv1dA {
    const bf16* in; int t_in, C, stride;
    __device__ uint4 load(int row, int k, int M) const {
        const int tap = k / C, ci = k - tap * C, it = stride * row - 1 + tap;
        if (row >= M || tap > 2 || it < 0 || it >= t_in) return uint4{0, 0, 0, 0};
        return *(const uint4*)(in + (size_t)it * C + ci);
    }
};

struct DenseW {
    const bf16* w;
    __device__ uint4 load(int n, int k, int N, int K) const {
        return n < N ? *(const uint4*)(w + (size_t)n * K + k) : uint4{0, 0, 0, 0};
    }
};

struct Q8W {
    Q8 w;
    __device__ uint4 load(int n, int k, int N, int K) const {
        if (n >= N) return uint4{0, 0, 0, 0};
        const uint2 qv = *(const uint2*)(w.q + (size_t)n * K + k);
        const float sc = (float)w.s[(size_t)n * (K >> 5) + (k >> 5)];
        auto pack2 = [sc](unsigned word, int shift) {
            const float v0 = (float)(int)(signed char)((word >> shift) & 0xffu) * sc;
            const float v1 = (float)(int)(signed char)((word >> (shift + 8)) & 0xffu) * sc;
            return (unsigned)bf16_bits(b(v0)) | ((unsigned)bf16_bits(b(v1)) << 16);
        };
        return uint4{pack2(qv.x, 0), pack2(qv.x, 16), pack2(qv.y, 0), pack2(qv.y, 16)};
    }
};

struct Q4W {
    Q4 w;
    __device__ uint4 load(int n, int k, int N, int K) const {
        if (n >= N) return uint4{0, 0, 0, 0};
        const unsigned q = ((const unsigned*)w.q)[((size_t)n * K + k) >> 3];
        const float sc = (float)w.s[(size_t)n * (K >> 5) + (k >> 5)];
        auto at = [&](int i) { return (unsigned)bf16_bits(b(sc * (float)((int)((q >> (4 * i)) & 15) - 8))); };
        return uint4{at(0) | (at(1) << 16), at(2) | (at(3) << 16), at(4) | (at(5) << 16), at(6) | (at(7) << 16)};
    }
};

// Block tile BM x BN, K step BK; 8 waves as 2 (M) x 4 (N), each wave (BM/2) x (BN/4).
// grid.z splits K: each split stores its fp32 partials in ws[split], and gemm_finish sums them and applies
// the epilogue (plain stores: fp32 atomics to VRAM are several times slower here).
// swap_mn puts M on grid.x so neighbouring blocks share one weight tile (long inputs read W once).
template <int BM, int BN, int BK, class AL, class WL>
__global__ __launch_bounds__(256) void gemm_kernel(AL A, WL W, int M, int N, int K, int k_split,
                                                   int swap_mn, Epi e, float* ws) {
    constexpr int PAD = BK + 8, WM = BM / 2, WN = BN / 4, TM = WM / 16, TN = WN / 16;
    constexpr int KV = BK / 8, AV = BM * KV / 256, BV = BN * KV / 256;
    __shared__ alignas(16) bf16 As[2][BM][PAD];
    __shared__ alignas(16) bf16 Bs[2][BN][PAD];
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, wm = wave >> 2, wn = wave & 3;
    const int m0 = (swap_mn ? blockIdx.x : blockIdx.y) * BM, n0 = (swap_mn ? blockIdx.y : blockIdx.x) * BN;
    const int k_begin = blockIdx.z * k_split, k_end = min(K, k_begin + k_split);
    Acc acc[TM][TN];
    for (int i = 0; i < TM; i++) for (int j = 0; j < TN; j++) acc[i][j] = Acc{};
    uint4 ra[AV], rb[BV];
    auto gload = [&](int k0) {
        for (int j = 0; j < AV; j++) {
            int idx = tid + j * 256, r = idx / KV, kv = (idx % KV) * 8;
            ra[j] = A.load(m0 + r, k0 + kv, M);
        }
        for (int j = 0; j < BV; j++) {
            int idx = tid + j * 256, r = idx / KV, kv = (idx % KV) * 8, n = n0 + r;
            rb[j] = W.load(n, k0 + kv, N, K);
        }
    };
    auto sstore = [&](int buf) {
        for (int j = 0; j < AV; j++) {
            int idx = tid + j * 256;
            *(uint4*)&As[buf][idx / KV][(idx % KV) * 8] = ra[j];
        }
        for (int j = 0; j < BV; j++) {
            int idx = tid + j * 256;
            *(uint4*)&Bs[buf][idx / KV][(idx % KV) * 8] = rb[j];
        }
    };
    gload(k_begin);
    sstore(0);
    __syncthreads();
    const int nk = (k_end - k_begin) / BK;
    for (int kt = 0; kt < nk; kt++) {
        const int buf = kt & 1;
        if (kt + 1 < nk) gload(k_begin + (kt + 1) * BK);
#ifdef MMA_SOFT
        // Stream 2 k-elements at a time directly from shared memory: keeps live fragments small,
        // eliminating stack frames and register spills on sm_61/sm_75. Unpack B once outside the i loop.
        const int a_row0 = wm * WM + (lane >> 2);
        const int b_col0 = wn * WN + (lane & 3) * 4;
        for (int kk = 0; kk < BK; kk += 2) {
            unsigned av[TM][2];
            float b0[TN][4], b1[TN][4];
            #pragma unroll
            for (int i = 0; i < TM; i++) {
                av[i][0] = *(const unsigned*)&As[buf][a_row0 + i * 16][kk];
                av[i][1] = *(const unsigned*)&As[buf][a_row0 + i * 16 + 8][kk];
            }
            #pragma unroll
            for (int j = 0; j < TN; j++) {
                const int bc = b_col0 + j * 16;
                #pragma unroll
                for (int c = 0; c < 4; c++) {
                    const unsigned bv = *(const unsigned*)&Bs[buf][bc + c][kk];
                    b0[j][c] = lo(bv);
                    b1[j][c] = hi(bv);
                }
            }
            #pragma unroll
            for (int i = 0; i < TM; i++) {
                const float a00 = lo(av[i][0]), a01 = hi(av[i][0]);
                const float a10 = lo(av[i][1]), a11 = hi(av[i][1]);
                #pragma unroll
                for (int j = 0; j < TN; j++) {
                    #pragma unroll
                    for (int c = 0; c < 4; c++) {
                        acc[i][j][c] = fmaf(a01, b1[j][c], fmaf(a00, b0[j][c], acc[i][j][c]));
                        acc[i][j][4 + c] = fmaf(a11, b1[j][c], fmaf(a10, b0[j][c], acc[i][j][4 + c]));
                    }
                }
            }
        }
#else
        for (int kk = 0; kk < BK; kk += 16) {
            FragB bfr[TN];
            #pragma unroll
            for (int j = 0; j < TN; j++) bfr[j] = frag_lds_b(&Bs[buf][wn * WN + j * 16][kk], PAD, lane);
            #pragma unroll
            for (int i = 0; i < TM; i++) {
                const FragA af = frag_lds_a(&As[buf][wm * WM + i * 16][kk], PAD, lane);
                #pragma unroll
                for (int j = 0; j < TN; j++) acc[i][j] = mma(af, bfr[j], acc[i][j]);
            }
        }
#endif
        if (kt + 1 < nk) sstore(buf ^ 1);
        __syncthreads();
    }
#ifdef MMA_NV
    if (!ws && !e.row_map && ((e.ldo | N) & 1) == 0) {
        for (int i = 0; i < TM; i++)
            for (int j = 0; j < TN; j++) {
                #pragma unroll
                for (int t = 0; t < 8; t += 2) {
                    const int row = m0 + wm * WM + i * 16 + acc_row(lane, t);
                    const int col = n0 + wn * WN + j * 16 + acc_col(lane, t);
                    if (row >= M || col >= N) continue;
                    const bf16 r0 = epi_value(e, row, col, acc[i][j][t]);
                    const bf16 r1 = epi_value(e, row, col + 1, acc[i][j][t + 1]);
                    *(unsigned*)(e.out + (size_t)row * e.ldo + col) =
                        (unsigned)bf16_bits(r0) | ((unsigned)bf16_bits(r1) << 16);
                }
            }
        return;
    }
#endif
    for (int i = 0; i < TM; i++)
        for (int j = 0; j < TN; j++) {
            for (int t = 0; t < 8; t++) {
                const int row = m0 + wm * WM + i * 16 + acc_row(lane, t), col = n0 + wn * WN + j * 16 + acc_col(lane, t);
                if (row >= M || col >= N) continue;
                if (ws) {
                    ws[((size_t)blockIdx.z * M + row) * N + col] = acc[i][j][t];
                    continue;
                }
                const bf16 r = epi_value(e, row, col, acc[i][j][t]);
                const int orow = e.row_map ? e.row_map[row] : row;
                if (orow >= 0) e.out[(size_t)orow * e.ldo + col] = r;
            }
        }
}

__global__ void gemm_finish_kernel(const float* __restrict__ ws, int splits, int M, int N, Epi e) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= M * N) return;
    const int row = i / N, col = i - row * N;
    float v = 0.f;
    for (int z = 0; z < splits; z++) v += ws[(size_t)z * M * N + i];
    const bf16 r = epi_value(e, row, col, v);
    const int orow = e.row_map ? e.row_map[row] : row;
    if (orow >= 0) e.out[(size_t)orow * e.ldo + col] = r;
}

// ---- GEMV for M <= 8 rows: weight-bandwidth bound, 2 output columns per wave ----

template <int MR>
__global__ __launch_bounds__(256) void gemv_kernel(const bf16* __restrict__ X, int ldx, int M, const bf16* __restrict__ W,
                                                   int N, int K, Epi e) {
    constexpr int KS = 2048, KV = KS / 8;
    __shared__ uint4 xs[MR * KV];
    __shared__ unsigned long long best[8][MR];
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    const int n0 = blockIdx.x * 16 + wave * 2;
    float acc[2][MR];
    for (int c = 0; c < 2; c++) for (int m = 0; m < MR; m++) acc[c][m] = 0.f;
    for (int k0 = 0; k0 < K; k0 += KS) {
        const int kv_n = min(KS, K - k0) / 8;
        __syncthreads();
        for (int i = threadIdx.x; i < MR * kv_n; i += 256) {
            int m = i / kv_n, kv = i - m * kv_n;
            xs[m * KV + kv] = m < M ? *(const uint4*)(X + (size_t)m * ldx + k0 + kv * 8) : uint4{0, 0, 0, 0};
        }
        __syncthreads();
        const uint4* w0 = (const uint4*)(W + (size_t)min(n0, N - 1) * K + k0);
        const uint4* w1 = (const uint4*)(W + (size_t)min(n0 + 1, N - 1) * K + k0);
        for (int kv = lane; kv < kv_n; kv += 32) {
            uint4 a0 = w0[kv], a1 = w1[kv];
            for (int m = 0; m < MR; m++) {
                uint4 x = xs[m * KV + kv];
                acc[0][m] = dot8(a0, x, acc[0][m]);
                acc[1][m] = dot8(a1, x, acc[1][m]);
            }
        }
    }
    for (int c = 0; c < 2; c++) for (int m = 0; m < MR; m++) acc[c][m] = wave_sum(acc[c][m]);
    if (!e.argmax) {
        if (lane == 0)
            for (int c = 0; c < 2; c++) {
                int n = n0 + c;
                if (n >= N) continue;
                for (int m = 0; m < M && m < MR; m++) {
                    bf16 r = epi_value(e, m, n, acc[c][m]);
                    e.out[(size_t)m * e.ldo + n] = r;
                }
            }
        return;
    }
    if (lane == 0)
        for (int m = 0; m < MR; m++) {
            unsigned long long k = 0;
            for (int c = 0; c < 2; c++) {
                int n = n0 + c;
                if (n >= N) continue;
                unsigned long long key = ((unsigned long long)fkey(f(b(acc[c][m]))) << 32) | (0xffffffffu - (unsigned)n);
                k = key > k ? key : k;
            }
            best[wave][m] = k;
        }
    __syncthreads();
    if (threadIdx.x < MR && threadIdx.x < M) {
        unsigned long long k = 0;
        for (int w = 0; w < 8; w++) k = best[w][threadIdx.x] > k ? best[w][threadIdx.x] : k;
        atomicMax(&e.argmax[threadIdx.x], k);
    }
}

// Fast fp32-output GEMV for M <= 8 rows (Cohere's LM head): 2 output cols/wave, X staged in shared memory.
template <int MR>
__global__ __launch_bounds__(256) void gemv_f32_kernel(const bf16* __restrict__ X, int ldx, int M, const bf16* __restrict__ W,
                                                       int N, int K, float* __restrict__ out) {
    constexpr int KS = 2048, KV = KS / 8;
    __shared__ uint4 xs[MR * KV];
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    const int n0 = blockIdx.x * 16 + wave * 2;
    float acc[2][MR];
    #pragma unroll
    for (int c = 0; c < 2; c++)
        #pragma unroll
        for (int m = 0; m < MR; m++) acc[c][m] = 0.f;
    for (int k0 = 0; k0 < K; k0 += KS) {
        const int kv_n = min(KS, K - k0) / 8;
        __syncthreads();
        for (int i = threadIdx.x; i < MR * kv_n; i += 256) {
            const int m = i / kv_n, kv = i - m * kv_n;
            xs[m * KV + kv] = m < M ? *(const uint4*)(X + (size_t)m * ldx + k0 + kv * 8) : uint4{0, 0, 0, 0};
        }
        __syncthreads();
        const uint4* w0 = (const uint4*)(W + (size_t)min(n0, N - 1) * K + k0);
        const uint4* w1 = (const uint4*)(W + (size_t)min(n0 + 1, N - 1) * K + k0);
        for (int kv = lane; kv < kv_n; kv += 32) {
            const uint4 a0 = w0[kv], a1 = w1[kv];
            #pragma unroll
            for (int m = 0; m < MR; m++) {
                const uint4 x = xs[m * KV + kv];
                acc[0][m] = dot8(a0, x, acc[0][m]);
                acc[1][m] = dot8(a1, x, acc[1][m]);
            }
        }
    }
    #pragma unroll
    for (int c = 0; c < 2; c++)
        #pragma unroll
        for (int m = 0; m < MR; m++) acc[c][m] = wave_sum(acc[c][m]);
    if (lane == 0) {
        #pragma unroll
        for (int c = 0; c < 2; c++) {
            const int n = n0 + c;
            if (n >= N) continue;
            for (int m = 0; m < M && m < MR; m++) out[(size_t)m * N + n] = acc[c][m];
        }
    }
}

// 8-bit GEMV for M == 1: L1-direct zero-LDS, 2 cols/wave (or fused gate+up silu_mul when e.silu_gate is set).
// 4 warps/block on CUDA for finer SM wave balance; 8 warps/block on ROCm.
#ifdef __CUDACC__
constexpr int kGemvM1Waves = 4;
#else
constexpr int kGemvM1Waves = 8;
#endif
__global__ __launch_bounds__(kGemvM1Waves * 32) void gemv_q8_m1_kernel(const bf16* __restrict__ X, Q8 W, int N, int K, Epi e) {
    __shared__ unsigned long long best[kGemvM1Waves];
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    const int groups = K >> 5, hgroups = K >> 4;
    const int n0 = e.silu_gate ? (blockIdx.x * kGemvM1Waves + wave) : (blockIdx.x * (kGemvM1Waves * 2) + wave * 2);
    if (e.silu_gate && n0 >= N) return;
    const int n_a = min(n0, N - 1);
    const int n_b = e.silu_gate ? (n0 + N) : min(n0 + 1, N - 1);
    const uint4* wq0 = (const uint4*)(W.q + (size_t)n_a * K);
    const f16* ws0 = W.s + (size_t)n_a * groups;
    const uint4* wq1 = (const uint4*)(W.q + (size_t)n_b * K);
    const f16* ws1 = W.s + (size_t)n_b * groups;
    float acc0 = 0.f, acc1 = 0.f;
    for (int hg = lane; hg < hgroups; hg += 32) {
        const uint4 q0 = wq0[hg], q1 = wq1[hg];
        const float sc0 = (float)ws0[hg >> 1], sc1 = (float)ws1[hg >> 1];
        const uint4 x0 = *(const uint4*)(X + (hg << 4));
        const uint4 x1 = *(const uint4*)(X + (hg << 4) + 8);
        const unsigned xw[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
        const unsigned w0[4] = {q0.x, q0.y, q0.z, q0.w};
        const unsigned w1[4] = {q1.x, q1.y, q1.z, q1.w};
        float d0 = 0.f, d1 = 0.f;
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            const float xv0 = lo(xw[j * 2]), xv1 = hi(xw[j * 2]);
            const float xv2 = lo(xw[j * 2 + 1]), xv3 = hi(xw[j * 2 + 1]);
            d0 = fmaf((float)(int)(signed char)(w0[j] & 0xffu), xv0, d0);
            d0 = fmaf((float)(int)(signed char)((w0[j] >> 8) & 0xffu), xv1, d0);
            d0 = fmaf((float)(int)(signed char)((w0[j] >> 16) & 0xffu), xv2, d0);
            d0 = fmaf((float)(int)(signed char)(w0[j] >> 24), xv3, d0);
            d1 = fmaf((float)(int)(signed char)(w1[j] & 0xffu), xv0, d1);
            d1 = fmaf((float)(int)(signed char)((w1[j] >> 8) & 0xffu), xv1, d1);
            d1 = fmaf((float)(int)(signed char)((w1[j] >> 16) & 0xffu), xv2, d1);
            d1 = fmaf((float)(int)(signed char)(w1[j] >> 24), xv3, d1);
        }
        acc0 = fmaf(sc0, d0, acc0);
        acc1 = fmaf(sc1, d1, acc1);
    }
    acc0 = wave_sum(acc0);
    acc1 = wave_sum(acc1);
    if (e.silu_gate) {
        if (lane == 0) {
            const float g = f(b(acc0));
            e.out[n0] = b(f(b(g / (1.f + expf(-g)))) * f(b(acc1)));
        }
        return;
    }
    const float acc[2] = {acc0, acc1};
    if (!e.argmax) {
        if (lane == 0)
            for (int c = 0; c < 2; c++)
                if (n0 + c < N) e.out[n0 + c] = epi_value(e, 0, n0 + c, acc[c]);
        return;
    }
    if (lane == 0) {
        unsigned long long k = 0;
        for (int c = 0; c < 2; c++) {
            if (n0 + c >= N) continue;
            unsigned long long key = ((unsigned long long)fkey(f(b(acc[c]))) << 32) | (0xffffffffu - (unsigned)(n0 + c));
            k = key > k ? key : k;
        }
        best[wave] = k;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        unsigned long long k = 0;
        for (int i = 0; i < kGemvM1Waves; i++) k = best[i] > k ? best[i] : k;
        atomicMax(e.argmax, k);
    }
}

// 8-bit GEMV for 2 <= M <= 8 rows: X tiled in shared memory, scale factored outside the 16-element dot
// (matching gemv_q8_m1_kernel's rounding and saving 16 fp32 multiplies per group). 2 cols/wave for MR <= 4.
template <int MR, int COLS>
__global__ __launch_bounds__(256) void gemv_q8_kernel(const bf16* __restrict__ X, int ldx, int M, Q8 W, int N, int K,
                                                      Epi e) {
    constexpr int KS = 1024, KV = KS / 8;
    __shared__ uint4 xs[MR * KV];
    __shared__ unsigned long long best[8][MR];
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int n0 = blockIdx.x * (8 * COLS) + wave * COLS;
    const int groups = K >> 5;
    float acc[COLS][MR];
    #pragma unroll
    for (int c = 0; c < COLS; c++)
        #pragma unroll
        for (int m = 0; m < MR; m++) acc[c][m] = 0.f;
    for (int k0 = 0; k0 < K; k0 += KS) {
        const int kn = min(KS, K - k0), kv_n = kn >> 3, hg_n = kn >> 4;
        __syncthreads();
        for (int i = tid; i < MR * kv_n; i += 256) {
            const int m = i / kv_n, kv = i - m * kv_n;
            xs[m * KV + kv] = m < M ? *(const uint4*)(X + (size_t)m * ldx + k0 + (kv << 3)) : uint4{0, 0, 0, 0};
        }
        __syncthreads();
        const uint4* wq[COLS];
        const f16* ws[COLS];
        #pragma unroll
        for (int c = 0; c < COLS; c++) {
            const int nc = min(n0 + c, N - 1);
            wq[c] = (const uint4*)(W.q + (size_t)nc * K + k0);
            ws[c] = W.s + (size_t)nc * groups + (k0 >> 5);
        }
        for (int hg = lane; hg < hg_n; hg += 32) {
            uint4 qv[COLS];
            float sc[COLS];
            #pragma unroll
            for (int c = 0; c < COLS; c++) {
                qv[c] = wq[c][hg];
                sc[c] = (float)ws[c][hg >> 1];
            }
            float d[COLS][MR];
            #pragma unroll
            for (int c = 0; c < COLS; c++)
                #pragma unroll
                for (int m = 0; m < MR; m++) d[c][m] = 0.f;
            #pragma unroll
            for (int m = 0; m < MR; m++) {
                const uint4 x0 = xs[m * KV + (hg << 1)];
                const uint4 x1 = xs[m * KV + (hg << 1) + 1];
                const unsigned xw[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
                #pragma unroll
                for (int c = 0; c < COLS; c++) {
                    const unsigned qw[4] = {qv[c].x, qv[c].y, qv[c].z, qv[c].w};
                    float dm = d[c][m];
                    #pragma unroll
                    for (int j = 0; j < 4; j++) {
                        dm = fmaf((float)(int)(signed char)(qw[j] & 0xffu), lo(xw[j * 2]), dm);
                        dm = fmaf((float)(int)(signed char)((qw[j] >> 8) & 0xffu), hi(xw[j * 2]), dm);
                        dm = fmaf((float)(int)(signed char)((qw[j] >> 16) & 0xffu), lo(xw[j * 2 + 1]), dm);
                        dm = fmaf((float)(int)(signed char)(qw[j] >> 24), hi(xw[j * 2 + 1]), dm);
                    }
                    d[c][m] = dm;
                }
            }
            #pragma unroll
            for (int c = 0; c < COLS; c++)
                #pragma unroll
                for (int m = 0; m < MR; m++) acc[c][m] = fmaf(sc[c], d[c][m], acc[c][m]);
        }
    }
    #pragma unroll
    for (int c = 0; c < COLS; c++)
        #pragma unroll
        for (int m = 0; m < MR; m++) acc[c][m] = wave_sum(acc[c][m]);
    if (!e.argmax) {
        if (lane == 0)
            #pragma unroll
            for (int c = 0; c < COLS; c++) {
                const int n = n0 + c;
                if (n >= N) continue;
                for (int m = 0; m < M && m < MR; m++) e.out[(size_t)m * e.ldo + n] = epi_value(e, m, n, acc[c][m]);
            }
        return;
    }
    if (lane == 0)
        for (int m = 0; m < MR; m++) {
            unsigned long long k = 0;
            #pragma unroll
            for (int c = 0; c < COLS; c++) {
                const int n = n0 + c;
                if (n >= N) continue;
                const unsigned long long key = ((unsigned long long)fkey(f(b(acc[c][m]))) << 32) | (0xffffffffu - (unsigned)n);
                k = key > k ? key : k;
            }
            best[wave][m] = k;
        }
    __syncthreads();
    if (tid < MR && tid < M) {
        unsigned long long k = 0;
        for (int w = 0; w < 8; w++) k = best[w][tid] > k ? best[w][tid] : k;
        atomicMax(&e.argmax[tid], k);
    }
}

// Fused gate+up + silu_mul for 2 <= M <= 8 rows on Q8 weights: X tiled in shared memory, scale factored outside
// the 16-element dot (matching gemv_q8_m1_kernel).
template <int MR>
__global__ __launch_bounds__(256) void gemv_q8_silu_kernel(const bf16* __restrict__ X, int ldx, int M, Q8 W, int N,
                                                           int K, bf16* out, int ldo) {
    constexpr int KS = 1024, KV = KS / 8;
    __shared__ uint4 xs[MR * KV];
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int n = blockIdx.x * 8 + wave;
    const int groups = K >> 5;
    float ag[MR], au[MR];
    #pragma unroll
    for (int m = 0; m < MR; m++) ag[m] = au[m] = 0.f;
    for (int k0 = 0; k0 < K; k0 += KS) {
        const int kn = min(KS, K - k0), kv_n = kn >> 3, hg_n = kn >> 4;
        __syncthreads();
        for (int i = tid; i < MR * kv_n; i += 256) {
            const int m = i / kv_n, kv = i - m * kv_n;
            xs[m * KV + kv] = m < M ? *(const uint4*)(X + (size_t)m * ldx + k0 + (kv << 3)) : uint4{0, 0, 0, 0};
        }
        __syncthreads();
        if (n < N) {
            const uint4* wqg = (const uint4*)(W.q + (size_t)n * K + k0);
            const f16* wsg = W.s + (size_t)n * groups + (k0 >> 5);
            const uint4* wqu = (const uint4*)(W.q + (size_t)(n + N) * K + k0);
            const f16* wsu = W.s + (size_t)(n + N) * groups + (k0 >> 5);
            for (int hg = lane; hg < hg_n; hg += 32) {
                const uint4 qg = wqg[hg], qu = wqu[hg];
                const float scg = (float)wsg[hg >> 1], scu = (float)wsu[hg >> 1];
                const unsigned wg[4] = {qg.x, qg.y, qg.z, qg.w};
                const unsigned wu[4] = {qu.x, qu.y, qu.z, qu.w};
                #pragma unroll
                for (int m = 0; m < MR; m++) {
                    const uint4 x0 = xs[m * KV + (hg << 1)];
                    const uint4 x1 = xs[m * KV + (hg << 1) + 1];
                    const unsigned xw[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
                    float dg = 0.f, du = 0.f;
                    #pragma unroll
                    for (int j = 0; j < 4; j++) {
                        const float xv0 = lo(xw[j * 2]), xv1 = hi(xw[j * 2]);
                        const float xv2 = lo(xw[j * 2 + 1]), xv3 = hi(xw[j * 2 + 1]);
                        dg = fmaf((float)(int)(signed char)(wg[j] & 0xffu), xv0, dg);
                        dg = fmaf((float)(int)(signed char)((wg[j] >> 8) & 0xffu), xv1, dg);
                        dg = fmaf((float)(int)(signed char)((wg[j] >> 16) & 0xffu), xv2, dg);
                        dg = fmaf((float)(int)(signed char)(wg[j] >> 24), xv3, dg);
                        du = fmaf((float)(int)(signed char)(wu[j] & 0xffu), xv0, du);
                        du = fmaf((float)(int)(signed char)((wu[j] >> 8) & 0xffu), xv1, du);
                        du = fmaf((float)(int)(signed char)((wu[j] >> 16) & 0xffu), xv2, du);
                        du = fmaf((float)(int)(signed char)(wu[j] >> 24), xv3, du);
                    }
                    ag[m] = fmaf(scg, dg, ag[m]);
                    au[m] = fmaf(scu, du, au[m]);
                }
            }
        }
    }
    if (n >= N) return;
    #pragma unroll
    for (int m = 0; m < MR; m++) { ag[m] = wave_sum(ag[m]); au[m] = wave_sum(au[m]); }
    if (lane == 0)
        for (int m = 0; m < M && m < MR; m++) {
            const float g = f(b(ag[m]));
            out[(size_t)m * ldo + n] = b(f(b(g / (1.f + expf(-g)))) * f(b(au[m])));
        }
}

// ---- audio front end ----

// One frame per block: Hann-windowed 400-sample DFT (center, reflect padded), power, mel, log10.
__global__ __launch_bounds__(256) void mel_kernel(const float* __restrict__ pcm, int n, const float* __restrict__ tables,
                                                  const float* __restrict__ filters, float* out, unsigned* gmax) {
    __shared__ float x[400], ct[400], st[400], pw[201], red[8];
    const int t = blockIdx.x, tid = threadIdx.x;
    for (int i = tid; i < 400; i += 256) {
        int s = t * 160 - 200 + i;
        s = s < 0 ? -s : (s >= n ? 2 * (n - 1) - s : s);
        x[i] = pcm[s] * tables[800 + i];
        ct[i] = tables[i];
        st[i] = tables[400 + i];
    }
    __syncthreads();
    if (tid < 201) {
        float re = 0.f, im = 0.f;
        int idx = 0;
        for (int i = 0; i < 400; i++) {
            re = fmaf(x[i], ct[idx], re);
            im = fmaf(x[i], st[idx], im);
            idx += tid;
            if (idx >= 400) idx -= 400;
        }
        pw[tid] = re * re + im * im;
    }
    __syncthreads();
    float v = NEG_INF;
    if (tid < 128) {
        float m = 0.f;
        for (int k = 0; k < 201; k++) m = fmaf(filters[k * 128 + tid], pw[k], m);
        v = log10f(fmaxf(m, 1e-10f));
        out[t * 128 + tid] = v;
    }
    v = wave_max(v);
    if ((tid & 31) == 0) red[tid >> 5] = v;
    __syncthreads();
    if (tid == 0) {
        float mx = red[0];
        for (int i = 1; i < 8; i++) mx = fmaxf(mx, red[i]);
        atomicMax(gmax, fkey(mx));
    }
}

__global__ void mel_finish_kernel(const float* __restrict__ in, int frames, int fpad, const unsigned* gmax, bf16* melT) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 128 * fpad) return;
    int j = i / fpad, t = i - j * fpad;
    float floor_ = unkey(*gmax) - 8.f;
    melT[i] = t < frames ? b((fmaxf(in[t * 128 + j], floor_) + 4.f) / 4.f) : b(0.f);
}

__global__ void conv1_kernel(const bf16* __restrict__ melT, int fpad, int chunk0, int chunks, const bf16* __restrict__ w,
                             const bf16* __restrict__ bias, bf16* out) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= chunks * 3200 * 480) return;
    int co = idx % 480, p = idx / 480, x = p % 50, y = (p / 50) % 64, c = p / 3200;
    const bf16* col = melT + (size_t)(chunk0 + c) * 100;
    float acc = 0.f;
    for (int ky = 0; ky < 3; ky++) {
        int iy = 2 * y - 1 + ky;
        if (iy < 0 || iy >= 128) continue;
        for (int kx = 0; kx < 3; kx++) {
            int ix = 2 * x - 1 + kx;
            if (ix < 0 || ix >= 100) continue;
            acc = fmaf(f(w[co * 9 + ky * 3 + kx]), f(col[(size_t)iy * fpad + ix]), acc);
        }
    }
    out[idx] = b(gelu(f(b(acc + f(bias[co])))));
}

// ---- norms ----

template <int D>
__global__ __launch_bounds__(256) void layer_norm_kernel(const bf16* __restrict__ x, const bf16* __restrict__ w,
                                                         const bf16* __restrict__ bb, bf16* y) {
    constexpr int PER = D / 256;
    __shared__ float red[8];
    const bf16* xr = x + (size_t)blockIdx.x * D;
    float v[PER], s = 0.f;
    for (int i = 0; i < PER; i++) { v[i] = f(xr[threadIdx.x * PER + i]); s += v[i]; }
    const float mean = block_sum(s, red) / D;
    float q = 0.f;
    for (int i = 0; i < PER; i++) { float d = v[i] - mean; q += d * d; }
    const float rstd = rsqrtf(block_sum(q, red) / D + 1e-5f);
    for (int i = 0; i < PER; i++) {
        int c = threadIdx.x * PER + i;
        y[(size_t)blockIdx.x * D + c] = b((v[i] - mean) * rstd * f(w[c]) + f(bb[c]));
    }
}

// Single-warp RMSNorm for small batches (M <= 8): vectorized uint4, zero __syncthreads(), zero shared memory.
template <int D>
__global__ __launch_bounds__(32) void rms_norm_warp_kernel(const bf16* __restrict__ x, int ldx, const bf16* __restrict__ w,
                                                           bf16* y, int groups) {
    constexpr int VECS = D / 256;  // 32 lanes * 8 bf16/uint4 = 256 elements per pass
    const int lane = threadIdx.x, row = blockIdx.x / groups, g = blockIdx.x - row * groups;
    const uint4* xr = (const uint4*)(x + (size_t)row * ldx + g * D);
    const uint4* wg = (const uint4*)(w + g * D);
    uint4* yr = (uint4*)(y + (size_t)blockIdx.x * D);
    uint4 vx[VECS];
    float s = 0.f;
    #pragma unroll
    for (int it = 0; it < VECS; it++) {
        const uint4 xv = xr[it * 32 + lane];
        vx[it] = xv;
        const unsigned xw[4] = {xv.x, xv.y, xv.z, xv.w};
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            const float v0 = lo(xw[i]), v1 = hi(xw[i]);
            s = fmaf(v0, v0, s);
            s = fmaf(v1, v1, s);
        }
    }
    const float r = rsqrtf(wave_sum(s) / (float)D + 1e-6f);
    #pragma unroll
    for (int it = 0; it < VECS; it++) {
        const uint4 xv = vx[it], wv = wg[it * 32 + lane];
        const unsigned xw[4] = {xv.x, xv.y, xv.z, xv.w};
        const unsigned ww[4] = {wv.x, wv.y, wv.z, wv.w};
        unsigned ow[4];
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            const bf16 r0 = b(lo(ww[i]) * f(b(lo(xw[i]) * r)));
            const bf16 r1 = b(hi(ww[i]) * f(b(hi(xw[i]) * r)));
            ow[i] = (unsigned)bf16_bits(r0) | ((unsigned)bf16_bits(r1) << 16);
        }
        yr[it * 32 + lane] = uint4{ow[0], ow[1], ow[2], ow[3]};
    }
}

// Single-warp per-head RMSNorm without RoPE (for cross-attention queries, D = 128).
__global__ __launch_bounds__(32) void head_rms_norm_128_kernel(bf16* q, const bf16* __restrict__ qn, int heads) {
    const int lane = threadIdx.x, r = blockIdx.x, h = blockIdx.y;
    uint2* row = (uint2*)(q + ((size_t)r * heads + h) * 128);
    const uint2 xv = row[lane];
    const uint2 wv = ((const uint2*)qn)[lane];
    const float x0 = lo(xv.x), x1 = hi(xv.x), x2 = lo(xv.y), x3 = hi(xv.y);
    const float s = wave_sum(fmaf(x0, x0, fmaf(x1, x1, fmaf(x2, x2, x3 * x3))));
    const float rr = rsqrtf(s / 128.f + 1e-6f);
    const bf16 o0 = b(lo(wv.x) * f(b(x0 * rr)));
    const bf16 o1 = b(hi(wv.x) * f(b(x1 * rr)));
    const bf16 o2 = b(lo(wv.y) * f(b(x2 * rr)));
    const bf16 o3 = b(hi(wv.y) * f(b(x3 * rr)));
    row[lane] = uint2{(unsigned)bf16_bits(o0) | ((unsigned)bf16_bits(o1) << 16),
                      (unsigned)bf16_bits(o2) | ((unsigned)bf16_bits(o3) << 16)};
}

// One block per (row, group): each group of D columns is normalised on its own, with its own slice of w.
template <int D>
__global__ __launch_bounds__(256) void rms_norm_kernel(const bf16* __restrict__ x, int ldx, const bf16* __restrict__ w, bf16* y,
                                                       int groups) {
    constexpr int PER = D / 256;
    __shared__ float red[8];
    const int row = blockIdx.x / groups, g = blockIdx.x - row * groups;
    const bf16* xr = x + (size_t)row * ldx + g * D;
    const bf16* wg = w + g * D;
    float v[PER], s = 0.f;
    if constexpr (PER == 8) {
        const uint4 xv = ((const uint4*)xr)[threadIdx.x];
        const unsigned xw[4] = {xv.x, xv.y, xv.z, xv.w};
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            v[2 * i] = lo(xw[i]);
            v[2 * i + 1] = hi(xw[i]);
            s = fmaf(v[2 * i], v[2 * i], s);
            s = fmaf(v[2 * i + 1], v[2 * i + 1], s);
        }
        const float r = rsqrtf(block_sum(s, red) / D + 1e-6f);
        const uint4 wv = ((const uint4*)wg)[threadIdx.x];
        const unsigned ww[4] = {wv.x, wv.y, wv.z, wv.w};
        unsigned ow[4];
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            const bf16 r0 = b(lo(ww[i]) * f(b(v[2 * i] * r)));
            const bf16 r1 = b(hi(ww[i]) * f(b(v[2 * i + 1] * r)));
            ow[i] = (unsigned)bf16_bits(r0) | ((unsigned)bf16_bits(r1) << 16);
        }
        ((uint4*)(y + (size_t)blockIdx.x * D))[threadIdx.x] = uint4{ow[0], ow[1], ow[2], ow[3]};
    } else {
        for (int i = 0; i < PER; i++) { v[i] = f(xr[threadIdx.x * PER + i]); s += v[i] * v[i]; }
        const float r = rsqrtf(block_sum(s, red) / D + 1e-6f);
        for (int i = 0; i < PER; i++) {
            int c = threadIdx.x * PER + i;
            y[(size_t)blockIdx.x * D + c] = b(f(wg[c]) * f(b(v[i] * r)));
        }
    }
}

// Where decoder rows belong: behind each other in one text, or each in a text of its own.
struct InTurn {
    bf16 *kc, *vc;
    int pos0;
    const int* pos_ptr;
    __device__ int pos(int r) const { return (pos_ptr ? (*pos_ptr + pos0) : pos0) + r; }
    __device__ bf16* k(int) const { return kc; }
    __device__ bf16* v(int) const { return vc; }
};
struct Apart {
    Rows at;
    __device__ int pos(int r) const { return at.pos[r]; }
    __device__ bf16* k(int r) const { return at.k[r]; }
    __device__ bf16* v(int r) const { return at.v[r]; }
};

// grid (rows, qh + 2 kvh): query heads, then key heads, then value heads; block D = head_dim. Each row of
// qkv is [qh][D] [kvh][D] [kvh][D]; keys and values land in the caches. NORM: a per-head RMSNorm first.
// The norm is a template switch, not a runtime branch: as a branch it changed the code Qwen3-ASR runs, and 3 of
// 24 clips transcribed differently.
template <bool NORM, int D, class AT>
__global__ __launch_bounds__(D) void qk_norm_rope_kernel(bf16* qkv, const bf16* __restrict__ qn, const bf16* __restrict__ kn,
                                                         AT at, const float* __restrict__ inv_freq, int qh, int kvh) {
    constexpr int HALF = D / 2;
    __shared__ float red[D / 32], ys[D];
    const int r = blockIdx.x, slot = blockIdx.y, d = threadIdx.x, pos = at.pos(r), kvw = kvh * D;
    bf16* row = qkv + (size_t)r * (qh + 2 * kvh) * D;
    if (slot >= qh + kvh) {
        const int h = slot - qh - kvh;
        at.v(r)[(size_t)pos * kvw + h * D + d] = row[(qh + kvh) * D + h * D + d];
        return;
    }
    const float x = f(row[slot * D + d]);
    float y = x;
    if constexpr (NORM) {
        const float rr = rsqrtf(block_sum(x * x, red) / (float)D + 1e-6f);
        y = f(b(f(slot < qh ? qn[d] : kn[d]) * f(b(x * rr))));
    }
    ys[d] = y;
    __syncthreads();
    const float partner = d < HALF ? -ys[d + HALF] : ys[d - HALF];
    const float fr = (float)pos * inv_freq[d % HALF];
    const float c = f(b(cosf(fr))), s = f(b(sinf(fr)));
    const bf16 out = b(f(b(y * c)) + f(b(partner * s)));
    if (slot < qh) row[slot * D + d] = out;
    else at.k(r)[(size_t)pos * kvw + (slot - qh) * D + d] = out;
}

// ---- attention: one wave per (16 query rows, head), online softmax over 16-key tiles ----

template <int D>
__global__ __launch_bounds__(32) void attn_kernel(AttnArgs a) {
    constexpr int KS = D / 16;
    __shared__ alignas(16) bf16 Ps[16][24];
    __shared__ alignas(16) bf16 Vs[16][D + 8];
    const int lane = threadIdx.x, h = blockIdx.y, kvh = h / a.group;
    const AttnTile t = a.tiles[blockIdx.x];
    const bf16* Q = a.q + h * a.q_hs;
    const bf16* Kp = a.k + kvh * a.k_hs;
    const bf16* Vp = a.v + kvh * a.v_hs;
    FragA qf[KS];
    for (int ks = 0; ks < KS; ks++)
        qf[ks] = frag_rows_a(lane, [&](int r) { return t.q0 + r < t.q1 ? Q + (size_t)(t.q0 + r) * a.q_rs + ks * 16 : nullptr; });
    Acc o[KS];
    for (int ks = 0; ks < KS; ks++) o[ks] = Acc{};
    float m[8], l[8];
    for (int i = 0; i < 8; i++) { m[i] = NEG_INF; l[i] = 0.f; }
    int kend = t.k1;
    if (a.causal) kend = min(kend, t.q1 + a.pos_off);
    for (int kb = t.k0; kb < kend; kb += 16) {
        Acc s = Acc{};
        for (int ks = 0; ks < KS; ks++) {
            const FragB kf = frag_rows_b(lane, [&](int r) { return kb + r < kend ? Kp + (size_t)(kb + r) * a.k_rs + ks * 16 : nullptr; });
            s = mma(qf[ks], kf, s);
        }
        for (int j = lane; j < 16 * D / 8; j += 32) {
            int kr = j / (D / 8), dv = (j - kr * (D / 8)) * 8, kk = kb + kr;
            *(uint4*)&Vs[kr][dv] = kk < kend ? *(const uint4*)(Vp + (size_t)kk * a.v_rs + dv) : uint4{0, 0, 0, 0};
        }
        Acc v;
        for (int i = 0; i < 8; i++) {
            const int qr = t.q0 + acc_row(lane, i), key = kb + acc_col(lane, i);
            const bool ok = key < kend && (!a.causal || key <= qr + a.pos_off);
            v[i] = ok ? s[i] * a.scale : NEG_INF;
        }
        const Acc mx = row_max(v);
        Acc p;
        float alpha[8];
        for (int i = 0; i < 8; i++) {
            const float mn = fmaxf(m[i], mx[i]);
            p[i] = mn == NEG_INF ? 0.f : expf(v[i] - mn);
            alpha[i] = mn == NEG_INF ? 1.f : expf(m[i] - mn);
            m[i] = mn;
        }
        const Acc ps = row_sum(p);
        for (int i = 0; i < 8; i++) {
            l[i] = l[i] * alpha[i] + ps[i];
            for (int ks = 0; ks < KS; ks++) o[ks][i] *= alpha[i];
            Ps[acc_row(lane, i)][acc_col(lane, i)] = b(p[i]);
        }
        __syncthreads();
        const FragA pf = frag_lds_a(&Ps[0][0], 24, lane);
        for (int nt = 0; nt < KS; nt++)
            o[nt] = mma(pf, frag_at_b(lane, [&](int r, int k) { return Vs[k][nt * 16 + r]; }), o[nt]);
        __syncthreads();
    }
    if (a.part_o) {
        const size_t base = ((size_t)blockIdx.x * a.n_heads + h) * 16;
        for (int i = 0; i < 8; i++) {
            const size_t r = base + acc_row(lane, i);
            const int col = acc_col(lane, i);
            for (int nt = 0; nt < KS; nt++) a.part_o[r * D + nt * 16 + col] = o[nt][i];
            if (col == 0) { a.part_ml[r * 2] = m[i]; a.part_ml[r * 2 + 1] = l[i]; }
        }
        return;
    }
    for (int i = 0; i < 8; i++) {
        const int row = t.q0 + acc_row(lane, i), col = acc_col(lane, i);
        if (row >= t.q1) continue;
        const float inv = l[i] > 0.f ? 1.f / l[i] : 0.f;
        for (int nt = 0; nt < KS; nt++) a.o[(size_t)row * a.o_rs + h * a.o_hs + nt * 16 + col] = b(o[nt][i] * inv);
    }
}

// grid (rows, heads), block D. A split holding only masked keys has m = -inf and adds exactly nothing,
// so the result does not depend on how many trailing splits a call happens to include.
// APART: every row has tiles of its own, the first one of each row come first, then the second ones.
template <int D, bool APART>
__global__ __launch_bounds__(D) void attn_combine_kernel(AttnArgs a, int splits) {
    const int r = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    auto part = [&](int sp) { return ((size_t)(APART ? sp * (a.n_tiles / splits) + r : sp) * a.n_heads + h) * 16 + r; };
    float mx = NEG_INF;
    for (int sp = 0; sp < splits; sp++) mx = fmaxf(mx, a.part_ml[part(sp) * 2]);
    float lsum = 0.f, osum = 0.f;
    for (int sp = 0; sp < splits; sp++) {
        const size_t i = part(sp);
        const float m = a.part_ml[i * 2];
        if (m == NEG_INF) continue;
        const float wgt = expf(m - mx);
        lsum += wgt * a.part_ml[i * 2 + 1];
        osum += wgt * a.part_o[i * D + d];
    }
    const float inv = lsum > 0.f ? 1.f / lsum : 0.f;
    a.o[(size_t)r * a.o_rs + h * a.o_hs + d] = b(osum * inv);
}

// One key of a split for one row: the softmax so far, as its highest score m, the sum l of exp(score - m) and the
// output o weighted with them.
__device__ __forceinline__ void take_key(float dot, uint2 vv, float& m, float& l, float& o0, float& o1, float& o2, float& o3) {
    const float mn = fmaxf(m, dot);
    const float alpha = (m == NEG_INF) ? 0.f : expf(m - mn);
    const float p = expf(dot - mn);
    l = l * alpha + p;
    m = mn;
    o0 = fmaf(p, lo(vv.x), o0 * alpha);
    o1 = fmaf(p, hi(vv.x), o1 * alpha);
    o2 = fmaf(p, lo(vv.y), o2 * alpha);
    o3 = fmaf(p, hi(vv.y), o3 * alpha);
}

// Split-key causal decode attention for head_dim = 128: grid (kDecSplits, q_heads), 1 wave (32 lanes)/block.
// All M <= 8 query rows share every K and V load, giving 256 blocks across all CUs for any sequence length
// and working inside one static HIP/CUDA graph via device-resident *pos_ptr.
template <int MR>
__global__ __launch_bounds__(32) void decode_attn_split_kernel(AttnArgs a, int rows, const int* __restrict__ pos_ptr) {
    const int lane = threadIdx.x, sp = blockIdx.x, h = blockIdx.y, kvh = h / a.group;
    const int pos0 = pos_ptr ? (*pos_ptr + a.pos_off) : a.pos_off;
    const int kv_len = pos0 + rows;
    const int d0 = lane * 4;
    float q0[MR], q1[MR], q2[MR], q3[MR];
    float o0[MR], o1[MR], o2[MR], o3[MR];
    float m[MR], l[MR];
    #pragma unroll
    for (int r = 0; r < MR; r++) {
        const int rr = r < rows ? r : 0;
        const uint2 qv = *(const uint2*)(a.q + (size_t)rr * a.q_rs + h * a.q_hs + d0);
        q0[r] = lo(qv.x) * a.scale; q1[r] = hi(qv.x) * a.scale;
        q2[r] = lo(qv.y) * a.scale; q3[r] = hi(qv.y) * a.scale;
        o0[r] = o1[r] = o2[r] = o3[r] = 0.f;
        m[r] = NEG_INF; l[r] = 0.f;
    }
    const bf16* Kp = a.k + kvh * a.k_hs;
    const bf16* Vp = a.v + kvh * a.v_hs;
    for (int k = sp; k < kv_len; k += kDecSplits) {
        const uint2 kv = *(const uint2*)(Kp + (size_t)k * a.k_rs + d0);
        const uint2 vv = *(const uint2*)(Vp + (size_t)k * a.v_rs + d0);
        const float k0 = lo(kv.x), k1 = hi(kv.x), k2 = lo(kv.y), k3 = hi(kv.y);
        #pragma unroll
        for (int r = 0; r < MR; r++) {
            if (r >= rows || k > pos0 + r) continue;
            const float dot = fmaf(q0[r], k0, fmaf(q1[r], k1, fmaf(q2[r], k2, q3[r] * k3)));
            take_key(wave_sum(dot), vv, m[r], l[r], o0[r], o1[r], o2[r], o3[r]);
        }
    }
    for (int r = 0; r < MR && r < rows; r++) {
        const size_t slot = ((size_t)sp * a.n_heads + h) * rows + r;
        float* po = a.part_o + slot * 128 + d0;
        po[0] = o0[r]; po[1] = o1[r]; po[2] = o2[r]; po[3] = o3[r];
        if (lane == 0) {
            a.part_ml[slot * 2] = m[r];
            a.part_ml[slot * 2 + 1] = l[r];
        }
    }
}

// The same for rows of several texts: every row reads keys and values of its own. All loads of a step come first, so
// that the card waits once for them, and past the end of a shorter text a row reads its last key again and drops it.
template <int MR>
__global__ __launch_bounds__(32) void decode_attn_apart_kernel(AttnArgs a, Rows at, int rows) {
    const int lane = threadIdx.x, sp = blockIdx.x, h = blockIdx.y, kvh = h / a.group;
    const int d0 = lane * 4;
    float q0[MR], q1[MR], q2[MR], q3[MR];
    float o0[MR], o1[MR], o2[MR], o3[MR];
    float m[MR], l[MR];
    int last = 0;
    #pragma unroll
    for (int r = 0; r < MR; r++) {
        const int rr = r < rows ? r : 0;
        const uint2 qv = *(const uint2*)(a.q + (size_t)rr * a.q_rs + h * a.q_hs + d0);
        q0[r] = lo(qv.x) * a.scale; q1[r] = hi(qv.x) * a.scale;
        q2[r] = lo(qv.y) * a.scale; q3[r] = hi(qv.y) * a.scale;
        o0[r] = o1[r] = o2[r] = o3[r] = 0.f;
        m[r] = NEG_INF; l[r] = 0.f;
        last = max(last, at.pos[rr]);
    }
    for (int k = sp; k <= last; k += kDecSplits) {
        uint2 kv[MR], vv[MR];
        #pragma unroll
        for (int r = 0; r < MR; r++) {
            const int rr = r < rows ? r : 0;
            const size_t from = (size_t)min(k, at.pos[rr]);
            kv[r] = *(const uint2*)(at.k[rr] + from * a.k_rs + kvh * a.k_hs + d0);
            vv[r] = *(const uint2*)(at.v[rr] + from * a.v_rs + kvh * a.v_hs + d0);
        }
        #pragma unroll
        for (int r = 0; r < MR; r++) {
            if (r >= rows || k > at.pos[r]) continue;
            const float k0 = lo(kv[r].x), k1 = hi(kv[r].x), k2 = lo(kv[r].y), k3 = hi(kv[r].y);
            const float dot = fmaf(q0[r], k0, fmaf(q1[r], k1, fmaf(q2[r], k2, q3[r] * k3)));
            take_key(wave_sum(dot), vv[r], m[r], l[r], o0[r], o1[r], o2[r], o3[r]);
        }
    }
    for (int r = 0; r < MR && r < rows; r++) {
        const size_t slot = ((size_t)sp * a.n_heads + h) * rows + r;
        float* po = a.part_o + slot * 128 + d0;
        po[0] = o0[r]; po[1] = o1[r]; po[2] = o2[r]; po[3] = o3[r];
        if (lane == 0) {
            a.part_ml[slot * 2] = m[r];
            a.part_ml[slot * 2 + 1] = l[r];
        }
    }
}

__global__ __launch_bounds__(128) void decode_attn_combine_kernel(AttnArgs a, int rows) {
    const int r = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    float mx = NEG_INF;
    #pragma unroll
    for (int sp = 0; sp < kDecSplits; sp++)
        mx = fmaxf(mx, a.part_ml[(((size_t)sp * a.n_heads + h) * rows + r) * 2]);
    float lsum = 0.f, osum = 0.f;
    #pragma unroll
    for (int sp = 0; sp < kDecSplits; sp++) {
        const size_t slot = ((size_t)sp * a.n_heads + h) * rows + r;
        const float ms = a.part_ml[slot * 2];
        if (ms == NEG_INF) continue;
        const float wt = expf(ms - mx);
        lsum += wt * a.part_ml[slot * 2 + 1];
        osum = fmaf(wt, a.part_o[slot * 128 + d], osum);
    }
    const float inv = lsum > 0.f ? 1.f / lsum : 0.f;
    a.o[(size_t)r * a.o_rs + h * a.o_hs + d] = b(osum * inv);
}

// Split-key non-causal cross-attention for head_dim = 128, M <= 8 rows: 16 splits x n_heads blocks fill all SMs.
template <int MR>
__global__ __launch_bounds__(32) void cross_attn_split_kernel(AttnArgs a, int rows, int fixed_kv,
                                                              const int* __restrict__ kv_len_ptr) {
    const int lane = threadIdx.x, sp = blockIdx.x, h = blockIdx.y, kvh = h / a.group;
    const int kv_len = kv_len_ptr ? *kv_len_ptr : fixed_kv;
    const int d0 = lane * 4;
    float q0[MR], q1[MR], q2[MR], q3[MR];
    float o0[MR], o1[MR], o2[MR], o3[MR];
    float m[MR], l[MR];
    #pragma unroll
    for (int r = 0; r < MR; r++) {
        const int rr = r < rows ? r : 0;
        const uint2 qv = *(const uint2*)(a.q + (size_t)rr * a.q_rs + h * a.q_hs + d0);
        q0[r] = lo(qv.x) * a.scale; q1[r] = hi(qv.x) * a.scale;
        q2[r] = lo(qv.y) * a.scale; q3[r] = hi(qv.y) * a.scale;
        o0[r] = o1[r] = o2[r] = o3[r] = 0.f;
        m[r] = NEG_INF; l[r] = 0.f;
    }
    const bf16* Kp = a.k + kvh * a.k_hs;
    const bf16* Vp = a.v + kvh * a.v_hs;
    for (int k = sp; k < kv_len; k += kDecSplits) {
        const uint2 kv = *(const uint2*)(Kp + (size_t)k * a.k_rs + d0);
        const uint2 vv = *(const uint2*)(Vp + (size_t)k * a.v_rs + d0);
        const float k0 = lo(kv.x), k1 = hi(kv.x), k2 = lo(kv.y), k3 = hi(kv.y);
        #pragma unroll
        for (int r = 0; r < MR; r++) {
            if (r >= rows) continue;
            const float dot = fmaf(q0[r], k0, fmaf(q1[r], k1, fmaf(q2[r], k2, q3[r] * k3)));
            take_key(wave_sum(dot), vv, m[r], l[r], o0[r], o1[r], o2[r], o3[r]);
        }
    }
    for (int r = 0; r < MR && r < rows; r++) {
        const size_t slot = ((size_t)sp * a.n_heads + h) * rows + r;
        float* po = a.part_o + slot * 128 + d0;
        po[0] = o0[r]; po[1] = o1[r]; po[2] = o2[r]; po[3] = o3[r];
        if (lane == 0) {
            a.part_ml[slot * 2] = m[r];
            a.part_ml[slot * 2 + 1] = l[r];
        }
    }
}

// Split-key non-causal cross-attention for rows of several texts: row r attends to [0, at.pos[r]) of at.k[r]/at.v[r].
template <int MR>
__global__ __launch_bounds__(32) void cross_attn_apart_kernel(AttnArgs a, Rows at, int rows) {
    const int lane = threadIdx.x, sp = blockIdx.x, h = blockIdx.y, kvh = h / a.group;
    const int d0 = lane * 4;
    float q0[MR], q1[MR], q2[MR], q3[MR];
    float o0[MR], o1[MR], o2[MR], o3[MR];
    float m[MR], l[MR];
    int max_len = 0;
    #pragma unroll
    for (int r = 0; r < MR; r++) {
        const int rr = r < rows ? r : 0;
        const uint2 qv = *(const uint2*)(a.q + (size_t)rr * a.q_rs + h * a.q_hs + d0);
        q0[r] = lo(qv.x) * a.scale; q1[r] = hi(qv.x) * a.scale;
        q2[r] = lo(qv.y) * a.scale; q3[r] = hi(qv.y) * a.scale;
        o0[r] = o1[r] = o2[r] = o3[r] = 0.f;
        m[r] = NEG_INF; l[r] = 0.f;
        max_len = max(max_len, at.pos[rr]);
    }
    for (int k = sp; k < max_len; k += kDecSplits) {
        uint2 kv[MR], vv[MR];
        #pragma unroll
        for (int r = 0; r < MR; r++) {
            const int rr = r < rows ? r : 0;
            const int len = at.pos[rr];
            const size_t from = len > 0 ? (size_t)min(k, len - 1) : 0;
            kv[r] = *(const uint2*)(at.k[rr] + from * a.k_rs + kvh * a.k_hs + d0);
            vv[r] = *(const uint2*)(at.v[rr] + from * a.v_rs + kvh * a.v_hs + d0);
        }
        #pragma unroll
        for (int r = 0; r < MR; r++) {
            if (r >= rows || k >= at.pos[r]) continue;
            const float k0 = lo(kv[r].x), k1 = hi(kv[r].x), k2 = lo(kv[r].y), k3 = hi(kv[r].y);
            const float dot = fmaf(q0[r], k0, fmaf(q1[r], k1, fmaf(q2[r], k2, q3[r] * k3)));
            take_key(wave_sum(dot), vv[r], m[r], l[r], o0[r], o1[r], o2[r], o3[r]);
        }
    }
    for (int r = 0; r < MR && r < rows; r++) {
        const size_t slot = ((size_t)sp * a.n_heads + h) * rows + r;
        float* po = a.part_o + slot * 128 + d0;
        po[0] = o0[r]; po[1] = o1[r]; po[2] = o2[r]; po[3] = o3[r];
        if (lane == 0) {
            a.part_ml[slot * 2] = m[r];
            a.part_ml[slot * 2 + 1] = l[r];
        }
    }
}

// One thread per (row, group of 32).
__global__ void quantize_q4_kernel(const bf16* __restrict__ w, int N, int K, uint4* q, f16* scale) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x, groups = K / 32;
    if (i >= N * groups) return;
    const bf16* src = w + (size_t)i * 32;
    float amax = 0.f;
    for (int j = 0; j < 32; j++) amax = fmaxf(amax, fabsf(f(src[j])));
    const f16 sh = (f16)(amax > 0.f ? amax / 7.f : 1.f);
    const float inv = 1.f / (float)sh;
    unsigned words[4] = {0, 0, 0, 0};
    for (int j = 0; j < 32; j++) {
        int v = (int)rintf(f(src[j]) * inv);
        v = max(-8, min(7, v)) + 8;
        words[j >> 3] |= (unsigned)v << ((j & 7) * 4);
    }
    q[i] = uint4{words[0], words[1], words[2], words[3]};
    scale[i] = sh;
}

__global__ void quantize_q4_from_q8_kernel(Q8 w, int N, int K, uint4* q, f16* scale) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x, groups = K / 32;
    if (i >= N * groups) return;
    const int8_t* src = w.q + (size_t)i * 32;
    const float sc8 = (float)w.s[i];
    int amax = 0;
    for (int j = 0; j < 32; j++) {
        const int a = src[j] < 0 ? -(int)src[j] : (int)src[j];
        if (a > amax) amax = a;
    }
    const f16 sh = (f16)(amax > 0 ? ((float)amax * sc8) / 7.f : 1.f);
    const float inv = sc8 / (float)sh;
    unsigned words[4] = {0, 0, 0, 0};
    for (int j = 0; j < 32; j++) {
        int v = (int)rintf((float)src[j] * inv);
        v = max(-8, min(7, v)) + 8;
        words[j >> 3] |= (unsigned)v << ((j & 7) * 4);
    }
    q[i] = uint4{words[0], words[1], words[2], words[3]};
    scale[i] = sh;
}

// 2 output columns per wave (or fused gate+up silu_mul when e.silu_gate is set); L1-direct X.
__global__ __launch_bounds__(kGemvM1Waves * 32) void gemv_q4_kernel(const bf16* __restrict__ X, Q4 w, int N, int K, Epi e) {
    __shared__ unsigned long long best[kGemvM1Waves];
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5, groups = K >> 5;
    const int n0 = e.silu_gate ? (blockIdx.x * kGemvM1Waves + wave) : (blockIdx.x * (kGemvM1Waves * 2) + wave * 2);
    if (e.silu_gate && n0 >= N) return;
    const int n_a = min(n0, N - 1);
    const int n_b = e.silu_gate ? (n0 + N) : min(n0 + 1, N - 1);
    const uint4* qr0 = w.q + (size_t)n_a * groups;
    const f16* sr0 = w.s + (size_t)n_a * groups;
    const uint4* qr1 = w.q + (size_t)n_b * groups;
    const f16* sr1 = w.s + (size_t)n_b * groups;
    float acc0 = 0.f, acc1 = 0.f;
    for (int g = lane; g < groups; g += 32) {
        const uint4 q0 = qr0[g], q1 = qr1[g];
        const float sc0 = (float)sr0[g], sc1 = (float)sr1[g];
        const uint4* xp = (const uint4*)(X + (g << 5));
        const unsigned w0[4] = {q0.x, q0.y, q0.z, q0.w};
        const unsigned w1[4] = {q1.x, q1.y, q1.z, q1.w};
        float d0 = 0.f, d1 = 0.f;
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            const uint4 xv = xp[j];
            const unsigned u0 = w0[j], u1 = w1[j];
            const float x0 = lo(xv.x), x1 = hi(xv.x), x2 = lo(xv.y), x3 = hi(xv.y);
            const float x4 = lo(xv.z), x5 = hi(xv.z), x6 = lo(xv.w), x7 = hi(xv.w);
            d0 = fmaf((float)((int)(u0 & 15u) - 8), x0, d0);
            d1 = fmaf((float)((int)(u1 & 15u) - 8), x0, d1);
            d0 = fmaf((float)((int)((u0 >> 4) & 15u) - 8), x1, d0);
            d1 = fmaf((float)((int)((u1 >> 4) & 15u) - 8), x1, d1);
            d0 = fmaf((float)((int)((u0 >> 8) & 15u) - 8), x2, d0);
            d1 = fmaf((float)((int)((u1 >> 8) & 15u) - 8), x2, d1);
            d0 = fmaf((float)((int)((u0 >> 12) & 15u) - 8), x3, d0);
            d1 = fmaf((float)((int)((u1 >> 12) & 15u) - 8), x3, d1);
            d0 = fmaf((float)((int)((u0 >> 16) & 15u) - 8), x4, d0);
            d1 = fmaf((float)((int)((u1 >> 16) & 15u) - 8), x4, d1);
            d0 = fmaf((float)((int)((u0 >> 20) & 15u) - 8), x5, d0);
            d1 = fmaf((float)((int)((u1 >> 20) & 15u) - 8), x5, d1);
            d0 = fmaf((float)((int)((u0 >> 24) & 15u) - 8), x6, d0);
            d1 = fmaf((float)((int)((u1 >> 24) & 15u) - 8), x6, d1);
            d0 = fmaf((float)((int)((u0 >> 28) & 15u) - 8), x7, d0);
            d1 = fmaf((float)((int)((u1 >> 28) & 15u) - 8), x7, d1);
        }
        acc0 = fmaf(sc0, d0, acc0);
        acc1 = fmaf(sc1, d1, acc1);
    }
    acc0 = wave_sum(acc0);
    acc1 = wave_sum(acc1);
    if (e.silu_gate) {
        if (lane == 0) {
            const float g = f(b(acc0));
            e.out[n0] = b(f(b(g / (1.f + expf(-g)))) * f(b(acc1)));
        }
        return;
    }
    const float acc[2] = {acc0, acc1};
    if (!e.argmax) {
        if (lane == 0)
            for (int c = 0; c < 2; c++)
                if (n0 + c < N) e.out[n0 + c] = epi_value(e, 0, n0 + c, acc[c]);
        return;
    }
    if (lane == 0) {
        unsigned long long k = 0;
        for (int c = 0; c < 2; c++) {
            if (n0 + c >= N) continue;
            unsigned long long key = ((unsigned long long)fkey(f(b(acc[c]))) << 32) | (0xffffffffu - (unsigned)(n0 + c));
            k = key > k ? key : k;
        }
        best[wave] = k;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        unsigned long long k = 0;
        for (int i = 0; i < kGemvM1Waves; i++) k = best[i] > k ? best[i] : k;
        atomicMax(e.argmax, k);
    }
}

// 4-bit GEMV for 2 <= M <= 8 rows: X tiled in shared memory (BK = 1024, <= 16 KB smem), 4 warps/block,
// 2 output columns per warp (or fused gate+up silu_mul when e.silu_gate is set). Supports per-row argmax.
template <int MR>
__global__ __launch_bounds__(128) void gemv_q4_multi_kernel(const bf16* __restrict__ X, int ldx, int M, Q4 w, int N,
                                                            int K, Epi e) {
    constexpr int KS = 1024, KV = KS / 8;
    __shared__ uint4 xs[MR * KV];
    __shared__ unsigned long long best[4][MR];
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int groups = K >> 5;
    const int n0 = e.silu_gate ? (blockIdx.x * 4 + wave) : (blockIdx.x * 8 + wave * 2);
    const int n_a = min(n0, N - 1);
    const int n_b = e.silu_gate ? (n_a + N) : min(n0 + 1, N - 1);
    float acc0[MR], acc1[MR];
    #pragma unroll
    for (int m = 0; m < MR; m++) acc0[m] = acc1[m] = 0.f;
    for (int k0 = 0; k0 < K; k0 += KS) {
        const int kn = min(KS, K - k0), kv_n = kn >> 3, g_n = kn >> 5;
        __syncthreads();
        for (int i = tid; i < MR * kv_n; i += 128) {
            const int m = i / kv_n, kv = i - m * kv_n;
            xs[m * KV + kv] = m < M ? *(const uint4*)(X + (size_t)m * ldx + k0 + (kv << 3)) : uint4{0, 0, 0, 0};
        }
        __syncthreads();
        const uint4* qr0 = w.q + (size_t)n_a * groups + (k0 >> 5);
        const f16* sr0 = w.s + (size_t)n_a * groups + (k0 >> 5);
        const uint4* qr1 = w.q + (size_t)n_b * groups + (k0 >> 5);
        const f16* sr1 = w.s + (size_t)n_b * groups + (k0 >> 5);
        if (lane < g_n) {
            const uint4 q0 = qr0[lane], q1 = qr1[lane];
            const float sc0 = (float)sr0[lane], sc1 = (float)sr1[lane];
            const unsigned w0[4] = {q0.x, q0.y, q0.z, q0.w};
            const unsigned w1[4] = {q1.x, q1.y, q1.z, q1.w};
            #pragma unroll
            for (int m = 0; m < MR; m++) {
                const uint4* xp = &xs[m * KV + (lane << 2)];
                float d0 = 0.f, d1 = 0.f;
                #pragma unroll
                for (int j = 0; j < 4; j++) {
                    const uint4 xv = xp[j];
                    const unsigned u0 = w0[j], u1 = w1[j];
                    const float x0 = lo(xv.x), x1 = hi(xv.x), x2 = lo(xv.y), x3 = hi(xv.y);
                    const float x4 = lo(xv.z), x5 = hi(xv.z), x6 = lo(xv.w), x7 = hi(xv.w);
                    d0 = fmaf((float)((int)(u0 & 15u) - 8), x0, d0);
                    d1 = fmaf((float)((int)(u1 & 15u) - 8), x0, d1);
                    d0 = fmaf((float)((int)((u0 >> 4) & 15u) - 8), x1, d0);
                    d1 = fmaf((float)((int)((u1 >> 4) & 15u) - 8), x1, d1);
                    d0 = fmaf((float)((int)((u0 >> 8) & 15u) - 8), x2, d0);
                    d1 = fmaf((float)((int)((u1 >> 8) & 15u) - 8), x2, d1);
                    d0 = fmaf((float)((int)((u0 >> 12) & 15u) - 8), x3, d0);
                    d1 = fmaf((float)((int)((u1 >> 12) & 15u) - 8), x3, d1);
                    d0 = fmaf((float)((int)((u0 >> 16) & 15u) - 8), x4, d0);
                    d1 = fmaf((float)((int)((u1 >> 16) & 15u) - 8), x4, d1);
                    d0 = fmaf((float)((int)((u0 >> 20) & 15u) - 8), x5, d0);
                    d1 = fmaf((float)((int)((u1 >> 20) & 15u) - 8), x5, d1);
                    d0 = fmaf((float)((int)((u0 >> 24) & 15u) - 8), x6, d0);
                    d1 = fmaf((float)((int)((u1 >> 24) & 15u) - 8), x6, d1);
                    d0 = fmaf((float)((int)((u0 >> 28) & 15u) - 8), x7, d0);
                    d1 = fmaf((float)((int)((u1 >> 28) & 15u) - 8), x7, d1);
                }
                acc0[m] = fmaf(sc0, d0, acc0[m]);
                acc1[m] = fmaf(sc1, d1, acc1[m]);
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < MR; m++) {
        acc0[m] = wave_sum(acc0[m]);
        acc1[m] = wave_sum(acc1[m]);
    }
    if (e.silu_gate) {
        if (lane == 0 && n0 < N) {
            for (int m = 0; m < M && m < MR; m++) {
                const float g = f(b(acc0[m]));
                e.out[(size_t)m * e.ldo + n0] = b(f(b(g / (1.f + expf(-g)))) * f(b(acc1[m])));
            }
        }
        return;
    }
    if (!e.argmax) {
        if (lane == 0) {
            for (int m = 0; m < M && m < MR; m++) {
                if (n0 < N) e.out[(size_t)m * e.ldo + n0] = epi_value(e, m, n0, acc0[m]);
                if (n0 + 1 < N) e.out[(size_t)m * e.ldo + n0 + 1] = epi_value(e, m, n0 + 1, acc1[m]);
            }
        }
        return;
    }
    if (lane == 0) {
        for (int m = 0; m < MR; m++) {
            unsigned long long k = 0;
            if (n0 < N) {
                unsigned long long key = ((unsigned long long)fkey(f(b(acc0[m]))) << 32) | (0xffffffffu - (unsigned)n0);
                k = key > k ? key : k;
            }
            if (n0 + 1 < N) {
                unsigned long long key = ((unsigned long long)fkey(f(b(acc1[m]))) << 32) | (0xffffffffu - (unsigned)(n0 + 1));
                k = key > k ? key : k;
            }
            best[wave][m] = k;
        }
    }
    __syncthreads();
    if (tid < MR && tid < M) {
        unsigned long long k = 0;
        for (int wv = 0; wv < 4; wv++) k = best[wv][tid] > k ? best[wv][tid] : k;
        atomicMax(&e.argmax[tid], k);
    }
}

// Like embed_kernel, with the token rows read from 4-bit weights.
__global__ void embed_q4_kernel(const int* __restrict__ ids, Q4 table, const bf16* __restrict__ audio, int audio_start,
                                bf16* out, int d) {
    const int r = blockIdx.x, id = ids[r];
    bf16* dst = out + (size_t)r * d;
    if (id < 0) {
        const bf16* src = audio + (size_t)(r - audio_start) * d;
        for (int i = threadIdx.x; i < d; i += blockDim.x) dst[i] = src[i];
        return;
    }
    const int groups = d / 32;
    for (int i = threadIdx.x; i < d; i += blockDim.x) {
        const int g = i >> 5, j = i & 31;
        const uint4 qv = table.q[(size_t)id * groups + g];
        const unsigned qw[4] = {qv.x, qv.y, qv.z, qv.w};
        dst[i] = b((float)table.s[(size_t)id * groups + g] * (float)((int)((qw[j >> 3] >> ((j & 7) * 4)) & 15) - 8));
    }
}

__global__ void embed_q8_kernel(const int* __restrict__ ids, Q8 table, const bf16* __restrict__ audio, int audio_start,
                                bf16* out, int d) {
    const int r = blockIdx.x, id = ids[r];
    bf16* dst = out + (size_t)r * d;
    if (id < 0) {
        const bf16* src = audio + (size_t)(r - audio_start) * d;
        for (int i = threadIdx.x; i < d; i += blockDim.x) dst[i] = src[i];
        return;
    }
    const int groups = d >> 5;
    const int8_t* qrow = table.q + (size_t)id * d;
    const f16* srow = table.s + (size_t)id * groups;
    for (int i = threadIdx.x; i < d; i += blockDim.x) dst[i] = b((float)srow[i >> 5] * (float)qrow[i]);
}

__global__ void silu_mul_kernel(const bf16* __restrict__ gu, bf16* out, int rows, int d) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * d) return;
    int r = i / d, c = i - r * d;
    float g = f(gu[(size_t)r * 2 * d + c]);
    out[i] = b(f(b(g / (1.f + expf(-g)))) * f(gu[(size_t)r * 2 * d + d + c]));
}

__global__ void embed_kernel(const int* __restrict__ ids, const bf16* __restrict__ table, const bf16* __restrict__ audio,
                             int audio_start, bf16* out, int d) {
    const int r = blockIdx.x, id = ids[r];
    const uint4* src = (const uint4*)(id >= 0 ? table + (size_t)id * d : audio + (size_t)(r - audio_start) * d);
    uint4* dst = (uint4*)(out + (size_t)r * d);
    for (int i = threadIdx.x; i < d / 8; i += blockDim.x) dst[i] = src[i];
}

__global__ void argmax_ids_kernel(unsigned long long* keys, int* ids, int rows) {
    int i = threadIdx.x;
    if (i < rows) {
        ids[i] = (int)(0xffffffffu - (unsigned)(keys[i] & 0xffffffffu));
        keys[i] = 0;
    }
}

__global__ __launch_bounds__(256) void pair_logits_kernel(const bf16* __restrict__ x, const bf16* __restrict__ W,
                                                          int id0, int id1, float* out, int d) {
    __shared__ float red[8];
    const int m = blockIdx.x, j = blockIdx.y;
    const bf16* xr = x + (size_t)m * d;
    const bf16* wr = W + (size_t)(j ? id1 : id0) * d;
    float acc = 0.f;
    for (int i = threadIdx.x; i < d; i += 256) acc = fmaf(f(xr[i]), f(wr[i]), acc);
    acc = block_sum(acc, red);
    if (threadIdx.x == 0) out[m * 2 + j] = acc;
}

__global__ __launch_bounds__(256) void pair_logits_q8_kernel(const bf16* __restrict__ x, Q8 W, int id0, int id1,
                                                             float* out, int d) {
    __shared__ float red[8];
    const int m = blockIdx.x, j = blockIdx.y, id = j ? id1 : id0;
    const bf16* xr = x + (size_t)m * d;
    const int8_t* qr = W.q + (size_t)id * d;
    const f16* sr = W.s + (size_t)id * (d >> 5);
    float acc = 0.f;
    for (int i = threadIdx.x; i < d; i += 256) acc = fmaf(f(xr[i]), (float)sr[i >> 5] * (float)qr[i], acc);
    acc = block_sum(acc, red);
    if (threadIdx.x == 0) out[m * 2 + j] = acc;
}

int cdiv(int a, int c) { return (a + c - 1) / c; }

}  // namespace

namespace {

// 128, as tuned on the RX 9060 XT (which HIP counts as 16 units), or four per SM on a bigger RTX card.
int busy_blocks() {
    static const int blocks = [] {
        int units = 0;
        (void)hipDeviceGetAttribute(&units, hipDeviceAttributeMultiprocessorCount, 0);
        return std::max(128, 4 * units);
    }();
    return blocks;
}

// launch_gemm stops splitting at busy_blocks(), so there are never twice as many blocks, of 128x64 sums at most.
size_t most_parts() { return (size_t)2 * busy_blocks() * 128 * 64; }

}  // namespace

void Stream::open() {
    HIP_OK(hipSetDevice(0));
    HIP_OK(hipStreamCreateWithFlags(&s, hipStreamNonBlocking));
    HIP_OK(hipMalloc(&room, most_parts() * sizeof(float)));
}

Stream::~Stream() {
    if (!s) return;
    (void)hipStreamSynchronize(s);
    (void)hipFree(room);
    (void)hipStreamDestroy(s);
}

float* Stream::parts(size_t floats) const {
    if (floats > most_parts()) throw std::runtime_error("no room for the parts of a product");
    return room;
}

namespace {

// Runtime check for GPUs that execute the software-tile GEMM path (sm_61/sm_75, AMD gfx10xx, or MMA_SOFT_LAYOUT).
// Kept runtime (not #ifdef MMA_SOFT) so host and every device arch instantiate identical kernel templates.
bool uses_soft_tiles() {
#ifdef MMA_SOFT_LAYOUT
    return true;
#else
    static const bool soft = [] {
        hipDeviceProp_t prop{};
        if (hipGetDeviceProperties(&prop, 0) != hipSuccess) return false;
#ifdef __CUDACC__
        return prop.major < 8;
#else
        return std::strncmp(prop.gcnArchName, "gfx10", 5) == 0;
#endif
    }();
    return soft;
#endif
}

// Long inputs: 128x128 tiles with M on grid.x. Short ones (dictation prefill): 64-wide column tiles so
// each weight is read once, and K split until enough blocks keep every compute unit busy.
template <class AL, class WL>
void launch_gemm(const Stream& s, const AL& a, const WL& W, int M, int N, int K, const Epi& e) {
    if (M >= 512 || K % 64) {
        gemm_kernel<128, 128, 32><<<dim3(cdiv(M, 128), cdiv(N, 128), 1), 256, 0, s>>>(a, W, M, N, K, K, 1, e, nullptr);
        return;
    }
    const int bm = M > 64 ? 128 : 64, tiles = cdiv(M, bm) * cdiv(N, 64);
    int splits = 1;
    while (tiles * splits < busy_blocks() && K % (splits * 2 * 64) == 0 && K / (splits * 2) >= 512) splits *= 2;
    float* ws = splits > 1 ? s.parts((size_t)splits * M * N) : nullptr;
    const dim3 g(cdiv(N, 64), cdiv(M, bm), splits);
    if (uses_soft_tiles()) {
        if (bm == 128) gemm_kernel<128, 64, 32><<<g, 256, 0, s>>>(a, W, M, N, K, K / splits, 0, e, ws);
        else gemm_kernel<64, 64, 32><<<g, 256, 0, s>>>(a, W, M, N, K, K / splits, 0, e, ws);
    } else {
#ifdef __CUDACC__
        // Its 64-deep K step needs 54 KB of shared memory; CUDA caps a block's static share at 48 KB.
        if (bm == 128) gemm_kernel<128, 64, 32><<<g, 256, 0, s>>>(a, W, M, N, K, K / splits, 0, e, ws);
#else
        if (bm == 128) gemm_kernel<128, 64, 64><<<g, 256, 0, s>>>(a, W, M, N, K, K / splits, 0, e, ws);
#endif
        else gemm_kernel<64, 64, 64><<<g, 256, 0, s>>>(a, W, M, N, K, K / splits, 0, e, ws);
    }
    if (ws) gemm_finish_kernel<<<cdiv(M * N, 256), 256, 0, s>>>(ws, splits, M, N, e);
}

}  // namespace

void gemm(const Stream& s, const bf16* A, int lda, const bf16* W, int M, int N, int K, const Epi& e) {
    if (M <= 8) {
        dim3 g(cdiv(N, 16));
        if (M == 1) gemv_kernel<1><<<g, 256, 0, s>>>(A, lda, M, W, N, K, e);
        else if (M == 2) gemv_kernel<2><<<g, 256, 0, s>>>(A, lda, M, W, N, K, e);
        else if (M <= 4) gemv_kernel<4><<<g, 256, 0, s>>>(A, lda, M, W, N, K, e);
        else gemv_kernel<8><<<g, 256, 0, s>>>(A, lda, M, W, N, K, e);
        return;
    }
    launch_gemm(s, DenseA{A, lda}, DenseW{W}, M, N, K, e);
}

void gemm_f32(hipStream_t s, const bf16* A, int lda, const bf16* W, int M, int N, int K, float* out) {
    if (M <= 8) {
        const dim3 g(cdiv(N, 16));
        if (M == 1) gemv_f32_kernel<1><<<g, 256, 0, s>>>(A, lda, M, W, N, K, out);
        else if (M == 2) gemv_f32_kernel<2><<<g, 256, 0, s>>>(A, lda, M, W, N, K, out);
        else if (M <= 4) gemv_f32_kernel<4><<<g, 256, 0, s>>>(A, lda, M, W, N, K, out);
        else gemv_f32_kernel<8><<<g, 256, 0, s>>>(A, lda, M, W, N, K, out);
        return;
    }
    gemm_kernel<64, 64, 64><<<dim3(cdiv(N, 64)), 256, 0, s>>>(DenseA{A, lda}, DenseW{W}, M, N, K, K, 0, Epi{}, out);
}

void gemm_q8(const Stream& s, const bf16* A, int lda, const Q8& W, int M, int N, int K, const Epi& e) {
    if (M == 1) {
        dim3 g(e.silu_gate ? cdiv(N, kGemvM1Waves) : cdiv(N, kGemvM1Waves * 2));
        gemv_q8_m1_kernel<<<g, kGemvM1Waves * 32, 0, s>>>(A, W, N, K, e);
        return;
    }
    if (M <= 8) {
        if (e.silu_gate) {
            dim3 g(cdiv(N, 8));
            if (M == 2) gemv_q8_silu_kernel<2><<<g, 256, 0, s>>>(A, lda, M, W, N, K, e.out, e.ldo);
            else if (M <= 4) gemv_q8_silu_kernel<4><<<g, 256, 0, s>>>(A, lda, M, W, N, K, e.out, e.ldo);
            else gemv_q8_silu_kernel<8><<<g, 256, 0, s>>>(A, lda, M, W, N, K, e.out, e.ldo);
            return;
        }
        if (M == 2) gemv_q8_kernel<2, 2><<<dim3(cdiv(N, 16)), 256, 0, s>>>(A, lda, M, W, N, K, e);
        else if (M <= 4) gemv_q8_kernel<4, 2><<<dim3(cdiv(N, 16)), 256, 0, s>>>(A, lda, M, W, N, K, e);
        else gemv_q8_kernel<8, 1><<<dim3(cdiv(N, 8)), 256, 0, s>>>(A, lda, M, W, N, K, e);
        return;
    }
    launch_gemm(s, DenseA{A, lda}, Q8W{W}, M, N, K, e);
}

void gemm_q4(const Stream& s, const bf16* A, int lda, const Q4& W, int M, int N, int K, const Epi& e) {
    if (M == 1) {
        gemv_q4(s, A, W, N, K, e);
        return;
    }
    if (M <= 8) {
        dim3 g(e.silu_gate ? cdiv(N, 4) : cdiv(N, 8));
        if (M == 2) gemv_q4_multi_kernel<2><<<g, 128, 0, s>>>(A, lda, M, W, N, K, e);
        else if (M <= 4) gemv_q4_multi_kernel<4><<<g, 128, 0, s>>>(A, lda, M, W, N, K, e);
        else gemv_q4_multi_kernel<8><<<g, 128, 0, s>>>(A, lda, M, W, N, K, e);
        return;
    }
    launch_gemm(s, DenseA{A, lda}, Q4W{W}, M, N, K, e);
}

void conv3x3_480(const Stream& s, const bf16* in, int chunks, int ih, int iw, const bf16* W, int N, const Epi& e) {
    const int oh = (ih + 1) / 2, ow = (iw + 1) / 2;
    launch_gemm(s, ConvA{in, ih, iw, oh, ow}, DenseW{W}, chunks * oh * ow, N, 4320, e);
}

void conv1d_k3(const Stream& s, const bf16* in, int t_in, int C, int stride, const bf16* W, int M, int N, int K, const Epi& e) {
    launch_gemm(s, Conv1dA{in, t_in, C, stride}, DenseW{W}, M, N, K, e);
}

void conv1(hipStream_t s, const bf16* melT, int fpad, int chunk0, int chunks, const bf16* w, const bf16* bias, bf16* out) {
    int n = chunks * 3200 * 480;
    conv1_kernel<<<cdiv(n, 256), 256, 0, s>>>(melT, fpad, chunk0, chunks, w, bias, out);
}

void log_mel(hipStream_t s, const float* pcm, int n, int frames, int fpad, const float* tables, const float* filters,
             float* scratch, unsigned* gmax, bf16* melT) {
    hipMemsetAsync(gmax, 0, 4, s);
    mel_kernel<<<frames, 256, 0, s>>>(pcm, n, tables, filters, scratch, gmax);
    mel_finish_kernel<<<cdiv(128 * fpad, 256), 256, 0, s>>>(scratch, frames, fpad, gmax, melT);
}

void layer_norm(hipStream_t s, const bf16* x, const bf16* w, const bf16* bb, bf16* y, int rows, int d) {
    if (d == 1024) layer_norm_kernel<1024><<<rows, 256, 0, s>>>(x, w, bb, y);
    else if (d == 1280) layer_norm_kernel<1280><<<rows, 256, 0, s>>>(x, w, bb, y);
    else if (d == 512) layer_norm_kernel<512><<<rows, 256, 0, s>>>(x, w, bb, y);
    else if (d == 2048) layer_norm_kernel<2048><<<rows, 256, 0, s>>>(x, w, bb, y);
    else throw std::runtime_error("layer_norm: no kernel for width " + std::to_string(d));
}

void rms_norm(hipStream_t s, const bf16* x, int ldx, const bf16* w, bf16* y, int rows, int d, int groups) {
    const int D = d / groups;
    if (rows <= 8) {
        if (D == 2048) { rms_norm_warp_kernel<2048><<<rows * groups, 32, 0, s>>>(x, ldx, w, y, groups); return; }
        if (D == 1280) { rms_norm_warp_kernel<1280><<<rows * groups, 32, 0, s>>>(x, ldx, w, y, groups); return; }
        if (D == 1024) { rms_norm_warp_kernel<1024><<<rows * groups, 32, 0, s>>>(x, ldx, w, y, groups); return; }
        if (D == 768) { rms_norm_warp_kernel<768><<<rows * groups, 32, 0, s>>>(x, ldx, w, y, groups); return; }
    }
    if (D == 2048) rms_norm_kernel<2048><<<rows * groups, 256, 0, s>>>(x, ldx, w, y, groups);
    else if (D == 1280) rms_norm_kernel<1280><<<rows * groups, 256, 0, s>>>(x, ldx, w, y, groups);
    else if (D == 1024) rms_norm_kernel<1024><<<rows * groups, 256, 0, s>>>(x, ldx, w, y, groups);
    else if (D == 768) rms_norm_kernel<768><<<rows * groups, 256, 0, s>>>(x, ldx, w, y, groups);
    else throw std::runtime_error("rms_norm: no kernel for width " + std::to_string(D));
}

void head_rms_norm(hipStream_t s, bf16* q, const bf16* qn, int rows, int heads, int head_dim) {
    if (head_dim == 128) {
        head_rms_norm_128_kernel<<<dim3(rows, heads), 32, 0, s>>>(q, qn, heads);
        return;
    }
    throw std::runtime_error("head_rms_norm: unsupported head_dim " + std::to_string(head_dim));
}

void cross_attention_fused(hipStream_t s, const AttnArgs& a, int rows, int kv_len, const int* kv_len_ptr) {
    dim3 g(kDecSplits, a.n_heads);
    if (rows == 1) cross_attn_split_kernel<1><<<g, 32, 0, s>>>(a, rows, kv_len, kv_len_ptr);
    else if (rows == 2) cross_attn_split_kernel<2><<<g, 32, 0, s>>>(a, rows, kv_len, kv_len_ptr);
    else if (rows <= 4) cross_attn_split_kernel<4><<<g, 32, 0, s>>>(a, rows, kv_len, kv_len_ptr);
    else cross_attn_split_kernel<8><<<g, 32, 0, s>>>(a, rows, kv_len, kv_len_ptr);
    decode_attn_combine_kernel<<<dim3(rows, a.n_heads), 128, 0, s>>>(a, rows);
}

void cross_attention_apart(hipStream_t s, const AttnArgs& a, const Rows& at, int rows) {
    dim3 g(kDecSplits, a.n_heads);
    if (rows <= 2) cross_attn_apart_kernel<2><<<g, 32, 0, s>>>(a, at, rows);
    else if (rows <= 4) cross_attn_apart_kernel<4><<<g, 32, 0, s>>>(a, at, rows);
    else cross_attn_apart_kernel<8><<<g, 32, 0, s>>>(a, at, rows);
    decode_attn_combine_kernel<<<dim3(rows, a.n_heads), 128, 0, s>>>(a, rows);
}

void qk_norm_rope(hipStream_t s, bf16* qkv, const bf16* qn, const bf16* kn, bf16* kc, bf16* vc, int rows, int pos0,
                  const float* inv_freq, int q_heads, int kv_heads, const int* pos_ptr, int head_dim) {
    const dim3 grid(rows, q_heads + 2 * kv_heads);
    const InTurn at{kc, vc, pos0, pos_ptr};
    if (head_dim == 96) qk_norm_rope_kernel<true, 96><<<grid, 96, 0, s>>>(qkv, qn, kn, at, inv_freq, q_heads, kv_heads);
    else if (head_dim == 160) qk_norm_rope_kernel<true, 160><<<grid, 160, 0, s>>>(qkv, qn, kn, at, inv_freq, q_heads, kv_heads);
    else if (qn) qk_norm_rope_kernel<true, 128><<<grid, 128, 0, s>>>(qkv, qn, kn, at, inv_freq, q_heads, kv_heads);
    else qk_norm_rope_kernel<false, 128><<<grid, 128, 0, s>>>(qkv, qn, kn, at, inv_freq, q_heads, kv_heads);
}

void qk_norm_rope(hipStream_t s, bf16* qkv, const bf16* qn, const bf16* kn, const Rows& at, int rows,
                  const float* inv_freq, int q_heads, int kv_heads) {
    const dim3 grid(rows, q_heads + 2 * kv_heads);
    if (qn) qk_norm_rope_kernel<true, 128><<<grid, 128, 0, s>>>(qkv, qn, kn, Apart{at}, inv_freq, q_heads, kv_heads);
    else qk_norm_rope_kernel<false, 128><<<grid, 128, 0, s>>>(qkv, qn, kn, Apart{at}, inv_freq, q_heads, kv_heads);
}

void attention(hipStream_t s, const AttnArgs& a, int head_dim) {
    dim3 g(a.n_tiles, a.n_heads);
    if (head_dim == 64) attn_kernel<64><<<g, 32, 0, s>>>(a);
    else if (head_dim == 96) attn_kernel<96><<<g, 32, 0, s>>>(a);
    else if (head_dim == 160) attn_kernel<160><<<g, 32, 0, s>>>(a);
    else attn_kernel<128><<<g, 32, 0, s>>>(a);
}

void decode_attention(hipStream_t s, const AttnArgs& a, int rows, const int* pos_ptr) {
    dim3 g(kDecSplits, a.n_heads);
    if (rows == 1) decode_attn_split_kernel<1><<<g, 32, 0, s>>>(a, rows, pos_ptr);
    else if (rows == 2) decode_attn_split_kernel<2><<<g, 32, 0, s>>>(a, rows, pos_ptr);
    else if (rows <= 4) decode_attn_split_kernel<4><<<g, 32, 0, s>>>(a, rows, pos_ptr);
    else decode_attn_split_kernel<8><<<g, 32, 0, s>>>(a, rows, pos_ptr);
    decode_attn_combine_kernel<<<dim3(rows, a.n_heads), 128, 0, s>>>(a, rows);
}

void decode_attention(hipStream_t s, const AttnArgs& a, const Rows& at, int rows) {
    dim3 g(kDecSplits, a.n_heads);
    if (rows <= 2) decode_attn_apart_kernel<2><<<g, 32, 0, s>>>(a, at, rows);
    else if (rows <= 4) decode_attn_apart_kernel<4><<<g, 32, 0, s>>>(a, at, rows);
    else decode_attn_apart_kernel<8><<<g, 32, 0, s>>>(a, at, rows);
    decode_attn_combine_kernel<<<dim3(rows, a.n_heads), 128, 0, s>>>(a, rows);
}

void attention_combine(hipStream_t s, const AttnArgs& a, int rows, int splits, int head_dim) {
    if (head_dim == 64) attn_combine_kernel<64, false><<<dim3(rows, a.n_heads), 64, 0, s>>>(a, splits);
    else attn_combine_kernel<128, false><<<dim3(rows, a.n_heads), 128, 0, s>>>(a, splits);
}

void attention_combine_apart(hipStream_t s, const AttnArgs& a, int rows, int splits) {
    attn_combine_kernel<128, true><<<dim3(rows, a.n_heads), 128, 0, s>>>(a, splits);
}

void quantize_q4(hipStream_t s, const bf16* w, int N, int K, uint4* q, f16* scale) {
    quantize_q4_kernel<<<cdiv(N * (K / 32), 256), 256, 0, s>>>(w, N, K, q, scale);
}

void quantize_q4_from_q8(hipStream_t s, const Q8& w, int N, int K, uint4* q, f16* scale) {
    quantize_q4_from_q8_kernel<<<cdiv(N * (K / 32), 256), 256, 0, s>>>(w, N, K, q, scale);
}

void gemv_q4(hipStream_t s, const bf16* x, const Q4& w, int N, int K, const Epi& e) {
    gemv_q4_kernel<<<e.silu_gate ? cdiv(N, kGemvM1Waves) : cdiv(N, kGemvM1Waves * 2), kGemvM1Waves * 32, 0, s>>>(x, w, N, K, e);
}

void embed_q4(hipStream_t s, const int* ids, const Q4& table, const bf16* audio, int audio_start, bf16* out, int rows, int d) {
    embed_q4_kernel<<<rows, 256, 0, s>>>(ids, table, audio, audio_start, out, d);
}

void embed_q8(hipStream_t s, const int* ids, const Q8& table, const bf16* audio, int audio_start, bf16* out, int rows, int d) {
    embed_q8_kernel<<<rows, 256, 0, s>>>(ids, table, audio, audio_start, out, d);
}

void silu_mul(hipStream_t s, const bf16* gu, bf16* out, int rows, int d) {
    silu_mul_kernel<<<cdiv(rows * d, 256), 256, 0, s>>>(gu, out, rows, d);
}

void embed(hipStream_t s, const int* ids, const bf16* table, const bf16* audio, int audio_start, bf16* out, int rows, int d) {
    embed_kernel<<<rows, 256, 0, s>>>(ids, table, audio, audio_start, out, d);
}

void pair_logits(hipStream_t s, const bf16* x, int M, const bf16* W, int id0, int id1, float* out, int d) {
    pair_logits_kernel<<<dim3(M, 2), 256, 0, s>>>(x, W, id0, id1, out, d);
}

void pair_logits_q8(hipStream_t s, const bf16* x, int M, const Q8& W, int id0, int id1, float* out, int d) {
    pair_logits_q8_kernel<<<dim3(M, 2), 256, 0, s>>>(x, W, id0, id1, out, d);
}

void argmax_ids(hipStream_t s, unsigned long long* keys, int* ids, int rows) {
    argmax_ids_kernel<<<1, 32, 0, s>>>(keys, ids, rows);
}

// ---- self-check ----

namespace {

struct Bf16Data {
    std::vector<uint16_t> bits;
    std::vector<float> values;
};

// Uniform in [-1, 1), as bf16, from a fixed seed.
Bf16Data random_bf16(size_t n, uint32_t seed) {
    Bf16Data d{std::vector<uint16_t>(n), std::vector<float>(n)};
    for (size_t i = 0; i < n; i++) {
        seed = seed * 1664525u + 1013904223u;
        const float v = (float)(seed >> 8) / 8388608.f - 1.f;
        uint32_t u;
        std::memcpy(&u, &v, 4);
        d.bits[i] = (uint16_t)((u + 0x7fff + ((u >> 16) & 1)) >> 16);
        u = (uint32_t)d.bits[i] << 16;
        std::memcpy(&d.values[i], &u, 4);
    }
    return d;
}

// Largest |gpu - ref| over the largest |ref|: rounding stays near 1/256, a wrong tile layout near 1.
float relative_error(const std::vector<uint16_t>& gpu, const std::vector<double>& ref) {
    double worst = 0, scale = 1e-30;
    for (size_t i = 0; i < ref.size(); i++) {
        const uint32_t u = (uint32_t)gpu[i] << 16;
        float g;
        std::memcpy(&g, &u, 4);
        worst = std::max(worst, std::fabs(g - ref[i]));
        scale = std::max(scale, std::fabs(ref[i]));
    }
    return (float)(worst / scale);
}

void gpu_ok(hipError_t e, const char* what) {
    if (e != hipSuccess) throw std::runtime_error(std::string(what) + ": " + hipGetErrorString(e));
}

struct DeviceScratch {
    const Stream& s;
    std::vector<void*> blocks;
    ~DeviceScratch() {
        (void)hipStreamSynchronize(s);
        for (void* p : blocks) (void)hipFree(p);
    }
    template <class T>
    T* zeros(size_t n) {
        void* p = nullptr;
        gpu_ok(hipMalloc(&p, n * sizeof(T)), "hipMalloc");
        blocks.push_back(p);
        gpu_ok(hipMemsetAsync(p, 0, n * sizeof(T), s), "hipMemsetAsync");
        return (T*)p;
    }
    template <class T>
    T* upload(const std::vector<T>& host) {
        T* p = zeros<T>(host.size());
        gpu_ok(hipMemcpyAsync(p, host.data(), host.size() * sizeof(T), hipMemcpyHostToDevice, s), "hipMemcpyAsync");
        gpu_ok(hipStreamSynchronize(s), "upload");
        return p;
    }
    std::vector<uint16_t> download(const bf16* p, size_t n) {
        std::vector<uint16_t> host(n);
        gpu_ok(hipMemcpyAsync(host.data(), p, n * 2, hipMemcpyDeviceToHost, s), "hipMemcpyAsync");
        gpu_ok(hipStreamSynchronize(s), "the checked kernels");
        return host;
    }
};

float gemm_error(DeviceScratch& dev, int M, int N, int K) {
    const Bf16Data a = random_bf16((size_t)M * K, 1 + M), w = random_bf16((size_t)N * K, 2 + N), bias = random_bf16(N, 3 + K);
    Epi e;
    e.bias = (const bf16*)dev.upload(bias.bits);
    e.out = dev.zeros<bf16>((size_t)M * N);
    e.ldo = N;
    gemm(dev.s, (const bf16*)dev.upload(a.bits), K, (const bf16*)dev.upload(w.bits), M, N, K, e);
    std::vector<double> ref((size_t)M * N);
    for (int m = 0; m < M; m++)
        for (int n = 0; n < N; n++) {
            double acc = bias.values[n];
            for (int k = 0; k < K; k++) acc += (double)a.values[(size_t)m * K + k] * w.values[(size_t)n * K + k];
            ref[(size_t)m * N + n] = acc;
        }
    return relative_error(dev.download(e.out, (size_t)M * N), ref);
}

// Grouped heads over two query tiles, the second one partial; causal leaves a ragged key edge.
float attention_error(DeviceScratch& dev, int D, bool causal) {
    const int heads = 4, group = 2, rows = 20, keys = 37, pos_off = causal ? keys - rows : 0;
    const Bf16Data q = random_bf16((size_t)rows * heads * D, 7 + D), k = random_bf16((size_t)keys * heads / group * D, 8 + D),
                   v = random_bf16((size_t)keys * heads / group * D, 9 + D);
    AttnArgs a{};
    a.q = (const bf16*)dev.upload(q.bits); a.q_rs = heads * D; a.q_hs = D;
    a.k = (const bf16*)dev.upload(k.bits); a.k_rs = heads / group * D; a.k_hs = D;
    a.v = (const bf16*)dev.upload(v.bits); a.v_rs = heads / group * D; a.v_hs = D;
    a.o = dev.zeros<bf16>((size_t)rows * heads * D); a.o_rs = heads * D; a.o_hs = D;
    a.group = group;
    a.tiles = dev.upload(std::vector<AttnTile>{{0, 16, 0, keys}, {16, rows, 0, keys}});
    a.n_tiles = 2; a.n_heads = heads;
    a.causal = causal; a.pos_off = pos_off;
    a.scale = 1.f / std::sqrt((float)D);
    attention(dev.s, a, D);
    std::vector<double> ref((size_t)rows * heads * D);
    for (int h = 0; h < heads; h++)
        for (int r = 0; r < rows; r++) {
            const int kvh = h / group, last = causal ? std::min(keys - 1, r + pos_off) : keys - 1;
            std::vector<double> p(last + 1);
            double mx = -1e300, sum = 0;
            for (int j = 0; j <= last; j++) {
                double dot = 0;
                for (int d = 0; d < D; d++)
                    dot += (double)q.values[(size_t)r * a.q_rs + h * D + d] * k.values[(size_t)j * a.k_rs + kvh * D + d];
                p[j] = dot * a.scale;
                mx = std::max(mx, p[j]);
            }
            for (double& x : p) sum += (x = std::exp(x - mx));
            for (int d = 0; d < D; d++) {
                double o = 0;
                for (int j = 0; j <= last; j++) o += p[j] * v.values[(size_t)j * a.v_rs + kvh * D + d];
                ref[(size_t)r * a.o_rs + h * D + d] = o / sum;
            }
        }
    return relative_error(dev.download(a.o, ref.size()), ref);
}

// 4-bit weights quantized on the GPU, then multiplied by one row (gemv_q4) and by many (gemm_q4) against the CPU
// reading the same nibbles and scales back. Returns the worse of the two errors.
float q4_error(DeviceScratch& dev, int N, int K) {
    const int M = 40;
    const Bf16Data w = random_bf16((size_t)N * K, 11 + N), x = random_bf16((size_t)M * K, 12 + K);
    uint4* q = dev.zeros<uint4>((size_t)N * K / 32);
    f16* sc = dev.zeros<f16>((size_t)N * K / 32);
    quantize_q4(dev.s, (const bf16*)dev.upload(w.bits), N, K, q, sc);
    Epi e;
    e.out = dev.zeros<bf16>(N);
    e.ldo = N;
    const bf16* rows = (const bf16*)dev.upload(x.bits);
    gemv_q4(dev.s, rows, Q4{q, sc}, N, K, e);
    Epi few = e;
    few.out = dev.zeros<bf16>((size_t)4 * N);
    gemm_q4(dev.s, rows, K, Q4{q, sc}, 4, N, K, few);
    Epi many = e;
    many.out = dev.zeros<bf16>((size_t)M * N);
    gemm_q4(dev.s, rows, K, Q4{q, sc}, M, N, K, many);
    std::vector<uint32_t> qh((size_t)N * K / 8);
    std::vector<uint16_t> sh((size_t)N * K / 32);
    gpu_ok(hipMemcpyAsync(qh.data(), q, qh.size() * 4, hipMemcpyDeviceToHost, dev.s), "hipMemcpyAsync");
    gpu_ok(hipMemcpyAsync(sh.data(), sc, sh.size() * 2, hipMemcpyDeviceToHost, dev.s), "hipMemcpyAsync");
    gpu_ok(hipStreamSynchronize(dev.s), "quantize_q4");
    auto weight = [&](size_t i) {
        const int nib = (int)((qh[i / 8] >> ((i % 8) * 4)) & 15) - 8;
        return (double)(float)*(const f16*)&sh[i / 32] * nib;
    };
    std::vector<double> ref((size_t)M * N);
    for (int m = 0; m < M; m++)
        for (int n = 0; n < N; n++)
            for (int k = 0; k < K; k++) ref[(size_t)m * N + n] += weight((size_t)n * K + k) * x.values[(size_t)m * K + k];
    const std::vector<double> first(ref.begin(), ref.begin() + N);
    const std::vector<double> first4(ref.begin(), ref.begin() + (size_t)4 * N);
    return std::max({relative_error(dev.download(e.out, N), first),
                     relative_error(dev.download(few.out, (size_t)4 * N), first4),
                     relative_error(dev.download(many.out, ref.size()), ref)});
}

float q8_error(DeviceScratch& dev, int M, int N, int K) {
    const Bf16Data a = random_bf16((size_t)M * K, 31 + M), w = random_bf16((size_t)N * K, 32 + N);
    const int groups = K / 32;
    std::vector<int8_t> qh((size_t)N * K);
    std::vector<f16> sh((size_t)N * groups);
    std::vector<double> ref_w((size_t)N * K);
    for (int n = 0; n < N; n++)
        for (int g = 0; g < groups; g++) {
            float amax = 0.f;
            for (int j = 0; j < 32; j++) amax = std::max(amax, std::fabs(w.values[(size_t)n * K + g * 32 + j]));
            const f16 s16 = (f16)(amax > 0.f ? amax / 127.f : 1.f);
            sh[(size_t)n * groups + g] = s16;
            const float sf = (float)s16, inv = 1.f / sf;
            for (int j = 0; j < 32; j++) {
                const int qi = std::max(-127, std::min(127, (int)std::lrint(w.values[(size_t)n * K + g * 32 + j] * inv)));
                qh[(size_t)n * K + g * 32 + j] = (int8_t)qi;
                ref_w[(size_t)n * K + g * 32 + j] = (double)sf * qi;
            }
        }
    Q8 q8{dev.upload(qh), dev.upload(sh)};
    Epi e;
    e.out = dev.zeros<bf16>((size_t)M * N);
    e.ldo = N;
    gemm_q8(dev.s, (const bf16*)dev.upload(a.bits), K, q8, M, N, K, e);
    std::vector<double> ref((size_t)M * N);
    for (int m = 0; m < M; m++)
        for (int n = 0; n < N; n++) {
            double acc = 0;
            for (int k = 0; k < K; k++) acc += (double)a.values[(size_t)m * K + k] * ref_w[(size_t)n * K + k];
            ref[(size_t)m * N + n] = acc;
        }
    float err = relative_error(dev.download(e.out, (size_t)M * N), ref);
    if (M == 1 && N >= 2) {
        // Also check quantize_q4_from_q8, embed_q8, pair_logits_q8, and fused silu_gate on Q8/Q4.
        uint4* q4 = dev.zeros<uint4>((size_t)N * groups);
        f16* sc4 = dev.zeros<f16>((size_t)N * groups);
        quantize_q4_from_q8(dev.s, q8, N, K, q4, sc4);
        bf16* emb_out = dev.zeros<bf16>(K);
        embed_q8(dev.s, dev.upload(std::vector<int>{1}), q8, nullptr, 0, emb_out, 1, K);
        std::vector<double> emb_ref(ref_w.begin() + K, ref_w.begin() + 2 * K);
        err = std::max(err, relative_error(dev.download(emb_out, K), emb_ref));
        const bf16* a_dev = (const bf16*)dev.upload(a.bits);
        float* pl_d = dev.zeros<float>(2);
        pair_logits_q8(dev.s, a_dev, 1, q8, 0, 1, pl_d, K);
        float pl_h[2] = {};
        gpu_ok(hipMemcpyAsync(pl_h, pl_d, 8, hipMemcpyDeviceToHost, dev.s), "pair_logits_q8");
        gpu_ok(hipStreamSynchronize(dev.s), "pair_logits_q8");
        const double pl_scale = std::max({1e-30, std::fabs(ref[0]), std::fabs(ref[1])});
        const float pl_err = (float)(std::max(std::fabs(pl_h[0] - ref[0]), std::fabs(pl_h[1] - ref[1])) / pl_scale);
        err = std::max(err, pl_err);
        if (N % 2 == 0) {
            const int half = N / 2;
            Epi es{};
            es.out = dev.zeros<bf16>(half);
            es.ldo = half;
            es.silu_gate = 1;
            gemm_q8(dev.s, a_dev, K, q8, 1, half, K, es);
            std::vector<double> sref(half);
            for (int c = 0; c < half; c++) {
                const double g = ref[c];
                sref[c] = (g / (1.0 + std::exp(-g))) * ref[c + half];
            }
            err = std::max(err, relative_error(dev.download(es.out, half), sref));
        }
    }
    if (M == 8 && N % 2 == 0) {
        const int half = N / 2;
        Epi es{};
        es.out = dev.zeros<bf16>((size_t)M * half);
        es.ldo = half;
        es.silu_gate = 1;
        gemm_q8(dev.s, (const bf16*)dev.upload(a.bits), K, q8, M, half, K, es);
        std::vector<double> sref((size_t)M * half);
        for (int m = 0; m < M; m++)
            for (int c = 0; c < half; c++) {
                const double g = ref[(size_t)m * N + c];
                sref[(size_t)m * half + c] = (g / (1.0 + std::exp(-g))) * ref[(size_t)m * N + c + half];
            }
        err = std::max(err, relative_error(dev.download(es.out, (size_t)M * half), sref));
    }
    return err;
}

// *apart*: every row belongs to a text of its own, with other keys and values, and each text is shorter than the one before.
float decode_attention_error(DeviceScratch& dev, int rows, int keys = 73, bool apart = false) {
    const int D = 128, heads = 4, group = 2, pos0 = keys - rows;
    const Bf16Data q = random_bf16((size_t)rows * heads * D, 41 + rows + keys);
    std::vector<Bf16Data> k, v;
    Rows at{};
    for (int r = 0; r < (apart ? rows : 1); r++) {
        k.push_back(random_bf16((size_t)keys * (heads / group) * D, 42 + rows + keys + 100 * r));
        v.push_back(random_bf16((size_t)keys * (heads / group) * D, 43 + rows + keys + 100 * r));
        at.k[r] = (bf16*)dev.upload(k[r].bits);
        at.v[r] = (bf16*)dev.upload(v[r].bits);
    }
    for (int r = 0; r < rows; r++) at.pos[r] = apart ? keys - 1 - 9 * r : pos0 + r;
    AttnArgs a{};
    a.q = (const bf16*)dev.upload(q.bits); a.q_rs = heads * D; a.q_hs = D;
    a.k = at.k[0]; a.k_rs = (heads / group) * D; a.k_hs = D;
    a.v = at.v[0]; a.v_rs = (heads / group) * D; a.v_hs = D;
    a.o = dev.zeros<bf16>((size_t)rows * heads * D); a.o_rs = heads * D; a.o_hs = D;
    a.part_o = dev.zeros<float>((size_t)kDecSplits * heads * rows * D);
    a.part_ml = dev.zeros<float>((size_t)kDecSplits * heads * rows * 2);
    a.group = group; a.n_heads = heads; a.causal = 1; a.pos_off = 2;
    a.scale = 1.f / std::sqrt((float)D);
    const int* pos_d = dev.upload(std::vector<int>{pos0 - 2});
    if (apart) decode_attention(dev.s, a, at, rows);
    else decode_attention(dev.s, a, rows, pos_d);
    std::vector<double> ref((size_t)rows * heads * D);
    for (int h = 0; h < heads; h++)
        for (int r = 0; r < rows; r++) {
            const int kvh = h / group, last = at.pos[r];
            const std::vector<float>&keys_of_r = k[apart ? r : 0].values, &values_of_r = v[apart ? r : 0].values;
            std::vector<double> p(last + 1);
            double mx = -1e300, sum = 0;
            for (int j = 0; j <= last; j++) {
                double dot = 0;
                for (int d = 0; d < D; d++)
                    dot += (double)q.values[(size_t)r * a.q_rs + h * D + d] * keys_of_r[(size_t)j * a.k_rs + kvh * D + d];
                p[j] = dot * a.scale;
                mx = std::max(mx, p[j]);
            }
            for (double& x : p) sum += (x = std::exp(x - mx));
            for (int d = 0; d < D; d++) {
                double o = 0;
                for (int j = 0; j <= last; j++) o += p[j] * values_of_r[(size_t)j * a.v_rs + kvh * D + d];
                ref[(size_t)r * a.o_rs + h * D + d] = o / sum;
            }
        }
    return relative_error(dev.download(a.o, ref.size()), ref);
}

// A grouped RMSNorm of two 1280-wide halves, the second half far louder than the first.
float grouped_rms_error(DeviceScratch& dev) {
    const int rows = 3, D = 1280, G = 2;
    Bf16Data x = random_bf16((size_t)rows * D * G, 21), w = random_bf16((size_t)D * G, 22);
    bf16* y = dev.zeros<bf16>((size_t)rows * D * G);
    rms_norm(dev.s, (const bf16*)dev.upload(x.bits), D * G, (const bf16*)dev.upload(w.bits), y, rows, D * G, G);
    std::vector<double> ref((size_t)rows * D * G);
    for (int r = 0; r < rows; r++)
        for (int g = 0; g < G; g++) {
            double ss = 0;
            for (int c = 0; c < D; c++) ss += (double)x.values[(size_t)r * D * G + g * D + c] * x.values[(size_t)r * D * G + g * D + c];
            const double inv = 1.0 / std::sqrt(ss / D + 1e-6);
            for (int c = 0; c < D; c++)
                ref[(size_t)r * D * G + g * D + c] = x.values[(size_t)r * D * G + g * D + c] * inv * w.values[g * D + c];
        }
    return relative_error(dev.download(y, ref.size()), ref);
}

float gemv_f32_error(DeviceScratch& dev, int M, int N, int K) {
    const Bf16Data a = random_bf16((size_t)M * K, 51 + M), w = random_bf16((size_t)N * K, 52 + N);
    float* out = dev.zeros<float>((size_t)M * N);
    gemm_f32(dev.s, (const bf16*)dev.upload(a.bits), K, (const bf16*)dev.upload(w.bits), M, N, K, out);
    std::vector<float> got((size_t)M * N);
    gpu_ok(hipMemcpyAsync(got.data(), out, got.size() * 4, hipMemcpyDeviceToHost, dev.s), "gemm_f32");
    gpu_ok(hipStreamSynchronize(dev.s), "gemm_f32");
    double worst = 0, scale = 1e-30;
    for (int m = 0; m < M; m++)
        for (int n = 0; n < N; n++) {
            double acc = 0;
            for (int k = 0; k < K; k++) acc += (double)a.values[(size_t)m * K + k] * w.values[(size_t)n * K + k];
            scale = std::max(scale, std::fabs(acc));
            worst = std::max(worst, std::fabs((double)got[(size_t)m * N + n] - acc));
        }
    return (float)(worst / scale);
}

float cross_attention_error(DeviceScratch& dev, int rows, int keys, bool apart) {
    const int D = 128, heads = 4;
    const Bf16Data q = random_bf16((size_t)rows * heads * D, 61 + rows + keys);
    std::vector<Bf16Data> k, v;
    Rows at{};
    for (int r = 0; r < (apart ? rows : 1); r++) {
        k.push_back(random_bf16((size_t)keys * heads * D, 62 + rows + keys + 100 * r));
        v.push_back(random_bf16((size_t)keys * heads * D, 63 + rows + keys + 100 * r));
        at.k[r] = (bf16*)dev.upload(k[r].bits);
        at.v[r] = (bf16*)dev.upload(v[r].bits);
    }
    for (int r = 0; r < rows; r++) at.pos[r] = apart ? std::max(1, keys - 9 * r) : keys;
    AttnArgs a{};
    a.q = (const bf16*)dev.upload(q.bits); a.q_rs = heads * D; a.q_hs = D;
    a.k = at.k[0]; a.k_rs = heads * D; a.k_hs = D;
    a.v = at.v[0]; a.v_rs = heads * D; a.v_hs = D;
    a.o = dev.zeros<bf16>((size_t)rows * heads * D); a.o_rs = heads * D; a.o_hs = D;
    a.part_o = dev.zeros<float>((size_t)kDecSplits * heads * rows * D);
    a.part_ml = dev.zeros<float>((size_t)kDecSplits * heads * rows * 2);
    a.group = 1; a.n_heads = heads; a.scale = 1.f / std::sqrt((float)D);
    const int* len_d = dev.upload(std::vector<int>{keys});
    if (apart) cross_attention_apart(dev.s, a, at, rows);
    else cross_attention_fused(dev.s, a, rows, keys, len_d);
    std::vector<double> ref((size_t)rows * heads * D);
    for (int h = 0; h < heads; h++)
        for (int r = 0; r < rows; r++) {
            const int len = at.pos[r];
            const std::vector<float>& kr = k[apart ? r : 0].values, &vr = v[apart ? r : 0].values;
            std::vector<double> p(len);
            double mx = -1e300, sum = 0;
            for (int j = 0; j < len; j++) {
                double dot = 0;
                for (int d = 0; d < D; d++)
                    dot += (double)q.values[(size_t)r * a.q_rs + h * D + d] * kr[(size_t)j * a.k_rs + h * D + d];
                p[j] = dot * a.scale;
                mx = std::max(mx, p[j]);
            }
            for (double& x : p) sum += (x = std::exp(x - mx));
            for (int d = 0; d < D; d++) {
                double o = 0;
                for (int j = 0; j < len; j++) o += p[j] * vr[(size_t)j * a.v_rs + h * D + d];
                ref[(size_t)r * a.o_rs + h * D + d] = o / sum;
            }
        }
    return relative_error(dev.download(a.o, ref.size()), ref);
}

std::string run_self_checks(const Stream& s) {
    DeviceScratch dev{s};
    std::string failed;
    auto expect = [&](const std::string& what, float error, float tolerance) {
        if (!(error <= tolerance)) failed += (failed.empty() ? "" : ", ") + what + " off by " + std::to_string(error);
    };
    // The split-K, 128-row, 64-row and GEMV paths, each with ragged edges.
    expect("gemm 40x96x2048", gemm_error(dev, 40, 96, 2048), 1e-2f);
    expect("gemm 600x64x64", gemm_error(dev, 600, 64, 64), 1e-2f);
    expect("gemm 100x80x192", gemm_error(dev, 100, 80, 192), 1e-2f);
    expect("gemv 3x50x256", gemm_error(dev, 3, 50, 256), 1e-2f);
    expect("gemv_f32 4x50x256", gemv_f32_error(dev, 4, 50, 256), 1e-2f);
    expect("gemm_q8 40x96x2048", q8_error(dev, 40, 96, 2048), 1e-2f);
    expect("gemv_q8 1x50x1024", q8_error(dev, 1, 50, 1024), 1e-2f);
    expect("gemv_q8 8x50x1024", q8_error(dev, 8, 50, 1024), 1e-2f);
    expect("attention 128 causal", attention_error(dev, 128, true), 2e-2f);
    for (const int D : {64, 96, 160}) expect("attention " + std::to_string(D), attention_error(dev, D, false), 2e-2f);
    expect("decode_attention 1", decode_attention_error(dev, 1, 73), 2e-2f);
    expect("decode_attention 1 short", decode_attention_error(dev, 1, 7), 2e-2f);
    expect("decode_attention 8", decode_attention_error(dev, 8, 73), 2e-2f);
    expect("decode_attention 8 apart", decode_attention_error(dev, 8, 73, true), 2e-2f);
    expect("cross_attention 1", cross_attention_error(dev, 1, 73, false), 2e-2f);
    expect("cross_attention 4 apart", cross_attention_error(dev, 4, 73, true), 2e-2f);
    expect("q4 50x256", q4_error(dev, 50, 256), 1e-2f);
    expect("q4 50x2048", q4_error(dev, 50, 2048), 1e-2f);
    expect("grouped rms_norm", grouped_rms_error(dev), 1e-2f);
    return failed;
}

}  // namespace

std::string gpu_self_check(const Stream& s) {
    try {
        return run_self_checks(s);
    } catch (const std::exception& x) {
        return x.what();
    }
}
