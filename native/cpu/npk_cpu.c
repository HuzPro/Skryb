/* Parakeet TDT 0.6B's encoder on the CPU: int8 weights, u8 activations scaled per row, everything else fp32.

   Compiled once per instruction set (build.py): AVX-512 VNNI, AVX-VNNI, AVX2. The weights are the file
   cpu_parakeet_pack.py writes, memory-mapped. Work is cut into small pieces that threads take from a counter, so a
   fast core simply takes more of them than a slow one and nobody waits for an efficiency core's fixed share. */

#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <immintrin.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define EXPORT __declspec(dllexport)
#define INLINE static inline __attribute__((always_inline))
#define UNROLL _Pragma("clang loop unroll(full)")
#define D 1024
#define FF 4096
#define HEADS 8
#define HD 128
#define LAYERS 24
#define MELS 128
#define PAD 64    /* extra floats per row, so rows a power of two apart don't fight for the same cache sets */
#define ROWS 6    /* rows of activations per kernel call */
#define MAXT 32
#define FETCH ((uint64_t)64 << 20) /* bytes of the file asked for at once */
#define HEADER 131072 /* the file's first tensor comes after this */
#define SPINS 2000    /* then a waiting thread sleeps: about 50 us */

#if defined(__AVX512F__) && !defined(YMM)
#define W 16
#define COLS 4
typedef __m512 vf;
typedef __m512i vi;
#define set1(a) _mm512_set1_ps(a)
#define loadf(p) _mm512_loadu_ps(p)
#define storef(p, v) _mm512_storeu_ps(p, v)
#define loadi(p) _mm512_loadu_si512(p)
#define set1i(a) _mm512_set1_epi32(a)
#define cvtf(v) _mm512_cvtepi32_ps(v)
#define vmaxf(a, b) _mm512_max_ps(a, b)
#define vminf(a, b) _mm512_min_ps(a, b)
#define hsum(v) _mm512_reduce_add_ps(v)
#define hmax(v) _mm512_reduce_max_ps(v)
#define hmin(v) _mm512_reduce_min_ps(v)
#define DOT(acc, u, s) _mm512_dpbusd_epi32(acc, u, s)
INLINE void store_u8(uint8_t* p, vf v) { _mm_storeu_si128((__m128i*)p, _mm512_cvtusepi32_epi8(_mm512_cvtps_epi32(v))); }
INLINE vf pow2(vf x, vf n) { return _mm512_scalef_ps(x, n); }
#define roundf_(v) _mm512_roundscale_ps(v, 8)
#else
#define W 8
#define COLS 2
typedef __m256 vf;
typedef __m256i vi;
#define set1(a) _mm256_set1_ps(a)
#define loadf(p) _mm256_loadu_ps(p)
#define storef(p, v) _mm256_storeu_ps(p, v)
#define loadi(p) _mm256_loadu_si256((const __m256i*)(p))
#define set1i(a) _mm256_set1_epi32(a)
#define cvtf(v) _mm256_cvtepi32_ps(v)
#define vmaxf(a, b) _mm256_max_ps(a, b)
#define vminf(a, b) _mm256_min_ps(a, b)
INLINE float hsum(vf v) { float t[8]; storef(t, v); return t[0] + t[1] + t[2] + t[3] + t[4] + t[5] + t[6] + t[7]; }
INLINE float hmax(vf v) { float t[8], m; storef(t, v); m = t[0]; for (int i = 1; i < 8; i++) m = t[i] > m ? t[i] : m; return m; }
INLINE float hmin(vf v) { float t[8], m; storef(t, v); m = t[0]; for (int i = 1; i < 8; i++) m = t[i] < m ? t[i] : m; return m; }
#if defined(__AVXVNNI__)
#define DOT(acc, u, s) _mm256_dpbusd_avx_epi32(acc, u, s)
#elif defined(__AVX512VNNI__)
#define DOT(acc, u, s) _mm256_dpbusd_epi32(acc, u, s)
#else
#define NO_VNNI 1 /* VPMADDUBSW adds two products in 16 bits: 255 times two weights, which cpu_pack_file.py keeps to 128 together */
#define DOT(acc, u, s) _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(u, s), _mm256_set1_epi16(1)))
#endif
INLINE void store_u8(uint8_t* p, vf v) {
    const __m256i i = _mm256_cvtps_epi32(v);
    const __m128i s = _mm_packs_epi32(_mm256_castsi256_si128(i), _mm256_extracti128_si256(i, 1));
    _mm_storel_epi64((__m128i*)p, _mm_packus_epi16(s, s));
}
INLINE vf pow2(vf x, vf n) {
    return _mm256_castsi256_ps(_mm256_add_epi32(_mm256_castps_si256(x), _mm256_slli_epi32(_mm256_cvtps_epi32(n), 23)));
}
#define roundf_(v) _mm256_round_ps(v, 8)
#endif
#ifndef NO_VNNI
#define NO_VNNI 0
#endif

INLINE vf vexp(vf x) {
    x = vminf(vmaxf(x, set1(-87.0f)), set1(87.0f));
    const vf n = roundf_(x * set1(1.44269504088896341f));
    const vf r = x - n * set1(0.693147180559945f);
    vf p = set1(1.0f / 120) * r + set1(1.0f / 24);
    p = p * r + set1(1.0f / 6), p = p * r + set1(0.5f), p = p * r + set1(1.0f), p = p * r + set1(1.0f);
    return pow2(p, n);
}
INLINE vf sigmoid(vf x) { return set1(1.0f) / (set1(1.0f) + vexp(-x)); }
INLINE vf silu(vf x) { return x * sigmoid(x); }

/* ---- the model ----------------------------------------------------------------------------------------- */

/* q: int8 weights; or q4 + lut: 4-bit codes and each output's int8 values for them. small: those values are at most 15. */
typedef struct { const int8_t *q, *lut; const uint8_t* q4; const float *s, *z, *b; int blocks, groups, small; } Lin;
typedef struct { const float *w, *b; } Norm;
typedef struct {
    Norm ln_ff1, ln_att, ln_conv, ln_ff2, ln_out;
    Lin ff1a, ff1b, qkv, pos, out, pw1, pw2, ff2a, ff2b;
    const float *u, *v, *dw, *dwb;
} Layer;

typedef struct Pk Pk;
typedef void (*Fn)(Pk*, int chunk, int thread);
enum { STORE, SILU, ADD, GLU, RELU };
enum { T_SUB, T_NORM, T_FF, T_QKV, T_ATT, T_CONV, T_DW, T_POS, T_KINDS };

struct Pk {
    HANDLE file, map, fetching, workers[MAXT];
    const uint8_t* base;
    uint64_t size;
    int incomplete; /* the file lacks something the engine needs */
    Layer L[LAYERS];
    Lin pw1, pw2, subout;
    const float *c0w, *c0b, *d1w, *d1b, *d2w, *d2b;
    int threads;
    volatile LONG generation, left, next, stop, held[MAXT]; /* held: the chunk a thread will do after its current one, or -1 */
    Fn fn;
    int chunks;
    /* scratch, grown to the longest clip seen */
    int cap, T, frames, R;
    const float* mel;
    float *x, *h, *g, *att, *S[MAXT], *sub[MAXT], *Q, *K, *V, *P, *rs, *rz;
    uint8_t* q;
    int8_t* w8[MAXT];
    /* what the running pass works on */
    const Lin *lin, *to; /* to: the product that will read what this pass writes */
    const Norm *n0, *n1;
    const Layer* layer;
    const uint8_t* X;
    size_t xs, os;
    float *dst, *src, *dst2, alpha;
    int rows, mode, split, step;
    LARGE_INTEGER t0;
    double us[T_KINDS];
};

/* Out of memory is raised as a Windows exception, which ctypes turns into an OSError: only the caller's thread allocates. */
static void* alloc(size_t bytes) {
    void* m = _aligned_malloc(bytes + 256, 64);
    if (!m) RaiseException(ERROR_NOT_ENOUGH_MEMORY, 0, 0, NULL);
    return m;
}
/* Some callers' pointers are to bytes: memcpy reads and writes those too without breaking C's aliasing rules. */
static void grow(float** f, size_t n) {
    void* m;
    memcpy(&m, f, sizeof m), _aligned_free(m);
    m = NULL, memcpy(f, &m, sizeof m); /* alloc may not come back */
    m = alloc(n * 4), memcpy(f, &m, sizeof m);
}

/* NULL when the file ends before the tensor does: reading on would end the app. */
static const void* find(const Pk* p, const char* name, uint64_t* size) {
    const uint32_t n = *(const uint32_t*)(p->base + 8);
    for (uint32_t i = 0; i < n && 16 + (i + 1) * 56 <= HEADER; i++) {
        const uint8_t* e = p->base + 16 + i * 56;
        if (strncmp((const char*)e, name, 40) == 0) {
            uint64_t at, bytes;
            memcpy(&at, e + 40, 8), memcpy(&bytes, e + 48, 8);
            if (at > p->size || bytes > p->size - at) return NULL;
            if (size) *size = bytes;
            return p->base + at;
        }
    }
    return NULL;
}
/* The same for one the engine can't do without. */
static const void* need(Pk* p, const char* name, uint64_t* size) {
    const void* at = find(p, name, size);
    if (!at) p->incomplete = 1;
    return at;
}
static const float* tensor(Pk* p, int layer, const char* name) {
    char full[64];
    if (layer < 0) snprintf(full, 64, "%s", name); else snprintf(full, 64, "L%d.%s", layer, name);
    return (const float*)need(p, full, NULL);
}
static Lin linear(Pk* p, int layer, const char* name) {
    char full[64], pre[48];
    if (layer < 0) snprintf(pre, 48, "%s", name); else snprintf(pre, 48, "L%d.%s", layer, name);
    Lin l;
    uint64_t q = 0, s = 0;
    snprintf(full, 64, "%s.q", pre), l.q = (const int8_t*)find(p, full, &q);
    snprintf(full, 64, "%s.q4", pre), l.q4 = l.q ? NULL : (const uint8_t*)need(p, full, &q), q *= l.q ? 1 : 2;
    l.small = NO_VNNI && l.q4;
    snprintf(full, 64, l.small ? "%s.lut15" : "%s.lut", pre), l.lut = l.q ? NULL : (const int8_t*)need(p, full, NULL);
    snprintf(full, 64, l.small ? "%s.s15" : "%s.s", pre), l.s = (const float*)need(p, full, &s);
    snprintf(full, 64, l.small ? "%s.z15" : "%s.z", pre), l.z = (const float*)need(p, full, NULL);
    snprintf(full, 64, "%s.b", pre), l.b = (const float*)need(p, full, NULL);
    l.blocks = (int)(s / 256), l.groups = s ? (int)(q / (s / 4) / 4) : 0;
    return l;
}

/* ---- threads --------------------------------------------------------------------------------------------- */

/* Asleep after a while: the thread waited for may be waiting for this processor. */
static void wait_while(volatile LONG* at, LONG seen) {
    for (int spins = 0; ReadAcquire(at) == seen;)
        if (++spins < SPINS) _mm_pause();
        else WaitOnAddress((volatile void*)at, &seen, sizeof(LONG), INFINITE);
}
static LONG claim(Pk* p) {
    const LONG c = InterlockedIncrement(&p->next) - 1;
    return c < p->chunks ? c : -1;
}
/* A thread claims its next chunk before it starts on the current one, so it can fetch that chunk's weights meanwhile.
   When nothing is left to claim, idle threads take over what a slower one is still holding. */
static void take(Pk* p, int thread) {
    LONG c = claim(p);
    for (;;) {
        for (int t = 0; c < 0 && t < p->threads; t++) c = InterlockedExchange(&p->held[t], -1);
        if (c < 0) return;
        p->held[thread] = claim(p);
        p->fn(p, c, thread);
        c = InterlockedExchange(&p->held[thread], -1);
    }
}
typedef struct { Pk* p; int thread; } Start;
static DWORD WINAPI worker(void* arg) {
    Start s = *(Start*)arg;
    free(arg);
    Pk* p = s.p;
    LONG seen = 0;
    for (;;) {
        wait_while(&p->generation, seen);
        seen = p->generation;
        if (p->stop) return 0;
        take(p, s.thread);
        if (InterlockedDecrement(&p->left) == 0) WakeByAddressSingle((void*)&p->left);
    }
}
static void run(Pk* p, Fn fn, int chunks, int kind) {
    LARGE_INTEGER a, b, f;
    QueryPerformanceCounter(&a);
    p->fn = fn, p->chunks = chunks, p->next = 0, p->left = p->threads - 1;
    if (p->threads > 1) InterlockedIncrement(&p->generation), WakeByAddressAll((void*)&p->generation);
    take(p, 0);
    for (LONG busy; (busy = ReadAcquire(&p->left)) != 0;) wait_while(&p->left, busy);
    QueryPerformanceCounter(&b), QueryPerformanceFrequency(&f);
    p->us[kind] += (double)(b.QuadPart - a.QuadPart) * 1e6 / (double)f.QuadPart;
}

/* ---- int8 products --------------------------------------------------------------------------------------- */

/* soon: weights wanted shortly, fetched one cache line a group so that memory works while the sums run. */
INLINE void kernel(const int R, const int8_t* w, int groups, const uint8_t* x, size_t xs, vi out[ROWS][COLS], const char* soon, size_t step) {
    vi a[ROWS][COLS]; /* a copy no pointer can reach, or the compiler stores every sum on every step */
    UNROLL for (int r = 0; r < R; r++) UNROLL for (int c = 0; c < COLS; c++) a[r][c] = set1i(0);
    for (int g = 0; g < groups; g++, w += 256, x += 4, soon += step) {
        vi v[COLS];
        _mm_prefetch(soon, _MM_HINT_T1);
        UNROLL for (int c = 0; c < COLS; c++) v[c] = loadi(w + c * sizeof(vi));
        UNROLL for (int r = 0; r < R; r++) {
            int four;
            memcpy(&four, x + r * xs, 4);
            const vi u = set1i(four);
            UNROLL for (int c = 0; c < COLS; c++) a[r][c] = DOT(a[r][c], u, v[c]);
        }
    }
    UNROLL for (int r = 0; r < R; r++) UNROLL for (int c = 0; c < COLS; c++) out[r][c] = a[r][c];
}

#if NO_VNNI
/* Weights up to 15 leave room for four sums of two products in 16 bits, with activations up to 255. */
INLINE void kernel15(const int R, const int8_t* w, int groups, const uint8_t* x, size_t xs, vi out[ROWS][COLS], const char* soon, size_t step) {
    vi a[ROWS][COLS];
    UNROLL for (int r = 0; r < R; r++) UNROLL for (int c = 0; c < COLS; c++) a[r][c] = set1i(0);
    for (int g = 0; g < groups; g += 4) {
        vi b[ROWS][COLS];
        UNROLL for (int k = 0; k < 4; k++, w += 256, x += 4, soon += step) {
            _mm_prefetch(soon, _MM_HINT_T1);
            UNROLL for (int r = 0; r < R; r++) {
                int four;
                memcpy(&four, x + r * xs, 4);
                const vi u = set1i(four);
                UNROLL for (int c = 0; c < COLS; c++) {
                    const vi m = _mm256_maddubs_epi16(u, loadi(w + c * sizeof(vi)));
                    b[r][c] = k ? _mm256_add_epi16(b[r][c], m) : m;
                }
            }
        }
        UNROLL for (int r = 0; r < R; r++) UNROLL for (int c = 0; c < COLS; c++)
            a[r][c] = _mm256_add_epi32(a[r][c], _mm256_madd_epi16(b[r][c], _mm256_set1_epi16(1)));
    }
    UNROLL for (int r = 0; r < R; r++) UNROLL for (int c = 0; c < COLS; c++) out[r][c] = a[r][c];
}
#else
#define kernel15 kernel
#endif

/* 4-bit codes of one block to int8. Bits 0-1 pick one of the output's values, bit 3 is the sign. */
static void unpack_block(const Lin* l, int block, int8_t* w) {
    const uint8_t* c = l->q4 + (size_t)block * 128 * l->groups;
    const int8_t* lut = l->lut + block * 256;
#if W == 16
    const __m512i at = _mm512_broadcast_i32x4(_mm_setr_epi8(0, 0, 0, 0, 4, 4, 4, 4, 8, 8, 8, 8, 12, 12, 12, 12));
    const __m512i three = _mm512_set1_epi8(3), eight = _mm512_set1_epi8(8), zero = _mm512_setzero_si512();
    const __m512i t[4] = {loadi(lut), loadi(lut + 64), loadi(lut + 128), loadi(lut + 192)};
    for (int g = 0; g < l->groups; g++, c += 128, w += 256)
        UNROLL for (int h = 0; h < 2; h++) {
            const __m512i v = loadi(c + h * 64), n[2] = {v, _mm512_srli_epi16(v, 4)};
            UNROLL for (int k = 0; k < 2; k++) {
                const __m512i m = _mm512_shuffle_epi8(t[2 * h + k], _mm512_ternarylogic_epi32(n[k], three, at, 0xEA)); /* (n & 3) | at */
                _mm512_storeu_si512(w + (2 * h + k) * 64, _mm512_mask_sub_epi8(m, _mm512_test_epi8_mask(n[k], eight), zero, m));
            }
        }
#else
    const __m256i at = _mm256_broadcastsi128_si256(_mm_setr_epi8(0, 0, 0, 0, 4, 4, 4, 4, 8, 8, 8, 8, 12, 12, 12, 12));
    const __m256i three = _mm256_set1_epi8(3), eight = _mm256_set1_epi8(8), one = _mm256_set1_epi8(1);
    for (int g = 0; g < l->groups; g++, c += 128, w += 256)
        UNROLL for (int h = 0; h < 4; h++) {
            const __m256i v = loadi(c + h * 32), n[2] = {v, _mm256_srli_epi16(v, 4)};
            UNROLL for (int k = 0; k < 2; k++) {
                const int to = (h / 2 * 2 + k) * 64 + h % 2 * 32;
                const __m256i m = _mm256_shuffle_epi8(loadi(lut + to), _mm256_or_si256(_mm256_and_si256(n[k], three), at));
                const __m256i sign = _mm256_or_si256(_mm256_slli_epi16(_mm256_and_si256(n[k], eight), 4), one);
                _mm256_storeu_si256((__m256i*)(w + to), _mm256_sign_epi8(m, sign));
            }
        }
#endif
}

/* Outputs 64*block .. +63 for rows r0..r1: the whole block of weights stays in L2 while the rows go by. */
static void product(const Lin* l, int block, const uint8_t* X, size_t xs, const float* rs, const float* rz, int r0,
                    int r1, float* out, size_t os, int mode, float alpha, int8_t* scratch, const char* soon) {
    const float *s = l->s + block * 64, *z = l->z + block * 64, *b = l->b + block * 64;
    const int8_t* w = l->q ? l->q + (size_t)block * 256 * l->groups : scratch;
    if (!l->q) unpack_block(l, block, scratch);
    float* o = out + (mode == GLU ? block * 32 : block * 64);
    const int lines = l->q ? 4 : 2; /* per group */
    int line = 0;
    for (int at = 0; at < 64; at += COLS * W)
        for (int r = r0, R; r < r1; r += R) {
            vi a[ROWS][COLS];
            const uint8_t* x = X + r * xs;
            R = r1 - r < ROWS ? r1 - r : ROWS;
            const char* from = soon + (line < lines ? line * 64 : 0);
            const size_t step = line < lines ? lines * 64 : 0;
            line++;
#define CASE(n) case n: if (l->small) kernel15(n, w + at * 4, l->groups, x, xs, a, from, step); else kernel(n, w + at * 4, l->groups, x, xs, a, from, step); break;
            switch (R) { CASE(1) CASE(2) CASE(3) CASE(4) CASE(5) CASE(6) }
            for (int i = 0; i < R; i++) {
                const vf sr = set1(rs[r + i]), zr = set1(rz[r + i]);
                float* d = o + (r + i) * os;
                UNROLL for (int c = 0; c < COLS; c++) {
                    const int k = at + c * W;
                    const vf y = (cvtf(a[i][c]) - zr * loadf(z + k)) * (sr * loadf(s + k)) + loadf(b + k);
                    if (mode == SILU) storef(d + k, silu(y));
                    else if (mode == ADD) storef(d + k, loadf(d + k) + set1(alpha) * y);
                    else if (mode == RELU) storef(d + k, vmaxf(y, set1(0)));
                    else if (mode == STORE) storef(d + k, y);
                    else if (k < 32) storef(d + k, y);
                    else storef(d + k - 32, loadf(d + k - 32) * sigmoid(y));
                }
            }
        }
}

static const char* weights(const Lin* l, int block) {
    return l->q ? (const char*)l->q + (size_t)block * 256 * l->groups : (const char*)l->q4 + (size_t)block * 128 * l->groups;
}
static void product_chunk(Pk* p, int chunk, int thread) {
    const int part = chunk % p->split, r0 = part * p->step, r1 = r0 + p->step < p->rows ? r0 + p->step : p->rows;
    const LONG then = p->held[thread];
    if (r0 < r1)
        product(p->lin, chunk / p->split, p->X, p->xs, p->rs, p->rz, r0, r1, p->dst, p->os, p->mode, p->alpha, p->w8[thread],
                weights(p->lin, (then < 0 ? chunk : then) / p->split));
}
/* The first blocks of the next product, fetched piece by piece while the pass before it runs. */
static void fetch_early(Pk* p, int chunk) {
    const size_t all = (size_t)p->to->blocks * p->to->groups * (p->to->q ? 256 : 128), want = (size_t)p->threads << 16;
    const size_t n = (want < all ? want : all) / p->chunks;
    const char* w = weights(p->to, 0) + chunk * n;
    for (size_t i = 0; i < n; i += 64) _mm_prefetch(w + i, _MM_HINT_T1);
}
static void gemm(Pk* p, const Lin* l, int rows, float* dst, size_t os, int mode, float alpha, int kind) {
    int split = (8 * p->threads + l->blocks - 1) / l->blocks;
    const int most = (rows + 2 * ROWS - 1) / (2 * ROWS);
    split = split > most ? most : split;
    p->lin = l, p->rows = rows, p->dst = dst, p->os = os, p->mode = mode, p->alpha = alpha, p->split = split;
    p->step = (rows + split * ROWS - 1) / (split * ROWS) * ROWS;
    p->X = p->q, p->xs = FF + PAD;
    run(p, product_chunk, l->blocks * split, kind);
}

/* ---- rows: norms and rounding to u8 ------------------------------------------------------------------------- */

static void quantize(const float* x, int n, uint8_t* q, float* rs, float* rz) {
    vf lo = set1(0), hi = set1(0);
    for (int i = 0; i < n; i += W) lo = vminf(lo, loadf(x + i)), hi = vmaxf(hi, loadf(x + i));
    const float l = hmin(lo), h = hmax(hi);
    const float s = h > l ? (h - l) / 255.0f : 1.0f, z = nearbyintf(-l / s);
    const vf inv = set1(1.0f / s), zero = set1(z), top = set1(255.0f);
    for (int i = 0; i < n; i += W) store_u8(q + i, vminf(vmaxf(loadf(x + i) * inv + zero, set1(0)), top));
    *rs = s, *rz = z;
}
static void norm(const Norm* n, const float* x, float* y) {
    vf sum = set1(0), sq = set1(0);
    for (int i = 0; i < D; i += W) sum += loadf(x + i);
    const vf mean = set1(hsum(sum) / D);
    for (int i = 0; i < D; i += W) { const vf d = loadf(x + i) - mean; sq += d * d; }
    const vf inv = set1(1.0f / sqrtf(hsum(sq) / D + 1e-5f));
    for (int i = 0; i < D; i += W) storef(y + i, (loadf(x + i) - mean) * inv * loadf(n->w + i) + loadf(n->b + i));
}
#define ROW_CHUNK 8
#define EACH_ROW(t, chunk, T) for (int t = (chunk) * ROW_CHUNK; t < (T) && t < ((chunk) + 1) * ROW_CHUNK; t++)
#define ROW_CHUNKS(T) (((T) + ROW_CHUNK - 1) / ROW_CHUNK)

/* n0 (if any) normalises the stream in place; n1 (if any) normalises it into u8 for the next product. */
static void norm_chunk(Pk* p, int chunk, int thread) {
    EACH_ROW(t, chunk, p->T) {
        float y[D], *x = p->x + (size_t)t * (D + PAD);
        if (p->n0) norm(p->n0, x, x);
        if (p->n1) norm(p->n1, x, y), quantize(y, D, p->q + (size_t)t * (FF + PAD), p->rs + t, p->rz + t);
    }
    if (p->n1) fetch_early(p, chunk);
}
static void norms(Pk* p, const Norm* in_place, const Norm* next, const Lin* to) {
    p->n0 = in_place, p->n1 = next, p->to = to;
    run(p, norm_chunk, ROW_CHUNKS(p->T), T_NORM);
}
static void quantize_chunk(Pk* p, int chunk, int thread) {
    EACH_ROW(t, chunk, p->T) quantize(p->src + t * p->os, p->step, p->q + (size_t)t * (FF + PAD), p->rs + t, p->rz + t);
    fetch_early(p, chunk);
}
static void to_u8(Pk* p, float* src, size_t stride, int n, const Lin* to) {
    p->src = src, p->os = stride, p->step = n, p->to = to;
    run(p, quantize_chunk, ROW_CHUNKS(p->T), T_NORM);
}
static void feed_forward(Pk* p, const Lin* a, const Lin* b) {
    gemm(p, a, p->T, p->h, FF + PAD, SILU, 0, T_FF);
    to_u8(p, p->h, FF + PAD, FF, b);
    gemm(p, b, p->T, p->x, D + PAD, ADD, 0.5f, T_FF);
}

/* ---- attention -------------------------------------------------------------------------------------------------- */

/* acc[r][c] = sum over k of A[r][k] * B[k][c]: R rows by C vectors. */
INLINE void fkernel(const int R, const int C, int n, const float* A, size_t as, const float* B, size_t bs, vf out[8][4]) {
    vf acc[8][4];
    UNROLL for (int r = 0; r < R; r++) UNROLL for (int c = 0; c < C; c++) acc[r][c] = set1(0);
    for (int k = 0; k < n; k++) {
        vf b[4];
        UNROLL for (int c = 0; c < C; c++) b[c] = loadf(B + k * bs + c * W);
        UNROLL for (int r = 0; r < R; r++) {
            const vf a = set1(A[r * as + k]);
            UNROLL for (int c = 0; c < C; c++) acc[r][c] += a * b[c];
        }
    }
    UNROLL for (int r = 0; r < R; r++) UNROLL for (int c = 0; c < C; c++) out[r][c] = acc[r][c];
}

#define KP(p) (((p)->T + 15) / 16)
static void split_heads(Pk* p, int h, int thread) {
    const int T = p->T, stride = 3 * D + PAD;
    float *Q = p->Q + (size_t)h * p->cap * HD, *V = p->V + (size_t)h * p->cap * HD, *K = p->K + (size_t)h * p->cap * HD;
    memset(K, 0, sizeof(float) * KP(p) * 16 * HD);
    for (int t = 0; t < T; t++) {
        const float* r = p->h + (size_t)t * stride;
        memcpy(Q + t * HD, r + h * HD, HD * 4), memcpy(V + t * HD, r + 2 * D + h * HD, HD * 4);
        float* k = K + (size_t)(t / 16) * 16 * HD + t % 16;
        const float* kr = r + D + h * HD;
        for (int d = 0; d < HD; d++) k[d * 16] = kr[d];
    }
}
#define MARGIN 32
static void attend(Pk* p, int chunk, int thread) {
    enum { C = 16 / W };
    const int T = p->T, h = chunk % HEADS, i0 = chunk / HEADS * p->step, i1 = i0 + p->step < T ? i0 + p->step : T;
    const size_t ss = T + 2 * MARGIN + 16;
    const float *Q = p->Q + (size_t)h * p->cap * HD, *V = p->V + (size_t)h * p->cap * HD, *K = p->K + (size_t)h * p->cap * HD;
    const float *P = p->P + ((size_t)(p->layer - p->L) * HEADS + h) * 2 * p->R * HD, *u = p->layer->u + h * HD, *v = p->layer->v + h * HD;
    for (int i = i0, R; i < i1; i += R) {
        R = i1 - i < ROWS ? i1 - i : ROWS;
        float qu[ROWS * HD], qv[ROWS * HD], *S = p->S[thread] + MARGIN;
        memset(qu, 0, sizeof qu), memset(qv, 0, sizeof qv);
        for (int r = 0; r < R; r++)
            for (int d = 0; d < HD; d++) qu[r * HD + d] = Q[(i + r) * HD + d] + u[d], qv[r * HD + d] = Q[(i + r) * HD + d] + v[d];
        vf acc[8][4];
        for (int n = (p->R - i - R + 1) / 16; n * 16 < p->R - i + T; n++) {
            fkernel(ROWS, C, HD, qv, HD, P + (size_t)n * 16 * HD, 16, acc);
            for (int r = 0; r < R; r++)
                UNROLL for (int c = 0; c < C; c++) storef(S + r * ss + n * 16 - p->R + i + r + c * W, acc[r][c]);
        }
        for (int j = 0; j < T; j += 16) {
            fkernel(ROWS, C, HD, qu, HD, K + (size_t)j * HD, 16, acc);
            for (int r = 0; r < R; r++) UNROLL for (int c = 0; c < C; c++) {
                float* s = S + r * ss + j + c * W;
                storef(s, loadf(s) + acc[r][c]);
            }
        }
        for (int r = 0; r < R; r++) {
            float* s = S + r * ss;
            for (int j = T; j < T + 16; j++) s[j] = -1e30f;
            vf top = set1(-1e30f), sum = set1(0);
            for (int j = 0; j < T; j += W) top = vmaxf(top, loadf(s + j));
            top = set1(hmax(top));
            const vf scale = set1(0.08838834764831845f); /* 1 / sqrt(128) */
            for (int j = 0; j < T; j += W) { const vf e = vexp((loadf(s + j) - top) * scale); sum += e, storef(s + j, e); }
            const vf inv = set1(1.0f / hsum(sum));
            for (int j = 0; j < T; j += W) storef(s + j, loadf(s + j) * inv);
        }
        for (int r = R; r < ROWS; r++) memset(S + r * ss, 0, T * 4);
        for (int d = 0; d < HD; d += COLS * W) {
            fkernel(ROWS, COLS, T, S, ss, V + d, HD, acc);
            for (int r = 0; r < R; r++)
                UNROLL for (int c = 0; c < COLS; c++) storef(p->g + (size_t)(i + r) * (D + PAD) + h * HD + d + c * W, acc[r][c]);
        }
    }
}

/* The projected position of every offset i - j, in panels of 16: [layer][head][2R/16][128][16], offset R - index. */
static void pack_positions(Pk* p, int chunk, int thread) {
    for (int t = chunk * 16; t < chunk * 16 + 16; t++) {
        const float* r = p->h + (size_t)t * (D + PAD);
        for (int h = 0; h < HEADS; h++) {
            float* d = p->P + ((size_t)(p->layer - p->L) * HEADS + h) * 2 * p->R * HD + (size_t)(t / 16) * 16 * HD + t % 16;
            for (int k = 0; k < HD; k++) d[k * 16] = r[h * HD + k];
        }
    }
}
static void positions(Pk* p, int R) {
    const int n = 2 * R;
    p->R = R, grow(&p->P, (size_t)LAYERS * n * D);
    float row[D];
    for (int t = 0; t < n; t++) {
        for (int k = 0; k < D / 2; k++) {
            const double a = (R - t) * exp(-2.0 * k * log(10000.0) / D);
            row[2 * k] = (float)sin(a), row[2 * k + 1] = (float)cos(a);
        }
        quantize(row, D, p->q + (size_t)t * (FF + PAD), p->rs + t, p->rz + t);
    }
    for (int i = 0; i < LAYERS; i++) {
        p->layer = &p->L[i];
        gemm(p, &p->L[i].pos, n, p->h, D + PAD, STORE, 0, T_POS);
        run(p, pack_positions, n / 16, T_POS);
    }
}

/* ---- convolution ----------------------------------------------------------------------------------------------- */

static void depthwise(Pk* p, int chunk, int thread) {
    const Layer* l = p->layer;
    EACH_ROW(t, chunk, p->T) {
        float y[D];
        const int k0 = t < 4 ? 4 - t : 0, k1 = t + 5 > p->T ? 4 + p->T - t : 9;
        for (int c = 0; c < D; c += W) {
            vf a = loadf(l->dwb + c);
            for (int k = k0; k < k1; k++) a += loadf(l->dw + k * D + c) * loadf(p->g + (size_t)(t + k - 4) * (D + PAD) + c);
            storef(y + c, silu(a));
        }
        quantize(y, D, p->q + (size_t)t * (FF + PAD), p->rs + t, p->rz + t);
    }
}

/* 3x3, stride 2, one filter per channel, channels last; rows and columns outside the picture are zero. */
static void depthwise2d(const float* in, int width, const float* w, const float* b, float* out) {
    for (int f = 0; f < width / 2; f++)
        for (int c = 0; c < 256; c += W) {
            vf a = loadf(b + c);
            UNROLL for (int kt = 0; kt < 3; kt++) UNROLL for (int kf = 0; kf < 3; kf++)
                a += loadf(w + (kt * 3 + kf) * 256 + c) * loadf(in + ((size_t)kt * (width + 1) + 2 * f + kf) * 256 + c);
            storef(out + f * 256 + c, a);
        }
}
static void pointwise(const Lin* l, const float* in, int rows, float* out, uint8_t* q, float* rs, float* rz, int8_t* scratch) {
    for (int r = 0; r < rows; r++) quantize(in + r * 256, 256, q + r * 256, rs + r, rz + r);
    for (int b = 0; b < 4; b++) product(l, b, q, 256, rs, rz, 0, rows, out, 256, RELU, 0, scratch, weights(l, b));
}

#define HALVE(n) (((n) - 1) / 2 + 1)
#define SUB 4 /* encoder frames made per piece */
/* One piece of the 8x subsampling, from mel frames to the u8 rows of its last projection. Each stage's rows are
   made with the ones they need around them, a column of zeros on the left (index 0) and zeros outside the clip. */
static void subsample(Pk* p, int chunk, int thread) {
    const int T1 = HALVE(p->frames), T2 = HALVE(T1), T3 = p->T, a3 = chunk * SUB, n3 = a3 + SUB < T3 ? SUB : T3 - a3;
    const int a2 = 2 * a3 - 1, n2 = 2 * n3 + 1, a1 = 2 * a2 - 1, n1 = 2 * n2 + 1;
    float* s1 = p->sub[thread];                         /* [n1][65][256] */
    float* s2 = s1 + (size_t)(4 * SUB + 3) * 65 * 256;  /* [n2][33][256] */
    float* d2 = s2 + (size_t)(2 * SUB + 1) * 33 * 256;  /* [32][256] */
    float *d3 = d2 + 32 * 256, *y3 = d3 + 16 * 256, *rs = y3 + 4096, *rz = rs + 32;
    uint8_t* q = (uint8_t*)(rz + 32);
    memset(s1, 0, (size_t)n1 * 65 * 1024), memset(s2, 0, (size_t)n2 * 33 * 1024);
    for (int i = 0; i < n1; i++) {
        const int t = a1 + i;
        if (t < 0 || t >= T1) continue;
        float m[3][MELS + 1];
        for (int k = 0; k < 3; k++) {
            const int f = 2 * t - 1 + k;
            m[k][0] = 0;
            for (int j = 0; j < MELS; j++) m[k][j + 1] = f < 0 || f >= p->frames ? 0 : p->mel[(size_t)j * p->frames + f];
        }
        for (int f = 0; f < 64; f++)
            for (int c = 0; c < 256; c += W) {
                vf a = loadf(p->c0b + c);
                UNROLL for (int kt = 0; kt < 3; kt++) UNROLL for (int kf = 0; kf < 3; kf++)
                    a += loadf(p->c0w + (kt * 3 + kf) * 256 + c) * set1(m[kt][2 * f + kf]);
                storef(s1 + ((size_t)i * 65 + f + 1) * 256 + c, vmaxf(a, set1(0)));
            }
    }
    for (int i = 0; i < n2; i++) {
        if (a2 + i < 0 || a2 + i >= T2) continue;
        depthwise2d(s1 + (size_t)2 * i * 65 * 256, 64, p->d1w, p->d1b, d2);
        pointwise(&p->pw1, d2, 32, s2 + ((size_t)i * 33 + 1) * 256, q, rs, rz, p->w8[thread]);
    }
    for (int i = 0; i < n3; i++) {
        depthwise2d(s2 + (size_t)2 * i * 33 * 256, 32, p->d2w, p->d2b, d3);
        pointwise(&p->pw2, d3, 16, y3, q, rs, rz, p->w8[thread]);
        quantize(y3, 4096, p->q + (size_t)(a3 + i) * (FF + PAD), p->rs + a3 + i, p->rz + a3 + i);
    }
}

/* ---- the encoder ------------------------------------------------------------------------------------------------- */

static void reserve(Pk* p, int T) {
    if (T <= p->cap) return;
    const int cap = (T + 63) / 64 * 64, most = 2 * cap; /* the position table's rows go through the same buffers */
    p->cap = 0; /* until everything is there: memory may run out half-way */
    float** f[] = {&p->x, &p->h, &p->g, &p->Q, &p->K, &p->V, &p->rs, &p->rz};
    const size_t n[] = {(size_t)cap * (D + PAD), (size_t)cap * (FF + PAD), (size_t)cap * (D + PAD), (size_t)cap * D,
                        (size_t)cap * D, (size_t)cap * D, most, most};
    for (int i = 0; i < 8; i++) grow(f[i], n[i]);
    grow((float**)&p->q, (size_t)most * (FF + PAD) / 4);
    for (int i = 0; i < p->threads; i++) grow(&p->S[i], (size_t)ROWS * (cap + 2 * MARGIN + 16));
    positions(p, cap);
    p->cap = cap;
}

/* No frames at all once *drop is 1: the speaker went on, or the text is not needed. */
EXPORT int pk_encode(Pk* p, const float* mel, int frames, float* out, const volatile int* drop) {
    const int T = HALVE(HALVE(HALVE(frames)));
    memset(p->us, 0, sizeof p->us);
    reserve(p, T);
    p->T = T, p->frames = frames, p->mel = mel;
    run(p, subsample, (T + SUB - 1) / SUB, T_SUB);
    gemm(p, &p->subout, T, p->x, D + PAD, STORE, 0, T_SUB);
    for (int i = 0; i < LAYERS; i++) {
        if (drop && *drop) return 0;
        const Layer* l = p->layer = &p->L[i];
        norms(p, i ? &p->L[i - 1].ln_out : NULL, &l->ln_ff1, &l->ff1a);
        feed_forward(p, &l->ff1a, &l->ff1b);
        norms(p, NULL, &l->ln_att, &l->qkv);
        gemm(p, &l->qkv, T, p->h, 3 * D + PAD, STORE, 0, T_QKV);
        run(p, split_heads, HEADS, T_ATT);
        const int parts = T > 4 * ROWS * 2 ? 4 : 2;
        p->step = (T + parts * ROWS - 1) / (parts * ROWS) * ROWS;
        run(p, attend, HEADS * parts, T_ATT);
        to_u8(p, p->g, D + PAD, D, &l->out);
        gemm(p, &l->out, T, p->x, D + PAD, ADD, 1.0f, T_QKV);
        norms(p, NULL, &l->ln_conv, &l->pw1);
        gemm(p, &l->pw1, T, p->g, D + PAD, GLU, 0, T_CONV);
        run(p, depthwise, ROW_CHUNKS(T), T_DW);
        gemm(p, &l->pw2, T, p->x, D + PAD, ADD, 1.0f, T_CONV);
        norms(p, NULL, &l->ln_ff2, &l->ff2a);
        feed_forward(p, &l->ff2a, &l->ff2b);
    }
    norms(p, &p->L[LAYERS - 1].ln_out, NULL, NULL);
    for (int t = 0; t < T; t++) memcpy(out + (size_t)t * D, p->x + (size_t)t * (D + PAD), D * 4);
    return T;
}

EXPORT const double* pk_times(Pk* p) { return p->us; }

/* After a restart nothing is cached. Large reads beside the load bring the file in long before one page fault after
   another would, and nobody waits for them. */
static DWORD WINAPI fetch_weights(void* arg) {
    Pk* p = (Pk*)arg;
    for (uint64_t at = 0; at < p->size && !p->stop; at += FETCH) {
        WIN32_MEMORY_RANGE_ENTRY part = {(void*)(p->base + at), (SIZE_T)(p->size - at < FETCH ? p->size - at : FETCH)};
        PrefetchVirtualMemory(GetCurrentProcess(), 1, &part, 0);
    }
    return 0;
}
static int map_weights(Pk* p, const wchar_t* path) {
    p->file = CreateFileW(path, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_DELETE, NULL, OPEN_EXISTING, 0, NULL);
    p->map = p->file == INVALID_HANDLE_VALUE ? NULL : CreateFileMappingW(p->file, NULL, PAGE_READONLY, 0, 0, NULL);
    p->base = p->map ? (const uint8_t*)MapViewOfFile(p->map, FILE_MAP_READ, 0, 0, 0) : NULL;
    LARGE_INTEGER size;
    if (!p->base || !GetFileSizeEx(p->file, &size) || size.QuadPart < HEADER || memcmp(p->base, "PKCPU002", 8)) return 0;
    p->size = (uint64_t)size.QuadPart;
    p->fetching = CreateThread(NULL, 0, fetch_weights, p, 0, NULL);
    return 1;
}
static void start_threads(Pk* p, int threads) {
    p->threads = threads < 1 ? 1 : threads > MAXT ? MAXT : threads;
    for (int i = 0; i < MAXT; i++) p->held[i] = -1;
    for (int i = 1; i < p->threads; i++) {
        Start* s = (Start*)malloc(sizeof(Start));
        if (s) s->p = p, s->thread = i, p->workers[i] = CreateThread(NULL, 0, worker, s, 0, NULL);
        if (!p->workers[i]) { free(s), p->threads = i; break; } /* fewer do the same work */
    }
}
static void stop_threads(Pk* p) {
    p->stop = 1;
    InterlockedIncrement(&p->generation), WakeByAddressAll((void*)&p->generation);
    for (int i = 1; i < p->threads; i++) WaitForSingleObject(p->workers[i], INFINITE), CloseHandle(p->workers[i]);
    if (p->fetching) WaitForSingleObject(p->fetching, INFINITE), CloseHandle(p->fetching);
    if (p->base) UnmapViewOfFile(p->base);
    if (p->map) CloseHandle(p->map);
    if (p->file != INVALID_HANDLE_VALUE) CloseHandle(p->file);
}

/* One block of a product against plain C, on the caller's thread: an instruction this processor lacks or gets wrong
   makes the engine refuse to open instead of ending the app or writing nonsense. */
static int adds_up(const Lin* l) {
    uint8_t X[ROWS][FF + PAD];
    int8_t scratch[64 * FF];
    float rs[ROWS], rz[ROWS], out[ROWS][64];
    unsigned seed = 1;
    for (int r = 0; r < ROWS; r++) {
        rs[r] = 1.0f, rz[r] = (float)r;
        for (int i = 0; i < 4 * l->groups; i++) seed = seed * 1103515245u + 12345u, X[r][i] = (uint8_t)(seed >> 16);
    }
    product(l, 0, X[0], FF + PAD, rs, rz, 0, ROWS, out[0], 64, STORE, 0, scratch, (const char*)X);
    for (int r = 0; r < ROWS; r++)
        for (int k = 0; k < 64; k++) {
            int sum = 0;
            for (int g = 0; g < l->groups; g++)
                for (int i = 0; i < 4; i++) {
                    int w;
                    if (l->q) w = l->q[g * 256 + k * 4 + i];
                    else {
                        const int code = l->q4[g * 128 + k / 32 * 64 + k % 16 * 4 + i] >> (k % 32 < 16 ? 0 : 4) & 15;
                        w = code & 8 ? -l->lut[k * 4 + (code & 3)] : l->lut[k * 4 + (code & 3)];
                    }
                    sum += X[r][4 * g + i] * w;
                }
            const float y = ((float)sum - rz[r] * l->z[k]) * l->s[k] + l->b[k];
            if (!(fabsf(out[r][k] - y) <= 1e-4f * (1.0f + fabsf(y)))) return 0;
        }
    return 1;
}

EXPORT void pk_close(Pk* p) {
    stop_threads(p);
    float* f[] = {p->x, p->h, p->g, p->Q, p->K, p->V, p->P, p->rs, p->rz, (float*)p->q};
    for (int i = 0; i < 10; i++) _aligned_free(f[i]);
    for (int i = 0; i < p->threads; i++) _aligned_free(p->S[i]), _aligned_free(p->sub[i]), _aligned_free(p->w8[i]);
    free(p);
}

EXPORT Pk* pk_open(const wchar_t* path, int threads) {
    Pk* p = (Pk*)calloc(1, sizeof(Pk));
    if (!p) return NULL;
    if (!map_weights(p, path)) return pk_close(p), NULL;
    p->c0w = tensor(p, -1, "sub.conv0.w"), p->c0b = tensor(p, -1, "sub.conv0.b");
    p->d1w = tensor(p, -1, "sub.dw1.w"), p->d1b = tensor(p, -1, "sub.dw1.b");
    p->d2w = tensor(p, -1, "sub.dw2.w"), p->d2b = tensor(p, -1, "sub.dw2.b");
    p->pw1 = linear(p, -1, "sub.pw1"), p->pw2 = linear(p, -1, "sub.pw2"), p->subout = linear(p, -1, "sub.out");
    for (int i = 0; i < LAYERS; i++) {
        Layer* l = &p->L[i];
        l->ln_ff1.w = tensor(p, i, "ff1.ln.w"), l->ln_ff1.b = tensor(p, i, "ff1.ln.b");
        l->ln_att.w = tensor(p, i, "ln_att.w"), l->ln_att.b = tensor(p, i, "ln_att.b");
        l->ln_conv.w = tensor(p, i, "ln_conv.w"), l->ln_conv.b = tensor(p, i, "ln_conv.b");
        l->ln_ff2.w = tensor(p, i, "ff2.ln.w"), l->ln_ff2.b = tensor(p, i, "ff2.ln.b");
        l->ln_out.w = tensor(p, i, "ln_out.w"), l->ln_out.b = tensor(p, i, "ln_out.b");
        l->ff1a = linear(p, i, "ff1.w1"), l->ff1b = linear(p, i, "ff1.w2"), l->ff2a = linear(p, i, "ff2.w1"), l->ff2b = linear(p, i, "ff2.w2");
        l->qkv = linear(p, i, "qkv"), l->pos = linear(p, i, "pos"), l->out = linear(p, i, "out");
        l->pw1 = linear(p, i, "pw1"), l->pw2 = linear(p, i, "pw2");
        l->u = tensor(p, i, "u"), l->v = tensor(p, i, "v"), l->dw = tensor(p, i, "dw.w"), l->dwb = tensor(p, i, "dw.b");
    }
    if (p->incomplete || !adds_up(&p->L[0].ff1a)) return pk_close(p), NULL;
    start_threads(p, threads);
    const size_t sub = ((size_t)(4 * SUB + 3) * 65 * 256 + (size_t)(2 * SUB + 1) * 33 * 256 + 48 * 256 + 4096 + 64) * 4 + 32 * 256;
    for (int i = 0; i < p->threads; i++) { /* not with alloc, which would leave the threads and the file behind */
        p->sub[i] = (float*)_aligned_malloc(sub + 256, 64), p->w8[i] = (int8_t*)_aligned_malloc(64 * FF + 256, 64);
        if (!p->sub[i] || !p->w8[i]) return pk_close(p), NULL;
    }
    return p;
}
