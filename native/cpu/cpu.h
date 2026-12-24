/* What the processor engines share: the file with the weights, the threads, the arithmetic, and the layers of a transformer
   encoder.

   Each engine is one C file that includes this, compiled once per instruction set (build.py): AVX-512 VNNI, AVX-VNNI,
   AVX2, and SSE4.1 for processors without that. Weights are int8, activations u8, everything else fp32, and the weights'
   file is memory-mapped. Work is cut into small pieces that threads take from a counter, so a fast core simply takes more
   of them than a slow one and nobody waits for an efficiency core's fixed share. */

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
#define PAD 64    /* extra floats per row, so rows a power of two apart don't fight for the same cache sets */
#define ROWS 6    /* rows of activations per kernel call */
#define MAXT 32
#define FETCH ((uint64_t)64 << 20) /* bytes of the file asked for at once */
#define HEADER 131072 /* the file's first tensor comes after this */
#define SPINS 2000    /* then a waiting thread sleeps: about 50 us */
#define KINDS 8       /* of work whose time is counted */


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
#define COLS 2
#if defined(__AVX2__)
#define W 8
#define mm(name) _mm256_##name
typedef __m256 vf;
typedef __m256i vi;
#define loadi(p) _mm256_loadu_si256((const __m256i*)(p))
INLINE float hsum(vf v) { float t[8]; _mm256_storeu_ps(t, v); return t[0] + t[1] + t[2] + t[3] + t[4] + t[5] + t[6] + t[7]; }
#else
#define W 4
#define mm(name) _mm_##name
typedef __m128 vf;
typedef __m128i vi;
#define loadi(p) _mm_loadu_si128((const __m128i*)(p))
INLINE float hsum(vf v) { float t[4]; _mm_storeu_ps(t, v); return t[0] + t[1] + t[2] + t[3]; }
#endif
#define set1(a) mm(set1_ps)(a)
#define loadf(p) mm(loadu_ps)(p)
#define storef(p, v) mm(storeu_ps)(p, v)
#define set1i(a) mm(set1_epi32)(a)
#define cvtf(v) mm(cvtepi32_ps)(v)
#define vmaxf(a, b) mm(max_ps)(a, b)
#define vminf(a, b) mm(min_ps)(a, b)
INLINE float hmax(vf v) { float t[W], m; storef(t, v); m = t[0]; for (int i = 1; i < W; i++) m = t[i] > m ? t[i] : m; return m; }
INLINE float hmin(vf v) { float t[W], m; storef(t, v); m = t[0]; for (int i = 1; i < W; i++) m = t[i] < m ? t[i] : m; return m; }
#if defined(__AVXVNNI__)
#define DOT(acc, u, s) _mm256_dpbusd_avx_epi32(acc, u, s)
#elif defined(__AVX512VNNI__)
#define DOT(acc, u, s) _mm256_dpbusd_epi32(acc, u, s)
#else
#define NO_VNNI 1 /* VPMADDUBSW adds two products in 16 bits: 255 times two weights, which cpu_pack_file.py keeps to 128 together */
#define DOT(acc, u, s) mm(add_epi32)(acc, mm(madd_epi16)(mm(maddubs_epi16)(u, s), mm(set1_epi16)(1)))
#endif
#if W == 4
INLINE void store_u8(uint8_t* p, vf v) {
    const __m128i s = _mm_packs_epi32(_mm_cvtps_epi32(v), _mm_setzero_si128());
    const int four = _mm_cvtsi128_si32(_mm_packus_epi16(s, s));
    memcpy(p, &four, 4);
}
INLINE vf pow2(vf x, vf n) { return _mm_castsi128_ps(_mm_add_epi32(_mm_castps_si128(x), _mm_slli_epi32(_mm_cvtps_epi32(n), 23))); }
#else
INLINE void store_u8(uint8_t* p, vf v) {
    const __m256i i = _mm256_cvtps_epi32(v);
    const __m128i s = _mm_packs_epi32(_mm256_castsi256_si128(i), _mm256_extracti128_si256(i, 1));
    _mm_storel_epi64((__m128i*)p, _mm_packus_epi16(s, s));
}
INLINE vf pow2(vf x, vf n) {
    return _mm256_castsi256_ps(_mm256_add_epi32(_mm256_castps_si256(x), _mm256_slli_epi32(_mm256_cvtps_epi32(n), 23)));
}
#endif
#define roundf_(v) mm(round_ps)(v, 8)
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

typedef struct { const float *w, *b; } Norm;

/* ---- the pool ------------------------------------------------------------------------------------------ */

typedef struct Pool Pool;
typedef void (*Fn)(Pool*, int chunk, int thread);
struct Pool {
    HANDLE file, map, fetching, workers[MAXT];
    const uint8_t* base;
    uint64_t size;
    int incomplete; /* the file lacks something the engine needs, or has less or more of it than the engine reads */
    int threads;
    volatile LONG generation, left, next, stop, held[MAXT]; /* held: the chunk a thread will do after its current one, or -1 */
    Fn fn;
    int chunks;
    float* S[MAXT]; /* each thread's attention scores */
    /* what the running pass works on */
    const uint8_t* X;
    size_t xs, os;
    float* dst;
    int rows, split, step;
    double us[KINDS];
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
static const void* find(const Pool* p, const char* name, uint64_t* size) {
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
/* The same for one the engine can't do without, and reads this many bytes of. */
static const void* need(Pool* p, const char* name, uint64_t bytes) {
    uint64_t there = 0;
    const void* at = find(p, name, &there);
    if (!at || there != bytes) p->incomplete = 1;
    return at;
}
static const void* may_have(Pool* p, const char* name, uint64_t bytes) { return find(p, name, NULL) ? need(p, name, bytes) : NULL; }
/* What an engine makes of a damaged file, once it has closed it. Raised as alloc's is: Skryb then packs the model again. */
static void* damaged(void) {
    RaiseException(ERROR_FILE_CORRUPT, 0, 0, NULL);
    return NULL;
}
static const float* tensor(Pool* p, int layer, const char* name, size_t floats) {
    char full[64];
    if (layer < 0) snprintf(full, 64, "%s", name); else snprintf(full, 64, "L%d.%s", layer, name);
    return (const float*)need(p, full, floats * 4);
}

/* ---- threads --------------------------------------------------------------------------------------------- */

/* Asleep after a while: the thread waited for may be waiting for this processor. */
static void wait_while(volatile LONG* at, LONG seen) {
    for (int spins = 0; ReadAcquire(at) == seen;)
        if (++spins < SPINS) _mm_pause();
        else WaitOnAddress((volatile void*)at, &seen, sizeof(LONG), INFINITE);
}
static LONG claim(Pool* p) {
    const LONG c = InterlockedIncrement(&p->next) - 1;
    return c < p->chunks ? c : -1;
}
/* A thread claims its next chunk before it starts on the current one, so it can fetch that chunk's weights meanwhile.
   When nothing is left to claim, idle threads take over what a slower one is still holding. */
static void take(Pool* p, int thread) {
    LONG c = claim(p);
    for (;;) {
        for (int t = 0; c < 0 && t < p->threads; t++) c = InterlockedExchange(&p->held[t], -1);
        if (c < 0) return;
        p->held[thread] = claim(p);
        p->fn(p, c, thread);
        c = InterlockedExchange(&p->held[thread], -1);
    }
}
typedef struct { Pool* p; int thread; } Start;
static DWORD WINAPI worker(void* arg) {
    Start s = *(Start*)arg;
    free(arg);
    Pool* p = s.p;
    LONG seen = 0;
    for (;;) {
        wait_while(&p->generation, seen);
        seen = p->generation;
        if (p->stop) return 0;
        take(p, s.thread);
        if (InterlockedDecrement(&p->left) == 0) WakeByAddressSingle((void*)&p->left);
    }
}
static void run(Pool* p, Fn fn, int chunks, int kind) {
    LARGE_INTEGER a, b, f;
    QueryPerformanceCounter(&a);
    p->fn = fn, p->chunks = chunks, p->next = 0, p->left = p->threads - 1;
    if (p->threads > 1) InterlockedIncrement(&p->generation), WakeByAddressAll((void*)&p->generation);
    take(p, 0);
    for (LONG busy; (busy = ReadAcquire(&p->left)) != 0;) wait_while(&p->left, busy);
    QueryPerformanceCounter(&b), QueryPerformanceFrequency(&f);
    p->us[kind] += (double)(b.QuadPart - a.QuadPart) * 1e6 / (double)f.QuadPart;
}

/* After a restart nothing is cached. Large reads beside the load bring the file in long before one page fault after
   another would, and nobody waits for them. */
static DWORD WINAPI fetch_weights(void* arg) {
    Pool* p = (Pool*)arg;
    for (uint64_t at = 0; at < p->size && !p->stop; at += FETCH) {
        WIN32_MEMORY_RANGE_ENTRY part = {(void*)(p->base + at), (SIZE_T)(p->size - at < FETCH ? p->size - at : FETCH)};
        PrefetchVirtualMemory(GetCurrentProcess(), 1, &part, 0);
    }
    return 0;
}
static int map_weights(Pool* p, const wchar_t* path) {
    p->file = CreateFileW(path, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_DELETE, NULL, OPEN_EXISTING, 0, NULL);
    p->map = p->file == INVALID_HANDLE_VALUE ? NULL : CreateFileMappingW(p->file, NULL, PAGE_READONLY, 0, 0, NULL);
    p->base = p->map ? (const uint8_t*)MapViewOfFile(p->map, FILE_MAP_READ, 0, 0, 0) : NULL;
    LARGE_INTEGER size;
    if (!p->base || !GetFileSizeEx(p->file, &size) || size.QuadPart < HEADER || memcmp(p->base, "PKCPU002", 8)) return 0;
    p->size = (uint64_t)size.QuadPart;
    p->fetching = CreateThread(NULL, 0, fetch_weights, p, 0, NULL);
    return 1;
}
static void start_threads(Pool* p, int threads) {
    p->threads = threads < 1 ? 1 : threads > MAXT ? MAXT : threads;
    for (int i = 0; i < MAXT; i++) p->held[i] = -1;
    for (int i = 1; i < p->threads; i++) {
        Start* s = (Start*)malloc(sizeof(Start));
        if (s) s->p = p, s->thread = i, p->workers[i] = CreateThread(NULL, 0, worker, s, 0, NULL);
        if (!p->workers[i]) { free(s), p->threads = i; break; } /* fewer do the same work */
    }
}
static void stop_threads(Pool* p) {
    p->stop = 1;
    InterlockedIncrement(&p->generation), WakeByAddressAll((void*)&p->generation);
    for (int i = 1; i < p->threads; i++) WaitForSingleObject(p->workers[i], INFINITE), CloseHandle(p->workers[i]);
    if (p->fetching) WaitForSingleObject(p->fetching, INFINITE), CloseHandle(p->fetching);
    if (p->base) UnmapViewOfFile(p->base);
    if (p->map) CloseHandle(p->map);
    if (p->file != INVALID_HANDLE_VALUE) CloseHandle(p->file);
}

/* ---- fp32 ------------------------------------------------------------------------------------------------- */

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

#define ROW_CHUNK 8
#define EACH_ROW(t, chunk, T) for (int t = (chunk) * ROW_CHUNK; t < (T) && t < ((chunk) + 1) * ROW_CHUNK; t++)
#define ROW_CHUNKS(T) (((T) + ROW_CHUNK - 1) / ROW_CHUNK)
static void lnorm(const Norm* n, int d, const float* x, float* y) {
    vf sum = set1(0), sq = set1(0);
    for (int i = 0; i < d; i += W) sum += loadf(x + i);
    const vf mean = set1(hsum(sum) / d);
    for (int i = 0; i < d; i += W) { const vf v = loadf(x + i) - mean; sq += v * v; }
    const vf inv = set1(1.0f / sqrtf(hsum(sq) / d + 1e-5f));
    for (int i = 0; i < d; i += W) storef(y + i, (loadf(x + i) - mean) * inv * loadf(n->w + i) + loadf(n->b + i));
}

/* ---- int8 products with a scale per GROUP activations: a language model's rows have a few very large values ---- */

#define GROUP 64
#define STEPS (GROUP / 4)
#define SHIFT 7 /* the zero point is 1 << SHIFT */
#define MOST_PER_HEAD 128
#define MOST_LAYERS 99

#if W == 16
#define widen16(p) _mm512_cvtepi16_epi32(_mm256_loadu_si256((const __m256i*)(p)))
#define shl(v, n) _mm512_slli_epi32(v, n)
#define absf(v) _mm512_abs_ps(v)
#define any_reaches(y, m) (_mm512_cmp_ps_mask(y, m, _CMP_GE_OQ) != 0)
#elif W == 4
#define widen16(p) _mm_cvtepi16_epi32(_mm_loadl_epi64((const __m128i*)(p)))
#define shl(v, n) _mm_slli_epi32(v, n)
#define absf(v) _mm_andnot_ps(set1(-0.0f), v)
#define any_reaches(y, m) (_mm_movemask_ps(_mm_cmpge_ps(y, m)) != 0)
#else
#define widen16(p) _mm256_cvtepi16_epi32(_mm_loadu_si128((const __m128i*)(p)))
#define shl(v, n) _mm256_slli_epi32(v, n)
#define absf(v) _mm256_andnot_ps(set1(-0.0f), v)
#define any_reaches(y, m) (_mm256_movemask_ps(_mm256_cmp_ps(y, m, _CMP_GE_OQ)) != 0)
#endif

/* z: minus each group's weight sum, so the zero point can be taken out before the group is scaled. */
typedef struct { const int8_t* q; const int16_t* z; const float *s, *b; int blocks, groups; } GLin;
typedef struct { float v; int i; } Best;
/* The first token of equals, whichever threads met them. */
INLINE void keep_best(Best* b, float v, int i) { if (v > b->v || (v == b->v && i < b->i)) *b = (Best){v, i}; }
enum { G_STORE, G_ADD, G_GELU, G_SWIGLU, G_ARGMAX, G_GLU };
/* Products whose second half of outputs goes through a curve and multiplies the first. */
#ifdef WITH_GLU
#define GATED(mode) ((mode) == G_SWIGLU || (mode) == G_GLU)
#define GATE(mode, y) ((mode) == G_GLU ? sigmoid(y) : silu(y))
#else
#define GATED(mode) ((mode) == G_SWIGLU)
#define GATE(mode, y) silu(y)
#endif
enum { G_LAYERS, G_ROWS, G_OWN }; /* what the time went into; an engine's own kinds follow */
#define WIDEST 8192        /* inputs of the widest product: a Qwen audio token's 16 pixels of 512 channels */
#define XS (WIDEST + 64)   /* bytes from one u8 row to the next */
#define GSS (WIDEST / GROUP + 8)

/* An engine whose activations get a scale per GROUP inputs. */
typedef struct {
    Pool p; /* first, so the pool's Pool* is also this */
    float *x, *h, *g, *gs; /* rows of the model, twice of what is made of them, and the scales of X */
    uint8_t* X;
    Best* best[MAXT];
    /* a transformer encoder */
    int width, heads, middle, window; /* window: rows that attend to each other */
    const float* turn;                /* [row][cos of half a head, sin of it], or NULL without rotary positions */
    float *EK, *EV;
    int ecap, scores; /* rows EK and EV hold per head; floats from one row of attention scores to the next */
    /* what the running pass works on */
    const GLin* gl;
    const float *rn, *src;
    const Norm* ln;
    size_t stride, ostride, gstride;
    int n, ins, gmode, each, from; /* from: the first row */
    float eps;
} Groups;

static void rms(const float* w, float eps, int n, const float* x, float* y, float scale) {
    vf sq = set1(0);
    for (int i = 0; i < n; i += W) { const vf v = loadf(x + i); sq += v * v; }
    const vf inv = set1(scale / sqrtf(hsum(sq) / n + eps));
    for (int i = 0; i < n; i += W) storef(y + i, loadf(x + i) * inv * loadf(w + i));
}
INLINE vf vgelu(vf x) { /* x * Phi(x), erf by Abramowitz and Stegun 7.1.26: within 1.5e-7 */
    const vf z = absf(x) * set1(0.70710678118654752f), t = set1(1.0f) / (set1(1.0f) + set1(0.3275911f) * z);
    vf p = set1(1.061405429f) * t + set1(-1.453152027f);
    p = p * t + set1(1.421413741f), p = p * t + set1(-0.284496736f), p = p * t + set1(0.254829592f);
    const vf tail = p * t * vexp(-z * z) * set1(0.5f); /* 1 - Phi(|x|) */
    return vmaxf(x, set1(0)) - absf(x) * tail;
}

INLINE void gkernel(const int R, const int lines, const int8_t* w, const int16_t* z, int groups, const uint8_t* x, size_t xs,
                    const float* gs, size_t gss, vf out[ROWS][COLS], const char* soon) {
    vf f[ROWS][COLS];
    UNROLL for (int r = 0; r < R; r++) UNROLL for (int c = 0; c < COLS; c++) f[r][c] = set1(0);
    for (int g = 0; g < groups; g++, z += 64, gs++) {
        vi a[ROWS][COLS];
        UNROLL for (int c = 0; c < COLS; c++) {
            const vi zero = shl(widen16(z + c * W), SHIFT);
            UNROLL for (int r = 0; r < R; r++) a[r][c] = zero;
        }
        for (int k = 0; k < STEPS; k++, w += 256, x += 4, soon += 256) {
            vi v[COLS];
            UNROLL for (int i = 0; i < lines; i++) _mm_prefetch(soon + i * 64, _MM_HINT_T1);
            UNROLL for (int c = 0; c < COLS; c++) v[c] = loadi(w + c * sizeof(vi));
            UNROLL for (int r = 0; r < R; r++) {
                int four;
                memcpy(&four, x + r * xs, 4);
                const vi u = set1i(four);
                UNROLL for (int c = 0; c < COLS; c++) a[r][c] = DOT(a[r][c], u, v[c]);
            }
        }
        UNROLL for (int r = 0; r < R; r++) {
            const vf s = set1(gs[r * gss]);
            UNROLL for (int c = 0; c < COLS; c++) f[r][c] += cvtf(a[r][c]) * s;
        }
    }
    UNROLL for (int r = 0; r < R; r++) UNROLL for (int c = 0; c < COLS; c++) out[r][c] = f[r][c];
}

static const int8_t* block_at(const GLin* l, int block) { return l->q + (size_t)block * 256 * STEPS * l->groups; }
static void gproduct(const GLin* l, int block, const uint8_t* X, size_t xs, const float* gs, size_t gss, int r0, int r1,
                     float* out, size_t os, int mode, Best* best, const char* soon) {
    const int8_t* w = block_at(l, block);
    const int16_t* z = l->z + (size_t)block * 64 * l->groups;
    const float *s = l->s + block * 64, *b = l->b ? l->b + block * 64 : NULL;
    const int few = (r1 - r0 + ROWS - 1) / ROWS * (64 / (COLS * W)) < 4;
    int call = 0;
    for (int at = 0; at < 64; at += COLS * W)
        for (int r = r0, R; r < r1; r += R) {
            vf a[ROWS][COLS];
            R = r1 - r < ROWS ? r1 - r : ROWS;
            const char* from = few ? soon : call < 4 ? soon + call * 64 : (const char*)w;
            call++;
#define GCASE(n) case n: if (few && at == 0) gkernel(n, 4, w + at * 4, z + at, l->groups, X + r * xs, xs, gs + r * gss, gss, a, from); \
                         else gkernel(n, 1, w + at * 4, z + at, l->groups, X + r * xs, xs, gs + r * gss, gss, a, from); break;
            switch (R) { GCASE(1) GCASE(2) GCASE(3) GCASE(4) GCASE(5) GCASE(6) }
            for (int i = 0; i < R; i++) {
                float* d = out + (r + i) * os + (GATED(mode) ? block * 32 : block * 64);
                UNROLL for (int c = 0; c < COLS; c++) {
                    const int k = at + c * W;
                    vf y = a[i][c] * loadf(s + k);
                    if (b) y += loadf(b + k);
                    if (mode == G_STORE) storef(d + k, y);
                    else if (mode == G_ADD) storef(d + k, loadf(d + k) + y);
                    else if (mode == G_GELU) storef(d + k, vgelu(y));
                    else if (GATED(mode)) { if (k < 32) storef(d + k, y); else storef(d + k - 32, loadf(d + k - 32) * GATE(mode, y)); }
                    else if (any_reaches(y, set1(best[r + i].v))) {
                        float v[W];
                        storef(v, y);
                        for (int j = 0; j < W; j++) keep_best(best + r + i, v[j], block * 64 + k + j);
                    }
                }
            }
        }
}
static void gchunk(Pool* p, int chunk, int thread) {
    Groups* q = (Groups*)p;
    const int part = chunk % p->split, r0 = part * p->step, r1 = r0 + p->step < p->rows ? r0 + p->step : p->rows, b0 = chunk / p->split * q->each;
    const LONG then = p->held[thread];
    if (r0 >= r1) return;
    for (int b = b0; b < b0 + q->each && b < q->gl->blocks; b++) {
        const int next = b + 1 < b0 + q->each ? b + 1 : then < 0 ? b : then / p->split * q->each;
        gproduct(q->gl, b, p->X, p->xs, q->gs, GSS, r0, r1, p->dst, p->os, q->gmode, q->best[thread],
                 (const char*)block_at(q->gl, next < q->gl->blocks ? next : b));
    }
}
static void ggemm(void* engine, const GLin* l, int rows, float* dst, size_t os, int mode, int kind) {
    Groups* q = (Groups*)engine;
    Pool* p = &q->p;
    int split = (8 * p->threads + l->blocks - 1) / l->blocks;
    const int most = (rows + 2 * ROWS - 1) / (2 * ROWS);
    split = split > most ? most : split;
    q->gl = l, q->gmode = mode, q->each = l->blocks > 1024 ? 4 : 1;
    p->rows = rows, p->dst = dst, p->os = os, p->split = split, p->step = (rows + split * ROWS - 1) / (split * ROWS) * ROWS;
    p->X = q->X, p->xs = XS;
    run(p, gchunk, (l->blocks + q->each - 1) / q->each * split, kind);
}

static void gquantize(const float* x, int n, uint8_t* q, float* gs) {
    for (int i = 0; i < n; i += GROUP, gs++) {
        vf m = set1(0);
        UNROLL for (int k = 0; k < GROUP; k += W) m = vmaxf(m, absf(loadf(x + i + k)));
        const float top = hmax(m), s = top > 0 ? top / 127.0f : 1.0f;
        const vf inv = set1(1.0f / s), zero = set1((float)(1 << SHIFT));
        UNROLL for (int k = 0; k < GROUP; k += W) store_u8(q + i + k, loadf(x + i + k) * inv + zero);
        *gs = s;
    }
}
/* Rows to u8, through a norm when there is one. */
static void rows_chunk(Pool* p, int chunk, int thread) {
    Groups* q = (Groups*)p;
    EACH_ROW(t, chunk, q->n) {
        float y[WIDEST];
        const float* x = q->src + (q->from + t) * q->stride;
        if (q->rn) rms(q->rn, q->eps, q->ins, x, y, 1), x = y;
        else if (q->ln) lnorm(q->ln, q->ins, x, y), x = y;
        gquantize(x, q->ins, q->X + (size_t)t * XS, q->gs + (size_t)t * GSS);
    }
}
static void to_groups(void* engine, const float* src, size_t stride, int ins, int n, const float* rn, const Norm* ln) {
    Groups* q = (Groups*)engine;
    q->src = src, q->stride = stride, q->ins = ins, q->n = n, q->rn = rn, q->ln = ln;
    run(&q->p, rows_chunk, ROW_CHUNKS(n), G_ROWS);
}

/* The packer pads both to whole blocks and groups. */
static GLin glin(Pool* p, const char* pre, int outputs, int inputs) {
    char full[64];
    GLin l = {.blocks = (outputs + 63) / 64, .groups = (inputs + GROUP - 1) / GROUP};
    const uint64_t rows = (uint64_t)l.blocks * 64, sums = rows * l.groups;
    snprintf(full, 64, "%s.q", pre), l.q = (const int8_t*)need(p, full, sums * GROUP);
    snprintf(full, 64, "%s.z", pre), l.z = (const int16_t*)need(p, full, sums * 2);
    snprintf(full, 64, "%s.s", pre), l.s = (const float*)need(p, full, rows * 4);
    snprintf(full, 64, "%s.b", pre), l.b = (const float*)may_have(p, full, rows * 4);
    return l;
}
static GLin layer_glin(Pool* p, char kind, int i, const char* name, int outputs, int inputs) {
    char full[48];
    snprintf(full, 48, "%c%d.%s", kind, i, name);
    return glin(p, full, outputs, inputs);
}
static const float* layer_f32(Pool* p, char kind, int i, const char* name, size_t floats) {
    char full[48];
    snprintf(full, 48, "%c%d.%s", kind, i, name);
    return (const float*)need(p, full, floats * 4);
}
/* As adds_up, for a product with a scale per group. */
static int groups_add_up(const GLin* l) {
    uint8_t X[ROWS][XS];
    float gs[ROWS][GSS], out[ROWS][64];
    unsigned seed = 1;
    for (int r = 0; r < ROWS; r++) {
        for (int i = 0; i < GROUP * l->groups; i++) seed = seed * 1103515245u + 12345u, X[r][i] = (uint8_t)((seed >> 16) % (2 << SHIFT));
        for (int g = 0; g < l->groups; g++) gs[r][g] = 0.01f * (float)(1 + (r + g) % 5);
    }
    gproduct(l, 0, X[0], XS, gs[0], GSS, 0, ROWS, out[0], 64, G_STORE, NULL, (const char*)X);
    for (int r = 0; r < ROWS; r++)
        for (int k = 0; k < 64; k++) {
            float y = 0, size = 0;
            for (int g = 0; g < l->groups; g++) {
                int sum = l->z[g * 64 + k] * (1 << SHIFT);
                for (int i = 0; i < GROUP; i++) sum += X[r][g * GROUP + i] * l->q[(g * STEPS + i / 4) * 256 + k * 4 + i % 4];
                const float part = (float)sum * gs[r][g];
                y += part, size += fabsf(part);
            }
            y = y * l->s[k] + (l->b ? l->b[k] : 0);
            if (!(fabsf(out[r][k] - y) <= 1e-4f * (1.0f + size * l->s[k]))) return 0;
        }
    return 1;
}

/* The same with weights made up here, for Skryb to ask before there is a model. */
static int groups_work_here(void) {
    int8_t q[256 * STEPS];
    int16_t z[64];
    float s[64];
    for (int i = 0; i < 256 * STEPS; i++) q[i] = (int8_t)(i * 37 % 129 - 64); /* two neighbours are never more than 128 together */
    for (int k = 0; k < 64; k++) z[k] = (int16_t)(100 - 9 * k), s[k] = 0.001f * (float)(k + 1);
    const GLin l = {.q = q, .z = z, .s = s, .blocks = 1, .groups = 1};
    return groups_add_up(&l);
}

/* ---- attention: R rows of queries (scaled) against panels of 16 keys, each row seeing keys 0 .. upto[r] - 1 ---- */

/* Vectors of a panel that one call of fkernel takes, from column k on: the whole panel, or half of it where 16 columns
   would need more registers than there are. */
#if W == 4
#define PANEL 2
#define PANEL_AT(p, dim, k) ((p) + (size_t)((k) / 16) * 16 * (dim) + (k) % 16)
#else
#define PANEL (16 / W)
#define PANEL_AT(p, dim, k) ((p) + (size_t)(k) * (dim))
#endif

INLINE void attend_rows(int R, const float* A, int dim, const float* K, const float* V, const int* upto, float* S, size_t ss, float* out, size_t os) {
    enum { C = PANEL };
    vf acc[8][4];
    int last = 0;
    for (int r = 0; r < R; r++) last = upto[r] > last ? upto[r] : last;
    for (int j = 0; j < last; j += C * W) {
        fkernel(ROWS, C, dim, A, dim, PANEL_AT(K, dim, j), 16, acc);
        for (int r = 0; r < R; r++) UNROLL for (int c = 0; c < C; c++) storef(S + r * ss + j + c * W, acc[r][c]);
    }
    for (int r = 0; r < R; r++) {
        float* s = S + r * ss;
        const int n = upto[r], whole = (n + W - 1) / W * W;
        for (int j = n; j < last + 16; j++) s[j] = -1e30f;
        vf top = set1(-1e30f), sum = set1(0);
        for (int j = 0; j < whole; j += W) top = vmaxf(top, loadf(s + j));
        top = set1(hmax(top));
        for (int j = 0; j < whole; j += W) { const vf e = vexp(loadf(s + j) - top); sum += e, storef(s + j, e); }
        const vf inv = set1(1.0f / hsum(sum));
        for (int j = 0; j < whole; j += W) storef(s + j, loadf(s + j) * inv);
        for (int j = n; j < last; j++) s[j] = 0;
    }
    for (int r = R; r < ROWS; r++) memset(S + r * ss, 0, last * 4);
    for (int d = 0; d < dim; d += COLS * W) {
#ifdef WITH_HALF_BLOCKS
        if (d + COLS * W > dim) { /* the last 32 of a head of 96 or 160 */
            fkernel(ROWS, COLS / 2, last, S, ss, V + d, dim, acc);
            for (int r = 0; r < R; r++) UNROLL for (int c = 0; c < COLS / 2; c++) storef(out + r * os + d + c * W, acc[r][c]);
            break;
        }
#endif
        fkernel(ROWS, COLS, last, S, ss, V + d, dim, acc);
        for (int r = 0; r < R; r++) UNROLL for (int c = 0; c < COLS; c++) storef(out + r * os + d + c * W, acc[r][c]);
    }
}

/* ---- the layers of a transformer encoder -------------------------------------------------------------------- */

typedef struct { Norm n1, n2; GLin qkv, out, fc1, fc2; } Encoder;

/* Queries and keys under their row's position. */
static void turn_chunk(Pool* p, int chunk, int thread) {
    Groups* q = (Groups*)p;
    const int dim = q->width / q->heads;
    EACH_ROW(t, chunk, q->n) {
        const float *co = q->turn + (size_t)t * dim, *si = co + dim / 2;
        for (int h = 0; h < 2 * q->heads; h++) {
            float* v = q->h + (size_t)t * q->ostride + h * dim;
            for (int d = 0; d < dim / 2; d += W) {
                const vf a = loadf(v + d), b = loadf(v + dim / 2 + d), c = loadf(co + d), s = loadf(si + d);
                storef(v + d, a * c - b * s), storef(v + dim / 2 + d, b * c + a * s);
            }
        }
    }
}
/* Keys in panels of 16 rows, each window from a new panel on. */
#define PANELS(rows) (((rows) + 15) / 16 * 16)
static void file_keys(Pool* p, int h, int thread) {
    Groups* q = (Groups*)p;
    const int dim = q->width / q->heads;
    for (int t = 0; t < q->n; t++) {
        const size_t at = (size_t)h * q->ecap + t / q->window * PANELS(q->window) + t % q->window;
        const float* r = q->h + (size_t)t * q->ostride + q->width + h * dim;
        float* k = q->EK + at / 16 * 16 * dim + at % 16;
        for (int d = 0; d < dim; d++) k[d * 16] = r[d];
        memcpy(q->EV + at * dim, r + q->width, dim * 4);
    }
}
static void attend_window(Pool* p, int chunk, int thread) {
    Groups* q = (Groups*)p;
    const int dim = q->width / q->heads, h = chunk % q->heads, i0 = chunk / q->heads * p->step, i1 = i0 + p->step < q->n ? i0 + p->step : q->n;
    const float scale = 1.0f / sqrtf((float)dim);
    for (int i = i0, R; i < i1; i += R) {
        const int w = i / q->window, end = (w + 1) * q->window < q->n ? (w + 1) * q->window : q->n;
        const size_t at = ((size_t)h * q->ecap + w * PANELS(q->window)) * dim;
        float A[ROWS * MOST_PER_HEAD];
        int upto[ROWS];
        R = i1 - i < ROWS ? i1 - i : ROWS, R = end - i < R ? end - i : R;
        memset(A, 0, sizeof A);
        for (int r = 0; r < R; r++) {
            const float* s = q->h + (size_t)(i + r) * q->ostride + h * dim;
            for (int d = 0; d < dim; d++) A[r * dim + d] = s[d] * scale;
            upto[r] = end - w * q->window;
        }
        attend_rows(R, A, dim, q->EK + at, q->EV + at, upto, p->S[thread], q->scores, q->g + (size_t)i * q->gstride + h * dim, q->gstride);
    }
}
/* n rows of x, which are *xs* floats apart as those of g are; h holds the wider of 3 * width and middle, plus PAD. */
static void encode(void* engine, const Encoder* layers, int count, int n, size_t xs) {
    Groups* q = (Groups*)engine;
    Pool* p = &q->p;
    q->from = 0, q->gstride = xs;
    for (const Encoder* l = layers; l < layers + count; l++) {
        to_groups(q, q->x, xs, q->width, n, NULL, &l->n1);
        q->ostride = 3 * (size_t)q->width + PAD;
        ggemm(q, &l->qkv, n, q->h, q->ostride, G_STORE, G_LAYERS);
        if (q->turn) run(p, turn_chunk, ROW_CHUNKS(n), G_LAYERS);
        run(p, file_keys, q->heads, G_LAYERS);
        const int parts = n > 48 ? 4 : n > 12 ? 2 : 1;
        p->step = (n + parts * ROWS - 1) / (parts * ROWS) * ROWS;
        run(p, attend_window, q->heads * parts, G_LAYERS);
        to_groups(q, q->g, xs, q->width, n, NULL, NULL);
        ggemm(q, &l->out, n, q->x, xs, G_ADD, G_LAYERS);
        to_groups(q, q->x, xs, q->width, n, NULL, &l->n2);
        ggemm(q, &l->fc1, n, q->h, q->middle + PAD, G_GELU, G_LAYERS);
        to_groups(q, q->h, q->middle + PAD, q->middle, n, NULL, NULL);
        ggemm(q, &l->fc2, n, q->x, xs, G_ADD, G_LAYERS);
    }
}
static Encoder encoder_layer(void* engine, int i) {
    Groups* q = (Groups*)engine;
    Pool* p = &q->p;
    const int w = q->width, m = q->middle;
    return (Encoder){{layer_f32(p, 'A', i, "n1.w", w), layer_f32(p, 'A', i, "n1.b", w)}, {layer_f32(p, 'A', i, "n2.w", w), layer_f32(p, 'A', i, "n2.b", w)},
                     layer_glin(p, 'A', i, "qkv", 3 * w, w), layer_glin(p, 'A', i, "out", w, w), layer_glin(p, 'A', i, "fc1", m, w), layer_glin(p, 'A', i, "fc2", w, m)};
}
static void close_groups(Groups* q) {
    float* f[] = {q->x, q->h, q->g, q->gs, q->EK, q->EV, (float*)q->X};
    for (int i = 0; i < 7; i++) _aligned_free(f[i]);
    for (int i = 0; i < q->p.threads; i++) _aligned_free(q->p.S[i]), _aligned_free(q->best[i]);
}
