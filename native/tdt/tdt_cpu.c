/* Greedy TDT decoding for Parakeet's prediction net and joint on the CPU (tdt_cpu.dll / libtdt_cpu.so).

   One call decodes a whole clip: the walk over frames (NeMo's GreedyTDTInfer, as parakeet_numpy's
   greedy_tdt_walk), the two-layer LSTM for each emitted token, and the joint over a window of frames for
   each prediction. Weights are int8 with one fp32 scale per output row, as openvino_int8_weights makes
   them; each product's input is rounded to int8 with one scale per vector just before it, and the products
   run as int8 dot products: AVX-VNNI-INT8 where the CPU has it, then VNNI (AVX-VNNI on Intel since the 12th
   generation, AVX-512 VNNI on AMD since Zen 4), then AVX2, then SSE4.1, plain C as the last resort.

   Decoding reads the weights again for every token: 7 MB for the LSTM and 5.2 MB for each joint window,
   about 800 MB for 10 s of speech. One core can't pull that faster than about 16 GB/s, so the rows of each
   product are split among a few threads that spin between products and sleep between clips. Each thread
   keeps the same share every time, which stays in its core's cache; on a Core 5 320 two threads are
   fastest, as more land on the slower efficiency cores and hold the rest up. */

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(_MSC_VER)
#include <intrin.h>
#include <malloc.h>
#include <windows.h>
#pragma comment(lib, "Synchronization.lib")
#define EXPORT __declspec(dllexport)
#define TARGET_SSE41
#define TARGET_AVX2
#define TARGET_VNNI_INT8
#define TARGET_VNNI_VEX
#define TARGET_VNNI_EVEX
#else
#include <cpuid.h>
#include <linux/futex.h>
#include <pthread.h>
#include <sys/syscall.h>
#include <unistd.h>
#define EXPORT __attribute__((visibility("default")))
#define TARGET_SSE41 __attribute__((target("sse4.1")))
#define TARGET_AVX2 __attribute__((target("avx2")))
#define TARGET_VNNI_INT8 __attribute__((target("avx2,avxvnniint8")))
#define TARGET_VNNI_VEX __attribute__((target("avx2,avxvnni")))
#define TARGET_VNNI_EVEX __attribute__((target("avx2,avx512vl,avx512vnni")))
#endif
#include <immintrin.h>

/* The log-mel features in front of the encoder, as parakeet_numpy.log_mel_features makes them. */
#define N_FFT 512
#define HALF 256 /* the complex FFT's size: two real samples make one complex one */
#define HOP 160
#define BINS (N_FFT / 2 + 1)
#define MELS 128
#define LANES 8 /* frames transformed together, one in each AVX2 lane */
#define PREEMPHASIS 0.97f
#define LOG_GUARD 5.9604644775390625e-08f /* 2^-24 */

#define HIDDEN 640
#define GATES (4 * HIDDEN)
#define TOKENS 8193 /* the vocabulary and blank */
#define DURATIONS 5
#define OUTPUTS (TOKENS + DURATIONS)
#define BLANK 8192
#define MAX_SYMBOLS_PER_FRAME 10
#define WINDOW 16
#define FIRST_WINDOW 1
#define MAX_THREADS 16
/* A listed name is tried where its first token scores within NAME_START of the best one, and kept when everything the model
   would rather have written adds up to less than the name's limit: one for each of its letters, from NAME_LEAST to NAME_MOST,
   for a long name is hardly ever near by chance. Inside a name the model may wait, for NAME_WAIT_FRAMES at most, where it
   prefers waiting to spelling on by more than NAME_WAIT. */
#define NAME_START 5.f
#define NAME_LEAST 8.f
#define NAME_MOST 20.f
#define NAME_WAIT 2.5f
#define NAME_WAIT_FRAMES 10
#define MAX_NAME_TOKENS 64
/* About 50 us of spinning before a worker sleeps: products within a clip follow each other far sooner. */
#define SPINS 2000

enum { KERNEL_AUTO = 0, KERNEL_SCALAR = 1, KERNEL_SSE41 = 2, KERNEL_AVX2 = 3, KERNEL_VNNI = 4, KERNEL_VNNI_INT8 = 5 };
static const int kDurations[DURATIONS] = {0, 1, 2, 3, 4};

/* Eight rows' dot products at once: rows 0-3 against x, rows 4-7 against y (the same vector for a plain
   product). Eight accumulators stay in registers and are summed together at the end, instead of one call and
   one horizontal sum per row. n is a multiple of 32. */
typedef void (*Dot8)(const int8_t* const rows[8], const int8_t* x, const int8_t* y, int n, int32_t out[8]);

typedef struct {
    int rows, cols;
    int8_t* w; /* rows x cols, 32-byte aligned */
    float* scale;
    float* bias;
} Linear;

typedef struct Tdt Tdt;
typedef void (*Task)(const Tdt* m, int thread, int begin, int end);

/* A product's rows, split evenly among the threads. */
typedef struct {
    Task task;
    volatile long rows;
    volatile long running; /* workers still busy with this product */
    volatile long generation;
    volatile long stop;
} Pool;

typedef struct {
    float h[2][HIDDEN], c[2][HIDDEN];
} State;

/* The window and the mel filters (nonzero weights only), and the FFT's twiddles and bit reversal. */
typedef struct {
    float window[N_FFT];
    int lo[MELS], count[MELS], offset[MELS];
    float* weights;
    float tw_re[HALF / 2], tw_im[HALF / 2];  /* e^(-2 pi i m / 256) */
    float post_re[BINS], post_im[BINS];      /* e^(-2 pi i k / 512) */
    int reverse[HALF];
} Mel;

/* What the products read and write, set before each one starts. */
typedef struct {
    const Linear* layer;
    const int8_t *xq, *hq;
    const float* c;
    float *h_out, *c_out;
    float sx, sh;
    const int8_t* pq;
    float ps;
    float* pred;
    int frames;
    int8_t q[WINDOW][HIDDEN];
    float s[WINDOW];
    float best_token[MAX_THREADS][WINDOW], best_duration[MAX_THREADS][WINDOW];
    int token[MAX_THREADS][WINDOW], duration[MAX_THREADS][WINDOW];
    float top[WINDOW]; /* the best token's score per frame */
    const float* padded;
    float *log_mel, *features;
    int mel_frames;
} Work;

/* The names to listen for. A name can be cut into tokens in many ways, so each of its positions (letters, counted from its word
   mark) lists every token that spells on from there. One block: the arrays follow the struct. */
typedef struct {
    int count;
    int* first;          /* count + 1: each name's first position in *at* */
    int* at;             /* positions + 1: where a position's tokens start in *token* and *length* */
    int *token, *length; /* a token and how many letters it covers */
    uint8_t* likely;     /* count: scratch for best_name */
    uint8_t starts_word[TOKENS], goes_on[TOKENS]; /* a token that starts a word; one that would lengthen the word before it */
} Names;

struct Tdt {
    Dot8 dot8;
    int kernel, threads;
    float* embed; /* TOKENS x HIDDEN */
    Linear lstm[2], pred, out;
    Pool pool;
    Work* work;
    Mel* mel;
    Names* names;
    int heard; /* names the last clip got that the model alone would have written otherwise */
#if defined(_MSC_VER)
    HANDLE workers[MAX_THREADS];
#else
    pthread_t workers[MAX_THREADS];
#endif
};

/* ---- atomics, sleeping and threads ------------------------------------------------------------------- */

#if defined(_MSC_VER)
static long add(volatile long* p, long v) { return _InterlockedExchangeAdd(p, v) + v; }
static long load(volatile long* p) { return _InterlockedCompareExchange(p, 0, 0); }
static void sleep_while(volatile long* p, long seen) { WaitOnAddress((volatile void*)p, &seen, sizeof(long), INFINITE); }
static void wake_all(volatile long* p) { WakeByAddressAll((void*)p); }
#else
static long add(volatile long* p, long v) { return __atomic_add_fetch(p, v, __ATOMIC_SEQ_CST); }
static long load(volatile long* p) { return __atomic_load_n(p, __ATOMIC_SEQ_CST); }
static void sleep_while(volatile long* p, long seen) {
    syscall(SYS_futex, (void*)p, FUTEX_WAIT_PRIVATE, (int)seen, NULL, NULL, 0);
}
static void wake_all(volatile long* p) { syscall(SYS_futex, (void*)p, FUTEX_WAKE_PRIVATE, 0x7fffffff, NULL, NULL, 0); }
#endif

static void take_rows(const Tdt* m, Pool* pool, int thread, int rows) {
    const int begin = (int)((long long)rows * thread / m->threads);
    const int end = (int)((long long)rows * (thread + 1) / m->threads);
    if (begin < end) pool->task(m, thread, begin, end);
}

typedef struct {
    Tdt* m;
    int thread;
} WorkerStart;

#if defined(_MSC_VER)
static DWORD WINAPI worker(void* arg)
#else
static void* worker(void* arg)
#endif
{
    WorkerStart* start = (WorkerStart*)arg;
    Tdt* m = start->m;
    const int thread = start->thread;
    free(start);
    Pool* pool = &m->pool;
    /* Nothing runs before tdt_create returns, so the first product is generation 1, even when this thread
       only starts after it was handed out. */
    long seen = 0;
    for (;;) {
        long now;
        int spins = 0;
        while ((now = load(&pool->generation)) == seen) {
            if (++spins < SPINS) {
                _mm_pause();
            } else {
                sleep_while(&pool->generation, seen);
                spins = 0;
            }
        }
        seen = now;
        if (load(&pool->stop)) break;
        take_rows(m, pool, thread, (int)pool->rows);
        if (add(&pool->running, -1) == 0) wake_all(&pool->running);
    }
#if defined(_MSC_VER)
    return 0;
#else
    return NULL;
#endif
}

/* Run *task* over *rows* rows on every thread, the caller's included, and wait for all of them. */
static void run(Tdt* m, Task task, int rows) {
    Pool* pool = &m->pool;
    if (m->threads == 1) {
        task(m, 0, 0, rows);
        return;
    }
    pool->task = task;
    pool->rows = rows;
    pool->running = m->threads - 1;
    add(&pool->generation, 1);
    wake_all(&pool->generation);
    take_rows(m, pool, 0, rows);
    /* Asleep after a while: a worker still waiting for a processor may be waiting for this one. */
    long busy;
    int spins = 0;
    while ((busy = load(&pool->running)) != 0) {
        if (++spins < SPINS) _mm_pause();
        else sleep_while(&pool->running, busy);
    }
}

/* ---- dot products ---------------------------------------------------------------------------------- */

static void dot8_scalar(const int8_t* const r[8], const int8_t* x, const int8_t* y, int n, int32_t out[8]) {
    for (int k = 0; k < 8; k++) {
        const int8_t* v = k < 4 ? x : y;
        int32_t sum = 0;
        for (int i = 0; i < n; i++) sum += (int32_t)r[k][i] * (int32_t)v[i];
        out[k] = sum;
    }
}

/* PMADDUBSW takes one unsigned side: |x| times the row with x's signs moved onto it is the same product. Two of them, of
   127 times 127 at most, fit in 16 bits. */
#define ROW_SSE41(k, v, magnitude)                                                                                       \
    a##k = _mm_add_epi32(a##k, _mm_madd_epi16(_mm_maddubs_epi16(magnitude, _mm_sign_epi8(LOAD_16(r[k] + i), v)), ones))
#define LOAD_16(p) _mm_loadu_si128((const __m128i*)(p))
#define SUM4(a, b, c, d) _mm_hadd_epi32(_mm_hadd_epi32(a, b), _mm_hadd_epi32(c, d))

TARGET_SSE41 static void dot8_sse41(const int8_t* const r[8], const int8_t* x, const int8_t* y, int n, int32_t out[8]) {
    const __m128i ones = _mm_set1_epi16(1);
    __m128i a0 = _mm_setzero_si128(), a1 = a0, a2 = a0, a3 = a0, a4 = a0, a5 = a0, a6 = a0, a7 = a0;
    for (int i = 0; i < n; i += 16) {
        const __m128i vx = LOAD_16(x + i), vy = LOAD_16(y + i), mx = _mm_abs_epi8(vx), my = _mm_abs_epi8(vy);
        ROW_SSE41(0, vx, mx), ROW_SSE41(1, vx, mx), ROW_SSE41(2, vx, mx), ROW_SSE41(3, vx, mx);
        ROW_SSE41(4, vy, my), ROW_SSE41(5, vy, my), ROW_SSE41(6, vy, my), ROW_SSE41(7, vy, my);
    }
    _mm_storeu_si128((__m128i*)out, SUM4(a0, a1, a2, a3));
    _mm_storeu_si128((__m128i*)(out + 4), SUM4(a4, a5, a6, a7));
}

/* Eight accumulators' lanes summed into one vector of eight totals, in row order. */
TARGET_AVX2 static inline __m256i sum8(__m256i a0, __m256i a1, __m256i a2, __m256i a3, __m256i a4, __m256i a5,
                                       __m256i a6, __m256i a7) {
    const __m256i s0123 = _mm256_hadd_epi32(_mm256_hadd_epi32(a0, a1), _mm256_hadd_epi32(a2, a3));
    const __m256i s4567 = _mm256_hadd_epi32(_mm256_hadd_epi32(a4, a5), _mm256_hadd_epi32(a6, a7));
    return _mm256_add_epi32(_mm256_permute2x128_si256(s0123, s4567, 0x20), _mm256_permute2x128_si256(s0123, s4567, 0x31));
}

#define LOAD16(p) _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)(p)))
#define ROW_AVX2(k, v) a##k = _mm256_add_epi32(a##k, _mm256_madd_epi16(LOAD16(r[k] + i), v))

TARGET_AVX2 static void dot8_avx2(const int8_t* const r[8], const int8_t* x, const int8_t* y, int n, int32_t out[8]) {
    __m256i a0 = _mm256_setzero_si256(), a1 = a0, a2 = a0, a3 = a0, a4 = a0, a5 = a0, a6 = a0, a7 = a0;
    for (int i = 0; i < n; i += 16) {
        const __m256i vx = LOAD16(x + i), vy = LOAD16(y + i);
        ROW_AVX2(0, vx), ROW_AVX2(1, vx), ROW_AVX2(2, vx), ROW_AVX2(3, vx);
        ROW_AVX2(4, vy), ROW_AVX2(5, vy), ROW_AVX2(6, vy), ROW_AVX2(7, vy);
    }
    _mm256_storeu_si256((__m256i*)out, sum8(a0, a1, a2, a3, a4, a5, a6, a7));
}

#define LOAD32(p) _mm256_loadu_si256((const __m256i*)(p))
#define ROW_VNNI(k, v) a##k = _mm256_dpbssd_epi32(a##k, LOAD32(r[k] + i), v)

TARGET_VNNI_INT8 static void dot8_vnni_int8(const int8_t* const r[8], const int8_t* x, const int8_t* y, int n,
                                            int32_t out[8]) {
    __m256i a0 = _mm256_setzero_si256(), a1 = a0, a2 = a0, a3 = a0, a4 = a0, a5 = a0, a6 = a0, a7 = a0;
    for (int i = 0; i < n; i += 32) {
        const __m256i vx = LOAD32(x + i), vy = LOAD32(y + i);
        ROW_VNNI(0, vx), ROW_VNNI(1, vx), ROW_VNNI(2, vx), ROW_VNNI(3, vx);
        ROW_VNNI(4, vy), ROW_VNNI(5, vy), ROW_VNNI(6, vy), ROW_VNNI(7, vy);
    }
    _mm256_storeu_si256((__m256i*)out, sum8(a0, a1, a2, a3, a4, a5, a6, a7));
}

/* VPDPBUSD takes one unsigned side too. */
#define ROW_BUSD(DPBUSD, k, v, magnitude) a##k = DPBUSD(a##k, magnitude, _mm256_sign_epi8(LOAD32(r[k] + i), v))
#define DOT8_BUSD(NAME, TARGET, DPBUSD)                                                                                  \
    TARGET static void NAME(const int8_t* const r[8], const int8_t* x, const int8_t* y, int n, int32_t out[8]) {         \
        __m256i a0 = _mm256_setzero_si256(), a1 = a0, a2 = a0, a3 = a0, a4 = a0, a5 = a0, a6 = a0, a7 = a0;              \
        for (int i = 0; i < n; i += 32) {                                                                                \
            const __m256i vx = LOAD32(x + i), vy = LOAD32(y + i), mx = _mm256_abs_epi8(vx), my = _mm256_abs_epi8(vy);    \
            ROW_BUSD(DPBUSD, 0, vx, mx), ROW_BUSD(DPBUSD, 1, vx, mx), ROW_BUSD(DPBUSD, 2, vx, mx), ROW_BUSD(DPBUSD, 3, vx, mx); \
            ROW_BUSD(DPBUSD, 4, vy, my), ROW_BUSD(DPBUSD, 5, vy, my), ROW_BUSD(DPBUSD, 6, vy, my), ROW_BUSD(DPBUSD, 7, vy, my); \
        }                                                                                                                \
        _mm256_storeu_si256((__m256i*)out, sum8(a0, a1, a2, a3, a4, a5, a6, a7));                                        \
    }
DOT8_BUSD(dot8_vnni_vex, TARGET_VNNI_VEX, _mm256_dpbusd_avx_epi32)
DOT8_BUSD(dot8_vnni_evex, TARGET_VNNI_EVEX, _mm256_dpbusd_epi32)

static void cpuid(int leaf, int sub, int r[4]) {
#if defined(_MSC_VER)
    __cpuidex(r, leaf, sub);
#else
    unsigned a, b, c, d;
    __cpuid_count(leaf, sub, a, b, c, d);
    r[0] = (int)a, r[1] = (int)b, r[2] = (int)c, r[3] = (int)d;
#endif
}

/* Leaf 7, sub-leaf 1: zeros on a processor without it, where the answer isn't defined. */
static void cpuid_7_1(int r[4]) {
    cpuid(7, 0, r);
    if (r[0] < 1) memset(r, 0, 4 * sizeof *r);
    else cpuid(7, 1, r);
}

/* XCR0: the operating system must save the AVX registers (bits 1 and 2), and for AVX-512 its own (5 to 7). */
static unsigned saved_registers(void) {
    int r[4];
    cpuid(1, 0, r);
    if (!((r[2] >> 27) & 1)) return 0;
#if defined(_MSC_VER)
    return (unsigned)_xgetbv(0);
#else
    unsigned eax, edx;
    __asm__("xgetbv" : "=a"(eax), "=d"(edx) : "c"(0));
    return eax;
#endif
}

static int best_kernel(Dot8* dot8) {
    int r[4], more[4];
    const unsigned saved = saved_registers();
    *dot8 = dot8_scalar;
    cpuid(1, 0, r);
    if (!((r[2] >> 9) & 1) || !((r[2] >> 19) & 1)) return KERNEL_SCALAR; /* SSSE3, SSE4.1 */
    *dot8 = dot8_sse41;
    if (!((r[2] >> 12) & 1) || !((r[2] >> 29) & 1) || (saved & 6) != 6) return KERNEL_SSE41; /* FMA, F16C */
    cpuid(0, 0, r);
    if (r[0] < 7) return KERNEL_SSE41;
    cpuid(7, 0, r);
    if (!((r[1] >> 5) & 1)) return KERNEL_SSE41;
    cpuid_7_1(more);
    if ((more[3] >> 4) & 1) return *dot8 = dot8_vnni_int8, KERNEL_VNNI_INT8;
    if ((more[0] >> 4) & 1) return *dot8 = dot8_vnni_vex, KERNEL_VNNI;
    /* AVX512F and AVX512VL (EBX bits 16 and 31), AVX512_VNNI (ECX bit 11) */
    if ((saved & 0xe6) == 0xe6 && ((r[1] >> 16) & 1) && ((unsigned)r[1] >> 31) && ((r[2] >> 11) & 1))
        return *dot8 = dot8_vnni_evex, KERNEL_VNNI;
    return *dot8 = dot8_avx2, KERNEL_AVX2;
}

/* The build of native/cpu's engines this CPU can run: 0 "sse41", 1 "avx2", 2 "avxvnni", 3 "avx512". That one is compiled
   for AVX512F, DQ, BW and VL (EBX bits 16, 17, 30 and 31) and VNNI (ECX bit 11). VBMI (ECX bit 1) tells Ice Lake and
   Zen 4 from older chips, which slow down for it. A virtual machine can hide any of them. */
EXPORT int cpu_level(void) {
    const unsigned ebx = 1u << 16 | 1u << 17 | 1u << 30 | 1u << 31, ecx = 1u << 11 | 1u << 1;
    Dot8 unused;
    int r[4];
    if (best_kernel(&unused) < KERNEL_AVX2) return 0;
    cpuid(7, 0, r);
    if ((saved_registers() & 0xe6) == 0xe6 && ((unsigned)r[1] & ebx) == ebx && ((unsigned)r[2] & ecx) == ecx) return 3;
    cpuid_7_1(r);
    return (r[0] >> 4) & 1 ? 2 : 1;
}

/* ---- products ---------------------------------------------------------------------------------------- */

static void* aligned(size_t bytes) {
#if defined(_MSC_VER)
    return _aligned_malloc(bytes, 64);
#else
    void* p = NULL;
    return posix_memalign(&p, 64, bytes) == 0 ? p : NULL;
#endif
}

static void release(void* p) {
#if defined(_MSC_VER)
    _aligned_free(p);
#else
    free(p);
#endif
}

/* Rows are padded with zeros to a whole number of 8-row blocks. */
static int copy_linear(Linear* l, int rows, int cols, const int8_t* w, const float* scale, const float* bias) {
    const int padded = (rows + 7) / 8 * 8;
    l->rows = rows, l->cols = cols;
    l->w = (int8_t*)aligned((size_t)padded * cols);
    l->scale = (float*)aligned(sizeof(float) * padded);
    l->bias = (float*)aligned(sizeof(float) * padded);
    if (!l->w || !l->scale || !l->bias) return 0;
    memset(l->w, 0, (size_t)padded * cols);
    memset(l->scale, 0, sizeof(float) * padded);
    memset(l->bias, 0, sizeof(float) * padded);
    memcpy(l->w, w, (size_t)rows * cols);
    memcpy(l->scale, scale, sizeof(float) * rows);
    memcpy(l->bias, bias, sizeof(float) * rows);
    return 1;
}

static void free_linear(Linear* l) {
    release(l->w), release(l->scale), release(l->bias);
}

/* x as int8 with one scale: x ~ q * scale, rounding half to even. A zero vector has scale 0. */
static float quantize(const float* x, int n, int8_t* q) {
    float largest = 0.f;
    for (int i = 0; i < n; i++) largest = fmaxf(largest, fabsf(x[i]));
    if (largest == 0.f) {
        memset(q, 0, (size_t)n);
        return 0.f;
    }
    const float inverse = 127.f / largest;
    for (int i = 0; i < n; i++) q[i] = (int8_t)lrintf(x[i] * inverse);
    return largest / 127.f;
}

/* The same rounding, 16 values at a time; n is a multiple of 16. */
TARGET_SSE41 static float quantize_sse41(const float* x, int n, int8_t* q) {
    const __m128 sign = _mm_set1_ps(-0.f);
    __m128 most = _mm_setzero_ps();
    for (int i = 0; i < n; i += 4) most = _mm_max_ps(most, _mm_andnot_ps(sign, _mm_loadu_ps(x + i)));
    float lanes[4], largest = 0.f;
    _mm_storeu_ps(lanes, most);
    for (int k = 0; k < 4; k++) largest = lanes[k] > largest ? lanes[k] : largest;
    if (largest == 0.f) {
        memset(q, 0, (size_t)n);
        return 0.f;
    }
    const __m128 inverse = _mm_set1_ps(127.f / largest);
#define ROUNDED4(k) _mm_cvtps_epi32(_mm_mul_ps(_mm_loadu_ps(x + i + 4 * (k)), inverse))
    for (int i = 0; i < n; i += 16) {
        const __m128i lo = _mm_packs_epi32(ROUNDED4(0), ROUNDED4(1)), hi = _mm_packs_epi32(ROUNDED4(2), ROUNDED4(3));
        _mm_storeu_si128((__m128i*)(q + i), _mm_packs_epi16(lo, hi));
    }
    return largest / 127.f;
}

/* The same, 32 values at a time; n is a multiple of 32. */
TARGET_AVX2 static float quantize_avx2(const float* x, int n, int8_t* q) {
    const __m256 sign = _mm256_set1_ps(-0.f);
    __m256 most = _mm256_setzero_ps();
    for (int i = 0; i < n; i += 8) most = _mm256_max_ps(most, _mm256_andnot_ps(sign, _mm256_loadu_ps(x + i)));
    float lanes[8], largest = 0.f;
    _mm256_storeu_ps(lanes, most);
    for (int k = 0; k < 8; k++) largest = lanes[k] > largest ? lanes[k] : largest;
    if (largest == 0.f) {
        memset(q, 0, (size_t)n);
        return 0.f;
    }
    const __m256 inverse = _mm256_set1_ps(127.f / largest);
    const __m256i order = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
#define ROUNDED(k) _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x + i + 8 * (k)), inverse))
    for (int i = 0; i < n; i += 32) {
        const __m256i lo = _mm256_packs_epi32(ROUNDED(0), ROUNDED(1)), hi = _mm256_packs_epi32(ROUNDED(2), ROUNDED(3));
        _mm256_storeu_si256((__m256i*)(q + i), _mm256_permutevar8x32_epi32(_mm256_packs_epi16(lo, hi), order));
    }
    return largest / 127.f;
}

/* e^x, sigmoid and tanh to about one part in 10^7 (Cephes' polynomial), for one value and for eight. Both take the same
   steps in the same order, and so does the tests' NumPy: the libraries' own differ in the last bit between compilers and
   processors, which decides a tie between two words. */
static const float kExp[] = {1.3981999507e-3f, 8.3334519073e-3f, 4.1665795894e-2f, 1.6666665459e-1f, 5.0000001201e-1f};
static float exp1(float x) {
    x = x > -87.f ? x : -87.f, x = x < 87.f ? x : 87.f;
    const float n = nearbyintf(x * 1.44269504f);
    x = x - n * 0.693359375f;
    x = x + n * 2.12194440e-4f;
    float y = 1.9875691500e-4f;
    for (int k = 0; k < 5; k++) y = y * x + kExp[k];
    y = y * x * x + x + 1.f;
    int32_t bits;
    memcpy(&bits, &y, 4), bits += (int32_t)n * (1 << 23), memcpy(&y, &bits, 4);
    return y;
}
static float sigmoid1(float x) { return 1.f / (1.f + exp1(-x)); }
static float tanh1(float x) { return 1.f - 2.f / (1.f + exp1(x + x)); }
TARGET_AVX2 static inline __m256 exp8(__m256 x) {
    x = _mm256_min_ps(_mm256_max_ps(x, _mm256_set1_ps(-87.f)), _mm256_set1_ps(87.f));
    const __m256 n = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(1.44269504f)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    x = _mm256_sub_ps(x, _mm256_mul_ps(n, _mm256_set1_ps(0.693359375f)));
    x = _mm256_add_ps(x, _mm256_mul_ps(n, _mm256_set1_ps(2.12194440e-4f)));
    __m256 y = _mm256_set1_ps(1.9875691500e-4f);
    for (int k = 0; k < 5; k++) y = _mm256_add_ps(_mm256_mul_ps(y, x), _mm256_set1_ps(kExp[k]));
    y = _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(_mm256_mul_ps(y, x), x), x), _mm256_set1_ps(1.f));
    return _mm256_castsi256_ps(_mm256_add_epi32(_mm256_castps_si256(y), _mm256_slli_epi32(_mm256_cvtps_epi32(n), 23)));
}
TARGET_AVX2 static inline __m256 sigmoid8(__m256 x) {
    const __m256 one = _mm256_set1_ps(1.f);
    return _mm256_div_ps(one, _mm256_add_ps(one, exp8(_mm256_sub_ps(_mm256_setzero_ps(), x))));
}
TARGET_AVX2 static inline __m256 tanh8(__m256 x) {
    const __m256 one = _mm256_set1_ps(1.f);
    return _mm256_sub_ps(one, _mm256_div_ps(_mm256_set1_ps(2.f), _mm256_add_ps(one, exp8(_mm256_add_ps(x, x)))));
}

/* Hidden units of one LSTM layer: each unit's four gates (PyTorch's input, forget, cell, output) from [x; h],
   one weight row covering both halves and each half its own input scale; then the unit's cell and output, so
   the nonlinearity is split among the threads along with the products. */
static void lstm_units(const Tdt* m, int thread, int begin, int end) {
    const Work* w = m->work;
    const Linear* l = w->layer;
    (void)thread;
    for (int i = begin; i < end; i++) {
        const int8_t* rows[8];
        int32_t acc[8];
        float gates[4];
        for (int g = 0; g < 4; g++) {
            rows[g] = l->w + (size_t)(g * HIDDEN + i) * l->cols;
            rows[4 + g] = rows[g] + HIDDEN;
        }
        m->dot8(rows, w->xq, w->hq, HIDDEN, acc);
        for (int g = 0; g < 4; g++) {
            const int r = g * HIDDEN + i;
            gates[g] = (float)acc[g] * (w->sx * l->scale[r]) + (float)acc[4 + g] * (w->sh * l->scale[r]) + l->bias[r];
        }
        const float in = sigmoid1(gates[0]), forget = sigmoid1(gates[1]), cell = tanh1(gates[2]), out = sigmoid1(gates[3]);
        w->c_out[i] = forget * w->c[i] + in * cell;
        w->h_out[i] = out * tanh1(w->c_out[i]);
    }
}

/* The same for whole eights of units, the nonlinearities in AVX2 lanes: they and the rounding took most of a token's time. */
TARGET_AVX2 static void lstm_eights(const Tdt* m, int thread, int begin, int end) {
    const Work* w = m->work;
    const Linear* l = w->layer;
    (void)thread;
    for (int i = 8 * begin; i < 8 * end; i += 8) {
        __m256 gates[4];
        for (int g = 0; g < 4; g++) {
            const int r = g * HIDDEN + i;
            const int8_t* rows[8];
            int32_t from_x[8], from_h[8];
            for (int k = 0; k < 8; k++) rows[k] = l->w + (size_t)(r + k) * l->cols;
            m->dot8(rows, w->xq, w->xq, HIDDEN, from_x);
            for (int k = 0; k < 8; k++) rows[k] += HIDDEN;
            m->dot8(rows, w->hq, w->hq, HIDDEN, from_h);
            const __m256 scale = _mm256_loadu_ps(l->scale + r);
            const __m256 x = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_loadu_si256((const __m256i*)from_x)), _mm256_mul_ps(_mm256_set1_ps(w->sx), scale));
            const __m256 h = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_loadu_si256((const __m256i*)from_h)), _mm256_mul_ps(_mm256_set1_ps(w->sh), scale));
            gates[g] = _mm256_add_ps(_mm256_add_ps(x, h), _mm256_loadu_ps(l->bias + r));
        }
        const __m256 c = _mm256_add_ps(_mm256_mul_ps(sigmoid8(gates[1]), _mm256_loadu_ps(w->c + i)), _mm256_mul_ps(sigmoid8(gates[0]), tanh8(gates[2])));
        _mm256_storeu_ps(w->c_out + i, c);
        _mm256_storeu_ps(w->h_out + i, _mm256_mul_ps(sigmoid8(gates[3]), tanh8(c)));
    }
}

static float round_to_int8(const Tdt* m, const float* x, int n, int8_t* q) {
    return m->kernel >= KERNEL_AVX2 ? quantize_avx2(x, n, q) : m->kernel == KERNEL_SSE41 ? quantize_sse41(x, n, q) : quantize(x, n, q);
}

static void lstm_layer(Tdt* m, const Linear* l, const float* x, const float* h, const float* c,
                       float* h_out, float* c_out) {
    int8_t xq[HIDDEN], hq[HIDDEN];
    Work* w = m->work;
    w->layer = l, w->xq = xq, w->hq = hq, w->c = c, w->h_out = h_out, w->c_out = c_out;
    w->sx = round_to_int8(m, x, HIDDEN, xq), w->sh = round_to_int8(m, h, HIDDEN, hq);
    if (m->kernel >= KERNEL_AVX2) run(m, lstm_eights, HIDDEN / 8);
    else run(m, lstm_units, HIDDEN);
}

static void prediction_blocks(const Tdt* m, int thread, int begin, int end) {
    const Work* w = m->work;
    (void)thread;
    for (int b = begin; b < end; b++) {
        const int8_t* rows[8];
        int32_t acc[8];
        for (int k = 0; k < 8; k++) rows[k] = m->pred.w + (size_t)(8 * b + k) * HIDDEN;
        m->dot8(rows, w->pq, w->pq, HIDDEN, acc);
        for (int k = 0; k < 8; k++) {
            const int r = 8 * b + k;
            w->pred[r] = (float)acc[k] * (w->ps * m->pred.scale[r]) + m->pred.bias[r];
        }
    }
}

/* The prediction for *label* and the state it leads to. */
static void step(Tdt* m, int label, const State* from, float* pred, State* to) {
    const float* x = m->embed + (size_t)label * HIDDEN;
    lstm_layer(m, &m->lstm[0], x, from->h[0], from->c[0], to->h[0], to->c[0]);
    lstm_layer(m, &m->lstm[1], to->h[0], from->h[1], from->c[1], to->h[1], to->c[1]);
    int8_t hq[HIDDEN];
    Work* w = m->work;
    w->pq = hq, w->pred = pred;
    w->ps = round_to_int8(m, to->h[1], HIDDEN, hq);
    run(m, prediction_blocks, HIDDEN / 8);
}

/* A thread's best token and duration per frame over the 8-row joint blocks it takes; each block stays in the
   core's first-level cache across the frames. A tie keeps the lower row. */
static void joint_blocks(const Tdt* m, int thread, int begin, int end) {
    Work* w = m->work;
    const Linear* l = &m->out;
    float* best_token = w->best_token[thread];
    float* best_duration = w->best_duration[thread];
    int* token = w->token[thread];
    int* duration = w->duration[thread];
    for (int b = begin; b < end; b++) {
        const int8_t* rows[8];
        for (int k = 0; k < 8; k++) rows[k] = l->w + (size_t)(8 * b + k) * HIDDEN;
        for (int f = 0; f < w->frames; f++) {
            int32_t acc[8];
            m->dot8(rows, w->q[f], w->q[f], HIDDEN, acc);
            for (int k = 0; k < 8 && 8 * b + k < OUTPUTS; k++) {
                const int r = 8 * b + k;
                const float logit = (float)acc[k] * (w->s[f] * l->scale[r]) + l->bias[r];
                if (r < TOKENS) {
                    if (logit > best_token[f] || (logit == best_token[f] && r < token[f])) best_token[f] = logit, token[f] = r;
                } else if (logit > best_duration[f] || (logit == best_duration[f] && r - TOKENS < duration[f])) {
                    best_duration[f] = logit, duration[f] = r - TOKENS;
                }
            }
        }
    }
}

/* The same, looking at a block's rows one by one only when one of them beats the best so far. */
TARGET_AVX2 static void joint_blocks_avx2(const Tdt* m, int thread, int begin, int end) {
    Work* w = m->work;
    const Linear* l = &m->out;
    const int whole = TOKENS / 8 < end ? TOKENS / 8 : end; /* the last blocks hold durations too */
    for (int b = begin; b < whole; b++) {
        const int8_t* rows[8];
        for (int k = 0; k < 8; k++) rows[k] = l->w + (size_t)(8 * b + k) * HIDDEN;
        const __m256 scale = _mm256_loadu_ps(l->scale + 8 * b), bias = _mm256_loadu_ps(l->bias + 8 * b);
        for (int f = 0; f < w->frames; f++) {
            int32_t acc[8];
            m->dot8(rows, w->q[f], w->q[f], HIDDEN, acc);
            const __m256 products = _mm256_cvtepi32_ps(_mm256_loadu_si256((const __m256i*)acc));
            const __m256 logits = _mm256_add_ps(_mm256_mul_ps(products, _mm256_mul_ps(_mm256_set1_ps(w->s[f]), scale)), bias);
            float* best = &w->best_token[thread][f];
            if (!_mm256_movemask_ps(_mm256_cmp_ps(logits, _mm256_set1_ps(*best), _CMP_GT_OQ))) continue;
            float each[8];
            _mm256_storeu_ps(each, logits);
            for (int k = 0; k < 8; k++)
                if (each[k] > *best) *best = each[k], w->token[thread][f] = 8 * b + k;
        }
    }
    if (whole < end) joint_blocks(m, thread, whole > begin ? whole : begin, end);
}

/* The joint for *n* frames of *enc* against *pred*: the best token and duration index per frame, ties keeping
   the first index, as NumPy's argmax does. Each weight row is read once for all the frames. */
static void score(Tdt* m, const float* enc, int n, const float* pred, int* token, int* duration) {
    Work* w = m->work;
    w->frames = n;
    for (int f = 0; f < n; f++) {
        float joined[HIDDEN];
        for (int i = 0; i < HIDDEN; i++) {
            const float v = enc[(size_t)f * HIDDEN + i] + pred[i];
            joined[i] = v > 0.f ? v : 0.f;
        }
        w->s[f] = round_to_int8(m, joined, HIDDEN, w->q[f]);
    }
    for (int t = 0; t < m->threads; t++)
        for (int f = 0; f < n; f++) {
            w->best_token[t][f] = w->best_duration[t][f] = -INFINITY;
            w->token[t][f] = TOKENS, w->duration[t][f] = DURATIONS;
        }
    run(m, m->kernel >= KERNEL_AVX2 ? joint_blocks_avx2 : joint_blocks, (OUTPUTS + 7) / 8);
    for (int f = 0; f < n; f++) {
        int bt = 0, bd = 0;
        for (int t = 1; t < m->threads; t++) {
            const float vt = w->best_token[t][f], vd = w->best_duration[t][f];
            if (vt > w->best_token[bt][f] || (vt == w->best_token[bt][f] && w->token[t][f] < w->token[bt][f])) bt = t;
            if (vd > w->best_duration[bd][f] ||
                (vd == w->best_duration[bd][f] && w->duration[t][f] < w->duration[bd][f]))
                bd = t;
        }
        token[f] = w->token[bt][f], duration[f] = w->duration[bd][f], w->top[f] = w->best_token[bt][f];
    }
}

/* ---- names ------------------------------------------------------------------------------------------- */

typedef struct {
    float cost, pred[HIDDEN];
    State state;
    int t, count, tokens[MAX_NAME_TOKENS];
} Spelled;

/* Where in *ids* (*n* tokens) the best one for frame *f* of the last scored window is, and its score; -1 for none. */
static int best_of(const Tdt* m, int f, const int* ids, int n, float* logit) {
    const Work* w = m->work;
    int best = -1;
    *logit = -INFINITY;
    for (int i = 0; i < n; i += 8) {
        const int8_t* rows[8];
        int32_t acc[8];
        for (int k = 0; k < 8; k++) rows[k] = m->out.w + (size_t)ids[i + k < n ? i + k : i] * HIDDEN;
        m->dot8(rows, w->q[f], w->q[f], HIDDEN, acc);
        for (int k = 0; k < 8 && i + k < n; k++) {
            const int r = ids[i + k];
            const float v = (float)acc[k] * (w->s[f] * m->out.scale[r]) + m->out.bias[r];
            if (v > *logit) *logit = v, best = i + k;
        }
    }
    return best;
}

/* Spells name *n* from frame *from* on. The letters are given; how they are cut into tokens and when they come is the model's
   choice. 0 when what the model would rather have written adds up to *limit*, or when it wants to lengthen the name's last word. */
static int spell(Tdt* m, const float* enc, int frames, int n, int from, const float* pred, const State* state, float limit, Spelled* out) {
    const Names* names = m->names;
    const int* at = names->at + names->first[n];
    const int letters = names->first[n + 1] - names->first[n];
    int t = from, done = 0, waited = 0, symbols = 0, scored_from = 0, scored = 0, token[WINDOW], duration[WINDOW];
    memcpy(out->pred, pred, sizeof(out->pred));
    out->state = *state, out->cost = 0.f, out->count = 0;
    for (;;) {
        if (t < frames && (!scored || t >= scored_from + scored)) {
            scored_from = t, scored = frames - t < 2 ? frames - t : 2;
            score(m, enc + (size_t)t * HIDDEN, scored, out->pred, token, duration);
        }
        const int f = t - scored_from;
        if (done == letters) {
            out->t = t;
            return t >= frames || !names->goes_on[token[f]];
        }
        if (t >= frames) return 0;
        const int skip = kDurations[duration[f]], o = at[done];
        float logit;
        const int pick = best_of(m, f, names->token + o, at[done + 1] - o, &logit);
        const float loss = m->work->top[f] - logit;
        if (token[f] == BLANK && loss > NAME_WAIT) {
            const int wait = skip ? skip : 1;
            t += wait, waited += wait, symbols = 0;
            if (waited > NAME_WAIT_FRAMES) return 0;
            continue;
        }
        out->cost += loss;
        if (!(out->cost < limit) || out->count == MAX_NAME_TOKENS) return 0;
        const State before = out->state;
        out->tokens[out->count++] = names->token[o + pick];
        done += names->length[o + pick];
        step(m, names->token[o + pick], &before, out->pred, &out->state);
        scored = 0, waited = 0, symbols++;
        if (skip) t += skip, symbols = 0;
        else if (symbols >= MAX_SYMBOLS_PER_FRAME) t++, symbols = 0;
    }
}

/* The listed name the model objects to least at frame *t*, frame *f* of the last scored window, if it accepts any: in tried[0].
   A name it is about to write by itself costs nothing and is left to it. */
static int best_name(Tdt* m, const float* enc, int frames, int t, int f, const float* pred, const State* state, Spelled* tried) {
    Names* names = m->names;
    float logit, cheapest = INFINITY;
    for (int n = 0; n < names->count; n++) {
        const int o = names->at[names->first[n]];
        names->likely[n] = best_of(m, f, names->token + o, names->at[names->first[n] + 1] - o, &logit) >= 0 && logit >= m->work->top[f] - NAME_START;
    }
    for (int n = 0; n < names->count; n++) {
        const float letters = (float)(names->first[n + 1] - names->first[n]);
        const float limit = fminf(cheapest, fminf(NAME_MOST, fmaxf(NAME_LEAST, letters)));
        if (names->likely[n] && spell(m, enc, frames, n, t, pred, state, limit, tried + 1)) tried[0] = tried[1], cheapest = tried[1].cost;
    }
    return cheapest > 0.f && cheapest < INFINITY;
}


/* ---- log-mel features -------------------------------------------------------------------------------- */

/* One 256-point complex FFT (radix 2, decimation in time) on input already in bit-reversed order. */
static void fft_scalar(const Mel* mel, float* re, float* im) {
    for (int len = 2; len <= HALF; len <<= 1) {
        const int half = len >> 1, stride = HALF / len;
        for (int i = 0; i < HALF; i += len)
            for (int j = 0; j < half; j++) {
                const float wr = mel->tw_re[j * stride], wi = mel->tw_im[j * stride];
                const float br = re[i + j + half], bi = im[i + j + half];
                const float vr = br * wr - bi * wi, vi = br * wi + bi * wr;
                const float ur = re[i + j], ui = im[i + j];
                re[i + j] = ur + vr, im[i + j] = ui + vi;
                re[i + j + half] = ur - vr, im[i + j + half] = ui - vi;
            }
    }
}

/* The same FFT on eight frames at once, one per lane: the very operations, so the same rounding. */
TARGET_AVX2 static void fft_avx2(const Mel* mel, __m256* re, __m256* im) {
    for (int len = 2; len <= HALF; len <<= 1) {
        const int half = len >> 1, stride = HALF / len;
        for (int i = 0; i < HALF; i += len)
            for (int j = 0; j < half; j++) {
                const __m256 wr = _mm256_set1_ps(mel->tw_re[j * stride]), wi = _mm256_set1_ps(mel->tw_im[j * stride]);
                const __m256 br = re[i + j + half], bi = im[i + j + half];
                const __m256 vr = _mm256_sub_ps(_mm256_mul_ps(br, wr), _mm256_mul_ps(bi, wi));
                const __m256 vi = _mm256_add_ps(_mm256_mul_ps(br, wi), _mm256_mul_ps(bi, wr));
                const __m256 ur = re[i + j], ui = im[i + j];
                re[i + j] = _mm256_add_ps(ur, vr), im[i + j] = _mm256_add_ps(ui, vi);
                re[i + j + half] = _mm256_sub_ps(ur, vr), im[i + j + half] = _mm256_sub_ps(ui, vi);
            }
    }
}

/* A frame's 257 power bins from its half-size transform Z: X[k] = E[k] + e^(-2 pi i k/512) O[k], where E and
   O are the even and odd samples' transforms, (Z[k] + conj Z[256-k]) / 2 and (Z[k] - conj Z[256-k]) / 2i. */
static void power_scalar(const Mel* mel, const float* zr, const float* zi, float* power) {
    for (int k = 0; k < BINS; k++) {
        const int a = k & (HALF - 1), b = (HALF - k) & (HALF - 1);
        const float er = 0.5f * (zr[a] + zr[b]), ei = 0.5f * (zi[a] - zi[b]);
        const float odd_r = 0.5f * (zi[a] + zi[b]), odd_i = -0.5f * (zr[a] - zr[b]);
        const float xr = er + (odd_r * mel->post_re[k] - odd_i * mel->post_im[k]);
        const float xi = ei + (odd_r * mel->post_im[k] + odd_i * mel->post_re[k]);
        power[k] = xr * xr + xi * xi;
    }
}

TARGET_AVX2 static void power_avx2(const Mel* mel, const __m256* zr, const __m256* zi, __m256* power) {
    const __m256 half = _mm256_set1_ps(0.5f), minus_half = _mm256_set1_ps(-0.5f);
    for (int k = 0; k < BINS; k++) {
        const int a = k & (HALF - 1), b = (HALF - k) & (HALF - 1);
        const __m256 wr = _mm256_set1_ps(mel->post_re[k]), wi = _mm256_set1_ps(mel->post_im[k]);
        const __m256 er = _mm256_mul_ps(half, _mm256_add_ps(zr[a], zr[b]));
        const __m256 ei = _mm256_mul_ps(half, _mm256_sub_ps(zi[a], zi[b]));
        const __m256 odd_r = _mm256_mul_ps(half, _mm256_add_ps(zi[a], zi[b]));
        const __m256 odd_i = _mm256_mul_ps(minus_half, _mm256_sub_ps(zr[a], zr[b]));
        const __m256 xr = _mm256_add_ps(er, _mm256_sub_ps(_mm256_mul_ps(odd_r, wr), _mm256_mul_ps(odd_i, wi)));
        const __m256 xi = _mm256_add_ps(ei, _mm256_add_ps(_mm256_mul_ps(odd_r, wi), _mm256_mul_ps(odd_i, wr)));
        power[k] = _mm256_add_ps(_mm256_mul_ps(xr, xr), _mm256_mul_ps(xi, xi));
    }
}

static float log_mel_band(const Mel* mel, const float* power, int band) {
    float sum = 0.f;
    for (int t = 0; t < mel->count[band]; t++) sum += power[mel->lo[band] + t] * mel->weights[mel->offset[band] + t];
    return logf(sum + LOG_GUARD);
}

static void mel_frame_scalar(const Tdt* m, int f) {
    const Mel* mel = m->mel;
    const Work* w = m->work;
    const float* base = w->padded + (size_t)f * HOP;
    float zr[HALF], zi[HALF], power[BINS];
    for (int n = 0; n < HALF; n++) {
        zr[mel->reverse[n]] = base[2 * n] * mel->window[2 * n];
        zi[mel->reverse[n]] = base[2 * n + 1] * mel->window[2 * n + 1];
    }
    fft_scalar(mel, zr, zi);
    power_scalar(mel, zr, zi, power);
    for (int b = 0; b < MELS; b++) w->log_mel[(size_t)f * MELS + b] = log_mel_band(mel, power, b);
}

TARGET_AVX2 static void mel_group_avx2(const Tdt* m, int group) {
    const Mel* mel = m->mel;
    const Work* w = m->work;
    __m256 zr[HALF], zi[HALF], power[BINS];
    float* lanes_r = (float*)zr;
    float* lanes_i = (float*)zi;
    for (int lane = 0; lane < LANES; lane++) {
        const int f = group * LANES + lane;
        const float* base = w->padded + (size_t)f * HOP;
        for (int n = 0; n < HALF; n++) {
            const int at = mel->reverse[n] * LANES + lane;
            lanes_r[at] = f < w->mel_frames ? base[2 * n] * mel->window[2 * n] : 0.f;
            lanes_i[at] = f < w->mel_frames ? base[2 * n + 1] * mel->window[2 * n + 1] : 0.f;
        }
    }
    fft_avx2(mel, zr, zi);
    power_avx2(mel, zr, zi, power);
    for (int lane = 0; lane < LANES; lane++) {
        const int f = group * LANES + lane;
        if (f >= w->mel_frames) break;
        float bins[BINS];
        for (int k = 0; k < BINS; k++) bins[k] = ((const float*)&power[k])[lane];
        for (int b = 0; b < MELS; b++) w->log_mel[(size_t)f * MELS + b] = log_mel_band(mel, bins, b);
    }
}

static void mel_groups(const Tdt* m, int thread, int begin, int end) {
    (void)thread;
    for (int g = begin; g < end; g++) {
        if (m->kernel >= KERNEL_AVX2) {
            mel_group_avx2(m, g);
            continue;
        }
        for (int f = g * LANES; f < (g + 1) * LANES && f < m->work->mel_frames; f++) mel_frame_scalar(m, f);
    }
}

/* Each band normalised over the frames: (x - mean) / (std + 1e-5), std with frames - 1, as NeMo does. */
static void mel_bands(const Tdt* m, int thread, int begin, int end) {
    const Work* w = m->work;
    const int frames = w->mel_frames;
    (void)thread;
    for (int b = begin; b < end; b++) {
        double sum = 0;
        for (int f = 0; f < frames; f++) sum += w->log_mel[(size_t)f * MELS + b];
        const float mean = (float)(sum / frames);
        double squares = 0;
        for (int f = 0; f < frames; f++) {
            const float d = w->log_mel[(size_t)f * MELS + b] - mean;
            squares += (double)d * d;
        }
        const float spread = (float)sqrt(squares / (frames - 1)) + 1e-5f;
        for (int f = 0; f < frames; f++) w->features[(size_t)b * frames + f] = (w->log_mel[(size_t)f * MELS + b] - mean) / spread;
    }
}

/* ---- the API --------------------------------------------------------------------------------------------- */

static void stop_workers(Tdt* m) {
    if (m->threads <= 1) return;
    add(&m->pool.stop, 1);
    add(&m->pool.generation, 1);
    wake_all(&m->pool.generation);
    for (int t = 1; t < m->threads; t++) {
        if (!m->workers[t]) continue;
#if defined(_MSC_VER)
        WaitForSingleObject(m->workers[t], INFINITE);
        CloseHandle(m->workers[t]);
#else
        pthread_join(m->workers[t], NULL);
#endif
    }
}

static int start_workers(Tdt* m) {
    for (int t = 1; t < m->threads; t++) {
        WorkerStart* start = (WorkerStart*)malloc(sizeof(WorkerStart));
        if (!start) return 0;
        start->m = m, start->thread = t;
#if defined(_MSC_VER)
        m->workers[t] = CreateThread(NULL, 0, worker, start, 0, NULL);
        if (!m->workers[t]) return free(start), 0;
#else
        if (pthread_create(&m->workers[t], NULL, worker, start) != 0) return free(start), 0;
#endif
    }
    return 1;
}

EXPORT void tdt_destroy(void* handle) {
    Tdt* m = (Tdt*)handle;
    if (!m) return;
    stop_workers(m);
    release(m->embed);
    free_linear(&m->lstm[0]), free_linear(&m->lstm[1]), free_linear(&m->pred), free_linear(&m->out);
    release(m->work);
    if (m->mel) free(m->mel->weights);
    free(m->mel);
    free(m->names);
    free(m);
}

/* The decoder, or NULL when *kernel* asks for instructions this CPU lacks, or memory runs out. *threads* share
   each product (1 to 16). LSTM rows are [weight_ih | weight_hh] (GATES x 2*HIDDEN), gates in PyTorch's order
   (input, forget, cell, output). */
EXPORT void* tdt_create(int kernel, int threads, const float* embed,
                        const int8_t* lstm0_w, const float* lstm0_scale, const float* lstm0_bias,
                        const int8_t* lstm1_w, const float* lstm1_scale, const float* lstm1_bias,
                        const int8_t* pred_w, const float* pred_scale, const float* pred_bias,
                        const int8_t* out_w, const float* out_scale, const float* out_bias) {
    Dot8 fastest;
    const int best = best_kernel(&fastest);
    if (kernel == KERNEL_AUTO) kernel = best;
    if (kernel > best || (kernel == KERNEL_VNNI && best != kernel) || kernel < KERNEL_SCALAR || threads < 1 || threads > MAX_THREADS) return NULL;
    Tdt* m = (Tdt*)calloc(1, sizeof(Tdt));
    if (!m) return NULL;
    m->kernel = kernel, m->threads = threads;
    m->dot8 = kernel == best ? fastest : kernel == KERNEL_AVX2 ? dot8_avx2 : kernel == KERNEL_SSE41 ? dot8_sse41 : dot8_scalar;
    m->embed = (float*)aligned(sizeof(float) * TOKENS * HIDDEN);
    m->work = (Work*)aligned(sizeof(Work));
    int ok = m->embed != NULL && m->work != NULL;
    if (ok) memcpy(m->embed, embed, sizeof(float) * TOKENS * HIDDEN);
    ok = ok && copy_linear(&m->lstm[0], GATES, 2 * HIDDEN, lstm0_w, lstm0_scale, lstm0_bias);
    ok = ok && copy_linear(&m->lstm[1], GATES, 2 * HIDDEN, lstm1_w, lstm1_scale, lstm1_bias);
    ok = ok && copy_linear(&m->pred, HIDDEN, HIDDEN, pred_w, pred_scale, pred_bias);
    ok = ok && copy_linear(&m->out, OUTPUTS, HIDDEN, out_w, out_scale, out_bias);
    ok = ok && start_workers(m);
    if (ok) return m;
    tdt_destroy(m);
    return NULL;
}

EXPORT int tdt_kernel(const void* handle) { return ((const Tdt*)handle)->kernel; }

/* The window (N_FFT) and mel filters (MELS x BINS) for tdt_log_mel; 0 when memory runs out. */
EXPORT int tdt_set_mel(void* handle, const float* window, const float* filterbank) {
    Tdt* m = (Tdt*)handle;
    Mel* mel = (Mel*)calloc(1, sizeof(Mel));
    if (!mel) return 0;
    memcpy(mel->window, window, sizeof(mel->window));
    int total = 0;
    for (int b = 0; b < MELS; b++) {
        int lo = BINS, hi = -1;
        for (int k = 0; k < BINS; k++)
            if (filterbank[b * BINS + k] != 0.f) lo = k < lo ? k : lo, hi = k;
        mel->lo[b] = hi < 0 ? 0 : lo, mel->count[b] = hi < 0 ? 0 : hi - lo + 1, mel->offset[b] = total;
        total += mel->count[b];
    }
    mel->weights = (float*)malloc(sizeof(float) * (total ? total : 1));
    if (!mel->weights) return free(mel), 0;
    for (int b = 0; b < MELS; b++)
        memcpy(mel->weights + mel->offset[b], filterbank + b * BINS + mel->lo[b], sizeof(float) * mel->count[b]);
    const double pi = 3.14159265358979323846;
    for (int i = 0; i < HALF / 2; i++) mel->tw_re[i] = (float)cos(2 * pi * i / HALF), mel->tw_im[i] = (float)-sin(2 * pi * i / HALF);
    for (int k = 0; k < BINS; k++) mel->post_re[k] = (float)cos(2 * pi * k / N_FFT), mel->post_im[k] = (float)-sin(2 * pi * k / N_FFT);
    for (int n = 0; n < HALF; n++) {
        int r = 0;
        for (int bit = 0; bit < 8; bit++) r |= ((n >> bit) & 1) << (7 - bit);
        mel->reverse[n] = r;
    }
    if (m->mel) free(m->mel->weights);
    free(m->mel);
    m->mel = mel;
    return 1;
}

/* The normalised log-mel features of *n* 16 kHz samples into *features* (MELS x frames, frames = 1 + n / HOP);
   the frame count, or -1 without tdt_set_mel, for fewer than N_FFT / 2 + 1 samples, or out of memory. */
EXPORT int tdt_log_mel(void* handle, const float* samples, int n, float* features) {
    Tdt* m = (Tdt*)handle;
    if (!m->mel || n <= N_FFT / 2) return -1;
    const int frames = 1 + n / HOP, pad = N_FFT / 2;
    float* padded = (float*)malloc(sizeof(float) * ((size_t)n + 2 * pad));
    float* log_mel = (float*)malloc(sizeof(float) * (size_t)frames * MELS);
    if (!padded || !log_mel) return free(padded), free(log_mel), -1;
    float* emphasised = padded + pad;
    emphasised[0] = samples[0];
    for (int i = 1; i < n; i++) emphasised[i] = samples[i] - PREEMPHASIS * samples[i - 1];
    for (int k = 1; k <= pad; k++) emphasised[-k] = emphasised[k], emphasised[n - 1 + k] = emphasised[n - 1 - k];
    Work* w = m->work;
    w->padded = padded, w->log_mel = log_mel, w->features = features, w->mel_frames = frames;
    run(m, mel_groups, (frames + LANES - 1) / LANES);
    run(m, mel_bands, MELS);
    free(padded), free(log_mel);
    return frames;
}


/* The names the next clips may hold, replacing the last ones (*count* 0 for none), laid out as Names says; 0 when memory runs out. */
EXPORT int tdt_set_names(void* handle, int count, const int* first, const int* at, const int* token, const int* length,
                         const uint8_t* starts_word, const uint8_t* goes_on) {
    Tdt* m = (Tdt*)handle;
    free(m->names);
    m->names = NULL;
    if (!count) return 1;
    const size_t positions = (size_t)first[count] + 1, tokens = (size_t)at[first[count]], ints = (size_t)count + 1 + positions + 2 * tokens;
    Names* names = (Names*)malloc(sizeof(Names) + ints * sizeof(int) + (size_t)count);
    if (!names) return 0;
    names->count = count;
    names->first = (int*)(names + 1), names->at = names->first + count + 1;
    names->token = names->at + positions, names->length = names->token + tokens, names->likely = (uint8_t*)(names->length + tokens);
    memcpy(names->first, first, ((size_t)count + 1) * sizeof(int)), memcpy(names->at, at, positions * sizeof(int));
    memcpy(names->token, token, tokens * sizeof(int)), memcpy(names->length, length, tokens * sizeof(int));
    memcpy(names->starts_word, starts_word, TOKENS), memcpy(names->goes_on, goes_on, TOKENS);
    m->names = names;
    return 1;
}

/* How many listed names the last tdt_decode wrote where the model alone would have written something else. */
EXPORT int tdt_names_heard(void* handle) { return ((Tdt*)handle)->heard; }

static int decode_impl(void* handle, const float* enc, int frames, int* tokens,
                       int* start_frames, int* end_frames, int capacity) {
    Tdt* m = (Tdt*)handle;
    State* committed = (State*)calloc(1, 2 * sizeof(State) + 2 * sizeof(Spelled));
    if (!committed) return -1;
    State* candidate = committed + 1;
    Spelled* tried = (Spelled*)(committed + 2);
    float pred[HIDDEN];
    int scored_token[WINDOW], scored_duration[WINDOW];
    int scored_from = -1, scored_count = 0, have_scores = 0, window = WINDOW, count = 0, t = 0;
    m->heard = 0;
    step(m, BLANK, committed, pred, candidate);
    while (t < frames) {
        const int frame_start = t;
        int symbols = 0, need_loop = 1;
        while (need_loop && symbols < MAX_SYMBOLS_PER_FRAME && t < frames) {
            if (!have_scores || t < scored_from || t >= scored_from + scored_count) {
                if (have_scores) window = window * 2 < WINDOW ? window * 2 : WINDOW;
                scored_count = window < frames - t ? window : frames - t;
                score(m, enc + (size_t)t * HIDDEN, scored_count, pred, scored_token, scored_duration);
                scored_from = t, have_scores = 1;
            }
            const int token = scored_token[t - scored_from], skip = kDurations[scored_duration[t - scored_from]];
            if (token == BLANK) {
                need_loop = 0;
            } else if (m->names && (!count || m->names->starts_word[token]) &&
                       best_name(m, enc, frames, t, t - scored_from, pred, candidate, tried)) {
                if (count + tried->count > capacity) {
                    free(committed);
                    return -1;
                }
                const int end_t = tried->t > t ? tried->t : (t + 1 < frames ? t + 1 : frames);
                for (int k = 0; k < tried->count; k++) {
                    tokens[count + k] = tried->tokens[k];
                    if (start_frames) start_frames[count + k] = t;
                    if (end_frames) end_frames[count + k] = end_t;
                }
                count += tried->count, t = tried->t, m->heard++;
                *candidate = tried->state;
                memcpy(pred, tried->pred, sizeof(pred));
                have_scores = 0, window = FIRST_WINDOW;
                if (t > frame_start) break;
                symbols += tried->count; /* the model writes on at this frame */
                continue;
            } else {
                if (count == capacity) {
                    free(committed);
                    return -1;
                }
                const int end_t = t + (skip > 0 ? skip : 1);
                tokens[count] = token;
                if (start_frames) start_frames[count] = t;
                if (end_frames) end_frames[count] = end_t < frames ? end_t : frames;
                count++;
                *committed = *candidate;
                step(m, token, committed, pred, candidate);
                have_scores = 0, window = FIRST_WINDOW;
            }
            symbols++;
            t += skip;
            need_loop = need_loop && skip == 0;
        }
        if (t <= frame_start) t = frame_start + 1;
    }
    free(committed);
    return count;
}

/* Token ids for *frames* joint-projected encoder frames (frames x HIDDEN), at most *capacity* of them; the
   count written, or -1 when *capacity* ran out. 3 * frames * MAX_SYMBOLS_PER_FRAME always suffices: a name may write
   as many as the model does at the frame it begins on and at the one it ends on. One call at a time per decoder. */
EXPORT int tdt_decode(void* handle, const float* enc, int frames, int* tokens, int capacity) {
    return decode_impl(handle, enc, frames, tokens, NULL, NULL, capacity);
}

/* Like tdt_decode, also writing each emitted token's inclusive start_frame and exclusive end_frame (80 ms frames). */
EXPORT int tdt_decode_timed(void* handle, const float* enc, int frames, int* tokens,
                            int* start_frames, int* end_frames, int capacity) {
    return decode_impl(handle, enc, frames, tokens, start_frames, end_frames, capacity);
}
