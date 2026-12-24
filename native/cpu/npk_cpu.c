/* Parakeet TDT 0.6B's encoder on the CPU: int8 weights, u8 activations scaled per row, everything else fp32.

   The weights are the file cpu_parakeet_pack.py writes. */

#include "cpu.h"

#define D 1024
#define FF 4096
#define HEADS 8
#define HD 128
#define LAYERS 24
#define MELS 128
/* ---- the model ----------------------------------------------------------------------------------------- */

/* q: int8 weights; or q4 + lut: 4-bit codes and each output's int8 values for them. small: those values are at most 15. */
typedef struct { const int8_t *q, *lut; const uint8_t* q4; const float *s, *z, *b; int blocks, groups, small; } Lin;
typedef struct {
    Norm ln_ff1, ln_att, ln_conv, ln_ff2, ln_out;
    Lin ff1a, ff1b, qkv, pos, out, pw1, pw2, ff2a, ff2b;
    const float *u, *v, *dw, *dwb;
} Layer;

enum { STORE, SILU, ADD, GLU, RELU };
enum { T_SUB, T_NORM, T_FF, T_QKV, T_ATT, T_CONV, T_DW, T_POS, T_KINDS };

typedef struct {
    struct Pool; /* first, so the pool's Pool* is also this */
    Layer L[LAYERS];
    Lin pw1, pw2, subout;
    const float *c0w, *c0b, *d1w, *d1b, *d2w, *d2b;
    /* scratch, grown to the longest clip seen */
    int cap, T, frames, R;
    const float* mel;
    float *x, *h, *g, *sub[MAXT], *Q, *K, *V, *P, *rs, *rz;
    uint8_t* q;
    int8_t* w8[MAXT];
    /* what the running pass works on */
    const Lin *lin, *to; /* to: the product that will read what this pass writes */
    const Norm *n0, *n1;
    const Layer* layer;
    float *src, alpha;
    int mode;
} Pk;
#define PK(p) ((Pk*)(p))

static Lin linear(Pool* p, int layer, const char* name, int outputs, int inputs) {
    char full[64], pre[48];
    if (layer < 0) snprintf(pre, 48, "%s", name); else snprintf(pre, 48, "L%d.%s", layer, name);
    Lin l = {.blocks = outputs / 64, .groups = inputs / 4};
    const uint64_t weights = (uint64_t)outputs * inputs, floats = (uint64_t)outputs * 4;
    snprintf(full, 64, "%s.q", pre), l.q = (const int8_t*)may_have(p, full, weights);
    snprintf(full, 64, "%s.q4", pre), l.q4 = l.q ? NULL : (const uint8_t*)need(p, full, weights / 2);
    l.small = NO_VNNI && l.q4;
    snprintf(full, 64, l.small ? "%s.lut15" : "%s.lut", pre), l.lut = l.q ? NULL : (const int8_t*)need(p, full, floats);
    snprintf(full, 64, l.small ? "%s.s15" : "%s.s", pre), l.s = (const float*)need(p, full, floats);
    snprintf(full, 64, l.small ? "%s.z15" : "%s.z", pre), l.z = (const float*)need(p, full, floats);
    snprintf(full, 64, "%s.b", pre), l.b = (const float*)need(p, full, floats);
    return l;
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

#if W == 4
/* kernel15 below for six rows. Their sums, two vectors of weights and two of products need all 16 registers, and the
   compiler keeps spilling some. A Celeron decodes three instructions per cycle and does two vector operations, so four
   activations are spread by the instruction that loads them. X and the weights lie on 16-byte boundaries. */
#define PUT(k, x, a, b) \
    "pshufd $" #k "*0x55, " x ", %%xmm" #b "\n movdqa %%xmm" #b ", %%xmm" #a "\n" \
    "pmaddubsw %%xmm12, %%xmm" #a "\n pmaddubsw %%xmm13, %%xmm" #b "\n"
#define SUM(k, x, a, b) PUT(k, x, 15, 14) "paddw %%xmm15, %%xmm" #a "\n paddw %%xmm14, %%xmm" #b "\n"
#define SIX(DO, k) \
    "movdqa " #k "*256(%[w]), %%xmm12\n movdqa " #k "*256+16(%[w]), %%xmm13\n" \
    DO(k, "(%[x])", 0, 1) DO(k, "(%[x],%[xs])", 2, 3) DO(k, "(%[x],%[xs],2)", 4, 5) \
    DO(k, "(%[x3])", 6, 7) DO(k, "(%[x3],%[xs])", 8, 9) DO(k, "(%[x3],%[xs],2)", 10, 11)
#define KEEP(r, a) \
    "pmaddwd %%xmm12, %%xmm" #a "\n paddd " #r "*16(%[out]), %%xmm" #a "\n movdqa %%xmm" #a ", " #r "*16(%[out])\n"
static void six_rows15(const int8_t* w, int groups, const uint8_t* x, size_t xs, vi out[ROWS][COLS], const char* soon, size_t step) {
    const vi ones = _mm_set1_epi16(1);
    memset(out, 0, ROWS * COLS * sizeof(vi));
    for (int g = 0; g < groups; g += 4, w += 1024, x += 16, soon += 4 * step) {
        UNROLL for (int k = 0; k < 4; k++) _mm_prefetch(soon + k * step, _MM_HINT_T1);
        __asm__(SIX(PUT, 0) SIX(SUM, 1) SIX(SUM, 2) SIX(SUM, 3) "movdqa %[ones], %%xmm12\n"
                KEEP(0, 0) KEEP(1, 1) KEEP(2, 2) KEEP(3, 3) KEEP(4, 4) KEEP(5, 5)
                KEEP(6, 6) KEEP(7, 7) KEEP(8, 8) KEEP(9, 9) KEEP(10, 10) KEEP(11, 11)
                :: [w] "r"(w), [x] "r"(x), [x3] "r"(x + 3 * xs), [xs] "r"(xs), [out] "r"(out), [ones] "m"(ones)
                : "memory", "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7",
                  "xmm8", "xmm9", "xmm10", "xmm11", "xmm12", "xmm13", "xmm14", "xmm15");
    }
}
#endif

#if NO_VNNI
/* Weights up to 15 leave room for four sums of two products in 16 bits, with activations up to 255. */
INLINE void kernel15(const int R, const int8_t* w, int groups, const uint8_t* x, size_t xs, vi out[ROWS][COLS], const char* soon, size_t step) {
#if W == 4
    if (R == ROWS) {
        six_rows15(w, groups, x, xs, out, soon, step);
        return;
    }
#endif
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
                    const vi m = mm(maddubs_epi16)(u, loadi(w + c * sizeof(vi)));
                    b[r][c] = k ? mm(add_epi16)(b[r][c], m) : m;
                }
            }
        }
        UNROLL for (int r = 0; r < R; r++) UNROLL for (int c = 0; c < COLS; c++)
            a[r][c] = mm(add_epi32)(a[r][c], mm(madd_epi16)(b[r][c], mm(set1_epi16)(1)));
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
#elif W == 4
    const __m128i at = _mm_setr_epi8(0, 0, 0, 0, 4, 4, 4, 4, 8, 8, 8, 8, 12, 12, 12, 12);
    const __m128i three = _mm_set1_epi8(3), eight = _mm_set1_epi8(8), one = _mm_set1_epi8(1);
    for (int g = 0; g < l->groups; g++, c += 128, w += 256)
        UNROLL for (int h = 0; h < 8; h++) {
            const __m128i v = loadi(c + h * 16), n[2] = {v, _mm_srli_epi16(v, 4)};
            UNROLL for (int k = 0; k < 2; k++) {
                const int to = (h / 4 * 2 + k) * 64 + h % 4 * 16;
                const __m128i m = _mm_shuffle_epi8(loadi(lut + to), _mm_or_si128(_mm_and_si128(n[k], three), at));
                const __m128i sign = _mm_or_si128(_mm_slli_epi16(_mm_and_si128(n[k], eight), 4), one);
                _mm_storeu_si128((__m128i*)(w + to), _mm_sign_epi8(m, sign));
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
static void product_chunk(Pool* pool, int chunk, int thread) {
    Pk* p = PK(pool);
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
    run((Pool*)p, product_chunk, l->blocks * split, kind);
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
/* n0 (if any) normalises the stream in place; n1 (if any) normalises it into u8 for the next product. */
static void norm_chunk(Pool* pool, int chunk, int thread) {
    Pk* p = PK(pool);
    EACH_ROW(t, chunk, p->T) {
        float y[D], *x = p->x + (size_t)t * (D + PAD);
        if (p->n0) norm(p->n0, x, x);
        if (p->n1) norm(p->n1, x, y), quantize(y, D, p->q + (size_t)t * (FF + PAD), p->rs + t, p->rz + t);
    }
    if (p->n1) fetch_early(p, chunk);
}
static void norms(Pk* p, const Norm* in_place, const Norm* next, const Lin* to) {
    p->n0 = in_place, p->n1 = next, p->to = to;
    run((Pool*)p, norm_chunk, ROW_CHUNKS(p->T), T_NORM);
}
static void quantize_chunk(Pool* pool, int chunk, int thread) {
    Pk* p = PK(pool);
    EACH_ROW(t, chunk, p->T) quantize(p->src + t * p->os, p->step, p->q + (size_t)t * (FF + PAD), p->rs + t, p->rz + t);
    fetch_early(p, chunk);
}
static void to_u8(Pk* p, float* src, size_t stride, int n, const Lin* to) {
    p->src = src, p->os = stride, p->step = n, p->to = to;
    run((Pool*)p, quantize_chunk, ROW_CHUNKS(p->T), T_NORM);
}
static void feed_forward(Pk* p, const Lin* a, const Lin* b) {
    gemm(p, a, p->T, p->h, FF + PAD, SILU, 0, T_FF);
    to_u8(p, p->h, FF + PAD, FF, b);
    gemm(p, b, p->T, p->x, D + PAD, ADD, 0.5f, T_FF);
}

/* ---- attention -------------------------------------------------------------------------------------------------- */

#define KP(p) (((p)->T + 15) / 16)
static void split_heads(Pool* pool, int h, int thread) {
    Pk* p = PK(pool);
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
static void attend(Pool* pool, int chunk, int thread) {
    Pk* p = PK(pool);
    enum { C = PANEL };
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
        for (int n = (p->R - i - R + 1) / 16 * (16 / (C * W)); n * (C * W) < p->R - i + T; n++) {
            fkernel(ROWS, C, HD, qv, HD, PANEL_AT(P, HD, (size_t)n * (C * W)), 16, acc);
            for (int r = 0; r < R; r++)
                UNROLL for (int c = 0; c < C; c++) storef(S + r * ss + n * (C * W) - p->R + i + r + c * W, acc[r][c]);
        }
        for (int j = 0; j < T; j += C * W) {
            fkernel(ROWS, C, HD, qu, HD, PANEL_AT(K, HD, j), 16, acc);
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
static void pack_positions(Pool* pool, int chunk, int thread) {
    Pk* p = PK(pool);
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
        run((Pool*)p, pack_positions, n / 16, T_POS);
    }
}

/* ---- convolution ----------------------------------------------------------------------------------------------- */

static void depthwise(Pool* pool, int chunk, int thread) {
    Pk* p = PK(pool);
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
static void subsample(Pool* pool, int chunk, int thread) {
    Pk* p = PK(pool);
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
    run((Pool*)p, subsample, (T + SUB - 1) / SUB, T_SUB);
    gemm(p, &p->subout, T, p->x, D + PAD, STORE, 0, T_SUB);
    for (int i = 0; i < LAYERS; i++) {
        if (drop && *drop) return 0;
        const Layer* l = p->layer = &p->L[i];
        norms(p, i ? &p->L[i - 1].ln_out : NULL, &l->ln_ff1, &l->ff1a);
        feed_forward(p, &l->ff1a, &l->ff1b);
        norms(p, NULL, &l->ln_att, &l->qkv);
        gemm(p, &l->qkv, T, p->h, 3 * D + PAD, STORE, 0, T_QKV);
        run((Pool*)p, split_heads, HEADS, T_ATT);
        const int parts = T > 4 * ROWS * 2 ? 4 : 2;
        p->step = (T + parts * ROWS - 1) / (parts * ROWS) * ROWS;
        run((Pool*)p, attend, HEADS * parts, T_ATT);
        to_u8(p, p->g, D + PAD, D, &l->out);
        gemm(p, &l->out, T, p->x, D + PAD, ADD, 1.0f, T_QKV);
        norms(p, NULL, &l->ln_conv, &l->pw1);
        gemm(p, &l->pw1, T, p->g, D + PAD, GLU, 0, T_CONV);
        run((Pool*)p, depthwise, ROW_CHUNKS(T), T_DW);
        gemm(p, &l->pw2, T, p->x, D + PAD, ADD, 1.0f, T_CONV);
        norms(p, NULL, &l->ln_ff2, &l->ff2a);
        feed_forward(p, &l->ff2a, &l->ff2b);
    }
    norms(p, &p->L[LAYERS - 1].ln_out, NULL, NULL);
    for (int t = 0; t < T; t++) memcpy(out + (size_t)t * D, p->x + (size_t)t * (D + PAD), D * 4);
    return T;
}

EXPORT const double* pk_times(Pk* p) { return p->us; }

/* One block of a product against plain C, on the caller's thread: an instruction this processor lacks or gets wrong
   makes the engine refuse to open instead of ending the app or writing nonsense. */
static int adds_up(const Lin* l) {
    _Alignas(16) uint8_t X[ROWS][FF + PAD];
    _Alignas(16) int8_t scratch[64 * FF];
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

/* The same with weights made up here, for Skryb to ask before there is a model. */
EXPORT int works_here(void) {
    enum { GROUPS = 16 };
    uint8_t q4[128 * GROUPS];
    int8_t lut[256];
    float s[64], z[64], b[64];
    for (int i = 0; i < 128 * GROUPS; i++) q4[i] = (uint8_t)(i * 37);
    for (int i = 0; i < 256; i++) lut[i] = (int8_t)(i * 7 % 16);
    for (int k = 0; k < 64; k++) s[k] = 0.001f * (float)(k + 1), z[k] = (float)(100 - 9 * k), b[k] = 0.1f * (float)k;
    const Lin l = {.q4 = q4, .lut = lut, .s = s, .z = z, .b = b, .blocks = 1, .groups = GROUPS, .small = NO_VNNI};
    return adds_up(&l);
}

EXPORT void pk_close(Pk* p) {
    stop_threads((Pool*)p);
    float* f[] = {p->x, p->h, p->g, p->Q, p->K, p->V, p->P, p->rs, p->rz, (float*)p->q};
    for (int i = 0; i < 10; i++) _aligned_free(f[i]);
    for (int i = 0; i < p->threads; i++) _aligned_free(p->S[i]), _aligned_free(p->sub[i]), _aligned_free(p->w8[i]);
    free(p);
}

EXPORT Pk* pk_open(const wchar_t* path, int threads) {
    Pk* p = (Pk*)calloc(1, sizeof(Pk));
    if (!p) return NULL;
    if (!map_weights((Pool*)p, path)) return pk_close(p), NULL;
    p->c0w = tensor((Pool*)p, -1, "sub.conv0.w", 9 * 256), p->c0b = tensor((Pool*)p, -1, "sub.conv0.b", 256);
    p->d1w = tensor((Pool*)p, -1, "sub.dw1.w", 9 * 256), p->d1b = tensor((Pool*)p, -1, "sub.dw1.b", 256);
    p->d2w = tensor((Pool*)p, -1, "sub.dw2.w", 9 * 256), p->d2b = tensor((Pool*)p, -1, "sub.dw2.b", 256);
    p->pw1 = linear((Pool*)p, -1, "sub.pw1", 256, 256), p->pw2 = linear((Pool*)p, -1, "sub.pw2", 256, 256), p->subout = linear((Pool*)p, -1, "sub.out", D, 4096);
    for (int i = 0; i < LAYERS; i++) {
        Layer* l = &p->L[i];
        l->ln_ff1.w = tensor((Pool*)p, i, "ff1.ln.w", D), l->ln_ff1.b = tensor((Pool*)p, i, "ff1.ln.b", D);
        l->ln_att.w = tensor((Pool*)p, i, "ln_att.w", D), l->ln_att.b = tensor((Pool*)p, i, "ln_att.b", D);
        l->ln_conv.w = tensor((Pool*)p, i, "ln_conv.w", D), l->ln_conv.b = tensor((Pool*)p, i, "ln_conv.b", D);
        l->ln_ff2.w = tensor((Pool*)p, i, "ff2.ln.w", D), l->ln_ff2.b = tensor((Pool*)p, i, "ff2.ln.b", D);
        l->ln_out.w = tensor((Pool*)p, i, "ln_out.w", D), l->ln_out.b = tensor((Pool*)p, i, "ln_out.b", D);
        l->ff1a = linear((Pool*)p, i, "ff1.w1", FF, D), l->ff1b = linear((Pool*)p, i, "ff1.w2", D, FF);
        l->ff2a = linear((Pool*)p, i, "ff2.w1", FF, D), l->ff2b = linear((Pool*)p, i, "ff2.w2", D, FF);
        l->qkv = linear((Pool*)p, i, "qkv", 3 * D, D), l->pos = linear((Pool*)p, i, "pos", D, D), l->out = linear((Pool*)p, i, "out", D, D);
        l->pw1 = linear((Pool*)p, i, "pw1", 2 * D, D), l->pw2 = linear((Pool*)p, i, "pw2", D, D);
        l->u = tensor((Pool*)p, i, "u", D), l->v = tensor((Pool*)p, i, "v", D), l->dw = tensor((Pool*)p, i, "dw.w", 9 * D), l->dwb = tensor((Pool*)p, i, "dw.b", D);
    }
    if (p->incomplete) return pk_close(p), damaged();
    if (!adds_up(&p->L[0].ff1a)) return pk_close(p), NULL;
    start_threads((Pool*)p, threads);
    const size_t sub = ((size_t)(4 * SUB + 3) * 65 * 256 + (size_t)(2 * SUB + 1) * 33 * 256 + 48 * 256 + 4096 + 64) * 4 + 32 * 256;
    for (int i = 0; i < p->threads; i++) { /* not with alloc, which would leave the threads and the file behind */
        p->sub[i] = (float*)_aligned_malloc(sub + 256, 64), p->w8[i] = (int8_t*)_aligned_malloc(64 * FF + 256, 64);
        if (!p->sub[i] || !p->w8[i]) return pk_close(p), NULL;
    }
    return p;
}
