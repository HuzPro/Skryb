/* Qwen3-ASR on the CPU: audio encoder and text decoder with int8 weights and u8 activations.
   Same threads, weight blocks and float kernels as Parakeet's encoder (npk_cpu.c). The difference is that activations
   get a scale per GROUP inputs instead of per row: a language model's rows have a few very large values. */

#include "npk_cpu.c"

#define GROUP 64
#define STEPS (GROUP / 4)
#define SHIFT 7 /* the zero point is 1 << SHIFT */
#define BINS 128
#define CH 480
#define CHP 512       /* channels padded to whole groups */
#define CHUNK 100     /* mel frames per convolution chunk */
#define PER_CHUNK 13  /* audio tokens per chunk */
#define WIN 104       /* audio tokens that attend to each other */
#define WINP 112      /* the same in whole panels of 16 */
#define HDIM 128

#if W == 16
#define widen16(p) _mm512_cvtepi16_epi32(_mm256_loadu_si256((const __m256i*)(p)))
#define shl(v, n) _mm512_slli_epi32(v, n)
#define absf(v) _mm512_abs_ps(v)
#define any_reaches(y, m) (_mm512_cmp_ps_mask(y, m, _CMP_GE_OQ) != 0)
#else
#define widen16(p) _mm256_cvtepi16_epi32(_mm_loadu_si128((const __m128i*)(p)))
#define shl(v, n) _mm256_slli_epi32(v, n)
#define absf(v) _mm256_andnot_ps(set1(-0.0f), v)
#define any_reaches(y, m) (_mm256_movemask_ps(_mm256_cmp_ps(y, m, _CMP_GE_OQ)) != 0)
#endif

/* z: minus each group's weight sum, so the zero point can be taken out before the group is scaled. */
typedef struct { const int8_t* q; const int16_t* z; const float *s, *b; int blocks, groups; } GLin;
typedef struct { const float *n1, *n2, *qn, *kn; GLin qkv, out, gu, down; } Text;
typedef struct { Norm n1, n2; GLin qkv, out, fc1, fc2; } Audio;
typedef struct { float v; int i; } Best;
/* The first token of equals, whichever threads met them. */
INLINE void keep_best(Best* b, float v, int i) { if (v > b->v || (v == b->v && i < b->i)) *b = (Best){v, i}; }
enum { G_STORE, G_ADD, G_GELU, G_SWIGLU, G_ARGMAX };
enum { Q_CONV, Q_AUDIO, Q_NORM, Q_QKV, Q_ATT, Q_MLP, Q_HEAD, Q_KINDS };

typedef struct {
    Pk p; /* first, so the pool's Pk* is also this */
    int layers, hidden, heads, kv, ff, vocab, alayers, ad, aheads, aff;
    float theta, eps;
    Text* T;
    Audio* A;
    GLin head, conv2, conv3, conv_out, proj1, proj2;
    const float *norm, *c1w, *c1b, *sin13;
    Norm post;
    int rowcap, kcap, acap;
    float *x, *h, *g, *gs, *K, *V, *newK, *newV, *rope, *AK, *AV;
    uint8_t *X, *CX, *px[2]; /* px, ps: the pictures between the convolutions; CX, cgs: the rows of conv_out */
    float *ps[2], *cgs;
    Best* best[MAXT];
    /* what the running pass works on */
    const GLin* gl;
    const float *rn, *src, *mel;
    const Norm* ln;
    size_t stride, ostride;
    int n, start, layer, ins, gmode, each, frames, Tm, from; /* Tm: a picture's width; from: which picture, or the first row */
} Qd;
#define QD(p) ((Qd*)(p))
#define WIDEST 8192        /* inputs of the widest product: an audio token's 16 pixels of 512 channels */
#define XS (WIDEST + 64)   /* bytes from one u8 row to the next */
#define GSS (WIDEST / GROUP + 8)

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
    const int few = (r1 - r0 + ROWS - 1) / ROWS * (4 / COLS) * (W == 16 ? 1 : 2) < 4;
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
                float* d = out + (r + i) * os + (mode == G_SWIGLU ? block * 32 : block * 64);
                UNROLL for (int c = 0; c < COLS; c++) {
                    const int k = at + c * W;
                    vf y = a[i][c] * loadf(s + k);
                    if (b) y += loadf(b + k);
                    if (mode == G_STORE) storef(d + k, y);
                    else if (mode == G_ADD) storef(d + k, loadf(d + k) + y);
                    else if (mode == G_GELU) storef(d + k, vgelu(y));
                    else if (mode == G_SWIGLU) { if (k < 32) storef(d + k, y); else storef(d + k - 32, loadf(d + k - 32) * silu(y)); }
                    else if (any_reaches(y, set1(best[r + i].v))) {
                        float v[W];
                        storef(v, y);
                        for (int j = 0; j < W; j++) keep_best(best + r + i, v[j], block * 64 + k + j);
                    }
                }
            }
        }
}
static void gchunk(Pk* p, int chunk, int thread) {
    Qd* q = QD(p);
    const int part = chunk % p->split, r0 = part * p->step, r1 = r0 + p->step < p->rows ? r0 + p->step : p->rows, b0 = chunk / p->split * q->each;
    const LONG then = p->held[thread];
    if (r0 >= r1) return;
    for (int b = b0; b < b0 + q->each && b < q->gl->blocks; b++) {
        const int next = b + 1 < b0 + q->each ? b + 1 : then < 0 ? b : then / p->split * q->each;
        gproduct(q->gl, b, p->X, p->xs, q->gs, GSS, r0, r1, p->dst, p->os, q->gmode, q->best[thread],
                 (const char*)block_at(q->gl, next < q->gl->blocks ? next : b));
    }
}
static void ggemm(Qd* q, const GLin* l, int rows, float* dst, size_t os, int mode, int kind) {
    Pk* p = &q->p;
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
static void rms(const float* w, float eps, int n, const float* x, float* y, float scale) {
    vf sq = set1(0);
    for (int i = 0; i < n; i += W) { const vf v = loadf(x + i); sq += v * v; }
    const vf inv = set1(scale / sqrtf(hsum(sq) / n + eps));
    for (int i = 0; i < n; i += W) storef(y + i, loadf(x + i) * inv * loadf(w + i));
}
static void lnorm(const Norm* n, int d, const float* x, float* y) {
    vf sum = set1(0), sq = set1(0);
    for (int i = 0; i < d; i += W) sum += loadf(x + i);
    const vf mean = set1(hsum(sum) / d);
    for (int i = 0; i < d; i += W) { const vf v = loadf(x + i) - mean; sq += v * v; }
    const vf inv = set1(1.0f / sqrtf(hsum(sq) / d + 1e-5f));
    for (int i = 0; i < d; i += W) storef(y + i, (loadf(x + i) - mean) * inv * loadf(n->w + i) + loadf(n->b + i));
}
/* Rows to u8, through a norm when there is one. */
static void rows_chunk(Pk* p, int chunk, int thread) {
    Qd* q = QD(p);
    EACH_ROW(t, chunk, q->n) {
        float y[WIDEST];
        const float* x = q->src + (q->from + t) * q->stride;
        if (q->rn) rms(q->rn, q->eps, q->ins, x, y, 1), x = y;
        else if (q->ln) lnorm(q->ln, q->ins, x, y), x = y;
        gquantize(x, q->ins, q->X + (size_t)t * XS, q->gs + (size_t)t * GSS);
    }
}
static void to_groups(Qd* q, const float* src, size_t stride, int ins, int n, const float* rn, const Norm* ln) {
    q->src = src, q->stride = stride, q->ins = ins, q->n = n, q->rn = rn, q->ln = ln;
    run(&q->p, rows_chunk, ROW_CHUNKS(n), Q_NORM);
}

/* ---- attention: R rows of queries (scaled) against panels of 16 keys, each row seeing keys 0 .. upto[r] - 1 ---- */

INLINE void attend_rows(int R, const float* A, int dim, const float* K, const float* V, const int* upto, float* S, size_t ss, float* out, size_t os) {
    enum { C = 16 / W };
    vf acc[8][4];
    int last = 0;
    for (int r = 0; r < R; r++) last = upto[r] > last ? upto[r] : last;
    for (int j = 0; j < last; j += 16) {
        fkernel(ROWS, C, dim, A, dim, K + (size_t)j * dim, 16, acc);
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
        fkernel(ROWS, COLS, last, S, ss, V + d, dim, acc);
        for (int r = 0; r < R; r++) UNROLL for (int c = 0; c < COLS; c++) storef(out + r * os + d + c * W, acc[r][c]);
    }
}
static void text_attend(Pk* p, int chunk, int thread) {
    Qd* q = QD(p);
    const int h = chunk % q->heads, i0 = chunk / q->heads * p->step, i1 = i0 + p->step < q->n ? i0 + p->step : q->n;
    const size_t head = ((size_t)q->layer * q->kv + h * q->kv / q->heads) * q->kcap * HDIM;
    for (int i = i0, R; i < i1; i += R) {
        float A[ROWS * HDIM];
        int upto[ROWS];
        R = i1 - i < ROWS ? i1 - i : ROWS;
        memset(A, 0, sizeof A);
        for (int r = 0; r < R; r++) memcpy(A + r * HDIM, q->h + (size_t)(i + r) * q->ostride + h * HDIM, HDIM * 4), upto[r] = q->start + i + r + 1;
        attend_rows(R, A, HDIM, q->K + head, q->V + head, upto, p->S[thread], q->kcap + 32, q->g + (size_t)i * (2048 + PAD) + h * HDIM, 2048 + PAD);
    }
}
/* Per row: norm and turn the queries and keys, file keys and values under the row's position. */
static void rotate_chunk(Pk* p, int chunk, int thread) {
    Qd* q = QD(p);
    const Text* l = &q->T[q->layer];
    EACH_ROW(t, chunk, q->n) {
        float *row = q->h + (size_t)t * q->ostride, y[HDIM];
        const int at = q->start + t;
        const float *co = q->rope + (size_t)at * HDIM, *si = co + HDIM / 2;
        for (int h = 0; h < q->heads + q->kv; h++) {
            float* v = row + h * HDIM;
            const int key = h >= q->heads;
            rms(key ? l->kn : l->qn, q->eps, HDIM, v, y, key ? 1.0f : 0.08838834764831845f); /* queries also carry 1 / sqrt(128) */
            for (int d = 0; d < HDIM / 2; d += W) {
                const vf a = loadf(y + d), b = loadf(y + HDIM / 2 + d), c = loadf(co + d), s = loadf(si + d);
                storef(v + d, a * c - b * s), storef(v + HDIM / 2 + d, b * c + a * s);
            }
            if (key) {
                const size_t head = ((size_t)q->layer * q->kv + h - q->heads) * q->kcap * HDIM;
                float* k = q->K + head + (size_t)(at / 16) * 16 * HDIM + at % 16;
                for (int d = 0; d < HDIM; d++) k[d * 16] = v[d];
                memcpy(q->V + head + (size_t)at * HDIM, v + q->kv * HDIM, HDIM * 4);
            }
        }
    }
}

/* ---- buffers ---------------------------------------------------------------------------------------------------- */

static void room(Qd* q, int rows, int keys) {
    if (rows > q->rowcap) {
        const size_t cap = (rows + 127) / 128 * 128, most = cap > 800 ? cap : 800; /* 800 convolution rows a chunk */
        q->rowcap = 0; /* until everything is there: memory may run out half-way */
        grow(&q->x, cap * (2048 + PAD)), grow(&q->h, cap * (6144 + PAD)), grow(&q->g, cap * (2048 + PAD));
        grow(&q->gs, most * GSS), grow((float**)&q->X, most * XS / 4), grow(&q->cgs, cap * GSS), grow((float**)&q->CX, cap * XS / 4);
        for (int i = 0; i < q->p.threads; i++) grow((float**)&q->best[i], sizeof(Best) / 4 * cap);
        q->rowcap = (int)cap;
    }
    if (keys > q->kcap) {
        const int old = q->kcap, cap = (keys + 255) / 256 * 256;
        const size_t heads = (size_t)q->layers * q->kv, n = heads * cap * HDIM;
        grow(&q->newK, n), grow(&q->newV, n);
        for (size_t h = 0; h < heads && old; h++)
            memcpy(q->newK + h * cap * HDIM, q->K + h * old * HDIM, (size_t)old * HDIM * 4), memcpy(q->newV + h * cap * HDIM, q->V + h * old * HDIM, (size_t)old * HDIM * 4);
        _aligned_free(q->K), _aligned_free(q->V), q->K = q->newK, q->V = q->newV, q->newK = q->newV = NULL;
        q->kcap = 0;
        for (int i = 0; i < q->p.threads; i++) grow(&q->p.S[i], (size_t)ROWS * (cap + 32));
        grow(&q->rope, (size_t)cap * HDIM);
        for (int t = 0; t < cap; t++) for (int d = 0; d < HDIM / 2; d++) {
            const double a = t * pow(q->theta, -2.0 * d / HDIM);
            q->rope[t * HDIM + d] = (float)cos(a), q->rope[t * HDIM + HDIM / 2 + d] = (float)sin(a);
        }
        q->kcap = cap;
    }
}

/* ---- the text decoder --------------------------------------------------------------------------------------------- */

/* Feeds n embeddings at positions start .. start + n - 1 (whatever was cached from start on is dropped) and gives the
   likeliest next token after each of the last `rows` of them. */
EXPORT int q_text(Qd* q, const float* embeds, int n, int start, int rows, int* ids) {
    Pk* p = &q->p;
    const size_t xs = 2048 + PAD;
    room(q, n, start + n);
    for (int t = 0; t < n; t++) memcpy(q->x + t * xs, embeds + (size_t)t * q->hidden, q->hidden * 4);
    q->start = start, q->from = 0;
    for (int i = 0; i < q->layers; i++) {
        const Text* l = &q->T[i];
        q->layer = i;
        to_groups(q, q->x, xs, q->hidden, n, l->n1, NULL);
        q->ostride = (size_t)(q->heads + 2 * q->kv) * HDIM + PAD;
        ggemm(q, &l->qkv, n, q->h, q->ostride, G_STORE, Q_QKV);
        run(p, rotate_chunk, ROW_CHUNKS(n), Q_ATT);
        const int parts = n > 48 ? 4 : n > 12 ? 2 : 1;
        p->step = (n + parts * ROWS - 1) / (parts * ROWS) * ROWS;
        run(p, text_attend, q->heads * parts, Q_ATT);
        to_groups(q, q->g, xs, q->heads * HDIM, n, NULL, NULL);
        ggemm(q, &l->out, n, q->x, xs, G_ADD, Q_QKV);
        to_groups(q, q->x, xs, q->hidden, n, l->n2, NULL);
        ggemm(q, &l->gu, n, q->h, 6144 + PAD, G_SWIGLU, Q_MLP);
        to_groups(q, q->h, 6144 + PAD, q->ff, n, NULL, NULL);
        ggemm(q, &l->down, n, q->x, xs, G_ADD, Q_MLP);
    }
    q->from = n - rows;
    to_groups(q, q->x, xs, q->hidden, rows, q->norm, NULL);
    q->from = 0;
    for (int i = 0; i < p->threads; i++) for (int r = 0; r < rows; r++) q->best[i][r] = (Best){-1e30f, 0};
    ggemm(q, &q->head, rows, NULL, 0, G_ARGMAX, Q_HEAD);
    for (int r = 0; r < rows; r++) {
        Best b = q->best[0][r];
        for (int i = 1; i < p->threads; i++) keep_best(&b, q->best[i][r].v, q->best[i][r].i);
        ids[r] = b.i;
    }
    return n;
}

/* ---- the audio encoder -------------------------------------------------------------------------------------------- */

/* Pictures are [height + 2][width + 2] pixels of CHP channels, u8 with CHP / GROUP scales each and a border of zeros. */
#define PX(q, i, w, y, x) ((q)->px[i] + ((size_t)(y) * ((w) + 2) + (x)) * CHP)
#define PS(q, i, w, y, x) ((q)->ps[i] + ((size_t)(y) * ((w) + 2) + (x)) * (CHP / GROUP))
static void conv1_chunk(Pk* p, int f, int thread) {
    Qd* q = QD(p);
    float m[3][CHUNK + 2], y[CHP];
    memset(m, 0, sizeof m), memset(y, 0, sizeof y);
    for (int k = 0; k < 3; k++) {
        const int b = 2 * f - 1 + k;
        for (int t = 0; b >= 0 && b < BINS && t < CHUNK; t++) m[k][t + 1] = q->start + t < q->frames ? q->mel[(size_t)b * q->frames + q->start + t] : 0;
    }
    for (int t = 0; t < CHUNK / 2; t++) {
        for (int c = 0; c < CH; c += W) {
            vf a = loadf(q->c1b + c);
            UNROLL for (int kf = 0; kf < 3; kf++) UNROLL for (int kt = 0; kt < 3; kt++) a += loadf(q->c1w + (kf * 3 + kt) * CH + c) * set1(m[kf][2 * t + kt]);
            storef(y + c, vgelu(a));
        }
        gquantize(y, CHP, PX(q, 0, 50, f + 1, t + 1), PS(q, 0, 50, f + 1, t + 1));
    }
}
/* The nine pixels under each output of a 3x3, stride 2 convolution, side by side as one row. */
static void gather_chunk(Pk* p, int f, int thread) {
    Qd* q = QD(p);
    const int from = q->from, w = q->Tm, half = (w + 1) / 2;
    for (int t = 0; t < half; t++) {
        const size_t row = (size_t)f * half + t;
        for (int kf = 0; kf < 3; kf++) for (int kt = 0; kt < 3; kt++) {
            memcpy(q->X + row * XS + (kf * 3 + kt) * CHP, PX(q, from, w, 2 * f + kf, 2 * t + kt), CHP);
            memcpy(q->gs + row * GSS + (kf * 3 + kt) * (CHP / GROUP), PS(q, from, w, 2 * f + kf, 2 * t + kt), CHP / GROUP * 4);
        }
    }
}
static void picture_chunk(Pk* p, int f, int thread) {
    Qd* q = QD(p);
    for (int t = 0; t < q->Tm; t++) gquantize(q->h + ((size_t)f * q->Tm + t) * (CHP + PAD), CHP, PX(q, q->from, q->Tm, f + 1, t + 1), PS(q, q->from, q->Tm, f + 1, t + 1));
}
static void audio_attend(Pk* p, int chunk, int thread) {
    Qd* q = QD(p);
    const int dim = q->ad / q->aheads, h = chunk % q->aheads, i0 = chunk / q->aheads * p->step, i1 = i0 + p->step < q->n ? i0 + p->step : q->n;
    for (int i = i0, R; i < i1; i += R) {
        const int w = i / WIN, end = (w + 1) * WIN < q->n ? (w + 1) * WIN : q->n;
        float A[ROWS * HDIM];
        int upto[ROWS];
        R = i1 - i < ROWS ? i1 - i : ROWS, R = end - i < R ? end - i : R;
        memset(A, 0, sizeof A);
        for (int r = 0; r < R; r++) {
            const float* s = q->h + (size_t)(i + r) * q->ostride + h * dim;
            for (int d = 0; d < dim; d++) A[r * dim + d] = s[d] * 0.125f; /* 1 / sqrt(64) */
            upto[r] = end - w * WIN;
        }
        attend_rows(R, A, dim, q->AK + ((size_t)h * q->acap + w * WINP) * dim, q->AV + ((size_t)h * q->acap + w * WINP) * dim, upto,
                    p->S[thread], q->kcap + 32, q->g + (size_t)i * (2048 + PAD) + h * dim, 2048 + PAD);
    }
}
static void audio_keys(Pk* p, int h, int thread) {
    Qd* q = QD(p);
    const int dim = q->ad / q->aheads;
    for (int t = 0; t < q->n; t++) {
        const size_t at = (size_t)h * q->acap + t / WIN * WINP + t % WIN; /* WINP and acap are whole panels */
        const float* r = q->h + (size_t)t * q->ostride + q->ad + h * dim;
        float* k = q->AK + at / 16 * 16 * dim + at % 16;
        for (int d = 0; d < dim; d++) k[d * 16] = r[d];
        memcpy(q->AV + at * dim, r + q->ad, dim * 4);
    }
}
/* Row t of conv_out is audio token t: its 16 pixels side by side. */
static void token_chunk(Pk* p, int f, int thread) {
    Qd* q = QD(p);
    for (int t = 0; t < PER_CHUNK; t++) {
        const size_t row = (size_t)q->start / CHUNK * PER_CHUNK + t;
        gquantize(q->h + ((size_t)f * PER_CHUNK + t) * (CHP + PAD), CHP, q->CX + row * XS + f * CHP, q->cgs + row * GSS + f * (CHP / GROUP));
    }
}
static void swap_rows(Qd* q) {
    uint8_t* X = q->X;
    float* gs = q->gs;
    q->X = q->CX, q->CX = X, q->gs = q->cgs, q->cgs = gs;
}
static int halve(int n) { return n > 0 ? (n - 1) / 2 + 1 : 0; }

EXPORT int q_audio(Qd* q, const float* mel, int frames, float* out) {
    Pk* p = &q->p;
    const size_t xs = 2048 + PAD;
    const int chunks = (frames + CHUNK - 1) / CHUNK, tail = frames - (chunks - 1) * CHUNK, n = (chunks - 1) * PER_CHUNK + halve(halve(halve(tail)));
    const int whole = chunks * PER_CHUNK;
    memset(p->us, 0, sizeof p->us);
    room(q, whole, WINP);
    if (!q->ps[1]) for (int i = 0; i < 2; i++) {
        const size_t pixels = i ? 34 * 27 : 66 * 52;
        grow((float**)&q->px[i], pixels * CHP / 4), memset(q->px[i], 1 << SHIFT, pixels * CHP);
        grow(&q->ps[i], pixels * (CHP / GROUP));
        for (size_t k = 0; k < pixels * (CHP / GROUP); k++) q->ps[i][k] = 1;
    }
    q->mel = mel, q->frames = frames;
    for (int c = 0; c < chunks; c++) {
        q->start = c * CHUNK;
        run(p, conv1_chunk, 64, Q_CONV);
        q->from = 0, q->Tm = 50, run(p, gather_chunk, 32, Q_CONV);
        ggemm(q, &q->conv2, 32 * 25, q->h, CHP + PAD, G_GELU, Q_CONV);
        q->from = 1, q->Tm = 25, run(p, picture_chunk, 32, Q_CONV);
        run(p, gather_chunk, 16, Q_CONV);
        ggemm(q, &q->conv3, 16 * 13, q->h, CHP + PAD, G_GELU, Q_CONV);
        run(p, token_chunk, 16, Q_CONV);
    }
    swap_rows(q);
    ggemm(q, &q->conv_out, n, q->x, xs, G_STORE, Q_CONV);
    swap_rows(q);
    for (int t = 0; t < n; t++) for (int k = 0; k < q->ad; k++) q->x[t * xs + k] += q->sin13[t % PER_CHUNK * q->ad + k];
    q->from = 0;
    const int keys = (n + WIN - 1) / WIN * WINP, dim = q->ad / q->aheads;
    if (keys > q->acap) q->acap = 0, grow(&q->AK, (size_t)q->aheads * keys * dim), grow(&q->AV, (size_t)q->aheads * keys * dim), q->acap = keys;
    for (int i = 0; i < q->alayers; i++) {
        const Audio* l = &q->A[i];
        to_groups(q, q->x, xs, q->ad, n, NULL, &l->n1);
        q->ostride = 3 * (size_t)q->ad + PAD;
        ggemm(q, &l->qkv, n, q->h, q->ostride, G_STORE, Q_AUDIO);
        run(p, audio_keys, q->aheads, Q_AUDIO);
        const int parts = n > 48 ? 4 : n > 12 ? 2 : 1;
        p->step = (n + parts * ROWS - 1) / (parts * ROWS) * ROWS;
        run(p, audio_attend, q->aheads * parts, Q_AUDIO);
        to_groups(q, q->g, xs, q->ad, n, NULL, NULL);
        ggemm(q, &l->out, n, q->x, xs, G_ADD, Q_AUDIO);
        to_groups(q, q->x, xs, q->ad, n, NULL, &l->n2);
        ggemm(q, &l->fc1, n, q->h, 6144 + PAD, G_GELU, Q_AUDIO);
        to_groups(q, q->h, 6144 + PAD, q->aff, n, NULL, NULL);
        ggemm(q, &l->fc2, n, q->x, xs, G_ADD, Q_AUDIO);
    }
    to_groups(q, q->x, xs, q->ad, n, NULL, &q->post);
    ggemm(q, &q->proj1, n, q->h, 6144 + PAD, G_GELU, Q_AUDIO);
    to_groups(q, q->h, 6144 + PAD, q->ad, n, NULL, NULL);
    ggemm(q, &q->proj2, n, q->g, xs, G_STORE, Q_AUDIO);
    for (int t = 0; t < n; t++) memcpy(out + (size_t)t * q->hidden, q->g + t * xs, q->hidden * 4);
    return n;
}

/* ---- open and close ------------------------------------------------------------------------------------------------ */

static GLin glin(Pk* p, const char* pre) {
    char full[64];
    uint64_t s = 0, bytes = 0;
    GLin l;
    snprintf(full, 64, "%s.q", pre), l.q = (const int8_t*)need(p, full, &bytes);
    snprintf(full, 64, "%s.z", pre), l.z = (const int16_t*)need(p, full, NULL);
    snprintf(full, 64, "%s.s", pre), l.s = (const float*)need(p, full, &s);
    snprintf(full, 64, "%s.b", pre), l.b = (const float*)find(p, full, NULL);
    l.blocks = (int)(s / 256), l.groups = l.blocks ? (int)(bytes / l.blocks / 256 / STEPS) : 0;
    return l;
}
static GLin layer_glin(Pk* p, char kind, int i, const char* name) {
    char full[48];
    snprintf(full, 48, "%c%d.%s", kind, i, name);
    return glin(p, full);
}
static const float* layer_f32(Pk* p, char kind, int i, const char* name) {
    char full[48];
    snprintf(full, 48, "%c%d.%s", kind, i, name);
    return (const float*)need(p, full, NULL);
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

EXPORT void q_close(Qd* q) {
    stop_threads(&q->p);
    float* f[] = {q->x, q->h, q->g, q->gs, q->K, q->V, q->newK, q->newV, q->rope, q->AK, q->AV, (float*)q->X, (float*)q->CX, q->cgs};
    for (int i = 0; i < 14; i++) _aligned_free(f[i]);
    for (int i = 0; i < 2; i++) _aligned_free(q->px[i]), _aligned_free(q->ps[i]);
    for (int i = 0; i < q->p.threads; i++) _aligned_free(q->p.S[i]), _aligned_free(q->best[i]);
    free(q->T), free(q->A), free(q);
}

EXPORT Qd* q_open(const wchar_t* path, int threads) {
    Qd* q = (Qd*)calloc(1, sizeof(Qd));
    Pk* p = &q->p;
    if (!q) return NULL;
    uint64_t bytes = 0;
    const int* c = map_weights(p, path) ? (const int*)find(p, "config", &bytes) : NULL;
    if (!c || bytes < 11 * sizeof *c) return q_close(q), NULL;
    q->layers = c[0], q->hidden = c[1], q->heads = c[2], q->kv = c[3], q->ff = c[4], q->vocab = c[5];
    q->alayers = c[6], q->ad = c[7], q->aheads = c[8], q->aff = c[9], q->theta = (float)c[10], q->eps = 1e-6f;
    /* The buffers' rows fit the 1.7B model. */
    if (q->layers < 1 || q->alayers < 1 || q->heads < 1 || q->kv < 1 || q->aheads < 1 || q->hidden > 2048 || q->ff > 6144 || q->heads > 16 ||
        q->kv > q->heads || q->ad > 2048 || q->ad > q->aheads * HDIM || q->aff > 6144)
        return q_close(q), NULL;
    q->T = (Text*)calloc(q->layers, sizeof(Text)), q->A = (Audio*)calloc(q->alayers, sizeof(Audio));
    if (!q->T || !q->A) return q_close(q), NULL;
    for (int i = 0; i < q->layers; i++)
        q->T[i] = (Text){layer_f32(p, 'T', i, "n1"), layer_f32(p, 'T', i, "n2"), layer_f32(p, 'T', i, "qn"), layer_f32(p, 'T', i, "kn"),
                         layer_glin(p, 'T', i, "qkv"), layer_glin(p, 'T', i, "out"), layer_glin(p, 'T', i, "gu"), layer_glin(p, 'T', i, "down")};
    for (int i = 0; i < q->alayers; i++)
        q->A[i] = (Audio){{layer_f32(p, 'A', i, "n1.w"), layer_f32(p, 'A', i, "n1.b")}, {layer_f32(p, 'A', i, "n2.w"), layer_f32(p, 'A', i, "n2.b")},
                          layer_glin(p, 'A', i, "qkv"), layer_glin(p, 'A', i, "out"), layer_glin(p, 'A', i, "fc1"), layer_glin(p, 'A', i, "fc2")};
    q->head = glin(p, "head"), q->conv2 = glin(p, "conv2"), q->conv3 = glin(p, "conv3"), q->conv_out = glin(p, "conv_out"), q->proj1 = glin(p, "proj1"), q->proj2 = glin(p, "proj2");
    q->norm = tensor(p, -1, "norm"), q->c1w = tensor(p, -1, "conv1.w"), q->c1b = tensor(p, -1, "conv1.b"), q->sin13 = tensor(p, -1, "sin13");
    q->post = (Norm){tensor(p, -1, "post.w"), tensor(p, -1, "post.b")};
    if (p->incomplete || !groups_add_up(&q->T[0].qkv)) return q_close(q), NULL;
    start_threads(p, threads);
    return q;
}
EXPORT const double* q_times(Qd* q) { return q->p.us; }
EXPORT void q_reset_times(Qd* q) { memset(q->p.us, 0, sizeof q->p.us); }
