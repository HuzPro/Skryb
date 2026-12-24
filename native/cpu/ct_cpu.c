/* Cohere Transcribe 2.0 on the CPU, from the sound to the score of every token: int8 weights, u8 activations.
   The weights are the file cohere_pack.py writes. One engine runs both sizes of the model. */

/* What only this engine needs of it. The others are compiled without, so they stay what they were to the bit. */
#define WITH_GLU
#define WITH_HALF_BLOCKS
#include "cpu.h"

#define HOP 160      /* samples from one frame of sound features to the next */
#define HALF 200     /* a frame looks at this many samples to either side */
#define BINS 256
#define HISS 1.7320508e-5f /* the loudest sample of the noise added to every sound, as strong as the noise the maker's code adds */
#define BANDS 128
#define FRAMES 3500  /* the longest piece: 35 s */
#define HEARD 448    /* rows the encoder makes of it, as whole panels of keys */
#define MOST_TOKENS 512 /* the prompt's included */
#define CH 256       /* channels of the front end */
#define HEAD 128     /* width of a decoder's head */
#define WIDEST_HEAD 160
#define TAPS 9

typedef struct { const float* norm; GLin gu, down; } Forward;
typedef struct { const float *norm, *qn, *kn; GLin in, out; } Attention; /* qn, kn: norms of one head's queries and keys */
typedef struct { Forward ff1, ff2; Attention att; const float *n_conv, *dw, *dwb; GLin pw1, pw2; } Hear;
typedef struct { Attention self, cross; GLin kv; Forward ff; } Write;
/* What an attention looks at: keys in panels of 16 rows, and values. */
typedef struct {
    float *K, *V;      /* [key head][cap][dim] */
    const float* turn; /* [position][cos of half a head, sin of it], or NULL */
    int cap, heads, kheads, dim;
    int start, all;    /* the first row's position; how many rows of keys there are, or 0: up to the row's own */
} Look;
enum { C_FRONT = G_OWN, C_FEED, C_LOOK, C_CONV, C_WORDS };

typedef struct {
    Groups;
    int layers, hidden, qheads, kheads, ff, vocab, alayers;
    Hear* hear;
    Write* write;
    const float *cosines, *sines, *filters, *c0w, *c0b, *d1w, *d1b, *d2w, *d2b, *turn_heard, *turn_text, *n_heard, *n_text;
    const uint16_t* words; /* bf16 */
    GLin pw1, pw2, sub, bridge, head;
    float *room, *sound, *mel, *selfK, *selfV, *crossK, *crossV, *front[MAXT];
    size_t used, xs, hs; /* xs: floats from one row of x and g to the next; hs: of h */
    int heard;           /* rows made of the last piece of sound */
    /* what the running pass works on */
    const Look* look;
    const Hear* layer;
    const float *qn, *kn;
    int frames, filed; /* filed: heads of keys in each row of h, behind those of queries */
} Ct;
#define CT(p) ((Ct*)(p))

/* ---- sound features: 128 log-mel bands every 10 ms, each band levelled over the piece ------------------------------- */

#define FRAME_CHUNK (4 * ROWS)
/* A window is the same forwards and backwards. With its two halves folded onto each other, what is left of the Fourier transform is
   two products of 200 by 256, half a millisecond for 10 s. */
static void listen_chunk(Pool* p, int chunk, int thread) {
    Ct* q = CT(p);
    const int end = (chunk + 1) * FRAME_CHUNK < q->frames ? (chunk + 1) * FRAME_CHUNK : q->frames;
    for (int t = chunk * FRAME_CHUNK; t < end; t += ROWS) {
        float even[ROWS][HALF], odd[ROWS][HALF], power[ROWS][BINS];
        vf a[8][4];
        for (int r = 0; r < ROWS; r++) {
            const float *right = q->sound + (size_t)(t + r) * HOP + HALF, *left = right - 1;
            for (int i = 0; i < HALF; i++) even[r][i] = right[i] + left[-i], odd[r][i] = right[i] - left[-i];
        }
        for (int k = 0; k < BINS; k += COLS * W) {
            fkernel(ROWS, COLS, HALF, even[0], HALF, q->cosines + k, BINS, a);
            for (int r = 0; r < ROWS; r++) UNROLL for (int c = 0; c < COLS; c++) storef(power[r] + k + c * W, a[r][c] * a[r][c]);
            fkernel(ROWS, COLS, HALF, odd[0], HALF, q->sines + k, BINS, a);
            for (int r = 0; r < ROWS; r++) UNROLL for (int c = 0; c < COLS; c++) storef(power[r] + k + c * W, loadf(power[r] + k + c * W) + a[r][c] * a[r][c]);
        }
        for (int b = 0; b < BANDS; b += COLS * W) {
            fkernel(ROWS, COLS, BINS, power[0], BINS, q->filters + b, BANDS, a);
            for (int r = 0; r < ROWS; r++) UNROLL for (int c = 0; c < COLS; c++) storef(q->mel + (size_t)(t + r) * BANDS + b + c * W, a[r][c]);
        }
    }
    for (float *m = q->mel + (size_t)chunk * FRAME_CHUNK * BANDS, *last = q->mel + (size_t)end * BANDS; m < last; m++) *m = logf(*m + 0x1p-24f);
}
static void level_chunk(Pool* p, int chunk, int thread) {
    Ct* q = CT(p);
    const int n = q->frames;
    float s[W];
    /* Added up from the first frame's level: in digital silence the rounding errors of a plain sum are larger than what differs. */
    const vf first = loadf(q->mel + chunk * W);
    vf sum = set1(0), sq = set1(0);
    for (int t = 0; t < n; t++) sum += loadf(q->mel + (size_t)t * BANDS + chunk * W) - first;
    const vf mean = first + sum * set1(1.0f / n);
    for (int t = 0; t < n; t++) { const vf v = loadf(q->mel + (size_t)t * BANDS + chunk * W) - mean; sq += v * v; }
    storef(s, sq);
    for (int i = 0; i < W; i++) s[i] = 1.0f / (sqrtf(s[i] / (n - 1)) + 1e-5f);
    for (int t = 0; t < n; t++) { float* m = q->mel + (size_t)t * BANDS + chunk * W; storef(m, (loadf(m) - mean) * loadf(s)); }
}

/* ---- the front end: 8 frames become one row ------------------------------------------------------------------------- */

static void silu_all(float* y, size_t n) { for (size_t i = 0; i < n; i += W) storef(y + i, silu(loadf(y + i))); }
/* 3x3, stride 2, one filter per channel, channels last. Each row of the picture begins with a column of zeros. */
static void depthwise2d(const float* in, int width, const float* w, const float* b, float* out) {
    for (int f = 0; f < width / 2; f++)
        for (int c = 0; c < CH; c += W) {
            vf a = loadf(b + c);
            UNROLL for (int kt = 0; kt < 3; kt++) UNROLL for (int kf = 0; kf < 3; kf++)
                a += loadf(w + (kt * 3 + kf) * CH + c) * loadf(in + ((size_t)kt * (width + 1) + 2 * f + kf) * CH + c);
            storef(out + f * CH + c, a);
        }
}
static void pointwise(const GLin* l, const float* in, int rows, float* out) {
    uint8_t X[32 * CH];
    float gs[32 * (CH / GROUP)];
    for (int r = 0; r < rows; r++) gquantize(in + r * CH, CH, X + r * CH, gs + r * (CH / GROUP));
    for (int b = 0; b < l->blocks; b++) gproduct(l, b, X, CH, gs, CH / GROUP, 0, rows, out, CH, G_STORE, NULL, (const char*)block_at(l, b));
    silu_all(out, (size_t)rows * CH);
}
#define HALVE(n) (((n) - 1) / 2 + 1)
#define PIECE 4 /* rows made at once, with the rows of each picture they need around them: zeros outside the sound */
#define FRONT ((size_t)(4 * PIECE + 3) * 65 * CH + (size_t)(2 * PIECE + 1) * 33 * CH + 64 * CH)
static void front_chunk(Pool* p, int chunk, int thread) {
    Ct* q = CT(p);
    const int T1 = HALVE(q->frames), T2 = HALVE(T1), a3 = chunk * PIECE, n3 = a3 + PIECE < q->n ? PIECE : q->n - a3;
    const int a2 = 2 * a3 - 1, n2 = 2 * n3 + 1, a1 = 2 * a2 - 1, n1 = 2 * n2 + 1;
    float *s1 = q->front[thread], *s2 = s1 + (size_t)(4 * PIECE + 3) * 65 * CH, *d = s2 + (size_t)(2 * PIECE + 1) * 33 * CH, *y = d + 32 * CH;
    memset(s1, 0, (size_t)n1 * 65 * CH * 4), memset(s2, 0, (size_t)n2 * 33 * CH * 4);
    for (int i = 0; i < n1; i++) {
        const int t = a1 + i;
        float m[3][BANDS + 1] = {{0}};
        if (t < 0 || t >= T1) continue;
        for (int k = 0; k < 3; k++) if (2 * t - 1 + k >= 0 && 2 * t - 1 + k < q->frames) memcpy(m[k] + 1, q->mel + (size_t)(2 * t - 1 + k) * BANDS, BANDS * 4);
        for (int f = 0; f < BANDS / 2; f++)
            for (int c = 0; c < CH; c += W) {
                vf a = loadf(q->c0b + c);
                UNROLL for (int kt = 0; kt < 3; kt++) UNROLL for (int kf = 0; kf < 3; kf++) a += loadf(q->c0w + (kt * 3 + kf) * CH + c) * set1(m[kt][2 * f + kf]);
                storef(s1 + ((size_t)i * 65 + f + 1) * CH + c, silu(a));
            }
    }
    for (int i = 0; i < n2; i++) {
        if (a2 + i < 0 || a2 + i >= T2) continue;
        depthwise2d(s1 + (size_t)2 * i * 65 * CH, 64, q->d1w, q->d1b, d);
        pointwise(&q->pw1, d, 32, s2 + ((size_t)i * 33 + 1) * CH);
    }
    for (int i = 0; i < n3; i++) {
        depthwise2d(s2 + (size_t)2 * i * 33 * CH, 32, q->d2w, q->d2b, d);
        pointwise(&q->pw2, d, 16, y);
        gquantize(y, 16 * CH, q->X + (size_t)(a3 + i) * XS, q->gs + (size_t)(a3 + i) * GSS);
    }
}

/* ---- layers --------------------------------------------------------------------------------------------------------------- */

static void feed_forward(Ct* q, const Forward* f, int width, int middle, int n) {
    to_groups(q, q->x, q->xs, width, n, f->norm, NULL);
    ggemm(q, &f->gu, n, q->h, q->hs, G_SWIGLU, C_FEED);
    to_groups(q, q->h, q->hs, middle, n, NULL, NULL);
    ggemm(q, &f->down, n, q->x, q->xs, G_ADD, C_FEED);
}
/* Per head: norms queries and keys, turns them by their position, and files keys and values. A chunk's rows share a panel of keys. */
static void file_chunk(Pool* p, int chunk, int thread) {
    Ct* q = CT(p);
    const Look* l = q->look;
    const int dim = l->dim, half = dim / 2, panel = (l->start / 16 + chunk) * 16, end = l->start + q->n;
    for (int at = panel > l->start ? panel : l->start; at < panel + 16 && at < end; at++) {
        float* v = q->h + (size_t)(at - l->start) * q->hs;
        const int queries = q->qn ? l->heads : 0;
        for (int h = 0; h < queries + q->filed; h++, v += dim) {
            const int key = h >= queries;
            rms(key ? q->kn : q->qn, q->eps, dim, v, v, key ? 1.0f : 1.0f / sqrtf((float)dim)); /* the scores' scale goes into the queries */
            if (l->turn) {
                const float *co = l->turn + (size_t)at * dim, *si = co + half;
                for (int d = 0; d < half; d += W) {
                    const vf a = loadf(v + d), b = loadf(v + half + d), c = loadf(co + d), s = loadf(si + d);
                    storef(v + d, a * c - b * s), storef(v + half + d, b * c + a * s);
                }
            }
            if (key) {
                const size_t head = (size_t)(h - queries) * l->cap * dim;
                float* k = l->K + head + (size_t)panel * dim + at % 16;
                for (int d = 0; d < dim; d++) k[d * 16] = v[d];
                memcpy(l->V + head + (size_t)at * dim, v + q->filed * dim, dim * 4);
            }
        }
    }
}
/* h's n rows hold queries (when there is a qn), then the keys and values of *filed* heads. */
static void file(Ct* q, const Look* l, int n, const float* qn, const float* kn, int filed) {
    q->look = l, q->n = n, q->qn = qn, q->kn = kn, q->filed = filed;
    run(&q->p, file_chunk, (l->start + n - 1) / 16 - l->start / 16 + 1, C_LOOK);
}
static void look_chunk(Pool* p, int chunk, int thread) {
    Ct* q = CT(p);
    const Look* l = q->look;
    const int dim = l->dim, h = chunk % l->heads, i0 = chunk / l->heads * p->step, i1 = i0 + p->step < q->n ? i0 + p->step : q->n;
    const size_t head = (size_t)(h * l->kheads / l->heads) * l->cap * dim;
    for (int i = i0, R; i < i1; i += R) {
        float A[ROWS * WIDEST_HEAD];
        int upto[ROWS];
        R = i1 - i < ROWS ? i1 - i : ROWS;
        memset(A, 0, sizeof A);
        for (int r = 0; r < R; r++) memcpy(A + r * dim, q->h + (size_t)(i + r) * q->hs + h * dim, dim * 4), upto[r] = l->all ? l->all : l->start + i + r + 1;
        attend_rows(R, A, dim, l->K + head, l->V + head, upto, p->S[thread], q->scores, q->g + (size_t)i * q->xs + h * dim, q->xs);
    }
}
static void attend(Ct* q, const Attention* a, const Look* l, int width, int n, int filed) {
    Pool* p = &q->p;
    const int parts = n > 48 ? 4 : n > 12 ? 2 : 1;
    to_groups(q, q->x, q->xs, width, n, a->norm, NULL);
    ggemm(q, &a->in, n, q->h, q->hs, G_STORE, C_LOOK);
    file(q, l, n, a->qn, a->kn, filed);
    p->step = (n + parts * ROWS - 1) / (parts * ROWS) * ROWS;
    run(p, look_chunk, l->heads * parts, C_LOOK);
    to_groups(q, q->g, q->xs, l->heads * l->dim, n, NULL, NULL);
    ggemm(q, &a->out, n, q->x, q->xs, G_ADD, C_LOOK);
}
static void depthwise(Pool* p, int chunk, int thread) {
    Ct* q = CT(p);
    const Hear* l = q->layer;
    const int width = q->width, side = TAPS / 2;
    EACH_ROW(t, chunk, q->n) {
        float y[2048];
        const int k0 = t < side ? side - t : 0, k1 = t + side < q->n ? TAPS : side + q->n - t;
        for (int c = 0; c < width; c += W) {
            vf a = loadf(l->dwb + c);
            for (int k = k0; k < k1; k++) a += loadf(l->dw + k * width + c) * loadf(q->g + (size_t)(t + k - side) * q->xs + c);
            storef(y + c, silu(a));
        }
        gquantize(y, width, q->X + (size_t)t * XS, q->gs + (size_t)t * GSS);
    }
}
static Look over_sound(Ct* q, int layer) {
    const size_t at = (size_t)layer * q->qheads * HEARD * HEAD;
    return (Look){.K = q->crossK + at, .V = q->crossV + at, .cap = HEARD, .heads = q->qheads, .kheads = q->qheads, .dim = HEAD, .all = q->heard};
}

/* ---- what the app calls ------------------------------------------------------------------------------------------------------ */

/* The front end's rows of a piece of 16 kHz sound, in x. Gives how many, none for less than two frames or more than FRAMES. */
static int begin(Ct* q, const float* samples, int n) {
    Pool* p = &q->p;
    const int T = HALVE(HALVE(HALVE(n / HOP)));
    memset(p->us, 0, sizeof p->us);
    q->heard = 0;
    if (n < 2 * HOP || n > FRAMES * HOP) return 0;
    float* y = q->sound + HALF; /* zeros before it, and behind it for as far as the last frames look */
    float before = 0;
    uint32_t random = 1;
    for (int i = 0; i < n; i++) { /* the noise is for digital silence, which the model never saw: without it it makes something up */
        random = random * 1664525 + 1013904223;
        const float now = samples[i] + (int32_t)random * (HISS * 0x1p-31f);
        y[i] = now - 0.97f * before, before = now;
    }
    memset(y + n, 0, (ROWS * HOP + HALF) * 4);
    q->frames = n / HOP, q->n = T, q->from = 0;
    run(p, listen_chunk, (q->frames + FRAME_CHUNK - 1) / FRAME_CHUNK, C_FRONT);
    run(p, level_chunk, BANDS / W, C_FRONT);
    run(p, front_chunk, (T + PIECE - 1) / PIECE, C_FRONT);
    ggemm(q, &q->sub, T, q->x, q->xs, G_STORE, C_FRONT);
    return T;
}
/* From x as the last layer left it to the keys and values the decoder looks at. *out* gets the rows they are made of, unless it is NULL. */
static int finish(Ct* q, int T, float* out) {
    to_groups(q, q->x, q->xs, q->width, T, q->n_heard, NULL);
    ggemm(q, &q->bridge, T, q->g, q->xs, G_STORE, C_LOOK);
    for (int t = 0; t < T && out; t++) memcpy(out + (size_t)t * q->hidden, q->g + t * q->xs, q->hidden * 4);
    to_groups(q, q->g, q->xs, q->hidden, T, NULL, NULL);
    q->heard = T;
    for (int i = 0; i < q->layers; i++) {
        const Look sound = over_sound(q, i);
        ggemm(q, &q->write[i].kv, T, q->h, q->hs, G_STORE, C_LOOK);
        file(q, &sound, T, NULL, q->write[i].cross.kn, q->qheads);
    }
    return T;
}

/* Takes in a piece of 16 kHz sound, whose words ct_read then writes. Gives how many rows it made of it, and those in *out*, [rows][hidden],
   unless it is NULL. None for less than two frames or more than FRAMES, or once *drop is 1: nobody needs the text any more. */
EXPORT int ct_listen(Ct* q, const float* samples, int n, float* out, const volatile int* drop) {
    Pool* p = &q->p;
    const int T = begin(q, samples, n);
    const Look around = {.K = q->EK, .V = q->EV, .turn = q->turn_heard, .cap = HEARD, .heads = q->heads, .kheads = q->heads, .dim = q->width / q->heads, .all = T};
    if (!T) return 0;
    for (const Hear* l = q->hear; l < q->hear + q->alayers; l++) {
        if (drop && *drop) return 0;
        feed_forward(q, &l->ff1, q->width, q->middle, T);
        attend(q, &l->att, &around, q->width, T, q->heads);
        to_groups(q, q->x, q->xs, q->width, T, l->n_conv, NULL);
        ggemm(q, &l->pw1, T, q->g, q->xs, G_GLU, C_CONV);
        q->layer = l;
        run(p, depthwise, ROW_CHUNKS(T), C_CONV);
        ggemm(q, &l->pw2, T, q->x, q->xs, G_ADD, C_CONV);
        feed_forward(q, &l->ff2, q->width, q->middle, T);
    }
    return finish(q, T, out);
}

/* ct_listen for an encoder whose layers run elsewhere, on an NPU: ct_begin gives what goes into the first of them, [rows][width], and
   ct_finish takes what came out of the last. */
EXPORT int ct_begin(Ct* q, const float* samples, int n, float* x) {
    const int T = begin(q, samples, n);
    for (int t = 0; t < T; t++) memcpy(x + (size_t)t * q->width, q->x + t * q->xs, q->width * 4);
    return T;
}
EXPORT int ct_finish(Ct* q, const float* x, int T, float* out) {
    if (T < 1 || T > HEARD) return 0;
    q->n = T, q->from = 0;
    for (int t = 0; t < T; t++) memcpy(q->x + t * q->xs, x + (size_t)t * q->width, q->width * 4);
    return finish(q, T, out);
}

/* Reads n tokens at positions start .. start + n - 1, over whatever was read there and behind it before, and gives every token's score for
   coming next after each of the last *rows* of them: [rows][vocab]. 0 if that is more than MOST_TOKENS, or there is no sound. */
EXPORT int ct_read(Ct* q, const int* tokens, int n, int start, int rows, float* scores) {
    if (!q->heard || rows < 1 || rows > n || start < 0 || start > MOST_TOKENS - n) return 0;
    for (int t = 0; t < n; t++) {
        const uint16_t* word = q->words + (size_t)tokens[t] * q->hidden;
        uint32_t bits[2048];
        for (int k = 0; k < q->hidden; k++) bits[k] = (uint32_t)word[k] << 16;
        memcpy(q->x + t * q->xs, bits, q->hidden * 4);
    }
    q->from = 0;
    for (int i = 0; i < q->layers; i++) {
        const Write* l = &q->write[i];
        const size_t at = (size_t)i * q->kheads * MOST_TOKENS * HEAD;
        const Look back = {.K = q->selfK + at, .V = q->selfV + at, .turn = q->turn_text, .cap = MOST_TOKENS, .heads = q->qheads, .kheads = q->kheads, .dim = HEAD, .start = start};
        const Look sound = over_sound(q, i);
        attend(q, &l->self, &back, q->hidden, n, q->kheads);
        attend(q, &l->cross, &sound, q->hidden, n, 0);
        feed_forward(q, &l->ff, q->hidden, q->ff, n);
    }
    q->from = n - rows;
    to_groups(q, q->x, q->xs, q->hidden, rows, q->n_text, NULL);
    q->from = 0;
    ggemm(q, &q->head, rows, scores, q->vocab, G_STORE, C_WORDS);
    return rows;
}

EXPORT int works_here(void) { return groups_work_here(); }
EXPORT int ct_vocabulary(Ct* q) { return q->vocab; }
EXPORT const double* ct_times(Ct* q) { return q->p.us; }
/* The features of the last piece, [frames][BANDS]. */
EXPORT const float* ct_features(Ct* q) { return q->mel; }

/* ---- open and close ------------------------------------------------------------------------------------------------------------ */

static float* part(Ct* q, size_t floats) {
    const size_t at = q->used;
    q->used += (floats + 31) / 16 * 16;
    return q->room ? q->room + at : NULL;
}
/* Everything the longest piece needs is one block of memory. Windows hands out its pages as they are first used. */
static void lay_out(Ct* q) {
    const size_t self = (size_t)q->layers * q->kheads * MOST_TOKENS * HEAD, cross = (size_t)q->layers * q->qheads * HEARD * HEAD;
    q->used = 0;
    q->x = part(q, MOST_TOKENS * q->xs), q->h = part(q, MOST_TOKENS * q->hs), q->g = part(q, MOST_TOKENS * q->xs);
    q->gs = part(q, MOST_TOKENS * GSS), q->X = (uint8_t*)part(q, MOST_TOKENS * XS / 4);
    q->sound = part(q, 2 * HALF + (FRAMES + ROWS) * HOP), q->mel = part(q, (FRAMES + ROWS) * BANDS);
    q->EK = part(q, (size_t)HEARD * q->width), q->EV = part(q, (size_t)HEARD * q->width);
    q->selfK = part(q, self), q->selfV = part(q, self), q->crossK = part(q, cross), q->crossV = part(q, cross);
    for (int i = 0; i < q->p.threads; i++) q->p.S[i] = part(q, ROWS * q->scores), q->front[i] = part(q, FRONT);
}

static Forward forward_layer(Pool* p, char kind, int i, const char* name, int width, int middle) {
    char norm[16], gu[16], down[16];
    snprintf(norm, 16, "%s.n", name), snprintf(gu, 16, "%s.gu", name), snprintf(down, 16, "%s.down", name);
    return (Forward){layer_f32(p, kind, i, norm, width), layer_glin(p, kind, i, gu, 2 * middle, width), layer_glin(p, kind, i, down, width, middle)};
}
static Attention attention_layer(Pool* p, char kind, int i, const char* name, int width, int heads, int filed, int dim) {
    char f[5][16];
    static const char* const parts[] = {"n", "qn", "kn", "in", "out"};
    for (int k = 0; k < 5; k++) snprintf(f[k], 16, "%s.%s", name, parts[k]);
    return (Attention){layer_f32(p, kind, i, f[0], width), layer_f32(p, kind, i, f[1], dim), layer_f32(p, kind, i, f[2], dim),
                       layer_glin(p, kind, i, f[3], (heads + 2 * filed) * dim, width), layer_glin(p, kind, i, f[4], width, heads * dim)};
}

EXPORT void ct_close(Ct* q) {
    stop_threads(&q->p);
    _aligned_free(q->room), free(q->hear), free(q->write), free(q);
}

EXPORT Ct* ct_open(const wchar_t* path, int threads) {
    Ct* q = (Ct*)calloc(1, sizeof(Ct));
    Pool* p = &q->p;
    if (!q) return NULL;
    if (!map_weights(p, path)) return ct_close(q), NULL;
    static const int most[] = {MOST_LAYERS, 2048, 16, 16, 6144, 1 << 20, MOST_LAYERS, 2048, 16, 6144, INT32_MAX};
    const int* c = (const int*)need(p, "config", sizeof most);
    for (int i = 0; i < 11 && !p->incomplete; i++) p->incomplete = c[i] < 1 || c[i] > most[i];
    if (p->incomplete || (c[1] | c[4] | c[5] | c[7] | c[9]) % 64 || c[3] > c[2] || c[7] % (c[8] * 32) || c[7] > c[8] * WIDEST_HEAD) return ct_close(q), damaged();
    q->layers = c[0], q->hidden = c[1], q->qheads = c[2], q->kheads = c[3], q->ff = c[4], q->vocab = c[5];
    q->alayers = c[6], q->width = c[7], q->heads = c[8], q->middle = c[9], memcpy(&q->eps, c + 10, 4);
    q->hear = (Hear*)calloc(q->alayers, sizeof(Hear)), q->write = (Write*)calloc(q->layers, sizeof(Write));
    if (!q->hear || !q->write) return ct_close(q), NULL;

    const int w = q->width, d = q->hidden;
    q->cosines = tensor(p, -1, "cosines", HALF * BINS), q->sines = tensor(p, -1, "sines", HALF * BINS), q->filters = tensor(p, -1, "filters", BINS * BANDS);
    q->c0w = tensor(p, -1, "conv0.w", 9 * CH), q->c0b = tensor(p, -1, "conv0.b", CH);
    q->d1w = tensor(p, -1, "dw1.w", 9 * CH), q->d1b = tensor(p, -1, "dw1.b", CH), q->pw1 = glin(p, "pw1", CH, CH);
    q->d2w = tensor(p, -1, "dw2.w", 9 * CH), q->d2b = tensor(p, -1, "dw2.b", CH), q->pw2 = glin(p, "pw2", CH, CH);
    q->sub = glin(p, "sub", w, 16 * CH), q->turn_heard = tensor(p, -1, "turn.heard", (size_t)HEARD * (w / q->heads));
    for (int i = 0; i < q->alayers; i++)
        q->hear[i] = (Hear){forward_layer(p, 'A', i, "ff1", w, q->middle), forward_layer(p, 'A', i, "ff2", w, q->middle),
                            attention_layer(p, 'A', i, "att", w, q->heads, q->heads, w / q->heads), layer_f32(p, 'A', i, "conv.n", w),
                            layer_f32(p, 'A', i, "dw.w", (size_t)TAPS * w), layer_f32(p, 'A', i, "dw.b", w), layer_glin(p, 'A', i, "pw1", 2 * w, w), layer_glin(p, 'A', i, "pw2", w, w)};
    q->n_heard = tensor(p, -1, "heard.n", w), q->bridge = glin(p, "bridge", d, w), q->turn_text = tensor(p, -1, "turn.text", MOST_TOKENS * HEAD);
    for (int i = 0; i < q->layers; i++)
        q->write[i] = (Write){attention_layer(p, 'T', i, "self", d, q->qheads, q->kheads, HEAD), attention_layer(p, 'T', i, "cross", d, q->qheads, 0, HEAD),
                              layer_glin(p, 'T', i, "cross.kv", 2 * q->qheads * HEAD, d), forward_layer(p, 'T', i, "ff", d, q->ff)};
    q->n_text = tensor(p, -1, "text.n", d), q->head = glin(p, "head", q->vocab, d), q->words = (const uint16_t*)need(p, "words", (uint64_t)q->vocab * d * 2);
    if (p->incomplete) return ct_close(q), damaged();
    if (!groups_add_up(&q->hear[0].att.in)) return ct_close(q), NULL;

    const int x[] = {w, d, q->qheads * HEAD}, h[] = {3 * w, q->middle, q->ff, 3 * q->qheads * HEAD};
    for (int i = 0; i < 3; i++) if ((size_t)x[i] > q->xs) q->xs = x[i];
    for (int i = 0; i < 4; i++) if ((size_t)h[i] > q->hs) q->hs = h[i];
    q->xs += PAD, q->hs += PAD, q->scores = MOST_TOKENS + 32;
    start_threads(p, threads);
    lay_out(q); /* to know how much it is */
    q->room = (float*)_aligned_malloc(q->used * 4 + 256, 64);
    if (!q->room) return ct_close(q), NULL;
    lay_out(q);
    memset(q->sound, 0, HALF * 4);
    return q;
}
