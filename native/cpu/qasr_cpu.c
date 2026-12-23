/* Qwen3-ASR on the CPU: audio encoder and text decoder with int8 weights and u8 activations.
   The weights are the file cpu_qwen3_asr_pack.py writes. */

#include "cpu.h"

#define BINS 128
#define CH 480
#define CHP 512       /* channels padded to whole groups */
#define CHUNK 100     /* mel frames per convolution chunk */
#define PER_CHUNK 13  /* audio tokens per chunk */
#define WIN 104       /* audio tokens that attend to each other */
#define HDIM 128

typedef struct { const float *n1, *n2, *qn, *kn; GLin qkv, out, gu, down; } Text;
enum { Q_CONV = G_OWN, Q_AUDIO, Q_QKV, Q_ATT, Q_MLP, Q_HEAD };

typedef struct {
    Groups; /* its encoder is the audio's */
    int layers, hidden, theads, kv, ff, vocab, alayers;
    float theta;
    Text* T;
    Encoder* A;
    GLin head, conv2, conv3, conv_out, proj1, proj2;
    const float *norm, *c1w, *c1b, *sin13;
    Norm post;
    int rowcap, kcap;
    float *K, *V, *newK, *newV, *rope;
    uint8_t *CX, *px[2]; /* px, ps: the pictures between the convolutions; CX, cgs: the rows of conv_out */
    float *ps[2], *cgs;
    /* what the running pass works on */
    const float* mel;
    int start, layer, frames, Tm; /* Tm: a picture's width */
} Qd;
#define QD(p) ((Qd*)(p))
static void text_attend(Pool* p, int chunk, int thread) {
    Qd* q = QD(p);
    const int h = chunk % q->theads, i0 = chunk / q->theads * p->step, i1 = i0 + p->step < q->n ? i0 + p->step : q->n;
    const size_t head = ((size_t)q->layer * q->kv + h * q->kv / q->theads) * q->kcap * HDIM;
    for (int i = i0, R; i < i1; i += R) {
        float A[ROWS * HDIM];
        int upto[ROWS];
        R = i1 - i < ROWS ? i1 - i : ROWS;
        memset(A, 0, sizeof A);
        for (int r = 0; r < R; r++) memcpy(A + r * HDIM, q->h + (size_t)(i + r) * q->ostride + h * HDIM, HDIM * 4), upto[r] = q->start + i + r + 1;
        attend_rows(R, A, HDIM, q->K + head, q->V + head, upto, p->S[thread], q->scores, q->g + (size_t)i * (2048 + PAD) + h * HDIM, 2048 + PAD);
    }
}
/* Per row: norm and turn the queries and keys, file keys and values under the row's position. */
static void rotate_chunk(Pool* p, int chunk, int thread) {
    Qd* q = QD(p);
    const Text* l = &q->T[q->layer];
    EACH_ROW(t, chunk, q->n) {
        float *row = q->h + (size_t)t * q->ostride, y[HDIM];
        const int at = q->start + t;
        const float *co = q->rope + (size_t)at * HDIM, *si = co + HDIM / 2;
        for (int h = 0; h < q->theads + q->kv; h++) {
            float* v = row + h * HDIM;
            const int key = h >= q->theads;
            rms(key ? l->kn : l->qn, q->eps, HDIM, v, y, key ? 1.0f : 0.08838834764831845f); /* queries also carry 1 / sqrt(128) */
            for (int d = 0; d < HDIM / 2; d += W) {
                const vf a = loadf(y + d), b = loadf(y + HDIM / 2 + d), c = loadf(co + d), s = loadf(si + d);
                storef(v + d, a * c - b * s), storef(v + HDIM / 2 + d, b * c + a * s);
            }
            if (key) {
                const size_t head = ((size_t)q->layer * q->kv + h - q->theads) * q->kcap * HDIM;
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
        q->kcap = cap, q->scores = cap + 32;
    }
}

/* ---- the text decoder --------------------------------------------------------------------------------------------- */

/* Feeds n embeddings at positions start .. start + n - 1 (whatever was cached from start on is dropped) and gives the
   likeliest next token after each of the last `rows` of them. */
EXPORT int q_text(Qd* q, const float* embeds, int n, int start, int rows, int* ids) {
    Pool* p = &q->p;
    const size_t xs = 2048 + PAD;
    room(q, n, start + n);
    for (int t = 0; t < n; t++) memcpy(q->x + t * xs, embeds + (size_t)t * q->hidden, q->hidden * 4);
    q->start = start, q->from = 0;
    for (int i = 0; i < q->layers; i++) {
        const Text* l = &q->T[i];
        q->layer = i;
        to_groups(q, q->x, xs, q->hidden, n, l->n1, NULL);
        q->ostride = (size_t)(q->theads + 2 * q->kv) * HDIM + PAD;
        ggemm(q, &l->qkv, n, q->h, q->ostride, G_STORE, Q_QKV);
        run(p, rotate_chunk, ROW_CHUNKS(n), Q_ATT);
        const int parts = n > 48 ? 4 : n > 12 ? 2 : 1;
        p->step = (n + parts * ROWS - 1) / (parts * ROWS) * ROWS;
        run(p, text_attend, q->theads * parts, Q_ATT);
        to_groups(q, q->g, xs, q->theads * HDIM, n, NULL, NULL);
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

/* How sure the model is, from 0 to 1, that `token` comes after the first of the rows q_text just gave a token for. */
EXPORT double q_likely(Qd* q, int token) {
    double all = 0;
    ggemm(q, &q->head, 1, q->h, q->vocab, G_STORE, Q_HEAD); /* the rows still lie in X as the head took them */
    for (int i = 0; i < q->vocab; i++) all += exp((double)q->h[i] - q->h[token]);
    return 1 / all;
}

/* ---- the audio encoder -------------------------------------------------------------------------------------------- */

/* Pictures are [height + 2][width + 2] pixels of CHP channels, u8 with CHP / GROUP scales each and a border of zeros. */
#define PX(q, i, w, y, x) ((q)->px[i] + ((size_t)(y) * ((w) + 2) + (x)) * CHP)
#define PS(q, i, w, y, x) ((q)->ps[i] + ((size_t)(y) * ((w) + 2) + (x)) * (CHP / GROUP))
static void conv1_chunk(Pool* p, int f, int thread) {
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
static void gather_chunk(Pool* p, int f, int thread) {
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
static void picture_chunk(Pool* p, int f, int thread) {
    Qd* q = QD(p);
    for (int t = 0; t < q->Tm; t++) gquantize(q->h + ((size_t)f * q->Tm + t) * (CHP + PAD), CHP, PX(q, q->from, q->Tm, f + 1, t + 1), PS(q, q->from, q->Tm, f + 1, t + 1));
}
/* Row t of conv_out is audio token t: its 16 pixels side by side. */
static void token_chunk(Pool* p, int f, int thread) {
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
    Pool* p = &q->p;
    const size_t xs = 2048 + PAD;
    const int chunks = (frames + CHUNK - 1) / CHUNK, tail = frames - (chunks - 1) * CHUNK, n = (chunks - 1) * PER_CHUNK + halve(halve(halve(tail)));
    const int whole = chunks * PER_CHUNK;
    memset(p->us, 0, sizeof p->us);
    room(q, whole, PANELS(WIN));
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
    for (int t = 0; t < n; t++) for (int k = 0; k < q->width; k++) q->x[t * xs + k] += q->sin13[t % PER_CHUNK * q->width + k];
    q->from = 0;
    const int keys = (n + WIN - 1) / WIN * PANELS(WIN);
    if (keys > q->ecap) q->ecap = 0, grow(&q->EK, (size_t)keys * q->width), grow(&q->EV, (size_t)keys * q->width), q->ecap = keys;
    encode(q, q->A, q->alayers, n, xs);
    to_groups(q, q->x, xs, q->width, n, NULL, &q->post);
    ggemm(q, &q->proj1, n, q->h, 6144 + PAD, G_GELU, Q_AUDIO);
    to_groups(q, q->h, 6144 + PAD, q->width, n, NULL, NULL);
    ggemm(q, &q->proj2, n, q->g, xs, G_STORE, Q_AUDIO);
    for (int t = 0; t < n; t++) memcpy(out + (size_t)t * q->hidden, q->g + t * xs, q->hidden * 4);
    return n;
}

/* ---- open and close ------------------------------------------------------------------------------------------------ */

EXPORT void q_close(Qd* q) {
    stop_threads(&q->p);
    float* f[] = {q->K, q->V, q->newK, q->newV, q->rope, (float*)q->CX, q->cgs};
    for (int i = 0; i < 7; i++) _aligned_free(f[i]);
    for (int i = 0; i < 2; i++) _aligned_free(q->px[i]), _aligned_free(q->ps[i]);
    close_groups((Groups*)q), free(q->T), free(q->A), free(q);
}

EXPORT Qd* q_open(const wchar_t* path, int threads) {
    Qd* q = (Qd*)calloc(1, sizeof(Qd));
    Pool* p = &q->p;
    if (!q) return NULL;
    if (!map_weights(p, path)) return q_close(q), NULL;
    static const int most[] = {MOST_LAYERS, 2048, 16, 16, 6144, 1 << 24, MOST_LAYERS, 2048, 32, 6144, 1 << 24}; /* the buffers' rows fit the 1.7B model */
    const int* c = (const int*)need(p, "config", sizeof most);
    for (int i = 0; i < 11 && !p->incomplete; i++) p->incomplete = c[i] < 1 || c[i] > most[i];
    if (p->incomplete || c[3] > c[2] || c[7] % (c[8] * 64) || c[7] > c[8] * HDIM) return q_close(q), damaged();
    q->layers = c[0], q->hidden = c[1], q->theads = c[2], q->kv = c[3], q->ff = c[4], q->vocab = c[5];
    q->alayers = c[6], q->width = c[7], q->heads = c[8], q->middle = c[9], q->theta = (float)c[10], q->eps = 1e-6f, q->window = WIN;
    q->T = (Text*)calloc(q->layers, sizeof(Text)), q->A = (Encoder*)calloc(q->alayers, sizeof(Encoder));
    if (!q->T || !q->A) return q_close(q), NULL;
    for (int i = 0; i < q->layers; i++)
        q->T[i] = (Text){layer_f32(p, 'T', i, "n1", q->hidden), layer_f32(p, 'T', i, "n2", q->hidden), layer_f32(p, 'T', i, "qn", HDIM), layer_f32(p, 'T', i, "kn", HDIM),
                         layer_glin(p, 'T', i, "qkv", (q->theads + 2 * q->kv) * HDIM, q->hidden), layer_glin(p, 'T', i, "out", q->hidden, q->theads * HDIM),
                         layer_glin(p, 'T', i, "gu", 2 * q->ff, q->hidden), layer_glin(p, 'T', i, "down", q->hidden, q->ff)};
    for (int i = 0; i < q->alayers; i++)
        q->A[i] = encoder_layer(q, i);
    q->head = glin(p, "head", q->vocab, q->hidden), q->conv2 = glin(p, "conv2", CH, 9 * CHP), q->conv3 = glin(p, "conv3", CH, 9 * CHP);
    q->conv_out = glin(p, "conv_out", q->width, 16 * CHP), q->proj1 = glin(p, "proj1", q->width, q->width), q->proj2 = glin(p, "proj2", q->hidden, q->width);
    q->norm = tensor(p, -1, "norm", q->hidden), q->c1w = tensor(p, -1, "conv1.w", 9 * CH), q->c1b = tensor(p, -1, "conv1.b", CH);
    q->sin13 = tensor(p, -1, "sin13", (size_t)PER_CHUNK * q->width);
    q->post = (Norm){tensor(p, -1, "post.w", q->width), tensor(p, -1, "post.b", q->width)};
    if (p->incomplete) return q_close(q), damaged();
    if (!groups_add_up(&q->T[0].qkv)) return q_close(q), NULL;
    start_threads(p, threads);
    return q;
}
EXPORT const double* q_times(Qd* q) { return q->p.us; }
EXPORT void q_reset_times(Qd* q) { memset(q->p.us, 0, sizeof q->p.us); }
