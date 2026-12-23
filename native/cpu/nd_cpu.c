/* Who is talking: one step of Nemotron 3 Diarization on the CPU.
   The weights are the file cpu_diarizer_pack.py writes. The encoder is cpu.h's, with rotary positions and every row
   attending to all others. What comes after it is a hundredth of the work, so that is fp32. Its threads run below normal
   priority: a dictation, the text of the meeting and the call itself come first. */

#include "cpu.h"

#define WIDTH 512
#define MIDDLE 2048
#define HEADS 8
#define HEAD 192     /* width after the encoder */
#define UP 8         /* frames of 10 ms per row */
#define SPEAKERS 8
#define THETA 10000.0
#define XROW (WIDTH + PAD)
#define HROW (MIDDLE + PAD)

/* fp32 weights in blocks of 64 outputs: [block][input][64]. */
typedef struct { const float *w, *b; } Dense;

typedef struct {
    Groups;
    Encoder* E;
    int layers, cap;
    Norm in, post;
    Dense proj, up, dense, out;
    float* angles;
    /* what the running pass works on */
    const float* embeds;
    float* logits;
} Nd;
#define ND(p) ((Nd*)(p))

/* y[ROWS][outputs] = x[ROWS][n] * w + b. */
static void dense(const Dense* l, const float* x, int n, float* y, int outputs, int relu) {
    for (int at = 0; at < outputs; at += COLS * W) {
        vf a[8][4];
        fkernel(ROWS, COLS, n, x, n, l->w + (size_t)(at / 64) * 64 * n + at % 64, 64, a);
        UNROLL for (int r = 0; r < ROWS; r++) UNROLL for (int c = 0; c < COLS; c++) {
            const vf v = a[r][c] + loadf(l->b + at + c * W);
            storef(y + r * outputs + at + c * W, relu ? vmaxf(v, set1(0)) : v);
        }
    }
}

static void enter_chunk(Pool* p, int chunk, int thread) {
    Nd* q = ND(p);
    EACH_ROW(t, chunk, q->n) lnorm(&q->in, WIDTH, q->embeds + (size_t)t * WIDTH, q->x + (size_t)t * XROW);
}
static void project_chunk(Pool* p, int chunk, int thread) {
    Nd* q = ND(p);
    float x[ROWS * WIDTH] = {0}, y[ROWS * HEAD];
    for (int r = 0, t = chunk * ROWS; r < ROWS && t + r < q->n; r++) lnorm(&q->post, WIDTH, q->x + (size_t)(t + r) * XROW, x + r * WIDTH);
    dense(&q->proj, x, WIDTH, y, HEAD, 0);
    for (int r = 0, t = chunk * ROWS; r < ROWS && t + r < q->n; r++) memcpy(q->g + (size_t)(t + r) * XROW, y + r * HEAD, HEAD * 4);
}
/* Each row and its two neighbours give UP frames, and each frame a number per speaker. */
static void speak_chunk(Pool* p, int chunk, int thread) {
    Nd* q = ND(p);
    float x[ROWS * 3 * HEAD] = {0}, up[ROWS * UP * HEAD], h[ROWS * HEAD], y[ROWS * 64];
    const int from = chunk * ROWS;
    for (int r = 0; r < ROWS && from + r < q->n; r++)
        for (int k = 0; k < 3; k++) {
            const int t = from + r + k - 1;
            if (t >= 0 && t < q->n) memcpy(x + (r * 3 + k) * HEAD, q->g + (size_t)t * XROW, HEAD * 4);
        }
    dense(&q->up, x, 3 * HEAD, up, UP * HEAD, 1);
    for (int f = 0; f < ROWS * UP; f += ROWS) {
        dense(&q->dense, up + f * HEAD, HEAD, h, HEAD, 1);
        dense(&q->out, h, HEAD, y, 64, 0);
        for (int r = 0; r < ROWS; r++)
            if (from * UP + f + r < q->n * UP) memcpy(q->logits + (size_t)(from * UP + f + r) * SPEAKERS, y + r * 64, SPEAKERS * 4);
    }
}

static void room(Nd* q, int rows) {
    if (rows <= q->cap) return;
    const int cap = PANELS(rows);
    q->cap = 0; /* until everything is there: memory may run out half-way */
    grow(&q->x, (size_t)cap * XROW), grow(&q->h, (size_t)cap * HROW), grow(&q->g, (size_t)cap * XROW);
    grow(&q->gs, (size_t)cap * GSS), grow((float**)&q->X, (size_t)cap * XS / 4);
    grow(&q->EK, (size_t)cap * WIDTH), grow(&q->EV, (size_t)cap * WIDTH);
    for (int i = 0; i < q->p.threads; i++) grow(&q->p.S[i], (size_t)ROWS * (cap + 32));
    grow(&q->angles, (size_t)cap * WIDTH / HEADS);
    enum { HALF = WIDTH / HEADS / 2 };
    for (int t = 0; t < cap; t++) for (int d = 0; d < HALF; d++) {
        const double a = t * pow(THETA, -(double)d / HALF);
        q->angles[(2 * t) * HALF + d] = (float)cos(a), q->angles[(2 * t + 1) * HALF + d] = (float)sin(a);
    }
    q->turn = q->angles, q->window = q->ecap = q->cap = cap, q->scores = cap + 32;
}

/* embeds[n][512] -> logits[n * 8][8]. */
EXPORT void nd_forward(Nd* q, const float* embeds, int n, float* logits) {
    Pool* p = &q->p;
    room(q, n);
    const int own = GetThreadPriority(GetCurrentThread());
    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
    q->embeds = embeds, q->logits = logits, q->n = n;
    run(p, enter_chunk, ROW_CHUNKS(n), G_OWN);
    encode(q, q->E, q->layers, n, XROW);
    run(p, project_chunk, (n + ROWS - 1) / ROWS, G_OWN);
    run(p, speak_chunk, (n + ROWS - 1) / ROWS, G_OWN);
    SetThreadPriority(GetCurrentThread(), own);
}

EXPORT void nd_close(Nd* q) {
    stop_threads(&q->p);
    close_groups((Groups*)q), _aligned_free(q->angles), free(q->E), free(q);
}

static Dense dense_layer(Pool* p, const char* name, int outputs, int inputs) {
    char w[32], b[32];
    snprintf(w, 32, "%s.w", name), snprintf(b, 32, "%s.b", name);
    return (Dense){tensor(p, -1, w, (size_t)outputs * inputs), tensor(p, -1, b, outputs)};
}

EXPORT Nd* nd_open(const wchar_t* path, int threads) {
    Nd* q = (Nd*)calloc(1, sizeof(Nd));
    Pool* p = &q->p;
    if (!q) return NULL;
    if (!map_weights(p, path)) return nd_close(q), NULL;
    const int sizes[] = {WIDTH, HEADS, MIDDLE, HEAD, UP, SPEAKERS}, *c = (const int*)need(p, "config", sizeof(int) + sizeof sizes);
    if (p->incomplete || c[0] < 1 || c[0] > MOST_LAYERS || memcmp(c + 1, sizes, sizeof sizes)) return nd_close(q), damaged();
    q->layers = c[0], q->width = WIDTH, q->heads = HEADS, q->middle = MIDDLE;
    q->E = (Encoder*)calloc(q->layers, sizeof(Encoder));
    if (!q->E) return nd_close(q), NULL;
    for (int i = 0; i < q->layers; i++) q->E[i] = encoder_layer(q, i);
    q->in = (Norm){tensor(p, -1, "in.w", WIDTH), tensor(p, -1, "in.b", WIDTH)}, q->post = (Norm){tensor(p, -1, "post.w", WIDTH), tensor(p, -1, "post.b", WIDTH)};
    q->proj = dense_layer(p, "proj", HEAD, WIDTH), q->up = dense_layer(p, "up", UP * HEAD, 3 * HEAD);
    q->dense = dense_layer(p, "dense", HEAD, HEAD), q->out = dense_layer(p, "out", 64, HEAD); /* its SPEAKERS outputs fill a block */
    if (p->incomplete) return nd_close(q), damaged();
    if (!groups_add_up(&q->E[0].qkv)) return nd_close(q), NULL;
    start_threads(p, threads);
    for (int i = 1; i < p->threads; i++) SetThreadPriority(p->workers[i], THREAD_PRIORITY_BELOW_NORMAL);
    return q;
}
EXPORT const double* nd_times(Nd* q) { return q->p.us; }
