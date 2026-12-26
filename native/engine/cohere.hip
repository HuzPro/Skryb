// Cohere Transcribe 2.0, both sizes, on the card: sound in, the score of every token out. skryb/transcription/cohere_writer.py picks the
// tokens. The calls and the packed file are those of native/cpu/ct_cpu.c, and so are the tensors' names (cohere_pack.py).
#include "kernels.h"

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>

#include "stream_load.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

constexpr uint64_t kHeader = 131072;  // the file's first tensor comes after this
constexpr int kHop = 160;             // samples from one frame of sound features to the next
constexpr int kHalf = 200;            // a frame looks at this many samples to either side
constexpr int kBins = 256, kBands = 128, kChannels = 256, kTaps = 9;
constexpr float kHiss = 1.7320508e-5f;  // the loudest sample of the noise added to every sound, as in ct_cpu.c
constexpr int kFrames = 3500;     // the longest piece: 35 s
constexpr int kHeard = 448;       // rows the encoder makes of it, as whole tiles of queries
constexpr int kMostTokens = 512;  // the prompt's included
constexpr int kMostScored = 64;   // tokens in one call that are asked what comes next
constexpr int kPass = 8;          // tokens read at once: the most the kernels for a few rows take
constexpr int kHead = 128;        // width of a decoder's head
constexpr int kKeys = 128;        // rows of sound one wave looks through; more are split among several
constexpr int kStretch = 4;       // encoder layers sent to the card together

__device__ __forceinline__ float f(bf16 x) { return (float)x; }
__device__ __forceinline__ bf16 b(float x) { return (bf16)x; }
__device__ __forceinline__ float sigmoid(float x) { return 1.f / (1.f + expf(-x)); }

// ---- sound features: 128 log-mel bands every 10 ms, each band levelled over the piece ----

// One frame per block: 512-point shared-memory radix-2 Cooley-Tukey FFT on the 400-sample Hann-windowed frame.
// cosines[k * kBins] holds the exact symmetric Hann window (since cos(0) == 1), and the 255.5-sample shift multiplies
// each DFT bin by a unit-magnitude phase factor, leaving re^2 + im^2 identical to the folded DFT.
__global__ __launch_bounds__(kBins) void features_kernel(const float* __restrict__ sound, int n, const float* __restrict__ cosines,
                                                         const float* __restrict__, const float* __restrict__ filters, float* mel) {
    __shared__ float re[512], im[512], power[kBins];
    const int t = blockIdx.x, i = threadIdx.x;
    auto sample = [&](int at) { return at < 0 || at >= n ? 0.f : at ? sound[at] - 0.97f * sound[at - 1] : sound[0]; };
    re[i] = 0.f;
    re[i + 256] = 0.f;
    im[i] = 0.f;
    im[i + 256] = 0.f;
    __syncthreads();
    if (i < kHalf) {
        const float w = cosines[i * kBins];
        re[__brev((unsigned)(256 + i)) >> 23] = w * sample(t * kHop + i);
        re[__brev((unsigned)(255 - i)) >> 23] = w * sample(t * kHop - 1 - i);
    }
    __syncthreads();
    #pragma unroll
    for (int stage = 0; stage < 9; stage++) {
        const int half = 1 << stage;
        const int g = i >> stage;
        const int j = i & (half - 1);
        const int a = (g << (stage + 1)) + j;
        const int b = a + half;
        float si, co;
        __sincosf(-3.14159265358979323846f * (float)j / (float)half, &si, &co);
        const float br = re[b], bi = im[b];
        const float tr = co * br - si * bi;
        const float ti = si * br + co * bi;
        const float ar = re[a], ai = im[a];
        re[a] = ar + tr;
        im[a] = ai + ti;
        re[b] = ar - tr;
        im[b] = ai - ti;
        __syncthreads();
    }
    power[i] = re[i] * re[i] + im[i] * im[i];
    __syncthreads();
    if (i >= kBands) return;
    float v = 0.f;
    for (int k = 0; k < kBins; k++) v = fmaf(power[k], filters[k * kBands + i], v);
    mel[(size_t)t * kBands + i] = logf(v + 0x1p-24f);
}

// One band per block: its mean taken off, then divided by its spread.
__global__ __launch_bounds__(256) void level_kernel(const float* __restrict__ mel, int frames, bf16* out) {
    __shared__ float red[8];
    const float* band = mel + blockIdx.x;
    auto sum = [&](auto of) {
        float v = 0.f;
        for (int t = threadIdx.x; t < frames; t += 256) v += of(band[(size_t)t * kBands]);
        for (int m = 16; m; m >>= 1) v += __shfl_xor(v, m, 32);
        __syncthreads();
        if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
        __syncthreads();
        float total = 0.f;
        #pragma unroll
        for (int i = 0; i < 8; i++) total += red[i];
        return total;
    };
    // Added up from the first frame's level: in digital silence the rounding errors of a plain sum are larger than what differs.
    const float first = band[0], mean = first + sum([first](float v) { return v - first; }) / frames;
    const float spread = sqrtf(sum([mean](float v) { return (v - mean) * (v - mean); }) / (frames - 1)) + 1e-5f;
    for (int t = threadIdx.x; t < frames; t += 256) out[(size_t)t * kBands + blockIdx.x] = b((band[(size_t)t * kBands] - mean) / spread);
}

// ---- the front end: 8 frames become one row, through three convolutions of 3x3 with stride 2 ----

// A picture with every channel's value at each place.
struct Seen {
    const bf16* p;
    int bands;
    __device__ float at(int t, int k, int c) const { return f(p[((size_t)t * bands + k) * kChannels + c]); }
};
// What the first convolution makes of the features. Nobody stores it: the second one works out the places it looks at, which is quicker
// than writing and reading 57 MB for the longest piece.
struct FirstSeen {
    const bf16* features;
    int frames;
    const float *w, *bias;
    __device__ float at(int t, int k, int c) const {
        float v = bias[c];
        for (int i = 0; i < 9; i++) {
            const int from = 2 * t - 1 + i / 3, band = 2 * k - 1 + i % 3;
            if (from >= 0 && from < frames && band >= 0 && band < kBands) v = fmaf(w[i * kChannels + c], f(features[(size_t)from * kBands + band]), v);
        }
        return v * sigmoid(v);
    }
};

// Every channel on its own. grid (half the bands, half the times), block kChannels.
template <class Picture>
__global__ __launch_bounds__(kChannels) void halve_kernel(Picture in, int times, int bands, const float* __restrict__ w,
                                                          const float* __restrict__ bias, bf16* out) {
    const int to = blockIdx.y, ko = blockIdx.x, c = threadIdx.x;
    float v = bias[c];
    for (int i = 0; i < 9; i++) {
        const int t = 2 * to - 1 + i / 3, k = 2 * ko - 1 + i % 3;
        if (t >= 0 && t < times && k >= 0 && k < bands) v = fmaf(w[i * kChannels + c], in.at(t, k, c), v);
    }
    out[((size_t)to * (bands / 2) + ko) * kChannels + c] = b(v);
}

// ---- the short convolution of an encoder layer ----

// Of each row its first half gates its second; then nine neighbours in time, every column on its own, with the batch norm in the weights;
// then SiLU. grid (width / 256, times), block 256.
__global__ __launch_bounds__(256) void gated_conv_kernel(const bf16* __restrict__ in, int times, int width, const float* __restrict__ w,
                                                         const float* __restrict__ bias, bf16* out) {
    const int t = blockIdx.y, c = blockIdx.x * 256 + threadIdx.x;
    float v = bias[c];
    for (int k = 0; k < kTaps; k++) {
        const int from = t + k - kTaps / 2;
        if (from < 0 || from >= times) continue;
        const bf16* row = in + (size_t)from * 2 * width;
        v = fmaf(w[k * width + c], f(row[width + c]) * sigmoid(f(row[c])), v);
    }
    out[(size_t)t * width + c] = b(v * sigmoid(v));
}

// ---- the file's matrices, as gemm_q8 reads them ----

// Where row n goes. In the file every 64 rows of a gated matrix are 32 of values and 32 of their gates; here all the gates come first.
__host__ __device__ inline int place_of(int n, int rows, bool gated) {
    const int block = n / 64 * 32, i = n % 64;
    return !gated ? n : i < 32 ? rows / 2 + block + i : block + i - 32;
}

// The file has blocks of 64 rows, with four bytes of the first row, four of the second and so on, and one scale per row; gemm_q8 wants
// whole rows and a scale for every 32 bytes. One thread for each of those.
__global__ void unpack_kernel(const unsigned* __restrict__ blocks, const float* __restrict__ scales, int N, int K, bool gated, unsigned* q,
                              f16* s) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x, groups = K / 32;
    if (i >= N * groups) return;
    const int lane = i % 64, g = i / 64 % groups, block = i / 64 / groups, row = place_of(block * 64 + lane, N, gated);
    for (int four = g * 8; four < g * 8 + 8; four++)
        q[(size_t)row * (K / 4) + four] = blocks[((size_t)block * (K / 4) + four) * 64 + lane];
    s[(size_t)row * groups + g] = (f16)scales[block * 64 + lane];
}

// ---- the host's side ----

int cdiv(int a, int c) { return (a + c - 1) / c; }
int halved(int n) { return cdiv(n, 2); }
size_t align256(size_t n) { return (n + 255) & ~size_t(255); }

// N rows of K, in 8 bits or in 16 (w).
struct Matrix {
    Q8 q8;
    const bf16 *w, *bias;
    int N, K;
};
struct Forward { const bf16* norm; Matrix gates, down; };
struct Look { const bf16 *norm, *qn, *kn; Matrix in, out; };  // qn, kn: norms of one head's queries and keys
struct Hear { Forward ff1, ff2; Look att; const bf16* conv_norm; const float *w, *bias; Matrix in, out; };
struct Write { Look self, cross; Matrix kv; Forward ff; };

// The caller packs the model again when it reads "damaged".
struct Damaged : std::runtime_error {
    explicit Damaged(const std::string& what) : std::runtime_error("damaged: " + what) {}
};

// Memory of texts that are being written: what was read of each, and what the decoder looks at of its sound.
struct Texts {
    int places = 0;
    bf16 *self_kv = nullptr, *cross_kv = nullptr;  // [layer][keys, then values][place][row][heads of kHead]
    int heard[kPass] = {};                         // rows made of the last piece of sound at each place
};
struct Next { int place, token, at; };  // a token of one of several lines, and where in it

struct Tensor { uint64_t from, bytes, to; };  // in the file, and for a matrix also in WeightBlocks
bool is_matrix(const std::string& name) {
    return name == "words" || name.ends_with(".bf16") || (name.ends_with(".q") && name != "head.q");
}

}  // namespace

struct CtEngine {
    int layers, hidden, heads, kv_heads, ff, vocab, heard_layers, width, heard_heads, middle;
    Stream s;
    WeightBlocks matrices;
    std::vector<void*> memory;
    std::vector<Hear> hear;
    std::vector<Write> write;
    const float *cosines, *sines, *filters, *conv0, *conv0_bias, *dw1, *dw1_bias, *dw2, *dw2_bias;
    const float *turn_heard, *turn_text, *no_turn;  // how far one position turns each pair of a head's numbers
    const bf16 *heard_norm, *text_norm, *words;
    Matrix pw1, pw2, sub, bridge;

    // x: what runs through the layers, a row per place in time or per token. h, g: what a layer makes of it.
    bf16 *x, *h, *g, *features;
    Texts alone, lines;  // one that has the engine to itself, and several of a recording at once
    float *sound, *mel, *part_o, *part_ml, *scores;
    AttnTile *tiles, *line_tiles;  // the encoder's, then from kHeard / 16 on the decoder's; and those of the lines
    int* ids;
    int* dec_meta = nullptr;       // device [pos, token_id, heard] for single-token CUDA graph replay
    int* h_meta = nullptr;         // pinned host staging for dec_meta on CUDA
    float* h_scores = nullptr;     // pinned host staging for scores D2H on CUDA
    float* h_sound = nullptr;      // pinned host staging for sound H2D on CUDA
    AttnTile* h_tiles = nullptr;   // pinned host staging for encoder tiles H2D on CUDA
    hipGraphExec_t read1_graph = nullptr;
    hipEvent_t ends[2] = {};  // of the last two stretches of encoder layers
    hipEvent_t h2d_done = nullptr;
    bool h2d_pending = false;
    std::string error;

    void load(const char* path);
    int listen(Texts& to, int place, const float* samples, int n, float* out, const volatile int* drop);
    int read(const int* tokens, int n, int start, int rows, float* out);
    int read_lines(const Next* given, int n, float* out);
    bool make_room_for_lines();
    void free_lines();
    ~CtEngine() {
        if (s) (void)hipStreamSynchronize(s);
        if (read1_graph) (void)hipGraphExecDestroy(read1_graph);
        for (hipEvent_t end : ends) if (end) (void)hipEventDestroy(end);
        if (h2d_done) (void)hipEventDestroy(h2d_done);
        for (void* p : memory) (void)hipFree(p);
        (void)hipFree(lines.self_kv);
        (void)hipFree(lines.cross_kv);
        if (h_meta) (void)hipHostFree(h_meta);
        if (h_scores) (void)hipHostFree(h_scores);
        if (h_sound) (void)hipHostFree(h_sound);
        if (h_tiles) (void)hipHostFree(h_tiles);
    }

   private:
    template <class T>
    T* room(size_t count) {
        void* p = nullptr;
        HIP_OK(hipMalloc(&p, count * sizeof(T)));
        memory.push_back(p);
        return (T*)p;
    }
    template <class T>
    void send(T* to, const T* from, size_t count) {
        HIP_OK(hipMemcpyAsync(to, from, count * sizeof(T), hipMemcpyHostToDevice, s));
    }

    void product(const Matrix& m, const bf16* a, int rows, Epi e) {
        e.bias = m.bias;
        e.ldo = m.N;
        if (m.w) gemm(s, a, m.K, m.w, rows, m.N, m.K, e);
        else gemm_q8(s, a, m.K, m.q8, rows, m.N, m.K, e);
    }
    void store(const Matrix& m, const bf16* a, int rows, bf16* out, int act = ACT_NONE) {
        Epi e;
        e.act = act;
        e.out = out;
        product(m, a, rows, e);
    }
    void add_to_x(const Matrix& m, const bf16* a, int rows) {
        Epi e;
        e.res = e.out = x;
        e.res_ld = m.N;
        product(m, a, rows, e);
    }

    void feed_forward(const Forward& l, int rows) {
        const int wide = l.down.N, mid = l.down.K;
        rms_norm(s, x, wide, l.norm, h, rows, wide);
        if (rows <= kPass && l.gates.q8.q && !l.gates.bias) {  // both halves and their product in one kernel
            Epi e;
            e.out = g;
            e.ldo = mid;
            e.silu_gate = 1;
            gemm_q8(s, h, wide, l.gates.q8, rows, mid, wide, e);
            return add_to_x(l.down, g, rows);
        }
        store(l.gates, h, rows, g);
        silu_mul(s, g, h, rows, mid);
        add_to_x(l.down, h, rows);
    }
    void look_around(const Look& l, int rows) {
        const int head = width / heard_heads;
        bf16 *k = h, *v = k + (size_t)rows * width, *out = g + (size_t)rows * 3 * width;
        rms_norm(s, x, width, l.norm, h, rows, width);
        store(l.in, h, rows, g);
        qk_norm_rope(s, g, l.qn, l.kn, k, v, rows, 0, turn_heard, heard_heads, heard_heads, nullptr, head);
        attention(s, AttnArgs{g, 3 * width, head, k, width, head, v, width, head, out, width, head, 1, tiles, cdiv(rows, 16), heard_heads,
                              0, 0, 1.f / std::sqrt((float)head)}, head);
        add_to_x(l.out, out, rows);
    }
    // What a pass reads: a row for each token, of one text from position *at* on, or of any of several *lines*. Then every row has *parts*
    // tiles of its own to look at its sound with.
    struct Pass {
        int rows, at, parts;
        const AttnTile* tiles;
        const Next* lines;
        const int* pos_ptr = nullptr;
        const int* heard_ptr = nullptr;
    };

    void look_back(const Look& l, int layer, const Pass& p) {
        const Texts& of = p.lines ? lines : alone;
        const int q = heads * kHead, kvw = kv_heads * kHead;
        const size_t text = (size_t)(kMostTokens + kPass) * kvw;
        bf16 *k = of.self_kv + (size_t)layer * 2 * of.places * text, *v = k + of.places * text;
        rms_norm(s, x, hidden, l.norm, h, p.rows, hidden);
        store(l.in, h, p.rows, g);
        const AttnArgs a{g, q + 2 * kvw, kHead, k, kvw, kHead, v, kvw, kHead, h, q, kHead, heads / kv_heads, nullptr, 0, heads,
                         1, p.at, 1.f / std::sqrt((float)kHead), part_o, part_ml};
        if (p.lines) {
            Rows apart{};
            for (int r = 0; r < p.rows; r++) {
                apart.k[r] = k + p.lines[r].place * text;
                apart.v[r] = v + p.lines[r].place * text;
                apart.pos[r] = p.lines[r].at;
            }
            qk_norm_rope(s, g, l.qn, l.kn, apart, p.rows, turn_text, heads, kv_heads);
            decode_attention(s, a, apart, p.rows);
        } else {
            qk_norm_rope(s, g, l.qn, l.kn, k, v, p.rows, p.at, turn_text, heads, kv_heads, p.pos_ptr);
            decode_attention(s, a, p.rows, p.pos_ptr);
        }
        add_to_x(l.out, h, p.rows);
    }
    void look_at_sound(const Look& l, int layer, const Pass& p) {
        const Texts& of = p.lines ? lines : alone;
        const int q = heads * kHead;
        const size_t sounds = (size_t)of.places * kHeard * q;
        const bf16* k = of.cross_kv + (size_t)layer * 2 * sounds;
        rms_norm(s, x, hidden, l.norm, h, p.rows, hidden);
        store(l.in, h, p.rows, g);
        if (!p.lines) {
            head_rms_norm(s, g, l.qn, p.rows, heads, kHead);
            const AttnArgs a{g, q, kHead, k, q, kHead, k + sounds, q, kHead, h, q, kHead, 1, nullptr, 0, heads,
                             0, 0, 1.f / std::sqrt((float)kHead), part_o, part_ml};
            cross_attention_fused(s, a, p.rows, alone.heard[0], p.heard_ptr);
        } else {
            head_rms_norm(s, g, l.qn, p.rows, heads, kHead);
            const AttnArgs a{g, q, kHead, k, q, kHead, k + sounds, q, kHead, h, q, kHead, 1, nullptr, 0, heads,
                             0, 0, 1.f / std::sqrt((float)kHead), part_o, part_ml};
            Rows apart{};
            for (int r = 0; r < p.rows; r++) {
                const int pl = p.lines[r].place;
                apart.k[r] = (bf16*)k + (size_t)pl * kHeard * q;
                apart.v[r] = (bf16*)(k + sounds) + (size_t)pl * kHeard * q;
                apart.pos[r] = lines.heard[pl];
            }
            cross_attention_apart(s, a, apart, p.rows);
        }
        add_to_x(l.out, h, p.rows);
    }
    // Reads up to kPass tokens; x then holds what the model makes of each.
    void pass(const int* tokens, const Pass& p) {
        embed(s, tokens, words, nullptr, 0, x, p.rows, hidden);
        for (int i = 0; i < layers; i++) {
            look_back(write[i].self, i, p);
            look_at_sound(write[i].cross, i, p);
            feed_forward(write[i].ff, p.rows);
        }
    }
    // Every token's score for coming next after so many rows of x, *first* and those behind it.
    void score(int first, int rows, float* to) {
        rms_norm(s, x + (size_t)first * hidden, hidden, text_norm, h, rows, hidden);
        gemm_f32(s, h, hidden, words, rows, vocab, hidden, to);
    }
    size_t text_bytes(int places) const { return (size_t)layers * 2 * places * (kMostTokens + kPass) * kv_heads * kHead * sizeof(bf16); }
    size_t sound_bytes(int places) const { return (size_t)layers * 2 * places * kHeard * heads * kHead * sizeof(bf16); }
};

void CtEngine::load(const char* path) {
    // Reading begins before the card is even looked for: that takes a while, too.
    const std::unique_ptr<void, decltype(&CloseHandle)> file(open_to_read(path, FILE_ATTRIBUTE_NORMAL), CloseHandle);
    if (file.get() == INVALID_HANDLE_VALUE) throw std::runtime_error(std::string("cannot open ") + path);
    auto read_at = [&](uint64_t from, void* to, uint64_t bytes) {
        LARGE_INTEGER at;
        at.QuadPart = (LONGLONG)from;
        DWORD got = 0;
        if (!SetFilePointerEx(file.get(), at, nullptr, FILE_BEGIN) || !ReadFile(file.get(), to, (DWORD)bytes, &got, nullptr) || got != bytes)
            throw Damaged("it ends too soon");
    };
    std::vector<char> header(kHeader);
    read_at(0, header.data(), kHeader);
    if (std::memcmp(header.data(), "PKCPU002", 8)) throw Damaged("its beginning");
    std::map<std::string, Tensor> table;
    std::map<uint64_t, const Tensor*> in_file;  // the matrices, by where they are
    std::vector<std::pair<uint64_t, uint64_t>> spans;
    uint64_t end = kHeader, matrix_end = 0, small = 0, largest = 0;
    uint32_t count;
    std::memcpy(&count, header.data() + 8, 4);
    for (uint32_t i = 0; i < std::min<uint32_t>(count, (kHeader - 20) / 56); i++) {
        const char* entry = header.data() + 16 + (size_t)i * 56;
        const std::string name(entry, strnlen(entry, 40));
        Tensor& t = table[name];
        std::memcpy(&t, entry + 40, 16);
        end = std::max(end, t.from + t.bytes);
        if (is_matrix(name)) {
            t.to = matrix_end;
            matrix_end += align256(t.bytes);
            if (name.ends_with(".q")) {
                matrix_end += align256(t.bytes / 16);  // its scales come right behind it
                largest = std::max(largest, t.bytes);
            }
            spans.push_back({t.to, matrix_end});
            in_file[t.from] = &t;
        } else if (!name.ends_with(".z") && name != "vocab") small += align256(t.bytes);
    }
    WeightPrefetcher reading(path, kHeader, false, 4, end - kHeader);

    auto find = [&](const std::string& name, uint64_t bytes) -> const Tensor& {
        const auto it = table.find(name);
        if (it == table.end() || it->second.bytes != bytes) throw Damaged(name);
        return it->second;
    };
    int32_t config[11];
    read_at(find("config", sizeof config).from, config, sizeof config);
    float eps, thetas[2];
    std::memcpy(&eps, config + 10, 4);
    read_at(find("thetas", sizeof thetas).from, thetas, sizeof thetas);
    if (eps != 1e-6f || *std::min_element(config, config + 10) < 1 || *std::max_element(config, config + 10) > 1 << 20) throw Damaged("config");
    layers = config[0], hidden = config[1], heads = config[2], kv_heads = config[3], ff = config[4], vocab = config[5];
    heard_layers = config[6], width = config[7], heard_heads = config[8], middle = config[9];
    if (width != heard_heads * 96 && width != heard_heads * 160) throw std::runtime_error("no kernels for a model of this shape");

    open_card(s);
    HIP_OK(matrices.allocate(spans));
    const size_t picture = (size_t)halved(halved(kFrames)) * kBands / 4 * kChannels;  // the front end's, once it is halved twice
    x = room<bf16>((size_t)kHeard * std::max(width, hidden));
    h = room<bf16>(std::max(picture, (size_t)largest / 2));  // where a matrix is turned round, too
    g = room<bf16>(std::max(picture, (size_t)kHeard * 2 * middle));
    features = room<bf16>((size_t)kFrames * kBands);
    mel = room<float>((size_t)kFrames * kBands);
    sound = room<float>((size_t)kFrames * kHop);
    alone.self_kv = (bf16*)room<char>(text_bytes(1));
    alone.cross_kv = (bf16*)room<char>(sound_bytes(1));
    alone.places = 1;
    const size_t most_parts = (size_t)kPass * cdiv(kHeard, kKeys);  // of what a pass looks at: some for each line, in 16 rows each
    part_o = room<float>(most_parts * heads * 16 * kHead);          // which holds the kDecSplits parts of kPass rows as well
    part_ml = room<float>(most_parts * heads * 16 * 2);
    scores = room<float>((size_t)kMostScored * vocab);
    tiles = room<AttnTile>(2 * kHeard / 16);
    line_tiles = room<AttnTile>(cdiv(kMostScored, kPass) * most_parts);
    ids = room<int>(kMostTokens + 1);
    dec_meta = room<int>(4);
#ifdef __CUDACC__
    HIP_OK(hipHostMalloc(&h_meta, 4 * sizeof(int), hipHostMallocDefault));
    HIP_OK(hipHostMalloc(&h_scores, (size_t)kMostScored * vocab * sizeof(float), hipHostMallocDefault));
    HIP_OK(hipHostMalloc(&h_sound, (size_t)kFrames * kHop * sizeof(float), hipHostMallocDefault));
    HIP_OK(hipHostMalloc(&h_tiles, (size_t)(2 * kHeard / 16) * sizeof(AttnTile), hipHostMallocDefault));
#endif
    for (hipEvent_t& end : ends) HIP_OK(hipEventCreateWithFlags(&end, hipEventDisableTiming));
    HIP_OK(hipEventCreateWithFlags(&h2d_done, hipEventDisableTiming));

    reading.upload([&](uint64_t at, uint64_t) -> std::pair<char*, uint64_t> {
        at += kHeader;
        const auto next = in_file.upper_bound(at);
        if (next != in_file.begin()) {
            const Tensor& t = *std::prev(next)->second;
            if (at < t.from + t.bytes) return {matrices.at(t.to + at - t.from), t.from + t.bytes - at};
        }
        return {nullptr, next == in_file.end() ? UINT64_MAX : next->first - at};
    }, s);

    // Everything else is small and goes over in one piece.
    small += 4 * 256 * sizeof(float);
    std::vector<char> here(small);
    char* there = room<char>(small);
    size_t used = 0;
    auto both = [&](size_t bytes) {  // the same place in either
        const size_t at = used;
        used += align256(bytes);
        if (used > small) throw Damaged("a name comes twice");
        return std::pair<char*, char*>(here.data() + at, there + at);
    };
    auto floats = [&](const std::string& name, size_t n) {
        const auto [to, card] = both(n * 4);
        read_at(find(name, n * 4).from, to, n * 4);
        return (const float*)card;
    };
    auto halves = [&](const std::string& name, size_t n, bool gated = false) {
        std::vector<float> v(n);
        read_at(find(name, n * 4).from, v.data(), n * 4);
        const auto [to, card] = both(n * 2);
        for (size_t i = 0; i < n; i++) ((uint16_t*)to)[place_of((int)i, (int)n, gated)] = to_bf16_bits(v[i]);
        return (const bf16*)card;
    };
    auto turns = [&](float theta, int head) {
        const auto [to, card] = both(head / 2 * 4);
        for (int i = 0; i < head / 2; i++) ((float*)to)[i] = theta ? 1.f / std::pow(theta, (float)(2 * i) / head) : 0.f;
        return (const float*)card;
    };
    struct Packed { char* q; const float* scales; f16* s; int N, K; bool gated; };
    std::vector<Packed> packed;
    auto matrix = [&](const std::string& name, int N, int K, bool bias = false, bool gated = false) {
        Matrix m{{}, nullptr, nullptr, N, K};
        const uint64_t bytes = (uint64_t)N * K;
        const bool in_16_bits = table.count(name + ".bf16");
        if (in_16_bits) m.w = (const bf16*)matrices.at(find(name + ".bf16", bytes * 2).to);
        else {
            char* q = matrices.at(find(name + ".q", bytes).to);
            m.q8 = {(const int8_t*)q, (const f16*)(q + align256(bytes))};
            packed.push_back({q, floats(name + ".s", N), (f16*)m.q8.s, N, K, gated});
        }
        if (bias) m.bias = halves(name + ".b", N, gated && !in_16_bits);
        return m;
    };
    auto forward = [&](const std::string& name, int wide, int mid, bool bias) {
        return Forward{halves(name + ".n", wide), matrix(name + ".gu", 2 * mid, wide, bias, true), matrix(name + ".down", wide, mid, bias)};
    };
    auto look = [&](const std::string& name, int wide, int q_heads, int filed, int head, bool bias) {
        return Look{halves(name + ".n", wide), halves(name + ".qn", head), halves(name + ".kn", head),
                    matrix(name + ".in", (q_heads + 2 * filed) * head, wide), matrix(name + ".out", wide, q_heads * head, bias)};
    };
    cosines = floats("cosines", kHalf * kBins), sines = floats("sines", kHalf * kBins), filters = floats("filters", kBins * kBands);
    conv0 = floats("conv0.w", 9 * kChannels), conv0_bias = floats("conv0.b", kChannels);
    dw1 = floats("dw1.w", 9 * kChannels), dw1_bias = floats("dw1.b", kChannels), pw1 = matrix("pw1", kChannels, kChannels, true);
    dw2 = floats("dw2.w", 9 * kChannels), dw2_bias = floats("dw2.b", kChannels), pw2 = matrix("pw2", kChannels, kChannels, true);
    sub = matrix("sub", width, kBands / 8 * kChannels, true);
    turn_heard = turns(thetas[0], width / heard_heads), turn_text = turns(thetas[1], kHead), no_turn = turns(0.f, kHead);
    for (int i = 0; i < heard_layers; i++) {
        const std::string l = "A" + std::to_string(i) + ".";
        hear.push_back({forward(l + "ff1", width, middle, true), forward(l + "ff2", width, middle, true),
                        look(l + "att", width, heard_heads, heard_heads, width / heard_heads, true), halves(l + "conv.n", width),
                        floats(l + "dw.w", (size_t)kTaps * width), floats(l + "dw.b", width), matrix(l + "pw1", 2 * width, width, true, true),
                        matrix(l + "pw2", width, width, true)});
    }
    heard_norm = halves("heard.n", width), bridge = matrix("bridge", hidden, width);
    for (int i = 0; i < layers; i++) {
        const std::string l = "T" + std::to_string(i) + ".";
        write.push_back({look(l + "self", hidden, heads, kv_heads, kHead, false), look(l + "cross", hidden, heads, 0, kHead, false),
                         matrix(l + "cross.kv", 2 * heads * kHead, hidden), forward(l + "ff", hidden, ff, false)});
    }
    text_norm = halves("text.n", hidden);
    words = (const bf16*)matrices.at(find("words", (uint64_t)vocab * hidden * 2).to);
    send(there, here.data(), used);

    for (const Packed& p : packed) {
        unpack_kernel<<<cdiv(p.N * (p.K / 32), 256), 256, 0, s>>>((const unsigned*)p.q, p.scales, p.N, p.K, p.gated, (unsigned*)h, p.s);
        HIP_OK(hipMemcpyAsync(p.q, h, (size_t)p.N * p.K, hipMemcpyDeviceToDevice, s));
    }
    HIP_OK(hipStreamSynchronize(s));
}

int CtEngine::listen(Texts& to, int place, const float* samples, int n, float* out, const volatile int* drop) {
    to.heard[place] = 0;
    if (n < 2 * kHop || n > kFrames * kHop) return 0;
    const int frames = n / kHop, once = halved(frames), twice = halved(once), rows = halved(twice);
    if (h_sound && h_tiles) {
        if (h2d_pending) {
            HIP_OK(hipEventSynchronize(h2d_done));
            h2d_pending = false;
        }
        const size_t n_cut = 2 * kHeard / 16;
        for (size_t i = 0; i < n_cut; i++) h_tiles[i] = {};
        for (int q = 0; q < rows; q += 16) h_tiles[q / 16] = {q, std::min(q + 16, rows), 0, rows};
        for (int k = 0; k < rows; k += kKeys) h_tiles[kHeard / 16 + k / kKeys] = {0, kPass, k, std::min(k + kKeys, rows)};
        send(tiles, h_tiles, n_cut);
        uint32_t random = 1;
        for (int i = 0; i < n; i++) {
            random = random * 1664525 + 1013904223;
            h_sound[i] = samples[i] + (int32_t)random * (kHiss * 0x1p-31f);
        }
        send(sound, h_sound, n);
        HIP_OK(hipEventRecord(h2d_done, s));
        h2d_pending = true;
    } else {
        std::vector<AttnTile> cut(2 * kHeard / 16);
        for (int q = 0; q < rows; q += 16) cut[q / 16] = {q, std::min(q + 16, rows), 0, rows};
        for (int k = 0; k < rows; k += kKeys) cut[kHeard / 16 + k / kKeys] = {0, kPass, k, std::min(k + kKeys, rows)};
        send(tiles, cut.data(), cut.size());
        std::vector<float> with_hiss(n);  // for digital silence: the model never saw it, and without any noise it makes something up
        uint32_t random = 1;
        for (int i = 0; i < n; i++) {
            random = random * 1664525 + 1013904223;
            with_hiss[i] = samples[i] + (int32_t)random * (kHiss * 0x1p-31f);
        }
        send(sound, with_hiss.data(), n);
        HIP_OK(hipStreamSynchronize(s));  // from here on what was sent may go
    }

    features_kernel<<<frames, kBins, 0, s>>>(sound, n, cosines, sines, filters, mel);
    level_kernel<<<kBands, 256, 0, s>>>(mel, frames, features);
    halve_kernel<<<dim3(kBands / 4, twice), kChannels, 0, s>>>(FirstSeen{features, frames, conv0, conv0_bias}, once, kBands / 2, dw1, dw1_bias, h);
    store(pw1, h, twice * (kBands / 4), g, ACT_SILU);
    halve_kernel<<<dim3(kBands / 8, rows), kChannels, 0, s>>>(Seen{g, kBands / 4}, twice, kBands / 4, dw2, dw2_bias, h);
    store(pw2, h, rows * (kBands / 8), g, ACT_SILU);
    store(sub, g, rows, x);
    for (size_t i = 0; i < hear.size(); i++) {
        const Hear& l = hear[i];
        const hipEvent_t end = ends[i / kStretch % 2];
        if (drop && i % kStretch == 0) {
            HIP_OK(hipEventSynchronize(end));  // so never more than two stretches are waiting on the card when it is dropped
            if (*drop) return 0;
        }
        feed_forward(l.ff1, rows);
        look_around(l.att, rows);
        rms_norm(s, x, width, l.conv_norm, h, rows, width);
        store(l.in, h, rows, g);
        gated_conv_kernel<<<dim3(width / 256, rows), 256, 0, s>>>(g, rows, width, l.w, l.bias, h);
        add_to_x(l.out, h, rows);
        feed_forward(l.ff2, rows);
        if (drop && i % kStretch == kStretch - 1) HIP_OK(hipEventRecord(end, s));
    }
    rms_norm(s, x, width, heard_norm, h, rows, width);
    store(bridge, h, rows, x);
    const size_t one = (size_t)kHeard * heads * kHead;
    for (int i = 0; i < layers; i++) {
        bf16* k = to.cross_kv + ((size_t)i * 2 * to.places + place) * one;
        store(write[i].kv, x, rows, g);
        qk_norm_rope(s, g, write[i].cross.kn, write[i].cross.kn, k, k + to.places * one, rows, 0, no_turn, 0, heads);
    }
    if (out) {
        std::vector<uint16_t> bits((size_t)rows * hidden);
        HIP_OK(hipMemcpyAsync(bits.data(), x, bits.size() * 2, hipMemcpyDeviceToHost, s));
        HIP_OK(hipStreamSynchronize(s));
        for (size_t i = 0; i < bits.size(); i++) {
            const uint32_t wide = (uint32_t)bits[i] << 16;
            std::memcpy(out + i, &wide, 4);
        }
    }
    return to.heard[place] = rows;
}

int CtEngine::read(const int* tokens, int n, int start, int rows, float* out) {
    const int heard = alone.heard[0];
    if (!heard || rows < 1 || rows > std::min(n, kMostScored) || start < 0 || start > kMostTokens - n) return 0;
#ifdef __CUDACC__
    if (n == 1 && rows == 1) {
        if (!read1_graph) {
            CaptureGuard cap(s);
            pass(dec_meta + 1, {1, 0, 1, nullptr, nullptr, dec_meta, dec_meta + 2});
            score(0, 1, scores);
            HIP_OK(hipMemcpyAsync(h_scores, scores, (size_t)vocab * 4, hipMemcpyDeviceToHost, s));
            hipGraph_t graph = cap.finish();
            HIP_OK(hipGraphInstantiate(&read1_graph, graph, nullptr, nullptr, 0));
            (void)hipGraphDestroy(graph);
        }
        h_meta[0] = start;
        h_meta[1] = tokens[0];
        h_meta[2] = heard;
        HIP_OK(hipMemcpyAsync(dec_meta, h_meta, 3 * sizeof(int), hipMemcpyHostToDevice, s));
        HIP_OK(hipGraphLaunch(read1_graph, s));
        HIP_OK(hipStreamSynchronize(s));
        std::memcpy(out, h_scores, (size_t)vocab * 4);
        return 1;
    }
#endif
    send(ids, tokens, n);
    for (int at = 0, unscored = n - rows; at < n; at += kPass) {
        const int here = std::min(kPass, n - at), first = std::max(0, unscored - at);
        pass(ids + at, {here, start + at, cdiv(heard, kKeys), tiles + kHeard / 16, nullptr});
        if (first < here) score(first, here - first, scores + (size_t)(at + first - unscored) * vocab);
    }
    if (h_scores) {
        HIP_OK(hipMemcpyAsync(h_scores, scores, (size_t)rows * vocab * 4, hipMemcpyDeviceToHost, s));
        HIP_OK(hipStreamSynchronize(s));
        std::memcpy(out, h_scores, (size_t)rows * vocab * 4);
    } else {
        HIP_OK(hipMemcpyAsync(out, scores, (size_t)rows * vocab * 4, hipMemcpyDeviceToHost, s));
        HIP_OK(hipStreamSynchronize(s));
    }
    return rows;
}

int CtEngine::read_lines(const Next* given, int n, float* out) {
    if (n < 1 || n > kMostScored) return 0;
    std::vector<Next> all(given, given + n);
    for (const Next& row : all)
        if (row.place < 0 || row.place >= lines.places || !lines.heard[row.place] || row.at < 0 || row.at >= kMostTokens) return 0;
    std::vector<int> tokens;
    tokens.reserve(all.size());
    std::vector<Pass> passes;
    for (size_t first = 0; first < all.size(); first += kPass) {
        const Next* row = &all[first];
        Pass p{(int)std::min<size_t>(kPass, all.size() - first), 0, 0, nullptr, row};
        for (int r = 0; r < p.rows; r++) tokens.push_back(row[r].token);
        passes.push_back(p);
    }
    send(ids, tokens.data(), tokens.size());
    for (size_t i = 0; i < passes.size(); i++) {
        const int first = (int)i * kPass;
        pass(ids + first, passes[i]);
        score(0, std::min(kPass, n - first), scores + (size_t)first * vocab);
    }
    if (h_scores) {
        HIP_OK(hipMemcpyAsync(h_scores, scores, (size_t)n * vocab * 4, hipMemcpyDeviceToHost, s));
        HIP_OK(hipStreamSynchronize(s));
        std::memcpy(out, h_scores, (size_t)n * vocab * 4);
    } else {
        HIP_OK(hipMemcpyAsync(out, scores, (size_t)n * vocab * 4, hipMemcpyDeviceToHost, s));
        HIP_OK(hipStreamSynchronize(s));
    }
    return n;
}

bool CtEngine::make_room_for_lines() {
    if (lines.places) return true;
    void *text = nullptr, *sound_ = nullptr;
    if (room_on_card() < (long long)(text_bytes(kPass) + sound_bytes(kPass))) return false;
    if (hipMalloc(&text, text_bytes(kPass)) != hipSuccess || hipMalloc(&sound_, sound_bytes(kPass)) != hipSuccess) {
        (void)hipFree(text);
        return false;
    }
    lines = {kPass, (bf16*)text, (bf16*)sound_};
    return true;
}

void CtEngine::free_lines() {
    HIP_OK(hipStreamSynchronize(s));
    const Texts gone = std::exchange(lines, {});
    HIP_OK(hipFree(gone.self_kv));
    HIP_OK(hipFree(gone.cross_kv));
}

// ---- what the app calls ----

namespace {

template <class Work>
int guarded(CtEngine* e, Work work) {
    try {
        return work();
    } catch (const std::exception& x) {
        e->error = x.what();
        return -1;
    }
}

}  // namespace

extern "C" {

// Loads what cohere_pack.py wrote; *path* is UTF-8. NULL if that fails, and *err* says why: "damaged: ..." where packing it again helps.
__declspec(dllexport) CtEngine* ct_open(const char* path, char* err, int err_len) {
    auto e = std::make_unique<CtEngine>();
    try {
        e->load(path);
        return e.release();
    } catch (const std::exception& x) {
        std::snprintf(err, err_len, "%s", x.what());
        return nullptr;
    }
}

// Takes in a piece of 16 kHz sound, whose words ct_read then writes. Gives how many rows it makes of it, and those in *out*, [rows][hidden],
// unless it is NULL. None for less than two frames or more than kFrames, or once *drop is 1: nobody needs the text any more. Without *out*
// it doesn't wait for the card. -1 if the card failed: ct_error says how.
__declspec(dllexport) int ct_listen(CtEngine* e, const float* samples, int n, float* out, const volatile int* drop) {
    return guarded(e, [&] { return e->listen(e->alone, 0, samples, n, out, drop); });
}

// Reads n tokens at positions start .. start + n - 1, over whatever was read there and behind it before, and gives every token's score for
// coming next after each of the last *rows* of them: [rows][vocab]. 0 if that is more than kMostTokens or kMostScored, or there is no sound.
__declspec(dllexport) int ct_read(CtEngine* e, const int* tokens, int n, int start, int rows, float* scores) {
    return guarded(e, [&] { return e->read(tokens, n, start, rows, scores); });
}

// Several lines of a recording at once: a pass reads the next token of up to eight of them, in little more time than one takes. Each line comes
// out as it does alone, to the last bit. ct_listen and ct_read can be called in between; the lines stay as they are meanwhile.
// ct_listen for the line at *place*, 0 to 7. -2: there is no memory for lines beside the model.
__declspec(dllexport) int ct_line_listen(CtEngine* e, int place, const float* samples, int n, const volatile int* drop) {
    return guarded(e, [&] {
        if (place < 0 || place >= kPass) return 0;
        return e->make_room_for_lines() ? e->listen(e->lines, place, samples, n, nullptr, drop) : -2;
    });
}

// Reads n tokens, at most kMostScored, each {place, token, position}, those of a line in their order. Gives every token's score for coming
// next after each of them: [n][vocab]. 0 if there are more, or one is of no line or behind kMostTokens.
__declspec(dllexport) int ct_lines_read(CtEngine* e, const int* tokens, int n, float* scores) {
    return guarded(e, [&] { return e->read_lines((const Next*)tokens, n, scores); });
}

// Gives the lines' memory back, whether they have ended or not.
__declspec(dllexport) int ct_lines_free(CtEngine* e) {
    return guarded(e, [&] { return e->free_lines(), 0; });
}

__declspec(dllexport) int ct_vocabulary(CtEngine* e) { return e->vocab; }
__declspec(dllexport) const char* ct_error(CtEngine* e) { return e->error.c_str(); }
__declspec(dllexport) void ct_close(CtEngine* e) { delete e; }

}  // extern "C"
