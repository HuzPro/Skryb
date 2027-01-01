// Whisper Large v3 Turbo on the card, as the Urdu model is one (Whisper-Hindi2Hinglish-Apex): sound features in, the score of every token
// out. crates/urdu makes the features and picks the tokens, for the card as for the processor. The weights are in bf16 in the download, so
// they come from there and nothing is packed.
#include "kernels.h"

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>

#include "stream_load.h"

#include <algorithm>
#include <climits>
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

constexpr int kWidth = 1280, kHeads = 20, kHead = 64, kWide = 5120;
constexpr int kBands = 128;
constexpr int kFrames = 3000, kHeard = 1500;  // of 30 s of sound: its features, and the rows the encoder makes of them
constexpr int kMostTokens = 448;              // the prompt's included
constexpr int kPass = 8;                      // tokens read at once: the most the kernels for a few rows take
constexpr int kKeys = 128;                    // rows of sound one wave looks through; more are split among several
constexpr int kParts = (kHeard + kKeys - 1) / kKeys;

__device__ __forceinline__ float f(bf16 x) { return (float)x; }
__device__ __forceinline__ bf16 b(float x) { return (bf16)x; }

// A row per block. x takes in what the last step *made* and goes to the next one normed. It adds up in fp32, as on the processor. With *begin*
// x starts from there.
__global__ __launch_bounds__(256) void take_in_kernel(const bf16* __restrict__ begin, float* __restrict__ x, const bf16* __restrict__ made,
                                                      const bf16* __restrict__ w, const bf16* __restrict__ bias, bf16* __restrict__ out) {
    constexpr int kEach = kWidth / 256;
    __shared__ float red[8];
    const size_t row = (size_t)blockIdx.x * kWidth;
    auto sum = [&](float v) {
        for (int m = 16; m; m >>= 1) v += __shfl_xor(v, m, 32);
        __syncthreads();
        if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
        __syncthreads();
        float total = 0.f;
        #pragma unroll
        for (int i = 0; i < 8; i++) total += red[i];
        return total;
    };
    float v[kEach], s = 0.f;
    #pragma unroll
    for (int i = 0; i < kEach; i++) {
        const size_t at = row + threadIdx.x * kEach + i;
        x[at] = v[i] = (begin ? f(begin[at]) : x[at]) + f(made[at]);
        s += v[i];
    }
    const float mean = sum(s) / kWidth;
    s = 0.f;
    #pragma unroll
    for (int i = 0; i < kEach; i++) s = fmaf(v[i] - mean, v[i] - mean, s);
    const float scale = rsqrtf(sum(s) / kWidth + 1e-5f);
    #pragma unroll
    for (int i = 0; i < kEach; i++) {
        const int c = threadIdx.x * kEach + i;
        out[row + c] = b((v[i] - mean) * scale * f(w[c]) + f(bias[c]));
    }
}

// A convolution's weights, [N][C][3] in the file, as conv1d_k3 reads them: [N][3][C].
__global__ void turn_kernel(const bf16* __restrict__ in, int N, int C, bf16* __restrict__ out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N * C * 3) return;
    const int n = i / (3 * C), k = i - n * 3 * C, tap = k / C;
    out[i] = in[((size_t)n * C + k - tap * C) * 3 + tap];
}

// ---- the host's side ----

int cdiv(int a, int c) { return (a + c - 1) / c; }

struct Matrix { const bf16 *w, *bias; };
struct Norm { const bf16 *w, *bias; };
struct Look { Norm norm; Matrix q, k, v, out; };
struct Forward { Norm norm; Matrix wide, back; };
struct Hear { Look self; Forward ff; };
struct Write { Look self, cross; Forward ff; };

// Memory on the card that goes when this does, once the card is done with it.
class Room {
   public:
    explicit Room(const Stream& stream) : s(stream) {}
    Room(const Room&) = delete;
    ~Room() {
        if (s) (void)hipStreamSynchronize(s);
        for (void* p : all) (void)hipFree(p);
    }
    template <class T>
    T* of(size_t count) {
        void* p = nullptr;
        HIP_OK(hipMalloc(&p, count * sizeof(T)));
        all.push_back(p);
        return (T*)p;
    }
    template <class T>
    T* with(const std::vector<T>& here) {
        T* p = of<T>(here.size());
        HIP_OK(hipMemcpyAsync(p, here.data(), here.size() * sizeof(T), hipMemcpyHostToDevice, s));
        HIP_OK(hipStreamSynchronize(s));
        return p;
    }

   private:
    const Stream& s;
    std::vector<void*> all;
};

void take_in(hipStream_t s, const bf16* begin, float* x, const bf16* made, const Norm& n, bf16* out, int rows) {
    take_in_kernel<<<rows, 256, 0, s>>>(begin, x, made, n.w, n.bias, out);
}
const bf16* turned(hipStream_t s, Room& room, const bf16* in, int N, int C) {
    bf16* out = room.of<bf16>((size_t)N * C * 3);
    turn_kernel<<<cdiv(N * C * 3, 256), 256, 0, s>>>(in, N, C, out);
    return out;
}
// The tiles for a few rows that look at all there was of the sound.
std::vector<AttnTile> parts_of(int rows, int heard) {
    std::vector<AttnTile> cut;
    for (int k = 0; k < heard; k += kKeys) cut.push_back({0, rows, k, std::min(k + kKeys, heard)});
    return cut;
}

// What only this engine asks of the card, on small random numbers against the processor; the rest is in gpu_self_check.
// Empty when it is right.
std::string check(const Stream& s) {
    Room room(s);
    uint32_t seed = 1;
    struct Numbers { std::vector<uint16_t> bits; std::vector<double> is; };
    auto numbers = [&](size_t n) {
        Numbers v{std::vector<uint16_t>(n), std::vector<double>(n)};
        for (size_t i = 0; i < n; i++) {
            seed = seed * 1664525 + 1013904223;
            v.bits[i] = to_bf16_bits((float)(int32_t)seed * 0x1p-31f);
            const uint32_t wide = (uint32_t)v.bits[i] << 16;
            float is;
            std::memcpy(&is, &wide, 4);
            v.is[i] = is;
        }
        return v;
    };
    auto there = [&](const Numbers& v) { return (const bf16*)room.with(v.bits); };
    std::string failed;
    auto expect = [&](const char* what, const bf16* got, const std::vector<double>& wanted) {
        std::vector<uint16_t> bits(wanted.size());
        HIP_OK(hipMemcpyAsync(bits.data(), got, bits.size() * 2, hipMemcpyDeviceToHost, s));
        HIP_OK(hipStreamSynchronize(s));
        double off = 0, largest = 1e-30;
        for (size_t i = 0; i < bits.size(); i++) {
            const uint32_t wide = (uint32_t)bits[i] << 16;
            float is;
            std::memcpy(&is, &wide, 4);
            off = std::max(off, std::isfinite(is) ? std::fabs(is - wanted[i]) : 1e30);
            largest = std::max(largest, std::fabs(wanted[i]));
        }
        if (off > 0.02 * largest) failed += std::string(failed.empty() ? "" : ", ") + what + " off by " + std::to_string(off / largest);
    };

    {
        const int rows = 3;
        const Numbers begin = numbers(rows * kWidth), one = numbers(rows * kWidth), two = numbers(rows * kWidth);
        const Numbers w = numbers(kWidth), bias = numbers(kWidth);
        float* x = room.of<float>(rows * kWidth);
        bf16* out = room.of<bf16>(rows * kWidth);
        const Norm norm{there(w), there(bias)};
        take_in(s, there(begin), x, there(one), norm, out, rows);
        take_in(s, nullptr, x, there(two), norm, out, rows);
        std::vector<double> wanted(rows * kWidth);
        for (int r = 0; r < rows; r++) {
            auto at = [&](int c) { return begin.is[r * kWidth + c] + one.is[r * kWidth + c] + two.is[r * kWidth + c]; };
            double mean = 0, spread = 0;
            for (int c = 0; c < kWidth; c++) mean += at(c) / kWidth;
            for (int c = 0; c < kWidth; c++) spread += (at(c) - mean) * (at(c) - mean) / kWidth;
            for (int c = 0; c < kWidth; c++) wanted[r * kWidth + c] = (at(c) - mean) / std::sqrt(spread + 1e-5) * w.is[c] + bias.is[c];
        }
        expect("norm", out, wanted);
    }
    {
        const int from = 1037, C = 32, N = 40, rows = cdiv(from, 2);
        const Numbers in = numbers((size_t)from * C), w = numbers((size_t)N * C * 3), bias = numbers(N);
        Epi e;
        e.bias = there(bias);
        e.act = ACT_GELU;
        e.out = room.of<bf16>((size_t)rows * N);
        e.ldo = N;
        conv1d_k3(s, there(in), from, C, 2, turned(s, room, there(w), N, C), rows, N, 3 * C, e);
        std::vector<double> wanted((size_t)rows * N);
        for (int r = 0; r < rows; r++)
            for (int n = 0; n < N; n++) {
                double v = bias.is[n];
                for (int tap = 0; tap < 3; tap++) {
                    const int t = 2 * r - 1 + tap;
                    if (t < 0 || t >= from) continue;
                    for (int c = 0; c < C; c++) v += in.is[(size_t)t * C + c] * w.is[((size_t)n * C + c) * 3 + tap];
                }
                wanted[(size_t)r * N + n] = 0.5 * v * (1 + std::erf(v / std::sqrt(2.0)));
            }
        expect("convolution", e.out, wanted);
    }
    for (const int rows : {1, 4}) {
        const int heads = 2, keys = 300, across = heads * kHead;
        const Numbers q = numbers(rows * across), k = numbers(keys * across), v = numbers(keys * across);
        const std::vector<AttnTile> cut = parts_of(rows, keys);
        AttnArgs a{there(q), across, kHead, there(k), across, kHead, there(v), across, kHead, room.of<bf16>(rows * across), across, kHead, 1,
                   room.with(cut), (int)cut.size(), heads, 0, 0, 0.125f};
        a.part_o = room.of<float>(cut.size() * heads * 16 * kHead);
        a.part_ml = room.of<float>(cut.size() * heads * 16 * 2);
        attention(s, a, kHead);
        attention_combine(s, a, rows, (int)cut.size(), kHead);
        std::vector<double> wanted(rows * across);
        for (int r = 0; r < rows; r++)
            for (int h = 0; h < heads; h++) {
                std::vector<double> p(keys);
                double sum = 0;
                for (int j = 0; j < keys; j++) {
                    for (int d = h * kHead; d < (h + 1) * kHead; d++) p[j] += q.is[r * across + d] * k.is[j * across + d] * 0.125;
                    sum += p[j] = std::exp(p[j]);
                }
                for (int d = h * kHead; d < (h + 1) * kHead; d++)
                    for (int j = 0; j < keys; j++) wanted[r * across + d] += p[j] / sum * v.is[j * across + d];
            }
        expect("attention in parts", a.o, wanted);
    }
    return failed;
}

}  // namespace

struct WhEngine {
    Stream s;
    WeightBlocks weights;
    Room room{s};
    int vocab = 0;
    bool has_heard = false;
    std::vector<Hear> hear;
    std::vector<Write> write;
    Matrix conv1, conv2;
    Norm heard_norm, text_norm;
    const bf16 *heard_places, *text_places, *words;

    // x: what runs through the layers, a row per place in time or per token. made: what a step adds to it. h: x as the next step gets it.
    float* x;
    bf16 *made, *h, *q, *k, *v, *wide, *sound;
    bf16 *text_kv, *sound_kv;  // [layer][keys, then values][row][width]
    float *part_o, *part_ml, *scores;
    int* ids;
    const AttnTile *hear_tiles, *text_tiles, *sound_tiles;  // the last two for 1 row, then for 2 and so on up to kPass
    std::string error;

    void load(const char* path, const char* const* names, const uint64_t* spans, int count, int hear_layers, int write_layers, int words_known);
    void listen(const float* mel);
    void read(const int* tokens, int n, int start, float* out);

   private:
    void store(const Matrix& m, const bf16* a, int K, int rows, int N, bf16* out, int act = ACT_NONE) {
        Epi e;
        e.bias = m.bias;
        e.act = act;
        e.out = out;
        e.ldo = N;
        gemm(s, a, K, m.w, rows, N, K, e);
    }
    void normed(const Norm& n, int rows, const bf16* begin = nullptr) { take_in(s, begin, x, made, n, h, rows); }
    void forward(const Forward& l, int rows) {
        normed(l.norm, rows);
        store(l.wide, h, kWidth, rows, kWide, wide, ACT_GELU);
        store(l.back, wide, kWide, rows, kWidth, made);
    }
    static AttnArgs look(const bf16* q, const bf16* k, const bf16* v, bf16* out, const AttnTile* tiles, int n_tiles) {
        return {q, kWidth, kHead, k, kWidth, kHead, v, kWidth, kHead, out, kWidth, kHead, 1, tiles, n_tiles, kHeads, 0, 0, 0.125f};
    }
};

// spans: where each tensor begins in the file, and where it ends.
void WhEngine::load(const char* path, const char* const* names, const uint64_t* spans, int count, int hear_layers, int write_layers,
                    int words_known) {
    std::map<std::string, std::pair<uint64_t, uint64_t>> table;
    std::vector<std::pair<uint64_t, uint64_t>> in_file;
    uint64_t first = UINT64_MAX, end = 0;
    for (int i = 0; i < count; i++) {
        const std::pair<uint64_t, uint64_t> span{spans[2 * i], spans[2 * i + 1]};
        table[names[i]] = span;
        in_file.push_back(span);
        first = std::min(first, span.first);
        end = std::max(end, span.second);
    }
    for (const auto& span : in_file)
        if ((span.first - first) % 16) throw std::runtime_error("the model's numbers don't lie where the card can read them");
    // Reading begins before the card is even looked for: that takes a while, too.
    WeightPrefetcher reading(path, first, false, 4, end - first);

    open_card(s);
    if (const std::string bad = check(s); !bad.empty()) throw std::runtime_error("GPU self-check failed: " + bad);
    vocab = words_known;
    HIP_OK(weights.allocate(in_file));
    auto find = [&](const std::string& name, uint64_t n) {
        const auto it = table.find(name);
        if (it == table.end() || it->second.second - it->second.first != n * 2) throw std::runtime_error("no kernels for a model with this " + name);
        return (const bf16*)weights.at(it->second.first);
    };
    auto matrix = [&](const std::string& name, int N, int K, bool bias = true) {
        return Matrix{find(name + ".weight", (uint64_t)N * K), bias ? find(name + ".bias", N) : nullptr};
    };
    auto norm = [&](const std::string& name) { return Norm{find(name + ".weight", kWidth), find(name + ".bias", kWidth)}; };
    auto look_of = [&](const std::string& norm_name, const std::string& name) {
        return Look{norm(norm_name), matrix(name + ".q_proj", kWidth, kWidth), matrix(name + ".k_proj", kWidth, kWidth, false),
                    matrix(name + ".v_proj", kWidth, kWidth), matrix(name + ".out_proj", kWidth, kWidth)};
    };
    auto forward_of = [&](const std::string& l) {
        return Forward{norm(l + "final_layer_norm"), matrix(l + "fc1", kWide, kWidth), matrix(l + "fc2", kWidth, kWide)};
    };
    const std::string hearing = "model.encoder.", writing = "model.decoder.";
    for (int i = 0; i < hear_layers; i++) {
        const std::string l = hearing + "layers." + std::to_string(i) + ".";
        hear.push_back({look_of(l + "self_attn_layer_norm", l + "self_attn"), forward_of(l)});
    }
    for (int i = 0; i < write_layers; i++) {
        const std::string l = writing + "layers." + std::to_string(i) + ".";
        write.push_back({look_of(l + "self_attn_layer_norm", l + "self_attn"), look_of(l + "encoder_attn_layer_norm", l + "encoder_attn"),
                         forward_of(l)});
    }
    conv1 = matrix(hearing + "conv1", kWidth, 3 * kBands), conv2 = matrix(hearing + "conv2", kWidth, 3 * kWidth);
    heard_places = find(hearing + "embed_positions.weight", kHeard * kWidth), heard_norm = norm(hearing + "layer_norm");
    text_places = find(writing + "embed_positions.weight", kMostTokens * kWidth), text_norm = norm(writing + "layer_norm");
    words = find(writing + "embed_tokens.weight", (uint64_t)vocab * kWidth);

    const size_t rows = (size_t)kHeard * kWidth;
    x = room.of<float>(rows);
    for (bf16** p : {&made, &h, &q, &k, &v}) *p = room.of<bf16>(rows);
    wide = room.of<bf16>((size_t)kHeard * kWide);  // and what the first convolution makes, which is smaller
    sound = room.of<bf16>((size_t)kFrames * kBands);
    text_kv = room.of<bf16>(write.size() * 2 * kMostTokens * kWidth);
    sound_kv = room.of<bf16>(write.size() * 2 * rows);
    part_o = room.of<float>((size_t)kParts * kHeads * 16 * kHead);
    part_ml = room.of<float>((size_t)kParts * kHeads * 16 * 2);
    scores = room.of<float>(vocab);
    ids = room.of<int>(kPass);
    std::vector<AttnTile> all_around, back, at_sound;
    for (int r = 0; r < kHeard; r += 16) all_around.push_back({r, std::min(r + 16, kHeard), 0, kHeard});
    for (int n = 1; n <= kPass; n++) {
        back.push_back({0, n, 0, INT_MAX});
        for (const AttnTile& t : parts_of(n, kHeard)) at_sound.push_back(t);
    }
    hear_tiles = room.with(all_around), text_tiles = room.with(back), sound_tiles = room.with(at_sound);

    reading.upload([&](uint64_t from, uint64_t) { return weights.place(first + from); }, s);
    conv1.w = turned(s, room, conv1.w, kWidth, kBands);
    conv2.w = turned(s, room, conv2.w, kWidth, kWidth);
    HIP_OK(hipStreamSynchronize(s));
}

// mel: [kBands][kFrames].
void WhEngine::listen(const float* mel) {
    has_heard = false;
    std::vector<uint16_t> turned_mel((size_t)kFrames * kBands);
    for (int t = 0; t < kFrames; t++)
        for (int i = 0; i < kBands; i++) turned_mel[(size_t)t * kBands + i] = to_bf16_bits(mel[(size_t)i * kFrames + t]);
    HIP_OK(hipMemcpyAsync(sound, turned_mel.data(), turned_mel.size() * 2, hipMemcpyHostToDevice, s));
    Epi e;
    e.bias = conv1.bias;
    e.act = ACT_GELU;
    e.out = wide;
    e.ldo = kWidth;
    conv1d_k3(s, sound, kFrames, kBands, 1, conv1.w, kFrames, kWidth, 3 * kBands, e);
    e.bias = conv2.bias;
    e.out = made;
    conv1d_k3(s, wide, kFrames, kWidth, 2, conv2.w, kHeard, kWidth, 3 * kWidth, e);
    for (const Hear& l : hear) {
        normed(l.self.norm, kHeard, &l == hear.data() ? heard_places : nullptr);
        store(l.self.q, h, kWidth, kHeard, kWidth, q);
        store(l.self.k, h, kWidth, kHeard, kWidth, k);
        store(l.self.v, h, kWidth, kHeard, kWidth, v);
        attention(s, look(q, k, v, h, hear_tiles, cdiv(kHeard, 16)), kHead);
        store(l.self.out, h, kWidth, kHeard, kWidth, made);
        forward(l.ff, kHeard);
    }
    normed(heard_norm, kHeard);
    for (size_t i = 0; i < write.size(); i++) {
        bf16* keys = sound_kv + i * 2 * kHeard * kWidth;
        store(write[i].cross.k, h, kWidth, kHeard, kWidth, keys);
        store(write[i].cross.v, h, kWidth, kHeard, kWidth, keys + (size_t)kHeard * kWidth);
    }
    HIP_OK(hipStreamSynchronize(s));
    has_heard = true;
}

void WhEngine::read(const int* tokens, int n, int start, float* out) {
    if (!has_heard) throw std::runtime_error("there is no sound to write down");
    if (n < 1 || n > kPass || start < 0 || start > kMostTokens - n) throw std::runtime_error("no room for these tokens");
    for (int i = 0; i < n; i++)
        if (tokens[i] < 0 || tokens[i] >= vocab) throw std::runtime_error("a token the model doesn't know");
    HIP_OK(hipMemcpyAsync(ids, tokens, n * sizeof(int), hipMemcpyHostToDevice, s));
    embed(s, ids, words, nullptr, 0, made, n, kWidth);
    for (size_t i = 0; i < write.size(); i++) {
        const Write& l = write[i];
        bf16 *keys = text_kv + i * 2 * kMostTokens * kWidth, *values = keys + (size_t)kMostTokens * kWidth;
        normed(l.self.norm, n, i ? nullptr : text_places + (size_t)start * kWidth);
        store(l.self.q, h, kWidth, n, kWidth, q);
        store(l.self.k, h, kWidth, n, kWidth, keys + (size_t)start * kWidth);
        store(l.self.v, h, kWidth, n, kWidth, values + (size_t)start * kWidth);
        AttnArgs a = look(q, keys, values, h, text_tiles + n - 1, 1);
        a.causal = 1;
        a.pos_off = start;
        attention(s, a, kHead);
        store(l.self.out, h, kWidth, n, kWidth, made);

        normed(l.cross.norm, n);
        store(l.cross.q, h, kWidth, n, kWidth, q);
        const bf16* heard = sound_kv + i * 2 * kHeard * kWidth;
        a = look(q, heard, heard + (size_t)kHeard * kWidth, h, sound_tiles + (n - 1) * kParts, kParts);
        a.part_o = part_o;
        a.part_ml = part_ml;
        attention(s, a, kHead);
        attention_combine(s, a, n, kParts, kHead);
        store(l.cross.out, h, kWidth, n, kWidth, made);
        forward(l.ff, n);
    }
    normed(text_norm, n);
    gemm_f32(s, h + (size_t)(n - 1) * kWidth, kWidth, words, 1, vocab, kWidth, scores);
    HIP_OK(hipMemcpyAsync(out, scores, (size_t)vocab * 4, hipMemcpyDeviceToHost, s));
    HIP_OK(hipStreamSynchronize(s));
}

// ---- what the app calls ----

namespace {

template <class Work>
int guarded(WhEngine* e, Work work) {
    try {
        work();
        return 0;
    } catch (const std::exception& x) {
        e->error = x.what();
        return -1;
    }
}

}  // namespace

extern "C" {

// Loads a model.safetensors, whose tensors are all in bf16; *path* is UTF-8. names[i] is a tensor's name, spans[2 i] the place in the file of
// its first byte and spans[2 i + 1] the one behind its last. NULL if that fails, and *err* says why.
__declspec(dllexport) WhEngine* wh_open(const char* path, const char* const* names, const uint64_t* spans, int count, int hear_layers,
                                        int write_layers, int vocab, char* err, int err_len) {
    auto e = std::make_unique<WhEngine>();
    try {
        e->load(path, names, spans, count, hear_layers, write_layers, vocab);
        return e.release();
    } catch (const std::exception& x) {
        std::snprintf(err, err_len, "%s", x.what());
        return nullptr;
    }
}

// Takes in the features of 30 s of sound, [128][3000], whose words wh_read then writes. 0, or -1 if the card failed: wh_error says how.
__declspec(dllexport) int wh_listen(WhEngine* e, const float* mel) {
    return guarded(e, [&] { e->listen(mel); });
}

// Reads n tokens, at most 8, at positions start .. start + n - 1, over whatever was read there and behind it before, and gives every token's
// score for coming next after the last of them: [vocab]. 0, or -1.
__declspec(dllexport) int wh_read(WhEngine* e, const int* tokens, int n, int start, float* scores) {
    return guarded(e, [&] { e->read(tokens, n, start, scores); });
}

__declspec(dllexport) const char* wh_error(WhEngine* e) { return e->error.c_str(); }
__declspec(dllexport) void wh_close(WhEngine* e) { delete e; }

}  // extern "C"
