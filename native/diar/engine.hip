// Host side of the native diarizer: Nemotron 3 Diarization's encoder, upsampler and classifier for one step.
#define ND_BUILD
#include "nd.h"
#include "nd_kernels.h"

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>

#include "../engine/stream_load.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

constexpr int kD = 512, kHeads = 8, kHeadDim = 64, kFF = 2048, kHead = 192, kUp = 8, kSpeakers = 8;
constexpr int kMaxRows = 2048;  // a step holds the speaker cache, the FIFO and one chunk: up to 541 rows live, 684 for a finished recording
constexpr float kScale = 0.125f;

using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }
int cdiv(int a, int b) { return (a + b - 1) / b; }

// The whole file from the first tensor on, read in 64 MiB pieces through one host buffer.
void read_to_device(const char* path, uint64_t start, uint64_t bytes, char* dev) {
    HANDLE f = open_to_read(path, FILE_FLAG_SEQUENTIAL_SCAN);
    if (f == INVALID_HANDLE_VALUE) throw std::runtime_error(std::string("cannot open ") + path);
    constexpr uint64_t kStep = 64ull << 20;
    std::vector<char> host((size_t)std::min(bytes, kStep));
    LARGE_INTEGER at;
    at.QuadPart = (LONGLONG)start;
    SetFilePointerEx(f, at, nullptr, FILE_BEGIN);
    for (uint64_t done = 0; done < bytes;) {
        const DWORD want = (DWORD)std::min(kStep, bytes - done);
        DWORD got = 0;
        if (!ReadFile(f, host.data(), want, &got, nullptr) || got != want) {
            CloseHandle(f);
            throw std::runtime_error("short read");
        }
        const hipError_t e = hipMemcpy(dev + done, host.data(), want, hipMemcpyHostToDevice);
        if (e != hipSuccess) {
            CloseHandle(f);
            throw std::runtime_error(std::string("hipMemcpy: ") + hipGetErrorString(e));
        }
        done += want;
    }
    CloseHandle(f);
}

}  // namespace

struct NdEngine {
    Stream s;
    std::unordered_map<std::string, bf16*> weights;  // bf16 copies of the fp32 checkpoint
    char* arena = nullptr;
    bf16* upsampler = nullptr;  // [1536][3 * 192], tap-major
    bf16* qkv_arena = nullptr;  // fused [layers][3 * kD][kD] Q/K/V weights
    float* inv_freq = nullptr;
    int layers = 0;
    struct Layer { bf16 *ln1w, *ln1b, *qkvw, *ow, *ob, *ln2w, *ln2b, *f1w, *f1b, *f2w, *f2b; };
    std::vector<Layer> L;
    std::unordered_map<std::string, std::pair<void*, size_t>> scratch;
    float *h_in = nullptr, *h_out = nullptr;  // pinned host staging on CUDA
    AttnTile* h_tiles = nullptr;
    std::unordered_map<uint64_t, hipGraphExec_t> graph_cache;
    std::unordered_map<uint64_t, int> graph_hits;
    uint64_t last_tiles_key = 0;
    std::string stats;

    bf16* w(const std::string& name) {
        auto it = weights.find(name);
        if (it == weights.end()) throw std::runtime_error("missing tensor " + name);
        return it->second;
    }

    template <class T>
    T* buf(const char* name, size_t count) {
        auto& slot = scratch[name];
        size_t bytes = count * sizeof(T);
        if (slot.second < bytes) {
            HIP_OK(hipStreamSynchronize(s));
            if (slot.first) HIP_OK(hipFree(slot.first));
            HIP_OK(hipMalloc(&slot.first, bytes));
            slot.second = bytes;
        }
        return (T*)slot.first;
    }

    void load(const char* path, const char* const* names, const uint64_t* offsets, int count);
    void forward(const float* embeds, int rows, int valid, float* logits);
};

void NdEngine::load(const char* path, const char* const* names, const uint64_t* offsets, int count) {
    const auto t0 = Clock::now();
    if (layers <= 0 || count <= 0) throw std::runtime_error("no model");
    s.open();
    if (const std::string bad = gpu_self_check(s); !bad.empty()) throw std::runtime_error("GPU self-check failed: " + bad);
    uint64_t start = UINT64_MAX;
    for (int i = 0; i < count; i++) start = std::min(start, offsets[i]);
    for (int i = 0; i < count; i++)
        if ((offsets[i] - start) % 16) throw std::runtime_error(std::string("misaligned tensor ") + names[i]);
    HANDLE f = open_to_read(path, FILE_ATTRIBUTE_NORMAL);
    if (f == INVALID_HANDLE_VALUE) throw std::runtime_error(std::string("cannot open ") + path);
    LARGE_INTEGER size;
    GetFileSizeEx(f, &size);
    CloseHandle(f);
    const uint64_t bytes = (uint64_t)size.QuadPart - start;
    char* fp32 = nullptr;
    HIP_OK(hipMalloc(&fp32, bytes));
    read_to_device(path, start, bytes, fp32);
    const double read_ms = ms_since(t0);

    // Every tensor to bf16, each in its own aligned slot of one arena; the fp32 copy is freed after.
    std::vector<uint64_t> ends(offsets, offsets + count);
    std::sort(ends.begin(), ends.end());
    auto tensor_bytes = [&](uint64_t off) {
        const auto next = std::upper_bound(ends.begin(), ends.end(), off);
        return (next == ends.end() ? (uint64_t)size.QuadPart : *next) - off;
    };
    size_t arena_bytes = 0;
    for (int i = 0; i < count; i++) arena_bytes += (tensor_bytes(offsets[i]) / 2 + 255) / 256 * 256;
    HIP_OK(hipMalloc(&arena, arena_bytes));
    char* at = arena;
    for (int i = 0; i < count; i++) {
        const size_t n = tensor_bytes(offsets[i]) / 4;
        nd_to_bf16(s, (const float*)(fp32 + (offsets[i] - start)), n, (bf16*)at);
        weights[names[i]] = (bf16*)at;
        at += (n * 2 + 255) / 256 * 256;
    }
    // The upsampler's conv as an implicit GEMM: its weight goes tap-major, straight from the fp32 copy.
    uint64_t up_off = 0;
    for (int i = 0; i < count; i++)
        if (std::string(names[i]) == "model.upsampler.conv.weight") up_off = offsets[i];
    if (!up_off) throw std::runtime_error("missing tensor model.upsampler.conv.weight");
    HIP_OK(hipMalloc(&upsampler, (size_t)kHead * kUp * 3 * kHead * 2));
    nd_conv_weight(s, (const float*)(fp32 + (up_off - start)), kHead * kUp, kHead, 3 * kHead, upsampler);
    HIP_OK(hipStreamSynchronize(s));
    HIP_OK(hipFree(fp32));

    // Fuse q_proj, k_proj, v_proj per layer into one contiguous [3*kD][kD] matrix so each layer runs 1 GEMM instead of 3.
    const size_t qkv_layer = (size_t)3 * kD * kD;
    HIP_OK(hipMalloc(&qkv_arena, (size_t)layers * qkv_layer * sizeof(bf16)));
    const std::string P = "model.audio_tower.layers.";
    for (int l = 0; l < layers; l++) {
        const std::string p = P + std::to_string(l) + ".";
        bf16* qkvw = qkv_arena + (size_t)l * qkv_layer;
        HIP_OK(hipMemcpyAsync(qkvw, w(p + "self_attn.q_proj.weight"), (size_t)kD * kD * 2, hipMemcpyDeviceToDevice, s));
        HIP_OK(hipMemcpyAsync(qkvw + (size_t)kD * kD, w(p + "self_attn.k_proj.weight"), (size_t)kD * kD * 2, hipMemcpyDeviceToDevice, s));
        HIP_OK(hipMemcpyAsync(qkvw + (size_t)2 * kD * kD, w(p + "self_attn.v_proj.weight"), (size_t)kD * kD * 2, hipMemcpyDeviceToDevice, s));
        L.push_back(Layer{w(p + "layer_norm1.weight"), w(p + "layer_norm1.bias"), qkvw,
                          w(p + "self_attn.o_proj.weight"), w(p + "self_attn.o_proj.bias"), w(p + "layer_norm2.weight"),
                          w(p + "layer_norm2.bias"), w(p + "mlp.fc1.weight"), w(p + "mlp.fc1.bias"),
                          w(p + "mlp.fc2.weight"), w(p + "mlp.fc2.bias")});
    }
    HIP_OK(hipStreamSynchronize(s));
    // transformers' default rotary frequencies for head_dim 64, theta 10000.
    std::vector<float> inv(32);
    for (int i = 0; i < 32; i++) inv[i] = 1.0f / std::pow(10000.0f, (float)(2 * i) / 64.0f);
    HIP_OK(hipMalloc(&inv_freq, 32 * 4));
    HIP_OK(hipMemcpy(inv_freq, inv.data(), 32 * 4, hipMemcpyHostToDevice));
#ifdef __CUDACC__
    // Pre-allocate max-size scratch and pinned staging so forward() can capture and replay a CUDA graph.
    buf<float>("in", (size_t)kMaxRows * kD);
    buf<bf16>("raw", (size_t)kMaxRows * kD);
    buf<bf16>("x", (size_t)kMaxRows * kD);
    buf<bf16>("h", (size_t)kMaxRows * kD);
    buf<bf16>("qkv", (size_t)kMaxRows * 3 * kD);
    buf<bf16>("at", (size_t)kMaxRows * kD);
    buf<bf16>("ff", (size_t)kMaxRows * kFF);
    buf<bf16>("up", (size_t)kMaxRows * kUp * kHead);
    buf<bf16>("dense", (size_t)kMaxRows * kUp * kHead);
    buf<bf16>("out", (size_t)kMaxRows * kUp * kSpeakers);
    buf<float>("out32", (size_t)kMaxRows * kUp * kSpeakers);
    buf<AttnTile>("tiles", cdiv(kMaxRows, 16));
    HIP_OK(hipHostMalloc(&h_in, (size_t)kMaxRows * kD * sizeof(float), hipHostMallocDefault));
    HIP_OK(hipHostMalloc(&h_out, (size_t)kMaxRows * kUp * kSpeakers * sizeof(float), hipHostMallocDefault));
    HIP_OK(hipHostMalloc(&h_tiles, (size_t)cdiv(kMaxRows, 16) * sizeof(AttnTile), hipHostMallocDefault));
#endif
    char msg[160];
    std::snprintf(msg, sizeof msg, "{\"read_ms\":%.1f,\"load_ms\":%.1f,\"weights_mib\":%.0f}", read_ms, ms_since(t0),
                  arena_bytes / 1048576.0);
    stats = msg;
}

void NdEngine::forward(const float* embeds, int rows, int valid, float* logits) {
    const auto t0 = Clock::now();
    if (rows < 1 || rows > kMaxRows || valid < 1 || valid > rows) throw std::runtime_error("step size out of range");
    const size_t in_bytes = (size_t)rows * kD * sizeof(float);
    const size_t out_bytes = (size_t)rows * kUp * kSpeakers * sizeof(float);
    auto emit_body = [&](float* in, bf16* raw, bf16* x, bf16* h, bf16* qkv, bf16* at, bf16* ff,
                         bf16* up, bf16* dense, bf16* out, float* out32, AttnTile* tiles_d, int n_tiles) {
        nd_to_bf16(s, in, (size_t)rows * kD, raw);
        const std::string A = "model.audio_tower.";
        layer_norm(s, raw, w(A + "input_layer_norm.weight"), w(A + "input_layer_norm.bias"), x, rows, kD);
        for (const Layer& Ly : L) {
            layer_norm(s, x, Ly.ln1w, Ly.ln1b, h, rows, kD);
            Epi e;
            e.out = qkv; e.ldo = 3 * kD;
            gemm(s, h, kD, Ly.qkvw, rows, 3 * kD, kD, e);
            nd_rope(s, qkv, qkv + kD, 3 * kD, rows, kHeads, inv_freq);
            AttnArgs a{qkv, 3 * kD, kHeadDim, qkv + kD, 3 * kD, kHeadDim, qkv + 2 * kD, 3 * kD, kHeadDim,
                       at, kD, kHeadDim, 1, tiles_d, n_tiles, kHeads, 0, 0, kScale};
            attention(s, a, kHeadDim);
            e = Epi{}; e.bias = Ly.ob; e.res = x; e.res_ld = kD; e.out = x; e.ldo = kD;
            gemm(s, at, kD, Ly.ow, rows, kD, kD, e);
            layer_norm(s, x, Ly.ln2w, Ly.ln2b, h, rows, kD);
            e = Epi{}; e.bias = Ly.f1b; e.act = ACT_GELU; e.out = ff; e.ldo = kFF;
            gemm(s, h, kD, Ly.f1w, rows, kFF, kD, e);
            e = Epi{}; e.bias = Ly.f2b; e.res = x; e.res_ld = kD; e.out = x; e.ldo = kD;
            gemm(s, ff, kFF, Ly.f2w, rows, kD, kFF, e);
        }
        layer_norm(s, x, w(A + "layer_norm.weight"), w(A + "layer_norm.bias"), h, rows, kD);
        bf16* proj = qkv;
        Epi e;
        e.bias = w("model.proj.bias"); e.out = proj; e.ldo = kHead;
        gemm(s, h, kD, w("model.proj.weight"), rows, kHead, kD, e);
        e = Epi{}; e.bias = w("model.upsampler.conv.bias"); e.act = ACT_RELU; e.out = up; e.ldo = kUp * kHead;
        conv1d_k3(s, proj, rows, kHead, 1, upsampler, rows, kUp * kHead, 3 * kHead, e);
        e = Epi{}; e.bias = w("classifier.dense.bias"); e.act = ACT_RELU; e.out = dense; e.ldo = kHead;
        gemm(s, up, kHead, w("classifier.dense.weight"), rows * kUp, kHead, kHead, e);
        e = Epi{}; e.bias = w("classifier.out_proj.bias"); e.out = out; e.ldo = kSpeakers;
        gemm(s, dense, kHead, w("classifier.out_proj.weight"), rows * kUp, kSpeakers, kHead, e);
        nd_to_f32(s, out, (size_t)rows * kUp * kSpeakers, out32);
    };

    float* in = buf<float>("in", (size_t)rows * kD);
    bf16* raw = buf<bf16>("raw", (size_t)rows * kD);
    bf16* x = buf<bf16>("x", (size_t)rows * kD);
    bf16* h = buf<bf16>("h", (size_t)rows * kD);
    bf16* qkv = buf<bf16>("qkv", (size_t)rows * 3 * kD);
    bf16* at = buf<bf16>("at", (size_t)rows * kD);
    bf16* ff = buf<bf16>("ff", (size_t)rows * kFF);
    bf16* up = buf<bf16>("up", (size_t)rows * kUp * kHead);
    bf16* dense = buf<bf16>("dense", (size_t)rows * kUp * kHead);
    bf16* out = buf<bf16>("out", (size_t)rows * kUp * kSpeakers);
    float* out32 = buf<float>("out32", (size_t)rows * kUp * kSpeakers);
    AttnTile* tiles_d = buf<AttnTile>("tiles", cdiv(rows, 16));

#ifdef __CUDACC__
    if (h_in && h_out && h_tiles) {
        const uint64_t gkey = ((uint64_t)rows << 16) | (uint64_t)valid;
        const int n_tiles = cdiv(rows, 16);
        auto sync_tiles = [&]() {
            if (last_tiles_key == gkey) return;
            for (int i = 0; i < n_tiles; i++) {
                const int r = i * 16;
                h_tiles[i] = {r, std::min(r + 16, rows), 0, valid};
            }
            HIP_OK(hipMemcpyAsync(tiles_d, h_tiles, (size_t)n_tiles * sizeof(AttnTile), hipMemcpyHostToDevice, s));
            last_tiles_key = gkey;
        };
        auto it = graph_cache.find(gkey);
        if (it == graph_cache.end() && ++graph_hits[gkey] >= 2 && graph_cache.size() < 64) {
            sync_tiles();
            HIP_OK(hipStreamSynchronize(s));
            hipGraph_t graph = nullptr;
            hipGraphExec_t exec = nullptr;
            HIP_OK(hipStreamBeginCapture(s, hipStreamCaptureModeThreadLocal));
            HIP_OK(hipMemcpyAsync(in, h_in, in_bytes, hipMemcpyHostToDevice, s));
            emit_body(in, raw, x, h, qkv, at, ff, up, dense, out, out32, tiles_d, n_tiles);
            HIP_OK(hipMemcpyAsync(h_out, out32, out_bytes, hipMemcpyDeviceToHost, s));
            HIP_OK(hipStreamEndCapture(s, &graph));
            HIP_OK(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
            (void)hipGraphDestroy(graph);
            it = graph_cache.emplace(gkey, exec).first;
        }
        std::memcpy(h_in, embeds, in_bytes);
        sync_tiles();
        if (it != graph_cache.end()) {
            HIP_OK(hipGraphLaunch(it->second, s));
        } else {
            HIP_OK(hipMemcpyAsync(in, h_in, in_bytes, hipMemcpyHostToDevice, s));
            emit_body(in, raw, x, h, qkv, at, ff, up, dense, out, out32, tiles_d, n_tiles);
            HIP_OK(hipMemcpyAsync(h_out, out32, out_bytes, hipMemcpyDeviceToHost, s));
        }
        HIP_OK(hipStreamSynchronize(s));
        std::memcpy(logits, h_out, out_bytes);
        char msg[96];
        std::snprintf(msg, sizeof msg, "{\"forward_ms\":%.2f,\"rows\":%d,\"valid\":%d}", ms_since(t0), rows, valid);
        stats = msg;
        return;
    }
#endif
    std::vector<AttnTile> tiles;
    for (int r = 0; r < rows; r += 16) tiles.push_back({r, std::min(r + 16, rows), 0, valid});
    HIP_OK(hipMemcpyAsync(tiles_d, tiles.data(), tiles.size() * sizeof(AttnTile), hipMemcpyHostToDevice, s));
    HIP_OK(hipMemcpyAsync(in, embeds, in_bytes, hipMemcpyHostToDevice, s));
    emit_body(in, raw, x, h, qkv, at, ff, up, dense, out, out32, tiles_d, (int)tiles.size());
    HIP_OK(hipMemcpyAsync(logits, out32, out_bytes, hipMemcpyDeviceToHost, s));
    HIP_OK(hipStreamSynchronize(s));
    char msg[96];
    std::snprintf(msg, sizeof msg, "{\"forward_ms\":%.2f,\"rows\":%d,\"valid\":%d}", ms_since(t0), rows, valid);
    stats = msg;
}

extern "C" {

ND_API NdEngine* nd_load(const char* path, const char* const* names, const uint64_t* offsets, int count, int layers,
                         char* err, int err_len) {
    auto* e = new NdEngine();
    try {
        e->layers = layers;
        e->load(path, names, offsets, count);
        return e;
    } catch (const std::exception& x) {
        if (err && err_len > 0) std::snprintf(err, err_len, "%s", x.what());
        nd_free(e);
        return nullptr;
    }
}

ND_API int nd_forward(NdEngine* e, const float* embeds, int rows, int valid, float* logits, char* err, int err_len) {
    try {
        e->forward(embeds, rows, valid, logits);
        return 0;
    } catch (const std::exception& x) {
        if (err && err_len > 0) std::snprintf(err, err_len, "%s", x.what());
        return -1;
    }
}

ND_API const char* nd_stats(NdEngine* e) { return e->stats.c_str(); }

ND_API void nd_free(NdEngine* e) {
    if (!e) return;
    if (e->s) (void)hipStreamSynchronize(e->s);
    for (auto& kv : e->graph_cache) (void)hipGraphExecDestroy(kv.second);
    e->graph_cache.clear();
    for (auto& kv : e->scratch) (void)hipFree(kv.second.first);
    for (void* p : {(void*)e->arena, (void*)e->qkv_arena, (void*)e->upsampler, (void*)e->inv_freq}) if (p) (void)hipFree(p);
    if (e->h_in) (void)hipHostFree(e->h_in);
    if (e->h_out) (void)hipHostFree(e->h_out);
    if (e->h_tiles) (void)hipHostFree(e->h_tiles);
    delete e;
}

}  // extern "C"
