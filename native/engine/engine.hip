// Host side: loads qasr.bin straight into VRAM and runs audio -> text.
#define QASR_BUILD
#include "qasr.h"
#include "kernels.h"

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <dxgi1_4.h>
#pragma comment(lib, "dxgi.lib")

#include "stream_load.h"

#include <algorithm>
#include <bit>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#define HIP_OK(x)                                                                              \
    do {                                                                                       \
        hipError_t e_ = (x);                                                                   \
        if (e_ != hipSuccess) throw std::runtime_error(std::string(#x) + ": " + hipGetErrorString(e_)); \
    } while (0)

namespace {

constexpr uint64_t kHeader = 65536;
constexpr int kChunkBatch = 32;  // conv stem chunks per pass: bounds its scratch to ~130 MB
constexpr int kMaxRows = 8;       // decode / verify rows per step (the GEMV path)
constexpr int kSplitKeys = 64;    // keys per split in decode attention
constexpr int kMaxSplits = 512;   // 32768 positions
constexpr int kPrefillRows = 2048;  // prefill runs in row chunks: scratch stays flat for any length
constexpr size_t kKvKeepBytes = 512ull << 20;  // a cache grown past this is freed after the call
constexpr double kSureOfNobody = 0.99;  // SURE_OF_NOBODY in qwen3_asr_prompt.py, which says what it is for
constexpr int kLineRoom = 832;    // positions in the cache of one of several lines: 95 MB for Qwen3-ASR
constexpr int kLineOwn = 632;     // of them for the line itself: 351 for 27 s of sound, and up to 10 a second for the words

using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }
int cdiv(int a, int b) { return (a + b - 1) / b; }

// Whether Windows lets Skryb use that much more of the card's memory now. Beyond its share, Windows moves some of it to the
// PC's own memory, where the card reads it six times slower. HIP and CUDA know nothing of the other programs on the card.
bool card_has_room_for(size_t bytes) {
    hipDeviceProp_t card{};
    LUID id;
    IDXGIFactory4* factory = nullptr;
    IDXGIAdapter3* adapter = nullptr;
    DXGI_QUERY_VIDEO_MEMORY_INFO share{};
    if (hipGetDeviceProperties(&card, 0) != hipSuccess) return false;
    std::memcpy(&id, card.luid, sizeof id);
    const bool known = SUCCEEDED(CreateDXGIFactory1(IID_PPV_ARGS(&factory))) &&
                       SUCCEEDED(factory->EnumAdapterByLuid(id, IID_PPV_ARGS(&adapter))) &&
                       SUCCEEDED(adapter->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &share));
    if (adapter) adapter->Release();
    if (factory) factory->Release();
    return known && share.CurrentUsage + bytes <= share.Budget;
}

struct Entry { uint64_t off, bytes; uint32_t host; };

// The model's shape, from the pack's "config" entry. A pack without one is Qwen3-ASR-1.7B, as every pack
// was before Jais-ASR. Heads are 64 wide in the encoder and 128 in the decoder.
struct Cfg {
    int enc_layers = 24, enc_d = 1024, enc_heads = 16, enc_ffn = 4096, enc_out = 2048;
    int dec_layers = 28, dec_d = 2048, q_heads = 16, kv_heads = 8, dec_ffn = 6144, vocab = 151936;
    int eos1 = 151643, eos2 = 151645;
    int qk_norm = 1;      // per-head RMSNorm on queries and keys before rope
    int norm_groups = 1;  // the decoder's RMSNorms normalise this many slices of a row on their own
    int adapter = 0;      // LayerNorm, Linear, GELU, Linear from enc_out to dec_d after the audio tower
    int q4 = 0;           // decoder matrices, token embeddings and head packed in 4 bits; no draft
    int q8 = 0;           // decoder matrices and embed packed in 8 bits (group-32 int8 + fp16 scale)
    float rope_theta = 1000000.f;
    int qkv_w() const { return (q_heads + 2 * kv_heads) * 128; }
    int q_w() const { return q_heads * 128; }
    int kv_w() const { return kv_heads * 128; }
};
constexpr int kCfgInts = 18;

// Whisper / transformers mel_filter_bank(201 bins, 128 mels, 0-8000 Hz, slaney scale and norm), as [201][128].
std::vector<float> mel_filters() {
    const double logstep = 27.0 / std::log(6.4);
    auto to_mel = [&](double hz) { return hz >= 1000.0 ? 15.0 + std::log(hz / 1000.0) * logstep : 3.0 * hz / 200.0; };
    auto to_hz = [&](double mel) { return mel >= 15.0 ? 1000.0 * std::exp((mel - 15.0) / logstep) : 200.0 * mel / 3.0; };
    const int nf = 201, nm = 128;
    std::vector<double> ff(nm + 2);
    const double lo = to_mel(0.0), hi = to_mel(8000.0);
    for (int i = 0; i < nm + 2; i++) ff[i] = to_hz(lo + (hi - lo) * i / (nm + 1));
    std::vector<float> out(nf * nm);
    for (int k = 0; k < nf; k++) {
        const double fft = 8000.0 * k / (nf - 1);
        for (int j = 0; j < nm; j++) {
            const double down = (fft - ff[j]) / (ff[j + 1] - ff[j]);
            const double up = (ff[j + 2] - fft) / (ff[j + 2] - ff[j + 1]);
            const double w = std::max(0.0, std::min(down, up)) * 2.0 / (ff[j + 2] - ff[j]);
            out[k * nm + j] = (float)w;
        }
    }
    return out;
}

// cos[400], sin[400] of 2*pi*i/400, then the periodic Hann window.
std::vector<float> dft_tables() {
    std::vector<float> t(1200);
    const double pi = 3.14159265358979323846;
    for (int i = 0; i < 400; i++) {
        t[i] = (float)std::cos(2 * pi * i / 400);
        t[400 + i] = (float)std::sin(2 * pi * i / 400);
        t[800 + i] = (float)(0.5 - 0.5 * std::cos(2 * pi * i / 400));
    }
    return t;
}

uint16_t to_bf16_bits(float v) {
    uint32_t u;
    std::memcpy(&u, &v, 4);
    u += 0x7fff + ((u >> 16) & 1);
    return (uint16_t)(u >> 16);
}

// Drop any trailing incomplete UTF-8 sequence so stopping mid-character never emits U+FFFD.
void trim_incomplete_utf8_tail(std::string& s) {
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t' || s.back() == '\r' || s.back() == '\n')) s.pop_back();
    while (!s.empty()) {
        size_t i = s.size() - 1;
        while (i > 0 && ((unsigned char)s[i] & 0xC0) == 0x80) i--;
        const unsigned char lead = (unsigned char)s[i];
        const size_t need = lead < 0x80 ? 1
                          : (lead >= 0xC2 && lead <= 0xDF) ? 2
                          : (lead >= 0xE0 && lead <= 0xEF) ? 3
                          : (lead >= 0xF0 && lead <= 0xF4) ? 4 : 0;
        if (need == 0 || s.size() - i < need) s.resize(i);
        else if (s.size() - i > need) { s.resize(i + need); break; }
        else break;
    }
}

// UTF-8 bytes to code points, invalid sequences become U+FFFD (what from_utf8_lossy does).
std::u32string utf8_decode(const std::string& s) {
    std::u32string out;
    size_t i = 0;
    while (i < s.size()) {
        unsigned char c = s[i];
        int len = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : (c >> 3) == 30 ? 4 : 0;
        char32_t cp = len == 1 ? c : len == 2 ? (c & 0x1f) : len == 3 ? (c & 0x0f) : (c & 0x07);
        bool ok = len > 0 && i + len <= s.size();
        for (int k = 1; ok && k < len; k++) {
            unsigned char cc = s[i + k];
            if ((cc >> 6) != 2) ok = false;
            else cp = (cp << 6) | (cc & 0x3f);
        }
        if (!ok) { out += char32_t(0xFFFD); i += 1; continue; }
        out += cp;
        i += len;
    }
    return out;
}

std::string utf8_encode(const std::u32string& s) {
    std::string o;
    for (char32_t c : s) {
        if (c < 0x80) o += (char)c;
        else if (c < 0x800) { o += (char)(0xc0 | (c >> 6)); o += (char)(0x80 | (c & 0x3f)); }
        else if (c < 0x10000) { o += (char)(0xe0 | (c >> 12)); o += (char)(0x80 | ((c >> 6) & 0x3f)); o += (char)(0x80 | (c & 0x3f)); }
        else { o += (char)(0xf0 | (c >> 18)); o += (char)(0x80 | ((c >> 12) & 0x3f)); o += (char)(0x80 | ((c >> 6) & 0x3f)); o += (char)(0x80 | (c & 0x3f)); }
    }
    return o;
}

// Qwen3-ASR's own post-processing (qwen_asr/inference/utils.py): collapse runs of more than
// 20 repeats of one character or of one pattern up to 20 characters long.
std::u32string fix_char_repeats(const std::u32string& s, size_t thresh) {
    std::u32string res;
    size_t i = 0, n = s.size();
    while (i < n) {
        size_t count = 1;
        while (i + count < n && s[i + count] == s[i]) count++;
        if (count > thresh) res += s[i];
        else res += s.substr(i, count);
        i += count;
    }
    return res;
}

std::u32string fix_pattern_repeats(const std::u32string& s, size_t thresh, size_t max_len = 20) {
    const size_t n = s.size(), min_chars = thresh * 2;
    if (n < min_chars) return s;
    std::u32string result;
    size_t i = 0;
    bool found = false;
    while (i + min_chars <= n) {
        for (size_t k = 1; k <= max_len; k++) {
            if (i + k * thresh > n) break;
            bool valid = true;
            for (size_t rep = 1; rep < thresh && valid; rep++)
                if (s.compare(i + rep * k, k, s, i, k) != 0) valid = false;
            if (valid) {
                size_t end = i + thresh * k;
                while (end + k <= n && s.compare(end, k, s, i, k) == 0) end += k;
                result += s.substr(i, k);
                result += fix_pattern_repeats(s.substr(end), thresh, max_len);
                i = n;
                found = true;
                break;
            }
        }
        if (found) break;
        result += s[i];
        i++;
    }
    if (!found) result += s.substr(std::min(i, n));
    return result;
}

// Stuck on a word: is_looping in skryb/transcription/qwen3_asr_adapter.py, which has the reasons for the numbers.
bool is_looping(const std::vector<int>& out, int max_new) {
    const int times = std::max(24, (max_new - 64) * 6 / 16);
    for (int size = 1; size <= 4; size++) {
        const int length = size * (times + 1) - 1;
        if ((int)out.size() >= length && std::equal(out.end() - length + size, out.end(), out.end() - length)) return true;
    }
    return false;
}

bool is_space(char32_t c) {
    return c == U' ' || (c >= 0x09 && c <= 0x0d) || (c >= 0x1c && c <= 0x1f) || c == 0x85 || c == 0xa0 || c == 0x1680 ||
           (c >= 0x2000 && c <= 0x200a) || c == 0x2028 || c == 0x2029 || c == 0x202f || c == 0x205f || c == 0x3000;
}

std::u32string strip(const std::u32string& s) {
    size_t a = 0, z = s.size();
    while (a < z && is_space(s[a])) a++;
    while (z > a && is_space(s[z - 1])) z--;
    return s.substr(a, z - a);
}

}  // namespace

struct QasrEngine {
    Cfg cfg;
    hipStream_t s{};
    WeightBlocks weights;
    std::unordered_map<std::string, Entry> table;
    std::vector<uint32_t> vocab_off;
    std::vector<uint8_t> vocab;
    std::vector<int> prefix, suffix;
    std::unordered_map<std::string, std::pair<void*, size_t>> scratch;
    float *tables = nullptr, *filters = nullptr, *inv_freq = nullptr;
    bf16* pos13 = nullptr;
    int* conv3_map = nullptr;
    unsigned* gmax = nullptr;
    unsigned long long* argkeys = nullptr;
    void* fixed_mem = nullptr;
    std::string stats;
    int rounds = 0, accepted = 0;
    // QASR_PROFILE=1: record GPU hardware timestamps per op (zero mid-stream sync bubbles).
    bool profile = std::getenv("QASR_PROFILE") != nullptr;
    bool no_graph = std::getenv("QASR_NO_GRAPH") != nullptr;
    struct ProfMark { const char* tag; hipEvent_t ev; };
    std::vector<ProfMark> prof_marks;
    std::vector<hipEvent_t> prof_pool;
    size_t prof_used = 0;
    hipEvent_t next_prof_ev() {
        if (prof_used == prof_pool.size()) {
            hipEvent_t ev = nullptr;
            HIP_OK(hipEventCreate(&ev));
            prof_pool.push_back(ev);
        }
        return prof_pool[prof_used++];
    }
    void tick(const char* tag) {
        if (!profile) return;
        hipEvent_t ev = next_prof_ev();
        HIP_OK(hipEventRecord(ev, s));
        prof_marks.push_back({tag, ev});
    }  // last call's speculative rounds and drafts kept
    bf16* kv = nullptr;  // the cache the next pass reads and fills: [layer][keys, then values][kv_pos][kv_w]
    size_t kv_pos = 0;
    // Speculative tokens per round, 0 = plain greedy steps.
    int draft_len = 6;
    float *part_o = nullptr, *part_ml = nullptr;
    int* dec_pos_d = nullptr;  // [pos, seed_id] device slot immediately preceding ids_round[0]
    int* ids_round = nullptr;  // [last token, drafts...]
    int* ids_ver = nullptr;
    // Host staging for decode rounds (kept pageable: hipHostMalloc costs ~200 ms on first load under ROCm).
    struct RoundIO {
        int pos;
        int seed_id;
        int ids_round[kMaxRows];
        int ids_ver[kMaxRows];
        float pairs[2 * kMaxRows];
        float comma_pairs[2 * kMaxRows];
    };
    RoundIO round_io{};
    hipGraphExec_t round_graph = nullptr;
    struct GraphKey {
        void *kv = nullptr, *dx = nullptr, *dh = nullptr, *dqkv = nullptr, *dattn = nullptr, *dgu = nullptr, *dact = nullptr;
        size_t kv_pos = 0;
        int k = -1;
        bool operator==(const GraphKey& o) const = default;
    } graph_key;
    // The model's own odds across ".", "?" and "," on every row that picks a token: kept per mark
    // for qasr_punctuation_marks, and for the final token as qasr_question_probability.
    int dot_id = -1, question_id = -1, comma_id = -1;
    int nobody_id = -1, asr_text_id = -1;
    float* pair = nullptr;           // device [kMaxRows][2] for (".", "?")
    float* comma_pair = nullptr;     // device [kMaxRows][2] for (",", ".")
    struct RawMark { size_t token_idx; char ch; float p_dot, p_question, p_comma; };
    // What one recording has come out as so far.
    struct Writing {
        int max_new = 0;
        std::vector<int> out;
        std::vector<RawMark> raw_marks;
        float question_probability = -1.f;  // -1 when it does not end in "." or "?"
    } written;  // by the last call
    std::string punctuation_marks = "[]";
    // Several lines of a finished recording at once. Each has a cache of its own, so a pass writes the next token of
    // every one, and they stay as they are while another recording is transcribed between two passes.
    struct Line {
        bf16* kv = nullptr;
        int number = -1;  // the caller's; -1: this place is free
        int pos = 0;      // where its last token goes in the cache
        bool ended = false;
        Writing w;
    };
    std::vector<Line> lines;
    int line_room = 0;  // positions in the cache of each
    int line_passes = 0;
    // For a recording that is read again while the speaker goes on: the token ids it came out as a moment ago, with
    // the end token. generate() checks them kMaxRows a pass instead of drafting. The text stays the same, because the
    // passes run on the drafted rounds' kernels, where a row depends on its own input and the keys before it only.
    std::vector<int> guess;
    std::vector<int> tokens;             // what the last call wrote; ended early, then also the rest of its guess
    const volatile int* stop = nullptr;  // the caller's own flag, read between passes: not 0 ends this call early
    int guess_passes = 0;
    struct Layer {
        bf16 *ln1, *qkv, *qn, *kn, *o, *ln2, *gu, *down;
        Q4 q_qkv, q_o, q_gu, q_down;
        Q8 q8_qkv, q8_o, q8_gu, q8_down;
    };
    std::vector<Layer> layers;
    Q4 q_head{}, q_embed{};
    Q8 q8_embed{};
    std::vector<void*> q4_mem;

    bf16* w(const std::string& name) {
        auto it = table.find(name);
        if (it == table.end() || it->second.host) throw std::runtime_error("missing tensor " + name);
        return (bf16*)weights.at(it->second.off);
    }

    template <class T>
    T* buf(const char* name, size_t count) {
        auto& slot = scratch[name];
        size_t bytes = count * sizeof(T);
        if (slot.second < bytes) {
            HIP_OK(hipStreamSynchronize(s));
            if (slot.first) HIP_OK(hipFree(slot.first));
            bytes = std::max(bytes, slot.second * 3 / 2);
            HIP_OK(hipMalloc(&slot.first, bytes));
            slot.second = bytes;
        }
        return (T*)slot.first;
    }

    void open_card();
    void load(const char* path);
    std::string transcribe(const float* pcm, int n) { return transcribe(pcm, n, prefix, suffix); }
    std::string transcribe(const float* pcm, int n, const std::vector<int>& pre, const std::vector<int>& suf);
    int begin_line(int number, const float* pcm, int n, const std::vector<int>& pre, const std::vector<int>& suf);
    int next_line(const volatile int* until, int& number, std::string& text);
    void free_lines();

   private:
    struct Read { int audio_tokens, length, max_new; const bf16* last_row; int told; double ms[3]; };
    Read read_in(const float* pcm, int n, const std::vector<int>& pre, const std::vector<int>& suf, const Line* line = nullptr);
    std::string finish(Writing&& w);
    bool ends(const Writing& w, int t) const;
    void keep(Writing& w, int t, const float* logits, const float* comma_logits);
    int make_room_for_lines(int prompt);
    void write_lines(int rows);
    Rows line_rows(int layer);
    void read_host(HANDLE f, const Entry& e, void* dst);
    void read_config(HANDLE f);
    Q4 packed_q4(const std::string& name);
    Q8 packed_q8(const std::string& name, int N, int K);
    bool has_tensor(const std::string& name) const {
        auto it = table.find(name);
        return it != table.end() && !it->second.host;
    }
    void linear_enc(const bf16* a, int lda, const std::string& name, int M, int N, int K, const Epi& e);
    void embed_rows(const int* ids, const bf16* audio, int audio_start, bf16* out, int rows);
    void encoder(int T, const AttnTile* tiles, int n_tiles);
    void prepare_decoder();
    void decoder_layers(int M, int pos0, const AttnTile* tiles, int n_tiles, bool draft = false,
                        const int* pos_ptr = nullptr, bool of_lines = false);
    void logits_argmax(const bf16* x, int M, int* ids, bool draft = false);
    double likely(const bf16* x, int id);
    void emit_decode_round(bf16* dx, int k, const int* pos_ptr, int pos_val);
    void ensure_round_graph(bf16* dx, int k);
    bool begin(Writing& w, const Read& r, int* id);
    void generate(const Read& r, Writing& w);
    std::string detokenize(const std::vector<int>& ids);
    void build_punctuation_marks(const Writing& w, const std::string& text);
};

void QasrEngine::read_host(HANDLE f, const Entry& e, void* dst) {
    LARGE_INTEGER at;
    at.QuadPart = (LONGLONG)e.off;
    SetFilePointerEx(f, at, nullptr, FILE_BEGIN);
    DWORD got = 0;
    if (!ReadFile(f, dst, (DWORD)e.bytes, &got, nullptr) || got != e.bytes) throw std::runtime_error("short read");
}

void QasrEngine::read_config(HANDLE f) {
    auto it = table.find("config");
    if (it == table.end()) return;
    if (it->second.bytes != kCfgInts * 4) throw std::runtime_error("config entry of the wrong size");
    int32_t c[kCfgInts];
    read_host(f, it->second, c);
    cfg.enc_layers = c[0]; cfg.enc_d = c[1]; cfg.enc_heads = c[2]; cfg.enc_ffn = c[3]; cfg.enc_out = c[4];
    cfg.dec_layers = c[5]; cfg.dec_d = c[6]; cfg.q_heads = c[7]; cfg.kv_heads = c[8]; cfg.dec_ffn = c[9];
    cfg.vocab = c[10]; cfg.eos1 = c[11]; cfg.eos2 = c[12]; cfg.qk_norm = c[13]; cfg.norm_groups = c[14];
    cfg.adapter = c[15]; cfg.q4 = c[16];
    std::memcpy(&cfg.rope_theta, &c[17], 4);
}

Q4 QasrEngine::packed_q4(const std::string& name) {
    return Q4{(const uint4*)w(name + ".q"), (const f16*)w(name + ".s")};
}

Q8 QasrEngine::packed_q8(const std::string& name, int N, int K) {
    auto it = table.find(name + ".q8");
    if (it == table.end() || it->second.host) throw std::runtime_error("missing tensor " + name + ".q8");
    const size_t q_bytes = (size_t)N * K;
    const size_t s_off = (q_bytes + 255) & ~size_t(255);
    const size_t s_bytes = (size_t)N * (K / 32) * 2;
    if (s_off + s_bytes > it->second.bytes) throw std::runtime_error("truncated Q8 tensor " + name + ".q8");
    char* base = weights.at(it->second.off);
    return Q8{(const int8_t*)base, (const f16*)(base + s_off)};
}

void QasrEngine::linear_enc(const bf16* a, int lda, const std::string& name, int M, int N, int K, const Epi& e) {
    if (has_tensor(name + ".q8")) gemm_q8(s, a, lda, packed_q8(name, N, K), M, N, K, e);
    else gemm(s, a, lda, w(name), M, N, K, e);
}

void QasrEngine::embed_rows(const int* ids, const bf16* audio, int audio_start, bf16* out, int rows) {
    if (cfg.q4) embed_q4(s, ids, q_embed, audio, audio_start, out, rows, cfg.dec_d);
    else if (cfg.q8) embed_q8(s, ids, q8_embed, audio, audio_start, out, rows, cfg.dec_d);
    else embed(s, ids, w("dec.embed"), audio, audio_start, out, rows, cfg.dec_d);
}

static std::string self_check_stamp_key() {
    HMODULE mod = nullptr;
    wchar_t dll_path[MAX_PATH] = {};
    if (!GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                            (LPCWSTR)&self_check_stamp_key, &mod) ||
        !GetModuleFileNameW(mod, dll_path, MAX_PATH))
        return "";
    WIN32_FILE_ATTRIBUTE_DATA attr{};
    if (!GetFileAttributesExW(dll_path, GetFileExInfoStandard, &attr)) return "";
    hipDeviceProp_t prop{};
    int drv = 0;
    if (hipGetDeviceProperties(&prop, 0) != hipSuccess) return "";
    (void)hipDriverGetVersion(&drv);
    char buf[512];
    std::snprintf(buf, sizeof buf, "%lu:%lu:%lu:%lu|%s|%d", (unsigned long)attr.nFileSizeHigh,
                  (unsigned long)attr.nFileSizeLow, (unsigned long)attr.ftLastWriteTime.dwHighDateTime,
                  (unsigned long)attr.ftLastWriteTime.dwLowDateTime, prop.name, drv);
    return buf;
}

static std::string self_check_stamp_path() {
    const char* local = std::getenv("LOCALAPPDATA");
    if (!local || !*local) return "";
    return std::string(local) + "\\Skryb\\qasr-self-check.stamp";
}

static bool self_check_already_passed(const std::string& stamp_path, const std::string& key) {
    if (stamp_path.empty() || key.empty() || std::getenv("QASR_SELF_CHECK")) return false;
    HANDLE h = CreateFileA(stamp_path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                           FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) return false;
    char got[512] = {};
    DWORD n = 0;
    const BOOL ok = ReadFile(h, got, sizeof(got) - 1, &n, nullptr);
    CloseHandle(h);
    return ok && std::string(got, n) == key;
}

static void write_self_check_stamp(const std::string& stamp_path, const std::string& key) {
    if (stamp_path.empty() || key.empty()) return;
    const size_t slash = stamp_path.find_last_of('\\');
    if (slash != std::string::npos) CreateDirectoryA(stamp_path.substr(0, slash).c_str(), nullptr);
    HANDLE h = CreateFileA(stamp_path.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) return;
    DWORD written = 0;
    WriteFile(h, key.data(), (DWORD)key.size(), &written, nullptr);
    CloseHandle(h);
}

// Picks the card and, once per DLL, card and driver, compares its answers with the processor's.
void QasrEngine::open_card() {
    HIP_OK(hipSetDevice(0));
    HIP_OK(hipStreamCreateWithFlags(&s, hipStreamNonBlocking));
    const std::string stamp_path = self_check_stamp_path();
    const std::string stamp_key = self_check_stamp_key();
    if (self_check_already_passed(stamp_path, stamp_key)) return;
    if (const std::string bad = gpu_self_check(s); !bad.empty())
        throw std::runtime_error("GPU self-check failed: " + bad);
    write_self_check_stamp(stamp_path, stamp_key);
}

static size_t align256(size_t n) { return (n + 255) & ~size_t(255); }

void QasrEngine::load(const char* path) {
    const auto t0 = Clock::now();
    // Open the packed file and start prefetching weights into RAM BEFORE hipSetDevice / hipMalloc,
    // so NVMe / page-cache reads overlap completely with driver init and VRAM allocation.
    HANDLE f = open_to_read(path, FILE_ATTRIBUTE_NORMAL);
    if (f == INVALID_HANDLE_VALUE) throw std::runtime_error(std::string("cannot open ") + path);
    std::vector<char> head(kHeader);
    DWORD got = 0;
    if (!ReadFile(f, head.data(), (DWORD)kHeader, &got, nullptr) || got != kHeader ||
        (std::memcmp(head.data(), "QASR0001", 8) && std::memcmp(head.data(), "QASR0002", 8))) {
        CloseHandle(f);
        throw std::runtime_error("not a qasr.bin");
    }
    uint32_t count;
    std::memcpy(&count, head.data() + 8, 4);
    uint64_t dev_end = kHeader;
    for (uint32_t i = 0; i < count; i++) {
        const char* p = head.data() + 12 + i * 84;
        Entry e;
        std::memcpy(&e.off, p + 64, 8);
        std::memcpy(&e.bytes, p + 72, 8);
        std::memcpy(&e.host, p + 80, 4);
        table[std::string(p, strnlen(p, 64))] = e;
        if (!e.host) dev_end = std::max(dev_end, e.off + e.bytes);
    }
    const uint64_t dev_bytes = dev_end - kHeader;
    const char* io = std::getenv("QASR_IO");
    const char* readers = std::getenv("QASR_READERS");
    const bool unbuffered = io && std::string(io) == "unbuffered";
    const int n_readers = readers ? std::max(1, std::atoi(readers)) : 4;
    WeightPrefetcher prefetcher(path, kHeader, unbuffered, n_readers, dev_bytes);

    auto host_entry = [&](const char* name) -> const Entry& { return table.at(name); };
    try {
        vocab_off.resize(host_entry("vocab.offsets").bytes / 4);
        read_host(f, host_entry("vocab.offsets"), vocab_off.data());
        vocab.resize(host_entry("vocab.bytes").bytes);
        read_host(f, host_entry("vocab.bytes"), vocab.data());
        read_config(f);
        prefix.resize(host_entry("prompt.prefix").bytes / 4);
        read_host(f, host_entry("prompt.prefix"), prefix.data());
        suffix.resize(host_entry("prompt.suffix").bytes / 4);
        read_host(f, host_entry("prompt.suffix"), suffix.data());
    } catch (...) {
        CloseHandle(f);
        throw;
    }
    CloseHandle(f);

    for (int id = 0; id + 1 < (int)vocab_off.size(); id++) {
        const std::string_view piece((const char*)vocab.data() + vocab_off[id], vocab_off[id + 1] - vocab_off[id]);
        if (piece == " None") nobody_id = id;
        if (piece == "<asr_text>") asr_text_id = id;
        if (piece.size() != 1) continue;
        const char c = (char)vocab[vocab_off[id]];
        if (c == '.' && dot_id < 0) dot_id = id;
        if (c == '?' && question_id < 0) question_id = id;
        if (c == ',' && comma_id < 0) comma_id = id;
    }
    if (cfg.q4) dot_id = question_id = comma_id = -1;
    cfg.q8 = (!cfg.q4 && has_tensor("dec.0.qkv.q8")) ? 1 : 0;

    // Constants computed on the host while reader threads are already filling the ring buffer.
    const auto tab = dft_tables();
    const auto fil = mel_filters();
    std::vector<float> inv(64);
    for (int i = 0; i < 64; i++) inv[i] = 1.0f / std::pow(cfg.rope_theta, (float)(2 * i) / 128.0f);
    const int ed = cfg.enc_d, half = ed / 2;
    std::vector<uint16_t> pos(13 * ed);
    const float inc = (float)(std::log(10000.0) / (half - 1));
    for (int t = 0; t < 13; t++)
        for (int i = 0; i < half; i++) {
            const float a = (float)t * std::exp(-inc * (float)i);
            pos[t * ed + i] = to_bf16_bits(std::sin(a));
            pos[t * ed + half + i] = to_bf16_bits(std::cos(a));
        }
    std::vector<int> map3(kChunkBatch * 208);
    for (int c = 0; c < kChunkBatch; c++)
        for (int oy = 0; oy < 16; oy++)
            for (int ox = 0; ox < 13; ox++) map3[c * 208 + oy * 13 + ox] = c * 208 + ox * 16 + oy;

    const auto t_hip = Clock::now();
    open_card();
    const double hip_ms = ms_since(t_hip);

    // Pack all fixed small buffers into one hipMalloc and upload all host constants in one memcpy.
    const size_t o_tab = 0;
    const size_t o_fil = align256(o_tab + tab.size() * 4);
    const size_t o_inv = align256(o_fil + fil.size() * 4);
    const size_t o_pos = align256(o_inv + 64 * 4);
    const size_t o_map = align256(o_pos + pos.size() * 2);
    const size_t upload_bytes = align256(o_map + map3.size() * 4);
    const size_t o_gmax = upload_bytes;
    const size_t o_argkeys = align256(o_gmax + 4);
    const size_t o_part_o = align256(o_argkeys + kMaxRows * 8);
    const size_t o_part_ml = align256(o_part_o + (size_t)kDecSplits * cfg.q_heads * kMaxRows * 128 * 4);
    // dec_pos_d sits directly before ids_round[0] so one 8-byte H2D copy updates (pos, seed_id) in the graph.
    const size_t o_dec_pos = align256(o_part_ml + (size_t)kDecSplits * cfg.q_heads * kMaxRows * 2 * 4);
    const size_t o_ids_round = o_dec_pos + 4;
    const size_t o_ids_ver = align256(o_ids_round + kMaxRows * 4);
    const size_t o_pair = align256(o_ids_ver + kMaxRows * 4);
    const size_t o_comma = align256(o_pair + kMaxRows * 2 * 4);
    const size_t fixed_bytes = align256(o_comma + kMaxRows * 2 * 4);

    const auto t_alloc = Clock::now();
    std::vector<std::pair<uint64_t, uint64_t>> spans;
    for (const auto& kv : table) if (!kv.second.host) spans.push_back({kv.second.off, kv.second.off + kv.second.bytes});
    HIP_OK(weights.allocate(spans));
    HIP_OK(hipMalloc(&fixed_mem, fixed_bytes));
    const double alloc_ms = ms_since(t_alloc);

    char* fm = (char*)fixed_mem;
    tables = (float*)(fm + o_tab);
    filters = (float*)(fm + o_fil);
    inv_freq = (float*)(fm + o_inv);
    pos13 = (bf16*)(fm + o_pos);
    conv3_map = (int*)(fm + o_map);
    gmax = (unsigned*)(fm + o_gmax);
    argkeys = (unsigned long long*)(fm + o_argkeys);
    part_o = (float*)(fm + o_part_o);
    part_ml = (float*)(fm + o_part_ml);
    dec_pos_d = (int*)(fm + o_dec_pos);
    ids_round = (int*)(fm + o_ids_round);
    ids_ver = (int*)(fm + o_ids_ver);
    pair = (float*)(fm + o_pair);
    comma_pair = (float*)(fm + o_comma);

    std::vector<char> host_consts(upload_bytes, 0);
    std::memcpy(host_consts.data() + o_tab, tab.data(), tab.size() * 4);
    std::memcpy(host_consts.data() + o_fil, fil.data(), fil.size() * 4);
    std::memcpy(host_consts.data() + o_inv, inv.data(), 64 * 4);
    std::memcpy(host_consts.data() + o_pos, pos.data(), pos.size() * 2);
    std::memcpy(host_consts.data() + o_map, map3.data(), map3.size() * 4);

    const auto t_read = Clock::now();
    HIP_OK(hipMemcpyAsync(fixed_mem, host_consts.data(), upload_bytes, hipMemcpyHostToDevice, s));
    HIP_OK(hipMemsetAsync(argkeys, 0, kMaxRows * 8, s));
    // synchronizes stream s before returning, so host_consts is also done
    prefetcher.upload([&](uint64_t from, uint64_t) { return weights.place(kHeader + from); }, s);
    const double weights_ms = ms_since(t_read);

    // Queue 4-bit draft quantization on stream s without blocking host return: stream s is in-order,
    // so any later transcribe() call waits for quantization automatically if it has not finished yet.
    const auto t_prep = Clock::now();
    prepare_decoder();
    const double prep_ms = ms_since(t_prep);
    char msg[256];
    std::snprintf(msg, sizeof msg,
                  "{\"hip_init_ms\":%.1f,\"alloc_ms\":%.1f,\"weights_ms\":%.1f,\"draft_prep_ms\":%.1f,"
                  "\"load_ms\":%.1f,\"weights_gib\":%.2f}",
                  hip_ms, alloc_ms, weights_ms, prep_ms, ms_since(t0), dev_bytes / 1073741824.0);
    stats = msg;
}

void QasrEngine::encoder(int T, const AttnTile* tiles, int n_tiles) {
    const int D = cfg.enc_d, F = cfg.enc_ffn, AO = cfg.enc_out, DD = cfg.dec_d;
    bf16* x = buf<bf16>("ex", (size_t)T * D);
    bf16* h = buf<bf16>("eh", (size_t)T * D);
    bf16* qkv = buf<bf16>("eqkv", (size_t)T * 3 * D);
    bf16* at = buf<bf16>("eattn", (size_t)T * D);
    bf16* ff = buf<bf16>("ef", (size_t)T * F);
    for (int l = 0; l < cfg.enc_layers; l++) {
        const std::string p = "enc." + std::to_string(l) + ".";
        layer_norm(s, x, w(p + "ln1.w"), w(p + "ln1.b"), h, T, D);
        Epi e;
        e.bias = w(p + "qkv.b"); e.out = qkv; e.ldo = 3 * D;
        linear_enc(h, D, p + "qkv.w", T, 3 * D, D, e);
        AttnArgs a{qkv, 3 * D, 64, qkv + D, 3 * D, 64, qkv + 2 * D, 3 * D, 64, at, D, 64, 1, tiles, n_tiles, cfg.enc_heads, 0, 0,
                   0.125f};
        attention(s, a, 64);
        e = Epi{}; e.bias = w(p + "out.b"); e.res = x; e.res_ld = D; e.out = x; e.ldo = D;
        linear_enc(at, D, p + "out.w", T, D, D, e);
        layer_norm(s, x, w(p + "ln2.w"), w(p + "ln2.b"), h, T, D);
        e = Epi{}; e.bias = w(p + "fc1.b"); e.act = ACT_GELU; e.out = ff; e.ldo = F;
        linear_enc(h, D, p + "fc1.w", T, F, D, e);
        e = Epi{}; e.bias = w(p + "fc2.b"); e.res = x; e.res_ld = D; e.out = x; e.ldo = D;
        linear_enc(ff, F, p + "fc2.w", T, D, F, e);
    }
    layer_norm(s, x, w("enc.ln_post.w"), w("enc.ln_post.b"), h, T, D);
    Epi e;
    e.bias = w("proj.1.b"); e.act = ACT_GELU; e.out = at; e.ldo = D;
    linear_enc(h, D, "proj.1.w", T, D, D, e);
    bf16* aemb = buf<bf16>("aemb", (size_t)T * DD);
    if (!cfg.adapter) {
        e = Epi{}; e.bias = w("proj.2.b"); e.out = aemb; e.ldo = AO;
        linear_enc(at, D, "proj.2.w", T, AO, D, e);
        return;
    }
    bf16* aout = buf<bf16>("aout", (size_t)T * AO);
    bf16* ah = buf<bf16>("ah", (size_t)T * AO);
    bf16* a1 = buf<bf16>("a1", (size_t)T * DD);
    e = Epi{}; e.bias = w("proj.2.b"); e.out = aout; e.ldo = AO;
    linear_enc(at, D, "proj.2.w", T, AO, D, e);
    layer_norm(s, aout, w("adapter.norm.w"), w("adapter.norm.b"), ah, T, AO);
    e = Epi{}; e.bias = w("adapter.1.b"); e.act = ACT_GELU; e.out = a1; e.ldo = DD;
    linear_enc(ah, AO, "adapter.1.w", T, DD, AO, e);
    e = Epi{}; e.bias = w("adapter.2.b"); e.out = aemb; e.ldo = DD;
    linear_enc(a1, DD, "adapter.2.w", T, DD, DD, e);
}

// Per-layer pointers and the 4-bit draft copy of the decoder.
void QasrEngine::prepare_decoder() {
    layers.resize(cfg.dec_layers);
    const int D = cfg.dec_d;
    for (int l = 0; l < cfg.dec_layers; l++) {
        const std::string p = "dec." + std::to_string(l) + ".";
        Layer& L = layers[l];
        L = Layer{};
        L.ln1 = w(p + "ln1");
        L.ln2 = w(p + "ln2");
        if (cfg.qk_norm) { L.qn = w(p + "qnorm"); L.kn = w(p + "knorm"); }
        if (cfg.q4) {
            L.q_qkv = packed_q4(p + "qkv"); L.q_o = packed_q4(p + "o");
            L.q_gu = packed_q4(p + "gateup"); L.q_down = packed_q4(p + "down");
        } else if (cfg.q8) {
            L.q8_qkv = packed_q8(p + "qkv", cfg.qkv_w(), D);
            L.q8_o = packed_q8(p + "o", D, cfg.q_w());
            L.q8_gu = packed_q8(p + "gateup", 2 * cfg.dec_ffn, D);
            L.q8_down = packed_q8(p + "down", D, cfg.dec_ffn);
        } else {
            L.qkv = w(p + "qkv"); L.o = w(p + "o"); L.gu = w(p + "gateup"); L.down = w(p + "down");
        }
    }
    if (cfg.q4) {
        q_head = packed_q4("dec.head");
        q_embed = packed_q4("dec.embed");
        draft_len = 0;
    } else if (cfg.q8) {
        q8_embed = packed_q8("dec.embed", cfg.vocab, D);
    }
    if (const char* v = std::getenv("QASR_DRAFT"); v && !cfg.q4) draft_len = std::max(0, std::min(kMaxRows - 1, std::atoi(v)));
    if (!draft_len) return;

    struct Mat { Q4* dst; const bf16* src; Q8 src8; int N, K; };
    std::vector<Mat> mats;
    for (auto& L : layers) {
        mats.push_back({&L.q_qkv, L.qkv, L.q8_qkv, cfg.qkv_w(), D});
        mats.push_back({&L.q_o, L.o, L.q8_o, D, cfg.q_w()});
        mats.push_back({&L.q_gu, L.gu, L.q8_gu, 2 * cfg.dec_ffn, D});
        mats.push_back({&L.q_down, L.down, L.q8_down, D, cfg.dec_ffn});
    }
    mats.push_back({&q_head, cfg.q8 ? nullptr : w("dec.embed"), q8_embed, cfg.vocab, D});
    auto bytes_of = [](const Mat& m) { return (size_t)m.N * m.K / 2 + ((size_t)m.N * (m.K / 32) * 2 + 255) / 256 * 256; };
    // On a 4 GB card the driver would put the draft in system memory, where reading it costs more than it saves.
    // HIP on Windows counts only this process, so its free memory alone would let such a card through.
    size_t need = 400ull << 20, spare = 0, total = 0;  // a one-minute dictation takes that much besides the weights
    for (const Mat& m : mats) need += bytes_of(m);
    const bool room = hipMemGetInfo(&spare, &total) != hipSuccess || (total >= 5ull << 30 && spare >= need);
    char* at = nullptr;
    size_t left = 0;
    for (size_t i = 0; i < mats.size(); i++) {
        Mat& m = mats[i];
        if (left < bytes_of(m)) {
            left = 0;
            for (size_t j = i; j < mats.size() && (left == 0 || left + bytes_of(mats[j]) <= WeightBlocks::kBlock); j++) left += bytes_of(mats[j]);
            void* p = nullptr;
            if (!room || hipMalloc(&p, left) != hipSuccess) {
                for (void* q : q4_mem) (void)hipFree(q);
                q4_mem.clear();
                draft_len = 0;
                return;
            }
            q4_mem.push_back(p);
            at = (char*)p;
        }
        left -= bytes_of(m);
        uint4* q = (uint4*)at;
        at += (size_t)m.N * m.K / 2;
        f16* sc = (f16*)at;
        at += ((size_t)m.N * (m.K / 32) * 2 + 255) / 256 * 256;
        if (cfg.q8) quantize_q4_from_q8(s, m.src8, m.N, m.K, q, sc);
        else quantize_q4(s, m.src, m.N, m.K, q, sc);
        *m.dst = Q4{q, sc};
    }
}

void QasrEngine::decoder_layers(int M, int pos0, const AttnTile* tiles, int n_tiles, bool draft, const int* pos_ptr,
                                bool of_lines) {
    const int D = cfg.dec_d, QKV = cfg.qkv_w(), QW = cfg.q_w(), KVW = cfg.kv_w(), FF = cfg.dec_ffn;
    bf16* x = buf<bf16>("dx", (size_t)M * D);
    bf16* h = buf<bf16>("dh", (size_t)M * D);
    bf16* qkv = buf<bf16>("dqkv", (size_t)M * QKV);
    bf16* at = buf<bf16>("dattn", (size_t)M * QW);
    bf16* gu = buf<bf16>("dgu", (size_t)M * 2 * FF);
    bf16* act = buf<bf16>("dact", (size_t)M * FF);
    const size_t layer_kv = kv_pos * KVW;  // elements per K (or V) plane
    const bool dec = M <= kMaxRows;
    auto ptag = [&](const char* op_p, const char* op_d, const char* op_v) {
        if (!profile) return;
        tick(!dec ? op_p : (draft ? op_d : op_v));
    };
    auto mm = [&](const bf16* a, int lda, const bf16* wt, const Q4& wq, const Q8& w8, int N, int K, const Epi& e) {
        if (draft || (cfg.q4 && M == 1)) gemv_q4(s, a, wq, N, K, e);
        else if (cfg.q4) gemm_q4(s, a, lda, wq, M, N, K, e);
        else if (cfg.q8) {
            gemm_q8(s, a, lda, w8, M, N, K, e);
        } else gemm(s, a, lda, wt, M, N, K, e);
    };
    for (int l = 0; l < cfg.dec_layers; l++) {
        const Layer& Ly = layers[l];
        bf16* kc = kv + (size_t)l * 2 * layer_kv;
        bf16* vc = kc + layer_kv;
        ptag("p.other", "d.other", "v.other");
        rms_norm(s, x, D, Ly.ln1, h, M, D, cfg.norm_groups);
        ptag("p.norm", "d.norm", "v.norm");
        Epi e;
        e.out = qkv; e.ldo = QKV;
        mm(h, D, Ly.qkv, Ly.q_qkv, Ly.q8_qkv, QKV, D, e);
        ptag("p.qkv", "d.qkv", "v.qkv");
        const Rows rows = of_lines ? line_rows(l) : Rows{};
        if (of_lines) qk_norm_rope(s, qkv, Ly.qn, Ly.kn, rows, M, inv_freq, cfg.q_heads, cfg.kv_heads);
        else qk_norm_rope(s, qkv, Ly.qn, Ly.kn, kc, vc, M, pos0, inv_freq, cfg.q_heads, cfg.kv_heads, pos_ptr);
        ptag("p.rope", "d.rope", "v.rope");
        AttnArgs a{qkv, QKV, 128, kc, KVW, 128, vc, KVW, 128, at, QW, 128, cfg.q_heads / cfg.kv_heads, tiles, n_tiles,
                   cfg.q_heads, 1, pos0, 0.08838834764831845f};
        if (dec) {
            a.part_o = part_o;
            a.part_ml = part_ml;
            if (of_lines) decode_attention(s, a, rows, M);
            else decode_attention(s, a, M, pos_ptr);
        } else {
            attention(s, a, 128);
        }
        ptag("p.attn", "d.attn", "v.attn");
        e = Epi{}; e.res = x; e.res_ld = D; e.out = x; e.ldo = D;
        mm(at, QW, Ly.o, Ly.q_o, Ly.q8_o, D, QW, e);
        ptag("p.o", "d.o", "v.o");
        rms_norm(s, x, D, Ly.ln2, h, M, D, cfg.norm_groups);
        ptag("p.norm", "d.norm", "v.norm");
        const bool fused_silu = dec && (draft || cfg.q8 || (cfg.q4 && M == 1));
        if (fused_silu) {
            e = Epi{}; e.out = act; e.ldo = FF; e.silu_gate = 1;
            mm(h, D, Ly.gu, Ly.q_gu, Ly.q8_gu, FF, D, e);
            ptag("p.gateup", "d.gateup", "v.gateup");
        } else {
            e = Epi{}; e.out = gu; e.ldo = 2 * FF;
            mm(h, D, Ly.gu, Ly.q_gu, Ly.q8_gu, 2 * FF, D, e);
            ptag("p.gateup", "d.gateup", "v.gateup");
            silu_mul(s, gu, act, M, FF);
            ptag("p.silu", "d.silu", "v.silu");
        }
        e = Epi{}; e.res = x; e.res_ld = D; e.out = x; e.ldo = D;
        mm(act, FF, Ly.down, Ly.q_down, Ly.q8_down, D, FF, e);
        ptag("p.down", "d.down", "v.down");
    }
}

// Final norm and lm_head over M rows of x; the argmax ids land in ids (device), and argmax_ids resets argkeys.
// A 4-bit head takes one row at a time, which is all a model without a draft asks of it.
void QasrEngine::logits_argmax(const bf16* x, int M, int* ids, bool draft) {
    const int D = cfg.dec_d;
    bf16* dh = buf<bf16>("dh", (size_t)M * D);
    if (profile) tick(draft ? "d.other" : "v.other");
    rms_norm(s, x, D, w("dec.norm"), dh, M, D, cfg.norm_groups);
    if (profile) tick(draft ? "d.norm" : "v.norm");
    Epi e;
    e.argmax = argkeys;
    if (draft || cfg.q4) gemv_q4(s, dh, q_head, cfg.vocab, D, e);
    else if (cfg.q8) gemm_q8(s, dh, D, q8_embed, M, cfg.vocab, D, e);
    else gemm(s, dh, D, w("dec.embed"), M, cfg.vocab, D, e);
    argmax_ids(s, argkeys, ids, M);
    if (profile) tick(draft ? "d.head" : "v.head");
    if (!draft && dot_id >= 0 && question_id >= 0) {
        if (cfg.q8) {
            pair_logits_q8(s, dh, M, q8_embed, dot_id, question_id, pair, D);
            if (comma_id >= 0) pair_logits_q8(s, dh, M, q8_embed, comma_id, dot_id, comma_pair, D);
        } else {
            pair_logits(s, dh, M, w("dec.embed"), dot_id, question_id, pair, D);
            if (comma_id >= 0) pair_logits(s, dh, M, w("dec.embed"), comma_id, dot_id, comma_pair, D);
        }
        if (profile) tick("v.pair");
    }
}

// How sure the model is, from 0 to 1, that token id comes after row x.
double QasrEngine::likely(const bf16* x, int id) {
    bf16 *dh = buf<bf16>("dh", cfg.dec_d), *scores = buf<bf16>("scores", cfg.vocab);
    rms_norm(s, x, cfg.dec_d, w("dec.norm"), dh, 1, cfg.dec_d, cfg.norm_groups);
    Epi e;
    e.out = scores; e.ldo = cfg.vocab;
    if (cfg.q8) gemm_q8(s, dh, cfg.dec_d, q8_embed, 1, cfg.vocab, cfg.dec_d, e);
    else gemm(s, dh, cfg.dec_d, w("dec.embed"), 1, cfg.vocab, cfg.dec_d, e);
    std::vector<bf16> all(cfg.vocab);
    HIP_OK(hipMemcpyAsync(all.data(), scores, all.size() * sizeof(bf16), hipMemcpyDeviceToHost, s));
    HIP_OK(hipStreamSynchronize(s));
    auto score = [&](int i) { return (double)std::bit_cast<float>((uint32_t)bf16_bits(all[i]) << 16); };
    double sum = 0;
    for (int i = 0; i < cfg.vocab; i++) sum += std::exp(score(i) - score(id));
    return 1 / sum;
}

void QasrEngine::emit_decode_round(bf16* dx, int k, const int* pos_ptr, int pos_val) {
    for (int i = 0; i < k; i++) {
        embed_rows(ids_round + i, nullptr, 0, dx, 1);
        decoder_layers(1, pos_ptr ? i : pos_val + i, nullptr, 0, true, pos_ptr);
        logits_argmax(dx, 1, ids_round + i + 1, true);
    }
    embed_rows(ids_round, nullptr, 0, dx, k + 1);
    decoder_layers(k + 1, pos_ptr ? 0 : pos_val, nullptr, 0, false, pos_ptr);
    logits_argmax(dx, k + 1, ids_ver, false);
}

void QasrEngine::ensure_round_graph(bf16* dx, int k) {
    GraphKey want{
        kv, dx, scratch.at("dh").first, scratch.at("dqkv").first,
        scratch.at("dattn").first, scratch.at("dgu").first, scratch.at("dact").first, kv_pos, k,
    };
    if (round_graph && want == graph_key) return;
    if (round_graph) {
        HIP_OK(hipGraphExecDestroy(round_graph));
        round_graph = nullptr;
    }
    hipGraph_t graph = nullptr;
    HIP_OK(hipStreamBeginCapture(s, hipStreamCaptureModeThreadLocal));
    emit_decode_round(dx, k, dec_pos_d, 0);
    HIP_OK(hipStreamEndCapture(s, &graph));
    HIP_OK(hipGraphInstantiate(&round_graph, graph, nullptr, nullptr, 0));
    (void)hipGraphDestroy(graph);
    graph_key = want;
}

// Whether a recording is over with token t, which then isn't part of it.
bool QasrEngine::ends(const Writing& w, int t) const {
    return t == cfg.eos1 || t == cfg.eos2 || (int)w.out.size() >= w.max_new || is_looping(w.out, w.max_new);
}

// Each kept token records per-mark odds when it is "." or "?" and updates the final-mark odds.
void QasrEngine::keep(Writing& w, int t, const float* logits, const float* comma_logits) {
    const size_t idx = w.out.size();
    w.out.push_back(t);
    if (dot_id < 0 || question_id < 0 || (t != dot_id && t != question_id)) {
        w.question_probability = -1.f;
        return;
    }
    const float l_dot = logits[0], l_q = logits[1];
    w.question_probability = 1.f / (1.f + std::exp(l_dot - l_q));
    const bool comma = comma_id >= 0;
    const float l_comma = comma ? comma_logits[0] : 0.f;
    float mx = std::max(l_dot, l_q);
    if (comma) mx = std::max(mx, l_comma);
    const float e_dot = std::exp(l_dot - mx);
    const float e_q = std::exp(l_q - mx);
    const float e_comma = comma ? std::exp(l_comma - mx) : 0.f;
    const float sum = e_dot + e_q + e_comma;
    if (std::isfinite(sum) && sum > 0.f)
        w.raw_marks.push_back({idx, t == dot_id ? '.' : '?', e_dot / sum, e_q / sum, e_comma / sum});
}

// The first token after what was read in, which also goes to *id* on the card. False: there is none. A model that is told
// the language, in the last *told* rows, writes nothing where it is sure that nobody speaks and would have named none.
bool QasrEngine::begin(Writing& w, const Read& r, int* id) {
    HIP_OK(hipMemsetAsync(argkeys, 0, kMaxRows * 8, s));
    const bf16* language_row = r.last_row - (size_t)r.told * cfg.dec_d;
    if (r.told) {
        logits_argmax(language_row, 1, ids_ver);
        HIP_OK(hipMemcpyAsync(round_io.ids_ver, ids_ver, 4, hipMemcpyDeviceToHost, s));
    }
    logits_argmax(r.last_row, 1, id);
    HIP_OK(hipMemcpyAsync(round_io.ids_round, id, 4, hipMemcpyDeviceToHost, s));
    HIP_OK(hipMemcpyAsync(round_io.pairs, pair, 2 * 4, hipMemcpyDeviceToHost, s));
    HIP_OK(hipMemcpyAsync(round_io.comma_pairs, comma_pair, 2 * 4, hipMemcpyDeviceToHost, s));
    HIP_OK(hipStreamSynchronize(s));
    if (r.told && round_io.ids_ver[0] == nobody_id && likely(language_row, nobody_id) > kSureOfNobody) return false;
    if (ends(w, round_io.ids_round[0])) return false;
    keep(w, round_io.ids_round[0], round_io.pairs, round_io.comma_pairs);
    return true;
}

// Greedy decoding after the prefill. With a draft, each round guesses draft_len tokens with the
// 4-bit copy, then one verify pass over [last, drafts...] checks them all.
void QasrEngine::generate(const Read& r, Writing& w) {
    bf16* dx = buf<bf16>("dx", (size_t)kMaxRows * cfg.dec_d);
    const std::vector<int>& out = w.out;
    const int max_new = w.max_new;
    rounds = accepted = guess_passes = 0;
    if (!begin(w, r, ids_round)) return;
    int pos = r.length, next_seed = w.out[0];
    size_t at_guess = 0;
    int streak = 0;  // tokens in a row that followed the guess
    // After a difference the guess picks up again where the last few tokens appear in it, nearest first.
    auto follow = [&](int t) {
        if (at_guess < guess.size() && guess[at_guess] == t) { at_guess++; streak++; return; }
        for (int n = std::min<int>(3, (int)out.size()); n >= 1; n--) {
            int best = -1;
            for (int i = std::max(0, (int)at_guess - 4); i <= std::min((int)guess.size() - n, (int)at_guess + 8); i++)
                if (std::equal(out.end() - n, out.end(), guess.begin() + i) &&
                    (best < 0 || std::abs(i + n - 1 - (int)at_guess) < std::abs(best + n - 1 - (int)at_guess))) best = i;
            if (best >= 0) { at_guess = best + n; streak = n - 1; return; }
        }
        at_guess = std::min(at_guess + 1, guess.size());
        streak = 0;
    };
    follow(next_seed);
    constexpr int kChain = 4;  // guess passes queued per wait
    std::vector<int> gin, gout;
    std::vector<float> gp, gc;
    while ((int)out.size() < max_new) {
        if (stop && *stop) {
            if (at_guess < guess.size()) tokens.assign(guess.begin() + at_guess, guess.end() - 1);
            break;
        }
        const int left = streak > 0 ? (int)(guess.size() - at_guess) : 0;
        int passes = std::min(kChain, cdiv(left, kMaxRows));
        while (passes > 0 && pos + passes * kMaxRows > (int)kv_pos) passes--;
        if (passes > 0) {
            const int rows = passes * kMaxRows, valid = std::min(rows, left);
            gin.assign(rows, next_seed);
            for (int i = 1; i < valid; i++) gin[i] = guess[at_guess + i - 1];
            gout.resize(rows); gp.resize(2 * rows); gc.resize(2 * rows);
            int* gids = buf<int>("gids", kChain * kMaxRows);
            int* gver = buf<int>("gver", kChain * kMaxRows);
            float* gpair = buf<float>("gpair", 2 * kChain * kMaxRows);
            float* gcomma = buf<float>("gcomma", 2 * kChain * kMaxRows);
            HIP_OK(hipMemcpyAsync(gids, gin.data(), rows * 4, hipMemcpyHostToDevice, s));
            float *const pair0 = pair, *const comma0 = comma_pair;
            for (int j = 0; j < passes; j++) {
                embed_rows(gids + j * kMaxRows, nullptr, 0, dx, kMaxRows);
                decoder_layers(kMaxRows, pos + j * kMaxRows, nullptr, 0);
                pair = gpair + 2 * j * kMaxRows;
                comma_pair = gcomma + 2 * j * kMaxRows;
                logits_argmax(dx, kMaxRows, gver + j * kMaxRows);
            }
            pair = pair0;
            comma_pair = comma0;
            HIP_OK(hipMemcpyAsync(gout.data(), gver, rows * 4, hipMemcpyDeviceToHost, s));
            HIP_OK(hipMemcpyAsync(gp.data(), gpair, 2 * rows * 4, hipMemcpyDeviceToHost, s));
            HIP_OK(hipMemcpyAsync(gc.data(), gcomma, 2 * rows * 4, hipMemcpyDeviceToHost, s));
            HIP_OK(hipStreamSynchronize(s));
            guess_passes += passes;
            for (int r = 0; r < valid; r++) {
                if (r && gin[r] != next_seed) break;  // the guess was wrong here, and so is every row after it
                const int t = gout[r];
                if (ends(w, t)) return;
                keep(w, t, gp.data() + 2 * r, gc.data() + 2 * r);
                follow(t);
                next_seed = t;
                pos++;
            }
            continue;
        }
        const int k = std::min(draft_len, max_new - (int)out.size());
        const bool use_graph = !profile && !no_graph && k == draft_len;
        round_io.pos = pos;
        round_io.seed_id = next_seed;
        HIP_OK(hipMemcpyAsync(dec_pos_d, &round_io.pos, 8, hipMemcpyHostToDevice, s));
        if (use_graph) {
            ensure_round_graph(dx, k);
            HIP_OK(hipGraphLaunch(round_graph, s));
        } else {
            emit_decode_round(dx, k, nullptr, pos);
        }
        HIP_OK(hipMemcpyAsync(round_io.ids_round, ids_round, (k + 1) * 4, hipMemcpyDeviceToHost, s));
        HIP_OK(hipMemcpyAsync(round_io.ids_ver, ids_ver, (k + 1) * 4, hipMemcpyDeviceToHost, s));
        if (dot_id >= 0 && question_id >= 0) {
            HIP_OK(hipMemcpyAsync(round_io.pairs, pair, (k + 1) * 2 * 4, hipMemcpyDeviceToHost, s));
            if (comma_id >= 0)
                HIP_OK(hipMemcpyAsync(round_io.comma_pairs, comma_pair, (k + 1) * 2 * 4, hipMemcpyDeviceToHost, s));
        }
        HIP_OK(hipStreamSynchronize(s));
        int a = 0;
        while (a < k && round_io.ids_round[1 + a] == round_io.ids_ver[a]) a++;
        rounds++;
        accepted += a;
        // Drafts 1..a equal the verified tokens; the verified token after them comes free.
        for (int i = 0; i <= a; i++) {
            const int t = round_io.ids_ver[i];
            if (ends(w, t)) return;
            keep(w, t, round_io.pairs + 2 * i, round_io.comma_pairs + 2 * i);
            follow(t);
        }
        pos += a + 1;
        next_seed = round_io.ids_ver[a];
    }
}

std::string QasrEngine::detokenize(const std::vector<int>& ids) {
    std::string bytes;
    for (int id : ids)
        if (id >= 0 && id < cfg.vocab) bytes.append((const char*)vocab.data() + vocab_off[id], vocab_off[id + 1] - vocab_off[id]);
    trim_incomplete_utf8_tail(bytes);
    std::u32string text = strip(utf8_decode(bytes));
    if (text.empty()) return "";
    text = fix_pattern_repeats(fix_char_repeats(text, 20), 20);
    static const std::u32string marker = U"<asr_text>";
    size_t at = text.find(marker);
    if (at != std::u32string::npos) text = text.substr(at + marker.size());
    return utf8_encode(strip(text));
}

void QasrEngine::build_punctuation_marks(const Writing& w, const std::string& text) {
    const std::vector<int>& out = w.out;
    punctuation_marks = "[]";
    if (w.raw_marks.empty() || text.empty()) return;

    std::string raw;
    std::vector<size_t> tok_byte(out.size());
    for (size_t i = 0; i < out.size(); i++) {
        tok_byte[i] = raw.size();
        const int id = out[i];
        if (id >= 0 && id < cfg.vocab)
            raw.append((const char*)vocab.data() + vocab_off[id], vocab_off[id + 1] - vocab_off[id]);
    }
    trim_incomplete_utf8_tail(raw);
    static const std::string marker = "<asr_text>";
    size_t content_start = 0;
    const size_t at = raw.find(marker);
    if (at != std::string::npos) content_start = at + marker.size();
    auto is_ascii_space = [](unsigned char c) { return c == ' ' || (c >= 0x09 && c <= 0x0d); };
    size_t content_end = raw.size();
    while (content_start < content_end && is_ascii_space((unsigned char)raw[content_start])) content_start++;
    while (content_end > content_start && is_ascii_space((unsigned char)raw[content_end - 1])) content_end--;

    const bool exact = (content_end - content_start == text.size()) &&
                       raw.compare(content_start, content_end - content_start, text) == 0;
    std::vector<size_t> dot_positions, question_positions;
    if (!exact) {
        size_t raw_dots = 0, raw_qs = 0;
        for (size_t i = content_start; i < content_end; i++) {
            if (raw[i] == '.') raw_dots++;
            else if (raw[i] == '?') raw_qs++;
        }
        for (size_t i = 0; i < text.size(); i++) {
            if (text[i] == '.') dot_positions.push_back(i);
            else if (text[i] == '?') question_positions.push_back(i);
        }
        if (raw_dots != dot_positions.size() || raw_qs != question_positions.size()) return;
    }

    std::string json = "[";
    bool first = true;
    size_t scan = content_start, seen_dots = 0, seen_qs = 0;
    for (const RawMark& m : w.raw_marks) {
        if (m.token_idx >= tok_byte.size()) continue;
        const size_t rb = tok_byte[m.token_idx];
        if (rb < content_start || rb >= content_end) continue;
        size_t off = 0;
        if (exact) {
            off = rb - content_start;
        } else {
            while (scan < rb) {
                if (raw[scan] == '.') seen_dots++;
                else if (raw[scan] == '?') seen_qs++;
                scan++;
            }
            const auto& positions = m.ch == '.' ? dot_positions : question_positions;
            const size_t ord = m.ch == '.' ? seen_dots : seen_qs;
            if (ord >= positions.size()) continue;
            off = positions[ord];
        }
        if (off >= text.size() || text[off] != m.ch) continue;
        const bool is_final = (off + 1 == text.size());
        char item[160];
        std::snprintf(
            item, sizeof item,
            "%s{\"offset\":%zu,\"mark\":\"%c\",\"p_dot\":%.4f,\"p_question\":%.4f,\"p_comma\":%.4f,\"is_final\":%s}",
            first ? "" : ",", off, m.ch, m.p_dot, m.p_question, m.p_comma, is_final ? "true" : "false");
        json += item;
        first = false;
    }
    json += "]";
    punctuation_marks = std::move(json);
}

// The text of a recording that has ended. Its tokens, marks and odds are the ones the caller can ask for next.
std::string QasrEngine::finish(Writing&& w) {
    written = std::move(w);
    const std::string text = detokenize(written.out);
    build_punctuation_marks(written, text);
    return text;
}

// Reads a recording in, up to its first word: into the cache of *line*, or into one that is large enough for the whole
// call. No last_row: too long for that line.
QasrEngine::Read QasrEngine::read_in(const float* pcm, int n, const std::vector<int>& pre, const std::vector<int>& suf,
                                     const Line* line) {
    prof_marks.clear();
    prof_used = 0;
    const int n_eff = std::max(n, 8000);
    const int frames = n_eff / 160, fpad = cdiv(frames, 100) * 100, chunks = fpad / 100;
    // Devanagari takes ~2-3x more BPE tokens per word than English, so leave safe headroom per second.
    const int want_new = (int)(n / 16000.0 * 16) + 64;

    // Packed encoder positions: each chunk keeps (len-1)/2+1 three times over of its 13 slots.
    std::vector<int> out_map(chunks * 13, -1);
    int T = 0;
    for (int c = 0; c < chunks; c++) {
        int len = std::min(100, frames - c * 100);
        for (int k = 0; k < 3; k++) len = len > 0 ? (len - 1) / 2 + 1 : 0;
        for (int t = 0; t < len; t++) out_map[c * 13 + t] = T++;
    }
    std::vector<AttnTile> tiles;
    for (int ws = 0; ws < T; ws += 104) {
        const int we = std::min(T, ws + 104);
        for (int q = ws; q < we; q += 16) tiles.push_back({q, std::min(q + 16, we), ws, we});
    }
    const int n_enc_tiles = (int)tiles.size();
    const int L = (int)pre.size() + T + (int)suf.size();
    if (line && L + 64 > line_room) return Read{T, L};
    // Prefill tiles per row chunk, query rows relative to the chunk; causal masking uses pos_off.
    std::vector<int> chunk_tiles;
    for (int r0 = 0; r0 < L; r0 += kPrefillRows) {
        const int rows_here = std::min(kPrefillRows, L - r0);
        chunk_tiles.push_back((int)tiles.size());
        for (int q = 0; q < rows_here; q += 16) tiles.push_back({q, std::min(q + 16, rows_here), 0, INT_MAX});
    }
    std::vector<int> ids(pre);
    ids.resize(pre.size() + T, -1);
    ids.insert(ids.end(), suf.begin(), suf.end());

    // Scratch, sized before any kernel runs so growing it never stalls mid-stream.
    float* pcm_d = buf<float>("pcm", n_eff);
    float* mel_scratch = buf<float>("mel", (size_t)frames * 128);
    bf16* melT = buf<bf16>("melT", (size_t)128 * fpad);
    const int batch = std::min(chunks, kChunkBatch);
    bf16* c1 = buf<bf16>("c1", (size_t)batch * 3200 * 480);
    bf16* c2 = buf<bf16>("c2", (size_t)batch * 800 * 480);
    bf16* c3 = buf<bf16>("c3", (size_t)batch * 208 * 480);
    int* map_d = buf<int>("outmap", out_map.size());
    AttnTile* tiles_d = buf<AttnTile>("tiles", tiles.size());
    int* ids_d = buf<int>("ids", ids.size());
    const int ED = cfg.enc_d, DD = cfg.dec_d, KVW = cfg.kv_w();
    buf<bf16>("ex", (size_t)T * ED);
    buf<bf16>("aemb", (size_t)T * DD);
    if (cfg.adapter) {
        buf<bf16>("aout", (size_t)T * cfg.enc_out);
        buf<bf16>("ah", (size_t)T * cfg.enc_out);
        buf<bf16>("a1", (size_t)T * DD);
    }
    const size_t rows = std::max(std::min(L, kPrefillRows), kMaxRows);
    buf<bf16>("dx", rows * DD);
    const int kv_room = kMaxSplits * kSplitKeys - L - kMaxRows - 1;
    if (kv_room < 64) throw std::runtime_error("audio too long");
    const int max_new = std::min(want_new, kv_room);
    if (line) {
        kv = line->kv;
        kv_pos = line_room;
    } else {
        // Sized once for the whole call: growing it mid-decode needs old and new copies at once, and when
        // VRAM is short Windows places the new one in system memory, which halves decode speed.
        kv = buf<bf16>("kv", ((size_t)L + max_new + kMaxRows + 1) * KVW * 2 * cfg.dec_layers);
        kv_pos = scratch.at("kv").second / (2 * (size_t)cfg.dec_layers * KVW * sizeof(bf16));
    }
    for (const char* name : {"eh", "eattn"}) buf<bf16>(name, (size_t)T * ED);
    buf<bf16>("eqkv", (size_t)T * 3 * ED);
    buf<bf16>("ef", (size_t)T * cfg.enc_ffn);
    buf<bf16>("dh", rows * DD);
    buf<bf16>("dqkv", rows * cfg.qkv_w());
    buf<bf16>("dattn", rows * cfg.q_w());
    buf<bf16>("dgu", rows * 2 * cfg.dec_ffn);
    buf<bf16>("dact", rows * cfg.dec_ffn);

    std::vector<float> padded(pcm, pcm + n);
    padded.resize(n_eff, 0.f);
    HIP_OK(hipMemcpyAsync(pcm_d, padded.data(), n_eff * 4, hipMemcpyHostToDevice, s));
    HIP_OK(hipMemcpyAsync(map_d, out_map.data(), out_map.size() * 4, hipMemcpyHostToDevice, s));
    HIP_OK(hipMemcpyAsync(tiles_d, tiles.data(), tiles.size() * sizeof(AttnTile), hipMemcpyHostToDevice, s));
    HIP_OK(hipMemcpyAsync(ids_d, ids.data(), ids.size() * 4, hipMemcpyHostToDevice, s));

    // Phase boundaries sync the stream: a few microseconds each, and the times are then exact.
    Clock::time_point mark[4];
    auto phase = [&](int i) { HIP_OK(hipStreamSynchronize(s)); mark[i] = Clock::now(); };
    phase(0);
    log_mel(s, pcm_d, n_eff, frames, fpad, tables, filters, mel_scratch, gmax, melT);
    bf16* x = buf<bf16>("ex", (size_t)T * ED);
    for (int c0 = 0; c0 < chunks; c0 += kChunkBatch) {
        const int nb = std::min(kChunkBatch, chunks - c0);
        conv1(s, melT, fpad, c0, nb, w("enc.conv1.w"), w("enc.conv1.b"), c1);
        Epi e;
        e.bias = w("enc.conv2.b"); e.act = ACT_GELU; e.out = c2; e.ldo = 480;
        conv3x3_480(s, c1, nb, 64, 50, w("enc.conv2.w"), 480, e);
        e = Epi{}; e.bias = w("enc.conv3.b"); e.act = ACT_GELU; e.row_map = conv3_map; e.out = c3; e.ldo = 480;
        conv3x3_480(s, c2, nb, 32, 25, w("enc.conv3.w"), 480, e);
        e = Epi{}; e.res = pos13; e.res_ld = ED; e.res_mod = 13; e.row_map = map_d + c0 * 13; e.out = x; e.ldo = ED;
        linear_enc(c3, 7680, "enc.conv_out.w", nb * 13, ED, 7680, e);
    }
    phase(1);
    encoder(T, tiles_d, n_enc_tiles);
    phase(2);

    bf16* dx = buf<bf16>("dx", rows * DD);
    int last_rows = 0;
    for (int c = 0, r0 = 0; r0 < L; c++, r0 += kPrefillRows) {
        last_rows = std::min(kPrefillRows, L - r0);
        embed_rows(ids_d + r0, buf<bf16>("aemb", 1), (int)pre.size() - r0, dx, last_rows);
        if (last_rows <= kMaxRows) decoder_layers(last_rows, r0, nullptr, 0);
        else decoder_layers(last_rows, r0, tiles_d + chunk_tiles[c], cdiv(last_rows, 16));
    }
    phase(3);
    Read r{T, L, max_new, dx + (size_t)(last_rows - 1) * DD};
    r.told = suf.size() > 2 && suf.back() == asr_text_id && last_rows > 2 ? 2 : 0;
    for (int i = 0; i < 3; i++) r.ms[i] = std::chrono::duration<double, std::milli>(mark[i + 1] - mark[i]).count();
    return r;
}

std::string QasrEngine::transcribe(const float* pcm, int n, const std::vector<int>& pre, const std::vector<int>& suf) {
    const auto t0 = Clock::now();
    punctuation_marks = "[]";
    written = {};
    tokens.clear();
    const Read r = read_in(pcm, n, pre, suf);
    const auto t_write = Clock::now();
    Writing w{r.max_new};
    generate(r, w);
    HIP_OK(hipStreamSynchronize(s));
    const double write_ms = ms_since(t_write);
    tokens.insert(tokens.begin(), w.out.begin(), w.out.end());
    if (scratch.at("kv").second > kKvKeepBytes) {
        if (round_graph) {
            (void)hipGraphExecDestroy(round_graph);
            round_graph = nullptr;
        }
        HIP_OK(hipFree(scratch.at("kv").first));
        scratch.erase("kv");
    }
    const std::string text = finish(std::move(w));
    char msg[320];
    std::snprintf(msg, sizeof msg,
                  "{\"stem_ms\":%.2f,\"encoder_ms\":%.2f,\"prefill_ms\":%.2f,\"decode_ms\":%.2f,\"total_ms\":%.2f,"
                  "\"audio_tokens\":%d,\"tokens\":%zu,\"rounds\":%d,\"accepted\":%d,\"guess_passes\":%d}",
                  r.ms[0], r.ms[1], r.ms[2], write_ms, ms_since(t0), r.audio_tokens, written.out.size(), rounds, accepted,
                  guess_passes);
    stats = msg;
    if (profile && prof_marks.size() > 1) {
        std::vector<std::pair<std::string, double>> totals;
        for (size_t i = 1; i < prof_marks.size(); i++) {
            float dt = 0.f;
            if (hipEventElapsedTime(&dt, prof_marks[i - 1].ev, prof_marks[i].ev) != hipSuccess) continue;
            const char* tag = prof_marks[i].tag;
            bool found = false;
            for (auto& p : totals) {
                if (p.first == tag) { p.second += dt; found = true; break; }
            }
            if (!found) totals.push_back({tag, dt});
        }
        stats.pop_back();
        for (auto& p : totals) stats += ",\"" + p.first + "\":" + std::to_string(p.second);
        stats += "}";
    }
    return text;
}

// Where the rows of a pass over the lines keep their keys and values in one layer. A row without a line writes to a
// place nobody reads.
Rows QasrEngine::line_rows(int layer) {
    const size_t KVW = cfg.kv_w(), plane = (size_t)line_room * KVW;
    bf16* nowhere = buf<bf16>("nowhere", 2 * KVW);
    Rows at{};
    for (int r = 0; r < kMaxRows; r++) {
        const bool live = r < (int)lines.size() && lines[r].number >= 0;
        at.k[r] = live ? lines[r].kv + 2 * layer * plane : nowhere;
        at.v[r] = at.k[r] + (live ? plane : KVW);
        at.pos[r] = live ? lines[r].pos : 0;
    }
    return at;
}

// A cache for each of kMaxRows lines, or, when a long names list is in the *prompt*, for fewer lines with more positions
// each in the same memory. In blocks of their own: one of over 1 GB ends up in the PC's memory on AMD.
// 1: they are there. 0: the lines in shorter ones have to end first. -2: there is no memory for more than one line.
int QasrEngine::make_room_for_lines(int prompt) {
    const int room = std::max(kLineRoom, prompt + kLineOwn), places = kMaxRows * kLineRoom / room;
    if (places < 2) return -2;
    if (!lines.empty() && room <= line_room) return 1;
    for (const Line& line : lines)
        if (line.number >= 0) return 0;
    free_lines();
    const size_t bytes = (size_t)room * cfg.kv_w() * 2 * cfg.dec_layers * sizeof(bf16);
    if (!card_has_room_for(places * bytes)) return -2;
    for (int r = 0; r < places; r++) {
        void* p = nullptr;
        if (hipMalloc(&p, bytes) != hipSuccess) {
            free_lines();
            return -2;
        }
        lines.push_back(Line{(bf16*)p});
    }
    line_room = room;
    HIP_OK(hipMemsetAsync(buf<int>("line_ids", kMaxRows), 0, kMaxRows * 4, s));  // a pass reads them all
    return 1;
}

// Reads one more line in beside the others. 1: done. 0: there is no place for it until others have ended. -2: it has to
// be transcribed on its own, because it is too long or the card has no memory for it.
int QasrEngine::begin_line(int number, const float* pcm, int n, const std::vector<int>& pre, const std::vector<int>& suf) {
    if (cfg.q4) return -2;
    if (const int there = make_room_for_lines((int)(pre.size() + suf.size())); there != 1) return there;
    size_t i = 0;
    while (i < lines.size() && lines[i].number >= 0) i++;
    if (i == lines.size()) return 0;
    Line& line = lines[i];
    const Read r = read_in(pcm, n, pre, suf, &line);
    if (!r.last_row) return -2;
    line.w = Writing{r.max_new};
    line.ended = !begin(line.w, r, buf<int>("line_ids", kMaxRows) + i);
    line.pos = r.length;
    line.number = number;
    char msg[160];
    std::snprintf(msg, sizeof msg, "{\"stem_ms\":%.2f,\"encoder_ms\":%.2f,\"prefill_ms\":%.2f,\"audio_tokens\":%d}", r.ms[0],
                  r.ms[1], r.ms[2], r.audio_tokens);
    stats = msg;
    return 1;
}

// One pass: the next token of every line in the first *rows* places. The check passes' kernels write it, which take two
// rows and up, so a line comes out as it does alone.
void QasrEngine::write_lines(int rows) {
    bf16* dx = buf<bf16>("dx", (size_t)kMaxRows * cfg.dec_d);
    int* ids = buf<int>("line_ids", kMaxRows);
    embed_rows(ids, nullptr, 0, dx, rows);
    decoder_layers(rows, 0, nullptr, 0, false, nullptr, true);
    logits_argmax(dx, rows, ids);
    HIP_OK(hipMemcpyAsync(round_io.ids_ver, ids, rows * 4, hipMemcpyDeviceToHost, s));
    HIP_OK(hipMemcpyAsync(round_io.pairs, pair, rows * 2 * 4, hipMemcpyDeviceToHost, s));
    HIP_OK(hipMemcpyAsync(round_io.comma_pairs, comma_pair, rows * 2 * 4, hipMemcpyDeviceToHost, s));
    HIP_OK(hipStreamSynchronize(s));
    line_passes++;
    for (int r = 0; r < rows && r < (int)lines.size(); r++) {
        Line& line = lines[r];
        if (line.number < 0) continue;
        line.pos++;
        line.ended = ends(line.w, round_io.ids_ver[r]);
        if (!line.ended) keep(line.w, round_io.ids_ver[r], round_io.pairs + 2 * r, round_io.comma_pairs + 2 * r);
    }
}

// Goes on until a line ends. 1: its number and text. -2: its number, but it outgrew its cache and has to be transcribed
// on its own. 0: no line is left, or *until* isn't 0 any more.
int QasrEngine::next_line(const volatile int* until, int& number, std::string& text) {
    for (;;) {
        int rows = 0;
        for (Line& line : lines) {
            if (line.number < 0) continue;
            if (line.ended || line.pos == line_room) {
                number = std::exchange(line.number, -1);
                if (!line.ended) return -2;
                text = finish(std::move(line.w));
                stats = "{\"tokens\":" + std::to_string(written.out.size()) + ",\"passes\":" + std::to_string(line_passes) + "}";
                return 1;
            }
            rows = (int)(&line - lines.data()) + 1;
        }
        if (!rows || (until && *until)) return 0;
        write_lines(std::max(rows, 2));
    }
}

void QasrEngine::free_lines() {
    HIP_OK(hipStreamSynchronize(s));
    for (Line& line : lines) HIP_OK(hipFree(line.kv));
    lines.clear();
}

extern "C" {

QASR_API QasrEngine* qasr_load(const char* path, char* err, int err_len) {
    auto* e = new QasrEngine();
    try {
        if (GetFileAttributesA(path) == INVALID_FILE_ATTRIBUTES) e->open_card();  // how Skryb tries a new card, in a process of its own
        e->load(path);
        return e;
    } catch (const std::exception& x) {
        if (err && err_len > 0) std::snprintf(err, err_len, "%s", x.what());
        qasr_free(e);
        return nullptr;
    }
}

QASR_API int qasr_transcribe(QasrEngine* e, const float* pcm, int samples, char* text, int text_len) {
    try {
        const std::string t = e->transcribe(pcm, samples);
        if ((int)t.size() >= text_len) throw std::runtime_error("text buffer too small");
        std::memcpy(text, t.c_str(), t.size() + 1);
        return (int)t.size();
    } catch (const std::exception& x) {
        if (text && text_len > 0) std::snprintf(text, text_len, "%s", x.what());
        return -1;
    }
}

QASR_API int qasr_transcribe_prompted(QasrEngine* e, const float* pcm, int samples, const int* prefix, int prefix_len,
                                      const int* suffix, int suffix_len, char* text, int text_len) {
    try {
        const std::vector<int> pre(prefix, prefix + prefix_len), suf(suffix, suffix + suffix_len);
        const std::string t = e->transcribe(pcm, samples, pre, suf);
        if ((int)t.size() >= text_len) throw std::runtime_error("text buffer too small");
        std::memcpy(text, t.c_str(), t.size() + 1);
        return (int)t.size();
    } catch (const std::exception& x) {
        if (text && text_len > 0) std::snprintf(text, text_len, "%s", x.what());
        return -1;
    }
}

QASR_API int qasr_transcribe_guess(QasrEngine* e, const float* pcm, int samples, const int* prefix, int prefix_len,
                                   const int* suffix, int suffix_len, int* guess, int* guess_len, int guess_cap,
                                   const int* stop, char* text, int text_len) {
    e->guess.assign(guess, guess + *guess_len);
    if (*guess_len) e->guess.push_back(e->cfg.eos1);
    e->stop = stop;
    const int n = qasr_transcribe_prompted(e, pcm, samples, prefix, prefix_len, suffix, suffix_len, text, text_len);
    e->stop = nullptr;
    e->guess.clear();
    *guess_len = std::min<int>(guess_cap, (int)e->tokens.size());
    std::copy_n(e->tokens.begin(), *guess_len, guess);
    return n;
}

QASR_API int qasr_line_begin(QasrEngine* e, int number, const float* pcm, int samples, const int* prefix, int prefix_len,
                             const int* suffix, int suffix_len, char* err, int err_len) {
    try {
        return e->begin_line(number, pcm, samples, {prefix, prefix + prefix_len}, {suffix, suffix + suffix_len});
    } catch (const std::exception& x) {
        std::snprintf(err, err_len, "%s", x.what());
        return -1;
    }
}

QASR_API int qasr_line_next(QasrEngine* e, const int* until, int* number, char* text, int text_len) {
    try {
        std::string t;
        *number = -1;
        if (e->next_line(until, *number, t) < 0) return -2;
        if ((int)t.size() >= text_len) throw std::runtime_error("text buffer too small");
        std::memcpy(text, t.c_str(), t.size() + 1);
        return (int)t.size();
    } catch (const std::exception& x) {
        std::snprintf(text, text_len, "%s", x.what());
        return -1;
    }
}

QASR_API void qasr_lines_free(QasrEngine* e) {
    try {
        e->free_lines();
    } catch (const std::exception&) {
    }
}

QASR_API const char* qasr_stats(QasrEngine* e) { return e->stats.c_str(); }

QASR_API float qasr_question_probability(QasrEngine* e) { return e->written.question_probability; }

QASR_API const char* qasr_punctuation_marks(QasrEngine* e) { return e ? e->punctuation_marks.c_str() : "[]"; }

QASR_API void qasr_free(QasrEngine* e) {
    if (!e) return;
    (void)hipDeviceSynchronize();
    if (e->round_graph) (void)hipGraphExecDestroy(e->round_graph);
    for (hipEvent_t ev : e->prof_pool) if (ev) (void)hipEventDestroy(ev);
    for (auto& kv : e->scratch) (void)hipFree(kv.second.first);
    for (auto& line : e->lines) (void)hipFree(line.kv);
    for (void* p : e->q4_mem) (void)hipFree(p);
    if (e->fixed_mem) (void)hipFree(e->fixed_mem);
    if (e->s) (void)hipStreamDestroy(e->s);
    delete e;
}

}  // extern "C"
