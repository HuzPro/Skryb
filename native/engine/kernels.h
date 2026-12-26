#pragma once
#include "gpu.h"

#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>

#define HIP_OK(x)                                                                                      \
    do {                                                                                               \
        hipError_t e_ = (x);                                                                           \
        if (e_ != hipSuccess) throw std::runtime_error(std::string(#x) + ": " + hipGetErrorString(e_)); \
    } while (0)

// As PyTorch rounds.
inline uint16_t to_bf16_bits(float v) {
    uint32_t u;
    std::memcpy(&u, &v, 4);
    return (uint16_t)((u + 0x7fff + ((u >> 16) & 1)) >> 16);
}

enum { ACT_NONE = 0, ACT_GELU = 1, ACT_SILU = 2, ACT_RELU = 3 };

// What a matrix product does with each fp32 result before it is stored.
// Rounding follows PyTorch bf16: bias joins the fp32 sum, then each later op
// (activation, residual add) rounds to bf16 again.
struct Epi {
    const bf16* bias = nullptr;
    const bf16* res = nullptr;     // added after rounding; may alias out
    int res_ld = 0;
    int res_mod = 0;               // residual row = row % res_mod when set
    int act = ACT_NONE;
    float scale = 1.f;             // applied after the activation, before the residual
    const int* row_map = nullptr;  // output row per input row, -1 drops it
    bf16* out = nullptr;
    int ldo = 0;
    unsigned long long* argmax = nullptr;  // instead of storing: per-row (bf16 value, lowest index) max
    int silu_gate = 0;  // when set, W has 2*N rows [gate; up] and out stores silu(bf16(gate)) * bf16(up)
};

struct AttnTile { int q0, q1, k0, k1; };

struct AttnArgs {
    const bf16* q; int q_rs, q_hs;
    const bf16* k; int k_rs, k_hs;
    const bf16* v; int v_rs, v_hs;
    bf16* o; int o_rs, o_hs;
    int group;          // query heads per kv head
    const AttnTile* tiles;
    int n_tiles, n_heads;
    int causal, pos_off;  // causal: key <= query row + pos_off
    float scale;
    // Split-key mode: each tile writes unnormalised fp32 partials ([tile][head][16 rows]) for attention_combine.
    float* part_o = nullptr;
    float* part_ml = nullptr;
};

// A pass over several texts at once: row r is the next token of a text of its own, at position pos[r] of it, and that
// text's keys and values start at k[r] and v[r].
struct Rows { bf16 *k[8], *v[8]; int pos[8]; };

// 4-bit weights (the speculative draft, and the main weights of a model packed in 4 bits): per row, groups of
// 32 along K, nibble = q + 8, fp16 scale.
struct Q4 { const uint4* q; const f16* s; };
// 8-bit weights: per row, groups of 32 along K, signed int8 in [-127, 127], fp16 scale.
struct Q8 { const int8_t* q; const f16* s; };
// The longest row gemv_q4 stages: kept for callers referencing the old constant.
constexpr int kMaxQ4K = 10240;

// An engine's own stream on the card, and what its split products are added up in. Several engines of one DLL can be at work at the same
// time, so none of that is shared. It lasts as long as the engine, and is given back once the card is done with it.
class Stream {
   public:
    Stream() = default;
    Stream(const Stream&) = delete;
    ~Stream();
    void open();
    operator hipStream_t() const { return s; }
    float* parts(size_t floats) const;

   private:
    hipStream_t s = nullptr;
    float* room = nullptr;
};

// Ends and discards an in-progress stream capture if an exception unwinds before finish().
struct CaptureGuard {
    hipStream_t s;
    bool active = false;
    explicit CaptureGuard(hipStream_t stream) : s(stream) {
        HIP_OK(hipStreamBeginCapture(s, hipStreamCaptureModeThreadLocal));
        active = true;
    }
    CaptureGuard(const CaptureGuard&) = delete;
    CaptureGuard& operator=(const CaptureGuard&) = delete;
    hipGraph_t finish() {
        hipGraph_t g = nullptr;
        active = false;
        HIP_OK(hipStreamEndCapture(s, &g));
        return g;
    }
    ~CaptureGuard() {
        if (active) {
            hipGraph_t g = nullptr;
            (void)hipStreamEndCapture(s, &g);
            if (g) (void)hipGraphDestroy(g);
        }
    }
};

// C[M][N] = A[M][K] * W[N][K]^T, K a multiple of 32 (8 when M <= 8).
void gemm(const Stream& s, const bf16* A, int lda, const bf16* W, int M, int N, int K, const Epi& e);
// The same for up to 64 rows, as fp32 [M][N]: a token's score, say, with every digit it has.
void gemm_f32(hipStream_t s, const bf16* A, int lda, const bf16* W, int M, int N, int K, float* out);
// C[M][N] = A[M][K] * dequant(W)[N][K]^T, K a multiple of 32.
void gemm_q8(const Stream& s, const bf16* A, int lda, const Q8& W, int M, int N, int K, const Epi& e);
// The same from 4-bit weights, unpacked inside the kernel.
void gemm_q4(const Stream& s, const bf16* A, int lda, const Q4& W, int M, int N, int K, const Epi& e);
// 3x3 stride-2 pad-1 conv over channels-last [chunk][ih][iw][480] input, as an implicit GEMM.
void conv3x3_480(const Stream& s, const bf16* in, int chunks, int ih, int iw, const bf16* W, int N, const Epi& e);
// Kernel-3 pad-1 1D conv over channels-last [t_in][C] input as an implicit GEMM: W is [N][K] with
// k = tap * C + ci, zero past 3 * C (K rounded up to 32); output row t reads input rows stride * t - 1 + tap.
void conv1d_k3(const Stream& s, const bf16* in, int t_in, int C, int stride, const bf16* W, int M, int N, int K, const Epi& e);
// First conv (1 input channel) straight from the log-mel, channels-last [chunk][64][50][480] out, GELU applied.
void conv1(hipStream_t s, const bf16* melT, int fpad, int chunk0, int chunks, const bf16* w, const bf16* b, bf16* out);
// Whisper-style log-mel: out [128][fpad] bf16, frames >= frames are zero.
void log_mel(hipStream_t s, const float* pcm, int n, int frames, int fpad, const float* tables,
             const float* filters, float* scratch, unsigned* gmax, bf16* melT);
void layer_norm(hipStream_t s, const bf16* x, const bf16* w, const bf16* b, bf16* y, int rows, int d);
// groups > 1 normalises each d / groups wide slice of a row on its own (a grouped RMSNorm).
void rms_norm(hipStream_t s, const bf16* x, int ldx, const bf16* w, bf16* y, int rows, int d, int groups = 1);
// Rope over q_heads query and kv_heads key heads, after a per-head RMSNorm when qn is set; keys and
// values go to the caches. When pos_ptr is set, pos0 is read on device as (*pos_ptr + pos0) for graph replay.
// Heads are 128 wide, or 96 or 160 with a qn.
void qk_norm_rope(hipStream_t s, bf16* qkv, const bf16* qn, const bf16* kn, bf16* kc, bf16* vc,
                  int rows, int pos0, const float* inv_freq, int q_heads = 16, int kv_heads = 8,
                  const int* pos_ptr = nullptr, int head_dim = 128);
// The same for rows of several texts, with heads of 128.
void qk_norm_rope(hipStream_t s, bf16* qkv, const bf16* qn, const bf16* kn, const Rows& at, int rows,
                  const float* inv_freq, int q_heads, int kv_heads);
// Heads 64, 96, 128 or 160 wide.
void attention(hipStream_t s, const AttnArgs& a, int head_dim);
// Per-head RMSNorm in place on q[rows][heads][head_dim], without RoPE (for cross-attention queries).
void head_rms_norm(hipStream_t s, bf16* q, const bf16* qn, int rows, int heads, int head_dim = 128);
// Split-key cross-attention for M <= 8 query rows (head_dim = 128) against [0, kv_len) keys/values.
// When kv_len_ptr is set, kv_len is read on device for CUDA graph replay across varying clip lengths.
void cross_attention_fused(hipStream_t s, const AttnArgs& a, int rows, int kv_len, const int* kv_len_ptr = nullptr);
// Split-key cross-attention for rows of several texts: row r reads at.k[r], at.v[r] of length at.pos[r].
void cross_attention_apart(hipStream_t s, const AttnArgs& a, const Rows& at, int rows);
// Split-key causal decode attention (16 splits, shared KV across rows) for M <= 8, head_dim = 128.
// Uses a.part_o ([16][heads][M][128]) and a.part_ml ([16][heads][M][2]); reads pos from (*pos_ptr + pos_off).
constexpr int kDecSplits = 16;
void decode_attention(hipStream_t s, const AttnArgs& a, int rows, const int* pos_ptr = nullptr);
// The same for rows of several texts, each comes out bit for bit as it would alone. a.k and a.v aren't used.
void decode_attention(hipStream_t s, const AttnArgs& a, const Rows& at, int rows);
// Merges split-key partials for rows [0, rows) into a.o.
void attention_combine(hipStream_t s, const AttnArgs& a, int rows, int splits, int head_dim = 128);
// The same where every row has *splits* tiles of its own, for keys nobody else looks at: tile split * rows + row is row's. Heads of 128.
void attention_combine_apart(hipStream_t s, const AttnArgs& a, int rows, int splits);
void quantize_q4(hipStream_t s, const bf16* w, int N, int K, uint4* q, f16* scale);
void quantize_q4_from_q8(hipStream_t s, const Q8& w, int N, int K, uint4* q, f16* scale);
// One activation row times 4-bit weights, same epilogue rules as gemm.
void gemv_q4(hipStream_t s, const bf16* x, const Q4& w, int N, int K, const Epi& e);
void silu_mul(hipStream_t s, const bf16* gu, bf16* out, int rows, int d);
// Decoder input rows: ids[r] >= 0 takes that embedding row, -1 takes the next audio row.
void embed(hipStream_t s, const int* ids, const bf16* table, const bf16* audio, int audio_start, bf16* out, int rows, int d);
void embed_q4(hipStream_t s, const int* ids, const Q4& table, const bf16* audio, int audio_start, bf16* out, int rows, int d);
void embed_q8(hipStream_t s, const int* ids, const Q8& table, const bf16* audio, int audio_start, bf16* out, int rows, int d);
void argmax_ids(hipStream_t s, unsigned long long* keys, int* ids, int rows);
// fp32 logits of two tokens for each of M normalised rows: out[2 m + j] = x[m] . W[id_j].
void pair_logits(hipStream_t s, const bf16* x, int M, const bf16* W, int id0, int id1, float* out, int d = 2048);
void pair_logits_q8(hipStream_t s, const bf16* x, int M, const Q8& W, int id0, int id1, float* out, int d = 2048);
// Opens *s* and, once per DLL, card and driver, runs gpu_self_check. In engine.hip.
void open_card(Stream& s);
// How much more of the card's memory Windows lets Skryb use now, or -1 if it doesn't say. Beyond its share, Windows moves some
// of it to the PC's own memory, where the card reads it six times slower. HIP and CUDA know nothing of the other programs. In engine.hip.
long long room_on_card();
// Runs the GEMM paths and attention on small random inputs against a CPU reference; empty when they agree,
// else what was off. Engines call it at load, so a GPU these kernels misbehave on refuses to load instead of
// transcribing nonsense.
std::string gpu_self_check(const Stream& s);
