//! Native Whisper-large-v3-turbo encoder-decoder inference for Roman Urdu Apex.

use std::fs;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use rayon::prelude::*;

pub(crate) fn whisper_pool() -> &'static rayon::ThreadPool {
    static POOL: OnceLock<rayon::ThreadPool> = OnceLock::new();
    POOL.get_or_init(|| {
        let threads = std::thread::available_parallelism().map_or(4, |n| n.get()).clamp(1, 16);
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .thread_name(|i| format!("skryb-whisper-{i}"))
            .build()
            .expect("build whisper thread pool")
    })
}
use serde::Deserialize;

use crate::error::{Result, UrduError};
use crate::mel::{ENCODER_WINDOW_FRAMES, N_MELS, SAMPLE_RATE, log_mel_spectrogram};
use crate::safetensors::{Bf16Buf, DType, SafetensorsReader, bf16_to_f32, f32_to_bf16};
use crate::tokenizer::{WhisperGenerationConfig, WhisperTokenizer};

/// Canonical model identifier matching the Skryb model catalog.
pub const ROMAN_URDU_MODEL_NAME: &str = "whisper-hindi2hinglish-apex";
/// HuggingFace repository ID for Oriserve's Whisper-large-v3-turbo fine-tune.
pub const ROMAN_URDU_REPO_ID: &str = "Oriserve/Whisper-Hindi2Hinglish-Apex";
/// Pinned snapshot revision SHA for the Roman Urdu model.
pub const ROMAN_URDU_REVISION: &str = "f3214eed20b4e4d4144e739982d911f87b9cb223";
/// Approximate model download size in megabytes.
pub const ROMAN_URDU_SIZE_MB: u32 = 1624;
/// Meeting languages routed through the Roman Urdu model first.
pub const URDU_LANGUAGES: &[&str] = &["ur", "auto"];

const LAYER_NORM_EPS: f32 = 1e-5;
const GEMM_KC: usize = 256;
const GEMM_NC_AVX2: usize = 128;
const GEMM_NC_AVX512: usize = 256;
const GEMM_NR: usize = 16;
const GEMM_NR_512: usize = 32;
const GEMM_MR: usize = 6;
const GEMM_MR_512: usize = 8;
const GEMM_MC: usize = 48;
const GEMM_MC_512: usize = 64;
const SINGLE_TOKEN_LOOP_LIMIT: usize = 16;
const CYCLE_REPEAT_LIMIT: usize = 8;

/// Backend abstraction allowing either native CPU Whisper or an NPU backend to serve Roman Urdu ASR.
pub trait RomanUrduBackend: Send {
    /// Transcribes mono 16 kHz PCM samples into a single trimmed Roman Urdu line.
    fn transcribe(&mut self, samples_16khz: &[f32]) -> Result<String>;

    /// Human-readable device label (`"cpu"`, `"npu"`, etc.).
    fn device_name(&self) -> &str {
        "cpu"
    }
}

/// Whisper's arithmetic where it isn't the processor's, as on a graphics card.
pub trait WhisperEngine: Send {
    /// Takes in the features of 30 s of sound, band after band.
    fn listen(&mut self, mel: &[f32]) -> Result<()>;

    /// Reads `tokens` from position `start` on and fills in every token's score for coming next.
    fn read(&mut self, tokens: &[u32], start: usize, scores: &mut Vec<f32>) -> Result<()>;
}

/// What a `WhisperEngine` loads: the downloaded weights, all in bf16, and where in the file each tensor lies.
pub struct WhisperFile {
    pub path: PathBuf,
    pub config: WhisperConfig,
    pub tensors: Vec<(String, Range<u64>)>,
}

impl WhisperFile {
    fn from_snapshot(snapshot_dir: &Path) -> Result<Self> {
        let config = WhisperConfig::from_snapshot(snapshot_dir)?;
        let path = snapshot_dir.join("model.safetensors");
        let reader = SafetensorsReader::open(&path)?;
        let mut tensors = Vec::new();
        for name in reader.names() {
            let info = reader.info(name)?;
            if info.dtype != DType::BF16 {
                return Err(UrduError::Model(format!("{name} is in {}, not in BF16", info.dtype.as_str())));
            }
            tensors.push((name.to_owned(), info.data_start..info.data_start + info.byte_len as u64));
        }
        Ok(Self { path, config, tensors })
    }
}

/// Resolves the pinned cached snapshot path for Roman Urdu Apex inside `models_dir`.
pub fn roman_urdu_snapshot_dir(models_dir: &Path) -> PathBuf {
    models_dir
        .join(format!("models--{}", ROMAN_URDU_REPO_ID.replace('/', "--")))
        .join("snapshots")
        .join(ROMAN_URDU_REVISION)
}

/// Architectural configuration loaded from Whisper `config.json`.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct WhisperConfig {
    pub d_model: usize,
    pub encoder_layers: usize,
    pub encoder_attention_heads: usize,
    pub encoder_ffn_dim: usize,
    pub decoder_layers: usize,
    pub decoder_attention_heads: usize,
    pub decoder_ffn_dim: usize,
    pub num_mel_bins: usize,
    pub max_source_positions: usize,
    pub max_target_positions: usize,
    pub vocab_size: usize,
    pub eos_token_id: u32,
    pub decoder_start_token_id: u32,
    #[serde(default)]
    pub scale_embedding: bool,
}

impl WhisperConfig {
    /// Loads and validates `config.json` from a snapshot directory.
    pub fn from_snapshot(snapshot_dir: &Path) -> Result<Self> {
        let content = fs::read_to_string(snapshot_dir.join("config.json"))?;
        Self::from_json_str(&content)
    }

    /// Parses and validates `WhisperConfig` from JSON text.
    pub fn from_json_str(json: &str) -> Result<Self> {
        let cfg: Self = serde_json::from_str(json)?;
        cfg.validate()?;
        Ok(cfg)
    }

    /// Validates that dimensions and head counts are non-zero and evenly divisible.
    pub fn validate(&self) -> Result<()> {
        if self.d_model == 0
            || self.encoder_attention_heads == 0
            || self.decoder_attention_heads == 0
            || self.encoder_ffn_dim == 0
            || self.decoder_ffn_dim == 0
            || self.num_mel_bins == 0
            || self.vocab_size == 0
            || self.max_source_positions == 0
            || self.max_target_positions == 0
        {
            return Err(UrduError::Config("Whisper dimensions must be non-zero".to_owned()));
        }
        if !self.d_model.is_multiple_of(self.encoder_attention_heads) {
            return Err(UrduError::Config(format!(
                "d_model ({}) not divisible by encoder_attention_heads ({})",
                self.d_model, self.encoder_attention_heads
            )));
        }
        if !self.d_model.is_multiple_of(self.decoder_attention_heads) {
            return Err(UrduError::Config(format!(
                "d_model ({}) not divisible by decoder_attention_heads ({})",
                self.d_model, self.decoder_attention_heads
            )));
        }
        Ok(())
    }

    /// Encoder attention head width.
    pub const fn encoder_head_dim(&self) -> usize {
        self.d_model / self.encoder_attention_heads
    }

    /// Decoder attention head width.
    pub const fn decoder_head_dim(&self) -> usize {
        self.d_model / self.decoder_attention_heads
    }
}

#[derive(Debug, Clone)]
struct LayerNorm {
    weight: Vec<f32>,
    bias: Vec<f32>,
}

impl LayerNorm {
    fn load(reader: &mut SafetensorsReader, prefix: &str, dim: usize) -> Result<Self> {
        let weight = reader.read_f32(&format!("{prefix}.weight"), &[dim])?;
        let bias = reader.read_f32(&format!("{prefix}.bias"), &[dim])?;
        Ok(Self { weight, bias })
    }

    fn forward(&self, x: &[f32], rows: usize, out: &mut [f32]) {
        let dim = self.weight.len();
        debug_assert_eq!(x.len(), rows * dim);
        debug_assert_eq!(out.len(), rows * dim);
        let weight = &self.weight;
        let bias = &self.bias;
        let norm_row = |src: &[f32], dst: &mut [f32]| {
            let mut sum = 0.0f32;
            for &v in src {
                sum += v;
            }
            let mean = sum / dim as f32;
            let mut var = 0.0f32;
            for &v in src {
                let d = v - mean;
                var += d * d;
            }
            let inv_std = 1.0 / (var / dim as f32 + LAYER_NORM_EPS).sqrt();
            for i in 0..dim {
                dst[i] = (src[i] - mean) * inv_std * weight[i] + bias[i];
            }
        };
        if rows >= 64 {
            out.par_chunks_exact_mut(dim).enumerate().for_each(|(r, dst)| {
                norm_row(&x[r * dim..(r + 1) * dim], dst);
            });
        } else {
            for r in 0..rows {
                norm_row(&x[r * dim..(r + 1) * dim], &mut out[r * dim..(r + 1) * dim]);
            }
        }
    }
}

/// Linear projection `y = x @ W^T + b` storing weights compactly in BF16 `[out_dim, in_dim]`.
#[derive(Debug, Clone)]
struct Bf16Linear {
    in_dim: usize,
    out_dim: usize,
    weight: Bf16Buf,
    bias: Option<Vec<f32>>,
}

impl Bf16Linear {
    #[cfg(test)]
    fn from_f32(in_dim: usize, out_dim: usize, weight_f32: &[f32], bias: Option<Vec<f32>>) -> Self {
        let weight = Bf16Buf::Owned(weight_f32.iter().map(|&v| crate::safetensors::f32_to_bf16(v)).collect());
        Self { in_dim, out_dim, weight, bias }
    }

    fn load(
        reader: &mut SafetensorsReader,
        prefix: &str,
        in_dim: usize,
        out_dim: usize,
        has_bias: bool,
    ) -> Result<Self> {
        let weight = reader.read_bf16_buf(&format!("{prefix}.weight"), &[out_dim, in_dim])?;
        let bias = if has_bias { Some(reader.read_f32(&format!("{prefix}.bias"), &[out_dim])?) } else { None };
        Ok(Self { in_dim, out_dim, weight, bias })
    }

    fn forward(&self, x: &[f32], rows: usize, out: &mut [f32], packed_b: &mut Vec<f32>) {
        gemm_f32_bf16(x, rows, self.in_dim, &self.weight, self.out_dim, self.bias.as_deref(), out, packed_b);
    }

    /// Encoder-path projection: uses hardware AVX-512 BF16 (`vdpbf16ps`, matching PyTorch BF16 autocast)
    /// when `rows >= 32` on CPUs with `avx512bf16`, falling back to FP32 `gemm_f32_bf16` otherwise.
    fn forward_bf16(&self, x: &[f32], rows: usize, out: &mut [f32], packed_b: &mut Vec<f32>) {
        #[cfg(target_arch = "x86_64")]
        if rows >= 32 && has_avx512bf16() {
            gemm_bf16_avx512bf16(x, rows, self.in_dim, &self.weight, self.out_dim, self.bias.as_deref(), out, packed_b);
            return;
        }
        gemm_f32_bf16(x, rows, self.in_dim, &self.weight, self.out_dim, self.bias.as_deref(), out, packed_b);
    }
}

/// Kernel-size-3 1D convolution stored reordered as `[out_channels, 3 * in_channels]` BF16 for GEMM.
#[derive(Debug, Clone)]
struct Conv1dK3 {
    in_channels: usize,
    out_channels: usize,
    stride: usize,
    weight_kic: Vec<u16>,
    bias: Vec<f32>,
}

impl Conv1dK3 {
    fn from_oik_bf16(
        in_channels: usize,
        out_channels: usize,
        stride: usize,
        weight_oik: &[u16],
        bias: Vec<f32>,
    ) -> Self {
        let mut weight_kic = vec![0u16; out_channels * 3 * in_channels];
        for co in 0..out_channels {
            for ci in 0..in_channels {
                for k in 0..3 {
                    weight_kic[co * (3 * in_channels) + k * in_channels + ci] =
                        weight_oik[(co * in_channels + ci) * 3 + k];
                }
            }
        }
        Self { in_channels, out_channels, stride, weight_kic, bias }
    }

    fn load(
        reader: &mut SafetensorsReader,
        prefix: &str,
        in_channels: usize,
        out_channels: usize,
        stride: usize,
    ) -> Result<Self> {
        let raw = reader.read_bf16(&format!("{prefix}.weight"), &[out_channels, in_channels, 3])?;
        let bias = reader.read_f32(&format!("{prefix}.bias"), &[out_channels])?;
        Ok(Self::from_oik_bf16(in_channels, out_channels, stride, &raw, bias))
    }

    /// Runs pad=1, kernel=3 convolution on time-major `[in_len, in_channels]`, returning `[out_len, out_channels]`.
    fn forward_gelu(&self, input_tc: &[f32], in_len: usize, packed_b: &mut Vec<f32>) -> (Vec<f32>, usize) {
        let c_in = self.in_channels;
        let out_len = (in_len + 2 - 3) / self.stride + 1;
        let k_dim = 3 * c_in;
        let mut cols = vec![0.0f32; out_len * k_dim];
        cols.par_chunks_exact_mut(k_dim).enumerate().for_each(|(t_out, dst)| {
            let center = (t_out * self.stride) as isize;
            for k in 0..3isize {
                let src_t = center + k - 1;
                if src_t >= 0 && (src_t as usize) < in_len {
                    let s = src_t as usize * c_in;
                    let d = k as usize * c_in;
                    dst[d..d + c_in].copy_from_slice(&input_tc[s..s + c_in]);
                }
            }
        });
        let mut out = vec![0.0f32; out_len * self.out_channels];
        gemm_f32_bf16(&cols, out_len, k_dim, &self.weight_kic, self.out_channels, Some(&self.bias), &mut out, packed_b);
        gelu_erf_in_place(&mut out);
        (out, out_len)
    }
}

#[derive(Debug, Clone)]
struct WhisperEncoderLayer {
    self_attn_layer_norm: LayerNorm,
    q_proj: Bf16Linear,
    k_proj: Bf16Linear,
    v_proj: Bf16Linear,
    out_proj: Bf16Linear,
    final_layer_norm: LayerNorm,
    fc1: Bf16Linear,
    fc2: Bf16Linear,
}

impl WhisperEncoderLayer {
    fn load(reader: &mut SafetensorsReader, index: usize, cfg: &WhisperConfig) -> Result<Self> {
        let p = format!("model.encoder.layers.{index}");
        let d = cfg.d_model;
        let ff = cfg.encoder_ffn_dim;
        Ok(Self {
            self_attn_layer_norm: LayerNorm::load(reader, &format!("{p}.self_attn_layer_norm"), d)?,
            q_proj: Bf16Linear::load(reader, &format!("{p}.self_attn.q_proj"), d, d, true)?,
            k_proj: Bf16Linear::load(reader, &format!("{p}.self_attn.k_proj"), d, d, false)?,
            v_proj: Bf16Linear::load(reader, &format!("{p}.self_attn.v_proj"), d, d, true)?,
            out_proj: Bf16Linear::load(reader, &format!("{p}.self_attn.out_proj"), d, d, true)?,
            final_layer_norm: LayerNorm::load(reader, &format!("{p}.final_layer_norm"), d)?,
            fc1: Bf16Linear::load(reader, &format!("{p}.fc1"), d, ff, true)?,
            fc2: Bf16Linear::load(reader, &format!("{p}.fc2"), ff, d, true)?,
        })
    }
}

#[derive(Debug, Clone)]
struct WhisperDecoderLayer {
    self_attn_layer_norm: LayerNorm,
    self_q_proj: Bf16Linear,
    self_k_proj: Bf16Linear,
    self_v_proj: Bf16Linear,
    self_out_proj: Bf16Linear,
    encoder_attn_layer_norm: LayerNorm,
    cross_q_proj: Bf16Linear,
    cross_k_proj: Bf16Linear,
    cross_v_proj: Bf16Linear,
    cross_out_proj: Bf16Linear,
    final_layer_norm: LayerNorm,
    fc1: Bf16Linear,
    fc2: Bf16Linear,
}

impl WhisperDecoderLayer {
    fn load(reader: &mut SafetensorsReader, index: usize, cfg: &WhisperConfig) -> Result<Self> {
        let p = format!("model.decoder.layers.{index}");
        let d = cfg.d_model;
        let ff = cfg.decoder_ffn_dim;
        Ok(Self {
            self_attn_layer_norm: LayerNorm::load(reader, &format!("{p}.self_attn_layer_norm"), d)?,
            self_q_proj: Bf16Linear::load(reader, &format!("{p}.self_attn.q_proj"), d, d, true)?,
            self_k_proj: Bf16Linear::load(reader, &format!("{p}.self_attn.k_proj"), d, d, false)?,
            self_v_proj: Bf16Linear::load(reader, &format!("{p}.self_attn.v_proj"), d, d, true)?,
            self_out_proj: Bf16Linear::load(reader, &format!("{p}.self_attn.out_proj"), d, d, true)?,
            encoder_attn_layer_norm: LayerNorm::load(reader, &format!("{p}.encoder_attn_layer_norm"), d)?,
            cross_q_proj: Bf16Linear::load(reader, &format!("{p}.encoder_attn.q_proj"), d, d, true)?,
            cross_k_proj: Bf16Linear::load(reader, &format!("{p}.encoder_attn.k_proj"), d, d, false)?,
            cross_v_proj: Bf16Linear::load(reader, &format!("{p}.encoder_attn.v_proj"), d, d, true)?,
            cross_out_proj: Bf16Linear::load(reader, &format!("{p}.encoder_attn.out_proj"), d, d, true)?,
            final_layer_norm: LayerNorm::load(reader, &format!("{p}.final_layer_norm"), d)?,
            fc1: Bf16Linear::load(reader, &format!("{p}.fc1"), d, ff, true)?,
            fc2: Bf16Linear::load(reader, &format!("{p}.fc2"), ff, d, true)?,
        })
    }
}

/// Precomputed per-layer cross-attention key/value projections `[heads, enc_len, head_dim]`.
#[derive(Debug, Clone)]
pub struct CrossAttentionCache {
    enc_len: usize,
    heads: usize,
    head_dim: usize,
    /// Per decoder layer: `(k, v)` each stored head-major `[heads, enc_len, head_dim]`.
    layers: Vec<(Vec<f32>, Vec<f32>)>,
}

type LayerKv = (Vec<Vec<f32>>, Vec<Vec<f32>>);

/// Incremental per-layer decoder self-attention KV cache.
#[derive(Debug, Clone)]
pub struct DecoderKvCache {
    heads: usize,
    head_dim: usize,
    len: usize,
    /// Per decoder layer: `(k, v)` each indexed `[head][token * head_dim + d]`.
    layers: Vec<LayerKv>,
}

impl DecoderKvCache {
    fn new(num_layers: usize, heads: usize, head_dim: usize, max_positions: usize) -> Self {
        let mut layers = Vec::with_capacity(num_layers);
        for _ in 0..num_layers {
            let k = (0..heads).map(|_| Vec::with_capacity(max_positions * head_dim)).collect();
            let v = (0..heads).map(|_| Vec::with_capacity(max_positions * head_dim)).collect();
            layers.push((k, v));
        }
        Self { heads, head_dim, len: 0, layers }
    }

    /// Number of cached prefix tokens currently stored.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether the cache is currently empty.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

/// Native Whisper encoder-decoder model storing linear weights in packed BF16.
#[derive(Debug, Clone)]
pub struct WhisperModel {
    config: WhisperConfig,
    conv1: Conv1dK3,
    conv2: Conv1dK3,
    encoder_embed_positions: Vec<f32>,
    encoder_layers: Vec<WhisperEncoderLayer>,
    encoder_layer_norm: LayerNorm,
    /// Tied token embedding and vocabulary projection matrix `[vocab_size, d_model]` in BF16.
    embed_tokens: Bf16Buf,
    decoder_embed_positions: Vec<f32>,
    decoder_layers: Vec<WhisperDecoderLayer>,
    decoder_layer_norm: LayerNorm,
}

/// Reusable per-step buffers hoisted across greedy decoding tokens.
#[derive(Default)]
struct DecodeScratch {
    x: Vec<f32>,
    packed_b: Vec<f32>,
    normed: Vec<f32>,
    q_buf: Vec<f32>,
    k_buf: Vec<f32>,
    v_buf: Vec<f32>,
    attn_merged: Vec<f32>,
    proj_buf: Vec<f32>,
    ff_buf: Vec<f32>,
    last_normed: Vec<f32>,
    logits: Vec<f32>,
}

impl DecodeScratch {
    fn prepare(&mut self, q_len: usize, d: usize, ff: usize, vocab_size: usize) {
        let qd = q_len * d;
        self.x.resize(qd, 0.0);
        self.normed.resize(qd, 0.0);
        self.q_buf.resize(qd, 0.0);
        self.k_buf.resize(qd, 0.0);
        self.v_buf.resize(qd, 0.0);
        self.attn_merged.resize(qd, 0.0);
        self.proj_buf.resize(qd, 0.0);
        self.ff_buf.resize(q_len * ff, 0.0);
        self.last_normed.resize(d, 0.0);
        self.logits.resize(vocab_size, 0.0);
    }
}

impl WhisperModel {
    /// Loads `config.json` and `model.safetensors` from a HuggingFace snapshot directory.
    pub fn from_snapshot(snapshot_dir: &Path) -> Result<Self> {
        let config = WhisperConfig::from_snapshot(snapshot_dir)?;
        let mut reader = SafetensorsReader::open(snapshot_dir.join("model.safetensors"))?;
        reader.read_ahead();
        Self::from_reader(config, &mut reader)
    }

    /// Loads model weights from an already-opened `SafetensorsReader`.
    pub fn from_reader(config: WhisperConfig, reader: &mut SafetensorsReader) -> Result<Self> {
        config.validate()?;
        let d = config.d_model;

        let conv1 = Conv1dK3::load(reader, "model.encoder.conv1", config.num_mel_bins, d, 1)?;
        let conv2 = Conv1dK3::load(reader, "model.encoder.conv2", d, d, 2)?;
        let encoder_embed_positions =
            reader.read_f32("model.encoder.embed_positions.weight", &[config.max_source_positions, d])?;

        let mut encoder_layers = Vec::with_capacity(config.encoder_layers);
        for i in 0..config.encoder_layers {
            encoder_layers.push(WhisperEncoderLayer::load(reader, i, &config)?);
        }
        let encoder_layer_norm = LayerNorm::load(reader, "model.encoder.layer_norm", d)?;

        let embed_tokens = reader.read_bf16_buf("model.decoder.embed_tokens.weight", &[config.vocab_size, d])?;
        let decoder_embed_positions =
            reader.read_f32("model.decoder.embed_positions.weight", &[config.max_target_positions, d])?;

        let mut decoder_layers = Vec::with_capacity(config.decoder_layers);
        for i in 0..config.decoder_layers {
            decoder_layers.push(WhisperDecoderLayer::load(reader, i, &config)?);
        }
        let decoder_layer_norm = LayerNorm::load(reader, "model.decoder.layer_norm", d)?;

        Ok(Self {
            config,
            conv1,
            conv2,
            encoder_embed_positions,
            encoder_layers,
            encoder_layer_norm,
            embed_tokens,
            decoder_embed_positions,
            decoder_layers,
            decoder_layer_norm,
        })
    }

    /// Model structural configuration.
    pub fn config(&self) -> &WhisperConfig {
        &self.config
    }

    /// Runs the full Whisper encoder on mel-major `[num_mel_bins, mel_frames]` and precomputes cross-attention KV.
    pub fn encode(&self, mel: &[f32], mel_frames: usize) -> Result<CrossAttentionCache> {
        whisper_pool().install(|| self.encode_inner(mel, mel_frames))
    }

    fn encode_inner(&self, mel: &[f32], mel_frames: usize) -> Result<CrossAttentionCache> {
        let cfg = &self.config;
        let expected_mel = cfg
            .num_mel_bins
            .checked_mul(mel_frames)
            .ok_or_else(|| UrduError::InvalidInput("mel dimensions overflow".to_owned()))?;
        if mel.len() != expected_mel {
            return Err(UrduError::InvalidInput(format!(
                "mel length {} does not match [{}, {}]",
                mel.len(),
                cfg.num_mel_bins,
                mel_frames
            )));
        }
        if mel_frames < 2 {
            return Err(UrduError::InvalidInput("mel input must have at least 2 frames".to_owned()));
        }

        // Transpose mel `[num_mel_bins, mel_frames]` -> time-major `[mel_frames, num_mel_bins]`.
        let mut mel_tc = vec![0.0f32; expected_mel];
        for m in 0..cfg.num_mel_bins {
            let row = &mel[m * mel_frames..(m + 1) * mel_frames];
            for t in 0..mel_frames {
                mel_tc[t * cfg.num_mel_bins + m] = row[t];
            }
        }

        let mut packed_b = Vec::new();
        let (h1, len1) = self.conv1.forward_gelu(&mel_tc, mel_frames, &mut packed_b);
        let (mut x, enc_len) = self.conv2.forward_gelu(&h1, len1, &mut packed_b);
        if enc_len > cfg.max_source_positions {
            return Err(UrduError::InvalidInput(format!(
                "encoded length {enc_len} exceeds max_source_positions {}",
                cfg.max_source_positions
            )));
        }

        let d = cfg.d_model;
        let pos_slice = &self.encoder_embed_positions[..enc_len * d];
        for (dst, &p) in x.iter_mut().zip(pos_slice.iter()) {
            *dst += p;
        }

        let heads = cfg.encoder_attention_heads;
        let head_dim = cfg.encoder_head_dim();
        let ff = cfg.encoder_ffn_dim;

        let mut normed = vec![0.0f32; enc_len * d];
        let mut q_buf = vec![0.0f32; enc_len * d];
        let mut k_buf = vec![0.0f32; enc_len * d];
        let mut v_buf = vec![0.0f32; enc_len * d];
        let mut q_h = vec![0.0f32; enc_len * d];
        let mut k_h = vec![0.0f32; enc_len * d];
        let mut v_h = vec![0.0f32; enc_len * d];
        let mut attn_h = vec![0.0f32; enc_len * d];
        let mut attn_merged = vec![0.0f32; enc_len * d];
        let mut proj_buf = vec![0.0f32; enc_len * d];
        let mut ff_buf = vec![0.0f32; enc_len * ff];

        for layer in &self.encoder_layers {
            layer.self_attn_layer_norm.forward(&x, enc_len, &mut normed);
            layer.q_proj.forward_bf16(&normed, enc_len, &mut q_buf, &mut packed_b);
            layer.k_proj.forward_bf16(&normed, enc_len, &mut k_buf, &mut packed_b);
            layer.v_proj.forward_bf16(&normed, enc_len, &mut v_buf, &mut packed_b);

            split_heads_into(&q_buf, enc_len, heads, head_dim, &mut q_h);
            split_heads_into(&k_buf, enc_len, heads, head_dim, &mut k_h);
            split_heads_into(&v_buf, enc_len, heads, head_dim, &mut v_h);
            multihead_attention_noncausal_into(&q_h, &k_h, &v_h, enc_len, enc_len, heads, head_dim, &mut attn_h);
            merge_heads(&attn_h, enc_len, heads, head_dim, &mut attn_merged);

            layer.out_proj.forward_bf16(&attn_merged, enc_len, &mut proj_buf, &mut packed_b);
            add_in_place(&mut x, &proj_buf);

            layer.final_layer_norm.forward(&x, enc_len, &mut normed);
            layer.fc1.forward_bf16(&normed, enc_len, &mut ff_buf, &mut packed_b);
            gelu_erf_in_place(&mut ff_buf);
            layer.fc2.forward_bf16(&ff_buf, enc_len, &mut proj_buf, &mut packed_b);
            add_in_place(&mut x, &proj_buf);
        }

        let mut enc_out = vec![0.0f32; enc_len * d];
        self.encoder_layer_norm.forward(&x, enc_len, &mut enc_out);

        let dec_heads = cfg.decoder_attention_heads;
        let dec_head_dim = cfg.decoder_head_dim();
        let mut cross_layers = Vec::with_capacity(self.decoder_layers.len());
        for layer in &self.decoder_layers {
            layer.cross_k_proj.forward_bf16(&enc_out, enc_len, &mut k_buf, &mut packed_b);
            layer.cross_v_proj.forward_bf16(&enc_out, enc_len, &mut v_buf, &mut packed_b);
            let ck = split_heads(&k_buf, enc_len, dec_heads, dec_head_dim);
            let cv = split_heads(&v_buf, enc_len, dec_heads, dec_head_dim);
            cross_layers.push((ck, cv));
        }

        Ok(CrossAttentionCache { enc_len, heads: dec_heads, head_dim: dec_head_dim, layers: cross_layers })
    }

    /// Allocates a fresh empty decoder self-attention KV cache.
    pub fn new_decoder_cache(&self) -> DecoderKvCache {
        DecoderKvCache::new(
            self.decoder_layers.len(),
            self.config.decoder_attention_heads,
            self.config.decoder_head_dim(),
            self.config.max_target_positions,
        )
    }

    /// Runs one cached decoder step over `tokens`, returning vocabulary logits `[vocab_size]` for the last token.
    pub fn decode_step(
        &self,
        tokens: &[u32],
        cross: &CrossAttentionCache,
        kv_cache: &mut DecoderKvCache,
    ) -> Result<Vec<f32>> {
        let mut scratch = DecodeScratch::default();
        whisper_pool().install(|| {
            self.decode_step_inner(tokens, cross, kv_cache, &mut scratch)?;
            Ok(std::mem::take(&mut scratch.logits))
        })
    }

    fn decode_step_inner(
        &self,
        tokens: &[u32],
        cross: &CrossAttentionCache,
        kv_cache: &mut DecoderKvCache,
        scratch: &mut DecodeScratch,
    ) -> Result<()> {
        if tokens.is_empty() {
            return Err(UrduError::InvalidInput("decoder step requires at least one token".to_owned()));
        }
        let cfg = &self.config;
        let heads = cfg.decoder_attention_heads;
        let head_dim = cfg.decoder_head_dim();
        let past_len = kv_cache.len;
        let q_len = tokens.len();
        let new_len = past_len
            .checked_add(q_len)
            .ok_or_else(|| UrduError::InvalidInput("decoder position overflow".to_owned()))?;
        if new_len > cfg.max_target_positions {
            return Err(UrduError::InvalidInput(format!(
                "decoder position {new_len} exceeds max_target_positions {}",
                cfg.max_target_positions
            )));
        }

        if cross.layers.len() != self.decoder_layers.len() || cross.heads != heads || cross.head_dim != head_dim {
            return Err(UrduError::InvalidInput("incompatible CrossAttentionCache for decoder".to_owned()));
        }
        let expected_cross = heads
            .checked_mul(cross.enc_len)
            .and_then(|v| v.checked_mul(head_dim))
            .ok_or_else(|| UrduError::InvalidInput("CrossAttentionCache size overflow".to_owned()))?;
        for (ck, cv) in &cross.layers {
            if ck.len() != expected_cross || cv.len() != expected_cross {
                return Err(UrduError::InvalidInput("CrossAttentionCache tensor size mismatch".to_owned()));
            }
        }
        if kv_cache.layers.len() != self.decoder_layers.len()
            || kv_cache.heads != heads
            || kv_cache.head_dim != head_dim
        {
            return Err(UrduError::InvalidInput("incompatible DecoderKvCache for decoder".to_owned()));
        }
        let expected_past = past_len
            .checked_mul(head_dim)
            .ok_or_else(|| UrduError::InvalidInput("DecoderKvCache length overflow".to_owned()))?;
        for (ck, cv) in &kv_cache.layers {
            if ck.len() != heads
                || cv.len() != heads
                || ck.iter().any(|h| h.len() != expected_past)
                || cv.iter().any(|h| h.len() != expected_past)
            {
                return Err(UrduError::InvalidInput("DecoderKvCache head buffer mismatch".to_owned()));
            }
        }

        let d = cfg.d_model;
        let ff = cfg.decoder_ffn_dim;
        scratch.prepare(q_len, d, ff, cfg.vocab_size);
        let emb_scale = if cfg.scale_embedding { (d as f32).sqrt() } else { 1.0 };
        for (i, &tok) in tokens.iter().enumerate() {
            let tid = tok as usize;
            if tid >= cfg.vocab_size {
                return Err(UrduError::InvalidInput(format!(
                    "token id {tok} out of range (vocab_size={})",
                    cfg.vocab_size
                )));
            }
            let pos = past_len + i;
            let emb_row = &self.embed_tokens[tid * d..(tid + 1) * d];
            let pos_row = &self.decoder_embed_positions[pos * d..(pos + 1) * d];
            let dst = &mut scratch.x[i * d..(i + 1) * d];
            for j in 0..d {
                dst[j] = bf16_to_f32(emb_row[j]) * emb_scale + pos_row[j];
            }
        }

        for (layer_idx, layer) in self.decoder_layers.iter().enumerate() {
            layer.self_attn_layer_norm.forward(&scratch.x, q_len, &mut scratch.normed);
            layer.self_q_proj.forward(&scratch.normed, q_len, &mut scratch.q_buf, &mut scratch.packed_b);
            layer.self_k_proj.forward(&scratch.normed, q_len, &mut scratch.k_buf, &mut scratch.packed_b);
            layer.self_v_proj.forward(&scratch.normed, q_len, &mut scratch.v_buf, &mut scratch.packed_b);

            let (cached_k, cached_v) = &mut kv_cache.layers[layer_idx];
            for h in 0..heads {
                let h_off = h * head_dim;
                for t in 0..q_len {
                    cached_k[h].extend_from_slice(&scratch.k_buf[t * d + h_off..t * d + h_off + head_dim]);
                    cached_v[h].extend_from_slice(&scratch.v_buf[t * d + h_off..t * d + h_off + head_dim]);
                }
            }
            let kv_len = new_len;
            let q_h = split_heads(&scratch.q_buf, q_len, heads, head_dim);
            let attn_h =
                multihead_attention_causal_cached(&q_h, cached_k, cached_v, past_len, q_len, kv_len, heads, head_dim);
            merge_heads(&attn_h, q_len, heads, head_dim, &mut scratch.attn_merged);
            layer.self_out_proj.forward(&scratch.attn_merged, q_len, &mut scratch.proj_buf, &mut scratch.packed_b);
            add_in_place(&mut scratch.x, &scratch.proj_buf);

            layer.encoder_attn_layer_norm.forward(&scratch.x, q_len, &mut scratch.normed);
            layer.cross_q_proj.forward(&scratch.normed, q_len, &mut scratch.q_buf, &mut scratch.packed_b);
            let q_h = split_heads(&scratch.q_buf, q_len, heads, head_dim);
            let (ref ck, ref cv) = cross.layers[layer_idx];
            let cross_h = multihead_attention_noncausal(&q_h, ck, cv, q_len, cross.enc_len, heads, head_dim);
            merge_heads(&cross_h, q_len, heads, head_dim, &mut scratch.attn_merged);
            layer.cross_out_proj.forward(&scratch.attn_merged, q_len, &mut scratch.proj_buf, &mut scratch.packed_b);
            add_in_place(&mut scratch.x, &scratch.proj_buf);

            layer.final_layer_norm.forward(&scratch.x, q_len, &mut scratch.normed);
            layer.fc1.forward(&scratch.normed, q_len, &mut scratch.ff_buf, &mut scratch.packed_b);
            gelu_erf_in_place(&mut scratch.ff_buf);
            layer.fc2.forward(&scratch.ff_buf, q_len, &mut scratch.proj_buf, &mut scratch.packed_b);
            add_in_place(&mut scratch.x, &scratch.proj_buf);
        }
        kv_cache.len = new_len;

        // Only normalize and project the final row through the tied vocabulary head.
        let last_row = &scratch.x[(q_len - 1) * d..q_len * d];
        self.decoder_layer_norm.forward(last_row, 1, &mut scratch.last_normed);

        gemm_f32_bf16(
            &scratch.last_normed,
            1,
            d,
            &self.embed_tokens,
            cfg.vocab_size,
            None,
            &mut scratch.logits,
            &mut scratch.packed_b,
        );
        Ok(())
    }

    /// Runs greedy decoding from `prompt_ids`, applying `begin_suppress_tokens`, `suppress_tokens`, EOS, and loop guards.
    pub fn greedy_generate(
        &self,
        mel: &[f32],
        mel_frames: usize,
        gen_cfg: &WhisperGenerationConfig,
    ) -> Result<Vec<u32>> {
        let cross = self.encode(mel, mel_frames)?;
        self.greedy_generate_from_cross(&cross, gen_cfg)
    }

    /// Runs greedy decoding given an already-encoded `CrossAttentionCache`.
    pub fn greedy_generate_from_cross(
        &self,
        cross: &CrossAttentionCache,
        gen_cfg: &WhisperGenerationConfig,
    ) -> Result<Vec<u32>> {
        whisper_pool().install(|| {
            let mut kv_cache = self.new_decoder_cache();
            let mut scratch = DecodeScratch::default();
            pick_tokens(gen_cfg, self.config.max_target_positions, |tokens, _, scores| {
                self.decode_step_inner(tokens, cross, &mut kv_cache, &mut scratch)?;
                std::mem::swap(scores, &mut scratch.logits);
                Ok(())
            })
        })
    }
}

/// Picks the likeliest token after token until the model ends the text, it runs in circles or there is no room for
/// more. `read` is `WhisperEngine::read`.
fn pick_tokens(
    gen_cfg: &WhisperGenerationConfig,
    max_target_positions: usize,
    mut read: impl FnMut(&[u32], usize, &mut Vec<f32>) -> Result<()>,
) -> Result<Vec<u32>> {
    let prompt = &gen_cfg.prompt_ids;
    if prompt.is_empty() {
        return Err(UrduError::InvalidInput("prompt_ids cannot be empty".to_owned()));
    }
    let max_new_tokens = max_target_positions.min(gen_cfg.max_length).saturating_sub(prompt.len());
    if max_new_tokens == 0 {
        return Ok(Vec::new());
    }
    let suppress = |tokens: &[u32], scores: &mut [f32]| {
        for &token in tokens {
            if let Some(score) = scores.get_mut(token as usize) {
                *score = f32::NEG_INFINITY;
            }
        }
    };

    let mut scores = Vec::new();
    read(prompt, 0, &mut scores)?;
    suppress(&gen_cfg.begin_suppress_tokens, &mut scores);
    let mut generated = Vec::new();
    loop {
        suppress(&gen_cfg.suppress_tokens, &mut scores);
        let Some(next_token) = argmax_finite_f32(&scores).map(|best| best as u32) else {
            break;
        };
        if next_token == gen_cfg.eos_token_id {
            break;
        }
        generated.push(next_token);
        if generated.len() >= max_new_tokens || has_token_loop(&generated) {
            break;
        }
        read(&[next_token], prompt.len() + generated.len() - 1, &mut scores)?;
    }
    Ok(generated)
}

/// The Roman Urdu model with its arithmetic in a `WhisperEngine`. The features, the choice of tokens and the text are
/// made as for the processor.
pub struct RomanUrduOn<E> {
    engine: E,
    tokenizer: WhisperTokenizer,
    generation: WhisperGenerationConfig,
    max_target_positions: usize,
}

impl<E: WhisperEngine> RomanUrduOn<E> {
    pub fn load(snapshot_dir: &Path, open: impl FnOnce(&WhisperFile) -> Result<E>) -> Result<Self> {
        let tokenizer = WhisperTokenizer::from_snapshot(snapshot_dir)?;
        let generation = tokenizer.load_generation_config(snapshot_dir)?;
        let file = WhisperFile::from_snapshot(snapshot_dir)?;
        let engine = open(&file)?;
        Ok(Self { engine, tokenizer, generation, max_target_positions: file.config.max_target_positions })
    }
}

impl<E: WhisperEngine> RomanUrduBackend for RomanUrduOn<E> {
    fn transcribe(&mut self, samples_16khz: &[f32]) -> Result<String> {
        let mel = log_mel_spectrogram(samples_16khz, SAMPLE_RATE)?;
        self.engine.listen(&mel.data)?;
        let ids = pick_tokens(&self.generation, self.max_target_positions, |tokens, start, scores| {
            self.engine.read(tokens, start, scores)
        })?;
        Ok(self.tokenizer.decode(&ids, true).trim().to_owned())
    }

    fn device_name(&self) -> &str {
        "gpu"
    }
}

/// Complete native CPU Roman Urdu speech-to-text engine (`Whisper-Hindi2Hinglish-Apex`).
pub struct NativeRomanUrduAsr {
    model: WhisperModel,
    tokenizer: WhisperTokenizer,
    generation: WhisperGenerationConfig,
}

impl NativeRomanUrduAsr {
    /// Loads the Roman Urdu Whisper Apex snapshot from disk (weights, tokenizer, and generation config).
    pub fn load(snapshot_dir: impl AsRef<Path>) -> Result<Self> {
        let dir = snapshot_dir.as_ref();
        let tokenizer = WhisperTokenizer::from_snapshot(dir)?;
        let generation = tokenizer.load_generation_config(dir)?;
        let model = WhisperModel::from_snapshot(dir)?;
        Ok(Self { model, tokenizer, generation })
    }

    /// Creates an engine directly from pre-built components (useful for synthetic tests).
    pub fn from_parts(model: WhisperModel, tokenizer: WhisperTokenizer, generation: WhisperGenerationConfig) -> Self {
        Self { model, tokenizer, generation }
    }

    /// Transcribes a single <=30 s utterance of 16 kHz mono PCM into trimmed Roman Urdu text.
    pub fn transcribe_samples(&self, samples_16khz: &[f32]) -> Result<String> {
        let mel = log_mel_spectrogram(samples_16khz, SAMPLE_RATE)?;
        debug_assert_eq!(mel.n_mels, N_MELS);
        debug_assert_eq!(mel.n_frames, ENCODER_WINDOW_FRAMES);
        let ids = self.model.greedy_generate(&mel.data, mel.n_frames, &self.generation)?;
        Ok(self.tokenizer.decode(&ids, true).trim().to_owned())
    }

    /// Underlying model reference.
    pub fn model(&self) -> &WhisperModel {
        &self.model
    }

    /// Underlying tokenizer reference.
    pub fn tokenizer(&self) -> &WhisperTokenizer {
        &self.tokenizer
    }

    /// Resolved generation configuration.
    pub fn generation_config(&self) -> &WhisperGenerationConfig {
        &self.generation
    }
}

impl RomanUrduBackend for NativeRomanUrduAsr {
    fn transcribe(&mut self, samples_16khz: &[f32]) -> Result<String> {
        self.transcribe_samples(samples_16khz)
    }

    fn device_name(&self) -> &str {
        "cpu"
    }
}

fn has_token_loop(tokens: &[u32]) -> bool {
    let n = tokens.len();
    if n >= SINGLE_TOKEN_LOOP_LIMIT {
        let last = tokens[n - 1];
        if tokens[n - SINGLE_TOKEN_LOOP_LIMIT..].iter().all(|&t| t == last) {
            return true;
        }
    }
    for period in 2..=6 {
        let span = period * CYCLE_REPEAT_LIMIT;
        if n >= span {
            let tail = &tokens[n - span..];
            let pattern = &tail[..period];
            if tail.chunks_exact(period).all(|chunk| chunk == pattern) {
                return true;
            }
        }
    }
    false
}

fn argmax_finite_f32(values: &[f32]) -> Option<usize> {
    let mut best_idx: Option<usize> = None;
    let mut best_val = f32::NEG_INFINITY;
    for (i, &v) in values.iter().enumerate() {
        if v.is_finite() && (best_idx.is_none() || v > best_val) {
            best_val = v;
            best_idx = Some(i);
        }
    }
    best_idx
}

#[inline]
fn add_in_place(dst: &mut [f32], src: &[f32]) {
    debug_assert_eq!(dst.len(), src.len());
    if dst.len() >= 65_536 {
        dst.par_chunks_mut(16_384).zip(src.par_chunks(16_384)).for_each(|(d_chunk, s_chunk)| {
            for (d, &s) in d_chunk.iter_mut().zip(s_chunk.iter()) {
                *d += s;
            }
        });
    } else {
        for (d, &s) in dst.iter_mut().zip(src.iter()) {
            *d += s;
        }
    }
}

/// Exact erf-based GELU matching PyTorch `F.gelu(x, approximate='none')` and Whisper checkpoints.
#[inline]
pub fn gelu_erf(x: f32) -> f32 {
    0.5 * x * (1.0 + erf_approx(x * std::f32::consts::FRAC_1_SQRT_2))
}

#[inline]
fn erf_approx(x: f32) -> f32 {
    // Abramowitz & Stegun formula 7.1.26 (max error <= 1.5e-7).
    let sign = if x < 0.0 { -1.0f32 } else { 1.0f32 };
    let ax = x.abs();
    let t = 1.0 / (1.0 + 0.327_591_1 * ax);
    let poly = t * (0.254_829_6 + t * (-0.284_496_74 + t * (1.421_413_7 + t * (-1.453_152 + t * 1.061_405_4))));
    sign * (1.0 - poly * (-ax * ax).exp())
}

fn gelu_erf_in_place(buf: &mut [f32]) {
    let apply_chunk = |chunk: &mut [f32]| {
        #[cfg(target_arch = "x86_64")]
        if has_avx512f() {
            // SAFETY: runtime detection confirmed AVX-512F.
            unsafe { gelu_erf_chunk_avx512(chunk) };
            return;
        }
        #[cfg(target_arch = "x86_64")]
        if has_avx2_fma() {
            // SAFETY: runtime detection confirmed AVX2 + FMA.
            unsafe { gelu_erf_chunk_avx2(chunk) };
            return;
        }
        for v in chunk {
            *v = gelu_erf(*v);
        }
    };
    if buf.len() >= 16_384 {
        buf.par_chunks_mut(16_384).for_each(apply_chunk);
    } else {
        apply_chunk(buf);
    }
}

/// Transposes `[seq_len, heads * head_dim]` into head-major `[heads, seq_len, head_dim]`.
fn split_heads_into(x: &[f32], seq_len: usize, heads: usize, head_dim: usize, out: &mut [f32]) {
    let d_model = heads * head_dim;
    let head_stride = seq_len * head_dim;
    assert_eq!(x.len(), seq_len * d_model);
    assert_eq!(out.len(), heads * head_stride);
    if seq_len >= 64 {
        out.par_chunks_exact_mut(head_stride).enumerate().for_each(|(h, head_dst)| {
            let h_off = h * head_dim;
            for t in 0..seq_len {
                head_dst[t * head_dim..(t + 1) * head_dim]
                    .copy_from_slice(&x[t * d_model + h_off..t * d_model + h_off + head_dim]);
            }
        });
    } else {
        for h in 0..heads {
            let h_off = h * head_dim;
            let head_dst = &mut out[h * head_stride..(h + 1) * head_stride];
            for t in 0..seq_len {
                head_dst[t * head_dim..(t + 1) * head_dim]
                    .copy_from_slice(&x[t * d_model + h_off..t * d_model + h_off + head_dim]);
            }
        }
    }
}

/// Transposes `[seq_len, heads * head_dim]` into head-major `[heads, seq_len, head_dim]`.
fn split_heads(x: &[f32], seq_len: usize, heads: usize, head_dim: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; heads * seq_len * head_dim];
    split_heads_into(x, seq_len, heads, head_dim, &mut out);
    out
}

/// Transposes head-major `[heads, seq_len, head_dim]` back into `[seq_len, heads * head_dim]`.
fn merge_heads(x: &[f32], seq_len: usize, heads: usize, head_dim: usize, out: &mut [f32]) {
    let d_model = heads * head_dim;
    let head_stride = seq_len * head_dim;
    if seq_len >= 64 {
        out.par_chunks_exact_mut(d_model).enumerate().for_each(|(t, row)| {
            for h in 0..heads {
                let src = &x[h * head_stride + t * head_dim..h * head_stride + (t + 1) * head_dim];
                row[h * head_dim..(h + 1) * head_dim].copy_from_slice(src);
            }
        });
    } else {
        for h in 0..heads {
            let h_off = h * head_dim;
            let head_src = &x[h * head_stride..(h + 1) * head_stride];
            for t in 0..seq_len {
                out[t * d_model + h_off..t * d_model + h_off + head_dim]
                    .copy_from_slice(&head_src[t * head_dim..(t + 1) * head_dim]);
            }
        }
    }
}

fn multihead_attention_noncausal(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    q_len: usize,
    kv_len: usize,
    heads: usize,
    head_dim: usize,
) -> Vec<f32> {
    let mut out = vec![0.0f32; heads * q_len * head_dim];
    multihead_attention_noncausal_into(q, k, v, q_len, kv_len, heads, head_dim, &mut out);
    out
}

#[allow(clippy::too_many_arguments)]
fn multihead_attention_noncausal_into(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    q_len: usize,
    kv_len: usize,
    heads: usize,
    head_dim: usize,
    out: &mut [f32],
) {
    let scale = 1.0 / (head_dim as f32).sqrt();
    let q_stride = q_len * head_dim;
    let kv_stride = kv_len * head_dim;
    assert_eq!(out.len(), heads * q_stride);

    out.par_chunks_exact_mut(q_stride).enumerate().for_each(|(h, head_out)| {
        let q_h = &q[h * q_stride..(h + 1) * q_stride];
        let k_h = &k[h * kv_stride..(h + 1) * kv_stride];
        let v_h = &v[h * kv_stride..(h + 1) * kv_stride];
        #[cfg(target_arch = "x86_64")]
        let use_avx512 = has_avx512f();
        #[cfg(not(target_arch = "x86_64"))]
        let use_avx512 = false;
        #[cfg(target_arch = "x86_64")]
        let use_avx2 = has_avx2_fma();
        #[cfg(not(target_arch = "x86_64"))]
        let use_avx2 = false;

        let mut scores0 = vec![0.0f32; kv_len];
        let mut scores1 = vec![0.0f32; kv_len];
        let mut scores2 = vec![0.0f32; kv_len];
        let mut scores3 = vec![0.0f32; kv_len];

        #[cfg(target_arch = "x86_64")]
        if use_avx512 && head_dim == 64 && q_len >= 8 && kv_len >= 32 {
            // Transpose K[kv_len, 64] once into L2-friendly `[kv_panels, 64, 32]` so QK^T runs
            // an 8x32 FMA microkernel with zero horizontal reductions.
            let kv_panels = kv_len.div_ceil(32);
            let mut k_packed = vec![0.0f32; kv_panels * 64 * 32];
            for p in 0..kv_panels {
                let k0 = p * 32;
                let k_rem = (kv_len - k0).min(32);
                let dst = &mut k_packed[p * 64 * 32..(p + 1) * 64 * 32];
                for j in 0..k_rem {
                    let row = &k_h[(k0 + j) * 64..(k0 + j + 1) * 64];
                    for (dd, &val) in row.iter().enumerate() {
                        dst[dd * 32 + j] = val * scale;
                    }
                }
            }
            let mut s_rows = vec![0.0f32; 8 * kv_len];
            let mut qi = 0usize;
            while qi + 8 <= q_len {
                let mut maxes = [f32::NEG_INFINITY; 8];
                // SAFETY: runtime detection confirmed AVX-512F, head_dim == 64, and bounds match.
                unsafe {
                    attn_qk8_d64_packed_avx512(
                        &q_h[qi * 64..(qi + 8) * 64],
                        &k_packed,
                        kv_len,
                        kv_panels,
                        &mut s_rows,
                        &mut maxes,
                    );
                }
                for (r, &mx) in maxes.iter().enumerate() {
                    // SAFETY: runtime detection confirmed AVX-512F.
                    unsafe { softmax_in_place_avx512(&mut s_rows[r * kv_len..(r + 1) * kv_len], mx) };
                }
                // SAFETY: runtime detection confirmed AVX-512F and head_dim == 64.
                unsafe {
                    attn_pv4_d64_avx512(
                        &s_rows[0..kv_len],
                        &s_rows[kv_len..2 * kv_len],
                        &s_rows[2 * kv_len..3 * kv_len],
                        &s_rows[3 * kv_len..4 * kv_len],
                        v_h,
                        kv_len,
                        &mut head_out[qi * 64..(qi + 4) * 64],
                    );
                    attn_pv4_d64_avx512(
                        &s_rows[4 * kv_len..5 * kv_len],
                        &s_rows[5 * kv_len..6 * kv_len],
                        &s_rows[6 * kv_len..7 * kv_len],
                        &s_rows[7 * kv_len..8 * kv_len],
                        v_h,
                        kv_len,
                        &mut head_out[(qi + 4) * 64..(qi + 8) * 64],
                    );
                }
                qi += 8;
            }
            while qi < q_len {
                let q_row = &q_h[qi * 64..(qi + 1) * 64];
                let mut max_s = f32::NEG_INFINITY;
                for kj in 0..kv_len {
                    let s = dot_f32(q_row, &k_h[kj * 64..(kj + 1) * 64]) * scale;
                    scores0[kj] = s;
                    if s > max_s {
                        max_s = s;
                    }
                }
                softmax_in_place(&mut scores0, max_s, true, true);
                let out_row = &mut head_out[qi * 64..(qi + 1) * 64];
                out_row.fill(0.0);
                for (kj, &w) in scores0.iter().enumerate() {
                    axpy_f32(w, &v_h[kj * 64..(kj + 1) * 64], out_row);
                }
                qi += 1;
            }
            return;
        }

        let mut qi = 0usize;
        while qi + 4 <= q_len {
            let q0 = &q_h[qi * head_dim..(qi + 1) * head_dim];
            let q1 = &q_h[(qi + 1) * head_dim..(qi + 2) * head_dim];
            let q2 = &q_h[(qi + 2) * head_dim..(qi + 3) * head_dim];
            let q3 = &q_h[(qi + 3) * head_dim..(qi + 4) * head_dim];
            let mut max0 = f32::NEG_INFINITY;
            let mut max1 = f32::NEG_INFINITY;
            let mut max2 = f32::NEG_INFINITY;
            let mut max3 = f32::NEG_INFINITY;

            #[cfg(target_arch = "x86_64")]
            if use_avx512 && head_dim == 64 {
                // SAFETY: runtime detection confirmed AVX-512F and head_dim == 64.
                unsafe {
                    attn_qk4_d64_avx512(
                        q0,
                        q1,
                        q2,
                        q3,
                        k_h,
                        kv_len,
                        scale,
                        &mut scores0,
                        &mut scores1,
                        &mut scores2,
                        &mut scores3,
                        &mut max0,
                        &mut max1,
                        &mut max2,
                        &mut max3,
                    );
                }
            } else if use_avx2 {
                // SAFETY: runtime detection confirmed AVX2 + FMA.
                unsafe {
                    attn_qk4_avx2(
                        q0,
                        q1,
                        q2,
                        q3,
                        k_h,
                        kv_len,
                        head_dim,
                        scale,
                        &mut scores0,
                        &mut scores1,
                        &mut scores2,
                        &mut scores3,
                        &mut max0,
                        &mut max1,
                        &mut max2,
                        &mut max3,
                    );
                }
            } else {
                for kj in 0..kv_len {
                    let kr = &k_h[kj * head_dim..(kj + 1) * head_dim];
                    let s0 = dot_f32(q0, kr) * scale;
                    let s1 = dot_f32(q1, kr) * scale;
                    let s2 = dot_f32(q2, kr) * scale;
                    let s3 = dot_f32(q3, kr) * scale;
                    scores0[kj] = s0;
                    scores1[kj] = s1;
                    scores2[kj] = s2;
                    scores3[kj] = s3;
                    if s0 > max0 {
                        max0 = s0;
                    }
                    if s1 > max1 {
                        max1 = s1;
                    }
                    if s2 > max2 {
                        max2 = s2;
                    }
                    if s3 > max3 {
                        max3 = s3;
                    }
                }
            }
            #[cfg(not(target_arch = "x86_64"))]
            {
                let _ = (use_avx512, use_avx2);
                for kj in 0..kv_len {
                    let kr = &k_h[kj * head_dim..(kj + 1) * head_dim];
                    let s0 = dot_f32(q0, kr) * scale;
                    let s1 = dot_f32(q1, kr) * scale;
                    let s2 = dot_f32(q2, kr) * scale;
                    let s3 = dot_f32(q3, kr) * scale;
                    scores0[kj] = s0;
                    scores1[kj] = s1;
                    scores2[kj] = s2;
                    scores3[kj] = s3;
                    if s0 > max0 {
                        max0 = s0;
                    }
                    if s1 > max1 {
                        max1 = s1;
                    }
                    if s2 > max2 {
                        max2 = s2;
                    }
                    if s3 > max3 {
                        max3 = s3;
                    }
                }
            }

            softmax_in_place(&mut scores0, max0, use_avx512, use_avx2);
            softmax_in_place(&mut scores1, max1, use_avx512, use_avx2);
            softmax_in_place(&mut scores2, max2, use_avx512, use_avx2);
            softmax_in_place(&mut scores3, max3, use_avx512, use_avx2);

            let out_slice = &mut head_out[qi * head_dim..(qi + 4) * head_dim];
            #[cfg(target_arch = "x86_64")]
            if use_avx512 && head_dim == 64 {
                // SAFETY: runtime detection confirmed AVX-512F and head_dim == 64.
                unsafe {
                    attn_pv4_d64_avx512(&scores0, &scores1, &scores2, &scores3, v_h, kv_len, out_slice);
                }
            } else if use_avx2 && head_dim == 64 {
                // SAFETY: runtime detection confirmed AVX2 + FMA and head_dim == 64.
                unsafe {
                    attn_pv4_d64_avx2(&scores0, &scores1, &scores2, &scores3, v_h, kv_len, out_slice);
                }
            } else if use_avx2 {
                out_slice.fill(0.0);
                // SAFETY: runtime detection confirmed AVX2 + FMA.
                unsafe {
                    attn_pv4_avx2(&scores0, &scores1, &scores2, &scores3, v_h, kv_len, head_dim, out_slice);
                }
            } else {
                out_slice.fill(0.0);
                let (o0, rest) = out_slice.split_at_mut(head_dim);
                let (o1, rest) = rest.split_at_mut(head_dim);
                let (o2, o3) = rest.split_at_mut(head_dim);
                for kj in 0..kv_len {
                    let vr = &v_h[kj * head_dim..(kj + 1) * head_dim];
                    axpy_f32(scores0[kj], vr, o0);
                    axpy_f32(scores1[kj], vr, o1);
                    axpy_f32(scores2[kj], vr, o2);
                    axpy_f32(scores3[kj], vr, o3);
                }
            }
            #[cfg(not(target_arch = "x86_64"))]
            {
                out_slice.fill(0.0);
                let (o0, rest) = out_slice.split_at_mut(head_dim);
                let (o1, rest) = rest.split_at_mut(head_dim);
                let (o2, o3) = rest.split_at_mut(head_dim);
                for kj in 0..kv_len {
                    let vr = &v_h[kj * head_dim..(kj + 1) * head_dim];
                    axpy_f32(scores0[kj], vr, o0);
                    axpy_f32(scores1[kj], vr, o1);
                    axpy_f32(scores2[kj], vr, o2);
                    axpy_f32(scores3[kj], vr, o3);
                }
            }
            qi += 4;
        }

        while qi < q_len {
            let q_row = &q_h[qi * head_dim..(qi + 1) * head_dim];
            let mut max_s = f32::NEG_INFINITY;
            for kj in 0..kv_len {
                let s = dot_f32(q_row, &k_h[kj * head_dim..(kj + 1) * head_dim]) * scale;
                scores0[kj] = s;
                if s > max_s {
                    max_s = s;
                }
            }
            softmax_in_place(&mut scores0, max_s, use_avx512, use_avx2);
            let out_row = &mut head_out[qi * head_dim..(qi + 1) * head_dim];
            out_row.fill(0.0);
            for (kj, &w) in scores0.iter().enumerate() {
                axpy_f32(w, &v_h[kj * head_dim..(kj + 1) * head_dim], out_row);
            }
            qi += 1;
        }
    });
}

#[allow(clippy::too_many_arguments)]
fn multihead_attention_causal_cached(
    q: &[f32],
    cached_k: &[Vec<f32>],
    cached_v: &[Vec<f32>],
    past_len: usize,
    q_len: usize,
    kv_len: usize,
    heads: usize,
    head_dim: usize,
) -> Vec<f32> {
    let scale = 1.0 / (head_dim as f32).sqrt();
    let q_stride = q_len * head_dim;
    let mut out = vec![0.0f32; heads * q_stride];

    out.par_chunks_exact_mut(q_stride).enumerate().for_each(|(h, head_out)| {
        let q_h = &q[h * q_stride..(h + 1) * q_stride];
        let k_h = &cached_k[h];
        let v_h = &cached_v[h];
        let mut scores = vec![0.0f32; kv_len];

        for qi in 0..q_len {
            let attend_len = past_len + qi + 1;
            let q_row = &q_h[qi * head_dim..(qi + 1) * head_dim];
            let mut max_s = f32::NEG_INFINITY;
            for kj in 0..attend_len {
                let s = dot_f32(q_row, &k_h[kj * head_dim..(kj + 1) * head_dim]) * scale;
                scores[kj] = s;
                if s > max_s {
                    max_s = s;
                }
            }
            let mut sum_exp = 0.0f32;
            for s in &mut scores[..attend_len] {
                let e = (*s - max_s).exp();
                *s = e;
                sum_exp += e;
            }
            let inv_sum = if sum_exp > 0.0 { 1.0 / sum_exp } else { 0.0 };
            let out_row = &mut head_out[qi * head_dim..(qi + 1) * head_dim];
            out_row.fill(0.0);
            for (kj, &w_raw) in scores[..attend_len].iter().enumerate() {
                let w = w_raw * inv_sum;
                axpy_f32(w, &v_h[kj * head_dim..(kj + 1) * head_dim], out_row);
            }
        }
    });
    out
}

/// Computes `out[M, N] = a[M, K] @ w_bf16[N, K]^T + bias[N]` using AVX2+FMA tiled GEMM with scalar fallback.
#[allow(clippy::too_many_arguments)]
fn gemm_f32_bf16(
    a: &[f32],
    m: usize,
    k: usize,
    w_bf16: &[u16],
    n: usize,
    bias: Option<&[f32]>,
    out: &mut [f32],
    packed_b: &mut Vec<f32>,
) {
    assert_eq!(a.len(), m.checked_mul(k).expect("a matrix dimensions overflow"));
    assert_eq!(w_bf16.len(), n.checked_mul(k).expect("weight matrix dimensions overflow"));
    assert_eq!(out.len(), m.checked_mul(n).expect("output matrix dimensions overflow"));
    if let Some(b) = bias {
        assert_eq!(b.len(), n);
    }
    if m == 0 || n == 0 {
        return;
    }

    if m == 1 {
        matvec_f32_bf16(a, k, w_bf16, n, bias, out);
        return;
    }

    if let Some(b) = bias {
        out.par_chunks_exact_mut(n).for_each(|row| row.copy_from_slice(b));
    } else {
        out.fill(0.0);
    }

    #[cfg(target_arch = "x86_64")]
    let use_avx512 = has_avx512f();
    #[cfg(not(target_arch = "x86_64"))]
    let use_avx512 = false;
    let use_avx2 = has_avx2_fma();

    #[cfg(target_arch = "x86_64")]
    if use_avx512 {
        gemm_f32_bf16_avx512(a, m, k, w_bf16, n, out, packed_b);
        return;
    }

    let max_kc = k.min(GEMM_KC);
    let total_panels = n.div_ceil(GEMM_NR);
    let needed_packed = total_panels * max_kc * GEMM_NR;
    if packed_b.len() < needed_packed {
        packed_b.resize(needed_packed, 0.0);
    }

    // Single outer K-loop: one parallel B-pack sweep + one parallel M-chunk compute sweep per K-block,
    // cutting Rayon barriers by ~80x while keeping each NC slab hot in L2 across all MC rows.
    for k0 in (0..k).step_by(GEMM_KC) {
        let kc = (k - k0).min(GEMM_KC);
        let panel_stride = kc * GEMM_NR;
        let active_packed = &mut packed_b[..total_panels * panel_stride];

        active_packed.par_chunks_exact_mut(panel_stride).enumerate().for_each(|(panel, dst)| {
            let n0 = panel * GEMM_NR;
            let n_rem = (n - n0).min(GEMM_NR);
            pack_bf16_panel(w_bf16, k, k0, kc, n0, n_rem, GEMM_NR, dst, use_avx2);
        });

        let mc = if m >= 96 { GEMM_MC } else { GEMM_MR };
        out.par_chunks_mut(mc * n).enumerate().for_each(|(chunk_idx, c_chunk)| {
            let m_start = chunk_idx * mc;
            let m_count = c_chunk.len() / n;
            for n_block in (0..n).step_by(GEMM_NC_AVX2) {
                let first_panel = n_block / GEMM_NR;
                let end_panel = (n_block + GEMM_NC_AVX2).min(n).div_ceil(GEMM_NR);
                let mut m_rel = 0usize;
                while m_rel + GEMM_MR <= m_count {
                    let a0 = &a[(m_start + m_rel) * k + k0..(m_start + m_rel) * k + k0 + kc];
                    let a1 = &a[(m_start + m_rel + 1) * k + k0..(m_start + m_rel + 1) * k + k0 + kc];
                    let a2 = &a[(m_start + m_rel + 2) * k + k0..(m_start + m_rel + 2) * k + k0 + kc];
                    let a3 = &a[(m_start + m_rel + 3) * k + k0..(m_start + m_rel + 3) * k + k0 + kc];
                    let a4 = &a[(m_start + m_rel + 4) * k + k0..(m_start + m_rel + 4) * k + k0 + kc];
                    let a5 = &a[(m_start + m_rel + 5) * k + k0..(m_start + m_rel + 5) * k + k0 + kc];
                    let a_rows = [a0, a1, a2, a3, a4, a5];

                    for panel in first_panel..end_panel {
                        let n0 = panel * GEMM_NR;
                        let n_rem = (n - n0).min(GEMM_NR);
                        let b_panel = &active_packed[panel * panel_stride..(panel + 1) * panel_stride];
                        if use_avx2 && n_rem == GEMM_NR {
                            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
                            unsafe {
                                microkernel_6x16_accum_avx2(a_rows, b_panel, kc, c_chunk, m_rel, n, n0);
                            }
                            #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
                            {
                                let mut tile = [[0.0f32; GEMM_NR]; GEMM_MR];
                                microkernel_6x16_scalar(a_rows, b_panel, kc, &mut tile);
                                for r in 0..GEMM_MR {
                                    let dst = &mut c_chunk[(m_rel + r) * n + n0..(m_rel + r) * n + n0 + n_rem];
                                    for j in 0..n_rem {
                                        dst[j] += tile[r][j];
                                    }
                                }
                            }
                        } else {
                            let mut tile = [[0.0f32; GEMM_NR]; GEMM_MR];
                            if use_avx2 {
                                #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
                                unsafe {
                                    microkernel_6x16_avx2(a_rows, b_panel, kc, &mut tile);
                                }
                            } else {
                                microkernel_6x16_scalar(a_rows, b_panel, kc, &mut tile);
                            }
                            for r in 0..GEMM_MR {
                                let dst = &mut c_chunk[(m_rel + r) * n + n0..(m_rel + r) * n + n0 + n_rem];
                                for j in 0..n_rem {
                                    dst[j] += tile[r][j];
                                }
                            }
                        }
                    }
                    m_rel += GEMM_MR;
                }

                while m_rel < m_count {
                    let a_row = &a[(m_start + m_rel) * k + k0..(m_start + m_rel) * k + k0 + kc];
                    for panel in first_panel..end_panel {
                        let n0 = panel * GEMM_NR;
                        let n_rem = (n - n0).min(GEMM_NR);
                        let b_panel = &active_packed[panel * panel_stride..(panel + 1) * panel_stride];
                        let mut tile = [0.0f32; GEMM_NR];
                        if use_avx2 {
                            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
                            unsafe {
                                microkernel_1x16_avx2(a_row, b_panel, kc, &mut tile);
                            }
                        } else {
                            microkernel_1x16_scalar(a_row, b_panel, kc, &mut tile);
                        }
                        let dst = &mut c_chunk[m_rel * n + n0..m_rel * n + n0 + n_rem];
                        for j in 0..n_rem {
                            dst[j] += tile[j];
                        }
                    }
                    m_rel += 1;
                }
            }
        });
    }
}

#[cfg(target_arch = "x86_64")]
fn gemm_f32_bf16_avx512(
    a: &[f32],
    m: usize,
    k: usize,
    w_bf16: &[u16],
    n: usize,
    out: &mut [f32],
    packed_b: &mut Vec<f32>,
) {
    let max_kc = k.min(GEMM_KC);
    let total_panels = n.div_ceil(GEMM_NR_512);
    let needed_packed = total_panels * max_kc * GEMM_NR_512;
    if packed_b.len() < needed_packed {
        packed_b.resize(needed_packed, 0.0);
    }

    for k0 in (0..k).step_by(GEMM_KC) {
        let kc = (k - k0).min(GEMM_KC);
        let panel_stride = kc * GEMM_NR_512;
        let active_packed = &mut packed_b[..total_panels * panel_stride];

        active_packed.par_chunks_exact_mut(panel_stride).enumerate().for_each(|(panel, dst)| {
            let n0 = panel * GEMM_NR_512;
            let n_rem = (n - n0).min(GEMM_NR_512);
            pack_bf16_panel(w_bf16, k, k0, kc, n0, n_rem, GEMM_NR_512, dst, true);
        });

        let mc = if m >= 96 { GEMM_MC_512 } else { GEMM_MR_512 };
        out.par_chunks_mut(mc * n).enumerate().for_each(|(chunk_idx, c_chunk)| {
            let m_start = chunk_idx * mc;
            let m_count = c_chunk.len() / n;
            // Pack this thread's `[m_count, kc]` strip of A once into contiguous L2/L1 storage,
            // eliminating 4 KiB L1D set-associativity conflict misses when k is a multiple of 1024 (e.g. fc2 k=5120).
            let full_strips = m_count / GEMM_MR_512;
            let mut a_packed = vec![0.0f32; full_strips * kc * GEMM_MR_512];
            for s in 0..full_strips {
                let dst = &mut a_packed[s * kc * GEMM_MR_512..(s + 1) * kc * GEMM_MR_512];
                let r_base = m_start + s * GEMM_MR_512;
                for r in 0..GEMM_MR_512 {
                    let src = &a[(r_base + r) * k + k0..(r_base + r) * k + k0 + kc];
                    for (kk, &val) in src.iter().enumerate() {
                        dst[kk * GEMM_MR_512 + r] = val;
                    }
                }
            }

            for n_block in (0..n).step_by(GEMM_NC_AVX512) {
                let first_panel = n_block / GEMM_NR_512;
                let end_panel = (n_block + GEMM_NC_AVX512).min(n).div_ceil(GEMM_NR_512);
                for s in 0..full_strips {
                    let m_rel = s * GEMM_MR_512;
                    let a_strip = &a_packed[s * kc * GEMM_MR_512..(s + 1) * kc * GEMM_MR_512];
                    for panel in first_panel..end_panel {
                        let n0 = panel * GEMM_NR_512;
                        let n_rem = (n - n0).min(GEMM_NR_512);
                        let b_panel = &active_packed[panel * panel_stride..(panel + 1) * panel_stride];
                        if n_rem == GEMM_NR_512 {
                            // SAFETY: runtime detection confirmed AVX-512F and full 8x32 tile fits.
                            unsafe {
                                microkernel_8x32_packed_accum_avx512(a_strip, b_panel, kc, c_chunk, m_rel, n, n0);
                            }
                        } else {
                            let mut tile = [[0.0f32; GEMM_NR_512]; GEMM_MR_512];
                            // SAFETY: runtime detection confirmed AVX-512F.
                            unsafe {
                                microkernel_8x32_packed_avx512(a_strip, b_panel, kc, &mut tile);
                            }
                            for (r, tile_row) in tile.iter().enumerate() {
                                let dst = &mut c_chunk[(m_rel + r) * n + n0..(m_rel + r) * n + n0 + n_rem];
                                for (d, &v) in dst.iter_mut().zip(tile_row.iter()) {
                                    *d += v;
                                }
                            }
                        }
                    }
                }

                let mut m_rel = full_strips * GEMM_MR_512;
                while m_rel < m_count {
                    let a_row = &a[(m_start + m_rel) * k + k0..(m_start + m_rel) * k + k0 + kc];
                    for panel in first_panel..end_panel {
                        let n0 = panel * GEMM_NR_512;
                        let n_rem = (n - n0).min(GEMM_NR_512);
                        let b_panel = &active_packed[panel * panel_stride..(panel + 1) * panel_stride];
                        let mut tile = [0.0f32; GEMM_NR_512];
                        // SAFETY: runtime detection confirmed AVX-512F.
                        unsafe {
                            microkernel_1x32_avx512(a_row, b_panel, kc, &mut tile);
                        }
                        let dst = &mut c_chunk[m_rel * n + n0..m_rel * n + n0 + n_rem];
                        for (d, &v) in dst.iter_mut().zip(tile.iter()) {
                            *d += v;
                        }
                    }
                    m_rel += 1;
                }
            }
        });
    }
}

/// Packs `[n_rem, kc]` BF16 weight rows from `w_bf16[n0..n0+n_rem, k0..k0+kc]` into transposed
/// `[kc, nr]` f32 panel layout with zero-padding for `j >= n_rem`.
#[allow(clippy::too_many_arguments)]
fn pack_bf16_panel(
    w_bf16: &[u16],
    k: usize,
    k0: usize,
    kc: usize,
    n0: usize,
    n_rem: usize,
    nr: usize,
    dst: &mut [f32],
    use_avx2: bool,
) {
    assert!(dst.len() >= kc * nr);
    #[cfg(target_arch = "x86_64")]
    if use_avx2 {
        // SAFETY: caller verified AVX2 availability.
        unsafe { pack_bf16_panel_avx2(w_bf16, k, k0, kc, n0, n_rem, nr, dst) };
        return;
    }
    let _ = use_avx2;
    pack_bf16_panel_scalar(w_bf16, k, k0, kc, n0, n_rem, nr, dst);
}

#[allow(clippy::too_many_arguments)]
fn pack_bf16_panel_scalar(
    w_bf16: &[u16],
    k: usize,
    k0: usize,
    kc: usize,
    n0: usize,
    n_rem: usize,
    nr: usize,
    dst: &mut [f32],
) {
    for kk in 0..kc {
        let row_dst = &mut dst[kk * nr..(kk + 1) * nr];
        for j in 0..n_rem {
            row_dst[j] = bf16_to_f32(w_bf16[(n0 + j) * k + k0 + kk]);
        }
        row_dst[n_rem..nr].fill(0.0);
    }
}

/// Sequential cache-line BF16->f32 8x8 transpose packing along `kk`, avoiding 10 KiB strided scalar loads.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn pack_bf16_panel_avx2(
    w_bf16: &[u16],
    k: usize,
    k0: usize,
    kc: usize,
    n0: usize,
    n_rem: usize,
    nr: usize,
    dst: &mut [f32],
) {
    use std::arch::x86_64::*;

    assert!(dst.len() >= kc * nr);
    assert!(n_rem <= nr);
    if n_rem > 0 {
        assert!((n0 + n_rem - 1) * k + k0 + kc <= w_bf16.len());
    }

    let wp = w_bf16.as_ptr();
    let dp = dst.as_mut_ptr();
    let mut j = 0usize;
    while j + 8 <= n_rem {
        let p0 = unsafe { wp.add((n0 + j) * k + k0) };
        let p1 = unsafe { wp.add((n0 + j + 1) * k + k0) };
        let p2 = unsafe { wp.add((n0 + j + 2) * k + k0) };
        let p3 = unsafe { wp.add((n0 + j + 3) * k + k0) };
        let p4 = unsafe { wp.add((n0 + j + 4) * k + k0) };
        let p5 = unsafe { wp.add((n0 + j + 5) * k + k0) };
        let p6 = unsafe { wp.add((n0 + j + 6) * k + k0) };
        let p7 = unsafe { wp.add((n0 + j + 7) * k + k0) };

        let mut kk = 0usize;
        while kk + 8 <= kc {
            let load8 = |p: *const u16| -> __m256 {
                let raw = unsafe { _mm_loadu_si128(p.add(kk).cast::<__m128i>()) };
                _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(raw), 16))
            };
            let r0 = load8(p0);
            let r1 = load8(p1);
            let r2 = load8(p2);
            let r3 = load8(p3);
            let r4 = load8(p4);
            let r5 = load8(p5);
            let r6 = load8(p6);
            let r7 = load8(p7);

            let t0 = _mm256_unpacklo_ps(r0, r1);
            let t1 = _mm256_unpackhi_ps(r0, r1);
            let t2 = _mm256_unpacklo_ps(r2, r3);
            let t3 = _mm256_unpackhi_ps(r2, r3);
            let t4 = _mm256_unpacklo_ps(r4, r5);
            let t5 = _mm256_unpackhi_ps(r4, r5);
            let t6 = _mm256_unpacklo_ps(r6, r7);
            let t7 = _mm256_unpackhi_ps(r6, r7);

            let s0 = _mm256_shuffle_ps(t0, t2, 0x44);
            let s1 = _mm256_shuffle_ps(t0, t2, 0xEE);
            let s2 = _mm256_shuffle_ps(t1, t3, 0x44);
            let s3 = _mm256_shuffle_ps(t1, t3, 0xEE);
            let s4 = _mm256_shuffle_ps(t4, t6, 0x44);
            let s5 = _mm256_shuffle_ps(t4, t6, 0xEE);
            let s6 = _mm256_shuffle_ps(t5, t7, 0x44);
            let s7 = _mm256_shuffle_ps(t5, t7, 0xEE);

            unsafe {
                _mm256_storeu_ps(dp.add(kk * nr + j), _mm256_permute2f128_ps(s0, s4, 0x20));
                _mm256_storeu_ps(dp.add((kk + 1) * nr + j), _mm256_permute2f128_ps(s1, s5, 0x20));
                _mm256_storeu_ps(dp.add((kk + 2) * nr + j), _mm256_permute2f128_ps(s2, s6, 0x20));
                _mm256_storeu_ps(dp.add((kk + 3) * nr + j), _mm256_permute2f128_ps(s3, s7, 0x20));
                _mm256_storeu_ps(dp.add((kk + 4) * nr + j), _mm256_permute2f128_ps(s0, s4, 0x31));
                _mm256_storeu_ps(dp.add((kk + 5) * nr + j), _mm256_permute2f128_ps(s1, s5, 0x31));
                _mm256_storeu_ps(dp.add((kk + 6) * nr + j), _mm256_permute2f128_ps(s2, s6, 0x31));
                _mm256_storeu_ps(dp.add((kk + 7) * nr + j), _mm256_permute2f128_ps(s3, s7, 0x31));
            }
            kk += 8;
        }
        while kk < kc {
            for r in 0..8 {
                dst[kk * nr + j + r] = bf16_to_f32(w_bf16[(n0 + j + r) * k + k0 + kk]);
            }
            kk += 1;
        }
        j += 8;
    }

    if j < n_rem {
        for jj in j..n_rem {
            let row = &w_bf16[(n0 + jj) * k + k0..(n0 + jj) * k + k0 + kc];
            for (kk, &bits) in row.iter().enumerate() {
                dst[kk * nr + jj] = bf16_to_f32(bits);
            }
        }
    }
    if n_rem < nr {
        for kk in 0..kc {
            dst[kk * nr + n_rem..(kk + 1) * nr].fill(0.0);
        }
    }
}

fn matvec_f32_bf16(x: &[f32], k: usize, w_bf16: &[u16], n: usize, bias: Option<&[f32]>, out: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    let use_avx512 = has_avx512f();
    #[cfg(not(target_arch = "x86_64"))]
    let use_avx512 = false;
    let use_avx2 = has_avx2_fma();
    let compute_block = |o0: usize, dst: &mut [f32]| {
        let len = dst.len();
        let mut i = 0usize;
        while i + 4 <= len {
            let w0 = &w_bf16[(o0 + i) * k..(o0 + i + 1) * k];
            let w1 = &w_bf16[(o0 + i + 1) * k..(o0 + i + 2) * k];
            let w2 = &w_bf16[(o0 + i + 2) * k..(o0 + i + 3) * k];
            let w3 = &w_bf16[(o0 + i + 3) * k..(o0 + i + 4) * k];
            #[cfg(target_arch = "x86_64")]
            let acc = if use_avx512 {
                unsafe { dot4_f32_bf16_avx512(x, w0, w1, w2, w3) }
            } else if use_avx2 {
                unsafe { dot4_f32_bf16_avx2(x, w0, w1, w2, w3) }
            } else {
                dot4_f32_bf16_scalar(x, w0, w1, w2, w3)
            };
            #[cfg(not(target_arch = "x86_64"))]
            let acc = {
                let _ = use_avx512;
                if use_avx2 {
                    #[cfg(target_arch = "x86")]
                    unsafe {
                        dot4_f32_bf16_avx2(x, w0, w1, w2, w3)
                    }
                    #[cfg(not(target_arch = "x86"))]
                    {
                        dot4_f32_bf16_scalar(x, w0, w1, w2, w3)
                    }
                } else {
                    dot4_f32_bf16_scalar(x, w0, w1, w2, w3)
                }
            };
            for r in 0..4 {
                dst[i + r] = acc[r] + bias.map_or(0.0, |b| b[o0 + i + r]);
            }
            i += 4;
        }
        while i < len {
            let w_row = &w_bf16[(o0 + i) * k..(o0 + i + 1) * k];
            #[cfg(target_arch = "x86_64")]
            let acc = if use_avx512 {
                unsafe { dot1_f32_bf16_avx512(x, w_row) }
            } else if use_avx2 {
                unsafe { dot1_f32_bf16_avx2(x, w_row) }
            } else {
                dot1_f32_bf16_scalar(x, w_row)
            };
            #[cfg(not(target_arch = "x86_64"))]
            let acc = if use_avx2 {
                #[cfg(target_arch = "x86")]
                unsafe {
                    dot1_f32_bf16_avx2(x, w_row)
                }
                #[cfg(not(target_arch = "x86"))]
                {
                    dot1_f32_bf16_scalar(x, w_row)
                }
            } else {
                dot1_f32_bf16_scalar(x, w_row)
            };
            dst[i] = acc + bias.map_or(0.0, |b| b[o0 + i]);
            i += 1;
        }
    };

    if n * k >= 32_768 {
        const BLOCK: usize = 64;
        out.par_chunks_mut(BLOCK).enumerate().for_each(|(blk, dst)| {
            compute_block(blk * BLOCK, dst);
        });
    } else {
        compute_block(0, out);
    }
}

#[inline]
fn has_avx512f() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("avx512f")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

#[inline]
fn has_avx512bf16() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("avx512f") && std::arch::is_x86_feature_detected!("avx512bf16")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Hardware AVX-512 BF16 GEMM (`vdpbf16ps`) computing `out[M, N] = bf16(a) @ w_bf16^T + bias`
/// with FP32 accumulation (2x FLOP/s and 2x lower cache/memory footprint vs FP32 AVX-512).
#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
fn gemm_bf16_avx512bf16(
    a: &[f32],
    m: usize,
    k: usize,
    w_bf16: &[u16],
    n: usize,
    bias: Option<&[f32]>,
    out: &mut [f32],
    packed_b: &mut Vec<f32>,
) {
    assert_eq!(a.len(), m.checked_mul(k).expect("a matrix dimensions overflow"));
    assert_eq!(w_bf16.len(), n.checked_mul(k).expect("weight matrix dimensions overflow"));
    assert_eq!(out.len(), m.checked_mul(n).expect("output matrix dimensions overflow"));
    if let Some(b) = bias {
        assert_eq!(b.len(), n);
    }
    if m == 0 || n == 0 {
        return;
    }

    if let Some(b) = bias {
        out.par_chunks_exact_mut(n).for_each(|row| row.copy_from_slice(b));
    } else {
        out.fill(0.0);
    }

    const KC_BF16: usize = 512;
    let max_pairs = k.min(KC_BF16).div_ceil(2);
    let total_panels = n.div_ceil(GEMM_NR_512);
    let needed_packed = total_panels * max_pairs * GEMM_NR_512;
    if packed_b.len() < needed_packed {
        packed_b.resize(needed_packed, 0.0);
    }

    for k0 in (0..k).step_by(KC_BF16) {
        let kc = (k - k0).min(KC_BF16);
        let kc_pairs = kc.div_ceil(2);
        let panel_stride = kc_pairs * GEMM_NR_512;
        let active_packed = &mut packed_b[..total_panels * panel_stride];

        // Pack BF16 pairs directly as `u32` (stored in `f32` slots via `from_bits`) with sequential reads.
        active_packed.par_chunks_exact_mut(panel_stride).enumerate().for_each(|(panel, dst)| {
            let n0 = panel * GEMM_NR_512;
            let n_rem = (n - n0).min(GEMM_NR_512);
            // SAFETY: runtime detection confirmed AVX-512F + AVX-512BF16 (implies AVX2).
            unsafe {
                pack_bf16_pairs_panel_avx2(w_bf16, k, k0, kc, kc_pairs, n0, n_rem, dst);
            }
        });

        let mc = if m >= 96 { GEMM_MC_512 } else { GEMM_MR_512 };
        out.par_chunks_mut(mc * n).enumerate().for_each(|(chunk_idx, c_chunk)| {
            let m_start = chunk_idx * mc;
            let m_count = c_chunk.len() / n;
            let full_strips = m_count / GEMM_MR_512;
            let mut a_packed = vec![0u32; full_strips * kc_pairs * GEMM_MR_512];
            for s in 0..full_strips {
                let dst = &mut a_packed[s * kc_pairs * GEMM_MR_512..(s + 1) * kc_pairs * GEMM_MR_512];
                let r_base = m_start + s * GEMM_MR_512;
                for r in 0..GEMM_MR_512 {
                    let src = &a[(r_base + r) * k + k0..(r_base + r) * k + k0 + kc];
                    let full_pairs = kc / 2;
                    for kp in 0..full_pairs {
                        let lo = u32::from(f32_to_bf16(src[2 * kp]));
                        let hi = u32::from(f32_to_bf16(src[2 * kp + 1]));
                        dst[kp * GEMM_MR_512 + r] = lo | (hi << 16);
                    }
                    if !kc.is_multiple_of(2) {
                        dst[full_pairs * GEMM_MR_512 + r] = u32::from(f32_to_bf16(src[kc - 1]));
                    }
                }
            }

            for n_block in (0..n).step_by(GEMM_NC_AVX512) {
                let first_panel = n_block / GEMM_NR_512;
                let end_panel = (n_block + GEMM_NC_AVX512).min(n).div_ceil(GEMM_NR_512);
                for s in 0..full_strips {
                    let m_rel = s * GEMM_MR_512;
                    let a_strip = &a_packed[s * kc_pairs * GEMM_MR_512..(s + 1) * kc_pairs * GEMM_MR_512];
                    for panel in first_panel..end_panel {
                        let n0 = panel * GEMM_NR_512;
                        let n_rem = (n - n0).min(GEMM_NR_512);
                        let b_panel = &active_packed[panel * panel_stride..(panel + 1) * panel_stride];
                        if n_rem == GEMM_NR_512 {
                            // SAFETY: runtime detection confirmed AVX-512BF16 and full 8x32 tile fits.
                            unsafe {
                                microkernel_8x32_bf16_accum_avx512(a_strip, b_panel, kc_pairs, c_chunk, m_rel, n, n0);
                            }
                        } else {
                            let mut tile = [[0.0f32; GEMM_NR_512]; GEMM_MR_512];
                            // SAFETY: runtime detection confirmed AVX-512BF16.
                            unsafe {
                                microkernel_8x32_bf16_avx512(a_strip, b_panel, kc_pairs, &mut tile);
                            }
                            for (r, tile_row) in tile.iter().enumerate() {
                                let dst = &mut c_chunk[(m_rel + r) * n + n0..(m_rel + r) * n + n0 + n_rem];
                                for (d, &v) in dst.iter_mut().zip(tile_row.iter()) {
                                    *d += v;
                                }
                            }
                        }
                    }
                }

                let mut m_rel = full_strips * GEMM_MR_512;
                if m_rel < m_count {
                    let mut a_row_pairs = vec![0u32; kc_pairs];
                    while m_rel < m_count {
                        let src = &a[(m_start + m_rel) * k + k0..(m_start + m_rel) * k + k0 + kc];
                        let full_pairs = kc / 2;
                        for kp in 0..full_pairs {
                            a_row_pairs[kp] =
                                u32::from(f32_to_bf16(src[2 * kp])) | (u32::from(f32_to_bf16(src[2 * kp + 1])) << 16);
                        }
                        if !kc.is_multiple_of(2) {
                            a_row_pairs[full_pairs] = u32::from(f32_to_bf16(src[kc - 1]));
                        }
                        for panel in first_panel..end_panel {
                            let n0 = panel * GEMM_NR_512;
                            let n_rem = (n - n0).min(GEMM_NR_512);
                            let b_panel = &active_packed[panel * panel_stride..(panel + 1) * panel_stride];
                            let mut tile = [0.0f32; GEMM_NR_512];
                            // SAFETY: runtime detection confirmed AVX-512BF16.
                            unsafe {
                                microkernel_1x32_bf16_avx512(&a_row_pairs, b_panel, kc_pairs, &mut tile);
                            }
                            let dst = &mut c_chunk[m_rel * n + n0..m_rel * n + n0 + n_rem];
                            for (d, &v) in dst.iter_mut().zip(tile.iter()) {
                                *d += v;
                            }
                        }
                        m_rel += 1;
                    }
                }
            }
        });
    }
}

/// Packs `[n_rem, kc]` BF16 weights into `[kc_pairs, 32]` u32 BF16-pair layout using 8x8 AVX2 transpose.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn pack_bf16_pairs_panel_avx2(
    w_bf16: &[u16],
    k: usize,
    k0: usize,
    kc: usize,
    kc_pairs: usize,
    n0: usize,
    n_rem: usize,
    dst: &mut [f32],
) {
    use std::arch::x86_64::*;

    assert!(dst.len() >= kc_pairs * GEMM_NR_512);
    assert!(n_rem <= GEMM_NR_512);
    if n_rem > 0 {
        assert!((n0 + n_rem - 1) * k + k0 + kc <= w_bf16.len());
    }

    let full_pairs = kc / 2;
    let wp = w_bf16.as_ptr();
    let dp = dst.as_mut_ptr();
    let mut j = 0usize;
    while j + 8 <= n_rem {
        let p0 = unsafe { wp.add((n0 + j) * k + k0) };
        let p1 = unsafe { wp.add((n0 + j + 1) * k + k0) };
        let p2 = unsafe { wp.add((n0 + j + 2) * k + k0) };
        let p3 = unsafe { wp.add((n0 + j + 3) * k + k0) };
        let p4 = unsafe { wp.add((n0 + j + 4) * k + k0) };
        let p5 = unsafe { wp.add((n0 + j + 5) * k + k0) };
        let p6 = unsafe { wp.add((n0 + j + 6) * k + k0) };
        let p7 = unsafe { wp.add((n0 + j + 7) * k + k0) };

        let mut kp = 0usize;
        while kp + 8 <= full_pairs {
            let r0 = unsafe { _mm256_loadu_ps(p0.add(2 * kp).cast()) };
            let r1 = unsafe { _mm256_loadu_ps(p1.add(2 * kp).cast()) };
            let r2 = unsafe { _mm256_loadu_ps(p2.add(2 * kp).cast()) };
            let r3 = unsafe { _mm256_loadu_ps(p3.add(2 * kp).cast()) };
            let r4 = unsafe { _mm256_loadu_ps(p4.add(2 * kp).cast()) };
            let r5 = unsafe { _mm256_loadu_ps(p5.add(2 * kp).cast()) };
            let r6 = unsafe { _mm256_loadu_ps(p6.add(2 * kp).cast()) };
            let r7 = unsafe { _mm256_loadu_ps(p7.add(2 * kp).cast()) };

            let t0 = _mm256_unpacklo_ps(r0, r1);
            let t1 = _mm256_unpackhi_ps(r0, r1);
            let t2 = _mm256_unpacklo_ps(r2, r3);
            let t3 = _mm256_unpackhi_ps(r2, r3);
            let t4 = _mm256_unpacklo_ps(r4, r5);
            let t5 = _mm256_unpackhi_ps(r4, r5);
            let t6 = _mm256_unpacklo_ps(r6, r7);
            let t7 = _mm256_unpackhi_ps(r6, r7);

            let s0 = _mm256_shuffle_ps(t0, t2, 0x44);
            let s1 = _mm256_shuffle_ps(t0, t2, 0xEE);
            let s2 = _mm256_shuffle_ps(t1, t3, 0x44);
            let s3 = _mm256_shuffle_ps(t1, t3, 0xEE);
            let s4 = _mm256_shuffle_ps(t4, t6, 0x44);
            let s5 = _mm256_shuffle_ps(t4, t6, 0xEE);
            let s6 = _mm256_shuffle_ps(t5, t7, 0x44);
            let s7 = _mm256_shuffle_ps(t5, t7, 0xEE);

            unsafe {
                _mm256_storeu_ps(dp.add(kp * GEMM_NR_512 + j), _mm256_permute2f128_ps(s0, s4, 0x20));
                _mm256_storeu_ps(dp.add((kp + 1) * GEMM_NR_512 + j), _mm256_permute2f128_ps(s1, s5, 0x20));
                _mm256_storeu_ps(dp.add((kp + 2) * GEMM_NR_512 + j), _mm256_permute2f128_ps(s2, s6, 0x20));
                _mm256_storeu_ps(dp.add((kp + 3) * GEMM_NR_512 + j), _mm256_permute2f128_ps(s3, s7, 0x20));
                _mm256_storeu_ps(dp.add((kp + 4) * GEMM_NR_512 + j), _mm256_permute2f128_ps(s0, s4, 0x31));
                _mm256_storeu_ps(dp.add((kp + 5) * GEMM_NR_512 + j), _mm256_permute2f128_ps(s1, s5, 0x31));
                _mm256_storeu_ps(dp.add((kp + 6) * GEMM_NR_512 + j), _mm256_permute2f128_ps(s2, s6, 0x31));
                _mm256_storeu_ps(dp.add((kp + 7) * GEMM_NR_512 + j), _mm256_permute2f128_ps(s3, s7, 0x31));
            }
            kp += 8;
        }
        while kp < full_pairs {
            for r in 0..8 {
                let lo = u32::from(w_bf16[(n0 + j + r) * k + k0 + 2 * kp]);
                let hi = u32::from(w_bf16[(n0 + j + r) * k + k0 + 2 * kp + 1]);
                dst[kp * GEMM_NR_512 + j + r] = f32::from_bits(lo | (hi << 16));
            }
            kp += 1;
        }
        if !kc.is_multiple_of(2) {
            for r in 0..8 {
                let lo = u32::from(w_bf16[(n0 + j + r) * k + k0 + kc - 1]);
                dst[full_pairs * GEMM_NR_512 + j + r] = f32::from_bits(lo);
            }
        }
        j += 8;
    }

    for jj in j..n_rem {
        let row = &w_bf16[(n0 + jj) * k + k0..(n0 + jj) * k + k0 + kc];
        for kp in 0..full_pairs {
            let lo = u32::from(row[2 * kp]);
            let hi = u32::from(row[2 * kp + 1]);
            dst[kp * GEMM_NR_512 + jj] = f32::from_bits(lo | (hi << 16));
        }
        if !kc.is_multiple_of(2) {
            dst[full_pairs * GEMM_NR_512 + jj] = f32::from_bits(u32::from(row[kc - 1]));
        }
    }
    if n_rem < GEMM_NR_512 {
        for kp in 0..kc_pairs {
            dst[kp * GEMM_NR_512 + n_rem..(kp + 1) * GEMM_NR_512].fill(0.0);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bf16")]
#[inline]
unsafe fn dpbf16_ps(
    acc: std::arch::x86_64::__m512,
    a: std::arch::x86_64::__m512,
    b: std::arch::x86_64::__m512,
) -> std::arch::x86_64::__m512 {
    let mut out = acc;
    // SAFETY: caller enabled `avx512bf16`; `vdpbf16ps` is pure register-to-register BF16 FMA into FP32.
    unsafe {
        std::arch::asm!(
            "vdpbf16ps {acc}, {a}, {b}",
            acc = inout(zmm_reg) out,
            a = in(zmm_reg) a,
            b = in(zmm_reg) b,
            options(pure, nomem, nostack),
        );
    }
    out
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bf16")]
unsafe fn microkernel_8x32_bf16_accum_avx512(
    a_packed: &[u32],
    b_panel: &[f32],
    kc_pairs: usize,
    c_chunk: &mut [f32],
    m_rel: usize,
    n: usize,
    n0: usize,
) {
    use std::arch::x86_64::*;

    assert!(a_packed.len() >= kc_pairs * GEMM_MR_512);
    assert!(b_panel.len() >= kc_pairs * GEMM_NR_512);
    assert!((m_rel + GEMM_MR_512 - 1) * n + n0 + GEMM_NR_512 <= c_chunk.len());

    let cp = c_chunk.as_mut_ptr();
    let (mut c00, mut c01) =
        unsafe { (_mm512_loadu_ps(cp.add(m_rel * n + n0)), _mm512_loadu_ps(cp.add(m_rel * n + n0 + 16))) };
    let (mut c10, mut c11) =
        unsafe { (_mm512_loadu_ps(cp.add((m_rel + 1) * n + n0)), _mm512_loadu_ps(cp.add((m_rel + 1) * n + n0 + 16))) };
    let (mut c20, mut c21) =
        unsafe { (_mm512_loadu_ps(cp.add((m_rel + 2) * n + n0)), _mm512_loadu_ps(cp.add((m_rel + 2) * n + n0 + 16))) };
    let (mut c30, mut c31) =
        unsafe { (_mm512_loadu_ps(cp.add((m_rel + 3) * n + n0)), _mm512_loadu_ps(cp.add((m_rel + 3) * n + n0 + 16))) };
    let (mut c40, mut c41) =
        unsafe { (_mm512_loadu_ps(cp.add((m_rel + 4) * n + n0)), _mm512_loadu_ps(cp.add((m_rel + 4) * n + n0 + 16))) };
    let (mut c50, mut c51) =
        unsafe { (_mm512_loadu_ps(cp.add((m_rel + 5) * n + n0)), _mm512_loadu_ps(cp.add((m_rel + 5) * n + n0 + 16))) };
    let (mut c60, mut c61) =
        unsafe { (_mm512_loadu_ps(cp.add((m_rel + 6) * n + n0)), _mm512_loadu_ps(cp.add((m_rel + 6) * n + n0 + 16))) };
    let (mut c70, mut c71) =
        unsafe { (_mm512_loadu_ps(cp.add((m_rel + 7) * n + n0)), _mm512_loadu_ps(cp.add((m_rel + 7) * n + n0 + 16))) };

    let ap = a_packed.as_ptr();
    let bp = b_panel.as_ptr();

    for kp in 0..kc_pairs {
        let ab = unsafe { ap.add(kp * 8) };
        let b0 = unsafe { _mm512_loadu_ps(bp.add(kp * 32)) };
        let b1 = unsafe { _mm512_loadu_ps(bp.add(kp * 32 + 16)) };

        let a0 = unsafe { _mm512_castsi512_ps(_mm512_set1_epi32(*ab as i32)) };
        c00 = unsafe { dpbf16_ps(c00, a0, b0) };
        c01 = unsafe { dpbf16_ps(c01, a0, b1) };

        let a1 = unsafe { _mm512_castsi512_ps(_mm512_set1_epi32(*ab.add(1) as i32)) };
        c10 = unsafe { dpbf16_ps(c10, a1, b0) };
        c11 = unsafe { dpbf16_ps(c11, a1, b1) };

        let a2 = unsafe { _mm512_castsi512_ps(_mm512_set1_epi32(*ab.add(2) as i32)) };
        c20 = unsafe { dpbf16_ps(c20, a2, b0) };
        c21 = unsafe { dpbf16_ps(c21, a2, b1) };

        let a3 = unsafe { _mm512_castsi512_ps(_mm512_set1_epi32(*ab.add(3) as i32)) };
        c30 = unsafe { dpbf16_ps(c30, a3, b0) };
        c31 = unsafe { dpbf16_ps(c31, a3, b1) };

        let a4 = unsafe { _mm512_castsi512_ps(_mm512_set1_epi32(*ab.add(4) as i32)) };
        c40 = unsafe { dpbf16_ps(c40, a4, b0) };
        c41 = unsafe { dpbf16_ps(c41, a4, b1) };

        let a5 = unsafe { _mm512_castsi512_ps(_mm512_set1_epi32(*ab.add(5) as i32)) };
        c50 = unsafe { dpbf16_ps(c50, a5, b0) };
        c51 = unsafe { dpbf16_ps(c51, a5, b1) };

        let a6 = unsafe { _mm512_castsi512_ps(_mm512_set1_epi32(*ab.add(6) as i32)) };
        c60 = unsafe { dpbf16_ps(c60, a6, b0) };
        c61 = unsafe { dpbf16_ps(c61, a6, b1) };

        let a7 = unsafe { _mm512_castsi512_ps(_mm512_set1_epi32(*ab.add(7) as i32)) };
        c70 = unsafe { dpbf16_ps(c70, a7, b0) };
        c71 = unsafe { dpbf16_ps(c71, a7, b1) };
    }

    unsafe {
        _mm512_storeu_ps(cp.add(m_rel * n + n0), c00);
        _mm512_storeu_ps(cp.add(m_rel * n + n0 + 16), c01);
        _mm512_storeu_ps(cp.add((m_rel + 1) * n + n0), c10);
        _mm512_storeu_ps(cp.add((m_rel + 1) * n + n0 + 16), c11);
        _mm512_storeu_ps(cp.add((m_rel + 2) * n + n0), c20);
        _mm512_storeu_ps(cp.add((m_rel + 2) * n + n0 + 16), c21);
        _mm512_storeu_ps(cp.add((m_rel + 3) * n + n0), c30);
        _mm512_storeu_ps(cp.add((m_rel + 3) * n + n0 + 16), c31);
        _mm512_storeu_ps(cp.add((m_rel + 4) * n + n0), c40);
        _mm512_storeu_ps(cp.add((m_rel + 4) * n + n0 + 16), c41);
        _mm512_storeu_ps(cp.add((m_rel + 5) * n + n0), c50);
        _mm512_storeu_ps(cp.add((m_rel + 5) * n + n0 + 16), c51);
        _mm512_storeu_ps(cp.add((m_rel + 6) * n + n0), c60);
        _mm512_storeu_ps(cp.add((m_rel + 6) * n + n0 + 16), c61);
        _mm512_storeu_ps(cp.add((m_rel + 7) * n + n0), c70);
        _mm512_storeu_ps(cp.add((m_rel + 7) * n + n0 + 16), c71);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bf16")]
unsafe fn microkernel_8x32_bf16_avx512(
    a_packed: &[u32],
    b_panel: &[f32],
    kc_pairs: usize,
    tile: &mut [[f32; GEMM_NR_512]; GEMM_MR_512],
) {
    use std::arch::x86_64::*;

    assert!(a_packed.len() >= kc_pairs * GEMM_MR_512);
    assert!(b_panel.len() >= kc_pairs * GEMM_NR_512);

    let (mut c00, mut c01) = (_mm512_setzero_ps(), _mm512_setzero_ps());
    let (mut c10, mut c11) = (_mm512_setzero_ps(), _mm512_setzero_ps());
    let (mut c20, mut c21) = (_mm512_setzero_ps(), _mm512_setzero_ps());
    let (mut c30, mut c31) = (_mm512_setzero_ps(), _mm512_setzero_ps());
    let (mut c40, mut c41) = (_mm512_setzero_ps(), _mm512_setzero_ps());
    let (mut c50, mut c51) = (_mm512_setzero_ps(), _mm512_setzero_ps());
    let (mut c60, mut c61) = (_mm512_setzero_ps(), _mm512_setzero_ps());
    let (mut c70, mut c71) = (_mm512_setzero_ps(), _mm512_setzero_ps());

    let ap = a_packed.as_ptr();
    let bp = b_panel.as_ptr();

    for kp in 0..kc_pairs {
        let ab = unsafe { ap.add(kp * 8) };
        let b0 = unsafe { _mm512_loadu_ps(bp.add(kp * 32)) };
        let b1 = unsafe { _mm512_loadu_ps(bp.add(kp * 32 + 16)) };

        let a0 = unsafe { _mm512_castsi512_ps(_mm512_set1_epi32(*ab as i32)) };
        c00 = unsafe { dpbf16_ps(c00, a0, b0) };
        c01 = unsafe { dpbf16_ps(c01, a0, b1) };
        let a1 = unsafe { _mm512_castsi512_ps(_mm512_set1_epi32(*ab.add(1) as i32)) };
        c10 = unsafe { dpbf16_ps(c10, a1, b0) };
        c11 = unsafe { dpbf16_ps(c11, a1, b1) };
        let a2 = unsafe { _mm512_castsi512_ps(_mm512_set1_epi32(*ab.add(2) as i32)) };
        c20 = unsafe { dpbf16_ps(c20, a2, b0) };
        c21 = unsafe { dpbf16_ps(c21, a2, b1) };
        let a3 = unsafe { _mm512_castsi512_ps(_mm512_set1_epi32(*ab.add(3) as i32)) };
        c30 = unsafe { dpbf16_ps(c30, a3, b0) };
        c31 = unsafe { dpbf16_ps(c31, a3, b1) };
        let a4 = unsafe { _mm512_castsi512_ps(_mm512_set1_epi32(*ab.add(4) as i32)) };
        c40 = unsafe { dpbf16_ps(c40, a4, b0) };
        c41 = unsafe { dpbf16_ps(c41, a4, b1) };
        let a5 = unsafe { _mm512_castsi512_ps(_mm512_set1_epi32(*ab.add(5) as i32)) };
        c50 = unsafe { dpbf16_ps(c50, a5, b0) };
        c51 = unsafe { dpbf16_ps(c51, a5, b1) };
        let a6 = unsafe { _mm512_castsi512_ps(_mm512_set1_epi32(*ab.add(6) as i32)) };
        c60 = unsafe { dpbf16_ps(c60, a6, b0) };
        c61 = unsafe { dpbf16_ps(c61, a6, b1) };
        let a7 = unsafe { _mm512_castsi512_ps(_mm512_set1_epi32(*ab.add(7) as i32)) };
        c70 = unsafe { dpbf16_ps(c70, a7, b0) };
        c71 = unsafe { dpbf16_ps(c71, a7, b1) };
    }

    let pairs = [(c00, c01), (c10, c11), (c20, c21), (c30, c31), (c40, c41), (c50, c51), (c60, c61), (c70, c71)];
    for (r, &(v0, v1)) in pairs.iter().enumerate() {
        unsafe {
            _mm512_storeu_ps(tile[r].as_mut_ptr(), v0);
            _mm512_storeu_ps(tile[r].as_mut_ptr().add(16), v1);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bf16")]
unsafe fn microkernel_1x32_bf16_avx512(
    a_row_pairs: &[u32],
    b_panel: &[f32],
    kc_pairs: usize,
    tile: &mut [f32; GEMM_NR_512],
) {
    use std::arch::x86_64::*;

    assert!(a_row_pairs.len() >= kc_pairs);
    assert!(b_panel.len() >= kc_pairs * GEMM_NR_512);

    let (mut c0, mut c1) = (_mm512_setzero_ps(), _mm512_setzero_ps());
    let ap = a_row_pairs.as_ptr();
    let bp = b_panel.as_ptr();
    for kp in 0..kc_pairs {
        let av = unsafe { _mm512_castsi512_ps(_mm512_set1_epi32(*ap.add(kp) as i32)) };
        let b0 = unsafe { _mm512_loadu_ps(bp.add(kp * 32)) };
        let b1 = unsafe { _mm512_loadu_ps(bp.add(kp * 32 + 16)) };
        c0 = unsafe { dpbf16_ps(c0, av, b0) };
        c1 = unsafe { dpbf16_ps(c1, av, b1) };
    }
    unsafe {
        _mm512_storeu_ps(tile.as_mut_ptr(), c0);
        _mm512_storeu_ps(tile.as_mut_ptr().add(16), c1);
    }
}

#[inline]
fn has_avx2_fma() -> bool {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
    }
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    {
        false
    }
}

fn microkernel_6x16_scalar(
    a_rows: [&[f32]; GEMM_MR],
    b_panel: &[f32],
    kc: usize,
    tile: &mut [[f32; GEMM_NR]; GEMM_MR],
) {
    for kk in 0..kc {
        let b = &b_panel[kk * GEMM_NR..(kk + 1) * GEMM_NR];
        for r in 0..GEMM_MR {
            let av = a_rows[r][kk];
            for j in 0..GEMM_NR {
                tile[r][j] += av * b[j];
            }
        }
    }
}

fn microkernel_1x16_scalar(a_row: &[f32], b_panel: &[f32], kc: usize, tile: &mut [f32; GEMM_NR]) {
    for kk in 0..kc {
        let b = &b_panel[kk * GEMM_NR..(kk + 1) * GEMM_NR];
        let av = a_row[kk];
        for j in 0..GEMM_NR {
            tile[j] += av * b[j];
        }
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn microkernel_6x16_accum_avx2(
    a_rows: [&[f32]; GEMM_MR],
    b_panel: &[f32],
    kc: usize,
    c_chunk: &mut [f32],
    m_rel: usize,
    n: usize,
    n0: usize,
) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    assert!(b_panel.len() >= kc * GEMM_NR);
    assert!((m_rel + GEMM_MR - 1) * n + n0 + 16 <= c_chunk.len());
    for row in &a_rows {
        assert!(row.len() >= kc);
    }

    let cp = c_chunk.as_mut_ptr();
    let c_ptr0 = unsafe { cp.add(m_rel * n + n0) };
    let c_ptr1 = unsafe { cp.add((m_rel + 1) * n + n0) };
    let c_ptr2 = unsafe { cp.add((m_rel + 2) * n + n0) };
    let c_ptr3 = unsafe { cp.add((m_rel + 3) * n + n0) };
    let c_ptr4 = unsafe { cp.add((m_rel + 4) * n + n0) };
    let c_ptr5 = unsafe { cp.add((m_rel + 5) * n + n0) };

    let mut c00 = unsafe { _mm256_loadu_ps(c_ptr0) };
    let mut c01 = unsafe { _mm256_loadu_ps(c_ptr0.add(8)) };
    let mut c10 = unsafe { _mm256_loadu_ps(c_ptr1) };
    let mut c11 = unsafe { _mm256_loadu_ps(c_ptr1.add(8)) };
    let mut c20 = unsafe { _mm256_loadu_ps(c_ptr2) };
    let mut c21 = unsafe { _mm256_loadu_ps(c_ptr2.add(8)) };
    let mut c30 = unsafe { _mm256_loadu_ps(c_ptr3) };
    let mut c31 = unsafe { _mm256_loadu_ps(c_ptr3.add(8)) };
    let mut c40 = unsafe { _mm256_loadu_ps(c_ptr4) };
    let mut c41 = unsafe { _mm256_loadu_ps(c_ptr4.add(8)) };
    let mut c50 = unsafe { _mm256_loadu_ps(c_ptr5) };
    let mut c51 = unsafe { _mm256_loadu_ps(c_ptr5.add(8)) };

    let bp = b_panel.as_ptr();
    let ap0 = a_rows[0].as_ptr();
    let ap1 = a_rows[1].as_ptr();
    let ap2 = a_rows[2].as_ptr();
    let ap3 = a_rows[3].as_ptr();
    let ap4 = a_rows[4].as_ptr();
    let ap5 = a_rows[5].as_ptr();

    for kk in 0..kc {
        let b0 = unsafe { _mm256_loadu_ps(bp.add(kk * 16)) };
        let b1 = unsafe { _mm256_loadu_ps(bp.add(kk * 16 + 8)) };

        let a0 = unsafe { _mm256_broadcast_ss(&*ap0.add(kk)) };
        c00 = _mm256_fmadd_ps(a0, b0, c00);
        c01 = _mm256_fmadd_ps(a0, b1, c01);

        let a1 = unsafe { _mm256_broadcast_ss(&*ap1.add(kk)) };
        c10 = _mm256_fmadd_ps(a1, b0, c10);
        c11 = _mm256_fmadd_ps(a1, b1, c11);

        let a2 = unsafe { _mm256_broadcast_ss(&*ap2.add(kk)) };
        c20 = _mm256_fmadd_ps(a2, b0, c20);
        c21 = _mm256_fmadd_ps(a2, b1, c21);

        let a3 = unsafe { _mm256_broadcast_ss(&*ap3.add(kk)) };
        c30 = _mm256_fmadd_ps(a3, b0, c30);
        c31 = _mm256_fmadd_ps(a3, b1, c31);

        let a4 = unsafe { _mm256_broadcast_ss(&*ap4.add(kk)) };
        c40 = _mm256_fmadd_ps(a4, b0, c40);
        c41 = _mm256_fmadd_ps(a4, b1, c41);

        let a5 = unsafe { _mm256_broadcast_ss(&*ap5.add(kk)) };
        c50 = _mm256_fmadd_ps(a5, b0, c50);
        c51 = _mm256_fmadd_ps(a5, b1, c51);
    }

    unsafe {
        _mm256_storeu_ps(c_ptr0, c00);
        _mm256_storeu_ps(c_ptr0.add(8), c01);
        _mm256_storeu_ps(c_ptr1, c10);
        _mm256_storeu_ps(c_ptr1.add(8), c11);
        _mm256_storeu_ps(c_ptr2, c20);
        _mm256_storeu_ps(c_ptr2.add(8), c21);
        _mm256_storeu_ps(c_ptr3, c30);
        _mm256_storeu_ps(c_ptr3.add(8), c31);
        _mm256_storeu_ps(c_ptr4, c40);
        _mm256_storeu_ps(c_ptr4.add(8), c41);
        _mm256_storeu_ps(c_ptr5, c50);
        _mm256_storeu_ps(c_ptr5.add(8), c51);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn attn_qk4_avx2(
    q0: &[f32],
    q1: &[f32],
    q2: &[f32],
    q3: &[f32],
    k_h: &[f32],
    kv_len: usize,
    head_dim: usize,
    scale: f32,
    scores0: &mut [f32],
    scores1: &mut [f32],
    scores2: &mut [f32],
    scores3: &mut [f32],
    max0: &mut f32,
    max1: &mut f32,
    max2: &mut f32,
    max3: &mut f32,
) {
    use std::arch::x86_64::*;
    assert!(q0.len() >= head_dim && q1.len() >= head_dim && q2.len() >= head_dim && q3.len() >= head_dim);
    assert!(k_h.len() >= kv_len.checked_mul(head_dim).expect("k_h dimensions overflow"));
    assert!(scores0.len() >= kv_len && scores1.len() >= kv_len && scores2.len() >= kv_len && scores3.len() >= kv_len);
    let p0 = q0.as_ptr();
    let p1 = q1.as_ptr();
    let p2 = q2.as_ptr();
    let p3 = q3.as_ptr();
    let kp = k_h.as_ptr();
    for kj in 0..kv_len {
        let kr = unsafe { kp.add(kj * head_dim) };
        let mut a0 = _mm256_setzero_ps();
        let mut a1 = _mm256_setzero_ps();
        let mut a2 = _mm256_setzero_ps();
        let mut a3 = _mm256_setzero_ps();
        let mut c = 0usize;
        while c + 8 <= head_dim {
            let kv = unsafe { _mm256_loadu_ps(kr.add(c)) };
            a0 = _mm256_fmadd_ps(unsafe { _mm256_loadu_ps(p0.add(c)) }, kv, a0);
            a1 = _mm256_fmadd_ps(unsafe { _mm256_loadu_ps(p1.add(c)) }, kv, a1);
            a2 = _mm256_fmadd_ps(unsafe { _mm256_loadu_ps(p2.add(c)) }, kv, a2);
            a3 = _mm256_fmadd_ps(unsafe { _mm256_loadu_ps(p3.add(c)) }, kv, a3);
            c += 8;
        }
        let mut s0 = unsafe { hsum256_ps(a0) };
        let mut s1 = unsafe { hsum256_ps(a1) };
        let mut s2 = unsafe { hsum256_ps(a2) };
        let mut s3 = unsafe { hsum256_ps(a3) };
        while c < head_dim {
            let kv = unsafe { *kr.add(c) };
            s0 += q0[c] * kv;
            s1 += q1[c] * kv;
            s2 += q2[c] * kv;
            s3 += q3[c] * kv;
            c += 1;
        }
        s0 *= scale;
        s1 *= scale;
        s2 *= scale;
        s3 *= scale;
        scores0[kj] = s0;
        scores1[kj] = s1;
        scores2[kj] = s2;
        scores3[kj] = s3;
        if s0 > *max0 {
            *max0 = s0;
        }
        if s1 > *max1 {
            *max1 = s1;
        }
        if s2 > *max2 {
            *max2 = s2;
        }
        if s3 > *max3 {
            *max3 = s3;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn attn_pv4_avx2(
    scores0: &[f32],
    scores1: &[f32],
    scores2: &[f32],
    scores3: &[f32],
    v_h: &[f32],
    kv_len: usize,
    head_dim: usize,
    out_slice: &mut [f32],
) {
    use std::arch::x86_64::*;
    assert!(scores0.len() >= kv_len && scores1.len() >= kv_len && scores2.len() >= kv_len && scores3.len() >= kv_len);
    assert!(v_h.len() >= kv_len.checked_mul(head_dim).expect("v_h dimensions overflow"));
    assert!(out_slice.len() >= 4usize.checked_mul(head_dim).expect("out_slice dimensions overflow"));
    let vp = v_h.as_ptr();
    let op0 = out_slice.as_mut_ptr();
    let op1 = unsafe { op0.add(head_dim) };
    let op2 = unsafe { op0.add(2 * head_dim) };
    let op3 = unsafe { op0.add(3 * head_dim) };
    for kj in 0..kv_len {
        let vr = unsafe { vp.add(kj * head_dim) };
        let w0 = _mm256_set1_ps(scores0[kj]);
        let w1 = _mm256_set1_ps(scores1[kj]);
        let w2 = _mm256_set1_ps(scores2[kj]);
        let w3 = _mm256_set1_ps(scores3[kj]);
        let mut c = 0usize;
        while c + 8 <= head_dim {
            let vv = unsafe { _mm256_loadu_ps(vr.add(c)) };
            unsafe {
                _mm256_storeu_ps(op0.add(c), _mm256_fmadd_ps(w0, vv, _mm256_loadu_ps(op0.add(c))));
                _mm256_storeu_ps(op1.add(c), _mm256_fmadd_ps(w1, vv, _mm256_loadu_ps(op1.add(c))));
                _mm256_storeu_ps(op2.add(c), _mm256_fmadd_ps(w2, vv, _mm256_loadu_ps(op2.add(c))));
                _mm256_storeu_ps(op3.add(c), _mm256_fmadd_ps(w3, vv, _mm256_loadu_ps(op3.add(c))));
            }
            c += 8;
        }
        while c < head_dim {
            let vv = unsafe { *vr.add(c) };
            unsafe {
                *op0.add(c) += scores0[kj] * vv;
                *op1.add(c) += scores1[kj] * vv;
                *op2.add(c) += scores2[kj] * vv;
                *op3.add(c) += scores3[kj] * vv;
            }
            c += 1;
        }
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn microkernel_6x16_avx2(
    a_rows: [&[f32]; GEMM_MR],
    b_panel: &[f32],
    kc: usize,
    tile: &mut [[f32; GEMM_NR]; GEMM_MR],
) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    assert!(b_panel.len() >= kc * GEMM_NR);
    for row in &a_rows {
        assert!(row.len() >= kc);
    }

    let mut c00 = _mm256_setzero_ps();
    let mut c01 = _mm256_setzero_ps();
    let mut c10 = _mm256_setzero_ps();
    let mut c11 = _mm256_setzero_ps();
    let mut c20 = _mm256_setzero_ps();
    let mut c21 = _mm256_setzero_ps();
    let mut c30 = _mm256_setzero_ps();
    let mut c31 = _mm256_setzero_ps();
    let mut c40 = _mm256_setzero_ps();
    let mut c41 = _mm256_setzero_ps();
    let mut c50 = _mm256_setzero_ps();
    let mut c51 = _mm256_setzero_ps();

    let bp = b_panel.as_ptr();
    let ap0 = a_rows[0].as_ptr();
    let ap1 = a_rows[1].as_ptr();
    let ap2 = a_rows[2].as_ptr();
    let ap3 = a_rows[3].as_ptr();
    let ap4 = a_rows[4].as_ptr();
    let ap5 = a_rows[5].as_ptr();

    for kk in 0..kc {
        let b0 = unsafe { _mm256_loadu_ps(bp.add(kk * 16)) };
        let b1 = unsafe { _mm256_loadu_ps(bp.add(kk * 16 + 8)) };

        let a0 = unsafe { _mm256_broadcast_ss(&*ap0.add(kk)) };
        c00 = _mm256_fmadd_ps(a0, b0, c00);
        c01 = _mm256_fmadd_ps(a0, b1, c01);

        let a1 = unsafe { _mm256_broadcast_ss(&*ap1.add(kk)) };
        c10 = _mm256_fmadd_ps(a1, b0, c10);
        c11 = _mm256_fmadd_ps(a1, b1, c11);

        let a2 = unsafe { _mm256_broadcast_ss(&*ap2.add(kk)) };
        c20 = _mm256_fmadd_ps(a2, b0, c20);
        c21 = _mm256_fmadd_ps(a2, b1, c21);

        let a3 = unsafe { _mm256_broadcast_ss(&*ap3.add(kk)) };
        c30 = _mm256_fmadd_ps(a3, b0, c30);
        c31 = _mm256_fmadd_ps(a3, b1, c31);

        let a4 = unsafe { _mm256_broadcast_ss(&*ap4.add(kk)) };
        c40 = _mm256_fmadd_ps(a4, b0, c40);
        c41 = _mm256_fmadd_ps(a4, b1, c41);

        let a5 = unsafe { _mm256_broadcast_ss(&*ap5.add(kk)) };
        c50 = _mm256_fmadd_ps(a5, b0, c50);
        c51 = _mm256_fmadd_ps(a5, b1, c51);
    }

    unsafe {
        _mm256_storeu_ps(tile[0].as_mut_ptr(), c00);
        _mm256_storeu_ps(tile[0].as_mut_ptr().add(8), c01);
        _mm256_storeu_ps(tile[1].as_mut_ptr(), c10);
        _mm256_storeu_ps(tile[1].as_mut_ptr().add(8), c11);
        _mm256_storeu_ps(tile[2].as_mut_ptr(), c20);
        _mm256_storeu_ps(tile[2].as_mut_ptr().add(8), c21);
        _mm256_storeu_ps(tile[3].as_mut_ptr(), c30);
        _mm256_storeu_ps(tile[3].as_mut_ptr().add(8), c31);
        _mm256_storeu_ps(tile[4].as_mut_ptr(), c40);
        _mm256_storeu_ps(tile[4].as_mut_ptr().add(8), c41);
        _mm256_storeu_ps(tile[5].as_mut_ptr(), c50);
        _mm256_storeu_ps(tile[5].as_mut_ptr().add(8), c51);
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn microkernel_1x16_avx2(a_row: &[f32], b_panel: &[f32], kc: usize, tile: &mut [f32; GEMM_NR]) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    assert!(b_panel.len() >= kc * GEMM_NR);
    assert!(a_row.len() >= kc);

    let mut c0 = _mm256_setzero_ps();
    let mut c1 = _mm256_setzero_ps();
    let bp = b_panel.as_ptr();
    let ap = a_row.as_ptr();
    for kk in 0..kc {
        let av = unsafe { _mm256_broadcast_ss(&*ap.add(kk)) };
        let b0 = unsafe { _mm256_loadu_ps(bp.add(kk * 16)) };
        let b1 = unsafe { _mm256_loadu_ps(bp.add(kk * 16 + 8)) };
        c0 = _mm256_fmadd_ps(av, b0, c0);
        c1 = _mm256_fmadd_ps(av, b1, c1);
    }
    unsafe {
        _mm256_storeu_ps(tile.as_mut_ptr(), c0);
        _mm256_storeu_ps(tile.as_mut_ptr().add(8), c1);
    }
}

fn dot1_f32_bf16_scalar(x: &[f32], w: &[u16]) -> f32 {
    let mut acc = 0.0f32;
    for (&xv, &wv) in x.iter().zip(w.iter()) {
        acc += xv * bf16_to_f32(wv);
    }
    acc
}

fn dot4_f32_bf16_scalar(x: &[f32], w0: &[u16], w1: &[u16], w2: &[u16], w3: &[u16]) -> [f32; 4] {
    let mut acc = [0.0f32; 4];
    for i in 0..x.len() {
        let xv = x[i];
        acc[0] += xv * bf16_to_f32(w0[i]);
        acc[1] += xv * bf16_to_f32(w1[i]);
        acc[2] += xv * bf16_to_f32(w2[i]);
        acc[3] += xv * bf16_to_f32(w3[i]);
    }
    acc
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn hsum256_ps(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let hi = _mm256_extractf128_ps(v, 1);
    let lo = _mm256_castps256_ps128(v);
    let sum128 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(sum128);
    let sums = _mm_add_ps(sum128, shuf);
    let shuf2 = _mm_movehl_ps(sums, sums);
    _mm_cvtss_f32(_mm_add_ss(sums, shuf2))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn load_bf16_8_as_f32(ptr: *const u16) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    let raw = unsafe { _mm_loadu_si128(ptr.cast::<__m128i>()) };
    let wide = _mm256_cvtepu16_epi32(raw);
    _mm256_castsi256_ps(_mm256_slli_epi32(wide, 16))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot1_f32_bf16_avx2(x: &[f32], w: &[u16]) -> f32 {
    use std::arch::x86_64::*;
    let len = x.len().min(w.len());
    let mut i = 0usize;
    let mut acc = _mm256_setzero_ps();
    let xp = x.as_ptr();
    let wp = w.as_ptr();
    while i + 8 <= len {
        let xv = unsafe { _mm256_loadu_ps(xp.add(i)) };
        let wv = unsafe { load_bf16_8_as_f32(wp.add(i)) };
        acc = _mm256_fmadd_ps(xv, wv, acc);
        i += 8;
    }
    let mut total = unsafe { hsum256_ps(acc) };
    while i < len {
        total += x[i] * bf16_to_f32(w[i]);
        i += 1;
    }
    total
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot4_f32_bf16_avx2(x: &[f32], w0: &[u16], w1: &[u16], w2: &[u16], w3: &[u16]) -> [f32; 4] {
    use std::arch::x86_64::*;
    let len = x.len().min(w0.len()).min(w1.len()).min(w2.len()).min(w3.len());
    let mut i = 0usize;
    let mut a0 = _mm256_setzero_ps();
    let mut a1 = _mm256_setzero_ps();
    let mut a2 = _mm256_setzero_ps();
    let mut a3 = _mm256_setzero_ps();
    let xp = x.as_ptr();
    let p0 = w0.as_ptr();
    let p1 = w1.as_ptr();
    let p2 = w2.as_ptr();
    let p3 = w3.as_ptr();
    while i + 8 <= len {
        let xv = unsafe { _mm256_loadu_ps(xp.add(i)) };
        a0 = _mm256_fmadd_ps(xv, unsafe { load_bf16_8_as_f32(p0.add(i)) }, a0);
        a1 = _mm256_fmadd_ps(xv, unsafe { load_bf16_8_as_f32(p1.add(i)) }, a1);
        a2 = _mm256_fmadd_ps(xv, unsafe { load_bf16_8_as_f32(p2.add(i)) }, a2);
        a3 = _mm256_fmadd_ps(xv, unsafe { load_bf16_8_as_f32(p3.add(i)) }, a3);
        i += 8;
    }
    let mut out = unsafe { [hsum256_ps(a0), hsum256_ps(a1), hsum256_ps(a2), hsum256_ps(a3)] };
    while i < len {
        let xv = x[i];
        out[0] += xv * bf16_to_f32(w0[i]);
        out[1] += xv * bf16_to_f32(w1[i]);
        out[2] += xv * bf16_to_f32(w2[i]);
        out[3] += xv * bf16_to_f32(w3[i]);
        i += 1;
    }
    out
}

#[cfg(target_arch = "x86")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot1_f32_bf16_avx2(x: &[f32], w: &[u16]) -> f32 {
    dot1_f32_bf16_scalar(x, w)
}

#[cfg(target_arch = "x86")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot4_f32_bf16_avx2(x: &[f32], w0: &[u16], w1: &[u16], w2: &[u16], w3: &[u16]) -> [f32; 4] {
    dot4_f32_bf16_scalar(x, w0, w1, w2, w3)
}

#[inline]
pub(crate) fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        return unsafe { dot_f32_avx2(a, b) };
    }
    let mut sum = 0.0f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        sum += x * y;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_f32_avx2(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let len = a.len().min(b.len());
    let mut i = 0usize;
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let ap = a.as_ptr();
    let bp = b.as_ptr();
    while i + 16 <= len {
        let a0 = unsafe { _mm256_loadu_ps(ap.add(i)) };
        let b0 = unsafe { _mm256_loadu_ps(bp.add(i)) };
        acc0 = _mm256_fmadd_ps(a0, b0, acc0);
        let a1 = unsafe { _mm256_loadu_ps(ap.add(i + 8)) };
        let b1 = unsafe { _mm256_loadu_ps(bp.add(i + 8)) };
        acc1 = _mm256_fmadd_ps(a1, b1, acc1);
        i += 16;
    }
    while i + 8 <= len {
        let a0 = unsafe { _mm256_loadu_ps(ap.add(i)) };
        let b0 = unsafe { _mm256_loadu_ps(bp.add(i)) };
        acc0 = _mm256_fmadd_ps(a0, b0, acc0);
        i += 8;
    }
    let mut total = unsafe { hsum256_ps(_mm256_add_ps(acc0, acc1)) };
    while i < len {
        total += a[i] * b[i];
        i += 1;
    }
    total
}

#[inline]
fn axpy_f32(scale: f32, src: &[f32], dst: &mut [f32]) {
    debug_assert_eq!(src.len(), dst.len());
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        unsafe { axpy_f32_avx2(scale, src, dst) };
        return;
    }
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d += scale * s;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn axpy_f32_avx2(scale: f32, src: &[f32], dst: &mut [f32]) {
    use std::arch::x86_64::*;
    let len = src.len().min(dst.len());
    let sv = _mm256_set1_ps(scale);
    let sp = src.as_ptr();
    let dp = dst.as_mut_ptr();
    let mut i = 0usize;
    while i + 8 <= len {
        let s = unsafe { _mm256_loadu_ps(sp.add(i)) };
        let d = unsafe { _mm256_loadu_ps(dp.add(i)) };
        unsafe { _mm256_storeu_ps(dp.add(i), _mm256_fmadd_ps(sv, s, d)) };
        i += 8;
    }
    while i < len {
        dst[i] += scale * src[i];
        i += 1;
    }
}

fn softmax_in_place(scores: &mut [f32], max_s: f32, use_avx512: bool, use_avx2: bool) {
    #[cfg(target_arch = "x86_64")]
    if use_avx512 {
        // SAFETY: caller verified AVX-512F availability.
        unsafe { softmax_in_place_avx512(scores, max_s) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if use_avx2 {
        // SAFETY: caller verified AVX2 + FMA availability.
        unsafe { softmax_in_place_avx2(scores, max_s) };
        return;
    }
    let _ = (use_avx512, use_avx2);
    let mut sum_exp = 0.0f32;
    for s in scores.iter_mut() {
        let e = (*s - max_s).exp();
        *s = e;
        sum_exp += e;
    }
    let inv = if sum_exp > 0.0 { 1.0 / sum_exp } else { 0.0 };
    for s in scores.iter_mut() {
        *s *= inv;
    }
}

/// Fast vectorized `exp(x)` for `x <= 0` using Cody-Waite range reduction and degree-6 Horner
/// polynomial (max relative error < 2e-7, flushing `x < -87.33654` or `NaN` to `0.0`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn fast_exp_nonpos_avx2(raw_x: std::arch::x86_64::__m256) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    let min_x = _mm256_set1_ps(-87.336_54_f32);
    let zero = _mm256_setzero_ps();
    let valid = _mm256_cmp_ps(raw_x, min_x, _CMP_GE_OQ);
    let x = _mm256_min_ps(_mm256_max_ps(raw_x, min_x), zero);

    let log2e = _mm256_set1_ps(std::f32::consts::LOG2_E);
    let ln2_hi = _mm256_set1_ps(710.0_f32 / 1024.0_f32);
    let ln2_lo = _mm256_set1_ps(-2.121_944_4e-4_f32);

    let fx = _mm256_round_ps(_mm256_mul_ps(x, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    let r = _mm256_fnmadd_ps(fx, ln2_lo, _mm256_fnmadd_ps(fx, ln2_hi, x));

    let mut p = _mm256_fmadd_ps(r, _mm256_set1_ps(1.0_f32 / 720.0), _mm256_set1_ps(1.0_f32 / 120.0));
    p = _mm256_fmadd_ps(r, p, _mm256_set1_ps(1.0_f32 / 24.0));
    p = _mm256_fmadd_ps(r, p, _mm256_set1_ps(1.0_f32 / 6.0));
    p = _mm256_fmadd_ps(r, p, _mm256_set1_ps(0.5_f32));
    p = _mm256_fmadd_ps(r, p, _mm256_set1_ps(1.0_f32));
    p = _mm256_fmadd_ps(r, p, _mm256_set1_ps(1.0_f32));

    let n = _mm256_cvtps_epi32(fx);
    let pow2n = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(n, _mm256_set1_epi32(127)), 23));
    _mm256_and_ps(_mm256_mul_ps(p, pow2n), valid)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn fast_exp_nonpos_avx512(raw_x: std::arch::x86_64::__m512) -> std::arch::x86_64::__m512 {
    use std::arch::x86_64::*;
    let min_x = _mm512_set1_ps(-87.336_54_f32);
    let zero = _mm512_setzero_ps();
    let valid = _mm512_cmp_ps_mask::<_CMP_GE_OQ>(raw_x, min_x);
    let x = _mm512_min_ps(_mm512_max_ps(raw_x, min_x), zero);

    let log2e = _mm512_set1_ps(std::f32::consts::LOG2_E);
    let ln2_hi = _mm512_set1_ps(710.0_f32 / 1024.0_f32);
    let ln2_lo = _mm512_set1_ps(-2.121_944_4e-4_f32);

    let fx = _mm512_roundscale_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(_mm512_mul_ps(x, log2e));
    let r = _mm512_fnmadd_ps(fx, ln2_lo, _mm512_fnmadd_ps(fx, ln2_hi, x));

    let mut p = _mm512_fmadd_ps(r, _mm512_set1_ps(1.0_f32 / 720.0), _mm512_set1_ps(1.0_f32 / 120.0));
    p = _mm512_fmadd_ps(r, p, _mm512_set1_ps(1.0_f32 / 24.0));
    p = _mm512_fmadd_ps(r, p, _mm512_set1_ps(1.0_f32 / 6.0));
    p = _mm512_fmadd_ps(r, p, _mm512_set1_ps(0.5_f32));
    p = _mm512_fmadd_ps(r, p, _mm512_set1_ps(1.0_f32));
    p = _mm512_fmadd_ps(r, p, _mm512_set1_ps(1.0_f32));

    let n = _mm512_cvtps_epi32(fx);
    let pow2n = _mm512_castsi512_ps(_mm512_slli_epi32::<23>(_mm512_add_epi32(n, _mm512_set1_epi32(127))));
    _mm512_maskz_mul_ps(valid, p, pow2n)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn hsum512_ps(v: std::arch::x86_64::__m512) -> f32 {
    use std::arch::x86_64::*;
    let l0 = _mm512_castps512_ps128(v);
    let l1 = _mm512_extractf32x4_ps::<1>(v);
    let l2 = _mm512_extractf32x4_ps::<2>(v);
    let l3 = _mm512_extractf32x4_ps::<3>(v);
    let sum128 = _mm_add_ps(_mm_add_ps(l0, l1), _mm_add_ps(l2, l3));
    let shuf = _mm_movehdup_ps(sum128);
    let sums = _mm_add_ps(sum128, shuf);
    let shuf2 = _mm_movehl_ps(sums, sums);
    _mm_cvtss_f32(_mm_add_ss(sums, shuf2))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn softmax_in_place_avx2(scores: &mut [f32], max_s: f32) {
    use std::arch::x86_64::*;
    let len = scores.len();
    let ptr = scores.as_mut_ptr();
    let max_v = _mm256_set1_ps(max_s);
    let mut acc = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 8 <= len {
        let s = unsafe { _mm256_loadu_ps(ptr.add(i)) };
        let e = unsafe { fast_exp_nonpos_avx2(_mm256_sub_ps(s, max_v)) };
        unsafe { _mm256_storeu_ps(ptr.add(i), e) };
        acc = _mm256_add_ps(acc, e);
        i += 8;
    }
    let mut sum_exp = unsafe { hsum256_ps(acc) };
    while i < len {
        let e = (scores[i] - max_s).exp();
        scores[i] = e;
        sum_exp += e;
        i += 1;
    }
    let inv = if sum_exp > 0.0 { 1.0 / sum_exp } else { 0.0 };
    let inv_v = _mm256_set1_ps(inv);
    let mut j = 0usize;
    while j + 8 <= len {
        let v = unsafe { _mm256_loadu_ps(ptr.add(j)) };
        unsafe { _mm256_storeu_ps(ptr.add(j), _mm256_mul_ps(v, inv_v)) };
        j += 8;
    }
    while j < len {
        scores[j] *= inv;
        j += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn softmax_in_place_avx512(scores: &mut [f32], max_s: f32) {
    use std::arch::x86_64::*;
    let len = scores.len();
    let ptr = scores.as_mut_ptr();
    let max_v = _mm512_set1_ps(max_s);
    let mut acc = _mm512_setzero_ps();
    let mut i = 0usize;
    while i + 16 <= len {
        let s = unsafe { _mm512_loadu_ps(ptr.add(i)) };
        let e = unsafe { fast_exp_nonpos_avx512(_mm512_sub_ps(s, max_v)) };
        unsafe { _mm512_storeu_ps(ptr.add(i), e) };
        acc = _mm512_add_ps(acc, e);
        i += 16;
    }
    let mut sum_exp = unsafe { hsum512_ps(acc) };
    while i < len {
        let e = (scores[i] - max_s).exp();
        scores[i] = e;
        sum_exp += e;
        i += 1;
    }
    let inv = if sum_exp > 0.0 { 1.0 / sum_exp } else { 0.0 };
    let inv_v = _mm512_set1_ps(inv);
    let mut j = 0usize;
    while j + 16 <= len {
        let v = unsafe { _mm512_loadu_ps(ptr.add(j)) };
        unsafe { _mm512_storeu_ps(ptr.add(j), _mm512_mul_ps(v, inv_v)) };
        j += 16;
    }
    while j < len {
        scores[j] *= inv;
        j += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn gelu_erf_chunk_avx2(chunk: &mut [f32]) {
    use std::arch::x86_64::*;
    let len = chunk.len();
    let ptr = chunk.as_mut_ptr();
    let inv_sqrt2 = _mm256_set1_ps(std::f32::consts::FRAC_1_SQRT_2);
    let sign_mask = _mm256_set1_ps(-0.0_f32);
    let zero = _mm256_setzero_ps();
    let half = _mm256_set1_ps(0.5_f32);
    let one = _mm256_set1_ps(1.0_f32);
    let two = _mm256_set1_ps(2.0_f32);
    let p_coef = _mm256_set1_ps(0.327_591_1_f32);
    let a1 = _mm256_set1_ps(0.254_829_6_f32);
    let a2 = _mm256_set1_ps(-0.284_496_74_f32);
    let a3 = _mm256_set1_ps(1.421_413_7_f32);
    let a4 = _mm256_set1_ps(-1.453_152_f32);
    let a5 = _mm256_set1_ps(1.061_405_4_f32);

    let mut i = 0usize;
    while i + 8 <= len {
        let x = unsafe { _mm256_loadu_ps(ptr.add(i)) };
        let ax = _mm256_andnot_ps(sign_mask, _mm256_mul_ps(x, inv_sqrt2));
        let t = _mm256_div_ps(one, _mm256_fmadd_ps(p_coef, ax, one));
        let mut poly = _mm256_fmadd_ps(a5, t, a4);
        poly = _mm256_fmadd_ps(poly, t, a3);
        poly = _mm256_fmadd_ps(poly, t, a2);
        poly = _mm256_fmadd_ps(poly, t, a1);
        poly = _mm256_mul_ps(poly, t);
        let neg_ax2 = _mm256_sub_ps(zero, _mm256_mul_ps(ax, ax));
        let erfc = _mm256_mul_ps(poly, unsafe { fast_exp_nonpos_avx2(neg_ax2) });
        let is_nonneg = _mm256_cmp_ps(x, zero, _CMP_GE_OQ);
        let factor = _mm256_blendv_ps(erfc, _mm256_sub_ps(two, erfc), is_nonneg);
        let y = _mm256_mul_ps(_mm256_mul_ps(half, x), factor);
        unsafe { _mm256_storeu_ps(ptr.add(i), y) };
        i += 8;
    }
    while i < len {
        chunk[i] = gelu_erf(chunk[i]);
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn gelu_erf_chunk_avx512(chunk: &mut [f32]) {
    use std::arch::x86_64::*;
    let len = chunk.len();
    let ptr = chunk.as_mut_ptr();
    let inv_sqrt2 = _mm512_set1_ps(std::f32::consts::FRAC_1_SQRT_2);
    let abs_mask = _mm512_set1_epi32(0x7FFF_FFFF);
    let zero = _mm512_setzero_ps();
    let half = _mm512_set1_ps(0.5_f32);
    let one = _mm512_set1_ps(1.0_f32);
    let two = _mm512_set1_ps(2.0_f32);
    let p_coef = _mm512_set1_ps(0.327_591_1_f32);
    let a1 = _mm512_set1_ps(0.254_829_6_f32);
    let a2 = _mm512_set1_ps(-0.284_496_74_f32);
    let a3 = _mm512_set1_ps(1.421_413_7_f32);
    let a4 = _mm512_set1_ps(-1.453_152_f32);
    let a5 = _mm512_set1_ps(1.061_405_4_f32);

    let mut i = 0usize;
    while i + 16 <= len {
        let x = unsafe { _mm512_loadu_ps(ptr.add(i)) };
        let ax = _mm512_castsi512_ps(_mm512_and_epi32(_mm512_castps_si512(_mm512_mul_ps(x, inv_sqrt2)), abs_mask));
        let t = _mm512_div_ps(one, _mm512_fmadd_ps(p_coef, ax, one));
        let mut poly = _mm512_fmadd_ps(a5, t, a4);
        poly = _mm512_fmadd_ps(poly, t, a3);
        poly = _mm512_fmadd_ps(poly, t, a2);
        poly = _mm512_fmadd_ps(poly, t, a1);
        poly = _mm512_mul_ps(poly, t);
        let neg_ax2 = _mm512_sub_ps(zero, _mm512_mul_ps(ax, ax));
        let erfc = _mm512_mul_ps(poly, unsafe { fast_exp_nonpos_avx512(neg_ax2) });
        let is_nonneg = _mm512_cmp_ps_mask::<_CMP_GE_OQ>(x, zero);
        let factor = _mm512_mask_blend_ps(is_nonneg, erfc, _mm512_sub_ps(two, erfc));
        let y = _mm512_mul_ps(_mm512_mul_ps(half, x), factor);
        unsafe { _mm512_storeu_ps(ptr.add(i), y) };
        i += 16;
    }
    while i < len {
        chunk[i] = gelu_erf(chunk[i]);
        i += 1;
    }
}

/// AVX-512 register-resident QK^T for `head_dim == 64`: keeps all 4 query rows in 16 ZMM registers
/// across the entire `kv_len` sweep (zero Q reloads).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[allow(clippy::too_many_arguments)]
unsafe fn attn_qk4_d64_avx512(
    q0: &[f32],
    q1: &[f32],
    q2: &[f32],
    q3: &[f32],
    k_h: &[f32],
    kv_len: usize,
    scale: f32,
    scores0: &mut [f32],
    scores1: &mut [f32],
    scores2: &mut [f32],
    scores3: &mut [f32],
    max0: &mut f32,
    max1: &mut f32,
    max2: &mut f32,
    max3: &mut f32,
) {
    use std::arch::x86_64::*;
    assert!(q0.len() >= 64 && q1.len() >= 64 && q2.len() >= 64 && q3.len() >= 64);
    assert!(k_h.len() >= kv_len.checked_mul(64).expect("k_h overflow"));
    assert!(scores0.len() >= kv_len && scores1.len() >= kv_len && scores2.len() >= kv_len && scores3.len() >= kv_len);

    let sv = _mm512_set1_ps(scale);
    let (q00, q01, q02, q03) = unsafe {
        let p = q0.as_ptr();
        (
            _mm512_mul_ps(_mm512_loadu_ps(p), sv),
            _mm512_mul_ps(_mm512_loadu_ps(p.add(16)), sv),
            _mm512_mul_ps(_mm512_loadu_ps(p.add(32)), sv),
            _mm512_mul_ps(_mm512_loadu_ps(p.add(48)), sv),
        )
    };
    let (q10, q11, q12, q13) = unsafe {
        let p = q1.as_ptr();
        (
            _mm512_mul_ps(_mm512_loadu_ps(p), sv),
            _mm512_mul_ps(_mm512_loadu_ps(p.add(16)), sv),
            _mm512_mul_ps(_mm512_loadu_ps(p.add(32)), sv),
            _mm512_mul_ps(_mm512_loadu_ps(p.add(48)), sv),
        )
    };
    let (q20, q21, q22, q23) = unsafe {
        let p = q2.as_ptr();
        (
            _mm512_mul_ps(_mm512_loadu_ps(p), sv),
            _mm512_mul_ps(_mm512_loadu_ps(p.add(16)), sv),
            _mm512_mul_ps(_mm512_loadu_ps(p.add(32)), sv),
            _mm512_mul_ps(_mm512_loadu_ps(p.add(48)), sv),
        )
    };
    let (q30, q31, q32, q33) = unsafe {
        let p = q3.as_ptr();
        (
            _mm512_mul_ps(_mm512_loadu_ps(p), sv),
            _mm512_mul_ps(_mm512_loadu_ps(p.add(16)), sv),
            _mm512_mul_ps(_mm512_loadu_ps(p.add(32)), sv),
            _mm512_mul_ps(_mm512_loadu_ps(p.add(48)), sv),
        )
    };

    let kp = k_h.as_ptr();
    let mut m0 = *max0;
    let mut m1 = *max1;
    let mut m2 = *max2;
    let mut m3 = *max3;
    for kj in 0..kv_len {
        let kr = unsafe { kp.add(kj * 64) };
        let k0 = unsafe { _mm512_loadu_ps(kr) };
        let k1 = unsafe { _mm512_loadu_ps(kr.add(16)) };
        let k2 = unsafe { _mm512_loadu_ps(kr.add(32)) };
        let k3 = unsafe { _mm512_loadu_ps(kr.add(48)) };

        let a0 = _mm512_add_ps(
            _mm512_fmadd_ps(q00, k0, _mm512_mul_ps(q01, k1)),
            _mm512_fmadd_ps(q02, k2, _mm512_mul_ps(q03, k3)),
        );
        let a1 = _mm512_add_ps(
            _mm512_fmadd_ps(q10, k0, _mm512_mul_ps(q11, k1)),
            _mm512_fmadd_ps(q12, k2, _mm512_mul_ps(q13, k3)),
        );
        let a2 = _mm512_add_ps(
            _mm512_fmadd_ps(q20, k0, _mm512_mul_ps(q21, k1)),
            _mm512_fmadd_ps(q22, k2, _mm512_mul_ps(q23, k3)),
        );
        let a3 = _mm512_add_ps(
            _mm512_fmadd_ps(q30, k0, _mm512_mul_ps(q31, k1)),
            _mm512_fmadd_ps(q32, k2, _mm512_mul_ps(q33, k3)),
        );

        let s0 = unsafe { hsum512_ps(a0) };
        let s1 = unsafe { hsum512_ps(a1) };
        let s2 = unsafe { hsum512_ps(a2) };
        let s3 = unsafe { hsum512_ps(a3) };
        scores0[kj] = s0;
        scores1[kj] = s1;
        scores2[kj] = s2;
        scores3[kj] = s3;
        if s0 > m0 {
            m0 = s0;
        }
        if s1 > m1 {
            m1 = s1;
        }
        if s2 > m2 {
            m2 = s2;
        }
        if s3 > m3 {
            m3 = s3;
        }
    }
    *max0 = m0;
    *max1 = m1;
    *max2 = m2;
    *max3 = m3;
}

/// AVX-512 register-resident PV for `head_dim == 64`: holds all 4 output rows in 16 ZMM registers
/// across the entire `kv_len` sweep (zero intermediate memory stores).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn attn_pv4_d64_avx512(
    scores0: &[f32],
    scores1: &[f32],
    scores2: &[f32],
    scores3: &[f32],
    v_h: &[f32],
    kv_len: usize,
    out_slice: &mut [f32],
) {
    use std::arch::x86_64::*;
    assert!(scores0.len() >= kv_len && scores1.len() >= kv_len && scores2.len() >= kv_len && scores3.len() >= kv_len);
    assert!(v_h.len() >= kv_len.checked_mul(64).expect("v_h overflow"));
    assert!(out_slice.len() >= 256);

    let (mut o00, mut o01, mut o02, mut o03) =
        (_mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps());
    let (mut o10, mut o11, mut o12, mut o13) =
        (_mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps());
    let (mut o20, mut o21, mut o22, mut o23) =
        (_mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps());
    let (mut o30, mut o31, mut o32, mut o33) =
        (_mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps());

    let vp = v_h.as_ptr();
    for kj in 0..kv_len {
        let vr = unsafe { vp.add(kj * 64) };
        let v0 = unsafe { _mm512_loadu_ps(vr) };
        let v1 = unsafe { _mm512_loadu_ps(vr.add(16)) };
        let v2 = unsafe { _mm512_loadu_ps(vr.add(32)) };
        let v3 = unsafe { _mm512_loadu_ps(vr.add(48)) };

        let w0 = _mm512_set1_ps(scores0[kj]);
        o00 = _mm512_fmadd_ps(w0, v0, o00);
        o01 = _mm512_fmadd_ps(w0, v1, o01);
        o02 = _mm512_fmadd_ps(w0, v2, o02);
        o03 = _mm512_fmadd_ps(w0, v3, o03);

        let w1 = _mm512_set1_ps(scores1[kj]);
        o10 = _mm512_fmadd_ps(w1, v0, o10);
        o11 = _mm512_fmadd_ps(w1, v1, o11);
        o12 = _mm512_fmadd_ps(w1, v2, o12);
        o13 = _mm512_fmadd_ps(w1, v3, o13);

        let w2 = _mm512_set1_ps(scores2[kj]);
        o20 = _mm512_fmadd_ps(w2, v0, o20);
        o21 = _mm512_fmadd_ps(w2, v1, o21);
        o22 = _mm512_fmadd_ps(w2, v2, o22);
        o23 = _mm512_fmadd_ps(w2, v3, o23);

        let w3 = _mm512_set1_ps(scores3[kj]);
        o30 = _mm512_fmadd_ps(w3, v0, o30);
        o31 = _mm512_fmadd_ps(w3, v1, o31);
        o32 = _mm512_fmadd_ps(w3, v2, o32);
        o33 = _mm512_fmadd_ps(w3, v3, o33);
    }

    let op = out_slice.as_mut_ptr();
    unsafe {
        _mm512_storeu_ps(op, o00);
        _mm512_storeu_ps(op.add(16), o01);
        _mm512_storeu_ps(op.add(32), o02);
        _mm512_storeu_ps(op.add(48), o03);
        _mm512_storeu_ps(op.add(64), o10);
        _mm512_storeu_ps(op.add(80), o11);
        _mm512_storeu_ps(op.add(96), o12);
        _mm512_storeu_ps(op.add(112), o13);
        _mm512_storeu_ps(op.add(128), o20);
        _mm512_storeu_ps(op.add(144), o21);
        _mm512_storeu_ps(op.add(160), o22);
        _mm512_storeu_ps(op.add(176), o23);
        _mm512_storeu_ps(op.add(192), o30);
        _mm512_storeu_ps(op.add(208), o31);
        _mm512_storeu_ps(op.add(224), o32);
        _mm512_storeu_ps(op.add(240), o33);
    }
}

/// AVX2 register-resident PV for `head_dim == 64` in 4 passes of 16 columns (4 rows x 2 YMMs = 8 accumulators).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn attn_pv4_d64_avx2(
    scores0: &[f32],
    scores1: &[f32],
    scores2: &[f32],
    scores3: &[f32],
    v_h: &[f32],
    kv_len: usize,
    out_slice: &mut [f32],
) {
    use std::arch::x86_64::*;
    assert!(scores0.len() >= kv_len && scores1.len() >= kv_len && scores2.len() >= kv_len && scores3.len() >= kv_len);
    assert!(v_h.len() >= kv_len.checked_mul(64).expect("v_h overflow"));
    assert!(out_slice.len() >= 256);

    let vp = v_h.as_ptr();
    let op = out_slice.as_mut_ptr();
    for col in [0usize, 16, 32, 48] {
        let (mut o00, mut o01) = (_mm256_setzero_ps(), _mm256_setzero_ps());
        let (mut o10, mut o11) = (_mm256_setzero_ps(), _mm256_setzero_ps());
        let (mut o20, mut o21) = (_mm256_setzero_ps(), _mm256_setzero_ps());
        let (mut o30, mut o31) = (_mm256_setzero_ps(), _mm256_setzero_ps());
        for kj in 0..kv_len {
            let vr = unsafe { vp.add(kj * 64 + col) };
            let v0 = unsafe { _mm256_loadu_ps(vr) };
            let v1 = unsafe { _mm256_loadu_ps(vr.add(8)) };
            let w0 = _mm256_set1_ps(scores0[kj]);
            o00 = _mm256_fmadd_ps(w0, v0, o00);
            o01 = _mm256_fmadd_ps(w0, v1, o01);
            let w1 = _mm256_set1_ps(scores1[kj]);
            o10 = _mm256_fmadd_ps(w1, v0, o10);
            o11 = _mm256_fmadd_ps(w1, v1, o11);
            let w2 = _mm256_set1_ps(scores2[kj]);
            o20 = _mm256_fmadd_ps(w2, v0, o20);
            o21 = _mm256_fmadd_ps(w2, v1, o21);
            let w3 = _mm256_set1_ps(scores3[kj]);
            o30 = _mm256_fmadd_ps(w3, v0, o30);
            o31 = _mm256_fmadd_ps(w3, v1, o31);
        }
        unsafe {
            _mm256_storeu_ps(op.add(col), o00);
            _mm256_storeu_ps(op.add(col + 8), o01);
            _mm256_storeu_ps(op.add(64 + col), o10);
            _mm256_storeu_ps(op.add(64 + col + 8), o11);
            _mm256_storeu_ps(op.add(128 + col), o20);
            _mm256_storeu_ps(op.add(128 + col + 8), o21);
            _mm256_storeu_ps(op.add(192 + col), o30);
            _mm256_storeu_ps(op.add(192 + col + 8), o31);
        }
    }
}

/// AVX-512 8x32 packed-K QK^T microkernel for `head_dim == 64`: computes 8x32 scores per panel
/// using 16 explicit ZMM accumulators with zero horizontal sums.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn attn_qk8_d64_packed_avx512(
    q8: &[f32],
    k_packed: &[f32],
    kv_len: usize,
    kv_panels: usize,
    scores_out: &mut [f32],
    maxes: &mut [f32; 8],
) {
    use std::arch::x86_64::*;

    assert!(q8.len() >= 8 * 64);
    assert!(k_packed.len() >= kv_panels * 64 * 32);
    assert!(scores_out.len() >= 8 * kv_len);

    let qp = q8.as_ptr();
    let kp = k_packed.as_ptr();
    let sp = scores_out.as_mut_ptr();

    for p in 0..kv_panels {
        let k0 = p * 32;
        let k_rem = (kv_len - k0).min(32);
        let bp = unsafe { kp.add(p * 64 * 32) };

        let (mut c00, mut c01) = (_mm512_setzero_ps(), _mm512_setzero_ps());
        let (mut c10, mut c11) = (_mm512_setzero_ps(), _mm512_setzero_ps());
        let (mut c20, mut c21) = (_mm512_setzero_ps(), _mm512_setzero_ps());
        let (mut c30, mut c31) = (_mm512_setzero_ps(), _mm512_setzero_ps());
        let (mut c40, mut c41) = (_mm512_setzero_ps(), _mm512_setzero_ps());
        let (mut c50, mut c51) = (_mm512_setzero_ps(), _mm512_setzero_ps());
        let (mut c60, mut c61) = (_mm512_setzero_ps(), _mm512_setzero_ps());
        let (mut c70, mut c71) = (_mm512_setzero_ps(), _mm512_setzero_ps());

        for dd in 0..64usize {
            let b0 = unsafe { _mm512_loadu_ps(bp.add(dd * 32)) };
            let b1 = unsafe { _mm512_loadu_ps(bp.add(dd * 32 + 16)) };

            let a0 = unsafe { _mm512_set1_ps(*qp.add(dd)) };
            c00 = _mm512_fmadd_ps(a0, b0, c00);
            c01 = _mm512_fmadd_ps(a0, b1, c01);

            let a1 = unsafe { _mm512_set1_ps(*qp.add(64 + dd)) };
            c10 = _mm512_fmadd_ps(a1, b0, c10);
            c11 = _mm512_fmadd_ps(a1, b1, c11);

            let a2 = unsafe { _mm512_set1_ps(*qp.add(128 + dd)) };
            c20 = _mm512_fmadd_ps(a2, b0, c20);
            c21 = _mm512_fmadd_ps(a2, b1, c21);

            let a3 = unsafe { _mm512_set1_ps(*qp.add(192 + dd)) };
            c30 = _mm512_fmadd_ps(a3, b0, c30);
            c31 = _mm512_fmadd_ps(a3, b1, c31);

            let a4 = unsafe { _mm512_set1_ps(*qp.add(256 + dd)) };
            c40 = _mm512_fmadd_ps(a4, b0, c40);
            c41 = _mm512_fmadd_ps(a4, b1, c41);

            let a5 = unsafe { _mm512_set1_ps(*qp.add(320 + dd)) };
            c50 = _mm512_fmadd_ps(a5, b0, c50);
            c51 = _mm512_fmadd_ps(a5, b1, c51);

            let a6 = unsafe { _mm512_set1_ps(*qp.add(384 + dd)) };
            c60 = _mm512_fmadd_ps(a6, b0, c60);
            c61 = _mm512_fmadd_ps(a6, b1, c61);

            let a7 = unsafe { _mm512_set1_ps(*qp.add(448 + dd)) };
            c70 = _mm512_fmadd_ps(a7, b0, c70);
            c71 = _mm512_fmadd_ps(a7, b1, c71);
        }

        let pairs = [(c00, c01), (c10, c11), (c20, c21), (c30, c31), (c40, c41), (c50, c51), (c60, c61), (c70, c71)];
        if k_rem == 32 {
            for (r, &(v0, v1)) in pairs.iter().enumerate() {
                unsafe {
                    let row_p = sp.add(r * kv_len + k0);
                    _mm512_storeu_ps(row_p, v0);
                    _mm512_storeu_ps(row_p.add(16), v1);
                }
                let mx = unsafe { hmax512_ps(_mm512_max_ps(v0, v1)) };
                if mx > maxes[r] {
                    maxes[r] = mx;
                }
            }
        } else {
            let mut tmp = [0.0f32; 32];
            for (r, &(v0, v1)) in pairs.iter().enumerate() {
                unsafe {
                    _mm512_storeu_ps(tmp.as_mut_ptr(), v0);
                    _mm512_storeu_ps(tmp.as_mut_ptr().add(16), v1);
                }
                let dst = &mut scores_out[r * kv_len + k0..r * kv_len + k0 + k_rem];
                for (d, &v) in dst.iter_mut().zip(&tmp[..k_rem]) {
                    *d = v;
                    if v > maxes[r] {
                        maxes[r] = v;
                    }
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn hmax512_ps(v: std::arch::x86_64::__m512) -> f32 {
    use std::arch::x86_64::*;
    let l0 = _mm512_castps512_ps128(v);
    let l1 = _mm512_extractf32x4_ps::<1>(v);
    let l2 = _mm512_extractf32x4_ps::<2>(v);
    let l3 = _mm512_extractf32x4_ps::<3>(v);
    let m128 = _mm_max_ps(_mm_max_ps(l0, l1), _mm_max_ps(l2, l3));
    let shuf1 = _mm_movehl_ps(m128, m128);
    let m64 = _mm_max_ps(m128, shuf1);
    let shuf2 = _mm_shuffle_ps(m64, m64, 1);
    _mm_cvtss_f32(_mm_max_ss(m64, shuf2))
}

/// AVX-512 8x32 accumulating GEMM microkernel over contiguous packed `A[kc, 8]` and `B[kc, 32]`
/// (16 explicit ZMM accumulators, zero 4 KiB L1D conflict misses, zero register spills).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn microkernel_8x32_packed_accum_avx512(
    a_packed: &[f32],
    b_panel: &[f32],
    kc: usize,
    c_chunk: &mut [f32],
    m_rel: usize,
    n: usize,
    n0: usize,
) {
    use std::arch::x86_64::*;

    assert!(a_packed.len() >= kc * GEMM_MR_512);
    assert!(b_panel.len() >= kc * GEMM_NR_512);
    assert!((m_rel + GEMM_MR_512 - 1) * n + n0 + GEMM_NR_512 <= c_chunk.len());

    let cp = c_chunk.as_mut_ptr();
    let (mut c00, mut c01) =
        unsafe { (_mm512_loadu_ps(cp.add(m_rel * n + n0)), _mm512_loadu_ps(cp.add(m_rel * n + n0 + 16))) };
    let (mut c10, mut c11) =
        unsafe { (_mm512_loadu_ps(cp.add((m_rel + 1) * n + n0)), _mm512_loadu_ps(cp.add((m_rel + 1) * n + n0 + 16))) };
    let (mut c20, mut c21) =
        unsafe { (_mm512_loadu_ps(cp.add((m_rel + 2) * n + n0)), _mm512_loadu_ps(cp.add((m_rel + 2) * n + n0 + 16))) };
    let (mut c30, mut c31) =
        unsafe { (_mm512_loadu_ps(cp.add((m_rel + 3) * n + n0)), _mm512_loadu_ps(cp.add((m_rel + 3) * n + n0 + 16))) };
    let (mut c40, mut c41) =
        unsafe { (_mm512_loadu_ps(cp.add((m_rel + 4) * n + n0)), _mm512_loadu_ps(cp.add((m_rel + 4) * n + n0 + 16))) };
    let (mut c50, mut c51) =
        unsafe { (_mm512_loadu_ps(cp.add((m_rel + 5) * n + n0)), _mm512_loadu_ps(cp.add((m_rel + 5) * n + n0 + 16))) };
    let (mut c60, mut c61) =
        unsafe { (_mm512_loadu_ps(cp.add((m_rel + 6) * n + n0)), _mm512_loadu_ps(cp.add((m_rel + 6) * n + n0 + 16))) };
    let (mut c70, mut c71) =
        unsafe { (_mm512_loadu_ps(cp.add((m_rel + 7) * n + n0)), _mm512_loadu_ps(cp.add((m_rel + 7) * n + n0 + 16))) };

    let ap = a_packed.as_ptr();
    let bp = b_panel.as_ptr();

    for kk in 0..kc {
        let a_base = unsafe { ap.add(kk * 8) };
        let b0 = unsafe { _mm512_loadu_ps(bp.add(kk * 32)) };
        let b1 = unsafe { _mm512_loadu_ps(bp.add(kk * 32 + 16)) };

        let a0 = unsafe { _mm512_set1_ps(*a_base) };
        c00 = _mm512_fmadd_ps(a0, b0, c00);
        c01 = _mm512_fmadd_ps(a0, b1, c01);

        let a1 = unsafe { _mm512_set1_ps(*a_base.add(1)) };
        c10 = _mm512_fmadd_ps(a1, b0, c10);
        c11 = _mm512_fmadd_ps(a1, b1, c11);

        let a2 = unsafe { _mm512_set1_ps(*a_base.add(2)) };
        c20 = _mm512_fmadd_ps(a2, b0, c20);
        c21 = _mm512_fmadd_ps(a2, b1, c21);

        let a3 = unsafe { _mm512_set1_ps(*a_base.add(3)) };
        c30 = _mm512_fmadd_ps(a3, b0, c30);
        c31 = _mm512_fmadd_ps(a3, b1, c31);

        let a4 = unsafe { _mm512_set1_ps(*a_base.add(4)) };
        c40 = _mm512_fmadd_ps(a4, b0, c40);
        c41 = _mm512_fmadd_ps(a4, b1, c41);

        let a5 = unsafe { _mm512_set1_ps(*a_base.add(5)) };
        c50 = _mm512_fmadd_ps(a5, b0, c50);
        c51 = _mm512_fmadd_ps(a5, b1, c51);

        let a6 = unsafe { _mm512_set1_ps(*a_base.add(6)) };
        c60 = _mm512_fmadd_ps(a6, b0, c60);
        c61 = _mm512_fmadd_ps(a6, b1, c61);

        let a7 = unsafe { _mm512_set1_ps(*a_base.add(7)) };
        c70 = _mm512_fmadd_ps(a7, b0, c70);
        c71 = _mm512_fmadd_ps(a7, b1, c71);
    }

    unsafe {
        _mm512_storeu_ps(cp.add(m_rel * n + n0), c00);
        _mm512_storeu_ps(cp.add(m_rel * n + n0 + 16), c01);
        _mm512_storeu_ps(cp.add((m_rel + 1) * n + n0), c10);
        _mm512_storeu_ps(cp.add((m_rel + 1) * n + n0 + 16), c11);
        _mm512_storeu_ps(cp.add((m_rel + 2) * n + n0), c20);
        _mm512_storeu_ps(cp.add((m_rel + 2) * n + n0 + 16), c21);
        _mm512_storeu_ps(cp.add((m_rel + 3) * n + n0), c30);
        _mm512_storeu_ps(cp.add((m_rel + 3) * n + n0 + 16), c31);
        _mm512_storeu_ps(cp.add((m_rel + 4) * n + n0), c40);
        _mm512_storeu_ps(cp.add((m_rel + 4) * n + n0 + 16), c41);
        _mm512_storeu_ps(cp.add((m_rel + 5) * n + n0), c50);
        _mm512_storeu_ps(cp.add((m_rel + 5) * n + n0 + 16), c51);
        _mm512_storeu_ps(cp.add((m_rel + 6) * n + n0), c60);
        _mm512_storeu_ps(cp.add((m_rel + 6) * n + n0 + 16), c61);
        _mm512_storeu_ps(cp.add((m_rel + 7) * n + n0), c70);
        _mm512_storeu_ps(cp.add((m_rel + 7) * n + n0 + 16), c71);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn microkernel_8x32_packed_avx512(
    a_packed: &[f32],
    b_panel: &[f32],
    kc: usize,
    tile: &mut [[f32; GEMM_NR_512]; GEMM_MR_512],
) {
    use std::arch::x86_64::*;

    assert!(a_packed.len() >= kc * GEMM_MR_512);
    assert!(b_panel.len() >= kc * GEMM_NR_512);

    let (mut c00, mut c01) = (_mm512_setzero_ps(), _mm512_setzero_ps());
    let (mut c10, mut c11) = (_mm512_setzero_ps(), _mm512_setzero_ps());
    let (mut c20, mut c21) = (_mm512_setzero_ps(), _mm512_setzero_ps());
    let (mut c30, mut c31) = (_mm512_setzero_ps(), _mm512_setzero_ps());
    let (mut c40, mut c41) = (_mm512_setzero_ps(), _mm512_setzero_ps());
    let (mut c50, mut c51) = (_mm512_setzero_ps(), _mm512_setzero_ps());
    let (mut c60, mut c61) = (_mm512_setzero_ps(), _mm512_setzero_ps());
    let (mut c70, mut c71) = (_mm512_setzero_ps(), _mm512_setzero_ps());

    let ap = a_packed.as_ptr();
    let bp = b_panel.as_ptr();

    for kk in 0..kc {
        let a_base = unsafe { ap.add(kk * 8) };
        let b0 = unsafe { _mm512_loadu_ps(bp.add(kk * 32)) };
        let b1 = unsafe { _mm512_loadu_ps(bp.add(kk * 32 + 16)) };

        let a0 = unsafe { _mm512_set1_ps(*a_base) };
        c00 = _mm512_fmadd_ps(a0, b0, c00);
        c01 = _mm512_fmadd_ps(a0, b1, c01);
        let a1 = unsafe { _mm512_set1_ps(*a_base.add(1)) };
        c10 = _mm512_fmadd_ps(a1, b0, c10);
        c11 = _mm512_fmadd_ps(a1, b1, c11);
        let a2 = unsafe { _mm512_set1_ps(*a_base.add(2)) };
        c20 = _mm512_fmadd_ps(a2, b0, c20);
        c21 = _mm512_fmadd_ps(a2, b1, c21);
        let a3 = unsafe { _mm512_set1_ps(*a_base.add(3)) };
        c30 = _mm512_fmadd_ps(a3, b0, c30);
        c31 = _mm512_fmadd_ps(a3, b1, c31);
        let a4 = unsafe { _mm512_set1_ps(*a_base.add(4)) };
        c40 = _mm512_fmadd_ps(a4, b0, c40);
        c41 = _mm512_fmadd_ps(a4, b1, c41);
        let a5 = unsafe { _mm512_set1_ps(*a_base.add(5)) };
        c50 = _mm512_fmadd_ps(a5, b0, c50);
        c51 = _mm512_fmadd_ps(a5, b1, c51);
        let a6 = unsafe { _mm512_set1_ps(*a_base.add(6)) };
        c60 = _mm512_fmadd_ps(a6, b0, c60);
        c61 = _mm512_fmadd_ps(a6, b1, c61);
        let a7 = unsafe { _mm512_set1_ps(*a_base.add(7)) };
        c70 = _mm512_fmadd_ps(a7, b0, c70);
        c71 = _mm512_fmadd_ps(a7, b1, c71);
    }

    let pairs = [(c00, c01), (c10, c11), (c20, c21), (c30, c31), (c40, c41), (c50, c51), (c60, c61), (c70, c71)];
    for (r, &(v0, v1)) in pairs.iter().enumerate() {
        unsafe {
            _mm512_storeu_ps(tile[r].as_mut_ptr(), v0);
            _mm512_storeu_ps(tile[r].as_mut_ptr().add(16), v1);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn microkernel_1x32_avx512(a_row: &[f32], b_panel: &[f32], kc: usize, tile: &mut [f32; GEMM_NR_512]) {
    use std::arch::x86_64::*;

    assert!(b_panel.len() >= kc * GEMM_NR_512);
    assert!(a_row.len() >= kc);

    let mut c0 = _mm512_setzero_ps();
    let mut c1 = _mm512_setzero_ps();
    let bp = b_panel.as_ptr();
    let ap = a_row.as_ptr();
    for kk in 0..kc {
        let av = unsafe { _mm512_set1_ps(*ap.add(kk)) };
        let b0 = unsafe { _mm512_loadu_ps(bp.add(kk * 32)) };
        let b1 = unsafe { _mm512_loadu_ps(bp.add(kk * 32 + 16)) };
        c0 = _mm512_fmadd_ps(av, b0, c0);
        c1 = _mm512_fmadd_ps(av, b1, c1);
    }
    unsafe {
        _mm512_storeu_ps(tile.as_mut_ptr(), c0);
        _mm512_storeu_ps(tile.as_mut_ptr().add(16), c1);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn load_bf16_16_as_f32(ptr: *const u16) -> std::arch::x86_64::__m512 {
    use std::arch::x86_64::*;
    let raw = unsafe { _mm256_loadu_si256(ptr.cast::<__m256i>()) };
    let wide = _mm512_cvtepu16_epi32(raw);
    _mm512_castsi512_ps(_mm512_slli_epi32::<16>(wide))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn dot1_f32_bf16_avx512(x: &[f32], w: &[u16]) -> f32 {
    use std::arch::x86_64::*;
    let len = x.len().min(w.len());
    let mut i = 0usize;
    let mut acc = _mm512_setzero_ps();
    let xp = x.as_ptr();
    let wp = w.as_ptr();
    while i + 16 <= len {
        let xv = unsafe { _mm512_loadu_ps(xp.add(i)) };
        let wv = unsafe { load_bf16_16_as_f32(wp.add(i)) };
        acc = _mm512_fmadd_ps(xv, wv, acc);
        i += 16;
    }
    let mut total = unsafe { hsum512_ps(acc) };
    while i < len {
        total += x[i] * bf16_to_f32(w[i]);
        i += 1;
    }
    total
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn dot4_f32_bf16_avx512(x: &[f32], w0: &[u16], w1: &[u16], w2: &[u16], w3: &[u16]) -> [f32; 4] {
    use std::arch::x86_64::*;
    let len = x.len().min(w0.len()).min(w1.len()).min(w2.len()).min(w3.len());
    let mut i = 0usize;
    let mut a0 = _mm512_setzero_ps();
    let mut a1 = _mm512_setzero_ps();
    let mut a2 = _mm512_setzero_ps();
    let mut a3 = _mm512_setzero_ps();
    let xp = x.as_ptr();
    let p0 = w0.as_ptr();
    let p1 = w1.as_ptr();
    let p2 = w2.as_ptr();
    let p3 = w3.as_ptr();
    while i + 16 <= len {
        let xv = unsafe { _mm512_loadu_ps(xp.add(i)) };
        a0 = _mm512_fmadd_ps(xv, unsafe { load_bf16_16_as_f32(p0.add(i)) }, a0);
        a1 = _mm512_fmadd_ps(xv, unsafe { load_bf16_16_as_f32(p1.add(i)) }, a1);
        a2 = _mm512_fmadd_ps(xv, unsafe { load_bf16_16_as_f32(p2.add(i)) }, a2);
        a3 = _mm512_fmadd_ps(xv, unsafe { load_bf16_16_as_f32(p3.add(i)) }, a3);
        i += 16;
    }
    let mut out = unsafe { [hsum512_ps(a0), hsum512_ps(a1), hsum512_ps(a2), hsum512_ps(a3)] };
    while i < len {
        let xv = x[i];
        out[0] += xv * bf16_to_f32(w0[i]);
        out[1] += xv * bf16_to_f32(w1[i]);
        out[2] += xv * bf16_to_f32(w2[i]);
        out[3] += xv * bf16_to_f32(w3[i]);
        i += 1;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::safetensors::{encode_safetensors, f32_to_bf16};

    fn det_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
        let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(1);
        (0..len)
            .map(|_| {
                state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                let signed = ((state >> 33) as i32) as f32 / (i32::MAX as f32);
                signed * scale
            })
            .collect()
    }

    fn make_tiny_whisper(cfg: WhisperConfig, seed: u64) -> WhisperModel {
        let d = cfg.d_model;
        let enc_ff = cfg.encoder_ffn_dim;
        let dec_ff = cfg.decoder_ffn_dim;
        let ones = vec![1.0f32; d];
        let zeros = vec![0.0f32; d];

        let conv1_w: Vec<u16> = det_vec(d * cfg.num_mel_bins * 3, seed + 1, 0.1).into_iter().map(f32_to_bf16).collect();
        let conv2_w: Vec<u16> = det_vec(d * d * 3, seed + 2, 0.1).into_iter().map(f32_to_bf16).collect();
        let conv1 = Conv1dK3::from_oik_bf16(cfg.num_mel_bins, d, 1, &conv1_w, det_vec(d, seed + 3, 0.05));
        let conv2 = Conv1dK3::from_oik_bf16(d, d, 2, &conv2_w, det_vec(d, seed + 4, 0.05));

        let mut encoder_layers = Vec::new();
        for i in 0..cfg.encoder_layers {
            let s = seed + 100 + i as u64 * 23;
            encoder_layers.push(WhisperEncoderLayer {
                self_attn_layer_norm: LayerNorm { weight: ones.clone(), bias: zeros.clone() },
                q_proj: Bf16Linear::from_f32(d, d, &det_vec(d * d, s + 1, 0.1), Some(det_vec(d, s + 2, 0.02))),
                k_proj: Bf16Linear::from_f32(d, d, &det_vec(d * d, s + 3, 0.1), None),
                v_proj: Bf16Linear::from_f32(d, d, &det_vec(d * d, s + 4, 0.1), Some(det_vec(d, s + 5, 0.02))),
                out_proj: Bf16Linear::from_f32(d, d, &det_vec(d * d, s + 6, 0.1), Some(det_vec(d, s + 7, 0.02))),
                final_layer_norm: LayerNorm { weight: ones.clone(), bias: zeros.clone() },
                fc1: Bf16Linear::from_f32(
                    d,
                    enc_ff,
                    &det_vec(enc_ff * d, s + 8, 0.1),
                    Some(det_vec(enc_ff, s + 9, 0.02)),
                ),
                fc2: Bf16Linear::from_f32(enc_ff, d, &det_vec(d * enc_ff, s + 10, 0.1), Some(det_vec(d, s + 11, 0.02))),
            });
        }

        let mut decoder_layers = Vec::new();
        for i in 0..cfg.decoder_layers {
            let s = seed + 500 + i as u64 * 31;
            decoder_layers.push(WhisperDecoderLayer {
                self_attn_layer_norm: LayerNorm { weight: ones.clone(), bias: zeros.clone() },
                self_q_proj: Bf16Linear::from_f32(d, d, &det_vec(d * d, s + 1, 0.1), Some(det_vec(d, s + 2, 0.02))),
                self_k_proj: Bf16Linear::from_f32(d, d, &det_vec(d * d, s + 3, 0.1), None),
                self_v_proj: Bf16Linear::from_f32(d, d, &det_vec(d * d, s + 4, 0.1), Some(det_vec(d, s + 5, 0.02))),
                self_out_proj: Bf16Linear::from_f32(d, d, &det_vec(d * d, s + 6, 0.1), Some(det_vec(d, s + 7, 0.02))),
                encoder_attn_layer_norm: LayerNorm { weight: ones.clone(), bias: zeros.clone() },
                cross_q_proj: Bf16Linear::from_f32(d, d, &det_vec(d * d, s + 8, 0.1), Some(det_vec(d, s + 9, 0.02))),
                cross_k_proj: Bf16Linear::from_f32(d, d, &det_vec(d * d, s + 10, 0.1), None),
                cross_v_proj: Bf16Linear::from_f32(d, d, &det_vec(d * d, s + 11, 0.1), Some(det_vec(d, s + 12, 0.02))),
                cross_out_proj: Bf16Linear::from_f32(
                    d,
                    d,
                    &det_vec(d * d, s + 13, 0.1),
                    Some(det_vec(d, s + 14, 0.02)),
                ),
                final_layer_norm: LayerNorm { weight: ones.clone(), bias: zeros.clone() },
                fc1: Bf16Linear::from_f32(
                    d,
                    dec_ff,
                    &det_vec(dec_ff * d, s + 15, 0.1),
                    Some(det_vec(dec_ff, s + 16, 0.02)),
                ),
                fc2: Bf16Linear::from_f32(dec_ff, d, &det_vec(d * dec_ff, s + 17, 0.1), Some(det_vec(d, s + 18, 0.02))),
            });
        }

        let embed_tokens =
            Bf16Buf::Owned(det_vec(cfg.vocab_size * d, seed + 20, 0.25).into_iter().map(f32_to_bf16).collect());
        let encoder_embed_positions = det_vec(cfg.max_source_positions * d, seed + 21, 0.05);
        let decoder_embed_positions = det_vec(cfg.max_target_positions * d, seed + 22, 0.05);

        WhisperModel {
            config: cfg,
            conv1,
            conv2,
            encoder_embed_positions,
            encoder_layers,
            encoder_layer_norm: LayerNorm { weight: ones.clone(), bias: zeros.clone() },
            embed_tokens,
            decoder_embed_positions,
            decoder_layers,
            decoder_layer_norm: LayerNorm { weight: ones, bias: zeros },
        }
    }

    #[test]
    fn tiled_gemm_and_matvec_match_scalar_reference() {
        for &(m, k, n) in &[(1, 1, 1), (1, 19, 35), (4, 135, 33), (13, 140, 49), (97, 600, 130)] {
            let a = det_vec(m * k, (m * 31 + k * 7 + n) as u64, 0.5);
            let w_f32 = det_vec(n * k, (n * 19 + k) as u64, 0.5);
            let w_bf16: Vec<u16> = w_f32.iter().map(|&v| f32_to_bf16(v)).collect();
            let bias = det_vec(n, (n + 5) as u64, 0.2);

            let mut expected = vec![0.0f32; m * n];
            for r in 0..m {
                for c in 0..n {
                    let mut sum = bias[c];
                    for kk in 0..k {
                        sum += a[r * k + kk] * bf16_to_f32(w_bf16[c * k + kk]);
                    }
                    expected[r * n + c] = sum;
                }
            }

            let mut actual = vec![0.0f32; m * n];
            let mut scratch = Vec::new();
            gemm_f32_bf16(&a, m, k, &w_bf16, n, Some(&bias), &mut actual, &mut scratch);

            let max_diff = expected.iter().zip(actual.iter()).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
            assert!(max_diff < 1e-3, "gemm mismatch for ({m},{k},{n}): {max_diff}");
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn attention_qk4_and_pv4_avx2_match_scalar_on_even_and_odd_head_dims() {
        if !has_avx2_fma() {
            return;
        }
        for &head_dim in &[64usize, 67usize] {
            let kv_len = 13usize;
            let q0 = det_vec(head_dim, 101 + head_dim as u64, 0.5);
            let q1 = det_vec(head_dim, 102 + head_dim as u64, 0.5);
            let q2 = det_vec(head_dim, 103 + head_dim as u64, 0.5);
            let q3 = det_vec(head_dim, 104 + head_dim as u64, 0.5);
            let k_h = det_vec(kv_len * head_dim, 201 + head_dim as u64, 0.5);
            let v_h = det_vec(kv_len * head_dim, 301 + head_dim as u64, 0.5);
            let scale = 1.0 / (head_dim as f32).sqrt();

            let mut avx_s = [vec![0.0f32; kv_len], vec![0.0f32; kv_len], vec![0.0f32; kv_len], vec![0.0f32; kv_len]];
            let mut avx_m = [f32::NEG_INFINITY; 4];
            let (s0, rest) = avx_s.split_at_mut(1);
            let (s1, rest) = rest.split_at_mut(1);
            let (s2, s3) = rest.split_at_mut(1);
            let [m0, m1, m2, m3] = &mut avx_m;
            unsafe {
                attn_qk4_avx2(
                    &q0, &q1, &q2, &q3, &k_h, kv_len, head_dim, scale, &mut s0[0], &mut s1[0], &mut s2[0], &mut s3[0],
                    m0, m1, m2, m3,
                );
            }

            let qs = [&q0, &q1, &q2, &q3];
            let mut ref_s = vec![vec![0.0f32; kv_len]; 4];
            let mut ref_m = [f32::NEG_INFINITY; 4];
            for r in 0..4 {
                for kj in 0..kv_len {
                    let kr = &k_h[kj * head_dim..(kj + 1) * head_dim];
                    let mut sum = 0.0f32;
                    for c in 0..head_dim {
                        sum += qs[r][c] * kr[c];
                    }
                    let s = sum * scale;
                    ref_s[r][kj] = s;
                    if s > ref_m[r] {
                        ref_m[r] = s;
                    }
                }
            }
            for r in 0..4 {
                assert!((avx_m[r] - ref_m[r]).abs() < 1e-5, "max mismatch head_dim={head_dim} r={r}");
                for kj in 0..kv_len {
                    assert!(
                        (avx_s[r][kj] - ref_s[r][kj]).abs() < 1e-5,
                        "score mismatch head_dim={head_dim} r={r} kj={kj}"
                    );
                }
            }

            let mut avx_out = vec![0.0f32; 4 * head_dim];
            unsafe {
                attn_pv4_avx2(&ref_s[0], &ref_s[1], &ref_s[2], &ref_s[3], &v_h, kv_len, head_dim, &mut avx_out);
            }
            let mut ref_out = vec![0.0f32; 4 * head_dim];
            for r in 0..4 {
                for kj in 0..kv_len {
                    let vr = &v_h[kj * head_dim..(kj + 1) * head_dim];
                    for c in 0..head_dim {
                        ref_out[r * head_dim + c] += ref_s[r][kj] * vr[c];
                    }
                }
            }
            let max_diff = avx_out.iter().zip(ref_out.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(max_diff < 1e-4, "pv4 mismatch head_dim={head_dim}: {max_diff}");
        }
    }

    #[test]
    fn decoder_kv_cache_matches_uncached_full_sequence() {
        let cfg = WhisperConfig {
            d_model: 32,
            encoder_layers: 2,
            encoder_attention_heads: 4,
            encoder_ffn_dim: 64,
            decoder_layers: 2,
            decoder_attention_heads: 4,
            decoder_ffn_dim: 64,
            num_mel_bins: 16,
            max_source_positions: 20,
            max_target_positions: 16,
            vocab_size: 40,
            eos_token_id: 35,
            decoder_start_token_id: 36,
            scale_embedding: false,
        };
        let model = make_tiny_whisper(cfg, 7);
        let mel = det_vec(16 * 12, 99, 0.5);
        let cross = model.encode(&mel, 12).unwrap();

        let seq = [36u32, 37, 38, 39, 5, 11, 2];
        let mut uncached = model.new_decoder_cache();
        let logits_full = model.decode_step(&seq, &cross, &mut uncached).unwrap();

        let mut cached = model.new_decoder_cache();
        let _ = model.decode_step(&seq[..4], &cross, &mut cached).unwrap();
        let _ = model.decode_step(&seq[4..5], &cross, &mut cached).unwrap();
        let _ = model.decode_step(&seq[5..6], &cross, &mut cached).unwrap();
        let logits_inc = model.decode_step(&seq[6..7], &cross, &mut cached).unwrap();
        assert_eq!(cached.len(), seq.len());

        let max_diff = logits_full.iter().zip(logits_inc.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_diff < 1e-4, "cached vs uncached max diff {max_diff}");
    }

    #[test]
    fn greedy_decode_applies_begin_suppress_and_suppress_tokens() {
        let cfg = WhisperConfig {
            d_model: 16,
            encoder_layers: 1,
            encoder_attention_heads: 2,
            encoder_ffn_dim: 32,
            decoder_layers: 1,
            decoder_attention_heads: 2,
            decoder_ffn_dim: 32,
            num_mel_bins: 8,
            max_source_positions: 12,
            max_target_positions: 10,
            vocab_size: 20,
            eos_token_id: 15,
            decoder_start_token_id: 16,
            scale_embedding: false,
        };
        let model = make_tiny_whisper(cfg, 123);
        let mel = det_vec(8 * 8, 55, 0.5);
        let cross = model.encode(&mel, 8).unwrap();

        let prompt = vec![16, 17, 18, 19];
        let mut cache = model.new_decoder_cache();
        let first_logits = model.decode_step(&prompt, &cross, &mut cache).unwrap();
        let natural_first = argmax_finite_f32(&first_logits).expect("finite logits") as u32;

        // Suppress the natural first token on step 0 via begin_suppress_tokens.
        let gen_cfg = WhisperGenerationConfig {
            eos_token_id: 15,
            decoder_start_token_id: 16,
            max_length: 8,
            suppress_tokens: vec![16, 17, 18, 19],
            begin_suppress_tokens: vec![natural_first, 15],
            prompt_ids: prompt.clone(),
        };
        let out = model.greedy_generate_from_cross(&cross, &gen_cfg).unwrap();
        assert!(!out.is_empty());
        assert_ne!(out[0], natural_first, "step 0 must obey begin_suppress_tokens");
        assert!(out.len() <= 4);
        for &tok in &out {
            assert!(!gen_cfg.suppress_tokens.contains(&tok));
            assert_ne!(tok, gen_cfg.eos_token_id);
        }

        // Suppressing every token leaves all logits -Inf and must stop cleanly without emitting token 0.
        let all_suppressed = WhisperGenerationConfig {
            eos_token_id: 15,
            decoder_start_token_id: 16,
            max_length: 8,
            suppress_tokens: (0..20).collect(),
            begin_suppress_tokens: Vec::new(),
            prompt_ids: prompt,
        };
        assert!(model.greedy_generate_from_cross(&cross, &all_suppressed).unwrap().is_empty());
    }

    /// Likes each of `liked` best in turn, over and over, and the token after it second best.
    fn picks(liked: &[usize], max_length: usize) -> (Vec<u32>, Vec<(Vec<u32>, usize)>) {
        let gen_cfg = WhisperGenerationConfig {
            eos_token_id: 30,
            decoder_start_token_id: 28,
            max_length,
            suppress_tokens: vec![28, 29],
            begin_suppress_tokens: vec![1, 30],
            prompt_ids: vec![28, 29],
        };
        let mut seen = Vec::new();
        let picked = pick_tokens(&gen_cfg, 448, |tokens, start, scores| {
            let best = liked[seen.len() % liked.len()];
            seen.push((tokens.to_vec(), start));
            scores.clear();
            scores.resize(32, 0.0);
            scores[best] = 2.0;
            scores[best + 1] = 1.0;
            Ok(())
        });
        (picked.unwrap(), seen)
    }

    #[test]
    fn every_token_is_read_at_its_place_until_the_text_ends() {
        let (picked, seen) = picks(&[1, 1, 28, 30], 448);
        assert_eq!(picked, [2, 1, 0], "1 may not come first, 28 and 29 never");
        assert_eq!(seen, [(vec![28, 29], 0), (vec![2], 2), (vec![1], 3), (vec![0], 4)]);

        let (picked, seen) = picks(&[3, 4, 5, 6, 7, 8, 9], 7);
        assert_eq!(picked, [3, 4, 5, 6, 7], "the prompt counts as well");
        assert_eq!(seen.last().unwrap(), &(vec![6], 5));

        assert_eq!(picks(&[3], 448).0.len(), SINGLE_TOKEN_LOOP_LIMIT);
    }

    #[test]
    fn a_card_gets_where_each_tensor_lies_and_only_bf16() {
        let folder = std::env::temp_dir().join(format!("skryb-urdu-whisper-file-{}", std::process::id()));
        fs::create_dir_all(&folder).unwrap();
        let config = r#"{"d_model": 2, "encoder_layers": 1, "encoder_attention_heads": 1, "encoder_ffn_dim": 4,
            "decoder_layers": 1, "decoder_attention_heads": 1, "decoder_ffn_dim": 4, "num_mel_bins": 2,
            "max_source_positions": 4, "max_target_positions": 4, "vocab_size": 8, "eos_token_id": 1,
            "decoder_start_token_id": 2}"#;
        fs::write(folder.join("config.json"), config).unwrap();
        let weights = folder.join("model.safetensors");
        let first = [1, 2, 3, 4, 5, 6];
        let second = [7, 8, 9, 10];

        let bytes = encode_safetensors(&[("a", DType::BF16, &[3], &first), ("b", DType::BF16, &[2], &second)]);
        fs::write(&weights, &bytes).unwrap();
        let file = WhisperFile::from_snapshot(&folder).unwrap();
        assert_eq!(file.tensors.len(), 2);
        for (name, span) in &file.tensors {
            let there = &bytes[span.start as usize..span.end as usize];
            assert_eq!(there, if name == "a" { &first[..] } else { &second[..] });
        }

        fs::write(&weights, encode_safetensors(&[("a", DType::F16, &[3], &first)])).unwrap();
        assert!(WhisperFile::from_snapshot(&folder).is_err());
        fs::remove_dir_all(&folder).unwrap();
    }

    #[test]
    fn validates_ffn_dims_and_rejects_mismatched_decoder_caches() {
        let mut bad_cfg = WhisperConfig {
            d_model: 16,
            encoder_layers: 1,
            encoder_attention_heads: 2,
            encoder_ffn_dim: 0,
            decoder_layers: 1,
            decoder_attention_heads: 2,
            decoder_ffn_dim: 32,
            num_mel_bins: 8,
            max_source_positions: 12,
            max_target_positions: 10,
            vocab_size: 20,
            eos_token_id: 15,
            decoder_start_token_id: 16,
            scale_embedding: false,
        };
        assert!(bad_cfg.validate().is_err());
        bad_cfg.encoder_ffn_dim = 32;
        bad_cfg.decoder_ffn_dim = 0;
        assert!(bad_cfg.validate().is_err());

        let cfg_a = WhisperConfig { decoder_ffn_dim: 32, ..bad_cfg.clone() };
        let cfg_b = WhisperConfig { decoder_layers: 2, decoder_ffn_dim: 32, ..bad_cfg };
        let model_a = make_tiny_whisper(cfg_a, 11);
        let model_b = make_tiny_whisper(cfg_b, 22);
        let mel = det_vec(8 * 8, 5, 0.5);
        let cross_a = model_a.encode(&mel, 8).unwrap();
        let cross_b = model_b.encode(&mel, 8).unwrap();
        let mut kv_a = model_a.new_decoder_cache();
        let mut kv_b = model_b.new_decoder_cache();

        assert!(model_a.decode_step(&[16], &cross_b, &mut kv_a).is_err());
        assert!(model_a.decode_step(&[16], &cross_a, &mut kv_b).is_err());
        assert_eq!(argmax_finite_f32(&[f32::NAN, f32::NEG_INFINITY, f32::INFINITY]), None);
    }

    fn read_pcm16_wav(path: &Path) -> Vec<f32> {
        let bytes = fs::read(path).expect("read WAV");
        assert!(bytes.len() >= 44 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WAVE");
        let mut pos = 12usize;
        while pos + 8 <= bytes.len() {
            let chunk_id = &bytes[pos..pos + 4];
            let chunk_len =
                u32::from_le_bytes([bytes[pos + 4], bytes[pos + 5], bytes[pos + 6], bytes[pos + 7]]) as usize;
            let data_start = pos + 8;
            let data_end = (data_start + chunk_len).min(bytes.len());
            if chunk_id == b"data" {
                return bytes[data_start..data_end]
                    .chunks_exact(2)
                    .map(|c| i16::from_le_bytes([c[0], c[1]]) as f32 / 32768.0)
                    .collect();
            }
            pos = data_start + chunk_len + (chunk_len & 1);
        }
        panic!("WAV file missing data chunk");
    }

    #[test]
    #[ignore = "loads real cached Oriserve/Whisper-Hindi2Hinglish-Apex checkpoint from %APPDATA%\\Skryb\\models"]
    fn real_whisper_apex_snapshot_loads_and_decodes() {
        let appdata = std::env::var("APPDATA").expect("APPDATA must be set");
        let models_dir = PathBuf::from(appdata).join("Skryb").join("models");
        let snapshot = roman_urdu_snapshot_dir(&models_dir);
        assert!(snapshot.is_dir(), "cached Whisper Apex snapshot not found at {}", snapshot.display());

        let t0 = std::time::Instant::now();
        let mut asr = NativeRomanUrduAsr::load(&snapshot).expect("load Whisper Apex snapshot");
        let load_secs = t0.elapsed().as_secs_f32();
        assert_eq!(asr.model().config().encoder_layers, 32);
        assert_eq!(asr.model().config().decoder_layers, 4);
        assert_eq!(asr.generation_config().prompt_ids, vec![50258, 50259, 50360, 50364]);

        let samples = if let Ok(wav_path) = std::env::var("SKRYB_TEST_WAV") {
            read_pcm16_wav(Path::new(&wav_path))
        } else {
            (0..SAMPLE_RATE * 2)
                .map(|i| {
                    let t = i as f32 / SAMPLE_RATE as f32;
                    0.05 * (2.0 * std::f32::consts::PI * 440.0 * t).sin()
                        + 0.02 * (2.0 * std::f32::consts::PI * 880.0 * t).sin()
                })
                .collect()
        };
        let t1 = std::time::Instant::now();
        let text = asr.transcribe(&samples).expect("transcribe clip");
        let run_secs = t1.elapsed().as_secs_f32();
        eprintln!("[real_whisper_apex] load={load_secs:.2}s transcribe={run_secs:.2}s text={text:?}");
        assert!(!text.contains("<|"), "decoded output leaked special token: {text:?}");
        if std::env::var("SKRYB_TEST_WAV").is_ok() {
            assert!(!text.is_empty(), "expected non-empty transcription for spoken WAV");
        }
    }

    #[test]
    fn simd_exp_gelu_pack_gemm_and_attention_match_scalar() {
        // 1. Softmax fast exp across normal range, extreme negatives, and odd tails.
        let mut raw = vec![-120.0_f32, -88.5, -87.0, -50.0, -10.0, -2.5, -0.5, 0.0];
        raw.extend(det_vec(137, 77, 15.0));
        let max_s = raw.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut ref_s = raw.clone();
        softmax_in_place(&mut ref_s, max_s, false, false);
        if has_avx2_fma() {
            let mut avx2_s = raw.clone();
            softmax_in_place(&mut avx2_s, max_s, false, true);
            for (a, b) in avx2_s.iter().zip(&ref_s) {
                assert!((a - b).abs() < 1e-6, "avx2 softmax diff: {a} vs {b}");
            }
        }
        if has_avx512f() {
            let mut avx512_s = raw.clone();
            softmax_in_place(&mut avx512_s, max_s, true, true);
            for (a, b) in avx512_s.iter().zip(&ref_s) {
                assert!((a - b).abs() < 1e-6, "avx512 softmax diff: {a} vs {b}");
            }
        }

        // 2. GELU SIMD vs scalar across positive, negative, zero, and large extremes.
        let mut gelu_in = vec![-20.0_f32, -10.0, -3.5, -1.0, -0.01, 0.0, 0.01, 1.0, 3.5, 10.0, 20.0];
        gelu_in.extend(det_vec(139, 99, 8.0));
        let gelu_ref: Vec<f32> = gelu_in.iter().copied().map(gelu_erf).collect();
        let mut gelu_out = gelu_in.clone();
        gelu_erf_in_place(&mut gelu_out);
        for (a, b) in gelu_out.iter().zip(&gelu_ref) {
            assert!((a - b).abs() < 2e-6, "gelu diff: {a} vs {b}");
        }

        // 3. BF16 panel transpose packing bit-for-bit vs scalar (odd n_rem and odd kc).
        let (k, n) = (53, 37);
        let w: Vec<u16> = det_vec(n * k, 13, 2.0).into_iter().map(f32_to_bf16).collect();
        for nr in [GEMM_NR, GEMM_NR_512] {
            for (n0, n_rem) in [(0, nr.min(n)), (nr, n.saturating_sub(nr).min(nr))] {
                if n_rem == 0 {
                    continue;
                }
                let kc = 29;
                let mut ref_p = vec![99.0_f32; kc * nr];
                let mut simd_p = vec![99.0_f32; kc * nr];
                pack_bf16_panel_scalar(&w, k, 7, kc, n0, n_rem, nr, &mut ref_p);
                pack_bf16_panel(&w, k, 7, kc, n0, n_rem, nr, &mut simd_p, has_avx2_fma());
                assert_eq!(simd_p, ref_p);
            }
        }

        // 4. GEMM (odd M=31, K=61, N=71 covering 12x32, 6x32, 1x32 and tail columns).
        let (m_dim, k_dim, n_dim) = (31, 61, 71);
        let a = det_vec(m_dim * k_dim, 21, 1.0);
        let w_g: Vec<u16> = det_vec(n_dim * k_dim, 22, 0.5).into_iter().map(f32_to_bf16).collect();
        let bias = det_vec(n_dim, 23, 0.1);
        let mut out = vec![0.0_f32; m_dim * n_dim];
        let mut packed = Vec::new();
        gemm_f32_bf16(&a, m_dim, k_dim, &w_g, n_dim, Some(&bias), &mut out, &mut packed);
        for r in 0..m_dim {
            for c in 0..n_dim {
                let mut acc = bias[c];
                for kk in 0..k_dim {
                    acc += a[r * k_dim + kk] * bf16_to_f32(w_g[c * k_dim + kk]);
                }
                assert!((out[r * n_dim + c] - acc).abs() < 1e-4, "gemm mismatch at ({r},{c})");
            }
        }

        // 5. Multi-head attention with head_dim=64 (exercises both packed 8x32 AVX-512 and tail paths).
        for (q_len, kv_len) in [(9, 13), (17, 37)] {
            let (heads, hd) = (2, 64);
            let q = det_vec(heads * q_len * hd, 31, 0.4);
            let k_t = det_vec(heads * kv_len * hd, 32, 0.4);
            let v_t = det_vec(heads * kv_len * hd, 33, 0.4);
            let got = multihead_attention_noncausal(&q, &k_t, &v_t, q_len, kv_len, heads, hd);
            let scale = 1.0 / (hd as f32).sqrt();
            for h in 0..heads {
                for qi in 0..q_len {
                    let qr = &q[(h * q_len + qi) * hd..(h * q_len + qi + 1) * hd];
                    let mut sc = vec![0.0_f32; kv_len];
                    let mut mx = f32::NEG_INFINITY;
                    for kj in 0..kv_len {
                        let kr = &k_t[(h * kv_len + kj) * hd..(h * kv_len + kj + 1) * hd];
                        let s: f32 = qr.iter().zip(kr).map(|(x, y)| x * y).sum::<f32>() * scale;
                        sc[kj] = s;
                        mx = mx.max(s);
                    }
                    let mut se = 0.0_f32;
                    for s in &mut sc {
                        *s = (*s - mx).exp();
                        se += *s;
                    }
                    for c in 0..hd {
                        let mut acc = 0.0_f32;
                        for kj in 0..kv_len {
                            acc += (sc[kj] / se) * v_t[(h * kv_len + kj) * hd + c];
                        }
                        let g = got[(h * q_len + qi) * hd + c];
                        assert!(
                            (g - acc).abs() < 1e-4,
                            "attn mismatch ({q_len}x{kv_len}) h={h} qi={qi} c={c}: {g} vs {acc}"
                        );
                    }
                }
            }
        }

        // 6. Hardware AVX-512 BF16 GEMM (odd M=35, K=63, N=71) matches exact BF16xBF16->FP32 scalar math.
        #[cfg(target_arch = "x86_64")]
        if has_avx512bf16() {
            let (m_dim, k_dim, n_dim) = (35, 63, 71);
            let a = det_vec(m_dim * k_dim, 41, 1.0);
            let w_g: Vec<u16> = det_vec(n_dim * k_dim, 42, 0.5).into_iter().map(f32_to_bf16).collect();
            let bias = det_vec(n_dim, 43, 0.1);
            let mut out = vec![0.0_f32; m_dim * n_dim];
            let mut packed = Vec::new();
            gemm_bf16_avx512bf16(&a, m_dim, k_dim, &w_g, n_dim, Some(&bias), &mut out, &mut packed);
            for r in 0..m_dim {
                for c in 0..n_dim {
                    let mut acc = bias[c];
                    for kk in 0..k_dim {
                        acc += bf16_to_f32(f32_to_bf16(a[r * k_dim + kk])) * bf16_to_f32(w_g[c * k_dim + kk]);
                    }
                    assert!(
                        (out[r * n_dim + c] - acc).abs() < 1e-4,
                        "bf16 gemm mismatch at ({r},{c}): {} vs {acc}",
                        out[r * n_dim + c]
                    );
                }
            }
        }
    }
}
