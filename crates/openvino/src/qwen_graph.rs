//! Qwen3-ASR and Jais-ASR IR v11 audio encoder and stateful text decoder graph builders.

use std::path::Path;

use serde::Deserialize;

use crate::graph::{IrGraph, OutputPort, SerializedIr};
use crate::runtime::ElementType;
use crate::safetensors::{WeightSource, open_checkpoint};
use crate::{OpenVinoError, Result};

pub const CHUNK_FRAMES: usize = 100;
pub const TOKENS_PER_CHUNK: usize = 13;
pub const WINDOW_CHUNKS: usize = 8;
pub const WINDOW_FRAMES: usize = WINDOW_CHUNKS * CHUNK_FRAMES;
pub const ENCODER_FILENAME: &str = "audio-encoder-2.xml";
pub const REPLACED_ENCODER_FILENAME: &str = "audio-encoder.xml";
pub const DECODER_FILENAME: &str = "text-decoder-2.xml";
pub const REPLACED_DECODER_FILENAME: &str = "text-decoder.xml";
pub const TEXT_PREFIX: &str = "model.language_model.";
pub const EMBEDDING: &str = "model.language_model.embed_tokens.weight";

const POSITIONS: usize = 4096;
const AUDIO_PREFIX: &str = "model.audio_tower.";
const PROJECTOR_PREFIX: &str = "model.multi_modal_projector.";
const JAIS_ADAPTER_PREFIX: &str = "model.embed_audio.";

#[derive(Clone, Debug, Deserialize)]
pub struct QwenModelConfig {
    #[serde(default)]
    pub model_type: String,
    pub audio_config: QwenAudioConfig,
    pub text_config: QwenTextConfig,
}

#[derive(Clone, Debug, Deserialize)]
pub struct QwenAudioConfig {
    pub num_mel_bins: usize,
    pub d_model: usize,
    pub encoder_layers: usize,
    pub encoder_attention_heads: usize,
}

#[derive(Clone, Debug, Deserialize)]
pub struct RopeParameters {
    pub rope_theta: f64,
}

#[derive(Clone, Debug, Deserialize)]
pub struct QwenTextConfig {
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    #[serde(default = "default_rms_eps")]
    pub rms_norm_eps: f32,
    #[serde(default)]
    pub rope_parameters: Option<RopeParameters>,
    #[serde(default)]
    pub rope_theta: Option<f64>,
    #[serde(default = "default_true")]
    pub query_key_norm: bool,
    #[serde(default = "default_one")]
    pub layernorm_num_groups: usize,
}

fn default_rms_eps() -> f32 {
    1e-6
}

fn default_true() -> bool {
    true
}

fn default_one() -> usize {
    1
}

impl QwenTextConfig {
    pub fn effective_rope_theta(&self) -> f64 {
        self.rope_parameters.as_ref().map(|p| p.rope_theta).or(self.rope_theta).unwrap_or(1_000_000.0)
    }
}

/// Output tokens from one chunk of `frames` real mel frames after three stride-2 convolutions.
pub fn post_cnn_length(mut frames: usize) -> usize {
    for _ in 0..3 {
        frames = if frames > 0 { (frames - 1) / 2 + 1 } else { 0 };
    }
    frames
}

/// Real audio tokens produced inside an 8-chunk window whose first `frames` mel frames are real.
pub fn window_tokens(frames: usize) -> usize {
    (0..WINDOW_CHUNKS).map(|c| post_cnn_length(frames.saturating_sub(c * CHUNK_FRAMES).min(CHUNK_FRAMES))).sum()
}

/// Builds and writes any missing audio encoder or stateful text decoder IR graphs for `snapshot`.
pub fn build_missing_graphs(snapshot: &Path, target: &Path) -> Result<()> {
    let config: QwenModelConfig = serde_json::from_str(&std::fs::read_to_string(snapshot.join("config.json"))?)?;
    let weights = open_checkpoint(snapshot)?;
    std::fs::create_dir_all(target)?;
    let enc_path = target.join(ENCODER_FILENAME);
    if !enc_path.is_file() {
        build_audio(&weights, &config)?.write_to(&enc_path)?;
    }
    let dec_path = target.join(DECODER_FILENAME);
    if !dec_path.is_file() {
        let head = (config.model_type == "jais_asr").then_some("lm_head.weight");
        build_decoder(&weights, &config.text_config, TEXT_PREFIX, head)?.write_to(&dec_path)?;
    }
    Ok(())
}

/// Builds the 8-second window audio encoder + projector IR v11 graph (`qwen3-asr-audio`).
pub fn build_audio(weights: &dyn WeightSource, config: &QwenModelConfig) -> Result<SerializedIr> {
    let audio = &config.audio_config;
    let bins = audio.num_mel_bins;
    let d_model = audio.d_model;
    let heads = audio.encoder_attention_heads;
    if heads == 0 || !d_model.is_multiple_of(heads) {
        return Err(OpenVinoError::graph("Invalid Qwen audio d_model / encoder_attention_heads"));
    }
    let head_dim = d_model / heads;
    let length = WINDOW_CHUNKS * TOKENS_PER_CHUNK;

    let mut g = IrGraph::new("qwen3-asr-audio");
    let mel = g.parameter(&[1, bins as i64, WINDOW_FRAMES as i64], ElementType::F32, "mel");
    let valid = g.parameter(&[1], ElementType::I64, "valid");

    let r1 = g.reshape_static(mel, &[1, bins as i64, WINDOW_CHUNKS as i64, CHUNK_FRAMES as i64], false);
    let t1 = g.transpose(r1, &[0, 2, 1, 3]);
    let mut x = g.reshape_static(t1, &[WINDOW_CHUNKS as i64, 1, bins as i64, CHUNK_FRAMES as i64], false);

    for conv in ["conv2d1", "conv2d2", "conv2d3"] {
        let (w_data, w_shape) = weights.tensor_f32(&format!("{AUDIO_PREFIX}{conv}.weight"))?;
        let (b_data, _) = weights.tensor_f32(&format!("{AUDIO_PREFIX}{conv}.bias"))?;
        let w_node = g.constant_f32(&w_shape, &w_data);
        let b_node = g.constant_f32(&[1, b_data.len(), 1, 1], &b_data);
        let conv_out = g.convolution(x, w_node, &[2, 2], &[1, 1], &[1, 1], &[1, 1]);
        let biased = g.add(conv_out, b_node);
        x = g.gelu_erf(biased);
    }

    let channels = weights.shape(&format!("{AUDIO_PREFIX}conv2d3.weight"))?[0];
    let freq = bins.div_ceil(2).div_ceil(2).div_ceil(2);
    let t2 = g.transpose(x, &[0, 3, 1, 2]);
    let flat = g.reshape_static(t2, &[WINDOW_CHUNKS as i64, TOKENS_PER_CHUNK as i64, (channels * freq) as i64], false);
    let proj_in = g.dense(flat, weights, &format!("{AUDIO_PREFIX}conv_out"), false, false)?;
    let sin_table = sinusoids(TOKENS_PER_CHUNK, d_model);
    let pos_node = g.constant_f32(&[TOKENS_PER_CHUNK, d_model], &sin_table);
    let pos_added = g.add(proj_in, pos_node);
    x = g.reshape_static(pos_added, &[1, length as i64, d_model as i64], false);

    let indices: Vec<i64> = (0..length as i64).collect();
    let idx_const = g.constant_i64(&[1, length], &indices);
    let valid_2d = g.unsqueeze(valid, &[1]);
    let keep_2d = g.less(idx_const, valid_2d);
    let keep = g.unsqueeze(keep_2d, &[1, 2]);

    let heads_first = |g: &mut IrGraph, t: OutputPort| {
        let r = g.reshape_static(t, &[1, length as i64, heads as i64, head_dim as i64], false);
        g.transpose(r, &[0, 2, 1, 3])
    };

    for i in 0..audio.encoder_layers {
        let p = format!("{AUDIO_PREFIX}layers.{i}.");
        let h = g.layer_norm(x, weights, &format!("{p}self_attn_layer_norm"))?;
        let q_lin = int8_linear_bias(&mut g, weights, h, &format!("{p}self_attn.q_proj"))?;
        let k_lin = int8_linear_bias(&mut g, weights, h, &format!("{p}self_attn.k_proj"))?;
        let v_lin = int8_linear_bias(&mut g, weights, h, &format!("{p}self_attn.v_proj"))?;
        let q = heads_first(&mut g, q_lin);
        let k = heads_first(&mut g, k_lin);
        let v = heads_first(&mut g, v_lin);
        let attn = g.scaled_dot_product_attention(q, k, v, Some(keep), false);
        let attn_t = g.transpose(attn, &[0, 2, 1, 3]);
        let attn_m = g.reshape_static(attn_t, &[1, length as i64, d_model as i64], false);
        let o_proj = int8_linear_bias(&mut g, weights, attn_m, &format!("{p}self_attn.out_proj"))?;
        x = g.add(x, o_proj);

        let h2 = g.layer_norm(x, weights, &format!("{p}final_layer_norm"))?;
        let fc1 = int8_linear_bias(&mut g, weights, h2, &format!("{p}fc1"))?;
        let act = g.gelu_erf(fc1);
        let fc2 = int8_linear_bias(&mut g, weights, act, &format!("{p}fc2"))?;
        x = g.add(x, fc2);
    }

    x = g.layer_norm(x, weights, &format!("{AUDIO_PREFIX}ln_post"))?;
    if config.model_type == "jais_asr" {
        let p1 = g.dense(x, weights, &format!("{AUDIO_PREFIX}proj1"), true, false)?;
        let p1_act = g.gelu_erf(p1);
        let p2 = g.dense(p1_act, weights, &format!("{AUDIO_PREFIX}proj2"), true, false)?;
        let norm = g.layer_norm(p2, weights, &format!("{JAIS_ADAPTER_PREFIX}norm"))?;
        let a1 = g.dense(norm, weights, &format!("{JAIS_ADAPTER_PREFIX}linear_1"), true, false)?;
        let a1_act = g.gelu_erf(a1);
        x = g.dense(a1_act, weights, &format!("{JAIS_ADAPTER_PREFIX}linear_2"), true, false)?;
    } else {
        let p1 = g.dense(x, weights, &format!("{PROJECTOR_PREFIX}linear_1"), true, false)?;
        let p1_act = g.gelu_erf(p1);
        x = g.dense(p1_act, weights, &format!("{PROJECTOR_PREFIX}linear_2"), true, false)?;
    }

    let out = g.reshape_static(x, &[length as i64, -1], false);
    g.set_tensor_name(out, "audio");
    g.result(out);
    Ok(g.serialize())
}

/// Builds the stateful text decoder IR v11 graph (`qwen3-text-decoder`) matching NPUW_LLM's state conventions.
///
/// Pass `tail_rows = Some(PASS_WIDTH)` for CPU/GPU execution to avoid projecting all prompt rows through the vocab head.
pub fn build_decoder(
    weights: &dyn WeightSource,
    config: &QwenTextConfig,
    prefix: &str,
    head: Option<&str>,
) -> Result<SerializedIr> {
    build_decoder_with_tail(weights, config, prefix, head, None)
}

pub fn build_decoder_with_tail(
    weights: &dyn WeightSource,
    config: &QwenTextConfig,
    prefix: &str,
    head: Option<&str>,
    score_tail_rows: Option<i64>,
) -> Result<SerializedIr> {
    let hidden = config.hidden_size;
    let layers = config.num_hidden_layers;
    let heads = config.num_attention_heads;
    let kv_heads = config.num_key_value_heads;
    let head_dim = config.head_dim;
    let eps = config.rms_norm_eps;
    let theta = config.effective_rope_theta();
    let qk_norm = config.query_key_norm;
    let groups = config.layernorm_num_groups.max(1);
    if kv_heads == 0 || !heads.is_multiple_of(kv_heads) {
        return Err(OpenVinoError::graph("num_attention_heads must be a multiple of num_key_value_heads"));
    }
    let repeat_factor = heads / kv_heads;

    let mut g = IrGraph::new("qwen3-text-decoder");
    let embeds = g.parameter(&[1, -1, hidden as i64], ElementType::F32, "inputs_embeds");
    let mask = g.parameter(&[1, -1], ElementType::I64, "attention_mask");
    let positions = g.parameter(&[1, -1], ElementType::I64, "position_ids");
    let beam = g.parameter(&[-1], ElementType::I32, "beam_idx");

    // Precomputed cos/sin lookup table so NPU fp16 never computes sin/cos on large positions.
    let (cos_table, sin_table) = decoder_rope_tables(POSITIONS, head_dim, theta);
    let cos_const = g.constant_f32(&[1, POSITIONS, head_dim], &cos_table);
    let sin_const = g.constant_f32(&[1, POSITIONS, head_dim], &sin_table);
    let cos = g.gather(cos_const, positions, 1);
    let sin = g.gather(sin_const, positions, 1);

    let emb_shape = g.shape_of(embeds);
    let idx0 = g.vec_i64(&[0]);
    let idx1 = g.vec_i64(&[1]);
    let idx2 = g.vec_i64(&[2]);
    let batch = g.gather(emb_shape, idx0, 0);
    let empty_tail = g.vec_i64(&[kv_heads as i64, 0, head_dim as i64]);
    let empty_shape = g.concat(&[batch, empty_tail], 0);
    let zero_f32 = g.scalar_f32(0.0);

    // Insert ReadValue + Gather(beam_idx) for every layer's K and V state before attention.
    let mut caches: Vec<((OutputPort, String), (OutputPort, String))> = Vec::with_capacity(layers);
    for i in 0..layers {
        let mut make_past = |kind: &str| -> (OutputPort, String) {
            let var_id = format!("past_key_values.{i}.{kind}present.{i}.{kind}");
            let tensor_name = format!("past_key_values.{i}.{kind}");
            let init = g.broadcast(zero_f32, empty_shape, "numpy", vec![-1, kv_heads as i64, 0, head_dim as i64]);
            let rv = g.read_value(
                init,
                &var_id,
                ElementType::F32,
                &[-1, kv_heads as i64, -1, head_dim as i64],
                Some(&tensor_name),
            );
            let gathered = g.gather(rv, beam, 0);
            (gathered, var_id)
        };
        let k_cache = make_past("key");
        let v_cache = make_past("value");
        caches.push((k_cache, v_cache));
    }

    let length = g.gather(emb_shape, idx1, 0);
    let first_cache_shape = g.shape_of(caches[0].0.0);
    let past_length = g.gather(first_cache_shape, idx2, 0);
    let kv_length = g.add(past_length, length);

    let zero_i64 = g.scalar_i64(0);
    let one_i64 = g.scalar_i64(1);
    let len_scalar = g.squeeze(length, &[0]);
    let kv_scalar = g.squeeze(kv_length, &[0]);
    let q_range = g.range(zero_i64, len_scalar, one_i64, ElementType::I64);
    let k_range = g.range(zero_i64, kv_scalar, one_i64, ElementType::I64);
    let q_unsq = g.unsqueeze(q_range, &[1]);
    let query_at = g.add(q_unsq, past_length);
    let key_at = g.unsqueeze(k_range, &[0]);
    let causal_ok = g.less_equal(key_at, query_at);
    let mask_bool = g.convert(mask, ElementType::Boolean);
    let mask_4d = g.unsqueeze(mask_bool, &[1, 2]);
    let allowed = g.bitwise_and(causal_ok, mask_4d);

    let repeat_const = g.vec_i64(&[1, kv_heads as i64, repeat_factor as i64, 1, 1]);

    let split_heads = |g: &mut IrGraph, t: OutputPort, n_heads: usize| {
        let r = g.reshape_static(t, &[1, -1, n_heads as i64, head_dim as i64], false);
        g.transpose(r, &[0, 2, 1, 3])
    };

    let expand_kv = |g: &mut IrGraph, t: OutputPort| {
        let u = g.unsqueeze(t, &[2]);
        let b = g.broadcast(
            u,
            repeat_const,
            "bidirectional",
            vec![1, kv_heads as i64, repeat_factor as i64, -1, head_dim as i64],
        );
        g.reshape_static(b, &[1, heads as i64, -1, head_dim as i64], false)
    };

    let mut x = embeds;
    for (i, ((k_past, k_var), (v_past, v_var))) in caches.iter().enumerate() {
        let p = format!("{prefix}layers.{i}.");
        let h = g.rms(x, weights, &format!("{p}input_layernorm.weight"), eps, groups)?;
        let q_lin = g.int8_linear(h, weights, &format!("{p}self_attn.q_proj.weight"))?;
        let k_lin = g.int8_linear(h, weights, &format!("{p}self_attn.k_proj.weight"))?;
        let mut q = split_heads(&mut g, q_lin, heads);
        let mut k = split_heads(&mut g, k_lin, kv_heads);
        if qk_norm {
            q = g.rms(q, weights, &format!("{p}self_attn.q_norm.weight"), eps, 1)?;
            k = g.rms(k, weights, &format!("{p}self_attn.k_norm.weight"), eps, 1)?;
        }
        q = g.rotate(q, cos, sin, head_dim);
        k = g.rotate(k, cos, sin, head_dim);
        let v_lin = g.int8_linear(h, weights, &format!("{p}self_attn.v_proj.weight"))?;
        let v = split_heads(&mut g, v_lin, kv_heads);

        let keys = g.concat(&[*k_past, k], 2);
        let values = g.concat(&[*v_past, v], 2);
        g.assign(keys, k_var);
        g.assign(values, v_var);

        let exp_k = expand_kv(&mut g, keys);
        let exp_v = expand_kv(&mut g, values);
        let attn = g.scaled_dot_product_attention(q, exp_k, exp_v, Some(allowed), false);
        let attn_t = g.transpose(attn, &[0, 2, 1, 3]);
        let attn_m = g.reshape_static(attn_t, &[1, -1, (heads * head_dim) as i64], false);
        let o_out = g.int8_linear(attn_m, weights, &format!("{p}self_attn.o_proj.weight"))?;
        x = g.add(x, o_out);

        let h2 = g.rms(x, weights, &format!("{p}post_attention_layernorm.weight"), eps, groups)?;
        let gate = g.int8_linear(h2, weights, &format!("{p}mlp.gate_proj.weight"))?;
        let up = g.int8_linear(h2, weights, &format!("{p}mlp.up_proj.weight"))?;
        let swish_gate = g.swish(gate);
        let gated = g.multiply(swish_gate, up);
        let down = g.int8_linear(gated, weights, &format!("{p}mlp.down_proj.weight"))?;
        x = g.add(x, down);
    }

    let final_norm = g.rms(x, weights, &format!("{prefix}norm.weight"), eps, groups)?;
    let head_input = if let Some(tail) = score_tail_rows {
        g.slice_axis_const(final_norm, -tail, i64::MAX, 1, 1)
    } else {
        final_norm
    };
    let head_weight = head.map(str::to_owned).unwrap_or_else(|| format!("{prefix}embed_tokens.weight"));
    let logits = g.int8_linear(head_input, weights, &head_weight)?;
    g.set_tensor_name(logits, "logits");
    g.result(logits);
    Ok(g.serialize())
}

fn int8_linear_bias(g: &mut IrGraph, weights: &dyn WeightSource, x: OutputPort, name: &str) -> Result<OutputPort> {
    let y = g.int8_linear(x, weights, &format!("{name}.weight"))?;
    let (b_data, b_shape) = weights.tensor_f32(&format!("{name}.bias"))?;
    let b = g.constant_f32(&b_shape, &b_data);
    Ok(g.add(y, b))
}

fn sinusoids(length: usize, channels: usize) -> Vec<f32> {
    let half = channels / 2;
    let inc = (10_000.0_f32).ln() / (half.saturating_sub(1).max(1) as f32);
    let inv: Vec<f32> = (0..half).map(|i| (-inc * i as f32).exp()).collect();
    let mut out = vec![0.0_f32; length * channels];
    for t in 0..length {
        for (i, &rate) in inv.iter().enumerate() {
            let scaled = t as f32 * rate;
            out[t * channels + i] = scaled.sin();
            out[t * channels + half + i] = scaled.cos();
        }
    }
    out
}

fn decoder_rope_tables(positions: usize, head_dim: usize, theta: f64) -> (Vec<f32>, Vec<f32>) {
    let half = head_dim / 2;
    let inv: Vec<f32> = (0..half).map(|i| (1.0 / theta.powf((2 * i) as f64 / head_dim as f64)) as f32).collect();
    let mut cos = vec![0.0_f32; positions * head_dim];
    let mut sin = vec![0.0_f32; positions * head_dim];
    for p in 0..positions {
        for (i, &rate) in inv.iter().enumerate() {
            let angle = (p as f32) * rate;
            let (s, c) = angle.sin_cos();
            cos[p * head_dim + i] = c;
            cos[p * head_dim + half + i] = c;
            sin[p * head_dim + i] = s;
            sin[p * head_dim + half + i] = s;
        }
    }
    (cos, sin)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::validate_ir;
    use crate::safetensors::MemoryWeights;

    fn tiny_qwen_fixture(jais: bool) -> (QwenModelConfig, MemoryWeights) {
        let bins = 16;
        let d_audio = 32;
        let ch = 8;
        let hidden = 32;
        let inter = 64;
        let vocab = 48;
        let cfg = QwenModelConfig {
            model_type: if jais { "jais_asr".into() } else { "qwen3_asr".into() },
            audio_config: QwenAudioConfig {
                num_mel_bins: bins,
                d_model: d_audio,
                encoder_layers: 1,
                encoder_attention_heads: 4,
            },
            text_config: QwenTextConfig {
                hidden_size: hidden,
                num_hidden_layers: 2,
                num_attention_heads: 4,
                num_key_value_heads: 2,
                head_dim: 8,
                rms_norm_eps: 1e-6,
                rope_parameters: Some(RopeParameters { rope_theta: 1_000_000.0 }),
                rope_theta: None,
                query_key_norm: !jais,
                layernorm_num_groups: if jais { 2 } else { 1 },
            },
        };
        let mut w = MemoryWeights::new();
        w.insert_f32(format!("{AUDIO_PREFIX}conv2d1.weight"), vec![ch, 1, 3, 3], vec![0.05; ch * 9]);
        w.insert_f32(format!("{AUDIO_PREFIX}conv2d1.bias"), vec![ch], vec![0.0; ch]);
        w.insert_f32(format!("{AUDIO_PREFIX}conv2d2.weight"), vec![ch, ch, 3, 3], vec![0.05; ch * ch * 9]);
        w.insert_f32(format!("{AUDIO_PREFIX}conv2d2.bias"), vec![ch], vec![0.0; ch]);
        w.insert_f32(format!("{AUDIO_PREFIX}conv2d3.weight"), vec![ch, ch, 3, 3], vec![0.05; ch * ch * 9]);
        w.insert_f32(format!("{AUDIO_PREFIX}conv2d3.bias"), vec![ch], vec![0.0; ch]);
        let freq = bins.div_ceil(2).div_ceil(2).div_ceil(2);
        w.insert_f32(
            format!("{AUDIO_PREFIX}conv_out.weight"),
            vec![d_audio, ch * freq],
            vec![0.02; d_audio * ch * freq],
        );
        let ap = format!("{AUDIO_PREFIX}layers.0.");
        for ln in ["self_attn_layer_norm", "final_layer_norm"] {
            w.insert_f32(format!("{ap}{ln}.weight"), vec![d_audio], vec![1.0; d_audio]);
            w.insert_f32(format!("{ap}{ln}.bias"), vec![d_audio], vec![0.0; d_audio]);
        }
        for proj in ["q_proj", "k_proj", "v_proj", "out_proj"] {
            w.insert_f32(format!("{ap}self_attn.{proj}.weight"), vec![d_audio, d_audio], vec![0.02; d_audio * d_audio]);
            w.insert_f32(format!("{ap}self_attn.{proj}.bias"), vec![d_audio], vec![0.0; d_audio]);
        }
        w.insert_f32(format!("{ap}fc1.weight"), vec![d_audio * 2, d_audio], vec![0.02; d_audio * d_audio * 2]);
        w.insert_f32(format!("{ap}fc1.bias"), vec![d_audio * 2], vec![0.0; d_audio * 2]);
        w.insert_f32(format!("{ap}fc2.weight"), vec![d_audio, d_audio * 2], vec![0.02; d_audio * d_audio * 2]);
        w.insert_f32(format!("{ap}fc2.bias"), vec![d_audio], vec![0.0; d_audio]);
        w.insert_f32(format!("{AUDIO_PREFIX}ln_post.weight"), vec![d_audio], vec![1.0; d_audio]);
        w.insert_f32(format!("{AUDIO_PREFIX}ln_post.bias"), vec![d_audio], vec![0.0; d_audio]);
        if jais {
            for p in ["proj1", "proj2"] {
                w.insert_f32(
                    format!("{AUDIO_PREFIX}{p}.weight"),
                    vec![d_audio, d_audio],
                    vec![0.02; d_audio * d_audio],
                );
                w.insert_f32(format!("{AUDIO_PREFIX}{p}.bias"), vec![d_audio], vec![0.0; d_audio]);
            }
            w.insert_f32(format!("{JAIS_ADAPTER_PREFIX}norm.weight"), vec![d_audio], vec![1.0; d_audio]);
            w.insert_f32(format!("{JAIS_ADAPTER_PREFIX}norm.bias"), vec![d_audio], vec![0.0; d_audio]);
            w.insert_f32(
                format!("{JAIS_ADAPTER_PREFIX}linear_1.weight"),
                vec![hidden, d_audio],
                vec![0.02; hidden * d_audio],
            );
            w.insert_f32(format!("{JAIS_ADAPTER_PREFIX}linear_1.bias"), vec![hidden], vec![0.0; hidden]);
            w.insert_f32(
                format!("{JAIS_ADAPTER_PREFIX}linear_2.weight"),
                vec![hidden, hidden],
                vec![0.02; hidden * hidden],
            );
            w.insert_f32(format!("{JAIS_ADAPTER_PREFIX}linear_2.bias"), vec![hidden], vec![0.0; hidden]);
            w.insert_f32("lm_head.weight", vec![vocab, hidden], vec![0.02; vocab * hidden]);
        } else {
            w.insert_f32(
                format!("{PROJECTOR_PREFIX}linear_1.weight"),
                vec![hidden, d_audio],
                vec![0.02; hidden * d_audio],
            );
            w.insert_f32(format!("{PROJECTOR_PREFIX}linear_1.bias"), vec![hidden], vec![0.0; hidden]);
            w.insert_f32(
                format!("{PROJECTOR_PREFIX}linear_2.weight"),
                vec![hidden, hidden],
                vec![0.02; hidden * hidden],
            );
            w.insert_f32(format!("{PROJECTOR_PREFIX}linear_2.bias"), vec![hidden], vec![0.0; hidden]);
        }

        w.insert_f32(EMBEDDING, vec![vocab, hidden], vec![0.02; vocab * hidden]);
        w.insert_f32(format!("{TEXT_PREFIX}norm.weight"), vec![hidden], vec![1.0; hidden]);
        for i in 0..2 {
            let p = format!("{TEXT_PREFIX}layers.{i}.");
            w.insert_f32(format!("{p}input_layernorm.weight"), vec![hidden], vec![1.0; hidden]);
            w.insert_f32(format!("{p}post_attention_layernorm.weight"), vec![hidden], vec![1.0; hidden]);
            w.insert_f32(format!("{p}self_attn.q_proj.weight"), vec![32, hidden], vec![0.02; 32 * hidden]);
            w.insert_f32(format!("{p}self_attn.k_proj.weight"), vec![16, hidden], vec![0.02; 16 * hidden]);
            w.insert_f32(format!("{p}self_attn.v_proj.weight"), vec![16, hidden], vec![0.02; 16 * hidden]);
            w.insert_f32(format!("{p}self_attn.o_proj.weight"), vec![hidden, 32], vec![0.02; hidden * 32]);
            if !jais {
                w.insert_f32(format!("{p}self_attn.q_norm.weight"), vec![8], vec![1.0; 8]);
                w.insert_f32(format!("{p}self_attn.k_norm.weight"), vec![8], vec![1.0; 8]);
            }
            w.insert_f32(format!("{p}mlp.gate_proj.weight"), vec![inter, hidden], vec![0.02; inter * hidden]);
            w.insert_f32(format!("{p}mlp.up_proj.weight"), vec![inter, hidden], vec![0.02; inter * hidden]);
            w.insert_f32(format!("{p}mlp.down_proj.weight"), vec![hidden, inter], vec![0.02; hidden * inter]);
        }
        (cfg, w)
    }

    #[test]
    fn window_tokens_matches_three_stride_2_convs() {
        assert_eq!(post_cnn_length(100), 13);
        assert_eq!(window_tokens(800), 104);
        assert_eq!(window_tokens(150), 13 + post_cnn_length(50));
        assert_eq!(window_tokens(0), 0);
    }

    #[test]
    fn qwen_and_jais_audio_and_stateful_decoder_graphs_validate_without_cos_sin_or_split() {
        for jais in [false, true] {
            let (cfg, weights) = tiny_qwen_fixture(jais);
            let audio_ir = build_audio(&weights, &cfg).unwrap();
            let audio_info = validate_ir(&audio_ir).unwrap();
            assert_eq!(audio_info.parameters["mel"], vec![1, 16, 800]);
            assert_eq!(audio_info.parameters["valid"], vec![1]);
            assert!(audio_info.named_outputs.contains("audio"));
            assert_eq!(audio_info.results, 1);

            let head = jais.then_some("lm_head.weight");
            let dec_ir = build_decoder(&weights, &cfg.text_config, TEXT_PREFIX, head).unwrap();
            let dec_info = validate_ir(&dec_ir).unwrap();
            assert_eq!(dec_info.parameters["inputs_embeds"], vec![1, -1, 32]);
            assert_eq!(dec_info.parameters["attention_mask"], vec![1, -1]);
            assert_eq!(dec_info.parameters["position_ids"], vec![1, -1]);
            assert_eq!(dec_info.parameters["beam_idx"], vec![-1]);
            assert!(dec_info.named_outputs.contains("logits"));
            assert!(dec_info.named_outputs.contains("past_key_values.0.key"));
            assert!(dec_info.named_outputs.contains("past_key_values.1.value"));
            assert_eq!(dec_info.read_value_vars.len(), 4);
            assert_eq!(dec_info.assign_vars.len(), 4);
            assert_eq!(dec_info.op_counts.get("Cos").copied().unwrap_or(0), 0);
            assert_eq!(dec_info.op_counts.get("Sin").copied().unwrap_or(0), 0);
            assert_eq!(dec_info.op_counts.get("Split").copied().unwrap_or(0), 0);
            assert_eq!(dec_info.op_counts.get("Negative").copied().unwrap_or(0), 0);
        }
    }
}
