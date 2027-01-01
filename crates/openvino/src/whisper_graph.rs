//! Whisper large-v3 / turbo OpenVINO IR v11 encoder and stateful int8 decoder graph builders.

use std::path::Path;

use serde::Deserialize;

use crate::graph::{IrGraph, OutputPort, SerializedIr};
use crate::runtime::ElementType;
use crate::safetensors::{Safetensors, WeightSource};
use crate::{OpenVinoError, Result};

pub const ENCODER_FILENAME: &str = "whisper-encoder.xml";
pub const DECODER_FILENAME: &str = "whisper-decoder.xml";
pub const EMBEDDING: &str = "model.decoder.embed_tokens.weight";
pub const WINDOW_FRAMES: usize = 3000;

const ENCODER_PREFIX: &str = "model.encoder.";
const DECODER_PREFIX: &str = "model.decoder.";

#[derive(Clone, Debug, Deserialize)]
pub struct WhisperConfig {
    pub num_mel_bins: usize,
    pub d_model: usize,
    pub encoder_layers: usize,
    pub decoder_layers: usize,
    pub encoder_attention_heads: usize,
    pub decoder_attention_heads: usize,
    pub vocab_size: usize,
    pub eos_token_id: i32,
    pub max_target_positions: usize,
}

/// Builds and writes both Whisper encoder and stateful decoder IR v11 graphs for `snapshot`.
pub fn build_graphs(snapshot: &Path, target: &Path) -> Result<()> {
    let config: WhisperConfig = serde_json::from_str(&std::fs::read_to_string(snapshot.join("config.json"))?)?;
    let weights = Safetensors::open(&snapshot.join("model.safetensors"))?;
    std::fs::create_dir_all(target)?;
    build_encoder(&weights, &config)?.write_to(&target.join(ENCODER_FILENAME))?;
    build_decoder(&weights, &config, true)?.write_to(&target.join(DECODER_FILENAME))?;
    Ok(())
}

/// Builds the 30-second Whisper encoder IR v11 graph outputting pre-projected `cross_k.{i}` and `cross_v.{i}`.
pub fn build_encoder(weights: &dyn WeightSource, config: &WhisperConfig) -> Result<SerializedIr> {
    let width = config.d_model;
    let heads = config.encoder_attention_heads;
    if heads == 0 || !width.is_multiple_of(heads) {
        return Err(OpenVinoError::graph("Invalid Whisper encoder d_model / attention_heads"));
    }
    let head_dim = width / heads;

    let mut g = IrGraph::new("whisper-encoder");
    let mel = g.parameter(&[1, config.num_mel_bins as i64, WINDOW_FRAMES as i64], ElementType::F32, "mel");
    let mut x = mel;

    for (conv, stride) in [("conv1", 1_usize), ("conv2", 2_usize)] {
        let (w_data, w_shape) = weights.tensor_f32(&format!("{ENCODER_PREFIX}{conv}.weight"))?;
        let (b_data, _) = weights.tensor_f32(&format!("{ENCODER_PREFIX}{conv}.bias"))?;
        let w_f16 = g.constant_f16_from_f32(&w_shape, &w_data);
        let w_node = g.convert(w_f16, ElementType::F32);
        let b_f16 = g.constant_f16_from_f32(&[1, b_data.len(), 1], &b_data);
        let b_node = g.convert(b_f16, ElementType::F32);
        let conv_out = g.convolution(x, w_node, &[stride], &[1], &[1], &[1]);
        let biased = g.add(conv_out, b_node);
        x = g.gelu_erf(biased);
    }

    let xt = g.transpose(x, &[0, 2, 1]);
    let (pos_data, pos_shape) = weights.tensor_f32(&format!("{ENCODER_PREFIX}embed_positions.weight"))?;
    let pos_f16 = g.constant_f16_from_f32(&pos_shape, &pos_data);
    let pos_node = g.convert(pos_f16, ElementType::F32);
    x = g.add(xt, pos_node);

    for i in 0..config.encoder_layers {
        let p = format!("{ENCODER_PREFIX}layers.{i}.");
        let h = g.layer_norm(x, weights, &format!("{p}self_attn_layer_norm"))?;
        let q_lin = g.dense(h, weights, &format!("{p}self_attn.q_proj"), true, true)?;
        let k_lin = g.dense(h, weights, &format!("{p}self_attn.k_proj"), false, true)?;
        let v_lin = g.dense(h, weights, &format!("{p}self_attn.v_proj"), true, true)?;
        let q = attention_heads(&mut g, q_lin, heads, head_dim);
        let k = attention_heads(&mut g, k_lin, heads, head_dim);
        let v = attention_heads(&mut g, v_lin, heads, head_dim);
        let attn = g.scaled_dot_product_attention(q, k, v, None, false);
        let merged = merged_heads(&mut g, attn, width);
        let o_proj = g.dense(merged, weights, &format!("{p}self_attn.out_proj"), true, true)?;
        x = g.add(x, o_proj);

        let h2 = g.layer_norm(x, weights, &format!("{p}final_layer_norm"))?;
        let fc1 = g.dense(h2, weights, &format!("{p}fc1"), true, true)?;
        let act = g.gelu_erf(fc1);
        let fc2 = g.dense(act, weights, &format!("{p}fc2"), true, true)?;
        x = g.add(x, fc2);
    }

    x = g.layer_norm(x, weights, &format!("{ENCODER_PREFIX}layer_norm"))?;

    let dec_heads = config.decoder_attention_heads;
    let dec_head_dim = width / dec_heads;
    for i in 0..config.decoder_layers {
        let p = format!("{DECODER_PREFIX}layers.{i}.encoder_attn.");
        for (kind, bias) in [("k", false), ("v", true)] {
            let proj = g.dense(x, weights, &format!("{p}{kind}_proj"), bias, true)?;
            let out = attention_heads(&mut g, proj, dec_heads, dec_head_dim);
            g.set_tensor_name(out, format!("cross_{kind}.{i}"));
            g.result(out);
        }
    }
    Ok(g.serialize())
}

/// Builds the stateful int8 Whisper decoder IR v11 graph (`whisper-decoder`).
///
/// When `score_last_row` is true, slices the final token row before the vocabulary head (avoiding redundant work on prompts).
pub fn build_decoder(weights: &dyn WeightSource, config: &WhisperConfig, score_last_row: bool) -> Result<SerializedIr> {
    let width = config.d_model;
    let heads = config.decoder_attention_heads;
    let layers = config.decoder_layers;
    if heads == 0 || !width.is_multiple_of(heads) {
        return Err(OpenVinoError::graph("Invalid Whisper decoder d_model / attention_heads"));
    }
    let head_dim = width / heads;

    let mut g = IrGraph::new("whisper-decoder");
    let embeds = g.parameter(&[1, -1, width as i64], ElementType::F32, "inputs_embeds");
    let positions = g.parameter(&[1, -1], ElementType::I64, "position_ids");
    let mut cross = Vec::with_capacity(layers);
    for i in 0..layers {
        let ck = g.parameter(&[1, heads as i64, -1, head_dim as i64], ElementType::F32, &format!("cross_k.{i}"));
        let cv = g.parameter(&[1, heads as i64, -1, head_dim as i64], ElementType::F32, &format!("cross_v.{i}"));
        cross.push((ck, cv));
    }

    let (pos_w, pos_s) = weights.tensor_f32(&format!("{DECODER_PREFIX}embed_positions.weight"))?;
    let pos_const = g.constant_f32(&pos_s, &pos_w);
    let pos_emb = g.gather(pos_const, positions, 0);
    let mut x = g.add(embeds, pos_emb);

    let zero_f32 = g.scalar_f32(0.0);
    let empty_shape = g.vec_i64(&[1, heads as i64, 0, head_dim as i64]);
    let emb_shape = g.shape_of(embeds);
    let idx1 = g.vec_i64(&[1]);
    let idx2 = g.vec_i64(&[2]);
    let length = g.gather(emb_shape, idx1, 0);
    let zero_i64 = g.scalar_i64(0);
    let one_i64 = g.scalar_i64(1);

    let mut keys_at: Option<OutputPort> = None;

    for (i, &(cross_k, cross_v)) in cross.iter().enumerate() {
        let p = format!("{DECODER_PREFIX}layers.{i}.");
        let h = g.layer_norm(x, weights, &format!("{p}self_attn_layer_norm"))?;
        let q_lin = int8_linear_opt_bias(&mut g, weights, h, &format!("{p}self_attn.q_proj"), true)?;
        let k_lin = int8_linear_opt_bias(&mut g, weights, h, &format!("{p}self_attn.k_proj"), false)?;
        let v_lin = int8_linear_opt_bias(&mut g, weights, h, &format!("{p}self_attn.v_proj"), true)?;
        let q = attention_heads(&mut g, q_lin, heads, head_dim);
        let k_new = attention_heads(&mut g, k_lin, heads, head_dim);
        let v_new = attention_heads(&mut g, v_lin, heads, head_dim);

        let k_var = format!("self.{i}.key");
        let k_init = g.broadcast(zero_f32, empty_shape, "numpy", vec![1, heads as i64, 0, head_dim as i64]);
        let k_rv = g.read_value(k_init, &k_var, ElementType::F32, &[1, heads as i64, -1, head_dim as i64], None);
        let k = g.concat(&[k_rv, k_new], 2);
        g.assign(k, &k_var);

        let v_var = format!("self.{i}.value");
        let v_init = g.broadcast(zero_f32, empty_shape, "numpy", vec![1, heads as i64, 0, head_dim as i64]);
        let v_rv = g.read_value(v_init, &v_var, ElementType::F32, &[1, heads as i64, -1, head_dim as i64], None);
        let v = g.concat(&[v_rv, v_new], 2);
        g.assign(v, &v_var);

        let mask = match keys_at {
            Some(m) => m,
            None => {
                let k_shape = g.shape_of(k);
                let total_kv = g.gather(k_shape, idx2, 0);
                let past = g.subtract(total_kv, length);
                let len_s = g.squeeze(length, &[0]);
                let tot_s = g.squeeze(total_kv, &[0]);
                let q_r = g.range(zero_i64, len_s, one_i64, ElementType::I64);
                let k_r = g.range(zero_i64, tot_s, one_i64, ElementType::I64);
                let q_unsq = g.unsqueeze(q_r, &[1]);
                let q_at = g.add(q_unsq, past);
                let k_unsq = g.unsqueeze(k_r, &[0]);
                let m = g.less_equal(k_unsq, q_at);
                keys_at = Some(m);
                m
            }
        };

        let self_o = g.scaled_dot_product_attention(q, k, v, Some(mask), false);
        let self_merged = merged_heads(&mut g, self_o, width);
        let self_out = int8_linear_opt_bias(&mut g, weights, self_merged, &format!("{p}self_attn.out_proj"), true)?;
        x = g.add(x, self_out);

        let hc = g.layer_norm(x, weights, &format!("{p}encoder_attn_layer_norm"))?;
        let qc_lin = int8_linear_opt_bias(&mut g, weights, hc, &format!("{p}encoder_attn.q_proj"), true)?;
        let qc = attention_heads(&mut g, qc_lin, heads, head_dim);
        let cross_o = g.scaled_dot_product_attention(qc, cross_k, cross_v, None, false);
        let cross_merged = merged_heads(&mut g, cross_o, width);
        let cross_out =
            int8_linear_opt_bias(&mut g, weights, cross_merged, &format!("{p}encoder_attn.out_proj"), true)?;
        x = g.add(x, cross_out);

        let hf = g.layer_norm(x, weights, &format!("{p}final_layer_norm"))?;
        let fc1 = int8_linear_opt_bias(&mut g, weights, hf, &format!("{p}fc1"), true)?;
        let act = g.gelu_erf(fc1);
        let fc2 = int8_linear_opt_bias(&mut g, weights, act, &format!("{p}fc2"), true)?;
        x = g.add(x, fc2);
    }

    let final_ln = g.layer_norm(x, weights, &format!("{DECODER_PREFIX}layer_norm"))?;
    let head_in = if score_last_row { g.slice_axis_const(final_ln, -1, i64::MAX, 1, 1) } else { final_ln };
    let logits = g.int8_linear(head_in, weights, EMBEDDING)?;
    g.set_tensor_name(logits, "logits");
    g.result(logits);
    Ok(g.serialize())
}

fn attention_heads(g: &mut IrGraph, x: OutputPort, heads: usize, head_dim: usize) -> OutputPort {
    let r = g.reshape_static(x, &[1, -1, heads as i64, head_dim as i64], false);
    g.transpose(r, &[0, 2, 1, 3])
}

fn merged_heads(g: &mut IrGraph, x: OutputPort, width: usize) -> OutputPort {
    let t = g.transpose(x, &[0, 2, 1, 3]);
    g.reshape_static(t, &[1, -1, width as i64], false)
}

fn int8_linear_opt_bias(
    g: &mut IrGraph,
    weights: &dyn WeightSource,
    x: OutputPort,
    name: &str,
    bias: bool,
) -> Result<OutputPort> {
    let y = g.int8_linear(x, weights, &format!("{name}.weight"))?;
    if bias {
        let (b_data, b_shape) = weights.tensor_f32(&format!("{name}.bias"))?;
        let b = g.constant_f32(&b_shape, &b_data);
        Ok(g.add(y, b))
    } else {
        Ok(y)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::validate_ir;
    use crate::safetensors::MemoryWeights;

    fn tiny_whisper_fixture() -> (WhisperConfig, MemoryWeights) {
        let cfg = WhisperConfig {
            num_mel_bins: 16,
            d_model: 32,
            encoder_layers: 2,
            decoder_layers: 2,
            encoder_attention_heads: 4,
            decoder_attention_heads: 4,
            vocab_size: 64,
            eos_token_id: 63,
            max_target_positions: 64,
        };
        let d = cfg.d_model;
        let ff = 64;
        let mut w = MemoryWeights::new();
        w.insert_f32(
            format!("{ENCODER_PREFIX}conv1.weight"),
            vec![d, cfg.num_mel_bins, 3],
            vec![0.02; d * cfg.num_mel_bins * 3],
        );
        w.insert_f32(format!("{ENCODER_PREFIX}conv1.bias"), vec![d], vec![0.0; d]);
        w.insert_f32(format!("{ENCODER_PREFIX}conv2.weight"), vec![d, d, 3], vec![0.02; d * d * 3]);
        w.insert_f32(format!("{ENCODER_PREFIX}conv2.bias"), vec![d], vec![0.0; d]);
        w.insert_f32(format!("{ENCODER_PREFIX}embed_positions.weight"), vec![1500, d], vec![0.01; 1500 * d]);
        w.insert_f32(format!("{ENCODER_PREFIX}layer_norm.weight"), vec![d], vec![1.0; d]);
        w.insert_f32(format!("{ENCODER_PREFIX}layer_norm.bias"), vec![d], vec![0.0; d]);
        for i in 0..cfg.encoder_layers {
            let p = format!("{ENCODER_PREFIX}layers.{i}.");
            for ln in ["self_attn_layer_norm", "final_layer_norm"] {
                w.insert_f32(format!("{p}{ln}.weight"), vec![d], vec![1.0; d]);
                w.insert_f32(format!("{p}{ln}.bias"), vec![d], vec![0.0; d]);
            }
            for (proj, bias) in [("q_proj", true), ("k_proj", false), ("v_proj", true), ("out_proj", true)] {
                w.insert_f32(format!("{p}self_attn.{proj}.weight"), vec![d, d], vec![0.02; d * d]);
                if bias {
                    w.insert_f32(format!("{p}self_attn.{proj}.bias"), vec![d], vec![0.0; d]);
                }
            }
            w.insert_f32(format!("{p}fc1.weight"), vec![ff, d], vec![0.02; ff * d]);
            w.insert_f32(format!("{p}fc1.bias"), vec![ff], vec![0.0; ff]);
            w.insert_f32(format!("{p}fc2.weight"), vec![d, ff], vec![0.02; d * ff]);
            w.insert_f32(format!("{p}fc2.bias"), vec![d], vec![0.0; d]);
        }

        w.insert_f32(EMBEDDING, vec![cfg.vocab_size, d], vec![0.02; cfg.vocab_size * d]);
        w.insert_f32(
            format!("{DECODER_PREFIX}embed_positions.weight"),
            vec![cfg.max_target_positions, d],
            vec![0.01; cfg.max_target_positions * d],
        );
        w.insert_f32(format!("{DECODER_PREFIX}layer_norm.weight"), vec![d], vec![1.0; d]);
        w.insert_f32(format!("{DECODER_PREFIX}layer_norm.bias"), vec![d], vec![0.0; d]);
        for i in 0..cfg.decoder_layers {
            let p = format!("{DECODER_PREFIX}layers.{i}.");
            for ln in ["self_attn_layer_norm", "encoder_attn_layer_norm", "final_layer_norm"] {
                w.insert_f32(format!("{p}{ln}.weight"), vec![d], vec![1.0; d]);
                w.insert_f32(format!("{p}{ln}.bias"), vec![d], vec![0.0; d]);
            }
            for attn in ["self_attn", "encoder_attn"] {
                for (proj, bias) in [("q_proj", true), ("k_proj", false), ("v_proj", true), ("out_proj", true)] {
                    w.insert_f32(format!("{p}{attn}.{proj}.weight"), vec![d, d], vec![0.02; d * d]);
                    if bias {
                        w.insert_f32(format!("{p}{attn}.{proj}.bias"), vec![d], vec![0.0; d]);
                    }
                }
            }
            w.insert_f32(format!("{p}fc1.weight"), vec![ff, d], vec![0.02; ff * d]);
            w.insert_f32(format!("{p}fc1.bias"), vec![ff], vec![0.0; ff]);
            w.insert_f32(format!("{p}fc2.weight"), vec![d, ff], vec![0.02; d * ff]);
            w.insert_f32(format!("{p}fc2.bias"), vec![d], vec![0.0; d]);
        }
        (cfg, w)
    }

    #[test]
    fn whisper_encoder_and_stateful_decoder_graphs_validate_cleanly() {
        let (cfg, weights) = tiny_whisper_fixture();
        let enc_ir = build_encoder(&weights, &cfg).unwrap();
        let enc_info = validate_ir(&enc_ir).unwrap();
        assert_eq!(enc_info.parameters["mel"], vec![1, 16, 3000]);
        assert_eq!(enc_info.results, 4);
        assert!(enc_info.named_outputs.contains("cross_k.0"));
        assert!(enc_info.named_outputs.contains("cross_v.1"));

        let dec_ir = build_decoder(&weights, &cfg, true).unwrap();
        let dec_info = validate_ir(&dec_ir).unwrap();
        assert_eq!(dec_info.parameters["inputs_embeds"], vec![1, -1, 32]);
        assert_eq!(dec_info.parameters["position_ids"], vec![1, -1]);
        assert!(dec_info.parameters.contains_key("cross_k.0"));
        assert!(dec_info.parameters.contains_key("cross_v.1"));
        assert!(dec_info.named_outputs.contains("logits"));
        assert_eq!(dec_info.read_value_vars.len(), 4);
        assert_eq!(dec_info.assign_vars.len(), 4);
        assert_eq!(dec_info.op_counts.get("Slice").copied().unwrap_or(0), 1);
    }
}
