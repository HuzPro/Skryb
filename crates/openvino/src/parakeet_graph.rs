//! Parakeet FastConformer encoder IR v11 graph builder with int8 weights and static bucket specialization.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use crate::graph::{IrGraph, OutputPort, SerializedIr};
use crate::int8_weights::int8_rows;
use crate::runtime::ElementType;
use crate::safetensors::WeightSource;
use crate::tdt::{DECODING_TENSORS, TdtTensors};
use crate::{OpenVinoError, Result};

pub const DEFAULT_WIDTH: usize = 1024;
pub const DEFAULT_HEADS: usize = 8;
pub const DEFAULT_LAYERS: usize = 24;
pub const DEFAULT_N_MELS: usize = 128;
pub const DEFAULT_CONV_CHANNELS: usize = 256;
pub const LONGEST_ENCODER_FRAMES: usize = 512;
const BATCH_NORM_EPS: f32 = 1e-5;

/// Architectural configuration of the Parakeet FastConformer encoder.
#[derive(Clone, Copy, Debug)]
pub struct ParakeetEncoderConfig {
    pub width: usize,
    pub heads: usize,
    pub layers: usize,
    pub n_mels: usize,
    pub conv_channels: usize,
    pub longest_positions: usize,
}

impl Default for ParakeetEncoderConfig {
    fn default() -> Self {
        Self {
            width: DEFAULT_WIDTH,
            heads: DEFAULT_HEADS,
            layers: DEFAULT_LAYERS,
            n_mels: DEFAULT_N_MELS,
            conv_channels: DEFAULT_CONV_CHANNELS,
            longest_positions: LONGEST_ENCODER_FRAMES,
        }
    }
}

/// Renames a transformers `ParakeetForTDT` weight key to nano-parakeet's name.
pub fn nano_parakeet_key(key: &str) -> String {
    const PREFIXES: &[(&str, &str)] = &[
        ("encoder.subsampling.layers.", "encoder.pre_encode.conv."),
        ("encoder.subsampling.linear.", "encoder.pre_encode.out."),
        ("encoder_projector.", "joint.enc."),
        ("decoder.decoder_projector.", "joint.pred."),
        ("decoder.embedding.", "decoder.embed."),
        ("joint.head.", "joint.joint_net.2."),
    ];
    for &(old, new) in PREFIXES {
        if let Some(rest) = key.strip_prefix(old) {
            return format!("{new}{rest}");
        }
    }
    if key.starts_with("encoder.layers.") {
        return key
            .split('.')
            .map(|seg| match seg {
                "norm" => "batch_norm",
                "q_proj" => "linear_q",
                "k_proj" => "linear_k",
                "v_proj" => "linear_v",
                "o_proj" => "linear_out",
                "relative_k_proj" => "linear_pos",
                "bias_u" => "pos_bias_u",
                "bias_v" => "pos_bias_v",
                other => other,
            })
            .collect::<Vec<_>>()
            .join(".");
    }
    key.to_owned()
}

/// Extracts the 15 TDT prediction-net and joint tensors under nano-parakeet's names.
pub fn extract_decoder_tensors(weights: &dyn WeightSource) -> Result<TdtTensors> {
    let mut mapped: BTreeMap<String, String> = BTreeMap::new();
    for raw in weights.tensor_names() {
        mapped.insert(nano_parakeet_key(&raw), raw);
    }
    let mut out = BTreeMap::new();
    for &name in DECODING_TENSORS {
        let src = mapped
            .get(name)
            .ok_or_else(|| OpenVinoError::damaged_model(format!("Missing Parakeet decoder tensor {name}")))?;
        out.insert(name.to_owned(), weights.tensor_f32(src)?);
    }
    Ok(TdtTensors { tensors: out })
}

/// Canonical path for a static per-length Parakeet IR beside `ir_path` (e.g. `parakeet-encoder-1024.xml`).
pub fn static_bucket_path(ir_path: &Path, frames: usize) -> PathBuf {
    let stem = ir_path.file_stem().and_then(|s| s.to_str()).unwrap_or("parakeet-encoder");
    ir_path.with_file_name(format!("{stem}-{frames}.xml"))
}

/// Builds the Parakeet FastConformer encoder IR v11 graph.
///
/// When `fixed_frames` is `Some(frames)`, specializes all length-derived shapes and position slices
/// statically (eliminating `ShapeOf` and `Range`) while preserving int8 weight compression.
/// When `None`, emits a dynamic-length graph suitable for OpenVINO CPU.
pub fn build_encoder(
    weights: &dyn WeightSource,
    cfg: ParakeetEncoderConfig,
    fixed_frames: Option<usize>,
) -> Result<SerializedIr> {
    let head_width = cfg.width / cfg.heads;
    let mut g = IrGraph::new("parakeet-encoder");

    let t_dim = fixed_frames.map(|f| f as i64).unwrap_or(-1);
    let features = g.parameter(&[1, cfg.n_mels as i64, t_dim], ElementType::F32, "features");
    let length = g.parameter(&[1], ElementType::I64, "length");

    let transposed = g.transpose(features, &[0, 2, 1]);
    let mut x = g.unsqueeze(transposed, &[1]);
    let mut n = length;
    let mut stage_frames = fixed_frames;
    let mut kept = length;

    let stem = "encoder.subsampling.layers.";
    let stages: &[(Option<usize>, usize)] = &[(None, 0), (Some(2), 3), (Some(5), 6)];
    for &(depthwise, pointwise) in stages {
        if let Some(dw) = depthwise {
            x = add_conv(&mut g, weights, x, &format!("{stem}{dw}"), 2, 1, true)?;
            x = add_conv_bias_4d(&mut g, weights, x, &format!("{stem}{dw}"))?;
            x = add_conv(&mut g, weights, x, &format!("{stem}{pointwise}"), 1, 0, false)?;
            x = add_conv_bias_4d(&mut g, weights, x, &format!("{stem}{pointwise}"))?;
        } else {
            x = add_conv(&mut g, weights, x, &format!("{stem}{pointwise}"), 2, 1, false)?;
            x = add_conv_bias_4d(&mut g, weights, x, &format!("{stem}{pointwise}"))?;
        }
        n = halved_i64(&mut g, n);
        if let Some(f) = stage_frames {
            let next_f = (f - 1) / 2 + 1;
            stage_frames = Some(next_f);
            let idxs: Vec<i64> = (0..next_f as i64).collect();
            let counting = g.constant_i64(&[next_f], &idxs);
            kept = g.less(counting, n);
        } else {
            let shape_x = g.shape_of(x);
            let idx2 = g.scalar_i64(2);
            let cur_frames = g.gather(shape_x, idx2, 0);
            let zero = g.scalar_i64(0);
            let one = g.scalar_i64(1);
            let counting = g.range(zero, cur_frames, one, ElementType::I64);
            kept = g.less(counting, n);
        }
        let act = g.relu(x);
        let kept_f32 = g.convert(kept, ElementType::F32);
        let kept_4d = g.reshape_static(kept_f32, &[1, 1, -1, 1], false);
        x = g.multiply(act, kept_4d);
    }

    let sub_t = g.transpose(x, &[0, 2, 1, 3]);
    let sub_flat = g.reshape_static(sub_t, &[1, -1, (cfg.conv_channels * cfg.n_mels / 8) as i64], false);
    let sub_lin = g.int8_linear(sub_flat, weights, "encoder.subsampling.linear.weight")?;
    let (lin_b, lin_bs) = weights.tensor_f32("encoder.subsampling.linear.bias")?;
    let lin_b_node = g.constant_f32(&lin_bs, &lin_b);
    x = g.add(sub_lin, lin_b_node);

    let full_positions = positions_table(cfg.longest_positions, cfg.width);
    let places = if let Some(enc_frames) = stage_frames {
        let first = cfg.longest_positions.saturating_sub(enc_frames);
        let last = (cfg.longest_positions - 1 + enc_frames).min(2 * cfg.longest_positions - 1);
        let slice_len = last - first;
        let sliced = &full_positions[first * cfg.width..last * cfg.width];
        g.constant_f32(&[1, slice_len, cfg.width], sliced)
    } else {
        let shape_x = g.shape_of(x);
        let idx1 = g.vec_i64(&[1]);
        let frames_vec = g.gather(shape_x, idx1, 0);
        let longest_v = g.vec_i64(&[cfg.longest_positions as i64]);
        let longest_m1 = g.vec_i64(&[(cfg.longest_positions - 1) as i64]);
        let first = g.subtract(longest_v, frames_vec);
        let last = g.add(longest_m1, frames_vec);
        let step = g.vec_i64(&[1]);
        let axis = g.vec_i64(&[1]);
        let pos_const = g.constant_f32(&[1, 2 * cfg.longest_positions - 1, cfg.width], &full_positions);
        g.slice(pos_const, first, last, step, axis, vec![1, -1, cfg.width as i64])
    };

    let frames_vec_opt = if stage_frames.is_some() {
        None
    } else {
        let shape_x = g.shape_of(x);
        let idx1 = g.vec_i64(&[1]);
        Some(g.gather(shape_x, idx1, 0))
    };

    let kept_f32 = g.convert(kept, ElementType::F32);
    let keep = g.reshape_static(kept_f32, &[1, -1, 1], false);
    let heard = g.reshape_static(kept, &[1, 1, 1, -1], false);
    let minus_inf = g.scalar_f32(f32::NEG_INFINITY);
    let root = g.scalar_f32((head_width as f32).sqrt());
    let half_scale = g.scalar_f32(0.5);

    for layer in 0..cfg.layers {
        let p = format!("encoder.layers.{layer}.");
        // Feed-forward 1 (Macaron half-step)
        let ff1_in = g.layer_norm(x, weights, &format!("{p}norm_feed_forward1"))?;
        let ff1_out = feed_forward(&mut g, weights, ff1_in, &format!("{p}feed_forward1."), half_scale)?;
        x = g.add(x, ff1_out);

        // Multi-head self-attention with Transformer-XL relative positions
        let att_in = g.layer_norm(x, weights, &format!("{p}norm_self_att"))?;
        let att_out = attention(
            &mut g,
            weights,
            att_in,
            places,
            heard,
            minus_inf,
            root,
            &format!("{p}self_attn."),
            cfg,
            stage_frames,
            frames_vec_opt,
        )?;
        x = g.add(x, att_out);

        // Conformer convolution module with padding zero-mask and fused BatchNorm
        let conv_norm = g.layer_norm(x, weights, &format!("{p}norm_conv"))?;
        let conv_masked = g.multiply(conv_norm, keep);
        let conv_out = conformer_conv(&mut g, weights, conv_masked, &format!("{p}conv."))?;
        x = g.add(x, conv_out);

        // Feed-forward 2 (Macaron half-step)
        let ff2_in = g.layer_norm(x, weights, &format!("{p}norm_feed_forward2"))?;
        let ff2_out = feed_forward(&mut g, weights, ff2_in, &format!("{p}feed_forward2."), half_scale)?;
        x = g.add(x, ff2_out);

        x = g.layer_norm(x, weights, &format!("{p}norm_out"))?;
    }

    g.set_tensor_name(x, "encoded");
    g.set_tensor_name(n, "encoded_length");
    g.result(x);
    g.result(n);
    Ok(g.serialize())
}

fn halved_i64(g: &mut IrGraph, n: OutputPort) -> OutputPort {
    let one = g.scalar_i64(1);
    let two = g.scalar_i64(2);
    let sub = g.subtract(n, one);
    let div = g.divide(sub, two);
    g.add(div, one)
}

fn add_conv(
    g: &mut IrGraph,
    weights: &dyn WeightSource,
    x: OutputPort,
    name: &str,
    stride: usize,
    pad: usize,
    depthwise: bool,
) -> Result<OutputPort> {
    let mut packed = weights.int8_rows(&format!("{name}.weight"))?;
    let spatial = packed.shape.len().saturating_sub(2);
    let strides = vec![stride; spatial];
    let pads = vec![pad; spatial];
    let dilations = vec![1; spatial];
    if depthwise {
        packed.shape.insert(1, 1);
        packed.scale_shape.insert(1, 1);
        let w = g.int8_dequant(&packed);
        Ok(g.group_convolution(x, w, &strides, &pads, &pads, &dilations))
    } else {
        let w = g.int8_dequant(&packed);
        Ok(g.convolution(x, w, &strides, &pads, &pads, &dilations))
    }
}

fn add_conv_bias_4d(g: &mut IrGraph, weights: &dyn WeightSource, x: OutputPort, name: &str) -> Result<OutputPort> {
    let (b_data, _) = weights.tensor_f32(&format!("{name}.bias"))?;
    let b = g.constant_f32(&[1, b_data.len(), 1, 1], &b_data);
    Ok(g.add(x, b))
}

fn split_heads(g: &mut IrGraph, t: OutputPort, heads: usize, head_width: usize) -> OutputPort {
    let reshaped = g.reshape_static(t, &[1, -1, heads as i64, head_width as i64], false);
    g.transpose(reshaped, &[0, 2, 1, 3])
}

#[allow(clippy::too_many_arguments)]
fn attention(
    g: &mut IrGraph,
    weights: &dyn WeightSource,
    x: OutputPort,
    places: OutputPort,
    heard: OutputPort,
    minus_inf: OutputPort,
    root: OutputPort,
    p: &str,
    cfg: ParakeetEncoderConfig,
    static_frames: Option<usize>,
    frames_vec: Option<OutputPort>,
) -> Result<OutputPort> {
    let head_width = cfg.width / cfg.heads;
    let q_lin = g.int8_linear(x, weights, &format!("{p}q_proj.weight"))?;
    let k_lin = g.int8_linear(x, weights, &format!("{p}k_proj.weight"))?;
    let v_lin = g.int8_linear(x, weights, &format!("{p}v_proj.weight"))?;
    let q = split_heads(g, q_lin, cfg.heads, head_width);
    let k = split_heads(g, k_lin, cfg.heads, head_width);
    let v = split_heads(g, v_lin, cfg.heads, head_width);

    let pos_lin = g.int8_linear(places, weights, &format!("{p}relative_k_proj.weight"))?;
    let where_k = split_heads(g, pos_lin, cfg.heads, head_width);

    let (u_data, _) = weights.tensor_f32(&format!("{p}bias_u"))?;
    let (w_data, _) = weights.tensor_f32(&format!("{p}bias_v"))?;
    let u = g.constant_f32(&[1, cfg.heads, 1, head_width], &u_data);
    let w = g.constant_f32(&[1, cfg.heads, 1, head_width], &w_data);

    let qu = g.add(q, u);
    let qw = g.add(q, w);
    let content = g.matmul(qu, k, false, true);
    let distance_raw = g.matmul(qw, where_k, false, true);

    // Transformer-XL relative shift: pad 1 on left of last axis, reshape, drop row 0, reshape back, take first T.
    let padded = g.pad_constant(distance_raw, &[0, 0, 0, 1], &[0, 0, 0, 0], 0.0);
    let distance = if let Some(t_len) = static_frames {
        let t = t_len as i64;
        let reshaped1 = g.reshape_static(padded, &[1, cfg.heads as i64, 2 * t, t], false);
        let rows = g.slice_axis_const(reshaped1, 1, i64::MAX, 1, 2);
        let shifted = g.reshape_static(rows, &[1, cfg.heads as i64, t, 2 * t - 1], false);
        g.slice_axis_const(shifted, 0, t, 1, 3)
    } else {
        let fvec = frames_vec.unwrap();
        let prefix = g.vec_i64(&[1, cfg.heads as i64, -1]);
        let span = g.concat(&[prefix, fvec], 0);
        let reshaped1 = g.reshape_dynamic(padded, span, false, vec![1, cfg.heads as i64, -1, -1]);
        let rows = g.slice_axis_const(reshaped1, 1, i64::MAX, 1, 2);
        let two = g.vec_i64(&[2]);
        let one = g.vec_i64(&[1]);
        let doubled = g.multiply(fvec, two);
        let width_vec = g.subtract(doubled, one);
        let pref2 = g.vec_i64(&[1, cfg.heads as i64]);
        let shape2 = g.concat(&[pref2, fvec, width_vec], 0);
        let shifted = g.reshape_dynamic(rows, shape2, false, vec![1, cfg.heads as i64, -1, -1]);
        let zero = g.vec_i64(&[0]);
        let step = g.vec_i64(&[1]);
        let axis = g.vec_i64(&[3]);
        g.slice(shifted, zero, fvec, step, axis, vec![1, cfg.heads as i64, -1, -1])
    };

    let summed = g.add(content, distance);
    let scaled = g.divide(summed, root);
    let scores = g.select(heard, scaled, minus_inf);
    let probs = g.softmax(scores, 3);
    let mixed = g.matmul(probs, v, false, false);
    let merged_t = g.transpose(mixed, &[0, 2, 1, 3]);
    let merged = g.reshape_static(merged_t, &[1, -1, cfg.width as i64], false);
    g.int8_linear(merged, weights, &format!("{p}o_proj.weight"))
}

fn conformer_conv(g: &mut IrGraph, weights: &dyn WeightSource, x: OutputPort, p: &str) -> Result<OutputPort> {
    let xt = g.transpose(x, &[0, 2, 1]);
    let pw1 = add_conv(g, weights, xt, &format!("{p}pointwise_conv1"), 1, 0, false)?;
    let parts = g.split(pw1, 1, 2);
    let gate_sig = g.sigmoid(parts[1]);
    let gated = g.multiply(parts[0], gate_sig);

    let (bn_w, _) = weights.tensor_f32(&format!("{p}norm.weight"))?;
    let (bn_b, _) = weights.tensor_f32(&format!("{p}norm.bias"))?;
    let (bn_mean, _) = weights.tensor_f32(&format!("{p}norm.running_mean"))?;
    let (bn_var, _) = weights.tensor_f32(&format!("{p}norm.running_var"))?;
    let (dw_w, dw_shape) = weights.tensor_f32(&format!("{p}depthwise_conv.weight"))?;
    let channels = dw_shape[0];
    let kernel = *dw_shape.last().ok_or_else(|| OpenVinoError::damaged_model("Invalid depthwise_conv.weight"))?;
    let inner = dw_w.len() / channels;

    let mut fused_w = Vec::with_capacity(dw_w.len());
    let mut shift = Vec::with_capacity(channels);
    for c in 0..channels {
        let gain = bn_w[c] / (bn_var[c] + BATCH_NORM_EPS).sqrt();
        shift.push(bn_b[c] - bn_mean[c] * gain);
        for k in 0..inner {
            fused_w.push(dw_w[c * inner + k] * gain);
        }
    }
    let mut packed_dw = int8_rows(&fused_w, &dw_shape)?;
    packed_dw.shape.insert(1, 1);
    packed_dw.scale_shape.insert(1, 1);
    let dw_node = g.int8_dequant(&packed_dw);
    let pad = kernel / 2;
    let dw_out = g.group_convolution(gated, dw_node, &[1], &[pad], &[pad], &[1]);
    let shift_node = g.constant_f32(&[1, channels, 1], &shift);
    let shifted = g.add(dw_out, shift_node);
    let act = g.swish(shifted);
    let pw2 = add_conv(g, weights, act, &format!("{p}pointwise_conv2"), 1, 0, false)?;
    Ok(g.transpose(pw2, &[0, 2, 1]))
}

fn feed_forward(
    g: &mut IrGraph,
    weights: &dyn WeightSource,
    x: OutputPort,
    p: &str,
    half_scale: OutputPort,
) -> Result<OutputPort> {
    let l1 = g.int8_linear(x, weights, &format!("{p}linear1.weight"))?;
    let act = g.swish(l1);
    let l2 = g.int8_linear(act, weights, &format!("{p}linear2.weight"))?;
    Ok(g.multiply(l2, half_scale))
}

/// Sine and cosine relative position table `[1, 2 * longest - 1, width]` matching NeMo.
pub fn positions_table(longest: usize, width: usize) -> Vec<f32> {
    let rows = 2 * longest - 1;
    let half = width / 2;
    let rates: Vec<f32> = (0..half).map(|i| ((2 * i) as f32 * -(10_000.0_f32.ln() / width as f32)).exp()).collect();
    let mut table = vec![0.0_f32; rows * width];
    for r in 0..rows {
        let dist = (longest as isize - 1 - r as isize) as f32;
        for (i, &rate) in rates.iter().enumerate() {
            let angle = dist * rate;
            table[r * width + 2 * i] = angle.sin();
            table[r * width + 2 * i + 1] = angle.cos();
        }
    }
    table
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::validate_ir;
    use crate::safetensors::MemoryWeights;

    fn tiny_parakeet_weights(cfg: ParakeetEncoderConfig) -> MemoryWeights {
        let mut w = MemoryWeights::new();
        let c = cfg.conv_channels;
        let d = cfg.width;
        let ff = d * 2;
        w.insert_f32("encoder.subsampling.layers.0.weight", vec![c, 1, 3, 3], vec![0.05; c * 9]);
        w.insert_f32("encoder.subsampling.layers.0.bias", vec![c], vec![0.0; c]);
        for &(dw, pw) in &[(2, 3), (5, 6)] {
            w.insert_f32(format!("encoder.subsampling.layers.{dw}.weight"), vec![c, 1, 3, 3], vec![0.05; c * 9]);
            w.insert_f32(format!("encoder.subsampling.layers.{dw}.bias"), vec![c], vec![0.0; c]);
            w.insert_f32(format!("encoder.subsampling.layers.{pw}.weight"), vec![c, c, 1, 1], vec![0.02; c * c]);
            w.insert_f32(format!("encoder.subsampling.layers.{pw}.bias"), vec![c], vec![0.0; c]);
        }
        let flat = c * cfg.n_mels / 8;
        w.insert_f32("encoder.subsampling.linear.weight", vec![d, flat], vec![0.01; d * flat]);
        w.insert_f32("encoder.subsampling.linear.bias", vec![d], vec![0.0; d]);

        let p = "encoder.layers.0.";
        for ln in ["norm_feed_forward1", "norm_self_att", "norm_conv", "norm_feed_forward2", "norm_out"] {
            w.insert_f32(format!("{p}{ln}.weight"), vec![d], vec![1.0; d]);
            w.insert_f32(format!("{p}{ln}.bias"), vec![d], vec![0.0; d]);
        }
        for ff_name in ["feed_forward1", "feed_forward2"] {
            w.insert_f32(format!("{p}{ff_name}.linear1.weight"), vec![ff, d], vec![0.02; ff * d]);
            w.insert_f32(format!("{p}{ff_name}.linear2.weight"), vec![d, ff], vec![0.02; d * ff]);
        }
        for proj in ["q_proj", "k_proj", "v_proj", "o_proj", "relative_k_proj"] {
            w.insert_f32(format!("{p}self_attn.{proj}.weight"), vec![d, d], vec![0.02; d * d]);
        }
        w.insert_f32(format!("{p}self_attn.bias_u"), vec![cfg.heads, d / cfg.heads], vec![0.0; d]);
        w.insert_f32(format!("{p}self_attn.bias_v"), vec![cfg.heads, d / cfg.heads], vec![0.0; d]);
        w.insert_f32(format!("{p}conv.pointwise_conv1.weight"), vec![2 * d, d, 1], vec![0.02; 2 * d * d]);
        w.insert_f32(format!("{p}conv.depthwise_conv.weight"), vec![d, 1, 9], vec![0.05; d * 9]);
        w.insert_f32(format!("{p}conv.pointwise_conv2.weight"), vec![d, d, 1], vec![0.02; d * d]);
        w.insert_f32(format!("{p}conv.norm.weight"), vec![d], vec![1.0; d]);
        w.insert_f32(format!("{p}conv.norm.bias"), vec![d], vec![0.0; d]);
        w.insert_f32(format!("{p}conv.norm.running_mean"), vec![d], vec![0.0; d]);
        w.insert_f32(format!("{p}conv.norm.running_var"), vec![d], vec![1.0; d]);
        w
    }

    #[test]
    fn parakeet_dynamic_and_static_bucket_graphs_validate_cleanly() {
        let cfg = ParakeetEncoderConfig {
            width: 32,
            heads: 4,
            layers: 1,
            n_mels: 16,
            conv_channels: 8,
            longest_positions: 256,
        };
        let weights = tiny_parakeet_weights(cfg);

        let dyn_ir = build_encoder(&weights, cfg, None).unwrap();
        let dyn_info = validate_ir(&dyn_ir).unwrap();
        assert_eq!(dyn_info.parameters["features"], vec![1, 16, -1]);
        assert_eq!(dyn_info.parameters["length"], vec![1]);
        assert_eq!(dyn_info.results, 2);
        assert!(dyn_info.op_counts.get("ShapeOf").copied().unwrap_or(0) > 0);
        assert!(dyn_info.int8_constants >= 12);

        for bucket in [512, 1024, 2048] {
            let static_ir = build_encoder(&weights, cfg, Some(bucket)).unwrap();
            let info = validate_ir(&static_ir).unwrap();
            assert_eq!(info.parameters["features"], vec![1, 16, bucket as i64]);
            assert_eq!(info.op_counts.get("ShapeOf").copied().unwrap_or(0), 0);
            assert_eq!(info.op_counts.get("Range").copied().unwrap_or(0), 0);
            assert_eq!(info.int8_constants, info.disabled_cf_converts);
        }
    }

    #[test]
    fn nano_parakeet_key_remaps_hf_names() {
        assert_eq!(nano_parakeet_key("encoder.subsampling.layers.0.weight"), "encoder.pre_encode.conv.0.weight");
        assert_eq!(
            nano_parakeet_key("encoder.layers.3.self_attn.relative_k_proj.weight"),
            "encoder.layers.3.self_attn.linear_pos.weight"
        );
        assert_eq!(nano_parakeet_key("encoder.layers.3.conv.norm.weight"), "encoder.layers.3.conv.batch_norm.weight");
        assert_eq!(nano_parakeet_key("encoder.layers.3.norm_conv.weight"), "encoder.layers.3.norm_conv.weight");
        assert_eq!(nano_parakeet_key("joint.head.bias"), "joint.joint_net.2.bias");
    }
}
