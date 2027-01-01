//! Packs a Cohere Transcribe 2.0 (or 2.0 Nano) snapshot into `PKCPU002` (`cohere.bin` 8-bit or `cohere-16.bin` 16-bit).
//!
//! Also provides group-64 int8 block packing shared with `cpu_qwen3_asr_pack` and `unpacked` for NPU/OpenVINO consumers.

use std::f64::consts::PI;
use std::fs;
use std::io::{Seek, Write};
use std::path::Path;

use rayon::prelude::*;
use serde_json::Value;

use crate::cpu_pack_file::{LoadError, PackView, PackWriter, rows_in_8_bits};
use crate::parakeet_mel::{BINS as MEL_BINS, N_MELS, hann_window_512, slaney_filterbank};
use crate::safetensors::{SafetensorsCheckpoint, f32_to_bf16};

pub const GROUP: usize = 64;
pub const BLOCK: usize = 64;
const ROWS_AT_ONCE: usize = 512;

const ROWS_HEARD: usize = 448;
const TOKENS: usize = 512;
const CHANNELS: usize = 256;
const HEAD: usize = 128;
const HALF_WINDOW: usize = 200;
const BINS: usize = 256;
const FFT: usize = 512;
const BATCH_NORM_EPS: f32 = 1e-5;
const FRONT: &str = "encoder.pre_encode.";
const DECODER: &str = "transf_decoder._decoder.";
const LOUDER: f32 = 64.0;

/// Quantizes a slice of `(rows x inputs)` f32 weights into group-64 int8 blocks `[blocks][ins/4][64][4]`,
/// negated group sums `[blocks][groups][64]` (i16), and per-output fp32 scales padded to a multiple of 64.
pub fn quantize_group64_chunk(weight: &[f32], rows: usize, inputs: usize) -> (Vec<i8>, Vec<i16>, Vec<f32>) {
    let (q_raw, scales_raw) = rows_in_8_bits(weight, rows, inputs);
    let outs_pad = rows.next_multiple_of(BLOCK);
    let ins_pad = inputs.next_multiple_of(GROUP);
    let blocks = outs_pad / BLOCK;
    let groups = ins_pad / GROUP;
    let steps = ins_pad / 4;

    let mut q_blocks = vec![0i8; blocks * steps * BLOCK * 4];
    let mut z_blocks = vec![0i16; blocks * groups * BLOCK];
    let mut scales = vec![0.0_f32; outs_pad];
    scales[..rows].copy_from_slice(&scales_raw);

    let q_block_stride = steps * BLOCK * 4;
    let z_block_stride = groups * BLOCK;
    let full_groups = inputs / GROUP;
    let full_steps = inputs / 4;

    let fill_block = |b: usize, qb: &mut [i8], zb: &mut [i16]| {
        let r_end = BLOCK.min(rows.saturating_sub(b * BLOCK));
        for r in 0..r_end {
            let src_row = b * BLOCK + r;
            let row = &q_raw[src_row * inputs..(src_row + 1) * inputs];
            for g in 0..full_groups {
                let mut sum: i32 = 0;
                for &v in &row[g * GROUP..(g + 1) * GROUP] {
                    sum += i32::from(v);
                }
                zb[g * BLOCK + r] = (-sum) as i16;
            }
            for g in full_groups..groups {
                let mut sum: i32 = 0;
                for j in 0..GROUP {
                    let col = g * GROUP + j;
                    if col < inputs {
                        sum += i32::from(row[col]);
                    }
                }
                zb[g * BLOCK + r] = (-sum) as i16;
            }
            for k4 in 0..full_steps {
                let dst_base = (k4 * BLOCK + r) * 4;
                qb[dst_base..dst_base + 4].copy_from_slice(&row[k4 * 4..k4 * 4 + 4]);
            }
            for k4 in full_steps..steps {
                let dst_base = (k4 * BLOCK + r) * 4;
                for j in 0..4 {
                    let col = k4 * 4 + j;
                    if col < inputs {
                        qb[dst_base + j] = row[col];
                    }
                }
            }
        }
    };

    if blocks >= 4 && rows * inputs >= 16_384 {
        crate::cpu_pack_file::pack_pool().install(|| {
            q_blocks
                .par_chunks_exact_mut(q_block_stride)
                .zip(z_blocks.par_chunks_exact_mut(z_block_stride))
                .enumerate()
                .for_each(|(b, (qb, zb))| fill_block(b, qb, zb));
        });
    } else {
        for b in 0..blocks {
            let qb = &mut q_blocks[b * q_block_stride..(b + 1) * q_block_stride];
            let zb = &mut z_blocks[b * z_block_stride..(b + 1) * z_block_stride];
            fill_block(b, qb, zb);
        }
    }

    (q_blocks, z_blocks, scales)
}

/// Writes a group-64 int8 linear layer (`<name>.q`, `<name>.z`, `<name>.s`, and optional `<name>.b`)
/// by streaming rows from `parts` (`(data, rows, cols)`), buffering across parts into full 64-row blocks
/// so non-final parts with `rows % 64 != 0` are never zero-padded mid-matrix.
pub fn write_group64_linear<W: Write + Seek>(
    name: &str,
    parts: &[(&[f32], usize, usize)],
    bias: Option<&[f32]>,
    out: &mut PackWriter<W>,
) -> std::result::Result<(), LoadError> {
    let cols = parts.first().map(|p| p.2).unwrap_or(0);
    if cols == 0 {
        return Err(LoadError::Corrupt(format!("{name}: empty linear matrix")));
    }
    let mut all_z: Vec<i16> = Vec::new();
    let mut all_s: Vec<f32> = Vec::new();
    let mut pending: Vec<f32> = Vec::new();
    out.begin(&format!("{name}.q"))?;
    for &(data, rows, part_cols) in parts {
        if part_cols != cols {
            return Err(LoadError::Corrupt(format!("{name}: mismatched column width {part_cols} vs {cols}")));
        }
        if rows.checked_mul(cols) != Some(data.len()) {
            return Err(LoadError::Corrupt(format!("{name}: part data length {} != {rows}x{cols}", data.len())));
        }
        let mut r = 0;
        while r < rows {
            let pending_rows = pending.len() / cols;
            let room = ROWS_AT_ONCE.saturating_sub(pending_rows).max(BLOCK);
            let take = room.min(rows - r);
            pending.extend_from_slice(&data[r * cols..(r + take) * cols]);
            r += take;

            let ready_rows = pending.len() / cols;
            if ready_rows >= ROWS_AT_ONCE {
                let flush_rows = (ready_rows / BLOCK) * BLOCK;
                let (q, z, s) = quantize_group64_chunk(&pending[..flush_rows * cols], flush_rows, cols);
                out.add_i8(&q)?;
                all_z.extend_from_slice(&z);
                all_s.extend_from_slice(&s);
                pending.drain(..flush_rows * cols);
            }
        }
    }
    if !pending.is_empty() {
        let tail_rows = pending.len() / cols;
        let (q, z, s) = quantize_group64_chunk(&pending, tail_rows, cols);
        out.add_i8(&q)?;
        all_z.extend_from_slice(&z);
        all_s.extend_from_slice(&s);
    }
    out.tensor_i16(&format!("{name}.z"), &all_z)?;
    out.tensor_f32(&format!("{name}.s"), &all_s)?;
    if let Some(bias) = bias {
        let padded_len = bias.len().next_multiple_of(BLOCK);
        let mut padded = vec![0.0_f32; padded_len];
        padded[..bias.len()].copy_from_slice(bias);
        out.tensor_f32(&format!("{name}.b"), &padded)?;
    }
    Ok(())
}

/// Interleaves two equal-sized matrices (`up`, `gate`) into 32-row halves per 64-row block for SwiGLU/GLU kernels.
pub fn interleave_halves(
    first: &[f32],
    second: &[f32],
    rows_each: usize,
    cols: usize,
) -> std::result::Result<Vec<f32>, LoadError> {
    let expected =
        rows_each.checked_mul(cols).ok_or_else(|| LoadError::Corrupt("interleave_halves size overflow".into()))?;
    if first.len() != expected || second.len() != expected {
        return Err(LoadError::Corrupt(format!(
            "interleave_halves length mismatch: got {}, {}, expected {expected}",
            first.len(),
            second.len()
        )));
    }
    let half_block = BLOCK / 2;
    if !rows_each.is_multiple_of(half_block) {
        return Err(LoadError::Corrupt(format!(
            "interleave_halves rows_each {rows_each} is not a multiple of {half_block}"
        )));
    }
    let blocks = rows_each / half_block;
    let mut out = Vec::with_capacity(2 * expected);
    for b in 0..blocks {
        let start = b * half_block * cols;
        let end = start + half_block * cols;
        out.extend_from_slice(&first[start..end]);
        out.extend_from_slice(&second[start..end]);
    }
    Ok(out)
}

/// Unpacked 8-bit group-64 matrix: row-major int8 weights, fp32 row scales, and optional fp32 bias.
pub struct UnpackedMatrix {
    pub weights: Vec<i8>,
    pub scales: Vec<f32>,
    pub bias: Option<Vec<f32>>,
}

/// Unpacks an 8-bit group-64 matrix back to row-major `(weights, scales, bias)` for OpenVINO/CPU inspection.
pub fn unpacked(
    view: &PackView,
    name: &str,
    inputs: usize,
    gated: bool,
) -> std::result::Result<UnpackedMatrix, LoadError> {
    let q_raw = view.read_i8(&format!("{name}.q"))?;
    let s_raw = view.read_f32(&format!("{name}.s"))?;
    let b_raw = if view.contains(&format!("{name}.b")) { Some(view.read_f32(&format!("{name}.b"))?) } else { None };

    let halves = if gated { 2 } else { 1 };
    let together = BLOCK / halves;
    let steps = inputs / 4;
    let block_stride = steps * BLOCK * 4;
    let blocks = q_raw.len() / block_stride;
    let total_rows = blocks * BLOCK;
    let mut rows = vec![0i8; total_rows * inputs];

    for h in 0..halves {
        for b in 0..blocks {
            for r in 0..together {
                let dst_row = (h * blocks + b) * together + r;
                let src_r = h * together + r;
                for k4 in 0..steps {
                    let src_base = ((b * steps + k4) * BLOCK + src_r) * 4;
                    rows[dst_row * inputs + k4 * 4..dst_row * inputs + k4 * 4 + 4]
                        .copy_from_slice(&q_raw[src_base..src_base + 4]);
                }
            }
        }
    }

    let reorder = |src: &[f32]| -> Vec<f32> {
        let mut out = vec![0.0_f32; total_rows];
        for h in 0..halves {
            for b in 0..blocks {
                for r in 0..together {
                    out[(h * blocks + b) * together + r] = src[b * BLOCK + h * together + r];
                }
            }
        }
        out
    };

    Ok(UnpackedMatrix { weights: rows, scales: reorder(&s_raw), bias: b_raw.map(|b| reorder(&b)) })
}

/// Packs a Cohere Transcribe 2.0 or 2.0 Nano snapshot into `PKCPU002` (`bits = 8` or `16`).
pub fn pack<W: Write + Seek>(snapshot: &Path, out: &mut PackWriter<W>, bits: u8) -> std::result::Result<(), LoadError> {
    assert!(bits == 8 || bits == 16, "Cohere pack supports 8 or 16 bits");
    let config_raw = fs::read_to_string(snapshot.join("config.json")).map_err(LoadError::from_io)?;
    let config: Value = serde_json::from_str(&config_raw).map_err(|e| LoadError::Corrupt(e.to_string()))?;
    let encoder = &config["encoder_config"];
    let decoder = &config["decoder_config"];

    let dec_layers = json_usize(decoder, "num_hidden_layers")?;
    let dec_hidden = json_usize(decoder, "hidden_size")?;
    let dec_heads = json_usize(decoder, "num_attention_heads")?;
    let dec_kv_heads = json_usize(decoder, "num_key_value_heads")?;
    let dec_inter = json_usize(decoder, "intermediate_size")?;
    let vocab_size = json_usize(decoder, "vocab_size")?;

    let enc_layers = json_usize(encoder, "num_hidden_layers")?;
    let width = json_usize(encoder, "hidden_size")?;
    let enc_heads = json_usize(encoder, "num_attention_heads")?;
    let enc_inter = json_usize(encoder, "intermediate_size")?;
    let enc_eps = encoder["rms_norm_eps"].as_f64().ok_or_else(|| LoadError::Corrupt("missing rms_norm_eps".into()))?;

    let enc_theta = encoder["rope_parameters"]["rope_theta"]
        .as_f64()
        .ok_or_else(|| LoadError::Corrupt("missing encoder rope_theta".into()))?;
    let dec_theta = decoder["rope_parameters"]["rope_theta"]
        .as_f64()
        .ok_or_else(|| LoadError::Corrupt("missing decoder rope_theta".into()))?;

    let ckpt = SafetensorsCheckpoint::open_snapshot(snapshot).map_err(|e| LoadError::Corrupt(e.to_string()))?;

    let eps_scaled = (LOUDER * LOUDER * enc_eps as f32).to_bits() as i32;
    let cfg_ints = [
        dec_layers as i32,
        dec_hidden as i32,
        dec_heads as i32,
        dec_kv_heads as i32,
        dec_inter as i32,
        vocab_size as i32,
        enc_layers as i32,
        width as i32,
        enc_heads as i32,
        enc_inter as i32,
        eps_scaled,
    ];
    out.tensor_i32("config", &cfg_ints)?;
    out.tensor_f32("thetas", &[enc_theta as f32, dec_theta as f32])?;
    let vocab_bytes = read_pieces(snapshot, vocab_size)?;
    out.tensor_bytes("vocab", &vocab_bytes)?;

    pack_sound_features(out)?;
    pack_front(&ckpt, out, bits)?;
    out.tensor_f32("turn.heard", &rope_turns(ROWS_HEARD, width / enc_heads, enc_theta))?;

    for i in 0..enc_layers {
        pack_encoder_layer(&ckpt, &format!("encoder.layers.{i}."), &format!("A{i}."), out, bits)?;
    }
    let heard_n = read_f32(&ckpt, "encoder.final_norm.weight")?;
    out.tensor_f32("heard.n", &heard_n)?;
    pack_matrix_from_ckpt(&ckpt, "bridge", &[&format!("{DECODER}encoder_bridge")], 1.0, None, false, out, bits)?;

    out.tensor_f32("turn.text", &rope_turns(TOKENS, HEAD, dec_theta))?;
    for i in 0..dec_layers {
        pack_decoder_layer(&ckpt, &format!("{DECODER}layers.{i}."), &format!("T{i}."), out, bits)?;
    }
    let mut text_n = read_f32(&ckpt, &format!("{DECODER}final_norm.weight"))?;
    for v in &mut text_n {
        *v /= LOUDER;
    }
    out.tensor_f32("text.n", &text_n)?;

    let embed_name = format!("{DECODER}embedding.token_embedding.weight");
    let embed_shape = ckpt.shape(&embed_name).map_err(|e| LoadError::Corrupt(e.to_string()))?.to_vec();
    let (embed_rows, embed_cols) = (embed_shape[0], embed_shape[1]);
    let mut words_f32 = read_f32(&ckpt, &embed_name)?;
    scale_in_place(&mut words_f32, LOUDER);
    let words_bf16: Vec<u16> = words_f32.iter().map(|&v| f32_to_bf16(v)).collect();
    out.tensor_u16("words", &words_bf16)?;
    if bits == 8 {
        write_group64_linear("head", &[(&words_f32, embed_rows, embed_cols)], None, out)?;
    }
    Ok(())
}

fn read_pieces(snapshot: &Path, count: usize) -> std::result::Result<Vec<u8>, LoadError> {
    let raw = fs::read_to_string(snapshot.join("tokenizer.json")).map_err(LoadError::from_io)?;
    let tok: Value = serde_json::from_str(&raw).map_err(|e| LoadError::Corrupt(e.to_string()))?;
    let vocab =
        tok["model"]["vocab"].as_object().ok_or_else(|| LoadError::Corrupt("missing tokenizer vocab".into()))?;
    let mut pieces = vec![String::new(); count];
    for (piece, id) in vocab {
        if let Some(idx) = id.as_u64().map(|n| n as usize)
            && idx < count
        {
            pieces[idx] = piece.clone();
        }
    }
    serde_json::to_vec(&pieces).map_err(|e| LoadError::Corrupt(e.to_string()))
}

fn pack_sound_features<W: Write + Seek>(out: &mut PackWriter<W>) -> std::result::Result<(), LoadError> {
    let window = &hann_window_512()[FFT / 2..FFT / 2 + HALF_WINDOW];
    let mut cosines = vec![0.0_f32; HALF_WINDOW * BINS];
    let mut sines = vec![0.0_f32; HALF_WINDOW * BINS];
    for t in 0..HALF_WINDOW {
        let w = f64::from(window[t]);
        let pos = t as f64 + 0.5;
        for k in 0..BINS {
            let angle = 2.0 * PI * pos * k as f64 / FFT as f64;
            cosines[t * BINS + k] = (w * angle.cos()) as f32;
            sines[t * BINS + k] = (w * angle.sin()) as f32;
        }
    }
    out.tensor_f32("cosines", &cosines)?;
    out.tensor_f32("sines", &sines)?;

    let fb = slaney_filterbank();
    let mut filters_t = vec![0.0_f32; BINS * N_MELS];
    for b in 0..N_MELS {
        for k in 0..BINS {
            filters_t[k * N_MELS + b] = fb[b * MEL_BINS + k];
        }
    }
    out.tensor_f32("filters", &filters_t)?;
    Ok(())
}

/// `[rows][cosines (head/2), sines (head/2)]` RoPE table matching `cohere_pack._turns`.
pub fn rope_turns(rows: usize, head: usize, theta: f64) -> Vec<f32> {
    let half = head / 2;
    let inv_freq: Vec<f64> = (0..half).map(|i| theta.powf(-2.0 * i as f64 / head as f64)).collect();
    let mut out = vec![0.0_f32; rows * head];
    for r in 0..rows {
        let base = r * head;
        for i in 0..half {
            let angle = r as f64 * inv_freq[i];
            out[base + i] = angle.cos() as f32;
            out[base + half + i] = angle.sin() as f32;
        }
    }
    out
}

fn pack_front<W: Write + Seek>(
    ckpt: &SafetensorsCheckpoint,
    out: &mut PackWriter<W>,
    bits: u8,
) -> std::result::Result<(), LoadError> {
    for (name, idx) in [("conv0", 0), ("dw1", 2), ("dw2", 5)] {
        let w = read_f32(ckpt, &format!("{FRONT}conv.{idx}.weight"))?;
        let wt = transpose_2d(&w, CHANNELS, 9);
        out.tensor_f32(&format!("{name}.w"), &wt)?;
        let b = read_f32(ckpt, &format!("{FRONT}conv.{idx}.bias"))?;
        out.tensor_f32(&format!("{name}.b"), &b)?;
    }
    for (name, idx) in [("pw1", 3), ("pw2", 6)] {
        pack_dense(ckpt, &format!("{FRONT}conv.{idx}"), name, 1.0, out, bits)?;
    }
    let out_w_name = format!("{FRONT}out.weight");
    let out_w = read_f32(ckpt, &out_w_name)?;
    let out_shape = ckpt.shape(&out_w_name).map_err(|e| LoadError::Corrupt(e.to_string()))?;
    let rows = out_shape[0];
    let cols = CHANNELS * 16;
    let mut reordered = vec![0.0_f32; rows * cols];
    for r in 0..rows {
        for ch in 0..CHANNELS {
            for bin in 0..16 {
                reordered[r * cols + bin * CHANNELS + ch] = LOUDER * out_w[r * cols + ch * 16 + bin];
            }
        }
    }
    let mut out_b = read_f32(ckpt, &format!("{FRONT}out.bias"))?;
    scale_in_place(&mut out_b, LOUDER);
    pack_matrix_raw("sub", &[(&reordered, rows, cols)], Some(&out_b), false, out, bits)
}

fn pack_encoder_layer<W: Write + Seek>(
    ckpt: &SafetensorsCheckpoint,
    source: &str,
    name: &str,
    out: &mut PackWriter<W>,
    bits: u8,
) -> std::result::Result<(), LoadError> {
    let att = format!("{source}self_attn.");
    let conv = format!("{source}conv.");
    for i in [1, 2] {
        out.tensor_f32(&format!("{name}ff{i}.n"), &read_f32(ckpt, &format!("{source}norm_feed_forward{i}.weight"))?)?;
        let up = format!("{source}feed_forward{i}.up_proj");
        let gate = format!("{source}feed_forward{i}.gate_proj");
        let mut bias = read_f32(ckpt, &format!("{up}.bias"))?;
        bias.extend_from_slice(&read_f32(ckpt, &format!("{gate}.bias"))?);
        pack_matrix_from_ckpt(ckpt, &format!("{name}ff{i}.gu"), &[&up, &gate], 1.0, Some(&bias), true, out, bits)?;
        pack_dense(
            ckpt,
            &format!("{source}feed_forward{i}.down_proj"),
            &format!("{name}ff{i}.down"),
            LOUDER / 2.0,
            out,
            bits,
        )?;
    }
    pack_attention(
        ckpt,
        &format!("{source}norm_self_att"),
        &att,
        &["linear_q", "linear_k", "linear_v"],
        &format!("{name}att"),
        out,
        bits,
    )?;
    let mut att_out_b = read_f32(ckpt, &format!("{att}linear_out.bias"))?;
    scale_in_place(&mut att_out_b, LOUDER);
    pack_matrix_from_ckpt(
        ckpt,
        &format!("{name}att.out"),
        &[&format!("{att}linear_out")],
        1.0,
        Some(&att_out_b),
        false,
        out,
        bits,
    )?;
    out.tensor_f32(&format!("{name}conv.n"), &read_f32(ckpt, &format!("{source}norm_conv.weight"))?)?;

    let pw1_w_name = format!("{conv}pointwise_conv1.weight");
    let pw1_shape = ckpt.shape(&pw1_w_name).map_err(|e| LoadError::Corrupt(e.to_string()))?.to_vec();
    let pw1_rows = pw1_shape[0];
    let pw1_cols: usize = pw1_shape[1..].iter().product();
    let pw1_w = read_f32(ckpt, &pw1_w_name)?;
    let pw1_b = read_f32(ckpt, &format!("{conv}pointwise_conv1.bias"))?;
    let half_rows = pw1_rows / 2;
    let half_elems = half_rows * pw1_cols;
    pack_matrix_raw(
        &format!("{name}pw1"),
        &[(&pw1_w[..half_elems], half_rows, pw1_cols), (&pw1_w[half_elems..], half_rows, pw1_cols)],
        Some(&pw1_b),
        true,
        out,
        bits,
    )?;

    let bn_w = read_f32(ckpt, &format!("{conv}batch_norm.weight"))?;
    let bn_b = read_f32(ckpt, &format!("{conv}batch_norm.bias"))?;
    let bn_mean = read_f32(ckpt, &format!("{conv}batch_norm.running_mean"))?;
    let bn_var = read_f32(ckpt, &format!("{conv}batch_norm.running_var"))?;
    let scale: Vec<f32> = bn_w.iter().zip(&bn_var).map(|(&w, &v)| w / (v + BATCH_NORM_EPS).sqrt()).collect();

    let dw_w_name = format!("{conv}depthwise_conv.weight");
    let dw_shape = ckpt.shape(&dw_w_name).map_err(|e| LoadError::Corrupt(e.to_string()))?.to_vec();
    let dw_rows = dw_shape[0];
    let dw_cols: usize = dw_shape[1..].iter().product();
    let mut dw_w = read_f32(ckpt, &dw_w_name)?;
    for r in 0..dw_rows {
        let s = scale[r];
        for c in 0..dw_cols {
            dw_w[r * dw_cols + c] *= s;
        }
    }
    out.tensor_f32(&format!("{name}dw.w"), &transpose_2d(&dw_w, dw_rows, dw_cols))?;

    let dw_b_raw = read_f32(ckpt, &format!("{conv}depthwise_conv.bias"))?;
    let dw_b: Vec<f32> = (0..dw_rows).map(|r| (dw_b_raw[r] - bn_mean[r]) * scale[r] + bn_b[r]).collect();
    out.tensor_f32(&format!("{name}dw.b"), &dw_b)?;

    pack_dense(ckpt, &format!("{conv}pointwise_conv2"), &format!("{name}pw2"), LOUDER, out, bits)
}

fn pack_decoder_layer<W: Write + Seek>(
    ckpt: &SafetensorsCheckpoint,
    source: &str,
    name: &str,
    out: &mut PackWriter<W>,
    bits: u8,
) -> std::result::Result<(), LoadError> {
    let itself = format!("{source}self_attention.");
    let sound = format!("{source}cross_attention.");
    pack_attention(
        ckpt,
        &format!("{source}self_norm"),
        &itself,
        &["q_proj", "k_proj", "v_proj"],
        &format!("{name}self"),
        out,
        bits,
    )?;
    pack_matrix_from_ckpt(
        ckpt,
        &format!("{name}self.out"),
        &[&format!("{itself}o_proj")],
        1.0,
        None,
        false,
        out,
        bits,
    )?;
    pack_attention(ckpt, &format!("{source}cross_norm"), &sound, &["q_proj"], &format!("{name}cross"), out, bits)?;
    pack_matrix_from_ckpt(
        ckpt,
        &format!("{name}cross.out"),
        &[&format!("{sound}o_proj")],
        1.0,
        None,
        false,
        out,
        bits,
    )?;
    pack_matrix_from_ckpt(
        ckpt,
        &format!("{name}cross.kv"),
        &[&format!("{sound}k_proj"), &format!("{sound}v_proj")],
        LOUDER,
        None,
        false,
        out,
        bits,
    )?;
    out.tensor_f32(&format!("{name}ff.n"), &read_f32(ckpt, &format!("{source}ffn_norm.weight"))?)?;
    pack_matrix_from_ckpt(
        ckpt,
        &format!("{name}ff.gu"),
        &[&format!("{source}ffn.up_proj"), &format!("{source}ffn.gate_proj")],
        1.0,
        None,
        true,
        out,
        bits,
    )?;
    pack_matrix_from_ckpt(
        ckpt,
        &format!("{name}ff.down"),
        &[&format!("{source}ffn.down_proj")],
        LOUDER,
        None,
        false,
        out,
        bits,
    )
}

fn pack_attention<W: Write + Seek>(
    ckpt: &SafetensorsCheckpoint,
    norm: &str,
    source: &str,
    parts: &[&str],
    name: &str,
    out: &mut PackWriter<W>,
    bits: u8,
) -> std::result::Result<(), LoadError> {
    for (short, tensor) in
        [("n", norm.to_owned()), ("qn", format!("{source}q_norm")), ("kn", format!("{source}k_norm"))]
    {
        out.tensor_f32(&format!("{name}.{short}"), &read_f32(ckpt, &format!("{tensor}.weight"))?)?;
    }
    let full: Vec<String> = parts.iter().map(|p| format!("{source}{p}")).collect();
    let refs: Vec<&str> = full.iter().map(String::as_str).collect();
    pack_matrix_from_ckpt(ckpt, &format!("{name}.in"), &refs, LOUDER, None, false, out, bits)
}

fn pack_dense<W: Write + Seek>(
    ckpt: &SafetensorsCheckpoint,
    source: &str,
    name: &str,
    share: f32,
    out: &mut PackWriter<W>,
    bits: u8,
) -> std::result::Result<(), LoadError> {
    let mut bias = read_f32(ckpt, &format!("{source}.bias"))?;
    scale_in_place(&mut bias, share);
    pack_matrix_from_ckpt(ckpt, name, &[source], share, Some(&bias), false, out, bits)
}

#[allow(clippy::too_many_arguments)]
fn pack_matrix_from_ckpt<W: Write + Seek>(
    ckpt: &SafetensorsCheckpoint,
    name: &str,
    sources: &[&str],
    times: f32,
    bias: Option<&[f32]>,
    gated: bool,
    out: &mut PackWriter<W>,
    bits: u8,
) -> std::result::Result<(), LoadError> {
    let mut owned = Vec::with_capacity(sources.len());
    for src in sources {
        let w_name = format!("{src}.weight");
        let shape = ckpt.shape(&w_name).map_err(|e| LoadError::Corrupt(e.to_string()))?.to_vec();
        let rows = shape[0];
        let cols: usize = shape[1..].iter().product();
        let mut w = read_f32(ckpt, &w_name)?;
        scale_in_place(&mut w, times);
        owned.push((w, rows, cols));
    }
    let refs: Vec<(&[f32], usize, usize)> = owned.iter().map(|(w, r, c)| (w.as_slice(), *r, *c)).collect();
    pack_matrix_raw(name, &refs, bias, gated, out, bits)
}

fn pack_matrix_raw<W: Write + Seek>(
    name: &str,
    parts: &[(&[f32], usize, usize)],
    bias: Option<&[f32]>,
    gated: bool,
    out: &mut PackWriter<W>,
    bits: u8,
) -> std::result::Result<(), LoadError> {
    if bits == 8 {
        if gated {
            if parts.len() != 2 {
                return Err(LoadError::Corrupt(format!("{name}: gated matrix expected 2 parts, got {}", parts.len())));
            }
            let combined = interleave_halves(parts[0].0, parts[1].0, parts[0].1, parts[0].2)?;
            let reordered_bias = match bias {
                Some(b) => {
                    if !b.len().is_multiple_of(2) {
                        return Err(LoadError::Corrupt(format!("{name}: odd gated bias length {}", b.len())));
                    }
                    let half = b.len() / 2;
                    Some(interleave_halves(&b[..half], &b[half..], half, 1)?)
                }
                None => None,
            };
            write_group64_linear(name, &[(&combined, 2 * parts[0].1, parts[0].2)], reordered_bias.as_deref(), out)
        } else {
            write_group64_linear(name, parts, bias, out)
        }
    } else {
        // 16-bit card format: gated puts second half first, rolling bias by half.
        let mut bf16_buf: Vec<u16> = Vec::new();
        if gated {
            for &(data, _, _) in parts.iter().rev() {
                bf16_buf.extend(data.iter().map(|&v| f32_to_bf16(v)));
            }
        } else {
            for &(data, _, _) in parts {
                bf16_buf.extend(data.iter().map(|&v| f32_to_bf16(v)));
            }
        }
        out.tensor_u16(&format!("{name}.bf16"), &bf16_buf)?;
        if let Some(bias) = bias {
            if gated {
                let half = bias.len() / 2;
                let mut rolled = Vec::with_capacity(bias.len());
                rolled.extend_from_slice(&bias[half..]);
                rolled.extend_from_slice(&bias[..half]);
                out.tensor_f32(&format!("{name}.b"), &rolled)?;
            } else {
                out.tensor_f32(&format!("{name}.b"), bias)?;
            }
        }
        Ok(())
    }
}

fn read_f32(ckpt: &SafetensorsCheckpoint, name: &str) -> std::result::Result<Vec<f32>, LoadError> {
    ckpt.read_f32(name).map_err(|e| LoadError::Corrupt(e.to_string()))
}

fn scale_in_place(values: &mut [f32], factor: f32) {
    if (factor - 1.0).abs() > f32::EPSILON {
        for v in values {
            *v *= factor;
        }
    }
}

pub(crate) fn transpose_2d(src: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut dst = vec![0.0_f32; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            dst[c * rows + r] = src[r * cols + c];
        }
    }
    dst
}

fn json_usize(v: &Value, key: &str) -> std::result::Result<usize, LoadError> {
    v[key].as_u64().map(|n| n as usize).ok_or_else(|| LoadError::Corrupt(format!("missing config integer {key}")))
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use super::*;
    use crate::cpu_pack_file::{PackView, packed_once};

    #[test]
    fn group64_quantize_and_unpack_round_trip_plain_and_gated() {
        let dir = std::env::temp_dir().join(format!("skryb-cohere-pack-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let (rows, cols) = (128, 64);
        let up: Vec<f32> = (0..(rows / 2) * cols).map(|i| ((i as f32 * 0.13).sin()) * 0.4).collect();
        let gate: Vec<f32> = (0..(rows / 2) * cols).map(|i| ((i as f32 * 0.29).cos()) * 0.3).collect();
        let bias: Vec<f32> = (0..rows).map(|i| i as f32 * 0.01).collect();

        let path = dir.join("test.bin");
        packed_once(&path, |w| {
            pack_matrix_raw("plain", &[(&up, rows / 2, cols)], Some(&bias[..rows / 2]), false, w, 8)?;
            pack_matrix_raw("gated", &[(&up, rows / 2, cols), (&gate, rows / 2, cols)], Some(&bias), true, w, 8)?;
            Ok(())
        })
        .unwrap();

        let view = PackView::open(&path).unwrap();
        let plain = unpacked(&view, "plain", cols, false).unwrap();
        let (q_p, s_p, b_p) = (plain.weights, plain.scales, plain.bias.unwrap());
        for r in 0..rows / 2 {
            assert!((b_p[r] - bias[r]).abs() < 1e-6);
            for c in 0..cols {
                let approx = f32::from(q_p[r * cols + c]) * s_p[r];
                assert!((approx - up[r * cols + c]).abs() <= s_p[r] / 2.0 + 1e-6);
            }
        }

        let gated = unpacked(&view, "gated", cols, true).unwrap();
        let (q_g, s_g, b_g) = (gated.weights, gated.scales, gated.bias.unwrap());
        assert_eq!(b_g.len(), rows);
        for r in 0..rows {
            assert!((b_g[r] - bias[r]).abs() < 1e-6);
        }
        let mut expected = up.clone();
        expected.extend_from_slice(&gate);
        for r in 0..rows {
            for c in 0..cols {
                let approx = f32::from(q_g[r * cols + c]) * s_g[r];
                assert!((approx - expected[r * cols + c]).abs() <= s_g[r] / 2.0 + 1e-6);
            }
        }

        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn sound_features_and_rope_turns_match_expected_dimensions() {
        let mut writer = PackWriter::new(Cursor::new(Vec::<u8>::new()));
        pack_sound_features(&mut writer).unwrap();
        let entries = writer.entries();
        assert_eq!(entries.len(), 3);
        assert_eq!(entries[0].2, (HALF_WINDOW * BINS * 4) as u64);
        assert_eq!(entries[1].2, (HALF_WINDOW * BINS * 4) as u64);
        assert_eq!(entries[2].2, (BINS * N_MELS * 4) as u64);

        let turns = rope_turns(ROWS_HEARD, 96, 10_000.0);
        assert_eq!(turns.len(), ROWS_HEARD * 96);
        // Position 0: cos(0) = 1 for first half, sin(0) = 0 for second half.
        assert!(turns[..48].iter().all(|&v| (v - 1.0).abs() < 1e-6));
        assert!(turns[48..96].iter().all(|&v| v.abs() < 1e-6));
    }

    #[test]
    fn write_group64_linear_coalesces_unaligned_parts_without_mid_matrix_padding() {
        let dir = std::env::temp_dir().join(format!("skryb-cohere-coalesce-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let cols = 64;
        let part_a: Vec<f32> = (0..30 * cols).map(|i| ((i as f32 * 0.07).sin()) * 0.5).collect();
        let part_b: Vec<f32> = (0..50 * cols).map(|i| ((i as f32 * 0.11).cos()) * 0.5).collect();
        let mut combined = part_a.clone();
        combined.extend_from_slice(&part_b);

        let path = dir.join("coalesce.bin");
        packed_once(&path, |w| {
            write_group64_linear("split", &[(&part_a, 30, cols), (&part_b, 50, cols)], None, w)?;
            write_group64_linear("single", &[(&combined, 80, cols)], None, w)?;
            Ok(())
        })
        .unwrap();

        let view = PackView::open(&path).unwrap();
        assert_eq!(view.read_i8("split.q").unwrap(), view.read_i8("single.q").unwrap());
        assert_eq!(view.read_i16("split.z").unwrap(), view.read_i16("single.z").unwrap());
        assert_eq!(view.read_f32("split.s").unwrap(), view.read_f32("single.s").unwrap());

        assert!(interleave_halves(&[0.0; 10], &[0.0; 10], 10, 1).is_err());
        let _ = fs::remove_dir_all(dir);
    }
}
