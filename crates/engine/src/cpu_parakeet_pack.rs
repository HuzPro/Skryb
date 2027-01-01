//! Packs Parakeet Ultra (int8) or Phonon 2.5 (4-bit five-value) into `PKCPU002` for `npk_cpu_*.dll`.
//!
//! Outputs are packed in 64-row blocks and 4-input groups (`[outs/64][ins/4][64][4]`) for SIMD dot products.

use std::io::{self, Seek, Write};

use rayon::prelude::*;

use crate::cpu_pack_file::{PackWriter, pack_pool, rows_in_8_bits, slice_as_bytes};
use crate::parakeet_pack::{LAYERS, ParakeetState, encode_vocab, reorder_sub_out, to_bf16_vec};
use crate::phonon_weights::FiveValueRows;
use crate::safetensors::{bf16_to_f32, f32_to_bf16};

const BN_EPS: f32 = 1e-5;

/// Writes one fp32 weight matrix as int8 blocks (`{name}.q`, `.s`, `.z`, `.b`) padded to 64 outputs x 4 inputs.
pub fn write_linear_f32<W: Write + Seek>(
    out: &mut PackWriter<W>,
    name: &str,
    weight: &[f32],
    outputs: usize,
    inputs: usize,
    bias: Option<&[f32]>,
) -> io::Result<()> {
    let outs = outputs.div_ceil(64) * 64;
    let ins = inputs.div_ceil(4) * 4;
    let (q, scale) = rows_in_8_bits(weight, outputs, inputs);

    let blocks = in_blocks_i8(&q, outputs, inputs, outs, ins);
    let mut z = vec![0.0_f32; outs];
    pack_pool().install(|| {
        z[..outputs].par_iter_mut().enumerate().for_each(|(r, slot)| {
            let sum: i32 = q[r * inputs..(r + 1) * inputs].iter().map(|&v| v as i32).sum();
            *slot = sum as f32;
        });
    });

    out.tensor_bytes(&format!("{name}.q"), slice_as_bytes(&blocks))?;
    out.tensor_f32(&format!("{name}.s"), &pad_f32(&scale, outs))?;
    out.tensor_f32(&format!("{name}.z"), &z)?;
    out.tensor_f32(&format!("{name}.b"), &pad_bias(bias, outputs, outs))
}

/// Writes one five-value Phonon matrix as 4-bit codes (`{name}.q4`, `.lut`/`.s`/`.z`, `.lut15`/`.s15`/`.z15`, `.b`).
pub fn write_linear_five_values<W: Write + Seek>(
    out: &mut PackWriter<W>,
    name: &str,
    rows: &FiveValueRows,
    bias: Option<&[f32]>,
) -> io::Result<()> {
    let outputs = rows.outputs;
    let inputs = rows.inputs;
    let outs = outputs.div_ceil(64) * 64;
    let ins = inputs.div_ceil(4) * 4;

    let blocked = in_blocks_u8(&rows.codes, outputs, inputs, outs, ins);
    // Per (block, group): 64 bytes for outputs 0-31 (0-15 low nibble, 16-31 high), 64 bytes for outputs 32-63.
    let n_blocks = outs / 64;
    let n_groups = ins / 4;
    let mut q4 = vec![0u8; n_blocks * n_groups * 128];
    pack_pool().install(|| {
        q4.par_chunks_exact_mut(128).enumerate().for_each(|(bg, dst)| {
            let src = &blocked[bg * 256..(bg + 1) * 256];
            for j in 0..64 {
                dst[j] = src[j] | (src[64 + j] << 4);
                dst[64 + j] = src[128 + j] | (src[192 + j] << 4);
            }
        });
    });
    out.tensor_bytes(&format!("{name}.q4"), &q4)?;

    for (form, tops_start, tops_end) in [("", 64usize, 128usize), ("15", 8usize, 16usize)] {
        let (lut, scale, total) = quantize_five_value_luts(rows, tops_start, tops_end, outs);
        out.tensor_bytes(&format!("{name}.lut{form}"), slice_as_bytes(&lut))?;
        out.tensor_f32(&format!("{name}.s{form}"), &scale)?;
        out.tensor_f32(&format!("{name}.z{form}"), &total)?;
    }
    out.tensor_f32(&format!("{name}.b"), &pad_bias(bias, outputs, outs))
}

/// Packs a Parakeet Ultra or Phonon 2.5 `ParakeetState` into `PKCPU002` format.
pub fn pack<W: Write + Seek>(state: &dyn ParakeetState, out: &mut PackWriter<W>) -> io::Result<()> {
    pack_layers(state, out, LAYERS)
}

pub(crate) fn pack_layers<W: Write + Seek>(
    state: &dyn ParakeetState,
    out: &mut PackWriter<W>,
    layers: usize,
) -> io::Result<()> {
    pack_front(state, out)?;
    let glu = glu_permutation();
    for i in 0..layers {
        pack_layer(state, out, i, &glu)?;
    }
    pack_decoding(state, out)
}

fn pack_front<W: Write + Seek>(state: &dyn ParakeetState, out: &mut PackWriter<W>) -> io::Result<()> {
    let pre = "encoder.pre_encode.";
    for (short, src) in [("sub.conv0", "conv.0"), ("sub.dw1", "conv.2"), ("sub.dw2", "conv.5")] {
        let w = widen_bf16_roundtrip(&state.get_f32(&format!("{pre}{src}.weight"))?);
        let b = widen_bf16_roundtrip(&state.get_f32(&format!("{pre}{src}.bias"))?);
        out.tensor_f32(&format!("{short}.w"), &transpose_2d(&w, 256, 9))?;
        out.tensor_f32(&format!("{short}.b"), &b)?;
    }
    for (short, src) in [("sub.pw1", "conv.3"), ("sub.pw2", "conv.6")] {
        let w = widen_bf16_roundtrip(&state.get_f32(&format!("{pre}{src}.weight"))?);
        let b = widen_bf16_roundtrip(&state.get_f32(&format!("{pre}{src}.bias"))?);
        write_linear_f32(out, short, &w, 256, 256, Some(&b))?;
    }
    let sub_out_w = widen_bf16_roundtrip(&reorder_sub_out(&state.get_f32(&format!("{pre}out.weight"))?));
    let sub_out_b = widen_bf16_roundtrip(&state.get_f32(&format!("{pre}out.bias"))?);
    write_linear_f32(out, "sub.out", &sub_out_w, 1024, 4096, Some(&sub_out_b))
}

fn pack_layer<W: Write + Seek>(
    state: &dyn ParakeetState,
    out: &mut PackWriter<W>,
    i: usize,
    glu: &[usize],
) -> io::Result<()> {
    let p = format!("encoder.layers.{i}.");
    let q = format!("L{i}.");

    for (dst, src) in [
        ("ff1.ln", "norm_feed_forward1"),
        ("ln_att", "norm_self_att"),
        ("ln_conv", "norm_conv"),
        ("ff2.ln", "norm_feed_forward2"),
        ("ln_out", "norm_out"),
    ] {
        out.tensor_f32(&format!("{q}{dst}.w"), &widen_bf16_roundtrip(&state.get_f32(&format!("{p}{src}.weight"))?))?;
        out.tensor_f32(&format!("{q}{dst}.b"), &widen_bf16_roundtrip(&state.get_f32(&format!("{p}{src}.bias"))?))?;
    }

    for (dst, src, outputs, inputs) in [
        ("ff1.w1", "feed_forward1.linear1.weight", 4096, 1024),
        ("ff1.w2", "feed_forward1.linear2.weight", 1024, 4096),
        ("ff2.w1", "feed_forward2.linear1.weight", 4096, 1024),
        ("ff2.w2", "feed_forward2.linear2.weight", 1024, 4096),
        ("pos", "self_attn.linear_pos.weight", 1024, 1024),
        ("out", "self_attn.linear_out.weight", 1024, 1024),
    ] {
        write_state_linear(state, out, &format!("{q}{dst}"), &format!("{p}{src}"), outputs, inputs, None)?;
    }

    // QKV: preserve compact 4-bit five-value encoding when all three projections are five-value.
    let q_name = format!("{p}self_attn.linear_q.weight");
    let k_name = format!("{p}self_attn.linear_k.weight");
    let v_name = format!("{p}self_attn.linear_v.weight");
    if let (Some(rq), Some(rk), Some(rv)) =
        (state.get_five_values(&q_name)?, state.get_five_values(&k_name)?, state.get_five_values(&v_name)?)
    {
        let qkv = concat_five_values(&[rq, rk, rv]);
        write_linear_five_values(out, &format!("{q}qkv"), &qkv, None)?;
    } else {
        let mut qkv = widen_bf16_roundtrip(&state.get_f32(&q_name)?);
        qkv.extend_from_slice(&widen_bf16_roundtrip(&state.get_f32(&k_name)?));
        qkv.extend_from_slice(&widen_bf16_roundtrip(&state.get_f32(&v_name)?));
        write_linear_f32(out, &format!("{q}qkv"), &qkv, 3072, 1024, None)?;
    }

    // GLU pointwise conv1 rows interleaved across halves so the kernel multiplies them in registers.
    write_state_linear(
        state,
        out,
        &format!("{q}pw1"),
        &format!("{p}conv.pointwise_conv1.weight"),
        2048,
        1024,
        Some(glu),
    )?;
    write_state_linear(state, out, &format!("{q}pw2"), &format!("{p}conv.pointwise_conv2.weight"), 1024, 1024, None)?;

    out.tensor_f32(&format!("{q}u"), &widen_bf16_roundtrip(&state.get_f32(&format!("{p}self_attn.pos_bias_u"))?))?;
    out.tensor_f32(&format!("{q}v"), &widen_bf16_roundtrip(&state.get_f32(&format!("{p}self_attn.pos_bias_v"))?))?;

    // BatchNorm folded into depthwise conv.
    let bn = format!("{p}conv.batch_norm.");
    let bn_w = state.get_f32(&format!("{bn}weight"))?;
    let bn_b = state.get_f32(&format!("{bn}bias"))?;
    let bn_mean = state.get_f32(&format!("{bn}running_mean"))?;
    let bn_var = state.get_f32(&format!("{bn}running_var"))?;
    let scale: Vec<f32> = bn_w.iter().zip(&bn_var).map(|(&w, &v)| w / (v + BN_EPS).sqrt()).collect();
    let dw_raw = state.get_f32(&format!("{p}conv.depthwise_conv.weight"))?;
    let mut dw_w = vec![0.0_f32; 1024 * 9];
    for r in 0..1024 {
        for c in 0..9 {
            dw_w[r * 9 + c] = dw_raw[r * 9 + c] * scale[r];
        }
    }
    let dw_b: Vec<f32> = (0..1024).map(|r| bn_b[r] - bn_mean[r] * scale[r]).collect();
    out.tensor_f32(&format!("{q}dw.w"), &transpose_2d(&dw_w, 1024, 9))?;
    out.tensor_f32(&format!("{q}dw.b"), &dw_b)
}

fn pack_decoding<W: Write + Seek>(state: &dyn ParakeetState, out: &mut PackWriter<W>) -> io::Result<()> {
    for (dst, src) in [
        ("dec.embed", "decoder.embed.weight"),
        ("joint.enc.w", "joint.enc.weight"),
        ("joint.enc.b", "joint.enc.bias"),
        ("joint.pred.w", "joint.pred.weight"),
        ("joint.pred.b", "joint.pred.bias"),
        ("joint.out.w", "joint.joint_net.2.weight"),
        ("joint.out.b", "joint.joint_net.2.bias"),
        ("lstm0.ih", "decoder.lstm.weight_ih_l0"),
        ("lstm0.hh", "decoder.lstm.weight_hh_l0"),
        ("lstm1.ih", "decoder.lstm.weight_ih_l1"),
        ("lstm1.hh", "decoder.lstm.weight_hh_l1"),
    ] {
        let bf = to_bf16_vec(&state.get_f32(src)?);
        out.tensor_u16(dst, &bf)?;
    }
    for layer in [0, 1] {
        let b_ih = state.get_f32(&format!("decoder.lstm.bias_ih_l{layer}"))?;
        let b_hh = state.get_f32(&format!("decoder.lstm.bias_hh_l{layer}"))?;
        let sum: Vec<f32> =
            b_ih.iter().zip(&b_hh).map(|(&a, &b)| bf16_to_f32(f32_to_bf16(a)) + bf16_to_f32(f32_to_bf16(b))).collect();
        out.tensor_f32(&format!("lstm{layer}.b"), &sum)?;
    }
    let pieces = state.vocab_pieces()?;
    let (offsets, blob) = encode_vocab(&pieces);
    out.tensor_u32("vocab.offsets", &offsets)?;
    out.tensor_bytes("vocab.bytes", &blob)
}

fn write_state_linear<W: Write + Seek>(
    state: &dyn ParakeetState,
    out: &mut PackWriter<W>,
    dst: &str,
    src: &str,
    outputs: usize,
    inputs: usize,
    row_perm: Option<&[usize]>,
) -> io::Result<()> {
    if let Some(fv) = state.get_five_values(src)? {
        let fv = match row_perm {
            Some(perm) => permute_five_values(&fv, perm),
            None => fv,
        };
        return write_linear_five_values(out, dst, &fv, None);
    }
    let raw = widen_bf16_roundtrip(&state.get_f32(src)?);
    let mat = match row_perm {
        Some(perm) => permute_f32_rows(&raw, inputs, perm),
        None => raw,
    };
    write_linear_f32(out, dst, &mat, outputs, inputs, None)
}

/// GLU's two halves share each 64-output block (`[2, 32, 32] -> transpose(1, 0, 2)`).
pub(crate) fn glu_permutation() -> Vec<usize> {
    let mut perm = Vec::with_capacity(2048);
    for b in 0..32 {
        for half in 0..2 {
            for j in 0..32 {
                perm.push(half * 1024 + b * 32 + j);
            }
        }
    }
    perm
}

fn quantize_five_value_luts(
    rows: &FiveValueRows,
    tops_start: usize,
    tops_end: usize,
    outs: usize,
) -> (Vec<i8>, Vec<f32>, Vec<f32>) {
    let mut lut = vec![0i8; outs * 4];
    let mut scale = vec![0.0_f32; outs];
    let mut total = vec![0.0_f32; outs];

    for r in 0..rows.outputs {
        let row_codes = &rows.codes[r * rows.inputs..(r + 1) * rows.inputs];
        let mut lows_sum: i32 = 0;
        let mut highs_sum: i32 = 0;
        for &c in row_codes {
            match c {
                1 => lows_sum += 1,
                9 => lows_sum -= 1,
                2 => highs_sum += 1,
                10 => highs_sum -= 1,
                _ => {}
            }
        }
        let high = rows.high[r];
        let low = rows.low[r];
        let ratio = if high == 0.0 { low } else { low / high };

        let mut best_err = f32::INFINITY;
        let mut best_top = tops_start as f32;
        let mut best_bottom = 0.0_f32;
        for top_i in tops_start..tops_end {
            let top = top_i as f32;
            let bottom = (ratio * top).round_ties_even();
            let err = (bottom / top - ratio).abs();
            if err < best_err {
                best_err = err;
                best_top = top;
                best_bottom = bottom;
            }
        }
        let top_i8 = best_top as i8;
        let bottom_i8 = best_bottom as i8;
        lut[r * 4 + 1] = bottom_i8;
        lut[r * 4 + 2] = top_i8;
        scale[r] = if high == 0.0 { 1.0 } else { high / best_top };
        total[r] = (lows_sum * bottom_i8 as i32 + highs_sum * top_i8 as i32) as f32;
    }

    (lut, scale, total)
}

fn in_blocks_i8(q: &[i8], outputs: usize, inputs: usize, outs: usize, ins: usize) -> Vec<i8> {
    if outs == 0 || ins == 0 {
        return Vec::new();
    }
    let n_groups = ins / 4;
    let block_stride = n_groups * 256;
    let full_groups = inputs / 4;
    let mut out = vec![0i8; outs * ins];
    pack_pool().install(|| {
        out.par_chunks_exact_mut(block_stride).enumerate().for_each(|(b, b_dst)| {
            let o_end = 64.min(outputs.saturating_sub(b * 64));
            for o in 0..o_end {
                let row = &q[(b * 64 + o) * inputs..(b * 64 + o + 1) * inputs];
                for g in 0..full_groups {
                    let dst = g * 256 + o * 4;
                    b_dst[dst..dst + 4].copy_from_slice(&row[g * 4..g * 4 + 4]);
                }
                for g in full_groups..n_groups {
                    let dst = g * 256 + o * 4;
                    for k in 0..4 {
                        let col = g * 4 + k;
                        if col < inputs {
                            b_dst[dst + k] = row[col];
                        }
                    }
                }
            }
        });
    });
    out
}

fn in_blocks_u8(codes: &[u8], outputs: usize, inputs: usize, outs: usize, ins: usize) -> Vec<u8> {
    if outs == 0 || ins == 0 {
        return Vec::new();
    }
    let n_groups = ins / 4;
    let block_stride = n_groups * 256;
    let full_groups = inputs / 4;
    let mut out = vec![0u8; outs * ins];
    pack_pool().install(|| {
        out.par_chunks_exact_mut(block_stride).enumerate().for_each(|(b, b_dst)| {
            let o_end = 64.min(outputs.saturating_sub(b * 64));
            for o in 0..o_end {
                let row = &codes[(b * 64 + o) * inputs..(b * 64 + o + 1) * inputs];
                for g in 0..full_groups {
                    let dst = g * 256 + o * 4;
                    b_dst[dst..dst + 4].copy_from_slice(&row[g * 4..g * 4 + 4]);
                }
                for g in full_groups..n_groups {
                    let dst = g * 256 + o * 4;
                    for k in 0..4 {
                        let col = g * 4 + k;
                        if col < inputs {
                            b_dst[dst + k] = row[col];
                        }
                    }
                }
            }
        });
    });
    out
}

fn concat_five_values(parts: &[FiveValueRows]) -> FiveValueRows {
    let inputs = parts[0].inputs;
    let outputs: usize = parts.iter().map(|p| p.outputs).sum();
    let mut codes = Vec::with_capacity(outputs * inputs);
    let mut low = Vec::with_capacity(outputs);
    let mut high = Vec::with_capacity(outputs);
    for part in parts {
        assert_eq!(part.inputs, inputs);
        codes.extend_from_slice(&part.codes);
        low.extend_from_slice(&part.low);
        high.extend_from_slice(&part.high);
    }
    FiveValueRows { codes, low, high, outputs, inputs }
}

fn permute_five_values(rows: &FiveValueRows, perm: &[usize]) -> FiveValueRows {
    let mut codes = Vec::with_capacity(perm.len() * rows.inputs);
    let mut low = Vec::with_capacity(perm.len());
    let mut high = Vec::with_capacity(perm.len());
    for &r in perm {
        codes.extend_from_slice(&rows.codes[r * rows.inputs..(r + 1) * rows.inputs]);
        low.push(rows.low[r]);
        high.push(rows.high[r]);
    }
    FiveValueRows { codes, low, high, outputs: perm.len(), inputs: rows.inputs }
}

fn permute_f32_rows(mat: &[f32], cols: usize, perm: &[usize]) -> Vec<f32> {
    let mut out = Vec::with_capacity(perm.len() * cols);
    for &r in perm {
        out.extend_from_slice(&mat[r * cols..(r + 1) * cols]);
    }
    out
}

fn transpose_2d(mat: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut out = vec![0.0_f32; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            out[c * rows + r] = mat[r * cols + c];
        }
    }
    out
}

fn widen_bf16_roundtrip(vals: &[f32]) -> Vec<f32> {
    if vals.len() >= 65_536 {
        pack_pool().install(|| vals.par_iter().map(|&v| bf16_to_f32(f32_to_bf16(v))).collect())
    } else {
        vals.iter().map(|&v| bf16_to_f32(f32_to_bf16(v))).collect()
    }
}

fn pad_f32(vals: &[f32], outs: usize) -> Vec<f32> {
    let mut out = vec![0.0_f32; outs];
    out[..vals.len()].copy_from_slice(vals);
    out
}

fn pad_bias(bias: Option<&[f32]>, outputs: usize, outs: usize) -> Vec<f32> {
    let mut out = vec![0.0_f32; outs];
    if let Some(b) = bias {
        out[..outputs].copy_from_slice(&b[..outputs]);
    }
    out
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use super::*;
    use crate::cpu_pack_file::{PackView, packed_once};

    fn unpack_blocks_i8(blocks: &[i8], outputs: usize, inputs: usize) -> Vec<i8> {
        let outs = outputs.div_ceil(64) * 64;
        let ins = inputs.div_ceil(4) * 4;
        let n_blocks = outs / 64;
        let n_groups = ins / 4;
        let mut out = vec![0i8; outputs * inputs];
        for b in 0..n_blocks {
            for g in 0..n_groups {
                let base = (b * n_groups + g) * 256;
                for o in 0..64 {
                    let row = b * 64 + o;
                    if row >= outputs {
                        continue;
                    }
                    for k in 0..4 {
                        let col = g * 4 + k;
                        if col < inputs {
                            out[row * inputs + col] = blocks[base + o * 4 + k];
                        }
                    }
                }
            }
        }
        out
    }

    fn unpack_q4_codes(q4: &[u8], outputs: usize, inputs: usize) -> Vec<u8> {
        let outs = outputs.div_ceil(64) * 64;
        let ins = inputs.div_ceil(4) * 4;
        let n_blocks = outs / 64;
        let n_groups = ins / 4;
        let mut blocked = vec![0u8; n_blocks * n_groups * 256];
        for bg in 0..(n_blocks * n_groups) {
            let src = &q4[bg * 128..(bg + 1) * 128];
            let dst = &mut blocked[bg * 256..(bg + 1) * 256];
            for j in 0..64 {
                dst[j] = src[j] & 15;
                dst[64 + j] = src[j] >> 4;
                dst[128 + j] = src[64 + j] & 15;
                dst[192 + j] = src[64 + j] >> 4;
            }
        }
        let mut out = vec![0u8; outputs * inputs];
        for b in 0..n_blocks {
            for g in 0..n_groups {
                let base = (b * n_groups + g) * 256;
                for o in 0..64 {
                    let row = b * 64 + o;
                    if row >= outputs {
                        continue;
                    }
                    for k in 0..4 {
                        let col = g * 4 + k;
                        if col < inputs {
                            out[row * inputs + col] = blocked[base + o * 4 + k];
                        }
                    }
                }
            }
        }
        out
    }

    #[test]
    fn ordinary_weights_round_trip_within_half_step_and_respect_avx2_pair_sum_bound() {
        let dir = std::env::temp_dir().join(format!("skryb-cpupk-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        for (outputs, inputs) in [(64, 4), (100, 30), (1, 3)] {
            let mut w = vec![0.0_f32; outputs * inputs];
            let mut state = (outputs as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            for v in &mut w {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                let u = ((state >> 40) as f32) / ((1u64 << 24) as f32);
                *v = (u - 0.5) * 0.4;
            }
            if outputs > 1 {
                for c in 0..inputs {
                    w[inputs + c] = 0.0;
                }
            }
            if inputs >= 8 {
                w[6] = -3.5;
                w[7] = -3.5;
            }
            let bias: Vec<f32> = (0..outputs).map(|i| i as f32).collect();

            let path = dir.join(format!("p_{outputs}_{inputs}.bin"));
            packed_once(&path, |pw| {
                write_linear_f32(pw, "p", &w, outputs, inputs, Some(&bias))?;
                Ok(())
            })
            .unwrap();
            let view = PackView::open(&path).unwrap();
            let q_bytes = view.read_bytes("p.q").unwrap();
            let q_blocks: Vec<i8> = q_bytes.iter().map(|&b| b as i8).collect();
            let s = view.read_f32("p.s").unwrap();
            let z = view.read_f32("p.z").unwrap();
            let b = view.read_f32("p.b").unwrap();

            assert_eq!(s.len() % 64, 0);
            let q = unpack_blocks_i8(&q_blocks, outputs, inputs);
            for r in 0..outputs {
                let mut sum = 0i32;
                for c in 0..inputs {
                    let qv = q[r * inputs + c];
                    sum += qv as i32;
                    let approx = qv as f32 * s[r];
                    assert!((approx - w[r * inputs + c]).abs() <= s[r] / 2.0 + 1e-6);
                }
                assert_eq!(z[r], sum as f32);
                assert_eq!(b[r], r as f32);
            }
            for pair in q_blocks.chunks_exact(2) {
                let pos = pair[0].max(0) as i32 + pair[1].max(0) as i32;
                let neg = pair[0].min(0) as i32 + pair[1].min(0) as i32;
                assert!(255 * pos <= 32_767);
                assert!(255 * neg >= -32_768);
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn five_value_rows_pack_into_4_bits_for_both_127_and_15_luts() {
        let outputs = 100;
        let inputs = 60;
        let choices = [0u8, 1, 2, 9, 10];
        let mut codes = vec![0u8; outputs * inputs];
        let mut low = vec![0.0_f32; outputs];
        let mut high = vec![0.0_f32; outputs];
        let mut seed = 3u64;
        for r in 0..outputs {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            low[r] = 0.01 + ((seed >> 40) as f32 / (1u64 << 24) as f32) * 0.04;
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            high[r] = 0.05 + ((seed >> 40) as f32 / (1u64 << 24) as f32) * 0.15;
            for c in 0..inputs {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                codes[r * inputs + c] = choices[(seed >> 56) as usize % choices.len()];
            }
        }
        // Row 1 all zeros
        low[1] = 0.0;
        high[1] = 0.0;
        for c in 0..inputs {
            codes[inputs + c] = 0;
        }
        let rows = FiveValueRows { codes: codes.clone(), low: low.clone(), high: high.clone(), outputs, inputs };

        let mut buf = Cursor::new(Vec::new());
        let mut writer = PackWriter::new(&mut buf);
        write_linear_five_values(&mut writer, "p", &rows, None).unwrap();
        writer.finish().unwrap();

        let dir = std::env::temp_dir().join(format!("skryb-fv5-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("fv5.bin");
        std::fs::write(&file, buf.into_inner()).unwrap();

        let view = PackView::open(&file).unwrap();
        assert!(view.entry("p.q").is_none());
        let q4 = view.read_bytes("p.q4").unwrap();
        let unpacked = unpack_q4_codes(&q4, outputs, inputs);
        assert_eq!(unpacked, codes);

        for (form, top) in [("", 127i8), ("15", 15i8)] {
            let lut: Vec<i8> = view.read_bytes(&format!("p.lut{form}")).unwrap().into_iter().map(|b| b as i8).collect();
            let s = view.read_f32(&format!("p.s{form}")).unwrap();
            let z = view.read_f32(&format!("p.z{form}")).unwrap();
            for r in 0..outputs {
                let mut sum = 0i32;
                let mut max_approx = 0.0_f32;
                let mut max_true = 0.0_f32;
                for c in 0..inputs {
                    let code = unpacked[r * inputs + c];
                    let mag = lut[r * 4 + (code & 3) as usize];
                    assert!(mag.abs() <= top);
                    let signed = if (code & 8) != 0 { -(mag as i32) } else { mag as i32 };
                    sum += signed;
                    let approx = signed as f32 * s[r];
                    let true_mag = match code & 7 {
                        1 => low[r],
                        2 => high[r],
                        _ => 0.0,
                    };
                    let true_val = if (code & 8) != 0 { -true_mag } else { true_mag };
                    assert!((approx - true_val).abs() <= 0.2 / (top as f32) + 1e-6);
                    max_approx = max_approx.max(approx.abs());
                    max_true = max_true.max(true_val.abs());
                }
                assert_eq!(z[r], sum as f32);
                assert!((max_approx - max_true).abs() <= 1e-5 * max_true.max(1.0));
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
