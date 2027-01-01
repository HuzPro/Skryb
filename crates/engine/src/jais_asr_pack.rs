//! Packs a Jais-ASR checkpoint into `QASR0001` (`jais-asr.bin`) for `qasr.dll` / `qasr_cuda.dll`.
//!
//! Encoder, projector, adapter, and norms stay bf16; decoder projections, token embeddings, and the
//! untied `lm_head` are quantized to 4-bit symmetric group-32 nibbles (low nibble first) with fp16 scales.

use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{self, BufWriter, Seek, SeekFrom, Write};
use std::path::Path;

use serde_json::Value;
use tokenizers::Tokenizer;

use rayon::prelude::*;

use crate::cpu_pack_file::{pack_pool, slice_as_bytes};
use crate::safetensors::{SafetensorsCheckpoint, bf16_to_f32, f16_to_f32, f32_to_f16};
use crate::whole_file::written_whole;

pub const QASR1_MAGIC: &[u8; 8] = b"QASR0001";
const HEADER_BYTES: usize = 65_536;
const ALIGN: u64 = 256;
const ENTRY_BYTES: usize = 84; // 64s + u64 + u64 + u32
const GROUP: usize = 32;
const JAIS_IM_END_ID: i32 = 250_019;

fn quantize_q4_rows(bits: &[u16], packed: &mut [u8], scales: &mut [u16], k: usize) {
    let groups_per_row = k / GROUP;
    let half_k = k / 2;
    let rows = scales.len() / groups_per_row;
    for r in 0..rows {
        let row_bits = &bits[r * k..(r + 1) * k];
        let row_packed = &mut packed[r * half_k..(r + 1) * half_k];
        let row_scales = &mut scales[r * groups_per_row..(r + 1) * groups_per_row];
        for g in 0..groups_per_row {
            let src = &row_bits[g * GROUP..(g + 1) * GROUP];
            let mut x = [0.0_f32; GROUP];
            let mut amax = 0.0_f32;
            for (dst, &b) in x.iter_mut().zip(src) {
                let v = bf16_to_f32(b);
                *dst = v;
                amax = amax.max(v.abs());
            }
            let mut scale = if amax > 0.0 { f32_to_f16(amax / 7.0) } else { f32_to_f16(1.0) };
            if scale == 0 {
                scale = f32_to_f16(1.0);
            }
            row_scales[g] = scale;
            let inv = 1.0_f32 / f16_to_f32(scale);
            let dst = &mut row_packed[g * (GROUP / 2)..(g + 1) * (GROUP / 2)];
            for j in 0..(GROUP / 2) {
                let lo = ((x[2 * j] * inv).round_ties_even().clamp(-8.0, 7.0) + 8.0) as u8;
                let hi = ((x[2 * j + 1] * inv).round_ties_even().clamp(-8.0, 7.0) + 8.0) as u8;
                dst[j] = lo | (hi << 4);
            }
        }
    }
}

/// Quantizes bf16 weights `[N][K]` (`K % 32 == 0`) to group-32 4-bit nibbles `[N][K/2]` (low nibble first)
/// and fp16 scales `[N][K/32]`, matching `jais_asr_pack.quantize_q4` bit-for-bit.
pub fn quantize_q4(bits: &[u16], n: usize, k: usize) -> (Vec<u8>, Vec<u16>) {
    assert_eq!(bits.len(), n * k);
    assert_eq!(k % GROUP, 0);
    let groups_per_row = k / GROUP;
    let half_k = k / 2;
    let mut packed = vec![0u8; n * half_k];
    let mut scales = vec![0u16; n * groups_per_row];

    if n < 64 {
        quantize_q4_rows(bits, &mut packed, &mut scales, k);
    } else {
        pack_pool().install(|| {
            packed.par_chunks_exact_mut(half_k).zip(scales.par_chunks_exact_mut(groups_per_row)).enumerate().for_each(
                |(r, (p_row, s_row))| {
                    quantize_q4_rows(&bits[r * k..(r + 1) * k], p_row, s_row, k);
                },
            );
        });
    }
    (packed, scales)
}

/// Builds the 18-int `config` host tensor read by `qasr.dll`'s `Cfg` for Jais-ASR.
pub fn engine_config(config: &Value) -> io::Result<[i32; 18]> {
    let audio = &config["audio_config"];
    let text = &config["text_config"];
    let req = |v: &Value, name: &str| -> io::Result<i32> {
        v.as_i64()
            .map(|n| n as i32)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, format!("missing {name}")))
    };
    let head_dim = req(&text["head_dim"], "text.head_dim")?;
    let rope_head_dim = text["rope_head_dim"].as_i64().unwrap_or(128) as i32;
    let d_model = req(&audio["d_model"], "audio.d_model")?;
    let enc_heads = req(&audio["encoder_attention_heads"], "audio.encoder_attention_heads")?;
    if head_dim != 128 || rope_head_dim != 128 || d_model / enc_heads != 64 {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "unsupported Jais-ASR head geometry"));
    }
    if text.get("attention_gate_func").is_some_and(|v| !v.is_null() && v.as_bool() != Some(false)) {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "unsupported attention_gate_func"));
    }
    let rope_theta = text["rope_parameters"]["rope_theta"]
        .as_f64()
        .or_else(|| text["rope_theta"].as_f64())
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "missing rope_theta"))? as f32;
    let eos0 = req(&config["eos_token_id"], "eos_token_id")?;
    let qk_norm = i32::from(text["query_key_norm"].as_bool().unwrap_or(false));
    let groups = req(&text["layernorm_num_groups"], "text.layernorm_num_groups")?;

    Ok([
        req(&audio["encoder_layers"], "audio.encoder_layers")?,
        d_model,
        enc_heads,
        req(&audio["encoder_ffn_dim"], "audio.encoder_ffn_dim")?,
        req(&audio["output_dim"], "audio.output_dim")?,
        req(&text["num_hidden_layers"], "text.num_hidden_layers")?,
        req(&text["hidden_size"], "text.hidden_size")?,
        req(&text["num_attention_heads"], "text.num_attention_heads")?,
        req(&text["num_key_value_heads"], "text.num_key_value_heads")?,
        req(&text["intermediate_size"], "text.intermediate_size")?,
        req(&text["vocab_size"], "text.vocab_size")?,
        eos0,
        JAIS_IM_END_ID,
        qk_norm,
        groups,
        1, // adapter
        1, // untied_head
        rope_theta.to_bits() as i32,
    ])
}

/// Jais-ASR chat template prefix and suffix around `<audio>`.
/// `code_switch = true` keeps English words in English instead of transliterating them to Arabic.
pub fn prompt_text(code_switch: bool) -> (String, String) {
    let system = if code_switch { "<|ifm|im_start|>system\n[Code-switch]<|ifm|im_end|>" } else { "" };
    (
        format!("<|ifm|begin_of_text|>{system}<|ifm|im_start|>user\n<audio>"),
        "</audio><|ifm|im_end|><|ifm|im_start|>assistant\n<ifm|think>\n</ifm|think>".to_owned(),
    )
}

/// Packs a Jais-ASR snapshot into `out` (`QASR0001`) atomically via `written_whole`.
pub fn pack(snapshot: &Path, out: &Path) -> io::Result<()> {
    let config_raw = fs::read_to_string(snapshot.join("config.json"))?;
    let config: Value = serde_json::from_str(&config_raw).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    let cfg_ints = engine_config(&config)?;
    let enc_layers = cfg_ints[0] as usize;
    let enc_width = cfg_ints[1] as usize;
    let dec_layers = cfg_ints[5] as usize;
    let vocab_size = cfg_ints[10] as usize;

    let ckpt = SafetensorsCheckpoint::open_snapshot(snapshot)?;
    let (offsets, blob) = read_gpt2_vocab(snapshot, vocab_size)?;
    let (prefix_ids, suffix_ids) = encode_prompt(snapshot, &prompt_text(true))?;

    written_whole(out, |staged| {
        let mut file = BufWriter::with_capacity(1 << 20, File::create(staged)?);
        let mut header = vec![0u8; HEADER_BYTES];
        let mut count = 0usize;
        let mut offset = HEADER_BYTES as u64;

        let mut push = |name: &str, bytes: &[u8], is_host: bool| -> io::Result<()> {
            file.seek(SeekFrom::Start(offset))?;
            file.write_all(bytes)?;
            let at = 12 + count * ENTRY_BYTES;
            assert!(at + ENTRY_BYTES <= HEADER_BYTES);
            let nb = name.as_bytes();
            header[at..at + nb.len()].copy_from_slice(nb);
            header[at + 64..at + 72].copy_from_slice(&offset.to_le_bytes());
            header[at + 72..at + 80].copy_from_slice(&(bytes.len() as u64).to_le_bytes());
            header[at + 80..at + 84].copy_from_slice(&u32::from(is_host).to_le_bytes());
            count += 1;
            offset = (offset + bytes.len() as u64).div_ceil(ALIGN) * ALIGN;
            Ok(())
        };

        // Audio encoder (bf16)
        let a = "model.audio_tower.";
        push("enc.conv1.w", slice_as_bytes(&ckpt.read_bf16(&format!("{a}conv2d1.weight"))?), false)?;
        push("enc.conv1.b", slice_as_bytes(&ckpt.read_bf16(&format!("{a}conv2d1.bias"))?), false)?;
        for idx in [2, 3] {
            let w_name = format!("{a}conv2d{idx}.weight");
            let shape = ckpt.shape(&w_name)?;
            let bits = ckpt.read_bf16(&w_name)?;
            let moved = channels_last_bf16(&bits, shape)?;
            push(&format!("enc.conv{idx}.w"), slice_as_bytes(&moved), false)?;
            push(
                &format!("enc.conv{idx}.b"),
                slice_as_bytes(&ckpt.read_bf16(&format!("{a}conv2d{idx}.bias"))?),
                false,
            )?;
        }
        let conv_out = ckpt.read_bf16(&format!("{a}conv_out.weight"))?;
        let conv_out_moved = reorder_conv_out_bf16(&conv_out, enc_width)?;
        push("enc.conv_out.w", slice_as_bytes(&conv_out_moved), false)?;
        push("enc.ln_post.w", slice_as_bytes(&ckpt.read_bf16(&format!("{a}ln_post.weight"))?), false)?;
        push("enc.ln_post.b", slice_as_bytes(&ckpt.read_bf16(&format!("{a}ln_post.bias"))?), false)?;

        for i in 0..enc_layers {
            let p = format!("{a}layers.{i}.");
            let s = format!("{p}self_attn.");
            let o = format!("enc.{i}.");
            push(
                &format!("{o}ln1.w"),
                slice_as_bytes(&ckpt.read_bf16(&format!("{p}self_attn_layer_norm.weight"))?),
                false,
            )?;
            push(
                &format!("{o}ln1.b"),
                slice_as_bytes(&ckpt.read_bf16(&format!("{p}self_attn_layer_norm.bias"))?),
                false,
            )?;
            let mut qkv_w = ckpt.read_bf16(&format!("{s}q_proj.weight"))?;
            qkv_w.extend_from_slice(&ckpt.read_bf16(&format!("{s}k_proj.weight"))?);
            qkv_w.extend_from_slice(&ckpt.read_bf16(&format!("{s}v_proj.weight"))?);
            let mut qkv_b = ckpt.read_bf16(&format!("{s}q_proj.bias"))?;
            qkv_b.extend_from_slice(&ckpt.read_bf16(&format!("{s}k_proj.bias"))?);
            qkv_b.extend_from_slice(&ckpt.read_bf16(&format!("{s}v_proj.bias"))?);
            push(&format!("{o}qkv.w"), slice_as_bytes(&qkv_w), false)?;
            push(&format!("{o}qkv.b"), slice_as_bytes(&qkv_b), false)?;
            push(&format!("{o}out.w"), slice_as_bytes(&ckpt.read_bf16(&format!("{s}out_proj.weight"))?), false)?;
            push(&format!("{o}out.b"), slice_as_bytes(&ckpt.read_bf16(&format!("{s}out_proj.bias"))?), false)?;
            push(
                &format!("{o}ln2.w"),
                slice_as_bytes(&ckpt.read_bf16(&format!("{p}final_layer_norm.weight"))?),
                false,
            )?;
            push(&format!("{o}ln2.b"), slice_as_bytes(&ckpt.read_bf16(&format!("{p}final_layer_norm.bias"))?), false)?;
            for fc in ["fc1", "fc2"] {
                push(&format!("{o}{fc}.w"), slice_as_bytes(&ckpt.read_bf16(&format!("{p}{fc}.weight"))?), false)?;
                push(&format!("{o}{fc}.b"), slice_as_bytes(&ckpt.read_bf16(&format!("{p}{fc}.bias"))?), false)?;
            }
        }

        // Projector + Adapter + Decoder final norm (bf16)
        let m = "model.embed_audio.";
        let d = "model.language_model.";
        for (dst, src) in [
            ("proj.1.w", format!("{a}proj1.weight")),
            ("proj.1.b", format!("{a}proj1.bias")),
            ("proj.2.w", format!("{a}proj2.weight")),
            ("proj.2.b", format!("{a}proj2.bias")),
            ("adapter.norm.w", format!("{m}norm.weight")),
            ("adapter.norm.b", format!("{m}norm.bias")),
            ("adapter.1.w", format!("{m}linear_1.weight")),
            ("adapter.1.b", format!("{m}linear_1.bias")),
            ("adapter.2.w", format!("{m}linear_2.weight")),
            ("adapter.2.b", format!("{m}linear_2.bias")),
            ("dec.norm", format!("{d}norm.weight")),
        ] {
            push(dst, slice_as_bytes(&ckpt.read_bf16(&src)?), false)?;
        }

        // Q4 decoder embed & untied head
        write_q4_tensor(&ckpt, &format!("{d}embed_tokens.weight"), "dec.embed", &mut push)?;
        write_q4_tensor(&ckpt, "lm_head.weight", "dec.head", &mut push)?;

        // Decoder layers
        for i in 0..dec_layers {
            let p = format!("{d}layers.{i}.");
            let s = format!("{p}self_attn.");
            push(
                &format!("dec.{i}.ln1"),
                slice_as_bytes(&ckpt.read_bf16(&format!("{p}input_layernorm.weight"))?),
                false,
            )?;
            push(
                &format!("dec.{i}.ln2"),
                slice_as_bytes(&ckpt.read_bf16(&format!("{p}post_attention_layernorm.weight"))?),
                false,
            )?;

            let q_shape = ckpt.shape(&format!("{s}q_proj.weight"))?;
            let k_dim = q_shape[1];
            let mut qkv = ckpt.read_bf16(&format!("{s}q_proj.weight"))?;
            qkv.extend_from_slice(&ckpt.read_bf16(&format!("{s}k_proj.weight"))?);
            qkv.extend_from_slice(&ckpt.read_bf16(&format!("{s}v_proj.weight"))?);
            let (q, sc) = quantize_q4(&qkv, qkv.len() / k_dim, k_dim);
            push(&format!("dec.{i}.qkv.q"), &q, false)?;
            push(&format!("dec.{i}.qkv.s"), slice_as_bytes(&sc), false)?;

            write_q4_tensor(&ckpt, &format!("{s}o_proj.weight"), &format!("dec.{i}.o"), &mut push)?;

            let g_shape = ckpt.shape(&format!("{p}mlp.gate_proj.weight"))?;
            let gk = g_shape[1];
            let mut gu = ckpt.read_bf16(&format!("{p}mlp.gate_proj.weight"))?;
            gu.extend_from_slice(&ckpt.read_bf16(&format!("{p}mlp.up_proj.weight"))?);
            let (q, sc) = quantize_q4(&gu, gu.len() / gk, gk);
            push(&format!("dec.{i}.gateup.q"), &q, false)?;
            push(&format!("dec.{i}.gateup.s"), slice_as_bytes(&sc), false)?;

            write_q4_tensor(&ckpt, &format!("{p}mlp.down_proj.weight"), &format!("dec.{i}.down"), &mut push)?;
        }

        // Host tensors
        push("vocab.offsets", slice_as_bytes(&offsets), true)?;
        push("vocab.bytes", &blob, true)?;
        push("prompt.prefix", slice_as_bytes(&prefix_ids), true)?;
        push("prompt.suffix", slice_as_bytes(&suffix_ids), true)?;
        push("config", slice_as_bytes(&cfg_ints), true)?;

        file.flush()?;
        file.get_ref().set_len(offset)?;
        header[..8].copy_from_slice(QASR1_MAGIC);
        header[8..12].copy_from_slice(&(count as u32).to_le_bytes());
        file.seek(SeekFrom::Start(0))?;
        file.write_all(&header)?;
        file.flush()
    })
}

fn write_q4_tensor<F>(ckpt: &SafetensorsCheckpoint, src: &str, dst: &str, push: &mut F) -> io::Result<()>
where
    F: FnMut(&str, &[u8], bool) -> io::Result<()>,
{
    let shape = ckpt.shape(src)?;
    if shape.len() != 2 {
        return Err(io::Error::new(io::ErrorKind::InvalidData, format!("{src} is not 2D")));
    }
    let bits = ckpt.read_bf16(src)?;
    let (q, s) = quantize_q4(&bits, shape[0], shape[1]);
    push(&format!("{dst}.q"), &q, false)?;
    push(&format!("{dst}.s"), slice_as_bytes(&s), false)
}

fn channels_last_bf16(bits: &[u16], shape: &[usize]) -> io::Result<Vec<u16>> {
    let [co, ci, ky, kx] = shape else {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "conv weight is not 4D"));
    };
    let spatial = ky * kx;
    let mut out = vec![0u16; co * spatial * ci];
    for o in 0..*co {
        for i in 0..*ci {
            for s in 0..spatial {
                out[(o * spatial + s) * ci + i] = bits[(o * ci + i) * spatial + s];
            }
        }
    }
    Ok(out)
}

fn reorder_conv_out_bf16(bits: &[u16], width: usize) -> io::Result<Vec<u16>> {
    let row = bits.len() / width;
    if row * width != bits.len() || !row.is_multiple_of(16) {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "conv_out shape mismatch"));
    }
    let channels = row / 16;
    let mut out = vec![0u16; bits.len()];
    for w in 0..width {
        for c in 0..channels {
            for f in 0..16 {
                out[w * row + f * channels + c] = bits[w * row + c * 16 + f];
            }
        }
    }
    Ok(out)
}

fn read_gpt2_vocab(snapshot: &Path, vocab_size: usize) -> io::Result<(Vec<u32>, Vec<u8>)> {
    let raw = fs::read(snapshot.join("tokenizer.json"))?;
    let tok: Value = serde_json::from_slice(&raw).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    let vocab = tok["model"]["vocab"]
        .as_object()
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "missing model.vocab"))?;
    let map = gpt2_byte_decoder();
    let mut pieces: Vec<Vec<u8>> = vec![Vec::new(); vocab_size];
    for (text, id_val) in vocab {
        let Some(id) = id_val.as_u64().map(|n| n as usize) else { continue };
        if id < vocab_size
            && let Some(bytes) = text.chars().map(|ch| map.get(&ch).copied()).collect::<Option<Vec<u8>>>()
        {
            pieces[id] = bytes;
        }
    }
    if let Some(added) = tok["added_tokens"].as_array() {
        for item in added {
            let Some(id) = item["id"].as_u64().map(|n| n as usize) else { continue };
            if id < vocab_size {
                let text = if item["special"] == true { "" } else { item["content"].as_str().unwrap_or("") };
                pieces[id] = text.as_bytes().to_vec();
            }
        }
    }
    let mut offsets = Vec::with_capacity(vocab_size + 1);
    let mut blob = Vec::new();
    for piece in pieces {
        offsets.push(blob.len() as u32);
        blob.extend_from_slice(&piece);
    }
    offsets.push(blob.len() as u32);
    Ok((offsets, blob))
}

fn gpt2_byte_decoder() -> HashMap<char, u8> {
    let is_shown = |b: &u8| matches!(b, b'!'..=b'~' | 0xA1..=0xAC | 0xAE..=0xFF);
    let shown = (0..=u8::MAX).filter(is_shown).map(|b| (char::from(b), b));
    let hidden =
        (0..=u8::MAX).filter(|b| !is_shown(b)).zip(256u32..).filter_map(|(b, cp)| Some((char::from_u32(cp)?, b)));
    shown.chain(hidden).collect()
}

fn encode_prompt(snapshot: &Path, (prefix, suffix): &(String, String)) -> io::Result<(Vec<i32>, Vec<i32>)> {
    let tok = Tokenizer::from_file(snapshot.join("tokenizer.json")).map_err(io::Error::other)?;
    let enc = |s: &str| -> io::Result<Vec<i32>> {
        let out = tok.encode_fast(s, false).map_err(io::Error::other)?;
        Ok(out.get_ids().iter().map(|&id| id as i32).collect())
    };
    Ok((enc(prefix)?, enc(suffix)?))
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;
    use crate::safetensors::f32_to_bf16;

    #[test]
    fn quantize_q4_packs_low_nibble_first_and_handles_zero_groups() {
        let mut bits = vec![0u16; 64]; // 1 row, 2 groups of 32
        bits[0] = f32_to_bf16(7.0);
        bits[1] = f32_to_bf16(-7.0);
        bits[2] = f32_to_bf16(3.5);
        bits[3] = f32_to_bf16(0.0);
        // Group 1 stays all zeros.

        let (packed, scales) = quantize_q4(&bits, 1, 64);
        assert_eq!(packed.len(), 32);
        assert_eq!(scales.len(), 2);
        assert_eq!(scales[0], f32_to_f16(1.0));
        assert_eq!(scales[1], f32_to_f16(1.0));

        // q[0] = +7 + 8 = 15, q[1] = -7 + 8 = 1 -> byte 0 = 15 | (1 << 4) = 0x1F
        assert_eq!(packed[0], 0x1F);
        // q[2] = round_ties_even(3.5) = 4 + 8 = 12, q[3] = 0 + 8 = 8 -> byte 1 = 12 | (8 << 4) = 0x8C
        assert_eq!(packed[1], 0x8C);
        // Zero group encodes every element as 0 + 8 = 8 -> 0x88.
        assert!(packed[16..32].iter().all(|&b| b == 0x88));
    }

    #[test]
    fn engine_config_encodes_18_ints_and_rope_theta_bits() {
        let cfg = json!({
            "eos_token_id": 250001,
            "audio_config": {
                "encoder_layers": 32, "d_model": 1280, "encoder_attention_heads": 20,
                "encoder_ffn_dim": 5120, "output_dim": 3584
            },
            "text_config": {
                "num_hidden_layers": 32, "hidden_size": 4096, "num_attention_heads": 32,
                "num_key_value_heads": 8, "head_dim": 128, "intermediate_size": 14336,
                "vocab_size": 250048, "query_key_norm": true, "layernorm_num_groups": 4,
                "rope_theta": 1_000_000.0
            }
        });
        let ints = engine_config(&cfg).unwrap();
        assert_eq!(ints[0..5], [32, 1280, 20, 5120, 3584]);
        assert_eq!(ints[5..11], [32, 4096, 32, 8, 14336, 250048]);
        assert_eq!(ints[11..17], [250001, 250019, 1, 4, 1, 1]);
        assert_eq!(f32::from_bits(ints[17] as u32), 1_000_000.0);
    }

    #[test]
    fn prompt_text_toggles_code_switch_system_turn() {
        let (p_cs, s_cs) = prompt_text(true);
        assert!(p_cs.contains("[Code-switch]"));
        assert!(p_cs.ends_with("<audio>"));
        assert!(s_cs.starts_with("</audio>"));

        let (p_plain, s_plain) = prompt_text(false);
        assert!(!p_plain.contains("[Code-switch]"));
        assert_eq!(s_cs, s_plain);
    }
}
