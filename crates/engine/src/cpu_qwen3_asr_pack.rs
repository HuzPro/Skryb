//! Packs a Qwen3-ASR download into `PKCPU002` for `qasr_cpu_{avx2,avxvnni,avx512}.dll`.
//!
//! Uses group-64 int8 blocks (shared with `cohere_pack`) with negated group sums and one fp32 scale per output.

use std::fs;
use std::io::{self, Seek, Write};
use std::path::Path;

use serde_json::Value;

use crate::cohere_pack::{interleave_halves, quantize_group64_chunk, write_group64_linear};
use crate::cpu_pack_file::{LoadError, PackWriter};
use crate::safetensors::SafetensorsCheckpoint;

fn ckpt_err(err: io::Error) -> LoadError {
    match err.kind() {
        io::ErrorKind::InvalidData | io::ErrorKind::UnexpectedEof => LoadError::Corrupt(err.to_string()),
        _ => LoadError::from_io(err),
    }
}

const CHANNELS: usize = 512; // 480 conv channels padded to whole groups of 64
const TOKENS_PER_CHUNK: usize = 13;
const ROWS_AT_ONCE: usize = 512;
const AUDIO: &str = "model.audio_tower.";
const TEXT: &str = "model.language_model.";
const PROJECTOR: &str = "model.multi_modal_projector.";
pub const EMBEDDING_KEY: &str = "model.language_model.embed_tokens.weight";

/// Computes Qwen3-ASR's `[length, channels]` per-chunk sinusoidal position embeddings in fp32.
pub fn sinusoids(length: usize, channels: usize) -> Vec<f32> {
    let half = channels / 2;
    let inc = (10_000.0_f64.ln() / (half - 1) as f64) as f32;
    let inv: Vec<f32> = (0..half).map(|i| (-inc * i as f32).exp()).collect();
    let mut out = vec![0.0_f32; length * channels];
    for pos in 0..length {
        let p = pos as f32;
        for (i, &w) in inv.iter().enumerate() {
            let angle = p * w;
            out[pos * channels + i] = angle.sin();
            out[pos * channels + half + i] = angle.cos();
        }
    }
    out
}

/// Packs a Qwen3-ASR snapshot into `PKCPU002` format for `qasr_cpu_*.dll`.
pub fn pack<W: Write + Seek>(snapshot: &Path, out: &mut PackWriter<W>) -> std::result::Result<(), LoadError> {
    let cfg_raw = fs::read_to_string(snapshot.join("config.json")).map_err(LoadError::from_io)?;
    let cfg: Value = serde_json::from_str(&cfg_raw).map_err(|e| LoadError::Corrupt(e.to_string()))?;
    let audio = &cfg["audio_config"];
    let text = &cfg["text_config"];
    let req = |v: &Value, name: &str| -> std::result::Result<i32, LoadError> {
        v.as_i64().map(|n| n as i32).ok_or_else(|| LoadError::Corrupt(format!("missing {name}")))
    };

    let rope_theta = text["rope_parameters"]["rope_theta"]
        .as_f64()
        .or_else(|| text["rope_theta"].as_f64())
        .ok_or_else(|| LoadError::Corrupt("missing rope_theta".into()))? as i32;
    let text_layers = req(&text["num_hidden_layers"], "text.num_hidden_layers")? as usize;
    let audio_layers = req(&audio["encoder_layers"], "audio.encoder_layers")? as usize;
    let d_model = req(&audio["d_model"], "audio.d_model")? as usize;

    let config_ints = [
        text_layers as i32,
        req(&text["hidden_size"], "text.hidden_size")?,
        req(&text["num_attention_heads"], "text.num_attention_heads")?,
        req(&text["num_key_value_heads"], "text.num_key_value_heads")?,
        req(&text["intermediate_size"], "text.intermediate_size")?,
        req(&text["vocab_size"], "text.vocab_size")?,
        audio_layers as i32,
        d_model as i32,
        req(&audio["encoder_attention_heads"], "audio.encoder_attention_heads")?,
        req(&audio["encoder_ffn_dim"], "audio.encoder_ffn_dim")?,
        rope_theta,
    ];
    out.tensor_i32("config", &config_ints)?;

    let ckpt = SafetensorsCheckpoint::open_snapshot(snapshot).map_err(ckpt_err)?;
    pack_convolutions(&ckpt, out)?;
    out.tensor_f32("sin13", &sinusoids(TOKENS_PER_CHUNK, d_model))?;

    for i in 0..audio_layers {
        pack_audio_layer(&ckpt, &format!("{AUDIO}layers.{i}."), &format!("A{i}."), out)?;
    }
    out.tensor_f32("post.w", &ckpt.read_f32(&format!("{AUDIO}ln_post.weight")).map_err(ckpt_err)?)?;
    out.tensor_f32("post.b", &ckpt.read_f32(&format!("{AUDIO}ln_post.bias")).map_err(ckpt_err)?)?;
    pack_dense(&ckpt, &format!("{PROJECTOR}linear_1"), "proj1", out)?;
    pack_dense(&ckpt, &format!("{PROJECTOR}linear_2"), "proj2", out)?;

    for i in 0..text_layers {
        pack_text_layer(&ckpt, &format!("{TEXT}layers.{i}."), &format!("T{i}."), out)?;
    }
    out.tensor_f32("norm", &ckpt.read_f32(&format!("{TEXT}norm.weight")).map_err(ckpt_err)?)?;
    pack_streamed_linear(&ckpt, EMBEDDING_KEY, "head", out)
}

fn pack_convolutions<W: Write + Seek>(
    ckpt: &SafetensorsCheckpoint,
    out: &mut PackWriter<W>,
) -> std::result::Result<(), LoadError> {
    let c1w = ckpt.read_f32(&format!("{AUDIO}conv2d1.weight")).map_err(ckpt_err)?;
    let c1_rows = c1w.len() / 9;
    let mut c1_t = vec![0.0_f32; c1w.len()];
    for r in 0..c1_rows {
        for c in 0..9 {
            c1_t[c * c1_rows + r] = c1w[r * 9 + c];
        }
    }
    out.tensor_f32("conv1.w", &c1_t)?;
    out.tensor_f32("conv1.b", &ckpt.read_f32(&format!("{AUDIO}conv2d1.bias")).map_err(ckpt_err)?)?;

    for i in [2, 3] {
        let w_name = format!("{AUDIO}conv2d{i}.weight");
        let shape = ckpt.shape(&w_name).map_err(ckpt_err)?.to_vec();
        let raw = ckpt.read_f32(&w_name).map_err(ckpt_err)?;
        let [co, ci, ky, kx] = shape.as_slice() else {
            return Err(LoadError::Corrupt(format!("{w_name} is not 4D")));
        };
        let spatial = ky * kx;
        let mut padded = vec![0.0_f32; co * spatial * CHANNELS];
        for o in 0..*co {
            for c in 0..*ci {
                for s in 0..spatial {
                    padded[(o * spatial + s) * CHANNELS + c] = raw[(o * ci + c) * spatial + s];
                }
            }
        }
        let bias = ckpt.read_f32(&format!("{AUDIO}conv2d{i}.bias")).map_err(ckpt_err)?;
        write_group64_linear(&format!("conv{i}"), &[(&padded, *co, spatial * CHANNELS)], Some(&bias), out)?;
    }

    let co_name = format!("{AUDIO}conv_out.weight");
    let co_shape = ckpt.shape(&co_name).map_err(ckpt_err)?.to_vec();
    let raw = ckpt.read_f32(&co_name).map_err(ckpt_err)?;
    let [outs, total_in] = co_shape.as_slice() else {
        return Err(LoadError::Corrupt("conv_out.weight is not 2D".into()));
    };
    let ci = total_in / 16;
    let mut padded = vec![0.0_f32; outs * 16 * CHANNELS];
    for o in 0..*outs {
        for c in 0..ci {
            for b in 0..16 {
                padded[(o * 16 + b) * CHANNELS + c] = raw[o * total_in + c * 16 + b];
            }
        }
    }
    write_group64_linear("conv_out", &[(&padded, *outs, 16 * CHANNELS)], None, out)
}

fn pack_audio_layer<W: Write + Seek>(
    ckpt: &SafetensorsCheckpoint,
    src: &str,
    dst: &str,
    out: &mut PackWriter<W>,
) -> std::result::Result<(), LoadError> {
    for (short, norm) in [("n1", "self_attn_layer_norm"), ("n2", "final_layer_norm")] {
        out.tensor_f32(&format!("{dst}{short}.w"), &ckpt.read_f32(&format!("{src}{norm}.weight")).map_err(ckpt_err)?)?;
        out.tensor_f32(&format!("{dst}{short}.b"), &ckpt.read_f32(&format!("{src}{norm}.bias")).map_err(ckpt_err)?)?;
    }
    let mut qkv_parts = Vec::with_capacity(3);
    let mut qkv_bias = Vec::new();
    for x in ['q', 'k', 'v'] {
        let w_name = format!("{src}self_attn.{x}_proj.weight");
        let shape = ckpt.shape(&w_name).map_err(ckpt_err)?.to_vec();
        let data = ckpt.read_f32(&w_name).map_err(ckpt_err)?;
        qkv_parts.push((data, shape[0], shape[1]));
        qkv_bias.extend_from_slice(&ckpt.read_f32(&format!("{src}self_attn.{x}_proj.bias")).map_err(ckpt_err)?);
    }
    let refs: Vec<(&[f32], usize, usize)> = qkv_parts.iter().map(|(d, r, c)| (d.as_slice(), *r, *c)).collect();
    write_group64_linear(&format!("{dst}qkv"), &refs, Some(&qkv_bias), out)?;
    pack_dense(ckpt, &format!("{src}self_attn.out_proj"), &format!("{dst}out"), out)?;
    pack_dense(ckpt, &format!("{src}fc1"), &format!("{dst}fc1"), out)?;
    pack_dense(ckpt, &format!("{src}fc2"), &format!("{dst}fc2"), out)
}

fn pack_text_layer<W: Write + Seek>(
    ckpt: &SafetensorsCheckpoint,
    src: &str,
    dst: &str,
    out: &mut PackWriter<W>,
) -> std::result::Result<(), LoadError> {
    for (short, norm) in [
        ("n1", "input_layernorm"),
        ("n2", "post_attention_layernorm"),
        ("qn", "self_attn.q_norm"),
        ("kn", "self_attn.k_norm"),
    ] {
        out.tensor_f32(&format!("{dst}{short}"), &ckpt.read_f32(&format!("{src}{norm}.weight")).map_err(ckpt_err)?)?;
    }
    let mut qkv_parts = Vec::with_capacity(3);
    for x in ['q', 'k', 'v'] {
        let w_name = format!("{src}self_attn.{x}_proj.weight");
        let shape = ckpt.shape(&w_name).map_err(ckpt_err)?.to_vec();
        let data = ckpt.read_f32(&w_name).map_err(ckpt_err)?;
        qkv_parts.push((data, shape[0], shape[1]));
    }
    let refs: Vec<(&[f32], usize, usize)> = qkv_parts.iter().map(|(d, r, c)| (d.as_slice(), *r, *c)).collect();
    write_group64_linear(&format!("{dst}qkv"), &refs, None, out)?;

    let o_name = format!("{src}self_attn.o_proj.weight");
    let o_shape = ckpt.shape(&o_name).map_err(ckpt_err)?.to_vec();
    let o_data = ckpt.read_f32(&o_name).map_err(ckpt_err)?;
    write_group64_linear(&format!("{dst}out"), &[(&o_data, o_shape[0], o_shape[1])], None, out)?;

    // SwiGLU: up_proj first, gate_proj second, interleaved 32 rows each per 64-row block.
    let up_name = format!("{src}mlp.up_proj.weight");
    let gate_name = format!("{src}mlp.gate_proj.weight");
    let up_shape = ckpt.shape(&up_name).map_err(ckpt_err)?.to_vec();
    let up = ckpt.read_f32(&up_name).map_err(ckpt_err)?;
    let gate = ckpt.read_f32(&gate_name).map_err(ckpt_err)?;
    let gu = interleave_halves(&up, &gate, up_shape[0], up_shape[1])?;
    write_group64_linear(&format!("{dst}gu"), &[(&gu, up_shape[0] * 2, up_shape[1])], None, out)?;

    let d_name = format!("{src}mlp.down_proj.weight");
    let d_shape = ckpt.shape(&d_name).map_err(ckpt_err)?.to_vec();
    let d_data = ckpt.read_f32(&d_name).map_err(ckpt_err)?;
    write_group64_linear(&format!("{dst}down"), &[(&d_data, d_shape[0], d_shape[1])], None, out)
}

fn pack_dense<W: Write + Seek>(
    ckpt: &SafetensorsCheckpoint,
    src: &str,
    dst: &str,
    out: &mut PackWriter<W>,
) -> std::result::Result<(), LoadError> {
    let w_name = format!("{src}.weight");
    let shape = ckpt.shape(&w_name).map_err(ckpt_err)?.to_vec();
    let data = ckpt.read_f32(&w_name).map_err(ckpt_err)?;
    let bias = ckpt.read_f32(&format!("{src}.bias")).map_err(ckpt_err)?;
    write_group64_linear(dst, &[(&data, shape[0], shape[1])], Some(&bias), out)
}

/// Streams a large matrix (such as the 151,936-row LM head) in 512-row chunks to keep memory bounded.
fn pack_streamed_linear<W: Write + Seek>(
    ckpt: &SafetensorsCheckpoint,
    src: &str,
    dst: &str,
    out: &mut PackWriter<W>,
) -> std::result::Result<(), LoadError> {
    let shape = ckpt.shape(src).map_err(ckpt_err)?.to_vec();
    if shape.len() != 2 {
        return Err(LoadError::Corrupt(format!("{src} is not 2D")));
    }
    let (rows, cols) = (shape[0], shape[1]);
    let mut all_z: Vec<i16> = Vec::new();
    let mut all_s: Vec<f32> = Vec::new();
    out.begin(&format!("{dst}.q"))?;
    let mut r = 0;
    while r < rows {
        let take = ROWS_AT_ONCE.min(rows - r);
        let chunk = ckpt.read_f32_rows(src, r, r + take).map_err(ckpt_err)?;
        let (q, z, s) = quantize_group64_chunk(&chunk, take, cols);
        out.add_i8(&q)?;
        all_z.extend_from_slice(&z);
        all_s.extend_from_slice(&s);
        r += take;
    }
    out.tensor_i16(&format!("{dst}.z"), &all_z)?;
    out.tensor_f32(&format!("{dst}.s"), &all_s)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cpu_pack_file::{PackView, packed_once};

    #[test]
    fn group64_qwen_pack_round_trips_within_half_step_and_negated_group_sums() {
        let dir = std::env::temp_dir().join(format!("skryb-cpuqwen-pack-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        for (outputs, inputs) in [(64usize, 64usize), (200, 100), (3, 1)] {
            let mut w = vec![0.0_f32; outputs * inputs];
            let mut seed = (outputs as u64 + 17).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            for v in &mut w {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                *v = (((seed >> 40) as f32 / (1u64 << 24) as f32) - 0.5) * 0.4;
            }
            w[..inputs].fill(0.0); // zero row
            let split = outputs.min(128);
            let p1 = &w[..split * inputs];
            let p2 = &w[split * inputs..];
            let bias = vec![1.0_f32; outputs];

            let file = dir.join(format!("p_{outputs}_{inputs}.bin"));
            packed_once(&file, |pw| {
                if outputs > split {
                    write_group64_linear("p", &[(p1, split, inputs), (p2, outputs - split, inputs)], Some(&bias), pw)
                } else {
                    write_group64_linear("p", &[(p1, split, inputs)], Some(&bias), pw)
                }
            })
            .unwrap();

            let view = PackView::open(&file).unwrap();
            let q_blocks = view.read_i8("p.q").unwrap();
            let s = view.read_f32("p.s").unwrap();
            let z = view.read_i16("p.z").unwrap();

            let blocks = outputs.div_ceil(64);
            let groups = inputs.div_ceil(64);
            let steps = groups * 16;

            for b in 0..blocks {
                for o in 0..64 {
                    let row = b * 64 + o;
                    if row < outputs {
                        for c in 0..inputs {
                            let step = c / 4;
                            let k = c % 4;
                            let qv = q_blocks[((b * steps + step) * 64 + o) * 4 + k];
                            let approx = qv as f32 * s[row];
                            assert!((approx - w[row * inputs + c]).abs() <= s[row] / 2.0 + 1e-6);
                        }
                    }
                    for g in 0..groups {
                        let mut sum = 0i32;
                        for j in 0..64 {
                            let col = g * 64 + j;
                            let step = col / 4;
                            let k = col % 4;
                            sum += i32::from(q_blocks[((b * steps + step) * 64 + o) * 4 + k]);
                        }
                        assert_eq!(z[(b * groups + g) * 64 + o], (-sum) as i16);
                    }
                }
            }
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn sinusoids_have_expected_shape_and_unit_circle_values() {
        let s = sinusoids(TOKENS_PER_CHUNK, 128);
        assert_eq!(s.len(), TOKENS_PER_CHUNK * 128);
        // Position 0: sin(0)=0, cos(0)=1.
        assert!(s[..64].iter().all(|&v| v == 0.0));
        assert!(s[64..128].iter().all(|&v| (v - 1.0).abs() < 1e-6));
    }
}
