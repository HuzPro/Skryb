//! Cohere Transcribe 2.0 & 2.0 Nano encoder layer IR v11 graph builder from `PKCPU002` packs.

use std::collections::BTreeMap;
use std::path::Path;

use crate::graph::{IrGraph, OutputPort, SerializedIr};
use crate::runtime::ElementType;
use crate::safetensors::PackFile;
use crate::{OpenVinoError, Result};

pub const X_SCALE: f32 = 1.0 / 64.0;
pub const VERSION: i64 = 1;

/// Single tensor belonging to one Cohere encoder layer (`i8` matrix or `f32` scale/bias/norm/taps).
#[derive(Clone, Debug)]
pub enum LayerTensor {
    I8 { shape: Vec<usize>, data: Vec<i8> },
    F32 { shape: Vec<usize>, data: Vec<f32> },
}

impl LayerTensor {
    pub fn shape(&self) -> &[usize] {
        match self {
            Self::I8 { shape, .. } | Self::F32 { shape, .. } => shape,
        }
    }

    pub fn is_i8(&self) -> bool {
        matches!(self, Self::I8 { .. })
    }
}

/// Cohere encoder layers extracted from a `PKCPU002` pack file.
#[derive(Debug)]
pub struct CohereLayers {
    pack: PackFile,
    pub count: usize,
    pub width: usize,
    pub heads: usize,
    pub eps: f32,
    pub theta: f32,
}

impl CohereLayers {
    pub fn open(packed: &Path) -> Result<Self> {
        let pack = PackFile::open(packed)?;
        let config = pack.i32_slice("config")?;
        if config.len() < 11 {
            return Err(OpenVinoError::damaged_model("Cohere pack config tensor is too short."));
        }
        let count = config[6] as usize;
        let width = config[7] as usize;
        let heads = config[8] as usize;
        let eps = f32::from_bits(config[10] as u32);
        let thetas = pack.f32_slice("thetas")?;
        let theta = *thetas.first().ok_or_else(|| OpenVinoError::damaged_model("Cohere pack missing thetas."))?;
        Ok(Self { pack, count, width, heads, eps, theta })
    }

    /// Extracts all named weight tensors for one encoder layer in the exact scaling expected by the fp16 graph.
    pub fn weights(&self, layer: usize) -> Result<BTreeMap<String, LayerTensor>> {
        let source = format!("A{layer}.");
        let mut out = BTreeMap::new();
        self.insert_feed_forward(&source, "ff1", &mut out)?;
        self.insert_attention(&source, &mut out)?;
        self.insert_convolution(&source, &mut out)?;
        self.insert_feed_forward(&source, "ff2", &mut out)?;
        Ok(out)
    }

    /// Builds an IR v11 graph for `rows` audio frames.
    ///
    /// When `layers` is `None`, builds a single reusable layer taking its weights as graph `Parameter`
    /// inputs (for NPU ping-pong execution). When `Some(indices)`, embeds those layers' weights as
    /// `Constant`s inside one multi-layer graph.
    pub fn build_graph(&self, rows: usize, layers: Option<&[usize]>) -> Result<SerializedIr> {
        let as_inputs = layers.is_none();
        let layer_ids: Vec<usize> = match layers {
            Some(ids) => ids.to_vec(),
            None => vec![0],
        };

        let mut g = IrGraph::new("cohere-layers");
        let x_in = g.parameter(&[1, rows as i64, self.width as i64], ElementType::F16, "x");
        let heard_in = g.parameter(&[1, rows as i64], ElementType::F16, "heard");

        let mut x = g.convert(x_in, ElementType::F32);
        let heard = g.convert(heard_in, ElementType::F32);
        let keep = g.reshape_static(heard, &[1, rows as i64, 1], false);
        let heard_4d = g.reshape_static(heard, &[1, 1, 1, rows as i64], false);
        let half_thresh = g.scalar_f32(0.5);
        let is_key = g.greater(heard_4d, half_thresh);

        let head = self.width / self.heads;
        let (cos_vals, sin_vals) = rope_tables(rows, head, self.theta);
        let cos = g.constant_f32(&[1, 1, rows, head], &cos_vals);
        let sin = g.constant_f32(&[1, 1, rows, head], &sin_vals);
        let minus_inf = g.scalar_f32(f32::NEG_INFINITY);
        let att_scale = g.scalar_f32((head as f32).powf(-0.5));

        for layer_idx in layer_ids {
            let weights = self.weights(layer_idx)?;
            let mut w_ports: BTreeMap<String, OutputPort> = BTreeMap::new();
            for (name, tensor) in &weights {
                let port = if as_inputs {
                    let shape_i64: Vec<i64> = tensor.shape().iter().map(|&d| d as i64).collect();
                    let elem = if tensor.is_i8() { ElementType::I8 } else { ElementType::F16 };
                    let p = g.parameter(&shape_i64, elem, name);
                    if tensor.is_i8() {
                        g.convert_keep_compressed(p, ElementType::F32)
                    } else {
                        g.convert(p, ElementType::F32)
                    }
                } else {
                    match tensor {
                        LayerTensor::I8 { shape, data } => {
                            let c = g.constant_i8(shape, data);
                            g.convert_keep_compressed(c, ElementType::F32)
                        }
                        LayerTensor::F32 { shape, data } => g.constant_f32(shape, data),
                    }
                };
                w_ports.insert(name.clone(), port);
            }

            let ff1 = self.emit_feed_forward(&mut g, x, &w_ports, "ff1");
            x = g.add(x, ff1);
            let att = self.emit_attention(&mut g, x, &w_ports, rows, head, cos, sin, is_key, att_scale, minus_inf);
            x = g.add(x, att);
            let conv = self.emit_convolution(&mut g, x, &w_ports, keep);
            x = g.add(x, conv);
            let ff2 = self.emit_feed_forward(&mut g, x, &w_ports, "ff2");
            x = g.add(x, ff2);
        }

        let out_f16 = g.convert(x, ElementType::F16);
        g.set_tensor_name(out_f16, "y");
        g.result(out_f16);
        Ok(g.serialize())
    }

    fn emit_linear(
        &self,
        g: &mut IrGraph,
        x: OutputPort,
        w: &BTreeMap<String, OutputPort>,
        name: &str,
        share: f32,
    ) -> OutputPort {
        let weight = g.multiply(w[name], w[&format!("{name}.s")]);
        let mut y = g.matmul(x, weight, false, true);
        if (share - 1.0).abs() > f32::EPSILON {
            let s = g.scalar_f32(share);
            y = g.multiply(y, s);
        }
        if let Some(&b) = w.get(&format!("{name}.b")) {
            y = g.add(y, b);
        }
        y
    }

    fn emit_norm_x(&self, g: &mut IrGraph, x: OutputPort, weight: OutputPort) -> OutputPort {
        g.rms_with_weight(x, weight, self.eps * X_SCALE * X_SCALE)
    }

    fn emit_feed_forward(
        &self,
        g: &mut IrGraph,
        x: OutputPort,
        w: &BTreeMap<String, OutputPort>,
        name: &str,
    ) -> OutputPort {
        let h = self.emit_norm_x(g, x, w[&format!("{name}.n")]);
        let gate_lin = self.emit_linear(g, h, w, &format!("{name}.gate"), 1.0);
        let gate = g.swish(gate_lin);
        let up = self.emit_linear(g, h, w, &format!("{name}.up"), 1.0);
        let prod = g.multiply(gate, up);
        self.emit_linear(g, prod, w, &format!("{name}.down"), 1.0)
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_attention(
        &self,
        g: &mut IrGraph,
        x: OutputPort,
        w: &BTreeMap<String, OutputPort>,
        rows: usize,
        head: usize,
        cos: OutputPort,
        sin: OutputPort,
        is_key: OutputPort,
        att_scale: OutputPort,
        minus_inf: OutputPort,
    ) -> OutputPort {
        let h = self.emit_norm_x(g, x, w["att.n"]);
        let apart = |g: &mut IrGraph, t: OutputPort| {
            let r = g.reshape_static(t, &[1, rows as i64, self.heads as i64, head as i64], false);
            g.transpose(r, &[0, 2, 1, 3])
        };
        let q0 = self.emit_linear(g, h, w, "att.q", 1.0);
        let k0 = self.emit_linear(g, h, w, "att.k", 1.0);
        let v0 = self.emit_linear(g, h, w, "att.v", 1.0);
        let q_heads = apart(g, q0);
        let k_heads = apart(g, k0);
        let v_heads = apart(g, v0);

        let q_norm = g.rms_with_weight(q_heads, w["att.qn"], self.eps);
        let k_norm = g.rms_with_weight(k_heads, w["att.kn"], self.eps);
        let q_rot = g.rotate(q_norm, cos, sin, head);
        let k_rot = g.rotate(k_norm, cos, sin, head);

        let raw_scores = g.matmul(q_rot, k_rot, false, true);
        let scaled = g.multiply(raw_scores, att_scale);
        let masked = g.select(is_key, scaled, minus_inf);
        let probs = g.softmax(masked, 3);
        let mixed = g.matmul(probs, v_heads, false, false);
        let merged_t = g.transpose(mixed, &[0, 2, 1, 3]);
        let merged = g.reshape_static(merged_t, &[1, rows as i64, self.width as i64], false);
        self.emit_linear(g, merged, w, "att.out", X_SCALE)
    }

    fn emit_convolution(
        &self,
        g: &mut IrGraph,
        x: OutputPort,
        w: &BTreeMap<String, OutputPort>,
        keep: OutputPort,
    ) -> OutputPort {
        let h = self.emit_norm_x(g, x, w["conv.n"]);
        let sound = self.emit_linear(g, h, w, "conv.sound", 1.0);
        let gate_lin = self.emit_linear(g, h, w, "conv.gate", 1.0);
        let gate = g.sigmoid(gate_lin);
        let gated = g.multiply(sound, gate);
        let masked = g.multiply(gated, keep);
        let transposed = g.transpose(masked, &[0, 2, 1]);
        let taps = w["conv.taps"];
        let kernel = g.port_shape(taps)[3] as usize;
        let pad = kernel / 2;
        let mixed = g.group_convolution(transposed, taps, &[1], &[pad], &[pad], &[1]);
        let biased = g.add(mixed, w["conv.taps.b"]);
        let act = g.swish(biased);
        let back = g.transpose(act, &[0, 2, 1]);
        self.emit_linear(g, back, w, "conv.out", 1.0 / 8.0)
    }

    fn insert_feed_forward(&self, source: &str, name: &str, out: &mut BTreeMap<String, LayerTensor>) -> Result<()> {
        let (rows, total_rows, scales, bias) = self.pack.unpacked(&format!("{source}{name}.gu"), self.width, true)?;
        let bias = bias.ok_or_else(|| OpenVinoError::damaged_model(format!("Missing bias for {source}{name}.gu")))?;
        let middle = total_rows / 2;
        let (down, down_rows, down_scales, down_bias) =
            self.pack.unpacked(&format!("{source}{name}.down"), middle, false)?;
        let down_bias =
            down_bias.ok_or_else(|| OpenVinoError::damaged_model(format!("Missing bias for {source}{name}.down")))?;

        let norm = self.pack.f32_slice(&format!("{source}{name}.n"))?;
        out.insert(format!("{name}.n"), LayerTensor::F32 { shape: vec![norm.len()], data: norm });

        let up_q = rows[..middle * self.width].to_vec();
        let up_s: Vec<f32> = scales[..middle].iter().map(|s| s / 8.0).collect();
        let up_b: Vec<f32> = bias[..middle].iter().map(|b| b / 8.0).collect();
        insert_matrix(out, &format!("{name}.up"), up_q, middle, self.width, up_s, Some(up_b));

        let gate_q = rows[middle * self.width..].to_vec();
        let gate_s = scales[middle..].to_vec();
        let gate_b = bias[middle..].to_vec();
        insert_matrix(out, &format!("{name}.gate"), gate_q, middle, self.width, gate_s, Some(gate_b));

        let down_s: Vec<f32> = down_scales.iter().map(|s| s / 8.0).collect();
        let down_b: Vec<f32> = down_bias.iter().map(|b| b * X_SCALE).collect();
        insert_matrix(out, &format!("{name}.down"), down, down_rows, middle, down_s, Some(down_b));
        Ok(())
    }

    fn insert_attention(&self, source: &str, out: &mut BTreeMap<String, LayerTensor>) -> Result<()> {
        let (rows, _, scales, _) = self.pack.unpacked(&format!("{source}att.in"), self.width, false)?;
        let (out_q, out_rows, out_scales, out_bias) =
            self.pack.unpacked(&format!("{source}att.out"), self.width, false)?;
        let out_bias =
            out_bias.ok_or_else(|| OpenVinoError::damaged_model(format!("Missing bias for {source}att.out")))?;
        for norm in ["n", "qn", "kn"] {
            let v = self.pack.f32_slice(&format!("{source}att.{norm}"))?;
            out.insert(format!("att.{norm}"), LayerTensor::F32 { shape: vec![v.len()], data: v });
        }
        let w = self.width;
        insert_matrix(out, "att.q", rows[..w * w].to_vec(), w, w, scales[..w].to_vec(), None);
        insert_matrix(out, "att.k", rows[w * w..2 * w * w].to_vec(), w, w, scales[w..2 * w].to_vec(), None);
        let v_s: Vec<f32> = scales[2 * w..3 * w].iter().map(|s| s / 16.0).collect();
        insert_matrix(out, "att.v", rows[2 * w * w..3 * w * w].to_vec(), w, w, v_s, None);
        let out_s: Vec<f32> = out_scales.iter().map(|s| s * 16.0).collect();
        let out_b: Vec<f32> = out_bias.iter().map(|b| b * X_SCALE).collect();
        insert_matrix(out, "att.out", out_q, out_rows, w, out_s, Some(out_b));
        Ok(())
    }

    fn insert_convolution(&self, source: &str, out: &mut BTreeMap<String, LayerTensor>) -> Result<()> {
        let (rows, total_rows, scales, bias) = self.pack.unpacked(&format!("{source}pw1"), self.width, true)?;
        let bias = bias.ok_or_else(|| OpenVinoError::damaged_model(format!("Missing bias for {source}pw1")))?;
        let half = total_rows / 2;
        let (out_q, out_rows, out_scales, out_bias) = self.pack.unpacked(&format!("{source}pw2"), self.width, false)?;
        let out_bias = out_bias.ok_or_else(|| OpenVinoError::damaged_model(format!("Missing bias for {source}pw2")))?;

        let norm = self.pack.f32_slice(&format!("{source}conv.n"))?;
        out.insert("conv.n".into(), LayerTensor::F32 { shape: vec![norm.len()], data: norm });
        insert_matrix(
            out,
            "conv.sound",
            rows[..half * self.width].to_vec(),
            half,
            self.width,
            scales[..half].to_vec(),
            Some(bias[..half].to_vec()),
        );
        insert_matrix(
            out,
            "conv.gate",
            rows[half * self.width..].to_vec(),
            half,
            self.width,
            scales[half..].to_vec(),
            Some(bias[half..].to_vec()),
        );

        let dw_w = self.pack.f32_slice(&format!("{source}dw.w"))?;
        let kernel = dw_w.len() / self.width;
        // dw.w is stored as [kernel, width]; transpose to [width, 1, 1, kernel] for GroupConvolution.
        let mut taps = vec![0.0_f32; self.width * kernel];
        for k in 0..kernel {
            for c in 0..self.width {
                taps[c * kernel + k] = dw_w[k * self.width + c];
            }
        }
        out.insert("conv.taps".into(), LayerTensor::F32 { shape: vec![self.width, 1, 1, kernel], data: taps });
        let dw_b = self.pack.f32_slice(&format!("{source}dw.b"))?;
        out.insert("conv.taps.b".into(), LayerTensor::F32 { shape: vec![1, self.width, 1], data: dw_b });

        let out_s: Vec<f32> = out_scales.iter().map(|s| s / 8.0).collect();
        let out_b: Vec<f32> = out_bias.iter().map(|b| b * X_SCALE).collect();
        insert_matrix(out, "conv.out", out_q, out_rows, self.width, out_s, Some(out_b));
        Ok(())
    }
}

fn insert_matrix(
    out: &mut BTreeMap<String, LayerTensor>,
    name: &str,
    rows: Vec<i8>,
    num_rows: usize,
    inputs: usize,
    scales: Vec<f32>,
    bias: Option<Vec<f32>>,
) {
    out.insert(name.to_owned(), LayerTensor::I8 { shape: vec![num_rows, inputs], data: rows });
    out.insert(format!("{name}.s"), LayerTensor::F32 { shape: vec![num_rows, 1], data: scales });
    if let Some(b) = bias {
        let len = b.len();
        out.insert(format!("{name}.b"), LayerTensor::F32 { shape: vec![1, 1, len], data: b });
    }
}

fn rope_tables(rows: usize, head: usize, theta: f32) -> (Vec<f32>, Vec<f32>) {
    let half = head / 2;
    let inv: Vec<f64> = (0..half).map(|i| (theta as f64).powf(-2.0 * i as f64 / head as f64)).collect();
    let mut cos = vec![0.0_f32; rows * head];
    let mut sin = vec![0.0_f32; rows * head];
    for r in 0..rows {
        for (i, &rate) in inv.iter().enumerate() {
            let angle = r as f64 * rate;
            let (s, c) = angle.sin_cos();
            cos[r * head + i] = c as f32;
            cos[r * head + half + i] = c as f32;
            sin[r * head + i] = s as f32;
            sin[r * head + half + i] = s as f32;
        }
    }
    (cos, sin)
}

#[cfg(test)]
pub(crate) fn write_tiny_cohere_pack(path: &Path, layers: usize, width: usize, heads: usize) {
    use crate::safetensors::PackWriter;

    let mut w = PackWriter::new();
    let eps_bits = (1e-6_f32 * 64.0 * 64.0).to_bits() as i32;
    w.tensor_i32(
        "config",
        &[
            1,
            width as i32,
            heads as i32,
            heads as i32,
            width as i32,
            16,
            layers as i32,
            width as i32,
            heads as i32,
            width as i32,
            eps_bits,
        ],
    );
    w.tensor_f32("thetas", &[10_000.0, 10_000.0]);
    w.tensor_bytes("vocab", b"[\"<|endoftext|>\"]".to_vec());

    let zeros_i8 = |r: usize, c: usize| vec![1_i8; r * c];
    let ones = |n: usize| vec![1.0_f32; n];
    let zeros = |n: usize| vec![0.0_f32; n];

    for l in 0..layers {
        let p = format!("A{l}.");
        for ff in ["ff1", "ff2"] {
            w.tensor_f32(format!("{p}{ff}.n"), &ones(width));
            w.packed_matrix(
                &format!("{p}{ff}.gu"),
                &zeros_i8(2 * width, width),
                2 * width,
                width,
                &ones(2 * width),
                Some(&zeros(2 * width)),
                true,
            )
            .unwrap();
            w.packed_matrix(
                &format!("{p}{ff}.down"),
                &zeros_i8(width, width),
                width,
                width,
                &ones(width),
                Some(&zeros(width)),
                false,
            )
            .unwrap();
        }
        w.tensor_f32(format!("{p}att.n"), &ones(width));
        w.tensor_f32(format!("{p}att.qn"), &ones(width / heads));
        w.tensor_f32(format!("{p}att.kn"), &ones(width / heads));
        w.packed_matrix(
            &format!("{p}att.in"),
            &zeros_i8(3 * width, width),
            3 * width,
            width,
            &ones(3 * width),
            None,
            false,
        )
        .unwrap();
        w.packed_matrix(
            &format!("{p}att.out"),
            &zeros_i8(width, width),
            width,
            width,
            &ones(width),
            Some(&zeros(width)),
            false,
        )
        .unwrap();
        w.tensor_f32(format!("{p}conv.n"), &ones(width));
        w.packed_matrix(
            &format!("{p}pw1"),
            &zeros_i8(2 * width, width),
            2 * width,
            width,
            &ones(2 * width),
            Some(&zeros(2 * width)),
            true,
        )
        .unwrap();
        w.tensor_f32(format!("{p}dw.w"), &ones(9 * width));
        w.tensor_f32(format!("{p}dw.b"), &zeros(width));
        w.packed_matrix(
            &format!("{p}pw2"),
            &zeros_i8(width, width),
            width,
            width,
            &ones(width),
            Some(&zeros(width)),
            false,
        )
        .unwrap();
    }
    w.write_to(path).unwrap();
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::validate_ir;

    #[test]
    fn cohere_single_layer_and_whole_graphs_validate_with_fp16_io_and_int8_weights() {
        let dir = std::env::temp_dir().join(format!("skryb-ov-cohere-g-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let pack_path = dir.join("cohere.bin");
        write_tiny_cohere_pack(&pack_path, 2, 64, 4);

        let layers = CohereLayers::open(&pack_path).unwrap();
        assert_eq!((layers.count, layers.width, layers.heads), (2, 64, 4));

        // Single-layer mode takes weights as parameters (ping-pong NPU mode).
        let single_ir = layers.build_graph(32, None).unwrap();
        let single_info = validate_ir(&single_ir).unwrap();
        assert_eq!(single_info.parameters["x"], vec![1, 32, 64]);
        assert_eq!(single_info.parameters["heard"], vec![1, 32]);
        assert!(single_info.parameters.contains_key("ff1.up"));
        assert!(single_info.parameters.contains_key("att.q"));
        assert!(single_info.parameters.contains_key("conv.taps"));
        assert_eq!(single_info.results, 1);

        // Whole-graph mode bakes all layers' weights as constants.
        let whole_ir = layers.build_graph(32, Some(&[0, 1])).unwrap();
        let whole_info = validate_ir(&whole_ir).unwrap();
        assert_eq!(whole_info.parameters.len(), 2);
        assert!(whole_info.int8_constants >= 26);
        assert_eq!(whole_info.op_counts.get("Split").copied().unwrap_or(0), 0);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
