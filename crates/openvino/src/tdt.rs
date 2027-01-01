//! Greedy TDT decoder via OpenVINO CPU graphs, `tdt_cpu.dll` FFI, or pure-Rust fp32 fallback, plus Slaney log-mel features.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::ffi::{CStr, c_float, c_int, c_void};
use std::path::Path;
use std::sync::Arc;

use windows::Win32::Foundation::{FreeLibrary, HMODULE};
use windows::Win32::System::LibraryLoader::{
    GetProcAddress, LOAD_LIBRARY_SEARCH_DEFAULT_DIRS, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR, LoadLibraryExW,
};
use windows::core::{HSTRING, PCSTR};

use crate::devices::CPU;
use crate::graph::{IrGraph, SerializedIr};
use crate::int8_weights::int8_rows;
use crate::runtime::{ElementType, OpenVinoRuntime, OvInferRequest, PropertyValue, TensorData};
use crate::{OpenVinoError, Result, SAMPLE_RATE};

pub const HIDDEN: usize = 640;
pub const TOKENS_WITH_BLANK: usize = 8193;
pub const BLANK_TOKEN: usize = 8192;
pub const DURATION_COUNT: usize = 5;
pub const DURATIONS: [usize; DURATION_COUNT] = [0, 1, 2, 3, 4];
pub const MAX_SYMBOLS_PER_FRAME: usize = 10;

const N_FFT: usize = 512;
const HOP: usize = 160;
const WIN: usize = 400;
const N_MELS: usize = 128;
const PREEMPHASIS: f32 = 0.97;
const LOG_GUARD: f32 = 1.0 / 16_777_216.0; // 2^-24
const WINDOW_INITIAL: usize = 16;
const WINDOW_FIRST: usize = 1;
const WORD_MARK: char = '\u{2581}';

pub const KERNEL_AUTO: i32 = 0;
pub const KERNEL_SCALAR: i32 = 1;
pub const KERNEL_SSE41: i32 = 2;
pub const KERNEL_AVX2: i32 = 3;
pub const KERNEL_VNNI: i32 = 4;
pub const KERNEL_VNNI_INT8: i32 = 5;

/// Tensor names required by the Parakeet TDT prediction net and joint.
pub const DECODING_TENSORS: &[&str] = &[
    "decoder.embed.weight",
    "decoder.lstm.weight_ih_l0",
    "decoder.lstm.weight_hh_l0",
    "decoder.lstm.bias_ih_l0",
    "decoder.lstm.bias_hh_l0",
    "decoder.lstm.weight_ih_l1",
    "decoder.lstm.weight_hh_l1",
    "decoder.lstm.bias_ih_l1",
    "decoder.lstm.bias_hh_l1",
    "joint.enc.weight",
    "joint.enc.bias",
    "joint.pred.weight",
    "joint.pred.bias",
    "joint.joint_net.2.weight",
    "joint.joint_net.2.bias",
];

/// OpenVINO CPU properties for the TDT step and score graphs.
pub fn tdt_cpu_config(exact: bool) -> BTreeMap<String, PropertyValue> {
    let mut cfg = BTreeMap::new();
    cfg.insert("PERFORMANCE_HINT".to_owned(), PropertyValue::from("LATENCY"));
    cfg.insert("INFERENCE_NUM_THREADS".to_owned(), PropertyValue::Int(2));
    cfg.insert("INFERENCE_PRECISION_HINT".to_owned(), PropertyValue::from("f32"));
    if exact {
        cfg.insert("DYNAMIC_QUANTIZATION_GROUP_SIZE".to_owned(), PropertyValue::Int(0));
    }
    cfg
}

/// Named fp32 tensor bundle for TDT decoding.
#[derive(Clone, Debug)]
pub struct TdtTensors {
    pub tensors: BTreeMap<String, (Vec<f32>, Vec<usize>)>,
}

impl TdtTensors {
    pub fn get(&self, name: &str) -> Result<(&[f32], &[usize])> {
        self.tensors
            .get(name)
            .map(|(d, s)| (d.as_slice(), s.as_slice()))
            .ok_or_else(|| OpenVinoError::damaged_model(format!("Missing TDT decoder tensor {name}")))
    }

    pub fn hidden_size(&self) -> Result<usize> {
        let (_, shape) = self.get("decoder.embed.weight")?;
        if shape.len() != 2 {
            return Err(OpenVinoError::damaged_model("decoder.embed.weight must be 2D"));
        }
        Ok(shape[1])
    }

    pub fn vocab_with_blank(&self) -> Result<usize> {
        let (_, shape) = self.get("joint.joint_net.2.weight")?;
        if shape.len() != 2 || shape[0] <= DURATION_COUNT {
            return Err(OpenVinoError::damaged_model("joint.joint_net.2.weight has invalid shape"));
        }
        Ok(shape[0] - DURATION_COUNT)
    }
}

/// One TDT token with its inclusive start frame and exclusive end frame (80 ms encoder frames).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TimedToken {
    pub id: i32,
    pub start_frame: usize,
    pub end_frame: usize,
}

/// Trait implemented by OpenVINO TDT, `tdt_cpu.dll`, and pure-Rust TDT decoders.
pub trait TdtDecoderBackend: Send + Sync {
    fn decode(&self, encoded: &[f32], frames: usize, encoder_dim: usize) -> Result<Vec<i32>>;

    fn decode_timed(&self, encoded: &[f32], frames: usize, encoder_dim: usize) -> Result<Vec<TimedToken>> {
        let ids = self.decode(encoded, frames, encoder_dim)?;
        let n = ids.len().max(1);
        Ok(ids
            .into_iter()
            .enumerate()
            .map(|(i, id)| {
                let start = (i * frames) / n;
                let end = (((i + 1) * frames) / n).max(start + 1).min(frames.max(1));
                TimedToken { id, start_frame: start, end_frame: end }
            })
            .collect())
    }

    fn log_mel(&self, samples: &[f32]) -> Result<(Vec<f32>, usize)> {
        Ok(log_mel_features(samples))
    }

    fn set_hotwords(&self, _names: &[String], _pieces: &[String]) -> Result<()> {
        Ok(())
    }

    fn hotwords(&self) -> Vec<String> {
        Vec::new()
    }
}

/// Builds the 2-layer LSTM + prediction projection IR v11 graph (`tdt_step`).
pub fn build_step_graph(tensors: &TdtTensors) -> Result<SerializedIr> {
    let hidden = tensors.hidden_size()?;
    let mut g = IrGraph::new("tdt_step");
    let x = g.parameter(&[1, hidden as i64], ElementType::F32, "x");
    let h0 = g.parameter(&[1, hidden as i64], ElementType::F32, "h0");
    let c0 = g.parameter(&[1, hidden as i64], ElementType::F32, "c0");
    let h1 = g.parameter(&[1, hidden as i64], ElementType::F32, "h1");
    let c1 = g.parameter(&[1, hidden as i64], ElementType::F32, "c1");
    let states = [(h0, c0), (h1, c1)];

    let mut inp = x;
    let mut outputs = Vec::with_capacity(5);
    for (layer, &(h, c)) in states.iter().enumerate() {
        let (w_ih, s_ih) = tensors.get(&format!("decoder.lstm.weight_ih_l{layer}"))?;
        let (w_hh, s_hh) = tensors.get(&format!("decoder.lstm.weight_hh_l{layer}"))?;
        let (b_ih, _) = tensors.get(&format!("decoder.lstm.bias_ih_l{layer}"))?;
        let (b_hh, _) = tensors.get(&format!("decoder.lstm.bias_hh_l{layer}"))?;
        let (w_cat, w_shape) = concat_cols(w_ih, s_ih, w_hh, s_hh)?;
        let bias: Vec<f32> = b_ih.iter().zip(b_hh.iter()).map(|(a, b)| a + b).collect();

        let packed = int8_rows(&w_cat, &w_shape)?;
        let w_node = g.int8_dequant(&packed);
        let cat_in = g.concat(&[inp, h], 1);
        let mm = g.matmul(cat_in, w_node, false, true);
        let b_node = g.constant_f32(&[1, bias.len()], &bias);
        let gates = g.add(mm, b_node);
        let parts = g.split(gates, 1, 4);
        let (i_g, f_g, g_g, o_g) = (parts[0], parts[1], parts[2], parts[3]);

        let sig_f = g.sigmoid(f_g);
        let sig_i = g.sigmoid(i_g);
        let tanh_g = g.tanh(g_g);
        let fc = g.multiply(sig_f, c);
        let ig = g.multiply(sig_i, tanh_g);
        let new_c = g.add(fc, ig);
        let sig_o = g.sigmoid(o_g);
        let tanh_c = g.tanh(new_c);
        let new_h = g.multiply(sig_o, tanh_c);

        outputs.push(new_h);
        outputs.push(new_c);
        inp = new_h;
    }

    let (pred_w, pred_ws) = tensors.get("joint.pred.weight")?;
    let (pred_b, _) = tensors.get("joint.pred.bias")?;
    let packed_pred = int8_rows(pred_w, pred_ws)?;
    let w_pred = g.int8_dequant(&packed_pred);
    let mm_pred = g.matmul(inp, w_pred, false, true);
    let b_pred = g.constant_f32(&[1, pred_b.len()], pred_b);
    let pred = g.add(mm_pred, b_pred);

    g.result(pred);
    for out in outputs {
        g.result(out);
    }
    Ok(g.serialize())
}

/// Builds the joint scoring IR v11 graph (`tdt_score`): `(enc, pred) -> (best_token, best_duration)`.
pub fn build_score_graph(tensors: &TdtTensors) -> Result<SerializedIr> {
    let hidden = tensors.hidden_size()?;
    let tokens_with_blank = tensors.vocab_with_blank()?;
    let mut g = IrGraph::new("tdt_score");
    let enc = g.parameter(&[-1, hidden as i64], ElementType::F32, "enc");
    let pred = g.parameter(&[1, hidden as i64], ElementType::F32, "pred");

    let sum = g.add(enc, pred);
    let act = g.relu(sum);
    let (out_w, out_ws) = tensors.get("joint.joint_net.2.weight")?;
    let (out_b, _) = tensors.get("joint.joint_net.2.bias")?;
    let packed = int8_rows(out_w, out_ws)?;
    let w_node = g.int8_dequant(&packed);
    let mm = g.matmul(act, w_node, false, true);
    let b_node = g.constant_f32(&[1, out_b.len()], out_b);
    let logits = g.add(mm, b_node);

    let split = g.variadic_split(logits, 1, &[tokens_with_blank as i64, DURATION_COUNT as i64]);
    let (_, best_token) = g.topk(split[0], 1, 1, "max", "none", ElementType::I32);
    let (_, best_duration) = g.topk(split[1], 1, 1, "max", "none", ElementType::I32);
    g.result(best_token);
    g.result(best_duration);
    Ok(g.serialize())
}

/// OpenVINO CPU-compiled TDT prediction net and joint decoder.
pub struct OpenVinoTdtDecoder {
    hidden: usize,
    blank: usize,
    embed: Vec<f32>,
    enc_w: Vec<f32>,
    enc_b: Vec<f32>,
    enc_in_dim: usize,
    step_req: std::sync::Mutex<Box<dyn OvInferRequest>>,
    score_req: std::sync::Mutex<Box<dyn OvInferRequest>>,
}

impl OpenVinoTdtDecoder {
    pub fn new(runtime: &dyn OpenVinoRuntime, tensors: &TdtTensors, exact: bool) -> Result<Self> {
        let hidden = tensors.hidden_size()?;
        let blank = tensors.vocab_with_blank()? - 1;
        let (embed, _) = tensors.get("decoder.embed.weight")?;
        let (enc_w, enc_shape) = tensors.get("joint.enc.weight")?;
        let (enc_b, _) = tensors.get("joint.enc.bias")?;
        if enc_shape.len() != 2 || enc_shape[0] != hidden {
            return Err(OpenVinoError::damaged_model("joint.enc.weight shape mismatch"));
        }

        let cfg = tdt_cpu_config(exact);
        let step_ir = build_step_graph(tensors)?;
        let score_ir = build_score_graph(tensors)?;
        let step_model = runtime.read_model_from_memory(&step_ir.xml, &step_ir.bin)?;
        let score_model = runtime.read_model_from_memory(&score_ir.xml, &score_ir.bin)?;
        let step_compiled = runtime.compile_model(step_model.as_ref(), CPU, &cfg)?;
        let score_compiled = runtime.compile_model(score_model.as_ref(), CPU, &cfg)?;

        Ok(Self {
            hidden,
            blank,
            embed: embed.to_vec(),
            enc_w: enc_w.to_vec(),
            enc_b: enc_b.to_vec(),
            enc_in_dim: enc_shape[1],
            step_req: std::sync::Mutex::new(step_compiled.create_infer_request()?),
            score_req: std::sync::Mutex::new(score_compiled.create_infer_request()?),
        })
    }

    fn project_encoder(&self, encoded: &[f32], frames: usize) -> Vec<f32> {
        let mut out = vec![0.0_f32; frames * self.hidden];
        for t in 0..frames {
            let x_row = &encoded[t * self.enc_in_dim..(t + 1) * self.enc_in_dim];
            let y_row = &mut out[t * self.hidden..(t + 1) * self.hidden];
            for (o, dst) in y_row.iter_mut().enumerate().take(self.hidden) {
                let w_row = &self.enc_w[o * self.enc_in_dim..(o + 1) * self.enc_in_dim];
                let dot: f32 = x_row.iter().zip(w_row.iter()).map(|(a, b)| a * b).sum();
                *dst = dot + self.enc_b[o];
            }
        }
        out
    }
}

impl TdtDecoderBackend for OpenVinoTdtDecoder {
    fn decode(&self, encoded: &[f32], frames: usize, encoder_dim: usize) -> Result<Vec<i32>> {
        Ok(self.decode_timed(encoded, frames, encoder_dim)?.into_iter().map(|t| t.id).collect())
    }

    fn decode_timed(&self, encoded: &[f32], frames: usize, encoder_dim: usize) -> Result<Vec<TimedToken>> {
        if encoder_dim != self.enc_in_dim {
            return Err(OpenVinoError::runtime(format!(
                "TDT encoder width mismatch: expected {}, got {encoder_dim}",
                self.enc_in_dim
            )));
        }
        let projected = self.project_encoder(encoded, frames);
        let init_state = vec![vec![0.0_f32; self.hidden]; 4];
        let mut step_req = self.step_req.lock().map_err(|_| OpenVinoError::runtime("TDT step lock poisoned"))?;
        let mut score_req = self.score_req.lock().map_err(|_| OpenVinoError::runtime("TDT score lock poisoned"))?;

        greedy_tdt_walk_timed(
            &projected,
            frames,
            self.hidden,
            self.blank,
            init_state,
            |label, state| {
                let emb = &self.embed[label * self.hidden..(label + 1) * self.hidden];
                step_req.set_input_tensor_by_index(0, &TensorData::from_f32(vec![1, self.hidden], emb))?;
                for (i, s) in state.iter().enumerate() {
                    step_req.set_input_tensor_by_index(1 + i, &TensorData::from_f32(vec![1, self.hidden], s))?;
                }
                step_req.infer()?;
                let pred = step_req.get_output_tensor_by_index(0)?.to_f32()?;
                let mut next = Vec::with_capacity(4);
                for i in 0..4 {
                    next.push(step_req.get_output_tensor_by_index(1 + i)?.to_f32()?);
                }
                Ok((pred, next))
            },
            |enc_window, win_frames, pred| {
                score_req
                    .set_input_tensor_by_index(0, &TensorData::from_f32(vec![win_frames, self.hidden], enc_window))?;
                score_req.set_input_tensor_by_index(1, &TensorData::from_f32(vec![1, self.hidden], pred))?;
                score_req.infer()?;
                let toks = score_req.get_output_tensor_by_index(0)?.to_i32()?;
                let durs = score_req.get_output_tensor_by_index(1)?.to_i32()?;
                Ok(toks.into_iter().zip(durs).map(|(t, d)| (t as usize, d as usize)).collect())
            },
        )
    }
}

/// Pure-Rust fp32 greedy TDT decoder matching `parakeet_numpy.TdtDecoder`.
pub struct PureRustTdtDecoder {
    hidden: usize,
    blank: usize,
    embed: Vec<f32>,
    lstm: Vec<(Vec<f32>, Vec<f32>)>,
    enc_w: Vec<f32>,
    enc_b: Vec<f32>,
    enc_in_dim: usize,
    pred_w: Vec<f32>,
    pred_b: Vec<f32>,
    out_w: Vec<f32>,
    out_b: Vec<f32>,
}

impl PureRustTdtDecoder {
    pub fn new(tensors: &TdtTensors) -> Result<Self> {
        let hidden = tensors.hidden_size()?;
        let blank = tensors.vocab_with_blank()? - 1;
        let (embed, _) = tensors.get("decoder.embed.weight")?;
        let mut lstm = Vec::with_capacity(2);
        for layer in 0..2 {
            let (w_ih, s_ih) = tensors.get(&format!("decoder.lstm.weight_ih_l{layer}"))?;
            let (w_hh, s_hh) = tensors.get(&format!("decoder.lstm.weight_hh_l{layer}"))?;
            let (b_ih, _) = tensors.get(&format!("decoder.lstm.bias_ih_l{layer}"))?;
            let (b_hh, _) = tensors.get(&format!("decoder.lstm.bias_hh_l{layer}"))?;
            let (w_cat, _) = concat_cols(w_ih, s_ih, w_hh, s_hh)?;
            let bias: Vec<f32> = b_ih.iter().zip(b_hh.iter()).map(|(a, b)| a + b).collect();
            lstm.push((w_cat, bias));
        }
        let (enc_w, enc_s) = tensors.get("joint.enc.weight")?;
        let (enc_b, _) = tensors.get("joint.enc.bias")?;
        let (pred_w, _) = tensors.get("joint.pred.weight")?;
        let (pred_b, _) = tensors.get("joint.pred.bias")?;
        let (out_w, _) = tensors.get("joint.joint_net.2.weight")?;
        let (out_b, _) = tensors.get("joint.joint_net.2.bias")?;
        Ok(Self {
            hidden,
            blank,
            embed: embed.to_vec(),
            lstm,
            enc_w: enc_w.to_vec(),
            enc_b: enc_b.to_vec(),
            enc_in_dim: enc_s[1],
            pred_w: pred_w.to_vec(),
            pred_b: pred_b.to_vec(),
            out_w: out_w.to_vec(),
            out_b: out_b.to_vec(),
        })
    }
}

impl TdtDecoderBackend for PureRustTdtDecoder {
    fn decode(&self, encoded: &[f32], frames: usize, encoder_dim: usize) -> Result<Vec<i32>> {
        Ok(self.decode_timed(encoded, frames, encoder_dim)?.into_iter().map(|t| t.id).collect())
    }

    fn decode_timed(&self, encoded: &[f32], frames: usize, encoder_dim: usize) -> Result<Vec<TimedToken>> {
        if encoder_dim != self.enc_in_dim {
            return Err(OpenVinoError::runtime("TDT encoder width mismatch"));
        }
        let mut projected = vec![0.0_f32; frames * self.hidden];
        for t in 0..frames {
            let x = &encoded[t * self.enc_in_dim..(t + 1) * self.enc_in_dim];
            matvec_bias(
                x,
                &self.enc_w,
                &self.enc_b,
                self.hidden,
                self.enc_in_dim,
                &mut projected[t * self.hidden..(t + 1) * self.hidden],
            );
        }
        let init = vec![(vec![0.0_f32; self.hidden], vec![0.0_f32; self.hidden]); 2];
        let out_rows = self.out_b.len();
        let vocab_cols = out_rows - DURATION_COUNT;
        greedy_tdt_walk_timed(
            &projected,
            frames,
            self.hidden,
            self.blank,
            init,
            |label, state| {
                let mut x = self.embed[label * self.hidden..(label + 1) * self.hidden].to_vec();
                let mut next = Vec::with_capacity(2);
                for (layer_idx, (w, b)) in self.lstm.iter().enumerate() {
                    let (h, c) = &state[layer_idx];
                    let mut cat = Vec::with_capacity(2 * self.hidden);
                    cat.extend_from_slice(&x);
                    cat.extend_from_slice(h);
                    let mut gates = vec![0.0_f32; 4 * self.hidden];
                    matvec_bias(&cat, w, b, 4 * self.hidden, 2 * self.hidden, &mut gates);
                    let mut new_c = vec![0.0_f32; self.hidden];
                    let mut new_h = vec![0.0_f32; self.hidden];
                    for k in 0..self.hidden {
                        let i = sigmoid(gates[k]);
                        let f = sigmoid(gates[self.hidden + k]);
                        let g = gates[2 * self.hidden + k].tanh();
                        let o = sigmoid(gates[3 * self.hidden + k]);
                        new_c[k] = f * c[k] + i * g;
                        new_h[k] = o * new_c[k].tanh();
                    }
                    x = new_h.clone();
                    next.push((new_h, new_c));
                }
                let mut pred = vec![0.0_f32; self.hidden];
                matvec_bias(&x, &self.pred_w, &self.pred_b, self.hidden, self.hidden, &mut pred);
                Ok((pred, next))
            },
            |enc_window, win_frames, pred| {
                let mut res = Vec::with_capacity(win_frames);
                let mut act = vec![0.0_f32; self.hidden];
                let mut logits = vec![0.0_f32; out_rows];
                for t in 0..win_frames {
                    let e_row = &enc_window[t * self.hidden..(t + 1) * self.hidden];
                    for k in 0..self.hidden {
                        act[k] = (e_row[k] + pred[k]).max(0.0);
                    }
                    matvec_bias(&act, &self.out_w, &self.out_b, out_rows, self.hidden, &mut logits);
                    let best_tok = argmax(&logits[..vocab_cols]);
                    let best_dur = argmax(&logits[vocab_cols..]);
                    res.push((best_tok, best_dur));
                }
                Ok(res)
            },
        )
    }
}

/// Greedy TDT walk over joint-projected encoder frames `enc [frames, hidden]`.
pub fn greedy_tdt_walk<S, StepFn, ScoreFn>(
    enc: &[f32],
    frames: usize,
    hidden: usize,
    blank: usize,
    state: S,
    step: StepFn,
    score: ScoreFn,
) -> Result<Vec<i32>>
where
    StepFn: FnMut(usize, &S) -> Result<(Vec<f32>, S)>,
    ScoreFn: FnMut(&[f32], usize, &[f32]) -> Result<Vec<(usize, usize)>>,
{
    Ok(greedy_tdt_walk_timed(enc, frames, hidden, blank, state, step, score)?.into_iter().map(|t| t.id).collect())
}

/// Greedy TDT walk returning each emitted token with its `[start_frame, end_frame)` span.
pub fn greedy_tdt_walk_timed<S, StepFn, ScoreFn>(
    enc: &[f32],
    frames: usize,
    hidden: usize,
    blank: usize,
    mut state: S,
    mut step: StepFn,
    mut score: ScoreFn,
) -> Result<Vec<TimedToken>>
where
    StepFn: FnMut(usize, &S) -> Result<(Vec<f32>, S)>,
    ScoreFn: FnMut(&[f32], usize, &[f32]) -> Result<Vec<(usize, usize)>>,
{
    let mut candidate = step(blank, &state)?;
    let mut scored_from: isize = -1;
    let mut scored: Option<Vec<(usize, usize)>> = None;
    let mut window = WINDOW_INITIAL;
    let mut tokens = Vec::new();
    let mut t = 0_usize;

    while t < frames {
        let frame_start = t;
        let mut symbols = 0_usize;
        let mut need_loop = true;
        while need_loop && symbols < MAX_SYMBOLS_PER_FRAME && t < frames {
            let need_score = match &scored {
                None => true,
                Some(s) => (t as isize) < scored_from || (t as isize) >= scored_from + s.len() as isize,
            };
            if need_score {
                if scored.is_some() {
                    window = (window * 2).min(WINDOW_INITIAL);
                }
                let end = (t + window).min(frames);
                scored_from = t as isize;
                scored = Some(score(&enc[t * hidden..end * hidden], end - t, &candidate.0)?);
            }
            let (token, dur_idx) = scored.as_ref().unwrap()[(t as isize - scored_from) as usize];
            let skip = DURATIONS.get(dur_idx).copied().unwrap_or(1);
            if token == blank {
                need_loop = false;
            } else {
                let end_frame = (t + skip.max(1)).min(frames);
                tokens.push(TimedToken { id: token as i32, start_frame: t, end_frame });
                state = candidate.1;
                candidate = step(token, &state)?;
                scored = None;
                window = WINDOW_FIRST;
            }
            symbols += 1;
            t += skip;
            need_loop = need_loop && skip == 0;
        }
        if t <= frame_start {
            t = frame_start + 1;
        }
    }
    Ok(tokens)
}

type FnTdtCreate = unsafe extern "C" fn(
    c_int,
    c_int,
    *const c_float,
    *const i8,
    *const c_float,
    *const c_float,
    *const i8,
    *const c_float,
    *const c_float,
    *const i8,
    *const c_float,
    *const c_float,
    *const i8,
    *const c_float,
    *const c_float,
) -> *mut c_void;
type FnTdtKernel = unsafe extern "C" fn(*const c_void) -> c_int;
type FnTdtSetMel = unsafe extern "C" fn(*mut c_void, *const c_float, *const c_float) -> c_int;
type FnTdtLogMel = unsafe extern "C" fn(*mut c_void, *const c_float, c_int, *mut c_float) -> c_int;
type FnTdtSetNames = unsafe extern "C" fn(
    *mut c_void,
    c_int,
    *const c_int,
    *const c_int,
    *const c_int,
    *const c_int,
    *const u8,
    *const u8,
) -> c_int;
type FnTdtNamesHeard = unsafe extern "C" fn(*const c_void) -> c_int;
type FnTdtDecode = unsafe extern "C" fn(*mut c_void, *const c_float, c_int, *mut c_int, c_int) -> c_int;
type FnTdtDecodeTimed =
    unsafe extern "C" fn(*mut c_void, *const c_float, c_int, *mut c_int, *mut c_int, *mut c_int, c_int) -> c_int;
type FnTdtDestroy = unsafe extern "C" fn(*mut c_void);

struct TdtApi {
    module: HMODULE,
    create: FnTdtCreate,
    kernel: FnTdtKernel,
    set_mel: FnTdtSetMel,
    log_mel: FnTdtLogMel,
    set_names: FnTdtSetNames,
    names_heard: FnTdtNamesHeard,
    decode: FnTdtDecode,
    decode_timed: Option<FnTdtDecodeTimed>,
    destroy: FnTdtDestroy,
}

unsafe impl Send for TdtApi {}
unsafe impl Sync for TdtApi {}

impl Drop for TdtApi {
    fn drop(&mut self) {
        let _ = unsafe { FreeLibrary(self.module) };
    }
}

/// Native SIMD TDT decoder backed by `tdt_cpu.dll`.
pub struct NativeTdtDecoder {
    api: Arc<TdtApi>,
    handle: std::sync::Mutex<*mut c_void>,
    enc_w: Vec<f32>,
    enc_b: Vec<f32>,
    enc_in_dim: usize,
    hidden: usize,
    names: std::sync::Mutex<Vec<String>>,
}

unsafe impl Send for NativeTdtDecoder {}
unsafe impl Sync for NativeTdtDecoder {}

impl Drop for NativeTdtDecoder {
    fn drop(&mut self) {
        if let Ok(mut guard) = self.handle.lock()
            && !guard.is_null()
        {
            unsafe { (self.api.destroy)(*guard) };
            *guard = std::ptr::null_mut();
        }
    }
}

struct TdtModuleGuard(Option<HMODULE>);

impl Drop for TdtModuleGuard {
    fn drop(&mut self) {
        if let Some(m) = self.0.take() {
            let _ = unsafe { FreeLibrary(m) };
        }
    }
}

struct TdtHandleGuard {
    api: Arc<TdtApi>,
    raw: *mut c_void,
}

impl Drop for TdtHandleGuard {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe { (self.api.destroy)(self.raw) };
        }
    }
}

impl NativeTdtDecoder {
    pub fn open(dll_path: &Path, tensors: &TdtTensors, kernel: i32, threads: i32) -> Result<Self> {
        if !dll_path.is_file() {
            return Err(OpenVinoError::runtime(format!("tdt_cpu.dll is missing ({}).", dll_path.display())));
        }
        let flags = LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS;
        let module = unsafe { LoadLibraryExW(&HSTRING::from(dll_path), None, flags) }
            .map_err(|e| OpenVinoError::runtime(format!("{} didn't load: {}", dll_path.display(), e.message())))?;
        let mut module_guard = TdtModuleGuard(Some(module));

        let sym = |name: &CStr| -> Result<*const c_void> {
            unsafe { GetProcAddress(module, PCSTR(name.as_ptr().cast())) }
                .map(|f| f as *const c_void)
                .ok_or_else(|| OpenVinoError::runtime(format!("tdt_cpu.dll lacks {}", name.to_string_lossy())))
        };
        let api = Arc::new(unsafe {
            TdtApi {
                module,
                create: std::mem::transmute::<*const c_void, FnTdtCreate>(sym(c"tdt_create")?),
                kernel: std::mem::transmute::<*const c_void, FnTdtKernel>(sym(c"tdt_kernel")?),
                set_mel: std::mem::transmute::<*const c_void, FnTdtSetMel>(sym(c"tdt_set_mel")?),
                log_mel: std::mem::transmute::<*const c_void, FnTdtLogMel>(sym(c"tdt_log_mel")?),
                set_names: std::mem::transmute::<*const c_void, FnTdtSetNames>(sym(c"tdt_set_names")?),
                names_heard: std::mem::transmute::<*const c_void, FnTdtNamesHeard>(sym(c"tdt_names_heard")?),
                decode: std::mem::transmute::<*const c_void, FnTdtDecode>(sym(c"tdt_decode")?),
                decode_timed: GetProcAddress(module, PCSTR(c"tdt_decode_timed".as_ptr().cast()))
                    .map(|f| std::mem::transmute::<*const c_void, FnTdtDecodeTimed>(f as *const c_void)),
                destroy: std::mem::transmute::<*const c_void, FnTdtDestroy>(sym(c"tdt_destroy")?),
            }
        });
        module_guard.0 = None;

        let hidden = tensors.hidden_size()?;
        let (embed, _) = tensors.get("decoder.embed.weight")?;
        let (enc_w, enc_s) = tensors.get("joint.enc.weight")?;
        let (enc_b, _) = tensors.get("joint.enc.bias")?;
        let (w0_ih, s0_ih) = tensors.get("decoder.lstm.weight_ih_l0")?;
        let (w0_hh, s0_hh) = tensors.get("decoder.lstm.weight_hh_l0")?;
        let (b0_ih, _) = tensors.get("decoder.lstm.bias_ih_l0")?;
        let (b0_hh, _) = tensors.get("decoder.lstm.bias_hh_l0")?;
        let (w0_cat, w0_shape) = concat_cols(w0_ih, s0_ih, w0_hh, s0_hh)?;
        let b0: Vec<f32> = b0_ih.iter().zip(b0_hh.iter()).map(|(a, b)| a + b).collect();
        let q0 = int8_rows(&w0_cat, &w0_shape)?;

        let (w1_ih, s1_ih) = tensors.get("decoder.lstm.weight_ih_l1")?;
        let (w1_hh, s1_hh) = tensors.get("decoder.lstm.weight_hh_l1")?;
        let (b1_ih, _) = tensors.get("decoder.lstm.bias_ih_l1")?;
        let (b1_hh, _) = tensors.get("decoder.lstm.bias_hh_l1")?;
        let (w1_cat, w1_shape) = concat_cols(w1_ih, s1_ih, w1_hh, s1_hh)?;
        let b1: Vec<f32> = b1_ih.iter().zip(b1_hh.iter()).map(|(a, b)| a + b).collect();
        let q1 = int8_rows(&w1_cat, &w1_shape)?;

        let (pred_w, pred_s) = tensors.get("joint.pred.weight")?;
        let (pred_b, _) = tensors.get("joint.pred.bias")?;
        let qp = int8_rows(pred_w, pred_s)?;

        let (out_w, out_s) = tensors.get("joint.joint_net.2.weight")?;
        let (out_b, _) = tensors.get("joint.joint_net.2.bias")?;
        let qo = int8_rows(out_w, out_s)?;

        let handle = unsafe {
            (api.create)(
                kernel,
                threads,
                embed.as_ptr(),
                q0.values.as_ptr(),
                q0.scales.as_ptr(),
                b0.as_ptr(),
                q1.values.as_ptr(),
                q1.scales.as_ptr(),
                b1.as_ptr(),
                qp.values.as_ptr(),
                qp.scales.as_ptr(),
                pred_b.as_ptr(),
                qo.values.as_ptr(),
                qo.scales.as_ptr(),
                out_b.as_ptr(),
            )
        };
        if handle.is_null() {
            return Err(OpenVinoError::runtime(format!("tdt_cpu refused kernel {kernel}")));
        }
        let mut handle_guard = TdtHandleGuard { api: Arc::clone(&api), raw: handle };
        let win = hann_window();
        let fb = slaney_filterbank();
        if unsafe { (api.set_mel)(handle_guard.raw, win.as_ptr(), fb.as_ptr()) } == 0 {
            return Err(OpenVinoError::runtime("tdt_cpu ran out of memory for mel filters"));
        }
        let owned_handle = std::mem::replace(&mut handle_guard.raw, std::ptr::null_mut());

        Ok(Self {
            api,
            handle: std::sync::Mutex::new(owned_handle),
            enc_w: enc_w.to_vec(),
            enc_b: enc_b.to_vec(),
            enc_in_dim: enc_s[1],
            hidden,
            names: std::sync::Mutex::new(Vec::new()),
        })
    }

    pub fn kernel_name(&self) -> &'static str {
        let code = self.handle.lock().map(|h| unsafe { (self.api.kernel)(*h) }).unwrap_or(KERNEL_SCALAR);
        match code {
            KERNEL_SCALAR => "C",
            KERNEL_SSE41 => "SSE4.1",
            KERNEL_AVX2 => "AVX2",
            KERNEL_VNNI => "VNNI",
            KERNEL_VNNI_INT8 => "AVX-VNNI-INT8",
            _ => "unknown",
        }
    }

    pub fn names_heard(&self) -> i32 {
        self.handle.lock().map(|h| unsafe { (self.api.names_heard)(*h) }).unwrap_or(0)
    }
}

impl TdtDecoderBackend for NativeTdtDecoder {
    fn decode(&self, encoded: &[f32], frames: usize, encoder_dim: usize) -> Result<Vec<i32>> {
        if encoder_dim != self.enc_in_dim {
            return Err(OpenVinoError::runtime("TDT encoder width mismatch"));
        }
        let mut projected = vec![0.0_f32; frames * self.hidden];
        for t in 0..frames {
            let x = &encoded[t * self.enc_in_dim..(t + 1) * self.enc_in_dim];
            matvec_bias(
                x,
                &self.enc_w,
                &self.enc_b,
                self.hidden,
                self.enc_in_dim,
                &mut projected[t * self.hidden..(t + 1) * self.hidden],
            );
        }
        let cap = (3 * frames * MAX_SYMBOLS_PER_FRAME).max(1);
        let mut tokens = vec![0_i32; cap];
        let handle = self.handle.lock().map_err(|_| OpenVinoError::runtime("tdt_cpu lock poisoned"))?;
        let count = unsafe {
            (self.api.decode)(*handle, projected.as_ptr(), frames as c_int, tokens.as_mut_ptr(), cap as c_int)
        };
        if count < 0 {
            return Err(OpenVinoError::runtime("tdt_cpu ran out of room for tokens"));
        }
        tokens.truncate(count as usize);
        Ok(tokens)
    }

    fn decode_timed(&self, encoded: &[f32], frames: usize, encoder_dim: usize) -> Result<Vec<TimedToken>> {
        let Some(timed_fn) = self.api.decode_timed else {
            return Err(OpenVinoError::runtime("tdt_cpu.dll lacks tdt_decode_timed"));
        };
        if encoder_dim != self.enc_in_dim {
            return Err(OpenVinoError::runtime("TDT encoder width mismatch"));
        }
        let mut projected = vec![0.0_f32; frames * self.hidden];
        for t in 0..frames {
            let x = &encoded[t * self.enc_in_dim..(t + 1) * self.enc_in_dim];
            matvec_bias(
                x,
                &self.enc_w,
                &self.enc_b,
                self.hidden,
                self.enc_in_dim,
                &mut projected[t * self.hidden..(t + 1) * self.hidden],
            );
        }
        let cap = (3 * frames * MAX_SYMBOLS_PER_FRAME).max(1);
        let mut tokens = vec![0_i32; cap];
        let mut starts = vec![0_i32; cap];
        let mut ends = vec![0_i32; cap];
        let handle = self.handle.lock().map_err(|_| OpenVinoError::runtime("tdt_cpu lock poisoned"))?;
        let count = unsafe {
            timed_fn(
                *handle,
                projected.as_ptr(),
                frames as c_int,
                tokens.as_mut_ptr(),
                starts.as_mut_ptr(),
                ends.as_mut_ptr(),
                cap as c_int,
            )
        };
        if count < 0 {
            return Err(OpenVinoError::runtime("tdt_cpu ran out of room for tokens"));
        }
        let n = (count as usize).min(cap);
        Ok((0..n)
            .map(|i| TimedToken {
                id: tokens[i],
                start_frame: starts[i].max(0) as usize,
                end_frame: ends[i].max(starts[i] + 1) as usize,
            })
            .collect())
    }

    fn log_mel(&self, samples: &[f32]) -> Result<(Vec<f32>, usize)> {
        let frames = 1 + samples.len() / HOP;
        let mut features = vec![0.0_f32; N_MELS * frames];
        let handle = self.handle.lock().map_err(|_| OpenVinoError::runtime("tdt_cpu lock poisoned"))?;
        let got =
            unsafe { (self.api.log_mel)(*handle, samples.as_ptr(), samples.len() as c_int, features.as_mut_ptr()) };
        if got as usize != frames {
            return Ok(log_mel_features(samples));
        }
        Ok((features, frames))
    }

    fn set_hotwords(&self, names: &[String], pieces: &[String]) -> Result<()> {
        let tables = build_name_tables(names, pieces);
        let count = (tables.first.len() - 1) as c_int;
        let handle = self.handle.lock().map_err(|_| OpenVinoError::runtime("tdt_cpu lock poisoned"))?;
        let ok = unsafe {
            (self.api.set_names)(
                *handle,
                count,
                tables.first.as_ptr(),
                tables.at.as_ptr(),
                tables.token.as_ptr(),
                tables.length.as_ptr(),
                tables.starts_word.as_ptr(),
                tables.continues_word.as_ptr(),
            )
        };
        if ok == 0 {
            return Err(OpenVinoError::runtime("tdt_cpu ran out of memory for hotword names"));
        }
        if let Ok(mut guard) = self.names.lock() {
            *guard = names.to_vec();
        }
        Ok(())
    }

    fn hotwords(&self) -> Vec<String> {
        self.names.lock().map(|g| g.clone()).unwrap_or_default()
    }
}

/// Flattened hotword lookup tables passed to `tdt_set_names`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NameTables {
    pub first: Vec<i32>,
    pub at: Vec<i32>,
    pub token: Vec<i32>,
    pub length: Vec<i32>,
    pub starts_word: Vec<u8>,
    pub continues_word: Vec<u8>,
}

/// Builds `tdt_set_names` tables mirroring `native_tdt_decoder.name_tables`.
pub fn build_name_tables(names: &[String], pieces: &[String]) -> NameTables {
    let endings: HashSet<&str> = ["s", "es", "ed", "er", "ing"].into_iter().collect();
    let mut ids: HashMap<&str, usize> = HashMap::new();
    for (idx, piece) in pieces.iter().take(BLANK_TOKEN).enumerate() {
        if !piece.is_empty() {
            ids.insert(piece.as_str(), idx);
        }
    }

    let mut first = vec![0_i32];
    let mut at = vec![0_i32];
    let mut token = Vec::new();
    let mut length = Vec::new();

    for name in names {
        let mut marked = String::new();
        for word in name.split_whitespace() {
            marked.push(WORD_MARK);
            marked.push_str(word);
        }
        let cleaned = marked.replace('ς', "<unk>");
        let cut = greedy_bpe_cut(&cleaned, &ids);
        if cut.is_empty() || cut.iter().any(|p| !ids.contains_key(p.as_str())) {
            continue;
        }
        for piece in cut {
            token.push(ids[piece.as_str()] as i32);
            let char_len = piece.chars().count();
            length.push(char_len as i32);
            let next_id = token.len() as i32;
            for _ in 0..char_len {
                at.push(next_id);
            }
        }
        first.push((at.len() - 1) as i32);
    }

    let mut starts_word = vec![0_u8; BLANK_TOKEN + 1];
    let mut continues_word = vec![0_u8; BLANK_TOKEN + 1];
    for (piece, idx) in ids {
        starts_word[idx] = u8::from(piece.starts_with(WORD_MARK));
        let first_alpha = piece.chars().next().is_some_and(char::is_alphabetic);
        continues_word[idx] = u8::from(first_alpha && !endings.contains(piece));
    }

    NameTables { first, at, token, length, starts_word, continues_word }
}

fn greedy_bpe_cut(text: &str, ids: &HashMap<&str, usize>) -> Vec<String> {
    let mut cut = Vec::new();
    let mut rest = text;
    while !rest.is_empty() {
        if let Some(after) = rest.strip_prefix("<unk>") {
            cut.push("<unk>".to_owned());
            rest = after;
        } else {
            let ch = rest.chars().next().unwrap();
            cut.push(ch.to_string());
            rest = &rest[ch.len_utf8()..];
        }
    }
    loop {
        let mut best: Option<(usize, usize)> = None;
        for i in 0..cut.len().saturating_sub(1) {
            let joined = format!("{}{}", cut[i], cut[i + 1]);
            if let Some(&id) = ids.get(joined.as_str())
                && best.is_none_or(|(best_id, _)| id < best_id)
            {
                best = Some((id, i));
            }
        }
        match best {
            Some((_, idx)) => {
                let merged = format!("{}{}", cut[idx], cut[idx + 1]);
                cut[idx] = merged;
                cut.remove(idx + 1);
            }
            None => break,
        }
    }
    cut
}

/// Computes `[1, 128, frames]` normalized log-mel features for 16 kHz audio.
pub fn log_mel_features(samples: &[f32]) -> (Vec<f32>, usize) {
    if samples.is_empty() {
        return (Vec::new(), 0);
    }
    let mut pre = Vec::with_capacity(samples.len());
    pre.push(samples[0]);
    for i in 1..samples.len() {
        pre.push(samples[i] - PREEMPHASIS * samples[i - 1]);
    }
    let pad = N_FFT / 2;
    let padded = reflect_pad(&pre, pad);
    if padded.len() < N_FFT {
        return (Vec::new(), 0);
    }
    let frames = 1 + (padded.len() - N_FFT) / HOP;
    let window = hann_window();
    let fb = slaney_filterbank();
    let bins = N_FFT / 2 + 1;

    let mut log_mel = vec![0.0_f32; frames * N_MELS];
    let mut frame_buf = vec![0.0_f32; N_FFT];
    let mut power = vec![0.0_f32; bins];

    for f in 0..frames {
        let start = f * HOP;
        for i in 0..N_FFT {
            frame_buf[i] = padded[start + i] * window[i];
        }
        rfft_power_512(&frame_buf, &mut power);
        for m in 0..N_MELS {
            let filt = &fb[m * bins..(m + 1) * bins];
            let dot: f32 = power.iter().zip(filt.iter()).map(|(p, w)| p * w).sum();
            log_mel[f * N_MELS + m] = (dot + LOG_GUARD).ln();
        }
    }

    let mut out = vec![0.0_f32; N_MELS * frames];
    let denom = (frames.saturating_sub(1)).max(1) as f64;
    for m in 0..N_MELS {
        let mean: f64 = (0..frames).map(|f| log_mel[f * N_MELS + m] as f64).sum::<f64>() / frames as f64;
        let var: f64 = (0..frames)
            .map(|f| {
                let d = log_mel[f * N_MELS + m] as f64 - mean;
                d * d
            })
            .sum::<f64>()
            / denom;
        let std = var.sqrt() as f32;
        for f in 0..frames {
            out[m * frames + f] = (log_mel[f * N_MELS + m] - mean as f32) / (std + 1e-5);
        }
    }
    (out, frames)
}

fn reflect_pad(x: &[f32], pad: usize) -> Vec<f32> {
    let n = x.len();
    let mut out = Vec::with_capacity(n + 2 * pad);
    if n <= 1 {
        let v = x.first().copied().unwrap_or(0.0);
        out.resize(n + 2 * pad, v);
        return out;
    }
    let reflect_idx = |mut idx: isize| -> usize {
        let max = (n - 1) as isize;
        while idx < 0 || idx > max {
            if idx < 0 {
                idx = -idx;
            }
            if idx > max {
                idx = 2 * max - idx;
            }
        }
        idx as usize
    };
    for i in (1..=pad).rev() {
        out.push(x[reflect_idx(-(i as isize))]);
    }
    out.extend_from_slice(x);
    for i in 1..=pad {
        out.push(x[reflect_idx((n - 1 + i) as isize)]);
    }
    out
}

pub fn hann_window() -> Vec<f32> {
    let mut window = vec![0.0_f32; N_FFT];
    let start = (N_FFT - WIN) / 2;
    for i in 0..WIN {
        let phase = 2.0 * std::f64::consts::PI * (i as f64) / ((WIN - 1) as f64);
        window[start + i] = (0.5 - 0.5 * phase.cos()) as f32;
    }
    window
}

pub fn slaney_filterbank() -> Vec<f32> {
    let bins = N_FFT / 2 + 1;
    let nyquist = SAMPLE_RATE as f64 / 2.0;
    let freqs: Vec<f64> = (0..bins).map(|i| nyquist * i as f64 / (bins - 1) as f64).collect();
    let min_mel = hz_to_mel(0.0);
    let max_mel = hz_to_mel(nyquist);
    let mel_points: Vec<f64> =
        (0..N_MELS + 2).map(|i| min_mel + (max_mel - min_mel) * i as f64 / (N_MELS + 1) as f64).collect();
    let hz_points: Vec<f64> = mel_points.into_iter().map(mel_to_hz).collect();

    let mut filters = vec![0.0_f32; N_MELS * bins];
    for m in 0..N_MELS {
        let left = hz_points[m];
        let center = hz_points[m + 1];
        let right = hz_points[m + 2];
        let enorm = 2.0 / (right - left);
        for (k, &f) in freqs.iter().enumerate() {
            let down = (f - left) / (center - left);
            let up = (right - f) / (right - center);
            let val = down.min(up).max(0.0) * enorm;
            filters[m * bins + k] = val as f32;
        }
    }
    filters
}

fn hz_to_mel(hz: f64) -> f64 {
    let f_sp = 200.0 / 3.0;
    let min_log_hz = 1000.0;
    let log_step = (6.4_f64).ln() / 27.0;
    if hz < min_log_hz { hz / f_sp } else { min_log_hz / f_sp + (hz / min_log_hz).ln() / log_step }
}

fn mel_to_hz(mel: f64) -> f64 {
    let f_sp = 200.0 / 3.0;
    let min_log_hz = 1000.0;
    let min_log_mel = min_log_hz / f_sp;
    let log_step = (6.4_f64).ln() / 27.0;
    if mel < min_log_mel { mel * f_sp } else { min_log_hz * (log_step * (mel - min_log_mel)).exp() }
}

/// Radix-2 Cooley-Tukey FFT on a 512-sample real window, returning power spectrum of 257 bins.
fn rfft_power_512(input: &[f32], power: &mut [f32]) {
    let n = N_FFT;
    let mut re = [0.0_f64; N_FFT];
    let mut im = [0.0_f64; N_FFT];
    for (i, &v) in input.iter().enumerate() {
        let rev = (i as u32).reverse_bits() >> (32 - 9);
        re[rev as usize] = v as f64;
    }
    let mut len = 2;
    while len <= n {
        let half = len / 2;
        let angle = -2.0 * std::f64::consts::PI / len as f64;
        let (w_sin, w_cos) = angle.sin_cos();
        for start in (0..n).step_by(len) {
            let (mut ur, mut ui) = (1.0_f64, 0.0_f64);
            for j in 0..half {
                let even = start + j;
                let odd = even + half;
                let tr = ur * re[odd] - ui * im[odd];
                let ti = ur * im[odd] + ui * re[odd];
                re[odd] = re[even] - tr;
                im[odd] = im[even] - ti;
                re[even] += tr;
                im[even] += ti;
                let next_ur = ur * w_cos - ui * w_sin;
                ui = ur * w_sin + ui * w_cos;
                ur = next_ur;
            }
        }
        len <<= 1;
    }
    for k in 0..=n / 2 {
        power[k] = (re[k] * re[k] + im[k] * im[k]) as f32;
    }
}

fn concat_cols(a: &[f32], sa: &[usize], b: &[f32], sb: &[usize]) -> Result<(Vec<f32>, Vec<usize>)> {
    if sa.len() != 2 || sb.len() != 2 || sa[0] != sb[0] {
        return Err(OpenVinoError::damaged_model("LSTM weight shape mismatch"));
    }
    let rows = sa[0];
    let ca = sa[1];
    let cb = sb[1];
    let mut out = Vec::with_capacity(rows * (ca + cb));
    for r in 0..rows {
        out.extend_from_slice(&a[r * ca..(r + 1) * ca]);
        out.extend_from_slice(&b[r * cb..(r + 1) * cb]);
    }
    Ok((out, vec![rows, ca + cb]))
}

fn matvec_bias(x: &[f32], w: &[f32], b: &[f32], rows: usize, cols: usize, out: &mut [f32]) {
    for r in 0..rows {
        let w_row = &w[r * cols..(r + 1) * cols];
        let dot: f32 = x.iter().zip(w_row.iter()).map(|(a, b)| a * b).sum();
        out[r] = dot + b[r];
    }
}

fn sigmoid(x: f32) -> f32 {
    0.5 * (1.0 + (0.5 * x).tanh())
}

fn argmax(values: &[f32]) -> usize {
    let mut best_idx = 0;
    let mut best_val = f32::NEG_INFINITY;
    for (i, &v) in values.iter().enumerate() {
        if v > best_val {
            best_val = v;
            best_idx = i;
        }
    }
    best_idx
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::validate_ir;

    fn tiny_tdt_tensors() -> TdtTensors {
        let h = 8;
        let enc_d = 12;
        let vocab_plus_blank = 17;
        let mut map = BTreeMap::new();
        map.insert("decoder.embed.weight".into(), (vec![0.1; vocab_plus_blank * h], vec![vocab_plus_blank, h]));
        for l in 0..2 {
            map.insert(format!("decoder.lstm.weight_ih_l{l}"), (vec![0.05; 4 * h * h], vec![4 * h, h]));
            map.insert(format!("decoder.lstm.weight_hh_l{l}"), (vec![0.05; 4 * h * h], vec![4 * h, h]));
            map.insert(format!("decoder.lstm.bias_ih_l{l}"), (vec![0.0; 4 * h], vec![4 * h]));
            map.insert(format!("decoder.lstm.bias_hh_l{l}"), (vec![0.0; 4 * h], vec![4 * h]));
        }
        map.insert("joint.enc.weight".into(), (vec![0.05; h * enc_d], vec![h, enc_d]));
        map.insert("joint.enc.bias".into(), (vec![0.0; h], vec![h]));
        map.insert("joint.pred.weight".into(), (vec![0.05; h * h], vec![h, h]));
        map.insert("joint.pred.bias".into(), (vec![0.0; h], vec![h]));
        let out_rows = vocab_plus_blank + DURATION_COUNT;
        map.insert("joint.joint_net.2.weight".into(), (vec![0.02; out_rows * h], vec![out_rows, h]));
        let mut out_b = vec![-1.0; out_rows];
        out_b[3] = 2.0;
        out_b[vocab_plus_blank + 1] = 2.0;
        map.insert("joint.joint_net.2.bias".into(), (out_b, vec![out_rows]));
        TdtTensors { tensors: map }
    }

    #[test]
    fn tdt_step_and_score_graphs_emit_valid_ir_v11_with_int8_weights() {
        let tensors = tiny_tdt_tensors();
        let step_ir = build_step_graph(&tensors).unwrap();
        let step_info = validate_ir(&step_ir).unwrap();
        assert_eq!(step_info.results, 5);
        assert_eq!(step_info.parameters.len(), 5);
        assert_eq!(step_info.int8_constants, 3);
        assert_eq!(step_info.op_counts.get("Split").copied().unwrap_or(0), 2);

        let score_ir = build_score_graph(&tensors).unwrap();
        let score_info = validate_ir(&score_ir).unwrap();
        assert_eq!(score_info.results, 2);
        assert_eq!(score_info.parameters.len(), 2);
        assert_eq!(score_info.int8_constants, 1);
        assert_eq!(score_info.op_counts.get("VariadicSplit").copied().unwrap_or(0), 1);
        assert_eq!(score_info.op_counts.get("TopK").copied().unwrap_or(0), 2);
    }

    #[test]
    fn greedy_tdt_walk_advances_frames_and_caps_symbols_per_frame() {
        let enc = vec![0.0_f32; 5 * 4];
        let mut emits = vec![(10, 0), (11, 1), (BLANK_TOKEN, 1), (12, 2), (BLANK_TOKEN, 1)].into_iter();
        let tokens = greedy_tdt_walk(
            &enc,
            5,
            4,
            BLANK_TOKEN,
            (),
            |_, _| Ok((vec![0.0; 4], ())),
            |_, win, _| {
                let next = emits.next().unwrap_or((BLANK_TOKEN, 1));
                Ok(vec![next; win])
            },
        )
        .unwrap();
        assert_eq!(tokens, vec![10, 11, 12]);
    }

    #[test]
    fn pure_rust_tdt_decoder_and_log_mel_produce_finite_outputs() {
        let tensors = tiny_tdt_tensors();
        let dec = PureRustTdtDecoder::new(&tensors).unwrap();
        let tokens = dec.decode(&[0.5; 4 * 12], 4, 12).unwrap();
        assert_eq!(tokens, vec![3, 3, 3, 3]);

        let samples: Vec<f32> = (0..1600).map(|i| ((i as f32) * 0.05).sin() * 0.2).collect();
        let (mel, frames) = log_mel_features(&samples);
        assert_eq!(frames, 11);
        assert_eq!(mel.len(), 128 * 11);
        assert!(mel.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn name_tables_builds_bpe_entries_and_flags() {
        let mut pieces = vec![String::new(); 32];
        pieces[1] = "\u{2581}".into();
        pieces[2] = "N".into();
        pieces[3] = "g".into();
        pieces[4] = "o".into();
        pieces[5] = "z".into();
        pieces[6] = "i".into();
        pieces[7] = "\u{2581}N".into();
        pieces[8] = "\u{2581}Ng".into();
        pieces[9] = "oz".into();
        pieces[10] = "ozi".into();
        pieces[11] = "\u{2581}Ngozi".into();
        pieces[12] = "s".into();
        let tables = build_name_tables(&["Ngozi".into()], &pieces);
        assert_eq!(tables.first, vec![0, 6]);
        assert_eq!(tables.token, vec![11]);
        assert_eq!(tables.starts_word[11], 1);
        assert_eq!(tables.continues_word[12], 0);
    }
}
