//! RNN-T LSTM prediction network, joint network, and stateful greedy decoder.

use crate::error::{Result, StreamingError};
use crate::fast_conformer::{Linear, dot_f32, sigmoid};

/// Default Nemotron RNN-T vocabulary size (1024 SentencePiece tokens + blank ID 1024).
pub const DEFAULT_VOCAB_SIZE: usize = 1024;
/// Default blank token ID (`VOCAB_SIZE`).
pub const DEFAULT_BLANK_ID: usize = DEFAULT_VOCAB_SIZE;
/// Default prediction LSTM hidden width.
pub const DEFAULT_PRED_HIDDEN: usize = 640;
/// Default prediction LSTM layer count.
pub const DEFAULT_PRED_LAYERS: usize = 2;
/// Default joint hidden width.
pub const DEFAULT_JOINT_HIDDEN: usize = 640;
/// Default cap on non-blank emissions per encoder frame.
pub const DEFAULT_MAX_SYMBOLS_PER_STEP: usize = 10;

/// Configuration for the plain RNN-T decoder and joint network.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RnntConfig {
    pub enc_dim: usize,
    pub pred_hidden: usize,
    pub pred_layers: usize,
    pub joint_hidden: usize,
    pub vocab_size: usize,
    pub blank_id: usize,
    pub max_symbols_per_step: usize,
}

impl Default for RnntConfig {
    fn default() -> Self {
        Self {
            enc_dim: 1024,
            pred_hidden: DEFAULT_PRED_HIDDEN,
            pred_layers: DEFAULT_PRED_LAYERS,
            joint_hidden: DEFAULT_JOINT_HIDDEN,
            vocab_size: DEFAULT_VOCAB_SIZE,
            blank_id: DEFAULT_BLANK_ID,
            max_symbols_per_step: DEFAULT_MAX_SYMBOLS_PER_STEP,
        }
    }
}

/// Single LSTM layer with pre-summed `bias_ih + bias_hh` and PyTorch `[i, f, g, o]` gate layout.
#[derive(Debug, Clone)]
pub struct LstmLayer {
    pub input_size: usize,
    pub hidden_size: usize,
    /// `[4 * hidden_size, input_size]`.
    pub weight_ih: Vec<f32>,
    /// `[4 * hidden_size, hidden_size]`.
    pub weight_hh: Vec<f32>,
    /// `[4 * hidden_size]`.
    pub bias: Vec<f32>,
}

impl LstmLayer {
    /// Creates an LSTM layer after validating weight and bias shapes.
    pub fn new(
        input_size: usize,
        hidden_size: usize,
        weight_ih: Vec<f32>,
        weight_hh: Vec<f32>,
        bias_ih: &[f32],
        bias_hh: &[f32],
    ) -> Result<Self> {
        let gates = 4usize
            .checked_mul(hidden_size)
            .ok_or_else(|| StreamingError::Model(format!("LSTM hidden_size {hidden_size} overflow")))?;
        let ih_len = gates
            .checked_mul(input_size)
            .ok_or_else(|| StreamingError::Model("LSTM weight_ih size overflow".to_owned()))?;
        let hh_len = gates
            .checked_mul(hidden_size)
            .ok_or_else(|| StreamingError::Model("LSTM weight_hh size overflow".to_owned()))?;
        if weight_ih.len() != ih_len || weight_hh.len() != hh_len || bias_ih.len() != gates || bias_hh.len() != gates {
            return Err(StreamingError::Model(format!(
                "LSTM layer shape mismatch for input={input_size}, hidden={hidden_size}"
            )));
        }
        let bias = bias_ih.iter().zip(bias_hh.iter()).map(|(a, b)| a + b).collect();
        Ok(Self { input_size, hidden_size, weight_ih, weight_hh, bias })
    }

    /// Advances the LSTM cell by one token step.
    pub fn step(&self, x: &[f32], h_prev: &[f32], c_prev: &[f32], h_out: &mut [f32], c_out: &mut [f32]) {
        let hs = self.hidden_size;
        let is = self.input_size;
        let mut gates = vec![0.0f32; 4 * hs];
        for (g, slot) in gates.iter_mut().enumerate() {
            let w_ih = &self.weight_ih[g * is..(g + 1) * is];
            let w_hh = &self.weight_hh[g * hs..(g + 1) * hs];
            *slot = dot_f32(x, w_ih) + dot_f32(h_prev, w_hh) + self.bias[g];
        }
        for j in 0..hs {
            let i_gate = sigmoid(gates[j]);
            let f_gate = sigmoid(gates[hs + j]);
            let g_gate = gates[2 * hs + j].tanh();
            let o_gate = sigmoid(gates[3 * hs + j]);
            let c_new = f_gate * c_prev[j] + i_gate * g_gate;
            c_out[j] = c_new;
            h_out[j] = o_gate * c_new.tanh();
        }
    }
}

/// Persistent `(h, c)` hidden state carried across chunks by the RNN-T prediction network.
#[derive(Debug, Clone, PartialEq)]
pub struct RnntLstmState {
    pub h: Vec<Vec<f32>>,
    pub c: Vec<Vec<f32>>,
}

impl RnntLstmState {
    /// Creates zero-initialized hidden and cell vectors for `n_layers` LSTM layers.
    pub fn zeros(n_layers: usize, hidden_size: usize) -> Self {
        Self { h: vec![vec![0.0f32; hidden_size]; n_layers], c: vec![vec![0.0f32; hidden_size]; n_layers] }
    }
}

/// Embedding table + multi-layer LSTM RNN-T prediction network.
#[derive(Debug, Clone)]
pub struct RnntPredictionNet {
    pub vocab_size: usize,
    pub hidden_size: usize,
    /// `[vocab_size + 1, hidden_size]` (index `vocab_size` is the blank token embedding).
    pub embed: Vec<f32>,
    pub layers: Vec<LstmLayer>,
}

impl RnntPredictionNet {
    /// Builds a prediction network after validating embedding dimensions.
    pub fn new(vocab_size: usize, hidden_size: usize, embed: Vec<f32>, layers: Vec<LstmLayer>) -> Result<Self> {
        let expected = vocab_size
            .checked_add(1)
            .and_then(|rows| rows.checked_mul(hidden_size))
            .ok_or_else(|| StreamingError::Model("decoder embed size overflow".to_owned()))?;
        if embed.len() != expected {
            return Err(StreamingError::Model(format!(
                "decoder embed size {} does not match [{}, {}]",
                embed.len(),
                vocab_size + 1,
                hidden_size
            )));
        }
        Ok(Self { vocab_size, hidden_size, embed, layers })
    }

    /// Creates a zero-initialized LSTM state matching this prediction network.
    pub fn initial_state(&self) -> RnntLstmState {
        RnntLstmState::zeros(self.layers.len(), self.hidden_size)
    }

    /// Runs one prediction step for `label`, returning `(pred_out, next_state)`.
    pub fn step(&self, label: usize, state: &RnntLstmState) -> (Vec<f32>, RnntLstmState) {
        let hs = self.hidden_size;
        let row_idx = label.min(self.vocab_size);
        let mut x = self.embed[row_idx * hs..(row_idx + 1) * hs].to_vec();
        let mut next_h = Vec::with_capacity(self.layers.len());
        let mut next_c = Vec::with_capacity(self.layers.len());

        for (idx, layer) in self.layers.iter().enumerate() {
            let mut h_out = vec![0.0f32; hs];
            let mut c_out = vec![0.0f32; hs];
            layer.step(&x, &state.h[idx], &state.c[idx], &mut h_out, &mut c_out);
            x.copy_from_slice(&h_out);
            next_h.push(h_out);
            next_c.push(c_out);
        }
        (x, RnntLstmState { h: next_h, c: next_c })
    }
}

/// Plain RNN-T joint network: `enc(f) + pred(g) -> ReLU -> out(vocab + 1)`.
#[derive(Debug, Clone)]
pub struct RnntJoint {
    pub enc: Linear,
    pub pred: Linear,
    pub out: Linear,
}

impl RnntJoint {
    /// Output logit width (`vocab_size + 1` including blank).
    pub fn num_classes(&self) -> usize {
        self.out.out_dim
    }

    /// Projects one encoder frame `[enc_dim]` into `[joint_hidden]`.
    pub fn project_enc(&self, enc_frame: &[f32], dst: &mut [f32]) {
        self.enc.forward_vec(enc_frame, dst);
    }

    /// Projects one prediction vector `[pred_hidden]` into `[joint_hidden]`.
    pub fn project_pred(&self, pred_out: &[f32], dst: &mut [f32]) {
        self.pred.forward_vec(pred_out, dst);
    }

    /// Computes output logits `[vocab_size + 1]` from pre-projected encoder and prediction vectors.
    pub fn logits_from_projected(&self, enc_proj: &[f32], pred_proj: &[f32], relu_buf: &mut [f32], logits: &mut [f32]) {
        for i in 0..enc_proj.len() {
            relu_buf[i] = (enc_proj[i] + pred_proj[i]).max(0.0);
        }
        self.out.forward_vec(relu_buf, logits);
    }

    /// Evaluates the full joint network on one encoder frame and one prediction vector.
    pub fn forward(&self, enc_frame: &[f32], pred_out: &[f32]) -> Vec<f32> {
        let jh = self.enc.out_dim;
        let mut enc_proj = vec![0.0f32; jh];
        let mut pred_proj = vec![0.0f32; jh];
        let mut relu_buf = vec![0.0f32; jh];
        let mut logits = vec![0.0f32; self.out.out_dim];
        self.project_enc(enc_frame, &mut enc_proj);
        self.project_pred(pred_out, &mut pred_proj);
        self.logits_from_projected(&enc_proj, &pred_proj, &mut relu_buf, &mut logits);
        logits
    }
}

/// Persistent RNN-T greedy decoding state across streaming chunks.
#[derive(Debug, Clone)]
pub struct RnntDecodeState {
    pub lstm_state: RnntLstmState,
    pub last_label: usize,
    cached_pred_proj: Option<Vec<f32>>,
    cached_next_state: Option<RnntLstmState>,
}

impl RnntDecodeState {
    /// Initializes decode state with zero LSTM state and `last_label = blank_id`.
    pub fn new(decoder: &RnntPredictionNet, blank_id: usize) -> Self {
        Self {
            lstm_state: decoder.initial_state(),
            last_label: blank_id,
            cached_pred_proj: None,
            cached_next_state: None,
        }
    }

    /// Decodes a chunk of encoder frames `[n_frames, enc_dim]` and returns newly emitted tokens.
    #[allow(clippy::too_many_arguments)]
    pub fn decode_frames(
        &mut self,
        encoder_out: &[f32],
        n_frames: usize,
        enc_dim: usize,
        decoder: &RnntPredictionNet,
        joint: &RnntJoint,
        blank_id: usize,
        max_symbols_per_step: usize,
    ) -> Vec<usize> {
        let mut tokens = Vec::new();
        if n_frames == 0 {
            return tokens;
        }
        let jh = joint.enc.out_dim;
        let classes = joint.num_classes();
        let mut enc_proj = vec![0.0f32; jh];
        let mut relu_buf = vec![0.0f32; jh];
        let mut logits = vec![0.0f32; classes];

        for t in 0..n_frames {
            let frame = &encoder_out[t * enc_dim..(t + 1) * enc_dim];
            joint.project_enc(frame, &mut enc_proj);

            let mut emitted = 0;
            while emitted < max_symbols_per_step {
                if self.cached_pred_proj.is_none() {
                    let (pred_out, next_state) = decoder.step(self.last_label, &self.lstm_state);
                    let mut proj = vec![0.0f32; jh];
                    joint.project_pred(&pred_out, &mut proj);
                    self.cached_pred_proj = Some(proj);
                    self.cached_next_state = Some(next_state);
                }
                let pred_proj = self.cached_pred_proj.as_ref().unwrap();
                joint.logits_from_projected(&enc_proj, pred_proj, &mut relu_buf, &mut logits);
                let best = argmax(&logits, blank_id);
                if best == blank_id {
                    break;
                }
                tokens.push(best);
                self.lstm_state = self.cached_next_state.take().unwrap();
                self.cached_pred_proj = None;
                self.last_label = best;
                emitted += 1;
            }
        }
        tokens
    }
}

/// Runs stateless offline RNN-T greedy decoding over `[n_frames, enc_dim]`.
pub fn rnnt_greedy_decode(
    encoder_out: &[f32],
    n_frames: usize,
    enc_dim: usize,
    decoder: &RnntPredictionNet,
    joint: &RnntJoint,
    blank_id: usize,
    max_symbols_per_step: usize,
) -> Vec<usize> {
    let mut state = RnntDecodeState::new(decoder, blank_id);
    state.decode_frames(encoder_out, n_frames, enc_dim, decoder, joint, blank_id, max_symbols_per_step)
}

/// Generic RNN-T greedy walk accepting custom decoder and joint functions.
#[allow(clippy::too_many_arguments)]
pub fn rnnt_greedy_walk<S, FDec, FJoint>(
    encoder_out: &[f32],
    n_frames: usize,
    enc_dim: usize,
    initial_state: S,
    blank_id: usize,
    max_symbols_per_step: usize,
    mut step_decoder: FDec,
    mut score_joint: FJoint,
) -> Vec<usize>
where
    FDec: FnMut(usize, &S) -> (Vec<f32>, S),
    FJoint: FnMut(&[f32], &[f32]) -> Vec<f32>,
{
    let mut tokens = Vec::new();
    let mut state = initial_state;
    let mut last_label = blank_id;
    for t in 0..n_frames {
        let frame = &encoder_out[t * enc_dim..(t + 1) * enc_dim];
        let mut emitted = 0;
        while emitted < max_symbols_per_step {
            let (pred_out, next_state) = step_decoder(last_label, &state);
            let logits = score_joint(frame, &pred_out);
            let best = argmax(&logits, blank_id);
            if best == blank_id {
                break;
            }
            tokens.push(best);
            state = next_state;
            last_label = best;
            emitted += 1;
        }
    }
    tokens
}

fn argmax(values: &[f32], default_idx: usize) -> usize {
    let mut best_idx = default_idx;
    let mut best_val = f32::NEG_INFINITY;
    for (idx, &v) in values.iter().enumerate() {
        if v > best_val {
            best_val = v;
            best_idx = idx;
        }
    }
    best_idx
}

#[cfg(test)]
pub(crate) mod test_helpers {
    use super::*;

    fn det_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
        let mut state = seed.wrapping_add(0x517c_c1b7_2722_0a95);
        (0..len)
            .map(|_| {
                state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                (((state >> 33) as i32) as f32 / (i32::MAX as f32)) * scale
            })
            .collect()
    }

    pub fn make_test_rnnt(cfg: RnntConfig, seed: u64) -> (RnntPredictionNet, RnntJoint) {
        let hs = cfg.pred_hidden;
        let embed = det_vec((cfg.vocab_size + 1) * hs, seed + 1, 0.2);
        let mut layers = Vec::with_capacity(cfg.pred_layers);
        for l in 0..cfg.pred_layers {
            let s = seed + 20 + l as u64 * 17;
            layers.push(
                LstmLayer::new(
                    hs,
                    hs,
                    det_vec(4 * hs * hs, s + 1, 0.15),
                    det_vec(4 * hs * hs, s + 2, 0.15),
                    &det_vec(4 * hs, s + 3, 0.05),
                    &det_vec(4 * hs, s + 4, 0.05),
                )
                .unwrap(),
            );
        }
        let decoder = RnntPredictionNet::new(cfg.vocab_size, hs, embed, layers).unwrap();
        let joint = RnntJoint {
            enc: Linear::new(
                cfg.enc_dim,
                cfg.joint_hidden,
                det_vec(cfg.joint_hidden * cfg.enc_dim, seed + 70, 0.15),
                Some(det_vec(cfg.joint_hidden, seed + 71, 0.05)),
            )
            .unwrap(),
            pred: Linear::new(
                hs,
                cfg.joint_hidden,
                det_vec(cfg.joint_hidden * hs, seed + 72, 0.15),
                Some(det_vec(cfg.joint_hidden, seed + 73, 0.05)),
            )
            .unwrap(),
            out: Linear::new(
                cfg.joint_hidden,
                cfg.vocab_size + 1,
                det_vec((cfg.vocab_size + 1) * cfg.joint_hidden, seed + 74, 0.15),
                Some(det_vec(cfg.vocab_size + 1, seed + 75, 0.05)),
            )
            .unwrap(),
        };
        (decoder, joint)
    }
}

#[cfg(test)]
mod tests {
    use super::test_helpers::make_test_rnnt;
    use super::*;

    const NON_BLANK_TOKEN: usize = 7;

    #[test]
    fn joint_emits_vocab_plus_blank_logits() {
        let cfg = RnntConfig {
            enc_dim: 16,
            pred_hidden: 12,
            pred_layers: 2,
            joint_hidden: 10,
            vocab_size: DEFAULT_VOCAB_SIZE,
            blank_id: DEFAULT_BLANK_ID,
            max_symbols_per_step: DEFAULT_MAX_SYMBOLS_PER_STEP,
        };
        let (_decoder, joint) = make_test_rnnt(cfg, 1);
        let logits = joint.forward(&[0.1; 16], &[0.2; 12]);
        assert_eq!(logits.len(), DEFAULT_VOCAB_SIZE + 1);
        assert!(logits.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn greedy_walk_emits_one_token_per_frame_until_blank() {
        let mut calls = 0usize;
        let tokens = rnnt_greedy_walk(
            &[0.0; 12],
            3,
            4,
            (),
            DEFAULT_BLANK_ID,
            DEFAULT_MAX_SYMBOLS_PER_STEP,
            |_label, &()| (vec![0.0], ()),
            |_enc, _pred| {
                calls += 1;
                let mut logits = vec![-1.0f32; DEFAULT_BLANK_ID + 1];
                let chosen = if calls % 2 == 1 { NON_BLANK_TOKEN } else { DEFAULT_BLANK_ID };
                logits[chosen] = 1.0;
                logits
            },
        );
        assert_eq!(tokens, vec![NON_BLANK_TOKEN, NON_BLANK_TOKEN, NON_BLANK_TOKEN]);
    }

    #[test]
    fn greedy_walk_caps_emissions_per_frame_at_max_symbols() {
        let tokens = rnnt_greedy_walk(
            &[0.0; 4],
            1,
            4,
            (),
            DEFAULT_BLANK_ID,
            DEFAULT_MAX_SYMBOLS_PER_STEP,
            |_label, &()| (vec![0.0], ()),
            |_enc, _pred| {
                let mut logits = vec![-1.0f32; DEFAULT_BLANK_ID + 1];
                logits[NON_BLANK_TOKEN] = 1.0;
                logits
            },
        );
        assert_eq!(tokens.len(), DEFAULT_MAX_SYMBOLS_PER_STEP);
    }

    #[test]
    fn stateful_chunk_decode_matches_full_offline_decode_bit_for_bit() {
        let cfg = RnntConfig {
            enc_dim: 16,
            pred_hidden: 12,
            pred_layers: 2,
            joint_hidden: 10,
            vocab_size: 8,
            blank_id: 8,
            max_symbols_per_step: 4,
        };
        let (decoder, mut joint) = make_test_rnnt(cfg, 123);
        // Bias blank slightly lower so non-blank tokens actually fire and evolve LSTM state.
        if let Some(bias) = joint.out.bias.as_mut() {
            bias[cfg.blank_id] = -0.35;
        }

        let n_frames = 15;
        let enc: Vec<f32> = (0..n_frames * cfg.enc_dim).map(|i| ((i as f32) * 0.29).cos()).collect();

        let offline =
            rnnt_greedy_decode(&enc, n_frames, cfg.enc_dim, &decoder, &joint, cfg.blank_id, cfg.max_symbols_per_step);
        assert!(!offline.is_empty(), "test setup should emit tokens to exercise LSTM state");

        let mut state = RnntDecodeState::new(&decoder, cfg.blank_id);
        let mut streamed = Vec::new();
        let mut cursor = 0;
        for chunk_len in [4usize, 4, 4, 3] {
            let slice = &enc[cursor * cfg.enc_dim..(cursor + chunk_len) * cfg.enc_dim];
            let chunk_tokens = state.decode_frames(
                slice,
                chunk_len,
                cfg.enc_dim,
                &decoder,
                &joint,
                cfg.blank_id,
                cfg.max_symbols_per_step,
            );
            streamed.extend(chunk_tokens);
            cursor += chunk_len;
        }
        assert_eq!(streamed, offline);
    }

    #[test]
    fn all_nan_and_neg_inf_logits_emit_blank_instead_of_unk_loop() {
        for bad_val in [f32::NAN, f32::NEG_INFINITY] {
            let tokens = rnnt_greedy_walk(
                &[0.0; 8],
                2,
                4,
                (),
                DEFAULT_BLANK_ID,
                DEFAULT_MAX_SYMBOLS_PER_STEP,
                |_label, &()| (vec![0.0], ()),
                |_enc, _pred| vec![bad_val; DEFAULT_BLANK_ID + 1],
            );
            assert!(tokens.is_empty());
        }
    }
}
