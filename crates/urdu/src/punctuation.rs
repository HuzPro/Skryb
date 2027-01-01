//! Native CNN-BiLSTM punctuation and casing restoration stage plus safe tar/bzip2 extraction.

use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{self, Read};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

use crate::error::{Result, UrduError};
use crate::onnx::{OnnxModel, OnnxNode, OnnxTensor};
use crate::whisper::dot_f32;

/// Directory name of the cached English punctuation and casing model.
pub const PUNCTUATION_MODEL_NAME: &str = "sherpa-onnx-online-punct-en-2024-08-06";
/// Upstream archive URL matching `punctuation_stage.py`.
pub const PUNCTUATION_MODEL_URL: &str = "https://github.com/k2-fsa/sherpa-onnx/releases/download/\
    punctuation-models/\
    sherpa-onnx-online-punct-en-2024-08-06.tar.bz2";

/// Quantized ONNX model filename inside `PUNCTUATION_MODEL_NAME`.
pub const MODEL_INT8_FILENAME: &str = "model.int8.onnx";
/// Full-precision ONNX model filename fallback inside `PUNCTUATION_MODEL_NAME`.
pub const MODEL_FP32_FILENAME: &str = "model.onnx";
/// SentencePiece unigram vocabulary filename inside `PUNCTUATION_MODEL_NAME`.
pub const VOCAB_FILENAME: &str = "bpe.vocab";

const MAX_SEQ_LEN: usize = 200;
const BOS_TOKEN_ID: usize = 1;
const EOS_TOKEN_ID: usize = 2;
const DEFAULT_CONV_NORM_EPS: f32 = 1e-12;
const MAX_ARCHIVE_EXTRACT_BYTES: u64 = 256 * 1024 * 1024;
const MAX_TAR_PATH_BYTES: usize = 4096;

static WARNING_EMITTED: AtomicBool = AtomicBool::new(false);

/// Backend interface for punctuation and casing restoration.
pub trait PunctuationBackend: Send + Sync {
    /// Restores punctuation and capitalization on unpunctuated text.
    fn punctuate(&self, text: &str) -> Result<String>;
}

/// Optional punctuation stage that skips already-punctuated text and degrades cleanly on failure.
pub struct PunctuationStage {
    backend: Option<Box<dyn PunctuationBackend>>,
}

impl PunctuationStage {
    /// Wraps an optional punctuation backend (`None` acts as a pass-through stage).
    pub fn new(backend: Option<Box<dyn PunctuationBackend>>) -> Self {
        Self { backend }
    }

    /// Creates a pass-through stage that always returns text unchanged.
    pub fn disabled() -> Self {
        Self { backend: None }
    }

    /// Loads `sherpa-onnx-online-punct-en-2024-08-06` from `models_dir`, falling back to pass-through if absent or damaged.
    pub fn from_models_dir(models_dir: &Path) -> Self {
        let model_dir = models_dir.join(PUNCTUATION_MODEL_NAME);
        if !model_dir_is_complete(&model_dir) {
            warn_once(&format!(
                "Punctuation restoration unavailable: model files missing in '{}'",
                model_dir.display()
            ));
            return Self::disabled();
        }
        match CnnBiLstmPunctuator::load_dir(&model_dir) {
            Ok(punctuator) => Self::new(Some(Box::new(punctuator))),
            Err(err) => {
                warn_once(&format!("Punctuation restoration unavailable: {err}"));
                Self::disabled()
            }
        }
    }

    /// Whether a live backend is attached.
    pub fn is_available(&self) -> bool {
        self.backend.is_some()
    }

    /// Restores punctuation and casing unless `text` already contains terminal punctuation (`.`, `!`, or `?`).
    pub fn apply(&self, text: &str) -> String {
        if has_terminal_punctuation(text) {
            return text.to_owned();
        }
        let Some(backend) = self.backend.as_deref() else {
            return text.to_owned();
        };
        match backend.punctuate(text) {
            Ok(restored) => restored,
            Err(err) => {
                warn_once(&format!("Punctuation restoration unavailable: {err}"));
                text.to_owned()
            }
        }
    }
}

/// Returns whether `text` already contains `.`, `!`, or `?`.
pub fn has_terminal_punctuation(text: &str) -> bool {
    text.contains(['.', '!', '?'])
}

/// Returns whether `model_dir` contains `bpe.vocab` and either `model.int8.onnx` or `model.onnx`.
pub fn model_dir_is_complete(model_dir: &Path) -> bool {
    model_dir.join(VOCAB_FILENAME).is_file()
        && (model_dir.join(MODEL_INT8_FILENAME).is_file() || model_dir.join(MODEL_FP32_FILENAME).is_file())
}

fn warn_once(message: &str) {
    if !WARNING_EMITTED.swap(true, Ordering::Relaxed) {
        log::warn!("{message}");
    }
}

/// SentencePiece unigram tokenizer loaded from `bpe.vocab` (`piece<TAB>score` lines).
#[derive(Debug, Clone)]
pub struct UnigramTokenizer {
    tokens: Vec<String>,
    scores: Vec<f32>,
    unk_id: usize,
    max_piece_bytes: usize,
    piece_to_id: HashMap<String, usize>,
}

impl UnigramTokenizer {
    /// Loads a `bpe.vocab` file from disk.
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        let text = fs::read_to_string(path)?;
        Self::from_vocab_str(&text)
    }

    /// Parses `bpe.vocab` content (`piece \t score` or whitespace-separated pairs per line).
    pub fn from_vocab_str(content: &str) -> Result<Self> {
        let mut tokens = Vec::new();
        let mut scores = Vec::new();
        let mut piece_to_id = HashMap::new();
        let mut unk_id = 0usize;
        let mut max_piece_bytes = 0usize;

        for (line_no, raw_line) in content.lines().enumerate() {
            let line = raw_line.trim();
            if line.is_empty() {
                continue;
            }
            let mut parts = line.split_whitespace();
            let Some(piece) = parts.next() else {
                continue;
            };
            let Some(score_str) = parts.next() else {
                return Err(UrduError::Tokenizer(format!("bpe.vocab line {} missing score", line_no + 1)));
            };
            let score: f32 = score_str
                .parse()
                .map_err(|err| UrduError::Tokenizer(format!("bpe.vocab line {} invalid score: {err}", line_no + 1)))?;
            if !score.is_finite() {
                return Err(UrduError::Tokenizer(format!(
                    "bpe.vocab line {} has non-finite score '{score_str}'",
                    line_no + 1
                )));
            }
            let id = tokens.len();
            if piece == "<unk>" {
                unk_id = id;
            }
            if piece.len() > max_piece_bytes {
                max_piece_bytes = piece.len();
            }
            piece_to_id.insert(piece.to_owned(), id);
            tokens.push(piece.to_owned());
            scores.push(score);
        }

        if tokens.is_empty() {
            return Err(UrduError::Tokenizer("bpe.vocab is empty".to_owned()));
        }

        Ok(Self { tokens, scores, unk_id, max_piece_bytes, piece_to_id })
    }

    /// Number of vocabulary pieces.
    pub fn vocab_size(&self) -> usize {
        self.tokens.len()
    }

    /// Encodes a single word with leading `\u{2581}` via backward Viterbi DP matching `ssentencepiece`.
    pub fn encode_word(&self, word: &str) -> Vec<usize> {
        if word.is_empty() {
            return Vec::new();
        }
        let lower = word.to_lowercase();
        let mut norm = String::with_capacity(3 + lower.len());
        norm.push('\u{2581}');
        norm.push_str(&lower);

        let n = norm.len();
        let mut best_score = vec![f32::NEG_INFINITY; n + 1];
        let mut best_next = vec![usize::MAX; n + 1];
        let mut best_id = vec![self.unk_id; n + 1];
        best_score[n] = 0.0;

        for i in (0..n).rev() {
            if !norm.is_char_boundary(i) {
                continue;
            }
            let max_end = (i + self.max_piece_bytes).min(n);
            let mut end = i + 1;
            while end <= max_end {
                if norm.is_char_boundary(end)
                    && let Some(&id) = self.piece_to_id.get(&norm[i..end])
                {
                    let tail = if best_score[end].is_finite() { best_score[end] } else { 0.0 };
                    let cand = self.scores[id] + tail;
                    // `>=` matches ssentencepiece's tie-breaking toward longer/later matches.
                    if cand >= best_score[i] {
                        best_score[i] = cand;
                        best_next[i] = end;
                        best_id[i] = id;
                    }
                }
                end += 1;
            }
            if !best_score[i].is_finite() {
                best_score[i] = 0.0;
            }
        }

        let mut ids = Vec::new();
        let mut pos = 0usize;
        while pos < n {
            let next = best_next[pos];
            if next == usize::MAX {
                if ids.last().copied() != Some(self.unk_id) {
                    ids.push(self.unk_id);
                }
                let ch_len = norm[pos..].chars().next().map_or(1, char::len_utf8);
                pos += ch_len;
            } else {
                ids.push(best_id[pos]);
                pos = next;
            }
        }
        if ids.is_empty() {
            ids.push(self.unk_id);
        }
        ids
    }
}

#[derive(Debug, Clone, Copy)]
struct PunctClassMap {
    comma_id: usize,
    period_id: usize,
    question_id: usize,
    upper_id: usize,
    cap_id: usize,
    mix_case_id: usize,
}

impl PunctClassMap {
    fn from_metadata(meta: &HashMap<String, String>) -> Self {
        let get = |key: &str, default: usize| -> usize {
            meta.get(key).and_then(|v| v.parse::<usize>().ok()).unwrap_or(default)
        };
        Self {
            comma_id: get("COMMA", 1),
            period_id: get("PERIOD", 2),
            question_id: get("QUESTION", 3),
            upper_id: get("UPPER", 1),
            cap_id: get("CAP", 2),
            mix_case_id: get("MIX_CASE", 3),
        }
    }
}

#[derive(Debug, Clone)]
struct ResidualConvBlock {
    channels: usize,
    kernel_size: usize,
    /// `[channels, channels, kernel_size]` row-major.
    weight: Vec<f32>,
    bias: Vec<f32>,
    norm_gamma: Vec<f32>,
    norm_beta: Vec<f32>,
    norm_eps: f32,
}

impl ResidualConvBlock {
    fn forward(&self, input: &[f32], seq_len: usize) -> Vec<f32> {
        let c = self.channels;
        let k = self.kernel_size;
        let pad_left = (k - 1) / 2;
        let mut out = vec![0.0f32; seq_len * c];

        for t in 0..seq_len {
            let dst = &mut out[t * c..(t + 1) * c];
            for (co, slot) in dst.iter_mut().enumerate() {
                let mut sum = self.bias[co];
                let w_co = &self.weight[co * c * k..(co + 1) * c * k];
                for ki in 0..k {
                    let src_t = t as isize + ki as isize - pad_left as isize;
                    if src_t >= 0 && (src_t as usize) < seq_len {
                        let x_row = &input[src_t as usize * c..(src_t as usize + 1) * c];
                        for ci in 0..c {
                            sum += x_row[ci] * w_co[ci * k + ki];
                        }
                    }
                }
                let relu_val = sum.max(0.0);
                *slot = input[t * c + co] + relu_val;
            }
            // Per-position LayerNorm across channels.
            let mut mean = 0.0f32;
            for &v in dst.iter() {
                mean += v;
            }
            mean /= c as f32;
            let mut var = 0.0f32;
            for &v in dst.iter() {
                let d = v - mean;
                var += d * d;
            }
            let inv_std = 1.0 / (var / c as f32 + self.norm_eps).sqrt();
            for (co, slot) in dst.iter_mut().enumerate() {
                *slot = (*slot - mean) * inv_std * self.norm_gamma[co] + self.norm_beta[co];
            }
        }
        out
    }
}

/// ONNX-layout LSTM layer (gate order `[i, o, f, c]`, unidirectional or bidirectional).
#[derive(Debug, Clone)]
struct OnnxLstmLayer {
    input_size: usize,
    hidden_size: usize,
    bidirectional: bool,
    /// Per direction: `W[dir]` stored `[4 * H, input_size]` row-major.
    w: Vec<Vec<f32>>,
    /// Per direction: `R[dir]` stored `[4 * H, H]` row-major.
    r: Vec<Vec<f32>>,
    /// Per direction: combined `Wb + Rb` of length `4 * H`.
    bias: Vec<Vec<f32>>,
}

impl OnnxLstmLayer {
    fn out_dim(&self) -> usize {
        if self.bidirectional { 2 * self.hidden_size } else { self.hidden_size }
    }

    fn forward(&self, input: &[f32], seq_len: usize) -> Vec<f32> {
        let h = self.hidden_size;
        let out_dim = self.out_dim();
        let mut out = vec![0.0f32; seq_len * out_dim];

        self.run_direction(0, input, seq_len, false, &mut out, 0, out_dim);
        if self.bidirectional {
            self.run_direction(1, input, seq_len, true, &mut out, h, out_dim);
        }
        out
    }

    #[allow(clippy::too_many_arguments)]
    fn run_direction(
        &self,
        dir: usize,
        input: &[f32],
        seq_len: usize,
        reverse: bool,
        out: &mut [f32],
        out_offset: usize,
        out_stride: usize,
    ) {
        let h = self.hidden_size;
        let in_dim = self.input_size;
        let gates_len = 4 * h;
        let w_dir = &self.w[dir];
        let r_dir = &self.r[dir];
        let b_dir = &self.bias[dir];

        let mut h_state = vec![0.0f32; h];
        let mut c_state = vec![0.0f32; h];
        let mut gates = vec![0.0f32; gates_len];

        for step in 0..seq_len {
            let t = if reverse { seq_len - 1 - step } else { step };
            let x_t = &input[t * in_dim..(t + 1) * in_dim];
            for g in 0..gates_len {
                let wx = dot_f32(&w_dir[g * in_dim..(g + 1) * in_dim], x_t);
                let rh = dot_f32(&r_dir[g * h..(g + 1) * h], &h_state);
                gates[g] = wx + rh + b_dir[g];
            }
            for j in 0..h {
                // ONNX LSTM gate order: [i, o, f, c].
                let it = sigmoid(gates[j]);
                let ot = sigmoid(gates[h + j]);
                let ft = sigmoid(gates[2 * h + j]);
                let ct_cand = gates[3 * h + j].tanh();
                let c_new = ft * c_state[j] + it * ct_cand;
                let h_new = ot * c_new.tanh();
                c_state[j] = c_new;
                h_state[j] = h_new;
            }
            let dst = &mut out[t * out_stride + out_offset..t * out_stride + out_offset + h];
            dst.copy_from_slice(&h_state);
        }
    }
}

#[derive(Debug, Clone)]
struct OutputHead {
    in_dim: usize,
    out_dim: usize,
    /// `[in_dim, out_dim]` matching ONNX `MatMul(x, W)`.
    weight_io: Vec<f32>,
    bias: Vec<f32>,
}

impl OutputHead {
    fn project(&self, x: &[f32]) -> Vec<f32> {
        let mut out = self.bias.clone();
        for (i, &xv) in x.iter().enumerate().take(self.in_dim) {
            let row = &self.weight_io[i * self.out_dim..(i + 1) * self.out_dim];
            for o in 0..self.out_dim {
                out[o] += xv * row[o];
            }
        }
        out
    }
}

/// Pure-Rust CNN-BiLSTM punctuation and capitalization engine loaded directly from ONNX + `bpe.vocab`.
#[derive(Debug, Clone)]
pub struct CnnBiLstmPunctuator {
    tokenizer: UnigramTokenizer,
    embedding_dim: usize,
    vocab_size: usize,
    embedding: Vec<f32>,
    conv_blocks: Vec<ResidualConvBlock>,
    lstm_layers: Vec<OnnxLstmLayer>,
    case_head: OutputHead,
    punct_head: OutputHead,
    classes: PunctClassMap,
}

impl CnnBiLstmPunctuator {
    /// Loads the model from a directory containing `bpe.vocab` and `model.int8.onnx` (or `model.onnx`).
    pub fn load_dir(model_dir: impl AsRef<Path>) -> Result<Self> {
        let dir = model_dir.as_ref();
        let int8_path = dir.join(MODEL_INT8_FILENAME);
        let fp32_path = dir.join(MODEL_FP32_FILENAME);
        let onnx_path = if int8_path.is_file() {
            int8_path
        } else if fp32_path.is_file() {
            fp32_path
        } else {
            return Err(UrduError::Model(format!(
                "neither {MODEL_INT8_FILENAME} nor {MODEL_FP32_FILENAME} found in '{}'",
                dir.display()
            )));
        };
        Self::load_files(&onnx_path, dir.join(VOCAB_FILENAME))
    }

    /// Loads the model from explicit ONNX and `bpe.vocab` paths.
    pub fn load_files(onnx_path: impl AsRef<Path>, vocab_path: impl AsRef<Path>) -> Result<Self> {
        let tokenizer = UnigramTokenizer::from_file(vocab_path)?;
        let model = OnnxModel::from_file(onnx_path)?;
        Self::from_onnx_and_tokenizer(&model, tokenizer)
    }

    /// Extracts CNN-BiLSTM weights from a parsed `OnnxModel` (supporting both quantized int8 and fp32 graphs).
    pub fn from_onnx_and_tokenizer(model: &OnnxModel, tokenizer: UnigramTokenizer) -> Result<Self> {
        let inits = &model.graph.initializers;
        let nodes = &model.graph.nodes;
        let classes = PunctClassMap::from_metadata(&model.metadata_props);

        let (embedding, vocab_size, embedding_dim) = extract_embedding(inits)?;
        let eps = extract_norm_eps(inits, nodes);
        let conv_blocks = extract_conv_blocks(inits, nodes, embedding_dim, eps)?;
        let lstm_layers = extract_lstm_layers(inits, nodes)?;
        let (case_head, punct_head) = extract_output_heads(inits, nodes)?;

        if lstm_layers.is_empty() {
            return Err(UrduError::Onnx("punctuation ONNX graph contains no LSTM layers".to_owned()));
        }
        let mut expected_in = embedding_dim;
        for (idx, layer) in lstm_layers.iter().enumerate() {
            if layer.input_size != expected_in {
                return Err(UrduError::Onnx(format!(
                    "LSTM layer {idx} input_size {} does not match previous output dim {expected_in}",
                    layer.input_size
                )));
            }
            expected_in = layer.out_dim();
        }
        let expected_head_in =
            expected_in.checked_mul(2).ok_or_else(|| UrduError::Onnx("decoder head input dim overflow".to_owned()))?;
        if case_head.in_dim != expected_head_in || punct_head.in_dim != expected_head_in {
            return Err(UrduError::Onnx(format!(
                "decoder head input dims ({}, {}) do not match 2 * LSTM hidden ({expected_head_in})",
                case_head.in_dim, punct_head.in_dim,
            )));
        }
        if case_head.out_dim == 0 || punct_head.out_dim == 0 {
            return Err(UrduError::Onnx("decoder head out_dim must be non-zero".to_owned()));
        }

        Ok(Self {
            tokenizer,
            embedding_dim,
            vocab_size,
            embedding,
            conv_blocks,
            lstm_layers,
            case_head,
            punct_head,
            classes,
        })
    }

    /// Runs CNN-BiLSTM punctuation and casing prediction on whitespace-separated text.
    pub fn restore(&self, text: &str) -> Result<String> {
        let words: Vec<&str> = text.split_whitespace().collect();
        if words.is_empty() {
            return Ok(String::new());
        }

        // Pack words into chunks of <= MAX_SEQ_LEN (200) subword tokens including <s> and </s>.
        let mut chunks: Vec<(Vec<usize>, Vec<bool>)> = Vec::new();
        let mut cur_tokens: Vec<usize> = vec![BOS_TOKEN_ID];
        let mut cur_valids: Vec<bool> = vec![true];

        for &word in &words {
            let mut subwords = self.tokenizer.encode_word(word);
            if subwords.len() > MAX_SEQ_LEN - 2 {
                subwords.truncate(MAX_SEQ_LEN - 2);
            }
            if cur_tokens.len() + subwords.len() > MAX_SEQ_LEN - 1 && cur_tokens.len() > 1 {
                cur_tokens.push(EOS_TOKEN_ID);
                cur_valids.push(true);
                cur_tokens.resize(MAX_SEQ_LEN, 0);
                cur_valids.resize(MAX_SEQ_LEN, false);
                chunks.push((cur_tokens, cur_valids));
                cur_tokens = vec![BOS_TOKEN_ID];
                cur_valids = vec![true];
            }
            for (idx, tid) in subwords.into_iter().enumerate() {
                cur_tokens.push(tid.min(self.vocab_size.saturating_sub(1)));
                cur_valids.push(idx == 0);
            }
        }
        cur_tokens.push(EOS_TOKEN_ID);
        cur_valids.push(true);
        cur_tokens.resize(MAX_SEQ_LEN, 0);
        cur_valids.resize(MAX_SEQ_LEN, false);
        chunks.push((cur_tokens, cur_valids));

        let mut case_preds: Vec<usize> = Vec::with_capacity(words.len());
        let mut punct_preds: Vec<usize> = Vec::with_capacity(words.len());

        for (tokens, valids) in &chunks {
            let (chunk_cases, chunk_puncts) = self.predict_chunk(tokens, valids)?;
            case_preds.extend_from_slice(&chunk_cases);
            punct_preds.extend_from_slice(&chunk_puncts);
        }

        if case_preds.len() != words.len() || punct_preds.len() != words.len() {
            return Err(UrduError::Model(format!(
                "prediction count ({}, {}) did not match word count ({})",
                case_preds.len(),
                punct_preds.len(),
                words.len()
            )));
        }

        Ok(format_restored_words(&words, &case_preds, &punct_preds, self.classes))
    }

    fn predict_chunk(&self, tokens: &[usize], valids: &[bool]) -> Result<(Vec<usize>, Vec<usize>)> {
        let seq_len = tokens.len();
        let d = self.embedding_dim;
        let mut h = vec![0.0f32; seq_len * d];
        for (t, &tid) in tokens.iter().enumerate() {
            let idx = tid.min(self.vocab_size - 1);
            h[t * d..(t + 1) * d].copy_from_slice(&self.embedding[idx * d..(idx + 1) * d]);
        }

        for conv in &self.conv_blocks {
            h = conv.forward(&h, seq_len);
        }

        // Gather only valid word-start positions (including <s> at index 0 and </s> at index label_len - 1).
        let mut compact = Vec::new();
        let mut label_len = 0usize;
        for (t, &is_valid) in valids.iter().enumerate() {
            if is_valid {
                compact.extend_from_slice(&h[t * d..(t + 1) * d]);
                label_len += 1;
            }
        }
        if label_len <= 2 {
            return Ok((Vec::new(), Vec::new()));
        }

        let mut rnn = compact;
        for layer in &self.lstm_layers {
            rnn = layer.forward(&rnn, label_len);
        }
        let h_dim = self.lstm_layers.last().expect("non-empty").out_dim();

        // Exclude <s> (t = 0) and </s> (t = label_len - 1).
        let active_count = label_len - 2;
        let mut case_preds = Vec::with_capacity(active_count);
        let mut punct_preds = Vec::with_capacity(active_count);
        let mut pair_buf = vec![0.0f32; 2 * h_dim];

        for t in 1..(label_len - 1) {
            let prev = t - 1;
            let next = t + 1;
            let cur_slice = &rnn[t * h_dim..(t + 1) * h_dim];

            // Case head sees [h[t - 1], h[t]].
            pair_buf[..h_dim].copy_from_slice(&rnn[prev * h_dim..(prev + 1) * h_dim]);
            pair_buf[h_dim..].copy_from_slice(cur_slice);
            let case_logits = self.case_head.project(&pair_buf);
            case_preds.push(argmax(&case_logits));

            // Punctuation head sees [h[t], h[t + 1]].
            pair_buf[..h_dim].copy_from_slice(cur_slice);
            pair_buf[h_dim..].copy_from_slice(&rnn[next * h_dim..(next + 1) * h_dim]);
            let punct_logits = self.punct_head.project(&pair_buf);
            punct_preds.push(argmax(&punct_logits));
        }

        Ok((case_preds, punct_preds))
    }
}

impl PunctuationBackend for CnnBiLstmPunctuator {
    fn punctuate(&self, text: &str) -> Result<String> {
        self.restore(text)
    }
}

fn format_restored_words(words: &[&str], case_preds: &[usize], punct_preds: &[usize], cls: PunctClassMap) -> String {
    let mut out = String::new();
    for i in 0..words.len() {
        if i > 0 {
            out.push(' ');
        }
        let word = words[i];
        let c = case_preds[i];
        if c == cls.upper_id {
            out.push_str(&word.to_uppercase());
        } else if c == cls.cap_id {
            let mut chars = word.chars();
            if let Some(first) = chars.next() {
                for up in first.to_uppercase() {
                    out.push(up);
                }
                out.push_str(chars.as_str());
            }
        } else {
            let _ = cls.mix_case_id;
            out.push_str(word);
        }

        let p = punct_preds[i];
        if p == cls.comma_id {
            out.push(',');
        } else if p == cls.period_id {
            out.push('.');
        } else if p == cls.question_id {
            out.push('?');
        }
    }
    out
}

fn extract_embedding(inits: &HashMap<String, OnnxTensor>) -> Result<(Vec<f32>, usize, usize)> {
    if let Some(t) = inits.get("embedding.weight") {
        if t.dims.len() != 2 || t.dims[0] == 0 || t.dims[1] == 0 {
            return Err(UrduError::Onnx(format!("unexpected embedding.weight dims {:?}", t.dims)));
        }
        return Ok((t.to_f32()?, t.dims[0], t.dims[1]));
    }
    if let Some(t) = inits.get("embedding.weight_quantized") {
        if t.dims.len() != 2 || t.dims[0] == 0 || t.dims[1] == 0 {
            return Err(UrduError::Onnx(format!("unexpected embedding.weight_quantized dims {:?}", t.dims)));
        }
        let scale = get_tensor(inits, "embedding.weight_scale")?.to_f32()?;
        let zp = get_tensor(inits, "embedding.weight_zero_point")?.to_f32()?;
        return Ok((t.dequantize_to_f32(&scale, &zp)?, t.dims[0], t.dims[1]));
    }
    Err(UrduError::Onnx("missing embedding.weight / embedding.weight_quantized initializer".to_owned()))
}

fn extract_norm_eps(inits: &HashMap<String, OnnxTensor>, nodes: &[OnnxNode]) -> f32 {
    if let Some(t) = inits.get("/encoder/layers.0/norm/Constant_output_0")
        && let Ok(v) = t.to_f32()
        && let Some(&eps) = v.first()
        && eps > 0.0
    {
        return eps;
    }
    for node in nodes {
        if node.op_type == "Constant"
            && node.outputs.iter().any(|o| o.contains("/norm/Constant_output_0"))
            && let Some(t) = node.attr_tensor("value")
            && let Ok(v) = t.to_f32()
            && let Some(&eps) = v.first()
            && eps > 0.0
        {
            return eps;
        }
    }
    DEFAULT_CONV_NORM_EPS
}

fn extract_conv_blocks(
    inits: &HashMap<String, OnnxTensor>,
    nodes: &[OnnxNode],
    expected_channels: usize,
    eps: f32,
) -> Result<Vec<ResidualConvBlock>> {
    let mut blocks = Vec::new();
    let mut idx = 0usize;
    while inits.contains_key(&format!("encoder.layers.{idx}.conv.bias")) {
        let prefix = format!("encoder.layers.{idx}");
        let w_fp32_name = format!("{prefix}.conv.weight");
        let w_q_name = format!("{prefix}.conv.weight_quantized");
        let (weight, dims) = if let Some(t) = inits.get(&w_fp32_name) {
            (t.to_f32()?, t.dims.clone())
        } else if let Some(t) = inits.get(&w_q_name) {
            let scale = get_tensor(inits, &format!("{prefix}.conv.weight_scale"))?.to_f32()?;
            let zp = get_tensor(inits, &format!("{prefix}.conv.weight_zero_point"))?.to_f32()?;
            (t.dequantize_to_f32(&scale, &zp)?, t.dims.clone())
        } else {
            return Err(UrduError::Onnx(format!("missing conv weight for {prefix}")));
        };
        if dims.len() != 3 || dims[0] != expected_channels || dims[1] != expected_channels || dims[2] == 0 {
            return Err(UrduError::Onnx(format!("unexpected conv weight dims {dims:?} for {prefix}")));
        }
        let bias = get_tensor(inits, &format!("{prefix}.conv.bias"))?.to_f32()?;
        let norm_gamma = get_tensor(inits, &format!("{prefix}.norm.gamma"))?.to_f32()?;
        let norm_beta = get_tensor(inits, &format!("{prefix}.norm.beta"))?.to_f32()?;
        if bias.len() != expected_channels
            || norm_gamma.len() != expected_channels
            || norm_beta.len() != expected_channels
        {
            return Err(UrduError::Onnx(format!("conv/norm parameter size mismatch for {prefix}")));
        }
        blocks.push(ResidualConvBlock {
            channels: expected_channels,
            kernel_size: dims[2],
            weight,
            bias,
            norm_gamma,
            norm_beta,
            norm_eps: eps,
        });
        idx += 1;
    }
    let _ = nodes;
    Ok(blocks)
}

fn extract_lstm_layers(inits: &HashMap<String, OnnxTensor>, nodes: &[OnnxNode]) -> Result<Vec<OnnxLstmLayer>> {
    let mut layers = Vec::new();
    for node in nodes {
        if node.op_type != "LSTM" && node.op_type != "DynamicQuantizeLSTM" {
            continue;
        }
        let bidirectional = node.attr_str("direction") == Some("bidirectional");
        let num_dir = if bidirectional { 2 } else { 1 };
        let hidden_size = node
            .attr_int("hidden_size")
            .and_then(|v| usize::try_from(v).ok())
            .ok_or_else(|| UrduError::Onnx(format!("{} missing hidden_size attribute", node.op_type)))?;
        if hidden_size == 0 {
            return Err(UrduError::Onnx(format!("{} hidden_size must be non-zero", node.op_type)));
        }
        let gates = hidden_size.checked_mul(4).ok_or_else(|| UrduError::Onnx("LSTM gate count overflow".to_owned()))?;
        let bias_len =
            hidden_size.checked_mul(8).ok_or_else(|| UrduError::Onnx("LSTM bias length overflow".to_owned()))?;
        if node.inputs.len() < 4 {
            return Err(UrduError::Onnx(format!("{} has fewer than 4 inputs", node.op_type)));
        }
        let b_tensor = get_tensor(inits, &node.inputs[3])?;
        if b_tensor.dims != vec![num_dir, bias_len] {
            return Err(UrduError::Onnx(format!(
                "LSTM bias '{}' dims {:?} != [{num_dir}, {bias_len}]",
                b_tensor.name, b_tensor.dims,
            )));
        }
        let b_all = b_tensor.to_f32()?;
        let mut bias = Vec::with_capacity(num_dir);
        for d in 0..num_dir {
            let base = d * bias_len;
            let mut combined = vec![0.0f32; gates];
            for g in 0..gates {
                combined[g] = b_all[base + g] + b_all[base + gates + g];
            }
            bias.push(combined);
        }

        let (input_size, w, r) = if node.op_type == "LSTM" {
            let w_t = get_tensor(inits, &node.inputs[1])?;
            let r_t = get_tensor(inits, &node.inputs[2])?;
            if w_t.dims.len() != 3 || w_t.dims[0] != num_dir || w_t.dims[1] != gates {
                return Err(UrduError::Onnx(format!("unexpected LSTM W dims {:?}", w_t.dims)));
            }
            let input_size = w_t.dims[2];
            if r_t.dims != vec![num_dir, gates, hidden_size] {
                return Err(UrduError::Onnx(format!("unexpected LSTM R dims {:?}", r_t.dims)));
            }
            let w_stride =
                gates.checked_mul(input_size).ok_or_else(|| UrduError::Onnx("LSTM W stride overflow".to_owned()))?;
            let r_stride =
                gates.checked_mul(hidden_size).ok_or_else(|| UrduError::Onnx("LSTM R stride overflow".to_owned()))?;
            let w_all = w_t.to_f32()?;
            let r_all = r_t.to_f32()?;
            let w_dirs = (0..num_dir).map(|d| w_all[d * w_stride..(d + 1) * w_stride].to_vec()).collect();
            let r_dirs = (0..num_dir).map(|d| r_all[d * r_stride..(d + 1) * r_stride].to_vec()).collect();
            (input_size, w_dirs, r_dirs)
        } else {
            // DynamicQuantizeLSTM stores quantized W as [num_dir, input_size, 4*H] and R as [num_dir, H, 4*H].
            if node.inputs.len() < 12 {
                return Err(UrduError::Onnx(
                    "DynamicQuantizeLSTM missing quantization scale/zero_point inputs".to_owned(),
                ));
            }
            let w_t = get_tensor(inits, &node.inputs[1])?;
            let r_t = get_tensor(inits, &node.inputs[2])?;
            let w_scale = get_tensor(inits, &node.inputs[8])?.to_f32()?;
            let w_zp = get_tensor(inits, &node.inputs[9])?.to_f32()?;
            let r_scale = get_tensor(inits, &node.inputs[10])?.to_f32()?;
            let r_zp = get_tensor(inits, &node.inputs[11])?.to_f32()?;

            if w_t.dims.len() != 3 || w_t.dims[0] != num_dir || w_t.dims[2] != gates {
                return Err(UrduError::Onnx(format!("unexpected DynamicQuantizeLSTM W dims {:?}", w_t.dims)));
            }
            let input_size = w_t.dims[1];
            if r_t.dims != vec![num_dir, hidden_size, gates] {
                return Err(UrduError::Onnx(format!("unexpected DynamicQuantizeLSTM R dims {:?}", r_t.dims)));
            }
            let w_stride = input_size
                .checked_mul(gates)
                .ok_or_else(|| UrduError::Onnx("DynamicQuantizeLSTM W stride overflow".to_owned()))?;
            let r_stride = hidden_size
                .checked_mul(gates)
                .ok_or_else(|| UrduError::Onnx("DynamicQuantizeLSTM R stride overflow".to_owned()))?;

            let w_deq = w_t.dequantize_to_f32(&w_scale, &w_zp)?;
            let r_deq = r_t.dequantize_to_f32(&r_scale, &r_zp)?;
            let mut w_dirs = Vec::with_capacity(num_dir);
            let mut r_dirs = Vec::with_capacity(num_dir);
            for d in 0..num_dir {
                w_dirs.push(transpose_2d(&w_deq[d * w_stride..(d + 1) * w_stride], input_size, gates));
                r_dirs.push(transpose_2d(&r_deq[d * r_stride..(d + 1) * r_stride], hidden_size, gates));
            }
            (input_size, w_dirs, r_dirs)
        };

        layers.push(OnnxLstmLayer { input_size, hidden_size, bidirectional, w, r, bias });
    }
    Ok(layers)
}

fn extract_output_heads(inits: &HashMap<String, OnnxTensor>, nodes: &[OnnxNode]) -> Result<(OutputHead, OutputHead)> {
    let matmul_nodes: Vec<&OnnxNode> =
        nodes.iter().filter(|n| n.op_type == "MatMul" || n.op_type == "MatMulInteger").collect();
    if matmul_nodes.len() < 2 {
        return Err(UrduError::Onnx("expected 2 decoder MatMul/MatMulInteger nodes".to_owned()));
    }
    let case_node = matmul_nodes
        .iter()
        .copied()
        .find(|n| n.outputs.iter().any(|o| o.contains("decoder_case")))
        .unwrap_or(matmul_nodes[matmul_nodes.len() - 2]);
    let punct_node = matmul_nodes
        .iter()
        .copied()
        .find(|n| n.outputs.iter().any(|o| o.contains("decoder_punct")))
        .unwrap_or(matmul_nodes[matmul_nodes.len() - 1]);

    let case_bias = get_tensor(inits, "decoder_case.bias")?.to_f32()?;
    let punct_bias = get_tensor(inits, "decoder_punct.bias")?.to_f32()?;
    let case_head = build_output_head(inits, case_node, case_bias)?;
    let punct_head = build_output_head(inits, punct_node, punct_bias)?;
    Ok((case_head, punct_head))
}

fn build_output_head(inits: &HashMap<String, OnnxTensor>, node: &OnnxNode, bias: Vec<f32>) -> Result<OutputHead> {
    if node.inputs.len() < 2 {
        return Err(UrduError::Onnx("decoder matmul node missing weight input".to_owned()));
    }
    let weight_name = &node.inputs[1];
    let w_t = get_tensor(inits, weight_name)?;
    if w_t.dims.len() != 2 {
        return Err(UrduError::Onnx(format!("decoder weight '{weight_name}' dims {:?} not 2D", w_t.dims)));
    }
    let (in_dim, out_dim) = (w_t.dims[0], w_t.dims[1]);
    if bias.len() != out_dim {
        return Err(UrduError::Onnx(format!(
            "decoder bias len {} does not match weight out_dim {out_dim}",
            bias.len()
        )));
    }
    let weight_io = if node.op_type == "MatMulInteger" {
        let base = weight_name.strip_suffix("_quantized").unwrap_or(weight_name);
        let scale = get_tensor(inits, &format!("{base}_scale"))?.to_f32()?;
        let zp = match node.inputs.get(3).map(String::as_str) {
            Some("") => vec![0.0f32],
            Some(zp_name) => get_tensor(inits, zp_name)?.to_f32()?,
            None => match inits.get(&format!("{base}_zero_point")) {
                Some(t) => t.to_f32()?,
                None => vec![0.0f32],
            },
        };
        if scale.len() == out_dim && scale.len() != 1 {
            w_t.dequantize_to_f32_axis(&scale, &zp, 1)?
        } else {
            w_t.dequantize_to_f32(&scale, &zp)?
        }
    } else {
        w_t.to_f32()?
    };
    Ok(OutputHead { in_dim, out_dim, weight_io, bias })
}

fn get_tensor<'a>(inits: &'a HashMap<String, OnnxTensor>, name: &str) -> Result<&'a OnnxTensor> {
    inits.get(name).ok_or_else(|| UrduError::Onnx(format!("missing initializer '{name}'")))
}

fn transpose_2d(src: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut dst = vec![0.0f32; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            dst[c * rows + r] = src[r * cols + c];
        }
    }
    dst
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn argmax(values: &[f32]) -> usize {
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in values.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    best_i
}

/// Safely extracts a POSIX ustar/GNU tar archive into `dest_dir`, rejecting links, `..`, and absolute paths.
pub fn extract_tar_safely<R: Read>(mut reader: R, dest_dir: &Path) -> Result<Vec<PathBuf>> {
    fs::create_dir_all(dest_dir)?;
    let canonical_root = fs::canonicalize(dest_dir)?;
    let mut extracted = Vec::new();
    let mut total_written = 0u64;
    let mut pending_long_name: Option<String> = None;

    loop {
        let mut header = [0u8; 512];
        if !read_exact_or_eof(&mut reader, &mut header)? {
            break;
        }
        if header.iter().all(|&b| b == 0) {
            break;
        }
        verify_tar_checksum(&header)?;

        let typeflag = header[156];
        let size = parse_tar_octal(&header[124..136])?;
        let padded_size = size
            .checked_next_multiple_of(512)
            .ok_or_else(|| UrduError::Archive("tar entry padded size overflow".to_owned()))?;

        if typeflag == b'L' {
            if size > MAX_TAR_PATH_BYTES as u64 {
                return Err(UrduError::Archive("tar long filename exceeds limit".to_owned()));
            }
            let mut name_buf = vec![0u8; size as usize];
            reader.read_exact(&mut name_buf)?;
            skip_exact(&mut reader, padded_size - size)?;
            let name_str = String::from_utf8_lossy(&name_buf).trim_end_matches('\0').to_owned();
            pending_long_name = Some(name_str);
            continue;
        }

        if typeflag == b'x' || typeflag == b'g' {
            if size > 64 * 1024 {
                return Err(UrduError::Archive("oversized PAX header".to_owned()));
            }
            skip_exact(&mut reader, padded_size)?;
            continue;
        }

        if matches!(typeflag, b'1' | b'2' | b'3' | b'4' | b'6') {
            return Err(UrduError::Archive(format!(
                "punctuation model archive contains forbidden link or special entry (type '{}')",
                typeflag as char
            )));
        }

        let raw_path = if let Some(long) = pending_long_name.take() { long } else { tar_header_path(&header) };
        let is_dir = typeflag == b'5' || raw_path.ends_with('/');
        let Some(rel_path) = sanitize_archive_rel_path(&raw_path, is_dir)? else {
            skip_exact(&mut reader, padded_size)?;
            continue;
        };
        let target = canonical_root.join(&rel_path);
        if !target.starts_with(&canonical_root) {
            return Err(UrduError::Archive("punctuation model archive contains an unsafe path".to_owned()));
        }

        if is_dir {
            fs::create_dir_all(&target)?;
            skip_exact(&mut reader, padded_size)?;
            continue;
        }

        if typeflag != b'0' && typeflag != 0 {
            skip_exact(&mut reader, padded_size)?;
            continue;
        }

        total_written = total_written
            .checked_add(size)
            .ok_or_else(|| UrduError::Archive("archive extraction size overflow".to_owned()))?;
        if total_written > MAX_ARCHIVE_EXTRACT_BYTES {
            return Err(UrduError::Archive("archive exceeds maximum safe extracted size".to_owned()));
        }

        if let Some(parent) = target.parent() {
            fs::create_dir_all(parent)?;
        }
        let mut out_file = File::create(&target)?;
        let mut limited = (&mut reader).take(size);
        let copied = io::copy(&mut limited, &mut out_file)?;
        if copied != size {
            return Err(UrduError::Archive("truncated tar file entry".to_owned()));
        }
        skip_exact(&mut reader, padded_size - size)?;
        extracted.push(target);
    }

    Ok(extracted)
}

/// Safely decompresses a `.tar.bz2` byte stream and extracts it into `dest_dir`.
pub fn extract_tar_bz2_safely(bz2_bytes: &[u8], dest_dir: &Path) -> Result<Vec<PathBuf>> {
    let tar_bytes = decompress_bzip2(bz2_bytes)?;
    extract_tar_safely(io::Cursor::new(tar_bytes), dest_dir)
}

fn sanitize_archive_rel_path(raw: &str, allow_root_dir: bool) -> Result<Option<PathBuf>> {
    if raw.is_empty() || raw.contains('\0') || raw.starts_with('/') || raw.starts_with('\\') {
        return Err(UrduError::Archive(format!("unsafe archive path '{raw}'")));
    }
    let mut clean = PathBuf::new();
    for comp in Path::new(raw).components() {
        match comp {
            Component::Normal(part) => {
                let s = part.to_string_lossy();
                if s.contains(':') {
                    return Err(UrduError::Archive(format!("unsafe archive path component '{s}'")));
                }
                clean.push(part);
            }
            Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err(UrduError::Archive(format!("punctuation model archive contains an unsafe path '{raw}'")));
            }
        }
    }
    if clean.as_os_str().is_empty() {
        if allow_root_dir {
            return Ok(None);
        }
        return Err(UrduError::Archive("empty archive entry path".to_owned()));
    }
    Ok(Some(clean))
}

fn tar_header_path(header: &[u8; 512]) -> String {
    let name = cstr_slice(&header[0..100]);
    let prefix = cstr_slice(&header[345..500]);
    if prefix.is_empty() { name.to_owned() } else { format!("{prefix}/{name}") }
}

fn cstr_slice(bytes: &[u8]) -> &str {
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    std::str::from_utf8(&bytes[..end]).unwrap_or("")
}

fn parse_tar_octal(field: &[u8]) -> Result<u64> {
    if field.first().copied().is_some_and(|b| b & 0x80 != 0) {
        if field[0] & 0x40 != 0 {
            return Err(UrduError::Archive("negative tar binary size is unsupported".to_owned()));
        }
        let mut val = (field[0] & 0x7F) as u64;
        for &b in &field[1..] {
            val = val
                .checked_mul(256)
                .and_then(|v| v.checked_add(b as u64))
                .ok_or_else(|| UrduError::Archive("tar binary size overflow".to_owned()))?;
        }
        return Ok(val);
    }
    let s = cstr_slice(field).trim();
    if s.is_empty() {
        return Ok(0);
    }
    u64::from_str_radix(s, 8).map_err(|_| UrduError::Archive(format!("invalid tar octal field '{s}'")))
}

fn verify_tar_checksum(header: &[u8; 512]) -> Result<()> {
    let expected = parse_tar_octal(&header[148..156])?;
    let mut unsigned_sum = 0u64;
    let mut signed_sum = 0i64;
    for (i, &b) in header.iter().enumerate() {
        let v = if (148..156).contains(&i) { b' ' } else { b };
        unsigned_sum += v as u64;
        signed_sum += (v as i8) as i64;
    }
    if unsigned_sum == expected || (signed_sum >= 0 && signed_sum as u64 == expected) {
        return Ok(());
    }
    Err(UrduError::Archive("invalid tar header checksum".to_owned()))
}

fn read_exact_or_eof<R: Read>(reader: &mut R, buf: &mut [u8]) -> Result<bool> {
    let mut offset = 0usize;
    while offset < buf.len() {
        let n = reader.read(&mut buf[offset..])?;
        if n == 0 {
            if offset == 0 {
                return Ok(false);
            }
            return Err(UrduError::Archive("unexpected EOF inside tar header".to_owned()));
        }
        offset += n;
    }
    Ok(true)
}

fn skip_exact<R: Read>(reader: &mut R, mut count: u64) -> Result<()> {
    let mut scratch = [0u8; 4096];
    while count > 0 {
        let want = (count as usize).min(scratch.len());
        let n = reader.read(&mut scratch[..want])?;
        if n == 0 {
            return Err(UrduError::Archive("unexpected EOF skipping tar padding".to_owned()));
        }
        count -= n as u64;
    }
    Ok(())
}

/// Pure-Rust bounds-checked BZip2 decoder (RFC/libbzip2 format, CRC-verified).
pub fn decompress_bzip2(input: &[u8]) -> Result<Vec<u8>> {
    struct BitReader<'a> {
        data: &'a [u8],
        byte_pos: usize,
        bit_buf: u64,
        bits_in_buf: u32,
    }
    impl<'a> BitReader<'a> {
        fn new(data: &'a [u8]) -> Self {
            Self { data, byte_pos: 0, bit_buf: 0, bits_in_buf: 0 }
        }
        fn read_bits(&mut self, n: u32) -> Result<u32> {
            while self.bits_in_buf < n {
                if self.byte_pos >= self.data.len() {
                    return Err(UrduError::Archive("truncated bzip2 bitstream".to_owned()));
                }
                self.bit_buf = (self.bit_buf << 8) | self.data[self.byte_pos] as u64;
                self.byte_pos += 1;
                self.bits_in_buf += 8;
            }
            self.bits_in_buf -= n;
            let mask = if n == 32 { u32::MAX as u64 } else { (1u64 << n) - 1 };
            Ok(((self.bit_buf >> self.bits_in_buf) & mask) as u32)
        }
    }

    let mut br = BitReader::new(input);
    if br.read_bits(8)? != b'B' as u32 || br.read_bits(8)? != b'Z' as u32 || br.read_bits(8)? != b'h' as u32 {
        return Err(UrduError::Archive("invalid bzip2 header magic".to_owned()));
    }
    let level = br.read_bits(8)?;
    if !(b'1' as u32..=b'9' as u32).contains(&level) {
        return Err(UrduError::Archive("invalid bzip2 block size level".to_owned()));
    }
    let max_block_size = (level - b'0' as u32) as usize * 100_000;

    let mut out = Vec::new();
    let mut combined_crc = 0u32;

    loop {
        let mut magic = 0u64;
        for _ in 0..6 {
            magic = (magic << 8) | br.read_bits(8)? as u64;
        }
        if magic == 0x1772_4538_5090 {
            let stream_crc = br.read_bits(32)?;
            if stream_crc != combined_crc {
                return Err(UrduError::Archive("bzip2 stream CRC mismatch".to_owned()));
            }
            break;
        }
        if magic != 0x3141_5926_5359 {
            return Err(UrduError::Archive("invalid bzip2 block magic".to_owned()));
        }

        let block_crc = br.read_bits(32)?;
        let randomised = br.read_bits(1)?;
        if randomised != 0 {
            return Err(UrduError::Archive("deprecated randomised bzip2 blocks are unsupported".to_owned()));
        }
        let orig_ptr = br.read_bits(24)? as usize;

        // Symbol map (16x16 bitmap).
        let used_groups = br.read_bits(16)?;
        let mut seq_to_unseq = Vec::with_capacity(256);
        for g in 0..16 {
            if (used_groups & (1 << (15 - g))) != 0 {
                let group_bits = br.read_bits(16)?;
                for j in 0..16 {
                    if (group_bits & (1 << (15 - j))) != 0 {
                        seq_to_unseq.push((g * 16 + j) as u8);
                    }
                }
            }
        }
        let n_in_use = seq_to_unseq.len();
        if n_in_use == 0 {
            return Err(UrduError::Archive("bzip2 block has empty symbol map".to_owned()));
        }
        let alpha_size = n_in_use + 2;
        let eob = alpha_size - 1;

        let n_groups = br.read_bits(3)? as usize;
        if !(2..=6).contains(&n_groups) {
            return Err(UrduError::Archive("invalid bzip2 Huffman group count".to_owned()));
        }
        let n_selectors = br.read_bits(15)? as usize;
        if n_selectors == 0 {
            return Err(UrduError::Archive("bzip2 block has zero selectors".to_owned()));
        }

        let mut selector_mtf = vec![0u8; n_selectors];
        for slot in &mut selector_mtf {
            let mut count = 0u8;
            while br.read_bits(1)? != 0 {
                count = count.checked_add(1).ok_or_else(|| UrduError::Archive("selector overflow".to_owned()))?;
                if count as usize >= n_groups {
                    return Err(UrduError::Archive("invalid bzip2 selector index".to_owned()));
                }
            }
            *slot = count;
        }
        let mut mtf_pos: Vec<u8> = (0..n_groups as u8).collect();
        let mut selectors = vec![0usize; n_selectors];
        for (i, &idx) in selector_mtf.iter().enumerate() {
            let v = mtf_pos.remove(idx as usize);
            mtf_pos.insert(0, v);
            selectors[i] = v as usize;
        }

        // Read canonical Huffman code lengths for each group.
        struct HuffTable {
            min_len: u32,
            max_len: u32,
            limit: [i32; 22],
            base: [i32; 22],
            perm: Vec<u16>,
        }
        let mut tables = Vec::with_capacity(n_groups);
        for _ in 0..n_groups {
            let mut lengths = vec![0u32; alpha_size];
            let mut curr = br.read_bits(5)? as i32;
            for len_slot in &mut lengths {
                loop {
                    if !(1..=20).contains(&curr) {
                        return Err(UrduError::Archive("bzip2 Huffman length out of range".to_owned()));
                    }
                    if br.read_bits(1)? == 0 {
                        break;
                    }
                    if br.read_bits(1)? == 0 {
                        curr += 1;
                    } else {
                        curr -= 1;
                    }
                }
                *len_slot = curr as u32;
            }
            let min_len = *lengths.iter().min().unwrap_or(&1);
            let max_len = *lengths.iter().max().unwrap_or(&1);
            let mut perm = Vec::with_capacity(alpha_size);
            for len in min_len..=max_len {
                for (sym, &l) in lengths.iter().enumerate() {
                    if l == len {
                        perm.push(sym as u16);
                    }
                }
            }
            let mut base = [0i32; 22];
            let mut limit = [-1i32; 22];
            for &l in &lengths {
                base[(l + 1) as usize] += 1;
            }
            for i in 1..22 {
                base[i] += base[i - 1];
            }
            let mut vec_code = 0i32;
            for len in min_len..=max_len {
                let count = base[(len + 1) as usize] - base[len as usize];
                vec_code += count;
                limit[len as usize] = vec_code - 1;
                vec_code <<= 1;
            }
            for len in (min_len + 1)..=max_len {
                base[len as usize] = ((limit[(len - 1) as usize] + 1) << 1) - base[len as usize];
            }
            tables.push(HuffTable { min_len, max_len, limit, base, perm });
        }

        // Decode MTF + RLE2 stream into BWT byte array.
        let mut yy: Vec<u8> = (0..n_in_use as u8).collect();
        let mut bwt = Vec::with_capacity(max_block_size.min(65_536));
        let mut group_no = 0usize;
        let mut group_pos = 0usize;
        let mut cur_table = selectors[0];

        'decode: loop {
            if group_pos == 0 {
                if group_no >= selectors.len() {
                    return Err(UrduError::Archive("bzip2 selector list exhausted".to_owned()));
                }
                cur_table = selectors[group_no];
                group_no += 1;
                group_pos = 50;
            }
            group_pos -= 1;

            let tbl = &tables[cur_table];
            let mut zn = tbl.min_len;
            let mut zvec = br.read_bits(zn)? as i32;
            while zvec > tbl.limit[zn as usize] {
                zn += 1;
                if zn > tbl.max_len {
                    return Err(UrduError::Archive("invalid bzip2 Huffman codeword".to_owned()));
                }
                zvec = (zvec << 1) | br.read_bits(1)? as i32;
            }
            let perm_idx = (zvec - tbl.base[zn as usize]) as usize;
            let next_sym = *tbl
                .perm
                .get(perm_idx)
                .ok_or_else(|| UrduError::Archive("bzip2 Huffman perm index out of range".to_owned()))?
                as usize;

            if next_sym == eob {
                break 'decode;
            }
            if next_sym == 0 || next_sym == 1 {
                let mut run_len = 0usize;
                let mut shift = 0u32;
                let mut sym = next_sym;
                loop {
                    let add = (sym + 1)
                        .checked_shl(shift)
                        .ok_or_else(|| UrduError::Archive("bzip2 RLE overflow".to_owned()))?;
                    run_len = run_len
                        .checked_add(add)
                        .ok_or_else(|| UrduError::Archive("bzip2 RLE length overflow".to_owned()))?;
                    if bwt.len() + run_len > max_block_size {
                        return Err(UrduError::Archive("bzip2 block exceeds declared block size".to_owned()));
                    }
                    shift += 1;

                    if group_pos == 0 {
                        if group_no >= selectors.len() {
                            return Err(UrduError::Archive("bzip2 selector list exhausted".to_owned()));
                        }
                        cur_table = selectors[group_no];
                        group_no += 1;
                        group_pos = 50;
                    }
                    group_pos -= 1;
                    let t2 = &tables[cur_table];
                    let mut zn2 = t2.min_len;
                    let mut zv2 = br.read_bits(zn2)? as i32;
                    while zv2 > t2.limit[zn2 as usize] {
                        zn2 += 1;
                        if zn2 > t2.max_len {
                            return Err(UrduError::Archive("invalid bzip2 Huffman codeword".to_owned()));
                        }
                        zv2 = (zv2 << 1) | br.read_bits(1)? as i32;
                    }
                    let pi2 = (zv2 - t2.base[zn2 as usize]) as usize;
                    let s2 = *t2
                        .perm
                        .get(pi2)
                        .ok_or_else(|| UrduError::Archive("bzip2 Huffman perm index out of range".to_owned()))?
                        as usize;

                    if s2 == 0 || s2 == 1 {
                        sym = s2;
                        continue;
                    }
                    let ch = seq_to_unseq[yy[0] as usize];
                    bwt.resize(bwt.len() + run_len, ch);
                    if s2 == eob {
                        break 'decode;
                    }
                    let idx = s2 - 1;
                    if idx >= yy.len() {
                        return Err(UrduError::Archive("bzip2 MTF index out of range".to_owned()));
                    }
                    let v = yy.remove(idx);
                    yy.insert(0, v);
                    if bwt.len() >= max_block_size {
                        return Err(UrduError::Archive("bzip2 block overflow".to_owned()));
                    }
                    bwt.push(seq_to_unseq[v as usize]);
                    break;
                }
                continue;
            }
            let idx = next_sym - 1;
            if idx >= yy.len() {
                return Err(UrduError::Archive("bzip2 MTF index out of range".to_owned()));
            }
            let v = yy.remove(idx);
            yy.insert(0, v);
            if bwt.len() >= max_block_size {
                return Err(UrduError::Archive("bzip2 block overflow".to_owned()));
            }
            bwt.push(seq_to_unseq[v as usize]);
        }

        // Inverse Burrows-Wheeler Transform + RLE1 decoding + BZip2 CRC32 check.
        let n = bwt.len();
        if orig_ptr >= n {
            return Err(UrduError::Archive("bzip2 orig_ptr out of bounds".to_owned()));
        }
        let mut counts = [0usize; 256];
        for &b in &bwt {
            counts[b as usize] += 1;
        }
        let mut base_pos = [0usize; 256];
        let mut sum = 0usize;
        for i in 0..256 {
            base_pos[i] = sum;
            sum += counts[i];
        }
        let mut tt = vec![0usize; n];
        for (i, &b) in bwt.iter().enumerate() {
            let p = base_pos[b as usize];
            tt[p] = i;
            base_pos[b as usize] = p + 1;
        }

        let mut crc = 0xFFFF_FFFFu32;
        let mut ptr = tt[orig_ptr];
        let mut emitted = 0usize;
        let mut prev_byte = 0u8;
        let mut run_count = 0u8;
        while emitted < n {
            let b = bwt[ptr];
            ptr = tt[ptr];
            emitted += 1;

            if run_count == 4 {
                let repeat = b as usize;
                if (out.len() + repeat) as u64 > MAX_ARCHIVE_EXTRACT_BYTES {
                    return Err(UrduError::Archive("bzip2 output exceeds safety limit".to_owned()));
                }
                for _ in 0..repeat {
                    out.push(prev_byte);
                    crc = bzip2_crc_byte(crc, prev_byte);
                }
                run_count = 0;
            } else {
                if (out.len() + 1) as u64 > MAX_ARCHIVE_EXTRACT_BYTES {
                    return Err(UrduError::Archive("bzip2 output exceeds safety limit".to_owned()));
                }
                out.push(b);
                crc = bzip2_crc_byte(crc, b);
                if run_count == 0 || b != prev_byte {
                    prev_byte = b;
                    run_count = 1;
                } else {
                    run_count += 1;
                }
            }
        }
        let calc_crc = !crc;
        if calc_crc != block_crc {
            return Err(UrduError::Archive(format!(
                "bzip2 block CRC mismatch (expected {block_crc:#010x}, got {calc_crc:#010x})"
            )));
        }
        combined_crc = combined_crc.rotate_left(1) ^ calc_crc;
    }

    Ok(out)
}

fn bzip2_crc_byte(crc: u32, byte: u8) -> u32 {
    let mut c = crc ^ ((byte as u32) << 24);
    for _ in 0..8 {
        if (c & 0x8000_0000) != 0 {
            c = (c << 1) ^ 0x04C1_1DB7;
        } else {
            c <<= 1;
        }
    }
    c
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::onnx::test_encoder::*;

    #[test]
    fn stage_short_circuits_terminal_punctuation_and_falls_back_gracefully() {
        struct UpperBackend;
        impl PunctuationBackend for UpperBackend {
            fn punctuate(&self, text: &str) -> Result<String> {
                Ok(format!("{}.", text.to_uppercase()))
            }
        }

        let stage = PunctuationStage::new(Some(Box::new(UpperBackend)));
        assert!(stage.is_available());
        assert_eq!(stage.apply("hello world"), "HELLO WORLD.");
        assert_eq!(stage.apply("Already punctuated."), "Already punctuated.");
        assert_eq!(stage.apply("Is it done?"), "Is it done?");
        assert_eq!(stage.apply("Great news!"), "Great news!");

        struct FailingBackend;
        impl PunctuationBackend for FailingBackend {
            fn punctuate(&self, _text: &str) -> Result<String> {
                Err(UrduError::Model("boom".to_owned()))
            }
        }
        let failing = PunctuationStage::new(Some(Box::new(FailingBackend)));
        assert_eq!(failing.apply("keep me intact"), "keep me intact");

        let missing = PunctuationStage::from_models_dir(Path::new("nonexistent-models-dir-12345"));
        assert!(!missing.is_available());
        assert_eq!(missing.apply("plain text"), "plain text");
    }

    #[test]
    fn unigram_tokenizer_segments_words_with_sentencepiece_prefix() {
        let vocab = "<unk>\t0.0\n<s>\t0.0\n</s>\t0.0\n▁hello\t-3.0\n▁world\t-4.0\n▁he\t-5.0\nllo\t-5.0\n";
        let tok = UnigramTokenizer::from_vocab_str(vocab).unwrap();
        assert_eq!(tok.vocab_size(), 7);
        assert_eq!(tok.encode_word("hello"), vec![3]);
        assert_eq!(tok.encode_word("Hello"), vec![3]);
        assert_eq!(tok.encode_word("world"), vec![4]);
        assert_eq!(tok.encode_word("zzzz"), vec![0]);

        assert!(UnigramTokenizer::from_vocab_str("<unk>\tNaN\n").is_err());
        assert!(UnigramTokenizer::from_vocab_str("<unk>\tinf\n").is_err());
        assert!(UnigramTokenizer::from_vocab_str("<unk>\t-inf\n").is_err());
    }

    #[test]
    fn synthetic_cnn_bilstm_onnx_restores_casing_and_punctuation() {
        // Minimal valid CNN-BiLSTM ONNX graph: V=8, D=2, 1 conv block, 1 BiLSTM (H=2), 1 UniLSTM (H=2).
        let vocab = "<unk>\t0.0\n<s>\t0.0\n</s>\t0.0\n▁hello\t-1.0\n▁world\t-1.0\n";
        let tok = UnigramTokenizer::from_vocab_str(vocab).unwrap();

        let inits = vec![
            encode_tensor_f32("embedding.weight", &[5, 2], &[0.0; 10]),
            encode_tensor_f32("encoder.layers.0.conv.weight", &[2, 2, 3], &[0.0; 12]),
            encode_tensor_f32("encoder.layers.0.conv.bias", &[2], &[0.0; 2]),
            encode_tensor_f32("encoder.layers.0.norm.gamma", &[2], &[1.0, 1.0]),
            encode_tensor_f32("encoder.layers.0.norm.beta", &[2], &[0.0, 0.0]),
            // BiLSTM layer (2 directions, H=2, input=2)
            encode_tensor_f32("w0", &[2, 8, 2], &[0.0; 32]),
            encode_tensor_f32("r0", &[2, 8, 2], &[0.0; 32]),
            encode_tensor_f32("b0", &[2, 16], &[0.0; 32]),
            // UniLSTM layer (1 direction, H=2, input=4)
            encode_tensor_f32("w1", &[1, 8, 4], &[0.0; 32]),
            encode_tensor_f32("r1", &[1, 8, 2], &[0.0; 16]),
            encode_tensor_f32("b1", &[1, 16], &[0.0; 16]),
            // Zero weights + explicit biases so CAP (id=2) and QUESTION (id=3) win deterministically.
            encode_tensor_f32("w_case", &[4, 4], &[0.0; 16]),
            encode_tensor_f32("decoder_case.bias", &[4], &[0.0, 0.0, 5.0, 0.0]),
            encode_tensor_f32("w_punct", &[4, 4], &[0.0; 16]),
            encode_tensor_f32("decoder_punct.bias", &[4], &[0.0, 0.0, 0.0, 5.0]),
        ];
        let nodes = vec![
            encode_node(
                "LSTM",
                &["x0", "w0", "r0", "b0"],
                &["y0"],
                &[encode_attr_str("direction", "bidirectional"), encode_attr_int("hidden_size", 2)],
            ),
            encode_node("LSTM", &["y0", "w1", "r1", "b1"], &["y1"], &[encode_attr_int("hidden_size", 2)]),
            encode_node("MatMul", &["c_in", "w_case"], &["/decoder_case/MatMul_output_0"], &[]),
            encode_node("MatMul", &["p_in", "w_punct"], &["/decoder_punct/MatMul_output_0"], &[]),
        ];
        let onnx_bytes = encode_model(
            &[
                ("NO_PUNCT", "0"),
                ("COMMA", "1"),
                ("PERIOD", "2"),
                ("QUESTION", "3"),
                ("LOWER", "0"),
                ("UPPER", "1"),
                ("CAP", "2"),
                ("MIX_CASE", "3"),
            ],
            &nodes,
            &inits,
        );
        let model = OnnxModel::from_bytes(&onnx_bytes).unwrap();
        let punctuator = CnnBiLstmPunctuator::from_onnx_and_tokenizer(&model, tok.clone()).unwrap();
        let stage = PunctuationStage::new(Some(Box::new(punctuator)));
        assert_eq!(stage.apply("hello world"), "Hello? World?");

        // MatMulInteger with optional empty zero_point input ("") must default to 0.0.
        let mut q_inits = inits[..11].to_vec();
        let encode_u8_tensor = |name: &str, dims: &[usize], raw: &[u8]| {
            let mut t = Vec::new();
            for &d in dims {
                push_tag(&mut t, 1, 0);
                push_varint(&mut t, d as u64);
            }
            push_tag(&mut t, 2, 0);
            push_varint(&mut t, crate::onnx::OnnxDataType::Uint8 as u64);
            push_bytes(&mut t, 8, name.as_bytes());
            push_bytes(&mut t, 9, raw);
            t
        };
        q_inits.push(encode_u8_tensor("w_case_quantized", &[4, 4], &[0u8; 16]));
        q_inits.push(encode_tensor_f32("w_case_scale", &[], &[0.5]));
        q_inits.push(encode_tensor_f32("decoder_case.bias", &[4], &[0.0, 5.0, 0.0, 0.0]));
        q_inits.push(encode_u8_tensor("w_punct_quantized", &[4, 4], &[0u8; 16]));
        q_inits.push(encode_tensor_f32("w_punct_scale", &[], &[0.5]));
        q_inits.push(encode_tensor_f32("decoder_punct.bias", &[4], &[0.0, 0.0, 5.0, 0.0]));
        let q_nodes = vec![
            nodes[0].clone(),
            nodes[1].clone(),
            encode_node("MatMulInteger", &["c_in", "w_case_quantized", "a_zp", ""], &["/decoder_case/o"], &[]),
            encode_node("MatMulInteger", &["p_in", "w_punct_quantized", "a_zp", ""], &["/decoder_punct/o"], &[]),
        ];
        let q_model = OnnxModel::from_bytes(&encode_model(&[], &q_nodes, &q_inits)).unwrap();
        let q_punct = CnnBiLstmPunctuator::from_onnx_and_tokenizer(&q_model, tok).unwrap();
        assert_eq!(q_punct.restore("hello world").unwrap(), "HELLO. WORLD.");
    }

    #[test]
    fn rejects_crafted_punctuation_onnx_zero_dims_and_mismatched_lstm_inputs() {
        let tok = UnigramTokenizer::from_vocab_str("<unk>\t0.0\n<s>\t0.0\n</s>\t0.0\n▁hi\t-1.0\n").unwrap();

        let base_nodes = || {
            vec![
                encode_node(
                    "LSTM",
                    &["x0", "w0", "r0", "b0"],
                    &["y0"],
                    &[encode_attr_str("direction", "bidirectional"), encode_attr_int("hidden_size", 2)],
                ),
                encode_node("LSTM", &["y0", "w1", "r1", "b1"], &["y1"], &[encode_attr_int("hidden_size", 2)]),
                encode_node("MatMul", &["c_in", "w_case"], &["/decoder_case/o"], &[]),
                encode_node("MatMul", &["p_in", "w_punct"], &["/decoder_punct/o"], &[]),
            ]
        };

        // 1) Zero embedding_dim
        let zero_emb = vec![encode_tensor_f32("embedding.weight", &[5, 0], &[])];
        let m = OnnxModel::from_bytes(&encode_model(&[], &base_nodes(), &zero_emb)).unwrap();
        assert!(CnnBiLstmPunctuator::from_onnx_and_tokenizer(&m, tok.clone()).is_err());

        // 2) Zero conv kernel size (dims[2] == 0)
        let zero_conv = vec![
            encode_tensor_f32("embedding.weight", &[5, 2], &[0.0; 10]),
            encode_tensor_f32("encoder.layers.0.conv.weight", &[2, 2, 0], &[]),
            encode_tensor_f32("encoder.layers.0.conv.bias", &[2], &[0.0; 2]),
            encode_tensor_f32("encoder.layers.0.norm.gamma", &[2], &[1.0, 1.0]),
            encode_tensor_f32("encoder.layers.0.norm.beta", &[2], &[0.0, 0.0]),
        ];
        let m = OnnxModel::from_bytes(&encode_model(&[], &base_nodes(), &zero_conv)).unwrap();
        assert!(CnnBiLstmPunctuator::from_onnx_and_tokenizer(&m, tok.clone()).is_err());

        // 3) Zero LSTM hidden_size
        let zero_h_nodes =
            vec![encode_node("LSTM", &["x0", "w0", "r0", "b0"], &["y0"], &[encode_attr_int("hidden_size", 0)])];
        let zero_h_inits = vec![encode_tensor_f32("embedding.weight", &[5, 2], &[0.0; 10])];
        let m = OnnxModel::from_bytes(&encode_model(&[], &zero_h_nodes, &zero_h_inits)).unwrap();
        assert!(CnnBiLstmPunctuator::from_onnx_and_tokenizer(&m, tok.clone()).is_err());

        // 4) Mismatched LSTM layer 0 input_size (3 != embedding_dim 2)
        let bad_lstm_inits = vec![
            encode_tensor_f32("embedding.weight", &[5, 2], &[0.0; 10]),
            encode_tensor_f32("w0", &[2, 8, 3], &[0.0; 48]),
            encode_tensor_f32("r0", &[2, 8, 2], &[0.0; 32]),
            encode_tensor_f32("b0", &[2, 16], &[0.0; 32]),
            encode_tensor_f32("w1", &[1, 8, 4], &[0.0; 32]),
            encode_tensor_f32("r1", &[1, 8, 2], &[0.0; 16]),
            encode_tensor_f32("b1", &[1, 16], &[0.0; 16]),
            encode_tensor_f32("w_case", &[4, 4], &[0.0; 16]),
            encode_tensor_f32("decoder_case.bias", &[4], &[0.0; 4]),
            encode_tensor_f32("w_punct", &[4, 4], &[0.0; 16]),
            encode_tensor_f32("decoder_punct.bias", &[4], &[0.0; 4]),
        ];
        let m = OnnxModel::from_bytes(&encode_model(&[], &base_nodes(), &bad_lstm_inits)).unwrap();
        assert!(CnnBiLstmPunctuator::from_onnx_and_tokenizer(&m, tok.clone()).is_err());

        // 5) Mismatched LSTM layer 1 input_size (3 != layer 0 out_dim 4)
        let bad_lstm2_inits = vec![
            encode_tensor_f32("embedding.weight", &[5, 2], &[0.0; 10]),
            encode_tensor_f32("w0", &[2, 8, 2], &[0.0; 32]),
            encode_tensor_f32("r0", &[2, 8, 2], &[0.0; 32]),
            encode_tensor_f32("b0", &[2, 16], &[0.0; 32]),
            encode_tensor_f32("w1", &[1, 8, 3], &[0.0; 24]),
            encode_tensor_f32("r1", &[1, 8, 2], &[0.0; 16]),
            encode_tensor_f32("b1", &[1, 16], &[0.0; 16]),
            encode_tensor_f32("w_case", &[4, 4], &[0.0; 16]),
            encode_tensor_f32("decoder_case.bias", &[4], &[0.0; 4]),
            encode_tensor_f32("w_punct", &[4, 4], &[0.0; 16]),
            encode_tensor_f32("decoder_punct.bias", &[4], &[0.0; 4]),
        ];
        let m = OnnxModel::from_bytes(&encode_model(&[], &base_nodes(), &bad_lstm2_inits)).unwrap();
        assert!(CnnBiLstmPunctuator::from_onnx_and_tokenizer(&m, tok).is_err());
    }

    fn make_tar_entry(path: &str, typeflag: u8, payload: &[u8]) -> Vec<u8> {
        let mut header = [0u8; 512];
        header[..path.len()].copy_from_slice(path.as_bytes());
        header[100..108].copy_from_slice(b"0000644\0");
        header[108..116].copy_from_slice(b"0000000\0");
        header[116..124].copy_from_slice(b"0000000\0");
        let size_octal = format!("{:011o}\0", payload.len());
        header[124..136].copy_from_slice(size_octal.as_bytes());
        header[136..148].copy_from_slice(b"00000000000\0");
        header[148..156].copy_from_slice(b"        ");
        header[156] = typeflag;
        header[257..263].copy_from_slice(b"ustar\0");
        header[263..265].copy_from_slice(b"00");
        let csum: u64 = header.iter().map(|&b| b as u64).sum();
        let csum_str = format!("{csum:06o}\0 ");
        header[148..156].copy_from_slice(csum_str.as_bytes());

        let mut out = Vec::from(header);
        out.extend_from_slice(payload);
        let rem = payload.len() % 512;
        if rem != 0 {
            out.resize(out.len() + (512 - rem), 0);
        }
        out
    }

    #[test]
    fn tar_extractor_extracts_safe_files_and_rejects_traversal_and_symlinks() {
        let temp = std::env::temp_dir().join(format!("skryb-urdu-tar-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&temp);

        let mut good_tar = make_tar_entry("./", b'5', b"");
        good_tar.extend_from_slice(&make_tar_entry("model/bpe.vocab", b'0', b"<unk>\t0.0\n"));
        good_tar.resize(good_tar.len() + 1024, 0);
        let extracted = extract_tar_safely(io::Cursor::new(good_tar), &temp).unwrap();
        assert_eq!(extracted.len(), 1);
        assert_eq!(fs::read_to_string(temp.join("model/bpe.vocab")).unwrap(), "<unk>\t0.0\n");

        let mut traversal_tar = make_tar_entry("../escape.txt", b'0', b"bad");
        traversal_tar.resize(traversal_tar.len() + 1024, 0);
        assert!(extract_tar_safely(io::Cursor::new(traversal_tar), &temp).is_err());

        let mut symlink_tar = make_tar_entry("model/link", b'2', b"");
        symlink_tar.resize(symlink_tar.len() + 1024, 0);
        assert!(extract_tar_safely(io::Cursor::new(symlink_tar), &temp).is_err());

        // Base-256 sizes exceeding u64::MAX, negative two's-complement, and near-u64::MAX padded overflow.
        let overflow_b256 = [0x80, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00];
        assert!(parse_tar_octal(&overflow_b256).is_err());
        let negative_b256 = [0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFE];
        assert!(parse_tar_octal(&negative_b256).is_err());

        let mut hdr = [0u8; 512];
        hdr[..5].copy_from_slice(b"a.bin");
        hdr[100..108].copy_from_slice(b"0000644\0");
        hdr[108..116].copy_from_slice(b"0000000\0");
        hdr[116..124].copy_from_slice(b"0000000\0");
        // Base-256 u64::MAX: parses as u64::MAX, then rejected by checked_next_multiple_of(512).
        hdr[124..136].copy_from_slice(&[0x80, 0x00, 0x00, 0x00, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF]);
        hdr[136..148].copy_from_slice(b"00000000000\0");
        hdr[148..156].copy_from_slice(b"        ");
        hdr[156] = b'0';
        let csum: u64 = hdr.iter().map(|&b| b as u64).sum();
        hdr[148..156].copy_from_slice(format!("{csum:06o}\0 ").as_bytes());
        assert!(extract_tar_safely(io::Cursor::new(hdr.to_vec()), &temp).is_err());

        let _ = fs::remove_dir_all(&temp);
    }

    #[test]
    fn bzip2_decoder_decompresses_and_extracts_tar_bz2_with_crc_check() {
        const PLAIN_BZ2: &[u8] = &[
            66, 90, 104, 57, 49, 65, 89, 38, 83, 89, 74, 81, 29, 175, 0, 0, 13, 217, 128, 4, 0, 96, 0, 16, 0, 58, 108,
            220, 48, 32, 0, 49, 76, 152, 153, 6, 70, 17, 52, 100, 211, 38, 134, 33, 30, 76, 176, 46, 145, 221, 89, 82,
            68, 46, 13, 97, 116, 106, 174, 200, 68, 169, 29, 233, 254, 46, 228, 138, 112, 161, 32, 148, 162, 59, 94,
        ];
        const TAR_BZ2: &[u8] = &[
            66, 90, 104, 57, 49, 65, 89, 38, 83, 89, 189, 102, 150, 107, 0, 0, 127, 91, 128, 202, 176, 64, 1, 239, 5,
            32, 0, 122, 9, 223, 0, 8, 8, 32, 0, 117, 13, 40, 201, 137, 163, 67, 77, 26, 13, 169, 132, 18, 81, 52, 52,
            208, 1, 160, 0, 125, 26, 70, 161, 3, 220, 132, 34, 206, 89, 57, 108, 31, 50, 4, 48, 25, 138, 106, 107, 22,
            189, 198, 231, 9, 228, 242, 90, 1, 8, 222, 67, 132, 103, 14, 118, 136, 90, 160, 45, 64, 120, 3, 220, 229,
            57, 210, 234, 139, 87, 230, 50, 74, 203, 72, 59, 238, 45, 73, 7, 226, 238, 72, 167, 10, 18, 23, 172, 210,
            205, 96,
        ];
        let decoded = decompress_bzip2(PLAIN_BZ2).unwrap();
        assert_eq!(decoded, b"hello skryb bzip2 test! aaaaaaaa bbbbbbbb cccccccc");

        let mut corrupted = PLAIN_BZ2.to_vec();
        corrupted[10] ^= 0xFF;
        assert!(decompress_bzip2(&corrupted).is_err());

        let temp = std::env::temp_dir().join(format!("skryb-urdu-tarbz2-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&temp);
        let files = extract_tar_bz2_safely(TAR_BZ2, &temp).unwrap();
        assert_eq!(files.len(), 1);
        assert_eq!(fs::read_to_string(temp.join("punct/bpe.vocab")).unwrap(), "<unk>\t0.0\n<s>\t0.0\n</s>\t0.0\n");
        let _ = fs::remove_dir_all(&temp);
    }

    #[test]
    #[ignore = "loads real cached sherpa-onnx-online-punct-en-2024-08-06 from %APPDATA%\\Skryb\\models"]
    fn real_punctuation_model_restores_english_sentence() {
        let appdata = std::env::var("APPDATA").expect("APPDATA must be set");
        let models_dir = PathBuf::from(appdata).join("Skryb").join("models");
        let stage = PunctuationStage::from_models_dir(&models_dir);
        assert!(stage.is_available(), "cached punctuation model missing under {}", models_dir.display());

        let input = "hello how are you doing today i am fine thank you";
        let restored = stage.apply(input);
        eprintln!("[real_punctuation int8] input={input:?} -> restored={restored:?}");
        assert_ne!(restored, input, "expected punctuation and casing restoration");
        assert!(restored.starts_with("Hello"), "expected capitalized start, got {restored:?}");
        assert!(has_terminal_punctuation(&restored), "expected terminal punctuation in {restored:?}");

        // Verify the full-precision model.onnx path when present alongside model.int8.onnx.
        let model_dir = models_dir.join(PUNCTUATION_MODEL_NAME);
        let fp32_path = model_dir.join(MODEL_FP32_FILENAME);
        if fp32_path.is_file() {
            let fp32 = CnnBiLstmPunctuator::load_files(&fp32_path, model_dir.join(VOCAB_FILENAME))
                .expect("load fp32 punctuation model");
            let restored_fp32 = fp32.restore(input).expect("restore with fp32 model");
            eprintln!("[real_punctuation fp32] input={input:?} -> restored={restored_fp32:?}");
            assert_eq!(restored_fp32, restored);
        }

        // Already-punctuated text must short-circuit unchanged.
        let already = "hello how are you?";
        assert_eq!(stage.apply(already), already);
    }
}
