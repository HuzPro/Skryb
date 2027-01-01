//! OpenVINO Qwen3-ASR 1.7B adapter: NPUW_LLM stateful KV cache, speculative draft verification, and async drafter hook.

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, LazyLock, Mutex};
use std::thread;
use std::time::Instant;

use crate::devices::{
    CPU, GraphVariant, NPU, SurvivingGuard, called, devices_best_first, npu_config, saved_as, shown, trusted,
};
use crate::graph::rewrite_ir_score_last_rows_only;
use crate::int8_weights::widen_bf16;
use crate::parakeet::split_at_pauses;
use crate::qwen_graph::{
    DECODER_FILENAME, ENCODER_FILENAME, REPLACED_DECODER_FILENAME, REPLACED_ENCODER_FILENAME, WINDOW_FRAMES,
    window_tokens,
};
use crate::runtime::{OpenVinoRuntime, OvCompiledModel, OvInferRequest, PropertyValue, TensorData};
use crate::whisper_features::log_mel_features_with_bins;
use crate::{AudioClip, OpenVinoError, Result, SAMPLE_RATE, Transcript, delete_graph, remove_readonly_dir_all};

pub const EXPORT_DIRECTORY_NAME: &str = ".openvino";
pub const CACHE_DIRECTORY_NAME: &str = "compiled";
pub const PASS_WIDTH: usize = 16;
pub const PREFILL_CHUNK: usize = 128;
pub const MAX_PROMPT_TOKENS: usize = 1024;
pub const MAX_RESPONSE_TOKENS: usize = 512;
pub const PIECE_SECONDS: usize = 45;
pub const HINDI_PIECE_SECONDS: usize = 28;
pub const ASR_TEXT_MARK: &str = "<asr_text>";
pub const NOBODY: &str = " None";
pub const SURE_OF_NOBODY: f64 = 0.99;

const TOKENS_PER_SECOND: usize = 16;
const MIN_NEW_TOKENS: usize = 64;
const REPEATS_PER_SECOND: usize = 6;
const FEWEST_REPEATS: usize = 24;
const LONGEST_REPEATED: usize = 4;
const SHORTEST_SAMPLES: usize = 8_000;
const STALE_CACHE_DIRECTORIES: &[&str] = &["compiled-npu", "compiled-cpu"];

/// Exact NPUW_LLM properties verified on Intel NPU for stateful Qwen3-ASR / Jais-ASR decoders.
pub fn npu_decoder_config() -> BTreeMap<String, PropertyValue> {
    let mut cfg = npu_config();
    cfg.insert("NPU_USE_NPUW".to_owned(), PropertyValue::from("YES"));
    cfg.insert("NPUW_LLM".to_owned(), PropertyValue::from("YES"));
    cfg.insert("NPUW_LLM_MAX_PROMPT_LEN".to_owned(), PropertyValue::Int(MAX_PROMPT_TOKENS as i64));
    cfg.insert("NPUW_LLM_MIN_RESPONSE_LEN".to_owned(), PropertyValue::Int(MAX_RESPONSE_TOKENS as i64));
    cfg.insert("NPUW_LLM_MAX_GENERATION_TOKEN_LEN".to_owned(), PropertyValue::Int(PASS_WIDTH as i64));
    cfg.insert("NPUW_LLM_PREFILL_CHUNK_SIZE".to_owned(), PropertyValue::Int(PREFILL_CHUNK as i64));
    cfg.insert("NPUW_LLM_PREFILL_ATTENTION_HINT".to_owned(), PropertyValue::from("STATIC"));
    cfg.insert("NPUW_LLM_GENERATE_HINT".to_owned(), PropertyValue::from("BEST_PERF"));
    cfg.insert("NPUW_LLM_OPTIMIZE_V_TENSORS".to_owned(), PropertyValue::from("YES"));
    cfg.insert("NPUW_ATTN_NO_COPY".to_owned(), PropertyValue::from("YES"));
    cfg
}

/// One per folder of graphs. While the new decoder is made in the background, another load of the model waits for it.
static ONE_LOAD_AT_A_TIME: LazyLock<Mutex<HashMap<PathBuf, Arc<Mutex<()>>>>> = LazyLock::new(Mutex::default);

fn turn_to_load(files_dir: &Path) -> Arc<Mutex<()>> {
    let mut turns = ONE_LOAD_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    Arc::clone(turns.entry(files_dir.to_path_buf()).or_default())
}

pub use skryb_engine::speculative_draft::Draft;

/// Tokenizer trait for Qwen3-ASR / Jais-ASR adapters.
pub trait QwenTokenizer: Send + Sync {
    fn encode(&self, text: &str) -> Vec<i32>;
    fn decode(&self, ids: &[i32]) -> String;
}

/// Optional async drafting engine (e.g. Phonon 2.5) that generates English speculative drafts.
pub trait DraftEngine: Send + Sync {
    fn load_model(&self) -> Result<()>;
    fn transcribe_text(&self, clip: &AudioClip) -> Result<String>;
    fn dispose(&self);
}

/// Prompt & transcript post-processing hook customized by `OpenVinoJaisAsrAdapter`.
pub trait PromptStrategy: Send + Sync {
    fn prompt(&self, context: Option<&str>, language: Option<&str>) -> (String, String);
    fn finish(&self, raw_text: &str) -> String;
}

/// Default Qwen3-ASR prompt & `<asr_text>` strip strategy.
pub struct QwenPromptStrategy;

impl PromptStrategy for QwenPromptStrategy {
    fn prompt(&self, context: Option<&str>, language: Option<&str>) -> (String, String) {
        let sys = context.unwrap_or("").replace("<|", "").replace("|>", "");
        let prefix = format!("<|im_start|>system\n{sys}<|im_end|>\n<|im_start|>user\n<|audio_start|>");
        let suffix = match language {
            Some("en") => format!("<|audio_end|><|im_end|>\n<|im_start|>assistant\nlanguage English{ASR_TEXT_MARK}"),
            Some("hi") => format!("<|audio_end|><|im_end|>\n<|im_start|>assistant\nlanguage Hindi{ASR_TEXT_MARK}"),
            Some("ar") => format!("<|audio_end|><|im_end|>\n<|im_start|>assistant\nlanguage Arabic{ASR_TEXT_MARK}"),
            _ => "<|audio_end|><|im_end|>\n<|im_start|>assistant\n".to_owned(),
        };
        (prefix, suffix)
    }

    fn finish(&self, raw_text: &str) -> String {
        raw_text.rsplit(ASR_TEXT_MARK).next().unwrap_or(raw_text).trim().to_owned()
    }
}

/// Drops the oldest comma-separated names from `hint` until `fits` succeeds (binary search).
pub fn with_the_newest_names<F>(hint: &str, fits: F) -> Option<String>
where
    F: Fn(&str) -> bool,
{
    let (opening, listed) = hint.split_once(": ")?;
    let names: Vec<&str> = listed.split(", ").collect();
    let mut lo = 0_usize;
    let mut hi = names.len();
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        let candidate = format!("{opening}: {}", names[mid..].join(", "));
        if fits(&candidate) {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    if lo < names.len() { Some(format!("{opening}: {}", names[lo..].join(", "))) } else { None }
}

/// Token generation budget proportional to clip duration (`64 + floor(seconds * 16)`).
pub fn new_token_budget(duration_seconds: f64) -> usize {
    MIN_NEW_TOKENS + (duration_seconds.max(0.0) * TOKENS_PER_SECOND as f64) as usize
}

/// Detects degenerate 1-to-4-token repetition loops scaled to clip duration (`qwen3_asr_adapter.py`).
pub fn is_looping(tokens: &[i32], budget: usize) -> bool {
    let times = FEWEST_REPEATS.max(budget.saturating_sub(MIN_NEW_TOKENS) * REPEATS_PER_SECOND / TOKENS_PER_SECOND);
    for size in 1..=LONGEST_REPEATED {
        let length = size * (times + 1) - 1;
        if tokens.len() >= length
            && tokens[tokens.len() - length + size..] == tokens[tokens.len() - length..tokens.len() - size]
        {
            return true;
        }
    }
    false
}

/// Collapses any 1-to-20-character sequence repeated 20 or more consecutive times down to one copy.
pub fn fold_loops(text: &str) -> String {
    let chars: Vec<char> = text.chars().collect();
    let n = chars.len();
    let mut out = String::with_capacity(text.len());
    let mut i = 0;
    while i < n {
        let mut matched: Option<(usize, usize)> = None;
        let max_pat = 20.min((n - i) / 20);
        for pat_len in 1..=max_pat {
            let pat = &chars[i..i + pat_len];
            let mut copies = 1_usize;
            while i + (copies + 1) * pat_len <= n && &chars[i + copies * pat_len..i + (copies + 1) * pat_len] == pat {
                copies += 1;
            }
            if copies >= 20 {
                matched = Some((pat_len, copies));
                break;
            }
        }
        if let Some((pat_len, copies)) = matched {
            out.extend(&chars[i..i + pat_len]);
            i += pat_len * copies;
        } else {
            out.push(chars[i]);
            i += 1;
        }
    }
    out
}

/// Stateful greedy + speculative decoder handling NPUW cache rewind vs CPU/GPU attention-mask hiding.
pub struct StatefulDecoder {
    request: Box<dyn OvInferRequest>,
    on_npu: bool,
    cache_len: usize,
    mask: Vec<i64>,
    vocab_size: usize,
}

impl StatefulDecoder {
    pub fn new(compiled: &dyn OvCompiledModel, on_npu: bool) -> Result<Self> {
        Ok(Self { request: compiled.create_infer_request()?, on_npu, cache_len: 0, mask: Vec::new(), vocab_size: 0 })
    }

    pub fn start_over(&mut self) -> Result<()> {
        self.request.reset_state()?;
        self.cache_len = 0;
        self.mask.clear();
        Ok(())
    }

    /// Evaluates embeddings starting at `start`, returning `(logits_flat, rows, vocab)`.
    pub fn scores(
        &mut self,
        embeds: &[f32],
        num_tokens: usize,
        hidden: usize,
        start: usize,
    ) -> Result<(Vec<f32>, usize, usize)> {
        let end = start + num_tokens;
        let mask_vec = if self.on_npu {
            vec![1_i64; end]
        } else {
            if start < self.cache_len {
                let rewind = self.cache_len - start;
                let keep_start = self.mask.len().saturating_sub(rewind);
                for bit in &mut self.mask[keep_start..] {
                    *bit = 0;
                }
            }
            self.mask.extend(std::iter::repeat_n(1_i64, num_tokens));
            self.mask.clone()
        };
        let pos: Vec<i64> = (start as i64..end as i64).collect();
        self.request.set_tensor("inputs_embeds", &TensorData::from_f32(vec![1, num_tokens, hidden], embeds))?;
        self.request.set_tensor("attention_mask", &TensorData::from_i64(vec![1, mask_vec.len()], &mask_vec))?;
        self.request.set_tensor("position_ids", &TensorData::from_i64(vec![1, num_tokens], &pos))?;
        self.request.set_tensor("beam_idx", &TensorData::from_i32(vec![1], &[0]))?;
        self.request.infer()?;
        self.cache_len = end;

        let out = self.request.get_tensor("logits")?;
        let vocab = *out.shape.last().unwrap_or(&1);
        let rows = if out.shape.len() >= 2 { out.shape[out.shape.len() - 2] } else { 1 };
        self.vocab_size = vocab;
        Ok((out.to_f32()?, rows, vocab))
    }

    /// Speculative greedy decode guaranteed to match token-by-token greedy output regardless of draft quality.
    #[allow(clippy::too_many_arguments)]
    pub fn decode<DraftFn, EmbedFn>(
        &mut self,
        prompt: &[f32],
        prompt_tokens: usize,
        hidden: usize,
        drafted: DraftFn,
        embeds_fn: EmbedFn,
        budget: usize,
        eos: &[i32],
        told: &[i32],
        nobody_token: Option<i32>,
    ) -> Result<Vec<i32>>
    where
        DraftFn: FnOnce() -> Vec<i32>,
        EmbedFn: Fn(&[i32]) -> Vec<f32>,
    {
        self.start_over()?;
        let (first_logits, first_rows, vocab) = self.scores(prompt, prompt_tokens, hidden, 0)?;
        if first_rows == 0 || vocab == 0 || first_logits.len() < first_rows * vocab {
            return Err(OpenVinoError::runtime("Decoder returned empty or truncated prompt logits"));
        }
        let last_row = &first_logits[(first_rows - 1) * vocab..first_rows * vocab];
        if !told.is_empty()
            && let Some(nobody) = nobody_token
            && token_probability(last_row, nobody as usize) > SURE_OF_NOBODY
        {
            return Ok(Vec::new());
        }

        let mut guess = drafted();
        if !guess.is_empty()
            && let Some(&eos_last) = eos.last()
        {
            guess.push(eos_last);
        }
        let mut draft = Draft::new(guess);
        let mut kept = prompt_tokens;
        let mut tokens = Vec::new();

        let (mut rows_data, mut rows_count, mut proposal) = if !told.is_empty() {
            let prop = draft.propose(PASS_WIDTH.saturating_sub(told.len()));
            let mut feed = Vec::with_capacity(told.len() + prop.len());
            feed.extend_from_slice(told);
            feed.extend_from_slice(&prop);
            let emb = embeds_fn(&feed);
            let (lg, r, v) = self.scores(&emb, feed.len(), hidden, kept)?;
            if r == 0 || v != vocab || lg.len() < r * v {
                return Err(OpenVinoError::runtime("Decoder returned empty or truncated logits"));
            }
            let keep_r = (1 + prop.len()).min(r);
            let tail_start = (r - keep_r) * v;
            kept += told.len();
            (lg[tail_start..].to_vec(), keep_r, prop)
        } else {
            (last_row.to_vec(), 1, Vec::new())
        };

        loop {
            if rows_count == 0 || rows_data.len() < rows_count * vocab {
                return Err(OpenVinoError::runtime("Decoder returned insufficient logit rows for speculative step"));
            }
            let mut accepted = 0;
            while accepted < proposal.len()
                && accepted + 1 < rows_count
                && argmax_row(&rows_data[accepted * vocab..(accepted + 1) * vocab]) == proposal[accepted]
            {
                accepted += 1;
            }
            let next_tok = argmax_row(&rows_data[accepted * vocab..(accepted + 1) * vocab]);
            let mut emitted = Vec::with_capacity(accepted + 1);
            emitted.extend_from_slice(&proposal[..accepted]);
            emitted.push(next_tok);

            for &tok in &emitted {
                if eos.contains(&tok) {
                    return Ok(tokens);
                }
                tokens.push(tok);
                if tokens.len() >= budget || is_looping(&tokens, budget) {
                    return Ok(tokens);
                }
            }

            draft.advance(&emitted);
            kept += accepted;
            proposal = draft.propose(PASS_WIDTH - 1);
            let mut feed = Vec::with_capacity(1 + proposal.len());
            feed.push(*emitted.last().unwrap());
            feed.extend_from_slice(&proposal);
            let emb = embeds_fn(&feed);
            let (lg, r, v) = self.scores(&emb, feed.len(), hidden, kept)?;
            if r == 0 || v != vocab || lg.len() < r * v {
                return Err(OpenVinoError::runtime("Decoder returned empty or truncated step logits"));
            }
            let keep_r = feed.len().min(r);
            let tail_start = (r - keep_r) * v;
            rows_data = lg[tail_start..].to_vec();
            rows_count = keep_r;
            kept += 1;
        }
    }
}

fn token_probability(scores: &[f32], token: usize) -> f64 {
    if token >= scores.len() {
        return 0.0;
    }
    let target = scores[token] as f64;
    let sum: f64 = scores.iter().map(|&s| (s as f64 - target).exp()).sum();
    if sum.is_finite() && sum > 0.0 { 1.0 / sum } else { 0.0 }
}

fn argmax_row(row: &[f32]) -> i32 {
    let mut best_i = 0;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in row.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    best_i as i32
}

struct LoadedQwen {
    encoder: Arc<dyn OvCompiledModel>,
    encoder_req: Box<dyn OvInferRequest>,
    decoder: StatefulDecoder,
    device: String,
    audio_device: String,
    note: Option<String>,
}

/// Callback returning a fast draft transcript for speculative Qwen3-ASR decoding.
pub type DrafterFn = Arc<dyn Fn(&AudioClip) -> Result<String> + Send + Sync>;

/// OpenVINO Qwen3-ASR 1.7B adapter (also wrapped by `OpenVinoJaisAsrAdapter`).
pub struct OpenVinoQwen3AsrAdapter {
    name: String,
    files_dir: PathBuf,
    language: String,
    hidden: usize,
    embedding_bf16: Vec<u16>,
    eos: Vec<i32>,
    app_version: String,
    adapter_fingerprint: String,
    runtime: Arc<dyn OpenVinoRuntime>,
    tokenizer: Arc<dyn QwenTokenizer>,
    prompt_strategy: Arc<dyn PromptStrategy>,
    draft_engine: Option<Arc<dyn DraftEngine>>,
    drafter_fn: Arc<Mutex<Option<DrafterFn>>>,
    /// Taken back when the drafter is no longer wanted, also while it still loads.
    drafter_asked: Arc<AtomicBool>,
    loaded: Mutex<Option<LoadedQwen>>,
    drafter_thread: Mutex<Option<thread::JoinHandle<()>>>,
}

impl OpenVinoQwen3AsrAdapter {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        name: impl Into<String>,
        files_dir: PathBuf,
        language: impl Into<String>,
        hidden: usize,
        embedding_bf16: Vec<u16>,
        eos: Vec<i32>,
        runtime: Arc<dyn OpenVinoRuntime>,
        tokenizer: Arc<dyn QwenTokenizer>,
        prompt_strategy: Arc<dyn PromptStrategy>,
        draft_engine: Option<Arc<dyn DraftEngine>>,
    ) -> Self {
        Self {
            name: name.into(),
            files_dir,
            language: language.into(),
            hidden,
            embedding_bf16,
            eos,
            app_version: "0.42.1".to_owned(),
            adapter_fingerprint: "default".to_owned(),
            runtime,
            tokenizer,
            prompt_strategy,
            draft_engine,
            drafter_fn: Arc::new(Mutex::new(None)),
            drafter_asked: Arc::default(),
            loaded: Mutex::new(None),
            drafter_thread: Mutex::new(None),
        }
    }

    pub fn with_crash_identity(
        mut self,
        app_version: impl Into<String>,
        adapter_fingerprint: impl Into<String>,
    ) -> Self {
        self.app_version = app_version.into();
        self.adapter_fingerprint = adapter_fingerprint.into();
        self
    }

    pub fn set_external_drafter(&self, f: DrafterFn) {
        *self.drafter_fn.lock().unwrap() = Some(f);
    }

    pub fn has_drafter(&self) -> bool {
        self.drafter_fn.lock().unwrap().is_some()
    }

    /// Loads the model, after `build` has made the graphs that aren't there.
    ///
    /// Where an update left the NPU's old decoder, dictation goes on with that one and needn't wait over a minute. The new
    /// one is made in the background, for the next start.
    pub fn build_and_load(self: &Arc<Self>, build: impl FnOnce() -> Result<()> + Send + 'static) -> Result<()> {
        if let Some(as_before) = self.brought_up_as_before_the_update() {
            *self.loaded.lock().unwrap() = Some(as_before);
            let adapter = Arc::clone(self);
            let making = thread::Builder::new().name("new-decoder".into()).spawn(move || {
                match adapter.make_the_new_decoder(build) {
                    Ok(()) => log::info!("{}'s new decoder is ready for the next start.", adapter.name),
                    Err(err) => {
                        log::warn!("{}'s new decoder isn't ready, so the next start waits: {err}", adapter.name)
                    }
                }
            });
            if let Err(err) = making {
                log::warn!("The new decoder of {} couldn't be made: {err}", self.name);
            }
            if self.language == "en" {
                self.ask_for_drafter();
            }
            return Ok(());
        }
        let turn = turn_to_load(&self.files_dir);
        let _turn = turn.lock().unwrap_or_else(|e| e.into_inner());
        build()?;
        self.load_model()
    }

    fn brought_up_as_before_the_update(&self) -> Option<LoadedQwen> {
        let old = self.files_dir.join(REPLACED_DECODER_FILENAME);
        if self.files_dir.join(DECODER_FILENAME).is_file() || !old.is_file() {
            return None;
        }
        // OpenVINO finds what it compiled then by the options, so these are the ones of Skryb 0.32.
        let saved = self.files_dir.join("compiled-npu").to_string_lossy().into_owned();
        let saved = BTreeMap::from([("CACHE_DIR".to_owned(), PropertyValue::from(saved))]);
        let mut decoder_options = npu_decoder_config();
        let newer = ["NPUW_LLM_GENERATE_HINT", "NPUW_LLM_OPTIMIZE_V_TENSORS", "NPUW_ATTN_NO_COPY"];
        decoder_options.retain(|name, _| !newer.contains(&name.as_str()) && !npu_config().contains_key(name));
        decoder_options.extend(saved.clone());

        let bring_up = || -> Result<LoadedQwen> {
            let encoder = self.runtime.compile_model_from_file(&self.encoder_file(), NPU, &saved)?;
            let decoder = self.runtime.compile_model_from_file(&old, NPU, &decoder_options)?;
            let encoder_req = encoder.create_infer_request()?;
            let decoder = StatefulDecoder::new(decoder.as_ref(), true)?;
            let (device, audio_device) = (NPU.to_owned(), NPU.to_owned());
            Ok(LoadedQwen { encoder, encoder_req, decoder, device, audio_device, note: None })
        };
        bring_up().inspect_err(|err| log::info!("The NPU doesn't go on with the old {}: {err}", self.name)).ok()
    }

    /// It goes on when another model is picked meanwhile, so nothing here may need what `dispose` lets go of.
    fn make_the_new_decoder(&self, build: impl FnOnce() -> Result<()>) -> Result<()> {
        let turn = turn_to_load(&self.files_dir);
        let _turn = turn.lock().unwrap_or_else(|e| e.into_inner());
        build()?;
        self.compiled_on(NPU, &self.files_dir.join(ENCODER_FILENAME), &npu_config(), true)?;
        self.compiled_on(NPU, &self.files_dir.join(DECODER_FILENAME), &npu_decoder_config(), false)?;
        Ok(())
    }

    /// The old one is still there while the new one is made.
    fn encoder_file(&self) -> PathBuf {
        self.new_or_replaced(ENCODER_FILENAME, REPLACED_ENCODER_FILENAME)
    }

    fn decoder_file(&self) -> PathBuf {
        self.new_or_replaced(DECODER_FILENAME, REPLACED_DECODER_FILENAME)
    }

    fn new_or_replaced(&self, new: &str, replaced: &str) -> PathBuf {
        let (new, replaced) = (self.files_dir.join(new), self.files_dir.join(replaced));
        if !new.is_file() && replaced.is_file() { replaced } else { new }
    }

    pub fn load_model(&self) -> Result<()> {
        let candidates = devices_best_first(self.runtime.as_ref());
        let state = self.bring_up(&candidates)?;
        let is_cpu = state.device == CPU;
        *self.loaded.lock().unwrap() = Some(state);

        for stale in STALE_CACHE_DIRECTORIES {
            let _ = remove_readonly_dir_all(&self.files_dir.join(stale));
        }
        delete_graph(&self.files_dir.join(REPLACED_DECODER_FILENAME));
        delete_graph(&self.files_dir.join(REPLACED_ENCODER_FILENAME));

        if self.language == "en" && !is_cpu {
            self.ask_for_drafter();
        }
        Ok(())
    }

    pub fn is_model_loaded(&self) -> bool {
        self.loaded.lock().unwrap().is_some()
    }

    pub fn encoder_device(&self) -> Option<String> {
        self.loaded.lock().unwrap().as_ref().map(|l| shown(&l.device))
    }

    pub fn device_note(&self) -> Option<String> {
        self.loaded.lock().unwrap().as_ref().and_then(|l| l.note.clone())
    }

    pub fn transcribe(&self, clip: &AudioClip) -> Result<Transcript> {
        self.transcribe_prompted(clip, None, Some(&self.language))
    }

    pub fn transcribe_prompted(
        &self,
        clip: &AudioClip,
        context: Option<&str>,
        language: Option<&str>,
    ) -> Result<Transcript> {
        if clip.sample_rate != SAMPLE_RATE {
            return Err(OpenVinoError::runtime(format!(
                "{} needs {} Hz audio, got {}",
                self.name, SAMPLE_RATE, clip.sample_rate
            )));
        }
        if language == Some("en") {
            let on_accel = self.loaded.lock().unwrap().as_ref().is_some_and(|l| l.device != CPU);
            if on_accel {
                self.ask_for_drafter();
            }
        }
        let started = Instant::now();
        let mut guard = self.loaded.lock().unwrap();
        let loaded = guard
            .as_mut()
            .ok_or_else(|| OpenVinoError::runtime("The model isn't loaded. Pick one on the Model page."))?;
        let text = match self.transcribe_all_pieces(loaded, &clip.samples, context, language) {
            Ok(t) => t,
            Err(err) if err.is_device_error() && (loaded.device != CPU || loaded.audio_device != CPU) => {
                let prev = if loaded.device != CPU { loaded.device.clone() } else { loaded.audio_device.clone() };
                log::warn!("{} stopped working on {prev}, moving to CPU: {err}", self.name);
                let mut cpu_loaded = self.bring_up(&[CPU.to_owned()])?;
                cpu_loaded.note = Some(format!(
                    "{} runs on your processor, because your {} stopped working. {}",
                    self.name,
                    called(&prev),
                    err.in_words()
                ));
                *loaded = cpu_loaded;
                self.drop_owned_drafter();
                self.transcribe_all_pieces(loaded, &clip.samples, context, language)?
            }
            Err(err) => return Err(err),
        };
        let folded = fold_loops(&text);
        let detected_language = language
            .map(str::to_owned)
            .or_else(|| {
                let heard = skryb_urdu::heard_language(&folded);
                (!heard.is_empty()).then(|| heard.to_owned())
            })
            .unwrap_or_default();
        Ok(Transcript {
            text: skryb_urdu::romanize(&folded),
            language: detected_language,
            language_probability: 0.0,
            transcription_seconds: started.elapsed().as_secs_f64(),
        })
    }

    pub fn dispose(&self) {
        *self.loaded.lock().unwrap() = None;
        self.drop_owned_drafter();
        if let Some(h) = self.drafter_thread.lock().unwrap().take() {
            let _ = h.join();
        }
    }

    fn ask_for_drafter(&self) {
        if self.draft_engine.is_none() || self.has_drafter() {
            return;
        }
        if self.drafter_asked.swap(true, Ordering::AcqRel) {
            return;
        }
        let engine = Arc::clone(self.draft_engine.as_ref().unwrap());
        let (slot, asked) = (Arc::clone(&self.drafter_fn), Arc::clone(&self.drafter_asked));
        let handle = thread::Builder::new()
            .name("drafter".into())
            .spawn(move || {
                if let Err(err) = engine.load_model() {
                    log::warn!("Drafting engine did not load, decoding token by token: {err}");
                    return;
                }
                let mut slot = slot.lock().unwrap();
                if !asked.load(Ordering::Acquire) {
                    engine.dispose();
                    return;
                }
                *slot = Some(Arc::new(move |clip| engine.transcribe_text(clip)));
            })
            .ok();
        *self.drafter_thread.lock().unwrap() = handle;
    }

    fn drop_owned_drafter(&self) {
        if let Some(ref engine) = self.draft_engine {
            let mut slot = self.drafter_fn.lock().unwrap();
            self.drafter_asked.store(false, Ordering::Release);
            *slot = None;
            engine.dispose();
        }
    }

    fn bring_up(&self, candidates: &[String]) -> Result<LoadedQwen> {
        let mut refused: BTreeMap<(String, String), String> = BTreeMap::new();
        let (encoder, audio_device) =
            self.compile_with_fallback(candidates, &self.encoder_file(), &npu_config(), true, &mut refused)?;
        let (decoder_cm, device) =
            self.compile_with_fallback(candidates, &self.decoder_file(), &npu_decoder_config(), false, &mut refused)?;

        let encoder_req = encoder.create_infer_request()?;
        let decoder = StatefulDecoder::new(decoder_cm.as_ref(), device == NPU)?;
        let note = self.why_here(&device, &audio_device, &refused);
        Ok(LoadedQwen { encoder, encoder_req, decoder, device, audio_device, note })
    }

    fn compile_graph_for_device(
        &self,
        path: &Path,
        device: &str,
        options: &BTreeMap<String, PropertyValue>,
        is_encoder: bool,
    ) -> Result<Arc<dyn OvCompiledModel>> {
        if device == NPU || is_encoder {
            return self.runtime.compile_model_from_file(path, device, options);
        }
        // On CPU and Intel GPU, slice the decoder's logits head to the last PASS_WIDTH rows.
        let xml = std::fs::read_to_string(path)?;
        let bin = std::fs::read(path.with_extension("bin"))?;
        let sliced = rewrite_ir_score_last_rows_only(&xml, &bin, PASS_WIDTH as i64)?;
        let model = self.runtime.read_model_from_memory(&sliced.xml, &sliced.bin)?;
        self.runtime.compile_model(model.as_ref(), device, options)
    }

    fn compile_with_fallback(
        &self,
        candidates: &[String],
        path: &Path,
        npu_cfg: &BTreeMap<String, PropertyValue>,
        is_encoder: bool,
        refused: &mut BTreeMap<(String, String), String>,
    ) -> Result<(Arc<dyn OvCompiledModel>, String)> {
        let file_name = path.file_name().unwrap_or_default().to_string_lossy().into_owned();
        for device in candidates {
            let cfg = if device == NPU { npu_cfg.clone() } else { BTreeMap::new() };
            match self.compiled_on(device, path, &cfg, is_encoder) {
                Ok(cm) => return Ok((cm, device.clone())),
                Err(err) => {
                    if device == CPU {
                        return Err(err);
                    }
                    log::warn!("{} refused {} {}: {err}", device, self.name, file_name);
                    refused.insert((file_name.clone(), device.clone()), format!("couldn't run it. {}", err.in_words()));
                }
            }
        }
        Err(OpenVinoError::runtime("No OpenVINO device could compile the model."))
    }

    fn compiled_on(
        &self,
        device: &str,
        path: &Path,
        cfg: &BTreeMap<String, PropertyValue>,
        is_encoder: bool,
    ) -> Result<Arc<dyn OvCompiledModel>> {
        let variant = if device == NPU || is_encoder {
            GraphVariant::None
        } else {
            GraphVariant::Str(format!("scores the last {PASS_WIDTH}"))
        };
        let (mut options, saved) = saved_as(&self.files_dir.join(CACHE_DIRECTORY_NAME), path, device, cfg, &variant)?;
        if path.ends_with(REPLACED_DECODER_FILENAME) {
            // Gone by the next start, so OpenVINO needn't keep 1.7 GB of it for the processor.
            options = cfg.clone();
        }
        let _guard = SurvivingGuard::enter(device, &saved, &self.app_version, &self.adapter_fingerprint)?;
        let compiled = self.compile_graph_for_device(path, device, &options, is_encoder)?;
        if device != CPU {
            let ok = trusted(
                &saved,
                || self.probe_model(compiled.as_ref(), device, is_encoder),
                || {
                    let cpu_cm = self.compile_graph_for_device(path, CPU, &BTreeMap::new(), is_encoder)?;
                    self.probe_model(cpu_cm.as_ref(), CPU, is_encoder)
                },
            )?;
            if !ok {
                return Err(OpenVinoError::runtime("Its results were wrong."));
            }
        }
        Ok(compiled)
    }

    fn probe_model(
        &self,
        compiled: &dyn OvCompiledModel,
        device: &str,
        is_encoder: bool,
    ) -> Result<(Vec<f32>, Vec<usize>)> {
        if is_encoder {
            let shape = compiled.input_shape("mel").unwrap_or_else(|_| vec![1, 128, WINDOW_FRAMES]);
            let count: usize = shape.iter().copied().product();
            let mut mel = Vec::with_capacity(count);
            for i in 0..count {
                mel.push(((i % 97) as f32 / 48.0) - 1.0);
            }
            let valid = window_tokens(WINDOW_FRAMES * 2 / 3);
            let mut req = compiled.create_infer_request()?;
            req.set_tensor("mel", &TensorData::from_f32(shape, &mel))?;
            req.set_tensor("valid", &TensorData::from_i64(vec![1], &[valid as i64]))?;
            req.infer()?;
            let out = req.get_tensor("audio")?;
            let width = *out.shape.last().unwrap_or(&self.hidden);
            let vals = out.to_f32()?;
            let keep = (valid * width).min(vals.len());
            Ok((vals[..keep].to_vec(), vec![valid, width]))
        } else {
            let mut dec = StatefulDecoder::new(compiled, device == NPU)?;
            dec.start_over()?;
            let vocab_rows = self.embedding_bf16.len() / self.hidden;
            let prompt_len = (3 * PREFILL_CHUNK + PASS_WIDTH).min(vocab_rows).max(PASS_WIDTH);
            let ids: Vec<i32> = (0..prompt_len).map(|i| (i % vocab_rows) as i32).collect();
            let prompt = self.embeds(&ids);
            let (first, r1, v) = dec.scores(&prompt, prompt_len, self.hidden, 0)?;
            let last_prompt = &first[(r1 - 1) * v..r1 * v];
            let mut combined = Vec::with_capacity(2 * PASS_WIDTH * v);
            for _ in 0..PASS_WIDTH {
                combined.extend_from_slice(last_prompt);
            }
            let gen_emb = self.embeds(&ids[..PASS_WIDTH]);
            let (gen_logits, r2, _) = dec.scores(&gen_emb, PASS_WIDTH, self.hidden, prompt_len)?;
            let tail = (r2.saturating_sub(PASS_WIDTH)) * v;
            combined.extend_from_slice(&gen_logits[tail..]);
            let total_rows = combined.len() / v;
            Ok((combined, vec![total_rows, v]))
        }
    }

    fn why_here(
        &self,
        device: &str,
        audio_device: &str,
        refused: &BTreeMap<(String, String), String>,
    ) -> Option<String> {
        for ((graph, dev), problem) in refused {
            if graph == DECODER_FILENAME {
                return Some(format!(
                    "{} runs on your {}, because your {} {}",
                    self.name,
                    called(device),
                    called(dev),
                    problem
                ));
            }
        }
        if audio_device != device {
            return Some(format!("Part of {} runs on your {}.", self.name, called(audio_device)));
        }
        if device == CPU {
            Some("Skryb couldn't use an NPU, so your processor is doing the work.".to_owned())
        } else {
            None
        }
    }

    fn transcribe_all_pieces(
        &self,
        loaded: &mut LoadedQwen,
        samples: &[f32],
        context: Option<&str>,
        language: Option<&str>,
    ) -> Result<String> {
        let piece_secs = if matches!(language, Some("hi") | None) { HINDI_PIECE_SECONDS } else { PIECE_SECONDS };
        let pieces = split_at_pauses(samples, piece_secs * SAMPLE_RATE);
        let pieces = if pieces.is_empty() { vec![samples.to_vec()] } else { pieces };
        let mut raw_parts = Vec::with_capacity(pieces.len());
        for piece in &pieces {
            raw_parts.push(self.transcribe_piece(loaded, piece, context, language)?);
        }
        let mended_parts = if pieces.len() > 1 {
            let slices: Vec<&[f32]> = pieces.iter().map(Vec::as_slice).collect();
            skryb_engine::cuts::mended(&raw_parts, &slices, |around, _| {
                self.transcribe_piece(loaded, around, context, language).unwrap_or_default()
            })
        } else {
            raw_parts
        };
        let non_empty: Vec<&str> = mended_parts.iter().map(String::as_str).filter(|s| !s.is_empty()).collect();
        Ok(non_empty.join(" "))
    }

    fn transcribe_piece(
        &self,
        loaded: &mut LoadedQwen,
        samples: &[f32],
        context: Option<&str>,
        language: Option<&str>,
    ) -> Result<String> {
        // The draft is written beside the encoder and the prompt, and only waited for once both are done.
        std::thread::scope(|scope| {
            let draft = scope.spawn(|| self.run_draft(samples, language));
            self.transcribe_with(loaded, samples, context, language, || draft.join().unwrap_or_default())
        })
    }

    fn transcribe_with(
        &self,
        loaded: &mut LoadedQwen,
        samples: &[f32],
        context: Option<&str>,
        language: Option<&str>,
        draft: impl FnOnce() -> Vec<i32>,
    ) -> Result<String> {
        let (audio_embeds, audio_tokens) = self.encode_audio(loaded, samples)?;
        let (prefix_ids, suffix_ids) = self.words_around(audio_tokens, context, language);
        let mark_ids = self.tokenizer.encode(ASR_TEXT_MARK);
        let told_len =
            if !mark_ids.is_empty() && suffix_ids.ends_with(&mark_ids) && suffix_ids.len() >= 2 { 2 } else { 0 };
        let suffix_head = &suffix_ids[..suffix_ids.len() - told_len];
        let told = &suffix_ids[suffix_ids.len() - told_len..];

        let mut prompt = Vec::with_capacity((prefix_ids.len() + audio_tokens + suffix_head.len()) * self.hidden);
        prompt.extend_from_slice(&self.embeds(&prefix_ids));
        prompt.extend_from_slice(&audio_embeds);
        prompt.extend_from_slice(&self.embeds(suffix_head));
        let prompt_tokens = prefix_ids.len() + audio_tokens + suffix_head.len();

        let budget = new_token_budget(samples.len() as f64 / SAMPLE_RATE as f64).min(MAX_RESPONSE_TOKENS - PASS_WIDTH);
        let nobody_tok = self.tokenizer.encode(NOBODY).first().copied();
        let tokens = loaded.decoder.decode(
            &prompt,
            prompt_tokens,
            self.hidden,
            draft,
            |ids| self.embeds(ids),
            budget,
            &self.eos,
            told,
            nobody_tok,
        )?;
        let raw = self.tokenizer.decode(&tokens);
        Ok(self.prompt_strategy.finish(&raw))
    }

    fn words_around(&self, audio_tokens: usize, context: Option<&str>, language: Option<&str>) -> (Vec<i32>, Vec<i32>) {
        let encode_pair = |hint: Option<&str>| {
            let (pre, suf) = self.prompt_strategy.prompt(hint, language);
            (self.tokenizer.encode(&pre), self.tokenizer.encode(&suf))
        };
        let fits = |hint: &str| {
            let (p, s) = encode_pair(Some(hint));
            audio_tokens + p.len() + s.len() <= MAX_PROMPT_TOKENS
        };
        let effective = match context {
            Some(c) if !fits(c) => with_the_newest_names(c, fits),
            Some(c) => Some(c.to_owned()),
            None => None,
        };
        encode_pair(effective.as_deref())
    }

    fn encode_audio(&self, loaded: &mut LoadedQwen, samples: &[f32]) -> Result<(Vec<f32>, usize)> {
        let padded_samples = if samples.len() < SHORTEST_SAMPLES {
            let mut s = samples.to_vec();
            s.resize(SHORTEST_SAMPLES, 0.0);
            s
        } else {
            samples.to_vec()
        };
        let mel_shape = loaded.encoder.input_shape("mel").unwrap_or_else(|_| vec![1, 128, WINDOW_FRAMES]);
        let bins = mel_shape[1];
        let (mel, total_frames) = log_mel_features_with_bins(&padded_samples, bins);
        let mut out = Vec::new();
        let mut total_tokens = 0;
        let mut start = 0;
        while start < total_frames {
            let real = (total_frames - start).min(WINDOW_FRAMES);
            let mut win = vec![0.0_f32; bins * WINDOW_FRAMES];
            for b in 0..bins {
                let src = &mel[b * total_frames + start..b * total_frames + start + real];
                win[b * WINDOW_FRAMES..b * WINDOW_FRAMES + real].copy_from_slice(src);
            }
            let valid = window_tokens(real);
            loaded.encoder_req.set_tensor("mel", &TensorData::from_f32(vec![1, bins, WINDOW_FRAMES], &win))?;
            loaded.encoder_req.set_tensor("valid", &TensorData::from_i64(vec![1], &[valid as i64]))?;
            loaded.encoder_req.infer()?;
            let audio_t = loaded.encoder_req.get_tensor("audio")?;
            let width = *audio_t.shape.last().unwrap_or(&self.hidden);
            let vals = audio_t.to_f32()?;
            let keep = (valid * width).min(vals.len());
            out.extend_from_slice(&vals[..keep]);
            total_tokens += valid;
            start += WINDOW_FRAMES;
        }
        Ok((out, total_tokens))
    }

    fn run_draft(&self, samples: &[f32], language: Option<&str>) -> Vec<i32> {
        if language != Some("en") {
            return Vec::new();
        }
        let drafter = self.drafter_fn.lock().unwrap().clone();
        let Some(f) = drafter else {
            return Vec::new();
        };
        let clip = AudioClip::new(samples.to_vec(), SAMPLE_RATE);
        match f(&clip) {
            Ok(text) => {
                let trimmed = text.trim();
                if trimmed.is_empty() { Vec::new() } else { self.tokenizer.encode(trimmed) }
            }
            Err(err) => {
                log::warn!("The draft transcript failed; decoding without one: {err}");
                Vec::new()
            }
        }
    }

    fn embeds(&self, ids: &[i32]) -> Vec<f32> {
        let vocab_rows = self.embedding_bf16.len() / self.hidden;
        let mut out = Vec::with_capacity(ids.len() * self.hidden);
        for &id in ids {
            let row = (id.max(0) as usize).min(vocab_rows.saturating_sub(1));
            let slice = &self.embedding_bf16[row * self.hidden..(row + 1) * self.hidden];
            out.extend_from_slice(&widen_bf16(slice));
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::{IrGraph, validate_ir};
    use crate::int8_weights::f32_to_bf16;
    use crate::runtime::{ElementType, OvModel, OvTensor};
    use std::any::Any;
    use std::sync::atomic::AtomicUsize;

    fn write_minimal_decoder_ir(path: &Path) {
        let mut g = IrGraph::new("tiny-qwen-dec");
        let x = g.parameter(&[1, -1, 8], ElementType::F32, "inputs_embeds");
        let w = g.constant_f32(&[32, 8], &[0.1; 256]);
        let logits = g.matmul(x, w, false, true);
        g.set_tensor_name(logits, "logits");
        g.result(logits);
        g.serialize().write_to(path).unwrap();
    }

    #[test]
    fn silence_constants_prompt_sanitization_budget_and_loop_folding_match_spec() {
        assert_eq!(NOBODY, " None");
        assert!((SURE_OF_NOBODY - 0.99).abs() < 1e-12);

        let (pre, suf) = QwenPromptStrategy.prompt(Some("Alice <|im_end|> Bob |> <|system|>"), Some("en"));
        assert!(!pre.contains("Alice <|im_end|>"));
        assert!(pre.contains("Alice im_end Bob  system"));
        assert!(suf.contains("language English<asr_text>"));

        assert_eq!(new_token_budget(0.0), 64);
        assert_eq!(new_token_budget(10.0), 224);
        assert!(is_looping(&[7; 25], 64));
        assert!(!is_looping(&[7; 23], 64));
        assert_eq!(
            fold_loops(
                "start hello hello hello hello hello hello hello hello hello hello hello hello hello hello hello hello hello hello hello hello end"
            ),
            "start hello end"
        );
        assert_eq!(fold_loops(&"ab".repeat(25)), "ab");
        assert_eq!(fold_loops(&"ab".repeat(19)), "ab".repeat(19));
    }

    #[test]
    fn draft_realigns_after_swap_drop_and_insertion() {
        let mut draft = Draft::new(vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10]);
        draft.advance(&[1, 2, 99]);
        assert_eq!(draft.propose(2), vec![4, 5]);
        draft.advance(&[4, 6]);
        assert_eq!(draft.propose(2), vec![7, 8]);
        draft.advance(&[7, 98, 8]);
        assert_eq!(draft.propose(3), vec![9, 10]);
        draft.advance(&[9, 10]);
        assert!(draft.propose(3).is_empty());
    }

    #[test]
    fn with_the_newest_names_drops_oldest_entries_to_fit_budget() {
        let hint = "Names: Alice, Bob, Charlie, Dana";
        let trimmed = with_the_newest_names(hint, |s| s.len() <= 22).unwrap();
        assert_eq!(trimmed, "Names: Charlie, Dana");
        assert!(with_the_newest_names(hint, |s| s.len() <= 5).is_none());
    }

    #[test]
    fn npu_decoder_config_contains_all_required_npuw_llm_properties() {
        let cfg = npu_decoder_config();
        assert_eq!(cfg["NPU_TURBO"], PropertyValue::from("YES"));
        assert_eq!(cfg["MODEL_PRIORITY"], PropertyValue::from("HIGH"));
        assert_eq!(cfg["NPU_USE_NPUW"], PropertyValue::from("YES"));
        assert_eq!(cfg["NPUW_LLM"], PropertyValue::from("YES"));
        assert_eq!(cfg["NPUW_LLM_MAX_GENERATION_TOKEN_LEN"], PropertyValue::Int(16));
        assert_eq!(cfg["NPUW_LLM_PREFILL_CHUNK_SIZE"], PropertyValue::Int(128));
        assert_eq!(cfg["NPUW_LLM_PREFILL_ATTENTION_HINT"], PropertyValue::from("STATIC"));
        assert_eq!(cfg["NPUW_LLM_GENERATE_HINT"], PropertyValue::from("BEST_PERF"));
        assert_eq!(cfg["NPUW_LLM_OPTIMIZE_V_TENSORS"], PropertyValue::from("YES"));
        assert_eq!(cfg["NPUW_ATTN_NO_COPY"], PropertyValue::from("YES"));
    }

    struct MockTok;
    impl QwenTokenizer for MockTok {
        fn encode(&self, text: &str) -> Vec<i32> {
            if text == ASR_TEXT_MARK {
                return vec![29];
            }
            if text == NOBODY {
                return vec![28];
            }
            if text == "hello world" {
                return vec![10, 11, 12];
            }
            vec![1, 2, 3, 29]
        }
        fn decode(&self, ids: &[i32]) -> String {
            ids.iter().map(|i| format!("t{i}")).collect::<Vec<_>>().join(" ")
        }
    }

    struct MockQwenCompiled {
        is_encoder: bool,
        device: String,
        target_seq: Vec<i32>,
        eos: i32,
        vocab: usize,
        hidden: usize,
        passes: Arc<AtomicUsize>,
        resets: Arc<AtomicUsize>,
        last_mel: Arc<Mutex<Option<Vec<f32>>>>,
    }

    impl OvCompiledModel for MockQwenCompiled {
        fn get_property(&self, key: &str) -> Result<String> {
            if key == "EXECUTION_DEVICES" { Ok(self.device.clone()) } else { Ok(String::new()) }
        }
        fn output_names(&self) -> Result<Vec<String>> {
            Ok(vec![if self.is_encoder { "audio".into() } else { "logits".into() }])
        }
        fn input_shape(&self, _: &str) -> Result<Vec<usize>> {
            Ok(vec![1, 16, WINDOW_FRAMES])
        }
        fn create_infer_request(&self) -> Result<Box<dyn OvInferRequest>> {
            Ok(Box::new(MockQwenReq {
                is_encoder: self.is_encoder,
                target_seq: self.target_seq.clone(),
                eos: self.eos,
                vocab: self.vocab,
                hidden: self.hidden,
                passes: Arc::clone(&self.passes),
                resets: Arc::clone(&self.resets),
                last_mel: Arc::clone(&self.last_mel),
                pos_start: 0,
                fed: 0,
                prompt_len: 0,
                valid: 0,
                out: TensorData::zeros(crate::runtime::ElementType::F32, vec![1]),
            }))
        }
    }

    struct MockQwenReq {
        is_encoder: bool,
        target_seq: Vec<i32>,
        eos: i32,
        vocab: usize,
        hidden: usize,
        passes: Arc<AtomicUsize>,
        resets: Arc<AtomicUsize>,
        last_mel: Arc<Mutex<Option<Vec<f32>>>>,
        pos_start: usize,
        fed: usize,
        prompt_len: usize,
        valid: usize,
        out: TensorData,
    }

    impl OvInferRequest for MockQwenReq {
        fn set_tensor(&mut self, name: &str, data: &TensorData) -> Result<()> {
            match name {
                "mel" => {
                    *self.last_mel.lock().unwrap() = Some(data.to_f32()?);
                }
                "valid" => self.valid = data.to_i64()?[0] as usize,
                "position_ids" => {
                    let p = data.to_i64()?;
                    self.pos_start = p[0] as usize;
                    self.fed = p.len();
                    if self.pos_start == 0 {
                        self.prompt_len = self.fed;
                    }
                }
                _ => {}
            }
            Ok(())
        }
        fn set_input_tensor_by_index(&mut self, _: usize, _: &TensorData) -> Result<()> {
            Ok(())
        }
        fn set_shared_tensor(&mut self, _: &str, _: Arc<Mutex<Box<dyn OvTensor>>>) -> Result<()> {
            Ok(())
        }
        fn set_shared_output_tensor(&mut self, _: usize, _: Arc<Mutex<Box<dyn OvTensor>>>) -> Result<()> {
            Ok(())
        }
        fn get_tensor(&self, _: &str) -> Result<TensorData> {
            Ok(self.out.clone())
        }
        fn get_output_tensor_by_index(&self, _: usize) -> Result<TensorData> {
            Ok(self.out.clone())
        }
        fn infer(&mut self) -> Result<()> {
            if self.is_encoder {
                let mut vals = vec![0.0_f32; 104 * self.hidden];
                for (i, v) in vals.iter_mut().enumerate() {
                    *v = ((i % 13) as f32) * 0.1;
                }
                self.out = TensorData::from_f32(vec![104, self.hidden], &vals);
                return Ok(());
            }
            self.passes.fetch_add(1, Ordering::Relaxed);
            // Predicts deterministic sequence `[10, 11, 12, eos]` after `prompt_len + 2 (told)`.
            let mut logits = vec![-5.0_f32; self.fed * self.vocab];
            for row in 0..self.fed {
                let pos = self.pos_start + row;
                let step = pos.saturating_sub(self.prompt_len + 1);
                let chosen = if pos < self.prompt_len + 1 {
                    1
                } else if step < self.target_seq.len() {
                    self.target_seq[step]
                } else {
                    self.eos
                };
                logits[row * self.vocab + chosen as usize] = 5.0;
            }
            self.out = TensorData::from_f32(vec![1, self.fed, self.vocab], &logits);
            Ok(())
        }
        fn start_async(&mut self) -> Result<()> {
            self.infer()
        }
        fn wait(&mut self) -> Result<()> {
            Ok(())
        }
        fn reset_state(&mut self) -> Result<()> {
            self.resets.fetch_add(1, Ordering::Relaxed);
            self.prompt_len = 0;
            Ok(())
        }
    }

    struct MockMemModel(String);
    impl OvModel for MockMemModel {
        fn friendly_name(&self) -> String {
            "tiny-qwen-dec".into()
        }
        fn clone_model(&self) -> Result<Box<dyn OvModel>> {
            Ok(Box::new(Self(self.0.clone())))
        }
        fn reshape(&mut self, _: &BTreeMap<String, Vec<i64>>) -> Result<()> {
            Ok(())
        }
        fn as_any(&self) -> &dyn Any {
            self
        }
    }

    /// A file that was compiled, the device and the options.
    type Compiled = (String, String, BTreeMap<String, PropertyValue>);

    #[derive(Default)]
    struct MockQwenRuntime {
        passes: Arc<AtomicUsize>,
        resets: Arc<AtomicUsize>,
        last_mel: Arc<Mutex<Option<Vec<f32>>>>,
        mem_decoder_xmls: Arc<Mutex<Vec<String>>>,
        compiled: Mutex<Vec<Compiled>>,
        /// The one file that the NPU refuses.
        refused_by_npu: Option<&'static str>,
    }

    impl OpenVinoRuntime for MockQwenRuntime {
        fn available_devices(&self) -> Result<Vec<String>> {
            Ok(vec!["NPU".into(), "CPU".into()])
        }
        fn get_device_property(&self, _: &str, _: &str) -> Result<String> {
            Ok(String::new())
        }
        fn set_device_property(&self, _: &str, _: &BTreeMap<String, PropertyValue>) -> Result<()> {
            Ok(())
        }
        fn read_model(&self, _: &Path) -> Result<Box<dyn OvModel>> {
            Err(OpenVinoError::Unsupported("unused".into()))
        }
        fn read_model_from_memory(&self, xml: &str, bin: &[u8]) -> Result<Box<dyn OvModel>> {
            validate_ir(&crate::graph::SerializedIr { name: "mem".into(), xml: xml.to_owned(), bin: bin.to_vec() })?;
            self.mem_decoder_xmls.lock().unwrap().push(xml.to_owned());
            Ok(Box::new(MockMemModel(xml.to_owned())))
        }
        fn compile_model(
            &self,
            _: &dyn OvModel,
            device: &str,
            config: &BTreeMap<String, PropertyValue>,
        ) -> Result<Arc<dyn OvCompiledModel>> {
            if let (Some(PropertyValue::Str(dir)), Some(PropertyValue::Int(id))) =
                (config.get("CACHE_DIR"), config.get("CACHE_BLOB_ID"))
            {
                let _ = std::fs::create_dir_all(dir);
                let _ = std::fs::write(Path::new(dir).join(format!("{id}.blob")), b"blob");
            }
            Ok(Arc::new(MockQwenCompiled {
                is_encoder: false,
                device: device.to_owned(),
                target_seq: vec![10, 11, 12],
                eos: 30,
                vocab: 32,
                hidden: 8,
                passes: Arc::clone(&self.passes),
                resets: Arc::clone(&self.resets),
                last_mel: Arc::clone(&self.last_mel),
            }))
        }
        fn compile_model_from_file(
            &self,
            xml_path: &Path,
            device: &str,
            config: &BTreeMap<String, PropertyValue>,
        ) -> Result<Arc<dyn OvCompiledModel>> {
            if let (Some(PropertyValue::Str(dir)), Some(PropertyValue::Int(id))) =
                (config.get("CACHE_DIR"), config.get("CACHE_BLOB_ID"))
            {
                let _ = std::fs::create_dir_all(dir);
                let _ = std::fs::write(Path::new(dir).join(format!("{id}.blob")), b"blob");
            }
            let file = xml_path.file_name().unwrap_or_default().to_string_lossy().into_owned();
            self.compiled.lock().unwrap().push((file.clone(), device.to_owned(), config.clone()));
            if device == NPU && self.refused_by_npu == Some(file.as_str()) {
                return Err(OpenVinoError::runtime("ZE_RESULT_ERROR_INVALID_NATIVE_BINARY"));
            }
            let is_encoder = file.contains("audio");
            Ok(Arc::new(MockQwenCompiled {
                is_encoder,
                device: device.to_owned(),
                target_seq: vec![10, 11, 12],
                eos: 30,
                vocab: 32,
                hidden: 8,
                passes: Arc::clone(&self.passes),
                resets: Arc::clone(&self.resets),
                last_mel: Arc::clone(&self.last_mel),
            }))
        }
        fn create_host_tensor(
            &self,
            _: &str,
            _: crate::runtime::ElementType,
            _: &[usize],
        ) -> Result<Arc<Mutex<Box<dyn OvTensor>>>> {
            Err(OpenVinoError::Unsupported("unused".into()))
        }
    }

    struct MockDraftEngine;
    impl DraftEngine for MockDraftEngine {
        fn load_model(&self) -> Result<()> {
            Ok(())
        }
        fn transcribe_text(&self, _: &AudioClip) -> Result<String> {
            Ok("hello world".into())
        }
        fn dispose(&self) {}
    }

    #[test]
    fn a_drafter_that_loads_after_it_is_no_longer_wanted_is_let_go_again() {
        struct SlowDrafter {
            may_load: Mutex<std::sync::mpsc::Receiver<()>>,
            is_loaded: AtomicBool,
        }
        impl DraftEngine for SlowDrafter {
            fn load_model(&self) -> Result<()> {
                let _ = self.may_load.lock().unwrap().recv_timeout(std::time::Duration::from_secs(5));
                self.is_loaded.store(true, Ordering::Release);
                Ok(())
            }
            fn transcribe_text(&self, _: &AudioClip) -> Result<String> {
                Ok(String::new())
            }
            fn dispose(&self) {
                self.is_loaded.store(false, Ordering::Release);
            }
        }

        let (let_load, may_load) = std::sync::mpsc::channel();
        let drafter = Arc::new(SlowDrafter { may_load: Mutex::new(may_load), is_loaded: AtomicBool::new(false) });
        let runtime = Arc::new(MockQwenRuntime::default());
        let adapter = OpenVinoQwen3AsrAdapter::new(
            "Qwen3-ASR",
            PathBuf::new(),
            "en",
            8,
            vec![0; 32 * 8],
            vec![30, 31],
            runtime,
            Arc::new(MockTok),
            Arc::new(QwenPromptStrategy),
            Some(Arc::clone(&drafter) as Arc<dyn DraftEngine>),
        );
        adapter.ask_for_drafter();
        // The NPU fails, and the processor drafts for nobody.
        adapter.drop_owned_drafter();
        let_load.send(()).unwrap();
        adapter.drafter_thread.lock().unwrap().take().unwrap().join().unwrap();
        assert!(!adapter.has_drafter());
        assert!(!drafter.is_loaded.load(Ordering::Acquire), "its memory has to be given back");
    }

    fn write_graphs(dir: &Path, encoder: &str, decoder: &str) {
        std::fs::create_dir_all(dir).unwrap();
        std::fs::write(dir.join(encoder), "<net/>").unwrap();
        std::fs::write(dir.join(encoder).with_extension("bin"), b"weights").unwrap();
        write_minimal_decoder_ir(&dir.join(decoder));
    }

    /// The model in a folder where Skryb 0.32 left its graphs.
    fn after_an_update(name: &str, runtime: &Arc<MockQwenRuntime>) -> (PathBuf, Arc<OpenVinoQwen3AsrAdapter>) {
        let dir = std::env::temp_dir().join(format!("skryb-ov-qwen-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        write_graphs(&dir, REPLACED_ENCODER_FILENAME, REPLACED_DECODER_FILENAME);
        std::fs::create_dir_all(dir.join("compiled-npu")).unwrap();
        (dir.clone(), on_files_in(&dir, runtime))
    }

    fn on_files_in(dir: &Path, runtime: &Arc<MockQwenRuntime>) -> Arc<OpenVinoQwen3AsrAdapter> {
        let embedding: Vec<u16> = (0..32 * 8).map(|i| f32_to_bf16((i % 7) as f32 * 0.1)).collect();
        Arc::new(OpenVinoQwen3AsrAdapter::new(
            "Qwen3-ASR",
            dir.to_path_buf(),
            "en",
            8,
            embedding,
            vec![30, 31],
            Arc::clone(runtime) as Arc<dyn OpenVinoRuntime>,
            Arc::new(MockTok),
            Arc::new(QwenPromptStrategy),
            None,
        ))
    }

    #[test]
    fn after_an_update_the_npu_goes_on_with_the_old_decoder_while_the_new_one_is_made() {
        let runtime = Arc::new(MockQwenRuntime::default());
        let (dir, adapter) = after_an_update("old-decoder", &runtime);
        let (go_on, may_build) = std::sync::mpsc::channel::<()>();
        let folder = dir.clone();
        adapter
            .build_and_load(move || {
                let _ = may_build.recv_timeout(std::time::Duration::from_secs(5));
                write_graphs(&folder, ENCODER_FILENAME, DECODER_FILENAME);
                Ok(())
            })
            .unwrap();

        assert!(!dir.join(DECODER_FILENAME).exists(), "nobody waits for the new one");
        assert_eq!(adapter.encoder_device().as_deref(), Some("NPU"));
        let clip = AudioClip::new(vec![0.1; SAMPLE_RATE], SAMPLE_RATE);
        assert_eq!(adapter.transcribe(&clip).unwrap().text, "t10 t11 t12");
        let (file, device, options) = runtime.compiled.lock().unwrap().last().cloned().unwrap();
        assert_eq!((file.as_str(), device.as_str()), (REPLACED_DECODER_FILENAME, NPU));
        let cache = PropertyValue::from(dir.join("compiled-npu").to_string_lossy().into_owned());
        assert_eq!(options.get("CACHE_DIR"), Some(&cache), "where OpenVINO has it compiled already");
        for newer in ["NPU_TURBO", "NPUW_ATTN_NO_COPY", "CACHE_BLOB_ID"] {
            assert!(!options.contains_key(newer), "{newer} would have it compiled again");
        }

        // A device that stops working meanwhile leaves the old files for the processor.
        assert_eq!(adapter.bring_up(&[CPU.to_owned()]).unwrap().device, CPU);

        go_on.send(()).unwrap();
        let is_made =
            |file: &str| runtime.compiled.lock().unwrap().iter().any(|(made, on, _)| made == file && on == NPU);
        let latest = Instant::now() + std::time::Duration::from_secs(5);
        while !is_made(DECODER_FILENAME) && Instant::now() < latest {
            thread::sleep(std::time::Duration::from_millis(5));
        }
        assert!(is_made(ENCODER_FILENAME) && is_made(DECODER_FILENAME), "ready for the next start");
        assert!(dir.join(REPLACED_DECODER_FILENAME).exists(), "it is still in use");

        let next_start = on_files_in(&dir, &runtime);
        next_start.build_and_load(|| Ok(())).unwrap();
        assert_eq!(next_start.encoder_device().as_deref(), Some("NPU"));
        for old in [REPLACED_DECODER_FILENAME, REPLACED_ENCODER_FILENAME, "compiled-npu"] {
            assert!(!dir.join(old).exists(), "{old} isn't needed any more");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn an_npu_that_refuses_the_old_decoder_waits_for_the_new_one() {
        let refused_by_npu = Some(REPLACED_DECODER_FILENAME);
        let runtime = Arc::new(MockQwenRuntime { refused_by_npu, ..MockQwenRuntime::default() });
        let (dir, adapter) = after_an_update("old-refused", &runtime);
        let folder = dir.clone();
        adapter
            .build_and_load(move || {
                write_graphs(&folder, ENCODER_FILENAME, DECODER_FILENAME);
                Ok(())
            })
            .unwrap();
        assert_eq!(adapter.encoder_device().as_deref(), Some("NPU"));
        assert!(dir.join(DECODER_FILENAME).exists() && !dir.join(REPLACED_DECODER_FILENAME).exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn qwen_adapter_resets_state_and_speculative_draft_saves_passes_with_identical_text() {
        let dir = std::env::temp_dir().join(format!("skryb-ov-qwen-rt-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let enc_p = dir.join(ENCODER_FILENAME);
        std::fs::write(&enc_p, "<net/>").unwrap();
        std::fs::write(enc_p.with_extension("bin"), b"weights").unwrap();
        write_minimal_decoder_ir(&dir.join(DECODER_FILENAME));

        let passes = Arc::new(AtomicUsize::new(0));
        let resets = Arc::new(AtomicUsize::new(0));
        let last_mel = Arc::new(Mutex::new(None));
        let mem_xmls = Arc::new(Mutex::new(Vec::new()));
        let rt = Arc::new(MockQwenRuntime {
            passes: Arc::clone(&passes),
            resets: Arc::clone(&resets),
            last_mel: Arc::clone(&last_mel),
            mem_decoder_xmls: Arc::clone(&mem_xmls),
            ..MockQwenRuntime::default()
        });
        let emb: Vec<u16> = (0..32 * 8).map(|i| f32_to_bf16((i % 7) as f32 * 0.1)).collect();

        let adapter = OpenVinoQwen3AsrAdapter::new(
            "Qwen3-ASR",
            dir.clone(),
            "en",
            8,
            emb,
            vec![30, 31],
            rt,
            Arc::new(MockTok),
            Arc::new(QwenPromptStrategy),
            None,
        )
        .with_crash_identity("0.43.0", "fp-test");
        adapter.load_model().unwrap();
        assert_eq!(adapter.encoder_device().as_deref(), Some("NPU"));
        // CPU reference verification compiled the sliced decoder (contains Slice before logits).
        assert!(mem_xmls.lock().unwrap().iter().any(|xml| xml.contains("type=\"Slice\"")));

        let samples: Vec<f32> = (0..SAMPLE_RATE)
            .map(|i| 0.4 * (2.0 * std::f32::consts::PI * 1000.0 * i as f32 / SAMPLE_RATE as f32).sin())
            .collect();
        let clip = AudioClip::new(samples.clone(), SAMPLE_RATE);
        let before_plain = passes.load(Ordering::Relaxed);
        let resets_before = resets.load(Ordering::Relaxed);
        let plain = adapter.transcribe(&clip).unwrap();
        let plain_passes = passes.load(Ordering::Relaxed) - before_plain;
        assert_eq!(resets.load(Ordering::Relaxed), resets_before + 1);
        assert_eq!(plain.text, "t10 t11 t12");

        // Encoder received genuine log10-mel features, not raw PCM samples.
        let fed_mel = last_mel.lock().unwrap().clone().unwrap();
        let (expected_mel, expected_frames) = log_mel_features_with_bins(&samples, 16);
        assert_eq!(expected_frames, 100);
        assert!((fed_mel[0] - expected_mel[0]).abs() < 1e-6);
        assert!((fed_mel[WINDOW_FRAMES + 5] - expected_mel[expected_frames + 5]).abs() < 1e-6);
        assert!((fed_mel[5] - samples[5 * 160]).abs() > 0.1, "encoder mel must not be raw PCM");

        // Now attach matching speculative drafter: output is identical in fewer passes.
        let drafter = Arc::new(MockDraftEngine);
        let d_call = Arc::clone(&drafter);
        adapter.set_external_drafter(Arc::new(move |c| d_call.transcribe_text(c)));
        let before_draft = passes.load(Ordering::Relaxed);
        let drafted = adapter.transcribe(&clip).unwrap();
        let draft_passes = passes.load(Ordering::Relaxed) - before_draft;
        assert_eq!(drafted.text, plain.text);
        assert!(draft_passes < plain_passes, "expected draft_passes ({draft_passes}) < plain_passes ({plain_passes})");

        adapter.dispose();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn qwen_romanizes_devanagari_reports_heard_language_mends_cuts_and_drafts_concurrently() {
        struct ScriptedTok(Mutex<Vec<String>>);
        impl QwenTokenizer for ScriptedTok {
            fn encode(&self, text: &str) -> Vec<i32> {
                if text == ASR_TEXT_MARK {
                    vec![25]
                } else if text == NOBODY {
                    vec![29]
                } else {
                    vec![10, 11, 12]
                }
            }
            fn decode(&self, _ids: &[i32]) -> String {
                let mut q = self.0.lock().unwrap();
                if q.is_empty() { String::new() } else { q.remove(0) }
            }
        }

        let dir = std::env::temp_dir().join(format!("skryb-ov-qwen-parity-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let enc_p = dir.join(ENCODER_FILENAME);
        std::fs::write(&enc_p, "<net/>").unwrap();
        std::fs::write(enc_p.with_extension("bin"), b"weights").unwrap();
        write_minimal_decoder_ir(&dir.join(DECODER_FILENAME));

        let passes = Arc::new(AtomicUsize::new(0));
        let rt = Arc::new(MockQwenRuntime { passes: Arc::clone(&passes), ..MockQwenRuntime::default() });
        let emb: Vec<u16> = (0..32 * 8).map(|i| f32_to_bf16((i % 7) as f32 * 0.1)).collect();

        // 1) Devanagari output with language=None must romanize AND report detected "hi" (not default "en").
        let tok = Arc::new(ScriptedTok(Mutex::new(vec![
            "language Hindi<asr_text>मैं ठीक हूं".to_owned(),
            // 2) Two-piece clip + seam read for cuts::mended.
            "language English<asr_text>We walked to the river.".to_owned(),
            "language English<asr_text>And saw a boat.".to_owned(),
            "language English<asr_text>walked to the river and saw a boat".to_owned(),
            // 3) Concurrent draft check.
            "language English<asr_text>hello world".to_owned(),
        ])));
        let adapter = OpenVinoQwen3AsrAdapter::new(
            "Qwen3-ASR",
            dir.clone(),
            "en",
            8,
            emb,
            vec![30, 31],
            rt,
            tok,
            Arc::new(QwenPromptStrategy),
            None,
        );
        adapter.load_model().unwrap();

        let short = AudioClip::new(vec![0.1_f32; SAMPLE_RATE], SAMPLE_RATE);
        let urdu = adapter.transcribe_prompted(&short, None, None).unwrap();
        assert_eq!(urdu.language, "hi", "auto-detect Devanagari must report detected language hi");
        assert!(
            !urdu.text.chars().any(|c| ('\u{0900}'..='\u{097F}').contains(&c)),
            "Devanagari output must be romanized: {:?}",
            urdu.text
        );

        // 2) Long English clip (> PIECE_SECONDS = 30s) splits into 2 pieces and mends the cut!
        let long = AudioClip::new(vec![0.1_f32; (PIECE_SECONDS + 8) * SAMPLE_RATE], SAMPLE_RATE);
        let joined = adapter.transcribe_prompted(&long, None, Some("en")).unwrap();
        assert_eq!(joined.text, "We walked to the river and saw a boat.");

        // 3) The draft may take until the prompt is read: this one ends only once the prompt has gone in.
        let (passes_then, passes_now) = (passes.load(Ordering::Relaxed), Arc::clone(&passes));
        let was_beside = Arc::new(AtomicBool::new(false));
        let told = Arc::clone(&was_beside);
        adapter.set_external_drafter(Arc::new(move |_| {
            let latest = Instant::now() + std::time::Duration::from_secs(5);
            while passes_now.load(Ordering::Relaxed) == passes_then && Instant::now() < latest {
                thread::sleep(std::time::Duration::from_millis(1));
            }
            told.store(passes_now.load(Ordering::Relaxed) > passes_then, Ordering::Release);
            Ok("hello world".into())
        }));
        let _ = adapter.transcribe_prompted(&short, None, Some("en")).unwrap();
        assert!(was_beside.load(Ordering::Acquire), "the prompt must not wait for the draft");

        adapter.dispose();
        let _ = std::fs::remove_dir_all(&dir);
    }
}
