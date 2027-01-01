//! Native cache-aware Nemotron streaming engine, session, and subword hold-back.

use std::io::{Read, Seek};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use crate::engine::{StreamingEngine, StreamingSession, StreamingUpdate, TranscriptionResult};
use crate::error::{Result, StreamingError};
use crate::fast_conformer::{
    CausalConvModule, CausalConvSubsampling, ConformerFeedForward, ConvNorm, EncoderCache, FastConformerConfig,
    FastConformerEncoder, FastConformerLayer, LayerNorm, Linear, RelPositionMha,
};
use crate::mel::{CausalLogMel, LogMelConfig};
use crate::nemo_reader::{NemoArchive, NemoModelConfig, PyTorchZipCheckpoint, SentencePieceVocab};
use crate::rnnt::{
    DEFAULT_MAX_SYMBOLS_PER_STEP, LstmLayer, RnntConfig, RnntDecodeState, RnntJoint, RnntPredictionNet,
    rnnt_greedy_decode,
};

const SUBSAMPLE_FACTOR: usize = 8;
const SUBSAMPLE_LEFT_FRAMES: usize = 32;
const SUBSAMPLE_RIGHT_FRAMES: usize = 2;
const WARMUP_SECONDS: f64 = 1.2;
const WORD_BOUNDARY: char = '\u{2581}';
const BATCH_NORM_EPS: f32 = 1e-5;

/// Minimal SentencePiece vocabulary interface used by streaming word commit logic.
pub trait TokenVocab: Send + Sync {
    /// Returns the raw piece string for `id`.
    fn id_to_piece(&self, id: usize) -> Option<&str>;

    /// Decodes a sequence of token IDs into trimmed text.
    fn decode_ids(&self, ids: &[usize]) -> String;
}

impl TokenVocab for SentencePieceVocab {
    fn id_to_piece(&self, id: usize) -> Option<&str> {
        SentencePieceVocab::id_to_piece(self, id)
    }

    fn decode_ids(&self, ids: &[usize]) -> String {
        SentencePieceVocab::decode_ids(self, ids)
    }
}

/// Decodes only complete words, holding back the trailing in-progress subword until the next word starts.
pub fn words_committed_text(tokens: &[usize], vocab: &dyn TokenVocab) -> String {
    let mut last_word_start = 0;
    for (i, &tok) in tokens.iter().enumerate() {
        if vocab.id_to_piece(tok).is_some_and(|piece| piece.starts_with(WORD_BOUNDARY)) {
            last_word_start = i;
        }
    }
    vocab.decode_ids(&tokens[..last_word_start]).trim().to_owned()
}

/// Full configuration for a native Nemotron streaming model.
#[derive(Debug, Clone, PartialEq)]
pub struct NemotronConfig {
    pub mel: LogMelConfig,
    pub encoder: FastConformerConfig,
    pub rnnt: RnntConfig,
    pub subsampling_factor: usize,
    pub subsample_left_frames: usize,
    pub subsample_right_frames: usize,
}

impl Default for NemotronConfig {
    fn default() -> Self {
        Self {
            mel: LogMelConfig::default(),
            encoder: FastConformerConfig::default(),
            rnnt: RnntConfig::default(),
            subsampling_factor: SUBSAMPLE_FACTOR,
            subsample_left_frames: SUBSAMPLE_LEFT_FRAMES,
            subsample_right_frames: SUBSAMPLE_RIGHT_FRAMES,
        }
    }
}

impl NemotronConfig {
    /// Builds a `NemotronConfig` from values parsed out of `model_config.yaml`.
    pub fn from_nemo_config(nemo: &NemoModelConfig) -> Self {
        Self {
            mel: LogMelConfig {
                sample_rate: nemo.sample_rate,
                n_fft: nemo.n_fft,
                hop_length: nemo.hop_length,
                win_length: nemo.win_length,
                n_mels: nemo.n_mels,
                preemph: nemo.preemph,
                log_zero_guard: nemo.log_zero_guard,
            },
            encoder: FastConformerConfig {
                n_mels: nemo.n_mels,
                d_model: nemo.d_model,
                n_layers: nemo.n_layers,
                n_heads: nemo.n_heads,
                d_ff: nemo.d_ff,
                conv_kernel: nemo.conv_kernel,
                subsampling_channels: nemo.subsampling_channels,
                att_left: nemo.att_left,
                att_right: nemo.att_right,
            },
            rnnt: RnntConfig {
                enc_dim: nemo.d_model,
                pred_hidden: nemo.pred_hidden,
                pred_layers: nemo.pred_layers,
                joint_hidden: nemo.joint_hidden,
                vocab_size: nemo.vocab_size,
                blank_id: nemo.vocab_size,
                max_symbols_per_step: DEFAULT_MAX_SYMBOLS_PER_STEP,
            },
            subsampling_factor: SUBSAMPLE_FACTOR,
            subsample_left_frames: SUBSAMPLE_LEFT_FRAMES,
            subsample_right_frames: SUBSAMPLE_RIGHT_FRAMES,
        }
    }

    /// Number of 16 kHz audio samples per subsampled encoder frame (`8 * hop_length = 1280`).
    pub const fn samples_per_sub_frame(&self) -> usize {
        self.subsampling_factor * self.mel.hop_length
    }
}

/// Complete native Nemotron cache-aware streaming model loaded in Rust.
#[derive(Debug, Clone)]
pub struct NemotronModel {
    pub config: NemotronConfig,
    pub preprocessor: CausalLogMel,
    pub encoder: FastConformerEncoder,
    pub decoder: RnntPredictionNet,
    pub joint: RnntJoint,
    pub vocab: SentencePieceVocab,
}

impl NemotronModel {
    /// Loads a `.nemo` archive directly from disk without Python or PyTorch.
    pub fn from_nemo_file(path: &Path) -> Result<Self> {
        let archive = NemoArchive::open(path)?;
        Self::from_archive(archive)
    }

    /// Loads a `.nemo` archive from in-memory tar or tar.gz bytes.
    pub fn from_nemo_bytes(bytes: &[u8]) -> Result<Self> {
        let archive = NemoArchive::from_bytes(bytes)?;
        Self::from_archive(archive)
    }

    /// Assembles all model layers from an opened `NemoArchive`.
    pub fn from_archive<R: Read + Seek>(archive: NemoArchive<R>) -> Result<Self> {
        let (nemo_cfg, vocab, mut ckpt) = archive.into_parts();
        nemo_cfg.validate()?;
        let mut config = NemotronConfig::from_nemo_config(&nemo_cfg);
        if !vocab.is_empty() && ckpt.tensors().contains_key("decoder.embed.weight") {
            let embed_rows = ckpt.tensors()["decoder.embed.weight"].shape.first().copied();
            if let Some(rows) = embed_rows
                && rows >= 2
            {
                config.rnnt.vocab_size = rows - 1;
                config.rnnt.blank_id = rows - 1;
            }
        }

        let preprocessor = load_preprocessor(&mut ckpt, config.mel)?;
        let pre_encode = load_subsampling(&mut ckpt, &config.encoder)?;
        let mut layers = Vec::with_capacity(config.encoder.n_layers);
        for i in 0..config.encoder.n_layers {
            layers.push(load_conformer_layer(&mut ckpt, &config.encoder, i)?);
        }
        let encoder = FastConformerEncoder { config: config.encoder, pre_encode, layers };
        let decoder = load_rnnt_decoder(&mut ckpt, &config.rnnt)?;
        let joint = load_rnnt_joint(&mut ckpt, &config.rnnt)?;

        Ok(Self { config, preprocessor, encoder, decoder, joint, vocab })
    }

    /// Runs full-utterance offline chunked-limited encode + RNN-T greedy decode.
    pub fn decode_offline(&self, audio: &[f32]) -> Vec<usize> {
        let mel = self.preprocessor.extract(audio);
        if mel.n_frames == 0 {
            return Vec::new();
        }
        let (enc_out, enc_len) = self.encoder.forward_offline(&mel.data, mel.n_frames);
        rnnt_greedy_decode(
            &enc_out,
            enc_len,
            self.config.encoder.d_model,
            &self.decoder,
            &self.joint,
            self.config.rnnt.blank_id,
            self.config.rnnt.max_symbols_per_step,
        )
    }

    /// Runs offline decode and renders SentencePiece tokens into trimmed text.
    pub fn transcribe_offline(&self, audio: &[f32]) -> String {
        let tokens = self.decode_offline(audio);
        self.vocab.decode_ids(&tokens)
    }
}

fn load_preprocessor<R: Read + Seek>(
    ckpt: &mut PyTorchZipCheckpoint<R>,
    mel_cfg: LogMelConfig,
) -> Result<CausalLogMel> {
    let has_window = ckpt.tensors().contains_key("preprocessor.window");
    let has_fb = ckpt.tensors().contains_key("preprocessor.fb");
    if has_window && has_fb {
        let window = ckpt.read_tensor_f32("preprocessor.window")?.data;
        let fb = ckpt.read_tensor_f32("preprocessor.fb")?.data;
        let expected_fb = mel_cfg
            .n_mels
            .checked_mul(mel_cfg.n_fft / 2 + 1)
            .ok_or_else(|| StreamingError::Model("mel filterbank size overflow".to_owned()))?;
        if fb.len() == expected_fb {
            return CausalLogMel::with_buffers(mel_cfg, &window, fb);
        }
    }
    CausalLogMel::try_new(mel_cfg)
}

fn read_linear<R: Read + Seek>(
    ckpt: &mut PyTorchZipCheckpoint<R>,
    prefix: &str,
    in_dim: usize,
    out_dim: usize,
) -> Result<Linear> {
    let weight = ckpt.read_tensor_f32(&format!("{prefix}.weight"))?.data;
    let bias_key = format!("{prefix}.bias");
    let bias = if ckpt.tensors().contains_key(&bias_key) { Some(ckpt.read_tensor_f32(&bias_key)?.data) } else { None };
    Linear::new(in_dim, out_dim, weight, bias)
}

fn read_layer_norm<R: Read + Seek>(
    ckpt: &mut PyTorchZipCheckpoint<R>,
    prefix: &str,
    expected_dim: usize,
) -> Result<LayerNorm> {
    let weight = ckpt.read_tensor_f32(&format!("{prefix}.weight"))?.data;
    let bias = ckpt.read_tensor_f32(&format!("{prefix}.bias"))?.data;
    if weight.len() != expected_dim || bias.len() != expected_dim {
        return Err(StreamingError::Model(format!(
            "{prefix} length ({}, {}) does not match d_model ({expected_dim})",
            weight.len(),
            bias.len()
        )));
    }
    LayerNorm::new(weight, bias)
}

fn load_subsampling<R: Read + Seek>(
    ckpt: &mut PyTorchZipCheckpoint<R>,
    cfg: &FastConformerConfig,
) -> Result<CausalConvSubsampling> {
    let c = cfg.subsampling_channels;
    let conv0_weight = ckpt.read_tensor_f32("encoder.pre_encode.conv.0.weight")?.data;
    let conv0_bias = ckpt.read_tensor_f32("encoder.pre_encode.conv.0.bias")?.data;
    let dw1_weight = ckpt.read_tensor_f32("encoder.pre_encode.conv.2.weight")?.data;
    let dw1_bias = ckpt.read_tensor_f32("encoder.pre_encode.conv.2.bias")?.data;
    let pw1 = read_linear(ckpt, "encoder.pre_encode.conv.3", c, c)?;
    let dw2_weight = ckpt.read_tensor_f32("encoder.pre_encode.conv.5.weight")?.data;
    let dw2_bias = ckpt.read_tensor_f32("encoder.pre_encode.conv.5.bias")?.data;
    let pw2 = read_linear(ckpt, "encoder.pre_encode.conv.6", c, c)?;
    let out = read_linear(ckpt, "encoder.pre_encode.out", c * cfg.subsampled_freq(), cfg.d_model)?;

    if conv0_weight.len() != c * 9 || dw1_weight.len() != c * 9 || dw2_weight.len() != c * 9 {
        return Err(StreamingError::Model("subsampling conv kernel shape mismatch".to_owned()));
    }
    if conv0_bias.len() != c || dw1_bias.len() != c || dw2_bias.len() != c {
        return Err(StreamingError::Model("subsampling conv bias shape mismatch".to_owned()));
    }

    Ok(CausalConvSubsampling {
        channels: c,
        n_mels: cfg.n_mels,
        d_model: cfg.d_model,
        conv0_weight,
        conv0_bias,
        dw1_weight,
        dw1_bias,
        pw1,
        dw2_weight,
        dw2_bias,
        pw2,
        out,
    })
}

fn load_conformer_layer<R: Read + Seek>(
    ckpt: &mut PyTorchZipCheckpoint<R>,
    cfg: &FastConformerConfig,
    idx: usize,
) -> Result<FastConformerLayer> {
    let p = format!("encoder.layers.{idx}");
    let d = cfg.d_model;
    let ff = cfg.d_ff;

    let norm_ff1 = read_layer_norm(ckpt, &format!("{p}.norm_feed_forward1"), d)?;
    let ff1 = ConformerFeedForward {
        linear1: read_linear(ckpt, &format!("{p}.feed_forward1.linear1"), d, ff)?,
        linear2: read_linear(ckpt, &format!("{p}.feed_forward1.linear2"), ff, d)?,
    };

    let norm_self_att = read_layer_norm(ckpt, &format!("{p}.norm_self_att"), d)?;
    let self_attn = RelPositionMha::new(
        d,
        cfg.n_heads,
        read_linear(ckpt, &format!("{p}.self_attn.linear_q"), d, d)?,
        read_linear(ckpt, &format!("{p}.self_attn.linear_k"), d, d)?,
        read_linear(ckpt, &format!("{p}.self_attn.linear_v"), d, d)?,
        read_linear(ckpt, &format!("{p}.self_attn.linear_pos"), d, d)?,
        ckpt.read_tensor_f32(&format!("{p}.self_attn.pos_bias_u"))?.data,
        ckpt.read_tensor_f32(&format!("{p}.self_attn.pos_bias_v"))?.data,
        read_linear(ckpt, &format!("{p}.self_attn.linear_out"), d, d)?,
        cfg.att_left,
        cfg.att_right,
    )?;

    let norm_conv = read_layer_norm(ckpt, &format!("{p}.norm_conv"), d)?;
    let pw1 = read_linear(ckpt, &format!("{p}.conv.pointwise_conv1"), d, 2 * d)?;
    let depthwise_weight = ckpt.read_tensor_f32(&format!("{p}.conv.depthwise_conv.weight"))?.data;
    let expected_dw = d
        .checked_mul(cfg.conv_kernel)
        .ok_or_else(|| StreamingError::Model("depthwise conv weight size overflow".to_owned()))?;
    if depthwise_weight.len() != expected_dw {
        return Err(StreamingError::Model(format!(
            "layer {idx} depthwise conv weight len {} does not match [{d}, {}]",
            depthwise_weight.len(),
            cfg.conv_kernel
        )));
    }
    let dw_bias_key = format!("{p}.conv.depthwise_conv.bias");
    let depthwise_bias = if ckpt.tensors().contains_key(&dw_bias_key) {
        let bias = ckpt.read_tensor_f32(&dw_bias_key)?.data;
        if bias.len() != d {
            return Err(StreamingError::Model(format!(
                "layer {idx} depthwise conv bias len {} does not match d_model ({d})",
                bias.len()
            )));
        }
        Some(bias)
    } else {
        None
    };

    let norm_prefix = format!("{p}.conv.norm");
    let running_mean_key = format!("{norm_prefix}.running_mean");
    let running_var_key = format!("{norm_prefix}.running_var");
    let conv_norm = if ckpt.tensors().contains_key(&running_mean_key) && ckpt.tensors().contains_key(&running_var_key) {
        let w = ckpt.read_tensor_f32(&format!("{norm_prefix}.weight"))?.data;
        let b = ckpt.read_tensor_f32(&format!("{norm_prefix}.bias"))?.data;
        let mean = ckpt.read_tensor_f32(&running_mean_key)?.data;
        let var = ckpt.read_tensor_f32(&running_var_key)?.data;
        if w.len() != d {
            return Err(StreamingError::Model(format!(
                "layer {idx} conv batch_norm len {} does not match d_model ({d})",
                w.len()
            )));
        }
        ConvNorm::fused_batch_norm(&w, &b, &mean, &var, BATCH_NORM_EPS)?
    } else {
        ConvNorm::LayerNorm(read_layer_norm(ckpt, &norm_prefix, d)?)
    };
    let pw2 = read_linear(ckpt, &format!("{p}.conv.pointwise_conv2"), d, d)?;

    let conv = CausalConvModule {
        d_model: d,
        kernel: cfg.conv_kernel,
        pointwise_conv1: pw1,
        depthwise_weight,
        depthwise_bias,
        norm: conv_norm,
        pointwise_conv2: pw2,
    };

    let norm_ff2 = read_layer_norm(ckpt, &format!("{p}.norm_feed_forward2"), d)?;
    let ff2 = ConformerFeedForward {
        linear1: read_linear(ckpt, &format!("{p}.feed_forward2.linear1"), d, ff)?,
        linear2: read_linear(ckpt, &format!("{p}.feed_forward2.linear2"), ff, d)?,
    };
    let norm_out = read_layer_norm(ckpt, &format!("{p}.norm_out"), d)?;

    Ok(FastConformerLayer { norm_ff1, ff1, norm_self_att, self_attn, norm_conv, conv, norm_ff2, ff2, norm_out })
}

fn load_rnnt_decoder<R: Read + Seek>(
    ckpt: &mut PyTorchZipCheckpoint<R>,
    cfg: &RnntConfig,
) -> Result<RnntPredictionNet> {
    let embed = ckpt.read_tensor_f32("decoder.embed.weight")?.data;
    let hs = cfg.pred_hidden;
    let mut layers = Vec::with_capacity(cfg.pred_layers);
    for l in 0..cfg.pred_layers {
        let w_ih = ckpt.read_tensor_f32(&format!("decoder.lstm.weight_ih_l{l}"))?.data;
        let w_hh = ckpt.read_tensor_f32(&format!("decoder.lstm.weight_hh_l{l}"))?.data;
        let b_ih = ckpt.read_tensor_f32(&format!("decoder.lstm.bias_ih_l{l}"))?.data;
        let b_hh = ckpt.read_tensor_f32(&format!("decoder.lstm.bias_hh_l{l}"))?.data;
        layers.push(LstmLayer::new(hs, hs, w_ih, w_hh, &b_ih, &b_hh)?);
    }
    RnntPredictionNet::new(cfg.vocab_size, hs, embed, layers)
}

fn load_rnnt_joint<R: Read + Seek>(ckpt: &mut PyTorchZipCheckpoint<R>, cfg: &RnntConfig) -> Result<RnntJoint> {
    let enc = read_linear(ckpt, "joint.enc", cfg.enc_dim, cfg.joint_hidden)?;
    let pred = read_linear(ckpt, "joint.pred", cfg.pred_hidden, cfg.joint_hidden)?;
    let out = read_linear(ckpt, "joint.joint_net.2", cfg.joint_hidden, cfg.vocab_size + 1)?;
    Ok(RnntJoint { enc, pred, out })
}

/// Live cache-aware streaming session with bounded subsampling audio window and persistent RNN-T state.
pub struct NemotronStreamingSession {
    model: Arc<NemotronModel>,
    audio: Vec<f32>,
    base_sub: usize,
    committed_sub: usize,
    encoder_cache: EncoderCache,
    rnnt_state: RnntDecodeState,
    pending_frames: Vec<f32>,
    tokens: Vec<usize>,
    started_at: Instant,
}

impl NemotronStreamingSession {
    /// Starts a fresh cache-aware streaming session over `model`.
    pub fn new(model: Arc<NemotronModel>) -> Self {
        let encoder_cache = model.encoder.new_cache();
        let rnnt_state = RnntDecodeState::new(&model.decoder, model.config.rnnt.blank_id);
        Self {
            model,
            audio: Vec::new(),
            base_sub: 0,
            committed_sub: 0,
            encoder_cache,
            rnnt_state,
            pending_frames: Vec::new(),
            tokens: Vec::new(),
            started_at: Instant::now(),
        }
    }

    /// Inspects the active per-layer encoder caches.
    pub fn encoder_cache(&self) -> &EncoderCache {
        &self.encoder_cache
    }

    /// Emitted SentencePiece token IDs accumulated so far.
    pub fn tokens(&self) -> &[usize] {
        &self.tokens
    }

    fn consume(&mut self, right_hold: usize, flush_chunks: bool) {
        if !self.audio.is_empty() {
            let mel = self.model.preprocessor.extract(&self.audio);
            if mel.n_frames > 0 {
                let (sub, t_sub) = self.model.encoder.pre_encode_frames(&mel.data, mel.n_frames);
                let target = (self.base_sub + t_sub).saturating_sub(right_hold);
                if target > self.committed_sub {
                    let lo = self.committed_sub - self.base_sub;
                    let hi = target - self.base_sub;
                    let d = self.model.config.encoder.d_model;
                    self.pending_frames.extend_from_slice(&sub[lo * d..hi * d]);
                    self.committed_sub = target;
                }
            }
        }
        self.drain_chunks(flush_chunks);
        self.trim_audio();
    }

    fn drain_chunks(&mut self, flush: bool) {
        let d = self.model.config.encoder.d_model;
        let chunk_frames = self.model.config.encoder.chunk_frames();
        let chunk_elems = chunk_frames * d;

        while self.pending_frames.len() >= chunk_elems {
            let chunk = self.pending_frames[..chunk_elems].to_vec();
            self.pending_frames.drain(..chunk_elems);
            self.run_chunk(&chunk, chunk_frames);
        }
        if flush && !self.pending_frames.is_empty() {
            let remaining_frames = self.pending_frames.len() / d;
            let chunk = std::mem::take(&mut self.pending_frames);
            self.run_chunk(&chunk, remaining_frames);
        }
    }

    fn run_chunk(&mut self, chunk: &[f32], n_frames: usize) {
        let enc_out = self.model.encoder.forward_chunk(chunk, n_frames, &mut self.encoder_cache);
        let new_tokens = self.rnnt_state.decode_frames(
            &enc_out,
            n_frames,
            self.model.config.encoder.d_model,
            &self.model.decoder,
            &self.model.joint,
            self.model.config.rnnt.blank_id,
            self.model.config.rnnt.max_symbols_per_step,
        );
        self.tokens.extend(new_tokens);
    }

    fn trim_audio(&mut self) {
        let left_frames = self.model.config.subsample_left_frames;
        let new_base = self.committed_sub.saturating_sub(left_frames);
        if new_base > self.base_sub {
            let trim_samples = (new_base - self.base_sub) * self.model.config.samples_per_sub_frame();
            let cut = trim_samples.min(self.audio.len());
            self.audio.drain(..cut);
            self.base_sub = new_base;
        }
    }

    fn snapshot(&self, is_final: bool) -> StreamingUpdate {
        StreamingUpdate::new(words_committed_text(&self.tokens, &self.model.vocab), "", is_final)
    }
}

impl StreamingSession for NemotronStreamingSession {
    fn feed(&mut self, chunk: &[f32]) -> Result<StreamingUpdate> {
        self.audio.extend_from_slice(chunk);
        let hold = self.model.config.subsample_right_frames;
        self.consume(hold, false);
        Ok(self.snapshot(false))
    }

    fn finalize(&mut self) -> Result<TranscriptionResult> {
        self.consume(0, true);
        let text = self.model.vocab.decode_ids(&self.tokens);
        Ok(TranscriptionResult::new(text, "en", 0.0, self.started_at.elapsed().as_secs_f64()))
    }
}

type ModelLoader = Box<dyn Fn() -> Result<Arc<NemotronModel>> + Send + Sync>;

/// Native streaming engine owning a loaded `NemotronModel` and creating cache-aware sessions.
pub struct NemotronStreamingEngine {
    loader: ModelLoader,
    model: Option<Arc<NemotronModel>>,
}

impl NemotronStreamingEngine {
    /// Creates an unloaded engine that loads weights from `nemo_path` on `load_model`.
    pub fn from_nemo_path(nemo_path: PathBuf) -> Self {
        Self::from_loader(move || Ok(Arc::new(NemotronModel::from_nemo_file(&nemo_path)?)))
    }

    /// Creates an unloaded engine backed by a custom model loader closure.
    pub fn from_loader<F>(loader: F) -> Self
    where
        F: Fn() -> Result<Arc<NemotronModel>> + Send + Sync + 'static,
    {
        Self { loader: Box::new(loader), model: None }
    }

    /// Creates an already-loaded engine from an existing `NemotronModel`.
    pub fn from_loaded(model: Arc<NemotronModel>) -> Self {
        let cloned = Arc::clone(&model);
        Self { loader: Box::new(move || Ok(Arc::clone(&cloned))), model: Some(model) }
    }

    /// Runs one silent 1.2s streaming pass to warm up caches and allocations.
    pub fn warmup(&self) -> Result<()> {
        let Some(model) = &self.model else {
            return Ok(());
        };
        let mut session = NemotronStreamingSession::new(Arc::clone(model));
        let silence = vec![0.0f32; (WARMUP_SECONDS * model.config.mel.sample_rate as f64) as usize];
        session.feed(&silence)?;
        session.finalize()?;
        Ok(())
    }

    /// Starts a typed `NemotronStreamingSession` directly when the model is loaded.
    pub fn start_typed_session(&self) -> Result<NemotronStreamingSession> {
        let Some(model) = &self.model else {
            return Err(StreamingError::NotLoaded("The model isn't loaded. Pick one on the Model page.".to_owned()));
        };
        Ok(NemotronStreamingSession::new(Arc::clone(model)))
    }
}

impl StreamingEngine for NemotronStreamingEngine {
    fn load_model(&mut self) -> Result<()> {
        self.model = Some((self.loader)()?);
        Ok(())
    }

    fn is_model_loaded(&self) -> bool {
        self.model.is_some()
    }

    fn start_session(&self) -> Result<Box<dyn StreamingSession>> {
        Ok(Box::new(self.start_typed_session()?))
    }

    fn dispose(&mut self) {
        self.model = None;
    }
}

/// Locates a complete cached Nemotron `.nemo` snapshot inside a HuggingFace models directory via `refs/main`.
pub fn find_cached_nemotron_nemo(models_dir: &Path) -> Option<PathBuf> {
    let repo_dir = models_dir.join("models--nvidia--nemotron-speech-streaming-en-0.6b");
    let rev = std::fs::read_to_string(repo_dir.join("refs").join("main")).ok()?;
    let rev = rev.trim();
    if rev.is_empty() || rev == "." || rev == ".." || rev.contains(['/', '\\', '\0']) {
        return None;
    }
    let pinned = repo_dir.join("snapshots").join(rev).join("nemotron-speech-streaming-en-0.6b.nemo");
    pinned.is_file().then_some(pinned)
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::sync::Mutex;

    use crate::fast_conformer::test_helpers::make_test_encoder;
    use crate::nemo_reader::DType;
    use crate::nemo_reader::test_helpers::{
        build_pytorch_ckpt, build_sentencepiece_proto, build_tar, f32_to_bf16_bits,
    };
    use crate::rnnt::test_helpers::make_test_rnnt;
    use crate::writer::{StreamingOutputWriter, TextOutputHandler};

    use super::*;

    struct FakeVocab {
        pieces: HashMap<usize, &'static str>,
    }

    impl TokenVocab for FakeVocab {
        fn id_to_piece(&self, id: usize) -> Option<&str> {
            self.pieces.get(&id).copied()
        }

        fn decode_ids(&self, ids: &[usize]) -> String {
            ids.iter()
                .filter_map(|id| self.pieces.get(id).copied())
                .collect::<String>()
                .replace(WORD_BOUNDARY, " ")
                .trim()
                .to_owned()
        }
    }

    #[derive(Default)]
    struct CaptureOutput {
        outputs: Mutex<Vec<String>>,
    }

    impl CaptureOutput {
        fn joined(&self) -> String {
            self.outputs.lock().unwrap().concat()
        }
    }

    impl TextOutputHandler for CaptureOutput {
        fn output(&self, text: &str) {
            self.outputs.lock().unwrap().push(text.to_owned());
        }
    }

    fn fake_issue_vocab() -> FakeVocab {
        FakeVocab {
            pieces: HashMap::from([
                (1, "\u{2581}the"),
                (2, "\u{2581}iss"),
                (3, "ue"),
                (4, "\u{2581}next"),
                (5, "\u{2581}word"),
            ]),
        }
    }

    #[test]
    fn words_committed_text_holds_back_in_progress_subword() {
        let vocab = fake_issue_vocab();
        assert_eq!(words_committed_text(&[], &vocab), "");
        assert_eq!(words_committed_text(&[1], &vocab), "");
        assert_eq!(words_committed_text(&[1, 2], &vocab), "the");
        assert_eq!(words_committed_text(&[1, 2, 3], &vocab), "the");
        assert_eq!(words_committed_text(&[1, 2, 3, 4], &vocab), "the issue");
    }

    #[test]
    fn live_typed_text_equals_final_transcript_through_output_writer() {
        let vocab = fake_issue_vocab();
        let out = Arc::new(CaptureOutput::default());
        let mut writer = StreamingOutputWriter::new(out.clone());

        for tokens in [&[1][..], &[1, 2][..], &[1, 2, 3][..], &[1, 2, 3, 4][..], &[1, 2, 3, 4, 5][..]] {
            writer.emit(&words_committed_text(tokens, &vocab));
        }
        writer.emit(&vocab.decode_ids(&[1, 2, 3, 4, 5]));

        let typed = out.joined();
        assert_eq!(typed, "the issue next word");
        assert!(!typed.contains("iss "));
        assert!(!typed.ends_with("iss"));
    }

    fn build_synthetic_nemo_archive() -> Vec<u8> {
        let cfg = NemotronConfig {
            mel: LogMelConfig {
                sample_rate: 16_000,
                n_fft: 64,
                hop_length: 32,
                win_length: 48,
                n_mels: 16,
                preemph: 0.97,
                log_zero_guard: 5.960_464e-8,
            },
            encoder: FastConformerConfig {
                n_mels: 16,
                d_model: 8,
                n_layers: 1,
                n_heads: 2,
                d_ff: 16,
                conv_kernel: 5,
                subsampling_channels: 4,
                att_left: 6,
                att_right: 3,
            },
            rnnt: RnntConfig {
                enc_dim: 8,
                pred_hidden: 8,
                pred_layers: 2,
                joint_hidden: 8,
                vocab_size: 4,
                blank_id: 4,
                max_symbols_per_step: 4,
            },
            subsampling_factor: 8,
            subsample_left_frames: 8,
            subsample_right_frames: 2,
        };

        let enc = make_test_encoder(cfg.encoder, 7);
        let (dec, mut joint) = make_test_rnnt(cfg.rnnt, 19);
        // Encourage deterministic non-blank emissions on synthetic audio.
        if let Some(bias) = joint.out.bias.as_mut() {
            bias[cfg.rnnt.blank_id] = -0.5;
            bias[1] = 0.6;
        }

        let to_f32_bytes = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
        let to_bf16_bytes =
            |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|&x| f32_to_bf16_bits(x).to_le_bytes()).collect() };

        let sub = &enc.pre_encode;
        let l0 = &enc.layers[0];
        let sub_f = cfg.encoder.subsampled_freq();
        let c = cfg.encoder.subsampling_channels;
        let d = cfg.encoder.d_model;
        let ff = cfg.encoder.d_ff;
        let k = cfg.encoder.conv_kernel;
        let hs = cfg.rnnt.pred_hidden;
        let jh = cfg.rnnt.joint_hidden;
        let vs = cfg.rnnt.vocab_size;

        let mut owned: Vec<(String, DType, Vec<usize>, Vec<u8>)> = Vec::new();
        let mut push_t = |name: &str, dtype: DType, shape: Vec<usize>, data: &[f32]| {
            let bytes = match dtype {
                DType::BF16 => to_bf16_bytes(data),
                _ => to_f32_bytes(data),
            };
            owned.push((name.to_owned(), dtype, shape, bytes));
        };

        push_t("encoder.pre_encode.conv.0.weight", DType::F32, vec![c, 1, 3, 3], &sub.conv0_weight);
        push_t("encoder.pre_encode.conv.0.bias", DType::F32, vec![c], &sub.conv0_bias);
        push_t("encoder.pre_encode.conv.2.weight", DType::F32, vec![c, 1, 3, 3], &sub.dw1_weight);
        push_t("encoder.pre_encode.conv.2.bias", DType::F32, vec![c], &sub.dw1_bias);
        push_t("encoder.pre_encode.conv.3.weight", DType::F32, vec![c, c, 1, 1], &sub.pw1.weight);
        push_t("encoder.pre_encode.conv.3.bias", DType::F32, vec![c], sub.pw1.bias.as_ref().unwrap());
        push_t("encoder.pre_encode.conv.5.weight", DType::F32, vec![c, 1, 3, 3], &sub.dw2_weight);
        push_t("encoder.pre_encode.conv.5.bias", DType::F32, vec![c], &sub.dw2_bias);
        push_t("encoder.pre_encode.conv.6.weight", DType::F32, vec![c, c, 1, 1], &sub.pw2.weight);
        push_t("encoder.pre_encode.conv.6.bias", DType::F32, vec![c], sub.pw2.bias.as_ref().unwrap());
        push_t("encoder.pre_encode.out.weight", DType::BF16, vec![d, c * sub_f], &sub.out.weight);
        push_t("encoder.pre_encode.out.bias", DType::F32, vec![d], sub.out.bias.as_ref().unwrap());

        let p = "encoder.layers.0";
        push_t(&format!("{p}.norm_feed_forward1.weight"), DType::F32, vec![d], &l0.norm_ff1.weight);
        push_t(&format!("{p}.norm_feed_forward1.bias"), DType::F32, vec![d], &l0.norm_ff1.bias);
        push_t(&format!("{p}.feed_forward1.linear1.weight"), DType::BF16, vec![ff, d], &l0.ff1.linear1.weight);
        push_t(&format!("{p}.feed_forward1.linear2.weight"), DType::BF16, vec![d, ff], &l0.ff1.linear2.weight);
        push_t(&format!("{p}.norm_self_att.weight"), DType::F32, vec![d], &l0.norm_self_att.weight);
        push_t(&format!("{p}.norm_self_att.bias"), DType::F32, vec![d], &l0.norm_self_att.bias);
        push_t(&format!("{p}.self_attn.linear_q.weight"), DType::F32, vec![d, d], &l0.self_attn.linear_q.weight);
        push_t(&format!("{p}.self_attn.linear_k.weight"), DType::F32, vec![d, d], &l0.self_attn.linear_k.weight);
        push_t(&format!("{p}.self_attn.linear_v.weight"), DType::F32, vec![d, d], &l0.self_attn.linear_v.weight);
        push_t(&format!("{p}.self_attn.linear_pos.weight"), DType::F32, vec![d, d], &l0.self_attn.linear_pos.weight);
        push_t(
            &format!("{p}.self_attn.pos_bias_u"),
            DType::F32,
            vec![cfg.encoder.n_heads, cfg.encoder.head_dim()],
            &l0.self_attn.pos_bias_u,
        );
        push_t(
            &format!("{p}.self_attn.pos_bias_v"),
            DType::F32,
            vec![cfg.encoder.n_heads, cfg.encoder.head_dim()],
            &l0.self_attn.pos_bias_v,
        );
        push_t(&format!("{p}.self_attn.linear_out.weight"), DType::F32, vec![d, d], &l0.self_attn.linear_out.weight);
        push_t(&format!("{p}.norm_conv.weight"), DType::F32, vec![d], &l0.norm_conv.weight);
        push_t(&format!("{p}.norm_conv.bias"), DType::F32, vec![d], &l0.norm_conv.bias);
        push_t(
            &format!("{p}.conv.pointwise_conv1.weight"),
            DType::F32,
            vec![2 * d, d, 1],
            &l0.conv.pointwise_conv1.weight,
        );
        push_t(&format!("{p}.conv.depthwise_conv.weight"), DType::F32, vec![d, 1, k], &l0.conv.depthwise_weight);
        // Raw NeMo checkpoint names conv LayerNorm as `conv.batch_norm.*`.
        if let ConvNorm::LayerNorm(ln) = &l0.conv.norm {
            push_t(&format!("{p}.conv.batch_norm.weight"), DType::F32, vec![d], &ln.weight);
            push_t(&format!("{p}.conv.batch_norm.bias"), DType::F32, vec![d], &ln.bias);
        }
        push_t(&format!("{p}.conv.pointwise_conv2.weight"), DType::F32, vec![d, d, 1], &l0.conv.pointwise_conv2.weight);
        push_t(&format!("{p}.norm_feed_forward2.weight"), DType::F32, vec![d], &l0.norm_ff2.weight);
        push_t(&format!("{p}.norm_feed_forward2.bias"), DType::F32, vec![d], &l0.norm_ff2.bias);
        push_t(&format!("{p}.feed_forward2.linear1.weight"), DType::F32, vec![ff, d], &l0.ff2.linear1.weight);
        push_t(&format!("{p}.feed_forward2.linear2.weight"), DType::F32, vec![d, ff], &l0.ff2.linear2.weight);
        push_t(&format!("{p}.norm_out.weight"), DType::F32, vec![d], &l0.norm_out.weight);
        push_t(&format!("{p}.norm_out.bias"), DType::F32, vec![d], &l0.norm_out.bias);

        push_t("decoder.prediction.embed.weight", DType::F32, vec![vs + 1, hs], &dec.embed);
        for (l, layer) in dec.layers.iter().enumerate() {
            let zero_b = vec![0.0f32; 4 * hs];
            push_t(
                &format!("decoder.prediction.dec_rnn.lstm.weight_ih_l{l}"),
                DType::F32,
                vec![4 * hs, hs],
                &layer.weight_ih,
            );
            push_t(
                &format!("decoder.prediction.dec_rnn.lstm.weight_hh_l{l}"),
                DType::F32,
                vec![4 * hs, hs],
                &layer.weight_hh,
            );
            push_t(&format!("decoder.prediction.dec_rnn.lstm.bias_ih_l{l}"), DType::F32, vec![4 * hs], &layer.bias);
            push_t(&format!("decoder.prediction.dec_rnn.lstm.bias_hh_l{l}"), DType::F32, vec![4 * hs], &zero_b);
        }

        push_t("joint.enc.weight", DType::F32, vec![jh, d], &joint.enc.weight);
        push_t("joint.enc.bias", DType::F32, vec![jh], joint.enc.bias.as_ref().unwrap());
        push_t("joint.pred.weight", DType::F32, vec![jh, hs], &joint.pred.weight);
        push_t("joint.pred.bias", DType::F32, vec![jh], joint.pred.bias.as_ref().unwrap());
        push_t("joint.joint_net.2.weight", DType::F32, vec![vs + 1, jh], &joint.out.weight);
        push_t("joint.joint_net.2.bias", DType::F32, vec![vs + 1], joint.out.bias.as_ref().unwrap());

        let refs: Vec<(&str, DType, &[usize], &[u8])> =
            owned.iter().map(|(n, dt, sh, b)| (n.as_str(), *dt, sh.as_slice(), b.as_slice())).collect();
        let ckpt_zip = build_pytorch_ckpt(&refs, false);
        let proto = build_sentencepiece_proto(&[("<unk>", 2), ("\u{2581}hello", 1), ("\u{2581}world", 1), ("s", 1)]);
        let yaml = br#"
sample_rate: 16000
preprocessor:
  features: 16
  n_fft: 64
  window_size: 0.003
  window_stride: 0.002
  normalize: NA
encoder:
  d_model: 8
  n_layers: 1
  n_heads: 2
  ff_expansion_factor: 2
  conv_kernel_size: 5
  subsampling_conv_channels: 4
  att_context_size: [6, 3]
model_defaults:
  pred_hidden: 8
  joint_hidden: 8
decoder:
  vocab_size: 4
  pred_rnn_layers: 2
"#;
        build_tar(&[("./model_config.yaml", yaml), ("./tokenizer.model", &proto), ("./model_weights.ckpt", &ckpt_zip)])
    }

    #[test]
    fn loads_synthetic_nemo_archive_and_streams_monotonically_through_writer() {
        let nemo_bytes = build_synthetic_nemo_archive();
        let model = Arc::new(NemotronModel::from_nemo_bytes(&nemo_bytes).unwrap());

        let mut engine = NemotronStreamingEngine::from_loader({
            let bytes = nemo_bytes.clone();
            move || Ok(Arc::new(NemotronModel::from_nemo_bytes(&bytes)?))
        });
        assert!(engine.start_session().is_err());
        engine.load_model().unwrap();
        assert!(engine.is_model_loaded());
        engine.warmup().unwrap();

        let mut session = NemotronStreamingSession::new(Arc::clone(&model));
        let out = Arc::new(CaptureOutput::default());
        let mut writer = StreamingOutputWriter::new(out.clone());
        let mut prev_committed = String::new();

        for step in 0..8 {
            let chunk: Vec<f32> = (0..1024).map(|i| (((step * 1024 + i) as f32) * 0.05).sin() * 0.3).collect();
            let update = session.feed(&chunk).unwrap();
            assert!(update.committed_text.starts_with(&prev_committed));
            assert!(update.tentative_text.is_empty());
            prev_committed = update.committed_text.clone();
            writer.emit(&update.committed_text);
        }
        let result = session.finalize().unwrap();
        writer.emit(&result.text);

        assert!(!session.tokens().is_empty());
        assert_eq!(out.joined(), result.text);
        assert!(session.encoder_cache().cache_last_channel_len() <= 6);
        assert_eq!(session.encoder_cache().time_cache_shape(), (1, 4, 8));

        let offline = model.transcribe_offline(&vec![0.05f32; 4096]);
        assert!(!offline.is_empty());

        engine.dispose();
        assert!(!engine.is_model_loaded());
    }

    #[test]
    fn find_cached_nemotron_nemo_prefers_refs_main_snapshot() {
        let root = std::env::temp_dir().join(format!("skryb_nemotron_refs_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let repo = root.join("models--nvidia--nemotron-speech-streaming-en-0.6b");
        let old_dir = repo.join("snapshots").join("0000_older");
        let pinned_dir = repo.join("snapshots").join("zzzz_pinned");
        std::fs::create_dir_all(&old_dir).unwrap();
        std::fs::create_dir_all(&pinned_dir).unwrap();
        std::fs::create_dir_all(repo.join("refs")).unwrap();
        std::fs::write(old_dir.join("nemotron-speech-streaming-en-0.6b.nemo"), b"old").unwrap();
        let pinned_file = pinned_dir.join("nemotron-speech-streaming-en-0.6b.nemo");
        std::fs::write(&pinned_file, b"pinned").unwrap();
        std::fs::write(repo.join("refs").join("main"), "zzzz_pinned\n").unwrap();

        let found = find_cached_nemotron_nemo(&root);
        assert_eq!(found, Some(pinned_file));

        // Removing refs/main hides partial/incomplete snapshots instead of bypassing the completion barrier.
        std::fs::remove_file(repo.join("refs").join("main")).unwrap();
        assert_eq!(find_cached_nemotron_nemo(&root), None);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn rejects_invalid_config_layer_counts_and_zero_dims() {
        let bad_layers = NemoModelConfig { n_layers: 500, ..Default::default() };
        assert!(bad_layers.validate().is_err());

        let bad_pred = NemoModelConfig { pred_layers: 64, ..Default::default() };
        assert!(bad_pred.validate().is_err());

        let bad_fft = NemoModelConfig { n_fft: 0, ..Default::default() };
        assert!(bad_fft.validate().is_err());
    }

    #[test]
    #[ignore = "requires local nemotron-speech-streaming-en-0.6b.nemo snapshot"]
    fn real_nemotron_nemo_loads_and_streams_speech() {
        let nemo_path = std::env::var_os("SKRYB_NEMOTRON_NEMO")
            .map(PathBuf::from)
            .or_else(|| {
                let appdata = std::env::var_os("APPDATA")?;
                find_cached_nemotron_nemo(&PathBuf::from(appdata).join("Skryb").join("models"))
            })
            .expect("set SKRYB_NEMOTRON_NEMO or download nemotron-speech-streaming-en-0.6b.nemo");

        let mut engine = NemotronStreamingEngine::from_nemo_path(nemo_path);
        engine.load_model().unwrap();
        let tone: Vec<f32> =
            (0..16_000).map(|i| (2.0 * std::f32::consts::PI * 220.0 * i as f32 / 16_000.0).sin() * 0.05).collect();
        let mut session = engine.start_session().unwrap();
        for chunk in tone.chunks(4_000) {
            let _update = session.feed(chunk).unwrap();
        }
        assert!(session.finalize().unwrap().transcription_seconds >= 0.0);

        // `SKRYB_TEST_WAV` is 16 kHz mono speech that says "hello everyone".
        let Some(wav) = std::env::var_os("SKRYB_TEST_WAV") else { return };
        let speech: Vec<f32> = std::fs::read(wav).unwrap()[44..]
            .chunks_exact(2)
            .map(|sample| f32::from(i16::from_le_bytes([sample[0], sample[1]])) / 32768.0)
            .collect();
        let started = std::time::Instant::now();
        let mut session = engine.start_session().unwrap();
        for chunk in speech.chunks(4_000) {
            let _update = session.feed(chunk).unwrap();
        }
        let result = session.finalize().unwrap();
        println!("{:.1} s of speech in {:.2?}: {}", speech.len() as f64 / 16_000.0, started.elapsed(), result.text);
        assert!(result.text.to_lowercase().contains("hello everyone"), "{}", result.text);
    }
}
