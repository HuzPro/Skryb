//! Bridges `skryb-openvino` adapters to `skryb_engine::speech_engine::SpeechEngine`.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicI32;
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

use serde_json::Value;
use skryb_engine::cohere_adapter::{CohereBackend, CohereCore, VoiceDetector, read_cohere_pieces};
use skryb_engine::cohere_pack;
use skryb_engine::cpu_pack_file::{LoadError, PACK_DIRECTORY_NAME, load_packed};
use skryb_engine::cpu_parakeet::CpuParakeetAdapter;
use skryb_engine::cpu_qwen3_asr::ExternalDrafter;
use skryb_engine::dll_lookup::{native_cpu_dll, native_tdt_dll};
use skryb_engine::parakeet_pack::load_parakeet_vocab_from_snapshot;
use skryb_engine::phonon_weights::phonon_weights;
use skryb_engine::speech_engine::{DeviceInfo, SpeechEngine, TimedPiece, TranscribeOptions};
use skryb_engine::{EngineError, Result as EngineResult, SAMPLE_RATE, Transcript as EngineTranscript};
use skryb_listen::diarization::{
    DiarizerStream, FRAME_SECONDS, HIDDEN, OFFLINE_SIZES, SPEAKERS, SpeakerCache, load_configs, read_safetensor_f32,
    safetensors_header, speaker_cache_settings,
};
use skryb_listen::{Labeller, ListenError};
use skryb_openvino::cohere::{CohereCpuBackend, DynamicCtCpuEngine, OpenVinoCohereAdapter};
use skryb_openvino::cohere_graph::CohereLayers;
use skryb_openvino::diarizer::{
    EXPORT_DIRECTORY_NAME as DIARIZER_EXPORT_DIR, OpenVinoDiarizer, ensure_diarizer_graphs,
};
use skryb_openvino::files::installed_dll;
use skryb_openvino::jais::OpenVinoJaisAsrAdapter;
use skryb_openvino::parakeet::{
    FIRST_BUCKET_FRAMES, IR_DIRECTORY_NAME, IR_FILENAME, OpenVinoParakeetAdapter, ParakeetTokenizer, StandInEngine,
};
use skryb_openvino::parakeet_graph::{
    ParakeetEncoderConfig, build_encoder, extract_decoder_tensors, nano_parakeet_key,
};
use skryb_openvino::qwen::{DraftEngine, OpenVinoQwen3AsrAdapter, QwenPromptStrategy, QwenTokenizer};
use skryb_openvino::qwen_graph::{self, EMBEDDING, QwenModelConfig};
use skryb_openvino::runtime::{DynamicOpenVinoRuntime, OpenVinoRuntime};
use skryb_openvino::safetensors::{MemoryWeights, WeightSource, open_checkpoint};
use skryb_openvino::tdt::{NativeTdtDecoder, PureRustTdtDecoder, TdtDecoderBackend};
use skryb_openvino::whisper::{EXPORT_DIRECTORY_NAME as WHISPER_EXPORT_DIR, OpenVinoWhisper};
use skryb_openvino::whisper_graph::{
    self, DECODER_FILENAME as WHISPER_DECODER_XML, EMBEDDING as WHISPER_EMBEDDING,
    ENCODER_FILENAME as WHISPER_ENCODER_XML, WhisperConfig as OvWhisperConfig,
};
use skryb_openvino::{AudioClip, OpenVinoError};
use skryb_urdu::tokenizer::WhisperTokenizer;

type CachedRuntime = Option<(PathBuf, Arc<dyn OpenVinoRuntime>)>;
static SHARED_RUNTIME: OnceLock<Mutex<CachedRuntime>> = OnceLock::new();

pub fn has_openvino(models_dir: &Path) -> bool {
    installed_dll(models_dir).is_some()
}

pub fn is_runtime_loaded() -> bool {
    SHARED_RUNTIME.get().is_some_and(|slot| slot.lock().unwrap_or_else(PoisonError::into_inner).is_some())
}

pub fn open_runtime(models_dir: &Path) -> EngineResult<Arc<dyn OpenVinoRuntime>> {
    let dll = installed_dll(models_dir).ok_or_else(|| {
        EngineError::new("OpenVINO isn't installed yet. Wait a moment while Skryb downloads it.".to_owned())
    })?;
    let slot = SHARED_RUNTIME.get_or_init(|| Mutex::new(None));
    let mut guard = slot.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some((path, runtime)) = &*guard
        && path == &dll
    {
        return Ok(Arc::clone(runtime));
    }
    let runtime = DynamicOpenVinoRuntime::load(&dll).map_err(ov_err)?;
    let shared: Arc<dyn OpenVinoRuntime> = Arc::new(runtime);
    *guard = Some((dll, Arc::clone(&shared)));
    Ok(shared)
}

fn ov_err(error: OpenVinoError) -> EngineError {
    EngineError::new(error.to_string())
}

/// Builds an OpenVINO Cohere engine backed by `ct_cpu_*.dll` + NPU encoder layers.
///
/// Serves immediately on CPU and loads OpenVINO lazily on the background bring-up thread so a missing
/// or failing `openvino_c.dll` still keeps dictation working on the processor.
pub fn load_openvino_cohere(
    models_dir: &Path,
    snapshot: &Path,
    language: Option<String>,
    voice: VoiceDetector,
) -> EngineResult<Arc<dyn SpeechEngine>> {
    let ct_dll = native_cpu_dll("ct").ok_or_else(|| {
        EngineError::new("Cohere on NPU needs the processor Cohere library, which isn't installed.".to_owned())
    })?;
    let packed = snapshot.join(PACK_DIRECTORY_NAME).join("cohere.bin");
    let snapshot_owned = snapshot.to_path_buf();
    let models_dir_owned = models_dir.to_path_buf();
    let cache_dir = snapshot.join(".openvino").join("cohere");
    let threads = engine_threads();

    let (adapter, vocab, packed_path) = load_packed(
        &packed,
        |writer| cohere_pack::pack(&snapshot_owned, writer, 8),
        |file| {
            let layers = CohereLayers::open(file).map_err(|e| LoadError::Corrupt(e.to_string()))?;
            let width = layers.width;
            let cpu = DynamicCtCpuEngine::open(&ct_dll, file, threads as i32, width)
                .map_err(|e| LoadError::System(EngineError::new(e.to_string())))?;
            let vocab = cpu.vocabulary_size();
            let models_for_rt = models_dir_owned.clone();
            let adapter = OpenVinoCohereAdapter::with_lazy_runtime(
                Arc::new(move || open_runtime(&models_for_rt).map_err(|e| OpenVinoError::runtime(e.message))),
                Arc::new(cpu),
                file.to_path_buf(),
                cache_dir.clone(),
            )
            .map_err(|e| LoadError::System(EngineError::new(e.to_string())))?;
            Ok((Arc::new(adapter), vocab, file.to_path_buf()))
        },
    )?;

    adapter.start_bring_up();
    let backend = OvCohereBackend { adapter: Arc::clone(&adapter), vocab, packed: packed_path.clone() };
    let core = CohereCore::new(backend, language, voice).map_err(|e| EngineError::new(format!("{e:?}")))?;
    Ok(Arc::new(OvCohereSpeechEngine { adapter, packed: packed_path, core: Mutex::new(core) }))
}

struct OvCohereBackend {
    adapter: Arc<OpenVinoCohereAdapter>,
    vocab: usize,
    packed: PathBuf,
}

impl CohereBackend for OvCohereBackend {
    fn vocabulary(&self) -> usize {
        self.vocab
    }

    fn pieces(&self) -> std::result::Result<Vec<String>, LoadError> {
        read_cohere_pieces(&self.packed, self.vocab)
    }

    fn listen(&mut self, samples: &[f32], drop: Option<&AtomicI32>) -> EngineResult<usize> {
        let (_hidden, rows) = self.adapter.listen(samples, drop).map_err(ov_err)?;
        Ok(rows)
    }

    fn read(&mut self, tokens: &[i32], start: usize, wanted: usize) -> EngineResult<Vec<f32>> {
        self.adapter.read_logits(tokens, start, wanted).map_err(ov_err)
    }
}

struct OvCohereSpeechEngine {
    adapter: Arc<OpenVinoCohereAdapter>,
    packed: PathBuf,
    core: Mutex<CohereCore<OvCohereBackend>>,
}

impl Drop for OvCohereSpeechEngine {
    fn drop(&mut self) {
        self.adapter.dispose();
    }
}

impl SpeechEngine for OvCohereSpeechEngine {
    fn transcribe(&self, samples: &[f32], options: &TranscribeOptions<'_>) -> EngineResult<EngineTranscript> {
        let mut core = self.core.lock().unwrap_or_else(PoisonError::into_inner);
        if !options.hotwords.is_empty() {
            core.set_hotwords(options.hotwords);
        }
        core.transcribe(samples, options.language, options.clean, options.alternatives, options.so_far)
    }

    fn set_hotwords(&self, words: &[String]) {
        self.core.lock().unwrap_or_else(PoisonError::into_inner).set_hotwords(words);
    }

    fn packed_file(&self) -> Option<PathBuf> {
        Some(self.packed.clone())
    }

    fn works_ahead(&self) -> Option<bool> {
        Some(false)
    }

    fn device_info(&self) -> DeviceInfo {
        DeviceInfo {
            encoder_device: self.adapter.encoder_device(),
            note: self.adapter.device_note(),
            works_ahead: true,
            works_ahead_only_at_pauses: false,
            supports_alternatives: true,
        }
    }
}

fn build_openvino_parakeet_adapter(
    runtime: Arc<dyn OpenVinoRuntime>,
    snapshot: &Path,
    app_version: &str,
    fingerprint: &str,
    lengths: Option<Vec<usize>>,
) -> EngineResult<OpenVinoParakeetAdapter> {
    let pieces = load_parakeet_vocab_from_snapshot(snapshot).map_err(|e| EngineError::new(e.to_string()))?;
    let tokenizer: Arc<dyn ParakeetTokenizer> = Arc::new(SentencePieceParakeetTokenizer { pieces });
    let export_dir = snapshot.join(IR_DIRECTORY_NAME);
    let weights = open_parakeet_weights(snapshot)?;
    let cfg = parakeet_encoder_config(&weights);

    let weights_for_prepare = Arc::clone(&weights);
    let runtime_for_prepare = Arc::clone(&runtime);
    let prepare = Box::new(move |dir: &Path| -> skryb_openvino::Result<(PathBuf, Arc<dyn TdtDecoderBackend>)> {
        fs::create_dir_all(dir)?;
        let ir_path = dir.join(IR_FILENAME);
        if !ir_path.is_file() {
            build_encoder(weights_for_prepare.as_ref(), cfg, None)?.write_to(&ir_path)?;
        }
        let tensors = extract_decoder_tensors(weights_for_prepare.as_ref())?;
        let decoder: Arc<dyn TdtDecoderBackend> = if let Some(tdt_dll) = native_tdt_dll() {
            match NativeTdtDecoder::open(&tdt_dll, &tensors, 0, engine_threads().min(4) as i32) {
                Ok(native) => Arc::new(native),
                Err(err) => {
                    log::warn!("Native TDT decoder failed to open ({err}); falling back to pure Rust.");
                    Arc::new(PureRustTdtDecoder::new(&tensors)?)
                }
            }
        } else {
            let _ = &runtime_for_prepare;
            Arc::new(PureRustTdtDecoder::new(&tensors)?)
        };
        Ok((ir_path, decoder))
    });

    let snap_for_stand_in = snapshot.to_path_buf();
    let stand_in_factory = Box::new(move || -> Option<Arc<dyn StandInEngine>> {
        native_cpu_dll("npk")?;
        Some(Arc::new(CpuParakeetStandIn(CpuParakeetAdapter::new(snap_for_stand_in.clone()))))
    });

    let mut adapter = OpenVinoParakeetAdapter::new(export_dir, runtime, tokenizer, prepare, stand_in_factory)
        .with_crash_identity(app_version, fingerprint)
        .with_static_bucket_weights(weights, cfg);
    if let Some(lengths) = lengths {
        adapter = adapter.with_lengths(lengths);
    }
    Ok(adapter)
}

/// Builds an OpenVINO Parakeet Ultra / Phonon 2.5 engine with optional CPU stand-in.
pub fn load_openvino_parakeet(
    models_dir: &Path,
    snapshot: &Path,
    app_version: &str,
    fingerprint: &str,
) -> EngineResult<Arc<dyn SpeechEngine>> {
    let runtime = open_runtime(models_dir)?;
    let adapter = build_openvino_parakeet_adapter(runtime, snapshot, app_version, fingerprint, None)?;
    adapter.load_model().map_err(ov_err)?;
    Ok(Arc::new(OvParakeetSpeechEngine(adapter)))
}

struct SentencePieceParakeetTokenizer {
    pieces: Vec<String>,
}

impl ParakeetTokenizer for SentencePieceParakeetTokenizer {
    fn decode_ids(&self, ids: &[i32]) -> String {
        let mut out = String::new();
        for &id in ids {
            if let Some(piece) = usize::try_from(id).ok().and_then(|idx| self.pieces.get(idx)) {
                out.push_str(piece);
            }
        }
        out.replace('\u{2581}', " ").trim().to_owned()
    }

    fn pieces(&self) -> Vec<String> {
        self.pieces.clone()
    }
}

struct CpuParakeetStandIn(CpuParakeetAdapter);

impl StandInEngine for CpuParakeetStandIn {
    fn load_model(&self) -> skryb_openvino::Result<()> {
        self.0.load_model().map_err(|e| OpenVinoError::runtime(e.message))
    }

    fn transcribe(&self, clip: &AudioClip) -> skryb_openvino::Result<skryb_openvino::Transcript> {
        let tr = self
            .0
            .transcribe(&clip.samples, &TranscribeOptions::default())
            .map_err(|e| OpenVinoError::runtime(e.message))?;
        Ok(skryb_openvino::Transcript {
            text: tr.text,
            language: tr.language.unwrap_or_else(|| "en".to_owned()),
            language_probability: tr.language_probability as f32,
            transcription_seconds: tr.seconds,
        })
    }

    fn transcribe_timed(&self, clip: &AudioClip) -> skryb_openvino::Result<Option<Vec<(String, usize, usize)>>> {
        let timed = self
            .0
            .transcribe_timed(&clip.samples, &TranscribeOptions::default())
            .map_err(|e| OpenVinoError::runtime(e.message))?;
        Ok(timed.map(|v| v.into_iter().map(|p| (p.piece, p.start_frame, p.end_frame)).collect()))
    }

    fn set_hotwords(&self, words: &[String]) {
        SpeechEngine::set_hotwords(&self.0, words);
    }

    fn dispose(&self) {
        self.0.dispose();
    }
}

struct OvParakeetSpeechEngine(OpenVinoParakeetAdapter);

impl Drop for OvParakeetSpeechEngine {
    fn drop(&mut self) {
        self.0.dispose();
    }
}

impl SpeechEngine for OvParakeetSpeechEngine {
    fn transcribe(&self, samples: &[f32], options: &TranscribeOptions<'_>) -> EngineResult<EngineTranscript> {
        if !options.hotwords.is_empty() {
            self.0.set_hotwords(options.hotwords);
        }
        let clip = AudioClip::new(samples.to_vec(), SAMPLE_RATE);
        let tr = self.0.transcribe(&clip).map_err(ov_err)?;
        Ok(EngineTranscript::new(
            tr.text,
            Some(&tr.language),
            f64::from(tr.language_probability),
            tr.transcription_seconds,
        ))
    }

    fn transcribe_timed(
        &self,
        samples: &[f32],
        options: &TranscribeOptions<'_>,
    ) -> EngineResult<Option<Vec<TimedPiece>>> {
        if !options.hotwords.is_empty() {
            self.0.set_hotwords(options.hotwords);
        }
        let clip = AudioClip::new(samples.to_vec(), SAMPLE_RATE);
        let timed = self.0.transcribe_timed(&clip).map_err(ov_err)?;
        Ok(timed.map(|v| {
            v.into_iter().map(|(piece, start_frame, end_frame)| TimedPiece { piece, start_frame, end_frame }).collect()
        }))
    }

    fn set_hotwords(&self, words: &[String]) {
        self.0.set_hotwords(words);
    }

    fn works_ahead(&self) -> Option<bool> {
        None
    }

    fn device_info(&self) -> DeviceInfo {
        DeviceInfo {
            encoder_device: self.0.encoder_device().unwrap_or_default(),
            note: self.0.device_note(),
            works_ahead: false,
            works_ahead_only_at_pauses: false,
            supports_alternatives: false,
        }
    }
}

struct PhononDraftEngine(OpenVinoParakeetAdapter);

impl DraftEngine for PhononDraftEngine {
    fn load_model(&self) -> skryb_openvino::Result<()> {
        self.0.load_model()
    }

    fn transcribe_text(&self, clip: &AudioClip) -> skryb_openvino::Result<String> {
        Ok(self.0.transcribe(clip)?.text)
    }

    fn dispose(&self) {
        self.0.dispose();
    }
}

/// Builds a single-bucket Phonon 2.5 speculative drafter when Phonon is installed alongside Qwen3-ASR.
fn build_phonon_drafter(
    models_dir: &Path,
    runtime: Arc<dyn OpenVinoRuntime>,
    app_version: &str,
    fingerprint: &str,
) -> Option<Arc<dyn DraftEngine>> {
    let phonon = skryb_core::models::Model::find(skryb_core::models::SMALLEST_MODEL)?;
    let snapshot = phonon.snapshot(models_dir)?;
    match build_openvino_parakeet_adapter(runtime, &snapshot, app_version, fingerprint, Some(vec![FIRST_BUCKET_FRAMES]))
    {
        Ok(adapter) => Some(Arc::new(PhononDraftEngine(adapter))),
        Err(err) => {
            log::warn!("Couldn't build Phonon 2.5 drafter for OpenVINO Qwen3-ASR: {err}");
            None
        }
    }
}

/// Builds an OpenVINO Qwen3-ASR 1.7B engine that checks the drafts of `drafts`, or else of a Phonon 2.5 of its own.
pub fn load_openvino_qwen(
    models_dir: &Path,
    snapshot: &Path,
    language: &str,
    app_version: &str,
    fingerprint: &str,
    drafts: Option<ExternalDrafter>,
) -> EngineResult<Arc<dyn SpeechEngine>> {
    let runtime = open_runtime(models_dir)?;
    let export_dir = snapshot.join(IR_DIRECTORY_NAME);
    let (hidden, embedding_bf16, eos) = load_qwen_or_jais_assets(snapshot)?;
    let tokenizer = Arc::new(BpeJsonTokenizer::from_file(&snapshot.join("tokenizer.json"))?);
    let own_drafter = match drafts {
        Some(_) => None,
        None => build_phonon_drafter(models_dir, Arc::clone(&runtime), app_version, fingerprint),
    };
    let adapter = OpenVinoQwen3AsrAdapter::new(
        "Qwen3-ASR",
        export_dir.clone(),
        language,
        hidden,
        embedding_bf16,
        eos,
        runtime,
        tokenizer,
        Arc::new(QwenPromptStrategy),
        own_drafter,
    )
    .with_crash_identity(app_version, fingerprint);
    if let Some(drafts) = drafts {
        adapter.set_external_drafter(Arc::new(move |clip| Ok(drafts(&clip.samples))));
    }
    let adapter = Arc::new(adapter);
    adapter.build_and_load(missing_graphs(snapshot, export_dir)).map_err(ov_err)?;
    Ok(Arc::new(OvQwenSpeechEngine(adapter)))
}

fn missing_graphs(
    snapshot: &Path,
    export_dir: PathBuf,
) -> impl FnOnce() -> skryb_openvino::Result<()> + Send + use<> + 'static {
    let snapshot = snapshot.to_path_buf();
    move || qwen_graph::build_missing_graphs(&snapshot, &export_dir)
}

struct OvQwenSpeechEngine(Arc<OpenVinoQwen3AsrAdapter>);

impl Drop for OvQwenSpeechEngine {
    fn drop(&mut self) {
        self.0.dispose();
    }
}

impl SpeechEngine for OvQwenSpeechEngine {
    fn transcribe(&self, samples: &[f32], options: &TranscribeOptions<'_>) -> EngineResult<EngineTranscript> {
        let clip = AudioClip::new(samples.to_vec(), SAMPLE_RATE);
        let language = options.language.filter(|code| skryb_engine::prompt::language_name(code).is_some());
        let tr = self.0.transcribe_prompted(&clip, options.context, language).map_err(ov_err)?;
        let detected = (!tr.language.is_empty()).then_some(tr.language.as_str());
        Ok(EngineTranscript::new(tr.text, detected, f64::from(tr.language_probability), tr.transcription_seconds))
    }

    fn takes_hint(&self) -> bool {
        true
    }

    fn works_ahead(&self) -> Option<bool> {
        None
    }

    fn device_info(&self) -> DeviceInfo {
        DeviceInfo {
            encoder_device: self.0.encoder_device().unwrap_or_default(),
            note: self.0.device_note(),
            works_ahead: false,
            works_ahead_only_at_pauses: false,
            supports_alternatives: false,
        }
    }
}

/// OpenVINO NPU Roman Urdu Whisper Apex runner (NPU encoder + CPU stateful int8 decoder).
pub struct OvRomanUrduAsr {
    whisper: OpenVinoWhisper,
    tokenizer: WhisperTokenizer,
    prompt_ids: Vec<i32>,
    begin_suppress: Vec<i32>,
}

impl OvRomanUrduAsr {
    pub fn transcribe(&self, samples: &[f32]) -> std::result::Result<String, String> {
        let ids = self.whisper.generate(samples, &self.prompt_ids, &self.begin_suppress).map_err(|e| e.to_string())?;
        let u32_ids: Vec<u32> = ids.into_iter().filter_map(|id| u32::try_from(id).ok()).collect();
        Ok(self.tokenizer.decode(&u32_ids, true).trim().to_owned())
    }
}

/// Builds and loads an OpenVINO Whisper Apex Roman Urdu runner for Intel NPU machines.
pub fn load_openvino_roman_urdu(models_dir: &Path, snapshot: &Path) -> std::result::Result<OvRomanUrduAsr, String> {
    let runtime = open_runtime(models_dir).map_err(|e| e.to_string())?;
    let export_dir = snapshot.join(WHISPER_EXPORT_DIR);
    if !export_dir.join(WHISPER_ENCODER_XML).is_file() || !export_dir.join(WHISPER_DECODER_XML).is_file() {
        whisper_graph::build_graphs(snapshot, &export_dir).map_err(|e| e.to_string())?;
    }
    let cfg_raw = fs::read_to_string(snapshot.join("config.json")).map_err(|e| e.to_string())?;
    let cfg: OvWhisperConfig = serde_json::from_str(&cfg_raw).map_err(|e| e.to_string())?;
    let tokenizer = WhisperTokenizer::from_snapshot(snapshot).map_err(|e| e.to_string())?;
    let gen_cfg = tokenizer.load_generation_config(snapshot).map_err(|e| e.to_string())?;
    let ckpt = open_checkpoint(snapshot).map_err(|e| e.to_string())?;
    let (embedding_bf16, _) = ckpt.bf16_rows(WHISPER_EMBEDDING).map_err(|e| e.to_string())?;
    let suppress: Vec<i32> = gen_cfg.suppress_tokens.iter().filter_map(|&t| i32::try_from(t).ok()).collect();
    let begin_suppress: Vec<i32> =
        gen_cfg.begin_suppress_tokens.iter().filter_map(|&t| i32::try_from(t).ok()).collect();
    let prompt_ids: Vec<i32> = gen_cfg.prompt_ids.iter().filter_map(|&t| i32::try_from(t).ok()).collect();
    let whisper = OpenVinoWhisper::new(
        export_dir,
        cfg.d_model,
        cfg.num_mel_bins,
        cfg.eos_token_id,
        cfg.max_target_positions,
        embedding_bf16,
        suppress,
        begin_suppress.clone(),
        runtime,
    );
    whisper.load().map_err(|e| e.to_string())?;
    Ok(OvRomanUrduAsr { whisper, tokenizer, prompt_ids, begin_suppress })
}

/// Builds an OpenVINO Jais-ASR engine.
pub fn load_openvino_jais(
    models_dir: &Path,
    snapshot: &Path,
    app_version: &str,
    fingerprint: &str,
) -> EngineResult<Arc<dyn SpeechEngine>> {
    let runtime = open_runtime(models_dir)?;
    let export_dir = snapshot.join(IR_DIRECTORY_NAME);
    let (hidden, embedding_bf16, eos) = load_qwen_or_jais_assets(snapshot)?;
    let tokenizer = Arc::new(BpeJsonTokenizer::from_file(&snapshot.join("tokenizer.json"))?);
    let adapter =
        OpenVinoJaisAsrAdapter::new(export_dir.clone(), hidden, embedding_bf16, eos, true, runtime, tokenizer)
            .with_crash_identity(app_version, fingerprint);
    adapter.build_and_load(missing_graphs(snapshot, export_dir)).map_err(ov_err)?;
    Ok(Arc::new(OvJaisSpeechEngine(adapter)))
}

struct OvJaisSpeechEngine(OpenVinoJaisAsrAdapter);

impl Drop for OvJaisSpeechEngine {
    fn drop(&mut self) {
        self.0.dispose();
    }
}

impl SpeechEngine for OvJaisSpeechEngine {
    fn transcribe(&self, samples: &[f32], _options: &TranscribeOptions<'_>) -> EngineResult<EngineTranscript> {
        let clip = AudioClip::new(samples.to_vec(), SAMPLE_RATE);
        let tr = self.0.transcribe(&clip).map_err(ov_err)?;
        Ok(EngineTranscript::new(
            tr.text,
            Some(&tr.language),
            f64::from(tr.language_probability),
            tr.transcription_seconds,
        ))
    }

    fn works_ahead(&self) -> Option<bool> {
        None
    }

    fn device_info(&self) -> DeviceInfo {
        DeviceInfo {
            encoder_device: self.0.encoder_device().unwrap_or_default(),
            note: self.0.device_note(),
            works_ahead: false,
            works_ahead_only_at_pauses: false,
            supports_alternatives: false,
        }
    }
}

fn load_qwen_or_jais_assets(snapshot: &Path) -> EngineResult<(usize, Vec<u16>, Vec<i32>)> {
    let config_raw = fs::read_to_string(snapshot.join("config.json")).map_err(|_| EngineError::incomplete())?;
    let config: QwenModelConfig = serde_json::from_str(&config_raw).map_err(|_| EngineError::damaged())?;
    let ckpt = open_checkpoint(snapshot).map_err(ov_err)?;
    let (embed_bf16, _) = ckpt.bf16_rows(EMBEDDING).map_err(ov_err)?;
    let eos = read_eos_ids(snapshot)?;
    Ok((config.text_config.hidden_size, embed_bf16, eos))
}

fn read_eos_ids(snapshot: &Path) -> EngineResult<Vec<i32>> {
    let raw = fs::read_to_string(snapshot.join("generation_config.json")).map_err(|_| EngineError::incomplete())?;
    let val: Value = serde_json::from_str(&raw).map_err(|_| EngineError::damaged())?;
    let eos = &val["eos_token_id"];
    if let Some(n) = eos.as_i64() {
        return Ok(vec![n as i32]);
    }
    if let Some(arr) = eos.as_array() {
        let ids: Vec<i32> = arr.iter().filter_map(|v| v.as_i64().map(|n| n as i32)).collect();
        if !ids.is_empty() {
            return Ok(ids);
        }
    }
    Err(EngineError::damaged())
}

fn open_parakeet_weights(snapshot: &Path) -> EngineResult<Arc<dyn WeightSource + Send + Sync>> {
    if snapshot.join("model.safetensors").is_file() || snapshot.join("model.safetensors.index.json").is_file() {
        let ckpt = open_checkpoint(snapshot).map_err(ov_err)?;
        return Ok(Arc::new(RemappedWeightSource::new(ckpt)));
    }
    let phonon = phonon_weights(snapshot)?;
    let mut mem = MemoryWeights::new();
    for key in phonon.names() {
        let (values, shape) = phonon.get_f32(key).map_err(|e| EngineError::new(e.to_string()))?;
        mem.insert_f32(nano_parakeet_key(key), shape, values);
    }
    Ok(Arc::new(mem))
}

/// Path to the exported OpenVINO IR XML for Parakeet / Phonon under `snapshot`.
pub fn openvino_parakeet_ir_path(snapshot: &Path) -> PathBuf {
    snapshot.join(IR_DIRECTORY_NAME).join(IR_FILENAME)
}

/// Exports the OpenVINO Parakeet / Phonon encoder IR graph if not already present.
pub fn prepare_openvino_parakeet(snapshot: &Path, stop: &dyn Fn() -> bool) -> std::io::Result<()> {
    if stop() {
        return Err(std::io::Error::new(std::io::ErrorKind::Interrupted, "stopped"));
    }
    let ir_path = openvino_parakeet_ir_path(snapshot);
    if ir_path.is_file() {
        return Ok(());
    }
    let weights = open_parakeet_weights(snapshot).map_err(|e| std::io::Error::other(e.message))?;
    if stop() {
        return Err(std::io::Error::new(std::io::ErrorKind::Interrupted, "stopped"));
    }
    let enc_cfg = parakeet_encoder_config(&weights);
    let ir_dir = snapshot.join(IR_DIRECTORY_NAME);
    fs::create_dir_all(&ir_dir)?;
    build_encoder(weights.as_ref(), enc_cfg, None)
        .map_err(std::io::Error::other)?
        .write_to(&ir_path)
        .map_err(std::io::Error::other)?;
    Ok(())
}

struct RemappedWeightSource<W: WeightSource> {
    inner: W,
    /// Maps normalized `nano_parakeet_key` names (and exact original names) to original checkpoint keys.
    name_map: HashMap<String, String>,
    remapped_names: Vec<String>,
}

impl<W: WeightSource> RemappedWeightSource<W> {
    fn new(inner: W) -> Self {
        let originals = inner.tensor_names();
        let mut name_map = HashMap::with_capacity(originals.len() * 2);
        let mut remapped_names = Vec::with_capacity(originals.len());
        for orig in originals {
            let mapped = nano_parakeet_key(&orig);
            name_map.entry(mapped.clone()).or_insert_with(|| orig.clone());
            name_map.insert(orig, mapped.clone());
            remapped_names.push(mapped);
        }
        // Restore exact identity entries so original keys resolve to themselves first.
        for orig in inner.tensor_names() {
            name_map.insert(orig.clone(), orig);
        }
        Self { inner, name_map, remapped_names }
    }

    fn resolve<'a>(&'a self, name: &str) -> skryb_openvino::Result<&'a str> {
        self.name_map
            .get(name)
            .map(String::as_str)
            .ok_or_else(|| OpenVinoError::damaged_model(format!("missing tensor {name}")))
    }
}

impl<W: WeightSource> WeightSource for RemappedWeightSource<W> {
    fn shape(&self, name: &str) -> skryb_openvino::Result<Vec<usize>> {
        let orig = self.resolve(name)?;
        self.inner.shape(orig)
    }

    fn tensor_f32(&self, name: &str) -> skryb_openvino::Result<(Vec<f32>, Vec<usize>)> {
        let orig = self.resolve(name)?;
        self.inner.tensor_f32(orig)
    }

    fn rows_f32(&self, name: &str, start: usize, stop: usize) -> skryb_openvino::Result<Vec<f32>> {
        let orig = self.resolve(name)?;
        self.inner.rows_f32(orig, start, stop)
    }

    fn bf16_rows(&self, name: &str) -> skryb_openvino::Result<(Vec<u16>, Vec<usize>)> {
        let orig = self.resolve(name)?;
        self.inner.bf16_rows(orig)
    }

    fn tensor_names(&self) -> Vec<String> {
        self.remapped_names.clone()
    }
}

fn parakeet_encoder_config(weights: &Arc<dyn WeightSource + Send + Sync>) -> ParakeetEncoderConfig {
    let mut cfg = ParakeetEncoderConfig::default();
    if let Ok(shape) = weights.shape("encoder.pre_encode.out.weight")
        && let Some(&width) = shape.first()
    {
        cfg.width = width;
    }
    let mut max_layer = None;
    for name in weights.tensor_names() {
        if let Some(rest) = name.strip_prefix("encoder.layers.")
            && let Some(num) = rest.split('.').next().and_then(|s| s.parse::<usize>().ok())
        {
            max_layer = Some(max_layer.map_or(num, |m: usize| m.max(num)));
        }
    }
    if let Some(last) = max_layer {
        cfg.layers = last + 1;
    }
    cfg
}

fn engine_threads() -> usize {
    std::thread::available_parallelism().map(|n| n.get().clamp(1, 8)).unwrap_or(4)
}

/// Self-contained GPT-2 byte-level BPE tokenizer reading HuggingFace `tokenizer.json`.
pub(crate) struct BpeJsonTokenizer {
    vocab: HashMap<String, i32>,
    id_to_piece: HashMap<i32, String>,
    special_ids: std::collections::HashSet<i32>,
    added_tokens: Vec<(String, i32)>,
    merges: HashMap<(String, String), usize>,
    byte_to_char: [char; 256],
    char_to_byte: HashMap<char, u8>,
}

impl BpeJsonTokenizer {
    pub(crate) fn from_file(path: &Path) -> EngineResult<Self> {
        let raw = fs::read_to_string(path)
            .map_err(|e| EngineError::new(format!("The model's tokenizer can't be read. {e}")))?;
        Self::from_json(&raw)
    }

    pub(crate) fn from_json(raw: &str) -> EngineResult<Self> {
        let root: Value = serde_json::from_str(raw)
            .map_err(|e| EngineError::new(format!("The model's tokenizer can't be used. {e}")))?;
        let mut vocab = HashMap::new();
        let mut id_to_piece = HashMap::new();
        if let Some(obj) = root.pointer("/model/vocab").and_then(Value::as_object) {
            for (k, v) in obj {
                if let Some(id) = v.as_i64() {
                    let id = id as i32;
                    vocab.insert(k.clone(), id);
                    id_to_piece.insert(id, k.clone());
                }
            }
        }
        let mut special_ids = std::collections::HashSet::new();
        let mut added_tokens = Vec::new();
        if let Some(arr) = root.get("added_tokens").and_then(Value::as_array) {
            for entry in arr {
                let Some(content) = entry.get("content").and_then(Value::as_str) else { continue };
                let Some(id) = entry.get("id").and_then(Value::as_i64) else { continue };
                let id = id as i32;
                let special = entry.get("special").and_then(Value::as_bool).unwrap_or(false);
                vocab.insert(content.to_owned(), id);
                id_to_piece.insert(id, content.to_owned());
                if special {
                    special_ids.insert(id);
                }
                added_tokens.push((content.to_owned(), id));
            }
        }
        added_tokens.sort_by_key(|b| std::cmp::Reverse(b.0.len()));

        let mut merges = HashMap::new();
        if let Some(arr) = root.pointer("/model/merges").and_then(Value::as_array) {
            for (rank, entry) in arr.iter().enumerate() {
                let pair = if let Some(s) = entry.as_str() {
                    s.split_once(' ').map(|(a, b)| (a.to_owned(), b.to_owned()))
                } else if let Some(parts) = entry.as_array()
                    && parts.len() == 2
                {
                    parts[0].as_str().zip(parts[1].as_str()).map(|(a, b)| (a.to_owned(), b.to_owned()))
                } else {
                    None
                };
                if let Some(pair) = pair {
                    merges.insert(pair, rank);
                }
            }
        }

        let (byte_to_char, char_to_byte) = gpt2_byte_tables();
        Ok(Self { vocab, id_to_piece, special_ids, added_tokens, merges, byte_to_char, char_to_byte })
    }

    fn bpe_encode_chunk(&self, chunk: &str, out: &mut Vec<i32>) {
        if chunk.is_empty() {
            return;
        }
        let mut word: Vec<String> =
            chunk.as_bytes().iter().map(|&b| self.byte_to_char[b as usize].to_string()).collect();
        while word.len() > 1 {
            let mut best: Option<(usize, usize)> = None;
            for i in 0..word.len() - 1 {
                if let Some(&rank) = self.merges.get(&(word[i].clone(), word[i + 1].clone()))
                    && best.is_none_or(|(best_rank, _)| rank < best_rank)
                {
                    best = Some((rank, i));
                }
            }
            let Some((_, idx)) = best else { break };
            let merged = format!("{}{}", word[idx], word[idx + 1]);
            word[idx] = merged;
            word.remove(idx + 1);
        }
        for piece in word {
            if let Some(&id) = self.vocab.get(&piece) {
                out.push(id);
            }
        }
    }
}

impl QwenTokenizer for BpeJsonTokenizer {
    fn encode(&self, text: &str) -> Vec<i32> {
        let mut out = Vec::new();
        let mut pos = 0;
        while pos < text.len() {
            let tail = &text[pos..];
            if let Some((tok, id)) = self.added_tokens.iter().find(|(t, _)| tail.starts_with(t.as_str())) {
                out.push(*id);
                pos += tok.len();
                continue;
            }
            let next_special =
                self.added_tokens.iter().filter_map(|(t, _)| tail.find(t.as_str())).min().unwrap_or(tail.len());
            let segment = &tail[..next_special];
            for piece in gpt2_pretokenize(segment) {
                self.bpe_encode_chunk(piece, &mut out);
            }
            pos += next_special;
        }
        out
    }

    fn decode(&self, ids: &[i32]) -> String {
        let mut bytes = Vec::new();
        for &id in ids {
            if self.special_ids.contains(&id) {
                continue;
            }
            let Some(piece) = self.id_to_piece.get(&id) else { continue };
            for ch in piece.chars() {
                if let Some(&b) = self.char_to_byte.get(&ch) {
                    bytes.push(b);
                } else {
                    let mut buf = [0u8; 4];
                    bytes.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                }
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }
}

fn gpt2_byte_tables() -> ([char; 256], HashMap<char, u8>) {
    let mut bs: Vec<u8> = Vec::with_capacity(256);
    bs.extend(b'!'..=b'~');
    bs.extend(0xA1_u8..=0xAC_u8);
    bs.extend(0xAE_u8..=0xFF_u8);
    let mut cs: Vec<u32> = bs.iter().map(|&b| u32::from(b)).collect();
    let mut extra = 0u32;
    for b in 0u8..=255 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + extra);
            extra += 1;
        }
    }
    let mut b2c = ['\0'; 256];
    let mut c2b = HashMap::with_capacity(256);
    for (&b, &c) in bs.iter().zip(&cs) {
        let ch = char::from_u32(c).unwrap_or('\u{FFFD}');
        b2c[b as usize] = ch;
        c2b.insert(ch, b);
    }
    (b2c, c2b)
}

/// Splits text along GPT-2 / Qwen pre-tokenization boundaries (contractions, optional leading space + letters/digits/punct, whitespace runs).
fn gpt2_pretokenize(text: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut i = 0;
    let bytes = text.as_bytes();
    while i < text.len() {
        let rest = &text[i..];
        // English contractions (`'s`, `'t`, `'re`, `'ve`, `'m`, `'ll`, `'d`, case-insensitive).
        if let Some(len) = match_contraction(rest) {
            out.push(&rest[..len]);
            i += len;
            continue;
        }
        let mut chars = rest.char_indices().peekable();
        let (_, first) = chars.next().unwrap();

        // Optional single ASCII space followed by letters, digits, or punctuation.
        if first == ' '
            && let Some(&(next_off, next_ch)) = chars.peek()
            && !next_ch.is_whitespace()
        {
            let mut end = next_off + next_ch.len_utf8();
            if next_ch.is_alphabetic() {
                chars.next();
                while let Some(&(off, ch)) = chars.peek() {
                    if ch.is_alphabetic() {
                        end = off + ch.len_utf8();
                        chars.next();
                    } else {
                        break;
                    }
                }
            } else if next_ch.is_numeric() {
                chars.next();
                while let Some(&(off, ch)) = chars.peek() {
                    if ch.is_numeric() {
                        end = off + ch.len_utf8();
                        chars.next();
                    } else {
                        break;
                    }
                }
            } else {
                chars.next();
                while let Some(&(off, ch)) = chars.peek() {
                    if !ch.is_whitespace() && !ch.is_alphanumeric() {
                        end = off + ch.len_utf8();
                        chars.next();
                    } else {
                        break;
                    }
                }
            }
            out.push(&rest[..end]);
            i += end;
            continue;
        }

        if first.is_alphabetic() {
            let mut end = first.len_utf8();
            while let Some(&(off, ch)) = chars.peek() {
                if ch.is_alphabetic() {
                    end = off + ch.len_utf8();
                    chars.next();
                } else {
                    break;
                }
            }
            out.push(&rest[..end]);
            i += end;
        } else if first.is_numeric() {
            let mut end = first.len_utf8();
            while let Some(&(off, ch)) = chars.peek() {
                if ch.is_numeric() {
                    end = off + ch.len_utf8();
                    chars.next();
                } else {
                    break;
                }
            }
            out.push(&rest[..end]);
            i += end;
        } else if first == '\r' || first == '\n' {
            let mut end = first.len_utf8();
            while let Some(&(off, ch)) = chars.peek() {
                if ch == '\r' || ch == '\n' {
                    end = off + ch.len_utf8();
                    chars.next();
                } else {
                    break;
                }
            }
            out.push(&rest[..end]);
            i += end;
        } else if first.is_whitespace() {
            // Keep trailing space with the next non-whitespace word when multiple spaces precede a word.
            let mut end = first.len_utf8();
            let mut last_space_start = 0usize;
            while let Some(&(off, ch)) = chars.peek() {
                if ch.is_whitespace() && ch != '\r' && ch != '\n' {
                    last_space_start = off;
                    end = off + ch.len_utf8();
                    chars.next();
                } else {
                    break;
                }
            }
            if end > first.len_utf8() && i + end < bytes.len() && !rest[end..].starts_with(['\r', '\n']) {
                end = last_space_start;
            }
            out.push(&rest[..end]);
            i += end;
        } else {
            let mut end = first.len_utf8();
            while let Some(&(off, ch)) = chars.peek() {
                if !ch.is_whitespace() && !ch.is_alphanumeric() && ch != '\'' {
                    end = off + ch.len_utf8();
                    chars.next();
                } else {
                    break;
                }
            }
            out.push(&rest[..end]);
            i += end;
        }
    }
    out
}

fn match_contraction(rest: &str) -> Option<usize> {
    if !rest.starts_with('\'') {
        return None;
    }
    let tail = &rest[1..];
    for suffix in ["re", "ve", "ll", "s", "t", "m", "d"] {
        if tail.len() >= suffix.len() && tail[..suffix.len()].eq_ignore_ascii_case(suffix) {
            return Some(1 + suffix.len());
        }
    }
    None
}

/// Validates diarizer subsampling factor and embedder projection shape, returning `(embed_cols, feature_size)`.
fn validate_diarizer_embedder(
    factor: usize,
    embed_shape: &[usize],
    embedder_len: usize,
) -> std::result::Result<(usize, usize), String> {
    if factor == 0 {
        return Err("diarizer subsampling_factor must be greater than zero".to_owned());
    }
    if embed_shape.len() < 2 {
        return Err("diarizer embedder projection weight must be 2D".to_owned());
    }
    let rows = embed_shape[0];
    let embed_cols = embed_shape[1];
    if rows < HIDDEN || embed_cols == 0 || !embed_cols.is_multiple_of(factor) {
        return Err(format!(
            "diarizer embedder shape {embed_shape:?} is incompatible with hidden={HIDDEN} and factor={factor}"
        ));
    }
    let needed =
        HIDDEN.checked_mul(embed_cols).ok_or_else(|| "diarizer embedder weight dimensions overflow".to_owned())?;
    if embedder_len < needed {
        return Err(format!(
            "diarizer embedder weight truncated: expected at least {needed} floats, got {embedder_len}"
        ));
    }
    Ok((embed_cols, embed_cols / factor))
}

/// Checked embedder projection and logits slice for one diarizer step (never panics on malformed weights/output).
fn embed_diarizer_frames(
    features: &[f32],
    num_frames: usize,
    factor: usize,
    feature_size: usize,
    embedder: &[f32],
) -> skryb_listen::Result<(Vec<f32>, usize)> {
    let required_features = num_frames
        .checked_mul(feature_size)
        .ok_or_else(|| ListenError::Diarization("diarizer feature size overflow".into()))?;
    if features.len() < required_features {
        return Err(ListenError::Diarization(format!(
            "diarizer features shorter than expected: got {}, need {required_features}",
            features.len()
        )));
    }
    let groups = num_frames.div_ceil(factor);
    let stacked_cols = factor
        .checked_mul(feature_size)
        .ok_or_else(|| ListenError::Diarization("diarizer stacked column overflow".into()))?;
    let required_embedder = HIDDEN
        .checked_mul(stacked_cols)
        .ok_or_else(|| ListenError::Diarization("diarizer embedder overflow".into()))?;
    if embedder.len() < required_embedder {
        return Err(ListenError::Diarization(format!(
            "diarizer embedder truncated: got {}, need {required_embedder}",
            embedder.len()
        )));
    }
    let mut stacked = vec![0.0f32; groups * stacked_cols];
    stacked[..required_features].copy_from_slice(&features[..required_features]);

    let mut embeds = vec![0.0f32; groups * HIDDEN];
    for g in 0..groups {
        let x = &stacked[g * stacked_cols..(g + 1) * stacked_cols];
        let dst = &mut embeds[g * HIDDEN..(g + 1) * HIDDEN];
        for (row_idx, out_val) in dst.iter_mut().enumerate() {
            let w = &embedder[row_idx * stacked_cols..(row_idx + 1) * stacked_cols];
            *out_val = x.iter().zip(w.iter()).map(|(&a, &b)| a * b).sum();
        }
    }
    Ok((embeds, groups))
}

fn slice_diarizer_logits(
    logits: &[f32],
    num_cached_rows: usize,
    num_chunk_frames: usize,
    num_frames: usize,
    factor: usize,
) -> skryb_listen::Result<Vec<f32>> {
    let start_frame = num_cached_rows
        .checked_mul(factor)
        .ok_or_else(|| ListenError::Diarization("diarizer frame offset overflow".into()))?;
    let take_frames = num_chunk_frames
        .checked_mul(factor)
        .ok_or_else(|| ListenError::Diarization("diarizer frame count overflow".into()))?
        .min(num_frames);
    let start = start_frame
        .checked_mul(SPEAKERS)
        .ok_or_else(|| ListenError::Diarization("diarizer logit start overflow".into()))?;
    let end = start_frame
        .checked_add(take_frames)
        .and_then(|f| f.checked_mul(SPEAKERS))
        .ok_or_else(|| ListenError::Diarization("diarizer logit end overflow".into()))?;
    logits.get(start..end).map(|s| s.to_vec()).ok_or_else(|| {
        ListenError::Diarization(format!(
            "diarizer returned too few logits: got {}, needed slice {start}..{end}",
            logits.len()
        ))
    })
}

/// Opens the Nemotron-3 Diarizer on Intel NPU via OpenVINO (288/544 frame buckets) wrapped as a `Labeller`.
pub fn open_openvino_diarizer(
    models_dir: &Path,
    snapshot: &Path,
    finished: bool,
) -> std::result::Result<Box<dyn Labeller>, String> {
    let runtime = open_runtime(models_dir).map_err(|e| e.message)?;
    let (ov_cfg, graph_paths) = ensure_diarizer_graphs(snapshot).map_err(|e| e.to_string())?;
    let export_dir = snapshot.join(DIARIZER_EXPORT_DIR);
    let diarizer = OpenVinoDiarizer::load(
        runtime.as_ref(),
        &export_dir,
        &graph_paths,
        ov_cfg.audio_config.hidden_size,
        ov_cfg.head_config.subsampling_factor,
        ov_cfg.head_config.num_speakers,
    )
    .map_err(|e| e.to_string())?;
    if diarizer.device != "NPU" {
        diarizer.dispose();
        return Err(format!("OpenVINO diarizer compiled on {}, not NPU", diarizer.device));
    }

    let (config, processor) = load_configs(snapshot).map_err(|e| e.to_string())?;
    let weights = snapshot.join("model.safetensors");
    let (header, data_start) = safetensors_header(&weights).map_err(|e| e.to_string())?;
    let (embedder, embed_shape) =
        read_safetensor_f32(&weights, &header, data_start, "model.audio_tower.embedder.projection.weight")
            .map_err(|e| e.to_string())?;
    let factor = config.audio_config.subsampling_factor;
    let (_embed_cols, feature_size) = validate_diarizer_embedder(factor, &embed_shape, embedder.len())?;
    let (silence, _) =
        read_safetensor_f32(&weights, &header, data_start, "silence_embeds").map_err(|e| e.to_string())?;

    let sizes = finished.then_some(OFFLINE_SIZES);
    let cache_cfg = speaker_cache_settings(&config, finished, sizes);
    let mut cache = SpeakerCache::new(&cache_cfg);
    let diarizer = Arc::new(diarizer);
    let diarizer_for_drop = Arc::clone(&diarizer);

    let step_model = move |features: &[f32], num_frames: usize, lookahead: usize| -> skryb_listen::Result<Vec<f32>> {
        let (embeds, groups) = embed_diarizer_frames(features, num_frames, factor, feature_size, &embedder)?;
        let num_chunk_frames = groups.saturating_sub(lookahead);
        if num_chunk_frames < 1 {
            return Err(ListenError::Diarization("a diarizer chunk had no frames to score".into()));
        }
        let (cached, num_cached_rows) = cache.get_embeds();
        let total_rows = num_cached_rows + groups;
        let mut step_input = Vec::with_capacity(total_rows * HIDDEN);
        step_input.extend_from_slice(&cached);
        step_input.extend_from_slice(&embeds);

        let (logits, _) =
            diarizer.forward(&step_input, total_rows).map_err(|e| ListenError::Diarization(e.to_string()))?;
        let out = slice_diarizer_logits(&logits, num_cached_rows, num_chunk_frames, num_frames, factor)?;
        cache.update(&step_input, total_rows, &logits, &silence, num_chunk_frames);
        Ok(out)
    };

    let stream = DiarizerStream::new(&config, &processor, step_model, finished, sizes);
    Ok(Box::new(OpenVinoLabeller { stream: Box::new(stream), diarizer: diarizer_for_drop }))
}

struct OpenVinoLabeller {
    stream: Box<dyn LabellerPush + Send>,
    diarizer: Arc<OpenVinoDiarizer>,
}

trait LabellerPush {
    fn push_audio(&mut self, audio: &[f32], last: bool) -> skryb_listen::Result<Vec<i32>>;
}

impl<F> LabellerPush for DiarizerStream<F>
where
    F: FnMut(&[f32], usize, usize) -> skryb_listen::Result<Vec<f32>>,
{
    fn push_audio(&mut self, audio: &[f32], last: bool) -> skryb_listen::Result<Vec<i32>> {
        self.push(audio, last)
    }
}

impl Labeller for OpenVinoLabeller {
    fn frame_seconds(&self) -> f64 {
        FRAME_SECONDS
    }

    fn push(&mut self, audio: &[f32], last: bool) -> skryb_listen::Result<Vec<i32>> {
        self.stream.push_audio(audio, last)
    }
}

impl Drop for OpenVinoLabeller {
    fn drop(&mut self) {
        self.diarizer.dispose();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn malformed_diarizer_config_weights_and_logits_return_err_instead_of_panicking() {
        assert!(validate_diarizer_embedder(0, &[HIDDEN, 1024], HIDDEN * 1024).is_err());
        assert!(validate_diarizer_embedder(8, &[HIDDEN], HIDDEN * 1024).is_err());
        assert!(validate_diarizer_embedder(8, &[HIDDEN - 1, 1024], HIDDEN * 1024).is_err());
        assert!(validate_diarizer_embedder(8, &[HIDDEN, 1025], HIDDEN * 1025).is_err());
        assert!(validate_diarizer_embedder(8, &[HIDDEN, 1024], 10).is_err());
        assert_eq!(validate_diarizer_embedder(8, &[HIDDEN, 1024], HIDDEN * 1024).unwrap(), (1024, 128));

        // Short features and short embedder return Err cleanly.
        assert!(embed_diarizer_frames(&[0.0; 10], 8, 8, 128, &vec![0.0; HIDDEN * 1024]).is_err());
        assert!(embed_diarizer_frames(&vec![0.0; 8 * 128], 8, 8, 128, &[0.0; 16]).is_err());

        // Short logits slice returns Err instead of panicking.
        assert!(slice_diarizer_logits(&[0.0; 4], 1, 2, 16, 8).is_err());
    }

    #[test]
    fn remapped_weight_source_caches_lookups_and_bpe_pretokenizes_word_boundaries() {
        let mut mem = MemoryWeights::new();
        mem.insert_f32("encoder.pre_encode.out.weight", vec![4, 4], vec![1.0; 16]);
        let remapped = RemappedWeightSource::new(mem);
        assert_eq!(remapped.shape("encoder.pre_encode.out.weight").unwrap(), vec![4, 4]);
        assert!(remapped.shape("nonexistent").is_err());

        assert_eq!(
            gpt2_pretokenize("Hello, world! It's 2026."),
            vec!["Hello", ",", " world", "!", " It", "'s", " 2026", "."]
        );
    }
}
