//! OpenVINO Parakeet Ultra & Phonon 2.5 adapter: staged 512/1024/2048 buckets, CPU stand-in, and fallback.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use crate::devices::{
    CPU, GraphVariant, NPU, SurvivingGuard, called, compared_before, intel_graphics, npu_config, saved_as, shown,
    trusted,
};
use crate::graph::SerializedIr;
use crate::parakeet_graph::{ParakeetEncoderConfig, build_encoder, static_bucket_path};
use crate::runtime::{
    ElementType, OpenVinoRuntime, OvCompiledModel, OvInferRequest, OvModel, PropertyValue, TensorData,
};
use crate::safetensors::WeightSource;
use crate::tdt::TdtDecoderBackend;
use crate::{AudioClip, OpenVinoError, Result, SAMPLE_RATE, Transcript, delete_graph, remove_readonly_dir_all};

pub const BUCKET_FRAMES: [usize; 3] = [512, 1024, 2048];
pub const FIRST_BUCKET_FRAMES: usize = 1024;
pub const NPU_STARTUP_TIMEOUT: Duration = Duration::from_secs(1);
pub const IR_DIRECTORY_NAME: &str = ".openvino";
pub const IR_FILENAME: &str = "parakeet-encoder.xml";
pub const CACHE_DIRECTORY_NAME: &str = "compiled-lengths";
pub const HOP_SAMPLES: usize = SAMPLE_RATE / 100;
const N_MELS: usize = 128;
const PROBE_FRAMES: usize = 101;
const PAUSE_SEARCH_SECONDS: usize = 5;
const PAUSE_WINDOW_SAMPLES: usize = SAMPLE_RATE / 10;
const SHORTEST_SAMPLES: usize = 256;
const STALE_CACHE_DIRECTORIES: &[&str] = &["compiled", "compiled-int8", "compiled-npu"];
const REPLACED_IR_FILENAMES: &[&str] = &["encoder.xml", "encoder-int8.xml"];

/// Whole-graph NPU options (empty extra overrides: keeps int8 weights on NPU).
pub fn whole_compile_way() -> BTreeMap<String, PropertyValue> {
    BTreeMap::new()
}

/// Folded NPUW fallback with dynamic quantization for NPUs that refuse the whole graph.
pub fn folded_compile_way() -> BTreeMap<String, PropertyValue> {
    let mut m = BTreeMap::new();
    m.insert("NPU_USE_NPUW".to_owned(), PropertyValue::from("YES"));
    m.insert("NPUW_FOLD".to_owned(), PropertyValue::from("YES"));
    m.insert("NPUW_DQ".to_owned(), PropertyValue::from("YES"));
    m.insert("NPUW_DQ_FULL".to_owned(), PropertyValue::from("YES"));
    m
}

/// Tokenizer interface decoupled from SentencePiece crate ownership.
pub trait ParakeetTokenizer: Send + Sync {
    fn decode_ids(&self, ids: &[i32]) -> String;
    fn pieces(&self) -> Vec<String>;
}

/// CPU stand-in engine (for Phonon 2.5) that takes dictation while the NPU compiles from scratch.
pub trait StandInEngine: Send + Sync {
    fn load_model(&self) -> Result<()>;
    fn transcribe(&self, clip: &AudioClip) -> Result<Transcript>;
    fn transcribe_timed(&self, _clip: &AudioClip) -> Result<Option<Vec<(String, usize, usize)>>> {
        Ok(None)
    }
    fn set_hotwords(&self, words: &[String]);
    fn dispose(&self);
}

/// Callback constructing the `.xml`/`.bin` IR and returning the decoder backend when first preparing a model.
pub type ParakeetPrepareFn = Box<dyn Fn(&Path) -> Result<(PathBuf, Arc<dyn TdtDecoderBackend>)> + Send + Sync>;

/// Factory creating an optional CPU stand-in engine.
pub type StandInFactory = Box<dyn Fn() -> Option<Arc<dyn StandInEngine>> + Send + Sync>;

/// Cuts `samples` into pieces of at most `longest` samples, choosing the quietest 100 ms in the last 5 s.
pub fn split_at_pauses(samples: &[f32], longest: usize) -> Vec<Vec<f32>> {
    if samples.is_empty() || longest == 0 {
        return Vec::new();
    }
    let mut pieces = Vec::new();
    let mut rest = samples;
    let search = (PAUSE_SEARCH_SECONDS * SAMPLE_RATE).min(longest);
    while rest.len() > longest {
        let search_start = longest - search;
        let tail = &rest[search_start..longest];
        let windows = tail.len() / PAUSE_WINDOW_SAMPLES;
        let cut = if windows == 0 {
            longest
        } else {
            let mut best_win = 0;
            let mut best_energy = f64::INFINITY;
            for w in 0..windows {
                let seg = &tail[w * PAUSE_WINDOW_SAMPLES..(w + 1) * PAUSE_WINDOW_SAMPLES];
                let energy: f64 = seg.iter().map(|&s| (s as f64) * (s as f64)).sum();
                if energy < best_energy {
                    best_energy = energy;
                    best_win = w;
                }
            }
            search_start + (best_win + 1) * PAUSE_WINDOW_SAMPLES
        };
        pieces.push(rest[..cut].to_vec());
        rest = &rest[cut..];
    }
    if !rest.is_empty() {
        pieces.push(rest.to_vec());
    }
    pieces
}

struct BucketSlot {
    compiled: Arc<dyn OvCompiledModel>,
    request: Option<Box<dyn OvInferRequest>>,
    input_buf: Vec<f32>,
    last_frames: usize,
}

/// Parakeet encoder compiled for one device across fixed buckets (512/1024/2048) or any length (key 0).
pub struct CompiledEncoder {
    buckets: BTreeMap<usize, BucketSlot>,
    pub asked: String,
    pub way: BTreeMap<String, PropertyValue>,
    pub device: String,
}

impl CompiledEncoder {
    pub fn new(
        first_bucket: usize,
        compiled: Arc<dyn OvCompiledModel>,
        asked: String,
        way: BTreeMap<String, PropertyValue>,
    ) -> Self {
        let reported = compiled.get_property("EXECUTION_DEVICES").unwrap_or_else(|_| asked.clone());
        let device = shown(&reported);
        let mut buckets = BTreeMap::new();
        buckets.insert(first_bucket, BucketSlot { compiled, request: None, input_buf: Vec::new(), last_frames: 0 });
        Self { buckets, asked, way, device }
    }

    pub fn length_count(&self) -> usize {
        self.buckets.len()
    }

    pub fn longest_samples(&self) -> usize {
        let longest = if self.buckets.contains_key(&0) {
            *BUCKET_FRAMES.iter().max().unwrap()
        } else {
            *self.buckets.keys().max().unwrap_or(&FIRST_BUCKET_FRAMES)
        };
        (longest - 1) * HOP_SAMPLES
    }

    pub fn add(&mut self, frames: usize, compiled: Arc<dyn OvCompiledModel>) {
        self.buckets.insert(frames, BucketSlot { compiled, request: None, input_buf: Vec::new(), last_frames: 0 });
    }

    /// Runs the shortest compiled bucket fitting `frames`, reusing one `InferRequest` and zeroing stale tail frames.
    pub fn encode(&mut self, features: &[f32], frames: usize) -> Result<(Vec<f32>, usize, usize)> {
        let bucket = if self.buckets.contains_key(&0) {
            0
        } else {
            *self.buckets.keys().find(|&&size| size >= frames).ok_or_else(|| {
                OpenVinoError::runtime(format!("{frames} feature frames exceed the longest compiled length"))
            })?
        };
        let target_frames = if bucket == 0 { frames } else { bucket };
        let slot = self.buckets.get_mut(&bucket).unwrap();
        if slot.request.is_none() {
            slot.request = Some(slot.compiled.create_infer_request()?);
            if bucket > 0 {
                slot.input_buf = vec![0.0_f32; N_MELS * target_frames];
                slot.last_frames = 0;
            }
        }
        let req = slot.request.as_mut().unwrap();
        if bucket > 0 {
            for m in 0..N_MELS {
                let dst = &mut slot.input_buf[m * target_frames..(m + 1) * target_frames];
                let src = &features[m * frames..(m + 1) * frames];
                dst[..frames].copy_from_slice(src);
                if slot.last_frames > frames {
                    dst[frames..slot.last_frames].fill(0.0);
                }
            }
            slot.last_frames = frames;
            req.set_input_tensor_by_index(0, &TensorData::from_f32(vec![1, N_MELS, target_frames], &slot.input_buf))?;
        } else {
            req.set_input_tensor_by_index(0, &TensorData::from_f32(vec![1, N_MELS, frames], features))?;
        }
        req.set_input_tensor_by_index(1, &TensorData::from_i64(vec![1], &[frames as i64]))?;
        req.infer()?;

        let out_raw = req.get_output_tensor_by_index(0)?;
        let out_len_t = req.get_output_tensor_by_index(1)?;
        let real_len = out_len_t.to_i64()?.first().copied().unwrap_or(0).max(0) as usize;
        let out_dim = *out_raw.shape.last().unwrap_or(&1);
        let out_vals = out_raw.to_f32()?;
        let keep_elems = (real_len * out_dim).min(out_vals.len());
        Ok((out_vals[..keep_elems].to_vec(), real_len, out_dim))
    }

    pub fn check_all(
        &self,
        runtime: &dyn OpenVinoRuntime,
        model: &dyn OvModel,
        ir_path: &Path,
        cache_dir: &Path,
    ) -> Result<()> {
        for (&frames, slot) in &self.buckets {
            check_compiled(runtime, model, ir_path, cache_dir, &self.asked, frames, slot.compiled.as_ref(), &self.way)?;
        }
        Ok(())
    }
}

struct LiveParakeet {
    encoder: CompiledEncoder,
    decoder: Arc<dyn TdtDecoderBackend>,
    tokenizer: Arc<dyn ParakeetTokenizer>,
}

impl LiveParakeet {
    fn transcribe_samples(&mut self, samples: &[f32]) -> Result<String> {
        if samples.len() <= SHORTEST_SAMPLES {
            return Ok(String::new());
        }
        let (mel, frames) = self.decoder.log_mel(samples)?;
        if frames == 0 {
            return Ok(String::new());
        }
        let (encoded, enc_frames, enc_dim) = self.encoder.encode(&mel, frames)?;
        let ids = self.decoder.decode(&encoded, enc_frames, enc_dim)?;
        Ok(self.tokenizer.decode_ids(&ids).trim().to_owned())
    }

    fn transcribe_samples_timed(
        &mut self,
        samples: &[f32],
        frame_offset: usize,
    ) -> Result<Vec<(String, usize, usize)>> {
        if samples.len() <= SHORTEST_SAMPLES {
            return Ok(Vec::new());
        }
        let (mel, frames) = self.decoder.log_mel(samples)?;
        if frames == 0 {
            return Ok(Vec::new());
        }
        let (encoded, enc_frames, enc_dim) = self.encoder.encode(&mel, frames)?;
        let tokens = self.decoder.decode_timed(&encoded, enc_frames, enc_dim)?;
        let vocab = self.tokenizer.pieces();
        let mut out = Vec::with_capacity(tokens.len());
        for tok in tokens {
            if let Some(piece) = usize::try_from(tok.id).ok().and_then(|idx| vocab.get(idx)) {
                out.push((piece.clone(), tok.start_frame + frame_offset, tok.end_frame + frame_offset));
            }
        }
        Ok(out)
    }
}

struct AdapterState {
    model: Option<LiveParakeet>,
    stand_in: Option<Arc<dyn StandInEngine>>,
    note: Option<String>,
    failure: Option<OpenVinoError>,
    npu_settled: bool,
    stand_in_settled: bool,
    disposed: bool,
    device_failed: bool,
    cpu_ir_path: Option<PathBuf>,
    hotwords: Vec<String>,
}

/// Callback that builds a static per-length Parakeet encoder IR (`ShapeOf`/`Range`-free) for `frames`.
pub type StaticIrBuilder = Arc<dyn Fn(usize) -> Result<SerializedIr> + Send + Sync>;

/// Parakeet Ultra / Phonon 2.5 OpenVINO adapter with staged bucket bring-up and optional CPU stand-in.
pub struct OpenVinoParakeetAdapter {
    export_dir: PathBuf,
    lengths: Vec<usize>,
    startup_timeout: Duration,
    app_version: String,
    adapter_fingerprint: String,
    runtime: Arc<dyn OpenVinoRuntime>,
    tokenizer: Arc<dyn ParakeetTokenizer>,
    prepare: Arc<ParakeetPrepareFn>,
    static_ir_builder: Option<StaticIrBuilder>,
    stand_in_factory: Arc<StandInFactory>,
    state: Arc<(Mutex<AdapterState>, Condvar)>,
    turn: Arc<Mutex<()>>,
    bg_threads: Mutex<Vec<thread::JoinHandle<()>>>,
}

impl OpenVinoParakeetAdapter {
    pub fn new(
        export_dir: PathBuf,
        runtime: Arc<dyn OpenVinoRuntime>,
        tokenizer: Arc<dyn ParakeetTokenizer>,
        prepare: ParakeetPrepareFn,
        stand_in_factory: StandInFactory,
    ) -> Self {
        Self {
            export_dir,
            lengths: BUCKET_FRAMES.to_vec(),
            startup_timeout: NPU_STARTUP_TIMEOUT,
            app_version: "0.42.1".to_owned(),
            adapter_fingerprint: "default".to_owned(),
            runtime,
            tokenizer,
            prepare: Arc::new(prepare),
            static_ir_builder: None,
            stand_in_factory: Arc::new(stand_in_factory),
            state: Arc::new((
                Mutex::new(AdapterState {
                    model: None,
                    stand_in: None,
                    note: None,
                    failure: None,
                    npu_settled: false,
                    stand_in_settled: true,
                    disposed: false,
                    device_failed: false,
                    cpu_ir_path: None,
                    hotwords: Vec::new(),
                }),
                Condvar::new(),
            )),
            turn: Arc::new(Mutex::new(())),
            bg_threads: Mutex::new(Vec::new()),
        }
    }

    pub fn with_lengths(mut self, lengths: Vec<usize>) -> Self {
        self.lengths = lengths;
        self
    }

    pub fn with_startup_timeout(mut self, timeout: Duration) -> Self {
        self.startup_timeout = timeout;
        self
    }

    pub fn with_crash_identity(mut self, app_version: impl Into<String>, fingerprint: impl Into<String>) -> Self {
        self.app_version = app_version.into();
        self.adapter_fingerprint = fingerprint.into();
        self
    }

    /// Specializes each NPU bucket length directly from `weights` via `parakeet_graph::build_encoder(..., Some(frames))`.
    pub fn with_static_bucket_weights(
        mut self,
        weights: Arc<dyn WeightSource + Send + Sync>,
        cfg: ParakeetEncoderConfig,
    ) -> Self {
        self.static_ir_builder = Some(Arc::new(move |frames| build_encoder(weights.as_ref(), cfg, Some(frames))));
        self
    }

    /// Loads the model, returning as soon as either the first NPU bucket or the CPU stand-in is live.
    pub fn load_model(&self) -> Result<()> {
        let ir_exists = self.export_dir.join(IR_FILENAME).is_file();
        if !ir_exists {
            self.start_stand_in(true);
        }
        self.spawn_npu_bring_up();
        self.wait_until(|s| s.model.is_some() || s.stand_in.is_some() || s.npu_settled, Some(self.startup_timeout));
        if !self.is_model_loaded() {
            self.start_stand_in(false);
        }
        self.wait_until(|s| s.model.is_some() || s.stand_in.is_some() || (s.npu_settled && s.stand_in_settled), None);
        let guard = self.state.0.lock().unwrap();
        if guard.model.is_none() && guard.stand_in.is_none() {
            return Err(guard
                .failure
                .clone()
                .unwrap_or_else(|| OpenVinoError::runtime("The model didn't load on your NPU.")));
        }
        Ok(())
    }

    pub fn is_model_loaded(&self) -> bool {
        let g = self.state.0.lock().unwrap();
        g.model.is_some() || g.stand_in.is_some()
    }

    pub fn npu_settled(&self) -> bool {
        self.state.0.lock().unwrap().npu_settled
    }

    pub fn encoder_device(&self) -> Option<String> {
        let g = self.state.0.lock().unwrap();
        if g.stand_in.is_some() {
            return Some(CPU.to_owned());
        }
        g.model.as_ref().map(|m| m.encoder.device.clone())
    }

    pub fn lengths_up(&self) -> usize {
        let g = self.state.0.lock().unwrap();
        if g.stand_in.is_some() {
            return 0;
        }
        g.model.as_ref().map_or(0, |m| m.encoder.length_count())
    }

    pub fn device_note(&self) -> Option<String> {
        let g = self.state.0.lock().unwrap();
        if g.stand_in.is_some() {
            return Some(g.note.clone().unwrap_or_else(|| {
                "Getting your NPU ready for the first time. Your processor is doing the work until then.".to_owned()
            }));
        }
        g.note.clone()
    }

    pub fn set_hotwords(&self, words: &[String]) {
        let _turn = self.turn.lock().unwrap();
        let mut g = self.state.0.lock().unwrap();
        g.hotwords = words.to_vec();
        if let Some(ref stand_in) = g.stand_in {
            stand_in.set_hotwords(words);
        } else if let Some(ref model) = g.model {
            let pieces = model.tokenizer.pieces();
            let _ = model.decoder.set_hotwords(words, &pieces);
        }
    }

    pub fn transcribe(&self, clip: &AudioClip) -> Result<Transcript> {
        let _turn = self.turn.lock().unwrap();
        let started = Instant::now();
        let stand_in = self.state.0.lock().unwrap().stand_in.clone();
        if let Some(si) = stand_in {
            return si.transcribe(clip);
        }

        let text = {
            let mut g = self.state.0.lock().unwrap();
            let ir_path_opt = g.cpu_ir_path.clone();
            let first_try = {
                let live = g
                    .model
                    .as_mut()
                    .ok_or_else(|| OpenVinoError::runtime("The model isn't loaded. Pick one on the Model page."))?;
                let dev = live.encoder.device.clone();
                transcribe_live(live, &clip.samples).map_err(|err| (err, dev))
            };
            match first_try {
                Ok(t) => t,
                Err((err, prev_device)) if err.is_device_error() && prev_device != CPU => {
                    let ir_path = ir_path_opt.ok_or_else(|| err.clone())?;
                    let cache_dir = ir_path.parent().unwrap_or(&self.export_dir).join(CACHE_DIRECTORY_NAME);
                    let base_model = self.runtime.read_model(&ir_path)?;
                    let cpu_compiled = compile_length(
                        self.runtime.as_ref(),
                        base_model.as_ref(),
                        &ir_path,
                        &cache_dir,
                        CPU,
                        0,
                        &whole_compile_way(),
                        true,
                        &self.app_version,
                        &self.adapter_fingerprint,
                    )?;
                    g.device_failed = true;
                    g.note = Some(format!(
                        "Your {} stopped working, so your processor took over. {}",
                        called(&prev_device),
                        err.in_words()
                    ));
                    let live = g.model.as_mut().unwrap();
                    live.encoder = CompiledEncoder::new(0, cpu_compiled, CPU.to_owned(), whole_compile_way());
                    transcribe_live(live, &clip.samples)?
                }
                Err((err, _)) => return Err(err),
            }
        };

        Ok(Transcript {
            text,
            language: "en".to_owned(),
            language_probability: 0.0,
            transcription_seconds: started.elapsed().as_secs_f64(),
        })
    }

    /// Transcribes `clip` returning `(piece, start_frame, end_frame)` using real TDT token times.
    pub fn transcribe_timed(&self, clip: &AudioClip) -> Result<Option<Vec<(String, usize, usize)>>> {
        if clip.sample_rate != SAMPLE_RATE {
            return Err(OpenVinoError::runtime(format!(
                "Parakeet needs {SAMPLE_RATE} Hz audio, got {}",
                clip.sample_rate
            )));
        }
        let _turn = self.turn.lock().unwrap();
        let mut g = self.state.0.lock().unwrap();
        if let Some(live) = g.model.as_mut() {
            let pieces = split_at_pauses(&clip.samples, live.encoder.longest_samples());
            let mut timed = Vec::new();
            let mut sample_offset = 0usize;
            for piece in pieces {
                let frame_offset = sample_offset / 1280;
                timed.extend(live.transcribe_samples_timed(&piece, frame_offset)?);
                sample_offset += piece.len();
            }
            return Ok(Some(timed));
        }
        if let Some(stand_in) = g.stand_in.clone() {
            drop(g);
            return stand_in.transcribe_timed(clip);
        }
        Err(OpenVinoError::runtime("The model isn't loaded. Pick one on the Model page."))
    }

    pub fn dispose(&self) {
        let stand_in = {
            let _turn = self.turn.lock().unwrap();
            let mut g = self.state.0.lock().unwrap();
            g.disposed = true;
            g.model = None;
            g.cpu_ir_path = None;
            g.stand_in.take()
        };
        self.state.1.notify_all();
        if let Some(si) = stand_in {
            si.dispose();
        }
        let handles: Vec<_> = self.bg_threads.lock().unwrap().drain(..).collect();
        for h in handles {
            let _ = h.join();
        }
    }

    fn wait_until<F>(&self, pred: F, timeout: Option<Duration>)
    where
        F: Fn(&AdapterState) -> bool,
    {
        let (lock, cv) = &*self.state;
        let mut g = lock.lock().unwrap();
        match timeout {
            Some(limit) => {
                let deadline = Instant::now() + limit;
                while !pred(&g) {
                    let Some(rem) = deadline.checked_duration_since(Instant::now()) else {
                        break;
                    };
                    let (ng, res) = cv.wait_timeout(g, rem).unwrap();
                    g = ng;
                    if res.timed_out() {
                        break;
                    }
                }
            }
            None => {
                while !pred(&g) {
                    g = cv.wait(g).unwrap();
                }
            }
        }
    }

    fn start_stand_in(&self, wait: bool) {
        {
            let mut g = self.state.0.lock().unwrap();
            g.stand_in_settled = false;
        }
        let state = Arc::clone(&self.state);
        let turn = Arc::clone(&self.turn);
        let factory = Arc::clone(&self.stand_in_factory);
        let run = move || {
            if let Some(engine) = (factory)()
                && engine.load_model().is_ok()
            {
                let _t = turn.lock().unwrap();
                let mut g = state.0.lock().unwrap();
                if g.model.is_none() && g.stand_in.is_none() && !g.disposed {
                    if !g.hotwords.is_empty() {
                        engine.set_hotwords(&g.hotwords);
                    }
                    g.stand_in = Some(engine);
                } else {
                    drop(g);
                    engine.dispose();
                }
            }
            state.0.lock().unwrap().stand_in_settled = true;
            state.1.notify_all();
        };
        if wait {
            run();
        } else if let Ok(h) = thread::Builder::new().name("cpu-stand-in".into()).spawn(run) {
            self.bg_threads.lock().unwrap().push(h);
        }
    }

    fn spawn_npu_bring_up(&self) {
        let export_dir = self.export_dir.clone();
        let lengths = self.lengths.clone();
        let runtime = Arc::clone(&self.runtime);
        let tokenizer = Arc::clone(&self.tokenizer);
        let prepare = Arc::clone(&self.prepare);
        let static_ir_builder = self.static_ir_builder.clone();
        let state = Arc::clone(&self.state);
        let turn = Arc::clone(&self.turn);
        let app_version = self.app_version.clone();
        let fingerprint = self.adapter_fingerprint.clone();

        if let Ok(h) = thread::Builder::new().name("npu-bring-up".into()).spawn(move || {
            let outcome = bring_up_in_stages(
                &export_dir,
                &lengths,
                runtime.as_ref(),
                Arc::clone(&tokenizer),
                prepare.as_ref(),
                static_ir_builder.as_ref(),
                &state,
                &turn,
                &app_version,
                &fingerprint,
            );
            if let Err(err) = outcome {
                let mut g = state.0.lock().unwrap();
                let words = err.in_words();
                g.failure = Some(err);
                if g.model.is_none() || g.stand_in.is_some() {
                    g.note = Some(format!("The model didn't load on your NPU, so your processor took over. {words}"));
                }
            }
            state.0.lock().unwrap().npu_settled = true;
            state.1.notify_all();
        }) {
            self.bg_threads.lock().unwrap().push(h);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn bring_up_in_stages(
    export_dir: &Path,
    lengths: &[usize],
    runtime: &dyn OpenVinoRuntime,
    tokenizer: Arc<dyn ParakeetTokenizer>,
    prepare: &ParakeetPrepareFn,
    static_ir_builder: Option<&StaticIrBuilder>,
    state: &Arc<(Mutex<AdapterState>, Condvar)>,
    turn: &Arc<Mutex<()>>,
    app_version: &str,
    fingerprint: &str,
) -> Result<()> {
    let (ir_path, decoder) = prepare(export_dir)?;
    let cache_dir = ir_path.parent().unwrap_or(export_dir).join(CACHE_DIRECTORY_NAME);
    let model = runtime.read_model(&ir_path)?;
    state.0.lock().unwrap().cpu_ir_path = Some(ir_path.clone());

    let npu_available = runtime.available_devices().unwrap_or_default().iter().any(|d| d == NPU);
    let tries = compile_tries(runtime, &ir_path, &cache_dir, npu_available);
    let first_bucket = if lengths.contains(&FIRST_BUCKET_FRAMES) { FIRST_BUCKET_FRAMES } else { lengths[0] };

    let mut chosen: Option<CompiledEncoder> = None;
    let mut last_refusal: Option<(String, OpenVinoError)> = None;
    for (device, way) in tries {
        match compile_length_with_static(
            runtime,
            model.as_ref(),
            &ir_path,
            &cache_dir,
            &device,
            first_bucket,
            &way,
            false,
            app_version,
            fingerprint,
            static_ir_builder,
        ) {
            Ok(compiled) => {
                chosen = Some(CompiledEncoder::new(first_bucket, compiled, device, way));
                break;
            }
            Err(err) => {
                log::warn!("Device {device} could not run Parakeet encoder: {err}");
                last_refusal = Some((device, err));
            }
        }
    }

    let mut encoder = match chosen {
        Some(enc) => enc,
        None => {
            if let Some((dev, err)) = last_refusal {
                state.0.lock().unwrap().note = Some(format!(
                    "Your {} couldn't run the model, so your processor took over. {}",
                    called(&dev),
                    err.in_words()
                ));
            } else {
                state.0.lock().unwrap().note =
                    Some("Skryb couldn't use an NPU, so your processor is doing the work.".to_owned());
            }
            let cpu_compiled = compile_length(
                runtime,
                model.as_ref(),
                &ir_path,
                &cache_dir,
                CPU,
                0,
                &whole_compile_way(),
                true,
                app_version,
                fingerprint,
            )?;
            CompiledEncoder::new(0, cpu_compiled, CPU.to_owned(), whole_compile_way())
        }
    };

    let fixed_lengths = encoder.device != CPU;
    let remaining: Vec<usize> = lengths.iter().copied().filter(|&f| f != first_bucket).collect();
    let has_stand_in = state.0.lock().unwrap().stand_in.is_some();

    if !fixed_lengths {
        go_live(state, turn, LiveParakeet { encoder, decoder, tokenizer }, true);
        cleanup_stale_files(export_dir);
        return Ok(());
    }

    // If no stand-in is active, verify first bucket and go live immediately, then add remaining buckets.
    if !has_stand_in {
        if let Err(err) = encoder.check_all(runtime, model.as_ref(), &ir_path, &cache_dir) {
            state.0.lock().unwrap().note = Some(format!(
                "Your {} couldn't run the model, so your processor took over. {}",
                called(&encoder.asked),
                err.in_words()
            ));
            let cpu_compiled = compile_length(
                runtime,
                model.as_ref(),
                &ir_path,
                &cache_dir,
                CPU,
                0,
                &whole_compile_way(),
                true,
                app_version,
                fingerprint,
            )?;
            let cpu_enc = CompiledEncoder::new(0, cpu_compiled, CPU.to_owned(), whole_compile_way());
            go_live(state, turn, LiveParakeet { encoder: cpu_enc, decoder, tokenizer }, true);
            cleanup_stale_files(export_dir);
            return Ok(());
        }
        let asked = encoder.asked.clone();
        let way = encoder.way.clone();
        go_live(state, turn, LiveParakeet { encoder, decoder, tokenizer }, false);

        for frames in remaining {
            if state.0.lock().unwrap().disposed {
                return Ok(());
            }
            if let Ok(compiled) = compile_length_with_static(
                runtime,
                model.as_ref(),
                &ir_path,
                &cache_dir,
                &asked,
                frames,
                &way,
                true,
                app_version,
                fingerprint,
                static_ir_builder,
            ) {
                let _t = turn.lock().unwrap();
                let mut g = state.0.lock().unwrap();
                if !g.disposed
                    && !g.device_failed
                    && let Some(ref mut live) = g.model
                {
                    live.encoder.add(frames, compiled);
                }
            }
        }
    } else {
        // Stand-in is serving dictation: compile and verify all lengths before taking over cleanly.
        if let Err(err) = encoder.check_all(runtime, model.as_ref(), &ir_path, &cache_dir) {
            state.0.lock().unwrap().note = Some(format!(
                "Your {} couldn't run the model, so your processor took over. {}",
                called(&encoder.asked),
                err.in_words()
            ));
            let cpu_compiled = compile_length(
                runtime,
                model.as_ref(),
                &ir_path,
                &cache_dir,
                CPU,
                0,
                &whole_compile_way(),
                true,
                app_version,
                fingerprint,
            )?;
            encoder = CompiledEncoder::new(0, cpu_compiled, CPU.to_owned(), whole_compile_way());
        } else {
            for frames in remaining {
                if state.0.lock().unwrap().disposed {
                    return Ok(());
                }
                if let Ok(compiled) = compile_length_with_static(
                    runtime,
                    model.as_ref(),
                    &ir_path,
                    &cache_dir,
                    &encoder.asked,
                    frames,
                    &encoder.way,
                    true,
                    app_version,
                    fingerprint,
                    static_ir_builder,
                ) {
                    encoder.add(frames, compiled);
                }
            }
        }
        go_live(state, turn, LiveParakeet { encoder, decoder, tokenizer }, true);
    }

    cleanup_stale_files(export_dir);
    Ok(())
}

fn go_live(state: &Arc<(Mutex<AdapterState>, Condvar)>, turn: &Arc<Mutex<()>>, live: LiveParakeet, every_length: bool) {
    let old_stand_in = {
        let _t = turn.lock().unwrap();
        let mut g = state.0.lock().unwrap();
        if g.disposed || (g.stand_in.is_some() && !every_length) {
            return;
        }
        if g.device_failed && live.encoder.device != CPU {
            return;
        }
        if !g.hotwords.is_empty() {
            let pieces = live.tokenizer.pieces();
            let _ = live.decoder.set_hotwords(&g.hotwords, &pieces);
        }
        g.model = Some(live);
        g.stand_in.take()
    };
    state.1.notify_all();
    if let Some(si) = old_stand_in {
        si.dispose();
    }
}

fn transcribe_live(live: &mut LiveParakeet, samples: &[f32]) -> Result<String> {
    let pieces = split_at_pauses(samples, live.encoder.longest_samples());
    let mut parts = Vec::with_capacity(pieces.len());
    for piece in pieces {
        let text = live.transcribe_samples(&piece)?;
        if !text.is_empty() {
            parts.push(text);
        }
    }
    Ok(parts.join(" "))
}

fn compile_tries(
    runtime: &dyn OpenVinoRuntime,
    ir_path: &Path,
    cache_dir: &Path,
    npu_available: bool,
) -> Vec<(String, BTreeMap<String, PropertyValue>)> {
    let mut tries = Vec::new();
    if npu_available {
        let whole = whole_compile_way();
        let folded = folded_compile_way();
        let folded_settled = options_for(ir_path, cache_dir, NPU, FIRST_BUCKET_FRAMES, &folded)
            .map(|(_, p)| compared_before(&p))
            .unwrap_or(false);
        let whole_settled = options_for(ir_path, cache_dir, NPU, FIRST_BUCKET_FRAMES, &whole)
            .map(|(_, p)| compared_before(&p))
            .unwrap_or(false);
        if folded_settled && !whole_settled {
            tries.push((NPU.to_owned(), folded));
            tries.push((NPU.to_owned(), whole));
        } else {
            tries.push((NPU.to_owned(), whole));
            tries.push((NPU.to_owned(), folded));
        }
    }
    let (cards, built_in) = intel_graphics(runtime);
    for dev in cards.into_iter().chain(built_in) {
        tries.push((dev, whole_compile_way()));
    }
    tries
}

fn options_for(
    ir_path: &Path,
    cache_dir: &Path,
    device: &str,
    frames: usize,
    way: &BTreeMap<String, PropertyValue>,
) -> Result<(BTreeMap<String, PropertyValue>, PathBuf)> {
    let mut cfg = BTreeMap::new();
    cfg.insert("PERFORMANCE_HINT".to_owned(), PropertyValue::from("LATENCY"));
    if device == NPU {
        cfg.extend(npu_config());
    }
    cfg.extend(way.clone());
    saved_as(cache_dir, ir_path, device, &cfg, &GraphVariant::Int(frames as i64))
}

#[allow(clippy::too_many_arguments)]
pub fn compile_length(
    runtime: &dyn OpenVinoRuntime,
    model: &dyn OvModel,
    ir_path: &Path,
    cache_dir: &Path,
    device: &str,
    frames: usize,
    way: &BTreeMap<String, PropertyValue>,
    check: bool,
    app_version: &str,
    fingerprint: &str,
) -> Result<Arc<dyn OvCompiledModel>> {
    compile_length_with_static(
        runtime,
        model,
        ir_path,
        cache_dir,
        device,
        frames,
        way,
        check,
        app_version,
        fingerprint,
        None,
    )
}

/// Compiles Parakeet's encoder for `frames`, using a static `ShapeOf`/`Range`-free IR when available.
#[allow(clippy::too_many_arguments)]
pub fn compile_length_with_static(
    runtime: &dyn OpenVinoRuntime,
    model: &dyn OvModel,
    ir_path: &Path,
    cache_dir: &Path,
    device: &str,
    frames: usize,
    way: &BTreeMap<String, PropertyValue>,
    check: bool,
    app_version: &str,
    fingerprint: &str,
    static_builder: Option<&StaticIrBuilder>,
) -> Result<Arc<dyn OvCompiledModel>> {
    let (options, saved) = options_for(ir_path, cache_dir, device, frames, way)?;
    let _guard = SurvivingGuard::enter(device, &saved, app_version, fingerprint)?;
    let target_model: Box<dyn OvModel> = if frames > 0 {
        if let Some(builder) = static_builder {
            let static_ir = builder(frames)?;
            runtime.read_model_from_memory(&static_ir.xml, &static_ir.bin)?
        } else {
            let bucket_file = static_bucket_path(ir_path, frames);
            if bucket_file.is_file() {
                runtime.read_model(&bucket_file)?
            } else {
                let mut cloned = model.clone_model()?;
                let mut shapes = BTreeMap::new();
                shapes.insert("features".to_owned(), vec![1, N_MELS as i64, frames as i64]);
                shapes.insert("length".to_owned(), vec![1]);
                cloned.reshape(&shapes)?;
                cloned
            }
        }
    } else {
        model.clone_model()?
    };
    let compiled = runtime.compile_model(target_model.as_ref(), device, &options)?;
    if check || !compared_before(&saved) {
        check_compiled(runtime, model, ir_path, cache_dir, device, frames, compiled.as_ref(), way)?;
    }
    Ok(compiled)
}

#[allow(clippy::too_many_arguments)]
fn check_compiled(
    runtime: &dyn OpenVinoRuntime,
    model: &dyn OvModel,
    ir_path: &Path,
    cache_dir: &Path,
    device: &str,
    frames: usize,
    compiled: &dyn OvCompiledModel,
    way: &BTreeMap<String, PropertyValue>,
) -> Result<()> {
    let probe = if frames > 0 { frames } else { PROBE_FRAMES };
    let mut req = compiled.create_infer_request()?;
    req.set_input_tensor_by_index(0, &TensorData::zeros(ElementType::F32, vec![1, N_MELS, probe]))?;
    req.set_input_tensor_by_index(1, &TensorData::from_i64(vec![1], &[probe as i64]))?;
    req.infer()?;
    let warm = req.get_output_tensor_by_index(0)?.to_f32()?;
    if !warm.iter().all(|v| v.is_finite()) {
        return Err(OpenVinoError::runtime(format!("the encoder gave non-finite values on {device}")));
    }
    if device == CPU {
        return Ok(());
    }
    let (_, saved) = options_for(ir_path, cache_dir, device, frames, way)?;
    let ok = trusted(
        &saved,
        || encoded_noise(compiled, probe),
        || {
            let mut cpu_cfg = BTreeMap::new();
            cpu_cfg.insert("PERFORMANCE_HINT".to_owned(), PropertyValue::from("LATENCY"));
            let cpu = runtime.compile_model(model, CPU, &cpu_cfg)?;
            encoded_noise(cpu.as_ref(), probe)
        },
    )?;
    if !ok {
        return Err(OpenVinoError::runtime("Its results were wrong."));
    }
    Ok(())
}

fn encoded_noise(compiled: &dyn OvCompiledModel, frames: usize) -> Result<(Vec<f32>, Vec<usize>)> {
    let real = frames * 3 / 4;
    let mut noise = vec![0.0_f32; N_MELS * frames];
    let mut seed: u64 = 0x9E37_79B9_7F4A_7C15;
    for m in 0..N_MELS {
        for t in 0..real {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let val = ((seed >> 33) as f32 / (u32::MAX as f32)) * 2.0 - 1.0;
            noise[m * frames + t] = val;
        }
    }
    let mut req = compiled.create_infer_request()?;
    req.set_input_tensor_by_index(0, &TensorData::from_f32(vec![1, N_MELS, frames], &noise))?;
    req.set_input_tensor_by_index(1, &TensorData::from_i64(vec![1], &[real as i64]))?;
    req.infer()?;
    let out = req.get_output_tensor_by_index(0)?;
    let out_len = req.get_output_tensor_by_index(1)?.to_i64()?.first().copied().unwrap_or(0).max(0) as usize;
    let width = *out.shape.last().unwrap_or(&1);
    let vals = out.to_f32()?;
    let keep = (out_len * width).min(vals.len());
    Ok((vals[..keep].to_vec(), vec![out_len, width]))
}

/// Removes stale cache directories, replaced IR graphs, and `.partial.` leftovers in `export_dir`.
pub fn cleanup_stale_files(export_dir: &Path) {
    for stale in STALE_CACHE_DIRECTORIES {
        let _ = remove_readonly_dir_all(&export_dir.join(stale));
    }
    for replaced in REPLACED_IR_FILENAMES {
        delete_graph(&export_dir.join(replaced));
    }
    if let Ok(entries) = fs::read_dir(export_dir) {
        for entry in entries.flatten() {
            let name = entry.file_name().to_string_lossy().into_owned();
            if name.contains(".partial.") {
                let _ = fs::remove_file(entry.path());
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime::OvTensor;
    use std::any::Any;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    struct FakeParakeetModel {
        frames: usize,
    }

    impl OvModel for FakeParakeetModel {
        fn friendly_name(&self) -> String {
            "parakeet-encoder".into()
        }
        fn clone_model(&self) -> Result<Box<dyn OvModel>> {
            Ok(Box::new(Self { frames: self.frames }))
        }
        fn reshape(&mut self, shapes: &BTreeMap<String, Vec<i64>>) -> Result<()> {
            if let Some(dims) = shapes.get("features")
                && let Some(&t) = dims.last()
                && t > 0
            {
                self.frames = t as usize;
            }
            Ok(())
        }
        fn as_any(&self) -> &dyn Any {
            self
        }
    }

    struct FakeParakeetCompiled {
        device: String,
        bucket: usize,
        broken: Arc<AtomicBool>,
        infer_calls: Arc<AtomicUsize>,
    }

    impl OvCompiledModel for FakeParakeetCompiled {
        fn get_property(&self, key: &str) -> Result<String> {
            match key {
                "EXECUTION_DEVICES" => Ok(self.device.clone()),
                _ => Ok(String::new()),
            }
        }
        fn output_names(&self) -> Result<Vec<String>> {
            Ok(vec!["encoded".into(), "encoded_length".into()])
        }
        fn input_shape(&self, _: &str) -> Result<Vec<usize>> {
            Ok(vec![1, N_MELS, self.bucket])
        }
        fn create_infer_request(&self) -> Result<Box<dyn OvInferRequest>> {
            Ok(Box::new(FakeParakeetReq {
                broken: Arc::clone(&self.broken),
                infer_calls: Arc::clone(&self.infer_calls),
                features: None,
                length: 0,
                out_enc: TensorData::zeros(ElementType::F32, vec![1, 1, 4]),
                out_len: TensorData::from_i64(vec![1], &[1]),
            }))
        }
    }

    struct FakeParakeetReq {
        broken: Arc<AtomicBool>,
        infer_calls: Arc<AtomicUsize>,
        features: Option<TensorData>,
        length: usize,
        out_enc: TensorData,
        out_len: TensorData,
    }

    impl OvInferRequest for FakeParakeetReq {
        fn set_tensor(&mut self, _: &str, _: &TensorData) -> Result<()> {
            Ok(())
        }
        fn set_input_tensor_by_index(&mut self, idx: usize, data: &TensorData) -> Result<()> {
            if idx == 0 {
                self.features = Some(data.clone());
            } else {
                self.length = data.to_i64()?[0] as usize;
            }
            Ok(())
        }
        fn set_shared_tensor(&mut self, _: &str, _: Arc<Mutex<Box<dyn OvTensor>>>) -> Result<()> {
            Ok(())
        }
        fn set_shared_output_tensor(&mut self, _: usize, _: Arc<Mutex<Box<dyn OvTensor>>>) -> Result<()> {
            Ok(())
        }
        fn get_tensor(&self, _: &str) -> Result<TensorData> {
            Ok(self.out_enc.clone())
        }
        fn get_output_tensor_by_index(&self, idx: usize) -> Result<TensorData> {
            Ok(if idx == 0 { self.out_enc.clone() } else { self.out_len.clone() })
        }
        fn infer(&mut self) -> Result<()> {
            if self.broken.load(Ordering::Relaxed) {
                return Err(OpenVinoError::DeviceLost("ZE_RESULT_ERROR_DEVICE_LOST".into()));
            }
            self.infer_calls.fetch_add(1, Ordering::Relaxed);
            let feat = self.features.as_ref().unwrap();
            let t_cap = feat.shape[2];
            let vals = feat.to_f32()?;
            // Verify padding past self.length is zeroed (catches stale tail frame bugs).
            for m in 0..N_MELS {
                for t in self.length..t_cap {
                    assert_eq!(vals[m * t_cap + t], 0.0, "stale tail frame at mel={m} t={t}");
                }
            }
            let enc_frames = (self.length.saturating_sub(1)) / 8 + 1;
            let mut out = Vec::with_capacity(enc_frames * 4);
            for t in 0..enc_frames {
                for c in 0..4 {
                    out.push(vals[c * t_cap + (t * 8).min(t_cap - 1)]);
                }
            }
            self.out_enc = TensorData::from_f32(vec![1, enc_frames, 4], &out);
            self.out_len = TensorData::from_i64(vec![1], &[enc_frames as i64]);
            Ok(())
        }
        fn start_async(&mut self) -> Result<()> {
            self.infer()
        }
        fn wait(&mut self) -> Result<()> {
            Ok(())
        }
        fn reset_state(&mut self) -> Result<()> {
            Ok(())
        }
    }

    struct FakeParakeetRuntime {
        devices: Vec<String>,
        compile_delay: Duration,
        compiled_log: Mutex<Vec<(String, usize)>>,
        broken: Arc<AtomicBool>,
        infer_calls: Arc<AtomicUsize>,
    }

    impl OpenVinoRuntime for FakeParakeetRuntime {
        fn available_devices(&self) -> Result<Vec<String>> {
            Ok(self.devices.clone())
        }
        fn get_device_property(&self, _: &str, _: &str) -> Result<String> {
            Err(OpenVinoError::runtime("no gpu"))
        }
        fn set_device_property(&self, _: &str, _: &BTreeMap<String, PropertyValue>) -> Result<()> {
            Ok(())
        }
        fn read_model(&self, _: &Path) -> Result<Box<dyn OvModel>> {
            Ok(Box::new(FakeParakeetModel { frames: 0 }))
        }
        fn read_model_from_memory(&self, _: &str, _: &[u8]) -> Result<Box<dyn OvModel>> {
            Ok(Box::new(FakeParakeetModel { frames: 0 }))
        }
        fn compile_model(
            &self,
            model: &dyn OvModel,
            device: &str,
            config: &BTreeMap<String, PropertyValue>,
        ) -> Result<Arc<dyn OvCompiledModel>> {
            let bucket = model.as_any().downcast_ref::<FakeParakeetModel>().map_or(0, |m| m.frames);
            if !self.compile_delay.is_zero() && device == NPU {
                thread::sleep(self.compile_delay);
            }
            if let (Some(PropertyValue::Str(dir)), Some(PropertyValue::Int(id))) =
                (config.get("CACHE_DIR"), config.get("CACHE_BLOB_ID"))
            {
                let blob = Path::new(dir).join(format!("{id}.blob"));
                let _ = fs::create_dir_all(dir);
                if !blob.exists() {
                    let _ = fs::write(&blob, b"blob");
                }
            }
            self.compiled_log.lock().unwrap().push((device.to_owned(), bucket));
            Ok(Arc::new(FakeParakeetCompiled {
                device: device.to_owned(),
                bucket,
                broken: if device == CPU { Arc::new(AtomicBool::new(false)) } else { Arc::clone(&self.broken) },
                infer_calls: Arc::clone(&self.infer_calls),
            }))
        }
        fn compile_model_from_file(
            &self,
            p: &Path,
            d: &str,
            c: &BTreeMap<String, PropertyValue>,
        ) -> Result<Arc<dyn OvCompiledModel>> {
            let m = self.read_model(p)?;
            self.compile_model(m.as_ref(), d, c)
        }
        fn create_host_tensor(&self, _: &str, _: ElementType, _: &[usize]) -> Result<Arc<Mutex<Box<dyn OvTensor>>>> {
            Err(OpenVinoError::Unsupported("unused".into()))
        }
    }

    struct StubTok;
    impl ParakeetTokenizer for StubTok {
        fn decode_ids(&self, _: &[i32]) -> String {
            "from openvino".into()
        }
        fn pieces(&self) -> Vec<String> {
            vec!["a".into(), "b".into()]
        }
    }

    struct StubDec;
    impl TdtDecoderBackend for StubDec {
        fn decode(&self, _: &[f32], _: usize, _: usize) -> Result<Vec<i32>> {
            Ok(vec![1, 2])
        }
    }

    struct FakeStandIn {
        disposed: AtomicBool,
    }
    impl StandInEngine for FakeStandIn {
        fn load_model(&self) -> Result<()> {
            Ok(())
        }
        fn transcribe(&self, _: &AudioClip) -> Result<Transcript> {
            Ok(Transcript { text: "from cpu stand-in".into(), language: "en".into(), ..Default::default() })
        }
        fn set_hotwords(&self, _: &[String]) {}
        fn dispose(&self) {
            self.disposed.store(true, Ordering::Relaxed);
        }
    }

    #[test]
    fn split_at_pauses_cuts_long_audio_inside_quiet_windows_without_loss() {
        let mut samples = vec![0.1_f32; 70 * SAMPLE_RATE];
        for s in &mut samples[27 * SAMPLE_RATE..27 * SAMPLE_RATE + 4800] {
            *s = 0.0;
        }
        let pieces = split_at_pauses(&samples, 30 * SAMPLE_RATE);
        assert_eq!(pieces.len(), 3);
        let rejoined: Vec<f32> = pieces.iter().flatten().copied().collect();
        assert_eq!(rejoined, samples);
        assert!((27 * SAMPLE_RATE..=28 * SAMPLE_RATE).contains(&pieces[0].len()));
    }

    #[test]
    fn parakeet_adapter_serves_cpu_standin_while_npu_compiles_then_hands_over_and_falls_back_on_error() {
        let dir = std::env::temp_dir().join(format!("skryb-ov-pk-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let ir = dir.join(IR_FILENAME);
        fs::write(&ir, "<net/>").unwrap();
        fs::write(ir.with_extension("bin"), b"weights").unwrap();

        let broken = Arc::new(AtomicBool::new(false));
        let infer_calls = Arc::new(AtomicUsize::new(0));
        let rt = Arc::new(FakeParakeetRuntime {
            devices: vec!["NPU".into(), "CPU".into()],
            compile_delay: Duration::from_millis(80),
            compiled_log: Mutex::new(Vec::new()),
            broken: Arc::clone(&broken),
            infer_calls: Arc::clone(&infer_calls),
        });
        let stand_in = Arc::new(FakeStandIn { disposed: AtomicBool::new(false) });
        let si_clone = Arc::clone(&stand_in);

        let adapter = OpenVinoParakeetAdapter::new(
            dir.clone(),
            Arc::clone(&rt) as Arc<dyn OpenVinoRuntime>,
            Arc::new(StubTok),
            Box::new(move |export| Ok((export.join(IR_FILENAME), Arc::new(StubDec)))),
            Box::new(move || Some(Arc::clone(&si_clone) as Arc<dyn StandInEngine>)),
        )
        .with_startup_timeout(Duration::from_millis(20));

        adapter.load_model().unwrap();
        assert_eq!(adapter.encoder_device().as_deref(), Some("CPU"));
        assert!(adapter.device_note().unwrap().contains("Getting your NPU ready"));
        let clip = AudioClip::new(vec![0.05; 3 * SAMPLE_RATE], SAMPLE_RATE);
        assert_eq!(adapter.transcribe(&clip).unwrap().text, "from cpu stand-in");

        let deadline = Instant::now() + Duration::from_secs(5);
        while !adapter.npu_settled() && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(adapter.encoder_device().as_deref(), Some("NPU"));
        assert_eq!(adapter.lengths_up(), 3);
        assert!(stand_in.disposed.load(Ordering::Relaxed));
        assert_eq!(adapter.transcribe(&clip).unwrap().text, "from openvino");

        // Trigger mid-session NPU loss -> falls back to CPU and still transcribes.
        broken.store(true, Ordering::Relaxed);
        let recovered = adapter.transcribe(&clip).unwrap();
        assert_eq!(recovered.text, "from openvino");
        assert_eq!(adapter.encoder_device().as_deref(), Some("CPU"));
        assert!(adapter.device_note().unwrap().contains("stopped working"));

        adapter.dispose();
        let _ = fs::remove_dir_all(&dir);
    }
}
