//! Cohere Transcribe 2.0 on the graphics card (`qasr.dll` / `qasr_cuda.dll`), with 8-line batched decoding and rest/wake.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicI32, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::Instant;

use crate::cohere_adapter::{
    CohereBackend, CohereCore, LONGEST_SAMPLES, VoiceDetector, chances_of_a_voice, default_voice_detector,
    read_cohere_pieces,
};
use crate::cohere_pack;
use crate::cohere_writer::{Asked, CohereWriter, Listed, MOST_WRITTEN, Step, WriterMachine, Written};
use crate::cpu_pack_file::{LoadError, PACK_DIRECTORY_NAME, load_packed};
use crate::cuts::split_at_pauses;
use crate::loops::{fold_loops, new_token_budget};
use crate::qasr::{CohereGpuHandle, CohereGpuLib};
use crate::qwen::{SoFar, audio_fingerprint};
use crate::speech_engine::{DeviceInfo, ExpectedLine, LONG_LOAD_SECONDS, SpeechEngine, TranscribeOptions};
use crate::{EngineError, Result, SAMPLE_RATE, Transcript};

const LINES_AT_ONCE: usize = 8;
const TOKENS_AT_ONCE: usize = 64;
const WITHOUT_SPACES: [&str; 2] = ["ja", "zh"];

/// GPU Cohere backend wrapping `CohereGpuHandle` from `qasr.dll` / `qasr_cuda.dll`.
pub struct GpuCohereBackend {
    handle: CohereGpuHandle,
    packed: PathBuf,
}

impl GpuCohereBackend {
    pub fn open(lib: CohereGpuLib, packed: &Path) -> std::result::Result<Self, LoadError> {
        let handle = lib.load(packed)?;
        Ok(Self { handle, packed: packed.to_owned() })
    }
}

impl CohereBackend for GpuCohereBackend {
    fn vocabulary(&self) -> usize {
        self.handle.vocabulary()
    }

    fn pieces(&self) -> std::result::Result<Vec<String>, LoadError> {
        read_cohere_pieces(&self.packed, self.handle.vocabulary())
    }

    fn listen(&mut self, samples: &[f32], drop: Option<&AtomicI32>) -> Result<usize> {
        self.handle.listen(samples, None, drop)
    }

    fn read(&mut self, tokens: &[i32], start: usize, wanted: usize) -> Result<Vec<f32>> {
        self.handle.read(tokens, start, wanted)
    }

    fn supports_lines(&self) -> bool {
        true
    }

    fn listen_at(&mut self, place: usize, samples: &[f32], drop: &AtomicI32) -> Result<Option<usize>> {
        self.handle.line_listen(place, samples, drop)
    }

    fn read_lines(&mut self, asked: &[(usize, Asked)]) -> Result<Vec<Vec<f32>>> {
        let vocab = self.handle.vocabulary();
        let mut triples: Vec<i32> = Vec::new();
        let mut row_counts = Vec::with_capacity(asked.len());
        for (place, req) in asked {
            for (at, &token) in req.tokens.iter().enumerate() {
                triples.push(*place as i32);
                triples.push(token);
                triples.push((req.start + at) as i32);
            }
            row_counts.push((req.tokens.len(), req.wanted));
        }
        let total_rows = triples.len() / 3;
        let mut all_scores = Vec::with_capacity(total_rows * vocab);
        let mut offset = 0;
        while offset < total_rows {
            let chunk = TOKENS_AT_ONCE.min(total_rows - offset);
            let slice = &triples[offset * 3..(offset + chunk) * 3];
            let scores = self.handle.lines_read(slice, chunk)?;
            all_scores.extend_from_slice(&scores);
            offset += chunk;
        }
        let mut out = Vec::with_capacity(asked.len());
        let mut cursor = 0;
        for (len, wanted) in row_counts {
            let end = cursor + len;
            let start = end - wanted;
            out.push(all_scores[start * vocab..end * vocab].to_vec());
            cursor = end;
        }
        Ok(out)
    }

    fn free_lines(&mut self) -> Result<()> {
        self.handle.lines_free()
    }
}

type LineKey = (usize, u64, Option<String>, Vec<String>);

struct BatchLine {
    samples: Vec<f32>,
    language: Option<String>,
    listed: Listed,
    alone: bool,
    machine: Option<WriterMachine<'static>>,
    asked: Option<Asked>,
    written: Option<Written>,
}

struct NativeState<B: CohereBackend> {
    core: Option<CohereCore<B>>,
    writer_cache: Option<CohereWriter>,
    hotwords: Vec<String>,
    language: Option<String>,
    resting: bool,
    load_seconds: f64,
    expected: HashMap<LineKey, BatchLine>,
    expected_order: Vec<LineKey>,
    places: [Option<LineKey>; LINES_AT_ONCE],
}

type Opener<B> = Box<dyn Fn(&Path) -> std::result::Result<B, LoadError> + Send + Sync>;
type CoherePackWriter = crate::cpu_pack_file::PackWriter<std::io::BufWriter<std::fs::File>>;
type Packer = Box<dyn Fn(&Path, &mut CoherePackWriter, u8) -> std::result::Result<(), LoadError> + Send + Sync>;

/// Cohere Transcribe 2.0 on AMD or NVIDIA GPU with 8-line batching, rest/wake, and auto-repack on corruption.
pub struct NativeCohereAdapter<B: CohereBackend = GpuCohereBackend> {
    snapshot: PathBuf,
    packed: PathBuf,
    bits: u8,
    cuda: bool,
    voice: VoiceDetector,
    opener: Opener<B>,
    packer: Packer,
    load_mark: Option<Arc<crate::load_mark::LoadMark>>,
    state: Mutex<NativeState<B>>,
}

impl NativeCohereAdapter<GpuCohereBackend> {
    /// Loads Cohere Transcribe 2.0 (`bits = 8` -> `cohere.bin`, `bits = 16` -> `cohere-16.bin`) on GPU.
    pub fn load(
        dll: &Path,
        snapshot: &Path,
        language: Option<String>,
        bits: u8,
        cuda: bool,
        voice: Option<VoiceDetector>,
    ) -> Result<Self> {
        if cuda {
            log::warn!("Running the experimental NVIDIA build of the native engine: {}", dll.display());
        }
        let lib = CohereGpuLib::open_dll(dll)?;
        let adapter = Self::with_hooks(
            snapshot,
            language,
            bits,
            cuda,
            voice.unwrap_or_else(default_voice_detector),
            Box::new(move |packed| GpuCohereBackend::open(lib, packed)),
            Box::new(cohere_pack::pack),
        );
        adapter.load_model()?;
        Ok(adapter)
    }
}

impl<B: CohereBackend> NativeCohereAdapter<B> {
    /// Constructs an adapter with custom backend opener and packer (used by GPU loader and tests).
    pub fn with_hooks(
        snapshot: &Path,
        language: Option<String>,
        bits: u8,
        cuda: bool,
        voice: VoiceDetector,
        opener: Opener<B>,
        packer: Packer,
    ) -> Self {
        let file_name = if bits == 16 { "cohere-16.bin" } else { "cohere.bin" };
        let packed = snapshot.join(PACK_DIRECTORY_NAME).join(file_name);
        Self {
            snapshot: snapshot.to_owned(),
            packed,
            bits,
            cuda,
            voice,
            opener,
            packer,
            load_mark: None,
            state: Mutex::new(NativeState {
                core: None,
                writer_cache: None,
                hotwords: Vec::new(),
                language,
                resting: false,
                load_seconds: f64::INFINITY,
                expected: HashMap::new(),
                expected_order: Vec::new(),
                places: std::array::from_fn(|_| None),
            }),
        }
    }

    pub fn with_load_mark(mut self, load_mark: Arc<crate::load_mark::LoadMark>) -> Self {
        self.load_mark = Some(load_mark);
        self
    }

    pub fn load_model(&self) -> Result<()> {
        let mut state = self.lock();
        self.load_into(&mut state)
    }

    fn load_into(&self, state: &mut NativeState<B>) -> Result<()> {
        let mut load_secs = 0.0;
        let bits = self.bits;
        let snapshot = &self.snapshot;
        let cached_writer = state.writer_cache.take();
        let writer_slot = Mutex::new(cached_writer);
        let loaded = load_packed(
            &self.packed,
            |writer| (self.packer)(snapshot, writer, bits),
            |packed| {
                let started = Instant::now();
                let backend = (self.opener)(packed)?;
                let mut core = match writer_slot.lock().unwrap_or_else(PoisonError::into_inner).take() {
                    Some(w) if w.vocab_size() == backend.vocabulary() => {
                        CohereCore::with_writer(backend, w, state.language.clone(), Arc::clone(&self.voice))
                    }
                    _ => CohereCore::new(backend, state.language.clone(), Arc::clone(&self.voice))?,
                };
                if !state.hotwords.is_empty() {
                    core.set_hotwords(&state.hotwords);
                }
                load_secs = started.elapsed().as_secs_f64();
                Ok(core)
            },
        )?;
        state.core = Some(loaded);
        state.resting = false;
        state.load_seconds = load_secs;
        log::info!("[load_model native cohere] complete in {:.2}s (cuda={})", load_secs, self.cuda);
        Ok(())
    }

    pub fn is_loaded(&self) -> bool {
        let s = self.lock();
        s.core.is_some() || s.resting
    }

    pub fn load_seconds(&self) -> f64 {
        self.lock().load_seconds
    }

    pub fn dispose(&self) {
        let mut state = self.lock();
        state.resting = false;
        state.places = std::array::from_fn(|_| None);
        state.expected.clear();
        state.expected_order.clear();
        state.core = None;
        state.writer_cache = None;
    }

    fn come_back(&self, state: &mut NativeState<B>) -> Result<()> {
        if !state.resting {
            return Ok(());
        }
        let _mark = self.load_mark.as_ref().map(|m| m.loading());
        self.load_into(state).map_err(EngineError::as_reload)?;
        log::info!("The model is back after a rest, in {:.2}s.", state.load_seconds);
        Ok(())
    }

    fn lock(&self) -> MutexGuard<'_, NativeState<B>> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn transcribe_inner(&self, samples: &[f32], options: &TranscribeOptions<'_>) -> Result<Transcript> {
        let mut state = self.lock();
        self.come_back(&mut state)?;
        if state.core.is_none() {
            return Err(EngineError::not_loaded());
        }
        if !options.hotwords.is_empty() && state.hotwords != options.hotwords {
            state.hotwords = options.hotwords.to_vec();
            if let Some(core) = state.core.as_mut() {
                core.set_hotwords(options.hotwords);
            }
        }
        let started = Instant::now();
        let owned = SoFar::default();
        let so_far = options.so_far.unwrap_or(&owned);
        let initial_lang = options.language.map(str::to_owned).or_else(|| state.language.clone());
        let clean = options.clean;

        let parts = split_at_pauses(samples, LONGEST_SAMPLES);
        let written = self.read_on_state(&mut state, &parts, initial_lang.as_deref(), clean, so_far, 0)?;

        let part_texts: Vec<String> = {
            let core = state.core.as_ref().unwrap();
            written.iter().map(|w| core.writer.text(&w.tokens)).collect()
        };

        let mut mended_texts = part_texts;
        let cut_count = mended_texts.len().min(parts.len()).saturating_sub(1);
        let mut cuts: Vec<(usize, Vec<f32>)> = Vec::new();
        for at in 0..cut_count {
            if crate::long_audio::can_mend(&mended_texts[at], &mended_texts[at + 1]) {
                cuts.push((at, crate::long_audio::around(&parts, at)));
            }
        }
        let batch_cuts = cuts.len() >= 2
            && !clean
            && state.expected.is_empty()
            && state.core.as_ref().is_some_and(|c| c.backend.supports_lines());
        if batch_cuts {
            let batch_lines: Vec<ExpectedLine> = cuts
                .iter()
                .filter(|(_, around)| !around.is_empty() && around.len() <= LONGEST_SAMPLES)
                .map(|(at, around)| {
                    let lang = written.get(*at).and_then(|w| w.language.clone());
                    ExpectedLine { samples: around.clone(), context: None, language: lang }
                })
                .collect();
            if batch_lines.len() >= 2 {
                Self::set_expected_locked(&mut state, &batch_lines);
            }
        }
        for (at, around) in &cuts {
            let lang = written.get(*at).and_then(|w| w.language.as_deref());
            let neg_at = -1 - *at as i64;
            let heard = match self.read_on_state(&mut state, &[around], lang, clean, so_far, neg_at) {
                Ok(ws) => {
                    let core = state.core.as_ref().unwrap();
                    ws.iter().map(|w| core.writer.text(&w.tokens)).collect::<Vec<_>>().join("")
                }
                Err(_) => String::new(),
            };
            crate::long_audio::mend(&mut mended_texts, *at, &heard);
        }
        if batch_cuts {
            Self::set_expected_locked(&mut state, &[]);
        }

        let detected_lang =
            written.iter().find_map(|w| w.language.clone()).or(initial_lang).unwrap_or_else(|| "en".to_owned());
        let between = if WITHOUT_SPACES.contains(&detected_lang.as_str()) { "" } else { " " };
        let joined: Vec<&str> = mended_texts.iter().map(String::as_str).filter(|s| !s.is_empty()).collect();
        let final_text = fold_loops(&joined.join(between));
        let whole = if written.len() == 1 { written[0].clone() } else { Written::default() };

        let alts = if options.alternatives {
            if let Some(core) = state.core.as_mut() {
                core.single_word_alternatives_for_parts(&parts, &final_text, &detected_lang, clean, &so_far.drop)?
            } else {
                Vec::new()
            }
        } else {
            Vec::new()
        };

        Ok(Transcript {
            text: crate::result::in_known_letters(&final_text),
            question_probability: None,
            seconds: started.elapsed().as_secs_f64(),
            language: Some(detected_lang),
            language_probability: whole.language_chance,
            unsure: whole.unsure,
            log_chance: whole.log_chance,
            pieces: whole.steps,
            single_word_alternatives: alts,
        })
    }

    fn read_on_state(
        &self,
        state: &mut NativeState<B>,
        parts: &[&[f32]],
        initial_language: Option<&str>,
        clean: bool,
        so_far: &SoFar,
        first_idx: i64,
    ) -> Result<Vec<Written>> {
        let mut language = initial_language.map(str::to_owned);
        let mut out = Vec::with_capacity(parts.len());
        let names_key = state.hotwords.clone();

        // Automatically batch multi-part recordings when no external `expect_lines` batch is active.
        let auto_batch = parts.len() >= 2
            && !clean
            && state.expected.is_empty()
            && state.core.as_ref().is_some_and(|c| c.backend.supports_lines());

        let mut start = 0;
        if auto_batch && language.is_none() {
            if so_far.is_dropped() {
                return Ok(out);
            }
            let key0 = (first_idx, parts[0].len(), audio_fingerprint(parts[0], &(None::<&str>, &names_key, clean)));
            let w0 = if let Some(cached) = so_far.get_cohere_finished(key0) {
                cached
            } else {
                so_far.note_miss();
                let w = self.written_part(state, parts[0], None, clean, &so_far.get_guess(first_idx), &so_far.drop)?;
                if !w.draft.is_empty() {
                    so_far.set_guess(first_idx, w.draft.clone());
                }
                if !so_far.is_dropped() {
                    so_far.put_cohere_finished(key0, w.clone());
                }
                w
            };
            if let Some(ref lang) = w0.language {
                language = Some(lang.clone());
            }
            out.push(w0);
            start = 1;
        }

        let remaining = &parts[start..];
        let mut started_auto = false;
        let batch_lang = language.clone();
        if auto_batch && remaining.len() >= 2 {
            let expected: Vec<ExpectedLine> = remaining
                .iter()
                .enumerate()
                .filter(|(offset, p)| {
                    if p.is_empty() || p.len() > LONGEST_SAMPLES {
                        return false;
                    }
                    let at = first_idx + (start + *offset) as i64;
                    let key = (at, p.len(), audio_fingerprint(p, &(language.as_deref(), &names_key, clean)));
                    !so_far.has_cohere_finished(key)
                })
                .map(|(_, p)| ExpectedLine { samples: p.to_vec(), context: None, language: language.clone() })
                .collect();
            if expected.len() >= 2 {
                Self::set_expected_locked(state, &expected);
                started_auto = true;
            }
        }

        let res = (|| -> Result<()> {
            for (offset, &part) in remaining.iter().enumerate() {
                if so_far.is_dropped() {
                    break;
                }
                let at = first_idx + (start + offset) as i64;
                let key = (at, part.len(), audio_fingerprint(part, &(language.as_deref(), &names_key, clean)));
                let w = if let Some(cached) = so_far.get_cohere_finished(key) {
                    cached
                } else {
                    so_far.note_miss();
                    let draft = so_far.get_guess(at);
                    let w = self.written_part(state, part, language.as_deref(), clean, &draft, &so_far.drop)?;
                    if !w.draft.is_empty() {
                        so_far.set_guess(at, w.draft.clone());
                    }
                    if so_far.is_dropped() {
                        out.push(w);
                        break;
                    }
                    so_far.put_cohere_finished(key, w.clone());
                    w
                };
                let new_lang = w.language.clone().or_else(|| language.clone());
                if started_auto && new_lang != batch_lang && !state.expected.is_empty() {
                    Self::set_expected_locked(state, &[]);
                }
                language = new_lang;
                out.push(w);
            }
            Ok(())
        })();

        if started_auto {
            Self::set_expected_locked(state, &[]);
        }
        res?;
        Ok(out)
    }

    fn written_part(
        &self,
        state: &mut NativeState<B>,
        samples: &[f32],
        language: Option<&str>,
        clean: bool,
        draft: &[i32],
        drop: &AtomicI32,
    ) -> Result<Written> {
        if !clean {
            let key = line_key(samples, language, &state.hotwords);
            if state.expected.get(&key).is_some_and(|l| !l.alone) {
                self.write_beside_others(state, &key, drop)?;
                if let Some(line) = state.expected.get(&key)
                    && let Some(ref written) = line.written
                {
                    return Ok(written.clone());
                }
                if drop.load(Ordering::Acquire) != 0 {
                    return Ok(Written::default());
                }
            }
        }
        let core = state.core.as_mut().ok_or_else(EngineError::not_loaded)?;
        core.decode_one(samples, language, clean, draft, drop)
    }

    fn write_beside_others(&self, state: &mut NativeState<B>, target_key: &LineKey, drop: &AtomicI32) -> Result<()> {
        loop {
            if state.expected.get(target_key).is_none_or(|l| l.written.is_some()) {
                return Ok(());
            }
            self.take_in(state, drop)?;
            if drop.load(Ordering::Acquire) != 0 {
                return Ok(());
            }
            if !state.places.iter().any(|p| p.as_ref() == Some(target_key)) {
                return Ok(());
            }

            let mut asked_batch: Vec<(usize, Asked)> = Vec::new();
            let mut active_places: Vec<(usize, LineKey)> = Vec::new();
            for (place, slot) in state.places.iter().enumerate() {
                if let Some(key) = slot
                    && let Some(line) = state.expected.get(key)
                    && let Some(ref asked) = line.asked
                {
                    asked_batch.push((place, asked.clone()));
                    active_places.push((place, key.clone()));
                }
            }
            if asked_batch.is_empty() {
                return Ok(());
            }
            let scores_list = {
                let core = state.core.as_mut().ok_or_else(EngineError::not_loaded)?;
                core.backend.read_lines(&asked_batch)?
            };
            for ((place, key), scores) in active_places.into_iter().zip(scores_list) {
                if let Some(line) = state.expected.get_mut(&key)
                    && let Some(ref mut machine) = line.machine
                {
                    match machine.resume(&scores) {
                        Step::Ask(next_ask) => {
                            line.asked = Some(next_ask);
                        }
                        Step::Done(written) => {
                            line.machine = None;
                            line.asked = None;
                            line.written = Some(written);
                            state.places[place] = None;
                        }
                    }
                }
            }
        }
    }

    fn take_in(&self, state: &mut NativeState<B>, drop: &AtomicI32) -> Result<()> {
        if state.expected.len() < 2 {
            return Ok(());
        }
        let order = state.expected_order.clone();
        for key in order {
            if drop.load(Ordering::Acquire) != 0 {
                return Ok(());
            }
            let Some(free_place) = state.places.iter().position(Option::is_none) else {
                return Ok(());
            };
            let already_active = state.places.iter().any(|p| p.as_ref() == Some(&key));
            let skip = already_active || state.expected.get(&key).is_none_or(|l| l.alone || l.written.is_some());
            if skip {
                continue;
            }
            self.begin_line(state, &key, free_place, drop)?;
        }
        Ok(())
    }

    fn begin_line(&self, state: &mut NativeState<B>, key: &LineKey, place: usize, drop: &AtomicI32) -> Result<()> {
        let samples = state.expected[key].samples.clone();
        if samples.len() > LONGEST_SAMPLES {
            state.expected.get_mut(key).unwrap().alone = true;
            return Ok(());
        }
        let heard = {
            let core = state.core.as_mut().ok_or_else(EngineError::not_loaded)?;
            core.backend.listen_at(place, &samples, drop)?
        };
        let Some(rows) = heard else {
            state.expected.get_mut(key).unwrap().alone = true;
            return Ok(());
        };
        if rows > 0 {
            let lang = state.expected[key].language.clone();
            let listed = state.expected[key].listed.clone();
            let budget = new_token_budget(samples.len() as f64 / SAMPLE_RATE as f64).min(MOST_WRITTEN);
            let voice_det = Arc::clone(&self.voice);
            let samples_for_voice = samples;
            let (machine, step) = {
                let core = state.core.as_ref().ok_or_else(EngineError::not_loaded)?;
                let prompt = core.writer.prompt(lang.as_deref(), false);
                core.writer.steps(
                    prompt,
                    budget,
                    move || chances_of_a_voice(&samples_for_voice, &voice_det),
                    listed,
                    &[],
                    || false,
                )
            };
            let line = state.expected.get_mut(key).unwrap();
            match step {
                Step::Ask(asked) => {
                    line.machine = Some(machine);
                    line.asked = Some(asked);
                    state.places[place] = Some(key.clone());
                }
                Step::Done(written) => {
                    line.written = Some(written);
                }
            }
        } else if drop.load(Ordering::Acquire) == 0 {
            state.expected.get_mut(key).unwrap().written = Some(Written::default());
        }
        Ok(())
    }

    fn set_expected_locked(state: &mut NativeState<B>, lines: &[ExpectedLine]) {
        let Some(core) = state.core.as_mut() else {
            state.expected.clear();
            state.expected_order.clear();
            state.places = std::array::from_fn(|_| None);
            return;
        };
        let listed = core.writer.listed();
        let names = core.writer.names().to_vec();
        let mut old = std::mem::take(&mut state.expected);
        let mut new_map = HashMap::with_capacity(lines.len());
        let mut new_order = Vec::with_capacity(lines.len());
        for line in lines {
            let key = line_key(&line.samples, line.language.as_deref(), &names);
            if new_map.contains_key(&key) {
                continue;
            }
            let entry = old.remove(&key).unwrap_or_else(|| BatchLine {
                samples: line.samples.clone(),
                language: line.language.clone(),
                listed: listed.clone(),
                alone: false,
                machine: None,
                asked: None,
                written: None,
            });
            new_map.insert(key.clone(), entry);
            new_order.push(key);
        }
        state.expected = new_map;
        state.expected_order = new_order;
        for slot in &mut state.places {
            if let Some(ref k) = *slot
                && !state.expected.contains_key(k)
            {
                *slot = None;
            }
        }
        if lines.is_empty() {
            let _ = core.backend.free_lines();
        }
    }
}

fn line_key(samples: &[f32], language: Option<&str>, hotwords: &[String]) -> LineKey {
    (samples.len(), audio_fingerprint(samples, &language), language.map(str::to_owned), hotwords.to_vec())
}

impl<B: CohereBackend + 'static> SpeechEngine for NativeCohereAdapter<B> {
    fn transcribe(&self, samples: &[f32], options: &TranscribeOptions<'_>) -> Result<Transcript> {
        self.transcribe_inner(samples, options)
    }

    fn set_hotwords(&self, words: &[String]) {
        let mut state = self.lock();
        state.hotwords = words.to_vec();
        if let Some(core) = state.core.as_mut() {
            core.set_hotwords(words);
        }
    }

    fn rest(&self) {
        let mut state = self.lock();
        if state.core.is_some() && state.load_seconds < LONG_LOAD_SECONDS {
            state.places = std::array::from_fn(|_| None);
            if let Some(core) = state.core.take() {
                state.writer_cache = Some(core.writer);
            }
            state.resting = true;
            log::info!("The model rests: its graphics memory is free until the next recording.");
        }
    }

    fn is_resting(&self) -> bool {
        self.lock().resting
    }

    fn packed_file(&self) -> Option<PathBuf> {
        Some(self.packed.clone())
    }

    fn lines_ahead(&self) -> usize {
        15
    }

    fn expect_lines(&self, lines: &[ExpectedLine]) {
        let mut state = self.lock();
        Self::set_expected_locked(&mut state, lines);
    }

    fn single_word_alternatives(&self, samples: &[f32], language: &str, clean: bool) -> Vec<String> {
        let mut state = self.lock();
        if self.come_back(&mut state).is_err() {
            return Vec::new();
        }
        let Some(core) = state.core.as_mut() else { return Vec::new() };
        core.alternatives_for(samples, language, clean).unwrap_or_default()
    }

    fn device_info(&self) -> DeviceInfo {
        DeviceInfo {
            encoder_device: "GPU".into(),
            note: None,
            works_ahead: true,
            works_ahead_only_at_pauses: false,
            supports_alternatives: true,
        }
    }
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::sync::atomic::AtomicUsize;

    use super::*;

    const CONTROL: &[&str] = &[
        "<unk>",
        "<pad>",
        "<|endoftext|>",
        "<|startoftranscript|>",
        "<|pnc|>",
        "<|startofcontext|>",
        "<|unklang|>",
        "<|en|>",
        "<|ja|>",
        "<|verbatim|>",
        "<|clean|>",
        "▁",
    ];

    fn test_pieces() -> Vec<String> {
        let mut p: Vec<String> = CONTROL.iter().map(|s| (*s).to_owned()).collect();
        for b in 0..=255u8 {
            p.push(format!("<0x{b:02X}>"));
        }
        for n in 1..=40 {
            p.push(format!("▁{n}"));
        }
        p.extend(["Z", "o", "ë", "▁Z", "▁Zo"].into_iter().map(str::to_owned));
        p
    }

    struct SharedMockState {
        pieces: Vec<String>,
        opened: Vec<PathBuf>,
        reads: Vec<usize>,
        begun: Vec<usize>,
        passes: usize,
        lines_freed: usize,
        has_room: bool,
        broken: bool,
        trouble: Vec<String>,
        words_alone: usize,
        lines: HashMap<usize, usize>,
    }

    impl SharedMockState {
        fn new() -> Self {
            Self {
                pieces: test_pieces(),
                opened: Vec::new(),
                reads: Vec::new(),
                begun: Vec::new(),
                passes: 0,
                lines_freed: 0,
                has_room: true,
                broken: false,
                trouble: Vec::new(),
                words_alone: 0,
                lines: HashMap::new(),
            }
        }

        fn next_scores(&self, words: usize, token: i32, position: usize) -> Vec<f32> {
            let mut scores = vec![-20.0_f32; self.pieces.len()];
            let first_word = self.pieces.iter().position(|p| p == "▁1").unwrap();
            let end = self.pieces.iter().position(|p| p == "<|endoftext|>").unwrap();
            let zo = self.pieces.iter().position(|p| p == "▁Zo").unwrap();
            let umlaut = self.pieces.iter().position(|p| p == "ë").unwrap();
            let written = (position + 1).saturating_sub(6);
            scores[if written < words { first_word + written } else { end }] = 9.0;
            scores[zo] = 7.0;
            if token == zo as i32 {
                scores[umlaut] = 10.0;
            }
            scores
        }
    }

    struct MockGpuBackend {
        shared: Arc<Mutex<SharedMockState>>,
    }

    impl CohereBackend for MockGpuBackend {
        fn vocabulary(&self) -> usize {
            self.shared.lock().unwrap().pieces.len()
        }

        fn pieces(&self) -> std::result::Result<Vec<String>, LoadError> {
            Ok(self.shared.lock().unwrap().pieces.clone())
        }

        fn listen(&mut self, samples: &[f32], drop: Option<&AtomicI32>) -> Result<usize> {
            let mut st = self.shared.lock().unwrap();
            if st.broken {
                return Err(EngineError::gpu(
                    "Cohere Transcribe stopped with an error. hipStreamSynchronize(s): unspecified launch failure",
                ));
            }
            if drop.is_some_and(|d| d.load(Ordering::Acquire) != 0) || samples.len() < 320 {
                return Ok(0);
            }
            st.words_alone = samples.len() / SAMPLE_RATE;
            Ok(samples.len() / 1280)
        }

        fn read(&mut self, tokens: &[i32], start: usize, wanted: usize) -> Result<Vec<f32>> {
            let mut st = self.shared.lock().unwrap();
            st.reads.push(tokens.len());
            let mut out = Vec::new();
            for row in 0..wanted {
                let at = tokens.len() - wanted + row;
                out.extend_from_slice(&st.next_scores(st.words_alone, tokens[at], start + at));
            }
            Ok(out)
        }

        fn supports_lines(&self) -> bool {
            true
        }

        fn listen_at(&mut self, place: usize, samples: &[f32], drop: &AtomicI32) -> Result<Option<usize>> {
            let mut st = self.shared.lock().unwrap();
            if !st.has_room {
                return Ok(None);
            }
            if drop.load(Ordering::Acquire) != 0 || samples.len() < 320 {
                return Ok(Some(0));
            }
            let words = samples.len() / SAMPLE_RATE;
            st.lines.insert(place, words);
            st.begun.push(words);
            Ok(Some(samples.len() / 1280 + 1))
        }

        fn read_lines(&mut self, asked: &[(usize, Asked)]) -> Result<Vec<Vec<f32>>> {
            let mut st = self.shared.lock().unwrap();
            if st.broken {
                return Err(EngineError::gpu(
                    "Cohere Transcribe stopped with an error. hipStreamSynchronize(s): unspecified launch failure",
                ));
            }
            let total: usize = asked.iter().map(|(_, a)| a.tokens.len()).sum();
            st.passes += total.div_ceil(8);
            let mut out = Vec::with_capacity(asked.len());
            for (place, req) in asked {
                let words = st.lines[place];
                let mut rows = Vec::new();
                for row in 0..req.wanted {
                    let at = req.tokens.len() - req.wanted + row;
                    rows.extend_from_slice(&st.next_scores(words, req.tokens[at], req.start + at));
                }
                out.push(rows);
            }
            Ok(out)
        }

        fn free_lines(&mut self) -> Result<()> {
            let mut st = self.shared.lock().unwrap();
            st.lines_freed += 1;
            st.lines.clear();
            Ok(())
        }
    }

    fn speech(secs: f64) -> Vec<f32> {
        let n = (secs * SAMPLE_RATE as f64) as usize;
        (0..n).map(|i| 0.1 * (i as f32 * 0.13).sin()).collect()
    }

    fn make_adapter(
        tag: &str,
        bits: u8,
    ) -> (PathBuf, Arc<Mutex<SharedMockState>>, Arc<AtomicUsize>, NativeCohereAdapter<MockGpuBackend>) {
        let dir = std::env::temp_dir().join(format!("skryb-nat-coh-{tag}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let shared = Arc::new(Mutex::new(SharedMockState::new()));
        let pack_count = Arc::new(AtomicUsize::new(0));
        let sh = Arc::clone(&shared);
        let pc = Arc::clone(&pack_count);
        let adapter = NativeCohereAdapter::with_hooks(
            &dir,
            Some("en".into()),
            bits,
            false,
            default_voice_detector(),
            Box::new(move |packed| {
                let mut st = sh.lock().unwrap();
                st.opened.push(packed.to_owned());
                if !st.trouble.is_empty() {
                    let why = st.trouble.remove(0);
                    if why.starts_with("damaged") {
                        return Err(LoadError::Corrupt(why));
                    }
                    return Err(LoadError::System(EngineError::gpu(format!(
                        "Cohere Transcribe didn't start on your graphics card. {why}"
                    ))));
                }
                drop(st);
                Ok(MockGpuBackend { shared: Arc::clone(&sh) })
            }),
            Box::new(move |_snap, writer, _b| {
                pc.fetch_add(1, Ordering::Relaxed);
                let json = serde_json::to_vec(&test_pieces()).unwrap();
                writer.tensor_bytes("vocab", &json)?;
                Ok(())
            }),
        );
        (dir, shared, pack_count, adapter)
    }

    #[test]
    fn dictation_rest_repack_and_eight_line_batching_match_python() {
        let (dir, shared, packs, adapter) = make_adapter("main", 8);
        adapter.load_model().unwrap();
        assert_eq!(packs.load(Ordering::Relaxed), 1);

        // Single dictation.
        let r = adapter.transcribe(&speech(4.2), &TranscribeOptions::default()).unwrap();
        assert_eq!((r.text.as_str(), r.language.as_deref()), ("1 2 3 4", Some("en")));

        // Too short returns empty without reading.
        shared.lock().unwrap().reads.clear();
        let short = adapter.transcribe(&speech(0.01), &TranscribeOptions::default()).unwrap();
        assert_eq!(short.text, "");
        assert!(shared.lock().unwrap().reads.is_empty());

        // Rest unloads and hotwords updated while resting apply on wake.
        adapter.rest();
        assert!(adapter.is_resting() && adapter.is_loaded());
        adapter.set_hotwords(&["Zoë".to_owned()]);
        let woken = adapter.transcribe(&speech(2.0), &TranscribeOptions::default()).unwrap();
        assert!(woken.text.contains("Zoë"));
        assert!(!adapter.is_resting());
        assert_eq!(shared.lock().unwrap().opened.len(), 2);

        // 8 lines batched in as many passes as the longest line needs.
        adapter.set_hotwords(&[]);
        shared.lock().unwrap().reads.clear();
        shared.lock().unwrap().passes = 0;
        let lens = [4, 9, 1, 7, 9, 2, 6, 3];
        let clips: Vec<ExpectedLine> = lens
            .iter()
            .map(|&s| ExpectedLine { samples: speech(s as f64), context: None, language: Some("en".into()) })
            .collect();
        adapter.expect_lines(&clips);
        for (i, clip) in clips.iter().enumerate() {
            let t = adapter.transcribe(&clip.samples, &TranscribeOptions::default()).unwrap().text;
            let expected: String = (1..=lens[i]).map(|n| n.to_string()).collect::<Vec<_>>().join(" ");
            assert_eq!(t, expected);
        }
        assert!(shared.lock().unwrap().reads.is_empty());
        assert_eq!(shared.lock().unwrap().passes, 6 + 9);
        adapter.expect_lines(&[]);
        assert_eq!(shared.lock().unwrap().lines_freed, 1);

        // Damaged pack repacks once and recovers.
        shared.lock().unwrap().trouble.push("damaged: T0.self.in.q".into());
        adapter.load_model().unwrap();
        assert_eq!(packs.load(Ordering::Relaxed), 2);

        // Out-of-memory error propagates without deleting the pack.
        shared.lock().unwrap().trouble.push("hipMalloc: out of memory".into());
        let err = adapter.load_model().unwrap_err();
        assert!(err.message.contains("hipMalloc: out of memory"));
        assert!(err.is_gpu() && !err.is_driver_refused());
        assert!(dir.join(PACK_DIRECTORY_NAME).join("cohere.bin").is_file());

        // Rested wake OOM is marked as Reload (not Gpu), while driver refusal preserves driver_refused.
        adapter.rest();
        shared.lock().unwrap().trouble.push("hipMalloc: out of memory".into());
        let wake_oom = adapter.transcribe(&speech(2.0), &TranscribeOptions::default()).unwrap_err();
        assert!(wake_oom.is_reload() && !wake_oom.is_driver_refused());

        shared.lock().unwrap().trouble.push("hipStreamSynchronize(s): unspecified launch failure".into());
        let wake_tdr = adapter.transcribe(&speech(2.0), &TranscribeOptions::default()).unwrap_err();
        assert!(wake_tdr.is_reload() && wake_tdr.is_driver_refused());

        // Non-HIP start failure on wake stays Reload with driver_refused = false.
        shared.lock().unwrap().trouble.push("couldn't open pack file".into());
        let wake_other = adapter.transcribe(&speech(2.0), &TranscribeOptions::default()).unwrap_err();
        assert!(wake_other.is_reload() && !wake_other.is_driver_refused());

        adapter.dispose();
        assert!(!adapter.is_loaded());
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn card_without_room_for_lines_falls_back_to_alone() {
        let (dir, shared, _, adapter) = make_adapter("noroom", 8);
        adapter.load_model().unwrap();
        shared.lock().unwrap().has_room = false;

        let clips: Vec<ExpectedLine> = [2, 1, 3]
            .iter()
            .map(|&s| ExpectedLine { samples: speech(s as f64), context: None, language: Some("en".into()) })
            .collect();
        adapter.expect_lines(&clips);
        let texts: Vec<String> =
            clips.iter().map(|c| adapter.transcribe(&c.samples, &TranscribeOptions::default()).unwrap().text).collect();
        assert_eq!(texts, ["1 2", "1", "1 2 3"]);
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn gpu_cohere_populates_so_far_cache_and_gates_single_word_alternatives() {
        let (dir, shared, _, adapter) = make_adapter("sofar", 8);
        adapter.load_model().unwrap();

        let sf = SoFar::default();
        let clip = speech(2.0);
        let opts = TranscribeOptions { so_far: Some(&sf), alternatives: true, ..Default::default() };

        // First call populates so_far.finished; "1 2" has two words so alternatives stay empty.
        let r1 = adapter.transcribe(&clip, &opts).unwrap();
        assert_eq!(r1.text, "1 2");
        assert!(r1.single_word_alternatives.is_empty());
        assert_eq!(sf.finished_count(), 1);
        let reads_after_first = shared.lock().unwrap().reads.len();

        // Second call with the same SoFar hits cache with zero extra backend reads.
        let r2 = adapter.transcribe(&clip, &opts).unwrap();
        assert_eq!(r2.text, "1 2");
        assert_eq!(sf.cache_hits(), 1);
        assert_eq!(shared.lock().unwrap().reads.len(), reads_after_first);

        // Dropped SoFar suppresses single-word alternatives even for 1-word output.
        let sf_drop = SoFar::default();
        sf_drop.set_dropped(true);
        let opts_drop = TranscribeOptions { so_far: Some(&sf_drop), alternatives: true, ..Default::default() };
        let r_drop = adapter.transcribe(&speech(1.0), &opts_drop).unwrap();
        assert!(r_drop.single_word_alternatives.is_empty());

        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn waking_rested_cohere_holds_load_mark() {
        let dir = std::env::temp_dir().join(format!("skryb-cohere-wake-mark-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let mark_file = dir.join("model-loading");
        let load_mark = Arc::new(crate::load_mark::LoadMark::new(mark_file.clone()));
        let mark_file_check = mark_file.clone();
        let saw_mark_on_wake = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let saw_ref = Arc::clone(&saw_mark_on_wake);
        let opens = Arc::new(AtomicUsize::new(0));
        let opens_ref = Arc::clone(&opens);
        let shared = Arc::new(Mutex::new(SharedMockState::new()));
        let sh = Arc::clone(&shared);

        let snap = dir.join("snap");
        fs::create_dir_all(&snap).unwrap();

        let adapter = NativeCohereAdapter::with_hooks(
            &snap,
            Some("en".into()),
            8,
            false,
            default_voice_detector(),
            Box::new(move |_| {
                let n = opens_ref.fetch_add(1, Ordering::AcqRel);
                if n >= 1 {
                    saw_ref.store(mark_file_check.is_file(), Ordering::Release);
                }
                Ok(MockGpuBackend { shared: Arc::clone(&sh) })
            }),
            Box::new(move |_snap, writer, _b| {
                let json = serde_json::to_vec(&test_pieces()).unwrap();
                writer.tensor_bytes("vocab", &json)?;
                Ok(())
            }),
        )
        .with_load_mark(Arc::clone(&load_mark));
        adapter.load_model().unwrap();
        adapter.rest();
        assert!(adapter.is_resting());
        let _ = adapter.transcribe(&speech(2.0), &TranscribeOptions::default()).unwrap();
        assert!(saw_mark_on_wake.load(Ordering::Acquire), "load_mark must be held while waking");
        assert!(!mark_file.is_file(), "load_mark must be cleared after wake completes");
        let _ = fs::remove_dir_all(dir);
    }
}
