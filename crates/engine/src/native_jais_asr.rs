//! Native GPU Jais-ASR through `qasr.dll` / `qasr_cuda.dll` with 4-bit packed decoder (`QASR0001`).
//!
//! Strips Jais-ASR's leading bracketed decision tags (`[SA]`, `[msa]`, `[IFM-NoTranscript]`)
//! and Arabic vowel marks (`[\u{064B}-\u{0652}\u{0670}]`).

use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicI32;
use std::sync::{Arc, LazyLock, Mutex};
use std::time::Instant;

use regex::Regex;

use crate::dll_lookup::native_engine_dll;
use crate::jais_asr_pack::{self, QASR1_MAGIC, prompt_text};
use crate::load_mark::LoadMark;
use crate::qasr::{Begun, Engine, Library};
use crate::speech_engine::{DeviceInfo, LONG_LOAD_SECONDS, SpeechEngine, TranscribeOptions};
use crate::tokens::Tokens;
use crate::{EngineError, Result, Transcript, long_audio};

const PACK_FILENAME: &str = "jais-asr.bin";

static LEADING_TAGS: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^(?:\s*\[([^\]\n]{0,40})\])+").unwrap());
static SINGLE_TAG: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\[([^\]\n]{0,40})\]").unwrap());

/// Strips Jais-ASR's leading bracketed decision tags; returns empty string when any tag begins with `IF` (no speech).
pub fn without_decision_tag(text: &str) -> String {
    let Some(m) = LEADING_TAGS.find(text) else {
        return text.trim().to_owned();
    };
    for cap in SINGLE_TAG.captures_iter(m.as_str()) {
        if let Some(tag) = cap.get(1)
            && tag.as_str().trim().to_ascii_uppercase().starts_with("IF")
        {
            return String::new();
        }
    }
    text[m.end()..].trim().to_owned()
}

/// Removes Jais-ASR decision tags and Arabic diacritics/vowel marks (`\u{064B}..\u{0652}` and `\u{0670}`).
pub fn transcript_text(raw: &str) -> String {
    without_decision_tag(raw).chars().filter(|&ch| !matches!(ch, '\u{064B}'..='\u{0652}' | '\u{0670}')).collect()
}

struct State {
    engine: Option<Engine>,
    load_seconds: f64,
    rested: bool,
    packed: Option<PathBuf>,
}

/// Batch Jais-ASR through `qasr.dll` or `qasr_cuda.dll`.
/// Does not pass user names/context: Jais-ASR's system turn controls code-switching.
pub struct NativeJaisAsrAdapter {
    snapshot: PathBuf,
    dll_path: PathBuf,
    code_switch: bool,
    tokens: Tokens,
    load_mark: Option<Arc<LoadMark>>,
    state: Mutex<State>,
}

impl NativeJaisAsrAdapter {
    pub fn new(snapshot: PathBuf, dll_path: Option<PathBuf>, cuda: bool, code_switch: bool) -> Self {
        let dll = dll_path
            .or_else(|| native_engine_dll(cuda))
            .unwrap_or_else(|| PathBuf::from(if cuda { "qasr_cuda.dll" } else { "qasr.dll" }));
        let tokens = Tokens::new(snapshot.join("tokenizer.json"), None);
        Self {
            snapshot,
            dll_path: dll,
            code_switch,
            tokens,
            load_mark: None,
            state: Mutex::new(State { engine: None, load_seconds: f64::INFINITY, rested: false, packed: None }),
        }
    }

    pub fn with_load_mark(mut self, load_mark: Arc<LoadMark>) -> Self {
        self.load_mark = Some(load_mark);
        self
    }

    pub fn with_prompts_cache(mut self, prompts: Option<&Path>) -> Self {
        self.tokens = Tokens::new(self.snapshot.join("tokenizer.json"), prompts);
        self
    }

    pub fn packed_path(&self) -> PathBuf {
        self.snapshot.join(".qasr").join(PACK_FILENAME)
    }

    pub fn load_model(&self) -> Result<()> {
        let packed = self.packed_path();
        if !is_jais_packed(&packed) {
            log::info!("Packing Jais-ASR for the native engine (once per download): {}", packed.display());
            let started = Instant::now();
            jais_asr_pack::pack(&self.snapshot, &packed).map_err(|e| EngineError::new(e.to_string()))?;
            log::info!("Packed Jais-ASR in {:.1}s", started.elapsed().as_secs_f64());
        }
        let lib = Library::open(&self.dll_path)?;
        let started = Instant::now();
        let engine = lib.load(&packed)?;
        let load_seconds = started.elapsed().as_secs_f64();
        let mut s = self.state.lock().unwrap_or_else(|e| e.into_inner());
        s.engine = Some(engine);
        s.load_seconds = load_seconds;
        s.rested = false;
        s.packed = Some(packed);
        Ok(())
    }

    fn prompt_ids(&self) -> Result<Vec<Vec<i32>>> {
        let (prefix, suffix) = prompt_text(self.code_switch);
        self.tokens.of(&[&prefix, &suffix])
    }

    pub fn is_model_loaded(&self) -> bool {
        let s = self.state.lock().unwrap_or_else(|e| e.into_inner());
        s.engine.is_some() || s.rested
    }

    pub fn dispose(&self) {
        let mut s = self.state.lock().unwrap_or_else(|e| e.into_inner());
        s.engine = None;
        s.rested = false;
    }

    fn wake_locked(&self, s: &mut State) -> Result<()> {
        if s.engine.is_none() && s.rested {
            let _mark = self.load_mark.as_ref().map(|m| m.loading());
            let packed = s.packed.clone().unwrap_or_else(|| self.packed_path());
            let lib = Library::open(&self.dll_path).map_err(EngineError::as_reload)?;
            let started = Instant::now();
            s.engine = Some(lib.load(&packed).map_err(EngineError::as_reload)?);
            s.load_seconds = started.elapsed().as_secs_f64();
            s.rested = false;
        }
        Ok(())
    }
}

impl SpeechEngine for NativeJaisAsrAdapter {
    fn warm_prompt(&self, _context: Option<&str>, _language: Option<&str>) -> Result<()> {
        self.prompt_ids().map(drop)
    }

    fn transcribe(&self, samples: &[f32], _options: &TranscribeOptions<'_>) -> Result<Transcript> {
        let started = Instant::now();
        let mut s = self.state.lock().unwrap_or_else(|e| e.into_inner());
        self.wake_locked(&mut s)?;
        let Some(engine) = s.engine.as_mut() else {
            return Err(EngineError::not_loaded());
        };
        let ids = self.prompt_ids()?;
        let prompt = (ids[0].as_slice(), ids[1].as_slice());

        let parts = long_audio::pieces(samples);
        let mut texts = read_all(engine, &parts, prompt)?;
        let cuts = (1..texts.len()).filter(|&at| long_audio::can_mend(&texts[at - 1], &texts[at])).map(|at| at - 1);
        let cuts = cuts.collect::<Vec<_>>();
        let around = cuts.iter().map(|&at| long_audio::around(&parts, at)).collect::<Vec<_>>();
        for (&at, heard) in cuts.iter().zip(read_all(engine, &around, prompt)?) {
            long_audio::mend(&mut texts, at, &heard);
        }
        let joined = texts.into_iter().filter(|t| !t.is_empty()).collect::<Vec<_>>().join(" ");
        Ok(Transcript::new(joined, Some("ar"), 0.0, started.elapsed().as_secs_f64()))
    }

    fn rest(&self) {
        let mut s = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if s.engine.is_some() && s.load_seconds < LONG_LOAD_SECONDS {
            s.engine = None;
            s.rested = true;
        }
    }

    fn is_resting(&self) -> bool {
        self.state.lock().unwrap_or_else(|e| e.into_inner()).rested
    }

    fn packed_file(&self) -> Option<PathBuf> {
        self.state.lock().unwrap_or_else(|e| e.into_inner()).packed.clone()
    }

    fn lines_ahead(&self) -> usize {
        0
    }

    fn device_info(&self) -> DeviceInfo {
        DeviceInfo {
            encoder_device: "GPU".to_owned(),
            note: None,
            works_ahead: false,
            works_ahead_only_at_pauses: false,
            supports_alternatives: false,
        }
    }
}

/// What each of `sounds` comes out as. Several are written side by side, which takes little longer than one of them.
fn read_all<S: AsRef<[f32]>>(
    engine: &mut Engine,
    sounds: &[S],
    (prefix, suffix): (&[i32], &[i32]),
) -> Result<Vec<String>> {
    let stop = AtomicI32::new(0);
    let mut texts = vec![None; sounds.len()];
    if sounds.len() > 1 {
        let mut lines = engine.lines();
        let mut begun = 0;
        loop {
            while begun < sounds.len() && lines.begin(begun, sounds[begun].as_ref(), prefix, suffix)? != Begun::Full {
                begun += 1;
            }
            let Some((at, text)) = lines.next(&stop)? else { break };
            texts[at] = text;
        }
    }
    let mut alone = |sound: &S| engine.transcribe(sound.as_ref(), prefix, suffix, &mut Vec::new(), &stop);
    let texts = texts.into_iter().zip(sounds).map(|(text, sound)| text.map_or_else(|| alone(sound), Ok));
    texts.map(|text| text.map(|raw| transcript_text(&raw))).collect()
}

fn is_jais_packed(path: &Path) -> bool {
    let Ok(mut f) = File::open(path) else { return false };
    let mut magic = [0u8; 8];
    f.read_exact(&mut magic).is_ok() && &magic == QASR1_MAGIC
}

#[cfg(test)]
mod tests {
    use crate::SAMPLE_RATE;
    use crate::qasr::stand_in;

    use super::*;

    const TOKENIZER: &str = r#"{"version": "1.0", "added_tokens": [], "normalizer": null, "post_processor": null,
        "pre_tokenizer": {"type": "Whitespace"}, "decoder": null,
        "model": {"type": "WordLevel", "vocab": {"?": 0, "system": 1}, "unk_token": "?"}}"#;

    /// Jais-ASR with a model that isn't there, and how many samples that was given at a time.
    fn with_stand_in(name: &str, side_by_side: bool) -> (NativeJaisAsrAdapter, stand_in::Heard) {
        let folder = std::env::temp_dir().join(format!("skryb-jais-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        std::fs::write(folder.join("tokenizer.json"), TOKENIZER).unwrap();
        let adapter = NativeJaisAsrAdapter::new(folder.clone(), Some(PathBuf::from("qasr.dll")), false, true);
        adapter.warm_prompt(None, Some("ar")).unwrap();
        std::fs::remove_dir_all(&folder).unwrap();
        let heard = stand_in::Heard::default();
        adapter.state.lock().unwrap().engine = Some(stand_in::engine(&heard, side_by_side));
        (adapter, heard)
    }

    #[test]
    fn a_recording_longer_than_45_seconds_is_read_in_pieces_of_up_to_30() {
        let (adapter, heard) = with_stand_in("pieces", false);
        let read = |seconds: usize| {
            let samples = vec![0.1; seconds * SAMPLE_RATE];
            let read = adapter.transcribe(&samples, &TranscribeOptions::default()).unwrap();
            (read.text, std::mem::take(&mut *heard.lock().unwrap()))
        };
        assert_eq!(read(45), ("heard".to_owned(), vec![45 * SAMPLE_RATE]));
        let (text, pieces) = read(80);
        assert_eq!(text, "heard heard heard");
        assert!(pieces.iter().all(|&samples| samples <= 30 * SAMPLE_RATE), "{pieces:?}");
        assert_eq!(pieces.iter().sum::<usize>(), 80 * SAMPLE_RATE);
    }

    #[test]
    fn the_pieces_of_a_long_recording_are_read_side_by_side_and_put_together_in_order() {
        let (adapter, heard) = with_stand_in("side-by-side", true);
        let read = adapter.transcribe(&vec![0.1; 290 * SAMPLE_RATE], &TranscribeOptions::default()).unwrap();
        let numbers = read.text.split(' ').map(|line| line.parse().unwrap()).collect::<Vec<usize>>();
        assert!(numbers.len() > stand_in::PLACES, "there have to be more than the engine writes at once");
        assert!(numbers.iter().copied().eq(0..numbers.len()), "{numbers:?}");
        assert!(heard.lock().unwrap().is_empty(), "none is read by itself");
    }

    #[test]
    #[ignore = "needs the real Jais-ASR, a graphics card and a recording"]
    fn the_card_writes_side_by_side_what_it_writes_for_each_piece_alone() {
        let given = |name: &str| PathBuf::from(std::env::var(name).unwrap());
        let snapshots = given("SKRYB_MODELS_DIR").join("models--IFM--Jais-ASR").join("snapshots");
        let snapshot = std::fs::read_dir(snapshots).unwrap().next().unwrap().unwrap().path();
        let dll = given("SKRYB_ENGINES_DIR").join("qasr.dll");
        let adapter = NativeJaisAsrAdapter::new(snapshot, Some(dll), false, true);
        assert!(is_jais_packed(&adapter.packed_path()), "the test would pack it");
        adapter.load_model().unwrap();
        let wav = std::fs::read(given("SKRYB_TWO_SPEAKER_WAV")).unwrap();
        let sample = |bytes: &[u8]| f32::from(i16::from_le_bytes([bytes[0], bytes[1]])) / 32768.0;
        let samples = wav[44..].chunks_exact(2).map(sample).collect::<Vec<_>>().repeat(14);

        let ids = adapter.prompt_ids().unwrap();
        let (prompt, parts) = ((ids[0].as_slice(), ids[1].as_slice()), long_audio::pieces(&samples));
        let mut state = adapter.state.lock().unwrap();
        let engine = state.engine.as_mut().unwrap();
        let started = Instant::now();
        let together = read_all(engine, &parts, prompt).unwrap();
        let (beside, started) = (started.elapsed(), Instant::now());
        let alone = parts.iter().flat_map(|&part| read_all(engine, &[part], prompt).unwrap()).collect::<Vec<_>>();
        let seconds = samples.len() / SAMPLE_RATE;
        eprintln!("{} pieces of {seconds} s: {beside:?} side by side, {:?} alone", parts.len(), started.elapsed());
        assert_eq!(together, alone);
    }

    #[test]
    fn a_model_that_took_3_seconds_to_load_keeps_its_place_on_the_card() {
        let (adapter, _) = with_stand_in("long-load", false);
        for (seconds, rests) in [(LONG_LOAD_SECONDS, false), (LONG_LOAD_SECONDS - 0.1, true)] {
            adapter.state.lock().unwrap().load_seconds = seconds;
            adapter.rest();
            assert_eq!(adapter.is_resting(), rests, "after {seconds} s");
        }
    }

    #[test]
    fn decision_tags_and_no_transcript_markers_are_stripped() {
        assert_eq!(without_decision_tag("[SA] مرحبا بكم"), "مرحبا بكم");
        assert_eq!(without_decision_tag(" [msa] [Code-switch] Hello world "), "Hello world");
        assert_eq!(without_decision_tag("[IFM-NoTranscript]"), "");
        assert_eq!(without_decision_tag("[sa][ifm-silence] some noise"), "");
        assert_eq!(without_decision_tag("plain text"), "plain text");
    }

    #[test]
    fn arabic_vowel_marks_are_removed_from_transcript() {
        // مرحباً بِكُمْ with tanween, kasra, damma, sukun, and dagger alef.
        let raw = "[SA] \u{0645}\u{064E}\u{0631}\u{0652}\u{062D}\u{064E}\u{0628}\u{0627}\u{064B} \u{0647}\u{0670}\u{0630}\u{0627}";
        assert_eq!(transcript_text(raw), "\u{0645}\u{0631}\u{062D}\u{0628}\u{0627} \u{0647}\u{0630}\u{0627}");
    }

    #[test]
    fn the_prompt_is_ready_before_the_first_dictation() {
        let folder = std::env::temp_dir().join(format!("skryb-jais-prompt-{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        std::fs::write(folder.join("tokenizer.json"), TOKENIZER).unwrap();
        let adapter = NativeJaisAsrAdapter::new(folder.clone(), Some(PathBuf::from("qasr.dll")), false, true);
        adapter.warm_prompt(None, Some("ar")).unwrap();
        std::fs::remove_dir_all(&folder).unwrap();
        assert!(adapter.prompt_ids().is_ok(), "the tokenizer is read again for the first dictation");
    }

    #[test]
    fn jais_adapter_does_not_work_ahead_or_batch_lines() {
        for cuda in [false, true] {
            let adapter =
                NativeJaisAsrAdapter::new(PathBuf::from("not-read"), Some(PathBuf::from("qasr.dll")), cuda, true);
            assert_eq!(adapter.lines_ahead(), 0);
            assert!(!adapter.device_info().works_ahead);
            assert_eq!(adapter.device_info().encoder_device, "GPU");
            assert!(!adapter.is_model_loaded());
        }
    }
}
