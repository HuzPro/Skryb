//! Qwen3-ASR as dictation uses it: prompts, long recordings, punctuation, and memory given back in quiet spells.

use std::borrow::Cow;
use std::collections::{HashMap, VecDeque};
use std::hash::{DefaultHasher, Hash, Hasher};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicI32, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::Instant;

use crate::load_mark::LoadMark;

use crate::marks::{self, Mark};
use crate::qasr::{Begun, Engine, Library};
use crate::qwen_lines::{Expected, line_key};
use crate::speech_engine::{ExpectedLine, LONG_LOAD_SECONDS};
use crate::tokens::Tokens;
use crate::{Result, Transcript, long_audio, prompt, roman_urdu};

/// What is kept of one recording between the runs that read it while it is being made.
#[derive(Debug, Default)]
pub struct SoFar {
    /// Not 0: the run under way ends at its next step, and its text is only a guess.
    pub drop: AtomicI32,
    kept: Mutex<Kept>,
}

#[derive(Debug, Default)]
struct Kept {
    /// Per part of a recording, the tokens it last came out as.
    guesses: HashMap<i64, Vec<i32>>,
    /// What a part read to its end came out as, by what it holds.
    finished: HashMap<(i64, usize, u64), Transcript>,
    /// Per-part Cohere decode state kept scoped to this recording's `SoFar`.
    cohere_finished: HashMap<(i64, usize, u64), crate::cohere_writer::Written>,
    cache_hits: usize,
    cache_misses: usize,
}

impl SoFar {
    pub fn is_dropped(&self) -> bool {
        self.drop.load(Ordering::Acquire) != 0
    }

    pub fn set_dropped(&self, dropped: bool) {
        self.drop.store(dropped.into(), Ordering::Release);
    }

    pub fn cache_hits(&self) -> usize {
        self.kept().cache_hits
    }

    pub fn cache_misses(&self) -> usize {
        self.kept().cache_misses
    }

    #[cfg(test)]
    pub fn finished_count(&self) -> usize {
        let kept = self.kept();
        kept.finished.len() + kept.cohere_finished.len()
    }

    pub fn get_guess(&self, part: i64) -> Vec<i32> {
        self.kept().guesses.get(&part).cloned().unwrap_or_default()
    }

    pub fn set_guess(&self, part: i64, guess: Vec<i32>) {
        self.kept().guesses.insert(part, guess);
    }

    pub fn get_finished(&self, key: (i64, usize, u64)) -> Option<Transcript> {
        let mut kept = self.kept();
        if let Some(found) = kept.finished.get(&key).cloned() {
            kept.cache_hits += 1;
            Some(found)
        } else {
            None
        }
    }

    pub fn has_cohere_finished(&self, key: (i64, usize, u64)) -> bool {
        self.kept().cohere_finished.contains_key(&key)
    }

    pub fn get_cohere_finished(&self, key: (i64, usize, u64)) -> Option<crate::cohere_writer::Written> {
        let mut kept = self.kept();
        if let Some(found) = kept.cohere_finished.get(&key).cloned() {
            kept.cache_hits += 1;
            Some(found)
        } else {
            None
        }
    }

    pub fn put_cohere_finished(&self, key: (i64, usize, u64), written: crate::cohere_writer::Written) {
        self.kept().cohere_finished.insert(key, written);
    }

    pub fn note_miss(&self) {
        self.kept().cache_misses += 1;
    }

    pub fn put_finished(&self, key: (i64, usize, u64), transcript: Transcript) {
        self.kept().finished.insert(key, transcript);
    }

    fn kept(&self) -> MutexGuard<'_, Kept> {
        self.kept.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// Gain-invariant audio fingerprint for caching finished pieces across uniform volume scaling.
pub fn audio_fingerprint<T: Hash>(sound: &[f32], extra: &T) -> u64 {
    let mut hasher = DefaultHasher::new();
    let mut last = 0.0;
    let mut is_audible = false;
    for &sample in sound.iter().step_by(100) {
        (sample > 0.0, sample > last).hash(&mut hasher);
        is_audible |= sample.abs() >= 1e-4;
        last = sample;
    }
    (is_audible, extra).hash(&mut hasher);
    hasher.finish()
}

struct State {
    engine: Option<Engine>,
    load_seconds: f64,
    expected: Expected,
}

pub struct Qwen {
    library: Library,
    packed: PathBuf,
    question_threshold: Option<f64>,
    load_mark: Option<Arc<LoadMark>>,
    state: Mutex<State>,
    tokens: Tokens,
}

impl Qwen {
    /// Where the engine's own copy of the model lies inside its download.
    pub fn packed_model(snapshot: &Path) -> PathBuf {
        snapshot.join(".qasr").join("qwen3-asr.bin")
    }

    /// Loads the model. Without `question_marks` full stops stay as the model wrote them. What the prompts are in the
    /// model's own numbers is remembered in the file `prompts`.
    pub fn load(library: Library, snapshot: &Path, question_marks: bool, prompts: Option<&Path>) -> Result<Qwen> {
        let packed = Self::packed_model(snapshot);
        let tokens = Tokens::new(snapshot.join("tokenizer.json"), prompts);
        let (engine, load_seconds) = std::thread::scope(|threads| {
            // What goes wrong with it is told when a recording needs it.
            threads.spawn(|| tokens.of(&prompt::usual().each_ref().map(String::as_str)));
            load(library, &packed)
        })?;
        Ok(Qwen {
            library,
            packed,
            question_threshold: question_marks.then_some(marks::QUESTION_THRESHOLD),
            load_mark: None,
            state: Mutex::new(State { engine: Some(engine), load_seconds, expected: Expected::default() }),
            tokens,
        })
    }

    pub fn with_load_mark(mut self, load_mark: Arc<LoadMark>) -> Self {
        self.load_mark = Some(load_mark);
        self
    }

    pub fn load_seconds(&self) -> f64 {
        self.lock().load_seconds
    }

    /// Returns whether the graphics card has room for `packed` plus 400 MiB working headroom.
    pub fn has_room_for_packed(library: Library, packed: &Path) -> bool {
        library.has_room_for_files(&[packed])
    }

    pub fn is_resting(&self) -> bool {
        self.lock().engine.is_none()
    }

    /// Gives the card's memory back until the next recording, unless loading takes long here.
    pub fn rest(&self) {
        let mut state = self.lock();
        if state.load_seconds < LONG_LOAD_SECONDS {
            state.engine = None;
        }
    }

    /// Has the model back from a rest, while the speaker is still talking.
    pub fn wake(&self) -> Result<()> {
        self.awake().map(drop)
    }

    /// Prepares the prompt for `context`, so that the first dictation doesn't wait for it.
    pub fn warm_prompt(&self, context: Option<&str>, language: Option<&str>) -> Result<()> {
        self.prompt(context, language).map(drop)
    }

    /// The text of a whole recording, or of one still being made when `so_far` is kept from run to run.
    pub fn transcribe(
        &self,
        samples: &[f32],
        context: Option<&str>,
        language: Option<&str>,
        so_far: &SoFar,
    ) -> Result<Transcript> {
        let started = Instant::now();
        let prompt = self.prompt(context, language)?;
        let mut state = self.awake()?;
        let State { engine, expected, .. } = &mut *state;
        let engine = engine.as_mut().expect("awake() leaves the model loaded");
        let key = line_key(samples, &prompt);
        if expected.has(key) {
            let finished =
                |engine: &Engine, text, language: Option<&str>| self.finished(engine, text, language, started);
            if let Some(done) = expected.write(engine, key, &so_far.drop, finished)? {
                return Ok(Transcript { seconds: started.elapsed().as_secs_f64(), ..done });
            }
            if so_far.is_dropped() {
                return Ok(Transcript::default());
            }
        }
        let recording = Recording { pieces: long_audio::pieces(samples), prompt, language, so_far };
        // The engine has one set of places, which the lines of a file keep until they have ended.
        let parts = self.read_parts(engine, &recording, expected.is_empty())?;
        let (read, around) = parts.split_at(recording.pieces.len());
        Ok(assemble_transcript(read, around, language, started.elapsed().as_secs_f64()))
    }

    /// What every part came out as, up to where the recording was dropped. Parts nobody has read yet are read side by
    /// side when there are several. One that is being spoken goes by itself, as what it was a moment ago makes it quick.
    fn read_parts(
        &self,
        engine: &mut Engine,
        recording: &Recording,
        has_places: bool,
    ) -> Result<Vec<Option<Transcript>>> {
        let mut read = vec![None; 2 * recording.pieces.len() - 1];
        for (at, read) in read.iter_mut().enumerate() {
            *read = recording.known(at, &recording.sound(at));
        }
        if has_places && read.iter().take(recording.pieces.len()).filter(|part| part.is_none()).count() > 1 {
            self.read_side_by_side(engine, recording, &mut read)?;
        }
        for at in 0..read.len() {
            if at > 0 && recording.so_far.is_dropped() {
                break;
            }
            if read[at].is_none() && recording.is_wanted(at, &read) {
                read[at] = Some(self.read(engine, recording, at)?);
            }
        }
        Ok(read)
    }

    /// Leaves out what the engine can't write beside others.
    fn read_side_by_side(
        &self,
        engine: &mut Engine,
        recording: &Recording,
        read: &mut [Option<Transcript>],
    ) -> Result<()> {
        let (prefix, suffix) = &recording.prompt;
        let mut lines = engine.lines();
        let mut waiting = (0..read.len()).filter(|&at| read[at].is_none()).collect::<VecDeque<_>>();
        loop {
            while let Some(&at) = waiting.front() {
                let begun = match recording.is_wanted(at, read) {
                    true => lines.begin(at, &recording.sound(at), prefix, suffix)?,
                    false => Begun::Alone,
                };
                if begun == Begun::Full {
                    break;
                }
                waiting.pop_front();
            }
            let started = Instant::now();
            let Some((at, text)) = lines.next(&recording.so_far.drop)? else { return Ok(()) };
            if let Some(text) = text {
                let done = self.finished(lines.engine, text, recording.language, started);
                recording.keep(at, &recording.sound(at), &done);
                read[at] = Some(done);
            }
        }
    }

    /// One part by itself, with what it came out as before as the guess.
    fn read(&self, engine: &mut Engine, recording: &Recording, at: usize) -> Result<Transcript> {
        let (so_far, sound, (prefix, suffix)) = (recording.so_far, recording.sound(at), &recording.prompt);
        let started = Instant::now();
        let number = recording.number(at);
        let mut guess = so_far.kept().guesses.remove(&number).unwrap_or_default();
        let raw = engine.transcribe(&sound, prefix, suffix, &mut guess, &so_far.drop)?;
        so_far.kept().guesses.insert(number, guess);
        let done = self.finished(engine, raw, recording.language, started);
        if !so_far.is_dropped() {
            recording.keep(at, &sound, &done);
        }
        Ok(done)
    }

    fn finished(&self, engine: &Engine, raw: String, language: Option<&str>, started: Instant) -> Transcript {
        let (text, question_probability) = self.punctuated(engine, raw, language);
        let detected = roman_urdu::heard_language(&text);
        let text = roman_urdu::romanize(&text);
        let lang = language.map(str::to_owned).or_else(|| (!detected.is_empty()).then(|| detected.to_owned()));
        Transcript {
            text,
            question_probability,
            seconds: started.elapsed().as_secs_f64(),
            language: lang,
            ..Transcript::default()
        }
    }

    fn punctuated(&self, engine: &Engine, text: String, language: Option<&str>) -> (String, Option<f64>) {
        let Some(threshold) = self.question_threshold else { return (text, None) };
        let told = engine.punctuation_marks();
        if told.is_empty() || told == b"[]" {
            return (text, None);
        }
        let marks = Mark::parse_all(told);
        (marks::apply(&text, &marks, threshold, language), marks::final_question_probability(&text, &marks))
    }

    fn prompt(&self, context: Option<&str>, language: Option<&str>) -> Result<(Vec<i32>, Vec<i32>)> {
        let (prefix, suffix) = prompt::prompt_text(context, language);
        let [prefix, suffix] = self.tokens.of(&[&prefix, &suffix])?.try_into().expect("as many as there were texts");
        Ok((prefix, suffix))
    }

    fn awake(&self) -> Result<MutexGuard<'_, State>> {
        let mut state = self.lock();
        if state.engine.is_none() {
            let _mark = self.load_mark.as_ref().map(|m| m.loading());
            let (engine, load_seconds) = load(self.library, &self.packed).map_err(crate::EngineError::as_reload)?;
            state.engine = Some(engine);
            state.load_seconds = load_seconds;
            state.expected.begin_anew();
        }
        Ok(state)
    }

    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

impl crate::speech_engine::SpeechEngine for Qwen {
    fn transcribe(&self, samples: &[f32], options: &crate::speech_engine::TranscribeOptions<'_>) -> Result<Transcript> {
        let owned = SoFar::default();
        let so_far = options.so_far.unwrap_or(&owned);
        let language = options.language.filter(|code| prompt::language_name(code).is_some());
        Qwen::transcribe(self, samples, options.context, language, so_far)
    }

    fn takes_hint(&self) -> bool {
        true
    }

    fn warm_prompt(&self, context: Option<&str>, language: Option<&str>) -> Result<()> {
        let language = language.filter(|code| prompt::language_name(code).is_some());
        Qwen::warm_prompt(self, context, language)
    }

    fn rest(&self) {
        Qwen::rest(self);
    }

    fn is_resting(&self) -> bool {
        Qwen::is_resting(self)
    }

    fn packed_file(&self) -> Option<PathBuf> {
        Some(self.packed.clone())
    }

    fn lines_ahead(&self) -> usize {
        15
    }

    fn expect_lines(&self, lines: &[ExpectedLine]) {
        let mut next = Vec::with_capacity(lines.len());
        for line in lines {
            let language = line.language.as_deref().filter(|code| prompt::language_name(code).is_some());
            match self.prompt(line.context.as_deref(), language) {
                Ok(prompt) => next.push((line.samples.as_slice(), prompt, language)),
                Err(error) => return log::warn!("The lines ahead are written one by one: {error}"),
            }
        }
        let mut state = self.lock();
        let State { engine, expected, .. } = &mut *state;
        expected.replace(next);
        if lines.is_empty()
            && let Some(engine) = engine
        {
            engine.free_lines();
        }
    }

    fn device_info(&self) -> crate::speech_engine::DeviceInfo {
        crate::speech_engine::DeviceInfo {
            encoder_device: "GPU".into(),
            note: None,
            works_ahead: true,
            works_ahead_only_at_pauses: false,
            supports_alternatives: false,
        }
    }
}

fn load(library: Library, packed: &Path) -> Result<(Engine, f64)> {
    let started = Instant::now();
    let engine = library.load(packed)?;
    let seconds = started.elapsed().as_secs_f64();
    log::info!("Qwen3-ASR loaded in {seconds:.2}s | {}", String::from_utf8_lossy(engine.stats()));
    Ok((engine, seconds))
}

/// A recording cut into pieces, for one reading. Its parts are the pieces and then the sound around each cut between two.
struct Recording<'a> {
    pieces: Vec<&'a [f32]>,
    prompt: (Vec<i32>, Vec<i32>),
    language: Option<&'a str>,
    so_far: &'a SoFar,
}

impl Recording<'_> {
    fn sound(&self, at: usize) -> Cow<'_, [f32]> {
        match self.pieces.get(at) {
            Some(piece) => Cow::Borrowed(piece),
            None => Cow::Owned(long_audio::around(&self.pieces, at - self.pieces.len())),
        }
    }

    /// The sound around a cut is only read when the texts there can be mended with it, as far as they are known.
    fn is_wanted(&self, at: usize, read: &[Option<Transcript>]) -> bool {
        let Some(cut) = at.checked_sub(self.pieces.len()) else { return true };
        match (&read[cut], &read[cut + 1]) {
            (Some(before), Some(after)) => long_audio::can_mend(&before.text, &after.text),
            _ => true,
        }
    }

    fn known(&self, at: usize, sound: &[f32]) -> Option<Transcript> {
        self.so_far.kept().finished.get(&self.key(at, sound)).cloned()
    }

    fn keep(&self, at: usize, sound: &[f32], done: &Transcript) {
        self.so_far.kept().finished.insert(self.key(at, sound), done.clone());
    }

    fn key(&self, at: usize, sound: &[f32]) -> (i64, usize, u64) {
        (self.number(at), sound.len(), fingerprint(sound, &self.prompt))
    }

    /// The same for a part however long the recording has become: below zero for the sound around a cut.
    fn number(&self, at: usize) -> i64 {
        let cut = at.checked_sub(self.pieces.len());
        cut.map_or(at as i64, |cut| -1 - cut as i64)
    }
}

fn fingerprint(sound: &[f32], prompt: &(Vec<i32>, Vec<i32>)) -> u64 {
    audio_fingerprint(sound, prompt)
}

fn assemble_transcript(
    read: &[Option<Transcript>],
    around: &[Option<Transcript>],
    language: Option<&str>,
    seconds: f64,
) -> Transcript {
    let question_probability = read.iter().flatten().rev().find_map(|part| part.question_probability);
    let detected_language = language
        .map(str::to_owned)
        .or_else(|| read.iter().flatten().find_map(|part| part.language.clone()).filter(|l| !l.is_empty()));
    let mut texts: Vec<String> = read.iter().map_while(Option::as_ref).map(|part| part.text.clone()).collect();
    for (at, heard) in around.iter().enumerate() {
        if let Some(heard) = heard.as_ref().filter(|_| at + 1 < texts.len()) {
            long_audio::mend(&mut texts, at, &heard.text);
        }
    }
    texts.retain(|text| !text.is_empty());
    Transcript {
        text: texts.join(" "),
        question_probability,
        seconds,
        language: detected_language,
        ..Transcript::default()
    }
}

#[cfg(test)]
mod tests {
    use crate::SAMPLE_RATE;
    use crate::qasr::stand_in;
    use crate::speech_engine::{SpeechEngine, TranscribeOptions};

    use super::*;

    const TOKENIZER: &str = r#"{"version": "1.0", "added_tokens": [], "normalizer": null, "post_processor": null,
        "pre_tokenizer": {"type": "Whitespace"}, "decoder": null,
        "model": {"type": "WordLevel", "vocab": {"?": 0, "system": 1}, "unk_token": "?"}}"#;

    /// Qwen with a model that isn't there, and how many samples that was given at a time.
    fn with_stand_in(name: &str, side_by_side: bool) -> (Qwen, stand_in::Heard) {
        let folder = std::env::temp_dir().join(format!("skryb-qwen-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        std::fs::write(folder.join("tokenizer.json"), TOKENIZER).unwrap();
        let heard = stand_in::Heard::default();
        let engine = Some(stand_in::engine(&heard, side_by_side));
        let qwen = Qwen {
            library: stand_in::library(),
            packed: PathBuf::new(),
            question_threshold: None,
            load_mark: None,
            state: Mutex::new(State { engine, load_seconds: 0.0, expected: Expected::default() }),
            tokens: Tokens::new(folder.join("tokenizer.json"), None),
        };
        Qwen::warm_prompt(&qwen, None, Some("en")).unwrap();
        std::fs::remove_dir_all(&folder).unwrap();
        (qwen, heard)
    }

    fn lines(count: usize) -> Vec<ExpectedLine> {
        let line = |at: usize| ExpectedLine {
            samples: vec![0.1; (at + 1) * SAMPLE_RATE],
            context: None,
            language: Some("en".into()),
        };
        (0..count).map(line).collect()
    }

    fn read(qwen: &Qwen, line: &ExpectedLine) -> String {
        let options = TranscribeOptions { language: line.language.as_deref(), ..Default::default() };
        SpeechEngine::transcribe(qwen, &line.samples, &options).unwrap().text
    }

    #[test]
    fn the_lines_of_a_file_are_written_beside_each_other() {
        let (qwen, heard) = with_stand_in("lines", true);
        let lines = lines(stand_in::PLACES + 4);
        for at in 0..lines.len() {
            qwen.expect_lines(&lines[at..]);
            assert_eq!(read(&qwen, &lines[at]), at.to_string(), "each gets its own text");
        }
        assert!(heard.lock().unwrap().is_empty(), "none is read by itself");
        qwen.expect_lines(&[]);
        assert_eq!(read(&qwen, &lines[0]), "heard", "nobody expects it any more");
    }

    #[test]
    fn a_line_goes_by_itself_where_the_card_has_no_room_for_several() {
        let (qwen, heard) = with_stand_in("alone", false);
        let lines = lines(3);
        qwen.expect_lines(&lines);
        assert_eq!(read(&qwen, &lines[0]), "heard");
        assert_eq!(*heard.lock().unwrap(), [SAMPLE_RATE]);
    }

    #[test]
    fn a_long_dictation_between_the_lines_of_a_file_leaves_them_their_places() {
        let (qwen, heard) = with_stand_in("between", true);
        let lines = lines(4);
        qwen.expect_lines(&lines);
        assert_eq!(read(&qwen, &lines[0]), "0");
        let dictation = vec![0.2; 80 * SAMPLE_RATE];
        let options = TranscribeOptions { language: Some("en"), ..Default::default() };
        assert_eq!(SpeechEngine::transcribe(&qwen, &dictation, &options).unwrap().text, "heard heard heard");
        assert_eq!(heard.lock().unwrap().iter().sum::<usize>(), dictation.len());
        assert_eq!(read(&qwen, &lines[3]), "3");
    }

    #[test]
    fn a_waiting_dictation_ends_the_line_under_way() {
        let (qwen, heard) = with_stand_in("dropped", true);
        let lines = lines(3);
        qwen.expect_lines(&lines);
        let so_far = SoFar::default();
        so_far.set_dropped(true);
        let options = TranscribeOptions { language: Some("en"), so_far: Some(&so_far), ..Default::default() };
        assert_eq!(SpeechEngine::transcribe(&qwen, &lines[0].samples, &options).unwrap().text, "");
        assert!(heard.lock().unwrap().is_empty());
        assert_eq!(read(&qwen, &lines[0]), "0", "it is written once its turn comes again");
    }

    #[test]
    fn assemble_transcript_preserves_detected_language_when_requested_language_is_none() {
        let part = Transcript::new("kya haal hai", Some("hi"), 1.0, 0.2);
        let out = assemble_transcript(&[Some(part)], &[], None, 0.2);
        assert_eq!(out.text, "kya haal hai");
        assert_eq!(out.language.as_deref(), Some("hi"), "must keep language detected by finished()");

        // Explicit language still takes precedence when provided.
        let part2 = Transcript::new("hello", Some("hi"), 1.0, 0.1);
        let out2 = assemble_transcript(&[Some(part2)], &[], Some("en"), 0.1);
        assert_eq!(out2.language.as_deref(), Some("en"));
    }
}
