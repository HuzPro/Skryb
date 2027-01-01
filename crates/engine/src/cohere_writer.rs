//! Decoding logic for Cohere Transcribe 2.0: speculative drafts, BPE hotword trie, VAD gating,
//! lost-sentence recovery, auto language switching, hesitation comma cleanup, and single-word beam alternatives.

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, LazyLock, Mutex, PoisonError};

use regex::Regex;

use crate::loops::is_looping;
use crate::speculative_draft::Draft;

pub const LANGUAGES: [&str; 14] = ["ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh"];

const SURE_OF_A_LANGUAGE: f64 = 0.99;
const LONG_ENOUGH: usize = 47;
const SPOKEN_HERE: usize = 94;
const DOUBTED: f64 = -0.25;
const FEWEST_STEPS: usize = 5;
/// Maximum generated tokens inside the 512-token context window.
pub const MOST_WRITTEN: usize = 442;
const IN_ONE_PASS: usize = 32;
const LONGEST_NAME: usize = 60;
const NAME_START: f32 = 5.0;
const LOWEST_LIMIT: usize = 8;
const HIGHEST_LIMIT: usize = 20;
const NOT_AGAIN_WITHIN: usize = 8;
const DOUBT: f64 = 0.0001;
const MAYBE_A_VOICE: f32 = 0.3;
const SURELY_A_VOICE: f32 = 0.8;
const FEWEST_WINDOWS: usize = 12;
const SURE_OF_SILENCE: f64 = 0.998;
const FEWEST_WORDS: usize = 4;
const WORD_MARK: char = '\u{2581}';
const WORD_MARK_STR: &str = "\u{2581}";
const NO_COMMA_THERE: f64 = 3.0;
const ENDINGS: [&str; 5] = ["s", "es", "ed", "er", "ing"];

const ALT_EDGES: &[char] = &[
    ' ', '\t', '\r', '\n', '.', ',', ';', ':', '!', '?', '"', '\'', '(', ')', '[', ']', '{', '}', '-', '。', '\u{2026}',
];
const ALT_PUNCT: [&str; 4] = [".", "?", "!", "..."];
const ALT_BEAM_WIDTH: usize = 12;
const ALT_MAX_TOKENS: usize = 6;
const ALT_TOP_EXPAND: usize = 8;
const ALT_MIN_EOS_DELTA: f64 = -5.5;
const ALT_EOS_WEIGHT: f64 = 0.25;
const ALT_MAX_GAP: f64 = 14.0;

static CONTROL_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^(?:<\|.*\|>|<unk>|<pad>)$").unwrap());
static LANGUAGE_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^<\|([a-z]{2}|unklang)\|>$").unwrap());
static RAW_BYTE_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^<0x([0-9A-F]{2})>$").unwrap());
static HESITATION_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(?i)^\u{2581}?(?:um|uh)$").unwrap());
static WORD_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"[\u{3040}-\u{30ff}\u{3400}-\u{9fff}]|[\w'\u{2019}-]+").unwrap());
static ALT_WORD_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^[A-Za-z0-9][A-Za-z0-9'\u{2019}-]*$").unwrap());
static ALT_CONT_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^[A-Za-z0-9'\u{2019}-]+$").unwrap());

/// One decoder pass request: read `tokens` starting at KV position `start`, returning scores for the last `wanted` tokens.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Asked {
    pub tokens: Vec<i32>,
    pub start: usize,
    pub wanted: usize,
}

/// Output of one Cohere decode call.
#[derive(Clone, Debug, PartialEq)]
pub struct Written {
    pub tokens: Vec<i32>,
    pub language: Option<String>,
    pub unsure: bool,
    pub draft: Vec<i32>,
    pub log_chance: f64,
    pub steps: usize,
    pub language_chance: f64,
}

impl Default for Written {
    fn default() -> Self {
        Self {
            tokens: Vec::new(),
            language: None,
            unsure: false,
            draft: Vec::new(),
            log_chance: 0.0,
            steps: 0,
            language_chance: 1.0,
        }
    }
}

/// Compiled hotword table for fast per-step candidate filtering.
#[derive(Clone, Debug, Default)]
pub struct Listed {
    names: Vec<(Vec<i32>, usize)>,
    firsts: Vec<Vec<usize>>,
}

impl Listed {
    /// Returns every hotword whose starting piece scores within `5.0` of the step's top score.
    pub fn likely(&self, scores: &[f32]) -> Vec<(Vec<i32>, usize)> {
        if self.names.is_empty() || scores.is_empty() {
            return Vec::new();
        }
        let max_score = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let floor = max_score - NAME_START;
        let mut out = Vec::new();
        for (idx, first_tokens) in self.firsts.iter().enumerate() {
            let best_start =
                first_tokens.iter().filter_map(|&tok| scores.get(tok).copied()).fold(f32::NEG_INFINITY, f32::max);
            if best_start >= floor {
                out.push(self.names[idx].clone());
            }
        }
        out
    }
}

/// Shared vocabulary tables and state for Cohere decoding.
pub struct CohereWriter {
    names: Vec<String>,
    listed: Listed,
    vocab: Arc<WriterVocab>,
    spoken_here: Arc<Mutex<HashSet<i32>>>,
}

struct WriterVocab {
    tokens: HashMap<String, i32>,
    bytes: Vec<Vec<u8>>,
    end: i32,
    verbatim: i32,
    clean: i32,
    no_words: Vec<i32>,
    no_words_set: HashSet<i32>,
    languages: Vec<(i32, String)>,
    languages_map: HashMap<i32, String>,
    spoken: HashMap<String, i32>,
    starts_word: HashSet<i32>,
    comma: Option<i32>,
    hesitations: HashSet<i32>,
    goes_on: HashSet<i32>,
    single_word_masks: Mutex<Option<WordBeamMasks>>,
}

#[derive(Clone)]
struct WordBeamMasks {
    first: Vec<bool>,
    cont: Vec<bool>,
    punct: HashSet<i32>,
}

/// Next action of a step-driven decode machine.
pub enum Step {
    Ask(Asked),
    Done(Written),
}

impl CohereWriter {
    pub fn new(pieces: &[String]) -> crate::Result<Self> {
        let mut tokens = HashMap::with_capacity(pieces.len());
        let mut bytes = Vec::with_capacity(pieces.len());
        for (idx, piece) in pieces.iter().enumerate() {
            tokens.insert(piece.clone(), idx as i32);
            bytes.push(as_bytes(piece));
        }
        let need = |name: &str| {
            tokens
                .get(name)
                .copied()
                .ok_or_else(|| crate::EngineError::new(format!("Cohere vocabulary is missing {name}")))
        };
        let end = need("<|endoftext|>")?;
        let verbatim = need("<|verbatim|>")?;
        let clean = need("<|clean|>")?;

        let mut no_words = Vec::new();
        let mut no_words_set = HashSet::new();
        let mut languages = Vec::new();
        let mut languages_map = HashMap::new();
        let mut spoken = HashMap::new();
        let mut starts_word = HashSet::new();
        let mut hesitations = HashSet::new();
        let mut goes_on = HashSet::new();

        for (idx, piece) in pieces.iter().enumerate() {
            let tok = idx as i32;
            let is_ctrl = CONTROL_RE.is_match(piece);
            if piece == WORD_MARK_STR || is_ctrl {
                no_words.push(tok);
                no_words_set.insert(tok);
            }
            if let Some(caps) = LANGUAGE_RE.captures(piece) {
                let code = caps[1].to_owned();
                languages.push((tok, code.clone()));
                languages_map.insert(tok, code);
            }
            if !is_ctrl && !RAW_BYTE_RE.is_match(piece) {
                spoken.insert(piece.clone(), tok);
                if piece.starts_with(WORD_MARK) {
                    starts_word.insert(tok);
                }
                if HESITATION_RE.is_match(piece) {
                    hesitations.insert(tok);
                }
                if piece.chars().next().is_some_and(char::is_alphabetic) && !ENDINGS.contains(&piece.as_str()) {
                    goes_on.insert(tok);
                }
            }
        }
        let comma = tokens.get(",").copied();

        Ok(Self {
            names: Vec::new(),
            listed: Listed::default(),
            vocab: Arc::new(WriterVocab {
                tokens,
                bytes,
                end,
                verbatim,
                clean,
                no_words,
                no_words_set,
                languages,
                languages_map,
                spoken,
                starts_word,
                comma,
                hesitations,
                goes_on,
                single_word_masks: Mutex::new(None),
            }),
            spoken_here: Arc::new(Mutex::new(HashSet::new())),
        })
    }

    pub fn names(&self) -> &[String] {
        &self.names
    }

    pub fn listed(&self) -> Listed {
        self.listed.clone()
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab.bytes.len()
    }

    /// Builds the 6-token prompt (`▁`, `<|startofcontext|>`, `<|startoftranscript|>`, `<|pnc|>`, mode, lang).
    pub fn prompt(&self, language: Option<&str>, clean: bool) -> Vec<i32> {
        let mode = if clean { "<|clean|>" } else { "<|verbatim|>" };
        let lang_code = language.filter(|l| LANGUAGES.contains(l)).unwrap_or("unklang");
        let lang_tok = format!("<|{lang_code}|>");
        [WORD_MARK_STR, "<|startofcontext|>", "<|startoftranscript|>", "<|pnc|>", mode, &lang_tok]
            .into_iter()
            .filter_map(|part| self.vocab.tokens.get(part).copied())
            .collect()
    }

    /// Decodes a token sequence back to UTF-8 text.
    pub fn text(&self, tokens: &[i32]) -> String {
        self.vocab.text(tokens)
    }

    /// Compiles hotwords to listen for on subsequent decodes.
    pub fn listen_for(&mut self, names: &[String]) {
        self.names = names.to_vec();
        let mut seen = HashSet::new();
        let mut compiled_names = Vec::new();
        let mut compiled_firsts = Vec::new();

        for name in names {
            let mut spelled = String::new();
            for word in name.split_whitespace() {
                spelled.push(WORD_MARK);
                spelled.push_str(word);
            }
            let char_len = spelled.chars().count();
            if char_len == 0 || char_len > LONGEST_NAME || !seen.insert(spelled.clone()) {
                continue;
            }
            let Some(cut) = self.cut(&spelled) else { continue };
            if cut.len() > LONGEST_NAME {
                continue;
            }
            let mut firsts = Vec::new();
            for (byte_end, _) in spelled.char_indices().skip(1).chain(std::iter::once((spelled.len(), '\0'))) {
                if let Some(&tok) = self.vocab.spoken.get(&spelled[..byte_end]) {
                    firsts.push(tok as usize);
                }
            }
            if firsts.is_empty() {
                continue;
            }
            let limit = char_len.clamp(LOWEST_LIMIT, HIGHEST_LIMIT);
            compiled_names.push((cut, limit));
            compiled_firsts.push(firsts);
        }

        self.listed = Listed { names: compiled_names, firsts: compiled_firsts };
    }

    /// Decodes one clip to completion using `read(tokens, start, wanted) -> flattened [wanted * vocab] f32`.
    pub fn write<R, D, V>(
        &self,
        mut read: R,
        prompt: Vec<i32>,
        budget: usize,
        draft: &[i32],
        dropped: D,
        voice: V,
    ) -> Written
    where
        R: FnMut(&[i32], usize, usize) -> Vec<f32>,
        D: Fn() -> bool + Send,
        V: FnMut() -> Vec<f32> + Send,
    {
        let (mut machine, mut step) = self.steps(prompt, budget, voice, self.listed.clone(), draft, dropped);
        loop {
            match step {
                Step::Done(written) => return written,
                Step::Ask(asked) => {
                    let scores = read(&asked.tokens, asked.start, asked.wanted);
                    step = machine.resume(&scores);
                }
            }
        }
    }

    /// Starts a step-driven decode machine so batched multi-line engines can interleave passes across lines.
    pub fn steps<'a, D, V>(
        &self,
        prompt: Vec<i32>,
        budget: usize,
        voice: V,
        listed: Listed,
        draft: &[i32],
        dropped: D,
    ) -> (WriterMachine<'a>, Step)
    where
        D: Fn() -> bool + Send + 'a,
        V: FnMut() -> Vec<f32> + Send + 'a,
    {
        WriterMachine::start(
            Arc::clone(&self.vocab),
            Arc::clone(&self.spoken_here),
            prompt,
            budget,
            draft,
            listed,
            Box::new(dropped),
            Box::new(voice),
        )
    }

    /// Ranked single-word beam alternatives for a short already-listened clip.
    pub fn single_word_alternatives<R, D>(
        &self,
        mut read: R,
        prompt: &[i32],
        limit: usize,
        beam_width: usize,
        max_tokens: usize,
        dropped: D,
    ) -> Vec<String>
    where
        R: FnMut(&[i32], usize, usize) -> Vec<f32>,
        D: Fn() -> bool,
    {
        if dropped() || limit == 0 {
            return Vec::new();
        }
        let masks = self.vocab.word_beam_masks();
        let row0 = read(prompt, 0, 1);
        let lp0 = log_softmax(&row0);
        let plen = prompt.len();

        #[derive(Clone)]
        struct Beam {
            sort_score: f64,
            word_score: f64,
            tokens: Vec<i32>,
            ended_punct: bool,
            punct_lp: f64,
        }

        let mut first_scored: Vec<(f64, i32)> = lp0
            .iter()
            .enumerate()
            .filter(|&(i, &v)| masks.first[i] && v.is_finite())
            .map(|(i, &v)| (v, i as i32))
            .collect();
        first_scored.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

        let mut beams: Vec<Beam> = first_scored
            .into_iter()
            .take(beam_width)
            .map(|(score, tid)| Beam {
                sort_score: score,
                word_score: score,
                tokens: vec![tid],
                ended_punct: false,
                punct_lp: 0.0,
            })
            .collect();

        let mut finished: Vec<(f64, f64, Vec<i32>)> = Vec::new();

        for _ in 1..max_tokens {
            if beams.is_empty() || dropped() {
                break;
            }
            let mut next_beams = Vec::new();
            for beam in &beams {
                if dropped() {
                    break;
                }
                let raw = read(&beam.tokens, plen, 1);
                let lp = log_softmax(&raw);
                if beam.ended_punct {
                    let terminal_delta = beam.punct_lp + lp[self.vocab.end as usize];
                    if terminal_delta >= ALT_MIN_EOS_DELTA {
                        finished.push((
                            beam.word_score + ALT_EOS_WEIGHT * terminal_delta,
                            beam.word_score,
                            beam.tokens.clone(),
                        ));
                    }
                    continue;
                }

                let mut candidates: Vec<(f64, i32)> = lp
                    .iter()
                    .enumerate()
                    .filter(|&(i, &v)| masks.cont[i] && v.is_finite())
                    .map(|(i, &v)| (v, i as i32))
                    .collect();
                candidates.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

                let mut best_punct: Option<(f64, i32)> = None;
                for (step_lp, tid) in candidates.into_iter().take(ALT_TOP_EXPAND) {
                    if tid == self.vocab.end {
                        if step_lp >= ALT_MIN_EOS_DELTA {
                            finished.push((
                                beam.word_score + ALT_EOS_WEIGHT * step_lp,
                                beam.word_score,
                                beam.tokens.clone(),
                            ));
                        }
                    } else if masks.punct.contains(&tid) {
                        if step_lp >= ALT_MIN_EOS_DELTA && best_punct.is_none_or(|(best, _)| step_lp > best) {
                            best_punct = Some((step_lp, tid));
                        }
                    } else {
                        let new_word_score = beam.word_score + step_lp;
                        let mut toks = beam.tokens.clone();
                        toks.push(tid);
                        next_beams.push(Beam {
                            sort_score: new_word_score,
                            word_score: new_word_score,
                            tokens: toks,
                            ended_punct: false,
                            punct_lp: 0.0,
                        });
                    }
                }
                if let Some((p_lp, p_tid)) = best_punct {
                    let mut toks = beam.tokens.clone();
                    toks.push(p_tid);
                    next_beams.push(Beam {
                        sort_score: beam.word_score + ALT_EOS_WEIGHT * p_lp,
                        word_score: beam.word_score,
                        tokens: toks,
                        ended_punct: true,
                        punct_lp: p_lp,
                    });
                }
            }
            next_beams.sort_by(|a, b| b.sort_score.total_cmp(&a.sort_score));
            next_beams.truncate(beam_width);
            beams = next_beams;
        }

        finished.sort_by(|a, b| b.0.total_cmp(&a.0));
        let Some(best_word_score) = finished.iter().map(|item| item.1).reduce(f64::max) else {
            return Vec::new();
        };

        let mut seen = HashSet::new();
        let mut results = Vec::new();
        for (_ranked, word_score, tokens) in finished {
            if word_score < best_word_score - ALT_MAX_GAP {
                continue;
            }
            let cleaned = self.text(&tokens).trim_matches(ALT_EDGES).to_owned();
            let key = cleaned.to_lowercase();
            if key.is_empty() || !seen.insert(key) || !ALT_WORD_RE.is_match(&cleaned) {
                continue;
            }
            results.push(cleaned);
            if results.len() >= limit {
                break;
            }
        }
        results
    }

    pub fn default_single_word_alternatives<R, D>(
        &self,
        read: R,
        prompt: &[i32],
        limit: usize,
        dropped: D,
    ) -> Vec<String>
    where
        R: FnMut(&[i32], usize, usize) -> Vec<f32>,
        D: Fn() -> bool,
    {
        self.single_word_alternatives(read, prompt, limit, ALT_BEAM_WIDTH, ALT_MAX_TOKENS, dropped)
    }

    fn cut(&self, text: &str) -> Option<Vec<i32>> {
        let mut parts: Vec<String> = Vec::new();
        for ch in text.chars() {
            let mut buf = [0u8; 4];
            let s = ch.encode_utf8(&mut buf);
            if self.vocab.spoken.contains_key(s) {
                parts.push(s.to_owned());
            } else {
                for &b in s.as_bytes() {
                    parts.push(format!("<0x{b:02X}>"));
                }
            }
        }
        loop {
            let mut best: Option<(i32, usize)> = None;
            for at in 0..parts.len().saturating_sub(1) {
                let merged = format!("{}{}", parts[at], parts[at + 1]);
                if let Some(&id) = self.vocab.spoken.get(&merged)
                    && best.is_none_or(|(best_id, _)| id < best_id)
                {
                    best = Some((id, at));
                }
            }
            let Some((_, at)) = best else { break };
            let merged = format!("{}{}", parts[at], parts[at + 1]);
            parts.splice(at..at + 2, std::iter::once(merged));
        }
        parts.into_iter().map(|p| self.vocab.tokens.get(&p).copied()).collect()
    }
}

impl WriterVocab {
    fn text(&self, tokens: &[i32]) -> String {
        let mut raw = Vec::new();
        for &tok in tokens {
            if let Some(piece) = self.bytes.get(tok as usize) {
                raw.extend_from_slice(piece);
            }
        }
        String::from_utf8_lossy(&raw).trim().to_owned()
    }

    fn surely_named(&self, scores: &[f32]) -> (Option<i32>, HashMap<i32, f64>) {
        if self.languages.is_empty() {
            return (None, HashMap::new());
        }
        let max_s = self.languages.iter().map(|(tok, _)| scores[*tok as usize]).fold(f32::NEG_INFINITY, f32::max);
        let mut sum = 0.0_f64;
        let mut exps = Vec::with_capacity(self.languages.len());
        for (tok, _) in &self.languages {
            let e = f64::from(scores[*tok as usize] - max_s).exp();
            sum += e;
            exps.push((*tok, e));
        }
        let mut likely = HashMap::with_capacity(exps.len());
        let mut best_tok = exps[0].0;
        let mut best_p = -1.0_f64;
        for (tok, e) in exps {
            let p = e / sum;
            likely.insert(tok, p);
            if p > best_p {
                best_p = p;
                best_tok = tok;
            }
        }
        let code = self.languages_map.get(&best_tok).map(String::as_str);
        let named = if code.is_some_and(|c| LANGUAGES.contains(&c)) && best_p > SURE_OF_A_LANGUAGE {
            Some(best_tok)
        } else {
            None
        };
        (named, likely)
    }

    fn sure_of_silence(&self, scores: &[f32]) -> f64 {
        let max_s = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let total: f64 = scores.iter().map(|&s| f64::from(s - max_s).exp()).sum();
        let no_word_sum: f64 = self.no_words.iter().map(|&t| f64::from(scores[t as usize] - max_s).exp()).sum();
        no_word_sum / total
    }

    fn without_spare_commas(&self, written: &[i32], halts: &HashMap<usize, Vec<f32>>) -> Vec<i32> {
        let Some(comma) = self.comma else { return written.to_vec() };
        let mut spare = HashSet::new();
        for &at in halts.keys() {
            if at == 0 || !halts.contains_key(&(at - 1)) || written[at - 1] != comma || written[at] == comma {
                continue;
            }
            let Some(next_word) = (at..written.len()).find(|place| !halts.contains_key(place)) else {
                continue;
            };
            let target = written[next_word];
            let without = log_chance(&halts[&(at - 1)], target);
            let behind = log_chance(&halts[&at], target);
            if without - behind > NO_COMMA_THERE {
                for (place, &tok) in written.iter().enumerate().take(next_word).skip(at - 1) {
                    if tok == comma {
                        spare.insert(place);
                    }
                }
            }
        }
        written.iter().enumerate().filter_map(|(i, &tok)| (!spare.contains(&i)).then_some(tok)).collect()
    }

    fn word_beam_masks(&self) -> WordBeamMasks {
        let mut guard = self.single_word_masks.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(existing) = guard.as_ref() {
            return existing.clone();
        }
        let n = self.bytes.len();
        let mut first = vec![false; n];
        let mut cont = vec![false; n];
        let mut punct = HashSet::new();
        for (tid, raw) in self.bytes.iter().enumerate() {
            let tid_i32 = tid as i32;
            if tid_i32 == self.end {
                cont[tid] = true;
                continue;
            }
            if self.no_words_set.contains(&tid_i32) {
                continue;
            }
            let piece = String::from_utf8_lossy(raw);
            if ALT_PUNCT.contains(&piece.as_ref()) {
                cont[tid] = true;
                punct.insert(tid_i32);
                continue;
            }
            if !piece.is_ascii() {
                continue;
            }
            let stripped = piece.trim_start_matches(' ');
            if stripped.is_empty()
                || (stripped.len() >= 3
                    && stripped.chars().all(|c| !c.is_ascii_lowercase())
                    && stripped.chars().any(|c| c.is_ascii_uppercase()))
            {
                continue;
            }
            if piece.starts_with(' ') && ALT_WORD_RE.is_match(stripped) {
                first[tid] = true;
            } else if !piece.starts_with(' ') && ALT_CONT_RE.is_match(&piece) {
                cont[tid] = true;
            }
        }
        let built = WordBeamMasks { first, cont, punct };
        *guard = Some(built.clone());
        built
    }
}

enum OuterPhase {
    Initial,
    CleanCheck(Written),
    RetryWords(Written),
}

struct InnerState {
    prompt: Vec<i32>,
    again: bool,
    ahead: Draft,
    written: Vec<i32>,
    steps: Vec<f64>,
    halts: HashMap<usize, Vec<f32>>,
    held: usize,
    language_chance: f64,
    phase: InnerPhase,
}

enum InnerPhase {
    AwaitBatch {
        guesses: Vec<i32>,
        began: usize,
        opening: bool,
    },
    AwaitName {
        guesses: Vec<i32>,
        began: usize,
        rows: Vec<Vec<f32>>,
        row_idx: usize,
        likely: Vec<(Vec<i32>, usize)>,
        cand_idx: usize,
        best_name: Vec<i32>,
        cheapest: f64,
        current_cost: f64,
        current_name: Vec<i32>,
        current_limit: usize,
        fallback_best: i32,
    },
}

/// Resumable state machine matching `CohereWriter.steps`.
pub struct WriterMachine<'a> {
    vocab: Arc<WriterVocab>,
    spoken_here: Arc<Mutex<HashSet<i32>>>,
    orig_prompt: Vec<i32>,
    budget: usize,
    listed: Listed,
    dropped: Box<dyn Fn() -> bool + Send + 'a>,
    voice_fn: Box<dyn FnMut() -> Vec<f32> + Send + 'a>,
    voice_cached: Option<Vec<f32>>,
    outer: OuterPhase,
    inner: InnerState,
}

impl<'a> WriterMachine<'a> {
    #[allow(clippy::too_many_arguments)]
    fn start(
        vocab: Arc<WriterVocab>,
        spoken_here: Arc<Mutex<HashSet<i32>>>,
        prompt: Vec<i32>,
        budget: usize,
        draft: &[i32],
        listed: Listed,
        dropped: Box<dyn Fn() -> bool + Send + 'a>,
        voice_fn: Box<dyn FnMut() -> Vec<f32> + Send + 'a>,
    ) -> (Self, Step) {
        let inner = InnerState::new(prompt.clone(), draft, vocab.end, false);
        let mut machine = Self {
            vocab,
            spoken_here,
            orig_prompt: prompt,
            budget,
            listed,
            dropped,
            voice_fn,
            voice_cached: None,
            outer: OuterPhase::Initial,
            inner,
        };
        let step = machine.begin_inner_loop();
        (machine, step)
    }

    /// Feeds the `[wanted, vocab_size]` flat score buffer for the last [`Step::Ask`].
    pub fn resume(&mut self, flat_scores: &[f32]) -> Step {
        let v = self.vocab.bytes.len();
        let rows: Vec<Vec<f32>> = flat_scores.chunks_exact(v).map(|c| c.to_vec()).collect();
        let outcome = self.advance_inner(rows);
        match outcome {
            InnerOutcome::Ask(asked) => Step::Ask(asked),
            InnerOutcome::Finished(written) => self.finish_outer(written),
        }
    }

    fn voice(&mut self) -> &[f32] {
        if self.voice_cached.is_none() {
            self.voice_cached = Some((self.voice_fn)());
        }
        self.voice_cached.as_deref().unwrap()
    }

    fn voice_windows_above(&mut self, threshold: f32) -> usize {
        self.voice().iter().filter(|&&v| v > threshold).count()
    }

    fn voice_max(&mut self) -> f32 {
        self.voice().iter().copied().fold(0.0_f32, f32::max)
    }

    fn counts_language(&mut self, language: i32) -> bool {
        let windows = self.voice_windows_above(SURELY_A_VOICE);
        let mut spoken = self.spoken_here.lock().unwrap_or_else(PoisonError::into_inner);
        if windows >= SPOKEN_HERE {
            spoken.insert(language);
        }
        let needed = if spoken.contains(&language) { FEWEST_WINDOWS } else { LONG_ENOUGH };
        windows >= needed
    }

    fn begin_inner_loop(&mut self) -> Step {
        match self.next_batch_request() {
            InnerOutcome::Ask(a) => Step::Ask(a),
            InnerOutcome::Finished(w) => self.finish_outer(w),
        }
    }

    fn finish_outer(&mut self, written: Written) -> Step {
        match std::mem::replace(&mut self.outer, OuterPhase::Initial) {
            OuterPhase::Initial => {
                if !self.vocab.text(&written.tokens).is_empty()
                    || (self.dropped)()
                    || self.voice_windows_above(SURELY_A_VOICE) < FEWEST_WINDOWS
                {
                    return Step::Done(written);
                }
                if self.orig_prompt.contains(&self.vocab.clean) {
                    let verbatim_prompt: Vec<i32> = self
                        .orig_prompt
                        .iter()
                        .map(|&t| if t == self.vocab.clean { self.vocab.verbatim } else { t })
                        .collect();
                    self.outer = OuterPhase::CleanCheck(written);
                    self.inner = InnerState::new(verbatim_prompt, &[], self.vocab.end, false);
                    return self.begin_inner_loop();
                }
                self.outer = OuterPhase::RetryWords(written);
                self.inner = InnerState::new(self.orig_prompt.clone(), &[], self.vocab.end, true);
                self.begin_inner_loop()
            }
            OuterPhase::CleanCheck(orig_written) => {
                if !self.vocab.text(&written.tokens).is_empty() {
                    return Step::Done(orig_written);
                }
                self.outer = OuterPhase::RetryWords(orig_written);
                self.inner = InnerState::new(self.orig_prompt.clone(), &[], self.vocab.end, true);
                self.begin_inner_loop()
            }
            OuterPhase::RetryWords(orig_written) => {
                let text = self.vocab.text(&written.tokens).to_lowercase();
                let unique_words: HashSet<&str> = WORD_RE.find_iter(&text).map(|m| m.as_str()).collect();
                if unique_words.len() >= FEWEST_WORDS { Step::Done(written) } else { Step::Done(orig_written) }
            }
        }
    }

    fn next_batch_request(&mut self) -> InnerOutcome {
        if (self.dropped)() {
            return InnerOutcome::Finished(self.inner.so_far(&self.vocab));
        }
        let guesses = self.inner.ahead.propose(IN_ONE_PASS);
        let began = self.inner.written.len();
        let opening = self.inner.held == 0;
        let wanted = usize::from(opening) + 1 + guesses.len();
        let asked = self.inner.read_behind(&guesses, wanted);
        self.inner.phase = InnerPhase::AwaitBatch { guesses, began, opening };
        InnerOutcome::Ask(asked)
    }

    fn advance_inner(&mut self, mut rows: Vec<Vec<f32>>) -> InnerOutcome {
        let phase = std::mem::replace(
            &mut self.inner.phase,
            InnerPhase::AwaitBatch { guesses: Vec::new(), began: 0, opening: false },
        );
        match phase {
            InnerPhase::AwaitBatch { guesses, began, opening } => {
                if opening {
                    let (named, likely) = self.vocab.surely_named(&rows[0]);
                    let last_prompt = *self.inner.prompt.last().unwrap_or(&-1);
                    if let Some(named_tok) = named
                        && named_tok != last_prompt
                        && self.counts_language(named_tok)
                    {
                        if let Some(last) = self.inner.prompt.last_mut() {
                            *last = named_tok;
                        }
                        self.inner.held = self.inner.prompt.len() - 1;
                        self.inner.language_chance = *likely.get(&named_tok).unwrap_or(&1.0);
                        return self.next_batch_request();
                    }
                    self.inner.language_chance = *likely.get(&last_prompt).unwrap_or(&1.0);
                    rows.remove(0);
                }
                self.inner.held += guesses.len();
                self.process_batch_rows(guesses, began, rows, 0)
            }
            InnerPhase::AwaitName {
                guesses,
                began,
                rows: batch_rows,
                row_idx,
                likely,
                cand_idx,
                mut best_name,
                mut cheapest,
                current_cost,
                current_name,
                current_limit,
                fallback_best,
            } => {
                let mut total_cost = current_cost;
                for (row, &tok) in rows.iter().zip(current_name.iter().skip(1)) {
                    let row_max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    total_cost += f64::from(row_max - row[tok as usize]);
                }
                let most = (current_limit as f64).min(cheapest);
                let after_best = rows.last().map_or(-1, |r| argmax(r));
                if total_cost < most && !self.vocab.goes_on.contains(&after_best) {
                    best_name = current_name;
                    cheapest = total_cost;
                }
                self.eval_next_name_candidate(
                    guesses,
                    began,
                    batch_rows,
                    row_idx,
                    likely,
                    cand_idx + 1,
                    best_name,
                    cheapest,
                    fallback_best,
                )
            }
        }
    }

    fn process_batch_rows(
        &mut self,
        guesses: Vec<i32>,
        began: usize,
        mut rows: Vec<Vec<f32>>,
        mut row_idx: usize,
    ) -> InnerOutcome {
        loop {
            let at = self.inner.written.len();
            if row_idx >= rows.len() {
                self.inner.ahead.advance(&self.inner.written[began..]);
                return self.next_batch_request();
            }
            let scores = &mut rows[row_idx];
            if self.inner.again && self.inner.written.is_empty() {
                let sure = self.vocab.sure_of_silence(scores);
                if sure > SURE_OF_SILENCE {
                    return InnerOutcome::Finished(Written::default());
                }
                log::info!(
                    "Nothing written though somebody speaks, only {sure:.4} sure of silence. Written again, from a word on."
                );
                for &tok in &self.vocab.no_words {
                    scores[tok as usize] = f32::NEG_INFINITY;
                }
            }
            let best = argmax(scores);
            if !self.vocab.no_words_set.contains(&best)
                && self.inner.written.iter().all(|t| self.vocab.no_words_set.contains(t))
                && self.vocab.sure_of_silence(scores) > DOUBT
                && self.voice_max() < MAYBE_A_VOICE
            {
                return InnerOutcome::Finished(Written::default());
            }

            let mut likely = if self.inner.written.is_empty() || self.vocab.starts_word.contains(&best) {
                self.listed.likely(scores)
            } else {
                Vec::new()
            };
            if self.inner.written.is_empty() && self.vocab.no_words_set.contains(&best) {
                likely.retain(|(name, _)| name.first().copied() == Some(best));
            }
            if !likely.is_empty() {
                return self.eval_next_name_candidate(
                    guesses,
                    began,
                    rows,
                    row_idx,
                    likely,
                    0,
                    Vec::new(),
                    f64::INFINITY,
                    best,
                );
            }
            match self.commit_tokens(&guesses, began, at, &rows[row_idx], None, best) {
                CommitOutcome::Finished(w) => return InnerOutcome::Finished(w),
                CommitOutcome::ContinueBatch => {
                    row_idx = self.inner.written.len() - began;
                }
                CommitOutcome::NextPass => {
                    self.inner.ahead.advance(&self.inner.written[began..]);
                    return self.next_batch_request();
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_next_name_candidate(
        &mut self,
        guesses: Vec<i32>,
        began: usize,
        rows: Vec<Vec<f32>>,
        row_idx: usize,
        likely: Vec<(Vec<i32>, usize)>,
        mut cand_idx: usize,
        best_name: Vec<i32>,
        cheapest: f64,
        fallback_best: i32,
    ) -> InnerOutcome {
        let scores = &rows[row_idx];
        let max_s = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        while cand_idx < likely.len() {
            let (ref name, limit) = likely[cand_idx];
            let cost = f64::from(max_s - scores[name[0] as usize]);
            let most = (limit as f64).min(cheapest);
            if cost < most {
                let asked = self.inner.read_behind(name, name.len());
                let current_name = name.clone();
                self.inner.phase = InnerPhase::AwaitName {
                    guesses,
                    began,
                    rows,
                    row_idx,
                    likely,
                    cand_idx,
                    best_name,
                    cheapest,
                    current_cost: cost,
                    current_name,
                    current_limit: limit,
                    fallback_best,
                };
                return InnerOutcome::Ask(asked);
            }
            cand_idx += 1;
        }

        // Apply repeat cooldown (`NOT_AGAIN_WITHIN`).
        let chosen = if !best_name.is_empty() && !was_recently_written(&self.inner.written, &best_name) {
            Some(best_name)
        } else {
            None
        };
        let at = self.inner.written.len();
        match self.commit_tokens(&guesses, began, at, &rows[row_idx], chosen.as_deref(), fallback_best) {
            CommitOutcome::Finished(w) => InnerOutcome::Finished(w),
            CommitOutcome::ContinueBatch => {
                let next_idx = self.inner.written.len() - began;
                self.process_batch_rows(guesses, began, rows, next_idx)
            }
            CommitOutcome::NextPass => {
                self.inner.ahead.advance(&self.inner.written[began..]);
                self.next_batch_request()
            }
        }
    }

    fn commit_tokens(
        &mut self,
        guesses: &[i32],
        began: usize,
        at: usize,
        scores: &[f32],
        name: Option<&[i32]>,
        best: i32,
    ) -> CommitOutcome {
        let single = [best];
        let to_emit = match name {
            Some(n) if !n.is_empty() => n,
            _ => {
                self.inner.steps.push(log_chance(scores, best));
                &single
            }
        };
        for &tok in to_emit {
            if tok == self.vocab.end {
                return CommitOutcome::Finished(self.inner.so_far(&self.vocab));
            }
            if Some(tok) == self.vocab.comma || self.vocab.hesitations.contains(&tok) {
                self.inner.halts.insert(self.inner.written.len(), scores.to_vec());
            }
            self.inner.written.push(tok);
            if self.inner.written.len() == self.budget || is_looping(&self.inner.written, self.budget) {
                return CommitOutcome::Finished(self.inner.so_far(&self.vocab));
            }
        }
        let g_start = at - began;
        let g_end = self.inner.written.len() - began;
        let as_guessed = g_end <= guesses.len() && self.inner.written[at..] == guesses[g_start..g_end];
        if !as_guessed {
            self.inner.held = self.inner.held.min(self.inner.prompt.len() + at);
            CommitOutcome::NextPass
        } else {
            CommitOutcome::ContinueBatch
        }
    }
}

enum InnerOutcome {
    Ask(Asked),
    Finished(Written),
}

enum CommitOutcome {
    ContinueBatch,
    NextPass,
    Finished(Written),
}

impl InnerState {
    fn new(prompt: Vec<i32>, draft: &[i32], end_tok: i32, again: bool) -> Self {
        let mut draft_tokens = Vec::new();
        if !draft.is_empty() {
            draft_tokens.extend_from_slice(draft);
            draft_tokens.push(end_tok);
        }
        Self {
            prompt,
            again,
            ahead: Draft::new(draft_tokens),
            written: Vec::new(),
            steps: Vec::new(),
            halts: HashMap::new(),
            held: 0,
            language_chance: 1.0,
            phase: InnerPhase::AwaitBatch { guesses: Vec::new(), began: 0, opening: false },
        }
    }

    fn read_behind(&mut self, guess: &[i32], wanted: usize) -> Asked {
        let text_len = self.prompt.len() + self.written.len();
        let start = self.held.min(text_len);
        self.held = text_len;
        let mut tokens = Vec::with_capacity((text_len - start) + guess.len());
        if start < self.prompt.len() {
            tokens.extend_from_slice(&self.prompt[start..]);
            tokens.extend_from_slice(&self.written);
        } else {
            tokens.extend_from_slice(&self.written[start - self.prompt.len()..]);
        }
        tokens.extend_from_slice(guess);
        Asked { tokens, start, wanted }
    }

    fn so_far(&self, vocab: &WriterVocab) -> Written {
        let lang_code = self.prompt.last().and_then(|t| vocab.languages_map.get(t)).map(String::as_str);
        let log_chance = self.steps.iter().sum::<f64>() / self.steps.len().max(1) as f64;
        let surely_arabic = lang_code == Some("ar") && self.language_chance > SURE_OF_A_LANGUAGE;
        let unsure = self.steps.len() >= FEWEST_STEPS && log_chance < DOUBTED && !surely_arabic;
        let tokens = if lang_code == Some("en") {
            vocab.without_spare_commas(&self.written, &self.halts)
        } else {
            self.written.clone()
        };
        let language = lang_code.filter(|c| LANGUAGES.contains(c)).map(str::to_owned);
        Written {
            tokens,
            language,
            unsure,
            draft: self.written.clone(),
            log_chance,
            steps: self.steps.len(),
            language_chance: self.language_chance,
        }
    }
}

fn was_recently_written(written: &[i32], name: &[i32]) -> bool {
    if name.is_empty() || written.len() < name.len() {
        return false;
    }
    let window_start = written.len().saturating_sub(name.len() + NOT_AGAIN_WITHIN);
    written[window_start..].windows(name.len()).any(|w| w == name)
}

fn argmax(scores: &[f32]) -> i32 {
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in scores.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    best_i as i32
}

fn log_chance(scores: &[f32], token: i32) -> f64 {
    let max_s = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let sum_exp: f64 = scores.iter().map(|&s| f64::from(s - max_s).exp()).sum();
    f64::from(scores[token as usize] - max_s) - sum_exp.ln()
}

fn log_softmax(scores: &[f32]) -> Vec<f64> {
    let max_s = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let sum_exp: f64 = scores.iter().map(|&s| f64::from(s - max_s).exp()).sum();
    let log_sum = sum_exp.ln();
    scores.iter().map(|&s| f64::from(s - max_s) - log_sum).collect()
}

fn as_bytes(piece: &str) -> Vec<u8> {
    if let Some(caps) = RAW_BYTE_RE.captures(piece)
        && let Ok(byte) = u8::from_str_radix(&caps[1], 16)
    {
        return vec![byte];
    }
    if CONTROL_RE.is_match(piece) { Vec::new() } else { piece.replace(WORD_MARK, " ").into_bytes() }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::loops::new_token_budget;

    const CONTROL: &[&str] = &[
        "<unk>",
        "<pad>",
        "<|endoftext|>",
        "<|startoftranscript|>",
        "<|pnc|>",
        "<|startofcontext|>",
        "<|unklang|>",
        "<|en|>",
        "<|de|>",
        "<|ar|>",
        "<|verbatim|>",
        "<|clean|>",
    ];
    const WORDS: &[&str] = &[
        "▁",
        "▁N",
        "▁Ng",
        "gozi",
        "go",
        "zi",
        "z",
        "i",
        "o",
        "s",
        "es",
        "ed",
        "g",
        "▁the",
        "▁a",
        "nd",
        "▁Zo",
        "ë",
        "▁Ada",
        "▁Adaeze",
        "eze",
        "e",
        "▁Obi",
        ",",
        ".",
        "▁met",
        "▁is",
        "ing",
        "er",
        "日本",
        "▁O",
        "b",
        "a",
        "d",
        "▁A",
        "da",
        "▁Z",
        "ze",
        "N",
        "A",
        "Z",
        "O",
        "▁uh",
    ];

    fn make_pieces() -> Vec<String> {
        let mut p: Vec<String> = CONTROL.iter().map(|s| (*s).to_owned()).collect();
        for b in 0..=255u8 {
            p.push(format!("<0x{b:02X}>"));
        }
        p.extend(WORDS.iter().map(|s| (*s).to_owned()));
        p
    }

    fn idx(pieces: &[String], name: &str) -> i32 {
        pieces.iter().position(|p| p == name).unwrap() as i32
    }

    fn chances(pieces: &[String], entries: &[(&str, f64)]) -> Vec<f32> {
        let mut scores = vec![-50.0_f32; pieces.len()];
        for &(piece, prob) in entries {
            scores[idx(pieces, piece) as usize] = (prob.ln()) as f32;
        }
        scores
    }

    struct MockEngine<F> {
        scores: F,
        cache: Vec<i32>,
        reads: Vec<(usize, usize, usize)>,
    }

    impl<F: Fn(&[i32]) -> Vec<f32>> MockEngine<F> {
        fn new(scores: F) -> Self {
            Self { scores, cache: Vec::new(), reads: Vec::new() }
        }

        fn read(&mut self, tokens: &[i32], start: usize, wanted: usize) -> Vec<f32> {
            assert!(start <= self.cache.len() && wanted >= 1 && wanted <= tokens.len());
            self.cache.truncate(start);
            self.cache.extend_from_slice(tokens);
            self.reads.push((start, tokens.len(), wanted));
            let first_end = self.cache.len() - wanted + 1;
            let mut out = Vec::new();
            for end in first_end..=self.cache.len() {
                out.extend_from_slice(&(self.scores)(&self.cache[..end]));
            }
            out
        }
    }

    fn pseudo_scores(pieces: &[String], tokens: &[i32]) -> Vec<f32> {
        let first_word = CONTROL.len() + 256;
        let end = idx(pieces, "<|endoftext|>") as usize;
        let mut scores = vec![-50.0_f32; pieces.len()];
        let mut bytes = Vec::with_capacity(tokens.len() * 4);
        for &t in tokens {
            bytes.extend_from_slice(&t.to_le_bytes());
        }
        let mut state = crc32fast::hash(&bytes) as u64 | 1;
        let mut next_norm = || -> f32 {
            // Simple Box-Muller from deterministic xorshift64.
            let mut u = || {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                ((state >> 11) as f64 + 1.0) / ((1u64 << 53) as f64 + 1.0)
            };
            let (u1, u2) = (u(), u());
            ((-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()) as f32
        };
        for s in &mut scores[first_word..] {
            *s = next_norm() * 1.6;
        }
        scores[end] = -3.0 + next_norm();
        scores
    }

    fn heard(chance: f32, windows: usize) -> impl FnMut() -> Vec<f32> + Send + 'static {
        move || {
            let mut v = vec![0.01_f32; 50];
            v.extend(std::iter::repeat_n(chance, windows));
            v
        }
    }

    fn default_voice() -> impl FnMut() -> Vec<f32> + Send + 'static {
        || vec![0.5_f32]
    }

    #[test]
    fn drafts_never_change_decoded_tokens_with_or_without_hotwords() {
        let pieces = make_pieces();
        let names = ["Ngozi", "Zoë", "Adaeze Obi", "Ada", "Obi"].map(str::to_owned);
        let mut writer = CohereWriter::new(&pieces).unwrap();

        for use_names in [false, true] {
            if use_names {
                writer.listen_for(&names);
            } else {
                writer.listen_for(&[]);
            }
            for seed in 0..8 {
                let prompt: Vec<i32> = (0..6).map(|i| (seed * 7 + i) % 12).collect();
                let mut e0 = MockEngine::new(|toks| pseudo_scores(&pieces, toks));
                let expected =
                    writer.write(|t, s, w| e0.read(t, s, w), prompt.clone(), 40, &[], || false, default_voice()).tokens;

                let mut off = expected.clone();
                if off.len() > 5 {
                    off[5] = (CONTROL.len() + 256) as i32;
                }
                let drafts: Vec<Vec<i32>> = vec![
                    vec![],
                    expected.clone(),
                    expected.iter().take(3).copied().collect(),
                    off,
                    expected.iter().skip(4).copied().collect(),
                    expected.iter().chain(&expected).copied().collect(),
                ];
                for draft in drafts {
                    let mut e = MockEngine::new(|toks| pseudo_scores(&pieces, toks));
                    let got = writer
                        .write(|t, s, w| e.read(t, s, w), prompt.clone(), 40, &draft, || false, default_voice())
                        .tokens;
                    assert_eq!(got, expected);
                }
            }
        }
    }

    #[test]
    fn hotword_one_pass_byte_fallback_cooldown_and_cost_limits() {
        let pieces = make_pieces();
        let mut writer = CohereWriter::new(&pieces).unwrap();

        // Multi-piece hotword read in one pass: reads == [(0,2,2), (2,3,3), (2,3,1)]
        let way = [("▁the", "▁Ng"), ("nd", "o"), ("a", "zi"), ("<|endoftext|>", ".")];
        writer.listen_for(&["Ngozi".to_owned()]);
        let mut eng = MockEngine::new(|toks: &[i32]| {
            let mut s = vec![-50.0_f32; pieces.len()];
            if toks.len() < 2 {
                return s;
            }
            let (a, b) = way[toks.len() - 2];
            s[idx(&pieces, a) as usize] = 1.0;
            s[idx(&pieces, b) as usize] = 0.0;
            s
        });
        let w = writer.write(|t, s, n| eng.read(t, s, n), vec![1, 2], 40, &[], || false, default_voice());
        assert_eq!(writer.text(&w.tokens), "Ngozi");
        assert_eq!(eng.reads, [(0, 2, 2), (2, 3, 3), (2, 3, 1)]);

        // Byte-fallback hotword: Zøe -> ▁Z <0xC3> <0xB8> e
        writer.listen_for(&["Zøe".to_owned()]);
        let mut eng2 = MockEngine::new(|toks: &[i32]| {
            let tail = toks.get(2..).unwrap_or(&[]);
            let seq: String = tail.iter().map(|&t| pieces[t as usize].as_str()).collect();
            match seq.as_str() {
                "" => chances(&pieces, &[("▁is", 0.8), ("▁Z", 0.2)]),
                "▁Z" => chances(&pieces, &[("o", 0.9), ("<0xC3>", 0.1)]),
                "▁Z<0xC3>" => chances(&pieces, &[("<0xB8>", 1.0)]),
                "▁Z<0xC3><0xB8>" => chances(&pieces, &[("e", 1.0)]),
                _ => chances(&pieces, &[("<|endoftext|>", 1.0)]),
            }
        });
        let w2 = writer.write(|t, s, n| eng2.read(t, s, n), vec![1, 2], 40, &[], || false, default_voice());
        assert_eq!(writer.text(&w2.tokens), "Zøe");

        // Repeat cooldown prevents taking the same hotword twice in a row.
        writer.listen_for(&["Ngozi".to_owned()]);
        let mut eng3 = MockEngine::new(|toks: &[i32]| {
            let tail = toks.get(2..).unwrap_or(&[]);
            let seq: String = tail.iter().map(|&t| pieces[t as usize].as_str()).collect();
            if seq.ends_with("the") {
                return chances(&pieces, &[("<|endoftext|>", 1.0)]);
            }
            let rest = seq.strip_prefix("▁Ngozi").unwrap_or(&seq);
            let nearly = match rest {
                "" => "▁Ng",
                "▁Ng" => "o",
                "▁Ngo" => "zi",
                _ => "▁Ng",
            };
            chances(&pieces, &[("▁the", 0.7), (nearly, 0.3)])
        });
        let w3 = writer.write(|t, s, n| eng3.read(t, s, n), vec![1, 2], 40, &[], || false, default_voice());
        assert_eq!(writer.text(&w3.tokens), "Ngozi the");

        // Cost limit clamp: Zoë (limit 8) and Adaeze Obi (limit 11).
        for (name, cut_pieces, each, expected) in [
            ("Zoë", &["▁Zo", "ë"][..], 3.9_f64, "Zoë"),
            ("Zoë", &["▁Zo", "ë"][..], 4.1_f64, "the"),
            ("Adaeze Obi", &["▁Adaeze", "▁O", "b", "i"][..], 2.7_f64, "Adaeze Obi"),
            ("Adaeze Obi", &["▁Adaeze", "▁O", "b", "i"][..], 2.8_f64, "the"),
        ] {
            writer.listen_for(&[name.to_owned()]);
            let mut e = MockEngine::new(|toks: &[i32]| {
                let tail = toks.get(2..).unwrap_or(&[]);
                let seq: Vec<&str> = tail.iter().map(|&t| pieces[t as usize].as_str()).collect();
                if seq.len() == cut_pieces.len() || seq.as_slice() != &cut_pieces[..seq.len()] {
                    return chances(&pieces, &[("<|endoftext|>", 1.0)]);
                }
                let alt = if seq.is_empty() { "▁the" } else { "." };
                chances(&pieces, &[(alt, 1.0), (cut_pieces[seq.len()], (-each).exp())])
            });
            let res = writer.write(|t, s, n| e.read(t, s, n), vec![1, 2], 40, &[], || false, default_voice());
            assert_eq!(writer.text(&res.tokens), expected);
        }
    }

    #[test]
    fn context_window_never_exceeds_512_and_loop_stops_halfway() {
        let pieces = make_pieces();
        let mut writer = CohereWriter::new(&pieces).unwrap();
        let long_names = vec!["ø".repeat(29), "ø".repeat(50), "ø".repeat(200), "Obi ".repeat(20)];
        writer.listen_for(&long_names);
        let mut eng = MockEngine::new(|toks| pseudo_scores(&pieces, toks));
        let prompt = writer.prompt(Some("en"), false);
        let w = writer.write(|t, s, n| eng.read(t, s, n), prompt, MOST_WRITTEN, &[], || false, default_voice());
        assert_eq!(w.tokens.len(), MOST_WRITTEN);
        let max_pos = eng.reads.iter().map(|(s, c, _)| s + c).max().unwrap();
        assert!(max_pos > 480 && max_pos <= 512);

        // Stuck on two tokens stops halfway to budget.
        let pair = [idx(&pieces, "▁the"), idx(&pieces, "nd")];
        let budget = new_token_budget(8.0);
        let mut stuck = MockEngine::new(|toks: &[i32]| {
            let mut s = vec![-10.0_f32; pieces.len()];
            s[pair[toks.len() % 2] as usize] = 10.0;
            s
        });
        let w2 = CohereWriter::new(&pieces).unwrap().write(
            |t, s, n| stuck.read(t, s, n),
            vec![1, 2],
            budget,
            &[],
            || false,
            default_voice(),
        );
        assert_eq!(w2.tokens.len(), budget / 2 + 1);
    }

    #[test]
    fn vad_gating_lost_sentence_recovery_and_clean_um_suppression() {
        let pieces = make_pieces();
        let writer = CohereWriter::new(&pieces).unwrap();

        // Words the model doubts are gated on voice >= 0.3; confident words never invoke voice.
        for (doubt, voice_p, expected) in [(0.02, 0.29_f32, ""), (0.02, 0.31_f32, "the")] {
            let mut e = MockEngine::new(|toks: &[i32]| {
                if toks.len() == 2 {
                    chances(&pieces, &[("▁the", 1.0 - doubt), ("▁", doubt)])
                } else {
                    chances(&pieces, &[("<|endoftext|>", 1.0)])
                }
            });
            let w = writer.write(|t, s, n| e.read(t, s, n), vec![1, 2], 40, &[], || false, heard(voice_p, 1));
            assert_eq!(writer.text(&w.tokens), expected);
        }

        // Lost sentence recovery vs laughter / silence.
        let lost_words = ["▁the", "▁Obi", "▁met", "▁Ada", "."];
        for (words, windows, sure_silence, expected) in [
            (&lost_words[..], 12, 0.996, "the Obi met Ada."),
            (&lost_words[..], 11, 0.96, ""),
            (&lost_words[..], 90, 0.9998, ""),
            (&["▁the", "▁Obi", "▁met", "."][..], 90, 0.96, ""),
            (&["▁a", "▁a", "▁a", "▁a", "▁a", "."][..], 90, 0.96, ""),
        ] {
            let prompt = writer.prompt(Some("en"), false);
            let plen = prompt.len();
            let mut e = MockEngine::new(|toks: &[i32]| {
                let tail = toks.get(plen..).unwrap_or(&[]);
                let seq: Vec<&str> = tail.iter().map(|&t| pieces[t as usize].as_str()).collect();
                if seq.is_empty() {
                    chances(&pieces, &[("▁", sure_silence), (words[0], 1.0 - sure_silence)])
                } else if seq.len() < words.len() && seq.as_slice() == &words[..seq.len()] {
                    chances(&pieces, &[(words[seq.len()], 1.0)])
                } else {
                    chances(&pieces, &[("<|endoftext|>", 1.0)])
                }
            });
            let w = writer.write(|t, s, n| e.read(t, s, n), prompt, 40, &[], || false, heard(0.95, windows));
            assert_eq!(writer.text(&w.tokens), expected);
        }

        // Clean mode checks verbatim before forcing words: an "um" stays empty in clean mode.
        let clean_id = idx(&pieces, "<|clean|>");
        for (clean, expected) in [(false, "a"), (true, "")] {
            let prompt = writer.prompt(Some("en"), clean);
            let plen = prompt.len();
            let mut e = MockEngine::new(|toks: &[i32]| {
                if toks.contains(&clean_id) {
                    if toks.len() == plen {
                        chances(&pieces, &[("▁", 0.96), ("▁the", 0.04)])
                    } else {
                        chances(&pieces, &[("<|endoftext|>", 1.0)])
                    }
                } else if toks.len() == plen {
                    chances(&pieces, &[("▁a", 1.0)])
                } else {
                    chances(&pieces, &[("<|endoftext|>", 1.0)])
                }
            });
            let w = writer.write(|t, s, n| e.read(t, s, n), prompt, 40, &[], || false, heard(0.95, 30));
            assert_eq!(writer.text(&w.tokens), expected);
        }
    }

    #[test]
    fn auto_language_switch_spoken_here_memory_spare_commas_and_unsure() {
        let mut pieces = make_pieces();
        pieces.push("<|hi|>".to_owned());
        let writer = CohereWriter::new(&pieces).unwrap();

        // Auto switch requires >= 47 windows unless spoken here (>= 94 previously).
        let run_poly = |w_ref: &CohereWriter, told: Option<&str>, de_p: f64, windows: usize| {
            let prompt = w_ref.prompt(told, false);
            let mut e = MockEngine::new(|toks: &[i32]| {
                let last = pieces[*toks.last().unwrap() as usize].as_str();
                match last {
                    "<|verbatim|>" => chances(&pieces, &[("<|de|>", de_p), ("<|en|>", 1.0 - de_p)]),
                    "<|en|>" => chances(&pieces, &[("▁the", 1.0)]),
                    "<|de|>" => chances(&pieces, &[("▁met", 1.0)]),
                    "<|unklang|>" => chances(&pieces, &[("▁is", 1.0)]),
                    _ => chances(&pieces, &[("<|endoftext|>", 1.0)]),
                }
            });
            w_ref.write(|t, s, n| e.read(t, s, n), prompt, 40, &[], || false, heard(0.9, windows))
        };

        let r1 = run_poly(&writer, Some("en"), 0.995, 47);
        assert_eq!((writer.text(&r1.tokens), r1.language.as_deref()), ("met".to_owned(), Some("de")));
        let r2 = run_poly(&writer, Some("en"), 0.995, 46);
        assert_eq!((writer.text(&r2.tokens), r2.language.as_deref()), ("the".to_owned(), Some("en")));

        // Spoken for >= 94 windows lowers threshold to 12 for short answers.
        let r_long = run_poly(&writer, Some("en"), 0.999, 94);
        assert_eq!(r_long.language.as_deref(), Some("de"));
        let r_short = run_poly(&writer, Some("en"), 0.999, 12);
        assert_eq!(r_short.language.as_deref(), Some("de"));

        // Spare commas round "uh" removed only in English, and draft keeps them for 1-pass verify.
        for (behind_comma, lang, expected) in
            [(0.015_f64, "en", "the uh Obi"), (0.025_f64, "en", "the, uh, Obi"), (0.015_f64, "de", "the, uh, Obi")]
        {
            let prompt = writer.prompt(Some(lang), false);
            let plen = prompt.len();
            let make_model = |toks: &[i32]| {
                let tail = toks.get(plen..).unwrap_or(&[]);
                let seq: String = tail.iter().map(|&t| pieces[t as usize].as_str()).collect();
                match seq.as_str() {
                    "" => chances(&pieces, &[("▁the", 1.0)]),
                    "▁the" => chances(&pieces, &[(",", 0.6), ("▁Obi", 0.4)]),
                    "▁the," => chances(&pieces, &[("▁uh", 1.0 - behind_comma), ("▁Obi", behind_comma)]),
                    "▁the,▁uh" => chances(&pieces, &[(",", 1.0)]),
                    "▁the,▁uh," => chances(&pieces, &[("▁Obi", 1.0)]),
                    _ => chances(&pieces, &[("<|endoftext|>", 1.0)]),
                }
            };
            let mut e1 = MockEngine::new(&make_model);
            let first = writer.write(|t, s, n| e1.read(t, s, n), prompt.clone(), 40, &[], || false, default_voice());
            assert_eq!(writer.text(&first.tokens), expected);
            let mut e2 = MockEngine::new(&make_model);
            let again = writer.write(|t, s, n| e2.read(t, s, n), prompt, 40, &first.draft, || false, default_voice());
            assert_eq!(again, first);
            assert_eq!(e2.reads.len(), 1);
        }

        // Unsure flag & Arabic exception.
        let line = ["▁the", "▁Obi", "▁met", "▁Ada", "<|endoftext|>"];
        for (told, of_ar, expected_unsure) in [("ar", 0.995, false), ("en", 0.995, false), ("ar", 0.985, true)] {
            let prompt = vec![1, idx(&pieces, &format!("<|{told}|>"))];
            let mut e = MockEngine::new(|toks: &[i32]| {
                if toks.len() == 1 {
                    chances(&pieces, &[("<|ar|>", of_ar), ("<|en|>", 1.0 - of_ar)])
                } else {
                    let step = (toks.len() - 2).min(4);
                    chances(&pieces, &[(line[step], 0.6), ("▁a", 0.4)])
                }
            });
            let res = writer.write(|t, s, n| e.read(t, s, n), prompt, 40, &[], || false, heard(0.9, 47));
            assert_eq!((res.language.as_deref(), res.steps, res.unsure), (Some("ar"), 5, expected_unsure));
        }
    }

    #[test]
    fn single_word_alternatives_rank_multi_token_words_and_filter_noise() {
        let mut pieces: Vec<String> = CONTROL.iter().map(|s| (*s).to_owned()).collect();
        pieces.extend(
            ["▁", "▁Two", "▁To", "o", "▁2", "▁T", "wo", ",", "▁uh", ".", "日本", "▁TWO"].into_iter().map(str::to_owned),
        );
        let writer = CohereWriter::new(&pieces).unwrap();
        let prompt = writer.prompt(Some("en"), false);
        let plen = prompt.len();
        let mut eng = MockEngine::new(|toks: &[i32]| {
            let seq: String = toks[plen..].iter().map(|&t| pieces[t as usize].as_str()).collect();
            match seq.as_str() {
                "" => chances(&pieces, &[("▁Two", 0.70), ("▁2", 0.15), ("▁To", 0.08), ("▁TWO", 0.05), ("日本", 0.02)]),
                "▁Two" => chances(&pieces, &[(".", 0.90), (",", 0.10)]),
                "▁Two." => chances(&pieces, &[("<|endoftext|>", 1.0)]),
                "▁Two," => chances(&pieces, &[("▁uh", 1.0)]),
                "▁2" => chances(&pieces, &[("<|endoftext|>", 1.0)]),
                "▁To" => chances(&pieces, &[("o", 0.95), ("<|endoftext|>", 0.05)]),
                "▁Too" => chances(&pieces, &[(".", 0.90), ("<|endoftext|>", 1.0 - 0.90)]),
                "▁Too." | "▁TWO" | "日本" => chances(&pieces, &[("<|endoftext|>", 1.0)]),
                _ => chances(&pieces, &[("<|endoftext|>", 1.0)]),
            }
        });
        let alts = writer.default_single_word_alternatives(|t, s, n| eng.read(t, s, n), &prompt, 5, || false);
        assert_eq!(alts, ["Two", "2", "Too", "To"]);
    }
}
