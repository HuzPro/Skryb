//! General word alternative cycling and context ranking for select-and-re-dictate.

use std::collections::{HashMap, HashSet};
use std::io::Read;
use std::sync::{Arc, LazyLock, Mutex};
use std::time::Instant;

use flate2::read::ZlibDecoder;
use serde_json::Value;

use crate::caret::CaretContext;
use crate::pattern::Pattern;
use crate::sound::{edits, metaphone};
use crate::unicode::{casefold, split_words, trim, trim_end, trim_start};

const ASSET_BYTES: &[u8] = include_bytes!("word_alternatives.zlib");
const ASSET_MAGIC: &[u8; 4] = b"SKWA";
const ASSET_VERSION: u32 = 1;

const EDGES: &[char] = &[
    ' ', '\t', '\r', '\n', '.', ',', ';', ':', '!', '?', '"', '\'', '“', '”', '‘', '’', '(', ')', '[', ']', '{', '}',
    '\u{2026}',
];
const CHAIN_TTL_SECONDS: f64 = 45.0;

const TIER_EXACT_BONUS: f64 = 2.5;
const TIER_NEAR_BONUS: f64 = 2.0;
const TIER_BEAM_BASE: f64 = 1.2;
const TIER_BEAM_STEP: f64 = 0.15;
const MIN_BEAM_BONUS: f64 = 0.1;
const DIGIT_IN_A_LABEL_BONUS: f64 = 10.0;

/// A letter that ends a label, like the "A" of "1A", and what may stand after it.
pub(crate) const LABEL_LETTER: &str = r"[A-HJ-NP-Za-hj-np-z](?![\w'’-])";
pub(crate) const LABEL_END: &str =
    r"(?!\.[ ]?\w\b)(?!,[ ]*an?\b)(?=[ \t]*(?:$|[\r\n.,;:!?)])|[ ]+(?:and|or|through|versus|vs)\b)";

static LABEL_LETTER_NEXT: LazyLock<Pattern> =
    LazyLock::new(|| Pattern::new(&format!(r"[ \t]*{LABEL_LETTER}{LABEL_END}")).expect("a valid pattern"));

static START_TIME: LazyLock<Instant> = LazyLock::new(Instant::now);

static DEFAULT_LEXICON: LazyLock<WordAlternativesLexicon> = LazyLock::new(|| {
    WordAlternativesLexicon::from_compressed_bytes(ASSET_BYTES).unwrap_or_else(|error| {
        log::warn!("Could not load word_alternatives.zlib; falling back to an empty alternatives table: {error}");
        WordAlternativesLexicon::empty()
    })
});

fn digit_to_word(digit: &str) -> Option<&'static str> {
    Some(match digit {
        "0" => "zero",
        "1" => "one",
        "2" => "two",
        "3" => "three",
        "4" => "four",
        "5" => "five",
        "6" => "six",
        "7" => "seven",
        "8" => "eight",
        "9" => "nine",
        "10" => "ten",
        "11" => "eleven",
        "12" => "twelve",
        "13" => "thirteen",
        "14" => "fourteen",
        "15" => "fifteen",
        "16" => "sixteen",
        "17" => "seventeen",
        "18" => "eighteen",
        "19" => "nineteen",
        "20" => "twenty",
        "30" => "thirty",
        "40" => "forty",
        "50" => "fifty",
        "60" => "sixty",
        "70" => "seventy",
        "80" => "eighty",
        "90" => "ninety",
        "100" => "hundred",
        _ => return None,
    })
}

fn word_to_digit(word: &str) -> Option<&'static str> {
    Some(match word {
        "zero" => "0",
        "one" => "1",
        "two" => "2",
        "three" => "3",
        "four" => "4",
        "five" => "5",
        "six" => "6",
        "seven" => "7",
        "eight" => "8",
        "nine" => "9",
        "ten" => "10",
        "eleven" => "11",
        "twelve" => "12",
        "thirteen" => "13",
        "fourteen" => "14",
        "fifteen" => "15",
        "sixteen" => "16",
        "seventeen" => "17",
        "eighteen" => "18",
        "nineteen" => "19",
        "twenty" => "20",
        "thirty" => "30",
        "forty" => "40",
        "fifty" => "50",
        "sixty" => "60",
        "seventy" => "70",
        "eighty" => "80",
        "ninety" => "90",
        "hundred" => "100",
        _ => return None,
    })
}

/// Compact pronunciation, homophone, and bigram context table.
pub struct WordAlternativesLexicon {
    word_id: HashMap<String, u32>,
    prons: HashMap<String, Vec<String>>,
    homophones: HashMap<String, Vec<String>>,
    near: HashMap<String, Vec<String>>,
    uni: Vec<i16>,
    bow: Vec<i16>,
    bigrams: HashMap<u32, i16>,
}

impl WordAlternativesLexicon {
    pub fn empty() -> Self {
        Self {
            word_id: HashMap::new(),
            prons: HashMap::new(),
            homophones: HashMap::new(),
            near: HashMap::new(),
            uni: Vec::new(),
            bow: Vec::new(),
            bigrams: HashMap::new(),
        }
    }

    pub fn from_compressed_bytes(compressed: &[u8]) -> Result<Self, String> {
        let mut decoder = ZlibDecoder::new(compressed);
        let mut raw = Vec::new();
        decoder.read_to_end(&mut raw).map_err(|error| format!("zlib decode failed: {error}"))?;
        if raw.len() < 20 {
            return Err("word_alternatives asset is truncated".into());
        }
        let magic = &raw[0..4];
        let meta_len = u32::from_le_bytes(raw[4..8].try_into().unwrap()) as usize;
        let n_words = u32::from_le_bytes(raw[8..12].try_into().unwrap()) as usize;
        let n_bi = u32::from_le_bytes(raw[12..16].try_into().unwrap()) as usize;
        let version = u32::from_le_bytes(raw[16..20].try_into().unwrap());
        if magic != ASSET_MAGIC || version != ASSET_VERSION {
            return Err(format!("Unsupported word_alternatives asset header: {magic:?} v{version}"));
        }
        let mut pos: usize = 20;
        let meta_end = pos.checked_add(meta_len).ok_or("metadata overflow")?;
        if meta_end > raw.len() {
            return Err("word_alternatives metadata truncated".into());
        }
        let meta: Value = serde_json::from_slice(&raw[pos..meta_end]).map_err(|error| error.to_string())?;
        pos = meta_end;

        let uni_bytes = n_words.checked_mul(2).ok_or("uni size overflow")?;
        let bow_bytes = uni_bytes;
        let bi_bytes = n_bi.checked_mul(6).ok_or("bigram size overflow")?;
        let tables_end = pos
            .checked_add(uni_bytes)
            .and_then(|v| v.checked_add(bow_bytes))
            .and_then(|v| v.checked_add(bi_bytes))
            .ok_or("tables size overflow")?;
        if tables_end > raw.len() {
            return Err("word_alternatives tables truncated".into());
        }

        let mut uni = Vec::with_capacity(n_words);
        for chunk in raw[pos..pos + uni_bytes].chunks_exact(2) {
            uni.push(i16::from_le_bytes([chunk[0], chunk[1]]));
        }
        pos += uni_bytes;

        let mut bow = Vec::with_capacity(n_words);
        for chunk in raw[pos..pos + bow_bytes].chunks_exact(2) {
            bow.push(i16::from_le_bytes([chunk[0], chunk[1]]));
        }
        pos += bow_bytes;

        let mut bigrams = HashMap::with_capacity(n_bi);
        for chunk in raw[pos..pos + bi_bytes].chunks_exact(6) {
            let left_id = u32::from(u16::from_le_bytes([chunk[0], chunk[1]]));
            let right_id = u32::from(u16::from_le_bytes([chunk[2], chunk[3]]));
            let score = i16::from_le_bytes([chunk[4], chunk[5]]);
            bigrams.insert((left_id << 16) | right_id, score);
        }

        let words = read_string_list(&meta, "words")?;
        if words.len() != n_words {
            return Err(format!("word_alternatives word count mismatch: {} vs {n_words}", words.len()));
        }
        let mut word_id = HashMap::with_capacity(words.len());
        for (idx, word) in words.into_iter().enumerate() {
            word_id.insert(word, idx as u32);
        }
        let prons = read_string_map(&meta, "prons")?;
        let homophones = read_string_map(&meta, "hom")?;
        let near = read_string_map(&meta, "near")?;

        Ok(Self { word_id, prons, homophones, near, uni, bow, bigrams })
    }

    pub fn is_known_word(&self, word: &str) -> bool {
        let key = normalize_word(word);
        self.word_id.contains_key(&key) || digit_to_word(&key).is_some()
    }

    /// All common English homophones and digit/word forms sharing a sound with `word`.
    pub fn exact_homophones(&self, word: &str) -> Vec<String> {
        let key = normalize_word(word);
        let spoken = spoken_key(&key);
        let mut seen = HashSet::from([key.clone()]);
        let mut ordered = Vec::new();
        let mut add = |item: &str| {
            if !item.is_empty() && seen.insert(item.to_owned()) {
                ordered.push(item.to_owned());
            }
        };
        if spoken != key {
            add(&spoken);
        }
        if let Some(digit) = word_to_digit(&spoken) {
            add(digit);
        }
        if let Some(codes) = self.prons.get(&spoken) {
            for code in codes {
                if let Some(members) = self.homophones.get(code) {
                    for member in members {
                        add(member);
                        if let Some(digit) = word_to_digit(member) {
                            add(digit);
                        }
                    }
                }
            }
        }
        ordered
    }

    pub fn near_homophones(&self, word: &str) -> Vec<String> {
        let key = normalize_word(word);
        let spoken = spoken_key(&key);
        self.near
            .get(&spoken)
            .map(|items| items.iter().filter(|item| item.as_str() != key).cloned().collect())
            .unwrap_or_default()
    }

    pub fn shares_exact_sound(&self, first: &str, second: &str) -> bool {
        let (a, b) = (normalize_word(first), normalize_word(second));
        if a.is_empty() || b.is_empty() {
            return false;
        }
        if a == b {
            return true;
        }
        let (sa, sb) = (spoken_key(&a), spoken_key(&b));
        if sa == sb {
            return true;
        }
        let (Some(pa), Some(pb)) = (self.prons.get(&sa), self.prons.get(&sb)) else {
            return false;
        };
        pa.iter().any(|code| pb.contains(code))
    }

    /// Whether `first` and `second` sound close enough to be a re-dictation of the same word.
    pub fn sounds_close(&self, first: &str, second: &str, allow_beam_slack: bool) -> bool {
        let (a, b) = (normalize_word(first), normalize_word(second));
        if a.is_empty() || b.is_empty() {
            return false;
        }
        if self.shares_exact_sound(&a, &b) {
            return true;
        }
        let (sa, sb) = (spoken_key(&a), spoken_key(&b));
        if self.near.get(&sa).is_some_and(|list| list.contains(&sb))
            || self.near.get(&sb).is_some_and(|list| list.contains(&sa))
        {
            return true;
        }
        if let (Some(pa), Some(pb)) = (self.prons.get(&sa), self.prons.get(&sb))
            && !pa.is_empty()
            && !pb.is_empty()
        {
            return phonemes_close(pa, pb, allow_beam_slack);
        }
        spelling_close(&sa, &sb)
    }

    /// Katz-backoff bigram log10 score of `candidate` between `before` and `after`.
    pub fn context_score(&self, before: &str, candidate: &str, after: &str) -> f64 {
        let prev_word = edge_word(before, true);
        let next_word = edge_word(after, false);
        let spoken = spoken_key(candidate);
        let pid = self.word_id.get(prev_word.as_str()).copied();
        let cid = self.word_id.get(spoken.as_str()).copied();
        let nid = self.word_id.get(next_word.as_str()).copied();

        let c_uni = cid.map_or(-750i32, |id| i32::from(self.uni[id as usize]));
        let c_bow = cid.map_or(-35i32, |id| i32::from(self.bow[id as usize]));
        let p_bow = pid.map_or(-35i32, |id| i32::from(self.bow[id as usize]));
        let n_uni = nid.map_or(-750i32, |id| i32::from(self.uni[id as usize]));

        let left_score = pid
            .zip(cid)
            .and_then(|(p, c)| self.bigrams.get(&((p << 16) | c)).copied())
            .map(i32::from)
            .unwrap_or(p_bow + c_uni) as f64
            / 100.0;

        let right_score =
            if let Some(score) = cid.zip(nid).and_then(|(c, n)| self.bigrams.get(&((c << 16) | n)).copied()) {
                f64::from(score) / 100.0
            } else if next_word == "</s>" {
                f64::from(c_bow - 350) / 100.0
            } else {
                f64::from(c_bow + n_uni) / 100.0
            };

        left_score + right_score
    }
}

/// The embedded English pronunciation, homophone, and bigram table.
pub fn default_lexicon() -> &'static WordAlternativesLexicon {
    &DEFAULT_LEXICON
}

/// Anchor identifying the spot around the selected word.
pub type Anchor = (isize, String, String);

#[derive(Debug, Clone, PartialEq)]
pub struct RepickChain {
    pub anchor: Anchor,
    pub root_word: String,
    pub tried: Vec<String>,
    pub last_pasted: String,
    pub expires_at: f64,
}

/// Short-lived per-spot memory of words already tried while cycling alternatives.
pub struct RepickMemory {
    clock: Arc<dyn Fn() -> f64 + Send + Sync>,
    ttl_seconds: f64,
    chain: Mutex<Option<RepickChain>>,
}

impl Default for RepickMemory {
    fn default() -> Self {
        Self::new()
    }
}

impl RepickMemory {
    pub fn new() -> Self {
        Self::with_clock(Arc::new(|| START_TIME.elapsed().as_secs_f64()), CHAIN_TTL_SECONDS)
    }

    pub fn with_clock(clock: Arc<dyn Fn() -> f64 + Send + Sync>, ttl_seconds: f64) -> Self {
        Self { clock, ttl_seconds, chain: Mutex::new(None) }
    }

    pub fn active(&self, anchor: &Anchor, selected_canon: &str) -> Option<RepickChain> {
        let now = (self.clock)();
        let guard = self.chain.lock().unwrap_or_else(|poison| poison.into_inner());
        let chain = guard.as_ref()?;
        if now > chain.expires_at || &chain.anchor != anchor || chain.last_pasted != selected_canon {
            return None;
        }
        Some(chain.clone())
    }

    pub fn record(&self, anchor: Anchor, root_word: String, tried: Vec<String>, last_pasted: String) {
        let mut seen = HashSet::new();
        let deduped: Vec<String> = tried.into_iter().filter(|word| seen.insert(word.clone())).collect();
        let expires_at = (self.clock)() + self.ttl_seconds;
        let mut guard = self.chain.lock().unwrap_or_else(|poison| poison.into_inner());
        *guard = Some(RepickChain { anchor, root_word, tried: deduped, last_pasted, expires_at });
    }

    pub fn clear(&self) {
        let mut guard = self.chain.lock().unwrap_or_else(|poison| poison.into_inner());
        *guard = None;
    }
}

/// Whether the selection is the number of a label, as in "[To] a" or "[One] B, two B".
pub fn label_letter_follows(context: &CaretContext) -> bool {
    LABEL_LETTER_NEXT.match_at(&context.after, 0).is_some()
}

/// Options controlling `repick_word`.
#[derive(Default)]
pub struct RepickWordOptions<'a> {
    pub alternatives: &'a [&'a str],
    pub memory: Option<&'a RepickMemory>,
    pub hwnd: isize,
    pub lexicon: Option<&'a WordAlternativesLexicon>,
    pub secret: bool,
    pub numbers: bool,
}

/// Returns `text` with the next alternative word when re-dictating over a single-word selection.
pub fn repick_word(text: &str, context: &CaretContext, options: &RepickWordOptions<'_>) -> Option<String> {
    if trim(&context.selected).is_empty() {
        return None;
    }
    let said = text.trim_matches(EDGES);
    let chosen = context.selected.trim_matches(EDGES);
    if said.is_empty() || chosen.is_empty() || split_words(said).count() != 1 || split_words(chosen).count() != 1 {
        return None;
    }
    let (said_base, said_tail) = split_possessive(said);
    let (chosen_base, chosen_tail) = split_possessive(chosen);
    if casefold(said_tail) != casefold(chosen_tail) {
        return None;
    }

    let lex: &WordAlternativesLexicon = match options.lexicon {
        Some(lex) => lex,
        None => default_lexicon(),
    };
    let said_canon = normalize_word(said_base);
    let chosen_canon = normalize_word(chosen_base);
    if said_canon.is_empty() || chosen_canon.is_empty() {
        return None;
    }

    let anchor = anchor_for(options.hwnd, context);
    let active_chain =
        options.memory.filter(|_| !options.secret).and_then(|memory| memory.active(&anchor, &chosen_canon));
    let chain = active_chain.filter(|chain| {
        said_canon == chosen_canon
            || chain.tried.contains(&said_canon)
            || lex.sounds_close(&said_canon, &chain.root_word, true)
            || lex.sounds_close(&said_canon, &chosen_canon, true)
    });

    let should_repick = said_canon == chosen_canon
        || chain.as_ref().is_some_and(|chain| chain.tried.contains(&said_canon))
        || lex.shares_exact_sound(&said_canon, &chosen_canon);

    if !should_repick {
        if let Some(memory) = options.memory.filter(|_| !options.secret) {
            if lex.sounds_close(&said_canon, &chosen_canon, false) {
                let mut tried = chain.as_ref().map_or_else(|| vec![chosen_canon.clone()], |c| c.tried.clone());
                tried.push(said_canon.clone());
                let root = chain.map_or_else(|| chosen_canon.clone(), |c| c.root_word);
                memory.record(anchor, root, tried, said_canon);
            } else {
                memory.clear();
            }
        }
        return None;
    }

    let root_word = chain.as_ref().map_or_else(|| said_canon.clone(), |c| c.root_word.clone());
    let candidates = collect_candidates(lex, &said_canon, &chosen_canon, &root_word, options.alternatives);
    if candidates.is_empty() {
        return None;
    }

    let mut tried_before = chain.map_or_else(|| vec![chosen_canon.clone()], |c| c.tried);
    if !tried_before.contains(&chosen_canon) {
        tried_before.push(chosen_canon.clone());
    }
    let excluded: HashSet<&str> = tried_before.iter().map(String::as_str).collect();

    let mut untried: Vec<(&str, f64)> = candidates
        .iter()
        .filter(|(cand, _)| !excluded.contains(cand.as_str()))
        .map(|(c, b)| (c.as_str(), *b))
        .collect();
    let mut wrapped = false;
    if untried.is_empty() {
        wrapped = true;
        untried = candidates
            .iter()
            .filter(|(cand, _)| cand.as_str() != chosen_canon)
            .map(|(c, b)| (c.as_str(), *b))
            .collect();
    }
    if untried.is_empty() {
        return None;
    }

    let picked: String = if wrapped && untried.iter().any(|(cand, _)| *cand == root_word) {
        root_word.clone()
    } else {
        let in_label = options.numbers && label_letter_follows(context);
        let mut best: Option<(&str, (f64, f64))> = None;
        for &(word, bonus) in &untried {
            let digit_bonus = if in_label && !word.is_empty() && word.bytes().all(|b| b.is_ascii_digit()) {
                DIGIT_IN_A_LABEL_BONUS
            } else {
                0.0
            };
            let score = (bonus + digit_bonus + lex.context_score(&context.before, word, &context.after), bonus);
            if best.is_none_or(|(_, best_score)| score > best_score) {
                best = Some((word, score));
            }
        }
        best?.0.to_owned()
    };

    if let Some(memory) = options.memory.filter(|_| !options.secret) {
        let next_tried = if wrapped {
            vec![picked.clone()]
        } else {
            let mut next = tried_before;
            next.push(picked.clone());
            next
        };
        memory.record(anchor, root_word, next_tried, picked.clone());
    }

    let start = text.find(said)?;
    Some(format!("{}{}{}{}", &text[..start], display_word(&picked), said_tail, &text[start + said.len()..]))
}

fn collect_candidates(
    lex: &WordAlternativesLexicon,
    said_canon: &str,
    chosen_canon: &str,
    root_word: &str,
    alternatives: &[&str],
) -> Vec<(String, f64)> {
    let mut ordered: Vec<(String, f64)> = Vec::new();
    let mut index_of: HashMap<String, usize> = HashMap::new();
    let mut roots: Vec<&str> = Vec::with_capacity(3);
    for root in [root_word, said_canon, chosen_canon] {
        if !roots.contains(&root) {
            roots.push(root);
        }
    }

    let add = |ordered: &mut Vec<(String, f64)>, index_of: &mut HashMap<String, usize>, word: &str, bonus: f64| {
        let key = normalize_word(word);
        if key.is_empty() {
            return;
        }
        if let Some(&idx) = index_of.get(&key) {
            if bonus > ordered[idx].1 {
                ordered[idx].1 = bonus;
            }
        } else {
            index_of.insert(key.clone(), ordered.len());
            ordered.push((key, bonus));
        }
    };

    for &root in &roots {
        add(&mut ordered, &mut index_of, root, TIER_EXACT_BONUS);
        for member in lex.exact_homophones(root) {
            add(&mut ordered, &mut index_of, &member, TIER_EXACT_BONUS);
        }
        for member in lex.near_homophones(root) {
            add(&mut ordered, &mut index_of, &member, TIER_NEAR_BONUS);
        }
    }

    for (rank, raw_alt) in alternatives.iter().enumerate() {
        let (alt_base, alt_tail) = split_possessive(raw_alt.trim_matches(EDGES));
        if !alt_tail.is_empty() {
            continue;
        }
        let alt = normalize_word(alt_base);
        if alt.is_empty() || index_of.contains_key(&alt) || !lex.is_known_word(&alt) {
            continue;
        }
        if !roots.iter().any(|root| lex.sounds_close(&alt, root, true)) {
            continue;
        }
        let bonus = (TIER_BEAM_BASE - TIER_BEAM_STEP * rank as f64).max(MIN_BEAM_BONUS);
        add(&mut ordered, &mut index_of, &alt, bonus);
        for member in lex.exact_homophones(&alt) {
            add(&mut ordered, &mut index_of, &member, (bonus - 0.1).max(MIN_BEAM_BONUS));
        }
    }

    ordered
}

fn anchor_for(hwnd: isize, context: &CaretContext) -> Anchor {
    (hwnd, trim_end(&context.before).to_owned(), trim_start(&context.after).to_owned())
}

fn phonemes_close(first: &[String], second: &[String], allow_beam_slack: bool) -> bool {
    for p1 in first {
        for p2 in second {
            let max_len = p1.chars().count().max(p2.chars().count());
            if max_len == 0 {
                continue;
            }
            let dist = edits(p1, p2);
            if dist == 0 {
                return true;
            }
            if max_len <= 2 {
                if allow_beam_slack && dist == 1 && p1.chars().next() == p2.chars().next() {
                    return true;
                }
                continue;
            }
            if max_len == 3 {
                if dist == 1 {
                    return true;
                }
                continue;
            }
            let ratio = dist as f64 / max_len as f64;
            if ratio <= if allow_beam_slack { 0.50 } else { 0.35 } {
                return true;
            }
        }
    }
    false
}

fn spelling_close(first: &str, second: &str) -> bool {
    let max_len = first.chars().count().max(second.chars().count());
    if first.is_empty() || second.is_empty() || max_len < 3 {
        return false;
    }
    let k1 = metaphone(first);
    let k2 = metaphone(second);
    if !k1.is_empty() && k1 == k2 && k1.chars().count() >= 2 {
        return true;
    }
    edits(first, second) as f64 / max_len as f64 <= 0.34
}

fn is_before_break(c: char) -> bool {
    matches!(c, '.' | '!' | '?' | '\n' | '\r' | ';' | ':')
}

fn is_after_break(c: char) -> bool {
    matches!(c, '.' | '!' | '?' | ',' | ';' | ':' | '\n' | '\r' | ')' | ']' | '}' | '"')
}

fn edge_word(text: &str, take_last: bool) -> String {
    if take_last {
        let trimmed = text.trim_end_matches([' ', '\t']);
        if trimmed.is_empty() || trimmed.chars().next_back().is_some_and(is_before_break) {
            return "<s>".into();
        }
        let lowered = trimmed.replace('\u{2019}', "'").to_lowercase();
        let Some(token) = scan_edge_tokens(&lowered).pop() else {
            return "<s>".into();
        };
        return digit_to_word(&token).map_or(token, str::to_owned);
    }
    let trimmed = text.trim_start_matches([' ', '\t']);
    if trimmed.is_empty() || trimmed.chars().next().is_some_and(is_after_break) {
        return "</s>".into();
    }
    let lowered = trimmed.replace('\u{2019}', "'").to_lowercase();
    let Some(token) = scan_edge_tokens(&lowered).into_iter().next() else {
        return "</s>".into();
    };
    digit_to_word(&token).map_or(token, str::to_owned)
}

/// Scans ASCII `[a-z]+(?:'[a-z]+)?|\d+` tokens from already-lowercased text.
fn scan_edge_tokens(text: &str) -> Vec<String> {
    let bytes = text.as_bytes();
    let mut tokens = Vec::new();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i].is_ascii_lowercase() {
            let start = i;
            while i < bytes.len() && bytes[i].is_ascii_lowercase() {
                i += 1;
            }
            if i + 1 < bytes.len() && bytes[i] == b'\'' && bytes[i + 1].is_ascii_lowercase() {
                i += 1;
                while i < bytes.len() && bytes[i].is_ascii_lowercase() {
                    i += 1;
                }
            }
            tokens.push(text[start..i].to_owned());
        } else if bytes[i].is_ascii_digit() {
            let start = i;
            while i < bytes.len() && bytes[i].is_ascii_digit() {
                i += 1;
            }
            tokens.push(text[start..i].to_owned());
        } else {
            i += 1;
        }
    }
    tokens
}

fn normalize_word(word: &str) -> String {
    let trimmed = word.trim_matches(EDGES).replace('\u{2019}', "'");
    casefold(&trimmed).into_owned()
}

fn spoken_key(word: &str) -> String {
    let key = normalize_word(word);
    digit_to_word(&key).map_or(key, str::to_owned)
}

fn split_possessive(word: &str) -> (&str, &str) {
    let base = word.strip_suffix(['s', 'S']).and_then(|rest| rest.strip_suffix(['\'', '\u{2019}']));
    let Some(base) = base.filter(|base| !base.is_empty()) else {
        return (word, "");
    };
    let replaced = word.replace('\u{2019}', "'");
    let folded = casefold(&replaced);
    if matches!(
        folded.as_ref(),
        "it's" | "that's" | "what's" | "who's" | "he's" | "she's" | "there's" | "where's" | "let's" | "here's"
    ) {
        return (word, "");
    }
    word.split_at(base.len())
}

fn display_word(word: &str) -> String {
    if matches!(word, "i" | "i'm" | "i'll" | "i've" | "i'd") { format!("I{}", &word[1..]) } else { word.to_owned() }
}

fn read_string_list(meta: &Value, key: &str) -> Result<Vec<String>, String> {
    let arr = meta.get(key).and_then(Value::as_array).ok_or_else(|| format!("missing array {key}"))?;
    arr.iter().map(|v| v.as_str().map(str::to_owned).ok_or_else(|| format!("non-string in {key}"))).collect()
}

fn read_string_map(meta: &Value, key: &str) -> Result<HashMap<String, Vec<String>>, String> {
    let obj = meta.get(key).and_then(Value::as_object).ok_or_else(|| format!("missing object {key}"))?;
    let mut map = HashMap::with_capacity(obj.len());
    for (k, v) in obj {
        let list = v
            .as_array()
            .ok_or_else(|| format!("non-array value in {key}"))?
            .iter()
            .map(|item| item.as_str().map(str::to_owned).ok_or_else(|| format!("non-string in {key}")))
            .collect::<Result<Vec<_>, _>>()?;
        map.insert(k.clone(), list);
    }
    Ok(map)
}
