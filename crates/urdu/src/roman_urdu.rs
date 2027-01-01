//! Roman Urdu detection, Hinglish-to-Urdu respelling, and Devanagari romanization.

use unicode_normalization::UnicodeNormalization;

const MIN_URDU_MARKERS: usize = 2;
const REPEAT_LOOP_COPIES: usize = 6;

const URDU_MARKERS: &[&str] = &[
    "hai", "hain", "nahin", "nahi", "kya", "ke", "ki", "ka", "aur", "main", "mein", "tha", "thi", "hum", "ham", "aap",
    "aapka", "yah", "vah", "yeh", "woh", "kar", "raha", "rahi", "rahe", "bhi", "se", "ko", "par",
];

const URDU_SPELLINGS: &[(&str, &str)] = &[
    ("vah", "woh"),
    ("vo", "woh"),
    ("wo", "woh"),
    ("yah", "yeh"),
    ("vahi", "wahi"),
    ("vahaan", "wahan"),
    ("yahaan", "yahan"),
    ("kahaan", "kahan"),
    ("ham", "hum"),
    ("hamne", "humne"),
    ("hamen", "hamein"),
    ("hamaara", "hamara"),
    ("hamaare", "hamare"),
    ("hamaari", "hamari"),
    ("mainne", "maine"),
    ("unhonne", "unhon ne"),
    ("kuchh", "kuch"),
    ("kyon", "kyun"),
    ("kyonki", "kyunke"),
    ("chaahie", "chahiye"),
    ("chaahiye", "chahiye"),
    ("chahie", "chahiye"),
    ("zyaada", "zyada"),
    ("pahle", "pehle"),
    ("kahte", "kehte"),
    ("achchha", "acha"),
    ("achchhi", "achi"),
    ("achchhe", "ache"),
    ("bachcha", "bacha"),
    ("bachche", "bache"),
    ("bachchon", "bachon"),
    ("usmen", "usmein"),
    ("jismen", "jismein"),
    ("vakt", "waqt"),
    ("wakt", "waqt"),
    ("thik", "theek"),
    ("chiz", "cheez"),
    ("vaala", "wala"),
    ("vaali", "wali"),
    ("vaale", "wale"),
];

/// Returns whether a transcript line from the Roman Urdu model reads as Urdu worth keeping.
pub fn reads_as_urdu(line: &str) -> bool {
    if line.trim().eq_ignore_ascii_case("nan") {
        return false;
    }
    if has_word_repetition_loop(line) {
        return false;
    }
    let mut hits = 0usize;
    for (start, end) in word_spans(line) {
        let lower = line[start..end].to_lowercase();
        if URDU_MARKERS.contains(&lower.as_str()) {
            hits += 1;
            if hits >= MIN_URDU_MARKERS {
                return true;
            }
        }
    }
    false
}

/// Respellings of common Hinglish forms into Roman Urdu conventions, preserving leading case.
pub fn urdu_spelling(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut cursor = 0usize;
    for (start, end) in word_spans(text) {
        out.push_str(&text[cursor..start]);
        let word = &text[start..end];
        let lower = word.to_lowercase();
        if let Some(replacement) = lookup_urdu_spelling(&lower) {
            if word.chars().next().is_some_and(char::is_uppercase) {
                let mut chars = replacement.chars();
                if let Some(first) = chars.next() {
                    for up in first.to_uppercase() {
                        out.push(up);
                    }
                    out.push_str(chars.as_str());
                }
            } else {
                out.push_str(replacement);
            }
        } else {
            out.push_str(word);
        }
        cursor = end;
    }
    out.push_str(&text[cursor..]);
    out
}

/// Returns `"hi"` if `text` contains any Devanagari character, otherwise `""`.
pub fn heard_language(text: &str) -> &'static str {
    if text.chars().any(is_devanagari) { "hi" } else { "" }
}

/// Converts Devanagari script runs in `text` into Roman Urdu while leaving other scripts intact.
pub fn romanize(text: &str) -> String {
    if heard_language(text).is_empty() {
        return text.to_owned();
    }
    let normalized: String = text.nfc().map(translate_devanagari_punct_or_digit).collect();
    let mut out = String::with_capacity(normalized.len());
    let mut chars = normalized.char_indices().peekable();
    while let Some((start, ch)) = chars.next() {
        if is_devanagari_word_char(ch) {
            let mut end = start + ch.len_utf8();
            while let Some(&(idx, next_ch)) = chars.peek() {
                if is_devanagari_word_char(next_ch) {
                    end = idx + next_ch.len_utf8();
                    chars.next();
                } else {
                    break;
                }
            }
            let roman = romanize_word(&normalized[start..end]);
            if roman == "wah" {
                out.push_str("woh");
            } else if let Some(spelled) = lookup_urdu_spelling(&roman) {
                out.push_str(spelled);
            } else {
                out.push_str(&roman);
            }
        } else {
            out.push(ch);
        }
    }
    out
}

fn lookup_urdu_spelling(lower: &str) -> Option<&'static str> {
    URDU_SPELLINGS.iter().find(|&&(from, _)| from == lower).map(|&(_, to)| to)
}

#[inline]
fn is_word_char(ch: char) -> bool {
    ch.is_alphanumeric() || ch == '_'
}

fn word_spans(text: &str) -> Vec<(usize, usize)> {
    let mut spans = Vec::new();
    let mut start: Option<usize> = None;
    for (idx, ch) in text.char_indices() {
        if is_word_char(ch) {
            if start.is_none() {
                start = Some(idx);
            }
        } else if let Some(s) = start.take() {
            spans.push((s, idx));
        }
    }
    if let Some(s) = start {
        spans.push((s, text.len()));
    }
    spans
}

fn has_word_repetition_loop(line: &str) -> bool {
    let spans = word_spans(line);
    if spans.len() < REPEAT_LOOP_COPIES {
        return false;
    }
    let mut run = 1usize;
    for pair in spans.windows(2) {
        let (s1, e1) = pair[0];
        let (s2, e2) = pair[1];
        if &line[e1..s2] == " " && line[s1..e1] == line[s2..e2] {
            run += 1;
            if run >= REPEAT_LOOP_COPIES {
                return true;
            }
        } else {
            run = 1;
        }
    }
    false
}

#[inline]
fn is_devanagari(ch: char) -> bool {
    ('\u{0900}'..='\u{097F}').contains(&ch)
}

#[inline]
fn is_devanagari_word_char(ch: char) -> bool {
    ('\u{0900}'..='\u{0963}').contains(&ch) || ('\u{0970}'..='\u{097F}').contains(&ch)
}

fn translate_devanagari_punct_or_digit(ch: char) -> char {
    match ch {
        '\u{0964}' | '\u{0965}' => '.',
        '\u{0966}'..='\u{096F}' => char::from(b'0' + (ch as u32 - 0x0966) as u8),
        other => other,
    }
}

struct Syllable {
    consonant: &'static str,
    vowel: &'static str,
    inherent: bool,
    coda: String,
}

fn romanize_word(word: &str) -> String {
    let mut syllables = parse_syllables(word);
    drop_silent_a(&mut syllables);
    let full = syllables.iter().filter(|s| !s.vowel.is_empty()).count();
    let len = syllables.len();
    let mut out = String::new();
    for (k, s) in syllables.into_iter().enumerate() {
        let ends_word = k + 1 == len && !s.consonant.is_empty() && s.coda.is_empty();
        let vowel = if s.vowel == "aa" && (full > 1 || ends_word) { "a" } else { s.vowel };
        out.push_str(s.consonant);
        out.push_str(vowel);
        out.push_str(&s.coda);
    }
    out
}

fn parse_syllables(word: &str) -> Vec<Syllable> {
    let chars: Vec<char> = word.chars().collect();
    let mut syllables: Vec<Syllable> = Vec::new();
    let mut i = 0usize;
    while i < chars.len() {
        let ch = chars[i];
        i += 1;
        if let Some(mut consonant) = devanagari_consonant(ch) {
            if i < chars.len() && chars[i] == '\u{093C}' {
                if let Some(nukta) = devanagari_nukta_form(ch) {
                    consonant = nukta;
                }
                i += 1;
            }
            if i < chars.len()
                && let Some(sign) = devanagari_sign(chars[i])
            {
                syllables.push(Syllable { consonant, vowel: sign, inherent: false, coda: String::new() });
                i += 1;
            } else if i < chars.len() && chars[i] == '\u{094D}' {
                syllables.push(Syllable { consonant, vowel: "", inherent: false, coda: String::new() });
                i += 1;
            } else {
                syllables.push(Syllable { consonant, vowel: "a", inherent: true, coda: String::new() });
            }
        } else if let Some(vowel) = devanagari_vowel(ch) {
            syllables.push(Syllable { consonant: "", vowel, inherent: false, coda: String::new() });
        } else if matches!(ch, '\u{0901}' | '\u{0902}' | '\u{0903}')
            && let Some(last) = syllables.last_mut()
        {
            last.coda.push(if ch == '\u{0903}' { 'h' } else { 'n' });
        }
    }
    syllables
}

fn drop_silent_a(syllables: &mut [Syllable]) {
    if syllables.len() <= 1 {
        return;
    }
    let last = syllables.len() - 1;
    if syllables[last].inherent && syllables[last].coda.is_empty() {
        syllables[last].vowel = "";
    }
    for k in (1..last).rev() {
        let prev_has_vowel = !syllables[k - 1].vowel.is_empty();
        let next_has_cv = !syllables[k + 1].consonant.is_empty() && !syllables[k + 1].vowel.is_empty();
        if syllables[k].inherent && syllables[k].coda.is_empty() && prev_has_vowel && next_has_cv {
            syllables[k].vowel = "";
        }
    }
}

fn devanagari_consonant(ch: char) -> Option<&'static str> {
    Some(match ch {
        'क' => "k",
        'ख' => "kh",
        'ग' => "g",
        'घ' => "gh",
        'ङ' | 'ञ' | 'ण' | 'न' => "n",
        'च' => "ch",
        'छ' => "chh",
        'ज' => "j",
        'झ' => "jh",
        'ट' | 'त' => "t",
        'ठ' | 'थ' => "th",
        'ड' | 'द' => "d",
        'ढ' | 'ध' => "dh",
        'प' => "p",
        'फ' => "ph",
        'ब' => "b",
        'भ' => "bh",
        'म' => "m",
        'य' => "y",
        'र' => "r",
        'ल' | 'ळ' => "l",
        'व' => "w",
        'श' | 'ष' => "sh",
        'स' => "s",
        'ह' => "h",
        _ => return None,
    })
}

fn devanagari_nukta_form(ch: char) -> Option<&'static str> {
    Some(match ch {
        'क' => "q",
        'ख' => "kh",
        'ग' => "gh",
        'ज' => "z",
        'झ' => "zh",
        'ड' => "r",
        'ढ' => "rh",
        'फ' => "f",
        _ => return None,
    })
}

fn devanagari_vowel(ch: char) -> Option<&'static str> {
    Some(match ch {
        'अ' => "a",
        'आ' => "aa",
        'इ' | 'ई' => "i",
        'उ' | 'ऊ' => "u",
        'ऋ' => "ri",
        'ए' | 'ऍ' => "e",
        'ऐ' => "ai",
        'ओ' | 'ऑ' => "o",
        'औ' => "au",
        _ => return None,
    })
}

fn devanagari_sign(ch: char) -> Option<&'static str> {
    Some(match ch {
        'ा' => "aa",
        'ि' | 'ी' => "i",
        'ु' | 'ू' => "u",
        'ृ' => "ri",
        'े' | 'ॅ' => "e",
        'ै' => "ai",
        'ो' | 'ॉ' => "o",
        'ौ' => "au",
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_urdu_lines_and_rejects_english_nan_and_loops() {
        assert!(reads_as_urdu("aap kya kar rahe hain"));
        assert!(reads_as_urdu("Main theek hoon aur woh bhi"));
        assert!(!reads_as_urdu("We should ship this update tomorrow."));
        assert!(!reads_as_urdu("nan"));
        assert!(!reads_as_urdu("  NaN  "));
        assert!(!reads_as_urdu("hai hai hai hai hai hai"));
        assert!(reads_as_urdu("hai hai hai hai hai"));
    }

    #[test]
    fn respells_hinglish_to_roman_urdu_preserving_case() {
        assert_eq!(urdu_spelling("Vah kyonki achchha vakt hai"), "Woh kyunke acha waqt hai");
        assert_eq!(urdu_spelling("Hamne kuchh pahle kahte the"), "Humne kuch pehle kehte the");
        assert_eq!(urdu_spelling("unhonne chiz thik ki"), "unhon ne cheez theek ki");
        // Does not alter substrings inside longer words.
        assert_eq!(urdu_spelling("hamster avocado"), "hamster avocado");
    }

    #[test]
    fn romanizes_devanagari_text() {
        assert_eq!(heard_language("hello"), "");
        assert_eq!(heard_language("करते"), "hi");
        assert_eq!(romanize("हम काम करते हैं।"), "hum kaam karte hain.");
        assert_eq!(romanize("already Latin"), "already Latin");
    }
}
