//! Hindi script to Roman Urdu, Urdu respelling of Hinglish, and Roman Urdu detection.

use std::sync::LazyLock;

use regex::Regex;
use unicode_normalization::UnicodeNormalization;

const NUKTA: char = '\u{93c}';
const VIRAMA: char = '\u{94d}';
const VISARGA: char = '\u{903}';

static HINDI_SPELLED: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(?i)\b(vah|vo|wo|yah|vahi|vahaan|yahaan|kahaan|ham|hamne|hamen|hamaara|hamaare|hamaari|mainne|unhonne|kuchh|kyon|kyonki|chaahie|chaahiye|chahie|zyaada|pahle|kahte|achchha|achchhi|achchhe|bachcha|bachche|bachchon|usmen|jismen|vakt|wakt|thik|chiz|vaala|vaali|vaale)\b",
    )
    .unwrap()
});

static URDU_WORDS: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(?i)\b(hai|hain|nahin|nahi|kya|ke|ki|ka|aur|main|mein|tha|thi|hum|ham|aap|aapka|yah|vah|yeh|woh|kar|raha|rahi|rahe|bhi|se|ko|par)\b",
    )
    .unwrap()
});

fn consonant(c: char) -> Option<&'static str> {
    Some(match c {
        'क' => "k",
        'ख' => "kh",
        'ग' => "g",
        'घ' => "gh",
        'ङ' => "n",
        'च' => "ch",
        'छ' => "chh",
        'ज' => "j",
        'झ' => "jh",
        'ञ' => "n",
        'ट' => "t",
        'ठ' => "th",
        'ड' => "d",
        'ढ' => "dh",
        'ण' => "n",
        'त' => "t",
        'थ' => "th",
        'द' => "d",
        'ध' => "dh",
        'न' => "n",
        'प' => "p",
        'फ' => "ph",
        'ब' => "b",
        'भ' => "bh",
        'म' => "m",
        'य' => "y",
        'र' => "r",
        'ल' => "l",
        'व' => "w",
        'श' | 'ष' => "sh",
        'स' => "s",
        'ह' => "h",
        'ळ' => "l",
        _ => return None,
    })
}

fn with_nukta(c: char) -> Option<&'static str> {
    Some(match c {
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

fn vowel(c: char) -> Option<&'static str> {
    Some(match c {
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

fn sign(c: char) -> Option<&'static str> {
    Some(match c {
        '\u{93e}' => "aa",
        '\u{93f}' | '\u{940}' => "i",
        '\u{941}' | '\u{942}' => "u",
        '\u{943}' => "ri",
        '\u{947}' | '\u{945}' => "e",
        '\u{948}' => "ai",
        '\u{94b}' | '\u{949}' => "o",
        '\u{94c}' => "au",
        _ => return None,
    })
}

fn urdu_spelling_entry(roman: &str) -> Option<&'static str> {
    Some(match roman {
        "vah" | "vo" | "wo" => "woh",
        "yah" => "yeh",
        "vahi" => "wahi",
        "vahaan" => "wahan",
        "yahaan" => "yahan",
        "kahaan" => "kahan",
        "ham" => "hum",
        "hamne" => "humne",
        "hamen" => "hamein",
        "hamaara" => "hamara",
        "hamaare" => "hamare",
        "hamaari" => "hamari",
        "mainne" => "maine",
        "unhonne" => "unhon ne",
        "kuchh" => "kuch",
        "kyon" => "kyun",
        "kyonki" => "kyunke",
        "chaahie" | "chaahiye" | "chahie" => "chahiye",
        "zyaada" => "zyada",
        "pahle" => "pehle",
        "kahte" => "kehte",
        "achchha" => "acha",
        "achchhi" => "achi",
        "achchhe" => "ache",
        "bachcha" => "bacha",
        "bachche" => "bache",
        "bachchon" => "bachon",
        "usmen" => "usmein",
        "jismen" => "jismein",
        "vakt" | "wakt" => "waqt",
        "thik" => "theek",
        "chiz" => "cheez",
        "vaala" => "wala",
        "vaali" => "wali",
        "vaale" => "wale",
        _ => return None,
    })
}

fn is_devanagari(c: char) -> bool {
    ('\u{900}'..='\u{97f}').contains(&c)
}

/// Returns `"hi"` when `text` contains Devanagari script, else `""`.
pub fn heard_language(text: &str) -> &'static str {
    if text.contains(is_devanagari) { "hi" } else { "" }
}

/// Converts Devanagari spans inside `text` to natural Roman Urdu while leaving other scripts untouched.
pub fn romanize(text: &str) -> String {
    if heard_language(text).is_empty() {
        return text.to_owned();
    }
    let mut out = String::with_capacity(text.len());
    let mut word = String::new();
    for c in text.nfc() {
        let c = match c {
            '\u{964}' | '\u{965}' => '.',
            '\u{966}'..='\u{96f}' => char::from(b'0' + (u32::from(c) - 0x966) as u8),
            _ => c,
        };
        if is_devanagari(c) {
            word.push(c);
        } else {
            end_word(&mut word, &mut out);
            out.push(c);
        }
    }
    end_word(&mut word, &mut out);
    out
}

/// Respelled Roman text replacing common Hindi spellings with how Urdu speakers type them.
pub fn urdu_spelling(text: &str) -> String {
    HINDI_SPELLED
        .replace_all(text, |caps: &regex::Captures<'_>| {
            let word = &caps[0];
            let lower = word.to_lowercase();
            let Some(urdu) = urdu_spelling_entry(&lower) else {
                return word.to_owned();
            };
            if word.chars().next().is_some_and(char::is_uppercase) {
                let mut chars = urdu.chars();
                match chars.next() {
                    Some(first) => first.to_uppercase().chain(chars).collect(),
                    None => String::new(),
                }
            } else {
                urdu.to_owned()
            }
        })
        .into_owned()
}

/// Whether `line` from a Roman Urdu model is real Urdu rather than English, `"nan"`, or a 6+ word loop.
pub fn reads_as_urdu(line: &str) -> bool {
    if line.trim().eq_ignore_ascii_case("nan") {
        return false;
    }
    if has_six_word_loop(line) {
        return false;
    }
    URDU_WORDS.find_iter(line).count() >= 2
}

fn has_six_word_loop(line: &str) -> bool {
    let mut prev: Option<&str> = None;
    let mut run = 0_usize;
    let bytes = line.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let start = i;
        while i < bytes.len() && is_ascii_or_unicode_word_char(line, i) {
            let ch = line[i..].chars().next().unwrap();
            i += ch.len_utf8();
        }
        if i > start {
            let word = &line[start..i];
            let separated_by_single_space =
                start > 0 && bytes[start - 1] == b' ' && (start < 2 || bytes[start - 2] != b' ');
            if prev == Some(word) && separated_by_single_space {
                run += 1;
                if run >= 6 {
                    return true;
                }
            } else {
                prev = Some(word);
                run = 1;
            }
        } else {
            let ch = line[i..].chars().next().unwrap();
            if ch != ' ' {
                prev = None;
                run = 0;
            }
            i += ch.len_utf8();
        }
    }
    false
}

fn is_ascii_or_unicode_word_char(s: &str, idx: usize) -> bool {
    s[idx..].chars().next().is_some_and(|c| c == '_' || c.is_alphanumeric())
}

fn end_word(word: &mut String, out: &mut String) {
    if !word.is_empty() {
        let roman = roman_word(word);
        let mapped = if roman == "wah" { "woh" } else { urdu_spelling_entry(&roman).unwrap_or(&roman) };
        out.push_str(mapped);
        word.clear();
    }
}

#[derive(Default)]
struct Syllable {
    consonant: &'static str,
    vowel: &'static str,
    unwritten: bool,
    coda: String,
}

fn roman_word(word: &str) -> String {
    let mut syllables = syllables(word);
    drop_silent_a(&mut syllables);
    let full = syllables.iter().filter(|s| !s.vowel.is_empty()).count();
    let last = syllables.len().saturating_sub(1);
    let mut out = String::new();
    for (at, s) in syllables.iter().enumerate() {
        let ends_word = at == last && !s.consonant.is_empty() && s.coda.is_empty();
        let shortened = s.vowel == "aa" && (full > 1 || ends_word);
        out.push_str(s.consonant);
        out.push_str(if shortened { "a" } else { s.vowel });
        out.push_str(&s.coda);
    }
    out
}

fn syllables(word: &str) -> Vec<Syllable> {
    let mut found: Vec<Syllable> = Vec::new();
    let mut letters = word.chars().peekable();
    while let Some(c) = letters.next() {
        if let Some(mut roman) = consonant(c) {
            if letters.next_if_eq(&NUKTA).is_some() {
                roman = with_nukta(c).unwrap_or(roman);
            }
            let mut s = Syllable { consonant: roman, ..Syllable::default() };
            if let Some(vowel) = letters.peek().copied().and_then(sign) {
                letters.next();
                s.vowel = vowel;
            } else if letters.next_if_eq(&VIRAMA).is_none() {
                s.vowel = "a";
                s.unwritten = true;
            }
            found.push(s);
        } else if let Some(vowel) = vowel(c) {
            found.push(Syllable { vowel, ..Syllable::default() });
        } else if matches!(c, '\u{901}' | '\u{902}' | VISARGA)
            && let Some(last) = found.last_mut()
        {
            last.coda.push(if c == VISARGA { 'h' } else { 'n' });
        }
    }
    found
}

fn drop_silent_a(syllables: &mut [Syllable]) {
    let Some(last) = syllables.len().checked_sub(1).filter(|last| *last > 0) else { return };
    if syllables[last].unwritten && syllables[last].coda.is_empty() {
        syllables[last].vowel = "";
    }
    for at in (1..last).rev() {
        let (before, after) = (&syllables[at - 1], &syllables[at + 1]);
        let between = !before.vowel.is_empty() && !after.consonant.is_empty() && !after.vowel.is_empty();
        if between && syllables[at].unwritten && syllables[at].coda.is_empty() {
            syllables[at].vowel = "";
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spoken_urdu_reads_as_it_is_usually_typed() {
        for (hindi, urdu) in [
            ("मेरा नाम", "mera naam"),
            ("वह करते हैं।", "woh karte hain."),
            ("क्योंकि ज़्यादा काम है", "kyunke zyada kaam hai"),
            ("१२३", "123"),
            ("नहीं", "nahin"),
            ("करते", "karte"),
            ("उसके अंदर", "uske andar"),
            ("समझते", "samajhte"),
            ("हम", "hum"),
            ("लोगों", "logon"),
            ("दोस्तों", "doston"),
            ("कपड़े", "kapre"),
            ("ज़्यादा", "zyada"),
            ("काम", "kaam"),
            ("आप", "aap"),
            ("हमारे साथ", "hamare saath"),
            ("साफ़", "saaf"),
            ("का", "ka"),
            ("था", "tha"),
            ("क्या", "kya"),
            ("आ रहे", "aa rahe"),
            ("पांच", "paanch"),
            ("अच्छा", "acha"),
            ("अच्छी", "achi"),
            ("अच्छे", "ache"),
            ("पहले", "pehle"),
            ("चीज़", "cheez"),
            ("ठीक", "theek"),
            ("ठीक।", "theek."),
            ("वह", "woh"),
            ("वह।", "woh."),
            ("वो", "woh"),
            ("यह", "yeh"),
            ("मैंने", "maine"),
            ("कुछ", "kuch"),
            ("वक्त", "waqt"),
            ("चाहिए", "chahiye"),
            ("वाह", "waah"),
        ] {
            assert_eq!(romanize(hindi), urdu, "{hindi}");
        }
    }

    #[test]
    fn mixed_lines_and_nukta_forms_match_python() {
        assert_eq!(
            romanize("Slack से निकाल रहे हैं, Slack में डाल रहे हैं।"),
            "Slack se nikal rahe hain, Slack men daal rahe hain."
        );
        assert_eq!(romanize("ham sandwich और cheese पहले रखो।"), "ham sandwich aur cheese pehle rakho.");
        assert_eq!(romanize("२० लोग"), "20 log");
        assert_eq!(romanize("ज़्यादा"), romanize("ज़्यादा"));
        assert_eq!(romanize("ज़्यादा"), "zyada");
        assert_eq!(heard_language("मेरा"), "hi");
        assert_eq!(heard_language("hello"), "");
    }

    #[test]
    fn urdu_spelling_respells_hinglish_whole_words_preserving_case() {
        for (hinglish, urdu) in [
            ("vah kah rahe the", "woh kah rahe the"),
            ("Vah sahi hai", "Woh sahi hai"),
            ("yah kyonki ham vahaan the", "yeh kyunke hum wahan the"),
            ("mainne kuchh nahin kaha", "maine kuch nahin kaha"),
            ("bachchon ko zyaada vakt chaahie", "bachon ko zyada waqt chahiye"),
            ("Achchha, thik hai.", "Acha, theek hai."),
            ("unhonne pahle kaha", "unhon ne pehle kaha"),
        ] {
            assert_eq!(urdu_spelling(hinglish), urdu);
        }
        for unchanged in [
            "The van was vacant, so we took the vote.",
            "a yahoo account, the vahana and thikness",
            "woh yeh hum wahan",
            "",
            "Café résumé naïve Zoë",
            "وہاں پر کیا ہو رہا ہے",
        ] {
            assert_eq!(urdu_spelling(unchanged), unchanged);
        }
    }

    #[test]
    fn reads_as_urdu_accepts_urdu_and_rejects_english_nan_and_loops() {
        assert!(reads_as_urdu("yeh kaam theek hai aur kal hoga"));
        assert!(!reads_as_urdu("nan"));
        assert!(!reads_as_urdu("We met at the station."));
        assert!(!reads_as_urdu("hai hai hai hai hai hai aur"));
    }

    #[test]
    fn other_scripts_pass_through_untouched() {
        for text in ["", "Hello there.", "مرحبا", "naïve café", "Launch Board first.", "  spaced  "] {
            assert_eq!(romanize(text), text);
        }
    }
}
