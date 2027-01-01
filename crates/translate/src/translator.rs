//! Arabic-to-English sentence translation and combined line annotation.

use std::fmt;

use serde::{Deserialize, Serialize};

use crate::gloss::{Gloss, GlossError, gloss_line, is_arabic};
use crate::llama_server::ServerError;
use crate::words::{collapse_whitespace, is_space, split_words};

pub const TRANSLATE_PROMPT: &str = "Translate the following text into English. Note that you should only output \
    the translated result without any additional explanation:\n\n";
pub const WORDS_PER_PIECE: usize = 160;

/// English translation and word-by-word glosses for one line.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Translation {
    pub english: String,
    pub words: Gloss,
}

/// Failure during translation or glossing.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TranslateError {
    Server(ServerError),
    BadAnswer(GlossError),
    TooLong,
}

impl fmt::Display for TranslateError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Server(error) => error.fmt(f),
            Self::BadAnswer(error) => error.fmt(f),
            Self::TooLong => f.write_str("That dictation is too long to translate here."),
        }
    }
}

impl std::error::Error for TranslateError {}

impl From<ServerError> for TranslateError {
    fn from(error: ServerError) -> Self {
        Self::Server(error)
    }
}

impl From<GlossError> for TranslateError {
    fn from(error: GlossError) -> Self {
        Self::BadAnswer(error)
    }
}

/// Return true when `line` contains any word with an Arabic letter.
pub fn has_arabic(line: &str) -> bool {
    split_words(line).any(is_arabic)
}

/// Translates and glosses Arabic lines through a completion callback.
pub struct Translator<F> {
    complete: F,
}

impl<F> Translator<F>
where
    F: Fn(&str, usize, Option<&str>) -> Result<String, ServerError>,
{
    pub fn new(complete: F) -> Self {
        Self { complete }
    }

    /// Translate `line` to English; lines with no Arabic return themselves with tidied spaces.
    pub fn translate(&self, line: &str) -> Result<String, TranslateError> {
        if !has_arabic(line) {
            return Ok(collapse_whitespace(line));
        }
        let mut translated = Vec::new();
        for piece in pieces(line) {
            let prompt = format!("{TRANSLATE_PROMPT}{piece}");
            let max_tokens = 64 + 4 * split_words(&piece).count();
            let answer = (self.complete)(&prompt, max_tokens, None)?;
            translated.push(collapse_whitespace(&answer));
        }
        Ok(translated.join(" "))
    }

    /// Gloss every written word in `line`, optionally guided by `translation`.
    pub fn gloss(&self, line: &str, translation: &str) -> Result<Gloss, TranslateError> {
        gloss_line(
            line,
            |prompt, max_tokens, grammar| (self.complete)(prompt, max_tokens, grammar).map_err(Into::into),
            translation,
        )
    }

    /// Produce both the English sentence and the word-by-word glosses for `line`.
    pub fn annotate(&self, line: &str) -> Result<Translation, TranslateError> {
        let english = self.translate(line)?;
        let words = self.gloss(line, &english)?;
        Ok(Translation { english, words })
    }
}

/// Split `text` into sentence-aligned chunks of at most `WORDS_PER_PIECE` words.
pub fn pieces(text: &str) -> Vec<String> {
    let mut runs: Vec<Vec<&str>> = Vec::new();
    for sentence in split_sentences(text) {
        let words: Vec<&str> = split_words(sentence).collect();
        if words.is_empty() {
            continue;
        }
        let mut rest = words.as_slice();
        while rest.len() > WORDS_PER_PIECE {
            runs.push(rest[..WORDS_PER_PIECE].to_vec());
            rest = &rest[WORDS_PER_PIECE..];
        }
        if let Some(last) = runs.last_mut().filter(|last| last.len() + rest.len() <= WORDS_PER_PIECE) {
            last.extend_from_slice(rest);
        } else if !rest.is_empty() {
            runs.push(rest.to_vec());
        }
    }
    runs.into_iter().map(|run| run.join(" ")).collect()
}

fn split_sentences(text: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut chars = text.char_indices().peekable();
    let mut start = 0;
    let mut prev_ender = false;
    while let Some((idx, ch)) = chars.next() {
        if prev_ender && is_space(ch) {
            out.push(&text[start..idx]);
            while let Some(&(_, next_ch)) = chars.peek() {
                if !is_space(next_ch) {
                    break;
                }
                chars.next();
            }
            start = chars.peek().map_or(text.len(), |&(next_idx, _)| next_idx);
            prev_ender = false;
        } else {
            prev_ender = matches!(ch, '.' | '!' | '?' | '؟' | '\n');
        }
    }
    out.push(&text[start..]);
    out
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;
    use crate::llama_server::{REQUEST_TIMEOUT, chat};
    use crate::testing::FakeLlamaServer;

    const LINE: &str = "ترى العميل يبي الفاتورة قبل الخميس.";

    fn translator(
        server: &FakeLlamaServer,
    ) -> Translator<impl Fn(&str, usize, Option<&str>) -> Result<String, ServerError> + '_> {
        let endpoint = server.endpoint();
        Translator::new(move |prompt, max_tokens, grammar| {
            chat(&endpoint, prompt, max_tokens, grammar, REQUEST_TIMEOUT, None)
        })
    }

    #[test]
    fn an_arabic_line_comes_back_as_its_english_and_a_gloss_under_each_word() {
        let server = FakeLlamaServer::start();
        let result = translator(&server).annotate(LINE).unwrap();
        assert_eq!(result.english, format!("EN: {LINE}"));
        let expected_words: Gloss = LINE.split_whitespace().map(|w| (w.to_owned(), format!("gloss of {w}"))).collect();
        assert_eq!(result.words, expected_words);
        assert_eq!(
            serde_json::to_value(&result).unwrap(),
            json!({
                "english": format!("EN: {LINE}"),
                "words": LINE.split_whitespace().map(|w| [w.to_owned(), format!("gloss of {w}")]).collect::<Vec<_>>(),
            })
        );
    }

    #[test]
    fn the_gloss_call_is_one_request_with_a_grammar_and_the_translation_as_context() {
        let server = FakeLlamaServer::start();
        translator(&server).annotate(LINE).unwrap();
        let requests = server.requests();
        assert_eq!(requests.len(), 2);
        assert!(requests[0].get("grammar").is_none());
        assert!(requests[1].get("grammar").and_then(|v| v.as_str()).is_some());
        assert!(requests[1]["messages"].to_string().contains(&format!("Translation: EN: {LINE}")));
    }

    #[test]
    fn a_line_with_no_arabic_is_its_own_translation_and_never_reaches_the_model() {
        for line in ["", "   ", "Send the stall photos tonight.", "12:30 - 13:45"] {
            let server = FakeLlamaServer::start();
            let result = translator(&server).annotate(line).unwrap();
            let expected = Translation {
                english: collapse_whitespace(line),
                words: split_words(line).map(|w| (w.to_owned(), w.to_owned())).collect(),
            };
            assert_eq!(result, expected);
            assert!(server.requests().is_empty());
        }
    }

    #[test]
    fn a_mixed_line_keeps_its_english_words_as_their_own_gloss() {
        let line = "خلنا نراجع الـ budget قبل الاجتماع";
        let server = FakeLlamaServer::start();
        let result = translator(&server).annotate(line).unwrap();
        assert!(result.words.contains(&("budget".into(), "budget".into())));
        let words: Vec<&str> = result.words.iter().map(|(w, _)| w.as_str()).collect();
        let expected: Vec<&str> = line.split_whitespace().collect();
        assert_eq!(words, expected);
    }

    #[test]
    fn a_dictation_of_thousands_of_words_is_translated_in_pieces_and_glossed_whole() {
        let sentence = "المحل يفتح الساعة تسع الصبح، بس الجمعة بعد الصلاة.";
        let text = std::iter::repeat_n(sentence, 400).collect::<Vec<_>>().join(" ");
        let server = FakeLlamaServer::start();
        let result = translator(&server).annotate(&text).unwrap();
        assert_eq!(result.words.len(), 3_600);
        let words: Vec<&str> = result.words.iter().map(|(w, _)| w.as_str()).collect();
        let expected: Vec<&str> = text.split_whitespace().collect();
        assert_eq!(words, expected);
        let translations = server.requests().into_iter().filter(|req| req.get("grammar").is_none()).count();
        assert!(translations > 1);
    }

    #[test]
    fn pieces_end_at_sentence_ends_and_never_exceed_the_word_limit() {
        let short = "وين حطيت مفاتيح المحل؟";
        let long = std::iter::repeat_n("كلمة", WORDS_PER_PIECE * 2 + 7).collect::<Vec<_>>().join(" ");
        let input = format!("{short} {long}\n{short}");
        let cut = pieces(&input);
        assert!(cut.iter().all(|piece| split_words(piece).count() <= WORDS_PER_PIECE));
        let joined = cut.join(" ");
        let got: Vec<&str> = split_words(&joined).collect();
        let expected: Vec<&str> = split_words(&input).collect();
        assert_eq!(got, expected);
        assert!(cut[0].starts_with(short));
    }

    #[test]
    fn blank_text_has_no_pieces() {
        assert!(pieces(" \n\t ").is_empty());
    }

    #[test]
    fn a_line_counts_as_arabic_only_with_an_arabic_letter_in_it() {
        for (text, arabic) in [("وين؟", true), ("؟ ، ؛", false), ("OK", false), ("", false), ("١٢٣", false)] {
            assert_eq!(has_arabic(text), arabic, "{text}");
        }
    }
}
