//! The prompts as the model's numbers. Its tokenizer takes 300 ms to read and 34 MB to keep, for a handful of texts that
//! hardly ever change. So it is only opened for a new text, and what comes of it is remembered on disk.

use std::collections::HashMap;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, PoisonError};
use std::time::UNIX_EPOCH;

use serde_json::{Map, Value, json};
use tokenizers::Tokenizer;

use crate::{EngineError, Result};

pub(crate) struct Tokens {
    tokenizer: PathBuf,
    memory: Option<PathBuf>,
    known: Mutex<HashMap<String, Known>>,
}

struct Known {
    ids: Vec<i32>,
    /// Since the start. The others are forgotten with the next text that is new.
    is_used: bool,
}

impl Tokens {
    /// Remembers in the file `memory`, or nowhere.
    pub fn new(tokenizer: PathBuf, memory: Option<&Path>) -> Tokens {
        let known = memory.and_then(|memory| read(memory, &tokenizer)).unwrap_or_default();
        Tokens { tokenizer, memory: memory.map(Into::into), known: Mutex::new(known) }
    }

    pub fn of(&self, texts: &[&str]) -> Result<Vec<Vec<i32>>> {
        let mut known = self.known.lock().unwrap_or_else(PoisonError::into_inner);
        let new: Vec<&str> = texts.iter().filter(|text| !known.contains_key(**text)).copied().collect();
        if !new.is_empty() {
            let tokenizer = Tokenizer::from_file(&self.tokenizer).map_err(unusable)?;
            known.retain(|text, known| known.is_used || texts.contains(&text.as_str()));
            for text in new {
                let encoded = tokenizer.encode_fast(text, false).map_err(unusable)?;
                let ids = encoded.get_ids().iter().map(|&id| id as i32).collect();
                known.insert(text.to_owned(), Known { ids, is_used: false });
            }
        }
        let is_news = texts.iter().any(|text| !known[*text].is_used);
        let ids = texts.iter().map(|text| {
            let known = known.get_mut(*text).expect("it is known by now");
            known.is_used = true;
            known.ids.clone()
        });
        let ids = ids.collect();
        if let Some(memory) = self.memory.as_ref().filter(|_| is_news)
            && let Err(error) = write(memory, &self.tokenizer, &known)
        {
            log::debug!("The prompts aren't remembered: {error}");
        }
        Ok(ids)
    }
}

fn unusable(error: tokenizers::Error) -> EngineError {
    EngineError::new(format!("The model's tokenizer can't be used. {error}"))
}

/// Another tokenizer has other numbers.
fn state_of(tokenizer: &Path) -> io::Result<Value> {
    let file = fs::metadata(tokenizer)?;
    let modified = file.modified()?.duration_since(UNIX_EPOCH).unwrap_or_default();
    Ok(json!([tokenizer, file.len(), modified.as_millis() as u64]))
}

fn read(memory: &Path, tokenizer: &Path) -> Option<HashMap<String, Known>> {
    let saved: Value = serde_json::from_slice(&fs::read(memory).ok()?).ok()?;
    if saved["tokenizer"] != state_of(tokenizer).ok()? {
        return None;
    }
    let ids = |ids: &Value| serde_json::from_value(ids.clone()).ok();
    let known = |(text, saved): (&String, &Value)| Some((text.clone(), Known { ids: ids(saved)?, is_used: false }));
    Some(saved["prompts"].as_object()?.iter().filter_map(known).collect())
}

fn write(memory: &Path, tokenizer: &Path, known: &HashMap<String, Known>) -> io::Result<()> {
    let used = known.iter().filter(|(_, known)| known.is_used);
    let prompts: Map<String, Value> = used.map(|(text, known)| (text.clone(), json!(known.ids))).collect();
    if let Some(folder) = memory.parent() {
        fs::create_dir_all(folder)?;
    }
    let staged = memory.with_extension(format!("{}.tmp", std::process::id()));
    fs::write(&staged, json!({"tokenizer": state_of(tokenizer)?, "prompts": prompts}).to_string())?;
    fs::rename(&staged, memory)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every word is its place in the list.
    fn tokenizer(folder: &Path, words: &[&str]) -> PathBuf {
        let vocabulary: Map<String, Value> =
            words.iter().enumerate().map(|(at, word)| ((*word).to_owned(), at.into())).collect();
        let file = folder.join("tokenizer.json");
        let model = json!({"type": "WordLevel", "vocab": vocabulary, "unk_token": words[0]});
        let whole = json!({"version": "1.0", "added_tokens": [], "normalizer": null, "post_processor": null,
            "pre_tokenizer": {"type": "Whitespace"}, "decoder": null, "model": model});
        fs::write(&file, whole.to_string()).unwrap();
        file
    }

    #[test]
    fn a_text_is_only_worked_out_once_and_forgotten_when_nobody_uses_it() {
        let folder = std::env::temp_dir().join(format!("skryb-tokens-{}", std::process::id()));
        fs::create_dir_all(&folder).unwrap();
        let (file, memory) =
            (tokenizer(&folder, &["?", "names", "Zoë", "Ali"]), folder.join("cache").join("prompts.json"));
        let started = |file: &Path| Tokens::new(file.to_owned(), Some(&memory));
        assert_eq!(started(&file).of(&["names Zoë", "names"]).unwrap(), [vec![1, 2], vec![1]]);

        let remembers = |tokens: &Tokens, text: &str| tokens.known.lock().unwrap().contains_key(text);
        let second = started(&file);
        assert!(remembers(&second, "names Zoë") && remembers(&second, "names"));
        assert_eq!(second.of(&["names Ali", "names"]).unwrap(), [vec![1, 3], vec![1]]);
        let third = started(&file);
        assert!(remembers(&third, "names Ali") && !remembers(&third, "names Zoë"));

        let other = tokenizer(&folder, &["?", "Ali", "names", "Zoë", "more"]);
        assert_eq!(started(&other).of(&["names Ali"]).unwrap(), [[2, 1]]);
        fs::remove_dir_all(folder).unwrap();
    }
}
