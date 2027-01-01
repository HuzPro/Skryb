//! GPT-2 byte-level BPE decoder and Whisper generation configuration loader.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::Path;

use serde::Deserialize;

use crate::error::{Result, UrduError};

/// First Whisper special token ID (`<|endoftext|>`).
pub const FIRST_SPECIAL_TOKEN_ID: u32 = 50_257;
/// Hard ceiling on addressable tokenizer vocabulary slots to prevent OOM on crafted JSON.
pub const MAX_VOCAB_SIZE: usize = 1_000_000;
/// Hard ceiling on tokenizer/config JSON file sizes loaded from disk (64 MiB).
pub const MAX_TOKENIZER_FILE_BYTES: u64 = 64 * 1024 * 1024;

/// Prompt tokens used by Whisper Hindi2Hinglish Apex (`language="en"`, `task="transcribe"`, no timestamps).
pub const ROMAN_URDU_PROMPT_TOKENS: [&str; 4] =
    ["<|startoftranscript|>", "<|en|>", "<|transcribe|>", "<|notimestamps|>"];

/// Generation parameters resolved from `generation_config.json` and `config.json`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WhisperGenerationConfig {
    pub eos_token_id: u32,
    pub decoder_start_token_id: u32,
    pub max_length: usize,
    pub suppress_tokens: Vec<u32>,
    pub begin_suppress_tokens: Vec<u32>,
    pub prompt_ids: Vec<u32>,
}

/// GPT-2 byte-level BPE decoder loaded from `tokenizer.json` or `vocab.json` + `added_tokens.json`.
#[derive(Debug, Clone)]
pub struct WhisperTokenizer {
    id_to_piece: Vec<Option<String>>,
    is_special: Vec<bool>,
    is_added: Vec<bool>,
    token_to_id: HashMap<String, u32>,
    byte_decoder: HashMap<char, u8>,
}

impl WhisperTokenizer {
    /// Loads a Whisper tokenizer from a snapshot directory.
    pub fn from_snapshot(snapshot_dir: &Path) -> Result<Self> {
        let tokenizer_json = snapshot_dir.join("tokenizer.json");
        if tokenizer_json.is_file() {
            let content = read_bounded_string(&tokenizer_json, MAX_TOKENIZER_FILE_BYTES)?;
            return Self::from_tokenizer_json_str(&content);
        }
        let vocab_path = snapshot_dir.join("vocab.json");
        if vocab_path.is_file() {
            let vocab_str = read_bounded_string(&vocab_path, MAX_TOKENIZER_FILE_BYTES)?;
            let added_path = snapshot_dir.join("added_tokens.json");
            let added_str = if added_path.is_file() {
                Some(read_bounded_string(&added_path, MAX_TOKENIZER_FILE_BYTES)?)
            } else {
                None
            };
            return Self::from_vocab_and_added_str(&vocab_str, added_str.as_deref());
        }
        Err(UrduError::Tokenizer(format!("no tokenizer.json or vocab.json found in '{}'", snapshot_dir.display())))
    }

    /// Parses a HuggingFace `tokenizer.json` string.
    pub fn from_tokenizer_json_str(json: &str) -> Result<Self> {
        #[derive(Deserialize)]
        struct AddedToken {
            id: u32,
            content: String,
            #[serde(default)]
            special: bool,
        }
        #[derive(Deserialize)]
        struct ModelSection {
            vocab: HashMap<String, u32>,
        }
        #[derive(Deserialize)]
        struct TokenizerFile {
            model: ModelSection,
            #[serde(default)]
            added_tokens: Vec<AddedToken>,
        }

        let parsed: TokenizerFile = serde_json::from_str(json)?;
        let mut max_id = parsed.model.vocab.values().copied().max().unwrap_or(0);
        for added in &parsed.added_tokens {
            if added.id > max_id {
                max_id = added.id;
            }
        }
        let size = checked_vocab_table_len(max_id)?;
        let mut id_to_piece = vec![None; size];
        let mut is_special = vec![false; size];
        let mut is_added = vec![false; size];
        let mut token_to_id = HashMap::with_capacity(parsed.model.vocab.len() + parsed.added_tokens.len());

        for (piece, id) in parsed.model.vocab {
            id_to_piece[id as usize] = Some(piece.clone());
            token_to_id.insert(piece, id);
        }
        for added in parsed.added_tokens {
            let idx = added.id as usize;
            let looks_like_control =
                added.id >= FIRST_SPECIAL_TOKEN_ID && added.content.starts_with("<|") && added.content.ends_with("|>");
            id_to_piece[idx] = Some(added.content.clone());
            is_special[idx] = added.special || looks_like_control;
            is_added[idx] = true;
            token_to_id.insert(added.content, added.id);
        }

        Ok(Self { id_to_piece, is_special, is_added, token_to_id, byte_decoder: gpt2_byte_decoder() })
    }

    /// Parses `vocab.json` plus optional `added_tokens.json` maps (`token -> id`).
    pub fn from_vocab_and_added_str(vocab_json: &str, added_json: Option<&str>) -> Result<Self> {
        let vocab: HashMap<String, u32> = serde_json::from_str(vocab_json)?;
        let added: HashMap<String, u32> = match added_json {
            Some(s) => serde_json::from_str(s)?,
            None => HashMap::new(),
        };
        let max_id = vocab.values().chain(added.values()).copied().max().unwrap_or(0);
        let size = checked_vocab_table_len(max_id)?;
        let mut id_to_piece = vec![None; size];
        let mut is_special = vec![false; size];
        let mut is_added = vec![false; size];
        let mut token_to_id = HashMap::with_capacity(vocab.len() + added.len());

        for (piece, id) in vocab {
            id_to_piece[id as usize] = Some(piece.clone());
            token_to_id.insert(piece, id);
        }
        for (piece, id) in added {
            let idx = id as usize;
            let special = id >= FIRST_SPECIAL_TOKEN_ID || (piece.starts_with("<|") && piece.ends_with("|>"));
            id_to_piece[idx] = Some(piece.clone());
            is_special[idx] = special;
            is_added[idx] = true;
            token_to_id.insert(piece, id);
        }

        Ok(Self { id_to_piece, is_special, is_added, token_to_id, byte_decoder: gpt2_byte_decoder() })
    }

    /// Constructs a small synthetic tokenizer for unit tests.
    pub fn from_pieces(pieces: &[(u32, &str, bool)]) -> Self {
        let max_id = pieces.iter().map(|&(id, _, _)| id).max().unwrap_or(0);
        let size = max_id as usize + 1;
        let mut id_to_piece = vec![None; size];
        let mut is_special = vec![false; size];
        let mut is_added = vec![false; size];
        let mut token_to_id = HashMap::with_capacity(pieces.len());
        for &(id, piece, special) in pieces {
            id_to_piece[id as usize] = Some(piece.to_owned());
            is_special[id as usize] = special;
            is_added[id as usize] = special;
            token_to_id.insert(piece.to_owned(), id);
        }
        Self { id_to_piece, is_special, is_added, token_to_id, byte_decoder: gpt2_byte_decoder() }
    }

    /// Looks up a token ID by its exact piece or special token string.
    pub fn token_to_id(&self, token: &str) -> Option<u32> {
        self.token_to_id.get(token).copied()
    }

    /// Number of addressable ID slots (`max_id + 1`).
    pub fn vocab_size(&self) -> usize {
        self.id_to_piece.len()
    }

    /// Resolves the standard Roman Urdu Apex prompt IDs (`<|startoftranscript|> <|en|> <|transcribe|> <|notimestamps|>`).
    pub fn roman_urdu_prompt_ids(&self) -> Result<Vec<u32>> {
        self.resolve_prompt_ids(&ROMAN_URDU_PROMPT_TOKENS)
    }

    /// Resolves an arbitrary sequence of control token strings into token IDs.
    pub fn resolve_prompt_ids(&self, marks: &[&str]) -> Result<Vec<u32>> {
        marks
            .iter()
            .map(|&mark| {
                self.token_to_id(mark).ok_or_else(|| UrduError::Tokenizer(format!("missing prompt token '{mark}'")))
            })
            .collect()
    }

    /// Decodes a sequence of token IDs into UTF-8 text.
    pub fn decode(&self, ids: &[u32], skip_special_tokens: bool) -> String {
        let mut out = String::new();
        let mut byte_buf: Vec<u8> = Vec::new();

        for &id in ids {
            let idx = id as usize;
            let Some(piece) = self.id_to_piece.get(idx).and_then(|p| p.as_deref()) else {
                continue;
            };
            let is_ctrl = self.is_special.get(idx).copied().unwrap_or(false)
                || (id >= FIRST_SPECIAL_TOKEN_ID && piece.starts_with("<|") && piece.ends_with("|>"));
            if skip_special_tokens && is_ctrl {
                continue;
            }
            if self.is_added.get(idx).copied().unwrap_or(false) {
                flush_bytes(&mut byte_buf, &mut out);
                out.push_str(piece);
                continue;
            }
            for ch in piece.chars() {
                if let Some(&b) = self.byte_decoder.get(&ch) {
                    byte_buf.push(b);
                } else {
                    flush_bytes(&mut byte_buf, &mut out);
                    out.push(ch);
                }
            }
        }
        flush_bytes(&mut byte_buf, &mut out);
        out
    }

    /// Loads generation parameters from `generation_config.json` and `config.json` in `snapshot_dir`.
    pub fn load_generation_config(&self, snapshot_dir: &Path) -> Result<WhisperGenerationConfig> {
        let config_str = read_bounded_string(&snapshot_dir.join("config.json"), MAX_TOKENIZER_FILE_BYTES)?;
        let gen_path = snapshot_dir.join("generation_config.json");
        let gen_str =
            if gen_path.is_file() { Some(read_bounded_string(&gen_path, MAX_TOKENIZER_FILE_BYTES)?) } else { None };
        self.parse_generation_config(&config_str, gen_str.as_deref())
    }

    /// Parses generation settings from raw `config.json` and optional `generation_config.json` text.
    pub fn parse_generation_config(
        &self,
        config_json: &str,
        gen_json: Option<&str>,
    ) -> Result<WhisperGenerationConfig> {
        #[derive(Deserialize, Default)]
        struct RawGen {
            eos_token_id: Option<u32>,
            decoder_start_token_id: Option<u32>,
            max_length: Option<usize>,
            max_target_positions: Option<usize>,
            vocab_size: Option<usize>,
            suppress_tokens: Option<Vec<u32>>,
            begin_suppress_tokens: Option<Vec<u32>>,
        }

        let cfg: RawGen = serde_json::from_str(config_json)?;
        let gen_cfg: RawGen = match gen_json {
            Some(s) => serde_json::from_str(s)?,
            None => RawGen::default(),
        };

        let vocab_limit = u32::try_from(cfg.vocab_size.unwrap_or(self.vocab_size()))
            .map_err(|_| UrduError::Config("vocab_size exceeds u32 range".to_owned()))?;
        let eos_token_id = gen_cfg
            .eos_token_id
            .or(cfg.eos_token_id)
            .or_else(|| self.token_to_id("<|endoftext|>"))
            .ok_or_else(|| UrduError::Config("missing eos_token_id".to_owned()))?;
        let decoder_start_token_id = gen_cfg
            .decoder_start_token_id
            .or(cfg.decoder_start_token_id)
            .or_else(|| self.token_to_id("<|startoftranscript|>"))
            .ok_or_else(|| UrduError::Config("missing decoder_start_token_id".to_owned()))?;
        let max_target = cfg.max_target_positions.unwrap_or(448);
        let max_length = gen_cfg.max_length.unwrap_or(max_target).min(max_target);

        let filter_ids = |raw: Vec<u32>| -> Vec<u32> {
            let mut seen = HashSet::new();
            raw.into_iter().filter(|&id| id < vocab_limit && seen.insert(id)).collect()
        };

        let suppress_tokens = filter_ids(gen_cfg.suppress_tokens.or(cfg.suppress_tokens).unwrap_or_default());
        let begin_suppress_tokens =
            filter_ids(gen_cfg.begin_suppress_tokens.or(cfg.begin_suppress_tokens).unwrap_or_default());
        let prompt_ids = self.roman_urdu_prompt_ids()?;

        Ok(WhisperGenerationConfig {
            eos_token_id,
            decoder_start_token_id,
            max_length,
            suppress_tokens,
            begin_suppress_tokens,
            prompt_ids,
        })
    }
}

fn read_bounded_string(path: &Path, max_bytes: u64) -> Result<String> {
    let meta = fs::metadata(path)?;
    if meta.len() > max_bytes {
        return Err(UrduError::Tokenizer(format!(
            "file '{}' size {} exceeds {max_bytes}-byte limit",
            path.display(),
            meta.len()
        )));
    }
    Ok(fs::read_to_string(path)?)
}

fn checked_vocab_table_len(max_id: u32) -> Result<usize> {
    let size = usize::try_from(max_id)
        .ok()
        .and_then(|v| v.checked_add(1))
        .ok_or_else(|| UrduError::Tokenizer("vocab size overflow".to_owned()))?;
    if size > MAX_VOCAB_SIZE {
        return Err(UrduError::Tokenizer(format!(
            "vocab token id {max_id} exceeds maximum vocab size {MAX_VOCAB_SIZE}"
        )));
    }
    Ok(size)
}

fn flush_bytes(buf: &mut Vec<u8>, out: &mut String) {
    if !buf.is_empty() {
        out.push_str(&String::from_utf8_lossy(buf));
        buf.clear();
    }
}

/// Builds the GPT-2 printable-Unicode-to-byte decoding table.
pub fn gpt2_byte_decoder() -> HashMap<char, u8> {
    let mut direct = [false; 256];
    direct[33..=126].fill(true);
    direct[161..=172].fill(true);
    direct[174..=255].fill(true);

    let mut map = HashMap::with_capacity(256);
    let mut extra = 0u32;
    for (b, &is_direct) in direct.iter().enumerate() {
        let ch = if is_direct {
            char::from_u32(b as u32).expect("valid latin-1 scalar")
        } else {
            let c = char::from_u32(256 + extra).expect("valid extended scalar");
            extra += 1;
            c
        };
        map.insert(ch, b as u8);
    }
    map
}

/// Encodes UTF-8 bytes into GPT-2 byte-level Unicode characters.
pub fn gpt2_byte_encode(text: &str) -> String {
    let decoder = gpt2_byte_decoder();
    let mut encoder = ['\0'; 256];
    for (ch, byte) in decoder {
        encoder[byte as usize] = ch;
    }
    text.as_bytes().iter().map(|&b| encoder[b as usize]).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_gpt2_byte_level_utf8_and_skips_special_tokens() {
        let json = r#"{
            "model": {
                "vocab": {
                    "Hello": 0,
                    "Ġworld": 1,
                    "Ġ": 2,
                    "ðŁ": 3,
                    "ĺĢ": 4
                }
            },
            "added_tokens": [
                {"id": 50257, "content": "<|endoftext|>", "special": true},
                {"id": 50258, "content": "<|startoftranscript|>", "special": true},
                {"id": 50259, "content": "<|en|>", "special": true},
                {"id": 50360, "content": "<|transcribe|>", "special": true},
                {"id": 50364, "content": "<|notimestamps|>", "special": true},
                {"id": 50365, "content": "<|0.00|>", "special": false}
            ]
        }"#;
        let tok = WhisperTokenizer::from_tokenizer_json_str(json).unwrap();
        assert_eq!(tok.roman_urdu_prompt_ids().unwrap(), vec![50258, 50259, 50360, 50364]);

        // Includes timestamp token (50365, special=false in tokenizer.json) which must still be skipped.
        let decoded = tok.decode(&[50258, 50259, 50365, 0, 1, 50257], true);
        assert_eq!(decoded, "Hello world");

        // Multi-byte UTF-8 sequence split across two BPE tokens: U+1F600 (F0 9F 98 80).
        let emoji_encoded = gpt2_byte_encode("😀");
        assert_eq!(emoji_encoded, "ðŁĺĢ");
        assert_eq!(tok.decode(&[3, 4], true), "😀");

        // Keeping special tokens preserves them verbatim.
        let with_special = tok.decode(&[50258, 0, 50257], false);
        assert_eq!(with_special, "<|startoftranscript|>Hello<|endoftext|>");
    }

    #[test]
    fn prefers_generation_config_over_model_config_for_suppress_tokens() {
        let tok = WhisperTokenizer::from_pieces(&[
            (220, "Ġ", false),
            (50257, "<|endoftext|>", true),
            (50258, "<|startoftranscript|>", true),
            (50259, "<|en|>", true),
            (50360, "<|transcribe|>", true),
            (50364, "<|notimestamps|>", true),
        ]);
        let cfg_json = r#"{
            "vocab_size": 51866,
            "eos_token_id": 50257,
            "decoder_start_token_id": 50258,
            "max_target_positions": 448,
            "begin_suppress_tokens": [220, 50256]
        }"#;
        let gen_json = r#"{
            "eos_token_id": 50257,
            "max_length": 448,
            "begin_suppress_tokens": [220, 50257],
            "suppress_tokens": [1, 2, 999999]
        }"#;
        let gen_cfg = tok.parse_generation_config(cfg_json, Some(gen_json)).unwrap();
        assert_eq!(gen_cfg.begin_suppress_tokens, vec![220, 50257]);
        assert_eq!(gen_cfg.suppress_tokens, vec![1, 2]);
        assert_eq!(gen_cfg.eos_token_id, 50257);
        assert_eq!(gen_cfg.max_length, 448);
    }

    #[test]
    fn rejects_crafted_tokenizer_json_with_huge_token_id() {
        let huge_id = u32::MAX - 1;
        let crafted_tok = format!(r#"{{"model":{{"vocab":{{"a":0,"boom":{huge_id}}}}},"added_tokens":[]}}"#);
        assert!(WhisperTokenizer::from_tokenizer_json_str(&crafted_tok).is_err());

        let crafted_added = format!(
            r#"{{"model":{{"vocab":{{"a":0}}}},"added_tokens":[{{"id":{huge_id},"content":"<|bad|>","special":true}}]}}"#
        );
        assert!(WhisperTokenizer::from_tokenizer_json_str(&crafted_added).is_err());

        let crafted_vocab = format!(r#"{{"a":0,"boom":{huge_id}}}"#);
        assert!(WhisperTokenizer::from_vocab_and_added_str(&crafted_vocab, None).is_err());
    }
}
