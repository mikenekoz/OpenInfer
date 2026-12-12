//! The model's tokenizer (HuggingFace `tokenizer.json`) and incremental detokenization.

use std::collections::HashMap;
use std::fs;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use serde::Deserialize;
use serde_json::Value;
use tokenizers::{step_decode_stream, Tokenizer};

#[derive(Debug, thiserror::Error)]
pub enum TokenizerError {
    #[error("{}: {message}", .path.display())]
    Load { path: PathBuf, message: String },
    #[error("{0}")]
    Tokenize(String),
}

impl TokenizerError {
    fn load(path: &Path, error: impl std::fmt::Display) -> Self {
        Self::Load { path: path.to_owned(), message: error.to_string() }
    }

    fn tokenize(error: tokenizers::Error) -> Self {
        Self::Tokenize(error.to_string())
    }
}

fn optional_config(path: &Path) -> Result<Value, TokenizerError> {
    match fs::read(path) {
        Ok(data) => serde_json::from_slice(&data).map_err(|e| TokenizerError::load(path, e)),
        Err(e) if e.kind() == ErrorKind::NotFound => Ok(Value::Null),
        Err(e) => Err(TokenizerError::load(path, e)),
    }
}

/// The special-token strings a chat template may use (`bos_token`, `eos_token`, `pad_token`),
/// from `tokenizer_config.json` (a string or an object with `content`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SpecialTokens {
    pub bos: Option<String>,
    pub eos: Option<String>,
    pub pad: Option<String>,
}

/// A checkpoint's tokenizer. Shared by every request (`Arc`); immutable after loading.
pub struct TextTokenizer {
    inner: Tokenizer,
    special: SpecialTokens,
    eos_ids: Vec<u32>,
    token_bytes: Vec<Vec<u8>>,
}

impl TextTokenizer {
    /// Load from a checkpoint directory: `tokenizer.json` (required), `tokenizer_config.json`
    /// (special tokens), `config.json` and `generation_config.json` (EOS ids: `eos_token_id`, an
    /// int or a list, at the top level or under `text_config`); the optional files may be absent.
    /// Padding and truncation are disabled.
    pub fn from_dir(dir: &Path) -> Result<Self, TokenizerError> {
        let path = dir.join("tokenizer.json");
        let mut inner = Tokenizer::from_file(&path).map_err(|e| TokenizerError::load(&path, e))?;
        inner.with_padding(None);
        inner.with_truncation(None).map_err(|e| TokenizerError::load(&path, e))?;
        let token_bytes = vocabulary_bytes(&inner).map_err(|e| TokenizerError::load(&path, e))?;

        let path = dir.join("tokenizer_config.json");
        let config = optional_config(&path)?;
        let token = |key: &str| {
            let value = &config[key];
            Option::<String>::deserialize(value.get("content").unwrap_or(value))
                .map_err(|e| TokenizerError::load(&path, e))
        };
        let special = SpecialTokens { bos: token("bos_token")?, eos: token("eos_token")?, pad: token("pad_token")? };
        let mut eos_ids: Vec<_> = special.eos.as_ref().and_then(|s| inner.token_to_id(s)).into_iter().collect();
        for file in ["config.json", "generation_config.json"] {
            let path = dir.join(file);
            let config = optional_config(&path)?;
            for ids in [&config["eos_token_id"], &config["text_config"]["eos_token_id"]] {
                if !ids.is_null() {
                    let ids = ids.as_array().map(Vec::as_slice).unwrap_or(std::slice::from_ref(ids));
                    for id in ids {
                        eos_ids.push(u32::deserialize(id).map_err(|e| TokenizerError::load(&path, e))?);
                    }
                }
            }
        }
        eos_ids.sort_unstable();
        eos_ids.dedup();
        Ok(Self { inner, special, eos_ids, token_bytes })
    }

    /// Token ids of `text`. A chat template's output already holds its special tokens: encode it
    /// with `add_special_tokens = false`.
    pub fn encode(&self, text: &str, add_special_tokens: bool) -> Result<Vec<u32>, TokenizerError> {
        let encoding = self.inner.encode(text, add_special_tokens).map_err(TokenizerError::tokenize)?;
        Ok(encoding.get_ids().to_vec())
    }

    pub fn decode(&self, ids: &[u32], skip_special_tokens: bool) -> Result<String, TokenizerError> {
        self.inner.decode(ids, skip_special_tokens).map_err(TokenizerError::tokenize)
    }

    /// Generation stops at these: the tokenizer's `eos_token` ∪ `eos_token_id` of `config.json`
    /// ∪ that of `generation_config.json`. Sorted, without duplicates.
    pub fn eos_ids(&self) -> &[u32] {
        &self.eos_ids
    }

    pub fn special_tokens(&self) -> &SpecialTokens {
        &self.special
    }

    /// The id of a token string (vocabulary or added token).
    pub fn token_id(&self, token: &str) -> Option<u32> {
        self.inner.token_to_id(token)
    }

    /// Whether `id` is a special added token (skipped by `decode(.., true)`).
    pub fn is_special(&self, id: u32) -> bool {
        self.inner.get_added_vocabulary().get_added_tokens_decoder().get(&id).is_some_and(|token| token.special)
    }

    /// The bytes token `id` stands for: a vocabulary token's byte-level string mapped back to raw
    /// bytes (possibly part of a UTF-8 character), an added token's content as UTF-8. Built once
    /// when loading. Empty for ids outside the vocabulary.
    pub fn token_bytes(&self, id: u32) -> &[u8] {
        self.token_bytes.get(id as usize).map(Vec::as_slice).unwrap_or_default()
    }

    /// Number of ids (vocabulary and added tokens): valid ids are below it.
    pub fn vocab_size(&self) -> usize {
        self.token_bytes.len()
    }
}

fn vocabulary_bytes(tokenizer: &Tokenizer) -> Result<Vec<Vec<u8>>, String> {
    // GPT-2 maps printable bytes to themselves and the rest to consecutive code points from U+0100.
    let mut next = 256;
    let mut byte_for_char = HashMap::with_capacity(256);
    for byte in 0..=u8::MAX {
        let ch = match byte {
            b'!'..=b'~' | 0xa1..=0xac | 0xae..=0xff => char::from(byte),
            _ => {
                let ch = char::from_u32(next).unwrap();
                next += 1;
                ch
            }
        };
        byte_for_char.insert(ch, byte);
    }
    let vocab = tokenizer.get_vocab(true);
    let size = vocab.values().max().map_or(0, |&id| id as usize + 1);
    let mut bytes = vec![Vec::new(); size];
    let added = tokenizer.get_added_vocabulary().get_added_tokens_decoder();
    for (token, id) in vocab {
        bytes[id as usize] = if let Some(added) = added.get(&id) {
            added.content.as_bytes().to_vec()
        } else {
            token
                .chars()
                .map(|c| {
                    byte_for_char
                        .get(&c)
                        .copied()
                        .ok_or_else(|| format!("token {id} contains non-byte-level character {c:?}"))
                })
                .collect::<Result<_, _>>()?
        };
    }
    Ok(bytes)
}

/// Incremental detokenization of one generated sequence, special tokens skipped. The
/// concatenation of every `push` and the final `finish` equals `decode(all ids, true)`.
pub struct Detokenizer {
    tokenizer: Arc<TextTokenizer>,
    // DecodeStream::step's state, kept here because DecodeStream borrows its tokenizer.
    window: Vec<u32>,
    prefix: String,
    prefix_index: usize,
    all_ids: Vec<u32>,
    emitted_len: usize,
}

impl Detokenizer {
    pub fn new(tokenizer: std::sync::Arc<TextTokenizer>) -> Self {
        Self {
            tokenizer,
            window: Vec::new(),
            prefix: String::new(),
            prefix_index: 0,
            all_ids: Vec::new(),
            emitted_len: 0,
        }
    }

    /// Add one generated token; returns the text that became final (empty while an incomplete
    /// UTF-8 character is held back).
    pub fn push(&mut self, id: u32) -> Result<String, TokenizerError> {
        let chunk = step_decode_stream(
            &self.tokenizer.inner,
            vec![id],
            true,
            &mut self.window,
            &mut self.prefix,
            &mut self.prefix_index,
        )
        .map_err(TokenizerError::tokenize)?
        .unwrap_or_default();
        self.all_ids.push(id);
        self.emitted_len += chunk.len();
        Ok(chunk)
    }

    /// The sequence ended: whatever is still held back, decoded as `decode` would (an incomplete
    /// character as U+FFFD).
    pub fn finish(&mut self) -> Result<String, TokenizerError> {
        let text = self.tokenizer.decode(&self.all_ids, true)?;
        let tail = text
            .get(self.emitted_len..)
            .ok_or_else(|| TokenizerError::Tokenize("invalid streaming decode prefix".into()))?;
        self.emitted_len = text.len();
        Ok(tail.to_owned())
    }
}
