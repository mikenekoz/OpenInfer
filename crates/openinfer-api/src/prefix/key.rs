//! Prefix keys: content-addressed names of prefixes of whole base blocks.
//!
//! Encoding, version 1. All integers little-endian; `lp(x)` is `u32_le(len(x)) || x`.
//!
//! ```text
//! namespace = SHA256("openinfer.prefix.ns.v1\0"
//!                    || lp(weights) || lp(cache) || u32_le(base_block_size)
//!                    || lp(adapters) || lp(salt))
//! key[0]    = SHA256("openinfer.prefix.blk.v1\0" || namespace || block(0))
//! key[i]    = SHA256("openinfer.prefix.blk.v1\0" || key[i - 1] || block(i))
//! block(i)  = u32_le(base_block_size) || the block's tokens as u32_le
//!             || u32_le(n) || n spans overlapping the block, in order of start:
//!                u8(modality) || u8(atomic) || u32_le(start) || u32_le(end) || digest (32 B)
//! ```
//!
//! `weights` identifies the exact weights (a content digest or an immutable revision), `cache`
//! the logical cache layout independent of tensor parallelism, `adapters` the adapter
//! composition (ids, weight digests, order, scales), `salt` anything else that must separate
//! caches (a tenant, an encoder revision). Span positions are absolute token positions.

use sha2::{Digest, Sha256};

use super::{BlockKey, ExtraSpan, Pos, PrefixPath};

/// The root every key of one model configuration chains from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct NamespaceKey(pub [u8; 32]);

/// What separates one cache namespace from another (see the module docs).
#[derive(Clone, Copy, Debug, Default)]
pub struct NamespaceInputs<'a> {
    pub weights: &'a [u8],
    pub cache: &'a [u8],
    pub base_block_size: u32,
    pub adapters: &'a [u8],
    pub salt: &'a [u8],
}

impl NamespaceKey {
    pub fn new(inputs: &NamespaceInputs<'_>) -> Self {
        fn add_field(hash: &mut Sha256, bytes: &[u8]) {
            let len = u32::try_from(bytes.len()).expect("namespace field length must fit in u32");
            hash.update(len.to_le_bytes());
            hash.update(bytes);
        }

        let mut hash = Sha256::new();
        hash.update(b"openinfer.prefix.ns.v1\0");
        add_field(&mut hash, inputs.weights);
        add_field(&mut hash, inputs.cache);
        hash.update(inputs.base_block_size.to_le_bytes());
        add_field(&mut hash, inputs.adapters);
        add_field(&mut hash, inputs.salt);
        Self(hash.finalize().into())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum KeyError {
    #[error("span [{start}, {end}) must be non-empty and lie within the tokens being appended [{from}, {to})")]
    SpanOutside { start: Pos, end: Pos, from: Pos, to: Pos },
    #[error("spans must be in order of start and must not overlap: [{start}, {end}) after one ending at {prev_end}")]
    SpanOrder { start: Pos, end: Pos, prev_end: Pos },
    #[error("cannot truncate to {len}: it is inside span [{start}, {end})")]
    TruncateInSpan { len: Pos, start: Pos, end: Pos },
    #[error("a path holds at most {max} tokens")]
    TooLong { max: u64 },
}

/// A request's tokens, extra spans and block keys, kept as the request grows. Each whole base
/// block is hashed once, when it completes (only if `hash` was asked for), so probes, admission
/// and per-chunk publication reuse the keys.
#[derive(Clone, Debug)]
pub struct RequestPath {
    namespace: NamespaceKey,
    base_block_size: u32,
    hash: bool,
    tokens: Vec<u32>,
    spans: Vec<ExtraSpan>,
    keys: Vec<BlockKey>,
}

impl RequestPath {
    /// An empty path. `hash`: compute block keys (an index that needs them is in use).
    /// Panics if `base_block_size` is 0.
    pub fn new(namespace: NamespaceKey, base_block_size: u32, hash: bool) -> Self {
        assert!(base_block_size > 0, "base_block_size must be positive");
        Self { namespace, base_block_size, hash, tokens: Vec::new(), spans: Vec::new(), keys: Vec::new() }
    }

    /// Append tokens, with the spans that lie inside them (absolute positions within
    /// `[len, len + tokens.len())`, sorted, not overlapping, after every earlier span). Hashes
    /// every base block this completes. On error nothing changes.
    pub fn extend(&mut self, tokens: &[u32], spans: &[ExtraSpan]) -> Result<(), KeyError> {
        let from = self.len();
        let to = extended_len(from, tokens.len())?;
        let mut prev_end = self.spans.last().map_or(0, |span| span.end);
        for span in spans {
            let ExtraSpan { start, end, .. } = *span;
            if start >= end || start < from || end > to {
                return Err(KeyError::SpanOutside { start, end, from, to });
            }
            if start < prev_end {
                return Err(KeyError::SpanOrder { start, end, prev_end });
            }
            prev_end = end;
        }

        self.tokens.extend_from_slice(tokens);
        self.spans.extend_from_slice(spans);
        if self.hash {
            let whole_blocks = (to / self.base_block_size) as usize;
            while self.keys.len() < whole_blocks {
                self.keys.push(self.next_block_key());
            }
        }
        Ok(())
    }

    fn next_block_key(&self) -> BlockKey {
        let size = self.base_block_size as usize;
        let start = self.keys.len() * size;
        let end = start + size;
        let first = self.spans.partition_point(|span| span.end <= start as Pos);
        let last = self.spans.partition_point(|span| span.start < end as Pos);
        let spans = &self.spans[first..last];

        let mut hash = Sha256::new();
        hash.update(b"openinfer.prefix.blk.v1\0");
        hash.update(self.keys.last().map_or(&self.namespace.0, |key| &key.0));
        hash.update(self.base_block_size.to_le_bytes());
        for token in &self.tokens[start..end] {
            hash.update(token.to_le_bytes());
        }
        hash.update((spans.len() as u32).to_le_bytes());
        for span in spans {
            hash.update([span.modality, u8::from(span.atomic)]);
            hash.update(span.start.to_le_bytes());
            hash.update(span.end.to_le_bytes());
            hash.update(span.digest);
        }
        BlockKey(hash.finalize().into())
    }

    /// Drop tokens after `len` (e.g. rejected draft tokens), with the keys of blocks no longer
    /// whole. A span may not be cut. No-op if `len >= self.len()`.
    pub fn truncate(&mut self, len: Pos) -> Result<(), KeyError> {
        let keep = self.spans.partition_point(|span| span.end <= len);
        if let Some(span) = self.spans.get(keep).filter(|span| span.start < len) {
            return Err(KeyError::TruncateInSpan { len, start: span.start, end: span.end });
        }
        self.tokens.truncate(len as usize);
        self.spans.truncate(keep);
        self.keys.truncate((len / self.base_block_size) as usize);
        Ok(())
    }

    pub fn len(&self) -> Pos {
        self.tokens.len() as Pos
    }

    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }

    pub fn namespace(&self) -> &NamespaceKey {
        &self.namespace
    }

    pub fn base_block_size(&self) -> u32 {
        self.base_block_size
    }

    pub fn tokens(&self) -> &[u32] {
        &self.tokens
    }

    pub fn spans(&self) -> &[ExtraSpan] {
        &self.spans
    }

    /// Keys of the whole base blocks so far (empty unless hashing was asked for).
    pub fn keys(&self) -> &[BlockKey] {
        &self.keys
    }

    pub fn path(&self) -> PrefixPath<'_> {
        PrefixPath {
            namespace: &self.namespace,
            base_block_size: self.base_block_size,
            tokens: &self.tokens,
            spans: &self.spans,
            block_keys: &self.keys,
        }
    }
}

fn extended_len(from: Pos, additional: usize) -> Result<Pos, KeyError> {
    if additional > (Pos::MAX - from) as usize {
        return Err(KeyError::TooLong { max: u64::from(Pos::MAX) });
    }
    Ok(from + additional as Pos)
}

#[cfg(test)]
mod tests;
