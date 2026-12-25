//! Prefix matching: which cached boundaries a request's prefix reaches (docs/design.md 7.4.3).
//!
//! A *boundary* is a position `p` (a multiple of the spec's `base_block_size`) on a request's
//! path: it identifies the prefix "these `p` tokens, after this namespace". A [`PrefixIndex`] only
//! knows that topology: which boundaries exist and their [`BoundaryId`]s. It never sees cache
//! units, refcounts or the cache spec. What is stored at a boundary (the KV block ending there, a
//! state checkpoint at it, ...), whether a request can resume there, and eviction belong to the
//! KV manager, so every index implementation (hash, radix, ...) shares those rules.
//!
//! The index is prefix-closed: a boundary is interned only when the boundary before it on the
//! same path exists, and only a leaf (a boundary nothing was interned after) can be forgotten.

pub mod key;

pub use key::{NamespaceKey, RequestPath};

use crate::registry::{BuildEnv, SlotKind};

/// A position on a path, in tokens: the number of tokens before it.
pub type Pos = u32;

/// The chained SHA-256 digest of a prefix of whole base blocks (see [`key`]). Content-addressed:
/// the same prefix under the same namespace has the same key on every instance.
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct BlockKey(pub [u8; 32]);

impl std::fmt::Debug for BlockKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "BlockKey(")?;
        for b in &self.0[..8] {
            write!(f, "{b:02x}")?;
        }
        write!(f, "..)")
    }
}

/// A boundary, as the KV manager names it. The manager allocates ids; `generation` tells a
/// reused slot from the boundary that held it before.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct BoundaryId {
    pub index: u32,
    pub generation: u32,
}

/// Non-token content inside the token range `[start, end)` (an image, audio, the values of an input
/// the model defines, ...). Its digest
/// enters the key of every base block the span overlaps, so equal placeholder tokens of
/// different images never share a cache entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ExtraSpan {
    pub start: Pos,
    pub end: Pos,
    pub modality: u8,
    /// No resume point strictly inside the span (bidirectional attention within it). Recorded
    /// now; the rule is applied when vision models arrive.
    pub atomic: bool,
    /// SHA-256 of the content and its preprocessing parameters.
    pub digest: [u8; 32],
}

/// What an index sees of a request: its namespace, tokens, extra spans, and the keys of its whole
/// base blocks (empty when the index does not need keys).
#[derive(Clone, Copy, Debug)]
pub struct PrefixPath<'a> {
    pub namespace: &'a NamespaceKey,
    pub base_block_size: u32,
    pub tokens: &'a [u32],
    pub spans: &'a [ExtraSpan],
    /// `block_keys[i]` identifies the prefix `tokens[..(i + 1) * base_block_size]`.
    pub block_keys: &'a [BlockKey],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InternOutcome {
    /// The boundary is new and now named by the given id.
    Inserted,
    /// The boundary already exists under this id; the given id was not used.
    Existing(BoundaryId),
    /// The index does not record boundaries (no caching).
    Ignored,
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum PrefixError {
    #[error("boundary {pos} is not a positive multiple of the base block size {base}")]
    Unaligned { pos: Pos, base: u32 },
    #[error("boundary {pos} is past the path ({have} tokens, {keys} block keys)")]
    PastPath { pos: Pos, have: usize, keys: usize },
    #[error("the boundary before {pos} is not in the index (boundaries are interned in path order)")]
    NoParent { pos: Pos },
    #[error("{0:?} is not in the index")]
    Unknown(BoundaryId),
    #[error("{0:?} still has boundaries after it; only leaves can be forgotten")]
    NotLeaf(BoundaryId),
}

/// Finds the boundaries of a request's path that are cached. Implementations: none (no caching),
/// hash (chained block keys), radix (later).
pub trait PrefixIndex: Send {
    /// Whether this index caches prefixes.
    fn enabled(&self) -> bool {
        true
    }

    /// Whether [`PrefixPath::block_keys`] must be filled. Without it, nothing is hashed.
    fn needs_block_keys(&self) -> bool {
        true
    }

    /// Append to `out`, in increasing position, every boundary of `path` at or before `through`
    /// that is in the index. Read-only: no recency is updated.
    fn match_path(&self, path: &PrefixPath<'_>, through: Pos, out: &mut Vec<(Pos, BoundaryId)>);

    /// Record boundary `pos` of `path` under `id`, unless it is already there. The boundary
    /// before it (`pos - base_block_size`) must already be in the index, unless `pos` is the
    /// first one.
    fn intern(&mut self, path: &PrefixPath<'_>, pos: Pos, id: BoundaryId) -> Result<InternOutcome, PrefixError>;

    /// Remove a leaf boundary.
    fn forget(&mut self, id: BoundaryId) -> Result<(), PrefixError>;

    /// Boundaries in the index.
    fn len(&self) -> usize;

    fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// The `prefix_index` slot (`engine.kv.index`): builds the KV manager's [`PrefixIndex`].
/// Built-in components: `none` (no prefix caching) and `hash` (chained block keys).
pub struct PrefixIndexSlot;

impl SlotKind for PrefixIndexSlot {
    const NAME: &'static str = "prefix_index";
    const EXTENSIBLE: bool = true;
    type Output = Box<dyn PrefixIndex>;
    type Ctx<'a> = BuildEnv<'a>;
}
