//! Built-in prefix indexes: [`NoneIndex`] (no caching) and [`HashIndex`] (chained block keys).
//! See `openinfer_api::prefix` for the contract.

use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};

use openinfer_api::prefix::{BlockKey, BoundaryId, InternOutcome, Pos, PrefixError, PrefixIndex, PrefixPath};

/// Caches nothing: no boundary is ever recorded, and paths are never hashed.
#[derive(Clone, Copy, Debug, Default)]
pub struct NoneIndex;

impl PrefixIndex for NoneIndex {
    fn enabled(&self) -> bool {
        false
    }

    fn needs_block_keys(&self) -> bool {
        false
    }

    fn match_path(&self, _path: &PrefixPath<'_>, _through: Pos, _out: &mut Vec<(Pos, BoundaryId)>) {}

    fn intern(&mut self, _path: &PrefixPath<'_>, _pos: Pos, _id: BoundaryId) -> Result<InternOutcome, PrefixError> {
        Ok(InternOutcome::Ignored)
    }

    fn forget(&mut self, id: BoundaryId) -> Result<(), PrefixError> {
        Err(PrefixError::Unknown(id))
    }

    fn len(&self) -> usize {
        0
    }
}

/// Deterministic hasher for [`BlockKey`]: takes the first 8 bytes of its SHA-256 digest as a `u64`.
#[derive(Default)]
struct BlockKeyHasher(u64);

impl Hasher for BlockKeyHasher {
    fn finish(&self) -> u64 {
        self.0
    }

    fn write(&mut self, bytes: &[u8]) {
        if let Some(head) = bytes.get(..8) {
            let mut buf = [0u8; 8];
            buf.copy_from_slice(head);
            self.0 = u64::from_le_bytes(buf);
        }
    }

    // Ignore the slice length prefix emitted by `[u8]::hash`.
    fn write_usize(&mut self, _: usize) {}
}

/// Deterministic 64-bit FNV-1a hasher for [`BoundaryId`].
struct FnvHasher(u64);

impl Default for FnvHasher {
    fn default() -> Self {
        Self(0xcbf29ce484222325)
    }
}

impl Hasher for FnvHasher {
    fn finish(&self) -> u64 {
        self.0
    }

    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 ^= u64::from(b);
            self.0 = self.0.wrapping_mul(0x100000001b3);
        }
    }
}

#[derive(Debug)]
struct Entry {
    id: BoundaryId,
    /// `None` for the first block of a path.
    parent: Option<BlockKey>,
    /// Direct descendants in the index; only entries with 0 children can be forgotten.
    children: usize,
}

/// Boundaries keyed by the chained block key of the prefix they end. Prefix-closed, so along one
/// path the boundaries in the index are exactly the first `m`, found by binary search over the
/// path's keys.
#[derive(Debug, Default)]
pub struct HashIndex {
    by_key: HashMap<BlockKey, Entry, BuildHasherDefault<BlockKeyHasher>>,
    by_id: HashMap<BoundaryId, BlockKey, BuildHasherDefault<FnvHasher>>,
}

impl HashIndex {
    pub fn new() -> Self {
        Self::default()
    }
}

impl PrefixIndex for HashIndex {
    fn match_path(&self, path: &PrefixPath<'_>, through: Pos, out: &mut Vec<(Pos, BoundaryId)>) {
        let base = path.base_block_size;
        let n = path.block_keys.len().min((through / base) as usize);
        let keys = &path.block_keys[..n];
        let m = keys.partition_point(|k| self.by_key.contains_key(k));
        out.reserve(m);
        for (i, key) in keys[..m].iter().enumerate() {
            out.push(((i as u32 + 1) * base, self.by_key[key].id));
        }
    }

    fn intern(&mut self, path: &PrefixPath<'_>, pos: Pos, id: BoundaryId) -> Result<InternOutcome, PrefixError> {
        let base = path.base_block_size;
        if pos == 0 || !pos.is_multiple_of(base) {
            return Err(PrefixError::Unaligned { pos, base });
        }
        let i = (pos / base) as usize;
        if i > path.block_keys.len() {
            return Err(PrefixError::PastPath { pos, have: path.tokens.len(), keys: path.block_keys.len() });
        }
        let key = path.block_keys[i - 1];
        if let Some(entry) = self.by_key.get(&key) {
            return Ok(InternOutcome::Existing(entry.id));
        }
        let parent = if i > 1 {
            let parent_key = path.block_keys[i - 2];
            let parent_entry = self.by_key.get_mut(&parent_key).ok_or(PrefixError::NoParent { pos })?;
            parent_entry.children += 1;
            Some(parent_key)
        } else {
            None
        };
        self.by_key.insert(key, Entry { id, parent, children: 0 });
        let prev = self.by_id.insert(id, key);
        debug_assert!(prev.is_none(), "duplicate {id:?}");
        Ok(InternOutcome::Inserted)
    }

    fn forget(&mut self, id: BoundaryId) -> Result<(), PrefixError> {
        let key = *self.by_id.get(&id).ok_or(PrefixError::Unknown(id))?;
        if self.by_key[&key].children > 0 {
            return Err(PrefixError::NotLeaf(id));
        }
        self.by_id.remove(&id);
        let entry = self.by_key.remove(&key).unwrap();
        if let Some(parent_key) = entry.parent {
            self.by_key.get_mut(&parent_key).unwrap().children -= 1;
        }
        Ok(())
    }

    fn len(&self) -> usize {
        self.by_key.len()
    }
}

#[cfg(test)]
mod tests;
