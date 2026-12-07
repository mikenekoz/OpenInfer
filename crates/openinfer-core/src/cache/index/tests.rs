use std::hash::BuildHasher;

use openinfer_api::prefix::{NamespaceKey, RequestPath};

use super::*;

const fn id(index: u32) -> BoundaryId {
    BoundaryId { index, generation: 0 }
}

fn make_path(ns: u8, base: u32, tokens: &[u32]) -> RequestPath {
    let mut p = RequestPath::new(NamespaceKey([ns; 32]), base, true);
    p.extend(tokens, &[]).unwrap();
    p
}

fn matched(idx: &impl PrefixIndex, p: &RequestPath, through: Pos) -> Vec<(Pos, BoundaryId)> {
    let mut out = Vec::new();
    idx.match_path(&p.path(), through, &mut out);
    out
}

#[test]
fn none_index() {
    let mut idx = NoneIndex;
    assert!(!idx.needs_block_keys());
    assert_eq!(idx.len(), 0);
    assert!(idx.is_empty());

    let mut raw = RequestPath::new(NamespaceKey([1; 32]), 4, false);
    raw.extend(&[1, 2, 3, 4, 5, 6, 7, 8], &[]).unwrap();
    assert_eq!(idx.intern(&raw.path(), 4, id(1)).unwrap(), InternOutcome::Ignored);
    assert_eq!(idx.len(), 0);

    let hashed = make_path(1, 4, &[1, 2, 3, 4]);
    assert_eq!(idx.intern(&hashed.path(), 4, id(1)).unwrap(), InternOutcome::Ignored);
    let mut out = vec![(99, id(9))];
    idx.match_path(&hashed.path(), 4, &mut out);
    assert_eq!(out, vec![(99, id(9))]);
    assert_eq!(idx.forget(id(1)).unwrap_err(), PrefixError::Unknown(id(1)));
}

#[test]
fn intern_and_match_with_through() {
    let mut idx = HashIndex::new();
    assert!(idx.needs_block_keys());
    assert_eq!(idx.len(), 0);
    assert!(idx.is_empty());

    let tokens: Vec<u32> = (0..18).collect();
    let p = make_path(1, 4, &tokens);
    assert!(matched(&idx, &p, 16).is_empty());

    for (k, pos) in [(1, 4), (2, 8), (3, 12)] {
        assert_eq!(idx.intern(&p.path(), pos, id(k)).unwrap(), InternOutcome::Inserted);
    }
    assert_eq!(idx.len(), 3);
    assert!(!idx.is_empty());

    let full = [(4, id(1)), (8, id(2)), (12, id(3))];
    for (through, take) in [(0, 0), (3, 0), (4, 1), (7, 1), (8, 2), (11, 2), (12, 3), (15, 3), (16, 3), (100, 3)] {
        assert_eq!(matched(&idx, &p, through), &full[..take], "through={through}");
    }

    // match_path appends rather than clearing existing output.
    let mut out = vec![(0, id(99))];
    idx.match_path(&p.path(), 8, &mut out);
    assert_eq!(out, vec![(0, id(99)), (4, id(1)), (8, id(2))]);
}

#[test]
fn duplicate_intern_returns_existing() {
    let mut idx = HashIndex::new();
    let p = make_path(1, 4, &[1, 2, 3, 4, 5, 6, 7, 8]);
    assert_eq!(idx.intern(&p.path(), 4, id(1)).unwrap(), InternOutcome::Inserted);
    assert_eq!(idx.intern(&p.path(), 8, id(2)).unwrap(), InternOutcome::Inserted);

    let dup = BoundaryId { index: 99, generation: 1 };
    assert_eq!(idx.intern(&p.path(), 4, dup).unwrap(), InternOutcome::Existing(id(1)));
    assert_eq!(idx.intern(&p.path(), 8, id(100)).unwrap(), InternOutcome::Existing(id(2)));
    assert_eq!(idx.len(), 2);
    assert_eq!(idx.forget(dup).unwrap_err(), PrefixError::Unknown(dup));

    // Duplicate interns must not inflate parent children counts.
    idx.forget(id(2)).unwrap();
    idx.forget(id(1)).unwrap();
    assert!(idx.is_empty());
}

#[test]
fn intern_errors() {
    let mut idx = HashIndex::new();
    let p = make_path(1, 4, &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9]);

    for pos in [0, 1, 3, 5, 7] {
        assert_eq!(idx.intern(&p.path(), pos, id(1)).unwrap_err(), PrefixError::Unaligned { pos, base: 4 });
    }

    for pos in [12, 16] {
        assert_eq!(idx.intern(&p.path(), pos, id(1)).unwrap_err(), PrefixError::PastPath { pos, have: 10, keys: 2 });
    }

    let mut raw = RequestPath::new(NamespaceKey([1; 32]), 4, false);
    raw.extend(&[0, 1, 2, 3, 4, 5, 6, 7], &[]).unwrap();
    assert_eq!(idx.intern(&raw.path(), 4, id(1)).unwrap_err(), PrefixError::PastPath { pos: 4, have: 8, keys: 0 });

    let long = make_path(1, 4, &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]);
    assert_eq!(idx.intern(&long.path(), 8, id(2)).unwrap_err(), PrefixError::NoParent { pos: 8 });
    assert_eq!(idx.intern(&long.path(), 4, id(1)).unwrap(), InternOutcome::Inserted);
    assert_eq!(idx.intern(&long.path(), 12, id(3)).unwrap_err(), PrefixError::NoParent { pos: 12 });
    assert_eq!(idx.len(), 1);
}

#[test]
fn shared_prefix_and_divergence() {
    let mut idx = HashIndex::new();
    let p1 = make_path(1, 4, &[1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 13]);
    let p2 = make_path(1, 4, &[1, 2, 3, 4, 5, 6, 7, 8, 20, 21, 22, 23]);

    assert_eq!(idx.intern(&p1.path(), 4, id(1)).unwrap(), InternOutcome::Inserted);
    assert_eq!(idx.intern(&p1.path(), 8, id(2)).unwrap(), InternOutcome::Inserted);
    assert_eq!(idx.intern(&p1.path(), 12, id(3)).unwrap(), InternOutcome::Inserted);
    assert_eq!(matched(&idx, &p2, 12), vec![(4, id(1)), (8, id(2))]);

    assert_eq!(idx.intern(&p2.path(), 4, id(10)).unwrap(), InternOutcome::Existing(id(1)));
    assert_eq!(idx.intern(&p2.path(), 8, id(11)).unwrap(), InternOutcome::Existing(id(2)));
    assert_eq!(idx.intern(&p2.path(), 12, id(12)).unwrap(), InternOutcome::Inserted);
    assert_eq!(idx.len(), 4);
    assert_eq!(idx.by_key[&p1.keys()[0]].children, 1);
    assert_eq!(idx.by_key[&p1.keys()[1]].children, 2);

    assert_eq!(matched(&idx, &p1, 12), vec![(4, id(1)), (8, id(2)), (12, id(3))]);
    assert_eq!(matched(&idx, &p2, 12), vec![(4, id(1)), (8, id(2)), (12, id(12))]);

    assert_eq!(idx.forget(id(2)).unwrap_err(), PrefixError::NotLeaf(id(2)));
    assert_eq!(idx.forget(id(1)).unwrap_err(), PrefixError::NotLeaf(id(1)));

    idx.forget(id(3)).unwrap();
    assert_eq!(idx.by_key[&p1.keys()[1]].children, 1);
    assert_eq!(idx.forget(id(2)).unwrap_err(), PrefixError::NotLeaf(id(2)));

    idx.forget(id(12)).unwrap();
    assert_eq!(idx.by_key[&p1.keys()[1]].children, 0);
    idx.forget(id(2)).unwrap();
    idx.forget(id(1)).unwrap();
    assert_eq!(idx.len(), 0);
}

#[test]
fn forget_tail_shortens_match_and_unknown() {
    let mut idx = HashIndex::new();
    assert_eq!(idx.forget(id(42)).unwrap_err(), PrefixError::Unknown(id(42)));

    let p = make_path(1, 4, &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]);
    for (k, pos) in [(1, 4), (2, 8), (3, 12)] {
        assert_eq!(idx.intern(&p.path(), pos, id(k)).unwrap(), InternOutcome::Inserted);
    }

    assert_eq!(idx.forget(id(1)).unwrap_err(), PrefixError::NotLeaf(id(1)));
    assert_eq!(idx.forget(id(2)).unwrap_err(), PrefixError::NotLeaf(id(2)));
    let stale = BoundaryId { index: 3, generation: 1 };
    assert_eq!(idx.forget(stale).unwrap_err(), PrefixError::Unknown(stale));

    idx.forget(id(3)).unwrap();
    assert_eq!(idx.forget(id(3)).unwrap_err(), PrefixError::Unknown(id(3)));
    assert_eq!(matched(&idx, &p, 12), vec![(4, id(1)), (8, id(2))]);

    idx.forget(id(2)).unwrap();
    assert_eq!(matched(&idx, &p, 12), vec![(4, id(1))]);

    let reused = BoundaryId { index: 2, generation: 1 };
    assert_eq!(idx.intern(&p.path(), 8, reused).unwrap(), InternOutcome::Inserted);
    assert_eq!(matched(&idx, &p, 12), vec![(4, id(1)), (8, reused)]);
}

#[test]
fn distinct_namespaces_never_match() {
    let mut idx = HashIndex::new();
    let tokens = [1, 2, 3, 4, 5, 6, 7, 8];
    let p1 = make_path(1, 4, &tokens);
    let p2 = make_path(2, 4, &tokens);

    assert_eq!(idx.intern(&p1.path(), 4, id(1)).unwrap(), InternOutcome::Inserted);
    assert_eq!(idx.intern(&p1.path(), 8, id(2)).unwrap(), InternOutcome::Inserted);
    assert!(matched(&idx, &p2, 8).is_empty());
    assert_eq!(idx.intern(&p2.path(), 8, id(4)).unwrap_err(), PrefixError::NoParent { pos: 8 });

    assert_eq!(idx.intern(&p2.path(), 4, id(3)).unwrap(), InternOutcome::Inserted);
    assert_eq!(idx.intern(&p2.path(), 8, id(4)).unwrap(), InternOutcome::Inserted);
    assert_eq!(idx.len(), 4);
    assert_eq!(matched(&idx, &p1, 8), vec![(4, id(1)), (8, id(2))]);
    assert_eq!(matched(&idx, &p2, 8), vec![(4, id(3)), (8, id(4))]);
}

#[test]
fn block_key_hasher_is_deterministic() {
    let mut bytes = [0u8; 32];
    for (i, b) in bytes.iter_mut().enumerate() {
        *b = (i as u8) + 1;
    }
    // the first 8 digest bytes, the same in every process
    let hash = BuildHasherDefault::<BlockKeyHasher>::default().hash_one(BlockKey(bytes));
    assert_eq!(hash, u64::from_le_bytes([1, 2, 3, 4, 5, 6, 7, 8]));
}
