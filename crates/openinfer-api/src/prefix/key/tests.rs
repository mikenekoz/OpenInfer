use super::*;

fn span(start: Pos, end: Pos) -> ExtraSpan {
    ExtraSpan { start, end, modality: 3, atomic: false, digest: [0xaa; 32] }
}

fn path(hash: bool) -> RequestPath {
    RequestPath::new(NamespaceKey([0; 32]), 2, hash)
}

fn hashed(tokens: &[u32], spans: &[ExtraSpan]) -> RequestPath {
    let mut path = path(true);
    path.extend(tokens, spans).unwrap();
    path
}

fn assert_same_contents(actual: &RequestPath, expected: &RequestPath) {
    assert_eq!(actual.tokens(), expected.tokens());
    assert_eq!(actual.spans(), expected.spans());
    assert_eq!(actual.keys(), expected.keys());
}

#[test]
fn version_one_encoding() {
    let inputs = NamespaceInputs { weights: b"w!", cache: b"c", base_block_size: 2, adapters: b"a", salt: b"" };
    let mut bytes = b"openinfer.prefix.ns.v1\0".to_vec();
    bytes.extend_from_slice(b"\x02\0\0\0w!\x01\0\0\0c");
    bytes.extend_from_slice(b"\x02\0\0\0\x01\0\0\0a\0\0\0\0");
    let root: [u8; 32] = Sha256::digest(bytes).into();
    let namespace = NamespaceKey::new(&inputs);
    assert_eq!(namespace.0, root);

    let crossing = ExtraSpan { modality: 8, atomic: true, digest: [0xbb; 32], ..span(1, 3) };
    let mut path = RequestPath::new(namespace, 2, true);
    path.extend(&[0x12345678, 0x090a0b0c, 0, 256], &[span(0, 1), crossing]).unwrap();

    let mut first = b"openinfer.prefix.blk.v1\0".to_vec();
    first.extend_from_slice(&root);
    first.extend_from_slice(&[2, 0, 0, 0, 0x78, 0x56, 0x34, 0x12, 0x0c, 0x0b, 0x0a, 0x09, 2, 0, 0, 0]);
    first.extend_from_slice(&[3, 0, 0, 0, 0, 0, 1, 0, 0, 0]);
    first.extend_from_slice(&[0xaa; 32]);
    let crossing_header = [8, 1, 1, 0, 0, 0, 3, 0, 0, 0];
    first.extend_from_slice(&crossing_header);
    first.extend_from_slice(&[0xbb; 32]);
    let key0 = BlockKey(Sha256::digest(first).into());

    let mut second = b"openinfer.prefix.blk.v1\0".to_vec();
    second.extend_from_slice(&key0.0);
    second.extend_from_slice(&[2, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0]);
    second.extend_from_slice(&crossing_header);
    second.extend_from_slice(&[0xbb; 32]);
    let key1 = BlockKey(Sha256::digest(second).into());
    assert_eq!(path.keys(), &[key0, key1]);
}

#[test]
fn each_namespace_input_separates_keys() {
    let inputs = NamespaceInputs { weights: b"w", cache: b"c", base_block_size: 2, adapters: b"a", salt: b"s" };
    let first_key = |namespace| {
        let mut path = RequestPath::new(namespace, 2, true);
        path.extend(&[0, 1], &[]).unwrap();
        path.keys()[0]
    };
    let root = NamespaceKey::new(&inputs);
    let key = first_key(root);
    for changed in [
        NamespaceInputs { weights: b"W", ..inputs },
        NamespaceInputs { cache: b"C", ..inputs },
        NamespaceInputs { base_block_size: 1, ..inputs },
        NamespaceInputs { adapters: b"A", ..inputs },
        NamespaceInputs { salt: b"S", ..inputs },
    ] {
        let other = NamespaceKey::new(&changed);
        assert_ne!(other, root, "{changed:?}");
        assert_ne!(first_key(other), key, "{changed:?}");
    }
}

#[test]
#[should_panic(expected = "base_block_size must be positive")]
fn zero_block_size_panics() {
    RequestPath::new(NamespaceKey([0; 32]), 0, false);
}

#[test]
fn changing_first_block_changes_second_key() {
    let original = hashed(&[1, 2, 3, 4], &[]);
    let changed = hashed(&[9, 2, 3, 4], &[]);
    assert_ne!(original.keys()[0], changed.keys()[0]);
    assert_ne!(original.keys()[1], changed.keys()[1]);
}

#[test]
fn span_changes_keys_from_first_overlapping_block_onward() {
    let tokens = [0; 8];
    let plain = hashed(&tokens, &[]);
    let with_span = hashed(&tokens, &[span(2, 5)]);
    assert_eq!(plain.keys()[0], with_span.keys()[0]);
    for i in 1..4 {
        assert_ne!(plain.keys()[i], with_span.keys()[i]);
    }
}

#[test]
fn chunking_preserves_keys_and_only_whole_blocks_have_keys() {
    let tokens = [10, 11, 12, 13, 14, 15, 16, 17];
    let spans = [span(0, 3), span(3, 6)];
    let whole = hashed(&tokens, &spans);
    let mut chunked = hashed(&tokens[..3], &spans[..1]);
    assert_eq!(chunked.keys(), &whole.keys()[..1]);
    chunked.extend(&tokens[3..], &spans[1..]).unwrap();
    assert_same_contents(&chunked, &whole);
    assert_eq!(chunked.keys().len(), 4);
}

#[test]
fn hashing_disabled_keeps_tokens_and_spans_only() {
    let mut path = path(false);
    path.extend(&[1, 2, 3, 4], &[span(0, 3)]).unwrap();
    assert_eq!(path.tokens(), &[1, 2, 3, 4]);
    assert_eq!(path.spans(), &[span(0, 3)]);
    assert!(path.keys().is_empty());
}

#[test]
fn invalid_spans_leave_the_path_unchanged() {
    let mut path = hashed(&[0, 1, 2], &[span(1, 3)]);
    let before = path.clone();
    for (start, end) in [(4, 4), (5, 4), (2, 4), (4, 8)] {
        assert_eq!(
            path.extend(&[3, 4, 5, 6], &[span(3, 4), span(start, end)]),
            Err(KeyError::SpanOutside { start, end, from: 3, to: 7 })
        );
        assert_same_contents(&path, &before);
    }
    for (start, end) in [(5, 7), (3, 4)] {
        assert_eq!(
            path.extend(&[3, 4, 5, 6], &[span(4, 6), span(start, end)]),
            Err(KeyError::SpanOrder { start, end, prev_end: 6 })
        );
        assert_same_contents(&path, &before);
    }
}

#[test]
fn token_count_must_fit_in_a_position() {
    assert_eq!(extended_len(Pos::MAX - 1, 1), Ok(Pos::MAX));
    assert_eq!(extended_len(Pos::MAX - 1, 2), Err(KeyError::TooLong { max: u64::from(Pos::MAX) }));
}

#[test]
fn truncate_preserves_whole_blocks_and_whole_spans() {
    let original = hashed(&[0, 1, 2, 3, 4, 5, 6], &[span(2, 5)]);
    let mut path = original.clone();
    path.truncate(8).unwrap();
    assert_same_contents(&path, &original);
    assert_eq!(path.truncate(4), Err(KeyError::TruncateInSpan { len: 4, start: 2, end: 5 }));
    assert_same_contents(&path, &original);

    path.truncate(5).unwrap();
    assert_eq!(path.tokens(), &original.tokens()[..5]);
    assert_eq!(path.spans(), original.spans());
    assert_eq!(path.keys(), &original.keys()[..2]);
    path.truncate(2).unwrap();
    assert_eq!(path.tokens(), &original.tokens()[..2]);
    assert!(path.spans().is_empty());
    assert_eq!(path.keys(), &original.keys()[..1]);
}

#[test]
fn extending_after_truncation_restores_the_original_keys() {
    let tokens = [0, 1, 2, 3, 4, 5];
    let spans = [span(1, 3), span(4, 6)];
    let original = hashed(&tokens, &spans);
    let mut path = original.clone();
    path.truncate(3).unwrap();
    path.extend(&tokens[3..], &spans[1..]).unwrap();
    assert_same_contents(&path, &original);
}
