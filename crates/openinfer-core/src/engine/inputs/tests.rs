use super::*;
use crate::device::DeviceArena;
use crate::values::{PoolId, ValueInfo, UNIT};
use openinfer_api::memory::MemTag;
use serde_json::json;

fn inputs(tensors: &[(&str, serde_json::Value, &str, bool)]) -> Vec<ModelInput> {
    let tensors: Vec<_> = tensors
        .iter()
        .enumerate()
        .map(|(id, (name, shape, dtype, last))| {
            let mut t = json!({"kind": "input", "id": id, "name": name, "shape": shape, "dtype": dtype, "default": 9});
            if *last {
                t["after"] = json!("last");
            }
            t
        })
        .collect();
    let graph = json!({"version": 2, "ops": [], "nodes": [], "outputs": {"y": 0}, "tensors": tensors});
    ModelInput::of_graph(&Graph::from_json(&graph.to_string()).unwrap())
}

fn u8s(shape: &[i64], values: &[u8]) -> HostTensor {
    HostTensor { shape: shape.to_vec(), dtype: DType::U8, bytes: values.to_vec() }
}

fn given(inputs: &[ModelInput], prompt: usize, values: &[(&str, HostTensor)]) -> Result<RequestInputs, String> {
    let values = values.iter().map(|(n, t)| (n.to_string(), t.clone().into())).collect();
    RequestInputs::new(inputs, values, prompt, &Values::default())
}

/// What a step of `count` u8 values holds, its copies done (on the CPU backend device memory is
/// host memory).
fn contents(c: InputContent, count: usize) -> Vec<u8> {
    let mut out = match c.base {
        Base::Byte(b) => vec![b; count],
        Base::Bytes(bytes) => bytes,
    };
    assert_eq!(out.len(), count);
    for c in c.copies {
        let from = unsafe { std::slice::from_raw_parts(c.from as *const u8, c.bytes as usize) };
        out[c.to as usize..][..from.len()].copy_from_slice(from);
    }
    out
}

#[test]
fn packs_the_token_axis_wherever_it_is() {
    // two values before the token axis and two after it
    let defs = inputs(&[("x", json!([2, "T", 2]), "u8", true)]);
    #[rustfmt::skip]
    let a = given(&defs, 3, &[("x", u8s(&[2, 3, 2], &[10, 11, 20, 21, 30, 31,  12, 13, 22, 23, 32, 33]))]).unwrap();
    let none = given(&defs, 4, &[]).unwrap();
    // a chunk inside the prompt, one that runs past it, a request without values, one padding row
    let rows = [(0, 1..2, &a), (1, 2..5, &a), (4, 0..1, &none)];
    #[rustfmt::skip]
    assert_eq!(contents(defs[0].pack(0, 6, rows.into_iter()), 24), [
        20, 21,  30, 31, 30, 31, 30, 31,  9, 9,  9, 9,
        22, 23,  32, 33, 32, 33, 32, 33,  9, 9,  9, 9,
    ]);
}

#[test]
fn generated_tokens_get_the_default_unless_the_last_value_repeats() {
    let defs = inputs(&[("x", json!(["T"]), "u8", false), ("last", json!(["T"]), "u8", true)]);
    let a = given(&defs, 2, &[("x", u8s(&[2], &[1, 2])), ("last", u8s(&[2], &[3, 4]))]).unwrap();
    assert_eq!(contents(defs[0].pack(0, 4, [(0, 0..4, &a)].into_iter()), 4), [1, 2, 9, 9]);
    assert_eq!(contents(defs[1].pack(1, 4, [(0, 0..4, &a)].into_iter()), 4), [3, 4, 4, 4]);
    // a decode step, long after the prompt
    assert_eq!(contents(defs[0].pack(0, 1, [(0, 7..8, &a)].into_iter()), 1), [9]);
    assert_eq!(contents(defs[1].pack(1, 1, [(0, 7..8, &a)].into_iter()), 1), [4]);
}

#[test]
fn packs_one_value_per_request_whatever_the_tokens() {
    let defs = inputs(&[("x", json!([2, "B"]), "u8", false)]);
    let (a, b) = (given(&defs, 5, &[("x", u8s(&[2], &[1, 2]))]), given(&defs, 1, &[("x", u8s(&[2], &[3, 4]))]));
    let (a, b) = (a.unwrap(), b.unwrap());
    let rows = [(0, 3..5, &a), (1, 40..41, &b)];
    assert_eq!(contents(defs[0].pack(0, 3, rows.into_iter()), 6), [1, 3, 9, 2, 4, 9]);
}

#[test]
fn refuses_values_that_do_not_fit() {
    let defs = inputs(&[("x", json!([3, "T"]), "u8", false), ("y", json!(["B", 2]), "u8", false)]);
    let bytes = [0; 12];
    for (name, t, want) in [
        ("x", u8s(&[3, 3], &bytes[..9]), "input \"x\" is u8 [3, 4] for 4 prompt tokens, got u8 [3, 3] (9 bytes)"),
        ("x", u8s(&[4, 3], &bytes), "got u8 [4, 3]"),
        ("x", u8s(&[3, 4], &bytes[..11]), "(11 bytes)"),
        ("x", HostTensor { dtype: DType::I8, ..u8s(&[3, 4], &bytes) }, "got i8"),
        ("y", u8s(&[1, 2], &bytes[..2]), "input \"y\" is u8 [2], got u8 [1, 2]"),
        ("z", u8s(&[2], &bytes[..2]), "the model has no input \"z\" (its own inputs: [\"x\", \"y\"])"),
    ] {
        let e = given(&defs, 4, &[(name, t)]).unwrap_err();
        assert!(e.contains(want), "expected {want:?} in: {e}");
    }
    assert!(given(&defs, 4, &[("x", u8s(&[3, 4], &bytes)), ("y", u8s(&[2], &bytes[..2]))]).is_ok());
}

#[test]
fn spans_depend_on_the_values_only() {
    let defs = inputs(&[("x", json!([2, "T"]), "u8", true), ("y", json!(["T"]), "u8", false)]);
    let spans =
        |prompt, values: &[(&str, HostTensor)], tokens| given(&defs, prompt, values).unwrap().spans(&defs, tokens);
    // tokens that hold the default have none, whether it was given or left out
    assert_eq!(spans(4, &[], 0..9), []);
    assert_eq!(spans(2, &[("x", u8s(&[2, 2], &[9; 4])), ("y", u8s(&[2], &[9; 2]))], 0..5), []);

    let short = spans(2, &[("x", u8s(&[2, 2], &[9, 1, 9, 2]))], 0..4);
    assert_eq!(short.iter().map(|s| (s.start, s.end)).collect::<Vec<_>>(), [(1, 2), (2, 3), (3, 4)]);
    // generated tokens that repeat a value look like prompt tokens given it, as in a next turn
    assert_eq!(spans(4, &[("x", u8s(&[2, 4], &[9, 1, 1, 1, 9, 2, 2, 2]))], 0..4), short);
    // and they are the same whether asked for at once or token by token
    assert_eq!(spans(2, &[("x", u8s(&[2, 2], &[9, 1, 9, 2]))], 3..4), short[2..]);

    // which input holds a value, and in which place, matters
    let digest = |values: &[(&str, HostTensor)]| spans(1, values, 0..1)[0].digest;
    let all = [
        digest(&[("x", u8s(&[2, 1], &[1, 9]))]),
        digest(&[("x", u8s(&[2, 1], &[9, 1]))]),
        digest(&[("y", u8s(&[1], &[1]))]),
        digest(&[("x", u8s(&[2, 1], &[1, 9])), ("y", u8s(&[1], &[1]))]),
    ];
    assert_eq!(all.iter().collect::<std::collections::HashSet<_>>().len(), all.len());
}

#[test]
fn values_per_request_set_the_namespace() {
    let defs = inputs(&[("x", json!(["B"]), "u8", false), ("t", json!(["T"]), "u8", false)]);
    let base = NamespaceKey([7; 32]);
    let namespace = |values: &[(&str, HostTensor)]| given(&defs, 1, values).unwrap().namespace(&defs, base);
    assert_eq!(namespace(&[]), base);
    assert_eq!(namespace(&[("x", u8s(&[], &[9])), ("t", u8s(&[1], &[1]))]), base);
    let one = namespace(&[("x", u8s(&[], &[1]))]);
    assert_ne!(one, base);
    assert_ne!(one, namespace(&[("x", u8s(&[], &[2]))]));
    assert!(given(&defs, 1, &[("x", u8s(&[], &[1]))]).unwrap().spans(&defs, 0..1).is_empty());
}

/// A ready value of `rows` rows of two bytes, `[10 * r + 1, 10 * r + 2]`, spread over units.
fn value(store: &mut Values, pool: PoolId, digest: u8, rows: usize) -> ValueId {
    let bytes = 2 * rows as u64;
    let info = ValueInfo { digest: [digest; 32], shape: vec![rows as i64, 2], dtype: DType::U8, bytes };
    let (id, _) = store.open(pool, info);
    assert!(store.allocate(&[id]));
    let mut data = (0..rows).flat_map(|r| [(10 * r + 1) as u8, (10 * r + 2) as u8]);
    for (ptr, len) in store.segments(id, 0..bytes).unwrap() {
        let to = unsafe { std::slice::from_raw_parts_mut(ptr as *mut u8, len as usize) };
        to.iter_mut().for_each(|b| *b = data.next().unwrap());
    }
    store.fill(id);
    id
}

fn store(units: u64) -> (Values, PoolId) {
    let arena = DeviceArena::with_capacity(0, units * UNIT).unwrap();
    let mut store = Values::default();
    let pool = store.add_pool(arena.carve(units * UNIT, MemTag::Encoder).unwrap());
    (store, pool)
}

fn rows(value: ValueId, token: u32, row: u32, len: u32) -> PlacedRows {
    PlacedRows { value, token, row, len }
}

#[test]
fn rows_of_values_go_to_their_tokens() {
    let defs = inputs(&[("x", json!(["T", 2]), "u8", false)]);
    let (mut store, pool) = store(4);
    let (a, b) = (value(&mut store, pool, 1, 3), value(&mut store, pool, 2, 2));
    let with = |rows| RequestInputs::new(&defs, [("x".into(), InputValue::Rows(rows))].into(), 8, &store);
    // tokens 1 and 2 have rows 1 and 2 of a, 5 and 6 have b
    let mut r = with(vec![rows(a, 1, 1, 2), rows(b, 5, 0, 2)]).unwrap();
    assert!(r.resolve(&defs, &mut store));
    let step = |tokens: Range<usize>| {
        let n = tokens.len();
        contents(defs[0].pack(0, n + 1, [(1, tokens, &r)].into_iter()), 2 * (n + 1))
    };
    #[rustfmt::skip]
    assert_eq!(step(0..8), [9, 9,  9, 9, 11, 12, 21, 22, 9, 9, 9, 9, 1, 2, 11, 12, 9, 9]);
    // steps that cut a value, miss them all, and run past the prompt
    assert_eq!(step(2..6), [9, 9, 21, 22, 9, 9, 9, 9, 1, 2]);
    assert_eq!(step(3..5), [9; 6]);
    assert_eq!(step(6..9), [9, 9, 11, 12, 9, 9, 9, 9]);

    // together with another request's array
    let host = given(&defs, 1, &[("x", u8s(&[1, 2], &[7, 8]))]).unwrap();
    let both = defs[0].pack(0, 2, [(0, 0..1, &host), (1, 6..7, &r)].into_iter());
    assert_eq!(contents(both, 4), [7, 8, 11, 12]);
}

#[test]
fn rows_that_cross_units_are_copied_whole() {
    let defs = inputs(&[("x", json!(["T", 2]), "u8", false)]);
    let (mut store, pool) = store(4);
    // leave a hole, so that the value's two units are not neighbours
    let first = value(&mut store, pool, 1, 1);
    let _second = value(&mut store, pool, 2, 1);
    store.release(first).unwrap();
    let n = (UNIT / 2 + 8) as usize;
    let fill = value(&mut store, pool, 3, 1 + (UNIT as usize) / 2 * 2); // evicts `first`
    let unit = UNIT as u32 / 2;
    let mut r =
        RequestInputs::new(&defs, [("x".into(), InputValue::Rows(vec![rows(fill, 0, unit - 2, 4)]))].into(), n, &store)
            .unwrap();
    assert!(r.resolve(&defs, &mut store));
    let want: Vec<u8> = (unit - 2..unit + 2).flat_map(|r| [(10 * r + 1) as u8, (10 * r + 2) as u8]).collect();
    assert_eq!(contents(defs[0].pack(0, 4, [(0, 0..4, &r)].into_iter()), 8), want);
}

#[test]
fn refuses_rows_that_do_not_fit() {
    let defs = inputs(&[
        ("x", json!(["T", 2]), "u8", false),
        ("last", json!(["T", 2]), "u8", true),
        ("mid", json!([2, "T"]), "u8", false),
        ("wide", json!(["T", 3]), "u8", false),
    ]);
    let (mut store, pool) = store(2);
    let v = value(&mut store, pool, 1, 3);
    let gone = ValueId(99);
    for (name, placed, want) in [
        ("last", vec![rows(v, 0, 0, 1)], "needs an array for the whole prompt"),
        ("mid", vec![rows(v, 0, 0, 1)], "first dimension is T"),
        ("wide", vec![rows(v, 0, 0, 1)], "takes rows of u8 [3], the value is u8 [3, 2]"),
        ("x", vec![rows(v, 0, 1, 3)], "rows 1..4 of a value of 3"),
        ("x", vec![rows(v, 4, 0, 2)], "within the 5 prompt tokens; got 4..6"),
        ("x", vec![rows(v, 2, 0, 2), rows(v, 3, 0, 1)], "got 3..4 after 4"),
        ("x", vec![rows(gone, 0, 0, 1)], "does not exist"),
    ] {
        let e = RequestInputs::new(&defs, [(name.into(), InputValue::Rows(placed))].into(), 5, &store).unwrap_err();
        assert!(e.contains(want), "expected {want:?} in: {e}");
    }
}

#[test]
fn spans_of_rows_name_the_value_and_the_row() {
    let defs = inputs(&[("x", json!(["T", 2]), "u8", false)]);
    let (mut store, pool) = store(4);
    let (a, b) = (value(&mut store, pool, 1, 3), value(&mut store, pool, 2, 3));
    let spans = |placed| {
        let r = RequestInputs::new(&defs, [("x".into(), InputValue::Rows(placed))].into(), 9, &store).unwrap();
        r.spans(&defs, 0..9)
    };
    let one = spans(vec![rows(a, 2, 0, 3)]);
    assert_eq!(one.iter().map(|s| s.start).collect::<Vec<_>>(), [2, 3, 4]);
    // the same rows, placed in two parts
    assert_eq!(spans(vec![rows(a, 2, 0, 1), rows(a, 3, 1, 2)]), one);
    let digests = |s: Vec<ExtraSpan>| s.into_iter().map(|s| s.digest).collect::<Vec<_>>();
    assert_eq!(digests(spans(vec![rows(a, 5, 0, 3)])), digests(one.clone()));
    let other = digests(spans(vec![rows(b, 2, 0, 3)]));
    assert!(digests(one).iter().all(|d| !other.contains(d)));
}

#[test]
fn peer_spans_follow_position_and_repeat_the_last_token() {
    let defs = [ModelInput {
        name: "x".into(),
        dtype: DType::I32,
        before: vec![],
        after: vec![],
        per_token: true,
        outer: 1,
        inner: 4,
        default: vec![0; 4],
        repeat_last: true,
    }];
    let peer = |x: &[i32]| {
        let t = HostTensor {
            shape: vec![x.len() as i64],
            dtype: DType::I32,
            bytes: x.iter().flat_map(|v| v.to_le_bytes()).collect(),
        };
        RequestInputs::new(&defs, BTreeMap::from([("x".to_owned(), t.into())]), x.len(), &Values::default())
            .unwrap()
            .summary(&defs)
    };
    let spans = |x: &[i32]| {
        let mut leader = RequestInputs::NONE;
        leader.prompt = x.len();
        leader.group = Some(GroupInputs { request: 10, peers: vec![peer(x)] });
        leader.spans(&[], 0..4).into_iter().map(|s| (s.start, s.digest)).collect::<Vec<_>>()
    };
    let a = spans(&[0, 1, 2]);
    assert_eq!(a, spans(&[0, 1, 2, 2]));
    let b = spans(&[0, 1, 3]);
    assert_eq!(a[0].0, 1);
    assert_eq!(a[0], b[0]);
    assert_ne!(a[1], b[1]);
    assert!(spans(&[0, 0, 0]).is_empty());
}
