use super::*;
use serde_json::{json, Value};

/// A hybrid model in miniature: one full-attention layer, two recurrent layers whose state
/// can be replayed from cached per-token inputs, and a sliding-window layer.
fn hybrid() -> Value {
    json!({
        "version": 1,
        "base_block_size": 16,
        "groups": [
            {"name": "full_kv", "kind": "paged", "block_size": 16, "entries": [
                {"name": "layers.2", "layers": [2], "parts": [
                    {"name": "k", "shape": [16, 4, 256], "dtype": "bf16"},
                    {"name": "v", "shape": [16, 4, 256], "dtype": "bf16"}]}]},
            {"name": "swa_kv", "kind": "paged", "block_size": 32, "coverage": {"sink_and_window": [4, 1024]},
             "entries": [{"name": "layers.3", "parts": [{"name": "kv", "shape": [32, 2, 2, 64], "dtype": "f8e4m3"},
                                                      {"name": "scale", "shape": [32, 2], "dtype": "f32", "align": 16}]}]},
            {"name": "replay", "kind": "paged", "block_size": 16, "entries": [
                {"name": "layers.0", "layers": [0], "parts": [{"name": "x", "shape": [16, 100], "dtype": "bf16"}]},
                {"name": "layers.1", "layers": [1], "parts": [{"name": "x", "shape": [16, 100], "dtype": "bf16"}]}]},
            {"name": "state", "kind": "state", "checkpoint_align": 64,
             "replay": {"from": "replay", "graph": "replay"}, "entries": [
                {"name": "layers.0", "layers": [0], "parts": [
                    {"name": "ssm", "shape": [4, 8, 8], "dtype": "f32"},
                    {"name": "conv", "shape": [3, 100], "dtype": "bf16"}]},
                {"name": "layers.1", "layers": [1], "parts": [
                    {"name": "ssm", "shape": [4, 8, 8], "dtype": "f32"},
                    {"name": "conv", "shape": [3, 100], "dtype": "bf16"}]}]}
        ]
    })
}

fn parse(v: &Value) -> Result<CacheSpec, CacheSpecError> {
    CacheSpec::from_json(&v.to_string())
}

fn err_of(v: &Value) -> String {
    parse(v).unwrap_err().to_string()
}

#[test]
fn valid_spec() {
    let s = parse(&hybrid()).unwrap();
    assert_eq!(s.base_block_size(), 16);
    assert_eq!(s.groups().len(), 4);

    let (id, kv) = s.group("full_kv").unwrap();
    assert_eq!(id, 0);
    assert_eq!(kv.kind, GroupKind::Paged { block_size: 16, coverage: Coverage::AllPast });
    assert_eq!(kv.layout, PoolLayout::LayerPartMajor);
    assert_eq!(kv.entries[0].layers, vec![2]);
    assert_eq!(kv.entries[0].parts[1].align, DEFAULT_ALIGN);
    assert_eq!(kv.unit_bytes(), 2 * 16 * 4 * 256 * 2);

    let (_, swa) = s.group("swa_kv").unwrap();
    assert_eq!(
        swa.kind,
        GroupKind::Paged { block_size: 32, coverage: Coverage::SinkAndWindow { sink: 4, past: 1024 } }
    );
    assert!(swa.entries[0].layers.is_empty());

    let (_, st) = s.group("state").unwrap();
    assert_eq!(
        st.kind,
        GroupKind::State {
            checkpoint_align: 64,
            initial: InitialState::Zero,
            replay: Some(Derivation { from: 2, graph: "replay".into() })
        }
    );
    assert_eq!(st.layout, PoolLayout::UnitMajor);
    assert!(s.group("nope").is_none());
}

#[test]
fn layer_part_major_placement() {
    let s = parse(&hybrid()).unwrap();
    let (_, kv) = s.group("full_kv").unwrap();
    let part = 16 * 4 * 256 * 2;
    let p = kv.place(10).unwrap();
    assert_eq!(p.units, 10);
    assert_eq!(
        p.parts,
        vec![vec![
            PartPlacement { offset: 0, unit_stride: part },
            PartPlacement { offset: 10 * part, unit_stride: part }
        ]]
    );
    assert_eq!(p.bytes, 20 * part);
    assert_eq!(p.parts[0][0].unit_stride_elements(DType::BF16), 16 * 4 * 256);

    // slabs start at their part's alignment: 3 units of 8192 B fp8 data, then the scales (align 16)
    let (_, swa) = s.group("swa_kv").unwrap();
    let p = swa.place(3).unwrap();
    assert_eq!(p.parts[0][1].offset, 3 * 32 * 2 * 2 * 64);
    assert_eq!(p.parts[0][1].unit_stride, 32 * 2 * 4);
    let p = swa.place(1).unwrap();
    assert_eq!(p.parts[0][1].offset, 8192);
}

#[test]
fn unit_major_placement() {
    let s = parse(&hybrid()).unwrap();
    let (_, st) = s.group("state").unwrap();
    // per unit: ssm 1024 B at 0, conv 600 B at 1024, ssm at 1792 (1624 rounded to 256), conv at 2816
    let p = st.place(5).unwrap();
    let stride = 3584; // 3416 rounded to 256
    assert_eq!(
        p.parts,
        vec![
            vec![PartPlacement { offset: 0, unit_stride: stride }, PartPlacement { offset: 1024, unit_stride: stride }],
            vec![
                PartPlacement { offset: 1792, unit_stride: stride },
                PartPlacement { offset: 2816, unit_stride: stride }
            ],
        ]
    );
    assert_eq!(p.bytes, 5 * stride);
    assert_eq!(st.unit_bytes(), 2 * (1024 + 600));
    assert_eq!(p.parts[0][0].unit_stride_elements(DType::F32), stride / 4);
    assert_eq!(p.parts[0][1].unit_stride_elements(DType::BF16), stride / 2);
}

#[test]
fn units_fitting() {
    let s = parse(&hybrid()).unwrap();
    for name in ["full_kv", "swa_kv", "state"] {
        let (_, g) = s.group(name).unwrap();
        for budget in [0, 1, 4095, 100_000, 1 << 30] {
            let n = g.units_fitting(budget);
            assert!(g.place(n).unwrap().bytes <= budget, "{name} {budget}");
            assert!(g.place(n + 1).unwrap().bytes > budget, "{name} {budget}");
        }
    }
    // padding makes the payload bound too optimistic: state units are 3248 B but take 3584
    let (_, st) = s.group("state").unwrap();
    assert_eq!(st.units_fitting(3584 * 3), 3);
    assert_eq!(st.units_fitting(3584 * 3 - 1), 2);
    // far from the payload bound (1 GiB: 330 578 by payload, 299 593 really), still exact
    assert_eq!(st.units_fitting(1 << 30), (1 << 30) / 3584);
    // a 7-dimensional part is the most a kernel can take with the units in front
    let mut v = hybrid();
    v["groups"][0]["entries"][0]["parts"][0]["shape"] = json!([1, 1, 1, 1, 16, 4, 256]);
    assert!(parse(&v).is_ok());
}

#[test]
fn packed_parts() {
    let mut v = hybrid();
    v["groups"][0]["entries"][0]["parts"][0] = json!({"name": "k", "shape": [16, 4, 256], "dtype": "f4e2m1"});
    let s = parse(&v).unwrap();
    let (_, kv) = s.group("full_kv").unwrap();
    assert_eq!(kv.entries[0].parts[0].bytes(), 16 * 4 * 256 / 2);

    v["groups"][0]["entries"][0]["parts"][0] = json!({"name": "k", "shape": [3], "dtype": "i4"});
    assert!(err_of(&v).contains("not a whole number of bytes"));
}

#[test]
fn rejects_bad_specs() {
    type Case = (fn(&mut Value), &'static str);
    let cases: Vec<Case> = vec![
        (|v| v["version"] = json!(2), "version 2 is not supported"),
        (|v| v["base_block_size"] = json!(0), "base_block_size must be positive"),
        (|v| v["groups"][1]["name"] = json!("full_kv"), "used twice"),
        (|v| v["groups"][0]["block_size"] = json!(24), "block_size 24 is not a positive multiple"),
        (|v| v["groups"][3]["checkpoint_align"] = json!(8), "checkpoint_align 8"),
        (|v| v["groups"][1]["coverage"] = json!({"window": 0}), "at least one past token"),
        (|v| v["groups"][3]["replay"]["from"] = json!("missing"), "does not exist"),
        (|v| v["groups"][3]["replay"]["from"] = json!("state"), "which is not paged"),
        (|v| v["groups"][3]["replay"]["graph"] = json!(""), "replay graph name is empty"),
        (|v| v["groups"][0]["entries"] = json!([]), "has no entries"),
        (|v| v["groups"][2]["entries"][1]["name"] = json!("layers.0"), "used twice"),
        (|v| v["groups"][0]["entries"][0]["parts"] = json!([]), "has no parts"),
        (|v| v["groups"][0]["entries"][0]["parts"][1]["name"] = json!("k"), "used twice"),
        (|v| v["groups"][0]["entries"][0]["parts"][0]["dtype"] = json!("f13"), "unknown data type"),
        (|v| v["groups"][0]["entries"][0]["parts"][0]["shape"] = json!([16, 0]), "positive dimensions"),
        (|v| v["groups"][0]["entries"][0]["parts"][0]["shape"] = json!([]), "positive dimensions"),
        (|v| v["groups"][0]["entries"][0]["parts"][0]["shape"] = json!([1, 1, 1, 1, 1, 16, 4, 256]), "at most 7"),
        (|v| v["groups"][0]["entries"][0]["parts"][0]["align"] = json!(48), "power of two"),
        (|v| v["groups"][0]["entries"][0]["parts"][0]["align"] = json!(1), "power of two of at least 2"),
        (|v| v["groups"][0]["entries"][0]["parts"][0]["shape"] = json!([1i64 << 40, 1i64 << 40]), "too large"),
        (|v| v["groups"][0]["kind"] = json!("ring"), "invalid cache spec JSON"),
        (|v| v["groups"][0]["checkpoint_align"] = json!(64), "invalid cache spec JSON"),
        (|v| v["groups"][3]["coverage"] = json!("all_past"), "invalid cache spec JSON"),
        (|v| v["groups"][0]["entries"][0]["parts"][0]["offset"] = json!(0), "invalid cache spec JSON"),
    ];
    for (edit, want) in cases {
        let mut v = hybrid();
        edit(&mut v);
        let got = err_of(&v);
        assert!(got.contains(want), "expected {want:?}, got {got:?}");
    }
}

#[test]
fn empty_spec_is_valid() {
    // a model without caches (e.g. an embedding model)
    let s = parse(&json!({"version": 1, "base_block_size": 16, "groups": []})).unwrap();
    assert!(s.groups().is_empty());
}
