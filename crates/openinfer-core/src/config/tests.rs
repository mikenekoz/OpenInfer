//! Archives: defaults, what the checks reject and where they point.

use serde_json::{json, Value};

use super::*;

/// An op-free model with a state group and a paged group, and only the required engine parameters.
fn archive() -> Value {
    json!({
        "version": 1,
        "model": {
            "graph": {
                "version": 2, "ops": [], "nodes": [], "outputs": {"oi.next_ids": 0},
                "tensors": [
                    {"id": 0, "kind": "input", "name": "oi.seq_lens", "shape": ["B"], "dtype": "i32"},
                    {"id": 1, "kind": "input", "name": "oi.cache.state.ckpt_slots", "shape": ["T"], "dtype": "i32"},
                    {"id": 2, "kind": "input", "name": "oi.cache.kv.block_table", "shape": ["B", 4], "dtype": "i32"},
                ],
            },
            "cache": {"version": 1, "base_block_size": 4, "groups": [
                {"name": "state", "kind": "state", "checkpoint_align": 4,
                 "entries": [{"name": "s", "parts": [{"name": "s", "shape": [1], "dtype": "i32"}]}]},
                {"name": "kv", "kind": "paged", "block_size": 4,
                 "entries": [{"name": "k", "parts": [{"name": "k", "shape": [4], "dtype": "i32"}]}]},
            ]},
            "manifest": {"version": 1, "ops": [], "targets": []},
            "checkpoint": "/models/m",
        },
        "engine": {"memory": 65536, "max_seq_len": 16, "max_rows": 8},
    })
}

/// The error of `archive()` with the value at JSON pointer `at` replaced (added if its parent
/// object lacks it).
fn error_with(at: &str, value: Value) -> String {
    let mut a = archive();
    let (parent, key) = at.rsplit_once('/').unwrap();
    match a.pointer_mut(parent).unwrap() {
        Value::Object(o) => drop(o.insert(key.to_owned(), value)),
        Value::Array(v) => v[key.parse::<usize>().unwrap()] = value,
        _ => panic!("{parent} is not a container"),
    }
    resolve(&a.to_string()).unwrap_err().to_string()
}

#[test]
fn defaults_are_filled_in_and_stable() {
    let resolved = serde_json::to_value(resolve(&archive().to_string()).unwrap().archive).unwrap();
    assert_eq!(
        resolved["engine"],
        json!({
            "memory": 65536, "max_seq_len": 16, "max_tokens": 2048, "max_rows": 8,
            "scheduler": {"component": "split", "decode_streak": 8},
            "kv": {"component": "kv_manager", "state_units": null, "index": {"component": "hash"},
                   "checkpoints": {"per_request": 2, "spacing": 256}},
            "executor": {"component": "serial", "decode_buckets": null},
        })
    );
    assert_eq!(resolved["openinfer_version"], env!("CARGO_PKG_VERSION"));
    assert_eq!(resolved["model"], archive()["model"]);
    assert_eq!((&resolved["trace"], &resolved["serve"]), (&Value::Null, &Value::Null));

    let again = serde_json::to_value(resolve(&resolved.to_string()).unwrap().archive).unwrap();
    assert_eq!(again, resolved);
}

#[test]
fn given_parameters_are_kept() {
    let mut a = archive();
    a["engine"]["kv"] =
        json!({"component": "kv_manager", "index": {"component": "none"}, "checkpoints": {"spacing": 4}});
    a["engine"]["executor"] = json!({"component": "serial", "decode_buckets": [1, 8]});
    a["serve"] = json!({"anything": "the server reads this"});
    let resolved = serde_json::to_value(resolve(&a.to_string()).unwrap().archive).unwrap();
    assert_eq!(
        resolved["engine"]["kv"],
        json!({"component": "kv_manager", "state_units": null, "index": {"component": "none"},
               "checkpoints": {"per_request": 2, "spacing": 4}})
    );
    assert_eq!(resolved["engine"]["executor"]["decode_buckets"], json!([1, 8]));
    assert_eq!(resolved["serve"], a["serve"]);
}

#[test]
fn the_version_is_checked_before_anything_else() {
    assert_eq!(
        resolve(r#"{"version": 2, "new_field": 0}"#).unwrap_err().to_string(),
        "version: archive version 2 is not supported (expected 1)"
    );
    assert!(resolve("{}").unwrap_err().to_string().starts_with("version: missing"));
    assert!(resolve("not json").is_err());
}

#[test]
fn component_errors_name_their_path() {
    assert_eq!(
        error_with("/engine/kv", json!({"component": "kv_manager", "index": {"component": "radx"}})),
        r#"engine.kv.index: unknown component "radx" for slot prefix_index; registered: hash, none"#
    );
    let e = error_with("/engine/scheduler", json!({"component": "split", "streak": 1}));
    assert!(e.starts_with("engine.scheduler") && e.contains("unknown field `streak`"), "{e}");
    let e = error_with("/engine/kv", json!({"component": "kv_manager", "checkpoints": {"spacing": "far"}}));
    assert!(e.starts_with("engine.kv.checkpoints.spacing: invalid type"), "{e}");
    let e = error_with("/engine/max_batch", json!(1));
    assert!(e.contains("unknown field `max_batch`"), "{e}");
}

#[test]
fn limits_are_checked() {
    assert_eq!(error_with("/engine/max_seq_len", json!(1)), "engine.max_seq_len: must be at least 2");
    for name in ["memory", "max_tokens", "max_rows"] {
        assert_eq!(error_with(&format!("/engine/{name}"), json!(0)), format!("engine.{name}: must be positive"));
    }
    assert_eq!(
        error_with("/engine/executor", json!({"component": "serial", "decode_buckets": [8, 9]})),
        "engine.executor: decode bucket 9 is outside 1..=8 (max_rows and max_tokens)"
    );
    assert_eq!(
        error_with("/engine/kv", json!({"component": "kv_manager", "state_units": 0})),
        "engine.kv: state_units must be positive"
    );
}

#[test]
fn the_graph_must_fit_the_engine() {
    let tensor = "/model/graph/tensors";
    assert_eq!(
        error_with("/engine/max_seq_len", json!(17)),
        r#"engine.kv: group "kv": 4 blocks of 4 tokens cannot hold 17 tokens"#
    );
    assert_eq!(
        error_with(&format!("{tensor}/1/shape"), json!(["B"])),
        r#"model.graph: "oi.cache.state.ckpt_slots" must be i32 with symbolic shape [T]"#
    );
    assert_eq!(
        error_with(&format!("{tensor}/1/name"), json!("oi.positions")),
        r#"engine.kv: the graph has no ckpt_slots for group "state""#
    );
    assert_eq!(
        error_with(&format!("{tensor}/2/name"), json!("oi.positions")),
        r#"engine.kv: the graph has no block table for group "kv""#
    );
    assert!(error_with(&format!("{tensor}/2/name"), json!("mine")).starts_with("model.graph: graph input \"mine\""));
    assert!(error_with("/model/cache/version", json!(9)).starts_with("model.cache: "));
    assert!(error_with("/model/manifest/version", json!(9)).starts_with("model.manifest: "));
}

#[test]
fn the_trace_spec_is_checked() {
    let e = error_with("/trace", json!({"path": "t.json", "steps": [0, 0]}));
    assert!(e.starts_with("trace: ") && e.contains("count"), "{e}");
}
