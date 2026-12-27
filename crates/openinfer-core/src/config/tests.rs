//! Archives: defaults, what the checks reject and where they point.

use serde_json::{json, Value};

use super::*;

/// An op-free model with a state group and a paged group, and only the required engine parameters.
fn archive() -> Value {
    json!({
        "version": 2,
        "model": {
            "entries": [{
                "name": "forward",
                "graph": {
                    "version": 2, "ops": [], "nodes": [], "outputs": {"oi.next_ids": 0},
                    "tensors": [
                        {"id": 0, "kind": "input", "name": "oi.seq_lens", "shape": ["B"], "dtype": "i32"},
                        {"id": 1, "kind": "input", "name": "oi.cache.state.ckpt_slots", "shape": ["T"], "dtype": "i32"},
                        {"id": 2, "kind": "input", "name": "oi.cache.kv.block_table", "shape": ["B", 4], "dtype": "i32"},
                    ],
                },
                "chunkable": true,
                "positions": "append",
                "args": [],
            }],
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
            "scheduler": {"component": "split", "loop_streak": 8},
            "kv": {"component": "kv_manager", "state_units": null, "index": {"component": "hash"},
                   "checkpoints": {"per_request": 2, "spacing": 256}},
            "executor": {"component": "serial", "buckets": null},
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
    a["engine"]["executor"] = json!({"component": "serial", "buckets": [1, 8]});
    a["serve"] = json!({"anything": "the server reads this"});
    let resolved = serde_json::to_value(resolve(&a.to_string()).unwrap().archive).unwrap();
    assert_eq!(
        resolved["engine"]["kv"],
        json!({"component": "kv_manager", "state_units": null, "index": {"component": "none"},
               "checkpoints": {"per_request": 2, "spacing": 4}})
    );
    assert_eq!(resolved["engine"]["executor"]["buckets"], json!([1, 8]));
    assert_eq!(resolved["serve"], a["serve"]);
}

#[test]
fn the_version_is_checked_before_anything_else() {
    let old = resolve(r#"{"version": 1, "model": {"graph": {}}}"#).unwrap_err().to_string();
    assert!(old.starts_with("version: archive version 1 is not supported (expected 2)"), "{old}");
    let future = resolve(r#"{"version": 3, "new_field": 0}"#).unwrap_err().to_string();
    assert!(future.starts_with("version: archive version 3 is not supported (expected 2)"), "{future}");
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
        error_with("/engine/executor", json!({"component": "serial", "buckets": [8, 9]})),
        "engine.executor: bucket 9 is outside 1..=8 (max_rows and max_tokens)"
    );
    assert_eq!(
        error_with("/engine/kv", json!({"component": "kv_manager", "state_units": 0})),
        "engine.kv: state_units must be positive"
    );
}

#[test]
fn the_graph_must_fit_the_engine() {
    let tensor = "/model/entries/0/graph/tensors";
    assert_eq!(
        error_with("/engine/max_seq_len", json!(17)),
        r#"engine.kv: group "kv": 4 blocks of 4 tokens cannot hold 17 tokens"#
    );
    assert_eq!(
        error_with(&format!("{tensor}/1/shape"), json!(["B"])),
        r#"model.entries[0].graph: "oi.cache.state.ckpt_slots" must be i32 with symbolic shape [T]"#
    );
    assert_eq!(
        error_with(&format!("{tensor}/1/name"), json!("oi.positions")),
        r#"engine.kv: the graph has no ckpt_slots for group "state""#
    );
    assert_eq!(
        error_with(&format!("{tensor}/2/name"), json!("oi.positions")),
        r#"engine.kv: the graph has no block table for group "kv""#
    );
    let e = error_with(&format!("{tensor}/2/name"), json!("mine"));
    assert!(e.starts_with("model.entries[0].graph: graph input \"mine\""), "{e}");
    assert!(error_with("/model/cache/version", json!(9)).starts_with("model.cache: "));
    assert!(error_with("/model/manifest/version", json!(9)).starts_with("model.manifest: "));
}

#[test]
fn the_trace_spec_is_checked() {
    let e = error_with("/trace", json!({"path": "t.json", "steps": [0, 0]}));
    assert!(e.starts_with("trace: ") && e.contains("count"), "{e}");
}

#[test]
fn multi_entry_archive_supports_non_sampling_and_reuse_entries() {
    let mut a = archive();
    a["model"]["entries"] = json!([
        {
            "name": "read",
            "graph": {
                "version": 2, "ops": [], "nodes": [], "outputs": {"output": 1},
                "tensors": [
                    {"id": 0, "kind": "input", "name": "oi.cache.kv.block_table", "shape": ["B", 4], "dtype": "i32"},
                    {"id": 1, "kind": "input", "name": "oi.token_ids", "shape": ["T"], "dtype": "i32"},
                ],
            },
            "chunkable": true,
            "positions": "append",
            "args": [],
        },
        {
            "name": "refine",
            "graph": {
                "version": 2, "ops": [], "nodes": [], "outputs": {"oi.next_ids": 0},
                "tensors": [
                    {"id": 0, "kind": "input", "name": "oi.seq_lens", "shape": ["B"], "dtype": "i32"},
                    {"id": 1, "kind": "input", "name": "oi.cache.state.ckpt_slots", "shape": ["T"], "dtype": "i32"},
                    {"id": 2, "kind": "input", "name": "hidden", "shape": ["T", 8], "dtype": "bf16", "default": 0},
                ],
            },
            "chunkable": false,
            "positions": "reuse",
            "args": ["hidden"],
        },
        {
            "name": "advance",
            "graph": {
                "version": 2, "ops": [], "nodes": [], "outputs": {"oi.next_ids": 0},
                "tensors": [
                    {"id": 0, "kind": "input", "name": "oi.seq_lens", "shape": ["B"], "dtype": "i32"},
                ],
            },
            "chunkable": true,
            "positions": "append",
            "args": [],
        },
    ]);
    let resolved = resolve(&a.to_string()).unwrap();
    assert_eq!(resolved.model.entries.len(), 3);
    assert_eq!(resolved.model.graphs().count(), 3);
    assert_eq!(resolved.model.entries[0].name, "read");
    assert!(!resolved.model.entries[0].samples());
    assert!(resolved.model.entries[0].chunkable);
    assert_eq!(resolved.model.entries[0].positions, Positions::Append);
    assert_eq!(resolved.model.entries[1].name, "refine");
    assert!(resolved.model.entries[1].samples());
    assert!(!resolved.model.entries[1].chunkable);
    assert_eq!(resolved.model.entries[1].positions, Positions::Reuse);
    assert_eq!(resolved.model.entries[1].args, ["hidden"]);
    assert_eq!(resolved.model.entries[2].name, "advance");
    assert!(resolved.model.entries[2].samples());

    for (entry, flag) in [(0, "rewrite_kv"), (1, "prefix_cache")] {
        let mut invalid = a.clone();
        invalid["model"]["entries"][entry][flag] = json!(true);
        assert!(resolve(&invalid.to_string()).unwrap_err().to_string().contains(flag));
    }
    let mut invalid = a.clone();
    invalid["model"]["entries"][1]["positions"] = json!("append");
    assert!(resolve(&invalid.to_string()).unwrap_err().to_string().contains("append entry"));
    invalid["model"]["entries"][1]["positions"] = json!("reuse");
    invalid["model"]["entries"][1]["args"] = json!([]);
    assert!(resolve(&invalid.to_string()).unwrap_err().to_string().contains("one intermediate tensor"));
    invalid["model"]["entries"][1]["graph"]["tensors"]
        .as_array_mut()
        .unwrap()
        .push(json!({"id": 3, "kind": "input", "name": "extra", "shape": ["T",8], "dtype":"bf16", "default":0}));
    invalid["model"]["entries"][1]["args"] = json!(["hidden", "extra"]);
    assert!(resolve(&invalid.to_string()).unwrap_err().to_string().contains("one intermediate tensor"));

    for i in [0, 1] {
        let ts = a["model"]["entries"][i]["graph"]["tensors"].as_array_mut().unwrap();
        ts.push(
            json!({"id": ts.len(), "kind": "input", "name": "oi.cache.state.out_slots", "shape": ["B"], "dtype":"i32"}),
        );
    }
    assert!(resolve(&a.to_string()).unwrap_err().to_string().contains("separate groups"));
}

#[test]
fn invalid_entries_are_rejected() {
    assert_eq!(error_with("/model/entries", json!([])), "model.entries: must have at least one entry");
    assert_eq!(error_with("/model/entries/0/name", json!("")), "model.entries[0].name: entry name must not be empty");
    let e = error_with("/model/entries/0/positions", json!("rewind"));
    assert!(e.starts_with("model.entries[0].positions:"), "{e}");

    // duplicate names
    let mut a = archive();
    let entry = a["model"]["entries"][0].clone();
    a["model"]["entries"].as_array_mut().unwrap().push(entry);
    assert_eq!(
        resolve(&a.to_string()).unwrap_err().to_string(),
        r#"model.entries[1].name: duplicate entry name "forward""#
    );

    // no sampling entry
    let mut a = archive();
    a["model"]["entries"][0]["graph"]["outputs"] = json!({"output": 1});
    assert!(resolve(&a.to_string()).unwrap_err().to_string().contains("at least one sampling entry"));

    // non-sampling entry with wrong output name, extra output, wrong shape, or strided view
    let non_sampling = |outputs: Value, extra_tensors: Vec<Value>| {
        let mut a = archive();
        let mut tensors = vec![
            json!({"id": 0, "kind": "input", "name": "oi.token_ids", "shape": ["T"], "dtype": "i32"}),
            json!({"id": 1, "kind": "input", "name": "oi.seq_lens", "shape": ["B"], "dtype": "i32"}),
        ];
        tensors.extend(extra_tensors);
        a["model"]["entries"].as_array_mut().unwrap().insert(
            0,
            json!({
                "name": "read",
                "graph": {"version": 2, "ops": [], "nodes": [], "tensors": tensors, "outputs": outputs},
                "chunkable": true,
                "positions": "append",
                "args": [],
            }),
        );
        resolve(&a.to_string()).unwrap_err().to_string()
    };
    assert!(non_sampling(json!({"h": 0}), vec![]).contains("\"output\""));
    assert!(non_sampling(json!({"output": 0, "extra": 0}), vec![]).contains("only \"output\""));
    assert!(non_sampling(json!({"output": 1}), vec![]).contains("[T, ...]"));
    let strided = non_sampling(
        json!({"output": 3}),
        vec![
            json!({"id": 2, "kind": "input", "name": "x", "shape": ["T", 4], "dtype": "i32", "default": 0}),
            json!({"id": 3, "kind": "view", "of": 2, "offset": 0, "shape": ["T", 2], "strides": [4, 1], "dtype": "i32"}),
        ],
    );
    assert!(strided.contains("strided view"), "{strided}");

    // mismatched sampling capabilities across sampling entries
    let mut a = archive();
    a["model"]["entries"].as_array_mut().unwrap().push(json!({
        "name": "sample",
        "graph": {
            "version": 2, "ops": [], "nodes": [], "outputs": {"oi.next_ids": 2},
            "tensors": [
                {"id": 0, "kind": "input", "name": "oi.sample.temperature", "shape": ["B"], "dtype": "f32"},
                {"id": 1, "kind": "input", "name": "oi.sample.top_p", "shape": ["B"], "dtype": "f32"},
                {"id": 2, "kind": "input", "name": "oi.sample.top_k", "shape": ["B"], "dtype": "i32"},
                {"id": 3, "kind": "input", "name": "oi.sample.min_p", "shape": ["B"], "dtype": "f32"},
                {"id": 4, "kind": "input", "name": "oi.sample.seed", "shape": ["B"], "dtype": "i64"},
            ],
        },
        "chunkable": true,
        "positions": "append",
        "args": [],
    }));
    assert_eq!(
        resolve(&a.to_string()).unwrap_err().to_string(),
        "model.entries[1]: samples in another way than model.entries[0]"
    );

    // conflicting inputs or weights across entries
    let mut a = archive();
    a["model"]["entries"][0]["graph"]["tensors"]
        .as_array_mut()
        .unwrap()
        .push(json!({"id": 3, "kind": "input", "name": "x", "shape": ["T"], "dtype": "i32", "default": 0}));
    a["model"]["entries"].as_array_mut().unwrap().push(json!({
        "name": "other",
        "graph": {
            "version": 2, "ops": [], "nodes": [], "outputs": {"oi.next_ids": 0},
            "tensors": [
                {"id": 0, "kind": "input", "name": "oi.seq_lens", "shape": ["B"], "dtype": "i32"},
                {"id": 1, "kind": "input", "name": "x", "shape": ["T", 2], "dtype": "i32", "default": 0},
            ],
        },
        "chunkable": true,
        "positions": "append",
        "args": [],
    }));
    assert_eq!(
        resolve(&a.to_string()).unwrap_err().to_string(),
        r#"model.entries[1]: input "x" is another one in model.entries[0]"#
    );

    let mut a = archive();
    a["model"]["entries"][0]["graph"]["tensors"]
        .as_array_mut()
        .unwrap()
        .push(json!({"id": 3, "kind": "weight", "name": "w", "shape": [4], "dtype": "f32"}));
    a["model"]["entries"].as_array_mut().unwrap().push(json!({
        "name": "other",
        "graph": {
            "version": 2, "ops": [], "nodes": [], "outputs": {"oi.next_ids": 0},
            "tensors": [
                {"id": 0, "kind": "input", "name": "oi.seq_lens", "shape": ["B"], "dtype": "i32"},
                {"id": 1, "kind": "weight", "name": "w", "shape": [8], "dtype": "f32"},
            ],
        },
        "chunkable": true,
        "positions": "append",
        "args": [],
    }));
    assert_eq!(
        resolve(&a.to_string()).unwrap_err().to_string(),
        r#"model.entries[1]: weight "w" is another one in model.entries[0]"#
    );

    // invalid args
    assert!(error_with("/model/entries/0/args", json!([""])).contains("must not be empty"));
    assert!(error_with("/model/entries/0/args", json!(["oi.token_ids"])).contains("oi."));
    assert!(error_with("/model/entries/0/args", json!(["missing"])).contains("is not an input"));
    let mut a = archive();
    a["model"]["entries"][0]["graph"]["tensors"]
        .as_array_mut()
        .unwrap()
        .push(json!({"id": 3, "kind": "input", "name": "h", "shape": ["B", 4], "dtype": "f32", "default": 0}));
    a["model"]["entries"][0]["args"] = json!(["h"]);
    assert!(resolve(&a.to_string()).unwrap_err().to_string().contains("[T, ...]"));
}

#[test]
fn check_ranks_validates_entry_table_and_comm_order() {
    let table = GroupTable::new(2, [("tp".into(), vec![vec![0, 1]])].into()).unwrap();
    let comm_op = json!({
        "name": "reduce", "source": "x.cu", "inputs": ["i32"], "outputs": ["i32"], "attrs": [], "comm": true
    });
    let two_entry = || {
        let mut a = archive();
        a["model"]["entries"].as_array_mut().unwrap().push(json!({
            "name": "second",
            "graph": {
                "version": 2, "ops": [comm_op],
                "tensors": [
                    {"id": 0, "kind": "input", "name": "oi.seq_lens", "shape": ["B"], "dtype": "i32"},
                    {"id": 1, "kind": "activation", "shape": ["B"], "dtype": "i32"},
                ],
                "nodes": [{"op": 0, "inputs": [0], "outputs": [1], "comm": "tp"}],
                "outputs": {"oi.next_ids": 1},
            },
            "chunkable": false,
            "positions": "append",
            "args": [],
        }));
        a
    };
    let check = |mutate: &dyn Fn(&mut Value)| {
        let r0 = resolve(&two_entry().to_string()).unwrap();
        let mut other = two_entry();
        mutate(&mut other);
        let r1 = resolve(&other.to_string()).unwrap();
        check_ranks(&[&r0, &r1], &table)
    };
    check(&|_| {}).unwrap();
    let err = check(&|a| a["model"]["entries"].as_array_mut().unwrap().truncate(1)).unwrap_err();
    assert!(err.contains("same entries"), "{err}");
    let err = check(&|a| a["model"]["entries"][1]["name"] = json!("renamed")).unwrap_err();
    assert!(err.contains("entry 1"), "{err}");
    let err = check(&|a| a["model"]["entries"][1]["chunkable"] = json!(true)).unwrap_err();
    assert!(err.contains("different metadata"), "{err}");
    let err = check(&|a| a["model"]["entries"][1]["prefix_cache"] = json!(false)).unwrap_err();
    assert!(err.contains("different metadata"), "{err}");
    // rank 1 skips the collective in entry 1
    let err = check(&|a| {
        a["model"]["entries"][1]["graph"]["nodes"] = json!([]);
        a["model"]["entries"][1]["graph"]["tensors"].as_array_mut().unwrap().truncate(1);
        a["model"]["entries"][1]["graph"]["outputs"] = json!({"oi.next_ids": 0});
    })
    .unwrap_err();
    assert!(err.contains("entry \"second\"") && err.contains("wait for each other"), "{err}");
}
