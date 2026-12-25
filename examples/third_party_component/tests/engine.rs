//! The component, selected by name in an archive, runs in a real engine. The model is op-free
//! (it "samples" the sequence length), so no compiler or checkpoint weights are needed.

use std::path::Path;

// nothing else here uses the crate: without this line it is not linked and not registered
use my_index as _;

use openinfer_api::registry::Registry;
use openinfer_core::config::resolve;
use openinfer_core::engine::{build_engine, NewRequest, Sampling};
use serde_json::{json, Value};

fn archive(checkpoint: &Path, index: Value) -> String {
    json!({
        "version": 1,
        "model": {
            "graph": {
                "version": 2, "ops": [], "nodes": [], "outputs": {"oi.next_ids": 0},
                "tensors": [
                    {"id": 0, "kind": "input", "name": "oi.seq_lens", "shape": ["B"], "dtype": "i32"},
                    {"id": 1, "kind": "input", "name": "oi.cache.kv.block_table", "shape": ["B", 8], "dtype": "i32"},
                ],
            },
            "cache": {"version": 1, "base_block_size": 4, "groups": [
                {"name": "kv", "kind": "paged", "block_size": 4,
                 "entries": [{"name": "k", "parts": [{"name": "k", "shape": [4], "dtype": "i32"}]}]},
            ]},
            "manifest": {"version": 1, "ops": [], "targets": []},
            "checkpoint": checkpoint,
        },
        "engine": {"memory": 65536, "max_seq_len": 32, "max_tokens": 32, "max_rows": 1,
                   "kv": {"component": "kv_manager", "index": index},
                   "executor": {"component": "serial", "decode_buckets": []}},
    })
    .to_string()
}

/// Serve the same 14-token prompt twice; the tokens the second one took from the cache.
fn cached_tokens(name: &str, index: Value) -> u32 {
    let dir = std::env::temp_dir().join(format!("openinfer-my-index-{}-{name}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("config.json"), r#"{"vocab_size": 64}"#).unwrap();
    let mut empty = 2u64.to_le_bytes().to_vec();
    empty.extend(b"{}");
    std::fs::write(dir.join("model.safetensors"), empty).unwrap();

    let (mut engine, _) = build_engine(resolve(&archive(&dir, index)).unwrap(), 0, None).unwrap();
    let mut cached = 0;
    for now in 1..=2 {
        let request = NewRequest {
            prompt: (0..14).collect(),
            max_new_tokens: 1,
            stop_tokens: Vec::new(),
            priority: 0,
            sampling: Sampling::default(),
            inputs: Default::default(),
            trace_id: None,
        };
        engine.submit(request, now).unwrap();
        let outputs = engine.step(now).unwrap();
        assert_eq!(outputs.iter().filter_map(|o| o.token).collect::<Vec<_>>(), [14]);
        cached = outputs.iter().find_map(|o| o.cached_tokens).unwrap();
    }
    std::fs::remove_dir_all(&dir).unwrap();
    cached
}

#[test]
fn it_is_registered_by_linking_the_crate() {
    let components = Registry::global().unwrap().components();
    let info = components.iter().find(|c| c.name == "hash_min").expect("registered");
    assert_eq!((info.slot, info.krate, &info.defaults), ("prefix_index", "my-index", &None));
}

#[test]
fn an_archive_selects_it_by_name() {
    assert_eq!(cached_tokens("hash", json!({"component": "hash"})), 12);
    assert_eq!(cached_tokens("low", json!({"component": "hash_min", "min_tokens": 12})), 12);
    assert_eq!(cached_tokens("high", json!({"component": "hash_min", "min_tokens": 13})), 0);
}

#[test]
fn its_checks_run_before_the_engine_is_built() {
    let e = resolve(&archive(Path::new("/none"), json!({"component": "hash_min", "min_tokens": 32}))).unwrap_err();
    assert_eq!(e.to_string(), "engine.kv.index: min_tokens 32 never matches with max_seq_len 32");
    let e = resolve(&archive(Path::new("/none"), json!({"component": "hash_min"}))).unwrap_err();
    assert!(e.to_string().starts_with("engine.kv.index: missing field `min_tokens`"), "{e}");
}
