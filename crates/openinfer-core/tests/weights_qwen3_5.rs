//! Loading recipes from the real Qwen3.5-4B checkpoint, compared byte for byte with the same
//! transforms done by hand on what the checkpoint holds. Skipped where the checkpoint is absent
//! (`OPENINFER_QWEN3_5_4B`, default `~/models/Qwen3.5-4B`).

use std::path::PathBuf;

use openinfer_api::graph::Graph;
use openinfer_api::weights::WeightManifest;
use openinfer_core::device::{backend, DeviceArena, Stream};
use openinfer_core::weights::{load, Checkpoint, LoadConfig, WeightStore};

fn checkpoint() -> Option<PathBuf> {
    let path = std::env::var("OPENINFER_QWEN3_5_4B")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from(std::env::var("HOME").unwrap_or_default()).join("models/Qwen3.5-4B"));
    path.join("model.safetensors.index.json").is_file().then_some(path)
}

fn download(ptr: u64, bytes: u64) -> Vec<u8> {
    let mut out = vec![0u8; bytes as usize];
    unsafe { backend::memcpy(out.as_mut_ptr() as u64, ptr, bytes).unwrap() };
    out
}

fn bf16_to_f32(b: &[u8]) -> Vec<u8> {
    b.chunks(2).flat_map(|x| f32::from_bits((u16::from_le_bytes([x[0], x[1]]) as u32) << 16).to_le_bytes()).collect()
}

#[test]
fn qwen3_5_recipes_load_exactly() {
    let Some(path) = checkpoint() else {
        eprintln!("skipped: no Qwen3.5-4B checkpoint");
        return;
    };
    let ckpt = Checkpoint::open(&path).unwrap();
    let l0 = "model.language_model.layers.0";
    let l3 = "model.language_model.layers.3";
    let manifest = serde_json::json!({"version": 1, "ops": [
        {"op": "source", "key": "model.language_model.embed_tokens.weight"},
        {"op": "slice", "x": [0, 0], "axis": 0, "start": 0, "end": 1000},
        {"op": "source", "key": format!("{l0}.linear_attn.conv1d.weight")},
        {"op": "reshape", "x": [2, 0], "shape": [8192, 4]},
        {"op": "source", "key": format!("{l0}.linear_attn.dt_bias")},
        {"op": "cast", "x": [4, 0], "to": "f32"},
        {"op": "source", "key": format!("{l3}.mlp.gate_proj.weight")},
        {"op": "source", "key": format!("{l3}.mlp.up_proj.weight")},
        {"op": "concat", "xs": [[6, 0], [7, 0]], "axis": 0},
        {"op": "source", "key": format!("{l3}.self_attn.q_proj.weight")},
        {"op": "reshape", "x": [9, 0], "shape": [16, 2, 256, 2560]},
        {"op": "permute", "x": [10, 0], "axes": [1, 0, 2, 3]},
        {"op": "reshape", "x": [11, 0], "shape": [8192, 2560]},
    ], "targets": [
        {"name": "embed", "shape": [1000, 2560], "dtype": "bf16", "value": [1, 0]},
        {"name": "conv", "shape": [8192, 4], "dtype": "bf16", "value": [3, 0]},
        {"name": "dt_bias", "shape": [32], "dtype": "f32", "value": [5, 0]},
        {"name": "gate_up", "shape": [18432, 2560], "dtype": "bf16", "value": [8, 0]},
        {"name": "q_then_gate", "shape": [8192, 2560], "dtype": "bf16", "value": [12, 0]},
    ]});
    let manifest = WeightManifest::from_json(&manifest.to_string()).unwrap();
    // a graph that only declares the weights
    let tensors: Vec<_> = manifest
        .targets()
        .iter()
        .enumerate()
        .map(|(id, t)| serde_json::json!({"kind": "weight", "id": id, "name": t.name, "shape": t.shape, "dtype": t.dtype.name()}))
        .collect();
    let g = serde_json::json!({"version": 1, "ops": [], "tensors": tensors, "nodes": [], "outputs": {}});
    let graph = Graph::from_json(&g.to_string()).unwrap();

    let arena = DeviceArena::with_capacity(0, 512 << 20).unwrap();
    let store = WeightStore::carve(&arena, &[&graph]).unwrap();
    let stream = Stream::new(0).unwrap();
    let cfg = LoadConfig { chunk_bytes: 4 << 20, slots: 3, budget: 64 << 20 };
    let report = load(&manifest, &ckpt, &store, &stream, &cfg).unwrap();
    assert_eq!(report.unused["model.visual"], 297);

    let got = |name: &str| {
        let e = store.entry(name).unwrap();
        download(store.weight(name).unwrap().ptr(), e.bytes)
    };
    let whole = |key: &str| {
        let e = ckpt.get(key).unwrap();
        ckpt.read_box(key, &e.shape.iter().map(|&d| 0..d).collect::<Vec<_>>()).unwrap()
    };
    let embed = whole("model.language_model.embed_tokens.weight");
    assert_eq!(got("embed"), embed[..1000 * 2560 * 2]);
    assert_eq!(got("conv"), whole(&format!("{l0}.linear_attn.conv1d.weight")));
    assert_eq!(got("dt_bias"), bf16_to_f32(&whole(&format!("{l0}.linear_attn.dt_bias"))));
    let gate_up = [whole(&format!("{l3}.mlp.gate_proj.weight")), whole(&format!("{l3}.mlp.up_proj.weight"))].concat();
    assert_eq!(got("gate_up"), gate_up);
    // q_proj rows are (head, [query, gate], 256); after: all query rows, then all gate rows
    let q = whole(&format!("{l3}.self_attn.q_proj.weight"));
    let row = 2560 * 2;
    let mut want = Vec::with_capacity(q.len());
    for half in 0..2 {
        for head in 0..16 {
            let start = ((head * 2 + half) * 256) * row;
            want.extend_from_slice(&q[start..start + 256 * row]);
        }
    }
    assert_eq!(got("q_then_gate"), want);
    stream.synchronize().unwrap();
}
