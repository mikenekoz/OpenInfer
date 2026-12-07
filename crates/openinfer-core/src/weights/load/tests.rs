use std::path::PathBuf;

use openinfer_api::graph::Graph;
use serde_json::json;

use super::*;
use crate::device::DeviceArena;

/// A safetensors file with f32 tensors `(name, shape, values)`, in a fresh temp directory.
fn checkpoint(tensors: &[(&str, Vec<i64>, Vec<f32>)]) -> (PathBuf, Checkpoint) {
    let raw: Vec<_> = tensors
        .iter()
        .map(|(n, s, v)| (*n, "F32", s.clone(), v.iter().flat_map(|x| x.to_le_bytes()).collect()))
        .collect();
    checkpoint_raw(&raw)
}

/// A safetensors file with tensors `(name, dtype, shape, bytes)`.
fn checkpoint_raw(tensors: &[(&str, &str, Vec<i64>, Vec<u8>)]) -> (PathBuf, Checkpoint) {
    let dir = std::env::temp_dir().join(format!("oi-load-{}-{:?}", std::process::id(), std::thread::current().id()));
    std::fs::create_dir_all(&dir).unwrap();
    let (mut header, mut data) = (serde_json::Map::new(), Vec::<u8>::new());
    for (name, dtype, shape, bytes) in tensors {
        let begin = data.len();
        data.extend(bytes);
        header.insert(name.to_string(), json!({"dtype": dtype, "shape": shape, "data_offsets": [begin, data.len()]}));
    }
    let header = serde_json::Value::Object(header).to_string();
    let mut file = (header.len() as u64).to_le_bytes().to_vec();
    file.extend(header.as_bytes());
    file.extend(data);
    let path = dir.join("model.safetensors");
    std::fs::write(&path, file).unwrap();
    let ckpt = Checkpoint::open(&path).unwrap();
    (dir, ckpt)
}

/// A graph that only declares weights `(name, shape, dtype)`.
fn graph(weights: &[(&str, Vec<i64>, &str)]) -> Graph {
    let tensors: Vec<_> = weights
        .iter()
        .enumerate()
        .map(|(id, (n, s, d))| json!({"kind": "weight", "id": id, "name": n, "shape": s, "dtype": d}))
        .collect();
    Graph::from_json(&json!({"version": 1, "ops": [], "tensors": tensors, "nodes": [], "outputs": {}}).to_string())
        .unwrap()
}

fn download(store: &WeightStore, name: &str) -> Vec<u8> {
    let e = store.entry(name).unwrap();
    let mut out = vec![0u8; e.bytes as usize];
    unsafe { backend::memcpy(out.as_mut_ptr() as u64, store.weight(name).unwrap().ptr(), e.bytes).unwrap() };
    out
}

fn f32s(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn manifest() -> WeightManifest {
    let m = json!({"version": 1, "ops": [
        {"op": "source", "key": "a"},
        {"op": "source", "key": "b"},
        {"op": "slice", "x": [0, 0], "axis": 0, "start": 1, "end": 4},
        {"op": "concat", "xs": [[2, 0], [1, 0]], "axis": 0},
        {"op": "cast", "x": [1, 0], "to": "bf16"},
    ], "targets": [
        {"name": "joined", "shape": [5, 16], "dtype": "f32", "value": [3, 0]},
        {"name": "half", "shape": [2, 16], "dtype": "bf16", "value": [4, 0]},
    ]});
    WeightManifest::from_json(&m.to_string()).unwrap()
}

#[test]
fn loads_in_chunks_through_few_buffers() {
    let a: Vec<f32> = (0..64).map(|i| i as f32).collect(); // [4, 16]
    let b: Vec<f32> = (0..32).map(|i| -(i as f32)).collect(); // [2, 16]
    let (_dir, ckpt) =
        checkpoint(&[("a", vec![4, 16], a.clone()), ("b", vec![2, 16], b.clone()), ("c", vec![1], vec![0.0])]);
    let g = graph(&[("joined", vec![5, 16], "f32"), ("half", vec![2, 16], "bf16")]);
    let arena = DeviceArena::with_capacity(0, 1 << 20).unwrap();
    let store = WeightStore::carve(&arena, &[&g]).unwrap();
    let stream = Stream::new(0).unwrap();
    // 48-byte buffers: a 64-byte f32 row is copied in two pieces; two buffers are reused over and over
    let cfg = LoadConfig { chunk_bytes: 48, slots: 2, budget: 1 << 10 };
    let report = load(&manifest(), &ckpt, &store, &stream, &cfg).unwrap();
    assert_eq!(report.bytes, 5 * 64 + 2 * 32);
    assert_eq!(report.unused, [("c".to_string(), 1)].into_iter().collect());
    assert_eq!(download(&store, "joined"), f32s(&[&a[16..64], &b[..]].concat()));
    let half: Vec<u8> = b.iter().flat_map(|&x| half::bf16::from_f32(x).to_le_bytes()).collect();
    assert_eq!(download(&store, "half"), half);
}

#[test]
fn recipes_and_graphs_must_agree() {
    let (_dir, ckpt) = checkpoint(&[("a", vec![4, 16], vec![0.0; 64]), ("b", vec![2, 16], vec![0.0; 32])]);
    let arena = DeviceArena::with_capacity(0, 1 << 20).unwrap();
    let stream = Stream::new(0).unwrap();
    let run = |weights: &[(&str, Vec<i64>, &str)]| {
        let store = WeightStore::carve(&arena, &[&graph(weights)]).unwrap();
        load(&manifest(), &ckpt, &store, &stream, &LoadConfig::default()).unwrap_err().to_string()
    };
    let e = run(&[("joined", vec![5, 16], "f32")]);
    assert!(e.contains("\"half\": the manifest makes it but no graph uses it"), "{e}");
    let e = run(&[("joined", vec![5, 16], "f32"), ("half", vec![2, 16], "f32")]);
    assert!(e.contains("the manifest makes bf16 [2, 16], the graphs use f32 [2, 16]"), "{e}");
    let e = run(&[("joined", vec![5, 16], "f32"), ("half", vec![2, 16], "bf16"), ("extra", vec![3], "f32")]);
    assert!(e.contains("\"extra\": no recipe in the weight manifest"), "{e}");
}

fn sources(targets: &[(&str, Vec<i64>, &str)]) -> WeightManifest {
    let ops: Vec<_> = targets.iter().map(|(n, ..)| json!({"op": "source", "key": n})).collect();
    let targets: Vec<_> = targets
        .iter()
        .enumerate()
        .map(|(i, (n, s, d))| json!({"name": n, "shape": s, "dtype": d, "value": [i, 0]}))
        .collect();
    WeightManifest::from_json(&json!({"version": 1, "ops": ops, "targets": targets}).to_string()).unwrap()
}

#[test]
fn packed_rows_of_an_odd_length_land_where_they_belong() {
    // 5 rows of 3 four-bit elements: 12 bits a row, so a chunk is an even number of rows and
    // starts on a whole byte; the last row ends mid-byte
    let q: Vec<u8> = (0x10..0x18).collect();
    let (_dir, ckpt) = checkpoint_raw(&[("q", "I4", vec![5, 3], q.clone())]);
    let weights = [("q", vec![5, 3], "i4")];
    let arena = DeviceArena::with_capacity(0, 1 << 20).unwrap();
    let store = WeightStore::carve(&arena, &[&graph(&weights)]).unwrap();
    let stream = Stream::new(0).unwrap();
    for chunk_bytes in [1, 2, 3, 5, 64] {
        let cfg = LoadConfig { chunk_bytes, slots: 2, budget: 1 << 10 };
        let report = load(&sources(&weights), &ckpt, &store, &stream, &cfg).unwrap();
        assert_eq!(report.bytes, 8, "chunk_bytes {chunk_bytes}");
        assert_eq!(download(&store, "q"), q, "chunk_bytes {chunk_bytes}");
    }
}

#[test]
fn empty_and_scalar_weights() {
    let (_dir, ckpt) =
        checkpoint_raw(&[("e", "F32", vec![0, 4], vec![]), ("s", "F32", vec![], 2.5f32.to_le_bytes().to_vec())]);
    let weights = [("e", vec![0, 4], "f32"), ("s", vec![], "f32")];
    let arena = DeviceArena::with_capacity(0, 1 << 20).unwrap();
    let store = WeightStore::carve(&arena, &[&graph(&weights)]).unwrap();
    let stream = Stream::new(0).unwrap();
    let report = load(&sources(&weights), &ckpt, &store, &stream, &LoadConfig::default()).unwrap();
    assert_eq!(report.bytes, 4);
    assert_eq!(download(&store, "s"), 2.5f32.to_le_bytes());
    // only empty weights: the store has no memory at all
    let only = [("e", vec![0, 4], "f32")];
    let store = WeightStore::carve(&arena, &[&graph(&only)]).unwrap();
    assert!(store.region().is_none() && store.weight("e").is_none());
    assert_eq!(load(&sources(&only), &ckpt, &store, &stream, &LoadConfig::default()).unwrap().bytes, 0);
}

#[test]
fn bad_configs_and_unsupported_sources_fail_before_reading() {
    let (_dir, ckpt) = checkpoint_raw(&[("a", "F32", vec![2], vec![0; 8]), ("x", "FP6", vec![4], vec![0; 3])]);
    let arena = DeviceArena::with_capacity(0, 1 << 20).unwrap();
    let stream = Stream::new(0).unwrap();
    let weights = [("a", vec![2], "f32")];
    let store = WeightStore::carve(&arena, &[&graph(&weights)]).unwrap();
    for cfg in
        [LoadConfig { chunk_bytes: 0, ..LoadConfig::default() }, LoadConfig { slots: 0, ..LoadConfig::default() }]
    {
        let e = load(&sources(&weights), &ckpt, &store, &stream, &cfg).unwrap_err().to_string();
        assert!(e.contains("must be positive"), "{e}");
    }
    // the unsupported tensor is counted as unused when no recipe reads it ...
    let report = load(&sources(&weights), &ckpt, &store, &stream, &LoadConfig::default()).unwrap();
    assert_eq!(report.unused, [("x".to_string(), 1)].into_iter().collect());
    // ... and named with its dtype when one does
    let m = json!({"version": 1, "ops": [{"op": "source", "key": "x"}],
        "targets": [{"name": "a", "shape": [2], "dtype": "f32", "value": [0, 0]}]});
    let e = load(&WeightManifest::from_json(&m.to_string()).unwrap(), &ckpt, &store, &stream, &LoadConfig::default())
        .unwrap_err()
        .to_string();
    assert!(e.contains("\"x\"") && e.contains("FP6"), "{e}");
}

#[test]
fn negative_dimensions_are_refused() {
    // the graph format takes any integer: the store refuses it before computing a size
    let g = graph(&[("w", vec![-2, 4], "f32")]);
    let e = WeightStore::plan(&[&g]).unwrap_err().to_string();
    assert!(e.contains("negative"), "{e}");
}

#[test]
fn scalars_go_through_small_buffers_in_pieces() {
    let (_dir, ckpt) = checkpoint_raw(&[
        ("f", "F32", vec![], 2.5f32.to_le_bytes().to_vec()),
        ("i", "I64", vec![], (-7i64).to_le_bytes().to_vec()),
        ("m", "F32", vec![3, 2], f32s(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0])),
    ]);
    let weights = [("f", vec![], "f32"), ("i", vec![], "i64"), ("m", vec![3, 2], "f32")];
    let arena = DeviceArena::with_capacity(0, 1 << 20).unwrap();
    let store = WeightStore::carve(&arena, &[&graph(&weights)]).unwrap();
    let stream = Stream::new(0).unwrap();
    // buffers smaller than a scalar
    for (chunk_bytes, slots) in [(1, 2), (3, 1), (5, 2)] {
        let cfg = LoadConfig { chunk_bytes, slots, budget: 1 << 10 };
        load(&sources(&weights), &ckpt, &store, &stream, &cfg).unwrap();
        assert_eq!(download(&store, "f"), 2.5f32.to_le_bytes());
        assert_eq!(download(&store, "i"), (-7i64).to_le_bytes());
        assert_eq!(download(&store, "m"), f32s(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]));
    }
}

#[test]
fn packed_permutes_load_in_any_chunk() {
    // [2, 4, 2] four-bit, permuted to [4, 2, 2]: rows of 2 elements move, one byte each
    let q: Vec<u8> = (0x10..0x18).collect();
    let (_dir, ckpt) = checkpoint_raw(&[("q", "U4", vec![2, 4, 2], q.clone())]);
    let m = json!({"version": 1, "ops": [
        {"op": "source", "key": "q"}, {"op": "permute", "x": [0, 0], "axes": [1, 0, 2]},
    ], "targets": [{"name": "p", "shape": [4, 2, 2], "dtype": "u4", "value": [1, 0]}]});
    let m = WeightManifest::from_json(&m.to_string()).unwrap();
    let arena = DeviceArena::with_capacity(0, 1 << 20).unwrap();
    let store = WeightStore::carve(&arena, &[&graph(&[("p", vec![4, 2, 2], "u4")])]).unwrap();
    let stream = Stream::new(0).unwrap();
    let want = [q[0], q[4], q[1], q[5], q[2], q[6], q[3], q[7]];
    for chunk_bytes in [1, 2, 3, 64] {
        let cfg = LoadConfig { chunk_bytes, slots: 2, budget: 1 << 10 };
        load(&m, &ckpt, &store, &stream, &cfg).unwrap();
        assert_eq!(download(&store, "p"), want, "chunk_bytes {chunk_bytes}");
    }
}
