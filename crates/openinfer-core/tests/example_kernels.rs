//! The example Qwen3.5 ops (examples/qwen3_5/kernel/*.cu) on a real GPU: compiled with nvcc by
//! the framework, loaded, launched, and compared with CPU references in f32, f16 and bf16.
#![cfg(feature = "cuda")]

use std::path::PathBuf;
use std::sync::Arc;

use half::{bf16, f16};
use openinfer_api::dtype::DType;
use openinfer_api::memory::MemTag;
use openinfer_api::ops::{AttrScalar, AttrSchema, AttrType, AttrValue, TensorDesc};
use openinfer_core::device::{backend, DeviceArena, HostArena};
use openinfer_core::ops::{Compiler, OpRegistry};

mod common;

use common::gpu::{assert_close, no_attrs, values, Float, Gpu, KERNELS};

fn check_all<T: Float>(gpu: &mut Gpu) {
    let dt = T::DTYPE;
    let name = |op: &str| format!("{op}_{dt}");

    // rmsnorm with the zero-centered weight offset
    {
        let schema = AttrSchema::new([
            ("eps", AttrType::Scalar(AttrScalar::F32)),
            ("weight_offset_one", AttrType::Scalar(AttrScalar::I32)),
        ])
        .unwrap();
        let op = gpu.op("rmsnorm.cu", &name("rmsnorm"), &[dt, dt], &[dt], schema);
        let (rows, h) = (7usize, 2560usize);
        let (x, w) = (values::<T>(rows * h, 1), values::<T>(h, 2));
        let (_dx, tx) = gpu.upload::<T>(&x, &[rows as i64, h as i64]);
        let (_dw, tw) = gpu.upload::<T>(&w, &[h as i64]);
        let (dy, ty) = gpu.empty(&[rows as i64, h as i64], dt);
        gpu.run(&op, [("eps", AttrValue::from(1e-6)), ("weight_offset_one", 1.into())], &[tx, tw], &[ty]);
        let mut want = vec![0f32; rows * h];
        for r in 0..rows {
            let xr = &x[r * h..(r + 1) * h];
            let ms = xr.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / h as f64;
            let inv = 1.0 / (ms as f32 + 1e-6).sqrt();
            for i in 0..h {
                want[r * h + i] = xr[i] * inv * (w[i] + 1.0);
            }
        }
        assert_close("rmsnorm", &gpu.download::<T>(&dy, rows * h), &want);
    }

    // add
    {
        let op = gpu.op("add.cu", &name("add"), &[dt, dt], &[dt], AttrSchema::empty());
        let n = 100_003usize;
        let (a, b) = (values::<T>(n, 3), values::<T>(n, 4));
        let (_da, ta) = gpu.upload::<T>(&a, &[n as i64]);
        let (_db, tb) = gpu.upload::<T>(&b, &[n as i64]);
        let (dc, tc) = gpu.empty(&[n as i64], dt);
        gpu.run(&op, no_attrs(), &[ta, tb], &[tc]);
        let want: Vec<f32> = a.iter().zip(&b).map(|(x, y)| x + y).collect();
        assert_close("add", &gpu.download::<T>(&dc, n), &want);

        // in place: the output is the first input's memory (declared inplace={0: 0})
        let (da2, ta2) = gpu.upload::<T>(&a, &[n as i64]);
        gpu.run(&op, no_attrs(), &[ta2, tb], &[ta2]);
        assert_close("add in place", &gpu.download::<T>(&da2, n), &want);
    }

    // silu_mul: [rows, 2i] -> [rows, i]
    {
        let op = gpu.op("silu_mul.cu", &name("silu_mul"), &[dt], &[dt], AttrSchema::empty());
        let (rows, inter) = (5usize, 9216usize);
        let gu = values::<T>(rows * 2 * inter, 5);
        let (_dg, tg) = gpu.upload::<T>(&gu, &[rows as i64, 2 * inter as i64]);
        let (dy, ty) = gpu.empty(&[rows as i64, inter as i64], dt);
        gpu.run(&op, no_attrs(), &[tg], &[ty]);
        let mut want = vec![0f32; rows * inter];
        for r in 0..rows {
            for c in 0..inter {
                let (g, u) = (gu[r * 2 * inter + c], gu[r * 2 * inter + inter + c]);
                want[r * inter + c] = g / (1.0 + (-g).exp()) * u;
            }
        }
        assert_close("silu_mul", &gpu.download::<T>(&dy, rows * inter), &want);
    }

    // embedding
    {
        let op = gpu.op("embedding.cu", &name("embedding"), &[DType::I32, dt], &[dt], AttrSchema::empty());
        let (vocab, h) = (1000usize, 2560usize);
        let ids: [i32; 5] = [0, 999, 17, 17, 500];
        let table = values::<T>(vocab * h, 6);
        let id_bytes: Vec<u8> = ids.iter().flat_map(|i| i.to_ne_bytes()).collect();
        let (_di, ti) = gpu.upload_bytes(&id_bytes, &[ids.len() as i64], DType::I32);
        let (_dt, tt) = gpu.upload::<T>(&table, &[vocab as i64, h as i64]);
        let (dy, ty) = gpu.empty(&[ids.len() as i64, h as i64], dt);
        gpu.run(&op, no_attrs(), &[ti, tt], &[ty]);
        let want: Vec<f32> = ids.iter().flat_map(|&i| table[i as usize * h..(i as usize + 1) * h].to_vec()).collect();
        assert_close("embedding", &gpu.download::<T>(&dy, ids.len() * h), &want);
    }

    // argmax: first, last and tied maxima
    {
        let op = gpu.op("argmax.cu", &name("argmax"), &[dt], &[DType::I32], AttrSchema::empty());
        let (n, vocab) = (4usize, 248_320usize);
        let mut logits = values::<T>(n * vocab, 7);
        logits[vocab - 1] = 100.0; // row 0: last
        logits[vocab] = 100.0; // row 1: first
        logits[2 * vocab + 5] = 100.0; // row 2: tie, the smaller index wins
        logits[2 * vocab + 6] = 100.0;
        let (_dl, tl) = gpu.upload::<T>(&logits, &[n as i64, vocab as i64]);
        let (di, ti) = gpu.empty(&[n as i64], DType::I32);
        gpu.run(&op, no_attrs(), &[tl], &[ti]);
        let got = gpu.download::<i32>(&di, n);
        for r in 0..n {
            let row = &logits[r * vocab..(r + 1) * vocab];
            let best = (0..vocab).fold(0, |b, i| if row[i] > row[b] { i } else { b });
            assert_eq!(got[r] as usize, best, "argmax ({dt}) row {r}");
        }
    }
}

#[test]
fn example_ops_match_references() {
    let mut gpu = Gpu::new();
    check_all::<f32>(&mut gpu);
    check_all::<f16>(&mut gpu);
    check_all::<bf16>(&mut gpu);
}

#[test]
fn compiled_ops_are_cached() {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("op-cache-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let compiler = Compiler::detect().unwrap().with_cache_dir(dir.clone());
    let src = PathBuf::from(format!("{KERNELS}/add.cu"));
    let lib = compiler.compile(&src, &[]).unwrap();
    let mtime = std::fs::metadata(&lib).unwrap().modified().unwrap();
    assert_eq!(compiler.compile(&src, &[]).unwrap(), lib);
    assert_eq!(std::fs::metadata(&lib).unwrap().modified().unwrap(), mtime);
    // a different file gets its own library
    assert_ne!(compiler.compile(&PathBuf::from(format!("{KERNELS}/argmax.cu")), &[]).unwrap(), lib);
    // linking another library is another build
    let linked = compiler.compile(&src, &["cublasLt".to_string()]).unwrap();
    assert_ne!(linked, lib);
    assert_eq!(compiler.compile(&src, &["cublasLt".to_string()]).unwrap(), linked);

    // paths with spaces work, and editing an included header rebuilds the op
    let spaced = dir.join("my kernels");
    std::fs::create_dir_all(&spaced).unwrap();
    for f in ["add.cu", "common.cuh"] {
        std::fs::copy(format!("{KERNELS}/{f}"), spaced.join(f)).unwrap();
    }
    let first = compiler.compile(&spaced.join("add.cu"), &[]).unwrap();
    assert_eq!(compiler.compile(&spaced.join("add.cu"), &[]).unwrap(), first);
    let header = spaced.join("common.cuh");
    let text = std::fs::read_to_string(&header).unwrap();
    std::fs::write(&header, format!("{text}\n// edited\n")).unwrap();
    assert_ne!(compiler.compile(&spaced.join("add.cu"), &[]).unwrap(), first);

    // a compile error carries nvcc's message
    let bad = dir.join("bad.cu");
    std::fs::write(
        &bad,
        "#include <openinfer/kernel_abi.h>\nOI_EXPORT int32_t oi_run(void) { return undefined_name; }\n",
    )
    .unwrap();
    let err = compiler.compile(&bad, &[]).unwrap_err().to_string();
    assert!(err.contains("failed to compile") && err.contains("undefined_name"), "{err}");
    let _ = std::fs::remove_dir_all(&dir);
}

const MODEL_H: usize = 256;
const MODEL_V: usize = 1000;

/// A small model from the example ops: embed, two norm + residual blocks (the adds write
/// over the residual stream), a final norm and argmax over the last token's row (a view), and
/// silu_mul over the hidden state. f32. Every row only depends on its own token, except
/// `next`, which reads the last row.
fn model_graph() -> openinfer_api::graph::Graph {
    use openinfer_api::graph::Graph;
    const H: usize = MODEL_H;
    const V: usize = MODEL_V;
    let src = |f: &str| format!("{KERNELS}/{f}");
    let norm_attrs = serde_json::json!([["eps", "f32"], ["weight_offset_one", "i32"]]);
    let norm = serde_json::json!({"eps": 1e-6, "weight_offset_one": 1});
    let g = serde_json::json!({
        "version": 2,
        "ops": [
            {"name": "embedding_f32", "source": src("embedding.cu"), "inputs": ["i32", "f32"], "outputs": ["f32"], "attrs": []},
            {"name": "rmsnorm_f32", "source": src("rmsnorm.cu"), "inputs": ["f32", "f32"], "outputs": ["f32"], "attrs": norm_attrs},
            {"name": "add_f32", "source": src("add.cu"), "inputs": ["f32", "f32"], "outputs": ["f32"], "attrs": [], "inplace": [[0, 0]]},
            {"name": "silu_mul_f32", "source": src("silu_mul.cu"), "inputs": ["f32"], "outputs": ["f32"], "attrs": []},
            {"name": "argmax_f32", "source": src("argmax.cu"), "inputs": ["f32"], "outputs": ["i32"], "attrs": []},
        ],
        "tensors": [
            {"kind": "input", "id": 0, "name": "ids", "shape": ["T"], "dtype": "i32"},
            {"kind": "weight", "id": 1, "name": "embed", "shape": [V, H], "dtype": "f32"},
            {"kind": "weight", "id": 2, "name": "norm1", "shape": [H], "dtype": "f32"},
            {"kind": "weight", "id": 3, "name": "norm2", "shape": [H], "dtype": "f32"},
            {"kind": "weight", "id": 4, "name": "final", "shape": [H], "dtype": "f32"},
            {"kind": "activation", "id": 5, "shape": ["T", H], "dtype": "f32"},
            {"kind": "activation", "id": 6, "shape": ["T", H], "dtype": "f32"},
            {"kind": "activation", "id": 7, "shape": ["T", H], "dtype": "f32"},
            {"kind": "activation", "id": 8, "shape": ["T", H], "dtype": "f32"},
            {"kind": "activation", "id": 9, "shape": ["T", H], "dtype": "f32"},
            {"kind": "view", "id": 10, "of": 9, "offset": format!("(T-1)*{H}"), "shape": [1, H], "strides": [H, 1], "dtype": "f32"},
            {"kind": "activation", "id": 11, "shape": [1, H], "dtype": "f32"},
            {"kind": "activation", "id": 12, "shape": [1], "dtype": "i32"},
            {"kind": "activation", "id": 13, "shape": ["T", H / 2], "dtype": "f32"},
        ],
        "nodes": [
            {"op": 0, "inputs": [0, 1], "outputs": [5]},
            {"op": 1, "inputs": [5, 2], "outputs": [6], "attrs": norm},
            {"op": 2, "inputs": [5, 6], "outputs": [7]},
            {"op": 1, "inputs": [7, 3], "outputs": [8], "attrs": norm},
            {"op": 2, "inputs": [7, 8], "outputs": [9]},
            {"op": 1, "inputs": [10, 4], "outputs": [11], "attrs": norm},
            {"op": 4, "inputs": [11], "outputs": [12]},
            {"op": 3, "inputs": [9], "outputs": [13]},
        ],
        "outputs": {"next": 12, "mlp": 13, "hidden": 9},
    });
    Graph::from_json(&g.to_string()).unwrap()
}

/// The model's weights: (name, values).
fn model_weights() -> Vec<(&'static str, Vec<f32>)> {
    let mut w = vec![("embed", values::<f32>(MODEL_V * MODEL_H, 11))];
    for (i, name) in ["norm1", "norm2", "final"].into_iter().enumerate() {
        w.push((name, values::<f32>(MODEL_H, 12 + i as u64)));
    }
    w
}

fn fill_weights(gpu: &Gpu, exec: &openinfer_core::exec::Executor) {
    for (name, v) in model_weights() {
        let staging = gpu.host.carve(v.len() as u64 * 4, MemTag::Staging).unwrap();
        unsafe {
            std::ptr::copy_nonoverlapping(v.as_ptr(), staging.as_ptr().cast(), v.len());
            backend::memcpy(exec.weight(name).unwrap().ptr(), staging.as_ptr() as u64, v.len() as u64 * 4).unwrap();
        }
    }
}

/// The model run by the executor, against a CPU reference; two steps of different sizes in
/// flight at once.
#[test]
fn executor_runs_a_model() {
    use openinfer_api::graph::Bindings;
    use openinfer_core::exec::{ExecConfig, Executor};
    use openinfer_core::graph::resolve_ops;

    const H: usize = MODEL_H;
    let graph = model_graph();
    let mut gpu = Gpu::new();
    let ops = resolve_ops(&graph, &mut gpu.reg, &gpu.compiler).unwrap();
    let cfg = ExecConfig {
        max: Bindings { t: Some(64), ..Default::default() },
        input_slots: 2,
        graph_buckets: vec![],
        detail_groups: None,
    };
    let mut exec = Executor::new(graph, ops, &gpu.dev, &gpu.host, cfg).unwrap();
    // both adds write over the residual stream
    assert_eq!(exec.plan().inplace.len(), 2);
    fill_weights(&gpu, &exec);
    let weights = model_weights();
    let embed = &weights[0].1;
    let norms: Vec<&Vec<f32>> = weights[1..].iter().map(|(_, v)| v).collect();
    // CPU reference
    let rms = |x: &[f32], w: &[f32]| -> Vec<f32> {
        let inv = 1.0 / ((x.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / x.len() as f64) as f32 + 1e-6).sqrt();
        x.iter().zip(w).map(|(v, w)| v * inv * (w + 1.0)).collect()
    };
    let reference = |ids: &[i32]| {
        let mut h: Vec<f32> = ids.iter().flat_map(|&i| embed[i as usize * H..(i as usize + 1) * H].to_vec()).collect();
        for w in &norms[..2] {
            let normed: Vec<f32> = h.chunks(H).flat_map(|row| rms(row, w)).collect();
            h.iter_mut().zip(normed).for_each(|(a, b)| *a += b);
        }
        let last = rms(&h[h.len() - H..], norms[2]);
        let mlp: Vec<f32> = h
            .chunks(H)
            .flat_map(|row| (0..H / 2).map(move |c| row[c] / (1.0 + (-row[c]).exp()) * row[H / 2 + c]))
            .collect();
        (h, last, mlp)
    };

    // two steps of different sizes in flight at once
    let ids_a: Vec<i32> = vec![3, 999, 0, 42, 42];
    let ids_b: Vec<i32> = vec![7, 500, 1];
    let mut tickets = Vec::new();
    for ids in [&ids_a, &ids_b] {
        let mut step = exec.begin(Bindings { t: Some(ids.len() as i64), ..Default::default() }).unwrap();
        step.set("ids", ids).unwrap();
        tickets.push(step.submit().unwrap());
    }
    for (ticket, ids) in tickets.into_iter().zip([&ids_a, &ids_b]) {
        let out = exec.finish(ticket).unwrap();
        let (h, last, mlp) = reference(ids);
        let close = |what: &str, got: &[f32], want: &[f32]| {
            assert_eq!(got.len(), want.len(), "{what}");
            for (i, (g, w)) in got.iter().zip(want).enumerate() {
                assert!((g - w).abs() <= 1e-4 * (1.0 + w.abs()), "{what}[{i}]: {g} vs {w}");
            }
        };
        close("hidden", out.get::<f32>("hidden").unwrap(), &h);
        close("mlp", out.get::<f32>("mlp").unwrap(), &mlp);
        // argmax: the picked entry is the maximum (up to float noise, which could break ties)
        let next = out.get::<i32>("next").unwrap()[0] as usize;
        let best = last.iter().cloned().fold(f32::MIN, f32::max);
        assert!(last[next] >= best - 1e-4, "argmax picked {next} ({}) but the maximum is {best}", last[next]);
    }
}

/// Dropping an executor (holding the arenas' last handles) with steps still in flight on the
/// GPU: it waits for its stream before freeing op state and staging memory.
#[test]
fn executor_drops_with_steps_in_flight() {
    use openinfer_api::graph::{Bindings, Graph};
    use openinfer_core::exec::{ExecConfig, Executor};
    use openinfer_core::graph::resolve_ops;

    let n = 1 << 22; // 4M f32 per add: long enough to still run when the executor is dropped
    let g = serde_json::json!({
        "version": 2,
        "ops": [{"name": "add_f32", "source": format!("{KERNELS}/add.cu"), "inputs": ["f32", "f32"], "outputs": ["f32"], "attrs": []}],
        "tensors": [
            {"kind": "input", "id": 0, "name": "x", "shape": [n], "dtype": "f32"},
            {"kind": "activation", "id": 1, "shape": [n], "dtype": "f32"},
            {"kind": "activation", "id": 2, "shape": [n], "dtype": "f32"},
            {"kind": "activation", "id": 3, "shape": [n], "dtype": "f32"},
        ],
        "nodes": [
            {"op": 0, "inputs": [0, 0], "outputs": [1]},
            {"op": 0, "inputs": [1, 1], "outputs": [2]},
            {"op": 0, "inputs": [2, 2], "outputs": [3]},
        ],
        "outputs": {"y": 3},
    });
    let graph = Graph::from_json(&g.to_string()).unwrap();
    let cache = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("op-cache");
    let compiler = Compiler::detect().unwrap().with_cache_dir(cache);
    let ops = resolve_ops(&graph, &mut OpRegistry::new(), &compiler).unwrap();
    let dev = DeviceArena::with_capacity(0, 128 << 20).unwrap();
    // two 16 MiB input slots and two 16 MiB output slots, plus their stamp areas
    let host = HostArena::reserve(65 << 20).unwrap();
    let mut exec = Executor::new(
        graph,
        ops,
        &dev,
        &host,
        ExecConfig { max: Bindings::default(), input_slots: 2, graph_buckets: vec![], detail_groups: None },
    )
    .unwrap();
    drop((dev, host)); // the executor's regions now hold the last handles
    let x = vec![1.0f32; n];
    for _ in 0..2 {
        let mut step = exec.begin(Bindings::default()).unwrap();
        step.set("x", &x).unwrap();
        let _never_finished = step.submit().unwrap();
    }
    drop(exec);
    backend::device_synchronize().unwrap(); // no sticky error from a copy into freed memory
}

/// Steps replayed from a captured bucket give exactly (bit for bit) what launching node by
/// node gives, including a batch padded up to a bucket.
#[test]
fn graphs_match_eager_steps() {
    use openinfer_api::graph::Bindings;
    use openinfer_core::exec::{ExecConfig, Executor};
    use openinfer_core::graph::resolve_ops;

    let t = |t: i64| Bindings { t: Some(t), ..Default::default() };
    let mut gpu = Gpu::new();
    let graph = model_graph();
    let ops = resolve_ops(&graph, &mut gpu.reg, &gpu.compiler).unwrap();
    let make = |buckets: Vec<Bindings>| {
        let cfg = ExecConfig { max: t(64), input_slots: 2, graph_buckets: buckets, detail_groups: None };
        let exec = Executor::new(graph.clone(), ops.clone(), &gpu.dev, &gpu.host, cfg).unwrap();
        fill_weights(&gpu, &exec);
        exec
    };
    let mut eager = make(vec![]);
    let mut graphs = make(vec![t(1), t(2), t(4), t(8)]);

    let run = |exec: &mut Executor, ids: &[i32]| -> (Vec<u8>, Vec<u8>, Vec<u8>) {
        let mut step = exec.begin(t(ids.len() as i64)).unwrap();
        step.set("ids", ids).unwrap();
        let ticket = step.submit().unwrap();
        let out = exec.finish(ticket).unwrap();
        let get = |name: &str| out.bytes(name).unwrap().to_vec();
        (get("hidden"), get("mlp"), get("next"))
    };

    // a bucket size: identical
    let ids = [3, 999, 0, 42];
    assert_eq!(run(&mut graphs, &ids), run(&mut eager, &ids));
    assert_eq!(graphs.stats().graph_steps, 1);

    // 3 requests padded to the bucket of 4 with a filler token: the real rows are identical
    // (rows are independent; `next` reads the last row, the filler's, so it is not compared)
    let real = [7, 500, 1];
    let bucket = graphs.bucket_for(&t(3)).unwrap();
    assert_eq!(bucket, t(4));
    let padded = [7, 500, 1, 0];
    let (h_pad, m_pad, _) = run(&mut graphs, &padded);
    let (h, m, _) = run(&mut eager, &real);
    assert_eq!(&h_pad[..h.len()], &h[..]);
    assert_eq!(&m_pad[..m.len()], &m[..]);

    // not a bucket: node by node, also identical
    let ids: Vec<i32> = (0..5).map(|i| i * 100).collect();
    assert_eq!(run(&mut graphs, &ids), run(&mut eager, &ids));
    let stats = graphs.stats();
    assert_eq!((stats.graph_steps, stats.eager_steps), (2, 1));
}

/// GPU timestamps around a step (tracing): stamped steps give the same bytes as plain ones,
/// graph and node by node, with step stamps and with a stamp before every node (op detail: the
/// bucket replays a second graph with the stamps in it); the stamps are ordered, and a
/// calibration maps them into the CPU interval the step ran in.
#[test]
fn stamped_steps_match_plain_ones() {
    use openinfer_api::graph::Bindings;
    use openinfer_core::exec::{ExecConfig, Executor, Stamps};
    use openinfer_core::graph::resolve_ops;
    use std::time::Instant;

    let t = |t: i64| Bindings { t: Some(t), ..Default::default() };
    let mut gpu = Gpu::new();
    let graph = model_graph();
    let ops = resolve_ops(&graph, &mut gpu.reg, &gpu.compiler).unwrap();
    let nodes = graph.nodes().len();
    let cfg =
        ExecConfig { max: t(64), input_slots: 2, graph_buckets: vec![t(4)], detail_groups: Some((0..nodes).collect()) };
    let mut exec = Executor::new(graph, ops, &gpu.dev, &gpu.host, cfg).unwrap();
    fill_weights(&gpu, &exec);
    let origin = Instant::now();
    let now = || origin.elapsed().as_nanos() as u64;
    let clock = exec.calibrate(16, now).unwrap();
    assert!(clock.half_width_ns < 50_000, "{clock:?}");

    for ids in [vec![3, 999, 0, 42], vec![7, 500, 1, 2, 9]] {
        let mut outputs = Vec::new();
        for kind in [None, Some(Stamps::Step), Some(Stamps::Detail)] {
            let before = now();
            let mut step = exec.begin(t(ids.len() as i64)).unwrap();
            step.set("ids", &ids).unwrap();
            let ticket = match kind {
                Some(k) => step.submit_stamped(k),
                None => step.submit(),
            }
            .unwrap();
            let out = exec.finish(ticket).unwrap();
            let after = now();
            assert_eq!(out.used_graph(), ids.len() == 4);
            outputs.push(["hidden", "mlp", "next"].map(|name| out.bytes(name).unwrap().to_vec()));
            let Some(stamps) = out.stamps() else { continue };
            assert_eq!(stamps.len(), if kind == Some(Stamps::Step) { 4 } else { nodes + 3 });
            assert!(stamps.windows(2).all(|w| w[0] < w[1]), "{stamps:?}");
            for &s in stamps {
                let cpu = (i128::from(s) - i128::from(clock.offset_ns())) as u64;
                let slack = clock.half_width_ns + 2_000;
                assert!(cpu + slack >= before && cpu <= after + slack, "{cpu} not in {before}..{after} ({clock:?})");
            }
        }
        assert!(outputs.iter().all(|o| *o == outputs[0]));
    }
}

/// An op that synchronizes in oi_run breaks the capture; the error names the node.
#[test]
fn capture_errors_name_the_op() {
    use openinfer_api::graph::{Bindings, Graph};
    use openinfer_core::exec::{ExecConfig, Executor};
    use openinfer_core::graph::resolve_ops;

    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("bad-ops");
    std::fs::create_dir_all(&dir).unwrap();
    let source = dir.join("bad_sync.cu");
    std::fs::write(
        &source,
        r#"#include <cuda_runtime.h>
#include <openinfer/kernel_abi.h>
// Copies its input with a blocking copy: not allowed while a CUDA graph is captured.
OI_EXPORT int32_t oi_run(const oi_context_t*, const oi_tensor_t* in, int32_t, oi_tensor_t* out, int32_t,
                         const void*, size_t, void*, size_t, void* stream) {
    cudaStreamSynchronize(static_cast<cudaStream_t>(stream));
    cudaMemcpy(out[0].data, in[0].data, in[0].shape[0] * 4, cudaMemcpyDeviceToDevice);
    cudaGetLastError();
    return OI_OK;
}
"#,
    )
    .unwrap();
    let g = serde_json::json!({
        "version": 2,
        "ops": [{"name": "bad_sync", "source": source, "inputs": ["f32"], "outputs": ["f32"], "attrs": []}],
        "tensors": [
            {"kind": "input", "id": 0, "name": "x", "shape": ["T"], "dtype": "f32"},
            {"kind": "activation", "id": 1, "shape": ["T"], "dtype": "f32"},
        ],
        "nodes": [{"op": 0, "inputs": [0], "outputs": [1]}],
        "outputs": {"y": 1},
    });
    let graph = Graph::from_json(&g.to_string()).unwrap();
    let mut gpu = Gpu::new();
    let ops = resolve_ops(&graph, &mut gpu.reg, &gpu.compiler).unwrap();
    let t = |t: i64| Bindings { t: Some(t), ..Default::default() };

    let cfg = ExecConfig { max: t(4), input_slots: 1, graph_buckets: vec![t(2)], detail_groups: None };
    let err = Executor::new(graph.clone(), ops.clone(), &gpu.dev, &gpu.host, cfg).err().unwrap().to_string();
    assert!(err.contains("node 0 (bad_sync)") && err.contains("cannot be captured"), "{err}");

    // the failed capture left nothing behind: the same op runs fine without a graph
    let cfg = ExecConfig { max: t(4), input_slots: 1, graph_buckets: vec![], detail_groups: None };
    let mut exec = Executor::new(graph, ops, &gpu.dev, &gpu.host, cfg).unwrap();
    let mut step = exec.begin(t(3)).unwrap();
    step.set("x", &[1.0f32, 2.0, 3.0]).unwrap();
    let ticket = step.submit().unwrap();
    assert_eq!(exec.finish(ticket).unwrap().get::<f32>("y").unwrap(), [1.0, 2.0, 3.0]);
}

fn check_paged_kv<T: Float>(gpu: &mut Gpu) {
    const HQ: usize = 4;
    const HKV: usize = 2;
    const D: usize = 64;
    const BS: usize = 4;
    const U: usize = 8;
    const WIDTH: usize = HKV * D;
    const STRIDE: usize = BS * WIDTH + 64;
    const SENTINEL: f32 = 73.0;

    let dt = T::DTYPE;
    let i32_dt = DType::I32;
    let write = gpu.op("kv_write.cu", &format!("kv_write_{dt}"), &[dt, dt, i32_dt], &[dt, dt], AttrSchema::empty());
    let schema = AttrSchema::new([("scale", AttrType::Scalar(AttrScalar::F32))]).unwrap();
    let inputs = [dt, dt, dt, i32_dt, i32_dt, i32_dt];
    let attn = gpu.op("paged_attention.cu", &format!("paged_attention_{dt}"), &inputs, &[dt], schema);
    let ints = |values: &[i32], shape: &[i64]| {
        let bytes: Vec<u8> = values.iter().flat_map(|i| i.to_ne_bytes()).collect();
        gpu.upload_bytes(&bytes, shape, i32_dt)
    };

    // A guard unit on each side also exposes writes to slots -1 and U * BS.
    let storage_len = (U + 2) * STRIDE;
    let cache = || {
        let (region, _) = gpu.upload::<T>(&vec![SENTINEL; storage_len], &[storage_len as i64]);
        let base = region.ptr() + (STRIDE * std::mem::size_of::<T>()) as u64;
        let shape = [U as i64, BS as i64, HKV as i64, D as i64];
        let strides = [STRIDE as i64, WIDTH as i64, D as i64, 1];
        let desc = unsafe { TensorDesc::from_raw_strided(base, &shape, &strides, dt) }.unwrap();
        (region, desc)
    };
    let (dk, kc) = cache();
    let (dv, vc) = cache();
    // Five decode history rows, then six prefill rows, one decode row, padding and a trailing row.
    let slots = [20, 21, 22, 23, 4, 24, 25, 26, 27, 8, 9, 5, -1, -1, (U * BS) as i32];
    let (history, step) = slots.split_at(5);
    let k = values::<T>(slots.len() * WIDTH, 20);
    let v = values::<T>(slots.len() * WIDTH, 21);
    for (start, dest) in [(0, history), (history.len(), step)] {
        let shape = [dest.len() as i64, HKV as i64, D as i64];
        let range = start * WIDTH..(start + dest.len()) * WIDTH;
        let (_dk, tk) = gpu.upload::<T>(&k[range.clone()], &shape);
        let (_dv, tv) = gpu.upload::<T>(&v[range], &shape);
        let (_ds, ts) = ints(dest, &shape[..1]);
        gpu.run(&write, no_attrs(), &[tk, tv, ts], &[kc, vc]);
    }

    for (name, region, data) in [("k", &dk, &k), ("v", &dv, &v)] {
        let mut want = vec![SENTINEL; storage_len];
        for (row, &slot) in slots[..12].iter().enumerate() {
            let slot = slot as usize;
            let offset = (1 + slot / BS) * STRIDE + slot % BS * WIDTH;
            want[offset..offset + WIDTH].copy_from_slice(&data[row * WIDTH..(row + 1) * WIDTH]);
        }
        for (i, got) in gpu.download::<T>(region, storage_len).iter().enumerate() {
            assert_eq!(got.to_f32().to_bits(), want[i].to_bits(), "{name}_cache ({dt}) element {i}");
        }
    }

    let (_db, table) = ints(&[6, 2, 5, 1, 0, 0], &[3, 2]);
    let (_dc, cu) = ints(&[0, 6, 7, 9], &[4]);
    let (_dl, lens) = ints(&[6, 6, 0], &[3]);
    let shape = [step.len() as i64, HQ as i64, D as i64];
    let q = values::<T>(step.len() * HQ * D, 22);
    let (_dq, tq) = gpu.upload::<T>(&q, &shape);
    let (d_out, o) = gpu.upload::<T>(&vec![SENTINEL; q.len()], &shape);
    let scale = 0.2f32;
    gpu.run(&attn, [("scale", scale.into())], &[tq, kc, vc, table, cu, lens], &[o]);
    let got = gpu.download::<T>(&d_out, q.len());

    // Reference keys are source rows in chronological order, independent of physical pages.
    let mut want = vec![0.0; 7 * HQ * D];
    for row in 0..7 {
        let visible: &[usize] = if row < 6 { &[5, 6, 7, 8, 9, 10][..=row] } else { &[0, 1, 2, 3, 4, 11] };
        for h in 0..HQ {
            let out = (row * HQ + h) * D;
            let offsets: Vec<_> = visible.iter().map(|&s| (s * HKV + h / (HQ / HKV)) * D).collect();
            let scores: Vec<_> =
                offsets.iter().map(|&s| scale * (0..D).map(|d| q[out + d] * k[s + d]).sum::<f32>()).collect();
            let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let weights: Vec<_> = scores.iter().map(|s| (s - max).exp()).collect();
            let sum: f32 = weights.iter().sum();
            for (s, w) in offsets.into_iter().zip(weights) {
                for d in 0..D {
                    want[out + d] += (w / sum) * v[s + d];
                }
            }
        }
    }
    assert_close("paged_attention", &got[..want.len()], &want);
    assert!(got[want.len()..].iter().all(|x| x.to_f32() == 0.0), "padding output ({dt})");
}

#[test]
fn paged_kv_matches_reference() {
    let mut gpu = Gpu::new();
    check_paged_kv::<f32>(&mut gpu);
    check_paged_kv::<bf16>(&mut gpu);
}

#[test]
fn paged_ops_reject_invalid_arguments() {
    use openinfer_core::ops::OpError;

    let mut gpu = Gpu::new();
    let (f, i) = (DType::F32, DType::I32);
    // This declaration gives slots the wrong dtype, so the error must come from the kernel.
    let write = gpu.op("kv_write.cu", "bad_slots", &[f, f, f], &[f, f], AttrSchema::empty());
    let (_dr, row) = gpu.upload::<f32>(&[1.0, 2.0], &[1, 1, 2]);
    let (_ds, slots) = gpu.upload::<f32>(&[0.0], &[1]);
    let (dk, kc) = gpu.empty(&[1, 1, 1, 2], f);
    let (_dv, vc) = gpu.empty(&[1, 1, 1, 2], f);
    let inst = write.instantiate(0, no_attrs()).unwrap();
    let err = unsafe { inst.launch(&[row, row, slots], &mut [kc, vc], None, &gpu.stream) }.unwrap_err();
    assert!(matches!(err, OpError::Launch { code: 1, .. }), "{err}");

    let schema = AttrSchema::new([("scale", AttrType::Scalar(AttrScalar::F32))]).unwrap();
    let attn = gpu.op("paged_attention.cu", "bad_shape", &[f, f, f, i, i, i], &[f], schema);
    let (dm, cu) = gpu.upload_bytes(&[0; 8], &[2], i);
    let table = TensorDesc::on_device(&dm, 0, &[1, 1], i).unwrap();
    let lens = TensorDesc::on_device(&dm, 0, &[1], i).unwrap();
    let (_do, o) = gpu.empty(&[1, 1, 2], f);
    let inst = attn.instantiate(0, [("scale", 1.0f32.into())]).unwrap();
    let wrong_shape = TensorDesc::on_device(&dk, 0, &[1, 2, 1, 1], f).unwrap();
    let short_stride = unsafe { TensorDesc::from_raw_strided(dk.ptr(), kc.shape(), &[1, 2, 2, 1], f) }.unwrap();
    let bad_inner = unsafe { TensorDesc::from_raw_strided(dk.ptr(), kc.shape(), &[2, 1, 2, 1], f) }.unwrap();
    for bad in [wrong_shape, short_stride, bad_inner] {
        let err = unsafe { inst.launch(&[row, bad, vc, table, cu, lens], &mut [o], None, &gpu.stream) }.unwrap_err();
        assert!(matches!(err, OpError::Launch { code: 1, .. }), "{err}");
    }
}

/// The whole paged-KV path through the executor: cache pools, kv_write and paged_attention
/// nodes bound to them, units from the block store, a prefill step, then decode steps in a
/// captured bucket with padding rows pointing at the null unit.
#[test]
fn paged_kv_through_the_executor() {
    use openinfer_api::cache::CacheSpec;
    use openinfer_api::graph::{Bindings, Graph};
    use openinfer_core::cache::CachePools;
    use openinfer_core::exec::{ExecConfig, Executor};
    use openinfer_core::graph::resolve_ops;

    const HQ: usize = 4;
    const HKV: usize = 2;
    const D: usize = 32;
    const BS: usize = 4;
    const M: usize = 4; // block table width
    let src = |f: &str| format!("{KERNELS}/{f}");
    let g = serde_json::json!({
        "version": 2,
        "ops": [
            {"name": "kv_write", "source": src("kv_write.cu"), "inputs": ["f32", "f32", "i32"], "outputs": ["f32", "f32"], "attrs": []},
            {"name": "paged_attention", "source": src("paged_attention.cu"),
             "inputs": ["f32", "f32", "f32", "i32", "i32", "i32"], "outputs": ["f32"], "attrs": [["scale", "f32"]]},
        ],
        "tensors": [
            {"kind": "input", "id": 0, "name": "q", "shape": ["T", HQ, D], "dtype": "f32"},
            {"kind": "input", "id": 1, "name": "k", "shape": ["T", HKV, D], "dtype": "f32"},
            {"kind": "input", "id": 2, "name": "v", "shape": ["T", HKV, D], "dtype": "f32"},
            {"kind": "input", "id": 3, "name": "slots", "shape": ["T"], "dtype": "i32"},
            {"kind": "input", "id": 4, "name": "block_table", "shape": ["B", M], "dtype": "i32"},
            {"kind": "input", "id": 5, "name": "cu_seqlens", "shape": ["B+1"], "dtype": "i32"},
            {"kind": "input", "id": 6, "name": "kv_lens", "shape": ["B"], "dtype": "i32"},
            {"kind": "cache", "id": 7, "group": "kv", "entry": "l0", "part": "k", "shape": [BS, HKV, D], "dtype": "f32"},
            {"kind": "cache", "id": 8, "group": "kv", "entry": "l0", "part": "v", "shape": [BS, HKV, D], "dtype": "f32"},
            {"kind": "activation", "id": 9, "shape": ["T", HQ, D], "dtype": "f32"},
        ],
        "nodes": [
            {"op": 0, "inputs": [1, 2, 3], "outputs": [7, 8]},
            {"op": 1, "inputs": [0, 7, 8, 4, 5, 6], "outputs": [9], "attrs": {"scale": 0.25}},
        ],
        "outputs": {"o": 9},
    });
    let spec = serde_json::json!({"version": 1, "base_block_size": BS, "groups": [
        {"name": "kv", "kind": "paged", "block_size": BS, "entries": [{"name": "l0", "parts": [
            {"name": "k", "shape": [BS, HKV, D], "dtype": "f32"}, {"name": "v", "shape": [BS, HKV, D], "dtype": "f32"}]}]}]});
    let graph = Graph::from_json(&g.to_string()).unwrap();
    let mut gpu = Gpu::new();
    let ops = resolve_ops(&graph, &mut gpu.reg, &gpu.compiler).unwrap();
    let pools = CachePools::carve(&gpu.dev, CacheSpec::from_json(&spec.to_string()).unwrap(), &[9]).unwrap();
    let mut store = pools.pool(0).store();
    let decode = Bindings { t: Some(4), b: Some(4), p: None };
    let cfg = ExecConfig {
        max: Bindings { t: Some(16), b: Some(4), p: None },
        input_slots: 2,
        graph_buckets: vec![decode],
        detail_groups: None,
    };
    let mut exec = Executor::with_caches(graph, ops, &gpu.dev, &gpu.host, cfg, Some(Arc::new(pools))).unwrap();

    /// A sequence's units and every K / V row it has (the CPU reference keeps them).
    #[derive(Default)]
    struct Seq {
        units: Vec<i32>,
        k: Vec<f32>,
        v: Vec<f32>,
    }
    let mut seqs = [Seq::default(), Seq::default()];
    let mut seed = 100;

    // one step: `news[i]` new tokens for sequence i; `pad` padding sequences of one row each
    let mut step = |exec: &mut Executor, seqs: &mut [Seq; 2], news: [usize; 2], pad: usize| {
        let (mut q, mut k, mut v, mut slots, mut table, mut cu, mut lens) =
            (vec![], vec![], vec![], vec![], vec![], vec![0i32], vec![]);
        let mut rows = vec![]; // (sequence, position) of each real row
        for (i, (s, &n)) in seqs.iter_mut().zip(&news).enumerate() {
            let start = s.k.len() / (HKV * D);
            for p in start..start + n {
                if p % BS == 0 {
                    s.units.push(store.alloc().unwrap().0 as i32);
                }
                slots.push(s.units[p / BS] * BS as i32 + (p % BS) as i32);
                rows.push((i, p));
            }
            seed += 1;
            let (nk, nv, nq) = (
                values::<f32>(n * HKV * D, seed),
                values::<f32>(n * HKV * D, seed + 50),
                values::<f32>(n * HQ * D, seed + 99),
            );
            s.k.extend(&nk);
            s.v.extend(&nv);
            k.extend(nk);
            v.extend(nv);
            q.extend(nq);
            let mut t = s.units.clone();
            t.resize(M, 0);
            table.extend(t);
            cu.push(cu.last().unwrap() + n as i32);
            lens.push((start + n) as i32);
        }
        for _ in 0..pad {
            // padding: one row, no write, reads only the null unit
            q.extend(vec![1.0; HQ * D]);
            k.extend(vec![1.0; HKV * D]);
            v.extend(vec![1.0; HKV * D]);
            slots.push(-1);
            table.extend([0; M]);
            cu.push(cu.last().unwrap() + 1);
            lens.push(0);
        }
        let b = Bindings { t: Some(*cu.last().unwrap() as i64), b: Some(cu.len() as i64 - 1), p: None };
        let mut s = exec.begin(b).unwrap();
        s.set("q", &q).unwrap().set("k", &k).unwrap().set("v", &v).unwrap().set("slots", &slots).unwrap();
        s.set("block_table", &table).unwrap().set("cu_seqlens", &cu).unwrap().set("kv_lens", &lens).unwrap();
        let ticket = s.submit().unwrap();
        let out = exec.finish(ticket).unwrap().get::<f32>("o").unwrap().to_vec();

        // reference: row (i, p) attends to positions 0..=p of sequence i
        for (r, &(i, p)) in rows.iter().enumerate() {
            let s = &seqs[i];
            for h in 0..HQ {
                let qh = &q[(r * HQ + h) * D..][..D];
                let kvh = h / (HQ / HKV);
                let at = |x: &[f32], pos: usize| x[(pos * HKV + kvh) * D..][..D].to_vec();
                let scores: Vec<f32> =
                    (0..=p).map(|pos| 0.25 * at(&s.k, pos).iter().zip(qh).map(|(a, b)| a * b).sum::<f32>()).collect();
                let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let w: Vec<f32> = scores.iter().map(|x| (x - max).exp()).collect();
                let sum: f32 = w.iter().sum();
                let mut want = vec![0f32; D];
                for (pos, wi) in w.iter().enumerate() {
                    for (o, x) in want.iter_mut().zip(at(&s.v, pos)) {
                        *o += wi / sum * x;
                    }
                }
                assert_close::<f32>(&format!("seq {i} pos {p} head {h}"), &out[(r * HQ + h) * D..][..D], &want);
            }
        }
        assert!(out[rows.len() * HQ * D..].iter().all(|&x| x == 0.0), "padding rows are zero");
    };

    step(&mut exec, &mut seqs, [6, 3], 0); // prefill, node by node
    for _ in 0..3 {
        step(&mut exec, &mut seqs, [1, 1], 2); // decode, padded to the 4 x 4 bucket
    }
    let stats = exec.stats();
    assert_eq!((stats.graph_steps, stats.eager_steps), (3, 1));
    // a's 9 tokens took 3 units, b's 6 tokens 2; the null unit was never handed out
    assert_eq!(seqs[0].units.len() + seqs[1].units.len(), 5);
    assert!(seqs.iter().flat_map(|s| &s.units).all(|&u| u != 0));
}

/// The engine end to end on the GPU: framework-defined inputs, cache pools, prefix cache and
/// decode buckets. Many requests with shared prefixes, batched, must produce exactly the tokens
/// each one produces alone with no cache and no CUDA Graphs.
#[test]
fn engine_batches_and_caches_like_single_requests() {
    use openinfer_api::cache::CacheSpec;
    use openinfer_api::graph::{Bindings, Graph};
    use openinfer_api::prefix::{NamespaceKey, PrefixIndex};
    use openinfer_core::cache::index::{HashIndex, NoneIndex};
    use openinfer_core::cache::manager::KvManager;
    use openinfer_core::cache::resume::StateRestore;
    use openinfer_core::cache::CachePools;
    use openinfer_core::engine::device::ExecutorDevice;
    use openinfer_core::engine::sched::Limits;
    use openinfer_core::engine::{CheckpointPolicy, Engine, EngineConfig, NewRequest};
    use openinfer_core::exec::{ExecConfig, Executor};
    use openinfer_core::graph::resolve_ops;

    const H: usize = 64; // hidden = vocab of the greedy pick; 2 heads of 32
    const BS: usize = 4;
    const M: usize = 16; // 64 tokens
    let src = |f: &str| format!("{KERNELS}/{f}");
    let g = serde_json::json!({
        "version": 2,
        "ops": [
            {"name": "embedding", "source": src("embedding.cu"), "inputs": ["i32", "f32"], "outputs": ["f32"], "attrs": []},
            {"name": "kv_write", "source": src("kv_write.cu"), "inputs": ["f32", "f32", "i32"], "outputs": ["f32", "f32"], "attrs": []},
            {"name": "paged_attention", "source": src("paged_attention.cu"),
             "inputs": ["f32", "f32", "f32", "i32", "i32", "i32"], "outputs": ["f32"], "attrs": [["scale", "f32"]]},
            {"name": "add", "source": src("add.cu"), "inputs": ["f32", "f32"], "outputs": ["f32"], "attrs": []},
            {"name": "gather_rows", "source": src("gather_rows.cu"), "inputs": ["f32", "i32"], "outputs": ["f32"], "attrs": []},
            {"name": "argmax", "source": src("argmax.cu"), "inputs": ["f32"], "outputs": ["i32"], "attrs": []},
        ],
        "tensors": [
            {"kind": "input", "id": 0, "name": "oi.token_ids", "shape": ["T"], "dtype": "i32"},
            {"kind": "input", "id": 1, "name": "oi.cache.kv.write_slots", "shape": ["T"], "dtype": "i32"},
            {"kind": "input", "id": 2, "name": "oi.cache.kv.block_table", "shape": ["B", M], "dtype": "i32"},
            {"kind": "input", "id": 3, "name": "oi.cu_seqlens_q", "shape": ["B+1"], "dtype": "i32"},
            {"kind": "input", "id": 4, "name": "oi.seq_lens", "shape": ["B"], "dtype": "i32"},
            {"kind": "input", "id": 5, "name": "oi.sample_indices", "shape": ["B"], "dtype": "i32"},
            {"kind": "weight", "id": 6, "name": "embed", "shape": [H, H], "dtype": "f32"},
            {"kind": "cache", "id": 7, "group": "kv", "entry": "l0", "part": "k", "shape": [BS, 2, 32], "dtype": "f32"},
            {"kind": "cache", "id": 8, "group": "kv", "entry": "l0", "part": "v", "shape": [BS, 2, 32], "dtype": "f32"},
            {"kind": "activation", "id": 9, "shape": ["T", H], "dtype": "f32"},
            {"kind": "view", "id": 10, "of": 9, "offset": 0, "shape": ["T", 2, 32], "strides": [H, 32, 1], "dtype": "f32"},
            {"kind": "activation", "id": 11, "shape": ["T", 2, 32], "dtype": "f32"},
            {"kind": "view", "id": 12, "of": 11, "offset": 0, "shape": ["T", H], "strides": [H, 1], "dtype": "f32"},
            {"kind": "activation", "id": 13, "shape": ["T", H], "dtype": "f32"},
            {"kind": "activation", "id": 14, "shape": ["B", H], "dtype": "f32"},
            {"kind": "activation", "id": 15, "shape": ["B"], "dtype": "i32"},
        ],
        "nodes": [
            {"op": 0, "inputs": [0, 6], "outputs": [9]},
            {"op": 1, "inputs": [10, 10, 1], "outputs": [7, 8]},
            {"op": 2, "inputs": [10, 7, 8, 2, 3, 4], "outputs": [11], "attrs": {"scale": 0.2}},
            {"op": 3, "inputs": [9, 12], "outputs": [13]},
            {"op": 4, "inputs": [13, 5], "outputs": [14]},
            {"op": 5, "inputs": [14], "outputs": [15]},
        ],
        "outputs": {"oi.next_ids": 15},
    });
    let spec = serde_json::json!({"version": 1, "base_block_size": BS, "groups": [
        {"name": "kv", "kind": "paged", "block_size": BS, "entries": [{"name": "l0", "parts": [
            {"name": "k", "shape": [BS, 2, 32], "dtype": "f32"}, {"name": "v", "shape": [BS, 2, 32], "dtype": "f32"}]}]}]});
    let graph = Graph::from_json(&g.to_string()).unwrap();
    let mut gpu = Gpu::new();
    let ops = resolve_ops(&graph, &mut gpu.reg, &gpu.compiler).unwrap();
    let embed: Vec<f32> = values::<f32>(H * H, 77);

    let engine = |gpu: &Gpu, cache: bool, buckets: Vec<i64>| {
        let pools = CachePools::carve(&gpu.dev, CacheSpec::from_json(&spec.to_string()).unwrap(), &[200]).unwrap();
        let pools = Arc::new(pools);
        let graph_buckets = buckets.iter().map(|&n| Bindings { t: Some(n), b: Some(n), p: None }).collect();
        let max = Bindings { t: Some(256), b: Some(8), p: None };
        let cfg = ExecConfig { max, input_slots: 1, graph_buckets, detail_groups: None };
        let exec =
            Executor::with_caches(graph.clone(), ops.clone(), &gpu.dev, &gpu.host, cfg, Some(pools.clone())).unwrap();
        let w = exec.weight("embed").unwrap();
        unsafe { backend::memcpy(w.ptr(), embed.as_ptr() as u64, (H * H * 4) as u64).unwrap() };
        let index: Box<dyn PrefixIndex> = if cache { Box::new(HashIndex::new()) } else { Box::new(NoneIndex) };
        let kv = KvManager::new(&pools, StateRestore::FromCheckpoint { every: 16 }, index).unwrap();
        let cfg = EngineConfig {
            limits: Limits { max_tokens: 256, max_rows: 8 },
            vocab_size: H as u32,
            max_seq_len: (M * BS) as u32,
            decode_streak: 3,
            namespace: NamespaceKey([3; 32]),
            checkpoints: CheckpointPolicy::default(),
        };
        let tracer = openinfer_api::trace::Tracer::new();
        Engine::new(
            cfg,
            kv,
            ExecutorDevice::new(exec, tracer.clone(), openinfer_core::trace::GpuDetail::Step).unwrap(),
            tracer,
        )
        .unwrap()
    };
    let generate = |e: &mut Engine<ExecutorDevice>, prompts: &[Vec<u32>]| -> Vec<Vec<u32>> {
        let ids: Vec<u64> = prompts
            .iter()
            .map(|p| {
                let r = NewRequest {
                    prompt: p.clone(),
                    max_new_tokens: 10,
                    stop_tokens: vec![],
                    priority: 0,
                    sampling: Default::default(),
                    trace_id: None,
                };
                e.submit(r, 0).unwrap()
            })
            .collect();
        let mut out: std::collections::HashMap<u64, Vec<u32>> = Default::default();
        for now in 1..1000 {
            if e.pending() == 0 {
                break;
            }
            for o in e.step(now).unwrap() {
                out.entry(o.req).or_default().extend(o.token);
            }
        }
        assert_eq!(e.pending(), 0);
        ids.iter().map(|id| out.remove(id).unwrap()).collect()
    };

    let shared: Vec<u32> = (0..20).map(|i| (i * 7 + 3) % H as u32).collect();
    let prompts: Vec<Vec<u32>> = (0..6u32)
        .map(|i| {
            let tail = (0..3 + i).map(|j| (i * 13 + j * 5) % H as u32);
            if i % 2 == 0 {
                shared.iter().copied().chain(tail).collect()
            } else {
                tail.collect()
            }
        })
        .collect();

    let mut alone = engine(&gpu, false, vec![]);
    let want: Vec<Vec<u32>> = prompts.iter().map(|p| generate(&mut alone, std::slice::from_ref(p)).remove(0)).collect();

    let mut batched = engine(&gpu, true, vec![1, 2, 4, 8]);
    assert_eq!(generate(&mut batched, &prompts), want);
    // again, from the prefix cache
    assert_eq!(generate(&mut batched, &prompts), want);
    let stats = batched.device().executor().stats();
    assert!(stats.graph_steps > 0, "decode steps replayed CUDA graphs: {stats:?}");
    assert!(batched.kv().stats().cached_units > 0);
    gpu.stream.synchronize().unwrap();
}
