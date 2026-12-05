//! The example Qwen3.5 ops (examples/qwen3_5/kernel/*.cu) on a real GPU: compiled with nvcc by
//! the framework, loaded, launched, and compared with CPU references in f32, f16 and bf16.
#![cfg(feature = "cuda")]

use std::path::PathBuf;
use std::sync::Arc;

use half::{bf16, f16};
use openinfer_api::dtype::DType;
use openinfer_api::memory::{DeviceRegion, MemTag};
use openinfer_api::ops::{AttrScalar, AttrSchema, AttrType, AttrValue, OpDecl, TensorDesc};
use openinfer_core::device::{backend, DeviceArena, HostArena, Stream};
use openinfer_core::ops::{Compiler, OpDef, OpRegistry};

const KERNELS: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../examples/qwen3_5/kernel");

/// A float element type under test.
trait Float: Copy {
    const DTYPE: DType;
    const TOL: f32;
    fn from_f32(x: f32) -> Self;
    fn to_f32(self) -> f32;
}

impl Float for f32 {
    const DTYPE: DType = DType::F32;
    const TOL: f32 = 1e-5;
    fn from_f32(x: f32) -> Self {
        x
    }
    fn to_f32(self) -> f32 {
        self
    }
}

impl Float for f16 {
    const DTYPE: DType = DType::F16;
    const TOL: f32 = 2e-3;
    fn from_f32(x: f32) -> Self {
        f16::from_f32(x)
    }
    fn to_f32(self) -> f32 {
        f16::to_f32(self)
    }
}

impl Float for bf16 {
    const DTYPE: DType = DType::BF16;
    const TOL: f32 = 1.6e-2;
    fn from_f32(x: f32) -> Self {
        bf16::from_f32(x)
    }
    fn to_f32(self) -> f32 {
        bf16::to_f32(self)
    }
}

struct Gpu {
    compiler: Compiler,
    reg: OpRegistry,
    dev: Arc<DeviceArena>,
    host: Arc<HostArena>,
    stream: Stream,
}

impl Gpu {
    fn new() -> Self {
        let cache = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("op-cache");
        Self {
            compiler: Compiler::detect().unwrap().with_cache_dir(cache),
            reg: OpRegistry::new(),
            dev: DeviceArena::with_capacity(0, 256 << 20).unwrap(),
            host: HostArena::reserve(256 << 20).unwrap(),
            stream: Stream::new(0).unwrap(),
        }
    }

    fn op(&mut self, file: &str, name: &str, inputs: &[DType], outputs: &[DType], attrs: AttrSchema) -> Arc<OpDef> {
        let decl = OpDecl {
            name: name.into(),
            source: PathBuf::from(format!("{KERNELS}/{file}")),
            inputs: inputs.into(),
            outputs: outputs.into(),
            attrs,
            inplace: vec![],
        };
        self.reg.register(decl, &self.compiler).unwrap()
    }

    fn upload_bytes(&self, bytes: &[u8], shape: &[i64], dtype: DType) -> (DeviceRegion, TensorDesc) {
        let d = self.dev.carve(bytes.len().max(1) as u64, MemTag::Activations).unwrap();
        let h = self.host.carve(bytes.len().max(1) as u64, MemTag::Staging).unwrap();
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), h.as_ptr(), bytes.len());
            backend::memcpy(d.ptr(), h.as_ptr() as u64, bytes.len() as u64).unwrap();
        }
        let t = TensorDesc::on_device(&d, 0, shape, dtype).unwrap();
        (d, t)
    }

    fn upload<T: Float>(&self, values: &[f32], shape: &[i64]) -> (DeviceRegion, TensorDesc) {
        let v: Vec<T> = values.iter().map(|&x| T::from_f32(x)).collect();
        let bytes = unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), std::mem::size_of_val(v.as_slice())) };
        self.upload_bytes(bytes, shape, T::DTYPE)
    }

    fn empty(&self, shape: &[i64], dtype: DType) -> (DeviceRegion, TensorDesc) {
        let n: i64 = shape.iter().product();
        let d = self.dev.carve(dtype.storage_bytes(n as u64).unwrap().max(1), MemTag::Activations).unwrap();
        let t = TensorDesc::on_device(&d, 0, shape, dtype).unwrap();
        (d, t)
    }

    fn download<T: Copy>(&self, d: &DeviceRegion, n: usize) -> Vec<T> {
        let bytes = (n * std::mem::size_of::<T>()) as u64;
        let h = self.host.carve(bytes.max(1), MemTag::Staging).unwrap();
        unsafe {
            backend::memcpy(h.as_ptr() as u64, d.ptr(), bytes).unwrap();
            std::slice::from_raw_parts(h.as_ptr().cast::<T>(), n).to_vec()
        }
    }

    fn run<K: AsRef<str>>(
        &self,
        op: &Arc<OpDef>,
        attrs: impl IntoIterator<Item = (K, AttrValue)>,
        inputs: &[TensorDesc],
        outputs: &[TensorDesc],
    ) {
        op.check(inputs, outputs).unwrap();
        let inst = op.instantiate(0, attrs).unwrap();
        let mut outputs = outputs.to_vec();
        unsafe { inst.launch(inputs, &mut outputs, None, &self.stream).unwrap() };
        self.stream.synchronize().unwrap();
    }
}

/// Deterministic values in [-2, 2), rounded to T so the reference sees what the kernel sees.
fn values<T: Float>(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = (s >> 40) as f32 / (1u64 << 24) as f32;
            T::from_f32(u * 4.0 - 2.0).to_f32()
        })
        .collect()
}

fn assert_close<T: Float>(what: &str, got: &[T], want: &[f32]) {
    assert_eq!(got.len(), want.len());
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        let err = (g.to_f32() - w).abs() / (1.0 + w.abs());
        assert!(err <= T::TOL, "{what} ({}): element {i}: got {} want {w}", T::DTYPE, g.to_f32());
    }
}

fn no_attrs() -> Vec<(&'static str, AttrValue)> {
    Vec::new()
}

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
    let lib = compiler.compile(&src).unwrap();
    let mtime = std::fs::metadata(&lib).unwrap().modified().unwrap();
    assert_eq!(compiler.compile(&src).unwrap(), lib);
    assert_eq!(std::fs::metadata(&lib).unwrap().modified().unwrap(), mtime);
    // a different file gets its own library
    assert_ne!(compiler.compile(&PathBuf::from(format!("{KERNELS}/argmax.cu"))).unwrap(), lib);

    // paths with spaces work, and editing an included header rebuilds the op
    let spaced = dir.join("my kernels");
    std::fs::create_dir_all(&spaced).unwrap();
    for f in ["add.cu", "common.cuh"] {
        std::fs::copy(format!("{KERNELS}/{f}"), spaced.join(f)).unwrap();
    }
    let first = compiler.compile(&spaced.join("add.cu")).unwrap();
    assert_eq!(compiler.compile(&spaced.join("add.cu")).unwrap(), first);
    let header = spaced.join("common.cuh");
    let text = std::fs::read_to_string(&header).unwrap();
    std::fs::write(&header, format!("{text}\n// edited\n")).unwrap();
    assert_ne!(compiler.compile(&spaced.join("add.cu")).unwrap(), first);

    // a compile error carries nvcc's message
    let bad = dir.join("bad.cu");
    std::fs::write(
        &bad,
        "#include <openinfer/kernel_abi.h>\nOI_EXPORT int32_t oi_run(void) { return undefined_name; }\n",
    )
    .unwrap();
    let err = compiler.compile(&bad).unwrap_err().to_string();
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
        "version": 1,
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
    let cfg = ExecConfig { max: Bindings { t: Some(64), ..Default::default() }, input_slots: 2, graph_buckets: vec![] };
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
        "version": 1,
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
    let host = HostArena::reserve(64 << 20).unwrap();
    let mut exec = Executor::new(
        graph,
        ops,
        &dev,
        &host,
        ExecConfig { max: Bindings::default(), input_slots: 2, graph_buckets: vec![] },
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
        let cfg = ExecConfig { max: t(64), input_slots: 2, graph_buckets: buckets };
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
        "version": 1,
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

    let cfg = ExecConfig { max: t(4), input_slots: 1, graph_buckets: vec![t(2)] };
    let err = Executor::new(graph.clone(), ops.clone(), &gpu.dev, &gpu.host, cfg).err().unwrap().to_string();
    assert!(err.contains("node 0 (bad_sync)") && err.contains("cannot be captured"), "{err}");

    // the failed capture left nothing behind: the same op runs fine without a graph
    let cfg = ExecConfig { max: t(4), input_slots: 1, graph_buckets: vec![] };
    let mut exec = Executor::new(graph, ops, &gpu.dev, &gpu.host, cfg).unwrap();
    let mut step = exec.begin(t(3)).unwrap();
    step.set("x", &[1.0f32, 2.0, 3.0]).unwrap();
    let ticket = step.submit().unwrap();
    assert_eq!(exec.finish(ticket).unwrap().get::<f32>("y").unwrap(), [1.0, 2.0, 3.0]);
}
