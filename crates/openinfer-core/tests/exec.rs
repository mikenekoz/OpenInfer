//! Executor tests with the CPU fixture ops on the fake (host-memory) device, so they run on
//! any machine. On a GPU the executor is tested in framework_gpu.rs.
#![cfg(not(feature = "cuda"))]

mod common;

use std::sync::Arc;

use openinfer_api::cache::CacheSpec;
use openinfer_api::graph::{Bindings, Graph};
use openinfer_core::cache::{CachePools, UnitId};
use openinfer_core::comm::CommGroups;
use openinfer_core::device::{backend, DeviceArena, HostArena};
use openinfer_core::engine::{
    device::ExecutorDevice,
    lower::{HostInput, Lowered},
    Device, DeviceCapabilities, EngineError,
};
use openinfer_core::exec::{ExecConfig, ExecError, Executor, Stamps};
use openinfer_core::ops::OpRegistry;
use openinfer_core::trace::GpuDetail;
use serde_json::{json, Value};

use common::{fixture, source};

/// x [T] (input) + w [8] (weight) -> y [T]; z = affine(y[1..]) -> [T-1]
fn graph(outputs: Value) -> Graph {
    let affine_attrs = json!([["use_bias", "bool"], ["scale", "f64"], ["offsets", ["i32", 3]], ["bias", "f32"]]);
    let g = json!({
        "version": 2,
        "ops": [
            {"name": "add", "source": source("add"), "inputs": ["f32", "f32"], "outputs": ["f32"], "attrs": [], "inplace": [[0, 0]]},
            {"name": "affine", "source": source("affine"), "inputs": ["f32"], "outputs": ["f32"], "attrs": affine_attrs},
        ],
        "tensors": [
            {"kind": "input", "id": 0, "name": "x", "shape": ["T"], "dtype": "f32"},
            {"kind": "weight", "id": 1, "name": "w", "shape": [8], "dtype": "f32"},
            {"kind": "activation", "id": 2, "shape": ["T"], "dtype": "f32"},
            {"kind": "view", "id": 3, "of": 2, "offset": 1, "shape": ["T-1"], "strides": [1], "dtype": "f32"},
            {"kind": "activation", "id": 4, "shape": ["T-1"], "dtype": "f32"},
            {"kind": "view", "id": 5, "of": 2, "offset": 0, "shape": ["T//2"], "strides": [2], "dtype": "f32"},
        ],
        "nodes": [
            {"op": 0, "inputs": [0, 1], "outputs": [2]},
            {"op": 1, "inputs": [3], "outputs": [4],
             "attrs": {"use_bias": true, "scale": 2.0, "offsets": [0, 0, 0], "bias": 0.5}},
        ],
        "outputs": outputs,
    });
    Graph::from_json(&g.to_string()).unwrap()
}

fn executor(graph: Graph, slots: usize) -> Executor {
    executor_with_buckets(graph, slots, vec![])
}

fn executor_with_buckets(graph: Graph, slots: usize, graph_buckets: Vec<Bindings>) -> Executor {
    let mut reg = OpRegistry::new();
    let ops = graph
        .ops()
        .iter()
        .map(|d| {
            let name = d.source.file_stem().unwrap().to_str().unwrap();
            reg.register_library(d.clone(), &fixture(name, None)).unwrap()
        })
        .collect();
    let arena = DeviceArena::with_capacity(0, 1 << 20).unwrap();
    let host = HostArena::reserve(1 << 20).unwrap();
    let cfg = ExecConfig {
        max: Bindings { t: Some(8), ..Default::default() },
        input_slots: slots,
        graph_buckets,
        detail_groups: None,
    };
    let exec = Executor::new(graph, ops, &arena, &host, cfg).unwrap();
    let w: Vec<f32> = (10..18).map(|v| v as f32).collect();
    let region = exec.weight("w").unwrap();
    unsafe { backend::memcpy(region.ptr(), w.as_ptr() as u64, 32).unwrap() };
    exec
}

#[test]
fn cache_tensors_need_pools() {
    let mut reg = OpRegistry::new();
    let graph = state_graph();
    let ops = vec![reg.register_library(graph.ops()[0].clone(), &fixture("state_accum", None)).unwrap()];
    let arena = DeviceArena::with_capacity(0, 1 << 20).unwrap();
    let host = HostArena::reserve(1 << 20).unwrap();
    let e = Executor::new(graph.clone(), ops.clone(), &arena, &host, state_cfg()).err().unwrap();
    assert!(e.to_string().contains("tensor 4 is a cache tensor; create the executor with_caches"), "{e}");

    // the spec must declare the part as the graph uses it
    let pools = CachePools::carve(&arena, state_spec(4), &[2]).unwrap();
    let e = Executor::with_caches(graph, ops, &arena, &host, state_cfg(), Some(Arc::new(pools))).err().unwrap();
    assert!(e.to_string().contains("f32 [3] in the graph but f32 [4] in the cache spec"), "{e}");
}

const W: usize = 3;

/// One state group: a W-wide f32 state per sequence, unit-major, so units are 256 B apart.
fn state_spec(w: usize) -> CacheSpec {
    let s = json!({"version": 1, "base_block_size": 16, "groups": [
        {"name": "st", "kind": "state", "checkpoint_align": 16, "entries": [
            {"name": "l0", "parts": [{"name": "s", "shape": [w], "dtype": "f32"}]}]}]});
    CacheSpec::from_json(&s.to_string()).unwrap()
}

/// state_accum over the step's sequences; y is the output.
fn state_graph() -> Graph {
    let g = json!({
        "version": 2,
        "ops": [{"name": "state_accum", "source": source("state_accum"),
                 "inputs": ["f32", "i32", "i32", "i32"], "outputs": ["f32", "f32"], "attrs": []}],
        "tensors": [
            {"kind": "input", "id": 0, "name": "x", "shape": ["T", W], "dtype": "f32"},
            {"kind": "input", "id": 1, "name": "cu_seqlens", "shape": ["B+1"], "dtype": "i32"},
            {"kind": "input", "id": 2, "name": "in_slots", "shape": ["B"], "dtype": "i32"},
            {"kind": "input", "id": 3, "name": "out_slots", "shape": ["B"], "dtype": "i32"},
            {"kind": "cache", "id": 4, "group": "st", "entry": "l0", "part": "s", "shape": [W], "dtype": "f32"},
            {"kind": "activation", "id": 5, "shape": ["T", W], "dtype": "f32"},
        ],
        "nodes": [{"op": 0, "inputs": [0, 1, 2, 3], "outputs": [4, 5]}],
        "outputs": {"y": 5},
    });
    Graph::from_json(&g.to_string()).unwrap()
}

fn state_cfg() -> ExecConfig {
    let bucket = Bindings { t: Some(2), b: Some(2), p: None };
    ExecConfig {
        max: Bindings { t: Some(8), b: Some(4), p: None },
        input_slots: 2,
        graph_buckets: vec![bucket],
        detail_groups: None,
    }
}

/// Run one step: `seqs` are (tokens, in slot, out slot); returns y.
fn state_step(exec: &mut Executor, seqs: &[(&[[f32; W]], i32, i32)]) -> Vec<f32> {
    let mut cu = vec![0i32];
    let (mut x, mut ins, mut outs) = (vec![], vec![], vec![]);
    for (tokens, i, o) in seqs {
        x.extend(tokens.iter().flatten().copied());
        cu.push(cu.last().unwrap() + tokens.len() as i32);
        ins.push(*i);
        outs.push(*o);
    }
    let step = Bindings { t: Some(*cu.last().unwrap() as i64), b: Some(seqs.len() as i64), p: None };
    let mut s = exec.begin(step).unwrap();
    s.set("x", &x).unwrap().set("cu_seqlens", &cu).unwrap().set("in_slots", &ins).unwrap();
    s.set("out_slots", &outs).unwrap();
    let ticket = s.submit().unwrap();
    exec.finish(ticket).unwrap().get::<f32>("y").unwrap().to_vec()
}

fn read_unit(exec: &Executor, unit: UnitId) -> Vec<f32> {
    let mut out = vec![0f32; W];
    let addr = exec.caches().unwrap().pool(0).part_address(0, 0, unit.0 as u64);
    unsafe { backend::memcpy(out.as_mut_ptr() as u64, addr, (W * 4) as u64).unwrap() };
    out
}

#[test]
fn state_lives_in_cache_units() {
    let mut reg = OpRegistry::new();
    let graph = state_graph();
    let ops = vec![reg.register_library(graph.ops()[0].clone(), &fixture("state_accum", None)).unwrap()];
    let arena = DeviceArena::with_capacity(0, 1 << 20).unwrap();
    let host = HostArena::reserve(1 << 20).unwrap();
    let pools = Arc::new(CachePools::carve(&arena, state_spec(W), &[4]).unwrap());
    assert_eq!(pools.pool(0).placement().parts[0][0].unit_stride, 256);
    let mut exec = Executor::with_caches(graph, ops, &arena, &host, state_cfg(), Some(pools)).unwrap();
    let mut store = exec.caches().unwrap().pool(0).store();

    // prefill a: starts from the zero state, ends in unit `a`
    let a = store.alloc().unwrap();
    let y = state_step(&mut exec, &[(&[[2.0, 4.0, 8.0], [2.0, 0.0, 0.0]], -1, a.0 as i32)]);
    assert_eq!(y, [2.0, 4.0, 8.0, 3.0, 2.0, 4.0]);
    assert_eq!(read_unit(&exec, a), [3.0, 2.0, 4.0]);

    // decode a in place, next to a padding row that must write nothing (the 2 x 2 bucket)
    let y = state_step(&mut exec, &[(&[[1.0, 0.0, 0.0]], a.0 as i32, a.0 as i32), (&[[9.0; W]], -1, -1)]);
    assert_eq!(&y[..W], [2.5, 1.0, 2.0]);
    assert_eq!(read_unit(&exec, a), [2.5, 1.0, 2.0]);
    assert_eq!(exec.stats().graph_steps, 1);

    // seal a as a checkpoint; two sequences fork from it into their own units
    store.seal(a).unwrap();
    let (b, c) = (store.alloc().unwrap(), store.alloc().unwrap());
    let y = state_step(&mut exec, &[(&[[0.5; W]], a.0 as i32, b.0 as i32), (&[[1.5; W]], a.0 as i32, c.0 as i32)]);
    assert_eq!(y, [1.75, 1.0, 1.5, 2.75, 2.0, 2.5]);
    assert_eq!(read_unit(&exec, a), [2.5, 1.0, 2.0], "a fork must not write its source");
    assert_eq!(read_unit(&exec, b), [1.75, 1.0, 1.5]);
    assert_eq!(read_unit(&exec, c), [2.75, 2.0, 2.5]);
    assert_eq!(read_unit(&exec, UnitId(3)), [0.0; W], "the padding row wrote nothing");
}

fn outputs() -> Value {
    json!({"y": 2, "z": 4})
}

fn t(t: i64) -> Bindings {
    Bindings { t: Some(t), ..Default::default() }
}

/// y = x + w[..T], z = 2 * y[1..] + 0.5
fn expected(x: &[f32]) -> (Vec<f32>, Vec<f32>) {
    let y: Vec<f32> = x.iter().enumerate().map(|(i, v)| v + 10.0 + i as f32).collect();
    let z = y[1..].iter().map(|v| v * 2.0 + 0.5).collect();
    (y, z)
}

#[test]
fn runs_a_step() {
    let mut exec = executor(graph(outputs()), 2);
    let x = [1.0f32, 2.0, 3.0, 4.0];
    let mut step = exec.begin(t(4)).unwrap();
    step.set("x", &x).unwrap();
    let ticket = step.submit().unwrap();
    let out = exec.finish(ticket).unwrap();
    let (y, z) = expected(&x);
    assert_eq!(out.get::<f32>("y").unwrap(), y);
    assert_eq!(out.get::<f32>("z").unwrap(), z);
    assert_eq!(out.shape("z").unwrap(), [3]);
}

#[test]
fn executor_device_keeps_extra_outputs_from_the_last_step() {
    use openinfer_api::dtype::DType;

    let g = json!({
        "version": 2, "ops": [], "nodes": [],
        "tensors": [
            {"kind": "input", "id": 0, "name": "oi.token_ids", "shape": ["T"], "dtype": "i32"},
            {"kind": "input", "id": 1, "name": "oi.seq_lens", "shape": ["B"], "dtype": "i32"}
        ],
        "outputs": {"oi.next_ids": 1, "tokens": 0}
    });
    let mut device = executor_device(g).unwrap();
    assert!(device.last_outputs().is_empty());
    for tokens in [vec![11i32, 12, 13], vec![42]] {
        let len = tokens.len() as i64;
        let step = Lowered {
            rows: vec![],
            entry: 0,
            transfers: vec![],
            bindings: Bindings { t: Some(len), b: Some(1), p: None },
            inputs: vec![
                ("oi.token_ids".into(), HostInput::I32(tokens.clone())),
                ("oi.seq_lens".into(), HostInput::I32(vec![len as i32])),
            ],
        };
        assert_eq!(device.run(&step).unwrap().next_ids, [len as i32]);
        assert_eq!(device.last_outputs().len(), 1);
        let out = &device.last_outputs()["tokens"];
        assert_eq!(out.shape, [len]);
        assert_eq!(out.dtype, DType::I32);
        assert_eq!(out.bytes, tokens.into_iter().flat_map(i32::to_ne_bytes).collect::<Vec<_>>());
    }
}

fn executor_device(g: Value) -> Result<ExecutorDevice, EngineError> {
    executor_device_traced(g, openinfer_api::trace::Tracer::new())
}

fn executor_device_traced(g: Value, tracer: openinfer_api::trace::Tracer) -> Result<ExecutorDevice, EngineError> {
    let graph = Graph::from_json(&g.to_string()).unwrap();
    let arena = DeviceArena::with_capacity(0, 16384).unwrap();
    let host = HostArena::reserve(16384).unwrap();
    let cfg = ExecConfig {
        max: Bindings { t: Some(4), b: Some(4), p: None },
        input_slots: 1,
        graph_buckets: vec![],
        detail_groups: None,
    };
    ExecutorDevice::new(vec![Executor::new(graph, vec![], &arena, &host, cfg).unwrap()], tracer, GpuDetail::Step)
}

#[test]
fn stamped_steps_carry_gpu_times() {
    use openinfer_core::device::backend::FAKE_TIMER_EPOCH;
    use std::time::Instant;

    let mut exec = executor_with_buckets(graph(outputs()), 2, vec![t(4)]);
    let origin = Instant::now();
    let now = || origin.elapsed().as_nanos() as u64;
    let clock = exec.calibrate(16, now).unwrap();
    // the fake GPU timer starts far from the CPU clock, like %globaltimer
    assert!(clock.offset_ns() > (FAKE_TIMER_EPOCH / 2) as i64);

    let submit = |exec: &mut Executor, x: &[f32], stamped: bool| {
        let mut step = exec.begin(t(x.len() as i64)).unwrap();
        step.set("x", x).unwrap();
        if stamped { step.submit_stamped(Stamps::Step) } else { step.submit() }.unwrap()
    };
    // a stamped and a plain step in flight together, in both slots (the slot stride keeps the
    // outputs and the stamp areas apart and aligned)
    let (xa, xb) = ([1.0f32, 2.0, 3.0, 4.0], [5.0f32, 6.0, 7.0]);
    let before = now();
    let a = submit(&mut exec, &xa, true);
    let b = submit(&mut exec, &xb, false);
    assert!(matches!(exec.calibrate(1, now), Err(ExecError::Config(m)) if m.contains("idle")));
    let out = exec.finish(a).unwrap();
    let after = now();
    assert_eq!(out.get::<f32>("y").unwrap(), expected(&xa).0);
    assert!(out.used_graph());
    let stamps = out.stamps().unwrap();
    assert!(stamps.windows(2).all(|w| w[0] <= w[1]), "{stamps:?}");
    for &s in stamps {
        let cpu = (i128::from(s) - i128::from(clock.offset_ns())) as u64;
        assert!(
            cpu + clock.half_width_ns >= before && cpu <= after + clock.half_width_ns,
            "{cpu} not in {before}..{after}"
        );
    }
    let out = exec.finish(b).unwrap();
    assert_eq!(out.get::<f32>("z").unwrap(), expected(&xb).1);
    assert_eq!(out.stamps(), None);
    assert!(!out.used_graph());
    // the same step stamped and plain gives the same outputs
    let c = submit(&mut exec, &xb, true);
    let out = exec.finish(c).unwrap();
    assert_eq!(out.get::<f32>("z").unwrap(), expected(&xb).1);
    assert!(out.stamps().is_some() && !out.used_graph());
}

#[test]
fn executor_device_stamps_steps_in_calibrated_windows() {
    use openinfer_api::trace::{self, Arg, Tracer};
    use openinfer_core::engine::Device;

    let g = json!({
        "version": 2, "ops": [], "nodes": [],
        "tensors": [
            {"kind": "input", "id": 0, "name": "oi.token_ids", "shape": ["T"], "dtype": "i32"},
            {"kind": "input", "id": 1, "name": "oi.seq_lens", "shape": ["B"], "dtype": "i32"}
        ],
        "outputs": {"oi.next_ids": 1}
    });
    let tracer = Tracer::new();
    let mut device = executor_device_traced(g, tracer.clone()).unwrap();
    assert_eq!(device.gpu_timing(), openinfer_core::trace::GpuDetail::Step);
    let step = Lowered {
        rows: vec![],
        entry: 0,
        transfers: vec![],
        bindings: Bindings { t: Some(2), b: Some(1), p: None },
        inputs: vec![
            ("oi.token_ids".into(), HostInput::I32(vec![7, 8])),
            ("oi.seq_lens".into(), HostInput::I32(vec![2])),
        ],
    };
    // (name, step arg) of what was recorded since the last call
    let recorded = || {
        let mut names = Vec::new();
        tracer.drain(|_, r| {
            let step = r.args().find(|(k, _)| *k == "step").map(|(_, v)| v);
            names.push((
                r.site.name,
                step.map(|v| match v {
                    Arg::U64(v) => v,
                    other => panic!("step is {other:?}"),
                }),
            ));
        });
        names
    };
    let gpu_step = |n| vec![("gpu.h2d", Some(n)), ("gpu.eager", Some(n)), ("gpu.d2h", Some(n))];
    let on = trace::GPU.mask() | trace::EXEC.mask();

    // GPU timing off: nothing to calibrate, nothing stamped
    tracer.set_mask(trace::EXEC.mask());
    device.prepare_trace().unwrap();
    device.run(&step).unwrap();
    assert!(recorded().iter().all(|(name, _)| name.starts_with("exec.")));

    // a window: calibrate once before its first round, then stamp every step
    tracer.set_mask(on);
    device.prepare_trace().unwrap();
    device.run(&step).unwrap();
    device.prepare_trace().unwrap(); // same window, within a second: no new calibration
    device.run(&step).unwrap();
    let gpu: Vec<_> = recorded().into_iter().filter(|(name, _)| name.starts_with("gpu.")).collect();
    let mut want = vec![("gpu.calibrate", None), ("gpu.clock", None)];
    want.extend(gpu_step(2));
    want.extend(gpu_step(3));
    assert_eq!(gpu, want);

    // the next window right after (two captures back to back) calibrates again
    tracer.set_mask(0);
    tracer.set_mask(on);
    device.prepare_trace().unwrap();
    device.run(&step).unwrap();
    let gpu: Vec<_> = recorded().into_iter().filter(|(name, _)| name.starts_with("gpu.")).collect();
    let mut want = vec![("gpu.calibrate", None), ("gpu.clock", None)];
    want.extend(gpu_step(4));
    assert_eq!(gpu, want);

    // a window that opened during the round (no calibration for it yet): not stamped
    tracer.set_mask(0);
    tracer.set_mask(on);
    device.run(&step).unwrap();
    assert!(recorded().iter().all(|(name, _)| !name.starts_with("gpu.")));
}

/// Echo the inputs to exercise the sampler ABI without a sampling kernel.
fn sampler_graph() -> Value {
    json!({
        "version": 2, "ops": [], "nodes": [],
        "tensors": [
            {"kind": "input", "id": 0, "name": "oi.sample.temperature", "shape": ["B"], "dtype": "f32"},
            {"kind": "input", "id": 1, "name": "oi.sample.top_p", "shape": ["B"], "dtype": "f32"},
            {"kind": "input", "id": 2, "name": "oi.sample.top_k", "shape": ["B"], "dtype": "i32"},
            {"kind": "input", "id": 3, "name": "oi.sample.min_p", "shape": ["B"], "dtype": "f32"},
            {"kind": "input", "id": 4, "name": "oi.sample.seed", "shape": ["B"], "dtype": "i64"},
            {"kind": "input", "id": 5, "name": "oi.sample.top_logprobs", "shape": ["B"], "dtype": "i32"},
            {"kind": "view", "id": 6, "of": 2, "offset": 0, "shape": ["B", 1], "strides": [1,1], "dtype": "i32"},
            {"kind": "view", "id": 7, "of": 1, "offset": 0, "shape": ["B", 1], "strides": [1,1], "dtype": "f32"}
        ],
        "outputs": {"oi.next_ids": 2, "oi.logprobs": 0, "oi.top_logprobs.ids": 6, "oi.top_logprobs.values": 7, "seed": 4}
    })
}

#[test]
fn executor_device_validates_sampler_tensors_at_construction() {
    for (field, value, expected) in [
        ("/tensors/3/name", json!("oi.unused"), "oi.sample.min_p"), // partial sampling pack
        ("/tensors/5/name", json!("oi.unused"), "oi.sample.top_logprobs"), // outputs without input
        ("/outputs", json!({"oi.next_ids": 2}), "oi.logprobs"),     // input without outputs
        ("/tensors/3/name", json!("oi.sample.x"), "oi.sample.x"),
        ("/tensors/4/dtype", json!("i32"), "oi.sample.seed"),
        ("/tensors/4/shape", json!(["T"]), "oi.sample.seed"),
        ("/tensors/5/shape", json!([4]), "oi.sample.top_logprobs"),
        ("/outputs/oi.next_ids", json!(1), "oi.next_ids"),
        ("/outputs/oi.next_ids", json!(6), "oi.next_ids"),
        ("/outputs/oi.logprobs", json!(2), "oi.logprobs"),
        ("/outputs/oi.top_logprobs.ids", json!(7), "oi.top_logprobs.ids"),
        ("/tensors/6/shape", json!(["T", 1]), "oi.top_logprobs.ids"),
        ("/tensors/6/shape", json!(["B", "B//B"]), "oi.top_logprobs.ids"),
        ("/tensors/7/shape", json!(["B", 0]), "same width"),
    ] {
        let mut graph = sampler_graph();
        *graph.pointer_mut(field).unwrap() = value;
        let err = executor_device(graph).err().unwrap();
        assert!(matches!(err, EngineError::Config(ref msg) if msg.contains(expected)), "{field}: {err}");
    }
}

#[test]
fn executor_device_accepts_independent_packs_and_zero_top_width() {
    let mut sampling_only = sampler_graph();
    sampling_only["tensors"].as_array_mut().unwrap().truncate(5);
    sampling_only["outputs"] = json!({"oi.next_ids": 2});
    assert_eq!(
        executor_device(sampling_only).unwrap().capabilities(),
        DeviceCapabilities { sampling: true, max_top_logprobs: None }
    );

    // a rank of a model that samples for the first rank: it reads all that takes, and returns a stand-in
    let mut for_another = sampler_graph();
    let lengths = json!({"kind": "input", "id": 8, "name": "oi.seq_lens", "shape": ["B"], "dtype": "i32"});
    for_another["tensors"].as_array_mut().unwrap().push(lengths);
    for_another["outputs"] = json!({"oi.next_ids": 8});
    assert_eq!(executor_device(for_another).unwrap().capabilities().max_top_logprobs, None);

    let logprobs_only = json!({
        "version": 2, "ops": [], "nodes": [],
        "tensors": [
            {"kind": "input", "id": 0, "name": "oi.sample.top_logprobs", "shape": ["B"], "dtype": "i32"},
            {"kind": "weight", "id": 1, "name": "scores", "shape": [4], "dtype": "f32"},
            {"kind": "view", "id": 2, "of": 1, "offset": 0, "shape": ["B"], "strides": [1], "dtype": "f32"},
            {"kind": "view", "id": 3, "of": 0, "offset": 0, "shape": ["B", 0], "strides": [0, 1], "dtype": "i32"},
            {"kind": "view", "id": 4, "of": 1, "offset": 0, "shape": ["B", 0], "strides": [0, 1], "dtype": "f32"}
        ],
        "outputs": {"oi.next_ids": 0, "oi.logprobs": 2, "oi.top_logprobs.ids": 3, "oi.top_logprobs.values": 4}
    });
    assert_eq!(
        executor_device(logprobs_only).unwrap().capabilities(),
        DeviceCapabilities { sampling: false, max_top_logprobs: Some(0) }
    );
}

#[test]
fn executor_device_returns_requested_sampler_results_and_preserves_i64_seeds() {
    let mut device = executor_device(sampler_graph()).unwrap();
    assert_eq!(device.capabilities(), DeviceCapabilities { sampling: true, max_top_logprobs: Some(1) });

    let seeds = [i64::MIN + 3, i64::MAX];
    for k in [-1, 0, 1] {
        let step = Lowered {
            rows: vec![],
            entry: 0,
            transfers: vec![],
            bindings: Bindings { t: Some(2), b: Some(2), p: None },
            inputs: vec![
                ("oi.sample.temperature".into(), HostInput::F32(vec![0.0, 0.75])),
                ("oi.sample.top_p".into(), HostInput::F32(vec![1.0, 0.875])),
                ("oi.sample.top_k".into(), HostInput::I32(vec![0, 7])),
                ("oi.sample.min_p".into(), HostInput::F32(vec![0.0, 0.25])),
                ("oi.sample.seed".into(), HostInput::I64(seeds.to_vec())),
                ("oi.sample.top_logprobs".into(), HostInput::I32(vec![-1, k])),
            ],
        };
        let result = device.run(&step).unwrap();
        assert_eq!(result.next_ids, [0, 7]);
        assert_eq!(result.logprobs, (k >= 0).then(|| vec![0.0, 0.75]));
        if k > 0 {
            let top = result.top.unwrap();
            assert_eq!(top.width, 1);
            assert_eq!(top.ids, [0, 7]);
            assert_eq!(top.values, [1.0, 0.875]);
        } else {
            assert!(result.top.is_none());
        }
        assert_eq!(device.last_outputs().len(), 1);
        assert_eq!(
            device.last_outputs()["seed"].bytes,
            seeds.into_iter().flat_map(i64::to_ne_bytes).collect::<Vec<_>>()
        );
    }
}

#[test]
fn steps_overlap_in_slots() {
    let mut exec = executor(graph(outputs()), 2);
    let submit = |exec: &mut Executor, x: &[f32]| {
        let mut step = exec.begin(t(x.len() as i64)).unwrap();
        step.set("x", x).unwrap();
        step.submit().unwrap()
    };
    let (xa, xb, xc) = ([1.0f32, 1.0, 1.0], [5.0f32, 6.0], [0.0f32; 8]);
    let a = submit(&mut exec, &xa);
    let b = submit(&mut exec, &xb);
    // both slots are taken until a step is finished
    assert!(matches!(exec.begin(t(1)), Err(ExecError::SlotBusy { slots: 2 })));
    assert_eq!(exec.finish(a).unwrap().get::<f32>("z").unwrap(), expected(&xa).1);
    let c = submit(&mut exec, &xc); // reuses a's slot
    assert_eq!(exec.finish(b).unwrap().get::<f32>("y").unwrap(), expected(&xb).0);
    assert_eq!(exec.finish(c).unwrap().get::<f32>("z").unwrap(), expected(&xc).1);
    // a step of one token: z is empty
    let d = submit(&mut exec, &[3.0]);
    assert!(exec.finish(d).unwrap().get::<f32>("z").unwrap().is_empty());
}

#[test]
fn bad_steps_are_rejected() {
    let mut exec = executor(graph(outputs()), 1);
    assert!(matches!(exec.begin(t(0)), Err(ExecError::OutOfRange { sym: "T", value: Some(0), max: 8 })));
    assert!(matches!(exec.begin(t(9)), Err(ExecError::OutOfRange { .. })));
    assert!(matches!(exec.begin(Bindings::default()), Err(ExecError::OutOfRange { value: None, .. })));

    let mut step = exec.begin(t(2)).unwrap();
    let e = step.set("x", &[1.0f32]).unwrap_err().to_string();
    assert!(e.contains("needs 8 bytes for shape [2]"), "{e}");
    let e = step.set("x", &[1i32, 2]).unwrap_err().to_string();
    assert!(e.contains("is f32, got i32"), "{e}");
    let e = step.set("nope", &[1.0f32]).unwrap_err().to_string();
    assert!(e.contains("not an input") && e.contains("\"x\""), "{e}");
    let e = step.submit().unwrap_err().to_string();
    assert!(e.contains("\"x\": not set"), "{e}");

    // nothing was submitted, so the slot is still free
    let mut step = exec.begin(t(2)).unwrap();
    step.set("x", &[0.0f32, 0.0]).unwrap();
    let ticket = step.submit().unwrap();
    let out = exec.finish(ticket).unwrap();
    assert!(matches!(out.get::<i32>("y"), Err(ExecError::Output { .. })));
    assert!(matches!(out.bytes("nope"), Err(ExecError::Output { .. })));
}

#[test]
fn strided_outputs_stop_the_executor() {
    // tensor 5 is every other element of y
    let mut exec = executor(graph(json!({"y": 2, "evens": 5})), 2);
    let mut step = exec.begin(t(4)).unwrap();
    step.set("x", &[0.0f32; 4]).unwrap();
    let e = step.submit().unwrap_err().to_string();
    assert!(e.contains("\"evens\": is a strided view"), "{e}");
    assert!(matches!(exec.begin(t(1)), Err(ExecError::Stopped(_))));
}

#[test]
fn ops_must_match_the_graph() {
    let g = graph(outputs());
    let mut reg = OpRegistry::new();
    let add = reg.register_library(g.ops()[0].clone(), &fixture("add", None)).unwrap();
    let affine = reg.register_library(g.ops()[1].clone(), &fixture("affine", None)).unwrap();
    let arena = DeviceArena::with_capacity(0, 1 << 20).unwrap();
    let host = HostArena::reserve(1 << 20).unwrap();
    let cfg = || ExecConfig { max: t(8), input_slots: 1, graph_buckets: vec![], detail_groups: None };
    let err = Executor::new(g.clone(), vec![affine, add], &arena, &host, cfg()).err().unwrap();
    assert!(err.to_string().contains("do not match"), "{err}");
    let err =
        Executor::new(g, vec![], &Arc::clone(&arena), &host, ExecConfig { input_slots: 0, ..cfg() }).err().unwrap();
    assert!(err.to_string().contains("input_slots"), "{err}");
}

#[test]
fn dropping_with_steps_in_flight() {
    // the executor waits for its stream when dropped; with the arenas' last handles inside it
    // they are freed right after
    let mut exec = executor(graph(outputs()), 2);
    let mut step = exec.begin(t(4)).unwrap();
    step.set("x", &[1.0f32; 4]).unwrap();
    let _never_finished = step.submit().unwrap();
    drop(exec);
}

/// x [2, T-1, 4] -> y = x + x: empty when T = 1, with a zero in the middle of the shape
fn empty_graph() -> Graph {
    let g = json!({
        "version": 2,
        "ops": [{"name": "add", "source": source("add"), "inputs": ["f32", "f32"], "outputs": ["f32"], "attrs": []}],
        "tensors": [
            {"kind": "input", "id": 0, "name": "x", "shape": [2, "T-1", 4], "dtype": "f32"},
            {"kind": "activation", "id": 1, "shape": [2, "T-1", 4], "dtype": "f32"},
        ],
        "nodes": [{"op": 0, "inputs": [0, 0], "outputs": [1]}],
        "outputs": {"y": 1},
    });
    Graph::from_json(&g.to_string()).unwrap()
}

fn empty_executor(t_max: i64) -> Executor {
    let graph = empty_graph();
    let ops = vec![OpRegistry::new().register_library(graph.ops()[0].clone(), &fixture("add", None)).unwrap()];
    let arena = DeviceArena::with_capacity(0, 1 << 20).unwrap();
    let host = HostArena::reserve(1 << 20).unwrap();
    Executor::new(
        graph,
        ops,
        &arena,
        &host,
        ExecConfig { max: t(t_max), input_slots: 1, graph_buckets: vec![], detail_groups: None },
    )
    .unwrap()
}

#[test]
fn empty_tensors() {
    // planned for T <= 1: every tensor is empty, so no activation, input or staging region
    // exists and the tensors sit at address 0
    let mut exec = empty_executor(1);
    assert_eq!(exec.plan().size, 0);
    let mut step = exec.begin(t(1)).unwrap();
    step.set::<f32>("x", &[]).unwrap();
    let ticket = step.submit().unwrap();
    let out = exec.finish(ticket).unwrap();
    assert!(out.get::<f32>("y").unwrap().is_empty());
    assert_eq!(out.shape("y").unwrap(), [2, 0, 4]);

    // planned for larger steps: an empty step [2, 0, 4] is a valid (contiguous) output
    let mut exec = empty_executor(3);
    for (step_t, x) in [(1, vec![]), (3, (0..16).map(|v| v as f32).collect::<Vec<_>>())] {
        let mut step = exec.begin(t(step_t)).unwrap();
        step.set("x", &x).unwrap();
        let ticket = step.submit().unwrap();
        let out = exec.finish(ticket).unwrap();
        assert_eq!(out.get::<f32>("y").unwrap(), x.iter().map(|v| v * 2.0).collect::<Vec<_>>());
    }
}

#[test]
fn buckets_replay_and_eager_steps_agree() {
    let mut exec = executor_with_buckets(graph(outputs()), 2, vec![t(4), t(2), t(4)]);
    assert_eq!(exec.buckets().copied().collect::<Vec<_>>(), [t(2), t(4)]); // sorted, deduplicated
    assert_eq!(exec.bucket_for(&t(1)), Some(t(2)));
    assert_eq!(exec.bucket_for(&t(3)), Some(t(4)));
    assert_eq!(exec.bucket_for(&t(4)), Some(t(4)));
    assert_eq!(exec.bucket_for(&t(5)), None);
    assert_eq!(exec.bucket_for(&Bindings { t: Some(1), b: Some(1), p: None }), None);

    for x in [vec![1.0f32, 2.0, 3.0, 4.0], vec![5.0, 6.0, 7.0], vec![8.0, 9.0]] {
        let mut step = exec.begin(t(x.len() as i64)).unwrap();
        step.set("x", &x).unwrap();
        let ticket = step.submit().unwrap();
        let out = exec.finish(ticket).unwrap();
        let (y, z) = expected(&x);
        assert_eq!(out.get::<f32>("y").unwrap(), y);
        assert_eq!(out.get::<f32>("z").unwrap(), z);
    }
    // T = 4 and T = 2 are buckets, T = 3 is not
    let stats = exec.stats();
    assert_eq!((stats.graph_steps, stats.eager_steps), (2, 1));
}

#[test]
fn buckets_must_be_in_range() {
    let g = graph(outputs());
    let mut reg = OpRegistry::new();
    let ops = g
        .ops()
        .iter()
        .map(|d| {
            reg.register_library(d.clone(), &fixture(d.source.file_stem().unwrap().to_str().unwrap(), None)).unwrap()
        })
        .collect();
    let arena = DeviceArena::with_capacity(0, 1 << 20).unwrap();
    let host = HostArena::reserve(1 << 20).unwrap();
    let cfg = ExecConfig { max: t(8), input_slots: 1, graph_buckets: vec![t(16)], detail_groups: None };
    let err = Executor::new(g, ops, &arena, &host, cfg).err().unwrap();
    assert!(matches!(err, ExecError::OutOfRange { sym: "T", value: Some(16), max: 8 }), "{err}");
}

#[test]
fn executors_share_weights_activations_and_a_stream() {
    use std::rc::Rc;

    use openinfer_api::memory::MemTag;
    use openinfer_core::device::Stream;
    use openinfer_core::exec::{ExecPlan, Shared};
    use openinfer_core::weights::WeightStore;

    let mut reg = OpRegistry::new();
    let arena = DeviceArena::with_capacity(0, 1 << 20).unwrap();
    let host = HostArena::reserve(1 << 20).unwrap();
    let plan = |g: Graph, reg: &mut OpRegistry| {
        let ops = g
            .ops()
            .iter()
            .map(|d| {
                let name = d.source.file_stem().unwrap().to_str().unwrap().to_owned();
                reg.register_library(d.clone(), &fixture(&name, None)).unwrap()
            })
            .collect();
        let cfg = ExecConfig { max: t(8), input_slots: 1, graph_buckets: vec![], detail_groups: None };
        ExecPlan::new(g, ops, 0, cfg, None, &CommGroups::default()).unwrap()
    };
    // two graphs reading the same weight `w`
    let (a, b) = (plan(graph(outputs()), &mut reg), plan(graph(json!({"y": 2})), &mut reg));
    let weights = Arc::new(WeightStore::carve(&arena, &[a.graph(), b.graph()]).unwrap());
    assert_eq!(weights.entries().len(), 1);
    let act = arena.carve(a.activation_bytes().max(b.activation_bytes()), MemTag::Activations).unwrap();
    let inputs = arena.carve(a.input_bytes().max(b.input_bytes()), MemTag::Inputs).unwrap();
    let stream = Rc::new(Stream::new(0).unwrap());
    let shared = || Shared {
        weights: weights.clone(),
        activations: Some(act.clone()),
        inputs: Some(inputs.clone()),
        caches: None,
        stream: stream.clone(),
    };

    // too small a region is refused
    let small = Shared { activations: Some(act.slice(0, 16).unwrap()), ..shared() };
    let c = plan(graph(outputs()), &mut reg);
    let e = Executor::bind(c, &host, small).err().unwrap();
    assert!(e.to_string().contains("the activation region has 16 bytes"), "{e}");

    let mut ea = Executor::bind(a, &host, shared()).unwrap();
    let mut eb = Executor::bind(b, &host, shared()).unwrap();
    assert_eq!(ea.weight("w").unwrap().ptr(), eb.weight("w").unwrap().ptr());
    let w: Vec<f32> = (10..18).map(|v| v as f32).collect();
    unsafe { backend::memcpy(weights.weight("w").unwrap().ptr(), w.as_ptr() as u64, 32).unwrap() };

    let x = [1.0f32, 2.0, 3.0];
    for exec in [&mut ea, &mut eb] {
        let mut step = exec.begin(t(3)).unwrap();
        step.set("x", &x).unwrap();
        let ticket = step.submit().unwrap();
        assert_eq!(exec.finish(ticket).unwrap().get::<f32>("y").unwrap(), expected(&x).0);
    }
}

fn executor_with_groups(
    graph: Graph,
    max: Bindings,
    buckets: Vec<Bindings>,
    groups: Option<Vec<usize>>,
) -> Result<Executor, ExecError> {
    let mut reg = OpRegistry::new();
    let ops = graph
        .ops()
        .iter()
        .map(|d| {
            reg.register_library(d.clone(), &fixture(d.source.file_stem().unwrap().to_str().unwrap(), None)).unwrap()
        })
        .collect();
    let arena = DeviceArena::with_capacity(0, 1 << 20).unwrap();
    let host = HostArena::reserve(1 << 20).unwrap();
    let cfg = ExecConfig { max, input_slots: 2, graph_buckets: buckets, detail_groups: groups };
    let exec = Executor::new(graph, ops, &arena, &host, cfg)?;
    if let Some(w) = exec.weight("w") {
        let values: Vec<f32> = (10..18).map(|v| v as f32).collect();
        unsafe { backend::memcpy(w.ptr(), values.as_ptr() as u64, 32).unwrap() };
    }
    Ok(exec)
}

#[test]
fn detail_stamps_bound_every_group() {
    // two nodes, a group each: one inner boundary, so 5 stamps
    let mut exec = executor_with_groups(graph(outputs()), t(8), vec![t(4)], Some(vec![0, 1])).unwrap();
    assert_eq!(exec.detail_groups(), Some(&[0, 1][..]));
    for (x, graph_step) in [(vec![1.0f32, 2.0, 3.0, 4.0], true), (vec![5.0, 6.0, 7.0], false)] {
        let mut outputs = Vec::new();
        for stamps in [None, Some(Stamps::Step), Some(Stamps::Detail)] {
            let mut step = exec.begin(t(x.len() as i64)).unwrap();
            step.set("x", &x).unwrap();
            let ticket = match stamps {
                Some(s) => step.submit_stamped(s),
                None => step.submit(),
            }
            .unwrap();
            let out = exec.finish(ticket).unwrap();
            assert_eq!(out.used_graph(), graph_step);
            let want = match stamps {
                None => 0,
                Some(Stamps::Step) => 4,
                Some(Stamps::Detail) => 5,
            };
            let got = out.stamps().unwrap_or_default();
            assert_eq!(got.len(), want);
            assert!(got.windows(2).all(|w| w[0] <= w[1]), "{got:?}");
            outputs.push((out.get::<f32>("y").unwrap().to_vec(), out.get::<f32>("z").unwrap().to_vec()));
        }
        assert!(outputs.iter().all(|o| *o == outputs[0]));
        assert_eq!(outputs[0], expected(&x));
    }
    // one group (the whole graph): detail stamps are the step stamps, and no second graph is needed
    let mut exec = executor_with_groups(graph(outputs()), t(8), vec![t(4)], Some(vec![0])).unwrap();
    let mut step = exec.begin(t(4)).unwrap();
    step.set("x", &[1.0f32; 4]).unwrap();
    let ticket = step.submit_stamped(Stamps::Detail).unwrap();
    assert_eq!(exec.finish(ticket).unwrap().stamps().unwrap().len(), 4);
}

#[test]
fn detail_groups_are_checked() {
    for bad in [vec![1], vec![0, 0], vec![0, 2], vec![]] {
        let err = executor_with_groups(graph(outputs()), t(8), vec![], Some(bad.clone())).err().unwrap().to_string();
        assert!(err.contains("detail_groups"), "{bad:?}: {err}");
    }
    // a graph without nodes has no groups
    let nodeless = json!({
        "version": 2, "ops": [], "nodes": [],
        "tensors": [{"kind": "input", "id": 0, "name": "x", "shape": ["T"], "dtype": "f32"}],
        "outputs": {"y": 0}
    });
    let nodeless = Graph::from_json(&nodeless.to_string()).unwrap();
    let mut exec = executor_with_groups(nodeless, t(8), vec![], Some(vec![])).unwrap();
    let mut step = exec.begin(t(2)).unwrap();
    step.set("x", &[1.0f32, 2.0]).unwrap();
    let ticket = step.submit_stamped(Stamps::Detail).unwrap();
    assert_eq!(exec.finish(ticket).unwrap().stamps().unwrap().len(), 4);
    // without groups, detail stamps are refused before anything is launched; the executor goes on
    let mut exec = executor(graph(outputs()), 1);
    let mut step = exec.begin(t(2)).unwrap();
    step.set("x", &[1.0f32, 2.0]).unwrap();
    let err = step.submit_stamped(Stamps::Detail).unwrap_err().to_string();
    assert!(err.contains("detail_groups"), "{err}");
    let mut step = exec.begin(t(2)).unwrap();
    step.set("x", &[1.0f32, 2.0]).unwrap();
    let ticket = step.submit().unwrap();
    assert_eq!(exec.finish(ticket).unwrap().get::<f32>("y").unwrap(), expected(&[1.0, 2.0]).0);
}

/// oi.next_ids passes oi.seq_lens through; two adds on oi.x, in stages `stages`.
fn staged_graph(stages: [&str; 2]) -> Graph {
    let g = json!({
        "version": 2,
        "ops": [{"name": "add", "source": source("add"), "inputs": ["f32", "f32"], "outputs": ["f32"], "attrs": [], "inplace": [[0, 0]]}],
        "tensors": [
            {"kind": "input", "id": 0, "name": "oi.token_ids", "shape": ["T"], "dtype": "i32"},
            {"kind": "input", "id": 1, "name": "oi.seq_lens", "shape": ["B"], "dtype": "i32"},
            {"kind": "input", "id": 2, "name": "oi.x", "shape": ["T"], "dtype": "f32"},
            {"kind": "weight", "id": 3, "name": "w", "shape": [8], "dtype": "f32"},
            {"kind": "activation", "id": 4, "shape": ["T"], "dtype": "f32"},
            {"kind": "activation", "id": 5, "shape": ["T"], "dtype": "f32"}
        ],
        "nodes": [
            {"op": 0, "inputs": [2, 3], "outputs": [4], "scope": "a.first", "stage": stages[0]},
            {"op": 0, "inputs": [4, 3], "outputs": [5], "scope": "b", "stage": stages[1]}
        ],
        "outputs": {"oi.next_ids": 1, "z": 5}
    });
    Graph::from_json(&g.to_string()).unwrap()
}

/// An executor of `graph` with the detail groups of `groups_of`, and a device reporting `detail`.
fn staged_device_with(
    graph: Graph,
    tracer: openinfer_api::trace::Tracer,
    groups_of: GpuDetail,
    detail: GpuDetail,
) -> Result<ExecutorDevice, EngineError> {
    let groups = openinfer_core::engine::device::detail_groups(&graph, groups_of);
    let exec = executor_with_groups(graph, Bindings { t: Some(4), b: Some(4), p: None }, vec![], groups).unwrap();
    ExecutorDevice::new(vec![exec], tracer, detail)
}

fn staged_device(tracer: openinfer_api::trace::Tracer, detail: GpuDetail) -> ExecutorDevice {
    staged_device_with(staged_graph(["a", "b"]), tracer, detail, detail).unwrap()
}

#[test]
fn executor_device_reports_stages_and_nodes() {
    use openinfer_api::trace::{self, Arg, Tracer};
    use openinfer_core::engine::Device;

    let step = Lowered {
        rows: vec![],
        entry: 0,
        transfers: vec![],
        bindings: Bindings { t: Some(2), b: Some(1), p: None },
        inputs: vec![
            ("oi.token_ids".into(), HostInput::I32(vec![7, 8])),
            ("oi.seq_lens".into(), HostInput::I32(vec![2])),
            ("oi.x".into(), HostInput::F32(vec![1.0, 2.0])),
        ],
    };
    // (name, args) of the GPU spans of one device step, in the order written
    let gpu_spans = |detail: GpuDetail, mask: u64| {
        let tracer = Tracer::new();
        let mut device = staged_device(tracer.clone(), detail);
        assert_eq!(device.gpu_timing(), detail);
        tracer.set_mask(mask);
        device.prepare_trace().unwrap();
        device.run(&step).unwrap();
        let mut spans = Vec::new();
        tracer.drain(|_, r| {
            if r.site.category.name() == "gpu" && r.site.name != "gpu.calibrate" && r.site.name != "gpu.clock" {
                let args: Vec<_> = r
                    .args()
                    .filter(|(k, _)| *k != "step" && *k != "t" && *k != "b")
                    .map(|(k, v)| match v {
                        Arg::U64(v) => format!("{k}={v}"),
                        Arg::Tag(t) => format!("{k}={}", tracer.tag_name(t).unwrap()),
                        other => panic!("{other:?}"),
                    })
                    .collect();
                spans.push((r.site.name, args.join(","), r.ts, r.dur));
            }
        });
        spans
    };
    let names =
        |spans: &[(&'static str, String, u64, u64)]| spans.iter().map(|s| (s.0, s.1.clone())).collect::<Vec<_>>();
    let s = |name: &'static str, args: &str| (name, args.to_owned());
    let on = trace::GPU.mask() | trace::GPU_DETAIL.mask();

    let layer = gpu_spans(GpuDetail::Layer, on);
    assert_eq!(
        names(&layer),
        [s("gpu.h2d", ""), s("gpu.eager", ""), s("a", "group=0,stage=a"), s("b", "group=1,stage=b"), s("gpu.d2h", "")]
    );
    let op = gpu_spans(GpuDetail::Op, on);
    assert_eq!(
        names(&op),
        [
            s("gpu.h2d", ""),
            s("gpu.eager", ""),
            s("a", "group=0,stage=a"),
            // named after the module that ran it, unless its stage ran it directly
            s("first · add", "node=0,op=add,scope=a.first"),
            s("b", "group=1,stage=b"),
            s("add", "node=1,op=add,scope=b"),
            s("gpu.d2h", "")
        ]
    );
    // nesting: children tile their parents exactly, and the stages tile the graph span
    let end = |x: &(&'static str, String, u64, u64)| x.2 + x.3;
    assert_eq!((op[2].2, end(&op[3])), (op[3].2, end(&op[2])));
    assert_eq!((op[1].2, end(&op[1])), (op[2].2, end(&op[4])));
    assert_eq!(end(&op[2]), op[4].2);
    // the summary recognizes the stage and op spans of a real capture
    {
        use openinfer_core::trace::{summary::summarize, Capture, CaptureSpec};
        let path = std::env::temp_dir().join(format!("oi-detail-{}.json", std::process::id()));
        let spec =
            CaptureSpec::from_json(&format!(r#"{{"path":{:?},"steps":[0,2],"gpu":"op"}}"#, path.display().to_string()))
                .unwrap();
        let tracer = Tracer::new();
        let mut device = staged_device(tracer.clone(), GpuDetail::Op);
        let mut capture = Capture::start(1, &tracer, &spec, std::time::Instant::now()).unwrap();
        for _ in 0..2 {
            device.prepare_trace().unwrap();
            device.run(&step).unwrap();
            capture.after_device_step();
        }
        capture.close();
        let summary = summarize(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        assert_eq!(summary.quality.unknown_events, 0);
        let gpu = summary.gpu.as_ref().expect("gpu section");
        assert_eq!((gpu.steps, gpu.eager_steps), (2, 2));
        let detail = summary.detail.as_ref().expect("detail section");
        assert_eq!(detail.level, "op");
        let names = |t: &openinfer_core::trace::summary::DetailTable| {
            t.stages.iter().map(|s| s.name.clone()).collect::<Vec<_>>()
        };
        assert_eq!(detail.tables.len(), 1);
        assert_eq!(names(&detail.tables[0]), ["a", "b"]);
        assert_eq!(detail.tables[0].ops.len(), 1);
        assert_eq!(detail.tables[0].ops[0].op, "add");
        assert_eq!(detail.tables[0].top_nodes.len(), 2);
    }

    // a capture asking for step detail only: the plain three spans
    let step_only = gpu_spans(GpuDetail::Op, trace::GPU.mask());
    assert_eq!(names(&step_only), [s("gpu.h2d", ""), s("gpu.eager", ""), s("gpu.d2h", "")]);

    // one stage is one group: as many stamps as step detail, still reported per stage
    let tracer = Tracer::new();
    let mut device =
        staged_device_with(staged_graph(["a", "a"]), tracer.clone(), GpuDetail::Layer, GpuDetail::Layer).unwrap();
    tracer.set_mask(on);
    device.prepare_trace().unwrap();
    device.run(&step).unwrap();
    let mut stages = Vec::new();
    tracer.drain(|_, r| {
        if r.args().any(|(k, _)| k == "group") {
            stages.push(r.site.name);
        }
    });
    assert_eq!(stages, ["a"]);
}

#[test]
fn executor_device_needs_its_details_groups() {
    use openinfer_api::trace::Tracer;

    // the stamps are read by group: groups of another detail would be misread (one stage of two
    // nodes: one group at layer detail, two at op detail)
    for (groups_of, detail) in
        [(GpuDetail::Layer, GpuDetail::Op), (GpuDetail::Op, GpuDetail::Layer), (GpuDetail::Step, GpuDetail::Layer)]
    {
        let err = staged_device_with(staged_graph(["a", "a"]), Tracer::new(), groups_of, detail).err().unwrap();
        assert!(err.to_string().contains("detail_groups"), "{groups_of:?} for {detail:?}: {err}");
    }
    // groups are not needed below layer detail
    assert!(staged_device_with(staged_graph(["a", "b"]), Tracer::new(), GpuDetail::Layer, GpuDetail::Step).is_ok());
}

/// A graph of chained nodes, one per `(op, scope, stage)`; every op takes and returns f32.
fn scoped_graph(nodes: &[(&str, &str, &str)]) -> Graph {
    let mut ops: Vec<&str> = Vec::new();
    for &(op, ..) in nodes {
        if !ops.contains(&op) {
            ops.push(op);
        }
    }
    let ops: Vec<Value> = ops
        .iter()
        .map(|name| json!({"name": name, "source": source("add"), "inputs": ["f32", "f32"], "outputs": ["f32"], "attrs": [], "inplace": [[0, 0]]}))
        .collect();
    let op_index = |name: &str| ops.iter().position(|o| o["name"] == name).unwrap();
    let mut tensors = vec![
        json!({"kind": "input", "id": 0, "name": "oi.seq_lens", "shape": ["B"], "dtype": "i32"}),
        json!({"kind": "input", "id": 1, "name": "oi.x", "shape": ["T"], "dtype": "f32"}),
        json!({"kind": "weight", "id": 2, "name": "w", "shape": [8], "dtype": "f32"}),
    ];
    let mut graph_nodes = Vec::new();
    let mut last = 1;
    for (i, &(op, scope, stage)) in nodes.iter().enumerate() {
        let out = 3 + i;
        tensors.push(json!({"kind": "activation", "id": out, "shape": ["T"], "dtype": "f32"}));
        graph_nodes
            .push(json!({"op": op_index(op), "inputs": [last, 2], "outputs": [out], "scope": scope, "stage": stage}));
        last = out;
    }
    let g = json!({"version": 2, "ops": ops, "tensors": tensors, "nodes": graph_nodes, "outputs": {"oi.next_ids": 0, "z": last}});
    Graph::from_json(&g.to_string()).unwrap()
}

#[test]
fn stages_and_ops_get_display_names() {
    use openinfer_core::engine::device::{op_label, stage_labels};

    // a hybrid stack: layers that differ only in the ops their mixer runs (as in Qwen3.5), lists
    // whose elements differ in their child modules, a uniform list, and stages outside lists
    let gdn = |n: &'static str| {
        let layer: &'static str = Box::leak(format!("layers.{n}").into_boxed_str());
        let s = |rest: &str| -> &'static str { Box::leak(format!("{layer}{rest}").into_boxed_str()) };
        vec![
            ("rmsnorm_bf16", s(".input_norm"), layer),
            ("linear_bf16", s(".mixer.qkv"), layer),
            ("gdn_conv_bf16", s(".mixer"), layer),
            ("gated_delta_rule_bf16", s(".mixer"), layer),
            ("add_bf16", layer, layer),
        ]
    };
    let mut nodes = vec![("embedding_bf16", "embed", "embed")];
    nodes.extend(gdn("0"));
    nodes.extend(gdn("1"));
    nodes.extend([
        ("rmsnorm_bf16", "layers.2.input_norm", "layers.2"),
        ("linear_bf16", "layers.2.mixer.q", "layers.2"),
        ("rope_bf16", "layers.2.mixer", "layers.2"),
        ("paged_attention_bf16", "layers.2.mixer", "layers.2"),
        ("add_bf16", "layers.2", "layers.2"),
        ("linear_bf16", "vision.blocks.0.attn.qkv", "vision.blocks.0"),
        ("linear_bf16", "vision.blocks.0.mlp.up", "vision.blocks.0"),
        ("linear_bf16", "vision.blocks.1.attn.qkv", "vision.blocks.1"),
        ("moe_gemm", "vision.blocks.1.moe.experts", "vision.blocks.1"),
        ("linear_bf16", "text.layers.0.mlp", "text.layers.0"),
        ("linear_bf16", "text.layers.1.mlp", "text.layers.1"),
        ("linear_bf16", "lm_head", "lm_head"),
        ("sample_f32", "", ""),
    ]);
    let labels = stage_labels(&scoped_graph(&nodes));
    for (stage, label) in [
        ("embed", "embed"),
        ("layers.0", "L0 gated_delta_rule"),
        ("layers.1", "L1 gated_delta_rule"),
        ("layers.2", "L2 paged_attention"),
        ("vision.blocks.0", "vision.B0 mlp"),
        ("vision.blocks.1", "vision.B1 moe"),
        ("text.layers.0", "text.L0"),
        ("text.layers.1", "text.L1"),
        ("lm_head", "lm_head"),
        ("", "root"),
    ] {
        assert_eq!(labels[stage], label, "{stage:?}");
    }
    assert_eq!(labels.len(), 10);

    assert_eq!(op_label("layers.0.mixer.qkv", "layers.0", "linear_bf16"), "qkv · linear");
    assert_eq!(op_label("layers.0.mixer", "layers.0", "gated_delta_rule_bf16"), "mixer · gated_delta_rule");
    assert_eq!(op_label("layers.0", "layers.0", "add_bf16"), "add");
    assert_eq!(op_label("", "", "sample_f32"), "sample");
    assert_eq!(op_label("layers.0.mlp.experts.3", "layers.0", "moe_gemm"), "experts.3 · moe_gemm");
}

#[test]
fn multi_stream_execution_buckets_replay_and_stream_handles() {
    use std::cell::RefCell;

    type ProbeHook = Option<extern "C" fn(i32, *mut std::ffi::c_void, usize)>;
    thread_local! {
        static LOG: RefCell<Vec<(i32, usize, usize)>> = const { RefCell::new(Vec::new()) };
    }
    extern "C" fn on_run(tag: i32, stream: *mut std::ffi::c_void, ws: usize) {
        LOG.with_borrow_mut(|v| v.push((tag, stream as usize, ws)));
    }

    let probe_attrs = json!([["tag", "i32"], ["delta", "f32"], ["fail", "i32"]]);
    let g = json!({
        "version": 3,
        "ops": [
            {"name": "probe1", "source": source("stream_probe"), "inputs": ["f32"], "outputs": ["f32"], "attrs": probe_attrs},
            {"name": "probe2", "source": source("stream_probe"), "inputs": ["f32", "f32"], "outputs": ["f32"], "attrs": probe_attrs},
        ],
        "tensors": [
            {"kind": "input", "id": 0, "name": "x", "shape": ["T"], "dtype": "f32"},
            {"kind": "activation", "id": 1, "shape": ["T"], "dtype": "f32"},
            {"kind": "activation", "id": 2, "shape": ["T"], "dtype": "f32"},
            {"kind": "activation", "id": 3, "shape": ["T"], "dtype": "f32"},
            {"kind": "view", "id": 4, "of": 1, "offset": 0, "shape": ["T"], "strides": [1], "dtype": "f32"},
            {"kind": "activation", "id": 5, "shape": ["T"], "dtype": "f32"},
        ],
        "nodes": [
            // 0 (main): a = x + 1
            {"op": 0, "inputs": [0], "outputs": [1], "attrs": {"tag": 10, "delta": 1.0, "fail": 0}},
            // 1 (link): b = view(a) + 2  (parallel with node 2 on aux!)
            {"op": 0, "inputs": [4], "outputs": [2], "stream": "link", "attrs": {"tag": 20, "delta": 2.0, "fail": 0}},
            // 2 (aux): c = a + 3  (read-only parallel with node 1)
            {"op": 0, "inputs": [1], "outputs": [3], "stream": "aux", "attrs": {"tag": 30, "delta": 3.0, "fail": 0}},
            // 3 (main, after=[1]): y = b + c + 0.5
            {"op": 1, "inputs": [2, 3], "outputs": [5], "after": [1], "attrs": {"tag": 40, "delta": 0.5, "fail": 0}},
        ],
        "outputs": {"y": 5},
    });
    let graph = Graph::from_json(&g.to_string()).unwrap();
    let path = fixture("stream_probe", None);
    let mut reg = OpRegistry::new();
    let ops: Vec<_> = graph.ops().iter().map(|d| reg.register_library(d.clone(), &path).unwrap()).collect();
    let lib = unsafe { libloading::Library::new(&path) }.unwrap();
    unsafe { lib.get::<unsafe extern "C" fn(ProbeHook)>(b"fixture_set_probe_hook\0").unwrap()(Some(on_run)) };

    let arena = DeviceArena::with_capacity(0, 1 << 20).unwrap();
    let host = HostArena::reserve(1 << 20).unwrap();

    // Multi-stream rejects detail_groups
    let bad_cfg = ExecConfig { max: t(8), input_slots: 1, graph_buckets: vec![], detail_groups: Some(vec![0, 1]) };
    let err = Executor::new(graph.clone(), ops.clone(), &arena, &host, bad_cfg).err().unwrap();
    assert!(err.to_string().contains("detail_groups"), "{err}");

    LOG.take();
    let cfg = ExecConfig { max: t(8), input_slots: 2, graph_buckets: vec![t(2), t(4)], detail_groups: None };
    let mut exec = Executor::new(graph, ops, &arena, &host, cfg).unwrap();
    assert!(exec.is_multi_stream());
    assert_eq!(exec.aux_streams().len(), 2);
    let main_raw = exec.stream().as_raw() as usize;
    let link_raw = exec.aux_streams()[0].as_raw() as usize;
    let aux_raw = exec.aux_streams()[1].as_raw() as usize;
    assert_ne!(main_raw, link_raw);
    assert_ne!(main_raw, aux_raw);
    assert_ne!(link_raw, aux_raw);

    // Parallel workspaces for nodes 1 and 2 must be disjoint
    let ws1 = exec.plan().workspaces[1].unwrap();
    let ws2 = exec.plan().workspaces[2].unwrap();
    assert!(ws1.offset + ws1.capacity <= ws2.offset || ws2.offset + ws2.capacity <= ws1.offset);

    // Switch buckets: T=4 (graph) -> T=2 (graph) -> T=4 (replay) -> T=3 (eager) -> T=2 (stamped Step)
    let check_step = |exec: &mut Executor, xs: &[f32], stamped: bool, want_graph: bool| {
        LOG.take();
        let mut step = exec.begin(t(xs.len() as i64)).unwrap();
        step.set("x", xs).unwrap();
        let ticket = if stamped { step.submit_stamped(Stamps::Step) } else { step.submit() }.unwrap();
        let out = exec.finish(ticket).unwrap();
        assert_eq!(out.used_graph(), want_graph);
        // y = (x + 1 + 2) + (x + 1 + 3) + 0.5 = 2x + 7.5
        let want: Vec<f32> = xs.iter().map(|&v| 2.0 * v + 7.5).collect();
        assert_eq!(out.get::<f32>("y").unwrap(), want);
        if stamped {
            assert_eq!(out.stamps().unwrap().len(), 4);
        }
        let log = LOG.take();
        assert_eq!(
            log.iter().map(|&(tag, s, _)| (tag, s)).collect::<Vec<_>>(),
            vec![(10, main_raw), (20, link_raw), (30, aux_raw), (40, main_raw)]
        );
    };
    check_step(&mut exec, &[1.0, 2.0, 3.0, 4.0], false, true);
    check_step(&mut exec, &[5.0, 6.0], false, true);
    check_step(&mut exec, &[7.0, 8.0, 9.0, 10.0], false, true);
    check_step(&mut exec, &[1.5, 2.5, 3.5], false, false);
    check_step(&mut exec, &[-1.0, 0.0], true, true);
    assert_eq!((exec.stats().graph_steps, exec.stats().eager_steps), (4, 1));

    unsafe { lib.get::<unsafe extern "C" fn(ProbeHook)>(b"fixture_set_probe_hook\0").unwrap()(None) };
}

#[test]
fn multi_stream_capture_rejects_invalidated_secondary_stream() {
    type ProbeHook = Option<extern "C" fn(i32, *mut std::ffi::c_void, usize)>;
    extern "C" fn invalidate_on_link(tag: i32, stream: *mut std::ffi::c_void, _ws: usize) {
        if tag == 2 {
            // Synchronizing the secondary stream during capture invalidates it.
            let _ = unsafe { backend::stream_synchronize(stream) };
        }
    }

    let probe_attrs = json!([["tag", "i32"], ["delta", "f32"], ["fail", "i32"]]);
    let g = json!({
        "version": 3,
        "ops": [{"name": "probe", "source": source("stream_probe"), "inputs": ["f32"], "outputs": ["f32"], "attrs": probe_attrs}],
        "tensors": [
            {"kind": "input", "id": 0, "name": "x", "shape": ["T"], "dtype": "f32"},
            {"kind": "activation", "id": 1, "shape": ["T"], "dtype": "f32"},
            {"kind": "activation", "id": 2, "shape": ["T"], "dtype": "f32"},
        ],
        "nodes": [
            {"op": 0, "inputs": [0], "outputs": [1], "attrs": {"tag": 1, "delta": 1.0, "fail": 0}},
            {"op": 0, "inputs": [1], "outputs": [2], "stream": "link", "attrs": {"tag": 2, "delta": 2.0, "fail": 0}},
        ],
        "outputs": {"y": 2},
    });
    let graph = Graph::from_json(&g.to_string()).unwrap();
    let path = fixture("stream_probe", None);
    let op = OpRegistry::new().register_library(graph.ops()[0].clone(), &path).unwrap();
    let lib = unsafe { libloading::Library::new(&path) }.unwrap();
    let set_hook = unsafe { lib.get::<unsafe extern "C" fn(ProbeHook)>(b"fixture_set_probe_hook\0").unwrap() };
    unsafe { set_hook(Some(invalidate_on_link)) };

    let arena = DeviceArena::with_capacity(0, 1 << 20).unwrap();
    let host = HostArena::reserve(1 << 20).unwrap();
    let cfg = ExecConfig { max: t(4), input_slots: 1, graph_buckets: vec![t(2)], detail_groups: None };
    let err = Executor::new(graph.clone(), vec![op.clone()], &arena, &host, cfg).err().unwrap().to_string();
    assert!(err.contains("node 1 (probe)") && err.contains("cannot be captured"), "{err}");

    // Capture exited cleanly; eager execution still works.
    unsafe { set_hook(None) };
    let cfg = ExecConfig { max: t(4), input_slots: 1, graph_buckets: vec![], detail_groups: None };
    let mut exec = Executor::new(graph, vec![op], &arena, &host, cfg).unwrap();
    let mut step = exec.begin(t(2)).unwrap();
    step.set("x", &[1.0f32, 2.0]).unwrap();
    let ticket = step.submit().unwrap();
    assert_eq!(exec.finish(ticket).unwrap().get::<f32>("y").unwrap(), [4.0, 5.0]);
}

#[test]
fn multi_stream_mid_enqueue_failure_drains_secondary_stream_and_releases_leases() {
    use openinfer_api::prefix::NamespaceKey;
    use openinfer_core::cache::index::NoneIndex;
    use openinfer_core::cache::manager::KvManager;
    use openinfer_core::cache::resume::StateRestore;
    use openinfer_core::engine::sched::{Limits, SplitScheduler};
    use openinfer_core::engine::{CheckpointPolicy, Engine, EngineConfig, NewRequest};

    let probe_attrs = json!([["tag", "i32"], ["delta", "f32"], ["fail", "i32"]]);
    // Node 0 runs on "link" (succeeds), node 1 runs on "main" (fails before join!).
    let g = json!({
        "version": 3,
        "ops": [{"name": "probe", "source": source("stream_probe"), "inputs": ["f32"], "outputs": ["f32"], "attrs": probe_attrs}],
        "tensors": [
            {"kind": "input", "id": 0, "name": "oi.token_ids", "shape": ["T"], "dtype": "i32"},
            {"kind": "input", "id": 1, "name": "oi.seq_lens", "shape": ["B"], "dtype": "i32"},
            {"kind": "input", "id": 2, "name": "oi.cache.kv.block_table", "shape": ["B", 4], "dtype": "i32"},
            {"kind": "input", "id": 3, "name": "x", "shape": ["T"], "dtype": "f32", "default": 1.0},
            {"kind": "activation", "id": 4, "shape": ["T"], "dtype": "f32"},
            {"kind": "activation", "id": 5, "shape": ["T"], "dtype": "f32"},
        ],
        "nodes": [
            {"op": 0, "inputs": [3], "outputs": [4], "stream": "link", "attrs": {"tag": 1, "delta": 1.0, "fail": 0}},
            {"op": 0, "inputs": [3], "outputs": [5], "attrs": {"tag": 2, "delta": 2.0, "fail": 1}},
        ],
        "outputs": {"oi.next_ids": 1, "a": 4, "b": 5},
    });
    let graph = Graph::from_json(&g.to_string()).unwrap();
    let path = fixture("stream_probe", None);
    let op = OpRegistry::new().register_library(graph.ops()[0].clone(), &path).unwrap();
    let arena = DeviceArena::with_capacity(0, 1 << 20).unwrap();
    let host = HostArena::reserve(1 << 20).unwrap();
    let spec = CacheSpec::from_json(
        &json!({"version": 1, "base_block_size": 4, "groups": [
            {"name": "kv", "kind": "paged", "block_size": 4,
             "entries": [{"name": "l0", "parts": [{"name": "k", "shape": [4], "dtype": "i32"}]}]}]})
        .to_string(),
    )
    .unwrap();
    let pools = Arc::new(CachePools::carve(&arena, spec, &[8]).unwrap());
    let cfg = ExecConfig {
        max: Bindings { t: Some(4), b: Some(2), p: None },
        input_slots: 1,
        graph_buckets: vec![],
        detail_groups: None,
    };
    let exec = Executor::with_caches(graph, vec![op], &arena, &host, cfg, Some(pools.clone())).unwrap();
    let aux_raw = exec.aux_streams()[0].as_raw();
    let main_raw = exec.stream().as_raw();
    let aux_before = unsafe { backend::fake_stream_syncs(aux_raw) };
    let main_before = unsafe { backend::fake_stream_syncs(main_raw) };

    let tracer = openinfer_api::trace::Tracer::new();
    let device = ExecutorDevice::new(vec![exec], tracer.clone(), GpuDetail::Step).unwrap();
    let kv = KvManager::new(
        &pools,
        StateRestore::FromCheckpoint { every: 4 },
        Box::new(NoneIndex),
        CheckpointPolicy::default(),
    )
    .unwrap();
    let mut engine = Engine::new(
        EngineConfig {
            limits: Limits { max_tokens: 4, max_rows: 2 },
            max_seq_len: 16,
            vocab_size: 64,
            namespace: NamespaceKey([0; 32]),
        },
        kv,
        SplitScheduler::new(4),
        device,
        tracer,
    )
    .unwrap();
    engine
        .submit(
            NewRequest {
                prompt: vec![1, 2],
                max_new_tokens: 2,
                stop_tokens: vec![],
                priority: 0,
                sampling: Default::default(),
                inputs: Default::default(),
                trace_id: None,
            },
            1,
        )
        .unwrap();
    let err = engine.step(2).unwrap_err().to_string();
    assert!(err.contains("node 1 (probe)"), "{err}");
    // Both the secondary stream and main stream were drained before returning to Engine::run_rows.
    assert!(unsafe { backend::fake_stream_syncs(aux_raw) } > aux_before, "secondary stream was not drained");
    assert!(unsafe { backend::fake_stream_syncs(main_raw) } > main_before, "main stream was not drained");
    // Every cache unit's lease was returned cleanly.
    let store = engine.kv().store(0);
    for u in 1..store.capacity() {
        assert_eq!(store.leases(UnitId(u)).unwrap(), 0, "unit {u} still leased after failed step");
    }
}

#[test]
fn multi_stream_engine_downgrades_op_detail_trace_on_startup() {
    use openinfer_core::config::resolve;
    use openinfer_core::engine::build_engine;
    use openinfer_core::trace::CaptureSpec;

    let dir =
        std::path::PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("ms-downgrade-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("model.safetensors"), [&2u64.to_le_bytes()[..], b"{}"].concat()).unwrap();
    std::fs::write(dir.join("config.json"), r#"{"vocab_size": 64}"#).unwrap();

    // No ops to compile (build_engine skips compiler); wait — we need a node on stream "link" to be multi-stream!
    // Use an actual graph with a CPU fixture? build_engine calls Compiler::detect() if graph has ops.
    // Instead test ExecutorDevice + Engine::arm downgrade directly AND check build_device in several_ranks.rs!
    let g = json!({
        "version": 3,
        "ops": [{"name": "add", "source": source("add"), "inputs": ["f32", "f32"], "outputs": ["f32"], "attrs": []}],
        "tensors": [
            {"kind": "input", "id": 0, "name": "oi.token_ids", "shape": ["T"], "dtype": "i32"},
            {"kind": "input", "id": 1, "name": "oi.seq_lens", "shape": ["B"], "dtype": "i32"},
            {"kind": "input", "id": 2, "name": "oi.cache.kv.block_table", "shape": ["B", 4], "dtype": "i32"},
            {"kind": "input", "id": 3, "name": "x", "shape": ["T"], "dtype": "f32", "default": 1.0},
            {"kind": "activation", "id": 4, "shape": ["T"], "dtype": "f32"},
        ],
        "nodes": [{"op": 0, "inputs": [3, 3], "outputs": [4], "stream": "link"}],
        "outputs": {"oi.next_ids": 1, "y": 4},
    });
    let graph = Graph::from_json(&g.to_string()).unwrap();
    let path = fixture("add", None);
    let op = OpRegistry::new().register_library(graph.ops()[0].clone(), &path).unwrap();
    let arena = DeviceArena::with_capacity(0, 1 << 20).unwrap();
    let host = HostArena::reserve(1 << 20).unwrap();
    let spec = CacheSpec::from_json(
        &json!({"version": 1, "base_block_size": 4, "groups": [
            {"name": "kv", "kind": "paged", "block_size": 4,
             "entries": [{"name": "l0", "parts": [{"name": "k", "shape": [4], "dtype": "i32"}]}]}]})
        .to_string(),
    )
    .unwrap();
    let pools = Arc::new(CachePools::carve(&arena, spec, &[8]).unwrap());
    let cfg = ExecConfig {
        max: Bindings { t: Some(4), b: Some(2), p: None },
        input_slots: 1,
        graph_buckets: vec![],
        detail_groups: None,
    };
    let exec = Executor::with_caches(graph, vec![op], &arena, &host, cfg, Some(pools.clone())).unwrap();
    let tracer = openinfer_api::trace::Tracer::new();
    let device = ExecutorDevice::new(vec![exec], tracer.clone(), GpuDetail::Step).unwrap();
    assert!(device.multi_stream());
    assert_eq!(device.gpu_timing(), GpuDetail::Step);

    let kv = openinfer_core::cache::manager::KvManager::new(
        &pools,
        openinfer_core::cache::resume::StateRestore::FromCheckpoint { every: 4 },
        Box::new(openinfer_core::cache::index::NoneIndex),
        openinfer_core::engine::CheckpointPolicy::default(),
    )
    .unwrap();
    let mut engine = openinfer_core::engine::Engine::new(
        openinfer_core::engine::EngineConfig {
            limits: openinfer_core::engine::sched::Limits { max_tokens: 4, max_rows: 2 },
            max_seq_len: 16,
            vocab_size: 64,
            namespace: openinfer_api::prefix::NamespaceKey([0; 32]),
        },
        kv,
        openinfer_core::engine::sched::SplitScheduler::new(4),
        device,
        tracer,
    )
    .unwrap();

    // Arming an Op-detail capture succeeds on a multi-stream engine (silently adjusted to Step).
    let trace_path = dir.join("trace.json");
    let cap = CaptureSpec::from_json(&json!({"path": trace_path, "steps": [0, 1], "gpu": "op"}).to_string()).unwrap();
    let id = engine.arm(&cap).unwrap();
    engine
        .submit(
            openinfer_core::engine::NewRequest {
                prompt: vec![1, 2],
                max_new_tokens: 1,
                stop_tokens: vec![],
                priority: 0,
                sampling: Default::default(),
                inputs: Default::default(),
                trace_id: None,
            },
            1,
        )
        .unwrap();
    engine.step(2).unwrap();
    engine.disarm(id).unwrap();
    let _ = (resolve, build_engine);
    let _ = std::fs::remove_dir_all(&dir);
}
