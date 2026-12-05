//! Executor tests with the CPU fixture ops on the fake (host-memory) device, so they run on
//! any machine. On a GPU the executor is tested with real kernels in example_kernels.rs.
#![cfg(not(feature = "cuda"))]

mod common;

use std::sync::Arc;

use openinfer_api::graph::{Bindings, Graph};
use openinfer_core::device::{backend, DeviceArena, HostArena};
use openinfer_core::exec::{ExecConfig, ExecError, Executor};
use openinfer_core::ops::OpRegistry;
use serde_json::{json, Value};

use common::{fixture, source};

/// x [T] (input) + w [8] (weight) -> y [T]; z = affine(y[1..]) -> [T-1]
fn graph(outputs: Value) -> Graph {
    let affine_attrs = json!([["use_bias", "bool"], ["scale", "f64"], ["offsets", ["i32", 3]], ["bias", "f32"]]);
    let g = json!({
        "version": 1,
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
    let cfg = ExecConfig { max: Bindings { t: Some(8), ..Default::default() }, input_slots: slots, graph_buckets };
    let exec = Executor::new(graph, ops, &arena, &host, cfg).unwrap();
    let w: Vec<f32> = (10..18).map(|v| v as f32).collect();
    let region = exec.weight("w").unwrap();
    unsafe { backend::memcpy(region.ptr(), w.as_ptr() as u64, 32).unwrap() };
    exec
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
    let cfg = || ExecConfig { max: t(8), input_slots: 1, graph_buckets: vec![] };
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
        "version": 1,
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
    Executor::new(graph, ops, &arena, &host, ExecConfig { max: t(t_max), input_slots: 1, graph_buckets: vec![] })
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
    let cfg = ExecConfig { max: t(8), input_slots: 1, graph_buckets: vec![t(16)] };
    let err = Executor::new(g, ops, &arena, &host, cfg).err().unwrap();
    assert!(matches!(err, ExecError::OutOfRange { sym: "T", value: Some(16), max: 8 }), "{err}");
}
