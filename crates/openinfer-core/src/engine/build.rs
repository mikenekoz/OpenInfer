//! Build an executor-backed engine on its device thread: the factory of the root of the engine's
//! config tree ([`crate::config::EngineSpec`]).

use std::path::Path;
use std::sync::Arc;

use openinfer_api::dtype::DType;
use openinfer_api::graph::{Bindings, Graph, TensorKind};
use openinfer_api::memory::{DeviceRegion, MemTag};
use openinfer_api::prefix::NamespaceKey;
use openinfer_api::registry::BuildEnv;
pub use openinfer_api::registry::BuildError;
use openinfer_api::trace::Tracer;

use super::components::{config_err, device_err, exec_err, BuiltKv, ExecCtx, KvCtx};
use super::device::ExecutorDevice;
use super::lower::NEXT_IDS;
use super::sched::Limits;
use super::{Engine, EngineConfig};
use crate::comm::{CommError, CommGroups, Job};
use crate::config::{Model, Resolved};
use crate::device::{self, DeviceArena, HostArena};
use crate::exec::{Executor, Shared};
use crate::graph::resolve_ops;
use crate::ops::{Compiler, OpDef, OpError, OpRegistry};
use crate::rank::Rank;
use crate::trace::GpuDetail;
use crate::weights::{load, Checkpoint, LoadConfig, LoadReport, WeightError, WeightStore};

/// What was built (for `info()` and logs).
#[derive(Clone, Debug)]
pub struct BuildReport {
    pub weight_bytes: u64,
    pub activation_bytes: u64,
    pub input_bytes: u64,
    /// The communicators' buffers: part of the configured memory, outside the arena.
    pub comm_bytes: u64,
    /// Name, bytes, and units per cache group in spec order.
    pub cache_groups: Vec<(String, u64, u64)>,
    pub decode_buckets: Vec<i64>,
    pub load: LoadReport,
}

/// Compile and load the graph's ops in declaration order. A graph without ops needs no compiler.
pub fn compile_ops(graph: &Graph) -> Result<Vec<Arc<OpDef>>, OpError> {
    if graph.ops().is_empty() {
        return Ok(Vec::new());
    }
    resolve_ops(graph, &mut OpRegistry::new(), &Compiler::detect()?)
}

/// Build a resolved archive's engine on the calling thread, which becomes its device thread:
/// compile the ops, create the communicators, plan the executor (`engine.executor`), carve weights,
/// activations and inputs from one arena (the configured `memory` less what the communicators
/// took), give the rest to the cache pools (`engine.kv`), load the weights, bind the executor
/// (capturing the decode buckets), then the scheduler (`engine.scheduler`). The GPU timing detail
/// prepared is the startup capture's (at least step).
///
/// `job`: this rank's place in a job of several ranks, all of which build at the same time, each
/// its own graph; `None` for an engine that is one rank.
pub fn build_engine(
    resolved: Resolved,
    device: u32,
    job: Option<&mut Job>,
) -> Result<(Engine<ExecutorDevice>, BuildReport), BuildError> {
    build_engine_on(&Rank::new(device), resolved, job)
}

/// [`build_engine`] on a rank it shares with stages: its requests can read their values.
pub fn build_engine_on(
    rank: &Rank,
    resolved: Resolved,
    job: Option<&mut Job>,
) -> Result<(Engine<ExecutorDevice>, BuildReport), BuildError> {
    let device = rank.device();
    let Resolved { archive, model, trace } = resolved;
    let Model { graph, cache, manifest, checkpoint } = model;
    // said before anything is compiled, which would first ask for the collective library
    if job.is_none() {
        if let Some(n) = graph.nodes().iter().position(|n| n.comm.is_some()) {
            return Err(config_err(format!(
                "{} communicates with other ranks, but this engine runs as a single one",
                graph.describe_node(n)
            )));
        }
    }
    let spec = archive.engine;
    let (max_tokens, max_rows, max_seq_len) = (spec.max_tokens, spec.max_rows, spec.max_seq_len);
    let gpu_timing = trace.as_ref().map_or(GpuDetail::Step, |t| t.gpu.max(GpuDetail::Step));
    let vocab_size = vocab_size(&graph, &checkpoint)?;
    let checkpoint = Checkpoint::open(&checkpoint).map_err(config_err)?;
    let ops = compile_ops(&graph).map_err(device_err)?;
    device::select(device).map_err(device_err)?;
    let tracer = Tracer::new();
    let mut env = BuildEnv::new(&tracer);
    if let Some(job) = &job {
        (env.rank, env.world_size) = (job.rendezvous.rank(), job.rendezvous.world_size());
    }
    let comms = match job {
        Some(job) => CommGroups::init(job, device).map_err(|e| match e {
            CommError::Config(_) => config_err(e),
            _ => device_err(e),
        })?,
        None => CommGroups::default(),
    };
    let comm_bytes = comms.bytes();
    let arena_bytes = spec.memory.checked_sub(comm_bytes).filter(|&b| b > 0).ok_or_else(|| {
        config_err(format!("engine.memory is {} bytes, the communicators alone take {comm_bytes}", spec.memory))
    })?;

    let mut ctx = ExecCtx {
        env,
        graph: &graph,
        ops: &ops,
        device,
        spec: &cache,
        comms: &comms,
        max_tokens,
        max_rows,
        gpu_timing,
    };
    let plan = spec.executor.build(&mut ctx)?;
    drop((graph, ops, comms)); // the plan's op instances hold the communicators they use
    let arena = DeviceArena::with_capacity(device, arena_bytes).map_err(device_err)?;
    let weights = Arc::new(WeightStore::carve(&arena, &[plan.graph()]).map_err(config_err)?);
    let carve = |bytes, tag| (bytes != 0).then(|| arena.carve(bytes, tag)).transpose().map_err(config_err);
    let activations = carve(plan.activation_bytes(), MemTag::Activations)?;
    let input_bytes = plan.input_bytes();
    let inputs = carve(input_bytes, MemTag::Inputs)?;
    let last_region = inputs.as_ref().or(activations.as_ref()).or(weights.region());
    let start = last_region.map_or(0, |r| r.ptr() + r.len());
    let mut ctx = KvCtx { env, arena: &arena, spec: &cache, start, max_rows, max_seq_len };
    let BuiltKv { kv, pools } = spec.kv.build(&mut ctx)?;

    let stream = rank.stream().map_err(device_err)?;
    let load = load(&manifest, &checkpoint, &weights, &stream, &LoadConfig::default()).map_err(|e| match &e {
        WeightError::Weight { name, .. } if name == "<staging>" => device_err(e),
        _ => config_err(e),
    })?;
    let host = HostArena::reserve(plan.host_bytes().map_err(exec_err)?).map_err(device_err)?;
    let shared = Shared { weights, activations, inputs, caches: Some(pools.clone()), stream };
    let exec = Executor::bind(plan, &host, shared).map_err(exec_err)?;
    let sched = spec.scheduler.build(&mut { env })?;

    let config = EngineConfig {
        limits: Limits { max_tokens, max_rows },
        max_seq_len,
        vocab_size,
        namespace: NamespaceKey([0; 32]),
    };
    let device = ExecutorDevice::new(exec, tracer.clone(), gpu_timing).map_err(config_err)?;
    let mut engine = Engine::new(config, kv, sched, device, tracer).map_err(config_err)?;
    engine.share_values(rank.values().clone());
    let exec = engine.device().executor();
    let cache_groups = pools
        .spec()
        .groups()
        .iter()
        .zip(pools.pools())
        .map(|(group, pool)| (group.name.clone(), pool.region().len(), pool.units()))
        .collect();
    let report = BuildReport {
        weight_bytes: exec.weights().region().map_or(0, DeviceRegion::len),
        activation_bytes: exec.plan().size,
        input_bytes,
        comm_bytes,
        cache_groups,
        decode_buckets: exec.buckets().filter_map(|b| b.b).collect(),
        load,
    };
    Ok((engine, report))
}

/// The sampler's logits have shape [B, vocab]. For a graph that computes token ids inside an
/// opaque op, use the vocabulary declared by the text model in the checkpoint.
fn vocab_size(graph: &Graph, checkpoint: &Path) -> Result<u32, BuildError> {
    let sampler_logits = graph.outputs().get(NEXT_IDS).and_then(|&id| {
        let TensorKind::Activation { producer } = graph.tensors()[id].kind else { return None };
        let node = &graph.nodes()[producer];
        match graph.ops()[node.op].name.as_str() {
            "argmax" | "argmax_f32" | "sample" | "sample_f32" => node.inputs.first(),
            _ => None,
        }
    });
    for &id in sampler_logits.into_iter().chain(graph.outputs().get("logits")) {
        let t = &graph.tensors()[id];
        if let (DType::F32 | DType::BF16 | DType::F16, [_, width]) = (t.dtype, t.shape.as_slice()) {
            if let Ok(n) = width.eval(&Bindings::default()) {
                return u32::try_from(n)
                    .ok()
                    .filter(|&n| n > 0)
                    .ok_or_else(|| config_err("invalid logits vocabulary width"));
            }
        }
    }
    let dir = if checkpoint.is_dir() { checkpoint } else { checkpoint.parent().unwrap_or(checkpoint) };
    let path = dir.join("config.json");
    let err =
        |why: &str| config_err(format!("cannot determine vocab_size from graph logits or {}: {why}", path.display()));
    let bytes = std::fs::read(&path).map_err(|e| err(&e.to_string()))?;
    let config: serde_json::Value = serde_json::from_slice(&bytes).map_err(|e| err(&e.to_string()))?;
    config
        .pointer("/text_config/vocab_size")
        .or_else(|| config.get("vocab_size"))
        .and_then(|v| v.as_u64())
        .and_then(|n| u32::try_from(n).ok())
        .filter(|&n| n > 0)
        .ok_or_else(|| err("expected a positive integer vocab_size"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn vocab_bound_comes_from_the_logits_used_to_sample() {
        let graph = json!({
            "version": 2,
            "ops": [{"name": "argmax_f32", "source": "argmax.cu", "inputs": ["f32"], "outputs": ["i32"], "attrs": []}],
            "tensors": [
                {"id": 0, "kind": "input", "name": "scores", "dtype": "f32", "shape": ["B", 17]},
                {"id": 1, "kind": "activation", "dtype": "i32", "shape": ["B"]},
            ],
            "nodes": [{"op": 0, "inputs": [0], "outputs": [1]}],
            "outputs": {"oi.next_ids": 1},
        });
        let graph = Graph::from_json(&graph.to_string()).unwrap();
        assert_eq!(vocab_size(&graph, Path::new("no-checkpoint")).unwrap(), 17);
    }
}
