//! Build an executor-backed engine on its device thread: the factory of the root of the engine's
//! config tree ([`crate::config::EngineSpec`]).

use std::path::Path;
use std::sync::Arc;

use openinfer_api::dtype::DType;
use openinfer_api::graph::{Bindings, Graph, TensorKind};
use openinfer_api::memory::{DeviceRegion, MemTag};
use openinfer_api::prefix::NamespaceKey;
pub use openinfer_api::registry::BuildError;
use openinfer_api::registry::{BuildEnv, Slot};
use openinfer_api::trace::Tracer;

use super::components::{config_err, device_err, eager_plan, exec_err, BuiltKv, ExecCtx, KvCtx, SchedulerSlot};
use super::core::Device;
use super::device::ExecutorDevice;
use super::lower::{Lowered, NEXT_IDS};
use super::sched::Limits;
use super::{Engine, EngineConfig, EngineError};
use crate::cache::manager::KvManager;
use crate::comm::{CommError, CommGroups, Job};
use crate::config::{Model, Resolved};
use crate::device::{self, DeviceArena, HostArena};
use crate::exec::{ExecPlan, Executor, Shared};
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

/// [`build_engine`] on a rank it shares with stages: its requests can read their values. With a `job`
/// this is its first rank, which decides for all; the others are [`build_follower_on`].
pub fn build_engine_on(
    rank: &Rank,
    resolved: Resolved,
    job: Option<&mut Job>,
) -> Result<(Engine<ExecutorDevice>, BuildReport), BuildError> {
    let vocab_size = vocab_size(&resolved.model.graph, &resolved.model.checkpoint)?;
    let Built { device, kv, scheduler, tracer, max_seq_len, limits, report } = build_device(rank, resolved, job)?;
    let sched = scheduler.build(&mut BuildEnv::new(&tracer))?;
    let config = EngineConfig { limits, max_seq_len, vocab_size, namespace: NamespaceKey([0; 32]) };
    let mut engine = Engine::new(config, kv, sched, device, tracer).map_err(config_err)?;
    engine.share_values(rank.values().clone());
    Ok((engine, report))
}

/// Another rank of an engine on several: no requests and no scheduler, it runs the steps the first
/// rank tells it to ([`ExecutorDevice::lead`]).
pub struct Follower(ExecutorDevice);

impl Follower {
    /// Run a step, which is over when this returns.
    pub fn run(&mut self, step: &Lowered) -> Result<(), EngineError> {
        self.0.run(step).map(drop)
    }

    pub fn device(&self) -> &ExecutorDevice {
        &self.0
    }
}

/// Build a rank of the engine that is not its first, from its own archive.
pub fn build_follower_on(
    rank: &Rank,
    resolved: Resolved,
    job: &mut Job,
) -> Result<(Follower, BuildReport), BuildError> {
    let Built { device, report, .. } = build_device(rank, resolved, Some(job))?;
    Ok((Follower(device), report))
}

/// What every rank of an engine has.
struct Built {
    device: ExecutorDevice,
    kv: KvManager,
    scheduler: Slot<SchedulerSlot>,
    tracer: Tracer,
    limits: Limits,
    max_seq_len: u32,
    report: BuildReport,
}

fn build_device(rank: &Rank, resolved: Resolved, mut job: Option<&mut Job>) -> Result<Built, BuildError> {
    let device = rank.device();
    let Resolved { archive, model, trace } = resolved;
    // said before anything is compiled, which would first ask for the collective library
    if job.is_none() {
        for graph in model.graphs() {
            if let Some(n) = graph.nodes().iter().position(|n| n.comm.is_some()) {
                return Err(config_err(format!(
                    "{} communicates with other ranks, but this engine runs as a single one",
                    graph.describe_node(n)
                )));
            }
        }
    }
    let Model { graph, prefill, cache, manifest, checkpoint } = model;
    let spec = archive.engine;
    let (max_tokens, max_rows, max_seq_len) = (spec.max_tokens, spec.max_rows, spec.max_seq_len);
    let gpu_timing = trace.as_ref().map_or(GpuDetail::Step, |t| t.gpu.max(GpuDetail::Step));
    let checkpoint = Checkpoint::open(&checkpoint).map_err(config_err)?;
    let ops = compile_ops(&graph).map_err(device_err)?;
    let prefill = prefill.map(|g| compile_ops(&g).map(|ops| (g, ops))).transpose().map_err(device_err)?;
    device::select(device).map_err(device_err)?;
    let tracer = Tracer::new();
    let mut env = BuildEnv::new(&tracer);
    if let Some(job) = &job {
        (env.rank, env.world_size) = (job.rendezvous.rank(), job.rendezvous.world_size());
    }
    let comms = match &mut job {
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
        // next to a graph for prefill, this one only runs steps of one token per row
        max_tokens: if prefill.is_some() { max_tokens.min(max_rows) } else { max_tokens },
        max_rows,
        gpu_timing,
    };
    let plan = spec.executor.build(&mut ctx)?;
    let prefill_plan = match &prefill {
        Some((graph, ops)) => Some(eager_plan(&ExecCtx { graph, ops, max_tokens, ..ctx })?),
        None => None,
    };
    drop((graph, ops, prefill, comms)); // the plans' op instances hold the communicators they use
    let arena = DeviceArena::with_capacity(device, arena_bytes).map_err(device_err)?;
    let graphs: Vec<&Graph> = std::iter::once(plan.graph()).chain(prefill_plan.as_ref().map(ExecPlan::graph)).collect();
    let weights = Arc::new(WeightStore::carve(&arena, &graphs).map_err(config_err)?);
    let carve = |bytes, tag| (bytes != 0).then(|| arena.carve(bytes, tag)).transpose().map_err(config_err);
    // one step at a time: the graphs take turns with the activations. Each has inputs of its own,
    // which it remembers from step to step.
    let of_prefill = |f: fn(&ExecPlan) -> u64| prefill_plan.as_ref().map_or(0, f);
    let activation_bytes = plan.activation_bytes().max(of_prefill(ExecPlan::activation_bytes));
    let activations = carve(activation_bytes, MemTag::Activations)?;
    let inputs = carve(plan.input_bytes(), MemTag::Inputs)?;
    let prefill_inputs = carve(of_prefill(ExecPlan::input_bytes), MemTag::Inputs)?;
    let input_bytes = plan.input_bytes() + of_prefill(ExecPlan::input_bytes);
    let last_region = prefill_inputs.as_ref().or(inputs.as_ref()).or(activations.as_ref()).or(weights.region());
    let start = last_region.map_or(0, |r| r.ptr() + r.len());
    let mut ctx = KvCtx { env, arena: &arena, spec: &cache, start, max_rows, max_seq_len, job };
    let BuiltKv { kv, pools } = spec.kv.build(&mut ctx)?;

    let stream = rank.stream().map_err(device_err)?;
    let load = load(&manifest, &checkpoint, &weights, &stream, &LoadConfig::default()).map_err(|e| match &e {
        WeightError::Weight { name, .. } if name == "<staging>" => device_err(e),
        _ => config_err(e),
    })?;
    let bind = |plan: ExecPlan, inputs| {
        let host = HostArena::reserve(plan.host_bytes().map_err(exec_err)?).map_err(device_err)?;
        let (weights, activations, stream) = (weights.clone(), activations.clone(), stream.clone());
        let shared = Shared { weights, activations, inputs, caches: Some(pools.clone()), stream };
        Executor::bind(plan, &host, shared).map_err(exec_err)
    };
    let exec = bind(plan, inputs)?;
    let prefill = prefill_plan.map(|plan| bind(plan, prefill_inputs)).transpose()?;
    let device = ExecutorDevice::new(exec, prefill, tracer.clone(), gpu_timing).map_err(config_err)?;
    let exec = device.executor();
    let cache_groups = pools
        .spec()
        .groups()
        .iter()
        .zip(pools.pools())
        .map(|(group, pool)| (group.name.clone(), pool.region().len(), pool.units()))
        .collect();
    let report = BuildReport {
        weight_bytes: exec.weights().region().map_or(0, DeviceRegion::len),
        activation_bytes,
        input_bytes,
        comm_bytes,
        cache_groups,
        decode_buckets: exec.buckets().filter_map(|b| b.b).collect(),
        load,
    };
    let limits = Limits { max_tokens, max_rows };
    Ok(Built { device, kv, scheduler: spec.scheduler, tracer, limits, max_seq_len, report })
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
