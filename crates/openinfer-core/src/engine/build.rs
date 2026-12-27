//! Build an executor-backed engine on its device thread: the factory of the root of the engine's
//! config tree ([`crate::config::EngineSpec`]).

use std::path::Path;
use std::sync::Arc;

use openinfer_api::dtype::DType;
use openinfer_api::graph::{Bindings, Graph, TensorKind};
use openinfer_api::memory::{DeviceRegion, MemTag};
use openinfer_api::prefix::NamespaceKey;
pub use openinfer_api::registry::BuildError;
use openinfer_api::registry::{self, BuildEnv, Registry, Slot};
use openinfer_api::trace::Tracer;

use super::components::{config_err, device_err, exec_err, BuiltKv, ExecCtx, ExecutorSlot, KvCtx, SchedulerSlot};
use super::core::Device;
use super::device::ExecutorDevice;
use super::lower::{Lowered, NEXT_IDS};
use super::sched::Limits;
use super::{Engine, EngineConfig, EngineError};
use crate::cache::manager::KvManager;
use crate::comm::{CommError, CommGroups, Job};
use crate::config::{Model, Resolved};
use crate::device::{self, DeviceArena, HostArena, GRAPHS_RECORD_WORK};
use crate::exec::{ExecPlan, Executor, Schedule, Shared};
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
    pub retained_bytes: u64,
    /// The communicators' buffers: part of the configured memory, outside the arena.
    pub comm_bytes: u64,
    /// Name, bytes, and units per cache group in spec order.
    pub cache_groups: Vec<(String, u64, u64)>,
    pub buckets: Vec<(i64, i64)>,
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
/// compile the ops, create the communicators, plan each entry's executor (`engine.executor`),
/// carve shared weights, shared peak activations and per-entry inputs from one arena (the
/// configured `memory` less what the communicators took), give the rest to the cache pools
/// (`engine.kv`), load the weights once, bind every executor (capturing buckets), then the
/// scheduler (`engine.scheduler`). The GPU timing detail prepared is the startup capture's (at
/// least step).
///
/// `job`: this rank's place in a job of several ranks, all of which build at the same time, each
/// its own entries; `None` for an engine that is one rank.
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
    let vocab_size = {
        let graphs: Vec<&Graph> = resolved.model.graphs().collect();
        vocab_size(&graphs, &resolved.model.checkpoint)?
    };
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

    pub fn device_mut(&mut self) -> &mut ExecutorDevice {
        &mut self.0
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
    let Model { entries, cache, manifest, checkpoint } = model;
    if entries.is_empty() {
        return Err(config_err("model has no entries"));
    }
    let spec = archive.engine;
    let (max_tokens, max_rows, max_seq_len) = (spec.max_tokens, spec.max_rows, spec.max_seq_len);
    let checkpoint = Checkpoint::open(&checkpoint).map_err(config_err)?;
    let mut op_registry = OpRegistry::new();
    let mut compiler: Option<Compiler> = None;
    let mut compiled = Vec::with_capacity(entries.len());
    for entry in entries {
        let ops = if entry.graph.ops().is_empty() {
            Vec::new()
        } else {
            let c = match compiler.take() {
                Some(c) => c,
                None => Compiler::detect().map_err(device_err)?,
            };
            let resolved = resolve_ops(&entry.graph, &mut op_registry, &c).map_err(device_err);
            compiler = Some(c);
            resolved?
        };
        compiled.push((entry, ops));
    }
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
    let local_multi_stream = compiled.iter().any(|(e, _)| Schedule::uses_multi_stream(&e.graph));
    let requested_timing = trace.as_ref().map_or(GpuDetail::Step, |t| t.gpu.max(GpuDetail::Step));
    let (any_multi_stream, gpu_timing) =
        coordinate_gpu_timing(local_multi_stream, requested_timing, job.as_deref_mut())?;
    let comm_bytes = comms.bytes();
    let arena_bytes = spec.memory.checked_sub(comm_bytes).filter(|&b| b > 0).ok_or_else(|| {
        config_err(format!("engine.memory is {} bytes, the communicators alone take {comm_bytes}", spec.memory))
    })?;

    let count = compiled.len();
    let exec_spec = (count > 1).then(|| serde_json::to_value(&spec.executor).map_err(config_err)).transpose()?;
    let mut last_slot = Some(spec.executor);
    let mut plans = Vec::with_capacity(count);
    for (i, (entry, ops)) in compiled.iter().enumerate() {
        let mut ctx = ExecCtx {
            env,
            graph: &entry.graph,
            ops,
            device,
            spec: &cache,
            comms: &comms,
            max_tokens,
            max_rows,
            gpu_timing,
        };
        let slot: Slot<ExecutorSlot> = if i + 1 == count {
            last_slot.take().expect("last entry")
        } else {
            let reg = Registry::global().map_err(config_err)?;
            let value = exec_spec.as_ref().expect("multiple entries").clone();
            registry::parse_value(reg, value).map_err(config_err)?
        };
        let plan = slot.build(&mut ctx)?;
        plans.push(if entry.samples() { plan } else { plan.keep_outputs_on_device() });
    }
    if let Some(job) = &mut job {
        check_capture_plan(&plans, job)?;
    }
    let stride = compiled
        .iter()
        .filter(|(e, _)| !e.samples())
        .map(|(e, _)| super::retained::row_bytes(&e.graph, e.graph.outputs()["output"]))
        .collect::<Result<Vec<_>, _>>()
        .map_err(config_err)?
        .into_iter()
        .max()
        .unwrap_or(0);
    drop((compiled, comms)); // the plans' op instances hold the communicators they use
    let arena = DeviceArena::with_capacity(device, arena_bytes).map_err(device_err)?;
    let graphs: Vec<&Graph> = plans.iter().map(ExecPlan::graph).collect();
    let weights = Arc::new(WeightStore::carve(&arena, &graphs).map_err(config_err)?);
    let carve = |bytes, tag| (bytes != 0).then(|| arena.carve(bytes, tag)).transpose().map_err(config_err);
    // one step at a time: the entries take turns with the activations. Each has inputs of its own,
    // which it remembers from step to step.
    let activation_bytes = plans.iter().map(ExecPlan::activation_bytes).max().unwrap_or(0);
    let activations = carve(activation_bytes, MemTag::Activations)?;
    let mut entry_inputs = Vec::with_capacity(plans.len());
    let mut input_bytes = 0u64;
    for plan in &plans {
        let bytes = plan.input_bytes();
        input_bytes += bytes;
        entry_inputs.push(carve(bytes, MemTag::Inputs)?);
    }
    let retained = super::retained::Retained::carve(&arena, stride, max_tokens).map_err(config_err)?;
    let last_region = retained
        .as_ref()
        .map(|r| r.region())
        .or_else(|| entry_inputs.iter().rev().find_map(Option::as_ref))
        .or(activations.as_ref())
        .or(weights.region());
    let start = last_region.map_or(0, |r| r.ptr() + r.len());
    let mut ctx = KvCtx { env, arena: &arena, spec: &cache, start, max_rows, max_seq_len, job: job.as_deref_mut() };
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
    let executors =
        plans.into_iter().zip(entry_inputs).map(|(plan, inputs)| bind(plan, inputs)).collect::<Result<Vec<_>, _>>()?;
    if let Some(job) = &mut job {
        job.rendezvous.barrier("executors ready").map_err(device_err)?;
    }
    let mut device = ExecutorDevice::new(executors, tracer.clone(), gpu_timing).map_err(config_err)?;
    device.set_multi_stream(any_multi_stream);
    device.configure_entries(&archive.model.entries, retained).map_err(config_err)?;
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
        retained_bytes: stride * u64::from(max_tokens),
        comm_bytes,
        cache_groups,
        buckets: exec.buckets().filter_map(|b| b.t.zip(b.b)).collect(),
        load,
    };
    let limits = Limits { max_tokens, max_rows };
    Ok(Built { device, kv, scheduler: spec.scheduler, tracer, limits, max_seq_len, report })
}

fn coordinate_gpu_timing(
    local_multi_stream: bool,
    requested: GpuDetail,
    job: Option<&mut Job>,
) -> Result<(bool, GpuDetail), BuildError> {
    let any_multi_stream = match job {
        Some(job) => job
            .rendezvous
            .all_gather("multi-stream", &[u8::from(local_multi_stream)])
            .map_err(device_err)?
            .iter()
            .any(|b| b.first().copied() == Some(1)),
        None => local_multi_stream,
    };
    let mut gpu_timing = requested.max(GpuDetail::Step);
    if any_multi_stream && gpu_timing >= GpuDetail::Layer {
        eprintln!("openinfer: multi-stream graph uses Step GPU timing instead of {gpu_timing:?}");
        gpu_timing = GpuDetail::Step;
    }
    Ok((any_multi_stream, gpu_timing))
}

fn check_capture_plan(plans: &[ExecPlan], job: &mut Job) -> Result<(), BuildError> {
    let capture_plan: Vec<_> = plans
        .iter()
        .map(|p| {
            let buckets = p.ordered_buckets().into_iter().map(|b| (b.t, b.b, b.p)).collect::<Vec<_>>();
            (buckets, p.has_stamped_capture(), GRAPHS_RECORD_WORK)
        })
        .collect();
    let mine = serde_json::to_vec(&capture_plan).expect("plain data");
    let my_rank = job.rendezvous.rank();
    for (r, other) in job.rendezvous.all_gather("capture plan", &mine).map_err(device_err)?.iter().enumerate() {
        if other != &mine {
            return Err(config_err(format!(
                "rank {r} ({}) has capture plan {}, rank {my_rank} has {}",
                job.rendezvous.names()[r],
                String::from_utf8_lossy(other),
                String::from_utf8_lossy(&mine),
            )));
        }
    }
    Ok(())
}

fn graph_vocab_size(graph: &Graph) -> Result<Option<u32>, BuildError> {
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
                    .map(Some)
                    .ok_or_else(|| config_err("invalid logits vocabulary width"));
            }
        }
    }
    Ok(None)
}

/// The sampler's logits have shape [B, vocab]. For graphs that compute token ids inside an
/// opaque op, use the vocabulary declared by the text model in the checkpoint.
fn vocab_size(graphs: &[&Graph], checkpoint: &Path) -> Result<u32, BuildError> {
    let mut found: Option<u32> = None;
    for &graph in graphs {
        if let Some(n) = graph_vocab_size(graph)? {
            if let Some(prev) = found.filter(|&prev| prev != n) {
                return Err(config_err(format!("entries have different logits vocabulary widths ({prev}, {n})")));
            }
            found = Some(n);
        }
    }
    if let Some(n) = found {
        return Ok(n);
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
        let non_sampling = json!({
            "version": 2,
            "ops": [],
            "tensors": [{"id": 0, "kind": "input", "name": "oi.token_ids", "dtype": "i32", "shape": ["T"]}],
            "nodes": [],
            "outputs": {"output": 0},
        });
        let sampling = |vocab: i64| {
            let graph = json!({
                "version": 2,
                "ops": [{"name": "argmax_f32", "source": "argmax.cu", "inputs": ["f32"], "outputs": ["i32"], "attrs": []}],
                "tensors": [
                    {"id": 0, "kind": "input", "name": "scores", "dtype": "f32", "shape": ["B", vocab]},
                    {"id": 1, "kind": "activation", "dtype": "i32", "shape": ["B"]},
                ],
                "nodes": [{"op": 0, "inputs": [0], "outputs": [1]}],
                "outputs": {"oi.next_ids": 1},
            });
            Graph::from_json(&graph.to_string()).unwrap()
        };
        let read = Graph::from_json(&non_sampling.to_string()).unwrap();
        let a = sampling(17);
        let b = sampling(31);
        assert_eq!(vocab_size(&[&read, &a], Path::new("no-checkpoint")).unwrap(), 17);
        let err = vocab_size(&[&a, &b], Path::new("no-checkpoint")).unwrap_err().to_string();
        assert!(err.contains("different logits"), "{err}");
    }

    #[test]
    fn coordinate_gpu_timing_downgrades_entire_replica_when_any_rank_is_multi_stream() {
        use std::collections::BTreeMap;
        use std::net::TcpListener;
        use std::time::Duration;

        use crate::comm::rendezvous::{Config, Rendezvous};
        use openinfer_api::comm::GroupTable;

        let make_cfg = |rank| Config {
            rank,
            world_size: 2,
            token: "ms-timing".into(),
            name: format!("rank {rank}"),
            timeout: Duration::from_secs(10),
        };
        let groups = GroupTable::new(2, BTreeMap::new()).unwrap();

        // Rank 0 single-stream, Rank 1 multi-stream -> BOTH downgrade Op to Step.
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap().to_string();
        let g1 = groups.clone();
        let r1 = std::thread::spawn(move || {
            let mut job = Job { rendezvous: Rendezvous::join(&addr, make_cfg(1)).unwrap(), groups: g1 };
            coordinate_gpu_timing(true, GpuDetail::Op, Some(&mut job)).unwrap()
        });
        let mut job0 = Job { rendezvous: Rendezvous::host(listener, make_cfg(0)).unwrap(), groups: groups.clone() };
        assert_eq!(coordinate_gpu_timing(false, GpuDetail::Op, Some(&mut job0)).unwrap(), (true, GpuDetail::Step));
        assert_eq!(r1.join().unwrap(), (true, GpuDetail::Step));

        // Neither rank uses multi-stream -> BOTH keep Op.
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap().to_string();
        let g1 = groups.clone();
        let r1 = std::thread::spawn(move || {
            let mut job = Job { rendezvous: Rendezvous::join(&addr, make_cfg(1)).unwrap(), groups: g1 };
            coordinate_gpu_timing(false, GpuDetail::Op, Some(&mut job)).unwrap()
        });
        let mut job0 = Job { rendezvous: Rendezvous::host(listener, make_cfg(0)).unwrap(), groups };
        assert_eq!(coordinate_gpu_timing(false, GpuDetail::Op, Some(&mut job0)).unwrap(), (false, GpuDetail::Op));
        assert_eq!(r1.join().unwrap(), (false, GpuDetail::Op));
    }
}
