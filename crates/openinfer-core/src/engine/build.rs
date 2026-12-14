//! Build an executor-backed engine on its device thread.

use std::fmt::Display;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::Arc;

use openinfer_api::cache::{CacheSpec, GroupKind};
use openinfer_api::dtype::DType;
use openinfer_api::graph::{Bindings, Graph, TensorKind};
use openinfer_api::memory::{DeviceRegion, MemTag, DEFAULT_ALIGN};
use openinfer_api::prefix::{NamespaceKey, PrefixIndex};
use openinfer_api::trace::Tracer;
use openinfer_api::weights::WeightManifest;

use super::device::ExecutorDevice;
use super::lower::NEXT_IDS;
use super::sched::{CheckpointPolicy, Limits};
use super::{Engine, EngineConfig};
use crate::cache::index::{HashIndex, NoneIndex};
use crate::cache::manager::KvManager;
use crate::cache::resume::StateRestore;
use crate::cache::{CachePools, PoolError};
use crate::device::{self, DeviceArena, HostArena, Stream};
use crate::exec::{ExecConfig, ExecError, ExecPlan, Executor, Shared};
use crate::graph::resolve_ops;
use crate::ops::{Compiler, OpDef, OpError, OpRegistry};
use crate::weights::{load, Checkpoint, LoadConfig, LoadReport, WeightError, WeightStore};

/// Everything needed to build an engine on the calling thread (which becomes its device thread).
#[derive(Clone, Debug)]
pub struct BuildConfig {
    pub graph: Graph,
    pub cache: CacheSpec,
    pub manifest: WeightManifest,
    pub checkpoint: PathBuf,
    pub memory: u64,
    pub max_seq_len: u32,
    pub max_tokens: u32,
    pub max_rows: u32,
    /// None: powers of two up to 64 that fit max_rows and max_tokens.
    pub decode_buckets: Option<Vec<i64>>,
    /// None: 4 * max_rows.
    pub state_units: Option<u32>,
    pub prefix_cache: bool,
    pub checkpoint_policy: CheckpointPolicy,
    pub device: u32,
}

/// What was built (for `info()` and logs).
#[derive(Clone, Debug)]
pub struct BuildReport {
    pub weight_bytes: u64,
    pub activation_bytes: u64,
    pub input_bytes: u64,
    /// Name, bytes, and units per cache group in spec order.
    pub cache_groups: Vec<(String, u64, u64)>,
    pub decode_buckets: Vec<i64>,
    pub load: LoadReport,
}

#[derive(Debug, thiserror::Error)]
pub enum BuildError {
    /// The configuration, graph, spec, manifest or checkpoint is wrong (a user error).
    #[error("{0}")]
    Config(String),
    /// The device failed (CUDA, out of memory, ...).
    #[error("{0}")]
    Device(String),
}

fn config_err(e: impl Display) -> BuildError {
    BuildError::Config(e.to_string())
}

fn device_err(e: impl Display) -> BuildError {
    BuildError::Device(e.to_string())
}

fn exec_err(e: ExecError) -> BuildError {
    match e {
        ExecError::Config(_)
        | ExecError::Graph(_)
        | ExecError::Plan(_)
        | ExecError::OutOfRange { .. }
        | ExecError::Tensor(_)
        | ExecError::Weight(_) => config_err(e),
        _ => device_err(e),
    }
}

/// Compile and load the graph's ops in declaration order.
pub fn compile_ops(graph: &Graph) -> Result<Vec<Arc<OpDef>>, OpError> {
    resolve_ops(graph, &mut OpRegistry::new(), &Compiler::detect()?)
}

/// Compile, allocate, load weights and capture the decode buckets on the calling thread.
pub fn build_engine(cfg: BuildConfig) -> Result<(Engine<ExecutorDevice>, BuildReport), BuildError> {
    let BuildConfig {
        graph,
        cache: spec,
        manifest,
        checkpoint,
        memory,
        max_seq_len,
        max_tokens,
        max_rows,
        decode_buckets,
        state_units,
        prefix_cache,
        checkpoint_policy,
        device,
    } = cfg;
    let vocab_size = vocab_size(&graph, &checkpoint)?;
    let checkpoint = Checkpoint::open(&checkpoint).map_err(config_err)?;
    if max_seq_len < 2 || max_tokens == 0 || max_rows == 0 || memory == 0 {
        return Err(config_err("max_seq_len must be at least 2 and max_tokens, max_rows and memory must be positive"));
    }
    let max = Bindings { t: Some(max_tokens.into()), b: Some(max_rows.into()), p: None };
    let buckets = decode_buckets.unwrap_or_else(|| {
        [1, 2, 4, 8, 16, 32, 64].into_iter().filter(|&n| n <= i64::from(max_rows.min(max_tokens))).collect()
    });
    let graph_buckets = buckets.into_iter().map(|n| Bindings { t: Some(n), b: Some(n), p: None }).collect();
    let cfg = ExecConfig { max, input_slots: 1, graph_buckets };
    let ops = compile_ops(&graph).map_err(device_err)?;
    device::select(device).map_err(device_err)?;
    let plan = ExecPlan::new(graph, ops, device, cfg, Some(&spec)).map_err(exec_err)?;
    let arena = DeviceArena::with_capacity(device, memory).map_err(device_err)?;
    let weights = Arc::new(WeightStore::carve(&arena, &[plan.graph()]).map_err(config_err)?);
    let carve = |bytes, tag| (bytes != 0).then(|| arena.carve(bytes, tag)).transpose().map_err(config_err);
    let activations = carve(plan.activation_bytes(), MemTag::Activations)?;
    let input_bytes = plan.input_bytes();
    let inputs = carve(input_bytes, MemTag::Inputs)?;
    let last_region = inputs.as_ref().or(activations.as_ref()).or(weights.region());
    let start = last_region.map_or(0, |r| r.ptr() + r.len());
    let state_units = state_units.map_or(4 * u64::from(max_rows), u64::from);
    let units = cache_units(&spec, state_units, max_seq_len, start, arena.remaining())?;
    let every = checkpoint_every(&spec)?;
    let pools = Arc::new(CachePools::carve(&arena, spec, &units).map_err(|e| match e {
        PoolError::Backend(_) => device_err(e),
        _ => config_err(e),
    })?);
    let stream = Rc::new(Stream::new(device).map_err(device_err)?);
    let load = load(&manifest, &checkpoint, &weights, &stream, &LoadConfig::default()).map_err(|e| match &e {
        WeightError::Weight { name, .. } if name == "<staging>" => device_err(e),
        _ => config_err(e),
    })?;
    let host = HostArena::reserve(host_bytes(&plan, &max)?).map_err(device_err)?;
    let shared = Shared { weights, activations, inputs, caches: Some(pools.clone()), stream };
    let exec = Executor::bind(plan, &host, shared).map_err(exec_err)?;
    let index: Box<dyn PrefixIndex> = if prefix_cache { Box::new(HashIndex::new()) } else { Box::new(NoneIndex) };
    let kv = KvManager::new(&pools, StateRestore::FromCheckpoint { every }, index).map_err(config_err)?;
    let config = EngineConfig {
        limits: Limits { max_tokens, max_rows },
        max_seq_len,
        vocab_size,
        decode_streak: 8,
        namespace: NamespaceKey([0; 32]),
        checkpoints: checkpoint_policy,
    };
    let tracer = Tracer::new();
    let device = ExecutorDevice::new(exec, tracer.clone()).map_err(config_err)?;
    let engine = Engine::new(config, kv, device, tracer).map_err(config_err)?;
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

// Find the largest equal byte share for the paged groups. State pools have a fixed size.
// Pool starts are aligned by the arena, including when groups of both kinds are interleaved.
fn cache_units(
    spec: &CacheSpec,
    state_units: u64,
    max_seq_len: u32,
    start: u64,
    remaining: u64,
) -> Result<Vec<u64>, BuildError> {
    let mut sizes = Vec::new();
    let mut paged = 0;
    for group in spec.groups() {
        let bytes = match group.kind {
            GroupKind::State { .. } => Some(
                group
                    .place(state_units)
                    .ok_or_else(|| config_err(format!("cache group {:?}: {state_units} units overflow", group.name)))?
                    .bytes,
            ),
            GroupKind::Paged { .. } => {
                paged += 1;
                None
            }
            _ => return Err(config_err(format!("unknown cache kind for {:?}", group.name))),
        };
        sizes.push((group.align().max(DEFAULT_ALIGN), bytes));
    }
    let fits = |share| {
        let end = sizes.iter().try_fold(start, |at, &(align, size)| {
            at.checked_next_multiple_of(align)?.checked_add(size.unwrap_or(share))
        });
        end.is_some_and(|end| end - start <= remaining)
    };
    if !fits(0) {
        return Err(config_err(format!(
            "state pools with {state_units} units each exceed the remaining {remaining} bytes"
        )));
    }
    let (mut lo, mut hi) = (0, remaining.checked_div(paged).unwrap_or(0));
    while lo < hi {
        let share = lo + (hi - lo).div_ceil(2);
        if fits(share) {
            lo = share;
        } else {
            hi = share - 1;
        }
    }
    spec.groups().iter().map(|group| {
        if let GroupKind::Paged { block_size, .. } = group.kind {
            let units = group.units_fitting(lo);
            let needed = u64::from(max_seq_len.div_ceil(block_size)) + 1; // includes the null page
            if units < needed {
                return Err(config_err(format!(
                    "cache group {:?}: {lo} bytes fit {units} units, need {needed} for max_seq_len={max_seq_len} including the null page",
                    group.name
                )));
            }
            Ok(units)
        } else {
            Ok(state_units)
        }
    }).collect()
}

fn checkpoint_every(spec: &CacheSpec) -> Result<u32, BuildError> {
    // A checkpoint must satisfy every state group's alignment.
    let mut every = spec.base_block_size();
    for group in spec.groups() {
        if let GroupKind::State { checkpoint_align, .. } = group.kind {
            let (mut gcd, mut b) = (every, checkpoint_align);
            while b != 0 {
                (gcd, b) = (b, gcd % b);
            }
            every = (every / gcd)
                .checked_mul(checkpoint_align)
                .ok_or_else(|| config_err("common state checkpoint alignment exceeds u32"))?;
        }
    }
    Ok(every)
}

fn host_bytes(plan: &ExecPlan, max: &Bindings) -> Result<u64, BuildError> {
    let graph = plan.graph();
    let shapes = graph.max_shapes(max).map_err(config_err)?;
    // One input slot and one aligned slot per named output, plus room for arena alignment.
    let mut bytes = plan.input_bytes() + DEFAULT_ALIGN;
    for &id in graph.outputs().values() {
        let numel = shapes[id].iter().product::<i64>() as u64;
        bytes = graph.tensors()[id]
            .dtype
            .storage_bytes(numel)
            .and_then(|n| n.checked_next_multiple_of(DEFAULT_ALIGN))
            .and_then(|n| bytes.checked_add(n))
            .ok_or_else(|| config_err("host output slots exceed u64"))?;
    }
    Ok(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn vocab_bound_comes_from_the_logits_used_to_sample() {
        let graph = json!({
            "version": 1,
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
