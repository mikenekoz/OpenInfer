//! The synchronous Python engine. Construction and execution stay on its device thread.

use std::fmt::Display;
use std::path::Path;
use std::rc::Rc;
use std::sync::Arc;

use openinfer_core::api::cache::{CacheSpec, GroupKind};
use openinfer_core::api::graph::Bindings;
use openinfer_core::api::memory::{DeviceRegion, MemTag, DEFAULT_ALIGN};
use openinfer_core::api::prefix::{NamespaceKey, PrefixIndex};
use openinfer_core::cache::index::{HashIndex, NoneIndex};
use openinfer_core::cache::manager::KvManager;
use openinfer_core::cache::resume::StateRestore;
use openinfer_core::cache::{CachePools, PoolError};
use openinfer_core::device::{self, DeviceArena, HostArena, Stream};
use openinfer_core::engine::device::ExecutorDevice;
use openinfer_core::engine::sched::Limits;
use openinfer_core::engine::{Engine as CoreEngine, EngineConfig, EngineError, Finish, NewRequest, Output, ReqId};
use openinfer_core::exec::{ExecConfig, ExecError, ExecPlan, Executor, Shared};
use openinfer_core::weights::{load, Checkpoint, LoadConfig, LoadReport, WeightError, WeightStore};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};

use super::{compile_ops, parse, parse_cache, parse_manifest};

fn value_err(e: impl Display) -> PyErr {
    PyValueError::new_err(e.to_string())
}

fn runtime_err(e: impl Display) -> PyErr {
    PyRuntimeError::new_err(e.to_string())
}

fn exec_err(e: ExecError) -> PyErr {
    match e {
        ExecError::Config(_)
        | ExecError::Graph(_)
        | ExecError::Plan(_)
        | ExecError::OutOfRange { .. }
        | ExecError::Tensor(_)
        | ExecError::Weight(_) => value_err(e),
        _ => runtime_err(e),
    }
}

fn engine_err(e: EngineError) -> PyErr {
    match e {
        EngineError::Config(_) | EngineError::Request(_) | EngineError::NoRequest(_) => value_err(e),
        _ => runtime_err(e),
    }
}

// Find the largest equal byte share for the paged groups. State pools have a fixed size.
// Pool starts are aligned by the arena, including when groups of both kinds are interleaved.
fn cache_units(spec: &CacheSpec, state_units: u64, max_seq_len: u32, start: u64, remaining: u64) -> PyResult<Vec<u64>> {
    let mut sizes = Vec::new();
    let mut paged = 0;
    for group in spec.groups() {
        let bytes = match group.kind {
            GroupKind::State { .. } => Some(
                group
                    .place(state_units)
                    .ok_or_else(|| value_err(format!("cache group {:?}: {state_units} units overflow", group.name)))?
                    .bytes,
            ),
            GroupKind::Paged { .. } => {
                paged += 1;
                None
            }
            _ => return Err(value_err(format!("unknown cache kind for {:?}", group.name))),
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
        return Err(value_err(format!(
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
                return Err(value_err(format!(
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

fn checkpoint_every(spec: &CacheSpec) -> PyResult<u32> {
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
                .ok_or_else(|| value_err("common state checkpoint alignment exceeds u32"))?;
        }
    }
    Ok(every)
}

fn host_bytes(plan: &ExecPlan, max: &Bindings) -> PyResult<u64> {
    let graph = plan.graph();
    let shapes = graph.max_shapes(max).map_err(value_err)?;
    // One input slot and one aligned slot per named output, plus room for arena alignment.
    let mut bytes = plan.input_bytes() + DEFAULT_ALIGN;
    for &id in graph.outputs().values() {
        let numel = shapes[id].iter().product::<i64>() as u64;
        bytes = graph.tensors()[id]
            .dtype
            .storage_bytes(numel)
            .and_then(|n| n.checked_next_multiple_of(DEFAULT_ALIGN))
            .and_then(|n| bytes.checked_add(n))
            .ok_or_else(|| value_err("host output slots exceed u64"))?;
    }
    Ok(bytes)
}

type StepOutput = (ReqId, Option<u32>, Option<&'static str>);

#[pyclass(unsendable, module = "openinfer._core")]
pub struct Engine {
    engine: CoreEngine<ExecutorDevice>,
    now: u64,
    cancelled: Vec<Output>,
    input_bytes: u64,
    load_report: LoadReport,
}

#[pymethods]
impl Engine {
    #[new]
    #[pyo3(signature = (graph_json, cache_json, manifest_json, checkpoint, *, memory, max_seq_len,
        max_tokens=2048, max_rows=64, decode_buckets=None, state_units=None, prefix_cache=true, device=0))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        graph_json: &str,
        cache_json: &str,
        manifest_json: &str,
        checkpoint: &str,
        memory: u64,
        max_seq_len: u32,
        max_tokens: u32,
        max_rows: u32,
        decode_buckets: Option<Vec<i64>>,
        state_units: Option<u32>,
        prefix_cache: bool,
        device: u32,
    ) -> PyResult<Py<Self>> {
        let graph = parse(graph_json)?;
        let spec = parse_cache(cache_json)?;
        let manifest = parse_manifest(manifest_json)?;
        let checkpoint = Checkpoint::open(Path::new(checkpoint)).map_err(value_err)?;
        if max_seq_len < 2 || max_tokens == 0 || max_rows == 0 || memory == 0 {
            return Err(value_err(
                "max_seq_len must be at least 2 and max_tokens, max_rows and memory must be positive",
            ));
        }
        let max = Bindings { t: Some(max_tokens.into()), b: Some(max_rows.into()), p: None };
        let buckets = decode_buckets.unwrap_or_else(|| {
            [1, 2, 4, 8, 16, 32, 64].into_iter().filter(|&n| n <= i64::from(max_rows.min(max_tokens))).collect()
        });
        let graph_buckets = buckets.into_iter().map(|n| Bindings { t: Some(n), b: Some(n), p: None }).collect();
        let cfg = ExecConfig { max, input_slots: 1, graph_buckets };
        // detach runs on this same thread. Keep the non-Send plan, stream and executor here
        // through compilation, loading and capture; only the Python handle leaves the closure.
        py.detach(move || {
            let ops = compile_ops(&graph).map_err(runtime_err)?;
            device::select(device).map_err(runtime_err)?;
            let plan = ExecPlan::new(graph, ops, device, cfg, Some(&spec)).map_err(exec_err)?;
            let arena = DeviceArena::with_capacity(device, memory).map_err(runtime_err)?;
            let weights = Arc::new(WeightStore::carve(&arena, &[plan.graph()]).map_err(value_err)?);
            let carve = |bytes, tag| (bytes != 0).then(|| arena.carve(bytes, tag)).transpose().map_err(value_err);
            let activations = carve(plan.activation_bytes(), MemTag::Activations)?;
            let input_bytes = plan.input_bytes();
            let inputs = carve(input_bytes, MemTag::Inputs)?;
            let last_region = inputs.as_ref().or(activations.as_ref()).or(weights.region());
            let start = last_region.map_or(0, |r| r.ptr() + r.len());
            let state_units = state_units.map_or(4 * u64::from(max_rows), u64::from);
            let units = cache_units(&spec, state_units, max_seq_len, start, arena.remaining())?;
            let every = checkpoint_every(&spec)?;
            let pools = Arc::new(CachePools::carve(&arena, spec, &units).map_err(|e| match e {
                PoolError::Backend(_) => runtime_err(e),
                _ => value_err(e),
            })?);
            let stream = Rc::new(Stream::new(device).map_err(runtime_err)?);
            let load_report =
                load(&manifest, &checkpoint, &weights, &stream, &LoadConfig::default()).map_err(|e| match &e {
                    WeightError::Weight { name, .. } if name == "<staging>" => runtime_err(e),
                    _ => value_err(e),
                })?;
            let host = HostArena::reserve(host_bytes(&plan, &max)?).map_err(runtime_err)?;
            let shared = Shared { weights, activations, inputs, caches: Some(pools.clone()), stream };
            let exec = Executor::bind(plan, &host, shared).map_err(exec_err)?;
            let index: Box<dyn PrefixIndex> =
                if prefix_cache { Box::new(HashIndex::new()) } else { Box::new(NoneIndex) };
            let kv = KvManager::new(&pools, StateRestore::FromCheckpoint { every }, index).map_err(value_err)?;
            let config = EngineConfig {
                limits: Limits { max_tokens, max_rows },
                max_seq_len,
                decode_streak: 8,
                namespace: NamespaceKey([0; 32]),
            };
            let engine =
                CoreEngine::new(config, kv, ExecutorDevice::new(exec).map_err(engine_err)?).map_err(engine_err)?;
            Python::attach(|py| Py::new(py, Self { engine, now: 0, cancelled: Vec::new(), input_bytes, load_report }))
        })
    }

    #[pyo3(signature = (prompt, max_new_tokens, stop=Vec::new(), priority=0))]
    fn submit(&mut self, prompt: Vec<u32>, max_new_tokens: u32, stop: Vec<u32>, priority: i32) -> PyResult<ReqId> {
        self.now += 1;
        let req = NewRequest { prompt, max_new_tokens, stop_tokens: stop, priority };
        self.engine.submit(req, self.now).map_err(engine_err)
    }

    fn step(&mut self) -> PyResult<Vec<StepOutput>> {
        self.now += 1;
        let outputs = self.engine.step(self.now).map_err(engine_err)?;
        // a step that only preempts frees memory and is progress; a second step in a row with
        // neither device work nor preemption means no pending request can advance
        if self.engine.pending() > 0 && self.engine.stalled_steps() >= 2 {
            return Err(runtime_err("no pending request can advance within the cache budget"));
        }
        Ok(self
            .cancelled
            .drain(..)
            .chain(outputs)
            .map(|o| {
                let finish = o.finish.map(|f| match f {
                    Finish::Stop => "stop",
                    Finish::Length => "length",
                    Finish::Cancelled => "cancelled",
                });
                (o.req, o.token, finish)
            })
            .collect())
    }

    fn cancel(&mut self, req: ReqId) -> PyResult<()> {
        self.now += 1;
        self.cancelled.push(self.engine.cancel(req, self.now).map_err(engine_err)?);
        Ok(())
    }

    fn pending(&self) -> usize {
        self.engine.pending()
    }

    fn last_outputs<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let outputs = PyDict::new(py);
        for (name, out) in self.engine.device().last_outputs() {
            outputs.set_item(name, (&out.shape, out.dtype.name(), PyBytes::new(py, &out.bytes)))?;
        }
        Ok(outputs)
    }

    fn info<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let exec = self.engine.device().executor();
        let info = PyDict::new(py);
        info.set_item("weight_bytes", exec.weights().region().map_or(0, DeviceRegion::len))?;
        info.set_item("activation_bytes", exec.plan().size)?;
        info.set_item("input_bytes", self.input_bytes)?;
        let groups = PyDict::new(py);
        let pools = exec.caches().expect("bound with cache pools");
        for (group, pool) in pools.spec().groups().iter().zip(pools.pools()) {
            let entry = PyDict::new(py);
            entry.set_item("bytes", pool.region().len())?;
            entry.set_item("units", pool.units())?;
            groups.set_item(&group.name, entry)?;
        }
        info.set_item("cache_groups", groups)?;
        info.set_item("decode_buckets", exec.buckets().filter_map(|b| b.b).collect::<Vec<_>>())?;
        let report = PyDict::new(py);
        report.set_item("bytes", self.load_report.bytes)?;
        report.set_item("unused", &self.load_report.unused)?;
        info.set_item("load_report", report)?;
        let stats = exec.stats();
        info.set_item("graph_steps", stats.graph_steps)?;
        info.set_item("eager_steps", stats.eager_steps)?;
        Ok(info)
    }
}
