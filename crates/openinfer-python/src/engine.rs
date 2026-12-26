//! The synchronous Python engine. Construction and execution stay on its device thread.

use std::collections::BTreeMap;
use std::fmt::Display;
use std::rc::Rc;

use openinfer_core::config::{resolve, Resolved};
use openinfer_core::engine::device::ExecutorDevice;
use openinfer_core::engine::{
    build_engine_on, BuildError, BuildReport, Engine as CoreEngine, EngineError, Finish, HostTensor, InputValue,
    NewRequest, Output, PlacedRows, ReqId, Sampling,
};
use openinfer_core::rank::Rank;
use openinfer_core::trace::{CaptureState, TraceError};
use openinfer_core::values::ValueId;
use pyo3::exceptions::{PyOSError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::pybacked::PyBackedBytes;
use pyo3::types::{PyBytes, PyDict};

pub(crate) fn value_err(e: impl Display) -> PyErr {
    PyValueError::new_err(e.to_string())
}

pub(crate) fn runtime_err(e: impl Display) -> PyErr {
    PyRuntimeError::new_err(e.to_string())
}

pub(crate) fn build_err(e: BuildError) -> PyErr {
    match e {
        BuildError::Config(message) => PyValueError::new_err(message),
        BuildError::Device(message) => PyRuntimeError::new_err(message),
    }
}

pub(crate) fn engine_err(e: EngineError) -> PyErr {
    match e {
        EngineError::Config(_) | EngineError::Request(_) | EngineError::NoRequest(_) => value_err(e),
        EngineError::Trace(TraceError::Io { .. }) => PyOSError::new_err(e.to_string()),
        EngineError::Trace(_) => value_err(e),
        _ => runtime_err(e),
    }
}

pub(crate) fn closed() -> PyErr {
    runtime_err("engine is closed")
}

/// A host array: dtype, shape, bytes.
pub(crate) type HostArray = (String, Vec<i64>, PyBackedBytes);

/// What a stage is called with: an array, or rows of a value as (value, first, rows).
#[derive(FromPyObject)]
pub(crate) enum StageInput {
    Host(HostArray),
    Rows((u64, u32, u32)),
}

pub(crate) fn host_tensor((dtype, shape, bytes): HostArray) -> PyResult<HostTensor> {
    Ok(HostTensor { shape, dtype: dtype.parse().map_err(value_err)?, bytes: bytes.to_vec() })
}

/// What a request gives for an input.
#[derive(FromPyObject)]
pub(crate) enum Input {
    Host(HostArray),
    /// (value, token, row, rows) in order of tokens.
    Rows(Vec<(u64, u32, u32, u32)>),
}

type StepOutput = (ReqId, Option<u32>, Option<&'static str>);
type DetailedStepOutput = (ReqId, Option<u32>, Option<&'static str>, Option<(f32, Vec<(u32, f32)>)>);

#[pyclass(unsendable, module = "openinfer._core")]
pub struct LocalEngine {
    /// `None` once closed.
    engine: Option<CoreEngine<ExecutorDevice>>,
    /// What it shares with the stages it runs with.
    rank: Option<Rc<Rank>>,
    now: u64,
    cancelled: Vec<Output>,
    /// Rounds in a row in which nothing moved although requests wait for values.
    stuck: u32,
    report: BuildReport,
}

impl LocalEngine {
    /// Build an engine on `rank`, on the calling thread.
    pub(crate) fn build(rank: Rc<Rank>, resolved: Resolved) -> PyResult<Self> {
        let trace = resolved.trace.clone();
        let (mut engine, report) = build_engine_on(&rank, resolved, None).map_err(build_err)?;
        if let Some(spec) = &trace {
            engine.arm(spec).map_err(engine_err)?;
        }
        Ok(Self { engine: Some(engine), rank: Some(rank), now: 0, cancelled: Vec::new(), stuck: 0, report })
    }

    fn engine(&self) -> PyResult<&CoreEngine<ExecutorDevice>> {
        self.engine.as_ref().ok_or_else(closed)
    }

    fn advance(&mut self) -> PyResult<impl Iterator<Item = DetailedStepOutput> + '_> {
        let engine = self.engine.as_mut().ok_or_else(closed)?;
        self.now += 1;
        let rank = self.rank.as_ref().ok_or_else(closed)?;
        let ran = rank.run_imports().map_err(engine_err)? | rank.run_stages().map_err(engine_err)?;
        let outputs = engine.step(self.now).map_err(engine_err)?;
        let moved = rank.unstick(&engine.waiting_values().collect::<Vec<_>>()).map_err(engine_err)?;
        let progress = ran || moved || !outputs.is_empty() || !engine.waits_for_values();
        self.stuck = if progress { 0 } else { self.stuck + 1 };
        if self.stuck >= 2 {
            return Err(runtime_err("every pending request waits for values that do not fit in their stage's memory"));
        }
        // A round containing only preemption is progress. Two stalled rounds mean that no
        // pending request can advance.
        if engine.pending() > 0 && engine.stalled_steps() >= 2 {
            return Err(runtime_err("no pending request can advance within the cache budget"));
        }
        Ok(self.cancelled.drain(..).chain(outputs).map(|o| {
            let finish = o.finish.map(|f| match f {
                Finish::Stop => "stop",
                Finish::Length => "length",
                Finish::Cancelled => "cancelled",
                Finish::Error => "error",
            });
            (o.req, o.token, finish, o.logprobs.map(|p| (p.logprob, p.top)))
        }))
    }
}

#[pymethods]
impl LocalEngine {
    /// Resolve an archive and build its engine on the calling thread. A wrong archive fails before
    /// the slow build.
    #[new]
    #[pyo3(signature = (archive_json, *, device=0))]
    fn new(py: Python<'_>, archive_json: &str, device: u32) -> PyResult<Py<Self>> {
        // detach runs on this same thread; only the Python handle leaves the closure.
        let resolved = resolve(archive_json).map_err(value_err)?;
        py.detach(move || {
            let engine = Self::build(Rc::new(Rank::new(device)), resolved)?;
            Python::attach(|py| Py::new(py, engine))
        })
    }

    /// Free the engine now (its device memory included); later calls fail. Closing twice is fine.
    fn close(&mut self) {
        self.engine = None;
        self.rank = None;
    }

    #[pyo3(signature = (prompt, max_new_tokens, stop=Vec::new(), priority=0, *,
        temperature=0.0, top_p=1.0, top_k=0, min_p=0.0, seed=0, top_logprobs=None, checkpoint_hints=Vec::new(),
        inputs=BTreeMap::new(), plan_json=None))]
    #[allow(clippy::too_many_arguments)]
    fn submit(
        &mut self,
        prompt: Vec<u32>,
        max_new_tokens: u32,
        stop: Vec<u32>,
        priority: i32,
        temperature: f32,
        top_p: f32,
        top_k: u32,
        min_p: f32,
        seed: u64,
        top_logprobs: Option<u32>,
        checkpoint_hints: Vec<u32>,
        inputs: BTreeMap<String, Input>,
        plan_json: Option<&str>,
    ) -> PyResult<ReqId> {
        let engine = self.engine.as_mut().ok_or_else(closed)?;
        let inputs = inputs
            .into_iter()
            .map(|(name, input)| {
                let placed = |(value, token, row, len)| PlacedRows { value: ValueId(value), token, row, len };
                Ok(match input {
                    Input::Host(array) => (name, InputValue::Host(host_tensor(array)?)),
                    Input::Rows(rows) => (name, InputValue::Rows(rows.into_iter().map(placed).collect())),
                })
            })
            .collect::<PyResult<_>>()?;
        self.now += 1;
        let sampling = Sampling { temperature, top_p, top_k, min_p, seed, top_logprobs };
        let stop_tokens = stop;
        let req = NewRequest { prompt, max_new_tokens, stop_tokens, priority, sampling, inputs, trace_id: None };
        engine
            .submit_plan(
                req,
                checkpoint_hints,
                self.now,
                plan_json.map(serde_json::from_str).transpose().map_err(value_err)?,
            )
            .map_err(engine_err)
    }

    fn step(&mut self) -> PyResult<Vec<StepOutput>> {
        Ok(self.advance()?.map(|(req, token, finish, _)| (req, token, finish)).collect())
    }

    fn step_detailed(&mut self) -> PyResult<Vec<DetailedStepOutput>> {
        Ok(self.advance()?.collect())
    }

    fn cancel(&mut self, req: ReqId) -> PyResult<()> {
        let engine = self.engine.as_mut().ok_or_else(closed)?;
        self.now += 1;
        self.cancelled.push(engine.cancel(req, self.now).map_err(engine_err)?);
        Ok(())
    }

    fn pending(&self) -> PyResult<usize> {
        Ok(self.engine()?.pending())
    }

    /// The capture armed at construction: None without one.
    fn trace_status<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        let Some(status) = self.engine()?.trace_status() else { return Ok(None) };
        let d = PyDict::new(py);
        d.set_item("path", status.path.to_string_lossy())?;
        let state = match status.state {
            CaptureState::Armed => "armed",
            CaptureState::Open => "open",
            CaptureState::Closed => "closed",
        };
        d.set_item("state", state)?;
        match status.result {
            Some(Ok(r)) => {
                d.set_item("events", r.events)?;
                d.set_item("dropped", r.dropped)?;
                d.set_item("truncated", r.truncated)?;
                d.set_item("bytes", r.bytes)?;
            }
            Some(Err(e)) => d.set_item("error", e)?,
            None => {}
        }
        Ok(Some(d))
    }

    /// Close the capture now; the file is complete when this returns.
    fn stop_trace(&mut self) -> PyResult<()> {
        let engine = self.engine.as_mut().ok_or_else(closed)?;
        let status = engine.trace_status().ok_or_else(|| value_err("this engine has no capture"))?;
        engine.disarm(status.id).map_err(engine_err)
    }

    fn last_outputs<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let outputs = PyDict::new(py);
        for (name, out) in self.engine()?.device().last_outputs() {
            outputs.set_item(name, (&out.shape, out.dtype.name(), PyBytes::new(py, &out.bytes)))?;
        }
        Ok(outputs)
    }

    fn info<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let engine = self.engine()?;
        let info = PyDict::new(py);
        info.set_item("weight_bytes", self.report.weight_bytes)?;
        info.set_item("activation_bytes", self.report.activation_bytes)?;
        info.set_item("retained_bytes", self.report.retained_bytes)?;
        info.set_item("input_bytes", self.report.input_bytes)?;
        info.set_item("comm_bytes", self.report.comm_bytes)?;
        let groups = PyDict::new(py);
        for (name, bytes, units) in &self.report.cache_groups {
            let entry = PyDict::new(py);
            entry.set_item("bytes", bytes)?;
            entry.set_item("units", units)?;
            groups.set_item(name, entry)?;
        }
        info.set_item("cache_groups", groups)?;
        info.set_item("buckets", &self.report.buckets)?;
        let report = PyDict::new(py);
        report.set_item("bytes", self.report.load.bytes)?;
        report.set_item("unused", &self.report.load.unused)?;
        info.set_item("load_report", report)?;
        let stats = engine.device().stats();
        info.set_item("graph_steps", stats.graph_steps)?;
        info.set_item("eager_steps", stats.eager_steps)?;
        let stats = engine.stats();
        info.set_item("checkpoints_requested", stats.checkpoints_requested)?;
        info.set_item("checkpoints_reserved", stats.checkpoints_reserved)?;
        info.set_item("checkpoints_dropped", stats.checkpoints_dropped)?;
        info.set_item("checkpoints_evicted_probation", stats.checkpoints_evicted_probation)?;
        info.set_item("checkpoints_evicted_protected", stats.checkpoints_evicted_protected)?;
        info.set_item("checkpoint_tokens_lost", stats.checkpoint_tokens_lost)?;
        Ok(info)
    }
}
