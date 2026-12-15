//! The synchronous Python engine. Construction and execution stay on its device thread.

use std::fmt::Display;

use openinfer_core::engine::device::ExecutorDevice;
use openinfer_core::engine::{
    build_engine, BuildConfig, BuildError, BuildReport, CheckpointPolicy, Engine as CoreEngine, EngineError, Finish,
    NewRequest, Output, ReqId, Sampling,
};
use openinfer_core::trace::{CaptureSpec, CaptureState, GpuDetail, TraceError};
use pyo3::exceptions::{PyOSError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};

use super::{parse, parse_cache, parse_manifest};

fn value_err(e: impl Display) -> PyErr {
    PyValueError::new_err(e.to_string())
}

fn runtime_err(e: impl Display) -> PyErr {
    PyRuntimeError::new_err(e.to_string())
}

fn build_err(e: BuildError) -> PyErr {
    match e {
        BuildError::Config(message) => PyValueError::new_err(message),
        BuildError::Device(message) => PyRuntimeError::new_err(message),
    }
}

fn engine_err(e: EngineError) -> PyErr {
    match e {
        EngineError::Config(_) | EngineError::Request(_) | EngineError::NoRequest(_) => value_err(e),
        EngineError::Trace(TraceError::Io { .. }) => PyOSError::new_err(e.to_string()),
        EngineError::Trace(_) => value_err(e),
        _ => runtime_err(e),
    }
}

type StepOutput = (ReqId, Option<u32>, Option<&'static str>);
type DetailedStepOutput = (ReqId, Option<u32>, Option<&'static str>, Option<(f32, Vec<(u32, f32)>)>);

#[pyclass(unsendable, module = "openinfer._core")]
pub struct Engine {
    engine: CoreEngine<ExecutorDevice>,
    now: u64,
    cancelled: Vec<Output>,
    report: BuildReport,
}

impl Engine {
    fn advance(&mut self) -> PyResult<impl Iterator<Item = DetailedStepOutput> + '_> {
        self.now += 1;
        let outputs = self.engine.step(self.now).map_err(engine_err)?;
        // A round containing only preemption is progress. Two stalled rounds mean that no
        // pending request can advance.
        if self.engine.pending() > 0 && self.engine.stalled_steps() >= 2 {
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
impl Engine {
    #[new]
    #[pyo3(signature = (graph_json, cache_json, manifest_json, checkpoint, *, memory, max_seq_len,
        max_tokens=2048, max_rows=64, decode_buckets=None, state_units=None, prefix_cache=true,
        checkpoints_per_request=2, checkpoint_spacing=256, device=0, trace=None))]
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
        checkpoints_per_request: u32,
        checkpoint_spacing: u32,
        device: u32,
        trace: Option<&str>,
    ) -> PyResult<Py<Self>> {
        // a bad spec fails before the slow build
        let trace = trace.map(CaptureSpec::from_json).transpose().map_err(value_err)?;
        let cfg = BuildConfig {
            graph: parse(graph_json)?,
            cache: parse_cache(cache_json)?,
            manifest: parse_manifest(manifest_json)?,
            checkpoint: checkpoint.into(),
            memory,
            max_seq_len,
            max_tokens,
            max_rows,
            decode_buckets,
            state_units,
            prefix_cache,
            checkpoint_policy: CheckpointPolicy {
                max_per_request: checkpoints_per_request,
                min_spacing: checkpoint_spacing,
            },
            device,
            // the startup capture's detail is prepared; step always is
            gpu_timing: trace.as_ref().map_or(GpuDetail::Step, |t| t.gpu.max(GpuDetail::Step)),
        };
        // detach runs on this same thread; only the Python handle leaves the closure.
        py.detach(move || {
            let (mut engine, report) = build_engine(cfg).map_err(build_err)?;
            if let Some(spec) = &trace {
                engine.arm(spec).map_err(engine_err)?;
            }
            Python::attach(|py| Py::new(py, Self { engine, now: 0, cancelled: Vec::new(), report }))
        })
    }

    #[pyo3(signature = (prompt, max_new_tokens, stop=Vec::new(), priority=0, *,
        temperature=0.0, top_p=1.0, top_k=0, min_p=0.0, seed=0, top_logprobs=None, checkpoint_hints=Vec::new()))]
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
    ) -> PyResult<ReqId> {
        self.now += 1;
        let sampling = Sampling { temperature, top_p, top_k, min_p, seed, top_logprobs };
        let req = NewRequest { prompt, max_new_tokens, stop_tokens: stop, priority, sampling, trace_id: None };
        self.engine.submit_with_checkpoint_hints(req, checkpoint_hints, self.now).map_err(engine_err)
    }

    fn step(&mut self) -> PyResult<Vec<StepOutput>> {
        Ok(self.advance()?.map(|(req, token, finish, _)| (req, token, finish)).collect())
    }

    fn step_detailed(&mut self) -> PyResult<Vec<DetailedStepOutput>> {
        Ok(self.advance()?.collect())
    }

    fn cancel(&mut self, req: ReqId) -> PyResult<()> {
        self.now += 1;
        self.cancelled.push(self.engine.cancel(req, self.now).map_err(engine_err)?);
        Ok(())
    }

    fn pending(&self) -> usize {
        self.engine.pending()
    }

    /// The capture armed at construction: None without one.
    fn trace_status<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        let Some(status) = self.engine.trace_status() else { return Ok(None) };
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
        let status = self.engine.trace_status().ok_or_else(|| value_err("this engine has no capture"))?;
        self.engine.disarm(status.id).map_err(engine_err)
    }

    fn last_outputs<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let outputs = PyDict::new(py);
        for (name, out) in self.engine.device().last_outputs() {
            outputs.set_item(name, (&out.shape, out.dtype.name(), PyBytes::new(py, &out.bytes)))?;
        }
        Ok(outputs)
    }

    fn info<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let info = PyDict::new(py);
        info.set_item("weight_bytes", self.report.weight_bytes)?;
        info.set_item("activation_bytes", self.report.activation_bytes)?;
        info.set_item("input_bytes", self.report.input_bytes)?;
        let groups = PyDict::new(py);
        for (name, bytes, units) in &self.report.cache_groups {
            let entry = PyDict::new(py);
            entry.set_item("bytes", bytes)?;
            entry.set_item("units", units)?;
            groups.set_item(name, entry)?;
        }
        info.set_item("cache_groups", groups)?;
        info.set_item("decode_buckets", &self.report.decode_buckets)?;
        let report = PyDict::new(py);
        report.set_item("bytes", self.report.load.bytes)?;
        report.set_item("unused", &self.report.load.unused)?;
        info.set_item("load_report", report)?;
        let stats = self.engine.device().executor().stats();
        info.set_item("graph_steps", stats.graph_steps)?;
        info.set_item("eager_steps", stats.eager_steps)?;
        let stats = self.engine.stats();
        info.set_item("checkpoints_requested", stats.checkpoints_requested)?;
        info.set_item("checkpoints_reserved", stats.checkpoints_reserved)?;
        info.set_item("checkpoints_dropped", stats.checkpoints_dropped)?;
        info.set_item("checkpoints_evicted_probation", stats.checkpoints_evicted_probation)?;
        info.set_item("checkpoints_evicted_protected", stats.checkpoints_evicted_protected)?;
        info.set_item("checkpoint_tokens_lost", stats.checkpoint_tokens_lost)?;
        Ok(info)
    }
}
