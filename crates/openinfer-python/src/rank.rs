//! Stages and engines sharing one GPU in this process (`oi.start`). Everything stays on the thread
//! that built it.

use std::collections::BTreeMap;
use std::rc::Rc;

use openinfer_core::config::resolve;
use openinfer_core::rank::Rank as CoreRank;
use openinfer_core::stage::{build_stage, resolve_stage as resolve_core, CallValue};
use openinfer_core::values::ValueId;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};

use crate::engine::{build_err, closed, engine_err, host_tensor, value_err, LocalEngine, StageInput};

/// Parse and check a stage's archive (openinfer_core::stage) and fill in its defaults.
#[pyfunction]
pub fn resolve_stage(archive_json: &str) -> PyResult<String> {
    let resolved = resolve_core(archive_json).map_err(value_err)?;
    Ok(serde_json::to_string(&resolved.archive).expect("plain data"))
}

#[pyclass(unsendable, module = "openinfer._core")]
pub struct Rank {
    /// `None` once closed.
    rank: Option<Rc<CoreRank>>,
}

impl Rank {
    fn rank(&self) -> PyResult<&Rc<CoreRank>> {
        self.rank.as_ref().ok_or_else(closed)
    }
}

/// dtype, shape, bytes.
type ReadArray<'py> = (&'static str, Vec<i64>, Bound<'py, PyBytes>);

/// A call's output: name, value id, shape, dtype.
type CallOutput = (String, u64, Vec<i64>, &'static str);

#[pymethods]
impl Rank {
    #[new]
    fn new(device: u32) -> Self {
        Self { rank: Some(Rc::new(CoreRank::new(device))) }
    }

    /// Build an engine here. The slow part runs without the GIL, on this same thread.
    fn build_engine(&self, py: Python<'_>, archive_json: &str) -> PyResult<Py<LocalEngine>> {
        let rank = self.rank()?.clone();
        let resolved = resolve(archive_json).map_err(value_err)?;
        let engine = LocalEngine::build(rank, resolved)?;
        Py::new(py, engine)
    }

    /// Build a stage here. Returns its number and what it takes.
    fn build_stage<'py>(&self, py: Python<'py>, archive_json: &str) -> PyResult<(usize, Bound<'py, PyDict>)> {
        let rank = self.rank()?;
        let resolved = resolve_core(archive_json).map_err(value_err)?;
        let (stage, report) = build_stage(rank, resolved).map_err(build_err)?;
        let info = PyDict::new(py);
        info.set_item("weight_bytes", report.weight_bytes)?;
        info.set_item("activation_bytes", report.activation_bytes)?;
        info.set_item("input_bytes", report.input_bytes)?;
        info.set_item("output_bytes", report.output_bytes)?;
        info.set_item("unused", report.load.unused)?;
        Ok((rank.add_stage(stage), info))
    }

    /// Call a stage. Its outputs are known at once, each held until `release`.
    fn call(&self, stage: usize, inputs: BTreeMap<String, StageInput>) -> PyResult<Vec<CallOutput>> {
        let rank = self.rank()?;
        let value = |input| match input {
            StageInput::Host(a) => Ok(CallValue::Host(host_tensor(a)?)),
            StageInput::Rows((value, first, rows)) => rank.rows(ValueId(value), first, rows).map_err(engine_err),
        };
        let inputs: BTreeMap<_, _> = inputs.into_iter().map(|(n, a)| Ok((n, value(a)?))).collect::<PyResult<_>>()?;
        let out = rank.call(stage, inputs).map_err(engine_err)?;
        let values = rank.values().borrow();
        Ok(out
            .into_iter()
            .map(|(name, id)| {
                let info = values.info(id).expect("just opened");
                (name, id.0, info.shape.clone(), info.dtype.name())
            })
            .collect())
    }

    /// Run a batch of every stage that can, for someone who waits for value `wanted`. Returns
    /// whether anything moved.
    fn step(&self, wanted: u64) -> PyResult<bool> {
        let rank = self.rank()?;
        let ran = rank.run_imports().map_err(engine_err)? | rank.run_stages().map_err(engine_err)?;
        Ok(ran | rank.unstick(&[vec![ValueId(wanted)]]).map_err(engine_err)?)
    }

    fn is_ready(&self, value: u64) -> PyResult<bool> {
        self.rank()?.values().borrow().is_ready(ValueId(value)).map_err(value_err)
    }

    /// A value in host memory; None while it is not ready.
    fn read<'py>(&self, py: Python<'py>, value: u64) -> PyResult<Option<ReadArray<'py>>> {
        let t = self.rank()?.read(ValueId(value)).map_err(engine_err)?;
        Ok(t.map(|t| (t.dtype.name(), t.shape, PyBytes::new(py, &t.bytes))))
    }

    /// Let go of a value. Nothing to do once closed.
    fn release(&self, value: u64) -> PyResult<()> {
        match &self.rank {
            Some(rank) => rank.values().borrow_mut().release(ValueId(value)).map_err(value_err),
            None => Ok(()),
        }
    }

    /// Calls waiting, values computed / reused / evicted, and output memory in use.
    fn info<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let rank = self.rank()?;
        let values = rank.values().borrow();
        let (stats, (used, total)) = (values.stats(), values.usage());
        let info = PyDict::new(py);
        info.set_item("waiting_calls", rank.waiting_calls())?;
        info.set_item("computed", stats.computed)?;
        info.set_item("reused", stats.reused)?;
        info.set_item("evicted", stats.evicted)?;
        info.set_item("used_bytes", u64::from(used) * openinfer_core::values::UNIT)?;
        info.set_item("output_bytes", u64::from(total) * openinfer_core::values::UNIT)?;
        Ok(info)
    }

    /// Free the stages and every value. Close the engines first.
    fn close(&mut self) {
        self.rank = None;
    }
}

type Shapes = BTreeMap<String, (Vec<i64>, String)>;

#[pyfunction]
#[pyo3(signature = (archive_json, inputs, items=None))]
pub fn stage_shapes(archive_json: &str, inputs: BTreeMap<String, Vec<i64>>, items: Option<i64>) -> PyResult<Shapes> {
    let resolved = resolve_core(archive_json).map_err(value_err)?;
    let (_, outputs) = resolved.signature.shard_shapes(inputs, items).map_err(value_err)?;
    Ok(resolved
        .signature
        .output_names()
        .zip(outputs)
        .map(|(name, (shape, dtype))| (name.to_owned(), (shape, dtype.to_string())))
        .collect())
}
