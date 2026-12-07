//! [`ExecutorDevice`]: runs lowered steps on an executor (synchronously, on its thread).

use std::collections::BTreeMap;

use openinfer_api::dtype::DType;
use openinfer_api::graph::Bindings;

use super::core::{Device, EngineError};
use super::lower::{cache_input, Lowered, NEXT_IDS};
use crate::exec::Executor;

pub struct ExecutorDevice {
    exec: Executor,
    debug_outputs: Vec<(String, DType)>,
    last_outputs: BTreeMap<String, HostOutput>,
}

/// A named output of the last device step, including any bucket padding.
pub struct HostOutput {
    pub shape: Vec<i64>,
    pub dtype: DType,
    pub bytes: Vec<u8>,
}

impl ExecutorDevice {
    /// `exec`'s graph must output `oi.next_ids` and take only framework-defined inputs.
    pub fn new(exec: Executor) -> Result<Self, EngineError> {
        if !exec.graph().outputs().contains_key(NEXT_IDS) {
            return Err(EngineError::Config(format!("the graph has no {NEXT_IDS:?} output")));
        }
        if let Some((name, _)) = exec.graph().inputs().find(|(n, _)| !n.starts_with("oi.")) {
            return Err(EngineError::Config(format!("graph input {name:?} is not a framework-defined input")));
        }
        let debug_outputs = exec
            .graph()
            .outputs()
            .iter()
            .filter(|(name, _)| name.as_str() != NEXT_IDS)
            .map(|(name, &id)| (name.clone(), exec.graph().tensors()[id].dtype))
            .collect();
        Ok(Self { exec, debug_outputs, last_outputs: BTreeMap::new() })
    }

    pub fn executor(&self) -> &Executor {
        &self.exec
    }

    /// Extra graph outputs from the last run. Empty before the first run.
    pub fn last_outputs(&self) -> &BTreeMap<String, HostOutput> {
        &self.last_outputs
    }
}

impl Device for ExecutorDevice {
    fn has_input(&self, name: &str) -> bool {
        self.exec.graph().inputs().any(|(n, _)| n == name)
    }

    fn block_table_width(&self, group: &str) -> Option<u32> {
        let name = cache_input(group, "block_table");
        let (_, id) = self.exec.graph().inputs().find(|(n, _)| *n == name)?;
        let shape = &self.exec.graph().tensors()[id].shape;
        shape.get(1)?.eval(&Bindings::default()).ok().map(|w| w as u32)
    }

    fn decode_bucket(&self, rows: u32) -> Option<Bindings> {
        let rows = rows as i64;
        self.exec.buckets().filter(|b| b.t == b.b && b.b.is_some_and(|n| n >= rows)).min_by_key(|b| b.b).copied()
    }

    fn run(&mut self, step: &Lowered) -> Result<Vec<i32>, EngineError> {
        let err = |e: crate::exec::ExecError| EngineError::Device(e.to_string());
        let names: Vec<String> = self.exec.graph().inputs().map(|(n, _)| n.to_owned()).collect();
        let mut inputs = self.exec.begin(step.bindings).map_err(err)?;
        for name in &names {
            let (_, values) =
                step.inputs.iter().find(|(n, _)| n == name).ok_or_else(|| {
                    EngineError::Device(format!("graph input {name:?} is not produced by the engine"))
                })?;
            inputs.set(name, values).map_err(err)?;
        }
        let ticket = inputs.submit().map_err(err)?;
        let out = self.exec.finish(ticket).map_err(err)?;
        for (name, dtype) in &self.debug_outputs {
            let host = self.last_outputs.entry(name.clone()).or_insert_with(|| HostOutput {
                shape: Vec::new(),
                dtype: *dtype,
                bytes: Vec::new(),
            });
            out.shape(name).map_err(err)?.clone_into(&mut host.shape);
            out.bytes(name).map_err(err)?.clone_into(&mut host.bytes);
        }
        Ok(out.get::<i32>(NEXT_IDS).map_err(err)?.to_vec())
    }
}
