//! [`ExecutorDevice`]: runs lowered steps on an executor (synchronously, on its thread).

use std::collections::BTreeMap;

use openinfer_api::dtype::DType;
use openinfer_api::graph::{Bindings, Expr, Graph, Sym, TensorId};
use openinfer_api::trace::{self, Tracer};
use openinfer_api::trace_span;

use super::core::{Device, DeviceCapabilities, EngineError, StepResult, TopLogprobs};
use super::lower::{cache_input, HostInput, Lowered, MIN_P, NEXT_IDS, SEED, TEMPERATURE, TOP_K, TOP_LOGPROBS, TOP_P};
use crate::exec::Executor;

const LOGPROBS: &str = "oi.logprobs";
const TOP_IDS: &str = "oi.top_logprobs.ids";
const TOP_VALUES: &str = "oi.top_logprobs.values";
const SAMPLING_INPUTS: [(&str, DType); 5] =
    [(TEMPERATURE, DType::F32), (TOP_P, DType::F32), (TOP_K, DType::I32), (MIN_P, DType::F32), (SEED, DType::I64)];

pub struct ExecutorDevice {
    exec: Executor,
    capabilities: DeviceCapabilities,
    input_names: Vec<String>,
    debug_outputs: Vec<(String, DType)>,
    last_outputs: BTreeMap<String, HostOutput>,
    tracer: Tracer,
}

/// A named output of the last device step, including any bucket padding.
pub struct HostOutput {
    pub shape: Vec<i64>,
    pub dtype: DType,
    pub bytes: Vec<u8>,
}

impl ExecutorDevice {
    /// `exec`'s graph must output `oi.next_ids` and take only framework-defined inputs. `tracer`
    /// is the engine's.
    pub fn new(exec: Executor, tracer: Tracer) -> Result<Self, EngineError> {
        let graph = exec.graph();
        let capabilities = sampler_capabilities(graph)?;
        for (name, id) in graph.inputs() {
            if name.starts_with("oi.cache.") && name.ends_with(".ckpt_slots") {
                let input = &graph.tensors()[id];
                if input.dtype != DType::I32 || input.shape != [Expr::Sym(Sym::T)] {
                    return Err(EngineError::Config(format!("{name:?} must be i32 with symbolic shape [T]")));
                }
            }
        }
        let input_names = graph.inputs().map(|(name, _)| name.to_owned()).collect();
        let debug_outputs = graph
            .outputs()
            .iter()
            .filter(|(name, _)| !matches!(name.as_str(), NEXT_IDS | LOGPROBS | TOP_IDS | TOP_VALUES))
            .map(|(name, &id)| (name.clone(), graph.tensors()[id].dtype))
            .collect();
        Ok(Self { exec, capabilities, input_names, debug_outputs, last_outputs: BTreeMap::new(), tracer })
    }

    pub fn executor(&self) -> &Executor {
        &self.exec
    }

    /// Extra graph outputs from the last run. Empty before the first run.
    pub fn last_outputs(&self) -> &BTreeMap<String, HostOutput> {
        &self.last_outputs
    }
}

/// Validate each pack as a unit. Compare the batch expression itself so that [T] cannot
/// masquerade as [B] on a decode step (or at the planning maximum).
fn sampler_capabilities(graph: &Graph) -> Result<DeviceCapabilities, EngineError> {
    let inputs: BTreeMap<_, _> = graph.inputs().collect();
    let outputs = graph.outputs();
    for &name in inputs.keys() {
        let unknown_sampler =
            name.starts_with("oi.sample.") && name != TOP_LOGPROBS && !SAMPLING_INPUTS.iter().any(|&(n, _)| n == name);
        if !name.starts_with("oi.") || unknown_sampler {
            return Err(EngineError::Config(format!("graph input {name:?} is not a framework-defined input")));
        }
    }
    let shape = |name: &str, id: Option<&TensorId>, dtype: DType| {
        let id = id.ok_or_else(|| EngineError::Config(format!("missing sampler tensor {name:?}")))?;
        let tensor = &graph.tensors()[*id];
        if tensor.dtype != dtype {
            return Err(EngineError::Config(format!("{name:?} must be {dtype}, got {}", tensor.dtype)));
        }
        Ok(tensor.shape.as_slice())
    };
    let per_row = |name: &str, id: Option<&TensorId>, dtype| {
        if shape(name, id, dtype)? != [Expr::Sym(Sym::B)] {
            return Err(EngineError::Config(format!("{name:?} must have symbolic shape [B]")));
        }
        Ok(())
    };
    per_row(NEXT_IDS, outputs.get(NEXT_IDS), DType::I32)?;
    let sampling = SAMPLING_INPUTS.iter().any(|&(name, _)| inputs.contains_key(name));
    if sampling {
        for (name, dtype) in SAMPLING_INPUTS {
            per_row(name, inputs.get(name), dtype)?;
        }
    }
    let has_logprobs =
        inputs.contains_key(TOP_LOGPROBS) || [LOGPROBS, TOP_IDS, TOP_VALUES].iter().any(|&n| outputs.contains_key(n));
    let max_top_logprobs = if has_logprobs {
        per_row(TOP_LOGPROBS, inputs.get(TOP_LOGPROBS), DType::I32)?;
        per_row(LOGPROBS, outputs.get(LOGPROBS), DType::F32)?;
        let width = |name, dtype| {
            let n = match shape(name, outputs.get(name), dtype)? {
                [Expr::Sym(Sym::B), n] => n.eval(&Bindings::default()).ok(),
                _ => None,
            };
            n.filter(|&n| n >= 0).ok_or_else(|| {
                EngineError::Config(format!("{name:?} must have shape [B, N] with a nonnegative constant width"))
            })
        };
        let n = width(TOP_IDS, DType::I32)?;
        if width(TOP_VALUES, DType::F32)? != n {
            return Err(EngineError::Config(format!("{TOP_IDS:?} and {TOP_VALUES:?} must have the same width")));
        }
        // The output may be wider than the largest count the i32 request input can hold.
        Some(n.min(i64::from(i32::MAX)) as u32)
    } else {
        None
    };
    Ok(DeviceCapabilities { sampling, max_top_logprobs })
}

impl Device for ExecutorDevice {
    fn capabilities(&self) -> DeviceCapabilities {
        self.capabilities
    }

    fn has_input(&self, name: &str) -> bool {
        self.input_names.iter().any(|n| n == name)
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

    fn run(&mut self, step: &Lowered) -> Result<StepResult, EngineError> {
        let err = |e: crate::exec::ExecError| EngineError::Device(e.to_string());
        let stream = self.exec.stream().clone();
        // A failed launch may already have queued some kernels. Drain the stream before
        // returning their leased pages and checkpoint destinations to the engine.
        let launch_err = |e| match stream.synchronize() {
            Ok(()) => err(e),
            Err(sync) => EngineError::Device(format!("{e} (synchronizing the failed step: {sync})")),
        };
        let mut requested = -1;
        let stage = trace_span!(self.tracer, trace::EXEC, "exec.stage");
        let mut inputs = self.exec.begin(step.bindings).map_err(err)?;
        for name in &self.input_names {
            let (_, values) =
                step.inputs.iter().find(|(n, _)| n == name).ok_or_else(|| {
                    EngineError::Device(format!("graph input {name:?} is not produced by the engine"))
                })?;
            match values {
                HostInput::I32(values) => {
                    if name == TOP_LOGPROBS {
                        requested = values.iter().copied().max().unwrap_or(-1);
                    }
                    inputs.set(name, values)
                }
                HostInput::I64(values) => inputs.set(name, values),
                HostInput::F32(values) => inputs.set(name, values),
            }
            .map_err(err)?;
        }
        drop(stage);
        let ticket = {
            let _s = trace_span!(self.tracer, trace::EXEC, "exec.submit");
            inputs.submit().map_err(launch_err)?
        };
        let wait = trace_span!(self.tracer, trace::EXEC, "exec.wait");
        let out = self.exec.finish(ticket).map_err(launch_err)?;
        drop(wait);
        let _s = trace_span!(self.tracer, trace::EXEC, "exec.read");
        for (name, dtype) in &self.debug_outputs {
            let host = self.last_outputs.entry(name.clone()).or_insert_with(|| HostOutput {
                shape: Vec::new(),
                dtype: *dtype,
                bytes: Vec::new(),
            });
            out.shape(name).map_err(err)?.clone_into(&mut host.shape);
            out.bytes(name).map_err(err)?.clone_into(&mut host.bytes);
        }
        // The executor has copied every output into its host slot. Only allocate owned
        // logprob results when a sampling row requested them (inert rows carry -1).
        let logprobs = if requested >= 0 { Some(out.get::<f32>(LOGPROBS).map_err(err)?.to_vec()) } else { None };
        let top = if requested > 0 {
            Some(TopLogprobs {
                ids: out.get::<i32>(TOP_IDS).map_err(err)?.to_vec(),
                values: out.get::<f32>(TOP_VALUES).map_err(err)?.to_vec(),
                width: out.shape(TOP_IDS).map_err(err)?[1] as usize,
            })
        } else {
            None
        };
        Ok(StepResult { next_ids: out.get::<i32>(NEXT_IDS).map_err(err)?.to_vec(), logprobs, top })
    }
}
