//! [`ExecutorDevice`]: runs lowered steps on an executor (synchronously, on its thread).
//!
//! GPU timing (docs/design.md 7.8): while the tracer's `gpu` category is on, steps are submitted
//! with stamps and reported as `gpu.h2d`, `gpu.graph` (or `gpu.eager`) and `gpu.d2h` on the
//! named track `gpu stream 0`, converted to the tracer's clock with the last calibration. A
//! calibration (`gpu.calibrate` on this thread, then a `gpu.clock` instant) runs before the first
//! round of each window and again each second while the window is on; a step whose window has
//! no calibration yet (a window that opened during the round) is not stamped.
//!
//! With layer or op detail prepared at startup ([`detail_groups`]) and `gpu_detail` on, the graph
//! span also holds one span per stage (named after the stage, `root` for the unscoped root
//! level; args step and group, its position) and, at op detail, inside each stage one span per
//! node (named after the op; args step, node and scope). Spans are written outer first, so a
//! stage of one node, whose span coincides with its node's, still nests.

use std::collections::BTreeMap;

use openinfer_api::dtype::DType;
use openinfer_api::graph::{Bindings, Expr, Graph, Sym, TensorId};
use openinfer_api::trace::{self, intern_site, IntoArg, Site, SiteKind, Tag, Tracer, Track};
use openinfer_api::{trace_instant, trace_span};

use super::core::{Device, DeviceCapabilities, EngineError, StepResult, TopLogprobs};
use super::lower::{cache_input, HostInput, Lowered, MIN_P, NEXT_IDS, SEED, TEMPERATURE, TOP_K, TOP_LOGPROBS, TOP_P};
use crate::exec::{Executor, Stamps};
use crate::trace::GpuDetail;

const LOGPROBS: &str = "oi.logprobs";
const TOP_IDS: &str = "oi.top_logprobs.ids";
const TOP_VALUES: &str = "oi.top_logprobs.values";
const SAMPLING_INPUTS: [(&str, DType); 5] =
    [(TEMPERATURE, DType::F32), (TOP_P, DType::F32), (TOP_K, DType::I32), (MIN_P, DType::F32), (SEED, DType::I64)];

/// Samples per clock calibration (the narrowest bracket is kept).
const CLOCK_SAMPLES: usize = 16;
/// Recalibrate this often while stamping: the GPU timer drifts ~6.7 ppm against the CPU clock,
/// ~6.7 us a second, about the calibration's own error.
const RECALIBRATE_NS: u64 = 1_000_000_000;

static GPU_H2D: Site = Site::new(&trace::GPU, "gpu.h2d", &["step"], SiteKind::Span);
static GPU_GRAPH: Site = Site::new(&trace::GPU, "gpu.graph", &["step", "t", "b"], SiteKind::Span);
static GPU_EAGER: Site = Site::new(&trace::GPU, "gpu.eager", &["step", "t", "b"], SiteKind::Span);
static GPU_D2H: Site = Site::new(&trace::GPU, "gpu.d2h", &["step"], SiteKind::Span);

/// Where GPU timing groups start, for `ExecConfig::detail_groups`: at layer detail, where the
/// node's stage changes (each run of equal stages is one group); at op detail, every node; none
/// below layer detail.
pub fn detail_groups(graph: &Graph, detail: GpuDetail) -> Option<Vec<usize>> {
    let nodes = graph.nodes();
    match detail {
        GpuDetail::None | GpuDetail::Step => None,
        GpuDetail::Layer => {
            Some((0..nodes.len()).filter(|&i| i == 0 || nodes[i].stage != nodes[i - 1].stage).collect())
        }
        GpuDetail::Op => Some((0..nodes.len()).collect()),
    }
}

/// How a detail step's stamps become spans. Group `g` lies between stamps `1 + g` and `2 + g`.
struct DetailPlan {
    stages: Vec<StagePlan>,
    /// At op detail, by node (= group); empty at layer detail.
    nodes: Vec<(&'static Site, Tag)>,
}

/// A run of nodes with one stage: groups `groups.0 .. groups.1`.
struct StagePlan {
    site: &'static Site,
    groups: (usize, usize),
}

impl DetailPlan {
    fn new(graph: &Graph, detail: GpuDetail, tracer: &Tracer) -> Self {
        let nodes = graph.nodes();
        let starts: Vec<usize> = (0..nodes.len()).filter(|&i| i == 0 || nodes[i].stage != nodes[i - 1].stage).collect();
        let stage_site = |stage: &str| {
            let name = if stage.is_empty() { "root" } else { stage };
            intern_site(&trace::GPU, name, &["step", "group"], SiteKind::Span)
        };
        let op = detail == GpuDetail::Op;
        let stages = starts
            .iter()
            .enumerate()
            .map(|(i, &start)| {
                let end = starts.get(i + 1).copied().unwrap_or(nodes.len());
                // at layer detail the groups are the stages themselves
                let groups = if op { (start, end) } else { (i, i + 1) };
                StagePlan { site: stage_site(&nodes[start].stage), groups }
            })
            .collect();
        let nodes = if op {
            let op_site = |n: usize| {
                intern_site(&trace::GPU, &graph.ops()[nodes[n].op].name, &["step", "node", "scope"], SiteKind::Span)
            };
            (0..nodes.len()).map(|n| (op_site(n), tracer.tag(&nodes[n].scope))).collect()
        } else {
            Vec::new()
        };
        Self { stages, nodes }
    }
}

/// The last calibration: GPU timer minus the tracer's clock, in the window it was made for.
#[derive(Clone, Copy, Debug)]
struct GpuClock {
    window: u64,
    offset_ns: i64,
    at_ns: u64,
}

pub struct ExecutorDevice {
    exec: Executor,
    capabilities: DeviceCapabilities,
    input_names: Vec<String>,
    debug_outputs: Vec<(String, DType)>,
    last_outputs: BTreeMap<String, HostOutput>,
    tracer: Tracer,
    /// The named track of the GPU spans.
    gpu_track: Tag,
    clock: Option<GpuClock>,
    /// Device steps run, numbering `exec.submit` and the GPU spans so the two can be matched.
    steps: u64,
    /// Step, or the layer / op detail prepared at startup.
    gpu_timing: GpuDetail,
    detail: Option<DetailPlan>,
}

/// A named output of the last device step, including any bucket padding.
pub struct HostOutput {
    pub shape: Vec<i64>,
    pub dtype: DType,
    pub bytes: Vec<u8>,
}

impl ExecutorDevice {
    /// `exec`'s graph must output `oi.next_ids` and take only framework-defined inputs. `tracer`
    /// is the engine's. `gpu_timing` is the GPU detail prepared (at least `Step`); layer or op
    /// detail needs `exec` built with the matching [`detail_groups`].
    pub fn new(exec: Executor, tracer: Tracer, gpu_timing: GpuDetail) -> Result<Self, EngineError> {
        let graph = exec.graph();
        let gpu_timing = gpu_timing.max(GpuDetail::Step);
        // the stamps are read by group, so the executor's groups must be exactly this detail's
        if gpu_timing >= GpuDetail::Layer && exec.detail_groups() != detail_groups(graph, gpu_timing).as_deref() {
            return Err(EngineError::Config(format!(
                "GPU detail {gpu_timing:?} needs an executor built with its detail_groups"
            )));
        }
        let detail = (gpu_timing >= GpuDetail::Layer).then(|| DetailPlan::new(graph, gpu_timing, &tracer));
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
        let gpu_track = tracer.tag("gpu stream 0");
        Ok(Self {
            exec,
            capabilities,
            input_names,
            debug_outputs,
            last_outputs: BTreeMap::new(),
            tracer,
            gpu_track,
            clock: None,
            steps: 0,
            gpu_timing,
            detail,
        })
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

    fn gpu_timing(&self) -> GpuDetail {
        self.gpu_timing
    }

    fn prepare_trace(&mut self) -> Result<(), EngineError> {
        if !self.tracer.enabled(&trace::GPU) {
            return Ok(());
        }
        let window = self.tracer.window();
        let now = self.tracer.now();
        if self.clock.is_some_and(|c| c.window == window && now.saturating_sub(c.at_ns) < RECALIBRATE_NS) {
            return Ok(());
        }
        let sample = {
            let _s = trace_span!(self.tracer, trace::GPU, "gpu.calibrate");
            let tracer = &self.tracer;
            self.exec.calibrate(CLOCK_SAMPLES, || tracer.now()).map_err(|e| EngineError::Device(e.to_string()))?
        };
        self.clock = Some(GpuClock { window, offset_ns: sample.offset_ns(), at_ns: sample.cpu_ns });
        trace_instant!(self.tracer, trace::GPU, "gpu.clock" on Track::Named(self.gpu_track),
            offset_ns = sample.offset_ns(), half_width_ns = sample.half_width_ns);
        Ok(())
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
        self.steps += 1;
        let n = self.steps;
        // stamp only with a calibration made for the window that is on; the layout chosen here is
        // also the one reported
        let clock = self.clock.filter(|c| self.tracer.enabled(&trace::GPU) && c.window == self.tracer.window());
        let layout = clock.map(|_| match self.detail {
            Some(_) if self.tracer.enabled(&trace::GPU_DETAIL) => Stamps::Detail,
            _ => Stamps::Step,
        });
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
            let _s = trace_span!(self.tracer, trace::EXEC, "exec.submit", step = n);
            match layout {
                Some(layout) => inputs.submit_stamped(layout),
                None => inputs.submit(),
            }
            .map_err(launch_err)?
        };
        let wait = trace_span!(self.tracer, trace::EXEC, "exec.wait");
        let out = self.exec.finish(ticket).map_err(launch_err)?;
        drop(wait);
        let _s = trace_span!(self.tracer, trace::EXEC, "exec.read");
        if let (Some(clock), Some(stamps)) = (clock, out.stamps()) {
            let track = Track::Named(self.gpu_track);
            let detail = self.detail.as_ref().filter(|_| layout == Some(Stamps::Detail));
            emit_gpu_step(&self.tracer, track, clock, stamps, detail, out.used_graph(), n, &step.bindings);
        }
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

/// Report a stamped step: the input copies, the graph (or the node launches) and the output
/// copies, and with a detail plan the stages and nodes nested in the graph span, outer first.
/// Every span is the stamps' own difference added to one converted start, so neighbours abut and
/// children end where their parents do, exactly.
#[allow(clippy::too_many_arguments)]
fn emit_gpu_step(
    tracer: &Tracer,
    track: Track,
    clock: GpuClock,
    stamps: &[u64],
    detail: Option<&DetailPlan>,
    graph: bool,
    n: u64,
    bindings: &Bindings,
) {
    // GPU timer to tracer clock; a stamp a little before the tracer's origin (within the
    // calibration error) is clamped to it
    let start = (i128::from(stamps[0]) - i128::from(clock.offset_ns)).max(0) as u64;
    let at = |k: usize| start + stamps[k].saturating_sub(stamps[0]);
    let span = |site: &'static Site, a: usize, b: usize, args: &[trace::Arg]| {
        tracer.emit_at(site, track, at(a), at(b).saturating_sub(at(a)), args)
    };
    let last = stamps.len() - 2; // the stamp after the graph
    let step = n.into_arg();
    span(&GPU_H2D, 0, 1, &[step]);
    let shape = [step, bindings.t.unwrap_or(0).into_arg(), bindings.b.unwrap_or(0).into_arg()];
    span(if graph { &GPU_GRAPH } else { &GPU_EAGER }, 1, last, &shape);
    if let Some(plan) = detail {
        for (g, stage) in plan.stages.iter().enumerate() {
            let (first, end) = stage.groups;
            span(stage.site, 1 + first, 1 + end, &[step, g.into_arg()]);
            // node spans exist at op detail only
            for (node, &(site, scope)) in (first..).zip(plan.nodes.get(first..end).unwrap_or_default()) {
                span(site, 1 + node, 2 + node, &[step, node.into_arg(), scope.into_arg()]);
            }
        }
    }
    span(&GPU_D2H, last, last + 1, &[step]);
}
