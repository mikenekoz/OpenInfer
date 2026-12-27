//! [`ExecutorDevice`]: runs lowered steps on an executor (synchronously, on its thread).
//!
//! GPU timing: while the tracer's `gpu` category is on, steps are submitted
//! with stamps and reported as `gpu.h2d`, `gpu.graph` (or `gpu.eager`) and `gpu.d2h` on the
//! named track `gpu stream 0`, converted to the tracer's clock with the last calibration. A
//! calibration (`gpu.calibrate` on this thread, then a `gpu.clock` instant) runs before the first
//! round of each window and again each second while the window is on; a step whose window has
//! no calibration yet (a window that opened during the round) is not stamped.
//!
//! The graph span is named `gpu.graph B=<b>` (the step's rows). With layer or op detail prepared
//! at startup ([`detail_groups`]) and `gpu_detail` on, it also holds one span per stage (named for
//! display by [`stage_labels`], such as `L3 paged_attention`; args step, group (its position) and
//! stage (its own name, `root` for the unscoped root level)) and, at op detail, inside each stage
//! one span per node (named `<module> · <op>` by [`op_label`]; args node, op (the op's full name)
//! and scope; its step is its stage's). Spans are written outer first, so a stage of one node,
//! whose span coincides with its node's, still nests.

use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap, HashSet};

use openinfer_api::cache::Group;
use openinfer_api::dtype::DType;
use openinfer_api::graph::{Bindings, Expr, Graph, Sym, TensorId, TensorKind};
use openinfer_api::trace::{self, intern_site, IntoArg, Site, SiteKind, Tag, Tracer, Track};
use openinfer_api::{trace_instant, trace_span};

use super::core::{Device, DeviceCapabilities, EngineError, StepResult, TopLogprobs};
use super::inputs::{HostTensor, ModelInput};
use super::lower::{
    cache_input, HostInput, Lowered, MIN_P, NEXT_IDS, SEED, SEQ_LENS, TEMPERATURE, TOP_K, TOP_LOGPROBS, TOP_P,
};
use crate::device::backend;
use crate::exec::{Base, ExecStats, Executor, Stamps};
use crate::trace::GpuDetail;

/// Passes a step on to other ranks.
pub type Tell = Box<dyn FnMut(&Lowered) -> Result<(), EngineError>>;

const OUTPUT: &str = "output";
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

/// Dtype suffixes dropped from op names in span names.
const DTYPE_SUFFIXES: [&str; 9] = ["_bf16", "_fp16", "_f16", "_fp32", "_f32", "_fp8", "_i8", "_i32", "_i64"];

/// An op's name without its dtype suffix: `linear_bf16` → `linear`.
fn short_op(op: &str) -> &str {
    DTYPE_SUFFIXES.iter().find_map(|suffix| op.strip_suffix(suffix)).filter(|s| !s.is_empty()).unwrap_or(op)
}

/// A node's span name: `<module> · <op>` (the scope's last segment, with its parent when it is a
/// list index, and the short op), or the short op alone for an op its stage runs directly.
pub fn op_label(scope: &str, stage: &str, op: &str) -> String {
    let op = short_op(op);
    if scope.is_empty() || scope == stage {
        return op.to_owned();
    }
    let mut parts = scope.rsplit('.');
    let leaf = parts.next().unwrap_or(scope);
    match parts.next() {
        Some(parent) if leaf.bytes().all(|c| c.is_ascii_digit()) => format!("{parent}.{leaf} · {op}"),
        _ => format!("{leaf} · {op}"),
    }
}

/// The span name of each stage of `graph`, by stage (`""`, the unscoped root level, is `root`).
/// A list element `<path>.layers.<N>` is `<path>.L<N>` (`blocks` gives `B`; other lists keep
/// their name), followed by the element's kind when the list's elements differ: the child modules
/// only some of them have, else, of the ops (short names) only some of them run, the one with the
/// longest name. In Qwen3.5, `L0 gated_delta_rule` and `L3 paged_attention`. Other stages keep
/// their name. Perfetto colours slices by name with digits removed, so elements of one kind share
/// a colour.
pub fn stage_labels(graph: &Graph) -> HashMap<String, String> {
    /// What one stage holds, each in order of first appearance.
    #[derive(Default)]
    struct Content {
        children: Vec<String>,
        ops: Vec<String>,
    }
    let nodes = graph.nodes();
    let mut order: Vec<&str> = Vec::new();
    let mut contents: HashMap<&str, Content> = HashMap::new();
    for node in nodes {
        let stage = node.stage.as_str();
        let content = contents.entry(stage).or_insert_with(|| {
            order.push(stage);
            Content::default()
        });
        let child =
            node.scope.strip_prefix(stage).and_then(|rest| rest.strip_prefix('.')).filter(|_| !stage.is_empty());
        if let Some(child) = child.map(|c| c.split('.').next().unwrap_or(c)) {
            if !content.children.iter().any(|c| c == child) {
                content.children.push(child.to_owned());
            }
        }
        let op = short_op(&graph.ops()[node.op].name);
        if !content.ops.iter().any(|o| o == op) {
            content.ops.push(op.to_owned());
        }
    }
    // list elements: (list path, index)
    fn element(stage: &str) -> Option<(&str, &str)> {
        let (list, index) = stage.rsplit_once('.')?;
        (!index.is_empty() && index.bytes().all(|c| c.is_ascii_digit())).then_some((list, index))
    }
    let mut lists: HashMap<&str, Vec<&str>> = HashMap::new();
    for &stage in &order {
        if let Some((list, _)) = element(stage) {
            lists.entry(list).or_default().push(stage);
        }
    }
    let kind_of = |stage: &str, siblings: &[&str]| -> String {
        let signature = |s: &str| {
            let c = &contents[s];
            let mut children: Vec<&str> = c.children.iter().map(String::as_str).collect();
            let mut ops: Vec<&str> = c.ops.iter().map(String::as_str).collect();
            children.sort_unstable();
            ops.sort_unstable();
            (children, ops)
        };
        let kinds: HashSet<_> = siblings.iter().map(|s| signature(s)).collect();
        if kinds.len() < 2 {
            return String::new();
        }
        let content = &contents[stage];
        let in_all = |pick: fn(&Content) -> &Vec<String>, item: &str| {
            siblings.iter().all(|s| pick(&contents[s]).iter().any(|x| x == item))
        };
        let children: Vec<&str> =
            content.children.iter().map(String::as_str).filter(|c| !in_all(|c| &c.children, c)).collect();
        if !children.is_empty() {
            return children.join("+");
        }
        let mut best: Option<&str> = None;
        for op in content.ops.iter().map(String::as_str).filter(|o| !in_all(|c| &c.ops, o)) {
            if best.is_none_or(|b| op.len() > b.len()) {
                best = Some(op);
            }
        }
        best.unwrap_or_default().to_owned()
    };
    order
        .iter()
        .map(|&stage| {
            let label = match element(stage) {
                _ if stage.is_empty() => "root".to_owned(),
                Some((list, index)) => {
                    let (path, name) = list.rsplit_once('.').map_or(("", list), |(p, n)| (p, n));
                    let path = if path.is_empty() { String::new() } else { format!("{path}.") };
                    let short = match name {
                        "layers" => format!("{path}L{index}"),
                        "blocks" => format!("{path}B{index}"),
                        _ => format!("{path}{name}.{index}"),
                    };
                    match kind_of(stage, &lists[list]) {
                        kind if kind.is_empty() => short,
                        kind => format!("{short} {kind}"),
                    }
                }
                None => stage.to_owned(),
            };
            (stage.to_owned(), label)
        })
        .collect()
}

/// How a detail step's stamps become spans. Group `g` lies between stamps `1 + g` and `2 + g`.
struct DetailPlan {
    stages: Vec<StagePlan>,
    /// At op detail, by node (= group): its site, op and scope; empty at layer detail.
    nodes: Vec<(&'static Site, Tag, Tag)>,
}

/// A run of nodes with one stage: groups `groups.0 .. groups.1`.
struct StagePlan {
    site: &'static Site,
    /// The stage's own name.
    stage: Tag,
    groups: (usize, usize),
}

impl DetailPlan {
    fn new(graph: &Graph, detail: GpuDetail, tracer: &Tracer) -> Self {
        let nodes = graph.nodes();
        let starts: Vec<usize> = (0..nodes.len()).filter(|&i| i == 0 || nodes[i].stage != nodes[i - 1].stage).collect();
        let labels = stage_labels(graph);
        let stage_site =
            |stage: &str| intern_site(&trace::GPU, &labels[stage], &["step", "group", "stage"], SiteKind::Span);
        let stage_tag = |stage: &str| tracer.tag(if stage.is_empty() { "root" } else { stage });
        let op = detail == GpuDetail::Op;
        let stages = starts
            .iter()
            .enumerate()
            .map(|(i, &start)| {
                let end = starts.get(i + 1).copied().unwrap_or(nodes.len());
                // at layer detail the groups are the stages themselves
                let groups = if op { (start, end) } else { (i, i + 1) };
                StagePlan { site: stage_site(&nodes[start].stage), stage: stage_tag(&nodes[start].stage), groups }
            })
            .collect();
        let nodes = if op {
            let node = |n: usize| {
                let (node, op) = (&nodes[n], &graph.ops()[nodes[n].op].name);
                let label = op_label(&node.scope, &node.stage, op);
                (
                    intern_site(&trace::GPU, &label, &["node", "op", "scope"], SiteKind::Span),
                    tracer.tag(op),
                    tracer.tag(&node.scope),
                )
            };
            (0..nodes.len()).map(node).collect()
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
    retained: Option<super::retained::Retained>,
    runners: Vec<Runner>,
    /// Index of the first sampling entry in `runners`.
    first_sampling: usize,
    /// Tells the engine's other ranks what to run.
    others: Option<Tell>,
    capabilities: DeviceCapabilities,
    model_inputs: Vec<ModelInput>,
    /// By name, including any bucket padding.
    last_outputs: BTreeMap<String, HostTensor>,
    debug_intermediate: bool,
    pub last_step: Option<(usize, i64, i64, bool)>,
    tracer: Tracer,
    /// The named track of the GPU spans.
    gpu_track: Tag,
    clock: Option<GpuClock>,
    /// Device steps run, numbering `exec.submit` and the GPU spans so the two can be matched.
    steps: u64,
    /// Step, or the layer / op detail prepared at startup.
    gpu_timing: GpuDetail,
    /// Whether this engine's replica uses multi-stream graphs (Layer/Op timing downgraded to Step).
    multi_stream: bool,
    /// `gpu.graph B=<b>` sites, by `b`.
    graph_sites: Vec<Option<&'static Site>>,
}

/// A kernel can address its cache outputs through the block table instead of write slots.
/// Merely reading the table does not imply a write.
pub(crate) fn page_writes<'a>(graph: &'a Graph, groups: &'a [Group]) -> HashSet<&'a str> {
    let slots = graph.inputs().filter_map(|(name, _)| name.strip_prefix("oi.cache.")?.strip_suffix(".write_slots"));
    let outputs = graph.nodes().iter().flat_map(|n| &n.outputs).filter_map(|&id| match &graph.tensors()[id].kind {
        TensorKind::Cache { group, .. } => Some(group.as_str()),
        _ => None,
    });
    // Placement retains the block table on a rank with no local layers in this group.
    let remote = groups
        .iter()
        .filter(|g| matches!(g.entries.as_slice(), [e] if e.name == "oi.none"))
        .filter(|g| graph_block_table_width(graph, &g.name).is_some())
        .map(|g| g.name.as_str());
    slots.chain(outputs).chain(remote).collect()
}

/// An entry graph's executor, and what goes in and out by name.
struct Runner {
    arg: Option<(String, u64)>,
    policy: super::plan::EntryPolicy,
    reuse: bool,
    loop_only: bool,
    page_writes: HashSet<String>,
    exec: Executor,
    input_names: Vec<String>,
    debug_outputs: Vec<(String, DType)>,
    /// Whether this entry produces sampled token ids (`oi.next_ids`).
    samples: bool,
    detail: Option<DetailPlan>,
}

impl Runner {
    fn new(exec: Executor, samples: bool, detail: Option<DetailPlan>) -> Self {
        let graph = exec.graph();
        let input_names = graph.inputs().map(|(name, _)| name.to_owned()).collect();
        let debug_outputs = graph
            .outputs()
            .iter()
            .filter(|(name, _)| !matches!(name.as_str(), NEXT_IDS | LOGPROBS | TOP_IDS | TOP_VALUES))
            .map(|(name, &id)| (name.clone(), graph.tensors()[id].dtype))
            .collect();
        let groups = exec.caches().map_or(&[][..], |pools| pools.spec().groups());
        Self {
            page_writes: page_writes(graph, groups).into_iter().map(str::to_owned).collect(),
            exec,
            input_names,
            debug_outputs,
            samples,
            detail,
            arg: None,
            policy: super::plan::EntryPolicy::default(),
            reuse: false,
            loop_only: false,
        }
    }
}

impl ExecutorDevice {
    /// `executors` are the model's entries in entry order (at least one, and at least one
    /// sampling entry). Every sampling entry must agree on its sampling and logprob capabilities;
    /// non-sampling entries return a single dense tensor named `"output"` of shape `[T, ...]`.
    /// `tracer` is the engine's. `gpu_timing` is the GPU detail prepared (at least `Step`); layer
    /// or op detail needs every executor built with its matching [`detail_groups`].
    pub fn new(executors: Vec<Executor>, tracer: Tracer, gpu_timing: GpuDetail) -> Result<Self, EngineError> {
        if executors.is_empty() {
            return Err(EngineError::Config("an engine needs at least one entry".into()));
        }
        let gpu_timing = gpu_timing.max(GpuDetail::Step);
        let mut runners: Vec<Runner> = Vec::with_capacity(executors.len());
        let mut capabilities: Option<DeviceCapabilities> = None;
        let mut first_sampling: Option<usize> = None;
        let mut model_inputs: Vec<ModelInput> = Vec::new();
        let mut seen_inputs: BTreeMap<String, (usize, TensorId)> = BTreeMap::new();

        for (i, exec) in executors.into_iter().enumerate() {
            let graph = exec.graph();
            // the stamps are read by group, so each executor's groups must be exactly this detail's
            if gpu_timing >= GpuDetail::Layer && exec.detail_groups() != detail_groups(graph, gpu_timing).as_deref() {
                return Err(EngineError::Config(format!(
                    "entry {i}: GPU detail {gpu_timing:?} needs an executor built with its detail_groups"
                )));
            }
            let detail = (gpu_timing >= GpuDetail::Layer).then(|| DetailPlan::new(graph, gpu_timing, &tracer));
            let caps = check_graph(graph)?;
            let samples = caps.is_some();
            if let Some(caps) = caps {
                match capabilities {
                    None => {
                        capabilities = Some(caps);
                        first_sampling = Some(i);
                    }
                    Some(first) if first != caps => {
                        return Err(EngineError::Config(format!(
                            "entry {i} samples in another way than entry {}",
                            first_sampling.expect("set with capabilities")
                        )));
                    }
                    Some(_) => {}
                }
            }
            for (name, id) in graph.inputs() {
                let t = &graph.tensors()[id];
                if let Some(&(prev, prev_id)) = seen_inputs.get(name) {
                    let prev_t = &runners[prev].exec.graph().tensors()[prev_id];
                    if (&t.shape, t.dtype, &t.kind) != (&prev_t.shape, prev_t.dtype, &prev_t.kind) {
                        return Err(EngineError::Config(format!(
                            "entry {i}: input {name:?} does not match entry {prev}"
                        )));
                    }
                } else {
                    seen_inputs.insert(name.to_owned(), (i, id));
                }
            }
            for input in ModelInput::of_graph(graph) {
                if !model_inputs.iter().any(|m| m.name == input.name) {
                    model_inputs.push(input);
                }
            }
            runners.push(Runner::new(exec, samples, detail));
        }
        let (Some(capabilities), Some(first_sampling)) = (capabilities, first_sampling) else {
            return Err(EngineError::Config("an engine needs at least one sampling entry".into()));
        };
        let gpu_track = tracer.tag("gpu stream 0");
        let multi_stream = runners.iter().any(|r| r.exec.is_multi_stream());
        Ok(Self {
            runners,
            retained: None,
            first_sampling,
            others: None,
            capabilities,
            model_inputs,
            last_outputs: BTreeMap::new(),
            debug_intermediate: false,
            last_step: None,
            tracer,
            gpu_track,
            clock: None,
            steps: 0,
            gpu_timing,
            multi_stream,
            graph_sites: Vec::new(),
        })
    }

    pub(super) fn set_multi_stream(&mut self, multi_stream: bool) {
        self.multi_stream = multi_stream;
    }

    pub(super) fn configure_entries(
        &mut self,
        entries: &[crate::config::EntrySource],
        retained: Option<super::retained::Retained>,
    ) -> Result<(), EngineError> {
        self.retained = retained;
        for (runner, spec) in self.runners.iter_mut().zip(entries) {
            runner.policy = super::plan::EntryPolicy {
                chunkable: spec.chunkable,
                prefix_cache: spec.prefix_cache,
                rewrite_kv: spec.rewrite_kv,
            };
            runner.reuse = spec.positions == crate::config::Positions::Reuse;
            runner.loop_only = spec.loop_only;
            if !runner.samples {
                runner.debug_outputs.clear();
            }
            if let Some(name) = spec.args.first() {
                if spec.args.len() != 1 {
                    return Err(EngineError::Config("an entry takes at most one intermediate tensor".into()));
                }
                let graph = runner.exec.graph();
                let (_, id) = graph.inputs().find(|(n, _)| n == name).expect("validated argument");
                runner.arg = Some((name.clone(), super::retained::row_bytes(graph, id)?));
            }
        }
        self.model_inputs.retain(|input| {
            self.runners
                .iter()
                .any(|r| r.input_names.contains(&input.name) && r.arg.as_ref().is_none_or(|(n, _)| n != &input.name))
        });
        Ok(())
    }

    /// The first sampling entry's executor.
    pub fn executor(&self) -> &Executor {
        &self.runners[self.first_sampling].exec
    }

    /// Every entry's executor, in entry order.
    pub fn executors(&self) -> impl Iterator<Item = &Executor> {
        self.runners.iter().map(|r| &r.exec)
    }

    /// How many steps ran each way, across every entry's executor.
    pub fn stats(&self) -> ExecStats {
        let mut stats = ExecStats::default();
        for runner in &self.runners {
            let more = runner.exec.stats();
            stats.graph_steps += more.graph_steps;
            stats.eager_steps += more.eager_steps;
        }
        stats
    }

    fn runner(&self, entry: usize) -> Result<&Runner, EngineError> {
        self.runners.get(entry).ok_or_else(|| {
            EngineError::Device(format!("entry {entry} is out of range ({} entries)", self.runners.len()))
        })
    }

    /// Have `tell` called with every step right before it runs here, to have the engine's other ranks
    /// run it too: they meet this one in the ops that communicate.
    pub fn lead(&mut self, tell: Tell) {
        self.others = Some(tell);
    }

    /// `step` without device addresses, which mean nothing to another rank: what it copies from
    /// values on this device becomes part of it.
    fn portable<'a>(&self, step: &'a Lowered) -> Result<Cow<'a, Lowered>, EngineError> {
        let copies = |v: &HostInput| matches!(v, HostInput::Own(c) if !c.copies.is_empty());
        if !step.inputs.iter().any(|(_, v)| copies(v)) {
            return Ok(Cow::Borrowed(step));
        }
        let runner = self.runner(step.entry)?;
        let err = |e: &dyn std::fmt::Display| EngineError::Device(e.to_string());
        // what fills the values is queued on the stream
        runner.exec.stream().synchronize().map_err(|e| err(&e))?;
        let mut step = step.clone();
        for (name, value) in &mut step.inputs {
            let HostInput::Own(content) = value else { continue };
            if content.copies.is_empty() {
                continue;
            }
            let mut bytes = match std::mem::replace(&mut content.base, Base::Byte(0)) {
                Base::Bytes(bytes) => bytes,
                Base::Byte(byte) => {
                    let of = |r: &'_ Runner| r.exec.graph().inputs().find(|(n, _)| n == name).map(|(_, id)| id);
                    let (owner, id) = of(runner)
                        .map(|id| (runner, id))
                        .or_else(|| self.runners.iter().find_map(|r| Some((r, of(r)?))))
                        .ok_or_else(|| EngineError::Device(format!("unknown model input {name:?}")))?;
                    let t = &owner.exec.graph().tensors()[id];
                    let dims = t.shape.iter().map(|d| d.eval(&step.bindings)).collect::<Result<Vec<i64>, _>>();
                    let numel = dims.map_err(|e| err(&e))?.iter().product::<i64>() as u64;
                    let len = t
                        .dtype
                        .storage_bytes(numel)
                        .ok_or_else(|| EngineError::Device(format!("input {name:?} size overflows u64")))?;
                    vec![byte; len as usize]
                }
            };
            for copy in content.copies.drain(..) {
                let end = copy
                    .to
                    .checked_add(copy.bytes)
                    .and_then(|e| usize::try_from(e).ok())
                    .filter(|&e| e <= bytes.len())
                    .ok_or_else(|| {
                        EngineError::Device(format!(
                            "input {name:?}: copy of {} bytes at {} exceeds {} bytes",
                            copy.bytes,
                            copy.to,
                            bytes.len()
                        ))
                    })?;
                let to = &mut bytes[copy.to as usize..end];
                // SAFETY: the engine holds the value until the step is over, and it is filled
                unsafe { backend::memcpy(to.as_mut_ptr() as u64, copy.from, copy.bytes) }.map_err(|e| err(&e))?;
            }
            content.base = Base::Bytes(bytes);
        }
        Ok(Cow::Owned(step))
    }

    /// Extra graph outputs from the last run. Empty before the first run.
    pub fn debug_intermediate(&mut self) {
        self.debug_intermediate = true;
    }
    pub fn last_outputs(&self) -> &BTreeMap<String, HostTensor> {
        &self.last_outputs
    }
}

/// Check what an executor-backed engine needs from a graph, without building anything: it takes
/// only the framework's inputs (a `ckpt_slots` input is i32 of shape `[T]`) and ones the model
/// declared with a default. A sampling graph outputs `oi.next_ids` with complete sampler and
/// logprob packs and returns `Some(capabilities)`. A non-sampling graph returns a single dense
/// tensor named `"output"` of shape `[T, ...]` and returns `None`.
pub fn check_graph(graph: &Graph) -> Result<Option<DeviceCapabilities>, EngineError> {
    for (name, id) in graph.inputs() {
        if name.starts_with("oi.cache.") && name.ends_with(".ckpt_slots") {
            let input = &graph.tensors()[id];
            if input.dtype != DType::I32 || input.shape != [Expr::Sym(Sym::T)] {
                return Err(EngineError::Config(format!("{name:?} must be i32 with symbolic shape [T]")));
            }
        }
    }
    let inputs: BTreeMap<_, _> = graph.inputs().collect();
    let outputs = graph.outputs();
    for (&name, &id) in &inputs {
        if matches!(graph.tensors()[id].kind, TensorKind::Input { fill: Some(_), .. }) {
            continue;
        }
        let unknown_sampler =
            name.starts_with("oi.sample.") && name != TOP_LOGPROBS && !SAMPLING_INPUTS.iter().any(|&(n, _)| n == name);
        if !name.starts_with("oi.") || unknown_sampler {
            return Err(EngineError::Config(format!(
                "graph input {name:?} is not a framework-defined input (declare the model's own with step.input)"
            )));
        }
    }
    if outputs.contains_key(NEXT_IDS)
        || [LOGPROBS, TOP_IDS, TOP_VALUES].iter().any(|&n| outputs.contains_key(n))
        || inputs.keys().any(|n| n.starts_with("oi.sample."))
    {
        return sampler_capabilities(graph, &inputs).map(Some);
    }
    check_non_sampling(graph)?;
    Ok(None)
}

/// The width (`M`) of the block table input of paged group `group`, if the graph has one.
pub fn graph_block_table_width(graph: &Graph, group: &str) -> Option<u32> {
    let name = cache_input(group, "block_table");
    let (_, id) = graph.inputs().find(|(n, _)| *n == name)?;
    graph.tensors()[id].shape.get(1)?.eval(&Bindings::default()).ok().and_then(|w| u32::try_from(w).ok())
}

/// Validate a non-sampling entry's output: one dense tensor named `"output"` of shape `[T, ...]`.
fn check_non_sampling(graph: &Graph) -> Result<(), EngineError> {
    let outputs = graph.outputs();
    let Some(&id) = outputs.get(OUTPUT) else {
        return Err(EngineError::Config(format!(
            "non-sampling graph must return a single tensor named {OUTPUT:?} of shape [T, ...]"
        )));
    };
    if outputs.len() != 1 {
        let extra: Vec<&str> = outputs.keys().map(String::as_str).filter(|&n| n != OUTPUT).collect();
        return Err(EngineError::Config(format!(
            "non-sampling graph must return only {OUTPUT:?}, got extra outputs {extra:?}"
        )));
    }
    let tensor = &graph.tensors()[id];
    let Some((Expr::Sym(Sym::T), rest)) = tensor.shape.split_first() else {
        return Err(EngineError::Config(format!("output {OUTPUT:?} must have symbolic shape [T, ...]")));
    };
    if !rest.iter().all(|d| d.eval(&Bindings::default()).is_ok_and(|v| v > 0)) {
        return Err(EngineError::Config(format!(
            "output {OUTPUT:?} must have symbolic shape [T, ...] with positive constant trailing dimensions"
        )));
    }
    if tensor.dtype.element_bytes().is_none() {
        return Err(EngineError::Config(format!("output {OUTPUT:?}: {} is not a whole number of bytes", tensor.dtype)));
    }
    if let TensorKind::View { strides, .. } = &tensor.kind {
        let contiguous = |t, b| {
            let bindings = Bindings { t: Some(t), b: Some(b), p: None };
            let eval = |d: &Expr| d.eval(&bindings).ok();
            let mut next = 1;
            tensor.shape.iter().zip(strides).rev().all(|(d, s)| {
                let (Some(d), Some(s)) = (eval(d), eval(s)) else { return false };
                let fits = d == 1 || s == next;
                next *= d;
                fits
            })
        };
        if !contiguous(2, 1) || !contiguous(7, 3) {
            return Err(EngineError::Config(format!(
                "output {OUTPUT:?} is a strided view; return a contiguous tensor"
            )));
        }
    }
    Ok(())
}

/// Validate each pack as a unit. Compare the batch expression itself so that [T] cannot
/// masquerade as [B] on a one-token-per-row step (or at the planning maximum).
fn sampler_capabilities(graph: &Graph, inputs: &BTreeMap<&str, TensorId>) -> Result<DeviceCapabilities, EngineError> {
    let outputs = graph.outputs();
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
    // Of a model on several ranks only the first returns what is sampled, wherever that was. The others have to
    // return something: this input.
    let elsewhere = inputs.get(SEQ_LENS) == outputs.get(NEXT_IDS);
    let has_logprobs = inputs.contains_key(TOP_LOGPROBS) && !elsewhere
        || [LOGPROBS, TOP_IDS, TOP_VALUES].iter().any(|&n| outputs.contains_key(n));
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
        self.runners.iter().any(|r| r.input_names.iter().any(|n| n == name))
    }

    fn model_inputs(&self) -> &[ModelInput] {
        &self.model_inputs
    }

    fn block_table_width(&self, group: &str) -> Option<u32> {
        self.runners.iter().find_map(|r| graph_block_table_width(r.exec.graph(), group))
    }

    fn entry_policy(&self, entry: usize) -> super::plan::EntryPolicy {
        self.runners[entry].policy
    }

    fn writes_prefix(&self, entry: usize, layout: &super::lower::Layout) -> bool {
        let r = &self.runners[entry];
        layout.paged.iter().all(|p| r.page_writes.contains(&p.name))
            && layout
                .state
                .iter()
                .all(|s| self.local_state(&s.name) || r.input_names.contains(&cache_input(&s.name, "ckpt_slots")))
    }

    fn local_state(&self, name: &str) -> bool {
        let out = cache_input(name, "out_slots");
        self.runners.iter().any(|r| r.reuse && r.input_names.contains(&out))
    }

    fn writes_state(&self, entry: usize, name: &str) -> bool {
        self.runners[entry].input_names.contains(&cache_input(name, "out_slots"))
    }

    fn validate_operation(
        &self,
        op: &super::plan::Operation,
        source: Option<usize>,
        sample: bool,
    ) -> Result<(), EngineError> {
        use super::plan::Op;
        let bad = |s: &str| EngineError::Request(format!("entry {}: {s}", op.entry));
        let r = self.runners.get(op.entry).ok_or_else(|| bad("unknown entry"))?;
        if r.samples != sample {
            return Err(bad("wrong result type for operation"));
        }
        if op.op == Op::Scan && !r.policy.chunkable {
            return Err(bad("scan requires a chunkable entry"));
        }
        if r.loop_only && op.op != Op::Loop {
            return Err(bad("a shared prompt needs ckpt_slots, this entry can only run as a loop"));
        }
        let reuse = op.op == Op::Call && source.is_some();
        if reuse != r.reuse || reuse != r.arg.is_some() {
            return Err(bad("wrong position rule or missing argument"));
        }
        if let (Some((name, _)), Some(index)) = (&r.arg, source) {
            let src = self.runners[index].exec.graph();
            let id = src.outputs().get("output").ok_or_else(|| bad("producer has no output"))?;
            let from = &src.tensors()[*id];
            let dst = r.exec.graph();
            let (_, input) = dst.inputs().find(|(n, _)| n == name).expect("entry argument");
            let to = &dst.tensors()[input];
            if from.dtype != to.dtype || from.shape != to.shape {
                return Err(bad("incompatible intermediate tensor"));
            }
        }
        Ok(())
    }

    fn entry_bucket(&self, entry: usize, tokens: u32, rows: u32) -> Option<Bindings> {
        let runner = self.runners.get(entry)?;
        // Every padded row contributes exactly one token.
        let (t, b) = (i64::from(tokens), i64::from(rows));
        runner
            .exec
            .buckets()
            .filter(|shape| matches!((shape.t, shape.b), (Some(pt), Some(pb)) if pb >= b && pt - t == pb - b))
            .min_by_key(|shape| shape.b)
            .copied()
    }

    fn gpu_timing(&self) -> GpuDetail {
        self.gpu_timing
    }

    fn multi_stream(&self) -> bool {
        self.multi_stream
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
            self.runners[0]
                .exec
                .calibrate(CLOCK_SAMPLES, || tracer.now())
                .map_err(|e| EngineError::Device(e.to_string()))?
        };
        self.clock = Some(GpuClock { window, offset_ns: sample.offset_ns(), at_ns: sample.cpu_ns });
        trace_instant!(self.tracer, trace::GPU, "gpu.clock" on Track::Named(self.gpu_track),
            offset_ns = sample.offset_ns(), half_width_ns = sample.half_width_ns);
        Ok(())
    }

    fn run(&mut self, step: &Lowered) -> Result<StepResult, EngineError> {
        let err = |e: crate::exec::ExecError| EngineError::Device(e.to_string());
        let stream = self.runner(step.entry)?.exec.stream().clone();
        // A failed launch may already have queued kernels on main or secondary streams. Drain
        // every stream before returning leased pages and checkpoint destinations to the engine.
        let launch_err = |exec: &Executor, e| match exec.drain() {
            Ok(()) => err(e),
            Err(sync) => EngineError::Device(format!("{e} (synchronizing the failed step: {sync})")),
        };
        if let Some(mut tell) = self.others.take() {
            let _s = trace_span!(self.tracer, trace::EXEC, "exec.tell");
            let told = if step.rows.is_empty() {
                self.portable(step).and_then(|step| tell(&step))
            } else {
                // Only framework inputs go on the wire. User copies can point at
                // device addresses, and followers supply their own values.
                let shared = Lowered {
                    entry: step.entry,
                    bindings: step.bindings,
                    transfers: step.transfers.clone(),
                    rows: step.rows.clone(),
                    inputs: step.inputs.iter().filter(|(_, v)| !matches!(v, HostInput::Own(_))).cloned().collect(),
                };
                tell(&shared)
            };
            self.others = Some(tell);
            told?;
        }
        let mut requested = -1;
        self.steps += 1;
        let n = self.steps;
        // stamp only with a calibration made for the window that is on; the layout chosen here is
        // also the one reported
        let clock = self.clock.filter(|c| self.tracer.enabled(&trace::GPU) && c.window == self.tracer.window());
        let Runner { exec, input_names, debug_outputs, samples, detail, arg, .. } = &mut self.runners[step.entry];
        let samples = *samples;
        let detail = detail.as_ref();
        let layout = clock.map(|_| match detail {
            Some(_) if self.tracer.enabled(&trace::GPU_DETAIL) => Stamps::Detail,
            _ => Stamps::Step,
        });
        let stage = trace_span!(self.tracer, trace::EXEC, "exec.stage");
        let mut inputs = exec.begin(step.bindings).map_err(err)?;
        for name in &*input_names {
            if let Some((_, width)) = arg.as_ref().filter(|(n, _)| n == name) {
                let content = self
                    .retained
                    .as_ref()
                    .ok_or_else(|| EngineError::Device("missing retained area".into()))?
                    .input(step, *width)?;
                // SAFETY: slots are allocated for the entire request and this rank owns the region.
                unsafe { inputs.set_content(name, &content) }.map_err(err)?;
                continue;
            }
            let (_, values) =
                step.inputs.iter().find(|(n, _)| n == name).ok_or_else(|| {
                    EngineError::Device(format!("graph input {name:?} is not produced by the engine"))
                })?;
            match values {
                HostInput::I32(values) => {
                    // A placed head may need the requested count on a follower
                    // even though only the leader exports the result tensors.
                    if name == TOP_LOGPROBS && self.capabilities.max_top_logprobs.is_some() {
                        requested = values.iter().copied().max().unwrap_or(-1);
                    }
                    inputs.set(name, values)
                }
                HostInput::I64(values) => inputs.set(name, values),
                HostInput::F32(values) => inputs.set(name, values),
                // SAFETY: the engine holds the values the copies read, and their stage filled them on
                // this same stream
                HostInput::Own(content) => unsafe { inputs.set_content(name, content) },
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
            .map_err(err)?
        };
        if let Some(storage) = &self.retained {
            storage.save(step, exec, &ticket).map_err(|error| match exec.drain() {
                Ok(()) => error,
                Err(sync) => EngineError::Device(format!("{error} (draining streams: {sync})")),
            })?;
        }
        let snapshot = if self.debug_intermediate && !samples {
            let (src, desc) = exec.device_output(&ticket, "output").map_err(|e| launch_err(exec, e))?;
            let graph = exec.graph();
            let dtype = graph.tensors()[graph.outputs()[OUTPUT]].dtype;
            let len = desc.iter().product::<i64>() as usize * dtype.element_bytes().unwrap() as usize;
            let mut bytes = self.last_outputs.remove(OUTPUT).map(|h| h.bytes).unwrap_or_default();
            bytes.resize(len, 0);
            stream.synchronize().map_err(|e| EngineError::Device(e.to_string()))?;
            // SAFETY: The producer completed and this entry owns the shared region until finish.
            unsafe { backend::memcpy(bytes.as_mut_ptr() as u64, src, bytes.len() as u64) }
                .map_err(|e| EngineError::Device(e.to_string()))?;
            Some(HostTensor { shape: desc, dtype, bytes })
        } else {
            None
        };
        let wait = trace_span!(self.tracer, trace::EXEC, "exec.wait");
        let out = match exec.finish(ticket) {
            Ok(out) => out,
            Err(e) => return Err(launch_err(exec, e)),
        };
        if step.transfers.iter().any(|t| t.save) {
            stream.synchronize().map_err(|e| EngineError::Device(e.to_string()))?;
        }
        drop(wait);
        let _s = trace_span!(self.tracer, trace::EXEC, "exec.read");
        if let (Some(clock), Some(stamps)) = (clock, out.stamps()) {
            let track = Track::Named(self.gpu_track);
            let detail = detail.filter(|_| layout == Some(Stamps::Detail));
            let b = usize::try_from(step.bindings.b.unwrap()).unwrap();
            let shape = if out.used_graph() {
                if self.graph_sites.len() <= b {
                    self.graph_sites.resize(b + 1, None);
                }
                *self.graph_sites[b].get_or_insert_with(|| {
                    intern_site(&trace::GPU, &format!("gpu.graph B={b}"), &["step", "t", "b"], SiteKind::Span)
                })
            } else {
                &GPU_EAGER
            };
            emit_gpu_step(&self.tracer, track, clock, stamps, detail, shape, n, &step.bindings);
        }
        self.last_outputs.retain(|name, host| debug_outputs.iter().any(|(n, ty)| n == name && *ty == host.dtype));
        for (name, dtype) in &*debug_outputs {
            let host = self.last_outputs.entry(name.clone()).or_insert_with(|| HostTensor {
                shape: Vec::new(),
                dtype: *dtype,
                bytes: Vec::new(),
            });
            out.shape(name).map_err(err)?.clone_into(&mut host.shape);
            out.bytes(name).map_err(err)?.clone_into(&mut host.bytes);
        }
        self.last_step = Some((step.entry, step.bindings.t.unwrap(), step.bindings.b.unwrap(), out.used_graph()));
        if let Some(snapshot) = snapshot {
            self.last_outputs.insert("output".into(), snapshot);
        }
        if !samples {
            return Ok(StepResult::default());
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

/// Report a stamped step: the input copies, the graph (or the node launches) at site `shape` and
/// the output copies, and with a detail plan the stages and nodes nested in the graph span, outer
/// first.
/// Every span is the stamps' own difference added to one converted start, so neighbours abut and
/// children end where their parents do, exactly.
#[allow(clippy::too_many_arguments)]
fn emit_gpu_step(
    tracer: &Tracer,
    track: Track,
    clock: GpuClock,
    stamps: &[u64],
    detail: Option<&DetailPlan>,
    shape: &'static Site,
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
    let args = [step, bindings.t.unwrap().into_arg(), bindings.b.unwrap().into_arg()];
    span(shape, 1, last, &args);
    if let Some(plan) = detail {
        for (g, stage) in plan.stages.iter().enumerate() {
            let (first, end) = stage.groups;
            span(stage.site, 1 + first, 1 + end, &[step, g.into_arg(), stage.stage.into_arg()]);
            // node spans exist at op detail only
            if !plan.nodes.is_empty() {
                for (node, &(site, op, scope)) in (first..).zip(&plan.nodes[first..end]) {
                    span(site, 1 + node, 2 + node, &[node.into_arg(), op.into_arg(), scope.into_arg()]);
                }
            }
        }
    }
    span(&GPU_D2H, last, last + 1, &[step]);
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn parse(v: serde_json::Value) -> Graph {
        Graph::from_json(&v.to_string()).unwrap()
    }

    #[test]
    fn check_graph_accepts_dense_non_sampling_outputs_and_rejects_bad_ones() {
        let dense = parse(json!({
            "version": 2, "ops": [], "nodes": [],
            "tensors": [
                {"id": 0, "kind": "input", "name": "oi.token_ids", "shape": ["T"], "dtype": "i32"},
                {"id": 1, "kind": "input", "name": "x", "shape": ["T", 8], "dtype": "bf16", "default": 0},
                {"id": 2, "kind": "view", "of": 1, "offset": 0,
                 "shape": ["T", 2, 4], "strides": [8, 4, 1], "dtype": "bf16"},
            ],
            "outputs": {"output": 2},
        }));
        assert_eq!(check_graph(&dense).unwrap(), None);

        let strided = parse(json!({
            "version": 2, "ops": [], "nodes": [],
            "tensors": [
                {"id": 0, "kind": "input", "name": "x", "shape": ["T", 4], "dtype": "f32", "default": 0},
                {"id": 1, "kind": "view", "of": 0, "offset": 0, "shape": ["T", 2], "strides": [4, 1], "dtype": "f32"},
            ],
            "outputs": {"output": 1},
        }));
        assert!(check_graph(&strided).unwrap_err().to_string().contains("strided view"));

        let wrong_dim = parse(json!({
            "version": 2, "ops": [], "nodes": [],
            "tensors": [{"id": 0, "kind": "input", "name": "oi.seq_lens", "shape": ["B"], "dtype": "i32"}],
            "outputs": {"output": 0},
        }));
        assert!(check_graph(&wrong_dim).unwrap_err().to_string().contains("[T, ...]"));

        let sampler_input = parse(json!({
            "version": 2, "ops": [], "nodes": [],
            "tensors": [
                {"id": 0, "kind": "input", "name": "oi.token_ids", "shape": ["T"], "dtype": "i32"},
                {"id": 1, "kind": "input", "name": "oi.sample.temperature", "shape": ["B"], "dtype": "f32"},
            ],
            "outputs": {"output": 0},
        }));
        assert!(check_graph(&sampler_input).unwrap_err().to_string().contains("oi.next_ids"));
    }
}
