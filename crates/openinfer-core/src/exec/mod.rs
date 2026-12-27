//! The executor: runs one graph on the device, step after step.
//!
//! ```text
//! new        instantiate every node's op, ask each for its workspace, plan the activations,
//!            carve weights, K input slots and the activation region from the arena, bind
//!            cache tensors to their pools; every tensor's address is fixed from here on
//! begin      take the next input slot, bind this step's T / B / P, fill the inputs
//! submit     copy inputs to the device, launch every node in order, copy the graph outputs
//!            back, record the slot's event; returns without waiting
//! finish     wait for that step, read its outputs
//! ```
//!
//! Up to K steps can be in flight: while the GPU runs step k the CPU can already fill and
//! submit step k + 1 into another host staging slot. A slot is reused only after its step was
//! finished. Everything runs on one stream, so stream order keeps copies and kernels apart;
//! that is also why one device input area is enough: step k + 1's copy into it is queued
//! behind step k's kernels.
//!
//! CUDA Graph buckets: for every configured bucket (a full set of T / B / P values) `new`
//! captures the node launches once. A step whose bindings equal a bucket replays that graph
//! with one launch; any other step launches node by node. Padding a batch up to a bucket is
//! the caller's job ([`Executor::bucket_for`]): only it knows what a filler request is.
//!
//! GPU timestamps (tracing): [`StepInputs::submit_stamped`] writes the GPU's
//! nanosecond timer before the input copies, at the group boundaries of the nodes, and after the
//! output copies, and copies the raw values into the step's host output slot
//! ([`StepOutputs::stamps`]). [`Stamps::Step`] treats the whole graph as one group
//! ([`STEP_STAMPS`] stamps); [`Stamps::Detail`] uses [`ExecConfig::detail_groups`]: N groups take
//! N + 3 stamps, and each bucket gets a second captured graph with the N - 1 inner stamps in it
//! (the first and last group boundaries stay outside, as for `Step`). The stamp area sits after
//! the device input slot and after every host output slot, so it is planned with them.
//! [`Executor::calibrate`] relates the GPU timer to a CPU clock. The executor holds no tracer and
//! knows nothing of layers: what to stamp and how to report it is the caller's.
//!
//! Several executors (a replay graph and the main graph, later a vision encoder) can share one
//! stream ([`Executor::with_stream`]): their steps then run in submission order with no CPU wait
//! between them, and their cache tensors are ordered by the stream.
//!
//! Lives on the device thread (`!Send`, like the streams and op instances it holds).

mod schedule;

pub use schedule::{clock_le, clock_max_into, clock_min_into, Clock, Schedule};

use std::collections::HashMap;
use std::rc::Rc;
use std::sync::Arc;

use openinfer_api::cache::{CacheRef, CacheSpec};
use openinfer_api::graph::{Bindings, Graph, GraphError, Sym, TensorId, TensorKind};
use openinfer_api::memory::{DeviceRegion, HostRegion, MemTag, DEFAULT_ALIGN};
use openinfer_api::ops::{TensorDesc, TensorError};

use crate::cache::CachePools;
use crate::comm::CommGroups;
use crate::device::{
    ArenaError, BackendError, CaptureStatus, CudaGraph, DeviceArena, Event, HostArena, Stream, GRAPHS_RECORD_WORK,
};
use crate::memory::{plan_activations_with_schedule, ActivationPlan, PlanError};
use crate::ops::{OpDef, OpError, OpInstance};
use crate::weights::{WeightError, WeightStore};

/// Timestamps of a [`Stamps::Step`] step: before the input copies, after them, after the graph
/// (or the node launches), after the output copies. A [`Stamps::Detail`] step has one more per
/// inner group boundary.
pub const STEP_STAMPS: usize = 4;

/// Which timestamps a step takes ([`StepInputs::submit_stamped`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stamps {
    /// The whole graph as one group: [`STEP_STAMPS`] stamps.
    Step,
    /// One group per entry of [`ExecConfig::detail_groups`]: N groups, N + 3 stamps.
    Detail,
}

#[derive(Debug, thiserror::Error)]
pub enum ExecError {
    #[error(transparent)]
    Graph(#[from] GraphError),
    #[error(transparent)]
    Plan(#[from] PlanError),
    #[error(transparent)]
    Op(#[from] OpError),
    #[error(transparent)]
    Arena(#[from] ArenaError),
    #[error(transparent)]
    Backend(#[from] BackendError),
    #[error(transparent)]
    Tensor(#[from] TensorError),
    #[error(transparent)]
    Weight(#[from] WeightError),
    #[error("{0}")]
    Config(String),
    #[error("symbol {sym} = {value:?} is outside the planned range 1..={max}")]
    OutOfRange { sym: &'static str, value: Option<i64>, max: i64 },
    #[error("input {name:?}: {message}")]
    Input { name: String, message: String },
    #[error("output {name:?}: {message}")]
    Output { name: String, message: String },
    #[error("no free input slot: finish an earlier step first ({slots} steps can be in flight)")]
    SlotBusy { slots: usize },
    #[error("this ticket's step is not in flight (already finished?)")]
    StaleTicket,
    #[error("the executor stopped after an earlier error: {0}")]
    Stopped(String),
    #[error("capturing the CUDA graph of bucket {bucket:?}: {message}")]
    Capture { bucket: Bindings, message: String },
    /// A node failed; `node` describes it ([`Graph::describe_node`]).
    #[error("{node}: {message}")]
    Node { node: String, message: String },
}

pub struct ExecConfig {
    /// Largest step to plan for; every symbol the graph uses must be given.
    pub max: Bindings,
    /// Input slots, K: how many steps can be in flight. At least 1.
    pub input_slots: usize,
    /// Steps to capture as CUDA Graphs, each a full set of symbol values within `max`
    /// (for example T = 16, B = 2). Duplicates are ignored.
    pub graph_buckets: Vec<Bindings>,
    /// GPU timing groups for [`Stamps::Detail`]: the node where each group starts, from 0 and
    /// strictly increasing (empty for a graph without nodes). `None`: steps take at most
    /// [`Stamps::Step`], and no stamped graphs are captured.
    pub detail_groups: Option<Vec<usize>>,
}

/// How many steps ran each way.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ExecStats {
    /// Replayed from a captured bucket.
    pub graph_steps: u64,
    /// Launched node by node.
    pub eager_steps: u64,
}

/// What an input holds in a step, when it is not simply an array in host memory
/// ([`StepInputs::set_content`]): a base with parts of it copied over from device memory.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InputContent {
    pub base: Base,
    pub copies: Vec<Copy>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Base {
    /// Every byte is this one. Nothing is uploaded, and memory that holds it already is left alone.
    Byte(u8),
    /// The whole input, in host memory.
    Bytes(Vec<u8>),
}

/// `bytes` bytes from device address `from` to offset `to` of the input.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Copy {
    pub to: u64,
    pub from: u64,
    pub bytes: u64,
}

/// Memory an executor binds to, carved by the caller and possibly shared with other executors.
pub struct Shared {
    pub weights: Arc<WeightStore>,
    /// At least [`ExecPlan::activation_bytes`].
    pub activations: Option<DeviceRegion>,
    /// The device input area (with the stamp area): at least [`ExecPlan::input_bytes`].
    pub inputs: Option<DeviceRegion>,
    pub caches: Option<Arc<CachePools>>,
    pub stream: Rc<Stream>,
}

/// A graph planned for execution, before any device memory is carved: its op instances, the
/// workspace each node needs, the activation plan and the input / output layouts.
pub struct ExecPlan {
    graph: Graph,
    cfg: ExecConfig,
    schedule: Schedule,
    instances: Vec<OpInstance>,
    ws_bytes: Vec<u64>,
    plan: ActivationPlan,
    inputs: Vec<Entry>,
    input_slot_bytes: u64,
    outputs: Vec<Entry>,
    /// Including the stamp area, which starts at `output_slot_bytes - stamp_area`.
    output_slot_bytes: u64,
    /// Room for the most stamps a step can take, 256-byte aligned.
    stamp_area: u64,
    outputs_on_device: bool,
}

impl ExecPlan {
    /// Plan `graph` on `device`. `ops` are its resolved ops in op order. With cache tensors,
    /// `cache_spec` must declare them; workspaces are asked with a one-unit pool and checked
    /// again with the real pools at [`Executor::bind`]. `comms` must hold every communication
    /// group the nodes name.
    pub fn new(
        graph: Graph,
        ops: Vec<Arc<OpDef>>,
        device: u32,
        cfg: ExecConfig,
        cache_spec: Option<&CacheSpec>,
        comms: &CommGroups,
    ) -> Result<Self, ExecError> {
        if cfg.input_slots == 0 {
            return Err(ExecError::Config("input_slots must be at least 1".into()));
        }
        if ops.len() != graph.ops().len() || ops.iter().zip(graph.ops()).any(|(d, decl)| d.decl() != decl) {
            return Err(ExecError::Config("ops do not match the graph's op declarations".into()));
        }
        let mut cache_of = HashMap::new();
        match cache_spec {
            Some(spec) => cache_of.extend(graph.resolve_caches(spec)?),
            None => {
                if let Some((id, _)) = graph.caches().next() {
                    return Err(ExecError::Config(format!(
                        "tensor {id} is a cache tensor; create the executor with_caches"
                    )));
                }
            }
        }
        let tensors = graph.tensors();
        let max_shapes = graph.max_shapes(&cfg.max)?;
        let max_bytes = |id: TensorId| -> Result<u64, ExecError> {
            let numel: i64 = max_shapes[id].iter().product();
            tensors[id]
                .dtype
                .storage_bytes(numel as u64)
                .ok_or_else(|| ExecError::Config(format!("tensor {id} is too large")))
        };

        // ops and their workspaces (asked with the largest input shapes; kernels read only
        // the shapes, so the addresses are left null; a cache part as a one-unit pool)
        let mut instances = Vec::with_capacity(graph.nodes().len());
        let mut ws_bytes = Vec::with_capacity(graph.nodes().len());
        for (n, node) in graph.nodes().iter().enumerate() {
            let mut inst = ops[node.op]
                .instantiate(device, node.attrs.iter().cloned())
                .map_err(|e| ExecError::Node { node: graph.describe_node(n), message: e.to_string() })?;
            if let Some(group) = &node.comm {
                let comm = comms.get(group).ok_or_else(|| {
                    ExecError::Config(format!(
                        "{}: this rank has no communication group {group:?}",
                        graph.describe_node(n)
                    ))
                })?;
                inst = inst.with_comm(comm.clone());
            }
            let max_inputs: Vec<TensorDesc> = node
                .inputs
                .iter()
                .map(|&id| match cache_of.get(&id) {
                    Some(_) => {
                        let shape: Vec<i64> = std::iter::once(1).chain(max_shapes[id].iter().copied()).collect();
                        unsafe { TensorDesc::from_raw(0, &shape, tensors[id].dtype) }
                    }
                    None => unsafe { TensorDesc::from_raw(0, &max_shapes[id], tensors[id].dtype) },
                })
                .collect::<Result<_, _>>()?;
            ws_bytes.push(inst.workspace_bytes(&max_inputs));
            instances.push(inst);
        }
        let schedule = Schedule::new(&graph);
        if schedule.is_multi_stream() && cfg.detail_groups.is_some() {
            return Err(ExecError::Config(
                "detail_groups is not supported for multi-stream graphs; use Step timing".into(),
            ));
        }
        let plan = plan_activations_with_schedule(&graph, &cfg.max, &ws_bytes, &schedule)?;

        let (mut inputs, mut input_slot_bytes) = (Vec::new(), 0u64);
        for (name, id) in graph.inputs() {
            let offset = align_up(input_slot_bytes);
            input_slot_bytes = offset + max_bytes(id)?;
            inputs.push(Entry { name: name.to_owned(), id, offset });
        }
        let input_slot_bytes = align_up(input_slot_bytes);
        let (mut outputs, mut output_slot_bytes) = (Vec::new(), 0u64);
        for (name, &id) in graph.outputs() {
            let offset = align_up(output_slot_bytes);
            output_slot_bytes = offset + max_bytes(id)?;
            outputs.push(Entry { name: name.clone(), id, offset });
        }
        let stamps = match &cfg.detail_groups {
            None => STEP_STAMPS,
            Some(starts) => {
                let nodes = graph.nodes().len();
                let ordered = starts.windows(2).all(|w| w[0] < w[1]);
                let valid = if nodes == 0 { starts.is_empty() } else { starts.first() == Some(&0) && ordered };
                if !valid || starts.last().is_some_and(|&s| s >= nodes) {
                    return Err(ExecError::Config(format!(
                        "detail_groups must start at node 0 and increase strictly within the {nodes} nodes, got {starts:?}"
                    )));
                }
                STEP_STAMPS + starts.len().saturating_sub(1)
            }
        };
        let stamp_area = align_up(stamps as u64 * 8);
        let output_slot_bytes = align_up(output_slot_bytes) + stamp_area;
        Ok(Self {
            graph,
            cfg,
            schedule,
            instances,
            ws_bytes,
            plan,
            inputs,
            input_slot_bytes,
            outputs,
            output_slot_bytes,
            stamp_area,
            outputs_on_device: false,
        })
    }

    /// Leave the outputs in device memory instead of copying them to the host: the caller takes
    /// them from there ([`Executor::device_output`]).
    pub fn keep_outputs_on_device(mut self) -> Self {
        self.outputs_on_device = true;
        self.output_slot_bytes = self.stamp_area;
        self
    }

    pub fn graph(&self) -> &Graph {
        &self.graph
    }

    pub fn schedule(&self) -> &Schedule {
        &self.schedule
    }

    pub fn is_multi_stream(&self) -> bool {
        self.schedule.is_multi_stream()
    }

    /// Ordered, deduplicated CUDA Graph buckets in the exact order [`Executor::bind`] captures them.
    pub fn ordered_buckets(&self) -> Vec<Bindings> {
        let mut buckets = self.cfg.graph_buckets.clone();
        buckets.sort_by_key(key);
        buckets.dedup();
        buckets
    }

    /// Whether [`Executor::bind`] captures a second stamped graph per bucket.
    pub fn has_stamped_capture(&self) -> bool {
        self.cfg.detail_groups.as_deref().is_some_and(|starts| starts.len() > 1)
    }

    /// Bytes of activations and workspaces.
    pub fn activation_bytes(&self) -> u64 {
        self.plan.size
    }

    /// Bytes of the device input area: one input slot and the stamp area.
    pub fn input_bytes(&self) -> u64 {
        self.input_slot_bytes + self.stamp_area
    }

    /// Pinned host bytes [`Executor::bind`] carves: K input slots and K output slots, plus room
    /// to align each region.
    pub fn host_bytes(&self) -> Result<u64, ExecError> {
        let k = self.cfg.input_slots as u64;
        k.checked_mul(self.input_slot_bytes)
            .zip(k.checked_mul(self.output_slot_bytes))
            .and_then(|(i, o)| i.checked_add(o)?.checked_add(2 * DEFAULT_ALIGN))
            .ok_or_else(|| ExecError::Config("host staging exceeds u64 bytes".into()))
    }
}

/// One reading of the GPU timer against a CPU clock ([`Executor::calibrate`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ClockSample {
    /// The CPU clock halfway between the two reads around the stamp.
    pub cpu_ns: u64,
    /// The GPU timer.
    pub gpu_ns: u64,
    /// Half the bracket: the GPU stamp ran within `cpu_ns ± half_width_ns`.
    pub half_width_ns: u64,
}

impl ClockSample {
    /// GPU timer minus CPU clock: subtract it from a GPU time to get a CPU time.
    pub fn offset_ns(&self) -> i64 {
        (i128::from(self.gpu_ns) - i128::from(self.cpu_ns)) as i64
    }
}

/// One node's launch with every descriptor filled in.
struct Launch {
    node: usize,
    inputs: Vec<TensorDesc>,
    outputs: Vec<TensorDesc>,
}

/// A captured bucket.
struct Bucket {
    step: Bindings,
    /// The launches the graph holds; replayed by hand where graphs record nothing.
    launches: Vec<Launch>,
    graph: CudaGraph,
    /// The same launches with the inner detail stamps; `None` without detail groups or when
    /// there is no inner boundary (one group: the plain graph serves).
    stamped: Option<CudaGraph>,
}

/// Where a tensor's memory is.
#[derive(Clone, Copy, Debug)]
enum Loc {
    /// Weights and activations: a fixed address.
    Fixed(u64),
    /// Graph inputs: this offset into the step's input slot.
    Input(u64),
    /// A window into another tensor.
    View(TensorId),
    /// A part of a cache pool: `[units, *shape]` at a fixed address.
    Cache(CacheRef),
}

/// One named per-step buffer inside a slot (inputs on device and host, outputs on host).
#[derive(Clone, Debug)]
struct Entry {
    name: String,
    id: TensorId,
    offset: u64,
}

/// What is known of an input's device memory once the queued work has run.
#[derive(Clone, Copy, Debug)]
struct DeviceInput {
    /// Bytes from its start to the next input's.
    capacity: u64,
    /// `(value, from)`: every byte at or after offset `from` is `value`.
    filled: Option<(u8, u64)>,
}

struct InFlight {
    seq: u64,
    step: Bindings,
    /// Shapes of every tensor in that step.
    shapes: Vec<Vec<i64>>,
    stamps: Option<Stamps>,
    /// Replayed from a captured bucket (else launched node by node).
    graph: bool,
}

/// A submitted step, to pass to [`Executor::finish`].
#[must_use = "a submitted step must be finished before its slot can be used again"]
#[derive(Debug)]
pub struct Ticket {
    slot: usize,
    seq: u64,
}

pub struct Executor {
    /// Sorted by (T, B, P). Dropped before `instances`: the last instance of a communication group
    /// destroys its communicator, which waits forever for a live CUDA graph with collectives of it.
    buckets: Vec<Bucket>,
    graph: Graph,
    plan: ActivationPlan,
    instances: Vec<OpInstance>,
    workspaces: Vec<Option<DeviceRegion>>,
    stream: Rc<Stream>,
    /// Secondary streams (`1..num_streams`), indexed by `stream_id - 1`.
    aux_streams: Vec<Stream>,
    /// Non-timing event recorded on `stream` after input copies; secondary streams wait on it.
    entry_event: Option<Event>,
    /// Non-timing events shared by cross-stream consumers of each producer node.
    node_events: Vec<Event>,
    /// Non-timing tail event for each secondary stream (indexed by `stream_id - 1`).
    tail_events: Vec<Event>,
    /// Per-node stream id (`0` = `stream`, `s > 0` = `aux_streams[s - 1]`).
    node_stream: Vec<usize>,
    /// Per-node event indices in `node_events` to wait on before launching.
    node_waits: Vec<Vec<usize>>,
    /// Per-node event index in `node_events` to record after launching.
    node_record: Vec<Option<usize>>,
    loc: Vec<Loc>,
    weights: Arc<WeightStore>,
    _activations: Option<DeviceRegion>,
    caches: Option<Arc<CachePools>>,
    // per-slot buffers: device inputs, host inputs, host outputs
    dev_inputs: Option<DeviceRegion>,
    host_inputs: Option<HostRegion>,
    host_outputs: Option<HostRegion>,
    input_slot_bytes: u64,
    output_slot_bytes: u64,
    /// The stamp area: an address in the device input area.
    dev_stamps: u64,
    stamp_area: u64,
    /// [`ExecConfig::detail_groups`]: inner stamps go before the starts of groups 1...
    detail_groups: Option<Vec<usize>>,
    inputs: Vec<Entry>,
    /// Per input, in the device input area.
    device_inputs: Vec<DeviceInput>,
    outputs: Vec<Entry>,
    outputs_on_device: bool,
    slots: Vec<Option<InFlight>>,
    events: Vec<Event>,
    seq: u64,
    max: Bindings,
    stopped: Option<String>,
    stats: ExecStats,
}

impl Executor {
    /// Prepare `graph` to run on `arena`'s device. `ops` are the graph's resolved ops, in
    /// the graph's op order ([`crate::graph::resolve_ops`]). Weights are carved but not
    /// filled: upload them through [`Executor::weight`] before the first step.
    pub fn new(
        graph: Graph,
        ops: Vec<Arc<OpDef>>,
        arena: &Arc<DeviceArena>,
        host: &Arc<HostArena>,
        cfg: ExecConfig,
    ) -> Result<Self, ExecError> {
        Self::with_caches(graph, ops, arena, host, cfg, None)
    }

    /// Like [`Executor::new`], for a graph with cache tensors: each is bound to its part of
    /// `caches`, whose spec must declare it with the same dtype and unit shape. The pools
    /// are shared, so several graphs (a text step, a replay graph) can use the same caches.
    pub fn with_caches(
        graph: Graph,
        ops: Vec<Arc<OpDef>>,
        arena: &Arc<DeviceArena>,
        host: &Arc<HostArena>,
        cfg: ExecConfig,
        caches: Option<Arc<CachePools>>,
    ) -> Result<Self, ExecError> {
        let stream = Rc::new(Stream::new(arena.device())?);
        Self::with_stream(graph, ops, arena, host, cfg, caches, stream)
    }

    /// Like [`Executor::with_caches`], launching on `stream`, shared with other executors.
    #[allow(clippy::too_many_arguments)]
    pub fn with_stream(
        graph: Graph,
        ops: Vec<Arc<OpDef>>,
        arena: &Arc<DeviceArena>,
        host: &Arc<HostArena>,
        cfg: ExecConfig,
        caches: Option<Arc<CachePools>>,
        stream: Rc<Stream>,
    ) -> Result<Self, ExecError> {
        let plan =
            ExecPlan::new(graph, ops, arena.device(), cfg, caches.as_ref().map(|c| c.spec()), &CommGroups::default())?;
        // this graph alone: its own weights, activations and input area
        let weights = Arc::new(WeightStore::carve(arena, &[plan.graph()])?);
        let activations = carve_dev(arena, plan.activation_bytes(), MemTag::Activations)?;
        let inputs = carve_dev(arena, plan.input_bytes(), MemTag::Inputs)?;
        Self::bind(plan, host, Shared { weights, activations, inputs, caches, stream })
    }

    /// Bind a planned graph to memory carved by the caller, then capture its CUDA Graph
    /// buckets. Several executors can share all of it: `activations` and `inputs` must be at
    /// least [`ExecPlan::activation_bytes`] and [`ExecPlan::input_bytes`]; executors sharing
    /// them must share `stream` too, so their steps never overlap.
    pub fn bind(plan: ExecPlan, host: &Arc<HostArena>, shared: Shared) -> Result<Self, ExecError> {
        let ExecPlan {
            graph,
            cfg,
            schedule,
            instances,
            ws_bytes,
            plan,
            inputs,
            input_slot_bytes,
            outputs,
            output_slot_bytes,
            stamp_area,
            outputs_on_device,
        } = plan;
        let Shared { weights, activations, inputs: dev_inputs, caches, stream } = shared;
        let short = |what: &str, have: Option<&DeviceRegion>, need: u64| {
            let len = have.map_or(0, DeviceRegion::len);
            if len < need {
                Err(ExecError::Config(format!("the {what} region has {len} bytes, the graph needs {need}")))
            } else {
                Ok(())
            }
        };
        short("activation", activations.as_ref(), plan.size)?;
        short("input", dev_inputs.as_ref(), input_slot_bytes + stamp_area)?;
        weights.check(&graph)?;
        let mut cache_of = HashMap::new();
        match &caches {
            Some(pools) => cache_of.extend(graph.resolve_caches(pools.spec())?),
            None => {
                if let Some((id, _)) = graph.caches().next() {
                    return Err(ExecError::Config(format!(
                        "tensor {id} is a cache tensor; create the executor with_caches"
                    )));
                }
            }
        }
        // workspaces were planned with placeholder pool sizes: they must still fit
        let max_shapes = graph.max_shapes(&cfg.max)?;
        if let Some(pools) = &caches {
            for (n, node) in graph.nodes().iter().enumerate() {
                if !node.inputs.iter().any(|id| cache_of.contains_key(id)) {
                    continue;
                }
                let descs: Vec<TensorDesc> = node
                    .inputs
                    .iter()
                    .map(|&id| match cache_of.get(&id) {
                        Some(&r) => cache_desc(pools, r, graph.tensors()[id].dtype),
                        None => unsafe { TensorDesc::from_raw(0, &max_shapes[id], graph.tensors()[id].dtype) },
                    })
                    .collect::<Result<_, _>>()?;
                let need = instances[n].workspace_bytes(&descs);
                if need > ws_bytes[n] {
                    return Err(ExecError::Node {
                        node: graph.describe_node(n),
                        message: format!(
                            "needs {need} bytes of workspace with the real cache pools, {} were planned",
                            ws_bytes[n]
                        ),
                    });
                }
            }
        }

        let act_base = activations.as_ref().map_or(0, DeviceRegion::ptr);
        let workspaces =
            plan.workspaces.iter().map(|s| s.and_then(|s| activations.as_ref()?.slice(s.offset, s.capacity))).collect();
        let tensors = graph.tensors();
        let loc = tensors
            .iter()
            .enumerate()
            .map(|(id, t)| match &t.kind {
                // an empty weight has no memory
                TensorKind::Weight { name } => Loc::Fixed(weights.weight(name).map_or(0, |r| r.ptr())),
                TensorKind::Input { .. } => Loc::Input(inputs.iter().find(|e| e.id == id).expect("laid out").offset),
                TensorKind::Activation { .. } => Loc::Fixed(act_base + plan.tensors[id].expect("planned").offset),
                TensorKind::View { of, .. } => Loc::View(*of),
                TensorKind::Cache { .. } => Loc::Cache(cache_of[&id]),
            })
            .collect();

        let k = cfg.input_slots as u64;
        let host_inputs = carve_host(host, k * input_slot_bytes)?;
        let host_outputs = carve_host(host, k * output_slot_bytes)?;
        let events = (0..cfg.input_slots).map(|_| Event::new(false)).collect::<Result<_, _>>()?;
        let dev_stamps = dev_inputs.as_ref().expect("checked above").ptr() + input_slot_bytes;
        // The first stamp in the process loads the kernel, which a capture cannot contain: stamp
        // once now, before capturing, and fail here if the kernel does not load.
        unsafe { stream.stamp(dev_stamps)? };
        stream.synchronize()?;

        let num_aux = schedule.stream_count() - 1;
        let device = stream.device();
        let aux_streams = (0..num_aux).map(|_| Stream::new(device)).collect::<Result<Vec<_>, _>>()?;
        let entry_event = (num_aux > 0).then(|| Event::new(false)).transpose()?;
        let node_events = (0..schedule.node_events).map(|_| Event::new(false)).collect::<Result<Vec<_>, _>>()?;
        let tail_events = (0..num_aux).map(|_| Event::new(false)).collect::<Result<Vec<_>, _>>()?;
        let Schedule { node_stream, wait_events: node_waits, record_event: node_record, .. } = schedule;

        let mut exec = Self {
            graph,
            plan,
            instances,
            workspaces,
            stream,
            aux_streams,
            entry_event,
            node_events,
            tail_events,
            node_stream,
            node_waits,
            node_record,
            loc,
            weights,
            _activations: activations,
            caches,
            dev_inputs,
            host_inputs,
            host_outputs,
            input_slot_bytes,
            output_slot_bytes,
            dev_stamps,
            stamp_area,
            detail_groups: cfg.detail_groups,
            device_inputs: inputs
                .iter()
                .enumerate()
                .map(|(i, e)| {
                    let end = inputs.get(i + 1).map_or(input_slot_bytes, |next| next.offset);
                    DeviceInput { capacity: end - e.offset, filled: None }
                })
                .collect(),
            inputs,
            outputs,
            outputs_on_device,
            slots: (0..cfg.input_slots).map(|_| None).collect(),
            events,
            seq: 0,
            max: cfg.max,
            stopped: None,
            buckets: Vec::new(),
            stats: ExecStats::default(),
        };
        exec.capture(cfg.graph_buckets)?;
        Ok(exec)
    }

    fn capture(&mut self, mut buckets: Vec<Bindings>) -> Result<(), ExecError> {
        buckets.sort_by_key(key);
        buckets.dedup();
        for step in buckets {
            check_range(&self.max, &step)?;
            let shapes = self.graph.shapes(&step)?;
            self.plan.check(&self.graph, &shapes)?;
            let launches = self.launches(&step, &shapes)?;
            let fail = |message: String| ExecError::Capture { bucket: step, message };
            let node_error = |n: usize, why: String| fail(format!("{}: {why}", self.graph.describe_node(n)));

            for l in &launches {
                let bytes = self.workspaces[l.node].as_ref().map_or(0, DeviceRegion::len);
                self.instances[l.node]
                    .prepare(&l.inputs, &l.outputs, bytes)
                    .map_err(|e| node_error(l.node, e.to_string()))?;
            }

            let capture = |inner: &[usize]| -> Result<CudaGraph, ExecError> {
                self.stream.begin_capture()?;
                let captured = self.enqueue(&launches, inner, |stream| {
                    match stream.capture_status().map_err(|e| e.to_string())? {
                        CaptureStatus::Active => Ok(()),
                        CaptureStatus::Invalidated => Err("oi_run did something that cannot be captured".into()),
                        CaptureStatus::None => Err("launch stream did not join the capture".into()),
                    }
                });
                // Always leave capture mode. A failed launch takes precedence
                // over the resulting invalidated-graph error.
                let graph = self.stream.end_capture();
                captured.map_err(|(node, why)| match node {
                    Some(n) => node_error(n, why),
                    None => fail(why),
                })?;
                graph.map_err(|e| fail(e.to_string()))
            };
            // the plain graph, then, prepared for the same shapes, the one with the inner stamps
            let graph = capture(&[])?;
            let inner = self.inner(Some(Stamps::Detail));
            let stamped = if inner.is_empty() { None } else { Some(capture(inner)?) };
            self.buckets.push(Bucket { step, launches, graph, stamped });
        }
        Ok(())
    }

    /// The smallest captured bucket a step fits in (every symbol at most the bucket's), to
    /// pad the step up to. `None` if no bucket is large enough.
    pub fn bucket_for(&self, step: &Bindings) -> Option<Bindings> {
        let fits = |b: &Bindings| {
            Sym::ALL.iter().all(|&s| match (step.get(s), b.get(s)) {
                (None, None) => true,
                (Some(v), Some(m)) => v <= m,
                _ => false,
            })
        };
        self.buckets.iter().map(|b| b.step).find(fits)
    }

    /// [`ExecConfig::detail_groups`]: whether, and with which groups, steps can take
    /// [`Stamps::Detail`].
    pub fn detail_groups(&self) -> Option<&[usize]> {
        self.detail_groups.as_deref()
    }

    /// The captured buckets, smallest first.
    pub fn buckets(&self) -> impl Iterator<Item = &Bindings> {
        self.buckets.iter().map(|b| &b.step)
    }

    pub fn stats(&self) -> ExecStats {
        self.stats
    }

    /// Every node's launch for one step.
    fn launches(&self, step: &Bindings, shapes: &[Vec<i64>]) -> Result<Vec<Launch>, ExecError> {
        let descs = |ids: &[TensorId]| ids.iter().map(|&id| self.desc(id, step, shapes)).collect::<Result<Vec<_>, _>>();
        self.graph
            .nodes()
            .iter()
            .enumerate()
            .map(|(node, n)| Ok(Launch { node, inputs: descs(&n.inputs)?, outputs: descs(&n.outputs)? }))
            .collect()
    }

    fn stream_of(&self, s: usize) -> &Stream {
        if s == 0 {
            &self.stream
        } else {
            &self.aux_streams[s - 1]
        }
    }

    /// Enqueue the launches in order across streams, including entry fan-out and tail join.
    /// Inner stamp `2 + j` goes right before node `inner[j]`, the start of detail group `j + 1`
    /// (single-stream graphs only). Capture checks the actual launch stream.
    fn enqueue(
        &self,
        launches: &[Launch],
        inner: &[usize],
        mut after: impl FnMut(&Stream) -> Result<(), String>,
    ) -> Result<(), (Option<usize>, String)> {
        if let Some(entry) = &self.entry_event {
            entry.record(&self.stream).map_err(|e| (None, e.to_string()))?;
            for aux in &self.aux_streams {
                aux.wait(entry).map_err(|e| (None, e.to_string()))?;
            }
        }
        let mut next = 0;
        for l in launches {
            if inner.get(next) == Some(&l.node) {
                unsafe { self.stream.stamp(self.dev_stamps + 8 * (2 + next) as u64) }
                    .map_err(|e| (Some(l.node), e.to_string()))?;
                next += 1;
            }
            let s = self.node_stream[l.node];
            let stream = self.stream_of(s);
            for &ev in &self.node_waits[l.node] {
                stream.wait(&self.node_events[ev]).map_err(|e| (Some(l.node), e.to_string()))?;
            }
            // addresses come from the plan, shapes were checked against it
            unsafe {
                self.instances[l.node].launch(
                    &l.inputs,
                    &mut l.outputs.clone(),
                    self.workspaces[l.node].as_ref(),
                    stream,
                )
            }
            .map_err(|e| (Some(l.node), e.to_string()))?;
            after(stream).map_err(|why| (Some(l.node), why))?;
            if let Some(ev) = self.node_record[l.node] {
                self.node_events[ev].record(stream).map_err(|e| (Some(l.node), e.to_string()))?;
            }
        }
        for (aux, tail) in self.aux_streams.iter().zip(&self.tail_events) {
            tail.record(aux).map_err(|e| (None, e.to_string()))?;
            self.stream.wait(tail).map_err(|e| (None, e.to_string()))?;
        }
        Ok(())
    }

    fn run(&self, launches: &[Launch], inner: &[usize]) -> Result<(), ExecError> {
        self.enqueue(launches, inner, |_| Ok(())).map_err(|(node, message)| match node {
            Some(n) => ExecError::Node { node: self.graph.describe_node(n), message },
            None => ExecError::Config(message),
        })
    }

    /// Wait for every stream before releasing the backing allocations, even
    /// when a launch failed before it could enqueue the final event.
    pub fn drain(&self) -> Result<(), BackendError> {
        let mut result = Ok(());
        for stream in &self.aux_streams {
            result = result.and(stream.synchronize());
        }
        result.and(self.stream.synchronize())
    }

    /// Whether this executor uses any secondary streams besides the main stream.
    pub fn is_multi_stream(&self) -> bool {
        !self.aux_streams.is_empty()
    }

    /// Secondary streams owned by this executor (empty for single-stream graphs).
    pub fn aux_streams(&self) -> &[Stream] {
        &self.aux_streams
    }

    pub fn graph(&self) -> &Graph {
        &self.graph
    }

    pub fn plan(&self) -> &ActivationPlan {
        &self.plan
    }

    /// The stream steps launch on.
    pub fn stream(&self) -> &Rc<Stream> {
        &self.stream
    }

    /// The cache pools the graph's cache tensors are bound to.
    pub fn caches(&self) -> Option<&Arc<CachePools>> {
        self.caches.as_ref()
    }

    /// A weight's device memory, by name, to upload its data into.
    pub fn weight(&self, name: &str) -> Option<DeviceRegion> {
        self.weights.weight(name)
    }

    /// The weight store the graph's weights are bound to.
    pub fn weights(&self) -> &Arc<WeightStore> {
        &self.weights
    }

    /// Start a step: take the next input slot and bind the step's symbols.
    pub fn begin(&mut self, step: Bindings) -> Result<StepInputs<'_>, ExecError> {
        if let Some(why) = &self.stopped {
            return Err(ExecError::Stopped(why.clone()));
        }
        check_range(&self.max, &step)?;
        let slot = (self.seq % self.slots.len() as u64) as usize;
        if self.slots[slot].is_some() {
            return Err(ExecError::SlotBusy { slots: self.slots.len() });
        }
        let shapes = self.graph.shapes(&step)?;
        self.plan.check(&self.graph, &shapes)?;
        let set = vec![None; self.inputs.len()];
        Ok(StepInputs { exec: self, slot, step, shapes, set })
    }

    /// Wait for a submitted step and read its outputs.
    pub fn finish(&mut self, ticket: Ticket) -> Result<StepOutputs<'_>, ExecError> {
        match &self.slots[ticket.slot] {
            Some(f) if f.seq == ticket.seq => {}
            _ => return Err(ExecError::StaleTicket),
        }
        self.events[ticket.slot].synchronize()?;
        let done = self.slots[ticket.slot].take().expect("checked above");
        Ok(StepOutputs { exec: self, slot: ticket.slot, shapes: done.shapes, stamps: done.stamps, graph: done.graph })
    }

    /// Where output `name` of a submitted step is in device memory, and its shape. It is there for
    /// work queued on the stream from now until the next step is submitted to it.
    pub fn device_output(&self, ticket: &Ticket, name: &str) -> Result<(u64, Vec<i64>), ExecError> {
        let step = self.slots[ticket.slot].as_ref().filter(|f| f.seq == ticket.seq).ok_or(ExecError::StaleTicket)?;
        let err = |message: &str| ExecError::Output { name: name.into(), message: message.into() };
        let e = self.outputs.iter().find(|e| e.name == name).ok_or_else(|| err("not an output of the graph"))?;
        let d = self.desc(e.id, &step.step, &step.shapes)?;
        if !is_contiguous(&d) {
            return Err(err("is a strided view; return a contiguous tensor"));
        }
        Ok((d.data(), step.shapes[e.id].clone()))
    }

    /// Read the GPU timer against `now` (a CPU clock in ns) `samples` times and keep the reading
    /// with the narrowest bracket: each sample reads `now`, stamps, waits for the stream and reads
    /// `now` again. Copying a stamp back to the host happens outside the bracket (it would make
    /// the midpoint late), and only for a sample narrower than the best so far. Needs an idle
    /// executor: no step in flight.
    pub fn calibrate(&mut self, samples: usize, now: impl Fn() -> u64) -> Result<ClockSample, ExecError> {
        if let Some(why) = &self.stopped {
            return Err(ExecError::Stopped(why.clone()));
        }
        if self.slots.iter().any(Option::is_some) {
            return Err(ExecError::Config("calibrate needs an idle executor: finish the steps in flight".into()));
        }
        // with nothing in flight, slot 0's host stamp area is free
        let host = self.host_outputs.as_ref().expect("output slots always hold the stamp area");
        let host_stamp = host.as_ptr() as u64 + self.output_slot_bytes - self.stamp_area;
        let mut best: Option<ClockSample> = None;
        for _ in 0..samples.max(1) {
            let before = now();
            unsafe { self.stream.stamp(self.dev_stamps)? };
            self.stream.synchronize()?;
            let after = now();
            let half_width_ns = after.saturating_sub(before) / 2;
            if best.is_some_and(|b| b.half_width_ns <= half_width_ns) {
                continue;
            }
            unsafe { self.stream.copy_async(host_stamp, self.dev_stamps, 8)? };
            self.stream.synchronize()?;
            // SAFETY: the copy completed and nothing else uses the stamp area while idle
            let gpu_ns = unsafe { (host_stamp as *const u64).read() };
            best = Some(ClockSample { cpu_ns: before + half_width_ns, gpu_ns, half_width_ns });
        }
        Ok(best.expect("at least one sample"))
    }

    /// The descriptor of tensor `id` in a step. Addresses do not depend on the step, so the
    /// same descriptors serve a captured graph.
    fn desc(&self, id: TensorId, step: &Bindings, shapes: &[Vec<i64>]) -> Result<TensorDesc, ExecError> {
        let t = &self.graph.tensors()[id];
        let shape = &shapes[id];
        Ok(match self.loc[id] {
            Loc::Fixed(addr) => unsafe { TensorDesc::from_raw(addr, shape, t.dtype)? },
            Loc::Input(offset) => {
                let base = self.dev_inputs.as_ref().map_or(0, DeviceRegion::ptr);
                unsafe { TensorDesc::from_raw(base + offset, shape, t.dtype)? }
            }
            Loc::View(root) => {
                let TensorKind::View { offset, strides, .. } = &t.kind else { unreachable!() };
                let base = self.desc(root, step, shapes)?.data();
                let bad = |e: openinfer_api::graph::ExprError| GraphError::Tensor { id, message: e.to_string() };
                let offset = offset.eval(step).map_err(bad)?;
                let strides: Vec<i64> = strides.iter().map(|s| s.eval(step)).collect::<Result<_, _>>().map_err(bad)?;
                let bits = offset as u64 * t.dtype.bits() as u64;
                if !bits.is_multiple_of(8) {
                    return Err(ExecError::Config(format!(
                        "view {id} starts inside a byte (packed dtype {})",
                        t.dtype
                    )));
                }
                // Graph::shapes checked the view stays inside its root tensor
                unsafe { TensorDesc::from_raw_strided(base + bits / 8, shape, &strides, t.dtype)? }
            }
            Loc::Cache(r) => cache_desc(self.caches.as_ref().expect("bound at new"), r, t.dtype)?,
        })
    }

    /// Stamp `i` of a stamped step.
    fn stamp(&self, stamped: bool, i: usize) -> Result<(), ExecError> {
        if stamped {
            // the stamp area belongs to the step being launched: earlier steps' copies of it are
            // queued ahead on the same stream
            unsafe { self.stream.stamp(self.dev_stamps + 8 * i as u64)? };
        }
        Ok(())
    }

    /// The inner boundaries a step with `stamps` takes: those of the detail groups, or none.
    fn inner(&self, stamps: Option<Stamps>) -> &[usize] {
        match stamps {
            Some(Stamps::Detail) => {
                self.detail_groups.as_deref().and_then(|starts| starts.get(1..)).unwrap_or_default()
            }
            _ => &[],
        }
    }

    /// Enqueue a step; returns whether it replays a captured bucket. Stamps: 0 before the input
    /// copies, 1 after them (group 0 starts), 2.. at the inner group boundaries, then one after
    /// the graph and one after the output copies.
    fn launch(
        &mut self,
        slot: usize,
        step: &Bindings,
        shapes: &[Vec<i64>],
        contents: &[InputSet],
        stamps: Option<Stamps>,
    ) -> Result<bool, ExecError> {
        let host_in = self.host_inputs.as_ref().map_or(0, |r| r.as_ptr() as u64) + slot as u64 * self.input_slot_bytes;
        let host_out =
            self.host_outputs.as_ref().map_or(0, |r| r.as_ptr() as u64) + slot as u64 * self.output_slot_bytes;
        let stamped = stamps.is_some();
        let inner = self.inner(stamps).to_vec();
        self.stamp(stamped, 0)?;
        for (i, (e, set)) in self.inputs.iter().zip(contents).enumerate() {
            let d = self.desc(e.id, step, shapes)?;
            let bytes = d.storage_bytes();
            // empty tensors may sit at address 0 (no region was carved): never copy them
            if bytes == 0 {
                continue;
            }
            let device = &mut self.device_inputs[i];
            let copies = match set {
                InputSet::Host(copies) => {
                    // the slot is free (its last step was finished), so nothing else uses it
                    unsafe { self.stream.copy_async(d.data(), host_in + e.offset, bytes)? };
                    device.filled = device.filled.map(|(v, from)| (v, from.max(bytes)));
                    copies
                }
                InputSet::Filled(value, copies) => {
                    // the whole room the first time, then only what was written since
                    let written = match device.filled {
                        Some((v, from)) if v == *value => from,
                        _ => device.capacity,
                    };
                    if written > 0 {
                        unsafe { self.stream.fill_async(d.data(), *value, written)? };
                    }
                    device.filled = Some((*value, copies.iter().map(|c| c.to + c.bytes).max().unwrap_or(0)));
                    copies
                }
            };
            for c in copies {
                // the caller vouched for the source, `set_content` checked the destination
                unsafe { self.stream.copy_async(d.data() + c.to, c.from, c.bytes)? };
            }
        }
        self.stamp(stamped, 1)?;
        let graph = match self.buckets.iter().find(|b| b.step == *step) {
            Some(b) => {
                // the bucket's descriptors were built from these same bindings
                let g =
                    if inner.is_empty() { &b.graph } else { b.stamped.as_ref().expect("captured with detail groups") };
                unsafe { g.launch(&self.stream)? };
                if !GRAPHS_RECORD_WORK {
                    self.run(&b.launches, &inner)?;
                }
                true
            }
            None => {
                let launches = self.launches(step, shapes)?;
                self.run(&launches, &inner)?;
                false
            }
        };
        let n = inner.len();
        self.stamp(stamped, n + 2)?;
        for e in self.outputs.iter().filter(|_| !self.outputs_on_device) {
            let d = self.desc(e.id, step, shapes)?;
            if !is_contiguous(&d) {
                return Err(ExecError::Output {
                    name: e.name.clone(),
                    message: "is a strided view; return a contiguous tensor".into(),
                });
            }
            if d.storage_bytes() > 0 {
                unsafe { self.stream.copy_async(host_out + e.offset, d.data(), d.storage_bytes())? };
            }
        }
        if stamped {
            self.stamp(true, n + 3)?;
            // only the stamps this step took
            let host_stamps = host_out + self.output_slot_bytes - self.stamp_area;
            let bytes = (STEP_STAMPS + n) as u64 * 8;
            unsafe { self.stream.copy_async(host_stamps, self.dev_stamps, bytes)? };
        }
        self.events[slot].record(&self.stream)?;
        if graph {
            self.stats.graph_steps += 1;
        } else {
            self.stats.eager_steps += 1;
        }
        Ok(graph)
    }
}

/// The inputs of a step being prepared. Set every graph input, then [`StepInputs::submit`].
pub struct StepInputs<'a> {
    exec: &'a mut Executor,
    slot: usize,
    step: Bindings,
    shapes: Vec<Vec<i64>>,
    set: Vec<Option<InputSet>>,
}

/// Where a set input comes from, with parts to copy over it.
#[derive(Clone, Debug)]
enum InputSet {
    /// The step's host slot.
    Host(Vec<Copy>),
    /// Every byte the same.
    Filled(u8, Vec<Copy>),
}

impl StepInputs<'_> {
    /// This step's shape of a tensor.
    pub fn shape(&self, id: TensorId) -> &[i64] {
        &self.shapes[id]
    }

    /// Set an input from typed values; the element type must match the input's dtype.
    pub fn set<T: openinfer_api::dtype::Element>(&mut self, name: &str, values: &[T]) -> Result<&mut Self, ExecError> {
        let i = self.find(name)?;
        let dtype = self.exec.graph.tensors()[self.exec.inputs[i].id].dtype;
        if T::DTYPE != dtype {
            return Err(ExecError::Input {
                name: name.into(),
                message: format!("is {dtype}, got {} values", T::DTYPE),
            });
        }
        // SAFETY: Element types are plain data
        let bytes = unsafe { std::slice::from_raw_parts(values.as_ptr().cast::<u8>(), std::mem::size_of_val(values)) };
        self.set_bytes(name, bytes)
    }

    /// Set an input that is partly, or wholly, in device memory.
    ///
    /// # Safety
    /// The sources of the copies must be device memory that stays valid, and that nothing writes,
    /// until the step has started; what writes them must be queued on the executor's stream already.
    /// The executor must have its device input area to itself: it remembers what is in there.
    pub unsafe fn set_content(&mut self, name: &str, content: &InputContent) -> Result<&mut Self, ExecError> {
        let i = self.find(name)?;
        let bytes = self.bytes(i);
        if let Some(c) = content.copies.iter().find(|c| c.to.checked_add(c.bytes).is_none_or(|end| end > bytes)) {
            let message = format!("has {bytes} bytes, but {} are copied to {}", c.bytes, c.to);
            return Err(ExecError::Input { name: name.into(), message });
        }
        match &content.base {
            Base::Byte(value) => self.set[i] = Some(InputSet::Filled(*value, content.copies.clone())),
            Base::Bytes(host) => {
                self.set_bytes(name, host)?;
                self.set[i] = Some(InputSet::Host(content.copies.clone()));
            }
        }
        Ok(self)
    }

    /// This step's size of input `i`.
    fn bytes(&self, i: usize) -> u64 {
        let id = self.exec.inputs[i].id;
        let numel = self.shapes[id].iter().product::<i64>() as u64;
        self.exec.graph.tensors()[id].dtype.storage_bytes(numel).expect("checked by Graph::shapes")
    }

    /// Set an input from raw bytes: exactly this step's size of it.
    pub fn set_bytes(&mut self, name: &str, bytes: &[u8]) -> Result<&mut Self, ExecError> {
        let i = self.find(name)?;
        let want = self.bytes(i);
        let e = &self.exec.inputs[i];
        let t = &self.exec.graph.tensors()[e.id];
        let shape = &self.shapes[e.id];
        if bytes.len() as u64 != want {
            let message = format!("needs {want} bytes for shape {shape:?} ({}), got {}", t.dtype, bytes.len());
            return Err(ExecError::Input { name: name.into(), message });
        }
        if !bytes.is_empty() {
            // a non-empty input has a non-zero bound, so the staging region exists
            let host = self.exec.host_inputs.as_ref().expect("staging region for a non-empty input");
            let at = self.slot as u64 * self.exec.input_slot_bytes + e.offset;
            // SAFETY: the slot is free: its previous step was finished, the GPU no longer reads it
            unsafe { host.as_mut_slice()[at as usize..at as usize + bytes.len()].copy_from_slice(bytes) };
        }
        self.set[i] = Some(InputSet::Host(Vec::new()));
        Ok(self)
    }

    fn find(&self, name: &str) -> Result<usize, ExecError> {
        self.exec.inputs.iter().position(|e| e.name == name).ok_or_else(|| {
            let known: Vec<&str> = self.exec.inputs.iter().map(|e| e.name.as_str()).collect();
            ExecError::Input { name: name.into(), message: format!("not an input of the graph (inputs: {known:?})") }
        })
    }

    /// Copy the inputs to the device and launch the step. Does not wait for it.
    pub fn submit(self) -> Result<Ticket, ExecError> {
        self.submit_with(None)
    }

    /// Like [`StepInputs::submit`], with GPU timestamps ([`StepOutputs::stamps`]): around the
    /// input copies, the graph and the output copies, and with [`Stamps::Detail`] also at the
    /// detail group boundaries (an executor without detail groups refuses those, launching
    /// nothing).
    pub fn submit_stamped(self, stamps: Stamps) -> Result<Ticket, ExecError> {
        if stamps == Stamps::Detail && self.exec.detail_groups.is_none() {
            return Err(ExecError::Config("detail stamps need ExecConfig::detail_groups".into()));
        }
        self.submit_with(Some(stamps))
    }

    fn submit_with(self, stamps: Option<Stamps>) -> Result<Ticket, ExecError> {
        let missing: Vec<&str> =
            self.exec.inputs.iter().zip(&self.set).filter(|(_, s)| s.is_none()).map(|(e, _)| e.name.as_str()).collect();
        if !missing.is_empty() {
            return Err(ExecError::Input { name: missing.join(", "), message: "not set".into() });
        }
        let contents: Vec<InputSet> = self.set.into_iter().flatten().collect();
        let exec = self.exec;
        let graph = match exec.launch(self.slot, &self.step, &self.shapes, &contents, stamps) {
            Ok(graph) => graph,
            Err(e) => {
                // work may already be queued with this slot (or on secondary streams): drain and
                // stop rather than run on in a state nobody has checked
                exec.stopped = Some(e.to_string());
                return Err(match exec.drain() {
                    Ok(()) => e,
                    Err(sync) => ExecError::Config(format!("{e} (draining streams: {sync})")),
                });
            }
        };
        let seq = exec.seq;
        exec.slots[self.slot] = Some(InFlight { seq, step: self.step, shapes: self.shapes, stamps, graph });
        exec.seq += 1;
        Ok(Ticket { slot: self.slot, seq })
    }
}

/// The outputs of a finished step, in host memory.
pub struct StepOutputs<'a> {
    exec: &'a Executor,
    slot: usize,
    shapes: Vec<Vec<i64>>,
    stamps: Option<Stamps>,
    graph: bool,
}

impl StepOutputs<'_> {
    /// The raw GPU timer values of a stamped step: [`STEP_STAMPS`] of them, plus one per inner
    /// group boundary with [`Stamps::Detail`] (see [`StepInputs::submit_stamped`]); `None` if it
    /// was submitted without stamps.
    pub fn stamps(&self) -> Option<&[u64]> {
        let stamps = self.stamps?;
        let count = STEP_STAMPS + self.exec.inner(Some(stamps)).len();
        let host = self.exec.host_outputs.as_ref().expect("output slots always hold the stamp area");
        let at = ((self.slot as u64 + 1) * self.exec.output_slot_bytes - self.exec.stamp_area) as usize;
        // SAFETY: the step's event completed, so the stamp copy into this slot is done; slots and
        // the stamp area are 256-byte aligned, so the u64s are too
        Some(unsafe { std::slice::from_raw_parts(host.as_slice()[at..].as_ptr().cast::<u64>(), count) })
    }

    /// Whether the step replayed a captured bucket (else its nodes were launched one by one).
    pub fn used_graph(&self) -> bool {
        self.graph
    }

    /// An output's shape in this step.
    pub fn shape(&self, name: &str) -> Result<&[i64], ExecError> {
        Ok(&self.shapes[self.entry(name)?.id])
    }

    /// An output's bytes.
    pub fn bytes(&self, name: &str) -> Result<&[u8], ExecError> {
        let e = self.entry(name)?;
        let t = &self.exec.graph.tensors()[e.id];
        let len =
            t.dtype.storage_bytes(self.shapes[e.id].iter().product::<i64>() as u64).expect("checked by Graph::shapes");
        if len == 0 {
            return Ok(&[]);
        }
        // a non-empty output has a non-zero bound, so the staging region exists
        let host = self.exec.host_outputs.as_ref().expect("staging region for a non-empty output");
        let at = (self.slot as u64 * self.exec.output_slot_bytes + e.offset) as usize;
        // SAFETY: the step's event completed, so the copy into this slot is done
        Ok(unsafe { &host.as_slice()[at..at + len as usize] })
    }

    /// An output's values; the element type must match its dtype.
    pub fn get<T: openinfer_api::dtype::Element>(&self, name: &str) -> Result<&[T], ExecError> {
        let dtype = self.exec.graph.tensors()[self.entry(name)?.id].dtype;
        if T::DTYPE != dtype {
            return Err(ExecError::Output { name: name.into(), message: format!("is {dtype}, not {}", T::DTYPE) });
        }
        let bytes = self.bytes(name)?;
        if bytes.is_empty() {
            // an empty slice's pointer need not be aligned for T
            return Ok(&[]);
        }
        // SAFETY: slot offsets are 256-byte aligned and the dtype matches T
        Ok(unsafe { std::slice::from_raw_parts(bytes.as_ptr().cast::<T>(), bytes.len() / std::mem::size_of::<T>()) })
    }

    fn entry(&self, name: &str) -> Result<&Entry, ExecError> {
        self.exec
            .outputs
            .iter()
            .find(|e| e.name == name)
            .ok_or_else(|| ExecError::Output { name: name.into(), message: "not an output of the graph".into() })
    }
}

impl Drop for Executor {
    fn drop(&mut self) {
        // Steps may still be in flight (submitted, never finished) on main or secondary streams.
        // Drain every stream before the fields go: buckets (CUDA graphs) drop before op instances
        // and communicators, and staging/arena memory must outlive all queued GPU work.
        if let Err(e) = self.drain() {
            eprintln!("openinfer: failed to wait for in-flight steps while dropping the executor: {e}");
        }
    }
}

impl std::fmt::Debug for Executor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Executor")
            .field("nodes", &self.graph.nodes().len())
            .field("activation_bytes", &self.plan.size)
            .field("slots", &self.slots.len())
            .field("in_flight", &self.slots.iter().filter(|s| s.is_some()).count())
            .field("stopped", &self.stopped)
            .finish()
    }
}

impl std::fmt::Debug for StepInputs<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StepInputs").field("slot", &self.slot).field("step", &self.step).finish()
    }
}

impl std::fmt::Debug for StepOutputs<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StepOutputs").field("slot", &self.slot).finish()
    }
}

/// The whole pool of one cache part: `[units, *unit shape]`, units `unit_stride` apart.
fn cache_desc(pools: &CachePools, r: CacheRef, dtype: openinfer_api::dtype::DType) -> Result<TensorDesc, TensorError> {
    let (addr, shape, strides) = pools.part_tensor(r);
    // SAFETY: the pool region holds every unit of the part at these strides
    unsafe { TensorDesc::from_raw_strided(addr, &shape, &strides, dtype) }
}

/// Every symbol `max` bounds must be in `1..=max`.
fn check_range(max: &Bindings, step: &Bindings) -> Result<(), ExecError> {
    for sym in Sym::ALL {
        if let Some(m) = max.get(sym) {
            let value = step.get(sym);
            if !value.is_some_and(|v| (1..=m).contains(&v)) {
                return Err(ExecError::OutOfRange { sym: sym.name(), value, max: m });
            }
        }
    }
    Ok(())
}

/// Bucket order: by T, then B, then P.
fn key(b: &Bindings) -> (Option<i64>, Option<i64>, Option<i64>) {
    (b.t, b.b, b.p)
}

fn align_up(x: u64) -> u64 {
    x.div_ceil(DEFAULT_ALIGN) * DEFAULT_ALIGN
}

fn carve_dev(arena: &Arc<DeviceArena>, bytes: u64, tag: MemTag) -> Result<Option<DeviceRegion>, ArenaError> {
    if bytes == 0 {
        Ok(None)
    } else {
        arena.carve(bytes, tag).map(Some)
    }
}

fn carve_host(arena: &Arc<HostArena>, bytes: u64) -> Result<Option<HostRegion>, ArenaError> {
    if bytes == 0 {
        Ok(None)
    } else {
        arena.carve(bytes, MemTag::Staging).map(Some)
    }
}

/// Row-major with no gaps (strides of size-1 dimensions do not matter). An empty tensor has
/// no elements to be out of place, so it always is.
fn is_contiguous(d: &TensorDesc) -> bool {
    if d.shape().contains(&0) {
        return true;
    }
    let mut expect = 1i64;
    for (&dim, &stride) in d.shape().iter().zip(d.strides()).rev() {
        if dim != 1 && stride != expect {
            return false;
        }
        expect *= dim;
    }
    true
}
