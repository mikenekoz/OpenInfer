//! Stages: computations that run once per call, without tokens or caches.
//!
//! A stage is a graph over *items* (`P`, whatever the model counts: patches, audio frames, ...). A
//! call gives values for some number of items and gets one [value](crate::values) per graph output,
//! at once; the data follows when [`StageRunner::step`] has run a batch. A batch is several calls'
//! items one after another: `P` items of `B` calls. Its graph inputs:
//!
//! | input | shape | |
//! |---|---|---|
//! | any name | `[P, ...]` | a value per item; a call gives `[its items, ...]` |
//! | any name | `[B, ...]` | a value per call; a call gives `[...]` |
//! | `oi.cu_items` | `[B + 1]`, i32 | call `b` has items `cu_items[b] .. cu_items[b + 1]` |
//!
//! Every output's first dimension is a multiple of `P` or of `B`, so that each call has its share.
//!
//! A stage has memory of its own: weights, activations and inputs come first, the rest holds its
//! outputs. When that is full of values somebody holds, the stage waits.

use std::collections::{BTreeMap, VecDeque};
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::Arc;

use openinfer_api::dtype::DType;
use openinfer_api::graph::{Bindings, Expr, Graph, Sym, TensorKind};
use openinfer_api::memory::MemTag;
use openinfer_api::registry::{BuildError, ConfigError};
use openinfer_api::weights::WeightManifest;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::comm::{CommGroups, Job};
use crate::device::{self, DeviceArena, HostArena, Stream};
use crate::engine::build::compile_ops;
use crate::engine::components::{config_err, device_err, exec_err};
use crate::engine::{EngineError, HostTensor};
use crate::exec::{Base, Copy, ExecConfig, ExecPlan, Executor, InputContent, Shared};
use crate::rank::Rank;
use crate::values::{PoolId, ValueId, ValueInfo, Values, UNIT};
use crate::weights::{load, Checkpoint, LoadConfig, LoadReport, WeightError, WeightStore};

/// The offsets of a batch's calls.
pub const CU_ITEMS: &str = "oi.cu_items";

pub const STAGE_VERSION: u32 = 1;

/// What `oi.Stage` describes: one JSON object, like an engine's archive ([`crate::config`]).
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StageArchive {
    pub version: u32,
    pub model: StageModel,
    pub stage: StageSpec,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StageModel {
    pub graph: Value,
    /// Shape bindings may come from another rank's inputs after placement.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub grouped: bool,
    pub manifest: Value,
    /// Absolute path.
    pub checkpoint: PathBuf,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StageSpec {
    /// Bytes of device memory: weights, activations, inputs, then the outputs.
    pub memory: u64,
    /// Items one batch, and so one call, can have.
    pub max_items: u32,
    /// Calls one batch can have.
    #[serde(default = "default_max_calls")]
    pub max_calls: u32,
}

fn default_max_calls() -> u32 {
    8
}

/// A checked archive, ready for [`build_stage`].
#[derive(Debug)]
pub struct ResolvedStage {
    /// Every default filled in.
    pub archive: StageArchive,
    /// How to call it, here or from another process.
    pub signature: Arc<StageSignature>,
    graph: Graph,
    manifest: WeightManifest,
}

/// What a caller has to know of a stage: enough to check a call and to describe its outputs
/// without the stage.
#[derive(Debug)]
pub struct StageSignature {
    graph: Graph,
    layout: Layout,
    max_items: u32,
    /// Digest of the archive: what a call's outputs depend on besides its inputs.
    identity: [u8; 32],
}

/// What a caller gives for an input.
#[derive(Clone, Debug)]
pub enum CallValue {
    Host(HostTensor),
    Rows(ValueRows),
}

impl From<HostTensor> for CallValue {
    fn from(t: HostTensor) -> Self {
        Self::Host(t)
    }
}

/// Rows `first .. first + rows` (along the first dimension) of a value that a stage makes, as the items of
/// an input. It need not be there yet.
#[derive(Clone, Debug)]
pub struct ValueRows {
    /// The number the caller knows it by.
    pub value: u64,
    pub info: ValueInfo,
    pub first: u32,
    pub rows: u32,
}

/// An input of a checked call.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CallData {
    Bytes(Vec<u8>),
    /// Bytes `from .. from + bytes` of a value.
    Value {
        value: u64,
        from: u64,
        bytes: u64,
    },
}

/// A checked call ([`StageSignature::prepare`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PreparedCall {
    pub items: i64,
    /// In the signature's order.
    pub inputs: Vec<CallData>,
    /// The outputs, in the order of [`StageSignature::output_names`].
    pub outputs: Vec<ValueInfo>,
}

#[derive(Debug)]
struct Layout {
    inputs: Vec<CallInput>,
    outputs: Vec<CallOutput>,
    /// The graph takes [`CU_ITEMS`].
    offsets: bool,
}

#[derive(Debug)]
struct CallInput {
    name: String,
    dtype: DType,
    per_item: bool,
    /// The dimensions after the first.
    rest: Vec<i64>,
    /// Of one item's value, or one call's.
    bytes: usize,
}

#[derive(Debug)]
struct CallOutput {
    name: String,
    dtype: DType,
    /// The first dimension.
    rows: Expr,
    rest: Vec<i64>,
    row_bytes: u64,
}

impl CallOutput {
    fn rows(&self, items: i64) -> i64 {
        self.rows.eval(&bindings(items, 1)).expect("checked")
    }
}

fn bindings(items: i64, calls: i64) -> Bindings {
    Bindings { t: None, b: Some(calls), p: Some(items) }
}

/// Parse and check a stage's archive: all that needs neither the device nor the checkpoint.
pub fn resolve_stage(text: &str) -> Result<ResolvedStage, ConfigError> {
    let at = |path: &str, message: String| ConfigError { path: path.to_owned(), message };
    let archive: StageArchive = serde_json::from_str(text).map_err(|e| at("", e.to_string()))?;
    if archive.version != STAGE_VERSION {
        let message = format!("stage version {} is not supported (expected {STAGE_VERSION})", archive.version);
        return Err(at("version", message));
    }
    let spec = &archive.stage;
    for (name, value) in
        [("memory", spec.memory), ("max_items", spec.max_items.into()), ("max_calls", spec.max_calls.into())]
    {
        if value == 0 {
            return Err(at(&format!("stage.{name}"), "must be positive".into()));
        }
    }
    let graph = Graph::from_json(&archive.model.graph.to_string()).map_err(|e| at("model.graph", e.to_string()))?;
    let manifest = WeightManifest::from_json(&archive.model.manifest.to_string())
        .map_err(|e| at("model.manifest", e.to_string()))?;
    let layout = layout(&graph, archive.model.grouped).map_err(|e| at("model.graph", e))?;
    let json = serde_json::to_vec(&archive).expect("plain data");
    let identity = Sha256::new_with_prefix(b"openinfer.stage.v1\0").chain_update(json).finalize().into();
    let signature =
        Arc::new(StageSignature { graph: graph.clone(), layout, max_items: archive.stage.max_items, identity });
    Ok(ResolvedStage { archive, signature, graph, manifest })
}

fn layout(graph: &Graph, grouped: bool) -> Result<Layout, String> {
    if graph.caches().next().is_some() {
        return Err("a stage keeps nothing between calls: it cannot have caches".into());
    }
    if graph.symbols().contains(&Sym::T) {
        return Err("a stage has no tokens: use P for its items and B for its calls".into());
    }
    if let Some(n) = graph.nodes().iter().position(|n| !grouped && n.comm.is_some()) {
        return Err(format!(
            "{} communicates with other ranks, but a stage runs as a single one",
            graph.describe_node(n)
        ));
    }
    let constant = |dims: &[Expr]| -> Option<Vec<i64>> {
        dims.iter().map(|d| d.eval(&Bindings::default()).ok().filter(|&d| d > 0)).collect()
    };
    let size = |name: &str, dtype: DType, rest: &[i64]| {
        let bytes = dtype.element_bytes().ok_or_else(|| format!("{name:?}: {dtype} is not a whole number of bytes"))?;
        rest.iter().try_fold(bytes, |n, &d| n.checked_mul(d as u64)).ok_or_else(|| format!("{name:?} is too large"))
    };
    let (mut inputs, mut offsets) = (Vec::new(), false);
    for (name, id) in graph.inputs() {
        let t = &graph.tensors()[id];
        if name == CU_ITEMS {
            if t.dtype != DType::I32 || t.shape != [Expr::parse("B + 1").expect("valid")] {
                return Err(format!("{CU_ITEMS:?} must be i32 of shape [B + 1]"));
            }
            offsets = true;
            continue;
        }
        if name.starts_with("oi.") {
            return Err(format!("input {name:?} belongs to an engine's step; a stage has only {CU_ITEMS:?}"));
        }
        let bad = || format!("input {name:?}: the first dimension must be P or B and the others positive constants");
        let (per_item, rest) = match t.shape.split_first() {
            Some((Expr::Sym(s @ (Sym::P | Sym::B)), rest)) => (*s == Sym::P, constant(rest).ok_or_else(bad)?),
            _ => return Err(bad()),
        };
        let bytes = size(name, t.dtype, &rest)? as usize;
        inputs.push(CallInput { name: name.into(), dtype: t.dtype, per_item, rest, bytes });
    }
    if !grouped && !inputs.iter().any(|i| i.per_item) {
        return Err("no input has a first dimension of P, so a call would not say how many items it has".into());
    }
    let mut outputs = Vec::new();
    for (name, &id) in graph.outputs() {
        let t = &graph.tensors()[id];
        let bad = || {
            format!(
                "output {name:?}: the first dimension must be a multiple of P or of B, so that each call has its \
                 share, and the others positive constants"
            )
        };
        let (rows, rest) = t.shape.split_first().ok_or_else(bad)?;
        let rest = constant(rest).ok_or_else(bad)?;
        let at = |p, b| rows.eval(&bindings(p, b)).ok();
        let shared = |p, b, q, c| Some(at(p, b)? + at(q, c)? == at(p + q, b + c)?);
        // linear in (P, B): checked on enough points to exclude divisions
        let linear = [(1, 1, 1, 1), (2, 1, 3, 1), (5, 1, 7, 2), (64, 3, 11, 1), (127, 1, 130, 4)];
        if !linear.iter().all(|&(p, b, q, c)| shared(p, b, q, c) == Some(true)) || at(1, 1).is_none_or(|n| n < 1) {
            return Err(bad());
        }
        // its bytes are copied as they are
        if let TensorKind::View { strides, .. } = &t.kind {
            let contiguous = |p, b| {
                let eval = |d: &Expr| d.eval(&bindings(p, b)).ok();
                let mut next = 1;
                t.shape.iter().zip(strides).rev().all(|(d, s)| {
                    let (Some(d), Some(s)) = (eval(d), eval(s)) else { return false };
                    let fits = d == 1 || s == next;
                    next *= d;
                    fits
                })
            };
            if !contiguous(2, 1) || !contiguous(7, 3) {
                return Err(format!("output {name:?} is a strided view; return a contiguous tensor"));
            }
        }
        let row_bytes = size(name, t.dtype, &rest)?;
        outputs.push(CallOutput { name: name.clone(), dtype: t.dtype, rows: rows.clone(), rest, row_bytes });
    }
    Ok(Layout { inputs, outputs, offsets })
}

/// What was built (for `info()`).
#[derive(Clone, Debug)]
pub struct StageReport {
    pub weight_bytes: u64,
    pub activation_bytes: u64,
    pub input_bytes: u64,
    /// Memory for outputs.
    pub output_bytes: u64,
    pub load: LoadReport,
}

/// Build a stage on its rank's device thread. The rank's engines and other stages can be built
/// before or after it.
pub fn build_stage(rank: &Rank, resolved: ResolvedStage) -> Result<(StageRunner, StageReport), BuildError> {
    build_stage_on(rank, resolved, None)
}

pub fn build_stage_on(
    rank: &Rank,
    resolved: ResolvedStage,
    job: Option<&mut Job>,
) -> Result<(StageRunner, StageReport), BuildError> {
    let ResolvedStage { archive, signature, graph, manifest } = resolved;
    let (spec, device) = (archive.stage, rank.device());
    let checkpoint = Checkpoint::open(&archive.model.checkpoint).map_err(config_err)?;
    let ops = compile_ops(&graph).map_err(device_err)?;
    device::select(device).map_err(device_err)?;
    let cfg = ExecConfig {
        max: bindings(spec.max_items.into(), spec.max_calls.into()),
        input_slots: 1,
        graph_buckets: Vec::new(),
        detail_groups: None,
    };
    let comms = match job {
        Some(job) => CommGroups::init(job, device).map_err(device_err)?,
        None => CommGroups::default(),
    };
    let memory = spec
        .memory
        .checked_sub(comms.bytes())
        .ok_or_else(|| config_err("stage.memory cannot hold its communicators"))?;
    let plan = ExecPlan::new(graph, ops, device, cfg, None, &comms).map_err(exec_err)?.keep_outputs_on_device();
    let arena = DeviceArena::with_capacity(device, memory).map_err(device_err)?;
    let weights = Arc::new(WeightStore::carve(&arena, &[plan.graph()]).map_err(config_err)?);
    let carve = |bytes, tag| (bytes != 0).then(|| arena.carve(bytes, tag)).transpose().map_err(config_err);
    let (activation_bytes, input_bytes) = (plan.activation_bytes(), plan.input_bytes());
    let activations = carve(activation_bytes, MemTag::Activations)?;
    let inputs = carve(input_bytes, MemTag::Inputs)?;

    // the rest holds outputs, at least those of the largest call
    let units = arena.remaining().saturating_sub(4096) / UNIT;
    let largest: u64 = signature
        .layout
        .outputs
        .iter()
        .map(|o| (o.rows(spec.max_items.into()) as u64 * o.row_bytes).div_ceil(UNIT))
        .sum();
    if units < largest {
        return Err(config_err(format!(
            "stage.memory is {} bytes and leaves {} for outputs; those of one call with {} items (max_items) take {}",
            spec.memory,
            units * UNIT,
            spec.max_items,
            largest * UNIT
        )));
    }
    let output_bytes = units * UNIT;
    let pool = rank.values().borrow_mut().add_pool(arena.carve(output_bytes, MemTag::Encoder).map_err(config_err)?);

    let stream = rank.stream().map_err(device_err)?;
    let load = load(&manifest, &checkpoint, &weights, &stream, &LoadConfig::default()).map_err(|e| match &e {
        WeightError::Weight { name, .. } if name == "<staging>" => device_err(e),
        _ => config_err(e),
    })?;
    let host = HostArena::reserve(plan.host_bytes().map_err(exec_err)?).map_err(device_err)?;
    let shared = Shared { weights: weights.clone(), activations, inputs, caches: None, stream: stream.clone() };
    let exec = Executor::bind(plan, &host, shared).map_err(exec_err)?;
    let report = StageReport {
        weight_bytes: weights.region().map_or(0, |r| r.len()),
        activation_bytes,
        input_bytes,
        output_bytes,
        load,
    };
    Ok((StageRunner { exec, stream, signature, spec, pool, calls: VecDeque::new() }, report))
}

/// A stage, running on its rank's device thread.
pub struct StageRunner {
    exec: Executor,
    stream: Rc<Stream>,
    signature: Arc<StageSignature>,
    spec: StageSpec,
    pool: PoolId,
    /// Waiting for a batch, oldest first.
    calls: VecDeque<Call>,
}

struct Call {
    items: i64,
    /// By [`Layout::inputs`]. The values among them are held.
    inputs: Vec<CallData>,
    /// The values to fill: `(index in Layout::outputs, value)`. Outputs that were there already,
    /// or that an earlier call is about to fill, are not among them.
    fill: Vec<(usize, ValueId)>,
}

fn reads(inputs: &[CallData]) -> impl Iterator<Item = ValueId> + '_ {
    inputs.iter().filter_map(|d| match d {
        CallData::Value { value, .. } => Some(ValueId(*value)),
        CallData::Bytes(_) => None,
    })
}

impl PreparedCall {
    /// The values it reads, one as often as it is an input.
    pub fn reads(&self) -> impl Iterator<Item = ValueId> + '_ {
        reads(&self.inputs)
    }
}

impl Call {
    /// The values it reads.
    fn reads(&self) -> impl Iterator<Item = ValueId> + '_ {
        reads(&self.inputs)
    }

    fn release(&self, values: &mut Values) {
        self.reads().for_each(|id| values.release(id).expect("held by the call"));
    }
}

pub type OutputShapes = Vec<(Vec<i64>, DType)>;

impl StageSignature {
    /// Whether the graph takes a batch of `calls` calls with `items` items in all: a view may need
    /// more of them than there are.
    fn check_items(&self, items: i64, calls: i64) -> Result<(), String> {
        self.graph.shapes(&bindings(items, calls)).map(|_| ()).map_err(|e| e.to_string())
    }

    pub fn output_names(&self) -> impl Iterator<Item = &str> {
        self.layout.outputs.iter().map(|o| o.name.as_str())
    }

    /// Validate shapes and infer outputs before a producer has run. No content
    /// identity is assigned until the actual inputs are available.
    pub fn shapes(&self, given: BTreeMap<String, Vec<i64>>) -> Result<(i64, OutputShapes), String> {
        self.shard_shapes(given, None)
    }

    /// Placement may leave this member without any per-item inputs. All members
    /// still use the item count supplied by the caller of the whole stage.
    pub fn shard_shapes(
        &self,
        given: BTreeMap<String, Vec<i64>>,
        items: Option<i64>,
    ) -> Result<(i64, OutputShapes), String> {
        self.infer(given.into_iter().map(|(k, v)| (k, (v, None))).collect(), items)
    }

    fn infer(
        &self,
        mut given: BTreeMap<String, (Vec<i64>, Option<DType>)>,
        count: Option<i64>,
    ) -> Result<(i64, OutputShapes), String> {
        let mut items = count.map(|n| (n, "another rank"));
        for input in &self.layout.inputs {
            let name = &input.name;
            let (shape, kind) = given.remove(name).ok_or_else(|| format!("input {name:?} is missing"))?;
            let dtype = kind.unwrap_or(input.dtype);
            let rest = if input.per_item { shape.get(1..) } else { Some(shape.as_slice()) };
            if dtype != input.dtype || rest != Some(input.rest.as_slice()) {
                let first = if input.per_item { "items, " } else { "" };
                let want = input.rest.iter().map(i64::to_string).collect::<Vec<_>>().join(", ");
                return Err(format!("input {name:?} is {} [{first}{want}], got {} {shape:?}", input.dtype, dtype));
            }

            if input.per_item {
                let count = shape[0];
                match items {
                    Some((n, other)) if n != count => {
                        return Err(format!("input {name:?} has {count} items, {other:?} has {n}"));
                    }
                    _ => items = Some((count, name)),
                }
                if count < 1 || count > i64::from(self.max_items) {
                    return Err(format!("a call has 1..={} items (max_items), got {count}", self.max_items));
                }
            }
        }
        if let Some(name) = given.keys().next() {
            let known: Vec<&str> = self.layout.inputs.iter().map(|i| i.name.as_str()).collect();
            return Err(format!("the stage has no input {name:?} (its inputs: {known:?})"));
        }
        let (items, _) = items.ok_or("a stage call needs an input with P items")?;
        self.check_items(items, 1).map_err(|e| format!("a call with {items} items: {e}"))?;

        let outputs = self
            .layout
            .outputs
            .iter()
            .map(|o| {
                let rows = o.rows(items);
                (std::iter::once(rows).chain(o.rest.iter().copied()).collect(), o.dtype)
            })
            .collect();
        Ok((items, outputs))
    }

    /// Check a call. The error says what is wrong with its inputs.
    pub fn prepare(&self, given: BTreeMap<String, CallValue>) -> Result<PreparedCall, String> {
        self.prepare_shard(given, None)
    }
    pub fn graph(&self) -> &Graph {
        &self.graph
    }
    pub fn input_names(&self) -> impl Iterator<Item = (&str, bool)> {
        self.layout.inputs.iter().map(|i| (i.name.as_str(), i.per_item))
    }
    pub fn prepare_shard(
        &self,
        mut given: BTreeMap<String, CallValue>,
        count: Option<i64>,
    ) -> Result<PreparedCall, String> {
        let mut shapes = BTreeMap::new();
        for (name, value) in &given {
            let (shape, dtype) = match value {
                CallValue::Host(t) => (t.shape.clone(), t.dtype),
                CallValue::Rows(r) => {
                    if self.layout.inputs.iter().any(|i| &i.name == name && !i.per_item) {
                        return Err(format!("input {name:?} is one value per call: give it as an array, not a handle"));
                    }
                    let mut shape = r.info.shape.clone();
                    if let Some(have) = shape.first_mut() {
                        let last = i64::from(r.first) + i64::from(r.rows);
                        if last > *have {
                            return Err(format!("input {name:?}: rows {}..{last} of a value with {have}", r.first));
                        }
                        *have = i64::from(r.rows);
                    }
                    (shape, r.info.dtype)
                }
            };
            shapes.insert(name.clone(), (shape, Some(dtype)));
        }
        let (items, outputs) = self.infer(shapes, count)?;
        let mut inputs = Vec::with_capacity(self.layout.inputs.len());
        let mut hash = Sha256::new_with_prefix(b"openinfer.call.v1\0").chain_update(self.identity);
        for input in &self.layout.inputs {
            let name = &input.name;
            let value = given.remove(name).ok_or_else(|| format!("input {name:?} is missing"))?;
            let count = if input.per_item { items } else { 1 };
            let bytes = count as usize * input.bytes;
            inputs.push(match value {
                CallValue::Host(t) => {
                    if t.bytes.len() != bytes {
                        let len = t.bytes.len();
                        return Err(format!("input {name:?}: {len} bytes do not make {} {:?}", t.dtype, t.shape));
                    }
                    hash.update((bytes as u64).to_le_bytes());
                    hash.update(&t.bytes);
                    CallData::Bytes(t.bytes)
                }
                CallValue::Rows(r) => {
                    let (from, bytes) = (u64::from(r.first) * input.bytes as u64, bytes as u64);
                    // no array is this long
                    hash.update(u64::MAX.to_le_bytes());
                    hash.update(r.info.digest);
                    hash.update(from.to_le_bytes());
                    hash.update(bytes.to_le_bytes());
                    CallData::Value { value: r.value, from, bytes }
                }
            });
        }
        let outputs = self.layout.outputs.iter().zip(outputs).map(|(o, (shape, dtype))| ValueInfo {
            digest: hash.clone().chain_update(&o.name).finalize().into(),
            bytes: shape[0] as u64 * o.row_bytes,
            shape,
            dtype,
        });
        let outputs = outputs.collect();
        Ok(PreparedCall { items, inputs, outputs })
    }
}

impl StageRunner {
    pub fn signature(&self) -> &Arc<StageSignature> {
        &self.signature
    }

    /// Whether what the call reads and what it makes can all be there at the same time: it never runs otherwise.
    /// The error says what does not fit.
    pub fn check_room(&self, values: &Values, call: &PreparedCall) -> Result<(), String> {
        let made: u64 = call.outputs.iter().map(|o| o.bytes.div_ceil(UNIT)).sum();
        values.fit_together(&call.reads().collect::<Vec<_>>(), &[(self.pool, made)]).map_err(|(have, need)| {
            format!("the values this call needs take {need} bytes, but the memory they are in has room for {have}")
        })
    }

    /// Queue a call this stage's signature prepared; the values it reads are the rank's, by
    /// [`ValueId`], and are held until it has run. Its outputs, each held for the caller.
    pub fn enqueue(&mut self, values: &mut Values, call: PreparedCall) -> Vec<ValueId> {
        let PreparedCall { items, inputs, outputs } = call;
        let (mut out, mut fill) = (Vec::with_capacity(outputs.len()), Vec::new());
        for (i, info) in outputs.into_iter().enumerate() {
            let (id, new) = values.open(self.pool, info);
            if new {
                fill.push((i, id));
            }
            out.push(id);
        }
        if !fill.is_empty() {
            let call = Call { items, inputs, fill };
            call.reads().for_each(|id| values.hold(id).expect("the caller holds what it gives"));
            self.calls.push_back(call);
        }
        out
    }

    /// The waiting call that makes `id`, if there is one: all it makes, and all it reads.
    pub(crate) fn maker(&self, id: ValueId) -> Option<(Vec<ValueId>, Vec<ValueId>)> {
        let call = self.calls.iter().find(|c| c.fill.iter().any(|&(_, made)| made == id))?;
        Some((call.fill.iter().map(|&(_, made)| made).collect(), call.reads().collect()))
    }

    /// The call that makes `ids`, if it is one of this stage's, becomes the next.
    pub(crate) fn promote(&mut self, ids: &[ValueId]) {
        if let Some(at) = self.calls.iter().position(|c| c.fill.iter().any(|(_, id)| ids.contains(id))) {
            let call = self.calls.remove(at).expect("found");
            self.calls.push_front(call);
        }
    }

    /// Calls no batch has taken yet.
    pub fn waiting(&self) -> usize {
        self.calls.len()
    }

    /// Run the oldest calls that fit in one batch, of those whose inputs are there, if there is memory for
    /// their outputs. Returns whether a batch ran.
    pub(crate) fn step(&mut self, values: &mut Values) -> Result<bool, EngineError> {
        // calls whose outputs nobody wants any more
        self.calls.retain(|call| {
            let wanted = call.fill.iter().any(|&(_, id)| values.is_held(id));
            if !wanted {
                call.fill.iter().for_each(|&(_, id)| values.drop_unfilled(id));
                call.release(values);
            }
            wanted
        });
        let (mut batch, mut items, mut at) = (Vec::new(), 0, 0);
        while let Some(call) = self.calls.get(at) {
            if !call.reads().all(|id| values.is_ready(id).expect("held by the call")) {
                at += 1; // later ones may have theirs
                continue;
            }
            let ids: Vec<ValueId> = call.fill.iter().map(|&(_, id)| id).collect();
            let (calls, total) = (batch.len() as i64 + 1, items + call.items);
            if calls > i64::from(self.spec.max_calls)
                || total > i64::from(self.spec.max_items)
                // each call is fine by itself
                || calls > 1 && self.signature.check_items(total, calls).is_err()
                || !values.allocate(&ids)
            {
                break;
            }
            items += call.items;
            batch.push(self.calls.remove(at).expect("just seen"));
        }
        if batch.is_empty() {
            return Ok(false);
        }
        self.run(&batch.iter().collect::<Vec<_>>(), items, values).map_err(|e| EngineError::Device(e.to_string()))?;
        batch.iter().flat_map(|c| &c.fill).for_each(|&(_, id)| values.fill(id));
        batch.iter().for_each(|c| c.release(values));
        Ok(true)
    }

    fn run(&mut self, batch: &[&Call], items: i64, values: &Values) -> Result<(), Box<dyn std::error::Error>> {
        let mut step = self.exec.begin(bindings(items, batch.len() as i64))?;
        for (i, input) in self.signature.layout.inputs.iter().enumerate() {
            let given = || batch.iter().map(|c| &c.inputs[i]);
            if let [Call { inputs, .. }] = batch {
                if let CallData::Bytes(bytes) = &inputs[i] {
                    step.set_bytes(&input.name, bytes)?;
                    continue;
                }
            }
            let (mut host, mut copies, mut at) = (Vec::new(), Vec::new(), 0);
            let on_host = given().any(|d| matches!(d, CallData::Bytes(_)));
            for data in given() {
                match data {
                    CallData::Bytes(bytes) => {
                        host.resize(at as usize, 0);
                        host.extend_from_slice(bytes);
                        at += bytes.len() as u64;
                    }
                    CallData::Value { value, from, bytes } => {
                        for (ptr, len) in values.segments(ValueId(*value), *from..from + bytes)? {
                            copies.push(Copy { to: at, from: ptr, bytes: len });
                            at += len;
                        }
                    }
                }
            }
            host.resize(if on_host { at as usize } else { 0 }, 0);
            let base = if on_host { Base::Bytes(host) } else { Base::Byte(0) };
            // SAFETY: the calls hold the values, which were filled by work that is on this stream already
            unsafe { step.set_content(&input.name, &InputContent { base, copies })? };
        }
        if self.signature.layout.offsets {
            let mut offsets = vec![0i32];
            for call in batch {
                offsets.push(offsets[offsets.len() - 1] + call.items as i32);
            }
            step.set(CU_ITEMS, &offsets)?;
        }
        let ticket = step.submit()?;
        for (i, output) in self.signature.layout.outputs.iter().enumerate() {
            let (mut from, _) = self.exec.device_output(&ticket, &output.name)?;
            for call in batch {
                let bytes = output.rows(call.items) as u64 * output.row_bytes;
                if let Some(&(_, id)) = call.fill.iter().find(|&&(o, _)| o == i) {
                    let mut at = from;
                    for (to, len) in values.segments(id, 0..bytes)? {
                        // SAFETY: the output stays until the next step on this stream; the value's
                        // memory is its own, and earlier readers of it are ahead on the stream
                        unsafe { self.stream.copy_async(to, at, len)? };
                        at += len;
                    }
                }
                from += bytes;
            }
        }
        self.exec.finish(ticket)?;
        Ok(())
    }
}

mod group;
pub use group::{identify, GroupStage, Proposal};

#[cfg(test)]
mod tests;
