//! The engine core: requests, the scheduler, the KV manager and a device, one step at a time.
//!
//! [`Engine::step`] runs one scheduling round: deliver events, ask the scheduler, validate the
//! decision (an illegal one is an [`EngineError::Decision`]: the caller stops the instance),
//! preempt, admit (acquire cached prefixes), allocate every unit the step needs at once (evicting
//! if needed; if it still does not fit, nothing of the step happens), lease, lower, run, then
//! commit: seal and publish whole pages and checkpoints, append sampled tokens, finish requests.
//!
//! M0 is synchronous: one step at a time, run to completion on the calling thread.
//!
//! Tracing: the engine owns its [`Tracer`] and at most one [`Capture`]. The
//! capture's writer thread opens and closes seconds windows on time by itself; a steps window
//! counts device steps, which only the engine sees.

use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::time::Instant;

use openinfer_api::cache::{CacheSpec, GroupId};
use openinfer_api::graph::Bindings;
use openinfer_api::prefix::{ExtraSpan, NamespaceKey, Pos, RequestPath};
use openinfer_api::trace::{self, intern_site, IntoArg, Site, SiteKind, Tag, Tracer, Track};
use openinfer_api::{trace_begin, trace_counter, trace_end, trace_instant, trace_span};

use super::inputs::{InputValue, ModelInput, RequestInputs};
use super::lower::{cache_input, lower, Layout, LowerError, LowerRow, Lowered, PagedLayout, ReuseContext, StateLayout};
use super::sched::{
    place_checkpoints, Checkpoint, Decision, Event, GroupBudget, Limits, ReqStatus, ReqView, Row, SplitScheduler,
    StepPlan, TimedEvent, View,
};
use super::{
    plan::{Op, Operation, Program},
    ReqId,
};
use crate::cache::manager::{CacheError, CheckpointOutcome, KvManager, PublishOutcome, Published, Tick};
use crate::cache::resume::{GroupResume, GroupRule, Recipe, ReplayBase, RestoreRules, StateRestore};
use crate::cache::{Lease, UnitId, UnitState};
use crate::trace::{Capture, CaptureId, CaptureSpec, CaptureState, CaptureStatus, GpuDetail, TraceError};
use crate::values::{SharedValues, ValueId, Values};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DeviceCapabilities {
    pub sampling: bool,
    /// Largest count the device accepts on the i32 input. `Some(0)` supports just the selected token's logprob.
    pub max_top_logprobs: Option<u32>,
}

/// Sampler outputs in batch order, including any padding rows.
#[derive(Debug, Default)]
pub struct StepResult {
    pub next_ids: Vec<i32>,
    pub logprobs: Option<Vec<f32>>,
    pub top: Option<TopLogprobs>,
}

#[derive(Debug)]
pub struct TopLogprobs {
    pub ids: Vec<i32>,
    pub values: Vec<f32>,
    /// Number of entries per row of both arrays.
    pub width: usize,
}

impl StepResult {
    fn check_shape(&self, batch: usize) -> Result<(), EngineError> {
        if self.next_ids.len() != batch || self.logprobs.as_ref().is_some_and(|p| p.len() != batch) {
            return Err(EngineError::Device(format!("sampled ids and logprobs must have {batch} rows")));
        }
        if let Some(top) = &self.top {
            if batch.checked_mul(top.width) != Some(top.ids.len()) || top.ids.len() != top.values.len() {
                return Err(EngineError::Device(format!("expected top logprobs of shape [{batch}, {}]", top.width)));
            }
        }
        Ok(())
    }

    fn token_logprobs(&self, row: usize, k: usize) -> Result<TokenLogprobs, EngineError> {
        let logprobs =
            self.logprobs.as_ref().ok_or_else(|| EngineError::Device("missing requested logprobs".into()))?;
        let mut entries = Vec::new();
        if k > 0 {
            let top = self
                .top
                .as_ref()
                .filter(|top| top.width >= k)
                .ok_or_else(|| EngineError::Device(format!("missing {k} requested top logprobs")))?;
            let start = row * top.width;
            entries.reserve(k);
            for i in start..start + k {
                if let Ok(id) = u32::try_from(top.ids[i]) {
                    entries.push((id, top.values[i]));
                }
            }
        }
        Ok(TokenLogprobs { logprob: logprobs[row], top: entries })
    }
}

/// Runs lowered steps. The executor-backed one is [`super::device::ExecutorDevice`].
pub trait Device {
    fn capabilities(&self) -> DeviceCapabilities {
        DeviceCapabilities::default()
    }
    /// Whether the graph has this input.
    fn has_input(&self, name: &str) -> bool;
    fn entry_policy(&self, _entry: usize) -> super::plan::EntryPolicy {
        super::plan::EntryPolicy::default()
    }
    /// Can this entry populate every group needed to restore a shared prefix?
    fn writes_prefix(&self, _entry: usize, _layout: &Layout) -> bool {
        true
    }
    fn local_state(&self, _name: &str) -> bool {
        false
    }
    fn writes_state(&self, _entry: usize, _name: &str) -> bool {
        true
    }
    /// The inputs the model defines itself.
    fn model_inputs(&self) -> &[ModelInput] {
        &[]
    }
    /// The width of the block table input of paged group `group`, if the graph has it.
    fn block_table_width(&self, group: &str) -> Option<u32>;
    /// The captured shape to pad this entry to, if any.
    fn entry_bucket(&self, _entry: usize, _tokens: u32, _rows: u32) -> Option<Bindings> {
        None
    }
    fn validate_operation(&self, _op: &Operation, _source: Option<usize>, _sample: bool) -> Result<(), EngineError> {
        Ok(())
    }

    /// Return after the device has finished using the step's units, including on failure.
    fn run(&mut self, step: &Lowered) -> Result<StepResult, EngineError>;
    /// The GPU timing detail prepared at startup; captures cannot ask for more.
    fn gpu_timing(&self) -> GpuDetail {
        GpuDetail::None
    }
    /// Whether this device's replica downgraded Layer/Op GPU timing to Step because of
    /// multi-stream graphs.
    fn multi_stream(&self) -> bool {
        false
    }
    /// Called before every round, outside its span: tracing setup that must not
    /// count against a round (the GPU clock calibration at the start of a window).
    fn prepare_trace(&mut self) -> Result<(), EngineError> {
        Ok(())
    }
}

#[derive(Debug, thiserror::Error)]
pub enum EngineError {
    #[error("illegal scheduling decision: {0}")]
    Decision(String),
    #[error("engine configuration: {0}")]
    Config(String),
    #[error(transparent)]
    Cache(#[from] CacheError),
    #[error(transparent)]
    Lower(#[from] LowerError),
    #[error("device: {0}")]
    Device(String),
    #[error("request {0} does not exist")]
    NoRequest(ReqId),
    #[error("request: {0}")]
    Request(String),
    #[error(transparent)]
    Trace(#[from] TraceError),
}

impl From<crate::cache::BlockError> for EngineError {
    fn from(e: crate::cache::BlockError) -> Self {
        EngineError::Cache(e.into())
    }
}

#[derive(Clone, Debug)]
pub struct EngineConfig {
    pub limits: Limits,
    /// Longest request (prompt and output).
    pub max_seq_len: u32,
    /// Sampled token ids must be below this bound.
    pub vocab_size: u32,
    /// The namespace of every request's prefix keys.
    pub namespace: NamespaceKey,
}

/// Per-request sampler inputs. The default uses greedy decoding.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sampling {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: u32,
    pub min_p: f32,
    pub seed: u64,
    /// `None` skips logprobs. `Some(0)` returns only the sampled token's logprob.
    pub top_logprobs: Option<u32>,
}

impl Default for Sampling {
    fn default() -> Self {
        Self { temperature: 0.0, top_p: 1.0, top_k: 0, min_p: 0.0, seed: 0, top_logprobs: None }
    }
}

impl Sampling {
    fn validate(&self, caps: DeviceCapabilities) -> Result<(), EngineError> {
        if !self.temperature.is_finite() || self.temperature < 0.0 {
            return Err(EngineError::Request("temperature must be finite and nonnegative".into()));
        }
        if !(0.0 < self.top_p && self.top_p <= 1.0) {
            return Err(EngineError::Request("top_p must be in (0, 1]".into()));
        }
        if !(0.0..=1.0).contains(&self.min_p) {
            return Err(EngineError::Request("min_p must be in [0, 1]".into()));
        }
        if self.top_k > i32::MAX as u32 {
            return Err(EngineError::Request("top_k exceeds i32::MAX".into()));
        }
        if self.temperature > 0.0 && !caps.sampling {
            return Err(EngineError::Request("this graph only supports greedy decoding".into()));
        }
        if let Some(k) = self.top_logprobs {
            if caps.max_top_logprobs.is_none_or(|n| k > n) {
                return Err(EngineError::Request(format!("this graph does not support top_logprobs={k}")));
            }
        }
        Ok(())
    }
}

/// A request as submitted.
#[derive(Clone, Debug)]
pub struct NewRequest {
    pub prompt: Vec<u32>,
    pub max_new_tokens: u32,
    /// Generation stops after any of these.
    pub stop_tokens: Vec<u32>,
    pub priority: i32,
    pub sampling: Sampling,
    /// Values of the model's own inputs, by name; one left out holds its default.
    pub inputs: BTreeMap<String, InputValue>,
    /// The request's track on the timeline (`Track::Request(id)`): the HTTP request number when
    /// served; `None`: its [`ReqId`].
    pub trace_id: Option<u64>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Finish {
    /// A stop token or the stop hook ended generation (the token is part of the output).
    Stop,
    /// `max_new_tokens` or the longest sequence was reached.
    Length,
    Cancelled,
    /// The sampler returned an invalid token id.
    Error,
}

#[derive(Clone, Debug, PartialEq)]
pub struct TokenLogprobs {
    pub logprob: f32,
    pub top: Vec<(u32, f32)>,
}

/// What a step produced for one request.
#[derive(Clone, Debug, PartialEq)]
pub struct Output {
    pub req: ReqId,
    pub token: Option<u32>,
    pub logprobs: Option<TokenLogprobs>,
    pub finish: Option<Finish>,
    /// Prompt tokens served from the prefix cache at first admission, on the first output only.
    /// Cancelling before admission reports zero.
    pub cached_tokens: Option<u32>,
}

#[derive(Debug)]
struct Request {
    program: Program,
    trace_id: u64,
    path: RequestPath,
    inputs: RequestInputs,
    /// Some value it reads is not ready: the scheduler does not know the request yet.
    blocked: bool,
    max_new_tokens: u32,
    stop: Vec<u32>,
    sampling: Sampling,
    priority: i32,
    arrival: Tick,
    status: ReqStatus,
    generated: u32,
    /// First admission's prefix length (zero while waiting), taken by the first output.
    cached_tokens: Option<u32>,
    checkpoint_hints: Vec<Pos>,
    /// Distinct positions published by this request over all its admissions.
    written_checkpoints: Vec<Pos>,
    /// Placement for this admission, shared by all its scan chunks.
    checkpoints: Vec<Checkpoint>,
    /// Tokens whose cache is computed.
    committed: Pos,
    /// Per `Layout::paged` entry: the units of pages `0, 1, ...` (the null unit for pages a
    /// windowed group no longer needs); the request holds every one but the null unit.
    pages: Vec<Vec<UnitId>>,
    /// Per `Layout::paged` entry: pages known to be sealed (prefix pages and published ones).
    sealed: Vec<usize>,
    /// Per `Layout::state` entry: the mutable unit the next step writes.
    live: Vec<Option<UnitId>>,
    initialized: Vec<bool>,
    /// Per `Layout::state` entry: the held admission checkpoint until the first row reads it.
    restore: Vec<Option<UnitId>>,
}

impl Request {
    fn placement(&self, kv: &KvManager, recipe: &Recipe) -> Vec<Checkpoint> {
        if self.program.publish_limit == 0 {
            return vec![];
        }
        if let Some(stride) = kv.rules().checkpoint_stride().filter(|_| kv.prefix_cache_enabled()) {
            // A checkpoint at position n contains exactly the first n tokens.
            let last = (self.path.len() - self.generated - 1).min(self.program.publish_limit);
            place_checkpoints(
                kv.checkpoint_policy(),
                stride,
                recipe.len,
                recipe.kv_match,
                last + 1,
                &self.checkpoint_hints,
                &self.written_checkpoints,
            )
        } else {
            Vec::new()
        }
    }
}

/// Cumulative checkpoint counts. A checkpoint covers every active State group at one position.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct EngineStats {
    /// Row positions selected by the scheduler, including shared and already cached positions.
    pub checkpoints_requested: u64,
    pub checkpoints_reserved: u64,
    /// Distinct writes skipped because of pool headroom or eviction priority.
    pub checkpoints_dropped: u64,
    pub checkpoints_evicted_probation: u64,
    pub checkpoints_evicted_protected: u64,
    /// Grid-aligned KV match depth beyond the usable prefix, summed over admissions.
    pub checkpoint_tokens_lost: u64,
}

struct ReservedCheckpoint {
    target: Checkpoint,
    /// One exclusively owned unit per Layout.state entry until this step completes.
    units: Vec<Option<UnitId>>,
}

struct ResolvedRow {
    req: ReqId,
    checkpoints: Vec<Checkpoint>,
    start: Pos,
    end: Pos,
    reserved: Vec<ReservedCheckpoint>,
}

pub struct Engine<D: Device> {
    cfg: EngineConfig,
    kv: KvManager,
    sched: SplitScheduler,
    device: D,
    layout: Layout,
    requests: BTreeMap<ReqId, Request>,
    events: Vec<TimedEvent>,
    next_req: ReqId,
    retained_free: Vec<u32>,
    next_event: u64,
    /// Steps in a row that neither ran the device nor preempted (see [`Engine::stalled_steps`]).
    stalled: u32,
    /// Steps sent to the device.
    device_steps: u64,
    stats: EngineStats,
    tracer: Tracer,
    /// Per cache group in spec order: its name, for counters.
    group_tags: Vec<Tag>,
    /// Indexed by [`finish_index`].
    finish_tags: [Tag; 4],
    /// The last capture armed (it stays after closing, for its status).
    capture: Option<Capture>,
    captures: CaptureId,
    /// The thread named [`trace::ENGINE_THREAD`] last.
    engine_thread: Option<std::thread::ThreadId>,
    /// The step the current round ran, for the round's span.
    round_shape: Option<RoundShape>,
    round_sites: BTreeMap<(usize, &'static str), &'static Site>,
    /// The rank's values, which requests can read ([`InputValue::Rows`]).
    values: SharedValues,
}

/// A round that ran no step.
static ROUND_IDLE: Site = Site::new(&trace::ENGINE, "idle", &["now"], SiteKind::Span);

#[derive(Clone, Copy, Debug)]
struct RoundShape {
    t: i64,
    b: i64,
    entry: usize,
    op: Op,
}

fn finish_index(f: Finish) -> usize {
    match f {
        Finish::Stop => 0,
        Finish::Length => 1,
        Finish::Cancelled => 2,
        Finish::Error => 3,
    }
}

/// The cache groups a step carries, checked against what the graph has: each paged group needs a
/// block table wide enough for `max_seq_len` tokens, each state group that keeps checkpoints a
/// `ckpt_slots` input. Shared by [`Engine::new`] and the `kv_manager` component's validation (which
/// runs before anything is built).
pub(crate) fn cache_layout(
    spec: &CacheSpec,
    rules: &RestoreRules,
    max_seq_len: u32,
    has_input: impl Fn(&str) -> bool,
    block_table_width: impl Fn(&str) -> Option<u32>,
) -> Result<(Vec<PagedLayout>, Vec<StateLayout>), EngineError> {
    if rules.restore() == StateRestore::Replay {
        return Err(EngineError::Config("Replay restore is not supported yet".into()));
    }
    let (mut paged, mut state) = (Vec::new(), Vec::new());
    for (g, rule) in rules.groups().iter().enumerate() {
        let name = spec.groups()[g].name.clone();
        match *rule {
            GroupRule::Pages { block_size, .. } => {
                let max_blocks = block_table_width(&name)
                    .ok_or_else(|| EngineError::Config(format!("the graph has no block table for group {name:?}")))?;
                if u64::from(max_blocks) * u64::from(block_size) < u64::from(max_seq_len) {
                    return Err(EngineError::Config(format!(
                        "group {name:?}: {max_blocks} blocks of {block_size} tokens cannot hold {max_seq_len} tokens"
                    )));
                }
                paged.push(PagedLayout { group: g, name, block_size, max_blocks });
            }
            GroupRule::Checkpoint => {
                if !has_input(&cache_input(&name, "ckpt_slots")) {
                    return Err(EngineError::Config(format!("the graph has no ckpt_slots for group {name:?}")));
                }
                state.push(StateLayout { group: g, name });
            }
            _ => {}
        }
    }
    Ok((paged, state))
}

impl<D: Device> Engine<D> {
    /// `tracer` is shared with the engine's components (the device's, the server's).
    pub fn new(
        cfg: EngineConfig,
        mut kv: KvManager,
        sched: SplitScheduler,
        device: D,
        tracer: Tracer,
    ) -> Result<Self, EngineError> {
        if cfg.vocab_size == 0 {
            return Err(EngineError::Config("vocab_size must be positive".into()));
        }
        let spec = kv.spec();
        let (paged, state) = cache_layout(
            spec,
            kv.rules(),
            cfg.max_seq_len,
            |name| {
                device.has_input(name)
                    || spec
                        .groups()
                        .iter()
                        .any(|g| device.local_state(&g.name) && name == cache_input(&g.name, "ckpt_slots"))
            },
            |group| device.block_table_width(group),
        )?;
        let caps = device.capabilities();
        let inputs = device.model_inputs().to_vec();
        let layout =
            Layout { paged, state, sampling: caps.sampling, logprobs: caps.max_top_logprobs.is_some(), inputs };
        let group_tags = spec.groups().iter().map(|g| tracer.tag(&g.name)).collect();
        for group in &layout.state {
            if device.local_state(&group.name) {
                kv.exclude_local_state(group.group);
            }
        }
        let finish_tags = ["stop", "length", "cancelled", "error"].map(|f| tracer.tag(f));
        Ok(Self {
            retained_free: (0..cfg.limits.max_tokens).rev().collect(),
            cfg,
            kv,
            sched,
            device,
            layout,
            requests: BTreeMap::new(),
            events: Vec::new(),
            next_req: 0,
            next_event: 0,
            stalled: 0,
            device_steps: 0,
            stats: EngineStats::default(),
            tracer,
            group_tags,
            finish_tags,
            capture: None,
            captures: 0,
            engine_thread: None,
            round_shape: None,
            round_sites: BTreeMap::new(),
            values: Values::shared(),
        })
    }

    /// Read values from `values`, the store of the engine's rank. Before the first request.
    pub fn share_values(&mut self, values: SharedValues) {
        assert!(self.requests.is_empty(), "requests refer to the store they were submitted with");
        self.values = values;
    }

    pub fn tracer(&self) -> &Tracer {
        &self.tracer
    }

    /// Arm a capture. Fails while the last one is armed or open, or if `spec` asks for layer or op
    /// GPU detail other than the one the device prepared at startup (an engine prepared for op
    /// detail does not answer layer captures: its stamps would inflate the layer times).
    pub fn arm(&mut self, spec: &CaptureSpec) -> Result<CaptureId, EngineError> {
        if let Some(c) = self.capture.as_ref().filter(|c| c.state() != CaptureState::Closed) {
            return Err(TraceError::Unavailable(format!("capture {} is {:?}", c.id(), c.state())).into());
        }
        let prepared = self.device.gpu_timing();
        let mut adjusted;
        let spec = if self.device.multi_stream() && spec.gpu >= GpuDetail::Layer && prepared == GpuDetail::Step {
            adjusted = spec.clone();
            adjusted.gpu = GpuDetail::Step;
            &adjusted
        } else {
            spec
        };
        let step = spec.gpu == GpuDetail::Step && prepared >= GpuDetail::Step;
        if !(spec.gpu == GpuDetail::None || step || spec.gpu == prepared) {
            return Err(TraceError::Unavailable(format!(
                "GPU detail {:?} was not prepared at startup (this engine has {prepared:?})",
                spec.gpu
            ))
            .into());
        }
        self.captures += 1;
        self.capture = Some(Capture::start(self.captures, &self.tracer, spec, Instant::now())?);
        Ok(self.captures)
    }

    /// Close capture `id` now (nothing to do if it is closed already). Fails if its file could not
    /// be written completely.
    pub fn disarm(&mut self, id: CaptureId) -> Result<(), EngineError> {
        let Some(c) = self.capture.as_mut().filter(|c| c.id() == id) else {
            return Err(TraceError::Unavailable(format!("no capture {id}")).into());
        };
        c.close();
        let status = c.status();
        match status.result {
            Some(Err(message)) => Err(TraceError::Io { path: status.path.display().to_string(), message }.into()),
            _ => Ok(()),
        }
    }

    /// The last capture armed.
    pub fn trace_status(&self) -> Option<CaptureStatus> {
        self.capture.as_ref().map(Capture::status)
    }

    pub fn kv(&self) -> &KvManager {
        &self.kv
    }

    pub fn stats(&self) -> EngineStats {
        let cache = self.kv.stats();
        EngineStats {
            checkpoints_evicted_probation: cache.checkpoints_evicted_probation,
            checkpoints_evicted_protected: cache.checkpoints_evicted_protected,
            ..self.stats
        }
    }

    pub fn device(&self) -> &D {
        &self.device
    }

    /// Input limit of the default plan when its first entry runs as a single call.
    pub fn default_call_limit(&self) -> Option<u32> {
        (!self.device.entry_policy(0).chunkable).then_some(self.cfg.limits.max_tokens)
    }

    pub fn device_mut(&mut self) -> &mut D {
        &mut self.device
    }

    pub fn capabilities(&self) -> DeviceCapabilities {
        self.device.capabilities()
    }

    /// Requests not finished yet.
    pub fn pending(&self) -> usize {
        self.requests.len()
    }

    /// Add a request; it waits to be scheduled.
    pub fn submit(&mut self, req: NewRequest, now: Tick) -> Result<ReqId, EngineError> {
        self.submit_with_checkpoint_hints(req, Vec::new(), now)
    }

    /// Submit absolute prompt token counts where future requests may branch. Hints affect
    /// placement only and stay with the request across preemption.
    pub fn submit_with_checkpoint_hints(
        &mut self,
        req: NewRequest,
        checkpoint_hints: Vec<u32>,
        now: Tick,
    ) -> Result<ReqId, EngineError> {
        self.submit_plan(req, checkpoint_hints, now, None)
    }

    pub fn submit_plan(
        &mut self,
        req: NewRequest,
        checkpoint_hints: Vec<u32>,
        now: Tick,
        ops: Option<Vec<Operation>>,
    ) -> Result<ReqId, EngineError> {
        self.submit_group(req, checkpoint_hints, now, ops, None)
    }

    pub fn submit_group(
        &mut self,
        req: NewRequest,
        checkpoint_hints: Vec<u32>,
        now: Tick,
        ops: Option<Vec<Operation>>,
        group: Option<super::inputs::GroupInputs>,
    ) -> Result<ReqId, EngineError> {
        let len = req.prompt.len() as u64;
        if req.prompt.is_empty() || len >= self.cfg.max_seq_len as u64 || req.max_new_tokens == 0 {
            return Err(EngineError::Request(format!(
                "a prompt has 1..{} tokens and max_new_tokens is positive (got {len} tokens, {})",
                self.cfg.max_seq_len, req.max_new_tokens
            )));
        }
        let program = Program::new(&self.device, &self.layout, ops, len as u32, self.cfg.limits.max_tokens)?;
        req.sampling.validate(self.capabilities())?;
        let base = self.kv.rules().base_block_size();
        let hash = self.kv.needs_block_keys() || (!self.layout.state.is_empty() && self.kv.prefix_cache_enabled());
        let mut store = self.values.borrow_mut();
        let mut inputs = RequestInputs::new(&self.layout.inputs, req.inputs, req.prompt.len(), &store)
            .map_err(EngineError::Request)?;
        inputs.group = group;
        let mut path =
            RequestPath::new(program.namespace(inputs.namespace(&self.layout.inputs, self.cfg.namespace)), base, hash);
        let spans = self.input_spans(&inputs, 0..req.prompt.len() as Pos);
        path.extend(&req.prompt, &spans).map_err(|e| EngineError::Request(e.to_string()))?;
        // a request holds all its values while it waits for them: too many would wait forever
        store.fit_together(&inputs.held().collect::<Vec<_>>(), &[]).map_err(|(have, need)| {
            EngineError::Request(format!("its values take {need} bytes, but their stage has {have} for outputs"))
        })?;
        // nothing below fails: the request ends with `end`, which lets go of the values
        inputs.held().for_each(|value| store.hold(value).expect("checked"));
        let blocked = if let Some(g) = &inputs.group {
            inputs.held().next().is_some() || g.peers.iter().any(|p| p.holds_values)
        } else {
            !inputs.resolve(&self.layout.inputs, &mut store)
        };
        drop(store);
        let id = self.next_req;
        self.next_req += 1;
        let trace_id = req.trace_id.unwrap_or(id);
        trace_begin!(self.tracer, trace::REQUEST, "request" on Track::Request(trace_id), prompt_tokens = len);
        let (np, ns) = (self.layout.paged.len(), self.layout.state.len());
        self.requests.insert(
            id,
            Request {
                program,
                trace_id,
                path,
                inputs,
                blocked,
                max_new_tokens: req.max_new_tokens,
                checkpoint_hints,
                written_checkpoints: Vec::new(),
                checkpoints: Vec::new(),
                stop: req.stop_tokens,
                sampling: req.sampling,
                priority: req.priority,
                arrival: now,
                status: ReqStatus::Waiting,
                generated: 0,
                cached_tokens: Some(0),
                committed: 0,
                pages: vec![Vec::new(); np],
                sealed: vec![0; np],
                live: vec![None; ns],
                initialized: vec![false; ns],
                restore: vec![None; ns],
            },
        );
        if !blocked {
            self.event(now, Event::Arrived(id));
        }
        Ok(id)
    }

    /// Let the scheduler know the requests whose values have become ready.
    fn unblock(&mut self, now: Tick) {
        let mut store = self.values.borrow_mut();
        let mut ready = Vec::new();
        for (&id, r) in self.requests.iter_mut().filter(|(_, r)| r.blocked && r.inputs.group.is_none()) {
            r.blocked = !r.inputs.resolve(&self.layout.inputs, &mut store);
            if !r.blocked {
                ready.push(id);
            }
        }
        drop(store);
        ready.into_iter().for_each(|id| self.event(now, Event::Arrived(id)));
    }

    /// Grouped requests are only admitted after the followers have pinned their
    /// own shards. Recheck the leader last, while holding the local value store.
    pub fn waiting_group(&self) -> impl Iterator<Item = (u64, Vec<ValueId>)> + '_ {
        self.requests
            .values()
            .filter(|r| r.blocked)
            .filter_map(|r| Some((r.inputs.group.as_ref()?.request, r.inputs.held().collect())))
    }
    pub fn admit_group(&mut self, request: u64, now: Tick) -> bool {
        let Some((&id, r)) = self
            .requests
            .iter_mut()
            .find(|(_, r)| r.blocked && r.inputs.group.as_ref().is_some_and(|g| g.request == request))
        else {
            return false;
        };
        if !r.inputs.resolve(&self.layout.inputs, &mut self.values.borrow_mut()) {
            return false;
        }
        r.blocked = false;
        self.event(now, Event::Arrived(id));
        true
    }
    /// What the values of the model's own inputs add to the prefix keys of `tokens`.
    fn input_spans(&self, inputs: &RequestInputs, tokens: std::ops::Range<Pos>) -> Vec<ExtraSpan> {
        if self.kv.prefix_cache_enabled() {
            inputs.spans(&self.layout.inputs, tokens)
        } else {
            Vec::new()
        }
    }

    /// Drop a request: it releases its units and is never scheduled again.
    pub fn cancel(&mut self, id: ReqId, now: Tick) -> Result<Output, EngineError> {
        let mut req = self.requests.remove(&id).ok_or(EngineError::NoRequest(id))?;
        self.release_all(&mut req)?;
        self.event(now, Event::Cancelled(id));
        self.end(&req, Finish::Cancelled);
        Ok(Output {
            req: id,
            token: None,
            logprobs: None,
            finish: Some(Finish::Cancelled),
            cached_tokens: req.cached_tokens,
        })
    }

    /// One scheduling round; returns what the step produced (empty if nothing ran).
    pub fn step(&mut self, now: Tick) -> Result<Vec<Output>, EngineError> {
        self.step_with(now, &mut |_, _| false)
    }

    /// Like [`Self::step`], with a hook for each generated token. After checking the request's
    /// stop tokens and before its length limit, `stop(req, token)` can end it with [`Finish::Stop`].
    /// A stop token ends the request without calling the hook.
    pub fn step_with(
        &mut self,
        now: Tick,
        stop: &mut dyn FnMut(ReqId, u32) -> bool,
    ) -> Result<Vec<Output>, EngineError> {
        let thread = std::thread::current().id();
        if self.engine_thread != Some(thread) {
            self.tracer.name_current_thread(trace::ENGINE_THREAD);
            self.engine_thread = Some(thread);
        }
        self.device.prepare_trace()?;
        let steps = self.device_steps;
        let start = self.tracer.enabled(&trace::ENGINE).then(|| self.tracer.now());
        self.round_shape = None;
        let outputs = self.round(now, stop);
        if let Some(start) = start {
            self.trace_round(start, now);
        }
        // after the round's span is recorded: closing a steps window writes the file
        if let Some(c) = self.capture.as_mut().filter(|_| self.device_steps != steps) {
            c.after_device_step();
        }
        outputs
    }

    fn round(&mut self, now: Tick, stop: &mut dyn FnMut(ReqId, u32) -> bool) -> Result<Vec<Output>, EngineError> {
        self.unblock(now);
        let events = std::mem::take(&mut self.events);
        let view = EngineView::new(&self.cfg, &self.kv, &self.layout, &self.requests);
        self.trace_counters(&view);
        let decision = {
            let _s = trace_span!(self.tracer, trace::SCHED, "sched.decide", requests = view.requests.len());
            self.sched.on_events(now, &events, &view);
            self.sched.schedule(now, &view)
        };
        let preempted = !decision.preempt.is_empty();
        let steps = self.device_steps;
        let outputs = self.apply(decision, now, stop)?;
        // an idle engine is not stalled, nor is one whose requests all wait for values: polling it
        // must not count against the next request
        let progressed = self.requests.is_empty() || self.waits_for_values() || preempted || self.device_steps != steps;
        self.stalled = if progressed { 0 } else { self.stalled.saturating_add(1) };
        Ok(outputs)
    }

    /// Record the entry and operation that ran, or an idle round.
    fn trace_round(&mut self, start: u64, now: Tick) {
        let dur = self.tracer.now().saturating_sub(start);
        let Some(shape) = self.round_shape else {
            self.tracer.emit_at(&ROUND_IDLE, Track::Thread, start, dur, &[now.into_arg()]);
            return;
        };
        let op = match shape.op {
            Op::Scan => "scan",
            Op::Call => "call",
            Op::Loop => "loop",
        };
        let site = *self.round_sites.entry((shape.entry, op)).or_insert_with(|| {
            intern_site(&trace::ENGINE, &format!("entry {} {op}", shape.entry), &["now", "t", "b"], SiteKind::Span)
        });
        self.tracer.emit_at(site, Track::Thread, start, dur, &[now.into_arg(), shape.t.into_arg(), shape.b.into_arg()]);
    }

    fn trace_counters(&self, view: &EngineView<'_>) {
        if self.tracer.enabled(&trace::KV) {
            for (b, &tag) in view.budgets.iter().zip(&self.group_tags) {
                trace_counter!(self.tracer, trace::KV, "kv.units" on Track::Named(tag), free = b.free, evictable = b.evictable);
            }
        }
        trace_counter!(
            self.tracer,
            trace::ENGINE,
            "requests",
            waiting = view.requests.iter().filter(|r| r.status != ReqStatus::Running).count(),
            running = view.requests.iter().filter(|r| r.status == ReqStatus::Running).count(),
        );
    }

    /// The last of a request: the values it read are free to go.
    fn end(&self, req: &Request, finish: Finish) {
        let mut store = self.values.borrow_mut();
        for value in req.inputs.held() {
            if !req.blocked {
                store.unpin(value);
            }
            store.release(value).expect("held");
        }
        trace_end!(
            self.tracer,
            trace::REQUEST,
            "request" on Track::Request(req.trace_id),
            tokens = req.generated,
            finish = self.finish_tags[finish_index(finish)],
        );
    }

    /// What each request that waits for values reads, the oldest first ([`crate::rank::Rank::unstick`]).
    pub fn waiting_values(&self) -> impl Iterator<Item = Vec<ValueId>> + '_ {
        self.requests.values().filter(|r| r.blocked).map(|r| r.inputs.held().collect())
    }

    /// Whether there are requests, and all of them wait for values.
    pub fn waits_for_values(&self) -> bool {
        !self.requests.is_empty() && self.requests.values().all(|r| r.blocked)
    }

    /// Steps in a row that neither ran the device nor preempted a request. One is normal: a
    /// step that could not get its units requeues its admissions and lets the scheduler react.
    /// With requests pending, two or more mean none of them can advance.
    pub fn stalled_steps(&self) -> u32 {
        self.stalled
    }

    fn apply(
        &mut self,
        d: Decision,
        now: Tick,
        stop: &mut dyn FnMut(ReqId, u32) -> bool,
    ) -> Result<Vec<Output>, EngineError> {
        for &id in &d.preempt {
            let req = self.requests.get_mut(&id).ok_or(EngineError::NoRequest(id))?;
            if req.status != ReqStatus::Running {
                return Err(EngineError::Decision(format!("preempting request {id}, which is not running")));
            }
            let mut req = self.requests.remove(&id).expect("checked");
            self.release_all(&mut req)?;
            req.status = ReqStatus::Preempted;
            req.program.reset();
            req.committed = 0;
            trace_instant!(self.tracer, trace::REQUEST, "request.preempted" on Track::Request(req.trace_id));
            self.requests.insert(id, req);
        }
        let Some(plan) = d.step else { return Ok(Vec::new()) };
        self.check_plan(&plan)?;
        let admit =
            trace_span!(self.tracer, trace::ENGINE, "engine.admit", admit = plan.admit.len(), rows = plan.rows.len());

        // admit: hold the cached prefixes first, so the evictions below cannot take them
        let mut admitted = Vec::new();
        let mut tokens_lost = 0u64;
        for &id in &plan.admit {
            let was = self.requests[&id].status;
            match self.admit(id, now) {
                Ok(lost) => tokens_lost += u64::from(lost),
                Err(e) => {
                    self.unadmit(&admitted)?;
                    return Err(e);
                }
            }
            admitted.push((id, was));
        }
        // every row's start is known now
        let mut rows = match self.resolve(plan.rows) {
            Ok(rows) => rows,
            Err(error) => {
                self.unadmit(&admitted)?;
                return Err(error);
            }
        };

        // allocate everything the step needs, or nothing
        let need = self.need(&rows);
        for (g, &n) in need.iter().enumerate() {
            let free = self.kv.store(g).free_count();
            if n > free {
                let _s = trace_span!(self.tracer, trace::KV, "kv.evict", group = self.group_tags[g], units = n - free);
                self.kv.evict(g, n - free)?;
            }
        }
        if need.iter().enumerate().any(|(g, &n)| n > self.kv.store(g).free_count()) {
            // nothing of the step happens; its admissions wait at the front of the queue again
            self.unadmit(&admitted)?;
            for &(id, _) in &admitted {
                self.event(now, Event::Requeued(id));
            }
            return Ok(Vec::new());
        }
        self.allocate(&rows)?;
        for (id, was) in admitted {
            let req = self.requests.get_mut(&id).expect("admitted");
            if was == ReqStatus::Waiting {
                req.cached_tokens = Some(req.committed);
            }
            trace_instant!(self.tracer, trace::REQUEST, "request.admitted" on Track::Request(req.trace_id), cached = req.committed);
        }
        drop(admit);

        self.stats.checkpoint_tokens_lost += tokens_lost;
        let result = self.reserve_checkpoints(&mut rows).and_then(|()| self.run_rows(&rows, now, stop));
        // The device runs synchronously. On success the cache owns accepted units, and on
        // every other path (duplicate, ignored, failed row or step) this was the last holder.
        for r in &rows {
            for reservation in &r.reserved {
                for (s, &unit) in self.layout.state.iter().zip(&reservation.units) {
                    if let Some(unit) = unit {
                        self.kv.store_mut(s.group).release(unit)?;
                    }
                }
            }
        }
        let outputs = result?;
        self.event(now, Event::Completed);
        Ok(outputs)
    }

    fn run_rows(
        &mut self,
        rows: &[ResolvedRow],
        now: Tick,
        stop: &mut dyn FnMut(ReqId, u32) -> bool,
    ) -> Result<Vec<Output>, EngineError> {
        let (lowered, leases) = {
            let _s = trace_span!(self.tracer, trace::ENGINE, "engine.lower", rows = rows.len());
            (self.lower(rows)?, self.lease(rows)?)
        };
        self.device_steps += 1;
        self.round_shape = Some(RoundShape {
            t: lowered.bindings.t.unwrap_or(0),
            b: lowered.bindings.b.unwrap_or(0),
            entry: lowered.entry,
            op: self.requests[&rows[0].req].program.current().op,
        });
        let result = self.device.run(&lowered);
        for (g, lease) in leases {
            self.kv.store_mut(g).end_lease(lease)?;
        }
        let result = result?;
        if !result.next_ids.is_empty()
            || rows.iter().any(|r| {
                let req = &self.requests[&r.req];
                req.program.samples(r.end, req.path.len())
            })
        {
            result.check_shape(lowered.bindings.b.expect("lowered batch") as usize)?;
        }
        let _s = trace_span!(self.tracer, trace::ENGINE, "engine.commit", rows = rows.len());
        self.commit(rows, &result, now, stop)
    }

    // ---------------------------------------------------------------------------------------
    // decisions

    fn check_plan(&self, plan: &StepPlan) -> Result<(), EngineError> {
        let bad = |m: String| Err(EngineError::Decision(m));
        if plan.rows.is_empty() {
            return bad("a step without rows".into());
        }
        let limits = self.cfg.limits;
        let tokens: u64 = plan.rows.iter().map(|r| r.num_tokens.get() as u64).sum();
        if plan.rows.len() > limits.max_rows as usize || tokens > limits.max_tokens as u64 {
            return bad(format!("{} rows, {tokens} tokens exceed the limits {limits:?}", plan.rows.len()));
        }
        let required: u64 =
            plan.admit.iter().filter_map(|id| self.requests.get(id)).map(|r| u64::from(r.program.retained)).sum();
        if required > self.retained_free.len() as u64 {
            return bad("retained row budget exceeded".into());
        }
        let mut seen = HashSet::new();
        for &id in &plan.admit {
            let req = self.requests.get(&id).ok_or(EngineError::NoRequest(id))?;
            if !matches!(req.status, ReqStatus::Waiting | ReqStatus::Preempted) || !seen.insert(id) {
                return bad(format!("admitting request {id}, which is {:?} or admitted twice", req.status));
            }
            if !plan.rows.iter().any(|r| r.req == id) {
                return bad(format!("request {id} is admitted without a row"));
            }
        }
        let mut rows = HashSet::new();
        for r in &plan.rows {
            let req = self.requests.get(&r.req).ok_or(EngineError::NoRequest(r.req))?;
            if req.program.current().entry != plan.entry {
                return bad(format!("wrong entry for request {}", r.req));
            }
            if !rows.insert(r.req) {
                return bad(format!("two rows for request {}", r.req));
            }
            if req.status != ReqStatus::Running && !plan.admit.contains(&r.req) {
                return bad(format!("a row for request {}, which is {:?} and not admitted", r.req, req.status));
            }
            if !r.checkpoints.is_empty() && (self.layout.state.is_empty() || !self.kv.prefix_cache_enabled()) {
                return bad(format!("request {}: a checkpoint, but this model keeps none", r.req));
            }
        }
        Ok(())
    }

    /// Rows with their starts, checked against the requests (after admission).
    fn resolve(&self, rows: Vec<Row>) -> Result<Vec<ResolvedRow>, EngineError> {
        let stride = self.kv.rules().checkpoint_stride();
        rows.into_iter()
            .map(|row| {
                let req = &self.requests[&row.req];
                let start = req.program.start(req.committed);
                let end =
                    start.checked_add(row.num_tokens.get()).filter(|&end| end <= req.path.len()).ok_or_else(|| {
                        EngineError::Decision(format!(
                            "request {}: {} tokens from {start} pass its {} known tokens",
                            row.req,
                            row.num_tokens,
                            req.path.len()
                        ))
                    })?;
                let op = req.program.current();
                if match op.op {
                    Op::Call => end != op.end,
                    Op::Scan => end > op.end,
                    Op::Loop => end != start + 1,
                } {
                    return Err(EngineError::Decision(format!("request {}: row outside operation", row.req)));
                }
                let mut previous = start;
                for c in &row.checkpoints {
                    if c.pos <= previous
                        || c.pos > end
                        || !stride.is_some_and(|s| c.pos.is_multiple_of(s))
                        || !req.checkpoints.contains(c)
                    {
                        return Err(EngineError::Decision(format!(
                            "request {}: invalid checkpoint at {}",
                            row.req, c.pos
                        )));
                    }
                    previous = c.pos;
                }
                Ok(ResolvedRow { req: row.req, checkpoints: row.checkpoints, start, end, reserved: Vec::new() })
            })
            .collect()
    }

    fn admit(&mut self, id: ReqId, now: Tick) -> Result<u32, EngineError> {
        let req = self.requests.get(&id).expect("checked");
        let cap = req.program.resume_limit;
        let plan = self.kv.acquire(&req.path.path(), cap, ReplayBase::Initial, now)?;
        let req = self.requests.get_mut(&id).expect("checked");
        for g in &plan.recipe.groups {
            match g {
                GroupResume::Pages { group, pages } => {
                    let i = self.layout.paged.iter().position(|p| p.group == *group).expect("active group");
                    let bs = self.layout.paged[i].block_size;
                    let n = (plan.recipe.len / bs) as usize;
                    let mut units = vec![UnitId(0); n];
                    for &(k, u) in pages {
                        units[k as usize] = u;
                    }
                    req.pages[i] = units;
                    req.sealed[i] = n;
                }
                GroupResume::Checkpoint { group, unit } => {
                    let i = self.layout.state.iter().position(|s| s.group == *group).expect("active group");
                    req.restore[i] = *unit;
                }
                GroupResume::Replay { .. } => unreachable!("Replay is rejected at construction"),
            }
        }
        req.program.reserve(&mut self.retained_free);
        req.checkpoints = req.placement(&self.kv, &plan.recipe);
        req.committed = plan.recipe.len;
        req.status = ReqStatus::Running;
        let lost = self
            .kv
            .rules()
            .checkpoint_stride()
            .map_or(0, |s| (plan.recipe.kv_match / s * s).saturating_sub(plan.recipe.len));
        Ok(lost)
    }

    /// Undo admissions of a step that does not run: each request goes back to its status.
    fn unadmit(&mut self, admitted: &[(ReqId, ReqStatus)]) -> Result<(), EngineError> {
        for &(id, was) in admitted {
            let mut req = self.requests.remove(&id).expect("admitted");
            self.release_all(&mut req)?;
            req.status = was;
            req.committed = 0;
            self.requests.insert(id, req);
        }
        Ok(())
    }

    // ---------------------------------------------------------------------------------------
    // units

    /// New units per cache group the rows need.
    fn need(&self, rows: &[ResolvedRow]) -> Vec<u32> {
        let mut need = vec![0u32; self.kv.spec().groups().len()];
        for r in rows {
            let req = &self.requests[&r.req];
            for (i, p) in self.layout.paged.iter().enumerate() {
                need[p.group] += (r.end.div_ceil(p.block_size) as usize).saturating_sub(req.pages[i].len()) as u32;
            }
            for (i, s) in self.layout.state.iter().enumerate() {
                need[s.group] += req.live[i].is_none() as u32;
            }
        }
        need
    }

    fn allocate(&mut self, rows: &[ResolvedRow]) -> Result<(), EngineError> {
        for r in rows {
            for i in 0..self.layout.paged.len() {
                let (g, bs) = (self.layout.paged[i].group, self.layout.paged[i].block_size);
                while self.requests[&r.req].pages[i].len() < r.end.div_ceil(bs) as usize {
                    let u = self.kv.store_mut(g).alloc()?;
                    self.requests.get_mut(&r.req).expect("row").pages[i].push(u);
                }
            }
            for i in 0..self.layout.state.len() {
                if self.requests[&r.req].live[i].is_none() {
                    let u = self.kv.store_mut(self.layout.state[i].group).alloc()?;
                    self.requests.get_mut(&r.req).expect("row").live[i] = Some(u);
                }
            }
        }
        Ok(())
    }

    fn reserve_checkpoints(&mut self, rows: &mut [ResolvedRow]) -> Result<(), EngineError> {
        let mut candidates: Vec<_> =
            rows.iter().enumerate().flat_map(|(b, r)| r.checkpoints.iter().map(move |&c| (b, c))).collect();
        candidates.sort_by_key(|(_, c)| std::cmp::Reverse(c.tier));
        self.stats.checkpoints_requested += candidates.len() as u64;
        let mut seen = HashSet::new();
        for (b, target) in candidates {
            let path = &self.requests[&rows[b].req].path;
            let key = path.keys()[(target.pos / path.base_block_size() - 1) as usize];
            if !seen.insert((key, target.pos)) || self.kv.has_checkpoint(&path.path(), target.pos) {
                continue;
            }

            // Leave capacity for one more live request in each State pool. Live units of
            // every row in this step have already been allocated.
            const LIVE_HEADROOM: u32 = 1;
            let fits = self.layout.state.iter().filter(|s| !self.device.local_state(&s.name)).all(|s| {
                let free = self.kv.store(s.group).free_count();
                (free > LIVE_HEADROOM || free + self.kv.evictable(s.group) > LIVE_HEADROOM)
                    && (free > 0 || self.kv.evictable_checkpoints(s.group, target.tier) > 0)
            });
            if !fits {
                self.stats.checkpoints_dropped += 1;
                continue;
            }
            // Single-threaded preflight above covers all groups before any eviction or write.
            let mut units = Vec::with_capacity(self.layout.state.len());
            for s in &self.layout.state {
                if self.device.local_state(&s.name) {
                    continue;
                }
                if self.kv.store(s.group).free_count() == 0 {
                    self.kv.evict_checkpoints(s.group, 1, target.tier)?;
                }
            }
            for s in &self.layout.state {
                units.push(
                    (!self.device.local_state(&s.name))
                        .then(|| self.kv.store_mut(s.group).alloc().expect("preflighted checkpoint capacity")),
                );
            }
            rows[b].reserved.push(ReservedCheckpoint { target, units });
            self.stats.checkpoints_reserved += 1;
        }
        Ok(())
    }

    /// Lease every unit the step touches: written ones for writing, the rest for reading.
    fn lease(&mut self, rows: &[ResolvedRow]) -> Result<Vec<(GroupId, Lease)>, EngineError> {
        let mut units = BTreeSet::new();
        for r in rows {
            let req = &self.requests[&r.req];
            for (i, p) in self.layout.paged.iter().enumerate() {
                units.extend(
                    req.pages[i][..r.end.max(req.committed).div_ceil(p.block_size) as usize]
                        .iter()
                        .map(|&u| (p.group, u)),
                );
            }
            for (i, s) in self.layout.state.iter().enumerate() {
                units.extend(req.live[i].iter().chain(&req.restore[i]).map(|&u| (s.group, u)));
                units.extend(r.reserved.iter().filter_map(|c| c.units[i].map(|u| (s.group, u))));
            }
        }
        let mut leases = Vec::with_capacity(units.len());
        for (g, u) in units {
            let store = self.kv.store_mut(g);
            if store.state(u)? == UnitState::Null {
                continue;
            }
            let write = store.state(u)? == UnitState::Mutable;
            match store.lease(u, write) {
                Ok(l) => leases.push((g, l)),
                Err(e) => {
                    for (g, l) in leases {
                        self.kv.store_mut(g).end_lease(l)?;
                    }
                    return Err(e.into());
                }
            }
        }
        Ok(leases)
    }

    fn lower(&self, rows: &[ResolvedRow]) -> Result<Lowered, EngineError> {
        let lowered: Vec<LowerRow<'_>> = rows
            .iter()
            .map(|r| {
                let req = &self.requests[&r.req];
                LowerRow {
                    tokens: &req.path.tokens()[r.start as usize..r.end as usize],
                    start: r.start,
                    reuse_context: req.program.reuses().then(|| ReuseContext {
                        len: req.committed,
                        rewrite_kv: self.device.entry_policy(req.program.current().entry).rewrite_kv,
                    }),
                    sample: req.program.samples(r.end, req.path.len()),
                    sampling: &req.sampling,
                    inputs: &req.inputs,
                    pages: self
                        .layout
                        .paged
                        .iter()
                        .enumerate()
                        .map(|(i, p)| &req.pages[i][..r.end.max(req.committed).div_ceil(p.block_size) as usize])
                        .collect(),
                    checkpoints: r.reserved.iter().map(|c| (c.target.pos, c.units.as_slice())).collect(),
                    state: (0..self.layout.state.len())
                        .map(|i| {
                            let input = req.restore[i].or(if req.initialized[i] { req.live[i] } else { None });
                            let writes =
                                self.device.writes_state(req.program.current().entry, &self.layout.state[i].name);
                            (input, if writes { req.live[i] } else { None })
                        })
                        .collect(),
                }
            })
            .collect();
        let entry = self.requests[&rows[0].req].program.current().entry;
        let tokens = rows.iter().map(|r| r.end - r.start).sum();
        let pad = self.device.entry_bucket(entry, tokens, lowered.len() as u32);
        let mut step = lower(&self.layout, &lowered, pad)?;
        step.entry = entry;
        let mut packed = 0;
        for r in rows {
            if let Some(g) = &self.requests[&r.req].inputs.group {
                step.rows.push(super::lower::RowSpec { request: g.request, start: r.start, len: r.end - r.start });
            }
            self.requests[&r.req].program.transfers(r.req, r.start, r.end, packed, &mut step.transfers);
            packed += r.end - r.start;
        }
        Ok(step)
    }

    // ---------------------------------------------------------------------------------------
    // after the step

    fn commit(
        &mut self,
        rows: &[ResolvedRow],
        result: &StepResult,
        now: Tick,
        stop: &mut dyn FnMut(ReqId, u32) -> bool,
    ) -> Result<Vec<Output>, EngineError> {
        // Resolve every sampling row before extending paths, publishing cache units or calling the hook.
        let mut outputs = Vec::with_capacity(rows.len());
        for (b, r) in rows.iter().enumerate() {
            let req = &self.requests[&r.req];
            let mut out = Output { req: r.req, token: None, logprobs: None, finish: None, cached_tokens: None };
            if req.program.samples(r.end, req.path.len()) {
                out.cached_tokens = req.cached_tokens;
                match u32::try_from(result.next_ids[b]) {
                    Ok(id) if id < self.cfg.vocab_size => {
                        // the sampled token is known here: later work of this commit is not TTFT
                        if req.generated == 0 {
                            trace_instant!(self.tracer, trace::REQUEST, "request.first_token" on Track::Request(req.trace_id));
                        }
                        out.token = Some(id);
                        if let Some(k) = req.sampling.top_logprobs {
                            out.logprobs = Some(result.token_logprobs(b, k as usize)?);
                        }
                    }
                    _ => out.finish = Some(Finish::Error),
                }
            }
            outputs.push(out);
        }

        // Publish all rows' KV pages first. A checkpoint is usable only once the
        // pages leading up to its boundary are visible in the prefix index.
        for (r, out) in rows.iter().zip(&outputs) {
            let req = self.requests.get_mut(&r.req).expect("row");
            if req.restore.iter().any(Option::is_some) {
                self.kv.record_checkpoint_restore(&req.path.path(), r.start, now);
                for (s, unit) in self.layout.state.iter().zip(&mut req.restore) {
                    if let Some(u) = unit.take() {
                        self.kv.store_mut(s.group).release(u)?;
                    }
                }
            }
            if out.finish != Some(Finish::Error) {
                self.publish_pages(r, now)?;
            }
        }
        for (r, out) in rows.iter().zip(&outputs) {
            if out.finish == Some(Finish::Error) {
                continue;
            }
            let req = self.requests.get_mut(&r.req).expect("row");
            let path = req.path.path();
            for c in &r.reserved {
                let units: Vec<_> =
                    self.layout.state.iter().zip(&c.units).filter_map(|(s, &u)| u.map(|u| (s.group, u))).collect();
                for &(g, u) in &units {
                    self.kv.store_mut(g).seal(u)?;
                }
                let outcome = self.kv.publish_checkpoint(&path, c.target.pos, &units, c.target.tier, now)?;
                if outcome == CheckpointOutcome::Accepted && !req.written_checkpoints.contains(&c.target.pos) {
                    req.written_checkpoints.push(c.target.pos);
                }
            }
        }
        for (r, out) in rows.iter().zip(&mut outputs) {
            let mut req = self.requests.remove(&r.req).expect("row");
            for (i, state) in self.layout.state.iter().enumerate() {
                req.initialized[i] |= self.device.writes_state(req.program.current().entry, &state.name);
            }
            req.program.advance(r.end);
            if req.program.current().op == Op::Loop {
                req.program.release(&mut self.retained_free);
            }
            if let Some(token) = out.token {
                let spans = self.input_spans(&req.inputs, req.path.len()..req.path.len() + 1);
                req.path.extend(&[token], &spans).map_err(|e| EngineError::Request(e.to_string()))?;
                req.generated += 1;
                req.cached_tokens = None;
                if req.stop.contains(&token) || stop(r.req, token) {
                    out.finish = Some(Finish::Stop);
                } else if req.generated >= req.max_new_tokens || req.path.len() >= self.cfg.max_seq_len {
                    out.finish = Some(Finish::Length);
                }
            }
            if let Some(finish) = out.finish {
                self.release_all(&mut req)?;
                self.event(now, Event::Finished(r.req));
                self.end(&req, finish);
            } else {
                self.requests.insert(r.req, req);
            }
        }
        outputs.retain(|out| out.token.is_some() || out.finish.is_some());
        Ok(outputs)
    }

    fn publish_pages(&mut self, row: &ResolvedRow, now: Tick) -> Result<(), EngineError> {
        let req = self.requests.get_mut(&row.req).expect("row");
        if req.program.reuses() {
            return Ok(());
        }
        req.committed = row.end;
        let end = row.end.min(req.program.publish_limit);
        if row.start >= end {
            return Ok(());
        }
        let mut publish = Vec::new();
        let mut slots = Vec::new();
        for (i, p) in self.layout.paged.iter().enumerate() {
            let full = (end / p.block_size) as usize;
            for (k, &u) in req.pages[i].iter().enumerate().take(full).skip(req.sealed[i]) {
                self.kv.store_mut(p.group).seal(u)?;
                publish.push(Published { pos: (k as u32 + 1) * p.block_size, group: p.group, unit: u });
                slots.push((i, k));
            }
            req.sealed[i] = req.sealed[i].max(full);
        }
        let outcomes = self.kv.publish(&req.path.path(), &publish, now)?;
        // A page this request recomputed is already cached (it resumed before the deepest KV
        // match): switch to the cached copy. That frees the duplicate at once and keeps the
        // prefix held, so the pages before this request's later checkpoints stay in the cache.
        for ((p, (i, k)), outcome) in publish.iter().zip(slots).zip(outcomes) {
            if let PublishOutcome::Duplicate(existing) = outcome {
                self.kv.store_mut(p.group).retain(existing)?;
                self.kv.store_mut(p.group).release(p.unit)?;
                req.pages[i][k] = existing;
            }
        }
        Ok(())
    }

    /// Give back every unit a request holds.
    fn release_all(&mut self, req: &mut Request) -> Result<(), EngineError> {
        req.program.release(&mut self.retained_free);
        req.initialized.fill(false);
        let mut held = Vec::new();
        for (i, p) in self.layout.paged.iter().enumerate() {
            held.extend(req.pages[i].drain(..).filter(|u| u.0 != 0).map(|u| (p.group, u)));
            req.sealed[i] = 0;
        }
        for (i, s) in self.layout.state.iter().enumerate() {
            held.extend(req.live[i].take().into_iter().chain(req.restore[i].take()).map(|u| (s.group, u)));
        }
        self.kv.release(&held)?;
        Ok(())
    }

    fn event(&mut self, at: Tick, kind: Event) {
        self.events.push(TimedEvent { seq: self.next_event, at, kind });
        self.next_event += 1;
    }
}

/// What the scheduler sees: borrowed engine state, with per-request views and budgets computed
/// once per round.
struct EngineView<'a> {
    cfg: &'a EngineConfig,
    kv: &'a KvManager,
    layout: &'a Layout,
    reqs: &'a BTreeMap<ReqId, Request>,
    requests: Vec<ReqView>,
    budgets: Vec<GroupBudget>,
}

impl<'a> EngineView<'a> {
    fn new(cfg: &'a EngineConfig, kv: &'a KvManager, layout: &'a Layout, reqs: &'a BTreeMap<ReqId, Request>) -> Self {
        let requests = reqs
            .iter()
            .filter(|(_, r)| !r.blocked)
            .map(|(&id, r)| {
                let running = r.status == ReqStatus::Running;
                let op = r.program.current();
                ReqView {
                    entry: op.entry,
                    op: op.op,
                    end: op.end,
                    id,
                    status: r.status,
                    arrival: r.arrival,
                    priority: r.priority,
                    known_len: r.path.len(),
                    scheduled_len: if running { r.committed } else { 0 },
                    committed_len: if running { r.committed } else { 0 },
                    output_remaining: r.max_new_tokens - r.generated,
                }
            })
            .collect();
        let budgets = (0..kv.spec().groups().len())
            .map(|g| {
                let store = kv.store(g);
                GroupBudget {
                    paged: store.null_unit().is_some(),
                    total: store.capacity() - store.null_unit().is_some() as u32,
                    free: store.free_count(),
                    evictable: kv.evictable(g),
                }
            })
            .collect();
        Self { cfg, kv, layout, reqs, requests, budgets }
    }
}

impl View for EngineView<'_> {
    fn requests(&self) -> &[ReqView] {
        &self.requests
    }

    fn request(&self, id: ReqId) -> Option<&ReqView> {
        self.requests.iter().find(|r| r.id == id)
    }

    fn budgets(&self) -> &[GroupBudget] {
        &self.budgets
    }

    fn retention_fits(&self, admit: &[ReqId]) -> bool {
        let used = self
            .reqs
            .values()
            .filter(|r| r.status == ReqStatus::Running && r.program.current().op != Op::Loop)
            .map(|r| u64::from(r.program.retained))
            .sum::<u64>();
        used + admit.iter().map(|id| u64::from(self.reqs[id].program.retained)).sum::<u64>()
            <= u64::from(self.cfg.limits.max_tokens)
    }

    fn limits(&self) -> Limits {
        self.cfg.limits
    }

    fn resume(&self, id: ReqId) -> (Pos, Vec<Checkpoint>) {
        let req = &self.reqs[&id];
        if req.status == ReqStatus::Running {
            return (
                req.program.start(req.committed),
                if req.program.reuses() { vec![] } else { req.checkpoints.clone() },
            );
        }
        let recipe = self.kv.probe(&req.path.path(), req.program.resume_limit, ReplayBase::Initial);
        (recipe.len, req.placement(self.kv, &recipe))
    }

    /// New units, plus, for admissions, the cached prefix units only the cache holds now:
    /// acquiring them takes them out of the evictable budget (each counted once, however many
    /// admissions share it).
    fn demand(&self, plan: &StepPlan) -> Vec<u32> {
        let mut need = vec![0u32; self.kv.spec().groups().len()];
        let mut pinned = HashSet::new();
        let mut starts = BTreeMap::new();
        for &id in &plan.admit {
            let req = &self.reqs[&id];
            let recipe = self.kv.probe(&req.path.path(), req.program.resume_limit, ReplayBase::Initial);
            starts.insert(id, recipe.len);
            for g in &recipe.groups {
                let units: Vec<(GroupId, UnitId)> = match g {
                    GroupResume::Pages { group, pages } => pages.iter().map(|&(_, u)| (*group, u)).collect(),
                    GroupResume::Checkpoint { group, unit: Some(u) } => vec![(*group, *u)],
                    _ => Vec::new(),
                };
                for (g, u) in units {
                    let s = self.kv.store(g);
                    if s.refs(u) == Ok(1) && s.leases(u) == Ok(0) && pinned.insert((g, u)) {
                        need[g] += 1;
                    }
                }
            }
        }
        for r in &plan.rows {
            let req = &self.reqs[&r.req];
            let admitted = starts.get(&r.req);
            let start = admitted.copied().unwrap_or(req.program.start(req.committed));
            let end = start + r.num_tokens.get();
            for (i, p) in self.layout.paged.iter().enumerate() {
                let have = if admitted.is_some() { (start / p.block_size) as usize } else { req.pages[i].len() };
                need[p.group] += (end.div_ceil(p.block_size) as usize).saturating_sub(have) as u32;
            }
            for (i, s) in self.layout.state.iter().enumerate() {
                need[s.group] += (admitted.is_some() || req.live[i].is_none()) as u32;
            }
        }
        need
    }

    /// The units only this request holds become free; those it shares only with the cache
    /// become evictable.
    fn freed_by(&self, id: ReqId) -> Vec<u32> {
        let req = &self.reqs[&id];
        let mut freed = vec![0u32; self.kv.spec().groups().len()];
        let pages = self
            .layout
            .paged
            .iter()
            .enumerate()
            .flat_map(|(i, p)| req.pages[i].iter().filter(|u| u.0 != 0).map(move |&u| (p.group, u)));
        let state = self
            .layout
            .state
            .iter()
            .enumerate()
            .flat_map(|(i, s)| req.live[i].iter().chain(&req.restore[i]).map(move |&u| (s.group, u)));
        for (g, u) in pages.chain(state) {
            let s = self.kv.store(g);
            let refs = s.refs(u).expect("held");
            if s.leases(u) == Ok(0) && (refs == 1 || refs == 2 && self.kv.is_cached(g, u)) {
                freed[g] += 1;
            }
        }
        freed
    }
}

impl<D: Device> std::fmt::Debug for Engine<D> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Engine").field("requests", &self.requests.len()).field("kv", &self.kv).finish()
    }
}

#[cfg(test)]
mod tests;
