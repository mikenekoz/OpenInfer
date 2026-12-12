//! The engine core: requests, the scheduler, the KV manager and a device, one step at a time
//! (docs/design.md 7.5).
//!
//! [`Engine::step`] runs one scheduling round: deliver events, ask the scheduler, validate the
//! decision (an illegal one is an [`EngineError::Decision`]: the caller stops the instance),
//! preempt, admit (acquire cached prefixes), allocate every unit the step needs at once (evicting
//! if needed; if it still does not fit, nothing of the step happens), lease, lower, run, then
//! commit: seal and publish whole pages and checkpoints, append sampled tokens, finish requests.
//!
//! M0 is synchronous: one step at a time, run to completion on the calling thread.

use std::collections::{BTreeMap, BTreeSet, HashSet};

use openinfer_api::cache::GroupId;
use openinfer_api::graph::Bindings;
use openinfer_api::prefix::{NamespaceKey, Pos, RequestPath};

use super::lower::{lower, Layout, LowerError, LowerRow, Lowered, PagedLayout, StateLayout};
use super::sched::{
    Decision, Event, GroupBudget, Limits, ReqStatus, ReqView, Row, SplitScheduler, StepPlan, TimedEvent, View,
};
use super::ReqId;
use crate::cache::manager::{CacheError, KvManager, Published, Tick};
use crate::cache::resume::{GroupResume, GroupRule, ReplayBase, StateRestore};
use crate::cache::{Lease, UnitId, UnitState};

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
    /// The width of the block table input of paged group `group`, if the graph has it.
    fn block_table_width(&self, group: &str) -> Option<u32>;
    /// The smallest captured decode bucket (`T == B`) with at least `rows` rows.
    fn decode_bucket(&self, rows: u32) -> Option<Bindings>;
    fn run(&mut self, step: &Lowered) -> Result<StepResult, EngineError>;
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
    /// Decode steps in a row before waiting requests get a chance.
    pub decode_streak: u32,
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
    path: RequestPath,
    max_new_tokens: u32,
    stop: Vec<u32>,
    sampling: Sampling,
    priority: i32,
    arrival: Tick,
    status: ReqStatus,
    generated: u32,
    /// First admission's prefix length (zero while waiting), taken by the first output.
    cached_tokens: Option<u32>,
    /// Tokens whose cache is computed.
    committed: Pos,
    /// Per `Layout::paged` entry: the units of pages `0, 1, ...` (the null unit for pages a
    /// windowed group no longer needs); the request holds every one but the null unit.
    pages: Vec<Vec<UnitId>>,
    /// Per `Layout::paged` entry: pages known to be sealed (prefix pages and published ones).
    sealed: Vec<usize>,
    /// Per `Layout::state` entry: the mutable unit the next step writes.
    live: Vec<Option<UnitId>>,
    /// Per `Layout::state` entry: a sealed checkpoint the next step reads (held).
    fork: Vec<Option<UnitId>>,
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
    next_event: u64,
    /// Steps in a row that neither ran the device nor preempted (see [`Engine::stalled_steps`]).
    stalled: u32,
    /// Steps sent to the device.
    device_steps: u64,
}

impl<D: Device> Engine<D> {
    pub fn new(cfg: EngineConfig, kv: KvManager, device: D) -> Result<Self, EngineError> {
        let rules = kv.rules();
        if rules.restore() == StateRestore::Replay {
            return Err(EngineError::Config("Replay restore is not supported yet".into()));
        }
        let spec = kv.spec();
        if cfg.vocab_size == 0 {
            return Err(EngineError::Config("vocab_size must be positive".into()));
        }
        let caps = device.capabilities();
        let mut layout = Layout {
            paged: Vec::new(),
            state: Vec::new(),
            sampling: caps.sampling,
            logprobs: caps.max_top_logprobs.is_some(),
        };
        for (g, rule) in rules.groups().iter().enumerate() {
            let name = spec.groups()[g].name.clone();
            match *rule {
                GroupRule::Pages { block_size, .. } => {
                    let max_blocks = device.block_table_width(&name).ok_or_else(|| {
                        EngineError::Config(format!("the graph has no block table for group {name:?}"))
                    })?;
                    if max_blocks * block_size < cfg.max_seq_len {
                        return Err(EngineError::Config(format!(
                            "group {name:?}: {max_blocks} blocks of {block_size} tokens cannot hold {} tokens",
                            cfg.max_seq_len
                        )));
                    }
                    layout.paged.push(PagedLayout { group: g, name, block_size, max_blocks });
                }
                GroupRule::Checkpoint => layout.state.push(StateLayout { group: g, name }),
                _ => {}
            }
        }
        let sched = SplitScheduler::new(cfg.decode_streak);
        Ok(Self {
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
        })
    }

    pub fn kv(&self) -> &KvManager {
        &self.kv
    }

    pub fn device(&self) -> &D {
        &self.device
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
        let len = req.prompt.len() as u64;
        if req.prompt.is_empty() || len >= self.cfg.max_seq_len as u64 || req.max_new_tokens == 0 {
            return Err(EngineError::Request(format!(
                "a prompt has 1..{} tokens and max_new_tokens is positive (got {len} tokens, {})",
                self.cfg.max_seq_len, req.max_new_tokens
            )));
        }
        req.sampling.validate(self.capabilities())?;
        let base = self.kv.rules().base_block_size();
        let mut path = RequestPath::new(self.cfg.namespace, base, self.kv.needs_block_keys());
        path.extend(&req.prompt, &[]).map_err(|e| EngineError::Request(e.to_string()))?;
        let id = self.next_req;
        self.next_req += 1;
        let (np, ns) = (self.layout.paged.len(), self.layout.state.len());
        self.requests.insert(
            id,
            Request {
                path,
                max_new_tokens: req.max_new_tokens,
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
                fork: vec![None; ns],
            },
        );
        self.event(now, Event::Arrived(id));
        Ok(id)
    }

    /// Drop a request: it releases its units and is never scheduled again.
    pub fn cancel(&mut self, id: ReqId, now: Tick) -> Result<Output, EngineError> {
        let mut req = self.requests.remove(&id).ok_or(EngineError::NoRequest(id))?;
        self.release_all(&mut req)?;
        self.event(now, Event::Cancelled(id));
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
        let events = std::mem::take(&mut self.events);
        let view = EngineView::new(&self.cfg, &self.kv, &self.layout, &self.requests);
        self.sched.on_events(now, &events, &view);
        let decision = self.sched.schedule(now, &view);
        let preempted = !decision.preempt.is_empty();
        let steps = self.device_steps;
        let outputs = self.apply(decision, now, stop)?;
        // an idle engine is not stalled: polling it must not count against the next request
        let progressed = self.requests.is_empty() || preempted || self.device_steps != steps;
        self.stalled = if progressed { 0 } else { self.stalled.saturating_add(1) };
        Ok(outputs)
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
            req.committed = 0;
            self.requests.insert(id, req);
        }
        let Some(plan) = d.step else { return Ok(Vec::new()) };
        self.check_plan(&plan)?;

        // admit: hold the cached prefixes first, so the evictions below cannot take them
        let mut admitted = Vec::new();
        for &id in &plan.admit {
            let was = self.requests[&id].status;
            if let Err(e) = self.admit(id, now) {
                self.unadmit(&admitted)?;
                return Err(e);
            }
            admitted.push((id, was));
        }
        // every row's start is known now
        let rows = self.resolve(&plan)?;

        // allocate everything the step needs, or nothing
        let need = self.need(&rows);
        for (g, &n) in need.iter().enumerate() {
            let free = self.kv.store(g).free_count();
            if n > free {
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
            if was == ReqStatus::Waiting {
                let req = self.requests.get_mut(&id).expect("admitted");
                req.cached_tokens = Some(req.committed);
            }
        }

        let leases = self.lease(&rows)?;
        let lowered = self.lower(&rows)?;
        self.device_steps += 1;
        let result = self.device.run(&lowered);
        for (g, lease) in leases {
            self.kv.store_mut(g).end_lease(lease)?;
        }
        let result = result?;
        result.check_shape(lowered.bindings.b.expect("lowered batch") as usize)?;
        let outputs = self.commit(&rows, &result, now, stop)?;
        self.event(now, Event::Completed);
        Ok(outputs)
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
            if !rows.insert(r.req) {
                return bad(format!("two rows for request {}", r.req));
            }
            if req.status != ReqStatus::Running && !plan.admit.contains(&r.req) {
                return bad(format!("a row for request {}, which is {:?} and not admitted", r.req, req.status));
            }
            if r.checkpoint_at_end && (self.layout.state.is_empty() || self.kv.rules().checkpoint_stride().is_none()) {
                return bad(format!("request {}: a checkpoint, but this model keeps none", r.req));
            }
        }
        Ok(())
    }

    /// Rows with their starts, checked against the requests (after admission).
    fn resolve(&self, plan: &StepPlan) -> Result<Vec<(Row, Pos)>, EngineError> {
        let stride = self.kv.rules().checkpoint_stride();
        plan.rows
            .iter()
            .map(|r| {
                let req = &self.requests[&r.req];
                let (start, end) = (req.committed, req.committed + r.num_tokens.get());
                if end > req.path.len() {
                    return Err(EngineError::Decision(format!(
                        "request {}: {} tokens from {start} pass its {} known tokens",
                        r.req,
                        r.num_tokens,
                        req.path.len()
                    )));
                }
                if r.checkpoint_at_end && !stride.is_some_and(|s| end.is_multiple_of(s)) {
                    return Err(EngineError::Decision(format!(
                        "request {}: a checkpoint at {end}, not a multiple of the stride {stride:?}",
                        r.req
                    )));
                }
                Ok((*r, start))
            })
            .collect()
    }

    fn admit(&mut self, id: ReqId, now: Tick) -> Result<(), EngineError> {
        let req = self.requests.get(&id).expect("checked");
        let cap = req.path.len() - 1;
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
                    req.fork[i] = *unit;
                }
                GroupResume::Replay { .. } => unreachable!("Replay is rejected at construction"),
            }
        }
        req.committed = plan.recipe.len;
        req.status = ReqStatus::Running;
        Ok(())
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
    fn need(&self, rows: &[(Row, Pos)]) -> Vec<u32> {
        let mut need = vec![0u32; self.kv.spec().groups().len()];
        for (r, start) in rows {
            let req = &self.requests[&r.req];
            let end = start + r.num_tokens.get();
            for (i, p) in self.layout.paged.iter().enumerate() {
                need[p.group] += (end.div_ceil(p.block_size) as usize).saturating_sub(req.pages[i].len()) as u32;
            }
            for (i, s) in self.layout.state.iter().enumerate() {
                need[s.group] += req.live[i].is_none() as u32;
            }
        }
        need
    }

    fn allocate(&mut self, rows: &[(Row, Pos)]) -> Result<(), EngineError> {
        for (r, start) in rows {
            let end = start + r.num_tokens.get();
            for i in 0..self.layout.paged.len() {
                let (g, bs) = (self.layout.paged[i].group, self.layout.paged[i].block_size);
                while self.requests[&r.req].pages[i].len() < end.div_ceil(bs) as usize {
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

    /// Lease every unit the step touches: written ones for writing, the rest for reading.
    fn lease(&mut self, rows: &[(Row, Pos)]) -> Result<Vec<(GroupId, Lease)>, EngineError> {
        let mut units = BTreeSet::new();
        for (r, start) in rows {
            let req = &self.requests[&r.req];
            let end = start + r.num_tokens.get();
            for (i, p) in self.layout.paged.iter().enumerate() {
                units.extend(req.pages[i][..end.div_ceil(p.block_size) as usize].iter().map(|&u| (p.group, u)));
            }
            for (i, s) in self.layout.state.iter().enumerate() {
                units.extend(req.live[i].iter().chain(&req.fork[i]).map(|&u| (s.group, u)));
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

    fn lower(&self, rows: &[(Row, Pos)]) -> Result<Lowered, EngineError> {
        let lowered: Vec<LowerRow<'_>> = rows
            .iter()
            .map(|(r, start)| {
                let req = &self.requests[&r.req];
                let end = start + r.num_tokens.get();
                LowerRow {
                    tokens: &req.path.tokens()[*start as usize..end as usize],
                    start: *start,
                    sample: end == req.path.len(),
                    sampling: &req.sampling,
                    pages: self
                        .layout
                        .paged
                        .iter()
                        .enumerate()
                        .map(|(i, p)| &req.pages[i][..end.div_ceil(p.block_size) as usize])
                        .collect(),
                    state: (0..self.layout.state.len())
                        .map(|i| {
                            let input = req.fork[i].or(if *start > 0 { req.live[i] } else { None });
                            (input, req.live[i])
                        })
                        .collect(),
                }
            })
            .collect();
        let decode = lowered.iter().all(|r| r.tokens.len() == 1);
        let pad = if decode { self.device.decode_bucket(lowered.len() as u32) } else { None };
        Ok(lower(&self.layout, &lowered, pad)?)
    }

    // ---------------------------------------------------------------------------------------
    // after the step

    fn commit(
        &mut self,
        rows: &[(Row, Pos)],
        result: &StepResult,
        now: Tick,
        stop: &mut dyn FnMut(ReqId, u32) -> bool,
    ) -> Result<Vec<Output>, EngineError> {
        // Resolve every sampling row before extending paths, publishing cache units or calling the hook.
        let mut outputs = Vec::with_capacity(rows.len());
        for (b, (r, start)) in rows.iter().enumerate() {
            let req = &self.requests[&r.req];
            let mut out = Output { req: r.req, token: None, logprobs: None, finish: None, cached_tokens: None };
            if start + r.num_tokens.get() == req.path.len() {
                out.cached_tokens = req.cached_tokens;
                match u32::try_from(result.next_ids[b]) {
                    Ok(id) if id < self.cfg.vocab_size => {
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

        for ((r, start), out) in rows.iter().zip(&mut outputs) {
            let mut req = self.requests.remove(&r.req).expect("row");
            if out.finish != Some(Finish::Error) {
                self.commit_cache(&mut req, r, start + r.num_tokens.get(), now)?;
            }
            if let Some(token) = out.token {
                req.path.extend(&[token], &[]).map_err(|e| EngineError::Request(e.to_string()))?;
                req.generated += 1;
                req.cached_tokens = None;
                if req.stop.contains(&token) || stop(r.req, token) {
                    out.finish = Some(Finish::Stop);
                } else if req.generated >= req.max_new_tokens || req.path.len() >= self.cfg.max_seq_len {
                    out.finish = Some(Finish::Length);
                }
            }
            if out.finish.is_some() {
                self.release_all(&mut req)?;
                self.event(now, Event::Finished(r.req));
            } else {
                self.requests.insert(r.req, req);
            }
        }
        outputs.retain(|out| out.token.is_some() || out.finish.is_some());
        Ok(outputs)
    }

    fn commit_cache(&mut self, req: &mut Request, r: &Row, end: Pos, now: Tick) -> Result<(), EngineError> {
        req.committed = end;
        let mut publish = Vec::new();
        // whole pages are final: seal and publish them
        for (i, p) in self.layout.paged.iter().enumerate() {
            let full = (end / p.block_size) as usize;
            for (k, &u) in req.pages[i].iter().enumerate().take(full).skip(req.sealed[i]) {
                self.kv.store_mut(p.group).seal(u)?;
                publish.push(Published { pos: (k as u32 + 1) * p.block_size, group: p.group, unit: u });
            }
            req.sealed[i] = req.sealed[i].max(full);
        }
        for i in 0..self.layout.state.len() {
            let g = self.layout.state[i].group;
            // the checkpoint this step forked from is read: the cache keeps its own reference
            if let Some(u) = req.fork[i].take() {
                self.kv.release(&[(g, u)])?;
            }
            // keep the live state as a checkpoint only if the next step can have a fresh unit
            // now: a running request never waits for a unit because of a checkpoint
            if r.checkpoint_at_end {
                if let Some(fresh) = self.alloc_now(g)? {
                    let u = req.live[i].replace(fresh).expect("allocated");
                    self.kv.store_mut(g).seal(u)?;
                    publish.push(Published { pos: end, group: g, unit: u });
                    req.fork[i] = Some(u);
                }
            }
        }
        self.kv.publish(&req.path.path(), &publish, now)?;
        Ok(())
    }

    /// A unit of `group`, evicting one if none is free; `None` if none can be had.
    fn alloc_now(&mut self, group: GroupId) -> Result<Option<UnitId>, EngineError> {
        if self.kv.store(group).free_count() == 0 {
            self.kv.evict(group, 1)?;
        }
        if self.kv.store(group).free_count() == 0 {
            return Ok(None);
        }
        Ok(Some(self.kv.store_mut(group).alloc()?))
    }

    /// Give back every unit a request holds.
    fn release_all(&mut self, req: &mut Request) -> Result<(), EngineError> {
        let mut held = Vec::new();
        for (i, p) in self.layout.paged.iter().enumerate() {
            held.extend(req.pages[i].drain(..).filter(|u| u.0 != 0).map(|u| (p.group, u)));
            req.sealed[i] = 0;
        }
        for (i, s) in self.layout.state.iter().enumerate() {
            held.extend(req.live[i].take().into_iter().chain(req.fork[i].take()).map(|u| (s.group, u)));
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
            .map(|(&id, r)| {
                let running = r.status == ReqStatus::Running;
                ReqView {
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

    fn limits(&self) -> Limits {
        self.cfg.limits
    }

    fn checkpoint_stride(&self) -> Option<u32> {
        self.kv.rules().checkpoint_stride()
    }

    fn resume_len(&self, id: ReqId) -> Pos {
        let req = &self.reqs[&id];
        self.kv.probe(&req.path.path(), req.path.len() - 1, ReplayBase::Initial).len
    }

    /// New units, plus, for admissions, the cached prefix units only the cache holds now:
    /// acquiring them takes them out of the evictable budget (each counted once, however many
    /// admissions share it).
    fn demand(&self, plan: &StepPlan) -> Vec<u32> {
        let mut need = vec![0u32; self.kv.spec().groups().len()];
        let mut pinned = HashSet::new();
        for &id in &plan.admit {
            let req = &self.reqs[&id];
            let recipe = self.kv.probe(&req.path.path(), req.path.len() - 1, ReplayBase::Initial);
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
            let admitted = plan.admit.contains(&r.req);
            let start = if admitted { self.resume_len(r.req) } else { req.committed };
            let end = start + r.num_tokens.get();
            for (i, p) in self.layout.paged.iter().enumerate() {
                let have = if admitted { (start / p.block_size) as usize } else { req.pages[i].len() };
                need[p.group] += (end.div_ceil(p.block_size) as usize).saturating_sub(have) as u32;
            }
            for (i, s) in self.layout.state.iter().enumerate() {
                need[s.group] += (admitted || req.live[i].is_none()) as u32;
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
            .flat_map(|(i, s)| req.live[i].iter().chain(&req.fork[i]).map(move |&u| (s.group, u)));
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
