//! Scheduling: what the scheduler sees and decides (docs/design.md 7.5.2–7.5.3), and the M0
//! scheduler [`SplitScheduler`].
//!
//! The scheduler decides logically: which requests advance this step and by how many tokens,
//! whom to preempt, where to keep a checkpoint. It never sees cache units. The engine validates
//! every decision (an illegal one stops the instance), allocates, pads and lowers.
//!
//! A row advances a request from its scheduled length by `num_tokens` tokens. The engine derives
//! the start (the request's `scheduled_len`, or the resume point of an admitted request) and
//! whether the row samples (it samples iff it reaches the end of the known tokens).

use std::collections::VecDeque;
use std::num::NonZeroU32;

use openinfer_api::prefix::Pos;

use super::ReqId;
use crate::cache::manager::{CheckpointTier, Tick};

/// What happened since the last call, in order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TimedEvent {
    /// Engine-assigned, increasing: ties in `at` are broken by it.
    pub seq: u64,
    pub at: Tick,
    pub kind: Event,
}

#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Event {
    /// A new request is waiting.
    Arrived(ReqId),
    /// A request was cancelled (client gone, timeout); it will not be scheduled again.
    Cancelled(ReqId),
    /// A request finished (stop token, length limit) and left.
    Finished(ReqId),
    /// An admission did not happen (the step's units could not be allocated): the request is
    /// waiting (or preempted) again and goes back to the front of its queue. Several come in
    /// their original order.
    Requeued(ReqId),
    /// A step completed on every rank and its effects are applied.
    Completed,
    /// Periodic: time passes.
    Tick,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReqStatus {
    /// Not admitted yet.
    Waiting,
    /// Admitted: holds cache units.
    Running,
    /// Preempted: released its units, keeps its tokens, waits to be admitted again.
    Preempted,
}

/// One request as the scheduler sees it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReqView {
    pub id: ReqId,
    pub status: ReqStatus,
    pub arrival: Tick,
    pub priority: i32,
    /// Tokens known: the prompt and every accepted output token.
    pub known_len: Pos,
    /// Tokens computed or in flight (0 unless running).
    pub scheduled_len: Pos,
    /// Tokens whose computation completed (0 unless running).
    pub committed_len: Pos,
    /// Output tokens it may still produce.
    pub output_remaining: u32,
}

impl ReqView {
    /// Running with no step in flight: the engine accepts a row for it.
    pub fn idle(&self) -> bool {
        self.status == ReqStatus::Running && self.scheduled_len == self.committed_len
    }
}

/// Units of one cache group.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GroupBudget {
    /// A paged group (else a state group).
    pub paged: bool,
    /// Usable units (a paged group's null unit excluded).
    pub total: u32,
    pub free: u32,
    /// Units eviction can free right now.
    pub evictable: u32,
}

impl GroupBudget {
    pub fn available(&self) -> u32 {
        self.free + self.evictable
    }
}

/// Step limits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Limits {
    /// Most tokens in one step (`T`).
    pub max_tokens: u32,
    /// Most rows in one step (`B`).
    pub max_rows: u32,
}

/// The engine state a scheduler may read.
pub trait View {
    /// Every request the scheduler knows, in arrival order.
    fn requests(&self) -> &[ReqView];
    fn request(&self, id: ReqId) -> Option<&ReqView>;
    /// By cache group.
    fn budgets(&self) -> &[GroupBudget];
    fn limits(&self) -> Limits;
    /// Start of the next prefill row and the checkpoints selected for this admission.
    fn prefill(&self, id: ReqId) -> (Pos, Vec<Checkpoint>);
    /// Units per cache group that `plan` needs beyond what its requests already hold.
    fn demand(&self, plan: &StepPlan) -> Vec<u32>;
    /// Units per cache group that preempting running request `id` makes available (free, or
    /// evictable because only the cache still holds them).
    fn freed_by(&self, id: ReqId) -> Vec<u32>;
}

/// A state snapshot after the first `pos` prompt tokens.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Checkpoint {
    pub pos: Pos,
    pub tier: CheckpointTier,
}

/// How many state checkpoints a request may add and how far apart (docs/design.md 7.4.6; the
/// trade-offs and what to tune are in docs/state-checkpoints.md). One checkpoint is a whole
/// state unit (tens of MiB for a hybrid model), so these trade State-pool space for how deep a
/// later request can resume.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CheckpointPolicy {
    /// New checkpoints per request over its lifetime (0: none).
    pub max_per_request: u32,
    /// Tokens between any two of a request's checkpoints, including the one it resumed from.
    pub min_spacing: u32,
}

impl Default for CheckpointPolicy {
    fn default() -> Self {
        Self { max_per_request: 2, min_spacing: 256 }
    }
}

pub(super) fn place_checkpoints(
    policy: &CheckpointPolicy,
    stride: u32,
    resume: Pos,
    kv_match: Pos,
    prompt_len: Pos,
    hints: &[Pos],
    written: &[Pos],
) -> Vec<Checkpoint> {
    use CheckpointTier::{Probation, Protected};
    let candidates =
        hints.iter().copied().chain([kv_match]).map(|pos| (pos, Protected)).chain([(prompt_len - 1, Probation)]);
    let mut selected = Vec::<Checkpoint>::new();
    // Readmission can rewrite an evicted snapshot. Previously published positions still count
    // toward this request's spacing and maximum.
    let mut positions = written.to_vec();
    for (candidate, tier) in candidates {
        let pos = candidate / stride * stride;
        if pos <= resume || pos >= prompt_len || selected.iter().any(|c| c.pos == pos) {
            continue;
        }
        if !positions.contains(&pos) {
            // the checkpoint this request resumes from counts for the spacing too: a new one
            // just past it would cost a whole state unit to save a few tokens
            let too_close =
                positions.iter().chain((resume > 0).then_some(&resume)).any(|p| p.abs_diff(pos) < policy.min_spacing);
            if positions.len() >= policy.max_per_request as usize || too_close {
                continue;
            }
            positions.push(pos);
        }
        selected.push(Checkpoint { pos, tier });
        if selected.len() >= policy.max_per_request as usize {
            break;
        }
    }
    selected.sort_unstable_by_key(|c| c.pos);
    selected
}

/// One request's part of a step.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Row {
    pub req: ReqId,
    pub num_tokens: NonZeroU32,
    /// Optional writes in increasing position order, within (start, end].
    pub checkpoints: Vec<Checkpoint>,
}

/// The requests one step runs. Admitted requests must have a row.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct StepPlan {
    pub admit: Vec<ReqId>,
    pub rows: Vec<Row>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Decision {
    /// Applied first: these release their units and wait to be admitted again (recompute).
    pub preempt: Vec<ReqId>,
    pub step: Option<StepPlan>,
}

/// M0 scheduler: prefill and decode in separate steps.
///
/// - Decode step: one row of one token for every idle running request with output remaining,
///   in arrival order, at most `max_rows`. Taken when there is such a request, unless the last
///   `decode_streak` steps were all decode steps and an admissible request waits.
/// - Prefill step: admit waiting requests in order (preempted ones first, then by arrival)
///   while they fit: rows `<= max_rows`, tokens `<= max_tokens`, and `demand <= available - reserve`
///   in every group, where `reserve` is one unit per running request (including the ones admitted
///   in this step) in every paged group and 0 in state groups. A request's row runs from its
///   resume point towards `known_len`, but takes at most the tokens left in the step (so a prompt
///   longer than a step advances in chunks instead of blocking the queue). Checkpoints inside the row do not split it. The first
///   waiting request that does not fit stops admission (no skipping ahead).
/// - Continuation rows: an idle running request with `committed_len + 1 < known_len` (an
///   unfinished prompt) gets a row in the next prefill step, before any admission, cut the same
///   way.
/// - Preemption: when the decode step's demand exceeds `available` in some group, preempt
///   running requests newest first (never the oldest running one) until it fits, counting what
///   each victim gives back ([`View::freed_by`]); they go back to the front of the queue.
/// - Nothing to do: `Decision::default()`.
#[derive(Debug)]
pub struct SplitScheduler {
    decode_streak: u32,
    streak: u32,
    /// Preempted requests waiting to be readmitted, in preemption order.
    preempted: VecDeque<ReqId>,
    /// Newly arrived requests waiting to be admitted, in arrival order.
    waiting: VecDeque<ReqId>,
}

impl SplitScheduler {
    /// `decode_streak`: how many decode steps in a row before waiting requests get a chance.
    pub fn new(decode_streak: u32) -> Self {
        Self { decode_streak, streak: 0, preempted: VecDeque::new(), waiting: VecDeque::new() }
    }

    pub fn on_events(&mut self, now: Tick, events: &[TimedEvent], view: &dyn View) {
        let _ = now;
        // requeued requests go back to the front of their queue, in their original order
        let requeued = events.iter().filter_map(|e| match e.kind {
            Event::Requeued(id) => Some(id),
            _ => None,
        });
        for id in requeued.collect::<Vec<_>>().into_iter().rev() {
            match view.request(id).map(|r| r.status) {
                Some(ReqStatus::Preempted) => self.preempted.push_front(id),
                _ => self.waiting.push_front(id),
            }
        }
        for ev in events {
            match ev.kind {
                Event::Arrived(id) => self.waiting.push_back(id),
                Event::Cancelled(id) | Event::Finished(id) => {
                    self.preempted.retain(|&req| req != id);
                    self.waiting.retain(|&req| req != id);
                }
                Event::Requeued(_) => {}
                Event::Completed | Event::Tick => {}
            }
        }
    }

    /// The next step. Called when the engine can submit one.
    pub fn schedule(&mut self, now: Tick, view: &dyn View) -> Decision {
        let _ = now;
        let decode_plan = build_decode(view);
        let has_decode = !decode_plan.rows.is_empty();

        if !has_decode || self.streak >= self.decode_streak {
            let (prefill, admitted_preempted, admitted_waiting) = self.build_prefill(view);
            if !prefill.rows.is_empty() {
                self.preempted.drain(..admitted_preempted);
                self.waiting.drain(..admitted_waiting);
                self.streak = 0;
                return Decision { preempt: Vec::new(), step: Some(prefill) };
            }
        }

        if has_decode {
            return self.finalize_decode(decode_plan, view);
        }

        Decision::default()
    }

    fn build_prefill(&self, view: &dyn View) -> (StepPlan, usize, usize) {
        let limits = view.limits();
        let max_rows = limits.max_rows as usize;
        let running = view.requests().iter().filter(|r| r.status == ReqStatus::Running).count() as u32;

        let mut plan = StepPlan::default();
        let mut tokens: u32 = 0;

        for req in view.requests() {
            if plan.rows.len() >= max_rows || tokens == limits.max_tokens {
                break;
            }
            if !req.idle() || req.committed_len + 1 >= req.known_len {
                continue;
            }
            let row = cut_row(req, view, limits.max_tokens - tokens);
            let count = row.num_tokens.get();
            plan.rows.push(row);
            if fits_budget(view, &plan, 0, &[]) {
                tokens += count;
            } else {
                plan.rows.pop();
            }
        }

        let mut admitted_preempted = 0;
        let mut admitted_waiting = 0;
        let queue = self
            .preempted
            .iter()
            .copied()
            .map(|id| (id, true))
            .chain(self.waiting.iter().copied().map(|id| (id, false)));

        for (id, from_preempted) in queue {
            if plan.rows.len() >= max_rows || tokens == limits.max_tokens {
                break;
            }
            let req = view.request(id).expect("queued request missing from view");
            let row = cut_row(req, view, limits.max_tokens - tokens);
            plan.admit.push(id);
            let count = row.num_tokens.get();
            plan.rows.push(row);
            let reserve = running.saturating_add(plan.admit.len() as u32);
            if fits_budget(view, &plan, reserve, &[]) {
                tokens += count;
                if from_preempted {
                    admitted_preempted += 1;
                } else {
                    admitted_waiting += 1;
                }
            } else {
                plan.admit.pop();
                plan.rows.pop();
                break;
            }
        }

        (plan, admitted_preempted, admitted_waiting)
    }

    fn finalize_decode(&mut self, mut plan: StepPlan, view: &dyn View) -> Decision {
        let mut preempt = Vec::new();
        if !fits_budget(view, &plan, 0, &[]) {
            let running: Vec<ReqId> =
                view.requests().iter().filter(|r| r.status == ReqStatus::Running).map(|r| r.id).collect();
            // what the victims give back counts as available
            let mut credit = vec![0u32; view.budgets().len()];
            for &victim in running.iter().skip(1).rev() {
                preempt.push(victim);
                plan.rows.retain(|row| row.req != victim);
                for (c, f) in credit.iter_mut().zip(view.freed_by(victim)) {
                    *c += f;
                }
                if fits_budget(view, &plan, 0, &credit) {
                    break;
                }
            }
            self.preempted.extend(preempt.iter().copied());
        }
        let step = (!plan.rows.is_empty()).then_some(plan);
        if step.is_some() {
            self.streak = self.streak.saturating_add(1);
        }
        Decision { preempt, step }
    }
}

fn build_decode(view: &dyn View) -> StepPlan {
    let limits = view.limits();
    let cap = limits.max_rows.min(limits.max_tokens) as usize;
    let one = NonZeroU32::new(1).unwrap();
    let rows = view
        .requests()
        .iter()
        .filter(|r| r.idle() && r.committed_len + 1 == r.known_len && r.output_remaining > 0)
        .take(cap)
        .map(|r| Row { req: r.id, num_tokens: one, checkpoints: Vec::new() })
        .collect();
    StepPlan { admit: Vec::new(), rows }
}

/// Only the remaining token budget cuts a prefill row.
fn cut_row(req: &ReqView, view: &dyn View, max_tokens: u32) -> Row {
    let (start, mut checkpoints) = view.prefill(req.id);
    let count = (req.known_len - start).min(max_tokens);
    checkpoints.retain(|c| start < c.pos && c.pos <= start + count);
    Row { req: req.id, num_tokens: NonZeroU32::new(count).expect("row must have at least one token"), checkpoints }
}

/// `plan` fits every group, keeping `reserve` units free in every paged group; `credit` (by
/// group, possibly empty) is available on top of the budgets.
fn fits_budget(view: &dyn View, plan: &StepPlan, reserve: u32, credit: &[u32]) -> bool {
    let demand = view.demand(plan);
    view.budgets().iter().zip(demand).enumerate().all(|(g, (b, d))| {
        let reserve = if b.paged { reserve } else { 0 };
        let credit = credit.get(g).copied().unwrap_or(0);
        u64::from(d) + u64::from(reserve) <= u64::from(b.available()) + u64::from(credit)
    })
}

#[cfg(test)]
mod tests;
