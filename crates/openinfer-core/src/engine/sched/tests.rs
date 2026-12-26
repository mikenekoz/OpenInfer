//! Unit tests for `SplitScheduler`.

use std::collections::BTreeMap;
use std::num::NonZeroU32;

use super::*;

type DemandFn = Box<dyn Fn(&FakeView, &StepPlan) -> Vec<u32>>;

struct FakeView {
    requests: Vec<ReqView>,
    budgets: Vec<GroupBudget>,
    limits: Limits,
    stride: Option<u32>,
    resume_lens: BTreeMap<ReqId, Pos>,
    demand_fn: DemandFn,
    /// What preempting a request gives back, by group (nothing if absent).
    freed: BTreeMap<ReqId, Vec<u32>>,
}

impl FakeView {
    fn new(requests: Vec<ReqView>, budgets: Vec<GroupBudget>, limits: Limits) -> Self {
        Self {
            requests,
            budgets,
            limits,
            stride: None,
            resume_lens: BTreeMap::new(),
            demand_fn: Box::new(default_demand),
            freed: BTreeMap::new(),
        }
    }

    fn with_stride(mut self, stride: u32) -> Self {
        self.stride = Some(stride);
        self
    }

    fn with_resume(mut self, id: ReqId, pos: Pos) -> Self {
        self.resume_lens.insert(id, pos);
        self
    }

    fn with_demand<F>(mut self, f: F) -> Self
    where
        F: Fn(&FakeView, &StepPlan) -> Vec<u32> + 'static,
    {
        self.demand_fn = Box::new(f);
        self
    }
}

impl View for FakeView {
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
        self.limits
    }

    fn resume(&self, id: ReqId) -> (Pos, Vec<Checkpoint>) {
        let req = self.request(id).unwrap();
        let resume = self.resume_lens.get(&id).copied().unwrap_or(0);
        let start = if req.idle() { req.committed_len } else { resume };
        (
            start,
            self.stride.map_or_else(Vec::new, |s| {
                place_checkpoints(&CheckpointPolicy::default(), s, resume, 0, req.known_len, &[], &[])
            }),
        )
    }

    fn demand(&self, plan: &StepPlan) -> Vec<u32> {
        (self.demand_fn)(self, plan)
    }

    fn freed_by(&self, id: ReqId) -> Vec<u32> {
        self.freed.get(&id).cloned().unwrap_or_else(|| vec![0; self.budgets.len()])
    }
}

fn pages(tokens: u32) -> u32 {
    tokens.div_ceil(16)
}

fn default_demand(view: &FakeView, plan: &StepPlan) -> Vec<u32> {
    let mut paged = 0;
    for row in &plan.rows {
        let start = if plan.admit.contains(&row.req) {
            view.resume(row.req).0
        } else {
            view.request(row.req).expect("row request exists").committed_len
        };
        paged += pages(start + row.num_tokens.get()) - pages(start);
    }
    let state = plan.admit.len() as u32;
    match view.budgets.len() {
        0 => Vec::new(),
        1 => vec![paged],
        _ => vec![paged, state],
    }
}

fn row(req: ReqId, num_tokens: u32) -> Row {
    Row { req, num_tokens: NonZeroU32::new(num_tokens).unwrap(), checkpoints: Vec::new() }
}

fn waiting_req(id: ReqId, known_len: Pos) -> ReqView {
    ReqView {
        entry: 0,
        op: Op::Scan,
        end: known_len,
        id,
        status: ReqStatus::Waiting,
        arrival: id,
        priority: 0,
        known_len,
        scheduled_len: 0,
        committed_len: 0,
        output_remaining: 8,
    }
}

fn running_req(id: ReqId, known_len: Pos, committed_len: Pos, output_remaining: u32) -> ReqView {
    ReqView {
        entry: 0,
        op: if known_len == committed_len + 1 { Op::Loop } else { Op::Scan },
        end: known_len,
        id,
        status: ReqStatus::Running,
        arrival: id,
        priority: 0,
        known_len,
        scheduled_len: committed_len,
        committed_len,
        output_remaining,
    }
}

fn inflight_req(id: ReqId, known_len: Pos, scheduled_len: Pos, committed_len: Pos) -> ReqView {
    ReqView {
        entry: 0,
        op: Op::Scan,
        end: known_len,
        id,
        status: ReqStatus::Running,
        arrival: id,
        priority: 0,
        known_len,
        scheduled_len,
        committed_len,
        output_remaining: 8,
    }
}

fn preempted_req(id: ReqId, known_len: Pos) -> ReqView {
    ReqView {
        entry: 0,
        op: Op::Scan,
        end: known_len,
        id,
        status: ReqStatus::Preempted,
        arrival: id,
        priority: 0,
        known_len,
        scheduled_len: 0,
        committed_len: 0,
        output_remaining: 8,
    }
}

/// Group 0 in these tests is paged, group 1 (when present) a state group.
fn budget(free: u32, evictable: u32) -> GroupBudget {
    GroupBudget { paged: true, total: free + evictable, free, evictable }
}

fn state_budget(free: u32) -> GroupBudget {
    GroupBudget { paged: false, total: free, free, evictable: 0 }
}

fn arrived(seq: u64, id: ReqId) -> TimedEvent {
    TimedEvent { seq, at: seq, kind: Event::Arrived(id) }
}

fn cancelled(seq: u64, id: ReqId) -> TimedEvent {
    TimedEvent { seq, at: seq, kind: Event::Cancelled(id) }
}

fn finished(seq: u64, id: ReqId) -> TimedEvent {
    TimedEvent { seq, at: seq, kind: Event::Finished(id) }
}

#[test]
fn empty_decision_when_idle() {
    let mut sched = SplitScheduler::new(4);
    let limits = Limits { max_tokens: 64, max_rows: 4 };

    let empty = FakeView::new(vec![], vec![budget(16, 0)], limits);
    assert_eq!(sched.schedule(0, &empty), Decision::default());

    let inflight = FakeView::new(vec![inflight_req(1, 17, 17, 16)], vec![budget(16, 0)], limits);
    assert_eq!(sched.schedule(1, &inflight), Decision::default());

    let done_output = FakeView::new(vec![running_req(2, 17, 16, 0)], vec![budget(16, 0)], limits);
    assert_eq!(sched.schedule(2, &done_output), Decision::default());
}

#[test]
fn admit_in_order_limited_by_max_rows() {
    let mut sched = SplitScheduler::new(4);
    let limits = Limits { max_tokens: 100, max_rows: 2 };
    let mut view = FakeView::new(
        vec![waiting_req(1, 10), waiting_req(2, 12), waiting_req(3, 8)],
        vec![budget(100, 0), state_budget(100)],
        limits,
    );

    sched.on_events(0, &[arrived(1, 1), arrived(2, 2), arrived(3, 3)], &view);
    assert_eq!(
        sched.schedule(0, &view),
        Decision {
            preempt: vec![],
            step: Some(StepPlan { entry: 0, admit: vec![1, 2], rows: vec![row(1, 10), row(2, 12)] })
        }
    );

    view.requests[0] = inflight_req(1, 10, 10, 0);
    view.requests[1] = inflight_req(2, 12, 12, 0);
    assert_eq!(
        sched.schedule(1, &view),
        Decision { preempt: vec![], step: Some(StepPlan { entry: 0, admit: vec![3], rows: vec![row(3, 8)] }) }
    );
}

#[test]
fn admit_limited_by_max_tokens_no_skipping() {
    let mut sched = SplitScheduler::new(4);
    let mut view = FakeView::new(
        vec![waiting_req(1, 20), waiting_req(2, 50), waiting_req(3, 10)],
        vec![budget(100, 0)],
        Limits { max_tokens: 40, max_rows: 4 },
    );

    sched.on_events(0, &[arrived(1, 1), arrived(2, 2), arrived(3, 3)], &view);
    // request 2 gets the 20 tokens left in the step; request 3 waits behind it
    assert_eq!(
        sched.schedule(0, &view),
        Decision {
            preempt: vec![],
            step: Some(StepPlan { entry: 0, admit: vec![1, 2], rows: vec![row(1, 20), row(2, 20)] })
        }
    );

    view.requests[0] = inflight_req(1, 20, 20, 0);
    view.requests[1] = running_req(2, 50, 20, 8);
    view.limits.max_tokens = 60;
    assert_eq!(
        sched.schedule(1, &view),
        Decision {
            preempt: vec![],
            step: Some(StepPlan { entry: 0, admit: vec![3], rows: vec![row(2, 30), row(3, 10)] })
        }
    );
}

#[test]
fn admit_limited_by_budget_and_reserve_no_skipping() {
    let mut sched = SplitScheduler::new(4);
    let limits = Limits { max_tokens: 200, max_rows: 4 };
    let view = FakeView::new(
        vec![inflight_req(1, 17, 17, 16), waiting_req(2, 48), waiting_req(3, 16)],
        vec![budget(3, 2)],
        limits,
    );

    sched.on_events(0, &[arrived(1, 2), arrived(2, 3)], &view);
    // Available is 5; running(1) + admit(1) reserves 2, so req 2 (demand 3) fits, req 3 does not.
    assert_eq!(
        sched.schedule(0, &view),
        Decision { preempt: vec![], step: Some(StepPlan { entry: 0, admit: vec![2], rows: vec![row(2, 48)] }) }
    );

    // First waiting request fails budget: must not skip ahead to smaller request 2.
    let mut sched2 = SplitScheduler::new(4);
    let mut view2 = FakeView::new(vec![waiting_req(1, 48), waiting_req(2, 16)], vec![budget(3, 0)], limits);
    sched2.on_events(0, &[arrived(1, 1), arrived(2, 2)], &view2);
    assert_eq!(sched2.schedule(0, &view2), Decision::default());

    view2.budgets[0] = budget(4, 0);
    assert_eq!(
        sched2.schedule(1, &view2),
        Decision { preempt: vec![], step: Some(StepPlan { entry: 0, admit: vec![1], rows: vec![row(1, 48)] }) }
    );
}

#[test]
fn decode_step_for_idle_running_requests() {
    let mut sched = SplitScheduler::new(4);
    let view = FakeView::new(
        vec![
            running_req(1, 17, 16, 5),
            inflight_req(2, 17, 17, 16),
            running_req(3, 21, 20, 0),
            running_req(4, 30, 16, 5),
            running_req(5, 11, 10, 2),
            running_req(6, 9, 8, 3),
        ],
        vec![budget(100, 0)],
        Limits { max_tokens: 64, max_rows: 2 },
    );

    assert_eq!(
        sched.schedule(0, &view),
        Decision {
            preempt: vec![],
            step: Some(StepPlan { entry: 0, admit: vec![], rows: vec![row(1, 1), row(5, 1)] })
        }
    );
}

#[test]
fn loop_streak_yields_to_waiting_requests() {
    let mut sched = SplitScheduler::new(2);
    let mut view = FakeView::new(
        vec![running_req(1, 11, 10, 5), waiting_req(2, 16)],
        vec![budget(100, 0)],
        Limits { max_tokens: 64, max_rows: 4 },
    );
    sched.on_events(0, &[arrived(1, 2)], &view);

    let decode_one =
        Decision { preempt: vec![], step: Some(StepPlan { entry: 0, admit: vec![], rows: vec![row(1, 1)] }) };
    assert_eq!(sched.schedule(0, &view), decode_one);
    assert_eq!(sched.schedule(1, &view), decode_one);
    assert_eq!(
        sched.schedule(2, &view),
        Decision { preempt: vec![], step: Some(StepPlan { entry: 0, admit: vec![2], rows: vec![row(2, 16)] }) }
    );

    // Streak reset to 0; when waiting request 3 cannot fit, decode still runs past the streak limit.
    view.requests[1] = running_req(2, 17, 16, 5);
    view.requests.push(waiting_req(3, 64));
    view.budgets[0] = budget(2, 0);
    sched.on_events(3, &[arrived(2, 3)], &view);

    let decode_two = Decision {
        preempt: vec![],
        step: Some(StepPlan { entry: 0, admit: vec![], rows: vec![row(1, 1), row(2, 1)] }),
    };
    assert_eq!(sched.schedule(3, &view), decode_two);
    assert_eq!(sched.schedule(4, &view), decode_two);
    assert_eq!(sched.schedule(5, &view), decode_two);

    view.budgets[0] = budget(20, 0);
    assert_eq!(
        sched.schedule(6, &view),
        Decision { preempt: vec![], step: Some(StepPlan { entry: 0, admit: vec![3], rows: vec![row(3, 64)] }) }
    );
    assert_eq!(sched.schedule(7, &view), decode_two);
}

#[test]
fn grid_positions_do_not_split_rows() {
    let limits = Limits { max_tokens: 40, max_rows: 4 };
    let mut view =
        FakeView::new(vec![waiting_req(1, 40), waiting_req(2, 32)], vec![budget(100, 0)], limits).with_stride(16);
    let mut sched = SplitScheduler::new(4);
    sched.on_events(0, &[arrived(1, 1), arrived(2, 2)], &view);
    let tail = |pos| Checkpoint { pos, tier: CheckpointTier::Probation };
    assert_eq!(sched.schedule(0, &view).step.unwrap().rows, vec![Row { checkpoints: vec![tail(32)], ..row(1, 40) }]);
    view.requests.remove(0);
    assert_eq!(sched.schedule(1, &view).step.unwrap().rows, vec![Row { checkpoints: vec![tail(16)], ..row(2, 32) }]);
}

#[test]
fn preemption_newest_first_spares_oldest_and_readmits_first() {
    let mut sched = SplitScheduler::new(4);
    let limits = Limits { max_tokens: 64, max_rows: 4 };
    let mut view = FakeView::new(
        vec![running_req(1, 17, 16, 5), running_req(2, 17, 16, 5), running_req(3, 17, 16, 5), waiting_req(4, 16)],
        vec![budget(1, 0)],
        limits,
    );
    sched.on_events(0, &[arrived(1, 4)], &view);

    assert_eq!(
        sched.schedule(0, &view),
        Decision { preempt: vec![3, 2], step: Some(StepPlan { entry: 0, admit: vec![], rows: vec![row(1, 1)] }) }
    );

    // Preempted requests are readmitted in preemption order (3, then 2) before waiting req 4.
    sched.on_events(1, &[finished(2, 1)], &view);
    view = FakeView::new(
        vec![preempted_req(2, 17), preempted_req(3, 17), waiting_req(4, 16)],
        vec![budget(100, 0)],
        Limits { max_tokens: 64, max_rows: 2 },
    )
    .with_resume(3, 16);

    assert_eq!(
        sched.schedule(1, &view),
        Decision {
            preempt: vec![],
            step: Some(StepPlan { entry: 0, admit: vec![3, 2], rows: vec![row(3, 1), row(2, 17)] })
        }
    );

    view.requests[0] = inflight_req(2, 17, 17, 0);
    view.requests[1] = inflight_req(3, 17, 17, 16);
    assert_eq!(
        sched.schedule(2, &view),
        Decision { preempt: vec![], step: Some(StepPlan { entry: 0, admit: vec![4], rows: vec![row(4, 16)] }) }
    );

    // Even if demand exceeds available in a secondary group, the oldest running request is spared.
    let mut sched_zero = SplitScheduler::new(4);
    let view_zero = FakeView::new(
        vec![running_req(1, 17, 16, 5), running_req(2, 17, 16, 5)],
        vec![budget(10, 0), state_budget(0)],
        limits,
    )
    .with_demand(|_, plan| vec![0, plan.rows.len() as u32]);

    assert_eq!(
        sched_zero.schedule(0, &view_zero),
        Decision { preempt: vec![2], step: Some(StepPlan { entry: 0, admit: vec![], rows: vec![row(1, 1)] }) }
    );
}

#[test]
fn cancelled_requests_never_scheduled() {
    let mut sched = SplitScheduler::new(4);
    let limits = Limits { max_tokens: 64, max_rows: 4 };
    let mut view = FakeView::new(vec![waiting_req(1, 16), waiting_req(2, 16)], vec![budget(100, 0)], limits);
    sched.on_events(0, &[arrived(1, 1), arrived(2, 2), cancelled(3, 1)], &view);
    view.requests.retain(|r| r.id != 1);

    assert_eq!(
        sched.schedule(0, &view),
        Decision { preempt: vec![], step: Some(StepPlan { entry: 0, admit: vec![2], rows: vec![row(2, 16)] }) }
    );

    // Cancelled preempted request is removed from the front queue and never readmitted.
    let mut sched2 = SplitScheduler::new(4);
    let mut view2 = FakeView::new(
        vec![running_req(1, 17, 16, 5), running_req(2, 17, 16, 5), waiting_req(3, 16)],
        vec![budget(1, 0)],
        limits,
    );
    sched2.on_events(0, &[arrived(1, 3)], &view2);
    assert_eq!(sched2.schedule(0, &view2).preempt, vec![2]);

    sched2.on_events(1, &[cancelled(2, 2), finished(3, 1)], &view2);
    view2.requests = vec![waiting_req(3, 16)];
    view2.budgets[0] = budget(100, 0);
    assert_eq!(
        sched2.schedule(1, &view2),
        Decision { preempt: vec![], step: Some(StepPlan { entry: 0, admit: vec![3], rows: vec![row(3, 16)] }) }
    );
}

#[test]
fn preemption_stops_once_the_victims_free_enough() {
    // four requests decoding into a full pool; only the oldest needs a new page; the newest holds 10
    let reqs = (0..4u32).map(|i| running_req(i as ReqId, 17 + i, 16 + i, 8)).collect();
    let limits = Limits { max_tokens: 64, max_rows: 8 };
    let mut view = FakeView::new(reqs, vec![budget(0, 0)], limits)
        .with_demand(|_, plan| vec![plan.rows.iter().any(|r| r.req == 0) as u32]);
    view.freed.insert(3, vec![10]);
    view.freed.insert(2, vec![10]);
    let d = SplitScheduler::new(4).schedule(0, &view);
    assert_eq!(d.preempt, vec![3], "preempting the newest one is enough");
    assert_eq!(d.step.unwrap().rows.iter().map(|r| r.req).collect::<Vec<_>>(), vec![0, 1, 2]);
}

#[test]
fn rows_never_exceed_the_token_limit() {
    // a 1000-token prompt with a 512-token step: it advances in chunks instead of blocking the queue
    let limits = Limits { max_tokens: 512, max_rows: 8 };
    let unlimited = |_: &FakeView, _: &StepPlan| vec![0];
    let mut sched = SplitScheduler::new(4);
    let view = FakeView::new(vec![waiting_req(0, 1000), waiting_req(1, 20)], vec![budget(100, 0)], limits)
        .with_demand(unlimited);
    sched.on_events(0, &[arrived(0, 0), arrived(1, 1)], &view);
    let step = sched.schedule(0, &view).step.unwrap();
    assert_eq!(step.admit, vec![0]);
    assert_eq!(step.rows, vec![row(0, 512)]);

    // the rest follows as a continuation row; the waiting request gets the 24 tokens left over
    let view = FakeView::new(vec![running_req(0, 1000, 512, 8), waiting_req(1, 20)], vec![budget(100, 0)], limits)
        .with_demand(unlimited);
    let step = sched.schedule(1, &view).step.unwrap();
    assert_eq!(step.rows, vec![row(0, 488), row(1, 20)]);

    let view =
        FakeView::new(vec![waiting_req(0, 1000)], vec![budget(100, 0)], limits).with_demand(unlimited).with_stride(96);
    let mut sched = SplitScheduler::new(4);
    sched.on_events(0, &[arrived(0, 0)], &view);
    assert_eq!(sched.schedule(0, &view).step.unwrap().rows, vec![row(0, 512)]);
    let view = FakeView::new(vec![running_req(0, 1000, 512, 8)], vec![budget(100, 0)], limits)
        .with_demand(unlimited)
        .with_stride(96);
    assert_eq!(
        sched.schedule(1, &view).step.unwrap().rows,
        vec![Row { checkpoints: vec![Checkpoint { pos: 960, tier: CheckpointTier::Probation }], ..row(0, 488) }]
    );
}

#[test]
fn checkpoint_placement_spaces_from_the_resume_point() {
    let at = |v: Vec<Checkpoint>| v.into_iter().map(|c| c.pos).collect::<Vec<_>>();
    let d = CheckpointPolicy::default();
    // a cold 544-token prompt with its system prompt ending at 508: the hint, not also the tail
    assert_eq!(at(place_checkpoints(&d, 64, 0, 0, 544, &[508], &[])), vec![448]);
    // a sibling resuming at 448 does not add its own tail 64 tokens later
    assert_eq!(at(place_checkpoints(&d, 64, 448, 511, 528, &[508], &[])), Vec::<u32>::new());
    // the next turn resuming at 448 keeps the tail 256 tokens on
    assert_eq!(at(place_checkpoints(&d, 64, 448, 448, 730, &[508, 676], &[])), vec![704]);
    // a fork point deeper than the resume point
    assert_eq!(at(place_checkpoints(&d, 64, 0, 700, 1000, &[], &[])), vec![640, 960]);
}

#[test]
fn checkpoint_policy_limits_are_configurable() {
    let at = |v: Vec<Checkpoint>| v.into_iter().map(|c| c.pos).collect::<Vec<_>>();
    let place = |policy: CheckpointPolicy, resume, prompt, hints: &[u32]| {
        at(place_checkpoints(&policy, 64, resume, 0, prompt, hints, &[]))
    };
    // closer spacing: a sibling resuming at 448 keeps its tail at 512
    let close = CheckpointPolicy { per_request: 2, spacing: 64 };
    assert_eq!(place(close, 448, 528, &[508]), vec![512]);
    // more per request: a long prompt keeps every hint
    let many = CheckpointPolicy { per_request: 4, spacing: 256 };
    assert_eq!(place(many, 0, 2000, &[300, 700, 1100]), vec![256, 640, 1088, 1984]);
    // none: nothing is placed
    let none = CheckpointPolicy { per_request: 0, spacing: 256 };
    assert_eq!(place(none, 0, 2000, &[300]), Vec::<u32>::new());
}

#[test]
fn different_loop_entries_take_turns() {
    let mut sched = SplitScheduler::new(2);
    let view = FakeView::new(
        (0..3).map(|i| ReqView { entry: i, ..running_req(i as u64 + 1, 11, 10, 12) }).collect(),
        vec![budget(100, 0)],
        Limits { max_tokens: 64, max_rows: 4 },
    );
    let got: Vec<_> = (0..8).map(|now| sched.schedule(now, &view).step.unwrap().entry).collect();
    assert_eq!(got, [0, 0, 1, 1, 2, 2, 0, 0]);
}
