//! The streaming reader, the per-domain accumulators and the aggregation into a [`Summary`].

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, HashMap};

use serde::de::{self, DeserializeSeed, IgnoredAny, MapAccess, SeqAccess, Visitor};
use serde::Deserialize;

use super::*;

/// One pass over `reader`, then the aggregation.
pub(super) fn summarize(reader: impl std::io::Read) -> Result<Summary, SummaryError> {
    let mut acc = Accumulator::default();
    let mut in_events = false;
    let mut de = serde_json::Deserializer::from_reader(reader);
    let res = RootSeed { acc: &mut acc, in_events: &mut in_events }.deserialize(&mut de);
    res.map_err(|e| map_serde_err(e, in_events))?;
    de.end().map_err(|e| map_serde_err(e, false))?;
    Ok(acc.finish())
}

// ---------------------------------------------------------------------------
// Streaming JSON reader
// ---------------------------------------------------------------------------

type ArgsMap = serde_json::Map<String, serde_json::Value>;

#[derive(Deserialize)]
struct Id2 {
    local: Option<serde_json::Value>,
}

#[derive(Deserialize)]
struct RawEvent {
    ph: String,
    #[serde(default)]
    name: String,
    cat: Option<String>,
    tid: Option<u64>,
    id: Option<serde_json::Value>,
    id2: Option<Id2>,
    ts: Option<f64>,
    dur: Option<f64>,
    s: Option<String>,
    #[serde(default)]
    args: Option<ArgsMap>,
}

struct RootSeed<'a> {
    acc: &'a mut Accumulator,
    in_events: &'a mut bool,
}

impl<'de, 'a> DeserializeSeed<'de> for RootSeed<'a> {
    type Value = ();

    fn deserialize<D>(self, deserializer: D) -> Result<(), D::Error>
    where
        D: de::Deserializer<'de>,
    {
        deserializer.deserialize_map(RootVisitor { acc: self.acc, in_events: self.in_events })
    }
}

struct RootVisitor<'a> {
    acc: &'a mut Accumulator,
    in_events: &'a mut bool,
}

impl<'de, 'a> Visitor<'de> for RootVisitor<'a> {
    type Value = ();

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a Chrome trace JSON object with a `traceEvents` array")
    }

    fn visit_map<M>(self, mut map: M) -> Result<(), M::Error>
    where
        M: MapAccess<'de>,
    {
        let mut seen_events = false;
        while let Some(key) = map.next_key::<String>()? {
            if key == "traceEvents" {
                if seen_events {
                    return Err(de::Error::duplicate_field("traceEvents"));
                }
                seen_events = true;
                map.next_value_seed(EventsSeed { acc: self.acc, in_events: self.in_events })?;
            } else {
                let _ = map.next_value::<IgnoredAny>()?;
            }
        }
        if !seen_events {
            return Err(de::Error::missing_field("traceEvents"));
        }
        Ok(())
    }
}

struct EventsSeed<'a> {
    acc: &'a mut Accumulator,
    in_events: &'a mut bool,
}

impl<'de, 'a> DeserializeSeed<'de> for EventsSeed<'a> {
    type Value = ();

    fn deserialize<D>(self, deserializer: D) -> Result<(), D::Error>
    where
        D: de::Deserializer<'de>,
    {
        deserializer.deserialize_seq(EventsVisitor { acc: self.acc, in_events: self.in_events })
    }
}

struct EventsVisitor<'a> {
    acc: &'a mut Accumulator,
    in_events: &'a mut bool,
}

impl<'de, 'a> Visitor<'de> for EventsVisitor<'a> {
    type Value = ();

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("the `traceEvents` array")
    }

    fn visit_seq<A>(self, mut seq: A) -> Result<(), A::Error>
    where
        A: SeqAccess<'de>,
    {
        *self.in_events = true;
        while let Some(ev) = seq.next_element::<RawEvent>()? {
            self.acc.fold(ev);
        }
        *self.in_events = false;
        Ok(())
    }
}

fn map_serde_err(err: serde_json::Error, in_events: bool) -> SummaryError {
    if err.is_io() {
        SummaryError::Io(err.to_string())
    } else if in_events && err.is_eof() {
        SummaryError::Unfinalized
    } else {
        SummaryError::Format(err.to_string())
    }
}

// ---------------------------------------------------------------------------
// Per-domain streaming accumulators
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct Span {
    start_ns: u64,
    dur_ns: u64,
}

impl Span {
    fn end_ns(self) -> u64 {
        self.start_ns.saturating_add(self.dur_ns)
    }
}

struct StatusRecord {
    dropped: u64,
    truncated: u64,
    window_start_ns: Option<u64>,
    window_end_ns: Option<u64>,
}

const PHASE_KV_EVICT: usize = 2;
const PHASE_EXEC_WAIT: usize = 6;

const PHASE_SPECS: [(&str, Option<&str>); 9] = [
    ("sched.decide", None),
    ("engine.admit", None),
    ("kv.evict", Some("engine.admit")),
    ("engine.lower", None),
    ("exec.stage", None),
    ("exec.submit", None),
    ("exec.wait", None),
    ("exec.read", None),
    ("engine.commit", None),
];

#[derive(Clone, Copy)]
enum ChildKind {
    SchedDecide,
    EngineAdmit,
    KvEvict,
    EngineLower,
    ExecStage,
    ExecSubmit { step: Option<u64> },
    ExecWait,
    ExecRead,
    EngineCommit { rows: Option<u64> },
}

impl ChildKind {
    fn phase_index(self) -> usize {
        match self {
            Self::SchedDecide => 0,
            Self::EngineAdmit => 1,
            Self::KvEvict => 2,
            Self::EngineLower => 3,
            Self::ExecStage => 4,
            Self::ExecSubmit { .. } => 5,
            Self::ExecWait => 6,
            Self::ExecRead => 7,
            Self::EngineCommit { .. } => 8,
        }
    }
}

struct ChildSpan {
    span: Span,
    kind: ChildKind,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum RoundKindTag {
    Idle,
    Decode,
    Prefill,
    Mixed,
}

struct RoundSpan {
    span: Span,
    kind: RoundKindTag,
    t: Option<u64>,
    b: Option<u64>,
}

#[derive(Default)]
struct ThreadSpans {
    rounds: Vec<RoundSpan>,
    children: Vec<ChildSpan>,
}

#[derive(Default)]
struct GpuStepAcc {
    h2d: Option<Span>,
    graph: Option<Span>,
    eager: Option<Span>,
    d2h: Option<Span>,
    t: Option<u64>,
    b: Option<u64>,
    stages: BTreeMap<u64, (u32, u64)>,
    nodes: BTreeMap<u64, (u32, u32, u64)>,
}

impl GpuStepAcc {
    fn compute_span(&self) -> Option<Span> {
        self.graph.or(self.eager)
    }

    fn is_complete(&self) -> bool {
        self.h2d.is_some() && self.compute_span().is_some() && self.d2h.is_some()
    }

    fn top_level_spans(&self) -> impl Iterator<Item = Span> {
        [self.h2d, self.graph, self.eager, self.d2h].into_iter().flatten()
    }
}

#[derive(Default)]
struct GpuTrackAcc {
    has_gpu_marker: bool,
    has_op_spans: bool,
    candidate_detail_events: u64,
    current_step: Option<u64>,
    steps: BTreeMap<u64, GpuStepAcc>,
}

#[derive(Default)]
struct ClockAcc {
    calibrations: u64,
    calibrate_durs: Vec<u64>,
    max_half_width_ns: u64,
    min_offset_ns: Option<i64>,
    max_offset_ns: Option<i64>,
}

struct ReqEvent {
    ts_ns: u64,
    kind: ReqEventKind,
}

enum ReqEventKind {
    Start { prompt_tokens: Option<u64> },
    End { tokens: Option<u64>, finish: Option<String> },
    Admitted { cached: Option<u64> },
    FirstToken,
    Preempted,
    HttpReceived { chat: bool },
    HttpSubmitted,
    HttpFirstContent,
    HttpDone,
}

#[derive(Default)]
struct KvGroupAcc {
    free: Vec<u64>,
    evictable: Vec<u64>,
    evictions: u64,
    evicted_units: u64,
    evict_durs: Vec<u64>,
}

#[derive(Default)]
struct StringInterner {
    strings: Vec<String>,
    index: HashMap<String, u32>,
}

impl StringInterner {
    fn intern(&mut self, s: &str) -> u32 {
        if let Some(&id) = self.index.get(s) {
            return id;
        }
        let id = self.strings.len() as u32;
        self.strings.push(s.to_string());
        self.index.insert(s.to_string(), id);
        id
    }

    fn get(&self, id: u32) -> &str {
        &self.strings[id as usize]
    }
}

#[derive(Default)]
struct Accumulator {
    events: u64,
    unknown_events: u64,
    external_events: BTreeMap<String, u64>,
    status: Option<StatusRecord>,
    min_ts: Option<u64>,
    max_end_ts: Option<u64>,
    named_gpu_tid: Option<u64>,
    threads: HashMap<u64, ThreadSpans>,
    gpu_tracks: HashMap<u64, GpuTrackAcc>,
    clock: ClockAcc,
    requests: HashMap<u64, Vec<ReqEvent>>,
    server_templates: Vec<u64>,
    server_tokenizes: Vec<u64>,
    kv_groups: BTreeMap<String, KvGroupAcc>,
    waiting_samples: Vec<u64>,
    running_samples: Vec<u64>,
    interner: StringInterner,
}

impl Accumulator {
    fn push_child(&mut self, tid: u64, span: Span, kind: ChildKind) {
        self.threads.entry(tid).or_default().children.push(ChildSpan { span, kind });
    }

    fn record_status(&mut self, args: &ArgsMap) {
        self.status = Some(StatusRecord {
            dropped: arg_u64(args, "dropped").unwrap_or(0),
            truncated: arg_u64(args, "truncated").unwrap_or(0),
            window_start_ns: arg_f64(args, "window_start").and_then(us_to_ns),
            window_end_ns: arg_f64(args, "window_end").and_then(us_to_ns),
        });
    }

    fn fold(&mut self, ev: RawEvent) {
        let empty = ArgsMap::new();
        let args = ev.args.as_ref().unwrap_or(&empty);

        if ev.ph == "M" {
            match ev.name.as_str() {
                "process_name" | "process_sort_index" | "thread_sort_index" => {}
                "thread_name" => {
                    if let (Some(tid), Some("gpu stream 0")) = (ev.tid, arg_str(args, "name")) {
                        self.named_gpu_tid = Some(tid);
                    }
                }
                "trace.status" => self.record_status(args),
                _ => self.unknown_events += 1,
            }
            return;
        }

        if ev.ph == "i" && ev.name == "trace.status" && matches!(ev.s.as_deref(), Some("g") | None) {
            self.record_status(args);
            return;
        }

        self.events += 1;
        let ts_ns = ev.ts.and_then(us_to_ns);
        let dur_ns = ev.dur.and_then(us_to_ns);
        if let Some(start) = ts_ns {
            let end = if ev.ph == "X" { start.saturating_add(dur_ns.unwrap_or(0)) } else { start };
            self.min_ts = Some(self.min_ts.map_or(start, |m| m.min(start)));
            self.max_end_ts = Some(self.max_end_ts.map_or(end, |m| m.max(end)));
        }

        if let Some(cat) = ev.cat.as_deref().filter(|c| c.contains('.')) {
            *self.external_events.entry(cat.to_string()).or_insert(0) += 1;
            return;
        }

        if ev.cat.as_deref() == Some("flow") && matches!(ev.ph.as_str(), "s" | "f") {
            return;
        }

        if ev.ph == "C" {
            if ev.name == "requests" {
                self.waiting_samples.push(arg_u64(args, "waiting").unwrap_or(0));
                self.running_samples.push(arg_u64(args, "running").unwrap_or(0));
                return;
            }
            if let Some(group) = ev.name.strip_prefix("kv.units ").filter(|g| !g.is_empty()) {
                let entry = self.kv_groups.entry(group.to_string()).or_default();
                entry.free.push(arg_u64(args, "free").unwrap_or(0));
                entry.evictable.push(arg_u64(args, "evictable").unwrap_or(0));
                return;
            }
            self.unknown_events += 1;
            return;
        }

        if ev.cat.as_deref() == Some("request") || matches!(ev.ph.as_str(), "b" | "e" | "n") {
            if ev.ph == "n" && matches!(ev.cat.as_deref(), Some("request") | None) && is_request_marker(&ev.name) {
                return;
            }
            let kind = match (ev.ph.as_str(), ev.name.as_str()) {
                ("b", "request") => Some(ReqEventKind::Start { prompt_tokens: arg_u64(args, "prompt_tokens") }),
                ("e", "request") => Some(ReqEventKind::End {
                    tokens: arg_u64(args, "tokens"),
                    finish: arg_str(args, "finish").map(str::to_string),
                }),
                ("n", "request.admitted") => Some(ReqEventKind::Admitted { cached: arg_u64(args, "cached") }),
                ("n", "request.first_token") => Some(ReqEventKind::FirstToken),
                ("n", "request.preempted") => Some(ReqEventKind::Preempted),
                ("n", "http.received") => {
                    Some(ReqEventKind::HttpReceived { chat: arg_bool(args, "chat").unwrap_or(false) })
                }
                ("n", "http.submitted") => Some(ReqEventKind::HttpSubmitted),
                ("n", "http.first_content") => Some(ReqEventKind::HttpFirstContent),
                ("n", "http.done") => Some(ReqEventKind::HttpDone),
                _ => None,
            };
            let req_id =
                ev.id2.as_ref().and_then(|id2| id2.local.as_ref()).or(ev.id.as_ref()).and_then(parse_req_id_value);
            if let (Some(kind), Some(id), Some(ts)) = (kind, req_id, ts_ns) {
                self.requests.entry(id).or_default().push(ReqEvent { ts_ns: ts, kind });
            } else {
                self.unknown_events += 1;
            }
            return;
        }

        if ev.ph == "i" && ev.name == "gpu.clock" {
            if let Some(tid) = ev.tid {
                self.gpu_tracks.entry(tid).or_default().has_gpu_marker = true;
            }
            self.clock.calibrations += 1;
            if let Some(hw) = arg_u64(args, "half_width_ns") {
                self.clock.max_half_width_ns = self.clock.max_half_width_ns.max(hw);
            }
            if let Some(off) = arg_i64(args, "offset_ns") {
                self.clock.min_offset_ns = Some(self.clock.min_offset_ns.map_or(off, |m| m.min(off)));
                self.clock.max_offset_ns = Some(self.clock.max_offset_ns.map_or(off, |m| m.max(off)));
            }
            return;
        }

        if ev.ph == "X" {
            let Some(start_ns) = ts_ns else {
                self.unknown_events += 1;
                return;
            };
            let dur_ns = dur_ns.unwrap_or(0);
            let span = Span { start_ns, dur_ns };
            let tid = ev.tid.unwrap_or(0);

            if let Some(kind) = parse_round(ev.cat.as_deref(), &ev.name) {
                self.threads.entry(tid).or_default().rounds.push(RoundSpan {
                    span,
                    kind,
                    t: arg_u64(args, "t"),
                    b: arg_u64(args, "b"),
                });
                return;
            }

            match ev.name.as_str() {
                "sched.decide" => {
                    self.push_child(tid, span, ChildKind::SchedDecide);
                    return;
                }
                "engine.admit" => {
                    self.push_child(tid, span, ChildKind::EngineAdmit);
                    return;
                }
                "kv.evict" => {
                    if let Some(group) = arg_str(args, "group") {
                        let entry = self.kv_groups.entry(group.to_string()).or_default();
                        entry.evictions += 1;
                        entry.evicted_units += arg_u64(args, "units").unwrap_or(0);
                        entry.evict_durs.push(dur_ns);
                    }
                    self.push_child(tid, span, ChildKind::KvEvict);
                    return;
                }
                "engine.lower" => {
                    self.push_child(tid, span, ChildKind::EngineLower);
                    return;
                }
                "exec.stage" => {
                    self.push_child(tid, span, ChildKind::ExecStage);
                    return;
                }
                "exec.submit" => {
                    self.push_child(tid, span, ChildKind::ExecSubmit { step: arg_u64(args, "step") });
                    return;
                }
                "exec.wait" => {
                    self.push_child(tid, span, ChildKind::ExecWait);
                    return;
                }
                "exec.read" => {
                    self.push_child(tid, span, ChildKind::ExecRead);
                    return;
                }
                "engine.commit" => {
                    self.push_child(tid, span, ChildKind::EngineCommit { rows: arg_u64(args, "rows") });
                    return;
                }
                "gpu.calibrate" => {
                    self.clock.calibrate_durs.push(dur_ns);
                    return;
                }
                "http.template" => {
                    self.server_templates.push(dur_ns);
                    return;
                }
                "http.tokenize" => {
                    self.server_tokenizes.push(dur_ns);
                    return;
                }
                name if name == "gpu.h2d" || is_gpu_graph(name) || name == "gpu.eager" || name == "gpu.d2h" => {
                    let track = self.gpu_tracks.entry(tid).or_default();
                    track.has_gpu_marker = true;
                    if let Some(step) = arg_u64(args, "step") {
                        // op spans carry no step: they belong to the step between its copies, and
                        // never to another one (a step whose graph or stage spans were lost)
                        track.current_step = (name != "gpu.d2h").then_some(step);
                        let st = track.steps.entry(step).or_default();
                        if name == "gpu.h2d" {
                            st.h2d = Some(span);
                        } else if is_gpu_graph(name) {
                            st.graph = Some(span);
                            st.t = arg_u64(args, "t");
                            st.b = arg_u64(args, "b");
                        } else if name == "gpu.eager" {
                            st.eager = Some(span);
                            st.t = arg_u64(args, "t");
                            st.b = arg_u64(args, "b");
                        } else {
                            st.d2h = Some(span);
                        }
                    }
                    return;
                }
                _ => {
                    // Candidate GPU stage (`group` + `stage`) or op (`node` + `op`) span;
                    // attributed after the pass once the GPU track tid is known, otherwise folded
                    // into `unknown_events`.
                    if let (Some(group), Some(stage)) = (arg_u64(args, "group"), arg_str(args, "stage")) {
                        let name_id = self.interner.intern(stage);
                        let track = self.gpu_tracks.entry(tid).or_default();
                        track.candidate_detail_events += 1;
                        if let Some(step) = arg_u64(args, "step") {
                            track.current_step = Some(step);
                            let entry =
                                track.steps.entry(step).or_default().stages.entry(group).or_insert((name_id, 0));
                            entry.1 += dur_ns;
                        }
                        return;
                    }
                    if let (Some(node), Some(op)) = (arg_u64(args, "node"), arg_str(args, "op")) {
                        let op_id = self.interner.intern(op);
                        let scope_id = self.interner.intern(arg_str(args, "scope").unwrap_or(""));
                        let track = self.gpu_tracks.entry(tid).or_default();
                        track.candidate_detail_events += 1;
                        track.has_op_spans = true;
                        if let Some(step) = arg_u64(args, "step").or(track.current_step) {
                            let entry =
                                track.steps.entry(step).or_default().nodes.entry(node).or_insert((op_id, scope_id, 0));
                            entry.2 += dur_ns;
                        }
                        return;
                    }
                }
            }
        }

        self.unknown_events += 1;
    }

    fn finish(mut self) -> Summary {
        let window = match self.status.as_ref().and_then(|st| st.window_start_ns.zip(st.window_end_ns)) {
            Some((s, e)) => TimeWindow { start_ns: s, end_ns: e, duration_ns: e.saturating_sub(s), has_status: true },
            None => {
                let s = self.min_ts.unwrap_or(0);
                let e = self.max_end_ts.unwrap_or(s);
                TimeWindow { start_ns: s, end_ns: e, duration_ns: e.saturating_sub(s), has_status: false }
            }
        };

        let gpu_tid = self
            .named_gpu_tid
            .or_else(|| self.gpu_tracks.iter().filter(|(_, t)| t.has_gpu_marker).map(|(&tid, _)| tid).min());
        let gpu_track = gpu_tid.and_then(|tid| self.gpu_tracks.remove(&tid));
        for track in self.gpu_tracks.values() {
            self.unknown_events += track.candidate_detail_events;
        }
        let empty_gpu_steps = BTreeMap::new();
        let gpu_steps = gpu_track.as_ref().map_or(&empty_gpu_steps, |t| &t.steps);

        // Assign engine child spans to their enclosing round span on the same tid and aggregate
        // rounds, CPU phases, and per-round GPU metrics in one pass.
        let mut orphan_spans = 0u64;
        let mut cpu_steps: BTreeMap<u64, CpuStepTiming> = BTreeMap::new();

        let mut all_acc = RoundKindAcc::default();
        let mut idle_acc = RoundKindAcc::default();
        let mut decode_acc = RoundKindAcc::default();
        let mut prefill_acc = RoundKindAcc::default();
        let mut bucket_accs: BTreeMap<u64, BucketAcc> = BTreeMap::new();
        let mut total_committed_rows = 0u64;

        let mut phase_durs: [Vec<u64>; 9] = std::array::from_fn(|_| Vec::new());
        let mut other_durs: Vec<u64> = Vec::new();
        let mut round_busy_pct_vals: Vec<f64> = Vec::new();
        let mut unexplained_ns_vals: Vec<u64> = Vec::new();
        let mut unexplained_pct_vals: Vec<f64> = Vec::new();

        for mut thread in self.threads.into_values() {
            thread.rounds.sort_unstable_by_key(|r| (r.span.start_ns, r.span.end_ns()));
            thread.children.sort_unstable_by_key(|c| (c.span.start_ns, c.span.end_ns()));

            let mut round_children: Vec<Vec<ChildSpan>> = (0..thread.rounds.len()).map(|_| Vec::new()).collect();

            for child in thread.children {
                if let ChildKind::ExecSubmit { step: Some(k) } = child.kind {
                    cpu_steps.entry(k).or_default().submit_start_ns = Some(child.span.start_ns);
                }
                let idx = thread.rounds.partition_point(|r| r.span.start_ns <= child.span.start_ns);
                let matched = idx.checked_sub(1).filter(|&i| child.span.end_ns() <= thread.rounds[i].span.end_ns());
                if let Some(i) = matched {
                    round_children[i].push(child);
                } else {
                    orphan_spans += 1;
                }
            }

            for (round, children) in thread.rounds.into_iter().zip(round_children) {
                let round_span = round.span;
                let mut real_rows: Option<u64> = None;
                let mut phase_sums = [None::<u64>; 9];
                let mut leaf_ivs = Vec::new();
                let mut non_wait_leaf_ivs = Vec::new();
                let mut round_step: Option<u64> = None;
                let mut wait_end: Option<u64> = None;

                for child in &children {
                    match child.kind {
                        ChildKind::EngineCommit { rows: Some(r) } => {
                            real_rows = Some(real_rows.unwrap_or(0) + r);
                        }
                        ChildKind::ExecSubmit { step: Some(k) } if round_step.is_none() => {
                            round_step = Some(k);
                        }
                        ChildKind::ExecWait => {
                            let end = child.span.end_ns();
                            wait_end = Some(wait_end.map_or(end, |m| m.max(end)));
                        }
                        _ => {}
                    }
                    let pidx = child.kind.phase_index();
                    phase_sums[pidx] = Some(phase_sums[pidx].unwrap_or(0) + child.span.dur_ns);
                    let iv = (child.span.start_ns, child.span.end_ns());
                    if pidx != PHASE_KV_EVICT {
                        leaf_ivs.push(iv);
                        if pidx != PHASE_EXEC_WAIT {
                            non_wait_leaf_ivs.push(iv);
                        }
                    }
                }

                if let (Some(k), Some(we)) = (round_step, wait_end) {
                    cpu_steps.entry(k).or_default().wait_end_ns = Some(we);
                }

                let tokens = if round.kind == RoundKindTag::Idle { 0 } else { round.t.unwrap_or(0) };
                all_acc.push(round_span.dur_ns, real_rows, tokens);
                if let Some(rr) = real_rows {
                    total_committed_rows += rr;
                }
                match (round.kind, round.t, round.b) {
                    (RoundKindTag::Idle, _, _) => idle_acc.push(round_span.dur_ns, real_rows, 0),
                    (_, Some(t), Some(b)) if t == b => {
                        decode_acc.push(round_span.dur_ns, real_rows, t);
                        let bacc = bucket_accs.entry(b).or_default();
                        bacc.rounds += 1;
                        bacc.durs.push(round_span.dur_ns);
                        if let Some(rr) = real_rows {
                            bacc.real_rows.push(rr);
                        }
                        if let Some(comp) =
                            round_step.and_then(|k| gpu_steps.get(&k)).and_then(GpuStepAcc::compute_span)
                        {
                            bacc.gpu_compute.push(comp.dur_ns);
                        }
                    }
                    (_, Some(t), Some(b)) if t != b => {
                        prefill_acc.push(round_span.dur_ns, real_rows, t);
                    }
                    (RoundKindTag::Prefill | RoundKindTag::Mixed, _, _) => {
                        prefill_acc.push(round_span.dur_ns, real_rows, tokens);
                    }
                    (RoundKindTag::Decode, _, _) => {
                        decode_acc.push(round_span.dur_ns, real_rows, tokens);
                    }
                }

                for (slot, durs) in phase_sums.into_iter().zip(&mut phase_durs) {
                    if let Some(d) = slot {
                        durs.push(d);
                    }
                }
                let round_clip = Some((round_span.start_ns, round_span.end_ns()));
                let leaf_union = union_len(&leaf_ivs, round_clip);
                other_durs.push(round_span.dur_ns.saturating_sub(leaf_union));

                // Per-round GPU metrics only use rounds matched to a complete GPU step.
                if let Some(gs) = round_step.and_then(|k| gpu_steps.get(&k)).filter(|g| g.is_complete()) {
                    let gpu_ivs: Vec<(u64, u64)> = gs.top_level_spans().map(|sp| (sp.start_ns, sp.end_ns())).collect();
                    // Unclipped union equals h2d + compute + d2h when sequential on one stream.
                    let busy_ns = union_len(&gpu_ivs, None);
                    round_busy_pct_vals.push(pct(busy_ns, round_span.dur_ns));

                    non_wait_leaf_ivs.extend_from_slice(&gpu_ivs);
                    let explained = union_len(&non_wait_leaf_ivs, round_clip);
                    let unexp = round_span.dur_ns.saturating_sub(explained);
                    unexplained_ns_vals.push(unexp);
                    unexplained_pct_vals.push(pct(unexp, round_span.dur_ns));
                }
            }
        }

        let all_rounds = all_acc.finish();
        let all_total_ns = all_rounds.total_ns;
        let decode_buckets = bucket_accs
            .into_iter()
            .map(|(rows, bacc)| {
                let sum_real: u64 = bacc.real_rows.iter().sum();
                // Match fill_pct numerator and denominator to rounds with `engine.commit`.
                let denom = (bacc.real_rows.len() as u64).saturating_mul(rows);
                Bucket {
                    rows,
                    rounds: bacc.rounds,
                    real_rows: stats(bacc.real_rows),
                    fill_pct: pct(sum_real, denom),
                    duration_ns: stats(bacc.durs),
                    gpu_compute_ns: stats(bacc.gpu_compute),
                }
            })
            .collect();
        let rounds = Rounds {
            all: all_rounds,
            idle: idle_acc.finish(),
            decode: decode_acc.finish(),
            prefill: prefill_acc.finish(),
            decode_buckets,
            committed_rows_per_s: rate_per_s(total_committed_rows, window.duration_ns),
        };

        let mut phases = Vec::new();
        for (i, durs) in phase_durs.into_iter().enumerate() {
            if !durs.is_empty() {
                let (name, parent) = PHASE_SPECS[i];
                let total_ns: u64 = durs.iter().sum();
                phases.push(Phase {
                    name: name.to_string(),
                    parent: parent.map(str::to_string),
                    count: durs.len() as u64,
                    duration_ns: stats(durs),
                    total_ns,
                    share_pct: pct(total_ns, all_total_ns),
                });
            }
        }
        let other_total: u64 = other_durs.iter().sum();
        let cpu = Cpu {
            phases,
            other: Phase {
                name: "other".to_string(),
                parent: None,
                count: other_durs.len() as u64,
                duration_ns: stats(other_durs),
                total_ns: other_total,
                share_pct: pct(other_total, all_total_ns),
            },
        };

        // Unmatched GPU steps: 0 when the capture has no GPU spans at all (e.g. `gpu="none"`).
        let unmatched_gpu_steps = if gpu_steps.is_empty() {
            0
        } else {
            let all_steps: BTreeSet<u64> = cpu_steps.keys().chain(gpu_steps.keys()).copied().collect();
            all_steps
                .into_iter()
                .filter(|k| {
                    let has_cpu = cpu_steps.get(k).is_some_and(|c| c.submit_start_ns.is_some());
                    let has_gpu = gpu_steps.get(k).is_some_and(GpuStepAcc::is_complete);
                    !(has_cpu && has_gpu)
                })
                .count() as u64
        };

        let gpu = if gpu_steps.is_empty() {
            None
        } else {
            let mut graph_steps = 0u64;
            let mut eager_steps = 0u64;
            let mut h2d_durs = Vec::new();
            let mut graph_durs = Vec::new();
            let mut eager_durs = Vec::new();
            let mut d2h_durs = Vec::new();
            let mut step_durs = Vec::new();
            let mut launch_gaps = Vec::new();
            let mut wake_gaps = Vec::new();
            let mut all_gpu_ivs = Vec::new();

            for (&k, gs) in gpu_steps {
                if let Some(sp) = gs.h2d {
                    h2d_durs.push(sp.dur_ns);
                    all_gpu_ivs.push((sp.start_ns, sp.end_ns()));
                    if let Some(sub_start) = cpu_steps.get(&k).and_then(|c| c.submit_start_ns) {
                        launch_gaps.push(diff_i64(sp.start_ns, sub_start));
                    }
                }
                if let Some(sp) = gs.graph {
                    graph_steps += 1;
                    graph_durs.push(sp.dur_ns);
                    all_gpu_ivs.push((sp.start_ns, sp.end_ns()));
                }
                if let Some(sp) = gs.eager {
                    eager_steps += 1;
                    eager_durs.push(sp.dur_ns);
                    all_gpu_ivs.push((sp.start_ns, sp.end_ns()));
                }
                if let Some(sp) = gs.d2h {
                    d2h_durs.push(sp.dur_ns);
                    all_gpu_ivs.push((sp.start_ns, sp.end_ns()));
                    if let Some(wait_end) = cpu_steps.get(&k).and_then(|c| c.wait_end_ns) {
                        wake_gaps.push(diff_i64(wait_end, sp.end_ns()));
                    }
                }
                if let (Some(h2d), Some(d2h)) = (gs.h2d, gs.d2h) {
                    step_durs.push(d2h.end_ns().saturating_sub(h2d.start_ns));
                }
            }

            let covered = union_len(&all_gpu_ivs, Some((window.start_ns, window.end_ns)));
            Some(Gpu {
                steps: gpu_steps.len() as u64,
                graph_steps,
                eager_steps,
                h2d_ns: stats(h2d_durs),
                graph_ns: stats(graph_durs),
                eager_ns: stats(eager_durs),
                d2h_ns: stats(d2h_durs),
                step_ns: stats(step_durs),
                launch_gap_ns: stats(launch_gaps),
                wake_gap_ns: stats(wake_gaps),
                coverage_pct: pct(covered, window.duration_ns),
                round_busy_pct: stats(round_busy_pct_vals),
                unexplained_ns: stats(unexplained_ns_vals),
                unexplained_pct: stats(unexplained_pct_vals),
            })
        };

        let detail = gpu_track.as_ref().and_then(|track| {
            let mut decode_steps = Vec::new();
            let mut prefill_steps = Vec::new();
            for gs in track.steps.values() {
                // a step cut short (by max_bytes or full buffers) would understate the stages and
                // ops it lost against its whole compute span: its d2h is written last
                if !gs.is_complete() || gs.stages.is_empty() {
                    continue;
                }
                match (gs.t, gs.b) {
                    (Some(t), Some(b)) if t == b => decode_steps.push(gs),
                    (Some(t), Some(b)) if t != b => prefill_steps.push(gs),
                    _ => {}
                }
            }
            let mut tables = Vec::new();
            if !decode_steps.is_empty() {
                tables.push(build_detail_table("decode", &decode_steps, &self.interner));
            }
            if !prefill_steps.is_empty() {
                tables.push(build_detail_table("prefill", &prefill_steps, &self.interner));
            }
            if tables.is_empty() {
                None
            } else {
                Some(Detail { level: if track.has_op_spans { "op" } else { "layer" }.to_string(), tables })
            }
        });

        let (requests, server) =
            build_requests_and_server(self.requests, self.server_templates, self.server_tokenizes, window.duration_ns);

        let clock = if self.clock.calibrations == 0 {
            None
        } else {
            let drift = match (self.clock.min_offset_ns, self.clock.max_offset_ns) {
                (Some(min_o), Some(max_o)) => max_o.saturating_sub(min_o),
                _ => 0,
            };
            Some(Clock {
                calibrations: self.clock.calibrations,
                calibrate_ns: stats(self.clock.calibrate_durs),
                max_half_width_ns: self.clock.max_half_width_ns,
                offset_drift_ns: drift,
            })
        };

        let (dropped, truncated) = match &self.status {
            Some(st) => (st.dropped, st.truncated),
            None => (0, 0),
        };
        let quality = Quality {
            events: self.events,
            dropped,
            truncated,
            unknown_events: self.unknown_events,
            external_events: self.external_events,
            orphan_spans,
            unmatched_gpu_steps,
            clock,
        };

        let kv_units = self
            .kv_groups
            .into_iter()
            .map(|(group, gacc)| {
                (
                    group,
                    KvGroup {
                        free: stats(gacc.free),
                        evictable: stats(gacc.evictable),
                        evictions: gacc.evictions,
                        evicted_units: gacc.evicted_units,
                        evict_ns: stats(gacc.evict_durs),
                    },
                )
            })
            .collect();
        let counters =
            Counters { kv_units, waiting: stats(self.waiting_samples), running: stats(self.running_samples) };

        Summary {
            schema_version: SCHEMA_VERSION,
            window,
            quality,
            rounds,
            cpu,
            gpu,
            detail,
            requests,
            server,
            counters,
        }
    }
}

#[derive(Default)]
struct CpuStepTiming {
    submit_start_ns: Option<u64>,
    wait_end_ns: Option<u64>,
}

#[derive(Default)]
struct RoundKindAcc {
    durs: Vec<u64>,
    real_rows: Vec<u64>,
    tokens: Vec<u64>,
}

impl RoundKindAcc {
    fn push(&mut self, dur_ns: u64, real_rows: Option<u64>, tokens: u64) {
        self.durs.push(dur_ns);
        if let Some(rr) = real_rows {
            self.real_rows.push(rr);
        }
        self.tokens.push(tokens);
    }

    fn finish(self) -> RoundKind {
        let total_ns: u64 = self.durs.iter().sum();
        let count = self.durs.len() as u64;
        RoundKind {
            count,
            duration_ns: stats(self.durs),
            total_ns,
            real_rows: stats(self.real_rows),
            tokens: stats(self.tokens),
        }
    }
}

#[derive(Default)]
struct BucketAcc {
    rounds: u64,
    real_rows: Vec<u64>,
    durs: Vec<u64>,
    gpu_compute: Vec<u64>,
}

fn build_detail_table(kind: &str, kind_steps: &[&GpuStepAcc], interner: &StringInterner) -> DetailTable {
    let compute_ns: u64 = kind_steps.iter().filter_map(|s| s.compute_span()).map(|sp| sp.dur_ns).sum();

    let mut tiling_vals = Vec::with_capacity(kind_steps.len());
    let mut stage_acc: BTreeMap<u64, (u32, Vec<u64>)> = BTreeMap::new();
    let mut op_acc: HashMap<u32, (u64, Vec<u64>)> = HashMap::new();
    let mut node_acc: HashMap<u64, (u32, u32, Vec<u64>)> = HashMap::new();

    for &step in kind_steps {
        let mut stage_sum = 0u64;
        for (&group, &(name_id, dur)) in &step.stages {
            stage_sum += dur;
            stage_acc.entry(group).or_insert_with(|| (name_id, Vec::new())).1.push(dur);
        }
        let comp_dur = step.compute_span().map_or(0, |sp| sp.dur_ns);
        tiling_vals.push(diff_i64(stage_sum, comp_dur));

        if !step.nodes.is_empty() {
            let mut step_ops: HashMap<u32, (u64, u64)> = HashMap::new();
            for (&node, &(op_id, scope_id, dur)) in &step.nodes {
                let so = step_ops.entry(op_id).or_insert((0, 0));
                so.0 += 1;
                so.1 += dur;
                node_acc.entry(node).or_insert_with(|| (op_id, scope_id, Vec::new())).2.push(dur);
            }
            for (op_id, (node_count, dur_sum)) in step_ops {
                let oa = op_acc.entry(op_id).or_insert_with(|| (0, Vec::new()));
                oa.0 = oa.0.max(node_count);
                oa.1.push(dur_sum);
            }
        }
    }

    let stages = stage_acc
        .into_iter()
        .map(|(group, (name_id, durs))| {
            let total_ns: u64 = durs.iter().sum();
            StageRow {
                group,
                name: interner.get(name_id).to_string(),
                per_step_ns: stats(durs),
                total_ns,
                share_pct: pct(total_ns, compute_ns),
            }
        })
        .collect();

    let mut ops: Vec<OpRow> = op_acc
        .into_iter()
        .map(|(op_id, (nodes, durs))| {
            let total_ns: u64 = durs.iter().sum();
            OpRow {
                op: interner.get(op_id).to_string(),
                nodes,
                per_step_ns: stats(durs),
                total_ns,
                share_pct: pct(total_ns, compute_ns),
            }
        })
        .collect();
    ops.sort_by(|a, b| b.total_ns.cmp(&a.total_ns).then_with(|| a.op.cmp(&b.op)));

    let mut top_nodes: Vec<NodeRow> = node_acc
        .into_iter()
        .map(|(node, (op_id, scope_id, durs))| {
            let total_ns: u64 = durs.iter().sum();
            NodeRow {
                node,
                op: interner.get(op_id).to_string(),
                scope: interner.get(scope_id).to_string(),
                per_step_ns: stats(durs),
                total_ns,
                share_pct: pct(total_ns, compute_ns),
            }
        })
        .collect();
    top_nodes.sort_by(|a, b| b.total_ns.cmp(&a.total_ns).then_with(|| a.node.cmp(&b.node)));
    top_nodes.truncate(10);

    DetailTable {
        kind: kind.to_string(),
        steps: kind_steps.len() as u64,
        compute_ns,
        stages,
        ops,
        top_nodes,
        tiling_ns: stats(tiling_vals),
    }
}

fn build_requests_and_server(
    requests_map: HashMap<u64, Vec<ReqEvent>>,
    server_templates: Vec<u64>,
    server_tokenizes: Vec<u64>,
    window_duration_ns: u64,
) -> (Option<Requests>, Option<Server>) {
    let mut has_engine_reqs = false;
    let mut has_server_events = !server_templates.is_empty() || !server_tokenizes.is_empty();

    let mut finish: BTreeMap<String, u64> = BTreeMap::new();
    let mut req_complete = 0u64;
    let mut incomplete = Incomplete::default();
    let mut complete_output_tokens_sum = 0u64;
    let mut queue_vals = Vec::new();
    let mut ttft_vals = Vec::new();
    let mut tpot_vals = Vec::new();
    let mut latency_vals = Vec::new();
    let mut prompt_tokens_vals = Vec::new();
    let mut cached_tokens_vals = Vec::new();
    let mut prefix_prompt_sum = 0u64;
    let mut prefix_cached_sum = 0u64;
    let mut output_tokens_vals = Vec::new();
    let mut total_preemptions = 0u64;
    let mut preempted_requests = 0u64;

    let mut srv_received = 0u64;
    let mut srv_complete = 0u64;
    let mut srv_chat = 0u64;
    let mut srv_ttft_vals = Vec::new();
    let mut srv_latency_vals = Vec::new();
    let mut srv_prep_vals = Vec::new();
    let mut srv_ft_to_content_vals = Vec::new();

    for mut events in requests_map.into_values() {
        events.sort_by_key(|e| e.ts_ns);

        let mut engine_start: Option<(u64, Option<u64>)> = None;
        let mut engine_end: Option<(u64, Option<u64>, Option<String>)> = None;
        let mut first_admitted: Option<(u64, Option<u64>)> = None;
        let mut first_token: Option<u64> = None;
        let mut preemptions = 0u64;

        let mut http_received: Option<u64> = None;
        let mut http_submitted: Option<u64> = None;
        let mut http_first_content: Option<u64> = None;
        let mut http_done: Option<u64> = None;

        for ev in events {
            match ev.kind {
                ReqEventKind::Start { prompt_tokens } => {
                    engine_start.get_or_insert((ev.ts_ns, prompt_tokens));
                }
                ReqEventKind::End { tokens, finish: tag } => {
                    engine_end = Some((ev.ts_ns, tokens, tag));
                }
                ReqEventKind::Admitted { cached } => {
                    first_admitted.get_or_insert((ev.ts_ns, cached));
                }
                ReqEventKind::FirstToken => {
                    first_token.get_or_insert(ev.ts_ns);
                }
                ReqEventKind::Preempted => {
                    preemptions += 1;
                }
                ReqEventKind::HttpReceived { chat } => {
                    srv_received += 1;
                    if chat {
                        srv_chat += 1;
                    }
                    http_received.get_or_insert(ev.ts_ns);
                }
                ReqEventKind::HttpSubmitted => {
                    http_submitted.get_or_insert(ev.ts_ns);
                }
                ReqEventKind::HttpFirstContent => {
                    http_first_content.get_or_insert(ev.ts_ns);
                }
                ReqEventKind::HttpDone => {
                    http_done = Some(ev.ts_ns);
                }
            }
        }

        let has_engine = engine_start.is_some()
            || engine_end.is_some()
            || first_admitted.is_some()
            || first_token.is_some()
            || preemptions > 0;
        let has_server =
            http_received.is_some() || http_submitted.is_some() || http_first_content.is_some() || http_done.is_some();

        let is_cancelled = engine_end.as_ref().and_then(|e| e.2.as_deref()) == Some("cancelled");

        if has_engine {
            has_engine_reqs = true;
            match (&engine_start, &engine_end) {
                (Some((s_ts, _)), Some((e_ts, tokens, tag))) => {
                    req_complete += 1;
                    if let Some(tag) = tag {
                        *finish.entry(tag.clone()).or_insert(0) += 1;
                    }
                    // `output_tokens_per_s` counts output tokens of all complete requests.
                    if let Some(toks) = *tokens {
                        complete_output_tokens_sum += toks;
                    }
                    if !is_cancelled {
                        latency_vals.push(e_ts.saturating_sub(*s_ts));
                        if let Some(toks) = *tokens {
                            output_tokens_vals.push(toks);
                            if let Some(ft_ts) = first_token.filter(|_| toks > 1) {
                                tpot_vals.push(e_ts.saturating_sub(ft_ts) / (toks - 1));
                            }
                        }
                    }
                }
                (Some(_), None) => incomplete.start_only += 1,
                (None, Some(_)) => incomplete.end_only += 1,
                (None, None) => incomplete.middle_only += 1,
            }
            if let (Some((s_ts, _)), Some((adm_ts, _))) = (engine_start, first_admitted) {
                queue_vals.push(adm_ts.saturating_sub(s_ts));
            }
            if let (Some((s_ts, _)), Some(ft_ts)) = (engine_start, first_token) {
                ttft_vals.push(ft_ts.saturating_sub(s_ts));
            }
            if let Some((_, Some(pt))) = engine_start {
                prompt_tokens_vals.push(pt);
            }
            if let Some((_, Some(cached))) = first_admitted {
                cached_tokens_vals.push(cached);
            }
            if let (Some((_, Some(pt))), Some((_, Some(cached)))) = (engine_start, first_admitted) {
                prefix_prompt_sum += pt;
                prefix_cached_sum += cached;
            }
            if preemptions > 0 {
                total_preemptions += preemptions;
                preempted_requests += 1;
            }
        }

        if has_server {
            has_server_events = true;
            if let (Some(rec_ts), Some(done_ts)) = (http_received, http_done) {
                srv_complete += 1;
                if !is_cancelled {
                    srv_latency_vals.push(done_ts.saturating_sub(rec_ts));
                }
            }
            if let (Some(rec_ts), Some(fc_ts)) = (http_received, http_first_content) {
                srv_ttft_vals.push(fc_ts.saturating_sub(rec_ts));
            }
            if let (Some(rec_ts), Some(sub_ts)) = (http_received, http_submitted) {
                srv_prep_vals.push(sub_ts.saturating_sub(rec_ts));
            }
            if let (Some(ft_ts), Some(fc_ts)) = (first_token, http_first_content) {
                srv_ft_to_content_vals.push(fc_ts.saturating_sub(ft_ts));
            }
        }
    }

    let requests = has_engine_reqs.then(|| Requests {
        finish,
        complete: req_complete,
        incomplete,
        completed_per_s: rate_per_s(req_complete, window_duration_ns),
        output_tokens_per_s: rate_per_s(complete_output_tokens_sum, window_duration_ns),
        queue_ns: stats(queue_vals),
        ttft_ns: stats(ttft_vals),
        tpot_ns: stats(tpot_vals),
        latency_ns: stats(latency_vals),
        prompt_tokens: stats(prompt_tokens_vals),
        cached_tokens: stats(cached_tokens_vals),
        prefix_hit_pct: pct(prefix_cached_sum, prefix_prompt_sum),
        output_tokens: stats(output_tokens_vals),
        preemptions: total_preemptions,
        preempted_requests,
    });

    let server = has_server_events.then(|| Server {
        received: srv_received,
        complete: srv_complete,
        chat: srv_chat,
        ttft_ns: stats(srv_ttft_vals),
        latency_ns: stats(srv_latency_vals),
        prep_ns: stats(srv_prep_vals),
        template_ns: stats(server_templates),
        tokenize_ns: stats(server_tokenizes),
        first_token_to_content_ns: stats(srv_ft_to_content_vals),
    });

    (requests, server)
}

// ---------------------------------------------------------------------------
// Generic statistics, intervals, and parsing helpers
// ---------------------------------------------------------------------------

pub(super) trait StatValue: Copy + Default {
    fn cmp_val(&self, other: &Self) -> Ordering;
    fn mean(values: &[Self]) -> f64;
}

impl StatValue for u64 {
    fn cmp_val(&self, other: &Self) -> Ordering {
        self.cmp(other)
    }

    fn mean(values: &[Self]) -> f64 {
        values.iter().map(|&v| v as u128).sum::<u128>() as f64 / values.len() as f64
    }
}

impl StatValue for i64 {
    fn cmp_val(&self, other: &Self) -> Ordering {
        self.cmp(other)
    }

    fn mean(values: &[Self]) -> f64 {
        values.iter().map(|&v| v as i128).sum::<i128>() as f64 / values.len() as f64
    }
}

impl StatValue for f64 {
    fn cmp_val(&self, other: &Self) -> Ordering {
        self.total_cmp(other)
    }

    fn mean(values: &[Self]) -> f64 {
        values.iter().copied().sum::<f64>() / values.len() as f64
    }
}

pub(super) fn stats<T: StatValue>(mut values: Vec<T>) -> Stats<T> {
    if values.is_empty() {
        return Stats::default();
    }
    values.sort_by(StatValue::cmp_val);
    let n = values.len();
    let rank = |p: usize| values[(p * n).div_ceil(100) - 1];
    Stats {
        count: n as u64,
        min: values[0],
        mean: T::mean(&values),
        p50: rank(50),
        p90: rank(90),
        p99: rank(99),
        max: values[n - 1],
    }
}

fn union_len(intervals: &[(u64, u64)], clip: Option<(u64, u64)>) -> u64 {
    let mut clipped: Vec<(u64, u64)> = intervals
        .iter()
        .filter_map(|&(s, e)| {
            let (s, e) = match clip {
                Some((cs, ce)) => (s.max(cs), e.min(ce)),
                None => (s, e),
            };
            (e > s).then_some((s, e))
        })
        .collect();
    if clipped.is_empty() {
        return 0;
    }
    clipped.sort_unstable();
    let mut total = 0u64;
    let (mut cur_s, mut cur_e) = clipped[0];
    for &(s, e) in &clipped[1..] {
        if s <= cur_e {
            cur_e = cur_e.max(e);
        } else {
            total += cur_e - cur_s;
            cur_s = s;
            cur_e = e;
        }
    }
    total + (cur_e - cur_s)
}

fn us_to_ns(v: f64) -> Option<u64> {
    (v.is_finite() && v >= 0.0).then(|| (v * 1000.0).round() as u64)
}

fn diff_i64(a: u64, b: u64) -> i64 {
    (a as i128 - b as i128).clamp(i64::MIN as i128, i64::MAX as i128) as i64
}

fn pct(num: u64, denom: u64) -> f64 {
    if denom == 0 {
        0.0
    } else {
        num as f64 * 100.0 / denom as f64
    }
}

fn rate_per_s(count: u64, duration_ns: u64) -> f64 {
    if duration_ns == 0 {
        0.0
    } else {
        count as f64 * 1e9 / duration_ns as f64
    }
}

fn is_request_marker(name: &str) -> bool {
    name.strip_prefix("request #").is_some_and(|s| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit()))
}

fn is_gpu_graph(name: &str) -> bool {
    name == "gpu.graph" || name.starts_with("gpu.graph ")
}

fn parse_round(cat: Option<&str>, name: &str) -> Option<RoundKindTag> {
    if !matches!(cat, Some("engine") | None) {
        return None;
    }
    match name {
        "idle" => Some(RoundKindTag::Idle),
        "prefill" => Some(RoundKindTag::Prefill),
        "mixed" => Some(RoundKindTag::Mixed),
        _ => name
            .strip_prefix("decode B=")
            .filter(|s| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit()))
            .map(|_| RoundKindTag::Decode),
    }
}

fn parse_req_id_value(v: &serde_json::Value) -> Option<u64> {
    v.as_u64().or_else(|| v.as_str().and_then(parse_req_id))
}

fn parse_req_id(s: &str) -> Option<u64> {
    if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        u64::from_str_radix(hex, 16).ok()
    } else {
        s.parse::<u64>().ok()
    }
}

fn arg_u64(args: &ArgsMap, key: &str) -> Option<u64> {
    args.get(key)?.as_u64()
}

fn arg_i64(args: &ArgsMap, key: &str) -> Option<i64> {
    args.get(key)?.as_i64()
}

fn arg_f64(args: &ArgsMap, key: &str) -> Option<f64> {
    args.get(key)?.as_f64()
}

fn arg_bool(args: &ArgsMap, key: &str) -> Option<bool> {
    args.get(key)?.as_bool()
}

fn arg_str<'a>(args: &'a ArgsMap, key: &str) -> Option<&'a str> {
    args.get(key)?.as_str()
}
