//! The offline summary of a capture file (docs/design.md 7.8): one pass over the Chrome trace JSON
//! this crate writes (`json.rs`), folding events straight into per-domain accumulators, then plain
//! numbers in a [`Summary`] (serde, so Python and stored reports can read it) and one text report
//! ([`Summary`]'s `Display`).
//!
//! Conventions:
//! - Durations are integer nanoseconds; a field holding them ends in `_ns`. Timestamps in the file
//!   are microseconds with three decimals, read as `f64` and rounded to whole nanoseconds (exact for
//!   about 104 days after the tracer started).
//! - [`Stats`] are over a set of values: count, min, mean, p50, p90, p99, max with nearest-rank
//!   percentiles (the value at index `ceil(p / 100 * n) - 1`); all zero when the set is empty.
//! - Shares (`_pct`) are 0..100. Rates (`_per_s`) are per second of the window.
//! - Maps are `BTreeMap`s, so the JSON is deterministic.
//!
//! What the file holds and how events are recognized: see the module docs of `json.rs` and the
//! event list in docs/design.md 7.8. Events come in the order their spans ended (a child before its
//! parent, threads interleaved): spans are sorted per thread, request events per request, after the
//! pass. Names are recognized by structure where they vary: on the engine thread, a round span is
//! named `decode B=<rows>`, `prefill`, `mixed`, or `idle`; on the GPU track (the pseudo-thread named
//! `gpu stream 0`, or failing that the one carrying `gpu.h2d` / `gpu.graph B=<b>` / `gpu.eager` /
//! `gpu.d2h` / `gpu.clock`) a span with `group` and `stage` args is a stage (named by
//! `args.stage`), one with `node` and `op` args an op (named by `args.op`, belonging to the
//! enclosing stage's step); a counter named `kv.units <group>` is a cache group's units; an event
//! whose category has a dot comes from an external component. Anything else this module does not
//! know is counted in [`Quality::unknown_events`]. Missing parents or peers (a truncated or dropped
//! event) never fail the summary: they are counted in [`Quality`].

use std::collections::BTreeMap;
use std::fmt;
use std::io::Read;
use std::path::Path;

use serde::{Deserialize, Serialize};

/// Bumped when a field changes meaning or goes away (adding a field does not bump it).
pub const SCHEMA_VERSION: u32 = 1;

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum SummaryError {
    #[error("{0}")]
    Io(String),
    /// Not JSON, or not the shape this crate writes.
    #[error("not an OpenInfer trace: {0}")]
    Format(String),
    /// The JSON ends inside the event array: the capture did not finish (the process died before
    /// closing it).
    #[error("the trace file ends early: the capture did not finish (no closing status record)")]
    Unfinalized,
}

/// Summarize the capture file at `path`.
pub fn summarize(path: &Path) -> Result<Summary, SummaryError> {
    let file = std::fs::File::open(path).map_err(|e| SummaryError::Io(format!("{}: {e}", path.display())))?;
    summarize_reader(std::io::BufReader::new(file))
}

/// Summarize a capture read from `reader` (the whole JSON document).
pub fn summarize_reader(reader: impl Read) -> Result<Summary, SummaryError> {
    read::summarize(reader)
}

/// Statistics of a set of values (see the module docs). The unit is in the name of the field
/// holding it.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct Stats<T> {
    pub count: u64,
    pub min: T,
    pub mean: f64,
    pub p50: T,
    pub p90: T,
    pub p99: T,
    pub max: T,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Summary {
    pub schema_version: u32,
    pub window: TimeWindow,
    pub quality: Quality,
    pub rounds: Rounds,
    pub cpu: Cpu,
    /// `None` without GPU spans (`gpu="none"`, or a device without GPU timing).
    pub gpu: Option<Gpu>,
    /// `None` without stage spans (GPU detail below `layer`).
    pub detail: Option<Detail>,
    /// `None` without engine request events (the `request` category off).
    pub requests: Option<Requests>,
    /// `None` without server events (`oi.Engine` rather than `oi.serve`, or `server` off).
    pub server: Option<Server>,
    pub counters: Counters,
}

/// The captured window. From the `trace.status` record; without it (a complete file another tool
/// wrote or edited), from the earliest start and latest end of any event.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct TimeWindow {
    pub start_ns: u64,
    pub end_ns: u64,
    pub duration_ns: u64,
    pub has_status: bool,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Quality {
    /// Events in the file, metadata and the status record excluded.
    pub events: u64,
    /// From the status record: events lost because a thread's buffer was full.
    pub dropped: u64,
    /// From the status record: events not written because the file reached `max_bytes` (the file
    /// is a clean prefix: everything after the first such event is missing).
    pub truncated: u64,
    /// Events with a built-in category but a name this module does not know (a newer writer, or
    /// a renamed event: tests require zero on captures this crate makes).
    pub unknown_events: u64,
    /// Events of external components (a category with a dot), by category.
    pub external_events: BTreeMap<String, u64>,
    /// Engine-thread spans with no enclosing round span (`decode B=<rows>`, `prefill`, `mixed`, or
    /// `idle`: the round's own span was dropped or truncated, or the window opened or closed
    /// between them).
    pub orphan_spans: u64,
    /// Device steps whose CPU side (`exec.submit` with `step` = k) and GPU side (the GPU spans with
    /// `step` = k) are not both present and complete (`gpu.h2d`, `gpu.graph B=<b>` or `gpu.eager`,
    /// `gpu.d2h`).
    pub unmatched_gpu_steps: u64,
    /// `None` without `gpu.clock` records.
    pub clock: Option<Clock>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Clock {
    pub calibrations: u64,
    /// `gpu.calibrate` spans: the engine is paused while it runs, outside any round.
    pub calibrate_ns: Stats<u64>,
    /// Largest `half_width_ns` of the `gpu.clock` records: the clock error of GPU times.
    pub max_half_width_ns: u64,
    /// Largest minus smallest `offset_ns` (0 with one calibration): the drift seen.
    pub offset_drift_ns: i64,
}

/// Scheduling rounds (`decode B=<rows>`, `prefill`, `mixed`, and `idle` spans on the engine thread).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Rounds {
    pub all: RoundKind,
    /// `idle` rounds: nothing ran on the device.
    pub idle: RoundKind,
    /// Device rounds with `t == b` (`decode B=<rows>`): one token per row.
    pub decode: RoundKind,
    /// Device rounds with `t != b` (`prefill` and `mixed`): prompt chunks, alone or mixed with
    /// decode rows.
    pub prefill: RoundKind,
    /// Decode rounds by bucket `b`, ascending.
    pub decode_buckets: Vec<Bucket>,
    /// Real rows (`engine.commit` `rows`) of all rounds per second of the window: in a decode-only
    /// capture the output tokens per second.
    pub committed_rows_per_s: f64,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct RoundKind {
    pub count: u64,
    pub duration_ns: Stats<u64>,
    pub total_ns: u64,
    /// `engine.commit` `rows`: the real rows (padding excluded); rounds without a commit span are
    /// left out of it.
    pub real_rows: Stats<u64>,
    /// The round's `t` arg: tokens of the (possibly padded) step; zero for idle rounds.
    pub tokens: Stats<u64>,
}

/// Decode rounds of one bucket.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Bucket {
    /// Rows of the bucket (the round's `b` arg).
    pub rows: u64,
    pub rounds: u64,
    pub real_rows: Stats<u64>,
    /// Real rows over bucket rows, summed over the bucket's rounds.
    pub fill_pct: f64,
    pub duration_ns: Stats<u64>,
    /// The GPU compute span (`gpu.graph B=<b>` / `gpu.eager`) of these rounds' device steps; count
    /// 0 without GPU spans.
    pub gpu_compute_ns: Stats<u64>,
}

/// Where the engine thread's time goes, by leaf phase.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Cpu {
    /// In this order, those present: `sched.decide`, `engine.admit`, `kv.evict` (inside
    /// `engine.admit`), `engine.lower`, `exec.stage`, `exec.submit`, `exec.wait`, `exec.read`,
    /// `engine.commit`. `exec.wait` is GPU time seen from the CPU.
    pub phases: Vec<Phase>,
    /// Round time outside every leaf phase (the leaves above but `kv.evict`, which is inside
    /// `engine.admit`): untraced engine code and gaps between phases.
    pub other: Phase,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Phase {
    pub name: String,
    /// The phase it is inside (`engine.admit` for `kv.evict`), for display.
    pub parent: Option<String>,
    /// Rounds with this phase (a round with several spans of it counts once; they are summed).
    pub count: u64,
    /// Over the rounds that have it, per round.
    pub duration_ns: Stats<u64>,
    pub total_ns: u64,
    /// `total_ns` over the total time of all rounds: the leaf shares and `other` add up to 100.
    pub share_pct: f64,
}

/// Device steps seen from the GPU (the `gpu stream 0` track).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Gpu {
    /// Device steps with GPU spans.
    pub steps: u64,
    pub graph_steps: u64,
    /// Steps launched node by node: their compute span includes the CPU's launch gaps.
    pub eager_steps: u64,
    pub h2d_ns: Stats<u64>,
    pub graph_ns: Stats<u64>,
    pub eager_ns: Stats<u64>,
    pub d2h_ns: Stats<u64>,
    /// From the start of `gpu.h2d` to the end of `gpu.d2h`.
    pub step_ns: Stats<u64>,
    /// Start of `gpu.h2d` minus start of `exec.submit` (same `step`); negative within the clock
    /// error is normal.
    pub launch_gap_ns: Stats<i64>,
    /// End of `exec.wait` minus end of `gpu.d2h`.
    pub wake_gap_ns: Stats<i64>,
    /// Union of the top-level GPU spans, clipped to the window, over the window.
    pub coverage_pct: f64,
    /// Per device round: its step's top-level GPU spans (matched by `step`) over the round.
    pub round_busy_pct: Stats<f64>,
    /// Per device round: the round minus the union of the leaf CPU phases without `exec.wait`
    /// and its step's top-level GPU spans, all clipped to the round (the acceptance measure of
    /// design.md 7.8).
    pub unexplained_ns: Stats<u64>,
    pub unexplained_pct: Stats<f64>,
}

/// GPU time by stage (layer) and, at op detail, by op kind and node.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Detail {
    /// `"layer"` or `"op"` (op spans present).
    pub level: String,
    /// One table per kind of step present, decode first: decode (`t == b` in the compute span's
    /// args) and prefill (`t != b`).
    pub tables: Vec<DetailTable>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct DetailTable {
    /// `"decode"` or `"prefill"`.
    pub kind: String,
    /// Whole steps (both copies recorded) of this kind with stage spans.
    pub steps: u64,
    /// Sum of their compute spans: the denominator of the shares.
    pub compute_ns: u64,
    /// In `group` order.
    pub stages: Vec<StageRow>,
    /// By total time, largest first; empty at layer detail.
    pub ops: Vec<OpRow>,
    /// The ten nodes with the largest total time; empty at layer detail.
    pub top_nodes: Vec<NodeRow>,
    /// Per step, sum of the stage spans minus the compute span (zero when the stages tile it).
    pub tiling_ns: Stats<i64>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct StageRow {
    pub group: u64,
    /// The stage (`root` for the unscoped root level).
    pub name: String,
    pub per_step_ns: Stats<u64>,
    pub total_ns: u64,
    pub share_pct: f64,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct OpRow {
    pub op: String,
    /// Nodes of this op kind in one step.
    pub nodes: u64,
    /// Per step, the sum over its nodes.
    pub per_step_ns: Stats<u64>,
    pub total_ns: u64,
    pub share_pct: f64,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct NodeRow {
    pub node: u64,
    pub op: String,
    pub scope: String,
    pub per_step_ns: Stats<u64>,
    pub total_ns: u64,
    pub share_pct: f64,
}

/// Requests seen on the engine (`request` tracks). A metric uses the requests whose own two ends
/// are in the window: queue time and TTFT need the start (`request` b) and their event; latency,
/// TPOT, output tokens and finish reasons need both the start and the end (`request` e).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Requests {
    /// Requests with both ends in the window, by finish reason (the `finish` tag of `request` e).
    pub finish: BTreeMap<String, u64>,
    pub complete: u64,
    pub incomplete: Incomplete,
    pub completed_per_s: f64,
    /// Output tokens of complete requests per second of the window.
    pub output_tokens_per_s: f64,
    /// Start to the first `request.admitted`.
    pub queue_ns: Stats<u64>,
    /// Start to `request.first_token` (the first sampled token, reasoning or EOS included).
    pub ttft_ns: Stats<u64>,
    /// (End - first token) / (tokens - 1), for complete, not cancelled requests with tokens > 1;
    /// preemption pauses included.
    pub tpot_ns: Stats<u64>,
    /// Start to end, complete requests that were not cancelled.
    pub latency_ns: Stats<u64>,
    /// `prompt_tokens` of `request` b.
    pub prompt_tokens: Stats<u64>,
    /// `cached` of the first `request.admitted`: prompt tokens served by the prefix cache.
    pub cached_tokens: Stats<u64>,
    /// Sum of cached tokens over sum of prompt tokens, requests with both.
    pub prefix_hit_pct: f64,
    /// `tokens` of `request` e, complete requests that were not cancelled.
    pub output_tokens: Stats<u64>,
    /// `request.preempted` events, and the requests with at least one.
    pub preemptions: u64,
    pub preempted_requests: u64,
}

/// Request tracks without both ends in the window.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Incomplete {
    /// Started in the window, still running at its end.
    pub start_only: u64,
    /// Started before the window, ended in it.
    pub end_only: u64,
    /// Only events in between (admitted, first token, preempted) were seen.
    pub middle_only: u64,
}

/// Requests seen by the HTTP server (`http.*`, only under `oi.serve`). Same rule: a metric uses the
/// requests whose own two events are in the window.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Server {
    /// `http.received` events.
    pub received: u64,
    /// With both `http.received` and `http.done`.
    pub complete: u64,
    /// Chat requests (`http.received` `chat`).
    pub chat: u64,
    /// `http.received` to `http.first_content` (the first non-empty content chunk: a request that
    /// produced only reasoning has none and is left out).
    pub ttft_ns: Stats<u64>,
    /// `http.received` to `http.done`, requests the engine did not report as cancelled.
    pub latency_ns: Stats<u64>,
    /// `http.received` to `http.submitted`: template, tokenizer, admission checks.
    pub prep_ns: Stats<u64>,
    pub template_ns: Stats<u64>,
    pub tokenize_ns: Stats<u64>,
    /// `request.first_token` to `http.first_content`: on reasoning models, the thinking.
    pub first_token_to_content_ns: Stats<u64>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Counters {
    /// By cache group (`kv.units <group>`), over the samples (one per round, not time-weighted).
    pub kv_units: BTreeMap<String, KvGroup>,
    /// `requests` counter samples; count 0 without them.
    pub waiting: Stats<u64>,
    pub running: Stats<u64>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct KvGroup {
    pub free: Stats<u64>,
    pub evictable: Stats<u64>,
    /// `kv.evict` spans of this group (`group` arg), their units and time.
    pub evictions: u64,
    pub evicted_units: u64,
    pub evict_ns: Stats<u64>,
}

mod read;
mod report;
#[cfg(test)]
mod tests;
