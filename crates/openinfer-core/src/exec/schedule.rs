//! Multi-stream dependency analysis: done once per graph, shared by memory planning and execution.
//!
//! Stream 0 is always `"main"` (`Rank::stream()`). Other logical streams are numbered `1, 2, ...`
//! in order of first appearance in `graph.nodes()`.
//!
//! A single forward scan in trace order collects every node's dependencies:
//! - explicit control edges (`node.after`)
//! - same-stream program order (`tail[s]`)
//! - activation producers (including through views)
//! - cache hazards: RAW/WAW against the last writer of each cache tensor, WAR against the last
//!   reader on every stream since that write (cache outputs are treated as read-write)
//! - communication order: all communicating ops (`node.comm.is_some()`, including placement
//!   transfers) are serialized by `last_comm`
//!
//! Each node gets vector clocks `begin[n]` and `done[n]` over all streams. Node `u` completes
//! before node `v` starts if and only if `done[u] <= begin[v]` componentwise.

use std::collections::HashMap;

use openinfer_api::graph::{Graph, TensorId, TensorKind, MAIN_STREAM};

/// Vector timestamp indexed by stream id (`0` is `"main"`).
pub type Clock = Vec<u32>;

/// Componentwise `a <= b` across every stream.
pub fn clock_le(a: &[u32], b: &[u32]) -> bool {
    a.iter().zip(b).all(|(x, y)| x <= y)
}

/// Componentwise `dst[s] = max(dst[s], src[s])`.
pub fn clock_max_into(dst: &mut [u32], src: &[u32]) {
    for (d, &s) in dst.iter_mut().zip(src) {
        *d = (*d).max(s);
    }
}

/// Componentwise `dst[s] = min(dst[s], src[s])`.
pub fn clock_min_into(dst: &mut [u32], src: &[u32]) {
    for (d, &s) in dst.iter_mut().zip(src) {
        *d = (*d).min(s);
    }
}

/// Analyzed multi-stream schedule of one validated [`Graph`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Schedule {
    /// Logical stream names in assigned order; index 0 is always `"main"`.
    pub streams: Vec<String>,
    /// Assigned stream id of each node (`0..streams.len()`).
    pub node_stream: Vec<usize>,
    /// Per-node start vector clock.
    pub begin: Vec<Clock>,
    /// Per-node completion vector clock (`begin[n]` with `done[n][s] += 1`).
    pub done: Vec<Clock>,
    /// External-stream predecessor node indices each node must wait on before launching.
    pub waits: Vec<Vec<usize>>,
    /// Event index to record after each node launches (`None` if no other stream waits on it).
    pub record_event: Vec<Option<usize>>,
    /// Event indices each node waits on before launching (parallel to `waits`).
    pub wait_events: Vec<Vec<usize>>,
    /// Total number of node events to allocate (`0..node_events`).
    pub node_events: usize,
    /// Virtual sink vector clock (join of every stream's tail).
    pub sink: Clock,
}

impl Schedule {
    /// Whether `graph` uses any stream other than `"main"`.
    pub fn uses_multi_stream(graph: &Graph) -> bool {
        graph.nodes().iter().any(|n| n.stream != MAIN_STREAM)
    }

    /// Analyze `graph` in one pass over its nodes.
    pub fn new(graph: &Graph) -> Self {
        let nodes = graph.nodes();
        let tensors = graph.tensors();

        // Assign stream ids: 0 is always "main", others in order of first appearance.
        let mut streams = vec![MAIN_STREAM.to_owned()];
        let mut stream_ids: HashMap<&str, usize> = HashMap::new();
        stream_ids.insert(MAIN_STREAM, 0);
        let mut node_stream = Vec::with_capacity(nodes.len());
        for node in nodes {
            let id = match stream_ids.get(node.stream.as_str()) {
                Some(&id) => id,
                None => {
                    let id = streams.len();
                    streams.push(node.stream.clone());
                    stream_ids.insert(node.stream.as_str(), id);
                    id
                }
            };
            node_stream.push(id);
        }
        let num_streams = streams.len();

        let mut begin: Vec<Clock> = Vec::with_capacity(nodes.len());
        let mut done: Vec<Clock> = Vec::with_capacity(nodes.len());
        let mut waits: Vec<Vec<usize>> = Vec::with_capacity(nodes.len());

        let mut tails: Vec<Option<usize>> = vec![None; num_streams];
        let mut last_comm: Option<usize> = None;
        let mut writer: HashMap<TensorId, usize> = HashMap::new();
        let mut readers: HashMap<TensorId, HashMap<usize, usize>> = HashMap::new();

        for (n, node) in nodes.iter().enumerate() {
            let s = node_stream[n];
            let mut pred: Vec<usize> = Vec::with_capacity(node.after.len() + node.inputs.len() + 2);
            pred.extend_from_slice(&node.after);
            if let Some(t) = tails[s] {
                pred.push(t);
            }

            let mut read_caches: Vec<TensorId> = Vec::new();
            for &id in &node.inputs {
                let r = graph.root(id);
                match tensors[r].kind {
                    TensorKind::Activation { producer } => pred.push(producer),
                    TensorKind::Cache { .. } if !read_caches.contains(&r) => read_caches.push(r),
                    _ => {}
                }
            }
            let mut write_caches: Vec<TensorId> = Vec::new();
            for &id in &node.outputs {
                if matches!(tensors[id].kind, TensorKind::Cache { .. }) && !write_caches.contains(&id) {
                    write_caches.push(id);
                }
            }

            // Cache hazards: RAW/WAW against the most recent writer, WAR against readers on all streams.
            for &c in read_caches.iter().chain(&write_caches) {
                if let Some(&w) = writer.get(&c) {
                    pred.push(w);
                }
            }
            for &c in &write_caches {
                if let Some(by_stream) = readers.get(&c) {
                    pred.extend(by_stream.values().copied());
                }
            }
            if node.comm.is_some() {
                if let Some(lc) = last_comm {
                    pred.push(lc);
                }
            }

            let mut b = vec![0u32; num_streams];
            for &p in &pred {
                clock_max_into(&mut b, &done[p]);
            }
            let mut d = b.clone();
            d[s] += 1;

            // Minimal cross-stream waits: latest predecessor per external stream not already
            // satisfied by this stream's tail or another waited-on predecessor.
            let mut best_by_stream: Vec<Option<usize>> = vec![None; num_streams];
            for &p in &pred {
                let sp = node_stream[p];
                if sp != s {
                    best_by_stream[sp] = Some(best_by_stream[sp].map_or(p, |cur| cur.max(p)));
                }
            }
            let mut node_waits: Vec<usize> = best_by_stream
                .into_iter()
                .flatten()
                .filter(|&p| {
                    let sp = node_stream[p];
                    tails[s].is_none_or(|t| done[t][sp] < done[p][sp])
                })
                .collect();
            if node_waits.len() > 1 {
                let raw = node_waits.clone();
                node_waits.retain(|&p| {
                    let sp = node_stream[p];
                    !raw.iter().any(|&q| q != p && done[q][sp] >= done[p][sp])
                });
            }
            node_waits.sort_unstable();

            begin.push(b);
            done.push(d);
            waits.push(node_waits);

            // Update tracking state after collecting all dependencies for this node.
            tails[s] = Some(n);
            if node.comm.is_some() {
                last_comm = Some(n);
            }
            for &c in &write_caches {
                writer.insert(c, n);
                readers.remove(&c);
            }
            for &c in &read_caches {
                if !write_caches.contains(&c) {
                    readers.entry(c).or_default().insert(s, n);
                }
            }
        }

        // One shared event per producer node waited on by at least one external stream.
        let mut record_event: Vec<Option<usize>> = vec![None; nodes.len()];
        let mut node_events = 0usize;
        for w in &waits {
            for &p in w {
                if record_event[p].is_none() {
                    record_event[p] = Some(node_events);
                    node_events += 1;
                }
            }
        }
        let wait_events: Vec<Vec<usize>> =
            waits.iter().map(|w| w.iter().map(|&p| record_event[p].expect("assigned")).collect()).collect();

        // Virtual sink: joins all stream tails.
        let mut sink = vec![0u32; num_streams];
        for t in tails.iter().flatten() {
            clock_max_into(&mut sink, &done[*t]);
        }

        Self { streams, node_stream, begin, done, waits, record_event, wait_events, node_events, sink }
    }

    /// Whether the graph uses any secondary stream besides `"main"`.
    pub fn is_multi_stream(&self) -> bool {
        self.streams.len() > 1
    }

    /// Number of streams, including `"main"` (at least 1).
    pub fn stream_count(&self) -> usize {
        self.streams.len()
    }

    /// Completion vector of post-join graph output reads on stream 0.
    pub fn output_done(&self) -> Clock {
        let mut c = self.sink.clone();
        c[0] += 1;
        c
    }
}
