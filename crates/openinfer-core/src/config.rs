//! The archive: what `oi.Engine` describes, what `save()` writes and what the serving worker
//! reads. One JSON object:
//!
//! ```json
//! {"version": 1, "openinfer_version": "0.1.0",
//!  "model": {"graph": {...}, "cache": {...}, "manifest": {...}, "checkpoint": "/abs/path"},
//!  "engine": {"memory": 13958643712, "max_seq_len": 4096, "max_tokens": 2048, "max_rows": 16,
//!             "scheduler": {"component": "split", "decode_streak": 8},
//!             "kv": {"component": "kv_manager", "state_units": 48, "index": {"component": "hash"},
//!                    "checkpoints": {"per_request": 2, "spacing": 256}},
//!             "executor": {"component": "serial", "decode_buckets": null}},
//!  "trace": null, "serve": null}
//! ```
//!
//! [`resolve`] parses it with the registry, fills in every default and checks everything that
//! can be checked without the device or the checkpoint files: the components and their
//! parameters, the engine's limits, the graph, cache spec and weight manifest and how they fit
//! together, and the trace spec. Serializing [`Resolved::archive`] gives the resolved form that
//! archives store (defaults included; derived ones such as `state_units` stay `null`). The device
//! and the parent process are not part of an archive. `serve` belongs to the server and is kept
//! as given here.

use std::collections::BTreeMap;
use std::path::PathBuf;

use openinfer_api::cache::CacheSpec;
use openinfer_api::comm::{check_order, GroupTable};
use openinfer_api::graph::Graph;
use openinfer_api::registry::{self, ConfigError, Env, Registry, Slot};
use openinfer_api::weights::WeightManifest;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::engine::components::{
    default_executor, default_kv, default_scheduler, message, ExecutorSlot, KvSlot, SchedulerSlot,
};
use crate::engine::device::check_graph;
use crate::trace::CaptureSpec;

/// The archive format this build reads and writes.
pub const ARCHIVE_VERSION: u32 = 1;

/// An archive as parsed. See the module docs.
#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Archive {
    pub version: u32,
    /// The OpenInfer version that resolved it last.
    #[serde(default)]
    pub openinfer_version: Option<String>,
    pub model: ModelSource,
    pub engine: EngineSpec,
    /// An `oi.Trace` spec armed when the engine is ready.
    #[serde(default)]
    pub trace: Option<Value>,
    /// The server's settings (read by the worker).
    #[serde(default)]
    pub serve: Option<Value>,
}

/// The model as an archive holds it: the traced graph, its cache spec and weight manifest (their
/// own JSON formats, kept as values) and the checkpoint's absolute path.
#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelSource {
    pub graph: Value,
    /// Another graph of the model, for steps in which some row has more than one token.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prefill: Option<Value>,
    pub cache: Value,
    pub manifest: Value,
    pub checkpoint: PathBuf,
}

/// The root of the engine's config tree. A plain struct, not a component: the engine is the
/// kernel's coordinator. Its factory is [`crate::engine::build_engine`].
#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EngineSpec {
    /// Bytes of device memory: communicators, weights, activations, inputs, then the cache pools.
    pub memory: u64,
    /// Longest request (prompt and output).
    pub max_seq_len: u32,
    /// Most tokens in one step (`T`).
    #[serde(default = "default_max_tokens")]
    pub max_tokens: u32,
    /// Most rows (sequences) in one step (`B`).
    #[serde(default = "default_max_rows")]
    pub max_rows: u32,
    #[serde(default = "default_scheduler")]
    pub scheduler: Slot<SchedulerSlot>,
    #[serde(default = "default_kv")]
    pub kv: Slot<KvSlot>,
    #[serde(default = "default_executor")]
    pub executor: Slot<ExecutorSlot>,
}

fn default_max_tokens() -> u32 {
    2048
}

fn default_max_rows() -> u32 {
    64
}

/// The model, parsed.
#[derive(Debug)]
pub struct Model {
    pub graph: Graph,
    pub prefill: Option<Graph>,
    pub cache: CacheSpec,
    pub manifest: WeightManifest,
    pub checkpoint: PathBuf,
}

impl Model {
    pub fn graphs(&self) -> impl Iterator<Item = &Graph> {
        std::iter::once(&self.graph).chain(&self.prefill)
    }
}

/// A checked archive, ready to build ([`crate::engine::build_engine`]).
#[derive(Debug)]
pub struct Resolved {
    /// Every default filled in; `openinfer_version` set to this build's.
    pub archive: Archive,
    pub model: Model,
    pub trace: Option<CaptureSpec>,
}

/// [`resolve_with`] the components registered in this binary.
pub fn resolve(text: &str) -> Result<Resolved, ConfigError> {
    let registry = Registry::global().map_err(|e| at("", e))?;
    resolve_with(registry, text)
}

/// Parse and check an archive with `registry`. Errors carry the path of what is wrong:
/// `engine.kv.index: unknown component "radx" for slot prefix_index; registered: hash, none`.
pub fn resolve_with(registry: &Registry, text: &str) -> Result<Resolved, ConfigError> {
    #[derive(Deserialize)]
    struct VersionOnly {
        version: Option<Value>,
    }
    // the version first, so a newer archive fails on it rather than on a field this build lacks
    let VersionOnly { version } = serde_json::from_str(text).map_err(|e| at("", e))?;
    match version {
        Some(v) if v == ARCHIVE_VERSION => {}
        Some(v) => {
            return Err(at("version", format!("archive version {v} is not supported (expected {ARCHIVE_VERSION})")))
        }
        None => return Err(at("version", "missing (an OpenInfer archive starts with {\"version\": 1, ...})")),
    }
    let mut archive: Archive = registry::parse_str(registry, text)?;

    let source = &archive.model;
    let graph = Graph::from_json(&source.graph.to_string()).map_err(|e| at("model.graph", e))?;
    let cache = CacheSpec::from_json(&source.cache.to_string()).map_err(|e| at("model.cache", e))?;
    let manifest = WeightManifest::from_json(&source.manifest.to_string()).map_err(|e| at("model.manifest", e))?;
    graph.resolve_caches(&cache).map_err(|e| at("model.graph", e))?;
    let can = check_graph(&graph).map_err(|e| at("model.graph", message(e)))?;
    let prefill = source.prefill.as_ref().map(|g| Graph::from_json(&g.to_string())).transpose();
    let prefill = prefill.map_err(|e| at("model.prefill", e))?;
    if let Some(prefill) = &prefill {
        prefill.resolve_caches(&cache).map_err(|e| at("model.prefill", e))?;
        if check_graph(prefill).map_err(|e| at("model.prefill", message(e)))? != can {
            return Err(at("model.prefill", "samples in another way than model.graph"));
        }
        for (name, id) in prefill.inputs() {
            let Some((_, other)) = graph.inputs().find(|(n, _)| *n == name) else { continue };
            let (a, b) = (&prefill.tensors()[id], &graph.tensors()[other]);
            if (&a.shape, a.dtype, &a.kind) != (&b.shape, b.dtype, &b.kind) {
                return Err(at("model.prefill", format!("input {name:?} is another one in model.graph")));
            }
        }
    }
    let trace = archive
        .trace
        .as_ref()
        .map(|v| CaptureSpec::from_json(&v.to_string()))
        .transpose()
        .map_err(|e| at("trace", e))?;

    let e = &archive.engine;
    if e.max_seq_len < 2 {
        return Err(at("engine.max_seq_len", "must be at least 2"));
    }
    for (name, value) in
        [("max_tokens", u64::from(e.max_tokens)), ("max_rows", u64::from(e.max_rows)), ("memory", e.memory)]
    {
        if value == 0 {
            return Err(at(&format!("engine.{name}"), "must be positive"));
        }
    }
    let env = Env::new(&graph, &cache, e.max_seq_len, e.max_tokens, e.max_rows, e.memory);
    let roots: [(&str, &dyn registry::Node); 3] =
        [("engine.scheduler", &e.scheduler), ("engine.kv", &e.kv), ("engine.executor", &e.executor)];
    registry::check(&roots, &env, &provided())?;

    archive.openinfer_version = Some(env!("CARGO_PKG_VERSION").to_owned());
    let model = Model { graph, prefill, cache, manifest, checkpoint: archive.model.checkpoint.clone() };
    Ok(Resolved { archive, model, trace })
}

/// Capabilities of this build that components may need.
fn provided() -> Vec<&'static str> {
    let mut caps = Vec::new();
    if cfg!(feature = "cuda") {
        caps.push("feature.cuda");
    }
    caps
}

fn at(path: &str, message: impl ToString) -> ConfigError {
    ConfigError { path: path.to_owned(), message: message.to_string() }
}

/// Check that archives (by rank) can be one engine: every rank runs the steps the first one makes, so
/// it must understand them, and none may wait in a communicating op for a rank that does not come.
pub fn check_ranks(ranks: &[&Resolved], table: &GroupTable) -> Result<(), String> {
    let Some((first, others)) = ranks.split_first() else { return Err("no ranks".into()) };
    let cache = |r: &Resolved| {
        let groups = r.model.cache.groups().iter().map(|g| format!("{:?}: {:?}", g.name, g.kind));
        groups.collect::<Vec<_>>()
    };
    let inputs = |r: &Resolved| -> BTreeMap<String, String> {
        let of = |graph: &Graph| -> Vec<(String, String)> {
            let one = |(name, id): (&str, usize)| {
                let t = &graph.tensors()[id];
                let shape: Vec<String> = t.shape.iter().map(|d| d.to_string()).collect();
                (name.to_owned(), format!("{} [{}]", t.dtype, shape.join(", ")))
            };
            graph.inputs().map(one).collect()
        };
        r.model.graphs().flat_map(of).collect()
    };
    let (want, given) = (cache(first), inputs(first));
    for (r, other) in others.iter().enumerate().map(|(r, o)| (r + 1, o)) {
        if cache(other) != want {
            return Err(format!(
                "the ranks need the same cache groups: rank 0 has {want:?}, rank {r} {:?}",
                cache(other)
            ));
        }
        for (name, what) in inputs(other) {
            match given.get(&name) {
                Some(there) if *there == what => {}
                Some(there) => return Err(format!("input {name:?} is {there} on rank 0 and {what} on rank {r}")),
                None => return Err(format!("rank {r} reads input {name:?}, which rank 0 does not")),
            }
        }
    }
    let graphs: Vec<&Graph> = ranks.iter().map(|r| &r.model.graph).collect();
    check_order(&graphs, table).map_err(|e| e.to_string())?;
    let prefill: Vec<&Graph> = ranks.iter().filter_map(|r| r.model.prefill.as_ref()).collect();
    match prefill.len() {
        0 => Ok(()),
        n if n == ranks.len() => check_order(&prefill, table).map_err(|e| format!("prefill: {e}")),
        n => Err(format!("{n} of {} ranks have a graph of their own for prefill", ranks.len())),
    }
}

#[cfg(test)]
mod tests;
