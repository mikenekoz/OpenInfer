//! The archive: what `oi.Engine` describes, what `save()` writes and what the serving worker
//! reads. One JSON object:
//!
//! ```json
//! {"version": 2, "openinfer_version": "0.1.0",
//!  "model": {"entries": [{"name": "forward", "graph": {...}, "chunkable": true,
//!                         "positions": "append", "args": []}],
//!            "cache": {...}, "manifest": {...}, "checkpoint": "/abs/path"},
//!  "engine": {"memory": 13958643712, "max_seq_len": 4096, "max_tokens": 2048, "max_rows": 16,
//!             "scheduler": {"component": "split", "loop_streak": 8},
//!             "kv": {"component": "kv_manager", "state_units": 48, "index": {"component": "hash"},
//!                    "checkpoints": {"per_request": 2, "spacing": 256}},
//!             "executor": {"component": "serial", "buckets": null}},
//!  "trace": null, "serve": null}
//! ```
//!
//! [`resolve`] parses it with the registry, fills in every default and checks everything that
//! can be checked without the device or the checkpoint files: the components and their
//! parameters, the engine's limits, the entry graphs, cache spec and weight manifest and how they
//! fit together, and the trace spec. Serializing [`Resolved::archive`] gives the resolved form
//! that archives store (defaults included; derived ones such as `state_units` stay `null`). The
//! device and the parent process are not part of an archive. `serve` belongs to the server and is
//! kept as given here.

use std::collections::{BTreeMap, HashSet};
use std::path::PathBuf;

use openinfer_api::cache::{CacheSpec, GroupKind};
use openinfer_api::comm::{check_order, GroupTable};
use openinfer_api::graph::{Graph, Sym, TensorKind};
use openinfer_api::registry::{self, ConfigError, Env, Registry, Slot};
use openinfer_api::weights::WeightManifest;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::engine::components::{
    default_executor, default_kv, default_scheduler, message, ExecutorSlot, KvSlot, SchedulerSlot,
};
use crate::engine::device::{check_graph, page_writes};
use crate::engine::lower::{cache_input, NEXT_IDS};
use crate::engine::DeviceCapabilities;
use crate::trace::CaptureSpec;

/// The archive format this build reads and writes.
pub const ARCHIVE_VERSION: u32 = 2;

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

/// How an entry's token positions relate to the sequence's computed prefix.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Positions {
    /// Continues the sequence from its computed length.
    #[default]
    Append,
    /// Reuses positions already computed by an earlier operation.
    Reuse,
}

/// One model entry as an archive holds it.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EntrySource {
    pub name: String,
    pub graph: Value,
    #[serde(default = "default_chunkable")]
    pub chunkable: bool,
    #[serde(default)]
    pub positions: Positions,
    /// Override the default sharing policy of the prompt or loop.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prefix_cache: Option<bool>,
    /// Derived on resolution for the Python planner. A loop never writes prompt checkpoints.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub loop_only: bool,
    /// Supply private writable slots when revisiting existing positions.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub rewrite_kv: bool,
    /// Extra `step.input` names for intermediate tensors passed from earlier entries.
    #[serde(default)]
    pub args: Vec<String>,
}

fn default_chunkable() -> bool {
    true
}

/// The model as an archive holds it: its ordered entries, its cache spec and weight manifest
/// (their own JSON formats, kept as values) and the checkpoint's absolute path.
#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelSource {
    pub entries: Vec<EntrySource>,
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

/// One entry of a model, parsed.
#[derive(Clone, Debug)]
pub struct Entry {
    pub name: String,
    pub graph: Graph,
    pub chunkable: bool,
    pub positions: Positions,
    pub prefix_cache: Option<bool>,
    pub rewrite_kv: bool,
    pub args: Vec<String>,
}

impl Entry {
    /// Whether this entry produces sampled token ids (`oi.next_ids`).
    pub fn samples(&self) -> bool {
        self.graph.outputs().contains_key(NEXT_IDS)
    }

    /// Check the entry's own cache bindings before any request can launch upstream work.
    fn prefix_loop_only(&self, cache: &CacheSpec, locals: &[&str]) -> Result<bool, ConfigError> {
        if self.prefix_cache != Some(true) {
            return Ok(false);
        }
        let inputs: HashSet<_> = self.graph.inputs().map(|(name, _)| name).collect();
        let writes = page_writes(&self.graph, cache.groups());
        let mut loop_only = false;
        for group in cache.groups() {
            let name = &group.name;
            let missing = |binding: &str| {
                at(
                    "model.entries",
                    format!("entry {:?}: prefix_cache requires {binding} for group {name:?}", self.name),
                )
            };
            match group.kind {
                GroupKind::Paged { .. } if !writes.contains(name.as_str()) => {
                    return Err(missing("a cache write"));
                }
                GroupKind::State { .. }
                    if !locals.contains(&name.as_str())
                        && !inputs.contains(cache_input(name, "ckpt_slots").as_str()) =>
                {
                    if !self.samples() || !inputs.contains(cache_input(name, "out_slots").as_str()) {
                        return Err(missing("ckpt_slots"));
                    }
                    loop_only = true;
                }
                _ => {}
            }
        }
        Ok(loop_only)
    }
}

/// The model, parsed.
#[derive(Debug)]
pub struct Model {
    pub entries: Vec<Entry>,
    pub cache: CacheSpec,
    pub manifest: WeightManifest,
    pub checkpoint: PathBuf,
}

impl Model {
    pub fn graphs(&self) -> impl Iterator<Item = &Graph> {
        self.entries.iter().map(|e| &e.graph)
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
    // the version first, so an older or newer archive fails on it rather than on a field this build lacks
    let VersionOnly { version } = serde_json::from_str(text).map_err(|e| at("", e))?;
    match version {
        Some(v) if v == ARCHIVE_VERSION => {}
        Some(v) => {
            return Err(at(
                "version",
                format!(
                    "archive version {v} is not supported (expected {ARCHIVE_VERSION}): \
                     export the engine again from Python"
                ),
            ));
        }
        None => {
            return Err(at(
                "version",
                format!("missing (an OpenInfer archive starts with {{\"version\": {ARCHIVE_VERSION}, ...}})"),
            ));
        }
    }
    let mut archive: Archive = registry::parse_str(registry, text)?;

    let source = &archive.model;
    if source.entries.is_empty() {
        return Err(at("model.entries", "must have at least one entry"));
    }
    let cache = CacheSpec::from_json(&source.cache.to_string()).map_err(|e| at("model.cache", e))?;
    let manifest = WeightManifest::from_json(&source.manifest.to_string()).map_err(|e| at("model.manifest", e))?;

    let mut entries: Vec<Entry> = Vec::with_capacity(source.entries.len());
    let mut names = HashSet::new();
    let mut sampling: Option<(usize, DeviceCapabilities)> = None;
    let mut seen_inputs: BTreeMap<String, (usize, usize)> = BTreeMap::new();
    let mut seen_weights: BTreeMap<String, (usize, usize)> = BTreeMap::new();

    for (i, entry_src) in source.entries.iter().enumerate() {
        let path = format!("model.entries[{i}]");
        if entry_src.name.is_empty() {
            return Err(at(&format!("{path}.name"), "entry name must not be empty"));
        }
        if !names.insert(entry_src.name.as_str()) {
            return Err(at(&format!("{path}.name"), format!("duplicate entry name {:?}", entry_src.name)));
        }
        let graph_path = format!("{path}.graph");
        let graph = Graph::from_json(&entry_src.graph.to_string()).map_err(|e| at(&graph_path, e))?;
        graph.resolve_caches(&cache).map_err(|e| at(&graph_path, e))?;
        if let Some(caps) = check_graph(&graph).map_err(|e| at(&graph_path, message(e)))? {
            match sampling {
                None => sampling = Some((i, caps)),
                Some((first, want)) if caps != want => {
                    return Err(at(&path, format!("samples in another way than model.entries[{first}]")));
                }
                Some(_) => {}
            }
        }
        let args_path = format!("{path}.args");
        let mut seen_args = HashSet::new();
        for arg in &entry_src.args {
            if arg.is_empty() {
                return Err(at(&args_path, "argument name must not be empty"));
            }
            if arg.starts_with("oi.") {
                return Err(at(&args_path, format!("argument {arg:?} cannot start with \"oi.\"")));
            }
            if !seen_args.insert(arg.as_str()) {
                return Err(at(&args_path, format!("duplicate argument {arg:?}")));
            }
            let Some((_, id)) = graph.inputs().find(|(n, _)| n == arg) else {
                return Err(at(&args_path, format!("argument {arg:?} is not an input of {graph_path}")));
            };
            match &graph.tensors()[id].kind {
                TensorKind::Input { fill: Some(fill), .. } if fill.per == Sym::T && fill.axis == 0 => {}
                _ => {
                    return Err(at(&args_path, format!("argument {arg:?} must be a step.input with shape [T, ...]")));
                }
            }
        }
        match entry_src.positions {
            Positions::Append if entry_src.rewrite_kv => {
                return Err(at(&path, "rewrite_kv requires positions='reuse'"));
            }
            Positions::Reuse if entry_src.prefix_cache.is_some() => {
                return Err(at(&path, "prefix_cache applies to entries with positions='append'"));
            }
            Positions::Reuse if entry_src.args.len() != 1 => {
                return Err(at(&args_path, "a position-reusing entry requires one intermediate tensor"));
            }
            Positions::Append if !entry_src.args.is_empty() => {
                return Err(at(&args_path, "an append entry cannot consume an intermediate tensor"));
            }
            _ => {}
        }
        for (name, id) in graph.inputs() {
            let t = &graph.tensors()[id];
            if let Some(&(prev, prev_id)) = seen_inputs.get(name) {
                let prev_t = &entries[prev].graph.tensors()[prev_id];
                if (&t.shape, t.dtype, &t.kind) != (&prev_t.shape, prev_t.dtype, &prev_t.kind) {
                    return Err(at(&path, format!("input {name:?} is another one in model.entries[{prev}]")));
                }
            } else {
                seen_inputs.insert(name.to_owned(), (i, id));
            }
        }
        for (name, id) in graph.weights() {
            let t = &graph.tensors()[id];
            if let Some(&(prev, prev_id)) = seen_weights.get(name) {
                let prev_t = &entries[prev].graph.tensors()[prev_id];
                if (&t.shape, t.dtype) != (&prev_t.shape, prev_t.dtype) {
                    return Err(at(&path, format!("weight {name:?} is another one in model.entries[{prev}]")));
                }
            } else {
                seen_weights.insert(name.to_owned(), (i, id));
            }
        }
        entries.push(Entry {
            name: entry_src.name.clone(),
            graph,
            chunkable: entry_src.chunkable,
            positions: entry_src.positions,
            prefix_cache: entry_src.prefix_cache,
            rewrite_kv: entry_src.rewrite_kv,
            args: entry_src.args.clone(),
        });
    }
    if sampling.is_none() {
        return Err(at("model.entries", format!("must have at least one sampling entry returning {NEXT_IDS:?}")));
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
    let others: Vec<_> = entries[1..].iter().map(|e| &e.graph).collect();
    let locals: Vec<_> = entries
        .iter()
        .filter(|e| e.positions == Positions::Reuse)
        .flat_map(|e| e.graph.inputs())
        .filter_map(|(name, _)| name.strip_prefix("oi.cache.")?.strip_suffix(".out_slots"))
        .collect();
    for entry in entries.iter().filter(|e| e.positions == Positions::Append && e.prefix_cache.unwrap_or(e.chunkable)) {
        for group in &locals {
            let slots = format!("oi.cache.{group}.out_slots");
            if entry.graph.inputs().any(|(name, _)| name == slots) {
                return Err(at("model.entries", format!(
                    "entry {:?} writes local state {group:?} while sharing prefixes; use separate groups for prefix and local state",
                    entry.name)));
            }
        }
    }
    for (source, entry) in archive.model.entries.iter_mut().zip(&entries) {
        source.loop_only = entry.prefix_loop_only(&cache, &locals)?;
    }
    let mut env = Env::new(&entries[0].graph, &cache, e.max_seq_len, e.max_tokens, e.max_rows, e.memory);
    env.additional_graphs = &others;
    env.local_states = &locals;
    let roots: [(&str, &dyn registry::Node); 3] =
        [("engine.scheduler", &e.scheduler), ("engine.kv", &e.kv), ("engine.executor", &e.executor)];
    registry::check(&roots, &env, &provided())?;

    archive.openinfer_version = Some(env!("CARGO_PKG_VERSION").to_owned());
    let model = Model { entries, cache, manifest, checkpoint: archive.model.checkpoint.clone() };
    Ok(Resolved { archive, model, trace })
}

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
    let graph_inputs = |graph: &Graph| -> BTreeMap<String, String> {
        let one = |(name, id): (&str, usize)| {
            let t = &graph.tensors()[id];
            let shape: Vec<String> = t.shape.iter().map(|d| d.to_string()).collect();
            (name.to_owned(), format!("{} [{}]", t.dtype, shape.join(", ")))
        };
        graph.inputs().map(one).collect()
    };
    let mut declared = BTreeMap::new();
    for rank in ranks {
        for entry in &rank.model.entries {
            for (name, id) in entry.graph.inputs() {
                let t = &entry.graph.tensors()[id];
                if matches!(t.kind, TensorKind::Input { fill: Some(_), .. })
                    && !entry.args.iter().any(|n| n == name)
                    && declared.insert(name, t).is_some_and(|old| old != t)
                {
                    return Err(format!("input {name:?} has different declarations across ranks or entries"));
                }
            }
        }
    }
    let want = cache(first);
    let first_inputs: Vec<BTreeMap<String, String>> = first.model.graphs().map(graph_inputs).collect();
    for (r, other) in others.iter().enumerate().map(|(r, o)| (r + 1, o)) {
        if cache(other) != want {
            return Err(format!(
                "the ranks need the same cache groups: rank 0 has {want:?}, rank {r} {:?}",
                cache(other)
            ));
        }
        if other.model.entries.len() != first.model.entries.len() {
            return Err(format!(
                "the ranks need the same entries: rank 0 has {}, rank {r} has {}",
                first.model.entries.len(),
                other.model.entries.len()
            ));
        }
        for (i, (a, b)) in first.model.entries.iter().zip(&other.model.entries).enumerate() {
            if a.name != b.name {
                return Err(format!("entry {i} is {:?} on rank 0 and {:?} on rank {r}", a.name, b.name));
            }
            if a.chunkable != b.chunkable
                || a.positions != b.positions
                || a.args != b.args
                || a.prefix_cache != b.prefix_cache
                || first.archive.model.entries[i].loop_only != other.archive.model.entries[i].loop_only
                || a.rewrite_kv != b.rewrite_kv
            {
                return Err(format!("entry {:?} has different metadata on rank 0 and rank {r}", a.name));
            }
            if a.samples() != b.samples() {
                return Err(format!("entry {:?} samples on one rank and not on rank {r}", a.name));
            }
            let given = &first_inputs[i];
            for (name, what) in graph_inputs(&b.graph) {
                if declared.contains_key(name.as_str()) && !b.args.contains(&name) {
                    continue;
                }
                match given.get(&name) {
                    Some(there) if *there == what => {}
                    Some(there) => {
                        return Err(format!(
                            "entry {:?}: input {name:?} is {there} on rank 0 and {what} on rank {r}",
                            a.name
                        ));
                    }
                    None => {
                        return Err(format!(
                            "entry {:?}: rank {r} reads input {name:?}, which rank 0 does not",
                            a.name
                        ));
                    }
                }
            }
        }
    }
    for (i, entry) in first.model.entries.iter().enumerate() {
        let graphs: Vec<&Graph> = ranks.iter().map(|r| &r.model.entries[i].graph).collect();
        check_order(&graphs, table).map_err(|e| format!("entry {:?}: {e}", entry.name))?;
    }
    Ok(())
}

#[cfg(test)]
mod tests;
