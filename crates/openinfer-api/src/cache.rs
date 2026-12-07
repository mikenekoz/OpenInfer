//! Cache spec: everything a model keeps across steps (docs/design.md, section 7.4.1).
//!
//! The model author declares it in Python; it reaches Rust as JSON next to the graphs. Block
//! stores, the prefix index, the scheduler, transfers and the executor all work from it.
//!
//! The framework knows two granularities and one relation, never what the bytes mean:
//! - a **paged** group keeps one slice per token, allocated in blocks of `block_size` tokens
//!   (attention KV in any form, MLA latents, quantization scales, replay vectors, ...);
//! - a **state** group keeps one fixed-size unit per sequence (recurrent / SSM / conv state);
//! - a state group may be **derivable**: recomputed from a paged group by a replay graph.
//!
//! A group is the unit of allocation, slot tables, lifetime, tiering and eviction: allocating
//! one unit allocates it for every entry (usually one per layer) of the group. An entry is made
//! of parts: opaque typed buffers whose names (`k`, `v`, `scale`, `ssm`, `conv`, ...) only the
//! model's kernels interpret.
//!
//! The JSON format (version 1):
//! ```json
//! {"version": 1, "base_block_size": 16, "groups": [
//!   {"name": "full_kv", "kind": "paged", "block_size": 16, "coverage": "all_past",
//!    "entries": [{"name": "layers.3", "layers": [3], "parts": [
//!       {"name": "k", "shape": [16, 4, 256], "dtype": "bf16"},
//!       {"name": "v", "shape": [16, 4, 256], "dtype": "bf16"}]}]},
//!   {"name": "delta_state", "kind": "state", "checkpoint_align": 64,
//!    "replay": {"from": "delta_replay", "graph": "replay"}, "entries": [...]}]}
//! ```
//! `layout` (default: `layer_part_major` for paged groups, `unit_major` for state groups),
//! `coverage` (default `all_past`), `initial` (default `zero`), `replay` and a part's `align`
//! (default [`DEFAULT_ALIGN`]) may be left out.

use std::collections::HashSet;

use serde::Deserialize;

use crate::dtype::DType;
use crate::memory::DEFAULT_ALIGN;
use crate::ops::MAX_DIMS;

pub const CACHE_SPEC_VERSION: u32 = 1;

/// Index into [`CacheSpec::groups`].
pub type GroupId = usize;

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum CacheSpecError {
    #[error("invalid cache spec JSON: {0}")]
    Json(String),
    #[error("cache spec version {0} is not supported (expected {CACHE_SPEC_VERSION})")]
    Version(u32),
    #[error("cache spec: {0}")]
    Spec(String),
    #[error("cache group {group:?}: {message}")]
    Group { group: String, message: String },
}

/// A validated cache spec.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CacheSpec {
    base_block_size: u32,
    groups: Vec<Group>,
}

impl CacheSpec {
    /// Parse and validate a version-1 cache spec.
    pub fn from_json(text: &str) -> Result<CacheSpec, CacheSpecError> {
        let raw: RawSpec = serde_json::from_str(text).map_err(|e| CacheSpecError::Json(e.to_string()))?;
        build(raw)
    }

    /// The token quantum of prefix matching: every paged block size and every checkpoint
    /// alignment is a multiple of it.
    pub fn base_block_size(&self) -> u32 {
        self.base_block_size
    }

    pub fn groups(&self) -> &[Group] {
        &self.groups
    }

    pub fn group(&self, name: &str) -> Option<(GroupId, &Group)> {
        self.groups.iter().enumerate().find(|(_, g)| g.name == name)
    }

    /// Look a part up by names.
    pub fn find(&self, group: &str, entry: &str, part: &str) -> Option<CacheRef> {
        let (g, grp) = self.group(group)?;
        let e = grp.entries.iter().position(|x| x.name == entry)?;
        let p = grp.entries[e].parts.iter().position(|x| x.name == part)?;
        Some(CacheRef { group: g, entry: e, part: p })
    }

    /// Panics if `r` does not come from this spec.
    pub fn part(&self, r: CacheRef) -> &Part {
        &self.groups[r.group].entries[r.entry].parts[r.part]
    }
}

/// One part of one entry of one group, by index.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CacheRef {
    pub group: GroupId,
    pub entry: usize,
    pub part: usize,
}

/// One pool: allocation, slot table and lifetime are shared by all its entries.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Group {
    pub name: String,
    pub kind: GroupKind,
    pub layout: PoolLayout,
    pub entries: Vec<Entry>,
}

#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GroupKind {
    /// One unit holds `block_size` consecutive tokens.
    Paged { block_size: u32, coverage: Coverage },
    /// One unit holds the whole state of one sequence at one token position.
    State {
        /// Checkpoints are taken only at multiples of this many tokens.
        checkpoint_align: u32,
        initial: InitialState,
        /// How to recompute this state from cached per-token data, if the model can.
        replay: Option<Derivation>,
    },
}

/// Which past tokens a paged group must still hold to continue after position `p`.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Coverage {
    /// Every token in `[0, p)`.
    AllPast,
    /// The last `past` tokens `[p - past, p)` (sliding window).
    Window { past: u32 },
    /// The first `sink` tokens and the last `past` tokens (attention sinks + sliding window).
    SinkAndWindow { sink: u32, past: u32 },
}

/// The state of a sequence before its first token.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InitialState {
    /// All zeros. Kernels see it as `in_slot == -1`; no unit is read.
    Zero,
}

/// `state(p) = graph(state(base), units of group `from` covering [base, p))`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Derivation {
    /// A paged group of the same spec.
    pub from: GroupId,
    /// Name of the replay graph the model exports.
    pub graph: String,
}

/// How a group's units, entries and parts are placed in its pool region.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PoolLayout {
    /// Each (entry, part) is one contiguous `[units, *shape]` slab: the simplest tensors for
    /// kernels. Default for paged groups.
    LayerPartMajor,
    /// All bytes of one unit are contiguous, parts packed at aligned offsets: one copy moves a
    /// whole unit. Default for state groups, whose units can be tens of MB.
    UnitMajor,
}

/// Usually one layer; several layers when they share one cache (cross-layer KV sharing).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Entry {
    pub name: String,
    /// Model layers this entry belongs to; informational (tracing, layerwise transfer order).
    pub layers: Vec<u32>,
    pub parts: Vec<Part>,
}

/// One typed buffer per unit.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Part {
    pub name: String,
    /// Shape of one unit, in elements (rank-local under tensor parallelism).
    pub shape: Vec<i64>,
    pub dtype: DType,
    /// Byte alignment of the part's start: a power of two, at least one element.
    pub align: u64,
}

impl Part {
    pub fn numel(&self) -> u64 {
        self.shape.iter().map(|&d| d as u64).product()
    }

    /// Bytes of one unit of this part (a whole number, checked at validation).
    pub fn bytes(&self) -> u64 {
        self.dtype.storage_bytes(self.numel()).expect("checked at validation")
    }
}

/// Where one part of one entry lives in a pool: unit `u` starts at byte
/// `region + offset + u * unit_stride`, and its elements are contiguous.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PartPlacement {
    pub offset: u64,
    pub unit_stride: u64,
}

impl PartPlacement {
    /// `unit_stride` in elements of `dtype`: the stride of the leading `units` dimension of
    /// the tensor a kernel sees.
    pub fn unit_stride_elements(&self, dtype: DType) -> u64 {
        self.unit_stride * 8 / dtype.bits() as u64
    }
}

/// Placement of a pool of `units` units of one group.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PoolPlacement {
    pub units: u64,
    /// Bytes of the pool region, which must start at a multiple of the group's alignment.
    pub bytes: u64,
    /// `parts[entry][part]`
    pub parts: Vec<Vec<PartPlacement>>,
}

impl Group {
    /// Payload bytes of one unit over all entries and parts, without alignment padding.
    pub fn unit_bytes(&self) -> u64 {
        self.parts().map(Part::bytes).sum()
    }

    /// Alignment the pool region must start at: the largest part alignment.
    pub fn align(&self) -> u64 {
        self.parts().map(|p| p.align).max().unwrap_or(1)
    }

    fn parts(&self) -> impl Iterator<Item = &Part> {
        self.entries.iter().flat_map(|e| &e.parts)
    }

    /// Place `units` units. `None` if the size overflows.
    pub fn place(&self, units: u64) -> Option<PoolPlacement> {
        let mut parts = Vec::with_capacity(self.entries.len());
        let bytes = match self.layout {
            PoolLayout::LayerPartMajor => {
                let mut end = 0u64;
                for e in &self.entries {
                    let mut row = Vec::with_capacity(e.parts.len());
                    for p in &e.parts {
                        let offset = align_up(end, p.align)?;
                        end = offset.checked_add(p.bytes().checked_mul(units)?)?;
                        row.push(PartPlacement { offset, unit_stride: p.bytes() });
                    }
                    parts.push(row);
                }
                end
            }
            PoolLayout::UnitMajor => {
                let mut end = 0u64;
                for e in &self.entries {
                    let mut row = Vec::with_capacity(e.parts.len());
                    for p in &e.parts {
                        let offset = align_up(end, p.align)?;
                        end = offset.checked_add(p.bytes())?;
                        row.push(PartPlacement { offset, unit_stride: 0 });
                    }
                    parts.push(row);
                }
                let stride = align_up(end, self.align())?;
                parts.iter_mut().flatten().for_each(|p| p.unit_stride = stride);
                stride.checked_mul(units)?
            }
        };
        Some(PoolPlacement { units, bytes, parts })
    }

    /// The most units whose pool fits in `bytes`.
    pub fn units_fitting(&self, bytes: u64) -> u64 {
        let fits = |n: u64| self.place(n).is_some_and(|p| p.bytes <= bytes);
        // a pool's size grows with its units and is at least their payload, so the answer is
        // in [0, bytes / unit_bytes]: binary search for the last n that fits
        let (mut lo, mut hi) = (0, bytes / self.unit_bytes().max(1));
        while lo < hi {
            let mid = lo + (hi - lo).div_ceil(2);
            if fits(mid) {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
        lo
    }
}

fn align_up(x: u64, align: u64) -> Option<u64> {
    Some(x.checked_add(align - 1)? / align * align)
}

// ---------------------------------------------------------------------------
// JSON format

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawSpec {
    version: u32,
    base_block_size: u32,
    groups: Vec<RawGroup>,
}

#[derive(Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
enum RawGroup {
    Paged {
        name: String,
        block_size: u32,
        #[serde(default)]
        coverage: RawCoverage,
        #[serde(default)]
        layout: Option<RawLayout>,
        entries: Vec<RawEntry>,
    },
    State {
        name: String,
        checkpoint_align: u32,
        #[serde(default)]
        initial: RawInitial,
        #[serde(default)]
        replay: Option<RawDerivation>,
        #[serde(default)]
        layout: Option<RawLayout>,
        entries: Vec<RawEntry>,
    },
}

impl RawGroup {
    fn name(&self) -> &str {
        match self {
            RawGroup::Paged { name, .. } | RawGroup::State { name, .. } => name,
        }
    }

    fn layout(&self) -> &Option<RawLayout> {
        match self {
            RawGroup::Paged { layout, .. } | RawGroup::State { layout, .. } => layout,
        }
    }

    fn entries(&self) -> &[RawEntry] {
        match self {
            RawGroup::Paged { entries, .. } | RawGroup::State { entries, .. } => entries,
        }
    }
}

/// `"all_past"`, `{"window": 4096}` or `{"sink_and_window": [4, 4096]}`
#[derive(Deserialize, Default)]
#[serde(rename_all = "snake_case")]
enum RawCoverage {
    #[default]
    AllPast,
    Window(u32),
    SinkAndWindow(u32, u32),
}

#[derive(Deserialize, Default)]
#[serde(rename_all = "snake_case")]
enum RawInitial {
    #[default]
    Zero,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawDerivation {
    from: String,
    graph: String,
}

#[derive(Deserialize)]
#[serde(rename_all = "snake_case")]
enum RawLayout {
    LayerPartMajor,
    UnitMajor,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawEntry {
    name: String,
    #[serde(default)]
    layers: Vec<u32>,
    parts: Vec<RawPart>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawPart {
    name: String,
    shape: Vec<i64>,
    dtype: String,
    #[serde(default)]
    align: Option<u64>,
}

fn build(raw: RawSpec) -> Result<CacheSpec, CacheSpecError> {
    if raw.version != CACHE_SPEC_VERSION {
        return Err(CacheSpecError::Version(raw.version));
    }
    let base = raw.base_block_size;
    if base == 0 {
        return Err(CacheSpecError::Spec("base_block_size must be positive".into()));
    }
    let mut seen = HashSet::new();
    for g in &raw.groups {
        if g.name().is_empty() || !seen.insert(g.name()) {
            return Err(CacheSpecError::Spec(format!("group name {:?} is empty or used twice", g.name())));
        }
    }
    let index_of = |name: &str| raw.groups.iter().position(|g| g.name() == name);

    let mut groups = Vec::with_capacity(raw.groups.len());
    for g in &raw.groups {
        let err = |message: String| CacheSpecError::Group { group: g.name().to_owned(), message };
        let multiple = |what: &str, v: u32| {
            if v == 0 || !v.is_multiple_of(base) {
                Err(err(format!("{what} {v} is not a positive multiple of base_block_size {base}")))
            } else {
                Ok(())
            }
        };
        let kind = match g {
            RawGroup::Paged { block_size, coverage, .. } => {
                multiple("block_size", *block_size)?;
                let coverage = match *coverage {
                    RawCoverage::AllPast => Coverage::AllPast,
                    RawCoverage::Window(past) => Coverage::Window { past },
                    RawCoverage::SinkAndWindow(sink, past) => Coverage::SinkAndWindow { sink, past },
                };
                if matches!(coverage, Coverage::Window { past: 0 } | Coverage::SinkAndWindow { past: 0, .. }) {
                    return Err(err("a window must keep at least one past token".into()));
                }
                GroupKind::Paged { block_size: *block_size, coverage }
            }
            RawGroup::State { checkpoint_align, initial, replay, .. } => {
                multiple("checkpoint_align", *checkpoint_align)?;
                let initial = match initial {
                    RawInitial::Zero => InitialState::Zero,
                };
                let replay = match replay {
                    None => None,
                    Some(d) => {
                        let from = index_of(&d.from)
                            .ok_or_else(|| err(format!("replay is from group {:?}, which does not exist", d.from)))?;
                        if !matches!(raw.groups[from], RawGroup::Paged { .. }) {
                            return Err(err(format!("replay is from group {:?}, which is not paged", d.from)));
                        }
                        if d.graph.is_empty() {
                            return Err(err("replay graph name is empty".into()));
                        }
                        Some(Derivation { from, graph: d.graph.clone() })
                    }
                };
                GroupKind::State { checkpoint_align: *checkpoint_align, initial, replay }
            }
        };
        let layout = match (g.layout(), &kind) {
            (Some(RawLayout::LayerPartMajor), _) => PoolLayout::LayerPartMajor,
            (Some(RawLayout::UnitMajor), _) => PoolLayout::UnitMajor,
            (None, GroupKind::Paged { .. }) => PoolLayout::LayerPartMajor,
            (None, _) => PoolLayout::UnitMajor,
        };
        if g.entries().is_empty() {
            return Err(err("group has no entries".into()));
        }
        let mut entries = Vec::with_capacity(g.entries().len());
        let mut entry_names = HashSet::new();
        for e in g.entries() {
            if e.name.is_empty() || !entry_names.insert(e.name.as_str()) {
                return Err(err(format!("entry name {:?} is empty or used twice", e.name)));
            }
            if e.parts.is_empty() {
                return Err(err(format!("entry {:?} has no parts", e.name)));
            }
            let mut parts = Vec::with_capacity(e.parts.len());
            let mut part_names = HashSet::new();
            for p in &e.parts {
                let perr = |m: String| err(format!("entry {:?} part {:?}: {m}", e.name, p.name));
                if p.name.is_empty() || !part_names.insert(p.name.as_str()) {
                    return Err(perr("part name is empty or used twice".into()));
                }
                let dtype: DType = p.dtype.parse().map_err(|e: crate::dtype::UnknownDType| perr(e.to_string()))?;
                if p.shape.is_empty() || p.shape.iter().any(|&d| d <= 0) {
                    return Err(perr(format!("shape {:?} must have positive dimensions", p.shape)));
                }
                // kernels see [units, *shape]
                if p.shape.len() > MAX_DIMS - 1 {
                    return Err(perr(format!(
                        "shape {:?} has {} dimensions; a cache part has at most {} (kernels see one more, the units)",
                        p.shape,
                        p.shape.len(),
                        MAX_DIMS - 1
                    )));
                }
                let bits = p
                    .shape
                    .iter()
                    .try_fold(1u64, |acc, &d| acc.checked_mul(d as u64))
                    .and_then(|n| n.checked_mul(dtype.bits() as u64))
                    .ok_or_else(|| perr(format!("shape {:?} is too large", p.shape)))?;
                if bits % 8 != 0 {
                    return Err(perr(format!("one unit of shape {:?} is not a whole number of bytes", p.shape)));
                }
                let align = p.align.unwrap_or(DEFAULT_ALIGN);
                let min_align = dtype.element_bytes().unwrap_or(1);
                if !align.is_power_of_two() || align < min_align {
                    return Err(perr(format!("align {align} must be a power of two of at least {min_align}")));
                }
                parts.push(Part { name: p.name.clone(), shape: p.shape.clone(), dtype, align });
            }
            entries.push(Entry { name: e.name.clone(), layers: e.layers.clone(), parts });
        }
        let group = Group { name: g.name().to_owned(), kind, layout, entries };
        if group.place(1).is_none() {
            return Err(err("one unit is too large".into()));
        }
        groups.push(group);
    }
    Ok(CacheSpec { base_block_size: base, groups })
}

#[cfg(test)]
mod tests;
