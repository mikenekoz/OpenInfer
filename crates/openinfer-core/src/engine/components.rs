//! The built-in components of the engine's config tree and the slots they fill. The root of the tree, [`crate::config::EngineSpec`], is a plain struct: the engine is
//! the kernel's coordinator, not a component. Its factory, [`super::build_engine`], builds the
//! children in the order the device memory needs.
//!
//! | path | slot | components | output |
//! |---|---|---|---|
//! | `engine.scheduler` | `scheduler` | `split` | [`SplitScheduler`] |
//! | `engine.kv` | `kv_manager` | `kv_manager` | [`BuiltKv`]: the cache pools and their [`KvManager`] |
//! | `engine.kv.index` | `prefix_index` | `none`, `hash` | `Box<dyn PrefixIndex>` |
//! | `engine.executor` | `executor` | `serial` | [`ExecPlan`]: planned, bound later by the root |
//!
//! Only `prefix_index` is extensible in M0: the other slots build concrete types until a second
//! implementation appears (the `Scheduler` trait comes with the chunked scheduler in M1).

use std::fmt::Display;
use std::sync::Arc;

use openinfer_api::cache::{CacheSpec, GroupKind};
use openinfer_api::graph::{Bindings, Graph};
use openinfer_api::memory::DEFAULT_ALIGN;
use openinfer_api::prefix::{PrefixIndex, PrefixIndexSlot};
use openinfer_api::register_component;
use openinfer_api::registry::{BuildEnv, BuildError, Component, Env, Node, Slot, SlotKind};
use serde::{Deserialize, Serialize};

use super::core::{cache_layout, EngineError};
use super::device::{detail_groups, graph_block_table_width};
use super::sched::SplitScheduler;
use crate::cache::index::{HashIndex, NoneIndex};
use crate::cache::manager::{CheckpointPolicy, KvManager};
use crate::cache::resume::{RestoreRules, StateRestore};
use crate::cache::{CachePools, PoolError};
use crate::comm::{CommGroups, Job};
use crate::device::DeviceArena;
use crate::exec::{ExecConfig, ExecError, ExecPlan};
use crate::ops::OpDef;
use crate::trace::GpuDetail;

pub(crate) fn config_err(e: impl Display) -> BuildError {
    BuildError::Config(e.to_string())
}

pub(crate) fn device_err(e: impl Display) -> BuildError {
    BuildError::Device(e.to_string())
}

pub(crate) fn exec_err(e: ExecError) -> BuildError {
    match e {
        ExecError::Config(_)
        | ExecError::Graph(_)
        | ExecError::Plan(_)
        | ExecError::OutOfRange { .. }
        | ExecError::Tensor(_)
        | ExecError::Weight(_) => config_err(e),
        _ => device_err(e),
    }
}

/// An engine configuration error's message, without the "engine configuration:" prefix (the
/// path in front of it already says where).
pub(crate) fn message(e: EngineError) -> String {
    match e {
        EngineError::Config(message) => message,
        e => e.to_string(),
    }
}

/// The parameters of a component that has none.
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NoParams {}

// ---------------------------------------------------------------------------------------------
// engine.scheduler

/// `engine.scheduler`: decides each scheduling round.
pub struct SchedulerSlot;

impl SlotKind for SchedulerSlot {
    const NAME: &'static str = "scheduler";
    const EXTENSIBLE: bool = false;
    type Output = SplitScheduler;
    type Ctx<'a> = BuildEnv<'a>;
}

/// Parameters of `split`.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SplitConfig {
    /// Loop steps in a row before other ready operations get a turn.
    #[serde(default = "default_loop_streak")]
    pub loop_streak: u32,
}

fn default_loop_streak() -> u32 {
    8
}

impl Component for SplitScheduler {
    const NAME: &'static str = "split";
    const DOC: &'static str = "batch compatible calls, allowing up to loop_streak consecutive loop steps";
    type Slot = SchedulerSlot;
    type Config = SplitConfig;

    fn build(cfg: SplitConfig, _: &mut BuildEnv<'_>) -> Result<SplitScheduler, BuildError> {
        Ok(SplitScheduler::new(cfg.loop_streak))
    }
}

register_component!(SplitScheduler);

pub(crate) fn default_scheduler() -> Slot<SchedulerSlot> {
    Slot::of::<SplitScheduler>(SplitConfig { loop_streak: default_loop_streak() })
}

// ---------------------------------------------------------------------------------------------
// engine.kv and engine.kv.index

/// `engine.kv`: the cache pools and the KV manager over them.
pub struct KvSlot;

impl SlotKind for KvSlot {
    const NAME: &'static str = "kv_manager";
    const EXTENSIBLE: bool = false;
    type Output = BuiltKv;
    type Ctx<'a> = KvCtx<'a>;
}

/// What `engine.kv` gets from the root: the arena after weights, activations and inputs.
pub struct KvCtx<'a> {
    pub env: BuildEnv<'a>,
    pub arena: &'a Arc<DeviceArena>,
    pub spec: &'a CacheSpec,
    /// The end of the last region carved before the pools (their alignment counts from here).
    pub start: u64,
    pub max_rows: u32,
    pub max_seq_len: u32,
    /// The other ranks of the engine. A unit is a number that every rank must have.
    pub job: Option<&'a mut Job>,
}

/// What `engine.kv` builds.
pub struct BuiltKv {
    pub kv: KvManager,
    pub pools: Arc<CachePools>,
}

/// Parameters of `kv_manager`.
#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct KvManagerConfig {
    /// Units of each state group. `None` (null): 4 * max_rows. Paged groups share what is left.
    #[serde(default)]
    pub state_units: Option<u32>,
    /// Finds the cached prefix of a request.
    #[serde(default = "default_index")]
    pub index: Slot<PrefixIndexSlot>,
    /// How many state checkpoints a request may add and how far apart.
    #[serde(default)]
    pub checkpoints: CheckpointPolicy,
}

impl Component for KvManager {
    const NAME: &'static str = "kv_manager";
    const DOC: &'static str = "cache pools in device memory (state groups first, paged groups share the rest) \
                               and the KV manager: prefix reuse, state checkpoints, eviction";
    type Slot = KvSlot;
    type Config = KvManagerConfig;

    fn validate(cfg: &KvManagerConfig, env: &Env<'_>) -> Result<(), String> {
        if cfg.state_units == Some(0) {
            return Err("state_units must be positive".into());
        }
        let rules = RestoreRules::new(env.cache, restore(env.cache)?).map_err(|e| e.to_string())?;
        let graphs = || std::iter::once(env.graph).chain(env.additional_graphs.iter().copied());
        let has_input = |name: &str| {
            graphs().any(|g| g.inputs().any(|(n, _)| n == name))
                || env.local_states.iter().any(|group| name == super::lower::cache_input(group, "ckpt_slots"))
        };
        cache_layout(env.cache, &rules, env.max_seq_len, has_input, |g| {
            graphs().find_map(|graph| graph_block_table_width(graph, g))
        })
        .map(|_| ())
        .map_err(message)
    }

    fn children(cfg: &KvManagerConfig, visit: &mut dyn FnMut(&str, &dyn Node)) {
        visit("index", &cfg.index);
    }

    fn build(cfg: KvManagerConfig, ctx: &mut KvCtx<'_>) -> Result<BuiltKv, BuildError> {
        let state_units = cfg.state_units.map_or(4 * u64::from(ctx.max_rows), u64::from);
        let mut units = cache_units(ctx.spec, state_units, ctx.max_seq_len, ctx.start, ctx.arena.remaining())?;
        if let Some(job) = &mut ctx.job {
            let mine = serde_json::to_vec(&units).expect("numbers");
            for theirs in job.rendezvous.all_gather("cache units", &mine).map_err(device_err)? {
                let theirs: Vec<u64> = serde_json::from_slice(&theirs).map_err(device_err)?;
                if theirs.len() != units.len() {
                    return Err(config_err("the ranks have different cache groups"));
                }
                units.iter_mut().zip(theirs).for_each(|(n, m)| *n = m.min(*n));
            }
        }
        let restore = restore(ctx.spec).map_err(BuildError::Config)?;
        let pools = CachePools::carve(ctx.arena, ctx.spec.clone(), &units).map_err(|e| match e {
            PoolError::Backend(_) => device_err(e),
            _ => config_err(e),
        })?;
        let pools = Arc::new(pools);
        let index = cfg.index.build(&mut ctx.env)?;
        let kv = KvManager::new(&pools, restore, index, cfg.checkpoints).map_err(config_err)?;
        Ok(BuiltKv { kv, pools })
    }
}

register_component!(KvManager);

pub(crate) fn default_kv() -> Slot<KvSlot> {
    Slot::of::<KvManager>(KvManagerConfig {
        state_units: None,
        index: default_index(),
        checkpoints: CheckpointPolicy::default(),
    })
}

fn default_index() -> Slot<PrefixIndexSlot> {
    Slot::of::<HashIndex>(NoParams {})
}

impl Component for NoneIndex {
    const NAME: &'static str = "none";
    const DOC: &'static str = "no prefix caching";
    type Slot = PrefixIndexSlot;
    type Config = NoParams;

    fn build(_: NoParams, _: &mut BuildEnv<'_>) -> Result<Box<dyn PrefixIndex>, BuildError> {
        Ok(Box::new(NoneIndex))
    }
}

register_component!(NoneIndex);

impl Component for HashIndex {
    const NAME: &'static str = "hash";
    const DOC: &'static str = "prefix caching by chained SHA-256 block keys";
    type Slot = PrefixIndexSlot;
    type Config = NoParams;

    fn build(_: NoParams, _: &mut BuildEnv<'_>) -> Result<Box<dyn PrefixIndex>, BuildError> {
        Ok(Box::new(HashIndex::new()))
    }
}

register_component!(HashIndex);

/// State groups resume from checkpoints (the only mode the engine runs), taken at a position that
/// satisfies every state group's alignment.
fn restore(spec: &CacheSpec) -> Result<StateRestore, String> {
    let mut every = spec.base_block_size();
    for group in spec.groups() {
        if let GroupKind::State { checkpoint_align, .. } = group.kind {
            let (mut gcd, mut b) = (every, checkpoint_align);
            while b != 0 {
                (gcd, b) = (b, gcd % b);
            }
            every =
                (every / gcd).checked_mul(checkpoint_align).ok_or("common state checkpoint alignment exceeds u32")?;
        }
    }
    Ok(StateRestore::FromCheckpoint { every })
}

/// Units per group in spec order: `state_units` for each state group, and the largest equal byte
/// share of what remains for the paged groups. Pool starts are aligned by the arena, including
/// when groups of both kinds are interleaved.
fn cache_units(
    spec: &CacheSpec,
    state_units: u64,
    max_seq_len: u32,
    start: u64,
    remaining: u64,
) -> Result<Vec<u64>, BuildError> {
    let mut sizes = Vec::new();
    let mut paged = 0;
    for group in spec.groups() {
        let bytes = match group.kind {
            GroupKind::State { .. } => Some(
                group
                    .place(state_units)
                    .ok_or_else(|| config_err(format!("cache group {:?}: {state_units} units overflow", group.name)))?
                    .bytes,
            ),
            GroupKind::Paged { .. } => {
                paged += 1;
                None
            }
            _ => return Err(config_err(format!("unknown cache kind for {:?}", group.name))),
        };
        sizes.push((group.align().max(DEFAULT_ALIGN), bytes));
    }
    let fits = |share| {
        let end = sizes.iter().try_fold(start, |at, &(align, size)| {
            at.checked_next_multiple_of(align)?.checked_add(size.unwrap_or(share))
        });
        end.is_some_and(|end| end - start <= remaining)
    };
    if !fits(0) {
        return Err(config_err(format!(
            "state pools with {state_units} units each exceed the remaining {remaining} bytes"
        )));
    }
    let (mut lo, mut hi) = (0, remaining.checked_div(paged).unwrap_or(0));
    while lo < hi {
        let share = lo + (hi - lo).div_ceil(2);
        if fits(share) {
            lo = share;
        } else {
            hi = share - 1;
        }
    }
    spec.groups()
        .iter()
        .map(|group| {
            if let GroupKind::Paged { block_size, .. } = group.kind {
                let units = group.units_fitting(lo);
                let needed = u64::from(max_seq_len.div_ceil(block_size)) + 1; // includes the null page
                if units < needed {
                    return Err(config_err(format!(
                        "cache group {:?}: {lo} bytes fit {units} units, need {needed} for max_seq_len={max_seq_len} including the null page",
                        group.name
                    )));
                }
                Ok(units)
            } else {
                Ok(state_units)
            }
        })
        .collect()
}

// ---------------------------------------------------------------------------------------------
// engine.executor

/// `engine.executor`: plans the graph for execution. The root carves its memory and binds it.
pub struct ExecutorSlot;

impl SlotKind for ExecutorSlot {
    const NAME: &'static str = "executor";
    const EXTENSIBLE: bool = false;
    type Output = ExecPlan;
    type Ctx<'a> = ExecCtx<'a>;
}

/// What `engine.executor` gets from the root (on the device thread, the device selected).
pub struct ExecCtx<'a> {
    pub env: BuildEnv<'a>,
    pub graph: &'a Graph,
    /// The graph's resolved ops, in op order.
    pub ops: &'a [Arc<OpDef>],
    pub device: u32,
    pub spec: &'a CacheSpec,
    /// This rank's communicators.
    pub comms: &'a CommGroups,
    pub max_tokens: u32,
    pub max_rows: u32,
    /// The GPU timing detail to prepare (the startup capture's; at least `Step`).
    pub gpu_timing: GpuDetail,
}

/// The `serial` executor: one step in flight; steps whose batch matches a captured bucket
/// replay a CUDA Graph, every other step is launched node by node.
pub struct Serial;

/// A single number captures one token per row. Pairs specify the complete shape.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Bucket {
    Rows(i64),
    Shape([i64; 2]),
}

impl Bucket {
    fn bindings(self) -> Bindings {
        let [t, b] = match self {
            Self::Rows(n) => [n, n],
            Self::Shape(pair) => pair,
        };
        Bindings { t: Some(t), b: Some(b), p: None }
    }
}

/// Parameters of `serial`.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SerialConfig {
    /// Step shapes captured as CUDA Graphs (a pair `(T, B)` or `T = B = n`). `None` (null): the powers of two
    /// up to 64 that fit `max_rows` and `max_tokens`; empty: eager execution only.
    #[serde(default)]
    pub buckets: Option<Vec<Bucket>>,
}

impl Component for Serial {
    const NAME: &'static str = "serial";
    const DOC: &'static str = "one step in flight; steps replay CUDA Graphs captured per bucket";
    type Slot = ExecutorSlot;
    type Config = SerialConfig;

    fn validate(cfg: &SerialConfig, env: &Env<'_>) -> Result<(), String> {
        let max = i64::from(env.max_rows.min(env.max_tokens));
        for &shape in cfg.buckets.iter().flatten() {
            match shape {
                Bucket::Rows(n) if !(1..=max).contains(&n) => {
                    return Err(format!("bucket {n} is outside 1..={max} (max_rows and max_tokens)"))
                }
                Bucket::Shape([t, b])
                    if b < 1 || b > i64::from(env.max_rows) || t < b || t > i64::from(env.max_tokens) =>
                {
                    return Err(format!("invalid bucket (T={t}, B={b}) for max_tokens and max_rows"))
                }
                _ => {}
            }
        }
        Ok(())
    }

    fn build(cfg: SerialConfig, ctx: &mut ExecCtx<'_>) -> Result<ExecPlan, BuildError> {
        let fit = i64::from(ctx.max_rows.min(ctx.max_tokens));
        let buckets = cfg
            .buckets
            .unwrap_or_else(|| [1, 2, 4, 8, 16, 32, 64].into_iter().filter(|&n| n <= fit).map(Bucket::Rows).collect());
        let config = ExecConfig {
            max: Bindings { t: Some(ctx.max_tokens.into()), b: Some(ctx.max_rows.into()), p: None },
            input_slots: 1,
            graph_buckets: buckets.into_iter().map(Bucket::bindings).collect(),
            detail_groups: detail_groups(ctx.graph, ctx.gpu_timing),
        };
        ExecPlan::new(ctx.graph.clone(), ctx.ops.to_vec(), ctx.device, config, Some(ctx.spec), ctx.comms)
            .map_err(exec_err)
    }
}

register_component!(Serial);

pub(crate) fn default_executor() -> Slot<ExecutorSlot> {
    Slot::of::<Serial>(SerialConfig { buckets: None })
}
