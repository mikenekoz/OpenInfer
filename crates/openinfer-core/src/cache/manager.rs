//! The KV manager: the cache units of every group, the prefix index over them, and the rules
//! that decide where a request can resume.
//!
//! - The index only knows boundaries (`openinfer_api::prefix`). The manager keeps, per boundary,
//!   which unit of each group is stored there: the page ending there, or the checkpoint at it.
//! - Every unit attached to a boundary carries one holder reference owned by the cache; it is
//!   released when the unit is detached. Requests hold their own references.
//! - [`KvManager::probe`] only looks. [`KvManager::acquire`] takes a holder reference on every
//!   unit of the plan, so nothing it returns can be evicted while the request uses it. Leases are
//!   for GPU work and transfers, taken by whoever submits them.
//! - [`KvManager::publish`] attaches sealed units after the GPU work that wrote them completed.
//! - [`KvManager::evict`] frees units of one group: whole leaf boundaries, least recently used
//!   first (a page is useless without the pages before it, so pages go from the end of a path),
//!   and, for a state group, single checkpoints anywhere. Only units the cache alone holds and
//!   nothing leases are freed.
//!
//! Single tier (device memory) for now. Time is an input (`now`), so decisions are deterministic.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashSet};

use openinfer_api::cache::{CacheSpec, GroupId, GroupKind};
use openinfer_api::prefix::{BoundaryId, InternOutcome, Pos, PrefixError, PrefixIndex, PrefixPath};

use super::resume::{
    best_resume, GroupResume, GroupRule, Recipe, ReplayBase, RestoreError, RestoreRules, StateRestore,
};
use super::{BlockError, BlockStore, CachePools, UnitId, UnitState};

/// How many state checkpoints a request may add and how far apart. One checkpoint is a whole
/// state unit (tens of MiB for a hybrid model), so these trade State-pool space for how deep a
/// later request can resume. The `checkpoints` parameter of the `kv_manager` component.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CheckpointPolicy {
    /// New checkpoints per request over its lifetime (0: none).
    #[serde(default = "default_per_request")]
    pub per_request: u32,
    /// Tokens between any two of a request's checkpoints, including the one it resumed from.
    #[serde(default = "default_spacing")]
    pub spacing: u32,
}

fn default_per_request() -> u32 {
    2
}

fn default_spacing() -> u32 {
    256
}

impl Default for CheckpointPolicy {
    fn default() -> Self {
        Self { per_request: default_per_request(), spacing: default_spacing() }
    }
}

/// Logical time, from the caller's event stream.
pub type Tick = u64;

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum CacheError {
    #[error(transparent)]
    Block(#[from] BlockError),
    #[error(transparent)]
    Prefix(#[from] PrefixError),
    #[error(transparent)]
    Restore(#[from] RestoreError),
    #[error("{0}")]
    Publish(String),
}

/// A request's resume point with a holder reference on every unit in it. The references now
/// belong to the request: it releases them with [`KvManager::release`] when it is done.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResumePlan {
    pub recipe: Recipe,
    /// Every distinct unit of the recipe, each retained once.
    pub held: Vec<(GroupId, UnitId)>,
}

/// One sealed page ending at `pos`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Published {
    pub pos: Pos,
    pub group: GroupId,
    pub unit: UnitId,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PublishOutcome {
    /// Attached; the cache now holds its own reference.
    Accepted,
    /// That boundary already has a unit of this group, this one: the caller may switch to it
    /// (retain it, release its own copy).
    Duplicate(UnitId),
    /// Not cached (the index records nothing, or it would be unusable).
    Ignored,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum CheckpointTier {
    Probation,
    Protected,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CheckpointOutcome {
    Accepted,
    Duplicate,
    Ignored,
}

/// State groups are restored and evicted together at one boundary.
#[derive(Debug)]
struct Checkpoint {
    units: Vec<(GroupId, UnitId)>,
    tier: CheckpointTier,
    last_restore: Option<Tick>,
    /// Break ties between checkpoints that have never been restored.
    published: Tick,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CacheStats {
    pub boundaries: usize,
    /// Units attached to boundaries.
    pub cached_units: usize,
    pub checkpoints_evicted_probation: u64,
    pub checkpoints_evicted_protected: u64,
}

#[derive(Debug)]
struct Record {
    parent: Option<BoundaryId>,
    children: u32,
    pages: Vec<(GroupId, UnitId)>,
    checkpoint: Option<Checkpoint>,
    last_used: Tick,
}

impl Record {
    fn units(&self) -> impl Iterator<Item = &(GroupId, UnitId)> {
        self.pages.iter().chain(self.checkpoint.iter().flat_map(|c| &c.units))
    }
}

#[derive(Debug, Default)]
struct Slot {
    generation: u32,
    record: Option<Record>,
}

pub struct KvManager {
    spec: CacheSpec,
    rules: RestoreRules,
    stores: Vec<BlockStore>,
    index: Box<dyn PrefixIndex>,
    checkpoints: CheckpointPolicy,
    slots: Vec<Slot>,
    free_slots: Vec<u32>,
    /// Every unit attached to a boundary.
    cached: HashSet<(GroupId, UnitId)>,
    evicted_probation: u64,
    evicted_protected: u64,
}

impl KvManager {
    /// Bookkeeping for `pools`' units under `restore`, matched by `index`; requests add state
    /// checkpoints as `checkpoints` allows.
    pub fn new(
        pools: &CachePools,
        restore: StateRestore,
        index: Box<dyn PrefixIndex>,
        checkpoints: CheckpointPolicy,
    ) -> Result<Self, CacheError> {
        let spec = pools.spec().clone();
        let rules = RestoreRules::new(&spec, restore)?;
        let stores = pools.pools().iter().map(|p| p.store()).collect();
        Ok(Self {
            spec,
            rules,
            stores,
            index,
            checkpoints,
            slots: Vec::new(),
            free_slots: Vec::new(),
            cached: HashSet::new(),
            evicted_probation: 0,
            evicted_protected: 0,
        })
    }

    pub fn spec(&self) -> &CacheSpec {
        &self.spec
    }

    pub(crate) fn exclude_local_state(&mut self, group: GroupId) {
        self.rules.exclude_local_state(&self.spec, group);
    }

    pub fn rules(&self) -> &RestoreRules {
        &self.rules
    }

    pub fn checkpoint_policy(&self) -> &CheckpointPolicy {
        &self.checkpoints
    }

    /// Whether request paths must compute block keys for the index.
    pub fn needs_block_keys(&self) -> bool {
        self.index.needs_block_keys()
    }

    pub fn prefix_cache_enabled(&self) -> bool {
        self.index.enabled()
    }

    pub fn store(&self, group: GroupId) -> &BlockStore {
        &self.stores[group]
    }

    /// For allocating, sealing, leasing and releasing a request's own units.
    pub fn store_mut(&mut self, group: GroupId) -> &mut BlockStore {
        &mut self.stores[group]
    }

    /// Whether the cache holds `unit` (it is attached to a boundary).
    pub fn is_cached(&self, group: GroupId, unit: UnitId) -> bool {
        self.cached.contains(&(group, unit))
    }

    pub fn stats(&self) -> CacheStats {
        CacheStats {
            boundaries: self.index.len(),
            cached_units: self.cached.len(),
            checkpoints_evicted_probation: self.evicted_probation,
            checkpoints_evicted_protected: self.evicted_protected,
        }
    }

    /// Where `path` could resume, at most `cap` tokens in. Changes nothing.
    pub fn probe(&self, path: &PrefixPath<'_>, cap: Pos, live: ReplayBase) -> Recipe {
        let hits = self.hits(path, cap);
        self.resume(&hits, cap, live)
    }

    /// Like [`KvManager::probe`], and hold every unit of the result for the request. The
    /// boundaries it uses count as used at `now`.
    pub fn acquire(
        &mut self,
        path: &PrefixPath<'_>,
        cap: Pos,
        live: ReplayBase,
        now: Tick,
    ) -> Result<ResumePlan, CacheError> {
        let hits = self.hits(path, cap);
        let recipe = self.resume(&hits, cap, live);
        let mut held: Vec<(GroupId, UnitId)> = Vec::new();
        for g in &recipe.groups {
            match g {
                GroupResume::Pages { group, pages } => held.extend(pages.iter().map(|&(_, u)| (*group, u))),
                GroupResume::Checkpoint { group, unit: Some(u) } => held.push((*group, *u)),
                GroupResume::Checkpoint { unit: None, .. } | GroupResume::Replay { .. } => {}
            }
        }
        held.sort_unstable();
        held.dedup();
        self.retain_all(&held)?;
        for &(pos, id) in &hits {
            if pos <= recipe.len {
                self.record_mut(id).last_used = now;
            }
        }
        Ok(ResumePlan { recipe, held })
    }

    /// Give back a request's holder references (from a plan, or its own units).
    pub fn release(&mut self, held: &[(GroupId, UnitId)]) -> Result<(), CacheError> {
        for &(g, u) in held {
            self.stores[g].release(u)?;
        }
        Ok(())
    }

    /// Publish sealed pages of `path` after GPU completion. The caller keeps its own references.
    pub fn publish(
        &mut self,
        path: &PrefixPath<'_>,
        units: &[Published],
        now: Tick,
    ) -> Result<Vec<PublishOutcome>, CacheError> {
        let mut order: Vec<usize> = (0..units.len()).collect();
        order.sort_by_key(|&i| units[i].pos);
        let mut out = vec![PublishOutcome::Ignored; units.len()];
        for i in order {
            out[i] = self.publish_one(path, units[i], now)?;
        }
        Ok(out)
    }

    fn publish_one(&mut self, path: &PrefixPath<'_>, p: Published, now: Tick) -> Result<PublishOutcome, CacheError> {
        let group = &self.spec.groups()[p.group];
        let GroupRule::Pages { block_size, .. } = self.rules.groups()[p.group] else {
            return Err(CacheError::Publish(format!("group {:?}: no pages cached in this restore mode", group.name)));
        };
        self.check_position(path, p.pos, block_size, &group.name)?;
        self.check_sealed(p.group, p.unit)?;
        // the cache's reference first: if the unit cannot be held, no boundary is created
        self.stores[p.group].retain(p.unit)?;
        let outcome = match self.boundary(path, p.pos, now) {
            Ok(Some(id)) => {
                let record = self.record_mut(id);
                record.last_used = now;
                match record.pages.iter().find(|(g, _)| *g == p.group) {
                    Some(&(_, existing)) => PublishOutcome::Duplicate(existing),
                    None => {
                        record.pages.push((p.group, p.unit));
                        self.cached.insert((p.group, p.unit));
                        PublishOutcome::Accepted
                    }
                }
            }
            Ok(None) => PublishOutcome::Ignored,
            Err(e) => {
                self.stores[p.group].release(p.unit)?;
                return Err(e);
            }
        };
        if outcome != PublishOutcome::Accepted {
            self.stores[p.group].release(p.unit)?;
        }
        Ok(outcome)
    }

    /// Whether this path already has a checkpoint at exactly `pos`. Changes no recency.
    pub fn has_checkpoint(&self, path: &PrefixPath<'_>, pos: Pos) -> bool {
        self.exact_boundary(path, pos).is_some_and(|id| self.record(id).checkpoint.is_some())
    }

    /// Record a completed step that consumed the checkpoint. A probe, a rolled-back
    /// acquisition, and passing through this boundary on the way to another leave it alone.
    pub fn record_checkpoint_restore(&mut self, path: &PrefixPath<'_>, pos: Pos, now: Tick) {
        let id = self.exact_boundary(path, pos).expect("a held checkpoint has a boundary");
        let c = self.record_mut(id).checkpoint.as_mut().expect("the restored checkpoint is held");
        c.last_restore = Some(now);
        c.tier = CheckpointTier::Protected;
    }

    /// Publish one complete checkpoint. Supply every checkpoint group's sealed unit in spec
    /// order. The cache acquires a reference to each on success; the caller keeps its own.
    pub fn publish_checkpoint(
        &mut self,
        path: &PrefixPath<'_>,
        pos: Pos,
        units: &[(GroupId, UnitId)],
        tier: CheckpointTier,
        now: Tick,
    ) -> Result<CheckpointOutcome, CacheError> {
        let stride =
            self.rules.checkpoint_stride().ok_or_else(|| CacheError::Publish("checkpoints disabled".into()))?;
        self.check_position(path, pos, stride, "checkpoint")?;
        let expected = self
            .rules
            .groups()
            .iter()
            .enumerate()
            .filter_map(|(g, rule)| (*rule == GroupRule::Checkpoint).then_some(g));
        if !expected.eq(units.iter().map(|&(g, _)| g)) {
            return Err(CacheError::Publish("expected one unit per checkpoint group in spec order".into()));
        }
        for &(g, u) in units {
            self.check_sealed(g, u)?;
        }
        if !self.pages_complete(path, pos) {
            return Ok(CheckpointOutcome::Ignored);
        }

        self.retain_all(units)?;
        let outcome = match self.boundary(path, pos, now) {
            Ok(Some(id)) => {
                let r = self.record_mut(id);
                r.last_used = now;
                if r.checkpoint.is_some() {
                    CheckpointOutcome::Duplicate
                } else {
                    r.checkpoint = Some(Checkpoint { units: units.to_vec(), tier, last_restore: None, published: now });
                    self.cached.extend(units);
                    return Ok(CheckpointOutcome::Accepted);
                }
            }
            Ok(None) => CheckpointOutcome::Ignored,
            Err(e) => {
                self.release(units)?;
                return Err(e);
            }
        };
        self.release(units)?;
        Ok(outcome)
    }

    fn retain_all(&mut self, units: &[(GroupId, UnitId)]) -> Result<(), CacheError> {
        for (i, &(g, u)) in units.iter().enumerate() {
            if let Err(e) = self.stores[g].retain(u) {
                self.release(&units[..i])?;
                return Err(e.into());
            }
        }
        Ok(())
    }

    fn check_position(&self, path: &PrefixPath<'_>, pos: Pos, stride: Pos, name: &str) -> Result<(), CacheError> {
        if pos == 0 || !pos.is_multiple_of(stride) {
            return Err(CacheError::Publish(format!(
                "group {name:?}: no unit at position {pos} (units are at multiples of {stride})"
            )));
        }
        if pos as usize > path.tokens.len() {
            return Err(PrefixError::PastPath { pos, have: path.tokens.len(), keys: path.block_keys.len() }.into());
        }
        Ok(())
    }

    fn check_sealed(&self, group: GroupId, unit: UnitId) -> Result<(), CacheError> {
        if self.stores[group].state(unit)? != UnitState::Sealed {
            return Err(CacheError::Publish(format!(
                "group {:?}: unit {} is not sealed",
                self.spec.groups()[group].name,
                unit.0
            )));
        }
        Ok(())
    }

    fn exact_boundary(&self, path: &PrefixPath<'_>, pos: Pos) -> Option<BoundaryId> {
        self.hits(path, pos).last().and_then(|&(p, id)| (p == pos).then_some(id))
    }

    /// How many units of `group` `evict(group, u32::MAX)` would free right now. Changes nothing.
    pub fn evictable(&self, group: GroupId) -> u32 {
        if self.is_state(group) {
            return self.evictable_checkpoints(group, CheckpointTier::Protected);
        }

        // With no eviction limit, leaf order does not affect which parents become leaves.
        let mut children = vec![0; self.slots.len()];
        let mut leaves = Vec::new();
        for (id, r) in self.live_records() {
            children[id.index as usize] = r.children;
            if r.children == 0 {
                leaves.push(id);
            }
        }

        let mut freed = 0;
        while let Some(id) = leaves.pop() {
            let r = self.record(id);
            if !r.units().all(|&(g, u)| self.only_cached(g, u)) || !self.on_path(id, group) {
                continue;
            }
            freed += u32::from(r.pages.iter().any(|&(g, _)| g == group));
            if let Some(parent) = r.parent {
                let remaining = &mut children[parent.index as usize];
                *remaining -= 1;
                if *remaining == 0 {
                    leaves.push(parent);
                }
            }
        }
        freed
    }

    /// Free up to `want` units of `group`; returns how many were freed.
    pub fn evict(&mut self, group: GroupId, want: u32) -> Result<u32, CacheError> {
        let mut freed = 0;
        if self.is_state(group) {
            return self.evict_checkpoints(group, want, CheckpointTier::Protected);
        }
        // pages go with their whole leaf boundary, least recently used first; only paths with a
        // unit of `group` are touched
        let mut leaves: BinaryHeap<Reverse<(Tick, BoundaryId)>> =
            self.live_records().filter(|(_, r)| r.children == 0).map(|(id, r)| Reverse((r.last_used, id))).collect();
        while freed < want {
            let Some(Reverse((_, id))) = leaves.pop() else { break };
            let record = self.record(id);
            if !record.units().all(|&(g, u)| self.only_cached(g, u)) {
                continue; // a request still uses it: dropping it would free nothing
            }
            if !self.on_path(id, group) {
                continue; // no unit of `group` here or before: dropping it would not lead to one
            }
            let parent = record.parent;
            self.drop_checkpoint(id)?;
            for (g, u) in std::mem::take(&mut self.record_mut(id).pages) {
                self.cached.remove(&(g, u));
                let now_free = self.stores[g].release(u)?;
                if g == group && now_free {
                    freed += 1;
                }
            }
            self.forget(id)?;
            if let Some(p) = parent {
                let r = self.record(p);
                if r.children == 0 {
                    leaves.push(Reverse((r.last_used, p)));
                }
            }
        }
        Ok(freed)
    }

    /// Checkpoints eligible to make room for a new checkpoint in `tier`.
    pub fn evictable_checkpoints(&self, group: GroupId, tier: CheckpointTier) -> u32 {
        self.checkpoint_candidates(group, tier).count() as u32
    }

    /// Evict whole checkpoints in tier order, then by their own restore recency.
    pub fn evict_checkpoints(&mut self, group: GroupId, want: u32, tier: CheckpointTier) -> Result<u32, CacheError> {
        let mut found: Vec<_> = self.checkpoint_candidates(group, tier).collect();
        found.sort_unstable();
        found.truncate(want as usize);
        let freed = found.len() as u32;
        for (_, _, _, id) in found {
            self.drop_checkpoint(id)?;
            self.forget_empty_leaves(id)?;
        }
        Ok(freed)
    }

    fn checkpoint_candidates(
        &self,
        group: GroupId,
        max_tier: CheckpointTier,
    ) -> impl Iterator<Item = (CheckpointTier, Option<Tick>, Tick, BoundaryId)> + '_ {
        self.live_records().filter_map(move |(id, r)| {
            let c = r.checkpoint.as_ref()?;
            (c.tier <= max_tier
                && c.units.iter().any(|&(g, _)| g == group)
                && c.units.iter().all(|&(g, u)| self.only_cached(g, u)))
            .then_some((c.tier, c.last_restore, c.published, id))
        })
    }

    fn drop_checkpoint(&mut self, id: BoundaryId) -> Result<(), CacheError> {
        if let Some(c) = self.record_mut(id).checkpoint.take() {
            for (g, u) in c.units {
                self.cached.remove(&(g, u));
                self.stores[g].release(u)?;
            }
            match c.tier {
                CheckpointTier::Probation => self.evicted_probation += 1,
                CheckpointTier::Protected => self.evicted_protected += 1,
            }
        }
        Ok(())
    }

    // ---------------------------------------------------------------------------------------

    fn is_state(&self, group: GroupId) -> bool {
        matches!(self.spec.groups()[group].kind, GroupKind::State { .. })
    }

    /// `id` or a boundary before it holds a unit of `group`.
    fn on_path(&self, mut id: BoundaryId, group: GroupId) -> bool {
        loop {
            let r = self.record(id);
            if r.pages.iter().any(|&(g, _)| g == group) {
                return true;
            }
            match r.parent {
                Some(p) => id = p,
                None => return false,
            }
        }
    }

    /// The cache's reference is the only one, and nothing leases the unit.
    fn only_cached(&self, group: GroupId, u: UnitId) -> bool {
        let s = &self.stores[group];
        s.refs(u) == Ok(1) && s.leases(u) == Ok(0)
    }

    fn hits(&self, path: &PrefixPath<'_>, through: Pos) -> Vec<(Pos, BoundaryId)> {
        let mut hits = Vec::new();
        self.index.match_path(path, through, &mut hits);
        hits
    }

    fn resume(&self, hits: &[(Pos, BoundaryId)], cap: Pos, live: ReplayBase) -> Recipe {
        let positions: Vec<Pos> = hits.iter().map(|&(p, _)| p).collect();
        let unit_at = |pos: Pos, group: GroupId| -> Option<UnitId> {
            let i = positions.binary_search(&pos).ok()?;
            self.record(hits[i].1).units().find(|(g, _)| *g == group).map(|&(_, u)| u)
        };
        best_resume(&self.rules, cap, &positions, &unit_at, live)
    }

    /// Whether every page a restore at `pos` needs is cached (`best_resume`'s rule, through
    /// `required_pages`, for every coverage). `pos` is a multiple of every page size:
    /// checkpoints sit at multiples of the step.
    fn pages_complete(&self, path: &PrefixPath<'_>, pos: Pos) -> bool {
        let hits = self.hits(path, pos);
        let positions: Vec<Pos> = hits.iter().map(|&(p, _)| p).collect();
        self.rules.groups().iter().enumerate().all(|(g, rule)| match *rule {
            GroupRule::Pages { block_size, coverage, .. } => {
                super::resume::required_pages(pos, block_size, coverage, pos).all(|k| {
                    positions
                        .binary_search(&((k + 1) * block_size))
                        .is_ok_and(|i| self.record(hits[i].1).pages.iter().any(|(x, _)| *x == g))
                })
            }
            _ => true,
        })
    }

    /// The boundary at `pos` of `path`, created (with every boundary before it) if missing.
    /// `None` if the index records nothing.
    fn boundary(&mut self, path: &PrefixPath<'_>, pos: Pos, now: Tick) -> Result<Option<BoundaryId>, CacheError> {
        let base = self.rules.base_block_size();
        let hits = self.hits(path, pos);
        let mut parent = hits.last().map(|&(_, id)| id);
        let mut at = hits.last().map_or(0, |&(p, _)| p);
        if at == pos {
            return Ok(parent);
        }
        while at < pos {
            at += base;
            let id = self.alloc_slot();
            match self.index.intern(path, at, id)? {
                InternOutcome::Inserted => {
                    let record = Record { parent, children: 0, pages: Vec::new(), checkpoint: None, last_used: now };
                    self.slots[id.index as usize].record = Some(record);
                    if let Some(p) = parent {
                        self.record_mut(p).children += 1;
                    }
                    parent = Some(id);
                }
                InternOutcome::Existing(existing) => {
                    self.free_slots.push(id.index);
                    parent = Some(existing);
                }
                InternOutcome::Ignored => {
                    self.free_slots.push(id.index);
                    return Ok(None);
                }
            }
        }
        Ok(parent)
    }

    /// Forget `id` if it is a leaf with no units, then its parent the same way.
    fn forget_empty_leaves(&mut self, mut id: BoundaryId) -> Result<(), CacheError> {
        loop {
            let r = self.record(id);
            if r.children > 0 || !r.pages.is_empty() || r.checkpoint.is_some() {
                return Ok(());
            }
            let parent = r.parent;
            self.forget(id)?;
            match parent {
                Some(p) => id = p,
                None => return Ok(()),
            }
        }
    }

    fn forget(&mut self, id: BoundaryId) -> Result<(), CacheError> {
        self.index.forget(id)?;
        let slot = &mut self.slots[id.index as usize];
        let record = slot.record.take().expect("live boundary");
        debug_assert!(record.pages.is_empty() && record.checkpoint.is_none() && record.children == 0);
        slot.generation += 1;
        self.free_slots.push(id.index);
        if let Some(p) = record.parent {
            self.record_mut(p).children -= 1;
        }
        Ok(())
    }

    fn alloc_slot(&mut self) -> BoundaryId {
        let index = self.free_slots.pop().unwrap_or_else(|| {
            self.slots.push(Slot::default());
            self.slots.len() as u32 - 1
        });
        BoundaryId { index, generation: self.slots[index as usize].generation }
    }

    fn live_records(&self) -> impl Iterator<Item = (BoundaryId, &Record)> {
        self.slots.iter().enumerate().filter_map(|(i, s)| {
            s.record.as_ref().map(|r| (BoundaryId { index: i as u32, generation: s.generation }, r))
        })
    }

    fn record(&self, id: BoundaryId) -> &Record {
        let slot = &self.slots[id.index as usize];
        debug_assert_eq!(slot.generation, id.generation);
        slot.record.as_ref().expect("live boundary")
    }

    fn record_mut(&mut self, id: BoundaryId) -> &mut Record {
        let slot = &mut self.slots[id.index as usize];
        debug_assert_eq!(slot.generation, id.generation);
        slot.record.as_mut().expect("live boundary")
    }
}

impl std::fmt::Debug for KvManager {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("KvManager").field("rules", &self.rules).field("stats", &self.stats()).finish()
    }
}

#[cfg(test)]
mod tests;
