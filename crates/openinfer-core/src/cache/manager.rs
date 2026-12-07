//! The KV manager: the cache units of every group, the prefix index over them, and the rules
//! that decide where a request can resume (docs/design.md 7.4.3).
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

/// One unit to publish: the page ending at `pos`, or the checkpoint at `pos`.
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

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CacheStats {
    pub boundaries: usize,
    /// Units attached to boundaries.
    pub cached_units: usize,
}

#[derive(Debug)]
struct Record {
    parent: Option<BoundaryId>,
    children: u32,
    units: Vec<(GroupId, UnitId)>,
    last_used: Tick,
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
    slots: Vec<Slot>,
    free_slots: Vec<u32>,
    /// Every unit attached to a boundary.
    cached: HashSet<(GroupId, UnitId)>,
}

impl KvManager {
    /// Bookkeeping for `pools`' units under `restore`, matched by `index`.
    pub fn new(pools: &CachePools, restore: StateRestore, index: Box<dyn PrefixIndex>) -> Result<Self, CacheError> {
        let spec = pools.spec().clone();
        let rules = RestoreRules::new(&spec, restore)?;
        let stores = pools.pools().iter().map(|p| p.store()).collect();
        Ok(Self { spec, rules, stores, index, slots: Vec::new(), free_slots: Vec::new(), cached: HashSet::new() })
    }

    pub fn spec(&self) -> &CacheSpec {
        &self.spec
    }

    pub fn rules(&self) -> &RestoreRules {
        &self.rules
    }

    /// Whether request paths must compute block keys for the index.
    pub fn needs_block_keys(&self) -> bool {
        self.index.needs_block_keys()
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
        let records = self.slots.iter().filter_map(|s| s.record.as_ref());
        let (boundaries, cached_units) = records.fold((0, 0), |(b, u), r| (b + 1, u + r.units.len()));
        CacheStats { boundaries, cached_units }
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
        for (i, &(g, u)) in held.iter().enumerate() {
            if let Err(e) = self.stores[g].retain(u) {
                for &(g, u) in &held[..i] {
                    self.stores[g].release(u).expect("retained just above");
                }
                return Err(e.into());
            }
        }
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

    /// Attach sealed units of `path` to the cache, in any order. Call only after the GPU work
    /// that wrote them completed (on every rank). The caller keeps its own references. A
    /// checkpoint is attached only if every all-past page group has every page before it, so the
    /// cache never keeps a checkpoint nothing can resume from.
    pub fn publish(
        &mut self,
        path: &PrefixPath<'_>,
        units: &[Published],
        now: Tick,
    ) -> Result<Vec<PublishOutcome>, CacheError> {
        let mut order: Vec<usize> = (0..units.len()).collect();
        order.sort_by_key(|&i| (units[i].pos, self.is_state(units[i].group)));
        let mut out = vec![PublishOutcome::Ignored; units.len()];
        for i in order {
            out[i] = self.publish_one(path, units[i], now)?;
        }
        Ok(out)
    }

    fn publish_one(&mut self, path: &PrefixPath<'_>, p: Published, now: Tick) -> Result<PublishOutcome, CacheError> {
        let group = &self.spec.groups()[p.group];
        // where this group's units can be used from: a page ends at a multiple of its block
        // size; a checkpoint sits where a request can resume (best_resume tries only multiples
        // of the step)
        let at = match (self.rules.groups()[p.group], &group.kind) {
            (GroupRule::Pages { block_size, .. }, _) => block_size,
            (GroupRule::Checkpoint, &GroupKind::State { checkpoint_align, .. }) => {
                lcm(checkpoint_align, self.rules.step())
            }
            _ => {
                return Err(CacheError::Publish(format!(
                    "group {:?}: nothing of it is cached in this restore mode",
                    group.name
                )))
            }
        };
        if p.pos == 0 || !p.pos.is_multiple_of(at) {
            return Err(CacheError::Publish(format!(
                "group {:?}: no unit at position {} (units are at multiples of {at})",
                group.name, p.pos
            )));
        }
        if p.pos as usize > path.tokens.len() {
            // checked before any boundary is created on the way to it
            let (have, keys) = (path.tokens.len(), path.block_keys.len());
            return Err(PrefixError::PastPath { pos: p.pos, have, keys }.into());
        }
        if self.stores[p.group].state(p.unit)? != UnitState::Sealed {
            return Err(CacheError::Publish(format!("group {:?}: unit {} is not sealed", group.name, p.unit.0)));
        }
        if self.is_state(p.group) && !self.pages_complete(path, p.pos) {
            return Ok(PublishOutcome::Ignored);
        }
        // the cache's reference first: if the unit cannot be held, no boundary is created
        self.stores[p.group].retain(p.unit)?;
        let outcome = match self.boundary(path, p.pos, now) {
            Ok(Some(id)) => {
                let record = self.record_mut(id);
                record.last_used = now;
                match record.units.iter().find(|(g, _)| *g == p.group) {
                    Some(&(_, existing)) => PublishOutcome::Duplicate(existing),
                    None => {
                        record.units.push((p.group, p.unit));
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

    /// How many units of `group` `evict(group, u32::MAX)` would free right now. Changes nothing.
    pub fn evictable(&self, group: GroupId) -> u32 {
        if self.is_state(group) {
            return self
                .live_records()
                .flat_map(|(_, r)| &r.units)
                .filter(|&&(g, u)| g == group && self.only_cached(g, u))
                .count() as u32;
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
            if !r.units.iter().all(|&(g, u)| self.only_cached(g, u)) || !self.on_path(id, group) {
                continue;
            }
            freed += u32::from(r.units.iter().any(|&(g, _)| g == group));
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
            // checkpoints can go one by one, oldest first
            let mut found: Vec<(Tick, BoundaryId, UnitId)> = self
                .live_records()
                .flat_map(|(id, r)| {
                    r.units.iter().filter(|(g, _)| *g == group).map(move |&(_, u)| (r.last_used, id, u))
                })
                .filter(|&(_, _, u)| self.only_cached(group, u))
                .collect();
            found.sort_unstable();
            for (_, id, u) in found {
                if freed >= want {
                    break;
                }
                self.record_mut(id).units.retain(|&(g, _)| g != group);
                self.cached.remove(&(group, u));
                freed += self.stores[group].release(u)? as u32;
                self.forget_empty_leaves(id)?;
            }
            return Ok(freed);
        }
        // pages go with their whole leaf boundary, least recently used first; only paths with a
        // unit of `group` are touched
        let mut leaves: BinaryHeap<Reverse<(Tick, BoundaryId)>> =
            self.live_records().filter(|(_, r)| r.children == 0).map(|(id, r)| Reverse((r.last_used, id))).collect();
        while freed < want {
            let Some(Reverse((_, id))) = leaves.pop() else { break };
            let record = self.record(id);
            if !record.units.iter().all(|&(g, u)| self.only_cached(g, u)) {
                continue; // a request still uses it: dropping it would free nothing
            }
            if !self.on_path(id, group) {
                continue; // no unit of `group` here or before: dropping it would not lead to one
            }
            let parent = record.parent;
            for (g, u) in std::mem::take(&mut self.record_mut(id).units) {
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

    // ---------------------------------------------------------------------------------------

    fn is_state(&self, group: GroupId) -> bool {
        matches!(self.spec.groups()[group].kind, GroupKind::State { .. })
    }

    /// `id` or a boundary before it holds a unit of `group`.
    fn on_path(&self, mut id: BoundaryId, group: GroupId) -> bool {
        loop {
            let r = self.record(id);
            if r.units.iter().any(|&(g, _)| g == group) {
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
            self.record(hits[i].1).units.iter().find(|(g, _)| *g == group).map(|&(_, u)| u)
        };
        best_resume(&self.rules, cap, &positions, &unit_at, live)
    }

    /// Every all-past page group has every page before `pos` on `path` (`pos` is a multiple of
    /// every page size: checkpoints sit at multiples of the step).
    fn pages_complete(&self, path: &PrefixPath<'_>, pos: Pos) -> bool {
        use openinfer_api::cache::Coverage;
        let hits = self.hits(path, pos);
        let positions: Vec<Pos> = hits.iter().map(|&(p, _)| p).collect();
        self.rules.groups().iter().enumerate().all(|(g, rule)| match *rule {
            GroupRule::Pages { block_size, coverage: Coverage::AllPast, .. } => (1..=pos / block_size).all(|k| {
                positions
                    .binary_search(&(k * block_size))
                    .is_ok_and(|i| self.record(hits[i].1).units.iter().any(|(x, _)| *x == g))
            }),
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
                    let record = Record { parent, children: 0, units: Vec::new(), last_used: now };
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
            if r.children > 0 || !r.units.is_empty() {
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
        debug_assert!(record.units.is_empty() && record.children == 0);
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

fn lcm(a: u32, b: u32) -> u32 {
    let (mut x, mut y) = (a, b);
    while y != 0 {
        (x, y) = (y, x % y);
    }
    a / x * b
}

impl std::fmt::Debug for KvManager {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("KvManager").field("rules", &self.rules).field("stats", &self.stats()).finish()
    }
}

#[cfg(test)]
mod tests;
