//! Values: tensors that stages leave in device memory for the computations after them.
//!
//! A value is known before it exists: [`Values::open`] gives its shape, dtype and content digest a
//! [`ValueId`] while the call that will fill it still waits, so that whoever takes it can be
//! planned. Values of equal digest are one value: a second call with the same inputs gets the
//! first one's outputs, running or done.
//!
//! Every holder counts (a handle in Python, a request that reads the value). Once nobody holds a
//! value it stays for reuse until its memory is needed; then the one unused for longest goes first.
//! A value nobody holds and that no step has filled yet is dropped, and its call never runs.
//!
//! Requests hold values while they wait for more, so a pool can fill up with parts of what several
//! of them need. Until a request that has all its values *pins* them, their places are not known to
//! anybody, and they can be moved: when a pool is stuck, [`crate::rank::Rank::unstick`] takes the
//! others' values to host memory and reserves the pool for the request that waits longest.
//!
//! Memory: each stage has a pool of its own, cut into units of [`UNIT`] bytes, so a full pool only
//! ever holds up the stage that fills it. A value takes whole units, not necessarily adjacent ones:
//! [`Values::segments`] lists its bytes in order.

use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap};
use std::ops::Range;
use std::rc::Rc;

use openinfer_api::dtype::DType;
use openinfer_api::memory::DeviceRegion;

use crate::cache::{BlockStore, UnitId};

pub const UNIT: u64 = 256 << 10;

/// SHA-256 of what a value is computed from.
pub type ValueDigest = [u8; 32];

/// A value of one rank. Ids are not reused.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ValueId(pub u64);

/// A pool of the store, one per stage.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PoolId(usize);

/// The store as the parts of one device thread share it.
pub type SharedValues = Rc<RefCell<Values>>;

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("value {0:?} does not exist (its handle was released, or it is another rank's)")]
pub struct NoValue(pub ValueId);

/// What a value is, known from the moment it is opened.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ValueInfo {
    pub digest: ValueDigest,
    pub shape: Vec<i64>,
    pub dtype: DType,
    pub bytes: u64,
}

#[derive(Debug)]
struct Entry {
    info: ValueInfo,
    pool: usize,
    units: Vec<UnitId>,
    ready: bool,
    holders: u32,
    /// Requests that read it where it is.
    pins: u32,
    /// [`Values::clock`] when it was last released: the order of eviction.
    used: u64,
}

#[derive(Debug)]
struct Pool {
    region: DeviceRegion,
    store: BlockStore,
    /// Something did not fit since the last [`Values::take_blocked`].
    blocked: bool,
    /// While one of these is wanted and not there, nothing else gets memory.
    reserved: Vec<ValueId>,
    /// Only the group leader may end a retry, even for a shard with no local holders.
    group_retry: bool,
}

/// Counts since the store was made.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ValueStats {
    pub computed: u64,
    /// Opened again while they were there.
    pub reused: u64,
    pub evicted: u64,
}

#[derive(Debug, Default)]
pub struct Values {
    pools: Vec<Pool>,
    entries: BTreeMap<ValueId, Entry>,
    by_digest: HashMap<ValueDigest, ValueId>,
    next: u64,
    clock: u64,
    stats: ValueStats,
}

impl Values {
    pub fn shared() -> SharedValues {
        SharedValues::default()
    }

    pub fn add_pool(&mut self, region: DeviceRegion) -> PoolId {
        let units = u32::try_from(region.len() / UNIT).unwrap_or(u32::MAX);
        self.pools.push(Pool {
            region,
            store: BlockStore::new(units, false),
            blocked: false,
            reserved: Vec::new(),
            group_retry: false,
        });
        PoolId(self.pools.len() - 1)
    }

    /// Whether `ids`, and `more` units in some pools, can all be there at the same time; else the bytes of a
    /// pool where they cannot, and what they take.
    pub fn fit_together(&self, ids: &[ValueId], more: &[(PoolId, u64)]) -> Result<(), (u64, u64)> {
        let mut need = vec![0u64; self.pools.len()];
        more.iter().for_each(|&(pool, units)| need[pool.0] += units);
        for id in ids.iter().collect::<std::collections::BTreeSet<_>>() {
            let Some(e) = self.entries.get(id) else { continue };
            need[e.pool] += e.info.bytes.div_ceil(UNIT);
        }
        let have = self.pools.iter().map(|p| u64::from(p.store.capacity()));
        need.into_iter().zip(have).find(|(n, h)| n > h).map_or(Ok(()), |(n, h)| Err((h * UNIT, n * UNIT)))
    }

    /// Hold the value `info` describes. The flag: it is new, and the caller has to have it filled
    /// ([`Self::allocate`], then [`Self::fill`] once its data is there).
    pub fn open(&mut self, pool: PoolId, info: ValueInfo) -> (ValueId, bool) {
        if let Some(&id) = self.by_digest.get(&info.digest) {
            self.entries.get_mut(&id).expect("listed").holders += 1;
            self.stats.reused += 1;
            return (id, false);
        }
        let id = ValueId(self.next);
        self.next += 1;
        self.by_digest.insert(info.digest, id);
        self.entries
            .insert(id, Entry { info, pool: pool.0, units: Vec::new(), ready: false, holders: 1, pins: 0, used: 0 });
        (id, true)
    }

    fn entry(&self, id: ValueId) -> Result<&Entry, NoValue> {
        self.entries.get(&id).ok_or(NoValue(id))
    }

    pub fn info(&self, id: ValueId) -> Result<&ValueInfo, NoValue> {
        self.entry(id).map(|e| &e.info)
    }

    /// Whether the data is there (for work submitted to the rank's stream from now on).
    pub fn is_ready(&self, id: ValueId) -> Result<bool, NoValue> {
        self.entry(id).map(|e| e.ready)
    }

    /// Whether anybody still wants it.
    pub fn is_held(&self, id: ValueId) -> bool {
        self.entries.get(&id).is_some_and(|e| e.holders > 0)
    }

    pub fn hold(&mut self, id: ValueId) -> Result<(), NoValue> {
        self.entries.get_mut(&id).ok_or(NoValue(id))?.holders += 1;
        Ok(())
    }

    /// Keep a held, ready value where it is until [`Self::unpin`].
    pub fn pin(&mut self, id: ValueId) {
        let e = self.entries.get_mut(&id).filter(|e| e.ready && e.holders > 0).expect("held and ready");
        e.pins += 1;
    }

    pub fn unpin(&mut self, id: ValueId) {
        self.entries.get_mut(&id).filter(|e| e.pins > 0).expect("pinned").pins -= 1;
    }

    /// Undo one [`Self::open`] or [`Self::hold`].
    pub fn release(&mut self, id: ValueId) -> Result<(), NoValue> {
        self.clock += 1;
        let e = self.entries.get_mut(&id).filter(|e| e.holders > 0).ok_or(NoValue(id))?;
        e.holders -= 1;
        e.used = self.clock;
        Ok(())
    }

    /// Give the new values `ids`, all of one pool, their memory: all of them, or none if there is
    /// too little even after evicting what nobody holds.
    pub fn allocate(&mut self, ids: &[ValueId]) -> bool {
        let Some(pool) = ids.first().map(|id| self.entries[id].pool) else { return true };
        let entries = &self.entries;
        let Pool { reserved, group_retry, .. } = &mut self.pools[pool];
        if !*group_retry && !reserved.iter().any(|id| entries.get(id).is_some_and(|e| e.holders > 0 && !e.ready)) {
            reserved.clear();
        }
        if !reserved.is_empty() && !ids.iter().any(|id| reserved.contains(id)) {
            self.pools[pool].blocked = true;
            return false;
        }
        let units = |id: &ValueId| self.entries[id].info.bytes.div_ceil(UNIT) as u32;
        let need: u32 = ids.iter().map(units).sum();
        let mut free = self.pools[pool].store.free_count();
        let mut idle: Vec<(u64, ValueId, u32)> = self
            .entries
            .iter()
            .filter(|(_, e)| e.pool == pool && e.ready && e.holders == 0)
            .map(|(&id, e)| (e.used, id, e.units.len() as u32))
            .collect();
        idle.sort_unstable();
        let mut evict = Vec::new();
        for (_, id, units) in idle {
            if free >= need {
                break;
            }
            free += units;
            evict.push(id);
        }
        if free < need {
            self.pools[pool].blocked = true;
            return false;
        }
        for id in evict {
            self.remove(id);
            self.stats.evicted += 1;
        }
        for id in ids {
            let e = self.entries.get_mut(id).expect("opened");
            let store = &mut self.pools[pool].store;
            e.units = (0..e.info.bytes.div_ceil(UNIT)).map(|_| store.alloc().expect("counted")).collect();
            // neighbours next to each other: fewer copies
            e.units.sort_unstable();
        }
        true
    }

    /// Undo a successful allocation before publication, retaining the digest and callers.
    pub(crate) fn unallocate(&mut self, ids: &[ValueId]) {
        for id in ids {
            let e = self.entries.get_mut(id).expect("held while prepared");
            for unit in std::mem::take(&mut e.units) {
                self.pools[e.pool].store.release(unit).expect("allocated");
            }
        }
    }

    /// The data of `id` is in its memory, or will be when the work queued on the rank's stream
    /// has run.
    pub fn fill(&mut self, id: ValueId) {
        self.entries.get_mut(&id).expect("allocated").ready = true;
        self.stats.computed += 1;
    }

    /// The pools something did not fit in since this was last asked.
    pub(crate) fn take_blocked(&mut self) -> Vec<PoolId> {
        let blocked =
            |(i, p): (usize, &mut Pool)| (std::mem::take(&mut p.blocked) && !p.group_retry).then_some(PoolId(i));
        self.pools.iter_mut().enumerate().filter_map(blocked).collect()
    }

    /// Whether memory of `pool` will be free again by itself, because a running request reads it.
    pub(crate) fn has_pins(&self, pool: PoolId) -> bool {
        self.entries.values().any(|e| e.pool == pool.0 && e.pins > 0)
    }

    /// Keep `pool`'s memory for `ids` (which are not ready) until they are. Returns whether that is new.
    pub(crate) fn reserve(&mut self, pool: PoolId, ids: Vec<ValueId>) -> bool {
        let new = self.pools[pool.0].reserved != ids;
        self.pools[pool.0].reserved = ids;
        new
    }

    pub(crate) fn group_reserve(&mut self, pool: PoolId, ids: Vec<ValueId>) {
        self.pools[pool.0].group_retry = !ids.is_empty();
        self.reserve(pool, ids);
    }

    pub(crate) fn pool_of(&self, id: ValueId) -> Option<PoolId> {
        self.entries.get(&id).map(|e| PoolId(e.pool))
    }

    /// What to move out of `pool` so that `ids` fit, sparing `keep`: values that are held but not
    /// pinned, the newest first. `None`: moving would not help.
    pub(crate) fn to_move(&self, pool: PoolId, ids: &[ValueId], keep: &[ValueId]) -> Option<Vec<ValueId>> {
        let units = |id: &ValueId| self.entries[id].info.bytes.div_ceil(UNIT);
        let need: u64 = ids.iter().map(units).sum();
        // what nobody holds goes without being moved
        let here = || self.entries.iter().filter(|(_, e)| e.pool == pool.0 && e.ready);
        let idle: u64 = here().filter(|(_, e)| e.holders == 0).map(|(id, _)| units(id)).sum();
        let mut free = u64::from(self.pools[pool.0].store.free_count()) + idle;
        let mut out = Vec::new();
        for (id, _) in here().filter(|(id, e)| e.holders > 0 && e.pins == 0 && !keep.contains(id)).rev() {
            if free >= need {
                break;
            }
            free += units(id);
            out.push(*id);
        }
        (free >= need).then_some(out)
    }

    /// The data of `id` is no longer in its memory, which is free again.
    pub(crate) fn unfill(&mut self, id: ValueId) {
        let e = self.entries.get_mut(&id).filter(|e| e.ready && e.pins == 0).expect("ready and not pinned");
        e.ready = false;
        for unit in std::mem::take(&mut e.units) {
            self.pools[e.pool].store.release(unit).expect("allocated once");
        }
    }

    /// Forget a value that nobody holds and that was not filled.
    pub fn drop_unfilled(&mut self, id: ValueId) {
        debug_assert!(!self.is_held(id) && !self.entries[&id].ready);
        self.remove(id);
    }

    /// After a member votes to cancel, a new equal call must acquire its own
    /// output. The original may still be required by another member.
    pub(crate) fn detach(&mut self, id: ValueId) {
        let digest = self.entries[&id].info.digest;
        if self.by_digest.get(&digest) == Some(&id) {
            self.by_digest.remove(&digest);
        }
    }

    fn remove(&mut self, id: ValueId) {
        self.detach(id);
        let e = self.entries.remove(&id).expect("listed");
        for unit in e.units {
            self.pools[e.pool].store.release(unit).expect("allocated once");
        }
    }

    /// Where the bytes `range` of `id` are, in order: device address and length. Adjacent units
    /// come as one.
    pub fn segments(&self, id: ValueId, range: Range<u64>) -> Result<Vec<(u64, u64)>, NoValue> {
        let e = self.entry(id)?;
        let base = self.pools[e.pool].region.ptr();
        let mut out: Vec<(u64, u64)> = Vec::new();
        let mut at = range.start;
        while at < range.end {
            let unit = &e.units[(at / UNIT) as usize];
            let len = (UNIT - at % UNIT).min(range.end - at);
            let ptr = base + u64::from(unit.0) * UNIT + at % UNIT;
            match out.last_mut() {
                Some((p, n)) if *p + *n == ptr => *n += len,
                _ => out.push((ptr, len)),
            }
            at += len;
        }
        Ok(out)
    }

    pub fn stats(&self) -> ValueStats {
        self.stats
    }

    /// Units in use and in total, over every pool.
    pub fn usage(&self) -> (u32, u32) {
        let total: u32 = self.pools.iter().map(|p| p.store.capacity()).sum();
        (total - self.pools.iter().map(|p| p.store.free_count()).sum::<u32>(), total)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::DeviceArena;
    use openinfer_api::memory::MemTag;

    fn values(units: u64) -> (Values, PoolId) {
        let arena = DeviceArena::with_capacity(0, units * UNIT).unwrap();
        let mut v = Values::default();
        let pool = v.add_pool(arena.carve(units * UNIT, MemTag::Encoder).unwrap());
        (v, pool)
    }

    fn info(digest: u8, bytes: u64) -> ValueInfo {
        ValueInfo { digest: [digest; 32], shape: vec![bytes as i64], dtype: DType::U8, bytes }
    }

    /// Opened, allocated and filled.
    fn filled(v: &mut Values, pool: PoolId, digest: u8, units: u64) -> ValueId {
        let (id, new) = v.open(pool, info(digest, units * UNIT));
        assert!(new && v.allocate(&[id]));
        v.fill(id);
        id
    }

    #[test]
    fn group_retry_survives_local_release_and_import() {
        let (mut v, pool) = values(1);
        let a = filled(&mut v, pool, 1, 1);
        let (b, _) = v.open(pool, info(2, UNIT));
        v.release(b).unwrap(); // another member still needs this batch
        v.unfill(a);
        v.group_reserve(pool, vec![b]);
        assert!(!v.allocate(&[a]));
        assert!(v.take_blocked().is_empty()); // local waiters cannot redirect the retry
        assert!(v.allocate(&[b]));
        v.fill(b);
        v.group_reserve(pool, vec![]);
        assert!(v.allocate(&[a]));
    }

    #[test]
    fn new_call_during_a_cancel_vote_survives_discard() {
        let (mut v, pool) = values(1);
        let (old, _) = v.open(pool, info(1, UNIT));
        v.release(old).unwrap();
        v.detach(old);
        let (new, missing) = v.open(pool, info(1, UNIT));
        assert!(missing);
        v.drop_unfilled(old);
        assert_eq!(v.open(pool, info(1, UNIT)), (new, false));
    }

    #[test]
    fn abort_a_reservation_keeps_values_and_their_holds() {
        let (mut v, pool) = values(2);
        let (a, _) = v.open(pool, info(1, UNIT));
        let (b, _) = v.open(pool, info(2, UNIT));
        assert!(v.allocate(&[a, b]));
        v.unallocate(&[a, b]);
        assert_eq!(v.open(pool, info(1, UNIT)), (a, false));
        v.release(a).unwrap();
        assert!(v.is_held(a) && !v.is_ready(a).unwrap());
        assert!(v.allocate(&[b, a]));
        v.fill(a);
        v.fill(b);
        assert!(v.is_ready(a).unwrap() && v.is_ready(b).unwrap());
    }

    #[test]
    fn equal_digests_are_one_value_from_the_start() {
        let (mut v, pool) = values(4);
        let (a, new) = v.open(pool, info(1, 10));
        assert!(new && !v.is_ready(a).unwrap());
        assert_eq!(v.open(pool, info(1, 10)), (a, false));
        assert!(v.allocate(&[a]));
        v.fill(a);
        assert!(v.is_ready(a).unwrap());
        v.release(a).unwrap();
        v.release(a).unwrap();
        // held by nobody, but still there
        assert_eq!(v.release(a), Err(NoValue(a)));
        assert_eq!(v.open(pool, info(1, 10)), (a, false));
        assert_eq!(v.stats(), ValueStats { computed: 1, reused: 2, evicted: 0 });
    }

    #[test]
    fn memory_comes_from_the_values_unused_for_longest() {
        let (mut v, pool) = values(4);
        let [a, b, c] = [1, 2, 3].map(|d| filled(&mut v, pool, d, 1));
        v.release(b).unwrap();
        v.release(a).unwrap();
        // two units: the free one and b's; a was released later, c is held
        let (d, _) = v.open(pool, info(4, UNIT + 1));
        assert!(v.allocate(&[d]));
        assert!(v.is_ready(b).is_err() && v.is_ready(a).is_ok() && v.is_ready(c).is_ok());
        assert_eq!(v.usage(), (4, 4));
        // nothing is evicted for what does not fit anyway
        let (e, _) = v.open(pool, info(5, 2 * UNIT));
        assert!(!v.allocate(&[e]) && v.is_ready(a).is_ok());
        assert_eq!(v.fit_together(&[a, d, a], &[]), Ok(()));
        assert_eq!(v.fit_together(&[a, d], &[(pool, 2)]), Err((4 * UNIT, 5 * UNIT)));
        assert_eq!(v.fit_together(&[a, c, d, e], &[]), Err((4 * UNIT, 6 * UNIT)));
        v.release(e).unwrap();
        v.drop_unfilled(e);
        assert!(v.info(e).is_err());
        assert_eq!(v.stats().evicted, 1);
    }

    #[test]
    fn segments_join_adjacent_units() {
        let (mut v, pool) = values(4);
        let ids = [1, 2, 3, 4].map(|d| filled(&mut v, pool, d, 1));
        let ptr = |v: &Values, id| v.segments(id, 0..1).unwrap()[0].0;
        let at = ids.map(|id| ptr(&v, id));
        for id in [ids[0], ids[1], ids[3]] {
            v.release(id).unwrap();
        }
        let x = filled(&mut v, pool, 9, 3);
        let got = v.segments(x, 10..3 * UNIT - 20).unwrap();
        assert_eq!(got.iter().map(|s| s.1).sum::<u64>(), 3 * UNIT - 30);
        assert_eq!(got.len(), 2, "two neighbours and one apart: {got:?}");
        assert!(got.iter().all(|&(p, n)| !(p..p + n).contains(&at[2])), "c is not touched");
        assert_eq!(v.segments(x, UNIT..UNIT).unwrap(), []);
    }
}
