//! Block store: the bookkeeping of one pool's units (docs/design.md, section 7.4.3).
//!
//! Only bookkeeping: which units are free, who holds them, which may be written. It never
//! touches device memory. Every unit is in one of these states:
//!
//! ```text
//! Free ──alloc──▶ Mutable ──seal──▶ Sealed
//!   ▲                │                 │
//!   └──── last release, no lease ◀─────┘
//! ```
//!
//! - `Mutable`: owned by exactly one holder (refcount 1) and writable, e.g. a sequence's
//!   live state or the KV block it is filling. Not shareable.
//! - `Sealed`: immutable from now on; any number of holders (sequences, the prefix index).
//! - `Null` (paged pools only): unit 0, never allocated, kept zero. Padding rows read it.
//!
//! A lease pins a unit while GPU work or a transfer uses it: a unit with leases is not freed
//! when its last holder releases it, only when its last lease ends too. A write lease needs a
//! `Mutable` unit and excludes every other lease; sealing waits until it ends.
//!
//! A unit whose last holder released it is on its way out, even while leases keep it: it
//! cannot be sealed, retained or leased again, only its remaining leases can end.
//!
//! Misuse (double release, writing a sealed unit, ...) is an error, never silently ignored:
//! the caller treats it as a bug and stops (design doc 7.10).

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};

/// A unit of one pool.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct UnitId(pub u32);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UnitState {
    Free,
    Mutable,
    Sealed,
    Null,
}

/// A pin on one unit, returned by [`BlockStore::lease`].
#[must_use = "a lease pins its unit until it is ended with BlockStore::end_lease"]
#[derive(Debug, PartialEq, Eq, Hash)]
pub struct Lease {
    /// The store that gave it: unit numbers and lease ids repeat between stores.
    store: u64,
    id: u64,
    unit: UnitId,
    write: bool,
}

impl Lease {
    pub fn unit(&self) -> UnitId {
        self.unit
    }

    /// [`BlockStore::id`] of the store that gave it.
    pub fn store_id(&self) -> u64 {
        self.store
    }

    /// Whether this is a write lease.
    pub fn is_write(&self) -> bool {
        self.write
    }
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum BlockError {
    #[error("no free unit ({capacity} units, all in use)")]
    Exhausted { capacity: u32 },
    #[error("unit {0} does not exist")]
    NoSuchUnit(u32),
    #[error("unit {unit} is {state:?}; {action} needs {need}")]
    State { unit: u32, state: UnitState, action: &'static str, need: &'static str },
    #[error("unit {unit} has a write lease; {action} must wait until it ends")]
    WriteLeased { unit: u32, action: &'static str },
    #[error("unit {unit} has {leases} other lease(s); a write lease must be the only one")]
    Leased { unit: u32, leases: u32 },
    #[error("lease {0} is not active (ended twice?)")]
    StaleLease(u64),
    #[error("the lease of unit {unit} is of another pool's block store")]
    ForeignLease { unit: u32 },
}

#[derive(Clone, Copy, Debug)]
struct Unit {
    state: UnitState,
    refs: u32,
    leases: u32,
    write_leased: bool,
}

/// Bookkeeping of one pool of `capacity` equal units.
#[derive(Debug)]
pub struct BlockStore {
    id: u64,
    units: Vec<Unit>,
    /// Free units; the most recently freed is reused first.
    free: Vec<u32>,
    leases: HashMap<u64, (u32, bool)>,
    next_lease: u64,
}

impl BlockStore {
    /// `capacity` units. With `null_unit`, unit 0 is the null unit and is never allocated.
    pub fn new(capacity: u32, null_unit: bool) -> Self {
        let free_unit = Unit { state: UnitState::Free, refs: 0, leases: 0, write_leased: false };
        let mut units = vec![free_unit; capacity as usize];
        let first = if null_unit && capacity > 0 {
            units[0].state = UnitState::Null;
            1
        } else {
            0
        };
        // pop() hands out the lowest unit first
        let free = (first..capacity).rev().collect();
        static NEXT_ID: AtomicU64 = AtomicU64::new(0);
        Self { id: NEXT_ID.fetch_add(1, Ordering::Relaxed), units, free, leases: HashMap::new(), next_lease: 0 }
    }

    /// Unique in the process.
    pub fn id(&self) -> u64 {
        self.id
    }

    /// Units in the pool, the null unit included.
    pub fn capacity(&self) -> u32 {
        self.units.len() as u32
    }

    pub fn free_count(&self) -> u32 {
        self.free.len() as u32
    }

    pub fn null_unit(&self) -> Option<UnitId> {
        self.units.first().filter(|u| u.state == UnitState::Null).map(|_| UnitId(0))
    }

    pub fn state(&self, u: UnitId) -> Result<UnitState, BlockError> {
        Ok(self.unit(u)?.state)
    }

    /// Holders of a unit.
    pub fn refs(&self, u: UnitId) -> Result<u32, BlockError> {
        Ok(self.unit(u)?.refs)
    }

    /// Active leases on a unit.
    pub fn leases(&self, u: UnitId) -> Result<u32, BlockError> {
        Ok(self.unit(u)?.leases)
    }

    /// A free unit, now `Mutable` with one holder: the caller.
    pub fn alloc(&mut self) -> Result<UnitId, BlockError> {
        let i = self.free.pop().ok_or(BlockError::Exhausted { capacity: self.capacity() })?;
        let u = &mut self.units[i as usize];
        debug_assert_eq!((u.state, u.refs, u.leases), (UnitState::Free, 0, 0));
        u.state = UnitState::Mutable;
        u.refs = 1;
        Ok(UnitId(i))
    }

    /// Make a `Mutable` unit immutable, so it can be shared. Call only after the GPU work
    /// that wrote it has completed.
    pub fn seal(&mut self, id: UnitId) -> Result<(), BlockError> {
        let u = self.unit_mut(id)?;
        if u.state != UnitState::Mutable || u.refs == 0 {
            return Err(state_err(id, u.state, "seal", "a held Mutable unit"));
        }
        if u.write_leased {
            return Err(BlockError::WriteLeased { unit: id.0, action: "seal" });
        }
        u.state = UnitState::Sealed;
        Ok(())
    }

    /// One more holder of a `Sealed` unit.
    pub fn retain(&mut self, id: UnitId) -> Result<(), BlockError> {
        let u = self.unit_mut(id)?;
        if u.state != UnitState::Sealed || u.refs == 0 {
            return Err(state_err(id, u.state, "retain", "a held Sealed unit"));
        }
        u.refs += 1;
        Ok(())
    }

    /// One holder fewer. Returns whether the unit became free (no holders and no leases).
    pub fn release(&mut self, id: UnitId) -> Result<bool, BlockError> {
        let u = self.unit_mut(id)?;
        if !matches!(u.state, UnitState::Mutable | UnitState::Sealed) || u.refs == 0 {
            return Err(state_err(id, u.state, "release", "a held unit"));
        }
        u.refs -= 1;
        Ok(self.free_if_unused(id))
    }

    /// Pin a held unit for GPU work or a transfer. A write lease needs a `Mutable` unit and
    /// no other lease; a read lease needs no write lease. The null unit can be read-leased.
    pub fn lease(&mut self, id: UnitId, write: bool) -> Result<Lease, BlockError> {
        let u = self.unit_mut(id)?;
        let held = u.refs > 0;
        match (u.state, write) {
            (UnitState::Mutable, _) | (UnitState::Sealed, false) if held => {}
            (UnitState::Null, false) => {}
            (state, true) => return Err(state_err(id, state, "a write lease", "a held Mutable unit")),
            (state, false) => return Err(state_err(id, state, "a lease", "a held unit")),
        }
        if u.write_leased {
            return Err(BlockError::WriteLeased { unit: id.0, action: "another lease" });
        }
        if write && u.leases > 0 {
            return Err(BlockError::Leased { unit: id.0, leases: u.leases });
        }
        u.leases += 1;
        u.write_leased = write;
        let lease = Lease { store: self.id, id: self.next_lease, unit: id, write };
        self.leases.insert(lease.id, (id.0, write));
        self.next_lease += 1;
        Ok(lease)
    }

    /// End a lease. Returns whether the unit became free.
    pub fn end_lease(&mut self, lease: Lease) -> Result<bool, BlockError> {
        if lease.store != self.id {
            return Err(BlockError::ForeignLease { unit: lease.unit.0 });
        }
        let (i, write) = self.leases.remove(&lease.id).ok_or(BlockError::StaleLease(lease.id))?;
        let u = &mut self.units[i as usize];
        u.leases -= 1;
        if write {
            u.write_leased = false;
        }
        Ok(self.free_if_unused(UnitId(i)))
    }

    fn free_if_unused(&mut self, id: UnitId) -> bool {
        let u = &mut self.units[id.0 as usize];
        if u.refs == 0 && u.leases == 0 && matches!(u.state, UnitState::Mutable | UnitState::Sealed) {
            u.state = UnitState::Free;
            self.free.push(id.0);
            true
        } else {
            false
        }
    }

    fn unit(&self, id: UnitId) -> Result<&Unit, BlockError> {
        self.units.get(id.0 as usize).ok_or(BlockError::NoSuchUnit(id.0))
    }

    fn unit_mut(&mut self, id: UnitId) -> Result<&mut Unit, BlockError> {
        self.units.get_mut(id.0 as usize).ok_or(BlockError::NoSuchUnit(id.0))
    }
}

fn state_err(id: UnitId, state: UnitState, action: &'static str, need: &'static str) -> BlockError {
    BlockError::State { unit: id.0, state, action, need }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn null_unit_is_never_allocated() {
        let mut s = BlockStore::new(3, true);
        assert_eq!(s.null_unit(), Some(UnitId(0)));
        assert_eq!(s.free_count(), 2);
        assert_eq!(s.alloc().unwrap(), UnitId(1));
        assert_eq!(s.alloc().unwrap(), UnitId(2));
        assert_eq!(s.alloc().unwrap_err(), BlockError::Exhausted { capacity: 3 });
        assert_eq!(s.state(UnitId(0)).unwrap(), UnitState::Null);
        assert!(s.release(UnitId(0)).is_err());
        assert!(s.lease(UnitId(0), true).is_err());
        let l = s.lease(UnitId(0), false).unwrap(); // padding rows read it
        assert!(!s.end_lease(l).unwrap());
        assert_eq!(s.state(UnitId(0)).unwrap(), UnitState::Null);

        let s = BlockStore::new(2, false);
        assert_eq!(s.null_unit(), None);
        assert_eq!(s.free_count(), 2);
    }

    #[test]
    fn lifecycle_mutable_sealed_shared_free() {
        let mut s = BlockStore::new(4, false);
        let u = s.alloc().unwrap();
        assert_eq!((s.state(u).unwrap(), s.refs(u).unwrap()), (UnitState::Mutable, 1));
        assert!(s.retain(u).is_err(), "a Mutable unit is not shareable");
        s.seal(u).unwrap();
        assert!(s.seal(u).is_err());
        s.retain(u).unwrap(); // e.g. the prefix index
        s.retain(u).unwrap(); // a second sequence
        assert_eq!(s.refs(u).unwrap(), 3);
        assert!(!s.release(u).unwrap());
        assert!(!s.release(u).unwrap());
        assert!(s.release(u).unwrap());
        assert_eq!(s.state(u).unwrap(), UnitState::Free);
        assert_eq!(s.free_count(), 4);
        // double release
        assert!(matches!(s.release(u), Err(BlockError::State { action: "release", .. })));
        // freed units are reused first
        assert_eq!(s.alloc().unwrap(), u);
        assert!(s.state(UnitId(9)).is_err());
    }

    #[test]
    fn leases_keep_units_alive() {
        let mut s = BlockStore::new(2, false);
        let u = s.alloc().unwrap();
        let w = s.lease(u, true).unwrap();
        // released by its holder while the GPU still writes it: not freed yet
        assert!(!s.release(u).unwrap());
        assert_eq!(s.free_count(), 1);
        assert!(s.end_lease(w).unwrap());
        assert_eq!(s.free_count(), 2);
    }

    #[test]
    fn write_leases_are_exclusive() {
        let mut s = BlockStore::new(2, false);
        let u = s.alloc().unwrap();
        let r = s.lease(u, false).unwrap();
        assert_eq!(s.leases(u).unwrap(), 1);
        assert_eq!(s.lease(u, true).unwrap_err(), BlockError::Leased { unit: u.0, leases: 1 });
        assert!(!s.end_lease(r).unwrap());
        let w = s.lease(u, true).unwrap();
        assert!(matches!(s.lease(u, false), Err(BlockError::WriteLeased { .. })));
        assert!(matches!(s.seal(u), Err(BlockError::WriteLeased { action: "seal", .. })));
        assert!(!s.end_lease(w).unwrap());
        s.seal(u).unwrap();
        // sealed: readable by many, writable by none
        assert!(matches!(s.lease(u, true), Err(BlockError::State { .. })));
        let a = s.lease(u, false).unwrap();
        let b = s.lease(u, false).unwrap();
        assert_ne!(a, b);
        assert_eq!(a.unit(), u);
        assert!(!s.end_lease(a).unwrap());
        assert!(!s.end_lease(b).unwrap());
    }

    #[test]
    fn free_units_cannot_be_used() {
        let mut s = BlockStore::new(2, false);
        let u = UnitId(1);
        assert!(s.seal(u).is_err());
        assert!(s.retain(u).is_err());
        assert!(s.lease(u, false).is_err());
        assert!(s.release(u).is_err());
    }

    #[test]
    fn units_awaiting_free_cannot_come_back() {
        // the last holder released a unit the GPU still reads: only its lease may end now
        let mut s = BlockStore::new(2, false);
        let u = s.alloc().unwrap();
        s.seal(u).unwrap();
        let l = s.lease(u, false).unwrap();
        assert!(!s.release(u).unwrap());
        assert_eq!((s.state(u).unwrap(), s.refs(u).unwrap()), (UnitState::Sealed, 0));
        assert!(matches!(s.retain(u), Err(BlockError::State { action: "retain", .. })));
        assert!(matches!(s.lease(u, false), Err(BlockError::State { action: "a lease", .. })));
        assert!(s.release(u).is_err());
        assert!(s.end_lease(l).unwrap());
        assert_eq!(s.state(u).unwrap(), UnitState::Free);

        // same for a Mutable unit being written
        let u = s.alloc().unwrap();
        let w = s.lease(u, true).unwrap();
        assert!(!s.release(u).unwrap());
        assert!(s.end_lease(w).is_ok_and(|freed| freed));
        let u = s.alloc().unwrap();
        let r = s.lease(u, false).unwrap();
        assert!(!s.release(u).unwrap());
        assert!(matches!(s.seal(u), Err(BlockError::State { action: "seal", .. })));
        assert!(matches!(s.lease(u, true), Err(BlockError::State { action: "a write lease", .. })));
        assert!(s.end_lease(r).unwrap());
    }

    #[test]
    fn stale_lease() {
        let mut s = BlockStore::new(1, false);
        let u = s.alloc().unwrap();
        let l = s.lease(u, false).unwrap();
        let copy = Lease { store: l.store, id: l.id, unit: l.unit, write: l.write };
        s.end_lease(l).unwrap();
        assert_eq!(s.end_lease(copy).unwrap_err(), BlockError::StaleLease(0));
    }

    #[test]
    fn lease_of_another_store() {
        // both stores' first lease, of the same unit
        let (mut a, mut b) = (BlockStore::new(1, false), BlockStore::new(1, false));
        let (u, v) = (a.alloc().unwrap(), b.alloc().unwrap());
        let (la, lb) = (a.lease(u, true).unwrap(), b.lease(v, true).unwrap());
        assert_ne!(la, lb);
        assert_eq!(a.end_lease(lb).unwrap_err(), BlockError::ForeignLease { unit: 0 });
        assert_eq!(a.leases(u).unwrap(), 1, "still pinned");
        assert!(!a.end_lease(la).unwrap());
    }
}
