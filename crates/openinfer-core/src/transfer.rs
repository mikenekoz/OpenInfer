//! Transfer primitive: copy units of one cache group between two pools of it, without waiting
//! (docs/design.md 2.1, 7.4).
//!
//! The pools are places, not roles: GPU memory to pinned host memory (evicting to a tier), back
//! (fetching), or within one pool (a copy of a unit). Their layouts may differ: every entry and
//! part of a unit is copied from where the one pool keeps it to where the other does.
//!
//! The primitive's invariant, source and destination stay pinned until the copy is done, holds by
//! ownership: [`Transfers::submit`] takes a read lease on every source unit and a write lease on
//! every destination unit, and gives them back only once the copies have completed
//! ([`Done::moves`]). Only then can the caller end them, so no unit can be freed, sealed or written
//! by someone else in between, whatever its holders do.
//!
//! ```text
//! src.lease(u, false), dst.lease(v, true) ──submit──▶ copies queued on the transfer stream
//!                                                     │ poll / wait
//! end_lease, end_lease, seal(v) ◀──── Done { moves } ─┘
//! ```
//!
//! Leases order transfers against each other, and units are only leased once the GPU steps that
//! wrote them have completed (as for sealing), so the transfer stream never waits on the compute
//! stream. Which units to move, when, and where to is the business of the component above.
//!
//! Copies run on a stream of their own, so they overlap with steps. Between processes or machines
//! a transfer is another thing (a `Transport` component, M2); it will keep this contract.
//!
//! Lives on the device thread (`!Send`, like its stream). The leases themselves may come from a
//! [`BlockStore`](crate::cache::BlockStore) on another thread.

use std::collections::VecDeque;

use openinfer_api::cache::{Group, PoolPlacement};

use crate::cache::{Lease, Pool, PoolRegion};
use crate::device::{BackendError, Event, Stream};

/// One unit to copy: `src` leased from the source pool's store, `dst` from the destination's.
#[derive(Debug, PartialEq, Eq)]
pub struct Move {
    /// A read lease.
    pub src: Lease,
    /// A write lease.
    pub dst: Lease,
}

/// A submitted transfer; later ones compare greater.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct TransferId(u64);

/// A completed transfer: its data is in place, and the leases are the caller's to end.
#[must_use = "the moves hold the leases that pin their units"]
#[derive(Debug, PartialEq, Eq)]
pub struct Done {
    pub id: TransferId,
    pub moves: Vec<Move>,
}

#[derive(Debug, thiserror::Error)]
pub enum TransferError {
    /// Nothing was queued.
    #[error("transfer: {0}")]
    Invalid(String),
    #[error(transparent)]
    Backend(#[from] BackendError),
}

/// A refused transfer and its leases. With [`TransferError::Backend`] some copies may have been
/// queued; they have finished or failed by now.
#[derive(Debug, thiserror::Error)]
#[error("{error}")]
pub struct Refused {
    pub error: TransferError,
    pub moves: Vec<Move>,
}

/// One contiguous copy: `bytes` from `src` to `dst`, offsets into the two pools' regions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Copy {
    dst: u64,
    src: u64,
    bytes: u64,
}

/// One transfer queued on the stream and not returned to the caller yet.
#[derive(Debug)]
struct InFlight {
    id: TransferId,
    event: Event,
    moves: Vec<Move>,
    /// Keep both pool regions alive until the copies have completed.
    _regions: (PoolRegion, PoolRegion),
}

/// The transfers in flight on one device.
#[derive(Debug)]
pub struct Transfers {
    stream: Stream,
    in_flight: VecDeque<InFlight>,
    free_events: Vec<Event>,
    next_id: u64,
}

impl Transfers {
    pub fn new(device: u32) -> Result<Self, BackendError> {
        Ok(Self { stream: Stream::new(device)?, in_flight: VecDeque::new(), free_events: Vec::new(), next_id: 0 })
    }

    /// Queue the copy of every `moves[i].src` unit of `src` to the `moves[i].dst` unit of `dst`.
    /// Returns without waiting.
    ///
    /// Refused, with nothing queued, when the pools do not hold the same entries and parts (names,
    /// order, dtypes, shapes), a lease is not of its pool, a source lease is a write lease, a
    /// destination lease is a read lease, or there are no moves.
    pub fn submit(&mut self, src: &Pool, dst: &Pool, moves: Vec<Move>) -> Result<TransferId, Refused> {
        if let Err(msg) = validate(src, dst, &moves) {
            return Err(Refused { error: TransferError::Invalid(msg), moves });
        }
        let event = match self.free_events.pop() {
            Some(e) => e,
            None => match Event::new(false) {
                Ok(e) => e,
                Err(e) => return Err(Refused { error: e.into(), moves }),
            },
        };
        let units: Vec<(u32, u32)> = moves.iter().map(|m| (m.src.unit().0, m.dst.unit().0)).collect();
        let plan = copies(src.group(), src.placement(), dst.placement(), &units);
        let (src_base, dst_base) = (src.region().ptr(), dst.region().ptr());
        let mut queued = false;
        let mut err = None;
        for c in &plan {
            // SAFETY: units are in bounds, leases pin them until the recorded event completes,
            // and both pool regions stay alive until then (or until synchronize() below).
            if let Err(e) = unsafe { self.stream.copy_async(dst_base + c.dst, src_base + c.src, c.bytes) } {
                err = Some(e);
                break;
            }
            queued = true;
        }
        let err = err.or_else(|| event.record(&self.stream).err());
        if let Some(e) = err {
            if queued {
                let _ = self.stream.synchronize();
            }
            return Err(Refused { error: e.into(), moves });
        }
        let id = TransferId(self.next_id);
        self.next_id += 1;
        let regions = (src.region().clone(), dst.region().clone());
        self.in_flight.push_back(InFlight { id, event, moves, _regions: regions });
        Ok(id)
    }

    /// The transfers that have completed since the last call, in submission order. Never blocks.
    pub fn poll(&mut self) -> Result<Vec<Done>, BackendError> {
        // Count before popping so a backend error on a later event never drops earlier leases.
        let mut ready = 0;
        for t in &self.in_flight {
            if t.event.is_done()? {
                ready += 1;
            } else {
                break;
            }
        }
        Ok(self.drain_front(ready))
    }

    /// Block until `id` has completed; returns it and every earlier transfer not returned yet
    /// (nothing if `id` was returned before).
    pub fn wait(&mut self, id: TransferId) -> Result<Vec<Done>, BackendError> {
        let Some(idx) = self.in_flight.iter().position(|t| t.id == id) else {
            return Ok(Vec::new());
        };
        self.in_flight[idx].event.synchronize()?;
        Ok(self.drain_front(idx + 1))
    }

    /// Transfers submitted and not returned yet.
    pub fn in_flight(&self) -> usize {
        self.in_flight.len()
    }

    fn drain_front(&mut self, count: usize) -> Vec<Done> {
        let mut done = Vec::with_capacity(count);
        for t in self.in_flight.drain(..count) {
            self.free_events.push(t.event);
            done.push(Done { id: t.id, moves: t.moves });
        }
        done
    }
}

impl Drop for Transfers {
    fn drop(&mut self) {
        if self.in_flight.is_empty() {
            return;
        }
        // Wait for queued copies before dropping pool regions and leases.
        if let Err(e) = self.stream.synchronize() {
            eprintln!("openinfer: failed to synchronize the transfer stream on device {}: {e}", self.stream.device());
        }
    }
}

fn validate(src: &Pool, dst: &Pool, moves: &[Move]) -> Result<(), String> {
    if moves.is_empty() {
        return Err("no moves".into());
    }
    let (sg, dg) = (src.group(), dst.group());
    if sg.entries.len() != dg.entries.len() {
        return Err(format!(
            "source group {:?} has {} entries, destination group {:?} has {}",
            sg.name,
            sg.entries.len(),
            dg.name,
            dg.entries.len()
        ));
    }
    for (e, (se, de)) in sg.entries.iter().zip(&dg.entries).enumerate() {
        if se.name != de.name {
            return Err(format!("entry {e}: source has {:?}, destination has {:?}", se.name, de.name));
        }
        if se.parts.len() != de.parts.len() {
            return Err(format!(
                "entry {:?}: source has {} parts, destination has {}",
                se.name,
                se.parts.len(),
                de.parts.len()
            ));
        }
        for (p, (sp, dp)) in se.parts.iter().zip(&de.parts).enumerate() {
            if sp.name != dp.name {
                return Err(format!(
                    "entry {:?} part {p}: source has {:?}, destination has {:?}",
                    se.name, sp.name, dp.name
                ));
            }
            if sp.dtype != dp.dtype {
                return Err(format!(
                    "entry {:?} part {:?}: dtype mismatch (source {}, destination {})",
                    se.name, sp.name, sp.dtype, dp.dtype
                ));
            }
            if sp.shape != dp.shape {
                return Err(format!(
                    "entry {:?} part {:?}: shape mismatch (source {:?}, destination {:?})",
                    se.name, sp.name, sp.shape, dp.shape
                ));
            }
        }
    }
    for (i, m) in moves.iter().enumerate() {
        let (su, du) = (m.src.unit().0, m.dst.unit().0);
        // a lease of the pool is also the proof that the unit exists there
        if !src.owns(&m.src) {
            return Err(format!("move {i}: the lease of source unit {su} is of another pool"));
        }
        if !dst.owns(&m.dst) {
            return Err(format!("move {i}: the lease of destination unit {du} is of another pool"));
        }
        if m.src.is_write() {
            return Err(format!("move {i}: source unit {su} has a write lease, expected a read lease"));
        }
        if !m.dst.is_write() {
            return Err(format!("move {i}: destination unit {du} has a read lease, expected a write lease"));
        }
    }
    Ok(())
}

/// The copies that move units `(src, dst)` between two placements of `group`: as few as possible,
/// so units that are neighbours in both pools, or parts that are, go in one copy.
fn copies(group: &Group, src: &PoolPlacement, dst: &PoolPlacement, units: &[(u32, u32)]) -> Vec<Copy> {
    let n_parts: usize = group.entries.iter().map(|e| e.parts.len()).sum();
    let mut out = Vec::with_capacity(n_parts * units.len());
    for (e, entry) in group.entries.iter().enumerate() {
        for (p, part) in entry.parts.iter().enumerate() {
            let bytes = part.bytes();
            let (sp, dp) = (src.parts[e][p], dst.parts[e][p]);
            for &(su, du) in units {
                out.push(Copy {
                    dst: dp.offset + u64::from(du) * dp.unit_stride,
                    src: sp.offset + u64::from(su) * sp.unit_stride,
                    bytes,
                });
            }
        }
    }
    // Destination ranges are disjoint (write leases are exclusive), so any two mergeable copies
    // are adjacent once sorted by destination offset.
    out.sort_unstable_by_key(|c| c.dst);
    out.dedup_by(|next, prev| {
        if prev.dst + prev.bytes == next.dst && prev.src + prev.bytes == next.src {
            prev.bytes += next.bytes;
            true
        } else {
            false
        }
    });
    out
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use openinfer_api::cache::{CacheSpec, PoolLayout};
    use openinfer_api::dtype::DType;
    use serde_json::json;

    use super::*;
    use crate::cache::{BlockStore, CachePools, UnitId, UnitState};
    use crate::device::{backend, DeviceArena, HostArena};

    const MIB: u64 = 1 << 20;

    fn read_bytes(addr: u64, bytes: u64) -> Vec<u8> {
        let mut out = vec![0u8; bytes as usize];
        unsafe { backend::memcpy(out.as_mut_ptr() as u64, addr, bytes).unwrap() };
        out
    }

    fn write_bytes(addr: u64, data: &[u8]) {
        unsafe { backend::memcpy(addr, data.as_ptr() as u64, data.len() as u64).unwrap() };
    }

    fn pattern(tag: u8, len: usize) -> Vec<u8> {
        (0..len).map(|i| tag.wrapping_mul(31).wrapping_add(i as u8)).collect()
    }

    fn lease_moves(src: &mut BlockStore, dst: &mut BlockStore, pairs: &[(UnitId, UnitId)]) -> Vec<Move> {
        pairs
            .iter()
            .map(|&(s, d)| Move { src: src.lease(s, false).unwrap(), dst: dst.lease(d, true).unwrap() })
            .collect()
    }

    fn kv_spec() -> CacheSpec {
        // Two entries with unequal part sizes (128 B and 64 B, 256 B aligned) so both layouts
        // contain alignment padding that transfers must not touch.
        let s = json!({"version": 1, "base_block_size": 4, "groups": [
            {"name": "kv", "kind": "paged", "block_size": 4, "entries": [
                {"name": "l0", "parts": [{"name": "k", "shape": [4, 2, 8], "dtype": "bf16"},
                                         {"name": "v", "shape": [2, 2, 8], "dtype": "bf16"}]},
                {"name": "l1", "parts": [{"name": "k", "shape": [4, 2, 8], "dtype": "bf16"},
                                         {"name": "v", "shape": [2, 2, 8], "dtype": "bf16"}]}]}]});
        CacheSpec::from_json(&s.to_string()).unwrap()
    }

    #[test]
    fn device_host_roundtrip_across_layouts() {
        let dev_arena = DeviceArena::with_capacity(0, MIB).unwrap();
        let host_arena = HostArena::reserve(MIB).unwrap();
        let pools = CachePools::carve(&dev_arena, kv_spec(), &[6]).unwrap();
        let dev = pools.pool(0);
        let mut host_group = dev.group().clone();
        host_group.layout = PoolLayout::UnitMajor;
        let host = Pool::carve_host(&host_arena, host_group, 5).unwrap();

        let mut dev_store = dev.store();
        let mut host_store = host.store();
        let mut transfers = Transfers::new(0).unwrap();

        let dev_units: Vec<UnitId> = (0..5).map(|_| dev_store.alloc().unwrap()).collect();
        let host_units: Vec<UnitId> = (0..5).map(|_| host_store.alloc().unwrap()).collect();
        for &u in &dev_units {
            for (e, entry) in dev.group().entries.iter().enumerate() {
                for (p, part) in entry.parts.iter().enumerate() {
                    let tag = (u.0 as u8) * 16 + (e as u8) * 4 + p as u8 + 1;
                    write_bytes(dev.part_address(e, p, u64::from(u.0)), &pattern(tag, part.bytes() as usize));
                }
            }
        }
        let sentinel = 0xeeu8;
        write_bytes(host.region().ptr(), &vec![sentinel; host.region().len() as usize]);

        // Evict device units [1, 3, 4] -> host units [1, 2, 4] (leaving host 0 and 3 untouched).
        let evict_pairs = [(dev_units[0], host_units[1]), (dev_units[2], host_units[2]), (dev_units[3], host_units[4])];
        let moves = lease_moves(&mut dev_store, &mut host_store, &evict_pairs);
        let id = transfers.submit(dev, &host, moves).unwrap();
        let done = transfers.wait(id).unwrap();
        assert_eq!(done.len(), 1);
        assert_eq!(done[0].id, id);
        assert_eq!(transfers.in_flight(), 0);
        for m in done.into_iter().flat_map(|d| d.moves) {
            assert!(!dev_store.end_lease(m.src).unwrap());
            assert!(!host_store.end_lease(m.dst).unwrap());
        }

        // Check every copied part and confirm neighbour units and padding still hold the sentinel.
        let mut expected_host = vec![sentinel; host.region().len() as usize];
        for &(su, du) in &evict_pairs {
            for (e, entry) in host.group().entries.iter().enumerate() {
                for (p, part) in entry.parts.iter().enumerate() {
                    let tag = (su.0 as u8) * 16 + (e as u8) * 4 + p as u8 + 1;
                    let off = (host.part_address(e, p, u64::from(du.0)) - host.region().ptr()) as usize;
                    let len = part.bytes() as usize;
                    expected_host[off..off + len].copy_from_slice(&pattern(tag, len));
                }
            }
        }
        assert_eq!(read_bytes(host.region().ptr(), host.region().len()), expected_host);

        // Fetch host units [1, 4] back into device units [2, 5] (leaving 0, 1, 3, 4 untouched).
        let fetch_pairs = [(host_units[1], dev_units[1]), (host_units[4], dev_units[4])];
        let moves = lease_moves(&mut host_store, &mut dev_store, &fetch_pairs);
        let id = transfers.submit(&host, dev, moves).unwrap();
        for m in transfers.wait(id).unwrap().into_iter().flat_map(|d| d.moves) {
            assert!(!host_store.end_lease(m.src).unwrap());
            assert!(!dev_store.end_lease(m.dst).unwrap());
        }

        let expected_source = [
            (dev_units[0], dev_units[0]),
            (dev_units[1], dev_units[0]),
            (dev_units[2], dev_units[2]),
            (dev_units[3], dev_units[3]),
            (dev_units[4], dev_units[3]),
        ];
        for (e, entry) in dev.group().entries.iter().enumerate() {
            for (p, part) in entry.parts.iter().enumerate() {
                assert_eq!(read_bytes(dev.part_address(e, p, 0), part.bytes()), vec![0u8; part.bytes() as usize]);
                for &(unit, orig) in &expected_source {
                    let tag = (orig.0 as u8) * 16 + (e as u8) * 4 + p as u8 + 1;
                    assert_eq!(
                        read_bytes(dev.part_address(e, p, u64::from(unit.0)), part.bytes()),
                        pattern(tag, part.bytes() as usize)
                    );
                }
            }
        }

        // Same-pool copy: device unit 3 -> device unit 1.
        let moves = vec![Move {
            src: dev_store.lease(dev_units[2], false).unwrap(),
            dst: dev_store.lease(dev_units[0], true).unwrap(),
        }];
        let id = transfers.submit(dev, dev, moves).unwrap();
        for m in transfers.wait(id).unwrap().into_iter().flat_map(|d| d.moves) {
            assert!(!dev_store.end_lease(m.src).unwrap());
            assert!(!dev_store.end_lease(m.dst).unwrap());
        }
        for (e, entry) in dev.group().entries.iter().enumerate() {
            for (p, part) in entry.parts.iter().enumerate() {
                let tag = (dev_units[2].0 as u8) * 16 + (e as u8) * 4 + p as u8 + 1;
                assert_eq!(
                    read_bytes(dev.part_address(e, p, u64::from(dev_units[0].0)), part.bytes()),
                    pattern(tag, part.bytes() as usize)
                );
            }
        }
    }

    #[test]
    fn leases_pin_units_until_completion_and_wait_orders_transfers() {
        let dev_arena = DeviceArena::with_capacity(0, MIB).unwrap();
        let host_arena = HostArena::reserve(MIB).unwrap();
        let pools = CachePools::carve(&dev_arena, kv_spec(), &[5]).unwrap();
        let dev = pools.pool(0);
        let host = Pool::carve_host(&host_arena, dev.group().clone(), 4).unwrap();
        let mut src_store = dev.store();
        let mut dst_store = host.store();
        let mut transfers = Transfers::new(0).unwrap();

        let (u1, u2, u3) = (src_store.alloc().unwrap(), src_store.alloc().unwrap(), src_store.alloc().unwrap());
        let (v1, v2, v3) = (dst_store.alloc().unwrap(), dst_store.alloc().unwrap(), dst_store.alloc().unwrap());
        src_store.seal(u1).unwrap();

        let t1 = transfers.submit(dev, &host, lease_moves(&mut src_store, &mut dst_store, &[(u1, v1)])).unwrap();
        let t2 = transfers.submit(dev, &host, lease_moves(&mut src_store, &mut dst_store, &[(u2, v2)])).unwrap();
        let t3 = transfers.submit(dev, &host, lease_moves(&mut src_store, &mut dst_store, &[(u3, v3)])).unwrap();
        assert!(t1 < t2 && t2 < t3);
        assert_eq!(transfers.in_flight(), 3);

        // Last holders release u1 and v1 while t1 is in flight: leases keep both pinned.
        assert!(!src_store.release(u1).unwrap());
        assert!(!dst_store.release(v1).unwrap());
        assert_eq!(src_store.state(u1).unwrap(), UnitState::Sealed);
        assert_eq!(dst_store.state(v1).unwrap(), UnitState::Mutable);
        assert!(dst_store.seal(v2).is_err());

        // wait(t2) returns t1 and t2 in submission order, leaving t3 in flight.
        let done = transfers.wait(t2).unwrap();
        let ids: Vec<TransferId> = done.iter().map(|d| d.id).collect();
        assert_eq!(ids, vec![t1, t2]);
        assert_eq!(transfers.in_flight(), 1);
        assert!(transfers.wait(t1).unwrap().is_empty());
        assert!(transfers.wait(t2).unwrap().is_empty());

        let mut done_iter = done.into_iter();
        for m in done_iter.next().unwrap().moves {
            assert!(src_store.end_lease(m.src).unwrap());
            assert!(dst_store.end_lease(m.dst).unwrap());
        }
        assert_eq!(src_store.state(u1).unwrap(), UnitState::Free);
        assert_eq!(dst_store.state(v1).unwrap(), UnitState::Free);
        for m in done_iter.next().unwrap().moves {
            assert!(!src_store.end_lease(m.src).unwrap());
            assert!(!dst_store.end_lease(m.dst).unwrap());
        }
        dst_store.seal(v2).unwrap();

        // Synchronize the device so poll() observes t3 as completed on both CPU and GPU backends.
        backend::device_synchronize().unwrap();
        let rest = transfers.poll().unwrap();
        assert_eq!(rest.len(), 1);
        assert_eq!(rest[0].id, t3);
        assert_eq!(transfers.in_flight(), 0);
        assert!(transfers.poll().unwrap().is_empty());
        for m in rest.into_iter().flat_map(|d| d.moves) {
            assert!(!src_store.end_lease(m.src).unwrap());
            assert!(!dst_store.end_lease(m.dst).unwrap());
        }

        // Completed events are recycled onto the free list and reused by later submits.
        let recycled = transfers.free_events.len();
        assert_eq!(recycled, 3);
        let t4 = transfers.submit(dev, &host, lease_moves(&mut src_store, &mut dst_store, &[(u2, v3)])).unwrap();
        assert_eq!(transfers.free_events.len(), recycled - 1);
        for m in transfers.wait(t4).unwrap().into_iter().flat_map(|d| d.moves) {
            assert!(!src_store.end_lease(m.src).unwrap());
            assert!(!dst_store.end_lease(m.dst).unwrap());
        }
        assert_eq!(transfers.free_events.len(), recycled);
    }

    #[test]
    fn refusals_return_leases_and_queue_nothing() {
        let dev_arena = DeviceArena::with_capacity(0, MIB).unwrap();
        let host_arena = HostArena::reserve(MIB).unwrap();
        let pools = CachePools::carve(&dev_arena, kv_spec(), &[4]).unwrap();
        let dev = pools.pool(0);
        let host = Pool::carve_host(&host_arena, dev.group().clone(), 3).unwrap();
        let mut dev_store = dev.store();
        let mut host_store = host.store();
        let mut transfers = Transfers::new(0).unwrap();

        let u = dev_store.alloc().unwrap();
        let v = host_store.alloc().unwrap();

        let r = transfers.submit(dev, &host, Vec::new()).unwrap_err();
        assert!(matches!(r.error, TransferError::Invalid(_)));
        assert!(r.moves.is_empty());

        let moves = vec![Move { src: dev_store.lease(u, true).unwrap(), dst: host_store.lease(v, true).unwrap() }];
        let r = transfers.submit(dev, &host, moves).unwrap_err();
        assert!(matches!(r.error, TransferError::Invalid(ref s) if s.contains("write lease")));
        for m in r.moves {
            assert!(!dev_store.end_lease(m.src).unwrap());
            assert!(!host_store.end_lease(m.dst).unwrap());
        }

        let moves = vec![Move { src: dev_store.lease(u, false).unwrap(), dst: host_store.lease(v, false).unwrap() }];
        let r = transfers.submit(dev, &host, moves).unwrap_err();
        assert!(matches!(r.error, TransferError::Invalid(ref s) if s.contains("read lease")));
        for m in r.moves {
            assert!(!dev_store.end_lease(m.src).unwrap());
            assert!(!host_store.end_lease(m.dst).unwrap());
        }

        let mutations: [fn(&mut Group); 6] = [
            |g| g.entries.truncate(1),
            |g| g.entries.swap(0, 1),
            |g| g.entries[0].parts.truncate(1),
            |g| g.entries[0].parts.swap(0, 1),
            |g| g.entries[0].parts[0].dtype = DType::F32,
            |g| g.entries[0].parts[0].shape = vec![2, 2, 8],
        ];
        for mutate in mutations {
            let mut bad = dev.group().clone();
            mutate(&mut bad);
            let bad_pool = Pool::carve_host(&host_arena, bad, 3).unwrap();
            let moves = lease_moves(&mut dev_store, &mut host_store, &[(u, v)]);
            let r = transfers.submit(dev, &bad_pool, moves).unwrap_err();
            assert!(matches!(r.error, TransferError::Invalid(_)));
            for m in r.moves {
                assert!(!dev_store.end_lease(m.src).unwrap());
                assert!(!host_store.end_lease(m.dst).unwrap());
            }
        }
        assert_eq!(transfers.in_flight(), 0);
        assert_eq!(dev_store.leases(u).unwrap(), 0);
        assert_eq!(host_store.leases(v).unwrap(), 0);
    }

    #[test]
    fn leases_of_another_pool_are_refused() {
        let dev_arena = DeviceArena::with_capacity(0, MIB).unwrap();
        let host_arena = HostArena::reserve(MIB).unwrap();
        let pools = CachePools::carve(&dev_arena, kv_spec(), &[4]).unwrap();
        let dev = pools.pool(0);
        let host = Pool::carve_host(&host_arena, dev.group().clone(), 4).unwrap();
        let (mut dev_store, mut host_store) = (dev.store(), host.store());
        let mut transfers = Transfers::new(0).unwrap();
        let (u, v) = (dev_store.alloc().unwrap(), host_store.alloc().unwrap());

        // leased for dev -> host; the pools are swapped, or the same one is given twice: every unit
        // number exists in both, so only the leases can tell
        for (src, dst) in [(&host, dev), (dev, dev), (&host, &host)] {
            let moves = lease_moves(&mut dev_store, &mut host_store, &[(u, v)]);
            let r = transfers.submit(src, dst, moves).unwrap_err();
            assert!(matches!(r.error, TransferError::Invalid(ref s) if s.contains("another pool")), "{}", r.error);
            for m in r.moves {
                assert!(!dev_store.end_lease(m.src).unwrap());
                assert!(!host_store.end_lease(m.dst).unwrap());
            }
        }
        assert_eq!(transfers.in_flight(), 0);
    }

    #[test]
    fn copies_merge_adjacent_units_and_skip_padding() {
        // 2 entries x 2 parts, each 256 B with 256 B align -> zero padding anywhere.
        let dense_json = json!({"version": 1, "base_block_size": 4, "groups": [
            {"name": "kv", "kind": "paged", "block_size": 4, "entries": [
                {"name": "l0", "parts": [{"name": "k", "shape": [4, 2, 16], "dtype": "bf16"},
                                         {"name": "v", "shape": [4, 2, 16], "dtype": "bf16"}]},
                {"name": "l1", "parts": [{"name": "k", "shape": [4, 2, 16], "dtype": "bf16"},
                                         {"name": "v", "shape": [4, 2, 16], "dtype": "bf16"}]}]}]});
        let lpm = CacheSpec::from_json(&dense_json.to_string()).unwrap().groups()[0].clone();
        let mut um = lpm.clone();
        um.layout = PoolLayout::UnitMajor;

        let lpm_src = lpm.place(8).unwrap();
        let lpm_dst = lpm.place(8).unwrap();
        let um_src = um.place(8).unwrap();
        let um_dst = um.place(8).unwrap();

        // LayerPartMajor -> LayerPartMajor: adjacent units merge even when passed unsorted.
        let cs = copies(&lpm, &lpm_src, &lpm_dst, &[(3, 4), (1, 2), (2, 3)]);
        assert_eq!(cs.len(), 4);
        assert!(cs.iter().all(|c| c.bytes == 3 * 256));

        // Reversed destination order and duplicate source do not merge.
        assert_eq!(copies(&lpm, &lpm_src, &lpm_dst, &[(1, 3), (2, 2)]).len(), 8);
        assert_eq!(copies(&lpm, &lpm_src, &lpm_dst, &[(1, 2), (1, 3)]).len(), 8);

        // UnitMajor -> UnitMajor (no padding): parts, entries and adjacent units merge into 1 copy.
        let cs = copies(&um, &um_src, &um_dst, &[(2, 4), (1, 3)]);
        assert_eq!(cs, vec![Copy { dst: 3 * 1024, src: 1024, bytes: 2048 }]);

        // UnitMajor -> UnitMajor with non-adjacent units: 1 copy per unit.
        let cs = copies(&um, &um_src, &um_dst, &[(1, 1), (3, 4)]);
        assert_eq!(cs.len(), 2);
        assert!(cs.iter().all(|c| c.bytes == 1024));

        // Mixed layouts: cannot merge across units or parts.
        assert_eq!(copies(&lpm, &lpm_src, &um_dst, &[(1, 2), (2, 3)]).len(), 8);

        // UnitMajor with padding: a (256 B) + b (64 B) merge, padding before c (32 B) and at the
        // end of each unit is skipped.
        let padded_json = json!({"version": 1, "base_block_size": 4, "groups": [
            {"name": "st", "kind": "state", "checkpoint_align": 4, "entries": [
                {"name": "l0", "parts": [{"name": "a", "shape": [64], "dtype": "f32"},
                                         {"name": "b", "shape": [16], "dtype": "f32"},
                                         {"name": "c", "shape": [8], "dtype": "f32"}]}]}]});
        let padded = CacheSpec::from_json(&padded_json.to_string()).unwrap().groups()[0].clone();
        let p_src = padded.place(4).unwrap();
        let p_dst = padded.place(4).unwrap();
        let cs = copies(&padded, &p_src, &p_dst, &[(0, 1), (1, 2)]);
        assert_eq!(
            cs,
            vec![
                Copy { dst: 768, src: 0, bytes: 320 },
                Copy { dst: 768 + 512, src: 512, bytes: 32 },
                Copy { dst: 1536, src: 768, bytes: 320 },
                Copy { dst: 1536 + 512, src: 768 + 512, bytes: 32 },
            ]
        );
    }

    #[test]
    fn in_flight_keeps_regions_alive_until_drop() {
        let dev_arena = DeviceArena::with_capacity(0, MIB).unwrap();
        let host_arena = HostArena::reserve(MIB).unwrap();
        let dev_weak = Arc::downgrade(&dev_arena);
        let host_weak = Arc::downgrade(&host_arena);

        let pools = CachePools::carve(&dev_arena, kv_spec(), &[3]).unwrap();
        let dev = pools.pool(0);
        let host = Pool::carve_host(&host_arena, dev.group().clone(), 2).unwrap();
        let mut dev_store = dev.store();
        let mut host_store = host.store();
        let mut transfers = Transfers::new(0).unwrap();

        let u = dev_store.alloc().unwrap();
        let v = host_store.alloc().unwrap();
        let moves = vec![Move { src: dev_store.lease(u, false).unwrap(), dst: host_store.lease(v, true).unwrap() }];
        transfers.submit(dev, &host, moves).unwrap();

        drop(host);
        drop(pools);
        drop(dev_arena);
        drop(host_arena);
        assert!(dev_weak.upgrade().is_some());
        assert!(host_weak.upgrade().is_some());

        drop(transfers);
        assert!(dev_weak.upgrade().is_none());
        assert!(host_weak.upgrade().is_none());
    }
}
