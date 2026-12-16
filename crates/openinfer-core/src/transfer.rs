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

use openinfer_api::cache::Group;

use crate::cache::{Lease, Pool};
use crate::device::{BackendError, Stream};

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

/// The transfers in flight on one device.
#[derive(Debug)]
pub struct Transfers {
    stream: Stream,
}

impl Transfers {
    pub fn new(device: u32) -> Result<Self, BackendError> {
        Ok(Self { stream: Stream::new(device)? })
    }

    /// Queue the copy of every `moves[i].src` unit of `src` to the `moves[i].dst` unit of `dst`.
    /// Returns without waiting.
    ///
    /// Refused, with nothing queued, when the pools do not hold the same entries and parts (names,
    /// order, dtypes, shapes), a unit is out of a pool's range, a source lease is a write lease, a
    /// destination lease is a read lease, or there are no moves.
    pub fn submit(&mut self, src: &Pool, dst: &Pool, moves: Vec<Move>) -> Result<TransferId, Refused> {
        let _ = (src, dst, &moves, &self.stream, copies as fn(&Group, _, _, _) -> _);
        todo!()
    }

    /// The transfers that have completed since the last call, in submission order. Never blocks.
    pub fn poll(&mut self) -> Result<Vec<Done>, BackendError> {
        todo!()
    }

    /// Block until `id` has completed; returns it and every earlier transfer not returned yet
    /// (nothing if `id` was returned before).
    pub fn wait(&mut self, id: TransferId) -> Result<Vec<Done>, BackendError> {
        let _ = id;
        todo!()
    }

    /// Transfers submitted and not returned yet.
    pub fn in_flight(&self) -> usize {
        todo!()
    }
}

/// The copies that move units `(src, dst)` between two placements of `group`: as few as possible,
/// so units that are neighbours in both pools, or parts that are, go in one copy.
fn copies(
    group: &Group,
    src: &openinfer_api::cache::PoolPlacement,
    dst: &openinfer_api::cache::PoolPlacement,
    units: &[(u32, u32)],
) -> Vec<Copy> {
    let _ = (group, src, dst, units, Copy { dst: 0, src: 0, bytes: 0 });
    todo!()
}
