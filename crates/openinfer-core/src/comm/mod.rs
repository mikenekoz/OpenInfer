//! Communication-group primitive: how the ranks of a job find each other, and the NCCL
//! communicators ops run collectives with (docs/design.md 7.12).
//!
//! ```text
//! launcher:      rank, world size, address, token, group table
//! Rendezvous     the ranks connect over TCP
//! CommGroups     one communicator per group this rank is in, from ids sent over the rendezvous
//! OpInstance     holds its group's communicator; the kernel finds it in oi_context_t.comm
//! ```
//!
//! The framework creates and destroys communicators and wraps no collectives: ops call NCCL
//! themselves, on the stream they are given, captured or not. A rank knows its number and not
//! where the others run, so one machine and several look the same here.

pub mod nccl;
pub mod rendezvous;

use std::collections::BTreeMap;
use std::rc::Rc;

use openinfer_api::comm::GroupTable;
use openinfer_api::memory::MemTag;

use crate::device::{ArenaError, BackendError, DeviceArena, Stream};
use crate::ops::abi;
use nccl::{Nccl, NcclError, RawComm, UniqueId};
use rendezvous::{Rendezvous, RendezvousError};

#[derive(Debug, thiserror::Error)]
pub enum CommError {
    #[error("{0}")]
    Config(String),
    #[error(transparent)]
    Rendezvous(#[from] RendezvousError),
    #[error(transparent)]
    Nccl(#[from] NcclError),
    #[error("communication group {group:?}: {source}")]
    Group { group: String, source: NcclError },
    #[error(transparent)]
    Arena(#[from] ArenaError),
    #[error(transparent)]
    Backend(#[from] BackendError),
}

/// A rank's place in its job: the connection to the other ranks and the groups they form.
#[derive(Debug)]
pub struct Job {
    pub rendezvous: Rendezvous,
    /// The same on every rank.
    pub groups: GroupTable,
}

/// This rank's communicator of one group. Destroyed on drop, which must come after every CUDA
/// graph that holds work of it is gone: [`crate::exec::Executor`] sees to that.
///
/// `!Send`: it lives on the device thread, like the streams its work is queued on.
///
/// ```compile_fail
/// fn needs_send<T: Send>() {}
/// needs_send::<openinfer_core::comm::Comm>();
/// ```
#[derive(Debug)]
pub struct Comm {
    /// What kernels see.
    abi: abi::Comm,
    group: String,
    nccl: &'static Nccl,
}

impl Comm {
    pub fn group(&self) -> &str {
        &self.group
    }

    /// This rank's number in the group.
    pub fn rank(&self) -> u32 {
        self.abi.rank as u32
    }

    /// Ranks in the group.
    pub fn size(&self) -> u32 {
        self.abi.size as u32
    }

    pub(crate) fn abi(&self) -> &abi::Comm {
        &self.abi
    }
}

impl Drop for Comm {
    fn drop(&mut self) {
        if let Err(e) = unsafe { self.nccl.destroy(self.abi.nccl) } {
            eprintln!("openinfer: failed to destroy the communicator of group {:?}: {e}", self.group);
        }
    }
}

/// The communicators of every group this rank is in; none in a job of one rank.
#[derive(Clone, Debug, Default)]
pub struct CommGroups {
    comms: BTreeMap<String, Rc<Comm>>,
    bytes: u64,
}

impl CommGroups {
    /// Create this rank's communicators on `device`, the calling thread's. Every rank of the job
    /// calls this at the same point, and it returns once all are done. NCCL must be loaded.
    pub fn init(job: &mut Job, device: u32) -> Result<Self, CommError> {
        let nccl = nccl::load()?;
        let Job { rendezvous, groups } = job;
        let rank = rendezvous.rank();
        // ranks that see different groups, or run different versions of NCCL, would hang in it
        let view = format!("{} NCCL {}", serde_json::to_string(groups).expect("plain data"), nccl.version());
        for (r, other) in rendezvous.all_gather("communication groups", view.as_bytes())?.iter().enumerate() {
            if other != view.as_bytes() {
                return Err(CommError::Config(format!(
                    "rank {r} ({}) has communication groups {}, rank {rank} has {view}",
                    rendezvous.names()[r],
                    String::from_utf8_lossy(other)
                )));
            }
        }
        if groups.world_size() != rendezvous.world_size() {
            return Err(CommError::Config(format!(
                "the group table is for {} ranks, the job has {}",
                groups.world_size(),
                rendezvous.world_size()
            )));
        }

        // the first rank of each list makes its communicator's id; everyone gets all of them, by
        // the number of the rank that made them, in the order of that rank's groups
        let mut made = Vec::new();
        for (_, _, position) in groups.of_rank(rank) {
            if position == 0 {
                made.extend(nccl.unique_id()?.0);
            }
        }
        let ids = rendezvous.all_gather("communicator ids", &made)?;
        let id_of = |group: &str, first: u32| -> UniqueId {
            let nth = groups.of_rank(first).filter(|g| g.2 == 0).position(|g| g.0 == group).expect("the same table");
            let (chunks, _) = ids[first as usize].as_chunks::<128>();
            UniqueId(chunks[nth])
        };

        // Every rank goes through its groups in the same order, so no two ranks wait for each
        // other in different groups. The first collective makes NCCL connect and allocate its
        // buffers, which it must do before the arena takes the memory: run a small one now.
        let scratch = DeviceArena::with_capacity(device, 256)?.carve(4, MemTag::Runtime)?;
        let stream = Stream::new(device)?;
        let mut comms = BTreeMap::new();
        let mut bytes = 0;
        for (group, list, position) in groups.of_rank(rank) {
            let fail = |source| CommError::Group { group: group.to_owned(), source };
            let size = list.len() as u32;
            let raw: RawComm = nccl.init_rank(id_of(group, list[0]), position, size).map_err(fail)?;
            let comm = Rc::new(Comm { abi: abi::Comm::new(position, size, raw), group: group.to_owned(), nccl });
            unsafe { nccl.sum_bytes(raw, scratch.ptr(), 4, stream.as_raw()) }.map_err(fail)?;
            stream.synchronize()?;
            bytes += unsafe { nccl.memory(raw) }.map_err(fail)?;
            comms.insert(group.to_owned(), comm);
        }
        rendezvous.barrier("communicators ready")?;
        Ok(Self { comms, bytes })
    }

    /// The communicator of `group`.
    pub fn get(&self, group: &str) -> Option<&Rc<Comm>> {
        self.comms.get(group)
    }

    /// Device bytes the communicators take, outside the engine's arena.
    pub fn bytes(&self) -> u64 {
        self.bytes
    }
}
