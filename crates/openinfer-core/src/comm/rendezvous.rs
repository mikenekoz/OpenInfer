//! Rendezvous: how the ranks of a job find each other, before any GPU communication.
//!
//! Rank 0 listens on a TCP address, every other rank dials it, and from then on they can
//! [`Rendezvous::all_gather`] small values through rank 0: NCCL's unique ids, whether everyone got
//! this far. Ranks may be on one machine or on several; a rank only knows its number, the world
//! size, rank 0's address and the job's token. Who starts the ranks is the launcher's business.
//!
//! Everything has a deadline, one [`Config::timeout`] for each call: a rank that never comes or
//! dies midway is an error on every other rank, naming the missing ranks where they are known,
//! never a hang.
//!
//! ```text
//! dialer                             rank 0
//!   Hello { magic, version, token,     checks it, answers
//!           world_size, rank, name } ->
//!                                   <- Welcome, or Reject { why }
//! then, once all world_size - 1 are in:
//!                                   <- Names [name of rank 0, 1, ...]
//! all_gather(what, bytes):
//!   Part { what, bytes }            ->
//!                                   <- All { [bytes of rank 0, 1, ...] }, or Abort { why }
//! ```
//!
//! Frames are a little-endian u32 length and that many bytes; integers are little-endian. Until a
//! peer's Hello is accepted it is a stranger: its frame may be at most [`MAX_HELLO`] bytes, it has
//! at most [`HELLO_TIMEOUT`] to send it, and a connection that is not a rank of this job (wrong
//! magic or token, garbage, silence, closed) is dropped without failing the job, since anything
//! can connect to an open port; the last such reason is added to the error if ranks are still
//! missing at the deadline. A peer with the right token but another protocol version or world size,
//! or a rank that is out of range or already taken, is a mistake in the launch: it is told why
//! (Reject) and rank 0 fails at once.
//!
//! The token keeps strangers out of a job by mistake; the traffic is not encrypted. Run jobs on a
//! private network.

use std::net::TcpListener;
use std::time::Duration;

/// First bytes of a Hello.
const MAGIC: [u8; 8] = *b"OINFERRV";
/// Version of the messages above.
const PROTOCOL: u32 = 1;
/// The largest Hello frame accepted.
const MAX_HELLO: u32 = 4 << 10;
/// The largest value one rank may contribute to an [`Rendezvous::all_gather`].
pub const MAX_PART: usize = 1 << 20;
/// The longest rank 0 waits for one connection's Hello.
const HELLO_TIMEOUT: Duration = Duration::from_secs(2);

#[derive(Debug, thiserror::Error)]
pub enum RendezvousError {
    /// A wrong configuration, found before connecting.
    #[error("rendezvous: {0}")]
    Config(String),
    /// The ranks disagree: another world size or protocol, a rank taken twice, `what` differs.
    #[error("rendezvous: {0}")]
    Mismatch(String),
    /// Ranks missing at the deadline.
    #[error("rendezvous: {0}")]
    Timeout(String),
    /// A connection that worked broke.
    #[error("rendezvous: lost {peer}: {message}")]
    Lost { peer: String, message: String },
}

/// What a rank knows about its job.
#[derive(Clone, Debug)]
pub struct Config {
    pub rank: u32,
    pub world_size: u32,
    /// The same on every rank; not empty.
    pub token: String,
    /// What to call this rank in other ranks' errors: the host and GPU (`"node-a GPU 3"`).
    pub name: String,
    /// The longest [`Rendezvous::host`], [`Rendezvous::join`] or one `all_gather` may take.
    pub timeout: Duration,
}

/// A rank's connection to its job. Used by one thread; dropping it closes the connections.
#[derive(Debug)]
pub struct Rendezvous {
    cfg: Config,
}

impl Rendezvous {
    /// Rank 0: accept the other `world_size - 1` ranks on `listener` (already bound, so its port
    /// may be one the system picked). Returns once all are in.
    pub fn host(listener: TcpListener, cfg: Config) -> Result<Self, RendezvousError> {
        let _ = (listener, cfg, MAGIC, PROTOCOL, MAX_HELLO, HELLO_TIMEOUT);
        todo!()
    }

    /// Ranks 1 and up: dial rank 0 at `addr` (`"host:port"`), retrying until the deadline since
    /// rank 0 may start later, and wait until all ranks are in.
    pub fn join(addr: &str, cfg: Config) -> Result<Self, RendezvousError> {
        let _ = (addr, cfg);
        todo!()
    }

    pub fn rank(&self) -> u32 {
        self.cfg.rank
    }

    pub fn world_size(&self) -> u32 {
        self.cfg.world_size
    }

    /// Every rank's [`Config::name`], by rank.
    pub fn names(&self) -> &[String] {
        todo!()
    }

    /// Every rank's `bytes`, by rank. Every rank must make the same calls in the same order:
    /// `what` labels the call and is compared, so ranks that took different paths get an error
    /// naming both labels rather than each other's data. After an error the rendezvous is
    /// unusable: every later call fails with it.
    pub fn all_gather(&mut self, what: &str, bytes: &[u8]) -> Result<Vec<Vec<u8>>, RendezvousError> {
        let _ = (what, bytes);
        todo!()
    }

    /// Wait until every rank got here: an [`Rendezvous::all_gather`] of nothing.
    pub fn barrier(&mut self, what: &str) -> Result<(), RendezvousError> {
        self.all_gather(what, &[]).map(drop)
    }
}
