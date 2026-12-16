//! Rendezvous: how the ranks of a job find each other, before any GPU communication.
//!
//! Rank 0 listens on a TCP address, every other rank dials it, and from then on they can
//! [`Rendezvous::all_gather`] small values through rank 0: communicators' unique ids, whether everyone got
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

use std::io::{self, Read, Write};
use std::net::{Shutdown, TcpListener, TcpStream, ToSocketAddrs};
use std::thread;
use std::time::{Duration, Instant};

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
const POLL_INTERVAL: Duration = Duration::from_millis(10);
/// The longest one attempt to reach rank 0 may take, and the pause between attempts.
const DIAL_TIMEOUT: Duration = Duration::from_secs(2);
const DIAL_INTERVAL: Duration = Duration::from_millis(100);
const ABORT_TIMEOUT: Duration = Duration::from_millis(50);
const MAX_PART_FRAME: usize = 1 + 4 + (MAX_HELLO as usize) + 4 + MAX_PART;

const TAG_WELCOME: u8 = 1;
const TAG_REJECT: u8 = 2;
const TAG_NAMES: u8 = 3;
const TAG_PART: u8 = 4;
const TAG_ALL: u8 = 5;
const TAG_ABORT: u8 = 6;

const ERR_MISMATCH: u8 = 1;
const ERR_TIMEOUT: u8 = 2;
const ERR_LOST: u8 = 3;

#[derive(Clone, Debug, thiserror::Error)]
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

#[derive(Debug)]
enum Role {
    Host(Vec<TcpStream>),
    Peer(TcpStream),
    Closed,
}

/// A rank's connection to its job. Used by one thread; dropping it closes the connections.
#[derive(Debug)]
pub struct Rendezvous {
    cfg: Config,
    names: Vec<String>,
    role: Role,
    failed: Option<RendezvousError>,
}

impl Rendezvous {
    /// Rank 0: accept the other `world_size - 1` ranks on `listener` (already bound, so its port
    /// may be one the system picked). Returns once all are in.
    pub fn host(listener: TcpListener, cfg: Config) -> Result<Self, RendezvousError> {
        check_config(&cfg, true)?;
        let deadline = Instant::now() + cfg.timeout;
        listener.set_nonblocking(true).map_err(|e| RendezvousError::Config(format!("listener: {e}")))?;

        let needed = cfg.world_size as usize - 1;
        let mut names: Vec<Option<String>> = vec![None; cfg.world_size as usize];
        names[0] = Some(cfg.name.clone());
        let mut peers: Vec<Option<TcpStream>> = (0..needed).map(|_| None).collect();
        let mut accepted = 0usize;
        let mut last_stranger: Option<String> = None;

        while accepted < needed {
            let Some(rem) = remaining(deadline) else {
                return Err(timeout_missing(&cfg, &mut peers, last_stranger.as_deref()));
            };
            let mut stream = match listener.accept() {
                Ok((s, _)) => s,
                Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                    thread::sleep(rem.min(POLL_INTERVAL));
                    continue;
                }
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => {
                    last_stranger = Some(format!("accept failed: {e}"));
                    thread::sleep(rem.min(POLL_INTERVAL));
                    continue;
                }
            };
            if let Err(e) = stream.set_nonblocking(false).and_then(|()| stream.set_nodelay(true)) {
                last_stranger = Some(format!("socket setup failed: {e}"));
                continue;
            }
            let hello_deadline = deadline.min(Instant::now() + HELLO_TIMEOUT);
            let frame = match read_frame(&mut stream, hello_deadline, MAX_HELLO as usize) {
                Ok(f) => f,
                Err(FrameFail::Timeout) => {
                    last_stranger = Some("timed out waiting for hello".into());
                    continue;
                }
                Err(FrameFail::TooLarge { len, max }) => {
                    last_stranger = Some(format!("hello frame of {len} bytes exceeds {max}"));
                    continue;
                }
                Err(FrameFail::Lost(msg)) => {
                    last_stranger = Some(msg);
                    continue;
                }
            };
            match parse_hello(&frame, &cfg) {
                HelloOutcome::Stranger(why) => {
                    last_stranger = Some(why.into());
                }
                HelloOutcome::Reject(why) => {
                    let err = RendezvousError::Mismatch(why);
                    let targets = std::iter::once(&mut stream).chain(peers.iter_mut().flatten());
                    abort_streams(targets, TAG_REJECT, &err);
                    return Err(err);
                }
                HelloOutcome::Valid { rank, name } => {
                    let slot = rank as usize - 1;
                    if peers[slot].is_some() {
                        let first = names[rank as usize].as_deref().unwrap_or("");
                        let why =
                            format!("rank {rank} taken twice: {} and {}", fmt_rank(rank, first), fmt_rank(rank, &name));
                        let err = RendezvousError::Mismatch(why);
                        let targets = std::iter::once(&mut stream).chain(peers.iter_mut().flatten());
                        abort_streams(targets, TAG_REJECT, &err);
                        return Err(err);
                    }
                    let welcome = encode_tag(TAG_WELCOME);
                    if let Err(f) = write_all_until(&mut stream, &welcome, deadline) {
                        let err = io_fail_to_err(f, &cfg, &fmt_rank(rank, &name), "sending welcome");
                        abort_streams(peers.iter_mut().flatten(), TAG_REJECT, &err);
                        return Err(err);
                    }
                    names[rank as usize] = Some(name);
                    peers[slot] = Some(stream);
                    accepted += 1;
                }
            }
        }

        let names: Vec<String> = names.into_iter().map(|n| n.expect("all ranks accepted")).collect();
        let mut peers: Vec<TcpStream> = peers.into_iter().map(|p| p.expect("all peers accepted")).collect();
        let names_frame = encode_names(&names);
        let mut failed_at: Option<(usize, RendezvousError)> = None;
        for (i, stream) in peers.iter_mut().enumerate() {
            let rank = i as u32 + 1;
            if let Err(f) = write_all_until(stream, &names_frame, deadline) {
                failed_at = Some((i, io_fail_to_err(f, &cfg, &label_of(&names, rank), "sending rank names")));
                break;
            }
        }
        if let Some((i, err)) = failed_at {
            let others = peers.iter_mut().enumerate().filter(|&(j, _)| j != i).map(|(_, s)| s);
            abort_streams(others, TAG_ABORT, &err);
            return Err(err);
        }
        Ok(Self { cfg, names, role: Role::Host(peers), failed: None })
    }

    /// Ranks 1 and up: dial rank 0 at `addr` (`"host:port"`), retrying until the deadline since
    /// rank 0 may start later, and wait until all ranks are in.
    pub fn join(addr: &str, cfg: Config) -> Result<Self, RendezvousError> {
        check_config(&cfg, false)?;
        let deadline = Instant::now() + cfg.timeout;
        let mut stream = dial(addr, &cfg, deadline)?;
        stream
            .set_nodelay(true)
            .map_err(|e| RendezvousError::Lost { peer: "rank 0".into(), message: e.to_string() })?;

        let hello = encode_hello(&cfg);
        if let Err(f) = write_all_until(&mut stream, &hello, deadline) {
            if let Some(err) = try_read_abort(&mut stream, "rank 0") {
                return Err(err);
            }
            return Err(io_fail_to_err(f, &cfg, "rank 0", "sending hello"));
        }

        let reply = read_frame(&mut stream, deadline, MAX_HELLO as usize)
            .map_err(|f| frame_fail_to_err(f, &cfg, "rank 0", "waiting for welcome"))?;
        let mut r = Reader::new(&reply);
        match r.u8() {
            Some(TAG_WELCOME) if r.is_empty() => {}
            Some(TAG_REJECT | TAG_ABORT) => return Err(decode_abort(&mut r, "rank 0")),
            _ => return Err(RendezvousError::Mismatch("rank 0 sent malformed welcome frame".into())),
        }

        let max_names =
            (1 + 4 + (cfg.world_size as usize).saturating_mul(4 + MAX_HELLO as usize)).max(MAX_HELLO as usize);
        let names_frame = read_frame(&mut stream, deadline, max_names)
            .map_err(|f| frame_fail_to_err(f, &cfg, "rank 0", "waiting for all ranks to join"))?;
        let mut r = Reader::new(&names_frame);
        let names = match r.u8() {
            Some(TAG_NAMES) => decode_names(&mut r, cfg.world_size)?,
            Some(TAG_REJECT | TAG_ABORT) => return Err(decode_abort(&mut r, "rank 0")),
            _ => return Err(RendezvousError::Mismatch("rank 0 sent unexpected frame instead of Names".into())),
        };
        Ok(Self { cfg, names, role: Role::Peer(stream), failed: None })
    }

    pub fn rank(&self) -> u32 {
        self.cfg.rank
    }

    pub fn world_size(&self) -> u32 {
        self.cfg.world_size
    }

    /// Every rank's [`Config::name`], by rank.
    pub fn names(&self) -> &[String] {
        &self.names
    }

    /// Every rank's `bytes`, by rank. Every rank must make the same calls in the same order:
    /// `what` labels the call and is compared, so ranks that took different paths get an error
    /// naming both labels rather than each other's data. After an error the rendezvous is
    /// unusable: every later call fails with it.
    pub fn all_gather(&mut self, what: &str, bytes: &[u8]) -> Result<Vec<Vec<u8>>, RendezvousError> {
        if let Some(err) = &self.failed {
            return Err(err.clone());
        }
        let res = self.try_all_gather(what, bytes);
        if let Err(err) = &res {
            self.role = Role::Closed;
            self.failed = Some(err.clone());
        }
        res
    }

    /// Wait until every rank got here: an [`Rendezvous::all_gather`] of nothing.
    pub fn barrier(&mut self, what: &str) -> Result<(), RendezvousError> {
        self.all_gather(what, &[]).map(drop)
    }

    fn try_all_gather(&mut self, what: &str, bytes: &[u8]) -> Result<Vec<Vec<u8>>, RendezvousError> {
        if bytes.len() > MAX_PART {
            return Err(RendezvousError::Config(format!(
                "all_gather({what:?}): payload of {} bytes exceeds MAX_PART ({MAX_PART})",
                bytes.len()
            )));
        }
        if what.len() > MAX_HELLO as usize {
            return Err(RendezvousError::Config(format!(
                "all_gather label of {} bytes exceeds {MAX_HELLO}",
                what.len()
            )));
        }
        let Self { cfg, names, role, .. } = self;
        match role {
            Role::Host(peers) => gather_host(cfg, names, peers, what, bytes),
            Role::Peer(stream) => gather_peer(cfg, names, stream, what, bytes),
            Role::Closed => unreachable!("checked self.failed before try_all_gather"),
        }
    }
}

fn check_config(cfg: &Config, is_host: bool) -> Result<(), RendezvousError> {
    if cfg.world_size == 0 {
        return Err(RendezvousError::Config("world_size must be at least 1, got 0".into()));
    }
    if cfg.rank >= cfg.world_size {
        return Err(RendezvousError::Config(format!(
            "rank {} is out of range for world_size {}",
            cfg.rank, cfg.world_size
        )));
    }
    if is_host && cfg.rank != 0 {
        return Err(RendezvousError::Config(format!("host must be rank 0, got rank {}", cfg.rank)));
    }
    if !is_host && cfg.rank == 0 {
        return Err(RendezvousError::Config("join requires rank >= 1, got rank 0".into()));
    }
    if cfg.token.is_empty() {
        return Err(RendezvousError::Config("token must not be empty".into()));
    }
    if cfg.timeout.is_zero() {
        return Err(RendezvousError::Config("timeout must be non-zero".into()));
    }
    let hello_len = 8 + 4 + 4 + cfg.token.len() + 4 + 4 + 4 + cfg.name.len();
    if hello_len > MAX_HELLO as usize {
        return Err(RendezvousError::Config(format!(
            "hello frame of {hello_len} bytes exceeds MAX_HELLO ({MAX_HELLO})"
        )));
    }
    Ok(())
}

fn fmt_rank(rank: u32, name: &str) -> String {
    if name.is_empty() {
        format!("rank {rank}")
    } else {
        format!("rank {rank} ({name})")
    }
}

fn label_of(names: &[String], rank: u32) -> String {
    let name = names.get(rank as usize).map(String::as_str).unwrap_or("");
    fmt_rank(rank, name)
}

fn timeout_missing(cfg: &Config, peers: &mut [Option<TcpStream>], last_stranger: Option<&str>) -> RendezvousError {
    let missing: Vec<String> =
        (1..cfg.world_size).filter(|&r| peers[r as usize - 1].is_none()).map(|r| format!("rank {r}")).collect();
    let mut msg = format!("timed out after {:?} waiting for {}", cfg.timeout, missing.join(", "));
    if let Some(why) = last_stranger {
        msg.push_str(&format!(" (last rejected connection: {why})"));
    }
    let err = RendezvousError::Timeout(msg);
    abort_streams(peers.iter_mut().flatten(), TAG_REJECT, &err);
    err
}

/// Connect to rank 0, which may not listen yet; nor may its name resolve yet, so that is looked up
/// again each time.
fn dial(addr: &str, cfg: &Config, deadline: Instant) -> Result<TcpStream, RendezvousError> {
    let mut last = String::new();
    loop {
        match addr.to_socket_addrs() {
            Ok(addrs) => {
                for sa in addrs {
                    let Some(rem) = remaining(deadline) else { break };
                    match TcpStream::connect_timeout(&sa, rem.min(DIAL_TIMEOUT)) {
                        // Dialing a local port nobody listens on, the kernel may pick that very
                        // port as ours and connect the socket to itself.
                        Ok(s) if s.local_addr().ok() == s.peer_addr().ok() => last = "nobody is listening".into(),
                        Ok(s) => return Ok(s),
                        Err(e) => last = e.to_string(),
                    }
                }
            }
            Err(e) if e.kind() == io::ErrorKind::InvalidInput => {
                return Err(RendezvousError::Config(format!("invalid address {addr:?}: {e}")));
            }
            Err(e) => last = e.to_string(),
        }
        let Some(rem) = remaining(deadline) else {
            return Err(RendezvousError::Timeout(format!(
                "timed out after {:?} dialing rank 0 at {addr}: {last}",
                cfg.timeout
            )));
        };
        thread::sleep(rem.min(DIAL_INTERVAL));
    }
}

fn gather_host(
    cfg: &Config,
    names: &[String],
    peers: &mut [TcpStream],
    what: &str,
    bytes: &[u8],
) -> Result<Vec<Vec<u8>>, RendezvousError> {
    let deadline = Instant::now() + cfg.timeout;
    let mut parts = Vec::with_capacity(cfg.world_size as usize);
    parts.push(bytes.to_vec());

    let collect: Result<(), (Option<usize>, RendezvousError)> = (|| {
        for (i, stream) in peers.iter_mut().enumerate() {
            let rank = i as u32 + 1;
            let peer_label = label_of(names, rank);
            let frame = match read_frame(stream, deadline, MAX_PART_FRAME) {
                Ok(f) => f,
                Err(FrameFail::Lost(message)) => {
                    return Err((Some(i), RendezvousError::Lost { peer: peer_label, message }));
                }
                Err(f) => {
                    let step = format!("in all_gather({what:?})");
                    return Err((None, frame_fail_to_err(f, cfg, &peer_label, &step)));
                }
            };
            let mut r = Reader::new(&frame);
            let (Some(TAG_PART), Some(peer_what), Some(part)) = (r.u8(), r.str(), r.bytes()) else {
                return Err((None, RendezvousError::Mismatch(format!("{peer_label} sent malformed Part frame"))));
            };
            if !r.is_empty() || part.len() > MAX_PART {
                let msg =
                    format!("{peer_label} sent invalid Part frame ({} bytes, MAX_PART is {MAX_PART})", part.len());
                return Err((None, RendezvousError::Mismatch(msg)));
            }
            if peer_what != what {
                let msg = format!(
                    "all_gather label mismatch: {} called {what:?}, {peer_label} called {peer_what:?}",
                    label_of(names, 0)
                );
                return Err((None, RendezvousError::Mismatch(msg)));
            }
            parts.push(part.to_vec());
        }
        Ok(())
    })();
    if let Err((skip, err)) = collect {
        let targets = peers.iter_mut().enumerate().filter(|&(j, _)| Some(j) != skip).map(|(_, s)| s);
        abort_streams(targets, TAG_ABORT, &err);
        return Err(err);
    }

    let all_frame = encode_all(&parts);
    let mut failed_at: Option<(usize, RendezvousError)> = None;
    for (i, stream) in peers.iter_mut().enumerate() {
        let rank = i as u32 + 1;
        if let Err(f) = write_all_until(stream, &all_frame, deadline) {
            let step = format!("sending all_gather({what:?}) result");
            failed_at = Some((i, io_fail_to_err(f, cfg, &label_of(names, rank), &step)));
            break;
        }
    }
    if let Some((i, err)) = failed_at {
        abort_streams(peers[i + 1..].iter_mut(), TAG_ABORT, &err);
        return Err(err);
    }
    Ok(parts)
}

fn gather_peer(
    cfg: &Config,
    names: &[String],
    stream: &mut TcpStream,
    what: &str,
    bytes: &[u8],
) -> Result<Vec<Vec<u8>>, RendezvousError> {
    let deadline = Instant::now() + cfg.timeout;
    let rank0 = label_of(names, 0);
    let part_frame = encode_part(what, bytes);
    if let Err(f) = write_all_until(stream, &part_frame, deadline) {
        if let Some(err) = try_read_abort(stream, &rank0) {
            return Err(err);
        }
        let step = format!("sending Part in all_gather({what:?})");
        return Err(io_fail_to_err(f, cfg, &rank0, &step));
    }
    let max_all = (1 + 4 + (cfg.world_size as usize).saturating_mul(4 + MAX_PART)).max(MAX_HELLO as usize);
    let step = format!("waiting for all_gather({what:?})");
    let reply = read_frame(stream, deadline, max_all).map_err(|f| frame_fail_to_err(f, cfg, &rank0, &step))?;
    let mut r = Reader::new(&reply);
    match r.u8() {
        Some(TAG_ALL) => decode_all(&mut r, cfg.world_size, &rank0),
        Some(TAG_ABORT | TAG_REJECT) => Err(decode_abort(&mut r, &rank0)),
        _ => Err(RendezvousError::Mismatch(format!("{rank0} sent unexpected frame in all_gather({what:?})"))),
    }
}

enum HelloOutcome {
    Stranger(&'static str),
    Reject(String),
    Valid { rank: u32, name: String },
}

fn parse_hello(frame: &[u8], cfg: &Config) -> HelloOutcome {
    fn inner(frame: &[u8], cfg: &Config) -> Result<HelloOutcome, &'static str> {
        let mut r = Reader::new(frame);
        if r.take(MAGIC.len()).ok_or("truncated hello")? != MAGIC {
            return Err("bad hello magic");
        }
        let version = r.u32().ok_or("truncated hello")?;
        let token = r.str().ok_or("malformed hello")?;
        if token != cfg.token {
            return Err("wrong token");
        }
        if version != PROTOCOL {
            return Ok(HelloOutcome::Reject(format!(
                "protocol version {version} does not match rank 0's version {PROTOCOL}"
            )));
        }
        let world_size = r.u32().ok_or("malformed hello")?;
        let rank = r.u32().ok_or("malformed hello")?;
        let name = r.str().ok_or("malformed hello")?;
        if !r.is_empty() {
            return Err("trailing bytes in hello");
        }
        if world_size != cfg.world_size {
            return Ok(HelloOutcome::Reject(format!(
                "{} has world_size {world_size}, {} has world_size {}",
                fmt_rank(rank, name),
                fmt_rank(0, &cfg.name),
                cfg.world_size
            )));
        }
        if rank == 0 || rank >= cfg.world_size {
            return Ok(HelloOutcome::Reject(format!(
                "{} is out of range for world_size {} (dialers must be 1..{})",
                fmt_rank(rank, name),
                cfg.world_size,
                cfg.world_size
            )));
        }
        Ok(HelloOutcome::Valid { rank, name: name.to_owned() })
    }
    inner(frame, cfg).unwrap_or_else(HelloOutcome::Stranger)
}

/// Write `Abort` / `Reject`, half-close write, and briefly drain incoming bytes before drop so the
/// peer reads the abort message instead of getting a TCP RST from unread receive-buffer data.
fn abort_streams<'a>(streams: impl IntoIterator<Item = &'a mut TcpStream>, tag: u8, err: &RendezvousError) {
    let mut list: Vec<&mut TcpStream> = streams.into_iter().collect();
    if list.is_empty() {
        return;
    }
    let frame = encode_abort(tag, err);
    let write_deadline = Instant::now() + ABORT_TIMEOUT;
    for s in &mut list {
        let _ = write_all_until(s, &frame, write_deadline);
        let _ = s.shutdown(Shutdown::Write);
    }
    let drain_deadline = Instant::now() + ABORT_TIMEOUT;
    let mut scratch = [0u8; 1024];
    for s in &mut list {
        while let Some(rem) = remaining(drain_deadline) {
            if s.set_read_timeout(Some(rem)).is_err() {
                break;
            }
            match s.read(&mut scratch) {
                Ok(0) | Err(_) => break,
                Ok(_) => {}
            }
        }
    }
}

fn try_read_abort(stream: &mut TcpStream, peer: &str) -> Option<RendezvousError> {
    let deadline = Instant::now() + ABORT_TIMEOUT;
    let frame = read_frame(stream, deadline, MAX_HELLO as usize).ok()?;
    let mut r = Reader::new(&frame);
    match r.u8()? {
        TAG_ABORT | TAG_REJECT => Some(decode_abort(&mut r, peer)),
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// Wire framing and messages

struct Writer(Vec<u8>);

impl Writer {
    fn new() -> Self {
        Self(vec![0; 4])
    }

    fn raw(&mut self, b: &[u8]) {
        self.0.extend_from_slice(b);
    }

    fn u8(&mut self, v: u8) {
        self.0.push(v);
    }

    fn u32(&mut self, v: u32) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }

    fn bytes(&mut self, b: &[u8]) {
        self.u32(b.len() as u32);
        self.0.extend_from_slice(b);
    }

    fn str(&mut self, s: &str) {
        self.bytes(s.as_bytes());
    }

    fn finish(mut self) -> Vec<u8> {
        let len = (self.0.len() - 4) as u32;
        self.0[..4].copy_from_slice(&len.to_le_bytes());
        self.0
    }
}

struct Reader<'a> {
    buf: &'a [u8],
}

impl<'a> Reader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf }
    }

    fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        if self.buf.len() < n {
            return None;
        }
        let (head, tail) = self.buf.split_at(n);
        self.buf = tail;
        Some(head)
    }

    fn u8(&mut self) -> Option<u8> {
        self.take(1).map(|b| b[0])
    }

    fn u32(&mut self) -> Option<u32> {
        self.take(4).map(|b| u32::from_le_bytes(b.try_into().unwrap()))
    }

    fn bytes(&mut self) -> Option<&'a [u8]> {
        let len = self.u32()? as usize;
        self.take(len)
    }

    fn str(&mut self) -> Option<&'a str> {
        std::str::from_utf8(self.bytes()?).ok()
    }

    fn is_empty(&self) -> bool {
        self.buf.is_empty()
    }
}

fn encode_tag(tag: u8) -> Vec<u8> {
    let mut w = Writer::new();
    w.u8(tag);
    w.finish()
}

fn encode_hello(cfg: &Config) -> Vec<u8> {
    let mut w = Writer::new();
    w.raw(&MAGIC);
    w.u32(PROTOCOL);
    w.str(&cfg.token);
    w.u32(cfg.world_size);
    w.u32(cfg.rank);
    w.str(&cfg.name);
    w.finish()
}

fn encode_names(names: &[String]) -> Vec<u8> {
    let mut w = Writer::new();
    w.u8(TAG_NAMES);
    w.u32(names.len() as u32);
    for n in names {
        w.str(n);
    }
    w.finish()
}

fn encode_part(what: &str, bytes: &[u8]) -> Vec<u8> {
    let mut w = Writer::new();
    w.u8(TAG_PART);
    w.str(what);
    w.bytes(bytes);
    w.finish()
}

fn encode_all(parts: &[Vec<u8>]) -> Vec<u8> {
    let mut w = Writer::new();
    w.u8(TAG_ALL);
    w.u32(parts.len() as u32);
    for p in parts {
        w.bytes(p);
    }
    w.finish()
}

fn encode_abort(tag: u8, err: &RendezvousError) -> Vec<u8> {
    let mut w = Writer::new();
    w.u8(tag);
    match err {
        RendezvousError::Mismatch(why) | RendezvousError::Config(why) => {
            w.u8(ERR_MISMATCH);
            w.str(why);
        }
        RendezvousError::Timeout(why) => {
            w.u8(ERR_TIMEOUT);
            w.str(why);
        }
        RendezvousError::Lost { peer, message } => {
            w.u8(ERR_LOST);
            w.str(peer);
            w.str(message);
        }
    }
    w.finish()
}

fn decode_names(r: &mut Reader<'_>, world_size: u32) -> Result<Vec<String>, RendezvousError> {
    let count = r.u32().ok_or_else(|| RendezvousError::Mismatch("rank 0 sent truncated Names frame".into()))?;
    if count != world_size {
        return Err(RendezvousError::Mismatch(format!("rank 0 sent {count} names, expected world_size {world_size}")));
    }
    let mut out = Vec::with_capacity(count as usize);
    for _ in 0..count {
        let s = r.str().ok_or_else(|| RendezvousError::Mismatch("rank 0 sent malformed Names frame".into()))?;
        out.push(s.to_owned());
    }
    if !r.is_empty() {
        return Err(RendezvousError::Mismatch("rank 0 sent trailing bytes in Names frame".into()));
    }
    Ok(out)
}

fn decode_all(r: &mut Reader<'_>, world_size: u32, rank0: &str) -> Result<Vec<Vec<u8>>, RendezvousError> {
    let count = r.u32().ok_or_else(|| RendezvousError::Mismatch(format!("{rank0} sent truncated All frame")))?;
    if count != world_size {
        return Err(RendezvousError::Mismatch(format!(
            "{rank0} sent {count} parts in All frame, expected {world_size}"
        )));
    }
    let mut out = Vec::with_capacity(count as usize);
    for _ in 0..count {
        let b = r.bytes().ok_or_else(|| RendezvousError::Mismatch(format!("{rank0} sent malformed All frame")))?;
        if b.len() > MAX_PART {
            return Err(RendezvousError::Mismatch(format!(
                "{rank0} sent part of {} bytes (MAX_PART is {MAX_PART})",
                b.len()
            )));
        }
        out.push(b.to_vec());
    }
    if !r.is_empty() {
        return Err(RendezvousError::Mismatch(format!("{rank0} sent trailing bytes in All frame")));
    }
    Ok(out)
}

fn decode_abort(r: &mut Reader<'_>, fallback_peer: &str) -> RendezvousError {
    match r.u8() {
        Some(ERR_MISMATCH) => match r.str().filter(|_| r.is_empty()) {
            Some(why) => RendezvousError::Mismatch(why.to_owned()),
            None => RendezvousError::Mismatch(format!("{fallback_peer} sent malformed abort")),
        },
        Some(ERR_TIMEOUT) => match r.str().filter(|_| r.is_empty()) {
            Some(why) => RendezvousError::Timeout(why.to_owned()),
            None => RendezvousError::Mismatch(format!("{fallback_peer} sent malformed abort")),
        },
        Some(ERR_LOST) => match (r.str(), r.str()) {
            (Some(peer), Some(msg)) if r.is_empty() => {
                RendezvousError::Lost { peer: peer.to_owned(), message: msg.to_owned() }
            }
            _ => RendezvousError::Mismatch(format!("{fallback_peer} sent malformed abort")),
        },
        _ => RendezvousError::Mismatch(format!("{fallback_peer} sent unknown abort kind")),
    }
}

// ---------------------------------------------------------------------------
// Deadline-bounded socket I/O

enum IoFail {
    Timeout,
    Closed,
    Io(io::Error),
}

enum FrameFail {
    Timeout,
    TooLarge { len: usize, max: usize },
    Lost(String),
}

fn remaining(deadline: Instant) -> Option<Duration> {
    let rem = deadline.checked_duration_since(Instant::now())?;
    (!rem.is_zero()).then(|| rem.max(Duration::from_micros(1)))
}

fn read_exact_until(stream: &mut TcpStream, mut buf: &mut [u8], deadline: Instant) -> Result<(), IoFail> {
    while !buf.is_empty() {
        let rem = remaining(deadline).ok_or(IoFail::Timeout)?;
        stream.set_read_timeout(Some(rem)).map_err(IoFail::Io)?;
        match stream.read(buf) {
            Ok(0) => return Err(IoFail::Closed),
            Ok(n) => buf = &mut buf[n..],
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
            Err(e) if matches!(e.kind(), io::ErrorKind::TimedOut | io::ErrorKind::WouldBlock) => {
                return Err(IoFail::Timeout);
            }
            Err(e) => return Err(IoFail::Io(e)),
        }
    }
    Ok(())
}

fn write_all_until(stream: &mut TcpStream, mut buf: &[u8], deadline: Instant) -> Result<(), IoFail> {
    while !buf.is_empty() {
        let rem = remaining(deadline).ok_or(IoFail::Timeout)?;
        stream.set_write_timeout(Some(rem)).map_err(IoFail::Io)?;
        match stream.write(buf) {
            Ok(0) => return Err(IoFail::Closed),
            Ok(n) => buf = &buf[n..],
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
            Err(e) if matches!(e.kind(), io::ErrorKind::TimedOut | io::ErrorKind::WouldBlock) => {
                return Err(IoFail::Timeout);
            }
            Err(e) => return Err(IoFail::Io(e)),
        }
    }
    Ok(())
}

fn read_frame(stream: &mut TcpStream, deadline: Instant, max_len: usize) -> Result<Vec<u8>, FrameFail> {
    let mut hdr = [0u8; 4];
    read_exact_until(stream, &mut hdr, deadline).map_err(|f| match f {
        IoFail::Timeout => FrameFail::Timeout,
        IoFail::Closed => FrameFail::Lost("connection closed".into()),
        IoFail::Io(e) => FrameFail::Lost(e.to_string()),
    })?;
    let len = u32::from_le_bytes(hdr) as usize;
    if len > max_len {
        return Err(FrameFail::TooLarge { len, max: max_len });
    }
    let mut body = vec![0u8; len];
    read_exact_until(stream, &mut body, deadline).map_err(|f| match f {
        IoFail::Timeout => FrameFail::Timeout,
        IoFail::Closed => FrameFail::Lost("unexpected EOF in frame".into()),
        IoFail::Io(e) => FrameFail::Lost(e.to_string()),
    })?;
    Ok(body)
}

fn io_fail_to_err(fail: IoFail, cfg: &Config, peer: &str, step: &str) -> RendezvousError {
    match fail {
        IoFail::Timeout => RendezvousError::Timeout(format!("timed out after {:?} ({step}) with {peer}", cfg.timeout)),
        IoFail::Closed => RendezvousError::Lost { peer: peer.to_owned(), message: "connection closed".into() },
        IoFail::Io(e) => RendezvousError::Lost { peer: peer.to_owned(), message: e.to_string() },
    }
}

fn frame_fail_to_err(fail: FrameFail, cfg: &Config, peer: &str, step: &str) -> RendezvousError {
    match fail {
        FrameFail::Timeout => {
            RendezvousError::Timeout(format!("timed out after {:?} waiting for {peer} ({step})", cfg.timeout))
        }
        FrameFail::TooLarge { len, max } => {
            RendezvousError::Mismatch(format!("{peer} sent frame of {len} bytes (limit {max})"))
        }
        FrameFail::Lost(message) => RendezvousError::Lost { peer: peer.to_owned(), message },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const GENEROUS: Duration = Duration::from_secs(10);
    const SHORT: Duration = Duration::from_millis(200);

    fn cfg(rank: u32, world_size: u32, timeout: Duration) -> Config {
        Config {
            rank,
            world_size,
            token: "job-secret-token".into(),
            name: format!("node-{} GPU {}", rank / 2, rank % 2),
            timeout,
        }
    }

    #[test]
    fn world_size_one_and_config_checks() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        assert!(matches!(Rendezvous::host(listener, cfg(1, 2, GENEROUS)), Err(RendezvousError::Config(_))));
        assert!(matches!(Rendezvous::join("127.0.0.1:9", cfg(0, 2, GENEROUS)), Err(RendezvousError::Config(_))));

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let mut rv = Rendezvous::host(listener, cfg(0, 1, GENEROUS)).unwrap();
        assert_eq!((rv.rank(), rv.world_size()), (0, 1));
        assert_eq!(rv.names(), &["node-0 GPU 0"]);
        assert_eq!(rv.all_gather("only", b"hello").unwrap(), vec![b"hello".to_vec()]);
        rv.barrier("done").unwrap();

        let big = vec![0u8; MAX_PART + 1];
        let first = rv.all_gather("too-big", &big).unwrap_err().to_string();
        assert!(first.contains("MAX_PART"), "{first}");
        let second = rv.all_gather("after-err", b"ok").unwrap_err().to_string();
        assert_eq!(second, first);
    }

    #[test]
    fn four_ranks_gather_different_sizes_several_times() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap().to_string();
        let want_names: Vec<String> = (0..4).map(|r| format!("node-{} GPU {}", r / 2, r % 2)).collect();
        let round1: Vec<Vec<u8>> = vec![vec![], vec![7; 37], vec![0xab; 4096], vec![0xcd; 120_000]];
        let round2: Vec<Vec<u8>> = vec![vec![1; 65_536], vec![2; 3], vec![], vec![4; 512]];

        thread::scope(|s| {
            let mut handles = Vec::new();
            let (r1, r2, wn) = (&round1, &round2, &want_names);
            handles.push(s.spawn(move || {
                let mut rv = Rendezvous::host(listener, cfg(0, 4, GENEROUS)).unwrap();
                assert_eq!(rv.names(), wn.as_slice());
                assert_eq!(&rv.all_gather("round-1", &r1[0]).unwrap(), r1);
                rv.barrier("mid").unwrap();
                assert_eq!(&rv.all_gather("round-2", &r2[0]).unwrap(), r2);
            }));
            for rank in 1..4u32 {
                let addr = addr.clone();
                handles.push(s.spawn(move || {
                    let mut rv = Rendezvous::join(&addr, cfg(rank, 4, GENEROUS)).unwrap();
                    assert_eq!(rv.rank(), rank);
                    assert_eq!(rv.world_size(), 4);
                    assert_eq!(rv.names(), wn.as_slice());
                    assert_eq!(&rv.all_gather("round-1", &r1[rank as usize]).unwrap(), r1);
                    rv.barrier("mid").unwrap();
                    assert_eq!(&rv.all_gather("round-2", &r2[rank as usize]).unwrap(), r2);
                }));
            }
            for h in handles {
                h.join().unwrap();
            }
        });
    }

    #[test]
    fn strangers_do_not_disturb_job() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap().to_string();

        // "GET " as LE u32 is 0x20544547 > MAX_HELLO, so a stray HTTP client is refused without allocating
        let mut http = TcpStream::connect(&addr).unwrap();
        http.write_all(b"GET / HTTP/1.0\r\n\r\n").unwrap();
        drop(http);

        let mut bad = TcpStream::connect(&addr).unwrap();
        bad.write_all(&[5, 0, 0, 0, 1, 2, 3, 4, 5]).unwrap();
        drop(bad);

        let _silent = TcpStream::connect(&addr).unwrap();

        thread::scope(|s| {
            let addr_cl = addr.clone();
            let h0 = s.spawn(move || {
                let mut rv = Rendezvous::host(listener, cfg(0, 2, GENEROUS)).unwrap();
                assert_eq!(rv.all_gather("step", b"r0").unwrap(), vec![b"r0".to_vec(), b"r1".to_vec()]);
            });
            let h1 = s.spawn(move || {
                let mut rv = Rendezvous::join(&addr_cl, cfg(1, 2, GENEROUS)).unwrap();
                assert_eq!(rv.all_gather("step", b"r1").unwrap(), vec![b"r0".to_vec(), b"r1".to_vec()]);
            });
            h0.join().unwrap();
            h1.join().unwrap();
        });
    }

    #[test]
    fn wrong_token_is_dropped_and_never_printed() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap().to_string();
        let host_cfg = cfg(0, 2, Duration::from_millis(300));
        let mut bad_cfg = cfg(1, 2, Duration::from_millis(300));
        bad_cfg.token = "wrong-secret-value".into();

        let (e0, e1) = thread::scope(|s| {
            let h0 = s.spawn(move || Rendezvous::host(listener, host_cfg).unwrap_err());
            let h1 = s.spawn(move || Rendezvous::join(&addr, bad_cfg).unwrap_err());
            (h0.join().unwrap(), h1.join().unwrap())
        });
        assert!(matches!(e0, RendezvousError::Timeout(_)), "{e0:?}");
        let (s0, s1) = (e0.to_string(), e1.to_string());
        assert!(s0.contains("rank 1") && s0.contains("wrong token"), "{s0}");
        for msg in [&s0, &s1] {
            assert!(!msg.contains("job-secret-token") && !msg.contains("wrong-secret-value"), "{msg}");
        }
    }

    #[test]
    fn wrong_world_size_and_duplicate_rank_fail_on_both_sides() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap().to_string();
        let (e0, e1) = thread::scope(|s| {
            let h0 = s.spawn(move || Rendezvous::host(listener, cfg(0, 2, GENEROUS)).unwrap_err());
            let h1 = s.spawn(move || Rendezvous::join(&addr, cfg(1, 4, GENEROUS)).unwrap_err());
            (h0.join().unwrap(), h1.join().unwrap())
        });
        for e in [&e0, &e1] {
            assert!(matches!(e, RendezvousError::Mismatch(_)), "{e:?}");
            let msg = e.to_string();
            assert!(msg.contains("world_size 4") && msg.contains("world_size 2"), "{msg}");
        }

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap().to_string();
        let mut dup_a = cfg(1, 3, GENEROUS);
        dup_a.name = "node-a GPU 1".into();
        let mut dup_b = cfg(1, 3, GENEROUS);
        dup_b.name = "node-b GPU 1".into();

        let errs = thread::scope(|s| {
            let a1 = addr.clone();
            let a2 = addr.clone();
            let h0 = s.spawn(move || Rendezvous::host(listener, cfg(0, 3, GENEROUS)).unwrap_err());
            let h1 = s.spawn(move || Rendezvous::join(&a1, dup_a).unwrap_err());
            let h2 = s.spawn(move || Rendezvous::join(&a2, dup_b).unwrap_err());
            [h0.join().unwrap(), h1.join().unwrap(), h2.join().unwrap()]
        });
        for e in &errs {
            assert!(matches!(e, RendezvousError::Mismatch(_)), "{e:?}");
            let msg = e.to_string();
            assert!(
                msg.contains("rank 1 taken twice") && msg.contains("node-a GPU 1") && msg.contains("node-b GPU 1"),
                "{msg}"
            );
        }
    }

    #[test]
    fn ranks_wait_for_rank_0_to_start() {
        let addr = TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap();
        thread::scope(|s| {
            s.spawn(move || Rendezvous::join(&addr.to_string(), cfg(1, 2, GENEROUS)).unwrap().barrier("in").unwrap());
            thread::sleep(Duration::from_millis(300));
            let listener = TcpListener::bind(addr).unwrap();
            Rendezvous::host(listener, cfg(0, 2, GENEROUS)).unwrap().barrier("in").unwrap();
        });

        let e = Rendezvous::join("no-port", cfg(1, 2, GENEROUS)).unwrap_err();
        assert!(matches!(e, RendezvousError::Config(_)), "{e:?}");
        let e = Rendezvous::join(&addr.to_string(), cfg(1, 2, SHORT)).unwrap_err();
        assert!(matches!(e, RendezvousError::Timeout(_)) && e.to_string().contains("dialing rank 0"), "{e:?}");
    }

    #[test]
    fn missing_rank_times_out_and_is_named() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap().to_string();
        let (e0, e1) = thread::scope(|s| {
            let h0 = s.spawn(move || Rendezvous::host(listener, cfg(0, 3, SHORT)).unwrap_err());
            let h1 = s.spawn(move || Rendezvous::join(&addr, cfg(1, 3, Duration::from_millis(600))).unwrap_err());
            (h0.join().unwrap(), h1.join().unwrap())
        });
        for e in [&e0, &e1] {
            assert!(matches!(e, RendezvousError::Timeout(_)), "{e:?}");
            assert!(e.to_string().contains("rank 2"), "{e}");
        }
    }

    #[test]
    fn rank_dropout_and_what_mismatch_propagate_to_all() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap().to_string();
        let (e0, e1) = thread::scope(|s| {
            let a1 = addr.clone();
            let a2 = addr.clone();
            let h0 = s.spawn(move || {
                let mut rv = Rendezvous::host(listener, cfg(0, 3, GENEROUS)).unwrap();
                rv.barrier("step-1").unwrap();
                let err = rv.all_gather("step-2", b"0").unwrap_err();
                assert_eq!(rv.all_gather("step-3", b"0").unwrap_err().to_string(), err.to_string());
                err
            });
            let h1 = s.spawn(move || {
                let mut rv = Rendezvous::join(&a1, cfg(1, 3, GENEROUS)).unwrap();
                rv.barrier("step-1").unwrap();
                let err = rv.all_gather("step-2", b"1").unwrap_err();
                assert_eq!(rv.all_gather("step-3", b"1").unwrap_err().to_string(), err.to_string());
                err
            });
            let h2 = s.spawn(move || {
                let mut rv = Rendezvous::join(&a2, cfg(2, 3, GENEROUS)).unwrap();
                rv.barrier("step-1").unwrap();
            });
            h2.join().unwrap();
            (h0.join().unwrap(), h1.join().unwrap())
        });
        for e in [&e0, &e1] {
            assert!(matches!(e, RendezvousError::Lost { .. }), "{e:?}");
            assert!(e.to_string().contains("rank 2 (node-1 GPU 0)"), "{e}");
        }

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap().to_string();
        let errs = thread::scope(|s| {
            let a1 = addr.clone();
            let a2 = addr.clone();
            let h0 = s.spawn(move || {
                let mut rv = Rendezvous::host(listener, cfg(0, 3, GENEROUS)).unwrap();
                rv.all_gather("alpha", b"0").unwrap_err()
            });
            let h1 = s.spawn(move || {
                let mut rv = Rendezvous::join(&a1, cfg(1, 3, GENEROUS)).unwrap();
                rv.all_gather("alpha", b"1").unwrap_err()
            });
            let h2 = s.spawn(move || {
                let mut rv = Rendezvous::join(&a2, cfg(2, 3, GENEROUS)).unwrap();
                rv.all_gather("beta", b"2").unwrap_err()
            });
            [h0.join().unwrap(), h1.join().unwrap(), h2.join().unwrap()]
        });
        for e in &errs {
            assert!(matches!(e, RendezvousError::Mismatch(_)), "{e:?}");
            let msg = e.to_string();
            assert!(
                msg.contains("\"alpha\"") && msg.contains("\"beta\"") && msg.contains("rank 2 (node-1 GPU 0)"),
                "{msg}"
            );
        }
    }
}
