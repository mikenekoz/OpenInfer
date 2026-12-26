//! A rank's process in a program: the stages and engines placed on the rank, on one
//! device thread, serving what the front process sends.
//!
//! Each turn takes the messages that arrived, uploads values that came from other ranks, runs a
//! batch of every stage, hands out values asked for, and advances every engine by a step. A rank
//! that can do nothing waits for messages.
//!
//! An engine on several ranks has its requests on the first of them, which tells the others each step
//! as it runs it; they run it as the message comes.
//!
//! A value stays with the rank that made it. When a request here reads one from another rank, the
//! front has had that rank *lend* it: it is kept until this one has fetched it, or said that it
//! does not need it. The data goes from rank to rank, through host memory; the front never sees it.

use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::net::TcpListener;
use std::os::unix::net::UnixStream;
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use crossbeam_channel::{Receiver, RecvTimeoutError, Sender};
use openinfer_core::api::comm::GroupTable;
use openinfer_core::comm::rendezvous::{self, Rendezvous};
use openinfer_core::comm::Job;
use openinfer_core::config::resolve;
use openinfer_core::device;
use openinfer_core::engine::device::ExecutorDevice;
use openinfer_core::engine::{
    build_engine_on, build_follower_on, BuildReport, Follower, HostTensor, InputValue, PlacedRows,
};
use openinfer_core::rank::Rank;
use openinfer_core::stage::{build_stage, resolve_stage, CallData, PreparedCall};
use openinfer_core::values::ValueId;
use serde::{de::DeserializeOwned, Serialize};

use crate::backend::{engine_info, Cancel, Event, OutputSpec, Requests, Submission, DRAIN};
use crate::ipc::{
    read_frame, read_step, write_frame, EngineInfo, FromRank, Submit, ToPeer, ToRank, WireCallInput, WireInput,
};
use crate::program::{PartArchive, ProgramSpec};
use crate::tokenizer::TextTokenizer;

/// This rank's connections.
pub struct Connections {
    pub front: UnixStream,
    /// By rank.
    pub peers: Vec<(usize, UnixStream)>,
}

type Blobs = Vec<Vec<u8>>;

enum Incoming {
    Front(ToRank, Blobs),
    Peer(usize, ToPeer, Blobs),
    /// The front process is gone, or done.
    End,
}

/// Build rank `me` of the program the front describes and serve it until the front closes the
/// connection. An error has been reported to the front.
pub fn run_rank(me: usize, connections: Connections) -> Result<(), String> {
    let Connections { mut front, peers } = connections;
    let spec = match read_frame::<ToRank>(&mut front) {
        Ok(Some((ToRank::Program { spec }, _))) => *spec,
        Ok(None) => return Ok(()), // it gave up before it began
        Ok(Some(_)) => return Err("the front process sent something before the program".into()),
        Err(e) => return Err(format!("reading the program: {e}")),
    };
    let (inbox_tx, inbox) = crossbeam_channel::unbounded();
    let (out, front_writer) = writer("oi-front-out", front.try_clone().map_err(|e| e.to_string())?);
    let mut peers: HashMap<usize, UnixStream> = peers.into_iter().collect();
    let result = build(&spec, me, &mut peers).and_then(|(rank, mut parts, infos, rooms)| {
        let mut to_peers = HashMap::new();
        for (peer, stream) in peers {
            let (tx, _) = writer(&format!("oi-peer{peer}-out"), stream.try_clone().map_err(|e| e.to_string())?);
            to_peers.insert(peer, tx);
            // the front notices when a rank ends: a peer that is gone needs nothing here
            reader(
                &format!("oi-peer{peer}-in"),
                stream,
                inbox_tx.clone(),
                move |m, b| Incoming::Peer(peer, m, b),
                false,
            );
        }
        for (i, part) in parts.iter_mut().enumerate() {
            let Part::Engine(requests) = part else { continue };
            let (replica, _) = spec.parts[i].replica_of(me).expect("it is here");
            if replica.len() > 1 {
                let others: Vec<_> = replica[1..].iter().map(|r| to_peers[r].clone()).collect();
                requests.engine_mut().device_mut().lead(Box::new(move |step| {
                    let (message, blobs) = ToPeer::step(i, step);
                    // one that is gone is noticed by the front, which ends the program
                    others.iter().for_each(|to| drop(to.send((message.clone(), blobs.clone()))));
                    Ok(())
                }));
            }
        }
        reader("oi-front-in", front, inbox_tx, Incoming::Front, true);
        out.send((FromRank::Ready { engines: infos, stages: rooms }, Vec::new())).ok();
        Worker::new(me, rank, parts, out.clone(), to_peers, spec.transfer_memory).run(&inbox)
    });
    if let Err(message) = &result {
        out.send((FromRank::Failed { message: message.clone() }, Vec::new())).ok();
    }
    // everything queued goes out before the process ends
    drop(out);
    front_writer.join().ok();
    result
}

/// A thread that writes frames to `stream`, until every sender is gone or the other side is.
pub(crate) fn writer<M>(name: &str, stream: UnixStream) -> (Sender<(M, Blobs)>, JoinHandle<()>)
where
    M: Serialize + Send + 'static,
{
    let (tx, rx) = crossbeam_channel::unbounded::<(M, Blobs)>();
    let thread = std::thread::Builder::new()
        .name(name.into())
        .spawn(move || {
            let mut to = BufWriter::new(&stream);
            for (message, blobs) in rx {
                if write_frame(&mut to, &message, &blobs).is_err() {
                    break;
                }
            }
            to.flush().ok();
        })
        .expect("spawn a thread");
    (tx, thread)
}

/// A thread that turns the frames from `stream` into messages for `inbox`; `ends`: say when the
/// connection ends.
fn reader<M: DeserializeOwned + Send + 'static>(
    name: &str,
    stream: UnixStream,
    inbox: Sender<Incoming>,
    wrap: impl Fn(M, Blobs) -> Incoming + Send + 'static,
    ends: bool,
) {
    let run = move || {
        let mut from = BufReader::with_capacity(1 << 16, stream);
        while let Ok(Some((message, blobs))) = read_frame(&mut from) {
            if inbox.send(wrap(message, blobs)).is_err() {
                return;
            }
        }
        if ends {
            inbox.send(Incoming::End).ok();
        }
    };
    std::thread::Builder::new().name(name.into()).spawn(run).expect("spawn a thread");
}

enum Part {
    /// By number on the rank.
    Stage(usize),
    /// The first rank of an engine, or its only one.
    Engine(Box<Requests<ExecutorDevice>>),
    /// Another rank of one.
    Follower(Box<Follower>),
    Elsewhere,
}

type Built = (Rank, Vec<Part>, Vec<Option<EngineInfo>>, Vec<Option<u64>>);

/// How long the ranks of an engine wait for each other while they build it: the ops may have to be
/// compiled first. One that fails ends the program much sooner.
const MEET: Duration = Duration::from_secs(3600);

/// Meet the other ranks of part `part`'s replica, `position` in it.
fn meet(
    part: usize,
    replica: &[usize],
    position: usize,
    groups: GroupTable,
    peers: &mut HashMap<usize, UnixStream>,
) -> Result<Job, String> {
    let config = |token| rendezvous::Config {
        rank: position as u32,
        world_size: replica.len() as u32,
        token,
        name: format!("rank {}", replica[position]),
        timeout: MEET,
    };
    let rendezvous = if position == 0 {
        // on this machine only, and closed to whoever does not know the token
        let listener = TcpListener::bind("127.0.0.1:0").map_err(|e| e.to_string())?;
        let address = listener.local_addr().map_err(|e| e.to_string())?.to_string();
        let mut random = [0u8; 16];
        File::open("/dev/urandom").and_then(|mut f| f.read_exact(&mut random)).map_err(|e| e.to_string())?;
        let token: String = random.iter().map(|b| format!("{b:02x}")).collect();
        for other in &replica[1..] {
            let message = ToPeer::Meet { part, address: address.clone(), token: token.clone() };
            let to = peers.get_mut(other).ok_or_else(|| format!("no connection to rank {other}"))?;
            write_frame(to, &message, &[] as &[Vec<u8>]).map_err(|e| format!("rank {other}: {e}"))?;
        }
        Rendezvous::host(listener, config(token))
    } else {
        let first = replica[0];
        let from = peers.get_mut(&first).ok_or_else(|| format!("no connection to rank {first}"))?;
        match read_frame(from).map_err(|e| format!("rank {first}: {e}"))? {
            Some((ToPeer::Meet { part: p, address, token }, _)) if p == part => {
                Rendezvous::join(&address, config(token))
            }
            Some(_) => return Err(format!("rank {first} said something else than where to meet")),
            None => return Err(format!("rank {first} ended while starting")),
        }
    };
    Ok(Job { rendezvous: rendezvous.map_err(|e| e.to_string())?, groups })
}

fn build(spec: &ProgramSpec, me: usize, peers: &mut HashMap<usize, UnixStream>) -> Result<Built, String> {
    let rank = Rank::new(spec.devices[me]);
    let mut tokenizer = None;
    let (mut parts, mut infos, mut rooms) = (Vec::new(), Vec::new(), vec![None; spec.parts.len()]);
    for (i, part) in spec.parts.iter().enumerate() {
        let name = &part.name;
        let at = |e: &dyn std::fmt::Display| format!("{name}: {e}");
        infos.push(None);
        let Some((replica, position)) = part.replica_of(me) else {
            parts.push(Part::Elsewhere);
            continue;
        };
        let gib = |bytes: u64| bytes as f64 / (1u64 << 30) as f64;
        parts.push(match &part.archive {
            PartArchive::Stage(archive) => {
                let resolved = resolve_stage(&archive.to_string()).map_err(|e| at(&e))?;
                let (stage, report) = build_stage(&rank, resolved).map_err(|e| at(&e))?;
                eprintln!(
                    "openinfer: rank {me}: {name}: weights {:.2} GiB, activations {:.2} GiB, outputs {:.2} GiB",
                    gib(report.weight_bytes),
                    gib(report.activation_bytes),
                    gib(report.output_bytes)
                );
                rooms[i] = Some(report.output_bytes);
                Part::Stage(rank.add_stage(stage))
            }
            PartArchive::Engine(archives) => {
                let resolved = resolve(&archives[position].to_string()).map_err(|e| at(&e))?;
                let max_seq_len = resolved.archive.engine.max_seq_len;
                let trace = resolved.trace.clone();
                let mut job = match &part.groups {
                    Some(groups) if replica.len() > 1 => {
                        Some(meet(i, replica, position, groups.clone(), peers).map_err(|e| at(&e))?)
                    }
                    _ => None,
                };
                let say = |report: &BuildReport| {
                    eprintln!(
                        "openinfer: rank {me}: {name}: weights {:.2} GiB, activations {:.2} GiB, caches {:?}",
                        gib(report.weight_bytes),
                        gib(report.activation_bytes),
                        report.cache_groups.iter().map(|(name, _, units)| (name.as_str(), *units)).collect::<Vec<_>>()
                    );
                };
                if let Some(job) = job.as_mut().filter(|_| position > 0) {
                    let (follower, report) = build_follower_on(&rank, resolved, job).map_err(|e| at(&e))?;
                    say(&report);
                    parts.push(Part::Follower(Box::new(follower)));
                    continue;
                }
                let (mut engine, report) = build_engine_on(&rank, resolved, job.as_mut()).map_err(|e| at(&e))?;
                say(&report);
                if let Some(trace) = &trace {
                    engine.arm(trace).map_err(|e| at(&e))?;
                }
                if tokenizer.is_none() {
                    tokenizer = Some(Arc::new(TextTokenizer::from_dir(&spec.checkpoint).map_err(|e| at(&e))?));
                }
                *infos.last_mut().expect("pushed") = Some(engine_info(&engine, max_seq_len));
                Part::Engine(Box::new(Requests::new(engine, tokenizer.clone().expect("just loaded"))))
            }
        });
    }
    if spec.imports(me) {
        device::select(spec.devices[me]).map_err(|e| e.to_string())?;
        rank.accept_imports(spec.transfer_memory).map_err(|e| format!("transfer_memory: {e}"))?;
    }
    Ok((rank, parts, infos, rooms))
}

struct Worker {
    me: usize,
    transfer_memory: u64,
    rank: Rank,
    parts: Vec<Part>,
    /// What the front holds, by its number.
    values: HashMap<u64, ValueId>,
    /// Held for ranks that will fetch or return them, and how many times.
    lent: HashMap<u64, (ValueId, u32)>,
    /// From peers, about values the front has not told of yet: that message is on its way.
    early: Vec<(usize, ToPeer)>,
    /// To send to a peer, or to the front (`None`), once ready. Each is held.
    wanted: Vec<(Option<usize>, u64, ValueId)>,
    /// Fetched from other ranks and not here yet.
    arriving: HashMap<u64, ValueId>,
    /// To cancel the front's requests, and the ones that ended since the last turn.
    cancels: HashMap<u64, Arc<Cancel>>,
    ended: Arc<Mutex<Vec<u64>>>,
    out: Sender<(FromRank, Blobs)>,
    peers: HashMap<usize, Sender<(ToPeer, Blobs)>>,
}

impl Worker {
    fn new(
        me: usize,
        rank: Rank,
        parts: Vec<Part>,
        out: Sender<(FromRank, Blobs)>,
        peers: HashMap<usize, Sender<(ToPeer, Blobs)>>,
        transfer_memory: u64,
    ) -> Self {
        Self {
            me,
            transfer_memory,
            rank,
            parts,
            out,
            peers,
            values: HashMap::new(),
            lent: HashMap::new(),
            early: Vec::new(),
            wanted: Vec::new(),
            arriving: HashMap::new(),
            cancels: HashMap::new(),
            ended: Arc::default(),
        }
    }

    fn run(mut self, inbox: &Receiver<Incoming>) -> Result<(), String> {
        let mut progress = true;
        loop {
            let mut taken = 0;
            while taken < DRAIN {
                let message = if taken > 0 || (progress && !self.idle()) {
                    match inbox.try_recv() {
                        Ok(m) => m,
                        Err(_) => break,
                    }
                } else if self.idle() {
                    match inbox.recv() {
                        Ok(m) => m,
                        Err(_) => return Ok(()),
                    }
                } else {
                    // something waits for memory, for a value or for its time to run out
                    match inbox.recv_timeout(Duration::from_millis(1)) {
                        Ok(m) => m,
                        Err(RecvTimeoutError::Timeout) => break,
                        Err(RecvTimeoutError::Disconnected) => return Ok(()),
                    }
                };
                taken += 1;
                match message {
                    Incoming::Front(message, blobs) => self.front(message, blobs)?,
                    Incoming::Peer(peer, message, blobs) => self.peer(peer, message, blobs)?,
                    Incoming::End => return Ok(()),
                }
            }
            progress = self.turn()?;
        }
    }

    /// Nothing to do before a message comes.
    fn idle(&self) -> bool {
        let engines = self.parts.iter().all(|p| !matches!(p, Part::Engine(e) if e.pending() > 0));
        engines && self.wanted.is_empty() && self.rank.waiting_calls() == 0 && !self.rank.waits_to_import()
    }

    /// Returns whether anything moved.
    fn turn(&mut self) -> Result<bool, String> {
        let mut progress = self.rank.run_imports().map_err(|e| e.to_string())?;
        progress |= self.rank.run_stages().map_err(|e| e.to_string())?;
        progress |= self.hand_out()?;
        for part in &mut self.parts {
            if let Part::Engine(requests) = part {
                if requests.pending() > 0 {
                    requests.advance()?;
                    progress |= !requests.waits_for_values() && !requests.stalled();
                }
            }
        }
        // requests that have all they need pinned it in the step above
        progress |= self.unstick()?;
        for id in self.ended.lock().expect("not poisoned").drain(..) {
            self.cancels.remove(&id);
        }
        Ok(progress)
    }

    /// See [`Rank::unstick`].
    fn unstick(&self) -> Result<bool, String> {
        let mut waiters: Vec<Vec<ValueId>> = self.wanted.iter().map(|&(_, _, id)| vec![id]).collect();
        for part in &self.parts {
            if let Part::Engine(requests) = part {
                waiters.extend(requests.waiting_values());
            }
        }
        // who asked for the oldest value has waited longest
        waiters.sort_by_key(|ids| ids.iter().min().copied());
        self.rank.unstick(&waiters).map_err(|e| e.to_string())
    }

    /// Send the wanted values that are ready.
    fn hand_out(&mut self) -> Result<bool, String> {
        let before = self.wanted.len();
        let mut waiting = Vec::new();
        for (to, value, id) in std::mem::take(&mut self.wanted) {
            let Some(data) = self.rank.read(id).map_err(|e| e.to_string())? else {
                waiting.push((to, value, id));
                continue;
            };
            match to {
                Some(peer) => self.tell(peer, ToPeer::Data { value }, vec![data.bytes]),
                None => {
                    self.out.send((FromRank::Value { value }, vec![data.bytes])).ok();
                }
            }
            self.release(id);
        }
        self.wanted = waiting;
        Ok(self.wanted.len() != before)
    }

    fn tell(&self, peer: usize, message: ToPeer, blobs: Blobs) {
        // it may be gone; the front ends the program then
        self.peers[&peer].send((message, blobs)).ok();
    }

    fn hold(&self, id: ValueId) {
        self.rank.values().borrow_mut().hold(id).expect("held already");
    }

    fn release(&self, id: ValueId) {
        self.rank.values().borrow_mut().release(id).expect("held");
    }

    fn known(&self, value: u64) -> Result<ValueId, String> {
        self.values
            .get(&value)
            .copied()
            .ok_or_else(|| format!("the front process refers to value {value}, unknown here"))
    }

    fn front(&mut self, message: ToRank, mut blobs: Blobs) -> Result<(), String> {
        match message {
            ToRank::Program { .. } => return Err("the front process sent a second program".into()),
            ToRank::Call { part, items, inputs, outputs } => {
                let Some(&Part::Stage(stage)) = self.parts.get(part) else {
                    return Err(format!("part {part} is not a stage on this rank"));
                };
                let (ids, infos): (Vec<u64>, Vec<_>) = outputs.into_iter().unzip();
                let outputs = infos.into_iter().map(|i| i.info()).collect::<Result<_, _>>()?;
                let (mut blobs, mut held) = (blobs.into_iter(), HashMap::new());
                let mut taken = |input| match input {
                    WireCallInput::Host => Ok(CallData::Bytes(blobs.next().ok_or("a call without all its inputs")?)),
                    WireCallInput::Value { value, home, info, from, bytes } => {
                        let id = self.bring_once(&mut held, value, home, info)?;
                        Ok::<_, String>(CallData::Value { value: id.0, from, bytes })
                    }
                };
                let inputs = inputs.into_iter().map(&mut taken).collect::<Result<_, _>>()?;
                let made = self.rank.enqueue(stage, PreparedCall { items, inputs, outputs });
                // the call holds them now, if it is to run
                held.into_values().for_each(|id| self.release(id));
                self.values.extend(ids.into_iter().zip(made));
            }
            ToRank::Release { value } => {
                let id = self.known(value)?;
                self.values.remove(&value);
                self.release(id);
                // whoever still wants to read it has gone away
                let (gone, rest) =
                    std::mem::take(&mut self.wanted).into_iter().partition(|w| (w.0, w.1) == (None, value));
                self.wanted = rest;
                Vec::into_iter(gone).for_each(|(_, _, id)| self.release(id));
            }
            ToRank::Lend { value } => {
                let id = self.known(value)?;
                self.hold(id);
                self.lent.entry(value).or_insert((id, 0)).1 += 1;
                for (peer, message) in std::mem::take(&mut self.early) {
                    self.peer(peer, message, Vec::new())?;
                }
            }
            ToRank::Read { value } => {
                let id = self.known(value)?;
                self.hold(id);
                self.wanted.push((None, value, id));
            }
            ToRank::Submit(s) => {
                blobs.reverse(); // taken from the end
                self.submit(*s, blobs)?;
            }
            ToRank::Cancel { id } => {
                if let Some(cancel) = self.cancels.remove(&id) {
                    cancel.set();
                }
            }
        }
        Ok(())
    }

    fn peer(&mut self, peer: usize, message: ToPeer, mut blobs: Blobs) -> Result<(), String> {
        match message {
            ToPeer::Fetch { value } | ToPeer::Return { value } => {
                let Some((id, times)) = self.lent.get_mut(&value) else {
                    self.early.push((peer, message));
                    return Ok(());
                };
                let id = *id;
                *times -= 1;
                if *times == 0 {
                    self.lent.remove(&value);
                }
                match message {
                    // held until it is sent
                    ToPeer::Fetch { .. } => self.wanted.push((Some(peer), value, id)),
                    _ => self.release(id),
                }
            }
            ToPeer::Data { value } => {
                let id =
                    self.arriving.remove(&value).ok_or_else(|| format!("rank {peer} sent value {value} unasked"))?;
                self.rank.import(id, blobs.pop().unwrap_or_default());
            }
            ToPeer::Step { part, entry, transfers, bindings, inputs } => {
                let Some(Part::Follower(follower)) = self.parts.get_mut(part) else {
                    return Err(format!("rank {peer} leads part {part}, which this rank does not follow"));
                };
                follower.run(&read_step(entry, transfers, bindings, inputs, blobs)?).map_err(|e| e.to_string())?;
            }
            ToPeer::Meet { .. } => return Err(format!("rank {peer} wants to meet again")),
        }
        Ok(())
    }

    fn submit(&mut self, s: Submit, mut blobs: Blobs) -> Result<(), String> {
        let id = s.id;
        let mut held = HashMap::new();
        let prompt = blobs.pop().unwrap_or_default();
        let prompt: Vec<u32> = prompt.as_chunks::<4>().0.iter().map(|b| u32::from_le_bytes(*b)).collect();
        let mut inputs = BTreeMap::new();
        for (name, input) in s.inputs {
            let value = match input {
                WireInput::Host { dtype, shape } => {
                    let dtype = dtype.parse().map_err(|e| format!("{e}"))?;
                    InputValue::Host(HostTensor { shape, dtype, bytes: blobs.pop().unwrap_or_default() })
                }
                WireInput::Rows { rows } => {
                    let mut placed = Vec::with_capacity(rows.len());
                    for r in rows {
                        let value = self.bring_once(&mut held, r.value, r.home, r.info)?;
                        placed.push(PlacedRows { value, token: r.token, row: r.row, len: r.len });
                    }
                    InputValue::Rows(placed)
                }
            };
            inputs.insert(name, value);
        }
        let cancel = Arc::new(Cancel::default());
        self.cancels.insert(id, cancel.clone());
        let (out, ended) = (self.out.clone(), self.ended.clone());
        let submission = Submission {
            part: s.part,
            prompt,
            max_new_tokens: s.max_new_tokens,
            stop_tokens: s.stop_tokens,
            sampling: s.sampling.into(),
            inputs: Vec::new(),
            checkpoint_hints: s.checkpoint_hints,
            operations: s.operations,
            output: OutputSpec { stop: s.stop, think: s.think },
            deadline: Instant::now() + Duration::from_millis(s.timeout_ms),
            cancel,
            events: Box::new(move |event| {
                let message = match event {
                    Event::Delta(d) => FromRank::Delta {
                        id,
                        content: d.text.content,
                        reasoning: d.text.reasoning,
                        logprobs: d.logprobs.into_iter().map(Into::into).collect(),
                    },
                    Event::Done { stopped, completion_tokens, cached_tokens } => {
                        ended.lock().expect("not poisoned").push(id);
                        FromRank::Done { id, stopped, completion_tokens, cached_tokens }
                    }
                    Event::Error(message) => {
                        ended.lock().expect("not poisoned").push(id);
                        FromRank::Error { id, message }
                    }
                };
                out.send((message, Vec::new())).ok();
            }),
            trace_id: s.trace_id,
        };
        let Some(Part::Engine(requests)) = self.parts.get_mut(s.part) else {
            return Err(format!("part {} is not an engine on this rank", s.part));
        };
        requests.submit(submission, inputs);
        // the request holds them now, or was refused
        held.into_values().for_each(|id| self.release(id));
        Ok(())
    }

    /// [`Self::bring`], if `held` does not have it yet: the front lends a value once for all the places that one
    /// call or request has it in.
    fn bring_once(
        &mut self,
        held: &mut HashMap<u64, ValueId>,
        value: u64,
        home: usize,
        info: crate::ipc::WireInfo,
    ) -> Result<ValueId, String> {
        if let Some(&id) = held.get(&value) {
            return Ok(id);
        }
        let id = self.bring(value, home, info)?;
        held.insert(value, id);
        Ok(id)
    }

    /// Hold value `value` of rank `home` here, fetching it if need be.
    fn bring(&mut self, value: u64, home: usize, info: crate::ipc::WireInfo) -> Result<ValueId, String> {
        if home == self.me {
            let id = self.known(value)?;
            self.hold(id);
            return Ok(id);
        }
        if !self.rank.takes_imports() {
            // only `run` knows which stages read other stages' outputs: such a rank makes room when it
            // first happens
            let failed = |e| format!("transfer_memory for what stages take from other ranks: {e}");
            self.rank.accept_imports(self.transfer_memory).map_err(failed)?;
        }
        let (id, new) = self.rank.open_import(info.info()?).ok_or("this rank takes no values from others")?;
        if new {
            self.arriving.insert(value, id);
            self.tell(home, ToPeer::Fetch { value }, Vec::new());
        } else {
            self.tell(home, ToPeer::Return { value }, Vec::new());
        }
        Ok(id)
    }
}
