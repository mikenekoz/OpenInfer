//! The front process's side of a program's ranks: calls to stages, requests to engines, and where
//! the values are ([`crate::worker`] is the other side).
//!
//! Replicas: equal calls of a stage go to the same one, so that they are computed once. A request
//! goes to the engine that has seen the longest part of its prompt, among those not much busier
//! than the least busy.

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::future::Future;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::io::BufReader;
use std::os::unix::net::UnixStream;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Instant;

use crossbeam_channel::Sender;
use openinfer_core::api::trace::Tracer;
use openinfer_core::engine::HostTensor;
use openinfer_core::stage::{resolve_stage, StageSignature};
use openinfer_core::values::ValueInfo;
use tokio::sync::watch;

use crate::backend::{Backend, Event, EventSink, GivenInput, Submission};
use crate::ipc::{read_frame, EngineInfo, FromRank, Submit, ToRank, WireInput, WireRows};
use crate::output::{Delta, Split};
use crate::program::{PartArchive, ProgramSpec};
use crate::worker::writer;

/// The ranks of a running program.
pub struct Remote {
    links: Vec<Link>,
    parts: Vec<Part>,
    /// Values the front holds, and the rank each is on.
    values: Mutex<HashMap<u64, (usize, ValueInfo)>>,
    next: AtomicU64,
    state: Arc<State>,
    tracer: Tracer,
}

/// The connection to one rank.
struct Link {
    out: Sender<(ToRank, Vec<Vec<u8>>)>,
    waiting: Arc<Waiting>,
}

type ReadDone = Box<dyn FnOnce(Result<Vec<u8>, String>) + Send>;

/// Who waits for something from a rank.
#[derive(Default)]
struct Waiting {
    requests: Mutex<HashMap<u64, EventSink>>,
    reads: Mutex<HashMap<u64, Vec<ReadDone>>>,
}

struct State {
    healthy: AtomicBool,
    failure: watch::Sender<Option<String>>,
    /// Of every link: when one rank fails, nothing on the others is waited for either, as it may
    /// need that rank.
    waiting: Mutex<Vec<Arc<Waiting>>>,
}

impl State {
    fn fail(&self, why: &str) {
        self.healthy.store(false, Ordering::SeqCst);
        self.failure.send_if_modified(|f| {
            let first = f.is_none();
            f.get_or_insert_with(|| why.to_owned());
            first
        });
        // taken out first: what is called may take other locks, Python's among them
        let links: Vec<Arc<Waiting>> = lock(&self.waiting).clone();
        for waiting in links {
            let sinks: Vec<EventSink> = lock(&waiting.requests).drain().map(|(_, sink)| sink).collect();
            let reads: Vec<ReadDone> = lock(&waiting.reads).drain().flat_map(|(_, done)| done).collect();
            sinks.into_iter().for_each(|sink| sink(Event::Error(why.to_owned())));
            reads.into_iter().for_each(|done| done(Err(why.to_owned())));
        }
    }
}

enum Part {
    Stage { signature: Arc<StageSignature>, ranks: Vec<usize> },
    Engine { info: EngineInfo, replicas: Vec<Replica> },
}

struct Replica {
    rank: usize,
    pending: Arc<AtomicUsize>,
    seen: Mutex<Seen>,
}

/// Prompts a replica was sent, as chained hashes of their blocks.
#[derive(Default)]
struct Seen {
    blocks: HashSet<u64>,
    order: VecDeque<u64>,
}

const SEEN_BLOCK: usize = 64;
const SEEN_BLOCKS: usize = 1 << 16;
/// How many more requests a replica may have than the least busy, to be picked for its cache.
const SLACK: usize = 4;

fn blocks(prompt: &[u32]) -> Vec<u64> {
    let mut hash = DefaultHasher::new();
    let block = |b: &[u32]| {
        b.hash(&mut hash);
        hash.finish()
    };
    prompt.chunks_exact(SEEN_BLOCK).map(block).collect()
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

impl Remote {
    /// Connect to the ranks, which are starting: `streams[r]` leads to rank `r`. Returns once all
    /// have built their parts, or the first failure.
    pub fn connect(spec: &ProgramSpec, streams: Vec<UnixStream>) -> Result<Self, String> {
        let (failure, _) = watch::channel(None);
        let state = Arc::new(State { healthy: AtomicBool::new(true), failure, waiting: Mutex::default() });
        let (ready_tx, ready) = std::sync::mpsc::channel();
        let mut links = Vec::new();
        for (rank, stream) in streams.into_iter().enumerate() {
            let waiting = Arc::new(Waiting::default());
            lock(&state.waiting).push(waiting.clone());
            let (out, _) = writer(&format!("oi-rank{rank}-out"), stream.try_clone().map_err(|e| e.to_string())?);
            let (w, s, tx) = (waiting.clone(), state.clone(), ready_tx.clone());
            std::thread::Builder::new()
                .name(format!("oi-rank{rank}-in"))
                .spawn(move || listen(rank, stream, &w, &s, tx))
                .map_err(|e| e.to_string())?;
            out.send((ToRank::Program { spec: Box::new(spec.clone()) }, Vec::new())).ok();
            links.push(Link { out, waiting });
        }
        drop(ready_tx);
        let mut infos: Vec<Vec<Option<EngineInfo>>> = vec![Vec::new(); links.len()];
        for _ in 0..links.len() {
            let (rank, engines) = ready.recv().map_err(|_| "a rank ended while starting".to_string())??;
            infos[rank] = engines;
        }
        let parts = spec.parts.iter().enumerate().map(|(i, part)| {
            Ok(match &part.archive {
                PartArchive::Stage(archive) => {
                    let resolved = resolve_stage(&archive.to_string()).map_err(|e| format!("{}: {e}", part.name))?;
                    Part::Stage { signature: resolved.signature, ranks: part.ranks.clone() }
                }
                PartArchive::Engine(_) => {
                    let replica = |&rank| Replica { rank, pending: Arc::default(), seen: Mutex::default() };
                    let info = infos[part.ranks[0]].get(i).copied().flatten();
                    let info = info.ok_or_else(|| format!("{}: its rank does not have it", part.name))?;
                    Part::Engine { info, replicas: part.ranks.iter().map(replica).collect() }
                }
            })
        });
        let parts = parts.collect::<Result<_, String>>()?;
        Ok(Self { links, parts, values: Mutex::default(), next: AtomicU64::new(0), state, tracer: Tracer::new() })
    }

    fn send(&self, rank: usize, message: ToRank, blobs: Vec<Vec<u8>>) {
        // a rank that is gone is reported by `failed`
        self.links[rank].out.send((message, blobs)).ok();
    }

    /// Call stage `part`. Its outputs at once: name, number and what it will be, each held until
    /// [`Self::release`]. The error says what is wrong with the inputs.
    pub fn call(
        &self,
        part: usize,
        inputs: BTreeMap<String, HostTensor>,
    ) -> Result<Vec<(String, u64, ValueInfo)>, String> {
        let Some(Part::Stage { signature, ranks }) = self.parts.get(part) else {
            return Err("this part of the program is not a stage".into());
        };
        let call = signature.prepare(inputs)?;
        let digest = call.outputs[0].digest;
        let rank = ranks[u64::from_le_bytes(digest[..8].try_into().expect("eight bytes")) as usize % ranks.len()];
        let first = self.next.fetch_add(call.outputs.len() as u64, Ordering::Relaxed);
        let outputs: Vec<(String, u64, ValueInfo)> = signature
            .output_names()
            .zip(call.outputs)
            .enumerate()
            .map(|(i, (name, info))| (name.to_owned(), first + i as u64, info))
            .collect();
        let mut values = lock(&self.values);
        values.extend(outputs.iter().map(|(_, value, info)| (*value, (rank, info.clone()))));
        let wire = outputs.iter().map(|(_, value, info)| (*value, info.into())).collect();
        // under the lock: whoever sees the value sends after this
        self.send(rank, ToRank::Call { part, items: call.items, outputs: wire }, call.inputs);
        Ok(outputs)
    }

    /// Let go of a value [`Self::call`] returned.
    pub fn release(&self, value: u64) {
        let mut values = lock(&self.values);
        if let Some((rank, _)) = values.remove(&value) {
            self.send(rank, ToRank::Release { value }, Vec::new());
        }
    }

    /// Have `done` called with a value's bytes, on another thread, when it is there.
    pub fn read(&self, value: u64, done: ReadDone) {
        // `done` is never called under a lock: it may wait for another thread that wants it
        let refused = {
            let values = lock(&self.values);
            match values.get(&value) {
                None => Some((done, "the value was released")),
                Some(&(rank, _)) => {
                    let mut reads = lock(&self.links[rank].waiting.reads);
                    if self.healthy() {
                        reads.entry(value).or_default().push(done);
                        self.send(rank, ToRank::Read { value }, Vec::new());
                        None
                    } else {
                        Some((done, "the program has failed"))
                    }
                }
            }
        };
        if let Some((done, why)) = refused {
            done(Err(why.into()));
        }
    }

    /// Resolves with the message when a rank fails or ends.
    fn failure(&self) -> impl Future<Output = String> + Send + 'static {
        let mut failure = self.state.failure.subscribe();
        async move {
            loop {
                if let Some(message) = failure.borrow_and_update().clone() {
                    return message;
                }
                if failure.changed().await.is_err() {
                    std::future::pending::<()>().await;
                }
            }
        }
    }

    fn pick<'a>(&self, replicas: &'a [Replica], blocks: &[u64]) -> &'a Replica {
        let least = replicas.iter().map(|r| r.pending.load(Ordering::Relaxed)).min().expect("a part has a rank");
        let seen = |r: &Replica| {
            let seen = lock(&r.seen);
            blocks.iter().take_while(|b| seen.blocks.contains(b)).count()
        };
        let busy = |r: &Replica| r.pending.load(Ordering::Relaxed);
        let candidates = replicas.iter().filter(|r| busy(r) <= least + SLACK);
        candidates.min_by_key(|r| (std::cmp::Reverse(seen(r)), busy(r))).unwrap_or(&replicas[0])
    }

    fn wire_inputs(
        &self,
        rank: usize,
        inputs: Vec<(String, GivenInput)>,
        blobs: &mut Vec<Vec<u8>>,
    ) -> Result<Vec<(String, WireInput)>, String> {
        let values = lock(&self.values);
        let mut lent = HashSet::new();
        let mut out = Vec::with_capacity(inputs.len());
        for (name, input) in inputs {
            let wire = match input {
                GivenInput::Host(t) => {
                    blobs.push(t.bytes);
                    WireInput::Host { dtype: t.dtype.name().into(), shape: t.shape }
                }
                GivenInput::Rows(rows) => {
                    let mut wire = Vec::with_capacity(rows.len());
                    for r in rows {
                        let (home, info) =
                            values.get(&r.value).ok_or_else(|| format!("input {name:?}: its handle was released"))?;
                        if *home != rank {
                            lent.insert((*home, r.value));
                        }
                        let (home, info) = (*home, info.into());
                        wire.push(WireRows { value: r.value, home, info, token: r.token, row: r.row, len: r.len });
                    }
                    WireInput::Rows { rows: wire }
                }
            };
            out.push((name, wire));
        }
        // before the caller can release them
        for (home, value) in lent {
            self.send(home, ToRank::Lend { value }, Vec::new());
        }
        Ok(out)
    }
}

impl Backend for Remote {
    fn healthy(&self) -> bool {
        self.state.healthy.load(Ordering::SeqCst)
    }

    fn engine(&self, part: usize) -> EngineInfo {
        match &self.parts[part] {
            Part::Engine { info, .. } => *info,
            Part::Stage { .. } => EngineInfo { sampling: false, max_top_logprobs: None, max_seq_len: 0 },
        }
    }

    fn samples(&self) -> bool {
        self.parts.iter().any(|p| matches!(p, Part::Engine { info, .. } if info.sampling))
    }

    fn tracer(&self) -> &Tracer {
        &self.tracer
    }

    fn failed(&self) -> Pin<Box<dyn Future<Output = String> + Send>> {
        Box::pin(self.failure())
    }

    fn submit(&self, s: Submission) -> bool {
        let Some(Part::Engine { replicas, .. }) = self.parts.get(s.part) else {
            (s.events)(Event::Error("this part of the program is not an engine".into()));
            return true;
        };
        let blocks = blocks(&s.prompt);
        let replica = self.pick(replicas, &blocks);
        let link = &self.links[replica.rank];
        let mut blobs = vec![s.prompt.iter().flat_map(|t| t.to_le_bytes()).collect()];
        let inputs = match self.wire_inputs(replica.rank, s.inputs, &mut blobs) {
            Ok(inputs) => inputs,
            Err(e) => {
                (s.events)(Event::Error(e));
                return true;
            }
        };
        let id = self.next.fetch_add(1, Ordering::Relaxed);
        let pending = replica.pending.clone();
        pending.fetch_add(1, Ordering::Relaxed);
        let sink: EventSink = Box::new(move |event| {
            if !matches!(event, Event::Delta(_)) {
                pending.fetch_sub(1, Ordering::Relaxed);
            }
            (s.events)(event);
        });
        {
            // a failure drains the requests under this lock, after `healthy` turned false
            let mut requests = lock(&link.waiting.requests);
            if !self.healthy() {
                return false;
            }
            requests.insert(id, sink);
        }
        lock(&replica.seen).add(blocks);
        let message = Submit {
            part: s.part,
            id,
            max_new_tokens: s.max_new_tokens,
            stop_tokens: s.stop_tokens,
            sampling: s.sampling.into(),
            checkpoint_hints: s.checkpoint_hints,
            stop: s.output.stop,
            think: s.output.think,
            timeout_ms: s.deadline.saturating_duration_since(Instant::now()).as_millis() as u64,
            trace_id: s.trace_id,
            inputs,
        };
        self.send(replica.rank, ToRank::Submit(Box::new(message)), blobs);
        let out = link.out.clone();
        s.cancel.on_set(move || {
            out.send((ToRank::Cancel { id }, Vec::new())).ok();
        });
        true
    }
}

impl Seen {
    fn add(&mut self, blocks: Vec<u64>) {
        for b in blocks {
            if self.blocks.insert(b) {
                self.order.push_back(b);
            }
        }
        while self.order.len() > SEEN_BLOCKS {
            let old = self.order.pop_front().expect("not empty");
            self.blocks.remove(&old);
        }
    }
}

type Ready = Result<(usize, Vec<Option<EngineInfo>>), String>;

/// Take what rank `rank` sends, until the connection ends.
fn listen(rank: usize, stream: UnixStream, waiting: &Waiting, state: &State, ready: std::sync::mpsc::Sender<Ready>) {
    let mut from = BufReader::with_capacity(1 << 16, stream);
    let mut ready = Some(ready);
    let why = loop {
        match read_frame::<FromRank>(&mut from) {
            Ok(Some((message, mut blobs))) => match message {
                FromRank::Ready { engines } => {
                    if let Some(tx) = ready.take() {
                        tx.send(Ok((rank, engines))).ok();
                    }
                }
                FromRank::Failed { message } => break message,
                FromRank::Delta { id, content, reasoning, logprobs } => {
                    let logprobs = logprobs.into_iter().map(Into::into).collect();
                    if let Some(sink) = lock(&waiting.requests).get(&id) {
                        sink(Event::Delta(Delta { text: Split { reasoning, content }, logprobs }));
                    }
                }
                FromRank::Done { id, stopped, completion_tokens, cached_tokens } => {
                    if let Some(sink) = lock(&waiting.requests).remove(&id) {
                        sink(Event::Done { stopped, completion_tokens, cached_tokens });
                    }
                }
                FromRank::Error { id, message } => {
                    if let Some(sink) = lock(&waiting.requests).remove(&id) {
                        sink(Event::Error(message));
                    }
                }
                FromRank::Value { value } => {
                    let data = blobs.pop().unwrap_or_default();
                    let mut reads = lock(&waiting.reads);
                    // one answer for each time it was asked for
                    let done = reads.get_mut(&value).and_then(Vec::pop);
                    if reads.get(&value).is_some_and(Vec::is_empty) {
                        reads.remove(&value);
                    }
                    drop(reads);
                    if let Some(done) = done {
                        done(Ok(data));
                    }
                }
            },
            Ok(None) => break "its process ended".into(),
            Err(e) => break format!("its connection broke: {e}"),
        }
    };
    let why = format!("rank {rank}: {why}");
    if let Some(tx) = ready.take() {
        tx.send(Err(why.clone())).ok();
    }
    state.fail(&why);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::{Cancel, OutputSpec};
    use crate::ipc::write_frame;
    use openinfer_core::engine::Sampling;
    use serde_json::json;
    use std::sync::mpsc;
    use std::time::Duration;

    /// Two replicas of an engine, played by the test: what each is sent, and the way to answer.
    fn replicas() -> (Remote, Vec<(mpsc::Receiver<ToRank>, UnixStream)>) {
        let spec = json!({"version": 1, "parts": [{"name": "lm", "ranks": [0, 1], "archive": {"engine": {}}}],
            "devices": [0, 0], "checkpoint": "/x", "transfer_memory": 1});
        let spec = ProgramSpec::parse(&spec.to_string()).unwrap();
        let (mut ours, mut theirs) = (Vec::new(), Vec::new());
        for _ in 0..2 {
            let (a, mut b) = UnixStream::pair().unwrap();
            let info = EngineInfo { sampling: true, max_top_logprobs: None, max_seq_len: 100 };
            write_frame(&mut b, &FromRank::Ready { engines: vec![Some(info)] }, &[] as &[Vec<u8>]).unwrap();
            let (tx, rx) = mpsc::channel();
            let mut from = b.try_clone().unwrap();
            std::thread::spawn(move || {
                while let Ok(Some((message, _))) = read_frame::<ToRank>(&mut from) {
                    tx.send(message).ok();
                }
            });
            ours.push(a);
            theirs.push((rx, b));
        }
        (Remote::connect(&spec, ours).unwrap(), theirs)
    }

    fn submission(prompt: Vec<u32>) -> (Submission, Arc<Cancel>, mpsc::Receiver<Event>) {
        let (tx, rx) = mpsc::channel();
        let cancel = Arc::new(Cancel::default());
        let s = Submission {
            part: 0,
            prompt,
            max_new_tokens: 1,
            stop_tokens: Vec::new(),
            sampling: Sampling::default(),
            inputs: Vec::new(),
            checkpoint_hints: Vec::new(),
            output: OutputSpec { stop: Vec::new(), think: None },
            deadline: Instant::now() + Duration::from_secs(9),
            cancel: cancel.clone(),
            events: Box::new(move |e| {
                tx.send(e).ok();
            }),
            trace_id: 0,
        };
        (s, cancel, rx)
    }

    /// The next request a replica gets; the messages before it are skipped.
    fn next_submit(rx: &mpsc::Receiver<ToRank>) -> Option<u64> {
        loop {
            match rx.recv_timeout(Duration::from_millis(200)) {
                Ok(ToRank::Submit(s)) => return Some(s.id),
                Ok(_) => {}
                Err(_) => return None,
            }
        }
    }

    #[test]
    fn requests_go_where_their_prefix_is_and_leave_no_trace_when_cancelled() {
        let (remote, mut ranks) = replicas();
        let prompt: Vec<u32> = (0..200).collect();
        let mut home = None;
        for _ in 0..20 {
            let (s, cancel, events) = submission(prompt.clone());
            assert!(remote.submit(s));
            // the same replica every time, although every client leaves
            let at = (0..2).find_map(|r| next_submit(&ranks[r].0).map(|id| (r, id)));
            let (r, id) = at.expect("one got it");
            assert_eq!(*home.get_or_insert(r), r);
            cancel.set();
            let error = FromRank::Error { id, message: "the request was cancelled".into() };
            write_frame(&mut ranks[r].1, &error, &[] as &[Vec<u8>]).unwrap();
            assert!(matches!(events.recv_timeout(Duration::from_secs(5)), Ok(Event::Error(_))));
        }
        let Part::Engine { replicas, .. } = &remote.parts[0] else { panic!("an engine") };
        assert!(replicas.iter().all(|r| r.pending.load(Ordering::Relaxed) == 0));
        assert!(remote.links.iter().all(|l| lock(&l.waiting.requests).is_empty()));
    }

    #[test]
    fn one_failure_ends_what_waits_for_any_rank() {
        let (remote, mut ranks) = replicas();
        let mut waiting = Vec::new();
        for i in 0..4 {
            let (s, _, events) = submission(vec![i; 100]);
            assert!(remote.submit(s));
            waiting.push(events);
        }
        drop(ranks.remove(0).1.shutdown(std::net::Shutdown::Both));
        for events in waiting {
            let Ok(Event::Error(why)) = events.recv_timeout(Duration::from_secs(5)) else { panic!("no error") };
            assert!(why.contains("rank 0: its process ended"), "{why}");
        }
        assert!(!remote.healthy());
        let (s, _, _events) = submission(vec![1]);
        assert!(!remote.submit(s));
    }
}
