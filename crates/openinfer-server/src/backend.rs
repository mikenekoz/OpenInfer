//! The engine thread: it builds the [`Engine`], owns it, and is the only
//! thread that touches it. HTTP handlers submit requests through an unbounded channel (admission
//! is limited before that, so cancellation and shutdown never block); each request gets its
//! events through its own unbounded channel, so a slow client never blocks the engine.
//!
//! Every generated token goes through the request's [`RequestOutput`] inside the engine's
//! per-token hook: a stop string ends the request on the very token that completed it.

use std::collections::{BTreeMap, HashMap};
use std::future::Future;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use crossbeam_channel::{Receiver, RecvTimeoutError, Sender};
use openinfer_core::api::trace::Tracer;
use openinfer_core::engine::{
    Device, Engine, EngineError, Finish, HostTensor, InputValue, NewRequest, ReqId, Sampling,
};

pub use crate::ipc::EngineInfo;
use crate::output::{Delta, ReasoningSplitter, RequestOutput};
use crate::tokenizer::TextTokenizer;
use openinfer_core::values::ValueId;

/// Whatever runs the requests: an engine in this process ([`EngineHandle`]), or the ranks of a
/// program ([`crate::remote::Remote`]).
pub trait Backend: Send + Sync + 'static {
    /// False after it failed: every request since ends with an error.
    fn healthy(&self) -> bool;
    /// What engine `part` can do.
    fn engine(&self, part: usize) -> EngineInfo;
    /// Whether some engine samples, rather than only decoding greedily.
    fn samples(&self) -> bool;
    fn tracer(&self) -> &Tracer;
    /// Resolves with the reason if it fails as a whole.
    fn failed(&self) -> Pin<Box<dyn Future<Output = String> + Send>> {
        Box::pin(std::future::pending())
    }
    /// Hand over a request. `false`: the backend is gone.
    fn submit(&self, s: Submission) -> bool;
}

/// Whether a request's client went away.
#[derive(Default)]
pub struct Cancel {
    set: AtomicBool,
    then: OnceLock<Box<dyn Fn() + Send + Sync>>,
}

impl Cancel {
    pub fn set(&self) {
        self.set.store(true, Ordering::SeqCst);
        if let Some(then) = self.then.get() {
            then();
        }
    }

    pub fn is_set(&self) -> bool {
        self.set.load(Ordering::SeqCst)
    }

    /// Have `then` called when it is set, for a backend that does not look by itself; at once if it
    /// is set already.
    pub fn on_set(&self, then: impl Fn() + Send + Sync + 'static) {
        self.then.set(Box::new(then)).ok();
        if self.is_set() {
            self.then.get().expect("just set")();
        }
    }
}

/// Where a request's events go. Called on the engine's thread: it must not block.
pub type EventSink = Box<dyn Fn(Event) + Send>;

/// What a request gives for one of the model's own inputs.
#[derive(Clone, Debug)]
pub enum GivenInput {
    Host(HostTensor),
    /// Rows of values the program's stages made.
    Rows(Vec<GivenRows>),
    PerRank(BTreeMap<usize, GivenInput>),
}

/// Rows `row .. row + len` of value `value` at tokens `token .. token + len`.
#[derive(Clone, Copy, Debug)]
pub struct GivenRows {
    pub value: u64,
    pub token: u32,
    pub row: u32,
    pub len: u32,
}

/// How to turn a request's tokens into text ([`RequestOutput`] is made where the engine is).
#[derive(Clone, Debug)]
pub struct OutputSpec {
    pub stop: Vec<String>,
    /// The ids of the thinking tags, if the reply is to be split.
    pub think: Option<(u32, u32)>,
}

impl OutputSpec {
    fn build(self, tokenizer: Arc<TextTokenizer>, prompt: &[u32]) -> RequestOutput {
        let splitter = self.think.map(|(open, close)| ReasoningSplitter::new(open, close, prompt));
        RequestOutput::new(tokenizer, self.stop, splitter)
    }
}

/// One request.
pub struct Submission {
    /// The engine to run it, by part of the program.
    pub part: usize,
    pub prompt: Vec<u32>,
    pub max_new_tokens: u32,
    /// EOS and the request's stop token ids.
    pub stop_tokens: Vec<u32>,
    pub sampling: Sampling,
    pub inputs: Vec<(String, GivenInput)>,
    /// Prompt token counts where later requests are likely to branch (the end of the system
    /// prompt, the history before the last user message): the engine prefers to keep state
    /// checkpoints there.
    pub checkpoint_hints: Vec<u32>,
    pub operations: Option<Vec<openinfer_core::engine::plan::Operation>>,
    pub output: OutputSpec,
    pub deadline: Instant,
    /// Set by the HTTP side when the client went away; checked before every step.
    pub cancel: Arc<Cancel>,
    pub events: EventSink,
    pub trace_id: u64,
}

/// What a request's HTTP handler receives, in order: text, then exactly one `Done` or `Error`.
#[derive(Debug)]
pub enum Event {
    /// New text and the logprob records that go with it.
    Delta(Delta),
    Done {
        stopped: bool,
        completion_tokens: u32,
        cached_tokens: u32,
    },
    Error(String),
}

enum Command {
    Submit(Box<Submission>),
    Shutdown,
}

/// A request inside the engine.
struct Live {
    output: RequestOutput,
    deadline: Instant,
    cancel: Arc<Cancel>,
    events: EventSink,
    tokens: u32,
    cached: u32,
    /// A stop string matched: its text is already final.
    stopped: bool,
    /// Output processing failed in the hook (the hook stopped the request).
    failed: Option<String>,
}

/// The engine thread and the channel into it.
pub struct EngineHandle {
    commands: Sender<Command>,
    healthy: Arc<AtomicBool>,
    info: EngineInfo,
    tracer: Tracer,
    thread: Option<JoinHandle<()>>,
}

impl EngineHandle {
    /// Spawn the engine thread and build the engine on it. Returns once it is built (loading
    /// weights and capturing graphs can take a while), or with the error `build` returned.
    pub fn start<D, F>(tokenizer: Arc<TextTokenizer>, max_seq_len: u32, build: F) -> Result<Self, String>
    where
        D: Device + 'static,
        F: FnOnce() -> Result<Engine<D>, String> + Send + 'static,
    {
        let (commands, inbox) = crossbeam_channel::unbounded();
        let (built_tx, built_rx) = std::sync::mpsc::channel();
        let healthy = Arc::new(AtomicBool::new(true));
        let flag = healthy.clone();
        let thread = std::thread::Builder::new()
            .name("oi-engine".into())
            .spawn(move || match build() {
                Ok(engine) => {
                    built_tx.send(Ok((engine_info(&engine, max_seq_len), engine.tracer().clone()))).ok();
                    run(Requests::new(engine, tokenizer), inbox, &flag);
                }
                Err(e) => {
                    built_tx.send(Err(e)).ok();
                }
            })
            .map_err(|e| e.to_string())?;
        let (info, tracer) = built_rx.recv().map_err(|_| "the engine thread panicked while building".to_string())??;
        Ok(Self { commands, healthy, info, tracer, thread: Some(thread) })
    }
}

pub(crate) fn engine_info<D: Device>(engine: &Engine<D>, max_seq_len: u32) -> EngineInfo {
    let caps = engine.capabilities();
    EngineInfo {
        sampling: caps.sampling,
        max_top_logprobs: caps.max_top_logprobs,
        max_seq_len,
        default_call_limit: engine.default_call_limit(),
    }
}

impl Backend for EngineHandle {
    fn healthy(&self) -> bool {
        self.healthy.load(Ordering::Relaxed)
    }

    fn engine(&self, _part: usize) -> EngineInfo {
        self.info
    }

    fn samples(&self) -> bool {
        self.info.sampling
    }

    fn tracer(&self) -> &Tracer {
        &self.tracer
    }

    fn submit(&self, s: Submission) -> bool {
        self.commands.send(Command::Submit(Box::new(s))).is_ok()
    }
}

impl Drop for EngineHandle {
    /// Stop the engine thread: requests still running end with an error.
    fn drop(&mut self) {
        self.commands.send(Command::Shutdown).ok();
        if let Some(t) = self.thread.take() {
            t.join().ok();
        }
    }
}

/// Commands taken before each step, so a flood of arrivals cannot starve running requests.
pub(crate) const DRAIN: usize = 256;

fn run<D: Device>(mut requests: Requests<D>, inbox: Receiver<Command>, healthy: &AtomicBool) {
    'serve: loop {
        // wait for work when idle; otherwise take what has arrived and step at once
        let mut taken = 0;
        while taken < DRAIN {
            let cmd = if requests.pending() == 0 && taken == 0 {
                match inbox.recv() {
                    Ok(c) => c,
                    Err(_) => break 'serve,
                }
            } else if requests.stalled() && taken == 0 {
                // a step could not run: give arrivals and cancellations a moment before retrying
                match inbox.recv_timeout(Duration::from_millis(1)) {
                    Ok(c) => c,
                    Err(RecvTimeoutError::Timeout) => break,
                    Err(RecvTimeoutError::Disconnected) => break 'serve,
                }
            } else {
                match inbox.try_recv() {
                    Ok(c) => c,
                    Err(_) => break,
                }
            };
            taken += 1;
            match cmd {
                Command::Shutdown => break 'serve,
                Command::Submit(s) => {
                    let host = |(name, input)| match input {
                        GivenInput::Host(t) => Ok((name, t.into())),
                        GivenInput::PerRank(_) => Err("per-rank input needs a program".into()),
                        GivenInput::Rows(_) => Err(format!("input {name:?}: this server runs no stages")),
                    };
                    let mut s = *s;
                    match std::mem::take(&mut s.inputs).into_iter().map(host).collect() {
                        Ok(inputs) => {
                            requests.submit(s, inputs);
                        }
                        Err(e) => (s.events)(Event::Error(e)),
                    }
                }
            }
        }
        if let Err(e) = requests.advance() {
            healthy.store(false, Ordering::Relaxed);
            requests.fail_all(&e);
            break 'serve;
        }
    }
    requests.fail_all("the server is shutting down");
}

/// An engine and the requests in it: text and events out, deadlines and cancellations in.
pub(crate) struct Requests<D: Device> {
    engine: Engine<D>,
    tokenizer: Arc<TextTokenizer>,
    live: HashMap<ReqId, Live>,
    now: u64,
}

impl<D: Device> Requests<D> {
    pub fn new(engine: Engine<D>, tokenizer: Arc<TextTokenizer>) -> Self {
        Self { engine, tokenizer, live: HashMap::new(), now: 0 }
    }

    pub fn pending(&self) -> usize {
        self.engine.pending()
    }

    pub fn engine_mut(&mut self) -> &mut Engine<D> {
        &mut self.engine
    }

    /// The last step could not run: retrying at once would not help.
    pub fn stalled(&self) -> bool {
        self.engine.stalled_steps() > 0
    }

    /// See [`Engine::waiting_values`].
    pub fn waiting_values(&self) -> impl Iterator<Item = Vec<ValueId>> + '_ {
        self.engine.waiting_values()
    }

    /// Every request waits for values.
    pub fn waits_for_values(&self) -> bool {
        self.engine.waits_for_values()
    }

    /// Hand a request to the engine, with `inputs` for its own `s.inputs`. If the engine refuses
    /// it, its events say so.
    pub fn submit(&mut self, s: Submission, inputs: BTreeMap<String, InputValue>) {
        self.submit_group(s, inputs, None)
    }

    pub fn waiting_group(&self) -> impl Iterator<Item = (u64, Vec<ValueId>)> + '_ {
        self.engine.waiting_group()
    }
    pub fn admit_group(&mut self, id: u64) -> bool {
        self.now += 1;
        self.engine.admit_group(id, self.now)
    }

    pub fn submit_group(
        &mut self,
        s: Submission,
        inputs: BTreeMap<String, InputValue>,
        group: Option<openinfer_core::engine::inputs::GroupInputs>,
    ) {
        self.now += 1;
        let output = s.output.build(self.tokenizer.clone(), &s.prompt);
        let req = NewRequest {
            prompt: s.prompt,
            max_new_tokens: s.max_new_tokens,
            stop_tokens: s.stop_tokens,
            priority: 0,
            sampling: s.sampling,
            inputs,
            trace_id: Some(s.trace_id),
        };
        match self.engine.submit_group(req, s.checkpoint_hints, self.now, s.operations, group) {
            Ok(id) => {
                let l = Live {
                    output,
                    deadline: s.deadline,
                    cancel: s.cancel,
                    events: s.events,
                    tokens: 0,
                    cached: 0,
                    stopped: false,
                    failed: None,
                };
                self.live.insert(id, l);
            }
            Err(e) => (s.events)(Event::Error(e.to_string())),
        }
    }

    pub fn fail_all(&mut self, why: &str) {
        for (_, l) in self.live.drain() {
            (l.events)(Event::Error(why.to_owned()));
        }
    }

    /// End the requests whose client went away or whose time is up, then run one step if there are
    /// any left. After an error the engine is of no more use.
    pub fn advance(&mut self) -> Result<(), String> {
        let at = Instant::now();
        let gone: Vec<ReqId> =
            self.live.iter().filter(|(_, l)| l.cancel.is_set() || at >= l.deadline).map(|(&id, _)| id).collect();
        for id in gone {
            let l = self.live.remove(&id).expect("listed");
            self.now += 1;
            self.engine.cancel(id, self.now).map_err(|e| e.to_string())?;
            // said even if the client went away: whoever is in between keeps count of requests
            let why = if l.cancel.is_set() { "the request was cancelled" } else { "the request timed out" };
            (l.events)(Event::Error(why.into()));
        }
        if self.engine.pending() == 0 {
            return Ok(());
        }
        self.step().map_err(|e| format!("the engine failed: {e}"))?;
        if self.engine.stalled_steps() >= 2 {
            // nothing pending can advance (requests are checked against the pools at admission,
            // so this is a bug): fail them rather than spin
            return Err("no request can be scheduled within the cache".into());
        }
        Ok(())
    }

    fn step(&mut self) -> Result<(), EngineError> {
        self.now += 1;
        let live = &mut self.live;
        // the hook only decides stop strings; text and logprobs go out together after the step
        let mut hook = |req: ReqId, token: u32| {
            let l = live.get_mut(&req).expect("every engine request is live");
            match l.output.push(token) {
                Ok(stopped) => {
                    l.stopped = stopped;
                    stopped
                }
                Err(e) => {
                    l.failed = Some(e.to_string());
                    true
                }
            }
        };
        let outputs = self.engine.step_with(self.now, &mut hook)?;
        for o in outputs {
            let l = live.get_mut(&o.req).expect("every engine request is live");
            l.tokens += o.token.is_some() as u32;
            if let Some(c) = o.cached_tokens {
                l.cached = c;
            }
            // the hook may have stopped the request because its text failed; either way the engine
            // has finished it
            let mut failed = l.failed.take();
            if o.finish == Some(Finish::Error) {
                failed.get_or_insert_with(|| "the model produced no valid token".into());
            } else if failed.is_none() && o.finish.is_some() && !l.stopped {
                // EOS or length: the text still held back goes out too
                failed = l.output.finish().err().map(|e| e.to_string());
            }
            if let Some(why) = failed {
                let l = live.remove(&o.req).expect("present");
                (l.events)(Event::Error(why));
                continue;
            }
            let delta = l.output.take(o.logprobs.as_ref());
            if !delta.is_empty() {
                (l.events)(Event::Delta(delta));
            }
            if let Some(finish) = o.finish {
                let l = live.remove(&o.req).expect("present");
                (l.events)(Event::Done {
                    stopped: finish == Finish::Stop,
                    completion_tokens: l.tokens,
                    cached_tokens: l.cached,
                });
            }
        }
        Ok(())
    }
}
