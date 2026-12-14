//! The engine thread (docs/design.md 7.9): it builds the [`Engine`], owns it, and is the only
//! thread that touches it. HTTP handlers submit requests through an unbounded channel (admission
//! is limited before that, so cancellation and shutdown never block); each request gets its
//! events through its own unbounded channel, so a slow client never blocks the engine.
//!
//! Every generated token goes through the request's [`RequestOutput`] inside the engine's
//! per-token hook: a stop string ends the request on the very token that completed it.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use crossbeam_channel::{Receiver, RecvTimeoutError, Sender};
use openinfer_core::api::trace::Tracer;
use openinfer_core::engine::{Device, DeviceCapabilities, Engine, Finish, NewRequest, ReqId, Sampling};
use tokio::sync::mpsc::UnboundedSender;

use crate::output::{Delta, RequestOutput};

/// One request for the engine thread.
pub struct Submission {
    pub prompt: Vec<u32>,
    pub max_new_tokens: u32,
    /// EOS and the request's stop token ids.
    pub stop_tokens: Vec<u32>,
    pub sampling: Sampling,
    /// Prompt token counts where later requests are likely to branch (the end of the system
    /// prompt, the history before the last user message): the engine prefers to keep state
    /// checkpoints there (docs/design.md 7.4.6).
    pub checkpoint_hints: Vec<u32>,
    pub output: RequestOutput,
    pub deadline: Instant,
    /// Set by the HTTP side when the client went away; checked before every step.
    pub cancel: Arc<AtomicBool>,
    pub events: UnboundedSender<Event>,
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
    cancel: Arc<AtomicBool>,
    events: UnboundedSender<Event>,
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
    capabilities: DeviceCapabilities,
    tracer: Tracer,
    thread: Option<JoinHandle<()>>,
}

impl EngineHandle {
    /// Start the engine thread and build the engine on it (it becomes the device thread); returns
    /// once the engine is built, or with the build's error.
    pub fn start<D, F>(build: F) -> Result<Self, String>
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
                    built_tx.send(Ok((engine.capabilities(), engine.tracer().clone()))).ok();
                    run(engine, inbox, &flag);
                }
                Err(e) => {
                    built_tx.send(Err(e)).ok();
                }
            })
            .map_err(|e| e.to_string())?;
        let (capabilities, tracer) =
            built_rx.recv().map_err(|_| "the engine thread panicked while building".to_string())??;
        Ok(Self { commands, healthy, capabilities, tracer, thread: Some(thread) })
    }

    /// Hand a request to the engine thread. `false`: the engine is gone.
    pub fn submit(&self, s: Submission) -> bool {
        self.commands.send(Command::Submit(Box::new(s))).is_ok()
    }

    /// What the engine's graph can do (sampling, logprobs).
    pub fn capabilities(&self) -> DeviceCapabilities {
        self.capabilities
    }

    /// The engine's tracer.
    pub fn tracer(&self) -> &Tracer {
        &self.tracer
    }

    /// False after the engine failed: every request since ends with an error.
    pub fn healthy(&self) -> bool {
        self.healthy.load(Ordering::Relaxed)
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
const DRAIN: usize = 256;

fn run<D: Device>(mut engine: Engine<D>, inbox: Receiver<Command>, healthy: &AtomicBool) {
    let mut live: HashMap<ReqId, Live> = HashMap::new();
    let mut now = 0u64;
    let fail_all = |live: &mut HashMap<ReqId, Live>, why: &str| {
        for (_, l) in live.drain() {
            l.events.send(Event::Error(why.to_owned())).ok();
        }
    };
    'serve: loop {
        // wait for work when idle; otherwise take what has arrived and step at once
        let mut taken = 0;
        while taken < DRAIN {
            let cmd = if engine.pending() == 0 && taken == 0 {
                match inbox.recv() {
                    Ok(c) => c,
                    Err(_) => break 'serve,
                }
            } else if engine.stalled_steps() > 0 && taken == 0 {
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
                    now += 1;
                    let req = NewRequest {
                        prompt: s.prompt,
                        max_new_tokens: s.max_new_tokens,
                        stop_tokens: s.stop_tokens,
                        priority: 0,
                        sampling: s.sampling,
                        trace_id: Some(s.trace_id),
                    };
                    match engine.submit_with_checkpoint_hints(req, s.checkpoint_hints, now) {
                        Ok(id) => {
                            let l = Live {
                                output: s.output,
                                deadline: s.deadline,
                                cancel: s.cancel,
                                events: s.events,
                                tokens: 0,
                                cached: 0,
                                stopped: false,
                                failed: None,
                            };
                            live.insert(id, l);
                        }
                        Err(e) => {
                            s.events.send(Event::Error(e.to_string())).ok();
                        }
                    }
                }
            }
        }

        // cancelled (the client went away) or out of time
        let at = Instant::now();
        let gone: Vec<ReqId> = live
            .iter()
            .filter(|(_, l)| l.cancel.load(Ordering::Relaxed) || at >= l.deadline)
            .map(|(&id, _)| id)
            .collect();
        for id in gone {
            let l = live.remove(&id).expect("listed");
            now += 1;
            if let Err(e) = engine.cancel(id, now) {
                healthy.store(false, Ordering::Relaxed);
                fail_all(&mut live, &e.to_string());
                break 'serve;
            }
            if !l.cancel.load(Ordering::Relaxed) {
                l.events.send(Event::Error("the request timed out".into())).ok();
            }
        }
        if engine.pending() == 0 {
            continue;
        }

        now += 1;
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
        let outputs = match engine.step_with(now, &mut hook) {
            Ok(o) => o,
            Err(e) => {
                healthy.store(false, Ordering::Relaxed);
                fail_all(&mut live, &format!("the engine failed: {e}"));
                break 'serve;
            }
        };
        for o in outputs {
            let l = live.get_mut(&o.req).expect("every engine request is live");
            l.tokens += o.token.is_some() as u32;
            if let Some(c) = o.cached_tokens {
                l.cached = c;
            }
            if let Some(why) = l.failed.take() {
                // the hook stopped the request: the engine has finished it
                let l = live.remove(&o.req).expect("present");
                l.events.send(Event::Error(why)).ok();
                continue;
            }
            if o.finish == Some(Finish::Error) {
                let l = live.remove(&o.req).expect("present");
                l.events.send(Event::Error("the model produced no valid token".into())).ok();
                continue;
            }
            let ends = o.finish.is_some() && !l.stopped;
            if ends {
                // EOS or length: the text still held back goes out too
                if let Err(e) = l.output.finish() {
                    let l = live.remove(&o.req).expect("present");
                    l.events.send(Event::Error(e.to_string())).ok();
                    continue;
                }
            }
            let delta = l.output.take(o.logprobs.as_ref());
            if !delta.is_empty() {
                l.events.send(Event::Delta(delta)).ok();
            }
            if let Some(finish) = o.finish {
                let l = live.remove(&o.req).expect("present");
                let done = Event::Done {
                    stopped: finish == Finish::Stop,
                    completion_tokens: l.tokens,
                    cached_tokens: l.cached,
                };
                l.events.send(done).ok();
            }
        }
        if engine.stalled_steps() >= 2 {
            // nothing pending can advance (requests are checked against the pools at admission,
            // so this is a bug): fail them rather than spin
            healthy.store(false, Ordering::Relaxed);
            fail_all(&mut live, "no request can be scheduled within the cache");
            break 'serve;
        }
    }
    fail_all(&mut live, "the server is shutting down");
}
