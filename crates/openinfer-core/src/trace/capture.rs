//! [`Capture`]: one armed capture of an engine's tracer.
//!
//! ```text
//! start ──► Armed ──(window opens)──► Open ──(window closes, or close())──► Closed
//!   │                                                                         ▲
//!   └──────────────────────────────── close() ───────────────────────────────┘
//! ```
//!
//! The writer thread (`oi-trace-writer`) owns the window: it alone turns the tracer's categories
//! on and off, drains the rings into the file and finishes it.
//! - Seconds windows open and close on time by themselves: the writer sleeps until the next
//!   deadline or its 10 ms drain tick, whichever is first. They are exact whether the engine is
//!   busy in a long step, idle, or not stepped at all (a synchronous engine nobody steps).
//! - Steps windows: only the engine sees device steps. It counts them, asks the writer to open
//!   and waits until the categories are on (so the next step is recorded), and asks it to close
//!   after the last recorded step, waiting until the file is complete.
//! - `close` (disarming, dropping) asks the writer to close now and joins it.
//! - Opening stores the tracer's current time as the window start, then sets the tracer's mask to
//!   the spec's categories. Closing sets the mask to zero, reads the window end, drains the rings a
//!   last time, writes the status event and closes the file.
//! - The writer drains the tracer every 10 ms and writes each record whose `ts` is at or after the
//!   window start (older records are left over from before the window or from an earlier capture
//!   of the same tracer, and are discarded). Before the window opens it discards everything.
//! - `dropped` in the result is how many records the tracer's rings dropped between `start` and
//!   the end of closing ([`openinfer_api::trace::Tracer::dropped`] difference).
//! - A write error stops writing (the writer keeps draining and discarding until the window
//!   closes) and becomes the result's error. When the capture closes, one line on stderr says
//!   where the file is and what it holds, or why it is incomplete.

use std::fs::File;
use std::io::{self, BufWriter};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender, SyncSender};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use openinfer_api::trace::Tracer;

use super::json::JsonWriter;
use super::{CaptureSpec, TraceError, Window};

/// How often the writer drains the rings.
const TICK: Duration = Duration::from_millis(10);

/// Numbered by the engine from 1.
pub type CaptureId = u64;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum CaptureState {
    /// Waiting for the window to open.
    Armed,
    Open,
    Closed,
}

/// What a closed capture wrote.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CaptureResult {
    /// Events written (excluding metadata and the status event).
    pub events: u64,
    /// Records the tracer dropped because a thread's ring was full.
    pub dropped: u64,
    /// Events skipped to stay within `max_bytes`.
    pub truncated: u64,
    /// Size of the file.
    pub bytes: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CaptureStatus {
    pub id: CaptureId,
    pub state: CaptureState,
    pub path: PathBuf,
    /// Once closed: what was written, or why writing failed.
    pub result: Option<Result<CaptureResult, String>>,
}

/// What the engine thread asks of the writer.
enum Command {
    /// Turn the categories on, then acknowledge.
    Open(SyncSender<()>),
    Close,
}

/// Written by the writer thread, read by the engine thread.
struct Shared {
    state: AtomicU8,
    /// Set before `state` becomes Closed.
    result: Mutex<Option<Result<CaptureResult, String>>>,
}

impl Shared {
    fn state(&self) -> CaptureState {
        match self.state.load(Ordering::Acquire) {
            0 => CaptureState::Armed,
            1 => CaptureState::Open,
            _ => CaptureState::Closed,
        }
    }

    fn set_state(&self, state: CaptureState) {
        self.state.store(state as u8, Ordering::Release);
    }
}

pub struct Capture {
    id: CaptureId,
    path: PathBuf,
    /// Steps windows: steps still to skip and to record.
    steps: Option<(u64, u64)>,
    shared: Arc<Shared>,
    commands: Sender<Command>,
    writer: Option<JoinHandle<()>>,
}

impl Capture {
    /// Validate `spec`, create the file and start the writer; open at once if the window skips
    /// nothing (`Steps { skip: 0, .. }`, `Seconds { delay: 0, .. }`). `at` is the arming time
    /// (seconds windows count from it). GPU detail is the engine's business, not checked here.
    pub fn start(id: CaptureId, tracer: &Tracer, spec: &CaptureSpec, at: Instant) -> Result<Self, TraceError> {
        let mask = spec.validated_mask().map_err(TraceError::Spec)?;
        let (steps, seconds) = match spec.window {
            Window::Steps { skip, count } => (Some((skip, count)), None),
            Window::Seconds { delay, duration } => {
                let open = at
                    .checked_add(delay)
                    .ok_or_else(|| TraceError::Spec("seconds delay exceeds the clock range".into()))?;
                let close = open
                    .checked_add(duration)
                    .ok_or_else(|| TraceError::Spec("seconds duration exceeds the clock range".into()))?;
                (None, Some((open, close)))
            }
        };
        let output_error =
            |e: io::Error| TraceError::Io { path: spec.path.display().to_string(), message: e.to_string() };
        let file = File::create(&spec.path).map_err(output_error)?;
        let json = JsonWriter::new(BufWriter::new(file), spec.max_bytes).map_err(output_error)?;
        let shared = Arc::new(Shared { state: AtomicU8::new(CaptureState::Armed as u8), result: Mutex::new(None) });
        let writer = Writer {
            tracer: tracer.clone(),
            mask,
            seconds,
            path: spec.path.clone(),
            shared: shared.clone(),
            json: Some(json),
            written: Ok(()),
            window_start: None,
            dropped_at_start: tracer.dropped(),
        };
        let (commands, inbox) = mpsc::channel();
        let writer = thread::Builder::new()
            .name("oi-trace-writer".into())
            .spawn(move || writer.run(&inbox))
            .map_err(|e| TraceError::Unavailable(format!("could not start the trace writer: {e}")))?;
        let mut capture = Self { id, path: spec.path.clone(), steps, shared, commands, writer: Some(writer) };
        // a window that skips nothing is open when start returns, so the caller's next events are in
        let opens_now = steps.is_some_and(|(skip, _)| skip == 0) || seconds.is_some_and(|(open, _)| open <= at);
        if opens_now {
            capture.open();
        }
        Ok(capture)
    }

    pub fn id(&self) -> CaptureId {
        self.id
    }

    pub fn state(&self) -> CaptureState {
        self.shared.state()
    }

    /// A device step returned. Steps windows count it: after `skip` steps the window opens, after
    /// `count` more it closes (closing writes the file). Seconds windows ignore it.
    pub fn after_device_step(&mut self) {
        let Some((skip, count)) = &mut self.steps else { return };
        match self.shared.state() {
            CaptureState::Armed => {
                *skip -= 1;
                if *skip == 0 {
                    self.open();
                }
            }
            CaptureState::Open => {
                *count -= 1;
                if *count == 0 {
                    self.close();
                }
            }
            CaptureState::Closed => {}
        }
    }

    /// Have the writer open the window and wait until it did: the engine's next step is in it.
    fn open(&mut self) {
        let (ack, acked) = mpsc::sync_channel(0);
        // a writer that is gone (it panicked) has nothing to open; close reports it
        if self.commands.send(Command::Open(ack)).is_ok() {
            let _ = acked.recv();
        }
    }

    /// Close now unless closed: categories off, last drain, status event, file closed, writer
    /// joined.
    pub fn close(&mut self) {
        let Some(writer) = self.writer.take() else { return };
        let _ = self.commands.send(Command::Close);
        if writer.join().is_err() {
            *self.shared.result.lock().unwrap_or_else(|e| e.into_inner()) = Some(Err("trace writer panicked".into()));
            self.shared.set_state(CaptureState::Closed);
        }
    }

    pub fn status(&self) -> CaptureStatus {
        CaptureStatus {
            id: self.id,
            state: self.shared.state(),
            path: self.path.clone(),
            result: self.shared.result.lock().unwrap_or_else(|e| e.into_inner()).clone(),
        }
    }
}

impl Drop for Capture {
    fn drop(&mut self) {
        self.close();
    }
}

/// The writer thread's state.
struct Writer {
    tracer: Tracer,
    mask: u64,
    /// Seconds windows: when to open and when to close.
    seconds: Option<(Instant, Instant)>,
    path: PathBuf,
    shared: Arc<Shared>,
    /// Taken by `finish`.
    json: Option<JsonWriter<BufWriter<File>>>,
    /// The first write error: writing stops there.
    written: io::Result<()>,
    /// Tracer time when the window opened.
    window_start: Option<u64>,
    dropped_at_start: u64,
}

impl Writer {
    fn run(mut self, inbox: &Receiver<Command>) {
        let result = self.serve(inbox).map_err(|e| e.to_string());
        match &result {
            Ok(r) => eprintln!(
                "openinfer: trace {}: {} events, {} dropped (full buffers), {} over max_bytes",
                self.path.display(),
                r.events,
                r.dropped,
                r.truncated
            ),
            Err(e) => eprintln!("openinfer: trace {} is incomplete: {e}", self.path.display()),
        }
        *self.shared.result.lock().unwrap_or_else(|e| e.into_inner()) = Some(result);
        self.shared.set_state(CaptureState::Closed);
    }

    fn serve(&mut self, inbox: &Receiver<Command>) -> io::Result<CaptureResult> {
        loop {
            let deadline = match (self.seconds, self.window_start) {
                (Some((open, _)), None) => Some(open),
                (Some((_, close)), Some(_)) => Some(close),
                (None, _) => None,
            };
            let wait = deadline.map_or(TICK, |d| d.saturating_duration_since(Instant::now()).min(TICK));
            match inbox.recv_timeout(wait) {
                Ok(Command::Open(ack)) => {
                    self.open();
                    let _ = ack.send(());
                }
                // a dropped capture closes too
                Ok(Command::Close) | Err(RecvTimeoutError::Disconnected) => return self.finish(),
                Err(RecvTimeoutError::Timeout) => {}
            }
            if let Some((open, close)) = self.seconds {
                let now = Instant::now();
                if self.window_start.is_none() && now >= open {
                    self.open();
                }
                if now >= close {
                    return self.finish();
                }
            }
            self.drain();
        }
    }

    fn open(&mut self) {
        // The window start is read before the categories turn on, and set_mask is a release store
        // that emitters pair with an acquire fence: a record emitted under the new mask therefore
        // has a timestamp at or after the start and passes the filter in `drain` (the full
        // argument is on Tracer::set_mask).
        let start = self.tracer.now();
        self.window_start = Some(start);
        if let Some(json) = self.json.as_mut() {
            json.open(start);
        }
        self.tracer.set_mask(self.mask);
        self.shared.set_state(CaptureState::Open);
    }

    /// Write the drained records of the open window; discard everything else.
    fn drain(&mut self) {
        let Self { tracer, json, written, window_start, .. } = self;
        let json = json.as_mut().expect("drained before finishing");
        tracer.drain(|thread, record| {
            if window_start.is_some_and(|start| record.ts >= start) && written.is_ok() {
                *written = json.record(tracer, thread, record);
            }
        });
    }

    fn finish(&mut self) -> io::Result<CaptureResult> {
        // The window ends when its categories turn off: turn them off first, then read the
        // clock, so no thread that checks its category from now on records past `end`. A thread
        // that passed its check just before (or a span entered before and dropped after) can still
        // emit after `end`: its record is written if the last drain finds it and lost if it is
        // pushed after that drain. That is the inherent fuzziness of a window boundary for
        // emitters that do not stop together with the writer.
        self.tracer.set_mask(0);
        let end = self.tracer.now();
        self.drain();
        std::mem::replace(&mut self.written, Ok(()))?;
        let dropped = self.tracer.dropped() - self.dropped_at_start;
        // closing before opening writes an empty window at the close time
        let start = self.window_start.unwrap_or(end);
        let json = self.json.take().expect("finished once");
        let (_, counts) = json.finish(start, end, dropped)?;
        Ok(CaptureResult { events: counts.events, dropped, truncated: counts.truncated, bytes: counts.bytes })
    }
}
