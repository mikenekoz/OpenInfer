//! The capture file: Chrome trace JSON (Trace Event Format), written as records arrive, kept
//! within a byte budget and laid out for Perfetto (docs/design.md 7.8).
//!
//! ```text
//! {"traceEvents":[
//! {"ph":"M","pid":1,"tid":0,"name":"process_name","args":{"name":"openinfer"}},
//! ...one event per line, lines separated by ",\n"...
//! {"ph":"M","pid":1,"tid":0,"name":"trace.status","args":{...}}
//! ]}
//! ```
//!
//! Times: `ts` and `dur` are microseconds since the window opened ([`JsonWriter::open`]), written
//! as integer microseconds, a dot and exactly three digits of nanoseconds, e.g. `1234.005`.
//!
//! Processes, each named (`process_name`) and ordered (`process_sort_index` = pid) by two
//! metadata events written before its first event:
//! - pid 1 `openinfer`: the engine thread (the thread named [`ENGINE_THREAD`]) and every named
//!   track ([`Track::Named`], such as `gpu stream 0`), each a pseudo-thread;
//! - pid 2 `openinfer · server`: every other thread;
//! - pid 3 `openinfer · requests`: one async track per request;
//! - pid 4 `openinfer · counters`: the counters.
//!
//! Threads and named tracks have file-local tids: 1 for the engine thread, then 2, 3, ... in the
//! order they first appear. Each is named (`thread_name`: the thread's name, or the named track's
//! tag) and ordered (`thread_sort_index` = tid) by two metadata events written before its first
//! event, e.g. `{"ph":"M","pid":1,"tid":2,"name":"thread_name","args":{"name":"gpu stream 0"}}`.
//!
//! Events:
//! - On a thread or named track: [`SiteKind::Span`] as
//!   `{"ph":"X","cat":C,"name":N,"pid":P,"tid":T,"ts":..,"dur":..,"args":{..}}`;
//!   [`SiteKind::Instant`] as `{"ph":"i","s":"t",...}` (no `dur`); Begin and End as `"ph":"B"`
//!   and `"ph":"E"`.
//! - On [`Track::Request`]: the request's async track. Begin is `"ph":"b"`, End `"e"`, Instant
//!   `"n"`, and a Span a `b` at `ts` plus an `e` at `ts + dur`; each with `"cat":"request"`
//!   (whatever the site's category, so one request is one track), `"id2":{"local":"0x<hex id>"}`,
//!   `"pid":3` and no `tid`. Perfetto names an async track after its earliest event, so before an
//!   event earlier than every event of its request written so far (the request's first, or an
//!   earlier one drained later from another thread) comes a marker
//!   `{"ph":"n","cat":"request","id2":{..},"name":"request #<decimal id>","pid":3,"ts":<same>}`
//!   without args. Readers skip markers.
//! - [`SiteKind::Counter`]: `{"ph":"C","name":N,"pid":4,"ts":..,"args":{series: value, ..}}`, `N`
//!   the site name, `"<site name> <tag>"` on a named track and `"<site name> request #<id>"` on a
//!   request's track. A series that was zero in every
//!   sample of that counter so far is left out (unless all would be: then the first series is
//!   written), so a missing series reads as 0.
//! - The CPU → GPU flow of a step: writing a `gpu.h2d` span whose `step` matches one of the last
//!   [`FLOW_SUBMITS`] `exec.submit` spans also writes
//!   `{"ph":"s","cat":"flow","name":"launch","id":STEP,"pid":P,"tid":T,"ts":<middle of the
//!   submit>}` and `{"ph":"f","bp":"e","cat":"flow","name":"launch","id":STEP,"pid":P,"tid":T,
//!   "ts":<middle of the copy>}`, each on its span's track. Readers skip flows.
//! - `"args"` is omitted when a site has no arguments. Values: U64 / I64 as JSON integers, F64 as
//!   a JSON number (`null` if not finite), Bool, Tag as the tag's string (`null` if unknown).
//!   Every string is JSON-escaped.
//!
//! The status, last, is metadata with no track: `{"ph":"M","pid":1,"tid":0,"name":"trace.status",
//! "args":{"events":E,"dropped":D,"truncated":T,"window_start":0.000,"window_end":END}}`.
//!
//! Budget: the file never exceeds `max_bytes`. [`RESERVE`] bytes stay free for the status and the
//! closing `]}`. The first event (with its separator) that does not fit in the rest ends the
//! writing: it and every later event are counted as truncated (metadata, markers and flows too),
//! so a truncated file is a clean prefix of the capture, never a capture with holes. Nothing is
//! buffered across calls except what the underlying writer buffers.

use std::collections::{HashMap, VecDeque};
use std::fmt;
use std::io::{self, Write};

use openinfer_api::trace::{Arg, Record, SiteKind, Tag, ThreadInfo, Tracer, Track, ENGINE_THREAD};
use serde::ser::{SerializeMap, Serializer};

/// Bytes kept for the status event and the closing brackets.
pub const RESERVE: u64 = 512;

/// `exec.submit` spans remembered for their flow (steps can be in flight two at a time).
pub const FLOW_SUBMITS: usize = 8;

const ENGINE_PID: u8 = 1;
const SERVER_PID: u8 = 2;
const REQUESTS_PID: u8 = 3;
const COUNTERS_PID: u8 = 4;
const PROCESSES: [&str; 4] = ["openinfer", "openinfer · server", "openinfer · requests", "openinfer · counters"];

/// What the status event reports, and what [`super::CaptureResult`] is built from.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Counts {
    /// Events written, excluding metadata (`"ph":"M"`) and the status event.
    pub events: u64,
    /// Events skipped because they did not fit in the budget.
    pub truncated: u64,
    /// Bytes written so far.
    pub bytes: u64,
}

/// A thread (by its ring's tid) or a named track (by its tag).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Key {
    Thread(u32),
    Named(u32),
}

pub struct JsonWriter<W: Write> {
    out: W,
    max_bytes: u64,
    counts: Counts,
    /// A line was written: the next one needs a separator.
    started: bool,
    /// An event did not fit: nothing more is written.
    full: bool,
    /// The window's start on the tracer's clock: every time is written relative to it.
    base: u64,
    /// Processes whose metadata was written, by pid - 1.
    processes: [bool; 4],
    /// The pid and file tid of each thread and named track seen.
    tracks: HashMap<Key, (u8, u32)>,
    engine_tid_taken: bool,
    next_tid: u32,
    /// The earliest time written for each request, to place its track-naming marker.
    requests: HashMap<u64, u64>,
    /// The series of each counter (site address, track) that have been nonzero, as bits.
    counters: HashMap<(usize, u64), u8>,
    /// The last `exec.submit` spans: step, middle (tracer ns), and pid and file tid.
    submits: VecDeque<(u64, u64, u8, u32)>,
}

struct Micros(u128);

impl fmt::Display for Micros {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}.{:03}", self.0 / 1000, self.0 % 1000)
    }
}

impl<W: Write> JsonWriter<W> {
    /// Write `{"traceEvents":[`. `max_bytes` was validated (at least [`super::MIN_MAX_BYTES`]).
    pub fn new(mut out: W, max_bytes: u64) -> io::Result<Self> {
        const HEADER: &str = "{\"traceEvents\":[";
        out.write_all(HEADER.as_bytes())?;
        Ok(Self {
            out,
            max_bytes,
            counts: Counts { bytes: HEADER.len() as u64, ..Counts::default() },
            started: false,
            full: false,
            base: 0,
            processes: [false; 4],
            tracks: HashMap::new(),
            engine_tid_taken: false,
            next_tid: 2,
            requests: HashMap::new(),
            counters: HashMap::new(),
            submits: VecDeque::new(),
        })
    }

    /// The window opened at `start_ns` on the tracer's clock; records are at or after it.
    pub fn open(&mut self, start_ns: u64) {
        self.base = start_ns;
    }

    fn time(&self, ns: u64) -> Micros {
        Micros(u128::from(ns.saturating_sub(self.base)))
    }

    fn separator(&self) -> &'static str {
        if self.started {
            ",\n"
        } else {
            "\n"
        }
    }

    /// Write one event line; returns whether it was written (false once the budget is spent).
    fn event(&mut self, line: &[u8], metadata: bool) -> io::Result<bool> {
        let sep = self.separator();
        let bytes = (sep.len() + line.len()) as u64;
        self.full = self.full || bytes > self.max_bytes - RESERVE - self.counts.bytes;
        if self.full {
            self.counts.truncated += 1;
            return Ok(false);
        }
        self.out.write_all(sep.as_bytes())?;
        self.out.write_all(line)?;
        self.started = true;
        self.counts.bytes += bytes;
        self.counts.events += u64::from(!metadata);
        Ok(true)
    }

    fn metadata(&mut self, pid: u8, tid: u32, name: &str, args: &str) -> io::Result<()> {
        let line = format!(r#"{{"ph":"M","pid":{pid},"tid":{tid},"name":"{name}","args":{{{args}}}}}"#);
        self.event(line.as_bytes(), true).map(drop)
    }

    /// The process's name and order, before its first event.
    fn process(&mut self, pid: u8) -> io::Result<()> {
        let i = usize::from(pid - 1);
        if !self.processes[i] {
            self.processes[i] = true;
            let name = serde_json::to_string(PROCESSES[i])?;
            self.metadata(pid, 0, "process_name", &format!(r#""name":{name}"#))?;
            self.metadata(pid, 0, "process_sort_index", &format!(r#""sort_index":{pid}"#))?;
        }
        Ok(())
    }

    /// The pid and file tid of a thread or named track, named on first use.
    fn track(&mut self, tracer: &Tracer, thread: &ThreadInfo, track: Track) -> io::Result<(u8, u32)> {
        let key = match track {
            Track::Named(tag) => Key::Named(tag.0),
            _ => Key::Thread(thread.tid),
        };
        if let Some(&found) = self.tracks.get(&key) {
            return Ok(found);
        }
        let engine = matches!(key, Key::Thread(_)) && thread.name == ENGINE_THREAD;
        let (name, pid) = match track {
            Track::Named(tag) => (tag_name(tracer, tag)?, ENGINE_PID),
            _ if engine => (thread.name.clone(), ENGINE_PID),
            _ => (thread.name.clone(), SERVER_PID),
        };
        let tid = if engine && !self.engine_tid_taken {
            self.engine_tid_taken = true;
            1
        } else {
            self.next_tid += 1;
            self.next_tid - 1
        };
        self.tracks.insert(key, (pid, tid));
        self.process(pid)?;
        let name = serde_json::to_string(&name)?;
        self.metadata(pid, tid, "thread_name", &format!(r#""name":{name}"#))?;
        self.metadata(pid, tid, "thread_sort_index", &format!(r#""sort_index":{tid}"#))?;
        Ok((pid, tid))
    }

    /// Write one record, with the metadata, marker or flow it needs first. `tracer` resolves tags.
    pub fn record(&mut self, tracer: &Tracer, thread: &ThreadInfo, record: &Record) -> io::Result<()> {
        let site = record.site;
        let track = record.track();
        if site.kind == SiteKind::Counter {
            return self.counter(tracer, record, track);
        }
        if let Track::Request(id) = track {
            return self.request(tracer, record, id);
        }
        let (pid, tid) = self.track(tracer, thread, track)?;
        let phase = match site.kind {
            SiteKind::Span => "X",
            SiteKind::Instant => "i",
            SiteKind::Begin => "B",
            SiteKind::End => "E",
            SiteKind::Counter => unreachable!("handled above"),
        };
        let mut line = Vec::with_capacity(160);
        write!(line, r#"{{"ph":"{phase}""#)?;
        if phase == "i" {
            line.extend_from_slice(br#","s":"t""#);
        }
        line.extend_from_slice(br#","cat":"#);
        serde_json::to_writer(&mut line, site.category.name())?;
        line.extend_from_slice(br#","name":"#);
        serde_json::to_writer(&mut line, site.name)?;
        write!(line, r#","pid":{pid},"tid":{tid},"ts":{}"#, self.time(record.ts))?;
        if phase == "X" {
            write!(line, r#","dur":{}"#, Micros(record.dur.into()))?;
        }
        write_args(&mut line, tracer, record, None)?;
        line.push(b'}');
        if self.event(&line, false)? && site.kind == SiteKind::Span {
            self.flow(record, pid, tid)?;
        }
        Ok(())
    }

    /// Remember a submit; join a copy to its submit (each end on its own track).
    fn flow(&mut self, record: &Record, pid: u8, tid: u32) -> io::Result<()> {
        let step = record.args().find_map(|(k, v)| match (k, v) {
            ("step", Arg::U64(step)) => Some(step),
            _ => None,
        });
        let Some(step) = step else { return Ok(()) };
        let middle = record.ts + record.dur / 2;
        match record.site.name {
            "exec.submit" => {
                if self.submits.len() == FLOW_SUBMITS {
                    self.submits.pop_front();
                }
                self.submits.push_back((step, middle, pid, tid));
            }
            "gpu.h2d" => {
                if let Some(i) = self.submits.iter().position(|&(s, ..)| s == step) {
                    let (_, from, from_pid, from_tid) = self.submits.remove(i).expect("found");
                    let start = format!(
                        r#"{{"ph":"s","cat":"flow","name":"launch","id":{step},"pid":{from_pid},"tid":{from_tid},"ts":{}}}"#,
                        self.time(from)
                    );
                    let end = format!(
                        r#"{{"ph":"f","bp":"e","cat":"flow","name":"launch","id":{step},"pid":{pid},"tid":{tid},"ts":{}}}"#,
                        self.time(middle)
                    );
                    if self.event(start.as_bytes(), false)? {
                        self.event(end.as_bytes(), false)?;
                    }
                }
            }
            _ => {}
        }
        Ok(())
    }

    /// An event of a request's async track (a span is a begin and an end).
    fn request(&mut self, tracer: &Tracer, record: &Record, id: u64) -> io::Result<()> {
        self.process(REQUESTS_PID)?;
        if self.requests.get(&id).is_none_or(|&t| record.ts < t) {
            self.requests.insert(id, record.ts);
            let marker = format!(
                r#"{{"ph":"n","cat":"request","id2":{{"local":"0x{id:x}"}},"name":"request #{id}","pid":3,"ts":{}}}"#,
                self.time(record.ts)
            );
            if !self.event(marker.as_bytes(), false)? {
                return Ok(());
            }
        }
        let line = |phase: &str, ns: u64| -> io::Result<Vec<u8>> {
            let mut line = Vec::with_capacity(160);
            write!(line, r#"{{"ph":"{phase}","cat":"request","id2":{{"local":"0x{id:x}"}},"name":"#)?;
            serde_json::to_writer(&mut line, record.site.name)?;
            write!(line, r#","pid":3,"ts":{}"#, self.time(ns))?;
            write_args(&mut line, tracer, record, None)?;
            line.push(b'}');
            Ok(line)
        };
        match record.site.kind {
            SiteKind::Span => {
                let (begin, end) = (line("b", record.ts)?, line("e", record.ts + record.dur)?);
                if self.event(&begin, false)? {
                    self.event(&end, false)?;
                }
            }
            kind => {
                let phase = match kind {
                    SiteKind::End => "e",
                    SiteKind::Instant => "n",
                    SiteKind::Begin => "b",
                    SiteKind::Span | SiteKind::Counter => unreachable!("handled above"),
                };
                let event = line(phase, record.ts)?;
                self.event(&event, false)?;
            }
        }
        Ok(())
    }

    /// A counter sample, leaving out the series that were always zero so far.
    fn counter(&mut self, tracer: &Tracer, record: &Record, track: Track) -> io::Result<()> {
        self.process(COUNTERS_PID)?;
        let site = record.site;
        let (key, name) = match track {
            Track::Thread => ((std::ptr::from_ref(site) as usize, u64::MAX), site.name.to_owned()),
            Track::Named(tag) => (
                (std::ptr::from_ref(site) as usize, u64::from(tag.0)),
                format!("{} {}", site.name, tag_name(tracer, tag)?),
            ),
            Track::Request(id) => (
                (std::ptr::from_ref(site) as usize, u64::from(u32::MAX) + 1 + id),
                format!("{} request #{id}", site.name),
            ),
        };
        let seen = self.counters.entry(key).or_insert(0);
        for (i, (_, value)) in record.args().enumerate() {
            let nonzero = match value {
                Arg::U64(v) => v != 0,
                Arg::I64(v) => v != 0,
                Arg::F64(v) => v != 0.0,
                Arg::Bool(v) => v,
                Arg::Tag(_) => true,
            };
            *seen |= u8::from(nonzero) << i;
        }
        let mask = if *seen == 0 { 1 } else { *seen };
        let mut line = Vec::with_capacity(128);
        line.extend_from_slice(br#"{"ph":"C","name":"#);
        serde_json::to_writer(&mut line, &name)?;
        write!(line, r#","pid":4,"ts":{}"#, self.time(record.ts))?;
        write_args(&mut line, tracer, record, Some(mask))?;
        line.push(b'}');
        self.event(&line, false).map(drop)
    }

    pub fn counts(&self) -> Counts {
        self.counts
    }

    /// Write the status event and close the array; returns the writer and the final counts
    /// (`bytes` includes the status event and the closing). `window_start_ns` is the time given
    /// to [`Self::open`] (the end, for a window that never opened); `dropped` as given.
    pub fn finish(mut self, window_start_ns: u64, window_end_ns: u64, dropped: u64) -> io::Result<(W, Counts)> {
        let end = Micros(window_end_ns.saturating_sub(window_start_ns).into());
        let Counts { events, truncated, .. } = self.counts();
        let footer = format!(
            concat!(
                "{sep}",
                r#"{{"ph":"M","pid":1,"tid":0,"name":"trace.status","args":{{"events":{events},"#,
                r#""dropped":{dropped},"truncated":{truncated},"window_start":0.000,"window_end":{end}}}}}"#,
                "\n]}}\n"
            ),
            sep = self.separator(),
            end = end,
            events = events,
            dropped = dropped,
            truncated = truncated,
        );
        self.out.write_all(footer.as_bytes())?;
        self.out.flush()?;
        self.counts.bytes += footer.len() as u64;
        Ok((self.out, self.counts))
    }
}

fn tag_name(tracer: &Tracer, tag: Tag) -> io::Result<String> {
    tracer
        .tag_name(tag)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, format!("unknown named track tag {}", tag.0)))
}

/// `,"args":{..}` with the record's arguments (only those whose bit is in `mask`, if given);
/// nothing when the site has none.
fn write_args(line: &mut Vec<u8>, tracer: &Tracer, record: &Record, mask: Option<u8>) -> io::Result<()> {
    if record.site.args.is_empty() {
        return Ok(());
    }
    line.extend_from_slice(br#","args":"#);
    let mut serializer = serde_json::Serializer::new(&mut *line);
    let mut args = serializer.serialize_map(None)?;
    for (i, (key, value)) in record.args().enumerate() {
        if mask.is_some_and(|m| m & (1 << i) == 0) {
            continue;
        }
        match value {
            Arg::U64(v) => args.serialize_entry(key, &v)?,
            Arg::I64(v) => args.serialize_entry(key, &v)?,
            Arg::F64(v) => args.serialize_entry(key, &v)?,
            Arg::Bool(v) => args.serialize_entry(key, &v)?,
            Arg::Tag(tag) => args.serialize_entry(key, &tracer.tag_name(tag))?,
        }
    }
    args.end()?;
    Ok(())
}
