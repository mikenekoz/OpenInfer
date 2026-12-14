//! The capture file: Chrome trace JSON (Trace Event Format), written as records arrive and kept
//! within a byte budget.
//!
//! ```text
//! {"traceEvents":[
//! {"ph":"M","pid":1,"tid":0,"name":"process_name","args":{"name":"openinfer"}},
//! ...one event per line, lines separated by ",\n"...
//! {"ph":"i","s":"g","name":"trace.status","pid":1,"tid":0,"ts":...,"args":{...}}
//! ]}
//! ```
//!
//! Events (all with `"pid":1`; `ts` and `dur` are microseconds since the tracer's origin, written
//! as integer microseconds, a dot and exactly three digits of nanoseconds, e.g. `1234.005`):
//! - Thread names, the first time a thread's record is written:
//!   `{"ph":"M","pid":1,"tid":T,"name":"thread_name","args":{"name":"oi-engine"}}` (`T` is the
//!   ring's [`ThreadInfo::tid`]). A [`Track::Named`] track is a pseudo-thread with
//!   `tid = 1000000 + tag` named after the tag, announced the same way on first use.
//! - [`SiteKind::Span`] on the thread or a named track:
//!   `{"ph":"X","cat":C,"name":N,"pid":1,"tid":T,"ts":..,"dur":..,"args":{..}}`.
//! - [`SiteKind::Instant`] on the thread or a named track: `{"ph":"i","s":"t","cat":C,...}`.
//! - Events on [`Track::Request`] go to that request's async track: `"cat":"request"` for every
//!   site (so one request is one track whatever category emitted it) and `"id":"0x<hex id>"`;
//!   Begin is `"ph":"b"`, End `"ph":"e"`, Instant `"ph":"n"`, and a Span is a `b` at `ts` plus an
//!   `e` at `ts + dur`. They carry `"tid"` of the emitting thread.
//! - [`SiteKind::Counter`]: `{"ph":"C","name":N,"pid":1,"ts":..,"args":{series: value, ..}}`;
//!   on a named track the name is `"<site name> <tag name>"`, otherwise the site name.
//! - `"args"` is omitted when a site has no arguments. Values: U64 / I64 as JSON integers, F64 as
//!   a JSON number (`null` if not finite), Bool, Tag as the tag's string (`null` if unknown).
//!   Every string is JSON-escaped.
//!
//! Budget: the file never exceeds `max_bytes`. [`RESERVE`] bytes stay free for the status event
//! and the closing `]}`; an event (with its separator) that does not fit in the rest is skipped and
//! counted as truncated (metadata events too). Nothing is buffered across calls except what the
//! underlying writer buffers.

use std::borrow::Cow;
use std::collections::HashSet;
use std::fmt;
use std::io::{self, Write};

use openinfer_api::trace::{Arg, Record, SiteKind, ThreadInfo, Tracer, Track};
use serde::ser::{SerializeMap, Serializer};

/// Bytes kept for the status event and the closing brackets.
pub const RESERVE: u64 = 512;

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

pub struct JsonWriter<W: Write> {
    out: W,
    max_bytes: u64,
    counts: Counts,
    /// Each track needs at most one metadata event.
    named: HashSet<u64>,
}

struct Micros(u128);

impl fmt::Display for Micros {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}.{:03}", self.0 / 1000, self.0 % 1000)
    }
}

impl<W: Write> JsonWriter<W> {
    /// Write `{"traceEvents":[` and the process name. `max_bytes` was validated (at least
    /// [`super::MIN_MAX_BYTES`]).
    pub fn new(mut out: W, max_bytes: u64) -> io::Result<Self> {
        const HEADER: &str = concat!(
            "{\"traceEvents\":[\n",
            r#"{"ph":"M","pid":1,"tid":0,"name":"process_name","args":{"name":"openinfer"}}"#
        );
        out.write_all(HEADER.as_bytes())?;
        Ok(Self {
            out,
            max_bytes,
            counts: Counts { bytes: HEADER.len() as u64, ..Counts::default() },
            named: HashSet::new(),
        })
    }

    fn event(&mut self, line: &[u8], metadata: bool) -> io::Result<()> {
        let bytes = 2 + line.len() as u64;
        if bytes > self.max_bytes - RESERVE - self.counts.bytes {
            self.counts.truncated += 1;
        } else {
            self.out.write_all(b",\n")?;
            self.out.write_all(line)?;
            self.counts.bytes += bytes;
            self.counts.events += u64::from(!metadata);
        }
        Ok(())
    }

    fn announce(&mut self, tid: u64, name: &str) -> io::Result<()> {
        if self.named.insert(tid) {
            let mut line = Vec::new();
            write!(line, r#"{{"ph":"M","pid":1,"tid":{tid},"name":"thread_name","args":{{"name":"#)?;
            serde_json::to_writer(&mut line, name)?;
            line.extend_from_slice(b"}}");
            self.event(&line, true)?;
        }
        Ok(())
    }

    /// Write one record (and the thread or track name it needs first). `tracer` resolves tags.
    pub fn record(&mut self, tracer: &Tracer, thread: &ThreadInfo, record: &Record) -> io::Result<()> {
        let track = record.track();
        let (tid, track_name) = match track {
            Track::Named(tag) => {
                let name = tracer.tag_name(tag).ok_or_else(|| {
                    io::Error::new(io::ErrorKind::InvalidData, format!("unknown named track tag {}", tag.0))
                })?;
                (1_000_000 + u64::from(tag.0), Cow::Owned(name))
            }
            _ => (u64::from(thread.tid), Cow::Borrowed(thread.name.as_str())),
        };
        let site = record.site;
        // Counters off request tracks are process-wide series written without a tid: naming a
        // thread for them would add a track that no event uses.
        if site.kind != SiteKind::Counter || matches!(track, Track::Request(_)) {
            self.announce(tid, &track_name)?;
        }
        let name = match (site.kind, track) {
            (SiteKind::Counter, Track::Named(_)) => Cow::Owned(format!("{} {track_name}", site.name)),
            _ => Cow::Borrowed(site.name),
        };
        let mut emit = |phase, ns| self.record_event(tracer, record, tid, &name, phase, Micros(ns));
        let start = u128::from(record.ts);
        let phase = match (site.kind, track) {
            (SiteKind::Span, Track::Request(_)) => {
                emit("b", start)?;
                return emit("e", start + u128::from(record.dur));
            }
            (SiteKind::Instant, Track::Request(_)) => "n",
            (SiteKind::Begin, Track::Request(_)) => "b",
            (SiteKind::End, Track::Request(_)) => "e",
            (SiteKind::Span, _) => "X",
            (SiteKind::Instant, _) => "i",
            (SiteKind::Counter, _) => "C",
            (SiteKind::Begin, _) => "B",
            (SiteKind::End, _) => "E",
        };
        emit(phase, start)
    }

    fn record_event(
        &mut self,
        tracer: &Tracer,
        record: &Record,
        tid: u64,
        name: &str,
        phase: &str,
        ts: Micros,
    ) -> io::Result<()> {
        let mut line = Vec::with_capacity(128);
        write!(line, r#"{{"ph":"{phase}""#)?;
        if phase == "i" {
            line.extend_from_slice(br#","s":"t""#);
        }
        let category = match record.track() {
            Track::Request(id) => {
                write!(line, r#","id":"0x{id:x}""#)?;
                Some("request")
            }
            _ if record.site.kind == SiteKind::Counter => None,
            _ => Some(record.site.category.name()),
        };
        if let Some(category) = category {
            line.extend_from_slice(br#","cat":"#);
            serde_json::to_writer(&mut line, category)?;
            write!(line, r#","tid":{tid}"#)?;
        }
        line.extend_from_slice(br#","name":"#);
        serde_json::to_writer(&mut line, name)?;
        write!(line, r#","pid":1,"ts":{ts}"#)?;
        if phase == "X" {
            write!(line, r#","dur":{}"#, Micros(record.dur.into()))?;
        }
        if !record.site.args.is_empty() {
            line.extend_from_slice(br#","args":"#);
            let mut serializer = serde_json::Serializer::new(&mut line);
            let mut args = serializer.serialize_map(Some(record.site.args.len()))?;
            for (key, value) in record.args() {
                match value {
                    Arg::U64(v) => args.serialize_entry(key, &v)?,
                    Arg::I64(v) => args.serialize_entry(key, &v)?,
                    Arg::F64(v) => args.serialize_entry(key, &v)?,
                    Arg::Bool(v) => args.serialize_entry(key, &v)?,
                    Arg::Tag(tag) => args.serialize_entry(key, &tracer.tag_name(tag))?,
                }
            }
            args.end()?;
        }
        line.push(b'}');
        self.event(&line, false)
    }

    pub fn counts(&self) -> Counts {
        self.counts
    }

    /// Write the status event and close the array; returns the writer and the final counts
    /// (`bytes` includes the status event and the closing). The status event:
    /// `{"ph":"i","s":"g","name":"trace.status","pid":1,"tid":0,"ts":END,"args":{"events":E,
    /// "dropped":D,"truncated":T,"window_start":S,"window_end":END}}`, times in the `ts` format,
    /// `dropped` as given.
    pub fn finish(mut self, window_start_ns: u64, window_end_ns: u64, dropped: u64) -> io::Result<(W, Counts)> {
        let start = Micros(window_start_ns.into());
        let end = Micros(window_end_ns.into());
        let Counts { events, truncated, .. } = self.counts();
        let footer = format!(
            concat!(
                ",\n",
                r#"{{"ph":"i","s":"g","name":"trace.status","pid":1,"tid":0,"ts":{end},"#,
                r#""args":{{"events":{events},"dropped":{dropped},"truncated":{truncated},"#,
                r#""window_start":{start},"window_end":{end}}}}}"#,
                "\n]}}\n"
            ),
            end = end,
            start = start,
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
