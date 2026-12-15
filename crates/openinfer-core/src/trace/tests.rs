//! Tests of the capture side: spec parsing, the JSON file, windows.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use openinfer_api::trace::{Arg, Site, SiteKind, Tag, ThreadInfo, Tracer, Track, ENGINE, GPU, GPU_DETAIL, KV};
use openinfer_api::{trace_begin, trace_counter, trace_end, trace_instant, trace_span};
use serde::Deserialize;
use serde_json::{json, Value};

use super::json::JsonWriter;
use super::*;

#[derive(Debug, Deserialize)]
struct Worker {
    trace: CaptureSpec,
}

fn embedded(spec: &str) -> Result<CaptureSpec, serde_json::Error> {
    serde_json::from_str::<Worker>(&format!(r#"{{"trace":{spec}}}"#)).map(|worker| worker.trace)
}

#[test]
fn spec_full_and_defaults() {
    let full = r#"{"path":"out.json","steps":null,"seconds":[0.25,1.5],"gpu":"layer",
                   "categories":["kv","engine"],"max_bytes":4096}"#;
    let spec = CaptureSpec::from_json(full).unwrap();
    assert_eq!(spec, embedded(full).unwrap());
    assert_eq!(spec.path, Path::new("out.json"));
    assert_eq!(
        spec.window,
        Window::Seconds { delay: Duration::from_millis(250), duration: Duration::from_millis(1500) }
    );
    assert_eq!(spec.gpu, GpuDetail::Layer);
    assert_eq!(spec.categories, Some(vec!["kv".into(), "engine".into()]));
    assert_eq!(spec.max_bytes, 4096);
    // GPU detail turns on the gpu categories, which are never named
    assert_eq!(spec.mask().unwrap(), KV.mask() | ENGINE.mask() | GPU.mask() | GPU_DETAIL.mask());

    let minimal = r#"{"path":"out","steps":[16,8]}"#;
    let spec = CaptureSpec::from_json(minimal).unwrap();
    assert_eq!(spec, embedded(minimal).unwrap());
    assert_eq!(spec.window, Window::Steps { skip: 16, count: 8 });
    assert_eq!(spec.gpu, GpuDetail::None);
    assert_eq!(spec.categories, None);
    assert_eq!(spec.max_bytes, DEFAULT_MAX_BYTES);
    // every category but the gpu ones: GPU detail is none
    assert_eq!(spec.mask().unwrap(), !(GPU.mask() | GPU_DETAIL.mask()));
    let step = CaptureSpec::from_json(r#"{"path":"out","steps":[16,8],"gpu":"step"}"#).unwrap();
    assert_eq!(step.mask().unwrap(), !GPU_DETAIL.mask());
    let named = CaptureSpec::from_json(r#"{"path":"out","steps":[1,1],"categories":["gpu"]}"#).unwrap_err();
    assert!(named.to_string().contains("`gpu` detail"), "{named}");
}

#[test]
fn spec_errors_name_the_field_in_both_parsers() {
    for (input, field) in [
        (r#"{"path":"x","steps":[0,1],"seconds":[0,1]}"#, "steps"),
        (r#"{"path":"x","steps":null,"seconds":null}"#, "seconds"),
        (r#"{"path":"x","steps":[0,0]}"#, "steps"),
        (r#"{"path":"x","seconds":[-0.1,1]}"#, "seconds"),
        (r#"{"path":"x","seconds":[1e999,1]}"#, "seconds"),
        (r#"{"path":"x","seconds":[0,0]}"#, "seconds"),
        (r#"{"path":"x","seconds":[0,-1]}"#, "seconds"),
        (r#"{"path":"x","steps":[0,1],"gpu":"fast"}"#, "gpu"),
        (r#"{"path":"x","steps":[0,1],"typo":true}"#, "typo"),
        (r#"{"path":"x","steps":[0,1],"categories":["kvv"]}"#, "categories"),
        (r#"{"path":"x","steps":[0,1],"max_bytes":4095}"#, "max_bytes"),
        (r#"{"path":"","steps":[0,1]}"#, "path"),
    ] {
        let TraceError::Spec(error) = CaptureSpec::from_json(input).unwrap_err() else {
            panic!("expected spec error for {input}");
        };
        assert!(error.contains(field), "{input}: {error}");
        let error = embedded(input).unwrap_err().to_string();
        assert!(error.contains(field), "{input}: {error}");
    }
}

#[derive(Deserialize)]
struct TraceFile {
    #[serde(rename = "traceEvents")]
    events: Vec<Value>,
}

fn named<'a>(events: &'a [Value], name: &str) -> Vec<&'a Value> {
    events.iter().filter(|event| event["name"] == name).collect()
}

#[test]
fn writer_formats_tracks_arguments_metadata_and_status() {
    let tracer = Tracer::new();
    tracer.set_mask(u64::MAX);
    let tag = tracer.tag("queue\"0");
    static SPAN: Site = Site::new(&ENGINE, "work", &["unsigned", "signed", "scale"], SiteKind::Span);
    static INTERVAL: Site = Site::new(&ENGINE, "interval", &[], SiteKind::Span);
    let request = Track::Request(0x1abc);
    tracer.emit_at(&SPAN, Track::Thread, 1_234_005, 5000, &[Arg::U64(u64::MAX), Arg::I64(-3), Arg::F64(0.25)]);
    trace_instant!(tracer, ENGINE, "point", ok = true, label = tag, cost = f64::INFINITY);
    trace_instant!(tracer, ENGINE, "unknown", label = Tag(u32::MAX));
    tracer.emit_at(&INTERVAL, Track::Named(tag), 2_000, 10, &[]);
    trace_counter!(tracer, KV, "free" on Track::Named(tag), blocks = 12usize);
    trace_begin!(tracer, ENGINE, "request.life" on request);
    trace_instant!(tracer, KV, "request.mark" on request);
    trace_end!(tracer, ENGINE, "request.life" on request);
    tracer.emit_at(&INTERVAL, request, 100_100, 3_007, &[]);
    trace_counter!(tracer, KV, "usage" on request, blocks = 5usize);

    let mut writer = JsonWriter::new(Vec::new(), DEFAULT_MAX_BYTES).unwrap();
    let thread = ThreadInfo { tid: 17, name: "quoted\"thread".into() };
    tracer.drain(|_, record| writer.record(&tracer, &thread, record).unwrap());
    let before_status = writer.counts();
    let (bytes, counts) = writer.finish(1_001, 2_000_000, 7).unwrap();
    assert_eq!(counts.bytes, bytes.len() as u64);
    assert!(before_status.bytes < counts.bytes);
    assert_eq!(before_status.events, counts.events);
    assert_eq!(counts.events, 11);
    assert_eq!(counts.truncated, 0);
    let text = std::str::from_utf8(&bytes).unwrap();
    assert!(text.contains(r#""ts":1234.005"#));
    assert!(text.contains(r#""dur":5.000"#));
    assert!(text.contains(r#""window_end":2000.000"#));
    let events = serde_json::from_slice::<TraceFile>(&bytes).unwrap().events;
    assert!(events.iter().all(|e| e["pid"] == 1));
    assert_eq!(events[0], json!({"ph":"M","pid":1,"tid":0,"name":"process_name","args":{"name":"openinfer"}}));
    let names = named(&events, "thread_name");
    assert_eq!(names.len(), 2);
    assert_eq!(names[0], &json!({"ph":"M","pid":1,"tid":17,"name":"thread_name","args":{"name":"quoted\"thread"}}));
    assert_eq!(
        names[1],
        &json!({"ph":"M","pid":1,"tid":1000000 + tag.0,"name":"thread_name","args":{"name":"queue\"0"}})
    );

    let span = named(&events, "work")[0];
    assert_eq!(
        span,
        &json!({"ph":"X","cat":"engine","name":"work","pid":1,"tid":17,"ts":1234.005,"dur":5.0,
                       "args":{"unsigned":u64::MAX,"signed":-3,"scale":0.25}})
    );
    let point = named(&events, "point")[0];
    assert_eq!(point["ph"], "i");
    assert_eq!(point["s"], "t");
    assert_eq!(point["tid"], 17);
    assert_eq!(point["args"], json!({"ok":true,"label":"queue\"0","cost":null}));
    assert_eq!(named(&events, "unknown")[0]["args"], json!({"label":null}));
    let counter = named(&events, "free queue\"0")[0];
    assert_eq!(counter["ph"], "C");
    assert_eq!(counter["args"], json!({"blocks":12}));
    let intervals = named(&events, "interval");
    assert_eq!(intervals.len(), 3);
    assert_eq!(intervals[0]["ph"], "X");
    assert_eq!(intervals[0]["tid"], 1000000 + tag.0);
    let request_events: Vec<_> = events.iter().filter(|e| e.get("id").is_some()).collect();
    assert_eq!(request_events.len(), 6);
    for (event, (name, phase)) in request_events.iter().zip([
        ("request.life", "b"),
        ("request.mark", "n"),
        ("request.life", "e"),
        ("interval", "b"),
        ("interval", "e"),
        ("usage", "C"),
    ]) {
        assert_eq!(event["cat"], "request");
        assert_eq!(event["name"], name);
        assert_eq!(event["ph"], phase);
        assert_eq!(event["id"], "0x1abc");
        assert_eq!(event["tid"], 17);
    }
    assert!(request_events[..5].iter().all(|e| e.get("args").is_none()));
    assert_eq!(request_events[5]["args"], json!({"blocks":5}));
    assert_eq!(intervals[1]["ts"], 100.1);
    assert_eq!(intervals[2]["ts"], 103.107);
    assert_eq!(
        events.last().unwrap(),
        &json!({
            "ph":"i", "s":"g", "name":"trace.status", "pid":1, "tid":0, "ts":2000.0,
            "args":{"events":11, "dropped":7, "truncated":0, "window_start":1.001,"window_end":2000.0}
        })
    );
}

struct TempDir(PathBuf);

impl TempDir {
    fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!("openinfer-trace-{}-{id}", std::process::id()));
        fs::create_dir(&path).unwrap();
        Self(path)
    }

    fn spec(&self, file: &str, window: Window) -> CaptureSpec {
        CaptureSpec {
            path: self.0.join(file),
            window,
            categories: None,
            gpu: GpuDetail::None,
            max_bytes: DEFAULT_MAX_BYTES,
        }
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn counters_name_no_thread() {
    let tracer = Tracer::new();
    tracer.set_mask(u64::MAX);
    let tag = tracer.tag("kv");
    trace_counter!(tracer, KV, "kv.units" on Track::Named(tag), free = 3u32);
    trace_counter!(tracer, KV, "requests", running = 1u32);
    let mut writer = JsonWriter::new(Vec::new(), DEFAULT_MAX_BYTES).unwrap();
    let thread = ThreadInfo { tid: 3, name: "oi-engine".into() };
    tracer.drain(|_, record| writer.record(&tracer, &thread, record).unwrap());
    let (bytes, counts) = writer.finish(0, 1, 0).unwrap();
    assert_eq!(counts.events, 2);
    let events = serde_json::from_slice::<TraceFile>(&bytes).unwrap().events;
    assert!(named(&events, "thread_name").is_empty(), "{events:?}");
    assert_eq!(named(&events, "kv.units kv").len(), 1);
    assert!(events.iter().filter(|e| e["ph"] == "C").all(|e| e.get("tid").is_none()));
}

const FIRST_STEP: Window = Window::Steps { skip: 0, count: 1 };

fn check_file(capture: &Capture) -> (Vec<Value>, CaptureResult) {
    let status = capture.status();
    assert_eq!(status.state, CaptureState::Closed);
    let result = status.result.unwrap().unwrap();
    let bytes = fs::read(status.path).unwrap();
    assert_eq!(result.bytes, bytes.len() as u64);
    let events = serde_json::from_slice::<TraceFile>(&bytes).unwrap().events;
    let (last, records) = events.split_last().unwrap();
    assert_eq!(last["name"], "trace.status");
    assert_eq!(last["args"]["events"], result.events);
    assert_eq!(last["args"]["dropped"], result.dropped);
    assert_eq!(last["args"]["truncated"], result.truncated);
    assert_eq!(last["ts"], last["args"]["window_end"]);
    assert_eq!(records.iter().filter(|e| e["ph"] != "M").count() as u64, result.events);
    (events, result)
}

#[test]
fn file_fits_budget_and_counts_each_skipped_event() {
    let dir = TempDir::new();
    let mut spec = dir.spec("bounded.json", FIRST_STEP);
    spec.max_bytes = MIN_MAX_BYTES;
    let tracer = Tracer::new();
    let mut capture = Capture::start(1, &tracer, &spec, Instant::now()).unwrap();
    for i in 0..256 {
        trace_instant!(tracer, ENGINE, "point", i = i);
    }
    thread::scope(|scope| {
        thread::Builder::new()
            .name("x".repeat(MIN_MAX_BYTES as usize))
            .spawn_scoped(scope, || {
                trace_instant!(tracer, ENGINE, "other");
            })
            .unwrap();
    });
    capture.close();
    let (events, result) = check_file(&capture);
    assert!(result.bytes <= spec.max_bytes);
    assert_eq!(result.dropped, 0);
    assert!(result.events > 0);
    assert!(result.truncated > 0);
    // 257 records, two thread names, the process name, and the status.
    assert_eq!(result.truncated, 261 - events.len() as u64);
}

#[test]
fn steps_window_records_only_selected_steps() {
    let dir = TempDir::new();
    let mut spec = dir.spec("steps.json", Window::Steps { skip: 2, count: 3 });
    spec.categories = Some(vec!["engine".into()]);
    let tracer = Tracer::new();
    let mut capture = Capture::start(23, &tracer, &spec, Instant::now()).unwrap();
    assert_eq!(capture.id(), 23);
    assert_eq!(capture.status(), CaptureStatus { id: 23, state: CaptureState::Armed, path: spec.path, result: None });
    for (index, state) in [
        CaptureState::Armed,
        CaptureState::Open,
        CaptureState::Open,
        CaptureState::Open,
        CaptureState::Closed,
        CaptureState::Closed,
    ]
    .into_iter()
    .enumerate()
    {
        let step = index + 1;
        drop(trace_span!(tracer, ENGINE, "step", number = step));
        trace_instant!(tracer, KV, "cache");
        capture.after_device_step();
        assert_eq!(capture.state(), state, "after step {step}");
        assert_eq!(tracer.mask(), if state == CaptureState::Open { ENGINE.mask() } else { 0 });
    }
    let (events, result) = check_file(&capture);
    let steps: Vec<_> = named(&events, "step").iter().map(|e| e["args"]["number"].as_u64().unwrap()).collect();
    assert_eq!(steps, [3, 4, 5]);
    assert_eq!((result.events, result.truncated, result.dropped), (3, 0, 0));
}

/// Wait (up to 5 s) until the writer thread has moved the capture to `state`.
fn wait_for(capture: &Capture, state: CaptureState) {
    let give_up = Instant::now() + Duration::from_secs(5);
    while capture.state() != state {
        assert!(Instant::now() < give_up, "still {:?}, waiting for {state:?}", capture.state());
        thread::sleep(Duration::from_millis(1));
    }
}

#[test]
fn seconds_windows_open_and_close_by_themselves() {
    let dir = TempDir::new();
    let tracer = Tracer::new();
    let ms = Duration::from_millis;
    let window = Window::Seconds { delay: ms(50), duration: ms(100) };
    let capture = Capture::start(1, &tracer, &dir.spec("seconds.json", window), Instant::now()).unwrap();
    trace_instant!(tracer, ENGINE, "before");
    assert_eq!(capture.state(), CaptureState::Armed);
    // nobody drives the capture: the writer opens and closes it on time
    wait_for(&capture, CaptureState::Open);
    trace_instant!(tracer, ENGINE, "work");
    wait_for(&capture, CaptureState::Closed);
    trace_instant!(tracer, ENGINE, "after");
    let (events, result) = check_file(&capture);
    assert_eq!(result.events, 1);
    assert_eq!(named(&events, "work").len(), 1);
    let status = events.last().unwrap();
    // both deadlines count from arming: opening a little late shortens the window a little
    let window_us = status["args"]["window_end"].as_f64().unwrap() - status["args"]["window_start"].as_f64().unwrap();
    assert!((90_000.0..1_000_000.0).contains(&window_us), "the window lasted {window_us} us");

    // armed after its window had already passed: opens and closes at once, empty
    let at = Instant::now() - Duration::from_secs(10);
    let late = Capture::start(2, &tracer, &dir.spec("late.json", window), at).unwrap();
    wait_for(&late, CaptureState::Closed);
    assert_eq!(check_file(&late).1.events, 0);

    // no delay: open when start returns
    let immediate = Window::Seconds { delay: Duration::ZERO, duration: Duration::from_secs(3600) };
    let mut capture = Capture::start(3, &tracer, &dir.spec("immediate.json", immediate), Instant::now()).unwrap();
    assert_eq!(capture.state(), CaptureState::Open);
    trace_instant!(tracer, ENGINE, "first");
    capture.close();
    assert_eq!(check_file(&capture).1.events, 1);
}

#[test]
fn stale_spans_from_an_earlier_capture_are_discarded() {
    let dir = TempDir::new();
    let tracer = Tracer::new();
    let mut first = Capture::start(1, &tracer, &dir.spec("first.json", FIRST_STEP), Instant::now()).unwrap();
    assert_eq!(first.state(), CaptureState::Open);
    let queued = trace_span!(tracer, ENGINE, "left in ring");
    let in_flight = trace_span!(tracer, ENGINE, "in flight");
    first.close();
    assert_eq!(check_file(&first).1.events, 0);
    drop(queued);

    let mut next = Capture::start(2, &tracer, &dir.spec("next.json", FIRST_STEP), Instant::now()).unwrap();
    drop(in_flight);
    trace_instant!(tracer, ENGINE, "fresh");
    next.close();
    let (events, result) = check_file(&next);
    assert_eq!(result.events, 1);
    assert_eq!(named(&events, "fresh").len(), 1);
}

#[test]
fn records_from_named_threads_keep_their_thread_ids() {
    let dir = TempDir::new();
    let tracer = Tracer::new();
    let mut capture = Capture::start(1, &tracer, &dir.spec("threads.json", FIRST_STEP), Instant::now()).unwrap();
    let workers = ["engine", "device", "serve"];
    thread::scope(|scope| {
        for (i, worker) in workers.iter().enumerate() {
            let tracer = &tracer;
            thread::Builder::new()
                .name(worker.to_string())
                .spawn_scoped(scope, move || {
                    trace_instant!(tracer, ENGINE, "worker", index = i);
                })
                .unwrap();
        }
    });
    capture.close();
    let (events, result) = check_file(&capture);
    assert_eq!(result.events, workers.len() as u64);
    let metadata = named(&events, "thread_name");
    assert_eq!(metadata.len(), workers.len());
    for (i, worker) in workers.iter().enumerate() {
        let name = metadata.iter().find(|m| m["args"]["name"] == *worker).unwrap();
        assert!(events.iter().any(|e| e["name"] == "worker" && e["args"]["index"] == i && e["tid"] == name["tid"]));
    }
}

#[test]
fn ring_overflow_counts_only_drops_since_start() {
    let dir = TempDir::new();
    let tracer = Tracer::with_ring_records(4);
    tracer.set_mask(u64::MAX);
    for _ in 0..7 {
        trace_instant!(tracer, ENGINE, "before");
    }
    let baseline = tracer.dropped();
    assert_eq!(baseline, 3);
    tracer.set_mask(0);
    tracer.drain(|_, _| {});

    let mut capture = Capture::start(1, &tracer, &dir.spec("overflow.json", FIRST_STEP), Instant::now()).unwrap();
    for _ in 0..4096 {
        trace_instant!(tracer, ENGINE, "inside");
    }
    capture.close();
    let (_, result) = check_file(&capture);
    assert!(result.dropped > 0);
    assert_eq!(result.dropped, tracer.dropped() - baseline);
    assert_eq!(result.events + result.dropped, 4096);
}

#[test]
fn writer_frees_ring_space_before_close() {
    let dir = TempDir::new();
    let tracer = Tracer::with_ring_records(4);
    let mut capture = Capture::start(1, &tracer, &dir.spec("tick.json", FIRST_STEP), Instant::now()).unwrap();
    for _ in 0..4 {
        trace_instant!(tracer, ENGINE, "fill");
    }
    // A fifth event can enter the ring only after a writer tick.
    let timeout = Instant::now() + Duration::from_secs(5);
    loop {
        let dropped = tracer.dropped();
        trace_instant!(tracer, ENGINE, "probe");
        if tracer.dropped() == dropped {
            break;
        }
        assert!(Instant::now() < timeout, "ring remained full while the window was open");
        thread::sleep(Duration::from_millis(2));
    }
    capture.close();
    let (events, result) = check_file(&capture);
    assert_eq!(result.events, 5);
    assert_eq!(named(&events, "probe").len(), 1);
}

#[test]
fn closing_while_armed_writes_an_empty_window() {
    let dir = TempDir::new();
    let tracer = Tracer::new();
    let spec = dir.spec("armed.json", Window::Steps { skip: 1, count: 1 });
    let mut capture = Capture::start(1, &tracer, &spec, Instant::now()).unwrap();
    assert_eq!(capture.state(), CaptureState::Armed);
    capture.close();
    let (events, result) = check_file(&capture);
    assert_eq!(result.events, 0);
    let status = events.last().unwrap();
    assert_eq!(status["args"]["window_start"], status["args"]["window_end"]);
}

#[test]
fn dropping_open_capture_finishes_the_file() {
    let dir = TempDir::new();
    let tracer = Tracer::new();
    let spec = dir.spec("drop.json", FIRST_STEP);
    {
        let capture = Capture::start(1, &tracer, &spec, Instant::now()).unwrap();
        assert_eq!(capture.state(), CaptureState::Open);
        trace_instant!(tracer, ENGINE, "captured");
    }
    assert_eq!(tracer.mask(), 0);
    let file: TraceFile = serde_json::from_slice(&fs::read(spec.path).unwrap()).unwrap();
    assert_eq!(named(&file.events, "captured").len(), 1);
    let last = file.events.last().unwrap();
    assert_eq!(last["name"], "trace.status");
    assert_eq!(last["args"]["events"], 1);
}

#[test]
fn missing_output_directory_fails_at_start() {
    let dir = TempDir::new();
    let spec = dir.spec("missing/out.json", FIRST_STEP);
    let tracer = Tracer::new();
    let result = Capture::start(1, &tracer, &spec, Instant::now());
    assert!(matches!(result, Err(TraceError::Io { path, .. }) if path == spec.path.to_string_lossy()));
    assert_eq!(tracer.mask(), 0);
}

#[cfg(target_os = "linux")]
#[test]
fn a_write_error_is_the_result() {
    // /dev/full accepts the open and fails every write that reaches it
    let tracer = Tracer::new();
    let spec = CaptureSpec {
        path: "/dev/full".into(),
        window: FIRST_STEP,
        gpu: GpuDetail::None,
        categories: None,
        max_bytes: DEFAULT_MAX_BYTES,
    };
    let mut capture = Capture::start(1, &tracer, &spec, Instant::now()).unwrap();
    trace_instant!(tracer, ENGINE, "lost");
    capture.close();
    let status = capture.status();
    assert_eq!(status.state, CaptureState::Closed);
    let error = status.result.unwrap().unwrap_err();
    assert!(error.contains("No space left"), "{error}");
}
