use std::cell::Cell;

use super::*;

fn collect(tracer: &Tracer) -> Vec<(ThreadInfo, Record)> {
    let mut out = Vec::new();
    tracer.drain(|thread, r| out.push((thread.clone(), *r)));
    out
}

#[test]
fn disabled_sites_record_nothing_and_skip_their_arguments() {
    let tracer = Tracer::new();
    let evaluated = Cell::new(0);
    let arg = || {
        evaluated.set(evaluated.get() + 1);
        1u64
    };
    {
        let _s = trace_span!(tracer, ENGINE, "a", x = arg());
        trace_instant!(tracer, ENGINE, "b" on { evaluated.set(evaluated.get() + 1); Track::Thread }, x = arg());
        trace_counter!(tracer, KV, "c", x = arg());
        trace_begin!(tracer, REQUEST, "d" on Track::Request(1), x = arg());
        trace_end!(tracer, REQUEST, "d" on Track::Request(1));
    }
    // a category that is off while others are on
    tracer.set_mask(SERVER.mask());
    let _s = trace_span!(tracer, ENGINE, "a", x = arg());
    drop(_s);
    assert_eq!(evaluated.get(), 0);
    assert!(collect(&tracer).is_empty());
}

#[test]
fn enabled_sites_record_kinds_tracks_and_arguments() {
    let tracer = Tracer::new();
    let tag = tracer.tag("kv");
    assert_eq!(tracer.tag("kv"), tag);
    assert_eq!(tracer.tag_name(tag).as_deref(), Some("kv"));
    tracer.set_mask(u64::MAX);
    {
        let _s = trace_span!(tracer, ENGINE, "engine.commit", rows = 3usize, ok = true);
        trace_instant!(tracer, REQUEST, "request.first_token" on Track::Request(9), lp = -0.5f32);
        trace_counter!(tracer, KV, "kv.units" on Track::Named(tag), free = 10u32, delta = -2i32);
        trace_begin!(tracer, REQUEST, "request" on Track::Request(9), group = tag);
    }
    let records = collect(&tracer);
    let kinds: Vec<_> = records.iter().map(|(_, r)| (r.site.name, r.site.kind)).collect();
    // the span is recorded when dropped, after the events inside it
    assert_eq!(
        kinds,
        [
            ("request.first_token", SiteKind::Instant),
            ("kv.units", SiteKind::Counter),
            ("request", SiteKind::Begin),
            ("engine.commit", SiteKind::Span),
        ]
    );
    let (thread, span) = &records[3];
    assert_eq!(thread.tid, 1);
    assert_eq!(span.site.category.name(), "engine");
    assert_eq!(span.track(), Track::Thread);
    assert!(span.ts <= records[0].1.ts && span.ts + span.dur >= records[2].1.ts);
    assert_eq!(span.args().collect::<Vec<_>>(), [("rows", Arg::U64(3)), ("ok", Arg::Bool(true))]);
    assert_eq!(records[0].1.track(), Track::Request(9));
    assert_eq!(records[0].1.args().collect::<Vec<_>>(), [("lp", Arg::F64(-0.5))]);
    assert_eq!(records[1].1.track(), Track::Named(tag));
    assert_eq!(records[1].1.args().collect::<Vec<_>>(), [("free", Arg::U64(10)), ("delta", Arg::I64(-2))]);
    assert_eq!(records[2].1.args().collect::<Vec<_>>(), [("group", Arg::Tag(tag))]);
    assert!(collect(&tracer).is_empty(), "a drain takes the records");
}

#[test]
fn each_thread_has_its_own_ring_and_overflow_is_counted() {
    let tracer = Tracer::with_ring_records(4);
    tracer.set_mask(ENGINE.mask());
    std::thread::scope(|s| {
        for name in ["one", "two"] {
            let tracer = tracer.clone();
            std::thread::Builder::new()
                .name(name.into())
                .spawn_scoped(s, move || {
                    for i in 0..6u64 {
                        trace_instant!(tracer, ENGINE, "tick", i = i);
                    }
                })
                .unwrap();
        }
    });
    assert_eq!(tracer.dropped(), 4);
    let records = collect(&tracer);
    for name in ["one", "two"] {
        let got: Vec<_> = records
            .iter()
            .filter(|(t, _)| t.name == name)
            .map(|(_, r)| match r.args().next() {
                Some((_, Arg::U64(i))) => i,
                other => panic!("{other:?}"),
            })
            .collect();
        assert_eq!(got, [0, 1, 2, 3], "the oldest records stay, later ones are dropped");
    }
    // drained rings take records again
    std::thread::scope(|s| {
        s.spawn(|| trace_instant!(tracer, ENGINE, "tick", i = 7u64));
    });
    assert_eq!(collect(&tracer).len(), 1);
}

#[test]
fn rings_of_dropped_tracers_are_released() {
    for _ in 0..3 {
        let tracer = Tracer::new();
        tracer.set_mask(ENGINE.mask());
        trace_instant!(tracer, ENGINE, "x");
    }
    let held = RINGS.with(|r| r.borrow().len());
    let tracer = Tracer::new();
    tracer.set_mask(ENGINE.mask());
    trace_instant!(tracer, ENGINE, "x");
    assert!(RINGS.with(|r| r.borrow().len()) <= held.max(1));
}

static STORAGE: Category = Category::external("acme.storage");

#[test]
fn categories_by_name() {
    assert_eq!(category_mask("kv"), Ok(KV.mask()));
    assert!(category_mask("kvv").unwrap_err().contains("not a built-in category"));
    // a capture may name an external category before the component first uses it
    let named = category_mask("acme.storage").unwrap();
    assert_eq!(STORAGE.mask(), named);
    assert!(named.trailing_zeros() >= 8);
    assert_eq!(category_name(named), Some("acme.storage"));
    assert_eq!(category_name(ENGINE.mask()), Some("engine"));
    // the gpu category has a name but is turned on by GPU detail, not by naming it
    assert_eq!(category_name(GPU.mask()), Some("gpu"));
    assert!(category_mask("gpu").unwrap_err().contains("`gpu` detail"));
    let tracer = Tracer::new();
    tracer.set_mask(named);
    trace_instant!(tracer, STORAGE, "read", bytes = 4096u64);
    trace_instant!(tracer, ENGINE, "ignored");
    let records = collect(&tracer);
    assert_eq!(records.len(), 1);
    assert_eq!(records[0].1.site.category.name(), "acme.storage");
}

#[test]
fn explicit_times() {
    static GPU: Site = Site::new(&EXEC, "gpu.step", &["rows"], SiteKind::Span);
    let tracer = Tracer::new();
    let stream = tracer.tag("stream 0");
    tracer.emit_at(&GPU, Track::Named(stream), 100, 50, &[Arg::U64(4)]);
    tracer.set_mask(EXEC.mask());
    tracer.emit_at(&GPU, Track::Named(stream), 200, 50, &[Arg::U64(4)]);
    let records = collect(&tracer);
    assert_eq!(records.len(), 1);
    assert_eq!((records[0].1.ts, records[0].1.dur), (200, 50));
}

#[test]
fn a_first_record_does_not_wait_for_a_drain() {
    let tracer = Tracer::new();
    tracer.set_mask(ENGINE.mask());
    trace_instant!(tracer, ENGINE, "here"); // gives the drain one record to call back with
    let (done, finished) = std::sync::mpsc::channel();
    tracer.drain(|_, _| {
        // the consumer is busy (writing to disk) while a new thread records for the first time
        let (tracer, done) = (tracer.clone(), done.clone());
        std::thread::spawn(move || {
            trace_instant!(tracer, ENGINE, "first");
            done.send(()).unwrap();
        });
        finished.recv_timeout(std::time::Duration::from_secs(5)).expect("a first record waited for the drain");
    });
    assert_eq!(collect(&tracer).len(), 1, "the new thread's record waits for the next drain");
}

#[test]
fn each_turn_on_is_a_new_window() {
    let tracer = Tracer::new();
    tracer.set_mask(ENGINE.mask());
    let first = tracer.window();
    assert_eq!(tracer.window(), first);
    tracer.set_mask(0); // turning off is no new window
    assert_eq!(tracer.window(), first);
    tracer.set_mask(ENGINE.mask());
    assert_eq!(tracer.window(), first + 1);
}
