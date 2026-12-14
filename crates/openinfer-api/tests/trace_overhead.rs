//! The cost of a disabled trace site (docs/design.md 7.8): at most 3 ns, including the guard's drop.
//! Measured in optimized builds only: `cargo test --release -p openinfer-api --test trace_overhead`.

use std::hint::black_box;
use std::time::Instant;

use openinfer_api::trace::{self, Tracer};
use openinfer_api::trace_span;

const N: u64 = 20_000_000;

/// The best of five batches of (loop with a disabled span - the same loop without it) per iteration.
fn disabled_span_ns(tracer: &Tracer) -> f64 {
    let mut best = f64::MAX;
    for _ in 0..5 {
        let start = Instant::now();
        for i in 0..N {
            let t: &Tracer = black_box(tracer);
            let s = trace_span!(t, trace::ENGINE, "engine.step", i = black_box(i));
            black_box(&s);
        }
        let with = start.elapsed().as_nanos() as f64;
        let start = Instant::now();
        for i in 0..N {
            black_box(i);
        }
        let without = start.elapsed().as_nanos() as f64;
        best = best.min((with - without) / N as f64);
    }
    best
}

#[test]
#[cfg_attr(
    debug_assertions,
    ignore = "measure in release: cargo test --release -p openinfer-api --test trace_overhead"
)]
fn disabled_span_costs_at_most_3ns() {
    let tracer = Tracer::new();
    let off = disabled_span_ns(&tracer);
    // another category on: the site also checks its own bit
    tracer.set_mask(trace::SERVER.mask());
    let other_on = disabled_span_ns(&tracer);
    eprintln!("disabled span: {off:.2} ns with tracing off, {other_on:.2} ns with another category on");
    assert!(off <= 3.0 && other_on <= 3.0, "{off:.2} / {other_on:.2} ns per disabled span");
}
