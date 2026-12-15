"""Acceptance check for OpenInfer's step-level GPU timeline (tracing PR 3).

Runs Qwen3.5-35B-A3B B=1 greedy decode with a GPU step capture and checks each captured
round containing engine.device against docs/design.md 7.8:
  1. Structure: one exec.submit (step k), matching gpu.h2d / gpu.graph (not gpu.eager) /
     gpu.d2h on "gpu stream 0", and a prior gpu.clock with half_width_ns < 50_000.
  2. Clock alignment: stamp0 >= exec.submit.start - tol and stamp3 <= exec.wait.end + tol,
     with tol = max(2 * half_width, 50 us).
  3. Unexplained time U: round dur minus clipped union of engine CPU spans (without
     exec.wait) and the three GPU spans; median U% must be < 1.0%.
Also reports launch/wake gaps, GPU time, CPU-only unexplained time, outliers > 1%, and
capture overhead from Engine.step() wall times. Replaced later by offline summary (PR 5).

Usage:
    python trace_round.py CHECKPOINT [--out trace_round.json] [--skip 150] [--count 100]
                                     [--memory-gb 88] [--state-units 16]
    python trace_round.py --analyze TRACE.json
"""

import argparse
import bisect
import json
import statistics
import sys
import time

CPU_SPANS = frozenset({
    "sched.decide", "engine.admit", "engine.lower",
    "exec.stage", "exec.submit", "exec.read", "engine.commit",
})
GPU_SPANS = frozenset({"gpu.h2d", "gpu.graph", "gpu.eager", "gpu.d2h"})
MAX_HALF_WIDTH_NS = 50_000
MIN_TOL_NS = 50_000


def _ns(us):
    return round(us * 1000)


def _is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def _med(vals):
    return statistics.median(vals) if vals else None


def _fmt(v, spec, suffix=""):
    return "n/a" if v is None else f"{v:{spec}}{suffix}"


def _union_length(intervals, lo, hi):
    """Total covered length of intervals after clipping each to [lo, hi]."""
    clipped = sorted((max(a, lo), min(b, hi)) for a, b in intervals if min(b, hi) > max(a, lo))
    if not clipped:
        return 0
    total, (cur_a, cur_b) = 0, clipped[0]
    for a, b in clipped[1:]:
        if a <= cur_b:
            cur_b = max(cur_b, b)
        else:
            total += cur_b - cur_a
            cur_a, cur_b = a, b
    return total + (cur_b - cur_a)


def analyze(path) -> dict:
    """Parse a Chrome trace JSON file and return per-round diagnostics and summary."""
    with open(path, encoding="utf-8") as f:
        events = json.load(f).get("traceEvents")
    if not isinstance(events, list):
        raise ValueError(f"{path}: missing 'traceEvents' list")

    status, gpu_tid, step_spans, engine_tids = {}, None, [], set()
    for ev in events:
        ph, name = ev.get("ph"), ev.get("name")
        if ph == "M" and name == "thread_name" and (ev.get("args") or {}).get("name") == "gpu stream 0":
            gpu_tid = ev.get("tid")
        elif ph == "i" and name == "trace.status":
            status = ev.get("args") or {}
        elif ph == "X" and name == "engine.step":
            start = _ns(ev["ts"])
            step_spans.append((start, start + _ns(ev["dur"])))
            engine_tids.add(ev["tid"])

    errors = []
    engine_tid = next(iter(engine_tids)) if len(engine_tids) == 1 else None
    if not engine_tids:
        errors.append("no engine.step spans found")
    elif len(engine_tids) > 1:
        errors.append(f"multiple engine.step tids found: {sorted(engine_tids)}")
    if gpu_tid is None:
        errors.append("missing 'gpu stream 0' thread_name metadata event")

    engine_spans, gpu_by_step, clocks = [], {}, []
    for ev in events:
        ph, tid, name = ev.get("ph"), ev.get("tid"), ev.get("name")
        if engine_tid is not None and ph == "X" and tid == engine_tid and name != "engine.step":
            start = _ns(ev["ts"])
            engine_spans.append((start, start + _ns(ev["dur"]), name, ev.get("args") or {}))
        elif gpu_tid is not None and tid == gpu_tid:
            args = ev.get("args") or {}
            if ph == "X" and name in GPU_SPANS and _is_int(args.get("step")):
                start = _ns(ev["ts"])
                gpu_by_step.setdefault(args["step"], {}).setdefault(name, []).append((start, start + _ns(ev["dur"])))
            elif ph == "i" and name == "gpu.clock":
                clocks.append((_ns(ev["ts"]), args.get("half_width_ns")))

    step_spans.sort()
    engine_spans.sort(key=lambda s: (s[0], s[1]))
    engine_starts = [s[0] for s in engine_spans]
    clocks.sort(key=lambda c: c[0])
    clock_ts = [c[0] for c in clocks]

    rows, skipped = [], 0
    for r_start, r_end in (step_spans if engine_tid is not None else ()):
        idx = bisect.bisect_left(engine_starts, r_start)
        inner = []
        while idx < len(engine_spans) and engine_spans[idx][0] <= r_end:
            if engine_spans[idx][1] <= r_end:
                inner.append(engine_spans[idx])
            idx += 1
        if not any(s[2] == "engine.device" for s in inner):
            skipped += 1
            continue

        r_dur = r_end - r_start
        struct_fail, clock_fail = [], []
        submits = [s for s in inner if s[2] == "exec.submit"]
        waits = [s for s in inner if s[2] == "exec.wait"]
        submit = submits[0] if len(submits) == 1 else None
        wait = waits[0] if len(waits) == 1 else None
        step = submit[3].get("step") if submit else None
        if submit is None:
            struct_fail.append(f"exec.submit: expected 1, got {len(submits)}")
        elif not _is_int(step):
            struct_fail.append("exec.submit: missing integer args.step")
            step = None
        if wait is None:
            struct_fail.append(f"exec.wait: expected 1, got {len(waits)}")

        h2d = mid = d2h = None
        if step is not None:
            g = gpu_by_step.get(step, {})
            h2ds, graphs, eagers, d2hs = (g.get(k, []) for k in ("gpu.h2d", "gpu.graph", "gpu.eager", "gpu.d2h"))
            if len(h2ds) == 1:
                h2d = h2ds[0]
            else:
                struct_fail.append(f"gpu.h2d: expected 1 for step {step}, got {len(h2ds)}")
            if len(graphs) == 1 and not eagers:
                mid = graphs[0]
            elif eagers and not graphs:
                struct_fail.append(f"graph: ran gpu.eager ({len(eagers)}) instead of gpu.graph")
                mid = eagers[0] if len(eagers) == 1 else None
            else:
                struct_fail.append(f"graph: got {len(graphs)} gpu.graph and {len(eagers)} gpu.eager")
            if len(d2hs) == 1:
                d2h = d2hs[0]
            else:
                struct_fail.append(f"gpu.d2h: expected 1 for step {step}, got {len(d2hs)}")

        # a calibration stamped at the round's start (coarse clocks) still counts as before it
        ci = bisect.bisect_right(clock_ts, r_start) - 1
        hw = clocks[ci][1] if ci >= 0 else None
        if ci < 0:
            struct_fail.append("clock: no gpu.clock before round")
        elif not _is_int(hw):
            struct_fail.append("clock: missing integer half_width_ns")
            hw = None
        elif hw < 0 or hw >= MAX_HALF_WIDTH_NS:
            struct_fail.append(f"clock: half_width_ns={hw} outside [0, {MAX_HALF_WIDTH_NS})")

        tol_ns = max(2 * hw, MIN_TOL_NS) if hw is not None else None
        launch_ns = (h2d[0] - submit[0]) if (h2d and submit) else None
        wake_ns = (wait[1] - d2h[1]) if (wait and d2h) else None
        gpu_ns = (d2h[1] - h2d[0]) if (h2d and d2h) else None
        if tol_ns is None or launch_ns is None or wake_ns is None:
            clock_fail.append("clock alignment: missing required spans or gpu.clock")
        else:
            if h2d[0] < submit[0] - tol_ns:
                clock_fail.append(f"stamp0 precedes exec.submit.start by {-launch_ns / 1000:.3f} us (tol {tol_ns / 1000:.3f} us)")
            if d2h[1] > wait[1] + tol_ns:
                clock_fail.append(f"stamp3 follows exec.wait.end by {-wake_ns / 1000:.3f} us (tol {tol_ns / 1000:.3f} us)")

        cpu_iv = [(s[0], s[1]) for s in inner if s[2] in CPU_SPANS]
        cpu_u_ns = r_dur - _union_length(cpu_iv + [(s[0], s[1]) for s in waits], r_start, r_end)
        u_ns = (r_dur - _union_length(cpu_iv + [h2d, mid, d2h], r_start, r_end)) if (h2d and mid and d2h) else None
        rows.append({
            "round_index": len(rows), "step": step, "ts_us": r_start / 1000.0, "dur_us": r_dur / 1000.0,
            "half_width_ns": hw, "tol_us": tol_ns / 1000.0 if tol_ns is not None else None,
            "gpu_us": gpu_ns / 1000.0 if gpu_ns is not None else None,
            "launch_gap_us": launch_ns / 1000.0 if launch_ns is not None else None,
            "wake_gap_us": wake_ns / 1000.0 if wake_ns is not None else None,
            "u_us": u_ns / 1000.0 if u_ns is not None else None,
            "u_pct": (100.0 * u_ns / r_dur if r_dur > 0 else 0.0) if u_ns is not None else None,
            "cpu_u_us": cpu_u_ns / 1000.0, "cpu_u_pct": (100.0 * cpu_u_ns / r_dur) if r_dur > 0 else 0.0,
            "struct_ok": not struct_fail, "clock_ok": not clock_fail, "failures": struct_fail + clock_fail,
        })

    if not rows and not errors:
        errors.append("no rounds with engine.device to analyze")
    u_rows = [r for r in rows if r["u_pct"] is not None]
    max_u_row = max(u_rows, key=lambda r: r["u_pct"]) if u_rows else None
    struct_ok, clock_ok = sum(r["struct_ok"] for r in rows), sum(r["clock_ok"] for r in rows)
    med_u_pct = _med([r["u_pct"] for r in u_rows])
    summary = {
        "analyzed": len(rows), "struct_passed": struct_ok, "clock_passed": clock_ok,
        "median_round_us": _med([r["dur_us"] for r in rows]),
        "median_gpu_us": _med([r["gpu_us"] for r in rows if r["gpu_us"] is not None]),
        "median_launch_gap_us": _med([r["launch_gap_us"] for r in rows if r["launch_gap_us"] is not None]),
        "median_wake_gap_us": _med([r["wake_gap_us"] for r in rows if r["wake_gap_us"] is not None]),
        "median_u_us": _med([r["u_us"] for r in u_rows]), "median_u_pct": med_u_pct,
        "max_u_us": max((r["u_us"] for r in u_rows), default=None),
        "max_u_pct": max_u_row["u_pct"] if max_u_row else None,
        "max_u_step": max_u_row["step"] if max_u_row else None,
        "median_cpu_u_us": _med([r["cpu_u_us"] for r in rows]),
        "median_cpu_u_pct": _med([r["cpu_u_pct"] for r in rows]),
        "max_half_width_ns": max((r["half_width_ns"] for r in rows if r["half_width_ns"] is not None), default=None),
    }
    passed = (not errors and len(rows) > 0 and struct_ok == len(rows) and clock_ok == len(rows)
              and med_u_pct is not None and med_u_pct < 1.0)
    return {
        "path": str(path), "status": status, "engine_tid": engine_tid, "gpu_tid": gpu_tid,
        "total_steps": len(step_spans), "skipped_rounds": skipped, "rounds": rows,
        "outliers": [r for r in u_rows if r["u_pct"] > 1.0], "summary": summary, "errors": errors, "passed": passed,
    }


def print_report(report):
    """Print the acceptance summary, per-round failures, and U > 1% outliers."""
    s, st = report["summary"], report["status"]
    print(f"trace:          {report['path']}")
    parts = [f"{k}={st[k]}" for k in ("events", "dropped", "truncated", "window_start", "window_end") if k in st]
    if parts:
        print("trace.status:   " + ", ".join(parts))
    print(f"rounds:         {s['analyzed']} analyzed, {report['skipped_rounds']} skipped (no engine.device), {report['total_steps']} engine.step total")
    print(f"checks:         structure {s['struct_passed']}/{s['analyzed']}, clock {s['clock_passed']}/{s['analyzed']}")
    for err in report["errors"]:
        print(f"ERROR:          {err}")
    if s["analyzed"] > 0:
        hw = s["max_half_width_ns"]
        print(f"round dur:      median {_fmt(s['median_round_us'], '.1f', ' us')} | gpu: median {_fmt(s['median_gpu_us'], '.1f', ' us')}")
        print(f"gaps:           launch median {_fmt(s['median_launch_gap_us'], '+.1f', ' us')} | wake median {_fmt(s['median_wake_gap_us'], '+.1f', ' us')}")
        print(f"clock hw:       max {_fmt(hw, 'd', ' ns')}" + (f" ({hw / 1000:.2f} us)" if hw is not None else ""))
        print(f"unexplained U:  median {_fmt(s['median_u_us'], '.1f', ' us')} ({_fmt(s['median_u_pct'], '.3f', '%')}), "
              f"max {_fmt(s['max_u_pct'], '.3f', '%')} (step={s['max_u_step']}, max_us={_fmt(s['max_u_us'], '.1f', ' us')})")
        print(f"cpu-only U:     median {_fmt(s['median_cpu_u_us'], '.1f', ' us')} ({_fmt(s['median_cpu_u_pct'], '.3f', '%')})")
    failed = [r for r in report["rounds"] if r["failures"]]
    if failed:
        print(f"failed rounds ({len(failed)}):")
        for r in failed[:20]:
            print(f"  round={r['round_index']} step={r['step']} ts={r['ts_us']:.1f}us: {'; '.join(r['failures'])}")
        if len(failed) > 20:
            print(f"  ... ({len(failed) - 20} more failed rounds)")
    outliers = report["outliers"]
    if outliers:
        print(f"outliers (U > 1.0%, {len(outliers)} rounds):")
        for r in outliers:
            print(f"  step={r['step']} dur={r['dur_us']:.1f}us U={r['u_us']:.1f}us ({r['u_pct']:.2f}%) "
                  f"gpu={_fmt(r['gpu_us'], '.1f', 'us')} launch={_fmt(r['launch_gap_us'], '+.1f', 'us')} "
                  f"wake={_fmt(r['wake_gap_us'], '+.1f', 'us')} cpu_U={r['cpu_u_us']:.1f}us")
    else:
        print("outliers (U > 1.0%): none")
    if report["passed"]:
        print("RESULT: PASS")
    else:
        reasons = list(report["errors"])
        if s["analyzed"] > 0:
            if s["struct_passed"] != s["analyzed"]:
                reasons.append(f"structure failed on {s['analyzed'] - s['struct_passed']}/{s['analyzed']}")
            if s["clock_passed"] != s["analyzed"]:
                reasons.append(f"clock failed on {s['analyzed'] - s['clock_passed']}/{s['analyzed']}")
            if s["median_u_pct"] is None:
                reasons.append("median U% unavailable")
            elif s["median_u_pct"] >= 1.0:
                reasons.append(f"median U% {s['median_u_pct']:.3f}% >= 1.0%")
        print("RESULT: FAIL (" + "; ".join(reasons) + ")")


def print_overhead(step_ns, skip, count, expected_steps, finish_reason):
    n = len(step_ns)
    note = "" if n >= expected_steps else f" (finished early; expected {expected_steps})"
    print(f"\noverhead (steps run: {n}/{expected_steps}, finish={finish_reason}){note}")
    # Step time grows with the context (attention), so the baseline is the line through the
    # before and after medians, read at the inside segment's center (with equal segments around
    # the window, simply their mean).
    meds, centers = {}, {}
    for label, lo, hi in (("before", max(1, skip - count), skip), ("inside", skip, skip + count),
                          ("after", skip + count, skip + 2 * count)):
        seg = step_ns[lo:hi] if hi > lo else []
        if seg:
            meds[label] = statistics.median(seg) / 1000.0
            centers[label] = lo + (len(seg) - 1) / 2
            print(f"  {label:6s} (steps {lo + 1}..{lo + len(seg)}, n={len(seg)}): median {meds[label]:.1f} us")
        else:
            span = f"steps {lo + 1}..{hi}" if hi > lo else "empty"
            print(f"  {label:6s} ({span}, n=0): n/a")
    if len(meds) == 3:
        slope = (meds["after"] - meds["before"]) / (centers["after"] - centers["before"])
        base = meds["before"] + slope * (centers["inside"] - centers["before"])
        delta = meds["inside"] - base
        print(f"  delta  (inside - baseline {base:.1f} us interpolated from before/after): "
              f"{delta:+.1f} us ({(100.0 * delta / base if base > 0 else 0.0):+.2f}%)")
    else:
        print("  delta: n/a (need non-empty before, inside, and after windows)")


def run_capture(a):
    import openinfer as oi
    import qwen3_5 as model

    cfg = model.Config.from_checkpoint(a.checkpoint)
    engine = oi.Engine(
        model.trace(cfg, max_blocks=256), a.checkpoint, memory=int(a.memory_gb * (1 << 30)),
        max_seq_len=4096, max_tokens=2048, max_rows=8, state_units=a.state_units,
        prefix_cache=False, trace=oi.Trace(a.out, steps=(a.skip, a.count), gpu="step"),
    )
    prompt = [1000 + 13 * j for j in range(16)]
    max_new_tokens = a.skip + 2 * a.count + 8
    req = engine.submit(prompt, max_new_tokens)

    step_ns, finish_reason = [], None
    while finish_reason is None:
        t0 = time.perf_counter_ns()
        events = engine.step()
        step_ns.append(time.perf_counter_ns() - t0)
        for ev_req, _tok, reason in events:
            if ev_req == req and reason is not None:
                finish_reason = reason

    engine.stop_trace()
    print("engine.trace_status:", engine.trace_status())
    report = analyze(a.out)
    print_report(report)
    print_overhead(step_ns, a.skip, a.count, max_new_tokens, finish_reason)
    return report["passed"]


def main():
    ap = argparse.ArgumentParser(description="PR 3 step-level GPU timeline acceptance check.")
    ap.add_argument("checkpoint", nargs="?", help="checkpoint directory")
    ap.add_argument("--analyze", metavar="TRACE.json", help="analyze an existing trace without a GPU")
    ap.add_argument("--out", default="trace_round.json", help="output trace path (default: %(default)s)")
    ap.add_argument("--skip", type=int, default=150, help="device steps to skip before capture (default: %(default)s)")
    ap.add_argument("--count", type=int, default=100, help="device steps to capture (default: %(default)s)")
    ap.add_argument("--memory-gb", type=float, default=88, help="device memory in GiB (default: %(default)s)")
    ap.add_argument("--state-units", type=int, default=16, help="state pool units (default: %(default)s)")
    a = ap.parse_args()
    if bool(a.checkpoint) == bool(a.analyze):
        ap.error("pass either CHECKPOINT or --analyze TRACE.json")
    if a.analyze:
        report = analyze(a.analyze)
        print_report(report)
        sys.exit(0 if report["passed"] else 1)
    if a.skip < 0 or a.count <= 0:
        ap.error("--skip must be >= 0 and --count must be > 0")
    sys.exit(0 if run_capture(a) else 1)


if __name__ == "__main__":
    main()
