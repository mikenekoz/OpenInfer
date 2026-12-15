"""Acceptance check and overhead comparison for OpenInfer's GPU timeline (docs/design.md 7.8).

Runs Qwen3.5-35B-A3B B=1 greedy decode with a GPU trace capture (`--gpu {step,layer,op}`),
prints the `oi.summarize_trace` report (including stage and op tables at layer/op detail),
and checks the capture against docs/design.md 7.8:
  1. Capture quality: dropped == 0, truncated == 0, unknown_events == 0, unmatched_gpu_steps == 0.
  2. Execution mode: decode rounds > 0 and gpu.eager_steps == 0.
  3. Clock alignment: gpu.clock present with max_half_width_ns < 50_000, and launch/wake gaps >= -tol
     with tol = max(2 * max_half_width_ns, 50_000).
  4. Unexplained time: gpu.unexplained_pct.p50 < 1.0%.

Also reports in-run capture overhead from `Engine.step()` wall times; `--times` saves per-step
wall times so `--compare` can measure cross-run overhead between detail levels without a GPU.

Usage:
    python trace_round.py CHECKPOINT [--gpu {step,layer,op}] [--out trace_round.json]
                                     [--times times.json] [--skip 150] [--count 100]
                                     [--memory-gb 88] [--state-units 16]
    python trace_round.py --analyze TRACE.json
    python trace_round.py --compare A.json B.json
"""

import argparse
import json
import os
import statistics
import sys
import time

import openinfer as oi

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


def check_trace(path) -> bool:
    summary = oi.summarize_trace(path)
    text = str(summary)
    print(text, end="" if text.endswith("\n") else "\n")

    q, gpu = summary["quality"], summary["gpu"]
    clock = q["clock"]
    failures = [f"{k}={q[k]}" for k in ("dropped", "truncated", "unknown_events", "unmatched_gpu_steps") if q[k] != 0]
    if summary["rounds"]["decode"]["count"] <= 0:
        failures.append("decode rounds == 0")
    if gpu is None:
        failures.append("missing gpu summary")
    else:
        if gpu["eager_steps"] != 0:
            failures.append(f"gpu.eager_steps={gpu['eager_steps']}")
        if gpu["unexplained_pct"]["p50"] >= 1.0:
            failures.append(f"gpu.unexplained_pct.p50={gpu['unexplained_pct']['p50']:.3f}% >= 1.0%")
    if clock is None:
        failures.append("missing gpu.clock")
    else:
        hw = clock["max_half_width_ns"]
        if hw >= MAX_HALF_WIDTH_NS:
            failures.append(f"max_half_width_ns={hw} >= {MAX_HALF_WIDTH_NS}")
        tol = max(2 * hw, MIN_TOL_NS)
        if gpu is not None:
            if gpu["launch_gap_ns"]["count"] == 0 or gpu["launch_gap_ns"]["min"] < -tol:
                failures.append(f"launch_gap_ns.min={gpu['launch_gap_ns']['min']} < -{tol}")
            if gpu["wake_gap_ns"]["count"] == 0 or gpu["wake_gap_ns"]["min"] < -tol:
                failures.append(f"wake_gap_ns.min={gpu['wake_gap_ns']['min']} < -{tol}")

    if failures:
        print("RESULT: FAIL (" + "; ".join(failures) + ")")
        return False
    print("RESULT: PASS")
    return True


def print_overhead(step_ns, skip, count, expected_steps, finish_reason):
    """Compare inside-window step wall times against a linear baseline from before/after windows."""
    n = len(step_ns)
    note = "" if n >= expected_steps else f" (finished early; expected {expected_steps})"
    print(f"\noverhead (steps run: {n}/{expected_steps}, finish={finish_reason}){note}")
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


def _load_times(path):
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict) or not isinstance(data.get("step_ns"), list):
        raise ValueError(f"{path}: expected JSON object with 'step_ns' list")
    for key in ("skip", "count"):
        if not _is_int(data.get(key)):
            raise ValueError(f"{path}: missing integer {key!r}")
    return data


def _resolve_trace_path(times_path, trace_path):
    if not isinstance(trace_path, str) or not trace_path:
        return None
    if os.path.isfile(trace_path):
        return trace_path
    if not os.path.isabs(trace_path):
        rel = os.path.join(os.path.dirname(times_path), trace_path)
        if os.path.isfile(rel):
            return rel
    return None


def _load_graph_us_by_step(path):
    with open(path, encoding="utf-8") as f:
        events = json.load(f).get("traceEvents")
    if not isinstance(events, list):
        raise ValueError(f"{path}: missing 'traceEvents' list")
    gpu_tid = None
    for ev in events:
        if (ev.get("ph") == "M" and ev.get("name") == "thread_name"
                and (ev.get("args") or {}).get("name") == "gpu stream 0"):
            gpu_tid = ev.get("tid")
            break
    if gpu_tid is None:
        raise ValueError(f"{path}: missing 'gpu stream 0' thread_name metadata event")
    by_step = {}
    for ev in events:
        name = ev.get("name") or ""
        if ev.get("ph") == "X" and ev.get("tid") == gpu_tid and (name == "gpu.graph" or name.startswith("gpu.graph ")):
            args = ev.get("args") or {}
            if _is_int(args.get("step")) and "group" not in args and "node" not in args:
                by_step.setdefault(args["step"], []).append(_ns(ev["dur"]) / 1000.0)
    return {step: durs[0] for step, durs in by_step.items() if len(durs) == 1}


def _diff_stats(a_us, b_us):
    diffs_us = [b - a for a, b in zip(a_us, b_us)]
    diffs_pct = [100.0 * (b - a) / a for a, b in zip(a_us, b_us) if a > 0]
    return {
        "n": len(a_us),
        "median_a_us": _med(a_us),
        "median_b_us": _med(b_us),
        "median_diff_us": _med(diffs_us),
        "mean_diff_us": statistics.mean(diffs_us) if diffs_us else None,
        "median_diff_pct": _med(diffs_pct),
        "mean_diff_pct": statistics.mean(diffs_pct) if diffs_pct else None,
    }


def compare_runs(path_a, path_b) -> dict:
    a, b = _load_times(path_a), _load_times(path_b)
    skip, count = a["skip"], a["count"]
    if (b["skip"], b["count"]) != (skip, count):
        raise ValueError(
            f"window mismatch: {path_a} has skip={skip}, count={count} "
            f"vs {path_b} skip={b['skip']}, count={b['count']}"
        )
    seg_a, seg_b = a["step_ns"][skip : skip + count], b["step_ns"][skip : skip + count]
    n = min(len(seg_a), len(seg_b))
    if n == 0:
        raise ValueError(f"no window steps in range {skip + 1}..{skip + count}")
    wall = _diff_stats([v / 1000.0 for v in seg_a[:n]], [v / 1000.0 for v in seg_b[:n]])

    trace_a = _resolve_trace_path(path_a, a.get("trace"))
    trace_b = _resolve_trace_path(path_b, b.get("trace"))
    gpu, gpu_steps, missing_traces = None, [], []
    if trace_a is None:
        missing_traces.append(str(a.get("trace") or f"<unset in {path_a}>"))
    if trace_b is None:
        missing_traces.append(str(b.get("trace") or f"<unset in {path_b}>"))
    if not missing_traces:
        graph_a, graph_b = _load_graph_us_by_step(trace_a), _load_graph_us_by_step(trace_b)
        gpu_steps = sorted(s for s in graph_a if s in graph_b)
        if gpu_steps:
            gpu = _diff_stats([graph_a[s] for s in gpu_steps], [graph_b[s] for s in gpu_steps])

    return {
        "a": {"path": str(path_a), "gpu": a.get("gpu", "unknown"), "trace": a.get("trace")},
        "b": {"path": str(path_b), "gpu": b.get("gpu", "unknown"), "trace": b.get("trace")},
        "skip": skip, "count": count, "wall": wall,
        "gpu": gpu, "gpu_steps": gpu_steps, "missing_traces": missing_traces,
    }


def print_compare(comp):
    a, b = comp["a"], comp["b"]
    skip, count, wall = comp["skip"], comp["count"], comp["wall"]
    print(f"A: {a['path']} (gpu={a['gpu']}, skip={skip}, count={count}, trace={a['trace']})")
    print(f"B: {b['path']} (gpu={b['gpu']}, skip={skip}, count={count}, trace={b['trace']})")
    print(f"engine.step (steps {skip + 1}..{skip + wall['n']}, n={wall['n']}):")
    print(f"  median: A (gpu={a['gpu']}) {_fmt(wall['median_a_us'], '.1f', ' us')} | "
          f"B (gpu={b['gpu']}) {_fmt(wall['median_b_us'], '.1f', ' us')}")
    print(f"  B - A:  median {_fmt(wall['median_diff_us'], '+.2f', ' us')} ({_fmt(wall['median_diff_pct'], '+.2f', '%')}), "
          f"mean {_fmt(wall['mean_diff_us'], '+.2f', ' us')} ({_fmt(wall['mean_diff_pct'], '+.2f', '%')})")
    if comp["missing_traces"]:
        print(f"gpu.graph: skipped (missing trace: {', '.join(comp['missing_traces'])})")
    elif comp["gpu"] is None:
        print("gpu.graph: skipped (no matching args.step spans)")
    else:
        gpu, steps = comp["gpu"], comp["gpu_steps"]
        print(f"gpu.graph (args.step {steps[0]}..{steps[-1]}, n={gpu['n']}):")
        print(f"  median: A (gpu={a['gpu']}) {_fmt(gpu['median_a_us'], '.2f', ' us')} | "
              f"B (gpu={b['gpu']}) {_fmt(gpu['median_b_us'], '.2f', ' us')}")
        print(f"  B - A:  median {_fmt(gpu['median_diff_us'], '+.2f', ' us')} ({_fmt(gpu['median_diff_pct'], '+.2f', '%')}), "
              f"mean {_fmt(gpu['mean_diff_us'], '+.2f', ' us')} ({_fmt(gpu['mean_diff_pct'], '+.2f', '%')})")


def run_capture(a):
    import qwen3_5 as model

    cfg = model.Config.from_checkpoint(a.checkpoint)
    desc = oi.Engine(
        model.trace(cfg, max_blocks=256), a.checkpoint, memory=int(a.memory_gb * (1 << 30)),
        max_seq_len=4096, max_tokens=2048, max_rows=8,
        kv=oi.KVManager(state_units=a.state_units, index=oi.NoIndex()),
        trace=oi.Trace(a.out, steps=(a.skip, a.count), gpu=a.gpu),
    )
    prompt = [1000 + 13 * j for j in range(16)]
    max_new_tokens = a.skip + 2 * a.count + 8
    step_ns, finish_reason = [], None
    with desc.start() as engine:
        req = engine.submit(prompt, max_new_tokens)
        while finish_reason is None:
            t0 = time.perf_counter_ns()
            events = engine.step()
            step_ns.append(time.perf_counter_ns() - t0)
            for ev_req, _tok, reason in events:
                if ev_req == req and reason is not None:
                    finish_reason = reason

        engine.stop_trace()
        status = engine.trace_status()
    if a.times:
        with open(a.times, "w", encoding="utf-8") as f:
            json.dump({
                "gpu": a.gpu, "skip": a.skip, "count": a.count,
                "trace": a.out, "step_ns": step_ns,
            }, f, indent=2)
            f.write("\n")
    print("engine.trace_status:", status)
    passed = check_trace(a.out)
    print_overhead(step_ns, a.skip, a.count, max_new_tokens, finish_reason)
    return passed


def main():
    ap = argparse.ArgumentParser(description="GPU timeline acceptance check and layer/op breakdown.")
    ap.add_argument("checkpoint", nargs="?", help="checkpoint directory")
    ap.add_argument("--analyze", metavar="TRACE.json", help="analyze an existing trace without a GPU")
    ap.add_argument("--compare", nargs=2, metavar=("A.json", "B.json"),
                    help="compare two --times JSON files without a GPU")
    ap.add_argument("--gpu", choices=("step", "layer", "op"), default="step",
                    help="GPU trace detail level for capture (default: %(default)s)")
    ap.add_argument("--out", default="trace_round.json", help="output trace path (default: %(default)s)")
    ap.add_argument("--times", metavar="PATH", help="write per-step wall times JSON to PATH after capture")
    ap.add_argument("--skip", type=int, default=150, help="device steps to skip before capture (default: %(default)s)")
    ap.add_argument("--count", type=int, default=100, help="device steps to capture (default: %(default)s)")
    ap.add_argument("--memory-gb", type=float, default=88, help="device memory in GiB (default: %(default)s)")
    ap.add_argument("--state-units", type=int, default=16, help="state pool units (default: %(default)s)")
    a = ap.parse_args()
    if sum((bool(a.checkpoint), bool(a.analyze), bool(a.compare))) != 1:
        ap.error("pass exactly one of CHECKPOINT, --analyze TRACE.json, or --compare A.json B.json")
    if a.times and not a.checkpoint:
        ap.error("--times can only be used with a CHECKPOINT capture run")
    if a.analyze:
        sys.exit(0 if check_trace(a.analyze) else 1)
    if a.compare:
        print_compare(compare_runs(a.compare[0], a.compare[1]))
        sys.exit(0)
    if a.skip < 0 or a.count <= 0:
        ap.error("--skip must be >= 0 and --count must be > 0")
    sys.exit(0 if run_capture(a) else 1)


if __name__ == "__main__":
    main()
