"""Throughput of a Qwen3.5 checkpoint on OpenInfer: greedy decode at a few batch sizes (distinct
prompts, so MoE requests route to different experts) and one long prefill.

    python bench.py CHECKPOINT [--memory-gb 88] [--state-units 80]
"""

import argparse
import time

import openinfer as oi
import qwen3_5 as model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("--memory-gb", type=float, default=88)
    ap.add_argument("--state-units", type=int, default=80)
    a = ap.parse_args()
    cfg = model.Config.from_checkpoint(a.checkpoint)
    with oi.Engine(
        model.trace(cfg, max_blocks=256), a.checkpoint, memory=int(a.memory_gb * (1 << 30)),
        max_seq_len=4096, max_tokens=2048, max_rows=64,
        kv=oi.KVManager(state_units=a.state_units, index=oi.NoIndex()),
    ).start() as e:
        prompts = [[1000 + 97 * i + 13 * j for j in range(16)] for i in range(64)]
        for b in (1, 16, 64):
            e.generate(prompts[:b], 8)  # warm up this bucket
            t = time.perf_counter()
            n = sum(len(o) for o in e.generate(prompts[:b], 129))
            dt = time.perf_counter() - t
            print(f"decode B={b:2d}: {n / dt:7.1f} tok/s total, {n / b / dt:6.1f} tok/s per request")
        long = list(range(1000, 3048))
        e.generate([long[:64]], 1)
        t = time.perf_counter()
        e.generate([long], 1)
        dt = time.perf_counter() - t
        print(f"prefill {len(long)} tokens: {len(long) / dt:7.1f} tok/s ({dt * 1000:.0f} ms)")


if __name__ == "__main__":
    main()
