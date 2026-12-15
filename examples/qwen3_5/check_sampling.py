"""The sampler on the real model: reproducible seeds, batch independence, logprobs, speed.

    python check_sampling.py CHECKPOINT --prompts align_prompts.json
"""

import argparse
import json
import math
import time

import openinfer as oi
import qwen3_5 as model

QWEN = dict(temperature=0.6, top_p=0.95, top_k=20)  # Qwen's recommended thinking defaults


def run(engine, jobs):
    """`jobs`: (prompt, max_new_tokens, sampling kwargs); returns each job's [(token, logprobs)]."""
    ids = [engine.submit(p, n, **kw) for p, n, kw in jobs]
    out = {i: [] for i in ids}
    while engine.pending():
        for req, token, finish, lps in engine.step_detailed():
            if token is not None:
                out[req].append((token, lps))
    return [out[i] for i in ids]


def tokens(rows):
    return [t for t, _ in rows]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("--prompts", required=True)
    a = ap.parse_args()
    prompts = json.load(open(a.prompts))
    graph = model.trace(model.Config.from_checkpoint(a.checkpoint), max_blocks=64)
    with oi.Engine(
        graph, a.checkpoint, memory=24 << 30, max_seq_len=1024, max_tokens=1024, max_rows=8,
        kv=oi.KVManager(state_units=32),
    ).start() as engine:
        p = prompts[0]

        seeded = dict(QWEN, seed=42)
        first, again = run(engine, [(p, 48, seeded)]), run(engine, [(p, 48, seeded)])
        other = run(engine, [(p, 48, dict(QWEN, seed=43))])
        print(f"same seed twice: {'equal' if tokens(first[0]) == tokens(again[0]) else 'DIFFERENT'}; "
              f"another seed: {'different' if tokens(other[0]) != tokens(first[0]) else 'equal (unlikely)'}")

        # the same seeded request alone and among others (other rows change the GEMM shapes, so a token
        # may legitimately differ where logits nearly tie; report where)
        batch = run(engine, [(q, 48, dict(QWEN, seed=100 + i)) for i, q in enumerate(prompts)] + [(p, 48, seeded)])
        same = tokens(batch[-1]) == tokens(first[0])
        diff = next((i for i, (x, y) in enumerate(zip(tokens(batch[-1]), tokens(first[0]))) if x != y), None)
        print(f"alone vs in a batch of {len(batch)}: {'equal' if same else f'first difference at token {diff}'}")

        # greedy equals temperature 0 with any filters; logprobs are consistent
        greedy = run(engine, [(p, 24, dict(top_logprobs=5)), (p, 24, dict(top_k=7, top_p=0.5, seed=9))])
        print(f"greedy with and without filters: {'equal' if tokens(greedy[0]) == tokens(greedy[1]) else 'DIFFERENT'}")
        ok = True
        for token, (chosen, top) in greedy[0]:
            ok &= top[0][0] == token and abs(top[0][1] - chosen) < 1e-6
            ok &= all(x[1] >= y[1] for x, y in zip(top, top[1:]))
            ok &= sum(math.exp(lp) for _, lp in top) <= 1.0 + 1e-5
        print(f"greedy logprobs: chosen = top-1, sorted, mass <= 1: {'yes' if ok else 'NO'}")
        sampled = run(engine, [(p, 24, dict(QWEN, seed=5, top_logprobs=3))])[0]
        print(f"sampled logprobs (first 5): {[(t, round(c, 3)) for t, (c, _) in sampled[:5]]}")

        # speed: one request, 256 decode tokens
        for name, kw in [("greedy", {}), ("qwen defaults", dict(QWEN, seed=1)), ("logprobs 20", dict(top_logprobs=20))]:
            t0 = time.perf_counter()
            n = len(run(engine, [(p, 256, kw)])[0])
            dt = time.perf_counter() - t0
            print(f"{name:14s} {n} tokens in {dt:.2f} s: {n / dt:.0f} tokens/s")
        print(engine.info()["graph_steps"], "graph steps")


if __name__ == "__main__":
    main()
