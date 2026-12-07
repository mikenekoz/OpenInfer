"""OpenInfer's own consistency on Qwen3.5: the same requests through different engine paths.

    python check_engine.py CHECKPOINT --prompts prompts.json [--layers N]

Each path generates the same prompts; tokens are compared with one request at a time, eager,
whole prefill, no prefix cache. Paths: CUDA Graph decode, batching, chunked prefill (a small
token budget), prefix cache hits (each prompt again after a shared prefix was cached).
"""

import argparse
import json

import openinfer as oi
import qwen3_5 as model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--layers", type=int)
    ap.add_argument("--new-tokens", type=int, default=24)
    ap.add_argument("--memory-gb", type=float, default=12)
    a = ap.parse_args()
    prompts = json.load(open(a.prompts))
    graph = model.trace(model.Config.from_checkpoint(a.checkpoint, layers=a.layers), max_blocks=64)
    n = a.new_tokens

    def engine(**kw):
        kw = {"max_tokens": 1024, "max_rows": 8, "prefix_cache": False, "decode_buckets": [], **kw}
        return oi.Engine(graph, a.checkpoint, memory=int(a.memory_gb * (1 << 30)), max_seq_len=1024, **kw)

    def one_by_one(e, ps):
        return [e.generate([p], n)[0] for p in ps]

    base = one_by_one(engine(), prompts)
    # a long shared prefix (a prompt repeated) so prefix hits cover several blocks and checkpoints
    long = [p * (200 // len(p) + 1) for p in prompts]
    base_long = one_by_one(engine(), long)

    def report(name, got, want):
        equal = [g == w for g, w in zip(got, want)]
        diff = [next(i for i, (x, y) in enumerate(zip(g, w)) if x != y) for g, w in zip(got, want) if g != w]
        print(f"{name:32s} {sum(equal)}/{len(equal)} equal" + (f", first differences at {diff}" if diff else ""))

    e = engine(decode_buckets=[1, 2, 4, 8])
    report("CUDA Graph decode", one_by_one(e, prompts), base)
    report("  (graph steps)", [[e.info()["graph_steps"] > 0]], [[True]])
    del e  # one engine on the GPU at a time
    report("batched (all at once)", engine().generate(prompts, n), base)
    report("batched + CUDA Graph", engine(decode_buckets=[1, 2, 4, 8]).generate(prompts, n), base)
    report("chunked prefill (budget 48)", one_by_one(engine(max_tokens=48), long), base_long)
    e = engine(prefix_cache=True)
    one_by_one(e, long)  # cache every prompt
    report("prefix cache hits", one_by_one(e, long), base_long)
    extended = [p + [11, 12, 13] for p in long]
    got = one_by_one(e, extended)
    del e
    report("prefix hits, extended prompts", got, one_by_one(engine(), extended))


if __name__ == "__main__":
    main()
