"""Compare OpenInfer's Qwen3.5 with the reference written by `hf_reference.py`.

    python compare_hf.py CHECKPOINT HF.npz --prompts prompts.json [--layers N] [--memory-gb 12]

For each prompt: every layer's hidden state after prefill (relative L2 error and cosine), the
logits at the last prompt position and along HF's greedy continuation (teacher forcing: each
position is its own request with the continuation so far as prompt), and the greedy
continuation itself. Without prefix caching, so every request computes its whole prompt.
"""

import argparse
import json

import numpy as np

import openinfer as oi
import qwen3_5 as model


def rel(a, b):
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-6))


def cos(a, b):
    return float((a * b).sum() / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-12))


def kl(p_logits, q_logits):
    """KL(P || Q) of the softmaxes, in f64."""
    p = np.exp(p_logits - p_logits.max()).astype(np.float64)
    p /= p.sum()
    lq = q_logits.astype(np.float64) - q_logits.max()
    lq -= np.log(np.exp(lq).sum())
    lp = np.log(np.maximum(p, 1e-300))
    return float((p * (lp - lq)).sum())


def run_one(engine, prompt, new_tokens):
    """Generate `new_tokens` from `prompt` alone in the engine. Returns the tokens, every layer's
    hidden state over the whole prompt (a prompt longer than a checkpoint stride is prefilled in
    several steps) and the logits that gave the first token."""
    req = engine.submit(prompt, new_tokens)
    tokens, hidden, logits = [], {}, None
    while engine.pending():
        events = engine.step()
        out = engine.last_outputs()
        if logits is None:
            for k, v in out.items():
                if k.startswith("hidden."):
                    hidden.setdefault(k, []).append(v)
        for r, tok, _ in events:
            assert r == req
            if tok is not None:
                if logits is None:
                    logits = out["logits"][0]
                tokens.append(tok)
    return tokens, {k: np.concatenate(v) for k, v in hidden.items()}, logits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("reference")
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--layers", type=int)
    ap.add_argument("--memory-gb", type=float, default=12)
    ap.add_argument("--eager", action="store_true", help="no CUDA Graphs")
    a = ap.parse_args()
    ref = np.load(a.reference)
    prompts = json.load(open(a.prompts))
    cfg = model.Config.from_checkpoint(a.checkpoint, layers=a.layers)
    graph = model.trace(cfg, max_blocks=64, debug=True)
    kw = {"decode_buckets": []} if a.eager else {}
    engine = oi.Engine(graph, a.checkpoint, memory=int(a.memory_gb * (1 << 30)), max_seq_len=1024,
                       max_tokens=1024, max_rows=8, prefix_cache=False, **kw)

    for i, prompt in enumerate(prompts):
        p = f"p{i}"
        greedy_ref = ref[f"{p}.greedy"].tolist()
        tokens, hidden, logits = run_one(engine, prompt, len(greedy_ref))
        print(f"prompt {i} ({len(prompt)} tokens)")
        errs = [(rel(hidden[f"hidden.{l}"], ref[f"{p}.hidden.{l}"]), cos(hidden[f"hidden.{l}"], ref[f"{p}.hidden.{l}"]))
                for l in range(cfg.layers)]
        worst = max(range(cfg.layers), key=lambda l: errs[l][0])
        print(f"  hidden: layer 0 rel {errs[0][0]:.2e}  last rel {errs[-1][0]:.2e} cos {errs[-1][1]:.6f}"
              f"  worst layer {worst} rel {errs[worst][0]:.2e}")
        if len(errs) <= 8:
            print("   ", " ".join(f"{e:.1e}" for e, _ in errs))
        got, want = logits, ref[f"{p}.logits"][-1]
        print(f"  last logits: rel {rel(got, want):.2e} max abs {np.abs(got - want).max():.3f}"
              f" KL {kl(want, got):.2e} top1 {int(got.argmax())} vs {int(want.argmax())}")
        same = next((k for k, (x, y) in enumerate(zip(tokens, greedy_ref)) if x != y), len(greedy_ref))
        print(f"  greedy: {same}/{len(greedy_ref)} tokens equal" + ("" if same == len(greedy_ref) else
              f" (first difference at {same}: {tokens[same]} vs {greedy_ref[same]})"))

        # teacher forcing along HF's continuation
        forced = ref[f"{p}.forced"]
        kls, flips = [], []
        for k in range(len(greedy_ref)):
            _, _, got = run_one(engine, prompt + greedy_ref[:k], 1)
            want = forced[k]
            kls.append(kl(want, got))
            if got.argmax() != want.argmax():
                top2 = np.sort(want)[-2:]
                flips.append((k, float(top2[1] - top2[0])))
        print(f"  forced: max KL {max(kls):.2e} mean KL {np.mean(kls):.2e}; top1 flips {flips or 'none'}"
              " (position, HF top1-top2 margin)")
    info = engine.info()
    print(f"graph steps {info['graph_steps']}, eager steps {info['eager_steps']}")


if __name__ == "__main__":
    main()
