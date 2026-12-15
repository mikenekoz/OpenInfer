"""Compare OpenInfer's Qwen3.5 with the reference written by `hf_reference.py`.

    python compare_hf.py CHECKPOINT HF.npz --prompts prompts.json [--layers N] [--memory-gb 12]
        [--state-units N] [--dump-moe OUT.npz]

For each prompt: every layer's hidden state after prefill (relative L2 error and cosine), the
logits at the last prompt position and along HF's greedy continuation (teacher forcing: each
position is its own request with the continuation so far as prompt), and the greedy
continuation itself. Without prefix caching, so every request computes its whole prompt.

For MoE, compare each layer's selected expert sets. `--dump-moe` saves the prompt's block
inputs, routing IDs and weights, and block outputs for `hf_moe_blocks.py`.
"""

import argparse
import json

import numpy as np

from hf_moe_blocks import cos, rel, routing_agreement


def kl(p_logits, q_logits):
    """KL(P || Q) of the softmaxes, in f64."""
    p = np.exp(p_logits - p_logits.max()).astype(np.float64)
    p /= p.sum()
    lq = q_logits.astype(np.float64) - q_logits.max()
    lq -= np.log(np.exp(lq).sum())
    lp = np.log(np.maximum(p, 1e-300))
    return float((p * (lp - lq)).sum())


def run_one(engine, prompt, new_tokens, prefixes=("hidden.",)):
    """Return generated tokens, selected prefill outputs over the whole prompt, and the logits
    that gave the first token."""
    req = engine.submit(prompt, new_tokens)
    tokens, prefill, logits = [], {}, None
    while engine.pending():
        events = engine.step()
        if logits is None and (prefixes or events):
            out = engine.last_outputs()
            for k, v in out.items():
                if k.startswith(prefixes):
                    prefill.setdefault(k, []).append(v)
        for r, tok, _ in events:
            assert r == req
            if tok is not None:
                if logits is None:
                    logits = out["logits"][0]
                tokens.append(tok)
    return tokens, {k: np.concatenate(v) for k, v in prefill.items()}, logits


def report_routing(prefill, ref, p, layers):
    scores = [routing_agreement(prefill[f"moe.ids.{l}"], ref[f"{p}.moe.ids.{l}"]) for l in range(layers)]

    def show(l):
        same, overlap = scores[l]
        return f"{l} ({same:.4f}, {overlap:.4f})"

    worst_set = min(range(layers), key=lambda l: scores[l][0])
    worst_overlap = min(range(layers), key=lambda l: scores[l][1])
    print(f"  routing (equal-set fraction, mean overlap): layer {show(0)}  last {show(layers - 1)}"
          f"  worst set {show(worst_set)}  worst overlap {show(worst_overlap)}")
    if layers <= 8:
        print("   ", "  ".join(show(l) for l in range(layers)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("reference")
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--layers", type=int)
    ap.add_argument("--memory-gb", type=float, default=12)
    ap.add_argument("--state-units", type=int, help="units per state group (default: 4 * max_rows)")
    ap.add_argument("--dump-moe", metavar="OUT.npz", help="save MoE block inputs, routing and outputs")
    ap.add_argument("--eager", action="store_true", help="no CUDA Graphs")
    a = ap.parse_args()

    import openinfer as oi
    import qwen3_5 as model

    ref = np.load(a.reference)
    prompts = json.load(open(a.prompts))
    cfg = model.Config.from_checkpoint(a.checkpoint, layers=a.layers)
    if a.dump_moe and not cfg.experts:
        ap.error("--dump-moe requires a MoE checkpoint")
    graph = model.trace(cfg, max_blocks=64, debug=True)
    kv_kw = {"index": oi.NoIndex()}
    if a.state_units is not None:
        kv_kw["state_units"] = a.state_units
    kw = {"executor": oi.Serial(decode_buckets=[])} if a.eager else {}
    with oi.Engine(
        graph, a.checkpoint, memory=int(a.memory_gb * (1 << 30)), max_seq_len=1024,
        max_tokens=1024, max_rows=8, kv=oi.KVManager(**kv_kw), **kw,
    ).start() as engine:
        prefixes = ("hidden.", "moe." if a.dump_moe else "moe.ids.")
        dump = {}
        for i, prompt in enumerate(prompts):
            p = f"p{i}"
            greedy_ref = ref[f"{p}.greedy"].tolist()
            tokens, prefill, logits = run_one(engine, prompt, len(greedy_ref), prefixes)
            print(f"prompt {i} ({len(prompt)} tokens)")
            errs = []
            for l in range(cfg.layers):
                got, want = prefill[f"hidden.{l}"], ref[f"{p}.hidden.{l}"]
                errs.append((rel(got, want), cos(got, want)))
            worst = max(range(cfg.layers), key=lambda l: errs[l][0])
            print(f"  hidden: layer 0 rel {errs[0][0]:.2e}  last rel {errs[-1][0]:.2e} cos {errs[-1][1]:.6f}"
                  f"  worst layer {worst} rel {errs[worst][0]:.2e}")
            if len(errs) <= 8:
                print("   ", " ".join(f"{e:.1e}" for e, _ in errs))
            if cfg.experts:
                report_routing(prefill, ref, p, cfg.layers)
            if a.dump_moe:
                dump.update({f"{p}.{k}": v for k, v in prefill.items() if k.startswith("moe.")})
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
                _, _, got = run_one(engine, prompt + greedy_ref[:k], 1, prefixes=())
                want = forced[k]
                kls.append(kl(want, got))
                if got.argmax() != want.argmax():
                    top2 = np.sort(want)[-2:]
                    flips.append((k, float(top2[1] - top2[0])))
            print(f"  forced: max KL {max(kls):.2e} mean KL {np.mean(kls):.2e}; top1 flips {flips or 'none'}"
                  " (position, HF top1-top2 margin)")
        if a.dump_moe:
            np.savez(a.dump_moe, **dump)
            print(f"wrote {len(dump)} arrays to {a.dump_moe}")
        info = engine.info()
    print(f"graph steps {info['graph_steps']}, eager steps {info['eager_steps']}")


if __name__ == "__main__":
    main()
