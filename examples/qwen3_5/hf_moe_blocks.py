"""Compare HF's MoE blocks on the prompt inputs saved by compare_hf.py --dump-moe.

    python hf_moe_blocks.py CHECKPOINT OURS.npz [--layers N]

Routing uses each block's bf16 gate. Both expert comparisons use OpenInfer's ids and
weights, with HF float32 as the reference. Only the current layer's weights live on GPU.
max_weight_diff compares weights by expert id on matching sets. max_margin is the largest
HF probability gap at the top-k cutoff on mismatched sets.
"""

import argparse
import copy
import json
from pathlib import Path

import numpy as np


def token_overlap(ids, hf_ids):
    """Fraction of HF's k distinct experts present in each OpenInfer row."""
    if ids.shape != hf_ids.shape:
        raise ValueError(f"routing shapes differ: {ids.shape} and {hf_ids.shape}")
    present = (hf_ids[:, :, None] == ids[:, None, :]).any(axis=2)
    return present.mean(axis=1)


def routing_agreement(ids, hf_ids):
    overlap = token_overlap(ids, hf_ids)
    return float((overlap == 1).mean()), float(overlap.mean())


def matched_weight_diff(ids, weights, hf_ids, hf_weights):
    """Maximum absolute weight difference on identical expert sets, or NaN if none."""
    same = token_overlap(ids, hf_ids) == 1
    if not same.any():
        return np.nan
    ours = np.take_along_axis(weights[same], ids[same].argsort(axis=1), axis=1)
    hf = np.take_along_axis(hf_weights[same], hf_ids[same].argsort(axis=1), axis=1)
    return float(np.abs(ours - hf).max())


def rel(a, b):
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-6))


def cos(a, b):
    return float((a * b).sum() / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-12))


def load_block(checkpoint, cfg, weight_map, layer):
    import torch
    from safetensors import safe_open
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeSparseMoeBlock

    with torch.device("meta"):
        block = Qwen3_5MoeSparseMoeBlock(cfg)
    prefix = f"model.language_model.layers.{layer}.mlp."
    shards = {}
    for name in block.state_dict():
        shards.setdefault(weight_map[prefix + name], []).append(name)
    state = {}
    for shard, names in shards.items():
        with safe_open(checkpoint / shard, framework="pt", device=0) as f:
            for name in names:
                state[name] = f.get_tensor(prefix + name)
    block.load_state_dict(state, assign=True)
    return block.eval()


def expert_output(block, x, ids, weights):
    routed = block.experts(x, ids, weights)
    shared = block.shared_expert_gate(x).sigmoid() * block.shared_expert(x)
    return routed + shared


def compare(block, block_f32, dump, prompt, layer):
    import torch

    prefix = f"p{prompt}.moe."
    x = torch.as_tensor(dump[f"{prefix}in.{layer}"], device="cuda", dtype=torch.bfloat16)
    ids = dump[f"{prefix}ids.{layer}"]
    weights = dump[f"{prefix}weights.{layer}"]
    logits, hf_weights, hf_ids = block.gate(x)
    hf_ids = hf_ids.cpu().numpy()
    overlap = token_overlap(ids, hf_ids)
    different = overlap < 1
    margin = np.nan
    if different.any():
        k = ids.shape[1]
        top = logits.float().softmax(dim=-1).topk(k + 1).values
        gaps = (top[:, k - 1] - top[:, k]).cpu().numpy()
        margin = float(gaps[different].max())
    diff = matched_weight_diff(ids, weights, hf_ids, hf_weights.float().cpu().numpy())

    ids_gpu = torch.as_tensor(ids, device="cuda", dtype=torch.long)
    weights_gpu = torch.as_tensor(weights, device="cuda", dtype=torch.float32)
    hf = expert_output(block, x, ids_gpu, weights_gpu.bfloat16()).float().cpu().numpy()
    truth = expert_output(block_f32, x.float(), ids_gpu, weights_gpu).cpu().numpy()
    ours = dump[f"{prefix}out.{layer}"]
    return dict(set_equal=float((~different).mean()), overlap=float(overlap.mean()),
                max_weight_diff=diff, max_margin=margin, ours_rel=rel(ours, truth), ours_cos=cos(ours, truth),
                hf_rel=rel(hf, truth), hf_cos=cos(hf, truth))


def print_worst(rows):
    print("worst across all prompts and layers")
    for name in next(iter(rows.values())):
        eligible = [key for key, scores in rows.items() if not np.isnan(scores[name])]
        if not eligible:
            print(f"  {name}: n/a")
            continue
        choose = min if name in ("set_equal", "overlap", "ours_cos", "hf_cos") else max
        prompt, layer = choose(eligible, key=lambda key: rows[key][name])
        print(f"  {name} {rows[prompt, layer][name]:.7g}  prompt {prompt} layer {layer}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("ours")
    ap.add_argument("--layers", type=int)
    a = ap.parse_args()

    import torch
    from transformers import AutoConfig

    cfg = AutoConfig.from_pretrained(a.checkpoint).text_config
    cfg._experts_implementation = "eager"
    torch.set_float32_matmul_precision("highest")
    with (a.checkpoint / "model.safetensors.index.json").open() as f:
        weight_map = json.load(f)["weight_map"]
    with np.load(a.ours) as dump, torch.inference_mode():
        prompts = sum(k.endswith(".moe.in.0") for k in dump.files)
        dumped_layers = sum(k.startswith("p0.moe.in.") for k in dump.files)
        layers = dumped_layers if a.layers is None else a.layers
        if not 1 <= layers <= dumped_layers:
            ap.error(f"requested {layers} layers, dump contains {dumped_layers}")
        rows = {}
        for layer in range(layers):
            block = load_block(a.checkpoint, cfg, weight_map, layer)
            block_f32 = copy.deepcopy(block).float()
            block.bfloat16()
            for i in range(prompts):
                scores = compare(block, block_f32, dump, i, layer)
                rows[i, layer] = scores
                metrics = "  ".join(f"{name} {v:.7g}" if not np.isnan(v) else f"{name} n/a"
                                    for name, v in scores.items())
                print(f"prompt {i} layer {layer:2}  {metrics}", flush=True)
            del block, block_f32
        print_worst(rows)


if __name__ == "__main__":
    main()
