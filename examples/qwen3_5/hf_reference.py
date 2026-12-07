"""Reference outputs of Qwen3.5 from HuggingFace transformers, for comparing with OpenInfer.

Runs in its own environment (torch + transformers, no openinfer): the GPU cannot hold both
models, so this writes everything to an .npz and exits; `compare_hf.py` runs OpenInfer and
compares.

    python hf_reference.py CHECKPOINT OUT.npz --prompts prompts.json [--layers N] [--recurrent]
        [--new-tokens 32]

`prompts.json`: a list of token id lists. For each prompt `i` the file holds
- `p{i}.hidden.{l}` [L, hidden] f32: the output of decoder layer l (the residual stream),
- `p{i}.logits` [L, vocab] f32: the logits at every prompt position,
- `p{i}.greedy` [new_tokens] i64: the greedy continuation (cached decoding),
- `p{i}.forced` [new_tokens, vocab] f32: the logits at each step of that continuation, computed
  from the whole sequence at once (teacher forcing on HF's own tokens).

`--recurrent` runs prefill through the token-by-token gated delta rule, as OpenInfer does,
instead of HF's chunked algorithm; `--layers N` keeps only the first N layers; `--f32` runs in float32,
the ground truth against which both bf16 implementations' errors are measured.
"""

import argparse
import json

import numpy as np
import torch
from transformers import AutoConfig
from transformers.models.qwen3_5 import modeling_qwen3_5 as qm


def load(path: str, layers: int | None, dtype=torch.bfloat16):
    cfg = AutoConfig.from_pretrained(path).text_config
    if layers is not None:
        cfg.num_hidden_layers = layers
        cfg.layer_types = cfg.layer_types[:layers]
    model = qm.Qwen3_5ForCausalLM.from_pretrained(
        path, config=cfg, dtype=dtype, attn_implementation="eager",
        key_mapping={r"^model\.language_model\.": "model."},
    )
    return model.cuda().eval()


def use_recurrent_prefill():
    def recurrent(query, key, value, g, beta, initial_state=None, output_final_state=False,
                  use_qk_l2norm_in_kernel=False, **kwargs):
        kwargs.pop("chunk_size", None)
        return qm.torch_recurrent_gated_delta_rule(
            query, key, value, g=g, beta=beta, initial_state=initial_state,
            output_final_state=output_final_state, use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel, **kwargs)

    qm.torch_chunk_gated_delta_rule = recurrent


@torch.no_grad()
def run(model, prompt: list[int], new_tokens: int) -> dict:
    out, hidden = {}, {}
    hooks = [layer.register_forward_hook(lambda m, a, o, i=i: hidden.__setitem__(i, o[0] if isinstance(o, tuple) else o))
             for i, layer in enumerate(model.model.layers)]
    ids = torch.tensor([prompt], device="cuda")
    logits = model(ids).logits[0]
    for h in hooks:
        h.remove()
    for i, h in sorted(hidden.items()):
        out[f"hidden.{i}"] = h[0].float().cpu().numpy()
    out["logits"] = logits.float().cpu().numpy()

    greedy = model.generate(ids, max_new_tokens=new_tokens, do_sample=False, top_k=None, top_p=None,
                            temperature=None)[0, len(prompt):]
    out["greedy"] = greedy.cpu().numpy()
    full = torch.cat([ids[0], greedy])[None]
    out["forced"] = model(full).logits[0, len(prompt) - 1:-1].float().cpu().numpy()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("out")
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--layers", type=int)
    ap.add_argument("--recurrent", action="store_true")
    ap.add_argument("--new-tokens", type=int, default=32)
    ap.add_argument("--f32", action="store_true", help="run in float32: the ground truth for both")
    a = ap.parse_args()
    if a.recurrent:
        use_recurrent_prefill()
    model = load(a.checkpoint, a.layers, torch.float32 if a.f32 else torch.bfloat16)
    arrays = {}
    for i, prompt in enumerate(json.load(open(a.prompts))):
        for k, v in run(model, prompt, a.new_tokens).items():
            arrays[f"p{i}.{k}"] = v
    np.savez(a.out, **arrays)
    print(f"wrote {len(arrays)} arrays to {a.out}")


if __name__ == "__main__":
    main()
