"""Qwen3.5 on OpenInfer, laid out the way a user's model folder is:

    qwen3_5/
      kernel/*.cu     one op per file; the framework compiles each with nvcc
      qwen3_5.py      this file: declare ops, define the model, choose components, run

Work in progress: only the ops written so far are here, and `Smoke` below is a stand-in that
strings them together until the full model (attention, linear attention, MLP, vision encoder)
and `oi.Engine` exist. Run `python qwen3_5.py` to trace it, validate the graph and compile
the ops (needs nvcc and a GPU).
"""

import openinfer as oi

BF16 = oi.bf16

# ---------------------------------------------------------------------------
# ops: one source file each; paths are relative to this file

rmsnorm = oi.register_op(
    "rmsnorm_bf16", source="kernel/rmsnorm.cu",
    inputs=[BF16, BF16], outputs=[BF16],
    attrs=oi.Attrs(eps=oi.f32, weight_offset_one=oi.i32),
)
# the sum may be written over the first operand (the residual stream)
add = oi.register_op("add_bf16", source="kernel/add.cu", inputs=[BF16, BF16], outputs=[BF16], inplace={0: 0})
silu_mul = oi.register_op(
    "silu_mul_bf16", source="kernel/silu_mul.cu", inputs=[BF16], outputs=[BF16],
    shape=lambda gu: [gu[:-1] + [gu[-1] // 2]],
)
embedding = oi.register_op(
    "embedding_bf16", source="kernel/embedding.cu", inputs=[oi.i32, BF16], outputs=[BF16],
    shape=lambda ids, table: [[ids[0], table[1]]],
)
argmax = oi.register_op(
    "argmax_bf16", source="kernel/argmax.cu", inputs=[BF16], outputs=[oi.i32],
    shape=lambda logits: [logits[:-1]],
)

# ---------------------------------------------------------------------------
# model


class RMSNorm(oi.Module):
    def __init__(self, hidden: int, eps: float = 1e-6):
        self.weight = oi.Parameter([hidden], BF16)
        self.eps = eps

    def forward(self, x):
        # Qwen3.5 stores zero-centered norm weights: y = x / rms(x) * (1 + w)
        return rmsnorm(x, self.weight, eps=self.eps, weight_offset_one=1)


class Smoke(oi.Module):
    """Stand-in model: embed, a few norm + residual blocks, greedy pick over a slice of the
    hidden state (no lm_head yet)."""

    def __init__(self, vocab: int = 248320, hidden: int = 2560, layers: int = 2):
        self.embed_tokens = oi.Parameter([vocab, hidden], BF16, name="model.language_model.embed_tokens.weight")
        self.norms = oi.ModuleList(RMSNorm(hidden) for _ in range(layers))
        self.final_norm = RMSNorm(hidden)

    def forward(self, ids):
        h = embedding(ids, self.embed_tokens)
        for norm in self.norms:
            h = add(h, norm(h))
        # treat h as [gate | up] to exercise silu_mul
        return {"next_ids": argmax(self.final_norm(h)), "mlp": silu_mul(h)}


def trace() -> oi.Graph:
    return oi.trace(Smoke(), inputs={"ids": oi.Input([oi.T], oi.i32)})


if __name__ == "__main__":
    g = trace()
    g.validate()
    print(g)
    print(g.memory_plan(T=8192))
    for name, library in g.resolve_ops():
        print(f"  {name:16s} {library}")
