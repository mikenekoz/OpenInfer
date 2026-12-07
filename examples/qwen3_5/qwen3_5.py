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
# appends this step's K / V rows to the paged cache (slot = unit * block_size + offset, -1: padding)
kv_write = oi.register_op(
    "kv_write_bf16", source="kernel/kv_write.cu", inputs=[BF16, BF16, oi.i32], outputs=[BF16, BF16], writes=[0, 1],
)
# causal attention of this step's queries over the paged cache (GQA)
paged_attention = oi.register_op(
    "paged_attention_bf16", source="kernel/paged_attention.cu",
    inputs=[BF16, BF16, BF16, oi.i32, oi.i32, oi.i32], outputs=[BF16], attrs=oi.Attrs(scale=oi.f32),
)

# picks each sampling row's last token before the head (-1: the row does not sample)
gather_rows = oi.register_op(
    "gather_rows_bf16", source="kernel/gather_rows.cu", inputs=[BF16, oi.i32], outputs=[BF16],
    shape=lambda x, indices: [[indices[0], x[1]]],
)

HF = "model.language_model"  # checkpoint name prefix of the text model
BLOCK = 16  # tokens per KV block
MAX_BLOCKS = 64  # block table width: up to BLOCK * MAX_BLOCKS tokens per sequence

# ---------------------------------------------------------------------------
# model


class RMSNorm(oi.Module):
    def __init__(self, hidden: int, source: str, eps: float = 1e-6):
        self.weight = oi.Parameter([hidden], BF16, source=oi.src(source))
        self.eps = eps

    def forward(self, x):
        # Qwen3.5 stores zero-centered norm weights: y = x / rms(x) * (1 + w)
        return rmsnorm(x, self.weight, eps=self.eps, weight_offset_one=1)


class SmokeAttention(oi.Module):
    """Attention over the paged KV cache, with the hidden state standing in for q, k and v
    (no projections yet)."""

    def __init__(self, kv: oi.CacheGroup, layer: int, heads: int = 10, head_dim: int = 256):
        self.kv, self.heads, self.head_dim = kv, heads, head_dim
        part = lambda: oi.CachePart([BLOCK, heads, head_dim], BF16)  # noqa: E731
        self.cache = kv.entry(layers=[layer], k=part(), v=part())

    def forward(self, h, step: oi.Step):
        x = h.view(oi.T, self.heads, self.head_dim)
        pages = step.paged(self.kv)
        kv_write(x, x, pages.write_slots, out=[self.cache.k, self.cache.v])
        o = paged_attention(x, self.cache.k, self.cache.v, pages.block_table, step.cu_seqlens_q, step.seq_lens,
                            scale=self.head_dim ** -0.5)
        return o.view(oi.T, self.heads * self.head_dim)


class Smoke(oi.Module):
    """Stand-in model: embed, a few norm + residual blocks, one attention block over the KV
    cache, greedy pick over each sampling row's hidden state (no lm_head yet)."""

    def __init__(self, vocab: int = 248320, hidden: int = 2560, layers: int = 2):
        self.embed_tokens = oi.Parameter([vocab, hidden], BF16, name=f"{HF}.embed_tokens.weight")
        self.norms = oi.ModuleList(
            RMSNorm(hidden, f"{HF}.layers.{i}.input_layernorm.weight") for i in range(layers)
        )
        self.attn = SmokeAttention(oi.CacheGroup.paged("full_kv", block_size=BLOCK), layer=layers)
        self.final_norm = RMSNorm(hidden, f"{HF}.norm.weight")

    def forward(self, step: oi.Step):
        h = embedding(step.token_ids, self.embed_tokens)
        for norm in self.norms:
            h = add(h, norm(h))
        h = add(h, self.attn(h, step))
        # greedy pick over each sampling row's normed hidden state (no lm_head yet); treat h as
        # [gate | up] to exercise silu_mul
        last = gather_rows(self.final_norm(h), step.sample_indices)
        return {"oi.next_ids": argmax(last), "mlp": silu_mul(h)}


def trace() -> oi.Graph:
    return oi.trace(Smoke(), inputs=oi.StepInputs(max_blocks=MAX_BLOCKS))


if __name__ == "__main__":
    g = trace()
    g.validate()
    print(g)
    print(g.cache)
    print(g.memory_plan(T=8192, B=256))
    for name, library in g.resolve_ops():
        print(f"  {name:16s} {library}")
