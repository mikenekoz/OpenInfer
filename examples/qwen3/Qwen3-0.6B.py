"""Qwen3-0.6B on OpenInfer: a plain Transformer, written the recommended way.

    python Qwen3-0.6B.py CHECKPOINT [PORT]

One op per layer-level computation: a whole full-attention layer is one .cu file, the MLP another.
This file says which weights and caches they get; how they compute is in kernel/*.cu.

Serves an OpenAI-compatible HTTP API (needs nvcc and a GPU), greedy decoding.
"""

import sys

import openinfer as oi

NAME = "Qwen/Qwen3-0.6B"
HIDDEN, INTERMEDIATE, VOCAB, LAYERS = 1024, 3072, 151936, 28
HEADS, KV_HEADS, HEAD_DIM = 16, 8, 128
BLOCK = 16  # tokens per KV cache block

# 1. The ops: one CUDA file each, compiled by the framework; paths are relative to this file.
#    `shape` gives the output shapes (default: the first inputs').
BF16, F32, I32 = oi.bf16, oi.f32, oi.i32

# x, weights (q|k|v, o, q|k norms), positions, cu_seqlens, seq_lens, block_table, write_slots
# -> y; also reads and writes the KV cache (outputs 1 and 2)
full_attention = oi.register_op(
    "full_attention", source="kernel/full_attention.cu",
    inputs=[BF16, BF16, BF16, BF16, I32, I32, I32, I32, I32], outputs=[BF16, BF16, BF16], writes=[1, 2],
    link=["cublasLt"], shape=lambda x, *rest: [x])
mlp = oi.register_op("mlp", source="kernel/mlp.cu", inputs=[BF16, BF16, BF16], outputs=[BF16], link=["cublasLt"],
                     shape=lambda x, *rest: [x])

SHARED = "../qwen3_5/kernel/"
embedding = oi.register_op("embedding", source=SHARED + "embedding.cu", inputs=[I32, BF16], outputs=[BF16],
                           shape=lambda ids, table: [[ids[0], table[1]]])
rmsnorm = oi.register_op("rmsnorm", source=SHARED + "rmsnorm.cu", inputs=[BF16, BF16], outputs=[BF16],
                         attrs=oi.Attrs(eps=F32, weight_offset_one=I32))
add = oi.register_op("add", source=SHARED + "add.cu", inputs=[BF16, BF16], outputs=[BF16], inplace={0: 0})
gather_rows = oi.register_op("gather_rows", source=SHARED + "gather_rows.cu", inputs=[BF16, I32], outputs=[BF16],
                             shape=lambda x, rows: [[rows[0], x[1]]])
linear_f32 = oi.register_op("linear_f32", source=SHARED + "linear.cu", inputs=[BF16, BF16], outputs=[F32],
                            link=["cublasLt"], shape=lambda x, w: [[x[0], w[0]]])
argmax = oi.register_op("argmax", source=SHARED + "argmax.cu", inputs=[F32], outputs=[I32],
                        shape=lambda logits: [[logits[0]]])


# 2. The model. A step runs T tokens of B sequences packed together, so activations are [T, HIDDEN].
def weight(shape, *names):
    """A weight made of these checkpoint tensors, stacked."""
    parts = [oi.src(name) for name in names]
    return oi.Parameter(shape, BF16, source=parts[0] if len(parts) == 1 else oi.concat(parts, dim=0))


def norm(x, w):
    return rmsnorm(x, w, eps=1e-6, weight_offset_one=0)


class Layer(oi.Module):
    def __init__(self, layer: int, kv: oi.CacheGroup):
        p = f"model.layers.{layer}"
        attn, ffn = f"{p}.self_attn", f"{p}.mlp"
        self.attn_norm = weight([HIDDEN], f"{p}.input_layernorm.weight")
        self.qkv = weight([(HEADS + 2 * KV_HEADS) * HEAD_DIM, HIDDEN],
                          f"{attn}.q_proj.weight", f"{attn}.k_proj.weight", f"{attn}.v_proj.weight")
        self.o = weight([HIDDEN, HEADS * HEAD_DIM], f"{attn}.o_proj.weight")
        self.qk_norm = weight([2 * HEAD_DIM], f"{attn}.q_norm.weight", f"{attn}.k_norm.weight")
        self.mlp_norm = weight([HIDDEN], f"{p}.post_attention_layernorm.weight")
        self.gate_up = weight([2 * INTERMEDIATE, HIDDEN], f"{ffn}.gate_proj.weight", f"{ffn}.up_proj.weight")
        self.down = weight([HIDDEN, INTERMEDIATE], f"{ffn}.down_proj.weight")
        # what this layer keeps per KV block; the framework allocates, shares and evicts the blocks
        self.kv, block = kv, [BLOCK, KV_HEADS, HEAD_DIM]
        self.cache = kv.entry(layers=[layer], k=oi.CachePart(block, BF16), v=oi.CachePart(block, BF16))

    def forward(self, h, step: oi.Step):
        pages = step.paged(self.kv)
        h = add(h, full_attention(
            norm(h, self.attn_norm), self.qkv, self.o, self.qk_norm,
            step.positions, step.cu_seqlens_q, step.seq_lens, pages.block_table, pages.write_slots,
            out=[self.cache.k, self.cache.v]))
        return add(h, mlp(norm(h, self.mlp_norm), self.gate_up, self.down))


class Qwen3(oi.Module):
    def __init__(self):
        kv = oi.CacheGroup.paged("kv", block_size=BLOCK)
        self.embed = weight([VOCAB, HIDDEN], "model.embed_tokens.weight")  # also the output head
        self.layers = oi.ModuleList(Layer(i, kv) for i in range(LAYERS))
        self.norm = weight([HIDDEN], "model.norm.weight")

    def forward(self, step: oi.Step):
        h = embedding(step.token_ids, self.embed)
        for layer in self.layers:
            h = layer(h, step)
        # logits only for the last token of each sequence
        logits = linear_f32(norm(gather_rows(h, step.sample_indices), self.norm), self.embed)
        return {"oi.next_ids": argmax(logits)}


# 3. The engine: the traced model, its checkpoint, and how much it may use.
def engine(checkpoint) -> oi.Engine:
    max_seq_len = 4096
    graph = oi.trace(Qwen3(), inputs=oi.StepInputs(max_blocks=max_seq_len // BLOCK))
    return oi.Engine(graph, checkpoint, memory=6 << 30, max_seq_len=max_seq_len, max_rows=16)


if __name__ == "__main__":
    engine(sys.argv[1]).serve(port=int(sys.argv[2]) if len(sys.argv) > 2 else 8000, served_model_name=NAME)
