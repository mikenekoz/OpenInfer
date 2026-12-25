"""Qwen3.5 on OpenInfer, laid out the way a user's model folder is:

    qwen3_5/
      kernel/*.cu           one op per file; the framework compiles each with nvcc
      qwen3_5.py            this file: declare ops, define the Qwen3.5 architecture
      Qwen3.5-4B.py         one model each: its config, memory and cache sizes; serves it
      Qwen3.5-35B-A3B.py

The text model of Qwen3.5 (docs/design.md 7.1.1): 3 Gated DeltaNet layers then 1 full-attention
layer, repeated; zero-centered RMSNorms; partial rotary embedding; an output gate on attention.
The dense checkpoints (Qwen3.5-4B) tie the head to the embedding; the MoE ones (Qwen3.5-35B-A3B,
7.1.2) replace every MLP with 256 routed experts (8 per token) plus a gated shared expert and
have a separate head. The vision encoder and the MTP head come later.

To serve a model, run its own file, e.g. `python Qwen3.5-35B-A3B.py CHECKPOINT [PORT]` (needs nvcc
and a GPU).
"""

import json
from dataclasses import dataclass
from pathlib import Path

import openinfer as oi

BF16, F32, I32 = oi.bf16, oi.f32, oi.i32

# ---------------------------------------------------------------------------
# ops: one source file each; paths are relative to this file

rmsnorm = oi.register_op(
    "rmsnorm_bf16", source="kernel/rmsnorm.cu",
    inputs=[BF16, BF16], outputs=[BF16],
    attrs=oi.Attrs(eps=F32, weight_offset_one=I32),
)
# the sum may be written over the first operand (the residual stream)
add = oi.register_op("add_bf16", source="kernel/add.cu", inputs=[BF16, BF16], outputs=[BF16], inplace={0: 0})
silu_mul = oi.register_op(
    "silu_mul_bf16", source="kernel/silu_mul.cu", inputs=[BF16], outputs=[BF16],
    shape=lambda gu: [gu[:-1] + [gu[-1] // 2]],
)
embedding = oi.register_op(
    "embedding_bf16", source="kernel/embedding.cu", inputs=[I32, BF16], outputs=[BF16],
    shape=lambda ids, table: [[ids[0], table[1]]],
)
# y = x · Wᵀ (cuBLASLt); the head writes f32 logits
linear = oi.register_op(
    "linear_bf16", source="kernel/linear.cu", inputs=[BF16, BF16], outputs=[BF16],
    link=["cublasLt"], shape=lambda x, w: [[x[0], w[0]]],
)
linear_f32 = oi.register_op(
    "linear_bf16_f32", source="kernel/linear.cu", inputs=[BF16, BF16], outputs=[F32],
    link=["cublasLt"], shape=lambda x, w: [[x[0], w[0]]],
)
# MoE (docs/design.md 7.1.2): route -> dispatch (group rows by expert) -> grouped GEMMs ->
# combine (each token sums its experts in a fixed order); the routing stays on the device
moe_route = oi.register_op(
    "moe_route", source="kernel/moe_route.cu", inputs=[BF16], outputs=[I32, F32],
    attrs=oi.Attrs(top_k=I32), shape=lambda logits, top_k: [[logits[0], top_k], [logits[0], top_k]],
)
moe_dispatch = oi.register_op(
    "moe_dispatch", source="kernel/moe_dispatch.cu", inputs=[BF16, I32], outputs=[BF16, I32, I32],
    attrs=oi.Attrs(num_experts=I32),
    shape=lambda x, ids, num_experts: [[ids[0] * ids[1], x[1]], [ids[0], ids[1]], [num_experts + 1]],
)
moe_gemm = oi.register_op(
    "moe_gemm", source="kernel/moe_gemm.cu", inputs=[BF16, I32, BF16], outputs=[BF16],
    shape=lambda x, offsets, w: [[x[0], w[1]]],
)
moe_combine = oi.register_op(
    "moe_combine", source="kernel/moe_combine.cu", inputs=[BF16, I32, F32], outputs=[BF16],
    shape=lambda y, inv, weights: [[inv[0], y[1]]],
)
shared_gate_mul = oi.register_op(
    "shared_gate_mul", source="kernel/shared_gate_mul.cu", inputs=[BF16, BF16, BF16], outputs=[BF16],
    shape=lambda shared, h, w: [shared],
)
# the sampler (docs/design.md 7.7): temperature -> top-k -> top-p -> min-p, Philox keyed by the
# request's seed at its position; raw log-softmax logprobs of the chosen token and the top `top_n`
sample = oi.register_op(
    "sample_f32", source="kernel/sample.cu",
    inputs=[F32, F32, F32, I32, F32, oi.i64, I32, I32, I32], outputs=[I32, F32, I32, F32],
    attrs=oi.Attrs(top_n=I32),
    shape=lambda logits, *rest, top_n: [[logits[0]], [logits[0]], [logits[0], top_n], [logits[0], top_n]],
)
TOP_LOGPROBS = 20  # OpenAI's largest top_logprobs


def sample_tokens(logits, step: oi.Step, top_n: int = TOP_LOGPROBS) -> dict:
    """The graph outputs of sampling `logits` [B, V] (each sequence's sampling row)."""
    s = step.sample
    ids, logprobs, top_ids, top_values = sample(
        logits, s.temperature, s.top_p, s.top_k, s.min_p, s.seed, step.seq_lens, step.sample_indices,
        s.top_logprobs, top_n=top_n)
    return {"oi.next_ids": ids, "oi.logprobs": logprobs, "oi.top_logprobs.ids": top_ids,
            "oi.top_logprobs.values": top_values}
# picks each sampling row's last token before the head (-1: the row does not sample)
gather_rows = oi.register_op(
    "gather_rows_bf16", source="kernel/gather_rows.cu", inputs=[BF16, I32], outputs=[BF16],
    shape=lambda x, indices: [[indices[0], x[1]]],
)
# image and video inputs: their vectors in place of the placeholder tokens' embeddings, and the
# tokens' positions on the three mRoPE axes
merge_media = oi.register_op(
    "merge_media_bf16", source="kernel/merge_media.cu", inputs=[BF16, BF16, I32], outputs=[BF16], inplace={0: 0},
)
mrope_positions = oi.register_op(
    "mrope_positions", source="kernel/mrope_positions.cu", inputs=[I32, I32], outputs=[I32], inplace={0: 1},
    shape=lambda positions, offset: [offset],
)
# full attention
rope = oi.register_op(
    "rope_bf16", source="kernel/rope.cu", inputs=[BF16, BF16, I32], outputs=[BF16, BF16],
    attrs=oi.Attrs(theta=F32, rotary_dim=I32, mrope_section=oi.array(I32, 3), mrope_interleaved=I32),
    shape=lambda q, k, pos, **attrs: [q, k], inplace={0: 0, 1: 1},
)
# appends this step's K / V rows to the paged cache (slot = unit * block_size + offset, -1: padding)
kv_write = oi.register_op(
    "kv_write_bf16", source="kernel/kv_write.cu", inputs=[BF16, BF16, I32], outputs=[BF16, BF16], writes=[0, 1],
)
# causal attention of this step's queries over the paged cache (GQA)
paged_attention = oi.register_op(
    "paged_attention_bf16", source="kernel/paged_attention.cu",
    inputs=[BF16, BF16, BF16, I32, I32, I32], outputs=[BF16], attrs=oi.Attrs(scale=F32),
)
sigmoid_mul = oi.register_op(
    "sigmoid_mul_bf16", source="kernel/sigmoid_mul.cu", inputs=[BF16, BF16], outputs=[BF16], inplace={0: 0},
)
# Gated DeltaNet: causal conv over the projected q|k|v with a per-sequence conv state, the
# decay / write gates, the recurrence with a per-sequence f32 state, the gated output norm
gdn_conv = oi.register_op(
    "gdn_conv_bf16", source="kernel/gdn_conv.cu", inputs=[BF16, BF16, I32, I32, I32, I32], outputs=[BF16, BF16],
    attrs=oi.Attrs(silu=I32), writes=[1],
)
gdn_gates = oi.register_op(
    "gdn_gates_bf16", source="kernel/gdn_gates.cu", inputs=[BF16, BF16, F32, F32], outputs=[F32, F32],
)
gated_delta_rule = oi.register_op(
    "gated_delta_rule_bf16", source="kernel/gated_delta_rule.cu",
    inputs=[BF16, BF16, BF16, F32, F32, I32, I32, I32, I32, I32], outputs=[BF16, F32],
    attrs=oi.Attrs(scale=F32, l2norm_qk=I32), writes=[1], shape=lambda q, k, v, *rest, **attrs: [v],
)
rmsnorm_gated = oi.register_op(
    "rmsnorm_gated_bf16", source="kernel/rmsnorm_gated.cu", inputs=[BF16, BF16, F32], outputs=[BF16],
    attrs=oi.Attrs(eps=F32), inplace={0: 0},
)

HF = "model.language_model"  # checkpoint name prefix of the text model
BLOCK = 16  # tokens per KV block
CHECKPOINT_ALIGN = 64  # token alignment for Gated DeltaNet state checkpoints


@dataclass(frozen=True)
class Config:
    """The text config of a Qwen3.5 checkpoint (defaults: Qwen3.5-4B)."""

    hidden: int = 2560
    intermediate: int = 9216  # dense MLP; unused by MoE checkpoints
    vocab: int = 248320
    layers: int = 32
    full_attention_interval: int = 4
    eps: float = 1e-6
    # full attention
    heads: int = 16
    kv_heads: int = 4
    head_dim: int = 256
    rope_theta: float = 1e7
    rotary_dim: int = 64
    mrope_section: tuple = (11, 11, 10)
    mrope_interleaved: bool = True
    # Gated DeltaNet
    k_heads: int = 16
    v_heads: int = 32
    k_head_dim: int = 128
    v_head_dim: int = 128
    conv_kernel: int = 4
    tie_embeddings: bool = True
    # MoE (experts == 0: dense MLPs)
    experts: int = 0
    experts_per_token: int = 8
    expert_intermediate: int = 512
    shared_intermediate: int = 512

    @classmethod
    def from_checkpoint(cls, path, layers: int | None = None) -> "Config":
        """Read `config.json`; `layers` keeps only the first layers (for tests)."""
        c = json.loads((Path(path) / "config.json").read_text())
        t = c["text_config"]
        rope = t["rope_parameters"]
        kinds = t["layer_types"]
        interval = kinds.index("full_attention") + 1
        assert kinds == ["full_attention" if (i + 1) % interval == 0 else "linear_attention" for i in range(len(kinds))]
        moe = t.get("num_experts", 0)
        assert not t.get("mlp_only_layers"), "dense layers inside a MoE model are not supported"
        return cls(
            hidden=t["hidden_size"], intermediate=t.get("intermediate_size", 0), vocab=t["vocab_size"],
            layers=t["num_hidden_layers"] if layers is None else layers, full_attention_interval=interval,
            eps=t["rms_norm_eps"], heads=t["num_attention_heads"], kv_heads=t["num_key_value_heads"],
            head_dim=t["head_dim"], rope_theta=float(rope["rope_theta"]),
            rotary_dim=int(t["head_dim"] * rope.get("partial_rotary_factor", 1.0)),
            mrope_section=tuple(rope["mrope_section"]), mrope_interleaved=bool(rope.get("mrope_interleaved", False)),
            k_heads=t["linear_num_key_heads"], v_heads=t["linear_num_value_heads"],
            k_head_dim=t["linear_key_head_dim"], v_head_dim=t["linear_value_head_dim"],
            conv_kernel=t["linear_conv_kernel_dim"],
            tie_embeddings=c.get("tie_word_embeddings", True),
            experts=moe,
            experts_per_token=t.get("num_experts_per_tok", 8),
            expert_intermediate=t.get("moe_intermediate_size", 512),
            shared_intermediate=t.get("shared_expert_intermediate_size", 512),
        )

    def is_full_attention(self, layer: int) -> bool:
        return (layer + 1) % self.full_attention_interval == 0


# ---------------------------------------------------------------------------
# linear layers, written so tensor parallelism (M1) only changes these two classes


@dataclass(frozen=True)
class Part:
    """Rows of a column-parallel weight: `rows` rows made by `source`; `heads` heads of
    `rows // heads` rows each (sharded by head), or None (sharded by row)."""

    rows: int
    source: oi.WeightExpr
    heads: int | None = None


class ColumnLinear(oi.Module):
    """y = x · Wᵀ with W the parts stacked along the output dimension. Under TP each rank keeps
    its share of every part."""

    def __init__(self, in_features: int, parts: list[Part]):
        self.parts = parts
        rows = sum(p.rows for p in parts)
        source = parts[0].source if len(parts) == 1 else oi.concat([p.source for p in parts], dim=0)
        self.weight = oi.Parameter([rows, in_features], BF16, source=source)

    def forward(self, x):
        return linear(x, self.weight)


class RowLinear(oi.Module):
    """y = x · Wᵀ; under TP each rank keeps a slice of the input dimension and the partial
    outputs are summed before the residual add."""

    def __init__(self, in_features: int, out_features: int, source: oi.WeightExpr):
        self.weight = oi.Parameter([out_features, in_features], BF16, source=source)

    def forward(self, x):
        return linear(x, self.weight)


# ---------------------------------------------------------------------------
# model


class RMSNorm(oi.Module):
    def __init__(self, dim: int, source: str, eps: float):
        self.weight = oi.Parameter([dim], BF16, source=oi.src(source))
        self.eps = eps

    def forward(self, x):
        # Qwen3.5 stores zero-centered norm weights: y = x / rms(x) * (1 + w)
        return rmsnorm(x, self.weight, eps=self.eps, weight_offset_one=1)


class Attention(oi.Module):
    """Full attention with a sigmoid output gate, per-head q / k norms and partial RoPE."""

    def __init__(self, cfg: Config, layer: int, kv: oi.CacheGroup):
        p = f"{HF}.layers.{layer}.self_attn"
        self.cfg, self.kv = cfg, kv
        h, hk, d, hidden = cfg.heads, cfg.kv_heads, cfg.head_dim, cfg.hidden
        # q_proj rows are (head, [query, gate], head_dim): split into a query and a gate weight
        q = oi.src(f"{p}.q_proj.weight").reshape([h, 2, d, hidden])
        self.q = ColumnLinear(hidden, [Part(h * d, q.slice(1, 0, 1).reshape([h * d, hidden]), heads=h)])
        self.gate = ColumnLinear(hidden, [Part(h * d, q.slice(1, 1, 2).reshape([h * d, hidden]), heads=h)])
        self.k = ColumnLinear(hidden, [Part(hk * d, oi.src(f"{p}.k_proj.weight"), heads=hk)])
        self.v = ColumnLinear(hidden, [Part(hk * d, oi.src(f"{p}.v_proj.weight"), heads=hk)])
        self.o = RowLinear(h * d, hidden, oi.src(f"{p}.o_proj.weight"))
        self.q_norm = RMSNorm(d, f"{p}.q_norm.weight", cfg.eps)
        self.k_norm = RMSNorm(d, f"{p}.k_norm.weight", cfg.eps)
        part = lambda: oi.CachePart([BLOCK, hk, d], BF16)  # noqa: E731
        self.cache = kv.entry(layers=[layer], k=part(), v=part())

    def forward(self, x, step: oi.Step, positions):
        c = self.cfg
        h, hk, d = c.heads, c.kv_heads, c.head_dim
        q = self.q_norm(self.q(x).view(oi.T, h, d))
        k = self.k_norm(self.k(x).view(oi.T, hk, d))
        v = self.v(x).view(oi.T, hk, d)
        q, k = rope(q, k, positions, theta=c.rope_theta, rotary_dim=c.rotary_dim,
                    mrope_section=list(c.mrope_section), mrope_interleaved=int(c.mrope_interleaved))
        pages = step.paged(self.kv)
        kv_write(k, v, pages.write_slots, out=[self.cache.k, self.cache.v])
        o = paged_attention(q, self.cache.k, self.cache.v, pages.block_table, step.cu_seqlens_q, step.seq_lens,
                            scale=d ** -0.5)
        return self.o(sigmoid_mul(o.view(oi.T, h * d), self.gate(x)))


class GatedDeltaNet(oi.Module):
    """Linear attention: a causal conv over q|k|v, then the gated delta rule with an f32
    state per sequence, then a gated RMSNorm."""

    def __init__(self, cfg: Config, layer: int, state: oi.CacheGroup):
        p = f"{HF}.layers.{layer}.linear_attn"
        self.cfg, self.state = cfg, state
        hidden, hk, hv, dk, dv = cfg.hidden, cfg.k_heads, cfg.v_heads, cfg.k_head_dim, cfg.v_head_dim
        qk, vd = hk * dk, hv * dv
        self.channels = 2 * qk + vd
        # in_proj_qkv rows and conv channels are q | k | v; a TP rank keeps its heads of each
        qkv = oi.src(f"{p}.in_proj_qkv.weight")
        self.qkv = ColumnLinear(hidden, [
            Part(qk, qkv.slice(0, 0, qk), heads=hk),
            Part(qk, qkv.slice(0, qk, 2 * qk), heads=hk),
            Part(vd, qkv.slice(0, 2 * qk, self.channels), heads=hv),
        ])
        conv = oi.src(f"{p}.conv1d.weight").reshape([self.channels, cfg.conv_kernel])
        self.conv = oi.Parameter([self.channels, cfg.conv_kernel], BF16, source=oi.concat(
            [conv.slice(0, 0, qk), conv.slice(0, qk, 2 * qk), conv.slice(0, 2 * qk, self.channels)], dim=0))
        self.z = ColumnLinear(hidden, [Part(vd, oi.src(f"{p}.in_proj_z.weight"), heads=hv)])
        self.a = ColumnLinear(hidden, [Part(hv, oi.src(f"{p}.in_proj_a.weight"), heads=hv)])
        self.b = ColumnLinear(hidden, [Part(hv, oi.src(f"{p}.in_proj_b.weight"), heads=hv)])
        self.A_log = oi.Parameter([hv], F32, source=oi.src(f"{p}.A_log"))
        self.dt_bias = oi.Parameter([hv], F32, source=oi.src(f"{p}.dt_bias").cast(F32))
        self.norm = oi.Parameter([dv], F32, source=oi.src(f"{p}.norm.weight"))
        self.out = RowLinear(vd, hidden, oi.src(f"{p}.out_proj.weight"))
        self.cache = state.entry(
            layers=[layer],
            conv=oi.CachePart([cfg.conv_kernel - 1, self.channels], BF16),
            ssm=oi.CachePart([hv, dk, dv], F32),
        )

    def forward(self, x, step: oi.Step):
        c = self.cfg
        hk, hv, dk, dv = c.k_heads, c.v_heads, c.k_head_dim, c.v_head_dim
        st = step.state(self.state)
        y = gdn_conv(self.qkv(x), self.conv, step.cu_seqlens_q, st.in_slots, st.out_slots, st.ckpt_slots,
                     silu=1, out=[self.cache.conv])
        # q, k, v: column slices of the conv output, rows 2 * hk * dk + hv * dv apart
        q = y.slice(1, 0, hk * dk).unflatten(1, [hk, dk])
        k = y.slice(1, hk * dk, hk * dk).unflatten(1, [hk, dk])
        v = y.slice(1, 2 * hk * dk, hv * dv).unflatten(1, [hv, dv])
        g, beta = gdn_gates(self.a(x), self.b(x), self.A_log, self.dt_bias)
        o = gated_delta_rule(q, k, v, g, beta, step.cu_seqlens_q, step.seq_lens, st.in_slots, st.out_slots,
                             st.ckpt_slots, scale=dk ** -0.5, l2norm_qk=1, out=[self.cache.ssm])
        o = rmsnorm_gated(o, self.z(x).view(oi.T, hv, dv), self.norm, eps=c.eps)
        return self.out(o.view(oi.T, hv * dv))


class MLP(oi.Module):
    def __init__(self, cfg: Config, layer: int):
        p = f"{HF}.layers.{layer}.mlp"
        n = cfg.intermediate
        self.gate_up = ColumnLinear(cfg.hidden, [
            Part(n, oi.src(f"{p}.gate_proj.weight")),
            Part(n, oi.src(f"{p}.up_proj.weight")),
        ])
        self.down = RowLinear(n, cfg.hidden, oi.src(f"{p}.down_proj.weight"))

    def forward(self, x):
        return self.down(silu_mul(self.gate_up(x)))


class Router(oi.Module):
    """Scores the experts and keeps each token's top k (global expert ids)."""

    def __init__(self, cfg: Config, p: str):
        self.weight = oi.Parameter([cfg.experts, cfg.hidden], BF16, source=oi.src(f"{p}.gate.weight"))
        self.top_k = cfg.experts_per_token

    def forward(self, x):
        return moe_route(linear(x, self.weight), top_k=self.top_k)


class LocalDispatcher(oi.Module):
    """Groups token rows by expert on this GPU and sums each token's expert outputs back. Expert
    parallelism (M1) swaps in a dispatcher with the same two methods that exchanges rows between
    GPUs."""

    def __init__(self, experts: int):
        self.experts = experts

    def dispatch(self, x, ids):
        """-> rows grouped by expert, where each (token, slot) went, the experts' row offsets."""
        with oi.scope(self):
            return moe_dispatch(x, ids, num_experts=self.experts)

    def combine(self, y, inv, weights):
        with oi.scope(self):
            return moe_combine(y, inv, weights)


class GroupedExperts(oi.Module):
    """The routed experts, stored packed as in the checkpoint. `experts` is a range of global
    expert ids: all of them on one GPU, a slice of axis 0 under expert parallelism."""

    def __init__(self, cfg: Config, p: str, experts: range | None = None):
        experts = experts or range(cfg.experts)
        gate_up, down = oi.src(f"{p}.experts.gate_up_proj"), oi.src(f"{p}.experts.down_proj")
        if len(experts) != cfg.experts:
            gate_up = gate_up.slice(0, experts.start, experts.stop)
            down = down.slice(0, experts.start, experts.stop)
        n, i = len(experts), cfg.expert_intermediate
        # rows 0..i of each expert's gate_up are the gate, i..2i the up projection
        self.gate_up = oi.Parameter([n, 2 * i, cfg.hidden], BF16, source=gate_up)
        self.down = oi.Parameter([n, cfg.hidden, i], BF16, source=down)

    def forward(self, x, offsets):
        return moe_gemm(silu_mul(moe_gemm(x, offsets, self.gate_up)), offsets, self.down)


class SharedExpert(oi.Module):
    """A dense MLP every token goes through, scaled by sigmoid(x · w_gate)."""

    def __init__(self, cfg: Config, p: str):
        n = cfg.shared_intermediate
        self.gate_up = ColumnLinear(cfg.hidden, [
            Part(n, oi.src(f"{p}.shared_expert.gate_proj.weight")),
            Part(n, oi.src(f"{p}.shared_expert.up_proj.weight")),
        ])
        self.down = RowLinear(n, cfg.hidden, oi.src(f"{p}.shared_expert.down_proj.weight"))
        self.gate = oi.Parameter([1, cfg.hidden], BF16, source=oi.src(f"{p}.shared_expert_gate.weight"))

    def forward(self, x):
        return shared_gate_mul(self.down(silu_mul(self.gate_up(x))), x, self.gate)


class SparseMoE(oi.Module):
    """The MoE block. `trace` is a dict to record the block's input, routing and output into
    (debug outputs, for comparing one block at a time with a reference)."""

    def __init__(self, cfg: Config, layer: int):
        p = f"{HF}.layers.{layer}.mlp"
        self.layer = layer
        self.router = Router(cfg, p)
        self.dispatcher = LocalDispatcher(cfg.experts)
        self.experts = GroupedExperts(cfg, p)
        self.shared = SharedExpert(cfg, p)

    def forward(self, x, trace: dict | None = None):
        ids, weights = self.router(x)
        rows, inv, offsets = self.dispatcher.dispatch(x, ids)
        routed = self.dispatcher.combine(self.experts(rows, offsets), inv, weights)
        out = add(routed, self.shared(x))
        if trace is not None:
            trace.update({f"moe.in.{self.layer}": x, f"moe.ids.{self.layer}": ids,
                          f"moe.weights.{self.layer}": weights, f"moe.out.{self.layer}": out})
        return out


class Layer(oi.Module):
    def __init__(self, cfg: Config, layer: int, kv: oi.CacheGroup, state: oi.CacheGroup):
        p = f"{HF}.layers.{layer}"
        self.input_norm = RMSNorm(cfg.hidden, f"{p}.input_layernorm.weight", cfg.eps)
        self.mixer = Attention(cfg, layer, kv) if cfg.is_full_attention(layer) else GatedDeltaNet(cfg, layer, state)
        self.post_norm = RMSNorm(cfg.hidden, f"{p}.post_attention_layernorm.weight", cfg.eps)
        self.mlp = SparseMoE(cfg, layer) if cfg.experts else MLP(cfg, layer)

    def forward(self, h, step: oi.Step, positions, trace: dict | None = None):
        x = self.input_norm(h)
        h = add(h, self.mixer(x, step, positions) if isinstance(self.mixer, Attention) else self.mixer(x, step))
        x = self.post_norm(h)
        return add(h, self.mlp(x, trace) if isinstance(self.mlp, SparseMoE) else self.mlp(x))


class Qwen3_5(oi.Module):
    """The text model. `debug=True` also outputs every layer's hidden state (`hidden.<i>`) and
    the logits, and for MoE layers the block's input, routing and output (`moe.in.<i>`,
    `moe.ids.<i>`, `moe.weights.<i>`, `moe.out.<i>`), for comparing with a reference.

    `media=True` adds inputs for images and videos, given with a request (`LocalEngine.submit`):
    - `is_media [T]`: 1 at placeholder tokens (`<|image_pad|>`, `<|video_pad|>`)
    - `media [T, hidden]`: the vision encoder's output for those tokens
    - `position_offset [3, T]`: each token's mRoPE position (time, height, width) less its index"""

    def __init__(self, cfg: Config = Config(), debug: bool = False, media: bool = False):
        self.cfg, self.debug, self.media = cfg, debug, media
        kv = oi.CacheGroup.paged("full_kv", block_size=BLOCK)
        state = oi.CacheGroup.state("delta_state", checkpoint_align=CHECKPOINT_ALIGN)
        self.embed_tokens = oi.Parameter([cfg.vocab, cfg.hidden], BF16, name=f"{HF}.embed_tokens.weight")
        # tied: the head is the embedding, one Parameter stored once
        self.lm_head = self.embed_tokens if cfg.tie_embeddings else oi.Parameter(
            [cfg.vocab, cfg.hidden], BF16, name="lm_head.weight")
        self.layers = oi.ModuleList(Layer(cfg, i, kv, state) for i in range(cfg.layers))
        self.final_norm = RMSNorm(cfg.hidden, f"{HF}.norm.weight", cfg.eps)

    def forward(self, step: oi.Step):
        with oi.scope("embed"):
            h = embedding(step.token_ids, self.embed_tokens)
            positions = step.positions
            if self.media:
                h = merge_media(h, step.input("media", [oi.T, self.cfg.hidden], BF16), step.input("is_media", [oi.T], I32))
                # text after an image is a constant offset away, generated tokens too
                positions = mrope_positions(positions, step.input("position_offset", [3, oi.T], I32, after="last"))
        hidden, moe = {}, {}
        for i, layer in enumerate(self.layers):
            h = layer(h, step, positions, moe if self.debug else None)
            hidden[f"hidden.{i}"] = h
        # the head only on each sequence's sampling row
        h = self.final_norm(gather_rows(h, step.sample_indices))
        with oi.scope("lm_head"):
            logits = linear_f32(h, self.lm_head)
        with oi.scope("sample"):
            out = sample_tokens(logits, step)
        if self.debug:
            out.update(hidden, **moe, logits=logits)
        return out


def trace(cfg: Config = Config(), max_blocks: int = 256, debug: bool = False, media: bool = False) -> oi.Graph:
    """The text step graph; `max_blocks` KV blocks per sequence (BLOCK tokens each)."""
    return oi.trace(Qwen3_5(cfg, debug, media), inputs=oi.StepInputs(max_blocks=max_blocks))

