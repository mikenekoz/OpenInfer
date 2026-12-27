"""The text model of Qwen3.5-4B: which weights and caches its ops get. What they compute is in kernel/, one
.cu file each: a layer is two calls.

3 Gated DeltaNet layers, then 1 full-attention layer, and so on; zero-centered RMSNorms; partial rotary
embedding; an output gate on attention; the head is the embedding. The vision encoder is in vision.py, and
Qwen3.5-4B.py puts the two together and serves them.
"""

import json
import sys
from dataclasses import dataclass
from pathlib import Path

import openinfer as oi

_COMM_DIR = str(Path(__file__).resolve().parent.parent / "comm")
if _COMM_DIR not in sys.path:
    sys.path.insert(0, _COMM_DIR)
from collectives import all_reduce  # noqa: E402

BF16, F32, I32 = oi.bf16, oi.f32, oi.i32

# ---------------------------------------------------------------------------
# ops: what each takes and returns is said in its file

embedding = oi.op("kernel/embedding.cu")
# image and video inputs: their vectors in place of the placeholder tokens' embeddings, and the
# tokens' positions on the three mRoPE axes
merge_media = oi.op("kernel/merge_media.cu")
mrope_positions = oi.op("kernel/mrope_positions.cu")
# the halves of a layer, each with the norm before it and the sum after it
full_attention = oi.op("kernel/full_attention.cu")
gated_delta_net = oi.op("kernel/gated_delta_net.cu")
mlp = oi.op("kernel/mlp.cu")
# logits of each sequence's last token
head = oi.op("kernel/head.cu")
# temperature -> top-k -> top-p -> min-p, with random numbers that depend only on the request's seed and
# the position; raw logprobs of the chosen token and the top `top_n`
sample = oi.op("kernel/sample.cu")

TOP_LOGPROBS = 20  # OpenAI's largest top_logprobs


def sample_tokens(logits, step: oi.Step, top_n: int = TOP_LOGPROBS) -> dict:
    """The graph outputs of sampling `logits` [B, V] (each sequence's sampling row)."""
    s = step.sample
    ids, logprobs, top_ids, top_values = sample(
        logits, s.temperature, s.top_p, s.top_k, s.min_p, s.seed, step.seq_lens, step.sample_indices,
        s.top_logprobs, top_n=top_n)
    return {"oi.next_ids": ids, "oi.logprobs": logprobs, "oi.top_logprobs.ids": top_ids,
            "oi.top_logprobs.values": top_values}


HF = "model.language_model"  # checkpoint name prefix of the text model
BLOCK = 16  # tokens per KV block
CHECKPOINT_ALIGN = 64  # token alignment for Gated DeltaNet state checkpoints


@dataclass(frozen=True)
class Config:
    """The text config of a Qwen3.5 checkpoint (defaults: Qwen3.5-4B)."""

    hidden: int = 2560
    intermediate: int = 9216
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

    @classmethod
    def from_checkpoint(cls, path, layers: int | None = None) -> "Config":
        """Read `config.json`; `layers` keeps only the first layers (for tests)."""
        c = json.loads((Path(path) / "config.json").read_text())
        t = c["text_config"]
        rope = t["rope_parameters"]
        kinds = t["layer_types"]
        interval = kinds.index("full_attention") + 1
        assert kinds == ["full_attention" if (i + 1) % interval == 0 else "linear_attention" for i in range(len(kinds))]
        assert not t.get("num_experts"), "this model file has no mixture of experts"
        return cls(
            hidden=t["hidden_size"], intermediate=t["intermediate_size"], vocab=t["vocab_size"],
            layers=t["num_hidden_layers"] if layers is None else layers, full_attention_interval=interval,
            eps=t["rms_norm_eps"], heads=t["num_attention_heads"], kv_heads=t["num_key_value_heads"],
            head_dim=t["head_dim"], rope_theta=float(rope["rope_theta"]),
            rotary_dim=int(t["head_dim"] * rope.get("partial_rotary_factor", 1.0)),
            mrope_section=tuple(rope["mrope_section"]), mrope_interleaved=bool(rope.get("mrope_interleaved", False)),
            k_heads=t["linear_num_key_heads"], v_heads=t["linear_num_value_heads"],
            k_head_dim=t["linear_key_head_dim"], v_head_dim=t["linear_value_head_dim"],
            conv_kernel=t["linear_conv_kernel_dim"],
            tie_embeddings=c.get("tie_word_embeddings", True),
        )

    @property
    def rope(self) -> dict:
        """What full attention needs to know of the rotary embedding."""
        return dict(theta=self.rope_theta, rotary_dim=self.rotary_dim, mrope_section=list(self.mrope_section),
                    mrope_interleaved=int(self.mrope_interleaved))

    def is_full_attention(self, layer: int) -> bool:
        return (layer + 1) % self.full_attention_interval == 0


# ---------------------------------------------------------------------------
# weights, split over the ranks of `tp`: each has its share of the heads, of their cache and of the MLP's
# channels. What the ranks make of a layer is summed.

ALONE = oi.CommGroup("tp", [[0]], world_rank=0)


def share(n: int, tp: oi.CommGroup) -> int:
    """How many of `n` things a rank has."""
    if n % tp.size:
        raise ValueError(f"{n} cannot be split over {tp.size} ranks")
    return n // tp.size


def part(source: oi.WeightExpr, n: int, tp: oi.CommGroup, dim: int = 0) -> oi.WeightExpr:
    """This rank's of the `n` rows, or columns, of a weight."""
    mine = share(n, tp)
    return source if tp.size == 1 else source.slice(dim, mine * tp.rank, mine * (tp.rank + 1))


def norm(name: str, size: int, dtype=BF16) -> oi.Parameter:
    return oi.Parameter([size], dtype, source=oi.src(name))


class Attention(oi.Module):
    """Full attention with a sigmoid output gate, per-head q / k norms and partial RoPE."""

    def __init__(self, cfg: Config, layer: int, kv: oi.CacheGroup, tp: oi.CommGroup = ALONE):
        p, d = f"{HF}.layers.{layer}", cfg.head_dim
        self.cfg, self.kv, self.tp = cfg, kv, tp
        self.heads, self.kv_heads = share(cfg.heads, tp), share(cfg.kv_heads, tp)
        weight = lambda name: oi.src(f"{p}.self_attn.{name}.weight")  # noqa: E731
        self.norm = norm(f"{p}.input_layernorm.weight", cfg.hidden)
        # each head's query and gate, then the keys, then the values
        self.proj = oi.Parameter([2 * (self.heads + self.kv_heads) * d, cfg.hidden], BF16, source=oi.concat([
            part(weight("q_proj"), 2 * cfg.heads * d, tp), part(weight("k_proj"), cfg.kv_heads * d, tp),
            part(weight("v_proj"), cfg.kv_heads * d, tp)], dim=0))
        self.q_norm, self.k_norm = (norm(f"{p}.self_attn.{x}_norm.weight", d) for x in "qk")
        self.o = oi.Parameter([cfg.hidden, self.heads * d], BF16, source=part(weight("o_proj"), cfg.heads * d, tp, dim=1))
        block = [BLOCK, self.kv_heads, d]
        self.cache = kv.entry(layers=[layer], k=oi.CachePart(block, BF16), v=oi.CachePart(block, BF16))

    def forward(self, h, step: oi.Step, positions):
        c, pages = self.cfg, step.paged(self.kv)
        h = full_attention(
            h, self.norm, self.proj, self.q_norm, self.k_norm, self.o, positions, pages.block_table, step.cu_seqlens_q,
            step.seq_lens, pages.write_slots, out=[self.cache.k, self.cache.v], residual=int(self.tp.rank == 0),
            heads=self.heads, kv_heads=self.kv_heads, block=BLOCK, eps=c.eps, **c.rope)
        return all_reduce(h, self.tp)


class GatedDeltaNet(oi.Module):
    """Linear attention: a causal conv over q, k and v, then the gated delta rule with an f32 state per
    sequence, then a gated RMSNorm."""

    def __init__(self, cfg: Config, layer: int, state: oi.CacheGroup, tp: oi.CommGroup = ALONE):
        p, m = f"{HF}.layers.{layer}", f"{HF}.layers.{layer}.linear_attn"
        self.cfg, self.state, self.tp = cfg, state, tp
        qk, vd = cfg.k_heads * cfg.k_head_dim, cfg.v_heads * cfg.v_head_dim
        self.k_heads, self.v_heads = share(cfg.k_heads, tp), share(cfg.v_heads, tp)
        channels = share(2 * qk + vd, tp)

        def qkv(source):  # its rows are those of q, k and v
            return [part(source.slice(0, a, b), b - a, tp) for a, b in ((0, qk), (qk, 2 * qk), (2 * qk, 2 * qk + vd))]

        self.norm = norm(f"{p}.input_layernorm.weight", cfg.hidden)
        # q, k, v, the output's gate z, and the two gates of the state
        self.proj = oi.Parameter([channels + share(vd, tp) + 2 * self.v_heads, cfg.hidden], BF16, source=oi.concat([
            *qkv(oi.src(f"{m}.in_proj_qkv.weight")), part(oi.src(f"{m}.in_proj_z.weight"), vd, tp),
            part(oi.src(f"{m}.in_proj_a.weight"), cfg.v_heads, tp), part(oi.src(f"{m}.in_proj_b.weight"), cfg.v_heads, tp)],
            dim=0))
        conv = oi.src(f"{m}.conv1d.weight").reshape([2 * qk + vd, cfg.conv_kernel])
        self.conv = oi.Parameter([channels, cfg.conv_kernel], BF16, source=oi.concat(qkv(conv), dim=0))
        self.a_log, self.dt_bias = (
            oi.Parameter([self.v_heads], F32, source=part(oi.src(f"{m}.{x}"), cfg.v_heads, tp).cast(F32))
            for x in ("A_log", "dt_bias"))
        self.o_norm = norm(f"{m}.norm.weight", cfg.v_head_dim, F32)
        self.o = oi.Parameter([cfg.hidden, share(vd, tp)], BF16, source=part(oi.src(f"{m}.out_proj.weight"), vd, tp, dim=1))
        self.cache = state.entry(layers=[layer], conv=oi.CachePart([cfg.conv_kernel - 1, channels], BF16),
                                 state=oi.CachePart([self.v_heads, cfg.k_head_dim, cfg.v_head_dim], F32))

    def forward(self, h, step: oi.Step, positions):
        units = step.state(self.state)
        h = gated_delta_net(
            h, self.norm, self.proj, self.conv, self.a_log, self.dt_bias, self.o_norm, self.o, step.cu_seqlens_q,
            step.seq_lens, units.in_slots, units.out_slots, units.ckpt_slots, out=[self.cache.conv, self.cache.state],
            residual=int(self.tp.rank == 0), k_heads=self.k_heads, v_heads=self.v_heads, eps=self.cfg.eps)
        return all_reduce(h, self.tp)


class MLP(oi.Module):
    def __init__(self, cfg: Config, layer: int, tp: oi.CommGroup = ALONE):
        p, n = f"{HF}.layers.{layer}", cfg.intermediate
        self.eps, self.tp = cfg.eps, tp
        weight = lambda name: oi.src(f"{p}.mlp.{name}.weight")  # noqa: E731
        self.norm = norm(f"{p}.post_attention_layernorm.weight", cfg.hidden)
        self.gate_up = oi.Parameter([2 * share(n, tp), cfg.hidden], BF16, source=oi.concat(
            [part(weight("gate_proj"), n, tp), part(weight("up_proj"), n, tp)], dim=0))
        self.down = oi.Parameter([cfg.hidden, share(n, tp)], BF16, source=part(weight("down_proj"), n, tp, dim=1))

    def forward(self, h):
        h = mlp(h, self.norm, self.gate_up, self.down, eps=self.eps, residual=int(self.tp.rank == 0))
        return all_reduce(h, self.tp)


class Layer(oi.Module):
    def __init__(self, cfg: Config, layer: int, kv: oi.CacheGroup, state: oi.CacheGroup, tp: oi.CommGroup):
        full = cfg.is_full_attention(layer)
        self.mixer = Attention(cfg, layer, kv, tp) if full else GatedDeltaNet(cfg, layer, state, tp)
        self.mlp = MLP(cfg, layer, tp)

    def forward(self, h, step: oi.Step, positions):
        return self.mlp(self.mixer(h, step, positions))


class Qwen3_5(oi.Module):
    """The text model. `debug=True` also outputs every layer's hidden state (`hidden.<i>`) and the
    logits, for comparing with a reference.

    `media=True` adds inputs for images and videos, given with a request (`LocalEngine.submit`):
    - `is_media [T]`: 1 at placeholder tokens (`<|image_pad|>`, `<|video_pad|>`)
    - `media [T, hidden]`: the vision encoder's output for those tokens
    - `position_offset [3, T]`: each token's mRoPE position (time, height, width) less its index

    `tp`: the ranks that share the work of every layer. The embedding, which is also the head, is
    whole on each."""

    def __init__(self, cfg: Config = Config(), debug: bool = False, media: bool = False, tp: oi.CommGroup = ALONE):
        self.cfg, self.debug, self.media = cfg, debug, media
        kv = oi.CacheGroup.paged("full_kv", block_size=BLOCK)
        state = oi.CacheGroup.state("delta_state", checkpoint_align=CHECKPOINT_ALIGN)
        self.embed_tokens = oi.Parameter([cfg.vocab, cfg.hidden], BF16, name=f"{HF}.embed_tokens.weight")
        # tied: the head is the embedding, one Parameter stored once
        self.lm_head = self.embed_tokens if cfg.tie_embeddings else oi.Parameter(
            [cfg.vocab, cfg.hidden], BF16, name="lm_head.weight")
        self.layers = oi.ModuleList(Layer(cfg, i, kv, state, tp) for i in range(cfg.layers))
        self.norm = norm(f"{HF}.norm.weight", cfg.hidden)

    def forward(self, step: oi.Step):
        with oi.scope("embed"):
            h = embedding(step.token_ids, self.embed_tokens)
            positions = step.positions
            if self.media:
                h = merge_media(h, step.input("media", [oi.T, self.cfg.hidden], BF16), step.input("is_media", [oi.T], I32))
                # text after an image is a constant offset away, generated tokens too
                positions = mrope_positions(positions, step.input("position_offset", [3, oi.T], I32, after="last"))
        hidden = {}
        for i, layer in enumerate(self.layers):
            h = layer(h, step, positions)
            hidden[f"hidden.{i}"] = h
        with oi.scope("lm_head"):
            logits = head(h, step.sample_indices, self.norm, self.lm_head, eps=self.cfg.eps)
        with oi.scope("sample"):
            out = sample_tokens(logits, step)
        if self.debug:
            out.update(hidden, logits=logits)
        return out


def trace(cfg: Config = Config(), max_blocks: int = 256, debug: bool = False, media: bool = False,
          tp: oi.CommGroup = ALONE) -> oi.Graph:
    """The text step graph, of a rank of `tp`; `max_blocks` KV blocks per sequence (BLOCK tokens each)."""
    return oi.trace(Qwen3_5(cfg, debug, media, tp), inputs=oi.StepInputs(max_blocks=max_blocks))
