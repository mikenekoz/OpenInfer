"""Ring Pass-Q with rank-local KV, user-defined CUDA ops and a second stream for Q."""

import argparse
import tempfile
from contextlib import nullcontext

import openinfer as oi
from reference import DEFAULT_PROMPTS, PassQConfig, simulate_pass_q_numpy, write_synthetic_checkpoint

BF16, I32 = oi.bf16, oi.i32

select_embed = oi.op("kernel/select_embed.cu")
qkv_rope_append = oi.op("kernel/qkv_rope_append.cu")
exchange_q = oi.op("kernel/exchange_q.cu")
local_attention = oi.op("kernel/local_attention.cu")
pack_partials = oi.op("kernel/pack_partials.cu")
all_to_all = oi.op("kernel/all_to_all.cu")
merge_attention = oi.op("kernel/merge_attention.cu")
o_proj = oi.op("kernel/o_proj.cu")
mlp = oi.op("kernel/mlp.cu")
sample_owned = oi.op("kernel/sample_owned.cu")
gather_tokens = oi.op("kernel/gather_tokens.cu")
local_tokens = oi.op("kernel/local_tokens.cu")


class PassQAttention(oi.Module):
    def __init__(self, cfg: PassQConfig, layer: int, kv: oi.CacheGroup, cp: oi.CommGroup, *, dual_stream: bool):
        p = f"layers.{layer}"
        self.cfg = cfg
        self.kv = kv
        self.cp = cp
        self.dual_stream = dual_stream
        self.norm = oi.Parameter([cfg.hidden], BF16, name=f"{p}.attn_norm.weight")
        qkv_rows = (cfg.heads + 2 * cfg.kv_heads) * cfg.head_dim
        self.qkv_proj = oi.Parameter([qkv_rows, cfg.hidden], BF16, name=f"{p}.qkv_proj.weight")
        self.o_weight = oi.Parameter([cfg.hidden, cfg.hidden], BF16, name=f"{p}.o_proj.weight")
        block = [cfg.local_block, cfg.kv_heads, cfg.head_dim]
        self.cache = kv.entry(layers=[layer], k=oi.CachePart(block, BF16), v=oi.CachePart(block, BF16))

    def forward(self, h: oi.Tensor, step: oi.Step, owned_id: oi.Tensor, owned_t: oi.Tensor, batch_ids: oi.Tensor):
        c, cp = self.cfg, self.cp
        pages = step.paged(self.kv)
        q, kv_writes = qkv_rope_append(
            h, self.norm, self.qkv_proj, step.positions, pages.write_slots, owned_t,
            out=[self.cache.k, self.cache.v], heads=c.heads, kv_heads=c.kv_heads,
            head_dim=c.head_dim, block=c.local_block, size=cp.size, eps=c.eps, theta=c.rope_theta,
        )

        # Each hop sends Q while the main stream reads it. Reuse the previous Q slot
        # once that hop's attention is done.
        partials = {}
        previous_output = None
        for hop in range(cp.size):
            owner = (cp.rank - hop) % cp.size
            if hop + 1 < cp.size:
                with oi.stream("link", after=previous_output) if self.dual_stream else nullcontext():
                    next_q, next_id = exchange_q(q, owned_id, comm=cp)
            out, lse = local_attention(
                q, owned_id, self.cache.k, self.cache.v, pages.block_table,
                step.cu_seqlens_q, step.positions, batch_ids,
                owner=owner, rank=cp.rank, size=cp.size, scale=c.head_dim ** -0.5,
            )
            partials[owner] = out, lse
            previous_output = out
            if hop + 1 < cp.size:
                q, owned_id = next_q, next_id

        if cp.size == 1:
            merged = partials[0][0]
        else:
            outputs, lses = zip(*(partials[r] for r in range(cp.size)))
            packed = pack_partials(*outputs, *lses)
            merged = merge_attention(*all_to_all(*packed, comm=cp))
        return o_proj(merged, h, self.o_weight), kv_writes


class PassQLayer(oi.Module):
    def __init__(self, cfg: PassQConfig, layer: int, kv: oi.CacheGroup, cp: oi.CommGroup, *, dual_stream: bool):
        p = f"layers.{layer}"
        self.eps = cfg.eps
        self.attn = PassQAttention(cfg, layer, kv, cp, dual_stream=dual_stream)
        self.mlp_norm = oi.Parameter([cfg.hidden], BF16, name=f"{p}.mlp_norm.weight")
        self.gate_up = oi.Parameter([2 * cfg.intermediate, cfg.hidden], BF16, name=f"{p}.gate_up.weight")
        self.down = oi.Parameter([cfg.hidden, cfg.intermediate], BF16, name=f"{p}.down.weight")

    def forward(self, h: oi.Tensor, step: oi.Step, owned_id: oi.Tensor, owned_t: oi.Tensor, batch_ids: oi.Tensor):
        h, kv_writes = self.attn(h, step, owned_id, owned_t, batch_ids)
        return mlp(h, self.mlp_norm, self.gate_up, self.down, eps=self.eps), kv_writes


class PassQModel(oi.Module):
    def __init__(self, cfg: PassQConfig, cp: oi.CommGroup, *, dual_stream=True, debug=False):
        self.cfg = cfg
        self.cp = cp
        self.debug = debug
        self.kv = oi.CacheGroup.paged("kv", block_size=cfg.local_block * cp.size)
        self.embed_tokens = oi.Parameter([cfg.vocab, cfg.hidden], BF16, name="embed_tokens.weight")
        self.layers = oi.ModuleList(
            PassQLayer(cfg, i, self.kv, cp, dual_stream=dual_stream) for i in range(cfg.layers)
        )
        self.norm = oi.Parameter([cfg.hidden], BF16, name="norm.weight")
        self.lm_head = oi.Parameter([cfg.vocab, cfg.hidden], BF16, name="lm_head.weight")

    @oi.entry(chunkable=True)
    def forward(self, step: oi.Step):
        batch_ids = step.input("batch_id", [oi.B], I32, default=-1)
        h, owned_id, owned_t = select_embed(
            step.token_ids, step.positions, step.cu_seqlens_q, batch_ids, self.embed_tokens,
            rank=self.cp.rank, size=self.cp.size,
        )
        for layer in self.layers:
            h, kv_writes = layer(h, step, owned_id, owned_t, batch_ids)

        req_ids, toks = sample_owned(
            h, self.norm, self.lm_head, owned_t, step.sample_indices, batch_ids, eps=self.cfg.eps,
        )
        if self.cp.size > 1:
            next_ids = gather_tokens(req_ids, toks, batch_ids, comm=self.cp, ranks=self.cp.size)
        else:
            next_ids = local_tokens(req_ids, toks, batch_ids)

        out = {"oi.next_ids": next_ids}
        if self.debug:
            out.update(owned_batch_id=owned_id, kv_writes=kv_writes, layer_out=h)
        return out


def build_engine(checkpoint, cfg=PassQConfig(), *, ranks=(0, 1, 2, 3), dual_stream=True, debug=False,
                 memory=2 << 30, max_seq_len=64, max_tokens=64, max_rows=4):
    def build(groups):
        return PassQModel(cfg, groups["cp"], dual_stream=dual_stream, debug=debug)

    return oi.Engine(
        build, checkpoint, ranks=[list(ranks)], groups={"cp": len(ranks)}, memory=memory,
        max_seq_len=max_seq_len, max_tokens=max_tokens, max_rows=max_rows, executor=oi.Serial(buckets=[4]),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--devices", default="0,0,0,0", help="GPU indices for the four ranks")
    parser.add_argument("--steps", type=int, default=6, help="decode steps after the prompt")
    parser.add_argument("--reference-only", action="store_true", help="run the NumPy model on CPU")
    args = parser.parse_args()
    prompts = list(DEFAULT_PROMPTS)
    batch_ids = list(range(len(prompts)))
    with tempfile.TemporaryDirectory() as tmp:
        weights = write_synthetic_checkpoint(tmp)
        if args.reference_only:
            tokens, _ = simulate_pass_q_numpy(prompts, batch_ids, args.steps, weights)
        else:
            devices = [int(d) for d in args.devices.split(",")]
            with build_engine(tmp).start(devices=devices) as engine:
                tokens = engine.generate(prompts, 1 + args.steps, inputs=[{"batch_id": i} for i in batch_ids])
        print(tokens)


if __name__ == "__main__":
    main()
