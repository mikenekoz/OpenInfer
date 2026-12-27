"""Ring attention: a model whose tokens, and their KV, are spread over several GPUs. For prompts that are
too long for one.

    python ring.py QWEN3.5-4B-CHECKPOINT [--gpus 0,1,2,3] [--port 8000]

Tokens go to the ranks in turn, BLOCK at a time by position. A rank computes everything for its own
tokens; only in attention does it need the others'. There

- in prefill the queries travel: each rank lets its own look at the keys it has itself, sends them on
  with what they have got so far, and goes on with those that come in. After a full circle each query has
  seen every key and is back home. (Keys stay where they are: there are as many as the prompt is long,
  while queries are only those of this step.)
- in decode, one token per sequence, a ring would be mostly waiting: every rank has the new tokens, looks
  at its own keys, and the parts are put together. The rank whose turn it is keeps the token's KV.

`RingAttention.forward` below is all of it. What a page of the cache is does not change for the
scheduler and the prefix cache: `size * BLOCK` tokens, of which each rank stores its BLOCK.

The model is the attention layers of Qwen3.5-4B without the recurrent ones in between, for which there is
no such split: real weights to check numbers with, but it does not write sense.
"""

import argparse
import os
import sys

import openinfer as oi

_HERE = os.path.dirname(os.path.abspath(__file__))
for _rel in ("../comm", "../qwen3_5"):
    _p = os.path.abspath(os.path.join(_HERE, _rel))
    if _p not in sys.path:
        sys.path.insert(0, _p)
from collectives import all_gather, all_reduce, shift  # noqa: E402
from qwen3_5 import (  # noqa: E402
    BF16, BLOCK, HF, MLP, Attention, Config, embedding, head, norm, sample_tokens)

own_tokens = oi.op("kernel/own_tokens.cu")
own_slots = oi.op("kernel/own_slots.cu")
# a layer's queries, with what they have seen so far (nothing), and its keys and values into the cache
queries = oi.op("kernel/queries.cu")
# goes on with the keys and values that this rank has
attend = oi.op("kernel/attend.cu")
# what the queries make of all they have seen
finish = oi.op("kernel/finish.cu")


class Tokens:
    """The tokens of a step that this rank works on: its own in prefill, all of them in decode."""

    def __init__(self, step: oi.Step, cp: oi.CommGroup, kv: oi.CacheGroup, apart: bool):
        slots = step.paged(kv).write_slots
        self.apart, self.pages, self.cp = apart, step.paged(kv).block_table, cp
        if self.apart:
            pick = lambda r: own_tokens(step.token_ids, step.positions, step.cu_seqlens_q, slots,  # noqa: E731
                                        step.sample_indices, rank=r, size=cp.size, block=BLOCK)
            # everyone can tell which tokens the others have
            self.of = {r: pick(r) for r in range(cp.size)}
            self.ids, self.positions, self.offsets, self.slots, self.sampled = self.of[cp.rank]
        else:
            self.ids, self.positions, self.offsets = step.token_ids, step.positions, step.cu_seqlens_q
            self.slots, self.sampled = own_slots(slots, rank=cp.rank, size=cp.size, block=BLOCK), step.sample_indices


class RingAttention(oi.Module):
    def __init__(self, cfg: Config, layer: int, kv: oi.CacheGroup, cp: oi.CommGroup):
        self.cfg, self.cp = cfg, cp
        self.weights = Attention(cfg, layer, kv)  # and the cache: those of the usual attention, which is not run

    def forward(self, h, tokens: Tokens):
        c, cp, w = self.cfg, self.cp, self.weights
        q, gate, state = queries(h, w.norm, w.proj, w.q_norm, w.k_norm, tokens.positions, tokens.slots,
                                 out=[w.cache.k, w.cache.v], heads=c.heads, eps=c.eps, **c.rope)

        def look(state, q, offsets, positions):
            return attend(state, q, w.cache.k, w.cache.v, tokens.pages, offsets, positions,
                          scale=c.head_dim ** -0.5, rank=cp.rank, size=cp.size)

        if tokens.apart:
            for hop in range(cp.size):
                _, positions, offsets, _, _ = tokens.of[(cp.rank - hop) % cp.size]  # whose queries are here
                state = shift(look(state, q, offsets, positions), cp)
                if hop < cp.size - 1:
                    q = shift(q, cp)
        else:
            state = all_gather(look(state, q, tokens.offsets, tokens.positions), cp)
        return finish(h, state, gate, w.o)


class Layer(oi.Module):
    def __init__(self, cfg: Config, layer: int, kv: oi.CacheGroup, cp: oi.CommGroup):
        self.attention = RingAttention(cfg, layer, kv, cp)
        self.mlp = MLP(cfg, layer)

    def forward(self, h, tokens: Tokens):
        return self.mlp(self.attention(h, tokens))


class Model(oi.Module):
    """`cp`: the ranks that share the tokens."""

    def __init__(self, cfg: Config, cp: oi.CommGroup):
        self.cp, self.eps = cp, cfg.eps
        self.kv = oi.CacheGroup.paged("kv", block_size=BLOCK * cp.size)
        self.embed_tokens = oi.Parameter([cfg.vocab, cfg.hidden], BF16, name=f"{HF}.embed_tokens.weight")
        self.layers = oi.ModuleList(Layer(cfg, i, self.kv, cp) for i in range(cfg.layers) if cfg.is_full_attention(i))
        self.norm = norm(f"{HF}.norm.weight", cfg.hidden)

    @oi.entry(chunkable=True)
    def read(self, step: oi.Step):
        return self._compute(step, apart=True)

    @oi.entry
    def advance(self, step: oi.Step):
        return self._compute(step, apart=False)

    def _compute(self, step, *, apart):
        tokens = Tokens(step, self.cp, self.kv, apart)
        h = embedding(tokens.ids, self.embed_tokens)
        for layer in self.layers:
            h = layer(h, tokens)
        logits = head(h, tokens.sampled, self.norm, self.embed_tokens, eps=self.eps)
        if tokens.apart:  # each row's are zero but on the rank that has its last token
            logits = all_reduce(logits, self.cp)
        return sample_tokens(logits, step)


def engine(checkpoint: str, ranks: list[int], *, memory: int, max_seq_len: int = 8192, max_tokens: int = 2048,
           max_rows: int = 16) -> oi.Engine:
    """`ranks`: those that share the tokens. Every row can leave most of a block unused on every rank: with many
    rows the activations take much more than the tokens need."""
    cfg = Config.from_checkpoint(checkpoint)
    return oi.Engine(lambda groups: Model(cfg, groups["cp"]), checkpoint, ranks=[ranks],
                     groups={"cp": len(ranks)}, memory=memory, max_seq_len=max_seq_len, max_tokens=max_tokens,
                     max_rows=max_rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("--gpus", type=lambda s: [int(g) for g in s.split(",")], default=[0])
    ap.add_argument("--memory-gb", type=float, default=12)
    ap.add_argument("--port", type=int, default=8000)
    a = ap.parse_args()
    lm = engine(a.checkpoint, list(range(len(a.gpus))), memory=int(a.memory_gb * (1 << 30)))
    raise SystemExit(oi.serve(lambda p, req: p.lm.advance.loop(p.lm.read.scan(req.tokens)), lm=lm, devices=a.gpus, port=a.port))
