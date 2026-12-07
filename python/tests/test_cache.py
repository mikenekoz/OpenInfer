import json
from pathlib import Path

import pytest

import openinfer as oi

K = Path(__file__).parents[2] / "examples" / "qwen3_5" / "kernel"
BF16, I32, F32 = oi.bf16, oi.i32, oi.f32

kv_write = oi.register_op(
    "kv_write", source=K / "kv_write.cu", inputs=[BF16, BF16, I32], outputs=[BF16, BF16], writes=[0, 1],
)
attend = oi.register_op(
    "paged_attention", source=K / "paged_attention.cu", inputs=[BF16, BF16, BF16, I32, I32, I32],
    outputs=[BF16], attrs=oi.Attrs(scale=F32),
)
# a recurrent op: reads x, updates its state in place, returns y
recur = oi.register_op(
    "recur", source=K / "add.cu", inputs=[BF16, I32, I32, I32], outputs=[F32, BF16], writes=[0],
    shape=lambda x, cu, i, o: [x],
)


class Attn(oi.Module):
    def __init__(self, kv, layer):
        self.cache = kv.entry(layers=[layer], k=oi.CachePart([16, 2, 8], BF16), v=oi.CachePart([16, 2, 8], BF16))

    def forward(self, x, slots, table, cu, lens):
        q = x.view(oi.T, 2, 8)
        assert kv_write(q, q, slots, out=[self.cache.k, self.cache.v]) is None
        return attend(q, self.cache.k, self.cache.v, table, cu, lens, scale=0.25).view(oi.T, 16)


class Recurrent(oi.Module):
    def __init__(self, state):
        self.state = state.entry(s=oi.CachePart([2, 8, 8], F32))

    def forward(self, x, cu, ins, outs):
        return recur(x, cu, ins, outs, out=self.state.s)


class Hybrid(oi.Module):
    def __init__(self):
        kv = oi.CacheGroup.paged("full_kv", block_size=16)
        replay = oi.CacheGroup.paged("replay", block_size=32, layout="unit_major")
        state = oi.CacheGroup.state("state", checkpoint_align=64, replay=(replay, "replay"))
        self.rec = Recurrent(state)
        self.attn = Attn(kv, 1)
        self.replay_log = replay.entry(name="log", x=oi.CachePart([32, 16], BF16))

    def forward(self, x, slots, table, cu, lens, in_slots, out_slots):
        h = self.rec(x, cu, in_slots, out_slots)
        return self.attn(h, slots, table, cu, lens)


INPUTS = {
    "x": oi.Input([oi.T, 16], BF16), "slots": oi.Input([oi.T], I32), "table": oi.Input([oi.B, 8], I32),
    "cu": oi.Input([oi.B + 1], I32), "lens": oi.Input([oi.B], I32),
    "in_slots": oi.Input([oi.B], I32), "out_slots": oi.Input([oi.B], I32),
}


def test_trace_exports_caches():
    g = oi.trace(Hybrid(), inputs=INPUTS)
    g.validate()
    g.cache.validate()
    caches = [t for t in g.data["tensors"] if t["kind"] == "cache"]
    assert [(t["group"], t["entry"], t["part"], t["shape"]) for t in caches] == [
        ("state", "rec.state", "s", [2, 8, 8]),
        ("full_kv", "attn.cache", "k", [16, 2, 8]),
        ("full_kv", "attn.cache", "v", [16, 2, 8]),
    ]
    k, v, s = (next(t["id"] for t in caches if t["part"] == p) for p in "kvs")
    nodes = g.data["nodes"]
    assert nodes[0]["outputs"][0] == s  # recur: the state is output 0, y output 1
    assert nodes[1]["outputs"] == [k, v]  # kv_write writes both parts
    assert nodes[2]["inputs"][1:3] == [k, v]  # attention reads them

    spec = g.cache.data
    assert spec["base_block_size"] == 16  # gcd(64, 16, 32)
    assert [x["name"] for x in spec["groups"]] == ["state", "full_kv", "replay"]
    assert spec["groups"][0]["replay"] == {"from": "replay", "graph": "replay"}
    assert spec["groups"][1]["entries"] == [{"name": "attn.cache", "layers": [1], "parts": [
        {"name": "k", "shape": [16, 2, 8], "dtype": "bf16"}, {"name": "v", "shape": [16, 2, 8], "dtype": "bf16"}]}]
    assert spec["groups"][2]["layout"] == "unit_major"
    assert spec["groups"][2]["entries"][0]["name"] == "log"  # given, not its attribute path
    assert json.loads(g.cache.to_json()) == spec
    assert "full_kv (paged, 1 entries)" in repr(g.cache)


def test_graph_without_caches():
    class Plain(oi.Module):
        def forward(self, x):
            return x

    g = oi.trace(Plain(), inputs={"x": oi.Input([oi.T], BF16)})
    assert g.cache is None
    g.validate()


def test_base_block_size_is_checked_by_rust():
    g = oi.trace(Hybrid(), inputs=INPUTS, base_block_size=24)
    with pytest.raises(ValueError, match="not a positive multiple of base_block_size 24"):
        g.validate()


def test_graph_cache_mismatch_is_caught():
    g = oi.trace(Hybrid(), inputs=INPUTS)
    g.cache.data["groups"][1]["entries"][0]["parts"][0]["shape"] = [16, 2, 4]
    with pytest.raises(ValueError, match=r"full_kv/attn.cache/k is bf16 \[16, 2, 8\] in the graph"):
        g.validate()
    g.cache = None
    with pytest.raises(ValueError, match="no cache spec"):
        g.validate()


def test_write_errors():
    kv = oi.CacheGroup.paged("kv", block_size=16)

    class M(oi.Module):
        def __init__(self, out):
            self.c = kv.entry(k=oi.CachePart([16, 2, 8], BF16), v=oi.CachePart([16, 2, 8], BF16))
            self.out = out

        def forward(self, x, s):
            q = x.view(oi.T, 2, 8)
            return kv_write(q, q, s, out=self.out(self, q))

    def run(out):
        oi.trace(M(out), inputs={"x": oi.Input([oi.T, 16], BF16), "s": oi.Input([oi.T], I32)})

    with pytest.raises(TypeError, match=r"writes 2 cache parts \(out=\[...\]\), got 1"):
        run(lambda m, q: [m.c.k])
    with pytest.raises(TypeError, match="expected cache parts"):
        run(lambda m, q: [m.c.k, q])


def test_write_dtype_and_aliasing():
    kv = oi.CacheGroup.paged("kv", block_size=16)

    class M(oi.Module):
        def __init__(self, mode):
            self.c = kv.entry(k=oi.CachePart([16, 2, 8], BF16), v=oi.CachePart([16, 2, 8], BF16))
            self.f = oi.CacheGroup.paged("f32", block_size=16).entry(f=oi.CachePart([16, 2, 8], F32))
            self.mode = mode

        def forward(self, x, s):
            q = x.view(oi.T, 2, 8)
            if self.mode == "dtype":
                return kv_write(q, q, s, out=[self.c.k, self.f.f])
            if self.mode == "alias":
                return kv_write(q, self.c.k, s, out=[self.c.k, self.c.v])
            kv_write(q, q, s, out=[self.c.k, self.c.v])
            return attend(q, self.c.k, self.c.v, s, s, s, scale=1.0)

    inputs = {"x": oi.Input([oi.T, 16], BF16), "s": oi.Input([oi.T], I32)}
    with pytest.raises(TypeError, match="declared bf16, got f32"):
        oi.trace(M("dtype"), inputs=inputs)
    with pytest.raises(ValueError, match="both an input and out"):
        oi.trace(M("alias"), inputs=inputs)
    oi.trace(M("ok"), inputs=inputs).validate()


def test_unnamed_entry_outside_the_module():
    stray = oi.CacheGroup.paged("kv", block_size=16).entry(k=oi.CachePart([16, 2, 8], BF16))

    class M(oi.Module):
        def forward(self, x, s):
            q = x.view(oi.T, 2, 8)
            return attend(q, stray.k, stray.k, s, s, s, scale=1.0)

    with pytest.raises(ValueError, match="not part of the traced module"):
        oi.trace(M(), inputs={"x": oi.Input([oi.T, 16], BF16), "s": oi.Input([oi.T], I32)})


def test_entry_names_are_per_trace():
    # a layer traced alone, then inside a model: its entry takes the path of each trace
    kv = oi.CacheGroup.paged("kv", block_size=16)
    layers = [Attn(kv, 0), Attn(kv, 1)]
    args = {k: INPUTS[k] for k in ("x", "slots", "table", "cu", "lens")}
    alone = oi.trace(layers[1], inputs=args)
    assert [e["name"] for e in alone.cache.data["groups"][0]["entries"]] == ["cache"]

    class Two(oi.Module):
        def __init__(self):
            self.layers = oi.ModuleList(layers)

        def forward(self, x, slots, table, cu, lens):
            for layer in self.layers:
                x = layer(x, slots, table, cu, lens)
            return x

    g = oi.trace(Two(), inputs=args)
    g.validate()
    assert [e["name"] for e in g.cache.data["groups"][0]["entries"]] == ["layers.0.cache", "layers.1.cache"]
    assert {t["entry"] for t in g.data["tensors"] if t["kind"] == "cache"} == {"layers.0.cache", "layers.1.cache"}
    assert layers[1].cache.name is None

    # traced alone with root=: named from the whole model, and the whole model's cache spec
    model = Two()
    model.layers[1].parent = model  # a back-reference: walked once, not forever
    part = oi.trace(layers[1], inputs=args, root=model)
    assert part.cache.data == g.cache.data
    assert {t["entry"] for t in part.data["tensors"] if t["kind"] == "cache"} == {"layers.1.cache"}
    del model.layers[1].parent


def test_empty_entry_name():
    with pytest.raises(ValueError, match="non-empty str"):
        oi.CacheGroup.paged("kv", block_size=16).entry(name="", k=oi.CachePart([16, 2, 8], BF16))


def test_cache_part_is_not_an_output():
    class M(oi.Module):
        def __init__(self):
            self.c = oi.CacheGroup.paged("kv", block_size=16).entry(k=oi.CachePart([16, 2, 8], BF16))

        def forward(self, x):
            return {"y": x, "k": self.c.k}

    with pytest.raises(TypeError, match="cannot be a graph output"):
        oi.trace(M(), inputs={"x": oi.Input([oi.T], BF16)})


def test_declaration_errors():
    kv = oi.CacheGroup.paged("kv", block_size=16, window=4096, sink=4)
    assert kv.fields["coverage"] == {"sink_and_window": [4, 4096]}
    assert oi.CacheGroup.paged("w", block_size=16, window=8).fields["coverage"] == {"window": 8}
    with pytest.raises(ValueError, match="sink needs a window"):
        oi.CacheGroup.paged("kv", block_size=16, sink=4)
    with pytest.raises(ValueError, match="block_size must be a positive int"):
        oi.CacheGroup.paged("kv", block_size=0)
    with pytest.raises(ValueError, match="layout must be one of"):
        oi.CacheGroup.paged("kv", block_size=16, layout="rows")
    with pytest.raises(ValueError, match="replay is"):
        oi.CacheGroup.state("s", checkpoint_align=16, replay=(oi.CacheGroup.state("t", 16), "g"))
    with pytest.raises(ValueError, match="at least one part"):
        kv.entry()
    with pytest.raises(TypeError, match="expected oi.CachePart"):
        kv.entry(k=[16, 2])
    p = oi.CachePart([16, 2], BF16)
    e = kv.entry(k=p)
    with pytest.raises(ValueError, match="already belongs"):
        kv.entry(k=p)
    with pytest.raises(AttributeError, match="no part 'q'"):
        e.q
    with pytest.raises(ValueError, match="positive ints"):
        oi.CachePart([oi.T, 2], BF16)
    with pytest.raises(ValueError, match="distinct output indices"):
        oi.register_op("x", source=K / "add.cu", inputs=[BF16], outputs=[BF16], writes=[1])
    with pytest.raises(ValueError, match="both a cache write and in place"):
        oi.register_op("x", source=K / "add.cu", inputs=[BF16], outputs=[BF16], writes=[0], inplace={0: 0})
    with pytest.raises(ValueError, match="block_size 24"):
        oi.CacheSpec.build([("e", oi.CacheGroup.paged("a", 24).entry(x=oi.CachePart([1], BF16)))], 16).validate()
    assert len(oi.CachePart([1] * 7, BF16).shape) == 7
    with pytest.raises(ValueError, match="at most 7 dimensions"):
        oi.CachePart([1] * 8, BF16)


def test_version_matches_rust():
    from openinfer import _core
    from openinfer.cache import CACHE_SPEC_VERSION

    assert _core.CACHE_SPEC_VERSION == CACHE_SPEC_VERSION


# reads token ids, like an embedding would
attend_ids = oi.register_op(
    "attend_ids", source=K / "paged_attention.cu", inputs=[I32, BF16, BF16, I32, I32, I32], outputs=[BF16],
    attrs=oi.Attrs(scale=F32),
)


def test_step_inputs():
    kv = oi.CacheGroup.paged("kv", block_size=16)
    state = oi.CacheGroup.state("st", checkpoint_align=16)

    class M(oi.Module):
        def __init__(self):
            self.c = kv.entry(k=oi.CachePart([16, 2, 8], BF16), v=oi.CachePart([16, 2, 8], BF16))
            self.s = state.entry(s=oi.CachePart([2, 8, 8], F32))

        def forward(self, step):
            pages = step.paged(kv)
            assert step.paged("kv").block_table is pages.block_table  # each input is created once
            st = step.state(state)
            h = attend_ids(step.token_ids, self.c.k, self.c.v, pages.block_table, step.cu_seqlens_q, step.seq_lens,
                           scale=1.0)
            return {"oi.next_ids": recur(h, step.cu_seqlens_q, st.in_slots, st.out_slots, out=self.s.s)}

    g = oi.trace(M(), inputs=oi.StepInputs(max_blocks={"kv": 8}))
    g.validate()
    inputs = {t["name"]: t["shape"] for t in g.data["tensors"] if t["kind"] == "input"}
    assert inputs == {
        "oi.token_ids": ["T"], "oi.cache.kv.block_table": ["B", 8], "oi.cu_seqlens_q": ["(B+1)"],
        "oi.seq_lens": ["B"], "oi.cache.st.in_slots": ["B"], "oi.cache.st.out_slots": ["B"],
    }
    with pytest.raises(KeyError, match="no max_blocks for cache group 'other'"):
        oi.StepInputs(max_blocks={"kv": 8}).width("other")
    with pytest.raises(ValueError, match="names starting with 'oi.'"):
        oi.trace(M(), inputs={"oi.token_ids": oi.Input([oi.T], I32)})
