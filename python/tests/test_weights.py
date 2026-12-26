import json
from pathlib import Path

import pytest

import openinfer as oi
from made_up import declare

K = Path(__file__).parents[2] / "examples" / "qwen3_5" / "kernel"
BF16, F32, I32 = oi.bf16, oi.f32, oi.i32

add = declare("add", "bf16 x[N, H], bf16 w[...] -> bf16 y[N, H]")
embedding = oi.op(K / "embedding.cu")


class MLP(oi.Module):
    def __init__(self, hf: str, lo: int, hi: int):
        g = oi.src(f"{hf}.gate_proj.weight").slice(0, lo, hi)
        u = oi.src(f"{hf}.up_proj.weight").slice(0, lo, hi)
        self.gate_up = oi.Parameter([2 * (hi - lo), 8], BF16, source=oi.concat([g, u], dim=0))
        # the same rows of gate_proj again: shares the manifest ops
        self.gate = oi.Parameter([hi - lo, 8], BF16, source=g)
        self.bias = oi.Parameter([8], F32, source=oi.src(f"{hf}.bias").cast(F32))

    def forward(self, x):
        return add(add(x, self.gate_up), self.gate)


class Model(oi.Module):
    def __init__(self):
        self.embed = oi.Parameter([100, 8], BF16, name="model.embed_tokens.weight")
        self.mlp = MLP("model.layers.0.mlp", 2, 6)
        self.norm = oi.Parameter([8], BF16)  # no source: the checkpoint tensor named "norm"

    def forward(self, ids):
        h = embedding(ids, self.embed)
        return add(self.mlp(h), self.norm)


def trace(m):
    return oi.trace(m, inputs={"ids": oi.Input([oi.T], I32)})


def test_manifest_from_recipes():
    g = trace(Model())
    m = g.weights
    m.validate()
    ops, targets = m.data["ops"], {t["name"]: t for t in m.data["targets"]}
    assert sorted(targets) == ["mlp.gate", "mlp.gate_up", "model.embed_tokens.weight", "norm"]
    assert targets["norm"]["shape"] == [8] and targets["norm"]["dtype"] == "bf16"
    assert ops[targets["norm"]["value"][0]] == {"op": "source", "key": "norm"}
    gate_up = ops[targets["mlp.gate_up"]["value"][0]]
    assert gate_up["op"] == "concat" and gate_up["axis"] == 0
    # gate's slice is the first concat input: one op, used twice
    assert targets["mlp.gate"]["value"] == gate_up["xs"][0]
    assert ops[gate_up["xs"][0][0]] == {"op": "slice", "axis": 0, "start": 2, "end": 6, "x": [0, 0]}
    # unused parameters (bias) are not in the manifest
    assert "mlp.bias" not in targets
    assert json.loads(m.to_json()) == m.data
    assert "4 weights" in repr(m)


def test_names_from_a_root():
    model = Model()

    class Head(oi.Module):
        def __init__(self, embed):
            self.table = embed

        def forward(self, ids):
            return embedding(ids, self.table)

    head = Head(model.embed)
    model.head = head
    g = oi.trace(head, inputs={"ids": oi.Input([oi.T], I32)}, root=model)
    # the explicit name wins over both paths (embed, head.table)
    assert [t["name"] for t in g.data["tensors"] if t["kind"] == "weight"] == ["model.embed_tokens.weight"]
    manifest = oi.weight_manifest(trace(model), g)
    assert len(manifest.data["targets"]) == 4


def test_name_rules():
    shared = oi.Parameter([100, 8], BF16)

    class TwoPaths(oi.Module):
        def __init__(self):
            self.a = shared
            self.b = shared

        def forward(self, ids):
            return embedding(ids, self.a)

    with pytest.raises(ValueError, match="several paths; give it a name="):
        trace(TwoPaths())

    class Clash(oi.Module):
        def __init__(self):
            self.a = oi.Parameter([100, 8], BF16, name="x")
            self.b = oi.Parameter([100, 8], BF16, name="x")

        def forward(self, ids):
            return embedding(ids, self.a)

    with pytest.raises(ValueError, match="two different parameters are named 'x'"):
        trace(Clash())

    for bad in ["", 3]:
        with pytest.raises(ValueError, match="non-empty str"):
            oi.Parameter([2], BF16, name=bad)

    # a back-reference to an ancestor does not loop
    class Child(oi.Module):
        def __init__(self, parent):
            self.parent = parent
            self.w = oi.Parameter([100, 8], BF16)

        def forward(self, ids):
            return embedding(ids, self.w)

    class Parent(oi.Module):
        def __init__(self):
            self.child = Child(self)

        def forward(self, ids):
            return self.child(ids)

    assert [n for n, _ in Parent().named_parameters()] == ["child.w"]
    assert [t["name"] for t in trace(Parent()).data["tensors"] if t["kind"] == "weight"] == ["child.w"]

    # the same name for different objects across graphs
    g1, g2 = trace(Model()), trace(Model())
    with pytest.raises(ValueError, match="different Parameter in two graphs"):
        oi.weight_manifest(g1, g2)


def test_manifest_across_entries():
    from openinfer.graph import trace_entries

    class Multi(oi.Module):
        def __init__(self):
            self.embed = oi.Parameter([100, 8], BF16, name="model.embed_tokens.weight")
            self.mlp = MLP("model.layers.0.mlp", 2, 6)
            self.refine_norm = oi.Parameter([8], BF16)
            self.unused = oi.Parameter([4], F32)

        @oi.entry(chunkable=True)
        def read(self, step):
            return self.mlp(embedding(step.token_ids, self.embed))

        @oi.entry(positions="reuse")
        def refine(self, step, hidden: oi.Input([oi.T, 8], BF16)):
            return add(hidden, self.refine_norm)

        @oi.entry
        def advance(self, step):
            h = self.mlp(embedding(step.token_ids, self.embed))
            return add(h, self.refine_norm)

    entries = trace_entries(Multi(), oi.StepInputs(max_blocks=0))
    manifest = oi.weight_manifest(*entries)
    manifest.validate()
    assert manifest.data == oi.weight_manifest(*(e.graph for e in entries)).data
    targets = {t["name"]: t for t in manifest.data["targets"]}
    assert sorted(targets) == ["mlp.gate", "mlp.gate_up", "model.embed_tokens.weight", "refine_norm"]

    other_entries = trace_entries(Multi(), oi.StepInputs(max_blocks=0))
    with pytest.raises(ValueError, match="different Parameter in two graphs"):
        oi.weight_manifest(entries[0], other_entries[2])


def test_expression_errors():
    with pytest.raises(TypeError, match="checkpoint tensor name"):
        oi.src("")
    with pytest.raises(ValueError, match="non-negative int"):
        oi.src("w").slice(0, -1, 2)
    with pytest.raises(TypeError, match="non-empty list"):
        oi.concat([])
    with pytest.raises(TypeError, match="oi.src"):
        oi.Parameter([2], BF16, source="w")
    assert repr(oi.src("w").transpose()).startswith("permute(oi.src('w')")


def test_rust_rejects_bad_manifests():
    m = trace(Model()).weights
    m.data["ops"][1]["x"] = [5, 0]  # a later op
    with pytest.raises(ValueError, match="op 1"):
        m.validate()


def checkpoint():
    import os

    path = Path(os.environ.get("OPENINFER_QWEN3_5_4B", Path.home() / "models" / "Qwen3.5-4B"))
    return path if (path / "model.safetensors.index.json").is_file() else None


def test_example_weights_against_the_checkpoint():
    import importlib.util

    spec = importlib.util.spec_from_file_location("qwen3_5_example", K.parent / "qwen3_5.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    m = mod.trace().weights
    m.validate()
    targets = {t["name"]: t for t in m.data["targets"]}
    assert len(targets) == 306  # 24 DeltaNet layers x 10, 8 attention layers x 8, embedding, final norm
    assert targets["layers.0.mlp.gate_up"]["shape"] == [18432, 2560]
    assert targets["layers.0.mixer.dt_bias"]["dtype"] == "f32"
    path = checkpoint()
    if path is None:
        pytest.skip("no Qwen3.5-4B checkpoint")
    # every text tensor of the checkpoint is used: what is left is the vision encoder and MTP head
    unused = m.check(path)
    assert unused == {"model.visual": 297, "mtp.fc": 1, "mtp.layers": 11, "mtp.norm": 1,
                      "mtp.pre_fc_norm_embedding": 1, "mtp.pre_fc_norm_hidden": 1}
    # a recipe the checkpoint cannot satisfy names the problem
    m.data["targets"][0]["shape"] = [7]
    with pytest.raises(ValueError, match=m.data["targets"][0]["name"]):
        m.check(path)
