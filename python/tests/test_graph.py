import importlib.util
import json
import os
import shutil
from pathlib import Path

import pytest

import openinfer as oi
from made_up import declare

EXAMPLE = Path(__file__).parents[2] / "examples" / "qwen3_5"
TEST_KERNELS = Path(__file__).parents[2] / "crates" / "openinfer-core" / "tests" / "kernel"
K = EXAMPLE / "kernel"

embedding = oi.op(K / "embedding.cu")
rmsnorm = oi.op(TEST_KERNELS / "rmsnorm.cu")
argmax = oi.op(TEST_KERNELS / "argmax.cu")


class Norm(oi.Module):
    def __init__(self, hidden):
        self.weight = oi.Parameter([hidden], oi.bf16)

    def forward(self, x):
        return rmsnorm(x, self.weight, eps=1e-6, weight_offset_one=1)


class Tiny(oi.Module):
    def __init__(self, vocab=1000, hidden=64, layers=2):
        self.embed = oi.Parameter([vocab, hidden], oi.bf16, name="model.embed_tokens.weight")
        self.layers = oi.ModuleList(Norm(hidden) for _ in range(layers))
        self.unused = oi.Parameter([3], oi.f32)

    def forward(self, ids):
        h = embedding(ids, self.embed)
        for layer in self.layers:
            h = layer(h)
        right = h.slice(1, 32, 32)  # strided view: columns 32..64
        return {"next_ids": argmax(right), "hidden": h}


def tiny_graph():
    return oi.trace(Tiny(), inputs={"ids": oi.Input([oi.T], oi.i32)})


def test_dims():
    e = oi.T * 2 + oi.B // 3
    assert str(e) == "((T*2)+(B//3))"
    assert e.eval({"T": 5, "B": 7}) == 12
    assert oi.T * 1 is oi.T and oi.T + 0 is oi.T and 2 * 3 == 6
    assert e.symbols() == {"T", "B"}
    with pytest.raises(TypeError, match="truth value"):
        bool(oi.T)
    with pytest.raises(TypeError):
        oi.T + 1.5


def test_dim_simplification():
    # multiplying by zero folds away, so slicing from 0 adds no symbolic offset
    assert oi.T * 0 == 0 and 0 * oi.T == 0 and 0 // oi.T == 0
    assert oi.T * 0 + 5 == 5
    # adding a negative constant becomes subtraction
    assert str(oi.T + (-3)) == "(T-3)"
    assert str(oi.T - (-3)) == "(T+3)"


def test_negative_constants_reach_rust():
    for d in (oi.T * -2 + 10, -3 + oi.T, oi.T // -1 * -1, (oi.T - 4) * -1 + 3):  # all <= 4 at T=4
        class M(oi.Module):
            def forward(self, x):
                return argmax(x.slice(0, 0, d))

        g = oi.trace(M(), inputs={"x": oi.Input([oi.T, 64], oi.bf16)})
        g.validate()
        assert g.shapes(T=4)[1] == [d.eval({"T": 4}), 64], str(d)


def test_trace_structure():
    g = tiny_graph()
    d = g.data
    assert [op["name"] for op in d["ops"]] == ["embedding_bf16", "rmsnorm_bf16", "argmax_bf16"]
    assert d["ops"][1]["attrs"] == [["eps", "f32"], ["weight_offset_one", "i32"]]
    assert len(d["nodes"]) == 4  # embedding, 2 x rmsnorm, argmax; ops are shared
    assert d["nodes"][1]["op"] == d["nodes"][2]["op"] == 1
    weights = [t["name"] for t in d["tensors"] if t["kind"] == "weight"]
    assert weights == ["model.embed_tokens.weight", "layers.0.weight", "layers.1.weight"]  # unused omitted
    view = next(t for t in d["tensors"] if t["kind"] == "view")
    assert view == {"kind": "view", "id": view["id"], "of": view["of"], "offset": 32,
                    "shape": ["T", 32], "strides": [64, 1], "dtype": "bf16"}
    assert set(d["outputs"]) == {"next_ids", "hidden"}
    json.loads(g.to_json())


def test_rust_accepts_and_binds():
    g = tiny_graph()
    g.validate()
    shapes = g.shapes(T=5)
    out = g.data["outputs"]
    assert shapes[out["next_ids"]] == [5]
    assert shapes[out["hidden"]] == [5, 64]
    with pytest.raises(ValueError, match="symbol T is not bound"):
        g.shapes()


def test_sample_inputs():
    dtypes = {"temperature": "f32", "top_p": "f32", "top_k": "i32", "min_p": "f32",
              "seed": "i64", "top_logprobs": "i32"}

    class M(oi.Module):
        def forward(self, step):
            assert step.sample.temperature is step.sample.temperature
            return {name: getattr(step.sample, name) for name in dtypes}

    graph = oi.trace(M(), inputs=oi.StepInputs(max_blocks=0))
    graph.validate()
    assert {t["name"]: (t["shape"], t["dtype"]) for t in graph.data["tensors"]} == {
        f"oi.sample.{name}": (["B"], dtype) for name, dtype in dtypes.items()
    }


@pytest.mark.parametrize(("shape", "dtype"), [([oi.T], oi.i64), ([oi.B], oi.f32)])
def test_conflicting_sample_input(shape, dtype):
    class M(oi.Module):
        def forward(self, step):
            step._input("sample.seed", shape, dtype)
            return step.sample.seed

    with pytest.raises(ValueError, match=r"oi\.sample\.seed.*was declared"):
        oi.trace(M(), inputs=oi.StepInputs(max_blocks=0))


def test_rust_rejects_tampered_graph():
    g = tiny_graph()
    g.data["nodes"][0]["inputs"] = [0]
    with pytest.raises(ValueError, match="inputs"):
        g.validate()


def test_views():
    seen = {}

    class M(oi.Module):
        def forward(self, x):
            q = x.view(oi.T, 4, 16)  # [T, 64] -> [T, 4, 16]
            k = q.slice(1, 1, 2)  # heads 1..3, offset 16 in the root
            seen["k"] = k
            with pytest.raises(ValueError, match="contiguous"):
                k.view(oi.T, 32)
            with pytest.raises(ValueError, match="element counts"):
                x.view(oi.T, 65)
            return argmax(k.slice(1, 0, 1).view(oi.T, 16))

    with pytest.raises(ValueError, match="contiguous"):
        oi.trace(M(), inputs={"x": oi.Input([oi.T, 64], oi.bf16)})

    class M2(oi.Module):
        def forward(self, x):
            k = x.view(oi.T, 4, 16).slice(1, 1, 2)
            seen["k"] = k
            return argmax(k)

    g = oi.trace(M2(), inputs={"x": oi.Input([oi.T, 64], oi.bf16)})
    view = g.data["tensors"][seen["k"].id]
    assert view["of"] == 0 and view["offset"] == 16 and view["strides"] == [64, 16, 1]
    g.validate()
    assert g.shapes(T=3)[seen["k"].id] == [3, 2, 16]


def test_unflatten_a_strided_slice():
    seen = {}

    class M(oi.Module):
        def forward(self, x):
            k = x.slice(1, 32, 16).unflatten(1, [2, 8])  # columns 32..48 of [T, 64] as [T, 2, 8]
            seen["k"] = k
            with pytest.raises(ValueError, match="unflatten"):
                x.unflatten(1, [3, 20])
            return argmax(k)

    g = oi.trace(M(), inputs={"x": oi.Input([oi.T, 64], oi.bf16)})
    view = g.data["tensors"][seen["k"].id]
    assert view["of"] == 0 and view["offset"] == 32 and view["strides"] == [64, 8, 1]
    assert view["shape"] == ["T", 2, 8]
    g.validate()
    assert g.shapes(T=3)[seen["k"].id] == [3, 2, 8]


def test_view_ignores_strides_of_size_one_dims():
    seen = {}

    class M(oi.Module):
        def forward(self, x):
            row = x.slice(0, 2, 1)  # [1, 64], stride 64 kept on the size-1 dim
            assert row.is_contiguous()
            flat = row.view(64)
            seen["flat"] = flat
            return argmax(flat.view(1, 64))

    g = oi.trace(M(), inputs={"x": oi.Input([8, 64], oi.bf16)})
    view = g.data["tensors"][seen["flat"].id]
    assert view["offset"] == 128 and view["strides"] == [1]
    g.validate()
    # a slice starting at 0 has no offset expression at all
    class N(oi.Module):
        def forward(self, x):
            return argmax(x.slice(0, 0, oi.T - 1))

    g = oi.trace(N(), inputs={"x": oi.Input([oi.T, 64], oi.bf16)})
    assert g.data["tensors"][1]["offset"] == 0


def test_slice_of_row_with_symbolic_offset():
    class M(oi.Module):
        def forward(self, x):
            return argmax(x.slice(0, oi.T - 1, 1))  # last token

    g = oi.trace(M(), inputs={"x": oi.Input([oi.T, 64], oi.bf16)})
    view = g.data["tensors"][1]
    assert view["offset"] == "((T-1)*64)"
    g.validate()
    assert g.shapes(T=4)[2] == [1]


def test_call_errors():
    x_spec = {"x": oi.Input([oi.T, 64], oi.bf16)}

    def run(body):
        class M(oi.Module):
            def __init__(self):
                self.w = oi.Parameter([64], oi.bf16)

            def forward(self, x):
                return body(self, x)

        return oi.trace(M(), inputs=x_spec)

    with pytest.raises(RuntimeError, match="outside oi.trace"):
        argmax(None)
    with pytest.raises(TypeError, match="takes the inputs x, w, got 1"):
        run(lambda m, x: rmsnorm(x, eps=1.0, weight_offset_one=0))
    with pytest.raises(TypeError, match="must be i32"):
        run(lambda m, x: embedding(x, m.w))
    with pytest.raises(TypeError, match="have no value"):
        run(lambda m, x: rmsnorm(x, m.w, eps=1e-6))
    with pytest.raises(TypeError, match="unknown attrs"):
        run(lambda m, x: rmsnorm(x, m.w, eps=1e-6, weight_offset_one=1, extra=2))
    with pytest.raises(TypeError, match="must be an int"):
        run(lambda m, x: rmsnorm(x, m.w, eps=1e-6, weight_offset_one=1.5))
    with pytest.raises(ValueError, match="does not fit"):
        run(lambda m, x: rmsnorm(x, m.w, eps=1e-6, weight_offset_one=2**31))


def has_gpu() -> bool:
    return shutil.which("nvidia-smi") is not None


def load_example():
    spec = importlib.util.spec_from_file_location("qwen3_5_example", EXAMPLE / "qwen3_5.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_example_traces():
    mod = load_example()
    g = mod.trace(mod.Config(layers=4))  # 3 Gated DeltaNet layers, then full attention
    g.validate()
    out = g.data["outputs"]
    samples = ["oi.next_ids", "oi.logprobs", "oi.top_logprobs.ids", "oi.top_logprobs.values"]
    assert list(out) == samples
    shapes = g.shapes(T=3, B=2)
    assert [shapes[out[n]] for n in samples] == [[2], [2], [2, 20], [2, 20]]
    # the sampler's per-row inputs, typed
    inputs = {t["name"]: t["dtype"] for t in g.data["tensors"] if t["kind"] == "input" and "sample." in t["name"]}
    assert inputs == {"oi.sample.temperature": "f32", "oi.sample.top_p": "f32", "oi.sample.top_k": "i32",
                      "oi.sample.min_p": "f32", "oi.sample.seed": "i64", "oi.sample.top_logprobs": "i32"}
    ckpt = next(t for t in g.data["tensors"] if t.get("name") == "oi.cache.delta_state.ckpt_slots")
    assert (ckpt["kind"], ckpt["dtype"], ckpt["shape"]) == ("input", "i32", ["T"])
    for node in g.data["nodes"]:
        if g.data["ops"][node["op"]]["name"] == "gated_delta_net":
            assert node["inputs"][-1] == ckpt["id"]
    # a layer is two of them
    names = [g.data["ops"][n["op"]]["name"] for n in g.data["nodes"]]
    assert names == ["embedding_bf16", *["gated_delta_net", "mlp"] * 3, "full_attention", "mlp", "head", "sample"]
    groups = {grp["name"]: grp for grp in g.cache.data["groups"]}
    assert [e["name"] for e in groups["full_kv"]["entries"]] == ["layers.3.mixer.cache"]
    assert groups["full_kv"]["entries"][0]["parts"][0]["shape"] == [16, 4, 256]
    assert [e["name"] for e in groups["delta_state"]["entries"]] == [f"layers.{i}.mixer.cache" for i in range(3)]
    assert [p["shape"] for p in groups["delta_state"]["entries"][0]["parts"]] == [[3, 8192], [32, 128, 128]]
    # the debug graph also outputs every layer's hidden state and the logits
    d = mod.trace(mod.Config(layers=4), debug=True)
    assert list(d.data["outputs"]) == samples + ["hidden.0", "hidden.1", "hidden.2", "hidden.3", "logits"]
    assert d.shapes(T=3, B=2)[d.data["outputs"]["logits"]] == [2, 248320]


def test_resolve_reports_compile_errors(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENINFER_CACHE_DIR", str(tmp_path / "cache"))
    (tmp_path / "broken.cu").write_text('OI_OP("T x[N] -> T y[N]")\nthis is not CUDA\n')
    op = oi.op(tmp_path / "broken.cu")

    class M(oi.Module):
        def forward(self, x):
            return op(x)

    g = oi.trace(M(), inputs={"x": oi.Input([oi.T], oi.bf16)})
    # without nvcc (e.g. a Mac) the toolchain error comes first
    with pytest.raises(RuntimeError, match="failed to compile .*broken.cu|cannot find nvcc"):
        g.resolve_ops()


@pytest.mark.skipif(not has_gpu(), reason="needs nvcc and a GPU")
def test_example_ops_compile_and_load(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENINFER_CACHE_DIR", str(tmp_path / "cache"))
    mod = load_example()
    g = mod.trace(mod.Config(layers=4))
    resolved = g.resolve_ops()
    assert [name for name, _ in resolved] == [op["name"] for op in g.data["ops"]]
    libs = [Path(lib) for _, lib in resolved]
    assert all(lib.is_file() and lib.parent == tmp_path / "cache" / "ops" for lib in libs)
    assert len(set(libs)) == len(resolved)  # one library per source file
    mtimes = [lib.stat().st_mtime_ns for lib in libs]
    # the second time everything comes from the cache
    assert g.resolve_ops() == resolved
    assert [lib.stat().st_mtime_ns for lib in libs] == mtimes


def test_save_load(tmp_path):
    g = tiny_graph()
    g.save(tmp_path / "g.json")
    assert oi.Graph.load(tmp_path / "g.json").data == g.data


def test_memory_plan():
    g = tiny_graph()  # embedding -> norm -> norm -> argmax over a slice; "hidden" is an output
    plan = g.memory_plan(T=100)
    out = g.data["outputs"]
    block = 100 * 64 * 2
    assert plan.slots[0] is None  # the ids input is not planned
    assert plan.slots[out["hidden"]][1] == block
    assert plan.size >= plan.lower_bound >= 2 * block
    assert "MiB" in repr(plan)
    with pytest.raises(ValueError, match="symbol T is not bound"):
        g.memory_plan()


def test_example_memory_plan_writes_over_h():
    mod = load_example()
    g = mod.trace(mod.Config(layers=4))
    plan = g.memory_plan(T=8192, B=256)
    names = [g.data["ops"][n["op"]]["name"] for n in g.data["nodes"]]
    in_place = [names[node] for node, _, _ in plan.inplace]
    # both halves of every layer write over h
    assert in_place == ["gated_delta_net", "mlp"] * 3 + ["full_attention", "mlp"]
    for node, output, inp in plan.inplace:
        assert plan.slots[output][0] == plan.slots[inp][0]
    # outputs are never overwritten: with debug outputs the layers that would overwrite them do not
    d = mod.trace(mod.Config(layers=4), debug=True)
    outs = set(d.data["outputs"].values())
    assert not [i for _, _, i in d.memory_plan(T=64, B=4).inplace if i in outs]


def test_node_scopes_and_stages_tiny():
    g = tiny_graph()
    assert g.data["version"] == 3
    assert [(n["scope"], n["stage"]) for n in g.data["nodes"]] == [
        ("", ""),
        ("layers.0", "layers.0"),
        ("layers.1", "layers.1"),
        ("", ""),
    ]
    g.validate()


def test_scope_context_manager():
    class Helper(oi.Module):
        def __init__(self):
            self.w = oi.Parameter([64], oi.bf16)

        def run(self, x):
            with oi.scope(self):
                return rmsnorm(x, self.w, eps=1e-6, weight_offset_one=1)

    class Block(oi.Module):
        def __init__(self):
            self.helper = Helper()
            self.w = oi.Parameter([64], oi.bf16)

        def forward(self, x):
            with oi.scope("pre"):
                x = rmsnorm(x, self.w, eps=1e-6, weight_offset_one=1)
                with oi.scope("inner.step"):
                    x = rmsnorm(x, self.w, eps=1e-6, weight_offset_one=1)
            return self.helper.run(x)

    class M(oi.Module):
        def __init__(self):
            self.layers = oi.ModuleList([Block()])

        def forward(self, x):
            with oi.scope("head"):
                x = self.layers[0](x)
                return argmax(x)

    g = oi.trace(M(), inputs={"x": oi.Input([oi.T, 64], oi.bf16)})
    g.validate()
    assert [(n["scope"], n["stage"]) for n in g.data["nodes"]] == [
        ("layers.0.pre", "layers.0"),
        ("layers.0.pre.inner.step", "layers.0"),
        ("layers.0.helper", "layers.0"),
        ("head", "head"),
    ]

    class Plain(oi.Module):
        def forward(self, x):
            with oi.scope("a"):
                with oi.scope(self):
                    return x + 1

    assert Plain()(2) == 3

    for bad in ("", ".", ".a", "a.", "a..b"):
        with pytest.raises(ValueError):
            with oi.scope(bad):
                pass
    with pytest.raises(TypeError):
        with oi.scope(123):
            pass


def test_stage_containers():
    class Inner(oi.Module):
        def __init__(self):
            self.n = Norm(64)

        def forward(self, x):
            return self.n(x)

    class PlainRoot(oi.Module):
        def __init__(self):
            self.a = Inner()
            self.b = Norm(64)

        def forward(self, x):
            return argmax(self.b(self.a(x)))

    g = oi.trace(PlainRoot(), inputs={"x": oi.Input([oi.T, 64], oi.bf16)})
    g.validate()
    assert [(n["scope"], n["stage"]) for n in g.data["nodes"]] == [
        ("a.n", "a"),
        ("b", "b"),
        ("", ""),
    ]

    class MoE(oi.Module):
        def __init__(self):
            self.experts = oi.ModuleList([Norm(64), Norm(64)])

        def forward(self, x):
            for e in self.experts:
                x = e(x)
            return x

    class OuterLayer(oi.Module):
        def __init__(self):
            self.mlp = MoE()

        def forward(self, x):
            return self.mlp(x)

    class Nested(oi.Module):
        def __init__(self):
            self.layers = oi.ModuleList([OuterLayer(), OuterLayer()])

        def forward(self, x):
            for layer in self.layers:
                x = layer(x)
            return argmax(x)

    g = oi.trace(Nested(), inputs={"x": oi.Input([oi.T, 64], oi.bf16)})
    g.validate()
    assert [(n["scope"], n["stage"]) for n in g.data["nodes"]] == [
        ("layers.0.mlp.experts.0", "layers.0"),
        ("layers.0.mlp.experts.1", "layers.0"),
        ("layers.1.mlp.experts.0", "layers.1"),
        ("layers.1.mlp.experts.1", "layers.1"),
        ("", ""),
    ]

    class Vision(oi.Module):
        def __init__(self):
            self.patch_embed = Norm(64)
            self.blocks = oi.ModuleList([Norm(64), Norm(64)])
            self.merger = Norm(64)
            self.w = oi.Parameter([64], oi.bf16)

        def forward(self, x):
            x = self.patch_embed(x)
            x = rmsnorm(x, self.w, eps=1e-6, weight_offset_one=1)
            for b in self.blocks:
                x = b(x)
            return self.merger(x)

    class Text(oi.Module):
        def __init__(self):
            self.layers = oi.ModuleList([Norm(64), Norm(64)])

        def forward(self, x):
            for layer in self.layers:
                x = layer(x)
            return x

    class TwoTower(oi.Module):
        def __init__(self):
            self.vision = Vision()
            self.text = Text()

        def forward(self, x):
            return argmax(self.text(self.vision(x)))

    g = oi.trace(TwoTower(), inputs={"x": oi.Input([oi.T, 64], oi.bf16)})
    g.validate()
    assert [(n["scope"], n["stage"]) for n in g.data["nodes"]] == [
        ("vision.patch_embed", "vision.patch_embed"),
        ("vision", "vision"),
        ("vision.blocks.0", "vision.blocks.0"),
        ("vision.blocks.1", "vision.blocks.1"),
        ("vision.merger", "vision.merger"),
        ("text.layers.0", "text.layers.0"),
        ("text.layers.1", "text.layers.1"),
        ("", ""),
    ]


def test_scope_errors_and_root_tracing():
    class Shared(oi.Module):
        def forward(self, x):
            return argmax(x)

    class TwoPaths(oi.Module):
        def __init__(self, call_shared: bool):
            self.a = self.b = Shared()
            self.call_shared = call_shared

        def forward(self, x):
            return self.a(x) if self.call_shared else argmax(x)

    g = oi.trace(TwoPaths(False), inputs={"x": oi.Input([oi.T, 64], oi.bf16)})
    assert [(n["scope"], n["stage"]) for n in g.data["nodes"]] == [("", "")]

    with pytest.raises(ValueError, match="several paths"):
        oi.trace(TwoPaths(True), inputs={"x": oi.Input([oi.T, 64], oi.bf16)})

    stray = Shared()

    class CallsStray(oi.Module):
        def forward(self, x):
            return stray(x)

    with pytest.raises(ValueError, match="not part of"):
        oi.trace(CallsStray(), inputs={"x": oi.Input([oi.T, 64], oi.bf16)})

    class ScopesStray(oi.Module):
        def forward(self, x):
            with oi.scope(stray):
                return argmax(x)

    with pytest.raises(ValueError, match="not part of"):
        oi.trace(ScopesStray(), inputs={"x": oi.Input([oi.T, 64], oi.bf16)})

    class Sub(oi.Module):
        def __init__(self):
            self.norm = Norm(64)

        def forward(self, x):
            h = self.norm(x)
            with oi.scope("extra"):
                return argmax(h)

    class Whole(oi.Module):
        def __init__(self):
            self.layers = oi.ModuleList([Sub(), Sub()])

    w = Whole()
    g = oi.trace(w.layers[1], inputs={"x": oi.Input([oi.T, 64], oi.bf16)}, root=w)
    g.validate()
    assert [(n["scope"], n["stage"]) for n in g.data["nodes"]] == [
        ("layers.1.norm", "layers.1"),
        ("layers.1.extra", "layers.1"),
    ]

    with pytest.raises(ValueError, match="not part of"):
        oi.trace(Norm(64), inputs={"x": oi.Input([oi.T, 64], oi.bf16)}, root=w)

    class Cyclic(oi.Module):
        def __init__(self):
            self.norm = Norm(64)
            self.norm.parent = self

        def forward(self, x):
            return argmax(self.norm(x))

    g = oi.trace(Cyclic(), inputs={"x": oi.Input([oi.T, 64], oi.bf16)})
    assert [(n["scope"], n["stage"]) for n in g.data["nodes"]] == [
        ("norm", "norm"),
        ("", ""),
    ]


def test_example_stages():
    mod = load_example()
    g = mod.trace(mod.Config(layers=4))
    g.validate()
    stages = [n["stage"] for n in g.data["nodes"]]
    runs = [s for i, s in enumerate(stages) if i == 0 or s != stages[i - 1]]
    assert runs == ["embed", "layers.0", "layers.1", "layers.2", "layers.3", "lm_head", "sample"]


def test_comm_ops_and_trace(tmp_path, monkeypatch):
    from openinfer.comm import find_library

    tp = oi.CommGroup("tp", [[0, 1], [2, 3]], world_rank=2)
    assert (tp.name, tp.lists, tp.world_rank, tp.rank, tp.size) == ("tp", ((0, 1), (2, 3)), 2, 0, 2)
    assert tp == oi.CommGroup("tp", ((0, 1), (2, 3)), 2)
    assert hash(tp) == hash(oi.CommGroup("tp", [[0, 1], [2, 3]], 2))
    assert tp != oi.CommGroup("tp", [[0, 1], [2, 3]], 3)
    with pytest.raises(AttributeError):
        tp.rank = 1
    tp1 = oi.CommGroup("tp", [[0]], world_rank=0)
    assert (tp1.rank, tp1.size) == (0, 1)

    all_reduce = declare("all_reduce", "T x[...] -> T y[...] over x", "comm")
    all_gather = declare("all_gather", "T x[..., C] -> T y[..., C * ranks]", "comm", attrs="int32_t ranks;")

    class M(oi.Module):
        def forward(self, x):
            h = all_reduce(x, comm=tp)
            h = all_gather(h, comm=oi.CommGroup("tp", [[0, 1], [2, 3]], world_rank=2), ranks=tp.size)
            return {"h": h, "ids": argmax(h)}

    g = oi.trace(M(), inputs={"x": oi.Input([oi.T, 32], oi.bf16)})
    assert [op["comm"] for op in g.data["ops"]] == [True, True, False]
    assert [n.get("comm") for n in g.data["nodes"]] == ["tp", "tp", None]
    assert "comm" not in g.data["nodes"][2]
    assert g.data["nodes"][1]["attrs"] == {"ranks": 2}
    g.validate()
    shapes = g.shapes(T=5)
    assert shapes[g.data["outputs"]["h"]] == [5, 64]
    assert shapes[g.data["outputs"]["ids"]] == [5]

    monkeypatch.delenv("OPENINFER_NCCL", raising=False)
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)
    find_library(tiny_graph().data)
    assert "OPENINFER_NCCL" not in os.environ
    with pytest.raises(ImportError, match="nvidia-nccl-cu13.*OPENINFER_NCCL"):
        find_library(g.data)

    def missing_ns(name):
        raise ModuleNotFoundError(name)

    monkeypatch.setattr(importlib.util, "find_spec", missing_ns)
    with pytest.raises(ImportError, match="nvidia-nccl-cu13"):
        find_library(g.data)

    class FakeSpec:
        submodule_search_locations = [str(tmp_path / "nccl")]

    monkeypatch.setattr(importlib.util, "find_spec", lambda name: FakeSpec if name == "nvidia.nccl" else None)
    find_library(g.data)
    assert os.environ["OPENINFER_NCCL"] == str(tmp_path / "nccl")

    monkeypatch.setenv("OPENINFER_NCCL", "/custom/nccl")
    monkeypatch.setattr(importlib.util, "find_spec", missing_ns)
    find_library(g.data)
    assert os.environ["OPENINFER_NCCL"] == "/custom/nccl"


def test_comm_errors(tmp_path):
    with pytest.raises(ValueError, match="non-empty"):
        oi.CommGroup("", [[0, 1]], 0)
    with pytest.raises(ValueError, match="non-negative"):
        oi.CommGroup("tp", [[-1, 0]], 0)
    with pytest.raises(TypeError, match="int"):
        oi.CommGroup("tp", [[True, 0]], 0)
    with pytest.raises(ValueError, match="more than once"):
        oi.CommGroup("tp", [[0, 0]], 0)
    with pytest.raises(ValueError, match="more than once"):
        oi.CommGroup("tp", [[0, 1], [1, 2]], 0)
    with pytest.raises(ValueError, match="world_rank 2"):
        oi.CommGroup("tp", [[0, 1]], 2)
    with pytest.raises(ValueError, match="empty"):
        oi.CommGroup("tp", [[]], 0)

    cop = declare("my_comm", "T x[...] -> T y[...]", "comm")
    tp = oi.CommGroup("tp", [[0, 1], [2, 3]], world_rank=0)
    tp_other = oi.CommGroup("tp", [[0, 2], [1, 3]], world_rank=0)
    tp1 = oi.CommGroup("tp", [[0]], world_rank=0)

    def run(body):
        class M(oi.Module):
            def forward(self, x):
                return body(x)

        return oi.trace(M(), inputs={"x": oi.Input([oi.T, 8], oi.bf16)})

    with pytest.raises(TypeError, match="my_comm"):
        run(lambda x: cop(x))
    with pytest.raises(TypeError, match="my_comm"):
        run(lambda x: cop(x, comm="tp"))
    with pytest.raises(TypeError, match="argmax"):
        run(lambda x: argmax(x, comm=tp))
    with pytest.raises(ValueError, match=r"tp\.size == 1"):
        run(lambda x: cop(x, comm=tp1))
    with pytest.raises(ValueError, match="'tp'"):
        run(lambda x: cop(cop(x, comm=tp), comm=tp_other))


def own_input_graph(*calls):
    class M(oi.Module):
        def forward(self, step):
            return {str(i): step.input(*args, **kw) for i, (args, kw) in enumerate(calls)}

    graph = oi.trace(M(), inputs=oi.StepInputs(max_blocks=0))
    graph.validate()
    return graph


def test_own_inputs():
    graph = own_input_graph(
        (("offset", [3, oi.T], oi.i32), dict(after="last")),
        (("media", [oi.T, 8], oi.bf16), {}),
        (("flag", [oi.B], oi.bool_), dict(default=1)),
        (("offset", [3, oi.T], oi.i32), dict(after="last")),  # again: the same tensor
    )
    assert [{k: v for k, v in t.items() if k not in ("kind", "id")} for t in graph.data["tensors"]] == [
        {"name": "offset", "default": 0, "after": "last", "shape": [3, "T"], "dtype": "i32"},
        {"name": "media", "default": 0.0, "shape": ["T", 8], "dtype": "bf16"},
        {"name": "flag", "default": True, "shape": ["B"], "dtype": "bool"},
    ]
    assert graph.data["outputs"] == {"0": 0, "1": 1, "2": 2, "3": 0}


@pytest.mark.parametrize(("args", "kw", "error", "match"), [
    (("oi.x", [oi.T], oi.i32), {}, ValueError, "are the framework's"),
    (("", [oi.T], oi.i32), {}, TypeError, "non-empty string"),
    (("x", [3], oi.i32), {}, ValueError, "exactly one dimension"),
    (("x", [oi.T, oi.B], oi.i32), {}, ValueError, "exactly one dimension"),
    (("x", [oi.T * 2], oi.i32), {}, ValueError, "exactly one dimension"),
    (("x", [oi.B], oi.i32), dict(after="last"), ValueError, "for an input with a value for every token"),
    (("x", [oi.T], oi.i32), dict(after="first"), ValueError, "after can only be 'last'"),
    (("x", [oi.T], oi.i32), dict(default=0.5), TypeError, "integer"),
    (("x", [oi.T], oi.u8), dict(default=256), ValueError, "256 is not a u8 value"),
])
def test_wrong_own_inputs(args, kw, error, match):
    with pytest.raises(error, match=match):
        own_input_graph((args, kw))


def test_conflicting_own_inputs():
    x = ("x", [oi.T], oi.i32)
    with pytest.raises(ValueError, match="'x' was declared as i32"):
        own_input_graph((x, {}), (("x", [oi.T], oi.f32), {}))
    with pytest.raises(ValueError, match="'x' was declared with .*'default': 0.*requested with .*'default': 1"):
        own_input_graph((x, {}), (x, dict(default=1)))


def test_groups_of_ranks():
    from openinfer.comm import make_groups

    lists, seen = make_groups({"tp": 2, "cp": 2}, 4)
    assert lists == {"tp": [[0, 1], [2, 3]], "cp": [[0, 2], [1, 3]]}
    assert [(g["tp"].rank, g["cp"].rank) for g in seen] == [(0, 0), (1, 0), (0, 1), (1, 1)]
    lists, _ = make_groups({"a": 2, "b": 3, "c": 2}, 12)
    assert lists["b"][0] == [0, 2, 4] and lists["c"][-1] == [5, 11]
    assert all(sorted(sum(rows, [])) == list(range(12)) for rows in lists.values())
    assert make_groups({"tp": 1}, 1)[1][0]["tp"].size == 1 and make_groups(None, 2) == ({}, [{}, {}])
    assert make_groups({"odd": [[1, 0]]}, 2)[1][0]["odd"].rank == 1
    for groups, size, match in [({"tp": 2}, 3, "for 2 ranks, but there are 3"), ({"tp": 0}, 1, "positive"),
                                ({"x": [[0, 5]]}, 2, "got 5"), ({"x": [[0]]}, 2, "not in any list")]:
        with pytest.raises(ValueError, match=match):
            make_groups(groups, size)


def test_entry_decorator_and_multi_entry_tracing():
    from openinfer.graph import trace_entries

    kv = oi.CacheGroup.paged("kv", block_size=16)
    local_state = oi.CacheGroup.state("local", checkpoint_align=16)
    copy_kv = declare("copy_kv", "bf16 x[N, H], i32 slots[N] -> bf16 y[N, H], cache bf16 k[S, H]")
    step_state = declare("step_state", "bf16 x[N, H], i32 ins[B], i32 outs[B] -> bf16 y[N, H], cache f32 s[H]")

    class Backbone(oi.Module):
        def __init__(self, hidden=64):
            self.norm = Norm(hidden)
            self.cache = kv.entry(k=oi.CachePart([16, hidden], oi.bf16))

        def forward(self, step, x):
            h = self.norm(x)
            return copy_kv(h, step.paged(kv).write_slots, out=[self.cache.k])

    class Refiner(oi.Module):
        def __init__(self, hidden=64):
            self.norm = Norm(hidden)
            self.state = local_state.entry(s=oi.CachePart([hidden], oi.f32))

        def forward(self, step, hidden):
            st = step.state(local_state)
            return step_state(self.norm(hidden), st.in_slots, st.out_slots, out=[self.state.s])

    class ThreeEntryModel(oi.Module):
        def __init__(self, vocab=100, hidden=64):
            self.embed = oi.Parameter([vocab, hidden], oi.bf16, name="model.embed_tokens.weight")
            self.backbone = Backbone(hidden)
            self.refiner = Refiner(hidden)
            self.unused = oi.Parameter([4], oi.f32)

        @oi.entry(chunkable=True)
        def read(self, step):
            return self.backbone(step, embedding(step.token_ids, self.embed))

        @oi.entry(reuse=oi.Input([oi.T, 64], oi.bf16))
        def refine(self, step, hidden):
            return {"oi.next_ids": argmax(self.refiner(step, hidden))}

        @oi.entry
        def advance(self, step):
            h = self.backbone(step, embedding(step.token_ids, self.embed))
            return {"oi.next_ids": argmax(self.refiner(step, h))}

    # Decoration does not build graphs; plain calls outside oi.trace run normal Python.
    class Plain(oi.Module):
        @oi.entry(chunkable=True)
        def run(self, x):
            return x + 1

    assert Plain().run(4) == 5

    m = ThreeEntryModel()
    entries = trace_entries(m, oi.StepInputs(max_blocks=4))
    assert [(e.name, e.chunkable, e.positions, e.args) for e in entries] == [
        ("read", True, "append", ()),
        ("refine", False, "reuse", ("hidden",)),
        ("advance", False, "append", ()),
    ]
    for e in entries:
        e.graph.validate()
        assert set(e.to_dict()) == {"name", "graph", "chunkable", "positions", "args"}

    # All entries share the whole model's cache spec and parameter identities.
    spec = entries[0].graph.cache.data
    assert [g["name"] for g in spec["groups"]] == ["kv", "local"]
    assert entries[1].graph.cache.data == spec and entries[2].graph.cache.data == spec
    assert entries[0].graph.params["backbone.norm.weight"] is entries[2].graph.params["backbone.norm.weight"]
    assert entries[1].graph.params["refiner.norm.weight"] is entries[2].graph.params["refiner.norm.weight"]
    assert all("unused" not in e.graph.params for e in entries)

    # `read` exports its single returned tensor as "output". `refine` consumes it as "hidden".
    assert list(entries[0].graph.data["outputs"]) == ["output"]
    assert entries[0].graph.shapes(T=5)[entries[0].graph.data["outputs"]["output"]] == [5, 64]
    hidden_input = next(t for t in entries[1].graph.data["tensors"] if t.get("name") == "hidden")
    assert hidden_input == {
        "kind": "input",
        "id": hidden_input["id"],
        "name": "hidden",
        "default": 0.0,
        "shape": ["T", 64],
        "dtype": "bf16",
    }
    assert oi.trace(m.refine, oi.StepInputs(max_blocks=4)).data == entries[1].graph.data

    # Inheritance preserves base-then-subclass definition order and overrides.
    class Extended(ThreeEntryModel):
        @oi.entry(chunkable=False)
        def read(self, step):
            return super().read(step)

        @oi.entry
        def tail(self, step):
            return {"oi.next_ids": step.seq_lens}

    ext = trace_entries(Extended(), oi.StepInputs(max_blocks=4))
    assert [(e.name, e.chunkable) for e in ext] == [
        ("read", False),
        ("refine", False),
        ("advance", False),
        ("tail", False),
    ]


def test_reuse_is_resolved_per_trace_on_the_model_instance():
    from openinfer.graph import trace_entries

    calls = []

    def hidden_spec(model):
        calls.append(model)
        return oi.Input([oi.T, model.width], oi.bf16)

    class Model(oi.Module):
        def __init__(self, width):
            self.width = width

        @oi.entry(reuse=hidden_spec)
        def forward(self, step: "oi.Step", features: "oi.Tensor"):
            return features

        @oi.entry
        def advance(self, step):
            return self.forward(step, step.input("x", [oi.T, self.width], oi.bf16))

    inputs = oi.StepInputs(max_blocks=0)
    for width in (8, 16):
        m = Model(width)
        calls.clear()
        reuse, advance = trace_entries(m, inputs)
        assert calls == [m]
        assert reuse.args == ("features",)
        assert reuse.graph.shapes(T=3)[reuse.graph.data["outputs"]["output"]] == [3, width]
        assert advance.args == ()
        assert advance.graph.shapes(T=3)[advance.graph.data["outputs"]["output"]] == [3, width]
        assert oi.trace(m.forward, inputs).data == oi.trace(m, inputs).data == reuse.graph.data
        assert calls == [m, m, m]


def test_entry_never_evaluates_string_annotations():
    def refine(self, step, hidden):
        return hidden

    refine.__annotations__["hidden"] = "pytest.fail('evaluated a parameter annotation')"

    class Model(oi.Module):
        run = oi.entry(reuse=oi.Input([oi.T], oi.i32))(refine)

    graph = oi.trace(Model().run, oi.StepInputs(max_blocks=0))
    assert graph.shapes(T=2)[graph.data["outputs"]["output"]] == [2]


def test_step_trace_leaves_plain_forward_arguments_to_python():
    class Plain(oi.Module):
        def forward(self, step, scale=1, *args, **kwargs):
            return step.token_ids

    model = Plain()
    inputs = oi.StepInputs(max_blocks=0)
    assert oi.trace(model, inputs).data == oi.trace(model.forward, inputs).data


@pytest.mark.parametrize("method, reuse", [
    (lambda self: None, None),
    (lambda self, step, *args: None, None),
    (lambda self, step, hidden: None, None),
    (lambda self, step: None, oi.Input([oi.T], oi.f32)),
    (lambda self, step, *, hidden: None, oi.Input([oi.T], oi.f32)),
    (lambda self, step, hidden=None: None, oi.Input([oi.T], oi.f32)),
    (lambda self, step, a, b: None, oi.Input([oi.T], oi.f32)),
])
def test_entry_signature_checked_at_decoration(method, reuse):
    with pytest.raises(TypeError, match="required positional arguments"):
        oi.entry(reuse=reuse)(method)


@pytest.mark.parametrize("kwargs, message", [
    ({"chunkable": 1}, "chunkable must be a bool"),
    ({"fn": 123}, "entry expects a method"),
    ({"positions": "reuse"}, "unexpected keyword argument 'positions'"),
    ({"reuse": True}, "reuse must provide an oi.Input"),
])
def test_invalid_entry_options(kwargs, message):
    with pytest.raises(TypeError, match=message):
        oi.entry(**kwargs)


def test_reuse_errors():
    from openinfer.graph import trace_entries

    with pytest.raises(ValueError, match="rewrite_kv requires reuse"):
        oi.entry(rewrite_kv=True)
    with pytest.raises(ValueError, match="prefix_cache"):
        oi.entry(reuse=oi.Input([oi.T], oi.f32), prefix_cache=False)

    for shape in ([oi.B, 8], [8, oi.T], [8], [oi.T, 0], [oi.T, oi.B]):
        with pytest.raises(ValueError, match=r"must have shape \[oi\.T"):
            oi.entry(reuse=oi.Input(shape, oi.f32))

    class Dynamic(oi.Module):
        def __init__(self, spec):
            self.spec = spec

        @oi.entry(reuse=lambda m: m.spec)
        def refine(self, step, hidden):
            return hidden

    inputs = oi.StepInputs(max_blocks=0)
    with pytest.raises(TypeError, match="refine.*oi.Input"):
        oi.trace(Dynamic(None).refine, inputs)
    with pytest.raises(ValueError, match=r"refine.*must have shape \[oi\.T"):
        trace_entries(Dynamic(oi.Input([oi.B], oi.f32)), inputs)

    class Unbound(oi.Module):
        @staticmethod
        @oi.entry
        def read(self, step):
            return step.token_ids

    with pytest.raises(TypeError, match="bound to the model"):
        trace_entries(Unbound(), inputs)


def test_entry_errors_and_no_prefill():
    from openinfer.graph import trace_entries

    class NoEntries(oi.Module):
        def forward(self, step):
            return {"oi.next_ids": step.seq_lens}

    with pytest.raises(ValueError, match="no @oi.entry methods"):
        trace_entries(NoEntries(), oi.StepInputs(max_blocks=0))

    class UsesRemovedPrefill(oi.Module):
        @oi.entry
        def forward(self, step):
            return step.prefill

    with pytest.raises(AttributeError, match="prefill"):
        trace_entries(UsesRemovedPrefill(), oi.StepInputs(max_blocks=0))

    def check_bad(cls, error, match):
        with pytest.raises(error, match=match):
            trace_entries(cls(), oi.StepInputs(max_blocks=0))

    class DuplicateOwnAndArg(oi.Module):
        @oi.entry(reuse=oi.Input([oi.T, 8], oi.f32))
        def bad(self, step, hidden):
            return step.input("hidden", [oi.T, 8], oi.f32)

    check_bad(DuplicateOwnAndArg, ValueError, "already declared as an argument of entry 'bad'")

    class CrossEntryClash(oi.Module):
        @oi.entry(chunkable=True)
        def read(self, step):
            return step.input("hidden", [oi.T, 8], oi.f32)

        @oi.entry(reuse=oi.Input([oi.T, 8], oi.f32))
        def refine(self, step, hidden):
            return {"oi.next_ids": step.seq_lens, "h": hidden}

    check_bad(CrossEntryClash, ValueError, "cannot be both an entry argument .* and a request step.input")


def test_stream_context_manager_and_after():
    copy = declare("copy", "bf16 x[N, H] -> bf16 y[N, H]")
    add = declare("add", "bf16 a[N, H], bf16 b[N, H] -> bf16 y[N, H]")

    class M(oi.Module):
        def forward(self, x):
            a = copy(x)  # node 0, main
            a_view = a.slice(1, 0, 64)
            with oi.stream("link", after=a_view):
                b = copy(x)  # node 1, link, after=[0]
                with oi.stream("other"):
                    c = copy(x)  # node 2, other, no after from link
                d = copy(b)  # node 3, link, after=[0] (kept in trace until placement)
                with oi.stream("link", after=c):
                    e = copy(d)  # node 4, link, after=[0, 2]
            try:
                with oi.stream("broken"):
                    raise RuntimeError("boom")
            except RuntimeError:
                pass
            with oi.stream("main", after=[b, c]):
                f = add(e, c)  # node 5, main, after=[1, 2]
            return f

    g = oi.trace(M(), inputs={"x": oi.Input([oi.T, 64], oi.bf16)})
    assert g.data["version"] == 3
    nodes = g.data["nodes"]
    assert [n.get("stream", "main") for n in nodes] == ["main", "link", "other", "link", "link", "main"]
    assert "stream" not in nodes[0] and "stream" not in nodes[5]
    assert [n.get("after", []) for n in nodes] == [[], [0], [], [0], [0, 2], [1, 2]]
    g.validate()

    # Outside trace, oi.stream with after=None is a no-op; with after=Tensor raises RuntimeError.
    with oi.stream("link"):
        pass
    with oi.stream("link", after=None):
        pass

    # Argument validation
    with pytest.raises(ValueError, match="non-empty"):
        oi.stream("")
    with pytest.raises(TypeError, match="str"):
        oi.stream(123)
    with pytest.raises(TypeError, match="Tensor"):
        oi.stream("link", after=123)
    with pytest.raises(TypeError, match="Tensor"):
        oi.stream("link", after=[None])

    # Non-activation `after` (input, view of input, weight, tensor from another trace) is rejected
    class BadInputAfter(oi.Module):
        def forward(self, x):
            with oi.stream("link", after=x):
                return copy(x)

    with pytest.raises(ValueError, match="activation"):
        oi.trace(BadInputAfter(), inputs={"x": oi.Input([oi.T, 64], oi.bf16)})

    class BadViewOfInputAfter(oi.Module):
        def forward(self, x):
            with oi.stream("link", after=x.slice(1, 0, 32)):
                return copy(x)

    with pytest.raises(ValueError, match="activation"):
        oi.trace(BadViewOfInputAfter(), inputs={"x": oi.Input([oi.T, 64], oi.bf16)})

    leaked = {}

    class CaptureTensor(oi.Module):
        def forward(self, x):
            y = copy(x)
            leaked["t"] = y
            return y

    oi.trace(CaptureTensor(), inputs={"x": oi.Input([oi.T, 64], oi.bf16)})
    with pytest.raises(RuntimeError, match="outside oi.trace"):
        with oi.stream("link", after=leaked["t"]):
            pass

    class CrossTraceAfter(oi.Module):
        def forward(self, x):
            with oi.stream("link", after=leaked["t"]):
                return copy(x)

    with pytest.raises(ValueError, match="another trace"):
        oi.trace(CrossTraceAfter(), inputs={"x": oi.Input([oi.T, 64], oi.bf16)})


def test_pass_q_double_buffer_memory_plan():
    copy = declare("copy", "bf16 x[N, H] -> bf16 y[N, H]")
    exchange = declare("exchange_q", "bf16 x[N, H] -> bf16 y[N, H]", "comm")
    attn = declare("local_attn", "bf16 q[N, H] -> bf16 out[N, 1]")
    cp = oi.CommGroup("cp", [[0, 1, 2, 3]], world_rank=0)

    def trace_pass_q(use_after: bool):
        qs = []

        class PassQ(oi.Module):
            def forward(self, x):
                q = copy(x)
                qs.append(q)
                prev_out = None
                outs = {}
                for hop in range(4):
                    if hop + 1 < 4:
                        with oi.stream("link", after=prev_out if use_after else None):
                            next_q = exchange(q, comm=cp)
                        qs.append(next_q)
                    out = attn(q)
                    outs[f"out{hop}"] = out
                    prev_out = out
                    if hop + 1 < 4:
                        q = next_q
                return outs

        g = oi.trace(PassQ(), inputs={"x": oi.Input([oi.T, 64], oi.bf16)})
        g.validate()
        return g, [t.id for t in qs]

    g_after, qs_after = trace_pass_q(True)
    plan_after = g_after.memory_plan(T=16)
    offsets_after = [plan_after.slots[tid][0] for tid in qs_after]
    assert offsets_after[0] == offsets_after[2]
    assert offsets_after[1] == offsets_after[3]
    assert offsets_after[0] != offsets_after[1]

    g_no, qs_no = trace_pass_q(False)
    plan_no = g_no.memory_plan(T=16)
    offsets_no = [plan_no.slots[tid][0] for tid in qs_no]
    assert len(set(offsets_no)) == 4
    assert plan_no.size > plan_after.size
