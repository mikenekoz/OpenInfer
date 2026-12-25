import importlib.util
import json
import os
import shutil
from pathlib import Path

import pytest

import openinfer as oi

EXAMPLE = Path(__file__).parents[2] / "examples" / "qwen3_5"
K = EXAMPLE / "kernel"

embedding = oi.register_op(
    "embedding_bf16", source=K / "embedding.cu", inputs=[oi.i32, oi.bf16], outputs=[oi.bf16],
    shape=lambda ids, table: [[ids[0], table[1]]],
)
rmsnorm = oi.register_op(
    "rmsnorm_bf16", source=K / "rmsnorm.cu", inputs=[oi.bf16, oi.bf16], outputs=[oi.bf16],
    attrs=oi.Attrs(eps=oi.f32, weight_offset_one=oi.i32),
)
argmax = oi.register_op(
    "argmax_bf16", source=K / "argmax.cu", inputs=[oi.bf16], outputs=[oi.i32], shape=lambda x: [x[:-1]],
)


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
    with pytest.raises(TypeError, match="takes 2 inputs"):
        run(lambda m, x: rmsnorm(x, eps=1.0, weight_offset_one=0))
    with pytest.raises(TypeError, match="declared i32, got bf16"):
        run(lambda m, x: embedding(x, m.w))
    with pytest.raises(TypeError, match="have no value"):
        run(lambda m, x: rmsnorm(x, m.w, eps=1e-6))
    with pytest.raises(TypeError, match="unknown attrs"):
        run(lambda m, x: rmsnorm(x, m.w, eps=1e-6, weight_offset_one=1, extra=2))
    with pytest.raises(TypeError, match="must be an int"):
        run(lambda m, x: rmsnorm(x, m.w, eps=1e-6, weight_offset_one=1.5))
    with pytest.raises(ValueError, match="does not fit"):
        run(lambda m, x: rmsnorm(x, m.w, eps=1e-6, weight_offset_one=2**31))
    with pytest.raises(TypeError, match="list of 1 shapes"):
        bad = oi.register_op("argmax_bf16", source=K / "argmax.cu", inputs=[oi.bf16], outputs=[oi.i32], shape=lambda x: x)
        run(lambda m, x: bad(x))
    with pytest.raises(ValueError, match="different signatures"):
        other = oi.register_op("argmax_bf16", source=K / "argmax.cu", inputs=[oi.bf16], outputs=[oi.i64])
        run(lambda m, x: (argmax(x), other(x))[1])


def test_register_errors():
    with pytest.raises(TypeError, match="tensor dtype"):
        oi.register_op("x", source=K / "argmax.cu", inputs=[oi.u32], outputs=[oi.f32])
    with pytest.raises(FileNotFoundError, match="does not exist"):
        oi.register_op("x", source=K / "nope.cu", inputs=[], outputs=[oi.f32])
    with pytest.raises(TypeError, match="attrs field 'a'"):
        oi.Attrs(a=oi.bf16)
    with pytest.raises(ValueError, match="at least one output"):
        oi.register_op("x", source=K / "argmax.cu", inputs=[], outputs=[])
    for bad in ["-lfoo", "a b", "", "x;y"]:
        with pytest.raises(ValueError, match="library name"):
            oi.register_op("x", source=K / "argmax.cu", inputs=[], outputs=[oi.f32], link=[bad])
    op = oi.register_op("x", source=K / "argmax.cu", inputs=[], outputs=[oi.f32], link=["cublasLt"])
    assert op.decl_json()["link"] == ["cublasLt"]


def test_relative_source_is_relative_to_caller_file(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # the cwd must not matter
    op = oi.register_op("x", source="../../examples/qwen3_5/kernel/add.cu", inputs=[], outputs=[oi.f32])
    assert op.source == str(K / "add.cu")
    # code without a file (REPL, exec) falls back to the cwd
    (tmp_path / "k").mkdir()
    (tmp_path / "k" / "op.cu").write_text("")
    ns = {"oi": oi}
    exec('op = oi.register_op("x", source="k/op.cu", inputs=[], outputs=[oi.f32])', ns)
    assert os.path.samefile(ns["op"].source, tmp_path / "k" / "op.cu")


def test_array_attrs_roundtrip():
    op = oi.register_op(
        "rope_bf16", source=K / "argmax.cu", inputs=[oi.bf16], outputs=[oi.bf16],
        attrs=oi.Attrs(theta=oi.f64, sections=oi.array(oi.i32, 3), interleaved=oi.bool_),
    )

    class M(oi.Module):
        def forward(self, x):
            return op(x, theta=1e7, sections=[11, 11, 10], interleaved=False)

    g = oi.trace(M(), inputs={"x": oi.Input([oi.T, 64], oi.bf16)})
    assert g.data["ops"][0]["attrs"] == [["theta", "f64"], ["sections", ["i32", 3]], ["interleaved", "bool"]]
    g.validate()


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
        if g.data["ops"][node["op"]]["name"] in ("gdn_conv_bf16", "gated_delta_rule_bf16"):
            assert node["inputs"][-1] == ckpt["id"]
    assert [op["name"] for op in g.data["ops"]] == [
        "embedding_bf16", "rmsnorm_bf16", "linear_bf16", "gdn_conv_bf16", "gdn_gates_bf16",
        "gated_delta_rule_bf16", "rmsnorm_gated_bf16", "add_bf16", "silu_mul_bf16", "rope_bf16",
        "kv_write_bf16", "paged_attention_bf16", "sigmoid_mul_bf16", "gather_rows_bf16", "linear_bf16_f32",
        "sample_f32",
    ]
    groups = {grp["name"]: grp for grp in g.cache.data["groups"]}
    assert [e["name"] for e in groups["full_kv"]["entries"]] == ["layers.3.mixer.cache"]
    assert groups["full_kv"]["entries"][0]["parts"][0]["shape"] == [16, 4, 256]
    assert [e["name"] for e in groups["delta_state"]["entries"]] == [f"layers.{i}.mixer.cache" for i in range(3)]
    assert [p["shape"] for p in groups["delta_state"]["entries"][0]["parts"]] == [[3, 8192], [32, 128, 128]]
    # q, k, v of a DeltaNet layer: column slices of the conv output, 8192 elements a row
    views = [t for t in g.data["tensors"] if t["kind"] == "view" and t["strides"][0] == 8192 and len(t["shape"]) == 3]
    assert [(v["offset"], v["shape"]) for v in views[:3]] == [
        (0, ["T", 16, 128]), (2048, ["T", 16, 128]), (4096, ["T", 32, 128])]
    # the debug graph also outputs every layer's hidden state and the logits
    d = mod.trace(mod.Config(layers=4), debug=True)
    assert list(d.data["outputs"]) == samples + ["hidden.0", "hidden.1", "hidden.2", "hidden.3", "logits"]
    assert d.shapes(T=3, B=2)[d.data["outputs"]["logits"]] == [2, 248320]


def test_resolve_reports_compile_errors(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENINFER_CACHE_DIR", str(tmp_path / "cache"))
    (tmp_path / "broken.cu").write_text("this is not CUDA\n")
    op = oi.register_op("broken", source=tmp_path / "broken.cu", inputs=[oi.bf16], outputs=[oi.bf16])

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
    assert len(set(libs)) == len(resolved) - 1  # one library per source file (linear twice)
    mtimes = [lib.stat().st_mtime_ns for lib in libs]
    # the second time everything comes from the cache
    assert g.resolve_ops() == resolved
    assert [lib.stat().st_mtime_ns for lib in libs] == mtimes


def test_save_load(tmp_path):
    g = tiny_graph()
    g.save(tmp_path / "g.json")
    assert oi.Graph.load(tmp_path / "g.json").data == g.data


def test_inplace_declarations():
    op = oi.register_op("a", source=K / "add.cu", inputs=[oi.bf16, oi.bf16], outputs=[oi.bf16], inplace={0: 0})
    assert op.decl_json()["inplace"] == [[0, 0]]
    assert argmax.decl_json()["inplace"] == []
    with pytest.raises(ValueError, match="must map an output index to an input index"):
        oi.register_op("a", source=K / "add.cu", inputs=[oi.bf16], outputs=[oi.bf16], inplace={0: 1})
    with pytest.raises(ValueError, match="must map an output index"):
        oi.register_op("a", source=K / "add.cu", inputs=[oi.bf16], outputs=[oi.bf16], inplace={1: 0})
    with pytest.raises(ValueError, match="same input"):
        oi.register_op("a", source=K / "add.cu", inputs=[oi.bf16], outputs=[oi.bf16, oi.bf16], inplace={0: 0, 1: 0})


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


def test_example_memory_plan_uses_inplace_adds():
    mod = load_example()
    g = mod.trace(mod.Config(layers=4))
    plan = g.memory_plan(T=8192, B=256)
    names = [g.data["ops"][n["op"]]["name"] for n in g.data["nodes"]]
    in_place = [names[node] for node, _, _ in plan.inplace]
    # both residual adds of every layer write over h; so do the gated norms and rope
    assert in_place.count("add_bf16") == 8
    assert in_place.count("rmsnorm_gated_bf16") == 3 and in_place.count("rope_bf16") == 2
    for node, output, inp in plan.inplace:
        assert plan.slots[output][0] == plan.slots[inp][0]
    # outputs are never overwritten: with debug outputs the adds that would overwrite them do not
    d = mod.trace(mod.Config(layers=4), debug=True)
    outs = set(d.data["outputs"].values())
    assert not [i for _, _, i in d.memory_plan(T=64, B=4).inplace if i in outs]


def test_node_scopes_and_stages_tiny():
    g = tiny_graph()
    assert g.data["version"] == 2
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
    assert runs == ["embed", "layers.0", "layers.1", "layers.2", "layers.3", "", "final_norm", "lm_head", "sample"]
    unscoped_ops = [g.data["ops"][n["op"]]["name"] for n in g.data["nodes"] if n["stage"] == ""]
    assert unscoped_ops == ["gather_rows_bf16"]

    class DispatchTest(oi.Module):
        def __init__(self):
            self.dispatcher = mod.LocalDispatcher(4)

        def forward(self, x, ids, weights):
            rows, inv, offsets = self.dispatcher.dispatch(x, ids)
            return {"out": self.dispatcher.combine(rows, inv, weights), "offsets": offsets}

    dg = oi.trace(DispatchTest(), inputs={
        "x": oi.Input([oi.T, 64], oi.bf16),
        "ids": oi.Input([oi.T, 2], oi.i32),
        "weights": oi.Input([oi.T, 2], oi.f32),
    })
    dg.validate()
    assert [(n["scope"], n["stage"]) for n in dg.data["nodes"]] == [
        ("dispatcher", "dispatcher"),
        ("dispatcher", "dispatcher"),
    ]


def test_comm_ops_and_trace(tmp_path, monkeypatch):
    from openinfer.comm import find_library

    (tmp_path / "all_reduce.cu").write_text("")
    (tmp_path / "all_gather.cu").write_text("")

    tp = oi.CommGroup("tp", [[0, 1], [2, 3]], world_rank=2)
    assert (tp.name, tp.lists, tp.world_rank, tp.rank, tp.size) == ("tp", ((0, 1), (2, 3)), 2, 0, 2)
    assert tp == oi.CommGroup("tp", ((0, 1), (2, 3)), 2)
    assert hash(tp) == hash(oi.CommGroup("tp", [[0, 1], [2, 3]], 2))
    assert tp != oi.CommGroup("tp", [[0, 1], [2, 3]], 3)
    with pytest.raises(AttributeError):
        tp.rank = 1
    tp1 = oi.CommGroup("tp", [[0]], world_rank=0)
    assert (tp1.rank, tp1.size) == (0, 1)

    all_reduce = oi.register_op(
        "all_reduce", source=tmp_path / "all_reduce.cu", inputs=[oi.bf16], outputs=[oi.bf16],
        inplace={0: 0}, comm=True,
    )
    all_gather = oi.register_op(
        "all_gather", source=tmp_path / "all_gather.cu", inputs=[oi.bf16], outputs=[oi.bf16],
        attrs=oi.Attrs(ranks=oi.i32), comm=True,
        shape=lambda x, *, comm, ranks: [[*x[:-1], x[-1] * comm.size]],
    )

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
    src = tmp_path / "op.cu"
    src.write_text("")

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

    for bad in ("comm", "out"):
        with pytest.raises(ValueError, match="reserved"):
            oi.register_op("c", source=src, inputs=[oi.bf16], outputs=[oi.bf16], attrs=oi.Attrs(**{bad: oi.i32}))

    cop = oi.register_op("my_comm", source=src, inputs=[oi.bf16], outputs=[oi.bf16], comm=True)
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
    with pytest.raises(TypeError, match="argmax_bf16"):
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
