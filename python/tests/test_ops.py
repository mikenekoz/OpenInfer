"""`OI_OP` and `OI_ATTRS`: what an op's source says of it, and what that means for a call."""

import os
from pathlib import Path

import pytest

import openinfer as oi
from made_up import declare, source
from openinfer.ops import read_signature

T, B, P = oi.T, oi.B, oi.P
BF16, F32, I32 = oi.bf16, oi.f32, oi.i32
K = Path(__file__).parents[2] / "examples" / "qwen3_5" / "kernel"


def call(op, *shapes, cache=(), comm=None, view=None, **attrs):
    """The outputs of `op` on inputs of these (dtype, *shape), as (dtype, *shape), and the graph."""
    seen = {}

    class M(oi.Module):
        def __init__(self):
            if cache:
                self.entry = oi.CacheGroup.paged("kv", block_size=16).entry(
                    **{f"p{i}": oi.CachePart(list(shape), dtype) for i, (dtype, *shape) in enumerate(cache)})

        def forward(self, **x):
            x = list(x.values())
            if view:
                x[0] = view(x[0])
            parts = {"out": [getattr(self.entry, f"p{i}") for i in range(len(cache))]} if cache else {}
            out = op(*x, **parts, **attrs, **({"comm": comm} if comm else {}))
            seen["out"] = out
            return {f"y{i}": o for i, o in enumerate(out if isinstance(out, tuple) else [out] if out is not None else x[:1])}

    graph = oi.trace(M(), inputs={f"x{i}": oi.Input(list(shape), dtype) for i, (dtype, *shape) in enumerate(shapes)})
    graph.validate()
    out = seen["out"]
    show = lambda t: (t.dtype, *map(str, t.shape))  # noqa: E731
    return None if out is None else [show(t) for t in out] if isinstance(out, tuple) else show(out), graph


def test_lengths_and_types():
    norm = declare("norm", "T x[N, H], T weight[H] -> T y[N, H] over x", attrs="float eps;")
    out, graph = call(norm, (BF16, T, 64), (BF16, 64), eps=1e-6)
    assert out == (BF16, "T", "64")
    assert graph.data["ops"] == [{
        "name": "norm_bf16", "source": norm.source, "inputs": ["bf16", "bf16"], "outputs": ["bf16"],
        "attrs": [["eps", "f32"]], "inplace": [[0, 0]], "link": [], "comm": False,
        "declared": "T x[N, H], T weight[H] -> T y[N, H] over x"}]
    assert call(norm, (F32, T, 64), (F32, 64), eps=1e-6)[1].data["ops"][0]["name"] == "norm_f32"
    for shapes, match in [
        (((BF16, T, 64), (BF16, 32)), r"weight is declared `T weight\[H\]`, got bf16 \[32\]: it needs 64 .* H is 64 \(`T x\[N, H\]`\)"),
        (((BF16, T, 64), (F32, 64)), "got f32.*T is bf16"),
        (((BF16, T, 4, 16), (BF16, 64)), "must have 2 dimensions"),
        (((BF16, T, 64),), "takes the inputs x, weight, got 1 in order"),
    ]:
        with pytest.raises(TypeError, match=match):
            call(norm, *shapes, eps=1e-6)
    # by name, in any order
    class M(oi.Module):
        def forward(self, x, w):
            return norm(weight=w, x=x, eps=1.0)

    assert oi.trace(M(), inputs={"x": oi.Input([T, 8], F32), "w": oi.Input([8], F32)}).data["nodes"][0]["inputs"] == [0, 1]


def test_symbolic_lengths_are_compared_by_value():
    add = declare("add", "T a[N], T b[N] -> T c[N]")
    call(add, (F32, T * 2 + 2), (F32, (T + 1) * 2))
    with pytest.raises(TypeError, match=r"it needs T where it has B, as N is T"):
        call(add, (F32, T), (F32, B))


def test_computed_lengths():
    # a length that only stands in an expression is solved for, if that is plain
    offsets = declare("offsets", "i32 offsets[B + 1], f32 x[N, 2 * H] -> f32 y[B, H], i32 z[B * N + 3 - H // 2]")
    assert call(offsets, (I32, B + 1), (F32, T, 64))[0] == [(F32, "B", "32"), (I32, str(B * T + 3 - 16))]
    half = declare("half", "T x[..., H] -> T y[..., H / 2]")
    assert call(half, (F32, 3, T, 10))[0] == (F32, "3", "T", "5")
    assert call(half, (F32, T * 4))[0] == (F32, "((T*4)//2)")
    for length in (11, T):
        with pytest.raises(TypeError, match="does not come out even"):
            call(half, (F32, length))
    # with integer attributes
    top = declare("top", "f32 x[B, V], f32 table[grid * grid] -> i32 ids[B, n]", attrs="int32_t n, grid; float p;")
    assert call(top, (F32, B, 100), (F32, 49), n=5, grid=7, p=0.5)[0] == (I32, "B", "5")
    with pytest.raises(TypeError, match=r"needs 64 where it has 49, as grid is 8 \(`grid`\)"):
        call(top, (F32, B, 100), (F32, 49), n=5, grid=8, p=0.5)
    split = declare("split", "f32 x[W] -> f32 y[W / parts]", attrs="int32_t parts;")
    with pytest.raises(TypeError, match="divided by 0"):
        call(split, (F32, 8), parts=0)
    with pytest.raises(TypeError, match="cannot tell M"):
        call(declare("lost", "f32 x[N * M] -> f32 y[M]"), (F32, 8))


def test_any_dimensions():
    gate = declare("gate", "T x[...], T gate[...], f32 w[H] -> T y[...], T z[H, ...]")
    assert call(gate, (BF16, T, 2, 8), (BF16, T, 2, 8), (F32, 3))[0] == [(BF16, "T", "2", "8"), (BF16, "3", "T", "2", "8")]
    with pytest.raises(TypeError, match=r"\.\.\. is \[T, 2, 8\] in `T x\[\.\.\.\]`"):
        call(gate, (BF16, T, 2, 8), (BF16, T, 16), (F32, 3))
    with pytest.raises(TypeError, match="too few dimensions"):
        call(declare("rows", "T x[..., H, D] -> T y[...]"), (F32, 8))


def test_a_type_that_no_input_has():
    path = source("bf16 x[N] -> U y[N]", name="cast")
    to_f32, same = oi.op(path, U=F32), oi.op(path, U=BF16)
    assert call(to_f32, (BF16, T))[0] == (F32, "T")

    class Both(oi.Module):
        def forward(self, x):
            return {"a": to_f32(x), "b": same(x)}

    ops = oi.trace(Both(), inputs={"x": oi.Input([T], BF16)}).data["ops"]
    assert [(o["name"], o["source"]) for o in ops] == [("cast_f32", str(path)), ("cast_bf16", str(path))]
    with pytest.raises(TypeError, match="no input says what U is"):
        oi.op(path)
    with pytest.raises(TypeError, match="no open type 'V'"):
        oi.op(path, U=F32, V=F32)
    with pytest.raises(TypeError, match="tensor dtype"):
        oi.op(path, U="f32")


def test_slices():
    whole, gaps = (declare(n, f"{mark} T x[N, H] -> T y[N, H]") for n, mark in (("whole", ""), ("gaps", "strided")))
    columns = lambda x: x.slice(1, 0, 8)  # noqa: E731
    assert call(gaps, (F32, T, 16), view=columns)[0] == (F32, "T", "8")
    with pytest.raises(TypeError, match="gaps between its rows, which only a `strided` input can have"):
        call(whole, (F32, T, 16), view=columns)
    blocks = declare("blocks", "strided T x[N, H, D] -> T y[N, H, D]")
    call(blocks, (F32, T, 4, 16), view=lambda x: x.slice(1, 1, 2))
    with pytest.raises(TypeError, match="gaps within its rows"):
        call(blocks, (F32, T, 4, 16), view=lambda x: x.slice(2, 0, 8))


def test_cache_parts():
    write = declare("write", "T k[N, H], i32 slots[N] -> cache T part[S, H]")
    out, graph = call(write, (BF16, T, 8), (I32, T), cache=[(BF16, 16, 8)])
    assert out is None and [t["kind"] for t in graph.data["tensors"]] == ["input", "input", "cache"]
    for part, match in [((BF16, 16, 4), "it needs 8 where it has 4"), ((F32, 16, 8), "T is bf16")]:
        with pytest.raises(TypeError, match=match):
            call(write, (BF16, T, 8), (I32, T), cache=[part])
    with pytest.raises(TypeError, match=r"writes the cache parts part \(out="):
        call(write, (BF16, T, 8), (I32, T))
    # one that is read says so too: the kernel gets every unit of it
    read, plain = declare("read", "cache T k[S, H] -> T y[S]"), declare("plain", "T k[S, H] -> T y[S]")

    class M(oi.Module):
        def __init__(self, op, given):
            self.entry, self.op, self.given = oi.CacheGroup.paged("kv", 16).entry(k=oi.CachePart([16, 8], F32)), op, given

        def forward(self, x):
            return self.op(self.entry.k if self.given else x)

    trace = lambda *a: oi.trace(M(*a), inputs={"x": oi.Input([16, 8], F32)})  # noqa: E731
    trace(read, True), trace(plain, False)
    with pytest.raises(TypeError, match="needs `cache` before its type"):
        trace(plain, True)
    with pytest.raises(TypeError, match="must be a cache part"):
        trace(read, False)


def test_options_and_attributes():
    op = declare("x", "f32 a[N] -> f32 b[N]", "link cublasLt cufft", "comm",
                 attrs="double theta; int32_t sections[3], n; // how many\n bool on; std::int64_t big; uint32_t u;")
    d = op.decl_json({})
    assert d["link"] == ["cublasLt", "cufft"] and d["comm"] is True
    assert d["attrs"] == [["theta", "f64"], ["sections", ["i32", 3]], ["n", "i32"], ["on", "bool"], ["big", "i64"], ["u", "u32"]]
    group = oi.CommGroup("tp", [[0, 1]], 0)
    values = dict(theta=1e7, sections=[1, 2, 3], n=1, on=False, big=2**40, u=7)
    graph = call(op, (F32, T), comm=group, **values)[1]
    assert graph.data["nodes"][0]["attrs"] == values and graph.data["nodes"][0]["comm"] == "tp"
    with pytest.raises(TypeError, match="needs comm="):
        call(op, (F32, T), **values)
    with pytest.raises(TypeError, match='does not say "comm"'):
        call(declare("y", "f32 a[N] -> f32 b[N]"), (F32, T), comm=group)


def test_what_counts_is_the_code():
    s = read_signature('''
        // OI_OP("i32 no[N] -> i32 no2[N]")
        /* OI_ATTRS { int32_t no; }; */
        OI_OP("T x[N, H],"   // the rows
              "T w[H] -> T y[N, H]",
              "link a")
        OI_ATTRS {
            float eps;  // 1e-6; not less
        };
        const char* text = "// no comment";''')
    assert [a.name for a in s.inputs] == ["x", "w"] and list(s.attrs.fields) == ["eps"] and s.link == ["a"]


@pytest.mark.parametrize(("text", "match"), [
    ("int x;", "needs one OI_OP"),
    ('OI_OP("f32 x[N] -> f32 y[N]") OI_OP("f32 x[N] -> f32 y[N]")', "needs one OI_OP"),
    ("OI_OP(DECLARATION)", "needs one OI_OP"),
    ('OI_OP("f32 x[N]")', "expected inputs -> outputs"),
    ('OI_OP("f32 x[N] ->")', "at least one output"),
    ('OI_OP("f32 x -> f32 y[N]")', "expected `type name"),
    ('OI_OP("f33 x[N] -> f32 y[N]")', "'f33' is neither a dtype"),
    ('OI_OP("Tx x[N] -> f32 y[N]")', "neither a dtype"),
    ('OI_OP("f32 x[N],, f32 z[N] -> f32 y[N]")', "missing between commas"),
    ('OI_OP("f32 x[N], f32 x[N] -> f32 y[N]")', "'x' is declared twice"),
    ('OI_OP("f32 out[N] -> f32 y[N]")', "'out' is an argument of every op"),
    ('OI_OP("f32 x[N] -> f32 y[N]") OI_ATTRS { int32_t comm; };', "'comm' is an argument of every op"),
    ('OI_OP("f32 x[N] -> f32 y[M]")', "no input says what M is"),
    ('OI_OP("f32 x[N] -> f32 y[...]")', "no input has"),
    ('OI_OP("f32 x[..., N, ...] -> f32 y[N]")', "stands once"),
    ('OI_OP("f32 x[N +] -> f32 y[N]")', "cannot read the dimension 'N \\+'"),
    ('OI_OP("f32 x[(N] -> f32 y[N]")', "a bracket is not closed"),
    ('OI_OP("f32 x[N 2] -> f32 y[N]")', "cannot read the dimension"),
    ('OI_OP("f32 x[N] -> strided f32 y[N]")', "outputs are contiguous"),
    ('OI_OP("f32 x[N] over z, f32 z[N] -> f32 y[N]")', "only outputs are written over"),
    ('OI_OP("f32 x[N] -> f32 y[N] over z")', "'z' must be an input"),
    ('OI_OP("f32 x[N] -> f32 y[N] over x, f32 z[N] over x")', "no other output is written over"),
    ('OI_OP("f32 x[N] -> cache f32 y[N] over x")', "'x' must be an input"),
    ('OI_OP("f32 x[N] -> f32 y[N]", "link -lfoo")', "unknown option"),
    ('OI_OP("f32 x[N] -> f32 y[N]", "fast")', "unknown option 'fast'"),
    ('OI_OP("f32 x[N] -> f32 y[N]") OI_ATTRS { half eps; };', "cannot read 'half eps'"),
    ('OI_OP("f32 x[N] -> f32 y[N]") OI_ATTRS { float eps = 1; };', "without initial values"),
    ('OI_OP("f32 x[N] -> f32 y[N]") OI_ATTRS { float a; int a; };', "'a' is declared twice"),
    ('OI_OP("f32 x[N] -> f32 y[N * eps]") OI_ATTRS { float eps; };', "attribute 'eps' is no integer"),
])
def test_declarations_that_say_nothing_sensible(tmp_path, text, match):
    (tmp_path / "x.cu").write_text(text)
    with pytest.raises(ValueError, match=match) as e:
        oi.op(tmp_path / "x.cu")
    assert str(tmp_path / "x.cu") in str(e.value)


def test_files(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # the current directory does not matter
    assert oi.op("../../examples/qwen3_5/kernel/embedding.cu").source == str(K / "embedding.cu")
    # code without a file (REPL, exec) falls back to it
    (tmp_path / "k").mkdir()
    (tmp_path / "k" / "op.cu").write_text('OI_OP("f32 x[N] -> f32 y[N]")')
    ns = {"oi": oi}
    exec('op = oi.op("k/op.cu")', ns)
    assert os.path.samefile(ns["op"].source, tmp_path / "k" / "op.cu") and ns["op"].name == "op"
    with pytest.raises(FileNotFoundError, match="does not exist"):
        oi.op(K / "nope.cu")
    (tmp_path / "oi.send.cu").write_text('OI_OP("f32 x[N] -> f32 y[N]")')
    with pytest.raises(ValueError, match="the framework's"):
        oi.op(tmp_path / "oi.send.cu")


def test_a_source_that_changes_between_two_declarations():
    first = declare("changing", "f32 x[N] -> f32 y[N]")
    second = declare("changing", "f32 x[N] -> i32 y[N]")

    class M(oi.Module):
        def forward(self, x):
            return {"a": first(x), "b": second(x)}

    with pytest.raises(ValueError, match="changed between two"):
        oi.trace(M(), inputs={"x": oi.Input([T], F32)})


def test_a_saved_graph_and_a_source_that_changed(tmp_path):
    def write(declaration, attrs="float eps;", body=""):
        (tmp_path / "norm.cu").write_text(f'OI_OP("{declaration}")\nOI_ATTRS {{ {attrs} }};\n{body}')

    write("T x[N, H] -> T y[N, H]")
    graph = call(oi.op(tmp_path / "norm.cu"), (F32, T, 8), eps=1.0)[1]
    graph.save(tmp_path / "graph.json")
    # its code may change, and how the declaration is laid out
    write("T x[N,  H]  ->  T y[N, H]", body="// better now")
    assert oi.Graph.load(tmp_path / "graph.json").data == graph.data
    for change in [("T x[N, H] -> T y[H, N]",), ("T x[N, H] -> T y[N, H]", "double eps;"), ("T x[N, H] -> T y[N, H] over x",)]:
        write(*change)
        with pytest.raises(ValueError, match="norm.cu: its declaration was changed after the model was saved"):
            oi.Graph.load(tmp_path / "graph.json")
