"""`Module.ranks`: the graphs of the ranks together compute what the whole graph does. Checked by playing
them through with made-up ops whose results say how they came about."""

import json
import random
from collections import deque

import pytest

import openinfer as oi
from made_up import declare
from openinfer import _core
from openinfer.graph import trace_entries
from openinfer.placement import place, place_entries

F32, I32 = oi.f32, oi.i32


@pytest.fixture
def ops():
    return {
        "embed": declare("embed", "i32 ids[N], f32 table[V, H] -> f32 y[N, H]"),
        "mul": declare("mul", "f32 x[..., H], f32 w[H] -> f32 y[..., H]"),
        "square": declare("square", "f32 x[...], f32 y[...] -> f32 z[...]"),
        "add": declare("add", "f32 x[...], f32 y[...] -> f32 z[...]"),
        "both": declare("both", "f32 x[...] -> f32 y[...], f32 z[...]"),
        "keep": declare("keep", "f32 x[N, H], i32 slots[N] -> f32 y[N, H], cache f32 part[S, H]"),
        "look": declare("look", "f32 x[N, H], cache f32 part[S, H], i32 pages[B, M] -> f32 y[N, H]"),
        "pick": declare("pick", "f32 x[N, H], i32 at[B] -> i32 y[B]"),
    }


def model(ops, layers=4, cached=True, debug=True):
    kv = oi.CacheGroup.paged("kv", block_size=4)

    class Inner(oi.Module):
        def __init__(self):
            self.w = oi.Parameter([8], F32)

        def forward(self, x):
            return ops["mul"](x, self.w)

    class Layer(oi.Module):
        def __init__(self, i):
            self.inner, self.w = Inner(), oi.Parameter([8], F32)
            if cached:
                self.cache = kv.entry(layers=[i], k=oi.CachePart([4, 8], F32))

        def forward(self, x, step):
            y = self.inner(ops["mul"](x, self.w))
            if cached:
                y = ops["keep"](y, step.paged(kv).write_slots, out=[self.cache.k])
                y = ops["look"](y, self.cache.k, step.paged(kv).block_table)
            a, b = ops["both"](y)
            # a view of what another module may have made elsewhere
            return ops["add"](ops["add"](x.view(oi.T, 2, 4).view(oi.T, 8), a), b)

    class Model(oi.Module):
        def __init__(self):
            self.table, self.out = oi.Parameter([64, 8], F32), oi.Parameter([8], F32)
            self.layers = oi.ModuleList(Layer(i) for i in range(layers))

        def forward(self, step):
            first = x = ops["embed"](step.token_ids, self.table)
            seen = {}
            for i, layer in enumerate(self.layers):
                x = layer(x, step)
                seen[f"h{i}"] = x
            x = ops["add"](ops["mul"](x, self.out), first)
            return {"oi.next_ids": ops["pick"](x, step.sample_indices), **(seen if debug else {})}

    return Model()


def trace(m):
    return oi.trace(m, oi.StepInputs(max_blocks=4))


def play(graphs):
    """Run the graphs side by side. Returns, by rank, each graph's outputs and what it wrote to caches; and
    the tensors sent."""
    wires, sent = {}, []

    def run(rank, g):
        data, values, written = g.data, {}, {}

        def value(t):
            info = data["tensors"][t]
            if info["kind"] == "view":
                return ("view", value(info["of"]), str(info["shape"]), str(info["offset"]))
            if info["kind"] == "cache":
                key = (info["group"], info["entry"], info["part"])
                return written.get(key, ("cache", *key))
            return values[t] if info["kind"] == "activation" else (info["kind"], info["name"])

        for node in data["nodes"]:
            op, inputs = data["ops"][node["op"]]["name"], [value(t) for t in node["inputs"]]
            if op.startswith("oi.send."):
                to = node["attrs"]["peer"]
                wires.setdefault((rank, to), deque()).append(inputs[0])
                sent.append((rank, to))
                continue
            if op.startswith("oi.recv."):
                wire = wires.setdefault((node["attrs"]["peer"], rank), deque())
                while not wire:
                    yield
                values[node["outputs"][0]] = wire.popleft()
                continue
            for i, t in enumerate(node["outputs"]):
                info, result = data["tensors"][t], (op, i, *inputs)
                if info["kind"] == "cache":
                    written[(info["group"], info["entry"], info["part"])] = result
                else:
                    values[t] = result
        return {k: value(t) for k, t in data["outputs"].items()}, written

    running, results = {r: run(r, g) for r, g in enumerate(graphs)}, {}
    while running:
        before = len(running), len(sent)
        for r, g in list(running.items()):
            try:
                next(g)
            except StopIteration as e:
                results[r] = e.value
                del running[r]
        assert (len(running), len(sent)) != before, "the ranks wait for each other"
    assert not any(wires.values())
    return [results[r] for r in range(len(graphs))], sent


def check(graph, size):
    """The placed graphs do what `graph` does; returns them."""
    [(want, wrote)], _ = play([graph])
    parts = [place(graph, r, size)[0] for r in range(size)]
    results, sent = play(parts)
    assert results[0][0] == want
    everything = {}
    for _, written in results:
        for key, value in written.items():
            assert everything.setdefault(key, value) == value
    assert everything == wrote
    assert len(sent) == len(place(graph, 0, size)[1])
    for part in parts:
        part.validate()
    return parts


def weights(graph):
    return {t["name"] for t in graph.data["tensors"] if t["kind"] == "weight"}


def test_layers_on_two_ranks(ops):
    m = model(ops)
    m.ranks = [0]
    oi.split_layers(m.layers, 2)
    assert [layer.ranks for layer in m.layers] == [[0], [0], [1], [1]]
    graph = trace(m)
    a, b = check(graph, 2)
    # what a rank does not run it does not hold
    assert weights(b) == {f"layers.{i}.{w}" for i in (2, 3) for w in ("w", "inner.w")}
    assert weights(a) == weights(graph) - weights(b) and set(a.params) == weights(a)
    entries = [[e["name"] for e in json.loads(g.cache.to_json())["groups"][0]["entries"]] for g in (a, b)]
    assert entries == [["layers.0.cache", "layers.1.cache"], ["layers.2.cache", "layers.3.cache"]]
    # over once and back once, and h2 for the outputs
    moves = place(graph, 0, 2)[1]
    assert [(m.source, m.target, m.made, m.needed) for m in moves] == [
        (0, 1, "layers.1", "layers.2"), (1, 0, "layers.2", "an output"), (1, 0, "layers.3", "the model")]
    assert str(moves[0]) == "rank 0 to 1: f32 [T, 8], from layers.1 to layers.2"


def test_nothing_said_changes_nothing(ops):
    graph = trace(model(ops))
    assert place(graph, 1, 2) == (graph, [])


def test_where_a_module_runs(ops):
    m = model(ops, layers=3)
    m.ranks = [1]
    m.layers.ranks = [2]            # the layers are in the list
    m.layers[1].ranks = [0]
    m.layers[1].inner.ranks = [1]
    graph = trace(m)
    runs = dict(zip((n["scope"] for n in graph.data["nodes"]), graph.ranks))
    assert runs == {"": (1,), "layers.0": (2,), "layers.0.inner": (2,), "layers.1": (0,), "layers.1.inner": (1,),
                    "layers.2": (2,), "layers.2.inner": (2,)}
    check(graph, 3)


def test_a_rank_without_caches(ops):
    m = model(ops, layers=2)
    m.ranks, m.layers.ranks = [0], [1]
    a, b = check(trace(m), 2)
    assert [e["name"] for e in json.loads(a.cache.to_json())["groups"][0]["entries"]] == ["oi.none"]
    # the first rank has every input a step is made of
    names = lambda g: {t["name"] for t in g.data["tensors"] if t["kind"] == "input"}  # noqa: E731
    assert "oi.cache.kv.write_slots" in names(a) and names(b) <= names(a)
    # and one that has no layer with a cache can still be told about it
    m = model(ops, layers=2)
    m.ranks = [1]
    m.layers.ranks = [0]
    _, b = check(trace(m), 2)
    assert "oi.cache.kv.block_table" in names(b)


@pytest.mark.parametrize("seed", range(60))
def test_any_placement(ops, seed):
    rng = random.Random(seed)
    size, m = rng.choice([2, 3, 4]), model(ops, layers=rng.randint(1, 5), cached=rng.random() < 0.7)
    m.ranks = [rng.randrange(size)]
    for layer in m.layers:
        for module in (layer, layer.inner):
            if rng.random() < 0.6:
                module.ranks = [rng.randrange(size)]
    check(trace(m), size)


def test_sets_of_ranks(ops):
    # two halves, each on two ranks that do the same: every rank gets its counterpart's value
    m = model(ops, debug=False)
    m.ranks = [0, 1]
    oi.split_layers(m.layers, [[0, 1], [2, 3]])
    parts = check(trace(m), 4)
    assert [n["attrs"]["peer"] for n in parts[1].data["nodes"] if "attrs" in n] == [3, 3]
    m = model(ops)
    oi.split_layers(m.layers, [[0, 1], [2, 3]])
    m.ranks = [0, 1]
    with pytest.raises(ValueError, match=r"output 'h2' is read on ranks \[0\] and needs a value that layers.2 makes on \[2, 3\]"):
        place(trace(m), 0, 4)
    # one to all has to be said
    m = model(ops)
    m.layers[1].ranks = [1]
    with pytest.raises(ValueError, match=r"layers.2 runs on ranks \[0, 1\].*layers.1 makes on \[1\].*oi.broadcast"):
        place(trace(m), 0, 2)
    m = model(ops, layers=2)
    forward, layer = type(m).forward, m.layers[1]
    layer.ranks = [1]
    type(layer).__call__ = lambda self, x, step: oi.broadcast(oi.Module.__call__(self, x, step))
    check(trace(m), 2)
    assert forward is type(m).forward


def test_two_graphs(ops):
    kv = oi.CacheGroup.paged("kv", block_size=4)

    class Layer(oi.Module):
        def __init__(self, i):
            self.w = oi.Parameter([8], F32)
            self.cache = kv.entry(layers=[i], k=oi.CachePart([4, 8], F32))

        def with_cache(self, x, step):
            y = ops["keep"](ops["mul"](x, self.w), step.paged(kv).write_slots, out=[self.cache.k])
            return ops["look"](y, self.cache.k, step.paged(kv).block_table)

        def weights_only(self, x):
            return ops["mul"](x, self.w)

    class Multi(oi.Module):
        def __init__(self):
            self.table, self.out = oi.Parameter([64, 8], F32), oi.Parameter([8], F32)
            self.layers = oi.ModuleList([Layer(0), Layer(1)])
            self.refiner_cache = kv.entry(layers=[2], k=oi.CachePart([4, 8], F32))
            self.refiner_w = oi.Parameter([8], F32)

        @oi.entry(chunkable=True)
        def read(self, step):
            # Uses layers.0.cache (rank 0) and layers.1.cache (rank 1); returns dense hidden tensor.
            x = ops["embed"](step.token_ids, self.table)
            with oi.scope(self.layers[0]):
                x = self.layers[0].with_cache(x, step)
            with oi.scope(self.layers[1]):
                return oi.broadcast(self.layers[1].with_cache(x, step))

        @oi.entry(positions="reuse")
        def refine(self, step, hidden: oi.Input([oi.T, 8], F32)):
            # Exclusive cache on rank 1 not touched by `read` or `advance`.
            with oi.scope(self.layers[1]):
                y = ops["keep"](ops["mul"](hidden, self.refiner_w), step.paged(kv).write_slots,
                                out=[self.refiner_cache.k])
            return {"oi.next_ids": ops["pick"](ops["mul"](y, self.out), step.sample_indices)}

        @oi.entry
        def advance(self, step):
            # Uses layers.0.cache (rank 0), but only layers.1's weights on rank 1.
            x = ops["embed"](step.token_ids, self.table)
            with oi.scope(self.layers[0]):
                x = self.layers[0].with_cache(x, step)
            with oi.scope(self.layers[1]):
                x = self.layers[1].weights_only(x)
            return {"oi.next_ids": ops["pick"](ops["mul"](x, self.out), step.sample_indices)}

    m = Multi()
    m.ranks, m.layers[1].ranks = [0], [1]
    entries = trace_entries(m, oi.StepInputs(max_blocks=4))
    by_rank = [place_entries(entries, r, 2)[0] for r in range(2)]
    for idx, entry in enumerate(entries):
        [(want, wrote)], _ = play([entry.graph])
        per_rank = [by_rank[r][idx].graph for r in range(2)]
        for g in per_rank:
            g.validate()
        results, _ = play(per_rank)
        assert results[0][0] == want
        combined = {k: v for _, w in results for k, v in w.items()}
        assert combined == wrote
    # Neither `layers.1.cache` (only in `read`) nor `refiner_cache` (only in `refine`) is pruned on rank 1.
    rank1_caches = [e["name"] for e in json.loads(by_rank[1][0].graph.cache.to_json())["groups"][0]["entries"]]
    assert rank1_caches == ["layers.1.cache", "refiner_cache"]
    assert by_rank[1][1].graph.cache.data == by_rank[1][0].graph.cache.data
    names = {t["name"] for t in json.loads(oi.weight_manifest(*by_rank[1]).to_json())["targets"]}
    assert names == {"layers.1.w", "refiner_w"}


@pytest.mark.parametrize("on", [0, 1])
def test_where_the_model_samples(ops, tmp_path, on):
    sample = declare("sample", "f32 x[N, H], i32 at[B], i32 top_logprobs[B], f32 temperature[B], f32 top_p[B], i32 top_k[B],"
                     "f32 min_p[B], i64 seed[B] -> i32 ids[B], f32 logprobs[B], i32 top_ids[B, n], f32 top_values[B, n]",
                     attrs="int32_t n;")

    class Head(oi.Module):
        def forward(self, x, step):
            s = step.sample
            out = sample(x, step.sample_indices, s.top_logprobs, s.temperature, s.top_p, s.top_k, s.min_p, s.seed, n=5)
            return dict(zip(("oi.next_ids", "oi.logprobs", "oi.top_logprobs.ids", "oi.top_logprobs.values"), out))

    class Model(oi.Module):
        def __init__(self):
            self.table, self.head = oi.Parameter([64, 8], F32), Head()

        def forward(self, step):
            return self.head(ops["embed"](step.token_ids, self.table), step)

    def build(groups):
        m = Model()
        m.ranks, m.head.ranks = [0], [on]
        return trace(m)

    (tmp_path / "config.json").write_text('{"vocab_size": 64}')
    (tmp_path / "model.safetensors").write_bytes((2).to_bytes(8, "little") + b"{}")
    engine = oi.Engine(build, tmp_path, memory=1 << 20, max_seq_len=8, ranks=[[0, 1]])
    # the tokens and their logprobs go to the rank that answers
    assert len(engine.moves) == (0 if on == 0 else 5)

    class Alternating(Model):
        @oi.entry(chunkable=True)
        def first(self, step):
            return self.forward(step)

        @oi.entry
        def next(self, step):
            return self.other(ops["embed"](step.token_ids, self.table), step)

    def two_heads(groups):
        m = Alternating()
        m.other = Head()
        m.ranks, m.head.ranks, m.other.ranks = [0], [on], [1 - on]
        return m

    placed = oi.Engine(two_heads, tmp_path, memory=1 << 20, max_seq_len=8, ranks=[[0, 1]])
    assert len(placed.moves) == 5


def test_mistakes(ops, tmp_path):
    m = model(ops)
    m.layers[0].ranks = [2]
    with pytest.raises(ValueError, match="layers.0 is to run on rank 2, but the engine has 2"):
        place(trace(m), 0, 2)
    for wrong in ([], [0, 0], 1, [-1], ["a"]):
        m = model(ops)
        m.layers[1].ranks = wrong
        with pytest.raises(ValueError, match="ranks of layers.1: expected a list of rank numbers"):
            trace(m)
    m = model(ops, layers=2)
    m.ranks = [0]
    m.layers[1].ranks = [1]
    m.layers[1].cache = m.layers[0].cache
    with pytest.raises(ValueError, match="use the same cache"):
        place(trace(m), 0, 2)
    # also when the two uses are in different @oi.entry methods
    kv = oi.CacheGroup.paged("kv", block_size=4)

    class SharedAcrossEntries(oi.Module):
        def __init__(self):
            self.table = oi.Parameter([64, 8], F32)
            self.a = oi.Module()
            self.b = oi.Module()
            self.cache = kv.entry(layers=[0], k=oi.CachePart([4, 8], F32))

        @oi.entry(chunkable=True)
        def first_entry(self, step):
            x = ops["embed"](step.token_ids, self.table)
            with oi.scope(self.a):
                return oi.broadcast(ops["keep"](x, step.paged(kv).write_slots, out=[self.cache.k]))

        @oi.entry
        def second_entry(self, step):
            x = ops["embed"](step.token_ids, self.table)
            with oi.scope(self.b):
                return {"oi.next_ids": ops["pick"](
                    ops["look"](x, self.cache.k, step.paged(kv).block_table), step.sample_indices)}

    shared = SharedAcrossEntries()
    shared.ranks, shared.a.ranks, shared.b.ranks = [0], [0], [1]
    traced = trace_entries(shared, oi.StepInputs(max_blocks=4))
    for rank in (0, 1):
        with pytest.raises(ValueError, match="use the same cache"):
            place_entries(traced, rank, 2)
    with pytest.raises(ValueError, match="cannot be given"):
        oi.split_layers(m.layers, 3)
    # a stage is on one rank
    (tmp_path / "model.safetensors").write_bytes((2).to_bytes(8, "little") + b"{}")

    class One(oi.Module):
        ranks = [0]

        def forward(self, x):
            return ops["square"](x, x)

    graph = oi.trace(One(), inputs={"x": oi.Input([oi.P, 2], F32)})
    with pytest.raises(NotImplementedError, match="a stage runs on one rank"):
        oi.Stage(graph, tmp_path, memory=1 << 20, max_items=2)


def test_an_engine_of_placed_layers(ops, tmp_path):
    (tmp_path / "config.json").write_text('{"vocab_size": 64}')
    (tmp_path / "model.safetensors").write_bytes((2).to_bytes(8, "little") + b"{}")

    def build(groups):
        m = model(ops)
        m.ranks = [0]
        oi.split_layers(m.layers, 2)
        return trace(m)

    # which also has the Rust side play the copies through
    # a group that is not used is not made
    lm = oi.Engine(build, tmp_path, memory=1 << 20, max_seq_len=8, ranks=[[0, 1]], groups={"tp": 2})
    assert len(lm.moves) == 3 and lm._groups == {"world_size": 2, "groups": {"oi.ranks": [[0, 1]]}}
    broken = [json.dumps(a) for a in lm._archives]
    other = json.loads(broken[1])
    sends = next(n for n in other["model"]["entries"][0]["graph"]["nodes"] if "peer" in n.get("attrs", {}))
    sends["attrs"]["peer"] = 1
    with pytest.raises(ValueError, match="wait for each other for good"):
        _core.check_ranks([broken[0], json.dumps(other)], json.dumps(lm._groups))

    # build(groups) returning a Module with multiple @oi.entry methods is called once per rank in a replica
    calls = []

    class TwoEntryPlaced(oi.Module):
        def __init__(self):
            self.base = model(ops, layers=2, debug=False)
            self.base.ranks = [0]
            oi.split_layers(self.base.layers, 2)

        @oi.entry(chunkable=True)
        def read(self, step):
            return self.base(step)

        @oi.entry
        def step_one(self, step):
            return self.base(step)

    def build_module(groups):
        calls.append(groups)
        return TwoEntryPlaced()

    lm2 = oi.Engine(build_module, tmp_path, memory=1 << 20, max_seq_len=16, ranks=[[0, 1], [2, 3]])
    assert len(calls) == 2
    assert [e["name"] for e in lm2._archives[0]["model"]["entries"]] == ["read", "step_one"]
