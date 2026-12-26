"""Which ranks run which part of a model (`Module.ranks`): from a trace that says so to the graph of each
rank.

Every rank traces the whole model. From that, a rank keeps the ops that run on it, with their weights
and caches, and where a value is needed on a rank that does not make it, one rank sends it and the
other receives it, at the point where it is made: every rank sees these points in the same order, so
none waits for one that is somewhere else.
"""

from __future__ import annotations

import json
import os
from collections.abc import Sequence
from typing import NamedTuple

from . import types as _t
from .cache import CacheSpec
from .graph import Entry, Graph, Module, ModuleList, Tensor, _state

ALL = "oi.ranks"  # the group of every rank of an engine
_KERNELS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels")


class Move(NamedTuple):
    """A copy of a tensor that every step makes."""

    source: int
    target: int
    made: str  # the modules that make it and that need it
    needed: str
    shape: list
    dtype: str

    def __str__(self) -> str:
        shape = ", ".join(map(str, self.shape))
        return f"rank {self.source} to {self.target}: {self.dtype} [{shape}], from {self.made} to {self.needed}"


def split_layers(layers: ModuleList | list[Module], ranks: int | list[list[int]]) -> None:
    """Give consecutive layers to different ranks, as evenly as they go: to `ranks` ranks, or to these
    sets of ranks (`[[0, 1], [2, 3]]`: the first half runs on 0 and 1). What is outside the layers
    stays where it was, so usually also `model.ranks = [0]`."""
    layers = list(layers)
    sets = [[r] for r in range(ranks)] if isinstance(ranks, int) else [list(r) for r in ranks]
    if not 0 < len(sets) <= len(layers):
        raise ValueError(f"{len(layers)} layers cannot be given to {len(sets)} sets of ranks")
    for i, layer in enumerate(layers):
        layer.ranks = sets[i * len(sets) // len(layers)]


def broadcast(x: Tensor) -> Tensor:
    """`x`, for whichever ranks need it. For a value that some ranks make (`Module.ranks`) and others
    use: it says that the value is the same on all that have it, so any copy will do, and that the
    others are to have the whole of it. Between equally many ranks it is not needed: there each
    gets the value of its counterpart."""
    builder = _state.builder
    if builder is None or not isinstance(x, Tensor):
        raise TypeError(f"broadcast takes a tensor, inside oi.trace, got {x!r}")
    builder.anywhere.add(x._root)
    return x


def place(graph: Graph, rank: int, size: int) -> tuple[Graph, list[Move]]:
    """The part of `graph` that rank `rank` of `size` runs, and the copies between all ranks. A graph in
    which nothing says where it runs comes back as it is: it all runs on all ranks."""
    if all(r is None for r in graph.ranks):
        return graph, []
    caches: dict[tuple[str, str], tuple[tuple[int, ...], str]] = {}
    out, moves = _place(graph, rank, size, caches)
    out.cache = _cache(graph.cache, out.data["tensors"], set(caches), rank)
    return out, moves


def place_entries(entries: Sequence[Entry], rank: int, size: int) -> tuple[list[Entry], list[Move]]:
    """Place every entry of a model for `rank` of `size`, checking cache ownership across all
    entries and pruning the rank's cache spec only after collecting every entry's cache uses."""
    if all(r is None for e in entries for r in e.graph.ranks):
        return list(entries), []
    caches: dict[tuple[str, str], tuple[tuple[int, ...], str]] = {}
    placed: list[Entry] = []
    moves: list[Move] = []
    for e in entries:
        g, ms = _place(e.graph, rank, size, caches, frozenset(e.args))
        placed.append(Entry(e.name, g, chunkable=e.chunkable, positions=e.positions, args=e.args))
        moves.extend(ms)
    spec = next((e.graph.cache for e in entries if e.graph.cache is not None), None)
    tensors = [t for e in placed for t in e.graph.data["tensors"]]
    cache = _cache(spec, tensors, set(caches), rank)
    for e in placed:
        e.graph.cache = cache
    return placed, moves


def _place(
    graph: Graph,
    rank: int,
    size: int,
    caches: dict,
    entry_args: frozenset[str] = frozenset(),
) -> tuple[Graph, list[Move]]:
    """`caches`: the cache entries that any rank uses, the ranks that do, and the modules; filled in. What one
    entry of a model writes another may read."""
    data, everyone = graph.data, tuple(range(size))
    tensors, nodes = data["tensors"], data["nodes"]
    where = lambda n: nodes[n]["scope"] or "the model"  # noqa: E731
    runs = []
    for n, ranks in enumerate(graph.ranks):
        if ranks is not None and (wrong := [r for r in ranks if r not in everyone]):
            raise ValueError(f"{where(n)} is to run on rank {wrong[0]}, but the engine has {size} (counted from 0)")
        runs.append(everyone if ranks is None else ranks)
    root = lambda t: tensors[t].get("of", t)  # noqa: E731  (a view is part of another tensor)

    made = {t: n for n, node in enumerate(nodes) for t in node["outputs"] if tensors[t]["kind"] == "activation"}
    moves: dict[tuple[int, int, int], int] = {}  # (tensor, from, to) -> the first node that needs it there

    def need(t: int, there: tuple[int, ...], what: str, n: int | None):
        t = root(t)
        if t not in made:
            return  # inputs and weights are wherever they are used
        here = runs[made[t]]
        if set(there) <= set(here):
            return
        if t in graph.anywhere:
            pairs = [(here[0], r) for r in there if r not in here]
        elif len(here) == len(there) and not set(here) & set(there):
            pairs = list(zip(here, there))
        else:
            raise ValueError(
                f"{what} {'is read' if n is None else 'runs'} on ranks {list(there)} and needs a value that "
                f"{where(made[t])} makes on {list(here)}. "
                "Is it to have the whole value on each, or a part? If the whole: oi.broadcast(value). If this was to "
                "run in one place only: set `ranks` of the module it is in (of the model itself, for what is outside "
                "the layers)")
        for pair in pairs:
            moves.setdefault((t, *pair), n if n is not None else -1)

    for n, node in enumerate(nodes):
        for t in {*node["inputs"], *node["outputs"]}:
            if tensors[root(t)]["kind"] == "cache":
                key = (tensors[root(t)]["group"], tensors[root(t)]["entry"])
                ranks, who = caches.setdefault(key, (runs[n], where(n)))
                if ranks != runs[n]:
                    raise ValueError(f"{where(n)} on ranks {list(runs[n])} and {who} on ranks {list(ranks)} use the "
                                     f"same cache {key[1]!r}: a rank only has its own")
        for t in node["inputs"]:
            need(t, runs[n], where(n), n)
    # Sampled tokens leave the replica on rank 0. An intermediate tensor
    # stays on each rank for use by that rank's next entry.
    intermediate = "oi.next_ids" not in data["outputs"] and "output" in data["outputs"]
    for name, t in data["outputs"].items():
        need(t, everyone if intermediate else (0,), f"output {name!r}", None)

    part = _Part()
    new: dict[int, int] = {}

    def local(t: int) -> int:
        if t not in new:
            info = dict(tensors[t])
            if "of" in info:
                info["of"] = local(info["of"])
            new[t] = part.tensor(info)
        return new[t]

    for t, info in enumerate(tensors):
        # rank 0 makes the steps, so it has every input that one of the ranks reads; what says where the
        # units of a cache are goes with the cache, which every rank has, as do declared entry args
        if info["kind"] == "input" and (
            rank == 0 or info["name"].startswith("oi.cache.") or info["name"] in entry_args
        ):
            local(t)
    lengths = next((t for t, info in enumerate(tensors) if info.get("name") == "oi.seq_lens"), None)
    lengths = part.tensor({"kind": "input", "name": "oi.seq_lens", "shape": ["B"], "dtype": "i32"}) \
        if lengths is None else local(lengths)

    after: dict[int, list[tuple[int, int, int]]] = {}
    for t, source, target in sorted(moves):
        after.setdefault(made[t], []).append((t, source, target))
    for n, node in enumerate(nodes):
        if rank in runs[n]:
            part.node(data["ops"][node["op"]], {**node, "inputs": [local(t) for t in node["inputs"]],
                                               "outputs": [local(t) for t in node["outputs"]]})
        for t, source, target in after.get(n, []):
            shown = {"scope": node["scope"], "stage": node["stage"], "comm": ALL}
            dtype = tensors[t]["dtype"]
            if rank == source:
                # an op has an output: this one is never written
                nothing = part.tensor({"kind": "activation", "shape": [1], "dtype": dtype})
                part.node(_exchange("send", dtype), {**shown, "inputs": [local(t)], "outputs": [nothing],
                                                     "attrs": {"peer": target}})
            elif rank == target:
                part.node(_exchange("recv", dtype), {**shown, "inputs": [], "outputs": [local(t)],
                                                     "attrs": {"peer": source}})
    # Only what rank 0 produces or samples counts. The others still name a placeholder tensor.
    outputs = (
        {k: local(t) for k, t in data["outputs"].items()}
        if rank == 0 or intermediate
        else {"oi.next_ids" if "oi.next_ids" in data["outputs"] else "oi.seq_lens": lengths}
    )

    used = {info["name"] for info in part.tensors if info["kind"] == "weight"}
    out = Graph({"version": data["version"], "ops": part.ops, "tensors": part.tensors, "nodes": part.nodes,
                 "outputs": outputs}, None, {k: p for k, p in graph.params.items() if k in used})
    copies = [Move(source, target, where(made[t]), "an output" if n < 0 else where(n), tensors[t]["shape"],
                   tensors[t]["dtype"]) for (t, source, target), n in sorted(moves.items())]
    return out, copies


class _Part:
    """A graph as it is put together."""

    def __init__(self):
        self.ops: list[dict] = []
        self.tensors: list[dict] = []
        self.nodes: list[dict] = []
        self._numbers: dict[tuple[str, str], int] = {}

    def tensor(self, info: dict) -> int:
        self.tensors.append({**info, "id": len(self.tensors)})
        return len(self.tensors) - 1

    def node(self, op: dict, node: dict) -> None:
        key = (op["source"], op["name"])
        if key not in self._numbers:
            self._numbers[key] = len(self.ops)
            self.ops.append(op)
        self.nodes.append({**node, "op": self._numbers[key]})


def _exchange(which: str, dtype: str) -> dict:
    """The op that sends or receives a tensor of `dtype`. The Rust side knows them by name, to pair them up
    when it checks that no rank waits for good."""
    return {"name": f"oi.{which}.{dtype}", "source": os.path.join(_KERNELS, f"{which}.cu"), "link": [],
            "inputs": [dtype] if which == "send" else [], "outputs": [dtype], "inplace": [], "comm": True,
            "attrs": _t.Attrs(peer=_t.i32).to_json()}


def _cache(spec: CacheSpec | None, tensors: list[dict], used: set[tuple], rank: int) -> CacheSpec | None:
    """The caches a rank has. Every rank has every group, as units are numbered the same on all: one
    that has nothing to keep in a group keeps a byte."""
    if spec is None:
        return None
    here = {(t["group"], t["entry"]) for t in tensors if t["kind"] == "cache"}
    data = json.loads(json.dumps(spec.data))
    for group in data["groups"]:
        # one that nothing uses is as good on the first rank as anywhere
        keep = lambda e: (group["name"], e["name"]) in here or rank == 0 and (group["name"], e["name"]) not in used  # noqa: E731,B023
        group["entries"] = [e for e in group["entries"] if keep(e)] or [
            {"name": "oi.none", "layers": [], "parts": [{"name": "none", "shape": [1], "dtype": "i8"}]}]
    return CacheSpec(data)
