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
import sys
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import NamedTuple

from . import types as _t
from .cache import CacheSpec
from .graph import Entry, Graph, Module, ModuleList, Tensor, _state
from .ops import resolve_source

ALL = "oi.ranks"  # the group of every rank of a replica
_SAMPLING_OUTPUTS = ("oi.next_ids", "oi.logprobs", "oi.top_logprobs.ids", "oi.top_logprobs.values")


@dataclass(frozen=True, slots=True, init=False)
class Transfer:
    """User send and receive kernel sources for values that placement moves across ranks.

    Relative paths are resolved relative to the file that creates `Transfer` (or the current
    directory when there is none), just like `oi.op`. Only needed when placement actually
    deduces cross-rank copies.
    """

    send: str
    recv: str

    def __init__(self, send: str | os.PathLike, recv: str | os.PathLike):
        caller = sys._getframe(1)
        for attr, given in (("send", send), ("recv", recv)):
            path = resolve_source(os.fspath(given), caller)
            if not os.path.isfile(path):
                raise FileNotFoundError(f"transfer {attr} source {path} does not exist")
            object.__setattr__(self, attr, path)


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


def _check_transfer(transfer: Transfer | None) -> None:
    if transfer is not None and not isinstance(transfer, Transfer):
        raise TypeError(f"transfer must be an oi.Transfer or None, got {transfer!r}")


def place(
    graph: Graph,
    rank: int,
    size: int,
    transfer: Transfer | None = None,
    *,
    stage: bool = False,
) -> tuple[Graph, list[Move]]:
    """The part of `graph` that rank `rank` of `size` runs, and the copies between all ranks. A graph in
    which nothing says where it runs comes back as it is: it all runs on all ranks."""
    _check_transfer(transfer)
    if stage and graph.cache is not None:
        raise ValueError("a stage keeps nothing between calls: its graph cannot have caches")
    if all(r is None for r in graph.ranks):
        return graph, []
    caches: dict[tuple[str, str], tuple[tuple[int, ...], str]] = {}
    out, moves = _place(graph, rank, size, caches, transfer=transfer, stage=stage)
    out.cache = None if stage else _cache(graph.cache, out.data["tensors"], set(caches), rank)
    return out, moves


def place_entries(
    entries: Sequence[Entry],
    rank: int,
    size: int,
    transfer: Transfer | None = None,
) -> tuple[list[Entry], list[Move]]:
    """Place every entry of a model for `rank` of `size`, checking cache ownership across all
    entries and pruning the rank's cache spec only after collecting every entry's cache uses."""
    _check_transfer(transfer)
    if all(r is None for e in entries for r in e.graph.ranks):
        return list(entries), []
    caches: dict[tuple[str, str], tuple[tuple[int, ...], str]] = {}
    placed: list[Entry] = []
    moves: list[Move] = []
    for e in entries:
        g, ms = _place(e.graph, rank, size, caches, frozenset(e.args), transfer=transfer)
        placed.append(replace(e, graph=g))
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
    *,
    transfer: Transfer | None = None,
    stage: bool = False,
) -> tuple[Graph, list[Move]]:
    """Deduce cross-rank tensor moves first, then build the local graph for `rank`."""
    data, everyone = graph.data, tuple(range(size))
    tensors, nodes = data["tensors"], data["nodes"]
    where = lambda n: nodes[n]["scope"] or "the model"  # noqa: E731
    what_kind = "stage" if stage else "engine"
    runs = []
    for n, ranks in enumerate(graph.ranks):
        if ranks is not None and (wrong := [r for r in ranks if r not in everyone]):
            raise ValueError(f"{where(n)} is to run on rank {wrong[0]}, but the {what_kind} has {size} (counted from 0)")
        runs.append(everyone if ranks is None else ranks)
    root = lambda t: tensors[t].get("of", t)  # noqa: E731  (a view is part of another tensor)

    # Step 1: deduce cross-rank moves (deduplicated by root tensor) and check cache ownership.
    made = {t: n for n, node in enumerate(nodes) for t in node["outputs"] if tensors[t]["kind"] == "activation"}
    raw_moves: dict[tuple[int, int, int], tuple[int | None, str]] = {}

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
            raw_moves.setdefault((t, *pair), (n, what))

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

    intermediate = not stage and "oi.next_ids" not in data["outputs"] and "output" in data["outputs"]
    if stage or intermediate:
        for name, t in data["outputs"].items():
            need(t, everyone, f"output {name!r}", None)
    else:
        # Sampled protocol outputs leave the replica on rank 0; extra debug outputs stay where they are produced.
        for name, t in data["outputs"].items():
            if name in _SAMPLING_OUTPUTS:
                need(t, (0,), f"output {name!r}", None)

    ordered = sorted(
        ((made[t], t, source, target, consumer) for (t, source, target), consumer in raw_moves.items()),
        key=lambda item: item[:4],
    )
    if ordered and transfer is None:
        prod, t, source, target, (_, what_cons) = ordered[0]
        shape = ", ".join(map(str, tensors[t]["shape"]))
        dtype = tensors[t]["dtype"]
        raise ValueError(
            f"moving tensor {t} ({dtype} [{shape}]) from {where(prod)} on rank {source} "
            f"to {what_cons} on rank {target} requires transfer=oi.Transfer(send=..., recv=...)"
        )
    copies = [
        Move(source, target, where(prod), "an output" if n_cons is None else where(n_cons),
             tensors[t]["shape"], tensors[t]["dtype"])
        for prod, t, source, target, (n_cons, _) in ordered
    ]

    # Step 2: build the local graph for `rank`.
    part = _Part()
    new: dict[int, int] = {}

    def local(t: int) -> int:
        if t not in new:
            info = dict(tensors[t])
            if "of" in info:
                info["of"] = local(info["of"])
            new[t] = part.tensor(info)
        return new[t]

    outputs = {}
    if not stage:
        for t, info in enumerate(tensors):
            # Rank 0 builds the step's system inputs (`oi.*`), while unused user `step.input`
            # declarations are pruned. Keep the same sampling/cache controls and inter-entry args
            # across entries even when different ranks run their sampling heads.
            if info["kind"] == "input" and (
                (rank == 0 and info["name"].startswith("oi."))
                or info["name"].startswith(("oi.cache.", "oi.sample."))
                or info["name"] in entry_args
            ):
                local(t)
        if "oi.next_ids" in data["outputs"]:
            seq_t = next((t for t, info in enumerate(tensors) if info.get("name") == "oi.seq_lens"), None)
            lengths = (
                part.tensor({"kind": "input", "name": "oi.seq_lens", "shape": ["B"], "dtype": "i32"})
                if seq_t is None
                else local(seq_t)
            )
            if rank != 0:
                outputs["oi.next_ids"] = lengths

    by_producer: dict[int, list[tuple[int, int, int, int]]] = {}
    for pair, (prod, t, source, target, _) in enumerate(ordered):
        by_producer.setdefault(prod, []).append((pair, t, source, target))

    old_to_new: dict[int, int] = {}
    stream_of: list[str] = []
    # covered[s][src_s] = highest new node index on src_s already guaranteed before the next node
    # on stream s via same-stream order or prior kept `after` edges.
    covered: dict[str, dict[str, int]] = {}
    for n, node in enumerate(nodes):
        prod_stream = node.get("stream", "main")
        if rank in runs[n]:
            cov = covered.setdefault(prod_stream, {})
            by_stream: dict[str, int] = {}
            for old_pred in node.get("after", []):
                if old_pred not in old_to_new:
                    raise ValueError(
                        f"{where(n)} runs on rank {rank} and waits via after for {where(old_pred)} "
                        f"(on ranks {list(runs[old_pred])}), which does not run on rank {rank}"
                    )
                new_pred = old_to_new[old_pred]
                src_s = stream_of[new_pred]
                if cov.get(src_s, -1) >= new_pred:
                    continue
                if new_pred > by_stream.get(src_s, -1):
                    by_stream[src_s] = new_pred
            new_after = sorted(by_stream.values())
            placed_node = {
                **node,
                "inputs": [local(t) for t in node["inputs"]],
                "outputs": [local(t) for t in node["outputs"]],
            }
            if new_after:
                placed_node["after"] = new_after
            else:
                placed_node.pop("after", None)
            new_idx = len(part.nodes)
            part.node(data["ops"][node["op"]], placed_node)
            old_to_new[n] = new_idx
            stream_of.append(prod_stream)
            cov[prod_stream] = new_idx
            for src_s, pred_idx in by_stream.items():
                cov[src_s] = max(cov.get(src_s, -1), pred_idx)
        for pair, t, source, target in by_producer.get(n, []):
            shown = {"scope": node["scope"], "stage": node["stage"], "comm": ALL}
            if prod_stream != "main":
                shown["stream"] = prod_stream
            dtype = tensors[t]["dtype"]
            if rank == source:
                # an op has an output: this one is never written
                nothing = part.tensor({"kind": "activation", "shape": [1], "dtype": dtype})
                part.node(
                    _exchange("send", dtype, transfer),
                    {
                        **shown,
                        "inputs": [local(t)],
                        "outputs": [nothing],
                        "attrs": {"peer": target},
                        "transfer": {"pair": pair, "direction": "send"},
                    },
                )
            elif rank == target:
                part.node(
                    _exchange("recv", dtype, transfer),
                    {
                        **shown,
                        "inputs": [],
                        "outputs": [local(t)],
                        "attrs": {"peer": source},
                        "transfer": {"pair": pair, "direction": "recv"},
                    },
                )

            if rank in (source, target):
                stream_of.append(prod_stream)
                covered.setdefault(prod_stream, {})[prod_stream] = len(part.nodes) - 1

    def resides_here(t: int) -> bool:
        r_t = root(t)
        if r_t in made:
            return rank in runs[made[r_t]]
        readers = {r for n, node in enumerate(nodes) if any(root(i) == r_t for i in node["inputs"]) for r in runs[n]}
        return rank in readers if readers else True

    if stage or intermediate:
        outputs = {k: local(t) for k, t in data["outputs"].items()}
    else:
        for k, t in data["outputs"].items():
            if k in _SAMPLING_OUTPUTS:
                if rank == 0:
                    outputs[k] = local(t)
            elif resides_here(t):
                outputs[k] = local(t)

    used = {info["name"] for info in part.tensors if info["kind"] == "weight"}
    out = Graph({"version": data["version"], "ops": part.ops, "tensors": part.tensors, "nodes": part.nodes,
                 "outputs": outputs}, None, {k: p for k, p in graph.params.items() if k in used})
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


def _exchange(which: str, dtype: str, transfer: Transfer) -> dict:
    """The op declaration for sending or receiving a tensor of `dtype` using the user's `Transfer` sources."""
    source = transfer.send if which == "send" else transfer.recv
    return {
        "name": f"oi.{which}.{dtype}",
        "source": source,
        "link": [],
        "inputs": [dtype] if which == "send" else [],
        "outputs": [dtype],
        "inplace": [],
        "comm": True,
        "attrs": _t.Attrs(peer=_t.i32).to_json(),
    }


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
