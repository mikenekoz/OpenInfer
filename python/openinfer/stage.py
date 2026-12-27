"""Stages: computations that run once per call, and what passes between them.

`oi.Stage` describes one, as `oi.Engine` describes an engine. `oi.start(vision=..., lm=...)` runs
several of either on one GPU in this process.
"""

from __future__ import annotations

import json
import os
from typing import Protocol

from . import _core
from .engine import Engine, LocalEngine, _check_ranks, _gpu_index, _host_tensor, _numpy, _to_numpy
from .graph import Graph
from .shards import per_rank


class Stage:
    """A graph that runs once per call: no tokens, no cache, no scheduler.

    Its inputs have a first dimension of `oi.P` (a value for every *item* of a call: patches, audio
    frames, whatever the model counts) or `oi.B` (one for every call). Calls are batched: their
    items follow one another, and `oi.CallOffsets()` as an input tells the graph where each call's
    begin. Every output's first dimension is a multiple of `oi.P` or `oi.B`.

        graph = oi.trace(VisionTower(), inputs={"patches": oi.Input([oi.P, 1536], oi.bf16),
                                                "offsets": oi.CallOffsets()})
        vision = oi.Stage(graph, checkpoint, memory=2 << 30, max_items=4096)

    This is only a description; `start()` or `oi.start(...)` runs it.

    - `memory`: bytes of device memory for everything: weights, activations and inputs, and the
      rest for outputs. A stage whose outputs are all still in use waits.
    - `max_items`: the most items in one batch, so also in one call.
    - `max_calls` (8): the most calls in one batch.
    - `ranks`: where `oi.serve` puts it: a list of replicas, each the list of its ranks in replica order: `[[0], [1]]` is two replicas.
    """

    def __init__(self, graph, checkpoint, *, memory: int, max_items: int, max_calls: int = 8,
                 ranks=((0,),), groups=None, transfer=None):
        from .comm import make_groups
        from .placement import ALL, _check_transfer, place
        self.transfer = transfer

        self.ranks = _check_ranks(ranks)
        size = len(self.ranks[0])
        if isinstance(graph, Graph) and (size > 1 or groups):
            raise TypeError("a stage on several ranks takes a function build(groups) that makes a graph")
        lists, seen = make_groups(groups, size)
        built = [graph(g) for g in seen] if callable(graph) and not isinstance(graph, Graph) else [graph]
        for g in built:
            if not isinstance(g, Graph):
                raise TypeError(f"Stage takes an oi.Graph, got {g!r}")

        def archive(g):
            return json.loads(_core.resolve_stage(json.dumps({
                "version": _core.STAGE_VERSION,
                "model": {
                    "graph": g.data,
                    "manifest": json.loads(g.weights.to_json()),
                    "checkpoint": os.path.abspath(os.fspath(checkpoint)),
                    "grouped": size > 1,
                },
                "stage": {"memory": memory, "max_items": max_items, "max_calls": max_calls},
            })))

        self._groups, self.moves = None, []
        if size > 1:
            if ALL in lists:
                raise ValueError(f"reserved group name {ALL!r}")
            placed = [place(g, r, size, transfer, stage=True) for r, g in enumerate(built)]
            self.moves = placed[0][1]
            self._archives = [archive(g) for g, _ in placed]
            lists = {**lists, ALL: [list(range(size))]}
            used = {n["comm"] for a in self._archives for n in a["model"]["graph"]["nodes"] if "comm" in n}
            self._groups = {"world_size": size,
                            "groups": {k: [r for r in rows if len(r) > 1] for k, rows in lists.items() if k in used}}
            _core.check_stage_ranks([json.dumps(a) for a in self._archives], json.dumps(self._groups))
        else:
            _check_transfer(transfer)
            if built[0].cache is not None:
                raise ValueError("a stage keeps nothing between calls: its graph cannot have caches")
            if any(r is not None for r in built[0].ranks):
                raise ValueError("module placement needs a multi-rank stage")
            self._archives = [archive(built[0])]
        self._archive = self._archives[0]

    def start(self, *, device=None, devices=None, transfer_memory=256 << 20) -> "Program":
        """Run this stage alone, available as program.stage."""
        return start(device=device, devices=devices, transfer_memory=transfer_memory, stage=self)

    def __repr__(self) -> str:
        return f"<oi.Stage {self._archive['model']['checkpoint']}: {json.dumps(self._archive['stage'])}>"

    def __call__(self, **inputs):
        raise TypeError("oi.Stage is a description; run it with oi.start(name=stage) or oi.serve(run, name=stage) "
                        "and call that")


class Handle:
    """An output of a stage call. It is known at once (`shape`, `dtype`); the data follows. While
    the handle lives the data stays, in the stage's memory, or in host memory while that is needed
    for others."""

    def __init__(self, rank, value: int, shape, dtype: str):
        self._rank = rank
        self._value = value
        self.shape = tuple(shape)
        self.dtype = dtype

    def __len__(self) -> int:
        return self.shape[0]

    @property
    def ready(self) -> bool:
        return self._rank.is_ready(self._value)

    def at(self, tokens) -> "Placement":
        """Its rows at `tokens` of a prompt, for an input declared `[oi.T, ...]`: a first token for
        consecutive ones, or one token per row, increasing."""
        return self[:].at(tokens)

    def _place(self, tokens, first, rows):
        if rows == 0:
            raise ValueError("cannot place 0 rows")
        np = _numpy("place a handle's rows")
        tokens = np.asarray(tokens)
        if tokens.dtype.kind not in "iu":
            raise TypeError(f"tokens are integers, got {tokens.dtype}")
        if tokens.ndim == 0:
            tokens = np.arange(rows) + int(tokens)
        if tokens.shape != (rows,):
            raise ValueError(f"{rows} rows but {tokens.shape} tokens")
        if tokens[0] < 0 or (np.diff(tokens) <= 0).any():
            raise ValueError("tokens must be increasing and not negative")
        starts = np.flatnonzero(np.diff(tokens, prepend=-2) != 1)
        ends = np.append(starts[1:], rows)
        return Placement(self, [(int(tokens[s]), first + int(s), int(e - s)) for s, e in zip(starts, ends)])

    def __getitem__(self, rows: slice) -> "Rows":
        """Some of its rows, consecutive ones, to call a stage with: `handle[4:8]`."""
        if not isinstance(rows, slice) or rows.step not in (None, 1):
            raise TypeError("a handle can be cut into consecutive rows: handle[start:stop]")
        start, stop, _ = rows.indices(len(self))
        return Rows(self, start, max(stop - start, 0))

    def on(self, rank):
        if rank != 0:
            raise ValueError("this handle has one shard")
        return self

    def numpy(self, *, rank=0):
        """Read a single shard in host memory, converting bf16 to f32."""
        self.on(rank)
        while (host := self._rank.read(self._value)) is None:
            if not self._rank.step(self._value):
                raise RuntimeError("this output does not fit in its stage's memory next to what requests read")
        return _to_numpy(*host)

    def __del__(self):
        self._rank.release(self._value)

    def __repr__(self) -> str:
        return f"<oi.Handle {self.dtype} {list(self.shape)}>"


class Placement:
    """Rows of a handle at tokens of a prompt (`Handle.at`)."""

    def __init__(self, handle: Handle, runs: list[tuple[int, int, int]]):
        self.handle = handle
        self.runs = runs  # (token, row, rows)


class Rows:
    """Consecutive rows of a handle (`handle[start:stop]`)."""

    def __init__(self, handle: Handle, first: int, rows: int):
        self.handle = handle
        self.first = first
        self.rows = rows

    def at(self, tokens) -> Placement:
        return self.handle._place(tokens, self.first, self.rows)

    def on(self, rank) -> "Rows":
        return Rows(self.handle.on(rank), self.first, self.rows)


def own_value(name: str, handle: Handle, rank) -> int:
    """The number of a handle's value. Every program counts its own."""
    if handle._rank is not rank:
        raise ValueError(f"input {name!r}: this handle is from another program")
    return handle._value


def stage_input(name: str, value, dtype: str, rank):
    """What a call gives for a stage's input `name`: an array, or rows of a handle, which must be of `rank`, the
    program that the stage is part of."""
    if isinstance(value, Handle):
        value = value[:]
    if isinstance(value, Rows):
        return own_value(name, value.handle, rank), value.first, value.rows
    return _host_tensor(name, value, dtype)


class LocalStage:
    """A stage running in this process (`oi.start`). Calling it gives the values of the graph's
    inputs by name, as arrays: `[items, ...]` for an input declared `[oi.P, ...]`, without the
    first dimension for `[oi.B, ...]`. An input with items can also be a `Handle`, or some of its rows
    (`handle[4:8]`): the data then stays in device memory, and the call waits until it is there. Returns a `Handle`, or a dict of them if the graph names
    several outputs. Equal calls share one result."""

    def __init__(self, rank, archive: dict):
        self._rank = rank
        self._stage, self._info = rank.build_stage(json.dumps(archive))
        self._inputs = {t["name"]: t["dtype"] for t in archive["model"]["graph"]["tensors"]
                        if t["kind"] == "input" and not t["name"].startswith("oi.")}

    def __call__(self, **inputs):
        if unknown := sorted(set(inputs) - set(self._inputs)):
            raise ValueError(f"the stage has no input {unknown[0]!r} (its inputs: {sorted(self._inputs)})")
        from .shards import shard
        arrays = {name: stage_input(name, shard(value, 0, 1), self._inputs[name], self._rank)
                  for name, value in inputs.items()}
        outputs = {name: Handle(self._rank, *output) for name, *output in self._rank.call(self._stage, arrays)}
        return outputs if len(outputs) > 1 else next(iter(outputs.values()))

    def info(self) -> dict:
        """Memory by purpose, and unused checkpoint tensors by name prefix."""
        return dict(self._info)


class _ProgramPart(Protocol):
    def info(self) -> dict: ...


class Program:
    """Stages and engines running on one GPU in this process, as attributes under the names given to
    `oi.start`. It stays on the thread that started it. They take turns: a step of an engine first
    runs a batch of every stage that has calls waiting."""

    def __init__(self, device: int, parts: dict):
        self._rank = _core.Rank(device)
        self._parts: dict[str, _ProgramPart] = {}
        try:
            for name, part in parts.items():
                if isinstance(part, Stage):
                    self._parts[name] = LocalStage(self._rank, part._archive)
                elif isinstance(part, Engine):
                    self._parts[name] = LocalEngine._on(self._rank, json.dumps(part._one_rank("oi.start")))
                else:
                    raise TypeError(f"{name}: expected an oi.Stage or oi.Engine, got {part!r}")
        except BaseException:
            self.close()
            raise

    def __getattr__(self, name):
        try:
            return self.__dict__["_parts"][name]
        except KeyError:
            raise AttributeError(f"no stage or engine named {name!r}") from None

    def info(self) -> dict:
        """Calls waiting, outputs computed, reused and evicted, and output memory in use."""
        return self._rank.info()

    def close(self) -> None:
        """Free everything now. Handles still around are of no use after this."""
        for part in self._parts.values():
            if isinstance(part, LocalEngine):
                part.close()
        self._rank.close()

    def __enter__(self) -> "Program":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def start(*, device=None, devices=None, transfer_memory=256 << 20, **parts) -> Program:
    """Build stages and engines on one local device or a list of devices.

        with oi.start(vision=vision, lm=engine) as p:
            image = p.vision(patches=patches)
            p.lm.generate([tokens], 32, inputs=[{"media": image.at(5)}])

    With `device=0` each component runs in the current process. With `devices=[0, 1]`
    each rank has a local worker process. Components can share the same ranks.
    """
    if not parts:
        raise ValueError("oi.start needs at least one stage or engine: oi.start(name=...)")
    if devices is not None:
        if device is not None:
            raise ValueError("device and devices are mutually exclusive")
        from .local import LocalProgram
        return LocalProgram(devices, transfer_memory, parts)
    if any(isinstance(p, Stage) and len(p._archives) > 1 for p in parts.values()):
        raise ValueError("a multi-rank stage needs devices=")
    return Program(_gpu_index(0 if device is None else device), parts)
