"""Per-request execution plans: record dependencies during `run`, validate the full plan, then execute.

During `run(p, req)`:
- `p.<host>(...)` runs `out(*args, **kwargs)` (metadata only) and records a deferred host call.
- `p.<stage>(...)` infers output shapes via `_core.stage_shapes` and records a deferred stage call.
- `p.<engine>.<entry>(...)`, `.scan(...)`, `.loop(...)` record ordered engine operations over
  absolute token/row ranges and return logical results carrying source, shape, dtype and positions.

No CPU worker, GPU stage, or engine request is submitted until `run` returns and the full plan
passes validation.
"""

from __future__ import annotations

import concurrent.futures
import json
import operator
import threading
from concurrent.futures import Future
from dataclasses import dataclass, replace
from .shards import PerRank, position, stage_inputs
from typing import Any, Callable

from . import _core
from .engine import _host_tensor, _numpy
from .graph import Input
from .stage import Handle, Placement

_FLOAT_DTYPES = frozenset({"f32", "f16", "bf16"})
_INT_DTYPES = frozenset({"i64", "i32", "i8", "u8", "bool"})
_SUPPORTED_HOST_DTYPES = _FLOAT_DTYPES | _INT_DTYPES


def _np_dtype_map() -> dict[str, Any]:
    np = _numpy("validate host arrays")
    return {
        "f32": np.float32,
        "f16": np.float16,
        "bf16": np.float32,  # numpy has no bf16; OpenInfer passes bf16 host arrays as f32
        "i64": np.int64,
        "i32": np.int32,
        "i8": np.int8,
        "u8": np.uint8,
        "bool": np.bool_,
    }


def _default_stage_shapes(archive_json: str, inputs: dict[str, list[int]]) -> dict[str, tuple[list[int], str]]:
    return _core.stage_shapes(archive_json, inputs)


def _host_dtype_compatible(actual: str, expected: str) -> bool:
    return actual == expected or (actual == "f32" and expected == "bf16")


# ---------------------------------------------------------------------------
# Specifications (built once per served program part)


@dataclass(frozen=True)
class HostSpec:
    """Description of a served `oi.host` part."""

    name: str
    out: Callable | None
    submit: Callable[[str, tuple, dict], Future]


@dataclass(frozen=True)
class StageInputSpec:
    name: str
    dtype: str
    per_item: bool
    rest: tuple[int, ...]


@dataclass(frozen=True)
class StageSpec:
    """Description of a served `oi.Stage` part."""

    name: str
    part: int
    archive_json: str
    inputs: dict[str, StageInputSpec]
    max_items: int
    front: Any
    infer_shapes: Callable[[str, dict[str, list[int]]], dict[str, tuple[list[int], str]]] = _default_stage_shapes

    consumers: tuple = ()
    shard_archives: tuple[str, ...] = ()

    @classmethod
    def from_archive(cls, name: str, part: int, archive: dict, front, infer_shapes=None, archives=None) -> "StageSpec":
        members = archives or [archive]
        inputs: dict[str, StageInputSpec] = {}
        for t in (t for member in members for t in member["model"]["graph"]["tensors"]):
            if t["kind"] != "input" or t["name"].startswith("oi."):
                continue
            shape = t["shape"]
            per_item = bool(shape) and shape[0] == "P"
            rest = tuple(d for d in shape[1:] if isinstance(d, int))
            inputs[t["name"]] = StageInputSpec(
                name=t["name"],
                dtype=t["dtype"],
                per_item=per_item,
                rest=rest,
            )
        max_items = int(archive["stage"]["max_items"])
        return cls(
            name=name,
            part=part,
            archive_json=json.dumps(archive),
            inputs=inputs,
            max_items=max_items,
            front=front,
            infer_shapes=_default_stage_shapes if infer_shapes is None else infer_shapes,
            consumers=tuple(stage_inputs(a) for a in members),
            shard_archives=tuple(map(json.dumps, members)) if len(members) > 1 else (),
        )

    def shapes(self, inputs):
        if not self.shard_archives:
            return self.infer_shapes(self.archive_json, inputs)
        items = next((shape[0] for k, shape in inputs.items() if self.inputs[k].per_item and shape), None)
        # check_stage_ranks already established one output signature. Bind each rank's own inputs.
        for archive, used in zip(self.shard_archives, self.consumers, strict=True):
            local = {k: inputs[k] for k in used if k in inputs}
            outputs = _core.stage_shapes(archive, local, items)
        return outputs


@dataclass(frozen=True)
class ModelInputSpec:
    """A request-level `step.input` declared by an engine model."""

    name: str
    dtype: str
    per_token: bool
    before: tuple[int, ...]
    after: tuple[int, ...]
    repeat_last: bool

    def given_shape(self, prompt_len: int) -> list[int]:
        mid = (prompt_len,) if self.per_token else ()
        return [*self.before, *mid, *self.after]


@dataclass(frozen=True)
class EntryArgSpec:
    """An intermediate tensor argument of an engine entry (`entry['args']`)."""

    name: str
    dtype: str
    rest: tuple[int, ...]


@dataclass(frozen=True)
class EntrySpec:
    """One entry from `archive['model']['entries']`."""

    index: int
    name: str
    chunkable: bool
    loop_only: bool
    positions: str  # "append" | "reuse"
    args: tuple[EntryArgSpec, ...]
    has_next_ids: bool
    next_ids_dtype: str | None
    has_output: bool
    output_rest: tuple[int, ...] | None
    output_dtype: str | None


@dataclass(frozen=True)
class EngineSpec:
    """Description of a served `oi.Engine` part (archive version 2)."""

    name: str
    part: int
    entries: tuple[EntrySpec, ...]
    entries_by_name: dict[str, EntrySpec]
    inputs: dict[str, ModelInputSpec]
    max_seq_len: int
    max_tokens: int

    consumers: tuple = ()

    @classmethod
    def from_archive(cls, name: str, part: int, archive: dict) -> "EngineSpec":
        if isinstance(archive, list):
            specs = [cls.from_archive(name, part, a) for a in archive]
            return replace(specs[0], inputs={k: v for s in specs for k, v in s.inputs.items()},
                           consumers=tuple(s.inputs for s in specs))
        model = archive["model"]
        raw_entries = model.get("entries")
        if not isinstance(raw_entries, list) or not raw_entries:
            raise ValueError(f"engine {name!r}: archive model.entries must be a non-empty list")
        entries: list[EntrySpec] = []
        entries_by_name: dict[str, EntrySpec] = {}
        inputs: dict[str, ModelInputSpec] = {}

        for index, raw in enumerate(raw_entries):
            entry_name = raw["name"]
            if entry_name in entries_by_name:
                raise ValueError(f"engine {name!r}: duplicate entry name {entry_name!r}")
            positions = raw["positions"]
            if positions not in ("append", "reuse"):
                raise ValueError(f"engine {name!r} entry {entry_name!r}: invalid positions {positions!r}")
            chunkable = bool(raw["chunkable"])
            arg_names = list(raw.get("args") or ())
            arg_set = set(arg_names)
            graph = raw["graph"]
            by_id = {t["id"]: t for t in graph["tensors"]}
            by_name = {t["name"]: t for t in graph["tensors"] if t["kind"] == "input"}

            arg_specs: list[EntryArgSpec] = []
            for arg_name in arg_names:
                t = by_name.get(arg_name)
                if t is None:
                    raise ValueError(f"engine {name!r} entry {entry_name!r}: arg {arg_name!r} missing from graph inputs")
                shape = t["shape"]
                if not shape or shape[0] != "T" or not all(isinstance(d, int) and d > 0 for d in shape[1:]):
                    raise ValueError(
                        f"engine {name!r} entry {entry_name!r}: arg {arg_name!r} must have shape [T, ...], got {shape}"
                    )
                arg_specs.append(EntryArgSpec(name=arg_name, dtype=t["dtype"], rest=tuple(shape[1:])))

            for t in graph["tensors"]:
                if t["kind"] != "input" or t["name"].startswith("oi.") or "default" not in t or t["name"] in arg_set:
                    continue
                spec = _parse_model_input(t)
                prev = inputs.get(spec.name)
                if prev is not None and prev != spec:
                    raise ValueError(
                        f"engine {name!r} entry {entry_name!r}: input {spec.name!r} disagrees with another entry"
                    )
                inputs[spec.name] = spec

            outputs = graph.get("outputs", {})
            has_next_ids = "oi.next_ids" in outputs
            next_ids_dtype = by_id[outputs["oi.next_ids"]]["dtype"] if has_next_ids else None

            has_output = False
            output_rest: tuple[int, ...] | None = None
            output_dtype: str | None = None
            if "output" in outputs:
                out_t = by_id[outputs["output"]]
                out_shape = out_t["shape"]
                if out_shape and out_shape[0] == "T" and all(isinstance(d, int) and d > 0 for d in out_shape[1:]):
                    has_output = True
                    output_rest = tuple(out_shape[1:])
                    output_dtype = out_t["dtype"]

            entry = EntrySpec(
                index=index,
                name=entry_name,
                chunkable=chunkable,
                loop_only=raw.get("loop_only", False),
                positions=positions,
                args=tuple(arg_specs),
                has_next_ids=has_next_ids,
                next_ids_dtype=next_ids_dtype,
                has_output=has_output,
                output_rest=output_rest,
                output_dtype=output_dtype,
            )
            entries.append(entry)
            entries_by_name[entry_name] = entry

        engine_cfg = archive["engine"]
        max_seq_len = int(engine_cfg["max_seq_len"])
        max_tokens = int(engine_cfg.get("max_tokens", 2048))
        return cls(
            name=name,
            part=part,
            entries=tuple(entries),
            entries_by_name=entries_by_name,
            inputs=inputs,
            max_seq_len=max_seq_len,
            max_tokens=max_tokens,
        )


def _parse_model_input(t: dict) -> ModelInputSpec:
    name = t["name"]
    shape = t["shape"]
    axes = [i for i, d in enumerate(shape) if d in ("T", "B")]
    if len(axes) != 1:
        raise ValueError(f"model input {name!r}: expected exactly one T or B dimension, got {shape}")
    axis = axes[0]
    per_token = shape[axis] == "T"
    before = tuple(shape[:axis])
    after = tuple(shape[axis + 1:])
    if not all(isinstance(d, int) and d > 0 for d in (*before, *after)):
        raise ValueError(f"model input {name!r}: non-symbol dimensions must be positive ints, got {shape}")
    return ModelInputSpec(
        name=name,
        dtype=t["dtype"],
        per_token=per_token,
        before=before,
        after=after,
        repeat_last=t.get("after") == "last",
    )


# ---------------------------------------------------------------------------
# Deferred logical values returned during `run(p, req)`


class PlanValue:
    """Base class for unevaluated values recorded inside `run(p, req)`."""

    _plan: "RequestPlan"
    _source: str

    def __bool__(self):
        raise TypeError(f"cannot check truth value of unevaluated result from {self._source} inside run()")

    def __iter__(self):
        raise TypeError(f"cannot iterate over unevaluated result from {self._source} inside run()")

    def __contains__(self, _item):
        raise TypeError(f"cannot test membership on unevaluated result from {self._source} inside run()")

    def __array__(self, *args, **kwargs):
        raise TypeError(f"cannot convert unevaluated result from {self._source} to a numpy array inside run()")

    def __int__(self):
        raise TypeError(f"cannot convert unevaluated result from {self._source} to int inside run()")

    def __float__(self):
        raise TypeError(f"cannot convert unevaluated result from {self._source} to float inside run()")

    def __index__(self):
        raise TypeError(f"cannot use unevaluated result from {self._source} as an index inside run()")

    def numpy(self):
        raise TypeError(f"cannot read .numpy() of unevaluated result from {self._source} inside run()")


class HostRef(PlanValue):
    """Logical reference to a host function's output array (or a slice/index of it)."""

    def __init__(
        self,
        plan: "RequestPlan",
        op_id: int,
        host_name: str,
        key: str | None,
        shape: tuple[int, ...],
        dtype: str,
        steps: tuple[tuple[int, int] | int, ...] = (),
    ):
        self._plan = plan
        self._op_id = op_id
        self._host_name = host_name
        self._key = key
        self.shape = tuple(shape)
        self.dtype = dtype
        self._steps = steps
        self._source = f"host {host_name!r}" if key is None else f"host {host_name!r}[{key!r}]"

    def __len__(self) -> int:
        if not self.shape:
            raise TypeError(f"len() of 0-d tensor from {self._source}")
        return self.shape[0]

    def __getitem__(self, idx) -> "HostRef":
        if isinstance(idx, PlanValue):
            raise TypeError(f"cannot slice {self._source} with unevaluated index from {idx._source}")
        if not self.shape:
            raise IndexError(f"cannot index 0-d tensor from {self._source}")
        if isinstance(idx, slice):
            if idx.step not in (None, 1):
                raise TypeError(f"{self._source}: only consecutive slices ref[start:stop] are supported")
            start, stop, _ = idx.indices(self.shape[0])
            stop = max(stop, start)
            if self._steps and isinstance(self._steps[-1], tuple):
                prev_start, _ = self._steps[-1]
                steps = (*self._steps[:-1], (prev_start + start, prev_start + stop))
            else:
                steps = (*self._steps, (start, stop))
            return HostRef(self._plan, self._op_id, self._host_name, self._key, (stop - start, *self.shape[1:]),
                           self.dtype, steps)
        if isinstance(idx, int) and not isinstance(idx, bool):
            n = self.shape[0]
            pos = idx + n if idx < 0 else idx
            if not 0 <= pos < n:
                raise IndexError(f"index {idx} is out of bounds for axis 0 with size {n} of {self._source}")
            if self._steps and isinstance(self._steps[-1], tuple):
                prev_start, _ = self._steps[-1]
                steps = (*self._steps[:-1], prev_start + pos)
            else:
                steps = (*self._steps, pos)
            return HostRef(self._plan, self._op_id, self._host_name, self._key, self.shape[1:], self.dtype, steps)
        raise TypeError(f"{self._source}: only consecutive slices ref[start:stop] or int indices are supported")

    def at(self, _tokens):
        raise TypeError(
            f"cannot call .at() on CPU host output from {self._source}; pass it directly to a stage or engine input"
        )

    def __repr__(self) -> str:
        return f"<HostRef {self._source} {self.dtype} {list(self.shape)}>"


class OpaqueHostRef(PlanValue):
    """Logical reference to a host call registered without `out=shape_fn`."""

    def __init__(self, plan: "RequestPlan", op_id: int, host_name: str):
        self._plan = plan
        self._op_id = op_id
        self._host_name = host_name
        self._source = f"host {host_name!r}"

    def _no_out(self, what: str) -> TypeError:
        return TypeError(
            f"host function {self._host_name!r} has no 'out' shape specification; pass out=... to oi.host() "
            f"before {what}"
        )

    @property
    def shape(self):
        raise self._no_out("reading .shape")

    @property
    def dtype(self):
        raise self._no_out("reading .dtype")

    def __len__(self):
        raise self._no_out("calling len()")

    def __getitem__(self, _idx):
        raise self._no_out("indexing or slicing its result")

    def at(self, _tokens):
        raise self._no_out("calling .at()")

    def __repr__(self) -> str:
        return f"<OpaqueHostRef {self._source}>"


class StageRef(PlanValue):
    """Logical reference to a stage output (or a contiguous slice of its rows)."""

    def __init__(
        self,
        plan: "RequestPlan",
        op_id: int,
        stage_name: str,
        output_name: str,
        shape: tuple[int, ...],
        dtype: str,
        start: int = 0,
        base_rows: int | None = None,
        width: int = 1, selected: int | None = None,
    ):
        self._plan = plan
        self._op_id = op_id
        self._width, self._selected = width, selected
        self._stage_name = stage_name
        self._output_name = output_name
        self.shape = tuple(shape)
        self.dtype = dtype
        self._start = start
        self._base_rows = shape[0] if base_rows is None else base_rows
        self._stop = start + shape[0]
        self._source = f"stage {stage_name!r}[{output_name!r}]"

    def __len__(self) -> int:
        return self.shape[0]

    def __getitem__(self, rows: slice) -> "StageRef":
        if not isinstance(rows, slice) or rows.step not in (None, 1):
            raise TypeError("a handle can be cut into consecutive rows: handle[start:stop]")
        s, e, _ = rows.indices(len(self))
        e = max(e, s)
        return StageRef(
            self._plan,
            self._op_id,
            self._stage_name,
            self._output_name,
            (e - s, *self.shape[1:]),
            self.dtype,
            start=self._start + s,
            base_rows=self._base_rows, width=self._width, selected=self._selected,
        )

    def on(self, rank):
        ref = self[:]
        rank = position(rank, self._width)
        ref._width = 1
        if ref._selected is None:
            ref._selected = rank
        return ref

    def at(self, tokens) -> "PlanPlacement":
        """Place this stage ref's rows at `tokens` of a prompt (deferred until plan execution)."""
        if isinstance(tokens, PlanValue):
            raise TypeError(f"placement tokens must be known at plan time, got unevaluated result from {tokens._source}")
        np = _numpy("place a handle's rows")
        rows = len(self)
        if rows == 0:
            raise ValueError("cannot place 0 rows")
        arr = np.asarray(tokens)
        if arr.dtype == object or arr.dtype.kind not in "iu":
            raise TypeError(f"tokens are integers, got {arr.dtype}")
        if arr.ndim == 0:
            arr = np.arange(rows) + int(arr)
        if arr.shape != (rows,):
            raise ValueError(f"{rows} rows but {arr.shape} tokens")
        if arr[0] < 0 or (np.diff(arr) <= 0).any():
            raise ValueError("tokens must be increasing and not negative")
        starts = np.flatnonzero(np.diff(arr, prepend=-2) != 1)
        ends = np.append(starts[1:], rows)
        runs = [(int(arr[s]), self._start + int(s), int(e - s)) for s, e in zip(starts, ends)]
        return PlanPlacement(self, runs)

    def __repr__(self) -> str:
        return f"<StageRef {self._source} {self.dtype} {list(self.shape)}>"


class PlanPlacement:
    """Deferred rows of a `StageRef` placed at prompt token indices (`StageRef.at`)."""

    def __init__(self, ref: StageRef, runs: list[tuple[int, int, int]]):
        self.ref = ref
        self.runs = runs  # (token, row_in_base_output, length)

    def __repr__(self) -> str:
        return f"<PlanPlacement {self.ref._source} runs={self.runs}>"


class EngineRef(PlanValue):
    """Logical reference to the output of an engine entry call or a slice of its rows."""

    def __init__(
        self,
        plan: "RequestPlan",
        engine: EngineSpec,
        entry: EntrySpec,
        op_index: int,
        pos_start: int,
        pos_end: int,
        *,
        is_slice: bool = False,
    ):
        self._plan = plan
        self._engine = engine
        self._entry = entry
        self._op_index = op_index
        self._pos_start = pos_start
        self._pos_end = pos_end
        self._is_slice = is_slice
        self._has_output = entry.has_output
        self._has_next_ids = entry.has_next_ids and not is_slice
        if entry.has_output:
            self.shape: tuple[int, ...] = (pos_end - pos_start, *entry.output_rest)
            self.dtype: str | None = entry.output_dtype
        else:
            self.shape = ()
            self.dtype = entry.next_ids_dtype
        self._source = f"engine {engine.name!r} entry {entry.name!r}"

    @property
    def positions(self) -> tuple[int, int]:
        """Absolute sequence position range `[start, end)` covered by this value."""
        return (self._pos_start, self._pos_end)

    def __len__(self) -> int:
        if not self._has_output:
            raise TypeError(f"result of {self._source} has no per-token tensor output")
        return self._pos_end - self._pos_start

    def __getitem__(self, rows: slice) -> "EngineRef":
        if not self._has_output:
            raise TypeError(f"result of {self._source} has no per-token tensor output to slice")
        if not isinstance(rows, slice) or rows.step not in (None, 1):
            raise TypeError("an engine output can be cut into consecutive rows: h[start:stop]")
        s, e, _ = rows.indices(len(self))
        e = max(e, s)
        return EngineRef(
            self._plan,
            self._engine,
            self._entry,
            self._op_index,
            self._pos_start + s,
            self._pos_start + e,
            is_slice=True,
        )

    def __repr__(self) -> str:
        pos = f"[{self._pos_start}:{self._pos_end}]"
        return f"<EngineRef {self._source} {pos} {self.dtype} {list(self.shape)}>"


class Generation(PlanValue):
    """Terminal generation plan returned by `p.<engine>.<entry>.loop(...)` or `oi.generate(...)`."""

    def __init__(self, plan: "RequestPlan", engine: EngineSpec, entry: EntrySpec, op_index: int):
        self._plan = plan
        self._engine = engine
        self._entry = entry
        self._op_index = op_index
        self._source = f"engine {engine.name!r} entry {entry.name!r}.loop(...)"

    def __repr__(self) -> str:
        return f"<Generation {self._source}>"


# ---------------------------------------------------------------------------
# Engine entry proxy & `generate` helper


class EngineEntry:
    """One named entry of a served engine (`p.lm.<entry>`)."""

    def __init__(self, plan: "RequestPlan", call, engine: EngineSpec, entry: EntrySpec):
        self._plan = plan
        self._call = call
        self._engine = engine
        self._entry = entry

    def __call__(self, *args, **kwargs) -> EngineRef:
        """Record an indivisible call (`op="call"`) to this entry."""
        self._call.check()
        return self._record("call", args, kwargs)

    def scan(self, *args, **kwargs) -> EngineRef:
        """Record a chunkable scan (`op="scan"`) over the input sequence."""
        self._call.check()
        return self._record("scan", args, kwargs)

    def loop(self, first: EngineRef) -> Generation:
        """Record the terminal generation loop (`op="loop"`) starting from sampled token `first`."""
        self._call.check()
        if not isinstance(first, EngineRef):
            if isinstance(first, PlanValue):
                raise TypeError(
                    f"entry {self._entry.name!r}.loop() expects a sampled result from an earlier entry on "
                    f"engine {self._engine.name!r}, got result from {first._source}"
                )
            raise TypeError(
                f"entry {self._entry.name!r}.loop() expects a sampled result from an earlier entry on "
                f"engine {self._engine.name!r}, got {first!r}"
            )
        if first._plan is not self._plan:
            raise ValueError(
                f"entry {self._entry.name!r}.loop(): argument from {first._source} belongs to another request"
            )
        if first._engine is not self._engine:
            raise ValueError(
                f"entry {self._entry.name!r}.loop(): cannot pass output of engine {first._engine.name!r} "
                f"to engine {self._engine.name!r}"
            )
        op = self._plan.record_engine_loop(self._engine, self._entry, first)
        return Generation(self._plan, self._engine, self._entry, op.index)

    def _record(self, op_kind: str, args: tuple, kwargs: dict) -> EngineRef:
        entry = self._entry
        what = f"engine {self._engine.name!r} entry {entry.name!r}"
        if entry.positions == "append":
            if entry.args:
                raise ValueError(f"{what}: append entry cannot declare intermediate args {list(a.name for a in entry.args)}")
            if len(args) > 1:
                raise TypeError(f"{what} takes 1 positional argument (tokens), got {len(args)}")
            if len(args) == 1:
                if "tokens" in kwargs:
                    raise TypeError(f"{what}: got multiple values for argument 'tokens'")
                raw_tokens = args[0]
                step_inputs = dict(kwargs)
            elif "tokens" in kwargs:
                step_inputs = dict(kwargs)
                raw_tokens = step_inputs.pop("tokens")
            else:
                raise TypeError(f"{what}: missing required argument 'tokens'")
            tokens = _parse_tokens(raw_tokens, what)
            op = self._plan.record_engine_append(self._engine, entry, op_kind, tokens, step_inputs)
            return EngineRef(self._plan, self._engine, entry, op.index, 0, len(tokens))

        # positions == "reuse"
        if not entry.args:
            raise ValueError(f"{what}: reuse entry has no intermediate tensor arguments")
        if len(args) > len(entry.args):
            raise TypeError(f"{what} takes {len(entry.args)} positional argument(s), got {len(args)}")
        step_inputs = dict(kwargs)
        bound: dict[str, EngineRef] = {}
        for i, arg_spec in enumerate(entry.args):
            if i < len(args):
                if arg_spec.name in step_inputs:
                    raise TypeError(f"{what}: got multiple values for argument {arg_spec.name!r}")
                val = args[i]
            elif arg_spec.name in step_inputs:
                val = step_inputs.pop(arg_spec.name)
            else:
                raise TypeError(f"{what}: missing required argument {arg_spec.name!r}")
            if not isinstance(val, EngineRef):
                if isinstance(val, PlanValue):
                    raise TypeError(
                        f"{what} arg {arg_spec.name!r}: expected an engine output from {self._engine.name!r}, "
                        f"got result from {val._source}"
                    )
                raise TypeError(
                    f"{what} arg {arg_spec.name!r}: expected an engine output from {self._engine.name!r}, got {val!r}"
                )
            if val._plan is not self._plan:
                raise ValueError(f"{what} arg {arg_spec.name!r}: value from {val._source} belongs to another request")
            if val._engine is not self._engine:
                raise ValueError(
                    f"{what} arg {arg_spec.name!r}: cannot pass output of engine {val._engine.name!r} "
                    f"to engine {self._engine.name!r}"
                )
            bound[arg_spec.name] = val

        first_ref = bound[entry.args[0].name]
        for arg_name, ref in bound.items():
            if (ref._op_index, ref._pos_start, ref._pos_end) != (
                first_ref._op_index,
                first_ref._pos_start,
                first_ref._pos_end,
            ):
                raise ValueError(
                    f"{what}: intermediate arguments must refer to the same source and position range "
                    f"(got {arg_name!r} from op {ref._op_index} [{ref._pos_start}:{ref._pos_end}])"
                )
        op = self._plan.record_engine_reuse(self._engine, entry, op_kind, bound, first_ref, step_inputs)
        return EngineRef(self._plan, self._engine, entry, op.index, first_ref._pos_start, first_ref._pos_end)

    def __repr__(self) -> str:
        return f"<EngineEntry {self._engine.name}.{self._entry.name}>"


def generate(entry: EngineEntry, tokens, **inputs) -> Generation:
    """Run the prompt with a scan or whole call, then loop from the first sampled token."""
    if not isinstance(entry, EngineEntry):
        raise TypeError(f"oi.generate expects an engine entry such as p.lm.forward, got {entry!r}")
    prompt = entry.scan if entry._entry.chunkable else entry
    return entry.loop(prompt(tokens, **inputs))


# ---------------------------------------------------------------------------
# Internal recorded operations


@dataclass
class _HostOp:
    id: int
    spec: HostSpec
    args: tuple
    kwargs: dict
    deps: tuple[int, ...]
    out_mode: str  # "none" | "single" | "dict"
    outputs: dict[str | None, tuple[tuple[int, ...], str]] | None


@dataclass(frozen=True)
class _StageArg:
    kind: str  # "literal" | "host_ref" | "stage_ref"
    dtype: str
    value: Any  # numpy array, HostRef, or StageRef


@dataclass
class _StageOp:
    id: int
    spec: StageSpec
    args: dict[tuple[int, str], _StageArg]
    deps: tuple[int, ...]
    outputs: dict[str, tuple[tuple[int, ...], str]]


@dataclass
class _EngineOp:
    index: int
    engine: EngineSpec
    entry: EntrySpec
    op: str  # "scan" | "call" | "loop"
    start: int
    end: int
    source: int | None
    tokens: list[int] | None
    source_ref: EngineRef | None
    bound_args: dict[str, EngineRef]
    step_inputs: dict[str, Any]


@dataclass(frozen=True)
class _EngineInput:
    kind: str  # "literal" | "host_ref" | "placements"
    dtype: str
    value: Any  # numpy array, HostRef, or tuple[PlanPlacement, ...]


# ---------------------------------------------------------------------------
# Recording and validation


def _at_position(value, pos, width):
    if isinstance(value, PerRank):
        value = value.at_position(pos, width)
    if isinstance(value, StageRef):
        if value._width not in (1, width):
            raise ValueError(f"expected {width} shards, got {value._width}, select a shard with on(rank)")
        return value.on(pos if value._width > 1 else 0)
    if isinstance(value, PlanPlacement):
        return PlanPlacement(_at_position(value.ref, pos, width), value.runs)
    if isinstance(value, (list, tuple)) and any(isinstance(p, PlanPlacement) for p in value):
        return [_at_position(p, pos, width) for p in value]
    return value


class RequestPlan:
    """Per-request dependency recorder. Nothing executes until `finalize()` and `execute()`."""

    def __init__(self):
        self._lock = threading.Lock()
        self._ops: list[_HostOp | _StageOp] = []
        self._engine_ops: list[_EngineOp] = []

    def record_host(self, spec: HostSpec, args: tuple, kwargs: dict):
        deps: list[int] = []
        _collect_host_deps(args, self, spec.name, deps)
        _collect_host_deps(kwargs, self, spec.name, deps)

        if spec.out is None:
            with self._lock:
                op_id = len(self._ops)
                self._ops.append(_HostOp(op_id, spec, args, kwargs, tuple(deps), "none", None))
            return OpaqueHostRef(self, op_id, spec.name)

        declared = spec.out(*args, **kwargs)
        if isinstance(declared, Input):
            shape, dtype = _check_concrete_input(spec.name, None, declared)
            outputs: dict[str | None, tuple[tuple[int, ...], str]] = {None: (shape, dtype)}
            with self._lock:
                op_id = len(self._ops)
                self._ops.append(_HostOp(op_id, spec, args, kwargs, tuple(deps), "single", outputs))
            return HostRef(self, op_id, spec.name, None, shape, dtype)

        if isinstance(declared, dict):
            if not declared:
                raise ValueError(f"host function {spec.name!r}: out must return a non-empty dict or oi.Input")
            outputs = {}
            for key, item in declared.items():
                if not isinstance(key, str) or not key:
                    raise TypeError(f"host function {spec.name!r}: out dict keys must be non-empty strings, got {key!r}")
                if not isinstance(item, Input):
                    raise TypeError(f"host function {spec.name!r}: out[{key!r}] must be an oi.Input, got {item!r}")
                outputs[key] = _check_concrete_input(spec.name, key, item)
            with self._lock:
                op_id = len(self._ops)
                self._ops.append(_HostOp(op_id, spec, args, kwargs, tuple(deps), "dict", outputs))
            return {
                key: HostRef(self, op_id, spec.name, key, shape, dtype)
                for key, (shape, dtype) in outputs.items()
                if key is not None
            }

        raise TypeError(
            f"host function {spec.name!r}: out must return an oi.Input or dict[str, oi.Input], got {declared!r}"
        )

    def record_stage(self, spec: StageSpec, inputs: dict[str, Any]):
        if unknown := sorted(set(inputs) - set(spec.inputs)):
            raise ValueError(f"the stage has no input {unknown[0]!r} (its inputs: {sorted(spec.inputs)})")

        args_by_rank = {}
        input_shapes = {}
        deps = {}
        consumers = spec.consumers or (spec.inputs,)
        width = len(consumers)
        for name, raw in inputs.items():
            in_spec = spec.inputs[name]
            for pos, used in enumerate(consumers):
                if name not in used:
                    continue
                value = _at_position(raw, pos, width)
                if isinstance(value, PlanValue) and value._plan is not self:
                    raise ValueError(f"input {name!r}: value from {value._source} belongs to another request")
                if isinstance(value, StageRef):
                    if not in_spec.per_item:
                        raise ValueError(f"input {name!r} is one value per call: give it as an array, not a handle")
                    if value.dtype != in_spec.dtype:
                        rest = ", ".join(str(d) for d in in_spec.rest)
                        want = f"[items, {rest}]" if rest else "[items]"
                        raise ValueError(
                            f'input "{name}" is {in_spec.dtype} {want}, got {value.dtype} {list(value.shape)}'
                        )
                    kind = "stage_ref"
                elif isinstance(value, HostRef):
                    if not _host_dtype_compatible(value.dtype, in_spec.dtype):
                        raise ValueError(
                            f'input "{name}" is {in_spec.dtype}, got {value.dtype} {list(value.shape)} from {value._source}'
                        )
                    kind = "host_ref"
                elif isinstance(value, OpaqueHostRef):
                    raise value._no_out(f"passing it to stage {spec.name!r} input {name!r}")
                elif isinstance(value, Handle):
                    raise ValueError(f"input {name!r}: this handle is from another program")
                elif isinstance(value, (PlanPlacement, Placement)):
                    raise TypeError(f"input {name!r}: stage inputs take a handle or slice, not .at(...)")
                elif isinstance(value, PlanValue):
                    raise TypeError(f"input {name!r}: cannot pass {value._source} to stage {spec.name!r}")
                else:
                    value = _as_checked_literal(name, value, in_spec.dtype)
                    kind = "literal"

                shape = list(value.shape)
                if input_shapes.setdefault(name, shape) != shape:
                    raise ValueError(f"all shards of stage input {name!r} need the same shape")
                args_by_rank[pos, name] = _StageArg(kind, in_spec.dtype, value)
                if kind != "literal":
                    deps[value._op_id] = None

        inferred = spec.shapes(input_shapes)
        if not isinstance(inferred, dict) or not inferred:
            raise RuntimeError(f"stage {spec.name!r}: shape inference returned no outputs")
        outputs = {out_name: (tuple(int(d) for d in shape), str(dtype)) for out_name, (shape, dtype) in inferred.items()}

        with self._lock:
            op_id = len(self._ops)
            self._ops.append(_StageOp(op_id, spec, args_by_rank, tuple(deps), outputs))

        refs = {
            out_name: StageRef(self, op_id, spec.name, out_name, shape, dtype, width=width)
            for out_name, (shape, dtype) in outputs.items()
        }
        return refs if len(refs) > 1 else next(iter(refs.values()))

    def record_engine_append(
        self,
        engine: EngineSpec,
        entry: EntrySpec,
        op_kind: str,
        tokens: list[int],
        step_inputs: dict[str, Any],
    ) -> _EngineOp:
        _check_step_input_refs(self, step_inputs)
        with self._lock:
            idx = len(self._engine_ops)
            op = _EngineOp(
                index=idx,
                engine=engine,
                entry=entry,
                op=op_kind,
                start=0,
                end=len(tokens),
                source=None,
                tokens=tokens,
                source_ref=None,
                bound_args={},
                step_inputs=step_inputs,
            )
            self._engine_ops.append(op)
        return op

    def record_engine_reuse(
        self,
        engine: EngineSpec,
        entry: EntrySpec,
        op_kind: str,
        bound_args: dict[str, EngineRef],
        source_ref: EngineRef,
        step_inputs: dict[str, Any],
    ) -> _EngineOp:
        _check_step_input_refs(self, step_inputs)
        with self._lock:
            idx = len(self._engine_ops)
            op = _EngineOp(
                index=idx,
                engine=engine,
                entry=entry,
                op=op_kind,
                start=source_ref._pos_start,
                end=source_ref._pos_end,
                source=source_ref._op_index,
                tokens=None,
                source_ref=source_ref,
                bound_args=bound_args,
                step_inputs=step_inputs,
            )
            self._engine_ops.append(op)
        return op

    def record_engine_loop(self, engine: EngineSpec, entry: EntrySpec, first: EngineRef) -> _EngineOp:
        with self._lock:
            idx = len(self._engine_ops)
            op = _EngineOp(
                index=idx,
                engine=engine,
                entry=entry,
                op="loop",
                start=0,
                end=0,
                source=first._op_index,
                tokens=None,
                source_ref=first,
                bound_args={},
                step_inputs={},
            )
            self._engine_ops.append(op)
        return op

    def finalize(self, answer: Any) -> "ValidatedPlan":
        """Validate the complete recorded plan and compute retention ranges and wire JSON."""
        if not isinstance(answer, Generation):
            raise TypeError(f"run must return p.<engine>.generate(...) or an engine loop, got {answer!r}")
        if answer._plan is not self:
            raise ValueError("returned generation belongs to another request")

        ops = tuple(self._ops)
        engine_ops = tuple(self._engine_ops)
        if not engine_ops:
            raise ValueError("plan has no engine operations")

        engine = answer._engine
        for op in engine_ops:
            if op.engine is not engine:
                raise ValueError(
                    f"a request can use at most one engine, got {op.engine.name!r} and {engine.name!r}"
                )

        # Ending check: `answer` must be the final engine op, and no earlier op may be a loop.
        if answer._op_index != len(engine_ops) - 1:
            after = engine_ops[answer._op_index + 1]
            raise ValueError(f"engine call {after.entry.name!r} after terminal .loop()")
        for op in engine_ops[:-1]:
            if op.op == "loop":
                raise ValueError(f"engine {engine.name!r}: .loop() can only appear once, at the end of the plan")

        # Identify the prompt append operation.
        append_ops = [op for op in engine_ops if op.op != "loop" and op.entry.positions == "append"]
        if not append_ops:
            raise ValueError(f"engine {engine.name!r}: plan must include an entry call with prompt tokens")
        if len(append_ops) > 1:
            raise ValueError(f"engine {engine.name!r}: prompt tokens were provided more than once")
        prompt_op = append_ops[0]
        if prompt_op.entry.loop_only:
            raise ValueError(f"entry {prompt_op.entry.name!r} needs ckpt_slots to start a shared prompt")
        if prompt_op.index != 0:
            raise ValueError(f"engine {engine.name!r}: prompt entry {prompt_op.entry.name!r} must come before reuse calls")
        tokens = prompt_op.tokens
        prompt_len = len(tokens)
        if prompt_len == 0:
            raise ValueError("the prompt is empty")
        if prompt_len >= engine.max_seq_len:
            raise ValueError(f"a prompt has 1..{engine.max_seq_len} tokens (got {prompt_len} tokens)")

        # Validate every engine op in order.
        for i, op in enumerate(engine_ops):
            what = f"engine {engine.name!r} entry {op.entry.name!r}"
            if op.op == "loop":
                if op.entry.positions != "append":
                    raise ValueError(f"{what}: loop entry must append positions, got {op.entry.positions!r}")
                if op.entry.args:
                    raise ValueError(f"{what}: loop entry cannot take intermediate arguments")
                if not op.entry.has_next_ids:
                    raise ValueError(f"{what}: loop entry must produce oi.next_ids")
                if op.source is None or not 0 <= op.source < i:
                    raise ValueError(f"{what}: invalid loop source {op.source!r}")
                if op.source_ref is None or op.source_ref._plan is not self:
                    raise ValueError(f"{what}: loop source belongs to another request")
                if op.source_ref._is_slice:
                    raise ValueError(f"{what}: cannot pass a slice to .loop(); pass the sampled result")
                src_op = engine_ops[op.source]
                if not src_op.entry.has_next_ids:
                    raise ValueError(
                        f"{what}: .loop() source entry {src_op.entry.name!r} does not produce oi.next_ids"
                    )
                if op.start != 0 or op.end != 0:
                    raise ValueError(f"{what}: loop range must be [0, 0)")
            elif op.entry.positions == "append":
                if op.op == "scan":
                    if not op.entry.chunkable:
                        raise ValueError(
                            f"{what} is not chunkable; call p.{engine.name}.{op.entry.name}(...) instead of .scan(...)"
                        )
                elif op.op == "call":
                    if op.end - op.start > engine.max_tokens:
                        raise ValueError(
                            f"{what}: indivisible call has {op.end - op.start} rows, exceeding max_tokens={engine.max_tokens}"
                        )
                else:
                    raise ValueError(f"{what}: unknown op {op.op!r}")
                if op.start != 0 or op.end != prompt_len or op.source is not None:
                    raise ValueError(f"{what}: invalid append range [{op.start}, {op.end}) with source={op.source}")
            else:
                # positions == "reuse"
                if op.op != "call":
                    raise ValueError(
                        f"{what}: reuse entry cannot be called with .{op.op}(); call it directly"
                    )
                if op.source is None or not 0 <= op.source < i:
                    raise ValueError(f"{what}: invalid reuse source {op.source!r}")
                src_op = engine_ops[op.source]
                src_ref = op.source_ref
                if src_ref is None or src_ref._plan is not self or src_ref._engine is not engine:
                    raise ValueError(f"{what}: invalid reuse source reference")
                if not src_op.entry.has_output or not src_ref._has_output:
                    raise ValueError(
                        f"{what}: source entry {src_op.entry.name!r} does not produce an intermediate tensor 'output'"
                    )
                if op.start >= op.end:
                    raise ValueError(f"{what}: empty slice [{op.start}:{op.end}]")
                if op.start < src_op.start or op.end > src_op.end or op.start < 0 or op.end > prompt_len:
                    raise ValueError(
                        f"{what}: slice [{op.start}:{op.end}] outside source range [{src_op.start}:{src_op.end}]"
                    )
                rows = op.end - op.start
                if rows > engine.max_tokens:
                    raise ValueError(
                        f"{what}: indivisible call has {rows} rows, exceeding max_tokens={engine.max_tokens}"
                    )
                for arg_spec in op.entry.args:
                    ref = op.bound_args.get(arg_spec.name)
                    if ref is None:
                        raise ValueError(f"{what}: missing argument {arg_spec.name!r}")
                    if ref.dtype != arg_spec.dtype:
                        raise ValueError(
                            f"{what} arg {arg_spec.name!r}: expected dtype {arg_spec.dtype}, got {ref.dtype}"
                        )
                    if tuple(ref.shape[1:]) != arg_spec.rest:
                        rest_fmt = ", ".join(map(str, arg_spec.rest))
                        want_fmt = f"[T, {rest_fmt}]" if rest_fmt else "[T]"
                        raise ValueError(
                            f"{what} arg {arg_spec.name!r}: expected shape {want_fmt}, got {list(ref.shape)}"
                        )

        # Merge and validate request-level `step.input`s across all engine calls.
        raw_inputs: dict[str, Any] = {}
        for op in engine_ops:
            for k, v in op.step_inputs.items():
                if k in raw_inputs:
                    raise ValueError(f"engine {engine.name!r}: input {k!r} was provided more than once")
                raw_inputs[k] = v

        if unknown := sorted(set(raw_inputs) - set(engine.inputs)):
            raise ValueError(f"the model has no input {unknown[0]!r} (its own inputs: {sorted(engine.inputs)})")

        validated_inputs: dict[tuple[int, str], _EngineInput] = {}
        consumers = engine.consumers or (engine.inputs,)
        for name, value in raw_inputs.items():
            for pos, used in enumerate(consumers):
                if name in used:
                    local = _at_position(value, pos, len(consumers))
                    validated_inputs[pos, name] = _validate_engine_input(self, engine.inputs[name], local, prompt_len)

        if engine_ops[-1].source != len(engine_ops) - 2:
            raise ValueError("loop must consume the immediately preceding sample")
        if any(op.entry.has_next_ids for op in engine_ops[:-2]):
            raise ValueError("only the initial sample and the loop may produce oi.next_ids")

        # Match the per-rank reservation. Two slices may overlap or leave a gap.
        ranges: dict[int, list[tuple[int, int]]] = {}
        for op in engine_ops[:-1]:
            if op.source is not None:
                ranges.setdefault(op.source, []).append((op.start, op.end))
        retention: dict[int, list[tuple[int, int]]] = {}
        for source, slices in ranges.items():
            merged = retention[source] = []
            for start, end in sorted(slices):
                if merged and start <= merged[-1][1]:
                    merged[-1] = merged[-1][0], max(end, merged[-1][1])
                else:
                    merged.append((start, end))
        rows = sum(end - start for spans in retention.values() for start, end in spans)
        if rows > engine.max_tokens:
            raise ValueError(f"retained rows ({rows}) exceed max_tokens ({engine.max_tokens})")

        wire_ops = [
            {
                "entry": op.entry.index,
                "op": op.op,
                "start": op.start,
                "end": op.end,
                "source": op.source,
            }
            for op in engine_ops
        ]
        plan_json = json.dumps(wire_ops)

        return ValidatedPlan(
            ops=ops,
            engine=engine,
            tokens=tokens,
            inputs=validated_inputs,
            wire_ops=wire_ops,
            plan_json=plan_json,
            retention=retention,
        )


def _check_concrete_input(host_name: str, key: str | None, spec: Input) -> tuple[tuple[int, ...], str]:
    where = f"host function {host_name!r}" if key is None else f"host function {host_name!r} output {key!r}"
    dims: list[int] = []
    for d in spec.shape:
        if isinstance(d, bool) or not isinstance(d, int) or d < 0:
            raise ValueError(f"{where}: output shape must have concrete non-negative int sizes, got {spec.shape}")
        dims.append(d)
    dtype = spec.dtype.name
    if dtype not in _SUPPORTED_HOST_DTYPES:
        raise ValueError(f"{where}: unsupported host output dtype {dtype!r}")
    return tuple(dims), dtype


def _contains_plan_value(obj) -> bool:
    if isinstance(obj, (PlanValue, PlanPlacement, Handle, Placement)):
        return True
    if isinstance(obj, (list, tuple)):
        return any(_contains_plan_value(x) for x in obj)
    if isinstance(obj, dict):
        return any(_contains_plan_value(k) or _contains_plan_value(v) for k, v in obj.items())
    return False


def _collect_host_deps(obj, plan: RequestPlan, host_name: str, deps_out: list[int]) -> None:
    if isinstance(obj, (HostRef, OpaqueHostRef)):
        if obj._plan is not plan:
            raise ValueError(f"host function {host_name!r}: argument from {obj._source} belongs to another request")
        if obj._op_id not in deps_out:
            deps_out.append(obj._op_id)
        return
    if isinstance(obj, PlanValue):
        if obj._plan is not plan:
            raise ValueError(f"host function {host_name!r}: argument from {obj._source} belongs to another request")
        raise TypeError(
            f"host function {host_name!r}: cannot pass device result from {obj._source} to a CPU host function"
        )
    if isinstance(obj, (PlanPlacement, Handle, Placement)):
        raise TypeError(f"host function {host_name!r}: cannot pass a device handle or placement to a CPU host function")
    if isinstance(obj, (list, tuple)):
        for x in obj:
            _collect_host_deps(x, plan, host_name, deps_out)
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _collect_host_deps(k, plan, host_name, deps_out)
            _collect_host_deps(v, plan, host_name, deps_out)


def _check_step_input_refs(plan: RequestPlan, step_inputs: dict[str, Any]) -> None:
    def walk(name: str, obj) -> None:
        if isinstance(obj, PlanValue):
            if obj._plan is not plan:
                raise ValueError(f"input {name!r}: value from {obj._source} belongs to another request")
        elif isinstance(obj, PerRank):
            walk(name, obj.values)
        elif isinstance(obj, PlanPlacement):
            if obj.ref._plan is not plan:
                raise ValueError(f"input {name!r}: placement from {obj.ref._source} belongs to another request")
        elif isinstance(obj, (list, tuple)):
            for item in obj:
                walk(name, item)
        elif isinstance(obj, dict):
            for k, v in obj.items():
                walk(name, k)
                walk(name, v)

    for name, value in step_inputs.items():
        walk(name, value)


def _parse_tokens(tokens, what: str) -> list[int]:
    if isinstance(tokens, PlanValue):
        raise TypeError(f"{what}: prompt tokens must be known at plan time, got unevaluated result from {tokens._source}")
    if isinstance(tokens, (str, bytes, bytearray)):
        raise TypeError(f"{what}: expected a sequence of token ids, got {type(tokens).__name__}")
    try:
        items = list(tokens)
    except TypeError:
        raise TypeError(f"{what}: expected a sequence of token ids, got {type(tokens).__name__}") from None
    out: list[int] = []
    for t in items:
        if isinstance(t, PlanValue):
            raise TypeError(f"{what}: token id must be known at plan time, got unevaluated result from {t._source}")
        if isinstance(t, bool) or type(t).__name__ == "bool_":
            raise TypeError(f"{what}: token ids must be integers, got bool")
        try:
            v = operator.index(t)
        except TypeError:
            raise TypeError(f"{what}: token ids must be integers, got {type(t).__name__}") from None
        if v < 0 or v >= (1 << 32):
            raise ValueError(f"{what}: token id {v} out of uint32 range")
        out.append(v)
    return out


def _as_checked_literal(name: str, value, dtype: str):
    if _contains_plan_value(value):
        raise TypeError(f"input {name!r}: cannot embed unevaluated plan values inside a host array")
    np = _numpy("give inputs")
    a = np.asarray(value)
    if a.dtype == object:
        raise TypeError(f"input {name!r} is {dtype}, got {a.dtype} values")
    allowed = "fiub" if dtype in _FLOAT_DTYPES else "iub"
    if a.dtype.kind not in allowed:
        raise TypeError(f"input {name!r} is {dtype}, got {a.dtype} values")
    if dtype in _INT_DTYPES:
        target = _np_dtype_map()[dtype]
        with np.errstate(over="ignore"):
            cast = a.astype(target, copy=False)
            if (cast != a).any():
                raise ValueError(f"input {name!r} is {dtype}: some values do not fit")
    return a


def _validate_engine_input(plan: RequestPlan, spec: ModelInputSpec, value: Any, prompt_len: int) -> _EngineInput:
    name = spec.name
    placed = [value] if isinstance(value, PlanPlacement) else value
    if isinstance(placed, (list, tuple)) and any(isinstance(p, PlanPlacement) for p in placed):
        if not all(isinstance(p, PlanPlacement) for p in placed):
            raise TypeError(f"input {name!r}: a list of placements cannot hold anything else")
        if not spec.per_token or spec.before:
            raise ValueError(f"input {name!r}: rows of values are for inputs whose first dimension is T")
        if spec.repeat_last:
            raise ValueError(f"input {name!r} repeats its last value, which needs an array for the whole prompt")
        end = 0
        for p in placed:
            if p.ref._plan is not plan:
                raise ValueError(f"input {name!r}: this handle belongs to another request")
            if p.ref.dtype != spec.dtype or len(p.ref.shape) < 1 or tuple(p.ref.shape[1:]) != spec.after:
                raise ValueError(
                    f"input {name!r} takes rows of {spec.dtype} {list(spec.after)}, "
                    f"the value is {p.ref.dtype} {list(p.ref.shape)}"
                )
            for token, row, length in p.runs:
                if row + length > p.ref._base_rows:
                    raise ValueError(f"input {name!r}: rows {row}..{row + length} of a value of {p.ref._base_rows}")
                if token < end or token + length > prompt_len:
                    raise ValueError(
                        f"input {name!r}: rows must be placed in order of tokens, without overlap, within the "
                        f"{prompt_len} prompt tokens; got {token}..{token + length} after {end}"
                    )
                end = token + length
        return _EngineInput("placements", spec.dtype, tuple(placed))

    if isinstance(value, StageRef):
        if value._plan is not plan:
            raise ValueError(f"input {name!r}: this handle belongs to another request")
        raise TypeError(f"input {name!r}: say which tokens the handle's rows are for, with handle.at(...)")

    if isinstance(value, (Handle, Placement)):
        raise ValueError(f"input {name!r}: this handle is from another program")
    if isinstance(value, (list, tuple)) and any(isinstance(x, (Handle, Placement)) for x in value):
        raise ValueError(f"input {name!r}: this handle is from another program")

    if isinstance(value, HostRef):
        if value._plan is not plan:
            raise ValueError(f"input {name!r}: value from {value._source} belongs to another request")
        if not _host_dtype_compatible(value.dtype, spec.dtype):
            raise ValueError(f"input {name!r} is {spec.dtype}, got {value.dtype} {list(value.shape)}")
        want = spec.given_shape(prompt_len)
        if list(value.shape) != want:
            what = f" for {prompt_len} prompt tokens" if spec.per_token else ""
            raise ValueError(f"input {name!r} is {spec.dtype} {want}{what}, got {value.dtype} {list(value.shape)}")
        return _EngineInput("host_ref", spec.dtype, value)

    if isinstance(value, OpaqueHostRef):
        if value._plan is not plan:
            raise ValueError(f"input {name!r}: value from {value._source} belongs to another request")
        raise value._no_out(f"passing it to engine input {name!r}")

    if isinstance(value, PlanValue):
        raise TypeError(f"input {name!r}: cannot pass {value._source} as a request step.input")

    arr = _as_checked_literal(name, value, spec.dtype)
    want = spec.given_shape(prompt_len)
    if list(arr.shape) != want:
        what = f" for {prompt_len} prompt tokens" if spec.per_token else ""
        raise ValueError(f"input {name!r} is {spec.dtype} {want}{what}, got {arr.dtype} {list(arr.shape)}")
    return _EngineInput("literal", spec.dtype, arr)


# ---------------------------------------------------------------------------
# Validated plan & execution


class _SimpleHandle:
    """Default handle wrapper when `ValidatedPlan.execute()` runs outside `program.py`."""

    def __init__(self, front, _call, value: int, shape, dtype: str):
        self._rank = front
        self._value = value
        self.shape = tuple(shape)
        self.dtype = dtype
        self._released = False

    def release(self) -> None:
        if not self._released:
            self._released = True
            self._rank.release(self._value)

    def __del__(self) -> None:
        self.release()


class _NoCancelCall:
    def check(self) -> None:
        pass

    def wait_any(self, futures: list[Future]) -> list[Future]:
        done, _ = concurrent.futures.wait(futures, return_when=concurrent.futures.FIRST_COMPLETED)
        return list(done)


class ValidatedPlan:
    """A checked per-request plan ready for execution."""

    def __init__(
        self,
        *,
        ops: tuple[_HostOp | _StageOp, ...],
        engine: EngineSpec,
        tokens: list[int],
        inputs: dict[tuple[int, str], _EngineInput],
        wire_ops: list[dict],
        plan_json: str,
        retention: dict[int, list[tuple[int, int]]],
    ):
        self.ops = ops
        self.engine = engine
        self.tokens = tokens
        self.inputs = inputs
        self.wire_ops = wire_ops
        self.plan_json = plan_json
        self.retention = retention

    def retained_rows(self, op_index: int) -> tuple[int, int] | None:
        """Outer bounds of retained rows for this producer, or None."""
        spans = self.retention.get(op_index)
        return (spans[0][0], spans[-1][1]) if spans else None

    def execute(self, call=None, make_handle=_SimpleHandle) -> tuple[int, list[int], dict, list, str]:
        """Run all host and stage ops in dependency order and build `(part, tokens, inputs, keep, plan_json)`.

        Host outputs are validated against their `out` specs before downstream submission. Stage calls
        submit as soon as their inputs are ready without waiting for GPU completion. On cancellation or
        failure, pending host futures are cancelled and all stage handles created by this request are
        released immediately.
        """
        if call is None:
            call = _NoCancelCall()
        call.check()

        # Pre-compute consumer counts so intermediate host arrays and unused stage handles are freed promptly.
        host_op_ids = {op.id for op in self.ops if isinstance(op, _HostOp)}
        host_consumers: dict[int, int] = {op_id: 0 for op_id in host_op_ids}
        stage_consumers: dict[tuple[int, str], int] = {}
        engine_kept: set[tuple[int, str]] = set()

        for op in self.ops:
            for dep in op.deps:
                if dep in host_consumers:
                    host_consumers[dep] += 1
            if isinstance(op, _StageOp):
                for out_name in op.outputs:
                    stage_consumers[(op.id, out_name)] = 0
                seen_stage_refs: set[tuple[int, str]] = set()
                for arg in op.args.values():
                    if arg.kind == "stage_ref":
                        key = (arg.value._op_id, arg.value._output_name)
                        if key not in seen_stage_refs:
                            seen_stage_refs.add(key)
                            stage_consumers[key] += 1

        for inp in self.inputs.values():
            if inp.kind == "host_ref":
                host_consumers[inp.value._op_id] += 1
            elif inp.kind == "placements":
                for p in inp.value:
                    engine_kept.add((p.ref._op_id, p.ref._output_name))

        done_ops: set[int] = set()
        host_results: dict[int, Any] = {}
        stage_handles: dict[int, dict[str, Any]] = {}
        all_handles: list[Any] = []
        pending_hosts: dict[Future, _HostOp] = {}
        waiting: list[_HostOp | _StageOp] = list(self.ops)

        def drop_host_deps(deps: tuple[int, ...]) -> None:
            for dep in deps:
                if dep in host_consumers:
                    host_consumers[dep] -= 1
                    if host_consumers[dep] == 0:
                        host_results.pop(dep, None)

        def submit_ready() -> None:
            progressed = True
            while progressed:
                progressed = False
                still_waiting: list[_HostOp | _StageOp] = []
                for op in waiting:
                    if not all(dep in done_ops for dep in op.deps):
                        still_waiting.append(op)
                        continue
                    call.check()
                    if isinstance(op, _HostOp):
                        args = _resolve_host_value(op.args, host_results)
                        kwargs = _resolve_host_value(op.kwargs, host_results)
                        fut = op.spec.submit(op.spec.name, args, kwargs)
                        pending_hosts[fut] = op
                        drop_host_deps(op.deps)
                    else:
                        arrays = _build_stage_arrays(op, host_results, stage_handles)
                        if len(arrays) == 1:
                            raw = op.spec.front.call(op.spec.part, arrays[0])
                        else:
                            raw = op.spec.front.call_shards(op.spec.part, arrays)
                        handles = _wrap_stage_outputs(op, raw, call, make_handle, all_handles)
                        stage_handles[op.id] = handles
                        done_ops.add(op.id)
                        drop_host_deps(op.deps)
                        seen_stage_refs: set[tuple[int, str]] = set()
                        for arg in op.args.values():
                            if arg.kind == "stage_ref":
                                key = (arg.value._op_id, arg.value._output_name)
                                if key not in seen_stage_refs:
                                    seen_stage_refs.add(key)
                                    stage_consumers[key] -= 1
                                    if stage_consumers[key] == 0 and key not in engine_kept:
                                        stage_handles[key[0]][key[1]].release()
                        for out_name, handle in handles.items():
                            key = (op.id, out_name)
                            if stage_consumers[key] == 0 and key not in engine_kept:
                                handle.release()
                        progressed = True
                waiting[:] = still_waiting

        try:
            submit_ready()
            while pending_hosts:
                finished = call.wait_any(list(pending_hosts))
                for fut in finished:
                    op = pending_hosts.pop(fut)
                    result = fut.result()
                    validated = _validate_host_result(op, result)
                    if host_consumers[op.id] > 0:
                        host_results[op.id] = validated
                    done_ops.add(op.id)
                submit_ready()

            if waiting:
                raise RuntimeError("internal error: unresolved dependencies in execution plan")
            call.check()

            given_inputs: dict[str, Any] = {}
            keep: list[Any] = []
            seen_keep: set[int] = set()
            for (pos, name), inp in self.inputs.items():
                dst, key = (given_inputs.setdefault(name, {}), pos) if len(self.engine.consumers) > 1 else (given_inputs, name)
                if inp.kind == "literal":
                    dst[key] = _host_tensor(name, inp.value, inp.dtype)
                elif inp.kind == "host_ref":
                    arr = _extract_host_ref(inp.value, host_results)
                    dst[key] = _host_tensor(name, arr, inp.dtype)
                elif inp.kind == "placements":
                    rows_wire: list[tuple[int, int, int, int]] = []
                    for p in inp.value:
                        handle = stage_handles[p.ref._op_id][p.ref._output_name].on(p.ref._selected)
                        if id(handle) not in seen_keep:
                            seen_keep.add(id(handle))
                            keep.append(handle)
                        for token, row, length in p.runs:
                            rows_wire.append((handle._value, token, row, length))
                    dst[key] = rows_wire
            host_results.clear()
            return self.engine.part, self.tokens, given_inputs, keep, self.plan_json
        except BaseException:
            for fut in pending_hosts:
                fut.cancel()
            for handle in all_handles:
                handle.release()
            raise


def _extract_host_ref(ref: HostRef, host_results: dict[int, Any]):
    result = host_results[ref._op_id]
    arr = result if ref._key is None else result[ref._key]
    for step in ref._steps:
        if isinstance(step, tuple):
            arr = arr[step[0]:step[1]]
        else:
            arr = arr[step]
    return arr


def _resolve_host_value(obj, host_results: dict[int, Any]):
    if isinstance(obj, HostRef):
        return _extract_host_ref(obj, host_results)
    if isinstance(obj, OpaqueHostRef):
        return host_results[obj._op_id]
    if type(obj) is list:
        return [_resolve_host_value(x, host_results) for x in obj]
    if type(obj) is tuple:
        return tuple(_resolve_host_value(x, host_results) for x in obj)
    if isinstance(obj, tuple) and hasattr(obj, "_fields"):
        vals = [_resolve_host_value(x, host_results) for x in obj]
        if all(a is b for a, b in zip(vals, obj)):
            return obj
        return type(obj)(*vals)
    if type(obj) is dict:
        return {k: _resolve_host_value(v, host_results) for k, v in obj.items()}
    return obj


def _validate_host_array(host_name: str, key: str | None, value, expected_shape: tuple[int, ...], expected_dtype: str):
    where = f"host function {host_name!r}" if key is None else f"host function {host_name!r} output {key!r}"
    if isinstance(value, dict):
        raise ValueError(f"{where}: expected numpy array of {expected_dtype} {list(expected_shape)}, got dict")
    np = _numpy("validate host outputs")
    if not isinstance(value, (np.ndarray, np.generic)):
        raise ValueError(
            f"{where}: expected numpy array of {expected_dtype} {list(expected_shape)}, got {type(value).__name__}"
        )
    a = np.asarray(value)
    want_dtype = _np_dtype_map()[expected_dtype]
    if a.dtype != want_dtype:
        raise ValueError(
            f"{where}: expected dtype {expected_dtype} (numpy {want_dtype.__name__}), got {a.dtype}"
        )
    if tuple(a.shape) != expected_shape:
        raise ValueError(f"{where}: expected shape {list(expected_shape)}, got {list(a.shape)}")
    return a


def _validate_host_result(op: _HostOp, result):
    if op.out_mode == "none":
        return result
    if op.out_mode == "single":
        shape, dtype = op.outputs[None]
        return _validate_host_array(op.spec.name, None, result, shape, dtype)
    if not isinstance(result, dict):
        raise ValueError(f"host function {op.spec.name!r}: expected dict of arrays, got {type(result).__name__}")
    expected_keys = {k for k in op.outputs if k is not None}
    actual_keys = set(result.keys())
    if missing := sorted(expected_keys - actual_keys):
        raise ValueError(f"host function {op.spec.name!r}: missing declared output(s) {missing}")
    if extra := sorted(actual_keys - expected_keys):
        raise ValueError(f"host function {op.spec.name!r}: unexpected output(s) {extra}")
    return {
        key: _validate_host_array(op.spec.name, key, result[key], shape, dtype)
        for key, (shape, dtype) in op.outputs.items()
        if key is not None
    }


def _build_stage_arrays(op: _StageOp, host_results: dict[int, Any], stage_handles: dict[int, dict[str, Any]]) -> dict:
    shards = [{} for _ in range(len(op.spec.consumers) or 1)]
    for (pos, name), arg in op.args.items():
        arrays = shards[pos]
        if arg.kind == "literal":
            arrays[name] = _host_tensor(name, arg.value, arg.dtype)
        elif arg.kind == "host_ref":
            arr = _extract_host_ref(arg.value, host_results)
            arrays[name] = _host_tensor(name, arr, arg.dtype)
        elif arg.kind == "stage_ref":
            ref: StageRef = arg.value
            handle = stage_handles[ref._op_id][ref._output_name].on(ref._selected)
            arrays[name] = (handle._value, ref._start, len(ref))
    return shards


class _Outputs:
    def __init__(self, shards):
        self.shards = shards
        self.shape, self.dtype = shards[0].shape, shards[0].dtype

    def on(self, rank):
        return self.shards[rank]

    def release(self):
        for handle in self.shards:
            handle.release()


def _wrap_stage_outputs(
    op: _StageOp,
    raw_outputs,
    call,
    make_handle,
    all_handles: list[Any],
) -> dict[str, Any]:
    handles: dict[str, Any] = {}
    for out_name, value_id, shape, dtype in raw_outputs:
        ids = value_id if isinstance(value_id, list) else [value_id]
        shards = [make_handle(op.spec.front, call, v, shape, dtype) for v in ids]
        all_handles.extend(shards)
        handles[out_name] = _Outputs(shards)
    if set(handles) != set(op.outputs):
        raise RuntimeError(
            f"stage {op.spec.name!r}: runtime outputs {sorted(handles)} differ from planned {sorted(op.outputs)}"
        )
    for out_name, (want_shape, want_dtype) in op.outputs.items():
        h = handles[out_name]
        if tuple(h.shape) != want_shape or h.dtype != want_dtype:
            raise RuntimeError(
                f"stage {op.spec.name!r} output {out_name!r}: runtime returned {h.dtype} {list(h.shape)}, "
                f"planned {want_dtype} {list(want_shape)}"
            )
    return handles
