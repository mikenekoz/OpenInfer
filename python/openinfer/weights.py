"""Weight recipes: where each graph weight comes from in the checkpoint.

    g = oi.src(f"{hf}.mlp.gate_proj.weight").slice(0, lo, hi)
    u = oi.src(f"{hf}.mlp.up_proj.weight").slice(0, lo, hi)
    self.gate_up = oi.Parameter([2 * (hi - lo), 2560], oi.bf16, source=oi.concat([g, u], dim=0))

A parameter without `source` is the checkpoint tensor of its own name. Only structural
operations and casts: `slice`, `concat`, `reshape`, `permute`, `cast` (no arithmetic; a kernel
applies things like `1 + w`). `oi.weight_manifest(*graphs)` compiles the recipes of every weight
the graphs use into one manifest (format: `openinfer_api::weights`), checked by the Rust side.
"""

from __future__ import annotations

import json

from .types import ScalarType, check_dtype

WEIGHT_MANIFEST_VERSION = 1


class WeightExpr:
    """A recipe value: a checkpoint tensor and the operations applied to it."""

    __slots__ = ("op", "args", "inputs")

    def __init__(self, op: str, args: dict, inputs: tuple["WeightExpr", ...] = ()):
        self.op = op
        self.args = args
        self.inputs = inputs

    def slice(self, dim: int, start: int, end: int) -> "WeightExpr":
        return WeightExpr("slice", {"axis": _nat(dim, "dim"), "start": _nat(start, "start"), "end": _nat(end, "end")},
                          (self,))

    def reshape(self, shape) -> "WeightExpr":
        return WeightExpr("reshape", {"shape": [_nat(d, "shape") for d in shape]}, (self,))

    def permute(self, axes) -> "WeightExpr":
        return WeightExpr("permute", {"axes": [_nat(a, "axes") for a in axes]}, (self,))

    def transpose(self) -> "WeightExpr":
        """A 2-D transpose."""
        return self.permute([1, 0])

    def cast(self, dtype: ScalarType) -> "WeightExpr":
        return WeightExpr("cast", {"to": check_dtype(dtype, "cast").name}, (self,))

    def key(self) -> tuple:
        """Structural identity: equal recipes share one manifest op."""
        return (self.op, json.dumps(self.args, sort_keys=True), tuple(i.key() for i in self.inputs))

    def __repr__(self) -> str:
        if self.op == "source":
            return f"oi.src({self.args['key']!r})"
        inner = ", ".join(repr(i) for i in self.inputs)
        return f"{self.op}({inner}, {self.args})"


def src(key: str) -> WeightExpr:
    """The checkpoint tensor named `key`."""
    if not isinstance(key, str) or not key:
        raise TypeError("oi.src takes a checkpoint tensor name")
    return WeightExpr("source", {"key": key})


def concat(xs, dim: int = 0) -> WeightExpr:
    xs = list(xs)
    if not xs or not all(isinstance(x, WeightExpr) for x in xs):
        raise TypeError("oi.concat takes a non-empty list of weight expressions")
    return WeightExpr("concat", {"axis": _nat(dim, "dim")}, tuple(xs))


def _nat(v, what: str) -> int:
    if not isinstance(v, int) or isinstance(v, bool) or v < 0:
        raise ValueError(f"{what} must be a non-negative int, got {v!r}")
    return v


class WeightManifest:
    """The recipes of a set of weights, as JSON for the Rust side."""

    def __init__(self, data: dict):
        self.data = data

    def to_json(self, indent: int | None = None) -> str:
        return json.dumps(self.data, indent=indent)

    def validate(self) -> None:
        """Raise ValueError if the Rust side rejects the manifest's structure."""
        from . import _core

        _core.validate_weight_manifest(self.to_json())

    def check(self, checkpoint: str) -> dict[str, int]:
        """Check every recipe against a checkpoint's tensors (names, shapes, dtypes, slice
        bounds, ...) without reading tensor data. Returns the unused checkpoint tensors counted by
        name prefix. Raises ValueError on the first problem."""
        from . import _core

        return dict(_core.check_weight_manifest(self.to_json(), str(checkpoint)))

    def __repr__(self) -> str:
        return f"<WeightManifest: {len(self.data['targets'])} weights, {len(self.data['ops'])} ops>"


def compile_manifest(params: dict) -> WeightManifest:
    """`params`: weight name -> Parameter. Equal sub-recipes share one op."""
    ops: list[dict] = []
    memo: dict[tuple, list[int]] = {}

    def emit(e: WeightExpr) -> list[int]:
        k = e.key()
        if k in memo:
            return memo[k]
        refs = [emit(i) for i in e.inputs]
        op = {"op": e.op, **e.args}
        if e.op == "concat":
            op["xs"] = refs
        elif refs:
            op["x"] = refs[0]
        ops.append(op)
        memo[k] = [len(ops) - 1, 0]
        return memo[k]

    targets = []
    for name in sorted(params):
        p = params[name]
        expr = p.source if p.source is not None else src(name)
        targets.append({"name": name, "shape": list(p.shape), "dtype": p.dtype.name, "value": emit(expr)})
    return WeightManifest({"version": WEIGHT_MANIFEST_VERSION, "ops": ops, "targets": targets})


def weight_manifest(*graphs) -> WeightManifest:
    """One manifest for every weight the graphs (or entries) use. A weight shared by several
    graphs must be the same Parameter in each."""
    params: dict = {}
    for g in graphs:
        source = g.graph if hasattr(g, "graph") else g
        for name, p in source.params.items():
            if params.setdefault(name, p) is not p:
                raise ValueError(f"weight {name!r} is a different Parameter in two graphs; share one object")
    return compile_manifest(params)
