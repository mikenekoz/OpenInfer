"""Symbolic dimensions over the framework's step symbols.

`T` (tokens this step), `B` (sequences this step) and `P` (vision patches this step) are
defined by the framework; the executor binds them every step. A dimension is an int, a symbol,
or `+ - * //` of those. Exported as text the Rust side parses (`openinfer_api::graph::Expr`).
"""

from __future__ import annotations

import operator

_OPS = {"+": operator.add, "-": operator.sub, "*": operator.mul, "//": operator.floordiv}

# bindings used to compare symbolic dimensions by value
_SAMPLES = ({"T": 1, "B": 1, "P": 1}, {"T": 7, "B": 3, "P": 5}, {"T": 64, "B": 9, "P": 256}, {"T": 1000, "B": 31, "P": 17})


class Dim:
    """A symbolic dimension. Build with `oi.T`, `oi.B`, `oi.P` and arithmetic."""

    __slots__ = ("_op", "_args")

    def __init__(self, op: str, args: tuple):
        self._op = op  # "sym" or one of _OPS
        self._args = args

    def _bin(self, op: str, a, b) -> DimLike:
        a, b = _check(a), _check(b)
        if isinstance(a, int) and isinstance(b, int):
            if op == "//" and b == 0:
                raise ZeroDivisionError("dimension division by zero")
            return _OPS[op](a, b)
        # identities, keeping exported expressions short
        if op == "+" and b == 0 or op == "-" and b == 0 or op in ("*", "//") and b == 1:
            return a
        if op == "+" and a == 0 or op == "*" and a == 1:
            return b
        if op == "*" and (a == 0 or b == 0) or op == "//" and a == 0:
            return 0
        # x + (-c) is x - c, x - (-c) is x + c
        if op in ("+", "-") and isinstance(b, int) and b < 0:
            return self._bin("-" if op == "+" else "+", a, -b)
        return Dim(op, (a, b))

    def __add__(self, o): return self._bin("+", self, o)
    def __radd__(self, o): return self._bin("+", o, self)
    def __sub__(self, o): return self._bin("-", self, o)
    def __rsub__(self, o): return self._bin("-", o, self)
    def __mul__(self, o): return self._bin("*", self, o)
    def __rmul__(self, o): return self._bin("*", o, self)
    def __floordiv__(self, o): return self._bin("//", self, o)
    def __rfloordiv__(self, o): return self._bin("//", o, self)

    def __bool__(self):
        raise TypeError("a symbolic dimension has no truth value; its value is known only at run time")

    def eval(self, bindings: dict[str, int]) -> int:
        if self._op == "sym":
            name = self._args[0]
            if name not in bindings:
                raise KeyError(f"symbol {name} is not bound")
            return bindings[name]
        a, b = (evaluate(x, bindings) for x in self._args)
        return _OPS[self._op](a, b)

    def symbols(self) -> set[str]:
        if self._op == "sym":
            return {self._args[0]}
        return set().union(*(x.symbols() for x in self._args if isinstance(x, Dim)))

    def __str__(self) -> str:
        if self._op == "sym":
            return self._args[0]
        a, b = (_int_text(x) if isinstance(x, int) else str(x) for x in self._args)
        return f"({a}{self._op}{b})"

    def __repr__(self) -> str:
        return f"Dim({self})"


DimLike = "int | Dim"

T = Dim("sym", ("T",))
B = Dim("sym", ("B",))
P = Dim("sym", ("P",))


def _int_text(v: int) -> str:
    # the expression grammar has no unary minus
    return f"(0-{-v})" if v < 0 else str(v)


def _check(d) -> int | Dim:
    if isinstance(d, bool) or not isinstance(d, (int, Dim)):
        raise TypeError(f"a dimension must be an int or built from oi.T, oi.B, oi.P; got {d!r}")
    return d


def evaluate(d, bindings: dict[str, int]) -> int:
    return d.eval(bindings) if isinstance(d, Dim) else d


def to_json(d) -> int | str:
    return d if isinstance(_check(d), int) else str(d)


def same(a, b) -> bool:
    """Whether two dimensions are equal for every binding (checked on sample bindings)."""
    if isinstance(a, int) and isinstance(b, int):
        return a == b
    return all(evaluate(a, s) == evaluate(b, s) for s in _SAMPLES)


def numel(shape) -> int | Dim:
    n: int | Dim = 1
    for d in shape:
        n = n * d
    return n


def contiguous_strides(shape) -> list:
    strides, acc = [], 1
    for d in reversed(shape):
        strides.append(acc)
        acc = acc * d
    return strides[::-1]


def check_shape(shape, what: str) -> list:
    if not isinstance(shape, (list, tuple)):
        raise TypeError(f"{what}: a shape must be a list of dimensions, got {shape!r}")
    out = []
    for d in shape:
        try:
            d = _check(d)
        except TypeError as e:
            raise TypeError(f"{what}: {e}") from None
        if isinstance(d, int) and d < 0:
            raise ValueError(f"{what}: negative dimension {d}")
        out.append(d)
    if len(out) > 8:
        raise ValueError(f"{what}: {len(out)} dimensions, at most 8 are supported")
    return out
