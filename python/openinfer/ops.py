"""Ops: kernels the model author writes, one source file each.

An op is declared where it is written, and nowhere else:

    // layer_norm.cu
    OI_OP("T x[N, H], T weight[H], T bias[H] -> T y[N, H]")
    OI_ATTRS { float eps; };

    # model.py
    layer_norm = oi.op("kernel/layer_norm.cu")
    y = layer_norm(x, w, b, eps=1e-6)

The declaration is read from the source text, so a model can be traced where nothing can be compiled.
It is checked at every call, on symbolic shapes: what is wrong is said with the names in it, before
anything runs, and the kernel has no need to check it again.

What `OI_OP` says, inputs before the arrow and outputs after it, each `type name[dimensions]`:

- A type is a dtype (`bf16`, `i32`), or a capital letter for one the op leaves open: the same in every
  place it stands. One that only outputs have is chosen when the op is made: `oi.op(path, U=oi.f32)`.
- A name in brackets is a length: the same in every place it stands. Numbers must match. `...` is any
  number of dimensions, the same ones everywhere. Elsewhere lengths can be computed, also from integer
  attributes: `y[N, H / 2]` (which must come out even), `offsets[B + 1]`, `top[B, top_n]`; `//` rounds down.
- `cache`: a part of the model's cache (`oi.CachePart`), with the shape of one unit; the kernel gets
  all units, `[units, ...]`. As an output it is written, and passed as `out=[...]`.
- `strided`: an input that may be a slice, with gaps between its rows (`stride[0]` says how far apart they
  are). Without it, inputs are contiguous, as outputs always are.
- `y[...] over x`: the kernel can write this output over that input: it computes the right result whether
  or not the two are the same memory. The planner then shares it when x is not needed afterwards.

After it, more strings: `"link cublasLt"` for a library to link with, and `"comm"` for an op that
communicates: calls take `comm=group`, and the kernel gets that group's communicator.

`OI_ATTRS` is the struct of what a call gives by name besides tensors; the kernel gets a pointer to it.
Its fields are int32_t, int64_t, uint32_t, float, double and bool, or arrays of them.
"""

from __future__ import annotations

import os
import re
import sys
from typing import NamedTuple

from . import dim as _dim
from . import types as _t
from .cache import CachePart
from .comm import CommGroup

_DTYPES = {t.name: t for t in _t.DTYPES}
_ATTR_TYPES = {"int32_t": _t.i32, "int": _t.i32, "int64_t": _t.i64, "uint32_t": _t.u32, "float": _t.f32, "double": _t.f64,
               "bool": _t.bool_}


class Arg(NamedTuple):
    """An input or output as declared."""

    name: str
    type: str  # a dtype's name, or a letter
    dims: list  # each "..." or an expression: an int, a name, or (operator, left, right)
    text: str  # as it was written
    cache: bool
    strided: bool
    over: str | None


class Signature(NamedTuple):
    inputs: list[Arg]
    outputs: list[Arg]
    attrs: _t.Attrs
    link: list[str]
    comm: bool

    def __str__(self) -> str:
        sides = (", ".join(" ".join(a.text.split()) for a in args) for args in (self.inputs, self.outputs))
        return " -> ".join(sides)


# ---------------------------------------------------------------------------
# reading a declaration


def _without_comments(source: str) -> str:
    keep = re.compile(r'"(?:\\.|[^"\\\n])*"|\'(?:\\.|[^\'\\\n])*\'|//[^\n]*|/\*.*?\*/', re.S)
    return keep.sub(lambda m: m[0] if m[0][0] in "\"'" else " ", source)


_STRING = r'"(?:[^"\\]|\\.)*"'
_OP = re.compile(rf"\bOI_OP\s*\(((?:\s*{_STRING}\s*,?)+)\)")
_ATTRS = re.compile(r"\bOI_ATTRS\s*\{([^{}]*)\}\s*;")


def read_signature(source: str) -> Signature:
    """The declaration in an op's source text. Raises ValueError."""
    text = _without_comments(source)
    found = _OP.findall(text)
    if len(found) != 1 or len(re.findall(r"\bOI_OP\s*\(", text)) != 1:
        raise ValueError('an op\'s source needs one OI_OP("inputs -> outputs"), of string literals, in the file itself')
    # neighbouring literals are one string, as in C
    strings = ["".join(re.findall(r'"((?:[^"\\]|\\.)*)"', part)) for part in re.split(rf",(?=(?:[^\"]|{_STRING})*$)", found[0])]
    declaration, *options = [s for s in strings if s.strip()]
    link, comm = [], False
    for option in options:
        words = option.split()
        if words[0] == "link" and len(words) > 1 and all(re.fullmatch(r"[A-Za-z0-9_+.][A-Za-z0-9_+.-]*", w) for w in words):
            link += words[1:]
        elif words == ["comm"]:
            comm = True
        else:
            raise ValueError(f'unknown option {option!r}: there are "link LIBRARY ..." and "comm"')
    attrs = _read_attrs(text)
    if declaration.count("->") != 1:
        raise ValueError(f"{declaration!r}: expected inputs -> outputs")
    left, right = declaration.split("->")
    inputs, outputs = _read_args(left, attrs), _read_args(right, attrs)
    if not outputs:
        raise ValueError(f"{declaration!r}: an op has at least one output")
    names = [a.name for a in inputs + outputs] + list(attrs.fields)
    if twice := sorted({n for n in names if names.count(n) > 1}):
        raise ValueError(f"{declaration!r}: {twice[0]!r} is declared twice")
    if reserved := sorted({"out", "comm"} & {*(a.name for a in inputs), *attrs.fields}):
        raise ValueError(f"{declaration!r}: {reserved[0]!r} is an argument of every op")
    for a in inputs:
        if a.over is not None:
            raise ValueError(f"{a.text!r}: only outputs are written over something")
    taken = set()
    for a in outputs:
        if a.strided:
            raise ValueError(f"{a.text!r}: outputs are contiguous")
        if a.over is not None:
            if a.cache or a.over not in {i.name for i in inputs} or a.over in taken:
                raise ValueError(f"{a.text!r}: {a.over!r} must be an input that no other output is written over")
            taken.add(a.over)
    # what an output is computed from must be known from the inputs
    known = {n for a in inputs for d in a.dims if d != "..." for n in _names(d)} | set(attrs.fields)
    for a in outputs:
        if not a.cache and (unknown := sorted({n for d in a.dims if d != "..." for n in _names(d)} - known)):
            raise ValueError(f"{a.text!r}: no input says what {unknown[0]} is")
        if "..." in a.dims and not a.cache and not any("..." in i.dims for i in inputs):
            raise ValueError(f"{a.text!r}: no input has '...'")
    return Signature(inputs, outputs, attrs, link, comm)


def _read_attrs(text: str) -> _t.Attrs:
    bodies = _ATTRS.findall(text)
    if len(bodies) > 1 or len(re.findall(r"\bOI_ATTRS\b", text)) != len(bodies):
        raise ValueError("OI_ATTRS stands once, as `OI_ATTRS { fields };`")
    fields = {}
    for line in "".join(bodies).split(";"):
        if not line.strip():
            continue
        m = re.fullmatch(r"\s*(?:std::)?(\w+)\s+(\w+(?:\s*\[\s*\d+\s*\])?(?:\s*,\s*\w+(?:\s*\[\s*\d+\s*\])?)*)\s*", line)
        if m is None or m[1] not in _ATTR_TYPES:
            raise ValueError(f"OI_ATTRS: cannot read {line.strip()!r}: fields are {', '.join(_ATTR_TYPES)} or arrays of them, "
                             "without initial values")
        for name, length in re.findall(r"(\w+)(?:\s*\[\s*(\d+)\s*\])?", m[2]):
            if name in fields:
                raise ValueError(f"OI_ATTRS: {name!r} is declared twice")
            fields[name] = _t.array(_ATTR_TYPES[m[1]], int(length)) if length else _ATTR_TYPES[m[1]]
    return _t.Attrs(**fields)


def _read_args(text: str, attrs: _t.Attrs) -> list[Arg]:
    args = []
    # commas inside brackets belong to dimensions
    for part in re.split(r",(?![^\[]*\])", text):
        part = part.strip()
        if not part:
            if text.strip():
                raise ValueError(f"{text.strip()!r}: an argument is missing between commas")
            continue
        m = re.fullmatch(r"((?:(?:cache|strided)\s+)*)(\w+)\s+(\w+)\s*\[(.*)\](?:\s+over\s+(\w+))?", part)
        if m is None:
            raise ValueError(f"{part!r}: expected `type name[dimensions]`")
        marks = m[1].split()
        if m[2] not in _DTYPES and not re.fullmatch(r"[A-Z]", m[2]):
            raise ValueError(f"{part!r}: {m[2]!r} is neither a dtype ({', '.join(_DTYPES)}) nor a capital letter")
        dims = [_read_dim(d, part) for d in m[4].split(",")] if m[4].strip() else []
        if dims.count("...") > 1:
            raise ValueError(f"{part!r}: '...' stands once")
        for d in dims:
            for n in _names(d) if d != "..." else ():
                if n in attrs.fields and attrs.fields[n] not in (_t.i32, _t.i64, _t.u32):
                    raise ValueError(f"{part!r}: attribute {n!r} is no integer")
        args.append(Arg(m[3], m[2], dims, part, "cache" in marks, "strided" in marks, m[5]))
    return args


def _read_dim(text: str, where: str):
    """An expression: `+ -` bind less than `* / //`, from left to right."""
    text = text.strip()
    if text == "...":
        return text
    tokens = re.findall(r"\s*(\d+|[A-Za-z_]\w*|//|[-+*/()])", text)
    if "".join(tokens) != re.sub(r"\s", "", text) or not tokens:
        raise ValueError(f"{where!r}: cannot read the dimension {text!r}")
    at = 0

    def take(kinds):
        nonlocal at
        if at < len(tokens) and tokens[at] in kinds:
            at += 1
            return tokens[at - 1]

    def atom():
        nonlocal at
        if take("("):
            inside = terms(("+", "-"))
            if not take(")"):
                raise ValueError(f"{where!r}: a bracket is not closed in {text!r}")
            return inside
        if at >= len(tokens) or not re.match(r"\w", tokens[at]):
            raise ValueError(f"{where!r}: cannot read the dimension {text!r}")
        at += 1
        return int(tokens[at - 1]) if tokens[at - 1].isdigit() else tokens[at - 1]

    def terms(kinds):
        inner = (lambda: terms(("*", "/", "//"))) if kinds == ("+", "-") else atom
        left = inner()
        while op := take(kinds):
            left = (op, left, inner())
        return left

    out = terms(("+", "-"))
    if at != len(tokens):
        raise ValueError(f"{where!r}: cannot read the dimension {text!r}")
    return out


def _names(e) -> set[str]:
    if isinstance(e, tuple):
        return _names(e[1]) | _names(e[2])
    return {e} if isinstance(e, str) else set()


# ---------------------------------------------------------------------------
# calling an op


class _Unknown(Exception):
    pass


def _value(e, lengths: dict):
    if isinstance(e, int):
        return e
    if isinstance(e, str):
        if e not in lengths:
            raise _Unknown(e)
        return lengths[e]
    op, a, b = e[0], _value(e[1], lengths), _value(e[2], lengths)
    if op in ("/", "//"):
        if isinstance(b, int) and b == 0:
            raise ValueError(f"{a} is divided by 0")
        if op == "/" and not _dim.same(a // b * b, a):
            raise ValueError(f"{a} / {b} does not come out even")
        return a // b
    return a + b if op == "+" else a - b if op == "-" else a * b


def _solve(e, length):
    """`(name, value)` if `e` is a name plus or minus a number, or times one, and `length` tells the name."""
    if not isinstance(e, tuple) or not isinstance(e[1], str) and not isinstance(e[2], str):
        return None
    op, a, b = e
    if op in "+*" and isinstance(a, int):
        a, b = b, a
    if not isinstance(a, str) or not isinstance(b, int):
        return None
    if isinstance(length, int):
        value = {"+": length - b, "-": length + b, "*": length // b if b and length % b == 0 else None}.get(op)
        return None if value is None else (a, value)
    if isinstance(length, _dim.Dim) and length._op == op and _dim.same(length._args[1], b):
        return a, length._args[0]
    return None


class Op:
    """An op of the model's own (`oi.op`). Call it on tensors inside `oi.trace`: inputs in the order they are
    declared in, or by name; attributes by name; cache parts to write as `out=[...]`; `comm=` the group of
    an op that communicates. Returns its outputs, but for the cache parts."""

    def __init__(self, source: str, signature: Signature, types: dict[str, _t.ScalarType], name: str):
        self.source = source
        self.signature = signature
        self.types = types
        self.name = name

    def decl_json(self, types: dict[str, _t.ScalarType]) -> dict:
        """What the graph says of the op, with its open types settled."""
        s = self.signature
        dtype = lambda a: types[a.type].name if a.type in types else a.type  # noqa: E731
        inputs = [a.name for a in s.inputs]
        # a type that stands for the same as the one before it adds nothing to the name
        given = [types[t].name for t in dict.fromkeys(a.type for a in s.inputs + s.outputs) if t in types]
        suffix = [t for i, t in enumerate(given) if i == 0 or t != given[i - 1]]
        return {
            "name": "_".join([self.name, *suffix]),
            "source": self.source,
            "inputs": [dtype(a) for a in s.inputs],
            "outputs": [dtype(a) for a in s.outputs],
            "attrs": s.attrs.to_json(),
            "inplace": [[o, inputs.index(a.over)] for o, a in enumerate(s.outputs) if a.over is not None],
            "link": list(s.link),
            "comm": s.comm,
            "declared": str(s),
        }

    def __call__(self, *inputs, out=None, comm: CommGroup | None = None, **given):
        from .graph import _current

        b, s = _current(), self.signature
        if b is None:
            raise RuntimeError(f"op {self.name!r} called outside oi.trace")
        names = [a.name for a in s.inputs]
        by_name = {n: given.pop(n) for n in names if n in given}
        if len(inputs) + len(by_name) != len(names) or set(names[: len(inputs)]) & set(by_name):
            raise TypeError(f"op {self.name!r} takes the inputs {', '.join(names) or 'none'}, got {len(inputs)} in order"
                            + (f" and {', '.join(by_name)}" if by_name else ""))
        values = dict(zip(names, inputs)) | by_name
        for a in s.inputs:
            if a.cache != isinstance(values[a.name], CachePart):
                raise TypeError(f"op {self.name!r}: {a.name} is declared `{a.text}`, got {values[a.name]!r}: "
                                + ("it must be a cache part" if a.cache else "a cache part needs `cache` before its type"))
        tensors = [b.tensor_of(values[a.name], f"op {self.name!r}: {a.name}") for a in s.inputs]
        if s.comm:
            if not isinstance(comm, CommGroup):
                raise TypeError(f"op {self.name!r} communicates: it needs comm=, an oi.CommGroup, got {comm!r}")
            if comm.size == 1:
                raise ValueError(
                    f"op {self.name!r}: comm group {comm.name!r} has size 1; skip the call when {comm.name}.size == 1")
        elif comm is not None:
            raise TypeError(f"op {self.name!r} does not take comm=: its OI_OP does not say \"comm\"")
        attrs = s.attrs.check(self.name, given)

        written = list(out) if isinstance(out, (list, tuple)) else ([] if out is None else [out])
        caches = [a for a in s.outputs if a.cache]
        if len(written) != len(caches):
            raise TypeError(f"op {self.name!r} writes the cache parts {', '.join(a.name for a in caches) or 'none'} "
                            f"(out=[...]), got {len(written)}")
        parts = {}
        for a, part in zip(caches, written):
            if not isinstance(part, CachePart):
                raise TypeError(f"op {self.name!r}: {a.name}: expected a cache part, got {part!r}")
            parts[a.name] = b.tensor_of(part, f"op {self.name!r}: {a.name}")
            if parts[a.name] in tensors:
                raise ValueError(f"op {self.name!r}: {part!r} is both an input and out; out may also be read")

        call = _Call(self, attrs)
        for a, t in [*zip(s.inputs, tensors), *((a, parts[a.name]) for a in caches)]:
            call.take(a, t)
        call.check()
        fresh = {a.name: b.new_tensor("activation", call.shape(a), call.dtype(a)) for a in s.outputs if not a.cache}
        outputs = [(parts if a.cache else fresh)[a.name] for a in s.outputs]
        b.add_node(self.decl_json(call.types), tensors, outputs, attrs, comm)
        made = list(fresh.values())
        return None if not made else made[0] if len(made) == 1 else tuple(made)

    def __repr__(self) -> str:
        return f"<op {self.name} from {self.source}>"


class _Call:
    """What the letters of a declaration stand for in one call."""

    def __init__(self, op: Op, attrs: dict):
        self.op = op
        self.types = dict(op.types)
        self.lengths = {k: v for k, v in attrs.items() if isinstance(v, int) and not isinstance(v, bool)}
        self.said = {k: k for k in self.lengths}  # which argument a length is from
        self.ellipsis: list  # bound by the first input with `...`
        self.later: list = []

    def fail(self, a: Arg, t, why: str):
        shape = ", ".join(map(str, t.shape))
        raise TypeError(f"op {self.op.name!r}: {a.name} is declared `{a.text}`, got {t.dtype.name} [{shape}]: {why}")

    def take(self, a: Arg, t) -> None:
        want = _DTYPES.get(a.type) or self.types.setdefault(a.type, t.dtype)
        if t.dtype is not want:
            self.fail(a, t, f"{a.type} is {want.name}" if a.type not in _DTYPES else f"it must be {want.name}")
        shape, dims = list(t.shape), list(a.dims)
        if "..." in dims:
            at, some = dims.index("..."), len(shape) - len(dims) + 1
            if some < 0:
                self.fail(a, t, "it has too few dimensions")
            these = shape[at: at + some]
            if "..." not in self.said:
                self.ellipsis, self.said["..."] = these, a.text
            elif len(self.ellipsis) != some or not all(map(_dim.same, self.ellipsis, these)):
                self.fail(a, t, f"... is [{', '.join(map(str, self.ellipsis))}] in `{self.said['...']}`")
            shape[at: at + some], dims[at: at + 1] = [], []
        if len(shape) != len(dims):
            self.fail(a, t, f"it must have {len(a.dims)} dimension{'s' * (len(a.dims) != 1)}")
        for e, length in zip(dims, shape):
            if isinstance(e, str) and e not in self.lengths:
                self.lengths[e], self.said[e] = length, a.text
            else:
                self.later.append((a, t, e, length))
        if not a.cache and not t.is_contiguous(1 if a.strided else 0):
            self.fail(a, t, "it is a slice with gaps " + ("within its rows" if a.strided else
                            "between its rows, which only a `strided` input can have"))

    def check(self) -> None:
        """Once every length that stands by itself is known: those that are computed, and repeated ones."""
        for a, t, e, length in self.later:
            if (solved := _solve(e, length)) and solved[0] not in self.lengths:
                self.lengths[solved[0]], self.said[solved[0]] = solved[1], a.text
        for a, t, e, length in self.later:
            try:
                want = _value(e, self.lengths)
            except _Unknown:
                continue  # said nowhere else, so there is nothing to compare it with
            except ValueError as why:
                self.fail(a, t, str(why))
            if not _dim.same(want, length):
                because = ", ".join(f"{n} is {self.lengths[n]} (`{self.said[n]}`)" for n in sorted(_names(e)))
                self.fail(a, t, f"it needs {want} where it has {length}" + (f", as {because}" if because else ""))

    def dtype(self, a: Arg) -> _t.ScalarType:
        return _DTYPES.get(a.type) or self.types[a.type]

    def shape(self, a: Arg) -> list:
        out = []
        for e in a.dims:
            if e == "...":
                out += self.ellipsis
                continue
            try:
                out.append(_value(e, self.lengths))
            except _Unknown as n:
                raise TypeError(f"op {self.op.name!r}: cannot tell {n} of `{a.text}` from the inputs") from None
            except ValueError as why:
                raise TypeError(f"op {self.op.name!r}: `{a.text}`: {why}") from None
        return _dim.check_shape(out, f"op {self.op.name!r}: {a.name}")


def op(source: str | os.PathLike, **types: _t.ScalarType) -> Op:
    """The op in the source file `source`, which the framework compiles with nvcc. A relative path is taken
    relative to the file that calls this (the current directory if there is none).

    The file says what the op takes and returns; see `help(openinfer.ops)` for how. `types` settles the types it
    leaves open (`U=oi.f32`): only needed for one that no input has.
    """
    return load(source, types, sys._getframe(1))


def load(source: str | os.PathLike, types: dict, caller, name: str | None = None) -> Op:
    path = resolve_source(os.fspath(source), caller)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"op source {path} does not exist")
    with open(path, encoding="utf-8") as f:
        text = f.read()
    try:
        signature = read_signature(text)
    except ValueError as e:
        raise ValueError(f"{path}: {e}") from None
    if name is None:
        name = os.path.splitext(os.path.basename(path))[0]
        if name.startswith("oi."):
            raise ValueError(f"{path}: names starting with 'oi.' are the framework's")
    open_types = {a.type for a in signature.inputs + signature.outputs} - set(_DTYPES)
    if unknown := sorted(set(types) - open_types):
        raise TypeError(f"{path}: the op has no open type {unknown[0]!r} (it has {sorted(open_types) or 'none'})")
    types = {k: _t.check_dtype(t, f"{path}: {k}") for k, t in types.items()}
    if missing := sorted(open_types - set(types) - {a.type for a in signature.inputs}):
        raise TypeError(f"{path}: no input says what {missing[0]} is: oi.op(..., {missing[0]}=oi.bf16) for one")
    return Op(path, signature, types, name)


_REMOVED_KERNELS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels") + os.sep


def check_sources(graph: dict) -> None:
    """For a graph that was saved: that its ops still take and return what they did when it was traced. The
    kernels rely on it. What is inside them may have changed."""
    for op in graph["ops"]:
        source = op["source"]
        norm = source.replace("\\", "/")
        if os.path.abspath(source).startswith(_REMOVED_KERNELS) or (
            "/openinfer/kernels/" in norm and not os.path.isfile(source)
        ):
            raise ValueError(
                f"{source}: built-in communication kernels were removed from openinfer; "
                "migrate to oi.op(...) / oi.Transfer(...) and trace the model again"
            )
        if (declared := op.get("declared")) is None:
            continue
        with open(source, encoding="utf-8") as f:
            now = read_signature(f.read())
        if str(now) != declared or now.attrs.to_json() != op["attrs"]:
            raise ValueError(f"{source}: its declaration was changed after the model was saved: trace and save "
                             f"it again (it was `{declared}`, and is `{now}`)")


def resolve_source(path: str, caller) -> str:
    path = os.path.expanduser(path)
    if not os.path.isabs(path):
        caller_file = caller.f_globals.get("__file__")
        if caller_file:
            path = os.path.join(os.path.dirname(os.path.abspath(caller_file)), path)
    return os.path.abspath(path)
