"""Model definition and tracing.

A model is a tree of `Module`s holding `Parameter`s. `trace` runs its `forward` on symbolic
tensors; every op call becomes a node, and the result is a `Graph` exported as JSON
(format: `openinfer_api::graph`). Nothing runs on a device here.
"""

from __future__ import annotations

import json
import operator
import os
import re
import sys
import threading
from typing import Callable

from . import dim as _dim
from .cache import CacheEntry, CacheGroup, CachePart, CacheSpec
from .comm import CommGroup, find_library
from .types import Attrs, ScalarType, bool_, check_dtype, f32, i8, i32, i64, u8
from .weights import WeightExpr, WeightManifest, weight_manifest

GRAPH_VERSION = 2

_state = threading.local()


def _current() -> "_Builder | None":
    return getattr(_state, "builder", None)


# ---------------------------------------------------------------------------
# ops


class Op:
    """A kernel op declared by the model author. Call it on tensors inside `trace`."""

    def __init__(self, name, source, inputs, outputs, attrs, shape, inplace, writes=(), link=(), comm=False):
        self.name = name
        self.link = list(link)
        self.comm = bool(comm)
        self.inplace = inplace
        self.writes = list(writes)
        self.source = source
        self.inputs = inputs
        self.outputs = outputs
        self.attrs = attrs
        self.shape = shape

    def decl_json(self) -> dict:
        return {
            "name": self.name,
            "source": self.source,
            "inputs": [t.name for t in self.inputs],
            "outputs": [t.name for t in self.outputs],
            "attrs": self.attrs.to_json(),
            "inplace": [[o, i] for o, i in sorted(self.inplace.items())],
            "link": self.link,
            "comm": self.comm,
        }

    def __call__(self, *inputs, out=None, comm=None, **attrs):
        b = _current()
        if b is None:
            raise RuntimeError(f"op {self.name!r} called outside oi.trace")
        if len(inputs) != len(self.inputs):
            raise TypeError(f"op {self.name!r} takes {len(self.inputs)} inputs, got {len(inputs)}")
        tensors = []
        for i, (x, want) in enumerate(zip(inputs, self.inputs)):
            t = b.tensor_of(x, f"op {self.name!r} input {i}")
            if t.dtype is not want:
                raise TypeError(f"op {self.name!r} input {i} is declared {want.name}, got {t.dtype.name}")
            tensors.append(t)
        if self.comm:
            if not isinstance(comm, CommGroup):
                raise TypeError(f"op {self.name!r} communicates: it needs comm=, an oi.CommGroup, got {comm!r}")
            if comm.size == 1:
                raise ValueError(
                    f"op {self.name!r}: comm group {comm.name!r} has size 1; skip the call when {comm.name}.size == 1"
                )
        elif comm is not None:
            raise TypeError(f"op {self.name!r} does not take comm= (declared with comm=False)")
        values = self.attrs.check(self.name, attrs)

        # outputs written into cache parts, passed as out=[...]
        written = list(out) if isinstance(out, (list, tuple)) else ([] if out is None else [out])
        if len(written) != len(self.writes):
            raise TypeError(f"op {self.name!r} writes {len(self.writes)} cache parts (out=[...]), got {len(written)}")
        cache_outs = {}
        for o, part in zip(self.writes, written):
            if not isinstance(part, CachePart):
                raise TypeError(f"op {self.name!r} out: expected cache parts, got {part!r}")
            t = b.tensor_of(part, f"op {self.name!r} out")
            if t.dtype is not self.outputs[o]:
                raise TypeError(f"op {self.name!r} output {o} is declared {self.outputs[o].name}, got {t.dtype.name}")
            if t in tensors:
                raise ValueError(f"op {self.name!r}: {part!r} is both an input and out; out may also be read")
            cache_outs[o] = t

        new = [i for i in range(len(self.outputs)) if i not in cache_outs]
        if not new:
            shapes = []
        elif self.shape is None:
            if not tensors:
                raise TypeError(f"op {self.name!r} has no inputs, so register_op needs shape=")
            shapes = [tensors[0].shape] * len(new)
        else:
            shape_kw = {**values, "comm": comm} if self.comm else values
            shapes = self.shape(*(t.shape for t in tensors), **shape_kw)
            if not isinstance(shapes, (list, tuple)) or len(shapes) != len(new):
                raise TypeError(
                    f"op {self.name!r}: shape function must return a list of {len(new)} shapes "
                    f"(the outputs that are not cache writes), got {shapes!r}"
                )
        fresh = [
            b.new_tensor("activation", _dim.check_shape(s, f"op {self.name!r} output {i}"), self.outputs[i])
            for i, s in zip(new, shapes)
        ]
        by_index = dict(cache_outs)
        by_index.update(zip(new, fresh))
        b.add_node(self, tensors, [by_index[i] for i in range(len(self.outputs))], values, comm if self.comm else None)
        if not fresh:
            return None
        return fresh[0] if len(fresh) == 1 else tuple(fresh)

    def __repr__(self) -> str:
        return f"<op {self.name} from {self.source}>"


def register_op(
    name: str,
    *,
    source: str | os.PathLike,
    inputs: list[ScalarType],
    outputs: list[ScalarType],
    attrs: Attrs | None = None,
    shape: Callable | None = None,
    inplace: dict[int, int] | None = None,
    writes: list[int] | None = None,
    link: list[str] | None = None,
    comm: bool = False,
) -> Op:
    """Declare an op. This declaration is the only source of truth for the op's signature.

    - `name`: a label for errors and traces; the framework does not check it against the code.
    - `source`: the op's source file (one op per file, implementing openinfer/kernel_abi.h).
      The framework compiles it with nvcc. A relative path is taken relative to the directory
      of the file that calls `register_op` (the cwd when there is no file, e.g. a REPL).
    - `inputs`, `outputs`: dtype of each tensor.
    - `attrs`: layout of the attrs struct the kernel receives.
    - `shape(*input_shapes, **attrs)`: returns the list of output shapes (of the outputs that
      are not cache writes). When omitted every such output has the shape of the first input.
    - `inplace`: `{output: input}`, outputs the kernel can write over an input: it must compute
      the right result whether or not that output is the same memory as that input. The memory
      planner shares their memory when the input is not needed afterwards. Tensors stay
      immutable to the model code either way.
    - `writes`: outputs that are cache parts the op writes (and may read), e.g. KV the step
      appends or a recurrent state it updates. The caller passes them as `out=[part, ...]`;
      they are not returned. Read-only cache parts are ordinary inputs.
    - `link`: libraries the op links against, e.g. `["cublasLt"]` for `-lcublasLt` (found in
      the CUDA toolkit first).
    - `comm`: whether the op communicates across a group (`oi.CommGroup`). Each call takes
      `comm=group` (passed on to `shape=` too), and the kernel receives that group's
      communicator in its context. The op is linked with the device's collective library
      (NCCL on CUDA), which does not go in `link`.
    """
    if not isinstance(name, str) or not name:
        raise TypeError("op name must be a non-empty string")
    if not isinstance(comm, bool):
        raise TypeError(f"op {name!r}: comm must be a bool, got {comm!r}")
    source = _resolve_source(os.fspath(source), sys._getframe(1))
    if not os.path.isfile(source):
        raise FileNotFoundError(f"op {name!r}: source file {source} does not exist")
    ins = [check_dtype(t, f"op {name!r} inputs") for t in inputs]
    outs = [check_dtype(t, f"op {name!r} outputs") for t in outputs]
    if not outs:
        raise ValueError(f"op {name!r} must have at least one output")
    attrs = Attrs() if attrs is None else attrs
    if not isinstance(attrs, Attrs):
        raise TypeError(f"op {name!r}: attrs must be oi.Attrs(...), got {attrs!r}")
    for reserved in ("out", "comm"):
        if reserved in attrs.fields:
            raise ValueError(f"op {name!r}: attr name {reserved!r} is reserved")
    if shape is not None and not callable(shape):
        raise TypeError(f"op {name!r}: shape must be callable")
    inplace = dict(inplace or {})
    for o, i in inplace.items():
        if not (isinstance(o, int) and isinstance(i, int) and 0 <= o < len(outs) and 0 <= i < len(ins)):
            raise ValueError(
                f"op {name!r}: inplace {{{o!r}: {i!r}}} must map an output index to an input index "
                f"({len(outs)} outputs, {len(ins)} inputs)"
            )
    if len(set(inplace.values())) != len(inplace):
        raise ValueError(f"op {name!r}: inplace maps two outputs to the same input")
    writes = list(writes or [])
    if len(set(writes)) != len(writes) or not all(isinstance(o, int) and 0 <= o < len(outs) for o in writes):
        raise ValueError(f"op {name!r}: writes {writes!r} must be distinct output indices ({len(outs)} outputs)")
    if set(writes) & set(inplace):
        raise ValueError(f"op {name!r}: an output cannot be both a cache write and in place")
    link = list(link or [])
    for lib in link:
        if not (isinstance(lib, str) and re.fullmatch(r"[A-Za-z0-9_+.][A-Za-z0-9_+.-]*", lib)):
            raise ValueError(f"op {name!r}: link {lib!r} must be a library name like 'cublasLt'")
    return Op(name, source, ins, outs, attrs, shape, inplace, writes, link, comm)


def _resolve_source(path: str, caller) -> str:
    path = os.path.expanduser(path)
    if not os.path.isabs(path):
        caller_file = caller.f_globals.get("__file__")
        if caller_file:
            path = os.path.join(os.path.dirname(os.path.abspath(caller_file)), path)
    return os.path.abspath(path)


# ---------------------------------------------------------------------------
# tensors


class Tensor:
    """A symbolic tensor in a trace. Views share the memory of their root tensor."""

    __slots__ = ("_builder", "id", "shape", "dtype", "_root", "_offset", "_strides")

    def __init__(self, builder, id, shape, dtype, root=None, offset=0, strides=None):
        self._builder = builder
        self.id = id
        self.shape = list(shape)
        self.dtype = dtype
        self._root = id if root is None else root
        self._offset = offset
        self._strides = _dim.contiguous_strides(shape) if strides is None else list(strides)

    @property
    def ndim(self) -> int:
        return len(self.shape)

    def is_contiguous(self) -> bool:
        """Row-major with no gaps. The stride of a size-1 dimension never matters, so it is not
        compared (a slice of length 1 keeps its parent's stride there)."""
        want = _dim.contiguous_strides(self.shape)
        return all(
            _dim.same(a, b) for d, a, b in zip(self.shape, self._strides, want) if not (isinstance(d, int) and d == 1)
        )

    def view(self, *shape) -> "Tensor":
        """The same elements with another shape. Needs a contiguous tensor."""
        if len(shape) == 1 and isinstance(shape[0], (list, tuple)):
            shape = shape[0]
        shape = _dim.check_shape(shape, "view")
        if not self.is_contiguous():
            raise ValueError("view needs a contiguous tensor; this one is a strided slice")
        if not _dim.same(_dim.numel(shape), _dim.numel(self.shape)):
            raise ValueError(f"cannot view shape {_fmt(self.shape)} as {_fmt(shape)}: element counts differ")
        return self._builder.new_view(self, shape, self._offset, _dim.contiguous_strides(shape))

    def slice(self, dim: int, start, length) -> "Tensor":
        """Elements `start .. start+length` along `dim`. Bounds are checked when shapes are bound."""
        if not -self.ndim <= dim < self.ndim:
            raise IndexError(f"slice dim {dim} out of range for {self.ndim} dimensions")
        dim %= self.ndim
        start, length = _dim.check_shape([start, length], "slice")
        shape = list(self.shape)
        shape[dim] = length
        return self._builder.new_view(self, shape, self._offset + start * self._strides[dim], self._strides)

    def unflatten(self, dim: int, sizes) -> "Tensor":
        """Dimension `dim` split into `sizes` (their product is its length). Works on strided
        tensors too, e.g. a column slice `[T, 2048]` of a `[T, 8192]` tensor as `[T, 16, 128]`."""
        if not -self.ndim <= dim < self.ndim:
            raise IndexError(f"unflatten dim {dim} out of range for {self.ndim} dimensions")
        dim %= self.ndim
        sizes = _dim.check_shape(sizes, "unflatten")
        if not sizes or not _dim.same(_dim.numel(sizes), self.shape[dim]):
            raise ValueError(f"cannot unflatten dim {dim} of {_fmt(self.shape)} into {_fmt(sizes)}")
        inner = [s * self._strides[dim] for s in _dim.contiguous_strides(sizes)]
        shape = self.shape[:dim] + list(sizes) + self.shape[dim + 1:]
        strides = self._strides[:dim] + inner + self._strides[dim + 1:]
        return self._builder.new_view(self, shape, self._offset, strides)

    def __repr__(self) -> str:
        return f"Tensor(id={self.id}, shape={_fmt(self.shape)}, dtype={self.dtype.name})"


def _fmt(shape) -> str:
    return "[" + ", ".join(str(d) for d in shape) + "]"


class Input:
    """A graph input spec for `trace`."""

    def __init__(self, shape, dtype: ScalarType):
        self.shape = _dim.check_shape(shape, "Input")
        self.dtype = check_dtype(dtype, "Input")


class CallOffsets:
    """An input for `trace` of a stage's graph (`oi.Stage`): i32 `[oi.B + 1]`, call `b` of the batch
    has the items `offsets[b] .. offsets[b + 1]`."""


class Parameter:
    """A weight. Its name comes from its attribute path in the module tree unless given;
    `source` says how it is made from checkpoint tensors (`oi.src(...)`; default: the checkpoint
    tensor of its own name)."""

    def __init__(self, shape, dtype: ScalarType, name: str | None = None, source: WeightExpr | None = None):
        self.shape = _dim.check_shape(shape, "Parameter")
        for d in self.shape:
            if not isinstance(d, int):
                raise ValueError("parameter shapes must be concrete ints")
        self.dtype = check_dtype(dtype, "Parameter")
        if name is not None and (not isinstance(name, str) or not name):
            raise ValueError(f"Parameter name must be a non-empty str, got {name!r}")
        self.name = name
        if source is not None and not isinstance(source, WeightExpr):
            raise TypeError(f"Parameter source must be an oi.src(...) expression, got {source!r}")
        self.source = source

    def __repr__(self) -> str:
        return f"Parameter({self.name!r}, {_fmt(self.shape)}, {self.dtype.name})"


# ---------------------------------------------------------------------------
# modules


class Module:
    """Base class of model components. Assign `Parameter`s, `Module`s and `ModuleList`s as
    attributes and implement `forward`."""

    def forward(self, *args, **kwargs):
        raise NotImplementedError(f"{type(self).__name__}.forward")

    def __call__(self, *args, **kwargs):
        b = _current()
        if b is None:
            return self.forward(*args, **kwargs)
        b.scopes.append(b.module_path(self))
        try:
            return self.forward(*args, **kwargs)
        finally:
            b.scopes.pop()

    def named_parameters(self, prefix: str = ""):
        """(name, parameter) for every parameter in the tree, each once, in definition order."""
        seen: set[int] = set()
        yield from _walk(self, prefix, seen, Parameter, ())

    def named_cache_entries(self, prefix: str = ""):
        """(name, entry) for every cache entry in the tree, each once, in definition order. The
        name is the entry's attribute path unless it was given one; entries are not changed, so
        the same layer traced on its own and inside a model gets the right name each time."""
        seen: set[int] = set()
        yield from _walk(self, prefix, seen, CacheEntry, ())


class ModuleList(Module):
    def __init__(self, modules=()):
        self._items = list(modules)
        for m in self._items:
            if not isinstance(m, Module):
                raise TypeError(f"ModuleList holds modules, got {m!r}")

    def __getitem__(self, i):
        return self._items[i]

    def __len__(self):
        return len(self._items)

    def __iter__(self):
        return iter(self._items)

    def append(self, m: Module):
        if not isinstance(m, Module):
            raise TypeError(f"ModuleList holds modules, got {m!r}")
        self._items.append(m)


class _Scope:
    __slots__ = ("_target", "_builder")

    def __init__(self, target: str | Module):
        self._target = target
        self._builder: _Builder | None = None

    def __enter__(self):
        b = _current()
        if b is not None:
            if isinstance(self._target, Module):
                path = b.module_path(self._target)
            else:
                cur = b.scopes[-1]
                path = f"{cur}.{self._target}" if cur else self._target
            b.scopes.append(path)
            self._builder = b

    def __exit__(self, *exc):
        if self._builder is not None:
            self._builder.scopes.pop()
            self._builder = None


def scope(x: str | Module):
    """Push a trace scope: a relative name (`"embed"`) or a `Module` (for methods that do not
    go through `__call__`). Does nothing outside `oi.trace`."""
    if isinstance(x, str):
        if not x or "" in x.split("."):
            raise ValueError(f"scope name {x!r} must be non-empty with no leading, trailing, or empty segments")
    elif not isinstance(x, Module):
        raise TypeError(f"scope expects a str or Module, got {x!r}")
    return _Scope(x)


def _module_tree(root: Module) -> tuple[dict[int, set[str]], set[str], set[str]]:
    """Index every Module under `root`: `id -> {paths}`, container paths, and ModuleList paths.
    A container is the root or any module whose subtree contains a `ModuleList`."""
    paths: dict[int, set[str]] = {}
    containers: set[str] = {""}
    module_lists: set[str] = set()

    def visit(m: Module, path: str, on_path: set[int]) -> bool:
        if id(m) in on_path:
            return False
        paths.setdefault(id(m), set()).add(path)
        is_list = isinstance(m, ModuleList)
        if is_list:
            module_lists.add(path)
        has_list = is_list
        next_on_path = on_path | {id(m)}
        items = enumerate(m._items) if is_list else vars(m).items()
        for key, v in items:
            if isinstance(v, Module):
                child = f"{path}.{key}" if path else str(key)
                if visit(v, child, next_on_path):
                    has_list = True
        if has_list:
            containers.add(path)
        return has_list

    visit(root, "", set())
    return paths, containers, module_lists


def _param_names(root: Module) -> dict[int, str]:
    """`id(parameter) -> name` for every parameter under `root`: its given name, else its one
    attribute path. A parameter reachable by several paths needs a given name, and two
    parameters cannot have the same name."""
    paths: dict[int, set[str]] = {}
    objs: dict[int, Parameter] = {}

    def visit(m: Module, prefix: str, on_path: set[int]):
        if id(m) in on_path:
            return
        items = enumerate(m._items) if isinstance(m, ModuleList) else vars(m).items()
        for key, v in items:
            name = f"{prefix}{key}"
            if isinstance(v, Parameter):
                paths.setdefault(id(v), set()).add(name)
                objs[id(v)] = v
            elif isinstance(v, Module):
                visit(v, name + ".", on_path | {id(m)})

    visit(root, "", set())
    names: dict[int, str] = {}
    owner: dict[str, Parameter] = {}
    for i, ps in paths.items():
        p = objs[i]
        if p.name is None and len(ps) > 1:
            raise ValueError(f"parameter at {sorted(ps)} has several paths; give it a name=")
        name = p.name or next(iter(ps))
        if owner.setdefault(name, p) is not p:
            raise ValueError(f"two different parameters are named {name!r}")
        names[i] = name
    return names


def _walk(module: Module, prefix: str, seen: set[int], kind, path: tuple[int, ...]):
    if id(module) in path:  # a back-reference (a child holding its parent): already walked
        return
    path = (*path, id(module))
    items = enumerate(module._items) if isinstance(module, ModuleList) else vars(module).items()
    for key, v in items:
        name = f"{prefix}{key}"
        if isinstance(v, kind):
            if id(v) not in seen:
                seen.add(id(v))
                yield (v.name or name), v
        elif isinstance(v, Module):
            yield from _walk(v, name + ".", seen, kind, path)


# ---------------------------------------------------------------------------
# tracing


class _Builder:
    def __init__(
        self,
        param_names: dict[int, str],
        entry_names: dict[int, str],
        module_paths: dict[int, set[str]],
        containers: set[str],
        module_lists: set[str],
        traced: Module,
    ):
        self.ops: list[Op] = []
        self.op_index: dict[tuple, int] = {}
        self.tensors: list[dict] = []
        self.nodes: list[dict] = []
        self.param_names = param_names
        self.entry_names = entry_names
        self.module_paths = module_paths
        self.containers = containers
        self.module_lists = module_lists
        self.scopes: list[str] = [self.module_path(traced)]
        self.stage_cache: dict[str, str] = {}
        self.params: dict[int, Tensor] = {}
        self.used: dict[str, Parameter] = {}
        self.inputs: dict[str, Tensor] = {}
        self.caches: dict[int, Tensor] = {}
        self.comm_groups: dict[str, CommGroup] = {}

    def module_path(self, m: Module) -> str:
        ps = self.module_paths.get(id(m))
        if ps is None:
            raise ValueError(f"module {m!r} is not part of the traced module")
        if len(ps) > 1:
            raise ValueError(f"module {m!r} is reachable by several paths: {sorted(ps)}")
        return next(iter(ps))

    def stage_of(self, path: str) -> str:
        stage = self.stage_cache.get(path)
        if stage is not None:
            return stage
        stage = self._compute_stage(path)
        self.stage_cache[path] = stage
        return stage

    def _compute_stage(self, path: str) -> str:
        if not path:
            return ""
        cur = ""
        for seg in path.split("."):
            nxt = f"{cur}.{seg}" if cur else seg
            if cur in self.module_lists or nxt not in self.containers:
                return nxt
            cur = nxt
        return cur

    def new_tensor(self, kind, shape, dtype, **extra) -> Tensor:
        t = Tensor(self, len(self.tensors), shape, dtype)
        self.tensors.append({"kind": kind, "id": t.id, **extra, "shape": [_dim.to_json(d) for d in shape], "dtype": dtype.name})
        return t

    def new_view(self, base: Tensor, shape, offset, strides) -> Tensor:
        t = Tensor(self, len(self.tensors), shape, base.dtype, root=base._root, offset=offset, strides=strides)
        self.tensors.append({
            "kind": "view", "id": t.id, "of": t._root, "offset": _dim.to_json(offset),
            "shape": [_dim.to_json(d) for d in shape], "strides": [_dim.to_json(s) for s in strides],
            "dtype": base.dtype.name,
        })
        return t

    def tensor_of(self, x, what: str) -> Tensor:
        if isinstance(x, Parameter):
            t = self.params.get(id(x))
            if t is None:
                name = self.param_names.get(id(x)) or x.name
                if name is None:
                    raise ValueError(f"{what}: parameter {x!r} is not part of the traced module and has no name")
                if self.used.setdefault(name, x) is not x:
                    raise ValueError(f"{what}: two different parameters are named {name!r}")
                t = self.new_tensor("weight", x.shape, x.dtype, name=name)
                self.params[id(x)] = t
            return t
        if isinstance(x, CachePart):
            t = self.caches.get(id(x))
            if t is None:
                e = x.entry
                name = None if e is None else self.entry_names.get(id(e))
                if name is None:
                    raise ValueError(f"{what}: {x!r} is not part of the traced module")
                t = self.new_tensor("cache", x.shape, x.dtype, group=e.group.name, entry=name, part=x.name)
                self.caches[id(x)] = t
            return t
        if isinstance(x, Tensor):
            if x._builder is not self:
                raise ValueError(f"{what}: tensor {x!r} belongs to another trace")
            return x
        raise TypeError(f"{what}: expected a tensor or parameter, got {x!r}")

    def add_node(self, op: Op, inputs, outputs, attrs, comm: CommGroup | None = None):
        key = (op.source, op.name)
        idx = self.op_index.get(key)
        if idx is None:
            idx = self.op_index[key] = len(self.ops)
            self.ops.append(op)
        elif self.ops[idx] is not op and self.ops[idx].decl_json() != op.decl_json():
            raise ValueError(f"op {op.name!r} from {op.source} is registered twice with different signatures")
        if comm is not None:
            prev = self.comm_groups.setdefault(comm.name, comm)
            if prev != comm:
                raise ValueError(
                    f"op {op.name!r}: comm group {comm.name!r} was already used as {prev!r}, got {comm!r}"
                )
        sc = self.scopes[-1]
        node = {
            "op": idx,
            "inputs": [t.id for t in inputs],
            "outputs": [t.id for t in outputs],
            "scope": sc,
            "stage": self.stage_of(sc),
        }
        if attrs:
            node["attrs"] = attrs
        if comm is not None:
            node["comm"] = comm.name
        self.nodes.append(node)


class StepInputs:
    """The framework-defined inputs of a step (docs/design.md 7.5.4), for `oi.trace`.

    `oi.trace(model, inputs=oi.StepInputs(max_blocks=64))` calls `model(step)` with a `Step`
    whose inputs are created as the model uses them, under their framework names:

    - `step.token_ids [T]`, `step.positions [T]`, `step.cu_seqlens_q [B+1]`,
      `step.seq_lens [B]` (this step's tokens included), `step.sample_indices [B]`
    - `step.paged(group).block_table [B, max_blocks]`, `step.paged(group).write_slots [T]`
    - `step.state(group).in_slots [B]`, `step.state(group).out_slots [B]`,
      `step.state(group).ckpt_slots [T]` (destination unit for the state after each
      packed token, or -1 to skip the write)

    These inputs are i32. The optional sampler takes one value per row (shape `[B]`):
    `step.sample.temperature`, `top_p` and `min_p` are f32, `step.sample.top_k` is i32,
    and `step.sample.seed` is i64. A graph that returns logprobs also reads
    `step.sample.top_logprobs` (i32). A negative value skips logprobs for that row,
    zero requests the sampled token's logprob, and a positive value also requests that
    many top alternatives.

    `step.input(name, shape, dtype, default=0, after=None)` declares an input of the model's own,
    whose values come with each request (see `Step.input`).

    `max_blocks` is the block table width, an int for every paged group or a dict by group
    name. The graph's sampled tokens are its output `oi.next_ids` `[B]`.
    """

    def __init__(self, max_blocks: int | dict[str, int]):
        self.max_blocks = max_blocks

    def width(self, group: str) -> int:
        if isinstance(self.max_blocks, dict):
            if group not in self.max_blocks:
                raise KeyError(f"StepInputs: no max_blocks for cache group {group!r}")
            return self.max_blocks[group]
        return self.max_blocks


class _Inputs:
    """Inputs created on first use."""

    def __init__(self, builder: "_Builder", prefix: str):
        self._builder = builder
        self._prefix = prefix

    def _input(self, name: str, shape, dtype: ScalarType = i32) -> Tensor:
        return self._declare(self._prefix + name, shape, dtype)

    def _declare(self, full: str, shape, dtype: ScalarType, **extra) -> Tensor:
        t = self._builder.inputs.get(full)
        if t is None:
            t = self._builder.inputs[full] = self._builder.new_tensor("input", shape, dtype, name=full, **extra)
        elif t.dtype is not dtype or [_dim.to_json(d) for d in shape] != self._builder.tensors[t.id]["shape"]:
            raise ValueError(
                f"input {full!r} was declared as {t.dtype.name} {_fmt(t.shape)}, "
                f"requested {dtype.name} {_fmt(shape)}"
            )
        else:
            before = {k: v for k, v in self._builder.tensors[t.id].items() if k in ("default", "after")}
            if before != extra:
                raise ValueError(f"input {full!r} was declared with {before}, requested with {extra}")
        return t


class Step(_Inputs):
    def __init__(self, builder: "_Builder", spec: StepInputs):
        super().__init__(builder, "oi.")
        self._spec = spec
        self.sample = SampleInputs(builder, "oi.sample.")

    token_ids = property(lambda self: self._input("token_ids", [_dim.T]))
    positions = property(lambda self: self._input("positions", [_dim.T]))
    cu_seqlens_q = property(lambda self: self._input("cu_seqlens_q", [_dim.B + 1]))
    seq_lens = property(lambda self: self._input("seq_lens", [_dim.B]))
    sample_indices = property(lambda self: self._input("sample_indices", [_dim.B]))

    def input(self, name: str, shape, dtype: ScalarType, *, default=0, after: str | None = None) -> Tensor:
        """An input of the model's own: every request gives its values with the prompt.

        One dimension of `shape` is `oi.T` (a value for every token, e.g. `[3, oi.T]`) or `oi.B` (a
        value for every request); the others are constants. The framework cuts per-token values
        along with the tokens, counts all of them in the prefix keys and keeps them until the
        request ends; what they mean is up to the model.

        `default` fills in where there is no value: a request that leaves the input out, and tokens
        the model generates. With `after="last"` generated tokens repeat the prompt's last value.

        Asking for the same input again, from another module, returns the same tensor.
        """
        what = f"input {name!r}"
        if not isinstance(name, str) or not name:
            raise TypeError(f"{what}: the name must be a non-empty string")
        if name.startswith("oi."):
            raise ValueError(f"{what}: names starting with 'oi.' are the framework's")
        check_dtype(dtype, what)
        shape = _dim.check_shape(shape, what)
        per_token = [_dim.same(d, _dim.T) for d in shape]
        if sum(per_token) + sum(_dim.same(d, _dim.B) for d in shape) != 1:
            raise ValueError(f"{what}: exactly one dimension must be oi.T (a value for every token) or oi.B "
                             f"(a value for every request), got {_fmt(shape)}")
        if after not in (None, "last") or (after and not any(per_token)):
            raise ValueError(f"{what}: after can only be 'last', for an input with a value for every token, "
                             f"got {after!r}")
        if dtype is bool_:
            default = bool(default)
        else:
            default = (operator.index if dtype in (i8, u8, i32, i64) else float)(default)
        extra = {"default": default} if after is None else {"default": default, "after": after}
        return self._declare(name, shape, dtype, **extra)

    def paged(self, group) -> "PagedInputs":
        name = _group_name(group)
        return PagedInputs(self._builder, name, self._spec.width(name))

    def state(self, group) -> "StateInputs":
        return StateInputs(self._builder, _group_name(group))


class SampleInputs(_Inputs):
    temperature = property(lambda self: self._input("temperature", [_dim.B], f32))
    top_p = property(lambda self: self._input("top_p", [_dim.B], f32))
    min_p = property(lambda self: self._input("min_p", [_dim.B], f32))
    top_k = property(lambda self: self._input("top_k", [_dim.B]))
    seed = property(lambda self: self._input("seed", [_dim.B], i64))
    top_logprobs = property(lambda self: self._input("top_logprobs", [_dim.B]))


class PagedInputs(_Inputs):
    def __init__(self, builder, group: str, width: int):
        super().__init__(builder, f"oi.cache.{group}.")
        self._width = width

    block_table = property(lambda self: self._input("block_table", [_dim.B, self._width]))
    write_slots = property(lambda self: self._input("write_slots", [_dim.T]))


class StateInputs(_Inputs):
    def __init__(self, builder, group: str):
        super().__init__(builder, f"oi.cache.{group}.")

    in_slots = property(lambda self: self._input("in_slots", [_dim.B]))
    out_slots = property(lambda self: self._input("out_slots", [_dim.B]))
    ckpt_slots = property(lambda self: self._input("ckpt_slots", [_dim.T]))


def _group_name(group) -> str:
    if isinstance(group, CacheGroup):
        return group.name
    if isinstance(group, str) and group:
        return group
    raise TypeError(f"expected a CacheGroup or its name, got {group!r}")


def trace(
    module: Module,
    inputs: "dict[str, Input | CallOffsets] | StepInputs",
    base_block_size: int | None = None,
    root: Module | None = None,
) -> "Graph":
    """Run `module(**inputs)` on symbolic tensors and record the graph.

    `inputs`: named graph inputs (`forward(**inputs)`; `CallOffsets` only for a stage), or `StepInputs` (`forward(step)` with
    the framework-defined inputs; see `StepInputs`).

    `root`: the whole model, when `module` is a part of it traced on its own (an MTP head, a
    vision encoder): weights and cache entries are named by their paths from `root`, and the
    cache spec is `root`'s, so every graph agrees.

    `forward` returns a tensor (exported as "output") or a dict of named tensors. The cache
    entries of the module tree make up the model's cache spec (`Graph.cache`, None if there
    are none); `base_block_size` is its prefix-matching quantum (default: the gcd of every
    block size and checkpoint alignment).
    """
    if _current() is not None:
        raise RuntimeError("oi.trace cannot be nested")
    # names, of weights and cache entries alike, are paths from the whole model; so is the cache
    # spec: every graph of a model shares it
    whole = module if root is None else root
    entries = list(whole.named_cache_entries())
    cache = CacheSpec.build(entries, base_block_size) if entries else None
    names = _param_names(whole)
    module_paths, containers, module_lists = _module_tree(whole)
    b = _Builder(names, {id(e): n for n, e in entries}, module_paths, containers, module_lists, module)
    _state.builder = b
    try:
        if isinstance(inputs, StepInputs):
            result = module(Step(b, inputs))
        else:
            args = {}
            for name, spec in inputs.items():
                if isinstance(spec, CallOffsets):
                    args[name] = b.new_tensor("input", [_dim.B + 1], i32, name="oi.cu_items")
                    continue
                if not isinstance(spec, Input):
                    raise TypeError(f"input {name!r}: expected oi.Input(shape, dtype), got {spec!r}")
                if name.startswith("oi."):
                    raise ValueError(f"input {name!r}: names starting with 'oi.' are the framework's (StepInputs)")
                args[name] = b.new_tensor("input", spec.shape, spec.dtype, name=name)
            result = module(**args)
    finally:
        _state.builder = None
    if isinstance(result, (Tensor, Parameter)):
        result = {"output": result}
    if not isinstance(result, dict) or not result:
        raise TypeError(f"forward must return a tensor or a non-empty dict of tensors, got {result!r}")
    outputs = {}
    for name, t in result.items():
        if isinstance(t, CachePart):
            raise TypeError(f"output {name!r}: a cache part cannot be a graph output")
        outputs[name] = b.tensor_of(t, f"output {name!r}").id
    return Graph({
        "version": GRAPH_VERSION,
        "ops": [op.decl_json() for op in b.ops],
        "tensors": b.tensors,
        "nodes": b.nodes,
        "outputs": outputs,
    }, cache, b.used)


class MemoryPlan:
    """Where a graph's activations live in the activation region (see Graph.memory_plan).

    - `size`: bytes of activation region needed
    - `lower_bound`: the most bytes alive at any one time; no plan fits in less
    - `slots`: by tensor id, `(offset, capacity)` for activations, None for other tensors
      (a view lives in its root tensor's slot)
    - `inplace`: `(node, output, input)`: outputs written over their input
    """

    def __init__(self, size, lower_bound, slots, inplace):
        self.size = size
        self.lower_bound = lower_bound
        self.slots = slots
        self.inplace = inplace

    def __repr__(self) -> str:
        mib = 1 << 20
        return (
            f"<MemoryPlan: {self.size / mib:.1f} MiB (at best {self.lower_bound / mib:.1f} MiB), "
            f"{sum(s is not None for s in self.slots)} activations, {len(self.inplace)} in place>"
        )


class Graph:
    """A traced graph. `validate`, `shapes` and `resolve_ops` are checked by the Rust side.
    `cache` is the model's cache spec, or None."""

    def __init__(self, data: dict, cache: CacheSpec | None = None, params: dict | None = None):
        self.data = data
        self.cache = cache
        # weight name -> Parameter, for the weight manifest (not saved with the graph)
        self.params = params or {}

    @property
    def weights(self) -> WeightManifest:
        """The recipes of this graph's weights (`oi.weight_manifest(g1, g2, ...)` for several)."""
        return weight_manifest(self)

    def to_json(self, indent: int | None = None) -> str:
        return json.dumps(self.data, indent=indent)

    def save(self, path: str | os.PathLike) -> None:
        with open(path, "w") as f:
            f.write(self.to_json(indent=1))

    @classmethod
    def load(cls, path: str | os.PathLike) -> "Graph":
        with open(path) as f:
            return cls(json.load(f))

    def validate(self) -> None:
        """Raise ValueError if the Rust side rejects the graph, its cache spec, or a cache
        tensor the spec does not declare as the graph uses it."""
        from . import _core

        _core.validate_graph(self.to_json(), None if self.cache is None else self.cache.to_json())

    def shapes(self, T: int | None = None, B: int | None = None, P: int | None = None) -> list[list[int]]:
        """Concrete shape of every tensor (by id) with the step symbols bound."""
        from . import _core

        return _core.graph_shapes(self.to_json(), T, B, P)

    def memory_plan(self, T: int | None = None, B: int | None = None, P: int | None = None) -> "MemoryPlan":
        """Plan the activation region for every step with 1 <= symbol <= the given maximum,
        e.g. `g.memory_plan(T=8192, B=256)`. Kernel workspaces are not included."""
        from . import _core

        size, lower_bound, slots, pairs = _core.plan_memory(self.to_json(), T, B, P)
        return MemoryPlan(size, lower_bound, slots, pairs)

    def resolve_ops(self) -> list[tuple[str, str]]:
        """Compile (cached) and load every op. Returns (name, compiled library path) per op."""
        from . import _core

        find_library(self.data)
        return _core.resolve_graph_ops(self.to_json())

    def __repr__(self) -> str:
        d = self.data
        return f"<Graph: {len(d['ops'])} ops, {len(d['tensors'])} tensors, {len(d['nodes'])} nodes>"
