"""Cache declarations: every buffer the model keeps across steps (docs/design.md, 7.4.1).

Declare the groups once, then let each layer register its own entry, like a Parameter:

    kv = oi.CacheGroup.paged("full_kv", block_size=16)
    state = oi.CacheGroup.state("delta_state", checkpoint_align=64)

    class Attention(oi.Module):
        def __init__(self, kv):
            self.cache = kv.entry(k=oi.CachePart([16, 4, 256], oi.bf16),
                                  v=oi.CachePart([16, 4, 256], oi.bf16))

An entry's name is its attribute path in the traced module tree (like a parameter's) unless
given; it is worked out per trace, so a layer traced alone and inside a model is named right.
Inside `forward` a part (`self.cache.k`) is used like a tensor: as an op input it is read; an
op declared with `writes=` writes it through `out=[...]`. `oi.trace` collects every entry of
the module tree into the model's cache spec (`Graph.cache`), checked by the Rust side.
"""

from __future__ import annotations

import json
import math

from . import dim as _dim
from .types import ScalarType, check_dtype

CACHE_SPEC_VERSION = 1

_LAYOUTS = ("layer_part_major", "unit_major")


class CachePart:
    """One typed buffer per unit: `shape` is one unit's shape (constant ints)."""

    def __init__(self, shape, dtype: ScalarType, align: int | None = None):
        self.shape = _dim.check_shape(shape, "CachePart")
        if not all(isinstance(d, int) and d > 0 for d in self.shape):
            raise ValueError(f"cache part shapes are positive ints, got {self.shape}")
        if len(self.shape) > 7:
            # kernels see [units, *shape], and a tensor has at most 8 dimensions
            raise ValueError(f"a cache part has at most 7 dimensions, got {len(self.shape)}")
        self.dtype = check_dtype(dtype, "CachePart")
        self.align = align
        self.entry: CacheEntry | None = None
        self.name: str | None = None

    def to_json(self) -> dict:
        d = {"name": self.name, "shape": list(self.shape), "dtype": self.dtype.name}
        if self.align is not None:
            d["align"] = self.align
        return d

    def __repr__(self) -> str:
        where = f"{self.entry.group.name}/{self.entry.name or '<path>'}/{self.name}" if self.entry else "unbound"
        return f"CachePart({where}, {list(self.shape)}, {self.dtype.name})"


class CacheEntry:
    """A layer's cache in one group (several layers when they share it). Its parts are
    attributes: `entry.k`."""

    def __init__(self, group: "CacheGroup", name: str | None, layers, parts: dict[str, CachePart]):
        self.group = group
        self.name = name
        self.layers = [int(x) for x in layers]
        self.parts = parts

    def __getattr__(self, name):
        parts = self.__dict__.get("parts", {})
        if name in parts:
            return parts[name]
        raise AttributeError(f"cache entry has no part {name!r} (parts: {list(parts)})")

    def to_json(self, name: str) -> dict:
        return {"name": name, "layers": self.layers, "parts": [p.to_json() for p in self.parts.values()]}


class CacheGroup:
    """A pool: allocation, slot table and lifetime shared by all its entries."""

    def __init__(self, name: str, fields: dict):
        if not isinstance(name, str) or not name:
            raise TypeError("cache group name must be a non-empty string")
        self.name = name
        self.fields = fields

    @classmethod
    def paged(cls, name: str, block_size: int, *, window: int | None = None, sink: int | None = None,
              layout: str | None = None) -> "CacheGroup":
        """One unit per `block_size` tokens. `window`: keep only the last `window` tokens
        (sliding window), plus the first `sink` tokens if given."""
        fields = {"kind": "paged", "block_size": _positive(block_size, "block_size")}
        if sink is not None and window is None:
            raise ValueError(f"cache group {name!r}: sink needs a window")
        if window is not None:
            w = _positive(window, "window")
            fields["coverage"] = {"window": w} if sink is None else {"sink_and_window": [_positive(sink, "sink"), w]}
        return cls(name, _with_layout(fields, layout, name))

    @classmethod
    def state(cls, name: str, checkpoint_align: int, *, replay: tuple["CacheGroup", str] | None = None,
              layout: str | None = None) -> "CacheGroup":
        """One unit per sequence. `replay=(paged_group, graph_name)`: the state can be
        recomputed from the per-token data of `paged_group` by the graph `graph_name`."""
        fields = {"kind": "state", "checkpoint_align": _positive(checkpoint_align, "checkpoint_align")}
        if replay is not None:
            src, graph = replay
            if not isinstance(src, CacheGroup) or src.fields["kind"] != "paged" or not graph:
                raise ValueError(f"cache group {name!r}: replay is (paged CacheGroup, graph name)")
            fields["replay"] = {"from": src.name, "graph": graph}
        return cls(name, _with_layout(fields, layout, name))

    def entry(self, *, name: str | None = None, layers=(), **parts: CachePart) -> CacheEntry:
        if not parts:
            raise ValueError(f"cache group {self.name!r}: an entry needs at least one part")
        if name is not None and (not isinstance(name, str) or not name):
            raise ValueError(f"cache group {self.name!r}: an entry name must be a non-empty str, got {name!r}")
        for key, p in parts.items():
            if not isinstance(p, CachePart):
                raise TypeError(f"cache part {key!r}: expected oi.CachePart(shape, dtype), got {p!r}")
            if p.entry is not None:
                raise ValueError(f"cache part {key!r} already belongs to another entry")
        e = CacheEntry(self, name, layers, dict(parts))
        for key, p in parts.items():
            p.entry, p.name = e, key
        return e

    def block_quantum(self) -> int:
        return self.fields["block_size"] if self.fields["kind"] == "paged" else self.fields["checkpoint_align"]

    def __repr__(self) -> str:
        return f"CacheGroup({self.name!r}, {self.fields['kind']})"


def _positive(v, what: str) -> int:
    if not isinstance(v, int) or isinstance(v, bool) or v <= 0:
        raise ValueError(f"{what} must be a positive int, got {v!r}")
    return v


def _with_layout(fields: dict, layout, name: str) -> dict:
    if layout is not None:
        if layout not in _LAYOUTS:
            raise ValueError(f"cache group {name!r}: layout must be one of {_LAYOUTS}, got {layout!r}")
        fields["layout"] = layout
    return fields


class CacheSpec:
    """Every cache of a model, as JSON for the Rust side (format: `openinfer_api::cache`)."""

    def __init__(self, data: dict):
        self.data = data

    @classmethod
    def build(cls, entries: list[tuple[str, CacheEntry]], base_block_size: int | None = None) -> "CacheSpec":
        """From (name, entry) pairs. Groups appear in the order their first entry does.
        `base_block_size` defaults to the gcd of every block size and checkpoint alignment."""
        groups: dict[str, tuple[CacheGroup, list]] = {}
        for name, e in entries:
            g = groups.setdefault(e.group.name, (e.group, []))
            if g[0] is not e.group:
                raise ValueError(f"two cache groups are named {e.group.name!r}")
            g[1].append((name, e))
        if base_block_size is None:
            base_block_size = math.gcd(*(g.block_quantum() for g, _ in groups.values())) if groups else 1
        return cls({
            "version": CACHE_SPEC_VERSION,
            "base_block_size": base_block_size,
            "groups": [
                {"name": g.name, **g.fields, "entries": [e.to_json(n) for n, e in es]} for g, es in groups.values()
            ],
        })

    def to_json(self, indent: int | None = None) -> str:
        return json.dumps(self.data, indent=indent)

    def validate(self) -> None:
        """Raise ValueError if the Rust side rejects the spec."""
        from . import _core

        _core.validate_cache_spec(self.to_json())

    def __repr__(self) -> str:
        groups = ", ".join(f"{g['name']} ({g['kind']}, {len(g['entries'])} entries)" for g in self.data["groups"])
        return f"<CacheSpec: {groups}>"
