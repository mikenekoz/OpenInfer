"""The engine's config tree (docs/design.md 2.3): which components run it, and their parameters.

These classes only describe: each becomes a JSON node, and Rust fills in the defaults, checks the
tree and builds it. A parameter left out takes Rust's default; `None` is passed on as null.
"""

import os


class _Unset:
    def __repr__(self) -> str:
        return "<default>"


_UNSET = _Unset()


def _to_json(name: str, value):
    """`value` as JSON data; `name` is the parameter it belongs to, for errors."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, _Params):
        return value.to_dict()
    if isinstance(value, os.PathLike):
        return os.fspath(value)
    if isinstance(value, (list, tuple)):
        return [_to_json(name, v) for v in value]
    if isinstance(value, dict):
        return {k: _to_json(name, v) for k, v in value.items()}
    raise TypeError(f"parameter {name!r} cannot be put in a config: {value!r}")


class _Params:
    """Named parameters, without the ones left at `_UNSET`."""

    def __init__(self, **params):
        self.params = {k: v for k, v in params.items() if v is not _UNSET}
        self._json = {k: _to_json(k, v) for k, v in self.params.items()}

    def to_dict(self) -> dict:
        return dict(self._json)

    def __repr__(self) -> str:
        return f"{type(self).__name__}({', '.join(f'{k}={v!r}' for k, v in self.params.items())})"


class Component(_Params):
    """Any registered component by name, with its parameters: `oi.Component("my_radix", fanout=16)`.

    A parameter can be another component, or a list of them. `oi.components()` lists what this
    build has; components written in Rust need no Python class.
    """

    def __init__(self, name: str, /, **params):
        if not isinstance(name, str) or not name:
            raise ValueError(f"a component name must be a non-empty string, got {name!r}")
        if "component" in params:
            raise ValueError("a parameter cannot be called 'component': that key holds the name")
        super().__init__(**params)
        self.name = name

    def to_dict(self) -> dict:
        return {"component": self.name, **self._json}

    def __repr__(self) -> str:
        if type(self) is not Component:
            return super().__repr__()
        return f"Component({', '.join([repr(self.name), *(f'{k}={v!r}' for k, v in self.params.items())])})"


class SplitScheduler(Component):
    """Prefill and decode in separate steps. After `decode_streak` (8) decode steps in a row,
    waiting requests get a prefill step."""

    def __init__(self, *, decode_streak: int = _UNSET):
        super().__init__("split", decode_streak=decode_streak)


class KVManager(Component):
    """The cache pools and prefix reuse.

    - `state_units`: units of each state group (default `None`: 4 * max_rows). Paged groups split
      the memory that remains.
    - `index`: how cached prefixes are found, `oi.HashIndex()` (default) or `oi.NoIndex()`.
    - `checkpoints`: `oi.StateCheckpoints(...)`, for models with recurrent state.
    """

    def __init__(self, *, state_units: int | None = _UNSET, index: Component = _UNSET,
                 checkpoints: "StateCheckpoints" = _UNSET):
        super().__init__("kv_manager", state_units=state_units, index=index, checkpoints=checkpoints)


class StateCheckpoints(_Params):
    """Where requests save recurrent state for later requests (docs/state-checkpoints.md): each
    adds at most `per_request` (2) checkpoints, at least `spacing` (256) tokens apart, counting the
    one it resumed from. One checkpoint is a whole state unit, so these trade State-pool space for
    how deep later requests resume."""

    def __init__(self, *, per_request: int = _UNSET, spacing: int = _UNSET):
        super().__init__(per_request=per_request, spacing=spacing)


class HashIndex(Component):
    """Prefix caching by chained block keys."""

    def __init__(self):
        super().__init__("hash")


class NoIndex(Component):
    """No prefix caching."""

    def __init__(self):
        super().__init__("none")


class Serial(Component):
    """One step in flight. Decode steps replay CUDA Graphs captured at startup for the batch sizes
    in `decode_buckets` (default `None`: powers of two through 64 that fit max_rows and max_tokens;
    `[]`: no graphs, eager execution)."""

    def __init__(self, *, decode_buckets: list[int] | None = _UNSET):
        super().__init__("serial", decode_buckets=decode_buckets)
