"""Component nodes and parameter groups for `oi.Engine` descriptions."""

import copy
import math
import os


class _UnsetType:
    def __repr__(self) -> str:
        return "_UNSET"


_UNSET = _UnsetType()


def _to_json_value(param: str, value):
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"parameter {param!r} must be finite, got {value!r}")
        return value
    if isinstance(value, (Component, StateCheckpoints)):
        return value.to_dict()
    if isinstance(value, os.PathLike):
        path = os.fspath(value)
        if isinstance(path, str):
            return path
        raise TypeError(f"parameter {param!r} path must be str, got {type(path).__name__}")
    if isinstance(value, (list, tuple)):
        return [_to_json_value(param, item) for item in value]
    if isinstance(value, dict):
        out = {}
        for k, v in value.items():
            if not isinstance(k, str):
                raise TypeError(f"parameter {param!r} has non-string dict key ({type(k).__name__})")
            if v is not _UNSET:
                out[k] = _to_json_value(param, v)
        return out
    raise TypeError(f"parameter {param!r} is not JSON-serializable (got {type(value).__name__})")


class Component:
    """A component selection and its parameters for an engine slot."""

    def __init__(self, name: str, /, **params):
        if not isinstance(name, str) or not name:
            raise ValueError("component name must be a non-empty str")
        if "component" in params:
            raise ValueError("parameter 'component' is reserved")
        self.name = name
        self._raw_params = {k: v for k, v in params.items() if v is not _UNSET}
        converted = {k: _to_json_value(k, v) for k, v in self._raw_params.items()}
        self._dict = {"component": name, **converted}

    def to_dict(self) -> dict:
        return copy.deepcopy(self._dict)

    def __eq__(self, other) -> bool:
        return isinstance(other, Component) and self._dict == other._dict

    def __repr__(self) -> str:
        formatted = [f"{k}={v!r}" for k, v in self._raw_params.items()]
        if type(self) is Component:
            args = ", ".join([repr(self.name), *formatted])
            return f"Component({args})"
        return f"{type(self).__name__}({', '.join(formatted)})"


class StateCheckpoints:
    """Placement limits for recurrent-state prefix checkpoints.

    `per_request`: maximum checkpoints one request adds (default 2; 0 disables saving).
    `spacing`: minimum token distance between checkpoints along a sequence (default 256).
    """

    def __init__(self, *, per_request=_UNSET, spacing=_UNSET):
        raw = {}
        if per_request is not _UNSET:
            raw["per_request"] = per_request
        if spacing is not _UNSET:
            raw["spacing"] = spacing
        self._raw_params = raw
        self._dict = {k: _to_json_value(k, v) for k, v in raw.items()}

    def to_dict(self) -> dict:
        return copy.deepcopy(self._dict)

    def __eq__(self, other) -> bool:
        return isinstance(other, StateCheckpoints) and self._dict == other._dict

    def __repr__(self) -> str:
        args = ", ".join(f"{k}={v!r}" for k, v in self._raw_params.items())
        return f"StateCheckpoints({args})"


class SplitScheduler(Component):
    """Prefill/decode split scheduler (`"split"`).

    `decode_streak`: consecutive decode steps allowed while prefill work is waiting (default 8).
    """

    def __init__(self, *, decode_streak=_UNSET):
        super().__init__("split", decode_streak=decode_streak)


class KVManager(Component):
    """Paged KV and recurrent-state cache manager (`"kv_manager"`).

    `state_units`: pool size per recurrent-state group (default 4 * max_rows).
    `index`: prefix-cache index component (`HashIndex()` by default, `NoIndex()` to disable).
    `checkpoints`: `StateCheckpoints` limits for saving recurrent state along prefixes.
    """

    def __init__(self, *, state_units=_UNSET, index=_UNSET, checkpoints=_UNSET):
        super().__init__("kv_manager", state_units=state_units, index=index, checkpoints=checkpoints)


class HashIndex(Component):
    """Hash-table prefix-cache index (`"hash"`, the default)."""

    def __init__(self):
        super().__init__("hash")


class NoIndex(Component):
    """Disabled prefix-cache index (`"none"`)."""

    def __init__(self):
        super().__init__("none")


class Serial(Component):
    """Single-stream step executor (`"serial"`).

    `decode_buckets`: batch sizes captured as CUDA Graphs for decode (default: powers of two
    through 64 that fit `max_rows` and `max_tokens`; `[]` for eager execution only).
    """

    def __init__(self, *, decode_buckets=_UNSET):
        super().__init__("serial", decode_buckets=decode_buckets)
