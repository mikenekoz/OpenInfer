"""Inputs at the boundary of a program. Graph tensors are always rank-local."""

from dataclasses import dataclass


@dataclass(frozen=True)
class PerRank:
    values: tuple

    def at_position(self, pos, width):
        if len(self.values) != width:
            raise ValueError(f"expected {width} shards, got {len(self.values)}")
        return self.values[pos]


def per_rank(values) -> PerRank:
    """One value for each position in a replica, in replica order."""
    values = tuple(values)
    if not values:
        raise ValueError("per_rank needs at least one value")
    return PerRank(values)


def position(rank, width):
    if isinstance(rank, bool) or not isinstance(rank, int) or not 0 <= rank < width:
        raise ValueError(f"rank must be a replica position in [0, {width}), got {rank!r}")
    return rank


def shard(value, pos, width):
    """Expand a broadcast, select a shard or preserve a placement's row runs."""
    from .stage import Handle, Placement, Rows
    if isinstance(value, PerRank):
        value = value.at_position(pos, width)
    if isinstance(value, Handle) and hasattr(value, "_shards"):
        if len(value._shards) != width:
            raise ValueError(f"a {width}-rank consumer needs {width} shards or an explicit handle.on(rank)")
        return value.on(pos)
    if isinstance(value, Rows):
        return Rows(shard(value.handle, pos, width), value.first, value.rows)
    if isinstance(value, Placement):
        return Placement(shard(value.handle, pos, width), value.runs)
    if isinstance(value, (list, tuple)) and any(isinstance(v, Placement) for v in value):
        return [shard(v, pos, width) for v in value]
    return value


def stage_inputs(archive):
    return {t["name"]: t["dtype"] for t in archive["model"]["graph"]["tensors"]
            if t["kind"] == "input" and not t["name"].startswith("oi.")}
