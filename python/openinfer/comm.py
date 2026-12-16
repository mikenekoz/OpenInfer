"""Communication groups for multi-rank tracing, and where the collective library is."""

from __future__ import annotations

import importlib.util
import os


class CommGroup:
    """A communication group as seen by `world_rank`.

    `lists` holds one or more disjoint lists of non-negative world ranks, one of which
    contains `world_rank`. `rank` is `world_rank`'s position in that list and `size` is
    that list's length.
    """

    __slots__ = ("name", "lists", "world_rank", "rank", "size")

    def __init__(self, name: str, lists, world_rank: int):
        if not isinstance(name, str):
            raise TypeError(f"CommGroup name must be a str, got {name!r}")
        if not name:
            raise ValueError("CommGroup name must be non-empty")
        if not isinstance(world_rank, int) or isinstance(world_rank, bool):
            raise TypeError(f"CommGroup {name!r}: world_rank must be an int, got {world_rank!r}")
        if world_rank < 0:
            raise ValueError(f"CommGroup {name!r}: world_rank must be non-negative, got {world_rank}")
        if not isinstance(lists, (list, tuple)):
            raise TypeError(f"CommGroup {name!r}: lists must be a list of rank lists, got {lists!r}")

        seen: set[int] = set()
        norm: list[tuple[int, ...]] = []
        my_rank: int | None = None
        my_size: int | None = None
        for row in lists:
            if not isinstance(row, (list, tuple)):
                raise TypeError(f"CommGroup {name!r}: each rank list must be a list of ints, got {row!r}")
            t = tuple(row)
            if not t:
                raise ValueError(f"CommGroup {name!r}: rank list must not be empty")
            for idx, r in enumerate(t):
                if not isinstance(r, int) or isinstance(r, bool):
                    raise TypeError(f"CommGroup {name!r}: rank must be an int, got {r!r}")
                if r < 0:
                    raise ValueError(f"CommGroup {name!r}: rank must be non-negative, got {r}")
                if r in seen:
                    raise ValueError(f"CommGroup {name!r}: rank {r} appears more than once")
                seen.add(r)
                if r == world_rank:
                    my_rank = idx
                    my_size = len(t)
            norm.append(t)
        if my_rank is None or my_size is None:
            raise ValueError(f"CommGroup {name!r}: world_rank {world_rank} is not in any list of {lists!r}")

        object.__setattr__(self, "name", name)
        object.__setattr__(self, "lists", tuple(norm))
        object.__setattr__(self, "world_rank", world_rank)
        object.__setattr__(self, "rank", my_rank)
        object.__setattr__(self, "size", my_size)

    def __setattr__(self, attr: str, value: object) -> None:
        raise AttributeError(f"CommGroup is immutable: cannot set {attr!r}")

    def __delattr__(self, attr: str) -> None:
        raise AttributeError(f"CommGroup is immutable: cannot delete {attr!r}")

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, CommGroup):
            return NotImplemented
        return (self.name, self.lists, self.world_rank) == (other.name, other.lists, other.world_rank)

    def __hash__(self) -> int:
        return hash((self.name, self.lists, self.world_rank))

    def __repr__(self) -> str:
        return f"CommGroup({self.name!r}, {[list(r) for r in self.lists]!r}, world_rank={self.world_rank})"


def find_library(graph_data: dict) -> None:
    """Tell the Rust side where the device's collective library is, when an op communicates.

    On CUDA that is NCCL: set `OPENINFER_NCCL` to the `nvidia.nccl` pip package.
    """
    if not any(op.get("comm") for op in graph_data["ops"]):
        return
    if os.environ.get("OPENINFER_NCCL"):
        return
    try:
        spec = importlib.util.find_spec("nvidia.nccl")
    except ModuleNotFoundError:
        spec = None
    locs = None if spec is None else spec.submodule_search_locations
    if not locs:
        raise ImportError(
            "the graph has ops that communicate, which need NCCL: pip install nvidia-nccl-cu13 or set OPENINFER_NCCL"
        )
    os.environ["OPENINFER_NCCL"] = locs[0]
