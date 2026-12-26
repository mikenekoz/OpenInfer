"""Ops in which the ranks of a group exchange tensors, for models on several ranks.

Every rank of the group makes the same calls in the same order. In a group of one they do nothing, so a
model needs no other code for one GPU. They run on the step's stream like any op: what comes after
waits for them.
"""

from . import types as _t
from .comm import CommGroup
from .graph import Tensor
from .ops import op

_reduce, _gather, _shift = (op(f"kernels/{name}.cu") for name in ("all_reduce", "all_gather", "shift"))
_DTYPES = (_t.bf16, _t.f16, _t.f32, _t.i32)


def _check(x: Tensor) -> Tensor:
    if x.dtype not in _DTYPES:
        raise TypeError(f"only {', '.join(d.name for d in _DTYPES)} tensors can be exchanged, got {x.dtype.name}")
    return x


def all_reduce(x: Tensor, comm: CommGroup) -> Tensor:
    """The sum of every rank's `x`, on all of them."""
    return x if comm.size == 1 else _reduce(_check(x), comm=comm)


def all_gather(x: Tensor, comm: CommGroup) -> Tensor:
    """Every rank's `x`, one after another along the last dimension, on all of them."""
    return x if comm.size == 1 else _gather(_check(x), comm=comm, ranks=comm.size)


def shift(x: Tensor, comm: CommGroup) -> Tensor:
    """`x` of the rank before this one in the group, whose next gets this one's; the first is next to
    the last. After as many as there are ranks everything is back where it was."""
    return x if comm.size == 1 else _shift(_check(x), comm=comm)
