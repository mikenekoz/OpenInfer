"""Shared example communication ops and placement transfer kernels (NCCL).

Every rank of the group makes the same calls in the same order. In a group of one they return the
input tensor unchanged, so a model needs no separate code path for a single GPU.
"""

import openinfer as oi

_reduce, _gather, _shift = (oi.op(f"kernel/{name}.cu") for name in ("all_reduce", "all_gather", "shift"))


def all_reduce(x: oi.Tensor, comm: oi.CommGroup) -> oi.Tensor:
    """The sum of every rank's `x`, on all of them."""
    return x if comm.size == 1 else _reduce(x, comm=comm)


def all_gather(x: oi.Tensor, comm: oi.CommGroup) -> oi.Tensor:
    """Every rank's `x`, one after another along the last dimension, on all of them."""
    return x if comm.size == 1 else _gather(x, comm=comm, ranks=comm.size)


def shift(x: oi.Tensor, comm: oi.CommGroup) -> oi.Tensor:
    """`x` of the rank before this one in the group, whose next gets this one's; the first is next to
    the last. After as many as there are ranks everything is back where it was."""
    return x if comm.size == 1 else _shift(x, comm=comm)


def make_transfer() -> oi.Transfer:
    """`oi.Transfer` pointing to this directory's `send.cu` and `recv.cu`."""
    return oi.Transfer(send="kernel/send.cu", recv="kernel/recv.cu")
