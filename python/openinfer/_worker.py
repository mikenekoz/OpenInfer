"""The processes that hold a GPU. Neither runs the user's script; from here on everything is Rust.

- `python -m openinfer._worker ARCHIVE.json`: an engine and its HTTP server, for `oi.Engine.serve`.
- `python -m openinfer._worker --rank R --front FD ...`: a rank of a program, for `oi.serve`, which tells
  it what to build over the socket.
"""

import argparse

from . import _core


def _peer(value: str) -> tuple[int, int]:
    rank, fd = value.split(":")
    return int(rank), int(fd)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(prog="python -m openinfer._worker")
    ap.add_argument("archive", nargs="?")
    ap.add_argument("--parent-pid", type=int, help="exit when this process dies")
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--rank", type=int)
    ap.add_argument("--front", type=int, help="descriptor of the socket to the front process")
    ap.add_argument("--peer", type=_peer, action="append", default=[], metavar="RANK:FD", help="socket to another rank")
    args = ap.parse_args()
    if (args.archive is None) == (args.rank is None):
        ap.error("give either an archive or --rank")
    if args.rank is None:
        with open(args.archive) as f:
            archive = f.read()
        _core.serve_worker(archive, parent_pid=args.parent_pid, device=args.device)
    else:
        try:
            _core.run_program_rank(rank=args.rank, front=args.front, peers=args.peer, parent_pid=args.parent_pid)
        except RuntimeError as e:
            raise SystemExit(f"openinfer: rank {args.rank}: {e}") from None
