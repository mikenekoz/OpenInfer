"""The serving worker started by `oi.Engine.serve`: `python -m openinfer._worker ARCHIVE.json`. It
never runs the user's script; from here on everything is Rust."""

import argparse

from . import _core

if __name__ == "__main__":
    ap = argparse.ArgumentParser(prog="python -m openinfer._worker")
    ap.add_argument("archive")
    ap.add_argument("--parent-pid", type=int, help="exit when this process dies")
    ap.add_argument("--device", type=int, default=0)
    args = ap.parse_args()
    with open(args.archive) as f:
        archive = f.read()
    _core.serve_worker(archive, parent_pid=args.parent_pid, device=args.device)
