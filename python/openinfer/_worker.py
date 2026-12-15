"""The serving worker started by `Engine.serve()`:
`python -m openinfer._worker [--parent-pid PID] [--device N] ARCHIVE.json`.
It never runs the user's script; from here on everything is Rust."""

import argparse

from . import _core


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m openinfer._worker")
    ap.add_argument("--parent-pid", type=int, default=None)
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("archive")
    args = ap.parse_args(argv)
    with open(args.archive, encoding="utf-8") as f:
        archive_json = f.read()
    _core.serve_worker(archive_json, parent_pid=args.parent_pid, device=args.device)


if __name__ == "__main__":
    main()
