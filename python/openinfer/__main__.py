"""The command line: serve a saved engine, or list the components of this build.

    python -m openinfer serve run.json [--host HOST] [--port PORT] [--device N] [--no-trace]
    python -m openinfer components [--json]
"""

import argparse
import itertools
import json
import sys

from . import _core
from .config import _UNSET
from .engine import Engine


def serve(args) -> int:
    try:
        engine = Engine.load(args.archive)
        if args.no_trace:
            engine = Engine._from({**engine.to_dict(), "trace": None})
        return engine.serve(host=args.host, port=args.port, device=args.device)
    except (ValueError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2


def components(args) -> int:
    items = _core.list_components()
    if args.json:
        print(json.dumps(items, indent=2))
        return 0
    for slot, group in itertools.groupby(items, key=lambda c: c["slot"]):
        group = list(group)
        print(slot if group[0]["extensible"] else f"{slot} (built-in, not replaceable yet)")
        for c in group:
            params = "required parameters" if c["defaults"] is None else json.dumps(c["defaults"])
            print(f"  {c['name']}: {c['doc']}\n    {params}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m openinfer")
    sub = ap.add_subparsers(required=True)
    p = sub.add_parser("serve", help="serve an engine saved with oi.Engine.save")
    p.add_argument("archive")
    p.add_argument("--host", default=_UNSET, help="instead of the saved one")
    p.add_argument("--port", type=int, default=_UNSET, help="instead of the saved one")
    p.add_argument("--device", type=int, default=0, help="GPU index (default: 0)")
    p.add_argument("--no-trace", action="store_true", help="ignore the saved trace")
    p.set_defaults(run=serve)
    p = sub.add_parser("components", help="list the registered components and their defaults, by slot")
    p.add_argument("--json", action="store_true")
    p.set_defaults(run=components)
    args = ap.parse_args(argv)
    return args.run(args)


if __name__ == "__main__":
    sys.exit(main())
