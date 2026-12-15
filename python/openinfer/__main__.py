"""CLI entry points: `python -m openinfer serve ...` and `python -m openinfer components ...`."""

import argparse
import itertools
import json
import sys

from . import _core
from .config import _UNSET
from .engine import Engine


def _format_components(items: list[dict]) -> str:
    blocks = []
    for slot, group_iter in itertools.groupby(items, key=lambda c: c["slot"]):
        group = list(group_iter)
        suffix = "" if group[0].get("extensible", True) else " (built-in, not replaceable yet)"
        lines = [f"{slot}{suffix}:"]
        for comp in group:
            doc_lines = [line.strip() for line in (comp.get("doc") or "").strip().splitlines() if line.strip()]
            if doc_lines:
                lines.append(f"  {comp['name']}: {doc_lines[0]}")
                for extra in doc_lines[1:]:
                    lines.append(f"    {extra}")
            else:
                lines.append(f"  {comp['name']}")
            defaults = comp.get("defaults")
            if defaults:
                rendered = ", ".join(f"{k}={json.dumps(v)}" for k, v in defaults.items())
                lines.append(f"    defaults: {rendered}")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m openinfer")
    sub = ap.add_subparsers(dest="command", required=True)

    serve_ap = sub.add_parser("serve", help="serve a saved engine archive over HTTP")
    serve_ap.add_argument("archive", help="path to an engine archive JSON file")
    serve_ap.add_argument("--host", default=None, help="override listen host")
    serve_ap.add_argument("--port", type=int, default=None, help="override listen port")
    serve_ap.add_argument("--device", type=int, default=0, help="device index (default: %(default)s)")
    serve_ap.add_argument("--no-trace", action="store_true", help="disable any trace configured in the archive")

    comp_ap = sub.add_parser("components", help="list registered engine components by slot")
    comp_ap.add_argument("--json", action="store_true", help="output component metadata as JSON")

    args = ap.parse_args(argv)
    if args.command == "components":
        items = _core.list_components()
        if args.json:
            print(json.dumps(items, indent=2))
        else:
            text = _format_components(items)
            if text:
                print(text)
        return 0

    try:
        engine = Engine.load(args.archive)
        archive_json = engine._merged_archive_json(
            host=_UNSET if args.host is None else args.host,
            port=_UNSET if args.port is None else args.port,
            no_trace=args.no_trace,
        )
    except (ValueError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2

    from .serve import _run_serve_worker

    return _run_serve_worker(archive_json, device=args.device)


if __name__ == "__main__":
    sys.exit(main())
