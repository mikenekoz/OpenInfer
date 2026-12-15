"""Offline summary and CLI report for OpenInfer Chrome trace JSON captures."""

import argparse
import json
import os

from . import _core


class TraceSummary(dict):
    """Structured trace summary dict whose `str()` returns the formatted Rust report."""

    def __init__(self, data=(), report: str = ""):
        super().__init__(data)
        self._report = report

    def __str__(self) -> str:
        return self._report


def summarize_trace(path: str | os.PathLike) -> TraceSummary:
    """Summarize a Chrome trace JSON capture file into a `TraceSummary`."""
    raw, report = _core.summarize_trace(os.fspath(path))
    return TraceSummary(json.loads(raw), report)


def print_trace_summary(path: str | os.PathLike, file=None) -> None:
    """Summarize `path` and write its formatted report to `file` (default: stdout)."""
    text = str(summarize_trace(path))
    print(text, end="" if text.endswith("\n") else "\n", file=file)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        prog="python -m openinfer.summary",
        description="Summarize an OpenInfer trace capture file.",
    )
    ap.add_argument("trace", help="path to Chrome trace JSON file")
    ap.add_argument("--json", action="store_true", help="print summary as formatted JSON")
    args = ap.parse_args(argv)
    summary = summarize_trace(args.trace)
    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        text = str(summary)
        print(text, end="" if text.endswith("\n") else "\n")


if __name__ == "__main__":
    main()
