"""The serving worker started by `oi.serve`: `python -m openinfer._worker CONFIG.json`. It never
runs the user's script; from here on everything is Rust."""

import sys

from . import _core

if __name__ == "__main__":
    with open(sys.argv[1]) as f:
        config = f.read()
    _core.serve_worker(config)
