"""`oi.Trace`: a bounded capture of an engine's timeline (docs/design.md 7.8)."""

import os
from collections.abc import Sequence


class Trace:
    """Record the engine's timeline into `path` as Chrome trace JSON (open it in ui.perfetto.dev).

    Pass it as `trace=` to `oi.Engine` or `oi.serve`. Give exactly one window:

    - `steps=(skip, count)`: skip `skip` device steps, then record `count`. The window opens when
      the last skipped step returns and closes when the last recorded one returns.
    - `seconds=(delay, duration)`: open `delay` seconds after the engine is ready, record for
      `duration` seconds.

    `categories` names what to record (default: everything): `server`, `engine`, `sched`, `kv`,
    `exec`, `request`, and components' own categories (names with a dot). `gpu` is the GPU timing
    detail: `"step"` (default) adds each device step's input copies, graph and output copies on a
    `gpu stream 0` track, from GPU timestamps taken outside the graph; `"none"` records the CPU
    timeline only. The file never exceeds `max_bytes`; events beyond it are counted, not written.
    Traces carry no prompt text or token ids.
    """

    def __init__(self, path, *, steps: tuple[int, int] | None = None,
                 seconds: tuple[float, float] | None = None, gpu: str = "step",
                 categories: Sequence[str] | None = None, max_bytes: int = 256 << 20):
        self.path = os.path.abspath(os.fspath(path))
        self.steps = None if steps is None else tuple(steps)
        self.seconds = None if seconds is None else tuple(seconds)
        self.gpu = gpu
        self.categories = None if categories is None else list(categories)
        self.max_bytes = max_bytes

    def to_dict(self) -> dict:
        """The spec as the engine reads it (validated there)."""
        return {
            "path": self.path,
            "steps": None if self.steps is None else list(self.steps),
            "seconds": None if self.seconds is None else list(self.seconds),
            "gpu": self.gpu,
            "categories": self.categories,
            "max_bytes": self.max_bytes,
        }

    def __repr__(self) -> str:
        window = f"steps={self.steps}" if self.steps is not None else f"seconds={self.seconds}"
        return f"Trace({self.path!r}, {window}, gpu={self.gpu!r})"
