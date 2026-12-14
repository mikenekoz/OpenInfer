"""`oi.serve`: an OpenAI-compatible HTTP server for a traced model (docs/design.md 7.9).

This process never touches the GPU: it writes the traced graph and the settings to a file and
starts one worker (`python -m openinfer._worker`), which builds the engine, loads the weights and
serves HTTP in Rust. Ctrl-C / SIGTERM here stops the worker; the worker also exits if this process
dies.
"""

import json
import os
import signal
import subprocess
import sys
import tempfile

from .cache import CacheSpec
from .graph import Graph
from .timeline import Trace


def serve(
    graph: Graph,
    checkpoint,
    *,
    memory: int,
    max_seq_len: int,
    served_model_name: str | None = None,
    host: str = "0.0.0.0",
    port: int = 8000,
    sampling_defaults: dict | None = None,
    max_tokens: int = 2048,
    max_rows: int = 64,
    decode_buckets: list[int] | None = None,
    state_units: int | None = None,
    prefix_cache: bool = True,
    checkpoints_per_request: int = 2,
    checkpoint_spacing: int = 256,
    device: int = 0,
    max_pending: int = 256,
    timeout: float = 600.0,
    trace: Trace | None = None,
) -> int:
    """Serve `graph` with the weights of `checkpoint` until Ctrl-C / SIGTERM; returns the worker's
    exit code.

    - `memory`, `max_seq_len`, `max_tokens`, `max_rows`, `decode_buckets`, `state_units`,
      `prefix_cache`, `checkpoints_per_request`, `checkpoint_spacing`, `device`: as for
      `oi.Engine`.
    - `served_model_name`: the `model` clients use (default: the checkpoint directory's name).
    - `sampling_defaults`: `temperature`, `top_p`, `top_k`, `min_p` used when a request does not
      give them; over the checkpoint's `generation_config.json`, over OpenAI's defaults. A graph
      without a sampler serves greedy decoding only.
    - `max_pending`: requests in flight at once (more get HTTP 503); `timeout`: seconds per request.
    - `trace`: an `oi.Trace`, armed when the engine is ready (building and capturing graphs are
      not traced). A seconds window closes on time even when the server is idle; any open window
      closes when the server stops.
    """
    checkpoint = os.path.abspath(os.fspath(checkpoint))
    cache = graph.cache if graph.cache is not None else CacheSpec.build([])
    config = {
        "parent_pid": os.getpid(),
        "graph": graph.to_json(),
        "cache": cache.to_json(),
        "manifest": graph.weights.to_json(),
        "checkpoint": checkpoint,
        "engine": {
            "memory": memory, "max_seq_len": max_seq_len, "max_tokens": max_tokens, "max_rows": max_rows,
            "decode_buckets": decode_buckets, "state_units": state_units, "prefix_cache": prefix_cache,
            "checkpoints_per_request": checkpoints_per_request, "checkpoint_spacing": checkpoint_spacing,
            "device": device,
        },
        "serve": {
            "host": host, "port": port, "model": served_model_name or os.path.basename(checkpoint),
            "sampling_defaults": sampling_defaults or {}, "max_pending": max_pending, "timeout": timeout,
        },
        "trace": None if trace is None else trace.to_dict(),
    }
    with tempfile.NamedTemporaryFile("w", suffix=".json", prefix="openinfer-serve-", delete=False) as f:
        json.dump(config, f)
    worker = subprocess.Popen([sys.executable, "-m", "openinfer._worker", f.name])
    forward = lambda signum, frame: worker.send_signal(signum)  # noqa: E731
    previous = {s: signal.signal(s, forward) for s in (signal.SIGINT, signal.SIGTERM)}
    try:
        return worker.wait()
    finally:
        for s, handler in previous.items():
            signal.signal(s, handler)
        if worker.poll() is None:
            worker.terminate()
            try:
                worker.wait(timeout=30)
            except subprocess.TimeoutExpired:
                worker.kill()
                worker.wait()
        os.unlink(f.name)
