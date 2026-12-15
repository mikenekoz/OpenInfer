"""The serving worker behind `oi.Engine.serve` (docs/design.md 7.9).

This process never touches the GPU: it writes the engine's archive to a file and starts one worker
(`python -m openinfer._worker`), which builds the engine, loads the weights and serves HTTP in
Rust. Ctrl-C / SIGTERM here stops the worker; the worker also exits if this process dies.
"""

import os
import signal
import subprocess
import sys
import tempfile


def run_worker(archive_json: str, device: int) -> int:
    """Run a worker on the archive until it exits; returns its exit code."""
    with tempfile.NamedTemporaryFile("w", suffix=".json", prefix="openinfer-serve-", delete=False) as f:
        f.write(archive_json)
    worker = subprocess.Popen([sys.executable, "-m", "openinfer._worker", "--parent-pid", str(os.getpid()),
                               "--device", str(device), f.name])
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
