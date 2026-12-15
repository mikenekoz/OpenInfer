"""Worker process launcher for `Engine.serve()` (docs/design.md 7.9).

The parent process never touches the GPU: it writes the resolved archive JSON to a temporary
file and starts `python -m openinfer._worker`, which builds the engine, loads the weights and
serves HTTP in Rust. Ctrl-C / SIGTERM here stops the worker; the worker also exits if this
process dies.
"""

import os
import signal
import subprocess
import sys
import tempfile


def _run_serve_worker(archive_json: str, *, device: int = 0) -> int:
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", suffix=".json", prefix="openinfer-serve-", delete=False
    ) as f:
        f.write(archive_json)
        archive_path = f.name
    worker = None
    previous = {}
    try:
        worker = subprocess.Popen([
            sys.executable,
            "-m",
            "openinfer._worker",
            "--parent-pid",
            str(os.getpid()),
            "--device",
            str(device),
            archive_path,
        ])
        forward = lambda signum, frame: worker.send_signal(signum)  # noqa: E731
        previous = {s: signal.signal(s, forward) for s in (signal.SIGINT, signal.SIGTERM)}
        return worker.wait()
    finally:
        for s, handler in previous.items():
            signal.signal(s, handler)
        if worker is not None and worker.poll() is None:
            worker.terminate()
            try:
                worker.wait(timeout=30)
            except subprocess.TimeoutExpired:
                worker.kill()
                worker.wait()
        try:
            os.unlink(archive_path)
        except FileNotFoundError:
            pass
