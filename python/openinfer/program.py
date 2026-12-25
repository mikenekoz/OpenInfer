"""Programs: stages and engines on the ranks the user chose, and the user's `run` that decides for each
request what goes where (docs/stages.md).

    async def run(p, req):
        x = await p.prepare(req.tokens, req.media)
        image = p.vision(patches=x.patches)                 # returns at once
        return p.lm.generate(x.tokens, media=image.at(x.at))

    oi.serve(run, prepare=oi.host(prepare, workers=4), vision=vision, lm=lm, port=8000)

This process has HTTP, the tokenizer and `run`, and never touches a GPU. Each rank is a process with
one GPU. Between them go handles; the data of a handle goes from rank to rank directly.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import signal
import socket
import subprocess
import sys
import threading
import traceback
from typing import Callable, NamedTuple

from . import _core
from ._host import HostPools
from .config import _UNSET, _to_json
from .engine import Engine, _host_tensor, _request_input, _to_numpy
from .stage import Handle, Stage


class HostFunction:
    """A function on the CPU, in processes of its own (`oi.host`)."""

    def __init__(self, function: Callable, workers: int):
        if not callable(function):
            raise TypeError(f"oi.host takes a function, got {function!r}")
        if workers < 1:
            raise ValueError(f"workers must be positive, got {workers}")
        self.function = function
        self.workers = workers


def host(function: Callable, *, workers: int = 1) -> HostFunction:
    """Run `function` in `workers` processes, as part of a program: `await p.name(...)` in `run` calls
    it. For work that would hold up everything else in the front process, such as decoding images.
    Arguments and results are pickled. A process that dies fails the call it was working on, and is
    replaced."""
    return HostFunction(function, workers)


class Medium(NamedTuple):
    """An image, video or sound of a request, as the client sent it."""

    kind: str  # "image", "video" or "audio"
    format: str  # a media type such as "image/png"; for audio a format such as "wav"
    data: bytes


class Request:
    """What `run` gets: `tokens`, the prompt as the chat template wrote it, with one placeholder token
    per medium, and `media`, the `Medium`s of its messages in the same order. The sampling
    parameters, stop strings and so on apply to whatever `run` returns."""

    def __init__(self, request):
        self._request = request
        self.tokens: list[int] = request.tokens
        self.media = [Medium(*m) for m in request.media]


class Generation:
    """What `run` returns: generate after `tokens`, with an engine of the program."""

    def __init__(self, part: int, tokens: list[int], inputs: dict, keep: list):
        self._part = part
        self._tokens = tokens
        self._inputs = inputs
        self._keep = keep


class RemoteHandle(Handle):
    """An output of a stage on some rank. Known at once (`shape`, `dtype`); the data follows and stays
    where it is until something needs it. `await handle.numpy()` brings it here."""

    def __init__(self, front, value: int, shape, dtype: str):
        super().__init__(front, value, shape, dtype)

    @property
    def ready(self) -> bool:
        raise AttributeError("a handle in a served program does not know whether it is ready: use it, or await it")

    async def numpy(self):
        """The data in this process (bf16 as f32)."""
        loop = asyncio.get_running_loop()
        done = loop.create_future()

        def finish(data, error):
            if done.cancelled():
                return
            if error is None:
                done.set_result(data)
            else:
                done.set_exception(RuntimeError(error))

        self._rank.read(self._value, lambda data, error: loop.call_soon_threadsafe(finish, data, error))
        return _to_numpy(self.dtype, self.shape, await done)


class _ServedStage:
    """Call it with the values of the graph's inputs, as `oi.start`'s; returns handles at once."""

    def __init__(self, front, part: int, archive: dict):
        self._front = front
        self._part = part
        self._inputs = {t["name"]: t["dtype"] for t in archive["model"]["graph"]["tensors"]
                        if t["kind"] == "input" and not t["name"].startswith("oi.")}

    def __call__(self, **inputs):
        if unknown := sorted(set(inputs) - set(self._inputs)):
            raise ValueError(f"the stage has no input {unknown[0]!r} (its inputs: {sorted(self._inputs)})")
        arrays = {name: _host_tensor(name, value, self._inputs[name]) for name, value in inputs.items()}
        outputs = {name: RemoteHandle(self._front, *output) for name, *output in self._front.call(self._part, arrays)}
        return outputs if len(outputs) > 1 else next(iter(outputs.values()))


class _ServedEngine:
    def __init__(self, part: int, archive: dict):
        self._part = part
        self._inputs = {t["name"]: t["dtype"] for t in archive["model"]["graph"]["tensors"]
                        if t["kind"] == "input" and "default" in t}

    def generate(self, tokens, **inputs) -> Generation:
        """Generate after `tokens`; `inputs` are values of the model's own inputs (`step.input`), as
        arrays or as rows of handles. To be returned from `run`: the reply goes to the client from the
        rank, without passing through Python."""
        if unknown := sorted(set(inputs) - set(self._inputs)):
            raise ValueError(f"the model has no input {unknown[0]!r} (its own inputs: {sorted(self._inputs)})")
        given = {name: _request_input(name, value, self._inputs[name]) for name, value in inputs.items()}
        return Generation(self._part, [int(t) for t in tokens], given, list(inputs.values()))


class _HostCall:
    def __init__(self, pools: HostPools, name: str):
        self._pools = pools
        self._name = name

    async def __call__(self, *args, **kwargs):
        return await asyncio.wrap_future(self._pools.submit(self._name, args, kwargs))


class ServedProgram:
    """The program's parts by name, as `run` uses them."""

    def __init__(self, parts: dict):
        self.__dict__.update(parts)

    def __getattr__(self, name):
        raise AttributeError(f"the program has no part named {name!r}")


def serve(run: Callable, *, checkpoint=None, devices: list[int] | None = None, transfer_memory: int = 256 << 20,
          body_memory: int = 1 << 30, host: str = _UNSET, port: int = _UNSET, served_model_name: str | None = _UNSET,
          sampling_defaults: dict = _UNSET, max_pending: int = _UNSET, timeout: float = _UNSET, **parts) -> int:
    """Serve an OpenAI-compatible HTTP API with a program, until Ctrl-C / SIGTERM. Returns 0, or 1 if a
    part of the program failed.

    `parts`: the program's stages (`oi.Stage`), engines (`oi.Engine`) and host functions
    (`oi.host`), by name. Stages and engines run on the `ranks` they were given, one process per
    rank; what is on different ranks does not hold each other up.

    `run(p, request)`: an async function called for every request, with the parts as attributes of
    `p` and a `Request`. It returns `p.<engine>.generate(...)`. A `ValueError` it raises is the
    client's mistake (HTTP 400, with its message); any other exception is printed here, and the client
    gets an HTTP 500 that does not say what it was. Many run at a time, on one thread: long work
    belongs in an `oi.host`.

    Messages can carry images, videos and sound as `image_url`, `video_url` (`data:` URLs) and
    `input_audio` parts.

    - `checkpoint`: whose tokenizer and chat template to use (default: the first engine's).
    - `devices`: the GPU of each rank (default: rank `r` on GPU `r`). Ranks can share one.
    - `transfer_memory`: bytes of device memory an engine's rank keeps for handles from other ranks.
    - `body_memory`: bytes of requests with media taken in at once (more get HTTP 503). This process
      can use about three times that while they are decoded.
    - the others as in `oi.Engine.serve`.
    """
    if not asyncio.iscoroutinefunction(run):
        raise TypeError(f"run must be an async function, got {run!r}")
    placed, functions = {}, {}
    for name, part in parts.items():
        if isinstance(part, HostFunction):
            functions[name] = part
        elif isinstance(part, (Stage, Engine)):
            placed[name] = part
        else:
            raise TypeError(f"{name}: expected an oi.Stage, oi.Engine or oi.host, got {part!r}")
    engines = [p for p in placed.values() if isinstance(p, Engine)]
    if not engines:
        raise ValueError("a program needs an oi.Engine to serve")
    ranks = 1 + max(r for p in placed.values() for replica in p.ranks for r in replica)
    if devices is None:
        devices = list(range(ranks))
    checkpoint = engines[0]._archive["model"]["checkpoint"] if checkpoint is None else os.path.abspath(checkpoint)
    spec = json.dumps({
        "version": _core.PROGRAM_VERSION,
        "parts": [{"name": name, "ranks": [r for replica in part.ranks for r in replica],
                   "archive": {"stage" if isinstance(part, Stage) else "engine": part._archive}}
                  for name, part in placed.items()],
        "devices": devices,
        "checkpoint": checkpoint,
        "transfer_memory": transfer_memory,
    })
    _core.check_program(spec)
    settings = dict(host=host, port=port, model=served_model_name, sampling_defaults=sampling_defaults,
                    max_pending=max_pending, timeout=timeout)
    settings = json.dumps({k: _to_json(k, v) for k, v in settings.items() if v is not _UNSET})

    # first, while this process has a single thread
    pools = HostPools({name: (f.function, f.workers) for name, f in functions.items()})
    ranks_running = None
    try:
        ranks_running = _Ranks(len(devices))
        front = ranks_running.connect(spec)
        served = {name: _HostCall(pools, name) for name in functions}
        for i, (name, part) in enumerate(placed.items()):
            is_stage = isinstance(part, Stage)
            served[name] = _ServedStage(front, i, part._archive) if is_stage else _ServedEngine(i, part._archive)
        with _Loop(run, ServedProgram(served)) as loop, _signals(front.stop):
            front.serve(settings, body_memory, loop.start)
        return 0
    except RuntimeError as e:
        print(f"openinfer: {e}", file=sys.stderr)
        return 1
    finally:
        pools.stop()
        if ranks_running is not None:
            ranks_running.stop()


@contextlib.contextmanager
def _signals(stop: Callable[[], None]):
    """While the HTTP server runs, SIGINT and SIGTERM call `stop` instead of ending the process or
    raising KeyboardInterrupt. The server takes them itself once it is up."""
    if threading.current_thread() is not threading.main_thread():
        yield
        return
    previous = {s: signal.signal(s, lambda *_: stop()) for s in (signal.SIGINT, signal.SIGTERM)}
    try:
        yield
    finally:
        for s, handler in previous.items():
            signal.signal(s, handler)


class _Loop:
    """The thread `run` runs on."""

    def __init__(self, run: Callable, program: ServedProgram):
        self._run = run
        self._program = program
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._loop.run_forever, name="oi-run", daemon=True)

    def __enter__(self) -> "_Loop":
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._loop.call_soon_threadsafe(self._loop.stop)
        self._thread.join(5)

    def start(self, request):
        """Called by the HTTP server, on its threads. The future returned can cancel the run."""
        return asyncio.run_coroutine_threadsafe(self._answer(request), self._loop)

    async def _answer(self, request) -> None:
        try:
            answer = await self._run(self._program, Request(request))
            if not isinstance(answer, Generation):
                raise TypeError(f"run must return p.<engine>.generate(...), got {answer!r}")
            request.generate(answer._part, answer._tokens, answer._inputs, answer._keep)
        except ValueError as e:
            request.fail(str(e), True)
        except asyncio.CancelledError:
            raise
        except BaseException as e:
            traceback.print_exc()
            # what went wrong is for the log: it can name files, or repeat what others sent
            request.fail("the program failed on this request", False)


class _Ranks:
    """The rank processes, and the sockets between them and this one."""

    def __init__(self, n: int):
        self._processes = []
        self._front = [socket.socketpair() for _ in range(n)]
        between = {(a, b): socket.socketpair() for a in range(n) for b in range(a + 1, n)}
        try:
            for rank in range(n):
                front = self._front[rank][1]
                peers = [(b, pair[0]) if a == rank else (a, pair[1])
                         for (a, b), pair in between.items() if rank in (a, b)]
                command = [sys.executable, "-m", "openinfer._worker", "--rank", str(rank), "--front", str(front.fileno()), "--parent-pid", str(os.getpid())]
                for peer, s in peers:
                    command += ["--peer", f"{peer}:{s.fileno()}"]
                # a session of its own: Ctrl-C reaches this process only, which then stops them
                self._processes.append(subprocess.Popen(
                    command, pass_fds=[front.fileno(), *(s.fileno() for _, s in peers)], start_new_session=True))
        except BaseException:
            self.stop()
            raise
        finally:
            # the children have theirs: a closed connection is how each side learns of the other's end
            for _, theirs in self._front:
                theirs.close()
            for pair in between.values():
                pair[0].close()
                pair[1].close()

    def connect(self, spec: str) -> "_core.Front":
        """Tell the ranks what to build, and wait until they have."""
        return _core.Front(spec, [ours.detach() for ours, _ in self._front])

    def stop(self) -> None:
        """End the processes. They leave by themselves when their connection closes, which the front's
        end does; SIGTERM does it for one that is busy building."""
        for ours, _ in self._front:
            ours.close()
        for p in self._processes:
            if p.poll() is None:
                p.terminate()
        for p in self._processes:
            try:
                p.wait(timeout=30)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()
