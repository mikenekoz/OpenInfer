"""Programs: stages and engines on the ranks the user chose, and the user's `run` that decides for each
request what goes where.

    def run(p, req):
        x = p.prepare(req.tokens, req.media)                # on the CPU, in another process
        image = p.vision(patches=x.patches)                 # returns at once
        return p.lm.generate(x.tokens, media=image.at(x.at))

    oi.serve(run, prepare=oi.host(prepare, workers=4), vision=vision, lm=lm, port=8000)

This process has HTTP, the tokenizer and `run`, and never touches a GPU. Each rank is a process with
one GPU. Between them go handles; the data of a handle goes from rank to rank directly.
"""

from __future__ import annotations

import contextlib
import copy
import inspect
import json
import os
import queue
import signal
import socket
import subprocess
import sys
import threading
import time
import traceback
from concurrent.futures import Future
from typing import Callable, NamedTuple

from . import _core
from ._host import HostPools
from .comm import find_library
from .config import _UNSET, _to_json
from .engine import Engine, _request_input, _to_numpy, model_graphs
from .stage import Handle, Stage, stage_input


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
    """Run `function` in `workers` processes, as part of a program: `p.name(...)` in `run` calls it and
    returns its result. For work that would hold up everything else in the front process, such as decoding images.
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


class _Cancelled(BaseException):
    """Ends a `run` whose client is gone. Not an `Exception`: users catch those."""


class _Call:
    """One call of the user's `run`, on a thread of its own. The `p` it is given and the handles it gets belong to
    it: whatever thread uses them, it ends with the call."""

    def __init__(self):
        self._changed = threading.Condition()
        self._cancelled = False

    def cancel(self) -> None:
        """End it at its next use of the program, or now if it waits for something."""
        with self._changed:
            self._cancelled = True
            self._changed.notify_all()

    def check(self) -> None:
        if self._cancelled:
            raise _Cancelled

    def wait(self, future: Future):
        """The future's result, unless the call is cancelled before."""
        def wake(_):
            with self._changed:
                self._changed.notify_all()

        future.add_done_callback(wake)
        with self._changed:
            while not future.done() and not self._cancelled:
                self._changed.wait()
        if self._cancelled:
            future.cancel()  # if nobody has begun with it
            raise _Cancelled
        return future.result()


class RemoteHandle(Handle):
    """An output of a stage on some rank. Known at once (`shape`, `dtype`); the data follows and stays
    where it is until something needs it. `numpy()` waits for it and brings it here."""

    def __init__(self, front, call: _Call, value: int, shape, dtype: str):
        super().__init__(front, value, shape, dtype)
        self._call = call

    @property
    def ready(self) -> bool:
        raise AttributeError("a handle in a served program does not know whether it is ready: use it, or read it")

    def numpy(self):
        """The data in this process (bf16 as f32)."""
        self._call.check()
        done = Future()

        def finish(data, error):
            if not done.set_running_or_notify_cancel():
                return
            if error is None:
                done.set_result(data)
            else:
                done.set_exception(RuntimeError(error))

        self._rank.read(self._value, finish)
        return _to_numpy(self.dtype, self.shape, self._call.wait(done))


class _Part:
    """A part of the program, as one call of `run` uses it."""

    _call: _Call

    def of(self, call: _Call) -> "_Part":
        part = copy.copy(self)
        part._call = call
        return part


class _ServedStage(_Part):
    """Call it with the values of the graph's inputs, as `oi.start`'s; returns handles at once."""

    def __init__(self, front, part: int, archive: dict):
        self._front = front
        self._part = part
        self._inputs = {t["name"]: t["dtype"] for t in archive["model"]["graph"]["tensors"]
                        if t["kind"] == "input" and not t["name"].startswith("oi.")}

    def __call__(self, **inputs):
        self._call.check()
        if unknown := sorted(set(inputs) - set(self._inputs)):
            raise ValueError(f"the stage has no input {unknown[0]!r} (its inputs: {sorted(self._inputs)})")
        arrays = {name: stage_input(name, value, self._inputs[name], self._front) for name, value in inputs.items()}
        outputs = {name: RemoteHandle(self._front, self._call, *output) for name, *output in self._front.call(self._part, arrays)}
        return outputs if len(outputs) > 1 else next(iter(outputs.values()))


class _ServedEngine(_Part):
    def __init__(self, front, part: int, archive: dict):
        self._front = front
        self._part = part
        self._inputs = {t["name"]: t["dtype"] for g in model_graphs(archive) for t in g["tensors"]
                        if t["kind"] == "input" and "default" in t}

    def generate(self, tokens, **inputs) -> Generation:
        """Generate after `tokens`; `inputs` are values of the model's own inputs (`step.input`), as
        arrays or as rows of handles. To be returned from `run`: the reply goes to the client from the
        rank, without passing through Python."""
        self._call.check()
        if unknown := sorted(set(inputs) - set(self._inputs)):
            raise ValueError(f"the model has no input {unknown[0]!r} (its own inputs: {sorted(self._inputs)})")
        given = {name: _request_input(name, value, self._inputs[name], self._front) for name, value in inputs.items()}
        return Generation(self._part, [int(t) for t in tokens], given, list(inputs.values()))


class _HostCall(_Part):
    def __init__(self, pools: HostPools, name: str):
        self._pools = pools
        self._name = name

    def __call__(self, *args, **kwargs):
        self._call.check()
        return self._call.wait(self._pools.submit(self._name, args, kwargs))


class ServedProgram:
    """The program's parts by name, as one call of `run` uses them."""

    def __init__(self, parts: dict[str, _Part], call: _Call):
        self.__dict__.update({name: part.of(call) for name, part in parts.items()})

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

    `run(p, request)`: a function called for every request, with the parts as attributes of `p` and
    a `Request`. It returns `p.<engine>.generate(...)`. A `ValueError` it raises is the
    client's mistake (HTTP 400, with its message); any other exception is printed here, and the client
    gets an HTTP 500 that does not say what it was. Each request has a thread of its own, but
    Python runs one of them at a time: long computations belong in an `oi.host`. When the client goes
    away, `run` ends at its next use of `p`, and so do threads it started that use it.

    Messages can carry images, videos and sound as `image_url`, `video_url` (`data:` URLs) and
    `input_audio` parts.

    - `checkpoint`: whose tokenizer and chat template to use (default: the first engine's).
    - `devices`: the GPU of each rank (default: rank `r` on GPU `r`). Ranks can share one.
    - `transfer_memory`: bytes of device memory a rank keeps for handles from other ranks: one with an engine
      from the start, one with stages only when a stage first reads such a handle.
    - `body_memory`: bytes of requests with media taken in at once (more get HTTP 503). This process
      can use about three times that while they are decoded.
    - the others as in `oi.Engine.serve`.
    """
    if not callable(run):
        raise TypeError(f"run must be a function, got {run!r}")
    if inspect.iscoroutinefunction(run):
        raise TypeError("run is an ordinary function: write `def run(p, request)`, and no `await` in it")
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
        "parts": [{"name": name, "ranks": part.ranks,
                   "archive": {"stage": part._archive} if isinstance(part, Stage) else {"engine": part._archives},
                   "groups": None if isinstance(part, Stage) else part._groups}
                  for name, part in placed.items()],
        "devices": devices,
        "checkpoint": checkpoint,
        "transfer_memory": transfer_memory,
    })
    _core.check_program(spec)
    settings = dict(host=host, port=port, model=served_model_name, sampling_defaults=sampling_defaults,
                    max_pending=max_pending, timeout=timeout)
    settings = json.dumps({k: _to_json(k, v) for k, v in settings.items() if v is not _UNSET})

    for name, part in placed.items():
        moves = getattr(part, "moves", [])
        if moves:
            print(f"openinfer: {name}: every step makes {len(moves)} copies between ranks", file=sys.stderr)
            for move in moves[:8]:
                print(f"openinfer: {name}:   {move}", file=sys.stderr)
            if len(moves) > 8:
                print(f"openinfer: {name}:   and {len(moves) - 8} more (engine.moves)", file=sys.stderr)

    # first, while this process has a single thread
    pools = HostPools({name: (f.function, f.workers) for name, f in functions.items()})
    ranks_running = None
    try:
        ranks_running = _Ranks(len(devices), _environment(engines, devices))
        front = ranks_running.connect(spec)
        served = {name: _HostCall(pools, name) for name in functions}
        for i, (name, part) in enumerate(placed.items()):
            is_stage = isinstance(part, Stage)
            served[name] = _ServedStage(front, i, part._archive) if is_stage else _ServedEngine(front, i, part._archive)
        with _Runs(run, served) as runs, _signals(front.stop):
            front.serve(settings, body_memory, runs.start)
        return 0
    except RuntimeError as e:
        print(f"openinfer: {e}", file=sys.stderr)
        return 1
    finally:
        try:
            pools.stop()
        finally:
            if ranks_running is not None:
                ranks_running.stop()


def _environment(engines: list[Engine], devices: list[int]) -> dict[str, str]:
    """What the rank processes need to know to reach each other's GPUs."""
    for engine in engines:
        for archive in engine._archives:
            for graph in model_graphs(archive):
                find_library(graph)
    env = dict(os.environ)
    if any(len({devices[r] for r in replica}) < len(replica) for e in engines for replica in e.ranks):
        env.setdefault("NCCL_MULTI_RANK_GPU_ENABLE", "1")  # for trying things out on one GPU
    return env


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


class _Runs:
    """The calls of `run`, each on a thread of its own. Threads that are done are used again; how many
    there are at most is up to the HTTP server, which limits the requests in flight."""

    def __init__(self, run: Callable, parts: dict[str, _Part]):
        self._run = run
        self._parts = parts
        self._todo = queue.SimpleQueue()
        self._lock = threading.Lock()
        self._active: set[_Call] = set()
        self._threads: list[threading.Thread] = []
        self._idle = 0

    def __enter__(self) -> "_Runs":
        return self

    def __exit__(self, *exc) -> None:
        with self._lock:
            active, threads = list(self._active), list(self._threads)
        for call in active:
            call.cancel()
        for _ in threads:
            self._todo.put(None)
        end = time.monotonic() + 5
        for t in threads:
            # one that is busy with something of its own goes with the process
            t.join(max(0.0, end - time.monotonic()))

    def start(self, request) -> _Call:
        """Called by the HTTP server, on its threads. What it returns can cancel the call."""
        call = _Call()
        with self._lock:
            self._active.add(call)
            if self._idle:
                self._idle -= 1
            else:
                thread = threading.Thread(target=self._work, name="oi-run", daemon=True)
                self._threads.append(thread)
                thread.start()
        self._todo.put((call, request))
        return call

    def _work(self) -> None:
        while (todo := self._todo.get()) is not None:
            call, request = todo
            self._answer(call, request)
            del todo, request  # they hold on to the request's media
            with self._lock:
                self._active.discard(call)
                self._idle += 1

    def _answer(self, call: _Call, request) -> None:
        try:
            answer = self._run(ServedProgram(self._parts, call), Request(request))
            if not isinstance(answer, Generation):
                raise TypeError(f"run must return p.<engine>.generate(...), got {answer!r}")
            request.generate(answer._part, answer._tokens, answer._inputs, answer._keep)
        except _Cancelled:
            pass
        except ValueError as e:
            request.fail(str(e), True)
        except BaseException:
            traceback.print_exc()
            # what went wrong is for the log: it can name files, or repeat what others sent
            request.fail("the program failed on this request", False)


class _Ranks:
    """The rank processes, and the sockets between them and this one."""

    def __init__(self, n: int, env: dict[str, str]):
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
                    command, pass_fds=[front.fileno(), *(s.fileno() for _, s in peers)], start_new_session=True, env=env))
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
