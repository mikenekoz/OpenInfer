"""The processes behind `oi.host`.

One process is forked from the front process while that still has a single thread, with the user's
functions loaded; it does nothing but fork workers from itself, whenever it is asked to. So the user's
script needs no import guard, and a worker that dies (a crash in an image library, the kernel out of
memory) costs the call it was working on and is replaced.
"""

import contextlib
import os
import pickle
import queue
import signal
import socket
import struct
import sys
import threading
import traceback
from concurrent.futures import Future
from multiprocessing.connection import Connection
from typing import Callable


class HostProcessDied(RuntimeError):
    """The process running an `oi.host` function ended in the middle of a call."""


class _RemoteTraceback(Exception):
    def __init__(self, text: str):
        self.text = text

    def __str__(self) -> str:
        return f'\n"""\n{self.text}"""'


# Some portable Python builds omit the pidfd bindings even on Linux.
_pidfd_open = getattr(os, "pidfd_open", None)
_pidfd_signal = getattr(signal, "pidfd_send_signal", None)
if sys.platform == "linux" and not (_pidfd_open and _pidfd_signal):
    import ctypes

    _libc = ctypes.CDLL(None, use_errno=True)
    if hasattr(_libc, "pidfd_open") and hasattr(_libc, "pidfd_send_signal"):
        def _pidfd_open(pid):
            fd = _libc.pidfd_open(pid, 0)
            if fd < 0:
                raise OSError(ctypes.get_errno(), "pidfd_open")
            return fd

        def _pidfd_signal(fd, sig):
            if _libc.pidfd_send_signal(fd, sig, None, 0) < 0:
                raise OSError(ctypes.get_errno(), "pidfd_send_signal")


class _HostFuture(Future):
    """Interrupt just this call if it still owns a worker. The pool replaces
    a stopped worker before taking another request from the queue."""

    def __init__(self):
        super().__init__()
        self._owner = threading.Lock()
        self._interrupt = None
        self.interrupted = False

    def cancel(self):
        with self._owner:
            if self._interrupt is not None:
                fd, send_signal = self._interrupt
                with contextlib.suppress(ProcessLookupError):
                    send_signal(fd, signal.SIGKILL)
                self.interrupted = True
        return super().cancel()

    def start(self, pid):
        with self._owner:
            if not self.set_running_or_notify_cancel():
                return False
            if _pidfd_open and _pidfd_signal:
                with contextlib.suppress(OSError):
                    self._interrupt = _pidfd_open(pid), _pidfd_signal
            return True

    def detach(self):
        with self._owner:
            if self._interrupt is not None:
                os.close(self._interrupt[0])
                self._interrupt = None


class HostPools:
    """`functions`: name -> (function, workers). Make it before any thread is started."""

    def __init__(self, functions: dict[str, tuple[Callable, int]]):
        self._names = list(functions)
        self._lock = threading.Lock()
        ours, theirs = socket.socketpair()
        parent = os.getpid()
        self._pid = os.fork()
        if self._pid == 0:
            try:
                ours.close()
                _fork_workers(theirs, [f for f, _ in functions.values()], parent)
            finally:
                os._exit(0)
        theirs.close()
        self._forker = ours
        self._stopped = False
        self._calls = {name: queue.SimpleQueue() for name in functions}
        self._threads = [(name, threading.Thread(target=self._run, args=(name,), name=f"oi-host-{name}", daemon=True))
                         for name, (_, workers) in functions.items() for _ in range(workers)]
        for _, thread in self._threads:
            thread.start()

    def submit(self, name: str, args: tuple, kwargs: dict) -> Future:
        call = pickle.dumps((args, kwargs), protocol=5)
        future = _HostFuture()
        with self._lock:
            if self._stopped:
                raise HostProcessDied("the program is ending")
            self._calls[name].put((future, call))
        return future

    def _worker(self, name: str) -> Connection:
        ours, theirs = socket.socketpair()
        with theirs, self._lock:
            socket.send_fds(self._forker, [struct.pack("H", self._names.index(name))], [theirs.fileno()])
        return Connection(ours.detach())

    def _run(self, name: str) -> None:
        """One thread per worker: hands it calls, and gets another when it dies."""
        worker = None
        while (todo := self._calls[name].get()) is not None:
            future, call = todo
            if future.cancelled():
                continue
            try:
                if worker is None:
                    worker = self._worker(name)
                    pid = worker.recv()
                if not future.start(pid):
                    continue
                try:
                    worker.send_bytes(call)
                    ok, value, trace = pickle.loads(worker.recv_bytes())
                finally:
                    future.detach()
                if future.interrupted:
                    raise EOFError
            except (EOFError, OSError):
                if worker is not None:
                    worker.close()
                    worker = None
                if not future.cancelled():
                    future.set_exception(HostProcessDied(f"the process running {name!r} died"))
                if self._stopped:
                    return
                continue
            if ok:
                future.set_result(value)
            else:
                value.__cause__ = _RemoteTraceback(trace)
                future.set_exception(value)

    def stop(self) -> None:
        """End the processes, whatever they are doing, and the threads that wait for them."""
        with self._lock:
            self._stopped = True  # nothing is added after this
        os.kill(self._pid, signal.SIGKILL)  # its workers follow
        os.waitpid(self._pid, 0)
        # what nobody has begun with: someone may wait for it, in a thread that the program waits for
        for calls in self._calls.values():
            with contextlib.suppress(queue.Empty):
                while True:
                    future, _ = calls.get_nowait()
                    if future.set_running_or_notify_cancel():
                        future.set_exception(HostProcessDied("the program is ending"))
        for name, _ in self._threads:
            self._calls[name].put(None)
        for _, thread in self._threads:
            thread.join(5)


def _end_with(parent: int) -> None:
    """Die when the parent does. Ctrl-C is for the front process alone."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    if sys.platform == "linux":
        import ctypes

        PR_SET_PDEATHSIG = 1
        ctypes.CDLL(None).prctl(PR_SET_PDEATHSIG, signal.SIGKILL)
        if os.getppid() != parent:
            os._exit(1)


def _fork_workers(front: socket.socket, functions: list[Callable], parent: int) -> None:
    _end_with(parent)
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
    signal.signal(signal.SIGCHLD, signal.SIG_IGN)  # nobody waits for the workers
    me = os.getpid()
    while True:
        data, fds, _, _ = socket.recv_fds(front, 2, 1)
        if not data:
            return
        if os.fork() == 0:
            front.close()
            signal.signal(signal.SIGCHLD, signal.SIG_DFL)
            _end_with(me)
            _work(functions[struct.unpack("H", data)[0]], Connection(fds[0]))
            os._exit(0)
        os.close(fds[0])


def _work(function: Callable, front: Connection) -> None:
    front.send(os.getpid())
    while True:
        try:
            call = front.recv_bytes()
        except EOFError:
            return
        try:
            args, kwargs = pickle.loads(call)
            answer = pickle.dumps((True, function(*args, **kwargs), None), protocol=5)
        except BaseException as e:
            answer = pickle.dumps((False, _portable(e), traceback.format_exc()), protocol=5)
        front.send_bytes(answer)


def _portable(e: BaseException) -> BaseException:
    """`e`, or something like it if it does not survive pickling."""
    try:
        return pickle.loads(pickle.dumps(e))
    except BaseException:
        return (ValueError if isinstance(e, ValueError) else RuntimeError)(f"{type(e).__name__}: {e}")
