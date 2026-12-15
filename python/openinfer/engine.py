"""Engine descriptions (`Engine`) and in-process execution (`LocalEngine`)."""

import json
import os
import warnings
from collections.abc import Sequence

from . import _core
from .cache import CacheSpec
from .config import _UNSET, _to_json_value
from .graph import Graph
from .timeline import Trace

_DESCRIPTION_ERROR = (
    "oi.Engine is a description; call engine.start() for an in-process engine "
    "or engine.serve() for an HTTP server"
)


class Engine:
    """Validated description of a model and its runtime composition (no GPU resources allocated).

    `memory` (arena size in bytes) and `max_seq_len` are required; all other parameters and
    component slots (`max_tokens`, `max_rows`, `scheduler`, `kv`, `executor`) default in Rust
    and are stored resolved in `to_dict()`.

    Call `start(device=...)` to build an in-process `LocalEngine` on the calling thread,
    `serve(...)` to run the OpenAI-compatible HTTP server in a worker process, or `save(...)`
    / `Engine.load(...)` to persist the archive as JSON.
    """

    def __init__(
        self,
        graph: Graph,
        checkpoint,
        *,
        memory: int,
        max_seq_len: int,
        max_tokens=_UNSET,
        max_rows=_UNSET,
        scheduler=_UNSET,
        kv=_UNSET,
        executor=_UNSET,
        trace: Trace | None = None,
    ):
        cache = graph.cache if graph.cache is not None else CacheSpec.build([])
        engine_cfg = {
            "memory": _to_json_value("memory", memory),
            "max_seq_len": _to_json_value("max_seq_len", max_seq_len),
        }
        for key, val in (
            ("max_tokens", max_tokens),
            ("max_rows", max_rows),
            ("scheduler", scheduler),
            ("kv", kv),
            ("executor", executor),
        ):
            if val is not _UNSET:
                engine_cfg[key] = _to_json_value(key, val)
        if trace is None:
            trace_cfg = None
        elif isinstance(trace, Trace):
            trace_cfg = _to_json_value("trace", trace.to_dict())
        else:
            trace_cfg = _to_json_value("trace", trace)
        raw_archive = {
            "version": _core.ARCHIVE_VERSION,
            "openinfer_version": _core.__version__,
            "model": {
                "graph": graph.data,
                "cache": json.loads(cache.to_json()),
                "manifest": json.loads(graph.weights.to_json()),
                "checkpoint": os.path.abspath(os.fspath(checkpoint)),
            },
            "engine": engine_cfg,
            "trace": trace_cfg,
            "serve": None,
        }
        resolved_json = _core.resolve_config(json.dumps(raw_archive))
        self._archive_json = resolved_json
        self._archive = json.loads(resolved_json)

    @classmethod
    def _from_resolved(cls, resolved_json: str) -> "Engine":
        inst = cls.__new__(cls)
        inst._archive_json = resolved_json
        inst._archive = json.loads(resolved_json)
        return inst

    def _merged_archive_json(
        self,
        *,
        host=_UNSET,
        port=_UNSET,
        served_model_name=_UNSET,
        sampling_defaults=_UNSET,
        max_pending=_UNSET,
        timeout=_UNSET,
        no_trace: bool = False,
    ) -> str:
        overrides = {}
        for key, param, val in (
            ("host", "host", host),
            ("port", "port", port),
            ("model", "served_model_name", served_model_name),
            ("sampling_defaults", "sampling_defaults", sampling_defaults),
            ("max_pending", "max_pending", max_pending),
            ("timeout", "timeout", timeout),
        ):
            if val is not _UNSET:
                overrides[key] = _to_json_value(param, val)
        if not overrides and not no_trace:
            return self._archive_json
        archive = self.to_dict()
        if no_trace:
            archive["trace"] = None
        if overrides:
            base_serve = archive["serve"] or {}
            archive["serve"] = {**base_serve, **overrides}
        return _core.resolve_config(json.dumps(archive))

    def to_dict(self) -> dict:
        """Deep copy of the resolved archive dict."""
        return json.loads(self._archive_json)

    def save(
        self,
        path: str | os.PathLike,
        *,
        host=_UNSET,
        port=_UNSET,
        served_model_name=_UNSET,
        sampling_defaults=_UNSET,
        max_pending=_UNSET,
        timeout=_UNSET,
    ) -> None:
        """Write the resolved archive to `path`, merging any given `serve` settings."""
        archive_json = self._merged_archive_json(
            host=host,
            port=port,
            served_model_name=served_model_name,
            sampling_defaults=sampling_defaults,
            max_pending=max_pending,
            timeout=timeout,
        )
        with open(path, "w", encoding="utf-8") as f:
            json.dump(json.loads(archive_json), f, indent=1)
            f.write("\n")

    @classmethod
    def load(cls, path: str | os.PathLike) -> "Engine":
        """Load an archive from `path`, warn on version mismatch, and re-resolve it."""
        import openinfer

        with open(path, encoding="utf-8") as f:
            raw_text = f.read()
        try:
            raw = json.loads(raw_text)
        except json.JSONDecodeError:
            raw = None
        if (
            isinstance(raw, dict)
            and isinstance(raw.get("openinfer_version"), str)
            and raw["openinfer_version"] != openinfer.__version__
        ):
            warnings.warn(
                f"archive {os.fspath(path)!r} was saved with openinfer {raw['openinfer_version']}, "
                f"loading with {openinfer.__version__}",
                stacklevel=2,
            )
        return cls._from_resolved(_core.resolve_config(raw_text))

    def start(self, *, device: int = 0) -> "LocalEngine":
        """Build and return an in-process `LocalEngine` on `device`."""
        return LocalEngine(self._archive_json, device=device)

    def serve(
        self,
        *,
        host=_UNSET,
        port=_UNSET,
        served_model_name=_UNSET,
        sampling_defaults=_UNSET,
        max_pending=_UNSET,
        timeout=_UNSET,
        device: int = 0,
    ) -> int:
        """Run the HTTP serving worker until Ctrl-C / SIGTERM and return its exit code."""
        from .serve import _run_serve_worker

        archive_json = self._merged_archive_json(
            host=host,
            port=port,
            served_model_name=served_model_name,
            sampling_defaults=sampling_defaults,
            max_pending=max_pending,
            timeout=timeout,
        )
        return _run_serve_worker(archive_json, device=device)

    def __repr__(self) -> str:
        ckpt = self._archive["model"]["checkpoint"]
        eng = self._archive["engine"]
        sched = eng["scheduler"]["component"]
        kv = eng["kv"]["component"]
        exec_name = eng["executor"]["component"]
        return (
            f"<Engine: checkpoint={ckpt!r}, memory={eng['memory']}, "
            f"max_seq_len={eng['max_seq_len']}, max_rows={eng['max_rows']}, "
            f"scheduler={sched!r}, kv={kv!r}, executor={exec_name!r}>"
        )

    def submit(self, *args, **kwargs):
        raise TypeError(_DESCRIPTION_ERROR)

    def step(self, *args, **kwargs):
        raise TypeError(_DESCRIPTION_ERROR)

    def step_detailed(self, *args, **kwargs):
        raise TypeError(_DESCRIPTION_ERROR)

    def generate(self, *args, **kwargs):
        raise TypeError(_DESCRIPTION_ERROR)

    def cancel(self, *args, **kwargs):
        raise TypeError(_DESCRIPTION_ERROR)

    def pending(self, *args, **kwargs):
        raise TypeError(_DESCRIPTION_ERROR)

    def info(self, *args, **kwargs):
        raise TypeError(_DESCRIPTION_ERROR)

    def last_outputs(self, *args, **kwargs):
        raise TypeError(_DESCRIPTION_ERROR)

    def trace_status(self, *args, **kwargs):
        raise TypeError(_DESCRIPTION_ERROR)

    def stop_trace(self, *args, **kwargs):
        raise TypeError(_DESCRIPTION_ERROR)


class LocalEngine:
    """In-process engine running on the calling thread; returned by `Engine.start()`.

    Use as a context manager (`with engine.start() as e:`) or call `close()` to release
    device memory deterministically.
    """

    def __init__(self, archive_json: str, *, device: int = 0):
        self._engine = _core.LocalEngine(archive_json, device=device)
        self._deferred = []
        self._closed = False

    def close(self) -> None:
        """Free the engine and its device arena now. Calling `close()` more than once is a no-op."""
        if not self._closed:
            self._closed = True
            self._deferred.clear()
            self._engine.close()

    def __enter__(self) -> "LocalEngine":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def submit(self, prompt: list[int], max_new_tokens: int, stop=(), priority: int = 0, *,
               temperature: float = 0.0, top_p: float = 1.0, top_k: int = 0, min_p: float = 0.0,
               seed: int = 0, top_logprobs: int | None = None, checkpoint_hints: Sequence[int] = ()) -> int:
        """Submit a prompt. Set top_logprobs=0 for the sampled logprob or k for k alternatives.

        checkpoint_hints are absolute token counts where saving the state may help a later
        request resume. The engine rounds them down to its checkpoint grid and saves them
        when space permits.
        """
        return self._engine.submit(prompt, max_new_tokens, stop, priority, temperature=temperature,
                                   top_p=top_p, top_k=top_k, min_p=min_p, seed=seed, top_logprobs=top_logprobs,
                                   checkpoint_hints=checkpoint_hints)

    def step(self) -> list[tuple[int, int | None, str | None]]:
        """Run one scheduling round and return (request id, token, finish reason) events."""
        events = self._engine.step()
        if self._deferred:
            events[:0] = [event[:3] for event in self._deferred]
            self._deferred.clear()
        return events

    def step_detailed(self) -> list[tuple[int, int | None, str | None, tuple[float, list[tuple[int, float]]] | None]]:
        """Return (request id, token, finish reason, logprobs) events from one round.

        When requested for the emitted token, logprobs is (logprob, [(token id, logprob), ...]).
        Other events carry None.
        """
        events = self._engine.step_detailed()
        events[:0] = self._deferred
        self._deferred.clear()
        return events

    def cancel(self, req: int) -> None:
        """Cancel a request. Its completion event is returned by the next step."""
        self._engine.cancel(req)

    def pending(self) -> int:
        return self._engine.pending()

    def trace_status(self) -> dict | None:
        """The capture's state ("armed", "open", "closed") and path; once closed, the counts of
        events written, dropped (a thread's buffer was full) and truncated (over max_bytes), and
        the file size, or the write error."""
        return self._engine.trace_status()

    def stop_trace(self) -> None:
        """Close the capture now; the file is complete when this returns."""
        self._engine.stop_trace()

    def info(self) -> dict:
        """Memory usage, cache units, captured buckets, load report, step counts and checkpoint statistics."""
        return self._engine.info()

    def last_outputs(self) -> dict:
        """Extra named outputs of the last device step, including any bucket padding."""
        try:
            import numpy as np
        except ImportError as e:
            raise ImportError("Install numpy to read debug outputs with LocalEngine.last_outputs()") from e

        dtypes = {"bf16": np.uint16, "f32": np.float32, "i32": np.int32, "f16": np.float16,
                  "i64": np.int64, "i8": np.int8, "u8": np.uint8, "bool": np.bool_}
        outputs = {}
        for name, (shape, dtype, raw) in self._engine.last_outputs().items():
            if dtype not in dtypes:
                raise ValueError(f"unsupported debug output dtype {dtype!r} for {name!r}")
            values = np.frombuffer(raw, dtype=dtypes[dtype])
            if dtype == "bf16":
                values = (values.astype(np.uint32) << 16).view(np.float32)
            outputs[name] = values.reshape(shape)
        return outputs

    def generate(self, prompts: list[list[int]], max_new_tokens: int, stop=()) -> list[list[int]]:
        """Generate in prompt order. Both step methods can retrieve events for other requests."""
        if self._closed:
            raise RuntimeError("engine is closed")
        tokens = []
        active = {}
        deferred = []
        failed = None
        try:
            for prompt in prompts:
                req = self.submit(prompt, max_new_tokens, stop)
                active[req] = []
                tokens.append(active[req])
            while active:
                for event in self.step_detailed():
                    req, token, finish, _ = event
                    if req not in active:
                        deferred.append(event)
                        continue
                    if token is not None:
                        active[req].append(token)
                    if finish is not None:
                        del active[req]
                    if finish == "error":
                        failed = req
            if failed is not None:
                raise RuntimeError(f"sampling failed for request {failed}")
        finally:
            self._deferred.extend(deferred)
            for req in active:
                self.cancel(req)
        return tokens
