"""Run a traced text model on the calling thread."""

import json
import os
from collections.abc import Sequence

from . import _core
from .cache import CacheSpec
from .graph import Graph
from .timeline import Trace


class Engine:
    """Load a traced graph and its checkpoint into a single device arena of `memory` bytes.

    Steps allow up to `max_tokens` tokens (2048) and `max_rows` sequences (64). By default,
    decode captures powers of two through 64 that fit both limits. Pass `decode_buckets=[]`
    for eager execution. Each state group gets `state_units` units (default 4 * max_rows).
    Paged groups split the remaining memory. Prefix caching defaults to enabled on device 0.

    State checkpoints (models with recurrent state, docs/state-checkpoints.md): each request adds
    at most `checkpoints_per_request` (2) of them, at least `checkpoint_spacing` (256) tokens
    apart, counting the one it resumed from. One checkpoint is a whole state unit, so these trade
    State-pool space for how deep later requests resume.

    `trace`: an `oi.Trace` armed once the engine is built; see `trace_status()` and `stop_trace()`.
    """

    def __init__(self, graph: Graph, checkpoint, *, memory: int, max_seq_len: int,
                 trace: Trace | None = None, **kw):
        cache = graph.cache if graph.cache is not None else CacheSpec.build([])
        self._engine = _core.Engine(
            graph.to_json(), cache.to_json(), graph.weights.to_json(), os.fspath(checkpoint),
            memory=memory, max_seq_len=max_seq_len,
            trace=None if trace is None else json.dumps(trace.to_dict()), **kw,
        )
        self._deferred = []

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
            raise ImportError("Install numpy to read debug outputs with Engine.last_outputs()") from e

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
