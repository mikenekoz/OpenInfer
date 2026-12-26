"""`oi.Engine`: the description of an engine, and the ways to run it."""

import copy
import json
import os
import warnings
from collections.abc import Callable, Sequence

from . import _core
from ._serve import run_worker
from .cache import CacheSpec
from .comm import CommGroup, make_groups
from .config import _UNSET, Component, _to_json
from .graph import Graph
from .ops import check_sources
from .placement import ALL, place
from .timeline import Trace


class Engine:
    """A model (a traced graph and its checkpoint) and the components that run it.

    This is only a description: creating one checks everything that needs neither the GPU nor the
    checkpoint's files, and never touches the GPU. Run it with `start()` (in this process), or
    `serve()` (an HTTP server in a worker process); keep it with `save()`.

    - `memory`: bytes of device memory for everything: weights, activations, then the caches.
    - `max_seq_len`: the longest request, prompt and output.
    - `max_tokens` (2048), `max_rows` (64): the most tokens and sequences in one step.
    - `scheduler` (`oi.SplitScheduler()`), `kv` (`oi.KVManager()`), `executor` (`oi.Serial()`): the
      components; `oi.Component(name, ...)` selects any registered one.
    - `trace`: an `oi.Trace`, armed when the engine is ready (building it is not traced).
    - `ranks`: where `oi.serve` puts it: a list of replicas, each the list of its ranks. Not kept by
      `save()`.

    One model on several ranks, such as `ranks=[[0, 1]]`: give a function instead of the graph, which
    makes the graph of each rank, and say who talks to whom:

        def build(groups):                     # called once for each rank of a replica
            return oi.trace(Model(cfg, tp=groups["tp"]), oi.StepInputs(max_blocks=256))

        lm = oi.Engine(build, checkpoint, ranks=[[0, 1]], groups={"tp": 2}, memory=..., max_seq_len=...)

    - `groups`: the size of each group, or its lists of ranks (`{"tp": [[0, 1], [2, 3]]}`), counting
      from 0 within a replica. Sizes make a grid whose product is the number of ranks; ranks next
      to each other are in the first group. `build` gets them as `oi.CommGroup`s, by name.
    - All ranks run every step together, each its own graph; `memory` is what each takes of its GPU.
      Such an engine runs with `oi.serve`.
    - Modules can be given to some of the ranks (`Module.ranks`, `oi.split_layers`). `moves` lists the
      copies from rank to rank that every step then makes: few is what you want.
    """

    def __init__(self, graph: "Graph | Callable[[dict[str, CommGroup]], Graph]", checkpoint, *, memory: int,
                 max_seq_len: int, max_tokens: int = _UNSET, max_rows: int = _UNSET, scheduler: Component = _UNSET,
                 kv: Component = _UNSET, executor: Component = _UNSET, trace: Trace | None = None, ranks=((0,),),
                 groups: dict | None = None):
        self.ranks = _check_ranks(ranks)
        size = len(self.ranks[0])
        if isinstance(graph, Graph):
            if size > 1 or groups:
                raise TypeError("an engine on several ranks takes a function build(groups) that makes each rank's graph")
            graphs = [graph]
        else:
            lists, seen = make_groups(groups, size)
            graphs = [graph(g) for g in seen]
            if wrong := [g for g in graphs if not isinstance(g, Graph)]:
                raise TypeError(f"expected a graph, or a function that returns one, got {wrong[0]!r}")
        placed = [place(g, r, size) for r, g in enumerate(graphs)]
        graphs, self.moves = [g for g, _ in placed], placed[0][1]
        engine = dict(memory=memory, max_seq_len=max_seq_len, max_tokens=max_tokens, max_rows=max_rows,
                      scheduler=scheduler, kv=kv, executor=executor)
        engine = {k: _to_json(k, v) for k, v in engine.items() if v is not _UNSET}
        self._archives = [_resolve({
            "version": _core.ARCHIVE_VERSION,
            "model": {
                "graph": g.data,
                **({} if g.prefill is None else {"prefill": g.prefill.data}),
                "cache": json.loads((g.cache if g.cache is not None else CacheSpec.build([])).to_json()),
                "manifest": json.loads(g.weights.to_json()),
                "checkpoint": os.path.abspath(os.fspath(checkpoint)),
            },
            "engine": engine,
            "trace": None if trace is None else trace.to_dict(),
        }) for g in graphs]
        self._groups = None
        if size > 1:
            if ALL in lists:
                raise ValueError(f"a group cannot be named {ALL!r}: that is the framework's")
            # a group that no op uses would still take the memory of a communicator
            used = {node["comm"] for a in self._archives for g in model_graphs(a) for node in g["nodes"] if "comm" in node}
            lists = {**lists, ALL: [list(range(size))]}
            self._groups = {"world_size": size,
                            "groups": {name: [r for r in rows if len(r) > 1] for name, rows in lists.items() if name in used}}
            _core.check_ranks([json.dumps(a) for a in self._archives], json.dumps(self._groups))

    @property
    def _archive(self) -> dict:
        """Of the first rank."""
        return self._archives[0]

    def _one_rank(self, what: str) -> dict:
        if len(self._archives) > 1:
            raise NotImplementedError(f"{what} is for engines on one rank; run this one with oi.serve(run, name=engine)")
        return self._archive

    @classmethod
    def load(cls, path) -> "Engine":
        """The engine `save()` wrote to `path`, checked again. The graph, the components and their
        parameters come from the file; the op sources and the checkpoint are read from where they
        were."""
        with open(path) as f:
            archive = json.load(f)
        engine = cls._from(archive)
        for graph in model_graphs(archive):
            check_sources(graph)
        saved_by = archive.get("openinfer_version")
        if saved_by not in (None, _core.__version__):
            warnings.warn(f"{os.fspath(path)} was saved by openinfer {saved_by}; this is {_core.__version__}",
                          stacklevel=2)
        return engine

    @classmethod
    def _from(cls, archive: dict) -> "Engine":
        engine = cls.__new__(cls)
        engine._archives = [_resolve(archive)]
        engine._groups, engine.moves = None, []
        engine.ranks = [[0]]
        return engine

    def to_dict(self) -> dict:
        """The whole archive, every default filled in."""
        return copy.deepcopy(self._one_rank("to_dict"))

    def save(self, path, **serve) -> None:
        """Write the engine to `path` as JSON, for `oi.Engine.load` or `python -m openinfer serve`.
        `serve`: settings of `serve()` to keep with it."""
        self._one_rank("save")
        archive = self._with_serve(serve)._archive
        with open(path, "w") as f:
            json.dump(archive, f, indent=1)

    def start(self, *, device: int = 0) -> "LocalEngine":
        """Build the engine in this process, on this thread and GPU `device`."""
        return LocalEngine(json.dumps(self._one_rank("start")), device=_gpu_index(device))

    def serve(self, *, host: str = _UNSET, port: int = _UNSET, served_model_name: str | None = _UNSET,
              sampling_defaults: dict = _UNSET, max_pending: int = _UNSET, timeout: float = _UNSET,
              device: int = 0) -> int:
        """Serve an OpenAI-compatible HTTP API from a worker process on GPU `device` until Ctrl-C /
        SIGTERM; returns the worker's exit code. Settings not given come from the file this engine
        was loaded from, else from the defaults.

        - `host` (0.0.0.0), `port` (8000).
        - `served_model_name`: the `model` clients use (default: the checkpoint directory's name).
        - `sampling_defaults`: `temperature`, `top_p`, `top_k`, `min_p` used when a request does not
          give them; over the checkpoint's `generation_config.json`, over OpenAI's defaults. A graph
          without a sampler serves greedy decoding only.
        - `max_pending` (256): requests in flight at once (more get HTTP 503); `timeout` (600):
          seconds per request.

        A trace's seconds window closes on time even when the server is idle; any open window closes
        when the server stops.
        """
        self._one_rank("serve")
        given = dict(host=host, port=port, served_model_name=served_model_name, sampling_defaults=sampling_defaults,
                     max_pending=max_pending, timeout=timeout)
        return run_worker(json.dumps(self._with_serve(given)._archive), _gpu_index(device))

    def _with_serve(self, settings: dict) -> "Engine":
        given = {"model" if k == "served_model_name" else k: _to_json(k, v)
                 for k, v in settings.items() if v is not _UNSET}
        if not given:
            return self
        return self._from({**self._archive, "serve": {**(self._archive["serve"] or {}), **given}})

    def __repr__(self) -> str:
        return f"<oi.Engine {self._archive['model']['checkpoint']}: {json.dumps(self._archive['engine'])}>"

    def _not_running(self, *args, **kwargs):
        raise TypeError("oi.Engine is a description; call engine.start() for an in-process engine "
                        "or engine.serve() for an HTTP server")

    submit = step = step_detailed = generate = cancel = pending = _not_running
    info = last_outputs = trace_status = stop_trace = _not_running


def model_graphs(archive: dict) -> list[dict]:
    """The graph of an archive's model, and the one for prefill if it has one."""
    model = archive["model"]
    return [model["graph"], *([model["prefill"]] if model.get("prefill") else [])]


def _check_ranks(ranks) -> list[list[int]]:
    out = [list(replica) if isinstance(replica, (list, tuple)) else replica for replica in ranks]
    if not out or any(not isinstance(r, list) or not r or any(not isinstance(x, int) or x < 0 for x in r) for r in out):
        raise ValueError(f"ranks is a list of replicas, each a list of rank numbers, such as [[0], [1]]; got {ranks!r}")
    if any(len(r) != len(out[0]) for r in out):
        raise ValueError(f"every replica needs as many ranks as the others, got {out}")
    return out


def _gpu_index(device: int) -> int:
    # not part of the archive, so nothing has checked it before the engine is built
    if device < 0:
        raise ValueError(f"device must be a GPU index, got {device}")
    return device


def _resolve(archive: dict) -> dict:
    return json.loads(_core.resolve_config(json.dumps(archive)))


class LocalEngine:
    """An engine running in this process, from `oi.Engine.start()`. It stays on the thread that
    started it. Use it as a context manager, or `close()` it, to free its GPU memory."""

    def __init__(self, archive_json: str, *, device: int):
        self._run(_core.LocalEngine(archive_json, device=device), archive_json)

    @classmethod
    def _on(cls, rank, archive_json: str) -> "LocalEngine":
        """An engine sharing `rank` (`_core.Rank`) with stages."""
        engine = cls.__new__(cls)
        engine._run(rank.build_engine(archive_json), archive_json, rank)
        return engine

    def _run(self, engine, archive_json: str, rank=None) -> None:
        self._engine = engine
        self._rank = rank
        self._deferred = []
        # the model's own inputs (`step.input`): name -> dtype
        self._inputs = {t["name"]: t["dtype"] for g in model_graphs(json.loads(archive_json)) for t in g["tensors"]
                        if t["kind"] == "input" and "default" in t}

    def close(self) -> None:
        """Free the engine and its memory now. Any other call fails from here on."""
        self._engine.close()

    def __enter__(self) -> "LocalEngine":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def submit(self, prompt: list[int], max_new_tokens: int, stop=(), priority: int = 0, *,
               temperature: float = 0.0, top_p: float = 1.0, top_k: int = 0, min_p: float = 0.0,
               seed: int = 0, top_logprobs: int | None = None, checkpoint_hints: Sequence[int] = (),
               inputs: dict | None = None) -> int:
        """Submit a prompt. Set top_logprobs=0 for the sampled logprob or k for k alternatives.

        checkpoint_hints are absolute token counts where saving the state may help a later
        request resume. The engine rounds them down to its checkpoint grid and saves them
        when space permits.

        inputs holds values of the model's own inputs (`step.input`) by name, as numpy arrays or
        anything numpy can read: for an input declared `[3, oi.T]` an array of shape
        `[3, len(prompt)]`, for `[oi.B, 4]` one of shape `[4]`. Floats are rounded to the input's
        dtype. An input left out holds its default. With stages (`oi.start`), an input declared
        `[oi.T, ...]` also takes rows of their outputs: `handle.at(tokens)`, or a list of those in
        order of tokens. The request waits for them, without holding up others, and other tokens
        hold the default.
        """
        inputs = inputs or {}
        if unknown := sorted(set(inputs) - set(self._inputs)):
            raise ValueError(f"the model has no input {unknown[0]!r} (its own inputs: {sorted(self._inputs)})")
        inputs = {name: _request_input(name, value, self._inputs[name], self._rank) for name, value in inputs.items()}
        return self._engine.submit(prompt, max_new_tokens, stop, priority, temperature=temperature,
                                   top_p=top_p, top_k=top_k, min_p=min_p, seed=seed, top_logprobs=top_logprobs,
                                   checkpoint_hints=checkpoint_hints, inputs=inputs)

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
        return {name: _to_numpy(dtype, shape, raw)
                for name, (shape, dtype, raw) in self._engine.last_outputs().items()}

    def generate(self, prompts: list[list[int]], max_new_tokens: int, stop=(), *,
                 inputs: Sequence[dict | None] | None = None) -> list[list[int]]:
        """Generate in prompt order. Both step methods can retrieve events for other requests.
        `inputs`: for each prompt, the values of the model's own inputs (see `submit`), or None."""
        if inputs is None:
            inputs = [None] * len(prompts)
        elif len(inputs) != len(prompts):
            raise ValueError(f"{len(prompts)} prompts but inputs for {len(inputs)}")
        tokens = []
        active = {}
        deferred = []
        failed = None
        try:
            for prompt, values in zip(prompts, inputs):
                req = self.submit(prompt, max_new_tokens, stop, inputs=values)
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


def _numpy(what: str):
    try:
        import numpy
    except ImportError as e:
        raise ImportError(f"Install numpy to {what}") from e
    return numpy


def _to_numpy(dtype: str, shape, raw: bytes):
    """A host array from `_core`; bf16 as f32."""
    np = _numpy("read tensors")
    dtypes = {"bf16": np.uint16, "f32": np.float32, "i32": np.int32, "f16": np.float16,
              "i64": np.int64, "i8": np.int8, "u8": np.uint8, "bool": np.bool_}
    if dtype not in dtypes:
        raise ValueError(f"numpy has no type for {dtype}")
    values = np.frombuffer(raw, dtype=dtypes[dtype])
    if dtype == "bf16":
        values = (values.astype(np.uint32) << 16).view(np.float32)
    return values.reshape(shape)


def _request_input(name: str, value, dtype: str, rank):
    """What a request gives for the model's input `name`: an array, or rows of handles, which must be of `rank`,
    the program that the engine is part of."""
    from .stage import Handle, Placement, own_value

    placed = [value] if isinstance(value, Placement) else value
    if isinstance(placed, (list, tuple)) and any(isinstance(p, Placement) for p in placed):
        if not all(isinstance(p, Placement) for p in placed):
            raise TypeError(f"input {name!r}: a list of placements cannot hold anything else")
        return [(own_value(name, p.handle, rank), *run) for p in placed for run in p.runs]
    if isinstance(value, Handle):
        raise TypeError(f"input {name!r}: say which tokens the handle's rows are for, with handle.at(...)")
    return _host_tensor(name, value, dtype)


def _host_tensor(name: str, value, dtype: str) -> tuple[str, list[int], bytes]:
    """`value` as the (dtype, shape, bytes) of input `name`; Rust checks the shape."""
    np = _numpy("give inputs")
    a = np.asarray(value)
    floats = {"f32": np.float32, "f16": np.float16, "bf16": np.float32}
    ints = {"i64": np.int64, "i32": np.int32, "i8": np.int8, "u8": np.uint8, "bool": np.bool_}
    if a.dtype.kind not in ("fiub" if dtype in floats else "iub"):
        raise TypeError(f"input {name!r} is {dtype}, got {a.dtype} values")
    with np.errstate(over="ignore"):
        out = a.astype({**floats, **ints}[dtype], copy=False)
        if dtype in ints and (out != a).any():
            raise ValueError(f"input {name!r} is {dtype}: some values do not fit")
    if dtype != "bf16" or not out.size:
        return dtype, list(a.shape), out.tobytes()
    return dtype, list(a.shape), _core.bf16_from_f32(np.ascontiguousarray(out).reshape(-1).data.cast("B"))
