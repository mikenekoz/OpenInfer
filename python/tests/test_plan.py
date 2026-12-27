"""Per-request deferred planning, validation, retention analysis, and execution (`plan.py` & `program.py`)."""

from __future__ import annotations

import json
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any, Callable, Sequence

import pytest

import openinfer as oi
from openinfer import _core
from openinfer.plan import (
    EngineRef,
    EngineSpec,
    Generation,
    HostRef,
    OpaqueHostRef,
    PlanPlacement,
    RequestPlan,
    StageRef,
    StageSpec,
    ValidatedPlan,
)
from openinfer.program import (
    HostFunction,
    Medium,
    RemoteHandle,
    ServedProgram,
    _Call,
    _HostCall,
    _Runs,
    _ServedEngine,
    _ServedStage,
    generate,
    host,
)

np = pytest.importorskip("numpy")


# ---------------------------------------------------------------------------
# Helpers and test doubles


def _make_entry(
    name: str,
    *,
    chunkable: bool = False,
    positions: str = "append",
    args: Sequence[tuple[str, list, str]] = (),
    step_inputs: Sequence[dict] = (),
    output: tuple[list, str] | None = None,
    next_ids: bool = False,
) -> dict:
    tensors = [
        {"kind": "input", "id": 0, "name": "oi.token_ids", "shape": ["T"], "dtype": "i32"},
        {"kind": "input", "id": 1, "name": "oi.seq_lens", "shape": ["B"], "dtype": "i32"},
    ]
    arg_names = []
    for arg_name, shape, dtype in args:
        arg_names.append(arg_name)
        tensors.append({
            "kind": "input",
            "id": len(tensors),
            "name": arg_name,
            "shape": list(shape),
            "dtype": dtype,
            "default": 0.0 if dtype in ("f32", "f16", "bf16") else 0,
        })
    for spec in step_inputs:
        tensors.append({"kind": "input", "id": len(tensors), **spec})
    outputs = {}
    if output is not None:
        out_shape, out_dtype = output
        tid = len(tensors)
        tensors.append({"kind": "activation", "id": tid, "shape": list(out_shape), "dtype": out_dtype})
        outputs["output"] = tid
    if next_ids:
        tid = len(tensors)
        tensors.append({"kind": "activation", "id": tid, "shape": ["B"], "dtype": "i32"})
        outputs["oi.next_ids"] = tid
    return {
        "name": name,
        "graph": {
            "version": 2,
            "ops": [],
            "tensors": tensors,
            "nodes": [],
            "outputs": outputs,
        },
        "chunkable": chunkable,
        "positions": positions,
        "args": arg_names,
    }


def _make_engine_archive(
    entries: list[dict],
    *,
    max_seq_len: int = 2048,
    max_tokens: int = 256,
    max_rows: int = 16,
) -> dict:
    return {
        "version": 2,
        "model": {
            "entries": entries,
            "cache": {"version": 1, "base_block_size": 16, "groups": []},
            "manifest": {"version": 1, "weights": []},
            "checkpoint": "/tmp/fake-checkpoint",
        },
        "engine": {
            "memory": 1 << 20,
            "max_seq_len": max_seq_len,
            "max_tokens": max_tokens,
            "max_rows": max_rows,
        },
        "trace": None,
        "serve": None,
    }


def _single_entry_archive(
    *,
    name: str = "forward",
    chunkable: bool = True,
    max_seq_len: int = 2048,
    max_tokens: int = 256,
    step_inputs: Sequence[dict] = (),
) -> dict:
    return _make_engine_archive(
        [_make_entry(name, chunkable=chunkable, positions="append", step_inputs=step_inputs, next_ids=True)],
        max_seq_len=max_seq_len,
        max_tokens=max_tokens,
    )


def _three_entry_archive(
    *,
    hidden_dim: int = 64,
    hidden_dtype: str = "bf16",
    max_seq_len: int = 2048,
    max_tokens: int = 256,
    step_inputs: Sequence[dict] = (),
) -> dict:
    return _make_engine_archive(
        [
            _make_entry(
                "read",
                chunkable=True,
                positions="append",
                step_inputs=step_inputs,
                output=(["T", hidden_dim], hidden_dtype),
            ),
            _make_entry(
                "refine",
                chunkable=False,
                positions="reuse",
                args=[("hidden", ["T", hidden_dim], hidden_dtype)],
                next_ids=True,
            ),
            _make_entry("advance", chunkable=False, positions="append", next_ids=True),
        ],
        max_seq_len=max_seq_len,
        max_tokens=max_tokens,
    )


class _OneStage(oi.Module):
    def forward(self, x):
        return x


class _EchoStage(oi.Module):
    def forward(self, x, tag, offsets):
        return {"rows": x, "tag": tag}


class _ExpandStage(oi.Module):
    def forward(self, x):
        return x.view(oi.P * 2, 4)


class _VisionMockStage(oi.Module):
    def forward(self, patches, hw, offsets):
        return patches.view(oi.P, 8)


def _make_stage(tmp_path, module: oi.Module, inputs: dict, *, max_items: int = 64, memory: int = 4 << 20) -> oi.Stage:
    return oi.Stage(oi.trace(module, inputs=inputs), tmp_path, memory=memory, max_items=max_items)


class FakeHostPools:
    """In-process test double for `HostPools` recording every submission."""

    def __init__(self, functions: dict[str, Callable], max_workers: int = 4):
        self._functions = dict(functions)
        self._executor = ThreadPoolExecutor(max_workers=max_workers)
        self._lock = threading.Lock()
        self.submissions: list[tuple[str, tuple, dict]] = []

    def submit(self, name: str, args: tuple, kwargs: dict) -> Future:
        with self._lock:
            self.submissions.append((name, args, kwargs))
        fn = self._functions[name]
        return self._executor.submit(fn, *args, **kwargs)

    def stop(self) -> None:
        self._executor.shutdown(wait=True)

    def __enter__(self) -> "FakeHostPools":
        return self

    def __exit__(self, *exc) -> None:
        self.stop()


class FakeFront:
    """Test double for `_core.Front` recording stage calls and tracking value holds/sharing."""

    def __init__(self, stage_archives: dict[int, dict]):
        self._stages = dict(stage_archives)
        self._lock = threading.Lock()
        self._next_id = 1
        self._handle_digest: dict[int, bytes] = {}
        self._handle_info: dict[int, tuple[list[int], str]] = {}
        self._digest_refs: dict[bytes, int] = {}
        self.calls: list[tuple[int, dict]] = []
        self.released: list[int] = []
        self.on_call: Callable[[int, dict], None] | None = None

    def call(self, part: int, arrays: dict):
        with self._lock:
            self.calls.append((part, arrays))
            if self.on_call is not None:
                self.on_call(part, arrays)
            archive = self._stages[part]
            input_shapes: dict[str, list[int]] = {}
            digest_parts = [f"part:{part}".encode()]
            for name, arg in sorted(arrays.items()):
                digest_parts.append(name.encode())
                if isinstance(arg, tuple) and len(arg) == 3 and isinstance(arg[0], str):
                    dtype, shape, raw = arg
                    input_shapes[name] = list(shape)
                    digest_parts.append(dtype.encode() + b":" + bytes(raw))
                else:
                    value_id, first, rows = arg
                    assert value_id in self._handle_digest, f"stage read released handle {value_id}"
                    base_shape, _ = self._handle_info[value_id]
                    input_shapes[name] = [rows, *base_shape[1:]]
                    digest_parts.append(self._handle_digest[value_id] + f":{first}:{rows}".encode())
            inferred = _core.stage_shapes(json.dumps(archive), input_shapes)
            outputs = []
            for out_name, (shape, dtype) in inferred.items():
                vid = self._next_id
                self._next_id += 1
                digest = b"|".join([*digest_parts, out_name.encode()])
                self._handle_digest[vid] = digest
                self._handle_info[vid] = (list(shape), dtype)
                self._digest_refs[digest] = self._digest_refs.get(digest, 0) + 1
                outputs.append((out_name, vid, list(shape), dtype))
            return outputs

    def release(self, value: int) -> None:
        with self._lock:
            self.released.append(value)
            digest = self._handle_digest.pop(value, None)
            if digest is not None:
                self._digest_refs[digest] -= 1
                if self._digest_refs[digest] == 0:
                    del self._digest_refs[digest]

    def active_handles(self) -> set[int]:
        with self._lock:
            return set(self._handle_digest)

    def digest_refcount(self, value_id: int) -> int:
        with self._lock:
            return self._digest_refs[self._handle_digest[value_id]]


class FakeRequest:
    """Test double for `_core.Request` capturing `generate(...)` or `fail(...)`."""

    def __init__(self, tokens: list[int], media: Sequence[tuple[str, str, bytes]] = (), *, on_generate=None):
        self.tokens = list(tokens)
        self.media = list(media)
        self.generated: tuple[int, list[int], dict, list, str] | None = None
        self.failed: tuple[str, bool] | None = None
        self.done = threading.Event()
        self._on_generate = on_generate

    def generate(self, part: int, tokens: list[int], inputs: dict, keep: list, plan_json: str) -> None:
        if self._on_generate is not None:
            self._on_generate(part, tokens, inputs, keep, plan_json)
        self.generated = (part, tokens, inputs, keep, plan_json)
        self.done.set()

    def fail(self, message: str, bad_request: bool) -> None:
        self.failed = (message, bad_request)
        self.done.set()


def _run_one(run: Callable, parts: dict, req: FakeRequest) -> _Call:
    runs = _Runs(run, parts)
    call = _Call()
    runs._answer(call, req)
    return call


# ---------------------------------------------------------------------------
# 1. Single-entry generate, shorthand, and multi-entry plans


def test_remote_handle_reads_rank_zero_only():
    class Front:
        def read(self, value, done):
            done(np.array([value], dtype=np.int32).tobytes(), None)

        def release(self, value):
            self.released = value

    front = Front()
    handle = RemoteHandle(front, _Call(), 7, [1], "i32")
    assert handle.numpy(rank=0).tolist() == handle.numpy().tolist() == [7]
    with pytest.raises(ValueError, match="one shard"):
        handle.numpy(rank=1)
    handle.release()
    assert front.released == 7


def test_single_entry_generate_and_shorthand():
    archive = _single_entry_archive(name="forward")
    front = FakeFront({})
    parts = {"lm": _ServedEngine(front, 0, "lm", archive)}

    req1 = FakeRequest([10, 20, 30, 40])
    _run_one(lambda p, r: generate(p.lm.forward, r.tokens), parts, req1)
    assert req1.failed is None and req1.generated is not None
    part1, tokens1, inputs1, keep1, plan1 = req1.generated
    assert (part1, tokens1, inputs1, keep1) == (0, [10, 20, 30, 40], {}, [])
    assert json.loads(plan1) == [
        {"entry": 0, "op": "scan", "start": 0, "end": 4, "source": None},
        {"entry": 0, "op": "loop", "start": 0, "end": 0, "source": 0},
    ]

    # Shorthand p.lm.generate(...) expands identically for single-entry models.
    req2 = FakeRequest([10, 20, 30, 40])
    _run_one(lambda p, r: p.lm.generate(r.tokens), parts, req2)
    assert req2.generated == req1.generated

    # Unknown entry raises AttributeError.
    plan = RequestPlan()
    prog = ServedProgram(parts, _Call(), plan)
    with pytest.raises(AttributeError, match="has no entry named 'nope'"):
        _ = prog.lm.nope
    with pytest.raises(TypeError, match="expects an engine entry"):
        generate(prog.lm, [1, 2])

    # Multi-entry engine rejects p.lm.generate(...) shorthand.
    multi = {"lm": _ServedEngine(front, 0, "lm", _three_entry_archive())}
    req3 = FakeRequest([1, 2, 3])
    _run_one(lambda p, r: p.lm.generate(r.tokens), multi, req3)
    assert req3.generated is None and req3.failed is not None
    assert req3.failed[1] is True and "has 3 entries" in req3.failed[0]


def test_three_entry_read_refine_advance_and_retention():
    archive = _three_entry_archive(hidden_dim=64, hidden_dtype="bf16", max_seq_len=2048, max_tokens=256)
    front = FakeFront({})
    parts = {"lm": _ServedEngine(front, 0, "lm", archive)}

    # Long prompt (1000 > 128): refine takes [872, 1000).
    plan = RequestPlan()
    prog = ServedProgram(parts, _Call(), plan)
    tokens = list(range(1000))
    h = prog.lm.read.scan(tokens)
    assert isinstance(h, EngineRef) and h.shape == (1000, 64) and h.dtype == "bf16" and h.positions == (0, 1000)
    tail = h[-128:]
    assert tail.shape == (128, 64) and tail.dtype == "bf16" and tail.positions == (872, 1000)
    first = prog.lm.refine(tail)
    gen = prog.lm.advance.loop(first)
    validated = plan.finalize(gen)
    assert validated.wire_ops == [
        {"entry": 0, "op": "scan", "start": 0, "end": 1000, "source": None},
        {"entry": 1, "op": "call", "start": 872, "end": 1000, "source": 0},
        {"entry": 2, "op": "loop", "start": 0, "end": 0, "source": 1},
    ]
    assert validated.retained_rows(0) == (872, 1000)
    assert validated.retained_rows(1) is None

    # Short prompt (50 < 128): retains all [0, 50).
    plan_short = RequestPlan()
    prog_short = ServedProgram(parts, _Call(), plan_short)
    h_short = prog_short.lm.read.scan(list(range(50)))
    first_short = prog_short.lm.refine(hidden=h_short[-128:])  # keyword arg also supported
    val_short = plan_short.finalize(prog_short.lm.advance.loop(first_short))
    assert val_short.wire_ops == [
        {"entry": 0, "op": "scan", "start": 0, "end": 50, "source": None},
        {"entry": 1, "op": "call", "start": 0, "end": 50, "source": 0},
        {"entry": 2, "op": "loop", "start": 0, "end": 0, "source": 1},
    ]
    assert val_short.retained_rows(0) == (0, 50)

    # Full read (unsliced) retains [0, L) and chained slicing works.
    plan_full = RequestPlan()
    prog_full = ServedProgram(parts, _Call(), plan_full)
    h_full = prog_full.lm.read.scan(list(range(64)))
    val_full = plan_full.finalize(prog_full.lm.advance.loop(prog_full.lm.refine(h_full)))
    assert val_full.retained_rows(0) == (0, 64)

    plan_chain = RequestPlan()
    prog_chain = ServedProgram(parts, _Call(), plan_chain)
    h_c = prog_chain.lm.read.scan(list(range(600)))
    sub = h_c[100:500][-32:]
    assert sub.positions == (468, 500) and sub.shape == (32, 64)
    val_chain = plan_chain.finalize(prog_chain.lm.advance.loop(prog_chain.lm.refine(sub)))
    assert val_chain.wire_ops[1] == {"entry": 1, "op": "call", "start": 468, "end": 500, "source": 0}


def test_multi_consumer_union_chained_reuse_and_unused_state_op():
    archive = _make_engine_archive(
        [
            _make_entry("read", chunkable=True, positions="append", output=(["T", 64], "bf16")),
            _make_entry(
                "aux",
                chunkable=False,
                positions="reuse",
                args=[("hidden", ["T", 64], "bf16")],
                output=(["T", 32], "bf16"),
            ),
            _make_entry(
                "refine",
                chunkable=False,
                positions="reuse",
                args=[("hidden", ["T", 64], "bf16")],
                next_ids=True,
            ),
            _make_entry(
                "refine2",
                chunkable=False,
                positions="reuse",
                args=[("h2", ["T", 32], "bf16")],
                next_ids=True,
            ),
            _make_entry("advance", chunkable=False, positions="append", next_ids=True),
        ],
        max_seq_len=2048,
        max_tokens=256,
    )
    front = FakeFront({})
    parts = {"lm": _ServedEngine(front, 0, "lm", archive)}

    # Unused state-writing op `aux` is preserved in call order, and the gap between slices costs no storage.
    plan = RequestPlan()
    prog = ServedProgram(parts, _Call(), plan)
    h = prog.lm.read.scan(list(range(1000)))
    prog.lm.aux(h[100:200])  # return value ignored, but state side effect must stay
    first = prog.lm.refine(h[-128:])
    val = plan.finalize(prog.lm.advance.loop(first))
    assert val.wire_ops == [
        {"entry": 0, "op": "scan", "start": 0, "end": 1000, "source": None},
        {"entry": 1, "op": "call", "start": 100, "end": 200, "source": 0},
        {"entry": 2, "op": "call", "start": 872, "end": 1000, "source": 0},
        {"entry": 4, "op": "loop", "start": 0, "end": 0, "source": 2},
    ]
    assert val.retention[0] == [(100, 200), (872, 1000)]

    too_big = RequestPlan()
    lm = ServedProgram(parts, _Call(), too_big).lm
    hidden = lm.read.scan(list(range(1000)))
    lm.aux(hidden[:129])
    with pytest.raises(ValueError, match="retained rows"):
        too_big.finalize(lm.advance.loop(lm.refine(hidden[-128:])))

    # Chained reuse: read -> aux(h[-128:]) -> refine2(h2[-32:]) -> advance.loop.
    plan2 = RequestPlan()
    prog2 = ServedProgram(parts, _Call(), plan2)
    h0 = prog2.lm.read.scan(list(range(1000)))
    h1 = prog2.lm.aux(h0[-128:])
    assert h1.positions == (872, 1000) and h1.shape == (128, 32)
    first2 = prog2.lm.refine2(h1[-32:])
    val2 = plan2.finalize(prog2.lm.advance.loop(first2))
    assert val2.wire_ops == [
        {"entry": 0, "op": "scan", "start": 0, "end": 1000, "source": None},
        {"entry": 1, "op": "call", "start": 872, "end": 1000, "source": 0},
        {"entry": 3, "op": "call", "start": 968, "end": 1000, "source": 1},
        {"entry": 4, "op": "loop", "start": 0, "end": 0, "source": 2},
    ]
    assert val2.retained_rows(0) == (872, 1000)
    assert val2.retained_rows(1) == (968, 1000)


def test_non_chunkable_append_call_and_limits():
    archive = _make_engine_archive(
        [
            _make_entry("full", chunkable=False, positions="append", next_ids=True),
            _make_entry("decode", chunkable=False, positions="append", next_ids=True),
        ],
        max_seq_len=32,
        max_tokens=8,
    )
    front = FakeFront({})
    parts = {"lm": _ServedEngine(front, 0, "lm", archive)}

    # Within max_tokens=8: indivisible call succeeds.
    req = FakeRequest([1, 2, 3, 4, 5, 6, 7, 8])
    _run_one(lambda p, r: p.lm.decode.loop(p.lm.full(r.tokens)), parts, req)
    assert req.failed is None and req.generated is not None
    assert json.loads(req.generated[4]) == [
        {"entry": 0, "op": "call", "start": 0, "end": 8, "source": None},
        {"entry": 1, "op": "loop", "start": 0, "end": 0, "source": 0},
    ]

    # Over max_tokens=8: rejected.
    req_big = FakeRequest(list(range(9)))
    _run_one(lambda p, r: p.lm.decode.loop(p.lm.full(r.tokens)), parts, req_big)
    assert req_big.generated is None and req_big.failed is not None
    assert req_big.failed[1] is True and "exceeding max_tokens=8" in req_big.failed[0]

    auto = FakeRequest([1, 2, 3])
    _run_one(lambda p, r: generate(p.lm.full, r.tokens), parts, auto)
    assert [op["op"] for op in json.loads(auto.generated[4])] == ["call", "loop"]

    # Explicit scans still require a chunkable entry.
    req_scan = FakeRequest([1, 2, 3])
    _run_one(lambda p, r: p.lm.full.loop(p.lm.full.scan(r.tokens)), parts, req_scan)
    assert req_scan.generated is None and req_scan.failed is not None
    assert req_scan.failed[1] is True and "not chunkable" in req_scan.failed[0]


# ---------------------------------------------------------------------------
# 2. Invalid plans MUST submit zero host and zero stage calls


def test_loop_without_checkpoint_slots_cannot_start_a_shared_prompt(tmp_path):
    state = oi.CacheGroup.state("ssm", checkpoint_align=4)

    class Model(oi.Module):
        def __init__(self):
            self.ssm = state.entry(s=oi.CachePart([1], oi.i32))

        @oi.entry(chunkable=True)
        def read(self, step):
            return {**self.advance(step), "ckpt": step.state(state).ckpt_slots}

        @oi.entry(prefix_cache=True)
        def advance(self, step):
            return {"oi.next_ids": step.seq_lens, "live": step.state(state).out_slots}

    lm = oi.Engine(Model(), tmp_path, memory=2 << 20, max_seq_len=16)
    stage = _make_stage(tmp_path, _OneStage(), {"x": oi.Input([oi.P, 2], oi.f32)})
    front = FakeFront({0: stage._archive})
    with FakeHostPools({"prep": lambda n: np.zeros((n, 2), np.float32)}) as pools:
        parts = {
            "prep": _HostCall(pools, "prep", out=lambda n: oi.Input([n, 2], oi.f32)),
            "enc": _ServedStage(front, 0, "enc", stage._archive),
            "lm": _ServedEngine(front, 1, "lm", lm._archive),
        }

        def run(p, r):
            p.enc(x=p.prep(2))
            return oi.generate(p.lm.advance, r.tokens)

        req = FakeRequest([1, 2, 3])
        _run_one(run, parts, req)
        assert req.failed and "ckpt_slots" in req.failed[0]
        assert pools.submissions == [] and front.calls == []
        req = FakeRequest([1, 2, 3])
        _run_one(lambda p, r: p.lm.advance.loop(p.lm.read.scan(r.tokens)), parts, req)
        assert req.generated and req.failed is None


def test_invalid_plans_zero_submissions(tmp_path):
    stage = _make_stage(tmp_path, _OneStage(), {"x": oi.Input([oi.P, 2], oi.f32)}, max_items=16)
    media_input = {"name": "media", "shape": ["T", 2], "dtype": "f32", "default": 0.0}
    lm_archive = _make_engine_archive(
        [
            _make_entry("read", chunkable=True, positions="append", step_inputs=[media_input], output=(["T", 4], "bf16")),
            _make_entry("read_no_chunk", chunkable=False, positions="append", next_ids=True),
            _make_entry("refine", chunkable=False, positions="reuse", args=[("hidden", ["T", 4], "bf16")], next_ids=True),
            _make_entry("bad_dim", chunkable=False, positions="reuse", args=[("hidden", ["T", 8], "bf16")], next_ids=True),
            _make_entry("bad_dtype", chunkable=False, positions="reuse", args=[("hidden", ["T", 4], "f32")], next_ids=True),
            _make_entry("advance", chunkable=False, positions="append", next_ids=True),
        ],
        max_seq_len=16,
        max_tokens=4,
    )
    lm2_archive = _single_entry_archive(name="forward", max_seq_len=16, max_tokens=4)

    def make_arr(n):
        return np.zeros((n, 2), np.float32)

    bad_runs: list[tuple[str, Callable, list[int], bool]] = [
        (
            "raise on last line",
            lambda p, r: (_ for _ in ()).throw(ValueError("client mistake")),
            [1, 2, 3, 4],
            True,
        ),
        ("return None", lambda p, r: None, [1, 2, 3, 4], False),
        ("return EngineRef without loop", lambda p, r: p.lm.read.scan(r.tokens), [1, 2, 3, 4], False),
        (
            "loop consumes entry without oi.next_ids",
            lambda p, r: p.lm.advance.loop(p.lm.read.scan(r.tokens)),
            [1, 2, 3, 4],
            True,
        ),
        (
            "loop consumes a slice",
            lambda p, r: p.lm.advance.loop(p.lm.read.scan(r.tokens)[-2:]),
            [1, 2, 3, 4],
            True,
        ),
        (
            "engine call after loop",
            lambda p, r: (
                (h := p.lm.read.scan(r.tokens)),
                (gen := p.lm.advance.loop(p.lm.refine(h[-2:]))),
                p.lm.refine(h[-2:]),
                gen,
            )[-1],
            [1, 2, 3, 4],
            True,
        ),
        (
            "two loops",
            lambda p, r: (
                (first := p.lm.refine(p.lm.read.scan(r.tokens)[-2:])),
                p.lm.advance.loop(first),
                p.lm.advance.loop(first),
            )[-1],
            [1, 2, 3, 4],
            True,
        ),
        (
            "two engines in one request",
            lambda p, r: (p.lm.read.scan(r.tokens), p.lm2.generate(r.tokens))[-1],
            [1, 2, 3, 4],
            True,
        ),
        (
            "prompt >= max_seq_len",
            lambda p, r: p.lm.advance.loop(p.lm.refine(p.lm.read.scan(r.tokens)[-2:])),
            list(range(16)),
            True,
        ),
        (
            "empty prompt",
            lambda p, r: p.lm.advance.loop(p.lm.refine(p.lm.read.scan(r.tokens)[-2:])),
            [],
            True,
        ),
        (
            "reuse exceeds max_tokens",
            lambda p, r: p.lm.advance.loop(p.lm.refine(p.lm.read.scan(r.tokens)[-6:])),
            list(range(10)),
            True,
        ),
        (
            "reuse empty slice",
            lambda p, r: p.lm.advance.loop(p.lm.refine(p.lm.read.scan(r.tokens)[2:2])),
            [1, 2, 3, 4],
            True,
        ),
        (
            "scan on non-chunkable",
            lambda p, r: p.lm.advance.loop(p.lm.read_no_chunk.scan(r.tokens)),
            [1, 2, 3, 4],
            True,
        ),
        (
            "scan on reuse entry",
            lambda p, r: p.lm.advance.loop(p.lm.refine.scan(p.lm.read.scan(r.tokens)[-2:])),
            [1, 2, 3, 4],
            True,
        ),
        (
            "hidden shape mismatch",
            lambda p, r: p.lm.advance.loop(p.lm.bad_dim(p.lm.read.scan(r.tokens)[-2:])),
            [1, 2, 3, 4],
            True,
        ),
        (
            "hidden dtype mismatch",
            lambda p, r: p.lm.advance.loop(p.lm.bad_dtype(p.lm.read.scan(r.tokens)[-2:])),
            [1, 2, 3, 4],
            True,
        ),
        (
            "reuse entry used as loop",
            lambda p, r: p.lm.refine.loop(p.lm.refine(p.lm.read.scan(r.tokens)[-2:])),
            [1, 2, 3, 4],
            True,
        ),
        (
            "loop entry without oi.next_ids",
            lambda p, r: p.lm.read.loop(p.lm.refine(p.lm.read.scan(r.tokens)[-2:])),
            [1, 2, 3, 4],
            True,
        ),
        (
            "duplicate prompt append",
            lambda p, r: (
                (h := p.lm.read.scan(r.tokens)),
                p.lm.read_no_chunk(r.tokens),
                p.lm.advance.loop(p.lm.refine(h[-2:])),
            )[-1],
            [1, 2, 3, 4],
            True,
        ),
        (
            "unknown step.input",
            lambda p, r: p.lm.advance.loop(p.lm.refine(p.lm.read.scan(r.tokens, bogus=1)[-2:])),
            [1, 2, 3, 4],
            True,
        ),
        (
            "placement out of prompt bounds",
            lambda p, r: (
                (x := p.prep(3)),
                (enc := p.enc(x=x)),
                p.lm.advance.loop(p.lm.refine(p.lm.read.scan(r.tokens, media=enc.at(2))[-2:])),
            )[-1],
            [1, 2, 3, 4],
            True,
        ),
        (
            "overlapping placements",
            lambda p, r: (
                (x := p.prep(2)),
                (a := p.enc(x=x)),
                (b := p.enc(x=x)),
                p.lm.advance.loop(p.lm.refine(p.lm.read.scan(r.tokens, media=[a.at(0), b.at(1)])[-2:])),
            )[-1],
            [1, 2, 3, 4, 5],
            True,
        ),
    ]

    with FakeHostPools({"prep": make_arr}) as pools:
        for label, tail_fn, tokens, expect_bad_request in bad_runs:
            pools.submissions.clear()
            front = FakeFront({0: stage._archive})
            parts = {
                "prep": _HostCall(pools, "prep", out=lambda n: oi.Input([n, 2], oi.f32)),
                "enc": _ServedStage(front, 0, "enc", stage._archive),
                "lm": _ServedEngine(front, 1, "lm", lm_archive),
                "lm2": _ServedEngine(front, 2, "lm2", lm2_archive),
            }

            def run(p, r):
                # Declare CPU host and GPU stage work BEFORE triggering the error.
                arr = p.prep(2)
                _ = p.enc(x=arr)
                return tail_fn(p, r)

            req = FakeRequest(tokens)
            _run_one(run, parts, req)
            assert req.generated is None, f"{label}: unexpectedly succeeded"
            assert req.failed is not None and req.failed[1] is expect_bad_request, f"{label}: got {req.failed}"
            assert pools.submissions == [], f"{label}: host was submitted despite invalid plan"
            assert front.calls == [], f"{label}: stage was submitted despite invalid plan"


# ---------------------------------------------------------------------------
# 3. Unevaluated value guards and cross-request isolation


def test_unevaluated_guards_and_cross_request_refs(tmp_path):
    stage = _make_stage(tmp_path, _OneStage(), {"x": oi.Input([oi.P, 2], oi.f32)}, max_items=16)
    media_input = {"name": "media", "shape": ["T", 2], "dtype": "f32", "default": 0.0}
    lm_archive = _three_entry_archive(hidden_dim=4, step_inputs=[media_input])

    with FakeHostPools({"prep": lambda n: np.zeros((n, 2), np.float32)}) as pools:
        front = FakeFront({0: stage._archive})
        parts = {
            "prep": _HostCall(pools, "prep", out=lambda n: oi.Input([n, 2], oi.f32)),
            "enc": _ServedStage(front, 0, "enc", stage._archive),
            "lm": _ServedEngine(front, 1, "lm", lm_archive),
        }

        plan_a = RequestPlan()
        pa = ServedProgram(parts, _Call(), plan_a)
        host_a = pa.prep(2)
        stage_a = pa.enc(x=host_a)
        place_a = stage_a.at(0)
        eng_a = pa.lm.read.scan([1, 2, 3, 4], media=place_a)
        first_a = pa.lm.refine(eng_a[-2:])
        gen_a = pa.lm.advance.loop(first_a)

        # Guards against truth-testing, iterating, numpy reading, scalar conversion inside run().
        for ref in (host_a, stage_a, eng_a, first_a, gen_a):
            with pytest.raises(TypeError, match="truth value"):
                bool(ref)
            with pytest.raises(TypeError, match="iterate"):
                iter(ref)
            with pytest.raises(TypeError, match=r"\.numpy\(\)"):
                ref.numpy()
            with pytest.raises(TypeError, match="numpy array"):
                np.asarray(ref)
            with pytest.raises(TypeError, match="int"):
                int(ref)
            with pytest.raises(TypeError, match="float"):
                float(ref)

        # Cross-request references are rejected immediately, with 0 submissions.
        plan_b = RequestPlan()
        pb = ServedProgram(parts, _Call(), plan_b)
        with pytest.raises(ValueError, match="another request"):
            pb.prep(host_a)
        with pytest.raises(ValueError, match="another request"):
            pb.enc(x=host_a)
        with pytest.raises(ValueError, match="another request"):
            pb.enc(x=stage_a)
        with pytest.raises(ValueError, match="another request"):
            pb.lm.read.scan([1, 2, 3, 4], media=place_a)
        with pytest.raises(ValueError, match="another request"):
            pb.lm.refine(eng_a[-2:])
        with pytest.raises(ValueError, match="another request"):
            pb.lm.advance.loop(first_a)
        with pytest.raises(ValueError, match="another request"):
            plan_b.finalize(gen_a)

        assert pools.submissions == []
        assert front.calls == []


# ---------------------------------------------------------------------------
# 4. oi.host: single Input, dict Input, without out, and runtime validation


def test_host_single_dict_and_no_out(tmp_path):
    # Constructor validation.
    with pytest.raises(TypeError, match="takes a function"):
        host(3)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="positive"):
        host(len, workers=0)
    with pytest.raises(TypeError, match="out must be a callable"):
        host(len, out=123)  # type: ignore[arg-type]
    assert isinstance(HostFunction(len, 2), HostFunction)  # positional (function, workers) kept for media.py
    h_spec = host(len, out=lambda x: oi.Input([2], oi.i32), workers=2)
    assert h_spec.workers == 2 and callable(h_spec.out)

    stage = _make_stage(
        tmp_path,
        _EchoStage(),
        {"x": oi.Input([oi.P, 2], oi.bf16), "tag": oi.Input([oi.B], oi.i32), "offsets": oi.CallOffsets()},
        max_items=16,
    )
    engine_archive = _single_entry_archive(
        step_inputs=[
            {"name": "media", "shape": ["T", 2], "dtype": "bf16", "default": 0.0},
            {"name": "pos", "shape": [3, "T"], "dtype": "i32", "default": 0},
        ],
    )

    side_effects: list[str] = []

    def decode_single(n):
        return np.arange(2 * n, dtype=np.float32).reshape(n, 2)

    def decode_dict(n):
        return {
            "patches": np.ones((n, 2), dtype=np.float32),
            "tags": np.arange(n, dtype=np.int32),
            "pos": np.zeros((3, n), dtype=np.int32),
        }

    def audit(tag):
        side_effects.append(tag)
        return f"audited:{tag}"

    def consume_opaque(val):
        side_effects.append(f"got:{val}")
        return np.zeros((2, 2), dtype=np.float32)

    with FakeHostPools(
        {"single": decode_single, "multi": decode_dict, "audit": audit, "consume": consume_opaque}
    ) as pools:
        front = FakeFront({0: stage._archive})
        parts = {
            "single": _HostCall(pools, "single", out=lambda n: oi.Input([n, 2], oi.bf16)),
            "multi": _HostCall(
                pools,
                "multi",
                out=lambda n: {
                    "patches": oi.Input([n, 2], oi.f32),  # f32 host ref accepted by bf16 stage input
                    "tags": oi.Input([n], oi.i32),
                    "pos": oi.Input([3, n], oi.i32),
                },
            ),
            "audit": _HostCall(pools, "audit", out=None),
            "consume": _HostCall(pools, "consume", out=lambda _x: oi.Input([2, 2], oi.bf16)),
            "enc": _ServedStage(front, 0, "enc", stage._archive),
            "lm": _ServedEngine(front, 1, "lm", engine_archive),
        }

        # Single plain oi.Input + dict oi.Input + int indexing for [B] stage input + host ref to engine + no-out chain.
        def run(p, req):
            a = p.single(4)
            assert isinstance(a, HostRef) and a.shape == (4, 2) and a.dtype == "bf16" and len(a) == 4
            d = p.multi(4)
            assert set(d) == {"patches", "tags", "pos"}
            op_res = p.audit("ok")
            assert isinstance(op_res, OpaqueHostRef)
            chained = p.consume(op_res)
            enc1 = p.enc(x=a[1:3], tag=d["tags"][2])["rows"]
            enc2 = p.enc(x=d["patches"][:1], tag=d["tags"][0])["rows"]
            enc3 = p.enc(x=chained, tag=0)["rows"]
            assert enc1.shape == (2, 2) and enc2.shape == (1, 2) and enc3.shape == (2, 2)
            return p.lm.generate(
                [1, 2, 3, 4],
                media=[enc2.at(0), enc1.at(1), enc3[:1].at(3)],
                pos=d["pos"],
            )

        req = FakeRequest([1, 2, 3, 4])
        _run_one(run, parts, req)
        assert req.failed is None and req.generated is not None
        assert side_effects == ["ok", "got:audited:ok"]
        part, tokens, given, keep, _ = req.generated
        assert part == 1 and tokens == [1, 2, 3, 4] and len(keep) == 3
        assert given["pos"][:2] == ("i32", [3, 4])
        assert len(given["media"]) == 3
        # Check token offsets: enc2 at 0 (len 1), enc1 at 1 (len 2), enc3[:1] at 3 (len 1).
        assert [(tok, row, n) for _, tok, row, n in given["media"]] == [(0, 0, 1), (1, 0, 2), (3, 0, 1)]
        # Unused "tag" outputs from all 3 Echo calls were released immediately.
        assert len(front.active_handles()) == 3
        for h in keep:
            h.release()
        assert front.active_handles() == set()

        # Opaque host ref without `out`: no eager execution; inspecting or passing to stage/engine raises clear TypeError.
        side_effects.clear()
        plan = RequestPlan()
        prog = ServedProgram(parts, _Call(), plan)
        op_ref = prog.audit("never-runs")
        assert side_effects == []  # never ran eagerly!
        with pytest.raises(TypeError, match="truth value"):
            bool(op_ref)
        for action in (
            lambda: op_ref.shape,
            lambda: op_ref.dtype,
            lambda: len(op_ref),
            lambda: op_ref[0:1],
            lambda: op_ref.at(0),
            lambda: prog.enc(x=op_ref, tag=0),
            lambda: plan.finalize(prog.lm.generate([1, 2], pos=op_ref)),
        ):
            with pytest.raises(TypeError, match="no 'out' shape specification"):
                action()
        assert side_effects == []

        # Host `out` returning symbolic dims, empty dict, or bad types fails at plan time.
        bad_outs = [
            (lambda: oi.Input([oi.P, 2], oi.f32), ValueError, "concrete"),
            (lambda: {}, ValueError, "non-empty"),
            (lambda: {"a": [2, 2]}, TypeError, "oi.Input"),
            (lambda: {1: oi.Input([2], oi.f32)}, TypeError, "strings"),
            (lambda: "nope", TypeError, "oi.Input or dict"),
        ]
        for out_fn, err, match in bad_outs:
            bad_part = _HostCall(pools, "single", out=out_fn)
            p_bad = ServedProgram({"bad": bad_part}, _Call(), RequestPlan())
            with pytest.raises(err, match=match):
                p_bad.bad()


def test_host_runtime_output_validation_blocks_downstream(tmp_path):
    stage = _make_stage(tmp_path, _OneStage(), {"x": oi.Input([oi.P, 2], oi.f32)}, max_items=16)
    engine_archive = _single_entry_archive(
        step_inputs=[{"name": "media", "shape": ["T", 2], "dtype": "f32", "default": 0.0}],
    )

    cases = [
        ("wrong shape", lambda: {"x": np.zeros((3, 2), np.float32)}, "expected shape"),
        ("wrong dtype", lambda: {"x": np.zeros((2, 2), np.float64)}, "expected dtype"),
        ("missing key", lambda: {}, "missing declared output"),
        ("extra key", lambda: {"x": np.zeros((2, 2), np.float32), "y": np.zeros((1,), np.float32)}, "unexpected output"),
        ("not a dict", lambda: np.zeros((2, 2), np.float32), "expected dict"),
        ("not an array", lambda: {"x": [[1.0, 2.0], [3.0, 4.0]]}, "expected numpy array"),
    ]
    for label, fn, match in cases:
        with FakeHostPools({"prep": fn}) as pools:
            front = FakeFront({0: stage._archive})
            parts = {
                "prep": _HostCall(pools, "prep", out=lambda: {"x": oi.Input([2, 2], oi.f32)}),
                "enc": _ServedStage(front, 0, "enc", stage._archive),
                "lm": _ServedEngine(front, 1, "lm", engine_archive),
            }
            req = FakeRequest([1, 2, 3])
            _run_one(lambda p, r: p.lm.generate(r.tokens, media=p.enc(x=p.prep()["x"]).at(0)), parts, req)
            assert req.generated is None, label
            assert req.failed is not None and req.failed[1] is True and match in req.failed[0], (label, req.failed)
            assert front.calls == [], f"{label}: stage ran despite invalid CPU output"

    # Single-output host returning a dict fails cleanly before stage.
    with FakeHostPools({"prep": lambda: {"x": np.zeros((2, 2), np.float32)}}) as pools:
        front = FakeFront({0: stage._archive})
        parts = {
            "prep": _HostCall(pools, "prep", out=lambda: oi.Input([2, 2], oi.f32)),
            "enc": _ServedStage(front, 0, "enc", stage._archive),
            "lm": _ServedEngine(front, 1, "lm", engine_archive),
        }
        req = FakeRequest([1, 2, 3])
        _run_one(lambda p, r: p.lm.generate(r.tokens, media=p.enc(x=p.prep()).at(0)), parts, req)
        assert req.generated is None and req.failed is not None and "got dict" in req.failed[0]
        assert front.calls == []


# ---------------------------------------------------------------------------
# 5. Stage chains, real `_core.stage_shapes`, slicing, and deferred `.at()`


def test_stage_chains_slicing_and_real_stage_shapes(tmp_path):
    echo = _make_stage(
        tmp_path,
        _EchoStage(),
        {"x": oi.Input([oi.P, 8], oi.f32), "tag": oi.Input([oi.B], oi.i32), "offsets": oi.CallOffsets()},
        max_items=8,
    )
    expand = _make_stage(tmp_path, _ExpandStage(), {"x": oi.Input([oi.P, 8], oi.f32)}, max_items=8)
    engine_archive = _single_entry_archive(
        step_inputs=[{"name": "media", "shape": ["T", 4], "dtype": "f32", "default": 0.0}],
    )
    front = FakeFront({0: echo._archive, 1: expand._archive})
    parts = {
        "echo": _ServedStage(front, 0, "echo", echo._archive),
        "expand": _ServedStage(front, 1, "expand", expand._archive),
        "lm": _ServedEngine(front, 2, "lm", engine_archive),
    }

    def run(p, req):
        out1 = p.echo(x=np.arange(5 * 8, dtype=np.float32).reshape(5, 8), tag=7)
        assert isinstance(out1, dict) and set(out1) == {"rows", "tag"}
        assert out1["rows"].shape == (5, 8) and out1["tag"].shape == (1,) and out1["tag"].dtype == "i32"
        # Pass contiguous slice of stage1 into shape-doubling stage2 ([3, 8] -> [6, 4]).
        out2 = p.expand(x=out1["rows"][1:4])
        assert isinstance(out2, StageRef) and out2.shape == (6, 4) and out2.dtype == "f32"
        # Non-consecutive `.at([...])` on a slice of out2.
        placed = out2[1:5].at([2, 3, 7, 8])
        assert isinstance(placed, PlanPlacement) and placed.runs == [(2, 1, 2), (7, 3, 2)]
        return generate(p.lm.forward, req.tokens, media=placed)

    req = FakeRequest(list(range(12)))
    _run_one(run, parts, req)
    assert req.failed is None and req.generated is not None
    _, _, given, keep, _ = req.generated
    assert len(front.calls) == 2
    # Stage2 received (value_id_of_echo_rows, first=1, rows=3).
    assert front.calls[1][0] == 1 and front.calls[1][1]["x"][1:] == (1, 3)
    # Engine keeps ONLY out2's handle; echo's "rows" and "tag" were already released.
    assert len(keep) == 1 and front.active_handles() == {keep[0]._value}
    vid = keep[0]._value
    assert given["media"] == [(vid, 2, 1, 2), (vid, 7, 3, 2)]
    keep[0].release()
    assert front.active_handles() == set()

    # Stage validation errors fail at plan time (0 calls submitted to front).
    front.calls.clear()
    prog = ServedProgram(parts, _Call(), RequestPlan())
    with pytest.raises(ValueError, match="1..=8 items"):
        prog.expand(x=np.zeros((9, 8), np.float32))
    with pytest.raises(ValueError, match="no input 'bad'"):
        prog.expand(x=np.zeros((2, 8), np.float32), bad=1)
    with pytest.raises(ValueError, match='"tag" is missing'):
        prog.echo(x=np.zeros((2, 8), np.float32))
    h_rows = prog.echo(x=np.zeros((2, 8), np.float32), tag=1)["rows"]
    h_tag = prog.echo(x=np.zeros((2, 8), np.float32), tag=1)["tag"]
    with pytest.raises(ValueError, match="one value per call"):
        prog.echo(x=h_rows, tag=h_tag)
    with pytest.raises(ValueError, match="got i32"):
        prog.expand(x=h_tag)
    with pytest.raises(TypeError, match="consecutive rows"):
        _ = h_rows[::2]
    with pytest.raises(TypeError, match="consecutive rows"):
        _ = h_rows[0]
    with pytest.raises(ValueError, match="cannot place 0 rows"):
        h_rows[1:1].at(0)
    with pytest.raises(ValueError, match="increasing and not negative"):
        h_rows.at([2, 1])
    with pytest.raises(TypeError, match="integers"):
        h_rows.at([0.5, 1.5])
    assert front.calls == []


# ---------------------------------------------------------------------------
# 6. Section F: Video metadata planning before pixel decoding


def test_video_metadata_pipeline_deferred_decoding(tmp_path):
    # 32 frames, 16 groups of 1024 items each => 16,384 visual feature tokens.
    vision = _make_stage(
        tmp_path,
        _VisionMockStage(),
        {
            "patches": oi.Input([oi.P, 2, 4], oi.bf16),
            "hw": oi.Input([oi.P, 2, 2], oi.i32),
            "offsets": oi.CallOffsets(),
        },
        max_items=2048,
        memory=16 << 20,
    )
    lm_archive = _single_entry_archive(
        max_seq_len=20000,
        max_tokens=2048,
        step_inputs=[{"name": "media", "shape": ["T", 8], "dtype": "bf16", "default": 0.0}],
    )

    class VideoSpec:
        def __init__(self, n_groups: int, items_per_group: int):
            self.groups = [slice(i * items_per_group, (i + 1) * items_per_group) for i in range(n_groups)]
            self.total = n_groups * items_per_group

    decode_count = 0

    def decode_video(medium: Medium, spec: VideoSpec):
        nonlocal decode_count
        decode_count += 1
        assert isinstance(medium, Medium) and medium.kind == "video"
        return {
            "patches": np.zeros((spec.total, 2, 4), dtype=np.float32),
            "hw": np.zeros((spec.total, 2, 2), dtype=np.int32),
        }

    def decode_out(_medium: Medium, spec: VideoSpec):
        return {
            "patches": oi.Input([spec.total, 2, 4], oi.bf16),
            "hw": oi.Input([spec.total, 2, 2], oi.i32),
        }

    def run(p, req):
        spec = VideoSpec(16, 1024)
        frames = p.decode(req.media[0], spec)
        features = [p.vision(patches=frames["patches"][g], hw=frames["hw"][g]) for g in spec.groups]
        # All 16 group output lengths are known before decoding or GPU execution!
        lengths = [x.shape[0] for x in features]
        assert lengths == [1024] * 16
        assert decode_count == 0
        assert front.calls == []
        # Lay out prompt with a separator token before each group.
        tokens = [1]
        starts = []
        for n in lengths:
            tokens.append(2)
            starts.append(len(tokens))
            tokens.extend([99] * n)
        tokens.append(3)
        media = [x.at(s) for x, s in zip(features, starts, strict=True)]
        return generate(p.lm.forward, tokens, media=media)

    with FakeHostPools({"decode": decode_video}) as pools:
        front = FakeFront({0: vision._archive})
        parts = {
            "decode": _HostCall(pools, "decode", out=decode_out),
            "vision": _ServedStage(front, 0, "vision", vision._archive),
            "lm": _ServedEngine(front, 1, "lm", lm_archive),
        }
        req = FakeRequest([99], media=[("video", "video/mp4", b"fake-bytes")])
        _run_one(run, parts, req)
        assert req.failed is None and req.generated is not None
        assert decode_count == 1
        assert len(front.calls) == 16
        part, tokens, given, keep, plan_json = req.generated
        assert part == 1 and len(tokens) == 1 + 16 * (1 + 1024) + 1
        assert len(keep) == 16 and len(given["media"]) == 16
        assert [row for _, _, row, _ in given["media"]] == [0] * 16
        assert [length for _, _, _, length in given["media"]] == [1024] * 16
        assert sum(length for _, _, _, length in given["media"]) == 16384
        assert json.loads(plan_json) == [
            {"entry": 0, "op": "scan", "start": 0, "end": len(tokens), "source": None},
            {"entry": 0, "op": "loop", "start": 0, "end": 0, "source": 0},
        ]
        for h in keep:
            h.release()
        assert front.active_handles() == set()

    # Bad tail video (decoded shorter than planned): fails cleanly, 0 stage calls.
    def bad_decode(_medium: Medium, spec: VideoSpec):
        return {
            "patches": np.zeros((spec.total - 1024, 2, 4), dtype=np.float32),
            "hw": np.zeros((spec.total, 2, 2), dtype=np.int32),
        }

    decode_count = 0
    with FakeHostPools({"decode": bad_decode}) as pools:
        front = FakeFront({0: vision._archive})
        parts = {
            "decode": _HostCall(pools, "decode", out=decode_out),
            "vision": _ServedStage(front, 0, "vision", vision._archive),
            "lm": _ServedEngine(front, 1, "lm", lm_archive),
        }
        req_bad = FakeRequest([99], media=[("video", "video/mp4", b"corrupt")])
        _run_one(run, parts, req_bad)
        assert req_bad.generated is None and req_bad.failed is not None
        assert req_bad.failed[1] is True and "expected shape" in req_bad.failed[0]
        assert front.calls == []


# ---------------------------------------------------------------------------
# 7. Parallel host execution, failure isolation, cancellation, shared handles


def test_parallel_host_execution_and_failure_cleanup(tmp_path):
    stage = _make_stage(tmp_path, _OneStage(), {"x": oi.Input([oi.P, 2], oi.f32)}, max_items=16)
    lm_archive = _single_entry_archive(
        step_inputs=[
            {"name": "media", "shape": ["T", 2], "dtype": "f32", "default": 0.0},
            {"name": "extra", "shape": ["T", 2], "dtype": "f32", "default": 0.0},
        ],
    )

    # Barrier proves two independent host ops run in parallel!
    barrier = threading.Barrier(2, timeout=5)

    def parallel_host(val):
        barrier.wait()
        return np.full((2, 2), val, dtype=np.float32)

    with FakeHostPools({"h": parallel_host}, max_workers=4) as pools:
        front = FakeFront({0: stage._archive})
        parts = {
            "h": _HostCall(pools, "h", out=lambda _v: oi.Input([2, 2], oi.f32)),
            "enc": _ServedStage(front, 0, "enc", stage._archive),
            "lm": _ServedEngine(front, 1, "lm", lm_archive),
        }

        def run(p, r):
            a = p.h(1.0)
            b = p.h(2.0)
            return p.lm.generate(r.tokens, media=p.enc(x=a).at(0), extra=b)

        req = FakeRequest([1, 2])
        _run_one(run, parts, req)
        assert req.failed is None and req.generated is not None
        for h in req.generated[3]:
            h.release()
        assert front.active_handles() == set()

    # Host failure releases handles already created by an independent stage call!
    def failing_host(should_fail):
        if should_fail:
            raise ValueError("host exploded")
        return np.ones((2, 2), np.float32)

    with FakeHostPools({"h": failing_host}, max_workers=2) as pools:
        front = FakeFront({0: stage._archive})
        parts = {
            "h": _HostCall(pools, "h", out=lambda _f: oi.Input([2, 2], oi.f32)),
            "enc": _ServedStage(front, 0, "enc", stage._archive),
            "lm": _ServedEngine(front, 1, "lm", lm_archive),
        }

        def run_with_independent_stage(p, r):
            # Independent literal stage submits before failing host finishes.
            s = p.enc(x=np.zeros((2, 2), np.float32))
            e = p.h(r.tokens[0] == 1)
            return p.lm.generate(r.tokens, media=s.at(0), extra=e)

        req_fail = FakeRequest([1, 2])
        _run_one(run_with_independent_stage, parts, req_fail)
        assert req_fail.generated is None and req_fail.failed == ("host exploded", True)
        assert len(front.calls) == 1
        assert front.active_handles() == set()  # stage handle was released!

        # Other request still succeeds cleanly.
        req_ok = FakeRequest([0, 2])
        _run_one(run_with_independent_stage, parts, req_ok)
        assert req_ok.failed is None and req_ok.generated is not None
        for h in req_ok.generated[3]:
            h.release()
        assert front.active_handles() == set()

    # If `request.generate(...)` itself raises, all `keep` handles are released.
    front = FakeFront({0: stage._archive})
    parts = {
        "enc": _ServedStage(front, 0, "enc", stage._archive),
        "lm": _ServedEngine(front, 1, "lm", lm_archive),
    }
    req_gen_fail = FakeRequest(
        [1, 2],
        on_generate=lambda *_a: (_ for _ in ()).throw(ValueError("rust rejected")),
    )
    _run_one(lambda p, r: p.lm.generate(r.tokens, media=p.enc(x=np.zeros((2, 2), np.float32)).at(0)), parts, req_gen_fail)
    assert req_gen_fail.failed == ("rust rejected", True)
    assert front.active_handles() == set()


def test_cancellation_preserves_shared_stage_result_of_other_request(tmp_path):
    stage = _make_stage(tmp_path, _OneStage(), {"x": oi.Input([oi.P, 2], oi.f32)}, max_items=16)
    lm_archive = _single_entry_archive(
        step_inputs=[
            {"name": "media", "shape": ["T", 2], "dtype": "f32", "default": 0.0},
            {"name": "extra", "shape": ["T", 2], "dtype": "f32", "default": 0.0},
        ],
    )

    started_a = threading.Event()
    release_a = threading.Event()
    started_b = threading.Event()
    release_b = threading.Event()

    def slow_host(tag):
        if tag == "a":
            started_a.set()
            release_a.wait(timeout=5)
        else:
            started_b.set()
            release_b.wait(timeout=5)
        return np.ones((2, 2), np.float32)

    shared_input = np.array([[1.0, 2.0], [3.0, 4.0]], np.float32)

    with FakeHostPools({"wait": slow_host}, max_workers=4) as pools:
        front = FakeFront({0: stage._archive})
        parts = {
            "wait": _HostCall(pools, "wait", out=lambda _t: oi.Input([2, 2], oi.f32)),
            "enc": _ServedStage(front, 0, "enc", stage._archive),
            "lm": _ServedEngine(front, 1, "lm", lm_archive),
        }

        def run(p, r):
            # Both requests submit the exact same stage call (shared digest!) and wait on a host op.
            s = p.enc(x=shared_input)
            extra = p.wait("a" if r.tokens[0] == 1 else "b")
            return p.lm.generate(r.tokens, media=s.at(0), extra=extra)

        try:
            with _Runs(run, parts) as runs:
                req_a = FakeRequest([1, 2])
                req_b = FakeRequest([2, 2])
                call_a = runs.start(req_a)
                call_b = runs.start(req_b)
                assert started_a.wait(timeout=5)
                assert started_b.wait(timeout=5)

                # Wait until both stage calls have been submitted (sharing the same digest, refcount == 2).
                deadline = time.monotonic() + 5
                while len(front.calls) < 2 and time.monotonic() < deadline:
                    time.sleep(0.01)
                active_before = front.active_handles()
                assert len(active_before) == 2
                for vid in active_before:
                    assert front.digest_refcount(vid) == 2

                # Cancel request A while B is still waiting.
                call_a.cancel()
                deadline = time.monotonic() + 5
                while len(front.active_handles()) > 1 and time.monotonic() < deadline:
                    time.sleep(0.01)
                # Only A's handle was released; B's handle is still held with refcount == 1!
                active_after = front.active_handles()
                assert len(active_after) == 1
                remaining_vid = next(iter(active_after))
                assert front.digest_refcount(remaining_vid) == 1
                assert req_a.generated is None and req_a.failed is None

                # Now let B finish: B succeeds with its still-alive handle.
                release_b.set()
                assert req_b.done.wait(timeout=5)
                assert req_b.failed is None and req_b.generated is not None
                keep_b = req_b.generated[3]
                assert len(keep_b) == 1 and keep_b[0]._value == remaining_vid
                assert front.digest_refcount(remaining_vid) == 1

                # Releasing B's handle brings refcount to 0.
                keep_b[0].release()
                assert front.active_handles() == set()
        finally:
            release_a.set()
            release_b.set()
