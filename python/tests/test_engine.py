import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

import openinfer as oi
from made_up import declare
from openinfer import _core
from test_graph import has_gpu, load_example


@pytest.fixture
def empty_checkpoint(tmp_path):
    (tmp_path / "config.json").write_text('{"vocab_size": 64}')
    (tmp_path / "model.safetensors").write_bytes((2).to_bytes(8, "little") + b"{}")
    return tmp_path


def test_single_rank_engine_refuses_communicating_graph(empty_checkpoint, tmp_path, monkeypatch):
    # said at once, without asking for NCCL or a compiler first
    monkeypatch.delenv("OPENINFER_NCCL", raising=False)
    op = declare("all_reduce", "i32 x[N] -> i32 y[N]", "comm")
    tp = oi.CommGroup("tp", [[0, 1]], world_rank=0)

    class M(oi.Module):
        def forward(self, step):
            return {"oi.next_ids": op(step.seq_lens, comm=tp)}

    engine = oi.Engine(oi.trace(M(), inputs=oi.StepInputs(max_blocks=0)), empty_checkpoint, memory=1 << 16,
                       max_seq_len=32, max_tokens=32, max_rows=1, executor=oi.Serial(buckets=[]))
    with pytest.raises(ValueError, match="all_reduce.*communicates with other ranks.*single"):
        engine.start()


@pytest.mark.skipif(_core.CUDA, reason="uses the CPU backend")
def test_checkpoint_hints_and_info(empty_checkpoint):
    state = oi.CacheGroup.state("state", checkpoint_align=4)

    class Slots(oi.Module):
        def __init__(self):
            self.state = state.entry(s=oi.CachePart([1], oi.i32))

        def forward(self, step):
            return {"oi.next_ids": step.seq_lens, "slots": step.state(state).ckpt_slots}

    graph = oi.trace(Slots(), inputs=oi.StepInputs(max_blocks=0))
    cfg = dict(memory=1 << 16, max_seq_len=32, max_tokens=32, max_rows=1, executor=oi.Serial(buckets=[]))

    def start(**kv):
        return oi.Engine(graph, empty_checkpoint, **cfg, kv=oi.KVManager(state_units=8, **kv)).start()

    engine = start()
    req = engine.submit(list(range(14)), 2, checkpoint_hints=[5])
    assert engine.step() == [(req, 14, None)]
    slots = engine.last_outputs()["slots"].tolist()
    assert [t for t, unit in enumerate(slots) if unit >= 0] == [3]
    assert engine.step() == [(req, 15, "length")]
    assert engine.last_outputs()["slots"].tolist() == [-1]
    info = engine.info()
    assert info["checkpoints_requested"] == info["checkpoints_reserved"] == 1
    assert info["checkpoints_dropped"] == info["checkpoint_tokens_lost"] == 0
    assert info["checkpoints_evicted_probation"] == info["checkpoints_evicted_protected"] == 0

    # the placement limits come from the engine's options: none per request, nothing is written
    engine = start(checkpoints=oi.StateCheckpoints(per_request=0))
    engine.submit(list(range(14)), 1, checkpoint_hints=[5])
    engine.step()
    assert all(unit < 0 for unit in engine.last_outputs()["slots"].tolist())
    assert engine.info()["checkpoints_requested"] == 0
    # spacing: with 4 tokens apart, the hint (4) and the tail (12) are both written
    engine = start(checkpoints=oi.StateCheckpoints(spacing=4))
    engine.submit(list(range(14)), 1, checkpoint_hints=[5])
    engine.step()
    assert [t for t, unit in enumerate(engine.last_outputs()["slots"].tolist()) if unit >= 0] == [3, 11]

    ckpt = next(t for t in graph.data["tensors"] if t.get("name") == "oi.cache.state.ckpt_slots")
    for shape, dtype in [(["B"], "i32"), (["T"], "f32")]:
        ckpt.update(shape=shape, dtype=dtype)
        with pytest.raises(ValueError, match=r"ckpt_slots.*i32.*\[T\]"):
            oi.Engine(graph, empty_checkpoint, **cfg)


@pytest.mark.skipif(_core.CUDA, reason="uses the CPU backend")
def test_sampler_events(empty_checkpoint):
    class Echo(oi.Module):
        def forward(self, step):
            # Expose the inputs as outputs so the full binding can run without a kernel.
            s = step.sample
            return {"oi.next_ids": s.top_k, "oi.logprobs": s.temperature,
                    "oi.top_logprobs.ids": s.top_logprobs.view(oi.B, 1),
                    "oi.top_logprobs.values": s.min_p.view(oi.B, 1), "seed": s.seed, "top_p": s.top_p}

    graph = oi.trace(Echo(), inputs=oi.StepInputs(max_blocks=0))
    engine = oi.Engine(graph, empty_checkpoint, memory=1 << 16, max_seq_len=8, max_tokens=8, max_rows=2,
                       executor=oi.Serial(buckets=[])).start()

    def submit():
        return engine.submit([2], 1, temperature=0.75, top_p=0.5, top_k=3, min_p=0.25,
                             seed=2**64 - 1, top_logprobs=1)

    req = submit()
    assert engine.generate([[1]], 1) == [[0]]
    debug = engine.last_outputs()
    assert set(debug) == {"seed", "top_p"}
    assert debug["seed"].tolist() == [-1, 0]
    assert debug["top_p"].tolist() == [0.5, 1.0]
    assert engine.step_detailed() == [(req, 3, "length", (0.75, [(1, 0.25)]))]
    req = submit()
    assert engine.step() == [(req, 3, "length")]
    invalid = engine.submit([2], 1, top_k=64)
    req = submit()
    assert engine.step_detailed() == [(invalid, None, "error", None), (req, 3, "length", (0.75, [(1, 0.25)]))]


@pytest.mark.skipif(_core.CUDA, reason="uses the CPU backend")
def test_trace_capture(empty_checkpoint, tmp_path):
    class Lengths(oi.Module):
        def forward(self, step):
            return {"oi.next_ids": step.seq_lens}

    graph = oi.trace(Lengths(), inputs=oi.StepInputs(max_blocks=0))
    cfg = dict(memory=1 << 16, max_seq_len=16, max_tokens=16, max_rows=2, executor=oi.Serial(buckets=[]))
    path = tmp_path / "trace.json"
    engine = oi.Engine(graph, empty_checkpoint, **cfg, trace=oi.Trace(path, steps=(1, 2))).start()
    assert engine.trace_status() == {"path": str(path), "state": "armed"}
    req = engine.submit([5, 6, 7], 4)
    events = [engine.step() for _ in range(4)]
    assert events[-1] == [(req, 6, "length")]
    status = engine.trace_status()
    assert status["state"] == "closed"
    assert status["dropped"] == status["truncated"] == 0
    assert status["bytes"] == path.stat().st_size

    trace = json.loads(path.read_text())["traceEvents"]
    # each round's span is named after what it ran
    steps = [e for e in trace if e.get("cat") == "engine" and e["ph"] == "X"
             and (e["name"].startswith("entry ") or e["name"] == "idle")]
    assert [(e["name"], e["args"]["now"]) for e in steps] == [("entry 0 loop", 3), ("entry 0 loop", 4)]  # first skipped
    assert status["events"] == sum(e["ph"] != "M" for e in trace)
    engine.stop_trace()  # closed already: nothing to do

    # GPU timing ("step" by default): one calibration before the window's first round, then the
    # input copies, the node launches (no graph buckets) and the output copies of each device step
    gpu = [e for e in trace if e.get("cat") == "gpu"]
    assert [(e["ph"], e["name"]) for e in gpu[:2]] == [("X", "gpu.calibrate"), ("i", "gpu.clock")]
    assert [(e["name"], e["args"]["step"]) for e in gpu[2:]] == [
        (name, n) for n in (2, 3) for name in ("gpu.h2d", "gpu.eager", "gpu.d2h")]
    tid = {e["args"]["name"]: e["tid"] for e in trace if e["name"] == "thread_name"}["gpu stream 0"]
    assert all(e["tid"] == tid for e in gpu[1:])
    # on the CPU clock, each step's GPU spans abut and lie between its submit and the end of its wait
    tol = gpu[1]["args"]["half_width_ns"] / 1000 + 5
    for n in (2, 3):
        cpu = {e["name"]: e for e in trace if e["name"].startswith("exec.") and steps[n - 2]["ts"] <= e["ts"]
               and e["ts"] < steps[n - 2]["ts"] + steps[n - 2]["dur"]}
        assert cpu["exec.submit"]["args"]["step"] == n
        h2d, run, d2h = [e for e in gpu[2:] if e["args"]["step"] == n]
        assert h2d["ts"] + h2d["dur"] == pytest.approx(run["ts"], abs=0.002)
        assert run["ts"] + run["dur"] == pytest.approx(d2h["ts"], abs=0.002)
        assert cpu["exec.submit"]["ts"] - tol <= h2d["ts"]
        assert d2h["ts"] + d2h["dur"] <= cpu["exec.wait"]["ts"] + cpu["exec.wait"]["dur"] + tol

    # a seconds window stays open until stopped; stopping completes the file
    engine = oi.Engine(graph, empty_checkpoint, **cfg,
                       trace=oi.Trace(path, seconds=(0, 3600), gpu="none", categories=["request"])).start()
    req = engine.submit([5, 6, 7], 1)
    assert engine.step() == [(req, 3, "length")]
    assert engine.trace_status()["state"] == "open"
    engine.stop_trace()
    names = [(e["ph"], e["name"]) for e in json.loads(path.read_text())["traceEvents"] if e["ph"] != "M"]
    assert names == [("n", f"request #{req}"), ("b", "request"), ("n", "request.admitted"),
                     ("n", "request.first_token"), ("e", "request")]

    for bad, match in [(dict(), "steps|seconds"), (dict(steps=(0, 1), seconds=(0, 1)), "steps|seconds"),
                       (dict(steps=(0, 0)), "count"), (dict(steps=(0, 1), categories=["kvv"]), "kvv"),
                       (dict(steps=(0, 1), categories=["gpu"]), "gpu"),
                       (dict(steps=(0, 1), gpu="layers"), "gpu")]:
        with pytest.raises(ValueError, match=match):
            oi.Engine(graph, empty_checkpoint, **cfg, trace=oi.Trace(path, **bad))
    # the startup capture's detail is what the engine prepares
    engine = oi.Engine(graph, empty_checkpoint, **cfg, trace=oi.Trace(path, steps=(0, 1), gpu="layer")).start()
    assert engine.trace_status()["state"] == "open"
    unwritable = oi.Engine(graph, empty_checkpoint, **cfg, trace=oi.Trace(tmp_path / "missing" / "t.json", steps=(0, 1)))
    with pytest.raises(OSError):
        unwritable.start()

    # a file that cannot be written completely is an error when the capture is stopped
    if os.path.exists("/dev/full"):
        engine = oi.Engine(graph, empty_checkpoint, **cfg, trace=oi.Trace("/dev/full", steps=(0, 100))).start()
        engine.submit([5, 6, 7], 1)
        engine.step()
        with pytest.raises(OSError, match="No space left"):
            engine.stop_trace()
        assert "No space left" in engine.trace_status()["error"]


@pytest.mark.skipif(not _core.CUDA or not has_gpu(), reason="needs the CUDA extension and a GPU")
def test_qwen_generate():
    devices = subprocess.run(["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"], capture_output=True)
    if devices.returncode or not devices.stdout.strip():
        pytest.skip("no NVIDIA GPU available")
    checkpoint = Path(os.environ.get("OPENINFER_QWEN3_5_4B", "~/models/Qwen3.5-4B")).expanduser()
    if not checkpoint.exists():
        pytest.skip(f"missing checkpoint {checkpoint}")
    model = load_example()
    graph = model.trace(model.Config(layers=4), max_blocks=4)
    prompts = [list(range(20)), list(range(37))]

    def run(index):
        desc = oi.Engine(graph, checkpoint, memory=3 << 30, max_seq_len=64, max_tokens=64, max_rows=2,
                         kv=oi.KVManager(index=index), executor=oi.Serial(buckets=[1, 2]))
        with desc.start() as engine:
            tokens = engine.generate(prompts, max_new_tokens=8)
            assert [len(seq) for seq in tokens] == [8, 8]
            assert engine.info()["graph_steps"] > 0
            return tokens

    assert run(oi.HashIndex()) == run(oi.NoIndex())


def own_inputs_engine(checkpoint, **kw):
    """Echoes the model's own inputs; the next token is the row's length."""
    class M(oi.Module):
        def forward(self, step):
            return {"oi.next_ids": step.seq_lens,
                    "offset": step.input("offset", [3, oi.T], oi.i32, after="last"),
                    "media": step.input("media", [oi.T, 2], oi.bf16),
                    "scale": step.input("scale", [oi.B], oi.f32, default=1)}

    graph = oi.trace(M(), inputs=oi.StepInputs(max_blocks=0))
    return oi.Engine(graph, checkpoint, memory=1 << 16, max_seq_len=16, max_rows=2,
                     executor=oi.Serial(buckets=[1, 2]), **{"max_tokens": 4, **kw})


def test_own_inputs_reach_the_graph(empty_checkpoint, tmp_path):
    if _core.CUDA and not has_gpu():
        pytest.skip("no NVIDIA GPU available")
    np = pytest.importorskip("numpy")
    # through an archive too: it carries the declarations
    own_inputs_engine(empty_checkpoint).save(tmp_path / "run.json")
    with oi.Engine.load(tmp_path / "run.json").start() as e:
        offset = np.arange(18).reshape(3, 6)
        media = np.array([[t + 0.5, 1 + 2**-8] for t in range(6)])  # 1 + 2^-8 is a tie: rounds to 1
        req = e.submit(list(range(6)), 3, inputs={"offset": offset, "media": media, "scale": 0.25})

        def step():
            events, out = e.step(), e.last_outputs()
            return events, out["offset"].tolist(), out["media"].tolist(), out["scale"].tolist()

        # the prompt takes two steps, then come the generated tokens
        assert step() == ([], offset[:, :4].tolist(), [[t + 0.5, 1.0] for t in range(4)], [0.25])
        assert step() == ([(req, 6, None)], offset[:, 4:].tolist(), [[4.5, 1.0], [5.5, 1.0]], [0.25])
        assert step() == ([(req, 7, None)], offset[:, 5:].tolist(), [[0.0, 0.0]], [0.25])
        # requests with and without values in one step
        assert e.generate([[1, 2], [3]], 1, inputs=[{"offset": [[1, 2]] * 3}, None]) == [[2], [1]]
        assert e.last_outputs()["offset"].tolist() == [[1, 2, 0]] * 3
        assert e.last_outputs()["scale"].tolist() == [1.0, 1.0]


def test_wrong_own_input_values(empty_checkpoint):
    if _core.CUDA and not has_gpu():
        pytest.skip("no NVIDIA GPU available")
    pytest.importorskip("numpy")
    with own_inputs_engine(empty_checkpoint).start() as e:
        for inputs, error, match in [
            ({"offset": [[1, 2]] * 3}, ValueError, r'"offset" is i32 \[3, 3\] for 3 prompt tokens, got i32 \[3, 2\]'),
            ({"offset": [[0.5] * 3] * 3}, TypeError, "'offset' is i32, got float64"),
            ({"offset": [[2**40] * 3] * 3}, ValueError, "do not fit"),
            ({"scale": [1.0]}, ValueError, r'"scale" is f32 \[\], got f32 \[1\]'),
            ({"other": 1}, ValueError, r"no input 'other' \(its own inputs: \['media', 'offset', 'scale'\]\)"),
        ]:
            with pytest.raises(error, match=match):
                e.submit([1, 2, 3], 1, inputs=inputs)
        with pytest.raises(ValueError, match="2 prompts but inputs for 1"):
            e.generate([[1], [2]], 1, inputs=[None])
        assert e.pending() == 0


def test_undeclared_input_is_refused(empty_checkpoint):
    class M(oi.Module):
        def forward(self, x):
            return {"oi.next_ids": x}

    graph = oi.trace(M(), inputs={"x": oi.Input([oi.B], oi.i32)})
    with pytest.raises(ValueError, match="'?\"x\"'? is not a framework-defined input.*step.input"):
        oi.Engine(graph, empty_checkpoint, memory=1 << 16, max_seq_len=8)


def test_bf16_rounding():
    np = pytest.importorskip("numpy")
    ulp = 2.0**-7  # of bf16 in [1, 2)
    values = [1 + ulp / 2, 1 + 1.5 * ulp, 1 + ulp / 2 + 2**-20, -1 - ulp / 2, 3.4e38, float("inf"), float("nan"), -0.0, 0]
    out = np.frombuffer(_core.bf16_from_f32(np.array(values, np.float32).tobytes()), np.uint16)
    # ties go to even; what is past the largest bf16 to infinity
    assert [hex(x) for x in out] == ["0x3f80", "0x3f82", "0x3f81", "0xbf80", "0x7f80", "0x7f80", "0x7fc0", "0x8000", "0x0"]


def test_a_graph_for_prefill(empty_checkpoint):  # noqa: F811
    if _core.CUDA and not has_gpu():
        pytest.skip("no NVIDIA GPU available")
    np = pytest.importorskip("numpy")

    class Model(oi.Module):
        @oi.entry(chunkable=True)
        def prefill(self, step):
            return {"oi.next_ids": step.seq_lens, "which": step.positions,
                    "media": step.input("media", [oi.T], oi.i32)}

        @oi.entry
        def decode(self, step):
            return {"oi.next_ids": step.seq_lens, "which": step.token_ids}

    engine = oi.Engine(Model(), empty_checkpoint, memory=1 << 20, max_seq_len=16, max_tokens=4, max_rows=2,
                       executor=oi.Serial(buckets=[1, 2]))
    entries = engine.to_dict()["model"]["entries"]
    assert [(e["name"], e["chunkable"], set(e["graph"]["outputs"])) for e in entries] == [
        ("prefill", True, {"oi.next_ids", "which", "media"}),
        ("decode", False, {"oi.next_ids", "which"}),
    ]
    with engine.start() as e:
        plan = json.dumps([
            {"entry": 0, "op": "scan", "start": 0, "end": 6, "source": None},
            {"entry": 1, "op": "loop", "start": 0, "end": 0, "source": 0},
        ])
        e.submit([5, 6, 7, 8, 9, 10], 3, inputs={"media": np.arange(6)}, plan_json=plan)
        seen = []
        while e.pending():
            e.step()
            seen.append({k: v.tolist() for k, v in e.last_outputs().items()})
        # two chunks of the prompt on entry 0, then one token at a time on entry 1
        assert seen == [{"which": [0, 1, 2, 3], "media": [0, 1, 2, 3]}, {"which": [4, 5], "media": [4, 5]},
                        {"which": [6]}, {"which": [7]}]
        # identical (T=1, B=1) input shape runs whichever entry the plan selects
        decode_one = json.dumps([
            {"entry": 1, "op": "call", "start": 0, "end": 1, "source": None},
            {"entry": 1, "op": "loop", "start": 0, "end": 0, "source": 0},
        ])
        e.submit([9], 1, plan_json=decode_one)
        e.step()
        assert e.last_outputs()["which"].tolist() == [9]
        assert e.info()["graph_steps"] == (3 if _core.CUDA else e.info()["graph_steps"]) and e.info()["eager_steps"] >= 2

        prefill_one = json.dumps([
            {"entry": 0, "op": "scan", "start": 0, "end": 1, "source": None},
            {"entry": 1, "op": "loop", "start": 0, "end": 0, "source": 0},
        ])
        e.submit([9], 1, plan_json=prefill_one)
        e.step()
        assert e.last_outputs()["which"].tolist() == [0]

    class Fickle(oi.Module):
        @oi.entry(chunkable=True)
        def prefill(self, step):
            return {"oi.next_ids": step.seq_lens, "x": step.input("x", [oi.T, 2], oi.i32)}

        @oi.entry
        def decode(self, step):
            return {"oi.next_ids": step.seq_lens, "x": step.input("x", [oi.T], oi.i32)}

    with pytest.raises(ValueError, match='"x"'):
        oi.Engine(Fickle(), empty_checkpoint, memory=1 << 20, max_seq_len=16)


@pytest.mark.skipif(_core.CUDA and not has_gpu(), reason="no NVIDIA GPU available")
@pytest.mark.parametrize("chunkable,policy,writes,start", [
    (False, None, True, 0), (False, True, True, 8), (True, None, True, 8), (True, False, True, 0),
    (True, None, False, 0),  # Reading a block table alone cannot populate a prefix.
])
def test_entry_prefix_cache_after_reload(empty_checkpoint, tmp_path, chunkable, policy, writes, start):
    kv = oi.CacheGroup.paged("kv", block_size=4)

    class Model(oi.Module):
        def __init__(self):
            self.cache = kv.entry(k=oi.CachePart([4], oi.i32))

        @oi.entry(chunkable=chunkable, prefix_cache=policy)
        def banana(self, step):
            pages = step.paged(kv)
            outputs = {"oi.next_ids": step.seq_lens, "pos": step.positions, "pages": pages.block_table}
            if writes:
                outputs["slots"] = pages.write_slots
            return outputs

    desc = oi.Engine(Model(), empty_checkpoint, memory=2 << 20, max_seq_len=16,
                     max_tokens=12, max_rows=2, executor=oi.Serial(buckets=[]))
    path = tmp_path / "cache.json"
    desc.save(path)
    with oi.Engine.load(path).start() as lm:
        lm.generate([list(range(10))], 1)
        lm.generate([list(range(8)) + [12, 13]], 1)
        assert lm.last_outputs()["pos"].tolist() == list(range(start, 10))


def test_prefix_writes_are_checked_per_entry_at_build_time(empty_checkpoint):
    kv = oi.CacheGroup.paged("kv", block_size=4)
    store = declare("store_by_table", "i32 ids[T], i32 table[B, M] -> cache i32 k[4]")

    class Model(oi.Module):
        def __init__(self, writes):
            self.cache = kv.entry(k=oi.CachePart([4], oi.i32))
            self.writes = writes

        @oi.entry(prefix_cache=True)
        def read(self, step):
            table = step.paged(kv).block_table
            if self.writes:
                store(step.token_ids, table, out=[self.cache.k])
            return step.token_ids

        @oi.entry(positions="reuse", rewrite_kv=True)
        def refine(self, step, x: oi.Input([oi.T], oi.i32)):
            return {"oi.next_ids": step.seq_lens, "slots": step.paged(kv).write_slots, "x": x}

        @oi.entry
        def advance(self, step):
            return {"oi.next_ids": step.seq_lens}

    oi.Engine(Model(True), empty_checkpoint, memory=2 << 20, max_seq_len=16)
    with pytest.raises(ValueError, match="read.*prefix_cache.*kv"):
        oi.Engine(Model(False), empty_checkpoint, memory=2 << 20, max_seq_len=16)


@pytest.mark.skipif(_core.CUDA and not has_gpu(), reason="no NVIDIA GPU available")
def test_mixed_cache_loop_needs_no_checkpoint_slots(empty_checkpoint, tmp_path):
    kv = oi.CacheGroup.paged("kv", block_size=4)
    state = oi.CacheGroup.state("ssm", checkpoint_align=4)

    class Model(oi.Module):
        def __init__(self):
            self.kv = kv.entry(k=oi.CachePart([4], oi.i32))
            self.ssm = state.entry(s=oi.CachePart([1], oi.i32))

        @oi.entry(chunkable=True)
        def read(self, step):
            return {**self.advance(step), "checkpoints": step.state(state).ckpt_slots}

        @oi.entry(prefix_cache=True)
        def advance(self, step):
            pages, live = step.paged(kv), step.state(state)
            return {"oi.next_ids": step.seq_lens, "pos": step.positions, "slots": pages.write_slots,
                    "pages": pages.block_table, "before": live.in_slots, "after": live.out_slots}

    desc = oi.Engine(Model(), empty_checkpoint, memory=2 << 20, max_seq_len=16, max_tokens=8,
                     max_rows=1, executor=oi.Serial(buckets=[]), kv=oi.KVManager(state_units=8))
    path = tmp_path / "mixed.json"
    desc.save(path)
    ops = [
        {"entry": 0, "op": "scan", "start": 0, "end": 6, "source": None},
        {"entry": 1, "op": "loop", "start": 0, "end": 0, "source": 0},
    ]
    with oi.Engine.load(path).start() as lm:
        req = lm.submit(list(range(6)), 3, plan_json=json.dumps(ops))
        assert lm.step() == [(req, 6, None)]
        live = lm.last_outputs()["after"].tolist()
        assert lm.step() == [(req, 7, None)]
        assert lm.last_outputs()["before"].tolist() == live
        assert lm.step() == [(req, 8, "length")]
        ops[0].update(entry=1, op="call")
        with pytest.raises(ValueError, match="ckpt_slots"):
            lm.submit(list(range(6)), 1, plan_json=json.dumps(ops))


def test_three_entries_with_hidden_edge_and_reload(empty_checkpoint, tmp_path):
    if _core.CUDA and not has_gpu():
        pytest.skip("no NVIDIA GPU available")
    np = pytest.importorskip("numpy")

    class ThreeEntries(oi.Module):
        @oi.entry(chunkable=True)
        def read(self, step):
            return step.input("x", [oi.T, 2], oi.i32)

        @oi.entry(positions="reuse")
        def refine(self, step, hidden: oi.Input([oi.T, 2], oi.i32)):
            return {"oi.next_ids": step.seq_lens, "hidden": hidden, "pos": step.positions}

        @oi.entry
        def advance(self, step):
            return {"oi.next_ids": step.seq_lens, "tok": step.token_ids, "pos": step.positions}

    desc = oi.Engine(ThreeEntries(), empty_checkpoint, memory=1 << 20, max_seq_len=16, max_tokens=4, max_rows=2,
                     executor=oi.Serial(buckets=[1, 2]))
    saved = tmp_path / "three.json"
    desc.save(saved)
    loaded = oi.Engine.load(saved)
    assert loaded.to_dict() == desc.to_dict()

    x = np.arange(12, dtype=np.int32).reshape(6, 2)
    plan = json.dumps([
        {"entry": 0, "op": "scan", "start": 0, "end": 6, "source": None},
        {"entry": 1, "op": "call", "start": 3, "end": 6, "source": 0},
        {"entry": 2, "op": "loop", "start": 0, "end": 0, "source": 1},
    ])

    def run_once(engine_desc):
        with engine_desc.start() as e:
            assert e.info()["retained_bytes"] == 4 * 2 * 4
            with pytest.raises(ValueError, match=r"no input 'hidden' \(its own inputs: \['x'\]\)"):
                e.submit([10, 11, 12], 1, inputs={"hidden": [[1, 2]] * 3})
            req = e.submit([10, 11, 12, 13, 14, 15], 3, inputs={"x": x}, plan_json=plan)
            steps = []
            while e.pending():
                events = e.step()
                steps.append((events, {k: v.tolist() for k, v in e.last_outputs().items()}))
            return req, steps

    req1, steps1 = run_once(desc)
    req2, steps2 = run_once(loaded)
    assert [(ev, out) for ev, out in steps1] == [
        ([], {}),
        ([], {}),
        ([(req1, 6, None)], {"hidden": [[6, 7], [8, 9], [10, 11]], "pos": [3, 4, 5]}),
        ([(req1, 7, None)], {"tok": [6], "pos": [6]}),
        ([(req1, 8, "length")], {"tok": [7], "pos": [7]}),
    ]
    assert [out for _, out in steps2] == [out for _, out in steps1]
    assert [ev for ev, _ in steps2] == [[], [], [(req2, 6, None)], [(req2, 7, None)], [(req2, 8, "length")]]


def test_reuse_initializes_private_state_without_a_checkpoint(empty_checkpoint):
    if _core.CUDA and not has_gpu():
        pytest.skip("no NVIDIA GPU available")
    state = oi.CacheGroup.state("tail", checkpoint_align=16)

    class Model(oi.Module):
        def __init__(self):
            self.tail = state.entry(s=oi.CachePart([1], oi.i32))

        @oi.entry(chunkable=True)
        def read(self, step):
            return step.token_ids

        @oi.entry(positions="reuse")
        def refine(self, step, x: oi.Input([oi.T], oi.i32)):
            slots = step.state(state)
            return {"oi.next_ids": step.seq_lens, "x": x, "before": slots.in_slots, "after": slots.out_slots}

        @oi.entry
        def advance(self, step):
            slots = step.state(state)
            return {"oi.next_ids": step.seq_lens, "before": slots.in_slots, "after": slots.out_slots}

    desc = oi.Engine(Model(), empty_checkpoint, memory=1 << 20, max_seq_len=16, max_tokens=4, max_rows=2,
                     kv=oi.KVManager(state_units=2), executor=oi.Serial(buckets=[1, 2]))
    ops = json.dumps([
        {"entry": 0, "op": "scan", "start": 0, "end": 6, "source": None},
        {"entry": 1, "op": "call", "start": 1, "end": 3, "source": 0},
        {"entry": 2, "op": "loop", "start": 0, "end": 0, "source": 1},
    ])
    with desc.start() as e:
        for _ in range(2):
            ids = [e.submit([1, 2, n, 4, 5, 6], 2, plan_json=ops) for n in (3, 7)]
            slots = {}
            while e.pending():
                events = e.step()
                if not events:
                    continue
                debug = e.last_outputs()
                for i, (req, token, finish) in enumerate(events):
                    if finish is None:
                        assert token == 6 and debug["before"][i] == -1
                        assert debug["x"][2 * i:2 * i + 2].tolist() == [2, 3 if req == ids[0] else 7]
                        slot = int(debug["after"][i])
                        assert slot >= 0 and slot not in slots.values()
                        slots[req] = slot
                    else:
                        assert token == 7 and finish == "length"
                        assert slots.pop(req) == debug["before"][i] == debug["after"][i]
            assert slots == {}
        assert e.info()["checkpoints_reserved"] == 0


def test_each_entry_uses_its_own_output_type_and_bucket(empty_checkpoint):
    if _core.CUDA and not has_gpu():
        pytest.skip("no NVIDIA GPU available")
    np = pytest.importorskip("numpy")

    class Model(oi.Module):
        @oi.entry(chunkable=True)
        def start(self, step):
            return {"oi.next_ids": step.seq_lens, "data": step.positions}

        @oi.entry
        def next(self, step):
            return {"oi.next_ids": step.seq_lens, "data": step.input("bias", [oi.T], oi.f32, default=2.5)}

    desc = oi.Engine(Model(), empty_checkpoint, memory=1 << 20, max_seq_len=16, max_tokens=4, max_rows=2,
                     executor=oi.Serial(buckets=[(4, 2), 1]))
    ops = json.dumps([
        {"entry": 0, "op": "scan", "start": 0, "end": 3, "source": None},
        {"entry": 1, "op": "loop", "start": 0, "end": 0, "source": 0},
    ])
    with desc.start() as e:
        req = e.submit([1, 2, 3], 2, plan_json=ops)
        assert e.step() == [(req, 3, None)]
        assert e.last_outputs()["data"].dtype == np.int32
        if _core.CUDA:
            assert (4, 2) in e.info()["buckets"]
            assert e.last_outputs()["data"].tolist() == [0, 1, 2, 0]
        assert e.step() == [(req, 4, "length")]
        assert e.last_outputs()["data"].dtype == np.float32
        assert e.last_outputs()["data"].tolist() == [2.5]


def test_only_entries_that_write_checkpoints_publish_them(empty_checkpoint):
    if _core.CUDA and not has_gpu():
        pytest.skip("no NVIDIA GPU available")
    state = oi.CacheGroup.state("state", checkpoint_align=4)

    class Model(oi.Module):
        def __init__(self):
            self.cache = state.entry(s=oi.CachePart([1], oi.i32))

        @oi.entry(chunkable=True)
        def with_state(self, step):
            return {"oi.next_ids": step.seq_lens, "slots": step.state(state).ckpt_slots}

        @oi.entry(chunkable=True)
        def without_state(self, step):
            return {"oi.next_ids": step.seq_lens}

    desc = oi.Engine(Model(), empty_checkpoint, memory=1 << 20, max_seq_len=32, max_tokens=16, max_rows=1,
                     kv=oi.KVManager(state_units=8), executor=oi.Serial(buckets=[]))
    with desc.start() as e:
        for index in (1, 0):
            ops = json.dumps([
                {"entry": index, "op": "scan", "start": 0, "end": 14, "source": None},
                {"entry": index, "op": "loop", "start": 0, "end": 0, "source": 0},
            ])
            e.submit(list(range(14)), 1, plan_json=ops, checkpoint_hints=[5])
            e.step()
            assert e.info()["checkpoints_reserved"] == 1 - index
