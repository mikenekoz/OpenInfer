"""`oi.Engine` as a description: config nodes, defaults, errors, archives, and the command line."""

import json
import subprocess
import sys

import pytest

import openinfer as oi
from openinfer import __main__ as cli
from openinfer import _core, _serve


@pytest.fixture
def checkpoint(tmp_path):
    (tmp_path / "config.json").write_text('{"vocab_size": 64}')
    (tmp_path / "model.safetensors").write_bytes((2).to_bytes(8, "little") + b"{}")
    return tmp_path


@pytest.fixture
def describe(checkpoint):
    """An engine over a model that "samples" the sequence length: no ops, no weights."""

    class Lengths(oi.Module):
        def forward(self, step):
            return {"oi.next_ids": step.seq_lens}

    graph = oi.trace(Lengths(), inputs=oi.StepInputs(max_blocks=0))
    return lambda **kw: oi.Engine(graph, checkpoint, **{"memory": 1 << 16, "max_seq_len": 16, "max_rows": 2, **kw})


def test_nodes(tmp_path):
    node = oi.Component("tiered", path=tmp_path, limit=None, shares=(1, 0.5),
                        tiers=[oi.NoIndex(), oi.Component("disk", depth=4)], keep=oi.StateCheckpoints(spacing=8))
    assert node.to_dict() == {
        "component": "tiered", "path": str(tmp_path), "limit": None, "shares": [1, 0.5],
        "tiers": [{"component": "none"}, {"component": "disk", "depth": 4}], "keep": {"spacing": 8}}
    # only what is given: the defaults are Rust's
    assert oi.KVManager().to_dict() == {"component": "kv_manager"}
    assert oi.KVManager(state_units=None).to_dict() == {"component": "kv_manager", "state_units": None}
    assert oi.KVManager(index=oi.HashIndex()).to_dict() == {"component": "kv_manager", "index": {"component": "hash"}}
    assert oi.Serial(buckets=None).to_dict() == {"component": "serial", "buckets": None}
    assert repr(oi.KVManager(state_units=4, index=oi.Component("radix", fanout=2))) == (
        "KVManager(state_units=4, index=Component('radix', fanout=2))")

    for bad, error in [(lambda: oi.Component(""), ValueError), (lambda: oi.Component("x", component="y"), ValueError),
                       (lambda: oi.Component("x", y=[object()]), TypeError)]:
        with pytest.raises(error):
            bad()


def test_defaults_are_filled_in(describe, checkpoint):
    archive = describe().to_dict()
    assert archive["engine"] == {
        "memory": 1 << 16, "max_seq_len": 16, "max_tokens": 2048, "max_rows": 2,
        "scheduler": {"component": "split", "loop_streak": 8},
        "kv": {"component": "kv_manager", "state_units": None, "index": {"component": "hash"},
               "checkpoints": {"per_request": 2, "spacing": 256}},
        "executor": {"component": "serial", "buckets": None},
    }
    assert archive["model"]["checkpoint"] == str(checkpoint)
    assert "graph" not in archive["model"] and "prefill" not in archive["model"]
    assert [(e["name"], e["chunkable"], e["positions"], e["args"]) for e in archive["model"]["entries"]] == [
        ("forward", True, "append", [])
    ]
    assert _core.ARCHIVE_VERSION == 2
    assert (archive["version"], archive["openinfer_version"]) == (_core.ARCHIVE_VERSION, oi.__version__)
    assert archive["trace"] is archive["serve"] is None


@pytest.mark.parametrize("kw, message", [
    (dict(kv=oi.KVManager(index=oi.Component("radx"))),
     'engine.kv.index: unknown component "radx" for slot prefix_index; registered: hash, none'),
    (dict(kv=oi.KVManager(index=None)), 'engine.kv.index: expected a prefix_index node: an object with a "component" key'),
    (dict(kv=oi.KVManager(state_units="many")), 'engine.kv.state_units: invalid type: string "many", expected u32'),
    (dict(scheduler=oi.Component("split", streak=1)),
     "engine.scheduler.streak: unknown field `streak`, expected `loop_streak`"),
    (dict(executor=oi.Serial(buckets=[4])),
     "engine.executor: bucket 4 is outside 1..=2 (max_rows and max_tokens)"),
    (dict(max_seq_len=1), "engine.max_seq_len: must be at least 2"),
])
def test_mistakes_fail_at_once_with_their_path(describe, kw, message):
    with pytest.raises(ValueError) as e:
        describe(**kw)
    assert str(e.value) == message


def test_save_and_load(describe, tmp_path):
    engine = describe(kv=oi.KVManager(state_units=4), trace=oi.Trace(tmp_path / "t.json", steps=(0, 1)))
    path = tmp_path / "run.json"
    engine.save(path)
    assert oi.Engine.load(path).to_dict() == engine.to_dict()

    # serve settings are kept with the engine, completed, and overridden one by one
    engine.save(path, port=8100, served_model_name="m", sampling_defaults={"top_p": 0.5})
    assert engine.to_dict()["serve"] is None
    loaded = oi.Engine.load(path)
    saved = {"host": "0.0.0.0", "port": 8100, "model": "m", "sampling_defaults": {"top_p": 0.5},
             "max_pending": 256, "timeout": 600.0}
    assert loaded.to_dict()["serve"] == saved
    loaded.save(path, port=9200)
    assert oi.Engine.load(path).to_dict()["serve"] == {**saved, "port": 9200}

    for bad, message in [
        ({"prot": 1}, "serve.prot: unknown field `prot`"),
        ({"timeout": 0}, "serve.timeout: must be a positive number of seconds, got 0"),
        ({"max_pending": 0}, "serve.max_pending: invalid value: integer `0`, expected a nonzero usize"),
        ({"sampling_defaults": {"topp": 1}}, "serve.sampling_defaults.topp: unknown field `topp`"),
        ({"sampling_defaults": {"temperature": -1.0}}, "serve.sampling_defaults.temperature: must be in [0, 2], got -1"),
        ({"sampling_defaults": {"top_p": 0.0}}, "serve.sampling_defaults.top_p: must be in (0, 1], got 0"),
        ({"sampling_defaults": {"min_p": 1.5}}, "serve.sampling_defaults.min_p: must be in [0, 1], got 1.5"),
        ({"sampling_defaults": {"top_k": -2}}, "serve.sampling_defaults.top_k: must be at least -1, got -2"),
        # not rounded or clamped to an i32
        ({"sampling_defaults": {"top_k": 1.5}}, "serve.sampling_defaults.top_k: invalid type: floating point `1.5`"),
        ({"sampling_defaults": {"top_k": 10**10}}, "serve.sampling_defaults.top_k: invalid value: integer `10000000000`"),
    ]:
        with pytest.raises(ValueError) as e:
            engine.save(path, **bad)
        assert str(e.value).startswith(message)

    archive = engine.to_dict()
    path.write_text(json.dumps({**archive, "openinfer_version": "0.0.1"}))
    with pytest.warns(UserWarning, match="saved by openinfer 0.0.1"):
        assert oi.Engine.load(path).to_dict() == archive
    for bad_version in (1, 3):
        path.write_text(json.dumps({**archive, "version": bad_version}))
        with pytest.raises(ValueError, match=rf"archive version {bad_version}\b"):
            oi.Engine.load(path)

    # Multi-entry Module description round-trips through save() and load() with stable entry order.
    class Multi(oi.Module):
        @oi.entry(chunkable=True)
        def read(self, step):
            return step.token_ids

        @oi.entry(reuse=oi.Input([oi.T], oi.i32))
        def refine(self, step, hidden):
            return {"oi.next_ids": step.seq_lens, "h": hidden}

        @oi.entry
        def advance(self, step):
            return {"oi.next_ids": step.seq_lens}

    multi = oi.Engine(Multi(), engine.to_dict()["model"]["checkpoint"], memory=1 << 16, max_seq_len=16, max_rows=2)
    multi.save(path)
    reloaded = oi.Engine.load(path)
    assert reloaded.to_dict() == multi.to_dict()
    assert [(e["name"], e["chunkable"], e["positions"], e["args"]) for e in reloaded.to_dict()["model"]["entries"]] == [
        ("read", True, "append", []),
        ("refine", False, "reuse", ["hidden"]),
        ("advance", False, "append", []),
    ]


def test_a_description_does_not_run(describe):
    engine = describe()
    for method in ("submit", "step", "generate", "info", "trace_status"):
        with pytest.raises(TypeError, match=r"call engine.start\(\)"):
            getattr(engine, method)()


@pytest.mark.skipif(_core.CUDA, reason="uses the CPU backend")
def test_closing_ends_a_local_engine(describe):
    engine = describe(executor=oi.Serial(buckets=[]))
    with pytest.raises(ValueError, match="device must be a GPU index"):
        engine.start(device=-1)
    for _ in range(2):  # a description starts as often as needed
        with engine.start() as e:
            assert e.generate([[5, 6, 7]], 2) == [[3, 4]]
    e.close()
    for call in (e.step, e.pending, e.info, e.trace_status, lambda: e.submit([1], 1)):
        with pytest.raises(RuntimeError, match="engine is closed"):
            call()


def run_cli(*args):
    return subprocess.run([sys.executable, "-m", "openinfer", *map(str, args)], capture_output=True, text=True)


def test_components_are_listed():
    listed = {(c["slot"], c["name"]): c for c in oi.components()}
    assert {("executor", "serial"), ("kv_manager", "kv_manager"), ("prefix_index", "hash"), ("prefix_index", "none"),
            ("scheduler", "split")} <= set(listed)
    assert listed["prefix_index", "hash"]["extensible"] and not listed["scheduler", "split"]["extensible"]
    assert listed["scheduler", "split"]["defaults"] == {"loop_streak": 8}
    assert json.loads(run_cli("components", "--json").stdout) == oi.components()
    text = run_cli("components").stdout
    assert "scheduler (built-in, not replaceable yet)\n  split: " in text and "prefix_index\n  hash: " in text


def test_serve_command(describe, tmp_path, monkeypatch, capsys):
    path = tmp_path / "run.json"
    describe(trace=oi.Trace(tmp_path / "t.json", steps=(0, 1))).save(path, port=8100, served_model_name="m")
    started = []
    monkeypatch.setattr("openinfer.engine.run_worker", lambda archive, device: started.append((json.loads(archive), device)) or 7)
    assert cli.main(["serve", str(path), "--port", "9000", "--device", "1", "--no-trace"]) == 7
    [(archive, device)] = started
    assert (archive["serve"]["port"], archive["serve"]["model"], archive["trace"], device) == (9000, "m", None, 1)

    archive["engine"]["kv"]["index"]["component"] = "radx"
    path.write_text(json.dumps(archive))
    assert cli.main(["serve", str(path)]) == 2
    assert capsys.readouterr().err.startswith("error: engine.kv.index: unknown component")
    describe().save(path)
    assert cli.main(["serve", str(path), "--device", "-1"]) == 2
    assert capsys.readouterr().err == "error: device must be a GPU index, got -1\n"
    assert len(started) == 1


@pytest.mark.skipif(_core.CUDA, reason="uses the CPU backend")
def test_the_worker_reads_the_archive(describe, capfd):
    # this checkpoint has no tokenizer, so the worker stops there: past the archive and its settings
    assert _serve.run_worker(json.dumps(describe().to_dict()), 0) == 1
    err = capfd.readouterr().err
    assert "tokenizer" in err and "engine." not in err
