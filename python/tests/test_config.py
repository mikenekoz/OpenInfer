"""Tests for `oi.Engine` descriptions, component nodes, archive I/O, CLI, and `LocalEngine` lifecycle."""

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

import openinfer as oi
from openinfer import _core
from openinfer import __main__ as cli
from openinfer.config import _UNSET


@pytest.fixture
def empty_checkpoint(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENINFER_NVCC", sys.executable)
    monkeypatch.setenv("OPENINFER_CUDA_ARCH", "80")
    (tmp_path / "config.json").write_text('{"vocab_size": 64}')
    (tmp_path / "model.safetensors").write_bytes((2).to_bytes(8, "little") + b"{}")
    return tmp_path


@pytest.fixture
def simple_graph():
    class Lengths(oi.Module):
        def forward(self, step):
            return {"oi.next_ids": step.seq_lens}

    return oi.trace(Lengths(), inputs=oi.StepInputs(max_blocks=0))


def test_component_conversion_and_errors(tmp_path):
    radix = oi.Component("my_radix", fanout=16)
    assert radix.to_dict() == {"component": "my_radix", "fanout": 16}
    assert "my_radix" in repr(radix) and "fanout=16" in repr(radix)

    nested = oi.Component(
        "composite",
        root_dir=tmp_path / "cache",
        stages=[oi.HashIndex(), {"fallback": oi.NoIndex(), "path": Path("/tmp/sub")}],
        checkpoints=oi.StateCheckpoints(per_request=3),
        omitted=_UNSET,
        explicit_null=None,
    )
    assert nested.to_dict() == {
        "component": "composite",
        "root_dir": str(tmp_path / "cache"),
        "stages": [{"component": "hash"}, {"fallback": {"component": "none"}, "path": "/tmp/sub"}],
        "checkpoints": {"per_request": 3},
        "explicit_null": None,
    }

    assert oi.SplitScheduler().to_dict() == {"component": "split"}
    assert oi.SplitScheduler(decode_streak=4).to_dict() == {"component": "split", "decode_streak": 4}
    assert oi.KVManager().to_dict() == {"component": "kv_manager"}
    kv = oi.KVManager(
        state_units=48,
        index=oi.HashIndex(),
        checkpoints=oi.StateCheckpoints(per_request=2, spacing=256),
    )
    assert kv.to_dict() == {
        "component": "kv_manager",
        "state_units": 48,
        "index": {"component": "hash"},
        "checkpoints": {"per_request": 2, "spacing": 256},
    }
    assert "KVManager(" in repr(kv) and "StateCheckpoints(" in repr(kv)
    assert oi.NoIndex().to_dict() == {"component": "none"}
    assert oi.Serial().to_dict() == {"component": "serial"}
    assert oi.Serial(decode_buckets=[1, 2, 4]).to_dict() == {"component": "serial", "decode_buckets": [1, 2, 4]}
    assert oi.StateCheckpoints().to_dict() == {}

    with pytest.raises(TypeError):
        oi.SplitScheduler(8)
    with pytest.raises(TypeError):
        oi.StateCheckpoints(2, 256)

    for bad_name in ("", 123, None):
        with pytest.raises(ValueError):
            oi.Component(bad_name)
    with pytest.raises(ValueError, match="component"):
        oi.Component("hash", component="other")

    with pytest.raises(TypeError, match="bad_obj"):
        oi.Component("custom", bad_obj=object())
    with pytest.raises(TypeError, match="bad_nested"):
        oi.Component("custom", bad_nested=[{1, 2}])
    with pytest.raises(TypeError, match="spacing"):
        oi.StateCheckpoints(spacing=object())


def test_resolved_archive_and_defaults(simple_graph, empty_checkpoint):
    desc = oi.Engine(simple_graph, empty_checkpoint, memory=1 << 16, max_seq_len=32)
    archive = desc.to_dict()

    assert archive["version"] == _core.ARCHIVE_VERSION == 1
    assert archive["openinfer_version"] == oi.__version__
    assert archive["model"]["checkpoint"] == os.path.abspath(empty_checkpoint)
    assert archive["model"]["graph"] == simple_graph.data
    assert archive["engine"] == {
        "memory": 1 << 16,
        "max_seq_len": 32,
        "max_tokens": 2048,
        "max_rows": 64,
        "scheduler": {"component": "split", "decode_streak": 8},
        "kv": {
            "component": "kv_manager",
            "state_units": None,
            "index": {"component": "hash"},
            "checkpoints": {"per_request": 2, "spacing": 256},
        },
        "executor": {"component": "serial", "decode_buckets": None},
    }
    assert archive["trace"] is None
    assert archive["serve"] is None
    assert "Engine" in repr(desc) and "split" in repr(desc)

    archive["engine"]["kv"]["state_units"] = 999
    assert desc.to_dict()["engine"]["kv"]["state_units"] is None


def test_description_errors_with_paths(simple_graph, empty_checkpoint):
    base = dict(memory=1 << 16, max_seq_len=32)

    with pytest.raises(ValueError, match=r"engine\.kv\.index.*radx"):
        oi.Engine(simple_graph, empty_checkpoint, **base, kv=oi.KVManager(index=oi.Component("radx")))

    with pytest.raises(ValueError, match=r"engine\.scheduler.*unknown_param"):
        oi.Engine(
            simple_graph,
            empty_checkpoint,
            **base,
            scheduler=oi.Component("split", unknown_param=1),
        )

    with pytest.raises(ValueError, match=r"engine\.kv"):
        oi.Engine(simple_graph, empty_checkpoint, **base, kv=oi.KVManager(state_units="many"))
    with pytest.raises(ValueError, match=r"engine\.max_rows"):
        oi.Engine(simple_graph, empty_checkpoint, **base, max_rows="many")

    with pytest.raises(ValueError, match=r"engine\.kv\.index"):
        oi.Engine(simple_graph, empty_checkpoint, **base, kv=oi.KVManager(index=None))


def test_save_load_serve_merge_and_version_warning(simple_graph, empty_checkpoint, tmp_path):
    desc = oi.Engine(
        simple_graph,
        empty_checkpoint,
        memory=1 << 16,
        max_seq_len=32,
        max_rows=8,
        kv=oi.KVManager(state_units=16, index=oi.NoIndex()),
        executor=oi.Serial(decode_buckets=[]),
    )

    plain = tmp_path / "plain.json"
    desc.save(plain)
    assert oi.Engine.load(plain).to_dict() == desc.to_dict()

    with_serve = tmp_path / "serve.json"
    desc.save(
        with_serve,
        port=8100,
        served_model_name="demo-model",
        sampling_defaults={"temperature": 0.6},
    )
    assert desc.to_dict()["serve"] is None

    loaded = oi.Engine.load(with_serve)
    assert loaded.to_dict()["serve"] == {
        "host": "0.0.0.0",
        "port": 8100,
        "model": "demo-model",
        "sampling_defaults": {"temperature": 0.6},
        "max_pending": 256,
        "timeout": 600.0,
    }

    overridden = tmp_path / "serve_override.json"
    loaded.save(overridden, port=9200, host="127.0.0.1")
    loaded2 = oi.Engine.load(overridden)
    assert loaded2.to_dict()["serve"] == {
        "host": "127.0.0.1",
        "port": 9200,
        "model": "demo-model",
        "sampling_defaults": {"temperature": 0.6},
        "max_pending": 256,
        "timeout": 600.0,
    }

    mismatch_path = tmp_path / "version_mismatch.json"
    raw = json.loads(with_serve.read_text(encoding="utf-8"))
    raw["openinfer_version"] = "0.0.0-other"
    mismatch_path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.warns(UserWarning, match="0.0.0-other"):
        reloaded = oi.Engine.load(mismatch_path)
    assert reloaded.to_dict()["openinfer_version"] == oi.__version__


def test_old_methods_and_removed_api(simple_graph, empty_checkpoint):
    assert not hasattr(oi, "serve")
    with pytest.raises(TypeError):
        oi.Engine(simple_graph, empty_checkpoint, memory=1 << 16, max_seq_len=32, state_units=8)
    with pytest.raises(TypeError):
        oi.Engine(simple_graph, empty_checkpoint, memory=1 << 16, max_seq_len=32, decode_buckets=[])

    desc = oi.Engine(simple_graph, empty_checkpoint, memory=1 << 16, max_seq_len=32)
    expected = (
        "oi.Engine is a description; call engine.start() for an in-process engine "
        "or engine.serve() for an HTTP server"
    )
    for call in (
        lambda: desc.submit([1], 1),
        lambda: desc.step(),
        lambda: desc.step_detailed(),
        lambda: desc.generate([[1]], 1),
        lambda: desc.cancel(0),
        lambda: desc.pending(),
        lambda: desc.info(),
        lambda: desc.last_outputs(),
        lambda: desc.trace_status(),
        lambda: desc.stop_trace(),
    ):
        with pytest.raises(TypeError) as exc:
            call()
        assert str(exc.value) == expected


def test_components_api_and_cli():
    comps = oi.components()
    assert isinstance(comps, list) and comps
    assert [(c["slot"], c["name"]) for c in comps] == sorted((c["slot"], c["name"]) for c in comps)
    for entry in comps:
        assert {"slot", "extensible", "name", "doc", "crate", "defaults"} <= set(entry)

    by_name = {}
    for entry in comps:
        by_name.setdefault(entry["name"], set()).add(entry["slot"])
    for expected in ("split", "kv_manager", "hash", "none", "serial"):
        assert expected in by_name
    assert "prefix_index" in by_name["hash"]
    assert "prefix_index" in by_name["none"]
    assert len({
        next(iter(by_name["split"])),
        next(iter(by_name["kv_manager"])),
        "prefix_index",
        next(iter(by_name["serial"])),
    }) == 4

    json_proc = subprocess.run(
        [sys.executable, "-m", "openinfer", "components", "--json"],
        check=True,
        capture_output=True,
        text=True,
    )
    assert json.loads(json_proc.stdout) == comps

    text_proc = subprocess.run(
        [sys.executable, "-m", "openinfer", "components"],
        check=True,
        capture_output=True,
        text=True,
    )
    for expected in ("split", "kv_manager", "hash", "none", "serial"):
        assert expected in text_proc.stdout
    if any(not entry["extensible"] for entry in comps):
        assert "(built-in, not replaceable yet)" in text_proc.stdout


def test_cli_serve_bad_archive_exits_2(simple_graph, empty_checkpoint, tmp_path, monkeypatch, capsys):
    archive = oi.Engine(simple_graph, empty_checkpoint, memory=1 << 16, max_seq_len=32).to_dict()
    archive["engine"]["kv"]["index"] = {"component": "radx"}
    bad_path = tmp_path / "bad_archive.json"
    bad_path.write_text(json.dumps(archive), encoding="utf-8")

    def forbid_popen(*args, **kwargs):
        raise AssertionError("worker process must not be spawned on config error")

    with monkeypatch.context() as m:
        m.setattr(subprocess, "Popen", forbid_popen)
        assert cli.main(["serve", str(bad_path)]) == 2
        err = capsys.readouterr().err
        assert err.startswith("error: ")
        assert "engine.kv.index" in err and "radx" in err

    proc = subprocess.run(
        [sys.executable, "-m", "openinfer", "serve", str(bad_path)],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 2
    assert proc.stderr.startswith("error: ")
    assert "engine.kv.index" in proc.stderr and "radx" in proc.stderr


@pytest.mark.skipif(_core.CUDA, reason="uses the CPU backend")
def test_local_engine_context_manager_and_close(simple_graph, empty_checkpoint):
    desc = oi.Engine(
        simple_graph,
        empty_checkpoint,
        memory=1 << 16,
        max_seq_len=16,
        max_tokens=16,
        max_rows=2,
        executor=oi.Serial(decode_buckets=[]),
    )
    with desc.start() as engine:
        assert isinstance(engine, oi.LocalEngine)
        assert engine.generate([[5, 6, 7]], 2) == [[3, 4]]

    engine.close()  # idempotent
    for closed_call in (
        engine.step,
        engine.step_detailed,
        engine.pending,
        engine.info,
        lambda: engine.submit([1], 1),
        lambda: engine.generate([], 1),
    ):
        with pytest.raises(RuntimeError, match="engine is closed"):
            closed_call()

    with desc.start() as engine2:
        assert engine2.generate([[9]], 1) == [[1]]
