"""Tests for `openinfer.summarize_trace`, `TraceSummary`, CLI, and end-to-end CPU trace capture."""

import io
import json
from pathlib import Path
import subprocess
import sys

import pytest

import openinfer as oi
from openinfer import _core
from openinfer.summary import print_trace_summary

FIXTURES = Path(__file__).resolve().parents[2] / "crates" / "openinfer-core" / "tests" / "fixtures" / "trace"
SERVE_FIXTURE = FIXTURES / "serve_requests.json"


@pytest.fixture
def empty_checkpoint(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENINFER_NVCC", sys.executable)
    monkeypatch.setenv("OPENINFER_CUDA_ARCH", "80")
    (tmp_path / "config.json").write_text('{"vocab_size": 64}')
    (tmp_path / "model.safetensors").write_bytes((2).to_bytes(8, "little") + b"{}")
    return tmp_path


def test_summarize_serve_fixture(tmp_path):
    summary = oi.summarize_trace(SERVE_FIXTURE)
    assert isinstance(summary, oi.TraceSummary)
    assert isinstance(summary, dict)
    assert summary["schema_version"] == 1
    assert summary["gpu"] is None
    assert summary["requests"]["complete"] == 4
    assert summary["requests"]["finish"] == {"cancelled": 1, "length": 1, "stop": 2}
    assert summary["requests"]["incomplete"] == {"start_only": 1, "end_only": 1, "middle_only": 0}
    assert summary["requests"]["preemptions"] == 2
    assert summary["server"]["received"] == 5
    assert summary["server"]["complete"] == 4
    assert summary["server"]["chat"] == 4
    assert json.loads(json.dumps(summary)) == dict(summary)

    report = str(summary)
    assert report and report != dict.__str__(summary)
    assert "NaN" not in report and "inf" not in report

    buf = io.StringIO()
    print_trace_summary(str(SERVE_FIXTURE), file=buf)
    assert buf.getvalue().rstrip("\n") == report.rstrip("\n")

    with pytest.raises(OSError):
        oi.summarize_trace(tmp_path / "missing.json")
    bad = tmp_path / "bad.json"
    bad.write_text("not json")
    with pytest.raises(ValueError):
        oi.summarize_trace(bad)


def test_summary_cli():
    text_proc = subprocess.run(
        [sys.executable, "-m", "openinfer.summary", str(SERVE_FIXTURE)],
        check=True,
        capture_output=True,
        text=True,
    )
    expected = oi.summarize_trace(SERVE_FIXTURE)
    assert text_proc.stdout.rstrip("\n") == str(expected).rstrip("\n")

    json_proc = subprocess.run(
        [sys.executable, "-m", "openinfer.summary", str(SERVE_FIXTURE), "--json"],
        check=True,
        capture_output=True,
        text=True,
    )
    assert json.loads(json_proc.stdout) == dict(expected)


@pytest.mark.skipif(_core.CUDA, reason="uses the CPU backend")
def test_end_to_end_cpu_capture(empty_checkpoint, tmp_path):
    class Lengths(oi.Module):
        def forward(self, step):
            return {"oi.next_ids": step.seq_lens}

    graph = oi.trace(Lengths(), inputs=oi.StepInputs(max_blocks=0))
    cfg = dict(
        memory=1 << 16, max_seq_len=16, max_tokens=16, max_rows=2,
        executor=oi.Serial(decode_buckets=[]),
    )
    path = tmp_path / "trace.json"
    with oi.Engine(graph, empty_checkpoint, **cfg, trace=oi.Trace(path, steps=(0, 3), gpu="step")).start() as engine:
        req = engine.submit([5, 6, 7], 3)
        events = [engine.step() for _ in range(3)]
        assert events[-1] == [(req, 5, "length")]
        assert engine.trace_status()["state"] == "closed"

    summary = oi.summarize_trace(path)
    assert summary["quality"]["dropped"] == 0
    assert summary["quality"]["truncated"] == 0
    assert summary["quality"]["unknown_events"] == 0
    assert summary["quality"]["orphan_spans"] == 0
    assert summary["quality"]["unmatched_gpu_steps"] == 0

    assert summary["rounds"]["all"]["count"] == 3
    assert summary["rounds"]["idle"]["count"] == 0
    assert summary["rounds"]["prefill"]["count"] == 1
    assert summary["rounds"]["decode"]["count"] == 2

    assert summary["gpu"]["steps"] == 3
    assert summary["gpu"]["eager_steps"] == 3
    assert summary["gpu"]["graph_steps"] == 0

    assert summary["requests"]["complete"] == 1
    assert summary["requests"]["finish"] == {"length": 1}
    assert summary["requests"]["incomplete"] == {"start_only": 0, "end_only": 0, "middle_only": 0}
