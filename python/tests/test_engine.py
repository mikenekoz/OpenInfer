import os
import subprocess
from pathlib import Path

import pytest

import openinfer as oi
from openinfer import _core
from test_graph import has_gpu, load_example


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

    def run(prefix_cache):
        engine = oi.Engine(graph, checkpoint, memory=3 << 30, max_seq_len=64, max_tokens=64,
                           max_rows=2, decode_buckets=[1, 2], prefix_cache=prefix_cache)
        tokens = engine.generate(prompts, max_new_tokens=8)
        assert [len(seq) for seq in tokens] == [8, 8]
        assert engine.info()["graph_steps"] > 0
        return tokens

    assert run(True) == run(False)
