"""Compare full GQA and Ring Pass-Q on the synthetic checkpoint."""

import sys
from pathlib import Path

import numpy as np
import pytest

import openinfer as oi
from openinfer import _core
from test_graph import has_gpu
from test_program import has_nccl

PASS_Q_DIR = Path(__file__).resolve().parents[2] / "examples" / "pass_q"
if str(PASS_Q_DIR) not in sys.path:
    sys.path.insert(0, str(PASS_Q_DIR))

import pass_q  # noqa: E402
import reference  # noqa: E402


def test_lse_merge_weighted_ratio():
    partials = np.array([10, 20, 30, 40], dtype=np.float32).reshape(4, 1, 1, 1)
    lses = (np.log([1, 2, 3, 4]) + 3.5).reshape(4, 1, 1)
    assert reference.merge_lse_numpy(partials, lses).item() == 30.0

    # Also verify when one rank has no local keys (`lse = -inf`): remaining ranks normalize cleanly.
    partials = np.array([999.0, 10.0, 30.0, -500.0], dtype=np.float32).reshape(4, 1, 1, 1)
    lses = np.array([-np.inf, np.log(1.0), np.log(3.0), -np.inf], dtype=np.float32).reshape(4, 1, 1)
    merged = float(reference.merge_lse_numpy(partials, lses, round_bf16=True)[0, 0, 0])
    assert np.isclose(merged, 25.0, atol=1e-6)


def test_pass_q_numpy_matches_full_attention_and_rotates_kv(tmp_path):
    cfg = reference.PassQConfig()
    weights = reference.write_synthetic_checkpoint(tmp_path, cfg)
    assert (tmp_path / "model.safetensors").is_file()
    assert (tmp_path / "config.json").is_file()

    prompts = [list(p) for p in reference.DEFAULT_PROMPTS]
    batch_ids = [0, 1, 2, 3]
    decode_steps = 6

    full_tokens, full_hiddens = reference.run_full_attention_reference(prompts, decode_steps, weights, cfg)
    sharded_tokens, records = reference.simulate_pass_q_numpy(prompts, batch_ids, decode_steps, weights, cfg, size=4)
    _, exact_records = reference.simulate_pass_q_numpy(
        prompts, batch_ids, decode_steps, weights, cfg, size=4, round_partial_bf16=False
    )

    assert sharded_tokens == full_tokens
    assert len(records) == 1 + decode_steps

    # Prefill: 4 requests * 8 tokens = 32 tokens, striped 2 per request on each rank -> 8 KV writes per rank.
    assert records[0].kv_writes_per_rank == [8, 8, 8, 8]

    # Decode steps 0..5: each rank owns exactly 1 request `(batch_id + decode_step) % 4` and appends 1 KV entry.
    for d in range(decode_steps):
        rec = records[1 + d]
        exact_rec = exact_records[1 + d]
        assert rec.kv_writes_per_rank == [1, 1, 1, 1]
        owners = [rec.owner_by_batch_id[bid][0] for bid in batch_ids]
        assert owners == [(bid + d) % 4 for bid in batch_ids]
        assert sorted(owners) == [0, 1, 2, 3]
        # Each rank's hidden state matches the corresponding request row in full Attention
        # (without quantizing partials, then with BF16 rounding before the merge at each layer).
        for b, bid in enumerate(batch_ids):
            r = (bid + d) % 4
            np.testing.assert_allclose(exact_rec.rank_hidden[r][0], full_hiddens[1 + d][b], rtol=1e-5, atol=1e-5)
            np.testing.assert_allclose(rec.rank_hidden[r][0], full_hiddens[1 + d][b], rtol=3e-2, atol=1e-1)


def test_double_buffer_graph():
    cp = oi.CommGroup("cp", [[0, 1, 2, 3]], world_rank=0)
    model = pass_q.PassQModel(reference.PassQConfig(), cp)
    graph = oi.trace(model, inputs=oi.StepInputs(max_blocks=4))
    nodes = graph.data["nodes"]
    q_ids = [n["outputs"][0] for n in nodes
             if graph.data["ops"][n["op"]]["name"].startswith(("qkv_rope_append", "exchange_q"))]

    def slots():
        plan = graph.memory_plan(T=4, B=4)
        return np.array([plan.slots[t][0] for t in q_ids]).reshape(model.cfg.layers, cp.size)

    for a, b, c, d in slots():
        assert a == c and b == d and a != b
    for node in nodes:
        node.pop("after", None)
    for offsets in slots():
        assert len(set(offsets)) == 4


def test_pass_q_engine_graphs_and_comm_order(tmp_path):
    cfg = reference.PassQConfig()
    reference.write_synthetic_checkpoint(tmp_path, cfg)

    lm_full = pass_q.build_engine(tmp_path, cfg, ranks=(0,), dual_stream=False, debug=True)
    assert len(lm_full._archives) == 1

    lm_sharded = pass_q.build_engine(tmp_path, cfg, ranks=(0, 1, 2, 3), dual_stream=False, debug=True)
    assert len(lm_sharded._archives) == 4
    assert lm_sharded._groups == {"world_size": 4, "groups": {"cp": [[0, 1, 2, 3]]}}
    assert lm_sharded.moves == [] and lm_sharded.transfer is None


@pytest.mark.skipif(not _core.CUDA or not has_gpu() or not has_nccl(), reason="requires CUDA and NCCL")
def test_pass_q_gpu(tmp_path, monkeypatch):
    monkeypatch.setenv("NCCL_MULTI_RANK_GPU_ENABLE", "1")
    prompts = list(reference.DEFAULT_PROMPTS)
    inputs = [{"batch_id": i} for i in range(4)]
    weights = reference.write_synthetic_checkpoint(tmp_path)
    tokens, records = reference.simulate_pass_q_numpy(prompts, list(range(4)), 6, weights)

    with pass_q.build_engine(tmp_path, ranks=(0,)).start(device=0) as engine:
        assert engine.generate(prompts, len(records), inputs=inputs) == tokens

    single = {}
    for dual_stream in (False, True):
        lm = pass_q.build_engine(tmp_path, dual_stream=dual_stream, debug=True)
        with lm.start(devices=[0] * 4) as engine:
            reqs = [engine.submit(p, len(records), inputs=x) for p, x in zip(prompts, inputs)]
            for step, record in enumerate(records):
                events = {req: token for req, token, _ in engine.step()}
                assert [events[req] for req in reqs] == record.next_ids
                for rank in range(4):
                    out = engine.last_outputs(rank=rank)
                    assert out["kv_writes"].item() == record.kv_writes_per_rank[rank]
                    if step:
                        assert out["owned_batch_id"].item() == (rank - step + 1) % 4
                        np.testing.assert_allclose(out["layer_out"][:1], record.rank_hidden[rank], rtol=0.02, atol=0.03)
                    if dual_stream:
                        prev = single[step, rank]
                        np.testing.assert_array_equal(out["owned_batch_id"], prev["owned_batch_id"])
                        np.testing.assert_allclose(out["layer_out"], prev["layer_out"], rtol=0.01, atol=0.02)
                    else:
                        single[step, rank] = out
