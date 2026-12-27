"""Manual local programs, also exercised on the CPU backend."""
import json

import pytest

import openinfer as oi
from openinfer import _core
from test_engine import empty_checkpoint  # noqa: F401
from test_graph import has_gpu

np = pytest.importorskip("numpy")
pytestmark = pytest.mark.skipif(_core.CUDA and not has_gpu(), reason="no NVIDIA GPU available")


class Echo(oi.Module):
    def forward(self, x):
        return x


class Reader(oi.Module):
    def forward(self, step):
        return {"oi.next_ids": step.seq_lens, "media": step.input("media", [oi.T, 2], oi.f32)}


def stage(path):
    def build(groups):
        return oi.trace(Echo(), inputs={"x": oi.Input([oi.P, 2], oi.f32)})
    return oi.Stage(build, path, ranks=[[1, 0]], memory=2 << 20, max_items=12)


def engine(path):
    def build(groups):
        return oi.trace(Reader(), inputs=oi.StepInputs(max_blocks=0))
    return oi.Engine(build, path, ranks=[[1, 0]], memory=2 << 20, max_seq_len=16, max_rows=2,
                     max_tokens=4, executor=oi.Serial(buckets=[1, 2]))


def test_manual_steps(empty_checkpoint):
    with engine(empty_checkpoint).start(devices=[0, 0]) as lm:
        assert lm.step() == []
        assert lm.last_outputs(rank=1) == {}
        x = np.arange(12, dtype=np.float32).reshape(6, 2)
        req = lm.submit(list(range(6)), 1, inputs={"media": oi.per_rank([x, x + 100])})
        assert lm.pending() == 1
        assert lm.step() == []
        assert lm.info(rank=1)["valid_t"] == 4
        for i in range(2):
            np.testing.assert_equal(lm.last_outputs(rank=i)["media"], x[:4] + 100 * i)
        assert lm.step_detailed() == [(req, 6, "length", None)]
        assert lm.info(rank=1)["seq"] == lm.info()["seq"] == 2
        assert lm.step() == []
        assert lm.last_outputs(rank=1) == {}
        req = lm.submit([3], 1)
        lm.cancel(req)
        assert lm.step() == [(req, None, "cancelled")]
        assert lm.step() == []
        assert lm.generate([[1, 2]], 2) == [[2, 3]]


def test_stage_shards(empty_checkpoint):
    a = np.arange(6, dtype=np.float32).reshape(3, 2)
    with stage(empty_checkpoint).start(devices=[0, 0]) as p:
        with pytest.raises(ValueError, match="shards"):
            p.stage(x=oi.per_rank([a]))
        h = p.stage(x=oi.per_rank([a, a + 1]))
        with pytest.raises(ValueError, match="rank"):
            h.numpy()
        duplicate = p.stage(x=oi.per_rank([a, a + 1]))
        assert duplicate.on(0)._value == h.on(0)._value
        selected = h.on(1)
        del duplicate
        np.testing.assert_equal(h.numpy(rank=0), a)
        np.testing.assert_equal(h.numpy(rank=1), a + 1)
        assert h.ready
        del h
        np.testing.assert_equal(selected.numpy(), a + 1)
        h = p.stage(x=oi.per_rank([a, a + 2]))
        np.testing.assert_equal(h.numpy(rank=1), a + 2)


def test_stage_to_stage_to_engine(empty_checkpoint):
    a = np.arange(6, dtype=np.float32).reshape(3, 2)
    block = stage(empty_checkpoint)
    with oi.start(devices=[0, 0], transfer_memory=1 << 20, first=block, second=block, lm=engine(empty_checkpoint)) as p:
        x = p.first(x=oi.per_rank([a, a + 1]))
        y = p.second(x=x[1:])
        req = p.lm.submit([1, 2], 1, inputs={"media": y.at(0)})
        events = []
        for _ in range(1000):
            events = p.lm.step()
            if events:
                break
        assert events == [(req, 2, "length")]
        for r in range(2):
            np.testing.assert_equal(p.lm.last_outputs(rank=r)["media"], a[1:] + r)
        z = p.second(x=x.on(1))
        np.testing.assert_equal(z.numpy(rank=0), a + 1)
        assert p.lm.generate([[1, 2, 3]], 1, inputs=[{"media": z.at(0)}]) == [[3]]


def test_follower_only_and_bad_input_recovery(empty_checkpoint):
    class Only(oi.Module):
        def __init__(self, pos):
            self.pos = pos

        def forward(self, step):
            out = {"oi.next_ids": step.seq_lens}
            if self.pos:
                out["features"] = step.input("features", [oi.T], oi.i32, after="last")
            return out

    def build(groups):
        return oi.trace(Only(groups["pair"].rank), inputs=oi.StepInputs(max_blocks=0))

    desc = oi.Engine(build, empty_checkpoint, memory=1 << 20, max_seq_len=16,
                     ranks=[[0, 1]], groups={"pair": 2}, max_tokens=4, max_rows=2, executor=oi.Serial(buckets=[]))
    with desc.start(devices=[0, 0]) as lm:
        with pytest.raises(ValueError, match="features"):
            lm.submit([1, 2], 1, inputs={"features": [1]})
        x = np.array([11, 12], dtype=np.int32)
        req = lm.submit([1, 2], 2, inputs={"features": oi.per_rank([x, x + 10])})
        assert lm.step() == [(req, 2, None)]
        assert lm.last_outputs(rank=0) == {}
        assert lm.last_outputs(rank=1)["features"].tolist() == [21, 22]
        assert lm.step() == [(req, 3, "length")]
        assert lm.last_outputs(rank=1)["features"].tolist() == [22]


def test_intermediate_step(empty_checkpoint):
    class Multi(oi.Module):
        @oi.entry(chunkable=True)
        def read(self, step):
            return step.input("x", [oi.T, 2], oi.i32)

        @oi.entry(positions="reuse")
        def refine(self, step, hidden: oi.Input([oi.T, 2], oi.i32)):
            return {"oi.next_ids": step.seq_lens, "hidden": hidden}

        @oi.entry
        def advance(self, step):
            return {"oi.next_ids": step.seq_lens}

    desc = oi.Engine(lambda groups: Multi(), empty_checkpoint, ranks=[[0, 1]],
                     memory=2 << 20, max_seq_len=16, max_tokens=4, max_rows=2,
                     executor=oi.Serial(buckets=[]))
    plan = json.dumps([
        {"entry": 0, "op": "scan", "start": 0, "end": 3, "source": None},
        {"entry": 1, "op": "call", "start": 1, "end": 3, "source": 0},
        {"entry": 2, "op": "loop", "start": 0, "end": 0, "source": 1},
    ])
    with desc.start(devices=[0, 0]) as lm:
        x = np.arange(6, dtype=np.int32).reshape(3, 2)
        req = lm.submit([2, 3, 4], 2, inputs={"x": oi.per_rank([x, x + 1])}, plan_json=plan)
        assert lm.step() == []
        np.testing.assert_equal(lm.last_outputs(rank=1)["output"], x + 1)
        assert lm.step() == [(req, 3, None)]
        np.testing.assert_equal(lm.last_outputs(rank=1)["hidden"], x[1:] + 1)
        assert lm.step() == [(req, 4, "length")]


def test_rewrite_kv_uses_original_positions_on_all_ranks(empty_checkpoint):
    class Multi(oi.Module):
        def __init__(self):
            self.kv = oi.CacheGroup.paged("kv", block_size=4)
            self.cache = self.kv.entry(k=oi.CachePart([4], oi.i32))

        @oi.entry(prefix_cache=True)
        def banana(self, step):
            return step.paged(self.kv).write_slots

        @oi.entry(positions="reuse", rewrite_kv=True)
        def refine(self, step, original: oi.Input([oi.T], oi.i32)):
            pages = step.paged(self.kv)
            return {"oi.next_ids": step.seq_lens, "original": original, "slots": pages.write_slots,
                    "table": pages.block_table, "pos": step.positions}

        @oi.entry
        def Locky_Mountains(self, step):
            return {"oi.next_ids": step.seq_lens}

    desc = oi.Engine(lambda groups: Multi(), empty_checkpoint, ranks=[[0, 1]],
                     memory=2 << 20, max_seq_len=16, max_tokens=16, max_rows=2,
                     executor=oi.Serial(buckets=[]))
    plan = json.dumps([
        {"entry": 0, "op": "call", "start": 0, "end": 10, "source": None},
        {"entry": 1, "op": "call", "start": 5, "end": 9, "source": 0},
        {"entry": 2, "op": "loop", "start": 0, "end": 0, "source": 1},
    ])
    with desc.start(devices=[0, 0]) as lm:
        # Only the page before the first rewrite can be reused on the second request.
        for count in (10, 6):
            req = lm.submit(list(range(10)), 2, plan_json=plan)
            assert lm.step() == []
            assert lm.info()["valid_t"] == count
            assert lm.step() == [(req, 10, None)]
            for rank in range(2):
                out = lm.last_outputs(rank=rank)
                assert out["pos"].tolist() == [5, 6, 7, 8]
                slots = [int(out["table"][0, t // 4]) * 4 + t % 4 for t in range(5, 9)]
                assert out["original"].tolist() == out["slots"].tolist() == slots
            assert lm.step() == [(req, 11, "length")]


def test_local_rpc_reports_worker_exit(empty_checkpoint):
    with oi.start(devices=[0, 0], lm=engine(empty_checkpoint)) as p:
        pending = p.lm.submit([1], 1)
        assert isinstance(pending, int)
        follower = p._ranks._processes[0]
        follower.kill()
        follower.wait(timeout=5)
        with pytest.raises(RuntimeError, match="rank|program"):
            p.lm.step()
        assert all(child.poll() is not None for child in p._ranks._processes)


def test_served_plan_preserves_shards_and_selection(empty_checkpoint):
    from openinfer.plan import RequestPlan
    from openinfer.program import ServedProgram, _Call, _ServedEngine, _ServedStage

    block, lm = stage(empty_checkpoint), engine(empty_checkpoint)
    with oi.start(devices=[0, 0], transfer_memory=1 << 20, first=block, second=block, lm=lm) as local:
        f = local.front
        parts = {
            "first": _ServedStage(f, 0, "first", block._archive, archives=block._archives),
            "second": _ServedStage(f, 1, "second", block._archive, archives=block._archives),
            "lm": _ServedEngine(f, 2, "lm", lm._archives),
        }
        plan = RequestPlan()
        p = ServedProgram(parts, _Call(), plan)
        a = np.arange(6, dtype=np.float32).reshape(3, 2)
        x = p.first(x=oi.per_rank([a, a + 1]))
        with pytest.raises(ValueError, match="rank"):
            x.on(2)
        with pytest.raises(ValueError, match="shards"):
            p.second(x=oi.per_rank([x.on(0)]))
        y = p.second(x=x[1:])
        gen = p.lm.generate([1, 2, 3], media=[x.on(1)[:1].at(0), y.at(1)])
        part, prompt, inputs, keep, operations = plan.finalize(gen).execute()
        assert part == 2 and len(keep) == 3
        first, second = inputs["media"][0], inputs["media"][1]
        assert first[0] == second[0] and first[1][0] != second[1][0]
        req = local.lm._engine.submit(prompt, 1, (), 0, inputs=inputs, checkpoint_hints=(), plan_json=operations,
                                      temperature=0, top_p=1, top_k=0, min_p=0, seed=0, top_logprobs=None)
        for _ in range(1000):
            events = local.lm.step()
            if events:
                break
        assert events == [(req, 3, "length")]
        np.testing.assert_equal(local.lm.last_outputs(rank=1)["media"], a + 1)
        np.testing.assert_equal(local.lm.last_outputs(rank=0)["media"], np.vstack([a[:1] + 1, a[1:]]))


def test_small_output_pool(empty_checkpoint):
    def build(groups):
        return oi.trace(Echo(), inputs={"x": oi.Input([oi.P, 2], oi.f32)})

    block = oi.Stage(build, empty_checkpoint, ranks=[[0, 1]], memory=320 << 10, max_items=16)
    with block.start(devices=[0, 0]) as p:
        x = np.ones((2, 2), np.float32)
        # Only one value fits per member. Read the pairs in opposite orders.
        a = p.stage(x=oi.per_rank([x, x + 1]))
        b = p.stage(x=oi.per_rank([x + 2, x + 3]))
        np.testing.assert_equal(a.numpy(rank=0), x)
        np.testing.assert_equal(b.numpy(rank=1), x + 3)
        np.testing.assert_equal(b.numpy(rank=0), x + 2)
        np.testing.assert_equal(a.numpy(rank=1), x + 1)



def test_dependent_calls_to_same_group_stage(empty_checkpoint):
    a = np.arange(12, dtype=np.float32).reshape(6, 2)
    with stage(empty_checkpoint).start(devices=[0, 0]) as p:
        h = p.stage(x=oi.per_rank([a, a + 10]))
        for _ in range(5):
            h = p.stage(x=h[1:])
        for r in range(2):
            np.testing.assert_equal(h.numpy(rank=r), a[5:] + 10 * r)


def test_group_retry_with_opposite_shards(empty_checkpoint):
    def build(groups):
        return oi.trace(Echo(), inputs={"x": oi.Input([oi.P, 2], oi.f32)})

    block = oi.Stage(build, empty_checkpoint, ranks=[[1, 0]], memory=320 << 10, max_items=16)
    with oi.start(devices=[0, 0], block=block, lm=engine(empty_checkpoint)) as p:
        x = np.ones((2, 2), np.float32)
        a = p.block(x=oi.per_rank([x, x + 1]))
        np.testing.assert_equal(a.numpy(rank=0), x)
        for i in range(4):
            unused = p.block(x=x + 10 + i)
            del unused
        b = p.block(x=oi.per_rank([x + 2, x + 3]))
        data = oi.per_rank([b.on(0).at(0), a.on(1).at(0)])
        req = p.lm.submit([1, 2], 1, inputs={"media": data})
        for _ in range(1000):
            events = p.lm.step()
            if events:
                break
        assert events == [(req, 2, "length")]
        for r in range(2):
            np.testing.assert_equal(p.lm.last_outputs(rank=r)["media"], x + 2 - r)



def test_different_stage_input_names_per_rank(empty_checkpoint):
    from openinfer.plan import RequestPlan, StageSpec

    class Right(oi.Module):
        def forward(self, y):
            return y

    def build(groups):
        if groups["pair"].rank == 0:
            return oi.trace(Echo(), inputs={"x": oi.Input([oi.P, 2], oi.f32)})
        return oi.trace(Right(), inputs={"y": oi.Input([oi.P, 2], oi.f32)})

    block = oi.Stage(build, empty_checkpoint, ranks=[[1, 0]], groups={"pair": 2},
                     memory=2 << 20, max_items=12)
    x = np.ones((3, 2), np.float32)
    spec = StageSpec.from_archive("block", 0, block._archive, None, archives=block._archives)
    with pytest.raises(ValueError, match="items"):
        RequestPlan().record_stage(spec, {"x": x, "y": x[1:]})
    inputs = {"x": oi.per_rank([x, None]), "y": oi.per_rank([None, x + 2])}
    result = RequestPlan().record_stage(spec, inputs)
    assert tuple(result.shape) == (3, 2)
    with block.start(devices=[0, 0]) as p:
        h = p.stage(**inputs)
        np.testing.assert_equal(h.numpy(rank=0), x)
        np.testing.assert_equal(h.numpy(rank=1), x + 2)



@pytest.mark.skipif(not _core.CUDA, reason="requires CUDA and NCCL")
def test_user_collective_in_stage_shares_step_order_with_engine(empty_checkpoint):
    from test_program import COMM_DIR, has_nccl
    if not has_nccl():
        pytest.skip("requires NCCL")
    reduce_sum = oi.op(f"{COMM_DIR}/kernel/all_reduce.cu")

    class Sum(oi.Module):
        def __init__(self, pair):
            self.pair = pair

        def forward(self, x):
            with oi.stream("link"):
                return reduce_sum(x, comm=self.pair)

    def build(groups):
        return oi.trace(Sum(groups["pair"]), inputs={"x": oi.Input([oi.P, 2], oi.f32)})

    block = oi.Stage(build, empty_checkpoint, ranks=[[1, 0]], groups={"pair": 2},
                     memory=2 << 30, max_items=16)
    with oi.start(devices=[0, 0], block=block, lm=engine(empty_checkpoint)) as p:
        x = np.arange(4, dtype=np.float32).reshape(2, 2)
        for i in range(2):
            h = p.block(x=oi.per_rank([x, x + 10 + i]))
            assert p.lm.generate([[1, 2]], 1, inputs=[{"media": h.at(0)}]) == [[2]]
            for r in range(2):
                assert p.lm.info(rank=r)["seq"] == 2 * (i + 1)
                np.testing.assert_equal(p.lm.last_outputs(rank=r)["media"], 2 * x + 10 + i)
