"""Stages on the CPU backend and, without kernels, on a GPU: graphs whose outputs are their inputs."""

import gc

import pytest

import openinfer as oi
from openinfer import _core
from test_engine import empty_checkpoint  # noqa: F401 (a fixture)
from test_graph import has_gpu

np = pytest.importorskip("numpy")
pytestmark = pytest.mark.skipif(_core.CUDA and not has_gpu(), reason="no NVIDIA GPU available")


class Echo(oi.Module):
    def forward(self, x, tag, offsets):
        return {"rows": x, "tag": tag}


def echo(checkpoint, *, dtype=oi.f32, memory=4 << 20, **kw):
    graph = oi.trace(Echo(), inputs={"x": oi.Input([oi.P, 2], dtype), "tag": oi.Input([oi.B], oi.i32),
                                     "offsets": oi.CallOffsets()})
    return oi.Stage(graph, checkpoint, memory=memory, **{"max_items": 8, **kw})


class Reader(oi.Module):
    """The next token is the row's length; the input comes out as it was."""

    def forward(self, step):
        return {"oi.next_ids": step.seq_lens, "media": step.input("media", [oi.T, 2], oi.f32)}


def reader(checkpoint, **kw):
    return oi.Engine(oi.trace(Reader(), inputs=oi.StepInputs(max_blocks=0)), checkpoint, memory=1 << 20,
                     max_seq_len=16, max_rows=2, executor=oi.Serial(decode_buckets=[1, 2]), **{"max_tokens": 4, **kw})


def rows(first, n):
    return np.arange(first, first + 2 * n, dtype=np.float32).reshape(n, 2)


def test_calls_are_batched_and_shared(empty_checkpoint):  # noqa: F811
    with echo(empty_checkpoint, max_items=8).start() as p:
        a, b, c = [p.stage(x=rows(i, n), tag=i)["rows"] for i, n in [(0, 5), (100, 3), (200, 4)]]
        assert (a.shape, a.dtype, len(a), a.ready) == ((5, 2), "f32", 5, False)
        assert p.info()["waiting_calls"] == 3
        assert a.numpy().tolist() == rows(0, 5).tolist()
        # b was in the same batch, c needs the next
        assert (b.ready, c.ready) == (True, False)
        assert b.numpy().tolist() == rows(100, 3).tolist() and c.numpy().tolist() == rows(200, 4).tolist()

        again = p.stage(x=rows(0, 5), tag=0)
        assert again["rows"].ready and again["tag"].numpy().tolist() == [0]
        assert p.stage(x=rows(0, 5), tag=1)["tag"].numpy().tolist() == [1]
        info = p.info()
        assert (info["computed"], info["reused"]) == (8, 2)


def test_bf16_and_a_single_output(empty_checkpoint):  # noqa: F811
    class One(oi.Module):
        def forward(self, x):
            return x

    graph = oi.trace(One(), inputs={"x": oi.Input([oi.P, 2], oi.bf16)})
    with oi.Stage(graph, empty_checkpoint, memory=4 << 20, max_items=4).start() as p:
        out = p.stage(x=[[1, 2.5], [-3, 1 + 2**-8]])
        assert isinstance(out, oi.Handle) and out.numpy().tolist() == [[1, 2.5], [-3, 1]]


def test_an_engine_reads_a_stage(empty_checkpoint):  # noqa: F811
    with oi.start(enc=echo(empty_checkpoint), lm=reader(empty_checkpoint)) as p:
        image, other = p.enc(x=rows(1, 5), tag=0)["rows"], p.enc(x=rows(50, 2), tag=1)["rows"]
        req = p.lm.submit(list(range(9)), 2, inputs={"media": [image.at(1), other.at([6, 8])]})
        want = np.zeros((9, 2), np.float32)
        want[1:6], want[[6, 8]] = rows(1, 5), rows(50, 2)
        # the request holds what it reads
        del image, other
        gc.collect()
        seen = []
        while p.lm.pending():
            events = p.lm.step()
            seen.append(p.lm.last_outputs()["media"])
        assert events == [(req, 10, "length")]
        assert [len(s) for s in seen] == [4, 4, 1, 1]
        assert np.concatenate(seen).tolist() == [*want.tolist(), [0, 0]]
        # and afterwards nobody does: other calls may take the memory
        assert p.info()["evicted"] == 0
        assert p.lm.generate([[1, 2, 3]], 2) == [[3, 4]]
        assert p.lm.last_outputs()["media"].tolist() == [[0, 0]]


def test_requests_without_handles_do_not_wait(empty_checkpoint):  # noqa: F811
    # one call per batch, one batch per step of the engine
    with oi.start(enc=echo(empty_checkpoint, max_calls=1), lm=reader(empty_checkpoint)) as p:
        images = [p.enc(x=rows(100 * i, 2), tag=i)["rows"] for i in range(3)]
        late = p.lm.submit([1, 2, 3], 1, inputs={"media": images[2].at(0)})
        plain = p.lm.submit([4, 5], 1)
        assert p.lm.step() == [(plain, 2, "length")]
        assert p.lm.step() == []
        assert p.lm.step() == [(late, 3, "length")]


def test_backpressure(empty_checkpoint):  # noqa: F811
    # 256 KiB units; two outputs a call
    with oi.start(enc=echo(empty_checkpoint, memory=5 << 18, max_calls=1), lm=reader(empty_checkpoint)) as p:
        assert p.info()["output_bytes"] == 4 << 18
        held = [p.enc(x=rows(100 * i, 2), tag=i) for i in range(2)]
        assert held[1]["rows"].numpy().tolist() == rows(100, 2).tolist()
        # there is no room left, but those two can wait in host memory
        late = p.enc(x=rows(900, 2), tag=9)
        assert late["rows"].numpy().tolist() == rows(900, 2).tolist()
        assert p.lm.generate([[1, 2, 3]], 1, inputs=[{"media": p.enc(x=rows(700, 2), tag=7)["rows"].at(0)}]) == [[3]]
        assert p.lm.last_outputs()["media"].tolist() == [*rows(700, 2).tolist(), [0, 0]]
        # and come back as they were
        assert [h["rows"].numpy().tolist() for h in held] == [rows(0, 2).tolist(), rows(100, 2).tolist()]
        del held, late
        gc.collect()

        # one request ends in the very step in which the other could not start
        pairs = [[p.enc(x=rows(i, 1), tag=i)["rows"], p.enc(x=rows(i + 50, 1), tag=i)["rows"]] for i in (1, 2, 3)]
        asked = [p.lm.submit([1, 2, 3], 1, inputs={"media": [a.at(0), b.at(1)]}) for a, b in pairs]
        del pairs
        events = []
        while p.lm.pending():
            events += p.lm.step()
        assert events == [(r, 3, "length") for r in asked]
        # more than there will ever be
        many = [p.enc(x=rows(10 * i, 1), tag=i)["rows"] for i in range(5)]
        with pytest.raises(ValueError, match="its values take 1310720 bytes, but their stage has 1048576"):
            p.lm.submit(list(range(9)), 1, inputs={"media": [h.at(i) for i, h in enumerate(many)]})


def test_errors(empty_checkpoint):  # noqa: F811
    stage, engine = echo(empty_checkpoint), reader(empty_checkpoint)
    with pytest.raises(TypeError, match="is a description"):
        stage(x=rows(0, 1), tag=0)
    with pytest.raises(TypeError, match="lm: expected an oi.Stage or oi.Engine"):
        oi.start(lm=3)
    with pytest.raises(ValueError, match="at least one"):
        oi.start()
    with oi.start(enc=stage, lm=engine) as p:
        with pytest.raises(AttributeError, match="named 'dec'"):
            p.dec
        with pytest.raises(ValueError, match=r"no input 'y' \(its inputs: \['tag', 'x'\]\)"):
            p.enc(x=rows(0, 1), y=0)
        with pytest.raises(ValueError, match='"tag" is missing'):
            p.enc(x=rows(0, 1))
        with pytest.raises(ValueError, match="1..=8 items"):
            p.enc(x=rows(0, 9), tag=0)
        h = p.enc(x=rows(0, 3), tag=0)["rows"]
        for tokens, match in [([0, 1], "3 rows but"), ([2, 1, 3], "increasing"), (-1, "not negative")]:
            with pytest.raises(ValueError, match=match):
                h.at(tokens)
        with pytest.raises(TypeError, match="integers"):
            h.at([0.5, 1, 2])
        for media, error, match in [
            (h, TypeError, r"with handle.at\(...\)"),
            ([h.at(0), 1], TypeError, "cannot hold anything else"),
            (h.at(3), ValueError, "within the 5 prompt tokens; got 3..6"),
            ([h.at(1), h.at(0)], ValueError, "in order of tokens"),
        ]:
            with pytest.raises(error, match=match):
                p.lm.submit([1] * 5, 1, inputs={"media": media})
        assert p.lm.pending() == 0
    # closed: a handle can still be dropped
    with pytest.raises(RuntimeError, match="closed"):
        h.numpy()
    del h


def test_wrong_stages(empty_checkpoint):  # noqa: F811
    with pytest.raises(ValueError, match="outputs; those of one call with"):
        echo(empty_checkpoint, max_items=1 << 18).start()

    class NoItems(oi.Module):
        def forward(self, x):
            return x

    graph = oi.trace(NoItems(), inputs={"x": oi.Input([oi.B, 2], oi.f32)})
    with pytest.raises(ValueError, match="no input has a first dimension of P"):
        oi.Stage(graph, empty_checkpoint, memory=1 << 20, max_items=4)
    with pytest.raises(ValueError, match="has no tokens"):
        oi.Stage(oi.trace(Reader(), inputs=oi.StepInputs(max_blocks=0)), empty_checkpoint, memory=1 << 20, max_items=4)
