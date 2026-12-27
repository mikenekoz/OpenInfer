"""`oi.serve`: a program in processes of its own, over HTTP. On the CPU backend there are no kernels, so
the engine's next token is the length of its row and a stage's outputs are its inputs."""

import base64
import importlib.util
import json
import os
import re
import signal
import socket
import subprocess
import sys
import textwrap
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

import openinfer as oi
from made_up import declare
from openinfer import _core
from test_graph import has_gpu

COMM_DIR = str(Path(__file__).resolve().parents[2] / "examples" / "comm")

pytest.importorskip("numpy")
TOKENIZER = Path(os.environ.get("OPENINFER_QWEN3_5_4B", Path.home() / "models/Qwen3.5-4B"))
needs_tokenizer = pytest.mark.skipif(not (TOKENIZER / "tokenizer.json").exists(), reason="no Qwen3.5-4B tokenizer")
pytestmark = pytest.mark.skipif(_core.CUDA and not has_gpu(), reason="no NVIDIA GPU available")

SCRIPT = """
    import json, os, sys, time
    from concurrent.futures import ThreadPoolExecutor
    import numpy as np
    import openinfer as oi

    checkpoint, tokenizer, port, log = sys.argv[1:5]

    class Echo(oi.Module):
        def forward(self, x):
            return x

    class Two(oi.Module):
        def forward(self, a, b):
            return {"a": a, "b": b}

    if GROUPS:                            # needs a compiler
        plus = oi.op("plus.cu")
        sys.path.insert(0, COMM_DIR)
        from collectives import all_reduce, make_transfer, shift
        moves = make_transfer()
    else:
        moves = None

    class Plus(oi.Module):
        def __init__(self, rank):
            self.ranks, self.by = [rank], 10 * rank

        def forward(self, x):
            return plus(x, by=self.by)

    class Reader(oi.Module):
        def __init__(self, groups):
            self.groups = groups

            if groups:
                self.first, self.second = (Plus(rank) for rank in (1, 2))

        def forward(self, step):
            n = step.seq_lens
            for group in self.groups.values():
                n = all_reduce(n, group)
            if self.groups:
                # 10 from rank 1 and 20 from rank 2, each on its own; then what the next but one rank has,
                # from the one before twice; every rank had the same but for what it added
                n = oi.broadcast(self.second(oi.broadcast(self.first(n))))
                mine = plus(n, by=self.groups["all"].rank)
                n = shift(shift(mine, self.groups["all"]), self.groups["all"])
            return {"oi.next_ids": n, "media": step.input("media", [oi.T, 2], oi.f32)}

    class Odd(ValueError):                # does not survive pickling
        def __init__(self, a, b):
            super().__init__(f"{a} and {b}")

    def work(command):                    # in a process of its own
        if command["do"] == "crash":
            raise KeyError("in the pool")
        if command["do"] == "die":
            os._exit(9)
        if command["do"] == "odd":
            raise Odd("one", "two")
        if command["do"] == "wait":
            time.sleep(60)
        assert os.getpid()!=command["parent"]
        rows=np.arange(2 * command.get("rows", 3), dtype=np.float32).reshape(-1, 2) + command.get("add", 0)
        return {f"x{i}":rows+i for i in range(command.get("handles",1))}

    def shapes(command):
        return {f"x{i}":oi.Input([command.get("rows",3),2],oi.f32) for i in range(command.get("handles",1))}

    def run(p, req):
        if not req.media:
            return p.lm.generate(req.tokens)
        command = json.loads(req.media[0].data)
        if command["do"] == "refuse":
            raise ValueError(f"no {req.media[0].kind} of {req.media[0].format}")
        if command["do"] == "nothing":
            return None
        if command["do"] == "late":
            try:
                time.sleep(2)
                p.enc(x=np.zeros((1, 2), np.float32))
                open(log, "w").write("went on")
            except BaseException:
                open(log, "w").write("cancelled")
                raise
        if command["do"] == "shards":
            x = np.full((3, 2), command["add"], dtype=np.float32)
            a = p.enc(x=oi.per_rank([x, x + 1]))
            b = p.enc2(x=a[1:])
            return p.lm.generate([5, 5, 5] + req.tokens, media=[a.on(1)[:1].at(0), b.at(1)])
        command["parent"]=os.getpid()
        if command["do"]=="threads":
            with ThreadPoolExecutor(4) as pool:
                calls=list(pool.map(p.work,[dict(command,do="wait")]*16))
            values=calls[-1]
        else:
            values=p.work(command)
        n=command.get("rows",3)
        handles = []
        for i in range(command.get("handles", 1)):
            handles.append(p.enc(x=values[f"x{i}"]))
            time.sleep(command.get("pause", 0))    # others get their calls in between
        if command["do"] in ("on", "cut"):
            # what one stage makes goes into another, wherever that is; then the same, cut in two
            handles = [p.enc2(x=h) for h in handles]
            if command["do"] == "cut" and n > 1:
                parts = [(p.enc2(x=h[:1]), p.enc2(x=h[1:])) for h in handles]
                tokens = [5] * (n * len(handles)) + req.tokens
                return p.lm.generate(tokens, media=[x for i, (a, b) in enumerate(parts) for x in (a.at(n * i), b.at(n * i + 1))])
        if command["do"] in ("twice", "both"):
            # one handle as two inputs, while the engine reads it too; or two handles that have to be there together
            y = p.two(a=handles[0], b=handles[-1])
            return p.lm.generate([5] * 2 * n + req.tokens, media=[handles[0].at(0), y["b"].at(n)])
        # as many tokens as there are rows, then the prompt
        tokens = [5] * (n * len(handles)) + req.tokens
        return p.lm.generate(tokens, media=[h.at(n * i) for i, h in enumerate(handles)])

    def stage(ranks):
        def build(groups):
            return oi.trace(Echo(), inputs={"x": oi.Input([oi.P, 2], oi.f32)})
        return oi.Stage(build if len(ranks[0]) > 1 else build({}), checkpoint, memory=MEMORY, max_items=64, ranks=ranks)

    enc, enc2 = stage(ENC), stage(ENC2)
    two = oi.Stage(oi.trace(Two(), inputs={n: oi.Input([oi.P, 2], oi.f32) for n in "ab"}), checkpoint, memory=8 << 20,
                   max_items=64, ranks=TWO)
    lm = oi.Engine(lambda groups: oi.trace(Reader(groups), inputs=oi.StepInputs(max_blocks=0)), checkpoint, memory=LM_MEMORY,
                   max_seq_len=60, max_rows=4, executor=oi.Serial(buckets=[1, 2, 4]), ranks=LM,
                   groups=GROUPS, transfer=moves)
    sys.exit(oi.serve(run, work=oi.host(work, out=shapes, workers=2), enc=enc, enc2=enc2, two=two, lm=lm, checkpoint=tokenizer, devices=DEVICES,
                      transfer_memory=TRANSFER, body_memory=4 << 20, host="127.0.0.1", port=int(port),
                      served_model_name="m", timeout=20))
"""

PLUS = """
#include "openinfer/kernel_abi.h"
#include <cuda_runtime.h>
OI_OP("i32 x[N] -> i32 y[N]")
OI_ATTRS { int32_t by; };
__global__ void plus(const int* x, int* y, int n, int by) { for (int i = 0; i < n; ++i) y[i] = x[i] + by; }
OI_EXPORT int32_t oi_run(const oi_context_t*, const oi_tensor_t* in, int32_t, oi_tensor_t* out, int32_t,
                         const void* attrs, size_t, void*, size_t, void* stream) {
    plus<<<1, 1, 0, static_cast<cudaStream_t>(stream)>>>(static_cast<const int*>(in[0].data),
        static_cast<int*>(out[0].data), static_cast<int>(in[0].shape[0]), *static_cast<const int*>(attrs));
    return OI_OK;
}
"""

PLACEMENTS = {
    "one rank": dict(ENC=[[0]], LM=[[0]], DEVICES=[0]),
    "two ranks": dict(ENC=[[0]], LM=[[1]], DEVICES=[0, 0]),
    "replicas": dict(ENC=[[0], [1]], LM=[[1], [2]], DEVICES=[0, 0, 0]),
    "a rank each": dict(ENC=[[0]], ENC2=[[1]], LM=[[2]], DEVICES=[0, 0, 0]),
    # an engine that is two ranks, twice; a stage next to one that follows
    "replicas of two": dict(ENC=[[0], [1]], LM=[[0, 1], [2, 3]], DEVICES=[0, 0, 0, 0]),
}


class Server:
    def __init__(self, tmp_path, placement, memory=8 << 20, transfer=2 << 20, wait=True):
        script = textwrap.dedent(SCRIPT)
        where = dict(LM_MEMORY=1 << 20, GROUPS=None, ENC2=[[0]], TWO=[[0]]) | (PLACEMENTS[placement] if isinstance(placement, str) else placement)
        for name, value in {**where, "MEMORY": memory, "TRANSFER": transfer, "COMM_DIR": COMM_DIR}.items():
            script = re.sub(rf"\b{name}\b", repr(value), script)
        (tmp_path / "program.py").write_text(script)
        (tmp_path / "config.json").write_text('{"vocab_size": 1000}')
        (tmp_path / "model.safetensors").write_bytes((2).to_bytes(8, "little") + b"{}")
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.port = s.getsockname()[1]
        self.log = tmp_path / "log"
        (tmp_path / "plus.cu").write_text(PLUS)
        env = {**os.environ, "PYTHONPATH": str(Path(oi.__file__).parents[1])}
        self.process = subprocess.Popen(
            [sys.executable, "program.py", str(tmp_path), str(TOKENIZER), str(self.port), str(self.log)],
            cwd=tmp_path, env=env, stderr=subprocess.PIPE, text=True)
        end = time.monotonic() + 60
        while wait:
            try:
                urllib.request.urlopen(self.url("/health"), timeout=5).close()
                return
            except (urllib.error.URLError, ConnectionError):
                if self.process.poll() is not None or time.monotonic() > end:
                    self.process.kill()
                    pytest.fail(f"the server did not start: {self.process.communicate()[1]}")
                time.sleep(0.05)

    def url(self, path):
        return f"http://127.0.0.1:{self.port}{path}"

    def children(self):
        out = subprocess.run(["ps", "-o", "pid=,args=", "--ppid", str(self.process.pid)], capture_output=True, text=True)
        return {int(line.split()[0]): line for line in out.stdout.splitlines() if " ps " not in line}

    def rank(self, r):
        return next(pid for pid, args in self.children().items() if f"--rank {r} " in args)

    def post(self, body, path="/v1/chat/completions", timeout=30):
        request = urllib.request.Request(self.url(path), json.dumps(body).encode(), {"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=timeout) as r:
                return r.status, r.read().decode()
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())["error"]["message"]

    def ask(self, command=None, kind="image_url", max_tokens=2, **body):
        content = [{"type": "text", "text": "Hi"}]
        if command is not None:
            data = base64.b64encode(json.dumps(command).encode()).decode()
            part = {"input_audio": {"data": data, "format": "wav"}, "image_url": {"url": f"data:image/png;base64,{data}"},
                    "video_url": {"url": f"data:video/mp4;base64,{data}"}}[kind]
            content.insert(0, {"type": kind, kind: part})
        body = {"messages": [{"role": "user", "content": content}], "max_tokens": max_tokens,
                "chat_template_kwargs": {"enable_thinking": False}, **body}
        status, answer = self.post(body)
        return status, json.loads(answer) if status == 200 and "stream" not in body else answer

    def stop(self, sig=signal.SIGTERM):
        """Exit code, stderr, and which of its processes outlived it."""
        children = self.children()
        if self.process.poll() is None:
            self.process.send_signal(sig)
        err = self.process.communicate(timeout=40)[1]
        end = time.monotonic() + 5
        while (left := [p for p in children if Path(f"/proc/{p}").exists()]) and time.monotonic() < end:
            time.sleep(0.05)
        return self.process.returncode, err, left


@pytest.fixture(params=PLACEMENTS)
def server(tmp_path, request):
    s = Server(tmp_path, request.param)
    yield s
    if s.process.poll() is None:
        s.process.kill()
        s.process.communicate()


@needs_tokenizer
def test_requests_go_through_run(server):
    status, plain = server.ask()
    assert status == 200, plain
    n = plain["usage"]["prompt_tokens"]
    assert plain["usage"]["completion_tokens"] == 2
    # rows go in front of the prompt; one placeholder per image and what the template puts around it
    status, image = server.ask({"do": "read", "rows": 4, "handles": 2})
    assert status == 200, image
    assert image["usage"]["prompt_tokens"] == n + 3 + 8
    # an equal question gets an equal answer, streamed or not
    assert server.ask({"do": "read", "rows": 4, "handles": 2})[1]["choices"] == image["choices"]
    status, stream = server.ask({"do": "read", "rows": 4, "handles": 2}, stream=True)
    chunks = [json.loads(line[6:]) for line in stream.splitlines() if line.startswith("data: {")]
    text = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks)
    assert status == 200 and stream.rstrip().endswith("data: [DONE]")
    assert text == image["choices"][0]["message"]["content"]
    # completions too
    status, text = server.post({"prompt": "Hi", "max_tokens": 1}, "/v1/completions")
    assert status == 200, text

    with ThreadPoolExecutor(12) as pool:
        asked = [{"do": ("go", "on", "cut")[i % 3], "rows": 1 + i % 5, "handles": 1 + i % 3, "add": i // 2}
                 for i in range(45)]
        for command, (status, answer) in zip(asked, pool.map(server.ask, asked)):
            assert status == 200, answer
            assert answer["usage"]["prompt_tokens"] == n + 3 + command["rows"] * command["handles"]
    code, err, left = server.stop()
    assert (code, left) == (0, []), err


@needs_tokenizer
def test_errors_stay_with_their_request(tmp_path):
    server = Server(tmp_path, "two ranks")
    try:
        assert server.ask({"do": "refuse"}) == (400, "no image of image/png")
        # this chat template knows no sound
        assert server.ask({"do": "refuse"}, "input_audio") == (400, "Unexpected item type in content.")
        assert server.ask({"do": "refuse"}, "video_url") == (400, "no video of video/mp4")
        status, message = server.ask({"do": "crash"})
        # what went wrong is in the log only
        assert (status, message) == (500, "the program failed on this request")
        assert server.ask({"do": "nothing"}) == (500, "the program failed on this request")
        # a process that dies takes its call with it and nothing else; there are two of them
        for _ in range(3):
            assert server.ask({"do": "die"}) == (500, "the program failed on this request")
        assert server.ask({"do": "odd"}) == (400, "Odd: one and two")
        assert [server.ask({"do": "read"})[0] for _ in range(4)] == [200] * 4
        # found by the stage, by the engine's process and by the front
        assert server.ask({"do": "go", "rows": 65}) == (400, "a call has 1..=64 items (max_items), got 65")
        assert server.ask({"do": "go", "rows": 30, "handles": 2})[0] == 400
        for url, want in [("http://localhost/x.png", "only data:<type>;base64,<data> URLs"), ("data:image/png;base64,?", "invalid base64")]:
            content = [{"type": "image_url", "image_url": {"url": url}}]
            status, message = server.post({"messages": [{"role": "user", "content": content}]})
            assert status == 400 and want in message, message
        # and it still works
        assert server.ask({"do": "read"})[0] == 200
        code, err, left = server.stop(signal.SIGINT)
        assert (code, left) == (0, []), err
        assert "KeyError: 'in the pool'" in err and 'raise KeyError("in the pool")' in err
        assert "run must return p.<engine>.generate" in err and "the process running 'work' died" in err
        assert "KeyboardInterrupt" not in err
    finally:
        server.process.kill()


@needs_tokenizer
@pytest.mark.parametrize("do", ["wait", "late", "threads"])
def test_a_client_that_leaves_cancels_its_run(tmp_path, do):
    server = Server(tmp_path, "one rank")
    try:
        data = base64.b64encode(json.dumps({"do": do}).encode()).decode()
        content = [{"type": "image_url", "image_url": {"url": f"data:image/png;base64,{data}"}}]
        with pytest.raises(TimeoutError):
            server.post({"messages": [{"role": "user", "content": content}]}, timeout=1)
        if do=="late":
            end = time.monotonic() + 10
            while not (server.log.exists() and server.log.read_text()) and time.monotonic() < end:
                time.sleep(0.05)
            assert server.log.read_text() == "cancelled"
        else:
            # Cancelling during execution frees host workers for the next request.
            assert server.ask({"do":"read"})[0]==200
        code, err, left = server.stop()
        assert (code, left) == (0, []), err
    finally:
        server.process.kill()


@needs_tokenizer
def test_a_dead_rank_ends_the_program(tmp_path):
    server = Server(tmp_path, "two ranks")
    try:
        assert server.ask({"do": "read"})[0] == 200
        children = server.children()
        # with requests in flight that have nothing to do with that rank, or that it will never answer
        with ThreadPoolExecutor(4) as pool:
            waiting = [pool.submit(server.ask, {"do": "wait"}) for _ in range(4)]
            time.sleep(0.5)
            os.kill(server.rank(1), signal.SIGKILL)
            start = time.monotonic()
            err = server.process.communicate(timeout=40)[1]
            assert time.monotonic() - start < 10
            assert [w.result()[0] for w in waiting] == [500] * 4
        assert server.process.returncode == 1 and "rank 1: its process ended" in err, err
        assert "Exception in thread" not in err and "Traceback" not in err, err
        assert not [p for p in children if Path(f"/proc/{p}").exists()]
    finally:
        server.process.kill()


@needs_tokenizer
def test_runs_do_not_hold_each_other_up(tmp_path):
    server = Server(tmp_path, "one rank")
    try:
        start = time.monotonic()
        with ThreadPoolExecutor(12) as pool:
            slow = [pool.submit(server.ask, {"do": "go", "pause": 1.5, "add": i}) for i in range(10)]
            time.sleep(0.3)
            assert server.ask()[0] == 200 and time.monotonic() - start < 1.2
            assert [s.result()[0] for s in slow] == [200] * 10
        assert time.monotonic() - start < 6
        # threads are used again
        threads = len(os.listdir(f"/proc/{server.process.pid}/task"))
        assert all(server.ask({"do": "go", "add": i})[0] == 200 for i in range(20))
        assert len(os.listdir(f"/proc/{server.process.pid}/task")) <= threads

        # stopping lets the requests that are here finish
        with ThreadPoolExecutor(1) as pool:
            last = pool.submit(server.ask, {"do": "go", "pause": 1.5, "add": 99})
            time.sleep(0.5)
            code, err, left = server.stop()
            assert (code, left) == (0, []), err
            assert last.result()[0] == 200
    finally:
        server.process.kill()


def has_nccl():
    return "OPENINFER_NCCL" in os.environ or importlib.util.find_spec("nvidia") and importlib.util.find_spec("nvidia.nccl")


@needs_tokenizer
@pytest.mark.skipif(not _core.CUDA or not has_nccl(), reason="needs a GPU and NCCL")
def test_ranks_of_an_engine_exchange_tensors(tmp_path):
    # each token is the row's length added up over the ranks, four times it, plus what ranks 1 and 2 add to it
    # and the number of the rank two before the first
    server = Server(tmp_path, dict(ENC=[[0]], LM=[[0, 1, 2, 3]], DEVICES=[0] * 4, GROUPS={"all": [[0, 1, 2, 3]]},
                                   LM_MEMORY=5 << 29))
    try:
        tokenizer = oi.Tokenizer(TOKENIZER)
        for rows in (1, 3):
            status, answer = server.ask({"do": "go", "rows": rows}, max_tokens=5)
            assert status == 200, answer
            n = answer["usage"]["prompt_tokens"]
            assert answer["choices"][0]["message"]["content"] == tokenizer.decode([4 * (n + i) + 10 + 20 + 2 for i in range(5)])
        code, err, left = server.stop()
        assert (code, left) == (0, []), err
    finally:
        server.process.kill()


# memory for the outputs of two calls
TWO = (2 << 18) + (64 << 10)


@needs_tokenizer
@pytest.mark.parametrize("placement", ["one rank", "two ranks", "a rank each"])
def test_requests_that_hold_parts_of_what_others_need(tmp_path, placement):
    server = Server(tmp_path, placement, memory=TWO, transfer=2 << 18)
    try:
        # each needs all the room there is, and gets the first half while others have the rest
        asked = [{"do": ("go", "on")[i % 2], "rows": 2, "handles": 2, "pause": 0.05, "add": 10 * i} for i in range(8)]
        start = time.monotonic()
        with ThreadPoolExecutor(8) as pool:
            assert [status for status, _ in pool.map(server.ask, asked)] == [200] * 8
        # far from the timeout, which would end it too
        assert time.monotonic() - start < 10
        # every handle is let go of as soon as its request is on its way, not when Python happens to run
        for i in range(12):
            assert server.ask({"do": "go", "rows": 2, "handles": 2, "add": 1000 + 10 * i})[0] == 200
        assert time.monotonic() - start < 15
        code, err, left = server.stop()
        assert (code, left) == (0, []), err
    finally:
        server.process.kill()


@needs_tokenizer
def test_sharded_stages_and_engine_over_http(tmp_path):
    pair = [[1, 0]]
    server = Server(tmp_path, dict(ENC=pair, ENC2=pair, LM=pair, DEVICES=[0, 0]))
    try:
        with ThreadPoolExecutor(4) as pool:
            results = list(pool.map(server.ask, [{"do": "shards", "add": i % 3} for i in range(9)]))
        for status, answer in results:
            assert status == 200, answer
            assert answer["usage"]["completion_tokens"] == 2
        code, err, left = server.stop()
        assert (code, left) == (0, []), err
    finally:
        server.process.kill()


@needs_tokenizer
def test_a_handle_that_a_stage_and_an_engine_read(tmp_path):
    # three ranks: what the first makes goes to the second, for two inputs, and to the third
    server = Server(tmp_path, dict(ENC=[[0]], TWO=[[1]], LM=[[2]], DEVICES=[0, 0, 0]))
    try:
        for i in range(12):
            status, answer = server.ask({"do": "twice", "rows": 4, "add": 100 * i})
            assert status == 200, answer
            # and nobody waits for it later either
            status, answer = server.ask({"do": "go", "rows": 4, "add": 100 * i})
            assert status == 200, answer
        code, err, left = server.stop()
        assert (code, left) == (0, []), err
    finally:
        server.process.kill()


@needs_tokenizer
@pytest.mark.parametrize("two, room", [([[0]], "enc has room for 262144 bytes of outputs"), ([[1]], "transfer_memory is 262144 bytes")])
def test_calls_that_would_never_run(tmp_path, two, room):
    # room for one output, where the stage makes them or where the other rank gets them
    memory = dict(memory=(1 << 18) + (64 << 10)) if two == [[0]] else dict(transfer=1 << 18)
    server = Server(tmp_path, dict(ENC=[[0]], TWO=two, LM=[[0]], DEVICES=[0] * (1 + two[0][0])), **memory)
    try:
        begun = time.monotonic()
        with ThreadPoolExecutor(6) as pool:
            never = [pool.submit(server.ask, {"do": "both", "handles": 2, "add": 100 * i}) for i in range(3)]
            fine = [pool.submit(server.ask, {"do": "twice", "add": 1000 * i}) for i in range(3)]
            assert [f.result() for f in never] == [
                (400, f"this call needs 524288 bytes of values at the same time, and {room}")] * 3
            assert [f.result()[0] for f in fine] == [200] * 3
        assert time.monotonic() - begun < 10
        code, err, left = server.stop()
        assert (code, left) == (0, []), err
    finally:
        server.process.kill()


@needs_tokenizer
def test_large_requests_are_taken_in_as_far_as_there_is_room(tmp_path):
    server = Server(tmp_path, "one rank")
    try:
        big = {"do": "read", "padding": "x" * (2 << 20)}  # 2.7 MiB in base64; there is room for 4
        assert server.ask(big)[0] == 200
        with ThreadPoolExecutor(3) as pool:
            held = pool.submit(server.ask, {**big, "do": "wait"})
            time.sleep(0.5)
            assert server.ask(big) == (503, "too many large requests in flight")
            assert server.ask({"do": "read"})[0] == 200
            server.process.kill()
            with pytest.raises(Exception):
                held.result()
    finally:
        server.process.kill()


@needs_tokenizer
def test_a_signal_during_startup_ends_it(tmp_path):
    def stop_after(delay):
        path = tmp_path / str(delay)
        path.mkdir()
        server = Server(path, "two ranks", wait=False)
        time.sleep(delay)
        children = server.children()
        start = time.monotonic()
        server.process.send_signal(signal.SIGTERM)
        try:
            server.process.communicate(timeout=15)
        except subprocess.TimeoutExpired:
            server.process.kill()
            return f"still running {delay} s after its start"
        while (left := [p for p in children if Path(f"/proc/{p}").exists()]) and time.monotonic() < start + 15:
            time.sleep(0.05)
        return f"left {left}" if left else None

    with ThreadPoolExecutor(5) as pool:
        assert [r for r in pool.map(stop_after, [0.3 + 0.2 * i for i in range(15)]) if r] == []


def test_wrong_programs(tmp_path):
    (tmp_path / "config.json").write_text('{"vocab_size": 64}')
    (tmp_path / "model.safetensors").write_bytes((2).to_bytes(8, "little") + b"{}")

    class Lengths(oi.Module):
        def forward(self, step):
            return {"oi.next_ids": step.seq_lens}

    def engine(**kw):
        return oi.Engine(oi.trace(Lengths(), inputs=oi.StepInputs(max_blocks=0)), tmp_path, memory=1 << 16,
                         max_seq_len=8, **kw)

    def several(ranks, build=lambda groups: oi.trace(Lengths(), inputs=oi.StepInputs(max_blocks=0)), groups=None):
        return oi.Engine(build, tmp_path, memory=1 << 16, max_seq_len=8, ranks=ranks, groups=groups)

    seen = []

    def uneven(groups):
        class Model(oi.Module):
            def forward(self, step):
                extra = {"x": step.input("x", [oi.T], oi.i32)} if len(seen) % 2 else {}
                seen.append(1)
                return {"oi.next_ids": step.seq_lens, **extra}
        return oi.trace(Model(), inputs=oi.StepInputs(max_blocks=0))

    reduce_op = declare("all_reduce", "i32 x[N] -> i32 y[N]", "comm")

    def lonely(groups):
        class Model(oi.Module):
            def forward(self, step):
                x = step.seq_lens
                tp = groups["tp"]
                return {"oi.next_ids": reduce_op(x, comm=tp) if tp.rank == 0 else x}
        return oi.trace(Model(), inputs=oi.StepInputs(max_blocks=0))

    def run(p, req):
        pass

    async def old_run(p, req):
        pass

    several([[0, 1]], uneven)  # User inputs may be local to a follower.
    for call, error, match in [
        (lambda: oi.serve(old_run, lm=engine()), TypeError, "ordinary function"),
        (lambda: oi.serve(None, lm=engine()), TypeError, "must be a function"),
        (lambda: oi.serve(run), ValueError, "needs an oi.Engine"),
        (lambda: oi.serve(run, lm=engine(), x=3), TypeError, "x: expected"),
        (lambda: oi.serve(run, lm=engine(ranks=[[1]])), ValueError, "nothing is on rank 0"),
        (lambda: oi.serve(run, lm=engine(ranks=[[0], [0]])), ValueError, "on rank 0 twice"),
        (lambda: oi.serve(run, lm=engine(), devices=[0, 1]), ValueError, "nothing is on rank 1"),
        (lambda: engine(ranks=[[0, 1]]), TypeError, "a function build"),
        (lambda: engine(ranks=[[0, 1], [2]]), ValueError, "as many ranks as the others"),
        (lambda: oi.serve(run, a=several([[0, 1]]), b=several([[1, 2]])), ValueError, "would wait for each other"),
        (lambda: several([[0, 1]]).start(), NotImplementedError, "oi.serve"),
        (lambda: several([[0, 1]]).save("x"), NotImplementedError, "oi.serve"),
        (lambda: several([[0, 1]], groups={"tp": 3}), ValueError, "for 3 ranks, but there are 2"),
        (lambda: several([[0, 1]], lambda g: None), TypeError, "a function that returns one"),

        (lambda: several([[0, 1]], lonely, {"tp": 2}), ValueError, "wait for each other for good.*rank 1 is done"),
        (lambda: engine(ranks=[0]), ValueError, "a list of replicas"),
        (lambda: oi.host(3), TypeError, "takes a function"),
        (lambda: oi.host(len, workers=0), ValueError, "positive"),
    ]:
        with pytest.raises(error, match=match):
            call()
