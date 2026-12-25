"""`oi.serve`: a program in processes of its own, over HTTP. On the CPU backend there are no kernels, so
the engine's next token is the length of its row and a stage's outputs are its inputs."""

import base64
import json
import os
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
from openinfer import _core
from test_graph import has_gpu

pytest.importorskip("numpy")
TOKENIZER = Path(os.environ.get("OPENINFER_QWEN3_5_4B", Path.home() / "models/Qwen3.5-4B"))
needs_tokenizer = pytest.mark.skipif(not (TOKENIZER / "tokenizer.json").exists(), reason="no Qwen3.5-4B tokenizer")
pytestmark = pytest.mark.skipif(_core.CUDA and not has_gpu(), reason="no NVIDIA GPU available")

SCRIPT = """
    import asyncio, json, os, sys
    import numpy as np
    import openinfer as oi

    checkpoint, tokenizer, port, log = sys.argv[1:5]

    class Echo(oi.Module):
        def forward(self, x):
            return x

    class Reader(oi.Module):
        def forward(self, step):
            return {"oi.next_ids": step.seq_lens, "media": step.input("media", [oi.T, 2], oi.f32)}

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
        return os.getpid(), np.arange(2 * command.get("rows", 3), dtype=np.float32).reshape(-1, 2) + command.get("add", 0)

    async def run(p, req):
        if not req.media:
            return p.lm.generate(req.tokens)
        command = json.loads(req.media[0].data)
        if command["do"] == "refuse":
            raise ValueError(f"no {req.media[0].kind} of {req.media[0].format}")
        if command["do"] == "nothing":
            return None
        if command["do"] == "wait":
            try:
                await asyncio.sleep(60)
            except asyncio.CancelledError:
                open(log, "w").write("cancelled")
                raise
        pid, rows = await p.work(command)
        assert pid != os.getpid()
        handles = []
        for i in range(command.get("handles", 1)):
            handles.append(p.enc(x=rows + i))
            await asyncio.sleep(command.get("pause", 0))    # others get their calls in between
        if command["do"] == "read":
            assert (await handles[-1].numpy() == rows + len(handles) - 1).all()
        # as many tokens as there are rows, then the prompt
        n = len(rows)
        tokens = [5] * (n * len(handles)) + req.tokens
        return p.lm.generate(tokens, media=[h.at(n * i) for i, h in enumerate(handles)])

    enc = oi.Stage(oi.trace(Echo(), inputs={"x": oi.Input([oi.P, 2], oi.f32)}), checkpoint, memory=MEMORY,
                   max_items=64, ranks=ENC)
    lm = oi.Engine(oi.trace(Reader(), inputs=oi.StepInputs(max_blocks=0)), checkpoint, memory=1 << 20, max_seq_len=60,
                   max_rows=4, executor=oi.Serial(decode_buckets=[1, 2, 4]), ranks=LM)
    sys.exit(oi.serve(run, work=oi.host(work, workers=2), enc=enc, lm=lm, checkpoint=tokenizer, devices=DEVICES,
                      transfer_memory=TRANSFER, body_memory=4 << 20, host="127.0.0.1", port=int(port),
                      served_model_name="m", timeout=20))
"""

PLACEMENTS = {
    "one rank": dict(ENC=[[0]], LM=[[0]], DEVICES=[0]),
    "two ranks": dict(ENC=[[0]], LM=[[1]], DEVICES=[0, 0]),
    "replicas": dict(ENC=[[0], [1]], LM=[[1], [2]], DEVICES=[0, 0, 0]),
}


class Server:
    def __init__(self, tmp_path, placement, memory=8 << 20, transfer=1 << 20, wait=True):
        script = textwrap.dedent(SCRIPT)
        for name, value in {**PLACEMENTS[placement], "MEMORY": memory, "TRANSFER": transfer}.items():
            script = script.replace(name, repr(value))
        (tmp_path / "program.py").write_text(script)
        (tmp_path / "config.json").write_text('{"vocab_size": 64}')
        (tmp_path / "model.safetensors").write_bytes((2).to_bytes(8, "little") + b"{}")
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.port = s.getsockname()[1]
        self.log = tmp_path / "log"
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
        asked = [{"do": "go", "rows": 1 + i % 5, "handles": 1 + i % 3, "add": i // 2} for i in range(36)]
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
def test_a_client_that_leaves_cancels_its_run(tmp_path):
    server = Server(tmp_path, "one rank")
    try:
        data = base64.b64encode(b'{"do": "wait"}').decode()
        content = [{"type": "image_url", "image_url": {"url": f"data:image/png;base64,{data}"}}]
        with pytest.raises(TimeoutError):
            server.post({"messages": [{"role": "user", "content": content}]}, timeout=1)
        end = time.monotonic() + 10
        while not server.log.exists() and time.monotonic() < end:
            time.sleep(0.05)
        assert server.log.read_text() == "cancelled"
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
        assert not [p for p in children if Path(f"/proc/{p}").exists()]
    finally:
        server.process.kill()


# memory for the outputs of two calls
TWO = (2 << 18) + (64 << 10)


@needs_tokenizer
@pytest.mark.parametrize("placement", ["one rank", "two ranks"])
def test_requests_that_hold_parts_of_what_others_need(tmp_path, placement):
    server = Server(tmp_path, placement, memory=TWO, transfer=2 << 18)
    try:
        # each needs all the room there is, and gets the first half while others have the rest
        asked = [{"do": "go", "rows": 2, "handles": 2, "pause": 0.05, "add": 10 * i} for i in range(8)]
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

    async def run(p, req):
        pass

    for call, error, match in [
        (lambda: oi.serve(lambda p, r: None, lm=engine()), TypeError, "async function"),
        (lambda: oi.serve(run), ValueError, "needs an oi.Engine"),
        (lambda: oi.serve(run, lm=engine(), x=3), TypeError, "x: expected"),
        (lambda: oi.serve(run, lm=engine(ranks=[[1]])), ValueError, "nothing is on rank 0"),
        (lambda: oi.serve(run, lm=engine(ranks=[[0], [0]])), ValueError, "two replicas on rank 0"),
        (lambda: oi.serve(run, lm=engine(), devices=[0, 1]), ValueError, "nothing is on rank 1"),
        (lambda: engine(ranks=[[0, 1]]), NotImplementedError, "tensor parallelism"),
        (lambda: engine(ranks=[0]), ValueError, "a list of replicas"),
        (lambda: oi.host(3), TypeError, "takes a function"),
        (lambda: oi.host(len, workers=0), ValueError, "positive"),
    ]:
        with pytest.raises(error, match=match):
            call()
