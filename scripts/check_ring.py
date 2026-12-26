"""examples/ring_attention against the usual attention on one GPU: the same prompts, the log-probabilities
of what comes next compared.

    python check_ring.py QWEN3.5-4B-CHECKPOINT [--gpus 0,0 --gpus 0,1,2,3 ...]

Prompts are of 10 to 5000 tokens: some fit in a step, some take several, some go on from what the prefix
cache has. They are sent one at a time and all at once. The numbers cannot be equal to the bit, as sums
are made in another order: the first line says how much the usual attention differs from itself when
prompts are batched in another way.

What it is compared with, the same layers with the usual attention, is served by this script itself (--usual).
"""

import argparse
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np

EXAMPLES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "examples")
WORDS = "the river was slow and a boat went by with nobody in it while rain fell on the hills and then".split()


def usual(checkpoint: str, memory: int):
    """An engine with the attention layers of Qwen3.5-4B, on one GPU: the text model without the other ones."""
    import openinfer as oi

    sys.path.insert(0, os.path.join(EXAMPLES, "qwen3_5"))
    import qwen3_5

    cfg = qwen3_5.Config.from_checkpoint(checkpoint)
    model = qwen3_5.Qwen3_5(cfg)
    model.layers = oi.ModuleList(layer for i, layer in enumerate(model.layers) if cfg.is_full_attention(i))
    graph = oi.trace(model, oi.StepInputs(max_blocks=8192 // qwen3_5.BLOCK))
    return oi.Engine(graph, checkpoint, memory=memory, max_seq_len=8192, max_tokens=2048, max_rows=16)


def serve_usual(checkpoint, port, memory_gb):
    import openinfer as oi

    return oi.serve(lambda p, req: oi.generate(p.lm.forward, req.tokens), lm=usual(checkpoint, int(memory_gb * (1 << 30))), port=port)


def prompts():
    rng = np.random.default_rng(0)
    text = lambda n: " ".join(rng.choice(WORDS, n))  # noqa: E731
    shared = text(700)
    return [text(n) for n in (8, 17, 40, 63, 64, 65, 200, 500, 1300, 2100, 4800)] + [f"{shared} {text(n)}" for n in (5, 60, 300)]


def ask(port, checkpoint, gpus, memory_gb):
    """Two lists, one at a time and all at once: for each prompt the top log-probabilities of 4 tokens. `gpus`: those
    of the ring, or None for the usual attention."""
    script = [os.path.abspath(__file__), checkpoint, "--usual"] if gpus is None else [
        os.path.join(EXAMPLES, "ring_attention", "ring.py"), checkpoint, "--gpus", gpus]
    command = [sys.executable, *script, "--port", str(port), "--memory-gb", str(memory_gb)]
    server = subprocess.Popen(command, stderr=subprocess.PIPE, text=True)
    url = f"http://127.0.0.1:{port}"
    try:
        while True:
            try:
                urllib.request.urlopen(f"{url}/health", timeout=2).close()
                break
            except OSError:
                if server.poll() is not None:
                    sys.exit(f"{' '.join(command)} did not start:\n{server.stderr.read()}")
                time.sleep(0.2)

        def one(prompt):
            body = {"prompt": prompt, "max_tokens": 4, "temperature": 0, "logprobs": 5, "ignore_eos": True}
            request = urllib.request.Request(f"{url}/v1/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
            return json.load(urllib.request.urlopen(request, timeout=300))["choices"][0]["logprobs"]

        start = time.perf_counter()
        alone = [one(p) for p in prompts()]
        middle = time.perf_counter()
        with ThreadPoolExecutor(16) as pool:
            together = list(pool.map(one, prompts()))
        print(f"  ({'usual attention' if gpus is None else f'ring on GPUs {gpus}'}: {middle - start:.1f} s one at a time, "
              f"{time.perf_counter() - middle:.1f} s together)", flush=True)
        return alone, together
    finally:
        server.send_signal(signal.SIGTERM)
        server.wait()


def compare(name, xs, ys):
    differ, equal, n = [], 0, 0
    for request, (x, y) in enumerate(zip(xs, ys)):
        for offset, (a, b, s, t) in enumerate(zip(x["top_logprobs"], y["top_logprobs"], x["tokens"], y["tokens"])):
            differ += [abs(a[w] - b[w]) for w in a if w in b]
            n, equal = n + 1, equal + (s == t)
            if s != t:
                print(f"  request {request}, token {offset}: {s!r} {a} / {t!r} {b}")
                break  # what follows is about another text
    print(f"{name:44s} log-probabilities differ by {np.mean(differ):.4f} on average, {np.max(differ):.3f} at most;"
          f" next token equal {equal}/{n}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("--gpus", action="append", help="as for ring.py; can be given several times (default: 0)")
    ap.add_argument("--memory-gb", type=float, default=5, help="on each rank")
    ap.add_argument("--port", type=int, default=8731)
    ap.add_argument("--usual", action="store_true", help="only serve the usual attention")
    a = ap.parse_args()
    if a.usual:
        sys.exit(serve_usual(a.checkpoint, a.port, a.memory_gb))
    alone, together = ask(a.port, a.checkpoint, None, max(5, a.memory_gb))
    compare("usual attention, alone / together", alone, together)
    for i, gpus in enumerate(a.gpus or ["0"]):
        x, y = ask(a.port + i + 1, a.checkpoint, gpus, a.memory_gb)
        compare(f"usual / ring on GPUs {gpus}, alone", alone, x)
        compare(f"usual / ring on GPUs {gpus}, together", together, y)
