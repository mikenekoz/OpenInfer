"""How much requests with images hold up requests without, on a running Qwen3.5-4B-vision.py.

    python check_isolation.py URL [--seconds 10] [--side 1024] [--clients 2]

Streams a text-only reply over and over, first alone, then while `--clients` clients keep sending
images (each one new, so none is reused). Reports the time to the first token of the text requests and
the gaps between their tokens. With the vision encoder on a GPU of its own, the text model still does
the images' prefill; what must go is the encoding.
"""

import argparse
import base64
import io
import json
import threading
import time
import urllib.request

import numpy as np


def post(url, content, stream, max_tokens):
    body = {"messages": [{"role": "user", "content": content}], "temperature": 0, "max_tokens": max_tokens,
            "stream": stream, "chat_template_kwargs": {"enable_thinking": False}}
    request = urllib.request.Request(f"{url}/v1/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
    return urllib.request.urlopen(request, timeout=120)


def measure(url, seconds):
    firsts, gaps, end = [], [], time.perf_counter() + seconds
    while time.perf_counter() < end:
        last, first = time.perf_counter(), True
        with post(url, "Count from 1 to 100, separated by commas.", True, 64) as r:
            for line in r:
                if line.startswith(b"data: {") and b'"content"' in line:
                    now = time.perf_counter()
                    (firsts if first else gaps).append((now - last) * 1e3)
                    last, first = now, False
    return firsts, gaps


def main():
    from PIL import Image

    ap = argparse.ArgumentParser()
    ap.add_argument("url")
    ap.add_argument("--seconds", type=float, default=10)
    ap.add_argument("--side", type=int, default=1024)
    ap.add_argument("--clients", type=int, default=2)
    a = ap.parse_args()
    done, images = threading.Event(), [0] * a.clients

    def load(i):
        rng = np.random.default_rng(i)
        while not done.is_set():
            # smooth noise: like a photo for the encoder, small as a JPEG
            small = Image.fromarray(rng.integers(0, 256, (a.side // 32, a.side // 32, 3), np.uint8))
            jpeg = io.BytesIO()
            small.resize((a.side, a.side), Image.Resampling.BICUBIC).save(jpeg, "JPEG")
            data = base64.b64encode(jpeg.getvalue()).decode()
            content = [{"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{data}"}},
                       {"type": "text", "text": "What is this?"}]
            post(a.url, content, False, 1).read()
            images[i] += 1

    def report(what, firsts, gaps):
        f, g = np.array(firsts), np.array(gaps)
        print(f"{what}: first token {np.median(f):.0f} ms (max {f.max():.0f}); between tokens median {np.median(g):.1f}, "
              f"p99 {np.percentile(g, 99):.1f}, max {g.max():.1f} ms ({len(f)} requests)")

    measure(a.url, 1)
    report("text alone", *measure(a.url, a.seconds))
    clients = [threading.Thread(target=load, args=(i,)) for i in range(a.clients)]
    [t.start() for t in clients]
    time.sleep(1)
    before, start = sum(images), time.perf_counter()
    report("with images", *measure(a.url, a.seconds))
    rate = (sum(images) - before) / (time.perf_counter() - start)
    done.set()
    [t.join() for t in clients]
    print(f"images: {rate:.1f} per second, {a.side} x {a.side}")


if __name__ == "__main__":
    main()
