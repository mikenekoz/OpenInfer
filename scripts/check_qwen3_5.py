"""examples/qwen3_5 against HuggingFace transformers: the same questions about images, a video and text, and
greedy replies that have to be the same.

Two halves, because they need different environments and the GPU cannot hold both models:

    python check_qwen3_5.py reference CHECKPOINT OUT.npz     # torch, transformers, torchcodec, pillow; ffmpeg
    python check_qwen3_5.py compare URL OUT.npz              # against a running Qwen3.5-4B.py; numpy

Asks one at a time, then all at once. Greedy replies can part ways where two tokens are about as likely, as
sums are rounded in another order: a difference is reported with how close HF was at that point.
"""

import argparse
import base64
import io
import json
import subprocess
import tempfile
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np

NEW_TOKENS = 24


def png(size, shapes):
    from PIL import Image, ImageDraw

    image = Image.new("RGB", size, "white")
    for kind, box, color in shapes:
        getattr(ImageDraw.Draw(image), kind)(box, fill=color)
    out = io.BytesIO()
    image.save(out, "PNG")
    return out.getvalue()


def clip():
    """Four seconds of a red circle that moves to the right, over a background that turns from white to
    blue halfway."""
    from PIL import Image, ImageDraw

    frames = []
    for i in range(120):
        image = Image.new("RGB", (320, 240), "white" if i < 60 else "#a0c0ff")
        ImageDraw.Draw(image).ellipse((20 + 220 * i // 119, 80, 80 + 220 * i // 119, 140), fill="red")
        frames.append(image.tobytes())
    with tempfile.NamedTemporaryFile(suffix=".mp4") as f:
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "320x240",
                        "-r", "30", "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", f.name],
                       input=b"".join(frames), check=True)
        return f.read()


def questions():
    """name -> parts, each a kind and a text or a file. `red` and `blue` have equal tokens and different images."""
    red = png((640, 480), [("ellipse", (60, 80, 360, 380), "red"), ("rectangle", (420, 200, 600, 400), "green")])
    blue = png((640, 480), [("rectangle", (60, 80, 360, 380), "blue"), ("ellipse", (420, 60, 600, 240), "orange")])
    small = png((256, 256), [("rectangle", (40, 40, 216, 216), "purple")])
    shapes = ("text", "List every shape in the picture with its color.")
    return {
        "red": [("image", red), shapes],
        "blue": [("image", blue), shapes],
        "two": [("text", "Here is picture A:"), ("image", small), ("text", "and here is picture B:"), ("image", red),
                ("text", "Which picture has more shapes? Explain briefly.")],
        "video": [("video", clip()), ("text", "What moves, in which direction, and what else changes?")],
        "text": [("text", "Name three primary colors.")],
    }


def reference(checkpoint, path):
    import torch
    from PIL import Image
    from transformers import AutoProcessor
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForConditionalGeneration

    processor = AutoProcessor.from_pretrained(checkpoint)
    # HF's own implementations of attention part ways at close calls too
    model = Qwen3_5ForConditionalGeneration.from_pretrained(checkpoint, dtype=torch.bfloat16, attn_implementation="eager")
    model = model.cuda().eval()
    out, files = {}, tempfile.TemporaryDirectory()
    for name, parts in questions().items():
        content = []
        for i, (kind, data) in enumerate(parts):
            out[f"{name}.{i}.{kind}"] = np.frombuffer(data.encode() if kind == "text" else data, np.uint8)
            if kind == "image":
                data = Image.open(io.BytesIO(data))
            elif kind == "video":
                with open(f"{files.name}/{name}{i}.mp4", "wb") as f:
                    f.write(data)
                data = f.name
            content.append({"type": kind, kind: data})
        inputs = processor.apply_chat_template([{"role": "user", "content": content}], add_generation_prompt=True,
                                               enable_thinking=False, tokenize=True, return_dict=True,
                                               return_tensors="pt").to("cuda")
        n = inputs["input_ids"].shape[1]
        done = model.generate(**inputs, max_new_tokens=NEW_TOKENS, do_sample=False, top_k=None, top_p=None,
                              temperature=None, output_scores=True, return_dict_in_generate=True)
        tokens = [t for t in done.sequences[0, n:].tolist() if t not in processor.tokenizer.all_special_ids]
        best = torch.stack(done.scores)[: len(tokens), 0].float().topk(2).values
        out[f"{name}.prompt"], out[f"{name}.margin"] = np.array(n), (best[:, 0] - best[:, 1]).cpu().numpy()
        out[f"{name}.reply"] = np.array([processor.tokenizer.decode(tokens[: k + 1]) for k in range(len(tokens))])
        print(f"{name}: {n} tokens: {processor.tokenizer.decode(tokens)!r}")
    np.savez(path, **out)


def compare(url, path):
    ref = np.load(path)
    asked = {}
    for key in ref.files:
        name, *rest = key.split(".")
        if len(rest) == 2:  # the very files that HF got
            kind, data = rest[1], ref[key].tobytes()
            if kind == "text":
                part = {"type": "text", "text": data.decode()}
            else:
                mime = "image/png" if kind == "image" else "video/mp4"
                part = {"type": f"{kind}_url", f"{kind}_url": {"url": f"data:{mime};base64,{base64.b64encode(data).decode()}"}}
            asked.setdefault(name, []).append(part)

    def ask(name):
        body = {"messages": [{"role": "user", "content": asked[name]}], "temperature": 0, "max_tokens": NEW_TOKENS,
                "chat_template_kwargs": {"enable_thinking": False}}
        start = time.perf_counter()
        request = urllib.request.Request(f"{url}/v1/chat/completions", json.dumps(body).encode(),
                                         {"Content-Type": "application/json"})
        answer = json.load(urllib.request.urlopen(request, timeout=120))
        took, got = time.perf_counter() - start, answer["choices"][0]["message"]["content"].strip()
        assert answer["usage"]["prompt_tokens"] == ref[f"{name}.prompt"], "the prompt has another length"
        so_far = [str(s).strip() for s in ref[f"{name}.reply"]]
        if got == so_far[-1]:
            return f"equal to HF ({took:.2f} s)"
        k = next((k for k, s in enumerate(so_far) if not got.startswith(s)), len(so_far) - 1)
        return f"DIFFERENT from token {k}, where HF's first two are {ref[f'{name}.margin'][k]:.3f} apart: {got!r}"

    for name in asked:
        print(f"  {name}: {ask(name)}")
    names = list(asked) * 4
    with ThreadPoolExecutor(16) as pool:
        answers = list(pool.map(ask, names))
    print(f"  {len(names)} at once: {sum(a.startswith('equal') for a in answers)} equal to HF")
    print("".join(f"    {n}: {a}\n" for n, a in zip(names, answers) if not a.startswith("equal")), end="")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["reference", "compare"])
    ap.add_argument("what", help="reference: the checkpoint; compare: the server's URL")
    ap.add_argument("file")
    a = ap.parse_args()
    (reference if a.mode == "reference" else compare)(a.what, a.file)
