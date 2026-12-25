"""Qwen3.5-4B with images on OpenInfer.

    python Qwen3.5-4B-vision.py CHECKPOINT [--port 8000] [--vision-gpu 1]

Serves an OpenAI-compatible HTTP API; images come as `image_url` parts with `data:` URLs. Needs nvcc,
a GPU and pillow.

By default the vision encoder shares GPU 0 with the text model, and while it encodes an image the
others' tokens wait. `--vision-gpu` gives it a GPU of its own: then they do not.
"""

import argparse
import dataclasses
import io
from typing import NamedTuple

import numpy as np

import openinfer as oi
import qwen3_5
import vision

MAX_ITEMS = 2048  # tokens an image can take; larger images are scaled down (to about 1450 x 1450)
VISION = dataclasses.replace(vision.VisionConfig(), max_pixels=MAX_ITEMS * 32 * 32)
IMAGE_TOKEN = 248056  # <|image_pad|>


class Prepared(NamedTuple):
    tokens: list[int]
    images: list[dict]  # the vision stage's inputs
    firsts: list[int]  # each image's first token
    position_offset: np.ndarray


def prepare(tokens, media) -> Prepared:
    """On the CPU, in a process of its own: decode, scale and cut the images, and make room for them
    in the prompt."""
    from PIL import Image

    images, sizes = [], []
    for medium in media:
        if medium.kind != "image":
            raise ValueError(f"this model is served with images only, not {medium.kind}")
        try:
            image = Image.open(io.BytesIO(medium.data))
            image.load()
        except Exception as e:
            raise ValueError(f"cannot read an image ({medium.format}): {e}") from None
        inputs, size = vision.image_inputs(image, VISION)
        images.append(inputs)
        sizes.append(size)
    tokens, firsts, position_offset = vision.layout(tokens, IMAGE_TOKEN, sizes)
    return Prepared(tokens, images, firsts, position_offset)


async def run(p, req):
    if not req.media:
        return p.lm.generate(req.tokens)
    x = await p.prepare(req.tokens, req.media)
    media = [p.vision(**inputs).at(first) for inputs, first in zip(x.images, x.firsts)]
    return p.lm.generate(x.tokens, media=media, is_media=np.equal(x.tokens, IMAGE_TOKEN).astype(np.int32),
                         position_offset=x.position_offset)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--vision-gpu", type=int, help="a GPU for the vision encoder (default: GPU 0, with the text model)")
    a = ap.parse_args()
    apart = a.vision_gpu is not None

    text = qwen3_5.Config.from_checkpoint(a.checkpoint)
    stage = oi.Stage(vision.trace(VISION), a.checkpoint, memory=3 << 29, max_items=MAX_ITEMS,
                     ranks=[[1]] if apart else [[0]])
    lm = oi.Engine(
        qwen3_5.trace(text, max_blocks=256, media=True), a.checkpoint, memory=23 << 29, max_seq_len=4096, max_rows=16,
        # an image's tokens hold up the others' for as long as a step takes: about 80 ms for 256 (RTX 5060 Ti)
        max_tokens=256,
        kv=oi.KVManager(state_units=32, checkpoints=oi.StateCheckpoints(per_request=2, spacing=256)), ranks=[[0]])
    raise SystemExit(oi.serve(
        run, prepare=oi.host(prepare, workers=2), vision=stage, lm=lm,
        devices=[0, a.vision_gpu] if apart else [0],
        port=a.port, served_model_name="Qwen/Qwen3.5-4B",
        sampling_defaults={"temperature": 0.6, "top_p": 0.95, "top_k": 20},
    ))
