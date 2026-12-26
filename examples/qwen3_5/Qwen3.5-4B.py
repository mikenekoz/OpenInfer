"""Qwen3.5-4B on OpenInfer: text, images and videos.

    python Qwen3.5-4B.py CHECKPOINT [--port 8000] [--gpus 0,1] [--vision-gpu 2]

Serves an OpenAI-compatible HTTP API; images come as `image_url` parts and videos as `video_url` parts,
both with `data:` URLs. Needs nvcc and a GPU; for images the package pillow, for videos also av.

By default the vision encoder shares GPU 0 with the text model, and while it encodes an image the
others' tokens wait. `--vision-gpu` gives it a GPU of its own: then they do not. With several `--gpus`
the text model's layers are split over them (tensor parallelism).
"""

import argparse
import dataclasses

import openinfer as oi
import qwen3_5
import vision

MAX_ITEMS = 2048  # tokens an image or a video can take; larger ones are scaled down (to about 1450 x 1450)
VISION = dataclasses.replace(vision.VisionConfig(), max_pixels=MAX_ITEMS * 32 * 32,
                             video_max_pixels=MAX_ITEMS * 2 * 32 * 32)


def make_run(cfg: vision.VisionConfig, tokenizer, **video_options):
    layout = vision.prompt_layout(cfg, tokenizer)

    def run(p, req):
        if not req.media:
            return oi.generate(p.lm.forward, req.tokens)
        layout.check(req.tokens, req.media)
        specs = [vision.probe(cfg, medium, **video_options) for medium in req.media]
        features = []
        for medium, spec in zip(req.media, specs):
            cut = p.decode(medium, spec)
            features.append([p.vision(patches=cut["patches"][s:e], hw=cut["hw"][s:e])
                             for s, e in vision.group_items(cfg, spec)])
        x = layout(req.tokens, specs, features)
        media = [call.inputs["out"].at(call.first) for call in x.calls]
        return oi.generate(p.lm.forward, x.tokens, media=media, is_media=x.is_media,
                           position_offset=vision.position_offset(x))

    return run


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--gpus", type=lambda s: [int(g) for g in s.split(",")], default=[0], help="of the text model")
    ap.add_argument("--memory-gb", type=float, default=11.5, help="for the text model, on each of its GPUs")
    ap.add_argument("--vision-gpu", type=int, help="of the vision encoder (default: the text model's first)")
    a = ap.parse_args()
    n, apart = len(a.gpus), a.vision_gpu is not None

    cut, cut_out = vision.cutter(VISION)
    run = make_run(VISION, oi.Tokenizer(a.checkpoint), fps=2, min_frames=4, max_frames=64)
    text = qwen3_5.Config.from_checkpoint(a.checkpoint)
    stage = oi.Stage(vision.trace(VISION), a.checkpoint, memory=3 << 29, max_items=MAX_ITEMS,
                     ranks=[[n]] if apart else [[0]])
    lm = oi.Engine(
        lambda groups: qwen3_5.trace(text, max_blocks=256, media=True, tp=groups["tp"]), a.checkpoint,
        ranks=[list(range(n))], groups={"tp": n}, memory=int(a.memory_gb * (1 << 30)), max_seq_len=4096, max_rows=16,
        # an image's tokens hold up the others' for as long as a step takes: about 80 ms for 256 (RTX 5060 Ti)
        max_tokens=256,
        kv=oi.KVManager(state_units=32, checkpoints=oi.StateCheckpoints(per_request=2, spacing=256)))
    raise SystemExit(oi.serve(
        run, decode=oi.host(cut, out=cut_out, workers=2), vision=stage, lm=lm,
        devices=[*a.gpus, a.vision_gpu] if apart else a.gpus,
        port=a.port, served_model_name="Qwen/Qwen3.5-4B",
        sampling_defaults={"temperature": 0.6, "top_p": 0.95, "top_k": 20},
    ))
