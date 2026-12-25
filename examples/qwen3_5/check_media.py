"""Check Qwen3.5's images against HuggingFace transformers, one part at a time: the text model given
the vectors HF's encoder made, the vision stage and the work before it, then both together.

Two halves, as for `hf_reference.py` / `compare_hf.py`: they need different environments, and the
GPU cannot hold both models.

    python check_media.py reference CHECKPOINT OUT.npz     # torch, transformers, pillow
    python check_media.py compare CHECKPOINT OUT.npz       # openinfer, pillow

`compare --part text` checks, per prompt: every layer's hidden state, the last logits, the greedy
continuation and the logits along HF's (teacher forcing). Prompts take several steps, so images
are cut. Then, with prefix caching: two prompts with equal tokens and different images, each asked
twice, still answer as HF does.

`--part vision`: the patches cut from each image, the laid out prompt, and the encoder's layers and
output, with all images in one batch and with each alone.

`--part both`: from images to text, on one GPU, the vectors never leaving it.

    python check_media.py http URL OUT.npz                 # against a running Qwen3.5-4B-vision.py

asks the same questions over HTTP, one at a time and all at once.
"""

import argparse

import numpy as np

NEW_TOKENS = 24
VISION_LAYERS = (0, 3, 11, 23)


def draw(size, shapes):
    from PIL import Image, ImageDraw

    image = Image.new("RGB", size, "white")
    d = ImageDraw.Draw(image)
    for kind, box, color in shapes:
        getattr(d, kind)(box, fill=color)
    return image


def conversations():
    """name -> message content. `red` and `blue` have equal tokens and different images."""
    red = draw((640, 480), [("ellipse", (60, 80, 360, 380), "red"), ("rectangle", (420, 200, 600, 400), "green")])
    blue = draw((640, 480), [("rectangle", (60, 80, 360, 380), "blue"), ("ellipse", (420, 60, 600, 240), "orange")])
    small = draw((256, 256), [("rectangle", (40, 40, 216, 216), "purple")])
    ask = {"type": "text", "text": "List every shape in the picture with its color."}
    return {
        "red": [{"type": "image", "image": red}, ask],
        "blue": [{"type": "image", "image": blue}, ask],
        "two": [{"type": "text", "text": "Here is picture A:"}, {"type": "image", "image": small},
                {"type": "text", "text": "and here is picture B:"}, {"type": "image", "image": red},
                {"type": "text", "text": "Which picture has more shapes? Explain briefly."}],
        "text": [{"type": "text", "text": "Name three primary colors."}],
    }


def reference(a):
    import torch
    from transformers import AutoProcessor
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForConditionalGeneration

    processor = AutoProcessor.from_pretrained(a.checkpoint)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        a.checkpoint, dtype=torch.bfloat16, attn_implementation="eager").cuda().eval()
    text = model.model.language_model
    seen, hidden = {}, {}
    text.register_forward_pre_hook(lambda m, args, kw: seen.update(kw), with_kwargs=True)
    for i, layer in enumerate(text.layers):
        layer.register_forward_hook(
            lambda m, args, o, i=i: hidden.__setitem__(i, o[0] if isinstance(o, tuple) else o))
    vision = {}
    for i, block in enumerate(model.model.visual.blocks):
        block.register_forward_hook(
            lambda m, args, o, i=i: vision.__setitem__(i, o[0] if isinstance(o, tuple) else o))
    arrays = {}
    for name, content in conversations().items():
        inputs = processor.apply_chat_template(
            [{"role": "user", "content": content}], add_generation_prompt=True, tokenize=True, return_dict=True,
            return_tensors="pt", enable_thinking=False).to("cuda")
        ids = inputs["input_ids"]
        n = ids.shape[1]
        with torch.no_grad():
            logits = model(**inputs).logits[0, -1]
            is_media = (ids[0] == model.config.image_token_id).int()
            # the vectors the text model got: the encoder's at placeholders, embeddings elsewhere
            media = seen["inputs_embeds"][0] * is_media[:, None]
            positions = seen["position_ids"][-3:, 0] if seen["position_ids"] is not None else torch.arange(n).expand(3, n)
            out = {"ids": ids[0], "is_media": is_media, "media": media.float(),
                   "position_offset": positions.cpu() - torch.arange(n), "logits": logits.float()}
            out.update({f"hidden.{i}": h[0].float() for i, h in hidden.items()})
            if "pixel_values" in inputs:
                out.update({f"vision.{i}": vision[i].float() for i in VISION_LAYERS})
                out.update(patches=inputs["pixel_values"], grids=inputs["image_grid_thw"])
            out = {k: v.cpu().numpy() for k, v in out.items()}  # before the calls below replace them
            greedy = model.generate(**inputs, max_new_tokens=NEW_TOKENS, do_sample=False, top_k=None, top_p=None,
                                    temperature=None)[0, n:]
            full = dict(inputs, input_ids=torch.cat([ids, greedy[None]], 1))
            for k in ("attention_mask", "mm_token_type_ids"):
                if k in full:
                    fill = torch.full_like(greedy[None], int(k == "attention_mask"))
                    full[k] = torch.cat([full[k], fill.to(full[k].dtype)], 1)
            out["forced"] = model(**full).logits[0, n - 1:-1].float().cpu().numpy()
        out["greedy"] = greedy.cpu().numpy()
        out["reply"] = np.array(processor.tokenizer.decode(greedy, skip_special_tokens=True))
        for i, image in enumerate(p["image"] for p in content if p["type"] == "image"):
            out[f"image{i}"] = np.asarray(image)
        arrays.update({f"{name}.{k}": v for k, v in out.items()})
        print(f"{name}: {n} tokens, {int(is_media.sum())} of images, offsets up to {out['position_offset'].min()}:"
              f" {processor.tokenizer.decode(greedy)!r}")
    np.savez(a.reference, **arrays)


class Reference:
    def __init__(self, path):
        self.arrays = np.load(path)
        self.names = list(dict.fromkeys(k.split(".")[0] for k in self.arrays.files))

    def __call__(self, name, key):
        return self.arrays[f"{name}.{key}"]

    def images(self, name):
        from PIL import Image

        n = sum(k.startswith(f"{name}.image") for k in self.arrays.files)
        return [Image.fromarray(self(name, f"image{i}")) for i in range(n)]

    def prompt(self, name, image_token):
        """The prompt as the chat template writes it, with one token per image."""
        ids = self(name, "ids")
        return ids[~((ids == image_token) & (np.roll(ids, 1) == image_token))].tolist()

    def agreement(self, name, reply):
        """How much of the reply is HF's, and if it differs, how close HF was to it there."""
        greedy = self(name, "greedy").tolist()
        k = next((k for k, (x, y) in enumerate(zip(reply, greedy)) if x != y), None)
        if k is None:
            return f"all of {len(greedy)} tokens equal"
        margin = np.diff(np.sort(self(name, "forced")[k])[-2:])[0]
        return f"{k} of {len(greedy)} tokens equal ({reply[k]} vs {greedy[k]}, HF margin {margin:.3f})"


def text_engine(a, *, index, debug=False):
    import openinfer as oi
    import qwen3_5 as model

    cfg = model.Config.from_checkpoint(a.checkpoint)
    return cfg, oi.Engine(model.trace(cfg, max_blocks=128, debug=debug, media=True), a.checkpoint,
                          memory=int(a.memory_gb * (1 << 30)), max_seq_len=2048, max_tokens=256, max_rows=4,
                          kv=oi.KVManager(state_units=16, index=index))


def run(engine, tokens, new_tokens, inputs):
    """The reply, the number of steps up to its first token, and that prefill's outputs."""
    engine.submit(tokens, new_tokens, inputs=inputs)
    reply, outputs, steps = [], {}, 0
    while engine.pending():
        events = engine.step()
        if not reply:
            steps += 1
            for k, v in engine.last_outputs().items():
                outputs.setdefault(k, []).append(v)
        reply += [t for _, t, _ in events if t is not None]
    return reply, steps, outputs


def compare_text(a, ref):
    import openinfer as oi
    from compare_hf import kl
    from hf_moe_blocks import cos, rel

    cfg, engine = text_engine(a, index=oi.NoIndex(), debug=True)

    def ask(engine, name, continuation=(), new_tokens=1):
        ids = ref(name, "ids")
        n, m = len(ids), len(ids) + len(continuation)
        media = np.zeros((m, cfg.hidden), np.float32)
        media[:n] = ref(name, "media")
        inputs = {"media": media, "is_media": np.pad(ref(name, "is_media"), (0, m - n)),
                  "position_offset": np.pad(ref(name, "position_offset"), ((0, 0), (0, m - n)), mode="edge")}
        return run(engine, [*ids.tolist(), *continuation], new_tokens, inputs)

    with engine.start() as e:
        for name in ref.names:
            reply, steps, out = ask(e, name, new_tokens=NEW_TOKENS)
            at = ref(name, "is_media") == 1
            print(f"{name} ({len(at)} tokens, {int(at.sum())} of images, {steps} steps)")
            for what, rows in (("text tokens", ~at), ("image tokens", at)):
                if rows.any():
                    errs = [(rel(g[rows], w[rows]), cos(g[rows], w[rows])) for g, w in (
                        (np.concatenate(out[f"hidden.{l}"]), ref(name, f"hidden.{l}")) for l in range(cfg.layers))]
                    worst = max(range(cfg.layers), key=lambda l: errs[l][0])
                    print(f"  {what}: layer 0 rel {errs[0][0]:.2e}  last rel {errs[-1][0]:.2e} cos {errs[-1][1]:.6f}"
                          f"  worst layer {worst} rel {errs[worst][0]:.2e}")
            got, want = out["logits"][-1][0], ref(name, "logits")
            print(f"  last logits: KL {kl(want, got):.2e} top1 {int(got.argmax())} vs {int(want.argmax())}")
            print(f"  greedy: {ref.agreement(name, reply)}")
            greedy, forced = ref(name, "greedy").tolist(), ref(name, "forced")
            kls = [kl(forced[k], ask(e, name, greedy[:k])[2]["logits"][-1][0]) for k in range(0, len(greedy), 3)]
            print(f"  forced: max KL {max(kls):.2e} mean KL {np.mean(kls):.2e}")
        plain = e.generate([ref("text", "ids").tolist()], NEW_TOKENS)[0]
        print(f"text without the inputs: {'same reply' if plain == reply else 'DIFFERENT'}")

    with text_engine(a, index=oi.HashIndex())[1].start() as e:
        print("with prefix caching, equal tokens and different images:")
        for name in ("red", "blue", "red", "blue"):
            reply, steps, _ = ask(e, name, new_tokens=NEW_TOKENS)
            print(f"  {name}: {steps} prefill steps, {ref.agreement(name, reply)}")


def compare_vision(a, ref):
    import openinfer as oi
    import vision
    from hf_moe_blocks import cos, rel

    cfg = vision.VisionConfig.from_checkpoint(a.checkpoint)
    names = [n for n in ref.names if ref.images(n)]
    prepared = {n: [vision.image_inputs(image, cfg) for image in ref.images(n)] for n in names}
    image_token = int(ref("red", "ids")[ref("red", "is_media") == 1][0])
    for n in names:
        patches = np.concatenate([p["patches"].reshape(-1, cfg.patch_values) for p, _ in prepared[n]])
        tokens, _, offset = vision.layout(ref.prompt(n, image_token), image_token, [size for _, size in prepared[n]])
        same = tokens == ref(n, "ids").tolist() and (offset == ref(n, "position_offset")).all()
        print(f"{n}: patches differ from HF's by at most {np.abs(patches - ref(n, 'patches')).max():.4f}"
              f" of [-1, 1]; prompt and positions {'equal' if same else 'DIFFERENT'}")

    stage = oi.Stage(vision.trace(cfg, debug=True), a.checkpoint, memory=3 << 30, max_items=1024)
    with stage.start() as p:
        def encode(name):
            patches = np.split(ref(name, "patches").reshape(-1, cfg.per_item, cfg.patch_values),
                               np.cumsum([r * c for _, (r, c) in prepared[name]])[:-1])
            return [p.stage(**{**inputs, "patches": x}) for x, (inputs, _) in zip(patches, prepared[name])]

        def report(name, outs):
            join = lambda k: np.concatenate([o[k].numpy() for o in outs])
            layers = {l: (join(f"hidden.{l}").reshape(-1, cfg.hidden), ref(name, f"vision.{l}")) for l in VISION_LAYERS}
            want = ref(name, "media")[ref(name, "is_media") == 1]
            print(f"  {name}: " + "  ".join(f"layer {l} rel {rel(g, w):.2e}" for l, (g, w) in layers.items()) +
                  f"  output rel {rel(join('out'), want):.2e} cos {cos(join('out'), want):.6f}")

        batched = {n: encode(n) for n in names}
        print("encoder, given HF's patches, in one batch:")
        for n in names:
            report(n, batched[n])
        assert p.info()["waiting_calls"] == 0
        keep = {n: [o["out"].numpy() for o in batched[n]] for n in names}
        del batched
    with stage.start() as p:
        print("the same, each prompt's images on their own:")
        for n in names:
            alone = encode(n)
            report(n, alone)
            same = all((x == o["out"].numpy()).all() for x, o in zip(keep[n], alone))
            print(f"    {'bit-identical to' if same else 'differs from'} the batch")


def compare_both(a, ref):
    import time

    import openinfer as oi
    import vision

    cfg = vision.VisionConfig.from_checkpoint(a.checkpoint)
    image_token = int(ref("red", "ids")[ref("red", "is_media") == 1][0])
    stage = oi.Stage(vision.trace(cfg), a.checkpoint, memory=int(1.5 * (1 << 30)), max_items=1024)
    _, engine = text_engine(a, index=oi.HashIndex())
    with oi.start(vision=stage, lm=engine) as p:
        def submit(name):
            prepared = [vision.image_inputs(image, cfg) for image in ref.images(name)]
            tokens, firsts, offset = vision.layout(ref.prompt(name, image_token), image_token, [s for _, s in prepared])
            placed = [p.vision(**inputs).at(first) for (inputs, _), first in zip(prepared, firsts)]
            inputs = {"position_offset": offset, "is_media": np.equal(tokens, image_token).astype(np.int32)}
            if placed:
                inputs["media"] = placed
            return p.lm.submit(tokens, NEW_TOKENS, inputs=inputs)

        for title, names in (("one at a time", [[n] for n in ref.names]), ("all at once, twice", [ref.names * 2])):
            print(f"{title}:")
            for group in names:
                start = time.perf_counter()
                replies = {submit(name): (name, []) for name in group}
                while p.lm.pending():
                    for r, token, _ in p.lm.step():
                        replies[r][1].extend([token] if token is not None else [])
                for name, reply in replies.values():
                    print(f"  {name}: {ref.agreement(name, reply)}")
                print(f"  ({time.perf_counter() - start:.2f} s, stage: {p.info()})")


def compare_http(url, ref):
    import base64
    import io
    import json
    import time
    import urllib.request
    from concurrent.futures import ThreadPoolExecutor

    def part(p):
        if p["type"] == "text":
            return p
        png = io.BytesIO()
        p["image"].save(png, "PNG")
        data = base64.b64encode(png.getvalue()).decode()
        return {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{data}"}}

    asked = {name: [part(p) for p in content] for name, content in conversations().items()}

    def ask(name):
        body = {"messages": [{"role": "user", "content": asked[name]}], "temperature": 0, "max_tokens": NEW_TOKENS,
                "chat_template_kwargs": {"enable_thinking": False}}
        start = time.perf_counter()
        request = urllib.request.Request(f"{url}/v1/chat/completions", json.dumps(body).encode(),
                                         {"Content-Type": "application/json"})
        answer = json.load(urllib.request.urlopen(request, timeout=120))
        got, want = answer["choices"][0]["message"]["content"], str(ref(name, "reply"))
        same = got.strip() == want.strip()
        assert answer["usage"]["prompt_tokens"] == len(ref(name, "ids"))
        return f"{'equal to HF' if same else f'DIFFERENT: {got!r}, HF {want!r}'} ({time.perf_counter() - start:.2f} s)"

    for name in asked:
        print(f"  {name}: {ask(name)}")
    with ThreadPoolExecutor(16) as pool:
        names = list(asked) * 4
        answers = list(pool.map(ask, names))
        print(f"  16 at once: {sum(a.startswith('equal') for a in answers)} equal to HF")
        print("".join(f"    {n}: {a}\n" for n, a in zip(names, answers) if not a.startswith("equal")), end="")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["reference", "compare", "http"])
    ap.add_argument("checkpoint", help="or, for http, the server's URL")
    ap.add_argument("reference")
    ap.add_argument("--part", choices=["text", "vision", "both"], action="append", help="default: all three")
    ap.add_argument("--memory-gb", type=float, default=12, help="of the text engine")
    a = ap.parse_args()
    if a.mode == "reference":
        reference(a)
    elif a.mode == "http":
        compare_http(a.checkpoint, Reference(a.reference))
    else:
        ref = Reference(a.reference)
        for part in a.part or ["vision", "text", "both"]:
            print(f"== {part}")
            {"text": compare_text, "vision": compare_vision, "both": compare_both}[part](a, ref)
