"""Qwen3.5's vision encoder as a stage, and how a prompt is laid out around images and videos.

An item (`oi.P`) is what becomes one token: 2 x 2 patches of 16 x 16 pixels, two frames deep. A call is
an image, or two frames of a video: the encoder looks at each such pair by itself.
"""

import json
import math
import os
from dataclasses import dataclass
from typing import Generic, TypeVar

import numpy as np

import openinfer as oi

BF16, I32 = oi.bf16, oi.i32

embed = oi.op("kernel/vision_embed.cu")
# the halves of a block, each with the norm before it and the sum after it
attention = oi.op("kernel/vision_attention.cu")
mlp = oi.op("kernel/vision_mlp.cu")
# the patches of an item become one vector of the text model's size
merge = oi.op("kernel/vision_merge.cu")

HF = "model.visual"
EPS = 1e-6


@dataclass(frozen=True)
class VisionConfig:
    hidden: int = 1024
    intermediate: int = 4096
    layers: int = 24
    heads: int = 16
    out: int = 2560
    patch: int = 16
    frames: int = 2  # per patch; an image fills them with copies of itself
    merge: int = 2
    grid: int = 48  # of the learned position embeddings
    min_pixels: int = 65536  # of an image
    max_pixels: int = 16777216
    video_min_pixels: int = 4096  # of all frames of a video together
    video_max_pixels: int = 25165824

    @property
    def side(self) -> int:
        return self.patch * self.merge

    @property
    def per_item(self) -> int:
        return self.merge ** 2

    @property
    def patch_values(self) -> int:
        return 3 * self.frames * self.patch ** 2

    @classmethod
    def from_checkpoint(cls, path: str) -> "VisionConfig":
        with open(os.path.join(path, "config.json")) as f:
            v = json.load(f)["vision_config"]
        with open(os.path.join(path, "preprocessor_config.json")) as f:
            size = json.load(f)["size"]
        with open(os.path.join(path, "video_preprocessor_config.json")) as f:
            video = json.load(f)["size"]
        assert v["hidden_act"] == "gelu_pytorch_tanh" and not v["deepstack_visual_indexes"], v
        return cls(hidden=v["hidden_size"], intermediate=v["intermediate_size"], layers=v["depth"],
                   heads=v["num_heads"], out=v["out_hidden_size"], patch=v["patch_size"],
                   frames=v["temporal_patch_size"], merge=v["spatial_merge_size"],
                   grid=math.isqrt(v["num_position_embeddings"]), min_pixels=size["shortest_edge"],
                   max_pixels=size["longest_edge"], video_min_pixels=video["shortest_edge"],
                   video_max_pixels=video["longest_edge"])


def layer(name: str, outputs: int, inputs: int | None = None, source: oi.WeightExpr | None = None) -> list[oi.Parameter]:
    """The weight, `[outputs, inputs]`, and the bias of a linear layer, or of a norm (no `inputs`)."""
    shape = [outputs] if inputs is None else [outputs, inputs]
    return [oi.Parameter(shape, BF16, name=f"{name}.weight", source=source), oi.Parameter([outputs], BF16, name=f"{name}.bias")]


class Block(oi.Module):
    def __init__(self, cfg: VisionConfig, number: int):
        p, h = f"{HF}.blocks.{number}", cfg.hidden
        self.cfg = cfg
        self.norm1, self.norm1_bias = layer(f"{p}.norm1", h)
        self.qkv, self.qkv_bias = layer(f"{p}.attn.qkv", 3 * h, h)
        self.o, self.o_bias = layer(f"{p}.attn.proj", h, h)
        self.norm2, self.norm2_bias = layer(f"{p}.norm2", h)
        self.fc1, self.fc1_bias = layer(f"{p}.mlp.linear_fc1", cfg.intermediate, h)
        self.fc2, self.fc2_bias = layer(f"{p}.mlp.linear_fc2", h, cfg.intermediate)

    def forward(self, x, hw, offsets):
        x = attention(x, self.norm1, self.norm1_bias, self.qkv, self.qkv_bias, self.o, self.o_bias, hw, offsets,
                      heads=self.cfg.heads, per_item=self.cfg.per_item, theta=1e4, eps=EPS)
        return mlp(x, self.norm2, self.norm2_bias, self.fc1, self.fc1_bias, self.fc2, self.fc2_bias, eps=EPS)


class VisionTower(oi.Module):
    def __init__(self, cfg: VisionConfig, debug: bool = False):
        self.cfg, self.debug = cfg, debug
        h, merged = cfg.hidden, cfg.hidden * cfg.per_item
        # a convolution whose stride is its size: one linear layer per patch
        p = f"{HF}.patch_embed.proj"
        self.embed, self.embed_bias = layer(p, h, cfg.patch_values, source=oi.src(f"{p}.weight").reshape([h, cfg.patch_values]))
        self.positions = oi.Parameter([cfg.grid ** 2, h], BF16, name=f"{HF}.pos_embed.weight")
        self.blocks = oi.ModuleList(Block(cfg, i) for i in range(cfg.layers))
        self.norm, self.norm_bias = layer(f"{HF}.merger.norm", h)
        self.fc1, self.fc1_bias = layer(f"{HF}.merger.linear_fc1", merged, merged)
        self.fc2, self.fc2_bias = layer(f"{HF}.merger.linear_fc2", cfg.out, merged)

    def forward(self, patches, hw, offsets):
        c = self.cfg
        rows = oi.P * c.per_item
        hw = hw.view(rows, 2)
        x = embed(patches.view(rows, c.patch_values), self.embed, self.embed_bias, self.positions, hw, offsets,
                  grid=c.grid, per_item=c.per_item)
        hidden = {"hidden.in": x.view(oi.P, c.per_item, c.hidden)}
        for i, block in enumerate(self.blocks):
            x = block(x, hw, offsets)
            hidden[f"hidden.{i}"] = x.view(oi.P, c.per_item, c.hidden)
        out = merge(x, self.norm, self.norm_bias, self.fc1, self.fc1_bias, self.fc2, self.fc2_bias, per_item=c.per_item,
                    eps=EPS)
        return {"out": out, **hidden} if self.debug else out


def trace(cfg: VisionConfig = VisionConfig(), debug: bool = False) -> oi.Graph:
    return oi.trace(VisionTower(cfg, debug), inputs={
        "patches": oi.Input([oi.P, cfg.per_item, cfg.patch_values], BF16),
        "hw": oi.Input([oi.P, cfg.per_item, 2], I32),  # each patch's row and column
        "offsets": oi.CallOffsets(),
    })


# ---------------------------------------------------------------------------
# metadata probing, CPU patch-cutting, prompt layout and mRoPE positions


def probe(cfg: VisionConfig, medium: oi.Medium, **video_options) -> oi.media.ImageSpec | oi.media.VideoSpec:
    """Read `medium`'s header and packet timestamps without decoding pixels."""
    if medium.kind == "image":
        return oi.media.probe_image(medium, multiple=cfg.side, min_pixels=cfg.min_pixels, max_pixels=cfg.max_pixels)
    if medium.kind == "video":
        return oi.media.probe_video(medium, multiple=cfg.side, min_pixels=cfg.video_min_pixels,
                                    max_pixels=cfg.video_max_pixels, group=cfg.frames, **video_options)
    raise ValueError(f"unsupported medium kind {medium.kind!r}")


def group_items(cfg: VisionConfig, spec: oi.media.ImageSpec | oi.media.VideoSpec) -> list[tuple[int, int]]:
    """`(start, end)` item slices of `spec` for the vision stage: one for an image, one per frame group for a video."""
    side = cfg.side
    if spec.size[0] % side or spec.size[1] % side:
        raise ValueError(f"{spec.size[1]} x {spec.size[0]} pixels are not whole items of {side} x {side}")
    per_group = (spec.size[0] // side) * (spec.size[1] // side)
    groups = 1 if isinstance(spec, oi.media.ImageSpec) else len(spec.groups)
    return [(i * per_group, (i + 1) * per_group) for i in range(groups)]


def cutter(cfg: VisionConfig):
    """`(cut, out)` for `oi.host(cut, out=out)`: decode a medium once on the CPU and cut its groups into items."""
    def out(medium: oi.Medium, spec: oi.media.ImageSpec | oi.media.VideoSpec) -> dict[str, oi.Input]:
        if medium.kind != spec.kind:
            raise ValueError(f"expected {spec.kind}, got {medium.kind}")
        if isinstance(spec, oi.media.VideoSpec) and spec.group != cfg.frames:
            raise ValueError(f"expected video group of {cfg.frames} frames, got {spec.group}")
        items = int(group_items(cfg, spec)[-1][1])
        return {
            "patches": oi.Input([items, int(cfg.per_item), int(cfg.patch_values)], BF16),
            "hw": oi.Input([items, int(cfg.per_item), 2], I32),
        }

    def cut(medium: oi.Medium, spec: oi.media.ImageSpec | oi.media.VideoSpec) -> dict[str, np.ndarray]:
        expected = out(medium, spec)
        if isinstance(spec, oi.media.ImageSpec):
            pixels = oi.media.decode_image(medium, spec)
            patches, hw = oi.media.patches(np.stack([pixels] * cfg.frames), cfg.patch, merge=cfg.merge)
        else:
            clip = oi.media.decode_video(medium, spec)
            parts = [oi.media.patches(frames, cfg.patch, merge=cfg.merge) for frames, _ in clip.groups()]
            patches = np.concatenate([p for p, _ in parts], axis=0)
            hw = np.concatenate([w for _, w in parts], axis=0)
        if list(patches.shape) != expected["patches"].shape or list(hw.shape) != expected["hw"].shape:
            raise ValueError("cut patches shape does not match its planned shape")
        return {"patches": patches, "hw": hw}

    return cut, out


def video_timestamp(seconds: float) -> str:
    """The timestamp header Qwen3.5 places before each video frame group."""
    return f"<{seconds:.1f} seconds>"


def unwrap_video_tokens(tokens: list[int], start: int, pad: int, end: int) -> list[int]:
    """Strip the chat template's `<|vision_start|><|video_pad|><|vision_end|>` around each video placeholder
    so each video group supplies its own wrapper while images keep theirs."""
    if pad not in tokens:
        return list(tokens)
    prompt = []
    i = 0
    while i < len(tokens):
        if tokens[i] == start and tokens[i: i + 3] == [start, pad, end]:
            prompt.append(pad)
            i += 3
        else:
            prompt.append(tokens[i])
            i += 1
    return prompt


_Spec = TypeVar("_Spec", bound=oi.media.ImageSpec | oi.media.VideoSpec)


@dataclass(frozen=True)
class _PlannedMedium(Generic[_Spec]):
    spec: _Spec
    outputs: list

    @property
    def kind(self) -> str:
        return self.spec.kind


def _output_grid(size: tuple[int, int], side: int, rows_out: int) -> tuple[int, int]:
    if rows_out < 1:
        raise ValueError(f"vision output must have positive rows, got {rows_out}")
    h, w = size[0] // side, size[1] // side
    if h * w == rows_out:
        return (h, w)
    if (h * w) % rows_out == 0:
        scale = math.isqrt((h * w) // rows_out)
        if scale * scale * rows_out == h * w and h % scale == 0 and w % scale == 0:
            return (h // scale, w // scale)
    return (1, rows_out)


def _unpack_output(item) -> tuple[dict, int]:
    if isinstance(item, int):
        return {}, item
    if isinstance(item, dict) and "patches" in item:
        return item, int(item["patches"].shape[0])
    return {"out": item}, int(item.shape[0])


class PromptLayout:
    """Lays a Qwen3.5 prompt out from probed sampling plans and the vision stage's output dimensions."""

    def __init__(self, cfg: VisionConfig, tokenizer):
        self.cfg = cfg
        side = cfg.side
        tokens = {mark: tokenizer.encode(mark)
                  for mark in ("<|vision_start|>", "<|vision_end|>", "<|image_pad|>", "<|video_pad|>")}
        for mark, ids in tokens.items():
            if len(ids) != 1:
                raise ValueError(f"{mark!r} is not one token but {len(ids)}")
        self._start = tokens["<|vision_start|>"][0]
        self._end = tokens["<|vision_end|>"][0]
        self._video_pad = tokens["<|video_pad|>"][0]

        def on_image(planned: _PlannedMedium[oi.media.ImageSpec]):
            if len(planned.outputs) != 1:
                raise ValueError(f"an image takes 1 vision call, got {len(planned.outputs)}")
            inputs, rows = _unpack_output(planned.outputs[0])
            yield oi.media.Call(_output_grid(planned.spec.size, side, rows), inputs)

        def on_video(planned: _PlannedMedium[oi.media.VideoSpec]):
            seconds = planned.spec.group_seconds()
            if len(planned.outputs) != len(seconds):
                raise ValueError(f"video has {len(seconds)} groups, got {len(planned.outputs)} vision outputs")
            for item, sec in zip(planned.outputs, seconds):
                inputs, rows = _unpack_output(item)
                yield f"{video_timestamp(sec)}<|vision_start|>"
                yield oi.media.Call(_output_grid(planned.spec.size, side, rows), inputs)
                yield "<|vision_end|>"

        self._prompt = oi.media.Prompt(tokenizer, image=("<|image_pad|>", on_image),
                                       video=("<|video_pad|>", on_video))

    def unwrap(self, tokens: list[int]) -> list[int]:
        return unwrap_video_tokens(tokens, self._start, self._video_pad, self._end)

    def check(self, tokens: list[int], media) -> None:
        self._prompt.check(self.unwrap(tokens), media)

    def __call__(self, tokens: list[int], specs, features=None) -> oi.media.Layout:
        if features is None:
            features = [[e - s for s, e in group_items(self.cfg, spec)] for spec in specs]
        if len(specs) != len(features):
            raise ValueError(f"{len(specs)} media specs, got {len(features)} feature lists")
        planned = [_PlannedMedium(spec, list(group)) for spec, group in zip(specs, features)]
        return self._prompt(self.unwrap(tokens), planned)


def prompt_layout(cfg: VisionConfig, tokenizer) -> PromptLayout:
    """Create a `PromptLayout` that arranges timestamps and visual placeholders without decoding pixels."""
    return PromptLayout(cfg, tokenizer)


def preparation(cfg: VisionConfig, tokenizer: oi.Tokenizer, **video_options):
    """Direct CPU helper: decode, cut patches, lay out a prompt and compute `position_offset`."""
    side = cfg.side
    layout = PromptLayout(cfg, tokenizer)

    def encode(frames):
        patches, hw = oi.media.patches(frames, cfg.patch, merge=cfg.merge)
        return {"patches": patches, "hw": hw}

    def prepare(tokens, media):
        layout.check(tokens, media)
        specs, outputs = [], []
        for medium in media:
            if medium.kind == "image":
                pixels = oi.media.read_image(medium.data, multiple=side, min_pixels=cfg.min_pixels,
                                             max_pixels=cfg.max_pixels)
                specs.append(oi.media.ImageSpec(size=pixels.shape[:2]))
                outputs.append([encode(np.stack([pixels] * cfg.frames))])
            else:
                clip = oi.media.read_video(medium.data, multiple=side, min_pixels=cfg.video_min_pixels,
                                           max_pixels=cfg.video_max_pixels, group=cfg.frames, **video_options)
                groups = list(clip.groups())
                room = len(clip.frames)
                specs.append(oi.media.VideoSpec(
                    size=clip.frames.shape[1:3], turns=0, indices=tuple(range(room)),
                    seconds=tuple(float(s) for s in clip.seconds),
                    groups=tuple((i, i + clip.group) for i in range(0, room, clip.group)),
                    group=clip.group, total=room,
                ))
                outputs.append([encode(frames) for frames, _ in groups])
        x = layout(tokens, specs, outputs)
        return x, position_offset(x)

    return prepare


def position_offset(x: oi.media.Layout) -> np.ndarray:
    """What to add to the tokens' numbers to get their positions, int32 `[3, tokens]`. Text counts on along all
    three axes; an image has the position it starts at in time, with the row and the column added in the others,
    and what follows goes on after its longer side."""
    out = np.zeros((3, len(x.tokens)), np.int32)
    for (rows, columns), _, first in x.calls:
        n = rows * columns
        place = np.stack([np.zeros(n, np.int32), *np.divmod(np.arange(n), columns)])
        out[:, first: first + n] += place - np.arange(n)
        out[:, first + n:] += max(rows, columns) - n
    return out
