"""Qwen3.5's vision encoder as a stage, and how a prompt is laid out around images and videos.

An item (`oi.P`) is what becomes one token: 2 x 2 patches of 16 x 16 pixels, two frames deep. A call is
an image, or two frames of a video: the encoder looks at each such pair by itself.
"""

import json
import math
import os
from dataclasses import dataclass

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
# on the CPU


def preparation(cfg: VisionConfig, tokenizer: oi.Tokenizer, **video_options):
    """The function that lays a request's prompt out around its images and videos and says what to encode, and
    where the tokens are on the text model's three position axes (its input `position_offset`)."""
    side = cfg.patch * cfg.merge

    def encode(frames):
        patches, hw = oi.media.patches(frames, cfg.patch, merge=cfg.merge)
        return oi.media.Call((frames.shape[1] // side, frames.shape[2] // side), {"patches": patches, "hw": hw})

    def image(data):
        pixels = oi.media.read_image(data, multiple=side, min_pixels=cfg.min_pixels, max_pixels=cfg.max_pixels)
        yield encode(np.stack([pixels] * cfg.frames))

    def video(data):
        clip = oi.media.read_video(data, multiple=side, min_pixels=cfg.video_min_pixels,
                                   max_pixels=cfg.video_max_pixels, group=cfg.frames, **video_options)
        for frames, seconds in clip.groups():
            yield f"<{seconds:.1f} seconds><|vision_start|>"
            yield encode(frames)
            yield "<|vision_end|>"

    layout = oi.media.Prompt(tokenizer, image=("<|image_pad|>", image), video=("<|video_pad|>", video))
    start, pad, end = (tokenizer.encode(mark)[0] for mark in ("<|vision_start|>", "<|video_pad|>", "<|vision_end|>"))

    def prepare(tokens, media):
        # Each video group supplies its own wrapper. Images keep the chat template's wrapper.
        if pad in tokens:
            prompt = []
            i = 0
            while i < len(tokens):
                if tokens[i] == start and tokens[i:i + 3] == [start, pad, end]:
                    prompt.append(pad)
                    i += 3
                else:
                    prompt.append(tokens[i])
                    i += 1
            tokens = prompt
        x = layout(tokens, media)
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
