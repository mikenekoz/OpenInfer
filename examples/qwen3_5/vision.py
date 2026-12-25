"""Qwen3.5's vision encoder as a stage, and the work around it on the CPU: cutting images into
patches, and laying a prompt out around the vectors that come back.

An item (`oi.P`) is what becomes one token: 2 x 2 patches of 16 x 16 pixels.
"""

import json
import math
import os
from dataclasses import dataclass

import numpy as np

import openinfer as oi
from qwen3_5 import add, linear

BF16, F32, I32 = oi.bf16, oi.f32, oi.i32

layer_norm = oi.register_op(
    "layer_norm_bf16", source="kernel/layer_norm.cu", inputs=[BF16, BF16, BF16], outputs=[BF16],
    attrs=oi.Attrs(eps=F32), shape=lambda x, w, b, eps: [x],
)
bias_act = oi.register_op(
    "bias_act_bf16", source="kernel/bias_act.cu", inputs=[BF16, BF16], outputs=[BF16], attrs=oi.Attrs(act=I32),
    shape=lambda x, bias, act: [x], inplace={0: 0},
)
NO_ACT, GELU_TANH, GELU = 0, 1, 2
# learned position embeddings, interpolated from their 48 x 48 grid to the image's
add_interpolated = oi.register_op(
    "add_interpolated_bf16", source="kernel/add_interpolated.cu", inputs=[BF16, BF16, I32, F32], outputs=[BF16],
    shape=lambda x, table, index, weight: [x], inplace={0: 0},
)
# every patch of an image attends to all of its image
vision_attention = oi.register_op(
    "vision_attention_bf16", source="kernel/vision_attention.cu", inputs=[BF16, BF16, I32, I32], outputs=[BF16],
    attrs=oi.Attrs(theta=F32, per_item=I32), shape=lambda qkv, *rest, **attrs: [[qkv[0], qkv[2] * qkv[3]]],
)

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
    min_pixels: int = 65536
    max_pixels: int = 16777216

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
        assert v["hidden_act"] == "gelu_pytorch_tanh" and not v["deepstack_visual_indexes"], v
        return cls(hidden=v["hidden_size"], intermediate=v["intermediate_size"], layers=v["depth"],
                   heads=v["num_heads"], out=v["out_hidden_size"], patch=v["patch_size"],
                   frames=v["temporal_patch_size"], merge=v["spatial_merge_size"],
                   grid=math.isqrt(v["num_position_embeddings"]), min_pixels=size["shortest_edge"],
                   max_pixels=size["longest_edge"])


class Linear(oi.Module):
    """x · Wᵀ + bias, then an activation."""

    def __init__(self, name: str, inputs: int, outputs: int, act: int = NO_ACT, source: oi.WeightExpr | None = None):
        self.act = act
        self.weight = oi.Parameter([outputs, inputs], BF16, name=f"{name}.weight", source=source)
        self.bias = oi.Parameter([outputs], BF16, name=f"{name}.bias")

    def forward(self, x):
        return bias_act(linear(x, self.weight), self.bias, act=self.act)


class LayerNorm(oi.Module):
    def __init__(self, name: str, size: int):
        self.weight = oi.Parameter([size], BF16, name=f"{name}.weight")
        self.bias = oi.Parameter([size], BF16, name=f"{name}.bias")

    def forward(self, x):
        return layer_norm(x, self.weight, self.bias, eps=EPS)


class Block(oi.Module):
    def __init__(self, cfg: VisionConfig, layer: int):
        p, h = f"{HF}.blocks.{layer}", cfg.hidden
        self.cfg = cfg
        self.norm1, self.norm2 = LayerNorm(f"{p}.norm1", h), LayerNorm(f"{p}.norm2", h)
        self.qkv = oi.Parameter([3 * h, h], BF16, name=f"{p}.attn.qkv.weight")
        self.qkv_bias = oi.Parameter([3 * h], BF16, name=f"{p}.attn.qkv.bias")
        self.proj = Linear(f"{p}.attn.proj", h, h)
        self.fc1 = Linear(f"{p}.mlp.linear_fc1", h, cfg.intermediate, GELU_TANH)
        self.fc2 = Linear(f"{p}.mlp.linear_fc2", cfg.intermediate, h)

    def forward(self, x, hw, offsets):
        c = self.cfg
        qkv = linear(self.norm1(x), self.qkv).view(oi.P * c.per_item, 3, c.heads, c.hidden // c.heads)
        x = add(x, self.proj(vision_attention(qkv, self.qkv_bias, hw, offsets, theta=1e4, per_item=c.per_item)))
        return add(x, self.fc2(self.fc1(self.norm2(x))))


class VisionTower(oi.Module):
    def __init__(self, cfg: VisionConfig, debug: bool = False):
        self.cfg, self.debug = cfg, debug
        h, merged = cfg.hidden, cfg.hidden * cfg.per_item
        # a convolution whose stride is its size: one linear layer per patch
        embed = f"{HF}.patch_embed.proj"
        self.embed = Linear(embed, cfg.patch_values, h, source=oi.src(f"{embed}.weight").reshape([h, cfg.patch_values]))
        self.positions = oi.Parameter([cfg.grid ** 2, h], BF16, name=f"{HF}.pos_embed.weight")
        self.blocks = oi.ModuleList(Block(cfg, i) for i in range(cfg.layers))
        self.norm = LayerNorm(f"{HF}.merger.norm", h)
        self.merge1 = Linear(f"{HF}.merger.linear_fc1", merged, merged, GELU)
        self.merge2 = Linear(f"{HF}.merger.linear_fc2", merged, cfg.out)

    def forward(self, patches, index, weight, hw, offsets):
        c = self.cfg
        rows = oi.P * c.per_item
        x = self.embed(patches.view(rows, c.patch_values))
        x = add_interpolated(x, self.positions, index.view(rows, 4), weight.view(rows, 4))
        hw = hw.view(rows, 2)
        hidden = {"hidden.in": x.view(oi.P, c.per_item, c.hidden)}
        for i, block in enumerate(self.blocks):
            x = block(x, hw, offsets)
            hidden[f"hidden.{i}"] = x.view(oi.P, c.per_item, c.hidden)
        out = self.merge2(self.merge1(self.norm(x).view(oi.P, c.hidden * c.per_item)))
        return {"out": out, **hidden} if self.debug else out


def trace(cfg: VisionConfig = VisionConfig(), debug: bool = False) -> oi.Graph:
    return oi.trace(VisionTower(cfg, debug), inputs={
        "patches": oi.Input([oi.P, cfg.per_item, cfg.patch_values], BF16),
        "index": oi.Input([oi.P, cfg.per_item, 4], I32),  # into the learned positions, and their weights
        "weight": oi.Input([oi.P, cfg.per_item, 4], F32),
        "hw": oi.Input([oi.P, cfg.per_item, 2], I32),  # each patch's row and column
        "offsets": oi.CallOffsets(),
    })


# ---------------------------------------------------------------------------
# on the CPU


def target_size(height: int, width: int, cfg: VisionConfig) -> tuple[int, int]:
    """The size an image is scaled to: whole items, within the pixel limits, about its shape."""
    unit = cfg.patch * cfg.merge
    if max(height, width) > 200 * min(height, width):
        raise ValueError(f"an image of {width} x {height} pixels is too narrow")
    h, w = round(height / unit) * unit, round(width / unit) * unit
    if h * w > cfg.max_pixels:
        scale = math.sqrt(height * width / cfg.max_pixels)
        h, w = (max(unit, math.floor(x / scale / unit) * unit) for x in (height, width))
    elif h * w < cfg.min_pixels:
        scale = math.sqrt(cfg.min_pixels / (height * width))
        h, w = (math.ceil(x * scale / unit) * unit for x in (height, width))
    return h, w


def patchify(pixels: np.ndarray, cfg: VisionConfig) -> np.ndarray:
    """uint8 `[height, width, 3]` of whole items -> `[items, per_item, patch_values]`."""
    m, p = cfg.merge, cfg.patch
    h, w = pixels.shape[0] // (m * p), pixels.shape[1] // (m * p)
    x = (pixels.astype(np.float32) - 127.5) / 127.5
    x = x.reshape(h, m, p, w, m, p, 3).transpose(0, 3, 1, 4, 6, 2, 5)  # item row, column; patch in it; channel, y, x
    return np.repeat(x.reshape(h * w, m * m, 3, 1, p * p), cfg.frames, 3).reshape(h * w, m * m, cfg.patch_values)


def positions(rows: int, columns: int, cfg: VisionConfig) -> dict[str, np.ndarray]:
    """The inputs of an image of `rows` x `columns` patches that do not depend on its pixels."""
    def axis(n):
        at = np.linspace(0, cfg.grid - 1, n, dtype=np.float32)
        low = at.astype(np.int32)
        return low, np.minimum(low + 1, cfg.grid - 1), at - low

    y, x = np.meshgrid(np.arange(rows), np.arange(columns), indexing="ij")
    m = cfg.merge

    def items(a):  # [rows, columns] -> [items, per_item]
        return a.reshape(rows // m, m, columns // m, m).transpose(0, 2, 1, 3).reshape(-1, m * m)

    y, x = items(y), items(x)
    (y0, y1, fy), (x0, x1, fx) = axis(rows), axis(columns)
    index = np.stack([y0[y] * cfg.grid + x0[x], y0[y] * cfg.grid + x1[x],
                      y1[y] * cfg.grid + x0[x], y1[y] * cfg.grid + x1[x]], -1)
    weight = np.stack([(1 - fy[y]) * (1 - fx[x]), (1 - fy[y]) * fx[x], fy[y] * (1 - fx[x]), fy[y] * fx[x]], -1)
    return {"index": index, "weight": weight, "hw": np.stack([y, x], -1).astype(np.int32)}


def image_inputs(image, cfg: VisionConfig) -> tuple[dict[str, np.ndarray], tuple[int, int]]:
    """A PIL image as the stage's inputs, and its size in items (rows, columns)."""
    from PIL import Image

    image = image.convert("RGB")
    h, w = target_size(image.height, image.width, cfg)
    pixels = np.asarray(image.resize((w, h), Image.Resampling.BICUBIC))
    rows, columns = h // cfg.patch, w // cfg.patch
    return ({"patches": patchify(pixels, cfg), **positions(rows, columns, cfg)},
            (rows // cfg.merge, columns // cfg.merge))


def layout(tokens: list[int], image_token: int, sizes: list[tuple[int, int]]):
    """Lay a prompt with one `image_token` per image out for the text model. Returns the tokens with
    as many of them as each image has items, the first of those for each image, and the
    `position_offset` input: text counts on along all three axes, an image's items have the
    position it starts at in time and their row and column added in the others, and what follows
    goes on after the longer side."""
    out, firsts, offsets, nxt = [], [], [], 0
    images = iter(sizes)
    for t in tokens:
        first = len(out)
        if t != image_token:
            out.append(t)
            offsets.append(np.full((3, 1), nxt - first))
            nxt += 1
            continue
        try:
            rows, columns = next(images)
        except StopIteration:
            raise ValueError("the prompt has more image tokens than there are images") from None
        n = rows * columns
        y, x = np.divmod(np.arange(n), columns)
        firsts.append(first)
        out += [t] * n
        offsets.append(nxt + np.stack([np.zeros(n, int), y, x]) - (first + np.arange(n)))
        nxt += max(rows, columns)
    if next(images, None) is not None:
        raise ValueError("the prompt has fewer image tokens than there are images")
    return out, firsts, np.concatenate(offsets, 1).astype(np.int32)
