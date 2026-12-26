"""Images and videos, on the CPU: reading and scaling them, cutting them into patches, and laying a prompt out
around them. How large, how many frames, which tokens: that is the model's, and given as arguments.

As functions, for a program's own `oi.host` functions:

    def prepare(tokens, media):
        video = oi.media.read_video(media[0].data, fps=2, multiple=32, max_pixels=4 << 20)
        ...                                       # cut it the way the model wants it

and as parts that are ready to use:

    oi.serve(run, decode=oi.media.VideoDecoder(fps=2, workers=4), ...)     # p.decode(req.media[0])

A decoded video is large, and what a part returns goes from process to process: where the next step is
on the CPU too, do both in one function of your own. `Prompt` is made for that.

What clients send is not to be trusted: both functions raise ValueError, which a program answers with
HTTP 400, for what cannot be read and for what would take too much memory.
"""

from __future__ import annotations

import io
import math
from typing import Callable, Iterable, Iterator, NamedTuple

from .engine import _numpy
from .program import HostFunction, Medium

# 8K video has 33 million
MAX_PIXELS = 1 << 26
MAX_BYTES = 2 << 30

# Formats that are only pixels. Pillow knows others, and hands some of them to programs (EPS to Ghostscript,
# which runs what is in it).
_IMAGES = ("JPEG", "PNG", "WEBP", "GIF", "BMP")
# Containers that hold their data themselves. A playlist (HLS, DASH, concat) is a list of files and
# addresses, which the library would go and open.
_CONTAINERS = "mov,matroska,avi,mpegts,mpeg,flv,ogg,gif,asf"


class Video(NamedTuple):
    """Frames of a video, uint8 `[frames, height, width, 3]`, and when each is shown. `group`: how many of them the
    model looks at together."""

    frames: "numpy.ndarray"  # noqa: F821
    seconds: "numpy.ndarray"  # noqa: F821
    group: int = 1

    def groups(self) -> "Iterator[tuple[numpy.ndarray, float]]":  # noqa: F821
        """`group` frames at a time, and the middle of the time they are shown at."""
        for i in range(0, len(self.frames), self.group):
            seconds = self.seconds[i: i + self.group]
            yield self.frames[i: i + self.group], float(seconds[0] + seconds[-1]) / 2


def _library(name: str, package: str):
    try:
        return __import__(name)
    except ImportError:
        raise ImportError(f"this needs the package {package!r}: pip install {package}") from None


def fit(height: int, width: int, *, multiple: int = 1, min_pixels: int = 0, max_pixels: int | None = None,
        frames: int = 1) -> tuple[int, int]:
    """The size to scale `frames` pictures of `height` x `width` to: about their shape, each side a whole
    `multiple`, and all their pixels together at most `max_pixels` and at least `min_pixels`."""
    if max(height, width) > 200 * min(height, width):
        raise ValueError(f"{width} x {height} pixels is too narrow")
    h, w = (round(n / multiple) * multiple for n in (height, width))
    if max_pixels is not None and frames * h * w > max_pixels:
        scale = math.sqrt(frames * height * width / max_pixels)
        h, w = (math.floor(n / scale / multiple) * multiple for n in (height, width))
    elif frames * h * w < min_pixels:
        scale = math.sqrt(min_pixels / (frames * height * width))
        h, w = (math.ceil(n * scale / multiple) * multiple for n in (height, width))
    return max(h, multiple), max(w, multiple)


def read_image(data: bytes, *, multiple: int = 1, min_pixels: int = 0, max_pixels: int | None = None,
               max_stored: int = MAX_PIXELS):
    """The image as uint8 `[height, width, 3]`, the way up its camera noted, scaled to a size that `fit`
    says: sides that are a whole `multiple`, and `min_pixels` to `max_pixels` of them. Without these, as large
    as it is. One with more than `max_stored` pixels is refused before it is decoded."""
    np = _numpy("read images")
    _library("PIL", "pillow")
    from PIL import Image, ImageOps

    try:
        image = Image.open(io.BytesIO(data), formats=_IMAGES)
        if image.width * image.height > max_stored:
            raise ValueError(f"an image of {image.width} x {image.height} pixels is too large")
        image = ImageOps.exif_transpose(image)
        if image.mode[0] == "I":  # 16 bits of grey: `convert` would cut off all above 255
            image = Image.fromarray((np.asarray(image) >> 8).astype(np.uint8))
        pixels = np.asarray(image.convert("RGB"))
    except ValueError:
        raise
    except Exception as e:  # the formats raise all kinds
        raise ValueError(f"cannot read the image: {e}") from None
    return resize(pixels, fit(*pixels.shape[:2], multiple=multiple, min_pixels=min_pixels, max_pixels=max_pixels))


def resize(pixels, size: tuple[int, int]):
    """uint8 `[height, width, 3]` at another `size` (height, width), bicubic."""
    if tuple(pixels.shape[:2]) == tuple(size):
        return pixels
    np = _numpy("resize images")
    _library("PIL", "pillow")
    from PIL import Image

    return np.asarray(Image.fromarray(pixels).resize((size[1], size[0]), Image.Resampling.BICUBIC))


def read_video(data: bytes, *, fps: float | None = 2.0, min_frames: int = 1, max_frames: int = 64,
               group: int = 1, multiple: int = 1, min_pixels: int = 0, max_pixels: int | None = None,
               max_stored: int = MAX_PIXELS, max_bytes: int = MAX_BYTES) -> Video:
    """Frames of a video, evenly spread from its first to its last: `fps` for each second of it (`None`:
    all it has), at least `min_frames` and at most `max_frames` if it has as many.

    - `group`: for a model that looks at this many frames together, which `Video.groups()` then gives. The last
      frame is repeated until its group is whole.
    - `multiple`, `min_pixels`, `max_pixels`: the size they are scaled to, as `fit` says; the pixels are those of
      all frames together. Frames are scaled one by one as they are decoded, so a long video needs no
      more memory than what is returned.
    - `max_stored`: pixels of a frame as it is stored; `max_bytes`: of what is returned. More are refused.
    """
    np = _numpy("read videos")
    av = _library("av", "av")
    options = {"format_whitelist": _CONTAINERS, "protocol_whitelist": "none"}

    def open_video():
        box = av.open(io.BytesIO(data), options=options)
        if not box.streams.video:
            box.close()
            raise ValueError("cannot read the video: there is none in the file")
        return box, box.streams.video[0]

    def check(picture):
        if picture.width * picture.height > max_stored:
            raise ValueError(f"a video of {picture.width} x {picture.height} pixels is too large")

    try:
        # which frames there are: from the packets, without decoding them
        box, stream = open_video()
        with box:
            coded = stream.codec_context
            check(coded)
            shown = sorted(p.pts for p in box.demux(stream) if p.pts is not None and not p.is_discard)
            total, rate = len(shown), stream.average_rate
            if not total:
                raise ValueError("cannot read the video: it has no frames")
            if not rate and total > 1:
                rate = (total - 1) / max(float((shown[-1] - shown[0]) * stream.time_base), 1e-3)
        wanted = total if fps is None or not rate else int(total / float(rate) * fps)
        wanted = min(max(wanted, min_frames, 1), max_frames, total)
        chosen = np.linspace(0, total - 1, wanted).round().astype(int).tolist()
        room = math.ceil(wanted / group) * group

        frames, seconds = None, np.zeros(room, np.float64)
        box, stream = open_video()
        with box:
            stream.codec_context.thread_type = "AUTO"
            # a video can change its size on the way
            stream.codec_context.options = {"max_pixels": str(max_stored)}
            done = 0
            for i, frame in enumerate(box.decode(stream)):
                if i == 0:
                    start = frame.pts or 0
                if i != chosen[done]:
                    continue
                check(frame)
                # a phone held upright stores its video lying down, with a note
                pixels = np.rot90(frame.to_ndarray(format="rgb24"), round(frame.rotation / 90))
                if frames is None:
                    to = fit(*pixels.shape[:2], multiple=multiple, min_pixels=min_pixels, max_pixels=max_pixels, frames=room)
                    if room * to[0] * to[1] * 3 > max_bytes:
                        raise ValueError(f"{room} frames of {to[1]} x {to[0]} pixels are too large")
                    frames = np.empty((room, *to, 3), np.uint8)
                frames[done] = resize(pixels, to)
                seconds[done] = float(((frame.pts or 0) - start) * frame.time_base)
                done += 1
                if done == wanted:
                    break
    except av.error.FFmpegError as e:
        raise ValueError(f"cannot read the video: {e.strerror}") from None
    if frames is None:
        raise ValueError("cannot read the video: it has no frames")
    if done < wanted:
        # the end is missing or broken: go on with what there is
        room = math.ceil(done / group) * group
        frames, seconds = frames[:room], seconds[:room]
    # some containers only have the order that frames are stored in, which is not quite the one they are shown in
    seconds[:done].sort()
    frames[done:], seconds[done:] = frames[done - 1], seconds[done - 1]
    return Video(frames, seconds, group)


def patches(frames, size: int, *, merge: int = 1, mean=0.5, std=0.5):
    """`[frames, height, width, 3]` pixels cut into squares of `size` x `size`, all frames deep, and where these
    are:

    - float32 `[items, merge * merge, 3 * frames * size * size]`: an item is `merge` x `merge` patches next to each
      other, items and the patches in one go row by row, and a patch has its values by channel, frame, y, x.
      They are `(pixel / 255 - mean) / std`, where `mean` and `std` are one number or three.
    - int32 `[items, merge * merge, 2]`: the row and the column of each patch in the picture.
    """
    np = _numpy("cut images")
    n, height, width, channels = frames.shape
    side = size * merge
    if height % side or width % side:
        raise ValueError(f"{width} x {height} pixels are not whole items of {side} x {side}")
    h, w = height // side, width // side
    mean, std = (255 * np.asarray(x, np.float32) for x in (mean, std))
    x = (frames.astype(np.float32) - mean) / std
    # item row, column; patch in it; channel, frame, y, x
    x = x.reshape(n, h, merge, size, w, merge, size, channels).transpose(1, 4, 2, 5, 7, 0, 3, 6)
    where = np.indices((h * merge, w * merge), np.int32).reshape(2, h, merge, w, merge).transpose(1, 3, 2, 4, 0)
    return x.reshape(h * w, merge * merge, -1), where.reshape(h * w, merge * merge, 2)


class Call(NamedTuple):
    """A call of an encoder, for a place in a prompt: `shape` is how its vectors lie (rows and columns of an
    image, or one length), and each takes a token; `inputs` is what the encoder is given. `first` is the first
    of these tokens, once `Prompt` knows it."""

    shape: tuple[int, ...]
    inputs: dict
    first: int = 0


class Layout(NamedTuple):
    """A prompt laid out around what is in it. `is_media` is 1 for the tokens that stand for vectors, int32
    `[tokens]`."""

    tokens: list[int]
    is_media: "numpy.ndarray"  # noqa: F821
    calls: list[Call]


class Prompt:
    """Lays prompts out around their images, videos and whatever else, whose places the chat template has marked
    with a token each:

        def image(data):
            pixels = oi.media.read_image(data, multiple=32, max_pixels=2 << 20)
            patches, hw = oi.media.patches(pixels[None], 16, merge=2)
            yield oi.media.Call((pixels.shape[0] // 32, pixels.shape[1] // 32), dict(patches=patches, hw=hw))

        layout = oi.media.Prompt(tokenizer, image=("<|image_pad|>", image))
        x = layout(req.tokens, req.media)
        media = [p.vision(**call.inputs).at(call.first) for call in x.calls]

    For each kind (`oi.Medium.kind`) there is the token that marks its place and a function that says what to put
    there. It gets the file's bytes and yields, in order, text, lists of tokens, and `Call`s, which take the
    marking token once for every vector."""

    def __init__(self, tokenizer, **kinds: tuple[str, Callable[[bytes], Iterable]]):
        self.tokenizer = tokenizer
        self.kinds = {}
        for kind, (mark, function) in kinds.items():
            token = tokenizer.encode(mark)
            if len(token) != 1:
                raise ValueError(f"{kind}: {mark!r} is not one token but {len(token)}")
            self.kinds[token[0]] = (kind, function)

    def __call__(self, tokens: list[int], media: list[Medium]) -> Layout:
        np = _numpy("lay out prompts")
        out, calls, rest = [], [], iter(media)
        for token in tokens:
            if token not in self.kinds:
                out.append(token)
                continue
            kind, function = self.kinds[token]
            medium = next(rest, None)
            if medium is None or medium.kind != kind:
                raise ValueError(f"the prompt has a place for a further {kind}, and the request does not")
            for piece in function(medium.data):
                if isinstance(piece, Call):
                    calls.append(piece._replace(first=len(out)))
                    out += [token] * math.prod(piece.shape)
                else:
                    out += self.tokenizer.encode(piece) if isinstance(piece, str) else piece
        if next(rest, None) is not None:
            raise ValueError("the request has more media than its prompt has places for")
        is_media = np.zeros(len(out), np.int32)
        for call in calls:
            is_media[call.first: call.first + math.prod(call.shape)] = 1
        return Layout(out, is_media, calls)


class _Decoder(HostFunction):
    KIND = ""

    def __init__(self, read: Callable, backend: str, workers: int, options: dict):
        if backend != "cpu":
            raise NotImplementedError(f"backend {backend!r}: so far there is only 'cpu'")
        kind = self.KIND

        def decode(medium: Medium | bytes, **changes):
            if isinstance(medium, Medium):
                if medium.kind != kind:
                    raise ValueError(f"expected {kind}, got {medium.kind}")
                medium = medium.data
            return read(medium, **{**options, **changes})

        super().__init__(decode, workers)


class ImageDecoder(_Decoder):
    """`p.name(medium)` returns the image as `read_image` does. `options` are its arguments."""

    KIND = "image"

    def __init__(self, *, backend: str = "cpu", workers: int = 1, **options):
        super().__init__(read_image, backend, workers, options)


class VideoDecoder(_Decoder):
    """`p.name(medium)` returns a `Video` as `read_video` does. `options` are its arguments; a call can
    give others."""

    KIND = "video"

    def __init__(self, *, backend: str = "cpu", workers: int = 1, **options):
        super().__init__(read_video, backend, workers, options)
