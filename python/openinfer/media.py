"""Images and videos, on the CPU: probing their headers and packet timestamps, decoding and scaling
their pixels, cutting them into patches, and laying a prompt out around them. How large, how many
frames, which tokens: that is the model's, and given as arguments.

Probing (`probe_image`, `probe_video`) reads only headers, EXIF orientation, display rotation and
packet timestamps without decoding pixels, returning an immutable `ImageSpec` or `VideoSpec`. That
plan decides output shapes and prompt positions while `run` builds a request's execution plan;
`decode_image` and `decode_video` later decode pixels in an `oi.host` worker and check that the
decoded media matches what was planned.

Direct helpers (`read_image`, `read_video`) do both steps in one call:

    video = oi.media.read_video(media[0].data, fps=2, multiple=32, max_pixels=4 << 20)

and `ImageDecoder` / `VideoDecoder` wrap them as `oi.host` parts.

What clients send is not to be trusted: every function raises ValueError, which a program answers with
HTTP 400, for what cannot be read, what does not match its headers, and what would take too much memory.
"""

from __future__ import annotations

import io
import math
from typing import TYPE_CHECKING, Any, Callable, Iterable, Iterator, NamedTuple

from .engine import _numpy
from .program import HostFunction, Medium, host

if TYPE_CHECKING:
    import numpy

# 8K video has 33 million
MAX_PIXELS = 1 << 26
MAX_BYTES = 2 << 30

# Formats that are only pixels. Pillow knows others, and hands some of them to programs (EPS to Ghostscript,
# which runs what is in it).
_IMAGES = ("JPEG", "PNG", "WEBP", "GIF", "BMP")
# Containers that hold their data themselves. A playlist (HLS, DASH, concat) is a list of files and
# addresses, which the library would go and open.
_CONTAINERS = "mov,matroska,avi,mpegts,mpeg,flv,ogg,gif,asf"


class ImageSpec(NamedTuple):
    """How an image will be decoded and scaled, from its header and EXIF orientation alone."""

    size: tuple[int, int]
    orientation: int = 1
    stored: tuple[int, int] = (0, 0)

    @property
    def kind(self) -> str:
        return "image"

    @property
    def height(self) -> int:
        return self.size[0]

    @property
    def width(self) -> int:
        return self.size[1]

    @property
    def shape(self) -> tuple[int, int, int]:
        return (*self.size, 3)


class VideoSpec(NamedTuple):
    """How a video will be decoded, scaled and grouped, from its headers and packet timestamps alone."""

    size: tuple[int, int]
    turns: int
    indices: tuple[int, ...]
    seconds: tuple[float, ...]
    groups: tuple[tuple[int, int], ...]
    group: int = 1
    total: int = 0
    coded: tuple[int, int] = (0, 0)
    pts: tuple[int, ...] = ()
    time_base: float = 0.0
    max_stored: int = MAX_PIXELS
    max_bytes: int = MAX_BYTES

    @property
    def kind(self) -> str:
        return "video"

    @property
    def rotation(self) -> int:
        return self.turns * 90

    @property
    def room(self) -> int:
        return len(self.seconds)

    @property
    def height(self) -> int:
        return self.size[0]

    @property
    def width(self) -> int:
        return self.size[1]

    @property
    def shape(self) -> tuple[int, int, int, int]:
        return (len(self.seconds), *self.size, 3)

    def group_seconds(self) -> tuple[float, ...]:
        """The middle of the presentation time of each frame group."""
        return tuple(float(self.seconds[s] + self.seconds[e - 1]) / 2 for s, e in self.groups)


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


def _raw_bytes(data: Medium | bytes, kind: str) -> bytes:
    if isinstance(data, Medium):
        if data.kind != kind:
            raise ValueError(f"expected {kind}, got {data.kind}")
        return data.data
    if isinstance(data, memoryview):
        return bytes(data)
    if not isinstance(data, (bytes, bytearray)):
        raise ValueError(f"cannot read the {kind}: expected bytes")
    return bytes(data)


def fit(height: int, width: int, *, multiple: int = 1, min_pixels: int = 0, max_pixels: int | None = None,
        frames: int = 1) -> tuple[int, int]:
    """The size to scale `frames` pictures of `height` x `width` to: about their shape, each side a whole
    `multiple`, and all their pixels together at most `max_pixels` and at least `min_pixels`."""
    if multiple < 1 or frames < 1:
        raise ValueError("multiple and frames must be positive")
    if height < 1 or width < 1:
        raise ValueError(f"invalid size {width} x {height}")
    if max(height, width) > 200 * min(height, width):
        raise ValueError(f"{width} x {height} pixels is too narrow")
    h, w = (round(n / multiple) * multiple for n in (height, width))
    if max_pixels is not None and frames * h * w > max_pixels:
        scale = math.sqrt(frames * height * width / max_pixels)
        h, w = (math.floor(n / scale / multiple) * multiple for n in (height, width))
    elif frames * h * w < min_pixels:
        scale = math.sqrt(min_pixels / (frames * height * width))
        h, w = (math.ceil(n * scale / multiple) * multiple for n in (height, width))
    return int(max(h, multiple)), int(max(w, multiple))


def _exif_orientation(image, raw: bytes) -> int:
    """EXIF orientation tag (1..8) without decoding pixel data (`PngImageFile.getexif` would `load`)."""
    from PIL import Image

    if image.format == "PNG" and "exif" not in image.info:
        pos = 8
        while pos + 12 <= len(raw):
            n = int.from_bytes(raw[pos: pos + 4], "big")
            if pos + 12 + n > len(raw):
                break
            if raw[pos + 4: pos + 8] == b"eXIf":
                image.info["exif"] = raw[pos + 8: pos + 8 + n]
                break
            pos += 12 + n
    orientation = Image.Image.getexif(image).get(0x0112, 1)
    if isinstance(orientation, (tuple, list)) and len(orientation) == 1:
        orientation = orientation[0]
    return int(orientation) if isinstance(orientation, int) and 1 <= orientation <= 8 else 1


def _upright_size(stored: tuple[int, int], orientation: int) -> tuple[int, int]:
    return (stored[1], stored[0]) if orientation in (5, 6, 7, 8) else stored


def probe_image(data: Medium | bytes, *, multiple: int = 1, min_pixels: int = 0, max_pixels: int | None = None,
                max_stored: int = MAX_PIXELS) -> ImageSpec:
    """Read an image's header and EXIF orientation without decoding its pixels, and return its `ImageSpec`."""
    _library("PIL", "pillow")
    from PIL import Image

    raw = _raw_bytes(data, "image")
    try:
        image = Image.open(io.BytesIO(raw), formats=_IMAGES)
        if image.width <= 0 or image.height <= 0:
            raise ValueError("cannot read the image: missing size")
        if image.width * image.height > max_stored:
            raise ValueError(f"an image of {image.width} x {image.height} pixels is too large")
        orientation = _exif_orientation(image, raw)
        stored = (int(image.height), int(image.width))
    except ValueError:
        raise
    except Exception as e:
        raise ValueError(f"cannot read the image: {e}") from None
    size = fit(*_upright_size(stored, orientation), multiple=multiple, min_pixels=min_pixels, max_pixels=max_pixels)
    return ImageSpec(size=size, orientation=orientation, stored=stored)


def decode_image(data: Medium | bytes, spec: ImageSpec):
    """Decode `data` according to `spec` as uint8 `[height, width, 3]`, checking orientation and shape."""
    np = _numpy("read images")
    _library("PIL", "pillow")
    from PIL import Image, ImageOps

    if len(spec.size) != 2 or spec.size[0] < 1 or spec.size[1] < 1:
        raise ValueError(f"invalid target image size {spec.size}")
    raw = _raw_bytes(data, "image")
    try:
        image = Image.open(io.BytesIO(raw), formats=_IMAGES)
        stored = (int(image.height), int(image.width))
        orientation = _exif_orientation(image, raw)
        if spec.stored != (0, 0) and stored != spec.stored:
            raise ValueError(f"image stored size {stored} does not match planned {spec.stored}")
        if orientation != spec.orientation:
            raise ValueError(f"image orientation {orientation} does not match planned {spec.orientation}")
        image = ImageOps.exif_transpose(image)
        if image.mode[0] == "I":  # 16 bits of grey: `convert` would cut off all above 255
            image = Image.fromarray((np.asarray(image) >> 8).astype(np.uint8))
        pixels = np.asarray(image.convert("RGB"))
    except ValueError:
        raise
    except Exception as e:  # the formats raise all kinds
        raise ValueError(f"cannot read the image: {e}") from None
    if spec.stored != (0, 0) and pixels.shape[:2] != _upright_size(spec.stored, spec.orientation):
        raise ValueError(f"decoded image shape {pixels.shape[:2]} does not match planned {_upright_size(spec.stored, spec.orientation)}")
    out = resize(pixels, spec.size)
    if out.shape != (*spec.size, 3):
        raise ValueError(f"scaled image shape {out.shape} does not match planned {(*spec.size, 3)}")
    return out


def read_image(data: bytes, *, multiple: int = 1, min_pixels: int = 0, max_pixels: int | None = None,
               max_stored: int = MAX_PIXELS):
    """The image as uint8 `[height, width, 3]`, the way up its camera noted, scaled to a size that `fit`
    says: sides that are a whole `multiple`, and `min_pixels` to `max_pixels` of them. Without these, as large
    as it is. One with more than `max_stored` pixels is refused before it is decoded."""
    spec = probe_image(data, multiple=multiple, min_pixels=min_pixels, max_pixels=max_pixels, max_stored=max_stored)
    return decode_image(data, spec)


def resize(pixels, size: tuple[int, int]):
    """uint8 `[height, width, 3]` at another `size` (height, width), bicubic."""
    if tuple(pixels.shape[:2]) == tuple(size):
        return pixels
    np = _numpy("resize images")
    _library("PIL", "pillow")
    from PIL import Image

    return np.asarray(Image.fromarray(pixels).resize((size[1], size[0]), Image.Resampling.BICUBIC))


def _mp4_turns(data: bytes, track_id: int) -> int | None:
    """Counter-clockwise 90-degree turns from the ISO BMFF / QuickTime `tkhd` display matrix."""
    def boxes(buf: memoryview):
        pos = 0
        while pos + 8 <= len(buf):
            size = int.from_bytes(buf[pos: pos + 4], "big")
            kind = bytes(buf[pos + 4: pos + 8])
            head = 8
            if size == 1:
                if pos + 16 > len(buf):
                    return
                size = int.from_bytes(buf[pos + 8: pos + 16], "big")
                head = 16
            elif size == 0:
                size = len(buf) - pos
            if size < head or pos + size > len(buf):
                return
            yield kind, buf[pos + head: pos + size]
            pos += size

    found = None
    for kind, moov in boxes(memoryview(data)):
        if kind != b"moov":
            continue
        for tkind, trak in boxes(moov):
            if tkind != b"trak":
                continue
            for hkind, tkhd in boxes(trak):
                if hkind != b"tkhd" or len(tkhd) < 84:
                    continue
                version = tkhd[0]
                tid_at, mat_at = (20, 52) if version == 1 else (12, 40)
                if len(tkhd) < mat_at + 36:
                    continue
                tid = int.from_bytes(tkhd[tid_at: tid_at + 4], "big")
                m = [int.from_bytes(tkhd[mat_at + 4 * i: mat_at + 4 * (i + 1)], "big", signed=True) for i in range(9)]
                s0, s1 = math.hypot(m[0], m[3]), math.hypot(m[1], m[4])
                turns = round(-math.degrees(math.atan2(m[1] / s1, m[0] / s0)) / 90) % 4 if s0 and s1 else 0
                if tid == track_id:
                    return turns
                if found is None:
                    found = turns
    return found


def _video_turns(raw: bytes, box, stream) -> int:
    fmt = getattr(box.format, "name", "") or ""
    if "mov" in fmt or "mp4" in fmt:
        turns = _mp4_turns(raw, stream.id)
        if turns is not None:
            return turns
    for key, value in (stream.metadata or {}).items():
        if key.lower() == "rotate":
            try:
                return round(-float(value) / 90) % 4
            except ValueError:
                break
    return 0


def _open_video(av, raw: bytes):
    options = {"format_whitelist": _CONTAINERS, "protocol_whitelist": "none"}
    box = av.open(io.BytesIO(raw), options=options)
    if not box.streams.video:
        box.close()
        raise ValueError("cannot read the video: there is none in the file")
    return box, box.streams.video[0]


def probe_video(data: Medium | bytes, *, fps: float | None = 2.0, min_frames: int = 1, max_frames: int = 64,
                group: int = 1, multiple: int = 1, min_pixels: int = 0, max_pixels: int | None = None,
                max_stored: int = MAX_PIXELS, max_bytes: int = MAX_BYTES) -> VideoSpec:
    """Read a video's stream header, display rotation and packet timestamps without decoding pixels,
    and return its immutable `VideoSpec`."""
    if group < 1:
        raise ValueError(f"group must be positive, got {group}")
    if min_frames < 1 or max_frames < 1:
        raise ValueError("min_frames and max_frames must be positive")
    if fps is not None and fps <= 0:
        raise ValueError(f"fps must be positive, got {fps}")
    np = _numpy("read videos")
    av = _library("av", "av")
    raw = _raw_bytes(data, "video")

    try:
        box, stream = _open_video(av, raw)
        with box:
            coded = stream.codec_context
            if not coded.width or not coded.height or coded.width < 0 or coded.height < 0:
                raise ValueError("cannot read the video: frame size is missing")
            if coded.width * coded.height > max_stored:
                raise ValueError(f"a video of {coded.width} x {coded.height} pixels is too large")
            if stream.time_base is None:
                raise ValueError("cannot read the video: time base is missing")
            turns = _video_turns(raw, box, stream)
            pts = []
            for p in box.demux(stream):
                if p.is_discard or (p.size == 0 and p.pts is None and p.dts is None):
                    continue
                if p.pts is None:
                    raise ValueError("cannot read the video: packet timestamps are missing")
                pts.append(int(p.pts))
            shown = tuple(sorted(pts))
            total = len(shown)
            if not total:
                raise ValueError("cannot read the video: it has no frames")
            time_base = float(stream.time_base)
            rate = float(stream.average_rate) if stream.average_rate else 0.0
            if not rate and total > 1:
                span = (shown[-1] - shown[0]) * time_base
                if fps is not None and span <= 0:
                    raise ValueError("cannot read the video: timestamps do not give a duration")
                rate = (total - 1) / max(span, 1e-3)
            coded_hw = (int(coded.height), int(coded.width))
    except av.error.FFmpegError as e:
        raise ValueError(f"cannot read the video: {e.strerror}") from None

    wanted = total if fps is None or not rate else int(total / rate * fps)
    wanted = min(max(wanted, min_frames, 1), max_frames, total)
    indices = tuple(int(i) for i in np.linspace(0, total - 1, wanted).round().astype(int).tolist())
    room = math.ceil(wanted / group) * group
    upright = (coded_hw[1], coded_hw[0]) if turns % 2 else coded_hw
    size = fit(*upright, multiple=multiple, min_pixels=min_pixels, max_pixels=max_pixels, frames=room)
    if room * size[0] * size[1] * 3 > max_bytes:
        raise ValueError(f"{room} frames of {size[1]} x {size[0]} pixels are too large")
    chosen_seconds = [float((shown[i] - shown[0]) * time_base) for i in indices]
    seconds = tuple(chosen_seconds + [chosen_seconds[-1]] * (room - wanted))
    groups = tuple((i, i + group) for i in range(0, room, group))
    return VideoSpec(
        size=size, turns=turns, indices=indices, seconds=seconds, groups=groups, group=group,
        total=total, coded=coded_hw, pts=shown, time_base=time_base, max_stored=max_stored, max_bytes=max_bytes,
    )


def _check_video_spec(np, spec: VideoSpec) -> tuple[int, int]:
    wanted, room = len(spec.indices), len(spec.seconds)
    if spec.group < 1 or wanted < 1 or spec.total < wanted:
        raise ValueError("invalid video sampling plan")
    if room != math.ceil(wanted / spec.group) * spec.group:
        raise ValueError(f"video plan has {room} slots for {wanted} frames in groups of {spec.group}")
    if len(spec.pts) != spec.total:
        raise ValueError(f"video plan has {len(spec.pts)} timestamps for {spec.total} frames")
    if spec.groups != tuple((i, i + spec.group) for i in range(0, room, spec.group)):
        raise ValueError("video plan group boundaries do not match its room and group size")
    if list(spec.indices) != sorted(spec.indices) or spec.indices[0] < 0 or spec.indices[-1] >= spec.total:
        raise ValueError("video plan frame indices are out of range or unordered")
    if len(spec.size) != 2 or spec.size[0] < 1 or spec.size[1] < 1:
        raise ValueError(f"invalid target video size {spec.size}")
    if spec.turns not in (0, 1, 2, 3):
        raise ValueError(f"invalid video turns {spec.turns}")
    if room * spec.size[0] * spec.size[1] * 3 > spec.max_bytes:
        raise ValueError(f"{room} frames of {spec.size[1]} x {spec.size[0]} pixels are too large")
    want_sec = [float((spec.pts[i] - spec.pts[0]) * spec.time_base) for i in spec.indices]
    want_sec += [want_sec[-1]] * (room - wanted)
    if not np.allclose(spec.seconds, want_sec, atol=1e-9, rtol=0):
        raise ValueError("video plan presentation times do not match its packet timestamps")
    return wanted, room


def decode_video(data: Medium | bytes, spec: VideoSpec) -> Video:
    """Decode `data` according to `spec`, verifying frame count, orientation, timestamps and output shape."""
    np = _numpy("read videos")
    av = _library("av", "av")
    raw = _raw_bytes(data, "video")
    wanted, room = _check_video_spec(np, spec)

    frames = np.empty((room, *spec.size, 3), np.uint8)
    seen_pts: list[int] = []
    done = 0
    count = 0
    try:
        box, stream = _open_video(av, raw)
        with box:
            coded = stream.codec_context
            if coded.width * coded.height > spec.max_stored:
                raise ValueError(f"a video of {coded.width} x {coded.height} pixels is too large")
            if spec.coded != (0, 0) and (int(coded.height), int(coded.width)) != spec.coded:
                raise ValueError(f"video header size {(coded.height, coded.width)} does not match planned {spec.coded}")
            stream.codec_context.thread_type = "AUTO"
            # a video can change its size on the way
            stream.codec_context.options = {"max_pixels": str(spec.max_stored)}
            for i, frame in enumerate(box.decode(stream)):
                count = i + 1
                if count > spec.total:
                    raise ValueError(f"video decoded more than the planned {spec.total} frames")
                if frame.width * frame.height > spec.max_stored:
                    raise ValueError(f"a video of {frame.width} x {frame.height} pixels is too large")
                if spec.coded != (0, 0) and (int(frame.height), int(frame.width)) != spec.coded:
                    raise ValueError(f"first frame size {(frame.height, frame.width)} does not match planned {spec.coded}")
                turns = round(frame.rotation / 90) % 4
                if turns != spec.turns:
                    raise ValueError(f"video rotation {turns * 90} does not match planned {spec.turns * 90}")
                if frame.pts is None or frame.time_base is None:
                    raise ValueError("decoded video frame has no timestamp")
                if abs(float(frame.time_base) - spec.time_base) > 1e-12:
                    raise ValueError("decoded video time base does not match planned time base")
                seen_pts.append(int(frame.pts))
                if done < wanted and i == spec.indices[done]:
                    # a phone held upright stores its video lying down, with a note
                    pixels = np.rot90(frame.to_ndarray(format="rgb24"), turns)
                    scaled = resize(pixels, spec.size)
                    while done < wanted and i == spec.indices[done]:
                        frames[done] = scaled
                        done += 1
    except av.error.FFmpegError as e:
        raise ValueError(f"cannot read the video: {e.strerror}") from None

    if count != spec.total or done != wanted:
        raise ValueError(f"cannot read the video: decoded {count} frames, planned {spec.total}")
    # AVI packet timestamps can be in storage order even when the decoder
    # emits reordered frames. Compare the complete set, including duplicates.
    if tuple(sorted(seen_pts)) != spec.pts:
        raise ValueError("decoded video timestamps do not match planned packet timestamps")
    frames[wanted:] = frames[wanted - 1]
    seconds = np.array(spec.seconds, dtype=np.float64)
    if frames.shape != (room, *spec.size, 3) or seconds.shape != (room,):
        raise ValueError("decoded video output shape does not match its plan")
    return Video(frames, seconds, spec.group)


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
    spec = probe_video(
        data, fps=fps, min_frames=min_frames, max_frames=max_frames, group=group, multiple=multiple,
        min_pixels=min_pixels, max_pixels=max_pixels, max_stored=max_stored, max_bytes=max_bytes,
    )
    return decode_video(data, spec)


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
    inputs: Any = ()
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

        def image(spec, features):
            yield oi.media.Call((spec.height // 32, spec.width // 32), features[0])

        layout = oi.media.Prompt(tokenizer, image=("<|image_pad|>", image))
        x = layout(req.tokens, specs_and_features)
        media = [call.inputs.at(call.first) for call in x.calls]

    For each kind (`oi.Medium.kind`, `ImageSpec.kind`, `VideoSpec.kind`) there is the token that marks its
    place and a function that says what to put there. Given `Medium` items it receives `medium.data`; given
    other objects with `.kind` (such as probed specs) it receives the object itself, plus any extra `*args`,
    and yields text, lists of tokens, and `Call`s, which take the marking token once for every vector."""

    def __init__(self, tokenizer, **kinds: tuple[str, Callable[..., Iterable]]):
        self.tokenizer = tokenizer
        self.kinds = {}
        for kind, (mark, function) in kinds.items():
            token = tokenizer.encode(mark)
            if len(token) != 1:
                raise ValueError(f"{kind}: {mark!r} is not one token but {len(token)}")
            self.kinds[token[0]] = (kind, function)

    def check(self, tokens: Iterable[int], media: Iterable) -> None:
        """Check that `tokens` has one marking token of the right kind for each item of `media`."""
        rest = iter(media)
        for token in tokens:
            if token not in self.kinds:
                continue
            kind, _ = self.kinds[token]
            medium = next(rest, None)
            if medium is None or getattr(medium, "kind", None) != kind:
                raise ValueError(f"the prompt has a place for a further {kind}, and the request does not")
        if next(rest, None) is not None:
            raise ValueError("the request has more media than its prompt has places for")

    def __call__(self, tokens: list[int], media: Iterable, *args) -> Layout:
        np = _numpy("lay out prompts")
        out, calls, rest = [], [], iter(media)
        for token in tokens:
            if token not in self.kinds:
                out.append(token)
                continue
            kind, function = self.kinds[token]
            medium = next(rest, None)
            if medium is None or getattr(medium, "kind", None) != kind:
                raise ValueError(f"the prompt has a place for a further {kind}, and the request does not")
            given = medium.data if isinstance(medium, Medium) else medium
            for piece in function(given, *args):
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
            return read(_raw_bytes(medium, kind), **{**options, **changes})

        made = host(decode, workers=workers)
        self.__dict__.update(vars(made))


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
