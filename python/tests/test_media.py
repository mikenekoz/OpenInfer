"""Reading images and videos: probing headers and packet timestamps without decoding pixels, deferred
decoding and plan checks, positional prompt layout, and Qwen3.5 equivalence."""

import importlib.util
import io
import os
import pickle
import shutil
import struct
import subprocess
from fractions import Fraction
from pathlib import Path

import pytest

import openinfer as oi
from openinfer import media

np = pytest.importorskip("numpy")
Image = pytest.importorskip("PIL.Image")

QWEN_DIR = Path(__file__).parents[2] / "examples" / "qwen3_5"


def png(image, **kw):
    out = io.BytesIO()
    image.save(out, kw.pop("format", "PNG"), **kw)
    return out.getvalue()


def _load_qwen_module(monkeypatch, filename: str, module_name: str):
    monkeypatch.syspath_prepend(str(QWEN_DIR))
    spec = importlib.util.spec_from_file_location(module_name, QWEN_DIR / filename)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_images():
    pixels = np.arange(4 * 6 * 3, dtype=np.uint8).reshape(4, 6, 3) * 3
    assert (media.read_image(png(Image.fromarray(pixels))) == pixels).all()
    # what is stored lying down is turned up
    turned = Image.new("RGB", (6, 4), "blue")
    exif = turned.getexif()
    exif[0x0112] = 6
    assert media.read_image(png(turned, exif=exif)).shape == (6, 4, 3)
    assert media.read_image(png(Image.new("L", (5, 3), 7))).tolist() == [[[7] * 3] * 5] * 3
    assert media.read_image(png(Image.new("RGBA", (5, 3), (1, 2, 3, 0)))).tolist() == [[[1, 2, 3]] * 5] * 3
    for data, match in [(b"nothing", "cannot read the image"), (b"", "cannot read the image"),
                        (png(Image.fromarray(np.zeros((400, 400, 3), np.uint8)))[:200], "cannot read the image")]:
        with pytest.raises(ValueError, match=match):
            media.read_image(data)
    with pytest.raises(ValueError, match="6 x 4 pixels is too large"):
        media.read_image(png(turned), max_stored=23)
    # 16 bits of grey
    grey = Image.fromarray((np.arange(256, dtype=np.uint16) * 257).reshape(16, 16))
    assert (media.read_image(png(grey))[..., 0] == np.arange(256).reshape(16, 16)).all()


def test_only_formats_that_are_pixels():
    # PostScript is a program, which Pillow would have run
    eps = b"%!PS-Adobe-3.0 EPSF-3.0\n%%BoundingBox: 0 0 10 10\n%%EndComments\n{} loop\n"
    with pytest.raises(ValueError, match="cannot read the image"):
        media.read_image(eps)
    for name in ("JPEG", "WEBP", "GIF", "BMP"):
        assert media.read_image(png(Image.new("RGB", (8, 6), "red"), format=name)).shape == (6, 8, 3)


@pytest.mark.parametrize(("size", "limits", "want"), [
    ((480, 640), {}, (480, 640)),
    ((480, 640), dict(multiple=32), (480, 640)),
    ((777, 333), dict(multiple=32), (768, 320)),
    ((5, 5), dict(multiple=32), (32, 32)),
    ((480, 640), dict(multiple=32, max_pixels=100_000), (256, 352)),
    ((30, 40), dict(multiple=32, min_pixels=65536), (224, 320)),
    ((1000, 1000), dict(max_pixels=10_000), (100, 100)),
    # all frames count
    ((480, 640), dict(multiple=32, max_pixels=400_000, frames=4), (256, 352)),
    ((30, 40), dict(multiple=32, min_pixels=4 * 65536, frames=4), (224, 320)),
])
def test_sizes(size, limits, want):
    assert media.fit(*size, **limits) == want
    assert media.read_image(png(Image.new("RGB", size[::-1])), **{k: v for k, v in limits.items() if k != "frames"}
                            ).shape == (*media.fit(*size, **{**limits, "frames": 1}), 3)


def test_sizes_keep_to_the_limits():
    rng = np.random.default_rng(0)
    for _ in range(3000):
        h, w, frames = (int(n) for n in rng.integers(1, (4000, 4000, 9)))
        if max(h, w) > 200 * min(h, w):
            continue
        a, b = media.fit(h, w, multiple=32, min_pixels=65536, max_pixels=2 << 20, frames=frames)
        assert a % 32 == b % 32 == 0 and min(a, b) >= 32
        # a side of one multiple cannot get any smaller
        assert 65536 <= frames * a * b and (frames * a * b <= 2 << 20 or min(a, b) == 32)
    with pytest.raises(ValueError, match="2001 x 10 pixels is too narrow"):
        media.fit(10, 2001)


def test_patches():
    frames = np.random.default_rng(0).integers(0, 256, (2, 8, 12, 3), np.uint8)
    values, where = media.patches(frames, 2, merge=2)
    assert values.shape == (6, 4, 24) and values.dtype == np.float32 and where.shape == (6, 4, 2) and where.dtype == np.int32
    # the first item is the four patches in the upper left corner, the next is to its right
    assert where[0].tolist() == [[0, 0], [0, 1], [1, 0], [1, 1]] and where[1].tolist() == [[0, 2], [0, 3], [1, 2], [1, 3]]
    for item in range(6):
        for patch in range(4):
            y, x = where[item, patch] * 2
            want = frames[:, y: y + 2, x: x + 2].transpose(3, 0, 1, 2).reshape(-1)
            assert np.allclose(values[item, patch], want / 127.5 - 1, atol=1e-6)
    # each color its own mean
    values, _ = media.patches(frames, 2, mean=(0.1, 0.2, 0.3), std=(1, 1, 2))
    assert values.shape == (24, 1, 24)
    assert np.allclose(values[0, 0].reshape(3, 8)[2], (frames[:, :2, :2, 2].reshape(-1) / 255 - 0.3) / 2, atol=1e-6)
    with pytest.raises(ValueError, match="12 x 8 pixels are not whole items of 8 x 8"):
        media.patches(frames, 4, merge=2)


class Letters:
    """A tokenizer: `<...>` is one token, and so is any other letter."""

    def encode(self, text):
        import re

        return [1000 + len(p) if len(p) > 1 else ord(p) for p in re.findall(r"<[^>]*>|.", text)]


def test_prompts():
    def image(data):
        yield media.Call((2, 3), {"x": data})

    def sound(data):
        yield "a<b>"
        for n in data:
            yield media.Call((n,), {"n": n})
            yield [7, 8]

    layout = media.Prompt(Letters(), image=("<image>", image), audio=("<audio--->", sound))
    I, A = 1007, 1010  # noqa: E741
    files = [oi.Medium("image", "", b"1"), oi.Medium("audio", "", bytes([2, 1])), oi.Medium("image", "", b"2")]
    layout.check([5, I, 6, A, I], files)
    x = layout([5, I, 6, A, I], files)
    assert x.tokens == [5, *[I] * 6, 6, ord("a"), 1003, A, A, 7, 8, A, 7, 8, *[I] * 6]
    assert [(c.first, c.shape) for c in x.calls] == [(1, (2, 3)), (10, (2,)), (14, (1,)), (17, (2, 3))]
    assert [c.inputs for c in x.calls] == [{"x": b"1"}, {"n": 2}, {"n": 1}, {"x": b"2"}]
    assert np.flatnonzero(x.is_media).tolist() == [*range(1, 7), 10, 11, 14, *range(17, 23)] and x.is_media.dtype == np.int32
    assert pickle.loads(pickle.dumps(x)).calls[3] == x.calls[3]
    assert layout([1, 2], [])[0] == [1, 2]
    for tokens, given, match in [([I, I], files[:1], "a place for a further image"), ([A], files[:1], "a place for a further audio"),
                                 ([I], files, "more media than its prompt has places for")]:
        with pytest.raises(ValueError, match=match):
            layout.check(tokens, given)
        with pytest.raises(ValueError, match=match):
            layout(tokens, given)
    with pytest.raises(ValueError, match="'xy' is not one token but 2"):
        media.Prompt(Letters(), image=("xy", image))


def video(levels, *, fps=30, size=(64, 48), codec="mpeg4", container="mp4", times=None):
    """A video whose frame `i` is grey of brightness `levels[i]`."""
    av = pytest.importorskip("av")
    out = io.BytesIO()
    with av.open(out, "w", format=container) as box:
        stream = box.add_stream(codec, rate=fps)
        coder = stream.codec_context
        coder.width, coder.height, coder.pix_fmt = *size, "yuv420p"
        coder.time_base = Fraction(1, 1000 if times else fps)
        for i, level in enumerate(levels):
            frame = av.VideoFrame.from_ndarray(np.full((size[1], size[0], 3), level, np.uint8), format="rgb24")
            frame.pts, frame.time_base = times[i] if times else i, coder.time_base
            box.mux(stream.encode(frame))
        box.mux(stream.encode())
    return out.getvalue()


def levels(v):
    """The brightness of each frame, in steps of 10."""
    return [round(float(f.mean()) / 10) for f in v.frames]


def test_the_frames_of_a_video():
    data = video([10 * (i // 10 + 1) for i in range(100)])  # 3.33 s: ten frames of each brightness
    v = media.read_video(data, fps=3)
    assert v.frames.shape == (10, 48, 64, 3) and v.frames.dtype == np.uint8
    # evenly from the first to the last
    assert np.allclose(v.seconds, np.linspace(0, 99, 10).round() / 30)
    assert levels(v) == list(range(1, 11))
    assert len(media.read_video(data, fps=None, max_frames=1000).frames) == 100
    assert media.read_video(data, fps=0.1).seconds.tolist() == [0]
    assert np.allclose(media.read_video(data, fps=0.1, min_frames=2).seconds, [0, 3.3])
    assert levels(media.read_video(data, fps=30, max_frames=4)) == [1, 4, 7, 10]
    assert len(media.read_video(video([50] * 3), fps=60, min_frames=9).frames) == 3  # there are no more

    # all ten frames together are the limit
    v = media.read_video(data, fps=3, multiple=8, max_pixels=10 * 24 * 32)
    assert v.frames.shape == (10, 24, 32, 3) and levels(v) == list(range(1, 11))
    assert len(pickle.loads(pickle.dumps(v)).frames) == 10


def test_frames_in_groups():
    data = video([10 * (i // 10 + 1) for i in range(50)])  # 1.67 s
    v = media.read_video(data, fps=3, group=2, multiple=16)
    assert levels(v) == [1, 2, 3, 4, 5] + [5] and v.seconds[-1] == v.seconds[-2]  # the last once more
    groups = list(v.groups())
    assert [f.shape for f, _ in groups] == [(2, 48, 64, 3)] * 3
    assert np.allclose([s for _, s in groups], [(v.seconds[0] + v.seconds[1]) / 2, (v.seconds[2] + v.seconds[3]) / 2, v.seconds[4]])
    # they count in the size: six frames of it, not five
    v = media.read_video(data, fps=3, group=2, multiple=8, max_pixels=6 * 24 * 32)
    assert v.frames.shape == (6, 24, 32, 3)
    assert [len(f) for f, _ in media.read_video(data, fps=3).groups()] == [1] * 5


def test_frames_out_of_order_and_uneven_in_time():
    # h264 stores frames in another order than they are shown
    if "libx264" in pytest.importorskip("av").codecs_available:
        v = media.read_video(video([10 * (i // 5 + 1) for i in range(60)], codec="libx264"), fps=6)
        assert levels(v) == [round(i) // 5 + 1 for i in np.linspace(0, 59, 12).round()]
    times = [0, 100, 200, 1200, 2200, 3200]
    v = media.read_video(video([10, 20, 30, 40, 50, 60], times=times, container="matroska"), fps=None)
    assert np.allclose(v.seconds, np.array(times) / 1000, atol=2e-3) and levels(v) == [1, 2, 3, 4, 5, 6]
    # avi does not note when frames are shown, only the order they are stored in
    if "libx264" in pytest.importorskip("av").codecs_available:
        v = media.read_video(video([100] * 60, codec="libx264", container="avi"), fps=6)
        assert (np.diff(v.seconds) > 0).all() and 1.7 < v.seconds[-1] < 2.1


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="no ffmpeg to note a rotation with")
@pytest.mark.parametrize("turn", [90, 180, 270])
def test_videos_are_turned_the_right_way_up(tmp_path, turn):
    av = pytest.importorskip("av")
    out = io.BytesIO()
    corner = np.zeros((48, 64, 3), np.uint8)
    corner[:24, :32] = 200
    with av.open(out, "w", format="mp4") as box:
        stream = box.add_stream("mpeg4", rate=10)
        coder = stream.codec_context
        coder.width, coder.height, coder.pix_fmt = 64, 48, "yuv420p"
        box.mux(stream.encode(av.VideoFrame.from_ndarray(corner, format="rgb24")))
        box.mux(stream.encode())
    (tmp_path / "flat.mp4").write_bytes(out.getvalue())
    run = lambda *a: subprocess.run(["ffmpeg", "-loglevel", "error", *map(str, a)], check=True, cwd=tmp_path)  # noqa: E731
    run("-display_rotation", turn, "-i", "flat.mp4", "-c", "copy", "noted.mp4")
    run("-i", "noted.mp4", "-frames:v", 1, "shown.png")  # turns it as players do
    shown = np.asarray(Image.open(tmp_path / "shown.png"))
    raw = (tmp_path / "noted.mp4").read_bytes()
    spec = media.probe_video(raw)
    assert spec.size == shown.shape[:2] and spec.turns == (turn // 90) % 4
    got = media.decode_video(raw, spec).frames[0]
    assert got.shape == shown.shape and np.abs(got.astype(int) - shown).max() < 40


def test_files_that_are_not_videos(tmp_path, monkeypatch):
    good = video([100] * 30)
    # lists of other files, which the library would open: here, ones next to the server
    monkeypatch.chdir(tmp_path)
    Path("secret.mp4").write_bytes(good)
    Path("secret.ts").write_bytes(video([100] * 30, codec="mpeg2video", container="mpegts"))
    playlist = "#EXTM3U\n#EXT-X-TARGETDURATION:10\n#EXTINF:1,\n{0}\n#EXT-X-ENDLIST\n"
    for text in (playlist.format("secret.ts"), playlist.format(f"file:{tmp_path}/secret.ts"),
                 "ffconcat version 1.0\nfile secret.mp4\n"):
        with pytest.raises(ValueError, match="cannot read the video"):
            media.read_video(text.encode())
    for data in (b"", b"nothing", good[:40]):
        with pytest.raises(ValueError, match="cannot read the video"):
            media.read_video(data)
    with pytest.raises(ValueError, match="64 x 48 pixels is too large"):
        media.read_video(good, max_stored=1000)
    with pytest.raises(ValueError, match="2 frames of 64 x 48 pixels are too large"):
        media.read_video(good, max_bytes=10000)
    # one that is small only at first
    grows = video([100] * 10, codec="mpeg2video", container="mpegts") + video(
        [100] * 10, codec="mpeg2video", container="mpegts", size=(640, 480))
    with pytest.raises(ValueError, match="cannot read the video|640 x 480 pixels is too large"):
        media.read_video(grows, fps=None, max_stored=64 * 48)
    with pytest.raises(ValueError, match="planned|size|cannot read the video"):
        media.read_video(grows, fps=None)
    # a broken tail is refused rather than silently shortened
    webm = video([100] * 40, container="matroska", size=(320, 240))
    assert len(media.read_video(webm, fps=None, max_frames=1000).frames) == 40
    with pytest.raises(ValueError, match="cannot read the video"):
        media.decode_video(webm[:len(webm)//2], media.probe_video(webm, fps=None, max_frames=1000))


def test_parts():
    decode = media.VideoDecoder(fps=1, workers=3)
    clip = oi.Medium("video", "video/mp4", video([100] * 90))
    assert decode.workers == 3 and len(decode.function(clip).frames) == 3
    assert len(decode.function(clip, fps=2).frames) == 6 and len(decode.function(clip.data).frames) == 3
    with pytest.raises(ValueError, match="expected video, got image"):
        decode.function(oi.Medium("image", "image/png", b""))
    image = oi.Medium("image", "image/png", png(Image.new("RGB", (4, 2))))
    assert media.ImageDecoder().function(image).shape == (2, 4, 3)
    with pytest.raises(NotImplementedError, match="only 'cpu'"):
        media.VideoDecoder(backend="gpu")


def _move_png_exif_after_idat(raw: bytes) -> bytes:
    """Move a PNG's `eXIf` chunk after its `IDAT` chunks to verify header-only chunk scanning."""
    chunks, exif_chunk = [], b""
    pos = 8
    while pos + 12 <= len(raw):
        n = int.from_bytes(raw[pos: pos + 4], "big")
        kind = raw[pos + 4: pos + 8]
        whole = raw[pos: pos + 12 + n]
        if kind == b"eXIf":
            exif_chunk = whole
        elif kind == b"IEND":
            chunks.append(exif_chunk)
            chunks.append(whole)
        else:
            chunks.append(whole)
        pos += 12 + n
    assert exif_chunk
    return raw[:8] + b"".join(chunks)


def test_image_probe_never_decodes_pixels_and_matches_direct(monkeypatch):
    base = Image.fromarray(np.arange(10 * 16 * 3, dtype=np.uint8).reshape(10, 16, 3))
    cases = []
    for fmt in ("PNG", "JPEG", "WEBP", "GIF", "BMP"):
        cases.append((png(base, format=fmt), dict(multiple=8), 1))
    for orientation in range(1, 9):
        exif = base.getexif()
        exif[0x0112] = orientation
        cases.append((png(base, exif=exif), dict(multiple=8, min_pixels=256), orientation))
        cases.append((png(base, format="JPEG", exif=exif), dict(multiple=4), orientation))
    exif6 = base.getexif()
    exif6[0x0112] = 6
    cases.append((_move_png_exif_after_idat(png(base, exif=exif6)), dict(multiple=8), 6))

    def forbid_load(self):
        raise AssertionError("pixel decode called during probe_image")

    probed = []
    with monkeypatch.context() as m:
        import PIL.ImageFile
        m.setattr(PIL.ImageFile.ImageFile, "load", forbid_load)
        m.setattr(Image.Image, "load", forbid_load)
        for raw, kw, want_orient in cases:
            spec = media.probe_image(raw, **kw)
            assert spec.orientation == want_orient and spec.stored == (10, 16)
            assert pickle.loads(pickle.dumps(spec)) == spec
            probed.append((raw, kw, spec))

    for raw, kw, spec in probed:
        decoded = media.decode_image(raw, spec)
        direct = media.read_image(raw, **kw)
        assert decoded.shape == spec.shape and np.array_equal(decoded, direct)

    raw_rot, _, spec_rot = probed[-1]
    with pytest.raises(ValueError, match="orientation"):
        media.decode_image(raw_rot, spec_rot._replace(orientation=1))
    with pytest.raises(ValueError, match="stored size"):
        media.decode_image(raw_rot, spec_rot._replace(stored=(16, 10)))
    with pytest.raises(ValueError, match="expected image, got video"):
        media.probe_image(oi.Medium("video", "video/mp4", b""))


def _with_mp4_turns(raw: bytes, turns: int) -> bytes:
    identity = struct.pack(">9i", 1 << 16, 0, 0, 0, 1 << 16, 0, 0, 0, 1 << 30)
    matrices = {
        0: (1 << 16, 0, 0, 0, 1 << 16, 0, 0, 0, 1 << 30),
        1: (0, -(1 << 16), 0, 1 << 16, 0, 0, 0, 0, 1 << 30),
        2: (-(1 << 16), 0, 0, 0, -(1 << 16), 0, 0, 0, 1 << 30),
        3: (0, 1 << 16, 0, -(1 << 16), 0, 0, 0, 0, 1 << 30),
    }
    # Update only the track header, leaving the movie header unchanged.
    start = raw.index(identity, raw.index(b"tkhd"))
    return raw[:start] + struct.pack(">9i", *matrices[turns]) + raw[start+len(identity):]


def test_video_probe_never_decodes_pixels_and_matches_direct(monkeypatch):
    av = pytest.importorskip("av")
    flat = video([10 * (i + 1) for i in range(9)], fps=10, size=(64, 48))
    uneven = video([10, 20, 30, 40, 50], times=[0, 80, 250, 1400, 2900], container="matroska", size=(96, 64))
    cases = [
        (flat, dict(fps=4, group=2, multiple=16)),
        (flat, dict(fps=None, group=2, multiple=32, min_pixels=6 * 64 * 64)),
        (uneven, dict(fps=None, group=2, multiple=32)),
        (_with_mp4_turns(flat, 1), dict(fps=3, group=2, multiple=16)),
        (_with_mp4_turns(flat, 2), dict(fps=3, group=2, multiple=16)),
        (_with_mp4_turns(flat, 3), dict(fps=3, group=2, multiple=16)),
    ]

    def forbid_decode(*args, **kwargs):
        raise AssertionError("frame decode called during probe_video")

    probed = []
    with monkeypatch.context() as m:
        m.setattr(av.container.InputContainer, "decode", forbid_decode)
        for raw, kw in cases:
            spec = media.probe_video(raw, **kw)
            assert pickle.loads(pickle.dumps(spec)) == spec
            assert hash(spec) == hash(pickle.loads(pickle.dumps(spec)))
            probed.append((raw, kw, spec))

    assert [s.turns for _, _, s in probed[3:]] == [1, 2, 3]
    assert [s.size for _, _, s in probed[3:]] == [(64, 48), (48, 64), (64, 48)]
    # 5 uneven frames in groups of 2 -> padded to 6 frames (3 groups), last frame repeated
    uneven_spec = probed[2][2]
    assert uneven_spec.groups == ((0, 2), (2, 4), (4, 6)) and uneven_spec.seconds[4] == uneven_spec.seconds[5]

    for raw, kw, spec in probed:
        decoded = media.decode_video(raw, spec)
        direct = media.read_video(raw, **kw)
        assert decoded.frames.shape == spec.shape and decoded.group == direct.group
        assert np.array_equal(decoded.frames, direct.frames)
        assert np.allclose(decoded.seconds, direct.seconds)
        assert np.allclose([s for _, s in decoded.groups()], spec.group_seconds())

    raw0, _, spec0 = probed[0]
    with pytest.raises(ValueError, match="rotation"):
        media.decode_video(raw0, spec0._replace(turns=1, size=spec0.size[::-1]))
    with pytest.raises(ValueError, match="more than the planned"):
        media.decode_video(raw0, spec0._replace(
            total=4, indices=(0, 1, 2, 3), seconds=tuple( (spec0.pts[i] - spec0.pts[0]) * spec0.time_base for i in range(4) ),
            groups=((0, 2), (2, 4)), pts=spec0.pts[:4],
        ))
    with pytest.raises(ValueError, match="planned 10"):
        media.decode_video(raw0, spec0._replace(total=10, pts=(*spec0.pts, spec0.pts[-1] + 1)))
    shifted_pts = (*spec0.pts[:-1], spec0.pts[-1] + 10)
    shifted_sec = [float((shifted_pts[i] - shifted_pts[0]) * spec0.time_base) for i in spec0.indices]
    shifted_sec += [shifted_sec[-1]] * (spec0.room - len(spec0.indices))
    with pytest.raises(ValueError, match="timestamps"):
        media.decode_video(raw0, spec0._replace(pts=shifted_pts, seconds=tuple(shifted_sec)))


def test_video_32_frames_16_groups_and_stage_batches(tmp_path, monkeypatch):
    av = pytest.importorskip("av")
    vision = _load_qwen_module(monkeypatch, "vision.py", "qwen_vision_stage_test")

    # 32 frames, 1024 x 1024 each, 2 frames per group, spatial stride 32 -> 16 groups of 1024 rows (16,384 tokens)
    clip_bytes = video([40 + 4 * i for i in range(32)], fps=16, size=(1024, 1024))
    cfg = vision.VisionConfig(video_min_pixels=4096, video_max_pixels=32 * 1024 * 1024)
    medium = oi.Medium("video", "video/mp4", clip_bytes)

    with monkeypatch.context() as m:
        m.setattr(av.container.InputContainer, "decode",
                  lambda *a, **k: (_ for _ in ()).throw(AssertionError("decoded pixels during probe")))
        spec = vision.probe(cfg, medium, fps=None, max_frames=64)
        slices = vision.group_items(cfg, spec)

    assert spec.size == (1024, 1024) and len(spec.groups) == 16
    assert slices == [(1024 * i, 1024 * (i + 1)) for i in range(16)]

    class VideoTokens:
        def encode(self, text):
            if text in ("<|vision_start|>", "<|vision_end|>", "<|image_pad|>", "<|video_pad|>"):
                return [{"<|vision_start|>": 1, "<|vision_end|>": 2, "<|image_pad|>": 3, "<|video_pad|>": 4}[text]]
            return [2000 + round(float(text.split()[0][1:]) * 10), 1]

    layout = vision.prompt_layout(cfg, VideoTokens())
    prompt_in = [10, 1, 4, 2, 11]
    x_from_spec = layout(prompt_in, [spec])
    assert int(x_from_spec.is_media.sum()) == 16384 and len(x_from_spec.calls) == 16
    assert all(c.shape == (32, 32) for c in x_from_spec.calls)

    if oi._core.CUDA and shutil.which("nvidia-smi") is None:
        return

    (tmp_path / "config.json").write_text('{"vocab_size": 64}')
    (tmp_path / "model.safetensors").write_bytes((2).to_bytes(8, "little") + b"{}")

    class PassthroughVision(oi.Module):
        def forward(self, patches, hw, offsets):
            return patches.view(oi.P, 16)

    graph = oi.trace(PassthroughVision(), inputs={
        "patches": oi.Input([oi.P, 4, 4], oi.bf16),
        "hw": oi.Input([oi.P, 4, 2], oi.i32),
        "offsets": oi.CallOffsets(),
    })
    # Distinct per-group rows exactly representable by bf16.
    patches_data = np.repeat(np.arange(16, dtype=np.float32), 1024)[:,None,None] * 16 + np.arange(16,dtype=np.float32).reshape(1,4,4)
    hw_data = np.zeros((16384, 4, 2), np.int32)

    # max 4 groups (4096 items) per batch -> 16 ready groups finish in 4 batches
    stage4 = oi.Stage(graph, tmp_path, memory=16 << 20, max_items=4 * 1024, max_calls=4)
    with stage4.start() as p:
        handles4 = [p.stage(patches=patches_data[s:e], hw=hw_data[s:e]) for s, e in slices]
        assert p.info()["waiting_calls"] == 16 and not any(h.ready for h in handles4)
        x4 = layout(prompt_in, [spec], [handles4])
        off4 = vision.position_offset(x4)
        batches = 0
        for start_group in range(0, 16, 4):
            assert not handles4[start_group].ready
            got = handles4[start_group].numpy()
            batches += 1
            assert np.array_equal(got, patches_data[start_group * 1024: (start_group + 1) * 1024].reshape(1024, 16))
            assert [h.ready for h in handles4] == [i < (start_group + 4) for i in range(16)]
        assert batches == 4 and p.info()["waiting_calls"] == 0

    # changing batch cap (e.g. 2 groups per batch) does not change any of the 16,384 feature positions
    stage2 = oi.Stage(graph, tmp_path, memory=16 << 20, max_items=2 * 1024, max_calls=2)
    with stage2.start() as p:
        handles2 = [p.stage(patches=patches_data[s:e], hw=hw_data[s:e]) for s, e in slices]
        x2 = layout(prompt_in, [spec], [handles2])
        off2 = vision.position_offset(x2)
        assert x2.tokens == x4.tokens == x_from_spec.tokens
        assert np.array_equal(x2.is_media, x4.is_media) and int(x2.is_media.sum()) == 16384
        assert [(c.first, c.shape) for c in x2.calls] == [(c.first, c.shape) for c in x4.calls]
        assert np.array_equal(off2, off4)


CHECKPOINT = Path(os.environ.get("OPENINFER_QWEN3_5_4B", Path.home() / "models/Qwen3.5-4B"))


@pytest.mark.skipif(not (CHECKPOINT / "tokenizer.json").exists(), reason="no Qwen3.5-4B tokenizer")
def test_tokenizer():
    t = oi.Tokenizer(CHECKPOINT)
    text = "<|im_start|>user\nWhat is 2+2? 你好<|im_end|>"
    tokens = t.encode(text)
    assert tokens[0] == t.encode("<|im_start|>")[0] and len(t.encode("<|im_start|>")) == 1
    assert t.decode(tokens) == text
    with pytest.raises(ValueError):
        oi.Tokenizer("/nowhere")


def test_qwen_video_replaces_template_wrapper(monkeypatch):
    vision = _load_qwen_module(monkeypatch, "vision.py", "qwen_vision_wrapper")

    class Tokens:
        def encode(self, text):
            return {"<|vision_start|>": [1], "<|vision_end|>": [2], "<|image_pad|>": [3], "<|video_pad|>": [4],
                    "<0.5 seconds><|vision_start|>": [5, 1], "<2.5 seconds><|vision_start|>": [6, 1]}[text]

    clip = media.Video(np.zeros((4, 32, 32, 3), np.uint8), np.arange(4), group=2)
    monkeypatch.setattr(media, "read_video", lambda *args, **kwargs: clip)
    prepare = vision.preparation(vision.VisionConfig(min_pixels=1024), Tokens())
    image = oi.Medium("image", "image/png", png(Image.new("RGB", (32, 32))))
    video_file = oi.Medium("video", "video/mp4", b"")
    x, _ = prepare([9, 1, 3, 2, 1, 4, 2, 8], [image, video_file])
    assert x.tokens == [9, 1, 3, 2, 5, 1, 4, 2, 6, 1, 4, 2, 8]
    assert [call.first for call in x.calls] == [2, 6, 10]


def test_qwen_served_run_defers_decode_and_matches_eager_preparation(monkeypatch):
    av = pytest.importorskip("av")
    vision = _load_qwen_module(monkeypatch, "vision.py", "qwen_vision_served")
    served = _load_qwen_module(monkeypatch, "Qwen3.5-4B.py", "qwen_served_app")

    # Stub the generation boundary along with FakeProgram. The plan tests
    # exercise oi.generate against actual EngineEntry instances.
    monkeypatch.setattr(oi, "generate", lambda entry,tokens,**kw: entry.loop(entry.scan(tokens,**kw)))

    class Tokens:
        def encode(self, text):
            table = {"<|vision_start|>": [1], "<|vision_end|>": [2], "<|image_pad|>": [3], "<|video_pad|>": [4]}
            if text in table:
                return table[text]
            assert text.endswith(" seconds><|vision_start|>") and text.startswith("<")
            tenths = round(float(text[1:].split()[0]) * 10)
            return [500 + tenths, 1]

    cfg = vision.VisionConfig(min_pixels=1024, max_pixels=1 << 20, video_min_pixels=1024, video_max_pixels=1 << 20)
    cut_fn, cut_out = vision.cutter(cfg)
    video_opts = dict(fps=None, min_frames=1, max_frames=16)
    run = served.make_run(cfg, Tokens(), **video_opts)
    eager = vision.preparation(cfg, Tokens(), **video_opts)

    class FakeRef:
        def __init__(self, source, shape, dtype, slice_range=None):
            self.source = source
            self.shape = tuple(shape)
            self.dtype = dtype
            self.slice_range = (0, shape[0]) if slice_range is None else slice_range

        def __getitem__(self, item):
            assert isinstance(item, slice) and item.step is None
            assert isinstance(item.start, int) and isinstance(item.stop, int)
            assert 0 <= item.start < item.stop <= self.shape[0]
            base = self.slice_range[0]
            return FakeRef(self.source, (item.stop - item.start, *self.shape[1:]), self.dtype,
                           (base + item.start, base + item.stop))

        def at(self, first: int):
            assert isinstance(first, int) and first >= 0
            return ("at", self, first)

    class FakeEntry:
        def scan(self, tokens, **inputs):
            return ("scan", list(tokens), inputs)

        def loop(self, first):
            return ("loop", first)

    class FakeProgram:
        def __init__(self):
            self.decodes = []
            self.visions = []
            self.lm = type("LM", (), {"forward": FakeEntry()})()

        def decode(self, *args):
            declared = cut_out(*args)
            assert set(declared) == {"patches", "hw"}
            for spec in declared.values():
                assert isinstance(spec, oi.Input) and all(isinstance(d, int) for d in spec.shape)
            idx = len(self.decodes)
            self.decodes.append(args)
            return {name: FakeRef(("host", idx, name), spec.shape, spec.dtype) for name, spec in declared.items()}

        def vision(self, **inputs):
            assert set(inputs) == {"patches", "hw"}
            p_ref, hw_ref = inputs["patches"], inputs["hw"]
            assert p_ref.dtype is oi.bf16 and p_ref.shape[1:] == (cfg.per_item, cfg.patch_values)
            assert hw_ref.dtype is oi.i32 and hw_ref.shape == (p_ref.shape[0], cfg.per_item, 2)
            idx = len(self.visions)
            self.visions.append((p_ref, hw_ref))
            return FakeRef(("vision", idx), (p_ref.shape[0], cfg.out), oi.bf16)

    class Req:
        def __init__(self, tokens, media_items=()):
            self.tokens = list(tokens)
            self.media = list(media_items)

    # rotated image + uneven odd-frame video (padded last group) + second image + repeated video
    raw_img = Image.fromarray(np.arange(64 * 32 * 3, dtype=np.uint8).reshape(32, 64, 3))
    exif = raw_img.getexif()
    exif[0x0112] = 6  # upright becomes 64 x 32 -> 2 x 1 items
    img1 = oi.Medium("image", "image/png", png(raw_img, exif=exif))
    img2 = oi.Medium("image", "image/png", png(Image.fromarray(np.full((64, 64, 3), 120, np.uint8))))
    vid1 = oi.Medium("video", "video/mp4",
                     video([20, 60, 140], times=[0, 400, 1600], container="matroska", size=(64, 32)))
    vid2 = oi.Medium("video", "video/mp4", _with_mp4_turns(video([50, 150], fps=2, size=(64, 32)), 1))

    # text, image1, literal <|vision_start|> token, video1, image2, video2 (interleaved + repeated vision markers)
    prompt_tokens = [10, 1, 3, 2, 11, 1, 1, 4, 2, 12, 1, 3, 2, 1, 4, 2, 13]
    media_list = [img1, vid1, img2, vid2]

    def forbid(*args, **kwargs):
        raise AssertionError("pixel decode executed inside run()")

    with monkeypatch.context() as m:
        import PIL.ImageFile
        m.setattr(PIL.ImageFile.ImageFile, "load", forbid)
        m.setattr(Image.Image, "load", forbid)
        m.setattr(av.container.InputContainer, "decode", forbid)
        m.setattr(media, "decode_image", forbid)
        m.setattr(media, "decode_video", forbid)
        m.setattr(media, "read_image", forbid)
        m.setattr(media, "read_video", forbid)

        p_text = FakeProgram()
        assert run(p_text, Req([7, 8, 9])) == ("loop", ("scan", [7, 8, 9], {}))
        assert p_text.decodes == [] and p_text.visions == []

        for bad_tokens, bad_media, match in [
            ([1, 3, 2], [vid1], "place for a further image"),
            ([1, 4, 2], [vid1, img1], "more media than its prompt"),
            ([1, 3, 2, 1, 4, 2], [img1], "place for a further video"),
        ]:
            p_bad = FakeProgram()
            with pytest.raises(ValueError, match=match):
                run(p_bad, Req(bad_tokens, bad_media))
            assert p_bad.decodes == [] and p_bad.visions == []

        p = FakeProgram()
        plan = run(p, Req(prompt_tokens, media_list))

    # 1 CPU decode call per medium (video1 has 2 groups, decoded once); 5 vision calls in all (1 + 2 + 1 + 1)
    assert len(p.decodes) == 4 and len(p.visions) == 5
    kind, (op, out_tokens, model_inputs) = plan
    assert (kind, op) == ("loop", "scan")

    # execute the deferred CPU cutter and compare every group and prompt tensor with eager `preparation`
    host_outputs = [cut_fn(*args) for args in p.decodes]
    want_layout, want_offset = eager(prompt_tokens, media_list)
    assert out_tokens == want_layout.tokens
    assert np.array_equal(model_inputs["is_media"], want_layout.is_media)
    assert np.array_equal(model_inputs["position_offset"], want_offset)
    placed = model_inputs["media"]
    assert len(placed) == len(want_layout.calls) == 5

    for (tag, v_ref, first), (p_ref, hw_ref), want_call in zip(placed, p.visions, want_layout.calls):
        assert tag == "at" and first == want_call.first and v_ref.shape[0] == want_call.shape[0] * want_call.shape[1]
        _, host_idx, _ = p_ref.source
        ps, pe = p_ref.slice_range
        hs, he = hw_ref.slice_range
        assert (ps, pe) == (hs, he)
        got_patches = host_outputs[host_idx]["patches"][ps:pe]
        got_hw = host_outputs[host_idx]["hw"][hs:he]
        assert np.array_equal(got_patches, want_call.inputs["patches"])
        assert np.array_equal(got_hw, want_call.inputs["hw"])
