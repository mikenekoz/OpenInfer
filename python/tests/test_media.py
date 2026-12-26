"""Reading images and videos: which frames, when, which way up, and files that are not what they say."""

import io
import os
import pickle
import shutil
import subprocess
from fractions import Fraction
from pathlib import Path

import pytest

import openinfer as oi
from openinfer import media

np = pytest.importorskip("numpy")
Image = pytest.importorskip("PIL.Image")


def png(image, **kw):
    out = io.BytesIO()
    image.save(out, kw.pop("format", "PNG"), **kw)
    return out.getvalue()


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
    x = layout([5, I, 6, A, I], files)
    assert x.tokens == [5, *[I] * 6, 6, ord("a"), 1003, A, A, 7, 8, A, 7, 8, *[I] * 6]
    assert [(c.first, c.shape) for c in x.calls] == [(1, (2, 3)), (10, (2,)), (14, (1,)), (17, (2, 3))]
    assert [c.inputs for c in x.calls] == [{"x": b"1"}, {"n": 2}, {"n": 1}, {"x": b"2"}]
    assert np.flatnonzero(x.is_media).tolist() == [*range(1, 7), 10, 11, 14, *range(17, 23)] and x.is_media.dtype == np.int32
    assert pickle.loads(pickle.dumps(x)).calls[3] == x.calls[3]
    assert layout([1, 2], []) [0] == [1, 2]
    for tokens, given, match in [([I, I], files[:1], "a place for a further image"), ([A], files[:1], "a place for a further audio"),
                                 ([I], files, "more media than its prompt has places for")]:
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
    got = media.read_video((tmp_path / "noted.mp4").read_bytes()).frames[0]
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
    assert media.read_video(grows, fps=None).frames.shape[1:] == (48, 64, 3)
    # one that breaks off is read as far as it goes
    webm = video([100] * 300, container="matroska", size=(320, 240))
    whole, half = (len(media.read_video(d, fps=None, max_frames=1000).frames) for d in (webm, webm[: len(webm) // 2]))
    assert whole == 300 and 0 < half < 200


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
    monkeypatch.syspath_prepend(str(Path(__file__).parents[2] / "examples" / "qwen3_5"))
    import vision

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
