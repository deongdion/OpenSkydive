"""The server's view of the client's screen: the newest decoded frame."""

from __future__ import annotations

import asyncio
import io
from collections.abc import Sequence
from dataclasses import dataclass

import av
from av.video.codeccontext import VideoCodecContext
from av.video.reformatter import ColorRange, Colorspace
from PIL import Image, ImageDraw

from openskydive.protocol.commands import Point
from openskydive.protocol.geometry import ImageLimits, Size
from openskydive.protocol.video import BinaryKind, FrameMessage

from .model.base import Screenshot


@dataclass(frozen=True, slots=True)
class _Picture:
    sequence: int
    captured_at_us: int
    image: av.VideoFrame


def _encode_png(image: av.VideoFrame) -> bytes:
    buffer = io.BytesIO()
    # The client sends BT.709 with limited range (see the client's video module).
    # PyAV 18, the last for Python 3.11, has no type for `to_image`.
    picture: Image.Image = image.to_image(  # type: ignore[no-untyped-call,unused-ignore]
        src_colorspace=Colorspace.ITU709, src_color_range=ColorRange.MPEG, dst_color_range=ColorRange.JPEG
    )
    picture.save(buffer, "PNG", compress_level=1)
    return buffer.getvalue()


_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def png_size(data: bytes) -> Size | None:
    """The size a PNG declares, read without decoding it; None if it is not a PNG."""
    if not data.startswith(_PNG_SIGNATURE) or data[12:16] != b"IHDR":
        return None
    return Size(int.from_bytes(data[16:20]), int.from_bytes(data[20:24]))


def enlarge(png: bytes, limits: ImageLimits) -> bytes:
    """Scale a crop up to the largest size the model takes, so small details become legible."""
    with Image.open(io.BytesIO(png), formats=["PNG"]) as image:
        image.load()
    if not limits.accepts(Size(image.width, image.height)):
        # A crop of a large part of a high-resolution display: there is nothing to enlarge.
        size = limits.fit(Size(image.width, image.height))
        buffer = io.BytesIO()
        image.resize((size.width, size.height), Image.Resampling.LANCZOS).save(
            buffer, "PNG", compress_level=1
        )
        return buffer.getvalue()
    factor = max(1, limits.max_edge // max(image.size) + 1)
    size = limits.fit(Size(image.width * factor, image.height * factor))
    buffer = io.BytesIO()
    image.resize((size.width, size.height), Image.Resampling.LANCZOS).save(buffer, "PNG", compress_level=1)
    return buffer.getvalue()


def mark_positions(png: bytes, points: Sequence[Point]) -> bytes:
    """Draw a ring around each point. Models misjudge which of two neighbouring buttons a coordinate hits."""
    if not points:
        return png
    with Image.open(io.BytesIO(png)) as image:
        marked = image.convert("RGB")
    draw = ImageDraw.Draw(marked)
    # White on both sides of the colour keeps the ring visible on any background.
    for radius, color in ((17, "white"), (16, "#ff00ff"), (15, "#ff00ff"), (14, "white")):
        for p in points:
            draw.ellipse((p.x - radius, p.y - radius, p.x + radius, p.y + radius), outline=color)
    buffer = io.BytesIO()
    marked.save(buffer, "PNG", compress_level=1)
    return buffer.getvalue()


class Screen:
    """Fed by the connection, read by the agent, both on the event loop."""

    def __init__(self) -> None:
        self._decoder: VideoCodecContext | None = None
        self._picture: _Picture | None = None
        self._updated = asyncio.Condition()
        self._decoding = asyncio.Lock()
        """One decoder may not be used from two threads: when a client resumes, its old connection may
        still be decoding a frame."""
        self._generation = 0

    def reset(self) -> None:
        """A new connection starts with a new key frame, and its clock may be a different one."""
        self._generation += 1
        self._decoder = None
        self._picture = None

    async def feed(self, message: FrameMessage) -> bool | None:
        """Take in one frame. Returns False when a key frame is needed to go on, None when the frame
        belonged to a connection that has been replaced while it was decoded."""
        generation = self._generation
        if message.kind is BinaryKind.UNCHANGED:
            if self._picture is None:
                return False
            image = self._picture.image
        else:
            async with self._decoding:
                if generation != self._generation:
                    return None
                decoded = await asyncio.to_thread(self._decode, message)
            if generation != self._generation:
                return None
            if decoded is None:
                self._decoder = None
                return False
            image = decoded
        async with self._updated:
            self._picture = _Picture(message.sequence, message.captured_at_us, image)
            self._updated.notify_all()
        return True

    def _decode(self, message: FrameMessage) -> av.VideoFrame | None:
        if message.kind is BinaryKind.KEYFRAME:
            decoder = av.CodecContext.create("h264", "r")
            assert isinstance(decoder, VideoCodecContext)
            # Frame threading would hold pictures back.
            decoder.thread_type = "SLICE"
            self._decoder = decoder
        if self._decoder is None:
            return None
        try:
            images = self._decoder.decode(av.Packet(message.payload))
        except av.FFmpegError:
            return None
        if not images or not isinstance(frame := images[-1], av.VideoFrame):
            return None
        return frame if (frame.width, frame.height) == (message.width, message.height) else None

    async def screenshot(self, after_us: int, timeout: float) -> Screenshot:
        """The newest picture taken at or after `after_us`. Raises `TimeoutError`."""

        def recent() -> bool:
            return self._picture is not None and self._picture.captured_at_us >= after_us

        async with asyncio.timeout(timeout), self._updated:
            await self._updated.wait_for(recent)
            picture = self._picture
        assert picture is not None
        return Screenshot(picture.sequence, await asyncio.to_thread(_encode_png, picture.image))
