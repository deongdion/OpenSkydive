"""Capture, compare, encode and hand over frames, on a thread of its own."""

from __future__ import annotations

import fractions
import io
import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass

import av
import numpy as np
from av.video.codeccontext import VideoCodecContext
from av.video.frame import PictureType
from av.video.reformatter import ColorRange, Colorspace
from PIL import Image

from openskydive.protocol.geometry import ImageLimits, Rect, Size
from openskydive.protocol.video import BinaryKind, FrameMessage

from .capture import CapturedImage, CaptureError, ScreenSource
from .frames import FrameLedger, SentFrame

log = logging.getLogger(__name__)

SourceFactory = Callable[[], ScreenSource]
FrameSink = Callable[[FrameMessage], None]


@dataclass(frozen=True, slots=True)
class VideoSettings:
    fps: int
    qp: int
    """Constant, because a rate-controlled picture stays blurred after scrolling (tests/bench/settling.py)."""
    preset: str
    max_unacknowledged: int
    """Frames on the way to the server. Newer pictures are dropped while this many are outstanding."""
    reopen_delay: float


class _Encoder:
    def __init__(self, size: Size, settings: VideoSettings) -> None:
        codec = av.CodecContext.create("libx264", "w")
        assert isinstance(codec, VideoCodecContext)
        codec.width, codec.height = size.width, size.height
        codec.pix_fmt = "yuv420p"
        codec.framerate = fractions.Fraction(settings.fps)
        codec.time_base = fractions.Fraction(1, settings.fps)
        codec.options = {
            "preset": settings.preset,
            "tune": "zerolatency",
            "qp": str(settings.qp),
            # The transport is reliable: key frames are needed only at the start and on request.
            "x264-params": "keyint=infinite",
        }
        self._codec = codec
        self._count = 0

    def encode(self, image: av.VideoFrame) -> tuple[BinaryKind, bytes]:
        image.pts = self._count
        image.time_base = self._codec.time_base
        image.pict_type = PictureType.I if self._count == 0 else PictureType.NONE
        self._count += 1
        packets = self._codec.encode(image)
        kind = BinaryKind.KEYFRAME if any(p.is_keyframe for p in packets) else BinaryKind.DELTA_FRAME
        return kind, b"".join(bytes(p) for p in packets)


def _same_picture(a: av.VideoFrame, b: av.VideoFrame) -> bool:
    return all(
        np.array_equal(np.frombuffer(memoryview(p), np.uint8), np.frombuffer(memoryview(q), np.uint8))
        for p, q in zip(a.planes, b.planes, strict=True)
    )


class VideoPipeline:
    """Streams only between `start` and `stop`, so nothing leaves the machine outside a request."""

    def __init__(
        self, open_source: SourceFactory, settings: VideoSettings, ledger: FrameLedger, sink: FrameSink
    ) -> None:
        self._open_source = open_source
        self._settings = settings
        self._ledger = ledger
        self._sink = sink
        self._changed = threading.Condition()
        self._limits: ImageLimits | None = None
        self._unacknowledged: set[int] = set()
        self._keyframe_needed = True
        self._closed = False
        self._sequence = 0
        self._generation = 0
        self._layout: tuple[Rect, Size] | None = None
        self._encoder: _Encoder | None = None
        self._previous: av.VideoFrame | None = None
        self._native: av.VideoFrame | None = None
        self._thread = threading.Thread(target=self._run, name="video", daemon=True)
        self._thread.start()

    # Any thread

    def start(self, limits: ImageLimits) -> None:
        with self._changed:
            self._limits = limits
            self._unacknowledged.clear()
            self._keyframe_needed = True
            self._changed.notify_all()

    def stop(self) -> None:
        with self._changed:
            self._limits = None
            self._native = None

    def acknowledge(self, sequence: int, needs_keyframe: bool) -> None:
        with self._changed:
            self._unacknowledged.discard(sequence)
            self._keyframe_needed |= needs_keyframe

    def close(self) -> None:
        with self._changed:
            self._closed = True
            self._limits = None
            self._changed.notify_all()
        self._thread.join(timeout=5)

    def inspect(self, frame: SentFrame, region: Rect) -> bytes:
        """PNG of a region given in `frame` pixels, cut from the newest picture at native resolution."""
        with self._changed:
            native = self._native
        if native is None:
            raise CaptureError("no picture has been captured yet")
        scale_x, scale_y = native.width / frame.size.width, native.height / frame.size.height
        left, top = int(region.left * scale_x), int(region.top * scale_y)
        right = max(left + 1, round((region.left + region.width) * scale_x))
        bottom = max(top + 1, round((region.top + region.height) * scale_y))
        pixels = native.to_ndarray()[top:bottom, left:right, 2::-1]
        buffer = io.BytesIO()
        Image.fromarray(np.ascontiguousarray(pixels)).save(buffer, "PNG", compress_level=1)
        return buffer.getvalue()

    # Video thread

    def _run(self) -> None:
        source: ScreenSource | None = None
        while True:
            with self._changed:
                if self._limits is None and not self._closed and source is not None:
                    source.close()
                    source = None
                self._changed.wait_for(lambda: self._closed or self._limits is not None)
                limits = self._limits
                if limits is None:
                    break
            try:
                source = source or self._open_source()
                captured = source.grab()
                self._process(captured, source.region, limits)
            except Exception as error:
                if isinstance(error, (CaptureError, av.FFmpegError)):
                    # Expected when the resolution changes or a secure desktop (UAC, lock screen) appears.
                    log.warning("screen capture interrupted: %s", error)
                else:
                    # This thread must survive: without it the model is blind until a restart.
                    log.exception("screen capture failed")
                self._encoder = None
                if source is not None:
                    source.close()
                    source = None
                time.sleep(self._settings.reopen_delay)
        if source is not None:
            source.close()

    def _process(self, captured: CapturedImage, region: Rect, limits: ImageLimits) -> None:
        with self._changed:
            if self._limits is None:
                return
            self._native = captured.image
            if len(self._unacknowledged) >= self._settings.max_unacknowledged:
                # Dropped without a comparison: it may differ, and a wait must not end on it.
                self._ledger.note_change(captured.captured_at_us)
                return
            keyframe = self._keyframe_needed
            self._keyframe_needed = False

        size = limits.fit(Size(captured.image.width, captured.image.height))
        if self._layout != (region, size):
            self._layout = (region, size)
            self._generation += 1
            keyframe = True
        # The server converts back with the same standard. Left open, it would depend on the capture method.
        picture = captured.image.reformat(
            size.width,
            size.height,
            "yuv420p",
            dst_colorspace=Colorspace.ITU709,
            dst_color_range=ColorRange.MPEG,
            interpolation="AREA",
        )

        if keyframe or self._encoder is None:
            self._encoder = _Encoder(size, self._settings)
            self._previous = None
        if self._previous is not None and _same_picture(picture, self._previous):
            kind, payload = BinaryKind.UNCHANGED, b""
        else:
            kind, payload = self._encoder.encode(picture)
            self._previous = picture
            self._ledger.note_change(captured.captured_at_us)

        self._sequence += 1
        message = FrameMessage(
            kind, self._sequence, captured.captured_at_us, size.width, size.height, payload
        )
        self._ledger.add(SentFrame(self._sequence, captured.captured_at_us, size, region, self._generation))
        with self._changed:
            if self._limits is None:
                self._keyframe_needed = True
                return
            self._unacknowledged.add(self._sequence)
        self._sink(message)
