"""Works everywhere `mss` does. Slower than the Windows path (see README.md)."""

from __future__ import annotations

import time

import av
import mss
import numpy as np

from openskydive.protocol.geometry import Rect

from ..clock import now_us
from .base import CapturedImage, CaptureError

_LAYOUT_CHECK_SECONDS = 1.0
"""mss reads the display layout once. Reading it again takes about 1.3 ms (README.md), so once a second
costs little and a resolution change is noticed before the model acts on many more frames."""


class PortableScreenSource:
    def __init__(self, fps: int, display: int) -> None:
        self._interval = 1 / fps
        self._next = time.perf_counter()
        self._display = display
        self._mss = mss.MSS()
        self._region = self._read_region(self._mss)
        self._checked = time.perf_counter()

    def _read_region(self, reader: mss.base.MSSBase) -> Rect:
        # Entry 0 is the whole desktop.
        monitors = reader.monitors[1:]
        if self._display >= len(monitors):
            raise CaptureError(f"display {self._display} does not exist")
        monitor = monitors[self._display]
        return Rect(monitor["left"], monitor["top"], monitor["width"], monitor["height"])

    @property
    def region(self) -> Rect:
        return self._region

    def grab(self) -> CapturedImage:
        delay = self._next - time.perf_counter()
        if delay > 0:
            time.sleep(delay)
        self._next = max(self._next + self._interval, time.perf_counter())
        self._check_layout()
        started = now_us()
        r = self._region
        try:
            shot = self._mss.grab({"left": r.left, "top": r.top, "width": r.width, "height": r.height})
        except mss.ScreenShotError as error:
            raise CaptureError(str(error)) from error
        pixels = np.frombuffer(shot.bgra, np.uint8).reshape(shot.height, shot.width, 4)
        return CapturedImage(av.VideoFrame.from_ndarray(pixels, "bgra"), started)

    def _check_layout(self) -> None:
        if time.perf_counter() - self._checked < _LAYOUT_CHECK_SECONDS:
            return
        self._checked = time.perf_counter()
        with mss.MSS() as fresh:
            region = self._read_region(fresh)
        if region != self._region:
            # Reopening sends the new geometry with a key frame, and the old frames stop counting.
            raise CaptureError(f"the display changed from {self._region} to {region}")

    def close(self) -> None:
        self._mss.close()
