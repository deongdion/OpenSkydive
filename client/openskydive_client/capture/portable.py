"""Works everywhere `mss` does. Slower than the Windows path (see bench/README.md)."""

from __future__ import annotations

import time

import av
import mss
import numpy as np

from openskydive_protocol.geometry import Rect

from ..clock import now_us
from .base import CapturedImage, CaptureError


class PortableScreenSource:
    def __init__(self, fps: int, display: int) -> None:
        self._interval = 1 / fps
        self._next = time.perf_counter()
        self._display = display
        self._mss = mss.MSS()
        self._region = self._read_region()

    def _read_region(self) -> Rect:
        # Entry 0 is the whole desktop.
        monitors = self._mss.monitors[1:]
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
        started = now_us()
        r = self._region
        try:
            shot = self._mss.grab({"left": r.left, "top": r.top, "width": r.width, "height": r.height})
        except mss.ScreenShotError as error:
            raise CaptureError(str(error)) from error
        pixels = np.frombuffer(shot.bgra, np.uint8).reshape(shot.height, shot.width, 4)
        return CapturedImage(av.VideoFrame.from_ndarray(pixels, "bgra"), started)

    def close(self) -> None:
        self._mss.close()
