from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import av

from openskydive.protocol.geometry import Rect


class CaptureError(RuntimeError):
    """The screen cannot be read right now; reopening the source may help."""


@dataclass(frozen=True, slots=True)
class CapturedImage:
    image: av.VideoFrame
    captured_at_us: int
    """Taken before the grab started, so anything earlier is certainly in the picture."""


class ScreenSource(Protocol):
    """Used from one thread only, the one that opened it."""

    @property
    def region(self) -> Rect:
        """Where the display sits in desktop coordinates, the space mouse input uses."""
        ...

    def grab(self) -> CapturedImage:
        """Return the next picture, at most `fps` times a second."""
        ...

    def close(self) -> None: ...
