"""What the client remembers about the frames it sent, to judge commands that were based on them."""

from __future__ import annotations

import threading
from collections import OrderedDict
from dataclasses import dataclass

from openskydive.protocol.commands import Point
from openskydive.protocol.geometry import Rect, Size


@dataclass(frozen=True, slots=True)
class SentFrame:
    sequence: int
    captured_at_us: int
    size: Size
    region: Rect
    generation: int
    """Changes whenever the display's position or size, or the size being sent, changes."""

    def contains(self, point: Point) -> bool:
        return point.x < self.size.width and point.y < self.size.height

    def to_desktop(self, point: Point) -> tuple[int, int]:
        """Centre of the frame pixel, in desktop coordinates."""
        x = self.region.left + int((point.x + 0.5) * self.region.width / self.size.width)
        y = self.region.top + int((point.y + 0.5) * self.region.height / self.size.height)
        return x, y

    def from_desktop(self, x: int, y: int) -> Point | None:
        if not self.region.contains(x, y):
            return None
        return Point(
            x=(x - self.region.left) * self.size.width // self.region.width,
            y=(y - self.region.top) * self.size.height // self.region.height,
        )


class FrameLedger:
    def __init__(self, capacity: int) -> None:
        self._capacity = capacity
        self._frames: OrderedDict[int, SentFrame] = OrderedDict()
        self._last_change_us = -1
        self._lock = threading.Lock()

    def note_change(self, captured_at_us: int) -> None:
        """The picture captured then differed from the one before, or may have: it was not compared."""
        with self._lock:
            self._last_change_us = max(self._last_change_us, captured_at_us)

    def last_change_us(self) -> int:
        """When the screen was last seen to change; -1 if never."""
        with self._lock:
            return self._last_change_us

    def add(self, frame: SentFrame) -> None:
        with self._lock:
            self._frames[frame.sequence] = frame
            if len(self._frames) > self._capacity:
                self._frames.popitem(last=False)

    def find(self, sequence: int) -> SentFrame | None:
        """The frame, unless it is unknown or the display has changed since."""
        with self._lock:
            frame = self._frames.get(sequence)
            if frame is None or frame.generation != next(reversed(self._frames.values())).generation:
                return None
            return frame
