"""Sizes and coordinates. Every pixel position on the wire is in the space of one specific frame."""

from __future__ import annotations

import math
from dataclasses import dataclass

from pydantic import Field

from .wire import wire


@dataclass(frozen=True, slots=True)
class Size:
    width: int
    height: int

    def __str__(self) -> str:
        return f"{self.width}x{self.height}"


@dataclass(frozen=True, slots=True)
class Rect:
    left: int
    top: int
    width: int
    height: int

    @property
    def size(self) -> Size:
        return Size(self.width, self.height)

    def contains(self, x: int, y: int) -> bool:
        return self.left <= x < self.left + self.width and self.top <= y < self.top + self.height


@wire
class ImageLimits:
    """Largest image the model takes without resizing it. The server announces it to the client."""

    max_edge: int = Field(gt=0)
    max_tokens: int = Field(gt=0)
    patch: int = Field(gt=0)

    def tokens(self, size: Size) -> int:
        return math.ceil(size.width / self.patch) * math.ceil(size.height / self.patch)

    def accepts(self, size: Size) -> bool:
        padded_edge = math.ceil(max(size.width, size.height) / self.patch) * self.patch
        return padded_edge <= self.max_edge and self.tokens(size) <= self.max_tokens

    def within(self, screen: Size) -> ImageLimits:
        """These limits, lowered to what a picture of `screen` would need: a cap on screenshot size."""
        edge = math.ceil(max(screen.width, screen.height) / self.patch) * self.patch
        return ImageLimits(
            max_edge=min(self.max_edge, edge),
            max_tokens=min(self.max_tokens, self.tokens(screen)),
            patch=self.patch,
        )

    def fit(self, source: Size) -> Size:
        """Largest size with even sides (H.264 4:2:0 needs them) and the source's shape that is accepted."""

        def scaled(width: int) -> Size:
            return Size(width, max(2, round(source.height * width / source.width / 2) * 2))

        low, high = 1, source.width // 2
        while low < high:
            middle = (low + high + 1) // 2
            if self.accepts(scaled(middle * 2)):
                low = middle
            else:
                high = middle - 1
        return scaled(low * 2)
