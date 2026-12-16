"""Synthetic screen content: a page of text that scrolls. Nothing of the real screen is used."""

from __future__ import annotations

import random

import av
import numpy as np
from PIL import Image, ImageDraw, ImageFont

STEP = 24


def scrolling_pages(
    width: int, height: int, count: int, pixel_format: str = "yuv420p"
) -> list[av.VideoFrame]:
    generator = random.Random(0)
    tall = Image.new("RGB", (width, height + STEP * count), "white")
    draw = ImageDraw.Draw(tall)
    font = ImageFont.load_default(16)
    for y in range(0, tall.height, 22):
        words = (
            "".join(generator.choices("abcdefghijklmnopqrstuvwxyz", k=generator.randint(2, 9)))
            for _ in range(60)
        )
        draw.text((8, y), " ".join(words), fill=generator.choice(("black", "#1a4fa0", "#8a1f1f")), font=font)
    pixels = np.asarray(tall)
    return [
        av.VideoFrame.from_ndarray(
            np.ascontiguousarray(pixels[i * STEP : i * STEP + height]), "rgb24"
        ).reformat(format=pixel_format)
        for i in range(count)
    ]
