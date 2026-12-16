"""Encoding time, size and quality of a scrolling text page, for the settings the client uses."""

from __future__ import annotations

import fractions
import math
import statistics
import time
from dataclasses import dataclass

import av
import numpy as np
from pages import scrolling_pages

FPS, FRAMES = 30, 45


@dataclass(frozen=True, slots=True)
class Case:
    width: int
    height: int
    preset: str


CASES = (
    Case(2560, 1440, "veryfast"),
    Case(2560, 1440, "ultrafast"),
    Case(1920, 1080, "veryfast"),
    Case(1056, 594, "veryfast"),
)


def _luma(image: av.VideoFrame) -> np.ndarray:
    return image.reformat(format="yuv420p").to_ndarray()[: image.height].astype(np.float32)


def luma_psnr(a: av.VideoFrame, b: av.VideoFrame) -> float:
    error = float(np.mean((_luma(a) - _luma(b)) ** 2))
    return 99.0 if error == 0 else 10 * math.log10(255**2 / error)


def run(case: Case) -> None:
    pages = scrolling_pages(case.width, case.height, FRAMES)
    encoder = av.CodecContext.create("libx264", "w")
    encoder.width, encoder.height, encoder.pix_fmt = case.width, case.height, "yuv420p"
    encoder.framerate, encoder.time_base = fractions.Fraction(FPS), fractions.Fraction(1, FPS)
    encoder.options = {
        "preset": case.preset, "tune": "zerolatency", "qp": "23", "x264-params": "keyint=infinite",
    }  # fmt: skip
    decoder = av.CodecContext.create("h264", "r")
    decoder.thread_type = "SLICE"
    times, sizes, quality = [], [], []
    for index, page in enumerate(pages):
        page.pts = index
        started = time.perf_counter()
        data = b"".join(bytes(p) for p in encoder.encode(page))
        times.append((time.perf_counter() - started) * 1e3)
        sizes.append(len(data))
        (decoded,) = decoder.decode(av.Packet(data))
        quality.append(luma_psnr(page, decoded))
    megabits = sum(sizes) * 8 / (len(sizes) / FPS) / 1e6
    print(
        f"{case.width}x{case.height} {case.preset:9} {statistics.median(times):5.1f} ms/frame  "
        f"{megabits:5.2f} Mbit/s  PSNR-Y {statistics.mean(quality):.1f} dB"
    )


if __name__ == "__main__":
    for case in CASES:
        run(case)
