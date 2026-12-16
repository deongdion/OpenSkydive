"""How sharp the picture is after scrolling stops, when the same picture is encoded again."""

from __future__ import annotations

import fractions
import time
from dataclasses import dataclass

import av
from encoding import luma_psnr
from pages import scrolling_pages

FPS, MOVING, STILL = 30, 30, 6


@dataclass(frozen=True, slots=True)
class Case:
    name: str
    options: tuple[tuple[str, str], ...]
    intra_refresh: bool = False
    """Encode the first still picture as a key frame."""


CASES = (
    Case("crf 23", (("crf", "23"),)),
    Case("crf 23, key frame when still", (("crf", "23"),), intra_refresh=True),
    Case("crf 23, qcomp 1", (("crf", "23"), ("qcomp", "1"))),
    Case("crf 18", (("crf", "18"),)),
    Case("constant qp 23", (("qp", "23"),)),
)


def run(case: Case, width: int, height: int) -> None:
    pages = scrolling_pages(width, height, MOVING)
    codec = av.CodecContext.create("libx264", "w")
    codec.width, codec.height, codec.pix_fmt = width, height, "yuv420p"
    codec.framerate, codec.time_base = fractions.Fraction(FPS), fractions.Fraction(1, FPS)
    codec.options = {
        "preset": "veryfast",
        "tune": "zerolatency",
        "x264-params": "keyint=infinite",
        **dict(case.options),
    }
    decoder = av.CodecContext.create("h264", "r")
    decoder.thread_type = "SLICE"
    moving: list[tuple[float, float, float]] = []
    still: list[tuple[float, float, float]] = []
    for index in range(MOVING + STILL):
        page = pages[min(index, MOVING - 1)]
        page.pts = index
        page.pict_type = 1 if case.intra_refresh and index == MOVING else 0
        started = time.perf_counter()
        data = b"".join(bytes(p) for p in codec.encode(page))
        spent = (time.perf_counter() - started) * 1e3
        (decoded,) = decoder.decode(av.Packet(data))
        row = (luma_psnr(page, decoded), len(data) / 1e3, spent)
        (moving if index < MOVING else still).append(row)
    last = moving[-1]
    total = sum(r[1] for r in moving) * 8 / (MOVING / FPS) / 1e3
    steps = "  ".join(f"{q:.0f}dB/{kb:.0f}kB/{ms:.0f}ms" for q, kb, ms in still)
    print(f"{case.name:30} scrolling {last[0]:.0f}dB {total:.0f}Mbit/s {last[2]:.0f}ms | still {steps}")


if __name__ == "__main__":
    for width, height in ((1920, 1080), (2560, 1440)):
        print(f"{width}x{height}")
        for case in CASES:
            run(case, width, height)
