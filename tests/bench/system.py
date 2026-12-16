"""Latency of the real client and server on one machine, without a model and without touching the input.

Picture: from the start of the capture to decoded on the server.
Screenshot: from the model asking to a PNG of a picture taken after it asked.
Command: round trip of one command that does nothing (`Wait` of 0 ms).
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
import tempfile
import time
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path

from aiohttp import web
from pages import scrolling_pages

sys.path.insert(0, str(Path(__file__).parents[1]))
from harness import FakeInput, RecordingView, ScriptedModel, says

from openskydive.client.activity import UserActivity
from openskydive.client.capture import CapturedImage, open_screen
from openskydive.client.clock import now_us
from openskydive.client.config import parse_settings
from openskydive.client.connection import ClientSession, ConnectionSettings
from openskydive.client.video import VideoSettings
from openskydive.protocol.commands import Wait
from openskydive.protocol.geometry import Rect
from openskydive.protocol.video import FrameMessage
from openskydive.server.app import Service, ServiceSettings
from openskydive.server.model.base import ActionResult, Perform, Reply, Step, StopKind, TakeScreenshot, Usage
from openskydive.server.remote import RemoteDesktop
from openskydive.server.store import Store

SECONDS = 8
ROUNDS = 30


class ScrollingScreen:
    def __init__(self, width: int, height: int, fps: int) -> None:
        self.region = Rect(0, 0, width, height)
        self._pages = scrolling_pages(width, height, 45, "bgra")
        self._interval = 1 / fps
        self._next = time.perf_counter()
        self._index = 0

    def grab(self) -> CapturedImage:
        time.sleep(max(0.0, self._next - time.perf_counter()))
        self._next = max(self._next + self._interval, time.perf_counter())
        self._index += 1
        return CapturedImage(self._pages[self._index % len(self._pages)], now_us())

    def close(self) -> None:
        pass


@dataclass
class Probe:
    """Alternates screenshots and idle commands, and notes how long each took."""

    screenshots: list[float] = field(default_factory=list)
    commands: list[float] = field(default_factory=list)
    _asked: float = 0.0
    _until: float = 0.0

    def step(self, results: list[ActionResult]) -> Reply:
        now = time.perf_counter()
        if self._asked and results:
            (self.screenshots if results[0].png else self.commands).append((now - self._asked) * 1e3)
        self._until = self._until or now + SECONDS
        if now > self._until and len(self.commands) >= ROUNDS:
            return says("done")
        self._asked = now
        looked = bool(results and results[0].png)
        action = Perform("c", Step(Wait(duration_ms=0))) if looked else TakeScreenshot("s")
        return Reply(StopKind.ACTIONS, "", (action,), Usage())


def report(name: str, values: list[float]) -> None:
    ordered = sorted(values)
    median, p95 = ordered[len(ordered) // 2], ordered[int(len(ordered) * 0.95)]
    print(f"  {name:11} median {median:6.1f} ms   p95 {p95:6.1f} ms   n={len(ordered)}")


async def run(width: int, height: int, fps: int, real: bool) -> None:
    probe, delays = Probe(), []
    original = RemoteDesktop.received_frame

    async def received(self: RemoteDesktop, message: FrameMessage) -> None:
        await original(self, message)
        delays.append((now_us() - message.captured_at_us) / 1e3)

    RemoteDesktop.received_frame = received  # type: ignore[method-assign]
    model = ScriptedModel([probe.step] * 100_000)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        store = Store(Path(folder) / "record.sqlite3")
        limits = ServiceSettings(
            "t", 1, 5, 5, answer_seconds=30, start_seconds=5, heartbeat=10, step_limit=100_000
        )
        runner = web.AppRunner(Service(limits, model, None, store).application(), shutdown_timeout=1)
        await runner.setup()
        await web.TCPSite(runner, "127.0.0.1", 0).start()
        url = f"http://127.0.0.1:{runner.addresses[0][1]}/v1/session"
        view = RecordingView()
        defaults = parse_settings([])
        client = ClientSession(
            connection=ConnectionSettings(url, "t", heartbeat=10, retry_base=1, retry_max=1),
            video=VideoSettings(fps, defaults.video.qp, defaults.video.preset, 2, 0.5),
            inputs=defaults.inputs,
            ledger_capacity=10_000,
            open_source=partial(open_screen, fps, 0)
            if real
            else partial(ScrollingScreen, width, height, fps),
            backend=FakeInput(),
            activity=UserActivity(),
            view=view,
        )
        running = asyncio.create_task(client.run())
        client.request("measure")
        cpu, wall = time.process_time(), time.perf_counter()
        await view.outcomes.get()
        cpu, wall = time.process_time() - cpu, time.perf_counter() - wall
        running.cancel()
        await asyncio.gather(running, return_exceptions=True)
        await runner.cleanup()
        store.close()
    RemoteDesktop.received_frame = original  # type: ignore[method-assign]
    print(f"{'real screen' if real else f'{width}x{height} scrolling text'}, {fps} fps")
    rate = len(delays) / wall
    print(f"  arrived     {rate:.1f} pictures/s, CPU {cpu / wall:.0%} of one core (client + server)")
    report("picture", delays)
    report("screenshot", probe.screenshots)
    report("command", probe.commands)


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--real", action="store_true", help="capture this screen; nothing is saved or sent away"
    )
    options = parser.parse_args()
    if options.real:
        await run(0, 0, 15, real=True)
        return
    for width, height in ((1920, 1080), (2560, 1440)):
        for fps in (15, 30):
            await run(width, height, fps, real=False)


if __name__ == "__main__":
    os.environ.setdefault("OPENSKYDIVE_TOKEN", "unused")
    asyncio.run(main())
