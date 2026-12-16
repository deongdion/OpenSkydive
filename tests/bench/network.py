"""What a slow connection does to the picture. A local proxy limits the upload rate and adds delay."""

from __future__ import annotations

import asyncio
import os
import sys
import tempfile
import time
from functools import partial
from pathlib import Path

from aiohttp import web
from system import Probe, ScrollingScreen

sys.path.insert(0, str(Path(__file__).parents[1]))
from harness import FakeInput, RecordingView, ScriptedModel

from openskydive.client.activity import UserActivity
from openskydive.client.clock import now_us
from openskydive.client.config import parse_settings
from openskydive.client.connection import ClientSession, ConnectionSettings
from openskydive.protocol.video import FrameMessage
from openskydive.server.app import Service, ServiceSettings
from openskydive.server.remote import RemoteDesktop
from openskydive.server.store import Store

CHUNK = 16 * 1024
TIMER_TICK = 0.016


async def pump(
    reader: asyncio.StreamReader, writer: asyncio.StreamWriter, bytes_per_second: float, delay: float
) -> None:
    loop = asyncio.get_running_loop()
    free = loop.time()
    while data := await reader.read(CHUNK):
        free = max(free, loop.time()) + len(data) / bytes_per_second
        loop.call_at(free + delay, writer.write, data)
        # Read only as fast as the line is, so that the sender feels it. Short sleeps are inexact on
        # Windows, so allow one timer tick of data to queue up.
        if free - loop.time() > TIMER_TICK:
            await asyncio.sleep(free - loop.time() - TIMER_TICK)
    await asyncio.sleep(delay)
    writer.close()


async def run(megabits: float, delay_ms: float) -> None:
    probe, delays = Probe(), []
    original = RemoteDesktop.received_frame

    async def received(self: RemoteDesktop, message: FrameMessage) -> None:
        await original(self, message)
        delays.append((now_us() - message.captured_at_us) / 1e3)

    RemoteDesktop.received_frame = received  # type: ignore[method-assign]
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        store = Store(Path(folder) / "record.sqlite3")
        model = ScriptedModel([probe.step] * 100_000)
        settings = ServiceSettings(
            "t", 1, 30, 30, answer_seconds=30, start_seconds=10, heartbeat=10, step_limit=100_000
        )
        runner = web.AppRunner(Service(settings, model, None, store).application(), shutdown_timeout=1)
        await runner.setup()
        await web.TCPSite(runner, "127.0.0.1", 0).start()
        port = runner.addresses[0][1]

        async def relay(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
            far_reader, far_writer = await asyncio.open_connection("127.0.0.1", port)
            rate, delay = megabits * 1e6 / 8, delay_ms / 2e3
            await asyncio.gather(
                pump(reader, far_writer, rate, delay),
                pump(far_reader, writer, 100e6, delay),
                return_exceptions=True,
            )

        proxy = await asyncio.start_server(relay, "127.0.0.1", 0, limit=CHUNK)
        url = f"http://127.0.0.1:{proxy.sockets[0].getsockname()[1]}/v1/session"
        defaults, view = parse_settings([]), RecordingView()
        client = ClientSession(
            connection=ConnectionSettings(url, "t", 10, 1, 1),
            video=defaults.video,
            inputs=defaults.inputs,
            ledger_capacity=10_000,
            open_source=partial(ScrollingScreen, 1920, 1080, 15),
            backend=FakeInput(),
            activity=UserActivity(),
            view=view,
        )
        running = asyncio.create_task(client.run())
        started = time.perf_counter()
        client.request("measure")
        try:
            async with asyncio.timeout(40):
                await view.outcomes.get()
        except TimeoutError:
            pass
        wall = time.perf_counter() - started
        running.cancel()
        await asyncio.gather(running, return_exceptions=True)
        proxy.close()
        await runner.cleanup()
        store.close()
    RemoteDesktop.received_frame = original  # type: ignore[method-assign]

    def middle(values: list[float]) -> str:
        ordered = sorted(values) or [float("nan")]
        return f"{ordered[len(ordered) // 2]:6.0f} / {ordered[int(len(ordered) * 0.95)]:6.0f} ms"

    print(
        f"{megabits:4.0f} Mbit/s, {delay_ms:3.0f} ms round trip: {len(delays) / wall:4.1f} pictures/s, "
        f"picture {middle(delays)}, screenshot {middle(probe.screenshots)} (median / p95)"
    )


async def main() -> None:
    print("1920x1080 scrolling text, 15 fps wanted")
    for megabits, delay_ms in ((1000, 0), (50, 20), (20, 40), (10, 40), (5, 80)):
        await run(megabits, delay_ms)


if __name__ == "__main__":
    os.environ.setdefault("OPENSKYDIVE_TOKEN", "unused")
    asyncio.run(main())
