"""The server's side of the desktop, with no client behind it."""

from __future__ import annotations

import asyncio
import threading

from openskydive.protocol.commands import CommandStatus, PressKey, ReasonCode, Wait
from openskydive.protocol.geometry import ImageLimits
from openskydive.protocol.video import BinaryKind, FrameMessage
from openskydive.server.model.base import Step
from openskydive.server.remote import RemoteDesktop
from openskydive.server.screen import Screen

LIMITS = ImageLimits(max_edge=2576, max_tokens=4784, patch=28)


async def test_a_client_that_never_answers_does_not_hold_the_turn() -> None:
    desktop = RemoteDesktop(LIMITS, reconnect_seconds=1, frame_seconds=1, answer_seconds=0.1)
    sent: asyncio.Queue[str] = asyncio.Queue()
    desktop.attach(sent)  # type: ignore[arg-type]
    started = asyncio.get_running_loop().time()
    results = await desktop.run([Step(PressKey(chord="x")), Step(Wait(duration_ms=200))], 1, 1)
    elapsed = asyncio.get_running_loop().time() - started
    assert [(r.status, r.reason) for r in results] == [(CommandStatus.FAILED, ReasonCode.NO_ANSWER)] * 2
    # The time the steps ask for, plus the allowance for each.
    assert 0.35 < elapsed < 1


async def test_a_frame_of_a_replaced_connection_is_dropped() -> None:
    screen = Screen()
    entered, release = threading.Event(), threading.Event()

    def slow_decode(message: FrameMessage) -> None:
        entered.set()
        release.wait(5)

    screen._decode = slow_decode  # type: ignore[method-assign]
    old = asyncio.ensure_future(screen.feed(FrameMessage(BinaryKind.KEYFRAME, 1, 0, 64, 64, b"x")))
    await asyncio.to_thread(entered.wait, 5)
    screen.reset()  # the client came back on a new connection
    release.set()
    assert await old is None
