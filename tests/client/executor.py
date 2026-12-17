"""The command executor on its own, with a fake keyboard and mouse and no server."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator

import pytest
from harness import FakeInput

from openskydive.client.activity import UserActivity
from openskydive.client.clock import now_us
from openskydive.client.executor import CommandExecutor, InputSettings
from openskydive.client.frames import FrameLedger, SentFrame
from openskydive.client.overlay import Drawing
from openskydive.protocol.commands import (
    Annotate,
    ButtonDown,
    Command,
    CommandStatus,
    Point,
    PressKey,
    ReadCursor,
    ReasonCode,
    Shape,
    Wait,
)
from openskydive.protocol.geometry import Rect, Size
from openskydive.protocol.messages import CommandBegin, CommandReady, CommandResult

SETTINGS = InputSettings(pointer_speed=20_000, pointer_interval=0.002, press_seconds=0.002, text_chunk=4)


class Rig:
    def __init__(self, backend: FakeInput) -> None:
        self.backend = backend
        self.ledger = FrameLedger(10)
        self.ledger.add(SentFrame(1, now_us(), Size(100, 100), Rect(0, 0, 100, 100), 0))
        self.results: asyncio.Queue[CommandResult] = asyncio.Queue()
        self.executor = CommandExecutor(
            backend,
            UserActivity(),
            self.ledger,
            SETTINGS,
            inspect=lambda frame, region: b"",
            send_result=self.results.put_nowait,
            send_inspection=lambda command_id, png: None,
        )
        self.executor.set_revision(1)
        self._count = 0

    def begin(self, command: Command, ready: bool = True) -> str:
        self._count += 1
        command_id = f"c{self._count}"
        self.executor.begin(
            CommandBegin(
                command_id=command_id, batch_id=command_id, revision=1, seen_frame=1, command=command
            )
        )
        if ready:
            self.executor.ready(CommandReady(command_id=command_id))
        return command_id

    async def result(self) -> CommandResult:
        return await asyncio.wait_for(self.results.get(), 3)


@pytest.fixture
async def rig() -> AsyncIterator[Rig]:
    made = Rig(FakeInput())
    yield made
    await made.executor.close()


class BrokenCursor(FakeInput):
    def cursor(self) -> tuple[int, int]:
        raise OSError("access denied (secure desktop)")


async def test_an_unexpected_error_fails_one_command_not_the_executor() -> None:
    rig = Rig(BrokenCursor())
    try:
        rig.begin(ReadCursor())
        assert (await rig.result()).status is CommandStatus.FAILED
        rig.begin(Wait(duration_ms=1))
        assert (await rig.result()).status is CommandStatus.SUCCEEDED
    finally:
        await rig.executor.close()


async def test_stop_frees_a_command_whose_ready_never_came(rig: Rig) -> None:
    rig.begin(ButtonDown())
    assert (await rig.result()).status is CommandStatus.SUCCEEDED
    rig.begin(PressKey(chord="x"), ready=False)
    await asyncio.sleep(0.05)
    rig.executor.stop()
    stopped = await rig.result()
    assert stopped.reason is ReasonCode.STOPPED
    assert rig.backend.events[-1][0] == "up", "the held button must be released"
    rig.begin(Wait(duration_ms=1))
    assert (await rig.result()).status is CommandStatus.SUCCEEDED


async def test_release_lets_go_of_a_held_button(rig: Rig) -> None:
    rig.begin(ButtonDown())
    await rig.result()
    rig.executor.release()
    assert rig.backend.events[-1][0] == "up"


class RecordingOverlay:
    def __init__(self) -> None:
        self.drawings: list[Drawing] = []
        self.clears = 0

    def draw(self, drawing: Drawing) -> None:
        self.drawings.append(drawing)

    def clear(self) -> None:
        self.clears += 1


async def test_a_drawing_goes_to_the_overlay_in_desktop_pixels() -> None:
    rig = Rig(FakeInput())
    frame = SentFrame(2, now_us(), Size(100, 50), Rect(1000, 200, 200, 100), 0)
    rig.ledger.add(frame)
    overlay = rig.executor.overlay = RecordingOverlay()
    try:
        command_id = "c9"
        box = Annotate(shape=Shape.BOX, start=Point(x=10, y=10), end=Point(x=50, y=40))
        rig.executor.begin(
            CommandBegin(command_id=command_id, batch_id=command_id, revision=1, seen_frame=2, command=box)
        )
        rig.executor.ready(CommandReady(command_id=command_id))
        assert (await rig.result()).status is CommandStatus.SUCCEEDED
        [drawing] = overlay.drawings
        # The screenshot is half the display's size, and the display starts at (1000, 200).
        assert drawing.start == frame.to_desktop(Point(x=10, y=10))
        assert drawing.end == frame.to_desktop(Point(x=50, y=40))
        assert 1020 <= drawing.start[0] <= 1022 and 1100 <= drawing.end[0] <= 1102
        rig.executor.stop()
        assert overlay.clears == 1
    finally:
        await rig.executor.close()


async def test_drawing_without_an_overlay_fails(rig: Rig) -> None:
    rig.begin(Annotate(shape=Shape.LABEL, start=Point(x=1, y=1), text="here"))
    result = await rig.result()
    assert (result.status, result.reason) == (CommandStatus.FAILED, ReasonCode.EXECUTION_FAILED)


async def test_a_drawing_outside_the_screenshot_is_refused(rig: Rig) -> None:
    rig.executor.overlay = RecordingOverlay()
    rig.begin(Annotate(shape=Shape.ARROW, start=Point(x=1, y=1), end=Point(x=500, y=1)))
    assert (await rig.result()).reason is ReasonCode.OUT_OF_BOUNDS


async def _timed_wait(settle: float, change_after: float | None) -> float:
    """Seconds a 2-second wait took after a key press, the screen changing `change_after` in or never."""
    rig = Rig(FakeInput())
    rig.executor._settings = InputSettings(
        pointer_speed=20_000, pointer_interval=0.002, press_seconds=0.002, text_chunk=4, settle_seconds=settle
    )
    try:
        rig.begin(PressKey(chord="x"))
        await rig.result()
        if change_after is not None:
            loop = asyncio.get_running_loop()
            loop.call_later(change_after, lambda: rig.ledger.note_change(now_us()))
        started = asyncio.get_running_loop().time()
        rig.begin(Wait(duration_ms=2_000))
        assert (await rig.result()).status is CommandStatus.SUCCEEDED
        return asyncio.get_running_loop().time() - started
    finally:
        await rig.executor.close()


async def test_a_wait_ends_once_the_screen_has_changed_and_settled() -> None:
    assert await _timed_wait(settle=0.2, change_after=0.1) < 0.6


async def test_a_wait_on_an_unchanged_screen_runs_its_full_time() -> None:
    # Nothing changed since the key: the application may still be working on it.
    assert await _timed_wait(settle=0.2, change_after=None) >= 1.95


async def test_without_settling_a_wait_runs_its_full_time() -> None:
    assert await _timed_wait(settle=0, change_after=0.1) >= 1.95
