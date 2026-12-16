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
from openskydive.protocol.commands import (
    ButtonDown,
    Command,
    CommandStatus,
    PressKey,
    ReadCursor,
    ReasonCode,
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
