"""The client's desktop as the agent uses it, across reconnects."""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import Iterator

from openskydive.protocol.commands import Command, CommandStatus, HoldKey, Inspect, ReasonCode, TypeText, Wait
from openskydive.protocol.geometry import ImageLimits
from openskydive.protocol.messages import (
    MAX_DELTA_CHARS,
    MAX_MESSAGE_BYTES,
    CommandBegin,
    CommandDelta,
    CommandReady,
    CommandResult,
    ErrorCode,
    FrameAck,
    ServerMessage,
    encode_server,
)
from openskydive.protocol.video import FrameMessage, InspectionMessage

from .model.base import Screenshot, Step
from .screen import Screen

Outbox = asyncio.Queue[str]


class DesktopError(RuntimeError):
    def __init__(self, code: ErrorCode, message: str) -> None:
        super().__init__(message)
        self.code = code


def _new_id() -> str:
    return uuid.uuid4().hex


def _pieces(text: str) -> Iterator[str]:
    for start in range(0, len(text), MAX_DELTA_CHARS):
        yield text[start : start + MAX_DELTA_CHARS]


def _asked_seconds(command: Command) -> float:
    match command:
        case Wait(duration_ms=ms) | HoldKey(duration_ms=ms):
            return ms / 1_000
        case _:
            return 0.0


class RemoteDesktop:
    def __init__(
        self, image_limits: ImageLimits, reconnect_seconds: float, frame_seconds: float, answer_seconds: float
    ) -> None:
        self.image_limits = image_limits
        self._reconnect_seconds = reconnect_seconds
        self._frame_seconds = frame_seconds
        self._answer_seconds = answer_seconds
        self._screen = Screen()
        self._outbox: Outbox | None = None
        self._connected = asyncio.Event()
        self._results: dict[str, asyncio.Future[CommandResult]] = {}
        self._inspections: dict[str, bytes] = {}

    # Connection

    @property
    def connected(self) -> bool:
        return self._outbox is not None

    def attach(self, outbox: Outbox) -> None:
        self._screen.reset()
        self._outbox = outbox
        self._connected.set()

    def detach(self) -> None:
        """Nobody can know how far the commands under way got."""
        self._outbox = None
        self._connected.clear()
        detail = "the connection dropped; the action may or may not have happened"
        self._fail_pending(self._results, ReasonCode.CONNECTION_LOST, detail)

    @staticmethod
    def _fail_pending(
        futures: dict[str, asyncio.Future[CommandResult]], reason: ReasonCode, detail: str
    ) -> None:
        for command_id, future in futures.items():
            if not future.done():
                future.set_result(
                    CommandResult(
                        command_id=command_id,
                        status=CommandStatus.FAILED,
                        reason=reason,
                        detail=detail,
                        finished_at_us=0,
                    )
                )

    async def _answers(self, futures: dict[str, asyncio.Future[CommandResult]], seconds: float) -> None:
        """Wait for the results. A client that stays connected but never answers must not hold the turn."""
        _, late = await asyncio.wait(futures.values(), timeout=seconds)
        if late:
            missing = {command_id: f for command_id, f in futures.items() if f in late}
            detail = "the client did not report a result; the action may or may not have happened"
            self._fail_pending(missing, ReasonCode.NO_ANSWER, detail)

    def send(self, message: ServerMessage) -> None:
        """Messages to a client that is away are dropped; the turn goes on when it returns."""
        if self._outbox is not None:
            data = encode_server(message)
            assert len(data.encode()) <= MAX_MESSAGE_BYTES
            self._outbox.put_nowait(data)

    async def received_frame(self, message: FrameMessage) -> None:
        usable = await self._screen.feed(message)
        if usable is not None:
            self.send(FrameAck(sequence=message.sequence, needs_keyframe=not usable))

    def received_result(self, result: CommandResult) -> None:
        future = self._results.get(result.command_id)
        if future is not None and not future.done():
            future.set_result(result)

    def received_inspection(self, message: InspectionMessage) -> None:
        if message.command_id in self._results:
            self._inspections[message.command_id] = message.png

    # Agent

    async def _wait_connected(self) -> None:
        try:
            async with asyncio.timeout(self._reconnect_seconds):
                await self._connected.wait()
        except TimeoutError as error:
            raise DesktopError(ErrorCode.NO_SCREEN, "the client did not reconnect") from error

    async def screenshot(self, after_us: int = 0) -> Screenshot:
        await self._wait_connected()
        try:
            return await self._screen.screenshot(after_us, self._frame_seconds)
        except TimeoutError as error:
            if not self.connected:
                return await self.screenshot(after_us)
            raise DesktopError(ErrorCode.NO_SCREEN, "the client sent no picture of the screen") from error

    async def run(self, steps: list[Step], seen_frame: int, revision: int) -> list[CommandResult]:
        """Run the steps in order. After one that does not succeed, the client skips the rest."""
        await self._wait_connected()
        batch_id = _new_id()
        futures: dict[str, asyncio.Future[CommandResult]] = {}
        for step in steps:
            command_id = _new_id()
            futures[command_id] = self._results[command_id] = asyncio.get_running_loop().create_future()
            self._send_step(command_id, batch_id, seen_frame, revision, step)
        asked = sum(_asked_seconds(step.command) for step in steps)
        try:
            await self._answers(futures, asked + self._answer_seconds * len(steps))
            return [future.result() for future in futures.values()]
        finally:
            for command_id in futures:
                del self._results[command_id]

    def _send_step(self, command_id: str, batch_id: str, seen_frame: int, revision: int, step: Step) -> None:
        self.send(
            CommandBegin(
                command_id=command_id,
                batch_id=batch_id,
                revision=revision,
                seen_frame=seen_frame,
                command=step.command,
            )
        )
        if isinstance(step.command, TypeText):
            for piece in _pieces(step.text):
                self.send(CommandDelta(command_id=command_id, text=piece))
        self.send(CommandReady(command_id=command_id))

    async def inspect(
        self, command: Inspect, seen_frame: int, revision: int
    ) -> tuple[CommandResult, bytes | None]:
        await self._wait_connected()
        command_id = _new_id()
        future = self._results[command_id] = asyncio.get_running_loop().create_future()
        step: Command = command
        self._send_step(command_id, _new_id(), seen_frame, revision, Step(step))
        try:
            # The client sends the picture before the result, on the same ordered connection.
            await self._answers({command_id: future}, self._answer_seconds)
            result = future.result()
            return result, self._inspections.pop(command_id, None)
        finally:
            del self._results[command_id]
            self._inspections.pop(command_id, None)
