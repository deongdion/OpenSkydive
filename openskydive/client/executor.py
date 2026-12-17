"""Runs the server's commands, one at a time, and gives way to the person at any moment."""

from __future__ import annotations

import asyncio
import logging
import math
import re
from collections.abc import AsyncIterator, Callable, Iterator, Sequence
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from dataclasses import dataclass, field

from openskydive.protocol.commands import (
    Annotate,
    ButtonDown,
    ButtonUp,
    Click,
    Command,
    CommandStatus,
    Drag,
    HoldKey,
    InputDevice,
    Inspect,
    MouseButton,
    Move,
    Point,
    PressKey,
    ReadCursor,
    ReasonCode,
    Scroll,
    TypeText,
    Wait,
)
from openskydive.protocol.geometry import Rect
from openskydive.protocol.keys import KeyChord, Modifier, NamedKey
from openskydive.protocol.messages import CommandBegin, CommandDelta, CommandReady, CommandResult

from .activity import UserAction, UserActivity, conflicting_actions
from .capture import CaptureError
from .clock import now_us
from .desktop import InputBackend, InputError, UnmappedKeyError
from .frames import FrameLedger, SentFrame
from .overlay import Drawing, Overlay

log = logging.getLogger(__name__)

InspectRegion = Callable[[SentFrame, Rect], bytes]
SendResult = Callable[[CommandResult], None]
SendInspection = Callable[[str, bytes], None]

_ELEVATED = "that window runs as administrator; Windows drops input sent to it from OpenSkydive"
_TEXT_PARTS = re.compile(r"\r\n|\n|\r|\t|[^\r\n\t]+")


@dataclass(frozen=True, slots=True)
class InputSettings:
    pointer_speed: float
    """Pixels per second of the visible cursor movement."""
    pointer_interval: float
    press_seconds: float
    """How long a key or button stays down."""
    text_chunk: int
    """Characters sent at once; user input is checked in between."""
    settle_seconds: float = 0.0
    """A wait ends early once the screen, having changed since the last action, stays still this long.
    0 always waits the full time. Adaptive waiting cut GUI agents' idle time after the screen was ready
    by 95% against fixed waits (WaitLens, arXiv 2610.32482)."""


class _NotDone(Exception):
    def __init__(self, status: CommandStatus, reason: ReasonCode, detail: str | None = None) -> None:
        super().__init__(reason)
        self.status = status
        self.reason = reason
        self.detail = detail


def _skip(reason: ReasonCode, detail: str) -> _NotDone:
    return _NotDone(CommandStatus.SKIPPED, reason, detail)


@dataclass(slots=True)
class _Pending:
    begin: CommandBegin
    text: asyncio.Queue[str | None] = field(default_factory=asyncio.Queue)
    ready: asyncio.Event = field(default_factory=asyncio.Event)


class CommandExecutor:
    """All methods belong to the event loop's thread, except `user_acted`."""

    def __init__(
        self,
        backend: InputBackend,
        activity: UserActivity,
        ledger: FrameLedger,
        settings: InputSettings,
        inspect: InspectRegion,
        send_result: SendResult,
        send_inspection: SendInspection,
    ) -> None:
        self._backend = backend
        self._activity = activity
        self._ledger = ledger
        self._settings = settings
        self._inspect = inspect
        self._send_result = send_result
        self._send_inspection = send_inspection
        self._loop = asyncio.get_running_loop()
        self._pending: dict[str, _Pending] = {}
        self._queue: asyncio.Queue[_Pending] = asyncio.Queue()
        self._interrupted = asyncio.Event()
        self._interrupt_reason = ReasonCode.USER_INPUT
        self._current: Command | None = None
        self._failed_batch: str | None = None
        self._revision: int | None = None
        self.overlay: Overlay | None = None
        """Where the model's drawings go; without one, drawing fails."""
        self._held_button: MouseButton | None = None
        self._acted_at_us = -1
        """When the last command that touched the mouse or keyboard finished."""
        self._held_keys: list[int] = []
        self._worker = asyncio.create_task(self._run(), name="commands")

    # Input from the connection

    def set_revision(self, revision: int | None) -> None:
        """Only commands issued for this request are accepted; None refuses all of them."""
        self._revision = revision

    def begin(self, message: CommandBegin) -> None:
        pending = _Pending(message)
        self._pending[message.command_id] = pending
        self._queue.put_nowait(pending)

    def delta(self, message: CommandDelta) -> None:
        if pending := self._pending.get(message.command_id):
            pending.text.put_nowait(message.text)

    def ready(self, message: CommandReady) -> None:
        if pending := self._pending.get(message.command_id):
            pending.text.put_nowait(None)
            pending.ready.set()

    # Interruptions

    def user_acted(self, action: UserAction) -> None:
        """Called from the monitor thread, after the activity was recorded."""
        self._loop.call_soon_threadsafe(self._yield_to_user, action)

    def _yield_to_user(self, action: UserAction) -> None:
        command = self._current
        if command is not None:
            if action in conflicting_actions(command, self._held_button is not None):
                self._interrupt(ReasonCode.USER_INPUT)
        elif self._held_button is not None:
            self._release_all()

    def _interrupt(self, reason: ReasonCode) -> None:
        self._interrupt_reason = reason
        self._interrupted.set()

    def stop(self) -> None:
        """Drop everything that has not finished and let go of all keys and buttons."""
        self._interrupt(ReasonCode.STOPPED)
        while not self._queue.empty():
            pending = self._queue.get_nowait()
            self._finish(pending.begin, _skip(ReasonCode.STOPPED, "the user stopped the task"))
        # Also when a command is still running: it may wait for something that will never come.
        self._release_all()
        if self.overlay is not None:
            self.overlay.clear()

    def release(self) -> None:
        """Let go of keys and buttons a finished task left held."""
        if self._current is None:
            self._release_all()

    async def close(self) -> None:
        self._worker.cancel()
        await asyncio.gather(self._worker, return_exceptions=True)
        self._release_all()

    # Worker

    async def _run(self) -> None:
        while True:
            pending = await self._queue.get()
            begin = pending.begin
            self._current = begin.command
            self._interrupted.clear()
            outcome: _NotDone | None = None
            cursor: Point | None = None
            try:
                cursor = await self._execute(pending)
                if begin.command.device is not InputDevice.NONE:
                    self._acted_at_us = now_us()
            except _NotDone as error:
                outcome = error
            except UnmappedKeyError as error:
                outcome = _NotDone(CommandStatus.FAILED, ReasonCode.EXECUTION_FAILED, str(error))
            except (InputError, CaptureError) as error:
                log.warning("command %s failed: %s", begin.command.kind, error)
                outcome = _NotDone(CommandStatus.FAILED, ReasonCode.EXECUTION_FAILED, str(error))
            except Exception as error:
                # Whatever it was, this command failed; the next ones must still get their turn.
                log.exception("command %s failed unexpectedly", begin.command.kind)
                outcome = _NotDone(CommandStatus.FAILED, ReasonCode.EXECUTION_FAILED, repr(error))
            finally:
                self._current = None
            if outcome is not None:
                self._failed_batch = begin.batch_id
                self._release_all()
            self._finish(begin, outcome, cursor)

    def _finish(self, begin: CommandBegin, outcome: _NotDone | None, cursor: Point | None = None) -> None:
        self._pending.pop(begin.command_id, None)
        self._send_result(
            CommandResult(
                command_id=begin.command_id,
                status=outcome.status if outcome else CommandStatus.SUCCEEDED,
                reason=outcome.reason if outcome else None,
                detail=outcome.detail[:1_024] if outcome and outcome.detail else None,
                cursor=cursor,
                finished_at_us=now_us(),
            )
        )

    def _admit(self, begin: CommandBegin) -> SentFrame:
        """Refuse a command whose basis is no longer true."""
        command = begin.command
        if begin.batch_id == self._failed_batch:
            raise _skip(ReasonCode.BATCH_ABORTED, "an earlier command in this batch did not succeed")
        if begin.revision != self._revision:
            raise _skip(ReasonCode.STALE_CONTEXT, "the user stopped the task or sent a new request")
        frame = self._ledger.find(begin.seen_frame)
        if frame is None:
            raise _skip(ReasonCode.STALE_CONTEXT, "the display changed; look at a new screenshot")
        holding = self._held_button is not None
        if not isinstance(command, ButtonUp) and self._activity.conflicts(
            command, holding, frame.captured_at_us
        ):
            raise _skip(
                ReasonCode.STALE_CONTEXT, "the user used the mouse or keyboard; look at a new screenshot"
            )
        if command.device is InputDevice.KEYBOARD:
            self._check_focus()
        return frame

    async def _execute(self, pending: _Pending) -> Point | None:
        """Returns the cursor position for `ReadCursor`."""
        command = pending.begin.command
        frame = self._admit(pending.begin)
        if not isinstance(command, TypeText):
            await self._until_ready(pending)
        match command:
            case Move(to=to):
                await self._move(self._locate(frame, to))
            case Click():
                await self._click(command, frame)
            case Drag():
                await self._drag(command, frame)
            case ButtonDown(button=button):
                self._check_pointer_target(*self._backend.cursor())
                self._press_button(button, 1)
            case ButtonUp():
                self._release_button()
            case Scroll():
                if command.at is not None:
                    await self._move(self._locate(frame, command.at))
                self._check_pointer_target(*self._backend.cursor())
                async with self._modifiers(command.modifiers):
                    self._backend.scroll(command.down, command.right)
            case PressKey(chord=chord, repeat=repeat):
                codes = self._backend.resolve(KeyChord.parse(chord))
                for _ in range(repeat):
                    async with self._keys(codes):
                        await self._pause(self._settings.press_seconds)
            case HoldKey(chord=chord, duration_ms=duration):
                async with self._keys(self._backend.resolve(KeyChord.parse(chord))):
                    await self._pause(duration / 1_000)
            case TypeText():
                await self._type(pending.text)
            case Wait(duration_ms=duration):
                await self._wait(duration / 1_000)
            case Inspect(top_left=a, bottom_right=b):
                if b.x <= a.x or b.y <= a.y or b.x > frame.size.width or b.y > frame.size.height:
                    raise _NotDone(
                        CommandStatus.FAILED, ReasonCode.OUT_OF_BOUNDS, "not a region of the screen"
                    )
                region = Rect(a.x, a.y, b.x - a.x, b.y - a.y)
                png = await asyncio.to_thread(self._inspect, frame, region)
                self._send_inspection(pending.begin.command_id, png)
            case ReadCursor():
                return frame.from_desktop(*self._backend.cursor())
            case Annotate():
                self._annotate(command, frame)
        return None

    def _annotate(self, command: Annotate, frame: SentFrame) -> None:
        if self.overlay is None:
            raise _NotDone(
                CommandStatus.FAILED, ReasonCode.EXECUTION_FAILED, "this client cannot draw over the screen"
            )
        start = None if command.start is None else self._locate(frame, command.start)
        end = None if command.end is None else self._locate(frame, command.end)
        self.overlay.draw(Drawing(command.shape, start, end, command.text))

    async def _until_ready(self, pending: _Pending) -> None:
        ready = asyncio.ensure_future(pending.ready.wait())
        stopped = asyncio.ensure_future(self._interrupted.wait())
        try:
            await asyncio.wait({ready, stopped}, return_when=asyncio.FIRST_COMPLETED)
        finally:
            ready.cancel()
            stopped.cancel()
        self._check_interrupted()

    # Steps

    async def _wait(self, seconds: float) -> None:
        """The model's wait for something to happen on screen. A screen that has not changed since the
        last action may still be loading, so only one that changed and then stopped ends it early."""
        quiet = self._settings.settle_seconds
        if quiet <= 0:
            await self._pause(seconds)
            return
        loop = asyncio.get_running_loop()
        deadline = loop.time() + seconds
        while (left := deadline - loop.time()) > 0:
            changed = self._ledger.last_change_us()
            if changed > self._acted_at_us and now_us() - changed >= quiet * 1_000_000:
                return
            await self._pause(min(left, quiet / 4))

    async def _pause(self, seconds: float) -> None:
        """Sleep, but stop at once when interrupted."""
        try:
            await asyncio.wait_for(self._interrupted.wait(), seconds)
        except TimeoutError:
            return
        self._check_interrupted()

    def _check_interrupted(self) -> None:
        if self._interrupted.is_set():
            reason = self._interrupt_reason
            detail = "the user took over" if reason is ReasonCode.USER_INPUT else "the user stopped the task"
            raise _NotDone(CommandStatus.INTERRUPTED, reason, detail)

    def _locate(self, frame: SentFrame, point: Point) -> tuple[int, int]:
        if not frame.contains(point):
            size = f"{frame.size.width}x{frame.size.height}"
            detail = f"({point.x}, {point.y}) is outside the {size} screenshot"
            raise _NotDone(CommandStatus.FAILED, ReasonCode.OUT_OF_BOUNDS, detail)
        return frame.to_desktop(point)

    def _check_pointer_target(self, x: int, y: int) -> None:
        if self._backend.owns_point(x, y):
            raise _skip(ReasonCode.PROTECTED_WINDOW, "that point belongs to the OpenSkydive window")
        if self._backend.refuses_point(x, y):
            raise _skip(ReasonCode.PROTECTED_WINDOW, _ELEVATED)

    def _check_focus(self) -> None:
        if self._backend.owns_focus():
            raise _skip(ReasonCode.PROTECTED_WINDOW, "the keyboard focus is in the OpenSkydive window")
        if self._backend.refuses_focus():
            raise _skip(ReasonCode.PROTECTED_WINDOW, _ELEVATED)

    async def _move(self, target: tuple[int, int]) -> None:
        start = self._backend.cursor()
        seconds = math.dist(start, target) / self._settings.pointer_speed
        for x, y in _path(start, target, math.ceil(seconds / self._settings.pointer_interval)):
            self._check_interrupted()
            self._backend.move(x, y, self._held_button)
            await self._pause(self._settings.pointer_interval)

    async def _click(self, command: Click, frame: SentFrame) -> None:
        if command.at is not None:
            await self._move(self._locate(frame, command.at))
        self._check_pointer_target(*self._backend.cursor())
        async with self._modifiers(command.modifiers):
            for count in range(1, command.count + 1):
                self._press_button(command.button, count)
                await self._pause(self._settings.press_seconds)
                self._release_button(count)
                if count < command.count:
                    await self._pause(self._settings.press_seconds)

    async def _drag(self, command: Drag, frame: SentFrame) -> None:
        start, end = self._locate(frame, command.start), self._locate(frame, command.end)
        await self._move(start)
        self._check_pointer_target(*start)
        self._check_pointer_target(*end)
        async with self._modifiers(command.modifiers):
            self._press_button(MouseButton.LEFT, 1)
            await self._pause(self._settings.press_seconds)
            await self._move(end)
            await self._pause(self._settings.press_seconds)
            self._release_button()

    async def _type(self, source: asyncio.Queue[str | None]) -> None:
        while True:
            waiting = asyncio.ensure_future(source.get())
            stopped = asyncio.ensure_future(self._interrupted.wait())
            try:
                await asyncio.wait({waiting, stopped}, return_when=asyncio.FIRST_COMPLETED)
            finally:
                stopped.cancel()
            if not waiting.done():
                waiting.cancel()
            self._check_interrupted()
            text = waiting.result()
            if text is None:
                return
            for part in self._text_parts(text):
                self._check_interrupted()
                self._check_focus()
                if part in ("\r\n", "\n", "\r"):
                    await self._tap(NamedKey.ENTER)
                elif part == "\t":
                    await self._tap(NamedKey.TAB)
                else:
                    self._backend.type_text(part)
                    await asyncio.sleep(0)

    def _text_parts(self, text: str) -> Iterator[str]:
        for part in _TEXT_PARTS.findall(text):
            for start in range(0, len(part), self._settings.text_chunk):
                yield part[start : start + self._settings.text_chunk]

    async def _tap(self, key: NamedKey) -> None:
        async with self._keys(self._backend.resolve(KeyChord(key=key))):
            await self._pause(self._settings.press_seconds)

    # Held keys and buttons

    def _press_button(self, button: MouseButton, count: int) -> None:
        self._check_interrupted()
        if self._held_button is not None:
            raise _NotDone(CommandStatus.FAILED, ReasonCode.EXECUTION_FAILED, "a button is already held")
        self._held_button = button
        self._backend.button(button, True, count)

    def _release_button(self, count: int = 1) -> None:
        if self._held_button is not None:
            button, self._held_button = self._held_button, None
            self._backend.button(button, False, count)

    @asynccontextmanager
    async def _keys(self, codes: Sequence[int]) -> AsyncIterator[None]:
        self._check_interrupted()
        try:
            for code in codes:
                self._held_keys.append(code)
                self._backend.key(code, True)
            yield
        finally:
            self._release_keys()

    def _modifiers(self, modifiers: tuple[Modifier, ...]) -> AbstractAsyncContextManager[None]:
        return self._keys(self._backend.resolve(KeyChord(modifiers)) if modifiers else ())

    def _release_keys(self) -> None:
        while self._held_keys:
            self._backend.key(self._held_keys.pop(), False)

    def _release_all(self) -> None:
        try:
            self._release_button()
            self._release_keys()
        except InputError as error:
            log.error("could not release the held input: %s", error)


def _path(start: tuple[int, int], end: tuple[int, int], steps: int) -> Iterator[tuple[int, int]]:
    """Positions from `start` (exclusive) to `end`, starting and stopping gently."""
    for step in range(1, steps):
        t = step / steps
        eased = t * t * (3 - 2 * t)
        yield (
            round(start[0] + (end[0] - start[0]) * eased),
            round(start[1] + (end[1] - start[1]) * eased),
        )
    yield end
