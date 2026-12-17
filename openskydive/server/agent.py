"""The loop: ask the model, check its steps, run them on the desktop, report back."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from openskydive.protocol.commands import (
    ButtonDown,
    ButtonUp,
    Click,
    Command,
    CommandStatus,
    Drag,
    HoldKey,
    Inspect,
    Move,
    Point,
    PressKey,
    ReadCursor,
    Scroll,
    TypeText,
    Wait,
)
from openskydive.protocol.messages import MAX_REQUEST_CHARS, CommandResult, Platform, TextKind, TurnOutcome

from .model.base import (
    Action,
    ActionResult,
    Conversation,
    Guardian,
    InvalidAction,
    Model,
    ModelError,
    Perform,
    Reply,
    SafetyQuestion,
    Screenshot,
    Step,
    StopKind,
    TakeScreenshot,
    Verdict,
    ZoomIn,
)
from .remote import RemoteDesktop
from .screen import enlarge, mark_positions, png_size
from .store import EventKind

# The wording the computer tool's documentation asks for.
_NOT_EXECUTED = "Not executed: an earlier computer action in this turn failed."
_STOPPED = "Not executed: the user stopped the task."
_DECLINED = "Not executed: the user did not approve this action."
_FAILED = "Not executed: the user's computer could not be reached or did not answer ({})."
_NO_SCREENSHOT = "Take a screenshot first, so the action is based on the current screen."

Record = Callable[[EventKind, object], Awaitable[None]]
Say = Callable[[str, TextKind], None]
AskUser = Callable[[Verdict], Awaitable[bool]]


@dataclass(frozen=True, slots=True)
class AgentHooks:
    say: Say
    """Show text to the person."""
    ask_user: AskUser
    record: Record


@dataclass(frozen=True, slots=True)
class Request:
    revision: int
    text: str


def _describe(result: CommandResult) -> str:
    parts = [result.status.value]
    if result.reason is not None:
        parts.append(f"({result.reason.value})")
    text = " ".join(parts)
    return f"{text}: {result.detail}" if result.detail else text


@dataclass(frozen=True, slots=True)
class SafetyRecord:
    """A safety check as stored: the verdict, and how long the check model took to give it."""

    allowed: bool
    action: str
    explanation: str
    seconds: float


_SHOWN_TYPING = 80
"""Characters of typed text shown in the activity log."""


def _at(point: Point | None) -> str:
    return f" at ({point.x}, {point.y})" if point is not None else " where the cursor is"


def _narrate(command: Command, text: str = "") -> str:
    """One line for the activity log; positions are in the screenshot the model saw."""
    match command:
        case Click(button=button, count=count, at=at):
            times = {1: "", 2: "double-", 3: "triple-"}[count]
            return f"{button.value.capitalize()} {times}click{_at(at)}"
        case Move(to=to):
            return f"Move the pointer to ({to.x}, {to.y})"
        case Drag(start=start, end=end):
            return f"Drag from ({start.x}, {start.y}) to ({end.x}, {end.y})"
        case Scroll(down=down, right=right, at=at):
            return f"Scroll {down} down, {right} right{_at(at)}"
        case ButtonDown(button=button) | ButtonUp(button=button):
            return f"{button.value.capitalize()} button {'down' if isinstance(command, ButtonDown) else 'up'}"
        case PressKey(chord=chord, repeat=repeat):
            return f"Press {chord}" + (f" {repeat} times" if repeat > 1 else "")
        case HoldKey(chord=chord, duration_ms=duration):
            return f"Hold {chord} for {duration} ms"
        case TypeText():
            shown = text if len(text) <= _SHOWN_TYPING else text[:_SHOWN_TYPING] + "…"
            return f"Type {shown!r}"
        case Wait(duration_ms=duration):
            return f"Wait {duration} ms"
        case Inspect(top_left=a, bottom_right=b):
            return f"Zoom in on ({a.x}, {a.y})-({b.x}, {b.y})"
        case ReadCursor():
            return "Read the pointer position"
        case _:
            return command.kind.value.replace("_", " ").capitalize()


_TRUSTED_CHARACTERS = 4 * MAX_REQUEST_CHARS
"""How much of what the person said the guardian is shown. Dropping old requests only makes it stricter."""


def _at_cursor(command: Command) -> bool:
    """Whether the command acts wherever the cursor happens to be."""
    match command:
        case Click(at=None) | Scroll(at=None) | ButtonDown() | ButtonUp():
            return True
        case _:
            return False


def _positions(steps: tuple[Step, ...], cursor: Point | None) -> list[Point]:
    """Where each pointer step acts, following the cursor from step to step."""
    points: list[Point] = []
    for step in steps:
        match step.command:
            case Click(at=Point() as at) | Scroll(at=Point() as at) | Move(to=at):
                points.append(at)
                cursor = at
            case Drag(start=start, end=end):
                points += [start, end]
                cursor = end
            case command if _at_cursor(command) and cursor is not None:
                points.append(cursor)
    return points


def _changes_state(action: Action) -> bool:
    return isinstance(action, Perform) and action.step.command.can_change_state


async def _finished_reply(answering: asyncio.Task[Reply]) -> Reply | None:
    """The reply, if it arrived before the task was cancelled."""
    try:
        return await answering
    except BaseException:
        return None


class Agent:
    def __init__(
        self,
        model: Model,
        guardian: Guardian | None,
        desktop: RemoteDesktop,
        hooks: AgentHooks,
        step_limit: int,
        platform: Platform,
    ) -> None:
        self._conversation: Conversation = model.new_conversation(platform)
        self._guardian = guardian
        self._desktop = desktop
        self._hooks = hooks
        self._step_limit = step_limit
        self._waiting: list[Request] = []
        self._trusted: list[tuple[str, bool]] = []
        """What the person said or approved, oldest first, as context for the guardian. The flag marks an
        approval, which is worded by the guardian (it reads the screen), so it holds only for the task it
        was given for: until the turn ends or a new request comes."""
        self._revision = 0
        self._seen_frame: int | None = None
        self._last_action_us = 0

    def add_request(self, request: Request) -> None:
        """Also during a turn: the model gets it together with the next results."""
        self._waiting.append(request)

    @property
    def has_requests(self) -> bool:
        return bool(self._waiting)

    def drop_requests(self) -> None:
        self._waiting.clear()

    def note_stopped(self) -> None:
        """Keep both the model and the guardian from taking the stopped request for a standing order."""
        self._conversation.note_stopped()
        self._forget_approvals()
        self._trust("(the user stopped the task at this point)")

    def _trust(self, text: str, approval: bool = False) -> None:
        self._trusted.append((text, approval))
        while len(self._trusted) > 1 and sum(len(text) for text, _ in self._trusted) > _TRUSTED_CHARACTERS:
            del self._trusted[0]

    def _forget_approvals(self) -> None:
        self._trusted = [entry for entry in self._trusted if not entry[1]]

    def _trusted_now(self) -> tuple[str, ...]:
        return tuple(text for text, _ in self._trusted)

    async def _take_requests(self) -> None:
        if not self._waiting:
            return
        self._forget_approvals()
        for request in self._waiting:
            self._conversation.add_request(request.text)
            self._trust(request.text)
            self._revision = request.revision
        self._waiting.clear()
        if self._conversation.wants_screen:
            shot = await self._desktop.screenshot(self._last_action_us)
            self._seen_frame = shot.sequence
            self._conversation.add_screen(shot.png)

    async def run_turn(self) -> TurnOutcome:
        try:
            return await self._turn()
        finally:
            self._forget_approvals()

    async def _turn(self) -> TurnOutcome:
        for _ in range(self._step_limit):
            await self._take_requests()
            reply, declined = await self._exchange()
            if reply.stop is StopKind.ACTIONS:
                if reply.text:
                    self._hooks.say(reply.text, TextKind.PROGRESS)
                if declined:
                    return TurnOutcome.DECLINED
                continue
            match reply.stop:
                case StopKind.REFUSED:
                    self._trust("(the model declined the request above)")
                    return TurnOutcome.REFUSED
                case StopKind.TRUNCATED:
                    self._hooks.say(
                        "The model's reply was cut off before it was complete.", TextKind.PROGRESS
                    )
                    return TurnOutcome.FAILED
                case StopKind.FINISHED:
                    if reply.text:
                        self._hooks.say(reply.text, TextKind.ANSWER)
                    if not self._waiting:
                        return TurnOutcome.COMPLETED
        return TurnOutcome.STEP_LIMIT

    async def _exchange(self) -> tuple[Reply, bool]:
        """Get a reply and run its calls as they arrive. Returns it, and whether the person declined.

        Every call of a reply that ends as `ACTIONS` gets its result, whatever happens: the history holds
        the calls, and a call without a result makes every later request fail.
        """
        arrived: asyncio.Queue[Action | None] = asyncio.Queue()
        answering = asyncio.create_task(
            self._conversation.respond(
                lambda note: self._hooks.say(note, TextKind.THINKING), arrived.put_nowait
            )
        )
        answering.add_done_callback(lambda _: arrived.put_nowait(None))
        received: list[Action] = []
        results: list[ActionResult] = []
        rest = _STOPPED
        try:
            rest = await self._run_as_they_come(arrived, received, results)
            reply = await answering
        except BaseException as error:
            answering.cancel()
            rest = _FAILED.format(type(error).__name__) if isinstance(error, Exception) else _STOPPED
            finished = await _finished_reply(answering)
            if finished is not None and finished.stop is StopKind.ACTIONS:
                self._answer(finished, results, rest)
            else:
                self._note_unknown_steps(results)
            raise
        # Answer before recording: the record may wait, and a stop then must not leave calls unanswered.
        if reply.stop is StopKind.ACTIONS:
            self._answer(reply, results, rest)
        else:
            self._note_unknown_steps(results)
        await self._hooks.record(EventKind.REPLY, reply)
        return reply, rest == _DECLINED

    async def _run_as_they_come(
        self, arrived: asyncio.Queue[Action | None], received: list[Action], results: list[ActionResult]
    ) -> str:
        """Returns what to answer for the calls that were not run, if any."""
        pending: list[Action] = []
        rest = _NOT_EXECUTED
        stopped = False

        async def run_pending() -> None:
            nonlocal rest, stopped
            segment = tuple(pending)
            pending.clear()
            done = tuple(a.step for a in received[: len(results)] if isinstance(a, Perform))
            if not await self._approved(segment, done):
                rest, stopped = _DECLINED, True
            elif not await self._run(segment, results):
                stopped = True

        while (action := await arrived.get()) is not None:
            received.append(action)
            if stopped:
                continue
            pending.append(action)
            if self._guardian is None:
                # Nothing to judge: take what else has arrived, so neighbouring commands go out together.
                while not arrived.empty():
                    more = arrived.get_nowait()
                    if more is None:
                        arrived.put_nowait(None)  # the end, for the loop above
                        break
                    received.append(more)
                    pending.append(more)
                await run_pending()
            elif _changes_state(action):
                # The guardian judges each such step on the screen as it is right before it: the step
                # before may have opened a dialog.
                await run_pending()
        if pending and not stopped:
            await run_pending()
        return rest

    def _answer(self, reply: Reply, results: list[ActionResult], rest: str) -> None:
        answered = {result.call_id for result in results}
        missing = [
            ActionResult(a.call_id, rest, failed=True) for a in reply.actions if a.call_id not in answered
        ]
        self._conversation.add_results([*results, *missing])

    def _note_unknown_steps(self, results: list[ActionResult]) -> None:
        """The reply did not make it into the history, so tell the model what of it already ran."""
        if results:
            self._conversation.add_request(
                f"[{len(results)} computer action(s) from your last, unfinished reply already ran. "
                "Take a screenshot before going on.]"
            )

    async def _approved(self, actions: tuple[Action, ...], done: tuple[Step, ...]) -> bool:
        steps = tuple(a.step for a in actions if isinstance(a, Perform))
        if self._guardian is None or not any(step.command.can_change_state for step in steps):
            return True
        shot = await self._desktop.screenshot(self._last_action_us)
        cursor = await self._cursor(shot.sequence) if any(_at_cursor(s.command) for s in steps) else None
        points = _positions(steps, cursor)
        marked = Screenshot(shot.sequence, await asyncio.to_thread(mark_positions, shot.png, points))
        question = SafetyQuestion(self._trusted_now(), steps, marked, done)
        started = time.monotonic()
        try:
            verdict = await self._guardian.judge(question)
        except ModelError as error:
            verdict = Verdict(False, "", f"The safety check could not run: {error}.")
        took = time.monotonic() - started
        checked = SafetyRecord(verdict.allowed, verdict.action, verdict.explanation, took)
        await self._hooks.record(EventKind.SAFETY, checked)
        if verdict.allowed:
            return True
        approved = await self._hooks.ask_user(verdict)
        await self._hooks.record(EventKind.DECISION, {"approved": approved})
        if approved:
            # Worded by the guardian, which reads the screen; so it holds only until the turn ends.
            self._trust(f"(approved when asked, for this task only) {verdict.action}", approval=True)
        return approved

    async def _cursor(self, frame: int) -> Point | None:
        """Where a click without a position would land, so the guardian can see it."""
        [result] = await self._desktop.run([Step(ReadCursor())], frame, self._revision)
        return result.cursor if result.status is CommandStatus.SUCCEEDED else None

    async def _run(self, actions: tuple[Action, ...], results: list[ActionResult]) -> bool:
        """Run until one fails; returns whether all succeeded. Neighbouring commands go out together."""
        index = 0
        while index < len(actions):
            action = actions[index]
            if isinstance(action, Perform):
                batch: list[Perform] = []
                for candidate in actions[index:]:
                    if not isinstance(candidate, Perform):
                        break
                    batch.append(candidate)
                done = await self._perform(batch)
                index += len(batch)
            else:
                done = [await self._look(action)]
                index += 1
            results += done
            if any(result.failed for result in done):
                return False
        return True

    async def _look(self, action: TakeScreenshot | ZoomIn | InvalidAction) -> ActionResult:
        match action:
            case InvalidAction(call_id=call_id, problem=problem):
                return ActionResult(call_id, problem, failed=True)
            case TakeScreenshot(call_id=call_id):
                shot = await self._desktop.screenshot(self._last_action_us)
                self._seen_frame = shot.sequence
                size = png_size(shot.png)
                shown = f"{size.width}x{size.height}" if size is not None else "a"
                self._hooks.say(
                    f"Screenshot {shown} sent to the model (frame {shot.sequence})", TextKind.ACTIVITY
                )
                return ActionResult(call_id, png=shot.png)
            case ZoomIn(call_id=call_id):
                if self._seen_frame is None:
                    return ActionResult(call_id, _NO_SCREENSHOT, failed=True)
                command = Inspect(top_left=action.top_left, bottom_right=action.bottom_right)
                result, png = await self._desktop.inspect(command, self._seen_frame, self._revision)
                self._hooks.say(f"{_narrate(command)}: {_describe(result)}", TextKind.ACTIVITY)
                await self._hooks.record(EventKind.RESULT, result)
                if result.status is not CommandStatus.SUCCEEDED or png is None:
                    return ActionResult(call_id, _describe(result), failed=True)
                enlarged = await asyncio.to_thread(enlarge, png, self._desktop.image_limits)
                return ActionResult(call_id, png=enlarged)

    async def _perform(self, batch: list[Perform]) -> list[ActionResult]:
        if self._seen_frame is None:
            return [ActionResult(batch[0].call_id, _NO_SCREENSHOT, failed=True)]
        steps = [action.step for action in batch]
        for step in steps:
            await self._hooks.record(EventKind.COMMAND, step)
        commands = await self._desktop.run(steps, self._seen_frame, self._revision)
        results: list[ActionResult] = []
        for action, result in zip(batch, commands, strict=True):
            await self._hooks.record(EventKind.RESULT, result)
            self._hooks.say(
                f"{_narrate(action.step.command, action.step.text)}: {_describe(result)}", TextKind.ACTIVITY
            )
            self._last_action_us = max(self._last_action_us, result.finished_at_us)
            if result.status is not CommandStatus.SUCCEEDED:
                # The caller answers the rest of the batch.
                results.append(ActionResult(action.call_id, _describe(result), failed=True))
                break
            results.append(ActionResult(action.call_id, self._success_text(action, result)))
        return results

    @staticmethod
    def _success_text(action: Perform, result: CommandResult) -> str:
        if not isinstance(action.step.command, ReadCursor):
            return ""
        if result.cursor is None:
            return "The cursor is on another display."
        return f"X={result.cursor.x},Y={result.cursor.y}"
