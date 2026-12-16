"""The loop: ask the model, check its steps, run them on the desktop, report back."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from openskydive.protocol.commands import (
    Click,
    Command,
    CommandStatus,
    Drag,
    Inspect,
    Move,
    Point,
    ReadCursor,
    Scroll,
)
from openskydive.protocol.messages import CommandResult, TurnOutcome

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
    StopKind,
    TakeScreenshot,
    Verdict,
    ZoomIn,
)
from .remote import RemoteDesktop
from .screen import enlarge, mark_positions
from .store import EventKind

# The wording the computer tool's documentation asks for.
_NOT_EXECUTED = "Not executed: an earlier computer action in this turn failed."
_STOPPED = "Not executed: the user stopped the task."
_DECLINED = "Not executed: the user did not approve this action."
_NO_SCREENSHOT = "Take a screenshot first, so the action is based on the current screen."

Record = Callable[[EventKind, object], Awaitable[None]]
Say = Callable[[str, bool], None]
AskUser = Callable[[Verdict], Awaitable[bool]]


@dataclass(frozen=True, slots=True)
class AgentHooks:
    say: Say
    """Show text to the person; the flag marks the final answer."""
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


def _positions(command: Command) -> tuple[Point, ...]:
    match command:
        case Click(at=Point() as at) | Scroll(at=Point() as at) | Move(to=at):
            return (at,)
        case Drag(start=start, end=end):
            return (start, end)
        case _:
            return ()


class Agent:
    def __init__(
        self,
        model: Model,
        guardian: Guardian | None,
        desktop: RemoteDesktop,
        hooks: AgentHooks,
        step_limit: int,
    ) -> None:
        self._conversation: Conversation = model.new_conversation()
        self._guardian = guardian
        self._desktop = desktop
        self._hooks = hooks
        self._step_limit = step_limit
        self._waiting: list[Request] = []
        self._trusted: list[str] = []
        """What the person said or approved, as context for the guardian."""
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
        self._trusted.append("(the user stopped the task at this point)")

    def _take_requests(self) -> None:
        for request in self._waiting:
            self._conversation.add_request(request.text)
            self._trusted.append(request.text)
            self._revision = request.revision
        self._waiting.clear()

    async def run_turn(self) -> TurnOutcome:
        for _ in range(self._step_limit):
            self._take_requests()
            reply = await self._conversation.respond(lambda note: self._hooks.say(note, False))
            await self._hooks.record(EventKind.REPLY, reply)
            match reply.stop:
                case StopKind.REFUSED:
                    return TurnOutcome.REFUSED
                case StopKind.TRUNCATED:
                    self._hooks.say("The model's reply was cut off before it was complete.", False)
                    return TurnOutcome.FAILED
                case StopKind.FINISHED:
                    if reply.text:
                        self._hooks.say(reply.text, True)
                    if not self._waiting:
                        return TurnOutcome.COMPLETED
                case StopKind.ACTIONS:
                    if reply.text:
                        self._hooks.say(reply.text, False)
                    if not await self._act(reply):
                        return TurnOutcome.DECLINED
        return TurnOutcome.STEP_LIMIT

    async def _act(self, reply: Reply) -> bool:
        """Answer every action of the reply, whatever happens. Returns False if the person declined."""
        results: list[ActionResult] = []
        rest = _STOPPED
        try:
            if not await self._approved(reply.actions):
                rest = _DECLINED
                return False
            await self._run(reply.actions, results)
            rest = _NOT_EXECUTED
            return True
        finally:
            answered = {result.call_id for result in results}
            missing = [a for a in reply.actions if a.call_id not in answered]
            results += [ActionResult(a.call_id, rest, failed=True) for a in missing]
            self._conversation.add_results(results)

    async def _approved(self, actions: tuple[Action, ...]) -> bool:
        steps = tuple(a.step for a in actions if isinstance(a, Perform))
        if self._guardian is None or not any(step.command.can_change_state for step in steps):
            return True
        shot = await self._desktop.screenshot(self._last_action_us)
        points = [point for step in steps for point in _positions(step.command)]
        marked = Screenshot(shot.sequence, await asyncio.to_thread(mark_positions, shot.png, points))
        question = SafetyQuestion(tuple(self._trusted), steps, marked)
        try:
            verdict = await self._guardian.judge(question)
        except ModelError as error:
            verdict = Verdict(False, "", f"The safety check could not run: {error}.")
        await self._hooks.record(EventKind.SAFETY, verdict)
        if verdict.allowed:
            return True
        approved = await self._hooks.ask_user(verdict)
        await self._hooks.record(EventKind.DECISION, {"approved": approved})
        if approved:
            self._trusted.append(f"(approved when asked) {verdict.action}")
        return approved

    async def _run(self, actions: tuple[Action, ...], results: list[ActionResult]) -> None:
        """Run until one fails. Neighbouring commands go out together to save round trips."""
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
                return

    async def _look(self, action: TakeScreenshot | ZoomIn | InvalidAction) -> ActionResult:
        match action:
            case InvalidAction(call_id=call_id, problem=problem):
                return ActionResult(call_id, problem, failed=True)
            case TakeScreenshot(call_id=call_id):
                shot = await self._desktop.screenshot(self._last_action_us)
                self._seen_frame = shot.sequence
                return ActionResult(call_id, png=shot.png)
            case ZoomIn(call_id=call_id):
                if self._seen_frame is None:
                    return ActionResult(call_id, _NO_SCREENSHOT, failed=True)
                command = Inspect(top_left=action.top_left, bottom_right=action.bottom_right)
                result, png = await self._desktop.inspect(command, self._seen_frame, self._revision)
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
