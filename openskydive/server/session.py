"""One client: its desktop, its agent, and the turn that is running."""

from __future__ import annotations

import asyncio
import hashlib
import logging
import uuid

from openskydive.protocol.messages import (
    AssistantText,
    ClientMessage,
    CommandResult,
    ErrorCode,
    InputAccepted,
    InputText,
    Platform,
    SafetyDecision,
    SafetyFinished,
    SafetyOutcome,
    SafetyStarted,
    ServerError,
    SessionCreated,
    SessionStart,
    TurnCancel,
    TurnFinished,
    TurnOutcome,
    TurnStarted,
)

from .agent import Agent, AgentHooks, Request
from .model.base import Guardian, Model, ModelError, Verdict
from .remote import DesktopError, Outbox, RemoteDesktop
from .store import EventKind, Store

log = logging.getLogger(__name__)

# Keeps a message below the protocol's limit even if every character needs escaping.
_TEXT_PIECE = 8_000
_CARD_TEXT = 2_000


class Session:
    def __init__(
        self,
        platform: Platform,
        model: Model,
        guardian: Guardian | None,
        store: Store,
        reconnect_seconds: float,
        frame_seconds: float,
        answer_seconds: float,
        step_limit: int,
    ) -> None:
        self.id = uuid.uuid4().hex
        """Secret: whoever knows it can resume the session."""
        self.label = hashlib.sha256(self.id.encode()).hexdigest()[:12]
        """For logs, which may be read by others."""
        self.platform = platform
        self.desktop = RemoteDesktop(model.image_limits, reconnect_seconds, frame_seconds, answer_seconds)
        self._store = store
        hooks = AgentHooks(say=self._say, ask_user=self._ask_user, record=self._record)
        self._agent = Agent(model, guardian, self.desktop, hooks, step_limit, platform)
        self._revision = 0
        self._turn: asyncio.Task[None] | None = None
        self._attempt: asyncio.Task[TurnOutcome] | None = None
        self._last_outcome: TurnOutcome | None = None
        self._closing = False
        self._question: SafetyFinished | None = None
        self._answer: asyncio.Future[bool] | None = None

    # Connection

    def attach(self, outbox: Outbox, resumed: bool) -> None:
        self.desktop.attach(outbox)
        self.desktop.send(
            SessionCreated(
                session_id=self.id,
                resumed=resumed,
                revision=self._revision,
                image_limits=self.desktop.image_limits,
            )
        )
        if self._question is not None:
            self.desktop.send(self._question)
        if resumed and self._turn is None and self._last_outcome is not None:
            # The end of the last turn may have been lost with the connection. The client knows if it was.
            self.desktop.send(TurnFinished(outcome=self._last_outcome))

    def detach(self) -> None:
        self.desktop.detach()

    async def close(self) -> None:
        self._closing = True
        if self._turn is not None:
            self._turn.cancel()
            await asyncio.gather(self._turn, return_exceptions=True)

    async def handle(self, message: ClientMessage) -> None:
        match message:
            case InputText():
                await self._request(message)
            case CommandResult():
                self.desktop.received_result(message)
            case TurnCancel():
                self._agent.drop_requests()
                # Never cancel `_turn` itself: if it has not started yet, its cleanup would not run.
                if self._attempt is not None:
                    self._attempt.cancel()
                elif self._turn is None:
                    self.desktop.send(TurnFinished(outcome=TurnOutcome.CANCELLED))
            case SafetyDecision(check_id=check_id, approved=approved):
                current = self._question is not None and self._question.check_id == check_id
                if current and self._answer is not None and not self._answer.done():
                    self._answer.set_result(approved)
            case SessionStart():
                self.desktop.send(
                    ServerError(code=ErrorCode.INVALID_MESSAGE, message="the session has already started")
                )

    async def _request(self, message: InputText) -> None:
        # A client that reconnects repeats a request it got no answer to.
        if message.revision > self._revision:
            self._revision = message.revision
            await self._record(EventKind.REQUEST, message.text)
            self._agent.add_request(Request(message.revision, message.text))
            if self._answer is not None and not self._answer.done():
                # A new instruction replaces the question that was open.
                self._answer.set_result(False)
            if self._turn is None:
                self._turn = asyncio.create_task(self._work(), name=f"turn-{self.label}")
        self.desktop.send(InputAccepted(revision=message.revision))

    # Turn

    async def _work(self) -> None:
        self.desktop.send(TurnStarted())
        # Stays if Stop comes before the first attempt.
        outcome = TurnOutcome.CANCELLED
        while self._agent.has_requests and not self._closing:
            try:
                self._attempt = asyncio.create_task(self._agent.run_turn())
                outcome = await self._attempt
            except asyncio.CancelledError:
                if self._closing:
                    raise
                self._agent.note_stopped()
                outcome = TurnOutcome.CANCELLED
            except (ModelError, DesktopError) as error:
                log.warning("session %s: %s", self.label, error)
                self._fail(error.code, str(error))
                outcome = TurnOutcome.FAILED
            except Exception:
                log.exception("session %s: the turn failed", self.label)
                self._fail(ErrorCode.INTERNAL, "something went wrong on the server")
                outcome = TurnOutcome.FAILED
            finally:
                self._attempt = None
        # No await between the last check for requests and this, or one could be left waiting.
        self._turn = None
        self._last_outcome = outcome
        self.desktop.send(TurnFinished(outcome=outcome))
        await self._record(EventKind.OUTCOME, outcome)

    def _fail(self, code: ErrorCode, message: str) -> None:
        self.desktop.send(ServerError(code=code, message=message))

    # Hooks of the agent

    def _say(self, text: str, final: bool) -> None:
        for start in range(0, len(text), _TEXT_PIECE):
            self.desktop.send(AssistantText(text=text[start : start + _TEXT_PIECE], final=final))

    async def _record(self, kind: EventKind, body: object) -> None:
        await self._store.add_event(self.id, kind, body)

    async def _ask_user(self, verdict: Verdict) -> bool:
        check_id = uuid.uuid4().hex
        self.desktop.send(SafetyStarted(check_id=check_id))
        self._question = SafetyFinished(
            check_id=check_id,
            outcome=SafetyOutcome.BLOCKED,
            action=verdict.action[:_CARD_TEXT],
            explanation=verdict.explanation[:_CARD_TEXT],
        )
        self._answer = asyncio.get_running_loop().create_future()
        self.desktop.send(self._question)
        try:
            return await self._answer
        finally:
            self._question = self._answer = None
