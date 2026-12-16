"""What the agent needs from a model, free of any provider's types."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol

from openskydive.protocol.commands import Command, Point
from openskydive.protocol.geometry import ImageLimits
from openskydive.protocol.messages import ErrorCode, Platform


@dataclass(frozen=True, slots=True)
class Step:
    """One desktop command, with the characters to type if it is a `TypeText`."""

    command: Command
    text: str = ""


@dataclass(frozen=True, slots=True)
class TakeScreenshot:
    call_id: str


@dataclass(frozen=True, slots=True)
class ZoomIn:
    call_id: str
    top_left: Point
    bottom_right: Point


@dataclass(frozen=True, slots=True)
class Perform:
    call_id: str
    step: Step


@dataclass(frozen=True, slots=True)
class InvalidAction:
    """The model asked for something that cannot be expressed as a command."""

    call_id: str
    problem: str


Action = TakeScreenshot | ZoomIn | Perform | InvalidAction


@dataclass(frozen=True, slots=True)
class Screenshot:
    """`sequence` names the video frame the picture came from."""

    sequence: int
    png: bytes


@dataclass(frozen=True, slots=True)
class ActionResult:
    call_id: str
    text: str = ""
    png: bytes | None = None
    failed: bool = False


class StopKind(StrEnum):
    ACTIONS = "actions"
    FINISHED = "finished"
    REFUSED = "refused"
    TRUNCATED = "truncated"


@dataclass(frozen=True, slots=True)
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0


@dataclass(frozen=True, slots=True)
class Reply:
    stop: StopKind
    text: str
    actions: tuple[Action, ...]
    usage: Usage


class ModelError(RuntimeError):
    def __init__(self, code: ErrorCode, message: str) -> None:
        super().__init__(message)
        self.code = code


OnProgress = Callable[[str], None]
OnAction = Callable[["Action"], None]


class Conversation(Protocol):
    """One growing history. Earlier entries are never edited."""

    def add_request(self, text: str) -> None: ...

    @property
    def wants_screen(self) -> bool:
        """Show it the screen with every new request, so it need not ask for a screenshot first."""
        ...

    def add_screen(self, png: bytes) -> None:
        """The screen as the requests just added found it. Positions refer to it, as to a screenshot."""
        ...

    def note_stopped(self) -> None:
        """The person stopped the task, so what they asked for before no longer stands."""
        ...

    def add_results(self, results: list[ActionResult]) -> None:
        """Exactly one result for every action of the last reply."""
        ...

    async def respond(self, on_progress: OnProgress, on_action: OnAction | None = None) -> Reply:
        """Ask for the next reply. If this is cancelled or fails, the history stays as it was.

        `on_action` gets each call as soon as it is complete, while the model is still writing the rest,
        so it can run early. The reply lists the same calls again; if the reply is not `ACTIONS` in the
        end, the history does not hold them, and the model does not know that any of them ran.
        """
        ...


@dataclass(frozen=True, slots=True)
class SafetyQuestion:
    requests: tuple[str, ...]
    """Everything the person asked for or approved in this conversation, oldest first."""
    steps: tuple[Step, ...]
    screenshot: Screenshot
    done: tuple[Step, ...] = ()
    """Earlier steps of the same reply, already run: typed text, say, that a key is about to submit."""


@dataclass(frozen=True, slots=True)
class Verdict:
    allowed: bool
    action: str
    explanation: str


class Guardian(Protocol):
    async def judge(self, question: SafetyQuestion) -> Verdict: ...


class Model(Protocol):
    @property
    def image_limits(self) -> ImageLimits: ...

    def new_conversation(self, platform: Platform) -> Conversation: ...
