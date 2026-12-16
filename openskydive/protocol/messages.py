"""JSON text messages. Each direction is one discriminated union, so an unknown message fails to parse."""

from __future__ import annotations

from enum import StrEnum
from typing import Annotated, Final, Literal

from pydantic import Field, TypeAdapter

from .commands import Command, CommandStatus, Point, ReasonCode
from .geometry import ImageLimits
from .wire import wire

PROTOCOL_VERSION: Final = 3
MAX_MESSAGE_BYTES: Final = 64 * 1024
MAX_REQUEST_CHARS: Final = 8_192
# Keeps one delta far below MAX_MESSAGE_BYTES even if every character is escaped.
MAX_DELTA_CHARS: Final = 2_048


class MessageType(StrEnum):
    SESSION_START = "session.start"
    INPUT_TEXT = "input.text"
    TURN_CANCEL = "turn.cancel"
    SAFETY_DECISION = "safety.decision"
    COMMAND_RESULT = "command.result"
    VOICE_END = "voice.end"
    VOICE_HEARD = "voice.heard"
    SESSION_CREATED = "session.created"
    INPUT_ACCEPTED = "input.accepted"
    TURN_STARTED = "turn.started"
    TURN_FINISHED = "turn.finished"
    ASSISTANT_TEXT = "assistant.text"
    COMMAND_BEGIN = "command.begin"
    COMMAND_DELTA = "command.delta"
    COMMAND_READY = "command.ready"
    SAFETY_STARTED = "safety.started"
    SAFETY_FINISHED = "safety.finished"
    FRAME_ACK = "frame.ack"
    ERROR = "error"


class Platform(StrEnum):
    WINDOWS = "windows"
    MACOS = "macos"
    OTHER = "other"


class ErrorCode(StrEnum):
    UNSUPPORTED_VERSION = "unsupported_version"
    INVALID_MESSAGE = "invalid_message"
    TOO_MANY_SESSIONS = "too_many_sessions"
    MODEL_AUTHENTICATION = "model_authentication"
    MODEL_RATE_LIMITED = "model_rate_limited"
    MODEL_UNAVAILABLE = "model_unavailable"
    MODEL_REJECTED = "model_rejected"
    NO_SCREEN = "no_screen"
    INTERNAL = "internal"


class TurnOutcome(StrEnum):
    COMPLETED = "completed"
    CANCELLED = "cancelled"
    DECLINED = "declined"
    REFUSED = "refused"
    STEP_LIMIT = "step_limit"
    FAILED = "failed"


class SafetyOutcome(StrEnum):
    ALLOWED = "allowed"
    BLOCKED = "blocked"


# Client to server


@wire
class SessionStart:
    type: Literal[MessageType.SESSION_START] = MessageType.SESSION_START
    protocol_version: int = PROTOCOL_VERSION
    platform: Platform
    resume_session_id: str | None = None


@wire
class InputText:
    """`revision` grows by one with every request. Commands issued for an older one are stale."""

    type: Literal[MessageType.INPUT_TEXT] = MessageType.INPUT_TEXT
    revision: int = Field(ge=1)
    text: str = Field(min_length=1, max_length=MAX_REQUEST_CHARS)


@wire
class TurnCancel:
    type: Literal[MessageType.TURN_CANCEL] = MessageType.TURN_CANCEL


@wire
class SafetyDecision:
    type: Literal[MessageType.SAFETY_DECISION] = MessageType.SAFETY_DECISION
    check_id: str
    approved: bool


@wire
class CommandResult:
    type: Literal[MessageType.COMMAND_RESULT] = MessageType.COMMAND_RESULT
    command_id: str
    status: CommandStatus
    reason: ReasonCode | None = None
    detail: str | None = Field(default=None, max_length=1_024)
    cursor: Point | None = None
    finished_at_us: int = Field(description="Client clock; compare only with frame capture times.")


@wire
class VoiceEnd:
    """The person stopped speaking. `pieces` audio messages of this revision came before."""

    type: Literal[MessageType.VOICE_END] = MessageType.VOICE_END
    revision: int = Field(ge=1)
    pieces: int = Field(ge=0)


ClientMessage = Annotated[
    SessionStart | InputText | TurnCancel | SafetyDecision | CommandResult | VoiceEnd,
    Field(discriminator="type"),
]


# Server to client


@wire
class SessionCreated:
    type: Literal[MessageType.SESSION_CREATED] = MessageType.SESSION_CREATED
    session_id: str
    resumed: bool
    revision: int
    image_limits: ImageLimits
    speech: bool = False
    """The server turns speech into requests."""


@wire
class VoiceHeard:
    """What the server understood. Empty when it heard no words; otherwise it is request `revision`."""

    type: Literal[MessageType.VOICE_HEARD] = MessageType.VOICE_HEARD
    revision: int
    text: str = Field(max_length=MAX_REQUEST_CHARS)


@wire
class InputAccepted:
    type: Literal[MessageType.INPUT_ACCEPTED] = MessageType.INPUT_ACCEPTED
    revision: int


@wire
class TurnStarted:
    type: Literal[MessageType.TURN_STARTED] = MessageType.TURN_STARTED


@wire
class TurnFinished:
    type: Literal[MessageType.TURN_FINISHED] = MessageType.TURN_FINISHED
    outcome: TurnOutcome


class TextKind(StrEnum):
    ANSWER = "answer"
    """The model's answer to the request."""
    PROGRESS = "progress"
    """What the model wrote between its steps, or a note from the server."""
    THINKING = "thinking"
    """The model's reasoning, as the model's service summarises it."""
    ACTIVITY = "activity"
    """What was done on the desktop: a screenshot taken for the model, a command and how it went."""


@wire
class AssistantText:
    type: Literal[MessageType.ASSISTANT_TEXT] = MessageType.ASSISTANT_TEXT
    text: str
    kind: TextKind


@wire
class CommandBegin:
    """Commands of one batch run in order. When one does not succeed, the rest of the batch is skipped."""

    type: Literal[MessageType.COMMAND_BEGIN] = MessageType.COMMAND_BEGIN
    command_id: str
    batch_id: str
    revision: int
    seen_frame: int = Field(description="Sequence number of the frame the model was looking at.")
    command: Command


@wire
class CommandDelta:
    type: Literal[MessageType.COMMAND_DELTA] = MessageType.COMMAND_DELTA
    command_id: str
    text: str = Field(min_length=1, max_length=MAX_DELTA_CHARS)


@wire
class CommandReady:
    type: Literal[MessageType.COMMAND_READY] = MessageType.COMMAND_READY
    command_id: str


@wire
class SafetyStarted:
    type: Literal[MessageType.SAFETY_STARTED] = MessageType.SAFETY_STARTED
    check_id: str


@wire
class SafetyFinished:
    """A blocked check waits for a `safety.decision` from the user."""

    type: Literal[MessageType.SAFETY_FINISHED] = MessageType.SAFETY_FINISHED
    check_id: str
    outcome: SafetyOutcome
    action: str = ""
    explanation: str = ""


@wire
class FrameAck:
    type: Literal[MessageType.FRAME_ACK] = MessageType.FRAME_ACK
    sequence: int
    needs_keyframe: bool = False


@wire
class ServerError:
    type: Literal[MessageType.ERROR] = MessageType.ERROR
    code: ErrorCode
    message: str
    fatal: bool = False


ServerMessage = Annotated[
    SessionCreated
    | InputAccepted
    | TurnStarted
    | TurnFinished
    | AssistantText
    | CommandBegin
    | CommandDelta
    | CommandReady
    | SafetyStarted
    | SafetyFinished
    | FrameAck
    | VoiceHeard
    | ServerError,
    Field(discriminator="type"),
]


_client: TypeAdapter[ClientMessage] = TypeAdapter(ClientMessage)
_server: TypeAdapter[ServerMessage] = TypeAdapter(ServerMessage)


def schemas() -> dict[str, object]:
    """What each side may send as text, for writing another client or server."""
    return {"client": _client.json_schema(), "server": _server.json_schema()}


def encode_client(message: ClientMessage) -> str:
    return _client.dump_json(message, exclude_none=True).decode()


def decode_client(data: str | bytes) -> ClientMessage:
    """Raises `pydantic.ValidationError` for anything that is not a known, valid message."""
    return _client.validate_json(data)


def encode_server(message: ServerMessage) -> str:
    return _server.dump_json(message, exclude_none=True).decode()


def decode_server(data: str | bytes) -> ServerMessage:
    """Raises `pydantic.ValidationError` for anything that is not a known, valid message."""
    return _server.validate_json(data)
