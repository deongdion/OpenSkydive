"""What the server may ask the client's desktop to do."""

from __future__ import annotations

from enum import StrEnum
from typing import Annotated, Literal

from pydantic import Field, field_validator, model_validator

from .keys import KeyChord, KeyParseError, Modifier
from .wire import wire

Coordinate = Annotated[int, Field(ge=0, le=32_768)]
DurationMs = Annotated[int, Field(ge=0, le=100_000)]


class MouseButton(StrEnum):
    LEFT = "left"
    RIGHT = "right"
    MIDDLE = "middle"


class InputDevice(StrEnum):
    POINTER = "pointer"
    KEYBOARD = "keyboard"
    NONE = "none"


@wire
class Point:
    x: Coordinate
    y: Coordinate


class CommandKind(StrEnum):
    MOVE = "move"
    CLICK = "click"
    DRAG = "drag"
    BUTTON_DOWN = "button_down"
    BUTTON_UP = "button_up"
    SCROLL = "scroll"
    KEY = "key"
    HOLD = "hold"
    TEXT = "text"
    WAIT = "wait"
    INSPECT = "inspect"
    CURSOR = "cursor"
    ANNOTATE = "annotate"


@wire
class _Command:
    @property
    def device(self) -> InputDevice:
        return InputDevice.NONE

    @property
    def can_change_state(self) -> bool:
        """Whether the command can do something in an application, rather than only look or point."""
        return False


@wire
class _PointerCommand(_Command):
    @property
    def device(self) -> InputDevice:
        return InputDevice.POINTER

    @property
    def can_change_state(self) -> bool:
        return True


def _check_chord(value: str) -> str:
    try:
        KeyChord.parse(value)
    except KeyParseError as error:
        raise ValueError(str(error)) from error
    return value


@wire
class _KeyboardCommand(_Command):
    @property
    def device(self) -> InputDevice:
        return InputDevice.KEYBOARD

    @property
    def can_change_state(self) -> bool:
        return True


@wire
class Move(_Command):
    kind: Literal[CommandKind.MOVE] = CommandKind.MOVE
    to: Point

    @property
    def device(self) -> InputDevice:
        return InputDevice.POINTER


@wire
class Click(_PointerCommand):
    kind: Literal[CommandKind.CLICK] = CommandKind.CLICK
    button: MouseButton = MouseButton.LEFT
    count: int = Field(default=1, ge=1, le=3)
    at: Point | None = None
    modifiers: tuple[Modifier, ...] = ()


@wire
class Drag(_PointerCommand):
    kind: Literal[CommandKind.DRAG] = CommandKind.DRAG
    start: Point
    end: Point
    modifiers: tuple[Modifier, ...] = ()


@wire
class ButtonDown(_PointerCommand):
    kind: Literal[CommandKind.BUTTON_DOWN] = CommandKind.BUTTON_DOWN
    button: MouseButton = MouseButton.LEFT


@wire
class ButtonUp(_PointerCommand):
    kind: Literal[CommandKind.BUTTON_UP] = CommandKind.BUTTON_UP
    button: MouseButton = MouseButton.LEFT


@wire
class Scroll(_PointerCommand):
    """Wheel notches. Positive `down` scrolls toward the end of the page, positive `right` to the right."""

    kind: Literal[CommandKind.SCROLL] = CommandKind.SCROLL
    down: int = Field(default=0, ge=-100, le=100)
    right: int = Field(default=0, ge=-100, le=100)
    at: Point | None = None
    modifiers: tuple[Modifier, ...] = ()

    @property
    def can_change_state(self) -> bool:
        # With a modifier the wheel zooms, switches tabs or changes values rather than moving the view.
        return bool(self.modifiers)


@wire
class PressKey(_KeyboardCommand):
    kind: Literal[CommandKind.KEY] = CommandKind.KEY
    chord: str
    repeat: int = Field(default=1, ge=1, le=100)

    _chord = field_validator("chord")(_check_chord)


@wire
class HoldKey(_KeyboardCommand):
    kind: Literal[CommandKind.HOLD] = CommandKind.HOLD
    chord: str
    duration_ms: DurationMs

    _chord = field_validator("chord")(_check_chord)


@wire
class TypeText(_KeyboardCommand):
    """The characters follow in `delta` updates and are typed as they arrive."""

    kind: Literal[CommandKind.TEXT] = CommandKind.TEXT


@wire
class Wait(_Command):
    kind: Literal[CommandKind.WAIT] = CommandKind.WAIT
    duration_ms: DurationMs


@wire
class Inspect(_Command):
    """Return the region at the display's own resolution, without video compression."""

    kind: Literal[CommandKind.INSPECT] = CommandKind.INSPECT
    top_left: Point
    bottom_right: Point


@wire
class ReadCursor(_Command):
    kind: Literal[CommandKind.CURSOR] = CommandKind.CURSOR


class Shape(StrEnum):
    BOX = "box"
    """`start` and `end` are opposite corners."""
    ARROW = "arrow"
    """From `start` to `end`, which the head points at."""
    LABEL = "label"
    """`text` written at `start`."""
    CLEAR = "clear"
    """Remove everything drawn so far."""


MAX_LABEL_CHARS = 200


@wire
class Annotate(_Command):
    """Draw over the screen for the person to see. It does not reach any application, and screenshots
    leave it out, so the model sees the screen as it is."""

    kind: Literal[CommandKind.ANNOTATE] = CommandKind.ANNOTATE
    shape: Shape
    start: Point | None = None
    end: Point | None = None
    text: Annotated[str, Field(max_length=MAX_LABEL_CHARS)] = ""

    @model_validator(mode="after")
    def _complete(self) -> Annotate:
        needed = {
            Shape.BOX: ("start", "end"),
            Shape.ARROW: ("start", "end"),
            Shape.LABEL: ("start", "text"),
            Shape.CLEAR: (),
        }[self.shape]
        missing = [name for name in needed if not getattr(self, name)]
        if missing:
            raise ValueError(f"a {self.shape.value} needs {' and '.join(missing)}")
        return self


Command = Annotated[
    Move
    | Click
    | Drag
    | ButtonDown
    | ButtonUp
    | Scroll
    | PressKey
    | HoldKey
    | TypeText
    | Wait
    | Inspect
    | ReadCursor
    | Annotate,
    Field(discriminator="kind"),
]


class CommandStatus(StrEnum):
    SUCCEEDED = "succeeded"
    SKIPPED = "skipped"
    INTERRUPTED = "interrupted"
    FAILED = "failed"


class ReasonCode(StrEnum):
    STALE_CONTEXT = "stale_context"
    BATCH_ABORTED = "batch_aborted"
    USER_INPUT = "user_input"
    STOPPED = "stopped"
    PROTECTED_WINDOW = "protected_window"
    OUT_OF_BOUNDS = "out_of_bounds"
    EXECUTION_FAILED = "execution_failed"
    CONNECTION_LOST = "connection_lost"
    NO_ANSWER = "no_answer"
    """Set by the server when the client did not report a result in time."""
