"""Translates calls of Claude's computer toolset into desktop commands."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from typing import Annotated, Any, Final

from pydantic import BeforeValidator, ConfigDict, Field, TypeAdapter, ValidationError, with_config

from openskydive.protocol.commands import (
    Annotate,
    ButtonDown,
    ButtonUp,
    Click,
    Coordinate,
    Drag,
    HoldKey,
    MouseButton,
    Move,
    Point,
    PressKey,
    ReadCursor,
    Scroll,
    Shape,
    TypeText,
    Wait,
)
from openskydive.protocol.keys import KeyChord, KeyParseError, Modifier

from .base import Action, InvalidAction, Perform, Step, TakeScreenshot, ZoomIn

TOOLSET_TYPE: Final = "computer_toolset_20260801"
TOOLSET_NAME = "computer"


class Member(StrEnum):
    SCREENSHOT = "screenshot"
    ZOOM = "zoom"
    LEFT_CLICK = "left_click"
    RIGHT_CLICK = "right_click"
    MIDDLE_CLICK = "middle_click"
    DOUBLE_CLICK = "double_click"
    TRIPLE_CLICK = "triple_click"
    LEFT_CLICK_DRAG = "left_click_drag"
    LEFT_MOUSE_DOWN = "left_mouse_down"
    LEFT_MOUSE_UP = "left_mouse_up"
    MOUSE_MOVE = "mouse_move"
    CURSOR_POSITION = "cursor_position"
    SCROLL = "scroll"
    KEY = "key"
    HOLD_KEY = "hold_key"
    TYPE = "type"
    WAIT = "wait"
    ANNOTATE = "annotate"
    """Not part of Claude's computer toolset: a tool of its own, also there."""


class ScrollDirection(StrEnum):
    UP = "up"
    DOWN = "down"
    LEFT = "left"
    RIGHT = "right"


def _whole(value: object) -> object:
    """Some models write a pixel as 180.0 or 180.5. It is still a pixel; anything else is refused."""
    return round(value) if isinstance(value, float) else value


_Pixel = Annotated[Coordinate, BeforeValidator(_whole)]
_Pair = tuple[_Pixel, _Pixel]
_Region = tuple[_Pixel, _Pixel, _Pixel, _Pixel]
_Seconds = Annotated[float, Field(ge=0, le=100)]


# One dataclass per input shape; the field names are the tool's. Unknown names are refused: ignoring a
# misnamed `coordinate` would turn a click into a click wherever the cursor happens to be.
_strict = with_config(ConfigDict(extra="forbid"))


@_strict
@dataclass(frozen=True, slots=True)
class _NoInput:
    pass


@_strict
@dataclass(frozen=True, slots=True)
class _ClickInput:
    coordinate: _Pair | None = None
    text: str | None = None


@_strict
@dataclass(frozen=True, slots=True)
class _DragInput:
    start_coordinate: _Pair
    coordinate: _Pair
    text: str | None = None


@_strict
@dataclass(frozen=True, slots=True)
class _MoveInput:
    coordinate: _Pair


@_strict
@dataclass(frozen=True, slots=True)
class _ScrollInput:
    scroll_direction: ScrollDirection
    scroll_amount: Annotated[int, Field(ge=0, le=100)]
    coordinate: _Pair | None = None
    text: str | None = None


@_strict
@dataclass(frozen=True, slots=True)
class _KeyInput:
    text: str
    repeat: Annotated[int, Field(ge=1, le=100)] | None = None


@_strict
@dataclass(frozen=True, slots=True)
class _HoldInput:
    text: str
    duration: _Seconds


@_strict
@dataclass(frozen=True, slots=True)
class _TypeInput:
    text: Annotated[str, Field(min_length=1)]


@_strict
@dataclass(frozen=True, slots=True)
class _WaitInput:
    duration: _Seconds


@_strict
@dataclass(frozen=True, slots=True)
class _AnnotateInput:
    shape: Shape
    start: _Pair | None = None
    end: _Pair | None = None
    text: str | None = None


@_strict
@dataclass(frozen=True, slots=True)
class _ZoomInput:
    region: _Region


def _point(pair: _Pair) -> Point:
    return Point(x=pair[0], y=pair[1])


def _at(pair: _Pair | None) -> Point | None:
    return None if pair is None else _point(pair)


def _modifiers(text: str | None) -> tuple[Modifier, ...]:
    if not text:
        return ()
    chord = KeyChord.parse(text)
    if chord.key is not None:
        raise KeyParseError(text)
    return chord.modifiers


def _milliseconds(seconds: float) -> int:
    return round(seconds * 1_000)


def _click(button: MouseButton, count: int) -> Callable[[_ClickInput], Step]:
    def build(value: _ClickInput) -> Step:
        at, modifiers = _at(value.coordinate), _modifiers(value.text)
        return Step(Click(button=button, count=count, at=at, modifiers=modifiers))

    return build


def _scroll(value: _ScrollInput) -> Step:
    amount = value.scroll_amount
    down, right = {
        ScrollDirection.UP: (-amount, 0),
        ScrollDirection.DOWN: (amount, 0),
        ScrollDirection.LEFT: (0, -amount),
        ScrollDirection.RIGHT: (0, amount),
    }[value.scroll_direction]
    at, modifiers = _at(value.coordinate), _modifiers(value.text)
    return Step(Scroll(down=down, right=right, at=at, modifiers=modifiers))


def _drag(value: _DragInput) -> Step:
    start, end = _point(value.start_coordinate), _point(value.coordinate)
    return Step(Drag(start=start, end=end, modifiers=_modifiers(value.text)))


@dataclass(frozen=True, slots=True)
class _Translation:
    inputs: TypeAdapter[Any]
    build: Callable[[Any], Step]


def _translation(shape: Any, build: Callable[[Any], Step]) -> _Translation:
    return _Translation(TypeAdapter(shape), build)


_STEPS: dict[Member, _Translation] = {
    Member.LEFT_CLICK: _translation(_ClickInput, _click(MouseButton.LEFT, 1)),
    Member.RIGHT_CLICK: _translation(_ClickInput, _click(MouseButton.RIGHT, 1)),
    Member.MIDDLE_CLICK: _translation(_ClickInput, _click(MouseButton.MIDDLE, 1)),
    Member.DOUBLE_CLICK: _translation(_ClickInput, _click(MouseButton.LEFT, 2)),
    Member.TRIPLE_CLICK: _translation(_ClickInput, _click(MouseButton.LEFT, 3)),
    Member.LEFT_CLICK_DRAG: _translation(_DragInput, _drag),
    Member.LEFT_MOUSE_DOWN: _translation(_NoInput, lambda _: Step(ButtonDown())),
    Member.LEFT_MOUSE_UP: _translation(_NoInput, lambda _: Step(ButtonUp())),
    Member.MOUSE_MOVE: _translation(_MoveInput, lambda v: Step(Move(to=_point(v.coordinate)))),
    Member.CURSOR_POSITION: _translation(_NoInput, lambda _: Step(ReadCursor())),
    Member.SCROLL: _translation(_ScrollInput, _scroll),
    Member.KEY: _translation(_KeyInput, lambda v: Step(PressKey(chord=v.text, repeat=v.repeat or 1))),
    Member.HOLD_KEY: _translation(
        _HoldInput, lambda v: Step(HoldKey(chord=v.text, duration_ms=_milliseconds(v.duration)))
    ),
    Member.TYPE: _translation(_TypeInput, lambda v: Step(TypeText(), v.text)),
    Member.WAIT: _translation(_WaitInput, lambda v: Step(Wait(duration_ms=_milliseconds(v.duration)))),
    Member.ANNOTATE: _translation(
        _AnnotateInput,
        lambda v: Step(Annotate(shape=v.shape, start=_at(v.start), end=_at(v.end), text=v.text or "")),
    ),
}
_ZOOM: TypeAdapter[_ZoomInput] = TypeAdapter(_ZoomInput)


_DESCRIPTIONS = {
    Member.SCREENSHOT: "Take a screenshot. All coordinates are pixels of the latest one.",
    Member.ZOOM: "Look closely at a region [left, top, right, bottom] of the screenshot.",
    Member.LEFT_CLICK: "Click at a position, or at the cursor. `text` holds modifier keys such as ctrl.",
    Member.RIGHT_CLICK: "Click with the right button.",
    Member.MIDDLE_CLICK: "Click with the middle button.",
    Member.DOUBLE_CLICK: "Double-click.",
    Member.TRIPLE_CLICK: "Triple-click, which usually selects a line or paragraph.",
    Member.LEFT_CLICK_DRAG: "Drag with the left button from one position to another.",
    Member.LEFT_MOUSE_DOWN: "Press the left button and keep it down.",
    Member.LEFT_MOUSE_UP: "Release the left button.",
    Member.MOUSE_MOVE: "Move the cursor without clicking.",
    Member.CURSOR_POSITION: "Get the position of the cursor.",
    Member.SCROLL: "Scroll by a number of wheel notches.",
    Member.KEY: "Press a key or combination such as Return or ctrl+s.",
    Member.HOLD_KEY: "Hold a key or combination for some seconds.",
    Member.TYPE: "Type text where the keyboard focus is.",
    Member.WAIT: "Wait for some seconds.",
    Member.ANNOTATE: (
        "Draw over the screen for the user to see, to point something out: a `box` (start and end are "
        "opposite corners), an `arrow` from start to end, a `label` with text at start, or `clear` to "
        "remove all drawings. Coordinates are pixels of the latest screenshot. Drawings never reach an "
        "application, and screenshots do not show them."
    ),
}


@dataclass(frozen=True, slots=True)
class ToolDefinition:
    """A member of the toolset written out, for models that do not have it built in."""

    name: str
    description: str
    schema: dict[str, object]


def definitions() -> list[ToolDefinition]:
    inputs = _all_inputs()
    return [ToolDefinition(m.value, _DESCRIPTIONS[m], inputs[m].json_schema()) for m in Member]


def _problem(error: ValueError) -> str:
    if isinstance(error, ValidationError):
        return "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in error.errors())
    return str(error)


class CoordinateScale(StrEnum):
    """How a model writes a point. Claude writes pixels; models trained like Qwen-VL write thousandths
    of the picture's width and height, [0, 0] at the top left and [1000, 1000] at the bottom right."""

    PIXELS = "pixels"
    THOUSANDTHS = "thousandths"
    SQUARE = "square"
    """Thousandths of the picture's longer side on both axes, as if it were padded to a square at the top
    left. Measured with Qwen3.8 served by Groq: its answers fit this within 20 pixels, per-axis
    thousandths put every point too high."""


_THOUSAND = 1_000


def _positions(schema: dict[str, Any]) -> frozenset[str]:
    """Fields holding x, y pairs: arrays of two or four numbers, read from the schema the model was given."""

    def is_position(field: dict[str, Any]) -> bool:
        choices = field.get("anyOf", [field])
        return any(c.get("type") == "array" and len(c.get("prefixItems", ())) in (2, 4) for c in choices)

    return frozenset(name for name, field in schema.get("properties", {}).items() if is_position(field))


def _all_inputs() -> dict[Member, TypeAdapter[Any]]:
    inputs = {member: translation.inputs for member, translation in _STEPS.items()}
    return inputs | {Member.SCREENSHOT: TypeAdapter(_NoInput), Member.ZOOM: _ZOOM}


_POSITIONS: Final = {member: _positions(adapter.json_schema()) for member, adapter in _all_inputs().items()}


def positions(name: str) -> frozenset[str]:
    """The fields of a tool's input that hold positions; none for an unknown tool."""
    try:
        return _POSITIONS[Member(name)]
    except ValueError:
        return frozenset()


def to_pixels(name: str, value: object, width: int, height: int) -> object:
    """Turn the thousandths in a call's positions into pixels of a `width` x `height` picture. Anything
    that is not a list of numbers is left for validation to refuse."""
    try:
        fields = _POSITIONS[Member(name)]
    except ValueError:
        return value
    if not isinstance(value, dict):
        return value
    scaled = dict(value)
    for field in fields & scaled.keys():
        numbers = scaled[field]
        if isinstance(numbers, list) and all(isinstance(n, int | float) for n in numbers):
            scaled[field] = [n * (width if i % 2 == 0 else height) / _THOUSAND for i, n in enumerate(numbers)]
    return scaled


def translate(call_id: str, name: str, value: object) -> Action:
    try:
        member = Member(name)
    except ValueError:
        names = ", ".join(member.value for member in Member)
        return InvalidAction(call_id, f"there is no tool named {name!r}; the tools are: {names}")
    try:
        if member is Member.SCREENSHOT:
            return TakeScreenshot(call_id)
        if member is Member.ZOOM:
            left, top, right, bottom = _ZOOM.validate_python(value).region
            return ZoomIn(call_id, Point(x=left, y=top), Point(x=right, y=bottom))
        translation = _STEPS[member]
        return Perform(call_id, translation.build(translation.inputs.validate_python(value)))
    except ValueError as error:
        return InvalidAction(call_id, _problem(error))
