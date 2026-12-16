"""Models that answer in action text instead of tool calls: the UI-TARS and Seed action space.

Each reply is a thought and one action, such as `click(point='<point>120 340</point>')`. Positions are
pixels of the picture as the model's image processor resized it: sides rounded to multiples of 28 within
a pixel budget. The model sees the screen after every action, so each step ends with a screenshot.
Reference: github.com/bytedance/UI-TARS (codes/ui_tars/prompt.py, action_parser.py), Apache-2.0.
"""

from __future__ import annotations

import ast
import math
import re
import struct
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import StrEnum

import anthropic
from anthropic.types.beta import BetaContentBlockParam, BetaMessageParam

from openskydive.protocol.commands import (
    Click,
    Drag,
    MouseButton,
    Point,
    PressKey,
    Scroll,
    TypeText,
    Wait,
)
from openskydive.protocol.geometry import ImageLimits
from openskydive.protocol.keys import KeyChord, KeyParseError
from openskydive.protocol.messages import Platform

from .base import (
    Action,
    ActionResult,
    Conversation,
    InvalidAction,
    OnAction,
    OnProgress,
    Perform,
    Reply,
    Step,
    StopKind,
    TakeScreenshot,
    Usage,
)
from .claude import IMAGE_LIMITS, ClaudeSettings, _image, _usage, model_errors, text_block

PROMPT = """You are a GUI agent. You are given a task and your action history, with screenshots. You need to \
perform the next action to complete the task.

## Output Format
```
Thought: ...
Action: ...
```

## Action Space

click(point='<point>x1 y1</point>')
left_double(point='<point>x1 y1</point>')
right_single(point='<point>x1 y1</point>')
drag(start_point='<point>x1 y1</point>', end_point='<point>x2 y2</point>')
hotkey(key='ctrl c') # Split keys with a space and use lowercase. Also, do not use more than 3 keys in one \
hotkey action.
type(content='xxx') # Use escape characters \\', \\", and \\n in content part to ensure we can parse the \
content in normal python string format. If you want to submit your input, use \\n at the end of content.
scroll(point='<point>x1 y1</point>', direction='down or up or right or left') # Show more information on \
the `direction` side.
wait() #Sleep for 5s and take a screenshot to check for any changes.
finished(content='xxx') # Use escape characters \\', \\", and \\n in content part to ensure we can parse \
the content in normal python string format.


## Note
- Use {language} in `Thought` part.
- Write a small plan and finally summarize your next action (with its target element) in one sentence in \
`Thought` part.

## User Instruction
{instruction}
"""
"""ByteDance's COMPUTER_USE_DOUBAO prompt, word for word: the model was trained on it."""

_PATCH = 28
_MIN_PIXELS = 100 * _PATCH * _PATCH
_MAX_PIXELS = 16384 * _PATCH * _PATCH
"""The image processor's limits, from ByteDance's action parser."""
_SCROLL_NOTCHES = 5
"""What ByteDance's parser turns one scroll into."""
_WAIT_MS = 5_000
"""`wait()` is documented as five seconds."""
_KEPT_PICTURES = 5
"""Screenshots kept in the history; ByteDance's OSWorld agent keeps five."""
_OWN_WINDOW = (
    "(The OpenSkydive window on the screen shows this instruction. It is not part of the task: "
    "do the task in the other applications.)"
)
"""Without it the model took the window for the app to work in and typed the instruction into it."""
_PNG_SIZE = struct.Struct(">II")
_ACTION = re.compile(r"Action:\s*(.+)", re.DOTALL)
_THOUGHT = re.compile(r"Thought:\s*(.+?)(?=\s*Action:|\Z)", re.DOTALL)
_NUMBERS = re.compile(r"-?\d+(?:\.\d+)?")


class Language(StrEnum):
    ENGLISH = "English"
    KOREAN = "Korean"


def smart_resize(width: int, height: int) -> tuple[int, int]:
    """The size the model saw a `width` x `height` picture at (Qwen2.5-VL's processor)."""
    w_bar = max(_PATCH, round(width / _PATCH) * _PATCH)
    h_bar = max(_PATCH, round(height / _PATCH) * _PATCH)
    if w_bar * h_bar > _MAX_PIXELS:
        beta = math.sqrt(width * height / _MAX_PIXELS)
        w_bar = math.floor(width / beta / _PATCH) * _PATCH
        h_bar = math.floor(height / beta / _PATCH) * _PATCH
    elif w_bar * h_bar < _MIN_PIXELS:
        beta = math.sqrt(_MIN_PIXELS / (width * height))
        w_bar = math.ceil(width * beta / _PATCH) * _PATCH
        h_bar = math.ceil(height * beta / _PATCH) * _PATCH
    return w_bar, h_bar


class ActionTextError(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class Parsed:
    thought: str
    steps: tuple[Step, ...] = ()
    finished: str | None = None
    """Set for `finished(...)`: the answer for the person."""


def _call(text: str) -> tuple[str, dict[str, str]]:
    """`name(key='value', ...)` as Python reads it, so escapes in typed text come out right."""
    try:
        node = ast.parse(text.strip(), mode="eval").body
    except SyntaxError as error:
        raise ActionTextError(f"not an action: {text.strip()[:200]!r}") from error
    if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name) or node.args:
        raise ActionTextError(f"not an action: {text.strip()[:200]!r}")
    arguments: dict[str, str] = {}
    for keyword in node.keywords:
        if keyword.arg is None or not isinstance(keyword.value, ast.Constant):
            raise ActionTextError(f"not an action: {text.strip()[:200]!r}")
        arguments[keyword.arg] = str(keyword.value.value)
    return node.func.id, arguments


def parse(reply: str, to_screen: Callable[[float, float], Point]) -> Parsed:
    """One reply. `to_screen` turns a position the model wrote into a screenshot pixel."""
    thought_match = _THOUGHT.search(reply)
    thought = thought_match.group(1).strip() if thought_match else ""
    action_match = _ACTION.search(reply)
    if action_match is None:
        raise ActionTextError("the reply has no `Action:` line")
    name, arguments = _call(action_match.group(1).strip().split("\n\n")[0])

    def point(key: str) -> Point:
        numbers = [float(n) for n in _NUMBERS.findall(arguments.get(key, ""))]
        if len(numbers) == 4:  # A box: its centre.
            numbers = [(numbers[0] + numbers[2]) / 2, (numbers[1] + numbers[3]) / 2]
        if len(numbers) != 2:
            raise ActionTextError(f"{name}: {key} needs a point, got {arguments.get(key)!r}")
        return to_screen(numbers[0], numbers[1])

    def where(*keys: str) -> str:
        found = next((k for k in keys if k in arguments), None)
        if found is None:
            raise ActionTextError(f"{name}: needs {keys[0]}")
        return found

    match name:
        case "click" | "left_single":
            return Parsed(thought, (Step(Click(at=point(where("point", "start_box")))),))
        case "left_double":
            return Parsed(thought, (Step(Click(at=point(where("point", "start_box")), count=2)),))
        case "right_single":
            at = point(where("point", "start_box"))
            return Parsed(thought, (Step(Click(button=MouseButton.RIGHT, at=at)),))
        case "drag" | "select":
            start = point(where("start_point", "start_box"))
            return Parsed(thought, (Step(Drag(start=start, end=point(where("end_point", "end_box")))),))
        case "hotkey":
            try:
                chord = KeyChord.parse("+".join(arguments.get("key", "").split()))
            except KeyParseError as error:
                raise ActionTextError(f"hotkey: {error}") from error
            return Parsed(thought, (Step(PressKey(chord=str(chord))),))
        case "type":
            content = arguments.get("content", "")
            if not content:
                raise ActionTextError("type: needs content")
            return Parsed(thought, (Step(TypeText(), content),))
        case "scroll":
            direction = arguments.get("direction", "")
            down, right = {
                "down": (_SCROLL_NOTCHES, 0),
                "up": (-_SCROLL_NOTCHES, 0),
                "right": (0, _SCROLL_NOTCHES),
                "left": (0, -_SCROLL_NOTCHES),
            }.get(direction, (0, 0))
            if not (down or right):
                raise ActionTextError(f"scroll: unknown direction {direction!r}")
            key = next((k for k in ("point", "start_box") if k in arguments), None)
            return Parsed(thought, (Step(Scroll(down=down, right=right, at=point(key) if key else None)),))
        case "wait":
            return Parsed(thought, (Step(Wait(duration_ms=_WAIT_MS)),))
        case "finished":
            return Parsed(thought, finished=arguments.get("content", "").strip())
        case _:
            raise ActionTextError(f"there is no action named {name!r}")


def _png_size(png: bytes) -> tuple[int, int]:
    width, height = _PNG_SIZE.unpack_from(png, 16)
    return width, height


@dataclass(slots=True)
class _Turn:
    png: bytes
    reply: str


@dataclass(slots=True)
class ActionTextConversation:
    client: anthropic.AsyncAnthropic
    settings: ClaudeSettings
    language: Language
    requests: list[str] = field(default_factory=list)
    screen: bytes | None = None
    notes: list[str] = field(default_factory=list)
    """What happened since the last reply that the next screenshot does not show: failures, stops."""
    history: list[_Turn] = field(default_factory=list)

    @property
    def wants_screen(self) -> bool:
        return True

    def add_request(self, text: str) -> None:
        self.requests.append(text)

    def add_screen(self, png: bytes) -> None:
        self.screen = png

    def note_stopped(self) -> None:
        self.requests.append("(The user stopped the task above. Do not continue it unless they ask again.)")

    def add_results(self, results: list[ActionResult]) -> None:
        for result in results:
            if result.png is not None:
                self.screen = result.png
            elif result.failed:
                self.notes.append(f"Your last action failed: {result.text}")

    def _messages(self) -> list[BetaMessageParam]:
        """The prompt, then each earlier screenshot (the latest few) and reply, then the screen now."""
        assert self.screen is not None
        instruction = PROMPT.format(
            language=self.language.value, instruction="\n".join([*self.requests, _OWN_WINDOW])
        )
        messages: list[BetaMessageParam] = []
        asking: list[BetaContentBlockParam] = [text_block(instruction)]
        pictured = len(self.history) - (_KEPT_PICTURES - 1)
        for index, turn in enumerate(self.history):
            if index >= pictured:
                asking.append(_image(turn.png))
            messages.append({"role": "user", "content": asking})
            messages.append({"role": "assistant", "content": [text_block(turn.reply)]})
            asking = []
        asking.append(_image(self.screen))
        if self.notes:
            asking.append(text_block("\n".join(self.notes)))
        messages.append({"role": "user", "content": asking})
        return messages

    async def respond(self, on_progress: OnProgress, on_action: OnAction | None = None) -> Reply:
        if self.screen is None:
            return Reply(StopKind.ACTIONS, "", (TakeScreenshot(_call_id()),), Usage())
        width, height = _png_size(self.screen)
        seen_width, seen_height = smart_resize(width, height)

        def to_screen(x: float, y: float) -> Point:
            px = min(max(round(x * width / seen_width), 0), width - 1)
            py = min(max(round(y * height / seen_height), 0), height - 1)
            return Point(x=px, y=py)

        with model_errors():
            async with self.client.beta.messages.stream(
                model=self.settings.model,
                max_tokens=self.settings.max_tokens,
                messages=self._messages(),
                extra_body=dict(self.settings.request_options),
            ) as stream:
                message = await stream.get_final_message()
        text = "".join(block.text for block in message.content if block.type == "text").strip()
        self.history.append(_Turn(self.screen, text))
        self.notes = []
        usage = _usage(message)
        try:
            parsed = parse(text, to_screen)
        except ActionTextError as error:
            call_id = _call_id()
            return Reply(
                StopKind.ACTIONS, "", (InvalidAction(call_id, str(error)), TakeScreenshot(_call_id())), usage
            )
        if parsed.thought:
            on_progress(parsed.thought)
        if parsed.finished is not None:
            return Reply(StopKind.FINISHED, parsed.finished or parsed.thought, (), usage)
        actions: tuple[Action, ...] = (
            *(Perform(_call_id(), step) for step in parsed.steps),
            TakeScreenshot(_call_id()),
        )
        if on_action is not None:
            for action in actions:
                on_action(action)
        return Reply(StopKind.ACTIONS, "", actions, usage)


def _call_id() -> str:
    return f"text_{uuid.uuid4().hex[:12]}"


class ActionTextModel:
    def __init__(
        self,
        client: anthropic.AsyncAnthropic,
        settings: ClaudeSettings,
        language: Language = Language.ENGLISH,
    ) -> None:
        self._client = client
        self._settings = settings
        self._language = language

    @property
    def image_limits(self) -> ImageLimits:
        return IMAGE_LIMITS

    def new_conversation(self, platform: Platform) -> Conversation:
        return ActionTextConversation(self._client, self._settings, self._language)
