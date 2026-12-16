"""Models that call Qwen-VL's `computer_use` function in text, as EvoCUA does.

EvoCUA is published to run behind an OpenAI-style chat completions server (vLLM's `serve`), so this
model talks to one at OPENAI_BASE_URL. Each reply is a one-sentence `Action:` and a `<tool_call>` holding JSON such as
`{"name": "computer_use", "arguments": {"action": "left_click", "coordinate": [512, 300]}}`. Positions are
on a 0 to 999 grid over the screenshot. The prompt, the four-step history and the reading of each action
follow EvoCUA's agent (github.com/meituan/EvoCUA, mm_agents/evocua, Apache-2.0), which the published
OSWorld results used.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import logging
import os
import re
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from importlib.metadata import version
from typing import Any

import aiohttp

from openskydive.protocol.commands import (
    ButtonDown,
    ButtonUp,
    Click,
    MouseButton,
    Move,
    Point,
    PressKey,
    Scroll,
    TypeText,
    Wait,
)
from openskydive.protocol.geometry import ImageLimits
from openskydive.protocol.keys import KeyChord, KeyParseError, NamedKey
from openskydive.protocol.messages import ErrorCode, Platform

from .actiontext import ActionTextError, Parsed, png_size
from .base import (
    Action,
    ActionResult,
    Conversation,
    InvalidAction,
    ModelError,
    OnAction,
    OnProgress,
    Perform,
    Reply,
    Step,
    StopKind,
    TakeScreenshot,
    Usage,
)
from .claude import IMAGE_LIMITS, ClaudeSettings
from .toolset import CoordinateScale

log = logging.getLogger(__name__)


_ACTIONS_HELP = """
* `key`: Performs key down presses on the arguments passed in order, then performs key releases in reverse order.
* `key_down`: Press and HOLD the specified key(s) down in order (no release). Use this for stateful holds like \
holding Shift while clicking.
* `key_up`: Release the specified key(s) in reverse order.
* `type`: Type a string of text on the keyboard.
* `mouse_move`: Move the cursor to a specified (x, y) pixel coordinate on the screen.
* `left_click`: Click the left mouse button at a specified (x, y) pixel coordinate on the screen.
* `left_click_drag`: Click and drag the cursor to a specified (x, y) pixel coordinate on the screen.
* `right_click`: Click the right mouse button at a specified (x, y) pixel coordinate on the screen.
* `middle_click`: Click the middle mouse button at a specified (x, y) pixel coordinate on the screen.
* `double_click`: Double-click the left mouse button at a specified (x, y) pixel coordinate on the screen.
* `triple_click`: Triple-click the left mouse button at a specified (x, y) pixel coordinate on the screen.
* `scroll`: Performs a scroll of the mouse scroll wheel.
* `hscroll`: Performs a horizontal scroll (mapped to regular scroll).
* `wait`: Wait specified seconds for the change to happen.
* `terminate`: Terminate the current task and report its completion status.
* `answer`: Answer a question.
"""

_DESCRIPTION = """Use a mouse and keyboard to interact with a computer, and take screenshots.
* This is an interface to a desktop GUI. You must click on desktop icons to start applications.
* Some applications may take time to start or process actions, so you may need to wait and take successive \
screenshots to see the results of your actions. E.g. if you click on Firefox and a window doesn't open, try wait \
and taking another screenshot.
* The screen's resolution is 1000x1000.
* Whenever you intend to move the cursor to click on an element like an icon, you should consult a screenshot to \
determine the coordinates of the element before moving the cursor.
* If you tried clicking on a program or link but it failed to load even after waiting, try adjusting your cursor \
position so that the tip of the cursor visually falls on the element that you want to click.
* Make sure to click any buttons, links, icons, etc with the cursor tip in the center of the element. Don't click \
boxes on their edges unless asked."""

_TOOL = {
    "type": "function",
    "function": {
        "name_for_human": "computer_use",
        "name": "computer_use",
        "description": _DESCRIPTION,
        "parameters": {
            "properties": {
                "action": {
                    "description": _ACTIONS_HELP,
                    "enum": [
                        "key",
                        "type",
                        "mouse_move",
                        "left_click",
                        "left_click_drag",
                        "right_click",
                        "middle_click",
                        "double_click",
                        "triple_click",
                        "scroll",
                        "wait",
                        "terminate",
                        "key_down",
                        "key_up",
                    ],
                    "type": "string",
                },
                "keys": {"description": "Required only by `action=key`.", "type": "array"},
                "text": {"description": "Required only by `action=type`.", "type": "string"},
                "coordinate": {"description": "The x,y coordinates for mouse actions.", "type": "array"},
                "pixels": {"description": "The amount of scrolling.", "type": "number"},
                "time": {"description": "The seconds to wait.", "type": "number"},
                "status": {
                    "description": "The status of the task.",
                    "type": "string",
                    "enum": ["success", "failure"],
                },
            },
            "required": ["action"],
            "type": "object",
        },
        "args_format": "Format the arguments as a JSON object.",
    },
}

SYSTEM = f"""# Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
{json.dumps(_TOOL)}
</tools>

For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML \
tags:
<tool_call>
{{"name": <function-name>, "arguments": <args-json-object>}}
</tool_call>

# Response format

Response format for every step:
1) Action: a short imperative describing what to do in the UI.
2) A single <tool_call>...</tool_call> block containing only the JSON: {{"name": <function-name>, \
"arguments": <args-json-object>}}.

Rules:
- Output exactly in the order: Action, <tool_call>.
- Be brief: one sentence for Action.
- Do not output anything else outside those parts.
- If finishing, use action=terminate in the tool call."""
"""EvoCUA's S2 system prompt with its tool, word for word: the model was trained on it."""

_INSTRUCTION = """
Please generate the next move according to the UI screenshot, instruction and previous actions.

Instruction: {instruction}

Previous actions:
{previous}"""

_REPORT = """The task is over. Instruction: {instruction}

Looking at the screen, tell the user in one or two sentences what the outcome is, in the language of the \
instruction. If the instruction asks a question, answer it. Reply with plain text only."""
"""EvoCUA ends a task with `terminate`, which carries only a status: this one more turn gets words for the
person, such as the answer to a question about the screen."""

_OWN_WINDOW = (
    "(The OpenSkydive window on the screen shows this instruction. It is not part of the task: "
    "do the task in the other applications.)"
)
_GRID = 999
"""EvoCUA reads a position as a point on a 0 to 999 grid over the screenshot."""
_KEPT_TURNS = 4
"""Earlier screenshots and replies sent with each request, as in EvoCUA's evaluation."""
_MAX_NOTCHES = 15
"""PyAutoGUI scrolls by `pixels` wheel clicks; larger requests overshoot a list."""
_DEFAULT_WAIT_S = 5
_USER_AGENT = f"openskydive/{version('openskydive')}"
_TIMEOUT_S = 300.0
_ATTEMPTS = 3
"""Tries for a request the server could not answer (a 5xx or a broken connection), with growing pauses."""
_TOOL_CALL = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
_THINKING = re.compile(r"^.*?</think>", re.DOTALL)
_ACTION_LINE = re.compile(r"^\s*Action:\s*(.+)$", re.MULTILINE | re.IGNORECASE)


def _chord(keys: list[str]) -> str:
    names = [str(key).strip().lower() for key in keys]
    try:
        return str(KeyChord.parse("+".join(names)))
    except KeyParseError as error:
        raise ActionTextError(f"key: {error}") from error


def _typed(text: str) -> tuple[Step, ...]:
    """Lines as typed text, with Enter between them, as EvoCUA's agent presses it."""
    # The model writes escapes such as \\n inside the JSON string; EvoCUA decodes them the same way.
    with contextlib.suppress(UnicodeDecodeError):
        text = text.encode("latin-1", "backslashreplace").decode("unicode_escape")
    steps: list[Step] = []
    for index, line in enumerate(text.split("\n")):
        if index:
            steps.append(Step(PressKey(chord=NamedKey.ENTER.value)))
        if line:
            steps.append(Step(TypeText(), line))
    return tuple(steps)


def grid_point(x: float, y: float, width: int, height: int, scale: CoordinateScale) -> Point:
    """A point the model wrote on its grid, in pixels of the screenshot it saw."""
    across, down = (width, height) if scale is CoordinateScale.THOUSANDTHS else (max(width, height),) * 2
    return Point(
        x=min(max(round(x * across / _GRID), 0), width - 1),
        y=min(max(round(y * down / _GRID), 0), height - 1),
    )


def parse(reply: str, to_screen: Callable[[float, float], Point]) -> Parsed:
    action_match = _ACTION_LINE.search(reply)
    thought = action_match.group(1).strip() if action_match else ""
    call_match = _TOOL_CALL.search(reply)
    if call_match is None:
        raise ActionTextError("the reply has no <tool_call> block")
    try:
        call: dict[str, Any] = json.loads(call_match.group(1))
        arguments: dict[str, Any] = call["arguments"]
        name = str(arguments["action"])
    except (json.JSONDecodeError, KeyError, TypeError) as error:
        raise ActionTextError(f"the tool call is not valid: {call_match.group(1)[:200]!r}") from error

    def point() -> Point:
        value = arguments.get("coordinate")
        if not isinstance(value, list) or len(value) != 2:
            raise ActionTextError(f"{name}: needs coordinate [x, y], got {value!r}")
        try:
            return to_screen(float(value[0]), float(value[1]))
        except (TypeError, ValueError) as error:
            raise ActionTextError(f"{name}: coordinate must be numbers, got {value!r}") from error

    def keys() -> list[str]:
        value = arguments.get("keys")
        return value if isinstance(value, list) else [str(value)] if value else []

    match name:
        case "left_click" | "click":
            at = point() if "coordinate" in arguments else None
            return Parsed(thought, (Step(Click(at=at)),))
        case "right_click":
            return Parsed(thought, (Step(Click(button=MouseButton.RIGHT, at=point())),))
        case "middle_click":
            return Parsed(thought, (Step(Click(button=MouseButton.MIDDLE, at=point())),))
        case "double_click":
            return Parsed(thought, (Step(Click(at=point(), count=2)),))
        case "triple_click":
            return Parsed(thought, (Step(Click(at=point(), count=3)),))
        case "mouse_move":
            return Parsed(thought, (Step(Move(to=point())),))
        case "left_click_drag":  # From where the cursor is.
            end = point()
            return Parsed(thought, (Step(ButtonDown()), Step(Move(to=end)), Step(ButtonUp())))
        case "type":
            text = str(arguments.get("text", ""))
            if not text:
                raise ActionTextError("type: needs text")
            return Parsed(thought, _typed(text))
        case "key":
            names = keys()
            if not names:
                raise ActionTextError("key: needs keys")
            return Parsed(thought, (Step(PressKey(chord=_chord(names))),))
        case "scroll" | "hscroll":
            try:
                amount = round(float(arguments.get("pixels", 0)))
            except (TypeError, ValueError) as error:
                raise ActionTextError(f"{name}: pixels must be a number") from error
            if amount == 0:
                raise ActionTextError(f"{name}: needs pixels, positive for up or left")
            notches = max(-_MAX_NOTCHES, min(_MAX_NOTCHES, -amount))  # PyAutoGUI: positive is up.
            at = point() if "coordinate" in arguments else None
            scroll = Scroll(right=notches, at=at) if name == "hscroll" else Scroll(down=notches, at=at)
            return Parsed(thought, (Step(scroll),))
        case "wait":
            try:
                seconds = float(arguments.get("time", _DEFAULT_WAIT_S))
            except (TypeError, ValueError):
                seconds = _DEFAULT_WAIT_S
            return Parsed(thought, (Step(Wait(duration_ms=round(min(max(seconds, 0), 60) * 1000))),))
        case "answer":
            return Parsed(thought, finished=str(arguments.get("text", "")).strip() or thought)
        case "terminate":
            if str(arguments.get("status", "success")).lower() == "failure":
                return Parsed(thought, finished=f"I could not finish this: {thought}")
            return Parsed(thought, finished=str(arguments.get("answer", "")).strip() or thought)
        case "key_down" | "key_up":
            raise ActionTextError(f"{name} is not supported here; use action=key")
        case _:
            raise ActionTextError(f"there is no action named {name!r}")


_LONGEST_WAIT_S = 90.0
"""The longest `retry-after` waited out; a longer one, as for a daily limit, fails the request."""


def _retry_after(value: str | None) -> float | None:
    """Seconds to wait before trying again, when the server says and it is not too long."""
    try:
        seconds = float(value) if value is not None else None
    except ValueError:
        return None
    return seconds if seconds is not None and 0 <= seconds <= _LONGEST_WAIT_S else None


@dataclass(frozen=True, slots=True)
class ChatEndpoint:
    """An OpenAI-style chat completions server; `base_url` ends with the API version, as in `.../v1`."""

    base_url: str
    api_key: str | None = None

    @classmethod
    def from_environment(cls) -> ChatEndpoint | None:
        base = os.environ.get("OPENAI_BASE_URL")
        return cls(base.rstrip("/"), os.environ.get("OPENAI_API_KEY") or None) if base else None

    async def complete(self, body: dict[str, Any]) -> dict[str, Any]:
        # Some providers (Groq) turn away the HTTP library's default User-Agent.
        headers = {"user-agent": _USER_AGENT}
        if self.api_key:
            headers["authorization"] = f"Bearer {self.api_key}"
        timeout = aiohttp.ClientTimeout(total=_TIMEOUT_S)
        for attempt in range(1, _ATTEMPTS + 1):
            try:
                async with (
                    aiohttp.ClientSession(timeout=timeout) as session,
                    session.post(f"{self.base_url}/chat/completions", json=body, headers=headers) as response,
                ):
                    if response.status < 400:
                        reply: dict[str, Any] = await response.json()
                        return reply
                    detail = (await response.text())[:300]
                    if response.status in (401, 403):
                        raise ModelError(ErrorCode.MODEL_AUTHENTICATION, "the model rejected the credentials")
                    if response.status == 429:
                        wait = _retry_after(response.headers.get("retry-after"))
                        if wait is None or attempt == _ATTEMPTS:
                            raise ModelError(
                                ErrorCode.MODEL_RATE_LIMITED, "the model's rate limit was reached"
                            )
                        log.info("rate limited; trying again in %.0f s", wait)
                        await asyncio.sleep(wait)
                        continue
                    if response.status < 500:
                        raise ModelError(
                            ErrorCode.MODEL_REJECTED, f"the model rejected the request: {detail}"
                        )
                    failure = f"the model server answered {response.status}: {detail}"
            except (aiohttp.ClientError, TimeoutError) as error:
                failure = f"the model server could not be reached: {error}"
            if attempt < _ATTEMPTS:
                await asyncio.sleep(2**attempt)
        raise ModelError(ErrorCode.MODEL_UNAVAILABLE, failure)


def _picture(png: bytes) -> dict[str, Any]:
    return {
        "type": "image_url",
        "image_url": {"url": "data:image/png;base64," + base64.b64encode(png).decode()},
    }


def _words(text: str) -> dict[str, Any]:
    return {"type": "text", "text": text}


@dataclass(slots=True)
class _Turn:
    png: bytes
    reply: str
    action: str


@dataclass(slots=True)
class ComputerUseConversation:
    endpoint: ChatEndpoint
    settings: ClaudeSettings
    scale: CoordinateScale = CoordinateScale.THOUSANDTHS
    requests: list[str] = field(default_factory=list)
    screen: bytes | None = None
    notes: list[str] = field(default_factory=list)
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

    def _messages(self) -> list[dict[str, Any]]:
        """EvoCUA's layout: the instruction and the actions before the kept turns go with the oldest kept
        screenshot; each kept turn is its screenshot and the reply; then the screen now."""
        assert self.screen is not None
        kept = self.history[-_KEPT_TURNS:]
        earlier = self.history[: len(self.history) - len(kept)]
        previous = "\n".join(f"Step {i + 1}: {turn.action}" for i, turn in enumerate(earlier)) or "None"
        instruction = _INSTRUCTION.format(
            instruction="\n".join([*self.requests, _OWN_WINDOW]), previous=previous
        )
        messages: list[dict[str, Any]] = [{"role": "system", "content": [_words(SYSTEM)]}]
        for index, turn in enumerate(kept):
            content = [_picture(turn.png)]
            if index == 0:
                content.append(_words(instruction))
            messages.append({"role": "user", "content": content})
            messages.append({"role": "assistant", "content": [_words(turn.reply)]})
        now = [_picture(self.screen)]
        if not kept:
            now.append(_words(instruction))
        if self.notes:
            now.append(_words("\n".join(self.notes)))
        messages.append({"role": "user", "content": now})
        return messages

    async def _complete(self, messages: list[dict[str, Any]]) -> tuple[str, Usage]:
        answer = await self.endpoint.complete(
            {
                **self.settings.request_options,
                "model": self.settings.model,
                "max_tokens": self.settings.max_tokens,
                "messages": messages,
            }
        )
        try:
            text = str(answer["choices"][0]["message"]["content"] or "").strip()
        except (KeyError, IndexError, TypeError) as error:
            raise ModelError(
                ErrorCode.MODEL_REJECTED, f"the model server sent no reply: {answer!r:.300}"
            ) from error
        counts = answer.get("usage") or {}
        usage = Usage(
            input_tokens=int(counts.get("prompt_tokens", 0)),
            output_tokens=int(counts.get("completion_tokens", 0)),
        )
        return text, usage

    async def _report(self) -> tuple[str, Usage]:
        assert self.screen is not None
        question = _REPORT.format(instruction="\n".join(self.requests))
        text, usage = await self._complete(
            [{"role": "user", "content": [_picture(self.screen), _words(question)]}]
        )
        return _THINKING.sub("", text).strip(), usage

    async def respond(self, on_progress: OnProgress, on_action: OnAction | None = None) -> Reply:
        if self.screen is None:
            return Reply(StopKind.ACTIONS, "", (TakeScreenshot(_call_id()),), Usage())
        width, height = png_size(self.screen)

        def to_screen(x: float, y: float) -> Point:
            return grid_point(x, y, width, height, self.scale)

        text, usage = await self._complete(self._messages())
        self.notes = []
        try:
            parsed = parse(text, to_screen)
        except ActionTextError as error:
            self.history.append(_Turn(self.screen, text, "(an action that could not be read)"))
            problem = InvalidAction(_call_id(), str(error))
            return Reply(StopKind.ACTIONS, "", (problem, TakeScreenshot(_call_id())), usage)
        self.history.append(_Turn(self.screen, text, parsed.thought or "(no description)"))
        if parsed.thought:
            on_progress(parsed.thought)
        if parsed.finished is not None:
            report, more = await self._report()
            return Reply(StopKind.FINISHED, report or parsed.finished, (), _sum(usage, more))
        actions: tuple[Action, ...] = (
            *(Perform(_call_id(), step) for step in parsed.steps),
            TakeScreenshot(_call_id()),
        )
        if on_action is not None:
            for action in actions:
                on_action(action)
        return Reply(StopKind.ACTIONS, "", actions, usage)


def _sum(first: Usage, second: Usage) -> Usage:
    return Usage(
        input_tokens=first.input_tokens + second.input_tokens,
        output_tokens=first.output_tokens + second.output_tokens,
    )


def _call_id() -> str:
    return f"text_{uuid.uuid4().hex[:12]}"


class ComputerUseModel:
    def __init__(
        self,
        endpoint: ChatEndpoint,
        settings: ClaudeSettings,
        scale: CoordinateScale = CoordinateScale.THOUSANDTHS,
    ) -> None:
        if scale is CoordinateScale.PIXELS:
            raise ValueError("computer_use models write points on a grid, not in pixels")
        self._endpoint = endpoint
        self._settings = settings
        self._scale = scale

    @property
    def image_limits(self) -> ImageLimits:
        return IMAGE_LIMITS

    def new_conversation(self, platform: Platform) -> Conversation:
        return ComputerUseConversation(self._endpoint, self._settings, self._scale)
