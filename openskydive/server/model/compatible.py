"""Other models behind an Anthropic-style Messages API.

Such services know neither Claude's computer toolset nor its server-side features. The same tools are sent
as ordinary definitions, old screenshots are removed here, and the safety verdict is read from a tool call.
"""

from __future__ import annotations

import dataclasses
import json
import re
import struct
from contextlib import AbstractAsyncContextManager
from enum import StrEnum

import anthropic
from anthropic.lib.streaming import BetaAsyncMessageStream
from anthropic.types.beta import (
    BetaContentBlockParam,
    BetaImageBlockParam,
    BetaMessage,
    BetaMessageParam,
    BetaTextBlockParam,
    BetaToolParam,
    BetaToolResultBlockParam,
    BetaToolUseBlock,
)
from pydantic import ValidationError

from openskydive.protocol.messages import Platform

from .base import (
    Action,
    ActionResult,
    Conversation,
    InvalidAction,
    OnAction,
    OnProgress,
    Reply,
    SafetyQuestion,
    Usage,
    Verdict,
)
from .claude import (
    VERDICT_SCHEMA,
    ClaudeConversation,
    ClaudeGuardian,
    ClaudeModel,
    ClaudeSettings,
    _image,
    _usage,
    model_errors,
    plain_result,
    read_verdict,
    text_block,
)
from .toolset import CoordinateScale, Member, definitions, positions, to_pixels, translate

# Claude's computer-use guide: prune in batches, keep the last three screenshots, stay at 20 or fewer.
_MOST_PICTURES = 20
_KEPT_PICTURES = 3
# Now and then a model answers in prose; asking again is quicker than interrupting the person.
_VERDICT_ATTEMPTS = 2
_REMOVED = "[An older screenshot was here.]"
_MOST_EXCHANGES = 100
_KEPT_EXCHANGES = 50
"""Without compaction the text of every step stays in the history. Past `_MOST_EXCHANGES` replies the
oldest are dropped down to `_KEPT_EXCHANGES`, in one go so the cached prefix is not broken every turn.
An assumption, not a measurement: a step's text is a few hundred tokens, so this stays far below the
context of any model that takes screenshots."""
_PNG_SIZE = struct.Struct(">II")
"""Width and height, at byte 16 of every PNG (the IHDR chunk comes first)."""
_SCALES = {
    CoordinateScale.PIXELS: "",
    CoordinateScale.THOUSANDTHS: "\n\nWrite every position as thousandths of the latest screenshot's "
    "width and height: [0, 0] is its top left corner and [1000, 1000] its bottom right.",
}
_FENCE = re.compile(r"\A```(?:json)?\s*(.*?)\s*```\Z", re.DOTALL)

_TOOLS: list[BetaToolParam] = [
    {"name": t.name, "description": t.description, "input_schema": t.schema} for t in definitions()
]


class Targeting(StrEnum):
    """Who turns "the Save button" into a position."""

    POSITIONS = "positions"
    """The model writes positions in its calls, as Claude does."""
    DESCRIPTIONS = "descriptions"
    """The model names what to point at; a second request, with the screenshot, asks where that is. For
    models that locate a named thing well but do not plan in positions."""


_DESCRIBE = (
    "\n\nWhere a tool takes a position, write what to point at as you see it on the screen, in a few "
    "words, such as 'the Save button' or 'the text field next to Name'."
)


def _described(tool: BetaToolParam) -> BetaToolParam | None:
    fields = positions(tool["name"])
    if not fields:
        return tool
    schema = json.loads(json.dumps(tool["input_schema"]))
    properties = schema["properties"]
    for name in fields:
        if "prefixItems" in properties[name] and len(properties[name]["prefixItems"]) == 4:
            return None  # A region has no single thing to name.
        optional = "anyOf" in properties[name]
        text = {"type": "string", "description": "what to point at, as seen on the screen"}
        properties[name] = {"anyOf": [text, {"type": "null"}]} if optional else text
    return {**tool, "input_schema": schema}


_DESCRIBED_TOOLS = [d for d in map(_described, _TOOLS) if d is not None]
_POINT_TOOL: BetaToolParam = {
    "name": "point",
    "description": "Give the position of the thing asked for.",
    "input_schema": {
        "type": "object",
        "properties": {
            "coordinate": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2}
        },
        "required": ["coordinate"],
    },
}
_POINT_SCALES = {
    CoordinateScale.PIXELS: "Answer in pixels of this screenshot.",
    CoordinateScale.THOUSANDTHS: "Answer in thousandths of its width and height: [0, 0] is the top left "
    "corner, [1000, 1000] the bottom right.",
}
_NUMBERS = re.compile(r"(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)")
_PENDING = "located after the reply"
_VERDICT_TOOL: BetaToolParam = {
    "name": "verdict",
    "description": "Report your decision.",
    "input_schema": VERDICT_SCHEMA,
}


def _result_text(block: BetaToolResultBlockParam) -> str:
    content = block.get("content", "")
    if isinstance(content, str):
        return content or "done"
    texts = [part["text"] for part in content if part["type"] == "text"]
    return " ".join(texts) or "done"


def _png_size(png: bytes) -> tuple[int, int]:
    width, height = _PNG_SIZE.unpack_from(png, 16)
    return width, height


def _plus(a: Usage, b: Usage) -> Usage:
    return Usage(*(x + y for x, y in zip(dataclasses.astuple(a), dataclasses.astuple(b), strict=True)))


def _read_point(message: BetaMessage) -> tuple[float, float] | None:
    for block in message.content:
        if block.type == "tool_use" and isinstance(block.input, dict):
            pair = block.input.get("coordinate")
            if isinstance(pair, list) and len(pair) == 2 and all(isinstance(n, int | float) for n in pair):
                return pair[0], pair[1]
    # Some models answer in prose despite `tool_choice`; the first pair of numbers is the position.
    text = " ".join(block.text for block in message.content if block.type == "text")
    found = _NUMBERS.search(text)
    return (float(found.group(1)), float(found.group(2))) if found else None


class CompatibleConversation(ClaudeConversation):
    def __init__(
        self,
        client: anthropic.AsyncAnthropic,
        settings: ClaudeSettings,
        platform: Platform,
        scale: CoordinateScale,
        targeting: Targeting = Targeting.POSITIONS,
        attach_screen: bool = False,
    ) -> None:
        super().__init__(client, settings, platform)
        self._attach_screen = attach_screen
        described = targeting is Targeting.DESCRIPTIONS
        self._system += _DESCRIBE if described else _SCALES[scale]
        self._tools = _DESCRIBED_TOOLS if described else _TOOLS
        self._scale = scale
        self._targeting = targeting
        self._screen: bytes | None = None
        """The latest screenshot, which positions refer to. A zoomed picture does not change it."""
        self._size: tuple[int, int] | None = None
        self._zooms: set[str] = set()
        self._pending: dict[str, BetaToolUseBlock] = {}
        """Calls naming what to point at, located once the reply is complete."""

    @property
    def wants_screen(self) -> bool:
        return self._attach_screen

    def add_screen(self, png: bytes) -> None:
        self._seen(png)
        super().add_screen(png)

    def _seen(self, png: bytes) -> None:
        self._screen = png
        if self._scale is CoordinateScale.THOUSANDTHS or self._targeting is Targeting.DESCRIPTIONS:
            self._size = _png_size(png)

    def add_results(self, results: list[ActionResult]) -> None:
        for result in results:
            if result.png is not None and result.call_id not in self._zooms:
                self._seen(result.png)
        super().add_results(results)

    async def respond(self, on_progress: OnProgress, on_action: OnAction | None = None) -> Reply:
        if self._targeting is Targeting.POSITIONS:
            return await super().respond(on_progress, on_action)
        reply = await super().respond(on_progress)
        actions, usage = [], reply.usage
        for action in reply.actions:
            block = self._pending.pop(action.call_id, None) if isinstance(action, InvalidAction) else None
            if block is None:
                actions.append(action)
                continue
            located, spent = await self._locate(block)
            usage = _plus(usage, spent)
            actions.append(located)
        self._pending.clear()
        return dataclasses.replace(reply, actions=tuple(actions), usage=usage)

    async def _locate(self, block: BetaToolUseBlock) -> tuple[Action, Usage]:
        """Ask where each named thing is on the latest screenshot, then translate the call."""
        value = dict(block.input) if isinstance(block.input, dict) else {}
        spent = Usage()
        for field in positions(block.name) & value.keys():
            target = value[field]
            if not isinstance(target, str):
                continue
            if self._screen is None or self._size is None:
                return InvalidAction(block.id, "take a screenshot first"), spent
            message = await self._point(target)
            spent = _plus(spent, _usage(message))
            point = _read_point(message)
            if point is None:
                return InvalidAction(block.id, f"could not find {target!r} on the screen"), spent
            value[field] = list(point)
        if self._scale is CoordinateScale.THOUSANDTHS and self._size is not None:
            return translate(block.id, block.name, to_pixels(block.name, value, *self._size)), spent
        return translate(block.id, block.name, value), spent

    async def _point(self, target: str) -> BetaMessage:
        assert self._screen is not None
        question = f"Where on this screenshot is: {target}\n{_POINT_SCALES[self._scale]}"
        with model_errors():
            async with self._client.beta.messages.stream(
                model=self._settings.model,
                max_tokens=self._settings.max_tokens,
                messages=[{"role": "user", "content": [_image(self._screen), text_block(question)]}],
                tools=[_POINT_TOOL],
                tool_choice={"type": "tool", "name": _POINT_TOOL["name"]},
                extra_body=dict(self._settings.request_options),
            ) as stream:
                return await stream.get_final_message()

    def _translate(self, block: BetaToolUseBlock) -> Action:
        if block.name == Member.ZOOM:
            self._zooms.add(block.id)
        if self._targeting is Targeting.DESCRIPTIONS and positions(block.name):
            self._pending[block.id] = block
            return InvalidAction(block.id, _PENDING)
        value: object = block.input
        if self._scale is CoordinateScale.THOUSANDTHS and self._size is not None:
            value = to_pixels(block.name, value, *self._size)
        return translate(block.id, block.name, value)

    def _result(self, result: ActionResult) -> BetaToolResultBlockParam:
        return plain_result(result)

    def _stream(
        self, messages: list[BetaMessageParam]
    ) -> AbstractAsyncContextManager[BetaAsyncMessageStream[None]]:
        return self._client.beta.messages.stream(
            model=self._settings.model,
            max_tokens=self._settings.max_tokens,
            system=self._system,
            messages=messages,
            tools=self._tools,
            extra_body=dict(self._settings.request_options),
        )

    def _report_thinking(self, thinking: str, on_progress: OnProgress) -> None:
        """Only Claude can be asked for progress notes. Here it is raw reasoning, which is not for display."""

    def _shorten(self, message: BetaMessage) -> None:
        pictures: list[tuple[list[BetaTextBlockParam | BetaImageBlockParam], int]] = []
        for entry in self._history:
            if entry["role"] != "user" or isinstance(entry["content"], str):
                continue
            for block in entry["content"]:
                if isinstance(block, dict) and block["type"] == "tool_result":
                    content = block["content"]
                    assert isinstance(content, list)
                    pictures += [(content, i) for i, part in enumerate(content) if part["type"] == "image"]
        if len(pictures) > _MOST_PICTURES:
            for parts, index in pictures[:-_KEPT_PICTURES]:
                parts[index] = text_block(_REMOVED)
        if len(self._history) > 2 * _MOST_EXCHANGES:
            self._drop_oldest(len(self._history) - 2 * _KEPT_EXCHANGES)

    def _drop_oldest(self, count: int) -> None:
        """Drop `count` messages (an even number: user and assistant in pairs), keeping the user's words."""
        dropped, self._history = self._history[:count], self._history[count:]
        asked = [
            block["text"]
            for entry in dropped
            if entry["role"] == "user" and not isinstance(entry["content"], str)
            for block in entry["content"]
            if isinstance(block, dict) and block["type"] == "text"
        ]
        first = self._history[0]
        assert first["role"] == "user" and not isinstance(first["content"], str)
        # Its results answer calls that are gone, which the API refuses; they become plain text.
        content: list[BetaContentBlockParam] = []
        if asked:
            content.append(text_block("[Earlier in this conversation the user said:]\n" + "\n\n".join(asked)))
        for block in first["content"]:
            if isinstance(block, dict) and block["type"] == "tool_result":
                content.append(text_block(f"[Result of an earlier step: {_result_text(block)}]"))
            else:
                content.append(block)
        self._history[0] = {"role": "user", "content": content}


class CompatibleModel(ClaudeModel):
    def __init__(
        self,
        client: anthropic.AsyncAnthropic,
        settings: ClaudeSettings,
        scale: CoordinateScale = CoordinateScale.PIXELS,
        targeting: Targeting = Targeting.POSITIONS,
        attach_screen: bool = False,
    ) -> None:
        super().__init__(client, settings)
        self._scale = scale
        self._targeting = targeting
        self._attach_screen = attach_screen

    def new_conversation(self, platform: Platform) -> Conversation:
        return CompatibleConversation(
            self._client, self._settings, platform, self._scale, self._targeting, self._attach_screen
        )


class CompatibleGuardian(ClaudeGuardian):
    async def judge(self, question: SafetyQuestion) -> Verdict:
        for _ in range(_VERDICT_ATTEMPTS):
            message = await self._ask(question)
            calls = [block.input for block in message.content if block.type == "tool_use"]
            text = "".join(block.text for block in message.content if block.type == "text")
            try:
                # Some models ignore `tool_choice` and write the same object as their whole answer.
                return read_verdict(calls[0] if calls else json.loads(_FENCE.sub(r"\1", text.strip())))
            except (ValidationError, json.JSONDecodeError):
                continue
        return self._no_answer(message)

    async def _ask(self, question: SafetyQuestion) -> BetaMessage:
        with model_errors():
            async with self._client.beta.messages.stream(
                model=self._settings.model,
                max_tokens=self._settings.max_tokens,
                system=self._system,
                messages=[self._question(question)],
                tools=[_VERDICT_TOOL],
                tool_choice={"type": "tool", "name": _VERDICT_TOOL["name"]},
                extra_body=dict(self._settings.request_options),
            ) as stream:
                return await stream.get_final_message()
