"""Other models behind an Anthropic-style Messages API.

Such services know neither Claude's computer toolset nor its server-side features. The same tools are sent
as ordinary definitions, old screenshots are removed here, and the safety verdict is read from a tool call.
"""

from __future__ import annotations

import json
import re
import struct
from contextlib import AbstractAsyncContextManager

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

from .base import Action, ActionResult, Conversation, OnProgress, SafetyQuestion, Verdict
from .claude import (
    VERDICT_SCHEMA,
    ClaudeConversation,
    ClaudeGuardian,
    ClaudeModel,
    ClaudeSettings,
    model_errors,
    plain_result,
    read_verdict,
    text_block,
)
from .toolset import CoordinateScale, Member, definitions, to_pixels, translate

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


class CompatibleConversation(ClaudeConversation):
    def __init__(
        self,
        client: anthropic.AsyncAnthropic,
        settings: ClaudeSettings,
        platform: Platform,
        scale: CoordinateScale,
    ) -> None:
        super().__init__(client, settings, platform)
        self._system += _SCALES[scale]
        self._scale = scale
        self._size: tuple[int, int] | None = None
        """Of the latest screenshot, which positions refer to. A zoomed picture does not change it."""
        self._zooms: set[str] = set()

    def add_results(self, results: list[ActionResult]) -> None:
        for result in results if self._scale is CoordinateScale.THOUSANDTHS else ():
            if result.png is not None and result.call_id not in self._zooms:
                self._size = _png_size(result.png)
        super().add_results(results)

    def _translate(self, block: BetaToolUseBlock) -> Action:
        if block.name == Member.ZOOM:
            self._zooms.add(block.id)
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
            tools=_TOOLS,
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
    ) -> None:
        super().__init__(client, settings)
        self._scale = scale

    def new_conversation(self, platform: Platform) -> Conversation:
        return CompatibleConversation(self._client, self._settings, platform, self._scale)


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
