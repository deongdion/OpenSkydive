"""Other models behind an Anthropic-style Messages API.

Such services know neither Claude's computer toolset nor its server-side features. The same tools are sent
as ordinary definitions, old screenshots are removed here, and the safety verdict is read from a tool call.
"""

from __future__ import annotations

import json
import re
from contextlib import AbstractAsyncContextManager

from anthropic.lib.streaming import BetaAsyncMessageStream
from anthropic.types.beta import (
    BetaContentBlockParam,
    BetaImageBlockParam,
    BetaMessage,
    BetaMessageParam,
    BetaTextBlockParam,
    BetaToolParam,
    BetaToolResultBlockParam,
)
from pydantic import ValidationError

from openskydive.protocol.messages import Platform

from .base import ActionResult, Conversation, OnProgress, SafetyQuestion, Verdict
from .claude import (
    VERDICT_SCHEMA,
    ClaudeConversation,
    ClaudeGuardian,
    ClaudeModel,
    model_errors,
    plain_result,
    read_verdict,
    text_block,
)
from .toolset import definitions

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


class CompatibleConversation(ClaudeConversation):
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
    def new_conversation(self, platform: Platform) -> Conversation:
        return CompatibleConversation(self._client, self._settings, platform)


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
            ) as stream:
                return await stream.get_final_message()
