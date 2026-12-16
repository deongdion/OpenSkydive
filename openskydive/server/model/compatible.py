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
    BetaImageBlockParam,
    BetaMessage,
    BetaMessageParam,
    BetaTextBlockParam,
    BetaToolParam,
    BetaToolResultBlockParam,
)
from pydantic import ValidationError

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
_FENCE = re.compile(r"\A```(?:json)?\s*(.*?)\s*```\Z", re.DOTALL)

_TOOLS: list[BetaToolParam] = [
    {"name": t.name, "description": t.description, "input_schema": t.schema} for t in definitions()
]
_VERDICT_TOOL: BetaToolParam = {
    "name": "verdict",
    "description": "Report your decision.",
    "input_schema": VERDICT_SCHEMA,
}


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


class CompatibleModel(ClaudeModel):
    def new_conversation(self) -> Conversation:
        return CompatibleConversation(self._client, self._settings)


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
