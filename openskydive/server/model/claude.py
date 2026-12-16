"""Claude as the model that operates the computer, and as the guardian that checks it."""

from __future__ import annotations

import base64
import html
from collections.abc import Iterator, Mapping
from contextlib import AbstractAsyncContextManager, contextmanager
from dataclasses import dataclass, field
from enum import StrEnum
from importlib import resources

import anthropic
from anthropic.lib.streaming import BetaAsyncMessageStream
from anthropic.types.beta import (
    BetaComputerToolset20260801Param,
    BetaContentBlockParam,
    BetaImageBlockParam,
    BetaMessage,
    BetaMessageParam,
    BetaTextBlockParam,
    BetaToolParam,
    BetaToolResultBlockParam,
    BetaToolUseBlock,
)
from pydantic import TypeAdapter, ValidationError

from openskydive.protocol.commands import Command
from openskydive.protocol.geometry import ImageLimits
from openskydive.protocol.messages import ErrorCode, Platform

from .base import (
    Action,
    ActionResult,
    Conversation,
    ModelError,
    OnAction,
    OnProgress,
    Reply,
    SafetyQuestion,
    StopKind,
    Usage,
    Verdict,
)
from .toolset import TOOLSET_NAME, TOOLSET_TYPE, Member, definitions, translate

# Image limits of Claude 4.7 and later, from the vision documentation.
OPERATOR_MAX_TOKENS = 64_000
GUARDIAN_MAX_TOKENS = 16_000
"""Output limits per reply. A model served with a smaller context needs `--max-tokens` below its context
length, or every request is refused."""
IMAGE_LIMITS = ImageLimits(max_edge=2576, max_tokens=4784, patch=28)

_COMPACTION_BETA = "compact-2026-01-12"
_FALLBACK_BETA = "server-side-fallback-2026-07-01"
_UPDATES_BETA = "thinking-display-updates-2026-08-18"
_WITHHELD = "[Withheld: the model declined to go on after this result.]"


class Effort(StrEnum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    XHIGH = "xhigh"
    MAX = "max"


class Caching(StrEnum):
    """Who marks the conversation for prompt caching."""

    ON = "on"
    """This server: one automatic mark that follows the end of the conversation."""
    OFF = "off"
    """Nobody here, for proxies that add their own marks (the API refuses more than four)."""


@dataclass(frozen=True, slots=True)
class ClaudeSettings:
    model: str
    effort: Effort
    max_tokens: int
    caching: Caching = Caching.ON
    request_options: Mapping[str, object] = field(default_factory=dict)
    """Extra request fields for `--api compatible`, such as a served model's sampling settings."""


_SCREEN_NOW = "[The screen now:]"


class Prompt(StrEnum):
    OPERATOR = "operator.md"
    GUARDIAN = "guardian.md"

    @property
    def text(self) -> str:
        package = resources.files("openskydive.server")
        return (package / "prompts" / self.value).read_text(encoding="utf-8").strip()


@contextmanager
def model_errors() -> Iterator[None]:
    """Turn SDK errors into ours. The SDK has already retried what is worth retrying."""
    try:
        yield
    except (anthropic.AuthenticationError, anthropic.PermissionDeniedError) as error:
        raise ModelError(ErrorCode.MODEL_AUTHENTICATION, "the model rejected the credentials") from error
    except anthropic.RateLimitError as error:
        raise ModelError(ErrorCode.MODEL_RATE_LIMITED, "the model's rate limit was reached") from error
    except (anthropic.InternalServerError, anthropic.APIConnectionError) as error:
        raise ModelError(ErrorCode.MODEL_UNAVAILABLE, "the model is not available right now") from error
    except anthropic.APIStatusError as error:
        raise ModelError(
            ErrorCode.MODEL_REJECTED, f"the model rejected the request: {error.message}"
        ) from error
    except anthropic.AnthropicError as error:
        raise ModelError(ErrorCode.MODEL_UNAVAILABLE, f"the model call failed: {error}") from error


def has_credentials(client: anthropic.AsyncAnthropic) -> bool:
    """Whether the SDK found any. Without this check the first request would fail instead."""
    return any((client.api_key, client.auth_token, client.credentials))


def text_block(text: str) -> BetaTextBlockParam:
    return {"type": "text", "text": text}


def _image(png: bytes) -> BetaImageBlockParam:
    data = base64.standard_b64encode(png).decode()
    return {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": data}}


def plain_result(result: ActionResult) -> BetaToolResultBlockParam:
    content: list[BetaTextBlockParam | BetaImageBlockParam] = []
    if result.png is not None:
        content.append(_image(result.png))
    if result.text or not content:
        content.append(text_block(result.text or "OK"))
    return {
        "type": "tool_result",
        "tool_use_id": result.call_id,
        "is_error": result.failed,
        "content": content,
    }


def _usage(message: BetaMessage) -> Usage:
    usage = message.usage
    return Usage(
        input_tokens=usage.input_tokens,
        output_tokens=usage.output_tokens,
        cache_read_tokens=usage.cache_read_input_tokens or 0,
        cache_write_tokens=usage.cache_creation_input_tokens or 0,
    )


_STOP_KINDS = {
    "tool_use": StopKind.ACTIONS,
    "end_turn": StopKind.FINISHED,
    "stop_sequence": StopKind.FINISHED,
    "refusal": StopKind.REFUSED,
}


# Tools of this project, next to the computer toolset.
_OWN_TOOLS: list[BetaToolParam] = [
    {"name": d.name, "description": d.description, "input_schema": d.schema}
    for d in definitions()
    if d.name == Member.ANNOTATE
]
_OWN_TOOL_NAMES = {tool["name"] for tool in _OWN_TOOLS}

_SYSTEM_NAMES = {
    Platform.WINDOWS: "\n\nThe computer runs Windows.",
    Platform.MACOS: "\n\nThe computer runs macOS.",
}


class ClaudeConversation:
    def __init__(
        self, client: anthropic.AsyncAnthropic, settings: ClaudeSettings, platform: Platform
    ) -> None:
        self._client = client
        self._settings = settings
        # Without it the model guesses, and keys like Ctrl and Cmd differ between systems.
        self._system = Prompt.OPERATOR.text + _SYSTEM_NAMES.get(platform, "")
        self._history: list[BetaMessageParam] = []
        # Waiting for the next message. Tool results have to come before any other content.
        self._results: list[BetaToolResultBlockParam] = []
        self._requests: list[BetaTextBlockParam | BetaImageBlockParam] = []
        self._own_tool_calls: set[str] = set()
        """Calls of tools outside the computer toolset, whose results must not name it."""

    def add_request(self, text: str) -> None:
        self._requests.append(text_block(text))

    @property
    def wants_screen(self) -> bool:
        return False

    def add_screen(self, png: bytes) -> None:
        self._requests += [text_block(_SCREEN_NOW), _image(png)]

    def note_stopped(self) -> None:
        self.add_request("[The user stopped the task above. Do not continue it unless they ask again.]")

    def add_results(self, results: list[ActionResult]) -> None:
        self._results += [self._result(result) for result in results]

    def _result(self, result: ActionResult) -> BetaToolResultBlockParam:
        if result.call_id in self._own_tool_calls:
            return plain_result(result)
        return {**plain_result(result), "toolset_name": TOOLSET_NAME}

    def _translate(self, block: BetaToolUseBlock) -> Action:
        if block.name in _OWN_TOOL_NAMES:
            self._own_tool_calls.add(block.id)
        return translate(block.id, block.name, block.input)

    def _stream(
        self, messages: list[BetaMessageParam]
    ) -> AbstractAsyncContextManager[BetaAsyncMessageStream[None]]:
        return self._client.beta.messages.stream(
            model=self._settings.model,
            max_tokens=self._settings.max_tokens,
            system=self._system,
            messages=messages,
            tools=[BetaComputerToolset20260801Param(type=TOOLSET_TYPE), *_OWN_TOOLS],
            thinking={"type": "adaptive", "display": "updates"},
            output_config={"effort": self._settings.effort.value},
            cache_control={"type": "ephemeral"} if self._settings.caching is Caching.ON else anthropic.omit,
            betas=[_FALLBACK_BETA, _UPDATES_BETA, _COMPACTION_BETA],
            # Screenshots would otherwise fill the request (76 of 2560x1440 reach the 128 MB limit).
            context_management={"edits": [{"type": "compact_20260112"}]},
            fallbacks="default",
        )

    def _report_thinking(self, thinking: str, on_progress: OnProgress) -> None:
        # With `display: updates` this is a short note for the person, or empty.
        if thinking.strip():
            on_progress(thinking.strip())

    def _shorten(self, message: BetaMessage) -> None:
        """Keep the history within what a request may hold."""
        if any(b.type == "compaction" and b.content for b in message.content):
            # Its summary replaces everything before it.
            del self._history[:-1]

    async def respond(self, on_progress: OnProgress, on_action: OnAction | None = None) -> Reply:
        turn: BetaMessageParam = {"role": "user", "content": [*self._results, *self._requests]}
        with model_errors():
            async with self._stream([*self._history, turn]) as stream:
                async for event in stream:
                    if event.type == "content_block_stop":
                        block = event.content_block
                        if block.type == "thinking":
                            self._report_thinking(block.thinking, on_progress)
                        elif block.type == "tool_use" and on_action is not None:
                            on_action(self._translate(block))
                message = await stream.get_final_message()
        stop = _STOP_KINDS.get(message.stop_reason or "", StopKind.TRUNCATED)
        text = "\n".join(b.text for b in message.content if b.type == "text").strip()
        calls = [b for b in message.content if b.type == "tool_use"]
        if stop in (StopKind.ACTIONS, StopKind.FINISHED):
            self._history += [turn, {"role": "assistant", "content": message.content}]
            self._shorten(message)
            self._results, self._requests = [], []
        elif stop is StopKind.REFUSED:
            # Drop the refused request, or it would be sent again with the next one. Results must stay,
            # since the calls they answer are in the history; but what they showed may be what was refused.
            self._requests = []
            self._results = [{**result, "content": [text_block(_WITHHELD)]} for result in self._results]
        # A truncated or refused reply may hold half a call, so it is neither run nor remembered.
        actions = tuple(self._translate(b) for b in calls) if stop is StopKind.ACTIONS else ()
        return Reply(stop, text, actions, _usage(message))


class ClaudeModel:
    def __init__(self, client: anthropic.AsyncAnthropic, settings: ClaudeSettings) -> None:
        self._client = client
        self._settings = settings

    @property
    def image_limits(self) -> ImageLimits:
        return IMAGE_LIMITS

    def new_conversation(self, platform: Platform) -> Conversation:
        return ClaudeConversation(self._client, self._settings, platform)


@dataclass(frozen=True, slots=True)
class _ProposedStep:
    command: Command
    text: str


_proposed_steps: TypeAdapter[tuple[_ProposedStep, ...]] = TypeAdapter(tuple[_ProposedStep, ...])
_verdict: TypeAdapter[Verdict] = TypeAdapter(Verdict)


def _escaped_json(data: bytes) -> str:
    return data.decode().replace("<", "\\u003c").replace(">", "\\u003e")


def read_verdict(value: object) -> Verdict:
    return _verdict.validate_python(value)


VERDICT_SCHEMA = {**_verdict.json_schema(), "additionalProperties": False}


class ClaudeGuardian:
    """A separate call that sees the request, the screen and the proposed steps, but not the reasoning."""

    def __init__(self, client: anthropic.AsyncAnthropic, settings: ClaudeSettings) -> None:
        self._client = client
        self._settings = settings
        self._system = Prompt.GUARDIAN.text

    def _question(self, question: SafetyQuestion) -> BetaMessageParam:
        steps = _proposed_steps.dump_json(tuple(_ProposedStep(s.command, s.text) for s in question.steps))
        # The model writes the steps and anyone can write on the screen: neither may close a tag and
        # pass for the user. Escaped like this the JSON still reads the same.
        steps_text = _escaped_json(steps)
        done = ""
        if question.done:
            ran = _escaped_json(
                _proposed_steps.dump_json(tuple(_ProposedStep(s.command, s.text) for s in question.done))
            )
            done = f"<steps_already_run>{ran}</steps_already_run>\n"
        requests = "\n".join(
            f"<request>{html.escape(text, quote=False)}</request>" for text in question.requests
        )
        content: list[BetaContentBlockParam] = [
            _image(question.screenshot.png),
            text_block(
                f"<user_requests>\n{requests}\n</user_requests>\n{done}<proposed_steps>{steps_text}</proposed_steps>"
            ),
        ]
        return {"role": "user", "content": content}

    @staticmethod
    def _no_answer(message: BetaMessage) -> Verdict:
        """Without a clear answer the person decides."""
        return Verdict(False, "", f"The safety check gave no answer ({message.stop_reason}).")

    async def judge(self, question: SafetyQuestion) -> Verdict:
        with model_errors():
            async with self._client.beta.messages.stream(
                model=self._settings.model,
                max_tokens=self._settings.max_tokens,
                system=self._system,
                messages=[self._question(question)],
                output_config={
                    "effort": self._settings.effort.value,
                    "format": {"type": "json_schema", "schema": VERDICT_SCHEMA},
                },
                betas=[_FALLBACK_BETA],
                fallbacks="default",
            ) as stream:
                message = await stream.get_final_message()
        text = "".join(b.text for b in message.content if b.type == "text")
        try:
            return _verdict.validate_json(text)
        except ValidationError:
            return self._no_answer(message)
