"""Entry point of the server."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import ipaddress
import json
import logging
import os
import secrets
import sys
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

import anthropic
from aiohttp import web

from openskydive.protocol.geometry import Size

from .app import Service, ServiceSettings
from .model.actiontext import ActionTextModel
from .model.base import Model
from .model.claude import (
    GUARDIAN_MAX_TOKENS,
    OPERATOR_MAX_TOKENS,
    Caching,
    ClaudeGuardian,
    ClaudeModel,
    ClaudeSettings,
    Effort,
    has_credentials,
)
from .model.compatible import CompatibleGuardian, CompatibleModel, Targeting
from .model.computeruse import ChatEndpoint, ComputerUseModel
from .model.toolset import CoordinateScale
from .speech import SpeechError, WhisperSettings, WhisperTranscriber
from .store import Store

TOKEN_VARIABLE = "OPENSKYDIVE_TOKEN"
_PURGE_SECONDS = 60 * 60

log = logging.getLogger("openskydive.server")


class ApiKind(StrEnum):
    CLAUDE = "claude"
    COMPATIBLE = "compatible"
    ACTIONTEXT = "actiontext"
    COMPUTERUSE = "computeruse"
    """A model that writes actions as text in the UI-TARS action space, behind the same kind of API."""

    @property
    def is_claude(self) -> bool:
        return self is ApiKind.CLAUDE


@dataclass(frozen=True, slots=True)
class Settings:
    host: str
    port: int
    database: Path
    retention_days: float
    operator: ClaudeSettings
    guardian: ClaudeSettings | None
    api: ApiKind
    service: ServiceSettings
    token_is_new: bool
    speech: WhisperSettings | None
    scale: CoordinateScale
    targeting: Targeting
    attach_screen: bool


def _json_object(text: str) -> dict[str, object]:
    try:
        value = json.loads(text)
    except json.JSONDecodeError as error:
        raise argparse.ArgumentTypeError(f"not JSON: {error}") from None
    if not isinstance(value, dict):
        raise argparse.ArgumentTypeError("must be a JSON object")
    return value


def parse_settings(arguments: list[str] | None = None) -> Settings:
    parser = argparse.ArgumentParser(prog="openskydive server", description="Runs the model for clients.")
    parser.add_argument("--host", default="127.0.0.1", help="put a TLS proxy in front of anything else")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--data", type=Path, default=Path.home() / ".openskydive", help="record directory")
    parser.add_argument("--retention-days", type=float, default=30, help="delete older records")
    parser.add_argument(
        "--api",
        type=ApiKind,
        choices=list(ApiKind),
        default=ApiKind.CLAUDE,
        help="`compatible`: another model behind an Anthropic-style API at ANTHROPIC_BASE_URL; `actiontext`: "
        "one that answers in UI-TARS action text instead of tool calls; `computeruse`: one that writes "
        "Qwen-VL `computer_use` calls as EvoCUA does, behind an OpenAI-style API at OPENAI_BASE_URL",
    )
    parser.add_argument("--model", help="default with --api claude: claude-opus-5-5")
    parser.add_argument("--effort", type=Effort, choices=list(Effort), default=Effort.MEDIUM)
    parser.add_argument(
        "--caching",
        type=Caching,
        choices=list(Caching),
        default=Caching.ON,
        help="off behind a proxy that marks the request for caching itself",
    )
    parser.add_argument(
        "--coordinates",
        type=CoordinateScale,
        choices=list(CoordinateScale),
        default=None,
        help="how the model writes positions: with --api compatible pixels (default) or thousandths for "
        "Qwen-VL-like models; with --api computeruse thousandths of each side (default, EvoCUA) or "
        "square, thousandths of the longer side (Qwen3.8 on Groq)",
    )
    parser.add_argument(
        "--targeting",
        type=Targeting,
        choices=list(Targeting),
        default=Targeting.POSITIONS,
        help="with --api compatible: `descriptions` has the model name what to point at and asks it where "
        "that is in a second request",
    )
    parser.add_argument(
        "--attach-screen",
        action="store_true",
        help="with --api compatible: send the screen with every request, for models that do not ask for it",
    )
    parser.add_argument(
        "--request-options",
        type=_json_object,
        default={},
        help="JSON object added to every request with --api compatible, such as a served model's sampling "
        'settings: \'{"temperature": 0.2, "chat_template_kwargs": {"enable_thinking": false}}\'',
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=OPERATOR_MAX_TOKENS,
        help="longest reply; keep it below the context length of a model served with --api compatible",
    )
    parser.add_argument("--guardian-model", help="model of the safety check (default: the same as --model)")
    parser.add_argument("--no-guardian", action="store_true", help="run steps without a safety check")
    parser.add_argument(
        "--screenshot",
        type=_size,
        default=Size(1920, 1080),
        help="largest screenshot sent to the model, as WIDTHxHEIGHT; smaller costs fewer tokens, and it "
        "is rounded up to the model's image patches (default: %(default)s, see Performance in README.md)",
    )
    parser.add_argument(
        "--speech-model",
        help="take spoken requests, recognised by this Whisper model on this machine, such as small or "
        "large-v3-turbo (needs the speech extra; downloaded on first use)",
    )
    parser.add_argument("--speech-device", default="auto", help="cpu, cuda or auto (default: auto)")
    parser.add_argument(
        "--speech-compute", default="default", help="number format, such as int8 (faster on a CPU) or float16"
    )
    parser.add_argument("--step-limit", type=int, default=200, help="model replies per turn")
    parser.add_argument("--max-sessions", type=int, default=8)
    options = parser.parse_args(arguments)
    if options.retention_days <= 0:
        parser.error("--retention-days must be more than 0")

    if options.max_tokens < 1:
        parser.error("--max-tokens must be at least 1")
    if options.targeting is not Targeting.POSITIONS and options.api is not ApiKind.COMPATIBLE:
        parser.error("--targeting is for --api compatible")
    if options.attach_screen and options.api is not ApiKind.COMPATIBLE:
        parser.error("--attach-screen is for --api compatible")
    if options.request_options and options.api.is_claude:
        parser.error("--request-options is for other models than Claude")
    match options.api, options.coordinates:
        case ApiKind.COMPATIBLE, CoordinateScale.SQUARE:
            parser.error("--coordinates square is for --api computeruse")
        case ApiKind.COMPUTERUSE, CoordinateScale.PIXELS:
            parser.error("--api computeruse models write a grid: thousandths or square")
        case ApiKind.CLAUDE | ApiKind.ACTIONTEXT, CoordinateScale():
            parser.error("--coordinates is for --api compatible and computeruse")
    default = CoordinateScale.THOUSANDTHS if options.api is ApiKind.COMPUTERUSE else CoordinateScale.PIXELS
    if options.api in (ApiKind.ACTIONTEXT, ApiKind.COMPUTERUSE) and not options.no_guardian:
        parser.error(
            "the safety check needs a model that calls tools, which action-text models do not; "
            "add --no-guardian to run without it"
        )
    if options.model is None and not options.api.is_claude:
        parser.error("--api compatible needs --model")

    token = os.environ.get(TOKEN_VARIABLE)
    model = options.model or "claude-opus-5-5"
    guardian_model = options.guardian_model or model
    return Settings(
        host=options.host,
        port=options.port,
        database=options.data / "record.sqlite3",
        retention_days=options.retention_days,
        operator=ClaudeSettings(
            model, options.effort, options.max_tokens, options.caching, options.request_options
        ),
        guardian=None
        if options.no_guardian
        else ClaudeSettings(
            guardian_model,
            Effort.LOW,
            max_tokens=min(GUARDIAN_MAX_TOKENS, options.max_tokens),
            caching=options.caching,
            request_options=options.request_options,
        ),
        api=options.api,
        service=ServiceSettings(
            token=token or secrets.token_urlsafe(32),
            max_sessions=options.max_sessions,
            reconnect_seconds=120,
            frame_seconds=10,
            answer_seconds=30,
            start_seconds=10,
            heartbeat=10,
            step_limit=options.step_limit,
            screenshot=options.screenshot,
        ),
        token_is_new=token is None,
        speech=None
        if options.speech_model is None
        else WhisperSettings(options.speech_model, options.speech_device, options.speech_compute),
        scale=options.coordinates or default,
        targeting=options.targeting,
        attach_screen=options.attach_screen,
    )


def _size(text: str) -> Size:
    width, _, height = text.lower().partition("x")
    try:
        size = Size(int(width), int(height))
    except ValueError:
        raise argparse.ArgumentTypeError(f"not WIDTHxHEIGHT: {text!r}") from None
    if size.width < 64 or size.height < 64:
        raise argparse.ArgumentTypeError("a screenshot smaller than 64x64 shows nothing useful")
    return size


def _is_loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


async def _purge_regularly(store: Store, days: float, service: Service) -> None:
    while True:
        if removed := await store.purge(days, keep=service.active_sessions):
            log.info("deleted %d sessions older than %g days", removed, days)
        await asyncio.sleep(_PURGE_SECONDS)


async def serve(settings: Settings) -> None:
    client = anthropic.AsyncAnthropic()
    endpoint = ChatEndpoint.from_environment()
    if settings.api is ApiKind.COMPUTERUSE:
        if endpoint is None:
            sys.exit(
                "--api computeruse talks to an OpenAI-style server: set OPENAI_BASE_URL (and OPENAI_API_KEY)."
            )
    elif not has_credentials(client):
        sys.exit("No Claude credentials found. Run `ant auth login`, or set ANTHROPIC_API_KEY.")
    store = Store(settings.database)
    guardian_type = ClaudeGuardian if settings.api.is_claude else CompatibleGuardian
    guardian = guardian_type(client, settings.guardian) if settings.guardian else None
    transcriber = None
    if settings.speech is not None:
        try:
            transcriber = await WhisperTranscriber.load(settings.speech)
        except SpeechError as error:
            sys.exit(str(error))
    model: Model
    match settings.api:
        case ApiKind.CLAUDE:
            model = ClaudeModel(client, settings.operator)
        case ApiKind.COMPATIBLE:
            model = CompatibleModel(
                client, settings.operator, settings.scale, settings.targeting, settings.attach_screen
            )
        case ApiKind.ACTIONTEXT:
            model = ActionTextModel(client, settings.operator)
        case ApiKind.COMPUTERUSE:
            assert endpoint is not None
            model = ComputerUseModel(endpoint, settings.operator, settings.scale)
    service = Service(settings.service, model, guardian, store, transcriber)
    runner = web.AppRunner(service.application())
    await runner.setup()
    purge = asyncio.create_task(_purge_regularly(store, settings.retention_days, service))
    try:
        try:
            await web.TCPSite(runner, settings.host, settings.port).start()
        except OSError as error:
            sys.exit(
                f"Cannot listen on {settings.host}:{settings.port} ({error}). Choose another with --port."
            )
        log.info("listening on http://%s:%d", settings.host, settings.port)
        if not _is_loopback(settings.host):
            log.warning(
                "listening beyond this computer over plain HTTP: the token and the screen can be read on "
                "the way. Put the server behind TLS (see the README)."
            )
        if settings.token_is_new:
            print(f"{TOKEN_VARIABLE}={settings.service.token}", file=sys.stderr, flush=True)
        await asyncio.Event().wait()
    finally:
        purge.cancel()
        await asyncio.gather(purge, return_exceptions=True)
        await runner.cleanup()
        store.close()


def main(arguments: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    with contextlib.suppress(KeyboardInterrupt):
        asyncio.run(serve(parse_settings(arguments)))


if __name__ == "__main__":
    main()
