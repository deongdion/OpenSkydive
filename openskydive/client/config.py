"""Command line and environment settings."""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

from .connection import ConnectionSettings
from .executor import InputSettings
from .video import VideoSettings

TOKEN_VARIABLE = "OPENSKYDIVE_TOKEN"
DEFAULT_URL = "http://127.0.0.1:8765"
SESSION_PATH = "/v1/session"
_LOOPBACK = frozenset({"localhost", "127.0.0.1", "::1"})
_FRAME_MEMORY_SECONDS = 30 * 60


@dataclass(frozen=True, slots=True)
class Settings:
    connection: ConnectionSettings
    video: VideoSettings
    inputs: InputSettings
    display: int
    request: str | None
    request_audio: Path | None
    verbose: bool

    @property
    def ledger_capacity(self) -> int:
        """Commands may refer to frames this old. A long model turn must not outlast it."""
        return self.video.fps * _FRAME_MEMORY_SECONDS


def _session_url(text: str, allow_insecure: bool) -> str:
    parts = urlsplit(text)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise argparse.ArgumentTypeError(f"not an http(s) address: {text}")
    if parts.scheme == "http" and parts.hostname not in _LOOPBACK and not allow_insecure:
        raise argparse.ArgumentTypeError(
            "plain http would expose your screen and the token on the network; use https, "
            "or pass --allow-insecure on a network you trust"
        )
    return text.rstrip("/") + SESSION_PATH


def parse_settings(arguments: list[str] | None = None) -> Settings:
    parser = argparse.ArgumentParser(
        prog="openskydive client", description="Let the model use this computer."
    )
    parser.add_argument("--server", default=DEFAULT_URL, help="server address (default: %(default)s)")
    parser.add_argument("--allow-insecure", action="store_true", help="allow http to another machine")
    parser.add_argument("--display", type=int, default=0, help="display number, starting at 0")
    parser.add_argument("--fps", type=int, default=15, help="pictures per second (default: %(default)s)")
    parser.add_argument("--qp", type=int, default=23, help="H.264 quantizer, lower is sharper")
    parser.add_argument(
        "--settle",
        type=float,
        default=0.5,
        help="end the model's waits once the screen has changed and then stayed still this many seconds; "
        "0 waits the full time (default: %(default)s)",
    )
    once = parser.add_mutually_exclusive_group()
    once.add_argument("--request", help="run one request without a window, then exit")
    once.add_argument(
        "--request-audio",
        type=Path,
        help="like --request, but spoken: a 16 kHz mono 16-bit WAV file played in place of the microphone",
    )
    parser.add_argument("--verbose", action="store_true")
    options = parser.parse_args(arguments)

    token = os.environ.get(TOKEN_VARIABLE)
    if not token:
        parser.error(f"set {TOKEN_VARIABLE} to the token the server printed")
    if options.settle < 0:
        parser.error("--settle cannot be negative")
    if options.fps < 1:
        parser.error("--fps must be at least 1")
    try:
        url = _session_url(options.server, options.allow_insecure)
    except argparse.ArgumentTypeError as error:
        parser.error(str(error))
    return Settings(
        connection=ConnectionSettings(url=url, token=token, heartbeat=10, retry_base=0.5, retry_max=30),
        video=VideoSettings(
            fps=options.fps, qp=options.qp, preset="veryfast", max_unacknowledged=2, reopen_delay=0.5
        ),
        inputs=InputSettings(
            pointer_speed=5_000,
            pointer_interval=0.008,
            press_seconds=0.03,
            text_chunk=16,
            settle_seconds=options.settle,
        ),
        display=options.display,
        request=options.request,
        request_audio=options.request_audio,
        verbose=options.verbose,
    )
