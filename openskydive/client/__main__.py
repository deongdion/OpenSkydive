"""`openskydive client`: the window by default, or a single request with `--request` or
`--request-audio`."""

from __future__ import annotations

import asyncio
import logging
import sys
import threading
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any

from openskydive.protocol.messages import TextKind, TurnOutcome

from .activity import UserAction, UserActivity
from .capture import open_screen
from .clock import now_us
from .config import Settings, parse_settings
from .connection import ClientSession, ConnectionState, SessionView
from .desktop import ActivityMonitor, InputBackend, InputError, open_desktop, prepare_process
from .microphone import MicrophoneError, RecordedSpeech
from .overlay import BackgroundOverlay

log = logging.getLogger(__name__)

_WAIT_FOR_PERSON_SECONDS = 0.05

STOP_HINT = "Control+Option+Delete" if sys.platform == "darwin" else "Ctrl+Alt+Backspace"


class ConsoleView:
    """Runs one request. Nobody can approve here, so blocked actions are declined."""

    def __init__(self, request: str | None) -> None:
        self._request = request
        """None: the request is spoken, from the session's microphone."""
        self._speech = False
        self._sent = False
        self.session: ClientSession | None = None
        self.finished: asyncio.Future[TurnOutcome] = asyncio.get_running_loop().create_future()

    def state_changed(self, state: ConnectionState) -> None:
        print(f"[{state}]", file=sys.stderr)
        if state is ConnectionState.READY and not self._sent and self.session is not None:
            self._sent = True
            if self._request is not None:
                self.session.request(self._request)
            elif self._speech:
                self.session.start_voice()
            else:
                self.failed("the server does not take spoken requests (start it with --speech-model)")
                self.turn_finished(TurnOutcome.FAILED)

    def assistant_said(self, text: str, kind: TextKind) -> None:
        print(text, file=sys.stdout if kind is TextKind.ANSWER else sys.stderr)

    def approval_needed(self, check_id: str, action: str, explanation: str) -> None:
        print(f"declined without a window to ask in: {action} ({explanation})", file=sys.stderr)
        assert self.session is not None
        self.session.decide(check_id, False)

    def turn_finished(self, outcome: TurnOutcome) -> None:
        if not self.finished.done():
            self.finished.set_result(outcome)

    def failed(self, message: str) -> None:
        print(message, file=sys.stderr)

    def speech_available(self, available: bool) -> None:
        self._speech = available

    def voice_heard(self, text: str) -> None:
        print(f"> {text}", file=sys.stderr)


def build_session(
    settings: Settings, view: SessionView, backend: InputBackend, monitor: ActivityMonitor
) -> ClientSession:
    """Must run inside the event loop that will run the session.

    The monitor starts first: when it cannot (a missing permission, the stop shortcut already taken),
    nothing else has been started that would need to be cleaned up.
    """
    activity = UserActivity()
    loop = asyncio.get_running_loop()
    started: list[ClientSession] = []

    def on_action(action: UserAction) -> None:
        activity.record(action)
        if started:
            started[0].executor.user_acted(action)

    def on_stop() -> None:
        if started:
            loop.call_soon_threadsafe(started[0].stop)

    monitor.start(on_action, on_stop)
    try:
        session = ClientSession(
            connection=settings.connection,
            video=settings.video,
            inputs=settings.inputs,
            ledger_capacity=settings.ledger_capacity,
            open_source=partial(open_screen, settings.video.fps, settings.display),
            backend=backend,
            activity=activity,
            view=view,
        )
    except BaseException:
        monitor.close()
        raise
    started.append(session)
    return session


async def _run_request(settings: Settings, request: str | Path) -> TurnOutcome:
    backend, monitor = open_desktop()
    view = ConsoleView(request if isinstance(request, str) else None)
    view.session = session = build_session(settings, view, backend, monitor)
    overlay = BackgroundOverlay()
    if overlay.supported:
        session.executor.overlay = overlay
    if isinstance(request, Path):
        loop = asyncio.get_running_loop()

        def spoken() -> None:
            loop.call_soon_threadsafe(session.end_voice)

        session.microphone = RecordedSpeech(request, spoken)
    running = asyncio.create_task(session.run())
    try:
        waiting: set[asyncio.Future[Any]] = {running, view.finished}
        await asyncio.wait(waiting, return_when=asyncio.FIRST_COMPLETED)
        if view.finished.done() and overlay.showing:
            # Exiting would take the drawing away before the person saw it.
            print("The drawing stays until you use the mouse or keyboard.", file=sys.stderr)
            since = now_us()
            while session.activity.last_us() < since:
                await asyncio.sleep(_WAIT_FOR_PERSON_SECONDS)
        return view.finished.result() if view.finished.done() else TurnOutcome.FAILED
    finally:
        running.cancel()
        await asyncio.gather(running, return_exceptions=True)
        monitor.close()
        overlay.close()


def _run_window(settings: Settings) -> None:
    from .microphone import open_microphone
    from .window import MainWindow

    backend, monitor = open_desktop()
    loop = asyncio.new_event_loop()
    session: ClientSession | None = None

    def post(action: Callable[[ClientSession], None]) -> None:
        def call() -> None:
            if session is not None:
                action(session)

        loop.call_soon_threadsafe(call)

    window = MainWindow(post, STOP_HINT)

    async def serve() -> None:
        nonlocal session
        try:
            session = build_session(settings, window, backend, monitor)
            session.executor.overlay = window.overlay
            # Records only while "Hold to speak" is held down.
            session.microphone = open_microphone()
        except Exception as error:
            # Otherwise the window would wait for a connection that never starts.
            log.exception("could not start")
            window.failed(f"OpenSkydive cannot start: {error}")
            window.state_changed(ConnectionState.CLOSED)
            return
        await session.run()

    task = loop.create_task(serve())

    def run_loop() -> None:
        asyncio.set_event_loop(loop)
        loop.run_until_complete(asyncio.gather(task, return_exceptions=True))

    thread = threading.Thread(target=run_loop, name="session")
    thread.start()
    try:
        window.run()
    finally:
        loop.call_soon_threadsafe(task.cancel)
        thread.join()
        monitor.close()


def main(arguments: list[str] | None = None) -> None:
    settings = parse_settings(arguments)
    logging.basicConfig(
        level=logging.DEBUG if settings.verbose else logging.WARNING,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    prepare_process()
    try:
        request = settings.request or settings.request_audio
        if request is None:
            _run_window(settings)
        elif asyncio.run(_run_request(settings, request)) is not TurnOutcome.COMPLETED:
            sys.exit(1)
    except (InputError, MicrophoneError) as error:
        sys.exit(str(error))


if __name__ == "__main__":
    main()
