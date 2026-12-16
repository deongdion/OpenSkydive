"""Entry point: the window by default, a single request with `--request`, or `openskydive server`."""

from __future__ import annotations

import asyncio
import logging
import sys
import threading
from collections.abc import Callable
from functools import partial
from typing import Any

from openskydive.protocol.messages import TurnOutcome

from .activity import UserAction, UserActivity
from .capture import open_screen
from .config import Settings, parse_settings
from .connection import ClientSession, ConnectionState, SessionView
from .desktop import ActivityMonitor, InputBackend, InputError, open_desktop, prepare_process

STOP_HINT = "Control+Option+Delete" if sys.platform == "darwin" else "Ctrl+Alt+Backspace"


class ConsoleView:
    """Runs one request. Nobody can approve here, so blocked actions are declined."""

    def __init__(self, request: str) -> None:
        self._request = request
        self._sent = False
        self.session: ClientSession | None = None
        self.finished: asyncio.Future[TurnOutcome] = asyncio.get_running_loop().create_future()

    def state_changed(self, state: ConnectionState) -> None:
        print(f"[{state}]", file=sys.stderr)
        if state is ConnectionState.READY and not self._sent and self.session is not None:
            self._sent = True
            self.session.request(self._request)

    def assistant_said(self, text: str, final: bool) -> None:
        print(text, file=sys.stdout if final else sys.stderr)

    def approval_needed(self, check_id: str, action: str, explanation: str) -> None:
        print(f"declined without a window to ask in: {action} ({explanation})", file=sys.stderr)
        assert self.session is not None
        self.session.decide(check_id, False)

    def turn_finished(self, outcome: TurnOutcome) -> None:
        if not self.finished.done():
            self.finished.set_result(outcome)

    def failed(self, message: str) -> None:
        print(message, file=sys.stderr)


def build_session(
    settings: Settings, view: SessionView, backend: InputBackend, monitor: ActivityMonitor
) -> ClientSession:
    """Must run inside the event loop that will run the session."""
    activity = UserActivity()
    loop = asyncio.get_running_loop()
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

    def on_action(action: UserAction) -> None:
        activity.record(action)
        session.executor.user_acted(action)

    monitor.start(on_action, lambda: loop.call_soon_threadsafe(session.stop))
    return session


async def _run_request(settings: Settings, request: str) -> TurnOutcome:
    backend, monitor = open_desktop()
    view = ConsoleView(request)
    view.session = session = build_session(settings, view, backend, monitor)
    running = asyncio.create_task(session.run())
    try:
        waiting: set[asyncio.Future[Any]] = {running, view.finished}
        await asyncio.wait(waiting, return_when=asyncio.FIRST_COMPLETED)
        return view.finished.result() if view.finished.done() else TurnOutcome.FAILED
    finally:
        running.cancel()
        await asyncio.gather(running, return_exceptions=True)
        monitor.close()


def _run_window(settings: Settings) -> None:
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
        session = build_session(settings, window, backend, monitor)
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


SERVER_COMMAND = "server"


def _run_server(arguments: list[str]) -> None:
    """One command for both sides. The server is a separate package, so it may not be installed."""
    try:
        from openskydive.server.__main__ import main as serve
    except ModuleNotFoundError as error:
        if error.name is None or not error.name.startswith("openskydive.server"):
            raise
        sys.exit("The server is not installed here. Install the openskydive-server package.")
    serve(arguments)


def main() -> None:
    if sys.argv[1:2] == [SERVER_COMMAND]:
        _run_server(sys.argv[2:])
        return
    settings = parse_settings()
    logging.basicConfig(
        level=logging.DEBUG if settings.verbose else logging.WARNING,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    prepare_process()
    try:
        if settings.request is None:
            _run_window(settings)
        elif asyncio.run(_run_request(settings, settings.request)) is not TurnOutcome.COMPLETED:
            sys.exit(1)
    except InputError as error:
        sys.exit(str(error))


if __name__ == "__main__":
    main()
