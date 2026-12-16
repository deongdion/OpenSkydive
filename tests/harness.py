"""A whole system with the hardware and the model replaced: everything between them is real."""

from __future__ import annotations

import asyncio
import threading
import time
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import av
import numpy as np
import pytest
from aiohttp import web

from openskydive.client.activity import UserAction, UserActivity
from openskydive.client.capture import CapturedImage
from openskydive.client.clock import now_us
from openskydive.client.connection import ClientSession, ConnectionSettings, ConnectionState
from openskydive.client.executor import InputSettings
from openskydive.client.microphone import Microphone, OnSound
from openskydive.client.video import VideoSettings
from openskydive.protocol.commands import MouseButton
from openskydive.protocol.geometry import ImageLimits, Rect
from openskydive.protocol.keys import KeyChord
from openskydive.protocol.messages import Platform, TextKind, TurnOutcome
from openskydive.server.app import Service, ServiceSettings
from openskydive.server.model.base import (
    Action,
    ActionResult,
    Guardian,
    OnAction,
    OnProgress,
    Reply,
    SafetyQuestion,
    StopKind,
    Usage,
    Verdict,
)
from openskydive.server.speech import Transcriber
from openskydive.server.store import Store

TOKEN = "test-token"
REGION = Rect(100, 50, 640, 360)


class FakeScreen:
    """A plain picture whose colour the test can change."""

    def __init__(self) -> None:
        self.region = REGION
        self.color = (200, 60, 30)

    def grab(self) -> CapturedImage:
        time.sleep(0.01)
        started = now_us()
        pixels = np.empty((self.region.height, self.region.width, 4), np.uint8)
        red, green, blue = self.color
        pixels[:] = (blue, green, red, 255)
        return CapturedImage(av.VideoFrame.from_ndarray(pixels, "bgra"), started)

    def close(self) -> None:
        pass


@dataclass
class FakeInput:
    position: tuple[int, int] = (0, 0)
    events: list[tuple[object, ...]] = field(default_factory=list)
    focus: list[str] = field(default_factory=list)
    typed: str = ""
    own_focus: bool = False
    own_area: Rect | None = None
    elevated_area: Rect | None = None
    elevated_focus: bool = False
    on_event: Callable[[tuple[object, ...]], None] = lambda event: None

    def _log(self, *event: object) -> None:
        self.events.append(event)
        self.on_event(event)

    def cursor(self) -> tuple[int, int]:
        return self.position

    def move(self, x: int, y: int, held: MouseButton | None) -> None:
        self.position = (x, y)
        self.on_event(("move", x, y))

    def button(self, button: MouseButton, down: bool, click_count: int) -> None:
        self._log("down" if down else "up", button, click_count, self.position)

    def scroll(self, down: int, right: int) -> None:
        self._log("scroll", down, right)

    def resolve(self, chord: KeyChord) -> tuple[int, ...]:
        return tuple(range(len(chord.modifiers) + (chord.key is not None)))

    def key(self, code: int, down: bool) -> None:
        self._log("key", code, down)

    def type_text(self, text: str) -> None:
        self.typed += text
        self.on_event(("text", text))

    def owns_point(self, x: int, y: int) -> bool:
        return self.own_area is not None and self.own_area.contains(x, y)

    def remember_focus(self) -> None:
        self.focus.append("remember")

    def restore_focus(self) -> None:
        self.focus.append("restore")

    def owns_focus(self) -> bool:
        return self.own_focus

    def refuses_point(self, x: int, y: int) -> bool:
        return self.elevated_area is not None and self.elevated_area.contains(x, y)

    def refuses_focus(self) -> bool:
        return self.elevated_focus


@dataclass(frozen=True)
class Desktop:
    open_source: Callable[[], Any]
    backend: Any


Script = Callable[[list[ActionResult]], Reply]


def acts(*actions: Action) -> Reply:
    return Reply(StopKind.ACTIONS, "", actions, Usage())


def says(text: str) -> Reply:
    return Reply(StopKind.FINISHED, text, (), Usage())


@dataclass
class ScriptedModel:
    """Each step is a reply, or a function from the last results to a reply."""

    script: list[Reply | Script] = field(default_factory=list)
    requests: list[str] = field(default_factory=list)
    results: list[list[ActionResult]] = field(default_factory=list)
    image_limits: ImageLimits = field(
        default_factory=lambda: ImageLimits(max_edge=2576, max_tokens=4784, patch=28)
    )
    gate: asyncio.Event | None = None
    stops: int = 0
    trickle: bool = True
    """Hand over the calls one at a time, as a streamed reply does, instead of all at once."""
    held_after_first_call: asyncio.Event | None = None
    """When set, the rest of a reply with several calls waits for it, as if the model were still writing."""

    def new_conversation(self, platform: Platform) -> ScriptedModel:
        return self

    def add_request(self, text: str) -> None:
        self.requests.append(text)

    wants_screen: bool = False
    screens: int = 0

    def add_screen(self, png: bytes) -> None:
        self.screens += 1

    def note_stopped(self) -> None:
        self.stops += 1

    def add_results(self, results: list[ActionResult]) -> None:
        self.results.append(results)

    async def respond(self, on_progress: OnProgress, on_action: OnAction | None = None) -> Reply:
        if self.gate is not None:
            await self.gate.wait()
        step = self.script.pop(0)
        reply = step(self.results[-1] if self.results else []) if callable(step) else step
        if on_action is not None:
            for index, action in enumerate(reply.actions):
                on_action(action)
                if index == 0 and len(reply.actions) > 1 and self.held_after_first_call is not None:
                    await self.held_after_first_call.wait()
                if self.trickle:
                    await asyncio.sleep(0)
        return reply


@dataclass
class ScriptedGuardian:
    verdicts: list[Verdict]
    questions: list[SafetyQuestion] = field(default_factory=list)

    async def judge(self, question: SafetyQuestion) -> Verdict:
        self.questions.append(question)
        return self.verdicts.pop(0)


class RecordingView:
    def __init__(self) -> None:
        self.states: list[ConnectionState] = []
        self.texts: list[tuple[str, bool]] = []
        """What the model said, with whether it is the answer; screen and command notes are in `activity`."""
        self.activity: list[str] = []
        self.outcomes: asyncio.Queue[TurnOutcome] = asyncio.Queue()
        self.approvals: asyncio.Queue[str] = asyncio.Queue()
        self.failures: list[str] = []
        self.speech = False
        self.heard: list[str] = []

    def state_changed(self, state: ConnectionState) -> None:
        self.states.append(state)

    def assistant_said(self, text: str, kind: TextKind) -> None:
        if kind is TextKind.ACTIVITY:
            self.activity.append(text)
        else:
            self.texts.append((text, kind is TextKind.ANSWER))

    def approval_needed(self, check_id: str, action: str, explanation: str) -> None:
        self.approvals.put_nowait(check_id)

    def turn_finished(self, outcome: TurnOutcome) -> None:
        self.outcomes.put_nowait(outcome)

    def failed(self, message: str) -> None:
        self.failures.append(message)

    def speech_available(self, available: bool) -> None:
        self.speech = available

    def voice_heard(self, text: str) -> None:
        self.heard.append(text)


@dataclass
class System:
    model: ScriptedModel
    screen: Any
    input: Any
    activity: UserActivity
    view: RecordingView
    client: ClientSession
    service: Service
    store: Store
    url: str
    running: asyncio.Task[None]

    async def quit(self) -> None:
        self.running.cancel()
        await asyncio.gather(self.running, return_exceptions=True)

    def user_does(self, action: UserAction) -> None:
        """As the monitor thread would report it."""

        def report() -> None:
            self.activity.record(action)
            self.client.executor.user_acted(action)

        thread = threading.Thread(target=report)
        thread.start()
        thread.join()

    async def ask(self, text: str) -> TurnOutcome:
        self.client.request(text)
        return await self.outcome()

    async def outcome(self) -> TurnOutcome:
        return await asyncio.wait_for(self.view.outcomes.get(), 15)


StartSystem = Callable[..., "asyncio.Future[System]"]


@pytest.fixture
async def start(tmp_path: Path) -> AsyncIterator[Callable[..., object]]:
    cleanup: list[Callable[[], object]] = []

    async def build(
        *script: Reply | Script,
        guardian: Guardian | None = None,
        token: str = TOKEN,
        desktop: Desktop | None = None,
        url: str | None = None,
        heartbeat: float = 5,
        transcriber: Transcriber | None = None,
        microphone: Microphone | None = None,
    ) -> System:
        model = ScriptedModel(list(script))
        store = Store(tmp_path / "record.sqlite3")
        settings = ServiceSettings(
            token=TOKEN,
            max_sessions=2,
            reconnect_seconds=5,
            frame_seconds=5,
            answer_seconds=5,
            start_seconds=2,
            heartbeat=5,
            step_limit=20,
        )
        service = Service(settings, model, guardian, store, transcriber)
        runner = web.AppRunner(service.application(), shutdown_timeout=1)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = runner.addresses[0][1]
        url = url or f"http://127.0.0.1:{port}/v1/session"
        chosen = desktop or Desktop(FakeScreen, FakeInput())
        screen, activity, view = chosen.open_source(), UserActivity(), RecordingView()
        client = ClientSession(
            connection=ConnectionSettings(url, token, heartbeat=heartbeat, retry_base=0.05, retry_max=0.2),
            video=VideoSettings(fps=30, qp=23, preset="veryfast", max_unacknowledged=2, reopen_delay=0.05),
            inputs=InputSettings(
                pointer_speed=20_000, pointer_interval=0.002, press_seconds=0.002, text_chunk=4
            ),
            ledger_capacity=10_000,
            open_source=desktop.open_source if desktop else lambda: screen,
            backend=chosen.backend,
            activity=activity,
            view=view,
        )
        client.microphone = microphone
        running = asyncio.create_task(client.run())

        async def stop() -> None:
            running.cancel()
            await asyncio.gather(running, return_exceptions=True)
            await runner.cleanup()
            store.close()

        cleanup.append(stop)
        return System(model, screen, chosen.backend, activity, view, client, service, store, url, running)

    yield build
    for stop in cleanup:
        await stop()  # type: ignore[misc]


class FakeMicrophone:
    """Hands the test the callback, which it calls as the audio thread would."""

    def __init__(self) -> None:
        self.on_sound: OnSound | None = None
        self.stops = 0

    def start(self, on_sound: OnSound) -> None:
        self.on_sound = on_sound

    def stop(self) -> None:
        self.on_sound = None
        self.stops += 1

    def speak(self, pcm: bytes) -> None:
        assert self.on_sound is not None, "not recording"
        thread = threading.Thread(target=self.on_sound, args=(pcm,))
        thread.start()
        thread.join()


class FakeTranscriber:
    """Hears the bytes it was sent as UTF-8 text, so a test can say what was spoken."""

    def __init__(self) -> None:
        self.heard: list[bytes] = []

    async def transcribe(self, pcm: bytes) -> str:
        self.heard.append(pcm)
        return pcm.decode().strip()
