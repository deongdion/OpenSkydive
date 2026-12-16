"""The connection to the server: requests out, commands in, and reconnecting when it drops."""

from __future__ import annotations

import asyncio
import logging
import random
from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol

import aiohttp
from pydantic import ValidationError

from openskydive.protocol.geometry import ImageLimits
from openskydive.protocol.messages import (
    MAX_MESSAGE_BYTES,
    AssistantText,
    ClientMessage,
    CommandBegin,
    CommandDelta,
    CommandReady,
    FrameAck,
    InputAccepted,
    InputText,
    SafetyDecision,
    SafetyFinished,
    SafetyOutcome,
    SafetyStarted,
    ServerError,
    ServerMessage,
    SessionCreated,
    SessionStart,
    TextKind,
    TurnCancel,
    TurnFinished,
    TurnOutcome,
    TurnStarted,
    VoiceEnd,
    VoiceHeard,
    decode_server,
    encode_client,
)
from openskydive.protocol.video import MAX_SPEECH_BYTES, AudioMessage, FrameMessage, InspectionMessage

from .activity import UserActivity
from .desktop import InputBackend, current_platform
from .executor import CommandExecutor, InputSettings
from .frames import FrameLedger
from .microphone import Microphone, MicrophoneError
from .video import SourceFactory, VideoPipeline, VideoSettings

log = logging.getLogger(__name__)

_FOCUS_POLL_S = 0.5
"""How often the client notes which other application has the keyboard, to give it back on a request."""


class ConnectionState(StrEnum):
    CONNECTING = "connecting"
    READY = "ready"
    WORKING = "working"
    LISTENING = "listening"
    """The microphone is recording a spoken request."""
    RECONNECTING = "reconnecting"
    CLOSED = "closed"


class SessionView(Protocol):
    """What the user interface shows. Called on the event loop's thread."""

    def state_changed(self, state: ConnectionState) -> None: ...

    def assistant_said(self, text: str, kind: TextKind) -> None: ...

    def approval_needed(self, check_id: str, action: str, explanation: str) -> None: ...

    def turn_finished(self, outcome: TurnOutcome) -> None: ...

    def failed(self, message: str) -> None: ...

    def speech_available(self, available: bool) -> None:
        """Whether spoken requests work: this client can record and the server can recognise speech."""
        ...

    def voice_heard(self, text: str) -> None:
        """What the server understood the person to say; it is now their request."""
        ...


@dataclass(frozen=True, slots=True)
class ConnectionSettings:
    url: str
    token: str
    heartbeat: float
    retry_base: float
    retry_max: float


@dataclass(slots=True)
class _Voice:
    revision: int
    pieces: int = 0
    sent_bytes: int = 0
    lost: bool = False
    """A piece did not reach the server, so it would hear something else than what was said."""
    released: bool = False
    """The person let go of the button; pieces recorded before may still be on their way."""
    ended: bool = False


class FatalConnectionError(RuntimeError):
    """Trying again would give the same answer."""


class ClientSession:
    def __init__(
        self,
        connection: ConnectionSettings,
        video: VideoSettings,
        inputs: InputSettings,
        ledger_capacity: int,
        open_source: SourceFactory,
        backend: InputBackend,
        activity: UserActivity,
        view: SessionView,
    ) -> None:
        self._settings = connection
        self._view = view
        self.activity = activity
        self._backend = backend
        self._loop = asyncio.get_running_loop()
        self._ledger = FrameLedger(ledger_capacity)
        self._video = VideoPipeline(open_source, video, self._ledger, self._frame_ready)
        self.executor = CommandExecutor(
            backend, activity, self._ledger, inputs, self._video.inspect, self._send, self._send_inspection
        )
        self._socket: aiohttp.ClientWebSocketResponse | None = None
        self._outbox: asyncio.Queue[str | bytes] = asyncio.Queue()
        self._session_id: str | None = None
        self._limits: ImageLimits | None = None
        self._revision = 0
        self._unaccepted: InputText | None = None
        self._busy = False
        self._stopping = False
        """Stop was pressed, and the server has not confirmed it yet."""
        self.microphone: Microphone | None = None
        self._speech = False
        self._voice: _Voice | None = None

    # Actions of the person

    def request(self, text: str) -> None:
        self._drop_voice()
        self._revision += 1
        self.executor.set_revision(self._revision)
        self._unaccepted = InputText(revision=self._revision, text=text)
        self._busy = True
        if self._backend.owns_focus():
            # Typed into this window: give the keyboard back to the application used before, or the
            # model's first key would be refused as aimed at OpenSkydive.
            self._backend.restore_focus()
        if self._limits is not None and self._socket is not None:
            self._start_working()
            self._send(self._unaccepted)

    def start_voice(self) -> None:
        """Start recording a spoken request; `end_voice` sends it."""
        if self.microphone is None or not self._speech or self._socket is None or self._voice is not None:
            self._view.failed("Speaking is not available right now.")
            return
        self._revision += 1
        self.executor.set_revision(self._revision)
        voice = self._voice = _Voice(self._revision)
        self._busy = True
        try:

            def on_sound(pcm: bytes) -> None:
                self._loop.call_soon_threadsafe(self._sound, voice, pcm)

            self.microphone.start(on_sound)
        except MicrophoneError as error:
            self._voice = None
            self._busy = False
            self._view.failed(str(error))
            return
        self._view.state_changed(ConnectionState.LISTENING)

    def end_voice(self) -> None:
        voice = self._voice
        if voice is None or voice.released:
            return
        voice.released = True
        if self.microphone is not None:
            # Waits for the audio thread, whose last pieces are then queued on this loop: finish after them.
            self.microphone.stop()
        self._loop.call_soon(self._voice_released, voice)

    def _voice_released(self, voice: _Voice) -> None:
        if voice is not self._voice:
            return
        voice.ended = True
        if voice.lost or voice.pieces == 0 or self._socket is None or self._limits is None:
            self._voice = None
            self._busy = False
            self._view.failed("The recording did not reach the server. Please say it again.")
            self._view.state_changed(ConnectionState.READY if self._socket else ConnectionState.RECONNECTING)
            return
        self._send(VoiceEnd(revision=voice.revision, pieces=voice.pieces))
        # The screen goes while the speech is recognised, so the model has it when the turn starts.
        self._start_working()

    def _sound(self, voice: _Voice, pcm: bytes) -> None:
        if voice is not self._voice or voice.ended or voice.lost:
            return
        if self._socket is None:
            voice.lost = True
            return
        if voice.sent_bytes + len(pcm) > MAX_SPEECH_BYTES:
            self.end_voice()
            return
        self._outbox.put_nowait(AudioMessage(voice.revision, voice.pieces, pcm).pack())
        voice.pieces += 1
        voice.sent_bytes += len(pcm)

    def _drop_voice(self) -> None:
        if self._voice is not None:
            if self.microphone is not None:
                self.microphone.stop()
            self._voice = None

    def stop(self) -> None:
        self._drop_voice()
        # Also refuses commands that the server sent before it learns about this.
        self.executor.set_revision(None)
        self.executor.stop()
        self._video.stop()
        self._unaccepted = None
        if self._busy:
            self._stopping = True
            self._send(TurnCancel())

    def decide(self, check_id: str, approved: bool) -> None:
        if approved:
            self.activity.excuse()
            self._backend.restore_focus()
        self._send(SafetyDecision(check_id=check_id, approved=approved))

    # Outgoing

    def _send(self, message: ClientMessage) -> None:
        if self._socket is not None:
            self._outbox.put_nowait(encode_client(message))

    def _send_inspection(self, command_id: str, png: bytes) -> None:
        if self._socket is not None:
            self._outbox.put_nowait(InspectionMessage(command_id, png).pack())

    def _frame_ready(self, frame: FrameMessage) -> None:
        """Called on the video thread."""
        data = frame.pack()
        self._loop.call_soon_threadsafe(self._queue_frame, data)

    def _queue_frame(self, data: bytes) -> None:
        if self._socket is not None:
            self._outbox.put_nowait(data)

    async def _write(self, socket: aiohttp.ClientWebSocketResponse) -> None:
        try:
            while True:
                item = await self._outbox.get()
                if isinstance(item, str):
                    await socket.send_str(item)
                else:
                    await socket.send_bytes(item)
        except (aiohttp.ClientError, ConnectionError) as error:
            # Closing ends the reader too, which then reconnects; otherwise results would pile up unsent.
            log.info("could not send: %s", error)
            await socket.close()

    # Connection

    async def run(self) -> None:
        failures = 0
        self._view.state_changed(ConnectionState.CONNECTING)
        tracking = asyncio.create_task(self._track_focus(), name="focus")
        try:
            async with aiohttp.ClientSession() as http:
                while True:
                    try:
                        connected = await self._connect_once(http)
                    except (aiohttp.ClientError, OSError, TimeoutError) as error:
                        log.info("connection lost: %s", error)
                        connected = False
                    failures = 0 if connected else failures + 1
                    self._view.state_changed(ConnectionState.RECONNECTING)
                    ceiling = min(self._settings.retry_max, self._settings.retry_base * 2**failures)
                    # Random, so that many clients do not return in step after a server restart.
                    await asyncio.sleep(random.uniform(0, ceiling))
        except FatalConnectionError as error:
            self._view.failed(str(error))
        finally:
            tracking.cancel()
            self._video.close()
            await self.executor.close()
            self._view.state_changed(ConnectionState.CLOSED)

    async def _track_focus(self) -> None:
        while True:
            self._backend.remember_focus()  # Keeps the last application other than this one.
            await asyncio.sleep(_FOCUS_POLL_S)

    async def _connect_once(self, http: aiohttp.ClientSession) -> bool:
        """Serve one connection until it ends. Returns whether a session was established."""
        headers = {"Authorization": f"Bearer {self._settings.token}"}
        try:
            socket = await http.ws_connect(
                self._settings.url,
                headers=headers,
                heartbeat=self._settings.heartbeat,
                max_msg_size=MAX_MESSAGE_BYTES,
                compress=0,
            )
        except aiohttp.WSServerHandshakeError as error:
            if error.status in (401, 403, 404):
                raise FatalConnectionError(f"the server refused the connection ({error.status})") from error
            raise
        established = False
        self._outbox = asyncio.Queue()
        writer = asyncio.create_task(self._write(socket), name="outbox")
        self._socket = socket
        try:
            self._send(SessionStart(platform=current_platform(), resume_session_id=self._session_id))
            async for message in socket:
                if message.type is aiohttp.WSMsgType.ERROR:
                    # Includes a missing pong: the network is gone but nothing closed the socket.
                    log.info("connection lost: %s", message.data)
                    break
                if message.type is not aiohttp.WSMsgType.TEXT:
                    raise FatalConnectionError("the server sent an unexpected kind of message")
                try:
                    parsed = decode_server(message.data)
                except ValidationError as error:
                    raise FatalConnectionError("the server sent a message this client cannot read") from error
                established |= isinstance(parsed, SessionCreated)
                self._handle(parsed)
        except asyncio.CancelledError:
            # Tell the server that this is a goodbye, not a lost connection.
            await socket.close(code=aiohttp.WSCloseCode.GOING_AWAY)
            raise
        finally:
            self._socket = None
            self._limits = None
            if self._voice is not None and not self._voice.ended:
                self._voice.lost = True
            self._video.stop()
            self.executor.stop()
            writer.cancel()
            await asyncio.gather(writer, return_exceptions=True)
            await socket.close()
        return established

    def _start_working(self) -> None:
        assert self._limits is not None
        self._video.start(self._limits)
        self._view.state_changed(ConnectionState.WORKING)

    def _handle(self, message: ServerMessage) -> None:
        match message:
            case SessionCreated():
                self._session_created(message)
            case InputAccepted(revision=revision):
                if self._unaccepted is not None and self._unaccepted.revision == revision:
                    self._unaccepted = None
                    self._stopping = False
            case CommandBegin():
                self.executor.begin(message)
            case CommandDelta():
                self.executor.delta(message)
            case CommandReady():
                self.executor.ready(message)
            case FrameAck(sequence=sequence, needs_keyframe=needs_keyframe):
                self._video.acknowledge(sequence, needs_keyframe)
            case AssistantText(text=text, kind=kind):
                self._view.assistant_said(text, kind)
            case SafetyFinished(outcome=SafetyOutcome.BLOCKED):
                self._backend.remember_focus()
                self._view.approval_needed(message.check_id, message.action, message.explanation)
            case SafetyStarted() | SafetyFinished() | TurnStarted():
                pass
            case TurnFinished(outcome=outcome):
                self._stopping = False
                if self._busy and self._unaccepted is None and self._voice is None:
                    self._finished(outcome)
            case VoiceHeard(revision=revision, text=text):
                if self._voice is not None and self._voice.ended and self._voice.revision == revision:
                    self._voice = None
                    if text:
                        self._view.voice_heard(text)
                    else:
                        self._view.failed("No words were heard.")
                        self._finished_listening()
            case ServerError(message=text, fatal=fatal):
                if fatal:
                    raise FatalConnectionError(text)
                self._view.failed(text)

    def _finished_listening(self) -> None:
        self._busy = False
        self._video.stop()
        self._view.state_changed(ConnectionState.READY)

    def _finished(self, outcome: TurnOutcome) -> None:
        self._busy = False
        self.executor.release()
        self._video.stop()
        self._view.state_changed(ConnectionState.READY)
        self._view.turn_finished(outcome)

    def _session_created(self, message: SessionCreated) -> None:
        self._limits = message.image_limits
        self._speech = message.speech
        self._view.speech_available(message.speech and self.microphone is not None)
        if not message.resumed and self._session_id is not None:
            self._view.failed("the server no longer has the earlier conversation; a new one has started")
            self._stopping = False
            self._drop_voice()
            if self._busy and self._unaccepted is None:
                self._finished(TurnOutcome.FAILED)
        self._session_id = message.session_id
        if not message.resumed and self._unaccepted is None:
            self._revision = message.revision
            self.executor.set_revision(self._revision)
        if self._stopping:
            self._send(TurnCancel())
        if self._unaccepted is not None:
            self._start_working()
            self._send(self._unaccepted)
        elif self._busy:
            if not self._stopping:
                self._start_working()
        else:
            self._view.state_changed(ConnectionState.READY)
