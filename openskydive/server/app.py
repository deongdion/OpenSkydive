"""HTTP and WebSocket front end."""

from __future__ import annotations

import asyncio
import hmac
import logging
from dataclasses import dataclass, field

from aiohttp import WSCloseCode, WSMsgType, web
from pydantic import ValidationError

from openskydive.protocol.geometry import Size
from openskydive.protocol.messages import (
    MAX_MESSAGE_BYTES,
    PROTOCOL_VERSION,
    ErrorCode,
    ServerError,
    SessionStart,
    decode_client,
    encode_server,
)
from openskydive.protocol.video import (
    MAX_BINARY_BYTES,
    MAX_DISPLAY_EDGE,
    AudioMessage,
    BinaryFormatError,
    FrameMessage,
    unpack_binary,
)

from .model.base import Guardian, Model
from .remote import Outbox
from .screen import png_size
from .session import Session
from .speech import Transcriber
from .store import Store

log = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class ServiceSettings:
    token: str
    max_sessions: int
    reconnect_seconds: float
    """How long a session outlives its connection."""
    frame_seconds: float
    answer_seconds: float
    """How long a command may take beyond the time it asks for (a wait, a held key)."""
    start_seconds: float
    heartbeat: float
    step_limit: int
    screenshot: Size | None = None
    """The largest screenshot sent to the model; None sends what the model takes at most."""


class _Reject(Exception):
    def __init__(self, code: ErrorCode, message: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass(slots=True)
class _Entry:
    session: Session
    socket: web.WebSocketResponse
    expiry: asyncio.TimerHandle | None = field(default=None)


class Service:
    def __init__(
        self,
        settings: ServiceSettings,
        model: Model,
        guardian: Guardian | None,
        store: Store,
        transcriber: Transcriber | None = None,
    ) -> None:
        self._settings = settings
        self._transcriber = transcriber
        self._model = model
        self._guardian = guardian
        self._store = store
        self._entries: dict[str, _Entry] = {}
        self._closing: set[asyncio.Task[None]] = set()
        self._sockets: set[web.WebSocketResponse] = set()

    def application(self) -> web.Application:
        app = web.Application()
        app.router.add_get("/healthz", self._health)
        app.router.add_get("/v1/session", self._connect)
        app.on_shutdown.append(self._shutdown)
        return app

    async def _health(self, _: web.Request) -> web.Response:
        # Nothing more: anyone can ask, without the token.
        return web.json_response({"status": "ok"})

    @property
    def active_sessions(self) -> frozenset[str]:
        return frozenset(self._entries)

    async def _shutdown(self, _: web.Application) -> None:
        for socket in list(self._sockets):
            await socket.close(code=WSCloseCode.GOING_AWAY)
        for session_id in list(self._entries):
            self._expire(session_id)
        await asyncio.gather(*self._closing, return_exceptions=True)

    def _authorize(self, request: web.Request) -> None:
        # The client is not a web page. A browser sends Origin, and must not reach a local server.
        if "Origin" in request.headers:
            raise web.HTTPForbidden
        expected = f"Bearer {self._settings.token}".encode()
        if not hmac.compare_digest(request.headers.get("Authorization", "").encode(), expected):
            raise web.HTTPUnauthorized(headers={"WWW-Authenticate": "Bearer"})

    async def _connect(self, request: web.Request) -> web.WebSocketResponse:
        self._authorize(request)
        socket = web.WebSocketResponse(
            heartbeat=self._settings.heartbeat, max_msg_size=MAX_BINARY_BYTES, compress=False
        )
        await socket.prepare(request)
        self._sockets.add(socket)
        try:
            await self._serve(socket)
        except _Reject as error:
            await socket.send_str(encode_server(ServerError(code=error.code, message=str(error), fatal=True)))
        finally:
            self._sockets.discard(socket)
            await socket.close()
        return socket

    async def _serve(self, socket: web.WebSocketResponse) -> None:
        start = await self._read_start(socket)
        entry, resumed = await self._open_session(start, socket)
        outbox: Outbox = asyncio.Queue()
        writer = asyncio.create_task(self._write(socket, outbox))
        entry.session.attach(outbox, resumed)
        log.info("session %s: %s", entry.session.label, "resumed" if resumed else "started")
        try:
            async for message in socket:
                if entry.socket is not socket:
                    break
                if message.type is WSMsgType.TEXT:
                    await self._receive_text(entry.session, message.data)
                elif message.type is WSMsgType.BINARY:
                    await self._receive_binary(entry.session, message.data)
        finally:
            writer.cancel()
            await asyncio.gather(writer, return_exceptions=True)
            if entry.socket is socket:
                self._disconnected(entry)

    def _disconnected(self, entry: _Entry) -> None:
        entry.session.detach()
        if entry.socket.close_code == WSCloseCode.GOING_AWAY:
            # The person closed the client; nobody will come back for this session.
            self._expire(entry.session.id)
        else:
            loop = asyncio.get_running_loop()
            entry.expiry = loop.call_later(self._settings.reconnect_seconds, self._expire, entry.session.id)
        log.info("session %s: disconnected", entry.session.label)

    async def _read_start(self, socket: web.WebSocketResponse) -> SessionStart:
        try:
            first = await socket.receive_str(timeout=self._settings.start_seconds)
            start = decode_client(first)
        except (TimeoutError, TypeError, ValidationError) as error:
            raise _Reject(ErrorCode.INVALID_MESSAGE, "expected session.start") from error
        if not isinstance(start, SessionStart):
            raise _Reject(ErrorCode.INVALID_MESSAGE, "expected session.start")
        if start.protocol_version != PROTOCOL_VERSION:
            raise _Reject(
                ErrorCode.UNSUPPORTED_VERSION, f"this server speaks protocol version {PROTOCOL_VERSION}"
            )
        return start

    async def _open_session(self, start: SessionStart, socket: web.WebSocketResponse) -> tuple[_Entry, bool]:
        known = self._entries.get(start.resume_session_id or "")
        if known is not None:
            if known.session.desktop.connected:
                # The old connection is dead and only this side has not noticed yet. The id is secret, so
                # whoever knows it is the same client.
                known.session.detach()
                self._keep(asyncio.ensure_future(self._close(known.socket)))
            known.socket = socket
            if known.expiry is not None:
                known.expiry.cancel()
                known.expiry = None
            return known, True
        if len(self._entries) >= self._settings.max_sessions:
            raise _Reject(ErrorCode.TOO_MANY_SESSIONS, "the server has no room for another session")
        session = Session(
            screenshot=self._settings.screenshot,
            platform=start.platform,
            model=self._model,
            guardian=self._guardian,
            store=self._store,
            reconnect_seconds=self._settings.reconnect_seconds,
            frame_seconds=self._settings.frame_seconds,
            answer_seconds=self._settings.answer_seconds,
            step_limit=self._settings.step_limit,
            transcriber=self._transcriber,
        )
        entry = self._entries[session.id] = _Entry(session, socket)
        await self._store.add_session(session.id, start.platform.value)
        return entry, False

    def _expire(self, session_id: str) -> None:
        entry = self._entries.pop(session_id, None)
        if entry is not None:
            if entry.expiry is not None:
                entry.expiry.cancel()
            self._keep(asyncio.ensure_future(entry.session.close()))

    def _keep(self, task: asyncio.Task[None]) -> None:
        self._closing.add(task)
        task.add_done_callback(self._closing.discard)

    @staticmethod
    async def _close(socket: web.WebSocketResponse) -> None:
        await socket.close()

    @staticmethod
    async def _receive_text(session: Session, data: str) -> None:
        if len(data) > MAX_MESSAGE_BYTES:
            raise _Reject(ErrorCode.INVALID_MESSAGE, "the message is too large")
        try:
            message = decode_client(data)
        except ValidationError as error:
            raise _Reject(ErrorCode.INVALID_MESSAGE, "the message is not valid") from error
        await session.handle(message)

    @staticmethod
    async def _receive_binary(session: Session, data: bytes) -> None:
        try:
            message = unpack_binary(data)
        except BinaryFormatError as error:
            raise _Reject(ErrorCode.INVALID_MESSAGE, str(error)) from error
        # Pictures larger than the client was told to send would cost memory here and mislead the model.
        limits = session.desktop.image_limits
        if isinstance(message, AudioMessage):
            session.received_audio(message)
        elif isinstance(message, FrameMessage):
            if not limits.accepts(Size(message.width, message.height)):
                raise _Reject(ErrorCode.INVALID_MESSAGE, "the frame is larger than the image limits")
            await session.desktop.received_frame(message)
        else:
            size = png_size(message.png)
            # A zoom is cut at the display's own resolution and scaled down here, so it may be larger than
            # a frame; only the largest display edge sensibly bounds it.
            if size is None or max(size.width, size.height) > MAX_DISPLAY_EDGE:
                raise _Reject(
                    ErrorCode.INVALID_MESSAGE, "the inspection is not a PNG within the image limits"
                )
            session.desktop.received_inspection(message)

    @staticmethod
    async def _write(socket: web.WebSocketResponse, outbox: Outbox) -> None:
        while True:
            await socket.send_str(await outbox.get())
