"""Things that go wrong: lost connections, Stop at a bad moment, very long tasks."""

from __future__ import annotations

import asyncio
from typing import Any

import aiohttp
from harness import TOKEN, ScriptedGuardian, acts, says

from openskydive.client.connection import ConnectionState
from openskydive.protocol.commands import ButtonDown, Click, HoldKey, Point, PressKey
from openskydive.protocol.messages import CommandBegin, CommandReady, TurnOutcome
from openskydive.server.model.base import Perform, Step, TakeScreenshot, Verdict

LOOK = acts(TakeScreenshot("look"))


def do(call_id: str, command: Any, text: str = "") -> Perform:
    return Perform(call_id, Step(command, text))


async def until(condition: Any) -> None:
    async with asyncio.timeout(10):
        while not condition():
            await asyncio.sleep(0.01)


async def drop(system: Any) -> None:
    for socket in list(system.service._sockets):
        await socket.close()


async def test_a_dead_connection_does_not_lock_the_client_out(start) -> None:
    """The network changes: the client is back before the server notices that the old connection died."""
    system = await start(LOOK, says("ok"))
    await until(lambda: system.client._session_id)
    headers = {"Authorization": f"Bearer {TOKEN}"}
    async with aiohttp.ClientSession() as http, http.ws_connect(system.url, headers=headers) as socket:
        hello = {"type": "session.start", "platform": "other", "resume_session_id": system.client._session_id}
        await socket.send_json(hello)
        answer = await socket.receive_json()
    assert answer["type"] == "session.created"
    assert answer["resumed"] is True


async def test_reconnecting_while_idle_reports_nothing(start) -> None:
    system = await start(LOOK, says("ok"))
    assert await system.ask("go") is TurnOutcome.COMPLETED
    states = len(system.view.states)
    await drop(system)
    await until(lambda: system.view.states[states:].count(ConnectionState.READY))
    await asyncio.sleep(0.1)
    assert system.view.outcomes.empty()


async def test_stop_while_disconnected_still_stops(start, monkeypatch) -> None:
    from openskydive.client import connection

    # Slow enough to press Stop before the client is back.
    monkeypatch.setattr(connection.random, "uniform", lambda low, high: 0.5)
    system = await start(LOOK, acts(do("a", PressKey(chord="x"))), says("finished anyway"))
    system.model.gate = asyncio.Event()
    system.client.request("go")
    await until(lambda: system.model.requests)
    states = len(system.view.states)
    await drop(system)
    # The client may be back within milliseconds, so look for the drop in its history, not its present.
    await until(lambda: ConnectionState.RECONNECTING in system.view.states[states:])
    assert system.client._socket is None
    system.client.stop()
    system.model.gate.set()
    assert await system.outcome() is TurnOutcome.CANCELLED
    await asyncio.sleep(0.2)
    assert system.input.events == []


async def test_commands_still_on_their_way_after_stop_are_refused(start) -> None:
    system = await start(LOOK, acts(do("a", HoldKey(chord="a", duration_ms=60_000))), says("x"))
    system.client.request("go")
    await until(lambda: system.input.events)
    frame = system.client._video._sequence
    system.client.stop()
    late = CommandBegin(
        command_id="late", batch_id="b", revision=1, seen_frame=frame, command=PressKey(chord="x")
    )
    system.client._handle(late)
    system.client._handle(CommandReady(command_id="late"))
    await asyncio.sleep(0.2)
    assert system.input.events == [("key", 0, True), ("key", 0, False)]


async def test_a_stopped_request_is_not_carried_out_later(start) -> None:
    allowed = Verdict(True, "", "")
    guardian = ScriptedGuardian([allowed])
    click = acts(do("a", Click(at=Point(x=5, y=5))))
    system = await start(LOOK, click, says("ok"), guardian=guardian)
    system.model.gate = asyncio.Event()
    system.client.request("delete everything")
    await until(lambda: system.model.requests)
    system.client.stop()
    assert await system.outcome() is TurnOutcome.CANCELLED
    system.model.gate.set()
    assert await system.ask("look at the clock") is TurnOutcome.COMPLETED
    assert system.model.stops == 1
    # The guardian must not take the stopped request for permission.
    assert guardian.questions[0].requests[1] == "(the user stopped the task at this point)"


async def test_closing_the_client_ends_the_session(start) -> None:
    system = await start(LOOK, acts(do("a", HoldKey(chord="a", duration_ms=60_000))), says("x"))
    system.client.request("go")
    await until(lambda: system.input.events)
    assert len(system.service._entries) == 1
    await system.quit()
    async with asyncio.timeout(1):
        await until(lambda: not system.service._entries)


async def test_stop_right_after_the_request(start) -> None:
    """Stop reaches the server before the turn took its first step."""
    system = await start(says("ok"))
    await until(lambda: system.client._session_id)
    system.client.request("go")
    system.client.stop()
    assert await system.outcome() is TurnOutcome.CANCELLED
    assert await system.ask("again") is TurnOutcome.COMPLETED


async def test_an_unexpected_capture_error_does_not_end_the_video(start) -> None:
    system = await start(LOOK, says("ok"))
    grab, calls = system.screen.grab, 0

    def failing() -> Any:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise AttributeError("a bug")
        return grab()

    system.screen.grab = failing
    assert await system.ask("go") is TurnOutcome.COMPLETED


async def test_a_button_held_at_the_end_of_a_turn_is_released(start) -> None:
    system = await start(LOOK, acts(do("a", ButtonDown())), says("done"))
    assert await system.ask("go") is TurnOutcome.COMPLETED
    await until(lambda: system.input.events and system.input.events[-1][0] == "up")


async def test_a_silent_server_is_reconnected_to(start) -> None:
    """Wi-Fi drops or a laptop sleeps: no pong comes back, and nothing closes the socket."""
    from aiohttp import web

    attempts = 0
    released = asyncio.Event()

    async def mute(request: web.Request) -> web.WebSocketResponse:
        nonlocal attempts
        attempts += 1
        socket = web.WebSocketResponse(autoping=False)
        await socket.prepare(request)
        await released.wait()
        return socket

    app = web.Application()
    app.router.add_get("/v1/session", mute)
    runner = web.AppRunner(app)
    await runner.setup()
    await web.TCPSite(runner, "127.0.0.1", 0).start()
    url = f"http://127.0.0.1:{runner.addresses[0][1]}/v1/session"
    system = await start(url=url, heartbeat=0.2)
    try:
        await until(lambda: attempts >= 2)
        assert not system.view.failures
    finally:
        released.set()
        await system.quit()
        await runner.cleanup()
