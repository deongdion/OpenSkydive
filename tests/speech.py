"""Spoken requests, from the microphone of the client to the request the model gets."""

from __future__ import annotations

import asyncio
from typing import Any

from harness import FakeMicrophone, FakeTranscriber, says

from openskydive.client.connection import ConnectionState
from openskydive.protocol.messages import TurnOutcome


async def until(condition: Any) -> None:
    async with asyncio.timeout(10):
        while not condition():
            await asyncio.sleep(0.01)


def words(text: str) -> bytes:
    """Speech that FakeTranscriber hears as `text`. Even in length, like 16-bit samples."""
    data = text.encode()
    return data + b" " * (len(data) % 2)


async def test_a_spoken_request_runs_like_a_typed_one(start) -> None:
    microphone, transcriber = FakeMicrophone(), FakeTranscriber()
    system = await start(says("Done."), transcriber=transcriber, microphone=microphone)
    await until(lambda: system.view.speech)
    system.client.start_voice()
    assert system.view.states[-1] is ConnectionState.LISTENING
    for piece in ("open the", " mail"):
        microphone.speak(words(piece))
    system.client.end_voice()
    assert await system.outcome() is TurnOutcome.COMPLETED
    assert transcriber.heard == [words("open the") + words(" mail")]
    assert system.view.heard == ["open the mail"]
    assert system.model.requests == ["open the mail"]
    assert microphone.stops == 1


async def test_silence_is_no_request(start) -> None:
    microphone = FakeMicrophone()
    system = await start(transcriber=FakeTranscriber(), microphone=microphone)
    await until(lambda: system.view.speech)
    system.client.start_voice()
    microphone.speak(words("  "))
    system.client.end_voice()
    await until(lambda: "No words were heard." in system.view.failures)
    assert system.view.states[-1] is ConnectionState.READY
    assert system.model.requests == []


async def test_speech_is_offered_only_when_both_sides_can(start) -> None:
    without_server = await start(microphone=FakeMicrophone())
    without_client = await start(transcriber=FakeTranscriber())
    for system in (without_server, without_client):
        await until(lambda system=system: ConnectionState.READY in system.view.states)
        assert not system.view.speech
    without_server.client.start_voice()
    assert without_server.view.failures == ["Speaking is not available right now."]


async def test_speech_cut_by_a_reconnect_is_not_sent(start) -> None:
    microphone = FakeMicrophone()
    system = await start(transcriber=FakeTranscriber(), microphone=microphone)
    await until(lambda: system.view.speech)
    system.client.start_voice()
    microphone.speak(words("delete "))
    for socket in list(system.service._sockets):
        await socket.close()
    microphone.speak(words("nothing"))
    await until(lambda: ConnectionState.RECONNECTING in system.view.states)
    system.client.end_voice()
    await until(
        lambda: "The recording did not reach the server. Please say it again." in system.view.failures
    )
    assert system.model.requests == []
