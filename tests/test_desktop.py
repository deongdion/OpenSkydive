"""Real mouse, keyboard and screen. Takes over the machine, so only for CI or a spare computer."""

from __future__ import annotations

import asyncio
import ctypes
import io
import json
import os
import sys
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Any

import pytest
from harness import Desktop, acts, says
from PIL import Image

from openskydive_client.activity import UserAction
from openskydive_client.capture import open_screen
from openskydive_client.desktop import open_desktop, prepare_process
from openskydive_protocol.commands import Click, Drag, HoldKey, MouseButton, Point, PressKey, Scroll, TypeText
from openskydive_protocol.messages import TurnOutcome
from openskydive_server.model.base import Perform, Step, TakeScreenshot

pytestmark = [
    pytest.mark.desktop,
    pytest.mark.skipif(os.environ.get("OPENSKYDIVE_DESKTOP_TESTS") != "1", reason="takes over the desktop"),
    pytest.mark.skipif(sys.platform != "win32", reason="Windows only"),
]
LOOK = acts(TakeScreenshot("look"))


@dataclass
class Target:
    process: asyncio.subprocess.Process
    events: list[dict[str, Any]] = field(default_factory=list)

    async def read(self) -> None:
        assert self.process.stdout is not None
        async for line in self.process.stdout:
            self.events.append(json.loads(line))

    async def until(self, kind: str, **values: Any) -> dict[str, Any]:
        for _ in range(500):
            for event in self.events:
                if event["kind"] == kind and all(event[k] == v for k, v in values.items()):
                    return event
            await asyncio.sleep(0.02)
        seen = [event for event in self.events if event["kind"] == kind]
        raise AssertionError(f"no {kind} with {values}; the last ones were {seen[-3:]}")

    def center(self, name: str) -> tuple[int, int]:
        left, top, width, height = next(e for e in self.events if e["kind"] == "ready")[name]
        return left + width // 2, top + height // 2


@pytest.fixture(params=["target_window.py"])
async def target(request: pytest.FixtureRequest) -> AsyncIterator[Target]:
    prepare_process()
    script = Path(__file__).with_name(request.param)
    process = await asyncio.create_subprocess_exec(
        sys.executable, str(script), stdout=asyncio.subprocess.PIPE
    )
    window = Target(process)
    reader = asyncio.create_task(window.read())
    await window.until("ready")
    yield window
    process.kill()
    await process.wait()
    await asyncio.gather(reader, return_exceptions=True)


@pytest.fixture
async def system(start, target) -> AsyncIterator[Any]:
    backend, monitor = open_desktop()
    built = await start(desktop=Desktop(partial(open_screen, 15, 0), backend))
    print("capture:", type(built.screen).__name__, built.screen.region)
    # One capture at a time: the client opens its own.
    built.screen.close()
    seen: list[UserAction] = []

    def on_action(action: UserAction) -> None:
        seen.append(action)
        built.activity.record(action)
        built.client.executor.user_acted(action)

    loop = asyncio.get_running_loop()
    monitor.start(on_action, lambda: loop.call_soon_threadsafe(built.client.stop))
    yield built, seen
    monitor.close()


def do(call_id: str, command: Any, text: str = "") -> Perform:
    return Perform(call_id, Step(command, text))


def at(x: int, y: int) -> Point:
    return Point(x=x, y=y)


async def test_operates_a_real_window(system, target: Target) -> None:
    session, user_actions = system
    pad, text = target.center("pad"), target.center("text")
    typed = "안녕하세요 Hello, 123"
    session.model.script = [
        LOOK,
        acts(do("click", Click(at=at(*pad))), TakeScreenshot("after")),
        acts(
            do("double", Click(at=at(pad[0] + 20, pad[1]), count=2)),
            do("right", Click(at=at(*pad), button=MouseButton.RIGHT)),
            do("drag", Drag(start=at(pad[0] - 100, pad[1]), end=at(pad[0] + 100, pad[1] + 30))),
            do("wheel", Scroll(down=2, at=at(*pad))),
            do("focus", Click(at=at(*text))),
            do("type", TypeText(), typed + "\nnext"),
            do("select", PressKey(chord="shift+Home")),
            do("replace", TypeText(), "END"),
            do("letter", PressKey(chord="A")),
        ),
        says("done"),
    ]
    assert await session.ask("go") is TurnOutcome.COMPLETED
    before, after, rest = session.model.results
    assert [r.text for r in rest if r.failed] == []

    with Image.open(io.BytesIO(before[0].png)) as image:
        assert max(abs(a - b) for a, b in zip(image.getpixel(pad), (0x20, 0x40, 0xC0), strict=True)) <= 3
    assert not any(r.failed for r in after)
    press = next(e for e in target.events if e["kind"] == "press")
    left, top, *_ = next(e for e in target.events if e["kind"] == "ready")["pad"]
    assert (left + press["x"], top + press["y"]) == pad

    await target.until("double")
    await target.until("context")
    await target.until("wheel", delta=-240)
    release = await target.until("release", x=pad[0] + 100 - left, y=pad[1] + 30 - top)
    assert release
    assert any(e["kind"] == "drag" for e in target.events)
    await target.until("text", value=typed + "\nENDA")
    # Everything above was injected by us, and recognised as such.
    assert user_actions == []


@pytest.mark.parametrize("target", ["target_edit.py"], indirect=True)
async def test_types_every_kind_of_character(system, target: Target) -> None:
    session, _ = system
    typed = "한글 ABC äß ñ 漢字 かな 🙂👩‍💻 €“”"
    session.model.script = [
        LOOK,
        acts(
            do("focus", Click(at=at(*target.center("text")))),
            do("type", TypeText(), typed),
            do("key", PressKey(chord="!")),
        ),
        says("done"),
    ]
    assert await session.ask("go") is TurnOutcome.COMPLETED
    await target.until("text", value=typed + "!")


def foreign_key(vk: int, up: bool = False) -> None:
    """A key stroke without our tag, as another program or a person would cause."""
    ctypes.windll.user32.keybd_event(vk, 0, 2 if up else 0, 0)


async def test_foreign_input_interrupts(system, target: Target) -> None:
    session, user_actions = system
    session.model.script = [
        LOOK,
        acts(
            do("focus", Click(at=at(*target.center("text")))),
            do("hold", HoldKey(chord="shift", duration_ms=20_000)),
        ),
        says("ok"),
    ]
    session.client.request("go")
    await asyncio.sleep(3)
    foreign_key(0x7B)
    foreign_key(0x7B, up=True)
    assert await session.outcome() is TurnOutcome.COMPLETED
    assert "user_input" in session.model.results[1][1].text
    assert UserAction.KEY in user_actions


async def test_hotkey_stops(system, target: Target) -> None:
    session, _ = system
    session.model.script = [
        LOOK,
        acts(
            do("focus", Click(at=at(*target.center("text")))),
            do("hold", HoldKey(chord="f9", duration_ms=20_000)),
        ),
        says("never"),
    ]
    session.client.request("go")
    await asyncio.sleep(3)
    for up in (False, True):
        for vk in (0x11, 0x12, 0x08):
            foreign_key(vk, up)
    assert await session.outcome() is TurnOutcome.CANCELLED


def test_own_window_is_protected_and_asks_on_top() -> None:
    from openskydive_client.window import MainWindow

    prepare_process()
    backend, _ = open_desktop()
    window = MainWindow(lambda action: None, "keys")
    root = window._root
    window.approval_needed("id", "Send the mail", "It cannot be undone.")
    for _ in range(50):
        root.update()
        root.after(10)
    x, y = root.winfo_rootx() + root.winfo_width() // 2, root.winfo_rooty() + root.winfo_height() // 2
    assert "Send the mail" in window._card_text.get()
    assert window._card.winfo_ismapped()
    assert backend.owns_point(x, y)
    root.destroy()
