"""Random trouble for a while: lost connections, Stop, new requests and the person's input, all mixed.

Checks that every request ends, that no key or button stays pressed, and that memory does not grow.
"""

from __future__ import annotations

import argparse
import asyncio
import collections
import gc
import os
import random
import sys
import tempfile
import time
import tracemalloc
from pathlib import Path
from typing import Any

from aiohttp import web

sys.path.insert(0, str(Path(__file__).parents[1]))
from harness import FakeInput, FakeScreen, RecordingView, ScriptedModel, acts, says

from openskydive.client.activity import UserAction, UserActivity
from openskydive.client.connection import ClientSession, ConnectionSettings, ConnectionState
from openskydive.client.executor import InputSettings
from openskydive.client.video import VideoSettings
from openskydive.protocol.commands import (
    ButtonDown,
    ButtonUp,
    Click,
    Drag,
    HoldKey,
    Point,
    PressKey,
    Scroll,
    TypeText,
)
from openskydive.server.app import Service, ServiceSettings
from openskydive.server.model.base import (
    ActionResult,
    Perform,
    Reply,
    Step,
    TakeScreenshot,
    ZoomIn,
)
from openskydive.server.store import Store


def random_reply(dice: random.Random, results: list[ActionResult]) -> Reply:
    if dice.random() < 0.15:
        return says("done")
    a, b = (Point(x=dice.randrange(640), y=dice.randrange(360)) for _ in range(2))
    choices: list[Any] = [
        Step(Click(at=a, count=dice.choice((1, 2)))),
        Step(Drag(start=a, end=b)),
        Step(ButtonDown()),
        Step(ButtonUp()),
        Step(Scroll(down=1, at=a)),
        Step(PressKey(chord="ctrl+a")),
        Step(HoldKey(chord="shift", duration_ms=dice.randrange(200))),
        Step(TypeText(), "random text\n" * dice.randrange(1, 5)),
    ]
    actions: list[Any] = [Perform(f"a{i}", dice.choice(choices)) for i in range(dice.randrange(1, 4))]
    actions.append(TakeScreenshot("s"))
    if dice.random() < 0.2:
        actions.append(ZoomIn("z", Point(x=10, y=10), Point(x=200, y=100)))
    return acts(*actions)


def pressed(backend: FakeInput) -> int:
    balance: collections.Counter[object] = collections.Counter()
    for event in backend.events:
        if event[0] in ("down", "up"):
            balance[event[1]] += 1 if event[0] == "down" else -1
        elif event[0] == "key":
            balance[event[1]] += 1 if event[2] else -1
    return sum(map(abs, balance.values()))


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=float, default=60)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--debug", action="store_true")
    options = parser.parse_args()
    dice = random.Random(options.seed)
    model = ScriptedModel([lambda results: random_reply(dice, results)] * 1_000_000)
    counts: collections.Counter[str] = collections.Counter()
    problems: list[str] = []
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        store = Store(Path(folder) / "record.sqlite3")
        service = Service(
            ServiceSettings("t", 2, 5, 5, answer_seconds=30, start_seconds=5, heartbeat=5, step_limit=50),
            model,
            None,
            store,
        )
        runner = web.AppRunner(service.application(), shutdown_timeout=1)
        await runner.setup()
        await web.TCPSite(runner, "127.0.0.1", 0).start()
        backend, activity, view = FakeInput(), UserActivity(), RecordingView()
        client = ClientSession(
            connection=ConnectionSettings(
                f"http://127.0.0.1:{runner.addresses[0][1]}/v1/session", "t", 5, 0.02, 0.1
            ),
            video=VideoSettings(30, 23, "veryfast", 2, 0.05),
            inputs=InputSettings(20_000, 0.002, 0.002, 4),
            ledger_capacity=10_000,
            open_source=FakeScreen,
            backend=backend,
            activity=activity,
            view=view,
        )
        running = asyncio.create_task(client.run())

        async def settle(wait_for: float) -> None:
            """After a request, the client has to become idle again, whatever happened."""
            try:
                async with asyncio.timeout(wait_for):
                    while client._busy or view.states[-1] is not ConnectionState.READY:
                        await asyncio.sleep(0.01)
            except TimeoutError:
                problems.append(f"stuck: busy={client._busy} state={view.states[-1]}")
                if options.debug:
                    asyncio.current_task().print_stack()  # type: ignore[union-attr]
                    for task in asyncio.all_tasks():
                        task.print_stack(limit=4)
                    print(vars(client._video), vars(client.executor), sep="\n")
                    print([vars(e.session.desktop) for e in service._entries.values()])
            await asyncio.sleep(0.05)
            if held := pressed(backend):
                allowed = client.executor._held_button is not None
                if not allowed or held > 1:
                    problems.append(f"{held} keys or buttons still pressed")
            backend.events.clear()
            if client.executor._held_button is not None:
                backend.events.append(("down", client.executor._held_button, 1, (0, 0)))

        tracemalloc.start()
        baseline = 0
        started = time.monotonic()
        while time.monotonic() - started < options.seconds:
            counts["requests"] += 1
            client.request("go")
            for _ in range(dice.randrange(6)):
                await asyncio.sleep(dice.random() * 0.15)
                trouble = dice.choice(("drop", "stop", "request", "move", "key", "click"))
                counts[trouble] += 1
                if trouble == "drop":
                    for socket in list(service._sockets):
                        transport = socket._req.transport if socket._req else None
                        if transport is not None:
                            transport.abort()
                elif trouble == "stop":
                    client.stop()
                elif trouble == "request":
                    client.request("something else")
                else:
                    kinds = {
                        "move": (UserAction.POINTER_MOVE,),
                        "key": (UserAction.KEY,),
                        "click": (UserAction.POINTER_BUTTON, UserAction.POINTER_RELEASE),
                    }
                    for kind in kinds[trouble]:
                        activity.record(kind)
                        client.executor.user_acted(kind)
            if dice.random() < 0.5:
                client.stop()
            await settle(30)
            model.results.clear()
            model.requests.clear()
            view.states[:-1], view.texts[:] = [], []
            if not baseline and time.monotonic() - started > options.seconds / 4:
                gc.collect()
                baseline = tracemalloc.get_traced_memory()[0]
        gc.collect()
        growth = tracemalloc.get_traced_memory()[0] - baseline
        frames = len(client._ledger._frames)
        pending = len(client.executor._pending)
        sessions = len(service._entries)
        running.cancel()
        await asyncio.gather(running, return_exceptions=True)
        await runner.cleanup()
        store.close()
    print(f"{options.seconds:.0f} s, seed {options.seed}:", dict(counts))
    print(f"problems: {problems or 'none'}")
    print(f"failures shown: {collections.Counter(view.failures)}")
    print(
        f"Python memory {growth / 1e6:+.2f} MB since the first quarter; "
        f"{frames} frames remembered, {pending} pending commands, {sessions} sessions"
    )


if __name__ == "__main__":
    os.environ.setdefault("OPENSKYDIVE_TOKEN", "unused")
    asyncio.run(main())
